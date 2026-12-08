// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Relay checks invoked by OpenShell supervisor middleware.

use std::{net::SocketAddr, pin::Pin, process::ExitCode};

use clap::Args;
use nemo_relay_types::{
    Json,
    api::traffic::{
        TrafficCheck, TrafficCode, TrafficContext, TrafficDecision, TrafficEvent, TrafficHook,
        TrafficInput, TrafficOutcome, TrafficProcess, WebSocketProtocolError,
    },
};
use prost::Message as _;
use prost_types::{Struct, value::Kind};
use tokio::sync::mpsc;
use tokio_stream::{Stream, wrappers::ReceiverStream};
use tonic::{Request, Response, Status, Streaming, transport::Server};

mod http;
mod model_request;
mod websocket;

use super::serve::ServerArgs;
use crate::{
    configuration::{
        self, OpenShellLegacyInput, OpenShellLegacyRequestCheck, OpenShellMiddlewareConfig,
        OpenShellRequestCheck,
    },
    error::CliError,
    plugins::lifecycle,
    server,
};

#[allow(clippy::all, clippy::pedantic, clippy::nursery, dead_code)]
mod wire {
    include!(concat!(env!("OUT_DIR"), "/openshell.rs"));
}

use wire::openshell::extension::v1::{PeerMetadata, ProtocolVersion};
use wire::openshell::middleware::v1::{
    HttpRequestEvaluation, HttpRequestHookEvent, HttpRequestHookResult, HttpRequestResult,
    HttpRequestTarget, HttpResponseHookEvent, HttpResponseHookResult, MiddlewareBinding,
    MiddlewareDescribeRequest, MiddlewareManifest, MiddlewareSessionEnd,
    MiddlewareSessionEndReason, RequestContext, SupervisorMiddlewareOperation,
    SupervisorMiddlewarePhase, ValidateConfigRequest, ValidateConfigResponse,
    WebSocketSessionEvent, WebSocketSessionEventResult,
    http_hooks_server::{HttpHooks, HttpHooksServer},
    middleware_session_protocol_error::Domain,
    supervisor_middleware_server::{SupervisorMiddleware, SupervisorMiddlewareServer},
};

const NAME: &str = "nemo-relay/openshell-middleware";
const LIMIT: u64 = 16 * 1024;
const CONTRACT: &str = "openshell.supervisor-middleware.contract";
const HTTP_HOOKS: &str = "openshell.supervisor-middleware.http-hooks";

type HookStream<T> = Pin<Box<dyn Stream<Item = Result<T, Status>> + Send>>;
type HttpRequestHookResultStream = HookStream<HttpRequestHookResult>;
type HttpResponseHookResultStream = HookStream<HttpResponseHookResult>;
type WebSocketResponseStream = HookStream<WebSocketSessionEventResult>;

#[derive(Debug, Clone, Args)]
pub(crate) struct OpenShellMiddlewareCommand {
    /// Address for the local middleware listener.
    #[arg(long, default_value = "127.0.0.1:50051")]
    bind: SocketAddr,
    /// Name passed to register_llm_request_intercept by the enabled Relay plugin.
    #[arg(long, conflicts_with = "http_request_check")]
    check: Option<String>,
    /// Run the model request check on provider JSON instead of a decoded request.
    #[arg(long, requires = "check")]
    raw_json: bool,
    /// Name of a Relay check for eligible raw HTTP requests.
    #[arg(long)]
    http_request_check: Option<String>,
    /// Name of a Relay check for eligible HTTP responses.
    #[arg(long)]
    http_response_check: Option<String>,
    /// Name of a Relay check for WebSocket upgrades and outbound text.
    #[arg(long)]
    websocket_check: Option<String>,
}

pub(super) async fn execute(
    command: OpenShellMiddlewareCommand,
    server_args: &ServerArgs,
) -> Result<ExitCode, CliError> {
    if !command.bind.ip().is_loopback() {
        return Err(CliError::Config(
            "OpenShell middleware requires a loopback bind address".to_string(),
        ));
    }

    let runtime_args = server_args.to_runtime();
    let config = configuration::resolve_server_config(&runtime_args)?;
    let checks = command.checks(config.openshell_middleware.clone())?;
    let explicit_plugin_config = configuration::explicit_plugin_config_path(
        runtime_args.config.as_ref(),
        runtime_args.plugin_config_path.as_ref(),
    );
    let plugins =
        lifecycle::active_dynamic_plugin_components(explicit_plugin_config.as_ref(), &config)?;
    let activation = server::initialize_plugin_host(config.gateway.plugin_config, plugins)
        .await?
        .ok_or_else(|| CliError::Config("no Relay plugins are configured".into()))?;
    let service = match CodecService::from_config(checks) {
        Ok(service) => service,
        Err(config_error) => {
            if let Err(cleanup_error) = activation.clear() {
                return Err(CliError::Config(format!("{config_error}; {cleanup_error}")));
            }
            return Err(config_error);
        }
    };

    let result = Server::builder()
        .add_service(SupervisorMiddlewareServer::new(service.clone()))
        .add_service(HttpHooksServer::new(service))
        .serve_with_shutdown(command.bind, async {
            if let Err(error) = tokio::signal::ctrl_c().await {
                log::warn!(
                    target: "nemo_relay.cli",
                    event = "openshell_middleware_shutdown_handler_failed";
                    "could not install middleware shutdown handler: {error}"
                );
            }
        })
        .await
        .map_err(|error| CliError::Launch(format!("OpenShell middleware listener: {error}")));
    let cleanup = activation.clear();
    result?;
    cleanup?;
    Ok(ExitCode::SUCCESS)
}

impl OpenShellMiddlewareCommand {
    fn checks(
        &self,
        mut config: OpenShellMiddlewareConfig,
    ) -> Result<OpenShellMiddlewareConfig, CliError> {
        let request = self
            .check
            .as_ref()
            .map(|name| {
                OpenShellRequestCheck::Legacy(OpenShellLegacyRequestCheck {
                    legacy_intercept: name.clone(),
                    input: if self.raw_json {
                        OpenShellLegacyInput::ProviderJson
                    } else {
                        OpenShellLegacyInput::Decoded
                    },
                })
            })
            .or_else(|| {
                self.http_request_check
                    .clone()
                    .map(OpenShellRequestCheck::Traffic)
            });
        set_legacy_flag("http_request", &mut config.http_request, request)?;
        set_legacy_flag(
            "http_response",
            &mut config.http_response,
            self.http_response_check.clone(),
        )?;
        set_legacy_flag(
            "websocket",
            &mut config.websocket,
            self.websocket_check.clone(),
        )?;
        if config.http_request.is_none()
            && config.http_response.is_none()
            && config.websocket.is_none()
        {
            return Err(CliError::Config(
                "configure at least one check in [openshell_middleware]".into(),
            ));
        }
        Ok(config)
    }
}

fn set_legacy_flag<T>(
    hook: &str,
    configured: &mut Option<T>,
    flag: Option<T>,
) -> Result<(), CliError> {
    if let Some(flag) = flag {
        if configured.is_some() {
            return Err(CliError::Config(format!(
                "select {hook} in [openshell_middleware] or by flag, not both"
            )));
        }
        *configured = Some(flag);
    }
    Ok(())
}

#[derive(Clone)]
struct CodecService {
    request: Option<ServiceCheck>,
    response: Option<TrafficCheck>,
    websocket: Option<TrafficCheck>,
}

#[derive(Clone)]
enum ServiceCheck {
    Traffic(TrafficCheck),
    Legacy(model_request::LegacyCheck),
}

impl From<TrafficCheck> for ServiceCheck {
    fn from(check: TrafficCheck) -> Self {
        Self::Traffic(check)
    }
}

impl ServiceCheck {
    async fn decide(&self, input: TrafficInput) -> Result<TrafficOutcome, Status> {
        match self {
            Self::Traffic(check) => check(input)
                .await
                .map_err(|_| Status::failed_precondition("Relay traffic check failed")),
            Self::Legacy(check) => check.decide(input).await,
        }
    }
}

fn named_check(name: &str) -> Result<TrafficCheck, CliError> {
    nemo_relay_runtime::api::traffic::resolve(name).map_err(|error| {
        CliError::Config(format!("cannot resolve traffic check '{name}': {error}"))
    })
}

impl CodecService {
    fn from_config(config: OpenShellMiddlewareConfig) -> Result<Self, CliError> {
        let request = match config.http_request {
            Some(OpenShellRequestCheck::Traffic(name)) => Some(named_check(&name)?.into()),
            Some(OpenShellRequestCheck::Legacy(selection)) => Some(ServiceCheck::Legacy(
                model_request::LegacyCheck::resolve(selection)?,
            )),
            None => None,
        };
        Ok(Self {
            request,
            response: config
                .http_response
                .as_deref()
                .map(named_check)
                .transpose()?,
            websocket: config.websocket.as_deref().map(named_check).transpose()?,
        })
    }

    fn bindings(&self) -> Vec<MiddlewareBinding> {
        use SupervisorMiddlewareOperation as Operation;
        use SupervisorMiddlewarePhase as Phase;

        [
            (
                self.request.is_some(),
                Operation::HttpRequest,
                Phase::PreCredentials,
            ),
            (
                self.response.is_some(),
                Operation::HttpResponse,
                Phase::PreReturn,
            ),
            (
                self.websocket.is_some(),
                Operation::WebsocketMessage,
                Phase::PreCredentials,
            ),
        ]
        .into_iter()
        .filter(|(configured, _, _)| *configured)
        .map(|(_, operation, phase)| MiddlewareBinding {
            operation: operation as i32,
            phase: phase as i32,
            max_payload_bytes: LIMIT,
            ..Default::default()
        })
        .collect()
    }
}

struct BindingContext {
    phase: i32,
    middleware_name: String,
    config: Option<Struct>,
}

struct Evaluation {
    context: TrafficContext,
    check: ServiceCheck,
    state: Vec<u8>,
}

impl Evaluation {
    fn new(
        hook: TrafficHook,
        check: impl Into<ServiceCheck>,
        target: Option<HttpRequestTarget>,
        context: Option<RequestContext>,
        binding: BindingContext,
    ) -> Result<Self, Status> {
        let target = target.ok_or_else(|| Status::invalid_argument("missing traffic target"))?;
        let context = context.ok_or_else(|| Status::invalid_argument("missing traffic context"))?;
        Ok(Self {
            context: TrafficContext {
                hook,
                request_id: context.request_id,
                sandbox_id: context.sandbox_id,
                sandbox: context.sandbox,
                workspace: context.workspace,
                binding_phase: traffic_code(
                    binding.phase,
                    SupervisorMiddlewarePhase::try_from(binding.phase)
                        .ok()
                        .map(|phase| phase.as_str_name()),
                ),
                middleware_name: binding.middleware_name,
                config: attachment_config(binding.config)?,
                session_id: None,
                method: target.method,
                scheme: target.scheme,
                host: target.host,
                port: target.port,
                path: target.path,
                query: target.query,
                process: context.originating_process.map(|origin| TrafficProcess {
                    binary: origin.binary,
                    pid: origin.pid,
                    ancestors: origin.ancestors,
                }),
                status: None,
                headers: Vec::new(),
                request_headers: Vec::new(),
            },
            check: check.into(),
            state: Vec::new(),
        })
    }

    async fn decide(&mut self, event: TrafficEvent) -> Result<TrafficDecision, Status> {
        let result = self
            .check
            .decide(TrafficInput {
                context: self.context.clone(),
                event,
                state: std::mem::take(&mut self.state),
            })
            .await?;
        if result.state.len() > LIMIT as usize {
            return Err(Status::resource_exhausted(
                "traffic check state exceeds limit",
            ));
        }
        self.state = result.state;
        Ok(result.decision)
    }
}

fn traffic_code(code: i32, name: Option<&str>) -> TrafficCode {
    TrafficCode {
        code,
        name: name.map(str::to_owned),
    }
}

fn session_end_details(end: MiddlewareSessionEnd) -> (TrafficCode, Option<WebSocketProtocolError>) {
    let reason = traffic_code(
        end.reason,
        MiddlewareSessionEndReason::try_from(end.reason)
            .ok()
            .map(|value| value.as_str_name()),
    );
    let protocol_error = end.protocol_error.map(|error| match error.domain {
        Some(Domain::WebSocket(_)) => WebSocketProtocolError::WebSocket,
        Some(Domain::MiddlewareExchange(_)) => WebSocketProtocolError::MiddlewareExchange,
        None => WebSocketProtocolError::Unknown,
    });
    (reason, protocol_error)
}

fn attachment_config(config: Option<Struct>) -> Result<Option<Json>, Status> {
    const MAX_CONFIG_BYTES: usize = 64 * 1024;
    config
        .map(|value| {
            if value.encoded_len() > MAX_CONFIG_BYTES {
                return Err(Status::resource_exhausted(
                    "middleware attachment config exceeds limit",
                ));
            }
            attachment_value(Some(Kind::StructValue(value)), 0)
        })
        .transpose()
}

fn attachment_value(kind: Option<Kind>, depth: usize) -> Result<Json, Status> {
    if depth > nemo_relay_types::MAX_JSON_DEPTH {
        return Err(Status::invalid_argument(
            "middleware attachment config is too deeply nested",
        ));
    }
    match kind {
        Some(Kind::NullValue(0)) => Ok(Json::Null),
        Some(Kind::BoolValue(value)) => Ok(Json::Bool(value)),
        Some(Kind::StringValue(value)) => Ok(Json::String(value)),
        Some(Kind::NumberValue(value)) => serde_json::Number::from_f64(value)
            .map(Json::Number)
            .ok_or_else(|| {
                Status::invalid_argument("middleware attachment config contains a non-JSON number")
            }),
        Some(Kind::ListValue(value)) => value
            .values
            .into_iter()
            .map(|value| attachment_value(value.kind, depth + 1))
            .collect::<Result<_, _>>()
            .map(Json::Array),
        Some(Kind::StructValue(value)) => value
            .fields
            .into_iter()
            .map(|(key, value)| Ok((key, attachment_value(value.kind, depth + 1)?)))
            .collect::<Result<_, _>>()
            .map(Json::Object),
        _ => Err(Status::invalid_argument(
            "middleware attachment config contains an invalid value",
        )),
    }
}

type HookSender<T> = mpsc::Sender<Result<T, Status>>;

fn open_hook<I, O, F, Eval>(input: Streaming<I>, evaluate: Eval) -> Response<HookStream<O>>
where
    I: Send + 'static,
    O: Send + 'static,
    F: std::future::Future<Output = Result<(), Status>> + Send + 'static,
    Eval: FnOnce(Streaming<I>, HookSender<O>) -> F + Send + 'static,
{
    let (sender, receiver) = mpsc::channel(1);
    tokio::spawn(async move {
        let result = tokio::select! {
            biased;
            () = sender.closed() => return,
            result = evaluate(input, sender.clone()) => result,
        };
        if let Err(error) = result {
            let _ = sender.send(Err(error)).await;
        }
    });
    Response::new(Box::pin(ReceiverStream::new(receiver)))
}

async fn send_event<T>(sender: &HookSender<T>, event: T) -> Result<(), Status> {
    sender
        .send(Ok(event))
        .await
        .map_err(|_| Status::cancelled("OpenShell hook closed"))
}

fn middleware_metadata() -> PeerMetadata {
    let capabilities = vec![CONTRACT.to_string(), HTTP_HOOKS.to_string()];
    PeerMetadata {
        protocol_version: Some(ProtocolVersion { major: 1, minor: 0 }),
        implementation_name: NAME.into(),
        implementation_version: env!("CARGO_PKG_VERSION").into(),
        supported_capabilities: capabilities.clone(),
        required_capabilities: capabilities,
    }
}

fn validate_peer(peer: &PeerMetadata, extension: &PeerMetadata) -> Result<(), Status> {
    if peer
        .protocol_version
        .as_ref()
        .is_none_or(|version| version.major != 1)
    {
        return Err(Status::failed_precondition(
            "expected OpenShell middleware protocol major version 1",
        ));
    }
    if !extension
        .required_capabilities
        .iter()
        .all(|cap| peer.supported_capabilities.contains(cap))
        || !peer
            .required_capabilities
            .iter()
            .all(|cap| extension.supported_capabilities.contains(cap))
    {
        return Err(Status::failed_precondition(
            "incompatible OpenShell middleware capabilities",
        ));
    }
    Ok(())
}

#[tonic::async_trait]
impl SupervisorMiddleware for CodecService {
    type EvaluateWebSocketSessionStream = WebSocketResponseStream;

    async fn describe(
        &self,
        request: Request<MiddlewareDescribeRequest>,
    ) -> Result<Response<MiddlewareManifest>, Status> {
        let peer = request
            .into_inner()
            .gateway
            .ok_or_else(|| Status::failed_precondition("missing OpenShell protocol metadata"))?;
        let extension = middleware_metadata();
        validate_peer(&peer, &extension)?;
        Ok(Response::new(MiddlewareManifest {
            name: NAME.into(),
            service_version: env!("CARGO_PKG_VERSION").into(),
            bindings: self.bindings(),
            extension: Some(extension),
            ..Default::default()
        }))
    }

    async fn validate_config(
        &self,
        request: Request<ValidateConfigRequest>,
    ) -> Result<Response<ValidateConfigResponse>, Status> {
        let config = request.into_inner().config;
        let error = attachment_config(config).err();
        Ok(Response::new(ValidateConfigResponse {
            valid: error.is_none(),
            reason: error
                .map(|error| error.message().to_owned())
                .unwrap_or_default(),
        }))
    }

    async fn evaluate_http_request(
        &self,
        _: Request<HttpRequestEvaluation>,
    ) -> Result<Response<HttpRequestResult>, Status> {
        Err(Status::unimplemented("use HTTP hooks"))
    }

    async fn evaluate_web_socket_session(
        &self,
        request: Request<Streaming<WebSocketSessionEvent>>,
    ) -> Result<Response<Self::EvaluateWebSocketSessionStream>, Status> {
        let check = self
            .websocket
            .clone()
            .ok_or_else(|| Status::unimplemented("WebSocket check is disabled"))?;
        Ok(open_hook(request.into_inner(), move |input, output| {
            websocket::evaluate(check, input, output)
        }))
    }
}

#[tonic::async_trait]
impl HttpHooks for CodecService {
    type EvaluateHttpRequestHookStream = HttpRequestHookResultStream;
    type EvaluateHttpResponseHookStream = HttpResponseHookResultStream;

    async fn evaluate_http_request_hook(
        &self,
        request: Request<Streaming<HttpRequestHookEvent>>,
    ) -> Result<Response<Self::EvaluateHttpRequestHookStream>, Status> {
        let check = self
            .request
            .clone()
            .ok_or_else(|| Status::unimplemented("HTTP request check is disabled"))?;
        Ok(open_hook(request.into_inner(), move |input, output| {
            http::request(check, input, output)
        }))
    }

    async fn evaluate_http_response_hook(
        &self,
        request: Request<Streaming<HttpResponseHookEvent>>,
    ) -> Result<Response<Self::EvaluateHttpResponseHookStream>, Status> {
        let check = self
            .response
            .clone()
            .ok_or_else(|| Status::unimplemented("HTTP response check is disabled"))?;
        Ok(open_hook(request.into_inner(), move |input, output| {
            http::response(check, input, output)
        }))
    }
}

#[cfg(test)]
#[path = "../../tests/coverage/shared/openshell_middleware_tests.rs"]
mod tests;
