// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OpenShell supervisor middleware using Relay model request codecs.

use std::{net::SocketAddr, pin::Pin, process::ExitCode, sync::Arc};

use clap::Args;
use nemo_relay_codecs::resolve::{ProviderSurface, request_codec};
use nemo_relay_runtime::api::llm::invoke_llm_request_intercept;
use nemo_relay_runtime::api::registry::{
    RuntimeRegistrationKind, RuntimeRegistrationOwnerKind, list_runtime_registrations,
    runtime_registration_is_enabled,
};
use nemo_relay_types::{Json, api::llm::LlmRequest};
use prost_types::Struct;
use tokio::sync::mpsc;
use tokio_stream::{Stream, wrappers::ReceiverStream};
use tonic::{Request, Response, Status, Streaming, transport::Server};

use super::serve::ServerArgs;
use crate::{configuration, error::CliError, plugins::lifecycle, server};

#[allow(clippy::all, clippy::pedantic, clippy::nursery, dead_code)]
mod wire {
    include!(concat!(env!("OUT_DIR"), "/openshell.rs"));
}

use wire::openshell::extension::v1::{PeerMetadata, ProtocolVersion};
use wire::openshell::middleware::v1::{
    HttpBodyMode, HttpInspect, HttpPreflightResult, HttpRequestEvaluation, HttpRequestHookEvent,
    HttpRequestHookResult, HttpRequestResult, HttpResponseHookEvent, HttpResponseHookResult,
    HttpUnchanged, HttpWholeBodyMode, HttpWholeBodyResult, MiddlewareBinding,
    MiddlewareDescribeRequest, MiddlewareManifest, SupervisorMiddlewareOperation,
    SupervisorMiddlewarePhase, ValidateConfigRequest, ValidateConfigResponse,
    WebSocketSessionEvent, WebSocketSessionEventResult,
    http_hooks_server::{HttpHooks, HttpHooksServer},
    http_inspect, http_preflight_result,
    http_request_hook_event::Event,
    http_request_hook_result::Result as Reply,
    http_whole_body_result::Body,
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
    #[arg(long)]
    check: String,
    /// Run this check on provider JSON instead of a decoded request.
    #[arg(long)]
    raw_json: bool,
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
    let explicit_plugin_config = configuration::explicit_plugin_config_path(
        runtime_args.config.as_ref(),
        runtime_args.plugin_config_path.as_ref(),
    );
    let plugins =
        lifecycle::active_dynamic_plugin_components(explicit_plugin_config.as_ref(), &config)?;
    let activation = server::initialize_plugin_host(config.gateway.plugin_config, plugins)
        .await?
        .ok_or_else(|| CliError::Config("no Relay plugins are configured".into()))?;
    let service = CodecService {
        check: Arc::from(resolve_check(&command.check)?),
        raw_json: command.raw_json,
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

fn resolve_check(name: &str) -> Result<String, CliError> {
    let kind = RuntimeRegistrationKind::LlmRequestIntercept;
    let registrations = list_runtime_registrations(Some(&[kind].into()))
        .map_err(|error| CliError::Config(format!("cannot list Relay checks: {error}")))?;
    let mut matches = registrations.into_iter().filter(|entry| {
        entry.owner.kind == RuntimeRegistrationOwnerKind::Plugin && entry.local_name == name
    });
    let Some(entry) = matches.next() else {
        return Err(CliError::Config(format!(
            "Relay check '{name}' is not registered"
        )));
    };
    if matches.next().is_some() {
        return Err(CliError::Config(format!(
            "Relay check '{name}' is ambiguous"
        )));
    }
    if !runtime_registration_is_enabled(kind, &entry.effective_name) {
        return Err(CliError::Config(format!(
            "Relay check '{name}' is disabled"
        )));
    }
    Ok(entry.effective_name)
}

#[derive(Clone)]
struct CodecService {
    check: Arc<str>,
    raw_json: bool,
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

fn surface_for_path(path: &str) -> Result<ProviderSurface, Status> {
    match path {
        "/v1/chat/completions" => Ok(ProviderSurface::OpenAIChat),
        "/v1/responses" => Ok(ProviderSurface::OpenAIResponses),
        "/v1/messages" => Ok(ProviderSurface::AnthropicMessages),
        "/20231130/actions/chat" => Ok(ProviderSurface::OCIGenAI),
        _ if gemini_model(path).is_some() => Ok(ProviderSurface::GeminiGenerateContent),
        _ => Err(Status::failed_precondition(
            "unsupported model request route",
        )),
    }
}

fn gemini_model(path: &str) -> Option<&str> {
    let path = path
        .strip_prefix("/v1beta/models/")
        .or_else(|| path.strip_prefix("/v1/models/"))?;
    let (model, action) = path.split_once(':')?;
    (!model.is_empty()
        && !model.contains('/')
        && matches!(action, "generateContent" | "streamGenerateContent"))
    .then_some(model)
}

fn has_attachment_config(config: Option<&Struct>) -> bool {
    config.is_some_and(|config| !config.fields.is_empty())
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
            bindings: vec![MiddlewareBinding {
                operation: SupervisorMiddlewareOperation::HttpRequest as i32,
                phase: SupervisorMiddlewarePhase::PreCredentials as i32,
                max_payload_bytes: LIMIT,
                ..Default::default()
            }],
            extension: Some(extension),
            ..Default::default()
        }))
    }

    async fn validate_config(
        &self,
        request: Request<ValidateConfigRequest>,
    ) -> Result<Response<ValidateConfigResponse>, Status> {
        let valid = !has_attachment_config(request.into_inner().config.as_ref());
        Ok(Response::new(ValidateConfigResponse {
            valid,
            reason: if valid {
                String::new()
            } else {
                "configure the check in Relay's plugin settings".into()
            },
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
        _: Request<Streaming<WebSocketSessionEvent>>,
    ) -> Result<Response<Self::EvaluateWebSocketSessionStream>, Status> {
        Err(Status::unimplemented("request hook only"))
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
        let (sender, receiver) = mpsc::channel(1);
        let service = self.clone();
        tokio::spawn(async move {
            let mut events = request.into_inner();
            let result = tokio::select! {
                () = sender.closed() => return,
                result = evaluate(&service, &mut events, &sender) => result,
            };
            if let Err(error) = result {
                let _ = sender.send(Err(error)).await;
            }
        });
        Ok(Response::new(Box::pin(ReceiverStream::new(receiver))))
    }

    async fn evaluate_http_response_hook(
        &self,
        _: Request<Streaming<HttpResponseHookEvent>>,
    ) -> Result<Response<Self::EvaluateHttpResponseHookStream>, Status> {
        Err(Status::unimplemented("request hook only"))
    }
}

async fn evaluate(
    service: &CodecService,
    events: &mut Streaming<HttpRequestHookEvent>,
    sender: &mpsc::Sender<Result<HttpRequestHookResult, Status>>,
) -> Result<(), Status> {
    let Some(Event::Preflight(preflight)) = events.message().await?.and_then(|event| event.event)
    else {
        return Err(Status::invalid_argument("expected request preflight"));
    };
    let head = preflight
        .request
        .ok_or_else(|| Status::invalid_argument("missing request head"))?;
    let target = head
        .target
        .ok_or_else(|| Status::invalid_argument("missing request target"))?;
    if has_attachment_config(preflight.config.as_ref()) {
        return Err(Status::invalid_argument(
            "configure the check in Relay's plugin settings",
        ));
    }
    if target.method != "POST" {
        return Err(Status::failed_precondition("expected a model request POST"));
    }

    let surface = surface_for_path(&target.path)?;
    let mut content_types = head
        .headers
        .iter()
        .filter(|header| header.name.eq_ignore_ascii_case("content-type"));
    let json = content_types.next().is_some_and(|header| {
        header
            .value
            .split(';')
            .next()
            .is_some_and(|value| value.trim().eq_ignore_ascii_case("application/json"))
    });
    let encoded_or_signed = head.headers.iter().any(|header| {
        [
            "content-encoding",
            "content-digest",
            "content-md5",
            "digest",
            "repr-digest",
            "signature",
            "signature-input",
        ]
        .iter()
        .any(|name| header.name.eq_ignore_ascii_case(name))
    });
    let limit = preflight
        .limits
        .map_or(0, |limits| limits.max_whole_body_bytes.min(LIMIT));
    if !json
        || content_types.next().is_some()
        || encoded_or_signed
        || limit == 0
        || !preflight
            .permitted_body_modes
            .contains(&(HttpBodyMode::WholeBody as i32))
    {
        return Err(Status::failed_precondition(
            "bounded unencoded JSON inspection required",
        ));
    }
    send(
        sender,
        Reply::PreflightResult(HttpPreflightResult {
            decision: Some(http_preflight_result::Decision::Inspect(HttpInspect {
                mode: Some(http_inspect::Mode::WholeBody(HttpWholeBodyMode {
                    max_body_bytes: limit,
                })),
            })),
            ..Default::default()
        }),
    )
    .await?;
    if !matches!(
        events.message().await?.and_then(|event| event.event),
        Some(Event::Begin(_))
    ) {
        return Err(Status::invalid_argument("expected body begin"));
    }
    let Some(Event::WholeBody(body)) = events.message().await?.and_then(|event| event.event) else {
        return Err(Status::invalid_argument("expected complete body"));
    };
    if body.data.len() as u64 > limit || !body.trailers.is_empty() {
        return Err(Status::failed_precondition(
            "invalid body size or unexpected trailers",
        ));
    }
    let replacement = inspect_body(service, surface, &target.path, &body.data).await?;
    let result = if let Some(rewritten) = replacement {
        let bytes = serde_json::to_vec(&rewritten)
            .map_err(|_| Status::internal("could not encode rewritten body"))?;
        if bytes.len() as u64 > limit {
            return Err(Status::failed_precondition(
                "rewritten body exceeds inspection limit",
            ));
        }
        Body::Replacement(bytes)
    } else {
        Body::Unchanged(HttpUnchanged {})
    };

    send(
        sender,
        Reply::WholeBodyResult(HttpWholeBodyResult {
            body: Some(result),
            ..Default::default()
        }),
    )
    .await
}

async fn inspect_body(
    service: &CodecService,
    surface: ProviderSurface,
    path: &str,
    body: &[u8],
) -> Result<Option<Json>, Status> {
    let content: Json = serde_json::from_slice(body)
        .map_err(|_| Status::invalid_argument("invalid model request JSON"))?;
    if !content.is_object() {
        return Err(Status::invalid_argument(
            "model request must be a JSON object",
        ));
    }
    let request = LlmRequest {
        headers: Default::default(),
        content,
    };
    let model = request
        .content
        .get("model")
        .and_then(Json::as_str)
        .or_else(|| match surface {
            ProviderSurface::GeminiGenerateContent => gemini_model(path),
            ProviderSurface::OCIGenAI => request
                .content
                .pointer("/servingMode/modelId")
                .and_then(Json::as_str),
            _ => None,
        })
        .unwrap_or("model-api");
    let codec = (!service.raw_json).then(|| request_codec(surface));
    let baseline = codec
        .as_ref()
        .map(|codec| codec.decode(&request))
        .transpose()
        .map_err(|_| Status::failed_precondition("could not decode model request"))?;

    let outcome =
        invoke_llm_request_intercept(&service.check, model, request.clone(), baseline.clone())
            .await
            .map_err(|_| Status::failed_precondition("Relay request intercept failed"))?;
    if !outcome.request.headers.is_empty()
        || !outcome.pending_marks.is_empty()
        || !outcome.optimization_contributions.is_empty()
    {
        return Err(Status::failed_precondition(
            "expected a body-only Relay intercept outcome",
        ));
    }

    let content = match (codec, baseline, outcome.annotated_request) {
        (Some(codec), Some(baseline), Some(edited)) => {
            if edited == baseline {
                return Ok(None);
            }
            codec
                .encode_with_baseline(&edited, &request, &baseline)
                .map_err(|_| Status::failed_precondition("could not encode model request"))?
                .content
        }
        (None, None, None) => outcome.request.content,
        _ => {
            return Err(Status::failed_precondition(
                "unexpected decoded request outcome",
            ));
        }
    };
    if !content.is_object() {
        return Err(Status::failed_precondition(
            "model request replacement must be a JSON object",
        ));
    }
    Ok((content != request.content).then_some(content))
}

async fn send(
    sender: &mpsc::Sender<Result<HttpRequestHookResult, Status>>,
    result: Reply,
) -> Result<(), Status> {
    sender
        .send(Ok(HttpRequestHookResult {
            result: Some(result),
        }))
        .await
        .map_err(|_| Status::cancelled("request hook closed"))
}

#[cfg(test)]
#[path = "../../tests/coverage/shared/openshell_middleware_tests.rs"]
mod tests;
