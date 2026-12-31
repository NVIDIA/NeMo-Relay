// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Relay checks invoked by OpenShell supervisor middleware.

use std::{
    future::Future,
    io,
    net::SocketAddr,
    pin::Pin,
    task::{Context, Poll},
    time::Duration,
};

use nemo_relay_types::{
    Json,
    api::openshell::{
        Code, Hook, HookCheck, HookContext, HookDecision, HookEvent, HookInput, HookOutcome,
        Process, WebSocketProtocolError,
    },
};
use prost::Message as _;
use prost_types::{Struct, value::Kind};
use tokio::{
    io::{AsyncRead, AsyncWrite, ReadBuf},
    net::{TcpListener, TcpStream},
    sync::{Mutex, mpsc, oneshot, watch},
    task::JoinHandle,
    time::timeout,
};
use tokio_stream::{
    Stream, StreamExt as _,
    wrappers::{ReceiverStream, TcpListenerStream},
};
use tokio_util::sync::{CancellationToken, WaitForCancellationFutureOwned};
use tonic::{
    Request, Response, Status, Streaming,
    transport::{
        Server,
        server::{Connected, TcpConnectInfo},
    },
};

mod http;
mod model_request;
mod websocket;

mod configuration;

pub use configuration::{Config, LegacyInput, LegacyRequestCheck, RequestCheck};
use nemo_relay_types::error::{FlowError, Result as FlowResult};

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

const SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(5);
const FORCED_SHUTDOWN_TIMEOUT: Duration = Duration::from_secs(1);

/// A bound OpenShell supervisor middleware listener owned by its caller.
pub struct Service {
    address: SocketAddr,
    shutdown: Option<oneshot::Sender<()>>,
    force_shutdown: CancellationToken,
    task: Option<JoinHandle<FlowResult<()>>>,
}

impl Service {
    /// Return the bound endpoint address, including an OS-selected port.
    pub fn address(&self) -> SocketAddr {
        self.address
    }

    /// Wait for the listener to exit. The owner can cancel this wait and call shutdown.
    pub async fn wait(&mut self) -> FlowResult<()> {
        if let Some(task) = self.task.as_mut() {
            let result = task.await;
            self.task = None;
            return result.map_err(|error| FlowError::Internal(error.to_string()))?;
        }
        Ok(())
    }

    /// Stop accepting requests and wait for in-flight calls for a bounded interval.
    pub async fn shutdown(mut self) -> FlowResult<()> {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        match timeout(SHUTDOWN_TIMEOUT, self.wait()).await {
            Ok(result) => result,
            Err(_) => {
                // Tonic runs accepted connections independently of the listener.
                self.force_shutdown.cancel();
                if timeout(FORCED_SHUTDOWN_TIMEOUT, self.wait()).await.is_err()
                    && let Some(task) = self.task.take()
                {
                    task.abort();
                    let _ = task.await;
                }
                Err(FlowError::Internal(
                    "OpenShell middleware shutdown timed out".into(),
                ))
            }
        }
    }
}

impl Drop for Service {
    fn drop(&mut self) {
        if let Some(shutdown) = self.shutdown.take() {
            let _ = shutdown.send(());
        }
        self.force_shutdown.cancel();
        if let Some(task) = self.task.take() {
            task.abort();
        }
    }
}

// Make cancellation observable even when HTTP/2 is idle or blocked on flow control.
struct ShutdownIo {
    stream: TcpStream,
    cancelled: Pin<Box<WaitForCancellationFutureOwned>>,
}

impl ShutdownIo {
    fn check_cancelled(&mut self, cx: &mut Context<'_>) -> io::Result<()> {
        if self.cancelled.as_mut().poll(cx).is_ready() {
            return Err(io::ErrorKind::ConnectionAborted.into());
        }
        Ok(())
    }
}

impl Connected for ShutdownIo {
    type ConnectInfo = TcpConnectInfo;

    fn connect_info(&self) -> Self::ConnectInfo {
        self.stream.connect_info()
    }
}

impl AsyncRead for ShutdownIo {
    fn poll_read(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &mut ReadBuf<'_>,
    ) -> Poll<io::Result<()>> {
        self.check_cancelled(cx)?;
        Pin::new(&mut self.stream).poll_read(cx, buf)
    }
}

impl AsyncWrite for ShutdownIo {
    fn poll_write(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
        buf: &[u8],
    ) -> Poll<io::Result<usize>> {
        self.check_cancelled(cx)?;
        Pin::new(&mut self.stream).poll_write(cx, buf)
    }

    fn poll_flush(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.check_cancelled(cx)?;
        Pin::new(&mut self.stream).poll_flush(cx)
    }

    fn poll_shutdown(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<io::Result<()>> {
        self.check_cancelled(cx)?;
        Pin::new(&mut self.stream).poll_shutdown(cx)
    }
}

type CloseResult = Option<FlowResult<()>>;

/// Coordinates repeated close calls on the same embedded service.
#[doc(hidden)]
pub struct SharedServiceClose {
    pending: Mutex<Option<(Service, watch::Sender<CloseResult>)>>,
    result: watch::Receiver<CloseResult>,
}

impl SharedServiceClose {
    /// Transfer the running service to a handle that publishes one close result.
    pub fn new(service: Service) -> Self {
        let (sender, result) = watch::channel(None);
        Self {
            pending: Mutex::new(Some((service, sender))),
            result,
        }
    }

    /// Start shutdown once and await its shared result.
    pub async fn close(&self) -> FlowResult<()> {
        let pending = self.pending.lock().await.take();
        if let Some((service, sender)) = pending {
            // The task owns shutdown even if the caller stops waiting.
            tokio::spawn(async move {
                sender.send_replace(Some(service.shutdown().await));
            });
        }
        let mut result = self.result.clone();
        let result = result
            .wait_for(Option::is_some)
            .await
            .map_err(|error| FlowError::Internal(format!("OpenShell middleware close: {error}")))?;
        result
            .clone()
            .expect("close result is set once shutdown completes")
    }
}

/// Bind a loopback listener after resolving the selected, already registered checks.
///
/// The caller owns its Relay registrations and Tokio runtime. OpenShell can discover the
/// service as soon as this function returns.
pub async fn start(address: SocketAddr, config: Config) -> FlowResult<Service> {
    if !address.ip().is_loopback() {
        return Err(FlowError::InvalidArgument(
            "OpenShell middleware requires a loopback bind address".into(),
        ));
    }
    let service = CodecService::from_config(config)?;
    let listener = TcpListener::bind(address)
        .await
        .map_err(|error| FlowError::Internal(format!("OpenShell middleware listener: {error}")))?;
    let address = listener
        .local_addr()
        .map_err(|error| FlowError::Internal(error.to_string()))?;
    let (shutdown, stopped) = oneshot::channel();
    let force_shutdown = CancellationToken::new();
    let connection_shutdown = force_shutdown.clone();
    let incoming = TcpListenerStream::new(listener).map(move |connection| {
        connection.map(|stream| ShutdownIo {
            stream,
            cancelled: Box::pin(connection_shutdown.clone().cancelled_owned()),
        })
    });
    let task = tokio::spawn(async move {
        Server::builder()
            .add_service(SupervisorMiddlewareServer::new(service.clone()))
            .add_service(HttpHooksServer::new(service))
            .serve_with_incoming_shutdown(incoming, async {
                let _ = stopped.await;
            })
            .await
            .map_err(|error| FlowError::Internal(format!("OpenShell middleware listener: {error}")))
    });
    Ok(Service {
        address,
        shutdown: Some(shutdown),
        force_shutdown,
        task: Some(task),
    })
}

#[derive(Clone)]
struct CodecService {
    request: Option<ServiceCheck>,
    response: Option<HookCheck>,
    websocket: Option<ServiceCheck>,
}

#[derive(Clone)]
enum ServiceCheck {
    Traffic(HookCheck),
    Legacy(model_request::LegacyCheck),
}

impl From<HookCheck> for ServiceCheck {
    fn from(check: HookCheck) -> Self {
        Self::Traffic(check)
    }
}

impl ServiceCheck {
    fn from_selection(selection: RequestCheck) -> FlowResult<Self> {
        match selection {
            RequestCheck::Named(name) => Ok(named_check(&name)?.into()),
            RequestCheck::Legacy(selection) => {
                model_request::LegacyCheck::resolve(selection).map(Self::Legacy)
            }
        }
    }

    async fn decide(&self, input: HookInput) -> Result<HookOutcome, Status> {
        match self {
            Self::Traffic(check) => check(input)
                .await
                .map_err(|_| Status::failed_precondition("Relay traffic check failed")),
            Self::Legacy(check) => check.decide(input).await,
        }
    }
}

fn named_check(name: &str) -> FlowResult<HookCheck> {
    nemo_relay_runtime::api::openshell::resolve(name).map_err(|error| {
        FlowError::InvalidArgument(format!("cannot resolve traffic check '{name}': {error}"))
    })
}

impl CodecService {
    fn from_config(config: Config) -> FlowResult<Self> {
        let request = config
            .http_request
            .map(ServiceCheck::from_selection)
            .transpose()?;
        Ok(Self {
            request,
            response: config
                .http_response
                .as_deref()
                .map(named_check)
                .transpose()?,
            websocket: config
                .websocket
                .map(ServiceCheck::from_selection)
                .transpose()?,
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
    context: HookContext,
    check: ServiceCheck,
    state: Vec<u8>,
}

impl Evaluation {
    fn new(
        hook: Hook,
        check: impl Into<ServiceCheck>,
        target: Option<HttpRequestTarget>,
        context: Option<RequestContext>,
        binding: BindingContext,
    ) -> Result<Self, Status> {
        let target = target.ok_or_else(|| Status::invalid_argument("missing traffic target"))?;
        let context = context.ok_or_else(|| Status::invalid_argument("missing traffic context"))?;
        Ok(Self {
            context: HookContext {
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
                process: context.originating_process.map(|origin| Process {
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

    async fn decide(&mut self, event: HookEvent) -> Result<HookDecision, Status> {
        let result = self
            .check
            .decide(HookInput {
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

fn traffic_code(code: i32, name: Option<&str>) -> Code {
    Code {
        code,
        name: name.map(str::to_owned),
    }
}

fn session_end_details(end: MiddlewareSessionEnd) -> (Code, Option<WebSocketProtocolError>) {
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
#[path = "../tests/coverage/openshell_middleware_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../tests/coverage/plugin_exchange_tests.rs"]
mod plugin_exchange_tests;
