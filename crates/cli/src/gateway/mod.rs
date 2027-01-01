// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

pub(crate) mod client;
mod request;
mod response;
mod routes;
pub(crate) mod tls;
pub(crate) mod websocket;

use request::*;
pub(crate) use response::strip_redirect_location;
use response::*;
use routes::*;

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap};
use std::sync::{Arc, Mutex, OnceLock, Weak};

use async_stream::stream;
use axum::body::{Body, Bytes};
use axum::extract::State;
use axum::http::{
    HeaderMap, HeaderName, HeaderValue, Method, Request, Response, StatusCode, header,
};
use futures_util::StreamExt;
use nemo_relay_codecs::resolve::{
    ProviderSurface, request_codec as build_request_codec, streaming_codec as build_streaming_codec,
};
use nemo_relay_diagnostics::{CliFailureCode, FailureClass, SuccessCode};
use nemo_relay_runtime::api::llm::gateway::{
    ResponseCompletionFn, ResponseTelemetry, execute_buffered_with_telemetry,
    execute_with_telemetry,
};
use nemo_relay_runtime::api::llm::{LlmCallExecuteParams, LlmRequest, LlmStreamCallExecuteParams};
use nemo_relay_runtime::api::runtime::{
    LlmCodecIdentity, LlmExecutionNextFn, LlmFinalizerFn, LlmJsonStream, LlmStreamExecutionNextFn,
    LlmStreamInner, TASK_SCOPE_STACK,
};
use nemo_relay_runtime::codec::response_codec as build_response_codec;
use nemo_relay_types::codec::request::AnnotatedLlmRequest;
use nemo_relay_types::codec::streaming::StreamingCodec;
use nemo_relay_types::codec::traits::{LlmCodec, LlmResponseCodec};
use nemo_relay_types::error::{FlowError, UpstreamFailure, UpstreamFailureClass};
use serde_json::Value;
use tokio::sync::oneshot;

use crate::agents::shared::alignment::{self, GatewayRouteKind};
use crate::configuration::BOOTSTRAP_CLIENT_TOKEN_HEADER;
use crate::error::CliError;
use crate::operational::{
    self, OperationalContext, UPSTREAM_RESPONSE_THRESHOLD_MILLIS,
    UPSTREAM_STREAM_STALL_THRESHOLD_MILLIS,
};
use crate::runtime_diagnostics::{self as diag, Operation};
use crate::server::AppState;
use crate::sessions::{GatewayCallContext, GatewayCallPrep, GatewaySessionFinish, SessionManager};

/// Builds the same correlation input used by the foreground gateway without selecting its
/// response-reencoding delivery path. Daemon workers use this before handing the provider body to
/// the raw frame transport.
pub(crate) fn daemon_gateway_start(
    headers: &HeaderMap,
    path: &str,
    request_json: Value,
    streaming: bool,
) -> Option<crate::sessions::LlmGatewayStart> {
    let provider = ProviderRoute::from_request(path, headers)?;
    Some(request::build_llm_gateway_start_from_parts(
        headers,
        path,
        provider,
        request_json,
        streaming,
    ))
}

/// Resolves the provider destination for an authenticated daemon delivery.
///
/// Codex ChatGPT OAuth retains the personal gateway's alignment behavior on every OpenAI route.
/// Other paths honor Pi's validated named-upstream header; a bearer token alone never selects a
/// different authority.
pub(crate) fn daemon_provider_upstream_url(
    headers: &HeaderMap,
    path_and_query: &str,
    config: &crate::configuration::GatewayConfig,
) -> Result<Option<String>, CliError> {
    daemon_provider_upstream_url_with_access(headers, path_and_query, config, true, true)
}

/// Resolves a daemon provider destination for a request with explicit access rights.
///
/// `invocation_authenticated` controls whether the client may name its own upstream.
/// `allow_provider_auth` controls whether daemon-held provider credentials may replace the
/// client's agent-native credential when selecting the upstream.
pub(crate) fn daemon_provider_upstream_url_with_access(
    headers: &HeaderMap,
    path_and_query: &str,
    config: &crate::configuration::GatewayConfig,
    invocation_authenticated: bool,
    allow_provider_auth: bool,
) -> Result<Option<String>, CliError> {
    let path = path_and_query
        .split_once('?')
        .map_or(path_and_query, |(path, _)| path);
    let Some(provider) = ProviderRoute::from_request(path, headers) else {
        return Ok(None);
    };
    match client_named_upstream_url(provider, headers, path_and_query, invocation_authenticated) {
        crate::agents::pi::alignment::NamedUpstream::Named(destination) => {
            if !crate::provider_auth::has_provider_credential(headers) {
                return Err(CliError::InvalidPayload(
                    "a client-named upstream requires a caller-supplied provider credential".into(),
                ));
            }
            Ok(Some(destination))
        }
        crate::agents::pi::alignment::NamedUpstream::Rejected(reason) => {
            Err(CliError::InvalidPayload(reason.to_owned()))
        }
        crate::agents::pi::alignment::NamedUpstream::Absent => Ok(Some(
            gateway_upstream_url_override(
                provider,
                headers,
                path_and_query,
                allow_provider_auth,
                config,
            )
            .unwrap_or_else(|| provider.upstream_url(config, path_and_query)),
        )),
    }
}

/// Whether a daemon delivery goes to an upstream the caller named, and so must be dialed through
/// the named-upstream address policy rather than the shared provider pool.
pub(crate) fn daemon_destination_is_client_named(
    headers: &HeaderMap,
    invocation_authenticated: bool,
) -> bool {
    matches!(
        crate::agents::pi::alignment::client_named_upstream_base(headers, invocation_authenticated),
        crate::agents::pi::alignment::NamedUpstream::Named(_)
    )
}

/// Applies the personal gateway's agent-auth replacement rules to a daemon provider request.
pub(crate) fn daemon_provider_forward_headers(
    headers: &HeaderMap,
    path: &str,
    config: &crate::configuration::GatewayConfig,
) -> Option<HeaderMap> {
    daemon_provider_forward_headers_with_access(
        headers,
        path,
        config,
        daemon_allows_environment_provider_auth(headers),
    )
}

/// Applies agent-auth replacement only when daemon-held provider credentials may be injected, so
/// a request that will not receive a replacement keeps its own credential.
pub(crate) fn daemon_provider_forward_headers_with_access(
    headers: &HeaderMap,
    path: &str,
    config: &crate::configuration::GatewayConfig,
    allow_provider_auth: bool,
) -> Option<HeaderMap> {
    let provider = ProviderRoute::from_request(path, headers)?;
    Some(strip_replaceable_agent_auth_headers(
        headers,
        provider,
        path,
        allow_provider_auth && provider.allows_relay_auth(),
        config,
    ))
}

pub(crate) fn daemon_allows_provider_auth(
    headers: &HeaderMap,
    path: &str,
    _config: &crate::configuration::GatewayConfig,
) -> bool {
    daemon_allows_environment_provider_auth(headers) && provider_route_allows_relay_auth(path)
}

/// Both model APIs share a path. Anthropic protocol headers select Anthropic; token shapes do not.
pub(crate) fn is_anthropic_models_request(path: &str, headers: &HeaderMap) -> bool {
    matches!(path, "/models" | "/v1/models")
        && (headers.contains_key("anthropic-version") || headers.contains_key("anthropic-beta"))
}

/// Model discovery and managed routes may use Relay credentials, including in daemon mode.
pub(crate) fn provider_route_allows_relay_auth(path: &str) -> bool {
    let path = path.split_once('?').map_or(path, |(path, _)| path);
    ProviderRoute::from_path(path).is_some_and(ProviderRoute::allows_relay_auth)
}

/// Whether a path is a Gemini `generateContent` or `streamGenerateContent` request, by the gateway's
/// strict model and action parser.
pub(crate) fn is_gemini_generate_content_path(path: &str) -> bool {
    routes::gemini_model_and_action(path).is_some()
}

pub(crate) fn daemon_allows_environment_provider_auth(headers: &HeaderMap) -> bool {
    !headers.contains_key(crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER)
}

/// Returns the exact credential-safe request-header view exposed to daemon-worker middleware.
///
/// The worker uses this same view when applying middleware diffs to the original `HeaderMap`, so
/// headers hidden from middleware remain opaque and unchanged while unmodified multi-value
/// headers retain their original representation.
pub(crate) fn daemon_observable_headers(headers: &HeaderMap) -> serde_json::Map<String, Value> {
    response::observable_headers(headers)
}

#[cfg(test)]
#[path = "../../tests/coverage/shared/gateway_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../../tests/coverage/shared/gateway_receipts_tests.rs"]
mod receipt_tests;

const INTERNAL_DISPATCH_URL_HEADER: &str = "x-nemo-relay-internal-dispatch-url";
const INTERNAL_DISPATCH_ROUTE_HEADER: &str = "x-nemo-relay-internal-dispatch-route";
const INTERNAL_DISPATCH_BACKEND_HEADER: &str = "x-nemo-relay-internal-dispatch-backend";
const INTERNAL_RETRY_AWARE_HEADER: &str = "x-nemo-relay-internal-retry-aware";
const MAX_UPSTREAM_ERROR_BODY_BYTES: usize = 64 * 1024;
const CAPTURED_UPSTREAM_FAILURE_PREFIX: &str = "nemo-relay-gateway-upstream-attempt:";

/// Runs an authenticated daemon request through the same execution chain as the gateway.
/// The worker strips hop credentials and untrusted dispatch controls before calling this.
pub(crate) async fn daemon_execute(
    state: AppState,
    request: Request<Body>,
    operational: OperationalContext,
) -> Result<Response<Body>, CliError> {
    let path = request.uri().path().to_owned();
    let authorization = crate::provider_auth::ProviderRequestAuthorization {
        source_credential:
            crate::provider_auth::SourceCredentialDisposition::RelayProxyCredential {
                provider_credential_present: crate::provider_auth::has_provider_credential(
                    request.headers(),
                ),
            },
        allow_environment_provider_auth: daemon_allows_environment_provider_auth(request.headers()),
    };
    let deadline = state
        .config
        .response_timeout()
        .map(|timeout| tokio::time::Instant::now() + timeout);
    let mut prepared = before_deadline(
        deadline,
        prepare_gateway_request(&state.config, request, authorization, &path),
    )
    .await??;
    let start = take_llm_gateway_start(&mut prepared);
    let prep = before_deadline(
        deadline,
        state
            .sessions
            .prepare_gateway_call(&prepared.headers, start),
    )
    .await??;
    run_managed_gateway(state, prepared, prep, operational, deadline).await
}

fn response_head_timeout() -> CliError {
    CliError::Launch("provider response-head timeout".into())
}

/// Marks a buffered call as cancelled when the client disconnects before it completes.
///
/// `marker` is declared before `future`, so it is dropped first: a client disconnect sets the flag
/// before the call's completion guard runs, while a deadline drop inside `future` leaves it unset.
struct CancelOnDrop<F> {
    marker: CancelMarker,
    future: std::pin::Pin<Box<F>>,
}

struct CancelMarker {
    cancelled: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
}

impl Drop for CancelMarker {
    fn drop(&mut self) {
        if let Some(cancelled) = self.cancelled.take() {
            cancelled.store(true, std::sync::atomic::Ordering::SeqCst);
        }
    }
}

impl<F> CancelOnDrop<F> {
    fn new(cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>, future: F) -> Self {
        Self {
            marker: CancelMarker {
                cancelled: Some(cancelled),
            },
            future: Box::pin(future),
        }
    }
}

impl<F: std::future::Future> std::future::Future for CancelOnDrop<F> {
    type Output = F::Output;

    fn poll(
        mut self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Self::Output> {
        let output = std::task::ready!(self.future.as_mut().poll(cx));
        self.marker.cancelled = None;
        std::task::Poll::Ready(output)
    }
}

async fn before_deadline<F: std::future::Future>(
    deadline: Option<tokio::time::Instant>,
    future: F,
) -> Result<F::Output, CliError> {
    match deadline {
        Some(deadline) => tokio::time::timeout_at(deadline, future)
            .await
            .map_err(|_| response_head_timeout()),
        None => Ok(future.await),
    }
}

/// Proxies supported LLM API requests through NeMo Relay's managed execution pipeline.
///
/// The gateway buffers the inbound body once, opens a managed LLM call against the resolved
/// session, and lets the runtime own the start/end events. Provider routes that have a built-in
/// codec round-trip the response through the codec so observability records the same annotated
/// response shape as direct in-process calls; routes without a codec still emit raw JSON to the
/// runtime so the LLM scope is preserved.
///
/// Streaming responses are decoded into per-event JSON values, fed through the runtime collector,
/// and re-encoded as SSE frames for the client. This Option B approach (re-encode) keeps the
/// runtime in the streaming hot path so chunk-level observability matches non-streaming output;
/// the trade-off is one extra JSON parse + serialize per chunk versus the alternative byte-tee
/// design that splits a raw byte stream between client and runtime.
pub(crate) async fn passthrough(
    State(state): State<AppState>,
    mut request: Request<Body>,
) -> Result<Response<Body>, CliError> {
    state.touch();
    let operational = OperationalContext::new_gateway(request.headers_mut());
    let request_path = request.uri().path().to_string();
    let (authorization, provider_path) =
        state.authorize_provider_request(request.headers_mut(), &request_path)?;
    state.require_ready_workers()?;
    let mut prepared = match prepare_gateway_request(
        &state.config,
        request,
        authorization,
        &provider_path,
    )
    .await
    {
        Ok(prepared) => prepared,
        Err(error) => {
            if matches!(error, CliError::PayloadTooLarge(_)) {
                operational::limit_exceeded(
                    &operational,
                    "gateway",
                    "max_passthrough_body_bytes",
                    state.config.max_passthrough_body_bytes,
                );
            }
            return Err(error);
        }
    };
    let start = take_llm_gateway_start(&mut prepared);
    let prep = state
        .sessions
        .prepare_gateway_call(&prepared.headers, start)
        .await?;
    run_managed_gateway(state, prepared, prep, operational, None).await
}

/// Upgrades an authorized provider WebSocket without entering the managed LLM pipeline.
pub(crate) async fn websocket_passthrough(
    State(state): State<AppState>,
    mut request: Request<Body>,
) -> Result<Response<Body>, CliError> {
    state.touch();
    let path = request.uri().path().to_owned();
    let (authorization, path) = state.authorize_provider_request(request.headers_mut(), &path)?;
    if !websocket::supported_path(&path) {
        return Err(CliError::InvalidPayload(
            "unsupported WebSocket path".into(),
        ));
    }
    let extensions = std::mem::take(request.extensions_mut());
    let prepared = prepare_gateway_request(&state.config, request, authorization, &path).await?;
    if reqwest::Url::parse(&prepared.upstream_url)
        .is_ok_and(|url| crate::configuration::remote_http(&url))
    {
        return Err(CliError::InvalidPayload("remote HTTP model opt-in supports HTTP requests and SSE only; WebSocket upstreams require HTTPS or loopback".into()));
    }
    let headers = inject_provider_auth(
        state
            .http
            .get(&prepared.upstream_url)
            .headers(prepared.headers.clone()),
        prepared.provider,
        prepared.authorization.allow_environment_provider_auth,
        &state.config,
    )
    .await?
    .headers()
    .clone();
    let mut request = Request::new(Body::empty());
    *request.method_mut() = prepared.method;
    *request.headers_mut() = headers;
    *request.extensions_mut() = extensions;
    websocket::forward_to_provider(
        prepared.client_named_upstream,
        prepared.authorization.allow_environment_provider_auth
            && prepared.provider.has_helper(&state.config),
        request,
        &prepared.upstream_url,
        state.hold_websocket(),
        &state.config,
        std::future::pending(),
    )
    .await
    .map_err(|e| CliError::Launch(e.to_string()))
}

/// Transparently proxies compaction, image generation, and voice call setup without emitting LLM events.
///
/// These APIs do not use the managed text-generation request and response schemas.
pub(crate) async fn unmanaged_passthrough(
    State(state): State<AppState>,
    mut request: Request<Body>,
) -> Result<Response<Body>, CliError> {
    state.touch();
    let operational = OperationalContext::new_gateway(request.headers_mut());
    let request_path = request.uri().path().to_string();
    let (authorization, provider_path) =
        state.authorize_provider_request(request.headers_mut(), &request_path)?;
    let prepared = match prepare_gateway_request(
        &state.config,
        request,
        authorization,
        &provider_path,
    )
    .await
    {
        Ok(prepared) => prepared,
        Err(error) => {
            if matches!(error, CliError::PayloadTooLarge(_)) {
                operational::limit_exceeded(
                    &operational,
                    "gateway",
                    "max_passthrough_body_bytes",
                    state.config.max_passthrough_body_bytes,
                );
            }
            return Err(error);
        }
    };
    run_unmanaged_gateway(state, prepared, Some(operational)).await
}

/// Exact failure material from one ordinary upstream attempt.
///
/// Failures use typed upstream errors for telemetry. Ordinary attempts also
/// keep their original HTTP bytes and multi-value headers so
/// the selected attempt can be relayed without a shared last-write-wins slot.
enum CapturedUpstreamFailure {
    Response {
        status: StatusCode,
        headers: HeaderMap,
        bytes: Bytes,
    },
    Transport(reqwest::Error),
    Authentication(CliError),
    /// The provider answered with a success status, then its stream failed or was malformed.
    StreamFailed,
}

#[derive(Default)]
struct CapturedUpstreamFailures {
    entries: Mutex<HashMap<uuid::Uuid, CapturedUpstreamFailure>>,
}

impl CapturedUpstreamFailures {
    fn capture(&self, failure: CapturedUpstreamFailure) -> FlowError {
        let source = match &failure {
            CapturedUpstreamFailure::Response {
                status,
                headers,
                bytes,
            } => FlowError::Upstream(if status.is_success() {
                invalid_json_failure(headers)
            } else {
                let mut failure = http_failure(*status, headers, bytes);
                failure.body = provider_error_reason(bytes);
                failure
            }),
            CapturedUpstreamFailure::Transport(error) => {
                FlowError::Upstream(transport_failure(error))
            }
            CapturedUpstreamFailure::Authentication(error) => {
                FlowError::Internal(error.to_string())
            }
            CapturedUpstreamFailure::StreamFailed => {
                upstream_stream_error(FlowError::Internal("upstream stream failed".into()))
            }
        };
        self.capture_with_source(failure, source)
    }

    /// Captures a failure while keeping the source error text for telemetry.
    fn capture_with_source(
        &self,
        failure: CapturedUpstreamFailure,
        source: FlowError,
    ) -> FlowError {
        let marker = self.marker(failure);
        match source {
            FlowError::Upstream(mut failure) => {
                // Captured headers belong only to the client response, not managed diagnostics.
                failure.headers.clear();
                failure.body = format!("{} ({marker})", failure.body);
                FlowError::Upstream(failure)
            }
            FlowError::Internal(message) => FlowError::Internal(format!("{message} ({marker})")),
            other => FlowError::Internal(format!("{other} ({marker})")),
        }
    }

    fn marker(&self, failure: CapturedUpstreamFailure) -> String {
        let token = uuid::Uuid::now_v7();
        self.entries
            .lock()
            .expect("captured upstream failures lock poisoned")
            .insert(token, failure);
        format!("{CAPTURED_UPSTREAM_FAILURE_PREFIX}{token}")
    }

    /// Takes the single distinct captured attempt named in a worker-wrapped error.
    ///
    /// Repeated mentions of the same token are allowed in gRPC error dumps.
    /// Ambiguous messages leave every captured failure available for later retrieval.
    /// Malformed or foreign references must not be discarded to resolve an ambiguity.
    fn take(&self, error: &FlowError) -> Option<CapturedUpstreamFailure> {
        let message = match error {
            FlowError::Internal(message) => message,
            FlowError::Upstream(failure) => &failure.body,
            _ => return None,
        };
        let mut entries = self
            .entries
            .lock()
            .expect("captured upstream failures lock poisoned");
        let mut tokens = message
            .split(CAPTURED_UPSTREAM_FAILURE_PREFIX)
            .skip(1)
            .map(|suffix| {
                suffix
                    .split(|c: char| !c.is_alphanumeric() && c != '-' && c != '_')
                    .next()?
                    .parse::<uuid::Uuid>()
                    .ok()
            });
        let token = tokens.next()??;
        if tokens.any(|other| other != Some(token)) {
            return None;
        }
        entries.remove(&token)
    }
}

type CapturedUpstreamFailuresRef = Arc<CapturedUpstreamFailures>;

/// Provider headers from the successful attempts of one gateway call.
///
/// Each attempt is keyed by what it produced: its JSON for a buffered call, its first event for
/// a stream. The client response uses the attempts whose key equals what the gateway actually
/// returns. When several attempts match, or a rewritten response matches none, only headers
/// that every candidate sent with the same values are relayed, so a header never comes from
/// the wrong attempt.
#[derive(Default)]
struct CapturedUpstreamSuccesses {
    entries: Mutex<Vec<CapturedUpstreamSuccess>>,
}

struct CapturedUpstreamSuccess {
    key: Option<Value>,
    headers: HeaderMap,
}

impl CapturedUpstreamSuccesses {
    fn capture(&self, key: Option<Value>, headers: HeaderMap) -> usize {
        let mut entries = self
            .entries
            .lock()
            .expect("captured upstream successes lock poisoned");
        entries.push(CapturedUpstreamSuccess { key, headers });
        entries.len() - 1
    }

    fn set_key(&self, index: usize, key: Value) {
        if let Some(entry) = self
            .entries
            .lock()
            .expect("captured upstream successes lock poisoned")
            .get_mut(index)
        {
            entry.key = Some(key);
        }
    }

    /// Returns the client headers for `returned`, with the gateway's own content type.
    fn response_headers(&self, returned: Option<&Value>, content_type: &'static str) -> HeaderMap {
        let mut entries = self
            .entries
            .lock()
            .expect("captured upstream successes lock poisoned");
        let mut candidates: Vec<usize> = returned
            .map(|returned| {
                (0..entries.len())
                    .filter(|&index| entries[index].key.as_ref() == Some(returned))
                    .collect()
            })
            .unwrap_or_default();
        if candidates.is_empty() {
            candidates = (0..entries.len()).collect();
        }
        let mut headers = match candidates.as_slice() {
            [] => HeaderMap::new(),
            [only] => std::mem::take(&mut entries[*only].headers),
            [first, rest @ ..] => {
                let mut shared = HeaderMap::new();
                for name in entries[*first].headers.keys() {
                    let values: Vec<_> = entries[*first].headers.get_all(name).iter().collect();
                    let agreed = rest.iter().all(|&other| {
                        entries[other]
                            .headers
                            .get_all(name)
                            .iter()
                            .collect::<Vec<_>>()
                            == values
                    });
                    if agreed {
                        for value in values {
                            shared.append(name.clone(), value.clone());
                        }
                    }
                }
                shared
            }
        };
        // Relay's own control headers (for example the worker route failure signal) must
        // never be taken from a provider, as every worker forwarding path already ensures.
        let private: Vec<_> = headers
            .keys()
            .filter(|name| name.as_str().starts_with("x-nemo-relay-"))
            .cloned()
            .collect();
        for name in private {
            headers.remove(name);
        }
        // The gateway re-encodes the body, so the provider's body headers no longer apply.
        headers.remove(http::header::CONTENT_TYPE);
        headers.remove(http::header::CONTENT_ENCODING);
        headers.remove("content-digest");
        headers.remove("repr-digest");
        headers.insert(
            http::header::CONTENT_TYPE,
            HeaderValue::from_static(content_type),
        );
        headers
    }
}

type CapturedUpstreamSuccessesRef = Arc<CapturedUpstreamSuccesses>;

type FirstEventObserver = Box<dyn FnOnce(&Value) + Send>;

/// Hands the first successful event of a stream to an observer, without changing close
/// semantics.
struct FirstEventTap {
    inner: LlmJsonStream,
    observer: Option<FirstEventObserver>,
}

impl FirstEventTap {
    fn wrap(inner: LlmJsonStream, observer: FirstEventObserver) -> LlmJsonStream {
        LlmJsonStream::from_closeable(Self {
            inner,
            observer: Some(observer),
        })
    }
}

impl futures_util::Stream for FirstEventTap {
    type Item = Result<Value, FlowError>;

    fn poll_next(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let polled = std::pin::Pin::new(&mut this.inner).poll_next(cx);
        if let std::task::Poll::Ready(Some(Ok(event))) = &polled
            && let Some(observer) = this.observer.take()
        {
            observer(event);
        }
        polled
    }
}

impl LlmStreamInner for FirstEventTap {
    fn cancel(self: std::pin::Pin<&mut Self>) {
        self.get_mut().inner.cancel();
    }

    fn terminalize(self: std::pin::Pin<&mut Self>) {
        self.get_mut().inner.terminalize();
    }

    fn close(
        self: std::pin::Pin<&mut Self>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<(), FlowError>> + Send + '_>>
    {
        Box::pin(self.get_mut().inner.close())
    }
}

/// Classifies provider validation errors while forwarding stream cleanup.
struct ProviderStreamErrors {
    inner: LlmJsonStream,
    // Gemini stream failures are described without the provider's own text.
    gemini: bool,
}

impl futures_util::Stream for ProviderStreamErrors {
    type Item = Result<Value, FlowError>;

    fn poll_next(
        self: std::pin::Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let classify: fn(FlowError) -> FlowError = if this.gemini {
            provider_event_error
        } else {
            upstream_stream_error
        };
        std::pin::Pin::new(&mut this.inner)
            .poll_next(cx)
            .map(|item| item.map(|item| item.map_err(classify)))
    }
}

impl LlmStreamInner for ProviderStreamErrors {
    fn cancel(self: std::pin::Pin<&mut Self>) {
        self.get_mut().inner.cancel();
    }

    fn terminalize(self: std::pin::Pin<&mut Self>) {
        self.get_mut().inner.terminalize();
    }

    fn close(
        self: std::pin::Pin<&mut Self>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<(), FlowError>> + Send + '_>>
    {
        Box::pin(self.get_mut().inner.close())
    }
}

// Runs the managed pipeline for a prepared gateway request. Streaming and non-streaming branches
// share the same prep + codec dispatch but diverge in how the runtime drives the upstream call.
async fn run_managed_gateway(
    state: AppState,
    prepared: PreparedGatewayRequest,
    prep: GatewayCallPrep,
    operational: OperationalContext,
    deadline: Option<tokio::time::Instant>,
) -> Result<Response<Body>, CliError> {
    let operational = operational.with_session(prep.session_id.clone());
    let mut guard = GatewayCallGuard::new(
        state.sessions.clone(),
        prep.context.clone(),
        None,
        prep.session_finish,
        operational.clone(),
    );
    let codecs = codecs_for_route(prepared.provider);
    if prepared.streaming {
        run_managed_streaming(state, prepared, prep, codecs, operational, guard, deadline).await
    } else {
        let cancelled = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let result = CancelOnDrop::new(
            cancelled.clone(),
            before_deadline(
                deadline,
                run_managed_buffered(state, prepared, prep, codecs, operational, cancelled),
            ),
        )
        .await?;
        guard.finish().await;
        result
    }
}

async fn run_unmanaged_gateway(
    state: AppState,
    mut prepared: PreparedGatewayRequest,
    operational: Option<OperationalContext>,
) -> Result<Response<Body>, CliError> {
    websocket::strip_private_headers(&mut prepared.headers, false);
    if prepared.streaming {
        return passthrough_streaming(state, prepared, operational).await;
    }
    let response = forward_upstream_request(
        upstream_client(&state, prepared.client_named_upstream),
        &state.http_helper,
        &state.http_plaintext,
        UpstreamForwardRequest {
            method: &prepared.method,
            url: &prepared.upstream_url,
            body_bytes: &prepared.body_bytes,
            headers: &prepared.headers,
            effective_request: None,
            source_body: None,
            forwarding: ProviderForwarding::new(
                prepared.provider,
                prepared.authorization,
                &state.config,
            ),
            operational: operational.as_ref(),
            streaming: false,
        },
    )
    .await?;
    let status = response.status();
    let headers = response_headers(response.headers());
    if !status.is_success()
        && let Some(operational) = operational.as_ref()
    {
        operational::upstream_status(operational, status.as_u16());
    }
    let bytes = match diagnostic_response_body(response).await {
        Ok(bytes) => bytes,
        Err(error) => {
            if let Some(operational) = operational.as_ref() {
                operational::upstream_failed(operational, "response_read");
            }
            return Err(CliError::from(error));
        }
    };
    if let Some(operational) = operational.as_ref() {
        operational::upstream_completed(operational, false);
    }
    build_response(status, headers, Body::from(bytes))
}

// Codecs registered for each managed provider route. Routes that emit LLM events but lack a typed
// codec (count_tokens) return `None` so the runtime still wraps the call but skips annotation.
struct RouteCodecs {
    request: Option<Arc<dyn LlmCodec>>,
    streaming: Option<Box<dyn StreamingCodec>>,
    response: Option<Arc<dyn LlmResponseCodec>>,
    source_body: SourceRequestBody,
}

// Retain the consumed source content only while upstream execution can retry. Queued
// event codecs hold weak references so middleware publication cannot prolong its lifetime.
#[derive(Clone, Default)]
struct SourceRequestBody(Arc<OnceLock<Value>>);

impl SourceRequestBody {
    fn matches(&self, content: &Value) -> bool {
        !content.is_null() && self.0.get().is_some_and(|source| source == content)
    }
}

struct GatewayRequestCodec {
    inner: Arc<dyn LlmCodec>,
    source_body: Weak<OnceLock<Value>>,
}

impl LlmCodec for GatewayRequestCodec {
    fn redaction(&self) -> Option<&dyn nemo_relay_types::codec::redaction::LlmRequestRedaction> {
        self.inner.redaction()
    }

    fn codec_identity(&self) -> LlmCodecIdentity {
        self.inner.codec_identity()
    }

    fn decode(&self, request: &LlmRequest) -> nemo_relay_types::error::Result<AnnotatedLlmRequest> {
        self.inner.decode(request)
    }

    fn encode(
        &self,
        annotated: &AnnotatedLlmRequest,
        original: &LlmRequest,
    ) -> nemo_relay_types::error::Result<LlmRequest> {
        let baseline = self.inner.decode(original)?;
        self.encode_with_baseline(annotated, original, &baseline)
    }

    fn encode_with_baseline(
        &self,
        annotated: &AnnotatedLlmRequest,
        original: &LlmRequest,
        baseline: &AnnotatedLlmRequest,
    ) -> nemo_relay_types::error::Result<LlmRequest> {
        let original_streaming = baseline.stream.unwrap_or(false);
        let edited_streaming = annotated.stream.unwrap_or(false);
        if edited_streaming != original_streaming {
            return Err(FlowError::InvalidArgument(
                "gateway request interceptors cannot change stream mode; preserve the original stream value"
                    .into(),
            ));
        }
        self.inner
            .encode_with_baseline(annotated, original, baseline)
    }

    fn encode_owned_with_baseline(
        &self,
        annotated: &AnnotatedLlmRequest,
        original: LlmRequest,
        baseline: &AnnotatedLlmRequest,
    ) -> nemo_relay_types::error::Result<LlmRequest> {
        let mut encoded = self.encode_with_baseline(annotated, &original, baseline)?;
        encoded.headers.extend(original.headers);
        if encoded.content == original.content
            && let Some(source_body) = self.source_body.upgrade()
        {
            let _ = source_body.set(original.content);
        }
        Ok(encoded)
    }
}

fn codecs_for_route(route: ProviderRoute) -> RouteCodecs {
    let source_body = SourceRequestBody::default();
    match route.provider_surface() {
        Some(surface) => RouteCodecs {
            request: Some(Arc::new(GatewayRequestCodec {
                inner: build_request_codec(surface),
                source_body: Arc::downgrade(&source_body.0),
            })),
            streaming: Some(build_streaming_codec(surface)),
            response: Some(build_response_codec(surface)),
            source_body,
        },
        None => RouteCodecs {
            request: None,
            streaming: None,
            response: None,
            source_body,
        },
    }
}

// Runs a non-streaming gateway request through `llm_call_execute`. The runtime handles start/end
// events and codec annotation; the gateway only sends the upstream request and parses its JSON.
async fn run_managed_buffered(
    state: AppState,
    prepared: PreparedGatewayRequest,
    prep: GatewayCallPrep,
    codecs: RouteCodecs,
    operational: OperationalContext,
    cancelled: std::sync::Arc<std::sync::atomic::AtomicBool>,
) -> Result<Response<Body>, CliError> {
    let upstream_failures = Arc::new(CapturedUpstreamFailures::default());
    let upstream_successes = Arc::new(CapturedUpstreamSuccesses::default());
    let func = build_buffered_func(
        state.clone(),
        &prepared,
        codecs.source_body,
        upstream_failures.clone(),
        upstream_successes.clone(),
        operational.clone(),
    );
    let GatewayCallPrep {
        context,
        scope_stack,
        session_id: _,
        provider_name,
        request,
        parent,
        attributes,
        metadata,
        model_name,
        owner_subagent_id: _,
        record_task_response,
        session_finish: _,
    } = prep;
    let provider_for_event = provider_name.clone();
    let params = LlmCallExecuteParams::builder()
        .name(provider_for_event)
        .request(request)
        .func(func)
        .parent_opt(parent)
        .attributes(attributes)
        .metadata(metadata)
        .model_name_opt(model_name)
        .codec_opt(codecs.request)
        .response_codec_opt(codecs.response)
        .build();
    let (telemetry_sender, telemetry_receiver) = if record_task_response {
        let (sender, receiver) = oneshot::channel();
        (Some(sender), Some(receiver))
    } else {
        (None, None)
    };
    let result = TASK_SCOPE_STACK
        .scope(scope_stack, async move {
            execute_buffered_with_telemetry(params, cancelled, telemetry_sender).await
        })
        .await;
    match result {
        Ok(response_json) => {
            operational::upstream_completed(&operational, false);
            let headers =
                upstream_successes.response_headers(Some(&response_json), "application/json");
            let response_body = Body::from(response_json.to_string());
            if record_task_response {
                state
                    .sessions
                    .record_gateway_response_hints(
                        &context,
                        Cow::Owned(response_json),
                        telemetry_receiver,
                    )
                    .await;
            }
            build_response(StatusCode::OK, headers, response_body)
        }
        Err(error) => {
            if let Some(failure) = upstream_failures.take(&error) {
                return selected_upstream_failure(failure);
            }
            operational::upstream_failed(&operational, "runtime");
            Err(translate_runtime_error(error))
        }
    }
}

// Builds the managed-execution callback for a non-streaming route. Every failure carries either
// retry-routing data or an opaque token for that exact attempt, so concurrent attempts cannot
// overwrite one another's transport metadata.
fn build_buffered_func(
    state: AppState,
    prepared: &PreparedGatewayRequest,
    source_body: SourceRequestBody,
    upstream_failures: CapturedUpstreamFailuresRef,
    upstream_successes: CapturedUpstreamSuccessesRef,
    operational: OperationalContext,
) -> LlmExecutionNextFn {
    let http = upstream_client(&state, prepared.client_named_upstream).clone();
    let helper_http = state.http_helper.clone();
    let plaintext_http = state.http_plaintext.clone();
    let method = prepared.method.clone();
    let url = prepared.upstream_url.clone();
    let body_bytes = prepared.body_bytes.clone();
    let headers = prepared.headers.clone();
    let forwarding =
        ProviderForwarding::new(prepared.provider, prepared.authorization, &state.config);
    Arc::new(move |request| {
        let http = http.clone();
        let helper_http = helper_http.clone();
        let plaintext_http = plaintext_http.clone();
        let forwarding = forwarding.clone();
        let method = method.clone();
        let url = url.clone();
        let body_bytes = body_bytes.clone();
        let headers = headers.clone();
        let upstream_failures = upstream_failures.clone();
        let upstream_successes = upstream_successes.clone();
        let operational = operational.clone();
        let source_body = source_body.clone();
        Box::pin(async move {
            let retry_aware = retry_aware_dispatch(&request);
            let response = match forward_upstream_request(
                &http,
                &helper_http,
                &plaintext_http,
                UpstreamForwardRequest {
                    method: &method,
                    url: &url,
                    body_bytes: &body_bytes,
                    headers: &headers,
                    effective_request: Some(&request),
                    source_body: Some(&source_body),
                    forwarding,
                    operational: Some(&operational),
                    streaming: false,
                },
            )
            .await
            {
                Ok(response) => response,
                Err(CliError::Upstream(error)) if retry_aware => {
                    return Err(FlowError::Upstream(transport_failure(&error)));
                }
                Err(CliError::Upstream(error)) => {
                    return Err(
                        upstream_failures.capture(CapturedUpstreamFailure::Transport(error))
                    );
                }
                Err(error) => {
                    return Err(
                        upstream_failures.capture(CapturedUpstreamFailure::Authentication(error))
                    );
                }
            };
            let status = response.status();
            if !status.is_success() {
                operational::upstream_status(&operational, status.as_u16());
            }
            let response_headers = response_headers(response.headers());
            let bytes = match diagnostic_response_body(response).await {
                Ok(bytes) => bytes,
                Err(error) if retry_aware => {
                    operational::upstream_failed(&operational, "response_read");
                    return Err(FlowError::Upstream(transport_failure(&error)));
                }
                Err(error) => {
                    operational::upstream_failed(&operational, "response_read");
                    return Err(
                        upstream_failures.capture(CapturedUpstreamFailure::Transport(error))
                    );
                }
            };
            if !status.is_success() {
                if retry_aware {
                    return Err(FlowError::Upstream(http_failure(
                        status,
                        &response_headers,
                        &bytes,
                    )));
                }
                return Err(
                    upstream_failures.capture(CapturedUpstreamFailure::Response {
                        status,
                        headers: response_headers,
                        bytes,
                    }),
                );
            }
            match serde_json::from_slice::<Value>(&bytes) {
                Ok(response) => {
                    upstream_successes.capture(Some(response.clone()), response_headers);
                    Ok(response)
                }
                Err(_) if retry_aware => {
                    Err(FlowError::Upstream(invalid_json_failure(&response_headers)))
                }
                Err(_) => Err(
                    upstream_failures.capture(CapturedUpstreamFailure::Response {
                        status,
                        headers: response_headers,
                        bytes,
                    }),
                ),
            }
        })
    })
}

/// Runs a gateway stream through its provider codec and the managed LLM lifecycle.
///
/// The codec checks completion before the runtime finalizes the call. The gateway then
/// encodes each parsed event as an SSE frame for the client.
async fn run_managed_streaming(
    state: AppState,
    prepared: PreparedGatewayRequest,
    prep: GatewayCallPrep,
    codecs: RouteCodecs,
    operational: OperationalContext,
    mut guard: GatewayCallGuard,
    deadline: Option<tokio::time::Instant>,
) -> Result<Response<Body>, CliError> {
    let upstream_failures = Arc::new(CapturedUpstreamFailures::default());
    let upstream_successes = Arc::new(CapturedUpstreamSuccesses::default());
    let func = build_streaming_func(
        state.clone(),
        &prepared,
        codecs.source_body,
        upstream_failures.clone(),
        upstream_successes.clone(),
        operational.clone(),
    );
    let provider_route = prepared.provider;
    let stream_format = prepared.stream_format;

    // Streaming routes that lack a codec fall back to byte passthrough. The runtime requires a
    // collector and finalizer for managed streaming, so without a codec we cannot use the managed
    // pipeline. This keeps non-LLM streaming paths working while typed codecs remain optional.
    let Some(streaming_codec) = codecs.streaming else {
        guard.finish().await;
        return before_deadline(
            deadline,
            passthrough_streaming(state, prepared, Some(operational)),
        )
        .await?;
    };
    let streaming_codec: Arc<dyn StreamingCodec> = Arc::from(streaming_codec);
    let codec_for_stream = Arc::clone(&streaming_codec);
    let func: LlmStreamExecutionNextFn = Arc::new(move |request| {
        let future = func(request);
        let codec = Arc::clone(&codec_for_stream);
        Box::pin(async move {
            // Only provider/codec errors are classified here; middleware errors outside
            // this callback retain their original runtime classification.
            Ok(LlmJsonStream::from_closeable(ProviderStreamErrors {
                gemini: provider_route.is_gemini(),
                inner: codec.validate_stream(future.await?),
            }))
        })
    });
    let collector = streaming_codec.collector();
    let borrowed_collector = streaming_codec.borrowed_collector();
    // Gemini's collector rejects provider error events and malformed chunks. They are provider
    // failures, so they are classified as upstream errors, like errors from the stream itself.
    let (collector, borrowed_collector) = if provider_route.is_gemini() {
        let mut collector = collector;
        let collector: nemo_relay_types::api::runtime::LlmCollectorFn =
            Box::new(move |event| collector(event).map_err(provider_event_error));
        let borrowed_collector = borrowed_collector.map(|mut borrowed| {
            Box::new(move |event: &Value| borrowed(event).map_err(provider_event_error))
                as nemo_relay_types::api::runtime::LlmBorrowedCollectorFn
        });
        (collector, borrowed_collector)
    } else {
        (collector, borrowed_collector)
    };
    let finalizer = streaming_codec.finalizer();

    let GatewayCallPrep {
        context,
        scope_stack,
        session_id: _,
        provider_name,
        request,
        parent,
        attributes,
        metadata,
        model_name,
        owner_subagent_id: _,
        record_task_response,
        session_finish: _,
    } = prep;
    let (telemetry_sender, telemetry_receiver) = if record_task_response {
        let (sender, receiver) = oneshot::channel();
        (Some(sender), Some(receiver))
    } else {
        (None, None)
    };
    let (finalizer, response_completion, response_ready) = gateway_response_completion(
        state.sessions.clone(),
        context,
        record_task_response,
        finalizer,
        telemetry_receiver,
    );
    let params = LlmStreamCallExecuteParams::builder()
        .name(provider_name)
        .request(request)
        .func(func)
        .collector(collector)
        .borrowed_collector_opt(borrowed_collector)
        .finalizer(finalizer)
        .parent_opt(parent)
        .attributes(attributes)
        .metadata(metadata)
        .model_name_opt(model_name)
        .codec_opt(codecs.request)
        .response_codec_opt(codecs.response)
        .build();
    let json_stream_result = before_deadline(
        deadline,
        TASK_SCOPE_STACK.scope(scope_stack, async move {
            execute_with_telemetry(params, response_completion, telemetry_sender).await
        }),
    )
    .await;
    let json_stream = match json_stream_result {
        Ok(Ok(json_stream)) => json_stream,
        Ok(Err(error)) => {
            guard.finish().await;
            if let Some(failure) = upstream_failures.take(&error) {
                return selected_upstream_failure(failure);
            }
            operational::upstream_failed(&operational, "runtime");
            return Err(translate_runtime_error(error));
        }
        Err(timeout) => {
            operational::upstream_failed(&operational, "response_head_timeout");
            guard.finish().await;
            return Err(timeout);
        }
    };
    guard.operational = operational;
    guard.response_ready = Some(response_ready);
    let returned_first_event = Arc::new(Mutex::new(None::<Value>));
    let record_returned = Arc::clone(&returned_first_event);
    let json_stream = FirstEventTap::wrap(
        json_stream,
        Box::new(move |event| {
            *record_returned
                .lock()
                .expect("returned first event lock poisoned") = Some(event.clone());
        }),
    );
    let body = match prepare_streaming_response_body(
        json_stream,
        provider_route,
        stream_format,
        guard,
        deadline,
    )
    .await
    {
        Ok(body) => body,
        Err(CliError::Flow(error)) => {
            if let Some(failure) = upstream_failures.take(&error) {
                if matches!(failure, CapturedUpstreamFailure::StreamFailed) {
                    // The provider already answered 200, so keep it and report the failure
                    // in-band, matching failures after the first event.
                    let body = Body::from(stream_failure_body(provider_route, stream_format));
                    let headers = upstream_successes
                        .response_headers(None, stream_content_type(stream_format));
                    return build_response(StatusCode::OK, headers, body);
                }
                return selected_upstream_failure(failure);
            }
            return Err(translate_runtime_error(error));
        }
        Err(error) => return Err(error),
    };
    // Match the first event the client receives, so replayed or pre-read streams still pick
    // the attempt that produced it. Later retries can't change headers already sent.
    let returned_first_event = returned_first_event
        .lock()
        .expect("returned first event lock poisoned")
        .take();
    let headers = upstream_successes.response_headers(
        returned_first_event.as_ref(),
        stream_content_type(stream_format),
    );

    build_response(StatusCode::OK, headers, body)
}

// Borrow the aggregate before runtime sanitization. Complete session bookkeeping
// inline when uncontended, so client completion does not queue behind unrelated
// response annotation. The observer retains the async fallback for busy sessions.
fn gateway_response_completion(
    sessions: SessionManager,
    context: GatewayCallContext,
    record_task_response: bool,
    finalizer: LlmFinalizerFn,
    telemetry: Option<oneshot::Receiver<ResponseTelemetry>>,
) -> (LlmFinalizerFn, ResponseCompletionFn, oneshot::Receiver<()>) {
    let (ready, receiver) = oneshot::channel();
    let pending = Arc::new(Mutex::new(Some((ready, telemetry))));
    let finalizer_pending = pending.clone();
    let finalizer_sessions = sessions.clone();
    let finalizer_context = context.clone();
    let finalizer: LlmFinalizerFn = Box::new(move || {
        let response = finalizer();
        let mut pending = finalizer_pending
            .lock()
            .expect("stream completion lock poisoned");
        if let Some((_, telemetry)) = pending.as_mut()
            && (!record_task_response
                || finalizer_sessions.try_record_gateway_response_hints(
                    &finalizer_context,
                    &response,
                    telemetry,
                ))
            && let Some((ready, _)) = pending.take()
        {
            let _ = ready.send(());
        }
        response
    });
    let observer: ResponseCompletionFn = Box::new(move |response| {
        let pending = pending
            .lock()
            .expect("stream completion lock poisoned")
            .take();
        Box::pin(async move {
            if let Some((ready, telemetry)) = pending {
                if record_task_response {
                    sessions
                        .record_gateway_response_hints(&context, Cow::Borrowed(response), telemetry)
                        .await;
                }
                let _ = ready.send(());
            }
            Ok(())
        })
    });
    (finalizer, observer, receiver)
}

// Builds the streaming managed-execution callback. Ordinary failures carry typed diagnostics
// and a token for that exact attempt, without publishing a shared last-response slot.
fn build_streaming_func(
    state: AppState,
    prepared: &PreparedGatewayRequest,
    source_body: SourceRequestBody,
    upstream_failures: CapturedUpstreamFailuresRef,
    upstream_successes: CapturedUpstreamSuccessesRef,
    operational: OperationalContext,
) -> LlmStreamExecutionNextFn {
    let http = upstream_client(&state, prepared.client_named_upstream).clone();
    let helper_http = state.http_helper.clone();
    let plaintext_http = state.http_plaintext.clone();
    let method = prepared.method.clone();
    let url = prepared.upstream_url.clone();
    let body_bytes = prepared.body_bytes.clone();
    let headers = prepared.headers.clone();
    let gemini = prepared.provider.is_gemini();
    let stream_format = prepared.stream_format;
    let forwarding =
        ProviderForwarding::new(prepared.provider, prepared.authorization, &state.config);
    Arc::new(move |request| {
        let http = http.clone();
        let helper_http = helper_http.clone();
        let plaintext_http = plaintext_http.clone();
        let forwarding = forwarding.clone();
        let method = method.clone();
        let url = url.clone();
        let body_bytes = body_bytes.clone();
        let headers = headers.clone();
        let upstream_failures = upstream_failures.clone();
        let upstream_successes = upstream_successes.clone();
        let operational = operational.clone();
        let source_body = source_body.clone();
        Box::pin(async move {
            let retry_aware = retry_aware_dispatch(&request);
            let response = match forward_upstream_request(
                &http,
                &helper_http,
                &plaintext_http,
                UpstreamForwardRequest {
                    method: &method,
                    url: &url,
                    body_bytes: &body_bytes,
                    headers: &headers,
                    effective_request: Some(&request),
                    source_body: Some(&source_body),
                    forwarding,
                    operational: Some(&operational),
                    streaming: true,
                },
            )
            .await
            {
                Ok(response) => response,
                Err(CliError::Upstream(error)) if retry_aware => {
                    return Err(FlowError::Upstream(transport_failure(&error)));
                }
                Err(CliError::Upstream(error)) => {
                    return Err(
                        upstream_failures.capture(CapturedUpstreamFailure::Transport(error))
                    );
                }
                Err(error) => {
                    return Err(
                        upstream_failures.capture(CapturedUpstreamFailure::Authentication(error))
                    );
                }
            };
            let status = response.status();
            if !status.is_success() {
                operational::upstream_status(&operational, status.as_u16());
            }
            let response_headers = response_headers(response.headers());
            if !status.is_success() {
                let bytes = match diagnostic_response_body(response).await {
                    Ok(bytes) => bytes,
                    Err(error) if retry_aware => {
                        operational::upstream_failed(&operational, "response_read");
                        return Err(FlowError::Upstream(transport_failure(&error)));
                    }
                    Err(error) => {
                        operational::upstream_failed(&operational, "response_read");
                        return Err(
                            upstream_failures.capture(CapturedUpstreamFailure::Transport(error))
                        );
                    }
                };
                if retry_aware {
                    return Err(FlowError::Upstream(http_failure(
                        status,
                        &response_headers,
                        &bytes,
                    )));
                }
                return Err(
                    upstream_failures.capture(CapturedUpstreamFailure::Response {
                        status,
                        headers: response_headers,
                        bytes,
                    }),
                );
            }
            let index = upstream_successes.capture(None, response_headers);
            let json_stream =
                sse_json_stream(response, operational, stream_format).map(move |item| {
                    item.map_err(|error| {
                        upstream_failures.capture_with_source(
                            CapturedUpstreamFailure::StreamFailed,
                            // Gemini decode errors are described without the provider's bytes.
                            if gemini {
                                provider_event_error(error)
                            } else {
                                upstream_stream_error(error)
                            },
                        )
                    })
                });
            Ok(FirstEventTap::wrap(
                LlmJsonStream::new(json_stream),
                Box::new(move |event| upstream_successes.set_key(index, event.clone())),
            ))
        })
    })
}

// Decodes an upstream SSE byte stream into a stream of parsed `data:` JSON payloads. Frames with no
// `data:` line (heartbeats), comments, and the `data: [DONE]` sentinel are filtered out by the
// shared `SseEventDecoder`. Trailing partial frames are surfaced to the runtime so the collector
// observes whatever the upstream sent before disconnect.
// Decodes an upstream byte stream in the framing the request selected.
enum UpstreamDecoder {
    Sse(nemo_relay_codecs::streaming::SseEventDecoder),
    JsonArray(nemo_relay_codecs::streaming::JsonArrayEventDecoder),
}

impl UpstreamDecoder {
    fn new(format: request::StreamFormat) -> Self {
        match format {
            request::StreamFormat::Sse => Self::Sse(Default::default()),
            request::StreamFormat::JsonArray => Self::JsonArray(Default::default()),
        }
    }

    fn push_bytes_results(&mut self, bytes: &[u8]) -> Vec<Result<Value, FlowError>> {
        match self {
            Self::Sse(decoder) => decoder
                .push_bytes_results(bytes)
                .into_iter()
                .map(|result| result.map(|event| event.data))
                .collect(),
            Self::JsonArray(decoder) => decoder.push_bytes_results(bytes),
        }
    }

    fn finish(self) -> Result<Option<Value>, FlowError> {
        match self {
            Self::Sse(decoder) => decoder.finish().map(|event| event.map(|event| event.data)),
            Self::JsonArray(decoder) => decoder.finish().map(|()| None),
        }
    }
}

fn sse_json_stream(
    response: reqwest::Response,
    operational: OperationalContext,
    format: request::StreamFormat,
) -> LlmJsonStream {
    sse_json_stream_with_thresholds(
        response,
        operational,
        std::time::Duration::from_millis(UPSTREAM_RESPONSE_THRESHOLD_MILLIS),
        std::time::Duration::from_millis(UPSTREAM_STREAM_STALL_THRESHOLD_MILLIS),
        format,
    )
}

fn sse_json_stream_with_thresholds(
    response: reqwest::Response,
    operational: OperationalContext,
    first_event_threshold: std::time::Duration,
    stall_threshold: std::time::Duration,
    format: request::StreamFormat,
) -> LlmJsonStream {
    let mut decoder = UpstreamDecoder::new(format);
    let mut bytes = response.bytes_stream();
    let stream = stream! {
        let mut first_event = true;
        let mut first_event_warned = false;
        let mut last_event_at = tokio::time::Instant::now();
        loop {
            let threshold = if first_event {
                first_event_threshold
            } else {
                stall_threshold
            };
            let already_warned = first_event && first_event_warned;
            let mut next = Box::pin(bytes.next());
            let chunk = if already_warned {
                next.await
            } else {
                let mut deadline = last_event_at + threshold;
                loop {
                    let delay = tokio::time::sleep_until(deadline);
                    tokio::pin!(delay);
                    let chunk = tokio::select! {
                        chunk = &mut next => Some(chunk),
                        _ = &mut delay => None,
                    };
                    if let Some(chunk) = chunk {
                        break chunk;
                    }
                    operational::upstream_delayed(
                        &operational,
                        if first_event {
                            "upstream_first_event_delayed"
                        } else {
                            "upstream_stream_stalled"
                        },
                        threshold.as_millis() as u64,
                    );
                    if first_event {
                        first_event_warned = true;
                        break next.await;
                    }
                    last_event_at = tokio::time::Instant::now();
                    deadline = last_event_at + threshold;
                }
            };
            let Some(chunk) = chunk else {
                break;
            };
            match chunk {
                Ok(buffer) => {
                    for result in decoder.push_bytes_results(&buffer) {
                        match result {
                            Ok(event) => {
                                if first_event {
                                    operational::upstream_first_event(&operational);
                                    first_event = false;
                                }
                                last_event_at = tokio::time::Instant::now();
                                yield Ok(event);
                            }
                            Err(error) => {
                                diag::failure(
                                    Operation::Upstream,
                                    CliFailureCode::UpstreamResponse,
                                    FailureClass::Unknown,
                                );
                                operational::upstream_stream_read_failed(&operational);
                                yield Err(error);
                                return;
                            }
                        }
                    }
                }
                Err(error) => {
                    diag::failure(
                        Operation::Upstream,
                        CliFailureCode::UpstreamResponse,
                        FailureClass::Unknown,
                    );
                    operational::upstream_stream_read_failed(&operational);
                    yield Err(FlowError::Upstream(transport_failure(&error)));
                    return;
                }
            }
        }
        match decoder.finish() {
            Ok(Some(event)) => {
                if first_event {
                    operational::upstream_first_event(&operational);
                }
                yield Ok(event);
            }
            Ok(None) => {}
            Err(error) => {
                diag::failure(
                    Operation::Upstream,
                    CliFailureCode::UpstreamResponse,
                    FailureClass::Unknown,
                );
                operational::upstream_stream_read_failed(&operational);
                yield Err(error);
                return;
            }
        }
        diag::success(Operation::Upstream, SuccessCode::CliUpstreamBodyCompleted);
        operational::upstream_completed(&operational, true);
    };
    LlmJsonStream::new(stream)
}

// Re-encodes a runtime JSON stream as `text/event-stream` frames for the downstream client. Event
// names are reconstructed from the JSON `type` field where providers populate it (Anthropic
// Messages, OpenAI Responses); OpenAI Chat omits the `event:` line and appends the original
// `data: [DONE]` terminator after the runtime stream completes.
async fn prepare_streaming_response_body(
    response_stream: LlmJsonStream,
    route: ProviderRoute,
    format: request::StreamFormat,
    mut guard: GatewayCallGuard,
    deadline: Option<tokio::time::Instant>,
) -> Result<Body, CliError> {
    guard.json_stream = Some(response_stream);
    let first_event = before_deadline(
        deadline,
        guard
            .json_stream
            .as_mut()
            .expect("gateway stream installed")
            .next(),
    )
    .await;
    let first_event = match first_event {
        Ok(Some(Ok(event))) => Some(event),
        Ok(Some(Err(error))) => {
            operational::upstream_failed(&guard.operational, "runtime");
            guard.finish().await;
            return Err(CliError::Flow(error));
        }
        Ok(None) => None,
        Err(timeout) => {
            operational::upstream_failed(&guard.operational, "response_head_timeout");
            guard.finish().await;
            return Err(timeout);
        }
    };
    let response_stream = guard.json_stream.take().expect("gateway stream installed");
    Ok(client_stream_body(
        response_stream,
        route,
        format,
        guard,
        first_event,
    ))
}

fn stream_content_type(format: request::StreamFormat) -> &'static str {
    match format {
        request::StreamFormat::Sse => "text/event-stream",
        request::StreamFormat::JsonArray => "application/json",
    }
}

// Gemini reports errors as a Google API error object.
fn gemini_stream_error() -> Value {
    serde_json::json!({
        "error": {
            "code": 500,
            "message": "NeMo Relay could not complete the response stream.",
            "status": "INTERNAL",
        }
    })
}

// The body for a stream that failed before its first event: an in-band error in the stream's own
// framing.
fn stream_failure_body(route: ProviderRoute, format: request::StreamFormat) -> Bytes {
    match format {
        request::StreamFormat::Sse => encode_sse_error_frame(route, 0),
        request::StreamFormat::JsonArray => {
            let mut separator: &'static [u8] = b"[";
            let mut body =
                encode_json_array_element(&gemini_stream_error(), &mut separator).to_vec();
            body.push(b']');
            Bytes::from(body)
        }
    }
}

fn client_stream_body(
    response_stream: LlmJsonStream,
    route: ProviderRoute,
    format: request::StreamFormat,
    guard: GatewayCallGuard,
    first_event: Option<Value>,
) -> Body {
    match format {
        request::StreamFormat::Sse => client_sse_body(response_stream, route, guard, first_event),
        request::StreamFormat::JsonArray => {
            client_json_array_body(response_stream, guard, first_event)
        }
    }
}

// Formats one element of a streamed JSON array, preceded by `[` for the first element and by a
// comma for each later one.
fn encode_json_array_element(event: &Value, separator: &mut &'static [u8]) -> Bytes {
    let mut frame = Vec::with_capacity(64);
    frame.extend_from_slice(separator);
    if serde_json::to_writer(&mut frame, event).is_err() {
        frame.extend_from_slice(b"null");
    }
    *separator = b",\r\n";
    Bytes::from(frame)
}

// Re-encodes a runtime JSON stream as Gemini's streamed JSON array: `[` before the first element,
// a comma between elements, and `]` at the end. A failure is reported in-band as a final Gemini
// error element, so the array stays valid JSON and clients reject the partial output.
fn client_json_array_body(
    response_stream: LlmJsonStream,
    mut guard: GatewayCallGuard,
    first_event: Option<Value>,
) -> Body {
    guard.json_stream = Some(response_stream);
    let stream = stream! {
        let mut separator: &'static [u8] = b"[";
        if let Some(event) = first_event {
            yield Ok::<Bytes, CliError>(encode_json_array_element(&event, &mut separator));
        }
        while let Some(item) = guard.json_stream.as_mut().expect("gateway stream installed").next().await {
            match item {
                Ok(event) => {
                    yield Ok::<Bytes, CliError>(encode_json_array_element(&event, &mut separator));
                }
                Err(_) => {
                    operational::upstream_failed(&guard.operational, "runtime");
                    guard.finish().await;
                    yield Ok::<Bytes, CliError>(encode_json_array_element(
                        &gemini_stream_error(),
                        &mut separator,
                    ));
                    yield Ok::<Bytes, CliError>(Bytes::from_static(b"]"));
                    return;
                }
            }
        }
        guard.finish().await;
        let closing: &'static [u8] = if separator == b"[".as_slice() { b"[]" } else { b"]" };
        yield Ok::<Bytes, CliError>(Bytes::from_static(closing));
    };
    Body::from_stream(stream)
}

fn client_sse_body(
    response_stream: LlmJsonStream,
    route: ProviderRoute,
    mut guard: GatewayCallGuard,
    first_event: Option<Value>,
) -> Body {
    guard.json_stream = Some(response_stream);
    let stream = stream! {
        let mut next_sequence_number = 0;
        if let Some(event) = first_event {
            next_sequence_number = event.get("sequence_number").and_then(Value::as_u64)
                .unwrap_or(next_sequence_number).saturating_add(1);
            yield Ok::<Bytes, CliError>(encode_sse_frame(&event, route));
        }
        while let Some(item) = guard.json_stream.as_mut().expect("gateway stream installed").next().await {
            match item {
                Ok(event) => {
                    next_sequence_number = event.get("sequence_number").and_then(Value::as_u64)
                        .unwrap_or(next_sequence_number).saturating_add(1);
                    yield Ok::<Bytes, CliError>(encode_sse_frame(&event, route));
                }
                Err(_) => {
                    // Report application failure in-band so SDKs reject partial output while
                    // valid HTTP framing preserves the healthy daemon-worker connection.
                    operational::upstream_failed(&guard.operational, "runtime");
                    guard.finish().await;
                    yield Ok::<Bytes, CliError>(encode_sse_error_frame(route, next_sequence_number));
                    return;
                }
            }
        }
        guard.finish().await;
        if matches!(route, ProviderRoute::OpenAiChatCompletions) {
            yield Ok::<Bytes, CliError>(Bytes::from_static(b"data: [DONE]\n\n"));
        }
    };
    Body::from_stream(stream)
}

// Keeps the session idle detector honest for streaming responses. Normal completion calls
// `finish`, while early client disconnects drop the body stream and use the drop path to release
// the in-flight gateway call asynchronously.
struct GatewayCallGuard {
    sessions: Option<SessionManager>,
    context: GatewayCallContext,
    response_ready: Option<oneshot::Receiver<()>>,
    json_stream: Option<LlmJsonStream>,
    session_finish: GatewaySessionFinish,
    operational: OperationalContext,
}

impl GatewayCallGuard {
    fn new(
        sessions: SessionManager,
        context: GatewayCallContext,
        response_ready: Option<oneshot::Receiver<()>>,
        session_finish: GatewaySessionFinish,
        operational: OperationalContext,
    ) -> Self {
        Self {
            sessions: Some(sessions),
            context,
            response_ready,
            json_stream: None,
            session_finish,
            operational,
        }
    }

    async fn finish(&mut self) {
        // Drop first so an interrupted managed stream schedules its observer.
        drop(self.json_stream.take());
        // Keep ownership in the guard across this await so cancellation still
        // runs session cleanup through Drop.
        if let Some(ready) = self.response_ready.as_mut() {
            let _ = ready.await;
        }
        self.response_ready = None;
        if let Some(sessions) = self.sessions.take() {
            // Cleanup must survive cancellation of the request awaiting it.
            let cleanup_task = tokio::spawn(complete_gateway_call(
                sessions,
                self.context.clone(),
                None,
                self.session_finish,
            ));
            cleanup_task
                .await
                .expect("gateway cleanup task should complete");
        }
    }
}

async fn complete_gateway_call(
    sessions: SessionManager,
    context: GatewayCallContext,
    response_ready: Option<oneshot::Receiver<()>>,
    session_finish: GatewaySessionFinish,
) {
    if let Some(ready) = response_ready {
        let _ = ready.await;
    }
    sessions.finish_gateway_call(&context, session_finish).await;
}

impl Drop for GatewayCallGuard {
    fn drop(&mut self) {
        if let Some(mut stream) = self.json_stream.take() {
            stream.cancel();
        }
        let Some(sessions) = self.sessions.take() else {
            return;
        };
        operational::upstream_cancelled(&self.operational);
        let context = self.context.clone();
        let session_finish = self.session_finish;
        let cleanup = complete_gateway_call(
            sessions,
            context,
            self.response_ready.take(),
            session_finish,
        );
        if let Ok(handle) = tokio::runtime::Handle::try_current() {
            handle.spawn(cleanup);
        } else {
            tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .expect("gateway cleanup runtime should build")
                .block_on(cleanup);
        }
    }
}

// Formats one SSE frame from a parsed event payload. Anthropic and OpenAI Responses events carry
// the event name in the `type` field, so it is mirrored back onto the `event:` line; OpenAI Chat
// chunks have no event name and emit only `data:`.
fn encode_sse_frame(event_json: &Value, route: ProviderRoute) -> Bytes {
    let event_name = match route {
        ProviderRoute::AnthropicMessages | ProviderRoute::OpenAiResponses => {
            event_json.get("type").and_then(Value::as_str)
        }
        _ => None,
    };
    let mut frame = Vec::with_capacity(64);
    if let Some(name) = event_name {
        frame.extend_from_slice(b"event: ");
        frame.extend_from_slice(name.as_bytes());
        frame.push(b'\n');
    }
    frame.extend_from_slice(b"data: ");
    if serde_json::to_writer(&mut frame, event_json).is_err() {
        frame.extend_from_slice(b"null");
    }
    frame.extend_from_slice(b"\n\n");
    Bytes::from(frame)
}

fn encode_sse_error_frame(route: ProviderRoute, sequence_number: u64) -> Bytes {
    // Source errors may contain private upstream URLs, credentials, or malformed payloads.
    let message = "NeMo Relay could not complete the response stream.";
    let error = serde_json::json!({
        "type": "server_error", "code": "stream_error", "message": message,
    });
    let event = match route {
        ProviderRoute::AnthropicMessages => serde_json::json!({
            "type": "error",
            "error": {"type": "api_error", "message": message},
        }),
        ProviderRoute::OpenAiResponses => serde_json::json!({
            "type": "error",
            "code": "stream_error",
            "message": message,
            "param": null,
            "sequence_number": sequence_number,
            // OpenAI SDK stream readers also require the nested error to raise an exception.
            "error": error,
        }),
        ProviderRoute::GeminiGenerateContent => gemini_stream_error(),
        _ => serde_json::json!({"error": error}),
    };
    encode_sse_frame(&event, route)
}

// Forwards the buffered request to the upstream provider with only the safe request headers. This
// is shared by the buffered and streaming managed funcs so header filtering stays consistent.
// Source authentication is normalized at ingress, before interceptors can select a target.
async fn forward_upstream_request(
    http: &reqwest::Client,
    helper_http: &reqwest::Client,
    plaintext_http: &reqwest::Client,
    request: UpstreamForwardRequest<'_>,
) -> Result<reqwest::Response, CliError> {
    let UpstreamForwardRequest {
        method,
        url,
        body_bytes,
        headers,
        effective_request,
        source_body,
        forwarding,
        operational,
        streaming,
    } = request;
    debug_assert_eq!(
        forwarding
            .authorization
            .source_credential
            .provider_credential_present(),
        crate::provider_auth::has_provider_credential(headers)
    );
    let effective = effective_dispatch_request(
        body_bytes,
        headers,
        effective_request,
        url,
        forwarding.source_route,
        source_body,
    );
    let source_stream = request::source_stream_format(forwarding.source_route, url, streaming);
    validate_dispatch_target(
        forwarding.source_route,
        &effective,
        effective_request,
        source_stream,
    )?;
    let allow_configured_auth = matches!(
        effective.credential_policy,
        TargetCredentialPolicy::SourceOrEnvironment
    ) && forwarding.authorization.allow_environment_provider_auth;
    let http = if reqwest::Url::parse(&effective.url)
        .is_ok_and(|url| crate::configuration::remote_http(&url))
    {
        plaintext_http
    } else if allow_configured_auth && effective.target_route.has_helper(&forwarding.config) {
        helper_http
    } else {
        http
    };
    let mut upstream = http
        .request(method.clone(), &effective.url)
        .body(effective.body_bytes.clone());
    for (name, value) in &effective.headers {
        if should_forward_request_header(name, &effective.headers) {
            upstream = upstream.header(name, value);
        }
    }
    let upstream = inject_provider_auth(
        upstream,
        effective.target_route,
        allow_configured_auth,
        &forwarding.config,
    )
    .await?;
    let response = if let Some(operational) = operational {
        operational::upstream_started(operational, streaming);
        let request = http.execute(upstream);
        tokio::pin!(request);
        let response = tokio::select! {
            response = &mut request => response,
            _ = tokio::time::sleep(std::time::Duration::from_millis(UPSTREAM_RESPONSE_THRESHOLD_MILLIS)) => {
                operational::upstream_delayed(
                    operational,
                    "upstream_headers_delayed",
                    UPSTREAM_RESPONSE_THRESHOLD_MILLIS,
                );
                request.await
            }
        };
        if response.is_ok() {
            operational::upstream_headers_received(operational, streaming);
        } else {
            operational::upstream_failed(operational, "transport");
        }
        response
            .inspect(|_| {
                diag::success(Operation::Upstream, SuccessCode::CliUpstreamHeadersReceived)
            })
            .inspect_err(diag::transport_error)
            .map_err(CliError::from)
    } else {
        http.execute(upstream)
            .await
            .inspect(|_| {
                diag::success(Operation::Upstream, SuccessCode::CliUpstreamHeadersReceived)
            })
            .inspect_err(diag::transport_error)
            .map_err(CliError::from)
    }?;
    if effective_request.is_some() {
        crate::openshell_receipts::observe(response.headers(), response.status());
    }
    Ok(response)
}

struct UpstreamForwardRequest<'a> {
    method: &'a Method,
    url: &'a str,
    body_bytes: &'a Bytes,
    headers: &'a HeaderMap,
    effective_request: Option<&'a LlmRequest>,
    source_body: Option<&'a SourceRequestBody>,
    forwarding: ProviderForwarding,
    operational: Option<&'a OperationalContext>,
    streaming: bool,
}

#[derive(Clone)]
struct EffectiveUpstreamRequest {
    body_bytes: Bytes,
    headers: HeaderMap,
    url: String,
    target_route: ProviderRoute,
    credential_policy: TargetCredentialPolicy,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum TargetCredentialPolicy {
    SourceOrEnvironment,
    ExplicitTarget,
}

#[cfg(test)]
fn effective_upstream_request(
    body_bytes: &Bytes,
    headers: &HeaderMap,
    effective_request: Option<&LlmRequest>,
) -> (Bytes, HeaderMap) {
    let effective = effective_dispatch_request(
        body_bytes,
        headers,
        effective_request,
        "",
        ProviderRoute::OpenAiChatCompletions,
        None,
    );
    (effective.body_bytes, effective.headers)
}

fn effective_dispatch_request(
    body_bytes: &Bytes,
    headers: &HeaderMap,
    effective_request: Option<&LlmRequest>,
    url: &str,
    route: ProviderRoute,
    source_body: Option<&SourceRequestBody>,
) -> EffectiveUpstreamRequest {
    let mut headers = headers.clone();
    strip_internal_dispatch_headers(&mut headers);
    let Some(request) = effective_request else {
        return source_request(body_bytes, headers, url, route);
    };
    let body_unchanged = source_body.is_some_and(|source| source.matches(&request.content));
    // The gateway adds Gemini's path model and stream mode to the content intercepts see. When the
    // resolved target is still Gemini, which accepts neither in the body, they are removed before
    // re-encoding; a request translated to another provider keeps the model that provider requires.
    let target_route = dispatch_overrides(&request.headers).route.unwrap_or(route);
    let without_model;
    let request = if route.is_gemini()
        && target_route.is_gemini()
        && (request.content.get("model").is_some() || request.content.get("stream").is_some())
    {
        let mut copy = request.clone();
        if let Some(object) = copy.content.as_object_mut() {
            object.remove("model");
            object.remove("stream");
        }
        without_model = copy;
        &without_model
    } else {
        request
    };
    let Some((body_bytes, body_reencoded)) =
        reencode_request_body(request, body_bytes, body_unchanged)
    else {
        return source_request(body_bytes, headers, url, route);
    };
    let overrides = dispatch_overrides(&request.headers);
    let credential_policy = if overrides.is_explicit_target() {
        crate::provider_auth::remove_provider_credentials(&mut headers);
        // The caller's session belongs to the source upstream, as for the daemon's explicit targets.
        headers.remove(header::COOKIE);
        TargetCredentialPolicy::ExplicitTarget
    } else {
        // A request intercept that supplies its own credential header on a Gemini request replaces the
        // caller's provider credentials, so none of them travel alongside it.
        if route.is_gemini() && supplies_credential_header(&request.headers) {
            crate::provider_auth::remove_provider_credentials(&mut headers);
        }
        TargetCredentialPolicy::SourceOrEnvironment
    };
    // Observable source headers exclude credentials. Applying the rewritten map only after source
    // credentials are removed lets an explicit target binding add its own authorization without
    // inheriting credentials intended for the original provider.
    apply_rewritten_headers(&mut headers, &request.headers, body_unchanged);
    if body_reencoded {
        headers.remove(header::CONTENT_ENCODING);
    }
    EffectiveUpstreamRequest {
        body_bytes,
        headers,
        url: dispatch_url(&overrides, request, url),
        target_route: overrides.route.unwrap_or(route),
        credential_policy,
    }
}

fn source_request(
    body_bytes: &Bytes,
    headers: HeaderMap,
    url: &str,
    route: ProviderRoute,
) -> EffectiveUpstreamRequest {
    EffectiveUpstreamRequest {
        body_bytes: body_bytes.clone(),
        headers,
        url: url.to_string(),
        target_route: route,
        credential_policy: TargetCredentialPolicy::SourceOrEnvironment,
    }
}

// Gemini selects the model in the URL. When both the source and the resolved target are Gemini, a
// request intercept must leave the model the URL names; a changed or cleared model cannot be
// honored by editing the body, so the gateway rejects it before dispatch. The model is read from
// the resolved URL wherever its Gemini route appears, so a configured base path does not hide it.
fn check_gemini_model_edit(
    source_route: ProviderRoute,
    target_route: ProviderRoute,
    effective_request: Option<&LlmRequest>,
    target_url: &str,
) -> Result<(), CliError> {
    if !source_route.is_gemini() || !target_route.is_gemini() {
        return Ok(());
    }
    let Some(request) = effective_request.filter(|request| !request.content.is_null()) else {
        return Ok(());
    };
    let path_model = |url: &str| {
        reqwest::Url::parse(url).ok().and_then(|url| {
            routes::gemini_generate_content_model_in_path(url.path()).map(str::to_owned)
        })
    };
    let selected = path_model(target_url);
    let requested = request.content.get("model").and_then(Value::as_str);
    if selected.is_some() && requested == selected.as_deref() {
        Ok(())
    } else {
        Err(CliError::InvalidPayload(
            "a request intercept cannot change or clear a Gemini model, which is selected in the URL"
                .into(),
        ))
    }
}

// Validates the resolved dispatch before anything is sent. An unrecognized route label is
// rejected, so a request never falls back to the source upstream with credentials meant for
// another destination, and a Gemini model edit is checked against the resolved target, so the
// caller cannot pass the source route or URL in its place.
fn validate_dispatch_target(
    source_route: ProviderRoute,
    effective: &EffectiveUpstreamRequest,
    effective_request: Option<&LlmRequest>,
    source_stream: Option<request::StreamFormat>,
) -> Result<(), CliError> {
    if effective_request.is_some_and(|request| dispatch_overrides(&request.headers).invalid) {
        return Err(CliError::InvalidPayload(
            "a request intercept supplied a dispatch route or URL that does not resolve".into(),
        ));
    }
    // A Gemini target must name a buffered generateContent call whose model the check can read, so a
    // streaming action, another API version, or another path cannot run a model the check never saw.
    if effective.target_route.is_gemini()
        && reqwest::Url::parse(&effective.url)
            .ok()
            .and_then(|url| routes::gemini_generate_content_model_in_path(url.path()).map(|_| ()))
            .is_none()
    {
        return Err(CliError::InvalidPayload(
            "a request intercept targeted a Gemini URL that is not a supported generateContent or streamGenerateContent path".into(),
        ));
    }
    // A Gemini URL a request intercept supplies follows the same query rules as the client's, and
    // the target must stream in the same format as the source, or stay buffered when it is. A Gemini
    // JSON-array stream cannot be sent to another provider, whose streams are SSE.
    let target_stream = if effective.target_route.is_gemini() {
        let url = reqwest::Url::parse(&effective.url).ok();
        let streaming = url
            .as_ref()
            .and_then(|url| routes::gemini_action_in_path(url.path()))
            == Some(routes::GeminiAction::Stream);
        let format =
            request::gemini_stream_format(url.as_ref().and_then(reqwest::Url::query), streaming)?;
        streaming.then_some(format)
    } else {
        source_stream.map(|_| request::StreamFormat::Sse)
    };
    // Gemini selects streaming through its URL and frames its events differently from other
    // providers, so a stream cannot be redirected between Gemini and another provider.
    if source_stream.is_some() && source_route.is_gemini() != effective.target_route.is_gemini() {
        return Err(CliError::InvalidPayload(
            "a request intercept redirected a stream between Gemini and another provider".into(),
        ));
    }
    if target_stream != source_stream {
        return Err(CliError::InvalidPayload(
            "a request intercept targeted a URL whose response would not match the requested stream format".into(),
        ));
    }
    check_gemini_model_edit(
        source_route,
        effective.target_route,
        effective_request,
        &effective.url,
    )
}

fn reencode_request_body(
    request: &LlmRequest,
    body_bytes: &Bytes,
    body_unchanged: bool,
) -> Option<(Bytes, bool)> {
    if request.content.is_null() || body_unchanged {
        return Some((body_bytes.clone(), false));
    }
    match serde_json::to_vec(&request.content) {
        Ok(serialized) => Some((Bytes::from(serialized), true)),
        Err(_) => {
            log::warn!(
                target: "nemo_relay.gateway",
                event = "request_rewrite_fallback",
                reason = "serialization_failed";
                "The original upstream request was retained after rewrite serialization failed"
            );
            None
        }
    }
}

struct DispatchOverrides {
    url: Option<String>,
    route: Option<ProviderRoute>,
    route_header_seen: bool,
    /// An explicitly supplied URL or route did not resolve, or was supplied more than once.
    invalid: bool,
}

impl DispatchOverrides {
    fn is_explicit_target(&self) -> bool {
        self.url.is_some() || self.route_header_seen
    }

    fn resolve_url(&self, fallback: &str) -> String {
        if self.route_header_seen && self.route.is_none() {
            fallback.to_string()
        } else {
            self.url.clone().unwrap_or_else(|| fallback.to_string())
        }
    }
}

// A dispatch URL must be an absolute HTTP or HTTPS URL.
fn is_dispatchable_url(url: &str) -> bool {
    reqwest::Url::parse(url).is_ok_and(|url| matches!(url.scheme(), "http" | "https"))
}

// A URL inherited from the source can carry the source's query-string credentials. They are removed
// whenever the request no longer travels with the source credentials: an explicit target, or a request
// intercept that supplies its own credential header. A URL the intercept supplies is kept as is.
fn dispatch_url(overrides: &DispatchOverrides, request: &LlmRequest, source_url: &str) -> String {
    let url = overrides.resolve_url(source_url);
    let replaces_credentials =
        overrides.is_explicit_target() || supplies_credential_header(&request.headers);
    if overrides.url.is_some() || !replaces_credentials {
        return url;
    }
    match reqwest::Url::parse(&url) {
        Ok(mut parsed) if crate::upstream_auth::has_query_credential(&parsed) => {
            crate::upstream_auth::remove_query_credentials(&mut parsed);
            parsed.to_string()
        }
        _ => url,
    }
}

// Whether a request intercept supplied a provider credential header. Credential headers from the
// client are not part of the request intercepts receive, so any present was set by an intercept.
fn supplies_credential_header(headers: &serde_json::Map<String, Value>) -> bool {
    const CREDENTIAL_HEADERS: [&str; 5] = [
        "authorization",
        "x-goog-api-key",
        "x-api-key",
        "api-key",
        "anthropic-api-key",
    ];
    headers.keys().any(|name| {
        CREDENTIAL_HEADERS
            .iter()
            .any(|header| name.eq_ignore_ascii_case(header))
    })
}

fn dispatch_overrides(headers: &serde_json::Map<String, Value>) -> DispatchOverrides {
    let mut url = None;
    let mut route = None;
    let mut route_header_seen = false;
    let mut invalid = false;
    let mut url_headers = 0;
    let mut route_headers = 0;
    for (name, value) in headers {
        if name.eq_ignore_ascii_case(INTERNAL_DISPATCH_URL_HEADER) {
            url_headers += 1;
            url = json_header_string(value);
            invalid |= url.as_deref().is_none_or(|url| !is_dispatchable_url(url));
        } else if name.eq_ignore_ascii_case(INTERNAL_DISPATCH_ROUTE_HEADER) {
            route_headers += 1;
            route_header_seen = true;
            route = json_header_string(value)
                .as_deref()
                .and_then(ProviderRoute::from_dispatch_override);
            invalid |= route.is_none();
        }
    }
    invalid |= url_headers > 1 || route_headers > 1;
    DispatchOverrides {
        url,
        route,
        route_header_seen,
        invalid,
    }
}

fn apply_rewritten_headers(
    headers: &mut HeaderMap,
    request_headers: &serde_json::Map<String, Value>,
    preserve_content_encoding: bool,
) {
    for (name, value) in request_headers {
        let Ok(name) = HeaderName::from_bytes(name.as_bytes()) else {
            continue;
        };
        if is_internal_dispatch_header(&name)
            || (preserve_content_encoding && name == header::CONTENT_ENCODING)
        {
            continue;
        }
        replace_request_header(headers, name, value);
    }
}

fn json_header_string(value: &Value) -> Option<String> {
    value
        .as_str()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

fn strip_internal_dispatch_headers(headers: &mut HeaderMap) {
    headers.remove(INTERNAL_DISPATCH_URL_HEADER);
    headers.remove(INTERNAL_DISPATCH_ROUTE_HEADER);
    headers.remove(INTERNAL_DISPATCH_BACKEND_HEADER);
    headers.remove(INTERNAL_RETRY_AWARE_HEADER);
}

fn is_internal_dispatch_header(name: &HeaderName) -> bool {
    matches!(
        name.as_str(),
        INTERNAL_DISPATCH_URL_HEADER
            | INTERNAL_DISPATCH_ROUTE_HEADER
            | INTERNAL_DISPATCH_BACKEND_HEADER
            | INTERNAL_RETRY_AWARE_HEADER
    )
}

/// Convert recorded string arrays back to individual HTTP field lines. Validate
/// every value before replacing the original lines so a bad edit is atomic.
pub(crate) fn replace_request_header(headers: &mut HeaderMap, name: HeaderName, value: &Value) {
    if let Value::Array(items) = value
        && items.iter().all(Value::is_string)
    {
        let parsed: Option<Vec<_>> = items
            .iter()
            .map(|v| HeaderValue::from_str(v.as_str()?).ok())
            .collect();
        if let Some(values) = parsed {
            headers.remove(&name);
            for value in values {
                headers.append(name.clone(), value);
            }
        }
    } else if let Some(value) = json_header_value(value) {
        headers.insert(name, value);
    }
}

fn json_header_value(value: &Value) -> Option<HeaderValue> {
    let rendered = match value {
        Value::String(value) => value.clone(),
        value => serde_json::to_string(value).ok()?,
    };
    HeaderValue::from_str(&rendered).ok()
}

// If the inbound request has no provider auth header (Authorization / x-api-key / api-key), read
// the provider's standard API key env var and attach it to the outbound request. Alignment may
// have already normalized agent-native auth material; this function remains provider-generic and
// only handles standard upstream auth injection.
async fn inject_provider_auth(
    builder: reqwest::RequestBuilder,
    route: ProviderRoute,
    allow_configured_auth: bool,
    config: &crate::configuration::GatewayConfig,
) -> Result<reqwest::Request, CliError> {
    let mut request = builder.build()?;
    let destination = request.url().clone();
    crate::upstream_auth::apply_for_destination(
        request.headers_mut(),
        destination.as_str(),
        route.is_anthropic(),
        allow_configured_auth && route.allows_relay_auth(),
        config,
    )
    .await?;
    // A remote HTTP model request carries no credentials. Gemini also accepts its key in the
    // `key` query parameter, so that is removed for every remote HTTP destination, whatever the
    // route label, because middleware can change the route without changing the URL. HTTPS
    // requests keep it.
    if crate::configuration::remote_http(&destination) {
        crate::upstream_auth::remove_query_credentials(request.url_mut());
    }
    Ok(request)
}

// Plain byte passthrough used for streaming routes that lack a typed codec. The managed pipeline
// requires a collector + finalizer, so without a codec we keep the simpler proxy behavior and skip
// the LLM lifecycle event for that single request.
async fn passthrough_streaming(
    state: AppState,
    prepared: PreparedGatewayRequest,
    operational: Option<OperationalContext>,
) -> Result<Response<Body>, CliError> {
    let response = forward_upstream_request(
        upstream_client(&state, prepared.client_named_upstream),
        &state.http_helper,
        &state.http_plaintext,
        UpstreamForwardRequest {
            method: &prepared.method,
            url: &prepared.upstream_url,
            body_bytes: &prepared.body_bytes,
            headers: &prepared.headers,
            effective_request: None,
            source_body: None,
            forwarding: ProviderForwarding::new(
                prepared.provider,
                prepared.authorization,
                &state.config,
            ),
            operational: operational.as_ref(),
            streaming: true,
        },
    )
    .await?;
    let status = response.status();
    let headers = response_headers(response.headers());
    if !status.is_success()
        && let Some(operational) = operational.as_ref()
    {
        operational::upstream_status(operational, status.as_u16());
    }
    let mut bytes = response.bytes_stream();
    let operational_for_stream = operational;
    let body = Body::from_stream(stream! {
        let mut guard = UpstreamStreamGuard::new(operational_for_stream);
        while let Some(chunk) = bytes.next().await {
            if chunk.is_err() {
                diag::failure(
                    Operation::Upstream,
                    CliFailureCode::UpstreamResponse,
                    FailureClass::Unknown,
                );
                if let Some(operational) = guard.context.as_ref() {
                    operational::upstream_stream_read_failed(operational);
                }
                guard.stop();
                yield chunk;
                return;
            }
            yield chunk;
        }
        diag::success(Operation::Upstream, SuccessCode::CliUpstreamBodyCompleted);
        guard.complete();
    });
    build_response(status, headers, body)
}

/// Logs a downstream stream cancellation when a raw passthrough body is dropped before its
/// upstream bytes are exhausted. Managed streams use [`GatewayCallGuard`] for the same purpose.
struct UpstreamStreamGuard {
    context: Option<OperationalContext>,
    completed: bool,
}

impl UpstreamStreamGuard {
    fn new(context: Option<OperationalContext>) -> Self {
        Self {
            context,
            completed: false,
        }
    }

    fn complete(&mut self) {
        self.completed = true;
        if let Some(context) = self.context.as_ref() {
            operational::upstream_completed(context, true);
        }
    }

    fn stop(&mut self) {
        self.completed = true;
    }
}

impl Drop for UpstreamStreamGuard {
    fn drop(&mut self) {
        if !self.completed
            && let Some(context) = self.context.as_ref()
        {
            operational::upstream_cancelled(context);
        }
    }
}

// Translates a runtime [`FlowError`] from managed execution into a gateway HTTP error. Provider
// callbacks surface transport and HTTP failures as typed upstream failures so no shared
// per-request error side channel is required.
fn translate_runtime_error(error: FlowError) -> CliError {
    match error {
        FlowError::GuardrailRejected(reason) => CliError::GuardrailRejected(reason),
        FlowError::Upstream(failure) => CliError::ProviderFailure(failure),
        error @ FlowError::InvalidArgument(_) => CliError::InvalidPayload(error.to_string()),
        error => CliError::Flow(error),
    }
}

fn retry_aware_dispatch(request: &LlmRequest) -> bool {
    request
        .headers
        .get(INTERNAL_RETRY_AWARE_HEADER)
        .and_then(Value::as_str)
        .is_some_and(|value| value.eq_ignore_ascii_case("true"))
}

fn selected_upstream_failure(failure: CapturedUpstreamFailure) -> Result<Response<Body>, CliError> {
    match failure {
        CapturedUpstreamFailure::Response {
            status,
            headers,
            bytes,
        } => build_response(status, headers, Body::from(bytes)),
        CapturedUpstreamFailure::Transport(error) => Err(CliError::from(error)),
        CapturedUpstreamFailure::Authentication(error) => Err(error),
        CapturedUpstreamFailure::StreamFailed => Err(CliError::ProviderFailure(UpstreamFailure {
            status: None,
            body: "upstream stream failed".to_string(),
            headers: Default::default(),
            class: UpstreamFailureClass::Other,
        })),
    }
}

/// The HTTP client to dispatch with, chosen by where the destination came from.
///
/// Both clients stop at redirects to keep credentials and prompts at the chosen destination.
/// The client for caller-named destinations also checks resolved addresses. The client for
/// configured destinations keeps the operator's network access.
fn upstream_client(state: &AppState, client_named_upstream: bool) -> &reqwest::Client {
    if client_named_upstream {
        &state.http_no_redirect
    } else {
        &state.http
    }
}

fn transport_failure(error: &reqwest::Error) -> UpstreamFailure {
    UpstreamFailure {
        status: error.status().map(|status| status.as_u16()),
        // reqwest's display can include the destination URL. Keep transport
        // diagnostics useful without exporting URL credentials, paths, or queries.
        body: if error.is_timeout() {
            "upstream request timed out"
        } else if error.is_connect() {
            "upstream connection failed"
        } else if error.is_body() || error.is_decode() {
            "upstream response body failed"
        } else {
            "upstream request failed"
        }
        .into(),
        headers: BTreeMap::new(),
        class: if error.is_timeout() {
            UpstreamFailureClass::Timeout
        } else {
            UpstreamFailureClass::Connection
        },
    }
}

fn http_failure(status: StatusCode, headers: &HeaderMap, body: &[u8]) -> UpstreamFailure {
    let body = bounded_error_body(body);
    let normalized = body.to_ascii_lowercase();
    let class = if status == StatusCode::UNAUTHORIZED || status == StatusCode::FORBIDDEN {
        UpstreamFailureClass::Authentication
    } else if normalized.contains("context_length_exceeded")
        || normalized.contains("context window")
        || normalized.contains("too many tokens")
    {
        UpstreamFailureClass::ContextWindow
    } else if normalized.contains("model_not_found")
        || normalized.contains("model unavailable")
        || normalized.contains("model_overloaded")
    {
        UpstreamFailureClass::ModelUnavailable
    } else if matches!(status.as_u16(), 408 | 429 | 500 | 502 | 503 | 504) {
        UpstreamFailureClass::RetryableStatus
    } else if status.is_client_error() {
        UpstreamFailureClass::InvalidRequest
    } else {
        UpstreamFailureClass::Other
    };
    UpstreamFailure {
        status: Some(status.as_u16()),
        body,
        headers: failure_headers(headers),
        class,
    }
}

// Ordinary attempts retain the full response for the client. Telemetry emits
// only fixed public identifiers, never arbitrary provider-authored string values.
fn provider_error_reason(body: &[u8]) -> String {
    const KNOWN_IDENTIFIERS: &[&str] = &[
        "key_model_access_denied",
        "invalid_api_key",
        "authentication_error",
        "permission_error",
        "context_length_exceeded",
        "model_not_found",
        "model_overloaded",
        "rate_limit_exceeded",
        "rate_limit_error",
        "insufficient_quota",
        "invalid_request_error",
        "server_error",
        "overloaded_error",
        "not_found_error",
        "api_error",
    ];
    let fallback = "upstream returned an error response";
    if body.len() > MAX_UPSTREAM_ERROR_BODY_BYTES {
        return fallback.into();
    }
    let Ok(payload) = serde_json::from_slice::<Value>(body) else {
        return fallback.into();
    };
    let error = payload
        .get("error")
        .filter(|error| error.is_object())
        .unwrap_or(&payload);
    let mut reason = serde_json::Map::new();
    for field in ["code", "type"] {
        let Some(value) = error.get(field).and_then(Value::as_str) else {
            continue;
        };
        if let Some(identifier) = KNOWN_IDENTIFIERS
            .iter()
            .copied()
            .find(|known| *known == value)
        {
            reason.insert(field.into(), Value::String(identifier.into()));
        }
    }
    if reason.is_empty() {
        fallback.into()
    } else {
        bounded_error_body(Value::Object(reason).to_string().as_bytes())
    }
}

// Provider stream validation runs inside the gateway callback, before middleware sees
// its output. Malformed events, explicit provider errors, and incomplete completion
// are upstream failures, but must not trigger retries after output has been forwarded.
// Classifies a Gemini stream failure, such as a provider error event, a malformed chunk, or a stream
// that ends early, as an upstream failure rather than a gateway or caller error. The description
// omits the provider's own text, which can echo request content or credentials.
fn provider_event_error(error: FlowError) -> FlowError {
    match error {
        FlowError::Internal(_) | FlowError::InvalidArgument(_) => {
            FlowError::Upstream(UpstreamFailure {
                status: None,
                body: "the Gemini stream failed".into(),
                headers: BTreeMap::new(),
                class: UpstreamFailureClass::Other,
            })
        }
        other => other,
    }
}

fn upstream_stream_error(error: FlowError) -> FlowError {
    match error {
        FlowError::Internal(message) => FlowError::Upstream(UpstreamFailure {
            status: None,
            body: bounded_error_body(message.as_bytes()),
            headers: BTreeMap::new(),
            class: UpstreamFailureClass::Other,
        }),
        other => other,
    }
}

fn invalid_json_failure(headers: &HeaderMap) -> UpstreamFailure {
    UpstreamFailure {
        status: None,
        body: "upstream returned a non-JSON success response".to_string(),
        headers: failure_headers(headers),
        class: UpstreamFailureClass::Other,
    }
}

// Captures only safe provider metadata for retry and fallback diagnostics. This is intentionally
// separate from `response_headers`, which preserves response headers for ordinary downstream
// forwarding and therefore must not apply this failure-specific credential filter.
fn failure_headers(headers: &HeaderMap) -> BTreeMap<String, String> {
    headers
        .iter()
        .filter(|(name, _)| {
            !is_hop_by_hop(name)
                && *name != http::header::CONTENT_LENGTH
                && !is_sensitive_response_header(name)
        })
        .filter_map(|(name, value)| {
            value
                .to_str()
                .ok()
                .map(|value| (name.as_str().to_string(), value.to_string()))
        })
        .collect()
}

fn is_sensitive_response_header(name: &HeaderName) -> bool {
    matches!(
        name.as_str(),
        "set-cookie"
            | "www-authenticate"
            | "authorization"
            | "cookie"
            | "x-api-key"
            | "api-key"
            | "anthropic-api-key"
            | "x-goog-api-key"
    )
}

fn bounded_error_body(body: &[u8]) -> String {
    String::from_utf8_lossy(&body[..body.len().min(MAX_UPSTREAM_ERROR_BODY_BYTES)]).into_owned()
}

/// Proxies provider model-list requests without creating LLM runtime events.
///
/// The route is registered as GET-only but still verifies the method so direct tests or future
/// router changes return a 405 instead of forwarding a nonsensical request upstream.
pub(crate) async fn models(
    State(state): State<AppState>,
    request: Request<Body>,
) -> Result<Response<Body>, CliError> {
    state.touch();
    let (mut parts, _body) = request.into_parts();
    if parts.method != Method::GET {
        return build_response(
            StatusCode::METHOD_NOT_ALLOWED,
            HeaderMap::new(),
            Body::empty(),
        );
    }
    let request_path = parts.uri.path().to_string();
    let (authorization, provider_path) =
        state.authorize_provider_request(&mut parts.headers, &request_path)?;
    let provider = if is_anthropic_models_request(&provider_path, &parts.headers) {
        ProviderRoute::AnthropicModels
    } else {
        ProviderRoute::OpenAiModels
    };
    let path_and_query = request::provider_path_and_query(&provider_path, parts.uri.query());
    let mut allow_environment_provider_auth =
        authorization.allow_environment_provider_auth && provider.allows_relay_auth();
    parts.headers.remove(BOOTSTRAP_CLIENT_TOKEN_HEADER);
    let mut named_by_client = false;
    let agent_override = gateway_upstream_url_override(
        provider,
        &parts.headers,
        &path_and_query,
        allow_environment_provider_auth,
        &state.config,
    );
    let upstream_url = match agent_override {
        Some(url) => url,
        None => match crate::gateway::routes::client_named_upstream_url(
            provider,
            &parts.headers,
            &path_and_query,
            authorization.source_credential.is_relay_proxy_credential(),
        ) {
            crate::agents::pi::alignment::NamedUpstream::Named(url) => {
                named_by_client = true;
                url
            }
            // Refuse rather than reroute; see `gateway::request::prepare_gateway_request`.
            crate::agents::pi::alignment::NamedUpstream::Rejected(reason) => {
                return Err(CliError::InvalidPayload(reason.to_string()));
            }
            crate::agents::pi::alignment::NamedUpstream::Absent => {
                provider.upstream_url(&state.config, &path_and_query)
            }
        },
    };
    if named_by_client {
        // Same reasoning as the passthrough path: naming a destination is not a way to obtain a
        // credential for it. See `gateway::request::prepare_gateway_request`.
        allow_environment_provider_auth = false;
    }
    let sanitized = strip_replaceable_agent_auth_headers(
        &parts.headers,
        provider,
        &provider_path,
        allow_environment_provider_auth,
        &state.config,
    );
    let http = if allow_environment_provider_auth && provider.has_helper(&state.config) {
        &state.http_helper
    } else {
        upstream_client(&state, named_by_client)
    };
    let mut upstream = http.get(upstream_url);
    for (name, value) in &sanitized {
        if should_forward_request_header(name, &sanitized) {
            upstream = upstream.header(name, value);
        }
    }
    let upstream = inject_provider_auth(
        upstream,
        provider,
        allow_environment_provider_auth,
        &state.config,
    )
    .await?;
    let http = if crate::configuration::remote_http(upstream.url()) {
        &state.http_plaintext
    } else {
        http
    };
    let upstream_response = http
        .execute(upstream)
        .await
        .inspect(|_| diag::success(Operation::Upstream, SuccessCode::CliUpstreamHeadersReceived))
        .inspect_err(diag::transport_error)?;
    let status = upstream_response.status();
    let headers = response_headers(upstream_response.headers());
    let bytes = diagnostic_response_body(upstream_response).await?;
    build_response(status, headers, Body::from(bytes))
}

async fn diagnostic_response_body(response: reqwest::Response) -> Result<Bytes, reqwest::Error> {
    let result = response.bytes().await;
    match &result {
        Ok(_) => diag::success(Operation::Upstream, SuccessCode::CliUpstreamBodyCompleted),
        Err(_) => diag::failure(
            Operation::Upstream,
            CliFailureCode::UpstreamResponse,
            FailureClass::Unknown,
        ),
    }
    result
}
