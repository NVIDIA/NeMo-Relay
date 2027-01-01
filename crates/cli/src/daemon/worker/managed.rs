// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Managed worker execution with raw forwarding or JSON middleware delivery.

use std::collections::BTreeMap;
use std::error::Error as _;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::task::{Context, Poll};
use std::time::Duration;

use axum::Json;
use axum::body::{Body, Bytes};
#[cfg(test)]
use axum::http::header::AUTHORIZATION;
use axum::http::header::{ACCEPT, CONTENT_ENCODING, CONTENT_LENGTH, CONTENT_TYPE};
use axum::http::{HeaderMap, HeaderName, Method, Request, Response, StatusCode, Uri};
use axum::response::IntoResponse;
use futures_util::StreamExt as _;
use http_body_util::LengthLimitError;
use hyper::body::{Body as HttpBody, Frame, Incoming, SizeHint};
use nemo_relay_codecs::resolve::{ProviderSurface, request_codec, streaming_codec};
use nemo_relay_codecs::streaming::SseEventDecoder;
use nemo_relay_runtime::api::llm::gateway::end_with_telemetry;
use nemo_relay_runtime::api::llm::{
    LlmCallEndParams, LlmCallParams, LlmRequest, llm_call, llm_call_end, llm_conditional_execution,
    llm_request_intercepts_with_source,
};
use nemo_relay_runtime::api::registry::{RuntimeRegistrationKind, runtime_registration_presence};
use nemo_relay_runtime::api::runtime::{LlmJsonStream, TASK_SCOPE_STACK, with_active_event_uuid};
use nemo_relay_runtime::codec::response_codec;
use nemo_relay_types::error::{FlowError, UpstreamFailure, UpstreamFailureClass};
use serde_json::{Value, json};
use tokio::sync::{Notify, mpsc, oneshot};

use super::super::common::control::{
    CLIENT_TOKEN_HEADER, WORKER_ROUTE_FAILURE_HEADER, WORKER_TOKEN_HEADER,
};
use super::super::common::routes::{HookRoute, ProviderRoute};
use super::super::common::transport::{
    BoxError, PooledClient, RelayBody, TransportError, box_body, prepare_forward_response,
    prepare_provider_request, request_provider,
};
use crate::agents::shared::adapters::{claude_code, codex, pi};
use crate::configuration::GatewayConfig;
use crate::error::CliError;
use crate::operational::{self, OperationalContext};
use crate::plugins::lifecycle::ActiveDynamicPluginComponent;
use crate::server::ServerPluginActivation;
use crate::sessions::{GatewayCallContext, GatewayCallPrep, GatewaySessionFinish, SessionManager};

/// Owns session accounting across middleware, dispatch, and off-path observation. Cleanup is
/// spawned before it is awaited, so cancellation of either delivery or cleanup cannot lose it.
struct GatewayCallCleanup {
    sessions: Option<SessionManager>,
    context: GatewayCallContext,
    finish: GatewaySessionFinish,
    runtime: tokio::runtime::Handle,
}

impl GatewayCallCleanup {
    fn new(sessions: SessionManager, prep: &GatewayCallPrep) -> Self {
        Self {
            sessions: Some(sessions),
            context: prep.context.clone(),
            finish: prep.session_finish,
            runtime: tokio::runtime::Handle::current(),
        }
    }

    fn start_cleanup(&mut self) -> Option<tokio::task::JoinHandle<()>> {
        let sessions = self.sessions.take()?;
        let context = self.context.clone();
        let finish = self.finish;
        Some(self.runtime.spawn(async move {
            sessions.finish_gateway_call(&context, finish).await;
        }))
    }

    async fn finish(mut self) {
        if let Some(cleanup) = self.start_cleanup() {
            let _ = cleanup.await;
        }
    }
}

impl Drop for GatewayCallCleanup {
    fn drop(&mut self) {
        // Dropping a JoinHandle detaches the cleanup rather than cancelling it.
        drop(self.start_cleanup());
    }
}

/// Observation is off-path and has its own budget for long-running completions.
const OBSERVATION_COMPLETION_TIMEOUT: Duration = Duration::from_secs(900);
const OBSERVATION_QUEUE_FRAMES: usize = 32;
const DEFAULT_OBSERVATION_CAPTURE_BYTES: usize = 16 * 1024 * 1024;
const OBSERVATION_CAPTURE_BYTES_ENV: &str = "NEMO_RELAY_DAEMON_OBSERVATION_CAPTURE_BYTES";
const OBSERVATION_ACTIVE: u8 = 0;
const OBSERVATION_COMPLETE: u8 = 1;
const OBSERVATION_BODY_ERROR: u8 = 2;
const OBSERVATION_CANCELLED: u8 = 3;
const STREAM_MODE_MUTATION_ERROR: &str =
    "daemon worker request middleware cannot change stream mode";
const INTERNAL_HEADER_PREFIX: &str = "x-nemo-relay-";
const INTERNAL_DISPATCH_URL_HEADER: &str = "x-nemo-relay-internal-dispatch-url";
const INTERNAL_DISPATCH_ROUTE_HEADER: &str = "x-nemo-relay-internal-dispatch-route";
const INTERNAL_DISPATCH_BACKEND_HEADER: &str = "x-nemo-relay-internal-dispatch-backend";
const INTERNAL_RETRY_AWARE_HEADER: &str = "x-nemo-relay-internal-retry-aware";

#[derive(Clone, Copy)]
pub(super) struct ProviderMiddlewareRequirements {
    request_body_decode_required: bool,
    managed_execution_required: bool,
}

/// Runtime-owned plugin activation, hook sessions, and response observation.
pub(super) struct ManagedRuntime {
    config: GatewayConfig,
    sessions: SessionManager,
    owner: String,
    observation_capture_bytes: usize,
    activation: Mutex<Option<ServerPluginActivation>>,
    gateway: crate::server::AppState,
}

impl ManagedRuntime {
    pub(super) async fn initialize(
        config: GatewayConfig,
        dynamic_plugins: Vec<ActiveDynamicPluginComponent>,
        owner: String,
    ) -> Result<Self, CliError> {
        let observation_capture_bytes = observation_capture_limit_from_environment()?;
        let activation =
            crate::server::initialize_plugin_host(config.plugin_config.clone(), dynamic_plugins)
                .await?;
        if let Err(error) = provider_middleware_requirements() {
            if let Some(activation) = activation {
                let _ = activation.clear();
            }
            return Err(error);
        }
        let sessions = SessionManager::new(config.clone());
        sessions.start_idle_sweeper();
        let mut gateway = crate::server::AppState::with_sessions(config.clone(), sessions.clone());
        gateway.set_worker_health(activation.as_ref());
        Ok(Self {
            config,
            sessions,
            owner,
            observation_capture_bytes,
            activation: Mutex::new(activation),
            gateway,
        })
    }

    /// Snapshots registered middleware before consuming an incoming provider request.
    /// Call-changing middleware selects managed execution instead of raw forwarding.
    pub(super) fn provider_middleware_requirements(
        &self,
    ) -> Result<ProviderMiddlewareRequirements, CliError> {
        provider_middleware_requirements()
    }

    pub(super) async fn close(&self) -> Result<(), CliError> {
        let sessions = self.sessions.close_all("daemon_worker_shutdown").await;
        let subscribers =
            nemo_relay_runtime::api::runtime::flush_subscribers().map_err(CliError::from);
        let activation = lock(&self.activation)
            .take()
            .map(ServerPluginActivation::clear);
        sessions?;
        subscribers?;
        activation.transpose()?;
        Ok(())
    }

    pub(super) async fn handle_hook(
        &self,
        route: HookRoute,
        request: Request<Body>,
    ) -> Response<Body> {
        match self.handle_hook_inner(route, request).await {
            Ok(response) => Json(response).into_response(),
            Err(error) => error.into_response(),
        }
    }

    async fn handle_hook_inner(
        &self,
        route: HookRoute,
        request: Request<Body>,
    ) -> Result<Value, CliError> {
        let (mut parts, body) = request.into_parts();
        let operational = OperationalContext::take_from_headers(&mut parts.headers);
        strip_worker_headers(&mut parts.headers);
        let bytes = axum::body::to_bytes(body, self.config.max_hook_payload_bytes)
            .await
            .map_err(|error| {
                let error = body_read_error(error);
                if matches!(error, CliError::PayloadTooLarge(_)) {
                    operational::limit_exceeded(
                        &operational,
                        "managed_worker_hook",
                        "max_hook_payload_bytes",
                        self.config.max_hook_payload_bytes,
                    );
                }
                error
            })?;
        let payload = serde_json::from_slice::<Value>(&bytes).map_err(|error| {
            operational::hook_failed(&operational, "managed_worker_hook", "invalid_payload", true);
            CliError::InvalidPayload(error.to_string())
        })?;
        match route {
            HookRoute::Codex => {
                let mut outcome = codex::adapt(payload, &parts.headers);
                self.gateway.prepare_hook_events(&mut outcome.events)?;
                let operational = outcome
                    .events
                    .first()
                    .map(|event| operational.clone().with_session(event.session_id()))
                    .unwrap_or(operational);
                operational::hook_started(&operational, "managed_worker_hook");
                if let Err(error) = self
                    .sessions
                    .apply_authenticated_events(&parts.headers, outcome.events, &self.owner)
                    .await
                {
                    operational::hook_failed(
                        &operational,
                        "managed_worker_hook",
                        error.log_kind(),
                        true,
                    );
                    return Err(error);
                }
                operational::hook_completed(&operational, "managed_worker_hook", "completed");
                Ok(outcome.response)
            }
            HookRoute::Claude => {
                let mut outcome = claude_code::adapt(payload, &parts.headers);
                self.gateway.prepare_hook_events(&mut outcome.events)?;
                let operational = outcome
                    .events
                    .first()
                    .map(|event| operational.clone().with_session(event.session_id()))
                    .unwrap_or(operational);
                operational::hook_started(&operational, "managed_worker_hook");
                if let Err(error) = self
                    .sessions
                    .apply_authenticated_events(&parts.headers, outcome.events, &self.owner)
                    .await
                {
                    operational::hook_failed(
                        &operational,
                        "managed_worker_hook",
                        error.log_kind(),
                        true,
                    );
                    return Err(error);
                }
                operational::hook_completed(&operational, "managed_worker_hook", "completed");
                Ok(outcome.response)
            }
            HookRoute::Pi => {
                let mut outcome = pi::adapt(payload, &parts.headers);
                self.gateway.prepare_hook_events(&mut outcome.events)?;
                let operational = outcome
                    .events
                    .first()
                    .map(|event| operational.clone().with_session(event.session_id()))
                    .unwrap_or(operational);
                operational::hook_started(&operational, "managed_worker_hook");
                let effects = match self
                    .sessions
                    .apply_authenticated_events_with_effects(
                        &parts.headers,
                        outcome.events,
                        &self.owner,
                    )
                    .await
                {
                    Ok(effects) => effects,
                    Err(error) => {
                        operational::hook_failed(
                            &operational,
                            "managed_worker_hook",
                            error.log_kind(),
                            true,
                        );
                        return Err(error);
                    }
                };
                operational::hook_completed(&operational, "managed_worker_hook", "completed");
                Ok(pi::response_with_effects(outcome.response, &effects))
            }
        }
    }

    #[cfg(test)]
    pub(super) async fn proxy_provider(
        &self,
        upstream: PooledClient,
        request: Request<Body>,
        route: ProviderRoute,
    ) -> Result<Response<RelayBody>, CliError> {
        self.proxy_provider_with_requirements(
            upstream,
            request,
            route,
            self.provider_middleware_requirements()?,
        )
        .await
    }

    pub(super) async fn proxy_provider_with_requirements(
        &self,
        upstream: PooledClient,
        mut request: Request<Body>,
        route: ProviderRoute,
        middleware: ProviderMiddlewareRequirements,
    ) -> Result<Response<RelayBody>, CliError> {
        if route == ProviderRoute::Gemini {
            // Gemini always runs through the gateway pipeline, with or without middleware: it applies
            // Gemini's request rules, both streaming formats, and recording, which the native proxy
            // modes do not support, so Gemini never falls through to them.
            self.gateway.require_ready_workers()?;
            let operational = OperationalContext::take_from_headers(request.headers_mut());
            strip_worker_headers(request.headers_mut());
            strip_untrusted_dispatch_headers(request.headers_mut());
            // Only the caller's Gemini key reaches the gateway pipeline and the upstream.
            crate::daemon::common::routes::apply_gemini_header_policy(request.headers_mut());
            return crate::gateway::daemon_execute(self.gateway.clone(), request, operational)
                .await
                .map(|mut response| {
                    crate::daemon::common::routes::strip_relay_response_headers(
                        response.headers_mut(),
                    );
                    response.map(box_body)
                });
        }
        let Some(surface) = provider_surface(request.uri().path()) else {
            return dispatch_unmanaged(upstream, request, route, &self.config).await;
        };
        self.gateway.require_ready_workers()?;
        let operational = OperationalContext::take_from_headers(request.headers_mut());
        if middleware.managed_execution_required {
            strip_worker_headers(request.headers_mut());
            strip_untrusted_dispatch_headers(request.headers_mut());
            return crate::gateway::daemon_execute(self.gateway.clone(), request, operational)
                .await
                .map(|response| response.map(box_body));
        }
        if !middleware.request_body_decode_required {
            strip_worker_headers(request.headers_mut());
            strip_untrusted_dispatch_headers(request.headers_mut());
            let streaming_hint = request_streaming_hint(request.headers());
            let start = crate::gateway::daemon_gateway_start(
                request.headers(),
                request.uri().path(),
                Value::Null,
                streaming_hint,
            )
            .ok_or_else(|| CliError::InvalidPayload("unsupported provider path".into()))?;
            let prep = self
                .sessions
                .prepare_gateway_call(request.headers(), start)
                .await?;
            let operational = operational.with_session(prep.session_id.clone());
            return self
                .proxy_unbuffered(upstream, request, route, surface, prep, operational)
                .await;
        }
        let mut prepared = PreparedProviderRequest::read(request, &self.config).await?;
        let start = crate::gateway::daemon_gateway_start(
            &prepared.headers,
            &prepared.path,
            prepared
                .request_json
                .take()
                .expect("decoded request content"),
            prepared.streaming,
        )
        .ok_or_else(|| CliError::InvalidPayload("unsupported provider path".into()))?;
        let prep = self
            .sessions
            .prepare_gateway_call(&prepared.headers, start)
            .await?;
        let operational = operational.with_session(prep.session_id.clone());
        self.proxy_managed(upstream, prepared, route, surface, prep, operational)
            .await
    }

    /// Forward an undecoded request and observe its response for telemetry.
    async fn proxy_unbuffered(
        &self,
        upstream: PooledClient,
        request: Request<Body>,
        route: ProviderRoute,
        surface: ProviderSurface,
        prep: GatewayCallPrep,
        operational: OperationalContext,
    ) -> Result<Response<RelayBody>, CliError> {
        let streaming_hint = request_streaming_hint(request.headers());
        let cleanup = GatewayCallCleanup::new(self.sessions.clone(), &prep);
        let GatewayCallPrep {
            context,
            scope_stack,
            session_id: _,
            provider_name,
            request: request_for_event,
            parent,
            attributes,
            metadata,
            model_name,
            owner_subagent_id: _,
            record_task_response,
            session_finish: _,
        } = prep;

        let handle = TASK_SCOPE_STACK
            .scope(scope_stack.clone(), async {
                llm_call(
                    LlmCallParams::builder()
                        .name(&provider_name)
                        .request(&request_for_event)
                        .codec(request_codec(surface))
                        .parent_opt(parent.as_ref())
                        .attributes(attributes)
                        .metadata(metadata.clone())
                        .model_name_opt(model_name)
                        .build(),
                )
            })
            .await;
        let handle = match handle {
            Ok(handle) => handle,
            Err(error) => {
                cleanup.finish().await;
                return Err(error.into());
            }
        };
        let response = TASK_SCOPE_STACK
            .scope(
                scope_stack,
                with_active_event_uuid(
                    handle.uuid,
                    dispatch_unbuffered_observed(
                        upstream,
                        request,
                        route,
                        &self.config,
                        self.observation_capture_bytes,
                        operational.clone(),
                    ),
                ),
            )
            .await;
        let (response, observation, response_streaming) = match response {
            Ok(result) => result,
            Err(error) => {
                finish_llm_after_dispatch_failure(&handle, metadata, &error);
                cleanup.finish().await;
                return Err(error);
            }
        };
        let sessions = self.sessions.clone();
        tokio::spawn(async move {
            let observed = observation
                .finish(surface, response_streaming || streaming_hint)
                .await;
            let mut end_metadata = merge_object(metadata, observed.metadata());
            insert_metadata(
                &mut end_metadata,
                "daemon_worker_request_capture",
                json!("head_only"),
            );
            finish_observed_response(
                &handle,
                end_metadata,
                surface,
                observed.value,
                &sessions,
                &context,
                record_task_response,
            )
            .await;
            cleanup.finish().await;
        });
        Ok(response)
    }

    /// Forward a decoded request after request middleware runs, then observe its response.
    async fn proxy_managed(
        &self,
        upstream: PooledClient,
        mut prepared: PreparedProviderRequest,
        route: ProviderRoute,
        surface: ProviderSurface,
        prep: GatewayCallPrep,
        operational: OperationalContext,
    ) -> Result<Response<RelayBody>, CliError> {
        let cleanup = GatewayCallCleanup::new(self.sessions.clone(), &prep);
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
        let codec = request_codec(surface);
        let middleware = TASK_SCOPE_STACK
            .scope(scope_stack.clone(), async {
                llm_conditional_execution(&request).await?;
                let (mut outcome, source) =
                    llm_request_intercepts_with_source(&provider_name, request).await?;
                prepared.request_json = source;
                if let Some(annotated) = outcome.annotated_request.as_ref() {
                    outcome.request = codec.encode(annotated, &outcome.request)?;
                }
                Ok::<_, FlowError>(outcome)
            })
            .await;
        let mut outcome = match middleware {
            Ok(outcome) => outcome,
            Err(error) => {
                cleanup.finish().await;
                return Err(error.into());
            }
        };
        if stream_mode(&outcome.request) != prepared.streaming {
            cleanup.finish().await;
            return Err(CliError::Flow(FlowError::InvalidArgument(
                STREAM_MODE_MUTATION_ERROR.into(),
            )));
        }
        let annotated_request = outcome.annotated_request.take().map(Arc::new);
        let streaming = prepared_streaming(&outcome.request);
        let handle = TASK_SCOPE_STACK
            .scope(scope_stack.clone(), async {
                llm_call(
                    LlmCallParams::builder()
                        .name(&provider_name)
                        .request(&outcome.request)
                        .codec(codec)
                        .parent_opt(parent.as_ref())
                        .attributes(attributes)
                        .metadata(metadata.clone())
                        .model_name_opt(model_name)
                        .annotated_request_opt(annotated_request)
                        .build(),
                )
            })
            .await;
        let handle = match handle {
            Ok(handle) => handle,
            Err(error) => {
                cleanup.finish().await;
                return Err(CliError::Flow(error));
            }
        };
        for contribution in outcome.optimization_contributions {
            let _ = handle.optimization_recorder.record(contribution);
        }
        if !outcome.pending_marks.is_empty() {
            log::warn!(
                target: "nemo_relay.daemon.worker",
                event = "worker_request_marks_unsupported",
                pending_mark_count = outcome.pending_marks.len();
                "Daemon raw-stream observation cannot attach request-interceptor marks to the LLM handle"
            );
        }

        let response = TASK_SCOPE_STACK
            .scope(
                scope_stack,
                with_active_event_uuid(
                    handle.uuid,
                    dispatch_observed(
                        upstream,
                        prepared,
                        route,
                        Some(&outcome.request),
                        &self.config,
                        self.observation_capture_bytes,
                        operational.clone(),
                    ),
                ),
            )
            .await;
        let (response, observation) = match response {
            Ok(result) => result,
            Err(error) => {
                finish_llm_after_dispatch_failure(&handle, metadata, &error);
                cleanup.finish().await;
                return Err(error);
            }
        };
        let sessions = self.sessions.clone();
        tokio::spawn(async move {
            let observed = observation.finish(surface, streaming).await;
            let end_metadata = merge_object(metadata, observed.metadata());
            finish_observed_response(
                &handle,
                end_metadata,
                surface,
                observed.value,
                &sessions,
                &context,
                record_task_response,
            )
            .await;
            cleanup.finish().await;
        });
        Ok(response)
    }
}

async fn finish_observed_response(
    handle: &nemo_relay_runtime::api::llm::LlmHandle,
    metadata: Value,
    surface: ProviderSurface,
    response: Option<Value>,
    sessions: &SessionManager,
    context: &GatewayCallContext,
    record_task_response: bool,
) {
    // Correlate the original response privately, then publish its observation.
    let telemetry = if record_task_response && let Some(value) = response.as_ref() {
        let (sender, receiver) = oneshot::channel();
        sessions
            .record_gateway_response_hints(
                context,
                std::borrow::Cow::Borrowed(value),
                Some(receiver),
            )
            .await;
        Some(sender)
    } else {
        None
    };
    let response_codec = response.as_ref().map(|_| response_codec(surface));
    if let Err(error) = end_with_telemetry(
        LlmCallEndParams::builder()
            .handle(handle)
            .response(response.unwrap_or(Value::Null))
            .metadata(metadata)
            .response_codec_opt(response_codec)
            .build(),
        telemetry,
    ) {
        log::warn!(
            target: "nemo_relay.daemon.worker",
            event = "worker_llm_observation_end_failed",
            error_kind = "runtime";
            "Daemon worker failed to close an observed LLM lifecycle: {error}"
        );
    }
}

pub(super) fn requires_route_pass_through(error: &CliError) -> bool {
    matches!(
        error,
        CliError::Flow(FlowError::InvalidArgument(message))
            if message == STREAM_MODE_MUTATION_ERROR
    )
}

async fn dispatch_unmanaged(
    upstream: PooledClient,
    mut request: Request<Body>,
    route: ProviderRoute,
    config: &GatewayConfig,
) -> Result<Response<RelayBody>, CliError> {
    let allow_environment_provider_auth = crate::gateway::daemon_allows_provider_auth(
        request.headers(),
        request.uri().path(),
        config,
    );
    strip_worker_headers(request.headers_mut());
    strip_untrusted_dispatch_headers(request.headers_mut());
    let path_and_query = request
        .uri()
        .path_and_query()
        .map_or_else(|| request.uri().path().to_owned(), ToString::to_string);
    let client_named = crate::gateway::daemon_destination_is_client_named(request.headers(), true);
    let destination =
        crate::gateway::daemon_provider_upstream_url(request.headers(), &path_and_query, config)?
            .unwrap_or_else(|| route.upstream_url(config, &path_and_query))
            .parse::<Uri>()
            .map_err(|_| CliError::UpstreamTransport(TransportError::InvalidDestination))?;
    if let Some(aligned) = crate::gateway::daemon_provider_forward_headers(
        request.headers(),
        request.uri().path(),
        config,
    ) {
        *request.headers_mut() = aligned;
    }
    strip_internal_headers(request.headers_mut());
    crate::daemon::common::routes::apply_provider_credentials(
        request.headers_mut(),
        &destination.to_string(),
        route,
        allow_environment_provider_auth,
        config,
    )
    .await?;
    let upstream = crate::daemon::common::transport::provider_client(
        &upstream,
        allow_environment_provider_auth
            && crate::daemon::common::routes::mints_provider_credential(config, route),
    )
    .map_err(|error| CliError::Launch(error.to_string()))?;
    let strip = [
        HeaderName::from_static(CLIENT_TOKEN_HEADER),
        HeaderName::from_static(WORKER_TOKEN_HEADER),
        HeaderName::from_static(WORKER_ROUTE_FAILURE_HEADER),
    ];
    let request = prepare_provider_request(request, destination, &strip, config, client_named)?;
    let request =
        request_provider(&upstream, client_named, request).map_err(CliError::UpstreamTransport)?;
    let response = config
        .wait_for_response(request)
        .await
        .map_err(|_| {
            provider_transport_failure(
                UpstreamFailureClass::Timeout,
                "provider response-head timeout",
            )
        })?
        .map_err(|error| {
            provider_transport_failure(UpstreamFailureClass::Connection, error.to_string())
        })?;
    let response = prepare_forward_response(response, &strip)
        .map_err(|error| CliError::Launch(error.to_string()))?;
    let (parts, body) = response.into_parts();
    Ok(Response::from_parts(parts, box_body(body)))
}

async fn dispatch_unbuffered_observed(
    upstream: PooledClient,
    mut request: Request<Body>,
    route: ProviderRoute,
    config: &GatewayConfig,
    capture_limit: usize,
    operational: OperationalContext,
) -> Result<(Response<RelayBody>, ObservationReceiver, bool), CliError> {
    let allow_environment_provider_auth = crate::gateway::daemon_allows_provider_auth(
        request.headers(),
        request.uri().path(),
        config,
    );
    strip_worker_headers(request.headers_mut());
    strip_untrusted_dispatch_headers(request.headers_mut());
    let path_and_query = request
        .uri()
        .path_and_query()
        .map_or_else(|| request.uri().path().to_owned(), ToString::to_string);
    let client_named = crate::gateway::daemon_destination_is_client_named(request.headers(), true);
    let destination =
        crate::gateway::daemon_provider_upstream_url(request.headers(), &path_and_query, config)?
            .unwrap_or_else(|| route.upstream_url(config, &path_and_query))
            .parse::<Uri>()
            .map_err(|_| CliError::UpstreamTransport(TransportError::InvalidDestination))?;
    if let Some(aligned) = crate::gateway::daemon_provider_forward_headers(
        request.headers(),
        request.uri().path(),
        config,
    ) {
        *request.headers_mut() = aligned;
    }
    strip_internal_headers(request.headers_mut());
    crate::daemon::common::routes::apply_provider_credentials(
        request.headers_mut(),
        &destination.to_string(),
        route,
        allow_environment_provider_auth,
        config,
    )
    .await?;
    let upstream = crate::daemon::common::transport::provider_client(
        &upstream,
        allow_environment_provider_auth
            && crate::daemon::common::routes::mints_provider_credential(config, route),
    )
    .map_err(|error| CliError::Launch(error.to_string()))?;
    let strip = [
        HeaderName::from_static(CLIENT_TOKEN_HEADER),
        HeaderName::from_static(WORKER_TOKEN_HEADER),
        HeaderName::from_static(WORKER_ROUTE_FAILURE_HEADER),
    ];
    let streaming = request_streaming_hint(request.headers());
    let request = prepare_provider_request(request, destination, &strip, config, client_named)?;
    let response = request_worker_upstream(
        upstream,
        client_named,
        request,
        &operational,
        streaming,
        config,
    )
    .await?;
    crate::openshell_receipts::observe(response.headers(), response.status());
    let response = prepare_forward_response(response, &strip).map_err(|error| {
        operational::upstream_failed(&operational, "invalid_response");
        CliError::Launch(error.to_string())
    })?;
    let status = response.status();
    let streaming = response_streaming(response.headers());
    let (parts, body) = response.into_parts();
    let (body, observation) = observe_body(body, status, capture_limit, operational);
    Ok((Response::from_parts(parts, body), observation, streaming))
}

impl Drop for ManagedRuntime {
    fn drop(&mut self) {
        if let Some(activation) = self
            .activation
            .get_mut()
            .unwrap_or_else(|error| error.into_inner())
            .take()
        {
            let _ = activation.clear();
        }
    }
}

struct PreparedProviderRequest {
    method: Method,
    version: http::Version,
    headers: HeaderMap,
    path: String,
    path_and_query: String,
    body: Bytes,
    // `None` after interception proves that no callback could change the body.
    // `Some` retains a comparison baseline, including a parsed JSON null.
    request_json: Option<Value>,
    streaming: bool,
}

impl PreparedProviderRequest {
    async fn read(request: Request<Body>, config: &GatewayConfig) -> Result<Self, CliError> {
        let (mut parts, body) = request.into_parts();
        strip_worker_headers(&mut parts.headers);
        // Dispatch controls are created only by worker-local middleware. Never allow a value that
        // arrived on the authenticated daemon hop to become an upstream override. Correlation
        // headers remain available to session normalization.
        strip_untrusted_dispatch_headers(&mut parts.headers);
        let bytes = axum::body::to_bytes(body, config.max_passthrough_body_bytes)
            .await
            .map_err(body_read_error)?;
        let request_json = serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null);
        let streaming = request_json
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let path = parts.uri.path().to_owned();
        let path_and_query = parts
            .uri
            .path_and_query()
            .map_or_else(|| path.clone(), ToString::to_string);
        Ok(Self {
            method: parts.method,
            version: parts.version,
            headers: parts.headers,
            path,
            path_and_query,
            body: bytes,
            request_json: Some(request_json),
            streaming,
        })
    }
}

async fn dispatch_observed(
    upstream: PooledClient,
    prepared: PreparedProviderRequest,
    route: ProviderRoute,
    effective: Option<&LlmRequest>,
    config: &GatewayConfig,
    capture_limit: usize,
    operational: OperationalContext,
) -> Result<(Response<RelayBody>, ObservationReceiver), CliError> {
    let allow_environment_provider_auth =
        crate::gateway::daemon_allows_provider_auth(&prepared.headers, &prepared.path, config);
    let destination = effective_destination(&prepared, route, effective, config)?;
    // An intercept's dispatch override is trusted plugin code, not the caller naming a host.
    let client_named = dispatch_override(effective).is_none()
        && crate::gateway::daemon_destination_is_client_named(&prepared.headers, true);
    let (mut headers, body, explicit_target) = effective_request(&prepared, effective)?;
    if !explicit_target
        && let Some(aligned) =
            crate::gateway::daemon_provider_forward_headers(&headers, &prepared.path, config)
    {
        headers = aligned;
    }
    let mut request = Request::builder()
        .method(prepared.method.clone())
        .version(prepared.version)
        .uri(destination.clone())
        .body(Body::from(body))?;
    *request.headers_mut() = headers;
    crate::daemon::common::routes::apply_provider_credentials(
        request.headers_mut(),
        &destination.to_string(),
        route,
        !explicit_target && allow_environment_provider_auth,
        config,
    )
    .await?;
    let upstream = crate::daemon::common::transport::provider_client(
        &upstream,
        !explicit_target
            && allow_environment_provider_auth
            && crate::daemon::common::routes::mints_provider_credential(config, route),
    )
    .map_err(|error| CliError::Launch(error.to_string()))?;
    let strip = [
        HeaderName::from_static(CLIENT_TOKEN_HEADER),
        HeaderName::from_static(WORKER_TOKEN_HEADER),
        HeaderName::from_static(WORKER_ROUTE_FAILURE_HEADER),
    ];
    let request = prepare_provider_request(request, destination, &strip, config, client_named)?;
    let response = request_worker_upstream(
        upstream,
        client_named,
        request,
        &operational,
        prepared.streaming,
        config,
    )
    .await?;
    crate::openshell_receipts::observe(response.headers(), response.status());
    let response = prepare_forward_response(response, &strip).map_err(|error| {
        operational::upstream_failed(&operational, "invalid_response");
        CliError::Launch(error.to_string())
    })?;
    let status = response.status();
    let (parts, body) = response.into_parts();
    let (body, observation) = observe_body(body, status, capture_limit, operational);
    Ok((Response::from_parts(parts, body), observation))
}

/// Sends one managed-worker provider request using the configured response wait.
/// The ten-second observation timer reports slow headers but never cancels the request.
async fn request_worker_upstream(
    upstream: PooledClient,
    client_named: bool,
    request: Request<RelayBody>,
    operational: &OperationalContext,
    streaming: bool,
    config: &GatewayConfig,
) -> Result<Response<Incoming>, CliError> {
    operational::upstream_started(operational, streaming);
    let request = request_provider(&upstream, client_named, request).map_err(|error| {
        operational::upstream_failed(operational, "transport");
        CliError::UpstreamTransport(error)
    })?;
    let request = config.wait_for_response(request);
    tokio::pin!(request);
    let response = tokio::select! {
        response = &mut request => response,
        _ = tokio::time::sleep(Duration::from_millis(crate::operational::UPSTREAM_RESPONSE_THRESHOLD_MILLIS)) => {
            operational::upstream_delayed(
                operational,
                "upstream_headers_delayed",
                crate::operational::UPSTREAM_RESPONSE_THRESHOLD_MILLIS,
            );
            request.await
        }
    };
    match response {
        Ok(Ok(response)) => {
            operational::upstream_headers_received(operational, streaming);
            if !response.status().is_success() {
                operational::upstream_status(operational, response.status().as_u16());
            }
            Ok(response)
        }
        Ok(Err(error)) => {
            operational::upstream_headers_failed(operational, Some(&error));
            Err(provider_transport_failure(
                UpstreamFailureClass::Connection,
                error.to_string(),
            ))
        }
        Err(_) => {
            operational::upstream_headers_failed(operational, None);
            Err(provider_transport_failure(
                UpstreamFailureClass::Timeout,
                "provider response-head timeout",
            ))
        }
    }
}

/// Classifies a provider failure that occurred before receiving an HTTP response head.
fn provider_transport_failure(class: UpstreamFailureClass, message: impl Into<String>) -> CliError {
    CliError::ProviderFailure(UpstreamFailure {
        status: None,
        body: message.into(),
        headers: BTreeMap::new(),
        class,
    })
}

/// The destination a request intercept set through the internal dispatch header, if any.
fn dispatch_override(effective: Option<&LlmRequest>) -> Option<&str> {
    effective.and_then(|request| {
        request
            .headers
            .iter()
            .find(|(name, _)| name.eq_ignore_ascii_case(INTERNAL_DISPATCH_URL_HEADER))
            .and_then(|(_, value)| value.as_str())
            .map(str::trim)
            .filter(|value| !value.is_empty())
    })
}

fn effective_destination(
    prepared: &PreparedProviderRequest,
    route: ProviderRoute,
    effective: Option<&LlmRequest>,
    config: &GatewayConfig,
) -> Result<Uri, CliError> {
    let destination = match dispatch_override(effective) {
        Some(destination) => destination.to_owned(),
        None => crate::gateway::daemon_provider_upstream_url(
            &prepared.headers,
            &prepared.path_and_query,
            config,
        )?
        .unwrap_or_else(|| route.upstream_url(config, &prepared.path_and_query)),
    };
    destination
        .parse::<Uri>()
        .map_err(|_| CliError::UpstreamTransport(TransportError::InvalidDestination))
}

fn effective_request(
    prepared: &PreparedProviderRequest,
    effective: Option<&LlmRequest>,
) -> Result<(HeaderMap, Bytes, bool), CliError> {
    let mut headers = prepared.headers.clone();
    strip_internal_headers(&mut headers);
    let Some(effective) = effective else {
        headers.remove(CONTENT_LENGTH);
        return Ok((headers, prepared.body.clone(), false));
    };
    let explicit_target = has_explicit_target(effective);
    if explicit_target {
        crate::provider_auth::remove_provider_credentials(&mut headers);
        headers.remove(http::header::COOKIE);
    }
    let baseline = crate::gateway::daemon_observable_headers(&prepared.headers);
    for name in baseline.keys() {
        if !effective
            .headers
            .keys()
            .any(|effective_name| effective_name.eq_ignore_ascii_case(name))
            && let Ok(name) = HeaderName::from_bytes(name.as_bytes())
        {
            headers.remove(name);
        }
    }
    for (name, value) in &effective.headers {
        if name
            .to_ascii_lowercase()
            .starts_with(INTERNAL_HEADER_PREFIX)
        {
            continue;
        }
        let Ok(name) = HeaderName::from_bytes(name.as_bytes()) else {
            continue;
        };
        if baseline.get(name.as_str()) == Some(value) {
            continue;
        }
        crate::gateway::replace_request_header(&mut headers, name, value);
    }
    strip_internal_headers(&mut headers);
    headers.remove(CONTENT_LENGTH);
    if prepared
        .request_json
        .as_ref()
        .is_none_or(|source| effective.content == *source)
    {
        return Ok((headers, prepared.body.clone(), explicit_target));
    }
    let body = serde_json::to_vec(&effective.content)
        .map(Bytes::from)
        .map_err(|error| CliError::InvalidPayload(error.to_string()))?;
    headers.remove(CONTENT_ENCODING);
    Ok((headers, body, explicit_target))
}

fn has_explicit_target(request: &LlmRequest) -> bool {
    request.headers.iter().any(|(name, value)| {
        (name.eq_ignore_ascii_case(INTERNAL_DISPATCH_URL_HEADER)
            || name.eq_ignore_ascii_case(INTERNAL_DISPATCH_ROUTE_HEADER))
            && value
                .as_str()
                .map(str::trim)
                .is_some_and(|value| !value.is_empty())
    })
}

fn strip_worker_headers(headers: &mut HeaderMap) {
    headers.remove(CLIENT_TOKEN_HEADER);
    headers.remove(WORKER_TOKEN_HEADER);
    headers.remove(crate::operational::OPERATION_ID_HEADER);
}

fn strip_internal_headers(headers: &mut HeaderMap) {
    let names = headers
        .keys()
        .filter(|name| name.as_str().starts_with(INTERNAL_HEADER_PREFIX))
        .cloned()
        .collect::<Vec<_>>();
    for name in names {
        headers.remove(name);
    }
}

fn strip_untrusted_dispatch_headers(headers: &mut HeaderMap) {
    headers.remove(INTERNAL_DISPATCH_URL_HEADER);
    headers.remove(INTERNAL_DISPATCH_ROUTE_HEADER);
    headers.remove(INTERNAL_DISPATCH_BACKEND_HEADER);
    headers.remove(INTERNAL_RETRY_AWARE_HEADER);
}

fn body_read_error(error: axum::Error) -> CliError {
    if error.source().is_some_and(|source| {
        source.is::<LengthLimitError>()
            || source
                .source()
                .is_some_and(|source| source.is::<LengthLimitError>())
    }) {
        CliError::PayloadTooLarge(error.to_string())
    } else {
        CliError::InvalidPayload(error.to_string())
    }
}

fn observation_capture_limit_from_environment() -> Result<usize, CliError> {
    let Some(raw) = std::env::var_os(OBSERVATION_CAPTURE_BYTES_ENV) else {
        return Ok(DEFAULT_OBSERVATION_CAPTURE_BYTES);
    };
    let raw = raw.to_str().ok_or_else(|| {
        CliError::Config(format!(
            "{OBSERVATION_CAPTURE_BYTES_ENV} must be a positive integer"
        ))
    })?;
    let value = raw.trim().parse::<usize>().map_err(|_| {
        CliError::Config(format!(
            "{OBSERVATION_CAPTURE_BYTES_ENV} must be a positive integer"
        ))
    })?;
    if value == 0 {
        return Err(CliError::Config(format!(
            "{OBSERVATION_CAPTURE_BYTES_ENV} must be a positive integer"
        )));
    }
    Ok(value)
}

fn provider_surface(path: &str) -> Option<ProviderSurface> {
    match path {
        "/responses" | "/v1/responses" | "/backend-api/codex/responses" => {
            Some(ProviderSurface::OpenAIResponses)
        }
        "/chat/completions" | "/v1/chat/completions" => Some(ProviderSurface::OpenAIChat),
        "/v1/messages" => Some(ProviderSurface::AnthropicMessages),
        _ => None,
    }
}

fn stream_mode(request: &LlmRequest) -> bool {
    request
        .content
        .get("stream")
        .and_then(Value::as_bool)
        .unwrap_or(false)
}

fn request_streaming_hint(headers: &HeaderMap) -> bool {
    headers.get_all(ACCEPT).iter().any(|value| {
        value.to_str().ok().is_some_and(|value| {
            value.split(',').any(|media_type| {
                media_type
                    .split(';')
                    .next()
                    .is_some_and(|value| value.trim().eq_ignore_ascii_case("text/event-stream"))
            })
        })
    })
}

fn response_streaming(headers: &HeaderMap) -> bool {
    headers.get_all(CONTENT_TYPE).iter().any(|value| {
        value.to_str().ok().is_some_and(|value| {
            value
                .split(';')
                .next()
                .is_some_and(|value| value.trim().eq_ignore_ascii_case("text/event-stream"))
        })
    })
}

fn prepared_streaming(request: &LlmRequest) -> bool {
    stream_mode(request)
}

fn provider_middleware_requirements() -> Result<ProviderMiddlewareRequirements, CliError> {
    let [sanitize, conditional, request, execution, streaming] = runtime_registration_presence([
        RuntimeRegistrationKind::LlmSanitizeRequestGuardrail,
        RuntimeRegistrationKind::LlmConditionalExecutionGuardrail,
        RuntimeRegistrationKind::LlmRequestIntercept,
        RuntimeRegistrationKind::LlmExecutionIntercept,
        RuntimeRegistrationKind::LlmStreamExecutionIntercept,
    ])
    .map_err(CliError::from)?;
    let managed_execution_required = conditional || request || execution || streaming;
    Ok(ProviderMiddlewareRequirements {
        request_body_decode_required: managed_execution_required || sanitize,
        managed_execution_required,
    })
}

#[cfg(test)]
fn request_body_decode_required() -> Result<bool, CliError> {
    provider_middleware_requirements().map(|requirements| requirements.request_body_decode_required)
}

fn finish_llm_after_dispatch_failure(
    handle: &nemo_relay_runtime::api::llm::LlmHandle,
    metadata: Value,
    error: &CliError,
) {
    let mut metadata = metadata;
    insert_metadata(&mut metadata, "otel.status_code", json!("ERROR"));
    insert_metadata(
        &mut metadata,
        "otel.status_description",
        json!(error.to_string()),
    );
    let _ = llm_call_end(
        LlmCallEndParams::builder()
            .handle(handle)
            .response(Value::Null)
            .metadata(metadata)
            .build(),
    );
}

fn merge_object(mut base: Value, extra: Value) -> Value {
    if !base.is_object() {
        base = json!({});
    }
    if let (Some(base), Some(extra)) = (base.as_object_mut(), extra.as_object()) {
        base.extend(extra.clone());
    }
    base
}

fn insert_metadata(metadata: &mut Value, name: &str, value: Value) {
    if !metadata.is_object() {
        *metadata = json!({});
    }
    if let Some(metadata) = metadata.as_object_mut() {
        metadata.insert(name.to_owned(), value);
    }
}

struct ObservationSignal {
    terminal: AtomicU8,
    truncated: AtomicBool,
    notify: Notify,
}

impl ObservationSignal {
    fn new() -> Self {
        Self {
            terminal: AtomicU8::new(OBSERVATION_ACTIVE),
            truncated: AtomicBool::new(false),
            notify: Notify::new(),
        }
    }

    fn truncate(&self) {
        self.truncated.store(true, Ordering::Release);
    }

    fn finish(&self, terminal: u8) {
        if self
            .terminal
            .compare_exchange(
                OBSERVATION_ACTIVE,
                terminal,
                Ordering::AcqRel,
                Ordering::Acquire,
            )
            .is_ok()
        {
            self.notify.notify_waiters();
        }
    }

    async fn wait(&self) -> u8 {
        loop {
            let notified = self.notify.notified();
            let terminal = self.terminal.load(Ordering::Acquire);
            if terminal != OBSERVATION_ACTIVE {
                return terminal;
            }
            notified.await;
        }
    }
}

struct ObservedBody<B> {
    body: B,
    sender: Option<mpsc::Sender<Bytes>>,
    signal: Arc<ObservationSignal>,
    scheduled_bytes: usize,
    capture_limit: usize,
}

impl<B> HttpBody for ObservedBody<B>
where
    B: HttpBody<Data = Bytes> + Unpin,
    B::Error: Into<BoxError>,
{
    type Data = Bytes;
    type Error = BoxError;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        match Pin::new(&mut self.body).poll_frame(context) {
            Poll::Ready(Some(Ok(frame))) => {
                if let Some(data) = frame.data_ref()
                    && let Some(next) = self.scheduled_bytes.checked_add(data.len())
                {
                    if next <= self.capture_limit {
                        let sent = self
                            .sender
                            .as_ref()
                            .is_some_and(|sender| sender.try_send(data.clone()).is_ok());
                        if sent {
                            self.scheduled_bytes = next;
                        } else if self.sender.take().is_some() {
                            self.signal.truncate();
                        }
                    } else if self.sender.take().is_some() {
                        self.signal.truncate();
                    }
                }
                // HTTP consumers can drop a completed body without polling for None.
                if self.body.is_end_stream() {
                    self.sender.take();
                    self.signal.finish(OBSERVATION_COMPLETE);
                }
                Poll::Ready(Some(Ok(frame)))
            }
            Poll::Ready(Some(Err(error))) => {
                self.sender.take();
                self.signal.finish(OBSERVATION_BODY_ERROR);
                Poll::Ready(Some(Err(error.into())))
            }
            Poll::Ready(None) => {
                self.sender.take();
                self.signal.finish(OBSERVATION_COMPLETE);
                Poll::Ready(None)
            }
            Poll::Pending => Poll::Pending,
        }
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> SizeHint {
        self.body.size_hint()
    }
}

impl<B> Drop for ObservedBody<B> {
    fn drop(&mut self) {
        self.sender.take();
        self.signal.finish(OBSERVATION_CANCELLED);
    }
}

struct ObservationReceiver {
    receiver: mpsc::Receiver<Bytes>,
    signal: Arc<ObservationSignal>,
    status: StatusCode,
    operational: OperationalContext,
}

struct ObservedResponse {
    value: Option<Value>,
    truncated: bool,
    terminal: u8,
    status: StatusCode,
    failure: Option<String>,
}

impl ObservedResponse {
    fn metadata(&self) -> Value {
        let mut metadata = json!({
            "otel.status_code": if self.failure.is_some() {
                "ERROR"
            } else if self.terminal == OBSERVATION_CANCELLED {
                "UNSET"
            } else {
                "OK"
            },
            "daemon_worker_observation": {
                "truncated": self.truncated,
                "http_status": self.status.as_u16(),
                "terminal": match self.terminal {
                    OBSERVATION_COMPLETE => "complete",
                    OBSERVATION_BODY_ERROR => "body_error",
                    OBSERVATION_CANCELLED => "cancelled",
                    _ => "unknown",
                },
            },
        });
        if let Some(failure) = self.failure.as_ref() {
            insert_metadata(&mut metadata, "otel.status_description", json!(failure));
        }
        metadata
    }
}

impl ObservationReceiver {
    async fn finish(self, surface: ProviderSurface, streaming: bool) -> ObservedResponse {
        let status = self.status;
        let operational = self.operational.clone();
        match tokio::time::timeout(
            OBSERVATION_COMPLETION_TIMEOUT,
            self.finish_inner(surface, streaming),
        )
        .await
        {
            Ok(observed) => {
                match observed.terminal {
                    OBSERVATION_COMPLETE => {
                        operational::upstream_completed(&operational, streaming)
                    }
                    OBSERVATION_BODY_ERROR => {
                        operational::upstream_stream_read_failed(&operational)
                    }
                    OBSERVATION_CANCELLED => operational::upstream_cancelled(&operational),
                    _ => operational::upstream_failed(&operational, "observation"),
                }
                observed
            }
            Err(_) => {
                operational::upstream_failed(&operational, "observation");
                ObservedResponse {
                    value: None,
                    truncated: true,
                    terminal: OBSERVATION_ACTIVE,
                    status,
                    failure: Some("provider response observation timed out".to_owned()),
                }
            }
        }
    }

    async fn finish_inner(mut self, surface: ProviderSurface, streaming: bool) -> ObservedResponse {
        let signal = Arc::clone(&self.signal);
        let status = self.status;
        // HTTP rejection bodies can be ordinary JSON even for streaming requests.
        let observe_stream = streaming && status.is_success();
        let result = if observe_stream {
            self.finish_stream(surface).await
        } else {
            self.finish_buffered().await
        };
        let terminal = signal.wait().await;
        let (value, response_failure) = match result {
            Ok(value) => (value, None),
            Err(error) => (None, Some(error.to_string())),
        };
        let truncated = signal.truncated.load(Ordering::Acquire)
            || (observe_stream && terminal == OBSERVATION_COMPLETE && response_failure.is_some());
        let failure = match terminal {
            // A transport failure is more specific than capture or HTTP errors.
            OBSERVATION_BODY_ERROR => Some("provider response body failed".to_owned()),
            // Closing a failed stream can truncate capture; preserve its known error.
            OBSERVATION_COMPLETE if observe_stream && response_failure.is_some() => {
                response_failure
            }
            OBSERVATION_COMPLETE if truncated => {
                Some("provider response observation was truncated".to_owned())
            }
            OBSERVATION_COMPLETE | OBSERVATION_CANCELLED if !status.is_success() => {
                Some(format!("provider returned HTTP {}", status.as_u16()))
            }
            OBSERVATION_COMPLETE => response_failure,
            // Dropping delivery is a downstream decision, not a provider failure.
            // An already received HTTP error is still reported by the branch above.
            OBSERVATION_CANCELLED => None,
            _ => Some("provider response observation ended unexpectedly".to_owned()),
        };
        ObservedResponse {
            value: if truncated { None } else { value },
            truncated,
            terminal,
            status,
            failure,
        }
    }

    async fn finish_buffered(&mut self) -> Result<Option<Value>, FlowError> {
        let mut bytes = Vec::new();
        while let Some(chunk) = self.receiver.recv().await {
            bytes.extend_from_slice(&chunk);
        }
        if self.signal.truncated.load(Ordering::Acquire) {
            return Ok(None);
        }
        serde_json::from_slice(&bytes)
            .map(Some)
            .map_err(|_| FlowError::Internal("provider response was not valid JSON".into()))
    }

    async fn finish_stream(mut self, surface: ProviderSurface) -> Result<Option<Value>, FlowError> {
        let codec = streaming_codec(surface);
        let mut collector = codec.collector();
        let finalizer = codec.finalizer();
        let signal = Arc::clone(&self.signal);
        // Observation owns its source, so validation stays off the delivery path.
        let source = LlmJsonStream::new(async_stream::stream! {
            let mut decoder = SseEventDecoder::new();
            let mut first_event = true;
            let mut first_event_warned = false;
            let mut last_event_at = tokio::time::Instant::now();
            while let Some(chunk) = self
                .next_stream_chunk(first_event, &mut first_event_warned, &mut last_event_at)
                .await
            {
                if self.signal.truncated.load(Ordering::Acquire) {
                    continue;
                }
                for result in decoder.push_bytes_results(&chunk) {
                    match result {
                        Ok(event) => {
                            if first_event {
                                operational::upstream_first_event(&self.operational);
                                first_event = false;
                            }
                            last_event_at = tokio::time::Instant::now();
                            yield Ok(event.data);
                        }
                        Err(_) => {
                            // Decoder errors can include raw response payloads.
                            yield Err(FlowError::Internal(
                                "provider response stream contained malformed SSE data".into(),
                            ));
                            return;
                        }
                    }
                }
            }
            if !self.signal.truncated.load(Ordering::Acquire) {
                match decoder.finish() {
                    Ok(Some(event)) => {
                        if first_event {
                            operational::upstream_first_event(&self.operational);
                        }
                        yield Ok(event.data);
                    }
                    Ok(None) => {}
                    Err(_) => yield Err(FlowError::Internal(
                        "provider response stream contained malformed SSE data".into(),
                    )),
                }
            }
        });
        let mut stream = codec.validate_stream(source);
        let mut result = Ok(());
        while let Some(event) = stream.next().await {
            result = match event {
                Ok(event) => collector(event).map_err(|_| {
                    // Collection errors can include unsanitized provider field values.
                    FlowError::Internal(
                        "provider response stream event could not be collected".into(),
                    )
                }),
                Err(error) => Err(error),
            };
            if result.is_err() {
                break;
            }
        }
        // Capture loss can manufacture a completion error. Snapshot it before closing
        // the receiver, which can itself make subsequent capture attempts fail.
        let capture_truncated = signal.truncated.load(Ordering::Acquire);
        let cleanup = stream.close().await.map_err(|_| {
            FlowError::Internal("provider response observation cleanup failed".into())
        });
        if capture_truncated {
            return Ok(None);
        }
        result?;
        cleanup?;
        Ok(Some(finalizer()))
    }

    async fn next_stream_chunk(
        &mut self,
        first_event: bool,
        first_event_warned: &mut bool,
        last_event_at: &mut tokio::time::Instant,
    ) -> Option<Bytes> {
        let threshold = if first_event {
            Duration::from_millis(crate::operational::UPSTREAM_RESPONSE_THRESHOLD_MILLIS)
        } else {
            Duration::from_millis(crate::operational::UPSTREAM_STREAM_STALL_THRESHOLD_MILLIS)
        };
        let mut next = Box::pin(self.receiver.recv());
        if first_event && *first_event_warned {
            return next.await;
        }
        let mut deadline = *last_event_at + threshold;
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
                &self.operational,
                if first_event {
                    "upstream_first_event_delayed"
                } else {
                    "upstream_stream_stalled"
                },
                threshold.as_millis() as u64,
            );
            if first_event {
                *first_event_warned = true;
                break next.await;
            }
            *last_event_at = tokio::time::Instant::now();
            deadline = *last_event_at + threshold;
        }
    }
}

fn observe_body<B>(
    body: B,
    status: StatusCode,
    capture_limit: usize,
    operational: OperationalContext,
) -> (RelayBody, ObservationReceiver)
where
    B: HttpBody<Data = Bytes> + Send + Unpin + 'static,
    B::Error: Into<BoxError>,
{
    let signal = Arc::new(ObservationSignal::new());
    let (sender, receiver) = mpsc::channel(OBSERVATION_QUEUE_FRAMES);
    let sender = if body.is_end_stream() {
        signal.finish(OBSERVATION_COMPLETE);
        None
    } else {
        Some(sender)
    };
    let body = box_body(ObservedBody {
        body,
        sender,
        signal: Arc::clone(&signal),
        scheduled_bytes: 0,
        capture_limit,
    });
    (
        body,
        ObservationReceiver {
            receiver,
            signal,
            status,
            operational,
        },
    )
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
}

#[cfg(test)]
#[path = "../../../tests/coverage/daemon/worker_managed_tests.rs"]
mod tests;
