// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Authenticated worker listener and lossless provider data plane.

use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};
use std::time::Duration;

use axum::body::Body;
use axum::extract::{DefaultBodyLimit, State};
#[cfg(test)]
use axum::http::header::AUTHORIZATION;
use axum::http::header::CONTENT_TYPE;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Request, Response, StatusCode, Uri};
use axum::middleware::{self, Next};
use axum::response::IntoResponse;
use axum::routing::get;
use axum::{Json, Router};
use hyper_util::rt::{TokioExecutor, TokioIo};
use hyper_util::server::conn::auto::Builder as ConnectionBuilder;
use hyper_util::service::TowerToHyperService;
use serde_json::json;
use tokio::net::TcpListener;
use tokio::sync::{Notify, Semaphore};

use super::super::common::control::{
    CLIENT_TOKEN_HEADER, DRAIN_LIFETIME_MS, MAX_CONTROL_BODY_BYTES, WORKER_PROBE_PATH,
    WORKER_ROUTE_FAILURE_HEADER, WORKER_TOKEN_HEADER, WorkerDrainRequest, now_unix_ms,
};
use super::super::common::identity::{MachineIdentity, TokenDigest};
use super::super::common::logging::LogRateLimiter;
use super::super::common::routes::{ProviderRoute, PublicRoute};
use super::super::common::transport::{
    PooledClient, RelayBody, hold_body, pooled_client, prepare_forward_response,
    prepare_provider_request,
};
use super::control::{self, Registration};
use crate::configuration::GatewayConfig;
#[cfg(test)]
use crate::daemon::common::control::SessionRequest;
use crate::error::CliError;
use crate::plugins::lifecycle::ActiveDynamicPluginComponent;

use super::managed::ManagedRuntime;

const MAX_CONCURRENT_TLS_HANDSHAKES: usize = 256;
const TLS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const UPSTREAM_FAILURE_LOG_INTERVAL: Duration = Duration::from_secs(10);
// Bounds how long an exiting worker waits for its control task to close after teardown.
const EXIT_ANNOUNCEMENT_TIMEOUT: Duration = Duration::from_secs(1);

use crate::daemon::diagnostics as diag;
use nemo_relay_diagnostics::{DaemonFailureCode, FailureClass};

pub(super) struct RuntimeOptions {
    pub(super) daemon_origin: String,
    pub(super) identity: MachineIdentity,
    pub(super) worker_id: String,
    pub(super) endpoint: String,
    pub(super) worker_tls_root: Option<String>,
    pub(super) tls_config: Option<Arc<rustls::ServerConfig>>,
    pub(super) config: GatewayConfig,
    pub(super) dynamic_plugins: Vec<ActiveDynamicPluginComponent>,
    pub(super) registration: Registration,
}

struct AuthTokens {
    data: TokenDigest,
    pending_data: Option<TokenDigest>,
    readiness_data: Option<TokenDigest>,
    control: TokenDigest,
    last_control_sequence: u64,
    last_control_request_id: String,
}

struct WorkerState {
    diagnostic_authority: diag::WorkerReadAuthority,
    diagnostics_http: Option<crate::diagnostics_http::DiagnosticsHttp>,
    worker_id: String,
    config: GatewayConfig,
    upstream: PooledClient,
    managed: Option<Arc<ManagedRuntime>>,
    auth: RwLock<AuthTokens>,
    accepting: AtomicBool,
    draining: AtomicBool,
    exiting: AtomicBool,
    in_flight: AtomicUsize,
    drain_deadline: RwLock<Option<tokio::time::Instant>>,
    exit_reason: RwLock<Option<&'static str>>,
    lifecycle: Notify,
}

impl WorkerState {
    fn new(
        worker_id: String,
        config: GatewayConfig,
        managed: Option<Arc<ManagedRuntime>>,
        registration: &Registration,
    ) -> Result<Self, CliError> {
        let diagnostic_authority = diag::WorkerReadAuthority::default();
        diagnostic_authority.replace(registration.diagnostics.clone());
        let diagnostics_http = crate::runtime_diagnostics::runtime()
            .filter(|r| r.http_read)
            .and_then(|r| {
                crate::diagnostics_http::DiagnosticsHttp::with_authority(
                    r.context.reader(),
                    crate::diagnostics_http::ReadAuthority::Worker(diagnostic_authority.clone()),
                    r.coverage(),
                )
                .ok()
            });
        let data_token = registration.data_token_digest();
        Ok(Self {
            diagnostic_authority,
            diagnostics_http,
            worker_id,
            upstream: pooled_client().map_err(|error| CliError::Launch(error.to_string()))?,
            config,
            managed,
            auth: RwLock::new(AuthTokens {
                data: data_token,
                pending_data: None,
                readiness_data: Some(data_token),
                control: registration.session_token_digest(),
                last_control_sequence: 0,
                last_control_request_id: String::new(),
            }),
            accepting: AtomicBool::new(false),
            draining: AtomicBool::new(false),
            exiting: AtomicBool::new(false),
            in_flight: AtomicUsize::new(0),
            drain_deadline: RwLock::new(None),
            exit_reason: RwLock::new(None),
            lifecycle: Notify::new(),
        })
    }

    fn admit(self: &Arc<Self>) -> Option<InFlight> {
        if !self.accepting.load(Ordering::Acquire) {
            return None;
        }
        self.in_flight.fetch_add(1, Ordering::AcqRel);
        if !self.accepting.load(Ordering::Acquire) {
            self.release_in_flight();
            return None;
        }
        Some(InFlight {
            state: Arc::clone(self),
        })
    }

    fn release_in_flight(&self) {
        let previous = self.in_flight.fetch_sub(1, Ordering::AcqRel);
        debug_assert!(previous > 0, "worker in-flight count underflowed");
        if previous == 1 && self.draining.load(Ordering::Acquire) {
            self.lifecycle.notify_waiters();
        }
    }

    fn authenticate_data(&self, headers: &HeaderMap) -> bool {
        let mut values = headers.get_all(WORKER_TOKEN_HEADER).iter();
        let Some(value) = values.next() else {
            return false;
        };
        if values.next().is_some() {
            return false;
        }
        let actual = TokenDigest::from_token(value.as_bytes());
        let auth = read_lock(&self.auth);
        auth.data.matches(&actual)
            || auth
                .pending_data
                .as_ref()
                .is_some_and(|pending| pending.matches(&actual))
    }

    fn activate_pending_readiness(&self, headers: &HeaderMap) {
        let mut values = headers.get_all(WORKER_TOKEN_HEADER).iter();
        let Some(value) = values.next() else {
            return;
        };
        if values.next().is_some() {
            return;
        }
        let actual = TokenDigest::from_token(value.as_bytes());
        let activated = {
            let mut auth = write_lock(&self.auth);
            if auth
                .readiness_data
                .as_ref()
                .is_some_and(|expected| expected.matches(&actual))
            {
                auth.readiness_data = None;
                true
            } else {
                false
            }
        };
        if activated
            && !self.draining.load(Ordering::Acquire)
            && !self.exiting.load(Ordering::Acquire)
        {
            self.accepting.store(true, Ordering::Release);
        }
    }

    #[cfg(test)]
    fn authenticate_control(&self, request: &SessionRequest<WorkerDrainRequest>) -> bool {
        if request.payload.worker_id != self.worker_id
            || request.session_id != self.worker_id
            || request.request_id.is_empty()
            || request.request_id.len() > 128
            || !request.validate_payload_hash()
        {
            return false;
        }
        let actual = TokenDigest::from_token(request.session_token.expose().as_bytes());
        let mut auth = write_lock(&self.auth);
        if !auth.control.matches(&actual) {
            return false;
        }
        if request.sequence == auth.last_control_sequence
            && request.request_id == auth.last_control_request_id
        {
            return true;
        }
        if request.sequence != auth.last_control_sequence.saturating_add(1) {
            return false;
        }
        auth.last_control_sequence = request.sequence;
        auth.last_control_request_id = request.request_id.clone();
        true
    }

    fn begin_drain(&self, requested_timeout_ms: u64) {
        let timeout = Duration::from_millis(requested_timeout_ms.min(DRAIN_LIFETIME_MS));
        *write_lock(&self.drain_deadline) = Some(tokio::time::Instant::now() + timeout);
        self.draining.store(true, Ordering::Release);
        self.accepting.store(false, Ordering::Release);
        self.lifecycle.notify_waiters();
    }

    fn control_lost(&self) {
        self.diagnostic_authority.replace(None);
        self.accepting.store(false, Ordering::Release);
    }

    fn control_restored(&self, registration: &Registration) {
        self.diagnostic_authority
            .replace(registration.diagnostics.clone());
        {
            let mut auth = write_lock(&self.auth);
            auth.data = registration.data_token_digest();
            auth.pending_data = None;
            auth.readiness_data = None;
            auth.control = registration.session_token_digest();
            auth.last_control_sequence = 0;
            auth.last_control_request_id.clear();
        }
        if !self.draining.load(Ordering::Acquire) && !self.exiting.load(Ordering::Acquire) {
            self.accepting.store(true, Ordering::Release);
        }
    }

    fn stage_recovery_data_token(&self, registration: &Registration) {
        let token = registration.data_token_digest();
        let mut auth = write_lock(&self.auth);
        auth.pending_data = Some(token);
        auth.readiness_data = Some(token);
    }

    fn discard_recovery_data_token(&self) {
        let mut auth = write_lock(&self.auth);
        auth.pending_data = None;
        auth.readiness_data = None;
        self.accepting.store(false, Ordering::Release);
    }

    fn request_exit(&self, reason: &'static str) {
        let mut exit_reason = write_lock(&self.exit_reason);
        if exit_reason.is_none() {
            *exit_reason = Some(reason);
        }
        drop(exit_reason);
        self.exiting.store(true, Ordering::Release);
        self.accepting.store(false, Ordering::Release);
        self.lifecycle.notify_waiters();
    }

    async fn wait_until_exiting(&self) {
        loop {
            let notified = self.lifecycle.notified();
            if self.exiting.load(Ordering::Acquire) {
                return;
            }
            notified.await;
        }
    }

    async fn wait_until_stopped(&self) {
        loop {
            let notified = self.lifecycle.notified();
            if self.exiting.load(Ordering::Acquire) {
                return;
            }
            if self.draining.load(Ordering::Acquire) {
                if self.in_flight.load(Ordering::Acquire) == 0 {
                    return;
                }
                let deadline = read_lock(&self.drain_deadline)
                    .as_ref()
                    .copied()
                    .unwrap_or_else(tokio::time::Instant::now);
                if deadline <= tokio::time::Instant::now() {
                    return;
                }
                tokio::select! {
                    _ = notified => {}
                    _ = tokio::time::sleep_until(deadline) => return,
                }
            } else {
                notified.await;
            }
        }
    }
}

struct InFlight {
    state: Arc<WorkerState>,
}

impl Drop for InFlight {
    fn drop(&mut self) {
        self.state.release_in_flight();
    }
}

// Keep control loss/cancellation observable while plugin initialization is still pending.
async fn initialize_managed_runtime(
    config: GatewayConfig,
    dynamic_plugins: Vec<ActiveDynamicPluginComponent>,
    fingerprint: String,
    registration: &mut Registration,
) -> Result<Arc<ManagedRuntime>, CliError> {
    tokio::select! {
        result = ManagedRuntime::initialize(config, dynamic_plugins, fingerprint) => result.map(Arc::new),
        event = registration.next() => {
            match event {
                Ok(super::super::common::socket::Event::Drain { request_id, .. }) => {
                    let _ = registration.acknowledge(request_id).await;
                }
                Ok(super::super::common::socket::Event::DiagnosticRevoked { request_id }) => {
                    registration.diagnostics = None;
                    let _ = registration.acknowledge(request_id).await;
                }
                _ => {}
            }
            Err(CliError::Launch("worker activation was interrupted during initialization".into()))
        }
    }
}

pub(super) async fn serve(listener: TcpListener, options: RuntimeOptions) -> Result<(), CliError> {
    let RuntimeOptions {
        daemon_origin,
        identity,
        worker_id,
        endpoint,
        worker_tls_root,
        tls_config,
        config,
        dynamic_plugins,
        mut registration,
    } = options;
    let initialized = initialize_managed_runtime(
        config.clone(),
        dynamic_plugins,
        identity.fingerprint().to_string(),
        &mut registration,
    )
    .await;
    diag::result(DaemonFailureCode::WorkerInitialize, &initialized);
    let managed = initialized?;
    let state = Arc::new(WorkerState::new(
        worker_id.clone(),
        config,
        Some(managed),
        &registration,
    )?);
    let app = router(Arc::clone(&state));
    let server = async move {
        match tls_config {
            Some(config) => serve_tls(listener, app, config).await,
            None => serve_plain(listener, app).await,
        }
    };
    tokio::pin!(server);
    let readiness = registration.ready(&daemon_origin, &worker_id);
    let readiness = tokio::select! {
        result = &mut server => {
            return result.and_then(|()| Err(CliError::Launch("worker listener stopped before readiness".into())));
        }
        result = readiness => result,
    };
    match readiness {
        Ok(()) => state.control_restored(&registration),
        Err(error) => return Err(error),
    }
    log::info!(
        target: "nemo_relay.daemon.worker",
        event = "worker_ready",
        worker_id = worker_id.as_str(),
        endpoint = endpoint.as_str();
        "Daemon worker is ready"
    );
    let (close_control, control_closed) = tokio::sync::oneshot::channel();
    let mut control_task = tokio::spawn(monitor_control(
        Arc::clone(&state),
        daemon_origin,
        identity,
        worker_id.clone(),
        endpoint,
        worker_tls_root,
        registration,
        control_closed,
    ));
    let signal_state = Arc::clone(&state);
    let signal = tokio::spawn(async move {
        shutdown_signal().await;
        signal_state.request_exit("signal");
    });
    let (result, stop_reason) = tokio::select! {
        result = &mut server => {
            let reason = if result.is_ok() { "listener_stopped" } else { "listener_failed" };
            diag::result(DaemonFailureCode::WorkerListener, &result);
            (result, reason)
        },
        _ = state.wait_until_stopped() => {
            let reason = read_lock(&state.exit_reason).unwrap_or_else(|| {
                if state.in_flight.load(Ordering::Acquire) == 0 {
                    "drained"
                } else {
                    "drain_deadline_reached"
                }
            });
            (Ok(()), reason)
        },
    };
    state.diagnostic_authority.replace(None);
    if let Some(adapter) = &state.diagnostics_http {
        adapter.close();
    }
    state.request_exit(stop_reason);
    let stop_reason = read_lock(&state.exit_reason).unwrap_or(stop_reason);
    signal.abort();
    let result = match state.managed.as_ref() {
        Some(managed) => {
            let teardown = managed.close().await;
            diag::result(DaemonFailureCode::WorkerTeardown, &teardown);
            result.and(teardown)
        }
        None => result,
    };
    // Close control only after teardown, so the daemon relaunches once this worker is done.
    let _ = close_control.send(());
    let _ = tokio::time::timeout(EXIT_ANNOUNCEMENT_TIMEOUT, &mut control_task).await;
    control_task.abort();
    match &result {
        Ok(()) => log::info!(
            target: "nemo_relay.daemon.worker",
            event = "worker_stopped",
            worker_id = state.worker_id.as_str(),
            reason = stop_reason,
            outcome = "success";
            "Daemon worker stopped"
        ),
        Err(error) => log::error!(
            target: "nemo_relay.daemon.worker",
            event = "worker_stopped",
            worker_id = state.worker_id.as_str(),
            reason = stop_reason,
            outcome = "failure",
            error_kind = error.log_kind();
            "Daemon worker stopped after a failure: {error}"
        ),
    }
    result
}

// Keep HTTP/2 settings identical for loopback and TLS workers. The connection window
// is shared by every request stream, so the default 1 MiB can stall concurrent large uploads.
pub(crate) fn worker_connection_builder() -> ConnectionBuilder<TokioExecutor> {
    crate::daemon::common::transport::data_plane_connection_builder()
}

async fn serve_plain(listener: TcpListener, app: Router) -> Result<(), CliError> {
    let accept_failure_limiter = LogRateLimiter::new(UPSTREAM_FAILURE_LOG_INTERVAL);
    let mut connections = tokio::task::JoinSet::new();
    loop {
        let (stream, _) = match listener.accept().await {
            Ok(accepted) => accepted,
            Err(error) => {
                if let Some(suppressed_since_last_emit) = accept_failure_limiter.record() {
                    log::warn!(
                        target: "nemo_relay.daemon.worker",
                        event = "worker_listener_accept_failed",
                        suppressed_since_last_emit = suppressed_since_last_emit;
                        "Worker listener accept failed: {error}"
                    );
                }
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        let service = app.clone();
        connections.spawn(async move {
            let mut builder = worker_connection_builder();
            // Preserve axum::serve's HTTP/2 WebSocket support on the cleartext listener.
            builder.http2().enable_connect_protocol();
            let _ = builder
                .serve_connection_with_upgrades(
                    TokioIo::new(stream),
                    TowerToHyperService::new(service),
                )
                .await;
        });
        while connections.try_join_next().is_some() {}
    }
}

async fn serve_tls(
    listener: TcpListener,
    app: Router,
    config: Arc<rustls::ServerConfig>,
) -> Result<(), CliError> {
    let acceptor = tokio_rustls::TlsAcceptor::from(config);
    let handshake_permits = Arc::new(Semaphore::new(MAX_CONCURRENT_TLS_HANDSHAKES));
    let mut connections = tokio::task::JoinSet::new();
    loop {
        let (stream, _) = match listener.accept().await {
            Ok(accepted) => accepted,
            Err(error) => {
                log::warn!(
                    target: "nemo_relay.daemon.worker",
                    event = "tls_listener_accept_failed";
                    "TLS listener accept failed: {error}"
                );
                tokio::time::sleep(Duration::from_millis(100)).await;
                continue;
            }
        };
        let _ = stream.set_nodelay(true);
        let Ok(handshake_permit) = Arc::clone(&handshake_permits).try_acquire_owned() else {
            continue;
        };
        let acceptor = acceptor.clone();
        let service = app.clone();
        connections.spawn(async move {
            let Ok(Ok(stream)) =
                tokio::time::timeout(TLS_HANDSHAKE_TIMEOUT, acceptor.accept(stream)).await
            else {
                return;
            };
            drop(handshake_permit);
            let builder = worker_connection_builder();
            let _ = builder
                .serve_connection_with_upgrades(
                    TokioIo::new(stream),
                    TowerToHyperService::new(service),
                )
                .await;
        });
        while connections.try_join_next().is_some() {}
    }
}

#[cfg(test)]
pub(crate) async fn test_serve_tls(
    listener: TcpListener,
    app: Router,
    config: Arc<rustls::ServerConfig>,
) {
    serve_tls(listener, app, config).await.unwrap();
}

fn router(state: Arc<WorkerState>) -> Router {
    let diagnostics = state.diagnostics_http.clone();
    let control = Router::new()
        .route(WORKER_PROBE_PATH, get(readiness_probe))
        .layer(DefaultBodyLimit::max(MAX_CONTROL_BODY_BYTES));
    let app = Router::new()
        .merge(control)
        .fallback(proxy)
        .method_not_allowed_fallback(|request: Request<Body>| async move {
            crate::operational::unmatched_route(
                "worker",
                request.method(),
                request.uri(),
                StatusCode::METHOD_NOT_ALLOWED,
            )
        })
        .layer(middleware::from_fn_with_state(
            Arc::clone(&state),
            authenticate_daemon_request,
        ))
        .with_state(state);
    // Separate route group: diagnostics never uses readiness/data-token admission.
    match diagnostics {
        Some(adapter) => app.merge(adapter.router()),
        None => app,
    }
}

#[cfg(test)]
pub(crate) struct TestWorkerHandle {
    state: Arc<WorkerState>,
}

#[cfg(test)]
impl TestWorkerHandle {
    pub(crate) fn control_lost(&self) {
        self.state.control_lost();
    }

    pub(crate) fn begin_drain(&self, deadline_unix_ms: u64) {
        self.state
            .begin_drain(deadline_unix_ms.saturating_sub(now_unix_ms()));
    }

    pub(crate) fn in_flight(&self) -> usize {
        self.state.in_flight.load(Ordering::Acquire)
    }
}

/// Constructs the real authenticated worker router with an injected process-wide pool. This is a
/// narrow test seam for multi-hop network tests; request admission, authentication, routing, and
/// provider forwarding remain the production handlers above and below it.
#[cfg(test)]
pub(crate) fn test_router(
    config: GatewayConfig,
    upstream: PooledClient,
    data_token: &[u8],
) -> (Router, TestWorkerHandle) {
    test_router_with_control_tokens(config, upstream, data_token, b"unused-test-control-token")
}

/// Constructs the authenticated worker router with both credentials issued by a broker control
/// registration. This keeps end-to-end control-plane tests on the production authentication and
/// drain handlers without weakening the normal runtime constructor.
#[cfg(test)]
pub(crate) fn test_router_with_control_tokens(
    config: GatewayConfig,
    upstream: PooledClient,
    data_token: &[u8],
    control_token: &[u8],
) -> (Router, TestWorkerHandle) {
    let state = Arc::new(WorkerState {
        diagnostic_authority: Default::default(),
        diagnostics_http: None,
        worker_id: "test-worker".into(),
        config,
        upstream,
        managed: None,
        auth: RwLock::new(AuthTokens {
            data: TokenDigest::from_token(data_token),
            pending_data: None,
            readiness_data: None,
            control: TokenDigest::from_token(control_token),
            last_control_sequence: 0,
            last_control_request_id: String::new(),
        }),
        accepting: AtomicBool::new(true),
        draining: AtomicBool::new(false),
        exiting: AtomicBool::new(false),
        in_flight: AtomicUsize::new(0),
        drain_deadline: RwLock::new(None),
        exit_reason: RwLock::new(None),
        lifecycle: Notify::new(),
    });
    (router(Arc::clone(&state)), TestWorkerHandle { state })
}

async fn readiness_probe(
    State(state): State<Arc<WorkerState>>,
    headers: HeaderMap,
) -> Response<Body> {
    if state.draining.load(Ordering::Acquire) || state.exiting.load(Ordering::Acquire) {
        return message(StatusCode::SERVICE_UNAVAILABLE, "worker is stopping");
    }
    // Only the exact token staged for this registration may open admission. A later health probe
    // using an old, still-authenticated data token must not resurrect a worker after control loss.
    // Opening before the response is returned keeps broker publication from racing local state.
    state.activate_pending_readiness(&headers);
    StatusCode::NO_CONTENT.into_response()
}

async fn authenticate_daemon_request(
    State(state): State<Arc<WorkerState>>,
    request: Request<Body>,
    next: Next,
) -> Response<Body> {
    if !state.authenticate_data(request.headers()) {
        return message(StatusCode::UNAUTHORIZED, "invalid daemon worker credential");
    }
    next.run(request).await
}

#[cfg(test)]
async fn drain(
    State(state): State<Arc<WorkerState>>,
    Json(request): Json<SessionRequest<WorkerDrainRequest>>,
) -> Response<Body> {
    if !state.authenticate_control(&request) {
        return message(
            StatusCode::UNAUTHORIZED,
            "invalid daemon control credential",
        );
    }
    state.begin_drain(drain_timeout_ms(&request.payload));
    StatusCode::NO_CONTENT.into_response()
}

fn drain_timeout_ms(request: &WorkerDrainRequest) -> u64 {
    request
        .timeout_ms
        .unwrap_or_else(|| request.deadline_unix_ms.saturating_sub(now_unix_ms()))
        .min(DRAIN_LIFETIME_MS)
}

async fn proxy(State(state): State<Arc<WorkerState>>, request: Request<Body>) -> Response<Body> {
    let Some(route) = PublicRoute::from_request(request.uri().path(), request.headers()) else {
        return crate::operational::unmatched_route(
            "worker",
            request.method(),
            request.uri(),
            StatusCode::NOT_FOUND,
        )
        .into_response();
    };
    let websocket = crate::gateway::websocket::supported_path(request.uri().path())
        && crate::gateway::websocket::is_websocket(&request);
    let middleware = if !websocket && matches!(route, PublicRoute::Provider(_)) {
        match state
            .managed
            .as_ref()
            .map(|managed| managed.provider_middleware_requirements())
        {
            Some(Ok(requirements)) => Some(requirements),
            Some(Err(error)) => return route_failure_response(error),
            None => None,
        }
    } else {
        None
    };
    if let PublicRoute::Provider(ProviderRoute::Gemini) = route {
        if request.method() != axum::http::Method::POST {
            return crate::operational::unmatched_route(
                "worker",
                request.method(),
                request.uri(),
                StatusCode::METHOD_NOT_ALLOWED,
            )
            .into_response();
        }
        if let Some(error) = crate::daemon::common::routes::gemini_named_upstream_error(
            ProviderRoute::Gemini,
            request.headers(),
        ) {
            return error.into_response();
        }
    }
    let Some(in_flight) = state.admit() else {
        let mut response = message(
            StatusCode::SERVICE_UNAVAILABLE,
            "worker is not accepting requests",
        );
        if !state.draining.load(Ordering::Acquire) && !state.exiting.load(Ordering::Acquire) {
            response.headers_mut().insert(
                WORKER_ROUTE_FAILURE_HEADER,
                HeaderValue::from_static("pass-through"),
            );
        }
        return response;
    };
    match route {
        PublicRoute::Hook(hook) => {
            if let Some(managed) = state.managed.as_ref() {
                let response = managed.handle_hook(hook, request).await;
                drop(in_flight);
                return response;
            }
            drop(in_flight);
            let mut response = Response::new(Body::from(hook.pass_through_body()));
            response
                .headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
            response
        }
        PublicRoute::Provider(provider) => {
            if websocket {
                return forward_to_provider(Arc::clone(&state), request, provider, in_flight).await;
            }
            if let Some(managed) = state.managed.as_ref() {
                let response = managed
                    .proxy_provider_with_requirements(
                        state.upstream.clone(),
                        request,
                        provider,
                        middleware.expect("managed provider requests have middleware requirements"),
                    )
                    .await;
                return match response {
                    Ok(response) => {
                        let (parts, body) = response.into_parts();
                        let body: RelayBody = hold_body(body, in_flight);
                        Response::from_parts(parts, Body::new(body))
                    }
                    Err(error) if super::managed::requires_route_pass_through(&error) => {
                        route_failure_response(error)
                    }
                    Err(error) => {
                        if let Some(reason) = managed_upstream_failure_reason(&error) {
                            log_worker_upstream_request_failed(
                                &state,
                                provider,
                                reason,
                                diag::DaemonErrorClassifier::cause(&error),
                            );
                        }
                        error.into_response()
                    }
                };
            }
            forward_to_provider(Arc::clone(&state), request, provider, in_flight).await
        }
    }
}

fn route_failure_response(error: CliError) -> Response<Body> {
    let mut response = error.into_response();
    response.headers_mut().insert(
        WORKER_ROUTE_FAILURE_HEADER,
        HeaderValue::from_static("pass-through"),
    );
    response
}

async fn forward_to_provider(
    state: Arc<WorkerState>,
    mut request: Request<Body>,
    route: ProviderRoute,
    in_flight: InFlight,
) -> Response<Body> {
    let allow_environment_provider_auth = crate::gateway::daemon_allows_provider_auth(
        request.headers(),
        request.uri().path(),
        &state.config,
    );
    let path_and_query = request
        .uri()
        .path_and_query()
        .map_or("/", |value| value.as_str());
    let client_named = crate::gateway::daemon_destination_is_client_named(request.headers(), true);
    let destination = match crate::gateway::daemon_provider_upstream_url(
        request.headers(),
        path_and_query,
        &state.config,
    ) {
        Ok(Some(destination)) => destination,
        Ok(None) => route.upstream_url(&state.config, path_and_query),
        Err(error) => return error.into_response(),
    };
    if let Some(aligned) = crate::gateway::daemon_provider_forward_headers(
        request.headers(),
        request.uri().path(),
        &state.config,
    ) {
        *request.headers_mut() = aligned;
    }
    if let Err(error) = crate::daemon::common::routes::apply_provider_credentials(
        request.headers_mut(),
        &destination,
        route,
        allow_environment_provider_auth,
        &state.config,
    )
    .await
    {
        return error.into_response();
    }
    let helper_auth = allow_environment_provider_auth
        && crate::daemon::common::routes::mints_provider_credential(&state.config, route);
    if crate::gateway::websocket::is_websocket(&request) {
        let shutdown_state = Arc::clone(&state);
        return match crate::gateway::websocket::forward_to_provider(
            client_named,
            helper_auth,
            request,
            &destination,
            in_flight,
            &state.config,
            async move { shutdown_state.wait_until_stopped().await },
        )
        .await
        {
            Ok(response) => response,
            Err(error) => message(StatusCode::BAD_GATEWAY, &error.to_string()),
        };
    }
    let upstream =
        match crate::daemon::common::transport::provider_client(&state.upstream, helper_auth) {
            Ok(client) => client,
            Err(error) => return CliError::Launch(error.to_string()).into_response(),
        };
    let destination = match destination.parse::<Uri>() {
        Ok(destination) => destination,
        Err(_) => {
            log_worker_upstream_request_failed(
                &state,
                route,
                "invalid_destination",
                FailureClass::InvalidInput,
            );
            return message(StatusCode::BAD_GATEWAY, "invalid provider destination");
        }
    };
    let strip = [
        HeaderName::from_static(CLIENT_TOKEN_HEADER),
        HeaderName::from_static(WORKER_TOKEN_HEADER),
        HeaderName::from_static(WORKER_ROUTE_FAILURE_HEADER),
        HeaderName::from_static(crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER),
    ];
    let request =
        match prepare_provider_request(request, destination, &strip, &state.config, client_named) {
            Ok(request) => request,
            Err(error) => return message(StatusCode::BAD_REQUEST, &error.to_string()),
        };
    let request =
        match super::super::common::transport::request_provider(&upstream, client_named, request) {
            Ok(request) => request,
            Err(error) => return message(StatusCode::BAD_GATEWAY, &error.to_string()),
        };
    let response = match state.config.wait_for_response(request).await {
        Ok(Ok(mut response)) => {
            if route == ProviderRoute::Gemini {
                crate::daemon::common::routes::strip_relay_response_headers(response.headers_mut());
            }
            response
        }
        Ok(Err(error)) => {
            log_worker_upstream_request_failed(
                &state,
                route,
                "transport_error",
                FailureClass::Unknown,
            );
            return message(StatusCode::BAD_GATEWAY, &error.to_string());
        }
        Err(_) => {
            log_worker_upstream_request_failed(
                &state,
                route,
                "response_head_timeout",
                FailureClass::Timeout,
            );
            return message(
                StatusCode::GATEWAY_TIMEOUT,
                "provider response-head timeout",
            );
        }
    };
    let response = match prepare_forward_response(response, &strip) {
        Ok(response) => response,
        Err(error) => {
            log_worker_upstream_request_failed(
                &state,
                route,
                "invalid_response",
                FailureClass::InvalidInput,
            );
            return message(StatusCode::BAD_GATEWAY, &error.to_string());
        }
    };
    let (parts, body) = response.into_parts();
    let body: RelayBody = hold_body(body, in_flight);
    let body = Body::new(body);
    // Gemini response trailers follow the same private-field rule as its response headers.
    let body = if route == ProviderRoute::Gemini {
        Body::new(crate::daemon::common::transport::TrailerFilter::new(
            body,
            crate::daemon::common::routes::strip_relay_response_headers,
        ))
    } else {
        body
    };
    Response::from_parts(parts, body)
}

fn managed_upstream_failure_reason(error: &CliError) -> Option<&'static str> {
    match error {
        CliError::Upstream(_) | CliError::UpstreamTransport(_) => Some("transport_error"),
        CliError::ProviderFailure(failure) => match failure.class {
            nemo_relay_types::error::UpstreamFailureClass::Timeout => Some("response_head_timeout"),
            nemo_relay_types::error::UpstreamFailureClass::Connection => Some("transport_error"),
            _ => None,
        },
        CliError::Io(_) => Some("io_error"),
        CliError::Http(_) => Some("invalid_response"),
        CliError::Launch(message) if message.contains("response-head timeout") => {
            Some("response_head_timeout")
        }
        CliError::Launch(_) => Some("transport_error"),
        _ => None,
    }
}

fn log_worker_upstream_request_failed(
    state: &WorkerState,
    route: ProviderRoute,
    reason: &'static str,
    cause: FailureClass,
) {
    diag::record(
        DaemonFailureCode::Forward,
        cause,
        "Worker forwarding operation failed",
    );
    static LIMITER: OnceLock<LogRateLimiter> = OnceLock::new();
    let limiter = LIMITER.get_or_init(|| LogRateLimiter::new(UPSTREAM_FAILURE_LOG_INTERVAL));
    let Some(suppressed_since_last_emit) = limiter.record() else {
        return;
    };
    log::warn!(
        target: "nemo_relay.daemon.worker",
        event = "upstream_request_failed",
        worker_id = state.worker_id.as_str(),
        provider = route.as_str(),
        reason = reason,
        route_mode = "worker",
        suppressed_since_last_emit = suppressed_since_last_emit;
        "Worker provider request failed"
    );
}

fn begin_drain(state: &WorkerState, request: &WorkerDrainRequest) {
    // Retain the first deadline so duplicate delivery can never extend a drain.
    if !state.draining.load(Ordering::Acquire) {
        state.begin_drain(drain_timeout_ms(request));
    }
}

fn revoke_diagnostic_authority(state: &WorkerState, registration: &mut Registration) {
    state.diagnostic_authority.replace(None);
    registration.diagnostics = None;
}

/// Tells the daemon this worker is exiting, then keeps control open through teardown.
///
/// Without the notice the daemon cannot tell an exit from a dropped socket and holds the route
/// for the full reconnect window. If the daemon does not accept it, return at once so control
/// closes and the daemon stops routing here, as it did before the notice existed.
async fn announce_exit(
    registration: &mut Registration,
    worker_id: &str,
    close_control: &mut tokio::sync::oneshot::Receiver<()>,
) {
    if registration.release(worker_id).await.is_ok() {
        let _ = tokio::time::timeout(crate::daemon::common::socket::GRACE, close_control).await;
    }
}

#[allow(clippy::too_many_arguments)]
async fn monitor_control(
    state: Arc<WorkerState>,
    daemon_origin: String,
    identity: MachineIdentity,
    worker_id: String,
    endpoint: String,
    worker_tls_root: Option<String>,
    mut registration: Registration,
    mut close_control: tokio::sync::oneshot::Receiver<()>,
) {
    loop {
        let event = tokio::select! {
            biased;
            () = state.wait_until_exiting() => {
                announce_exit(&mut registration, &worker_id, &mut close_control).await;
                return;
            }
            event = registration.next() => event,
        };
        match event {
            Ok(crate::daemon::common::socket::Event::Drain {
                request_id,
                request,
            }) => {
                // The daemon is authenticated by the socket handshake.
                begin_drain(&state, &request);
                if registration.acknowledge(request_id).await.is_ok() {
                    continue;
                }
            }
            Ok(crate::daemon::common::socket::Event::DiagnosticRevoked { request_id }) => {
                revoke_diagnostic_authority(&state, &mut registration);
                if registration.acknowledge(request_id).await.is_ok() {
                    continue;
                }
            }
            Ok(_) => {
                state.control_lost();
            }
            Err(_) => {
                state.control_lost();
            }
        }
        state.control_lost();
        if state.exiting.load(Ordering::Acquire) {
            return;
        }
        diag::record(
            DaemonFailureCode::ControlLost,
            FailureClass::Unavailable,
            "Worker observed broker control disconnect",
        );
        log::warn!(target: "nemo_relay.daemon.worker", event = "worker_control_lost", worker_id = state.worker_id.as_str(); "Worker control disconnected; attempting recovery");
        let deadline = registration.recovery_deadline().await;
        let recovered = crate::daemon::common::socket::retry_until(deadline, || async {
            let mut next = control::recover(
                &daemon_origin,
                &identity,
                &worker_id,
                &endpoint,
                worker_tls_root.as_deref(),
                registration.generation_grant().clone(),
            )
            .await?;
            match next.pending_event().await {
                Some(crate::daemon::common::socket::Event::Drain {
                    request_id,
                    request,
                }) => {
                    begin_drain(&state, &request);
                    next.acknowledge(request_id).await?;
                }
                Some(crate::daemon::common::socket::Event::DiagnosticRevoked { request_id }) => {
                    next.diagnostics = None;
                    next.acknowledge(request_id).await?;
                }
                _ => {}
            }
            // Install read authority as soon as authenticated recovery completes; this
            // is independent of readiness and remains available while draining.
            state.diagnostic_authority.replace(next.diagnostics.clone());
            if !state.draining.load(Ordering::Acquire) {
                state.stage_recovery_data_token(&next);
                if let Err(error) = next.ready(&daemon_origin, &worker_id).await {
                    state.discard_recovery_data_token();
                    state.diagnostic_authority.replace(None);
                    return Err(error);
                }
                state.control_restored(&next);
            }
            Ok(next)
        })
        .await;
        match recovered {
            Ok(next) => {
                state.diagnostic_authority.replace(next.diagnostics.clone());
                registration = next;
                log::info!(target: "nemo_relay.daemon.worker", event = "worker_control_restored", worker_id = state.worker_id.as_str(); "Worker control restored");
            }
            Err(error) => {
                log::error!(
                    target: "nemo_relay.daemon.worker",
                    event = "worker_control_recovery_failed",
                    worker_id = state.worker_id.as_str(),
                    error_kind = error.log_kind();
                    "Worker control recovery deadline was exhausted: {error}"
                );
                state.request_exit("control_recovery_failed");
                return;
            }
        }
    }
}

fn message(status: StatusCode, text: &str) -> Response<Body> {
    (status, Json(json!({ "error": { "message": text } }))).into_response()
}

fn read_lock<T>(lock: &RwLock<T>) -> RwLockReadGuard<'_, T> {
    lock.read().unwrap_or_else(|error| error.into_inner())
}

fn write_lock<T>(lock: &RwLock<T>) -> RwLockWriteGuard<'_, T> {
    lock.write().unwrap_or_else(|error| error.into_inner())
}

async fn shutdown_signal() {
    #[cfg(unix)]
    {
        let mut terminate =
            tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                .expect("installing SIGTERM handler should succeed");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = terminate.recv() => {}
        }
    }
    #[cfg(windows)]
    {
        let mut shutdown = tokio::signal::windows::ctrl_shutdown()
            .expect("installing shutdown handler should succeed");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = shutdown.recv() => {}
        }
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

#[cfg(test)]
#[path = "../../../tests/coverage/daemon/worker_runtime_tests.rs"]
mod tests;
