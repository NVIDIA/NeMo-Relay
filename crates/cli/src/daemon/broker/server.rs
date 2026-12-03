// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public daemon listener, authenticated broker control plane, and streaming data plane.

use std::collections::HashMap;
use std::error::Error as StdError;
use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::path::Path;
use std::pin::Pin;
use std::sync::{Arc, Mutex, MutexGuard, OnceLock};
use std::task::{Context, Poll};
use std::time::Duration;

use axum::body::Body;
use axum::extract::{ConnectInfo, Path as AxumPath, State};
#[cfg(test)]
use axum::http::header::AUTHORIZATION;
use axum::http::header::{CACHE_CONTROL, CONTENT_TYPE, RETRY_AFTER};
use axum::http::{HeaderMap, HeaderName, HeaderValue, Method, Request, Response, StatusCode, Uri};
use axum::middleware::{Next, from_fn_with_state};
use axum::response::IntoResponse;
use axum::routing::get;
use axum::{Json, Router};
// The coverage modules below rely on this import through `use super::*`.
#[cfg(test)]
use base64::Engine;
use bytes::Bytes;
use hyper::body::Body as HttpBody;
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::Connect;
use hyper_util::rt::TokioIo;
use hyper_util::service::TowerToHyperService;
use rustls::pki_types::{CertificateDer, PrivateKeyDer, PrivatePkcs8KeyDer};
use serde::Serialize;
use serde_json::json;
use tokio::net::TcpListener;
use tokio::sync::Semaphore;

use crate::daemon::diagnostics as diag;
use nemo_relay_diagnostics::{DaemonFailureCode, FailureClass};

use super::lifecycle::{McpSessionId, ResolvedTarget, WorkerRequest, WorkerTarget};
use super::registry::{
    ExpiredActivation, McpRegistration, RecoveryPermit, Registry, RegistryError, ReleaseAction,
    ResolveError, WorkerFailureAction,
};
use crate::configuration::GatewayConfig;
use crate::daemon::ServerOptions;
use crate::daemon::common::address::{daemon_url, validate_bind_ip};
#[cfg(test)]
use crate::daemon::common::control::EmptyPayload;
use crate::daemon::common::control::{
    ACTIVATION_LIFETIME_MS, ActivationFailedPayload, CHALLENGE_LIFETIME_MS, CLIENT_TOKEN_HEADER,
    ChallengeRequest, ChallengeResponse, DRAIN_LIFETIME_MS, MAX_CONTROL_BODY_BYTES,
    McpRegisterRequest, McpRegisterResponse, RECOVERY_LIFETIME_MS, ROUTE_CREDENTIAL_REJECTED_CODE,
    SessionRequest, WORKER_PROBE_PATH, WORKER_ROUTE_FAILURE_HEADER, WORKER_TOKEN_HEADER,
    WorkerDrainRequest, WorkerGenerationGrant, WorkerNetworkHint, WorkerReadyPayload,
    WorkerRecoverRequest, WorkerRegisterRequest, WorkerRegisterResponse, now_unix_ms,
    random_secret,
};
use crate::daemon::common::identity::{
    ChallengeId, ChallengeRecord, Fingerprint, MachineIdentity, TokenDigest,
};
use crate::daemon::common::logging::LogRateLimiter;
use crate::daemon::common::protocol::{
    BrokerDirective, Capabilities, ComponentRole, HandshakeProof, SensitiveString, WorkerLaunch,
};
use crate::daemon::common::routes::{ProviderRoute, PublicRoute};
use crate::daemon::common::socket::GRACE;
use crate::daemon::common::state::{
    ActiveWorkerGenerations, RouteCredential, load_or_create_daemon_identity,
};
use crate::daemon::common::transport::{
    PooledClient, RelayBody, box_body, hold_body, pooled_client, prepare_forward_request,
    prepare_forward_response, prepare_provider_request, request_provider,
};
use crate::daemon::common::worker_tls::WorkerClientPool;
use crate::error::CliError;

const MAINTENANCE_INTERVAL: Duration = Duration::from_secs(1);
const MAX_PENDING_CHALLENGES: usize = 512;
const MAX_PENDING_MCP_CHALLENGES: usize = 384;
const MAX_PENDING_WORKER_CHALLENGES: usize = 128;
const MAX_MCP_CONTROL_SESSIONS: usize = 8_192;
const MAX_CONCURRENT_TLS_HANDSHAKES: usize = 256;
const TLS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);
const UPSTREAM_FAILURE_LOG_INTERVAL: Duration = Duration::from_secs(10);
const MAX_ERROR_CHAIN_DEPTH: usize = 8;
// Admission counts each peer's pending (issued but unanswered) challenges per role. On a
// network-reachable listener one peer may hold at most half of a role's pool, so no single peer
// can fill it. On a loopback-only listener every client has the same source address, so that
// one peer may use the whole pool. Clients behind a reverse proxy on the same host also share it.
// Answered and abandoned challenges free their slots at once, so bursts of fast handshakes from
// one host don't wait for a time window.
const MAX_PENDING_MCP_CHALLENGES_PER_PEER: usize = MAX_PENDING_MCP_CHALLENGES / 2;
const MAX_PENDING_WORKER_CHALLENGES_PER_PEER: usize = MAX_PENDING_WORKER_CHALLENGES / 2;
const _: () =
    assert!(MAX_PENDING_MCP_CHALLENGES + MAX_PENDING_WORKER_CHALLENGES <= MAX_PENDING_CHALLENGES);
// A coarse ceiling on control connection attempts per peer and window, checked before the
// WebSocket upgrade. Each connection may request one challenge, so this also bounds churn from
// issuing and abandoning challenges as fast as slots free up.
const CHALLENGES_PER_PEER_WINDOW: u32 = MAX_PENDING_CHALLENGES as u32;
const MAX_CHALLENGE_PEERS: usize = 1_024;
const CHALLENGE_REJECTION_LOG_INTERVAL: Duration = Duration::from_secs(10);
/// Suggested wait, in the reply payload, before a client retries a challenge turned away at a
/// pending limit. A slot frees as soon as another pending challenge is answered, closed or
/// expires. The reply travels on the open control socket, which carries no HTTP headers.
const CHALLENGE_RETRY_AFTER_MS: u64 = 2_000;
type ChallengePeers = Mutex<HashMap<IpAddr, (tokio::time::Instant, u32)>>;

struct PendingChallenge {
    request: ChallengeRequest,
    record: ChallengeRecord,
    peer: IpAddr,
}

struct Activation {
    fingerprint: Fingerprint,
    secret_digest: TokenDigest,
    deadline_unix_ms: u64,
    consumed: bool,
    bind_ip: Ipv4Addr,
    port: u16,
    advertise_address: Option<String>,
}

struct McpControlSession {
    fingerprint: Fingerprint,
    token_digest: TokenDigest,
    secret: SensitiveString,
    secret_digest: TokenDigest,
    lease_expires_at_unix_ms: u64,
    last_sequence: u64,
    last_request_id: String,
    worker_network: WorkerNetworkHint,
    released: bool,
    idle_retention: bool,
}

struct WorkerControlSession {
    diagnostic_offer: Option<diag::DiagnosticOffer>,
    diagnostic_grant: Option<diag::DiagnosticReadGrant>,
    diagnostic_connected: bool,
    diagnostic_revoked: bool,
    diagnostic_poll_stopped: bool,
    fingerprint: Fingerprint,
    worker_id: String,
    secret: SensitiveString,
    secret_digest: TokenDigest,
    last_sequence: u64,
    last_request_id: String,
    lease_expires_at_unix_ms: u64,
    pending_target: Arc<WorkerTarget>,
    publication: WorkerPublication,
    published: bool,
    generation_grant: WorkerGenerationGrant,
}

#[derive(Clone)]
struct WorkerAdmission {
    secret_digest: TokenDigest,
    generation_id: String,
}

#[derive(Clone)]
enum WorkerPublication {
    Activation {
        activation_id: String,
    },
    Recovery {
        permit: RecoveryPermit,
        launch_activation_id: Option<String>,
    },
}

mod diagnostic_collection;
mod socket;

struct DaemonState {
    collector: Option<Arc<super::collection::Collector>>,
    sockets: socket::Hub,
    registry: Registry,
    identity: MachineIdentity,
    descriptor: crate::daemon::common::protocol::ComponentDescriptor,
    instance_id: String,
    pass_through: bool,
    loopback_listener: bool,
    /// Per-peer challenge request windows, shared by the plain and tunneled routers.
    challenge_peers: ChallengePeers,
    public_origin: String,
    config: GatewayConfig,
    upstream: PooledClient,
    worker_clients: WorkerClientPool,
    challenges: Mutex<HashMap<ChallengeId, PendingChallenge>>,
    activations: Mutex<HashMap<String, Activation>>,
    mcp_sessions: Mutex<HashMap<String, McpControlSession>>,
    worker_sessions: Mutex<HashMap<String, WorkerControlSession>>,
    pending_directives: Mutex<HashMap<String, BrokerDirective>>,
    active_worker_generations: ActiveWorkerGenerations,
    worker_generation_publication: Mutex<()>,
    diagnostics_http: Option<crate::diagnostics_http::DiagnosticsHttp>,
}

pub(crate) async fn serve(options: ServerOptions) -> Result<(), CliError> {
    validate_bind_ip(options.bind, "daemon")?;
    let bind = SocketAddr::new(IpAddr::V4(options.bind), options.port);
    let listener = TcpListener::bind(bind).await.map_err(|error| {
        CliError::Launch(format!("failed to bind daemon listener {bind}: {error}"))
    })?;
    let local = listener.local_addr()?;
    let public_origin = daemon_origin(&options, local)?;
    let config = crate::configuration::resolve_daemon_config(&options.gateway)?;
    let active_worker_generations = ActiveWorkerGenerations::load()?;
    let restarting_workers = active_worker_generations.snapshot()?;
    let recovery_worker_count = restarting_workers.len();
    let sockets = socket::Hub::restarting(restarting_workers);
    let state = Arc::new(DaemonState {
        collector: crate::runtime_diagnostics::runtime()
            .filter(|r| r.collector.collect_workers)
            .map(|r| super::collection::Collector::new(r.collector.max_owned_bytes))
            .transpose()
            .map_err(|_| CliError::Config("cannot allocate daemon diagnostics collector".into()))?
            .map(Arc::new),
        sockets,
        registry: Registry::new(options.pass_through)
            .with_require_worker(options.require_worker)
            .with_max_tokens_per_identity(options.max_tokens_per_identity)
            .with_worker_idle_timeout(Duration::from_secs(config.worker_idle_timeout_secs)),
        identity: load_or_create_daemon_identity()?,
        descriptor: crate::daemon::common::control::descriptor_with_idle_retention(
            ComponentRole::Daemon,
            config.worker_idle_timeout_secs != 0,
        ),
        instance_id: uuid::Uuid::now_v7().to_string(),
        pass_through: options.pass_through,
        loopback_listener: local.ip().is_loopback(),
        challenge_peers: Mutex::new(HashMap::new()),
        public_origin,
        config: config.gateway,
        upstream: pooled_client().map_err(|error| CliError::Launch(error.to_string()))?,
        worker_clients: WorkerClientPool::new()?,
        challenges: Mutex::new(HashMap::new()),
        activations: Mutex::new(HashMap::new()),
        mcp_sessions: Mutex::new(HashMap::new()),
        worker_sessions: Mutex::new(HashMap::new()),
        pending_directives: Mutex::new(HashMap::new()),
        active_worker_generations,
        worker_generation_publication: Mutex::new(()),
        diagnostics_http: local_diagnostics()?,
    });
    if recovery_worker_count != 0 {
        log::info!(
            target: "nemo_relay.daemon",
            event = "worker_recovery_started",
            worker_count = recovery_worker_count,
            grace_period_ms = GRACE.as_millis() as u64;
            "Daemon is waiting for workers from the previous process to recover"
        );
    }
    socket::recover_after_restart(Arc::clone(&state));
    spawn_maintenance(Arc::clone(&state));
    let collector_task = state
        .collector
        .as_ref()
        .map(|_| tokio::spawn(diagnostic_collection::run(Arc::downgrade(&state))));
    let _diagnostic_lifetime =
        diagnostic_collection::Lifetime::new(&state, collector_task.as_ref());
    let mut app = router_with_diagnostics(Arc::clone(&state), options.tls_cert.is_some());
    if options.tls_cert.is_none() {
        let tls = crate::gateway::tls::RelayTlsIdentity::load_or_create()
            .and_then(|identity| identity.server_config())
            .map_err(CliError::Launch)?;
        let inner = router_with_diagnostics(Arc::clone(&state), true);
        let handshake_permits = Arc::new(Semaphore::new(MAX_CONCURRENT_TLS_HANDSHAKES));
        app = app.route(
            "/bootstrap/tunnel",
            get(move |request: Request<Body>| {
                let tls = Arc::clone(&tls);
                let inner = inner.clone();
                let handshake_permits = Arc::clone(&handshake_permits);
                async move { crate::gateway::tls::upgrade(request, tls, inner, handshake_permits) }
            }),
        );
    }
    let address = local.to_string();
    log::info!(
        target: "nemo_relay.daemon",
        event = "daemon_listening",
        address = address.as_str(),
        public_origin = state.public_origin.as_str(),
        pass_through = options.pass_through;
        "NeMo Relay daemon is listening"
    );
    if options.pass_through {
        log::info!(
            target: "nemo_relay.daemon",
            event = "daemon_pass_through_enabled",
            route_mode = "pass_through";
            "Daemon bypass mode is enabled; requests will pass through without a worker"
        );
    }
    let result = match (&options.tls_cert, &options.tls_key) {
        (Some(certificate), Some(key)) => {
            let tls = load_tls_config(certificate, key)?;
            serve_tls(listener, app, tls).await
        }
        (None, None) => {
            serve_plain(
                listener,
                app,
                shutdown_signal(),
                Duration::from_millis(DRAIN_LIFETIME_MS),
            )
            .await
        }
        _ => Err(CliError::Config(
            "--tls-cert and --tls-key must be supplied together".into(),
        )),
    };
    if let Some(task) = collector_task {
        task.abort();
        let _ = task.await;
    }
    if let Some(collector) = &state.collector {
        collector.close();
    }
    if let Some(adapter) = &state.diagnostics_http {
        adapter.close();
    }
    match &result {
        Ok(()) => log::info!(
            target: "nemo_relay.daemon",
            event = "daemon_stopped";
            "NeMo Relay daemon stopped"
        ),
        Err(error) => log::error!(
            target: "nemo_relay.daemon",
            event = "daemon_failed",
            error_kind = error.log_kind();
            "NeMo Relay daemon stopped after a failure: {error}"
        ),
    }
    result
}

#[cfg(test)]
fn router(state: Arc<DaemonState>) -> Router {
    router_with_diagnostics(state, false)
}

fn local_diagnostics() -> Result<Option<crate::diagnostics_http::DiagnosticsHttp>, CliError> {
    let Some(runtime) = crate::runtime_diagnostics::runtime().filter(|r| r.http_read) else {
        return Ok(None);
    };
    let key = crate::configuration::BootstrapChallengeKey::load().map_err(|error| {
        CliError::Config(format!("cannot load daemon diagnostics read key: {error}"))
    })?;
    crate::diagnostics_http::DiagnosticsHttp::new(runtime.context.reader(), key, runtime.coverage())
        .map(Some)
        .map_err(|error| {
            CliError::Config(format!(
                "cannot initialize daemon diagnostics reader: {error}"
            ))
        })
}

fn router_with_diagnostics(state: Arc<DaemonState>, encrypted: bool) -> Router {
    let control = Router::new()
        .route(
            crate::daemon::common::socket::MCP_SOCKET_PATH,
            get(socket::mcp),
        )
        .route(
            crate::daemon::common::socket::WORKER_SOCKET_PATH,
            get(socket::worker),
        )
        .route_layer(from_fn_with_state(Arc::clone(&state), limit_challenges));
    let diagnostics = state.diagnostics_http.clone();
    let mut app = Router::new()
        .route("/healthz", get(healthz))
        .route("/_nemo_relay/v1/workers", get(worker_ids))
        .route("/_nemo_relay/v1/workers/status", get(worker_statuses))
        .route(
            "/_nemo_relay/v1/workers/{instance_uuid}/status",
            get(worker_status),
        )
        .merge(control)
        .fallback(public_proxy)
        .method_not_allowed_fallback(|request: Request<Body>| async move {
            crate::operational::unmatched_route(
                "daemon",
                request.method(),
                request.uri(),
                StatusCode::METHOD_NOT_ALLOWED,
            )
        })
        .with_state(state.clone());
    const WORKER_DIAGNOSTICS: &str = "/_nemo_relay/v1/workers/{instance_uuid}/diagnostics";
    app = if encrypted {
        app.route(
            WORKER_DIAGNOSTICS,
            get(diagnostic_collection::read).with_state(state),
        )
    } else {
        app.route(
            WORKER_DIAGNOSTICS,
            get(crate::diagnostics_http::authenticated_transport_required),
        )
    };
    match diagnostics {
        Some(adapter) if encrypted => app.merge(adapter.router()),
        Some(adapter) => app.merge(adapter.unsecured_router()),
        None => app,
    }
}

async fn worker_ids(State(state): State<Arc<DaemonState>>) -> Response<Body> {
    let workers = state
        .registry
        .worker_status_snapshots()
        .into_iter()
        .map(|worker| worker.worker_id)
        .collect::<Vec<_>>();
    status_json(json!({
        "status": "ok",
        "instance_id": state.instance_id,
        "workers": workers,
    }))
}

async fn worker_statuses(State(state): State<Arc<DaemonState>>) -> Response<Body> {
    let workers = state
        .registry
        .worker_status_snapshots()
        .into_iter()
        .map(worker_status_json)
        .collect::<Vec<_>>();
    status_json(json!({
        "status": "ok",
        "instance_id": state.instance_id,
        "workers": workers,
    }))
}

async fn worker_status(
    State(state): State<Arc<DaemonState>>,
    AxumPath(instance_uuid): AxumPath<String>,
) -> Response<Body> {
    let worker = state
        .registry
        .worker_status_snapshots()
        .into_iter()
        .find(|worker| worker.worker_id == instance_uuid);
    match worker {
        Some(worker) => status_json(json!({
            "status": "ok",
            "instance_id": state.instance_id,
            "worker": worker_status_json(worker),
        })),
        None => {
            let mut response = control_message(StatusCode::NOT_FOUND, "worker not found");
            response
                .headers_mut()
                .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
            response
        }
    }
}

fn worker_status_json(worker: super::registry::WorkerStatusSnapshot) -> serde_json::Value {
    json!({
        "worker_id": worker.worker_id,
        "binary_version": worker.binary_version,
        "state": worker.state.as_str(),
        "reference_count": worker.reference_count,
        "control_available": worker.control_available,
        "in_flight": worker.in_flight,
    })
}

fn status_json(value: serde_json::Value) -> Response<Body> {
    let mut response = Json(value).into_response();
    response
        .headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

async fn healthz(State(state): State<Arc<DaemonState>>) -> Response<Body> {
    let mut response = (
        StatusCode::OK,
        Json(json!({
            "status": "ok",
            "service": "nemo-relay-daemon",
            "version": env!("CARGO_PKG_VERSION"),
            "instance_id": state.instance_id,
            "deployment_mode": if state.pass_through { "pass_through" } else { "managed" },
        })),
    )
        .into_response();
    response
        .headers_mut()
        .insert(CACHE_CONTROL, HeaderValue::from_static("no-store"));
    response
}

/// Why the daemon refused an authentication challenge.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ChallengeRejection {
    /// The peer opened too many control connections in one window.
    PeerRate,
    /// The daemon already tracks the maximum number of peers.
    PeerTableFull,
    /// The peer already holds its share of the role's pending pool.
    PeerLimit,
    /// The MCP pending pool is full.
    McpPool,
    /// The worker pending pool is full.
    WorkerPool,
}

impl ChallengeRejection {
    const COUNT: usize = 5;

    fn as_str(self) -> &'static str {
        match self {
            Self::PeerRate => "peer_rate",
            Self::PeerTableFull => "peer_table_full",
            Self::PeerLimit => "peer_limit",
            Self::McpPool => "mcp_pool",
            Self::WorkerPool => "worker_pool",
        }
    }

    fn detail(self) -> &'static str {
        match self {
            Self::PeerRate => "Rejected a control connection at the per-peer connection limit",
            Self::PeerTableFull => "Rejected a control connection because the peer table is full",
            Self::PeerLimit => "Rejected a challenge at the per-peer pending limit",
            Self::McpPool => "Rejected an MCP challenge because the pending pool is full",
            Self::WorkerPool => "Rejected a worker challenge because the pending pool is full",
        }
    }
}

/// Pending-challenge limits for one role.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ChallengeBudget {
    role: ComponentRole,
    pool: usize,
    per_peer: usize,
}

impl ChallengeBudget {
    fn for_role(role: ComponentRole, loopback_listener: bool) -> Option<Self> {
        let (pool, share) = match role {
            ComponentRole::Mcp => (
                MAX_PENDING_MCP_CHALLENGES,
                MAX_PENDING_MCP_CHALLENGES_PER_PEER,
            ),
            ComponentRole::Worker => (
                MAX_PENDING_WORKER_CHALLENGES,
                MAX_PENDING_WORKER_CHALLENGES_PER_PEER,
            ),
            ComponentRole::Daemon => return None,
        };
        Some(Self {
            role,
            pool,
            per_peer: if loopback_listener { pool } else { share },
        })
    }

    fn role_name(self) -> &'static str {
        match self.role {
            ComponentRole::Daemon => "daemon",
            ComponentRole::Mcp => "mcp",
            ComponentRole::Worker => "worker",
        }
    }

    fn pool_rejection(self) -> ChallengeRejection {
        if self.role == ComponentRole::Mcp {
            ChallengeRejection::McpPool
        } else {
            ChallengeRejection::WorkerPool
        }
    }
}

/// Pending-challenge counts for one role when a challenge was refused.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct ChallengeUsage {
    budget: ChallengeBudget,
    pool_pending: usize,
    peer_pending: usize,
}

/// Transport peer for challenge admission. Never trusts caller-controlled forwarding headers.
/// In-process services without connection metadata share a conservative bucket rather than
/// bypassing admission.
fn challenge_peer(request: &Request<Body>) -> IpAddr {
    request
        .extensions()
        .get::<ConnectInfo<SocketAddr>>()
        .map_or(IpAddr::V4(Ipv4Addr::UNSPECIFIED), |peer| peer.0.ip())
}

async fn limit_challenges(
    State(state): State<Arc<DaemonState>>,
    request: Request<Body>,
    next: Next,
) -> Response<Body> {
    let peer = challenge_peer(&request);
    let rejection = {
        let mut peers = lock(&state.challenge_peers);
        let now = tokio::time::Instant::now();
        let window = Duration::from_millis(CHALLENGE_LIFETIME_MS);
        peers.retain(|_, (start, _)| now.duration_since(*start) < window);
        if !peers.contains_key(&peer) && peers.len() >= MAX_CHALLENGE_PEERS {
            Some(ChallengeRejection::PeerTableFull)
        } else {
            let (_, count) = peers.entry(peer).or_insert((now, 0));
            if *count >= CHALLENGES_PER_PEER_WINDOW {
                Some(ChallengeRejection::PeerRate)
            } else {
                *count += 1;
                None
            }
        }
    };
    if let Some(rejection) = rejection {
        record_challenge_rejection(peer, rejection, None);
        let mut response = control_message(
            StatusCode::TOO_MANY_REQUESTS,
            "authentication challenge rate limit exceeded",
        );
        response
            .headers_mut()
            .insert(RETRY_AFTER, HeaderValue::from_static("15"));
        return response;
    }
    next.run(request).await
}

/// Record a refused challenge as a diagnostic and a rate-limited warning per reason.
fn record_challenge_rejection(
    peer: IpAddr,
    rejection: ChallengeRejection,
    usage: Option<ChallengeUsage>,
) {
    diag::record(
        DaemonFailureCode::ChallengeRejected,
        FailureClass::ResourceExhausted,
        &challenge_rejection_diagnostic(rejection, usage),
    );
    static LIMITERS: [OnceLock<LogRateLimiter>; ChallengeRejection::COUNT] =
        [const { OnceLock::new() }; ChallengeRejection::COUNT];
    let Some(suppressed_since_last_emit) = LIMITERS[rejection as usize]
        .get_or_init(|| LogRateLimiter::new(CHALLENGE_REJECTION_LOG_INTERVAL))
        .record()
    else {
        return;
    };
    let peer = peer.to_string();
    match usage {
        Some(usage) => log::warn!(
            target: "nemo_relay.daemon",
            event = "control_challenge_rejected",
            peer = peer.as_str(),
            reason = rejection.as_str(),
            role = usage.budget.role_name(),
            peer_pending = usage.peer_pending,
            peer_limit = usage.budget.per_peer,
            pool_pending = usage.pool_pending,
            pool_capacity = usage.budget.pool,
            suppressed_since_last_emit = suppressed_since_last_emit;
            "{}", rejection.detail()
        ),
        None => log::warn!(
            target: "nemo_relay.daemon",
            event = "control_challenge_rejected",
            peer = peer.as_str(),
            reason = rejection.as_str(),
            peer_connection_limit = CHALLENGES_PER_PEER_WINDOW,
            window_ms = CHALLENGE_LIFETIME_MS,
            peer_table_capacity = MAX_CHALLENGE_PEERS,
            suppressed_since_last_emit = suppressed_since_last_emit;
            "{}", rejection.detail()
        ),
    }
}

/// Diagnostic detail for a refused challenge: the reason and, for pending limits, the counts.
/// It names no peer address.
fn challenge_rejection_diagnostic(
    rejection: ChallengeRejection,
    usage: Option<ChallengeUsage>,
) -> String {
    match (rejection, usage) {
        (_, Some(usage)) => format!(
            "{}: {} challenge; peer pending {}/{}; pool pending {}/{}",
            rejection.as_str(),
            usage.budget.role_name(),
            usage.peer_pending,
            usage.budget.per_peer,
            usage.pool_pending,
            usage.budget.pool,
        ),
        (ChallengeRejection::PeerTableFull, None) => {
            format!("peer_table_full: {MAX_CHALLENGE_PEERS} peers tracked")
        }
        (_, None) => format!(
            "{}: {CHALLENGES_PER_PEER_WINDOW} control connections per peer in {CHALLENGE_LIFETIME_MS} ms",
            rejection.as_str(),
        ),
    }
}

async fn issue_challenge(
    State(state): State<Arc<DaemonState>>,
    peer: IpAddr,
    Json(request): Json<ChallengeRequest>,
) -> Response<Body> {
    if let Err(error) = request.initiator.validate() {
        return control_error(StatusCode::UNAUTHORIZED, error);
    }
    if request
        .initiator
        .protocol
        .negotiate(state.descriptor.protocol)
        .is_err()
    {
        return control_message(
            StatusCode::UPGRADE_REQUIRED,
            "daemon and client are incompatible; use compatible Relay binaries",
        );
    }
    if !has_required_transport_capabilities(&request.initiator) {
        return control_message(
            StatusCode::UPGRADE_REQUIRED,
            "component lacks required lossless streaming and trailer capabilities",
        );
    }
    if request.initiator.role == ComponentRole::Daemon
        || request.initiator_public_identity.fingerprint() != request.initiator_fingerprint
        || request.initiator_instance_id.is_empty()
        || request.initiator_instance_id.len() > 256
    {
        return control_message(StatusCode::UNAUTHORIZED, "invalid component identity");
    }
    let Some(budget) = ChallengeBudget::for_role(request.initiator.role, state.loopback_listener)
    else {
        return control_message(StatusCode::UNAUTHORIZED, "invalid component identity");
    };
    let now = now_unix_ms();
    let record = match ChallengeRecord::generate(now, CHALLENGE_LIFETIME_MS) {
        Ok(record) => record,
        Err(error) => return control_error(StatusCode::INTERNAL_SERVER_ERROR, error),
    };
    let challenge = record.challenge();
    let challenge_id = challenge.id;
    let signed_request = request.clone();
    let pending = PendingChallenge {
        request,
        record,
        peer,
    };
    let mut challenges = lock(&state.challenges);
    if let Err((rejection, usage)) = reserve_challenge_slot(&mut challenges, now, budget, peer) {
        drop(challenges);
        record_challenge_rejection(peer, rejection, Some(usage));
        return (
            StatusCode::TOO_MANY_REQUESTS,
            Json(json!({
                "error": {
                    "message": "too many pending authentication challenges",
                    "retry_after_ms": CHALLENGE_RETRY_AFTER_MS,
                }
            })),
        )
            .into_response();
    }
    challenges.insert(challenge.id, pending);
    drop(challenges);
    let mut response = ChallengeResponse {
        daemon: state.descriptor.clone(),
        daemon_instance_id: state.instance_id.clone(),
        daemon_public_identity: state.identity.public_identity(),
        daemon_fingerprint: state.identity.fingerprint(),
        challenge,
        daemon_challenge_proof: state.identity.sign(b"pending-daemon-challenge"),
    };
    let canonical =
        match crate::daemon::common::control::daemon_challenge_bytes(&signed_request, &response) {
            Ok(canonical) => canonical,
            Err(error) => {
                // The caller never learns this challenge's id, so free its slot here.
                lock(&state.challenges).remove(&challenge_id);
                return control_error(StatusCode::INTERNAL_SERVER_ERROR, error);
            }
        };
    response.daemon_challenge_proof = state.identity.sign(&canonical);
    Json(response).into_response()
}

/// Reserve a pending-challenge slot for `peer`, or report which limit was reached.
fn reserve_challenge_slot(
    challenges: &mut HashMap<ChallengeId, PendingChallenge>,
    now_unix_ms: u64,
    budget: ChallengeBudget,
    peer: IpAddr,
) -> Result<(), (ChallengeRejection, ChallengeUsage)> {
    challenges.retain(|_, pending| pending.record.challenge().expires_at_unix_ms > now_unix_ms);
    let (mut pool_pending, mut peer_pending) = (0, 0);
    for pending in challenges
        .values()
        .filter(|pending| pending.request.initiator.role == budget.role)
    {
        pool_pending += 1;
        if pending.peer == peer {
            peer_pending += 1;
        }
    }
    let usage = ChallengeUsage {
        budget,
        pool_pending,
        peer_pending,
    };
    if challenges.len() >= MAX_PENDING_CHALLENGES || pool_pending >= budget.pool {
        return Err((budget.pool_rejection(), usage));
    }
    if peer_pending >= budget.per_peer {
        return Err((ChallengeRejection::PeerLimit, usage));
    }
    Ok(())
}

fn reserve_worker_session_slot(
    sessions: &mut HashMap<String, WorkerControlSession>,
    now_unix_ms: u64,
    worker_id: &str,
    capacity: usize,
) -> bool {
    sessions
        .retain(|_, session| session.published || session.lease_expires_at_unix_ms > now_unix_ms);
    if sessions.contains_key(worker_id) {
        return false;
    }
    sessions
        .values()
        .filter(|session| !session.published)
        .count()
        < capacity
}

/// Run publication-fenced control transitions without parking Tokio runtime threads.
async fn blocking_control(
    transition: impl FnOnce() -> Response<Body> + Send + 'static,
) -> Response<Body> {
    tokio::task::spawn_blocking(transition)
        .await
        .unwrap_or_else(|error| {
            control_error(
                StatusCode::INTERNAL_SERVER_ERROR,
                CliError::Launch(format!("broker control transition task failed: {error}")),
            )
        })
}

async fn register_mcp(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(request): Json<McpRegisterRequest>,
) -> Response<Body> {
    blocking_control(move || register_mcp_blocking(State(state), headers, Json(request))).await
}

fn register_mcp_blocking(
    State(state): State<Arc<DaemonState>>,
    headers: HeaderMap,
    Json(request): Json<McpRegisterRequest>,
) -> Response<Body> {
    let credential = match public_credential(&headers) {
        Ok(Some(credential)) => credential,
        Ok(None) => {
            return control_message(
                StatusCode::UNAUTHORIZED,
                "exactly one route credential is required",
            );
        }
        Err(response) => return response,
    };
    let transcript = &request.proof.transcript;
    if transcript.initiator.role != ComponentRole::Mcp
        || transcript.route_token_digest != Some(credential)
    {
        return control_message(StatusCode::UNAUTHORIZED, "route credential proof mismatch");
    }
    let daemon_proof = match validate_registration(&state, &request.proof) {
        Ok(proof) => proof,
        Err(response) => return response,
    };
    if request
        .worker_network
        .verify(
            &transcript.daemon_target,
            &transcript.initiator_instance_id,
            &transcript.challenge_id,
            &transcript.initiator_fingerprint,
            &transcript.initiator_public_identity,
        )
        .is_err()
    {
        return control_message(
            StatusCode::UNAUTHORIZED,
            "invalid worker network hint proof",
        );
    }
    let session_id = match McpSessionId::new(transcript.initiator_instance_id.clone()) {
        Ok(session_id) => session_id,
        Err(error) => return control_error(StatusCode::BAD_REQUEST, error),
    };
    let now = now_unix_ms();
    expire_activation_routes(&state, now);
    let _publication = lock(&state.worker_generation_publication);
    expire_idle_routes_locked(&state);
    let mut launch = match fresh_launch(request.worker_network.hint.clone()) {
        Ok(launch) => launch,
        Err(error) => return control_error(StatusCode::INTERNAL_SERVER_ERROR, error),
    };
    state
        .sockets
        .defer_launch(transcript.initiator_fingerprint, &mut launch);
    let fresh_session_token = match random_secret(32).and_then(|secret| {
        SensitiveString::new(secret).map_err(|error| CliError::Launch(error.to_string()))
    }) {
        Ok(token) => token,
        Err(error) => return control_error(StatusCode::INTERNAL_SERVER_ERROR, error),
    };
    let lease_expires_at_unix_ms = u64::MAX;
    let mut sessions = lock(&state.mcp_sessions);
    sessions.retain(|_, session| session.lease_expires_at_unix_ms > now);
    if !sessions.contains_key(session_id.as_str()) && sessions.len() >= MAX_MCP_CONTROL_SESSIONS {
        return control_message(StatusCode::TOO_MANY_REQUESTS, "too many live MCP sessions");
    }
    let (session_token, reuse_session) = match select_mcp_session_token(
        &sessions,
        session_id.as_str(),
        transcript.initiator_fingerprint,
        credential,
        request.worker_network.hint.clone(),
        now,
        fresh_session_token,
    ) {
        Ok(selection) => selection,
        Err(response) => return response,
    };
    // Enrollment is open to reachable clients with a valid identity proof. The registry binds
    // this credential digest to that fingerprint's route, never rebinding a bound digest, and
    // admits a bounded number of distinct tokens per fingerprint.
    let directive = match state.registry.register_mcp(
        McpRegistration {
            fingerprint: transcript.initiator_fingerprint,
            token_digest: credential,
            session_id: session_id.clone(),
            lease_expires_at_unix_ms,
        },
        launch,
    ) {
        Ok(directive) => directive,
        Err(error) => {
            if error == RegistryError::RouteTokenLimitReached {
                let fingerprint = transcript.initiator_fingerprint.to_string();
                log::warn!(
                    target: "nemo_relay.daemon",
                    event = "mcp_registration_rejected",
                    fingerprint = fingerprint.as_str(),
                    reason = "route_token_limit_reached";
                    "Rejected a new client token for an identity that holds the maximum number of route tokens"
                );
            }
            return registry_error(error);
        }
    };
    if reuse_session {
        let session = sessions
            .get_mut(session_id.as_str())
            .expect("a selected reusable MCP session must still exist while locked");
        session.lease_expires_at_unix_ms = lease_expires_at_unix_ms;
    } else {
        sessions.insert(
            session_id.as_str().to_owned(),
            McpControlSession {
                fingerprint: transcript.initiator_fingerprint,
                token_digest: credential,
                secret_digest: TokenDigest::from_token(session_token.expose().as_bytes()),
                secret: session_token.clone(),
                lease_expires_at_unix_ms,
                last_sequence: 0,
                last_request_id: String::new(),
                worker_network: request.worker_network.hint,
                released: false,
                idle_retention: transcript
                    .initiator
                    .capabilities
                    .contains(crate::daemon::common::control::WORKER_IDLE_RETENTION_CAPABILITY)
                    && state
                        .descriptor
                        .capabilities
                        .contains(crate::daemon::common::control::WORKER_IDLE_RETENTION_CAPABILITY),
            },
        );
    }
    drop(sessions);
    if !reuse_session {
        lock(&state.pending_directives).remove(session_id.as_str());
    }
    remember_activation(&state, transcript.initiator_fingerprint, &directive);
    let directive = state
        .sockets
        .directive(transcript.initiator_fingerprint, directive);
    if !reuse_session {
        let fingerprint = transcript.initiator_fingerprint.to_string();
        log::info!(
            target: "nemo_relay.daemon",
            event = "mcp_added",
            fingerprint = fingerprint.as_str(),
            mcp_session_id = session_id.as_str(),
            route_action = directive_name(&directive);
            "MCP session added to daemon route"
        );
    }
    Json(McpRegisterResponse {
        daemon_proof,
        session_token,
        directive,
    })
    .into_response()
}

#[allow(clippy::result_large_err)]
fn select_mcp_session_token(
    sessions: &HashMap<String, McpControlSession>,
    session_id: &str,
    fingerprint: Fingerprint,
    token_digest: TokenDigest,
    worker_network: WorkerNetworkHint,
    now_unix_ms: u64,
    fresh: SensitiveString,
) -> Result<(SensitiveString, bool), Response<Body>> {
    let reusable = sessions
        .get(session_id)
        .filter(|session| session.lease_expires_at_unix_ms > now_unix_ms && !session.released);
    if reusable.is_some_and(|session| {
        session.fingerprint != fingerprint
            || !session.token_digest.matches(&token_digest)
            || session.worker_network != worker_network
    }) {
        return Err(control_message(
            StatusCode::UNAUTHORIZED,
            "MCP session ID is already bound to another authenticated route",
        ));
    }
    Ok(reusable.map_or((fresh, false), |session| (session.secret.clone(), true)))
}

async fn release_mcp(
    State(state): State<Arc<DaemonState>>,
    Json(request): Json<SessionRequest<crate::daemon::common::control::ReleasePayload>>,
) -> Response<Body> {
    blocking_control(move || release_mcp_blocking(State(state), Json(request))).await
}

fn release_mcp_blocking(
    State(state): State<Arc<DaemonState>>,
    Json(request): Json<SessionRequest<crate::daemon::common::control::ReleasePayload>>,
) -> Response<Body> {
    let authenticated = match authenticate_mcp(&state, &request, None) {
        Ok(authenticated) => authenticated,
        Err(response) => return response,
    };
    if authenticated.released {
        return if authenticated.duplicate {
            StatusCode::NO_CONTENT.into_response()
        } else {
            control_message(StatusCode::UNAUTHORIZED, "MCP session was already released")
        };
    }
    if authenticated.duplicate {
        return StatusCode::NO_CONTENT.into_response();
    }
    if let Some(activation_id) = &request.payload.retained_activation_id {
        let supported = lock(&state.mcp_sessions)
            .get(authenticated.session_id.as_str())
            .is_some_and(|session| session.idle_retention);
        if !supported || activation_id.is_empty() || activation_id.len() > 128 {
            return control_message(StatusCode::BAD_REQUEST, "invalid activation retention");
        }
    }
    // Wait for durable publication before taking a route gate used by async handlers.
    let _publication = lock(&state.worker_generation_publication);
    let gate = state.sockets.route_gate(authenticated.fingerprint);
    let _route = lock(&gate);
    expire_idle_routes_locked(&state);
    let action = match state.registry.release_mcp_with_retention(
        authenticated.fingerprint,
        &authenticated.session_id,
        now_unix_ms().saturating_add(DRAIN_LIFETIME_MS),
        request.payload.retained_activation_id.as_deref(),
    ) {
        Ok(action) => action,
        Err(RegistryError::UnknownRoute | RegistryError::UnknownMcpSession) => {
            return StatusCode::NO_CONTENT.into_response();
        }
        Err(error) => return registry_error(error),
    };
    if let Some(session) = lock(&state.mcp_sessions).get_mut(authenticated.session_id.as_str()) {
        session.released = true;
    }
    lock(&state.pending_directives).remove(authenticated.session_id.as_str());
    log_mcp_removed(
        authenticated.fingerprint,
        &authenticated.session_id,
        "released",
        &action,
    );
    handle_release_action(Arc::clone(&state), authenticated.fingerprint, action);
    StatusCode::NO_CONTENT.into_response()
}

async fn cancel_activation(
    State(state): State<Arc<DaemonState>>,
    Json(request): Json<SessionRequest<crate::daemon::common::control::CancelActivationPayload>>,
) -> Response<Body> {
    blocking_control(move || cancel_activation_blocking(State(state), Json(request))).await
}

fn cancel_activation_blocking(
    State(state): State<Arc<DaemonState>>,
    Json(request): Json<SessionRequest<crate::daemon::common::control::CancelActivationPayload>>,
) -> Response<Body> {
    let authenticated = match authenticate_mcp(&state, &request, None) {
        Ok(authenticated) => authenticated,
        Err(response) => return response,
    };
    if request.payload.activation_id.len() > 128 || authenticated.released {
        return control_message(StatusCode::BAD_REQUEST, "invalid activation cancellation");
    }
    // This runs on the blocking pool and fences cancellation against durable publication.
    let _publication = lock(&state.worker_generation_publication);
    match state.registry.cancel_activation(
        authenticated.fingerprint,
        &authenticated.session_id,
        &request.payload.activation_id,
    ) {
        Ok(outcome) => {
            if outcome == crate::daemon::common::control::ActivationCancellation::Cancelled {
                revoke_activation(&state, &request.payload.activation_id);
                cancel_staged_activation(
                    &state,
                    &request.payload.activation_id,
                    "activation_cancelled",
                );
            }
            state.sockets.changed.notify_waiters();
            Json(outcome).into_response()
        }
        Err(error) => registry_error(error),
    }
}

async fn activation_failed(
    State(state): State<Arc<DaemonState>>,
    Json(request): Json<SessionRequest<ActivationFailedPayload>>,
) -> Response<Body> {
    blocking_control(move || activation_failed_blocking(State(state), Json(request))).await
}

fn activation_failed_blocking(
    State(state): State<Arc<DaemonState>>,
    Json(request): Json<SessionRequest<ActivationFailedPayload>>,
) -> Response<Body> {
    if request.payload.activation_id.len() > 128 {
        return control_message(
            StatusCode::BAD_REQUEST,
            "activation failure payload is too large",
        );
    }
    let authenticated = match authenticate_mcp(&state, &request, None) {
        Ok(authenticated) => authenticated,
        Err(response) => return response,
    };
    if authenticated.released {
        return control_message(StatusCode::UNAUTHORIZED, "MCP session was already released");
    }
    if authenticated.duplicate {
        return StatusCode::NO_CONTENT.into_response();
    }
    let _publication = lock(&state.worker_generation_publication);
    match state
        .registry
        .mark_activation_failed(authenticated.fingerprint, &request.payload.activation_id)
    {
        Ok(()) => {
            revoke_activation(&state, &request.payload.activation_id);
            cancel_staged_activation(&state, &request.payload.activation_id, "activation_failed");
            let class = if matches!(
                request.payload.failure_reason,
                crate::daemon::common::control::WorkerActivationFailureReason::WorkerReadinessTimeout
            ) {
                FailureClass::Timeout
            } else {
                FailureClass::Unknown
            };
            diag::record(
                DaemonFailureCode::ActivationReported,
                class,
                request.payload.failure_reason.as_str(),
            );
            let fingerprint = authenticated.fingerprint.to_string();
            log::error!(
                target: "nemo_relay.daemon",
                event = "worker_activation_failed",
                fingerprint = fingerprint.as_str(),
                route_mode = "pass_through",
                failure_reason = request.payload.failure_reason.as_str(),
                retry_after_ms = state.registry.activation_retry(authenticated.fingerprint).1;

                "Worker activation failed; route changed to pass-through"
            );
            StatusCode::NO_CONTENT.into_response()
        }
        Err(RegistryError::ActivationMismatch | RegistryError::InvalidState { .. }) => {
            StatusCode::NO_CONTENT.into_response()
        }
        Err(error) => registry_error(error),
    }
}

async fn register_worker(
    State(state): State<Arc<DaemonState>>,
    Json(request): Json<WorkerRegisterRequest>,
) -> Response<Body> {
    blocking_control(move || register_worker_blocking(State(state), Json(request))).await
}

fn register_worker_blocking(
    State(state): State<Arc<DaemonState>>,
    Json(request): Json<WorkerRegisterRequest>,
) -> Response<Body> {
    if request.proof.transcript.initiator.role != ComponentRole::Worker
        || request.proof.transcript.route_token_digest.is_some()
    {
        return control_message(StatusCode::UNAUTHORIZED, "invalid worker proof");
    }
    let daemon_proof = match validate_registration(&state, &request.proof) {
        Ok(proof) => proof,
        Err(response) => return response,
    };
    let _publication = lock(&state.worker_generation_publication);
    let now = now_unix_ms();
    expire_idle_routes_locked(&state);
    let (activation_fingerprint, replay) = {
        let mut activations = lock(&state.activations);
        let Some(activation) = activations.get_mut(&request.activation_id) else {
            return control_message(
                StatusCode::UNAUTHORIZED,
                "unknown or consumed activation grant",
            );
        };
        if activation.deadline_unix_ms <= now
            || activation.fingerprint != request.proof.transcript.initiator_fingerprint
            || !activation.secret_digest.matches(&TokenDigest::from_token(
                request.activation_token.expose().as_bytes(),
            ))
        {
            return control_message(StatusCode::UNAUTHORIZED, "invalid activation grant");
        }
        if !activation_endpoint_matches(&request.endpoint, activation) {
            let fingerprint = activation.fingerprint;
            drop(activations);
            let _ = state
                .registry
                .mark_activation_failed(fingerprint, &request.activation_id);
            revoke_activation(&state, &request.activation_id);
            return control_message(
                StatusCode::BAD_REQUEST,
                "worker endpoint does not match the signed activation policy",
            );
        }
        if activation.consumed {
            (activation.fingerprint, true)
        } else {
            activation.consumed = true;
            (activation.fingerprint, false)
        }
    };
    if replay {
        return replay_worker_registration(
            &state,
            activation_fingerprint,
            &request.worker_id,
            &request.endpoint,
            request.tls_root_certificate.as_deref(),
            Some(&request.activation_id),
            None,
            request.diagnostics.as_ref(),
            daemon_proof,
        )
        .unwrap_or_else(|| {
            control_message(
                StatusCode::UNAUTHORIZED,
                "activation grant was consumed by another worker registration",
            )
        });
    }
    let publication = WorkerPublication::Activation {
        activation_id: request.activation_id.clone(),
    };
    let worker_id = request.worker_id;
    let response = stage_worker(
        &state,
        request.proof.transcript.initiator.binary_version,
        activation_fingerprint,
        worker_id.clone(),
        request.endpoint,
        request.tls_root_certificate,
        None,
        publication.clone(),
        request.diagnostics,
        daemon_proof,
    );
    if response.status().is_success()
        && let Err(error) = state
            .registry
            .mark_activation_registered(activation_fingerprint, &request.activation_id)
    {
        lock(&state.worker_sessions).remove(&worker_id);
        fail_worker_publication(&state, activation_fingerprint, &publication);
        return registry_error(error);
    }
    if !response.status().is_success() {
        let fingerprint = activation_fingerprint.to_string();
        log::error!(
            target: "nemo_relay.daemon",
            event = "worker_registration_failed",
            fingerprint = fingerprint.as_str(),
            worker_id = worker_id.as_str(),
            status = response.status().as_u16(),
            route_mode = "pass_through";
            "Worker registration failed; route changed to pass-through"
        );
        fail_worker_publication(&state, activation_fingerprint, &publication);
    }
    response
}

async fn recover_worker(
    State(state): State<Arc<DaemonState>>,
    Json(request): Json<WorkerRecoverRequest>,
) -> Response<Body> {
    if request.proof.transcript.initiator.role != ComponentRole::Worker
        || request.proof.transcript.route_token_digest.is_some()
    {
        return control_message(StatusCode::UNAUTHORIZED, "invalid worker proof");
    }
    let daemon_proof = match validate_registration(&state, &request.proof) {
        Ok(proof) => proof,
        Err(response) => return response,
    };
    let fingerprint = request.proof.transcript.initiator_fingerprint;
    if request
        .generation_grant
        .verify(
            &request.worker_id,
            fingerprint,
            &request.endpoint,
            request.tls_root_certificate.as_deref(),
            &state.identity.public_identity(),
        )
        .is_err()
    {
        return control_message(
            StatusCode::UNAUTHORIZED,
            "invalid worker recovery generation",
        );
    }
    if state.sockets.draining(&request.worker_id) {
        return replay_worker_registration(
            &state,
            fingerprint,
            &request.worker_id,
            &request.endpoint,
            request.tls_root_certificate.as_deref(),
            None,
            Some(&request.generation_grant.generation_id),
            request.diagnostics.as_ref(),
            daemon_proof,
        )
        .unwrap_or_else(|| {
            control_message(StatusCode::UNAUTHORIZED, "draining worker session expired")
        });
    }
    tokio::task::spawn_blocking(move || {
        recover_worker_after_validation(state, request, daemon_proof, fingerprint)
    })
    .await
    .unwrap_or_else(|error| {
        control_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            CliError::Launch(format!("worker recovery task failed: {error}")),
        )
    })
}

fn recover_worker_after_validation(
    state: Arc<DaemonState>,
    request: WorkerRecoverRequest,
    daemon_proof: HandshakeProof,
    fingerprint: Fingerprint,
) -> Response<Body> {
    match state
        .active_worker_generations
        .matches(fingerprint, &request.generation_grant.generation_id)
    {
        Ok(true) => {}
        Ok(false) => {
            return control_message(
                StatusCode::UNAUTHORIZED,
                "invalid worker recovery generation",
            );
        }
        Err(error) => return control_error(StatusCode::INTERNAL_SERVER_ERROR, error),
    }
    if let Some(response) = replay_worker_registration(
        &state,
        fingerprint,
        &request.worker_id,
        &request.endpoint,
        request.tls_root_certificate.as_deref(),
        None,
        Some(&request.generation_grant.generation_id),
        request.diagnostics.as_ref(),
        daemon_proof.clone(),
    ) {
        return response;
    }
    let permit = match state
        .registry
        .authorize_worker_recovery(fingerprint, &request.worker_id)
    {
        Ok(permit) => permit,
        Err(error) => return registry_error(error),
    };
    let generation_id = request.generation_grant.generation_id.clone();
    let launch_activation_id = match state
        .active_worker_generations
        .launch_activation_id(fingerprint, &generation_id)
    {
        Ok(activation_id) => activation_id,
        Err(error) => return control_error(StatusCode::INTERNAL_SERVER_ERROR, error),
    };
    let publication = WorkerPublication::Recovery {
        permit,
        launch_activation_id,
    };
    let worker_id = request.worker_id;
    let response = stage_worker(
        &state,
        request.proof.transcript.initiator.binary_version,
        fingerprint,
        worker_id.clone(),
        request.endpoint,
        request.tls_root_certificate,
        Some(request.generation_grant),
        publication.clone(),
        request.diagnostics,
        daemon_proof,
    );
    if !response.status().is_success()
        && revoke_active_worker_generation(&state, fingerprint, &generation_id)
    {
        let fingerprint_text = fingerprint.to_string();
        log::error!(
            target: "nemo_relay.daemon",
            event = "worker_recovery_failed",
            fingerprint = fingerprint_text.as_str(),
            worker_id = worker_id.as_str(),
            status = response.status().as_u16(),
            route_mode = "pass_through";
            "Worker recovery failed; route changed to pass-through"
        );
        fail_worker_publication(&state, fingerprint, &publication);
    }
    response
}

#[allow(clippy::too_many_arguments)]
fn replay_worker_registration(
    state: &DaemonState,
    fingerprint: Fingerprint,
    worker_id: &str,
    endpoint: &str,
    tls_root_certificate: Option<&str>,
    activation_id: Option<&str>,
    generation_id: Option<&str>,
    offer: Option<&diag::DiagnosticOffer>,
    daemon_proof: HandshakeProof,
) -> Option<Response<Body>> {
    let mut sessions = lock(&state.worker_sessions);
    let session = sessions.get_mut(worker_id)?;
    let publication_matches = match (&session.publication, activation_id, generation_id) {
        (
            WorkerPublication::Activation {
                activation_id: staged,
            },
            Some(expected),
            None,
        ) => staged == expected,
        (_, None, Some(expected)) => session.generation_grant.generation_id == expected,
        _ => false,
    };
    if session.fingerprint != fingerprint
        || session.pending_target.endpoint() != endpoint
        || !publication_matches
        || session
            .generation_grant
            .verify(
                worker_id,
                fingerprint,
                endpoint,
                tls_root_certificate,
                &state.identity.public_identity(),
            )
            .is_err()
    {
        return None;
    }
    // Replayed control replies keep authority stable; reconnect/source replacement rotates it.
    if !session.diagnostic_revoked
        && (!session.diagnostic_connected || session.diagnostic_offer.as_ref() != offer)
    {
        session.diagnostic_poll_stopped = false;
        session.diagnostic_offer = offer.cloned();
        session.diagnostic_grant =
            diagnostic_collection::grant(state, offer, &session.generation_grant.generation_id);
    }
    let data_token =
        SensitiveString::new(session.pending_target.session_token().to_owned()).ok()?;
    Some(worker_registration_response(WorkerRegisterResponse {
        diagnostics: session.diagnostic_grant.clone(),
        daemon_proof,
        session_token: session.secret.clone(),
        data_token,
        generation_grant: session.generation_grant.clone(),
    }))
}

#[allow(clippy::too_many_arguments)]
fn stage_worker(
    state: &Arc<DaemonState>,
    binary_version: String,
    fingerprint: Fingerprint,
    worker_id: String,
    endpoint: String,
    tls_root_certificate: Option<String>,
    generation_grant: Option<WorkerGenerationGrant>,
    publication: WorkerPublication,
    diagnostic_offer: Option<diag::DiagnosticOffer>,
    daemon_proof: HandshakeProof,
) -> Response<Body> {
    if worker_id.is_empty()
        || worker_id.len() > super::collection::MAX_WORKER_ID_BYTES
        || endpoint.len() > 2_048
        || validate_worker_endpoint(&endpoint, tls_root_certificate.as_deref()).is_err()
    {
        return control_message(StatusCode::BAD_REQUEST, "invalid worker endpoint");
    }
    let generation_grant = match generation_grant {
        Some(grant) => grant,
        None => match WorkerGenerationGrant::issue(
            &worker_id,
            fingerprint,
            &endpoint,
            tls_root_certificate.as_deref(),
            &state.identity,
        ) {
            Ok(grant) => grant,
            Err(error) => return control_error(StatusCode::INTERNAL_SERVER_ERROR, error),
        },
    };
    let control_secret = match random_secret(32).and_then(|secret| {
        SensitiveString::new(secret).map_err(|error| CliError::Launch(error.to_string()))
    }) {
        Ok(secret) => secret,
        Err(error) => return control_error(StatusCode::INTERNAL_SERVER_ERROR, error),
    };
    let data_secret = match random_secret(32).and_then(|secret| {
        SensitiveString::new(secret).map_err(|error| CliError::Launch(error.to_string()))
    }) {
        Ok(secret) => secret,
        Err(error) => return control_error(StatusCode::INTERNAL_SERVER_ERROR, error),
    };
    let websocket_client = match crate::daemon::common::worker_tls::worker_websocket_client(
        tls_root_certificate.as_deref(),
    ) {
        Ok(client) => client,
        Err(error) => return control_error(StatusCode::BAD_REQUEST, error),
    };
    let mut worker_sessions = lock(&state.worker_sessions);
    if !reserve_worker_session_slot(
        &mut worker_sessions,
        now_unix_ms(),
        &worker_id,
        super::collection::MAX_STAGED_WORKER_SESSIONS,
    ) {
        return control_message(
            StatusCode::TOO_MANY_REQUESTS,
            "too many staged worker sessions",
        );
    }
    // Select or construct the process-wide pool only after this worker has won admission. Keeping
    // the session lock through the synchronous client construction makes the collision check and
    // insertion atomic, without holding it across connection acquisition or network I/O.
    let worker_client = match state.worker_clients.client(tls_root_certificate.as_deref()) {
        Ok(client) => client,
        Err(error) => return control_error(StatusCode::BAD_REQUEST, error),
    };
    let hook_client = match state
        .worker_clients
        .hook_client(tls_root_certificate.as_deref())
    {
        Ok(client) => client,
        Err(error) => return control_error(StatusCode::BAD_REQUEST, error),
    };
    let target = match WorkerTarget::with_shared_client(
        worker_id.clone(),
        endpoint,
        data_secret.clone(),
        worker_client,
    ) {
        Ok(target) => Arc::new(
            target
                .with_binary_version(binary_version)
                .with_hook_client(hook_client)
                .with_websocket_client(websocket_client),
        ),
        Err(error) => return control_error(StatusCode::BAD_REQUEST, error),
    };
    let diagnostic_grant = diagnostic_collection::grant(
        state,
        diagnostic_offer.as_ref(),
        &generation_grant.generation_id,
    );
    worker_sessions.insert(
        worker_id.clone(),
        WorkerControlSession {
            diagnostic_offer,
            diagnostic_grant: diagnostic_grant.clone(),
            diagnostic_connected: false,
            diagnostic_revoked: false,
            diagnostic_poll_stopped: false,
            fingerprint,
            worker_id,
            secret_digest: TokenDigest::from_token(control_secret.expose().as_bytes()),
            secret: control_secret.clone(),
            last_sequence: 0,
            last_request_id: String::new(),
            lease_expires_at_unix_ms: u64::MAX,
            pending_target: Arc::clone(&target),
            publication: publication.clone(),
            published: false,
            generation_grant: generation_grant.clone(),
        },
    );
    drop(worker_sessions);
    let fingerprint = fingerprint.to_string();
    log::info!(
        target: "nemo_relay.daemon",
        event = "worker_staged",
        fingerprint = fingerprint.as_str(),
        worker_id = target.worker_id(),
        endpoint = target.endpoint(),
        publication = publication_name(&publication);
        "Worker registered and is awaiting readiness"
    );
    worker_registration_response(WorkerRegisterResponse {
        diagnostics: diagnostic_grant,
        daemon_proof,
        session_token: control_secret,
        data_token: data_secret,
        generation_grant,
    })
}

fn worker_registration_response(reply: WorkerRegisterResponse) -> Response<Body> {
    // Carry the exact returned identity through to socket publication without
    // recovering it from serialized JSON or a potentially replaced session.
    let admission = WorkerAdmission {
        secret_digest: TokenDigest::from_token(reply.session_token.expose().as_bytes()),
        generation_id: reply.generation_grant.generation_id.clone(),
    };
    let mut response = Json(reply).into_response();
    response.extensions_mut().insert(admission);
    response
}

struct ReadyWorker {
    fingerprint: Fingerprint,
    target: Arc<WorkerTarget>,
    publication: WorkerPublication,
    generation_id: String,
    published: bool,
}

#[cfg(test)]
async fn ready_worker(
    State(state): State<Arc<DaemonState>>,
    Json(request): Json<SessionRequest<WorkerReadyPayload>>,
) -> Response<Body> {
    let candidate = match prepare_ready_worker(&state, &request) {
        Ok(candidate) => candidate,
        Err(response) => return response,
    };
    let probe = probe_worker(&candidate.target).await;
    finish_ready_worker(state, candidate, probe).await
}

#[allow(clippy::result_large_err)]
fn prepare_ready_worker(
    state: &DaemonState,
    request: &SessionRequest<WorkerReadyPayload>,
) -> Result<ReadyWorker, Response<Body>> {
    let mut sessions = lock(&state.worker_sessions);
    let Some(session) = sessions.get_mut(&request.session_id) else {
        return Err(control_message(
            StatusCode::UNAUTHORIZED,
            "unknown worker session",
        ));
    };
    if request.payload.worker_id != session.worker_id {
        return Err(control_message(
            StatusCode::UNAUTHORIZED,
            "worker identity mismatch",
        ));
    }
    authenticate_sequence(
        session.secret_digest,
        &mut session.last_sequence,
        &mut session.last_request_id,
        request,
    )?;
    Ok(ReadyWorker {
        fingerprint: session.fingerprint,
        target: Arc::clone(&session.pending_target),
        publication: session.publication.clone(),
        generation_id: session.generation_grant.generation_id.clone(),
        published: session.published,
    })
}

async fn finish_ready_worker(
    state: Arc<DaemonState>,
    candidate: ReadyWorker,
    probe: Result<(), CliError>,
) -> Response<Body> {
    let ReadyWorker {
        fingerprint,
        target,
        publication,
        generation_id,
        published,
    } = candidate;
    if let Err(error) = probe {
        diag::record(
            DaemonFailureCode::Readiness,
            FailureClass::Unknown,
            "Worker readiness attempt failed",
        );
        if published {
            let fingerprint_text = fingerprint.to_string();
            log::error!(
                target: "nemo_relay.daemon",
                event = "worker_readiness_failed",
                fingerprint = fingerprint_text.as_str(),
                worker_id = target.worker_id(),
                error_kind = error.log_kind(),
                route_mode = "recovering";
                "Published worker readiness probe failed during control recovery: {error}"
            );
            // Retain a published session through recovery failures: its disconnect grace owns
            // generation revocation and replacement, and another probe may still succeed.
            return control_error(StatusCode::BAD_GATEWAY, error);
        }
        let fail_route = match &publication {
            WorkerPublication::Activation { .. } => true,
            WorkerPublication::Recovery { .. } => {
                let revoke_state = Arc::clone(&state);
                tokio::task::spawn_blocking(move || {
                    revoke_active_worker_generation(&revoke_state, fingerprint, &generation_id)
                })
                .await
                .unwrap_or_else(|error| {
                    log::error!(
                        target: "nemo_relay.daemon",
                        event = "worker_generation_revocation_join_failed",
                        error_kind = if error.is_panic() { "panic" } else { "cancelled" };
                        "Worker generation revocation task failed after readiness probe; continuing cleanup"
                    );
                    true
                })
            }
        };
        let fingerprint_text = fingerprint.to_string();
        if fail_route {
            log::error!(
                target: "nemo_relay.daemon",
                event = "worker_readiness_failed",
                fingerprint = fingerprint_text.as_str(),
                worker_id = target.worker_id(),
                error_kind = error.log_kind(),
                route_mode = "pass_through";
                "Worker readiness probe failed; route changed to pass-through: {error}"
            );
        } else {
            log::error!(
                target: "nemo_relay.daemon",
                event = "worker_readiness_failed",
                fingerprint = fingerprint_text.as_str(),
                worker_id = target.worker_id(),
                error_kind = error.log_kind(),
                route_mode = "recovering";
                "Worker readiness probe failed during recovery: {error}"
            );
        }
        if fail_route {
            fail_worker_publication(&state, fingerprint, &publication);
        }
        lock(&state.worker_sessions).remove(target.worker_id());
        return control_error(StatusCode::BAD_GATEWAY, error);
    }
    if published {
        return StatusCode::NO_CONTENT.into_response();
    }
    tokio::task::spawn_blocking(move || {
        publish_ready_worker(state, fingerprint, target, publication, generation_id)
    })
    .await
    .unwrap_or_else(|error| {
        control_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            CliError::Launch(format!("worker readiness publication task failed: {error}")),
        )
    })
}

fn publish_ready_worker(
    state: Arc<DaemonState>,
    fingerprint: Fingerprint,
    target: Arc<WorkerTarget>,
    publication: WorkerPublication,
    generation_id: String,
) -> Response<Body> {
    // This serializes the durable generation update with broker publication so restart recovery
    // cannot race a replacement readiness probe. The complete file-backed transaction runs on a
    // blocking thread and this section performs no network I/O.
    let _generation_publication = lock(&state.worker_generation_publication);
    expire_idle_routes_locked(&state);
    let previous_generation = match &publication {
        WorkerPublication::Activation { activation_id } => {
            let current = lock(&state.activations)
                .get(activation_id)
                .is_some_and(|activation| {
                    activation.fingerprint == fingerprint && activation.consumed
                });
            if !current {
                lock(&state.worker_sessions).remove(target.worker_id());
                return control_message(
                    StatusCode::UNAUTHORIZED,
                    "worker activation is no longer current",
                );
            }
            match state.active_worker_generations.publish(
                fingerprint,
                &generation_id,
                Some(activation_id),
            ) {
                Ok(previous) => previous,
                Err(error) => {
                    fail_worker_publication(&state, fingerprint, &publication);
                    lock(&state.worker_sessions).remove(target.worker_id());
                    return control_error(StatusCode::INTERNAL_SERVER_ERROR, error);
                }
            }
        }
        WorkerPublication::Recovery { .. } => {
            match state
                .active_worker_generations
                .matches(fingerprint, &generation_id)
            {
                Ok(true) => {}
                Ok(false) => {
                    lock(&state.worker_sessions).remove(target.worker_id());
                    return control_message(
                        StatusCode::UNAUTHORIZED,
                        "worker recovery generation was revoked before readiness",
                    );
                }
                Err(error) => {
                    fail_worker_publication(&state, fingerprint, &publication);
                    lock(&state.worker_sessions).remove(target.worker_id());
                    return control_error(StatusCode::INTERNAL_SERVER_ERROR, error);
                }
            }
            None
        }
    };
    let publication_result = match &publication {
        WorkerPublication::Activation { activation_id } => state
            .registry
            .mark_worker_ready(fingerprint, activation_id, Arc::clone(&target))
            .map(|()| Some(activation_id.clone())),
        WorkerPublication::Recovery {
            permit,
            launch_activation_id,
        } => state.registry.publish_recovered_worker(
            fingerprint,
            permit,
            launch_activation_id.as_deref(),
            Arc::clone(&target),
        ),
    };
    let canceled_activation = match publication_result {
        Ok(canceled_activation) => canceled_activation,
        Err(error) => {
            if matches!(&publication, WorkerPublication::Activation { .. })
                && let Err(restore_error) = state.active_worker_generations.restore_if_matches(
                    fingerprint,
                    &generation_id,
                    previous_generation.as_ref(),
                )
            {
                log::error!(
                    target: "nemo_relay.daemon",
                    event = "worker_generation_restore_failed",
                    error_kind = restore_error.log_kind();
                    "Failed to restore durable worker generation after publication race"
                );
            }
            lock(&state.worker_sessions).remove(target.worker_id());
            return registry_error(error);
        }
    };
    state.sockets.restored(fingerprint);
    if let Some(activation_id) = canceled_activation {
        revoke_activation(&state, &activation_id);
    }
    if let Some(session) = lock(&state.worker_sessions).get_mut(target.worker_id()) {
        session.published = true;
        session.lease_expires_at_unix_ms = u64::MAX;
    }
    let startup_elapsed_ms = state.registry.startup_elapsed_ms(fingerprint);
    let fingerprint = fingerprint.to_string();
    let worker_version = target.binary_version().unwrap_or("unknown");
    let daemon_version = state.descriptor.binary_version.as_str();
    let version_mismatch = worker_version != daemon_version;
    log::log!(
        target: "nemo_relay.daemon",
        if version_mismatch { log::Level::Warn } else { log::Level::Info },
        event = "worker_added",
        worker_version = worker_version,
        daemon_version = daemon_version,
        version_mismatch = version_mismatch,
        startup_elapsed_ms = startup_elapsed_ms,
        fingerprint = fingerprint.as_str(),
        worker_id = target.worker_id(),
        endpoint = target.endpoint(),
        publication = publication_name(&publication),
        route_mode = "worker";
        "{}",
        if version_mismatch {
            "Worker added to daemon route with a different binary version. Recovery is allowed. Close all affected harnesses and wait for their workers to exit before reopening them"
        } else {
            "Worker added to daemon route"
        }
    );
    StatusCode::NO_CONTENT.into_response()
}

fn fail_worker_publication(
    state: &DaemonState,
    fingerprint: Fingerprint,
    publication: &WorkerPublication,
) {
    state.sockets.changed.notify_waiters();
    let canceled_activation = match publication {
        WorkerPublication::Activation { activation_id } => state
            .registry
            .mark_activation_failed(fingerprint, activation_id)
            .ok()
            .map(|()| activation_id.clone()),
        WorkerPublication::Recovery { permit, .. } => state
            .registry
            .mark_recovery_failed(fingerprint, permit)
            .ok()
            .flatten(),
    };
    if let Some(activation_id) = canceled_activation {
        revoke_activation(state, &activation_id);
    }
}

async fn probe_worker(target: &Arc<WorkerTarget>) -> Result<(), CliError> {
    let uri = format!(
        "{}{}",
        target.endpoint().trim_end_matches('/'),
        WORKER_PROBE_PATH
    )
    .parse::<Uri>()
    .map_err(|error| CliError::Launch(format!("invalid worker readiness endpoint: {error}")))?;
    let request = Request::get(uri)
        .header(WORKER_TOKEN_HEADER, target.session_token())
        .body(box_body(http_body_util::Empty::<Bytes>::new()))?;
    let response = tokio::time::timeout(
        Duration::from_secs(2),
        target.hook_client().request(request),
    )
    .await
    .map_err(|_| CliError::Launch("worker readiness probe timed out".into()))?
    .map_err(|error| CliError::Launch(format!("worker readiness probe failed: {error}")))?;
    if response.status() != StatusCode::NO_CONTENT {
        return Err(CliError::Launch(format!(
            "worker readiness probe returned HTTP {}",
            response.status()
        )));
    }
    Ok(())
}

async fn public_proxy(state: State<Arc<DaemonState>>, request: Request<Body>) -> Response<Body> {
    let catalog =
        request.method() == Method::GET && matches!(request.uri().path(), "/models" | "/v1/models");
    let mut response = public_proxy_inner(state, request).await;
    if catalog {
        // Shared catalog URLs are keyed by a private credential, not by their URI. Override
        // provider cache policy for GET responses, without changing LLM streaming headers.
        response.headers_mut().insert(
            axum::http::header::CACHE_CONTROL,
            HeaderValue::from_static("no-store"),
        );
    }
    response
}

async fn public_proxy_inner(
    State(state): State<Arc<DaemonState>>,
    mut request: Request<Body>,
) -> Response<Body> {
    let Some(route) = PublicRoute::from_request(request.uri().path(), request.headers()) else {
        return crate::operational::unmatched_route(
            "daemon",
            request.method(),
            request.uri(),
            StatusCode::NOT_FOUND,
        )
        .into_response();
    };
    let credential = match public_credential(request.headers()) {
        Ok(credential) => credential,
        Err(response) => return response,
    };
    // `--require-worker` promises that no request bypasses a worker, so it keeps rejecting
    // requests that cannot be attributed to a route.
    if credential.is_none() && state.registry.requires_worker() {
        return control_message(
            StatusCode::UNAUTHORIZED,
            "exactly one route credential is required",
        );
    }
    strip_public_relay_headers(request.headers_mut(), route);
    if responses_websocket_probe(&request) {
        return StatusCode::UPGRADE_REQUIRED.into_response();
    }
    let websocket = crate::gateway::websocket::supported_path(request.uri().path())
        && crate::gateway::websocket::is_websocket(&request);
    if !websocket && !public_method_allowed(request.method(), request.uri().path()) {
        return crate::operational::unmatched_route(
            "daemon",
            request.method(),
            request.uri(),
            StatusCode::METHOD_NOT_ALLOWED,
        )
        .into_response();
    }
    let (target, access) = match credential {
        None => {
            log_anonymous_pass_through(route, AnonymousReason::MissingCredential);
            (ResolvedTarget::PassThrough, ProviderAccess::Anonymous)
        }
        Some(credential) => match state.registry.resolve_target(&credential) {
            Ok(target) => {
                if matches!(target, ResolvedTarget::PassThrough) {
                    let route_kind = match route {
                        PublicRoute::Hook(_) => "hook",
                        PublicRoute::Provider(provider) => provider.as_str(),
                    };
                    let reason = if state.pass_through {
                        "configured_pass_through"
                    } else {
                        "worker_unavailable"
                    };
                    log::info!(
                        target: "nemo_relay.daemon",
                        event = "public_request_pass_through",
                        route = route_kind,
                        route_mode = "pass_through",
                        reason = reason;
                        "Bound public request is bypassing worker processing"
                    );
                }
                (target, ProviderAccess::BoundRoute)
            }
            Err(ResolveError::UnknownToken) if !state.registry.requires_worker() => {
                log_anonymous_pass_through(route, AnonymousReason::UnboundCredential);
                (ResolvedTarget::PassThrough, ProviderAccess::Anonymous)
            }
            Err(ResolveError::UnknownToken) => {
                return control_message(StatusCode::UNAUTHORIZED, "invalid route credential");
            }
            // A bound token whose route has no live MCP session (for example, a harness whose MCP
            // exited during a daemon restart) passes through like an unbound token instead of
            // returning 503 that harnesses retry indefinitely. Strict mode keeps the 503.
            Err(ResolveError::Unavailable(_)) if !state.registry.requires_worker() => {
                log_anonymous_pass_through(route, AnonymousReason::NoLiveSession);
                (ResolvedTarget::PassThrough, ProviderAccess::Anonymous)
            }
            Err(ResolveError::Unavailable(_)) => return unavailable_response(),
        },
    };
    let mut response = match (target, route) {
        (ResolvedTarget::PassThrough, PublicRoute::Hook(hook)) => {
            let mut response = Response::new(Body::from(hook.pass_through_body()));
            response
                .headers_mut()
                .insert(CONTENT_TYPE, HeaderValue::from_static("application/json"));
            response
        }
        (ResolvedTarget::PassThrough, PublicRoute::Provider(provider)) => {
            // A client-named upstream is honored only for a bound route. Anonymous pass-through
            // would ignore it and send the caller's credential, meant for that upstream, to the
            // configured provider instead, so fail closed until the route is bound again.
            if access == ProviderAccess::Anonymous
                && request
                    .headers()
                    .contains_key(crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER)
            {
                log_named_upstream_without_route(provider);
                return unavailable_response();
            }
            forward_to_provider(&state, request, provider, access).await
        }
        (ResolvedTarget::Worker(worker), route) => {
            if !worker.target().control_available() {
                return unavailable_response();
            }
            forward_to_worker(Arc::clone(&state), request, worker, route).await
        }
    };
    if matches!(route, PublicRoute::Provider(_)) {
        crate::gateway::strip_redirect_location(&mut response);
    }
    response
}

fn responses_websocket_probe(request: &Request<Body>) -> bool {
    request.method() == http::Method::GET
        && matches!(
            request.uri().path(),
            "/responses" | "/v1/responses" | "/backend-api/codex/responses"
        )
        && request
            .headers()
            .get(axum::http::header::UPGRADE)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| value.eq_ignore_ascii_case("websocket"))
}

fn public_method_allowed(method: &Method, path: &str) -> bool {
    if crate::gateway::websocket::live_sideband_path(path) {
        return false; // Attach routes require a WebSocket upgrade, handled before this check.
    }
    if matches!(path, "/models" | "/v1/models") {
        method == Method::GET
    } else {
        method == Method::POST
    }
}

fn strip_public_relay_headers(headers: &mut HeaderMap, route: PublicRoute) {
    let keep_named_upstream = matches!(route, PublicRoute::Provider(_));
    // This runs after the public credential header was validated or found absent. Preserve a
    // valid forwarder-generated operation ID for hook requests so the worker shares that
    // boundary's record; anonymous hooks never reach a worker. Provider requests always drop it
    // before dispatch.
    let keep_hook_operation_id = matches!(route, PublicRoute::Hook(_))
        && headers
            .get(crate::operational::OPERATION_ID_HEADER)
            .and_then(|value| value.to_str().ok())
            .is_some_and(|value| uuid::Uuid::parse_str(value).is_ok());
    let private_names = headers
        .keys()
        .filter(|name| {
            name.as_str().starts_with("x-nemo-relay-")
                && name.as_str() != CLIENT_TOKEN_HEADER
                && !(keep_named_upstream
                    && name.as_str() == crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER)
                && !(keep_hook_operation_id
                    && name.as_str() == crate::operational::OPERATION_ID_HEADER)
        })
        .cloned()
        .collect::<Vec<_>>();
    for name in private_names {
        headers.remove(name);
    }
}

/// Whether a pass-through provider request was attributed to a bound route.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ProviderAccess {
    /// The request presented a credential bound to a registered route.
    BoundRoute,
    /// The request had no credential, or one no MCP session has bound.
    Anonymous,
}

#[derive(Clone, Copy, Debug)]
enum AnonymousReason {
    MissingCredential,
    UnboundCredential,
    NoLiveSession,
}

impl AnonymousReason {
    const fn as_str(self) -> &'static str {
        match self {
            Self::MissingCredential => "missing_credential",
            Self::UnboundCredential => "unbound_credential",
            Self::NoLiveSession => "no_live_session",
        }
    }
}

fn log_named_upstream_without_route(provider: ProviderRoute) {
    static LIMITER: OnceLock<LogRateLimiter> = OnceLock::new();
    let Some(suppressed_since_last_emit) = LIMITER
        .get_or_init(|| LogRateLimiter::new(UPSTREAM_FAILURE_LOG_INTERVAL))
        .record()
    else {
        return;
    };
    log::warn!(
        target: "nemo_relay.daemon",
        event = "public_request_named_upstream_rejected",
        route = provider.as_str(),
        reason = "no_bound_route",
        suppressed_since_last_emit = suppressed_since_last_emit;
        "Rejected a client-named upstream without a bound route credential"
    );
}

fn log_anonymous_pass_through(route: PublicRoute, reason: AnonymousReason) {
    static MISSING: OnceLock<LogRateLimiter> = OnceLock::new();
    static UNBOUND: OnceLock<LogRateLimiter> = OnceLock::new();
    static NO_LIVE_SESSION: OnceLock<LogRateLimiter> = OnceLock::new();
    let limiter = match reason {
        AnonymousReason::MissingCredential => &MISSING,
        AnonymousReason::UnboundCredential => &UNBOUND,
        AnonymousReason::NoLiveSession => &NO_LIVE_SESSION,
    }
    .get_or_init(|| LogRateLimiter::new(UPSTREAM_FAILURE_LOG_INTERVAL));
    let Some(suppressed_since_last_emit) = limiter.record() else {
        return;
    };
    let route_kind = match route {
        PublicRoute::Hook(_) => "hook",
        PublicRoute::Provider(provider) => provider.as_str(),
    };
    log::info!(
        target: "nemo_relay.daemon",
        event = "public_request_pass_through",
        route = route_kind,
        route_mode = "pass_through",
        reason = reason.as_str(),
        suppressed_since_last_emit = suppressed_since_last_emit;
        "Public request has no bound route credential; using pass-through"
    );
}

async fn forward_to_provider(
    state: &DaemonState,
    mut request: Request<Body>,
    route: ProviderRoute,
    access: ProviderAccess,
) -> Response<Body> {
    let invocation_authenticated = access == ProviderAccess::BoundRoute;
    // Daemon-held provider credentials (configured auth headers or the daemon's own API key
    // environment) are only lent to requests attributed to a bound route, or to requests on
    // a loopback listener when the operator explicitly deployed global pass-through mode.
    let allow_environment_provider_auth = (invocation_authenticated
        || (state.pass_through && state.loopback_listener))
        && crate::gateway::daemon_allows_provider_auth(
            request.headers(),
            request.uri().path(),
            &state.config,
        );
    let path_and_query = request
        .uri()
        .path_and_query()
        .map_or("/", |value| value.as_str());
    let client_named = crate::gateway::daemon_destination_is_client_named(
        request.headers(),
        invocation_authenticated,
    );
    let destination = match crate::gateway::daemon_provider_upstream_url_with_access(
        request.headers(),
        path_and_query,
        &state.config,
        invocation_authenticated,
        allow_environment_provider_auth,
    ) {
        Ok(Some(destination)) => destination,
        Ok(None) => route.upstream_url(&state.config, path_and_query),
        Err(error) => return error.into_response(),
    };
    if let Some(aligned) = crate::gateway::daemon_provider_forward_headers_with_access(
        request.headers(),
        request.uri().path(),
        &state.config,
        allow_environment_provider_auth,
    ) {
        *request.headers_mut() = aligned;
    }
    request
        .headers_mut()
        .remove(crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER);
    if let Err(error) = crate::upstream_auth::apply_for_destination(
        request.headers_mut(),
        &destination,
        matches!(route, ProviderRoute::Anthropic),
        allow_environment_provider_auth,
        &state.config,
    )
    .await
    {
        return error.into_response();
    }
    let helper_auth = allow_environment_provider_auth
        && crate::upstream_auth::mints_credential(
            &state.config,
            matches!(route, ProviderRoute::Anthropic),
        );
    if crate::gateway::websocket::is_websocket(&request) {
        return crate::gateway::websocket::forward_to_provider(
            client_named,
            helper_auth,
            request,
            &destination,
            (),
            &state.config,
            std::future::pending(),
        )
        .await
        .unwrap_or_else(|error| control_error(StatusCode::BAD_GATEWAY, error));
    }
    let upstream =
        match crate::daemon::common::transport::provider_client(&state.upstream, helper_auth) {
            Ok(client) => client,
            Err(error) => return CliError::Launch(error.to_string()).into_response(),
        };
    let outcome = if client_named {
        match crate::daemon::common::transport::named_upstream_client() {
            Ok(client) => {
                forward(
                    &client,
                    request,
                    &destination,
                    None,
                    None,
                    &state.config,
                    client_named,
                )
                .await
            }
            Err(error) => return control_error(StatusCode::BAD_GATEWAY, error),
        }
    } else {
        forward(
            &upstream,
            request,
            &destination,
            None,
            None,
            &state.config,
            client_named,
        )
        .await
    };
    if let Some(failure) = outcome.failure {
        log_upstream_request_failed(route, failure);
    }
    outcome.response
}

async fn forward_to_worker(
    state: Arc<DaemonState>,
    request: Request<Body>,
    worker: WorkerRequest,
    route: PublicRoute,
) -> Response<Body> {
    let fingerprint = worker.fingerprint();
    let worker_id = worker.target().shared_worker_id();
    let destination = match worker.target().request_uri(request.uri()) {
        Ok(destination) => destination,
        Err(error) => return control_error(StatusCode::BAD_GATEWAY, error),
    };
    if crate::gateway::websocket::is_websocket(&request) {
        let client = match worker.target().websocket_client() {
            Some(client) => client.clone(),
            None => match crate::daemon::common::transport::pooled_websocket_client() {
                Ok(client) => client,
                Err(error) => return control_error(StatusCode::BAD_GATEWAY, error),
            },
        };
        return crate::gateway::websocket::forward(
            &client,
            request,
            &destination.to_string(),
            Some((
                HeaderName::from_static(WORKER_TOKEN_HEADER),
                worker.session_token().to_owned(),
            )),
            worker,
            &state.config,
            std::future::pending(),
        )
        .await;
    }
    let client = match route {
        PublicRoute::Hook(_) => worker.target().hook_client(),
        PublicRoute::Provider(_) => worker.target().client(),
    }
    .clone();
    let authentication = worker.target().authentication();
    let mut outcome = forward_prepared(
        &client,
        request,
        destination,
        Some((HeaderName::from_static(WORKER_TOKEN_HEADER), authentication)),
        Some(worker),
        &state.config,
        false,
    )
    .await;
    let route_failure = take_worker_route_failure(&mut outcome.response);
    if let Some(failure) = outcome.failure {
        diag::record(
            DaemonFailureCode::Forward,
            failure.failure_class(),
            "Broker forwarding to worker failed",
        );
    }
    if matches!(outcome.failure, Some(ForwardFailure::ResponseHeadTimeout)) && !route_failure {
        // Middleware and provider work can delay headers while worker control stays healthy.
        // A request deadline alone does not establish loss of the assigned worker.
        let fingerprint = fingerprint.to_string();
        log::warn!(
            target: "nemo_relay.daemon",
            event = "worker_request_failed",
            fingerprint = fingerprint.as_str(),
            worker_id = worker_id.as_ref(),
            reason = "response_head_timeout",
            route_mode = "worker";
            "Worker request timed out waiting for response headers"
        );
        return outcome.response;
    }
    if outcome.failure.is_some() || route_failure {
        let reason = outcome
            .failure
            .map_or("worker_route_rejected", ForwardFailure::as_str);
        handle_worker_communication_failure(&state, fingerprint, &worker_id, reason, None);
        return outcome.response;
    }
    let (parts, body) = outcome.response.into_parts();
    let observed = ErrorObservedBody {
        body,
        on_error: Some(move |error: &axum::Error| {
            handle_worker_communication_failure(
                &state,
                fingerprint,
                &worker_id,
                "response_body_error",
                Some(error),
            );
        }),
    };
    Response::from_parts(parts, Body::new(observed))
}

fn take_worker_route_failure(response: &mut Response<Body>) -> bool {
    response
        .headers_mut()
        .remove(WORKER_ROUTE_FAILURE_HEADER)
        .is_some()
}

struct ErrorObservedBody<B, F> {
    body: B,
    on_error: Option<F>,
}

impl<B, F> HttpBody for ErrorObservedBody<B, F>
where
    B: HttpBody<Data = Bytes> + Unpin,
    F: FnOnce(&B::Error) + Unpin,
{
    type Data = Bytes;
    type Error = B::Error;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<Option<Result<hyper::body::Frame<Self::Data>, Self::Error>>> {
        let frame = Pin::new(&mut self.body).poll_frame(context);
        if let Poll::Ready(Some(Err(error))) = &frame
            && let Some(on_error) = self.on_error.take()
        {
            on_error(error);
        }
        frame
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> hyper::body::SizeHint {
        self.body.size_hint()
    }
}

struct ForwardOutcome {
    response: Response<Body>,
    failure: Option<ForwardFailure>,
}

#[derive(Clone, Copy)]
enum ForwardFailure {
    InvalidDestination,
    Transport,
    ResponseHeadTimeout,
    InvalidResponse,
}

impl ForwardFailure {
    const fn failure_class(self) -> FailureClass {
        match self {
            Self::ResponseHeadTimeout => FailureClass::Timeout,
            Self::InvalidDestination | Self::InvalidResponse => FailureClass::InvalidInput,
            Self::Transport => FailureClass::Unknown,
        }
    }

    const fn as_str(self) -> &'static str {
        match self {
            Self::InvalidDestination => "invalid_destination",
            Self::Transport => "transport_error",
            Self::ResponseHeadTimeout => "response_head_timeout",
            Self::InvalidResponse => "invalid_response",
        }
    }
}

impl ForwardOutcome {
    fn response(response: Response<Body>) -> Self {
        Self {
            response,
            failure: None,
        }
    }

    fn failure(response: Response<Body>, failure: ForwardFailure) -> Self {
        Self {
            response,
            failure: Some(failure),
        }
    }
}

fn log_upstream_request_failed(route: ProviderRoute, failure: ForwardFailure) {
    diag::record(
        DaemonFailureCode::Forward,
        failure.failure_class(),
        failure.as_str(),
    );
    static LIMITER: OnceLock<LogRateLimiter> = OnceLock::new();
    let limiter = LIMITER.get_or_init(|| LogRateLimiter::new(UPSTREAM_FAILURE_LOG_INTERVAL));
    let Some(suppressed_since_last_emit) = limiter.record() else {
        return;
    };
    log::warn!(
        target: "nemo_relay.daemon",
        event = "upstream_request_failed",
        provider = route.as_str(),
        reason = failure.as_str(),
        route_mode = "pass_through",
        suppressed_since_last_emit = suppressed_since_last_emit;
        "Pass-through provider request failed"
    );
}

async fn forward<C>(
    client: &Client<C, RelayBody>,
    request: Request<Body>,
    destination: &str,
    authentication: Option<(HeaderName, String)>,
    hold: Option<WorkerRequest>,
    config: &GatewayConfig,
    client_named: bool,
) -> ForwardOutcome
where
    C: Connect + Clone + Send + Sync + 'static,
{
    let destination = match destination.parse::<Uri>() {
        Ok(destination) => destination,
        Err(_) => {
            return ForwardOutcome::failure(
                control_message(StatusCode::BAD_GATEWAY, "invalid upstream destination"),
                ForwardFailure::InvalidDestination,
            );
        }
    };
    let authentication = match authentication {
        Some((name, value)) => match HeaderValue::from_str(&value) {
            Ok(value) => Some((name, value)),
            Err(_) => {
                return ForwardOutcome::response(control_message(
                    StatusCode::INTERNAL_SERVER_ERROR,
                    "invalid worker credential",
                ));
            }
        },
        None => None,
    };
    forward_prepared(
        client,
        request,
        destination,
        authentication,
        hold,
        config,
        client_named,
    )
    .await
}

async fn forward_prepared<C>(
    client: &Client<C, RelayBody>,
    request: Request<Body>,
    destination: Uri,
    authentication: Option<(HeaderName, HeaderValue)>,
    hold: Option<WorkerRequest>,
    config: &GatewayConfig,
    client_named: bool,
) -> ForwardOutcome
where
    C: Connect + Clone + Send + Sync + 'static,
{
    let strip = [
        HeaderName::from_static(CLIENT_TOKEN_HEADER),
        HeaderName::from_static(WORKER_TOKEN_HEADER),
    ];
    let provider_request = authentication.is_none();
    let prepared = if provider_request {
        prepare_provider_request(request, destination, &strip, config, client_named)
    } else {
        prepare_forward_request(request, destination, &strip)
            .map(|request| request.map(box_body))
            .map_err(CliError::UpstreamTransport)
    };
    let mut request = match prepared {
        Ok(request) => request,
        Err(error) => {
            return ForwardOutcome::response(control_error(StatusCode::BAD_REQUEST, error));
        }
    };
    if let Some((name, value)) = authentication {
        request.headers_mut().insert(name, value);
    }
    let response = if provider_request {
        match request_provider(client, client_named, request) {
            Ok(response) => response,
            Err(error) => {
                return ForwardOutcome::response(control_error(StatusCode::BAD_GATEWAY, error));
            }
        }
    } else {
        client.request(request)
    };
    let response = match config.wait_for_response(response).await {
        Ok(Ok(response)) => response,
        Ok(Err(error)) => {
            let response = control_error(StatusCode::BAD_GATEWAY, &error);
            return if is_request_body_failure(&error) {
                ForwardOutcome::response(response)
            } else {
                ForwardOutcome::failure(response, ForwardFailure::Transport)
            };
        }
        Err(_) => {
            return ForwardOutcome::failure(
                control_message(StatusCode::GATEWAY_TIMEOUT, "response-head timeout"),
                ForwardFailure::ResponseHeadTimeout,
            );
        }
    };
    let response = match prepare_forward_response(response, &strip) {
        Ok(response) => response,
        Err(error) => {
            return ForwardOutcome::failure(
                control_error(StatusCode::BAD_GATEWAY, error),
                ForwardFailure::InvalidResponse,
            );
        }
    };
    let (parts, body) = response.into_parts();
    let body: RelayBody = match hold {
        Some(hold) => hold_body(body, hold),
        None => box_body(body),
    };
    ForwardOutcome::response(Response::from_parts(parts, Body::new(body)))
}

fn is_request_body_failure(error: &(dyn StdError + 'static)) -> bool {
    let mut source = Some(error);
    while let Some(current) = source {
        if current
            .downcast_ref::<hyper::Error>()
            .is_some_and(|error| error.is_user() || error.is_body_write_aborted())
        {
            return true;
        }
        source = current.source();
    }
    false
}

fn handle_worker_communication_failure(
    state: &Arc<DaemonState>,
    fingerprint: Fingerprint,
    worker_id: &str,
    reason: &'static str,
    error: Option<&(dyn StdError + 'static)>,
) {
    if state
        .registry
        .mark_worker_communication_failed(fingerprint, worker_id)
        .is_err()
    {
        return;
    }
    // Force control reconnect, retaining the assigned generation during its 30-second grace.
    state
        .sockets
        .cancel_worker(worker_id, "worker_communication_failed");
    state.sockets.changed.notify_waiters();
    let fingerprint = fingerprint.to_string();
    if let Some(error) = error {
        let error_chain = worker_response_error_chain(error);
        log::error!(
            target: "nemo_relay.daemon",
            event = "worker_communication_failed",
            fingerprint = fingerprint.as_str(),
            worker_id = worker_id,
            reason = reason,
            error_chain = error_chain.as_str(),
            route_mode = "pass_through";
            "Worker communication failed; route changed to pass-through"
        );
    } else {
        log::error!(
            target: "nemo_relay.daemon",
            event = "worker_communication_failed",
            fingerprint = fingerprint.as_str(),
            worker_id = worker_id,
            reason = reason,
            route_mode = "pass_through";
            "Worker communication failed; route changed to pass-through"
        );
    }
}

/// Summarize transport causes without formatting arbitrary error text, URLs, or payloads.
/// Bound traversal so deep or cyclic source chains cannot grow the record indefinitely.
fn worker_response_error_chain(error: &(dyn StdError + 'static)) -> String {
    let mut source = Some(error);
    let mut causes = Vec::new();
    for _ in 0..MAX_ERROR_CHAIN_DEPTH {
        let Some(error) = source else { break };
        let cause = if let Some(error) = error.downcast_ref::<std::io::Error>() {
            let mut cause = format!("io:{:?}", error.kind());
            if let Some(code) = error.raw_os_error() {
                cause.push_str(&format!(":os_code={code}"));
            }
            cause
        } else if let Some(error) = error.downcast_ref::<h2::Error>() {
            let kind = if error.is_reset() {
                "reset"
            } else if error.is_go_away() {
                "go_away"
            } else if error.is_io() {
                "io"
            } else {
                "protocol"
            };
            let reason = error
                .reason()
                .map_or_else(|| "none".to_owned(), |reason| u32::from(reason).to_string());
            format!("h2:{kind}:reason={reason}:remote={}", error.is_remote())
        } else if let Some(error) = error.downcast_ref::<hyper::Error>() {
            let kind = if error.is_timeout() {
                "timeout"
            } else if error.is_canceled() {
                "canceled"
            } else if error.is_closed() {
                "closed"
            } else if error.is_incomplete_message() {
                "incomplete_message"
            } else if error.is_body_write_aborted() {
                "body_write_aborted"
            } else if error.is_user() {
                "user"
            } else if error.is_parse() {
                "parse"
            } else {
                "other"
            };
            format!("hyper:{kind}")
        } else if error.is::<axum::Error>() {
            "body".to_owned()
        } else {
            "other".to_owned()
        };
        causes.push(cause);
        // io::Error::source delegates to the wrapped error's source, omitting that
        // wrapped error itself. Retain it so an embedded HTTP/2 reason is not lost.
        // h2::Error likewise exposes its I/O cause only through get_io(), not source().
        source = error
            .downcast_ref::<std::io::Error>()
            .and_then(std::io::Error::get_ref)
            .map(|inner| inner as &(dyn StdError + 'static))
            .or_else(|| {
                error
                    .downcast_ref::<h2::Error>()
                    .and_then(h2::Error::get_io)
                    .map(|inner| inner as &(dyn StdError + 'static))
            })
            .or_else(|| error.source());
    }
    if source.is_some() {
        causes.push("truncated".to_owned());
    }
    causes.join(" -> ")
}

struct AuthenticatedMcp {
    fingerprint: Fingerprint,
    session_id: McpSessionId,
    duplicate: bool,
    released: bool,
}

#[allow(clippy::result_large_err)]
fn authenticate_mcp<T: Serialize>(
    state: &DaemonState,
    request: &SessionRequest<T>,
    renew_lease_expires_at_unix_ms: Option<u64>,
) -> Result<AuthenticatedMcp, Response<Body>> {
    let mut sessions = lock(&state.mcp_sessions);
    let Some(session) = sessions.get_mut(&request.session_id) else {
        return Err(control_message(
            StatusCode::UNAUTHORIZED,
            "unknown MCP session",
        ));
    };
    let duplicate = authenticate_sequence(
        session.secret_digest,
        &mut session.last_sequence,
        &mut session.last_request_id,
        request,
    )?;
    if !session.released
        && !duplicate
        && let Some(lease_expires_at_unix_ms) = renew_lease_expires_at_unix_ms
    {
        session.lease_expires_at_unix_ms = lease_expires_at_unix_ms;
    }
    let session_id = McpSessionId::new(request.session_id.clone())
        .map_err(|error| control_error(StatusCode::BAD_REQUEST, error))?;
    Ok(AuthenticatedMcp {
        fingerprint: session.fingerprint,
        session_id,
        duplicate,
        released: session.released,
    })
}

#[allow(clippy::result_large_err)]
fn authenticate_sequence<T: Serialize>(
    expected_secret: TokenDigest,
    last_sequence: &mut u64,
    last_request_id: &mut String,
    request: &SessionRequest<T>,
) -> Result<bool, Response<Body>> {
    if !expected_secret.matches(&TokenDigest::from_token(
        request.session_token.expose().as_bytes(),
    )) || !request.validate_payload_hash()
        || request.request_id.is_empty()
        || request.request_id.len() > 128
    {
        return Err(control_message(
            StatusCode::UNAUTHORIZED,
            "invalid control message authentication",
        ));
    }
    if request.sequence == *last_sequence && request.request_id == *last_request_id {
        return Ok(true);
    }
    if request.sequence != last_sequence.saturating_add(1) {
        return Err(control_message(
            StatusCode::CONFLICT,
            "control sequence is stale or out of order",
        ));
    }
    *last_sequence = request.sequence;
    *last_request_id = request.request_id.clone();
    Ok(false)
}

#[allow(clippy::result_large_err)]
fn validate_registration(
    state: &DaemonState,
    proof: &crate::daemon::common::control::RegistrationProof,
) -> Result<HandshakeProof, Response<Body>> {
    let transcript = &proof.transcript;
    if !has_required_transport_capabilities(&transcript.initiator) {
        return Err(control_message(
            StatusCode::UPGRADE_REQUIRED,
            "component lacks required lossless streaming and trailer capabilities",
        ));
    }
    let pending = lock(&state.challenges).remove(&transcript.challenge_id);
    let Some(mut pending) = pending else {
        return Err(control_message(
            StatusCode::UNAUTHORIZED,
            "unknown, expired, or replayed challenge",
        ));
    };
    if let Err(error) = pending
        .record
        .consume(&transcript.challenge_id, now_unix_ms())
    {
        return Err(control_error(StatusCode::UNAUTHORIZED, error));
    }
    let request = pending.request;
    let selected = request
        .initiator
        .protocol
        .negotiate(state.descriptor.protocol)
        .map_err(|error| control_error(StatusCode::UNAUTHORIZED, error))?;
    if transcript.daemon_target != state.public_origin
        || transcript.initiator != request.initiator
        || transcript.responder != state.descriptor
        || transcript.initiator_instance_id != request.initiator_instance_id
        || transcript.responder_instance_id != state.instance_id
        || transcript.selected_protocol != selected
        || transcript.initiator_public_identity != request.initiator_public_identity
        || transcript.responder_public_identity != state.identity.public_identity()
        || transcript.initiator_fingerprint != request.initiator_fingerprint
        || transcript.responder_fingerprint != state.identity.fingerprint()
        || transcript.initiator_nonce != request.initiator_nonce
        || transcript.responder_nonce != pending.record.challenge().nonce
        || proof.initiator_proof.signer != request.initiator.role
    {
        return Err(control_message(
            StatusCode::UNAUTHORIZED,
            "handshake transcript does not match the issued challenge",
        ));
    }
    transcript
        .verify(&proof.initiator_proof)
        .map_err(|error| control_error(StatusCode::UNAUTHORIZED, error))?;
    transcript
        .sign(ComponentRole::Daemon, &state.identity)
        .map_err(|error| control_error(StatusCode::INTERNAL_SERVER_ERROR, error))
}

fn has_required_transport_capabilities(
    descriptor: &crate::daemon::common::protocol::ComponentDescriptor,
) -> bool {
    descriptor
        .capabilities
        .includes(&Capabilities::streaming_transport())
}

fn fresh_launch(worker_network: WorkerNetworkHint) -> Result<WorkerLaunch, CliError> {
    let loopback = worker_network.is_loopback();
    Ok(WorkerLaunch {
        activation_id: random_secret(16)?,
        activation_token: SensitiveString::new(random_secret(32)?)
            .map_err(|error| CliError::Launch(error.to_string()))?,
        deadline_unix_ms: u64::MAX,
        bind_ip: if loopback {
            Ipv4Addr::LOCALHOST
        } else {
            Ipv4Addr::UNSPECIFIED
        },
        port: worker_network.port.unwrap_or(0),
        advertise_address: (!loopback).then_some(worker_network.advertised_host),
    })
}

fn remember_activation(state: &DaemonState, fingerprint: Fingerprint, directive: &BrokerDirective) {
    if let BrokerDirective::LaunchWorker {
        activation_id,
        activation_token,
        deadline_unix_ms,
        bind_ip,
        port,
        advertise_address,
        ..
    } = directive
    {
        lock(&state.activations)
            .entry(activation_id.clone())
            .or_insert_with(|| Activation {
                fingerprint,
                secret_digest: TokenDigest::from_token(activation_token.expose().as_bytes()),
                deadline_unix_ms: *deadline_unix_ms,
                consumed: false,
                bind_ip: *bind_ip,
                port: *port,
                advertise_address: advertise_address.clone(),
            });
    }
}

fn revoke_activation(state: &DaemonState, activation_id: &str) {
    lock(&state.activations).remove(activation_id);
    lock(&state.pending_directives).retain(|_, directive| {
        !matches!(
            directive,
            BrokerDirective::LaunchWorker {
                activation_id: pending,
                ..
            } if pending == activation_id
        )
    });
}

/// Release terminal activations immediately instead of retaining staged admission slots.
fn cancel_staged_activation(state: &Arc<DaemonState>, activation_id: &str, reason: &'static str) {
    let workers = {
        let mut sessions = lock(&state.worker_sessions);
        let ids: Vec<_> = sessions
            .iter()
            .filter(|(_, session)| {
                !session.published && matches!(&session.publication, WorkerPublication::Activation { activation_id: staged }
                    if staged == activation_id)
            })
            .map(|(id, _)| id.clone())
            .collect();
        ids.into_iter()
            .filter_map(|id| sessions.remove(&id).map(|session| (id, session)))
            .collect::<Vec<_>>()
    };
    for (id, session) in workers {
        state.sockets.cancel_worker(&id, reason);
        tokio::spawn(socket::cleanup_worker_session(
            Arc::clone(state),
            id,
            session,
        ));
    }
}

// Callers serialize this with publication and admission. Registry expiry fences the
// generation before cancellation or asynchronous draining can touch its processes.
fn expire_idle_routes_locked(state: &Arc<DaemonState>) {
    let actions = state.registry.expire_idle_workers(
        tokio::time::Instant::now(),
        now_unix_ms().saturating_add(DRAIN_LIFETIME_MS),
    );
    for (fingerprint, action) in actions {
        handle_release_action(Arc::clone(state), fingerprint, action);
    }
}

fn expire_activation_routes(state: &Arc<DaemonState>, now_unix_ms: u64) {
    let _publication = lock(&state.worker_generation_publication);
    expire_idle_routes_locked(state);
    for ExpiredActivation {
        fingerprint,
        activation_id,
    } in state.registry.expire_activations(now_unix_ms)
    {
        revoke_activation(state, &activation_id);
        cancel_staged_activation(state, &activation_id, "activation_expired");
        diag::record(
            DaemonFailureCode::ActivationDeadline,
            FailureClass::Timeout,
            "Broker activation deadline elapsed",
        );
        state.sockets.changed.notify_waiters();
        let fingerprint = fingerprint.to_string();
        log::error!(
            target: "nemo_relay.daemon",
            event = "worker_activation_expired",
            fingerprint = fingerprint.as_str(),
            route_mode = "pass_through";
            "Worker activation expired; route changed to pass-through"
        );
    }
}

fn handle_release_action(state: Arc<DaemonState>, fingerprint: Fingerprint, action: ReleaseAction) {
    match action {
        ReleaseAction::NoChange => {}
        ReleaseAction::CancelActivation { activation_id } => {
            revoke_activation(&state, &activation_id);
            cancel_staged_activation(&state, &activation_id, "activation_cancelled");
            let fingerprint = fingerprint.to_string();
            log::info!(
                target: "nemo_relay.daemon",
                event = "worker_activation_cancelled",
                fingerprint = fingerprint.as_str();
                "Worker activation cancelled"
            );
        }
        ReleaseAction::BeginDrain {
            target,
            deadline_unix_ms,
        } => {
            let fingerprint_text = fingerprint.to_string();
            log::info!(
                target: "nemo_relay.daemon",
                event = "worker_drain_started",
                fingerprint = fingerprint_text.as_str(),
                worker_id = target.worker_id(),
                in_flight = target.in_flight(),
                deadline_unix_ms = deadline_unix_ms;
                "Worker drain started after its last MCP session left"
            );
            tokio::spawn(async move {
                let revoke_state = Arc::clone(&state);
                let worker_id = target.worker_id().to_owned();
                if let Err(error) = tokio::task::spawn_blocking(move || {
                    revoke_worker_generation(&revoke_state, &worker_id);
                })
                .await
                {
                    log::error!(
                        target: "nemo_relay.daemon",
                        event = "worker_generation_revocation_join_failed",
                        error_kind = if error.is_panic() { "panic" } else { "cancelled" };
                        "Worker generation revocation task failed during drain; continuing cleanup"
                    );
                }
                request_worker_drain(&state, &target, deadline_unix_ms).await;
                loop {
                    let now = now_unix_ms();
                    if target.in_flight() == 0 || now >= deadline_unix_ms {
                        let forced = target.in_flight() != 0;
                        match state.registry.finish_draining_worker(
                            fingerprint,
                            target.worker_id(),
                            now,
                        ) {
                            Ok(
                                super::registry::DrainCompletion::AlreadyRemoved
                                | super::registry::DrainCompletion::Superseded,
                            ) => {}
                            Ok(_) => {
                                let fingerprint = fingerprint.to_string();
                                log::info!(
                                    target: "nemo_relay.daemon",
                                    event = "worker_removed",
                                    fingerprint = fingerprint.as_str(),
                                    worker_id = target.worker_id(),
                                    reason = if forced { "drain_deadline_reached" } else { "drained" };
                                    "Worker removed from daemon route"
                                );
                            }
                            Err(error) => log::error!(
                                target: "nemo_relay.daemon",
                                event = "worker_drain_completion_failed",
                                worker_id = target.worker_id();
                                "Failed to complete worker drain: {error}"
                            ),
                        }
                        state.sockets.changed.notify_waiters();
                        break;
                    }
                    tokio::time::sleep(Duration::from_millis(50)).await;
                }
            });
        }
    }
}

fn revoke_worker_generation(state: &DaemonState, worker_id: &str) {
    let generation = worker_generation(state, worker_id);
    if let Some((fingerprint, generation_id)) = generation {
        revoke_active_worker_generation(state, fingerprint, &generation_id);
    }
}

fn worker_generation(state: &DaemonState, worker_id: &str) -> Option<(Fingerprint, String)> {
    // End the session-lock scope before callers acquire the publication lock.
    lock(&state.worker_sessions).get(worker_id).map(|session| {
        (
            session.fingerprint,
            session.generation_grant.generation_id.clone(),
        )
    })
}

fn revoke_active_worker_generation(
    state: &DaemonState,
    fingerprint: Fingerprint,
    generation_id: &str,
) -> bool {
    let _generation_publication = lock(&state.worker_generation_publication);
    let revoked = match state
        .active_worker_generations
        .revoke_if_matches(fingerprint, generation_id)
    {
        Ok(revoked) => revoked,
        Err(error) => {
            let fingerprint = fingerprint.to_string();
            log::error!(
                target: "nemo_relay.daemon",
                event = "worker_generation_revocation_failed",
                fingerprint = fingerprint.as_str(),
                error_kind = error.log_kind();
                "Failed to durably revoke worker generation"
            );
            true
        }
    };
    if revoked {
        let worker_ids = {
            let mut sessions = lock(&state.worker_sessions);
            sessions
                .values_mut()
                .filter(|s| {
                    s.fingerprint == fingerprint
                        && s.generation_grant.generation_id == generation_id
                })
                .map(|session| {
                    let supports_diagnostic_revocation =
                        session.diagnostic_offer.is_some() || session.diagnostic_grant.is_some();
                    session.diagnostic_grant = None;
                    session.diagnostic_connected = false;
                    session.diagnostic_revoked = true;
                    (session.worker_id.clone(), supports_diagnostic_revocation)
                })
                .collect::<Vec<_>>()
        };
        for (worker_id, supports_diagnostic_revocation) in worker_ids {
            state
                .sockets
                .revoke_diagnostics(&worker_id, supports_diagnostic_revocation);
        }
    }
    revoked
}

fn nominate_relaunch(state: &Arc<DaemonState>, fingerprint: Fingerprint, session_id: McpSessionId) {
    let gate = state.sockets.route_gate(fingerprint);
    let _route = lock(&gate);
    if !state.sockets.mcp_connected(session_id.as_str()) {
        return;
    }
    let fingerprint_text = fingerprint.to_string();
    let worker_network = lock(&state.mcp_sessions)
        .get(session_id.as_str())
        .filter(|session| !session.released)
        .map(|session| session.worker_network.clone());
    let Some(worker_network) = worker_network else {
        log::error!(
            target: "nemo_relay.daemon",
            event = "worker_relaunch_failed",
            fingerprint = fingerprint_text.as_str(),
            mcp_session_id = session_id.as_str(),
            reason = "mcp_session_unavailable";
            "Worker relaunch could not be assigned to the nominated MCP session"
        );
        return;
    };
    let launch = match fresh_launch(worker_network) {
        Ok(launch) => launch,
        Err(error) => {
            log::error!(
                target: "nemo_relay.daemon",
                event = "worker_relaunch_failed",
                fingerprint = fingerprint_text.as_str(),
                mcp_session_id = session_id.as_str(),
                reason = "launch_preparation_failed",
                error_kind = error.log_kind();
                "Worker relaunch preparation failed: {error}"
            );
            return;
        }
    };
    let directive = match state
        .registry
        .begin_relaunch(fingerprint, &session_id, launch)
    {
        Ok(directive) => directive,
        Err(error) => {
            log::error!(
                target: "nemo_relay.daemon",
                event = "worker_relaunch_failed",
                fingerprint = fingerprint_text.as_str(),
                mcp_session_id = session_id.as_str(),
                reason = "registry_rejected";
                "Worker relaunch was rejected by the route registry: {error}"
            );
            return;
        }
    };
    remember_activation(state, fingerprint, &directive);
    lock(&state.pending_directives).insert(session_id.as_str().to_owned(), directive);
    state.sockets.changed.notify_waiters();
    log::info!(
        target: "nemo_relay.daemon",
        event = "worker_relaunch_requested",
        attempt = state.registry.activation_retry(fingerprint).0,
        fingerprint = fingerprint_text.as_str(),
        mcp_session_id = session_id.as_str();
        "A live MCP session was asked to relaunch the worker"
    );
}

fn directive_name(directive: &BrokerDirective) -> &'static str {
    match directive {
        BrokerDirective::ReuseWorker { .. } => "reuse_worker",
        BrokerDirective::WaitForWorker { .. } => "wait_for_worker",
        BrokerDirective::LaunchWorker { .. } => "launch_worker",
        BrokerDirective::UsePassThrough => "use_pass_through",
    }
}

fn publication_name(publication: &WorkerPublication) -> &'static str {
    match publication {
        WorkerPublication::Activation { .. } => "activation",
        WorkerPublication::Recovery { .. } => "recovery",
    }
}

fn release_action_name(action: &ReleaseAction) -> &'static str {
    match action {
        ReleaseAction::NoChange => "route_retained",
        ReleaseAction::CancelActivation { .. } => "cancel_activation",
        ReleaseAction::BeginDrain { .. } => "begin_worker_drain",
    }
}

fn log_mcp_removed(
    fingerprint: Fingerprint,
    session_id: &McpSessionId,
    reason: &'static str,
    action: &ReleaseAction,
) {
    let fingerprint = fingerprint.to_string();
    log::info!(
        target: "nemo_relay.daemon",
        event = "mcp_removed",
        fingerprint = fingerprint.as_str(),
        mcp_session_id = session_id.as_str(),
        reason = reason,
        route_action = release_action_name(action);
        "MCP session removed from daemon route"
    );
}

async fn request_worker_drain(
    state: &DaemonState,
    target: &Arc<WorkerTarget>,
    deadline_unix_ms: u64,
) {
    state.sockets.drain(WorkerDrainRequest {
        worker_id: target.worker_id().to_owned(),
        deadline_unix_ms,
        timeout_ms: Some(
            deadline_unix_ms
                .saturating_sub(now_unix_ms())
                .min(DRAIN_LIFETIME_MS),
        ),
    });
}

fn spawn_maintenance(state: Arc<DaemonState>) {
    tokio::spawn(async move {
        let mut interval = tokio::time::interval(MAINTENANCE_INTERVAL);
        interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
        loop {
            interval.tick().await;
            let work = Arc::clone(&state);
            if let Err(error) = tokio::task::spawn_blocking(move || {
                let now = now_unix_ms();
                expire_activation_routes(&work, now);
                for (fingerprint, elapsed_ms) in work
                    .registry
                    .activation_progress(tokio::time::Instant::now())
                {
                    let fingerprint = fingerprint.to_string();
                    log::info!(target: "nemo_relay.daemon", event = "worker_startup_pending",
                    fingerprint = fingerprint.as_str(), elapsed_ms = elapsed_ms;
                    "Worker startup is still in progress");
                }
                for (fingerprint, session_id) in work.registry.activation_candidates(now) {
                    nominate_relaunch(&work, fingerprint, session_id);
                }
                lock(&work.activations).retain(|_, activation| activation.deadline_unix_ms > now);
            })
            .await
            {
                log::error!(target: "nemo_relay.daemon", event = "worker_maintenance_failed";
                    "Worker maintenance task failed: {error}");
            }
        }
    });
}

#[cfg(test)]
fn prune_expired_mcp_control_state(
    sessions: &mut HashMap<String, McpControlSession>,
    pending_directives: &mut HashMap<String, BrokerDirective>,
    now_unix_ms: u64,
) {
    let expired = sessions
        .iter()
        .filter(|(_, session)| session.lease_expires_at_unix_ms <= now_unix_ms)
        .map(|(session_id, _)| session_id.clone())
        .collect::<Vec<_>>();
    for session_id in expired {
        sessions.remove(&session_id);
        pending_directives.remove(&session_id);
    }
}

/// Returns the single public route credential, `None` when the header is absent, or a 401 for a
/// malformed or repeated header.
#[allow(clippy::result_large_err)]
fn public_credential(headers: &HeaderMap) -> Result<Option<TokenDigest>, Response<Body>> {
    let values = headers.get_all(CLIENT_TOKEN_HEADER);
    match values.iter().count() {
        0 => return Ok(None),
        1 => {}
        _ => {
            return Err(control_message(
                StatusCode::UNAUTHORIZED,
                "exactly one route credential is required",
            ));
        }
    }
    let value = values
        .iter()
        .next()
        .and_then(|value| value.to_str().ok())
        .ok_or_else(|| control_message(StatusCode::UNAUTHORIZED, "invalid route credential"))?;
    RouteCredential::digest_from_str(value)
        .map(Some)
        .map_err(|_| control_message(StatusCode::UNAUTHORIZED, "invalid route credential"))
}

fn validate_worker_endpoint(
    endpoint: &str,
    tls_root_certificate: Option<&str>,
) -> Result<(), CliError> {
    let explicit_port = endpoint
        .parse::<Uri>()
        .ok()
        .and_then(|uri| uri.authority().and_then(http::uri::Authority::port_u16));
    let url = reqwest::Url::parse(endpoint)
        .map_err(|error| CliError::Config(format!("invalid worker endpoint: {error}")))?;
    if !matches!(url.scheme(), "http" | "https")
        || explicit_port.is_none()
        || !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
        || !matches!(url.path(), "" | "/")
        || url.host_str() == Some("0.0.0.0")
    {
        return Err(CliError::Config("invalid worker endpoint origin".into()));
    }
    let host_is_loopback = url.host_str().is_some_and(|host| {
        host.eq_ignore_ascii_case("localhost")
            || host
                .parse::<IpAddr>()
                .is_ok_and(|address| address.is_loopback())
    });
    match (url.scheme(), host_is_loopback, tls_root_certificate) {
        ("http", true, None) | ("https", _, Some(_)) => Ok(()),
        ("http", false, _) => Err(CliError::Config(
            "non-loopback worker endpoints must use pinned TLS".into(),
        )),
        ("http", true, Some(_)) | ("https", _, None) => Err(CliError::Config(
            "worker endpoint scheme and TLS trust anchor do not match".into(),
        )),
        _ => Err(CliError::Config("invalid worker endpoint origin".into())),
    }
}

fn activation_endpoint_matches(endpoint: &str, activation: &Activation) -> bool {
    // URL normalization erases explicit default ports. Read the original authority instead.
    let Ok(uri) = endpoint.parse::<Uri>() else {
        return false;
    };
    let Ok(url) = reqwest::Url::parse(endpoint) else {
        return false;
    };
    let (Some(host), Some(port)) = (url.host_str(), uri.port_u16()) else {
        return false;
    };
    let expected_host = activation
        .advertise_address
        .as_deref()
        .unwrap_or("127.0.0.1");
    let expected_scheme = if activation.bind_ip.is_unspecified() {
        "https"
    } else {
        "http"
    };
    url.scheme() == expected_scheme
        && host == expected_host
        && port != 0
        && (activation.port == 0 || activation.port == port)
}

fn daemon_origin(options: &ServerOptions, local: SocketAddr) -> Result<String, CliError> {
    if let Some(advertised) = options.advertise_address.as_deref() {
        let url = daemon_url(advertised)?;
        let host_is_loopback = url.host_str().is_some_and(|host| {
            let host = host.trim_matches(['[', ']']);
            host.eq_ignore_ascii_case("localhost")
                || host
                    .parse::<IpAddr>()
                    .is_ok_and(|address| address.is_loopback())
        });
        if options.bind == Ipv4Addr::UNSPECIFIED && host_is_loopback {
            return Err(CliError::Config(
                "a daemon bound to 0.0.0.0 must advertise a concrete reachable host".into(),
            ));
        }
        if options.tls_cert.is_some() && url.scheme() != "https" {
            return Err(CliError::Config(
                "the advertised daemon URL must use https when native TLS is configured".into(),
            ));
        }
        return Ok(url.as_str().trim_end_matches('/').to_owned());
    }
    if options.bind == Ipv4Addr::UNSPECIFIED {
        return Err(CliError::Config(
            "--advertise-address is required when the daemon binds to 0.0.0.0".into(),
        ));
    }
    let origin = format!(
        "{}://{local}",
        if options.tls_cert.is_some() {
            "https"
        } else {
            "http"
        }
    );
    // Signed transcript origins use URL canonicalization, unlike process argv which retains
    // explicit ports. Match the client even when the listener uses HTTP :80 or HTTPS :443.
    Ok(daemon_url(&origin)?
        .as_str()
        .trim_end_matches('/')
        .to_owned())
}

fn load_tls_config(
    certificate_path: &Path,
    key_path: &Path,
) -> Result<Arc<rustls::ServerConfig>, CliError> {
    let certificate_pem = crate::filesystem::bounded::read_bounded_regular_file(
        certificate_path,
        "daemon TLS certificate",
    )
    .map_err(CliError::Config)?;
    let key_pem =
        crate::filesystem::bounded::read_bounded_regular_file(key_path, "daemon TLS private key")
            .map_err(CliError::Config)?;
    let certificates = decode_pem_blocks(&certificate_pem, "CERTIFICATE")?
        .into_iter()
        .map(CertificateDer::from)
        .collect::<Vec<_>>();
    if certificates.is_empty() {
        return Err(CliError::Config(format!(
            "daemon TLS certificate {} contains no CERTIFICATE blocks",
            certificate_path.display()
        )));
    }
    let mut keys = decode_pem_blocks(&key_pem, "PRIVATE KEY")?;
    if keys.len() != 1 {
        return Err(CliError::Config(format!(
            "daemon TLS key {} must contain exactly one unencrypted PKCS#8 PRIVATE KEY block",
            key_path.display()
        )));
    }
    let key = PrivateKeyDer::Pkcs8(PrivatePkcs8KeyDer::from(keys.remove(0)));
    let _ = rustls::crypto::ring::default_provider().install_default();
    let mut config = rustls::ServerConfig::builder()
        .with_no_client_auth()
        .with_single_cert(certificates, key)
        .map_err(|error| CliError::Config(format!("invalid daemon TLS identity: {error}")))?;
    config.alpn_protocols = vec![b"h2".to_vec(), b"http/1.1".to_vec()];
    Ok(Arc::new(config))
}

fn decode_pem_blocks(bytes: &[u8], label: &str) -> Result<Vec<Vec<u8>>, CliError> {
    crate::gateway::tls::decode_pem_blocks(bytes, label).map_err(CliError::Config)
}

async fn serve_plain(
    listener: TcpListener,
    app: Router,
    shutdown: impl std::future::Future<Output = ()>,
    drain_limit: Duration,
) -> Result<(), CliError> {
    let (shutdown_sender, shutdown_receiver) = tokio::sync::watch::channel(());
    let mut connections = tokio::task::JoinSet::new();
    tokio::pin!(shutdown);
    loop {
        tokio::select! {
            biased;
            _ = &mut shutdown => break,
            _ = connections.join_next(), if !connections.is_empty() => {}
            accepted = listener.accept() => {
                let (stream, peer) = match accepted {
                    Ok(accepted) => accepted,
                    Err(error) => {
                        log::warn!(
                            target: "nemo_relay.daemon", event = "listener_accept_failed";
                            "Daemon listener accept failed: {error}"
                        );
                        tokio::time::sleep(Duration::from_millis(100)).await;
                        continue;
                    }
                };
                let _ = stream.set_nodelay(true);
                let local = stream.local_addr()?;
                let service = app.clone()
                    .layer(axum::Extension(ConnectInfo(peer)))
                    .layer(axum::Extension(socket::LocalAddress(local)));
                let shutdown = shutdown_sender.clone();
                connections.spawn(async move {
                    let mut builder = crate::daemon::common::transport::data_plane_connection_builder();
                    builder.http2().enable_connect_protocol();
                    // Match axum::serve: convert Incoming before entering the router.
                    let service = hyper::service::service_fn(move |request: Request<hyper::body::Incoming>| {
                        let mut service = service.clone();
                        tower_service::Service::call(&mut service, request.map(Body::new))
                    });
                    let connection = builder.serve_connection_with_upgrades(
                        TokioIo::new(stream), service,
                    );
                    tokio::pin!(connection);
                    tokio::select! {
                        _ = &mut connection => {}
                        _ = shutdown.closed() => {
                            connection.as_mut().graceful_shutdown();
                            let _ = connection.await;
                        }
                    }
                });
            }
        }
    }
    // Close the socket before draining: an open listener keeps completing TCP handshakes
    // that nobody accepts, so new clients hang instead of failing fast.
    drop(listener);
    drop(shutdown_receiver);
    // Admitted responses get until the drain limit to finish, like the TLS listener.
    let drain = async { while connections.join_next().await.is_some() {} };
    let _ = tokio::time::timeout(drain_limit, drain).await;
    Ok(())
}

async fn serve_tls(
    listener: TcpListener,
    app: Router,
    config: Arc<rustls::ServerConfig>,
) -> Result<(), CliError> {
    let acceptor = tokio_rustls::TlsAcceptor::from(config);
    let handshake_permits = Arc::new(Semaphore::new(MAX_CONCURRENT_TLS_HANDSHAKES));
    let (shutdown_tx, shutdown_rx) = tokio::sync::watch::channel(false);
    let mut connections = tokio::task::JoinSet::new();
    let mut shutdown = Box::pin(shutdown_signal());
    loop {
        tokio::select! {
            biased;
            _ = &mut shutdown => break,
            _ = connections.join_next(), if !connections.is_empty() => {}
            accepted = listener.accept() => {
                let (stream, peer) = match accepted {
                    Ok(accepted) => accepted,
                    Err(error) => {
                        log::warn!(
                            target: "nemo_relay.daemon",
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
                let local = stream.local_addr()?;
                let service = app.clone().layer(axum::Extension(ConnectInfo(peer))).layer(axum::Extension(socket::LocalAddress(local)));
                let mut shutdown_rx = shutdown_rx.clone();
                connections.spawn(async move {
                    let Ok(Ok(stream)) = tokio::time::timeout(
                        TLS_HANDSHAKE_TIMEOUT,
                        acceptor.accept(stream),
                    ).await else {
                        return;
                    };
                    drop(handshake_permit);
                    let builder = crate::daemon::common::transport::data_plane_connection_builder();
                    let connection = builder.serve_connection_with_upgrades(
                        TokioIo::new(stream),
                        TowerToHyperService::new(service),
                    );
                    tokio::pin!(connection);
                    tokio::select! {
                        _ = &mut connection => {}
                        changed = shutdown_rx.changed() => {
                            if changed.is_ok() {
                                connection.as_mut().graceful_shutdown();
                                let _ = connection.await;
                            }
                        }
                    }
                });
            }
        }
    }
    drop(listener);
    let _ = shutdown_tx.send(true);
    let drain = async { while connections.join_next().await.is_some() {} };
    let _ = tokio::time::timeout(Duration::from_millis(DRAIN_LIFETIME_MS), drain).await;
    Ok(())
}

fn unavailable_response() -> Response<Body> {
    let mut response = control_message(StatusCode::SERVICE_UNAVAILABLE, "route is not ready");
    response
        .headers_mut()
        .insert(RETRY_AFTER, HeaderValue::from_static("1"));
    response
}

fn registry_error(error: RegistryError) -> Response<Body> {
    let status = match error {
        RegistryError::TokenAlreadyBound | RegistryError::RouteTokenLimitReached => {
            // A definitive rejection: the client must serve without a route rather than retry.
            // The token limit reuses this code so every client version treats it as final.
            return (
                StatusCode::UNAUTHORIZED,
                Json(json!({ "error": {
                    "message": error.to_string(),
                    "code": ROUTE_CREDENTIAL_REJECTED_CODE,
                } })),
            )
                .into_response();
        }
        RegistryError::UnknownRoute | RegistryError::UnknownMcpSession => StatusCode::NOT_FOUND,
        RegistryError::RouteCapacityReached | RegistryError::McpReferenceCapacityReached => {
            StatusCode::TOO_MANY_REQUESTS
        }
        RegistryError::ActivationMismatch
        | RegistryError::WorkerMismatch
        | RegistryError::NoLiveMcpReferences
        | RegistryError::NotLaunchOwner
        | RegistryError::RecoveryNotAuthorized
        | RegistryError::RecoveryGenerationChanged
        | RegistryError::InvalidState { .. }
        | RegistryError::DrainInProgress => StatusCode::CONFLICT,
        #[cfg(test)]
        RegistryError::RecoveryInProgress => StatusCode::CONFLICT,
    };
    control_error(status, error)
}

fn control_error(status: StatusCode, error: impl std::fmt::Display) -> Response<Body> {
    control_message(status, &error.to_string())
}

fn control_message(status: StatusCode, message: &str) -> Response<Body> {
    (status, Json(json!({ "error": { "message": message } }))).into_response()
}

fn lock<T>(mutex: &Mutex<T>) -> MutexGuard<'_, T> {
    mutex.lock().unwrap_or_else(|error| error.into_inner())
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
    let _ = tokio::signal::ctrl_c().await;
}

#[cfg(test)]
#[path = "../../../tests/coverage/daemon/server_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../../../tests/coverage/daemon/daemon_worker_e2e_tests.rs"]
mod daemon_worker_e2e_tests;
