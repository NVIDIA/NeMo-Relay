// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod types;

pub(crate) use types::GatewayOverrides;

use crate::runtime_diagnostics::{self as diag, Operation};
use nemo_relay_diagnostics::{CliFailureCode, FailureClass, SuccessCode};

use std::future::Future;
use std::net::SocketAddr;
use std::path::Path;
use std::pin::Pin;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::rejection::JsonRejection;
use axum::extract::{DefaultBodyLimit, State};
use axum::http::{HeaderMap, HeaderValue, Request, StatusCode, header};
use axum::middleware::{self, Next};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
#[cfg(test)]
use nemo_relay_plugin_host::PluginComponentSpec;
use nemo_relay_plugin_host::PluginConfig;
use reqwest::Client;
use serde_json::Value;
use subtle::ConstantTimeEq;
use tokio::net::TcpListener;
use tokio::sync::{Semaphore, oneshot};
use {
    nemo_relay_plugin_host::dynamic::VerifiedDynamicPluginSpec,
    nemo_relay_plugin_host::dynamic::{
        DynamicPluginStartupClass, PluginHostActivation, RequiredWorkerHealth,
    },
};

use crate::agents::shared::adapters::{claude_code, codex, pi};
use crate::bootstrap::startup_failure;
use crate::configuration::{
    BOOTSTRAP_CLIENT_TOKEN_HEADER, BootstrapChallengeKey, GatewayConfig, HOOK_CLIENT_TOKEN_HEADER,
    ManagedBootstrapIdentity, PROVIDER_CAPABILITY_PATH_SEGMENT,
};
use crate::error::CliError;
use crate::gateway;
use crate::operational::{self, OperationalContext};
use crate::plugins::lifecycle::{ActiveDynamicPluginComponent, DynamicPluginActivationSnapshot};
use crate::sessions::SessionManager;

pub(crate) const MAX_CONCURRENT_TLS_HANDSHAKES: usize = 256;
const TLS_HANDSHAKE_TIMEOUT: Duration = Duration::from_secs(10);

const HTTP_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

#[derive(Clone)]
pub(crate) struct AppState {
    pub(crate) worker_health: RequiredWorkerHealth,
    pub(crate) diagnostics_http: Option<crate::diagnostics_http::DiagnosticsHttp>,
    pub(crate) config: GatewayConfig,
    #[allow(dead_code)]
    pub(crate) bootstrap_fingerprint: Option<String>,
    pub(crate) bootstrap_challenge_key: Option<BootstrapChallengeKey>,
    pub(crate) require_provider_client_token: bool,
    pub(crate) transparent_proxy_credential:
        Option<crate::provider_auth::TransparentProxyCredential>,
    pub(crate) http: Client,
    /// Configured helper requests cannot reuse credentials through redirects or transport retries.
    pub(crate) http_helper: Client,
    /// Credential-free HTTP must not inherit proxy credentials from the environment.
    pub(crate) http_plaintext: Client,
    /// Client for caller-named destinations; does not follow redirects. See `upstream_client`.
    pub(crate) http_no_redirect: Client,
    pub(crate) sessions: SessionManager,
    pub(crate) last_activity: Arc<Mutex<Instant>>,
    pub(crate) active_websockets: Arc<AtomicUsize>,
    pub(crate) bootstrap_shutdown: Option<BootstrapShutdown>,
    pub(crate) instance_id: String,
    pub(crate) bootstrap_tls: Option<Arc<rustls::ServerConfig>>,
    pub(crate) bootstrap_handshake_permits: Arc<Semaphore>,
    pub(crate) local_address: Option<SocketAddr>,
}

/// Keeps an unmanaged tunnel active without creating an LLM session or event.
pub(crate) struct WebSocketActivity(AppState);

impl Drop for WebSocketActivity {
    fn drop(&mut self) {
        self.0.touch();
        self.0.active_websockets.fetch_sub(1, Ordering::AcqRel);
    }
}

#[derive(Clone)]
pub(crate) struct BootstrapShutdown {
    token: String,
    sender: Arc<Mutex<Option<oneshot::Sender<()>>>>,
}

#[derive(Default)]
struct BootstrapServeOptions<'a> {
    fingerprint: Option<String>,
    identity: Option<ManagedBootstrapIdentity>,
    ready_file: Option<&'a Path>,
    shutdown_token: Option<String>,
    transparent_proxy_credential: Option<crate::provider_auth::TransparentProxyCredential>,
}

pub(crate) fn automatic_gateway_binds() -> Result<[SocketAddr; 2], CliError> {
    let default = GatewayConfig::default().bind;
    #[cfg(feature = "__test-cli-port-override")]
    let default = crate::mcp::test_bind_override("NEMO_RELAY_TEST_GATEWAY_STOP_DEFAULT_BIND")?
        .unwrap_or(default);
    Ok([default, crate::mcp::persistent_gateway_bind()?])
}

/// Binds the configured address and activates enabled dynamic plugins before serving.
pub(crate) async fn serve_with_dynamic(
    config: GatewayConfig,
    dynamic_plugins: Vec<ActiveDynamicPluginComponent>,
    managed_bootstrap: Option<ManagedBootstrapIdentity>,
    ready_file: Option<&Path>,
    bootstrap_shutdown_token: Option<String>,
) -> Result<(), CliError> {
    if !config.bind.ip().is_loopback() {
        return Err(CliError::Config(format!(
            "explicit Relay gateways require a loopback bind address, got {}",
            config.bind
        )));
    }
    let bind = config.bind.to_string();
    log::info!(
        target: "nemo_relay.server",
        event = "server_starting",
        bind = bind.as_str();
        "Gateway server is starting"
    );
    let listener = if automatic_gateway_binds()?.contains(&config.bind) {
        let _lifecycle =
            tokio::task::spawn_blocking(crate::bootstrap::state::lock_gateway_lifecycle)
                .await
                .map_err(|error| CliError::Launch(error.to_string()))?
                .map_err(CliError::Launch)?;
        bind_listener(config.bind).await?
    } else {
        bind_listener(config.bind).await?
    };
    print_startup_status(listener.local_addr()?, &config);
    let bootstrap_fingerprint = managed_bootstrap
        .as_ref()
        .map(|identity| identity.fingerprint().to_owned());
    serve_listener_with_dynamic_inner(
        listener,
        config,
        dynamic_plugins,
        Some(ShutdownMode::ProcessSignal),
        BootstrapServeOptions {
            fingerprint: bootstrap_fingerprint,
            identity: managed_bootstrap,
            ready_file,
            shutdown_token: bootstrap_shutdown_token,
            ..BootstrapServeOptions::default()
        },
    )
    .await
}

/// Binds a gateway listener and translates address conflicts into actionable diagnostics.
pub(crate) async fn bind_listener(bind: SocketAddr) -> Result<TcpListener, CliError> {
    TcpListener::bind(bind)
        .await
        .inspect(|_| diag::success(Operation::Gateway, SuccessCode::CliGatewayBound))
        .map_err(|err| {
            let class = match err.kind() {
                std::io::ErrorKind::AddrInUse => FailureClass::Conflict,
                std::io::ErrorKind::PermissionDenied => FailureClass::PermissionDenied,
                _ => FailureClass::Io,
            };
            diag::failure(Operation::Gateway, CliFailureCode::GatewayBind, class);
            // Translate the common bind-failure (port already in use) into an actionable message.
            // Plain `io error: Address already in use (os error 48)` is unhelpful; the friendly
            // version names the likely cause and points at the real fixes.
            if err.kind() == std::io::ErrorKind::AddrInUse {
                CliError::Launch(format!(
                    "cannot bind {} — port is already in use. Most likely cause: another \
                 `nemo-relay` daemon is already running. Fix one of:\n  \
                 • use the managed shutdown command, or identify the owning daemon PID and \
                 terminate only that process\n  \
                 • use an ephemeral port: `nemo-relay --bind 127.0.0.1:0`\n  \
                 • pick a free port: `nemo-relay --bind 127.0.0.1:4041`",
                    bind
                ))
            } else {
                CliError::Io(err)
            }
        })
}

pub(crate) fn print_startup_status(bind: SocketAddr, config: &GatewayConfig) {
    let use_color = std::io::IsTerminal::is_terminal(&std::io::stderr())
        && std::env::var_os("NO_COLOR").is_none();
    eprint!("{}", render_startup_status(bind, config, use_color));
}

fn render_startup_status(bind: SocketAddr, config: &GatewayConfig, color: bool) -> String {
    let mut lines = vec![
        "NeMo Relay".to_string(),
        format!("  Gateway        http://{bind}"),
    ];
    let destinations = crate::process::launcher::exporter_destinations(config);
    if destinations.is_empty() {
        lines.push("  Exporters      not configured".into());
    } else {
        for (index, destination) in destinations.iter().enumerate() {
            lines.push(format!(
                "  {}{}",
                if index == 0 {
                    "Exporters      "
                } else {
                    "               "
                },
                destination
            ));
        }
    }

    crate::process::launcher::render_status_frame(&lines, color)
}

/// Serves the gateway router on a caller-owned listener with optional graceful shutdown.
///
/// A provided shutdown receiver is best-effort: the send side may be dropped after the child agent
/// exits, and either receiving or channel closure is enough to let Axum drain the listener.
#[cfg(test)]
pub(crate) async fn serve_listener(
    listener: TcpListener,
    config: GatewayConfig,
    shutdown: Option<oneshot::Receiver<()>>,
) -> Result<(), CliError> {
    serve_listener_with_dynamic(listener, config, Vec::new(), shutdown).await
}

#[cfg(test)]
pub(crate) async fn serve_listener_with_bootstrap(
    listener: TcpListener,
    config: GatewayConfig,
    bootstrap_fingerprint: String,
    shutdown: Option<oneshot::Receiver<()>>,
) -> Result<(), CliError> {
    serve_listener_with_dynamic_inner(
        listener,
        config,
        Vec::new(),
        shutdown.map(ShutdownMode::Receiver),
        BootstrapServeOptions {
            fingerprint: Some(bootstrap_fingerprint),
            ..BootstrapServeOptions::default()
        },
    )
    .await
}

/// Serves the gateway router and activates enabled dynamic plugin components.
#[cfg(test)]
pub(crate) async fn serve_listener_with_dynamic(
    listener: TcpListener,
    config: GatewayConfig,
    dynamic_plugins: Vec<ActiveDynamicPluginComponent>,
    shutdown: Option<oneshot::Receiver<()>>,
) -> Result<(), CliError> {
    serve_listener_with_dynamic_inner(
        listener,
        config,
        dynamic_plugins,
        shutdown.map(ShutdownMode::Receiver),
        BootstrapServeOptions::default(),
    )
    .await
}

/// Serves a wrapper-owned dynamic gateway with authenticated health while keeping foreground
/// provider-auth semantics. Plugin-owned MCP clients use the proof to borrow only this instance.
pub(crate) async fn serve_transparent_listener_with_dynamic(
    listener: TcpListener,
    config: GatewayConfig,
    dynamic_plugins: Vec<ActiveDynamicPluginComponent>,
    bootstrap_fingerprint: String,
    transparent_proxy_credential: crate::provider_auth::TransparentProxyCredential,
    shutdown: Option<oneshot::Receiver<()>>,
) -> Result<(), CliError> {
    serve_listener_with_dynamic_inner(
        listener,
        config,
        dynamic_plugins,
        shutdown.map(ShutdownMode::Receiver),
        BootstrapServeOptions {
            fingerprint: Some(bootstrap_fingerprint),
            transparent_proxy_credential: Some(transparent_proxy_credential),
            ..BootstrapServeOptions::default()
        },
    )
    .await
}

type ShutdownFuture = Pin<Box<dyn Future<Output = ()> + Send>>;

enum ShutdownMode {
    Receiver(oneshot::Receiver<()>),
    ProcessSignal,
}

async fn serve_listener_with_dynamic_inner(
    listener: TcpListener,
    config: GatewayConfig,
    dynamic_plugins: Vec<ActiveDynamicPluginComponent>,
    shutdown_mode: Option<ShutdownMode>,
    bootstrap: BootstrapServeOptions<'_>,
) -> Result<(), CliError> {
    let BootstrapServeOptions {
        fingerprint: bootstrap_fingerprint,
        identity: managed_bootstrap,
        ready_file,
        shutdown_token: bootstrap_shutdown_token,
        transparent_proxy_credential,
    } = bootstrap;
    let bootstrap_challenge_key = Some(BootstrapChallengeKey::load()?);
    // Standalone local pi hooks use the same pinned TLS delivery as installed command hooks.
    let bootstrap_tls = (bootstrap_fingerprint.is_some()
        || listener.local_addr()?.ip().is_loopback())
    .then(crate::gateway::tls::RelayTlsIdentity::load_or_create)
    .transpose()
    .map_err(CliError::Launch)?
    .map(|identity| identity.server_config())
    .transpose()
    .map_err(CliError::Launch)?;
    let require_provider_client_token = transparent_proxy_credential.is_none();
    let plugin_activation =
        activate_server_plugins(config.plugin_config.clone(), dynamic_plugins).await?;
    let (bootstrap_shutdown, bootstrap_shutdown_rx) =
        bootstrap_shutdown_channel(bootstrap_shutdown_token.clone());
    let mut state = AppState::new_with_bootstrap(
        config,
        bootstrap_fingerprint,
        bootstrap_challenge_key,
        require_provider_client_token,
        bootstrap_shutdown,
        transparent_proxy_credential,
    );
    state.set_worker_health(plugin_activation.as_ref());
    state.bootstrap_tls = bootstrap_tls;
    state.local_address = Some(listener.local_addr()?);
    let instance_id = state.instance_id.clone();
    let sessions = state.sessions.clone();
    let idle_state = state.clone();
    let diagnostics_shutdown = state.diagnostics_http.clone();
    let app = router_with_state(state);
    let local_address = listener.local_addr()?;
    if let Some(identity) = managed_bootstrap.as_ref() {
        identity.verify_current()?;
    }
    let owner = crate::bootstrap::state::publish_owner_from_env(
        local_address,
        bootstrap_shutdown_token.as_deref(),
    )
    .map_err(CliError::Launch)?;
    if owner.is_none() {
        clear_recorded_startup_failure(local_address).await;
    }
    if let Some(path) = ready_file {
        write_ready_file(path, local_address, &instance_id)?;
    }
    let address = local_address.to_string();
    log::info!(
        target: "nemo_relay.server",
        event = "server_listening",
        address = address.as_str(),
        instance_id = instance_id.as_str();
        "Gateway server is listening"
    );
    let idle_shutdown: Option<ShutdownFuture> =
        if matches!(&shutdown_mode, None | Some(ShutdownMode::ProcessSignal)) {
            plugin_idle_timeout()?.map(|timeout| {
                Box::pin(idle_shutdown_future(idle_state, timeout)) as ShutdownFuture
            })
        } else {
            None
        };
    let shutdown = server_shutdown_future(shutdown_mode, idle_shutdown);
    let shutdown = combine_shutdown_futures(shutdown, bootstrap_shutdown_rx);
    let shutdown = shutdown.map(|shutdown| {
        log_shutdown_started(shutdown, instance_id.clone(), diagnostics_shutdown.clone())
    });
    // Streaming responses must not wait for a delayed ACK before sending small frames.
    // Apply this to accepted sockets, including connections later upgraded to TLS.
    use axum::serve::ListenerExt as _;
    let listener = listener.tap_io(|stream| {
        if let Err(error) = stream.set_nodelay(true) {
            log::warn!(
                target: "nemo_relay.server",
                event = "socket_nodelay_failed",
                error_kind = format!("{:?}", error.kind()).as_str();
                "Failed to enable TCP_NODELAY"
            );
        }
    });
    let serve_result = match shutdown {
        Some(shutdown) => {
            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown)
                .await
        }
        None => axum::serve(listener, app).await,
    };
    if let Some(diagnostics) = diagnostics_shutdown {
        diagnostics.close();
    }

    finish_server_shutdown(serve_result, &sessions, plugin_activation, &instance_id).await
}

async fn clear_recorded_startup_failure(address: SocketAddr) {
    let cleared =
        tokio::task::spawn_blocking(move || startup_failure::clear_recorded(address)).await;
    if !matches!(cleared, Ok(Ok(()))) {
        log::warn!(
            target: "nemo_relay.server",
            event = "startup_failure_clear_failed";
            "Failed to clear recorded gateway startup failure"
        );
    }
}

fn server_shutdown_future(
    shutdown_mode: Option<ShutdownMode>,
    idle_shutdown: Option<ShutdownFuture>,
) -> Option<ShutdownFuture> {
    match shutdown_mode {
        Some(ShutdownMode::Receiver(receiver)) => Some(Box::pin(async move {
            let _ = receiver.await;
        })),
        Some(ShutdownMode::ProcessSignal) => Some(Box::pin(async move {
            if let Some(idle) = idle_shutdown {
                tokio::select! {
                    _ = shutdown_signal() => {}
                    _ = idle => {}
                }
            } else {
                shutdown_signal().await;
            }
        })),
        None => idle_shutdown,
    }
}

fn log_shutdown_started(
    shutdown: ShutdownFuture,
    instance_id: String,
    diagnostics: Option<crate::diagnostics_http::DiagnosticsHttp>,
) -> ShutdownFuture {
    Box::pin(async move {
        shutdown.await;
        if let Some(diagnostics) = diagnostics {
            diagnostics.close();
        }
        log::info!(
            target: "nemo_relay.server",
            event = "server_shutdown_started",
            instance_id = instance_id.as_str();
            "Gateway server shutdown started"
        );
    })
}

fn combine_shutdown_futures(
    shutdown: Option<ShutdownFuture>,
    bootstrap_shutdown_rx: Option<oneshot::Receiver<()>>,
) -> Option<ShutdownFuture> {
    match (shutdown, bootstrap_shutdown_rx) {
        (Some(shutdown), Some(receiver)) => Some(Box::pin(async move {
            tokio::select! {
                _ = shutdown => {}
                _ = receiver => {}
            }
        }) as ShutdownFuture),
        (None, Some(receiver)) => Some(Box::pin(async move {
            let _ = receiver.await;
        }) as ShutdownFuture),
        (shutdown, None) => shutdown,
    }
}

async fn finish_server_shutdown(
    serve_result: std::io::Result<()>,
    sessions: &SessionManager,
    plugin_activation: Option<ServerPluginActivation>,
    instance_id: &str,
) -> Result<(), CliError> {
    let close_result = sessions.close_all("gateway_shutdown").await;
    let (flush_result, clear_result) = run_gateway_cleanup(move || {
        let flush_result =
            nemo_relay_runtime::api::runtime::flush_subscribers().map_err(CliError::from);
        let clear_result = plugin_activation
            .map(ServerPluginActivation::clear)
            .unwrap_or(Ok(()));
        (flush_result, clear_result)
    })
    .await
    .unwrap_or_else(|error| (Err(error), Ok(())));
    if let Err(serve_error) = serve_result {
        diag::failure(
            Operation::Gateway,
            CliFailureCode::GatewayServe,
            FailureClass::Io,
        );
        log::error!(
            target: "nemo_relay.server",
            event = "server_failed",
            instance_id,
            error_kind = "io";
            "Gateway server failed"
        );
        log_server_teardown_results(&close_result, &flush_result, &clear_result, instance_id);
        return Err(serve_error.into());
    }
    log_server_teardown_results(&close_result, &flush_result, &clear_result, instance_id);
    close_result?;
    flush_result?;
    clear_result?;
    diag::success(Operation::Gateway, SuccessCode::CliGatewayStopped);
    log::info!(
        target: "nemo_relay.server",
        event = "server_stopped",
        instance_id;
        "Gateway server stopped"
    );
    Ok(())
}

// Exporter flush and plugin teardown are synchronous completion barriers. Keep them off
// the async executor so the transparent launcher's shutdown deadline can cancel its wait.
// A dedicated thread, rather than spawn_blocking, also lets the CLI runtime finish when
// cleanup exceeds that deadline: Tokio waits for running spawn_blocking tasks on drop.
// The thread owns the activation until cleanup finishes or the CLI process exits.
async fn run_gateway_cleanup<T: Send + 'static>(
    cleanup: impl FnOnce() -> T + Send + 'static,
) -> Result<T, CliError> {
    let runtime = tokio::runtime::Handle::current();
    let (result_tx, result_rx) = oneshot::channel();
    std::thread::Builder::new()
        .name("nemo-relay-gateway-cleanup".into())
        .spawn(move || {
            let _runtime = runtime.enter();
            let _ = result_tx.send(cleanup());
        })?;
    result_rx
        .await
        .map_err(|_| CliError::Launch("gateway cleanup thread stopped before completing".into()))
}

fn log_server_teardown_results(
    close_result: &Result<(), CliError>,
    flush_result: &Result<(), CliError>,
    clear_result: &Result<(), CliError>,
    instance_id: &str,
) {
    for (component, result) in [
        ("sessions", close_result),
        ("subscribers", flush_result),
        ("plugins", clear_result),
    ] {
        let Err(error) = result else {
            continue;
        };
        log::error!(
            target: "nemo_relay.server",
            event = "server_teardown_failed",
            instance_id,
            component,
            error_kind = error.log_kind();
            "Gateway server teardown failed"
        );
    }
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
        let mut ctrl_shutdown = tokio::signal::windows::ctrl_shutdown()
            .expect("installing Windows shutdown handler should succeed");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = ctrl_shutdown.recv() => {}
        }
    }

    #[cfg(not(any(unix, windows)))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}

/// Builds the gateway HTTP router and shared state.
///
/// Hook endpoints normalize agent-specific payloads into session events, while gateway endpoints
/// proxy model traffic and emit LLM runtime events against the same `SessionManager`.
#[cfg(test)]
pub(crate) fn router(config: GatewayConfig) -> Router {
    router_with_state(AppState::new(config))
}

impl AppState {
    pub(crate) fn set_worker_health(&mut self, activation: Option<&ServerPluginActivation>) {
        if let Some(activation) = activation {
            self.worker_health = activation.worker_health.clone();
        }
    }

    pub(crate) fn require_ready_workers(&self) -> Result<(), CliError> {
        self.worker_health
            .is_ready()
            .then_some(())
            .ok_or(CliError::RequiredWorkerUnavailable)
    }

    pub(crate) fn prepare_hook_events(
        &self,
        events: &mut Vec<crate::events::NormalizedEvent>,
    ) -> Result<(), CliError> {
        use crate::events::NormalizedEvent;

        if self.require_ready_workers().is_ok() {
            return Ok(());
        }
        // Pi emits a mark alongside the turn close. A mark can open a turn.
        if let [
            NormalizedEvent::HookMark(mark),
            NormalizedEvent::TurnEnded(end),
        ] = events.as_slice()
            && mark == end
        {
            events.remove(0);
        }
        // Preserve lifecycle events that release state or establish child routing.
        if !events.is_empty()
            && events.iter().all(|event| {
                event.is_terminal()
                    || matches!(
                        event,
                        NormalizedEvent::TurnEnded(_) | NormalizedEvent::SubagentStarted(_)
                    )
            })
        {
            Ok(())
        } else {
            Err(CliError::RequiredWorkerUnavailable)
        }
    }

    #[cfg(test)]
    pub(crate) fn new(config: GatewayConfig) -> Self {
        Self::new_with_bootstrap(config, None, None, true, None, None)
    }

    fn new_with_bootstrap(
        config: GatewayConfig,
        bootstrap_fingerprint: Option<String>,
        bootstrap_challenge_key: Option<BootstrapChallengeKey>,
        require_provider_client_token: bool,
        bootstrap_shutdown: Option<BootstrapShutdown>,
        transparent_proxy_credential: Option<crate::provider_auth::TransparentProxyCredential>,
    ) -> Self {
        let sessions = SessionManager::new(config.clone());
        sessions.start_idle_sweeper();
        let idle_read_timeout = config.response_timeout();
        let mut state = Self::with_sessions_and_timeout(config, sessions, idle_read_timeout);
        state.bootstrap_fingerprint = bootstrap_fingerprint;
        state.diagnostics_http = crate::runtime_diagnostics::runtime()
            .filter(|runtime| runtime.http_read)
            .and_then(|runtime| {
                let key = bootstrap_challenge_key.clone()?;
                match crate::diagnostics_http::DiagnosticsHttp::new(
                    runtime.context.reader(),
                    key,
                    runtime.coverage(),
                ) {
                    Ok(adapter) => Some(adapter),
                    Err(_) => {
                        log::warn!(
                            target: "nemo_relay.diagnostics",
                            event = "diagnostic_http_unavailable";
                            "Diagnostic HTTP backing could not be admitted"
                        );
                        None
                    }
                }
            });
        state.bootstrap_challenge_key = bootstrap_challenge_key;
        state.require_provider_client_token = require_provider_client_token;
        state.bootstrap_shutdown = bootstrap_shutdown;
        state.transparent_proxy_credential = transparent_proxy_credential;
        state
    }

    /// Shares the daemon worker's sessions with the managed provider execution pipeline.
    pub(crate) fn with_sessions(config: GatewayConfig, sessions: SessionManager) -> Self {
        // Daemon delivery bounds response setup separately and never times out a live body.
        Self::with_sessions_and_timeout(config, sessions, None)
    }

    fn with_sessions_and_timeout(
        config: GatewayConfig,
        sessions: SessionManager,
        idle_read_timeout: Option<Duration>,
    ) -> Self {
        let http = gateway_http_client(idle_read_timeout, false, false);
        let http_plaintext = credential_free_http_client(idle_read_timeout)
            .build()
            .expect("credential-free HTTP client configuration is valid");
        let http_helper = if crate::upstream_auth::mints_credential(&config, false)
            || crate::upstream_auth::mints_credential(&config, true)
        {
            gateway_http_client(idle_read_timeout, false, true)
        } else {
            http.clone()
        };
        // A second client for destinations the caller named, which must not follow redirects.
        //
        // Validation applies to the URL that was named; a redirect names a different one, and
        // reqwest would follow up to ten of them. Its sensitive-header stripping does not help
        // here either -- it covers `Authorization` across origins, and provider keys travel in
        // `x-api-key` and friends, which are ordinary headers to it. So a validated `https`
        // endpoint could 307 a caller's provider key to any host, including over plain http.
        let http_no_redirect = gateway_http_client(idle_read_timeout, true, false);
        Self {
            config,
            worker_health: RequiredWorkerHealth::default(),
            diagnostics_http: None,
            bootstrap_fingerprint: None,
            bootstrap_challenge_key: None,
            require_provider_client_token: false,
            transparent_proxy_credential: None,
            http,
            http_no_redirect,
            http_helper,
            http_plaintext,
            sessions,
            last_activity: Arc::new(Mutex::new(Instant::now())),
            active_websockets: Arc::new(AtomicUsize::new(0)),
            bootstrap_shutdown: None,
            instance_id: uuid::Uuid::now_v7().to_string(),
            bootstrap_tls: None,
            bootstrap_handshake_permits: Arc::new(Semaphore::new(MAX_CONCURRENT_TLS_HANDSHAKES)),
            local_address: None,
        }
    }

    pub(crate) fn touch(&self) {
        if let Ok(mut last_activity) = self.last_activity.lock() {
            *last_activity = Instant::now();
        }
    }

    pub(crate) fn hold_websocket(&self) -> WebSocketActivity {
        self.active_websockets.fetch_add(1, Ordering::AcqRel);
        WebSocketActivity(self.clone())
    }

    async fn has_open_activity(&self) -> bool {
        self.active_websockets.load(Ordering::Acquire) != 0
            || self.sessions.has_open_sessions().await
    }

    /// Authenticate transparent clients before interceptors can change the route.
    /// Foreground gateways and managed sidecars require client proof before they use
    /// provider credentials from the server. Requests can still use credentials sent by the client.
    pub(crate) fn authorize_provider_request(
        &self,
        headers: &mut HeaderMap,
        path: &str,
    ) -> Result<(crate::provider_auth::ProviderRequestAuthorization, String), CliError> {
        if headers.contains_key(header::ORIGIN) {
            return Err(CliError::Unauthorized(
                "browser-originated Relay provider requests are not accepted".into(),
            ));
        }
        let (path, capability_authenticated) = self.authorize_provider_path(path)?;
        let codex_authenticated = crate::provider_auth::consume_codex_client_proof(
            headers,
            self.bootstrap_challenge_key.as_ref(),
        )?;
        if let Some(proxy) = &self.transparent_proxy_credential {
            let source_credential = proxy.consume(headers).inspect_err(|error| {
                log::warn!(
                    target: "nemo_relay.gateway",
                    event = "request_rejected",
                    reason = "transparent_proxy_authentication",
                    error_kind = error.log_kind();
                    "Gateway request was rejected during transparent proxy authentication"
                );
            })?;
            return Ok((
                crate::provider_auth::ProviderRequestAuthorization {
                    source_credential,
                    allow_environment_provider_auth: true,
                },
                path,
            ));
        }
        let allow_environment_provider_auth = if !self.require_provider_client_token {
            true
        } else {
            capability_authenticated
                || codex_authenticated
                || self
                    .bootstrap_challenge_key
                    .as_ref()
                    .and_then(|key| {
                        headers
                            .get(BOOTSTRAP_CLIENT_TOKEN_HEADER)
                            .and_then(|value| value.to_str().ok())
                            .map(|token| key.verify_client_token(token))
                    })
                    .unwrap_or(false)
        };
        Ok((
            crate::provider_auth::ProviderRequestAuthorization {
                source_credential:
                    crate::provider_auth::SourceCredentialDisposition::from_provider_headers(
                        headers,
                    ),
                allow_environment_provider_auth,
            },
            path,
        ))
    }

    fn authorize_provider_path(&self, path: &str) -> Result<(String, bool), CliError> {
        let prefix = format!("/v1/{PROVIDER_CAPABILITY_PATH_SEGMENT}/");
        let Some(capability_path) = path.strip_prefix(&prefix) else {
            return Ok((path.to_string(), false));
        };
        let Some((client_token, provider_path)) = capability_path.split_once('/') else {
            return Err(CliError::Unauthorized(
                "Relay provider capability did not include a provider route".into(),
            ));
        };
        let Some(key) = self.bootstrap_challenge_key.as_ref() else {
            return Err(CliError::Unauthorized(
                "Relay provider capability authentication is unavailable".into(),
            ));
        };
        if !key.verify_client_token(client_token) {
            return Err(CliError::Unauthorized(
                "Relay provider capability was invalid".into(),
            ));
        }
        Ok((format!("/v1/{provider_path}"), true))
    }

    fn authorize_hook_request(&self, headers: &mut HeaderMap) -> Result<String, CliError> {
        #[cfg(test)]
        if self.bootstrap_challenge_key.is_none() && self.transparent_proxy_credential.is_none() {
            return Ok("test-unauthenticated-hook-client".into());
        }
        if headers.contains_key(header::ORIGIN) {
            return Err(CliError::Unauthorized(
                "browser-originated Relay hook requests are not accepted".into(),
            ));
        }
        if let Some(proxy) = &self.transparent_proxy_credential
            && headers
                .get(crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_HEADER)
                .is_some()
        {
            let identity = proxy.identity();
            proxy.consume(headers)?;
            headers.remove(BOOTSTRAP_CLIENT_TOKEN_HEADER);
            headers.remove(HOOK_CLIENT_TOKEN_HEADER);
            return Ok(identity);
        }
        let token = headers
            .get(BOOTSTRAP_CLIENT_TOKEN_HEADER)
            .and_then(|value| value.to_str().ok())
            .ok_or_else(|| {
                CliError::Unauthorized(
                    "Relay hook request did not present an internal client credential".into(),
                )
            })?;
        let key = self.bootstrap_challenge_key.as_ref().ok_or_else(|| {
            CliError::Unauthorized("Relay hook authentication is unavailable".into())
        })?;
        if !key.verify_client_token(token) {
            return Err(CliError::Unauthorized(
                "Relay hook client credential was invalid".into(),
            ));
        }
        let identity = headers
            .get(HOOK_CLIENT_TOKEN_HEADER)
            .and_then(|value| value.to_str().ok())
            .and_then(|value| key.verify_hook_client_token(value))
            .unwrap_or_else(|| crate::provider_auth::credential_identity(token));
        headers.remove(BOOTSTRAP_CLIENT_TOKEN_HEADER);
        headers.remove(HOOK_CLIENT_TOKEN_HEADER);
        Ok(identity)
    }
}

// Shared builder lets local network tests resolve a synthetic hostname without replacing policy.
fn credential_free_http_client(idle_read_timeout: Option<Duration>) -> reqwest::ClientBuilder {
    let builder = Client::builder()
        .no_proxy()
        .connect_timeout(HTTP_CONNECT_TIMEOUT)
        .redirect(reqwest::redirect::Policy::none())
        .retry(reqwest::retry::never());
    match idle_read_timeout {
        Some(timeout) => builder.read_timeout(timeout),
        None => builder,
    }
}

fn gateway_http_client(
    idle_read_timeout: Option<Duration>,
    no_redirect: bool,
    has_helpers: bool,
) -> Client {
    let builder = Client::builder()
        .connect_timeout(HTTP_CONNECT_TIMEOUT)
        .redirect(reqwest::redirect::Policy::none());
    let builder = match idle_read_timeout {
        Some(timeout) => builder.read_timeout(timeout),
        None => builder,
    };
    // Automatic redirects/retries would reuse a helper token without resolving another one.
    let builder = if has_helpers {
        builder
            .redirect(reqwest::redirect::Policy::none())
            .retry(reqwest::retry::never())
    } else {
        builder
    };
    // The no-redirect client serves only caller-named destinations, so it is also the one that
    // resolves through the named-upstream address policy.
    let builder = if no_redirect {
        builder
            .redirect(reqwest::redirect::Policy::none())
            .dns_resolver(Arc::new(
                crate::agents::pi::alignment::NamedUpstreamResolver::with_environment_proxies(),
            ))
    } else {
        builder
    };
    builder
        .build()
        .expect("gateway HTTP client configuration is valid")
}

fn router_with_state(state: AppState) -> Router {
    let max_hook_payload_bytes = state.config.max_hook_payload_bytes;
    let diagnostics = state.diagnostics_http.clone();
    let router = Router::new()
        .route("/healthz", get(healthz))
        .route("/readyz", get(readyz))
        .route("/bootstrap/tunnel", get(bootstrap_tls_tunnel))
        .route("/bootstrap/shutdown", post(shutdown_bootstrap_sidecar))
        .route("/hooks/codex", post(codex_hook))
        .route("/hooks/claude-code", post(claude_code_hook))
        .route("/hooks/pi", post(pi_hook))
        .route("/responses", post(gateway::passthrough))
        .route("/chat/completions", post(gateway::passthrough))
        .route("/models", get(gateway::models))
        .route("/v1/responses", post(gateway::passthrough))
        .route("/backend-api/codex/responses", post(gateway::passthrough))
        .route("/v1/chat/completions", post(gateway::passthrough))
        .route("/responses/compact", post(gateway::unmanaged_passthrough))
        .route(
            "/v1/responses/compact",
            post(gateway::unmanaged_passthrough),
        )
        .route(
            "/backend-api/codex/responses/compact",
            post(gateway::unmanaged_passthrough),
        )
        .route("/realtime/calls", post(gateway::unmanaged_passthrough))
        .route("/v1/realtime/calls", post(gateway::unmanaged_passthrough))
        .route(
            "/backend-api/codex/realtime/calls",
            post(gateway::unmanaged_passthrough),
        )
        .route("/images/edits", post(gateway::unmanaged_passthrough))
        .route("/v1/images/edits", post(gateway::unmanaged_passthrough))
        .route(
            "/v1/nemo-relay/{capability}/images/edits",
            post(gateway::unmanaged_passthrough),
        )
        .route(
            "/memories/trace_summarize",
            post(gateway::unmanaged_passthrough),
        )
        .route(
            "/v1/memories/trace_summarize",
            post(gateway::unmanaged_passthrough),
        )
        .route(
            "/v1/nemo-relay/{capability}/memories/trace_summarize",
            post(gateway::unmanaged_passthrough),
        )
        .route("/alpha/search", post(gateway::unmanaged_passthrough))
        .route("/v1/alpha/search", post(gateway::unmanaged_passthrough))
        .route(
            "/v1/nemo-relay/{capability}/alpha/search",
            post(gateway::unmanaged_passthrough),
        )
        .route("/live/{call_id}", get(gateway::websocket_passthrough))
        .route("/v1/live/{call_id}", get(gateway::websocket_passthrough))
        .route(
            "/v1/nemo-relay/{capability}/live/{call_id}",
            get(gateway::websocket_passthrough),
        )
        .route("/live/sessions", post(gateway::unmanaged_passthrough))
        .route("/v1/live/sessions", post(gateway::unmanaged_passthrough))
        .route(
            "/live/sessions/{session_id}/attach",
            get(gateway::websocket_passthrough),
        )
        .route(
            "/v1/live/sessions/{session_id}/attach",
            get(gateway::websocket_passthrough),
        )
        .route("/realtime", get(gateway::websocket_passthrough))
        .route("/v1/realtime", get(gateway::websocket_passthrough))
        .route(
            "/live",
            post(gateway::unmanaged_passthrough).get(gateway::websocket_passthrough),
        )
        .route(
            "/v1/live",
            post(gateway::unmanaged_passthrough).get(gateway::websocket_passthrough),
        )
        .route(
            "/v1/images/generations",
            post(gateway::unmanaged_passthrough),
        )
        .route("/v1/messages", post(gateway::passthrough))
        .route("/v1/messages/count_tokens", post(gateway::passthrough))
        .route("/v1beta/models/{model_action}", post(gateway::passthrough))
        .route("/v1/models", get(gateway::models))
        .route(
            "/v1/nemo-relay/{capability}/images/generations",
            post(gateway::unmanaged_passthrough),
        )
        .route(
            "/v1/nemo-relay/{capability}/live",
            post(gateway::unmanaged_passthrough).get(gateway::websocket_passthrough),
        )
        .route(
            "/v1/nemo-relay/{capability}/responses/compact",
            post(gateway::unmanaged_passthrough),
        )
        .route(
            "/v1/nemo-relay/{capability}/realtime/calls",
            post(gateway::unmanaged_passthrough),
        )
        .route(
            "/v1/nemo-relay/{capability}/realtime",
            get(gateway::websocket_passthrough),
        )
        .route(
            "/v1/nemo-relay/{capability}/live/sessions",
            post(gateway::unmanaged_passthrough),
        )
        .route(
            "/v1/nemo-relay/{capability}/live/sessions/{session_id}/attach",
            get(gateway::websocket_passthrough),
        )
        .route("/v1/nemo-relay/{capability}/models", get(gateway::models))
        .route(
            "/v1/nemo-relay/{capability}/{*provider_path}",
            post(gateway::passthrough),
        )
        .method_not_allowed_fallback(|request: Request<Body>| async move {
            crate::operational::unmatched_route(
                "gateway",
                request.method(),
                request.uri(),
                StatusCode::METHOD_NOT_ALLOWED,
            )
        })
        .fallback(|request: Request<Body>| async move {
            crate::operational::unmatched_route(
                "gateway",
                request.method(),
                request.uri(),
                StatusCode::NOT_FOUND,
            )
        })
        .layer(middleware::from_fn(responses_websocket_fallback))
        .layer(DefaultBodyLimit::max(max_hook_payload_bytes))
        .with_state(state);
    match diagnostics {
        Some(diagnostics) => router.merge(diagnostics.unsecured_router()),
        None => router,
    }
}

// Codex treats 426 from its Responses WebSocket probe as a signal to use HTTP/SSE. Keep ordinary
// GETs at 405 so this compatibility response does not broaden the public Responses API surface.
async fn responses_websocket_fallback(request: Request<Body>, next: Next) -> Response {
    let path = request.uri().path();
    let is_responses_path = matches!(
        path,
        "/responses" | "/v1/responses" | "/backend-api/codex/responses"
    ) || path
        .strip_prefix("/v1/nemo-relay/")
        .and_then(|path| path.split_once('/'))
        .is_some_and(|(_, provider_path)| provider_path == "responses");
    let is_websocket_upgrade = request
        .headers()
        .get(header::UPGRADE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.eq_ignore_ascii_case("websocket"));
    if request.method() == http::Method::GET && is_responses_path && is_websocket_upgrade {
        return StatusCode::UPGRADE_REQUIRED.into_response();
    }
    next.run(request).await
}

async fn bootstrap_tls_tunnel(
    State(state): State<AppState>,
    mut request: Request<Body>,
) -> Response {
    let headers = request.headers();
    let Some(fingerprint) = headers
        .get("x-nemo-relay-bootstrap-fingerprint")
        .and_then(|value| value.to_str().ok())
    else {
        return StatusCode::FORBIDDEN.into_response();
    };
    let Some(nonce) = headers
        .get("x-nemo-relay-bootstrap-nonce")
        .and_then(|value| value.to_str().ok())
        .filter(|nonce| nonce.len() == 64 && nonce.bytes().all(|byte| byte.is_ascii_hexdigit()))
    else {
        return StatusCode::FORBIDDEN.into_response();
    };
    let Some(key) = state.bootstrap_challenge_key.as_ref() else {
        return StatusCode::NOT_FOUND.into_response();
    };
    if headers
        .get(http::header::UPGRADE)
        .and_then(|value| value.to_str().ok())
        != Some("nemo-relay-tls")
    {
        return StatusCode::FORBIDDEN.into_response();
    }
    let (Some(tls), Some(local_address)) = (state.bootstrap_tls.clone(), state.local_address)
    else {
        return StatusCode::NOT_FOUND.into_response();
    };
    let Ok(handshake_permit) = Arc::clone(&state.bootstrap_handshake_permits).try_acquire_owned()
    else {
        return StatusCode::SERVICE_UNAVAILABLE.into_response();
    };
    let proof = key.proof(
        &crate::gateway::client::listener_fingerprint(
            fingerprint,
            local_address,
            &state.instance_id,
        ),
        nonce,
    );
    let inspection = fingerprint == "diagnostics-read/v1";
    let diagnostics = if inspection {
        let Some(adapter) = state.diagnostics_http.clone() else {
            return StatusCode::NOT_FOUND.into_response();
        };
        Some(adapter)
    } else {
        None
    };
    let diagnostic_connection = match diagnostics
        .as_ref()
        .map(|adapter| adapter.try_connection())
        .transpose()
    {
        Ok(permit) => permit,
        Err(_) => return StatusCode::TOO_MANY_REQUESTS.into_response(),
    };
    let upgrade = hyper::upgrade::on(&mut request);
    tokio::spawn(async move {
        let _diagnostic_connection = diagnostic_connection;
        let serve = async {
            let Ok(upgraded) = upgrade.await else {
                return;
            };
            let acceptor = tokio_rustls::TlsAcceptor::from(tls);
            let handshake = tokio::time::timeout(
                TLS_HANDSHAKE_TIMEOUT,
                acceptor.accept(hyper_util::rt::TokioIo::new(upgraded)),
            )
            .await;
            drop(handshake_permit);
            let Ok(Ok(mut encrypted)) = handshake else {
                return;
            };
            if let Some(adapter) = diagnostics.as_ref() {
                // The entire diagnostic connection, including body delivery and idle
                // clients, has a deadline. Its router never reaches execution handlers.
                encrypted.get_mut().1.set_buffer_limit(Some(32 * 1024));
                let service =
                    hyper_util::service::TowerToHyperService::new(adapter.clone().router());
                let io = hyper_util::rt::TokioIo::new(encrypted);
                let mut builder = hyper::server::conn::http1::Builder::new();
                builder.max_buf_size(16 * 1024).max_headers(16);
                let _ = builder.serve_connection(io, service).await;
                return;
            }
            let Ok(mut local) = tokio::net::TcpStream::connect(local_address).await else {
                return;
            };
            let _ = tokio::io::copy_bidirectional(&mut encrypted, &mut local).await;
        };
        if let Some(adapter) = diagnostics.as_ref() {
            // Bound upgrade, TLS handshake, request parsing, and delivery together.
            tokio::select! {
                _ = tokio::time::timeout(Duration::from_secs(5), serve) => {},
                _ = adapter.wait_closed() => {},
            }
        } else {
            serve.await;
        }
    });
    Response::builder()
        .status(StatusCode::SWITCHING_PROTOCOLS)
        .header(http::header::CONNECTION, "upgrade")
        .header(http::header::UPGRADE, "nemo-relay-tls")
        .header("x-nemo-relay-bootstrap-proof", proof)
        .header("x-nemo-relay-instance-id", &state.instance_id)
        .header(http::header::CONTENT_LENGTH, "0")
        .body(Body::empty())
        .expect("bootstrap TLS upgrade response is valid")
}

fn bootstrap_shutdown_channel(
    token: Option<String>,
) -> (Option<BootstrapShutdown>, Option<oneshot::Receiver<()>>) {
    let Some(token) = token else {
        return (None, None);
    };
    let (sender, receiver) = oneshot::channel();
    (
        Some(BootstrapShutdown {
            token,
            sender: Arc::new(Mutex::new(Some(sender))),
        }),
        Some(receiver),
    )
}

async fn shutdown_bootstrap_sidecar(
    State(state): State<AppState>,
    headers: HeaderMap,
) -> StatusCode {
    let Some(shutdown) = state.bootstrap_shutdown.as_ref() else {
        return StatusCode::NOT_FOUND;
    };
    let owner_token_matches = headers
        .get("x-nemo-relay-bootstrap-token")
        .and_then(|value| value.to_str().ok())
        .is_some_and(|presented| bool::from(presented.as_bytes().ct_eq(shutdown.token.as_bytes())));
    if !owner_token_matches {
        return StatusCode::FORBIDDEN;
    }
    let Ok(mut sender) = shutdown.sender.lock() else {
        return StatusCode::INTERNAL_SERVER_ERROR;
    };
    let Some(sender) = sender.take() else {
        return StatusCode::GONE;
    };
    let _ = sender.send(());
    StatusCode::NO_CONTENT
}

async fn readyz(State(state): State<AppState>) -> Response {
    let (code, status) = if state.worker_health.is_ready() {
        (StatusCode::OK, "ready")
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "degraded")
    };
    (code, Json(serde_json::json!({ "status": status }))).into_response()
}

async fn healthz(State(state): State<AppState>, headers: HeaderMap) -> Response {
    let presented_fingerprint = headers
        .get("x-nemo-relay-bootstrap-fingerprint")
        .and_then(|value| value.to_str().ok());
    let mut response_headers = HeaderMap::new();
    let compatible = match presented_fingerprint {
        None => true,
        Some(fingerprint) => {
            // Persistent and transparent clients can share a listener. Proofs bind the
            // caller context to this actual listener and instance, never the Host header.
            let nonce = headers
                .get("x-nemo-relay-bootstrap-nonce")
                .and_then(|value| value.to_str().ok())
                .filter(|nonce| {
                    nonce.len() == 64 && nonce.bytes().all(|byte| byte.is_ascii_hexdigit())
                });
            match (
                nonce,
                state.bootstrap_challenge_key.as_ref(),
                state.local_address,
            ) {
                (Some(nonce), Some(key), Some(address)) => {
                    let proof = key.proof(
                        &crate::gateway::client::listener_fingerprint(
                            fingerprint,
                            address,
                            &state.instance_id,
                        ),
                        nonce,
                    );
                    response_headers.insert(
                        "x-nemo-relay-bootstrap-proof",
                        HeaderValue::from_str(&proof).expect("bootstrap proof is an ASCII value"),
                    );
                    state.touch();
                    true
                }
                _ => false,
            }
        }
    };
    (
        if compatible {
            StatusCode::OK
        } else {
            StatusCode::CONFLICT
        },
        response_headers,
        Json(serde_json::json!({
            "status": if compatible { "ok" } else { "incompatible" },
            "transparent": state.transparent_proxy_credential.is_some(),
            "service": "nemo-relay",
            "version": env!("CARGO_PKG_VERSION"),
            "bootstrap_protocol": crate::bootstrap::BOOTSTRAP_PROTOCOL_VERSION,
            "instance_id": state.instance_id,
        })),
    )
        .into_response()
}

/// Set once this process has published its ready file. A later failure is not a startup failure.
static READY_FILE_PUBLISHED: AtomicBool = AtomicBool::new(false);

/// Whether this process has published its ready file to a launcher.
pub(crate) fn ready_file_published() -> bool {
    READY_FILE_PUBLISHED.load(Ordering::Acquire)
}

fn write_ready_file(path: &Path, bind: SocketAddr, instance_id: &str) -> Result<(), CliError> {
    let bytes = serde_json::to_vec(&serde_json::json!({
        "address": bind,
        "service": "nemo-relay",
        "version": env!("CARGO_PKG_VERSION"),
        "bootstrap_protocol": crate::bootstrap::BOOTSTRAP_PROTOCOL_VERSION,
        "instance_id": instance_id,
    }))
    .map_err(|error| CliError::Launch(format!("failed to encode readiness file: {error}")))?;
    let temporary = path.with_extension(format!(
        "{}tmp",
        path.extension()
            .and_then(|extension| extension.to_str())
            .map(|extension| format!("{extension}."))
            .unwrap_or_default()
    ));
    std::fs::write(&temporary, bytes).map_err(|error| {
        CliError::Launch(format!(
            "failed to write readiness file {}: {error}",
            temporary.display()
        ))
    })?;
    std::fs::rename(&temporary, path).map_err(|error| {
        let _ = std::fs::remove_file(&temporary);
        CliError::Launch(format!(
            "failed to publish readiness file {}: {error}",
            path.display()
        ))
    })?;
    READY_FILE_PUBLISHED.store(true, Ordering::Release);
    Ok(())
}

fn plugin_idle_timeout() -> Result<Option<Duration>, CliError> {
    let Some(raw) = std::env::var("NEMO_RELAY_PLUGIN_IDLE_TIMEOUT_SECS").ok() else {
        return Ok(None);
    };
    let seconds = raw.parse::<u64>().map_err(|error| {
        CliError::Config(format!(
            "NEMO_RELAY_PLUGIN_IDLE_TIMEOUT_SECS must be a positive integer: {error}"
        ))
    })?;
    if seconds == 0 {
        return Err(CliError::Config(
            "NEMO_RELAY_PLUGIN_IDLE_TIMEOUT_SECS must be greater than 0".into(),
        ));
    }
    Ok(Some(Duration::from_secs(seconds)))
}

async fn idle_shutdown_future(state: AppState, timeout: Duration) {
    let tick = timeout
        .min(Duration::from_secs(5))
        .max(Duration::from_secs(1));
    loop {
        tokio::time::sleep(tick).await;
        if idle_shutdown_ready(&state.last_activity, timeout, state.has_open_activity()).await {
            break;
        }
    }
}

async fn idle_shutdown_ready<F>(
    last_activity: &Arc<Mutex<Instant>>,
    timeout: Duration,
    has_open_sessions: F,
) -> bool
where
    F: std::future::Future<Output = bool>,
{
    let observed = match last_activity.lock() {
        Ok(last_activity) if last_activity.elapsed() >= timeout => *last_activity,
        Ok(_) => return false,
        Err(_) => return true,
    };
    if has_open_sessions.await {
        return false;
    }
    last_activity.lock().map_or(true, |last_activity| {
        *last_activity == observed && last_activity.elapsed() >= timeout
    })
}

pub(crate) struct ServerPluginActivation {
    host: PluginHostActivation,
    worker_health: RequiredWorkerHealth,
    // The CLI attests and snapshots managed Python environments. The core host
    // owns plugin code and registration lifetimes; retaining snapshots here
    // keeps the CLI-managed environment verifier boundary intact.
    _snapshots: Vec<Arc<DynamicPluginActivationSnapshot>>,
}

const REMOVED_SWITCHYARD_MESSAGE: &str = "the built-in Switchyard service integration was removed in NeMo Relay >=0.8.0; remove this `[[components]]` entry and refer to the NeMo Relay migration guides for current Switchyard migration information: https://docs.nvidia.com/nemo/relay/reference/migration-guides";

impl ServerPluginActivation {
    pub(crate) fn clear(mut self) -> Result<(), CliError> {
        self.host
            .close()
            .map_err(|error| CliError::Config(format!("plugin teardown failed: {error}")))
    }
}

#[derive(Debug)]
pub(crate) enum PluginComponentSetupError {
    Builtins(String),
    RemovedSwitchyard,
}

impl PluginComponentSetupError {
    pub(crate) const fn check_name(&self) -> &'static str {
        match self {
            Self::Builtins(_) => "Built-in plugins",
            Self::RemovedSwitchyard => "Switchyard migration",
        }
    }

    pub(crate) fn diagnostic_details(&self) -> String {
        match self {
            Self::Builtins(error) => {
                format!("registration failed: {error}")
            }
            Self::RemovedSwitchyard => REMOVED_SWITCHYARD_MESSAGE.into(),
        }
    }
}

impl std::fmt::Display for PluginComponentSetupError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Builtins(error) => {
                write!(formatter, "built-in plugin registration failed: {error}")
            }
            Self::RemovedSwitchyard => formatter.write_str(REMOVED_SWITCHYARD_MESSAGE),
        }
    }
}

pub(crate) fn register_and_validate_plugin_components(
    plugin_config: &PluginConfig,
) -> Vec<PluginComponentSetupError> {
    let mut errors = Vec::new();
    if let Err(error) = nemo_relay_builtins::plugin::ensure_builtin_plugins_registered() {
        errors.push(PluginComponentSetupError::Builtins(error.to_string()));
    }
    if plugin_config
        .components
        .iter()
        .any(|component| component.kind == "switchyard")
    {
        errors.push(PluginComponentSetupError::RemovedSwitchyard);
    }
    errors
}

async fn activate_server_plugins(
    config: Option<Value>,
    dynamic_plugins: Vec<ActiveDynamicPluginComponent>,
) -> Result<Option<ServerPluginActivation>, CliError> {
    if config.is_none() && dynamic_plugins.is_empty() {
        return Ok(None);
    }
    let mut plugin_config: PluginConfig = config
        .map(serde_json::from_value)
        .transpose()
        .map_err(|error| CliError::Config(format!("invalid plugin config: {error}")))?
        .unwrap_or_default();
    apply_cli_resource_metrics_scope_default(&mut plugin_config);
    if let Some(error) = register_and_validate_plugin_components(&plugin_config)
        .into_iter()
        .next()
    {
        return Err(CliError::Config(error.to_string()));
    }
    if dynamic_plugins.is_empty() {
        let host = nemo_relay_plugin_host::initialize_exact(plugin_config)
            .await
            .map_err(|error| CliError::Config(format!("plugin activation failed: {error}")))?;
        return Ok(Some(ServerPluginActivation {
            host,
            worker_health: RequiredWorkerHealth::default(),
            _snapshots: Vec::new(),
        }));
    }
    let required_workers = dynamic_plugins
        .iter()
        .filter(|plugin| plugin.startup_class == DynamicPluginStartupClass::Required)
        .map(|plugin| plugin.plugin_id.clone())
        .collect::<std::collections::HashSet<_>>();
    let mut snapshots = Vec::new();
    let mut worker_snapshots = std::collections::HashMap::new();
    let specs = dynamic_plugins
        .into_iter()
        .map(|plugin| {
            if let Some(snapshot) = plugin.activation_snapshot.as_ref() {
                if plugin.kind == nemo_relay_plugin_host::dynamic::DynamicPluginKind::Worker {
                    let snapshot_to_verify = snapshot.clone();
                    let verify: nemo_relay_plugin_host::WorkerSnapshotVerifier =
                        Arc::new(move || {
                            snapshot_to_verify.verify_current().map_err(|error| {
                                nemo_relay_plugin_host::PluginError::InvalidConfig(
                                    error.to_string(),
                                )
                            })
                        });
                    worker_snapshots.insert(
                        plugin.plugin_id.clone(),
                        nemo_relay_plugin_host::VerifiedWorkerSnapshot {
                            verify,
                            worker_path: snapshot.worker_path(),
                        },
                    );
                } else {
                    snapshot.verify_current()?;
                }
            }
            let manifest_ref = plugin
                .activation_snapshot
                .as_ref()
                .map(|snapshot| snapshot.activation_manifest_ref())
                .or(plugin.manifest_ref)
                .ok_or_else(|| {
                    CliError::Config(format!(
                        "dynamic plugin '{}' has no manifest_ref in lifecycle state",
                        plugin.plugin_id
                    ))
                })?;
            let environment_ref = plugin
                .activation_snapshot
                .as_ref()
                .and_then(|snapshot| snapshot.activation_environment_ref())
                .map(ToOwned::to_owned)
                .or(plugin.environment_ref);
            if let Some(snapshot) = plugin.activation_snapshot {
                snapshots.push(snapshot);
            }
            Ok(VerifiedDynamicPluginSpec {
                plugin_id: plugin.plugin_id,
                kind: plugin.kind,
                manifest_ref,
                environment_ref,
                config: plugin.config,
            })
        })
        .collect::<Result<Vec<_>, CliError>>()?;
    let (host, _) = nemo_relay_plugin_host::initialize_with_worker_snapshots(
        plugin_config,
        specs,
        worker_snapshots,
    )
    .await
    .map_err(|error| CliError::Config(format!("plugin activation failed: {error}")))?;
    Ok(Some(ServerPluginActivation {
        worker_health: host.required_worker_health(|id| required_workers.contains(id)),
        host,
        _snapshots: snapshots,
    }))
}

fn apply_cli_resource_metrics_scope_default(config: &mut PluginConfig) {
    for component in &mut config.components {
        if component.kind != "resource_metrics" {
            continue;
        }
        let uses_runtime_default = match component.config.get("measurement_scope") {
            None => true,
            Some(Value::String(scope)) => scope == "runtime_default",
            Some(_) => false,
        };
        if uses_runtime_default {
            component
                .config
                .insert("measurement_scope".into(), Value::String("global".into()));
        }
    }
}

pub(crate) async fn initialize_plugin_host(
    config: Option<Value>,
    dynamic_plugins: Vec<ActiveDynamicPluginComponent>,
) -> Result<Option<ServerPluginActivation>, CliError> {
    activate_server_plugins(config, dynamic_plugins).await
}

// Normalizes a Codex hook payload, applies all resulting events before responding, and returns the
// adapter's pass-through response body so hook delivery stays causally ordered with observability.
async fn codex_hook(
    State(state): State<AppState>,
    mut headers: HeaderMap,
    payload: Result<Json<Value>, JsonRejection>,
) -> Result<Json<Value>, CliError> {
    state.touch();
    let owner = state.authorize_hook_request(&mut headers)?;
    let operational = OperationalContext::take_from_headers(&mut headers);
    let Json(payload) = payload.map_err(|error| {
        hook_payload_rejection(error, state.config.max_hook_payload_bytes, &operational)
    })?;
    let mut outcome = codex::adapt(payload, &headers);
    state.prepare_hook_events(&mut outcome.events)?;
    let operational = outcome
        .events
        .first()
        .map(|event| operational.clone().with_session(event.session_id()))
        .unwrap_or(operational);
    operational::hook_started(&operational, "hook_server");
    if let Err(error) = state
        .sessions
        .apply_authenticated_events(&headers, outcome.events, &owner)
        .await
    {
        operational::hook_failed(&operational, "hook_server", error.log_kind(), true);
        return Err(error);
    }
    operational::hook_completed(&operational, "hook_server", "completed");
    Ok(Json(outcome.response))
}

// Handles Claude Code hooks with the adapter's explicit continuation response. Events
// are committed before the response so Claude lifecycle hooks can close scopes deterministically.
async fn claude_code_hook(
    State(state): State<AppState>,
    mut headers: HeaderMap,
    payload: Result<Json<Value>, JsonRejection>,
) -> Result<Json<Value>, CliError> {
    state.touch();
    let owner = state.authorize_hook_request(&mut headers)?;
    let operational = OperationalContext::take_from_headers(&mut headers);
    let Json(payload) = payload.map_err(|error| {
        hook_payload_rejection(error, state.config.max_hook_payload_bytes, &operational)
    })?;
    let mut outcome = claude_code::adapt(payload, &headers);
    state.prepare_hook_events(&mut outcome.events)?;
    let operational = outcome
        .events
        .first()
        .map(|event| operational.clone().with_session(event.session_id()))
        .unwrap_or(operational);
    operational::hook_started(&operational, "hook_server");
    if let Err(error) = state
        .sessions
        .apply_authenticated_events(&headers, outcome.events, &owner)
        .await
    {
        operational::hook_failed(&operational, "hook_server", error.log_kind(), true);
        return Err(error);
    }
    operational::hook_completed(&operational, "hook_server", "completed");
    Ok(Json(outcome.response))
}

// Handles pi extension hooks. pi has no native hook-config file, so these arrive from a NeMo
// Relay-authored extension rather than from pi itself. Events are committed before the response
// so a conditional-execution guardrail rejection surfaces as HTTP 403 and the extension can turn
// it into pi's `{block, reason}` before the tool runs.
/// Authenticates pi lifecycle hooks and returns their policy verdict and argument rewrites.
async fn pi_hook(
    State(state): State<AppState>,
    mut headers: HeaderMap,
    payload: Result<Json<Value>, JsonRejection>,
) -> Result<Json<Value>, CliError> {
    let owner = state.authorize_hook_request(&mut headers)?;
    state.touch();
    let operational = OperationalContext::take_from_headers(&mut headers);
    let Json(payload) = payload.map_err(|error| {
        hook_payload_rejection(error, state.config.max_hook_payload_bytes, &operational)
    })?;
    let mut outcome = pi::adapt(payload, &headers);
    state.prepare_hook_events(&mut outcome.events)?;
    let operational = outcome
        .events
        .first()
        .map(|event| operational.clone().with_session(event.session_id()))
        .unwrap_or(operational);
    operational::hook_started(&operational, "hook_server");
    let effects = match state
        .sessions
        .apply_authenticated_events_with_effects(&headers, outcome.events, &owner)
        .await
    {
        Ok(effects) => effects,
        Err(error) => {
            operational::hook_failed(&operational, "hook_server", error.log_kind(), true);
            return Err(error);
        }
    };
    // pi is the one agent whose hook response can carry a rewritten payload back: its `tool_call`
    // hook documents in-place mutation of `input`, so the extension can apply what a request
    // intercept produced. Absent a rewrite the body stays `{}`, which is what an allow has always
    // been, so an older extension keeps working unchanged.
    operational::hook_completed(&operational, "hook_server", "completed");
    Ok(Json(pi::response_with_effects(outcome.response, &effects)))
}

fn hook_payload_rejection(
    rejection: JsonRejection,
    limit_bytes: usize,
    operational: &OperationalContext,
) -> CliError {
    if rejection.status() == axum::http::StatusCode::PAYLOAD_TOO_LARGE {
        operational::limit_exceeded(
            operational,
            "hook_server",
            "max_hook_payload_bytes",
            limit_bytes,
        );
    }
    if rejection.status() == axum::http::StatusCode::PAYLOAD_TOO_LARGE {
        return CliError::PayloadTooLarge(rejection.to_string());
    }
    operational::hook_failed(operational, "hook_server", "invalid_payload", true);
    CliError::InvalidPayload(rejection.to_string())
}

#[cfg(test)]
#[path = "../../tests/coverage/shared/server_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../../tests/coverage/shared/diagnostic_transport_tests.rs"]
mod diagnostic_transport_tests;
