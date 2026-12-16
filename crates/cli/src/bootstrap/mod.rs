// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Thin bootstrap coordinator for the existing Relay gateway server.

pub(crate) mod startup_failure;
pub(crate) mod state;

use crate::runtime_diagnostics::{self as diag, Operation};
use nemo_relay_diagnostics::{CliFailureCode, FailureClass, SuccessCode};

use std::env;
use std::ffi::OsString;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::{Command, ExitStatus, Stdio};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use serde::Deserialize;

use crate::configuration::resolve_persistent_server_config;
use crate::error::CliError;
use crate::gateway::client::{
    self as gateway_client, RelayHealth, VerifiedHttpError, VerifiedHttpResponse, loopback_bind,
    probe_with_instance as probe_relay_health_with_instance,
};
use crate::process::detached;
use crate::server::GatewayOverrides;
#[cfg(test)]
pub(crate) use detached::{
    WINDOWS_CREATE_BREAKAWAY_FROM_JOB, WINDOWS_CREATE_NEW_PROCESS_GROUP, WINDOWS_CREATE_NO_WINDOW,
    WINDOWS_JOB_OBJECT_LIMIT_BREAKAWAY_OK, WINDOWS_JOB_OBJECT_LIMIT_SILENT_BREAKAWAY_OK,
    windows_creation_flags as windows_detached_creation_flags,
};
use startup_failure::StartupFailure;
#[cfg(test)]
pub(crate) use state::lock_name as bootstrap_lock_name;
use state::{BOOTSTRAP_STATE_DIR_ENV, state_dir as bootstrap_state_dir};

pub(crate) const DEFAULT_BIND: &str = "127.0.0.1:47632";
pub(crate) const DEFAULT_URL: &str = "http://127.0.0.1:47632";
pub(crate) const HEALTHZ_TIMEOUT: Duration = Duration::from_millis(500);
pub(crate) const BOOTSTRAP_PROTOCOL_VERSION: u64 = 4;
pub(crate) const FOREIGN_LISTENER_REMEDIATION: &str = "stop that service or configure another port";
pub(crate) const INCOMPATIBLE_GATEWAY_REMEDIATION: &str =
    "stop it, wait for idle shutdown, or reinstall the integration with --force";

pub(super) const BOOTSTRAP_LOCK_TIMEOUT: Duration = Duration::from_secs(20);
// A managed gateway resolves its complete persistent configuration after it is
// spawned. Keep this budget aligned with the managed-host startup timeout so
// slow configuration discovery still leaves time to bind and publish readiness.
pub(crate) const BOOTSTRAP_START_TIMEOUT: Duration = Duration::from_secs(20);

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GatewayEndpoint {
    pub(crate) address: SocketAddr,
    pub(crate) url: String,
    pub(crate) instance_id: String,
}

/// An allowlisted operational reason for a gateway bootstrap failure.
///
/// The source diagnostics can contain endpoint and local-environment details, so they remain on
/// stderr. These values identify only the failed gateway lifecycle stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GatewayFailureReason {
    AcquisitionFailed,
    RecoveryFailed,
    RecoveredThenUnhealthy,
}

impl GatewayFailureReason {
    fn as_str(self) -> &'static str {
        match self {
            Self::AcquisitionFailed => "gateway_acquisition_failed",
            Self::RecoveryFailed => "gateway_recovery_failed",
            Self::RecoveredThenUnhealthy => "gateway_recovered_then_unhealthy",
        }
    }
}

#[derive(Debug)]
pub(crate) enum GatewayRecoveryError {
    UnhealthyAfterRecovery,
    Other(String),
}

impl GatewayRecoveryError {
    fn failure_reason(&self) -> GatewayFailureReason {
        match self {
            Self::UnhealthyAfterRecovery => GatewayFailureReason::RecoveredThenUnhealthy,
            Self::Other(_) => GatewayFailureReason::RecoveryFailed,
        }
    }
}

impl std::fmt::Display for GatewayRecoveryError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnhealthyAfterRecovery => formatter
                .write_str("shared Relay gateway became unhealthy after its coordinated restart"),
            Self::Other(message) => formatter.write_str(message),
        }
    }
}

impl From<String> for GatewayRecoveryError {
    fn from(message: String) -> Self {
        Self::Other(message)
    }
}

/// Inputs required to identify and, when absent, start one persistent gateway.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct GatewaySpec {
    bind: SocketAddr,
    launch_args: Vec<OsString>,
    bootstrap_fingerprint: Option<String>,
}

impl GatewaySpec {
    pub(crate) fn new(bind: SocketAddr) -> Self {
        Self {
            bind,
            launch_args: Vec::new(),
            bootstrap_fingerprint: None,
        }
    }

    pub(crate) fn with_launch_args(mut self, args: Vec<OsString>) -> Self {
        self.launch_args = args;
        self
    }

    pub(crate) fn with_fingerprint(mut self, fingerprint: impl Into<String>) -> Self {
        self.bootstrap_fingerprint = Some(fingerprint.into());
        self
    }

    pub(crate) fn bind(&self) -> SocketAddr {
        self.bind
    }

    /// Return the compatible gateway already bound at this endpoint, or start the existing server
    /// under a per-user lock and wait for authenticated readiness.
    pub(crate) fn acquire(&self) -> Result<GatewayEndpoint, String> {
        match acquire_gateway(self)
            .inspect(|_| diag::success(Operation::Acquire, SuccessCode::CliAcquired))
            .inspect_err(|_| {
                diag::failure(
                    Operation::Acquire,
                    CliFailureCode::Acquire,
                    FailureClass::Unknown,
                )
            }) {
            Ok(endpoint) => Ok(endpoint),
            Err(error) => {
                log::error!(
                    target: "nemo_relay.bootstrap",
                    event = "gateway_acquisition_failed",
                    bind = self.bind.to_string().as_str(),
                    failure_kind = bootstrap_failure_kind(&error),
                    failure_reason = GatewayFailureReason::AcquisitionFailed.as_str();
                    "Gateway acquisition failed"
                );
                Err(error)
            }
        }
    }

    pub(crate) fn recover(
        &self,
        expected_instance: &str,
    ) -> Result<GatewayEndpoint, GatewayRecoveryError> {
        log::warn!(
            target: "nemo_relay.bootstrap",
            event = "gateway_recovery_started",
            instance_id = expected_instance;
            "Gateway recovery started"
        );
        match recover_gateway(self, expected_instance)
            .inspect(|_| diag::success(Operation::Acquire, SuccessCode::CliAcquired))
            .inspect_err(|_| {
                diag::failure(
                    Operation::Acquire,
                    CliFailureCode::Acquire,
                    FailureClass::Unknown,
                )
            }) {
            Ok(endpoint) => {
                log::info!(
                    target: "nemo_relay.bootstrap",
                    event = "gateway_recovered",
                    previous_instance_id = expected_instance,
                    instance_id = endpoint.instance_id.as_str();
                    "Gateway recovery completed"
                );
                Ok(endpoint)
            }
            Err(error) => {
                log::error!(
                    target: "nemo_relay.bootstrap",
                    event = "gateway_recovery_failed",
                    instance_id = expected_instance,
                    failure_kind = recovery_failure_kind(&error),
                    failure_reason = error.failure_reason().as_str();
                    "Gateway recovery failed"
                );
                Err(error)
            }
        }
    }

    pub(crate) fn healthy_instance(&self, url: &str) -> Option<String> {
        gateway_client::compatible_instance_id(url, self.bootstrap_fingerprint.as_deref())
    }

    pub(crate) fn post_verified(
        &self,
        url: &str,
        path: &str,
        headers: &[(String, String)],
        body: &[u8],
        timeout: Duration,
        max_response_bytes: usize,
    ) -> Result<VerifiedHttpResponse, VerifiedHttpError> {
        let Some(fingerprint) = self.bootstrap_fingerprint.as_deref() else {
            return Err(VerifiedHttpError::missing_fingerprint());
        };
        gateway_client::post_verified(
            url,
            fingerprint,
            path,
            headers,
            body,
            timeout,
            max_response_bytes,
        )
    }

    pub(crate) fn post_verified_preflight(
        &self,
        url: &str,
        path: &str,
        headers: &[(String, String)],
        body: &[u8],
        deadline: Instant,
        max_response_bytes: usize,
    ) -> Result<VerifiedHttpResponse, VerifiedHttpError> {
        let Some(fingerprint) = self.bootstrap_fingerprint.as_deref() else {
            return Err(VerifiedHttpError::missing_fingerprint());
        };
        gateway_client::post_verified_preflight(
            url,
            fingerprint,
            path,
            headers,
            body,
            deadline,
            max_response_bytes,
        )
    }
}

fn acquire_gateway(spec: &GatewaySpec) -> Result<GatewayEndpoint, String> {
    if !spec.bind.ip().is_loopback() {
        return Err(format!(
            "plugin gateways require a loopback bind address, got {}",
            spec.bind
        ));
    }
    let url = format!("http://{}", spec.bind);
    if spec.bind.port() != 0 {
        match probe_relay_health_with_instance(&url, spec.bootstrap_fingerprint.as_deref()) {
            (RelayHealth::Compatible, instance_id) => {
                return compatible_endpoint(spec.bind, url, instance_id);
            }
            // A gateway may already be binding while another MCP process owns the
            // startup lock. Serialize before deciding whether either state is a
            // genuine conflict or a verified version mismatch that can be replaced.
            (RelayHealth::Incompatible | RelayHealth::Foreign | RelayHealth::Unavailable, _) => {}
        }
    }

    let state = bootstrap_state_dir()?;
    state::create_private_dir(&state)?;
    let _startup_lock = state::lock_endpoint(&state, &url)?;
    if spec.bind.port() == 0 {
        return start_gateway(spec, &state);
    }
    match probe_relay_health_with_instance(&url, spec.bootstrap_fingerprint.as_deref()) {
        (RelayHealth::Compatible, instance_id) => compatible_endpoint(spec.bind, url, instance_id),
        (RelayHealth::Incompatible, _) => {
            if state::stop_version_mismatched_owned_gateway_locked(&state, &url)? {
                start_gateway(spec, &state)
            } else {
                Err(incompatible_relay_error(&url))
            }
        }
        (RelayHealth::Foreign, _) => {
            if state::stop_unhealthy_owned_gateway_locked(&state, &url)? {
                start_gateway(spec, &state)
            } else {
                Err(foreign_listener_error(&url))
            }
        }
        (RelayHealth::Unavailable, _) => {
            state::stop_unhealthy_owned_gateway_locked(&state, &url)?;
            start_gateway(spec, &state)
        }
    }
}

fn recover_gateway(
    spec: &GatewaySpec,
    expected_instance: &str,
) -> Result<GatewayEndpoint, GatewayRecoveryError> {
    let requested_url = format!("http://{}", spec.bind);
    let state = bootstrap_state_dir()?;
    state::create_private_dir(&state)?;
    let _startup_lock = state::lock_endpoint(&state, &requested_url)?;

    if spec.bind.port() != 0 {
        match probe_relay_health_with_instance(
            &requested_url,
            spec.bootstrap_fingerprint.as_deref(),
        ) {
            (RelayHealth::Compatible, instance_id) => {
                return Ok(compatible_endpoint(spec.bind, requested_url, instance_id)?);
            }
            (RelayHealth::Incompatible, _) => {
                return Err(incompatible_relay_error(&requested_url).into());
            }
            (RelayHealth::Foreign, _) => {
                if !state::stop_unhealthy_owned_gateway_locked(&state, &requested_url)? {
                    return Err(foreign_listener_error(&requested_url).into());
                }
            }
            (RelayHealth::Unavailable, _) => {
                state::stop_unhealthy_owned_gateway_locked(&state, &requested_url)?;
            }
        }
    }

    if let Some(previous) = state::read_recovery(&state, &requested_url)?
        && previous.from_instance == expected_instance
    {
        if !previous.endpoint_url.is_empty()
            && !previous.to_instance.is_empty()
            && spec.healthy_instance(&previous.endpoint_url).as_deref()
                == Some(previous.to_instance.as_str())
        {
            let address = loopback_bind(&previous.endpoint_url)?;
            return Ok(compatible_endpoint(
                address,
                previous.endpoint_url,
                Some(previous.to_instance),
            )?);
        }
        return Err(GatewayRecoveryError::UnhealthyAfterRecovery);
    }

    // Record the attempt while holding the startup lock. If the replacement
    // dies before readiness, another overlapping MCP must not start a second
    // replacement.
    state::write_recovery(
        &state,
        &requested_url,
        &state::RecoveryRecord {
            from_instance: expected_instance.into(),
            endpoint_url: String::new(),
            to_instance: String::new(),
        },
    )?;
    let endpoint = start_gateway(spec, &state)?;
    state::write_recovery(
        &state,
        &requested_url,
        &state::RecoveryRecord {
            from_instance: expected_instance.into(),
            endpoint_url: endpoint.url.clone(),
            to_instance: endpoint.instance_id.clone(),
        },
    )?;
    Ok(endpoint)
}

fn compatible_endpoint(
    address: SocketAddr,
    url: String,
    instance_id: Option<String>,
) -> Result<GatewayEndpoint, String> {
    let instance_id = instance_id.ok_or_else(|| foreign_listener_error(&url))?;
    log::info!(
        target: "nemo_relay.bootstrap",
        event = "gateway_reused",
        instance_id = instance_id.as_str(),
        address = address.to_string().as_str();
        "An existing gateway was reused"
    );
    Ok(GatewayEndpoint {
        address,
        url,
        instance_id,
    })
}

fn foreign_listener_error(url: &str) -> String {
    log::error!(
        target: "nemo_relay.bootstrap",
        event = "gateway_port_conflict",
        endpoint = url,
        observed_health = "unverified_listener",
        remediation = "stop_listener_or_configure_another_port";
        "Gateway endpoint is occupied by an unverified listener"
    );
    foreign_listener_message(url, None)
}

pub(crate) fn foreign_listener_message(url: &str, pid: Option<u32>) -> String {
    let owner = pid.map_or_else(String::new, |pid| format!(" (PID {pid})"));
    format!(
        "{url} is occupied by a service{owner} that is not a compatible NeMo Relay gateway; {FOREIGN_LISTENER_REMEDIATION}"
    )
}

fn incompatible_relay_error(url: &str) -> String {
    log::error!(
        target: "nemo_relay.bootstrap",
        event = "gateway_port_conflict",
        endpoint = url,
        observed_health = "incompatible_relay",
        remediation = "stop_gateway_wait_for_idle_shutdown_or_reinstall_with_force";
        "Gateway endpoint is occupied by an incompatible NeMo Relay gateway"
    );
    incompatible_relay_message(url)
}

pub(crate) fn incompatible_relay_message(url: &str) -> String {
    format!(
        "{url} is occupied by NeMo Relay with a different version or persistent configuration; {INCOMPATIBLE_GATEWAY_REMEDIATION}"
    )
}

fn bootstrap_failure_kind(error: &str) -> &'static str {
    if error.contains("not a compatible NeMo Relay gateway") {
        "foreign_listener"
    } else if error.contains("different version or persistent configuration") {
        "incompatible_gateway"
    } else if error.contains("became unhealthy") {
        "unhealthy_gateway"
    } else if error.contains("did not become ready") {
        "gateway_readiness_timeout"
    } else {
        "bootstrap_failure"
    }
}

fn recovery_failure_kind(error: &GatewayRecoveryError) -> &'static str {
    match error {
        GatewayRecoveryError::UnhealthyAfterRecovery => "unhealthy_gateway",
        GatewayRecoveryError::Other(error) => bootstrap_failure_kind(error),
    }
}

#[derive(Debug)]
struct GatewayStartError {
    message: String,
    failure: StartupFailure,
}

impl GatewayStartError {
    fn record(self, starting: state::StartupLock) -> String {
        match startup_failure::record(starting, &self.failure) {
            Ok(()) => self.message,
            Err(record_error) => format!("{}; {record_error}", self.message),
        }
    }
}

impl From<String> for GatewayStartError {
    fn from(message: String) -> Self {
        Self {
            failure: StartupFailure::gateway(&message),
            message,
        }
    }
}

fn start_gateway(spec: &GatewaySpec, state: &Path) -> Result<GatewayEndpoint, String> {
    let starting = state::mark_starting(state, spec.bind)?;
    launch_gateway(spec, state).map_err(|error| error.record(starting))
}

fn launch_gateway(spec: &GatewaySpec, state: &Path) -> Result<GatewayEndpoint, GatewayStartError> {
    log::info!(
        target: "nemo_relay.bootstrap",
        event = "gateway_spawn_started",
        bind = spec.bind.to_string().as_str();
        "Gateway process spawn started"
    );
    let relay = relay_binary()?;
    let ready_path = state.join(format!(
        "gateway-{}-{}.ready.json",
        std::process::id(),
        uuid::Uuid::now_v7()
    ));
    let _ = fs::remove_file(&ready_path);
    let _ = fs::remove_file(startup_failure::report_path(&ready_path));
    let shutdown_token = uuid::Uuid::now_v7().to_string();
    let mut command = Command::new(relay);
    command
        .arg("--bind")
        .arg(spec.bind.to_string())
        .arg("--ready-file")
        .arg(&ready_path)
        .args(&spec.launch_args)
        .env(
            crate::configuration::PLUGIN_IDLE_TIMEOUT_ENV,
            plugin_idle_timeout()?.as_secs().to_string(),
        )
        .env(
            crate::configuration::BOOTSTRAP_FINGERPRINT_ENV,
            spec.bootstrap_fingerprint.as_deref().unwrap_or_default(),
        )
        .env(BOOTSTRAP_STATE_DIR_ENV, state)
        .env(state::BOOTSTRAP_SHUTDOWN_TOKEN_ENV, &shutdown_token)
        .env_remove(crate::installation::generation::GENERATION_FILE_ENV)
        .env_remove(crate::installation::generation::GENERATION_TOKEN_ENV)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::null());
    detached::configure_detached(&mut command);
    let child = detached::spawn_detached(&mut command)
        .map_err(|error| format!("failed to spawn nemo-relay gateway: {error}"))?;
    let child = ArmedChild::new(child);
    let deadline = Instant::now() + BOOTSTRAP_START_TIMEOUT;
    log::warn!(
        target: "nemo_relay.bootstrap",
        event = "gateway_readiness_pending";
        "Waiting for the spawned gateway to become ready"
    );
    wait_until_ready(
        spec,
        &ready_path,
        deadline,
        child,
        ArmedChild::try_wait,
        |child| hand_off_to_reaper(child.disarm()),
    )
}

fn wait_until_ready<C>(
    spec: &GatewaySpec,
    ready_path: &Path,
    deadline: Instant,
    mut child: C,
    mut try_wait: impl FnMut(&mut C) -> std::io::Result<Option<ExitStatus>>,
    hand_off: impl FnOnce(C) -> Result<(), String>,
) -> Result<GatewayEndpoint, GatewayStartError> {
    let mut attempts = 0_u64;
    while Instant::now() < deadline {
        attempts += 1;
        if let Some(endpoint) = read_ready_file(ready_path)?
            && (endpoint.address == spec.bind
                || (spec.bind.port() == 0 && endpoint.address.ip() == spec.bind.ip()))
            && spec.healthy_instance(&endpoint.url).as_deref()
                == Some(endpoint.instance_id.as_str())
        {
            if let Err(error) = hand_off(child) {
                let _ = fs::remove_file(ready_path);
                return Err(error.into());
            }
            let _ = fs::remove_file(ready_path);
            log::info!(
                target: "nemo_relay.bootstrap",
                event = "gateway_ready",
                instance_id = endpoint.instance_id.as_str(),
                attempt_count = attempts;
                "Spawned gateway became ready"
            );
            return Ok(endpoint);
        }
        match try_wait(&mut child) {
            Ok(Some(status)) => {
                let _ = fs::remove_file(ready_path);
                let exited = format!(
                    "nemo-relay gateway exited before becoming ready at http://{}: {status}",
                    spec.bind
                );
                return Err(match startup_failure::take_report(ready_path) {
                    Ok(Some(failure)) => GatewayStartError {
                        message: format!("{exited}; gateway error: {failure}"),
                        failure,
                    },
                    Ok(None) => exited.into(),
                    Err(error) => format!("{exited}; {error}").into(),
                });
            }
            Ok(None) => {}
            Err(error) => {
                let _ = fs::remove_file(ready_path);
                return Err(
                    format!("failed to inspect nemo-relay gateway process: {error}").into(),
                );
            }
        }
        thread::sleep(Duration::from_millis(50));
    }
    let _ = fs::remove_file(ready_path);
    Err(format!(
        "nemo-relay gateway did not become ready at http://{}",
        spec.bind
    )
    .into())
}

fn hand_off_to_reaper(child: detached::DetachedChild) -> Result<(), String> {
    hand_off_to_reaper_with(
        child,
        |slot| {
            thread::Builder::new()
                .name("nemo-relay-gateway-wait".into())
                .spawn(move || {
                    let mut slot = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
                    if let Some(mut child) = slot.take() {
                        let _ = child.wait();
                    }
                })
                .map(|_| ())
        },
        detached::terminate_tree,
    )
}

fn hand_off_to_reaper_with<T>(
    child: T,
    spawn: impl FnOnce(Arc<Mutex<Option<T>>>) -> std::io::Result<()>,
    terminate: impl FnOnce(&mut T),
) -> Result<(), String> {
    let slot = Arc::new(Mutex::new(Some(child)));
    if let Err(error) = spawn(Arc::clone(&slot)) {
        let mut slot = slot.lock().unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(mut child) = slot.take() {
            terminate(&mut child);
        }
        return Err(format!("failed to start gateway reaper thread: {error}"));
    }
    log::info!(
        target: "nemo_relay.bootstrap",
        event = "gateway_reaper_handoff";
        "Gateway process ownership was handed to the reaper"
    );
    Ok(())
}

struct ArmedChild(Option<detached::DetachedChild>);

impl ArmedChild {
    fn new(child: detached::DetachedChild) -> Self {
        Self(Some(child))
    }

    fn try_wait(&mut self) -> std::io::Result<Option<ExitStatus>> {
        self.0
            .as_mut()
            .expect("armed gateway child is present")
            .try_wait()
    }

    fn disarm(mut self) -> detached::DetachedChild {
        self.0.take().expect("armed gateway child is present")
    }
}

impl Drop for ArmedChild {
    fn drop(&mut self) {
        if let Some(mut child) = self.0.take() {
            detached::terminate_tree(&mut child);
        }
    }
}

#[derive(Deserialize)]
struct ReadyRecord {
    service: String,
    version: String,
    bootstrap_protocol: u64,
    address: SocketAddr,
    instance_id: String,
}

fn read_ready_file(path: &Path) -> Result<Option<GatewayEndpoint>, String> {
    let bytes = match fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(format!(
                "failed to read gateway readiness {}: {error}",
                path.display()
            ));
        }
    };
    let record = serde_json::from_slice::<ReadyRecord>(&bytes).map_err(|error| {
        format!(
            "failed to parse gateway readiness {}: {error}",
            path.display()
        )
    })?;
    if record.service != "nemo-relay"
        || record.version != env!("CARGO_PKG_VERSION")
        || record.bootstrap_protocol != BOOTSTRAP_PROTOCOL_VERSION
        || record.instance_id.is_empty()
    {
        return Err(format!(
            "gateway readiness {} has an incompatible identity",
            path.display()
        ));
    }
    Ok(Some(GatewayEndpoint {
        address: record.address,
        url: format!("http://{}", record.address),
        instance_id: record.instance_id,
    }))
}

pub(crate) struct HookGatewaySettings {
    bind: SocketAddr,
    config: crate::configuration::ResolvedConfig,
}

impl HookGatewaySettings {
    pub(crate) fn payload_limit(&self) -> usize {
        self.config.gateway.max_hook_payload_bytes
    }

    pub(crate) fn gateway(&self, deadline: Instant) -> Result<GatewaySpec, CliError> {
        let fingerprint =
            crate::configuration::persistent_gateway_fingerprint(&self.config, Some(deadline))?;
        Ok(GatewaySpec::new(self.bind).with_fingerprint(fingerprint))
    }
}

pub(crate) fn resolve_hook_gateway(bind: SocketAddr) -> Result<HookGatewaySettings, CliError> {
    let config = crate::configuration::persistent_server_settings(&GatewayOverrides {
        bind: Some(bind),
        ..Default::default()
    })?;
    Ok(HookGatewaySettings { bind, config })
}

pub(crate) fn resolve_plugin_gateway(
    server_args: &GatewayOverrides,
    bind: SocketAddr,
) -> Result<GatewaySpec, CliError> {
    let mut persistent_args = server_args.clone();
    persistent_args.bind = Some(bind);
    let resolved = resolve_persistent_server_config(&persistent_args)?;
    let bootstrap_fingerprint = resolved
        .bootstrap_fingerprint
        .expect("persistent gateway resolution sets a bootstrap fingerprint");
    let launch_args = [
        ("--openai-base-url", resolved.gateway.openai_base_url),
        ("--anthropic-base-url", resolved.gateway.anthropic_base_url),
        ("--gemini-base-url", resolved.gateway.gemini_base_url),
        (
            "--max-hook-payload-bytes",
            resolved.gateway.max_hook_payload_bytes.to_string(),
        ),
        (
            "--max-passthrough-body-bytes",
            resolved.gateway.max_passthrough_body_bytes.to_string(),
        ),
    ]
    .into_iter()
    .flat_map(|(flag, value)| [OsString::from(flag), OsString::from(value)])
    .collect();
    Ok(GatewaySpec::new(bind)
        .with_launch_args(launch_args)
        .with_fingerprint(bootstrap_fingerprint))
}

pub(super) fn relay_binary() -> Result<PathBuf, String> {
    if let Ok(path) = env::var("NEMO_RELAY_PLUGIN_BINARY") {
        let path = PathBuf::from(path);
        if path.exists() {
            return Ok(path);
        }
        return Err(format!(
            "NEMO_RELAY_PLUGIN_BINARY does not exist: {}",
            path.display()
        ));
    }
    current_exe()
}

pub(crate) fn current_exe() -> Result<PathBuf, String> {
    env::current_exe().map_err(|error| format!("failed to resolve current executable: {error}"))
}

pub(crate) fn plugin_idle_timeout() -> Result<Duration, String> {
    let raw =
        env::var(crate::configuration::PLUGIN_IDLE_TIMEOUT_ENV).unwrap_or_else(|_| "300".into());
    let seconds = raw.parse::<u64>().map_err(|error| {
        format!(
            "{} must be a positive integer: {error}",
            crate::configuration::PLUGIN_IDLE_TIMEOUT_ENV
        )
    })?;
    if seconds == 0 {
        return Err(format!(
            "{} must be greater than 0",
            crate::configuration::PLUGIN_IDLE_TIMEOUT_ENV
        ));
    }
    Ok(Duration::from_secs(seconds))
}

/// Returns the persistent MCP gateway heartbeat interval.
pub(crate) fn plugin_heartbeat_interval() -> Result<Duration, String> {
    let idle_timeout = plugin_idle_timeout()?;
    let Ok(raw) = env::var(crate::configuration::PLUGIN_HEARTBEAT_INTERVAL_ENV) else {
        return Ok((idle_timeout / 3).clamp(Duration::from_millis(100), Duration::from_secs(3)));
    };
    let seconds = raw.parse::<u64>().map_err(|error| {
        format!(
            "{} must be a positive integer: {error}",
            crate::configuration::PLUGIN_HEARTBEAT_INTERVAL_ENV
        )
    })?;
    if seconds == 0 {
        return Err(format!(
            "{} must be greater than 0",
            crate::configuration::PLUGIN_HEARTBEAT_INTERVAL_ENV
        ));
    }
    let heartbeat_interval = Duration::from_secs(seconds);
    if heartbeat_interval >= idle_timeout {
        return Err(format!(
            "{} must be shorter than {}",
            crate::configuration::PLUGIN_HEARTBEAT_INTERVAL_ENV,
            crate::configuration::PLUGIN_IDLE_TIMEOUT_ENV
        ));
    }
    Ok(heartbeat_interval)
}

#[cfg(test)]
#[path = "../../tests/coverage/shared/bootstrap_tests.rs"]
mod tests;
