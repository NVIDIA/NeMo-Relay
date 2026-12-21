// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Broker-attached MCP stdio process. It advertises no MCP tools.

use std::net::{IpAddr, Ipv4Addr, SocketAddr};
use std::process::Stdio;
use std::time::Duration;

use super::common::socket::{Client, Command as ControlCommand, Event};
use tokio::io::AsyncWriteExt;
use tokio::net::UdpSocket;
use tokio::process::{Child, Command};

use super::common::address::{daemon_url, explicit_daemon_origin};
use super::common::client::{begin_handshake, control_client};
use super::common::client_token::resolve_route_credential;
use super::common::control::{
    ActivationFailedPayload, McpRegisterRequest, McpRegisterResponse, ReleasePayload,
    SessionRequest, WorkerActivationFailureReason, WorkerBootstrap, WorkerExitedPayload,
    WorkerNetworkHint, WorkerNetworkHintProof,
};
use super::common::identity::MachineIdentity;
use super::common::protocol::{BrokerDirective, ComponentRole, ReusedWorker, SensitiveString};
use super::common::state::{ROUTE_TOKEN_ENV, RouteCredential, load_or_create_machine_identity};
use crate::error::CliError;
use crate::process::exit_watch::ProcessExitWatch;

// Includes the full two-minute legal drain plus reconciliation margin before a replacement
// activation is issued.
const ACTIVATION_WAIT_MAX: Duration = Duration::from_secs(150);
const ACTIVATION_CLEANUP_GRACE: Duration = Duration::from_secs(5);
#[cfg(unix)]
const WORKER_EXIT_POLL_INTERVAL: Duration = Duration::from_millis(20);
const WORKER_ADVERTISE_ENV: &str = "NEMO_RELAY_WORKER_ADVERTISE_ADDRESS";
const WORKER_PORT_ENV: &str = "NEMO_RELAY_WORKER_PORT";

#[derive(Debug, Clone)]
pub(crate) struct Options {
    pub(crate) daemon_address: String,
}

struct McpSession {
    client: Client,
    daemon_origin: String,
    route_credential: RouteCredential,
    identity: MachineIdentity,
    session_id: String,
    session_token: SensitiveString,
    sequence: u64,
    publication_cleanup: bool,
    idle_retention: bool,
    retained_activation_id: Option<String>,
    /// The daemon accepts `WorkerExited`; older daemons would drop the control connection.
    worker_exit_report: bool,
    /// The published worker this MCP launched, kept so its exit can be reported at once.
    watched_worker: Option<(String, ActivationChild)>,
    /// The published worker another MCP launched, watched for the same reason.
    reused_worker: Option<(String, ProcessExitWatch)>,
}

struct Registration {
    directive: BrokerDirective,
    session_token: SensitiveString,
    publication_cleanup: bool,
    idle_retention: bool,
    worker_exit_report: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Shutdown {
    Running,
    Normal,
    Failed,
}

pub(crate) async fn run(options: Options) -> Result<(), CliError> {
    let daemon_origin = explicit_daemon_origin(&options.daemon_address)?;
    let Some(resolved) = resolve_route_credential() else {
        return serve_without_route(PassThroughReason::MissingCredential).await;
    };
    log::debug!(
        target: "nemo_relay.daemon.mcp",
        event = "route_credential_resolved",
        source = resolved.source.as_str();
        "Resolved the managed route credential"
    );
    let route_credential = resolved.credential;
    let client = control_client()?;
    let identity = load_or_create_machine_identity()?;
    let session_id = uuid::Uuid::now_v7().to_string();
    let registration = match register(
        &client,
        &daemon_origin,
        &route_credential,
        &identity,
        &session_id,
    )
    .await
    {
        Ok(registration) => registration,
        Err(CliError::RouteCredentialRejected(_)) => {
            drop(client);
            return serve_without_route(PassThroughReason::CredentialRejected).await;
        }
        Err(error) => return Err(error),
    };
    let mut lease = McpSession {
        client,
        daemon_origin,
        route_credential,
        identity,
        session_id,
        session_token: registration.session_token,
        sequence: 0,
        publication_cleanup: registration.publication_cleanup,
        idle_retention: registration.idle_retention,
        retained_activation_id: None,
        worker_exit_report: registration.worker_exit_report,
        watched_worker: None,
        reused_worker: None,
    };
    let initial = registration.directive;
    if !lease.publication_cleanup {
        // Older daemons cannot arbitrate shutdown racing readiness publication.
        make_route_ready(&mut lease, initial.clone()).await?;
    }

    log::info!(
        target: "nemo_relay.daemon.mcp",
        event = "daemon_mcp_ready";
        "Broker reference acquired; MCP protocol is ready"
    );
    let (shutdown, stop) = tokio::sync::watch::channel(Shutdown::Running);
    let mut control = tokio::spawn(async move {
        let result = maintain_session(&mut lease, initial, stop).await;
        release(&mut lease).await;
        result
    });
    let protocol = crate::mcp::serve_daemon_stdio();
    tokio::pin!(protocol);
    tokio::select! {
        result = &mut protocol => {
            let _ = shutdown.send(if result.is_ok() { Shutdown::Normal } else { Shutdown::Failed });
            // Cooperative shutdown lets the broker arbitrate publication before child cleanup.
            control.await.map_err(|error| CliError::Launch(format!("MCP control task failed: {error}")))??;
            result
        }
        result = &mut control => {
            let result = result.map_err(|error| CliError::Launch(format!("MCP control task failed: {error}")))?;
            match control_end(result) {
                ControlEnd::ServeWithoutRoute => {
                    // A rejected re-registration (for example after a daemon restart) must not take
                    // down an MCP server the host requires; keep serving it without a route.
                    log_pass_through(PassThroughReason::CredentialRejectedOnReregistration);
                    protocol.await
                }
                ControlEnd::Finish(result) => result,
            }
        }
    }
}

/// What `run` does when the control task ends before the MCP protocol does.
#[derive(Debug)]
enum ControlEnd {
    /// The daemon definitively rejected the credential; keep serving MCP without a route.
    ServeWithoutRoute,
    /// Return the control task's result, as before.
    Finish(Result<(), CliError>),
}

fn control_end(result: Result<(), CliError>) -> ControlEnd {
    match result {
        Err(CliError::RouteCredentialRejected(_)) => ControlEnd::ServeWithoutRoute,
        other => ControlEnd::Finish(other),
    }
}

/// Why `daemon mcp` serves without a daemon route.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PassThroughReason {
    /// No credential resolved from the environment or the token file.
    MissingCredential,
    /// The daemon definitively rejected the credential at registration.
    CredentialRejected,
    /// The daemon definitively rejected the credential when a running MCP registered again.
    CredentialRejectedOnReregistration,
}

/// Serves the MCP protocol without registering a route when no usable credential is available.
///
/// Hosts can mark this server as required, so it must stay up. With no registered route the
/// daemon treats this user's requests as pass-through, matching `BrokerDirective::UsePassThrough`
/// where no worker is ever launched.
async fn serve_without_route(reason: PassThroughReason) -> Result<(), CliError> {
    log_pass_through(reason);
    crate::mcp::serve_daemon_stdio().await
}

fn log_pass_through(reason: PassThroughReason) {
    match reason {
        PassThroughReason::MissingCredential => log::warn!(
            target: "nemo_relay.daemon.mcp",
            event = "daemon_mcp_pass_through",
            route_mode = "pass_through",
            reason = "missing_credential";
            "No NeMo Relay client credential is available; serving MCP without a daemon route"
        ),
        PassThroughReason::CredentialRejected => log::warn!(
            target: "nemo_relay.daemon.mcp",
            event = "daemon_mcp_pass_through",
            route_mode = "pass_through",
            reason = "credential_rejected";
            "The daemon rejected the NeMo Relay client credential; serving MCP without a daemon route"
        ),
        PassThroughReason::CredentialRejectedOnReregistration => log::warn!(
            target: "nemo_relay.daemon.mcp",
            event = "daemon_mcp_pass_through",
            route_mode = "pass_through",
            reason = "credential_rejected",
            phase = "reregistration";
            "The daemon rejected the NeMo Relay client credential when MCP registered again; continuing to serve MCP without a daemon route"
        ),
    }
}

async fn register(
    client: &Client,
    daemon_origin: &str,
    credential: &RouteCredential,
    identity: &MachineIdentity,
    session_id: &str,
) -> Result<Registration, CliError> {
    super::common::socket::retry(|| {
        register_once(client, daemon_origin, credential, identity, session_id)
    })
    .await
}

async fn register_once(
    client: &Client,
    daemon_origin: &str,
    credential: &RouteCredential,
    identity: &MachineIdentity,
    session_id: &str,
) -> Result<Registration, CliError> {
    let handshake = begin_handshake(
        client,
        daemon_origin,
        ComponentRole::Mcp,
        identity,
        session_id,
        Some(credential.digest()),
    )
    .await?;
    let worker_network = worker_network_hint(daemon_origin).await?;
    let worker_network = WorkerNetworkHintProof::sign(
        worker_network,
        &handshake.proof.transcript.daemon_target,
        session_id,
        &handshake.proof.transcript.challenge_id,
        &identity.fingerprint(),
        identity,
    )?;
    let response: McpRegisterResponse = client
        .request(ControlCommand::RegisterMcp {
            request: McpRegisterRequest {
                proof: handshake.proof.clone(),
                worker_network,
            },
            credential: SensitiveString::new(credential.expose())
                .map_err(|error| CliError::Launch(error.to_string()))?,
        })
        .await?;
    handshake.authenticate_daemon(&response.daemon_proof)?;
    Ok(Registration {
        directive: response.directive,
        session_token: response.session_token,
        publication_cleanup: handshake
            .proof
            .transcript
            .responder
            .capabilities
            .contains(super::common::control::ACTIVATION_CANCEL_CAPABILITY),
        idle_retention: handshake
            .proof
            .transcript
            .responder
            .capabilities
            .contains(super::common::control::WORKER_IDLE_RETENTION_CAPABILITY),
        worker_exit_report: handshake
            .proof
            .transcript
            .responder
            .capabilities
            .contains(super::common::control::WORKER_EXIT_REPORT_CAPABILITY),
    })
}

async fn worker_network_hint(daemon_origin: &str) -> Result<WorkerNetworkHint, CliError> {
    let advertised_override = optional_environment(WORKER_ADVERTISE_ENV)?;
    let port_override = optional_environment(WORKER_PORT_ENV)?;
    let (advertised_override, port) =
        parse_worker_network_overrides(advertised_override.as_deref(), port_override.as_deref())?;
    let daemon = daemon_url(daemon_origin)?;
    let daemon_addresses = tokio::net::lookup_host((
        daemon
            .host_str()
            .ok_or_else(|| CliError::Config("daemon address is missing a host".into()))?,
        daemon
            .port_or_known_default()
            .ok_or_else(|| CliError::Config("daemon address is missing a port".into()))?,
    ))
    .await
    .map_err(|error| CliError::Launch(format!("failed to resolve daemon IPv4 route: {error}")))?
    .filter_map(|address| match address {
        SocketAddr::V4(address) => Some(address),
        SocketAddr::V6(_) => None,
    })
    .collect::<Vec<_>>();
    let daemon_address = daemon_addresses
        .iter()
        .copied()
        .find(|address| !address.ip().is_loopback())
        .or_else(|| daemon_addresses.first().copied())
        .ok_or_else(|| {
            CliError::Config(
                "daemon target has no IPv4 route; daemon workers support IPv4 networking only"
                    .into(),
            )
        })?;
    let advertised_host = match advertised_override {
        Some(address) => address,
        None if daemon_address.ip().is_loopback() => Ipv4Addr::LOCALHOST.to_string(),
        None => {
            let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).await?;
            socket.connect(daemon_address).await?;
            match socket.local_addr()?.ip() {
                IpAddr::V4(address) if !address.is_unspecified() => address.to_string(),
                _ => {
                    return Err(CliError::Launch(
                        "failed to determine a concrete local IPv4 route to the daemon".into(),
                    ));
                }
            }
        }
    };
    let advertised_is_loopback = advertised_host.eq_ignore_ascii_case("localhost")
        || advertised_host
            .parse::<Ipv4Addr>()
            .is_ok_and(|address| address.is_loopback());
    if !daemon_address.ip().is_loopback() && advertised_is_loopback {
        return Err(CliError::Config(format!(
            "{WORKER_ADVERTISE_ENV} cannot be loopback for a remote daemon"
        )));
    }
    WorkerNetworkHint::new(advertised_host, port)
}

fn parse_worker_network_overrides(
    advertised: Option<&str>,
    port: Option<&str>,
) -> Result<(Option<String>, Option<u16>), CliError> {
    let advertised = advertised
        .map(str::trim)
        .map(|value| {
            WorkerNetworkHint::new(value, None)
                .map(|hint| hint.advertised_host)
                .map_err(|_| {
                    CliError::Config(format!(
                        "{WORKER_ADVERTISE_ENV} must be a concrete hostname or IPv4 address"
                    ))
                })
        })
        .transpose()?;
    let port = port
        .map(str::trim)
        .map(|value| {
            value
                .parse::<u16>()
                .ok()
                .filter(|port| *port != 0)
                .ok_or_else(|| {
                    CliError::Config(format!(
                        "{WORKER_PORT_ENV} must be an integer between 1 and 65535"
                    ))
                })
        })
        .transpose()?;
    Ok((advertised, port))
}

fn optional_environment(name: &str) -> Result<Option<String>, CliError> {
    std::env::var_os(name)
        .map(|value| {
            value
                .into_string()
                .map_err(|_| CliError::Config(format!("{name} must contain valid Unicode text")))
        })
        .transpose()
}

enum WorkerChild {
    Local {
        child: Child,
        #[cfg(unix)]
        process_group: Option<libc::pid_t>,
    },
    #[cfg(windows)]
    Detached {
        child: crate::process::detached::DetachedChild,
        stdin: Option<tokio::fs::File>,
    },
}
impl TryFrom<Child> for WorkerChild {
    type Error = std::io::Error;

    fn try_from(child: Child) -> Result<Self, Self::Error> {
        #[cfg(unix)]
        let process_group = Some(child.id().ok_or_else(|| {
            std::io::Error::other("worker exited before its process group was recorded")
        })? as libc::pid_t);
        Ok(Self::Local {
            child,
            #[cfg(unix)]
            process_group,
        })
    }
}

#[cfg(unix)]
fn signal_process_group(process_group: libc::pid_t) -> std::io::Result<()> {
    // SAFETY: The worker called `setsid` before exec, so its PID is the process-group ID. A
    // negative PID addresses that group and does not dereference memory.
    if unsafe { libc::kill(-process_group, libc::SIGKILL) } == 0 {
        return Ok(());
    }
    let error = std::io::Error::last_os_error();
    if error.raw_os_error() == Some(libc::ESRCH) {
        return Ok(());
    }
    #[cfg(target_vendor = "apple")]
    if error.raw_os_error() == Some(libc::EPERM) && !group_has_live_members(process_group)? {
        return Ok(());
    }
    Err(error)
}

#[cfg(target_vendor = "apple")]
const PROC_PGRP_ONLY: u32 = 2;

#[cfg(target_vendor = "apple")]
fn group_has_live_members(group: libc::pid_t) -> std::io::Result<bool> {
    let group_id = u32::try_from(group).map_err(|_| {
        std::io::Error::new(
            std::io::ErrorKind::InvalidInput,
            "process group id is negative",
        )
    })?;
    // SAFETY: A null buffer asks libproc for the byte count the member list needs.
    let needed = unsafe { libc::proc_listpids(PROC_PGRP_ONLY, group_id, std::ptr::null_mut(), 0) };
    if needed < 0 {
        return Err(std::io::Error::last_os_error());
    }
    let mut members =
        vec![0 as libc::pid_t; needed as usize / std::mem::size_of::<libc::pid_t>() + 8];
    let capacity = libc::c_int::try_from(members.len() * std::mem::size_of::<libc::pid_t>())
        .map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "process group member list is too large",
            )
        })?;
    // SAFETY: `members` is a writable buffer of `capacity` bytes for the duration of the call.
    let written = unsafe {
        libc::proc_listpids(
            PROC_PGRP_ONLY,
            group_id,
            members.as_mut_ptr().cast(),
            capacity,
        )
    };
    if written < 0 {
        return Err(std::io::Error::last_os_error());
    }
    members.truncate(written as usize / std::mem::size_of::<libc::pid_t>());
    for member in members.into_iter().filter(|member| *member != 0) {
        // SAFETY: `proc_bsdinfo` is a plain C struct for which all-zero bytes are a valid value.
        let mut info: libc::proc_bsdinfo = unsafe { std::mem::zeroed() };
        let size = std::mem::size_of::<libc::proc_bsdinfo>() as libc::c_int;
        // SAFETY: `info` is valid for `size` bytes of writes.
        let returned = unsafe {
            libc::proc_pidinfo(
                member,
                libc::PROC_PIDTBSDINFO,
                0,
                std::ptr::from_mut(&mut info).cast(),
                size,
            )
        };
        if returned == size {
            if info.pbi_status != libc::SZOMB {
                return Ok(true);
            }
            continue;
        }
        let error = std::io::Error::last_os_error();
        if error.raw_os_error() != Some(libc::ESRCH) {
            return Ok(true);
        }
    }
    Ok(false)
}

#[cfg(unix)]
fn leader_has_exited(process_group: libc::pid_t) -> std::io::Result<bool> {
    // SAFETY: `siginfo_t` is a plain C struct for which all-zero bytes are a valid value.
    let mut info: libc::siginfo_t = unsafe { std::mem::zeroed() };
    // SAFETY: `info` is valid for writes. `WNOWAIT` reports the exit without reaping the
    // leader, so its process-group ID stays reserved until the group has been signalled.
    let waited = unsafe {
        libc::waitid(
            libc::P_PID,
            process_group as libc::id_t,
            &mut info,
            libc::WEXITED | libc::WNOHANG | libc::WNOWAIT,
        )
    };
    if waited == -1 {
        return Err(std::io::Error::last_os_error());
    }
    Ok(info.si_signo == libc::SIGCHLD)
}

impl WorkerChild {
    fn try_wait(&mut self) -> std::io::Result<Option<std::process::ExitStatus>> {
        match self {
            #[cfg(unix)]
            Self::Local {
                child,
                process_group,
            } => {
                if let Some(group) = *process_group {
                    if !leader_has_exited(group)? {
                        return Ok(None);
                    }
                    signal_process_group(group)?;
                    *process_group = None;
                }
                child.try_wait()
            }
            #[cfg(not(unix))]
            Self::Local { child } => child.try_wait(),
            #[cfg(windows)]
            Self::Detached { child, .. } => child.try_wait(),
        }
    }
    fn start_kill(&mut self) -> std::io::Result<()> {
        match self {
            #[cfg(unix)]
            Self::Local { process_group, .. } => match *process_group {
                Some(group) => signal_process_group(group),
                None => Ok(()),
            },
            #[cfg(not(unix))]
            Self::Local { child } => child.start_kill(),
            #[cfg(windows)]
            Self::Detached { child, .. } => child.start_kill(),
        }
    }
    async fn wait_for_exit(
        &mut self,
        timeout: Duration,
    ) -> std::io::Result<Option<std::process::ExitStatus>> {
        match self {
            #[cfg(unix)]
            Self::Local {
                child,
                process_group,
            } => {
                if let Some(group) = *process_group {
                    let deadline = tokio::time::Instant::now() + timeout;
                    while !leader_has_exited(group)? {
                        if tokio::time::Instant::now() >= deadline {
                            return Ok(None);
                        }
                        tokio::time::sleep(WORKER_EXIT_POLL_INTERVAL).await;
                    }
                    signal_process_group(group)?;
                    *process_group = None;
                }
                child.wait().await.map(Some)
            }
            #[cfg(not(unix))]
            Self::Local { child } => match tokio::time::timeout(timeout, child.wait()).await {
                Ok(status) => status.map(Some),
                Err(_) => Ok(None),
            },
            #[cfg(windows)]
            Self::Detached { child, .. } => child.wait_for_exit(timeout).await,
        }
    }
    fn take_stdin(&mut self) -> Option<std::pin::Pin<Box<dyn tokio::io::AsyncWrite + Send>>> {
        match self {
            Self::Local { child, .. } => child.stdin.take().map(|stdin| Box::pin(stdin) as _),
            #[cfg(windows)]
            Self::Detached { stdin, .. } => stdin.take().map(|stdin| Box::pin(stdin) as _),
        }
    }
}

/// The launcher cleans up an untransferred child. After bootstrap transfer, the broker
/// arbitrates cancellation, publication, and negotiated retention.
struct ActivationChild {
    child: WorkerChild,
    published: bool,
    publication_uncertain: bool,
}

struct WorkerActivationError {
    failure_reason: WorkerActivationFailureReason,
    source: CliError,
}

impl WorkerActivationError {
    fn new(failure_reason: WorkerActivationFailureReason, source: CliError) -> Self {
        Self {
            failure_reason,
            source,
        }
    }
}

impl Drop for ActivationChild {
    fn drop(&mut self) {
        if !self.published && !self.publication_uncertain {
            let _ = self.child.start_kill();
        }
    }
}

impl ActivationChild {
    async fn force_cleanup(&mut self) -> std::io::Result<()> {
        self.child.start_kill()?;
        match self.child.wait_for_exit(ACTIVATION_CLEANUP_GRACE).await? {
            Some(_) => Ok(()),
            None => Err(std::io::Error::new(
                std::io::ErrorKind::TimedOut,
                "worker did not exit after its process tree was killed",
            )),
        }
    }

    async fn graceful_cleanup(&mut self) -> std::io::Result<()> {
        if let Err(error) = self.child.wait_for_exit(ACTIVATION_CLEANUP_GRACE).await {
            log::warn!(
                target: "nemo_relay.daemon.mcp",
                event = "worker_graceful_wait_failed",
                error_kind = "io";
                "Waiting for the cancelled worker to exit failed: {error}"
            );
        }
        self.force_cleanup().await
    }
}

type PendingLaunch = Option<(String, ActivationChild, tokio::time::Instant)>;

fn route_activation_timed_out(started: tokio::time::Instant, directive: &BrokerDirective) -> bool {
    started.elapsed() > ACTIVATION_WAIT_MAX
        && !matches!(
            directive,
            BrokerDirective::ReuseWorker { .. } | BrokerDirective::UsePassThrough
        )
}

#[cfg(test)]
async fn stop_pending_launch(launched: &mut PendingLaunch) -> Result<(), CliError> {
    if let Some((_, mut child, _)) = launched.take() {
        child.force_cleanup().await.map_err(CliError::Io)?;
    }
    Ok(())
}

/// Returns the child when the broker published it, so the launcher can keep watching it.
async fn cleanup_pending_launch(
    lease: &mut McpSession,
    launched: &mut PendingLaunch,
) -> Result<Option<(String, ActivationChild)>, CliError> {
    let Some((activation_id, mut child, _)) = launched.take() else {
        return Ok(None);
    };
    if lease.publication_cleanup {
        lease.sequence = lease.sequence.saturating_add(1);
        let request = SessionRequest::new(
            lease.session_id.clone(),
            lease.session_token.clone(),
            lease.sequence,
            super::common::control::CancelActivationPayload {
                activation_id: activation_id.clone(),
            },
        )?;
        let outcome = tokio::time::timeout(
            super::common::socket::ATTEMPT_TIMEOUT,
            lease
                .client
                .request::<super::common::control::ActivationCancellation>(
                    ControlCommand::CancelActivation(request),
                ),
        )
        .await;
        match outcome {
            Ok(Ok(super::common::control::ActivationCancellation::Published)) => {
                child.published = true
            }
            Ok(Ok(super::common::control::ActivationCancellation::Cancelled)) => {
                child.graceful_cleanup().await.map_err(CliError::Io)?
            }
            Ok(Ok(super::common::control::ActivationCancellation::Superseded)) => {
                child.force_cleanup().await.map_err(CliError::Io)?
            }
            _ => {
                // The broker may already own this child. Its grant/control deadline owns cleanup.
                child.publication_uncertain = true;
            }
        }
    } else if !child.published {
        child.force_cleanup().await.map_err(CliError::Io)?;
    }
    Ok(child.published.then_some((activation_id, child)))
}

async fn make_route_ready(
    lease: &mut McpSession,
    directive: BrokerDirective,
) -> Result<(), CliError> {
    supervise_route(lease, directive, None).await
}

async fn supervise_route(
    lease: &mut McpSession,
    mut directive: BrokerDirective,
    mut shutdown: Option<&mut tokio::sync::watch::Receiver<Shutdown>>,
) -> Result<(), CliError> {
    let started = tokio::time::Instant::now();
    let mut launched: PendingLaunch = None;
    let result = async {
        loop {
            if !lease.publication_cleanup && route_activation_timed_out(started, &directive) {
                return Err(CliError::Launch(
                    "timed out waiting for the broker route to become ready".into(),
                ));
            }
            match directive {
                BrokerDirective::ReuseWorker { worker, .. } => {
                    let published = if !lease.publication_cleanup {
                        launched.take().map(|(activation_id, mut child, _)| {
                            child.published = true;
                            (activation_id, child)
                        })
                    } else {
                        cleanup_pending_launch(lease, &mut launched).await?
                    };
                    if published.is_some() && lease.worker_exit_report {
                        lease.watched_worker = published;
                    }
                    watch_reused_worker(lease, worker);
                    return Ok(());
                }
                BrokerDirective::UsePassThrough => return Ok(()),
                BrokerDirective::LaunchWorker { .. } => {
                    let bootstrap = WorkerBootstrap::from_directive(directive.clone())
                        .expect("launch directive was matched");
                    if let Some(next_directive) =
                        supervise_worker_launch(lease, &bootstrap, &mut launched).await?
                    {
                        directive = next_directive;
                        continue;
                    }
                }
                BrokerDirective::WaitForWorker { .. } => {}
            }
            if shutdown.as_ref().is_some_and(|stop| *stop.borrow() != Shutdown::Running) { return Ok(()); }
            // A worker that died is reported now, not after the broker's reconnect grace.
            if let Some(activation_id) = take_exited_worker(lease) {
                report_worker_exited(lease, &activation_id).await;
            }
            // The local timer supervises the child; it sends no network traffic.
            let event = tokio::select! {
                _ = async { match shutdown.as_mut() { Some(stop) => { let _ = stop.changed().await; }, None => std::future::pending().await } } => return Ok(()),
                event = lease.client.next() => Some(event),
                _ = tokio::time::sleep(Duration::from_millis(100)) => None,
            };
            if let Some(event) = event {
                directive = receive_directive(lease, event).await?;
            }
        }
    }
    .await;
    if result.is_ok() {
        let reason = shutdown
            .as_ref()
            .map(|stop| *stop.borrow())
            .unwrap_or(Shutdown::Running);
        retain_pending_launch(lease, &mut launched, reason);
    }
    let cleanup = cleanup_pending_launch(lease, &mut launched).await;
    result.and(cleanup.map(drop))
}

fn retain_pending_launch(lease: &mut McpSession, launched: &mut PendingLaunch, reason: Shutdown) {
    if reason != Shutdown::Normal || !lease.idle_retention {
        return;
    }
    if let Some((activation_id, child, _)) = launched.as_ref()
        && child.publication_uncertain
    {
        // Only a transferred bootstrap may outlive the launcher. Release authenticates
        // the handoff; launch failures and older peers continue through cancellation.
        lease.retained_activation_id = Some(activation_id.clone());
        launched.take();
    }
}

async fn supervise_worker_launch(
    lease: &mut McpSession,
    bootstrap: &WorkerBootstrap,
    launched: &mut PendingLaunch,
) -> Result<Option<BrokerDirective>, CliError> {
    let already_launched = launched
        .as_ref()
        .is_some_and(|(id, _, _)| id == &bootstrap.activation_id);
    if !already_launched {
        cleanup_pending_launch(lease, launched).await?;
        match launch_worker(&lease.daemon_origin, bootstrap).await {
            Ok(child) => {
                *launched = Some((
                    bootstrap.activation_id.clone(),
                    child,
                    tokio::time::Instant::now(),
                ));
            }
            Err(error) => {
                report_activation_failed(
                    lease,
                    &bootstrap.activation_id,
                    error.failure_reason,
                    &error.source,
                )
                .await?;
                return Ok(Some(refresh_registration(lease).await?.directive));
            }
        }
    }
    if let Some((activation_id, child, _)) = launched.as_mut()
        && activation_id == &bootstrap.activation_id
        && let Some(status) = child.child.try_wait().map_err(CliError::Io)?
    {
        crate::runtime_diagnostics::record(
            crate::runtime_diagnostics::Operation::Child,
            nemo_relay_diagnostics::Classification::notice(
                nemo_relay_diagnostics::NoticeCode::CliChildExited,
            ),
        );
        let error = CliError::Launch(format!(
            "activated worker exited before readiness with {status}"
        ));
        report_activation_failed(
            lease,
            &bootstrap.activation_id,
            WorkerActivationFailureReason::WorkerExitedBeforeReady,
            &error,
        )
        .await?;
        return Ok(Some(refresh_registration(lease).await?.directive));
    }
    if launched
        .as_ref()
        .is_some_and(|(id, _, _)| id == &bootstrap.activation_id)
        && super::common::control::now_unix_ms() >= bootstrap.deadline_unix_ms
    {
        let error = CliError::Launch("activated worker exceeded its startup deadline".into());
        cleanup_pending_launch(lease, launched).await?;
        report_activation_failed(
            lease,
            &bootstrap.activation_id,
            WorkerActivationFailureReason::WorkerReadinessTimeout,
            &error,
        )
        .await?;
        return Ok(Some(refresh_registration(lease).await?.directive));
    }
    Ok(None)
}

async fn next_directive(lease: &mut McpSession) -> Result<BrokerDirective, CliError> {
    let event = lease.client.next().await;
    receive_directive(lease, event).await
}
async fn receive_directive(
    lease: &mut McpSession,
    event: Result<Event, CliError>,
) -> Result<BrokerDirective, CliError> {
    match event {
        Ok(Event::Directive {
            request_id,
            directive,
        }) => {
            if lease.client.acknowledge(request_id).await.is_err() {
                return Ok(refresh_registration(lease).await?.directive);
            }
            Ok(directive)
        }
        Ok(_) => Err(CliError::Launch("unexpected MCP control event".into())),
        Err(_) => Ok(refresh_registration(lease).await?.directive),
    }
}

#[cfg(test)]
fn activation_timed_out(
    current_activation_id: &str,
    launched_activation_id: &str,
    launched_at: tokio::time::Instant,
    now: tokio::time::Instant,
) -> bool {
    current_activation_id == launched_activation_id
        && now.saturating_duration_since(launched_at)
            >= Duration::from_millis(super::common::control::ACTIVATION_LIFETIME_MS)
}

async fn refresh_registration(lease: &mut McpSession) -> Result<Registration, CliError> {
    let deadline = lease.client.recovery_deadline().await;
    let registration = super::common::socket::retry_until(deadline, || {
        register_once(
            &lease.client,
            &lease.daemon_origin,
            &lease.route_credential,
            &lease.identity,
            &lease.session_id,
        )
    })
    .await?;
    apply_registration(lease, &registration);
    Ok(registration)
}

fn apply_registration(lease: &mut McpSession, registration: &Registration) {
    lease.session_token = registration.session_token.clone();
    lease.sequence = 0;
    lease.publication_cleanup = registration.publication_cleanup;
    lease.idle_retention = registration.idle_retention;
    lease.worker_exit_report = registration.worker_exit_report;
}

async fn launch_worker(
    daemon_origin: &str,
    bootstrap: &WorkerBootstrap,
) -> Result<ActivationChild, WorkerActivationError> {
    let executable = std::env::current_exe()
        .map_err(|error| {
            CliError::Launch(format!(
                "failed to resolve the nemo-relay executable: {error}"
            ))
        })
        .map_err(|error| {
            WorkerActivationError::new(
                WorkerActivationFailureReason::WorkerExecutableResolutionFailed,
                error,
            )
        })?;
    let command = worker_command(&executable, daemon_origin, bootstrap);
    #[cfg(not(windows))]
    let spawn = {
        let mut command = command;
        command.spawn().and_then(WorkerChild::try_from)
    };
    #[cfg(windows)]
    let spawn = crate::process::detached::inherited_stderr()
        .and_then(|stderr| {
            crate::process::detached::spawn_worker_detached(command.as_std(), &stderr)
        })
        .map(|(child, stdin)| WorkerChild::Detached {
            child,
            stdin: Some(tokio::fs::File::from_std(stdin)),
        });
    match &spawn {
        Ok(_) => crate::runtime_diagnostics::success(
            crate::runtime_diagnostics::Operation::Child,
            nemo_relay_diagnostics::SuccessCode::CliChildSpawned,
        ),
        Err(_) => crate::runtime_diagnostics::failure(
            crate::runtime_diagnostics::Operation::Child,
            nemo_relay_diagnostics::CliFailureCode::ChildSpawn,
            nemo_relay_diagnostics::FailureClass::Io,
        ),
    }
    let child = spawn
        .map_err(|error| CliError::Launch(format!("failed to launch daemon worker: {error}")))
        .map_err(|error| {
            WorkerActivationError::new(
                WorkerActivationFailureReason::WorkerProcessSpawnFailed,
                error,
            )
        })?;
    let mut child = ActivationChild {
        child,
        published: false,
        publication_uncertain: false,
    };
    let transfer = async {
        let mut stdin = child
            .child
            .take_stdin()
            .ok_or_else(|| {
                CliError::Launch("failed to create the protected worker activation pipe".into())
            })
            .map_err(|error| {
                WorkerActivationError::new(
                    WorkerActivationFailureReason::WorkerActivationPipeUnavailable,
                    error,
                )
            })?;
        let payload = serde_json::to_vec(bootstrap)
            .map_err(|error| {
                CliError::Launch(format!("failed to encode worker activation grant: {error}"))
            })
            .map_err(|error| {
                WorkerActivationError::new(
                    WorkerActivationFailureReason::WorkerActivationGrantSerializationFailed,
                    error,
                )
            })?;
        stdin
            .write_all(&payload)
            .await
            .map_err(|error| {
                CliError::Launch(format!(
                    "failed to transfer worker activation grant: {error}"
                ))
            })
            .map_err(|error| {
                WorkerActivationError::new(
                    WorkerActivationFailureReason::WorkerActivationGrantWriteFailed,
                    error,
                )
            })?;
        stdin
            .shutdown()
            .await
            .map_err(|error| {
                CliError::Launch(format!("failed to close worker activation pipe: {error}"))
            })
            .map_err(|error| {
                WorkerActivationError::new(
                    WorkerActivationFailureReason::WorkerActivationPipeCloseFailed,
                    error,
                )
            })?;
        Ok::<(), WorkerActivationError>(())
    }
    .await;
    if let Err(error) = transfer {
        child.force_cleanup().await.map_err(|error| {
            WorkerActivationError::new(
                WorkerActivationFailureReason::WorkerActivationCleanupFailed,
                CliError::Io(error),
            )
        })?;
        return Err(error);
    }
    child.publication_uncertain = true;
    Ok(child)
}

fn worker_command(
    executable: &std::path::Path,
    daemon_origin: &str,
    bootstrap: &WorkerBootstrap,
) -> Command {
    let mut command = Command::new(executable);
    command
        .arg("daemon")
        .arg("worker")
        .arg("--daemon-address")
        .arg(daemon_origin)
        .arg("--bind")
        .arg(bootstrap.bind_ip.to_string())
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::inherit())
        .env_remove(ROUTE_TOKEN_ENV)
        .kill_on_drop(false);
    #[cfg(unix)]
    crate::process::detached::configure_detached(command.as_std_mut());
    if bootstrap.port != 0 {
        command.arg("--port").arg(bootstrap.port.to_string());
    }
    if let Some(advertise_address) = bootstrap.advertise_address.as_deref() {
        command.arg("--advertise-address").arg(advertise_address);
    }
    command
}

async fn report_activation_failed(
    lease: &mut McpSession,
    activation_id: &str,
    failure_reason: WorkerActivationFailureReason,
    error: &CliError,
) -> Result<(), CliError> {
    log::error!(
        target: "nemo_relay.daemon.mcp",
        event = "worker_launch_failed",
        error_kind = error.log_kind(),
        failure_reason = failure_reason.as_str();
        "MCP could not activate the broker-selected worker: {error}"
    );
    lease.sequence = lease.sequence.saturating_add(1);
    let request = SessionRequest::new(
        lease.session_id.clone(),
        lease.session_token.clone(),
        lease.sequence,
        ActivationFailedPayload {
            activation_id: activation_id.to_owned(),
            failure_reason,
        },
    )?;
    lease
        .client
        .request::<()>(ControlCommand::ActivationFailed(request))
        .await
}

async fn maintain_session(
    lease: &mut McpSession,
    mut directive: BrokerDirective,
    mut shutdown: tokio::sync::watch::Receiver<Shutdown>,
) -> Result<(), CliError> {
    if !lease.publication_cleanup {
        // Legacy startup completed before stdio began. Only a new directive can launch again.
        directive = tokio::select! {
            _ = shutdown.changed() => return Ok(()),
            directive = next_directive(lease) => directive?,
        };
    }
    loop {
        supervise_route(lease, directive, Some(&mut shutdown)).await?;
        if *shutdown.borrow() != Shutdown::Running {
            return Ok(());
        }
        directive = loop {
            let watching = lease.watched_worker.is_some() || lease.reused_worker.is_some();
            tokio::select! {
                _ = shutdown.changed() => return Ok(()),
                // Only the receive is raced; acknowledging or re-registering must not be cut short.
                event = lease.client.next() => break receive_directive(lease, event).await?,
                _ = tokio::time::sleep(WORKER_EXIT_POLL), if watching => {
                    if let Some(activation_id) = take_exited_worker(lease) {
                        report_worker_exited(lease, &activation_id).await;
                    }
                }
            }
        };
    }
}

const WORKER_EXIT_POLL: Duration = Duration::from_millis(200);

/// Watches a worker another MCP launched, so its exit is still seen after that MCP leaves. Without
/// the worker's exact process, only the broker's reconnect grace covers it.
fn watch_reused_worker(lease: &mut McpSession, worker: Option<ReusedWorker>) {
    let is_on = |activation_id: &str| {
        worker
            .as_ref()
            .is_some_and(|worker| worker.activation_id == activation_id)
    };
    // The launcher's child handle already covers its worker and also cleans up after it.
    let launched_here = matches!(&lease.watched_worker, Some((id, _)) if is_on(id));
    if !launched_here && matches!(&lease.reused_worker, Some((id, _)) if is_on(id)) {
        return;
    }
    lease.reused_worker = worker
        .filter(|_| lease.worker_exit_report && !launched_here)
        .and_then(|worker| {
            let process = worker.process;
            ProcessExitWatch::attach(process.pid, process.start_identity, process.pid_namespace)
                .map(|watch| (worker.activation_id, watch))
        });
}

/// Takes a watched worker once its process has exited and returns its activation ID.
fn take_exited_worker(lease: &mut McpSession) -> Option<String> {
    // A re-registration can land on an older daemon that would drop the connection on the report.
    if !lease.worker_exit_report {
        lease.watched_worker = None;
        lease.reused_worker = None;
        return None;
    }
    if let Some((activation_id, _)) = lease
        .reused_worker
        .take_if(|(_, process)| process.has_exited())
    {
        return Some(activation_id);
    }
    let (_, child) = lease.watched_worker.as_mut()?;
    match child.child.try_wait() {
        Ok(Some(_)) => lease
            .watched_worker
            .take()
            .map(|(activation_id, _)| activation_id),
        Ok(None) => None,
        // Without a usable handle, the worker's own control disconnect still applies.
        Err(_) => {
            lease.watched_worker = None;
            None
        }
    }
}

// A dead process closes its socket within milliseconds; keep directive handling responsive.
const WORKER_EXIT_REPORT_WINDOW: Duration = Duration::from_secs(1);
const WORKER_EXIT_REPORT_RETRY: Duration = Duration::from_millis(100);

/// Tells the broker a watched worker exited. The broker accepts it only after the worker's
/// control socket closes, which can trail the process exit briefly, so a refusal is retried.
async fn report_worker_exited(lease: &mut McpSession, activation_id: &str) {
    let deadline = tokio::time::Instant::now() + WORKER_EXIT_REPORT_WINDOW;
    loop {
        // Spend no sequence number that might not go out before the next request.
        if tokio::time::Instant::now() >= deadline {
            log::warn!(
                target: "nemo_relay.daemon.mcp",
                event = "worker_exit_report_failed",
                error_kind = "timeout";
                "The worker exit report window closed before the broker accepted it"
            );
            return;
        }
        let sequence = lease.sequence.saturating_add(1);
        let Ok(request) = SessionRequest::new(
            lease.session_id.clone(),
            lease.session_token.clone(),
            sequence,
            WorkerExitedPayload {
                activation_id: activation_id.to_owned(),
            },
        ) else {
            return;
        };
        lease.sequence = sequence;
        // Queue first: the sequence is spent, so the frame must go out before any later request,
        // even if the answer misses the window.
        let pending = match lease
            .client
            .enqueue(ControlCommand::WorkerExited(request))
            .await
        {
            Ok(pending) => pending,
            Err(error) => {
                log::warn!(
                    target: "nemo_relay.daemon.mcp",
                    event = "worker_exit_report_failed",
                    error_kind = error.log_kind();
                    "Could not report the worker's exit: {error}"
                );
                return;
            }
        };
        // The task keeps the answer channel open, so the writer still sends the frame after a
        // timeout here.
        let sent = tokio::spawn(async move {
            tokio::time::timeout(
                super::common::socket::ATTEMPT_TIMEOUT,
                Client::reply::<()>(pending),
            )
            .await
            .unwrap_or_else(|_| Err(CliError::Launch("control operation timed out".into())))
        });
        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        let Ok(joined) = tokio::time::timeout(remaining, sent).await else {
            log::warn!(
                target: "nemo_relay.daemon.mcp",
                event = "worker_exit_report_failed",
                error_kind = "timeout";
                "The broker did not answer the worker exit report in time"
            );
            return;
        };
        let outcome = joined.unwrap_or_else(|error| {
            Err(CliError::Launch(format!(
                "worker exit report task failed: {error}"
            )))
        });
        match outcome {
            Ok(()) => {
                log::info!(
                    target: "nemo_relay.daemon.mcp",
                    event = "worker_exit_reported",
                    activation_id = activation_id;
                    "Reported the worker's exit to the broker"
                );
                return;
            }
            Err(CliError::Launch(message))
                if message == "worker control is still connected"
                    && tokio::time::Instant::now() + WORKER_EXIT_REPORT_RETRY < deadline =>
            {
                tokio::time::sleep(WORKER_EXIT_REPORT_RETRY).await;
            }
            // A worker that announced its exit is usually replaced before this report lands.
            Err(CliError::Launch(message))
                if message == "worker activation is not on this route"
                    || message == "worker control is not known" =>
            {
                log::debug!(
                    target: "nemo_relay.daemon.mcp",
                    event = "worker_exit_report_skipped",
                    activation_id = activation_id;
                    "The broker no longer tracks the exited worker"
                );
                return;
            }
            // The broker's reconnect grace still replaces the worker.
            Err(error) => {
                log::warn!(
                    target: "nemo_relay.daemon.mcp",
                    event = "worker_exit_report_failed",
                    error_kind = error.log_kind();
                    "Could not report the worker's exit: {error}"
                );
                return;
            }
        }
    }
}

async fn release(lease: &mut McpSession) {
    lease.sequence = lease.sequence.saturating_add(1);
    if let Ok(request) = SessionRequest::new(
        lease.session_id.clone(),
        lease.session_token.clone(),
        lease.sequence,
        ReleasePayload {
            retained_activation_id: lease.retained_activation_id.take(),
        },
    ) {
        let _ = lease
            .client
            .request::<()>(ControlCommand::Release(request))
            .await;
    }
}

#[cfg(test)]
#[path = "../../../tests/coverage/daemon/mcp_tests.rs"]
mod tests;
