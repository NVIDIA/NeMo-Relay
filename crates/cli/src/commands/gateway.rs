// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::error::Error;
use std::io::Write;
use std::net::{SocketAddr, TcpListener};
use std::path::Path;
use std::process::ExitCode;
use std::thread;
use std::time::{Duration, Instant};

use clap::{Args, Subcommand};
use listeners::{Listener, Process, Protocol};
#[cfg(unix)]
use sysinfo::Signal;
#[cfg(any(unix, windows))]
use sysinfo::{Pid, ProcessRefreshKind, RefreshKind, System};

use crate::bootstrap::state::process_identity;
use crate::error::CliError;
use crate::gateway::client::ListenerKind;

use super::serve::ServerArgs;

#[derive(Debug, Clone, Args)]
pub(crate) struct GatewayCommand {
    #[command(subcommand)]
    command: GatewaySubcommand,
}

#[derive(Debug, Clone, Subcommand)]
enum GatewaySubcommand {
    /// Start the gateway with the same server configuration as a bare daemon invocation.
    Start,
    /// Stop the only gateway at the default or managed endpoint, or select one with --bind.
    Stop {
        /// Terminate immediately instead of requesting graceful shutdown (the Windows default).
        #[arg(long)]
        force: bool,
    },
}

impl GatewayCommand {
    /// Returns whether this command only stops an existing gateway.
    pub(crate) fn is_stop(&self) -> bool {
        matches!(self.command, GatewaySubcommand::Stop { .. })
    }
}

/// Executes a gateway lifecycle command.
pub(crate) async fn execute(
    command: GatewayCommand,
    server: &ServerArgs,
    bootstrap_shutdown_token: Option<String>,
) -> Result<ExitCode, CliError> {
    match command.command {
        GatewaySubcommand::Start => super::serve_gateway(server, bootstrap_shutdown_token).await,
        GatewaySubcommand::Stop { force } => {
            let outcome = stop(server.bind, force)?;
            report(&outcome, &mut std::io::stdout(), &mut std::io::stderr());
            Ok(ExitCode::SUCCESS)
        }
    }
}

const STOP_TIMEOUT: Duration = Duration::from_secs(5);
const STOP_POLL_INTERVAL: Duration = Duration::from_millis(50);
const RELAY_PROCESS_NAMES: &[&str] = &["nemo-relay", "nemo-relay-pinned"];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct GatewayProcess {
    pub(super) bind: SocketAddr,
    pub(super) pid: u32,
}

#[derive(Debug)]
pub(super) enum StopDecision {
    Signal(GatewayProcess, u64, Option<TcpListener>),
    Report(String),
}

fn report(outcome: &str, stdout: &mut impl Write, stderr: &mut impl Write) {
    if let Err(error) = writeln!(stdout, "{outcome}").and_then(|()| stdout.flush()) {
        let _ = writeln!(
            stderr,
            "warning: failed to write the gateway stop result to stdout: {error}"
        );
    }
}

type LookupResult = Result<HashSet<Listener>, Box<dyn Error>>;

fn explicit_listener(
    bind: SocketAddr,
    lookup: impl FnOnce() -> LookupResult,
) -> Result<Option<GatewayProcess>, CliError> {
    let listeners = lookup().map_err(|error| {
        CliError::Launch(format!(
            "failed to resolve the gateway process listening at {bind}: {error}"
        ))
    })?;
    select_relay_listener(bind, &listeners)
}

fn automatic_listeners(
    default: SocketAddr,
    managed: SocketAddr,
    lookup: impl FnOnce() -> LookupResult,
) -> Result<[Option<Process>; 2], CliError> {
    let listeners = lookup().map_err(|error| {
        CliError::Launch(format!(
            "failed to resolve gateway processes at {default} and {managed}: {error}"
        ))
    })?;
    Ok([
        listener_owner(default, &listeners)?.cloned(),
        listener_owner(managed, &listeners)?.cloned(),
    ])
}

pub(super) fn confirm_relay_listener(
    bind: SocketAddr,
    mut lookup: impl FnMut() -> LookupResult,
) -> Result<Option<GatewayProcess>, CliError> {
    validate_stop_bind(bind)?;
    let Some(target) = explicit_listener(bind, &mut lookup)? else {
        return Ok(None);
    };
    let Some(current) = explicit_listener(bind, lookup)? else {
        return Ok(None);
    };
    if current != target {
        return Err(CliError::Launch(format!(
            "gateway listener at {bind} changed from PID {} to PID {} before shutdown",
            target.pid, current.pid
        )));
    }
    Ok(Some(target))
}

pub(super) fn automatic_target(
    [default, managed]: [SocketAddr; 2],
    mut lookup: impl FnMut() -> LookupResult,
    mut identify: impl FnMut(SocketAddr) -> Option<ListenerKind>,
) -> Result<StopDecision, CliError> {
    validate_stop_bind(default)?;
    validate_stop_bind(managed)?;
    let snapshot = automatic_listeners(default, managed, &mut lookup)?;
    let mut target: Option<(GatewayProcess, u64)> = None;
    let mut daemon = None;
    let mut vacant = None;
    for (bind, owner) in [default, managed].into_iter().zip(&snapshot) {
        let Some(process) = owner else {
            vacant = Some(bind);
            continue;
        };
        if !is_relay_process(process) {
            continue;
        }
        let pid = process.pid;
        let identity = process_identity(pid).ok_or_else(|| {
            CliError::Launch(format!(
                "Could not verify process identity at {bind} (PID {pid})."
            ))
        })?;
        match identify(bind) {
            Some(ListenerKind::Daemon) => daemon = Some(bind),
            Some(ListenerKind::Transparent) => {
                return Ok(StopDecision::Report(format!(
                    "A transparent gateway is running at {bind} (PID {pid}). No process was stopped."
                )));
            }
            None => {
                return Err(CliError::Launch(format!(
                    "Could not verify the gateway type at {bind}. No process was stopped."
                )));
            }
            Some(ListenerKind::Gateway) => {
                if let Some((first, _)) = target
                    && first.pid != pid
                {
                    return Err(CliError::Launch(format!(
                        "Multiple gateways are listening. No process was stopped.\n\
                         Run `nemo-relay --bind {} gateway stop` (PID {}) or \
                         `nemo-relay --bind {bind} gateway stop` (PID {pid}).",
                        first.bind, first.pid
                    )));
                }
                target = Some((GatewayProcess { bind, pid }, identity));
            }
        }
    }
    let Some((target, identity)) = target else {
        if let Some(bind) = daemon {
            return Err(CliError::Launch(format!(
                "A Relay daemon is running at {bind}. No process was stopped."
            )));
        }
        return Ok(StopDecision::Report(format!(
            "No gateway is listening at {default} or {managed}. No process was stopped."
        )));
    };
    // Health probes can take time. Never act on a changed snapshot.
    if automatic_listeners(default, managed, lookup)? != snapshot {
        return Err(CliError::Launch(
            "Gateway listeners changed before shutdown. No process was stopped.".into(),
        ));
    }
    // A different home or an older binary can bypass the lifecycle lock.
    // If a competing bind wins, refuse shutdown. Otherwise hold the port through dispatch.
    // A listening socket excludes competing SO_REUSEADDR binds even after a recent stop.
    let reservation = vacant
        .map(|address| {
            TcpListener::bind(address).map_err(|error| {
                CliError::Launch(format!(
                    "Could not reserve {address} before shutdown: {error}. No process was stopped."
                ))
            })
        })
        .transpose()?;
    Ok(StopDecision::Signal(target, identity, reservation))
}

fn stop(bind: Option<SocketAddr>, force: bool) -> Result<String, CliError> {
    let lifecycle;
    let (target, identity, reservation) = if let Some(bind) = bind {
        lifecycle = None;
        let Some(target) = confirm_relay_listener(bind, listeners::get_all)? else {
            return Ok(format!(
                "No gateway is listening at {bind}. No process was stopped."
            ));
        };
        (target, None, None)
    } else {
        lifecycle =
            Some(crate::bootstrap::state::lock_gateway_lifecycle().map_err(CliError::Launch)?);
        match automatic_target(
            crate::server::automatic_gateway_binds()?,
            listeners::get_all,
            crate::gateway::client::listener_kind,
        )? {
            StopDecision::Signal(target, identity, reservation) => {
                (target, Some(identity), reservation)
            }
            StopDecision::Report(message) => return Ok(message),
        }
    };
    let GatewayProcess { bind, pid } = target;
    signal_process(pid, force, identity).map_err(|error| {
        CliError::Launch(format!(
            "failed to stop gateway process {pid} at {bind}: {error}"
        ))
    })?;
    drop(reservation);
    drop(lifecycle);
    wait_for_listener_exit(bind, pid)?;
    Ok(format!(
        "Gateway process {pid} stopped listening at {bind}."
    ))
}

pub(super) fn validate_stop_bind(bind: SocketAddr) -> Result<(), CliError> {
    if !bind.ip().is_loopback() {
        return Err(CliError::Config(format!(
            "gateway stop requires a loopback address, got {bind}"
        )));
    }
    if bind.port() == 0 {
        return Err(CliError::Config(
            "gateway stop requires a concrete nonzero port".into(),
        ));
    }
    Ok(())
}

pub(super) fn select_relay_listener<'a>(
    bind: SocketAddr,
    listeners: impl IntoIterator<Item = &'a Listener>,
) -> Result<Option<GatewayProcess>, CliError> {
    let Some(process) = listener_owner(bind, listeners)? else {
        return Ok(None);
    };
    if !is_relay_process(process) {
        return Err(CliError::Launch(format!(
            "refusing to stop non-Relay process '{}' at {bind}",
            process.name
        )));
    }
    Ok(Some(GatewayProcess {
        bind,
        pid: process.pid,
    }))
}

fn listener_owner<'a>(
    bind: SocketAddr,
    listeners: impl IntoIterator<Item = &'a Listener>,
) -> Result<Option<&'a Process>, CliError> {
    let mut matches = listeners
        .into_iter()
        .filter(|listener| listener.socket == bind && listener.protocol == Protocol::TCP);
    let Some(first) = matches.next() else {
        return Ok(None);
    };
    if let Some(other) = matches.find(|listener| listener.process.pid != first.process.pid) {
        return Err(CliError::Launch(format!(
            "multiple processes listen at gateway address {bind}: PIDs {} and {}",
            first.process.pid, other.process.pid
        )));
    }
    Ok(Some(&first.process))
}

fn is_relay_process(process: &Process) -> bool {
    is_relay_process_name(Path::new(&process.name))
        || is_relay_process_name(Path::new(&process.path))
}

fn is_relay_process_name(path: &Path) -> bool {
    path.file_stem()
        .and_then(|value| value.to_str())
        .is_some_and(|value| {
            RELAY_PROCESS_NAMES
                .iter()
                .any(|name| value.eq_ignore_ascii_case(name))
        })
}

fn wait_for_listener_exit(bind: SocketAddr, pid: u32) -> Result<(), CliError> {
    let deadline = Instant::now() + STOP_TIMEOUT;
    loop {
        match explicit_listener(bind, listeners::get_all)? {
            None => return Ok(()),
            Some(process) if process.pid != pid => {
                return Err(CliError::Launch(format!(
                    "a different process replaced gateway PID {pid} at {bind} during shutdown"
                )));
            }
            Some(_) if Instant::now() < deadline => thread::sleep(STOP_POLL_INTERVAL),
            Some(_) => {
                return Err(CliError::Launch(format!(
                    "gateway process {pid} at {bind} did not stop"
                )));
            }
        }
    }
}

#[cfg(any(unix, windows))]
pub(super) fn signal_process(pid: u32, force: bool, identity: Option<u64>) -> Result<(), String> {
    let system = System::new_with_specifics(
        RefreshKind::nothing().with_processes(ProcessRefreshKind::nothing().without_tasks()),
    );
    let root = Pid::from_u32(pid);
    let verify = || {
        if identity.is_some() && process_identity(pid) != identity {
            return Err(format!("gateway process identity changed for PID {pid}"));
        }
        Ok(())
    };
    if cfg!(windows) || force {
        verify()?;
        signal_descendants(&system, root)?;
    }
    verify()?;
    signal_pid(&system, root, force)
}

#[cfg(any(unix, windows))]
fn signal_descendants(system: &System, parent: Pid) -> Result<(), String> {
    for pid in system
        .processes()
        .iter()
        .filter_map(|(pid, process)| (process.parent() == Some(parent)).then_some(*pid))
        .collect::<Vec<_>>()
    {
        signal_descendants(system, pid)?;
        signal_pid(system, pid, true)?;
    }
    Ok(())
}

#[cfg(any(unix, windows))]
fn signal_pid(system: &System, pid: Pid, force: bool) -> Result<(), String> {
    let Some(process) = system.process(pid) else {
        return Ok(());
    };
    signal_process_entry(process, force)
}

#[cfg(unix)]
fn signal_process_entry(process: &sysinfo::Process, force: bool) -> Result<(), String> {
    let pid = process.pid().as_u32();
    let signal = if force {
        Signal::Kill
    } else {
        Signal::Interrupt
    };
    process
        .kill_with(signal)
        .ok_or_else(|| format!("the platform cannot signal PID {pid}"))?
        .then_some(())
        .ok_or_else(|| format!("could not signal PID {pid}"))
}

#[cfg(windows)]
fn signal_process_entry(process: &sysinfo::Process, _force: bool) -> Result<(), String> {
    let pid = process.pid().as_u32();
    terminate_windows_process(pid).map_err(|error| format!("could not signal PID {pid}: {error}"))
}

#[cfg(windows)]
pub(super) fn terminate_windows_process(pid: u32) -> std::io::Result<()> {
    use std::io;
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};

    use windows_sys::Win32::Foundation::{ERROR_INVALID_PARAMETER, WAIT_OBJECT_0};
    use windows_sys::Win32::System::Threading::{
        OpenProcess, PROCESS_SYNCHRONIZE, PROCESS_TERMINATE, TerminateProcess, WaitForSingleObject,
    };

    // SAFETY: OpenProcess takes a PID and returns a handle owned by the caller on success.
    let handle = unsafe { OpenProcess(PROCESS_SYNCHRONIZE | PROCESS_TERMINATE, 0, pid) };
    if handle.is_null() {
        let error = io::Error::last_os_error();
        return if pid != 0 && error.raw_os_error() == Some(ERROR_INVALID_PARAMETER as i32) {
            Ok(())
        } else {
            Err(error)
        };
    }
    // SAFETY: The successful OpenProcess call returned an owned, non-null handle.
    let handle = unsafe { OwnedHandle::from_raw_handle(handle) };
    // SAFETY: The owned handle is open with PROCESS_TERMINATE access.
    if unsafe { TerminateProcess(handle.as_raw_handle(), 1) } != 0 {
        return Ok(());
    }
    let error = io::Error::last_os_error();
    // A parent such as a Python venv launcher can exit when we terminate its child.
    // SAFETY: The owned handle is open with PROCESS_SYNCHRONIZE access.
    if unsafe { WaitForSingleObject(handle.as_raw_handle(), 0) } == WAIT_OBJECT_0 {
        return Ok(());
    }
    Err(error)
}
