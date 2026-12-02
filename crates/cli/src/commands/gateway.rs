// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::net::SocketAddr;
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

use crate::error::CliError;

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
    /// Stop the gateway process listening at the configured loopback endpoint.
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
        GatewaySubcommand::Stop { force } => stop(stop_bind(server), force),
    }
}

const STOP_TIMEOUT: Duration = Duration::from_secs(5);
const STOP_POLL_INTERVAL: Duration = Duration::from_millis(50);
const RELAY_PROCESS_NAMES: &[&str] = &["nemo-relay", "nemo-relay-pinned"];

pub(super) fn stop_bind(server: &ServerArgs) -> SocketAddr {
    server
        .bind
        .unwrap_or_else(|| crate::configuration::GatewayConfig::default().bind)
}

fn stop(bind: SocketAddr, force: bool) -> Result<ExitCode, CliError> {
    validate_stop_bind(bind)?;
    let Some(target) = resolve_relay_listener(bind)? else {
        return Ok(ExitCode::SUCCESS);
    };

    // Resolve again immediately before signaling. This avoids acting on a PID that stopped owning
    // the endpoint between discovery and action.
    let Some(current) = resolve_relay_listener(bind)? else {
        return Ok(ExitCode::SUCCESS);
    };
    if current.pid != target.pid {
        return Err(CliError::Launch(format!(
            "gateway listener at {bind} changed from PID {} to PID {} before shutdown",
            target.pid, current.pid
        )));
    }

    signal_process(target.pid, force).map_err(|error| {
        CliError::Launch(format!(
            "failed to stop gateway process {} at {bind}: {error}",
            target.pid
        ))
    })?;

    wait_for_listener_exit(bind, target.pid)?;
    Ok(ExitCode::SUCCESS)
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

fn resolve_relay_listener(bind: SocketAddr) -> Result<Option<Process>, CliError> {
    let listeners = listeners::get_all().map_err(|error| {
        CliError::Launch(format!(
            "failed to resolve the gateway process listening at {bind}: {error}"
        ))
    })?;
    select_relay_listener(bind, listeners)
}

pub(super) fn select_relay_listener(
    bind: SocketAddr,
    listeners: impl IntoIterator<Item = Listener>,
) -> Result<Option<Process>, CliError> {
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
    if !is_relay_process(&first.process) {
        return Err(CliError::Launch(format!(
            "refusing to stop non-Relay process '{}' at {bind}",
            first.process.name
        )));
    }
    Ok(Some(first.process))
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
        match resolve_relay_listener(bind)? {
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
pub(super) fn signal_process(pid: u32, force: bool) -> Result<(), String> {
    let system = System::new_with_specifics(
        RefreshKind::nothing().with_processes(ProcessRefreshKind::nothing().without_tasks()),
    );
    let root = Pid::from_u32(pid);
    if cfg!(windows) || force {
        signal_descendants(&system, root)?;
    }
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
