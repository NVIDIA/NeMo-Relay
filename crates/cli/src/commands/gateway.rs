// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::HashSet;
use std::error::Error;
use std::fmt;
use std::io::Write;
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
            let outcome = stop(stop_endpoint(server)?, force)?;
            report(&outcome, &mut std::io::stdout(), &mut std::io::stderr());
            Ok(ExitCode::SUCCESS)
        }
    }
}

const STOP_TIMEOUT: Duration = Duration::from_secs(5);
const STOP_POLL_INTERVAL: Duration = Duration::from_millis(50);
const RELAY_PROCESS_NAMES: &[&str] = &["nemo-relay", "nemo-relay-pinned"];
#[cfg(feature = "__test-cli-port-override")]
const TEST_DEFAULT_STOP_BIND_ENV: &str = "NEMO_RELAY_TEST_GATEWAY_STOP_DEFAULT_BIND";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StopEndpoint {
    Explicit(SocketAddr),
    Automatic {
        default: SocketAddr,
        managed: SocketAddr,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct GatewayProcess {
    pub(super) bind: SocketAddr,
    pub(super) pid: u32,
}

#[derive(Debug)]
enum StopOutcome {
    StoppedListening(GatewayProcess),
    NotListening(StopEndpoint),
}

impl fmt::Display for StopOutcome {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::StoppedListening(GatewayProcess { bind, pid }) => {
                write!(
                    formatter,
                    "Gateway process {pid} stopped listening at {bind}."
                )
            }
            Self::NotListening(StopEndpoint::Explicit(bind)) => write!(
                formatter,
                "No gateway is listening at {bind}. No process was stopped."
            ),
            Self::NotListening(StopEndpoint::Automatic { default, managed }) => write!(
                formatter,
                "No gateway is listening at {default} or {managed}. No process was stopped."
            ),
        }
    }
}

fn report(outcome: &StopOutcome, stdout: &mut impl Write, stderr: &mut impl Write) {
    if let Err(error) = writeln!(stdout, "{outcome}").and_then(|()| stdout.flush()) {
        let _ = writeln!(
            stderr,
            "warning: failed to write the gateway stop result to stdout: {error}"
        );
    }
}

pub(super) fn stop_endpoint(server: &ServerArgs) -> Result<StopEndpoint, CliError> {
    match server.bind {
        Some(bind) => Ok(StopEndpoint::Explicit(bind)),
        None => Ok(StopEndpoint::Automatic {
            default: default_stop_bind()?,
            managed: crate::mcp::persistent_gateway_bind()?,
        }),
    }
}

fn default_stop_bind() -> Result<SocketAddr, CliError> {
    #[cfg(feature = "__test-cli-port-override")]
    if let Some(bind) = crate::mcp::test_bind_override(TEST_DEFAULT_STOP_BIND_ENV)? {
        return Ok(bind);
    }
    Ok(crate::configuration::GatewayConfig::default().bind)
}

type LookupResult = Result<HashSet<Listener>, Box<dyn Error>>;

impl StopEndpoint {
    fn resolve(
        self,
        lookup: impl FnOnce() -> LookupResult,
    ) -> Result<Option<GatewayProcess>, CliError> {
        match self {
            Self::Explicit(bind) => {
                let listeners = lookup().map_err(|error| {
                    CliError::Launch(format!(
                        "failed to resolve the gateway process listening at {bind}: {error}"
                    ))
                })?;
                select_relay_listener(bind, &listeners)
            }
            Self::Automatic { default, managed } => {
                // Compare both endpoints in the same snapshot. Custom ports require --bind.
                let listeners = lookup().map_err(|error| {
                    CliError::Launch(format!(
                        "failed to resolve gateway processes at {default} and {managed}: {error}"
                    ))
                })?;
                let candidate = |bind| -> Result<_, CliError> {
                    let owner = listener_owner(bind, &listeners)?;
                    Ok(owner
                        .filter(|process| is_relay_process(process))
                        .map(|process| GatewayProcess {
                            bind,
                            pid: process.pid,
                        }))
                };
                match (candidate(default)?, candidate(managed)?) {
                    (Some(a), Some(b)) if a.pid != b.pid => Err(CliError::Launch(format!(
                        "Multiple gateways are listening. No process was stopped.\n\
                         Run `nemo-relay --bind {default} gateway stop` (PID {}) or \
                         `nemo-relay --bind {managed} gateway stop` (PID {}).",
                        a.pid, b.pid
                    ))),
                    (first, second) => Ok(first.or(second)),
                }
            }
        }
    }
}

pub(super) fn confirm_relay_listener(
    endpoint: StopEndpoint,
    mut lookup: impl FnMut() -> LookupResult,
) -> Result<Option<GatewayProcess>, CliError> {
    match endpoint {
        StopEndpoint::Explicit(bind) => validate_stop_bind(bind)?,
        StopEndpoint::Automatic { default, managed } => {
            validate_stop_bind(default)?;
            validate_stop_bind(managed)?;
        }
    }
    let Some(target) = endpoint.resolve(&mut lookup)? else {
        return Ok(None);
    };

    // Recheck uniqueness and ownership immediately before signaling. Never switch targets.
    let Some(current) = endpoint.resolve(&mut lookup)? else {
        return Ok(None);
    };
    if current != target {
        return Err(CliError::Launch(format!(
            "gateway listener at {} changed from PID {} to PID {} at {} before shutdown",
            target.bind, target.pid, current.pid, current.bind
        )));
    }
    Ok(Some(target))
}

fn stop(endpoint: StopEndpoint, force: bool) -> Result<StopOutcome, CliError> {
    let Some(target) = confirm_relay_listener(endpoint, listeners::get_all)? else {
        return Ok(StopOutcome::NotListening(endpoint));
    };

    signal_process(target.pid, force).map_err(|error| {
        CliError::Launch(format!(
            "failed to stop gateway process {} at {}: {error}",
            target.pid, target.bind
        ))
    })?;

    wait_for_listener_exit(target.bind, target.pid)?;
    Ok(StopOutcome::StoppedListening(target))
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
        match StopEndpoint::Explicit(bind).resolve(listeners::get_all)? {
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
