// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::io;
use std::sync::{Weak, mpsc};
use std::thread::{self, JoinHandle};

use super::*;

const EXIT_POLL_INTERVAL: Duration = Duration::from_millis(100);
const INITIAL_RESTART_DELAY: Duration = Duration::from_millis(250);
const MAX_RESTART_DELAY: Duration = Duration::from_secs(5);
const STABLE_WORKER_TIME: Duration = Duration::from_secs(30);

/// A snapshot of the required worker components in a plugin host.
#[derive(Clone, Default)]
pub struct RequiredWorkerHealth {
    workers: Vec<Weak<WorkerDispatch>>,
}

impl RequiredWorkerHealth {
    pub(super) fn add(&mut self, worker: &WorkerPluginInstance) {
        if worker
            .supervisor
            .lock()
            .expect("worker supervisor lock")
            .is_some()
        {
            self.workers.push(Arc::downgrade(&worker.dispatch));
        }
    }

    /// Returns whether all required worker components can accept callbacks.
    pub fn is_ready(&self) -> bool {
        self.workers
            .iter()
            .all(|worker| worker.upgrade().is_some_and(|dispatch| dispatch.is_ready()))
    }
}

#[derive(Default)]
pub(super) struct WorkerDispatch {
    current: Mutex<Weak<WorkerProcess>>,
    pub(super) gates: Mutex<HashMap<WorkerGateSpec, Weak<WorkerGateRegistration>>>,
}

impl WorkerDispatch {
    pub(super) fn current(&self) -> Option<Arc<WorkerProcess>> {
        self.current.lock().ok()?.upgrade()
    }

    fn publish(&self, process: &Arc<WorkerProcess>) {
        *self.current.lock().expect("worker dispatch lock") = Arc::downgrade(process);
    }

    pub(super) fn clear(&self) {
        *self.current.lock().expect("worker dispatch lock") = Weak::new();
    }

    fn is_ready(&self) -> bool {
        self.current()
            .is_some_and(|worker| worker.is_running().unwrap_or(false))
    }

    pub(super) fn callback(&self) -> FlowResult<WorkerPluginCallback> {
        self.current()
            .filter(|worker| worker.is_running().unwrap_or(false))
            .map(|worker| worker.clone_for_callback())
            .ok_or_else(|| FlowError::Internal("required plugin worker is unavailable".into()))
    }
}

impl WorkerProcess {
    pub(super) fn is_running(&self) -> io::Result<bool> {
        let mut process = self
            .process
            .lock()
            .map_err(|_| io::Error::other("worker process lock poisoned"))?;
        match process.as_mut() {
            Some(child) => child.try_wait().map(|status| status.is_none()),
            None => Ok(false),
        }
    }
}

pub(super) struct WorkerSupervisor {
    stop: watch::Sender<bool>,
    wake: mpsc::Sender<()>,
    thread: Option<JoinHandle<SupervisorExit>>,
    pending_cleanup: Option<Arc<WorkerProcess>>,
}

impl WorkerSupervisor {
    pub(super) fn start(
        initial: Arc<WorkerProcess>,
        dispatch: Arc<WorkerDispatch>,
        source: WorkerSource,
    ) -> crate::Result<Self> {
        let (stop, stopped) = watch::channel(false);
        let (wake, wakeup) = mpsc::channel();
        dispatch.publish(&initial);
        let thread = thread::Builder::new()
            .name("nemo-relay-worker-supervisor".into())
            .spawn(move || supervise(initial, dispatch, source, stopped, wakeup))
            .map_err(|error| {
                PluginError::RegistrationFailed(format!("start worker supervisor: {error}"))
            })?;
        Ok(Self {
            stop,
            wake,
            thread: Some(thread),
            pending_cleanup: None,
        })
    }

    pub(super) fn stop(&mut self) -> DynamicPluginTeardownOutcome {
        if let Some(thread) = self.thread.take() {
            self.stop.send_replace(true);
            let _ = self.wake.send(());
            return match thread.join() {
                Ok(exit) => {
                    self.pending_cleanup = exit.pending_cleanup;
                    exit.outcome
                }
                Err(_) => {
                    let mut outcome = DynamicPluginTeardownOutcome::success();
                    outcome.record_error("worker supervisor panicked", false);
                    outcome
                }
            };
        }
        let Some(worker) = self.pending_cleanup.take() else {
            return DynamicPluginTeardownOutcome::success();
        };
        let exit = SupervisorExit::shutdown(worker, WorkerShutdown::Unpublished);
        self.pending_cleanup = exit.pending_cleanup;
        exit.outcome
    }
}

struct SupervisorExit {
    outcome: DynamicPluginTeardownOutcome,
    pending_cleanup: Option<Arc<WorkerProcess>>,
}

impl SupervisorExit {
    fn shutdown(worker: Arc<WorkerProcess>, mode: WorkerShutdown) -> Self {
        worker
            .host_state
            .cleanup_conditional_middleware_guardrails();
        let outcome = worker.shutdown_checked(mode);
        Self {
            pending_cleanup: (!outcome.safe_to_unload).then_some(worker),
            outcome,
        }
    }
}

enum RestartError {
    Retry(PluginError),
    Cleanup(SupervisorExit),
}

fn supervise(
    mut current: Arc<WorkerProcess>,
    dispatch: Arc<WorkerDispatch>,
    source: WorkerSource,
    stop: watch::Receiver<bool>,
    wake: mpsc::Receiver<()>,
) -> SupervisorExit {
    let mut ready_since = std::time::Instant::now();
    let mut delay = INITIAL_RESTART_DELAY;
    while wait_for_exit(&current, &stop, &wake) {
        log::warn!(
            target: "nemo_relay.worker",
            event = "worker_exited",
            plugin_id = source.spec.plugin_id.as_str();
            "Worker process exited. Relay will try to restart it"
        );
        let cleanup = current.shutdown_checked(WorkerShutdown::Crashed);
        if !cleanup.errors.is_empty() {
            log::warn!(
                target: "nemo_relay.worker",
                event = "crashed_worker_cleanup_failed",
                plugin_id = source.spec.plugin_id.as_str(),
                failure_count = cleanup.errors.len();
                "Crashed worker cleanup failed"
            );
        }
        if !cleanup.safe_to_unload {
            // Keep ownership until shutdown can retry cleanup.
            let _ = wake.recv();
            break;
        }
        if ready_since.elapsed() >= STABLE_WORKER_TIME {
            delay = INITIAL_RESTART_DELAY;
        }
        match retry_replacement(&source, &dispatch, &stop, &wake, &current, &mut delay) {
            Ok(Some(replacement)) => {
                dispatch.publish(&replacement);
                current
                    .host_state
                    .cleanup_conditional_middleware_guardrails();
                current = replacement;
                ready_since = std::time::Instant::now();
                log::info!(
                    target: "nemo_relay.worker",
                    event = "worker_recovered",
                    plugin_id = source.spec.plugin_id.as_str();
                    "Worker process recovered"
                );
            }
            Ok(None) => break,
            Err(exit) => {
                dispatch.clear();
                current
                    .host_state
                    .cleanup_conditional_middleware_guardrails();
                return exit;
            }
        }
    }
    dispatch.clear();
    let mode = match current.is_running() {
        Ok(false) => WorkerShutdown::Unpublished,
        _ => WorkerShutdown::Graceful,
    };
    SupervisorExit::shutdown(current, mode)
}

fn wait_for_exit(
    current: &WorkerProcess,
    stop: &watch::Receiver<bool>,
    wake: &mpsc::Receiver<()>,
) -> bool {
    while !*stop.borrow() {
        match current.is_running() {
            Ok(false) => return true,
            Ok(true) => {}
            Err(error) => {
                log::warn!(
                    target: "nemo_relay.worker",
                    event = "worker_process_status_failed",
                    plugin_id = current.plugin_kind.as_str(),
                    error_kind = format!("{:?}", error.kind()).as_str();
                    "Could not check worker process status"
                );
            }
        }
        if wake.recv_timeout(EXIT_POLL_INTERVAL) == Err(mpsc::RecvTimeoutError::Disconnected) {
            break;
        }
    }
    false
}

fn retry_replacement(
    source: &WorkerSource,
    dispatch: &Arc<WorkerDispatch>,
    stop: &watch::Receiver<bool>,
    wake: &mpsc::Receiver<()>,
    previous: &WorkerProcess,
    delay: &mut Duration,
) -> Result<Option<Arc<WorkerProcess>>, SupervisorExit> {
    while !*stop.borrow() {
        if wake.recv_timeout(*delay) == Err(mpsc::RecvTimeoutError::Disconnected) {
            break;
        }
        if *stop.borrow() {
            break;
        }
        *delay = (*delay * 2).min(MAX_RESTART_DELAY);
        match restart(source, dispatch, stop, previous) {
            Ok(replacement) if !*stop.borrow() => return Ok(Some(replacement)),
            Ok(replacement) => {
                let exit = SupervisorExit::shutdown(replacement, WorkerShutdown::Unpublished);
                return if exit.outcome.errors.is_empty() {
                    Ok(None)
                } else {
                    Err(exit)
                };
            }
            Err(RestartError::Cleanup(exit)) => return Err(exit),
            Err(RestartError::Retry(error)) if !*stop.borrow() => {
                log::warn!(
                    target: "nemo_relay.worker",
                    event = "worker_restart_failed",
                    plugin_id = source.spec.plugin_id.as_str();
                    "Worker restart failed: {error}"
                );
            }
            Err(RestartError::Retry(_)) => break,
        }
    }
    Ok(None)
}

fn restart(
    source: &WorkerSource,
    dispatch: &Arc<WorkerDispatch>,
    stop: &watch::Receiver<bool>,
    previous: &WorkerProcess,
) -> Result<Arc<WorkerProcess>, RestartError> {
    if let Some(trust) = &source.trust {
        let manifest = trust
            .manifest_for_load(&source.spec.manifest_ref, &mut Vec::new())
            .map_err(RestartError::Retry)?;
        if manifest.is_none() {
            return Err(RestartError::Retry(PluginError::RegistrationFailed(
                "replacement worker did not meet the host trust policy".into(),
            )));
        }
    }
    let replacement =
        launch_worker_process(source, dispatch, Some(stop)).map_err(RestartError::Retry)?;
    let result = (|| {
        if diagnostics_have_errors(&replacement.validation_diagnostics)
            || replacement.allows_multiple_components != previous.allows_multiple_components
        {
            return Err(PluginError::RegistrationFailed(
                "replacement worker validation failed".into(),
            ));
        }
        startup(
            &replacement.runtime.handle(),
            Some(stop),
            replacement.prepare_registrations(),
        )??;
        let read_gates = |worker: &WorkerProcess| {
            worker
                .host_state
                .gate_specs()
                .map_err(|error| PluginError::RegistrationFailed(error.to_string()))
        };
        if replacement.registrations.get() != previous.registrations.get()
            || read_gates(&replacement)? != read_gates(previous)?
        {
            return Err(PluginError::RegistrationFailed(
                "replacement worker returned different registrations".into(),
            ));
        }
        if !replacement.is_running().unwrap_or(false) {
            return Err(PluginError::RegistrationFailed(
                "replacement worker exited before activation".into(),
            ));
        }
        Ok(())
    })();
    if let Err(error) = result {
        let exit = SupervisorExit::shutdown(replacement, WorkerShutdown::Unpublished);
        if !exit.outcome.errors.is_empty() {
            log::warn!(
                target: "nemo_relay.worker",
                event = "replacement_worker_cleanup_failed",
                plugin_id = source.spec.plugin_id.as_str(),
                failure_count = exit.outcome.errors.len();
                "Replacement worker cleanup failed"
            );
        }
        return if exit.outcome.safe_to_unload {
            Err(RestartError::Retry(error))
        } else {
            Err(RestartError::Cleanup(exit))
        };
    }
    Ok(replacement)
}

/// Interrupt startup RPCs when the owner closes, so a stalled worker cannot delay teardown.
pub(super) fn startup<F>(
    runtime: &tokio::runtime::Handle,
    stop: Option<&watch::Receiver<bool>>,
    future: F,
) -> crate::Result<F::Output>
where
    F: Future + Send,
    F::Output: Send,
{
    block_on_handle(runtime, async move {
        let Some(stop) = stop else {
            return Ok(future.await);
        };
        let mut stop = stop.clone();
        tokio::select! {
            biased;
            _ = stop.wait_for(|stopped| *stopped) => {
                Err(PluginError::RegistrationFailed("worker activation is closing".into()))
            }
            value = future => Ok(value),
        }
    })
}
