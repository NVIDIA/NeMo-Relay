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
struct WorkerSelection {
    published: Weak<WorkerProcess>,
    preparing_initial: Weak<WorkerProcess>,
    preparing_replacement: Weak<WorkerProcess>,
}

impl WorkerSelection {
    fn gate_worker(&self) -> Option<Arc<WorkerProcess>> {
        let preparing = self.preparing_replacement.upgrade().filter(|worker| {
            REGISTERING_WORKER.with(|origin| {
                origin
                    .borrow()
                    .as_ref()
                    .is_some_and(|state| Arc::ptr_eq(state, &worker.host_state))
            })
        });
        preparing
            .or_else(|| self.published.upgrade())
            .or_else(|| self.preparing_initial.upgrade())
    }
}

pub(super) struct WorkerDispatch {
    // None closes dispatch permanently.
    current: Mutex<Option<WorkerSelection>>,
    pub(super) gates: Mutex<HashMap<WorkerGateSpec, Weak<WorkerGateRegistration>>>,
}

impl Default for WorkerDispatch {
    fn default() -> Self {
        Self {
            current: Mutex::new(Some(WorkerSelection::default())),
            gates: Mutex::default(),
        }
    }
}

impl WorkerDispatch {
    pub(super) fn current(&self) -> Option<Arc<WorkerProcess>> {
        self.current.lock().ok()?.as_ref()?.published.upgrade()
    }

    pub(super) fn selected_gate(
        &self,
        spec: &WorkerGateSpec,
    ) -> Option<(Arc<WorkerProcess>, OwnedWorkerGate)> {
        let selected = self.current.lock().ok()?;
        let selection = selected.as_ref()?;
        let worker = selection.gate_worker()?;
        // Keep published declarative gates in force through replacement registration.
        if let Some(published) = selection.published.upgrade()
            && !Arc::ptr_eq(&published, &worker)
            && published
                .host_state
                .startup_gates
                .get()
                .is_some_and(|gates| gates.contains(spec))
            && let Some(gate) = published.host_state.owned_gate(spec)
        {
            return Some((published, gate));
        }
        let gate = worker.host_state.owned_gate(spec)?;
        Some((worker, gate))
    }

    pub(super) fn prepare_initial_gates(&self, worker: &Arc<WorkerProcess>) {
        if let Some(selected) = self.current.lock().expect("worker dispatch lock").as_mut() {
            selected.preparing_initial = Arc::downgrade(worker);
        }
    }

    pub(super) fn prepare_replacement_gates(&self, worker: &Arc<WorkerProcess>) {
        if let Some(selected) = self.current.lock().expect("worker dispatch lock").as_mut() {
            selected.preparing_replacement = Arc::downgrade(worker);
        }
    }

    pub(super) fn publish_replacement(
        &self,
        previous: &WorkerProcess,
        candidate: &Arc<WorkerProcess>,
    ) -> crate::Result<()> {
        let current_plan = previous.registrations.get().map(Vec::as_slice);
        let replacement_plan = candidate.registrations.get().map(Vec::as_slice);
        if !same_registration_plan(current_plan, replacement_plan)
            || candidate.host_state.startup_gates.get() != previous.host_state.startup_gates.get()
        {
            return Err(PluginError::RegistrationFailed(
                "replacement worker returned different registrations".into(),
            ));
        }
        if !candidate.is_running().unwrap_or(false) {
            return Err(PluginError::RegistrationFailed(
                "replacement worker exited before activation".into(),
            ));
        }
        self.publish(candidate)
    }

    pub(super) fn publish(&self, process: &Arc<WorkerProcess>) -> crate::Result<()> {
        let mut selected = self.current.lock().expect("worker dispatch lock");
        let target = selected.as_mut().ok_or_else(|| {
            PluginError::RegistrationFailed("worker activation is closing".into())
        })?;
        target.published = Arc::downgrade(process);
        target.preparing_initial = Weak::new();
        target.preparing_replacement = Weak::new();
        Ok(())
    }

    pub(super) fn clear(&self) {
        *self.current.lock().expect("worker dispatch lock") = None;
    }

    pub(super) fn is_ready(&self) -> bool {
        let Ok(selected) = self.current.lock() else {
            return false;
        };
        selected
            .as_ref()
            .and_then(|selection| selection.published.upgrade())
            .is_some_and(|worker| {
                worker.is_running().unwrap_or(false) && worker.host_state.gates_are_ready()
            })
    }

    pub(super) fn callback(&self) -> FlowResult<WorkerPluginCallback> {
        self.current()
            .filter(|worker| {
                worker.is_running().unwrap_or(false) && worker.host_state.gates_are_ready()
            })
            .map(|worker| worker.clone_for_callback())
            .ok_or_else(|| FlowError::Internal("required plugin worker is unavailable".into()))
    }
}

fn same_registration_plan(left: Option<&[Registration]>, right: Option<&[Registration]>) -> bool {
    fn by_surface(registrations: &[Registration]) -> Vec<&Registration> {
        let mut ordered: Vec<_> = registrations.iter().collect();
        ordered.sort_by_key(|registration| registration.surface);
        ordered
    }

    left.map(by_surface) == right.map(by_surface)
}

impl WorkerProcess {
    pub(super) fn is_running(&self) -> io::Result<bool> {
        let mut process = self
            .process
            .lock()
            .map_err(|_| io::Error::other("worker process lock poisoned"))?;
        match process.as_mut() {
            #[cfg(unix)]
            Some(child) => {
                use rustix::process::{Pid, WaitId, WaitIdOptions, waitid};

                // Keep the group leader waitable until cleanup signals its process group.
                rustix::io::retry_on_intr(|| {
                    waitid(
                        WaitId::Pid(Pid::from_child(child)),
                        WaitIdOptions::EXITED | WaitIdOptions::NOHANG | WaitIdOptions::NOWAIT,
                    )
                })
                // Darwin can report a job-control stop even with EXITED set.
                .map(|status| {
                    !status
                        .is_some_and(|status| status.exited() || status.killed() || status.dumped())
                })
                .map_err(Into::into)
            }
            #[cfg(not(unix))]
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
    cleanup_unverified: bool,
}

impl WorkerSupervisor {
    pub(super) fn start(
        initial: Arc<WorkerProcess>,
        dispatch: Arc<WorkerDispatch>,
        source: WorkerSource,
    ) -> crate::Result<Self> {
        let (stop, stopped) = watch::channel(false);
        let (wake, wakeup) = mpsc::channel();
        let (start, started) = mpsc::channel();
        let worker = initial.clone();
        let target = dispatch.clone();
        let thread = thread::Builder::new()
            .name("nemo-relay-worker-supervisor".into())
            .spawn(move || {
                if started.recv().is_ok() {
                    match std::panic::catch_unwind(AssertUnwindSafe(|| {
                        supervise(worker, target.clone(), source, stopped, wakeup)
                    })) {
                        Ok(exit) => exit,
                        Err(panic) => {
                            target.clear();
                            std::panic::resume_unwind(panic);
                        }
                    }
                } else {
                    SupervisorExit {
                        outcome: DynamicPluginTeardownOutcome::success(),
                        pending_cleanup: None,
                    }
                }
            })
            .map_err(|error| {
                dispatch.clear();
                PluginError::RegistrationFailed(format!("start worker supervisor: {error}"))
            })?;
        if let Err(error) = dispatch.publish(&initial) {
            drop(start);
            let _ = thread.join();
            return Err(error);
        }
        start
            .send(())
            .expect("worker supervisor waits for publication");
        Ok(Self {
            stop,
            wake,
            thread: Some(thread),
            pending_cleanup: None,
            cleanup_unverified: false,
        })
    }

    pub(super) fn stop(&mut self) -> DynamicPluginTeardownOutcome {
        if let Some(thread) = self.thread.take() {
            self.stop.send_replace(true);
            let _ = self.wake.send(());
            match thread.join() {
                Ok(exit) => {
                    self.pending_cleanup = exit.pending_cleanup;
                    return exit.outcome;
                }
                Err(_) => self.cleanup_unverified = true,
            }
        }
        if self.cleanup_unverified {
            let mut outcome = DynamicPluginTeardownOutcome::success();
            outcome.record_error(
                "worker supervisor panicked before cleanup was verified",
                false,
            );
            return outcome;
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
        if !retry_cleanup(&current.plugin_kind, &stop, &wake, || {
            current.shutdown_checked(WorkerShutdown::Crashed)
        }) {
            break;
        }
        if ready_since.elapsed() >= STABLE_WORKER_TIME {
            delay = INITIAL_RESTART_DELAY;
        }
        match retry_replacement(&source, &dispatch, &stop, &wake, &current, &mut delay) {
            Ok(Some(replacement)) => {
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

pub(super) fn retry_cleanup(
    plugin_id: &str,
    stop: &watch::Receiver<bool>,
    wake: &mpsc::Receiver<()>,
    mut cleanup: impl FnMut() -> DynamicPluginTeardownOutcome,
) -> bool {
    let mut delay = INITIAL_RESTART_DELAY;
    while !*stop.borrow() {
        let cleanup = cleanup();
        if !cleanup.errors.is_empty() {
            log::warn!(
                target: "nemo_relay.worker",
                event = "worker_recovery_cleanup_failed",
                plugin_id = plugin_id,
                failure_count = cleanup.errors.len();
                "Worker cleanup during recovery reported errors"
            );
        }
        if cleanup.safe_to_unload {
            return true;
        }
        if wake.recv_timeout(delay) == Err(mpsc::RecvTimeoutError::Disconnected) {
            break;
        }
        delay = (delay * 2).min(MAX_RESTART_DELAY);
    }
    false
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
            Ok(replacement) => return Ok(Some(replacement)),
            Err(RestartError::Cleanup(exit)) => {
                let candidate = exit
                    .pending_cleanup
                    .as_ref()
                    .expect("unsafe cleanup retains worker");
                if !retry_cleanup(&candidate.plugin_kind, stop, wake, || {
                    candidate.shutdown_checked(WorkerShutdown::Unpublished)
                }) {
                    return Err(exit);
                }
            }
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
    // A staged command already owns the verified executable and its dependencies.
    if source.command.is_none()
        && let Some(trust) = &source.trust.policy
    {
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
        if let Some(view) = previous.host_state.registration_discovery.get() {
            let _ = replacement
                .host_state
                .registration_discovery
                .set(view.clone());
        }
        replacement
            .host_state
            .restore_gates_from(&previous.host_state)?;
        dispatch.prepare_replacement_gates(&replacement);
        startup(
            &replacement.runtime.handle(),
            Some(stop),
            replacement.prepare_registrations(),
        )??;
        if *stop.borrow() {
            return Err(PluginError::RegistrationFailed(
                "worker activation is closing".into(),
            ));
        }
        dispatch.publish_replacement(previous, &replacement)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn registration_plan_preserves_order_within_each_surface() {
        let register = |surface: RegistrationSurface, name: &str| Registration {
            local_name: name.into(),
            surface: surface as i32,
            priority: 5,
            break_chain: false,
        };
        let first = register(RegistrationSurface::ToolRequestIntercept, "first");
        let second = register(RegistrationSurface::ToolRequestIntercept, "second");
        let subscriber = register(RegistrationSurface::Subscriber, "observer");
        let previous = vec![first.clone(), subscriber.clone(), second.clone()];
        let mut replacement = vec![subscriber, first, second];
        assert!(same_registration_plan(Some(&previous), Some(&replacement)));
        replacement.swap(1, 2);
        assert!(!same_registration_plan(Some(&previous), Some(&replacement)));
        replacement.swap(1, 2);
        replacement[1].priority += 1;
        assert!(!same_registration_plan(Some(&previous), Some(&replacement)));
        replacement[1].priority -= 1;
        replacement[1].break_chain = true;
        assert!(!same_registration_plan(Some(&previous), Some(&replacement)));
    }

    #[test]
    fn supervisor_join_failure_stays_unsafe_on_retry() {
        let (stop, _stopped) = watch::channel(false);
        let (wake, _wakeup) = mpsc::channel();
        let mut supervisor = WorkerSupervisor {
            stop,
            wake,
            thread: Some(thread::spawn(|| panic!("supervisor test panic"))),
            pending_cleanup: None,
            cleanup_unverified: false,
        };
        assert!(!supervisor.stop().safe_to_unload);
        assert!(!supervisor.stop().safe_to_unload);
    }
}
