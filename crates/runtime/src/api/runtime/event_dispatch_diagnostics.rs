// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::num::NonZeroU64;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use nemo_relay_diagnostics::{
    ComponentOwner, ComponentRecorder, ComponentRegistration, DiagnosticAvailability,
    DiagnosticOutcome, Diagnostics, ExtensionHandle, ExtensionRegistration, FailureClass,
    Observation, RecordOutcome,
};

const ADMISSION_RETRY_INTERVAL: Duration = Duration::from_secs(1);

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum Failure {
    Start,
    EnqueueDispatcherUnavailable,
    EnqueueDisconnected,
    TransformRuntimeUnavailable,
    TransformPanic,
    SubscriberPanic,
}

#[derive(Clone, Copy)]
enum Operation {
    Start,
    Enqueue,
    Transform,
    Subscriber,
}

impl Operation {
    const ALL: [Self; 4] = [
        Self::Start,
        Self::Enqueue,
        Self::Transform,
        Self::Subscriber,
    ];

    fn registration(self) -> ExtensionRegistration<'static> {
        let (name, description, allowed_classes): (_, _, &[_]) = match self {
            Self::Start => (
                "start_failed",
                "Start the event dispatcher",
                &[FailureClass::Unavailable],
            ),
            Self::Enqueue => (
                "enqueue_failed",
                "Submit an event to the dispatcher",
                &[FailureClass::Unavailable],
            ),
            Self::Transform => (
                "transform_failed",
                "Apply a required event transform",
                &[FailureClass::Unavailable, FailureClass::ExecutionFailed],
            ),
            Self::Subscriber => (
                "subscriber_callback_failed",
                "Deliver an event to an individual subscriber",
                &[FailureClass::ExecutionFailed],
            ),
        };
        ExtensionRegistration {
            namespace: "event_dispatch",
            name,
            description,
            allowed_classes,
            outcome: DiagnosticOutcome::Failure,
        }
    }
}

impl Failure {
    fn observation(self) -> (Operation, FailureClass, &'static str) {
        match self {
            Self::Start => (
                Operation::Start,
                FailureClass::Unavailable,
                "Subscriber dispatcher could not start",
            ),
            Self::EnqueueDispatcherUnavailable => (
                Operation::Enqueue,
                FailureClass::Unavailable,
                "Event could not be queued because the subscriber dispatcher failed to start",
            ),
            Self::EnqueueDisconnected => (
                Operation::Enqueue,
                FailureClass::Unavailable,
                "Event could not be queued because the subscriber dispatcher stopped",
            ),
            Self::TransformRuntimeUnavailable => (
                Operation::Transform,
                FailureClass::Unavailable,
                "Required event transform could not run because the middleware runtime was unavailable",
            ),
            Self::TransformPanic => (
                Operation::Transform,
                FailureClass::ExecutionFailed,
                "Required event transform panicked and the event was dropped",
            ),
            Self::SubscriberPanic => (
                Operation::Subscriber,
                FailureClass::ExecutionFailed,
                "Event subscriber panicked during delivery",
            ),
        }
    }
}

struct Recorder {
    owner: ComponentOwner,
    component: ComponentRecorder,
    codes: [Option<ExtensionHandle>; Operation::ALL.len()],
}

#[derive(Default)]
struct State {
    recorder: Option<Recorder>,
    retry_after: Option<Instant>,
    start_failure_recorded: bool,
    closed: bool,
}

/// One dispatcher generation's producer for a selected diagnostics context.
pub(super) struct DispatchDiagnostics {
    pid: u32,
    context: Option<Diagnostics>,
    state: Mutex<State>,
}

impl DispatchDiagnostics {
    pub(super) fn new(context: &Diagnostics) -> Self {
        Self {
            pid: std::process::id(),
            context: (context.reader().availability() == DiagnosticAvailability::Available)
                .then(|| context.clone()),
            state: Mutex::default(),
        }
    }

    pub(super) fn enabled(&self) -> bool {
        self.context.is_some()
    }

    pub(super) fn close(&self) {
        if !self.enabled() || self.pid != std::process::id() {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        state.closed = true;
        if let Some(recorder) = state.recorder.take() {
            let _ = recorder.owner.close();
        }
    }

    pub(super) fn record(&self, failure: Failure) {
        self.record_at(failure, Instant::now());
    }

    fn record_at(&self, failure: Failure, now: Instant) {
        let Some(context) = &self.context else {
            return;
        };
        if self.pid != std::process::id() {
            return;
        }
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state.closed || (failure == Failure::Start && state.start_failure_recorded) {
            return;
        }
        let (operation, class, detail) = failure.observation();
        let index = operation as usize;
        if state
            .recorder
            .as_ref()
            .and_then(|r| r.codes[index])
            .is_none()
            && state.retry_after.is_none_or(|deadline| now >= deadline)
        {
            state.retry_after = Some(now + ADMISSION_RETRY_INTERVAL);
            if state.recorder.is_none() {
                let Ok((owner, component)) = context.register_owned_component(
                    ComponentRegistration::new("runtime.event_dispatch", &[]),
                ) else {
                    return;
                };
                state.recorder = Some(Recorder {
                    owner,
                    component,
                    codes: [None; Operation::ALL.len()],
                });
            }
            if let Some(recorder) = &mut state.recorder {
                for operation in Operation::ALL {
                    let code = &mut recorder.codes[operation as usize];
                    if code.is_none() {
                        *code = recorder
                            .component
                            .register_extension(operation.registration())
                            .ok()
                            .flatten();
                    }
                }
            }
        }

        if let Some(recorder) = &state.recorder
            && let Some(code) = recorder.codes[index]
        {
            let result = recorder.component.record_without_projection_lazy(|| {
                Observation::extension(
                    code,
                    Some(class),
                    DiagnosticOutcome::Failure,
                    detail,
                    NonZeroU64::MIN,
                )
            });
            if failure == Failure::Start && matches!(result, Ok(RecordOutcome::Recorded(_))) {
                state.start_failure_recorded = true;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use nemo_relay_diagnostics::{DiagnosticLimits, DiagnosticsSettings};

    #[test]
    fn admission_recovers_after_the_retry_interval_and_closed_generations_are_inert() {
        let context = Diagnostics::from_settings(
            Diagnostics::default().source().clone(),
            DiagnosticsSettings {
                enabled: true,
                limits: DiagnosticLimits {
                    max_components: 1,
                    ..Default::default()
                },
            },
        )
        .unwrap();
        let dispatch = DispatchDiagnostics::new(&context);
        let occupied = context
            .register_component(ComponentRegistration::new("fixture", &[]))
            .unwrap();
        let now = Instant::now();
        dispatch.record_at(Failure::Start, now);
        drop(occupied);
        dispatch.record_at(Failure::Start, now + Duration::from_millis(999));

        let snapshot = || {
            context
                .snapshot(&Default::default())
                .unwrap()
                .to_snapshot()
                .unwrap()
        };
        let blocked = snapshot();
        assert_eq!(blocked.coverage.loss.components_rejected.value.get(), 1);
        assert!(blocked.events.is_empty());

        dispatch.record_at(Failure::Start, now + ADMISSION_RETRY_INTERVAL);
        dispatch.record_at(Failure::Start, now + ADMISSION_RETRY_INTERVAL);
        dispatch.close();
        dispatch.record_at(
            Failure::EnqueueDispatcherUnavailable,
            now + ADMISSION_RETRY_INTERVAL,
        );
        let recovered = snapshot();
        assert_eq!(recovered.components.len(), 1);
        assert!(recovered.components[0].closed_at.is_some());
        assert_eq!(recovered.events.len(), 1);
        assert_eq!(recovered.events[0].code(), "event_dispatch.start_failed");
        assert_eq!(recovered.events[0].count.get(), 1);
    }
}
