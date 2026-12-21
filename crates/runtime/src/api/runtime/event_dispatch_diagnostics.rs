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
    retry_after: [Option<Instant>; Operation::ALL.len()],
    component_retry_after: Option<Instant>,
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
        if state.recorder.is_none() {
            // Even registering the component could evict a retained row.
            if context.limits().max_extensions == 0 || context.limits().max_counters == 0 {
                return;
            }
            if state
                .component_retry_after
                .is_some_and(|deadline| now < deadline)
            {
                return;
            }
            let Ok((owner, component)) = context.register_owned_component(
                ComponentRegistration::new("runtime.event_dispatch", &[]),
            ) else {
                state.component_retry_after = Some(now + ADMISSION_RETRY_INTERVAL);
                return;
            };
            state.recorder = Some(Recorder {
                owner,
                component,
                codes: [None; Operation::ALL.len()],
            });
        }

        // An unavailable code must not delay a different failure on the same event.
        let State {
            recorder,
            retry_after,
            ..
        } = &mut *state;
        let recorder = recorder.as_mut().expect("dispatch component admitted");
        if recorder.codes[index].is_none()
            && retry_after[index].is_none_or(|deadline| now >= deadline)
        {
            recorder.codes[index] = recorder
                .component
                .register_extension(operation.registration())
                .ok()
                .flatten();
            retry_after[index] = Some(now + ADMISSION_RETRY_INTERVAL);
        }
        if let Some(code) = recorder.codes[index] {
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
#[path = "../../../tests/unit/event_dispatch_diagnostics_tests.rs"]
mod tests;
