// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::num::NonZeroU64;
use std::sync::Mutex;
use std::time::{Duration, Instant};

use nemo_relay_diagnostics::{
    ComponentRecorder, ComponentRegistration, DiagnosticAvailability, DiagnosticOutcome,
    Diagnostics, ExtensionHandle, ExtensionRegistration, FailureClass, Observation,
};

use crate::collector::CollectionIssue;

const ADMISSION_RETRY: Duration = Duration::from_secs(1);

pub(crate) enum PollingFailure {
    Inactive,
    OrdinalExhausted,
    Collection,
    ProcessDiscovery(CollectionIssue),
    ThreadPanic,
}

#[derive(Clone, Copy)]
enum Operation {
    Poll,
    Discover,
    Join,
}

impl Operation {
    const ALL: [Self; 3] = [Self::Poll, Self::Discover, Self::Join];

    fn registration(self) -> ExtensionRegistration<'static> {
        let (name, description, allowed_classes): (_, _, &[_]) = match self {
            Self::Poll => (
                "poll_failed",
                "Collect a periodic resource snapshot",
                &[
                    FailureClass::InvalidState,
                    FailureClass::ResourceExhausted,
                    FailureClass::ExecutionFailed,
                ],
            ),
            Self::Discover => (
                "process_discovery_failed",
                "Discover processes for a periodic resource snapshot",
                &[
                    FailureClass::PermissionDenied,
                    FailureClass::Unsupported,
                    FailureClass::Unavailable,
                ],
            ),
            Self::Join => (
                "polling_thread_panicked",
                "Join the resource metrics polling thread",
                &[FailureClass::ExecutionFailed],
            ),
        };
        ExtensionRegistration {
            namespace: "resource_metrics",
            name,
            description,
            allowed_classes,
            outcome: DiagnosticOutcome::Failure,
        }
    }
}

impl PollingFailure {
    fn observation(self) -> (Operation, FailureClass, &'static str) {
        match self {
            Self::Inactive => (
                Operation::Poll,
                FailureClass::InvalidState,
                "Resource metrics poll produced no snapshot because collection was unexpectedly inactive",
            ),
            Self::OrdinalExhausted => (
                Operation::Poll,
                FailureClass::ResourceExhausted,
                "Resource metrics poll produced no snapshot because sample order was exhausted",
            ),
            Self::Collection => (
                Operation::Poll,
                FailureClass::ExecutionFailed,
                "Resource metrics poll could not collect a snapshot",
            ),
            Self::ProcessDiscovery(issue) => {
                let (class, detail) = match issue {
                    CollectionIssue::PermissionDenied => (
                        FailureClass::PermissionDenied,
                        "Process enumeration was denied and process measurements are unavailable",
                    ),
                    CollectionIssue::Unsupported => (
                        FailureClass::Unsupported,
                        "Process enumeration is unsupported and process measurements are unavailable",
                    ),
                    _ => (
                        FailureClass::Unavailable,
                        "Process enumeration failed and process measurements are unavailable",
                    ),
                };
                (Operation::Discover, class, detail)
            }
            Self::ThreadPanic => (
                Operation::Join,
                FailureClass::ExecutionFailed,
                "Resource metrics polling thread panicked before shutdown completed",
            ),
        }
    }
}

struct Recorder {
    component: ComponentRecorder,
    codes: [Option<ExtensionHandle>; Operation::ALL.len()],
}

#[derive(Default)]
struct State {
    recorder: Option<Recorder>,
    retry_after: Option<Instant>,
}

pub(crate) struct PollingDiagnostics {
    context: Diagnostics,
    state: Mutex<State>,
}

impl PollingDiagnostics {
    pub(crate) fn new(context: &Diagnostics) -> Option<Self> {
        (context.reader().availability() == DiagnosticAvailability::Available).then(|| {
            let mut state = State::default();
            Self::admit_missing(context, &mut state, Instant::now());
            Self {
                context: context.clone(),
                state: Mutex::new(state),
            }
        })
    }

    pub(crate) fn record(&self, failure: PollingFailure) {
        self.record_at(failure, Instant::now());
    }

    fn record_at(&self, failure: PollingFailure, now: Instant) {
        let (operation, class, detail) = failure.observation();
        let index = operation as usize;
        let mut state = self.state.lock().unwrap_or_else(|e| e.into_inner());
        if state
            .recorder
            .as_ref()
            .and_then(|r| r.codes[index])
            .is_none()
            && state.retry_after.is_none_or(|deadline| now >= deadline)
        {
            Self::admit_missing(&self.context, &mut state, now);
        }
        if let Some(recorder) = &state.recorder
            && let Some(code) = recorder.codes[index]
        {
            let _ = recorder.component.record_without_projection_lazy(|| {
                Observation::extension(
                    code,
                    Some(class),
                    DiagnosticOutcome::Failure,
                    detail,
                    NonZeroU64::MIN,
                )
            });
        }
    }

    fn admit_missing(context: &Diagnostics, state: &mut State, now: Instant) {
        state.retry_after = Some(now + ADMISSION_RETRY);
        if state.recorder.is_none() {
            let Ok(component) = context
                .register_component(ComponentRegistration::new("resource_metrics.polling", &[]))
            else {
                return;
            };
            state.recorder = Some(Recorder {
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
}

#[cfg(test)]
mod tests {
    use super::*;
    use nemo_relay_diagnostics::{DiagnosticLimits, DiagnosticsSettings};

    #[test]
    fn admission_retry_is_throttled_until_capacity_is_released() {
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
        let occupied = context
            .register_component(ComponentRegistration::new("fixture", &[]))
            .unwrap();
        let diagnostics = PollingDiagnostics::new(&context).unwrap();
        let deadline = diagnostics.state.lock().unwrap().retry_after.unwrap();
        drop(occupied);

        let snapshot = || {
            context
                .snapshot(&Default::default())
                .unwrap()
                .to_snapshot()
                .unwrap()
        };
        diagnostics.record_at(
            PollingFailure::OrdinalExhausted,
            deadline - Duration::from_millis(1),
        );
        let blocked = snapshot();
        assert_eq!(blocked.coverage.loss.components_rejected.value.get(), 1);
        assert!(blocked.events.is_empty());

        diagnostics.record_at(PollingFailure::OrdinalExhausted, deadline);
        assert_eq!(snapshot().events.len(), 1);
    }
}
