// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! State-only evidence for failures that omit an LLM recording.

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use nemo_relay_diagnostics::{
    ComponentRecorder, ComponentRegistration, DiagnosticAvailability, DiagnosticOutcome,
    Diagnostics, ExtensionHandle, ExtensionRegistration, FailureClass, Observation,
};
use nemo_relay_types::error::FlowError;

const RETRY_INTERVAL: Duration = Duration::from_secs(1);
const CLASSES: &[FailureClass] = &[
    FailureClass::Unsupported,
    FailureClass::InvalidInput,
    FailureClass::Conflict,
    FailureClass::ExecutionFailed,
];

#[derive(Clone, Copy)]
pub(super) enum Direction {
    Request,
    Response,
}

impl Direction {
    const fn code(self) -> (&'static str, &'static str) {
        match self {
            Self::Request => (
                "llm_request_omitted",
                "Could not publish a redacted LLM request",
            ),
            Self::Response => (
                "llm_response_omitted",
                "Could not publish a redacted LLM response",
            ),
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub(super) enum Omission {
    MissingCodec,
    MissingCapability,
    Decode(FailureClass),
    Normalize,
    Coverage,
    Conflict,
    Edit,
    TrajectoryProjection,
    EventRendering,
}

impl Omission {
    pub(super) fn decode(error: FlowError) -> Self {
        let class = if matches!(error, FlowError::InvalidArgument(_)) {
            FailureClass::InvalidInput
        } else {
            FailureClass::ExecutionFailed
        };
        Self::Decode(class)
    }

    fn classification(self) -> (FailureClass, &'static str) {
        match self {
            Self::MissingCodec => (
                FailureClass::Unsupported,
                "Required redaction codec is unavailable",
            ),
            Self::MissingCapability => (
                FailureClass::Unsupported,
                "Codec does not support the required redaction operation",
            ),
            Self::Decode(class) => (class, "Could not decode the LLM payload for redaction"),
            Self::Normalize => (
                FailureClass::ExecutionFailed,
                "Could not prepare normalized data for redaction",
            ),
            Self::Coverage => (
                FailureClass::Unsupported,
                "Codec could not safely apply all configured normalized redaction targets",
            ),
            Self::Conflict => (
                FailureClass::Conflict,
                "Could not reconcile or verify provider and normalized redaction edits",
            ),
            Self::Edit => (
                FailureClass::ExecutionFailed,
                "Codec failed while applying redaction edits",
            ),
            Self::TrajectoryProjection => (
                FailureClass::ExecutionFailed,
                "Codec failed while projecting the sanitized trajectory payload",
            ),
            Self::EventRendering => (
                FailureClass::ExecutionFailed,
                "Codec failed while rendering the sanitized trajectory event",
            ),
        }
    }
}

#[derive(Clone, Default)]
pub(super) struct PublicationDiagnostics(Option<Arc<State>>);

struct State {
    context: Diagnostics,
    component: OnceLock<ComponentRecorder>,
    codes: [OnceLock<ExtensionHandle>; 2],
    retry_after: Mutex<Option<Instant>>,
}

impl State {
    fn recorder(&self, direction: Direction) -> Option<(&ComponentRecorder, ExtensionHandle)> {
        let code = &self.codes[direction as usize];
        if code.get().is_none() {
            let mut retry_after = self.retry_after.lock().unwrap_or_else(|e| e.into_inner());
            let now = Instant::now();
            if code.get().is_none() && retry_after.is_none_or(|deadline| now >= deadline) {
                if let Some(handle) = self.register(direction) {
                    let _ = code.set(handle);
                } else {
                    *retry_after = Some(now + RETRY_INTERVAL);
                }
            }
        }
        Some((self.component.get()?, *code.get()?))
    }

    fn register(&self, direction: Direction) -> Option<ExtensionHandle> {
        let component = match self.component.get() {
            Some(component) => component,
            None => {
                let component = self
                    .context
                    .register_component(ComponentRegistration::new(
                        "pii_redaction.publication",
                        &[],
                    ))
                    .ok()?;
                self.component.get_or_init(|| component)
            }
        };
        let (name, description) = direction.code();
        component
            .register_extension(ExtensionRegistration {
                namespace: "pii_redaction",
                name,
                description,
                allowed_classes: CLASSES,
                outcome: DiagnosticOutcome::Failure,
            })
            .ok()?
    }
}

impl PublicationDiagnostics {
    pub(super) fn new(context: Option<&Diagnostics>) -> Self {
        let Some(context) =
            context.filter(|c| c.reader().availability() == DiagnosticAvailability::Available)
        else {
            return Self::default();
        };
        Self(Some(Arc::new(State {
            context: context.clone(),
            component: OnceLock::new(),
            codes: Default::default(),
            retry_after: Mutex::default(),
        })))
    }

    pub(super) fn record(&self, direction: Direction, omission: Omission) {
        let Some((component, code)) = self.0.as_ref().and_then(|state| state.recorder(direction))
        else {
            return;
        };
        let _ = component.record_without_projection_lazy(|| {
            let (class, detail) = omission.classification();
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

#[cfg(test)]
#[path = "../tests/unit/publication_admission_tests.rs"]
mod tests;
