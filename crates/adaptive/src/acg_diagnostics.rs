// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Operational failures observed by the Adaptive Cache Governor.

use std::num::NonZeroU64;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::Duration;

use tokio::time::Instant;

use nemo_relay_diagnostics::{
    ComponentRecorder, ComponentRegistration, DiagnosticAvailability, DiagnosticOutcome,
    Diagnostics, ExtensionHandle, ExtensionRegistration, FailureClass, Observation,
};

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub(crate) enum Operation {
    RequestFacts,
    Rewrite,
    Seed,
    Learn,
}

use Operation::{Learn, RequestFacts, Rewrite, Seed};

#[derive(Clone, Copy)]
pub(crate) enum Failure {
    HotCachePoisoned,
    TrackerPoisoned,
    BuildPromptIr,
    PersistLearningState,
    LoadSeed,
    DecodeRequest,
    EncodeAnnotations,
    DecodeAnnotations,
    DecodeRewrite,
    TranslateHints,
    ApplyHints,
    BoundScopesPoisoned,
}

impl Failure {
    fn classification(self) -> (FailureClass, &'static str) {
        match self {
            Self::HotCachePoisoned => (FailureClass::InvalidState, "Hot cache lock poisoned"),
            Self::TrackerPoisoned => (
                FailureClass::InvalidState,
                "Cache diagnostics tracker lock poisoned",
            ),
            Self::BuildPromptIr => (FailureClass::ExecutionFailed, "Could not build prompt IR"),
            Self::PersistLearningState => (
                FailureClass::ExecutionFailed,
                "Could not read or persist learner state",
            ),
            Self::LoadSeed => (
                FailureClass::ExecutionFailed,
                "Could not load persisted cache state",
            ),
            Self::DecodeRequest => (FailureClass::ExecutionFailed, "Could not decode request"),
            Self::EncodeAnnotations => (
                FailureClass::ExecutionFailed,
                "Could not encode edited annotations",
            ),
            Self::DecodeAnnotations => (
                FailureClass::ExecutionFailed,
                "Could not decode edited request",
            ),
            Self::DecodeRewrite => (
                FailureClass::ExecutionFailed,
                "Could not decode optimized request",
            ),
            Self::TranslateHints => (
                FailureClass::ExecutionFailed,
                "Could not translate cache hints",
            ),
            Self::ApplyHints => (FailureClass::ExecutionFailed, "Could not apply cache hints"),
            Self::BoundScopesPoisoned => (FailureClass::InvalidState, "Bound scopes lock poisoned"),
        }
    }
}

#[derive(Clone, Default)]
pub(crate) struct AcgDiagnostics(Option<Arc<State>>);

const CODES: [(Operation, &str, &str); 4] = [
    (
        RequestFacts,
        "request_facts_failed",
        "Failed to collect cache request facts",
    ),
    (Rewrite, "rewrite_failed", "Failed to optimize a request"),
    (
        Seed,
        "seed_failed",
        "Failed to restore cache governor state",
    ),
    (
        Learn,
        "learning_failed",
        "Failed to learn cache governor state",
    ),
];

const ADMISSION_RETRY_INTERVAL: Duration = Duration::from_secs(1);

struct State {
    context: Diagnostics,
    component: OnceLock<ComponentRecorder>,
    codes: [OnceLock<ExtensionHandle>; CODES.len()],
    retry_after: Mutex<Option<Instant>>,
}

impl State {
    fn recorder(&self, operation: Operation) -> Option<(&ComponentRecorder, ExtensionHandle)> {
        let code = &self.codes[operation as usize];
        if code.get().is_none() {
            self.register_missing(code);
        }
        Some((self.component.get()?, *code.get()?))
    }

    fn register_missing(&self, requested: &OnceLock<ExtensionHandle>) {
        // The first caller admits the shared component and its codes. Recheck the
        // requested code after acquiring the lock in case another caller admitted it.
        let mut retry_after = self.retry_after.lock().unwrap_or_else(|e| e.into_inner());
        let now = Instant::now();
        if requested.get().is_some() || retry_after.is_some_and(|deadline| now < deadline) {
            return;
        }
        *retry_after = Some(now + ADMISSION_RETRY_INTERVAL);
        let component = match self.component.get() {
            Some(component) => component,
            None => {
                let Ok(component) = self
                    .context
                    .register_component(ComponentRegistration::new("adaptive.acg", &[]))
                else {
                    return;
                };
                self.component.get_or_init(|| component)
            }
        };
        for (op, name, description) in CODES {
            let slot = &self.codes[op as usize];
            if slot.get().is_some() {
                continue;
            }
            if let Ok(Some(handle)) = component.register_extension(ExtensionRegistration {
                namespace: "acg",
                name,
                description,
                allowed_classes: &[FailureClass::InvalidState, FailureClass::ExecutionFailed],
                outcome: DiagnosticOutcome::Failure,
            }) {
                let _ = slot.set(handle);
            }
        }
    }
}

impl AcgDiagnostics {
    pub(crate) fn new(context: Option<&Diagnostics>, acg_configured: bool) -> Self {
        let Some(context) =
            context.filter(|c| c.reader().availability() == DiagnosticAvailability::Available)
        else {
            return Self::default();
        };
        let diagnostics = Self(Some(Arc::new(State {
            context: context.clone(),
            component: OnceLock::new(),
            codes: Default::default(),
            retry_after: Mutex::default(),
        })));
        // Standalone request-fact callers can use ACG without configuring the intercept.
        if acg_configured {
            diagnostics.register_for_request_facts();
        }
        diagnostics
    }

    pub(crate) fn register_for_request_facts(&self) {
        if let Some(state) = &self.0 {
            state.recorder(RequestFacts);
        }
    }

    pub(crate) fn record(&self, operation: Operation, failure: Failure) {
        if let Some((component, code)) = self.0.as_ref().and_then(|state| state.recorder(operation))
        {
            let _ = component.record_without_projection_lazy(|| {
                let (class, detail) = failure.classification();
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
}
