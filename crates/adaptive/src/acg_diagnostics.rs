// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Operational failures observed by the Adaptive Cache Governor.

use std::collections::HashMap;
use std::num::NonZeroU64;
use std::sync::{Arc, OnceLock};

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

struct State {
    context: Diagnostics,
    recorder: OnceLock<Option<Recorder>>,
}

struct Recorder {
    component: ComponentRecorder,
    codes: HashMap<Operation, ExtensionHandle>,
}

impl State {
    fn recorder(&self) -> Option<&Recorder> {
        self.recorder
            .get_or_init(|| {
                let component = self
                    .context
                    .register_component(ComponentRegistration::new("adaptive.acg", &[]))
                    .ok()?;
                let mut codes = HashMap::new();
                for (operation, name, description) in [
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
                ] {
                    if let Ok(Some(handle)) = component.register_extension(ExtensionRegistration {
                        namespace: "acg",
                        name,
                        description,
                        allowed_classes: &[
                            FailureClass::InvalidState,
                            FailureClass::ExecutionFailed,
                        ],
                        outcome: DiagnosticOutcome::Failure,
                    }) {
                        codes.insert(operation, handle);
                    }
                }
                Some(Recorder { component, codes })
            })
            .as_ref()
    }
}

impl AcgDiagnostics {
    pub(crate) fn new(context: Option<&Diagnostics>, acg_configured: bool) -> Self {
        let Some(context) =
            context.filter(|c| c.reader().availability() == DiagnosticAvailability::Available)
        else {
            return Self::default();
        };
        let state = Arc::new(State {
            context: context.clone(),
            recorder: OnceLock::new(),
        });
        // Standalone request-fact callers can use ACG without configuring the intercept.
        if acg_configured {
            state.recorder();
        }
        Self(Some(state))
    }

    pub(crate) fn record(&self, operation: Operation, failure: Failure) {
        if let Some(recorder) = self.0.as_ref().and_then(|state| state.recorder())
            && let Some(&code) = recorder.codes.get(&operation)
        {
            let _ = recorder.component.record_without_projection_lazy(|| {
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
