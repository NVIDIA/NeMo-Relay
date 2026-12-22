// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Operational failures observed by the Adaptive Cache Governor.

use nemo_relay_diagnostics::{Diagnostics, FailureClass};

use crate::failure_recorder::FailureRecorder;

#[derive(Debug, Clone, Copy, Hash, PartialEq, Eq)]
pub(crate) enum Operation {
    RequestFacts,
    Rewrite,
    Seed,
    Learn,
}

use Operation::RequestFacts;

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
pub(crate) struct AcgDiagnostics(FailureRecorder<4>);

const CODES: [Option<(&str, &str)>; 4] = [
    Some((
        "request_facts_failed",
        "Failed to collect cache request facts",
    )),
    Some(("rewrite_failed", "Failed to optimize a request")),
    Some(("seed_failed", "Failed to restore cache governor state")),
    Some(("learning_failed", "Failed to learn cache governor state")),
];

impl AcgDiagnostics {
    pub(crate) fn new(context: Option<&Diagnostics>, acg_configured: bool) -> Self {
        let diagnostics = Self(FailureRecorder::new(context, "adaptive.acg", "acg", CODES));
        // Standalone request-fact callers can use ACG without configuring the intercept.
        if acg_configured {
            diagnostics.register_for_request_facts();
        }
        diagnostics
    }

    pub(crate) fn register_for_request_facts(&self) {
        self.0.admit(RequestFacts as usize);
    }

    pub(crate) fn record(&self, operation: Operation, failure: Failure) {
        self.0
            .record(operation as usize, || failure.classification());
    }
}
