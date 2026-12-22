// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Operational evidence for shared adaptive state and planning.

use nemo_relay_diagnostics::{Diagnostics, FailureClass};

use crate::config::AdaptiveConfig;
use crate::error::AdaptiveError;
use crate::failure_recorder::FailureRecorder;

#[derive(Clone, Copy)]
pub(crate) enum Operation {
    RunPersist,
    PlanSeed,
    PlanRefresh,
    HintsLookup,
    ToolSchedule,
    ToolLearning,
    LatencyLearning,
    TelemetryDelivery,
    DrainTimeout,
    DrainFailed,
    HintsInjection,
}

#[derive(Clone, Default)]
pub(crate) struct RuntimeDiagnostics(FailureRecorder<11>);

impl RuntimeDiagnostics {
    pub(crate) fn new(context: &Diagnostics, config: &AdaptiveConfig, has_backend: bool) -> Self {
        let telemetry = config.telemetry.as_ref().filter(|_| has_backend);
        let has_learner = |name: &str| {
            telemetry
                .is_some_and(|telemetry| telemetry.learners.iter().any(|learner| learner == name))
        };
        let codes = [
            telemetry.is_some().then_some((
                "run_persist_failed",
                "Could not persist a completed adaptive run",
            )),
            has_backend.then_some((
                "plan_seed_failed",
                "Could not seed the adaptive execution plan",
            )),
            telemetry.is_some().then_some((
                "plan_refresh_failed",
                "Could not refresh the adaptive execution plan",
            )),
            config.adaptive_hints.is_some().then_some((
                "hints_lookup_failed",
                "Could not read cached adaptive hints",
            )),
            config
                .tool_parallelism
                .as_ref()
                .is_some_and(|tool| tool.mode == "schedule")
                .then_some((
                    "tool_schedule_failed",
                    "Could not read the tool scheduling plan",
                )),
            has_learner("tool_parallelism").then_some((
                "tool_learning_failed",
                "Could not update the learned tool parallelism plan",
            )),
            has_learner("latency_sensitivity").then_some((
                "latency_learning_failed",
                "Could not update learned latency sensitivity hints",
            )),
            telemetry.is_some().then_some((
                "telemetry_delivery_failed",
                "Deliver an event to the telemetry drain",
            )),
            telemetry.is_some().then_some((
                "drain_timeout",
                "Finish draining telemetry before the shutdown deadline",
            )),
            telemetry
                .is_some()
                .then_some(("drain_failed", "Join the telemetry drain task")),
            config.adaptive_hints.is_some().then_some((
                "hints_injection_failed",
                "Deliver adaptive hints through any configured request destination",
            )),
        ];
        let Some(first) = codes.iter().position(Option::is_some) else {
            return Self::default();
        };
        let recorder = FailureRecorder::new(Some(context), "adaptive.runtime", "adaptive", codes);
        recorder.admit(first);
        Self(recorder)
    }

    pub(crate) fn storage_failure(
        &self,
        operation: Operation,
        error: &AdaptiveError,
        detail: &'static str,
        codec_detail: &'static str,
    ) {
        self.0.record(operation as usize, || {
            let detail = if matches!(error, AdaptiveError::Serialization(_)) {
                codec_detail
            } else {
                detail
            };
            (FailureClass::ExecutionFailed, detail)
        });
    }

    pub(crate) fn failed(&self, operation: Operation, detail: &'static str) {
        self.0.record(operation as usize, || {
            (FailureClass::ExecutionFailed, detail)
        });
    }

    pub(crate) fn poisoned_cache(&self, operation: Operation, detail: &'static str) {
        self.0
            .record(operation as usize, || (FailureClass::InvalidState, detail));
    }
}
