// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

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
