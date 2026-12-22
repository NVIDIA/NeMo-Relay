// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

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

#[test]
fn one_extension_slot_records_the_first_observed_failure() {
    let context = Diagnostics::from_settings(
        Diagnostics::default().source().clone(),
        DiagnosticsSettings {
            enabled: true,
            limits: DiagnosticLimits {
                max_extensions: 1,
                ..Default::default()
            },
        },
    )
    .unwrap();
    let dispatch = DispatchDiagnostics::new(&context);
    dispatch.record(Failure::SubscriberPanic);
    let snapshot = context
        .snapshot(&Default::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    assert_eq!(
        snapshot.events[0].code(),
        "event_dispatch.subscriber_callback_failed"
    );
    assert_eq!(snapshot.coverage.loss.keys_rejected.value.get(), 0);
}
