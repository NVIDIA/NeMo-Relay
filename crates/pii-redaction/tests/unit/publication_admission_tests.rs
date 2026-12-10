// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use nemo_relay_diagnostics::{DiagnosticLimits, DiagnosticSnapshot, DiagnosticsSettings};

fn context(max_components: usize, max_extensions: usize) -> Diagnostics {
    Diagnostics::from_settings(
        Diagnostics::default().source().clone(),
        DiagnosticsSettings {
            enabled: true,
            limits: DiagnosticLimits {
                max_components,
                max_extensions,
                ..Default::default()
            },
        },
    )
    .unwrap()
}

fn snapshot(context: &Diagnostics) -> DiagnosticSnapshot {
    context
        .snapshot(&Default::default())
        .unwrap()
        .to_snapshot()
        .unwrap()
}

fn expire_cooldown(diagnostics: &PublicationDiagnostics) {
    let mut deadline = diagnostics.0.as_ref().unwrap().retry_after.lock().unwrap();
    assert!(deadline.is_some());
    *deadline = Some(Instant::now());
}

#[test]
fn publication_component_admission_recovers_without_replay() {
    let context = context(1, 2);
    let busy = context
        .register_component(ComponentRegistration::new("busy", &[]))
        .unwrap();
    let diagnostics = PublicationDiagnostics::new(Some(&context));
    for _ in 0..8 {
        diagnostics.record(Direction::Request, Omission::MissingCodec);
    }
    let denied = snapshot(&context);
    assert_eq!(denied.coverage.loss.components_rejected.value.get(), 1);
    assert!(denied.events.is_empty());

    drop(busy);
    expire_cooldown(&diagnostics);
    diagnostics.record(Direction::Request, Omission::MissingCodec);
    let observed = snapshot(&context);
    assert_eq!(observed.events.len(), 1);
    assert_eq!(
        observed.events[0].code(),
        "pii_redaction.llm_request_omitted"
    );
}

#[test]
fn publication_partial_admission_preserves_accepted_codes() {
    let context = context(2, 2);
    let busy = context
        .register_component(ComponentRegistration::new("busy", &[]))
        .unwrap();
    busy.register_extension(ExtensionRegistration {
        namespace: "busy",
        name: "reserved",
        description: "Hold one extension slot until released",
        allowed_classes: &[],
        outcome: DiagnosticOutcome::Success,
    })
    .unwrap()
    .unwrap();

    let diagnostics = PublicationDiagnostics::new(Some(&context));
    diagnostics.record(Direction::Request, Omission::MissingCodec);
    for _ in 0..8 {
        diagnostics.record(Direction::Response, Omission::Coverage);
    }
    diagnostics.record(Direction::Request, Omission::MissingCodec);
    let denied = snapshot(&context);
    assert_eq!(denied.events.len(), 2);
    assert_eq!(denied.coverage.loss.keys_rejected.value.get(), 1);

    drop(busy);
    expire_cooldown(&diagnostics);
    diagnostics.record(Direction::Response, Omission::Coverage);
    let recovered = snapshot(&context);
    assert_eq!(recovered.events.len(), 3);
    assert!(
        recovered
            .events
            .iter()
            .any(|event| event.code() == "pii_redaction.llm_response_omitted")
    );
    let component = recovered
        .components
        .iter()
        .find(|row| row.identity.key == "pii_redaction.publication")
        .unwrap();
    assert!(
        recovered
            .events
            .iter()
            .all(|event| event.component == component.identity)
    );
    let request = component
        .counters
        .iter()
        .find(|counter| counter.code == "pii_redaction.llm_request_omitted")
        .unwrap();
    assert_eq!(request.occurrences.value.get(), 2);
}
