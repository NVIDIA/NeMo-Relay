// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::api::event::{BaseEvent, MarkEvent};
use crate::api::runtime::scope_stack::create_scope_stack;
use nemo_relay_diagnostics::{DiagnosticQuery, DiagnosticsSettings};

#[test]
fn rejected_submit_distinguishes_cached_startup_and_disconnected_receiver() {
    let context = Diagnostics::from_settings(
        Diagnostics::default().source().clone(),
        DiagnosticsSettings {
            enabled: true,
            ..Default::default()
        },
    )
    .unwrap();
    let diagnostics = Arc::new(DispatchDiagnostics::new(&context));
    let delivery = || DispatcherMessage::Deliver {
        event: Box::new(Event::Mark(MarkEvent::new(
            BaseEvent::builder().name("private-event-name").build(),
            None,
            None,
        ))),
        transform: None,
        injectors: Vec::new(),
        sanitizers: Vec::new(),
        subscribers: Vec::new(),
        scope_stack: create_scope_stack(),
        publication_context: None,
        diagnostics: Some(Arc::clone(&diagnostics)),
        lineage: None,
        completion: None,
    };
    let state = ProcessState::new();
    *state.dispatcher.lock().unwrap() = Some(Err("private-startup-error".into()));
    assert!(!submit_dispatch_message(&state, delivery()));
    assert!(!submit_dispatch_message(&state, delivery()));

    let (sender, receiver) = mpsc::channel();
    drop(receiver);
    *state.dispatcher.lock().unwrap() = Some(Ok(sender));
    assert!(!submit_dispatch_message(&state, delivery()));
    assert!(!submit_dispatch_message(
        &state,
        DispatcherMessage::Flush {
            done: mpsc::channel().0,
            include_pending: false,
        },
    ));

    let snapshot = context
        .snapshot(&DiagnosticQuery::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    assert_eq!(snapshot.events.len(), 4);
    assert_eq!(
        snapshot
            .events
            .iter()
            .filter(|event| event.code() == "event_dispatch.start_failed")
            .count(),
        1
    );
    let rejected: Vec<_> = snapshot
        .events
        .iter()
        .filter(|event| event.code() == "event_dispatch.enqueue_failed")
        .collect();
    assert_eq!(rejected.len(), 3);
    assert_eq!(
        rejected
            .iter()
            .filter(|event| event.message().unwrap().contains("failed to start"))
            .count(),
        2
    );
    assert_eq!(
        rejected
            .iter()
            .filter(|event| event.message().unwrap().contains("stopped"))
            .count(),
        1
    );
    assert!(snapshot.events.iter().all(|event| {
        event.classification.failure_class() == Some("unavailable") && event.count.get() == 1
    }));
    let evidence = serde_json::to_string(&snapshot).unwrap();
    assert!(!evidence.contains("private-startup-error"));
    assert!(!evidence.contains("private-event-name"));
}
