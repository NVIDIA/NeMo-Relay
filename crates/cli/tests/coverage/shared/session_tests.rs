// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use axum::http::HeaderMap;
use nemo_relay_codecs::resolve::{ProviderSurface, request_codec as build_request_codec};
use nemo_relay_observability::OpenTelemetryType;
use nemo_relay_observability::atof::{AtofExporter, AtofExporterConfig, AtofExporterMode};
use nemo_relay_observability::otel::OpenTelemetrySubscriber;
use nemo_relay_runtime::api::event::{Event, ScopeCategory};
use nemo_relay_runtime::api::llm::{LlmCallExecuteParams, llm_call_execute};
use nemo_relay_runtime::api::registry::{
    deregister_tool_conditional_execution_guardrail, register_tool_conditional_execution_guardrail,
};
use nemo_relay_runtime::api::runtime::EventSubscriberFn;
use nemo_relay_runtime::api::subscriber::{
    deregister_subscriber, flush_subscribers, register_subscriber,
};
use nemo_relay_runtime::codec::response_codec as build_response_codec;
use nemo_relay_types::error::FlowError;
use opentelemetry::KeyValue;
use opentelemetry_sdk::trace::InMemorySpanExporterBuilder;
use serde_json::json;
use std::collections::{HashMap, HashSet};
use std::path::Path;
use std::sync::{Arc, Mutex as StdMutex};
use {
    crate::test_support::plugin_host::test_close_plugin_host,
    crate::test_support::plugin_host::test_initialize_plugin_host_exact,
    nemo_relay_plugin_host::PluginConfig,
};

use super::*;
use crate::agents::shared::adapters::AdapterOutcome;
use crate::events::{LlmHintEvent, SessionEvent, ToolEvent};
use crate::test_support::PLUGIN_CONFIG_TEST_LOCK;

struct ToolGuardrailCleanup(&'static str);

struct SessionSubscriberCleanup(&'static str);

impl Drop for SessionSubscriberCleanup {
    fn drop(&mut self) {
        let _ = deregister_subscriber(self.0);
    }
}

#[path = "gateway_preparation_tests.rs"]
mod gateway_preparation;

#[path = "session_retirement_tests.rs"]
mod session_retirement;

#[path = "claude_activity_tests.rs"]
mod claude_activity;

#[path = "claude_activity_export_tests.rs"]
mod claude_activity_export;

#[path = "finished_subagent_tests.rs"]
mod finished_subagent;

impl SessionManager {
    pub(crate) async fn test_gateway_call_context(
        &self,
        session_identifier: &str,
        owner_subagent_identifier: Option<&str>,
        original_parent_identifier: Option<uuid::Uuid>,
    ) -> GatewayCallContext {
        let alias = self
            .alignment
            .lock()
            .await
            .alias_for_session(session_identifier);
        let (session_identifier, owner_subagent_identifier) = match alias {
            Some(alias) => (
                alias.parent_session_id,
                owner_subagent_identifier
                    .map(str::to_owned)
                    .or(Some(alias.subagent_id)),
            ),
            None => (
                session_identifier.to_owned(),
                owner_subagent_identifier.map(str::to_owned),
            ),
        };
        let sessions = self.inner.lock().await;
        if let Some(session) = sessions.get(&session_identifier) {
            return session.gateway_call_context(
                owner_subagent_identifier.as_deref(),
                Vec::new(),
                original_parent_identifier,
            );
        }
        GatewayCallContext {
            session_identifier,
            session_instance_identifier: uuid::Uuid::nil(),
            owner_subagent_identifier,
            worker_scope_identifier: None,
            candidate_workers: Vec::new(),
            original_parent_identifier,
            call_sequence: 0,
        }
    }

    pub(crate) async fn test_lock_session_gate(
        &self,
        session_id: &str,
    ) -> tokio::sync::OwnedMutexGuard<()> {
        session_gate(&self.session_gates, session_id)
            .await
            .lock_owned()
            .await
    }
}

#[tokio::test(start_paused = true)]
async fn idle_sweeper_reclaims_unused_session_gates_without_idle_sessions() {
    let manager = SessionManager::new(session_test_config());
    manager.start_idle_sweeper();
    // Let the interval's immediate first tick run before creating the gates.
    tokio::task::yield_now().await;

    for index in 0..1_000 {
        drop(session_gate(&manager.session_gates, &format!("ended-{index}")).await);
    }
    assert_eq!(manager.session_gates.lock().await.len(), 1_000);
    assert!(manager.inner.lock().await.is_empty());

    tokio::time::advance(AGENT_IDLE_SWEEP_INTERVAL).await;
    tokio::task::yield_now().await;

    assert!(manager.session_gates.lock().await.is_empty());
}

#[tokio::test]
async fn idle_sweep_preserves_session_gates_before_lock_acquisition() {
    let manager = SessionManager::new(session_test_config());
    let gate = session_gate(&manager.session_gates, "about-to-lock").await;

    manager
        .close_idle_sessions_at(Instant::now(), Duration::ZERO, "idle_timeout")
        .await
        .unwrap();

    let current = session_gate(&manager.session_gates, "about-to-lock").await;
    assert!(Arc::ptr_eq(&gate, &current));
    let _held = gate.lock().await;
    assert!(current.try_lock().is_err());
}

#[tokio::test]
async fn idle_sweep_preserves_held_and_waiting_session_gates() {
    let manager = SessionManager::new(session_test_config());
    let gate = session_gate(&manager.session_gates, "busy").await;
    let held = gate.lock_owned().await;
    let waiting = session_gate(&manager.session_gates, "busy")
        .await
        .lock_owned();
    tokio::pin!(waiting);
    assert!(futures_util::poll!(&mut waiting).is_pending());

    manager
        .close_idle_sessions_at(Instant::now(), Duration::ZERO, "idle_timeout")
        .await
        .unwrap();
    let current = session_gate(&manager.session_gates, "busy").await;
    assert!(Arc::ptr_eq(
        tokio::sync::OwnedMutexGuard::mutex(&held),
        &current
    ));
    assert!(current.try_lock().is_err());

    drop(current);
    drop(held);
    // The queued acquisition is now the only owner outside the directory.
    manager
        .close_idle_sessions_at(Instant::now(), Duration::ZERO, "idle_timeout")
        .await
        .unwrap();
    let current = session_gate(&manager.session_gates, "busy").await;
    let held = tokio::time::timeout(Duration::from_secs(1), &mut waiting)
        .await
        .unwrap();
    assert!(Arc::ptr_eq(
        tokio::sync::OwnedMutexGuard::mutex(&held),
        &current
    ));
    drop(current);

    manager
        .close_idle_sessions_at(Instant::now(), Duration::ZERO, "idle_timeout")
        .await
        .unwrap();
    assert_eq!(manager.session_gates.lock().await.len(), 1);
    drop(held);

    manager
        .close_idle_sessions_at(Instant::now(), Duration::ZERO, "idle_timeout")
        .await
        .unwrap();
    assert!(manager.session_gates.lock().await.is_empty());

    let recreated = session_gate(&manager.session_gates, "busy").await;
    assert!(recreated.try_lock().is_ok());
}

impl Drop for ToolGuardrailCleanup {
    fn drop(&mut self) {
        let _ = deregister_tool_conditional_execution_guardrail(self.0);
    }
}

#[tokio::test]
async fn cancelled_authenticated_hook_preserves_owner_until_session_ends() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    const GUARDRAIL: &str = "cli-session-cancelled-hook-owner";
    const TOOL: &str = "cancelled-hook-owner";
    let _ = deregister_tool_conditional_execution_guardrail(GUARDRAIL);
    let entered = Arc::new(tokio::sync::Notify::new());
    register_tool_conditional_execution_guardrail(
        GUARDRAIL,
        1,
        Arc::new({
            let entered = Arc::clone(&entered);
            move |name, _| {
                let entered = Arc::clone(&entered);
                Box::pin(async move {
                    if name == TOOL {
                        entered.notify_one();
                        std::future::pending::<()>().await;
                    }
                    Ok(None)
                })
            }
        }),
    )
    .unwrap();
    let _guardrail_cleanup = ToolGuardrailCleanup(GUARDRAIL);

    let manager = SessionManager::new(session_test_config());
    let applying = tokio::spawn({
        let manager = manager.clone();
        async move {
            manager
                .apply_authenticated_events(
                    &HeaderMap::new(),
                    vec![NormalizedEvent::ToolStarted(ToolEvent {
                        session_id: "cancelled-owner-session".into(),
                        agent_kind: AgentKind::Codex,
                        event_name: "PreToolUse".into(),
                        tool_call_id: "cancelled-owner-tool".into(),
                        tool_name: TOOL.into(),
                        subagent_id: None,
                        arguments: json!({}),
                        result: Value::Null,
                        status: None,
                        payload: json!({}),
                        metadata: json!({}),
                    })],
                    "client-a",
                )
                .await
        }
    });

    tokio::time::timeout(std::time::Duration::from_secs(1), entered.notified())
        .await
        .unwrap();
    applying.abort();
    assert!(applying.await.unwrap_err().is_cancelled());

    let error = manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(session_event(
                "cancelled-owner-session",
                "SessionStart",
            ))],
            "client-b",
        )
        .await
        .unwrap_err();
    assert!(matches!(error, CliError::Unauthorized(_)));

    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentEnded(session_event(
                "cancelled-owner-session",
                "SessionEnd",
            ))],
            "client-a",
        )
        .await
        .unwrap();
    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(session_event(
                "cancelled-owner-session",
                "SessionStart",
            ))],
            "client-b",
        )
        .await
        .unwrap();
}

#[tokio::test]
async fn cancelled_authenticated_terminal_hook_releases_closed_owner() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(session_event(
                "cancelled-terminal-session",
                "SessionStart",
            ))],
            "client-a",
        )
        .await
        .unwrap();

    let routing = manager.alignment_routing.lock().await;
    let ending = tokio::spawn({
        let manager = manager.clone();
        async move {
            manager
                .apply_authenticated_events(
                    &HeaderMap::new(),
                    vec![
                        NormalizedEvent::AgentEnded(session_event(
                            "cancelled-terminal-session",
                            "SessionEnd",
                        )),
                        NormalizedEvent::AgentStarted(session_event(
                            "cancelled-terminal-marker",
                            "SessionStart",
                        )),
                    ],
                    "client-a",
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            if manager
                .authenticated_reservations
                .lock()
                .await
                .contains_key("cancelled-terminal-marker")
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("authenticated batch should reserve its new session");

    let owners = manager.authenticated_owners.lock().await;
    drop(routing);
    tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            if !manager
                .inner
                .lock()
                .await
                .contains_key("cancelled-terminal-session")
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("terminal event should remove its session");
    ending.abort();
    assert!(ending.await.unwrap_err().is_cancelled());
    drop(owners);
    manager.session_activity.wait_for_idle().await;

    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(session_event(
                "cancelled-terminal-session",
                "SessionStart",
            ))],
            "client-b",
        )
        .await
        .unwrap();
}

#[tokio::test]
async fn cancelled_owner_cleanup_releases_each_reservation_once() {
    let manager = SessionManager::new(session_test_config());
    manager
        .authenticated_reservations
        .lock()
        .await
        .insert("shared-reservation".into(), ("client-a".into(), 2));
    manager
        .authenticated_owners
        .lock()
        .await
        .insert("closed-session".into(), "client-a".into());

    let mut session_ids = HashSet::new();
    session_ids.insert("shared-reservation".into());
    let mut guard = AuthenticatedReservationGuard::new(
        manager.clone(),
        session_ids,
        "client-a",
        manager.session_activity.begin(),
    );
    guard.released_owner_ids.insert("closed-session".into());

    let owners = manager.authenticated_owners.lock().await;
    let releasing = tokio::spawn(guard.release());
    tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            if manager
                .authenticated_reservations
                .lock()
                .await
                .get("shared-reservation")
                .is_some_and(|(_, pending)| *pending == 1)
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("reservation release should complete before owner cleanup");

    releasing.abort();
    assert!(releasing.await.unwrap_err().is_cancelled());
    drop(owners);
    manager.session_activity.wait_for_idle().await;

    assert_eq!(
        manager
            .authenticated_reservations
            .lock()
            .await
            .get("shared-reservation")
            .map(|(_, pending)| *pending),
        Some(1)
    );
}

#[tokio::test]
async fn terminal_event_for_unknown_session_does_not_claim_owner() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentEnded(session_event(
                "unknown-terminal-session",
                "SessionEnd",
            ))],
            "client-a",
        )
        .await
        .unwrap();

    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(session_event(
                "unknown-terminal-session",
                "SessionStart",
            ))],
            "client-b",
        )
        .await
        .unwrap();
}

#[tokio::test]
async fn authenticated_application_cannot_commit_owner_after_shutdown_begins() {
    let manager = SessionManager::new(session_test_config());
    let routing = manager.alignment_routing.lock().await;
    let applying = tokio::spawn({
        let manager = manager.clone();
        async move {
            manager
                .apply_authenticated_events(
                    &HeaderMap::new(),
                    vec![NormalizedEvent::AgentStarted(session_event(
                        "shutdown-owner-session",
                        "SessionStart",
                    ))],
                    "client-a",
                )
                .await
        }
    });

    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        loop {
            if manager
                .authenticated_reservations
                .lock()
                .await
                .contains_key("shutdown-owner-session")
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();

    let closing_manager = manager.clone();
    let mut closing = tokio::spawn(async move { closing_manager.close_all("test_shutdown").await });
    assert!(
        tokio::time::timeout(std::time::Duration::from_millis(100), &mut closing)
            .await
            .is_err(),
        "shutdown must wait for authenticated session routing"
    );

    drop(routing);
    applying.await.unwrap().unwrap();
    closing.await.unwrap().unwrap();

    assert!(manager.inner.lock().await.is_empty());
    assert!(manager.authenticated_owners.lock().await.is_empty());
    assert!(manager.authenticated_reservations.lock().await.is_empty());
}

#[tokio::test]
async fn authenticated_hook_clients_cannot_take_over_existing_sessions() {
    let manager = SessionManager::new(session_test_config());
    let event = || NormalizedEvent::AgentStarted(session_event("owned-session", "SessionStart"));
    manager
        .apply_authenticated_events(&HeaderMap::new(), vec![event()], "client-a")
        .await
        .unwrap();
    manager
        .apply_authenticated_events(&HeaderMap::new(), vec![event()], "client-a")
        .await
        .unwrap();
    let error = manager
        .apply_authenticated_events(&HeaderMap::new(), vec![event()], "client-b")
        .await
        .unwrap_err();
    assert!(matches!(error, CliError::Unauthorized(_)));
}

#[tokio::test]
async fn rejected_authenticated_batch_does_not_claim_new_sessions() {
    let manager = SessionManager::new(session_test_config());
    let event =
        |session_id| NormalizedEvent::AgentStarted(session_event(session_id, "SessionStart"));
    manager
        .apply_authenticated_events(&HeaderMap::new(), vec![event("owned-session")], "client-a")
        .await
        .unwrap();

    let error = manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![event("new-session"), event("owned-session")],
            "client-b",
        )
        .await
        .unwrap_err();
    assert!(matches!(error, CliError::Unauthorized(_)));

    manager
        .apply_authenticated_events(&HeaderMap::new(), vec![event("new-session")], "client-a")
        .await
        .unwrap();
}

#[tokio::test]
async fn ended_authenticated_sessions_can_be_reused_by_another_client() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event("reused-session", "SessionStart")),
                NormalizedEvent::AgentEnded(session_event("reused-session", "SessionEnd")),
            ],
            "client-a",
        )
        .await
        .unwrap();

    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(session_event(
                "reused-session",
                "SessionStart",
            ))],
            "client-b",
        )
        .await
        .unwrap();
}

#[tokio::test]
async fn authenticated_child_cannot_promote_into_another_clients_parent() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(codex_session_event(
                "parent-thread",
                "SessionStart",
                json!({}),
            ))],
            "client-a",
        )
        .await
        .unwrap();

    let error = manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(SessionEvent {
                session_id: "child-thread".into(),
                agent_kind: AgentKind::Codex,
                event_name: "SessionStart".into(),
                payload: json!({
                    "source": {"subagent": {"thread_spawn": {"parent_thread_id": "parent-thread"}}}
                }),
                metadata: json!({}),
            })],
            "client-b",
        )
        .await
        .unwrap_err();

    assert!(matches!(error, CliError::Unauthorized(_)));
    assert!(!has_alignment_alias(&manager, "child-thread").await);
    assert!(
        !manager
            .inner
            .lock()
            .await
            .get("parent-thread")
            .unwrap()
            .subagents
            .contains_key("child-thread")
    );

    // The rejected child never created session state, so its reservation is released for a
    // future independent session with the same client-provided ID.
    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(session_event(
                "child-thread",
                "SessionStart",
            ))],
            "client-c",
        )
        .await
        .unwrap();
}

#[tokio::test]
async fn foreign_pending_child_is_discarded_when_its_parent_starts() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(SessionEvent {
                session_id: "child-thread".into(),
                agent_kind: AgentKind::Codex,
                event_name: "SessionStart".into(),
                payload: json!({
                    "source": {"subagent": {"thread_spawn": {"parent_thread_id": "parent-thread"}}}
                }),
                metadata: json!({}),
            })],
            "client-a",
        )
        .await
        .unwrap();
    assert!(has_pending_alignment(&manager, "child-thread").await);

    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(codex_session_event(
                "parent-thread",
                "SessionStart",
                json!({}),
            ))],
            "client-b",
        )
        .await
        .unwrap();

    assert!(!has_pending_alignment(&manager, "child-thread").await);
    assert!(!has_alignment_alias(&manager, "child-thread").await);
    assert!(
        !manager
            .inner
            .lock()
            .await
            .get("parent-thread")
            .unwrap()
            .subagents
            .contains_key("child-thread")
    );
}

#[tokio::test]
async fn authenticated_alias_rejects_events_from_a_different_client() {
    let manager = SessionManager::new(session_test_config());
    let child = || {
        NormalizedEvent::AgentStarted(SessionEvent {
            session_id: "child-thread".into(),
            agent_kind: AgentKind::Codex,
            event_name: "SessionStart".into(),
            payload: json!({
                "source": {"subagent": {"thread_spawn": {"parent_thread_id": "parent-thread"}}}
            }),
            metadata: json!({}),
        })
    };
    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(codex_session_event(
                    "parent-thread",
                    "SessionStart",
                    json!({}),
                )),
                child(),
            ],
            "client-a",
        )
        .await
        .unwrap();
    assert!(has_alignment_alias(&manager, "child-thread").await);

    let error = manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentEnded(codex_session_event(
                "child-thread",
                "SessionEnd",
                json!({}),
            ))],
            "client-b",
        )
        .await
        .unwrap_err();
    assert!(matches!(error, CliError::Unauthorized(_)));
    assert!(has_alignment_alias(&manager, "child-thread").await);
}

#[tokio::test]
async fn cancelled_aliased_terminal_event_preserves_the_alias() {
    let manager = SessionManager::new(session_test_config());
    start_authenticated_codex_alias(&manager).await;
    assert!(has_alignment_alias(&manager, "child-thread").await);

    let parent_gate = session_gate(&manager.session_gates, "parent-thread").await;
    let parent_gate = parent_gate.lock().await;
    let ending = tokio::time::timeout(
        Duration::from_millis(100),
        manager.apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentEnded(codex_session_event(
                "child-thread",
                "SessionEnd",
                json!({}),
            ))],
            "client-a",
        ),
    )
    .await;
    assert!(
        ending.is_err(),
        "terminal event should wait for its session"
    );
    drop(parent_gate);

    assert!(has_alignment_alias(&manager, "child-thread").await);

    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentEnded(codex_session_event(
                "child-thread",
                "SessionEnd",
                json!({}),
            ))],
            "client-a",
        )
        .await
        .unwrap();
    assert!(!has_alignment_alias(&manager, "child-thread").await);
}

#[tokio::test]
async fn hook_routing_rechecks_an_alias_removed_during_ownership_wait() {
    let manager = SessionManager::new(session_test_config());
    start_authenticated_codex_alias(&manager).await;

    let child_gate = session_gate(&manager.session_gates, "child-thread").await;
    let child_gate = child_gate.lock().await;
    let owners = manager.authenticated_owners.lock().await;
    let mut ending = tokio::spawn({
        let manager = manager.clone();
        async move {
            let config = manager
                .default_config
                .session_config_from_headers(&HeaderMap::new());
            manager
                .apply_hook_event(
                    NormalizedEvent::AgentEnded(codex_session_event(
                        "child-thread",
                        "SessionEnd",
                        json!({}),
                    )),
                    config,
                    AuthenticatedRouting::new(
                        Some("client-a"),
                        &manager.authenticated_owners,
                        &manager.authenticated_reservations,
                    ),
                    None,
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            if manager.alignment_routing.try_lock().is_err() {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("hook routing should reach the ownership check");

    manager
        .alignment
        .lock()
        .await
        .clear_for_ended_subagent("parent-thread", "child-thread");
    drop(owners);

    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut ending)
            .await
            .is_err(),
        "the routed event should wait for the original child session"
    );
    drop(child_gate);
    tokio::time::timeout(Duration::from_secs(1), ending)
        .await
        .expect("hook routing should finish after the child gate opens")
        .expect("hook routing task should not panic")
        .expect("hook routing should succeed");
}

/// Verify shutdown waits for cancelled hook cleanup to release alignment and session guards.
#[tokio::test]
async fn shutdown_waits_for_cancelled_alignment_cleanup() {
    let manager = SessionManager::new(session_test_config());
    start_authenticated_codex_alias(&manager).await;

    let cleanup = {
        let alignment = manager.alignment.lock().await;
        let (event, cleanup) = alignment.prepare_route(NormalizedEvent::AgentEnded(
            codex_session_event("child-thread", "SessionEnd", json!({})),
        ));
        assert!(matches!(event, NormalizedEvent::SubagentEnded(_)));
        cleanup
    };
    let gate = session_gate(&manager.session_gates, "parent-thread").await;
    let session_gate = gate.lock_owned().await;
    let routing = manager.alignment_routing.lock().await;
    let commit = tokio::spawn(
        AppliedRouteCleanup::new(
            &manager,
            Some(cleanup),
            Vec::new(),
            session_gate,
            manager.session_activity.begin(),
        )
        .commit(),
    );
    tokio::task::yield_now().await;
    commit.abort();
    assert!(commit.await.unwrap_err().is_cancelled());

    let shutdown_blocker = manager.session_activity.begin();
    let shutdown = tokio::spawn({
        let manager = manager.clone();
        async move { manager.close_all("test shutdown").await }
    });
    tokio::task::yield_now().await;
    assert!(
        !shutdown.is_finished(),
        "shutdown should wait for cancelled alignment cleanup"
    );
    drop(routing);

    tokio::time::timeout(Duration::from_secs(1), async {
        while has_alignment_alias(&manager, "child-thread").await {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("cancelled alignment cleanup should remove the alias");
    assert!(
        !shutdown.is_finished(),
        "shutdown should remain blocked until unrelated activity finishes"
    );
    drop(shutdown_blocker);

    tokio::time::timeout(Duration::from_secs(1), shutdown)
        .await
        .expect("shutdown should finish after alignment cleanup")
        .expect("shutdown task should not panic")
        .expect("shutdown should succeed");
}

async fn start_authenticated_codex_alias(manager: &SessionManager) {
    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(codex_session_event(
                    "parent-thread",
                    "SessionStart",
                    json!({}),
                )),
                NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: "child-thread".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "SessionStart".into(),
                    payload: json!({
                        "source": {"subagent": {"thread_spawn": {
                            "parent_thread_id": "parent-thread"
                        }}}
                    }),
                    metadata: json!({}),
                }),
            ],
            "client-a",
        )
        .await
        .unwrap();
}

#[tokio::test]
async fn pending_child_gateway_promotion_claims_its_authenticated_parent() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(SessionEvent {
                session_id: "child-thread".into(),
                agent_kind: AgentKind::Codex,
                event_name: "SessionStart".into(),
                payload: json!({
                    "source": {"subagent": {"thread_spawn": {"parent_thread_id": "parent-thread"}}}
                }),
                metadata: json!({}),
            })],
            "client-a",
        )
        .await
        .unwrap();

    let active = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("child-thread".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();
    assert_eq!(active.session_id, "parent-thread");
    assert_eq!(
        manager
            .authenticated_owners
            .lock()
            .await
            .get("parent-thread"),
        Some(&"client-a".to_string())
    );
    manager.end_llm(active, json!({}), json!({})).await.unwrap();
}

#[tokio::test]
async fn cancelled_gateway_promotion_preserves_the_pending_child_route() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(SessionEvent {
                session_id: "child-thread".into(),
                agent_kind: AgentKind::Codex,
                event_name: "SessionStart".into(),
                payload: json!({
                    "source": {"subagent": {"thread_spawn": {
                        "parent_thread_id": "parent-thread"
                    }}}
                }),
                metadata: json!({}),
            })],
            "client-a",
        )
        .await
        .unwrap();

    let sessions = manager.inner.lock().await;
    let starting = tokio::spawn({
        let manager = manager.clone();
        async move {
            manager
                .start_llm(
                    &HeaderMap::new(),
                    LlmGatewayStart {
                        session_id: Some("child-thread".into()),
                        ..llm_start()
                    },
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            if manager.alignment_routing.try_lock().is_err()
                && manager.alignment.try_lock().is_err()
            {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("gateway promotion should wait for the session directory");

    starting.abort();
    assert!(starting.await.unwrap_err().is_cancelled());
    drop(sessions);

    assert!(has_pending_alignment(&manager, "child-thread").await);
    let active = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("child-thread".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();
    assert_eq!(active.session_id, "parent-thread");
    manager.end_llm(active, json!({}), json!({})).await.unwrap();
}

#[tokio::test]
async fn completed_gateway_nonpromotion_removes_the_pending_child_route() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(SessionEvent {
                session_id: "child-thread".into(),
                agent_kind: AgentKind::Codex,
                event_name: "SessionStart".into(),
                payload: json!({
                    "source": {"subagent": {"thread_spawn": {
                        "parent_thread_id": "parent-thread"
                    }}}
                }),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();
    let mut child = Session::new(
        "child-thread".into(),
        AgentKind::Codex,
        SessionConfig::default(),
    );
    child.session_started = true;
    manager
        .inner
        .lock()
        .await
        .insert("child-thread".into(), child);

    let mut start = LlmGatewayStart {
        session_id: Some("child-thread".into()),
        ..llm_start()
    };
    let alias = manager
        .resolve_start_alias(&mut start, SessionConfig::default())
        .await
        .unwrap();

    assert!(alias.is_none());
    assert!(!has_pending_alignment(&manager, "child-thread").await);
}

#[tokio::test]
async fn gateway_alias_resolution_rechecks_a_pending_route_after_waiting_for_ownership() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(SessionEvent {
                session_id: "child-thread".into(),
                agent_kind: AgentKind::Codex,
                event_name: "SessionStart".into(),
                payload: json!({
                    "source": {"subagent": {"thread_spawn": {
                        "parent_thread_id": "parent-thread"
                    }}}
                }),
                metadata: json!({}),
            })],
            "client-a",
        )
        .await
        .unwrap();

    let owners = manager.authenticated_owners.lock().await;
    let starting = tokio::spawn({
        let manager = manager.clone();
        async move {
            manager
                .start_llm(
                    &HeaderMap::new(),
                    LlmGatewayStart {
                        session_id: Some("child-thread".into()),
                        ..llm_start()
                    },
                )
                .await
        }
    });
    tokio::time::timeout(Duration::from_secs(1), async {
        loop {
            if manager.alignment_routing.try_lock().is_err() {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("gateway alias resolution should reach the ownership check");
    manager
        .alignment
        .lock()
        .await
        .remove_pending("child-thread");
    drop(owners);

    let active = tokio::time::timeout(Duration::from_secs(1), starting)
        .await
        .expect("gateway start should finish after the route changes")
        .expect("gateway start task should not panic")
        .expect("gateway start should succeed without the removed alias");
    assert_eq!(active.session_id, "child-thread");
    manager.end_llm(active, json!({}), json!({})).await.unwrap();
}

#[test]
fn routing_identity_enrichment_replaces_untrusted_reserved_headers() {
    let mut request = LlmRequest {
        headers: Map::from_iter([
            ("X-Nemo-Relay-Session-Id".into(), json!("spoofed-session")),
            ("x-nemo-relay-agent-kind".into(), json!("spoofed-agent")),
            ("x-nemo-relay-turn-id".into(), json!("spoofed-turn")),
            ("x-nemo-relay-request-id".into(), json!("spoofed-request")),
            ("x-nemo-relay-owner-id".into(), json!("spoofed-owner")),
            ("x-nemo-relay-subagent-id".into(), json!("spoofed-subagent")),
            (
                "x-nemo-relay-parent-scope-id".into(),
                json!("spoofed-parent"),
            ),
            ("x-nemo-relay-root-scope-id".into(), json!("spoofed-root")),
            (
                "x-nemo-relay-identity-quality".into(),
                json!("spoofed-quality"),
            ),
            ("x-nemo-relay-source".into(), json!("spoofed-source")),
            ("x-nemo-relay-config-profile".into(), json!("preserved")),
        ]),
        content: json!({}),
    };

    enrich_routing_identity_headers(
        &mut request,
        RoutingIdentityHeaderContext {
            session_id: "trusted-session",
            agent_kind: AgentKind::Gateway,
            turn_index: 7,
            request_id: Some("trusted-request"),
            owner_id: None,
            parent: None,
            root: None,
            metadata: &json!({}),
        },
    );

    assert_eq!(
        request.headers["x-nemo-relay-session-id"],
        json!("trusted-session")
    );
    assert_eq!(
        request.headers["x-nemo-relay-request-id"],
        json!("trusted-request")
    );
    assert_eq!(request.headers["x-nemo-relay-agent-kind"], json!("gateway"));
    assert_eq!(request.headers["x-nemo-relay-turn-id"], json!("7"));
    assert_eq!(
        request.headers["x-nemo-relay-identity-quality"],
        json!("native")
    );
    assert_eq!(request.headers["x-nemo-relay-source"], json!("gateway"));
    for absent in [
        "x-nemo-relay-owner-id",
        "x-nemo-relay-subagent-id",
        "x-nemo-relay-parent-scope-id",
        "x-nemo-relay-root-scope-id",
    ] {
        assert!(!request.headers.contains_key(absent));
    }
    assert_eq!(
        request.headers["x-nemo-relay-config-profile"],
        json!("preserved")
    );
    assert!(
        request
            .headers
            .keys()
            .all(|name| name != "X-Nemo-Relay-Session-Id")
    );
}

async fn install_test_atif_plugin(output_directory: &Path) {
    test_close_plugin_host().unwrap();
    std::fs::create_dir_all(output_directory).unwrap();
    let config: PluginConfig = serde_json::from_value(json!({
        "version": 1,
        "components": [
            {
                "kind": "observability",
                "enabled": true,
                "config": {
                    "version": 4,
                    "atif": {
                        "enabled": true,
                        "output_directory": output_directory,
                        "filename_template": "trajectory-{session_id}.json"
                    }
                }
            }
        ]
    }))
    .unwrap();
    test_initialize_plugin_host_exact(config).await.unwrap();
}

#[tokio::test]
async fn atif_test_plugin_ignores_discovered_atof_configuration() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let project_config = temp.path().join(".nemo-relay/plugins.toml");
    std::fs::create_dir_all(project_config.parent().unwrap()).unwrap();
    std::fs::write(
        &project_config,
        r#"version = 1

[[components]]
kind = "observability"
enabled = true

[components.config]
version = 1

[components.config.atof]
enabled = true
"#,
    )
    .unwrap();
    let _cwd = crate::test_support::CwdTestScope::enter(temp.path());
    let atif_dir = temp.path().join("atif");
    install_test_atif_plugin(&atif_dir).await;
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event("hermetic-atif", "SessionStart")),
                NormalizedEvent::PromptSubmitted(session_event(
                    "hermetic-atif",
                    "UserPromptSubmit",
                )),
                NormalizedEvent::AgentEnded(session_event("hermetic-atif", "SessionEnd")),
            ],
        )
        .await
        .unwrap();
    let _trajectory = read_atif_for_session(&atif_dir, "hermetic-atif");
    test_close_plugin_host().unwrap();

    let leaked = std::fs::read_dir(temp.path())
        .unwrap()
        .filter_map(Result::ok)
        .map(|entry| entry.file_name())
        .filter_map(|name| name.into_string().ok())
        .filter(|name| name.starts_with("nemo-relay-events-") && name.ends_with(".jsonl"))
        .collect::<Vec<_>>();
    assert!(
        leaked.is_empty(),
        "test plugin setup must not activate ambient ATOF exporters: {leaked:?}"
    );
}

fn make_atof_test_exporter(output_directory: &Path, filename: &str) -> AtofExporter {
    std::fs::create_dir_all(output_directory).unwrap();
    nemo_relay_plugin_host::exporter::atof(
        AtofExporterConfig::new()
            .with_output_directory(output_directory)
            .with_filename(filename)
            .with_mode(AtofExporterMode::Overwrite),
    )
    .unwrap()
}

fn make_openinference_test_subscriber(
    scope: &str,
) -> (
    OpenTelemetrySubscriber,
    opentelemetry_sdk::trace::InMemorySpanExporter,
) {
    make_typed_test_subscriber(scope, OpenTelemetryType::OpenInference)
}

fn make_gen_ai_test_subscriber(
    scope: &str,
) -> (
    OpenTelemetrySubscriber,
    opentelemetry_sdk::trace::InMemorySpanExporter,
) {
    make_typed_test_subscriber(scope, OpenTelemetryType::GenAi)
}

fn make_typed_test_subscriber(
    scope: &str,
    otel_type: OpenTelemetryType,
) -> (
    OpenTelemetrySubscriber,
    opentelemetry_sdk::trace::InMemorySpanExporter,
) {
    let exporter = InMemorySpanExporterBuilder::new().build();
    let provider = opentelemetry_sdk::trace::SdkTracerProvider::builder()
        .with_simple_exporter(exporter.clone())
        .build();
    let subscriber = nemo_relay_plugin_host::exporter::opentelemetry_from_provider_with_type(
        provider,
        scope.to_string(),
        otel_type,
    );
    (subscriber, exporter)
}

fn attr_map(attributes: &[KeyValue]) -> HashMap<String, String> {
    attributes
        .iter()
        .map(|attribute| {
            (
                attribute.key.as_str().to_string(),
                attribute.value.to_string(),
            )
        })
        .collect()
}

fn unique_span_attributes_by_model(
    spans: &[opentelemetry_sdk::trace::SpanData],
    model_attribute: &str,
    expected_models: &[&str],
) -> HashMap<String, HashMap<String, String>> {
    let modeled_spans = spans
        .iter()
        .filter_map(|span| {
            let attributes = attr_map(&span.attributes);
            Some((attributes.get(model_attribute)?.clone(), attributes))
        })
        .collect::<Vec<_>>();
    assert_eq!(
        modeled_spans.len(),
        expected_models.len(),
        "expected exactly one modeled LLM span for each model in {model_attribute}"
    );
    for expected_model in expected_models {
        assert_eq!(
            modeled_spans
                .iter()
                .filter(|(model, _)| model == expected_model)
                .count(),
            1,
            "expected exactly one {expected_model} LLM span in {model_attribute}"
        );
    }
    modeled_spans.into_iter().collect()
}

fn read_atof_events(path: &Path) -> Vec<Value> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str::<Value>(line).unwrap())
        .collect()
}

fn event_session_id(event: &Event) -> Option<&str> {
    event
        .metadata()
        .and_then(|metadata| metadata.get("session_id"))
        .and_then(Value::as_str)
        .or_else(|| {
            if event.scope_category().is_some() {
                return None;
            }
            // Synthetic marks keep the original hook payload, so the payload session id is the
            // only stable way to keep those events in the filtered test stream.
            event.data().and_then(|data| {
                data.get("session_id")
                    .and_then(Value::as_str)
                    .or_else(|| data.get("extra")?.get("session_id").and_then(Value::as_str))
            })
        })
}

fn tracked_sessions(session_ids: &[&str]) -> Arc<HashSet<String>> {
    Arc::new(
        session_ids
            .iter()
            .map(|session_id| (*session_id).to_string())
            .collect(),
    )
}

fn register_filtered_session_subscriber(
    name: &str,
    session_ids: Arc<HashSet<String>>,
    subscriber: EventSubscriberFn,
) {
    let _ = deregister_subscriber(name);
    register_subscriber(
        name,
        Arc::new(move |event| {
            if event_session_id(event).is_some_and(|session_id| session_ids.contains(session_id)) {
                subscriber(event);
            }
        }),
    )
    .unwrap();
}

#[tokio::test]
async fn session_start_mark_carries_stable_non_overridable_identity_once() {
    let subscriber_name = "cli-session-start-identity-test";
    let session_id = "session-start-identity";
    let captured_events = Arc::new(StdMutex::new(Vec::<Event>::new()));
    let captured = Arc::clone(&captured_events);
    register_filtered_session_subscriber(
        subscriber_name,
        tracked_sessions(&[session_id]),
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    );

    let mut config = session_test_config();
    config.metadata = Some(json!({
        "user_id": "alice",
        "session_instance_id": "untrusted"
    }));
    let manager = SessionManager::new(config);
    let headers = HeaderMap::new();
    let start = SessionEvent {
        session_id: session_id.into(),
        agent_kind: AgentKind::Gateway,
        event_name: "on_session_start".into(),
        payload: json!({"ignored": true}),
        metadata: json!({}),
    };
    manager
        .apply_events(
            &headers,
            vec![
                NormalizedEvent::AgentStarted(start.clone()),
                NormalizedEvent::AgentStarted(start),
                NormalizedEvent::AgentEnded(SessionEvent {
                    session_id: session_id.into(),
                    agent_kind: AgentKind::Gateway,
                    event_name: "on_session_end".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();
    flush_subscribers().unwrap();

    let events = captured_events.lock().unwrap();
    let marks = events
        .iter()
        .filter(|event| event.scope_category().is_none() && event.name() == "session.start")
        .collect::<Vec<_>>();
    assert_eq!(
        marks.len(),
        1,
        "duplicate starts must not duplicate the mark"
    );
    let mark = marks[0];
    assert!(
        mark.data().is_none(),
        "startup hook payload must not be copied"
    );
    let metadata = mark.metadata().unwrap();
    assert_eq!(metadata["session_id"], json!(session_id));
    assert_eq!(metadata["user_id"], json!("alice"));
    let instance_id = metadata["session_instance_id"].as_str().unwrap();
    let instance_uuid = uuid::Uuid::parse_str(instance_id).unwrap();
    assert_eq!(instance_uuid.get_version(), Some(uuid::Version::SortRand));
    assert_ne!(instance_id, "untrusted");

    let agent_start = events
        .iter()
        .find(|event| {
            event.scope_category() == Some(ScopeCategory::Start)
                && event.scope_type() == Some(ScopeType::Agent)
        })
        .unwrap();
    assert_eq!(mark.parent_uuid(), Some(agent_start.uuid()));
    assert_eq!(
        agent_start.metadata().unwrap()["session_instance_id"],
        json!(instance_id)
    );
    drop(events);
    assert!(deregister_subscriber(subscriber_name).unwrap());
}

#[tokio::test]
async fn turn_root_reuses_startup_mark_instance_without_opening_a_turn() {
    let subscriber_name = "cli-turn-root-session-instance-test";
    let session_id = "turn-root-session-instance";
    let captured_events = Arc::new(StdMutex::new(Vec::<Event>::new()));
    let captured = Arc::clone(&captured_events);
    register_filtered_session_subscriber(
        subscriber_name,
        tracked_sessions(&[session_id]),
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    );

    let manager = SessionManager::new(session_test_config());
    let headers = HeaderMap::new();
    manager
        .apply_events(
            &headers,
            vec![NormalizedEvent::AgentStarted(codex_session_event(
                session_id,
                "sessionStart",
                json!({"user_id": "alice"}),
            ))],
        )
        .await
        .unwrap();
    {
        let sessions = manager.inner.lock().await;
        assert!(
            sessions
                .get(session_id)
                .unwrap()
                .root_turn
                .handle()
                .is_none()
        );
    }
    manager
        .apply_events(
            &headers,
            vec![NormalizedEvent::PromptSubmitted(codex_session_event(
                session_id,
                "UserPromptSubmit",
                json!({}),
            ))],
        )
        .await
        .unwrap();
    flush_subscribers().unwrap();

    let events = captured_events.lock().unwrap();
    let mark = events
        .iter()
        .find(|event| event.name() == "session.start")
        .unwrap();
    let turn_start = events
        .iter()
        .find(|event| {
            event.scope_category() == Some(ScopeCategory::Start) && event.name() == "codex-turn"
        })
        .unwrap();
    let instance_id = mark.metadata().unwrap()["session_instance_id"]
        .as_str()
        .unwrap();
    assert_eq!(mark.parent_uuid(), turn_start.parent_uuid());
    assert_eq!(
        turn_start.metadata().unwrap()["session_instance_id"],
        json!(instance_id)
    );
    drop(events);
    assert!(deregister_subscriber(subscriber_name).unwrap());
}

#[test]
fn session_instances_are_unique_even_when_logical_session_ids_match() {
    let first = Session::new(
        "same-session".to_string(),
        AgentKind::Codex,
        SessionConfig::default(),
    );
    let second = Session::new(
        "same-session".to_string(),
        AgentKind::Codex,
        SessionConfig::default(),
    );
    let first_root = first.scope_stack.read().unwrap().root_uuid();
    let second_root = second.scope_stack.read().unwrap().root_uuid();
    assert_ne!(first_root, second_root);
}

#[test]
fn scope_metadata_recovers_poisoned_scope_stack_for_instance_id() {
    let session = Session::new(
        "poisoned-session".to_string(),
        AgentKind::Codex,
        SessionConfig::default(),
    );
    let root_uuid = session.scope_stack.read().unwrap().root_uuid();
    let scope_stack = session.scope_stack.clone();
    std::thread::spawn(move || {
        let _guard = scope_stack.write().unwrap();
        panic!("poison session scope stack for recovery test");
    })
    .join()
    .expect_err("fixture scope stack writer should panic");

    let metadata = session.scope_metadata(Value::Null);

    assert_eq!(
        metadata["session_instance_id"],
        json!(root_uuid.to_string())
    );
}

#[test]
fn agent_version_follows_launched_harness_across_session_metadata_paths() {
    for (kind, version) in [
        (AgentKind::ClaudeCode, "2.1.121"),
        (AgentKind::Codex, "0.143.0"),
    ] {
        let config = GatewayConfig {
            launched_agent: Some(crate::configuration::LaunchedAgent {
                kind,
                version: version.into(),
            }),
            ..GatewayConfig::default()
        };
        let mut headers = HeaderMap::new();
        headers.insert(
            "x-nemo-relay-session-metadata",
            axum::http::HeaderValue::from_static(
                r#"{"team":"test","agent_version":"header-value"}"#,
            ),
        );
        let session = Session::new(
            "session".into(),
            kind,
            config.session_config_from_headers(&headers),
        );
        let metadata = json!({"agent_version": "event-value", "custom": "kept"});
        for result in [
            session.scope_metadata(metadata.clone()),
            session.event_identity_metadata(metadata.clone()),
            session.merge_llm_identity_metadata(metadata.clone(), Some("conversation")),
            session
                .trusted_boundary_metadata(Some(metadata.clone()))
                .expect("hook boundary metadata"),
        ] {
            assert_eq!(result["agent_version"], version);
            assert_eq!(result["custom"], "kept");
        }
        assert_eq!(session.trusted_boundary_metadata(None), None);
        assert_eq!(session.scope_metadata(Value::Null)["team"], "test");

        // Neither an unrelated harness nor an unwrapped session inherits this version.
        for (other_kind, session_config) in [
            (
                AgentKind::Gateway,
                config.session_config_from_headers(&headers),
            ),
            (kind, SessionConfig::default()),
        ] {
            let other = Session::new("other".into(), other_kind, session_config);
            for result in [
                other.scope_metadata(metadata.clone()),
                other.event_identity_metadata(metadata.clone()),
                other.merge_llm_identity_metadata(metadata.clone(), None),
            ] {
                assert!(result.get("agent_version").is_none());
            }
        }
    }
}

async fn apply_codex_payload(manager: &SessionManager, headers: &HeaderMap, payload: Value) {
    let outcome = crate::agents::shared::adapters::codex::adapt(payload, headers);
    manager.apply_events(headers, outcome.events).await.unwrap();
}

async fn start_codex_prompt_turn(manager: &SessionManager, headers: &HeaderMap, session_id: &str) {
    for payload in [
        json!({
            "session_id": session_id,
            "hook_event_name": "sessionStart",
            "model": "gpt-test"
        }),
        json!({
            "session_id": session_id,
            "hook_event_name": "UserPromptSubmit",
            "prompt": "Inspect the repository."
        }),
    ] {
        apply_codex_payload(manager, headers, payload).await;
    }
}

async fn run_codex_responses_tool_activity(
    manager: &SessionManager,
    headers: &HeaderMap,
    session_id: &str,
) {
    let llm = manager
        .start_llm(
            headers,
            llm_start_with_responses_task(session_id, "Inspect the repository."),
        )
        .await
        .unwrap();
    manager
        .end_llm(
            llm,
            json!({
                "id": "resp_1",
                "status": "completed",
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "tool-call-1",
                        "name": "Read",
                        "arguments": "{\"file_path\":\"README.md\"}",
                        "status": "completed"
                    }
                ]
            }),
            json!({}),
        )
        .await
        .unwrap();

    for payload in [
        json!({
            "session_id": session_id,
            "hook_event_name": "PreToolUse",
            "tool_call_id": "tool-call-1",
            "tool_name": "Read",
            "tool_input": { "file_path": "README.md" }
        }),
        json!({
            "session_id": session_id,
            "hook_event_name": "PostToolUse",
            "tool_call_id": "tool-call-1",
            "tool_name": "Read",
            "tool_output": { "content": "hello" },
            "status": "success"
        }),
    ] {
        apply_codex_payload(manager, headers, payload).await;
    }
}

async fn stop_codex_turn(manager: &SessionManager, headers: &HeaderMap, session_id: &str) {
    apply_codex_payload(
        manager,
        headers,
        json!({
            "session_id": session_id,
            "hook_event_name": "Stop",
            "response": "Done."
        }),
    )
    .await;
}

fn read_atif_for_session(output_directory: &Path, session_id: &str) -> Value {
    flush_subscribers().unwrap();
    std::fs::read_dir(output_directory)
        .unwrap()
        .filter_map(Result::ok)
        .filter_map(|entry| {
            serde_json::from_slice::<Value>(&std::fs::read(entry.path()).ok()?).ok()
        })
        .find(|trajectory| atif_matches_session(trajectory, session_id))
        .unwrap_or_else(|| panic!("expected ATIF trajectory for session {session_id}"))
}

fn atif_matches_session(trajectory: &Value, session_id: &str) -> bool {
    trajectory["session_id"] == json!(session_id)
        || trajectory["extra"]["observed_events"]
            .as_array()
            .is_some_and(|events| {
                events
                    .iter()
                    .any(|event| event_has_session_id(event, session_id))
            })
}

fn event_has_session_id(event: &Value, session_id: &str) -> bool {
    event["metadata"]["session_id"] == json!(session_id)
        || event["data"]["session_id"] == json!(session_id)
        || event["data"]["extra"]["session_id"] == json!(session_id)
}

fn active_turn_uuid(session: &Session) -> uuid::Uuid {
    active_turn_scope(session).uuid
}

fn active_turn_scope(session: &Session) -> &ScopeHandle {
    session
        .root_turn
        .handle()
        .expect("expected active turn scope")
}

async fn alignment_alias(manager: &SessionManager, session_id: &str) -> Option<SessionAlias> {
    manager.alignment.lock().await.alias_for_session(session_id)
}

async fn has_alignment_alias(manager: &SessionManager, session_id: &str) -> bool {
    manager.alignment.lock().await.has_alias(session_id)
}

async fn has_pending_alignment(manager: &SessionManager, session_id: &str) -> bool {
    manager
        .alignment
        .lock()
        .await
        .has_pending_session(session_id)
}

#[tokio::test]
async fn nests_agent_subagent_and_tool_lifecycle() {
    let config = GatewayConfig {
        system_settings: Default::default(),
        insecure_http_model_hosts: Default::default(),
        response_timeout_secs: 0,
        bind: "127.0.0.1:0".parse().unwrap(),
        openai_base_url: "http://127.0.0.1".into(),
        openai_auth_header: None,
        openai_api_key: None,
        openai_api_key_helper: None,
        anthropic_base_url: "http://127.0.0.1".into(),
        anthropic_auth_header: None,
        anthropic_api_key: None,
        anthropic_api_key_helper: None,
        chatgpt_codex_base_url: None,
        metadata: None,
        plugin_config: None,
        max_hook_payload_bytes: crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
        launched_agent: None,
        max_passthrough_body_bytes: crate::configuration::DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        openai_oidc: None,
        anthropic_oidc: None,
        openai_oidc_ignored: false,
        anthropic_oidc_ignored: false,
        gemini_base_url: "https://generativelanguage.googleapis.com".into(),
    };
    let manager = SessionManager::new(config);
    let headers = HeaderMap::new();
    let events = vec![
        NormalizedEvent::AgentStarted(SessionEvent {
            session_id: "s1".into(),
            agent_kind: AgentKind::ClaudeCode,
            event_name: "SessionStart".into(),
            payload: json!({}),
            metadata: json!({}),
        }),
        NormalizedEvent::SubagentStarted(SubagentEvent {
            session_id: "s1".into(),
            agent_kind: AgentKind::ClaudeCode,
            event_name: "SubagentStart".into(),
            subagent_id: "worker-1".into(),
            payload: json!({}),
            metadata: json!({}),
        }),
        NormalizedEvent::ToolStarted(ToolEvent {
            session_id: "s1".into(),
            agent_kind: AgentKind::ClaudeCode,
            event_name: "PreToolUse".into(),
            tool_call_id: "t1".into(),
            tool_name: "Read".into(),
            subagent_id: Some("worker-1".into()),
            arguments: json!({ "file_path": "README.md" }),
            result: Value::Null,
            status: None,
            payload: json!({}),
            metadata: json!({}),
        }),
        NormalizedEvent::ToolEnded(ToolEvent {
            session_id: "s1".into(),
            agent_kind: AgentKind::ClaudeCode,
            event_name: "PostToolUse".into(),
            tool_call_id: "t1".into(),
            tool_name: "Read".into(),
            subagent_id: Some("worker-1".into()),
            arguments: Value::Null,
            result: json!({ "ok": true }),
            status: Some("success".into()),
            payload: json!({}),
            metadata: json!({}),
        }),
        NormalizedEvent::SubagentEnded(SubagentEvent {
            session_id: "s1".into(),
            agent_kind: AgentKind::ClaudeCode,
            event_name: "SubagentStop".into(),
            subagent_id: "worker-1".into(),
            payload: json!({}),
            metadata: json!({}),
        }),
        NormalizedEvent::AgentEnded(SessionEvent {
            session_id: "s1".into(),
            agent_kind: AgentKind::ClaudeCode,
            event_name: "SessionEnd".into(),
            payload: json!({}),
            metadata: json!({}),
        }),
    ];
    manager.apply_events(&headers, events).await.unwrap();
    assert!(manager.inner.lock().await.is_empty());
}

#[tokio::test]
async fn subagent_scope_end_names_its_closing_hook() {
    let session_id = "subagent-end-closer";
    let subscriber_name = "cli-subagent-end-closer-test";
    let captured = Arc::new(StdMutex::new(
        Vec::<(String, Option<ScopeCategory>, Value)>::new(),
    ));
    let events = Arc::clone(&captured);
    register_filtered_session_subscriber(
        subscriber_name,
        tracked_sessions(&[session_id]),
        Arc::new(move |event| {
            if let Some(metadata) = event.metadata() {
                events.lock().unwrap().push((
                    event.name().to_string(),
                    event.scope_category(),
                    metadata.clone(),
                ));
            }
        }),
    );
    let hook_metadata = |hook: &str, agent_id: Option<&str>| {
        let mut metadata = json!({ "hook_event_name": hook, "session_id": session_id });
        if let Some(agent_id) = agent_id {
            metadata["agent_id"] = json!(agent_id);
        }
        metadata
    };
    let subagent_start = |agent_id: &str| {
        NormalizedEvent::SubagentStarted(SubagentEvent {
            session_id: session_id.into(),
            agent_kind: AgentKind::ClaudeCode,
            event_name: "SubagentStart".into(),
            subagent_id: agent_id.into(),
            payload: json!({ "agent_id": agent_id }),
            metadata: hook_metadata("SubagentStart", Some(agent_id)),
        })
    };

    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: session_id.into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SessionStart".into(),
                    payload: json!({}),
                    metadata: hook_metadata("SessionStart", None),
                }),
                subagent_start("stop-worker"),
                subagent_start("tool-worker"),
                subagent_start("shutdown-worker"),
                NormalizedEvent::SubagentEnded(SubagentEvent {
                    session_id: session_id.into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStop".into(),
                    subagent_id: "stop-worker".into(),
                    payload: json!({ "agent_id": "stop-worker" }),
                    metadata: hook_metadata("SubagentStop", Some("stop-worker")),
                }),
                NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: session_id.into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "PreToolUse".into(),
                    tool_call_id: "agent-call".into(),
                    tool_name: "Agent".into(),
                    subagent_id: None,
                    arguments: json!({ "prompt": "run ls" }),
                    result: Value::Null,
                    status: None,
                    payload: json!({}),
                    metadata: hook_metadata("PreToolUse", None),
                }),
                NormalizedEvent::ToolEnded(ToolEvent {
                    session_id: session_id.into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "PostToolUse".into(),
                    tool_call_id: "agent-call".into(),
                    tool_name: "Agent".into(),
                    subagent_id: None,
                    arguments: Value::Null,
                    result: json!({ "status": "completed", "agentId": "tool-worker" }),
                    status: Some("success".into()),
                    payload: json!({}),
                    metadata: hook_metadata("PostToolUse", None),
                }),
                NormalizedEvent::AgentEnded(SessionEvent {
                    session_id: session_id.into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SessionEnd".into(),
                    payload: json!({}),
                    metadata: hook_metadata("SessionEnd", None),
                }),
            ],
        )
        .await
        .unwrap();

    flush_subscribers().unwrap();
    let captured = captured.lock().unwrap();
    let scope_metadata = |name: &str, category: ScopeCategory| {
        captured
            .iter()
            .find(|(candidate, candidate_category, _)| {
                candidate == name && *candidate_category == Some(category)
            })
            .unwrap_or_else(|| panic!("{name} should have a {category:?} event"))
            .2
            .clone()
    };

    let stop_end = scope_metadata("subagent:stop-worker", ScopeCategory::End);
    assert_eq!(stop_end["hook_event_name"], json!("SubagentStop"));
    assert_eq!(stop_end["nemo_relay_scope_role"], json!("subagent"));
    assert_eq!(
        scope_metadata("subagent:tool-worker", ScopeCategory::End)["hook_event_name"],
        json!("PostToolUse")
    );
    assert_eq!(
        scope_metadata("subagent:shutdown-worker", ScopeCategory::End)["hook_event_name"],
        json!("SubagentStart")
    );
    assert_eq!(
        scope_metadata("subagent:stop-worker", ScopeCategory::Start)["hook_event_name"],
        json!("SubagentStart")
    );

    drop(captured);
    deregister_subscriber(subscriber_name).unwrap();
}

#[tokio::test]
async fn codex_child_turn_end_names_its_closing_hook() {
    let session_id = "codex-child-turn-closer";
    let subscriber_name = "cli-codex-child-turn-closer-test";
    let captured = Arc::new(StdMutex::new(
        Vec::<(String, Option<ScopeCategory>, Value)>::new(),
    ));
    let events = Arc::clone(&captured);
    register_filtered_session_subscriber(
        subscriber_name,
        tracked_sessions(&[session_id]),
        Arc::new(move |event| {
            if let Some(metadata) = event.metadata() {
                events.lock().unwrap().push((
                    event.name().to_string(),
                    event.scope_category(),
                    metadata.clone(),
                ));
            }
        }),
    );
    let hook_metadata = |hook: &str, agent_id: Option<&str>| {
        let mut metadata = json!({ "hook_event_name": hook, "session_id": session_id });
        if let Some(agent_id) = agent_id {
            metadata["agent_id"] = json!(agent_id);
        }
        metadata
    };
    let subagent_start = |agent_id: &str| {
        NormalizedEvent::SubagentStarted(SubagentEvent {
            session_id: session_id.into(),
            agent_kind: AgentKind::Codex,
            event_name: "subagentStart".into(),
            subagent_id: agent_id.into(),
            payload: json!({ "agent_id": agent_id }),
            metadata: hook_metadata("subagentStart", Some(agent_id)),
        })
    };
    let child_prompt = |agent_id: &str| {
        NormalizedEvent::PromptSubmitted(codex_session_event(
            session_id,
            "UserPromptSubmit",
            hook_metadata("userPromptSubmit", Some(agent_id)),
        ))
    };

    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(codex_session_event(
                    session_id,
                    "SessionStart",
                    hook_metadata("sessionStart", None),
                )),
                NormalizedEvent::PromptSubmitted(codex_session_event(
                    session_id,
                    "UserPromptSubmit",
                    hook_metadata("userPromptSubmit", None),
                )),
                subagent_start("stopped-worker"),
                child_prompt("stopped-worker"),
                subagent_start("sibling-worker"),
                child_prompt("sibling-worker"),
                NormalizedEvent::SubagentEnded(SubagentEvent {
                    session_id: session_id.into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "subagentStop".into(),
                    subagent_id: "stopped-worker".into(),
                    payload: json!({ "agent_id": "stopped-worker" }),
                    metadata: hook_metadata("subagentStop", Some("stopped-worker")),
                }),
                NormalizedEvent::AgentEnded(codex_session_event(
                    session_id,
                    "SessionEnd",
                    hook_metadata("sessionEnd", None),
                )),
            ],
        )
        .await
        .unwrap();

    flush_subscribers().unwrap();
    let captured = captured.lock().unwrap();
    let child_turn_end = |agent_id: &str| {
        captured
            .iter()
            .find(|(name, category, metadata)| {
                name == "codex-turn"
                    && *category == Some(ScopeCategory::End)
                    && metadata["subagent_id"] == json!(agent_id)
            })
            .unwrap_or_else(|| panic!("the child turn of {agent_id} should have closed"))
            .2
            .clone()
    };
    let subagent_end = |agent_id: &str| {
        captured
            .iter()
            .find(|(name, category, _)| {
                name == &format!("subagent:{agent_id}") && *category == Some(ScopeCategory::End)
            })
            .unwrap_or_else(|| panic!("subagent:{agent_id} should have closed"))
            .2
            .clone()
    };

    assert_eq!(
        child_turn_end("stopped-worker")["hook_event_name"],
        json!("subagentStop")
    );
    assert_eq!(
        subagent_end("stopped-worker")["hook_event_name"],
        json!("subagentStop")
    );
    assert_eq!(
        child_turn_end("sibling-worker")["hook_event_name"],
        json!("userPromptSubmit")
    );
    assert_eq!(
        subagent_end("sibling-worker")["hook_event_name"],
        json!("subagentStart")
    );

    drop(captured);
    deregister_subscriber(subscriber_name).unwrap();
}

#[tokio::test]
async fn claude_paired_tool_execution_metadata() {
    assert_harness_tool_execution_metadata(AgentKind::ClaudeCode, false).await;
}

#[tokio::test]
async fn claude_post_only_tool_execution_metadata() {
    assert_harness_tool_execution_metadata(AgentKind::ClaudeCode, true).await;
}

#[tokio::test]
async fn codex_paired_tool_execution_metadata() {
    assert_harness_tool_execution_metadata(AgentKind::Codex, false).await;
}

#[tokio::test]
async fn codex_post_only_tool_execution_metadata() {
    assert_harness_tool_execution_metadata(AgentKind::Codex, true).await;
}

#[tokio::test]
async fn pi_paired_tool_execution_metadata() {
    assert_harness_tool_execution_metadata(AgentKind::Pi, false).await;
}

#[tokio::test]
async fn pi_nested_tools_resolve_only_the_explicit_active_parent() {
    let session_id = "pi-nested-mcp-tools";
    let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
    let events = Arc::clone(&captured);
    register_filtered_session_subscriber(
        session_id,
        tracked_sessions(&[session_id]),
        Arc::new(move |event| events.lock().unwrap().push(event.clone())),
    );
    let manager = SessionManager::new(session_test_config());
    let headers = HeaderMap::new();
    for (hook, name, id, parent) in [
        ("turn_start", "", "", None),
        ("tool_call", "codemode", "outer", None),
        ("tool_call", "mcp__docs__search", "left", Some("outer")),
        ("tool_call", "mcp__docs__search", "right", Some("outer")),
        ("tool_call", "read", "deep", Some("left")),
        (
            "tool_execution_end",
            "mcp__docs__search",
            "right",
            Some("outer"),
        ),
        ("tool_execution_end", "read", "deep", Some("left")),
        (
            "tool_execution_end",
            "mcp__docs__search",
            "left",
            Some("outer"),
        ),
        // Pi also ends calls blocked before execution, with no matching tool start.
        (
            "tool_execution_end",
            "mcp__docs__delete",
            "blocked",
            Some("outer"),
        ),
        ("tool_execution_end", "codemode", "outer", None),
        ("tool_call", "mcp__docs__search", "outer/direct", None),
        ("tool_call", "read", "orphan", Some("outer")),
        ("tool_execution_end", "read", "orphan", Some("outer")),
        (
            "tool_execution_end",
            "mcp__docs__search",
            "outer/direct",
            None,
        ),
        ("tool_call", "codemode", "interrupted", None),
        ("tool_call", "read", "unfinished", Some("interrupted")),
        ("session_shutdown", "", "", None),
    ] {
        let mut payload = json!({
            "session_id": session_id, "hook_event_name": hook, "tool_name": name,
            "tool_call_id": id, "input": {}, "status": if id == "blocked" { "error" } else { "ok" },
        });
        if hook == "tool_execution_end" && id == "left" {
            payload["pi_duration_ms"] = json!(0);
        }
        if let Some(parent) = parent {
            payload["parent_tool_call_id"] = json!(parent);
        }
        let hooks = crate::agents::shared::adapters::pi::adapt(payload, &headers);
        manager.apply_events(&headers, hooks.events).await.unwrap();
        if hook == "turn_start" {
            // The model also requested a direct MCP call identical to both children.
            let mut sessions = manager.inner.lock().await;
            sessions
                .get_mut(session_id)
                .unwrap()
                .add_tool_hints_from_llm_response(
                    &json!({"output": [{
                        "type": "function_call", "call_id": "outer/direct",
                        "name": "mcp__docs__search", "arguments": "{}"
                    }]}),
                    None,
                );
        }
    }
    flush_subscribers().unwrap();
    deregister_subscriber(session_id).unwrap();
    let events = captured.lock().unwrap();
    let pair = |id: &str| {
        let pair: Vec<_> = events
            .iter()
            .filter(|e| e.tool_call_id() == Some(id))
            .collect();
        assert_eq!(pair.len(), 2, "{id}");
        assert_eq!(pair[0].parent_uuid(), pair[1].parent_uuid());
        pair[0]
    };
    let measured_end = events
        .iter()
        .find(|e| {
            e.tool_call_id() == Some("left") && e.scope_category() == Some(ScopeCategory::End)
        })
        .unwrap();
    assert_eq!(measured_end.metadata().unwrap()["pi_duration_ms"], 0);
    let outer = pair("outer");
    for id in ["left", "right"] {
        let child = pair(id);
        assert_eq!(child.parent_uuid(), Some(outer.uuid()));
        assert_eq!(child.metadata().unwrap()["parent_tool_call_id"], "outer");
        assert_eq!(child.metadata().unwrap()["mcp.method.name"], "tools/call");
    }
    assert_eq!(pair("deep").parent_uuid(), Some(pair("left").uuid()));
    let direct = pair("outer/direct");
    assert_eq!(direct.parent_uuid(), outer.parent_uuid());
    assert_eq!(
        direct.metadata().unwrap()["tool_correlation_tool_call_id"],
        "outer/direct"
    );
    assert!(
        direct
            .metadata()
            .unwrap()
            .get("parent_tool_call_id")
            .is_none()
    );
    assert_eq!(direct.metadata().unwrap()["mcp.method.name"], "tools/call");
    assert_eq!(pair("orphan").parent_uuid(), outer.parent_uuid());
    assert_eq!(
        pair("orphan").metadata().unwrap()["parent_tool_call_id"],
        "outer"
    );
    assert_eq!(
        pair("unfinished").parent_uuid(),
        Some(pair("interrupted").uuid())
    );
    let interrupted_ends: Vec<_> = events
        .iter()
        .filter(|event| event.scope_category() == Some(ScopeCategory::End))
        .filter_map(Event::tool_call_id)
        .filter(|id| matches!(*id, "interrupted" | "unfinished"))
        .collect();
    assert_eq!(interrupted_ends, ["unfinished", "interrupted"]);
    let blocked = events
        .iter()
        .find(|e| e.name() == "tool_end_without_start")
        .unwrap();
    assert_eq!(blocked.parent_uuid(), Some(outer.uuid()));
    assert_eq!(blocked.data().unwrap()["tool_call_id"], "blocked");
    assert_eq!(blocked.metadata().unwrap()["status"], "error");
}

#[tokio::test]
async fn pi_post_only_tool_execution_metadata() {
    assert_harness_tool_execution_metadata(AgentKind::Pi, true).await;
}

async fn assert_harness_tool_execution_metadata(kind: AgentKind, post_only: bool) {
    let session_id = format!("genai-{}-{post_only}", kind.as_str());
    let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
    let events = Arc::clone(&captured);
    register_filtered_session_subscriber(
        &session_id,
        tracked_sessions(&[&session_id]),
        Arc::new(move |event| events.lock().unwrap().push(event.clone())),
    );
    let manager = SessionManager::new(session_test_config());
    let (start, end, shutdown, id_key, args_key) = match kind {
        AgentKind::ClaudeCode => (
            "PreToolUse",
            "PostToolUse",
            "SessionEnd",
            "tool_use_id",
            "tool_input",
        ),
        AgentKind::Codex => (
            "preToolUse",
            "postToolUse",
            "sessionEnd",
            "tool_call_id",
            "arguments",
        ),
        AgentKind::Pi => (
            "tool_call",
            "tool_execution_end",
            "session_shutdown",
            "toolCallId",
            "input",
        ),
        AgentKind::Gateway => unreachable!(),
    };
    let session_start = if kind == AgentKind::Pi {
        "session_start"
    } else {
        "SessionStart"
    };
    let hooks = [session_start, start, end, shutdown];
    for hook in hooks {
        if post_only && hook == start {
            continue;
        }
        let mut payload = json!({
            "session_id": session_id, "hook_event_name": hook,
            "tool_name": "shell", "result": {"stdout": "/tmp"},
            "status": "success"
        });
        payload[id_key] = json!("gen-ai-call-1");
        payload[args_key] =
            json!({"command": "pwd", "description": "private invocation description"});
        let headers = HeaderMap::new();
        let outcome = match kind {
            AgentKind::ClaudeCode => {
                crate::agents::shared::adapters::claude_code::adapt(payload, &headers)
            }
            AgentKind::Codex => crate::agents::shared::adapters::codex::adapt(payload, &headers),
            AgentKind::Pi => crate::agents::shared::adapters::pi::adapt(payload, &headers),
            AgentKind::Gateway => unreachable!(),
        };
        manager
            .apply_events(&headers, outcome.events)
            .await
            .unwrap();
    }
    flush_subscribers().unwrap();
    let events = captured.lock().unwrap();
    if post_only {
        assert_harness_tool_completion_mark(kind, &events);
    } else {
        assert_harness_tool_execution_pair(kind, &events);
    }
    drop(events);
    assert!(deregister_subscriber(&session_id).unwrap());
}

fn assert_harness_tool_completion_mark(kind: AgentKind, events: &[Event]) {
    let mark = events
        .iter()
        .find(|event| event.name() == "tool_end_without_start")
        .unwrap();
    assert_eq!(mark.data().unwrap()["tool_call_id"], "gen-ai-call-1");
    assert_eq!(mark.data().unwrap()["result"]["stdout"], "/tmp");
    assert_eq!(mark.metadata().unwrap()["start_observed"], false);
    assert_eq!(mark.metadata().unwrap()["gen_ai.agent.name"], kind.as_str());
    assert!(
        events
            .iter()
            .all(|event| event.tool_call_id() != Some("gen-ai-call-1"))
    );
    assert_completion_marks_omitted_from_genai(events);
}

fn assert_harness_tool_execution_pair(kind: AgentKind, events: &[Event]) {
    let tool_events: Vec<_> = events
        .iter()
        .filter(|event| event.tool_call_id() == Some("gen-ai-call-1"))
        .collect();
    let start = tool_events
        .iter()
        .find(|event| event.scope_category() == Some(ScopeCategory::Start))
        .unwrap();
    let end = tool_events
        .iter()
        .find(|event| event.scope_category() == Some(ScopeCategory::End))
        .unwrap();
    assert_eq!(
        tool_events.len(),
        2,
        "one start/end pair for a matched completion"
    );
    assert_eq!(start.uuid(), end.uuid());
    assert_eq!(start.parent_uuid(), end.parent_uuid());
    assert!(start.parent_uuid().is_some());
    let metadata = start.metadata().unwrap();
    assert_eq!(
        metadata["gen_ai.tool.type"],
        "function",
        "{}",
        kind.as_str()
    );
    assert_eq!(metadata["gen_ai.agent.name"], kind.as_str());
    assert_eq!(
        metadata["nemo_relay.tool.execution.defaults"]["gen_ai.tool.type"],
        "function"
    );
    assert_eq!(
        metadata["nemo_relay.tool.execution.defaults"]["gen_ai.agent.name"],
        kind.as_str()
    );
    assert!(metadata.get("gen_ai.tool.description").is_none());
    assert_harness_genai_tool_span(kind, events);
}

fn assert_harness_genai_tool_span(kind: AgentKind, events: &[Event]) {
    let exporter = InMemorySpanExporterBuilder::new().build();
    let provider = opentelemetry_sdk::trace::SdkTracerProvider::builder()
        .with_simple_exporter(exporter.clone())
        .build();
    let subscriber = nemo_relay_plugin_host::exporter::opentelemetry_from_provider_with_type(
        provider,
        "harness-tool-metadata",
        OpenTelemetryType::GenAi,
    );
    for event in events {
        subscriber.subscriber()(event);
    }
    subscriber.force_flush().unwrap();
    let spans = exporter.get_finished_spans().unwrap();
    let tool = spans
        .iter()
        .find(|span| span.name == "execute_tool shell")
        .unwrap();
    let attrs = attr_map(&tool.attributes);
    assert_eq!(attrs["gen_ai.agent.name"], kind.as_str());
    assert_eq!(attrs["gen_ai.tool.type"], "function");
    assert_eq!(attrs["gen_ai.tool.call.id"], "gen-ai-call-1");
    assert_eq!(
        serde_json::from_str::<Value>(&attrs["gen_ai.tool.call.arguments"]).unwrap()["command"],
        "pwd"
    );
    assert_eq!(
        serde_json::from_str::<Value>(&attrs["gen_ai.tool.call.result"]).unwrap()["stdout"],
        "/tmp"
    );
    assert!(
        spans
            .iter()
            .any(|span| span.span_context.span_id() == tool.parent_span_id)
    );
    subscriber.shutdown().unwrap();
}

#[test]
fn tool_execution_metadata_preserves_explicit_values_and_subagent_identity() {
    for kind in [
        AgentKind::ClaudeCode,
        AgentKind::Codex,
        AgentKind::Pi,
        AgentKind::Gateway,
    ] {
        let session = Session::new("metadata-policy".into(), kind, SessionConfig::default());
        let mut explicit = json!({"gen_ai.tool.type": "extension", "gen_ai.agent.name": "custom-agent", "gen_ai.tool.description": "explicit"});
        let expected = explicit.clone();
        session.apply_tool_execution_metadata(&mut explicit, Some("worker-1"), None);
        assert_eq!(explicit, expected);
        let mut metadata = json!({});
        session.apply_tool_execution_metadata(&mut metadata, Some("worker-1"), None);
        assert_eq!(metadata["gen_ai.agent.name"], "subagent:worker-1");
        assert_eq!(
            metadata.get("gen_ai.tool.type").and_then(Value::as_str),
            kind.tool_execution_type()
        );
        let mut absent = Value::Null;
        session.apply_tool_execution_metadata(&mut absent, None, None);
        assert!(absent.is_null());
    }
    let gateway = Session::new(
        "gateway-policy".into(),
        AgentKind::Gateway,
        SessionConfig::default(),
    );
    let mut metadata = json!({});
    gateway.apply_tool_execution_metadata(&mut metadata, None, None);
    assert_eq!(
        metadata,
        json!({}),
        "generic gateway must not invent execution semantics"
    );
}

#[test]
fn tool_execution_metadata_normalizes_default_provenance() {
    for kind in [AgentKind::ClaudeCode, AgentKind::Codex, AgentKind::Pi] {
        let session = Session::new("provenance-policy".into(), kind, SessionConfig::default());
        for provenance in [
            Value::Null,
            json!(true),
            json!(42),
            json!("invalid"),
            json!([]),
            json!({"existing": "retained"}),
        ] {
            let mut metadata = json!({"nemo_relay.tool.execution.defaults": provenance});
            session.apply_tool_execution_metadata(&mut metadata, None, None);
            let defaults = &metadata["nemo_relay.tool.execution.defaults"];
            assert_eq!(defaults["gen_ai.tool.type"], "function");
            assert_eq!(defaults["gen_ai.agent.name"], kind.as_str());
            if provenance.is_object() {
                assert_eq!(defaults["existing"], "retained");
            }
        }
        // Explicit values equal to the harness defaults must not gain provenance.
        let mut explicit =
            json!({"gen_ai.tool.type": "function", "gen_ai.agent.name": kind.as_str()});
        let expected = explicit.clone();
        session.apply_tool_execution_metadata(&mut explicit, None, None);
        assert_eq!(explicit, expected);
    }
}

#[test]
fn tool_execution_metadata_respects_aliases_and_ignores_invalid_strings() {
    for kind in [AgentKind::ClaudeCode, AgentKind::Codex, AgentKind::Pi] {
        let session = Session::new("alias-policy".into(), kind, SessionConfig::default());
        for canonical in [Value::Null, json!(""), json!("  "), json!(false)] {
            let mut metadata = json!({
                "gen_ai.tool.type": canonical,
                "gen_ai.agent.name": canonical,
                "tool_type": "datastore", "agent_name": "researcher"
            });
            let expected = metadata.clone();
            session.apply_tool_execution_metadata(&mut metadata, None, None);
            assert_eq!(metadata, expected);
        }
        let mut metadata = json!({"tool_type": "extension", "agent_name": "explicit"});
        let expected = metadata.clone();
        session.apply_tool_execution_metadata(&mut metadata, None, None);
        assert_eq!(metadata, expected);
        let mut invalid = json!({"gen_ai.tool.type": false, "agent_name": " "});
        session.apply_tool_execution_metadata(&mut invalid, None, None);
        assert_eq!(invalid["gen_ai.tool.type"], "function");
        assert_eq!(invalid["gen_ai.agent.name"], kind.as_str());
    }
}

#[tokio::test]
async fn parallel_subagents_are_siblings_under_turn_scope() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let subscriber_name = "cli-subagent-gen-ai-identity";
    let (subscriber, exporter) = make_gen_ai_test_subscriber(subscriber_name);
    subscriber.register(subscriber_name).unwrap();
    let manager = SessionManager::new(session_test_config());
    let mut start = session_event("sibling-subagents", "SessionStart");
    start.metadata = json!({"agent_type": "main-reviewer"});
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(start),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "sibling-subagents".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker-1".into(),
                    payload: json!({}),
                    metadata: json!({"agent_type": "Explore"}),
                }),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "sibling-subagents".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker-2".into(),
                    payload: json!({}),
                    metadata: json!({"agent_type": "Explore"}),
                }),
            ],
        )
        .await
        .unwrap();

    let sessions = manager.inner.lock().await;
    let session = sessions.get("sibling-subagents").unwrap();
    assert!(session.agent_scope.is_none());
    let turn_uuid = active_turn_uuid(session);
    assert_eq!(
        session
            .subagents
            .get("worker-1")
            .unwrap()
            .scope_handle
            .scope_type,
        ScopeType::Agent
    );
    assert_eq!(
        session
            .subagents
            .get("worker-1")
            .unwrap()
            .scope_handle
            .metadata
            .as_ref()
            .unwrap()["nemo_relay_scope_role"],
        json!("subagent")
    );
    assert_eq!(
        session
            .subagents
            .get("worker-1")
            .unwrap()
            .scope_handle
            .parent_uuid,
        Some(turn_uuid)
    );
    assert_eq!(
        session
            .subagents
            .get("worker-2")
            .unwrap()
            .scope_handle
            .parent_uuid,
        Some(turn_uuid)
    );
    drop(sessions);

    manager.close_all("test_shutdown").await.unwrap();
    flush_subscribers().unwrap();
    subscriber.force_flush().unwrap();
    assert!(subscriber.deregister(subscriber_name).unwrap());
    let spans = exporter.get_finished_spans().unwrap();
    let parent = spans
        .iter()
        .find(|span| span.name == "invoke_agent main-reviewer")
        .expect("expected named main-agent turn");
    for id in ["worker-1", "worker-2"] {
        let child = spans
            .iter()
            .find(|span| span.name == format!("invoke_agent subagent:{id}"))
            .expect("expected distinct subagent span");
        assert_eq!(child.parent_span_id, parent.span_context.span_id());
        assert_eq!(
            child.span_context.trace_id(),
            parent.span_context.trace_id()
        );
        assert_eq!(
            attr_map(&child.attributes)["gen_ai.agent.name"],
            format!("subagent:{id}")
        );
        assert!(!attr_map(&child.attributes).contains_key("gen_ai.agent.id"));
    }
    subscriber.shutdown().unwrap();
}

#[tokio::test]
async fn codex_turn_is_custom_scope_with_turn_role_metadata() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(codex_session_event(
                    "codex-turn-agent",
                    "SessionStart",
                    json!({ "transcript_path": "/tmp/session.jsonl" }),
                )),
                NormalizedEvent::PromptSubmitted(SessionEvent {
                    session_id: "codex-turn-agent".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "UserPromptSubmit".into(),
                    payload: json!({ "prompt": "inspect the repo" }),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let sessions = manager.inner.lock().await;
    let session = sessions.get("codex-turn-agent").unwrap();
    assert!(session.agent_scope.is_none());
    let turn = active_turn_scope(session);
    assert_eq!(turn.name, "codex-turn");
    assert_eq!(turn.scope_type, ScopeType::Custom);
    assert_eq!(
        turn.metadata.as_ref().unwrap()["nemo_relay_scope_role"],
        json!("turn")
    );
}

#[test]
fn apply_start_alias_overrides_conflicting_subagent_id() {
    let mut start = llm_start();
    start.session_id = Some("child-session".into());
    start.subagent_id = Some("stale-subagent".into());
    start.metadata = json!({ "request": "metadata" });
    let alias = SessionAlias::new(
        "parent-session".into(),
        "child-session".into(),
        AgentKind::Codex,
        json!({ "alias": "metadata" }),
    );

    apply_start_alias(&mut start, &alias);

    assert_eq!(start.session_id.as_deref(), Some("parent-session"));
    assert_eq!(start.subagent_id.as_deref(), Some("child-session"));
    assert_eq!(start.metadata["request"], json!("metadata"));
    assert_eq!(start.metadata["alias"], json!("metadata"));
}

#[tokio::test]
async fn gateway_response_bookkeeping_preserves_parent_output_and_child_tool_hints() {
    for method in ["owned", "borrowed", "immediate"] {
        let manager = SessionManager::new(session_test_config());
        let root_id = "response-bookkeeping";
        manager
            .apply_events(
                &HeaderMap::new(),
                vec![NormalizedEvent::AgentStarted(session_event(
                    root_id,
                    "SessionStart",
                ))],
            )
            .await
            .unwrap();
        let response = json!({"output_text": "outside a turn"});
        if method == "immediate" {
            assert!(manager.try_record_gateway_response_hints(
                &manager.test_gateway_call_context(root_id, None, None).await,
                &response,
                &mut None
            ));
        } else {
            manager
                .record_gateway_response_hints(
                    &manager.test_gateway_call_context(root_id, None, None).await,
                    Cow::Borrowed(&response),
                    None,
                )
                .await;
        }
        assert!(
            manager.inner.lock().await[root_id]
                .root_turn
                .model_output()
                .is_none()
        );
        manager
            .apply_events(
                &HeaderMap::new(),
                vec![
                    NormalizedEvent::PromptSubmitted(SessionEvent {
                        session_id: root_id.into(),
                        agent_kind: AgentKind::ClaudeCode,
                        event_name: "UserPromptSubmit".into(),
                        payload: json!({"prompt": "summarize"}),
                        metadata: json!({}),
                    }),
                    NormalizedEvent::SubagentStarted(SubagentEvent {
                        session_id: root_id.into(),
                        agent_kind: AgentKind::ClaudeCode,
                        event_name: "SubagentStart".into(),
                        subagent_id: "worker".into(),
                        payload: json!({}),
                        metadata: json!({}),
                    }),
                ],
            )
            .await
            .unwrap();
        let original_parent_identifier = manager.inner.lock().await[root_id]
            .root_turn
            .handle()
            .map(|handle| handle.uuid);
        let parent_response = json!({"output_text": "parent answer"});
        let child_response = json!({"output": [{
            "type": "function_call", "call_id": "child-tool", "name": "Bash",
            "arguments": "{\"command\":\"cargo test\"}"
        }]});
        for (response, owner) in [
            (&parent_response, None::<String>),
            (&child_response, Some("worker".into())),
        ] {
            if method == "immediate" {
                assert!(
                    manager.try_record_gateway_response_hints(
                        &manager
                            .test_gateway_call_context(
                                root_id,
                                owner.as_deref(),
                                original_parent_identifier
                            )
                            .await,
                        response,
                        &mut None
                    )
                );
                continue;
            }
            let response = if method == "borrowed" {
                Cow::Borrowed(response)
            } else {
                Cow::Owned(response.clone())
            };
            manager
                .record_gateway_response_hints(
                    &manager
                        .test_gateway_call_context(
                            root_id,
                            owner.as_deref(),
                            original_parent_identifier,
                        )
                        .await,
                    response,
                    None,
                )
                .await;
        }
        manager.alignment.lock().await.insert_alias(
            "child-session".into(),
            SessionAlias::new(root_id.into(), "worker".into(), AgentKind::Codex, json!({})),
        );
        let mut aliased_response = child_response.clone();
        aliased_response["output"][0]["call_id"] = json!("aliased-tool");
        if method == "immediate" {
            assert!(
                manager.try_record_gateway_response_hints(
                    &manager
                        .test_gateway_call_context("child-session", None, None)
                        .await,
                    &aliased_response,
                    &mut None
                )
            );
        } else {
            manager
                .record_gateway_response_hints(
                    &manager
                        .test_gateway_call_context("child-session", None, None)
                        .await,
                    Cow::Borrowed(&aliased_response),
                    None,
                )
                .await;
        }
        {
            let sessions = manager.inner.lock().await;
            let root = &sessions[root_id];
            assert_eq!(root.root_turn.model_output(), Some(&parent_response));
            let hint = &root.correlation.pending_tool_hints.last().unwrap().hint;
            assert_eq!(hint.subagent_id.as_deref(), Some("worker"));
            assert_eq!(hint.tool_call_id.as_deref(), Some("aliased-tool"));
            assert_eq!(hint.tool_name.as_deref(), Some("Bash"));
            assert_eq!(hint.arguments, json!({"command": "cargo test"}));
        }
        manager.close_all("test_shutdown").await.unwrap();
    }
}

async fn record_response_by_method(
    manager: &SessionManager,
    method: &str,
    session_identifier: &str,
    owner_subagent_identifier: Option<String>,
    original_parent_identifier: Option<uuid::Uuid>,
    response: &Value,
) {
    let context = manager
        .test_gateway_call_context(
            session_identifier,
            owner_subagent_identifier.as_deref(),
            original_parent_identifier,
        )
        .await;
    record_response_with_context(manager, method, &context, response).await;
}

async fn record_response_with_context(
    manager: &SessionManager,
    method: &str,
    context: &GatewayCallContext,
    response: &Value,
) {
    match method {
        "immediate" => {
            assert!(manager.try_record_gateway_response_hints(context, response, &mut None))
        }
        "owned" | "borrowed" => {
            manager
                .record_gateway_response_hints(
                    context,
                    if method == "owned" {
                        Cow::Owned(response.clone())
                    } else {
                        Cow::Borrowed(response)
                    },
                    None,
                )
                .await
        }
        _ => unreachable!("unknown response recording method"),
    }
}

#[tokio::test]
async fn gateway_response_bookkeeping_rejects_stale_root_output_and_hints() {
    for method in ["owned", "borrowed", "immediate"] {
        for boundary in ["closed", "next-turn", "reused-session"] {
            let manager = SessionManager::new(session_test_config());
            let headers = HeaderMap::new();
            let session_identifier = "stale-root-bookkeeping";
            start_codex_prompt_turn(&manager, &headers, session_identifier).await;
            let previous = manager
                .prepare_gateway_call(
                    &headers,
                    llm_start_with_responses_task(session_identifier, "Inspect the repository."),
                )
                .await
                .unwrap();
            let previous_parent_identifier = previous.parent.as_ref().map(|handle| handle.uuid);
            assert!(previous_parent_identifier.is_some());
            apply_codex_payload(
                &manager,
                &headers,
                json!({
                    "session_id": session_identifier, "hook_event_name": "Interrupt"
                }),
            )
            .await;
            // Finish accounting against its original session before testing session ID reuse.
            manager
                .finish_gateway_call(&previous.context, previous.session_finish)
                .await;
            if boundary == "reused-session" {
                manager
                    .apply_events(
                        &headers,
                        vec![NormalizedEvent::AgentEnded(codex_session_event(
                            session_identifier,
                            "SessionEnd",
                            json!({}),
                        ))],
                    )
                    .await
                    .unwrap();
                assert!(!manager.inner.lock().await.contains_key(session_identifier));
            }
            let current = if boundary == "closed" {
                None
            } else {
                start_codex_prompt_turn(&manager, &headers, session_identifier).await;
                Some(
                    manager
                        .prepare_gateway_call(
                            &headers,
                            llm_start_with_responses_task(
                                session_identifier,
                                "Inspect the repository.",
                            ),
                        )
                        .await
                        .unwrap(),
                )
            };
            let current_parent_identifier = current
                .as_ref()
                .and_then(|preparation| preparation.parent.as_ref())
                .map(|handle| handle.uuid);
            assert_ne!(previous_parent_identifier, current_parent_identifier);
            let current_response = json!({"output_text": "Answer B", "output": [{
                "type": "function_call", "call_id": "current-tool", "name": "Read", "arguments": "{}"
            }]});
            if current.is_some() {
                record_response_by_method(
                    &manager,
                    method,
                    session_identifier,
                    None,
                    current_parent_identifier,
                    &current_response,
                )
                .await;
            }
            let stale_response = json!({"output_text": "Answer A", "output": [{
                "type": "function_call", "call_id": "stale-tool", "name": "Read", "arguments": "{}"
            }]});
            for original_parent_identifier in [previous_parent_identifier, None] {
                record_response_by_method(
                    &manager,
                    method,
                    session_identifier,
                    None,
                    original_parent_identifier,
                    &stale_response,
                )
                .await;
            }
            {
                let sessions = manager.inner.lock().await;
                let session = &sessions[session_identifier];
                assert_eq!(
                    session.root_turn.model_output(),
                    current.as_ref().map(|_| &current_response),
                    "{method}: {boundary}"
                );
                let tool_identifiers = session
                    .correlation
                    .pending_tool_hints
                    .iter()
                    .map(|pending| pending.hint.tool_call_id.as_deref())
                    .collect::<Vec<_>>();
                assert_eq!(
                    tool_identifiers,
                    if current.is_some() {
                        vec![Some("current-tool")]
                    } else {
                        vec![]
                    },
                    "{method}: {boundary}"
                );
            }
            if let Some(current) = current {
                manager
                    .finish_gateway_call(&current.context, current.session_finish)
                    .await;
            }
            manager.close_all("test_shutdown").await.unwrap();
        }
    }
}

#[tokio::test]
async fn gateway_response_bookkeeping_preserves_live_child_hints_after_parent_interrupt() {
    for method in ["owned", "borrowed", "immediate"] {
        let manager = SessionManager::new(session_test_config());
        let headers = HeaderMap::new();
        let session_identifier = "child-response-after-interrupt";
        start_codex_prompt_turn(&manager, &headers, session_identifier).await;
        manager
            .apply_events(
                &headers,
                vec![NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: session_identifier.into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                })],
            )
            .await
            .unwrap();
        let mut request =
            llm_start_with_responses_task(session_identifier, "Inspect the repository.");
        request.subagent_id = Some("worker".into());
        let preparation = manager
            .prepare_gateway_call(&headers, request)
            .await
            .unwrap();
        assert_eq!(preparation.owner_subagent_id.as_deref(), Some("worker"));
        let original_parent_identifier = preparation.parent.as_ref().map(|handle| handle.uuid);
        apply_codex_payload(
            &manager,
            &headers,
            json!({
                "session_id": session_identifier, "hook_event_name": "Interrupt"
            }),
        )
        .await;
        let response = json!({"output_text": "child answer", "output": [{
            "type": "function_call", "call_id": "child-tool", "name": "Read", "arguments": "{}"
        }]});
        record_response_by_method(
            &manager,
            method,
            session_identifier,
            Some("worker".into()),
            original_parent_identifier,
            &response,
        )
        .await;
        {
            let sessions = manager.inner.lock().await;
            let session = &sessions[session_identifier];
            assert!(!session.root_turn.is_open());
            assert_eq!(session.correlation.pending_tool_hints.len(), 1);
            assert_eq!(
                session.correlation.pending_tool_hints[0]
                    .hint
                    .subagent_id
                    .as_deref(),
                Some("worker")
            );
        }
        manager
            .apply_events(
                &headers,
                vec![NormalizedEvent::SubagentEnded(SubagentEvent {
                    session_id: session_identifier.into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "SubagentStop".into(),
                    subagent_id: "worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                })],
            )
            .await
            .unwrap();
        manager
            .finish_gateway_call(&preparation.context, preparation.session_finish)
            .await;
        assert!(
            manager.inner.lock().await[session_identifier]
                .completed_subagents
                .contains("worker")
        );
        let hints_before = manager.inner.lock().await[session_identifier]
            .correlation
            .pending_tool_hints
            .len();
        record_response_by_method(
            &manager,
            method,
            session_identifier,
            Some("worker".into()),
            original_parent_identifier,
            &response,
        )
        .await;
        assert_eq!(
            manager.inner.lock().await[session_identifier]
                .correlation
                .pending_tool_hints
                .len(),
            hints_before
        );
        manager.close_all("test_shutdown").await.unwrap();
    }
}

#[derive(Clone, Debug, PartialEq)]
struct DelayedCompletionSnapshot {
    turn_identifier: Option<uuid::Uuid>,
    output: Option<Value>,
    tool_hints: Vec<(Option<String>, Option<String>)>,
    last_activity: Instant,
    active_gateway_calls: usize,
    active_worker_calls: HashMap<String, usize>,
    worker_activity: HashMap<String, (uuid::Uuid, Instant)>,
    cleanup_eligible: bool,
}

async fn delayed_completion_snapshot(
    manager: &SessionManager,
    session_identifier: &str,
) -> Option<DelayedCompletionSnapshot> {
    let sessions = manager.inner.lock().await;
    let session = sessions.get(session_identifier)?;
    Some(DelayedCompletionSnapshot {
        turn_identifier: session.root_turn.handle().map(|handle| handle.uuid),
        output: session.root_turn.model_output().cloned(),
        tool_hints: session
            .correlation
            .pending_tool_hints
            .iter()
            .map(|pending| {
                (
                    pending.hint.subagent_id.clone(),
                    pending.hint.tool_call_id.clone(),
                )
            })
            .collect(),
        last_activity: session.last_activity,
        active_gateway_calls: session.active_gateway_calls,
        active_worker_calls: session.active_subagent_gateway_calls.clone(),
        worker_activity: session
            .subagents
            .iter()
            .map(|(identifier, worker)| {
                (
                    identifier.clone(),
                    (worker.scope_handle.uuid, worker.last_activity),
                )
            })
            .collect(),
        cleanup_eligible: session.needs_idle_cleanup(
            session_now() + AGENT_IDLE_TIMEOUT + Duration::from_secs(1),
            AGENT_IDLE_TIMEOUT,
        ),
    })
}

fn delayed_completion_response(tool_identifier: &str) -> Value {
    json!({"output_text": tool_identifier, "output": [{
        "type": "function_call", "call_id": tool_identifier,
        "name": "Read", "arguments": "{}"
    }]})
}

async fn prepare_delayed_completion_request(
    manager: &SessionManager,
    session_identifier: &str,
    worker_identifier: Option<&str>,
) -> GatewayCallPrep {
    let mut request = llm_start_with_responses_task(session_identifier, "Inspect the repository.");
    request.subagent_id = worker_identifier.map(str::to_owned);
    manager
        .prepare_gateway_call(&HeaderMap::new(), request)
        .await
        .unwrap()
}

async fn finish_delayed_completion_request(
    manager: &SessionManager,
    preparation: &GatewayCallPrep,
) {
    manager
        .finish_gateway_call(&preparation.context, preparation.session_finish)
        .await;
}

async fn record_delayed_completion(
    manager: &SessionManager,
    method: &str,
    preparation: &GatewayCallPrep,
    response: &Value,
) {
    record_response_with_context(manager, method, &preparation.context, response).await;
}

async fn reused_worker_completion_fixture() -> (SessionManager, GatewayCallPrep, GatewayCallPrep) {
    let manager = SessionManager::new(session_test_config());
    start_codex_prompt_turn(&manager, &HeaderMap::new(), "worker-reuse").await;
    start_delayed_completion_alias(&manager, "worker", "worker-reuse").await;
    let original = prepare_delayed_completion_request(&manager, "worker", None).await;
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentEnded(codex_session_event(
                "worker",
                "SessionEnd",
                json!({}),
            ))],
        )
        .await
        .unwrap();
    assert!(!has_alignment_alias(&manager, "worker").await);
    // Direct late SubagentStart hooks are tombstoned; a new child SessionStart
    // reaches the supported alias-promotion path that creates a replacement.
    start_delayed_completion_alias(&manager, "worker", "worker-reuse").await;
    let replacement = prepare_delayed_completion_request(&manager, "worker", None).await;
    assert_eq!(original.owner_subagent_id.as_deref(), Some("worker"));
    assert_eq!(replacement.owner_subagent_id.as_deref(), Some("worker"));
    assert_ne!(
        original.parent.as_ref().unwrap().uuid,
        replacement.parent.as_ref().unwrap().uuid
    );
    (manager, original, replacement)
}

#[tokio::test]
async fn delayed_worker_response_preserves_reused_worker() {
    SESSION_CLOCK_OVERRIDE
        .scope(std::cell::Cell::new(Instant::now()), async {
            let mut observations = Vec::new();
            for method in ["immediate", "borrowed"] {
                let (manager, original, replacement) = reused_worker_completion_fixture().await;
                record_delayed_completion(
                    &manager,
                    method,
                    &replacement,
                    &delayed_completion_response("current-tool"),
                )
                .await;
                let before = delayed_completion_snapshot(&manager, "worker-reuse")
                    .await
                    .unwrap();
                SESSION_CLOCK_OVERRIDE
                    .with(|clock| clock.set(clock.get() + Duration::from_secs(1)));
                record_delayed_completion(
                    &manager,
                    method,
                    &original,
                    &delayed_completion_response("stale-tool"),
                )
                .await;
                let after = delayed_completion_snapshot(&manager, "worker-reuse").await;
                finish_delayed_completion_request(&manager, &original).await;
                finish_delayed_completion_request(&manager, &replacement).await;
                manager.close_all("test_shutdown").await.unwrap();
                observations.push((method, before, after));
            }
            for (method, before, after) in observations {
                assert_eq!(
                    before.tool_hints,
                    vec![(Some("worker".into()), Some("current-tool".into()))],
                    "{method}: the replacement response must be accepted"
                );
                assert_eq!(
                    after,
                    Some(before),
                    "{method}: old response changed replacement"
                );
            }
        })
        .await;
}

#[tokio::test]
async fn delayed_worker_cleanup_preserves_reused_worker() {
    SESSION_CLOCK_OVERRIDE
        .scope(std::cell::Cell::new(Instant::now()), async {
            let (manager, original, replacement) = reused_worker_completion_fixture().await;
            let mut expected = delayed_completion_snapshot(&manager, "worker-reuse")
                .await
                .unwrap();
            SESSION_CLOCK_OVERRIDE.with(|clock| clock.set(clock.get() + Duration::from_secs(1)));
            finish_delayed_completion_request(&manager, &original).await;
            let after_original = delayed_completion_snapshot(&manager, "worker-reuse").await;
            // The old request still releases its reservation in the original session.
            expected.active_gateway_calls -= 1;
            *expected.active_worker_calls.get_mut("worker").unwrap() -= 1;
            SESSION_CLOCK_OVERRIDE.with(|clock| clock.set(clock.get() + Duration::from_secs(1)));
            finish_delayed_completion_request(&manager, &replacement).await;
            let after_replacement = delayed_completion_snapshot(&manager, "worker-reuse")
                .await
                .unwrap();
            let replacement_completed_at = session_now();
            manager.close_all("test_shutdown").await.unwrap();

            assert_eq!(after_replacement.active_gateway_calls, 0);
            assert!(after_replacement.active_worker_calls.is_empty());
            assert_eq!(
                after_replacement.worker_activity["worker"].1, replacement_completed_at,
                "the replacement's own cleanup must refresh it"
            );
            assert_eq!(expected.active_gateway_calls, 1);
            assert_eq!(expected.active_worker_calls["worker"], 1);
            assert_eq!(
                after_original,
                Some(expected),
                "old cleanup changed replacement activity"
            );
        })
        .await;
}

#[tokio::test]
async fn delayed_session_completion_preserves_recreated_session() {
    SESSION_CLOCK_OVERRIDE
        .scope(std::cell::Cell::new(Instant::now()), async {
            let mut observations = Vec::new();
            for method in ["immediate", "borrowed"] {
                let manager = SessionManager::new(session_test_config());
                let identifier = "recreated-pending-session";
                start_codex_prompt_turn(&manager, &HeaderMap::new(), identifier).await;
                let original = prepare_delayed_completion_request(&manager, identifier, None).await;
                manager
                    .apply_events(
                        &HeaderMap::new(),
                        vec![NormalizedEvent::AgentEnded(codex_session_event(
                            identifier,
                            "SessionEnd",
                            json!({}),
                        ))],
                    )
                    .await
                    .unwrap();
                assert!(!manager.inner.lock().await.contains_key(identifier));
                start_codex_prompt_turn(&manager, &HeaderMap::new(), identifier).await;
                let replacement =
                    prepare_delayed_completion_request(&manager, identifier, None).await;
                assert_ne!(
                    original.parent.as_ref().unwrap().uuid,
                    replacement.parent.as_ref().unwrap().uuid
                );
                let current_response = delayed_completion_response("current-tool");
                record_delayed_completion(&manager, method, &replacement, &current_response).await;
                let before = delayed_completion_snapshot(&manager, identifier)
                    .await
                    .unwrap();
                SESSION_CLOCK_OVERRIDE
                    .with(|clock| clock.set(clock.get() + Duration::from_secs(1)));
                record_delayed_completion(
                    &manager,
                    method,
                    &original,
                    &delayed_completion_response("stale-tool"),
                )
                .await;
                let after_response = delayed_completion_snapshot(&manager, identifier).await;
                finish_delayed_completion_request(&manager, &original).await;
                let after_cleanup = delayed_completion_snapshot(&manager, identifier).await;
                finish_delayed_completion_request(&manager, &replacement).await;
                let after_replacement = delayed_completion_snapshot(&manager, identifier).await;
                manager.close_all("test_shutdown").await.unwrap();
                observations.push((
                    method,
                    current_response,
                    before,
                    after_response,
                    after_cleanup,
                    after_replacement,
                ));
            }
            for (
                method,
                current_response,
                before,
                after_response,
                after_cleanup,
                after_replacement,
            ) in observations
            {
                assert_eq!(
                    before.output,
                    Some(current_response),
                    "{method}: current response control"
                );
                assert_eq!(before.tool_hints, vec![(None, Some("current-tool".into()))]);
                assert_eq!(before.active_gateway_calls, 1);
                assert!(!before.cleanup_eligible);
                assert_eq!(
                    after_replacement.unwrap().active_gateway_calls,
                    0,
                    "{method}: current cleanup control"
                );
                assert_eq!(
                    after_response,
                    Some(before.clone()),
                    "{method}: old response changed recreated session"
                );
                assert_eq!(
                    after_cleanup,
                    Some(before),
                    "{method}: old cleanup changed recreated session"
                );
            }
        })
        .await;
}

async fn start_delayed_completion_alias(
    manager: &SessionManager,
    identifier: &str,
    parent_identifier: &str,
) {
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(SessionEvent {
                session_id: identifier.into(),
                agent_kind: AgentKind::Codex,
                event_name: "SessionStart".into(),
                payload: json!({"source": {"subagent": {"thread_spawn": {
                    "parent_thread_id": parent_identifier
                }}}}),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();
}

async fn reassigned_alias_completion_fixture(
    reuse_parent_identifier: bool,
) -> (SessionManager, GatewayCallPrep, GatewayCallPrep) {
    let manager = SessionManager::new(session_test_config());
    start_codex_prompt_turn(&manager, &HeaderMap::new(), "original-parent").await;
    start_delayed_completion_alias(&manager, "aliased-worker", "original-parent").await;
    let original = prepare_delayed_completion_request(&manager, "aliased-worker", None).await;
    assert_eq!(original.session_id, "original-parent");
    assert_eq!(
        original.owner_subagent_id.as_deref(),
        Some("aliased-worker")
    );
    let ended_identifier = if reuse_parent_identifier {
        "original-parent"
    } else {
        "aliased-worker"
    };
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentEnded(codex_session_event(
                ended_identifier,
                "SessionEnd",
                json!({}),
            ))],
        )
        .await
        .unwrap();
    assert!(!has_alignment_alias(&manager, "aliased-worker").await);
    start_codex_prompt_turn(&manager, &HeaderMap::new(), "replacement-parent").await;
    start_delayed_completion_alias(&manager, ended_identifier, "replacement-parent").await;
    let replacement = prepare_delayed_completion_request(&manager, ended_identifier, None).await;
    assert_eq!(replacement.session_id, "replacement-parent");
    assert_eq!(
        replacement.owner_subagent_id.as_deref(),
        Some(ended_identifier)
    );
    (manager, original, replacement)
}

async fn observe_delayed_alias_completion(
    method: &str,
    reuse_parent_identifier: bool,
) -> (
    DelayedCompletionSnapshot,
    Option<DelayedCompletionSnapshot>,
    Option<DelayedCompletionSnapshot>,
) {
    let (manager, original, replacement) =
        reassigned_alias_completion_fixture(reuse_parent_identifier).await;
    record_delayed_completion(
        &manager,
        method,
        &replacement,
        &delayed_completion_response("current-tool"),
    )
    .await;
    let before = delayed_completion_snapshot(&manager, "replacement-parent")
        .await
        .unwrap();
    record_delayed_completion(
        &manager,
        method,
        &original,
        &delayed_completion_response("stale-tool"),
    )
    .await;
    let after_response = delayed_completion_snapshot(&manager, "replacement-parent").await;
    finish_delayed_completion_request(&manager, &original).await;
    let after_cleanup = delayed_completion_snapshot(&manager, "replacement-parent").await;
    finish_delayed_completion_request(&manager, &replacement).await;
    manager.close_all("test_shutdown").await.unwrap();
    (before, after_response, after_cleanup)
}

#[tokio::test]
async fn delayed_aliased_completion_preserves_reassigned_owner() {
    let mut observations = Vec::new();
    for method in ["immediate", "borrowed"] {
        observations.push((
            method,
            observe_delayed_alias_completion(method, false).await,
        ));
    }
    for (method, (before, after_response, after_cleanup)) in observations {
        assert_eq!(
            before.tool_hints,
            vec![(Some("aliased-worker".into()), Some("current-tool".into()))]
        );
        assert_eq!(before.active_gateway_calls, 1);
        assert_eq!(
            after_response,
            Some(before.clone()),
            "{method}: alias reassignment redirected response"
        );
        assert_eq!(
            after_cleanup,
            Some(before),
            "{method}: alias reassignment redirected cleanup"
        );
    }
}

#[tokio::test]
async fn delayed_completion_cannot_follow_a_recreated_parent_alias() {
    let mut observations = Vec::new();
    for method in ["immediate", "borrowed"] {
        observations.push((method, observe_delayed_alias_completion(method, true).await));
    }
    for (method, (before, after_response, after_cleanup)) in observations {
        assert_eq!(
            before.tool_hints,
            vec![(Some("original-parent".into()), Some("current-tool".into()))]
        );
        assert_eq!(before.active_gateway_calls, 1);
        assert_eq!(
            after_response,
            Some(before.clone()),
            "{method}: recreated parent alias redirected response"
        );
        assert_eq!(
            after_cleanup,
            Some(before),
            "{method}: recreated parent alias redirected cleanup"
        );
    }
}

#[tokio::test]
async fn immediate_gateway_response_bookkeeping_defers_without_partial_updates_when_busy() {
    let manager = SessionManager::new(session_test_config());
    let prep = manager
        .prepare_gateway_call(&HeaderMap::new(), llm_start())
        .await
        .unwrap();
    let id = prep.session_id.as_str();
    let response = json!({"output": [{
        "type": "function_call", "call_id": "contended-tool", "name": "Bash",
        "arguments": "{\"command\":\"cargo test\"}"
    }]});
    {
        let _alignment = manager.alignment.lock().await;
        assert!(!manager.try_record_gateway_response_hints(&prep.context, &response, &mut None));
    }
    {
        let _gates = manager.session_gates.lock().await;
        assert!(!manager.try_record_gateway_response_hints(&prep.context, &response, &mut None));
    }
    {
        let sessions = manager.inner.lock().await;
        assert!(!manager.try_record_gateway_response_hints(&prep.context, &response, &mut None));
        assert!(sessions[id].root_turn.model_output().is_none());
        assert!(sessions[id].correlation.pending_tool_hints.is_empty());
    }
    let gate = session_gate(&manager.session_gates, id).await;
    let held = gate.lock().await;
    assert!(!manager.try_record_gateway_response_hints(&prep.context, &response, &mut None));
    let pending =
        manager.record_gateway_response_hints(&prep.context, Cow::Borrowed(&response), None);
    tokio::pin!(pending);
    assert!(futures_util::poll!(pending.as_mut()).is_pending());
    {
        let sessions = manager.inner.lock().await;
        assert!(sessions[id].root_turn.model_output().is_none());
        assert!(sessions[id].correlation.pending_tool_hints.is_empty());
    }
    drop(held);
    pending.await;
    {
        let sessions = manager.inner.lock().await;
        assert_eq!(sessions[id].root_turn.model_output(), Some(&response));
        assert_eq!(sessions[id].correlation.pending_tool_hints.len(), 1);
        assert_eq!(
            sessions[id].correlation.pending_tool_hints[0]
                .hint
                .tool_call_id
                .as_deref(),
            Some("contended-tool")
        );
    }
    manager
        .finish_gateway_call(&prep.context, prep.session_finish)
        .await;
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn turn_output_uses_last_root_owned_llm_response() {
    let subscriber_name = "cli-turn-output-root-llm-test";
    let _ = deregister_subscriber(subscriber_name);
    let captured_output = Arc::new(StdMutex::new(None::<Value>));
    let captured = captured_output.clone();
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            if event.scope_category() == Some(ScopeCategory::End)
                && event.name() == "claude-code-turn"
                && event
                    .metadata()
                    .and_then(|metadata| metadata.get("session_id"))
                    .and_then(Value::as_str)
                    == Some("turn-output")
            {
                *captured.lock().unwrap() = event.output().cloned();
            }
        }),
    )
    .unwrap();

    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event("turn-output", "SessionStart")),
                NormalizedEvent::PromptSubmitted(SessionEvent {
                    session_id: "turn-output".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "UserPromptSubmit".into(),
                    payload: json!({ "prompt": "summarize" }),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "turn-output".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let worker_llm = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("turn-output".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();
    manager
        .end_llm(
            worker_llm,
            json!({ "output_text": "worker answer" }),
            json!({}),
        )
        .await
        .unwrap();
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::SubagentEnded(SubagentEvent {
                session_id: "turn-output".into(),
                agent_kind: AgentKind::ClaudeCode,
                event_name: "SubagentStop".into(),
                subagent_id: "worker".into(),
                payload: json!({ "done": true }),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();

    let final_response = json!({ "output_text": "final answer" });
    let root_llm = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("turn-output".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();
    manager
        .end_llm(root_llm, final_response.clone(), json!({}))
        .await
        .unwrap();
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentEnded(session_event(
                "turn-output",
                "SessionEnd",
            ))],
        )
        .await
        .unwrap();

    flush_subscribers().unwrap();
    assert_eq!(*captured_output.lock().unwrap(), Some(final_response));
    deregister_subscriber(subscriber_name).unwrap();
}

#[tokio::test]
async fn codex_root_turn_completion_does_not_reuse_previous_output() {
    let session_id = "codex-root-turn-completion";
    let captured_events = Arc::new(StdMutex::new(Vec::<Event>::new()));
    let captured = Arc::clone(&captured_events);
    register_filtered_session_subscriber(
        session_id,
        tracked_sessions(&[session_id]),
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    );
    let manager = SessionManager::new(session_test_config());
    let headers = HeaderMap::new();
    start_codex_prompt_turn(&manager, &headers, session_id).await;
    let first_response = json!({ "output_text": "first turn answer" });
    let completed_call = manager
        .start_llm(
            &headers,
            llm_start_with_responses_task(session_id, "Inspect the repository."),
        )
        .await
        .unwrap();
    manager
        .end_llm(completed_call, first_response.clone(), json!({}))
        .await
        .unwrap();
    stop_codex_turn(&manager, &headers, session_id).await;
    apply_codex_payload(
        &manager,
        &headers,
        json!({
            "session_id": session_id,
            "hook_event_name": "UserPromptSubmit",
            "prompt": "Finish without a model call."
        }),
    )
    .await;
    stop_codex_turn(&manager, &headers, session_id).await;
    manager.close_all("test_shutdown").await.unwrap();
    flush_subscribers().unwrap();
    deregister_subscriber(session_id).unwrap();

    let events = captured_events.lock().unwrap();
    let turn_events = events
        .iter()
        .filter(|event| event.name() == "codex-turn")
        .collect::<Vec<_>>();
    assert_eq!(turn_events.len(), 4);
    for pair in turn_events.as_chunks::<2>().0 {
        assert_eq!(pair[0].scope_category(), Some(ScopeCategory::Start));
        assert_eq!(pair[1].scope_category(), Some(ScopeCategory::End));
        assert_eq!(pair[0].uuid(), pair[1].uuid());
    }
    assert_ne!(turn_events[0].uuid(), turn_events[2].uuid());
    assert_eq!(turn_events[1].output(), Some(&first_response));
    assert_eq!(
        turn_events[3].output(),
        Some(&json!({
            "session_id": session_id,
            "hook_event_name": "Stop",
            "response": "Done."
        }))
    );
}

#[tokio::test]
async fn codex_root_turn_interruption_closes_once_and_accepts_recovery() {
    let session_id = "codex-root-turn-interruption";
    let captured_events = Arc::new(StdMutex::new(Vec::<Event>::new()));
    let captured = Arc::clone(&captured_events);
    register_filtered_session_subscriber(
        session_id,
        tracked_sessions(&[session_id]),
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    );
    let manager = SessionManager::new(session_test_config());
    let headers = HeaderMap::new();
    start_codex_prompt_turn(&manager, &headers, session_id).await;
    let completed_call = manager
        .start_llm(
            &headers,
            llm_start_with_responses_task(session_id, "Inspect the repository."),
        )
        .await
        .unwrap();
    manager
        .end_llm(
            completed_call,
            json!({ "output_text": "earlier successful answer" }),
            json!({}),
        )
        .await
        .unwrap();
    let interrupted_call = manager
        .start_llm(
            &headers,
            llm_start_with_responses_task(session_id, "Continue inspecting."),
        )
        .await
        .unwrap();
    for _ in 0..2 {
        apply_codex_payload(
            &manager,
            &headers,
            json!({ "session_id": session_id, "hook_event_name": "Interrupt" }),
        )
        .await;
    }
    apply_codex_payload(
        &manager,
        &headers,
        json!({
            "session_id": session_id,
            "hook_event_name": "UserPromptSubmit",
            "prompt": "Recover with a new answer."
        }),
    )
    .await;
    let recovery_response = json!({ "output_text": "recovery answer" });
    let recovery_call = manager
        .start_llm(
            &headers,
            llm_start_with_responses_task(session_id, "Recover with a new answer."),
        )
        .await
        .unwrap();
    manager
        .end_llm(recovery_call, recovery_response.clone(), json!({}))
        .await
        .unwrap();
    stop_codex_turn(&manager, &headers, session_id).await;
    assert!(!manager.inner.lock().await[session_id].root_turn.is_open());
    manager.close_all("test_shutdown").await.unwrap();
    flush_subscribers().unwrap();
    deregister_subscriber(session_id).unwrap();

    let events = captured_events.lock().unwrap();
    let turn_events = events
        .iter()
        .filter(|event| event.name() == "codex-turn")
        .collect::<Vec<_>>();
    assert_eq!(turn_events.len(), 4);
    for pair in turn_events.as_chunks::<2>().0 {
        assert_eq!(pair[0].scope_category(), Some(ScopeCategory::Start));
        assert_eq!(pair[1].scope_category(), Some(ScopeCategory::End));
        assert_eq!(pair[0].uuid(), pair[1].uuid());
    }
    assert_ne!(turn_events[0].uuid(), turn_events[2].uuid());
    let interrupted_turn = turn_events[1];
    assert_eq!(
        interrupted_turn.output(),
        Some(&json!({
            "session_id": session_id,
            "hook_event_name": "Interrupt",
            "status": "error"
        }))
    );
    assert_eq!(
        interrupted_turn.metadata().unwrap()["otel.status_code"],
        "ERROR"
    );
    assert_eq!(
        interrupted_turn.metadata().unwrap()["error.type"],
        "interrupted"
    );
    assert_eq!(turn_events[3].output(), Some(&recovery_response));
    let interrupted_call_events = events
        .iter()
        .filter(|event| event.uuid() == interrupted_call.handle.uuid)
        .collect::<Vec<_>>();
    assert_eq!(interrupted_call_events.len(), 2);
    for event in &interrupted_call_events {
        assert_eq!(event.parent_uuid(), Some(interrupted_turn.uuid()));
    }
    assert_eq!(
        interrupted_call_events[0].scope_category(),
        Some(ScopeCategory::Start)
    );
    assert_eq!(
        interrupted_call_events[1].scope_category(),
        Some(ScopeCategory::End)
    );
    let call_end_position = events
        .iter()
        .position(|event| {
            event.uuid() == interrupted_call.handle.uuid
                && event.scope_category() == Some(ScopeCategory::End)
        })
        .unwrap();
    let turn_end_position = events
        .iter()
        .position(|event| {
            event.uuid() == interrupted_turn.uuid()
                && event.scope_category() == Some(ScopeCategory::End)
        })
        .unwrap();
    assert!(call_end_position < turn_end_position);
}

#[tokio::test]
async fn claude_turn_close_reason_survives_recorded_model_output() {
    let subscriber_name = "claude-turn-close-reason";
    let session_id = "claude-close-reason";
    let headers = HeaderMap::new();
    for reason in [
        "superseded_by_next_turn",
        "idle_timeout",
        "closed_by_agent_end",
        "gateway_shutdown",
        "closed_by_turn_end",
    ] {
        for record_response in [true, false] {
            let temp = tempfile::tempdir().unwrap();
            let exporter = make_atof_test_exporter(temp.path(), "turn.jsonl");
            register_filtered_session_subscriber(
                subscriber_name,
                tracked_sessions(&[session_id]),
                exporter.subscriber(),
            );
            let _cleanup = SessionSubscriberCleanup(subscriber_name);
            let manager = SessionManager::new(session_test_config());
            manager
                .apply_events(
                    &headers,
                    vec![
                        NormalizedEvent::AgentStarted(session_event(session_id, "SessionStart")),
                        NormalizedEvent::PromptSubmitted(session_event(
                            session_id,
                            "UserPromptSubmit",
                        )),
                    ],
                )
                .await
                .unwrap();
            let response = json!({
                "id": "msg-close-reason", "type": "message", "role": "assistant",
                "model": "claude-test", "content": [{"type": "text", "text": "partial answer"}],
                "stop_reason": "end_turn", "usage": {"input_tokens": 2, "output_tokens": 1}
            });
            if record_response {
                let prep = manager
                    .prepare_gateway_call(
                        &headers,
                        llm_start_with_content(
                            session_id,
                            "anthropic.messages",
                            "claude-test",
                            json!({
                                "model": "claude-test", "max_tokens": 16,
                                "messages": [{"role": "user", "content": "keep working"}]
                            }),
                        ),
                    )
                    .await
                    .unwrap();
                assert!(prep.record_task_response);
                let context = prep.context.clone();
                execute_prepared_llm(&manager, prep, response.clone()).await;
                manager
                    .record_gateway_response_hints(&context, Cow::Borrowed(&response), None)
                    .await;
            }
            let hook = match reason {
                "superseded_by_next_turn" => Some(NormalizedEvent::PromptSubmitted(session_event(
                    session_id,
                    "UserPromptSubmit",
                ))),
                "closed_by_agent_end" => Some(NormalizedEvent::AgentEnded(session_event(
                    session_id,
                    "SessionEnd",
                ))),
                "closed_by_turn_end" => Some(NormalizedEvent::TurnEnded(session_event(
                    session_id, "Stop",
                ))),
                "idle_timeout" => {
                    assert_eq!(
                        manager
                            .close_idle_sessions_at(
                                Instant::now() + AGENT_IDLE_TIMEOUT + Duration::from_secs(1),
                                AGENT_IDLE_TIMEOUT,
                                reason,
                            )
                            .await
                            .unwrap(),
                        1
                    );
                    None
                }
                "gateway_shutdown" => {
                    manager.close_all(reason).await.unwrap();
                    None
                }
                _ => unreachable!(),
            };
            if let Some(hook) = hook {
                manager.apply_events(&headers, vec![hook]).await.unwrap();
            }
            manager.close_all("test_cleanup").await.unwrap();
            exporter.force_flush().unwrap();
            let events = read_atof_events(exporter.path().unwrap());
            let end = events
                .iter()
                .find(|event| {
                    event["name"] == "claude-code-turn" && event["scope_category"] == "end"
                })
                .expect("the first turn must be exported");
            let expected_output = if record_response {
                response
            } else if reason == "closed_by_turn_end" {
                json!({"event": "Stop"})
            } else {
                json!({"status": reason})
            };
            assert_eq!(end["data"], expected_output);
            assert_eq!(end["metadata"]["session_id"], session_id);
            assert_eq!(end["metadata"]["turn_prompt_observed"], true);
            if reason == "closed_by_turn_end" {
                assert!(end["metadata"].get("turn_close_reason").is_none());
            } else {
                assert_eq!(
                    end["metadata"]["turn_close_reason"], reason,
                    "close reason must survive: {reason}, record_response={record_response}"
                );
            }
        }
    }
}

#[tokio::test]
async fn turn_end_metadata_comes_only_from_the_real_turn_boundary() {
    let subscriber_name = "cli-turn-boundary-metadata-test";
    let _ = deregister_subscriber(subscriber_name);
    let captured = Arc::new(StdMutex::new(HashMap::<String, (Value, Value)>::new()));
    let events = captured.clone();
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            if event.scope_category() != Some(ScopeCategory::End) || event.name() != "codex-turn" {
                return;
            }
            let Some(session_id) = event
                .metadata()
                .and_then(|metadata| metadata.get("session_id"))
                .and_then(Value::as_str)
            else {
                return;
            };
            events.lock().unwrap().insert(
                session_id.to_string(),
                (
                    event.output().cloned().unwrap_or(Value::Null),
                    event.metadata().cloned().unwrap_or(Value::Null),
                ),
            );
        }),
    )
    .unwrap();

    let manager = SessionManager::new(session_test_config());
    for session_id in [
        "explicit-turn-end",
        "fallback-turn-end",
        "shutdown-turn-end",
    ] {
        manager
            .apply_events(
                &HeaderMap::new(),
                vec![
                    NormalizedEvent::AgentStarted(codex_session_event(
                        session_id,
                        "SessionStart",
                        json!({ "session_id": session_id }),
                    )),
                    NormalizedEvent::PromptSubmitted(codex_session_event(
                        session_id,
                        "UserPromptSubmit",
                        json!({ "session_id": session_id }),
                    )),
                ],
            )
            .await
            .unwrap();
    }
    let llm = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("explicit-turn-end".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();
    manager
        .end_llm(llm, json!({ "message": "pong" }), json!({}))
        .await
        .unwrap();
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::TurnEnded(codex_session_event(
                "explicit-turn-end",
                "Stop",
                json!({
                    "session_id": "explicit-turn-end",
                    "hook_event_name": "Stop",
                    "boundary_processed": true
                }),
            ))],
        )
        .await
        .unwrap();
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentEnded(codex_session_event(
                "fallback-turn-end",
                "SessionEnd",
                json!({
                    "session_id": "fallback-turn-end",
                    "boundary_processed": "must-not-leak"
                }),
            ))],
        )
        .await
        .unwrap();
    manager.close_all("gateway_shutdown").await.unwrap();

    flush_subscribers().unwrap();
    let captured = captured.lock().unwrap();
    let (output, metadata) = captured.get("explicit-turn-end").unwrap();
    assert_eq!(output, &json!({ "message": "pong" }));
    assert_eq!(metadata["hook_event_name"], "Stop");
    assert_eq!(metadata["boundary_processed"], true);
    let (_, fallback_metadata) = captured.get("fallback-turn-end").unwrap();
    assert!(fallback_metadata.get("boundary_processed").is_none());
    let (shutdown_output, shutdown_metadata) = captured.get("shutdown-turn-end").unwrap();
    assert_eq!(shutdown_output["status"], "gateway_shutdown");
    assert!(shutdown_metadata.get("boundary_processed").is_none());
    drop(captured);
    deregister_subscriber(subscriber_name).unwrap();
}

#[tokio::test]
async fn terminal_subscriber_wait_releases_session_manager_locks() {
    let subscriber_name = "cli-terminal-delivery-lock-release-test";
    let _ = deregister_subscriber(subscriber_name);
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let started_tx = Arc::new(StdMutex::new(Some(started_tx)));
    let (release_tx, release_rx) = std::sync::mpsc::channel();
    let release_rx = Arc::new(StdMutex::new(release_rx));
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            if event.scope_category() == Some(ScopeCategory::End)
                && event.name() == "codex-turn"
                && event
                    .metadata()
                    .and_then(|metadata| metadata.get("session_id"))
                    .and_then(Value::as_str)
                    == Some("blocked-terminal-session")
            {
                if let Some(started) = started_tx.lock().unwrap().take() {
                    let _ = started.send(());
                }
                let _ = release_rx.lock().unwrap().recv();
            }
        }),
    )
    .unwrap();

    let manager = SessionManager::new(session_test_config());
    for session_id in ["blocked-terminal-session", "parallel-session"] {
        manager
            .apply_events(
                &HeaderMap::new(),
                vec![
                    NormalizedEvent::AgentStarted(codex_session_event(
                        session_id,
                        "SessionStart",
                        json!({ "session_id": session_id }),
                    )),
                    NormalizedEvent::PromptSubmitted(codex_session_event(
                        session_id,
                        "UserPromptSubmit",
                        json!({ "session_id": session_id }),
                    )),
                ],
            )
            .await
            .unwrap();
    }
    flush_subscribers().unwrap();

    let terminal_manager = manager.clone();
    let terminal = tokio::spawn(async move {
        terminal_manager
            .apply_events(
                &HeaderMap::new(),
                vec![NormalizedEvent::TurnEnded(codex_session_event(
                    "blocked-terminal-session",
                    "Stop",
                    json!({ "session_id": "blocked-terminal-session" }),
                ))],
            )
            .await
    });
    tokio::time::timeout(std::time::Duration::from_secs(1), started_rx)
        .await
        .expect("terminal subscriber should start")
        .unwrap();

    let parallel_result = tokio::time::timeout(
        std::time::Duration::from_millis(250),
        manager.apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::Notification(codex_session_event(
                "parallel-session",
                "notification",
                json!({ "session_id": "parallel-session" }),
            ))],
        ),
    )
    .await;
    release_tx.send(()).unwrap();
    terminal.await.unwrap().unwrap();
    flush_subscribers().unwrap();
    deregister_subscriber(subscriber_name).unwrap();

    parallel_result
        .expect("another session must remain writable while terminal subscribers are active")
        .unwrap();
}

#[tokio::test]
async fn agent_end_waits_for_turn_local_subscriber_after_agent_delivery() {
    use nemo_relay_runtime::api::runtime::with_scope_stack;
    use nemo_relay_runtime::api::subscriber::scope_register_subscriber;
    use std::time::Duration;

    const SESSION: &str = "multi-scope-terminal-receipts";
    const GLOBAL: &str = "multi-scope-terminal-receipts-global";
    let manager = SessionManager::new(session_test_config());
    let event = |name| SessionEvent {
        agent_kind: AgentKind::Pi,
        ..session_event(SESSION, name)
    };
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(event("SessionStart")),
                NormalizedEvent::TurnStarted(event("turn_start")),
            ],
        )
        .await
        .unwrap();

    let (stack, turn, agent) = {
        let sessions = manager.inner.lock().await;
        let session = &sessions[SESSION];
        (
            session.scope_stack.clone(),
            session.root_turn.handle().unwrap().uuid,
            session.agent_scope.as_ref().unwrap().uuid,
        )
    };
    let (turn_started, turn_seen) = tokio::sync::oneshot::channel();
    let turn_started = StdMutex::new(Some(turn_started));
    let (release, released) = std::sync::mpsc::channel::<()>();
    let released = StdMutex::new(released);
    with_scope_stack(stack, || {
        scope_register_subscriber(
            &turn,
            "blocked-turn",
            Arc::new(move |event| {
                if event.uuid() == turn && event.scope_category() == Some(ScopeCategory::End) {
                    if let Some(done) = turn_started.lock().unwrap().take() {
                        let _ = done.send(());
                    }
                    let _ = released
                        .lock()
                        .unwrap()
                        .recv_timeout(Duration::from_secs(5));
                }
            }),
        )
    })
    .unwrap();

    let (agent_delivered, agent_seen) = tokio::sync::oneshot::channel();
    let agent_delivered = StdMutex::new(Some(agent_delivered));
    let _cleanup = SessionSubscriberCleanup(GLOBAL);
    register_subscriber(
        GLOBAL,
        Arc::new(move |event| {
            if event.uuid() == agent
                && event.scope_category() == Some(ScopeCategory::End)
                && let Some(done) = agent_delivered.lock().unwrap().take()
            {
                let _ = done.send(());
            }
        }),
    )
    .unwrap();

    let mut terminal = tokio::spawn(async move {
        manager
            .apply_events(
                &HeaderMap::new(),
                vec![NormalizedEvent::AgentEnded(event("SessionEnd"))],
            )
            .await
    });
    tokio::time::timeout(Duration::from_secs(2), turn_seen)
        .await
        .unwrap()
        .unwrap();
    tokio::time::timeout(Duration::from_secs(2), agent_seen)
        .await
        .unwrap()
        .unwrap();
    assert!(
        tokio::time::timeout(Duration::from_millis(50), &mut terminal)
            .await
            .is_err()
    );
    release.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(2), terminal)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn stop_waits_for_a_mark_from_synthetic_tool_end() {
    use nemo_relay_runtime::api::registry::{
        deregister_tool_sanitize_response_guardrail, register_tool_sanitize_response_guardrail,
    };
    use nemo_relay_runtime::api::runtime::{create_scope_stack, with_scope_stack};
    use nemo_relay_runtime::api::scope::{EmitMarkEventParams, event};
    use nemo_relay_runtime::api::subscriber::scope_register_subscriber;
    use std::time::Duration;

    const SESSION: &str = "synthetic-tool-end-receipt";
    const MARK: &str = "synthetic-tool-end-mark";
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    // The tool end has no subscriber. Only the mark's separate stack has one.
    let stack = create_scope_stack();
    let root = stack.read().unwrap().root_uuid();
    let (mark_seen_tx, mark_seen_rx) = tokio::sync::oneshot::channel();
    let mark_seen_tx = StdMutex::new(Some(mark_seen_tx));
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let release_rx = StdMutex::new(release_rx);
    with_scope_stack(stack.clone(), || {
        scope_register_subscriber(
            &root,
            SESSION,
            Arc::new(move |event| {
                if event.name() == MARK
                    && let Some(done) = mark_seen_tx.lock().unwrap().take()
                {
                    let _ = done.send(());
                    let _ = release_rx
                        .lock()
                        .unwrap()
                        .recv_timeout(Duration::from_secs(5));
                }
            }),
        )
    })
    .unwrap();
    register_tool_sanitize_response_guardrail(
        SESSION,
        1,
        Arc::new(move |name, result| {
            let stack = stack.clone();
            Box::pin(async move {
                if name == SESSION {
                    with_scope_stack(stack, || {
                        event(EmitMarkEventParams::builder().name(MARK).build())
                    })?;
                }
                Ok(result)
            })
        }),
    )
    .unwrap();

    let manager = SessionManager::new(session_test_config());
    let hook = |name| codex_session_event(SESSION, name, json!({"session_id": SESSION}));
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(hook("SessionStart")),
                NormalizedEvent::PromptSubmitted(hook("UserPromptSubmit")),
                NormalizedEvent::ToolStarted(ToolEvent {
                    tool_name: SESSION.into(),
                    event_name: "PreToolUse".into(),
                    ..orphan_tool(SESSION, "call-1")
                }),
            ],
        )
        .await
        .unwrap();

    let mut stop = tokio::spawn(async move {
        manager
            .apply_events(
                &HeaderMap::new(),
                vec![NormalizedEvent::TurnEnded(hook("Stop"))],
            )
            .await
    });
    tokio::time::timeout(Duration::from_secs(2), mark_seen_rx)
        .await
        .unwrap()
        .unwrap();
    let early = tokio::time::timeout(Duration::from_millis(50), &mut stop).await;
    release_tx.send(()).unwrap();
    deregister_tool_sanitize_response_guardrail(SESSION).unwrap();
    assert!(
        early.is_err(),
        "Stop must wait for the sanitizer's mark delivery"
    );
    tokio::time::timeout(Duration::from_secs(2), stop)
        .await
        .unwrap()
        .unwrap()
        .unwrap();
}

#[tokio::test]
async fn slow_tool_guardrail_does_not_block_another_session() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    const GUARDRAIL: &str = "cli-session-isolation-slow-tool";
    const TOOL: &str = "session-isolation-slow-tool";
    let _ = deregister_tool_conditional_execution_guardrail(GUARDRAIL);
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let started_tx = Arc::new(StdMutex::new(Some(started_tx)));
    let (release_tx, release_rx) = tokio::sync::oneshot::channel();
    let release_rx = Arc::new(StdMutex::new(Some(release_rx)));
    register_tool_conditional_execution_guardrail(
        GUARDRAIL,
        1,
        Arc::new(move |name, _| {
            let started_tx = Arc::clone(&started_tx);
            let release_rx = Arc::clone(&release_rx);
            let blocks = name == TOOL;
            Box::pin(async move {
                if blocks {
                    if let Some(started) = started_tx.lock().unwrap().take() {
                        let _ = started.send(());
                    }
                    let release = { release_rx.lock().unwrap().take() };
                    if let Some(release) = release {
                        let _ = release.await;
                    }
                }
                Ok(None)
            })
        }),
    )
    .unwrap();

    let manager = SessionManager::new(session_test_config());
    let blocked_manager = manager.clone();
    let blocked = tokio::spawn(async move {
        blocked_manager
            .apply_events(
                &HeaderMap::new(),
                vec![NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: "blocked-tool-session".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "PreToolUse".into(),
                    tool_call_id: "blocked-tool".into(),
                    tool_name: TOOL.into(),
                    subagent_id: None,
                    arguments: json!({}),
                    result: Value::Null,
                    status: None,
                    payload: json!({}),
                    metadata: json!({}),
                })],
            )
            .await
    });
    tokio::time::timeout(Duration::from_secs(1), started_rx)
        .await
        .expect("slow guardrail should start")
        .unwrap();

    let parallel = tokio::time::timeout(
        Duration::from_secs(5),
        manager.apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::Notification(codex_session_event(
                "parallel-tool-session",
                "notification",
                json!({ "session_id": "parallel-tool-session" }),
            ))],
        ),
    )
    .await;

    release_tx.send(()).unwrap();
    blocked.await.unwrap().unwrap();
    deregister_tool_conditional_execution_guardrail(GUARDRAIL).unwrap();
    parallel
        .expect("another session must progress while a tool guardrail is waiting")
        .unwrap();
}

#[tokio::test]
async fn failed_guardrail_batch_keeps_its_partial_session_owner() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    const GUARDRAIL: &str = "cli-session-reservation-release";
    const TOOL: &str = "session-reservation-release";
    let _ = deregister_tool_conditional_execution_guardrail(GUARDRAIL);
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let started_tx = Arc::new(StdMutex::new(Some(started_tx)));
    let (release_tx, release_rx) = tokio::sync::oneshot::channel();
    let release_rx = Arc::new(StdMutex::new(Some(release_rx)));
    register_tool_conditional_execution_guardrail(
        GUARDRAIL,
        1,
        Arc::new(move |name, _| {
            let started_tx = Arc::clone(&started_tx);
            let release_rx = Arc::clone(&release_rx);
            Box::pin(async move {
                if name == TOOL {
                    if let Some(started) = started_tx.lock().unwrap().take() {
                        let _ = started.send(());
                    }
                    let release = { release_rx.lock().unwrap().take() };
                    if let Some(release) = release {
                        let _ = release.await;
                    }
                    return Err(FlowError::Internal("expected reservation failure".into()));
                }
                Ok(None)
            })
        }),
    )
    .unwrap();

    let manager = SessionManager::new(session_test_config());
    let event = || {
        NormalizedEvent::ToolStarted(ToolEvent {
            session_id: "reserved-session".into(),
            agent_kind: AgentKind::Codex,
            event_name: "PreToolUse".into(),
            tool_call_id: "reserved-tool".into(),
            tool_name: TOOL.into(),
            subagent_id: None,
            arguments: json!({}),
            result: Value::Null,
            status: None,
            payload: json!({}),
            metadata: json!({}),
        })
    };
    let pending_manager = manager.clone();
    let pending = tokio::spawn(async move {
        pending_manager
            .apply_authenticated_events(&HeaderMap::new(), vec![event()], "client-a")
            .await
    });
    tokio::time::timeout(Duration::from_secs(1), started_rx)
        .await
        .expect("guardrail should start")
        .unwrap();

    let competing = manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(session_event(
                "reserved-session",
                "SessionStart",
            ))],
            "client-b",
        )
        .await
        .unwrap_err();
    assert!(matches!(competing, CliError::Unauthorized(_)));

    release_tx.send(()).unwrap();
    assert!(pending.await.unwrap().is_err());
    assert_eq!(
        manager
            .authenticated_owners
            .lock()
            .await
            .get("reserved-session")
            .map(String::as_str),
        Some("client-a")
    );
    deregister_tool_conditional_execution_guardrail(GUARDRAIL).unwrap();
}

#[tokio::test]
async fn partially_applied_authenticated_batch_keeps_its_owner() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    const GUARDRAIL: &str = "cli-session-partial-batch-owner";
    const TOOL: &str = "session-partial-batch-owner";
    let _ = deregister_tool_conditional_execution_guardrail(GUARDRAIL);
    register_tool_conditional_execution_guardrail(
        GUARDRAIL,
        1,
        Arc::new(|name, _| {
            Box::pin(async move {
                (name == TOOL)
                    .then(|| FlowError::Internal("expected partial batch failure".into()))
                    .map_or(Ok(None), Err)
            })
        }),
    )
    .unwrap();

    let manager = SessionManager::new(session_test_config());
    let result = manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event(
                    "partially-applied-session",
                    "SessionStart",
                )),
                NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: "partially-applied-session".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "PreToolUse".into(),
                    tool_call_id: "partially-applied-tool".into(),
                    tool_name: TOOL.into(),
                    subagent_id: None,
                    arguments: json!({}),
                    result: Value::Null,
                    status: None,
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
            "client-a",
        )
        .await;
    assert!(result.is_err());
    assert_eq!(
        manager
            .authenticated_owners
            .lock()
            .await
            .get("partially-applied-session")
            .map(String::as_str),
        Some("client-a")
    );
    deregister_tool_conditional_execution_guardrail(GUARDRAIL).unwrap();
}

#[tokio::test]
async fn partially_failed_authenticated_batch_releases_closed_owner() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    const GUARDRAIL: &str = "cli-session-partial-batch-closed-owner";
    const TOOL: &str = "session-partial-batch-closed-owner";
    let _ = deregister_tool_conditional_execution_guardrail(GUARDRAIL);
    register_tool_conditional_execution_guardrail(
        GUARDRAIL,
        1,
        Arc::new(|name, _| {
            Box::pin(async move {
                (name == TOOL)
                    .then(|| FlowError::Internal("expected partial batch failure".into()))
                    .map_or(Ok(None), Err)
            })
        }),
    )
    .unwrap();
    let _guardrail_cleanup = ToolGuardrailCleanup(GUARDRAIL);

    let manager = SessionManager::new(session_test_config());
    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(session_event(
                "closed-before-batch-failure",
                "SessionStart",
            ))],
            "client-a",
        )
        .await
        .unwrap();

    let result = manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentEnded(session_event(
                    "closed-before-batch-failure",
                    "SessionEnd",
                )),
                NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: "failing-batch-session".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "PreToolUse".into(),
                    tool_call_id: "failing-batch-tool".into(),
                    tool_name: TOOL.into(),
                    subagent_id: None,
                    arguments: json!({}),
                    result: Value::Null,
                    status: None,
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
            "client-a",
        )
        .await;
    assert!(result.is_err());

    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(session_event(
                "closed-before-batch-failure",
                "SessionStart",
            ))],
            "client-b",
        )
        .await
        .unwrap();
}

#[tokio::test]
async fn close_all_waits_for_an_in_flight_session_application() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    const GUARDRAIL: &str = "cli-session-close-all-drain";
    const TOOL: &str = "session-close-all-drain";
    let _ = deregister_tool_conditional_execution_guardrail(GUARDRAIL);
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let started_tx = Arc::new(StdMutex::new(Some(started_tx)));
    let (release_tx, release_rx) = tokio::sync::oneshot::channel();
    let release_rx = Arc::new(StdMutex::new(Some(release_rx)));
    register_tool_conditional_execution_guardrail(
        GUARDRAIL,
        1,
        Arc::new(move |name, _| {
            let started_tx = Arc::clone(&started_tx);
            let release_rx = Arc::clone(&release_rx);
            Box::pin(async move {
                if name == TOOL {
                    if let Some(started) = started_tx.lock().unwrap().take() {
                        let _ = started.send(());
                    }
                    let release = { release_rx.lock().unwrap().take() };
                    if let Some(release) = release {
                        let _ = release.await;
                    }
                }
                Ok(None)
            })
        }),
    )
    .unwrap();

    let manager = SessionManager::new(session_test_config());
    let applying_manager = manager.clone();
    let applying = tokio::spawn(async move {
        applying_manager
            .apply_events(
                &HeaderMap::new(),
                vec![NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: "close-all-session".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "PreToolUse".into(),
                    tool_call_id: "close-all-tool".into(),
                    tool_name: TOOL.into(),
                    subagent_id: None,
                    arguments: json!({}),
                    result: Value::Null,
                    status: None,
                    payload: json!({}),
                    metadata: json!({}),
                })],
            )
            .await
    });
    tokio::time::timeout(Duration::from_secs(1), started_rx)
        .await
        .expect("guardrail should start")
        .unwrap();

    let closing_manager = manager.clone();
    let mut closing = tokio::spawn(async move { closing_manager.close_all("test_shutdown").await });
    assert!(
        tokio::time::timeout(Duration::from_millis(100), &mut closing)
            .await
            .is_err(),
        "close_all must wait until the in-flight event releases its activity"
    );

    release_tx.send(()).unwrap();
    applying.await.unwrap().unwrap();
    closing.await.unwrap().unwrap();
    assert!(manager.inner.lock().await.is_empty());
    deregister_tool_conditional_execution_guardrail(GUARDRAIL).unwrap();
}

#[tokio::test]
async fn unhinted_llm_stays_on_turn_when_subagent_starts_beside_sibling() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event("new-subagent-owner", "SessionStart")),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "new-subagent-owner".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker-1".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let first = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("new-subagent-owner".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();
    manager
        .end_llm(first, json!({ "output_text": "worker-1" }), json!({}))
        .await
        .unwrap();

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::SubagentStarted(SubagentEvent {
                session_id: "new-subagent-owner".into(),
                agent_kind: AgentKind::ClaudeCode,
                event_name: "SubagentStart".into(),
                subagent_id: "worker-2".into(),
                payload: json!({}),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();

    let turn_uuid = {
        let sessions = manager.inner.lock().await;
        sessions
            .get("new-subagent-owner")
            .unwrap()
            .root_work_scope()
            .unwrap()
            .uuid
    };
    let second = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("new-subagent-owner".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();

    assert_eq!(second.handle.parent_uuid, Some(turn_uuid));
    assert_eq!(second.owner_subagent_id, None);
    assert_eq!(
        second.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
        json!("ambiguous_fallback")
    );
    manager
        .end_llm(second, json!({ "output_text": "worker-2" }), json!({}))
        .await
        .unwrap();
}

#[tokio::test]
async fn ambiguous_llm_response_discards_retained_turn_output() {
    for method in ["immediate", "deferred"] {
        let manager = SessionManager::new(session_test_config());
        let session_identifier = format!("ambiguous-output-{method}");
        manager
            .apply_events(
                &HeaderMap::new(),
                vec![NormalizedEvent::AgentStarted(session_event(
                    &session_identifier,
                    "SessionStart",
                ))],
            )
            .await
            .unwrap();
        let start = || LlmGatewayStart {
            session_id: Some(session_identifier.clone()),
            provider: "anthropic.messages".into(),
            ..llm_start()
        };
        let record = async |context: &GatewayCallContext, response: &Value| {
            if method == "immediate" {
                assert!(manager.try_record_gateway_response_hints(context, response, &mut None));
            } else {
                manager
                    .record_gateway_response_hints(context, Cow::Borrowed(response), None)
                    .await;
            }
        };
        let parent_call = manager
            .prepare_gateway_call(&HeaderMap::new(), start())
            .await
            .unwrap();
        let parent_response = json!({ "output_text": "parent answer" });
        record(&parent_call.context, &parent_response).await;
        manager
            .finish_gateway_call(&parent_call.context, parent_call.session_finish)
            .await;
        manager
            .apply_events(
                &HeaderMap::new(),
                ["worker-1", "worker-2"]
                    .map(|subagent_id| {
                        NormalizedEvent::SubagentStarted(SubagentEvent {
                            session_id: session_identifier.clone(),
                            agent_kind: AgentKind::ClaudeCode,
                            event_name: "SubagentStart".into(),
                            subagent_id: subagent_id.into(),
                            payload: json!({}),
                            metadata: json!({}),
                        })
                    })
                    .into(),
            )
            .await
            .unwrap();

        let worker_call = manager
            .prepare_gateway_call(&HeaderMap::new(), start())
            .await
            .unwrap();
        record(
            &worker_call.context,
            &json!({ "output_text": "worker answer" }),
        )
        .await;

        assert_eq!(
            worker_call.metadata["llm_correlation_status"],
            json!("ambiguous_fallback"),
            "{method}"
        );
        assert_eq!(
            manager.inner.lock().await[&session_identifier]
                .root_turn
                .model_output(),
            None,
            "{method}"
        );
        manager
            .finish_gateway_call(&worker_call.context, worker_call.session_finish)
            .await;
        manager.close_all("test_shutdown").await.unwrap();
    }
}

#[tokio::test]
async fn turn_end_output_supersedes_root_response_retained_before_ambiguous_final_call() {
    let session_identifier = "ambiguous-final-output";
    let subscriber_name = "cli-turn-output-ambiguous-final-test";
    let _ = deregister_subscriber(subscriber_name);
    let captured_output = Arc::new(StdMutex::new(None::<Value>));
    let captured = captured_output.clone();
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            if event.scope_category() == Some(ScopeCategory::End)
                && event.name() == "claude-code-turn"
                && event
                    .metadata()
                    .and_then(|metadata| metadata.get("session_id"))
                    .and_then(Value::as_str)
                    == Some(session_identifier)
            {
                *captured.lock().unwrap() = event.output().cloned();
            }
        }),
    )
    .unwrap();

    let manager = SessionManager::new(session_test_config());
    let headers = HeaderMap::new();
    let claude_event = |event_name: &str, payload: Value| SessionEvent {
        session_id: session_identifier.into(),
        agent_kind: AgentKind::ClaudeCode,
        event_name: event_name.into(),
        payload,
        metadata: json!({}),
    };
    manager
        .apply_events(
            &headers,
            vec![
                NormalizedEvent::AgentStarted(session_event(session_identifier, "SessionStart")),
                NormalizedEvent::PromptSubmitted(claude_event(
                    "UserPromptSubmit",
                    json!({ "prompt": "delegate the work" }),
                )),
            ],
        )
        .await
        .unwrap();
    let start = || LlmGatewayStart {
        session_id: Some(session_identifier.into()),
        provider: "anthropic.messages".into(),
        ..llm_start()
    };

    let intermediate_call = manager
        .prepare_gateway_call(&headers, start())
        .await
        .unwrap();
    let intermediate_response = json!({ "output_text": "intermediate answer" });
    manager
        .record_gateway_response_hints(
            &intermediate_call.context,
            Cow::Borrowed(&intermediate_response),
            None,
        )
        .await;
    manager
        .finish_gateway_call(&intermediate_call.context, intermediate_call.session_finish)
        .await;
    assert_eq!(
        manager.inner.lock().await[session_identifier]
            .root_turn
            .model_output(),
        Some(&intermediate_response)
    );

    manager
        .apply_events(
            &headers,
            ["worker-1", "worker-2"]
                .map(|subagent_id| {
                    NormalizedEvent::SubagentStarted(SubagentEvent {
                        session_id: session_identifier.into(),
                        agent_kind: AgentKind::ClaudeCode,
                        event_name: "SubagentStart".into(),
                        subagent_id: subagent_id.into(),
                        payload: json!({}),
                        metadata: json!({}),
                    })
                })
                .into(),
        )
        .await
        .unwrap();
    let final_call = manager
        .prepare_gateway_call(&headers, start())
        .await
        .unwrap();
    assert_eq!(
        final_call.metadata["llm_correlation_status"],
        json!("ambiguous_fallback")
    );
    manager
        .record_gateway_response_hints(
            &final_call.context,
            Cow::Owned(json!({ "output_text": "final answer" })),
            None,
        )
        .await;
    manager
        .finish_gateway_call(&final_call.context, final_call.session_finish)
        .await;

    let completion = json!({ "last_assistant_message": "final answer" });
    manager
        .apply_events(
            &headers,
            vec![NormalizedEvent::TurnEnded(claude_event(
                "Stop",
                completion.clone(),
            ))],
        )
        .await
        .unwrap();

    flush_subscribers().unwrap();
    assert_eq!(*captured_output.lock().unwrap(), Some(completion));
    deregister_subscriber(subscriber_name).unwrap();
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn turn_end_output_supersedes_root_response_finished_after_ambiguous_final_call() {
    let session_identifier = "ambiguous-final-late-root";
    let subscriber_name = "cli-turn-output-ambiguous-late-root-test";
    let _ = deregister_subscriber(subscriber_name);
    let captured_output = Arc::new(StdMutex::new(None::<Value>));
    let captured = captured_output.clone();
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            if event.scope_category() == Some(ScopeCategory::End)
                && event.name() == "claude-code-turn"
                && event
                    .metadata()
                    .and_then(|metadata| metadata.get("session_id"))
                    .and_then(Value::as_str)
                    == Some(session_identifier)
            {
                *captured.lock().unwrap() = event.output().cloned();
            }
        }),
    )
    .unwrap();

    let manager = SessionManager::new(session_test_config());
    let headers = HeaderMap::new();
    let claude_event = |event_name: &str, payload: Value| SessionEvent {
        session_id: session_identifier.into(),
        agent_kind: AgentKind::ClaudeCode,
        event_name: event_name.into(),
        payload,
        metadata: json!({}),
    };
    manager
        .apply_events(
            &headers,
            vec![
                NormalizedEvent::AgentStarted(session_event(session_identifier, "SessionStart")),
                NormalizedEvent::PromptSubmitted(claude_event(
                    "UserPromptSubmit",
                    json!({ "prompt": "delegate the work" }),
                )),
            ],
        )
        .await
        .unwrap();
    let start = || LlmGatewayStart {
        session_id: Some(session_identifier.into()),
        provider: "anthropic.messages".into(),
        ..llm_start()
    };

    let intermediate_call = manager
        .prepare_gateway_call(&headers, start())
        .await
        .unwrap();

    manager
        .apply_events(
            &headers,
            ["worker-1", "worker-2"]
                .map(|subagent_id| {
                    NormalizedEvent::SubagentStarted(SubagentEvent {
                        session_id: session_identifier.into(),
                        agent_kind: AgentKind::ClaudeCode,
                        event_name: "SubagentStart".into(),
                        subagent_id: subagent_id.into(),
                        payload: json!({}),
                        metadata: json!({}),
                    })
                })
                .into(),
        )
        .await
        .unwrap();
    let final_call = manager
        .prepare_gateway_call(&headers, start())
        .await
        .unwrap();
    assert_eq!(
        final_call.metadata["llm_correlation_status"],
        json!("ambiguous_fallback")
    );
    manager
        .record_gateway_response_hints(
            &final_call.context,
            Cow::Owned(json!({ "output_text": "final answer" })),
            None,
        )
        .await;
    manager
        .finish_gateway_call(&final_call.context, final_call.session_finish)
        .await;
    manager
        .record_gateway_response_hints(
            &intermediate_call.context,
            Cow::Owned(json!({ "output_text": "intermediate answer" })),
            None,
        )
        .await;
    manager
        .finish_gateway_call(&intermediate_call.context, intermediate_call.session_finish)
        .await;
    assert_eq!(
        manager.inner.lock().await[session_identifier]
            .root_turn
            .model_output(),
        None
    );

    let completion = json!({ "last_assistant_message": "final answer" });
    manager
        .apply_events(
            &headers,
            vec![NormalizedEvent::TurnEnded(claude_event(
                "Stop",
                completion.clone(),
            ))],
        )
        .await
        .unwrap();

    flush_subscribers().unwrap();
    assert_eq!(*captured_output.lock().unwrap(), Some(completion));
    deregister_subscriber(subscriber_name).unwrap();
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn ambiguous_llm_response_keeps_root_output_from_a_later_call() {
    let session_identifier = "ambiguous-earlier-call";
    let manager = SessionManager::new(session_test_config());
    let headers = HeaderMap::new();
    manager
        .apply_events(
            &headers,
            vec![
                NormalizedEvent::AgentStarted(session_event(session_identifier, "SessionStart")),
                NormalizedEvent::PromptSubmitted(SessionEvent {
                    session_id: session_identifier.into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "UserPromptSubmit".into(),
                    payload: json!({ "prompt": "delegate the work" }),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();
    let start = || LlmGatewayStart {
        session_id: Some(session_identifier.into()),
        provider: "anthropic.messages".into(),
        ..llm_start()
    };
    let intermediate_call = manager
        .prepare_gateway_call(&headers, start())
        .await
        .unwrap();
    manager
        .record_gateway_response_hints(
            &intermediate_call.context,
            Cow::Owned(json!({ "output_text": "intermediate answer" })),
            None,
        )
        .await;
    manager
        .finish_gateway_call(&intermediate_call.context, intermediate_call.session_finish)
        .await;
    manager
        .apply_events(
            &headers,
            ["worker-1", "worker-2"]
                .map(|subagent_id| {
                    NormalizedEvent::SubagentStarted(SubagentEvent {
                        session_id: session_identifier.into(),
                        agent_kind: AgentKind::ClaudeCode,
                        event_name: "SubagentStart".into(),
                        subagent_id: subagent_id.into(),
                        payload: json!({}),
                        metadata: json!({}),
                    })
                })
                .into(),
        )
        .await
        .unwrap();

    let worker_call = manager
        .prepare_gateway_call(&headers, start())
        .await
        .unwrap();
    assert_eq!(
        worker_call.metadata["llm_correlation_status"],
        json!("ambiguous_fallback")
    );
    let mut main_headers = HeaderMap::new();
    main_headers.insert(
        "x-claude-code-request-class",
        axum::http::HeaderValue::from_static("main"),
    );
    let final_call = manager
        .prepare_gateway_call(&main_headers, start())
        .await
        .unwrap();
    assert_eq!(
        final_call.metadata["llm_correlation_status"],
        json!("explicit")
    );
    let final_response = json!({ "output_text": "final answer" });
    manager
        .record_gateway_response_hints(&final_call.context, Cow::Borrowed(&final_response), None)
        .await;
    manager
        .finish_gateway_call(&final_call.context, final_call.session_finish)
        .await;
    manager
        .record_gateway_response_hints(
            &worker_call.context,
            Cow::Owned(json!({ "output_text": "worker answer" })),
            None,
        )
        .await;
    manager
        .finish_gateway_call(&worker_call.context, worker_call.session_finish)
        .await;

    assert_eq!(
        manager.inner.lock().await[session_identifier]
            .root_turn
            .model_output(),
        Some(&final_response)
    );
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn ambiguous_llm_call_in_flight_keeps_its_candidate_subagents() {
    let session_identifier = "ambiguous-in-flight";
    let manager = SessionManager::new(session_test_config());
    let headers = HeaderMap::new();
    start_codex_prompt_turn(&manager, &headers, session_identifier).await;
    manager
        .apply_events(
            &headers,
            ["worker", "sibling"]
                .map(|subagent_id| {
                    NormalizedEvent::SubagentStarted(SubagentEvent {
                        session_id: session_identifier.into(),
                        agent_kind: AgentKind::Codex,
                        event_name: "SubagentStart".into(),
                        subagent_id: subagent_id.into(),
                        payload: json!({}),
                        metadata: json!({}),
                    })
                })
                .into(),
        )
        .await
        .unwrap();
    manager
        .inner
        .lock()
        .await
        .get_mut(session_identifier)
        .unwrap()
        .correlation
        .pending_llm_hints
        .clear();
    let stale = async || {
        let mut stale = manager.inner.lock().await[session_identifier].stale_subagent_ids(
            session_now() + AGENT_IDLE_TIMEOUT + Duration::from_secs(1),
            AGENT_IDLE_TIMEOUT,
        );
        stale.sort();
        stale
    };

    let call = manager
        .prepare_gateway_call(
            &headers,
            LlmGatewayStart {
                session_id: Some(session_identifier.into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();
    manager
        .apply_events(
            &headers,
            vec![NormalizedEvent::SubagentStarted(SubagentEvent {
                session_id: session_identifier.into(),
                agent_kind: AgentKind::Codex,
                event_name: "SubagentStart".into(),
                subagent_id: "later".into(),
                payload: json!({}),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();
    let stale_in_flight = stale().await;
    manager
        .finish_gateway_call(&call.context, call.session_finish)
        .await;

    assert_eq!(
        call.metadata["llm_correlation_status"],
        json!("ambiguous_fallback")
    );
    assert_eq!(stale_in_flight, ["later"]);
    assert_eq!(stale().await, ["later", "sibling", "worker"]);
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn ambiguous_root_hints_keep_the_response_as_turn_output() {
    let session_identifier = "ambiguous-root-hints";
    let manager = SessionManager::new(session_test_config());
    let hint = |event_name: &str| {
        NormalizedEvent::LlmHint(LlmHintEvent {
            session_id: session_identifier.into(),
            agent_kind: AgentKind::ClaudeCode,
            event_name: event_name.into(),
            subagent_id: None,
            agent_id: None,
            agent_type: None,
            conversation_id: None,
            generation_id: None,
            request_id: None,
            model: Some("gpt-test".into()),
            payload: json!({}),
            metadata: json!({}),
        })
    };
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event(session_identifier, "SessionStart")),
                hint("afterAgentThought"),
                hint("afterAgentResponse"),
            ],
        )
        .await
        .unwrap();
    let call = manager
        .prepare_gateway_call(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some(session_identifier.into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();
    let response = json!({ "output_text": "root answer" });

    manager
        .record_gateway_response_hints(&call.context, Cow::Borrowed(&response), None)
        .await;

    assert_eq!(
        call.metadata["llm_correlation_status"],
        json!("ambiguous_fallback")
    );
    assert_eq!(
        manager.inner.lock().await[session_identifier]
            .root_turn
            .model_output(),
        Some(&response)
    );
    manager
        .finish_gateway_call(&call.context, call.session_finish)
        .await;
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn ambiguous_llm_response_hints_need_every_candidate_subagent() {
    for candidate_ended in [false, true] {
        let session_identifier = format!("ambiguous-hints-{candidate_ended}");
        let manager = SessionManager::new(session_test_config());
        let subagent = |event_name: &str, subagent_id: &str| SubagentEvent {
            session_id: session_identifier.clone(),
            agent_kind: AgentKind::ClaudeCode,
            event_name: event_name.into(),
            subagent_id: subagent_id.into(),
            payload: json!({}),
            metadata: json!({}),
        };
        manager
            .apply_events(
                &HeaderMap::new(),
                vec![
                    NormalizedEvent::AgentStarted(session_event(
                        &session_identifier,
                        "SessionStart",
                    )),
                    NormalizedEvent::SubagentStarted(subagent("SubagentStart", "worker-1")),
                    NormalizedEvent::SubagentStarted(subagent("SubagentStart", "worker-2")),
                ],
            )
            .await
            .unwrap();
        let call = manager
            .prepare_gateway_call(
                &HeaderMap::new(),
                LlmGatewayStart {
                    session_id: Some(session_identifier.clone()),
                    provider: "anthropic.messages".into(),
                    ..llm_start()
                },
            )
            .await
            .unwrap();
        if candidate_ended {
            manager
                .apply_events(
                    &HeaderMap::new(),
                    vec![NormalizedEvent::SubagentEnded(subagent(
                        "SubagentStop",
                        "worker-1",
                    ))],
                )
                .await
                .unwrap();
        }

        manager
            .record_gateway_response_hints(
                &call.context,
                Cow::Owned(json!({ "content": [{
                    "type": "tool_use", "id": "toolu_1", "name": "Read", "input": {}
                }]})),
                None,
            )
            .await;

        assert_eq!(
            manager.inner.lock().await[&session_identifier]
                .correlation
                .pending_tool_hints
                .len(),
            usize::from(!candidate_ended),
            "candidate_ended={candidate_ended}"
        );
        manager
            .apply_events(
                &HeaderMap::new(),
                vec![NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: session_identifier.clone(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "PreToolUse".into(),
                    tool_call_id: "toolu_1".into(),
                    tool_name: "Read".into(),
                    subagent_id: None,
                    arguments: Value::Null,
                    result: Value::Null,
                    status: None,
                    payload: json!({}),
                    metadata: json!({}),
                })],
            )
            .await
            .unwrap();
        {
            let sessions = manager.inner.lock().await;
            let session = &sessions[&session_identifier];
            let tool = &session.tools["toolu_1"];
            assert_eq!(tool.owner_subagent_id, None);
            assert_eq!(
                tool.metadata.as_ref().unwrap()["tool_correlation_status"],
                if candidate_ended {
                    "agent_fallback"
                } else {
                    "ambiguous_fallback"
                },
                "candidate_ended={candidate_ended}"
            );
            assert!(session.correlation.pending_tool_hints.is_empty());
        }
        manager
            .finish_gateway_call(&call.context, call.session_finish)
            .await;
        manager.close_all("test_shutdown").await.unwrap();
    }
}

#[tokio::test]
async fn finished_ambiguous_llm_call_refreshes_current_candidate_subagents() {
    SESSION_CLOCK_OVERRIDE
        .scope(std::cell::Cell::new(Instant::now()), async {
            let session_identifier = "ambiguous-refresh";
            let manager = SessionManager::new(session_test_config());
            let headers = HeaderMap::new();
            start_codex_prompt_turn(&manager, &headers, session_identifier).await;
            manager
                .apply_events(
                    &headers,
                    ["worker", "replaced"]
                        .map(|subagent_id| {
                            NormalizedEvent::SubagentStarted(SubagentEvent {
                                session_id: session_identifier.into(),
                                agent_kind: AgentKind::Codex,
                                event_name: "SubagentStart".into(),
                                subagent_id: subagent_id.into(),
                                payload: json!({}),
                                metadata: json!({}),
                            })
                        })
                        .into(),
                )
                .await
                .unwrap();
            manager
                .inner
                .lock()
                .await
                .get_mut(session_identifier)
                .unwrap()
                .correlation
                .pending_llm_hints
                .clear();
            let mut call = manager
                .prepare_gateway_call(
                    &headers,
                    LlmGatewayStart {
                        session_id: Some(session_identifier.into()),
                        ..llm_start()
                    },
                )
                .await
                .unwrap();
            for candidate in &mut call.context.candidate_workers {
                if candidate.identifier == "replaced" {
                    candidate.scope_identifier = uuid::Uuid::nil();
                }
            }
            SESSION_CLOCK_OVERRIDE.with(|clock| {
                clock.set(session_now() + AGENT_IDLE_TIMEOUT + Duration::from_secs(1));
            });

            manager
                .finish_gateway_call(&call.context, call.session_finish)
                .await;

            assert_eq!(
                manager.inner.lock().await[session_identifier]
                    .stale_subagent_ids(session_now(), AGENT_IDLE_TIMEOUT),
                ["replaced"]
            );
            manager.close_all("test_shutdown").await.unwrap();
        })
        .await;
}

#[tokio::test]
async fn main_request_class_keeps_the_llm_on_the_turn_while_a_subagent_runs() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event("main-class-owner", "SessionStart")),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "main-class-owner".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker-1".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();
    let anthropic_start = || LlmGatewayStart {
        session_id: Some("main-class-owner".into()),
        provider: "anthropic.messages".into(),
        ..llm_start()
    };

    let subagent_call = manager
        .prepare_gateway_call(&HeaderMap::new(), anthropic_start())
        .await
        .unwrap();
    assert_eq!(subagent_call.owner_subagent_id.as_deref(), Some("worker-1"));
    manager
        .finish_gateway_call(&subagent_call.context, subagent_call.session_finish)
        .await;
    let (worker_uuid, turn_uuid) = {
        let sessions = manager.inner.lock().await;
        let session = sessions.get("main-class-owner").unwrap();
        (
            session.subagents.get("worker-1").unwrap().scope_handle.uuid,
            session.root_work_scope().unwrap().uuid,
        )
    };

    let mut main_headers = HeaderMap::new();
    main_headers.insert(
        "x-claude-code-request-class",
        axum::http::HeaderValue::from_static("main"),
    );
    let main_call = manager
        .prepare_gateway_call(&main_headers, anthropic_start())
        .await
        .unwrap();
    assert_eq!(main_call.owner_subagent_id, None);
    assert_eq!(
        main_call.parent.as_ref().map(|parent| parent.uuid),
        Some(turn_uuid)
    );
    assert_eq!(
        main_call.metadata["llm_correlation_status"],
        json!("explicit")
    );
    assert_eq!(
        main_call.metadata["llm_correlation_source"],
        json!("claude_code_request_class")
    );
    assert_eq!(
        main_call.metadata["claude_code_request_class"],
        json!("main")
    );
    assert!(main_call.record_task_response);
    manager
        .finish_gateway_call(&main_call.context, main_call.session_finish)
        .await;

    let unlabeled_call = manager
        .prepare_gateway_call(&HeaderMap::new(), anthropic_start())
        .await
        .unwrap();
    assert_eq!(
        unlabeled_call.owner_subagent_id.as_deref(),
        Some("worker-1")
    );
    assert_eq!(
        unlabeled_call.parent.as_ref().map(|parent| parent.uuid),
        Some(worker_uuid)
    );
    assert_eq!(
        unlabeled_call.metadata["llm_correlation_status"],
        json!("active_subagent")
    );
    manager
        .finish_gateway_call(&unlabeled_call.context, unlabeled_call.session_finish)
        .await;
}

#[tokio::test]
async fn main_request_class_consumes_root_owned_hints_and_leaves_subagent_hints() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event("main-hint-owner", "SessionStart")),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "main-hint-owner".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker-1".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();
    let anthropic_start = || LlmGatewayStart {
        session_id: Some("main-hint-owner".into()),
        provider: "anthropic.messages".into(),
        ..llm_start()
    };
    let hint = |subagent_id: Option<&str>, generation_id: &str| {
        NormalizedEvent::LlmHint(LlmHintEvent {
            session_id: "main-hint-owner".into(),
            agent_kind: AgentKind::ClaudeCode,
            event_name: "PreLlmCall".into(),
            subagent_id: subagent_id.map(Into::into),
            agent_id: None,
            agent_type: None,
            conversation_id: None,
            generation_id: Some(generation_id.into()),
            request_id: None,
            model: None,
            payload: json!({}),
            metadata: json!({}),
        })
    };
    let mut main_headers = HeaderMap::new();
    main_headers.insert(
        "x-claude-code-request-class",
        axum::http::HeaderValue::from_static("main"),
    );

    let subagent_call = manager
        .prepare_gateway_call(&HeaderMap::new(), anthropic_start())
        .await
        .unwrap();
    assert_eq!(subagent_call.owner_subagent_id.as_deref(), Some("worker-1"));
    manager
        .finish_gateway_call(&subagent_call.context, subagent_call.session_finish)
        .await;

    manager
        .apply_events(&HeaderMap::new(), vec![hint(None, "gen-main")])
        .await
        .unwrap();
    let main_call = manager
        .prepare_gateway_call(&main_headers, anthropic_start())
        .await
        .unwrap();
    assert_eq!(main_call.owner_subagent_id, None);
    assert_eq!(
        main_call.metadata["llm_correlation_status"],
        json!("explicit")
    );
    assert_eq!(
        main_call.metadata["llm_correlation_generation_id"],
        json!("gen-main")
    );
    {
        let sessions = manager.inner.lock().await;
        assert!(
            sessions["main-hint-owner"]
                .correlation
                .pending_llm_hints
                .is_empty()
        );
    }
    manager
        .finish_gateway_call(&main_call.context, main_call.session_finish)
        .await;

    let unlabeled_call = manager
        .prepare_gateway_call(&HeaderMap::new(), anthropic_start())
        .await
        .unwrap();
    assert_eq!(
        unlabeled_call.owner_subagent_id.as_deref(),
        Some("worker-1")
    );
    assert_eq!(
        unlabeled_call.metadata["llm_correlation_status"],
        json!("active_subagent")
    );
    manager
        .finish_gateway_call(&unlabeled_call.context, unlabeled_call.session_finish)
        .await;

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![hint(Some("worker-1"), "gen-worker")],
        )
        .await
        .unwrap();
    let main_call = manager
        .prepare_gateway_call(&main_headers, anthropic_start())
        .await
        .unwrap();
    assert_eq!(main_call.owner_subagent_id, None);
    assert!(
        main_call
            .metadata
            .get("llm_correlation_generation_id")
            .is_none()
    );
    manager
        .finish_gateway_call(&main_call.context, main_call.session_finish)
        .await;

    let hinted_call = manager
        .prepare_gateway_call(&HeaderMap::new(), anthropic_start())
        .await
        .unwrap();
    assert_eq!(hinted_call.owner_subagent_id.as_deref(), Some("worker-1"));
    assert_eq!(
        hinted_call.metadata["llm_correlation_status"],
        json!("single_hint")
    );
    assert_eq!(
        hinted_call.metadata["llm_correlation_generation_id"],
        json!("gen-worker")
    );
    manager
        .finish_gateway_call(&hinted_call.context, hinted_call.session_finish)
        .await;
}

/// Verify transcript-derived parent identity nests a Codex child under its parent task.
#[tokio::test]
async fn codex_subagent_session_start_uses_transcript_parent_thread() {
    let manager = SessionManager::new(session_test_config());
    let temp = tempfile::tempdir().unwrap();
    let child_transcript = temp.path().join("child.jsonl");
    std::fs::write(
        &child_transcript,
        serde_json::to_string(&json!({
            "type": "session_meta",
            "payload": {
                "id": "child-thread",
                "source": {
                    "subagent": {
                        "thread_spawn": {
                            "parent_thread_id": "parent-thread",
                            "depth": 1,
                            "agent_nickname": "Hume",
                            "agent_role": "explorer"
                        }
                    }
                },
                "thread_source": "subagent",
                "agent_nickname": "Hume",
                "agent_role": "explorer"
            }
        }))
        .unwrap()
            + "\n",
    )
    .unwrap();

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(codex_session_event(
                    "parent-thread",
                    "SessionStart",
                    json!({}),
                )),
                NormalizedEvent::AgentStarted(codex_session_event(
                    "child-thread",
                    "SessionStart",
                    json!({ "transcript_path": child_transcript }),
                )),
            ],
        )
        .await
        .unwrap();

    let sessions = manager.inner.lock().await;
    assert!(sessions.get("child-thread").is_none());
    let parent = sessions.get("parent-thread").unwrap();
    assert!(parent.agent_scope.is_none());
    let task_uuid = parent.task_scope.as_ref().unwrap().uuid;
    assert_eq!(
        parent
            .subagents
            .get("child-thread")
            .unwrap()
            .scope_handle
            .parent_uuid,
        Some(task_uuid)
    );
    drop(sessions);

    let alias = alignment_alias(&manager, "child-thread").await.unwrap();
    assert_eq!(alias.parent_session_id, "parent-thread");
    assert_eq!(alias.subagent_id, "child-thread");
}

#[tokio::test]
async fn codex_subagent_agent_end_removes_alias_and_closes_scope() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(codex_session_event(
                    "parent-thread",
                    "SessionStart",
                    json!({}),
                )),
                NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: "child-thread".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "SessionStart".into(),
                    payload: json!({
                        "source": {
                            "subagent": {
                                "thread_spawn": {
                                    "parent_thread_id": "parent-thread"
                                }
                            }
                        }
                    }),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();
    assert!(has_alignment_alias(&manager, "child-thread").await);

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentEnded(SessionEvent {
                session_id: "child-thread".into(),
                agent_kind: AgentKind::Codex,
                event_name: "SessionEnd".into(),
                payload: json!({ "done": true }),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();

    assert!(!has_alignment_alias(&manager, "child-thread").await);
    let sessions = manager.inner.lock().await;
    let parent = sessions.get("parent-thread").unwrap();
    assert!(!parent.subagents.contains_key("child-thread"));
}

#[tokio::test]
async fn codex_parent_end_clears_alias_before_late_child_end() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(codex_session_event(
                    "parent-thread",
                    "SessionStart",
                    json!({}),
                )),
                NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: "child-thread".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "SessionStart".into(),
                    payload: json!({
                        "source": {
                            "subagent": {
                                "thread_spawn": {
                                    "parent_thread_id": "parent-thread"
                                }
                            }
                        }
                    }),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();
    assert!(has_alignment_alias(&manager, "child-thread").await);

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentEnded(codex_session_event(
                "parent-thread",
                "SessionEnd",
                json!({}),
            ))],
        )
        .await
        .unwrap();

    assert!(!has_alignment_alias(&manager, "child-thread").await);
    assert!(!manager.inner.lock().await.contains_key("parent-thread"));

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentEnded(SessionEvent {
                session_id: "child-thread".into(),
                agent_kind: AgentKind::Codex,
                event_name: "SessionEnd".into(),
                payload: json!({ "late": true }),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();

    assert!(!has_alignment_alias(&manager, "child-thread").await);
    assert!(!manager.inner.lock().await.contains_key("parent-thread"));
}

#[tokio::test]
async fn codex_child_session_start_waits_for_parent_session() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(SessionEvent {
                session_id: "child-thread".into(),
                agent_kind: AgentKind::Codex,
                event_name: "SessionStart".into(),
                payload: json!({
                    "source": {
                        "subagent": {
                            "thread_spawn": {
                                "parent_thread_id": "parent-thread",
                                "agent_nickname": "Late",
                                "agent_role": "worker"
                            }
                        }
                    }
                }),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();

    assert!(!manager.inner.lock().await.contains_key("child-thread"));
    assert!(has_pending_alignment(&manager, "child-thread").await);

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(codex_session_event(
                "parent-thread",
                "SessionStart",
                json!({}),
            ))],
        )
        .await
        .unwrap();

    assert!(!has_pending_alignment(&manager, "child-thread").await);
    assert!(has_alignment_alias(&manager, "child-thread").await);
    let sessions = manager.inner.lock().await;
    assert!(!sessions.contains_key("child-thread"));
    assert!(
        sessions
            .get("parent-thread")
            .unwrap()
            .subagents
            .contains_key("child-thread")
    );
}

#[tokio::test]
async fn codex_pending_child_gateway_llm_promotes_parent_subagent() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(SessionEvent {
                session_id: "child-thread".into(),
                agent_kind: AgentKind::Codex,
                event_name: "SessionStart".into(),
                payload: json!({
                    "source": {
                        "subagent": {
                            "thread_spawn": {
                                "parent_thread_id": "parent-thread"
                            }
                        }
                    }
                }),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();

    let active = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("child-thread".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();

    assert_eq!(active.session_id, "parent-thread");
    assert_eq!(active.owner_subagent_id.as_deref(), Some("child-thread"));
    assert!(!has_pending_alignment(&manager, "child-thread").await);
    assert!(has_alignment_alias(&manager, "child-thread").await);
    {
        let sessions = manager.inner.lock().await;
        assert!(!sessions.contains_key("child-thread"));
        assert!(
            sessions
                .get("parent-thread")
                .unwrap()
                .subagents
                .contains_key("child-thread")
        );
    }

    manager
        .end_llm(active, json!({ "output_text": "done" }), json!({}))
        .await
        .unwrap();
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn codex_subagent_start_does_not_reparent_active_child_session() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(codex_session_event(
                "parent-thread",
                "SessionStart",
                json!({}),
            ))],
        )
        .await
        .unwrap();

    let active_child_llm = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("child-thread".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(SessionEvent {
                session_id: "child-thread".into(),
                agent_kind: AgentKind::Codex,
                event_name: "SessionStart".into(),
                payload: json!({
                    "source": {
                        "subagent": {
                            "thread_spawn": {
                                "parent_thread_id": "parent-thread"
                            }
                        }
                    }
                }),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();

    assert!(!has_alignment_alias(&manager, "child-thread").await);
    {
        let sessions = manager.inner.lock().await;
        assert!(sessions.contains_key("child-thread"));
        assert!(
            !sessions
                .get("parent-thread")
                .unwrap()
                .subagents
                .contains_key("child-thread")
        );
    }

    manager
        .end_llm(
            active_child_llm,
            json!({ "output_text": "child" }),
            json!({}),
        )
        .await
        .unwrap();
    manager.close_all("test_shutdown").await.unwrap();
}
#[tokio::test]
async fn codex_subagent_gateway_llm_routes_to_parent_subagent() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(codex_session_event(
                    "parent-thread",
                    "SessionStart",
                    json!({}),
                )),
                NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: "child-thread".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "SessionStart".into(),
                    payload: json!({
                        "source": {
                            "subagent": {
                                "thread_spawn": {
                                    "parent_thread_id": "parent-thread",
                                    "agent_nickname": "Bohr",
                                    "agent_role": "explorer"
                                }
                            }
                        }
                    }),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let subagent_uuid = {
        let sessions = manager.inner.lock().await;
        sessions
            .get("parent-thread")
            .unwrap()
            .subagents
            .get("child-thread")
            .unwrap()
            .scope_handle
            .uuid
    };

    let active = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("child-thread".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();

    assert_eq!(active.session_id, "parent-thread");
    assert_eq!(active.owner_subagent_id.as_deref(), Some("child-thread"));
    assert_eq!(active.handle.parent_uuid, Some(subagent_uuid));
    assert_eq!(
        active.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
        json!("explicit")
    );
    assert_eq!(
        active.handle.metadata.as_ref().unwrap()["llm_correlation_subagent_id"],
        json!("child-thread")
    );
    assert_eq!(
        active.handle.metadata.as_ref().unwrap()["codex_parent_thread_id"],
        json!("parent-thread")
    );
    assert_eq!(
        active.handle.metadata.as_ref().unwrap()["codex_subagent_session_id"],
        json!("child-thread")
    );
    assert_eq!(
        active.handle.metadata.as_ref().unwrap()["agent_nickname"],
        json!("Bohr")
    );

    manager
        .end_llm(active, json!({ "output_text": "child" }), json!({}))
        .await
        .unwrap();

    let unhinted = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("parent-thread".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();

    assert_eq!(unhinted.session_id, "parent-thread");
    assert_eq!(unhinted.owner_subagent_id.as_deref(), Some("child-thread"));
    assert_eq!(unhinted.handle.parent_uuid, Some(subagent_uuid));
    assert_eq!(
        unhinted.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
        json!("active_subagent")
    );
    assert_eq!(
        unhinted.handle.metadata.as_ref().unwrap()["llm_correlation_subagent_id"],
        json!("child-thread")
    );
    assert_eq!(
        unhinted.handle.metadata.as_ref().unwrap()["codex_parent_thread_id"],
        json!("parent-thread")
    );
    assert_eq!(
        unhinted.handle.metadata.as_ref().unwrap()["codex_subagent_session_id"],
        json!("child-thread")
    );
    assert_eq!(
        unhinted.handle.metadata.as_ref().unwrap()["agent_nickname"],
        json!("Bohr")
    );

    manager
        .end_llm(unhinted, json!({ "output_text": "child-again" }), json!({}))
        .await
        .unwrap();

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: "parent-thread".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "PreToolUse".into(),
                    tool_call_id: "tool-1".into(),
                    tool_name: "exec_command".into(),
                    subagent_id: Some("child-thread".into()),
                    arguments: json!({ "cmd": "true" }),
                    result: Value::Null,
                    status: None,
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::ToolEnded(ToolEvent {
                    session_id: "parent-thread".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "PostToolUse".into(),
                    tool_call_id: "tool-1".into(),
                    tool_name: "exec_command".into(),
                    subagent_id: Some("child-thread".into()),
                    arguments: Value::Null,
                    result: json!({ "ok": true }),
                    status: Some("success".into()),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let tool_owned = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("parent-thread".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();

    assert_eq!(tool_owned.handle.parent_uuid, Some(subagent_uuid));
    assert_eq!(
        tool_owned.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
        json!("active_subagent")
    );
    assert_eq!(
        tool_owned.handle.metadata.as_ref().unwrap()["codex_parent_thread_id"],
        json!("parent-thread")
    );
    assert_eq!(
        tool_owned.handle.metadata.as_ref().unwrap()["codex_subagent_session_id"],
        json!("child-thread")
    );

    manager
        .end_llm(
            tool_owned,
            json!({ "output_text": "after-tool" }),
            json!({}),
        )
        .await
        .unwrap();

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::LlmHint(LlmHintEvent {
                session_id: "parent-thread".into(),
                agent_kind: AgentKind::Codex,
                event_name: "AgentMessageDelta".into(),
                subagent_id: Some("child-thread".into()),
                agent_id: None,
                agent_type: Some("explorer".into()),
                conversation_id: None,
                generation_id: Some("generation-1".into()),
                request_id: None,
                model: Some("gpt-test".into()),
                payload: json!({}),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();

    let hinted = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("parent-thread".into()),
                generation_id: Some("generation-1".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();

    assert_eq!(hinted.handle.parent_uuid, Some(subagent_uuid));
    assert_eq!(
        hinted.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
        json!("single_hint")
    );
    assert_eq!(
        hinted.handle.metadata.as_ref().unwrap()["codex_parent_thread_id"],
        json!("parent-thread")
    );
    assert_eq!(
        hinted.handle.metadata.as_ref().unwrap()["codex_subagent_session_id"],
        json!("child-thread")
    );

    manager
        .end_llm(hinted, json!({ "output_text": "after-hint" }), json!({}))
        .await
        .unwrap();
}

/// Verify configured ATIF export finalizes a Codex task on session completion.
#[tokio::test]
async fn writes_atif_on_session_end_from_plugin_config() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let atif_dir = temp.path().join("atif");
    install_test_atif_plugin(&atif_dir).await;
    let config = GatewayConfig {
        system_settings: Default::default(),
        insecure_http_model_hosts: Default::default(),
        response_timeout_secs: 0,
        bind: "127.0.0.1:0".parse().unwrap(),
        openai_base_url: "http://127.0.0.1".into(),
        openai_auth_header: None,
        openai_api_key: None,
        openai_api_key_helper: None,
        anthropic_base_url: "http://127.0.0.1".into(),
        anthropic_auth_header: None,
        anthropic_api_key: None,
        anthropic_api_key_helper: None,
        chatgpt_codex_base_url: None,
        metadata: None,
        plugin_config: None,
        max_hook_payload_bytes: crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
        launched_agent: None,
        max_passthrough_body_bytes: crate::configuration::DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        openai_oidc: None,
        anthropic_oidc: None,
        openai_oidc_ignored: false,
        anthropic_oidc_ignored: false,
        gemini_base_url: "https://generativelanguage.googleapis.com".into(),
    };
    let manager = SessionManager::new(config);
    let mut headers = HeaderMap::new();
    headers.insert(
        "x-nemo-relay-session-metadata",
        r#"{"team":"coverage","user_id":"alice"}"#.parse().unwrap(),
    );
    headers.insert("x-nemo-relay-gateway-mode", "required".parse().unwrap());

    manager
        .apply_events(
            &headers,
            vec![
                NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: "atif-session".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "sessionStart".into(),
                    payload: json!({ "start": true }),
                    metadata: json!({ "agent": "codex" }),
                }),
                NormalizedEvent::PromptSubmitted(SessionEvent {
                    session_id: "atif-session".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "UserPromptSubmit".into(),
                    payload: json!({ "prompt": "hello" }),
                    metadata: json!({}),
                }),
                NormalizedEvent::AgentEnded(SessionEvent {
                    session_id: "atif-session".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "sessionEnd".into(),
                    payload: json!({ "done": true }),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    test_close_plugin_host().unwrap();
    let atif = read_atif_for_session(&atif_dir, "atif-session");
    assert!(
        atif["extra"]["observed_events"]
            .as_array()
            .is_some_and(|events| events.len() >= 2)
    );
    assert_eq!(
        atif["extra"]["observed_events"][0]["name"],
        json!("codex-task")
    );
    assert_eq!(
        atif["extra"]["nemo_relay"]["session_id"],
        json!("atif-session")
    );
    assert_eq!(atif["extra"]["nemo_relay"]["user_id"], json!("alice"));
    let session_instance_id = atif["extra"]["nemo_relay"]["session_instance_id"]
        .as_str()
        .unwrap();
    let task_start = &atif["extra"]["observed_events"][0];
    assert_eq!(task_start["uuid"], json!(session_instance_id));
    assert_eq!(
        task_start["metadata"]["session_instance_id"],
        task_start["parent_uuid"]
    );
}

/// Verify Codex Stop exports completed task trajectories without a durable session-end hook.
#[tokio::test]
async fn codex_stop_snapshots_atif_without_session_end() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let atif_dir = temp.path().join("atif");
    install_test_atif_plugin(&atif_dir).await;
    let manager = SessionManager::new(session_test_config());
    let headers = HeaderMap::new();

    start_codex_prompt_turn(&manager, &headers, "codex-atif-stop").await;
    run_codex_responses_tool_activity(&manager, &headers, "codex-atif-stop").await;
    assert!(
        std::fs::read_dir(&atif_dir).unwrap().next().is_none(),
        "Codex ATIF should wait for Stop before writing a per-turn snapshot"
    );

    stop_codex_turn(&manager, &headers, "codex-atif-stop").await;

    test_close_plugin_host().unwrap();
    let atif = read_atif_for_session(&atif_dir, "codex-atif-stop");
    assert_eq!(atif["schema_version"], json!("ATIF-v1.7"));
    assert_eq!(atif["trajectory_id"], atif["session_id"]);
    assert!(atif["subagent_trajectories"].is_null());
    assert_eq!(atif["final_metrics"]["total_steps"], json!(2));

    let observed = atif["extra"]["observed_events"].as_array().unwrap();
    assert!(observed.iter().all(|event| {
        event["metadata"]["hook_event_name"] != json!("sessionEnd")
            && event["metadata"]["hook_event_name"] != json!("session_end")
    }));
    let turn_start = observed
        .iter()
        .find(|event| {
            event["name"] == "codex-turn"
                && event["category"] == "custom"
                && event["scope_category"] == "start"
        })
        .expect("Codex turn start should be observed");
    let turn_end = observed
        .iter()
        .find(|event| {
            event["name"] == "codex-turn"
                && event["category"] == "custom"
                && event["scope_category"] == "end"
        })
        .expect("Codex Stop should close the turn scope");
    assert_eq!(turn_start["parent_uuid"], atif["trajectory_id"]);
    assert_eq!(turn_end["uuid"], turn_start["uuid"]);
    assert_eq!(
        turn_end["data"]["output"][0]["call_id"],
        json!("tool-call-1")
    );

    let steps = atif["steps"].as_array().unwrap();
    assert_eq!(steps.len(), 2);
    assert_eq!(steps[0]["source"], json!("user"));
    assert_eq!(steps[0]["message"], json!("Inspect the repository."));
    assert_eq!(
        steps[0]["extra"]["ancestry"]["parent_name"],
        json!("codex-turn")
    );
    assert_eq!(steps[1]["source"], json!("agent"));
    assert_eq!(steps[1]["model_name"], json!("gpt-test"));
    assert_eq!(steps[1]["llm_call_count"], json!(1));
    assert_eq!(
        steps[1]["tool_calls"][0],
        json!({
            "tool_call_id": "tool-call-1",
            "function_name": "Read",
            "arguments": { "file_path": "README.md" },
            "extra": { "status": "completed" }
        })
    );
    assert_eq!(
        steps[1]["observation"]["results"][0]["source_call_id"],
        json!("tool-call-1")
    );
    assert_eq!(
        steps[1]["observation"]["results"][0]["content"],
        json!(r#"{"content":"hello"}"#)
    );
    assert_eq!(
        steps[1]["observation"]["results"][0]["extra"]["tool_result"],
        json!({ "content": "hello" })
    );
    assert_eq!(
        steps[1]["extra"]["tool_ancestry"][0]["parent_name"],
        json!("codex-turn")
    );
    assert_eq!(
        steps[1]["extra"]["tool_invocations"][0]["invocation_id"],
        json!("tool-call-1")
    );
}

#[tokio::test]
async fn codex_openinference_spans_match_shared_contract() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let subscriber_name = "cli-codex-openinference-test";
    let _ = deregister_subscriber(subscriber_name);
    let (subscriber, exporter) = make_openinference_test_subscriber("codex-test-scope");
    subscriber.register(subscriber_name).unwrap();
    let manager = SessionManager::new(session_test_config());
    let headers = HeaderMap::new();

    start_codex_prompt_turn(&manager, &headers, "codex-openinference").await;
    run_codex_responses_tool_activity(&manager, &headers, "codex-openinference").await;
    stop_codex_turn(&manager, &headers, "codex-openinference").await;

    subscriber.force_flush().unwrap();
    assert!(subscriber.deregister(subscriber_name).unwrap());

    let spans = exporter.get_finished_spans().unwrap();
    let attributes_by_span = spans
        .iter()
        .map(|span| (span.name.as_ref(), attr_map(&span.attributes)))
        .collect::<HashMap<_, _>>();
    let turn_attributes = attributes_by_span
        .get("codex-turn")
        .expect("Codex turn should export an OpenInference span");
    let llm_attributes = attributes_by_span
        .get("openai.responses")
        .expect("Codex LLM call should export an OpenInference span");
    let tool_attributes = attributes_by_span
        .get("Read")
        .expect("Codex tool call should export an OpenInference span");

    assert_eq!(
        turn_attributes
            .get("openinference.span.kind")
            .map(String::as_str),
        Some("CHAIN")
    );
    assert_eq!(
        llm_attributes
            .get("openinference.span.kind")
            .map(String::as_str),
        Some("LLM")
    );
    assert_eq!(
        tool_attributes
            .get("openinference.span.kind")
            .map(String::as_str),
        Some("TOOL")
    );
    assert!(turn_attributes.contains_key("nemo_relay.uuid"));
    assert!(llm_attributes.contains_key("nemo_relay.parent_uuid"));
    assert!(tool_attributes.contains_key("nemo_relay.parent_uuid"));
    let turn_metadata = serde_json::from_str::<serde_json::Value>(
        turn_attributes
            .get("metadata")
            .expect("turn span should include OpenInference metadata"),
    )
    .unwrap();
    assert_eq!(turn_metadata["session_id"], json!("codex-openinference"));
    assert_eq!(
        llm_attributes.get("llm.model_name").map(String::as_str),
        Some("gpt-test")
    );
    assert_eq!(
        tool_attributes
            .get("tool_call.function.name")
            .map(String::as_str),
        Some("Read")
    );
    assert_eq!(
        tool_attributes
            .get("tool_call.function.arguments")
            .map(String::as_str),
        Some("{\"file_path\":\"README.md\"}")
    );
    assert_eq!(
        tool_attributes.get("tool_call.id").map(String::as_str),
        Some("tool-call-1")
    );
    assert!(
        llm_attributes
            .values()
            .any(|value| value.contains("Requested tools: Read"))
    );
    assert!(
        attributes_by_span
            .values()
            .flat_map(|attributes| attributes.values())
            .all(|value| !value.contains("sessionEnd"))
    );
}

#[tokio::test]
async fn cli_turn_gen_ai_spans_carry_authoritative_agent_identity() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let subscriber_name = "cli-turn-gen-ai-agent-identity";
    let (subscriber, exporter) = make_gen_ai_test_subscriber(subscriber_name);
    subscriber.register(subscriber_name).unwrap();

    let cases = [
        (AgentKind::ClaudeCode, json!({}), Some("claude-code")),
        (AgentKind::Codex, json!({}), Some("codex")),
        (AgentKind::Pi, json!({}), Some("pi")),
        (AgentKind::Gateway, json!({}), None),
        (
            AgentKind::ClaudeCode,
            json!({"gen_ai.agent.name": "reviewer"}),
            Some("reviewer"),
        ),
        (
            AgentKind::Pi,
            json!({"gen_ai.agent.name": "pi-reviewer"}),
            Some("pi-reviewer"),
        ),
        (
            AgentKind::Gateway,
            json!({"gen_ai.agent.name": "custom-gateway-agent"}),
            Some("custom-gateway-agent"),
        ),
        (
            AgentKind::ClaudeCode,
            json!({"gen_ai.agent.name": "  "}),
            Some("claude-code"),
        ),
        (
            AgentKind::ClaudeCode,
            json!({"gen_ai.agent.name": false}),
            Some("claude-code"),
        ),
    ];
    for (index, (kind, metadata, expected_name)) in cases.into_iter().enumerate() {
        let session_id = format!("turn-agent-identity-{index}");
        let manager = SessionManager::new(session_test_config());
        let mut event = session_event(&session_id, "UserPromptSubmit");
        event.agent_kind = kind;
        event.metadata = metadata;
        let mut stop = session_event(&session_id, "Stop");
        stop.agent_kind = kind;
        manager
            .apply_events(
                &HeaderMap::new(),
                vec![
                    NormalizedEvent::PromptSubmitted(event),
                    NormalizedEvent::TurnEnded(stop),
                ],
            )
            .await
            .unwrap();
        // Inspect the completed turn before closing a same-named session Agent scope.
        flush_subscribers().unwrap();
        subscriber.force_flush().unwrap();

        let spans = exporter.get_finished_spans().unwrap();
        let turn = spans
            .iter()
            .find(|span| {
                let attributes = attr_map(&span.attributes);
                attributes.get("gen_ai.conversation.id") == Some(&session_id)
                    && span.name
                        == expected_name.map_or_else(
                            || "invoke_agent".to_string(),
                            |name| format!("invoke_agent {name}"),
                        )
            })
            .unwrap_or_else(|| panic!("missing turn span for {session_id}: {spans:?}"));
        let attributes = attr_map(&turn.attributes);
        assert_eq!(attributes["gen_ai.operation.name"], "invoke_agent");
        assert_eq!(
            attributes.get("gen_ai.agent.name").map(String::as_str),
            expected_name,
            "unexpected agent identity for {session_id}"
        );
        assert!(!attributes.contains_key("gen_ai.agent.id"));
        manager.close_all("test_shutdown").await.unwrap();
    }

    flush_subscribers().unwrap();
    subscriber.force_flush().unwrap();
    assert!(subscriber.deregister(subscriber_name).unwrap());
    subscriber.shutdown().unwrap();
}

#[tokio::test]
async fn cli_turn_gen_ai_spans_preserve_configured_agent_identity_precedence() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let subscriber_name = "cli-turn-gen-ai-identity-precedence";
    let (subscriber, exporter) = make_gen_ai_test_subscriber(subscriber_name);
    subscriber.register(subscriber_name).unwrap();
    let manager = SessionManager::new(GatewayConfig {
        metadata: Some(json!({"gen_ai.agent.name": "configured-reviewer"})),
        ..session_test_config()
    });

    for (session_id, session_metadata, turn_metadata, expected_name) in [
        (
            "config-name",
            json!({"agent_type": "session-type"}),
            json!({}),
            "configured-reviewer",
        ),
        (
            "session-name",
            json!({"gen_ai.agent.name": "session-reviewer"}),
            json!({}),
            "session-reviewer",
        ),
        (
            "turn-name",
            json!({"gen_ai.agent.name": "session-reviewer"}),
            json!({"gen_ai.agent.name": "turn-reviewer"}),
            "turn-reviewer",
        ),
        (
            "blank-turn-name",
            json!({"gen_ai.agent.name": "session-reviewer"}),
            json!({"gen_ai.agent.name": "  "}),
            "session-reviewer",
        ),
        (
            "invalid-session-name",
            json!({"gen_ai.agent.name": false}),
            json!({}),
            "configured-reviewer",
        ),
    ] {
        let mut start = session_event(session_id, "SessionStart");
        start.metadata = session_metadata;
        let mut prompt = session_event(session_id, "UserPromptSubmit");
        prompt.metadata = turn_metadata;
        manager
            .apply_events(
                &HeaderMap::new(),
                vec![
                    NormalizedEvent::AgentStarted(start),
                    NormalizedEvent::PromptSubmitted(prompt),
                    NormalizedEvent::TurnEnded(session_event(session_id, "Stop")),
                ],
            )
            .await
            .unwrap();
        flush_subscribers().unwrap();
        subscriber.force_flush().unwrap();
        let spans = exporter.get_finished_spans().unwrap();
        let turn = spans
            .iter()
            .find(|span| {
                attr_map(&span.attributes).get("gen_ai.conversation.id")
                    == Some(&session_id.to_string())
            })
            .expect("expected completed turn span");
        assert_eq!(turn.name, format!("invoke_agent {expected_name}"));
        assert_eq!(
            attr_map(&turn.attributes)["gen_ai.agent.name"],
            expected_name
        );
    }

    manager.close_all("test_shutdown").await.unwrap();
    flush_subscribers().unwrap();
    subscriber.force_flush().unwrap();
    assert!(subscriber.deregister(subscriber_name).unwrap());
    subscriber.shutdown().unwrap();
}

#[tokio::test]
async fn cli_turn_inherits_owning_agent_name_over_conflicting_turn_metadata() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let subscriber_name = "cli-turn-owner-identity";
    let (subscriber, exporter) = make_gen_ai_test_subscriber(subscriber_name);
    subscriber.register(subscriber_name).unwrap();
    let manager = SessionManager::new(session_test_config());
    let mut start = session_event("owner-identity", "SessionStart");
    start.agent_kind = AgentKind::Pi;
    start.metadata = json!({"gen_ai.agent.name": "session-owner"});
    let mut turn = session_event("owner-identity", "turn_start");
    turn.agent_kind = AgentKind::Pi;
    turn.metadata = json!({"gen_ai.agent.name": "different-turn-name"});
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(start),
                NormalizedEvent::TurnStarted(turn),
            ],
        )
        .await
        .unwrap();
    manager.close_all("test_shutdown").await.unwrap();
    flush_subscribers().unwrap();
    subscriber.force_flush().unwrap();
    assert!(subscriber.deregister(subscriber_name).unwrap());
    let spans = exporter.get_finished_spans().unwrap();
    let agent = spans
        .iter()
        .find(|span| {
            span.name == "invoke_agent session-owner"
                && span.parent_span_id == opentelemetry::trace::SpanId::INVALID
        })
        .expect("expected named session Agent");
    let turn = spans
        .iter()
        .find(|span| {
            span.parent_span_id == agent.span_context.span_id()
                && attr_map(&span.attributes).get("gen_ai.operation.name")
                    == Some(&"invoke_agent".to_string())
        })
        .unwrap_or_else(|| panic!("expected child turn: {spans:?}"));
    assert_eq!(turn.name, "invoke_agent session-owner");
    assert_eq!(
        attr_map(&turn.attributes)["gen_ai.agent.name"],
        "session-owner"
    );
    subscriber.shutdown().unwrap();
}

#[tokio::test]
async fn pi_named_turn_overrides_generic_session_owner_for_turn_and_tool() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let subscriber_name = "cli-pi-named-turn-after-session-start";
    let (subscriber, exporter) = make_gen_ai_test_subscriber(subscriber_name);
    subscriber.register(subscriber_name).unwrap();
    let manager = SessionManager::new(session_test_config());
    let mut start = session_event("pi-named-turn", "SessionStart");
    start.agent_kind = AgentKind::Pi;
    let mut turn = session_event("pi-named-turn", "turn_start");
    turn.agent_kind = AgentKind::Pi;
    turn.metadata = json!({"gen_ai.agent.name": "pi-reviewer"});
    let tool = ToolEvent {
        session_id: "pi-named-turn".into(),
        agent_kind: AgentKind::Pi,
        event_name: "PreToolUse".into(),
        tool_call_id: "pi-read".into(),
        tool_name: "Read".into(),
        subagent_id: None,
        arguments: json!({"file_path": "README.md"}),
        result: Value::Null,
        status: None,
        payload: json!({}),
        metadata: json!({}),
    };
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(start),
                NormalizedEvent::TurnStarted(turn),
                NormalizedEvent::ToolStarted(tool.clone()),
                NormalizedEvent::ToolEnded(ToolEvent {
                    event_name: "PostToolUse".into(),
                    result: json!("README contents"),
                    status: Some("success".into()),
                    ..tool
                }),
            ],
        )
        .await
        .unwrap();
    manager.close_all("test_shutdown").await.unwrap();
    flush_subscribers().unwrap();
    subscriber.force_flush().unwrap();
    assert!(subscriber.deregister(subscriber_name).unwrap());
    let spans = exporter.get_finished_spans().unwrap();
    let agent = spans
        .iter()
        .find(|span| {
            span.parent_span_id == opentelemetry::trace::SpanId::INVALID
                && span.name == "invoke_agent pi"
        })
        .expect("expected generic Pi session Agent");
    let turn = spans
        .iter()
        .find(|span| span.parent_span_id == agent.span_context.span_id())
        .expect("expected Pi turn");
    assert_eq!(
        attr_map(&turn.attributes)["gen_ai.agent.name"],
        "pi-reviewer"
    );
    let tool = spans
        .iter()
        .find(|span| span.parent_span_id == turn.span_context.span_id())
        .expect("expected paired Pi tool");
    assert_eq!(
        attr_map(&tool.attributes)["gen_ai.agent.name"],
        "pi-reviewer"
    );
    subscriber.shutdown().unwrap();
}

#[tokio::test]
async fn codex_child_hook_does_not_name_implicit_main_scopes() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let subscriber_name = "cli-codex-child-first-identity";
    let (subscriber, exporter) = make_gen_ai_test_subscriber(subscriber_name);
    subscriber.register(subscriber_name).unwrap();
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::SubagentStarted(SubagentEvent {
                session_id: "child-first".into(),
                agent_kind: AgentKind::Codex,
                event_name: "SubagentStart".into(),
                subagent_id: "worker-1".into(),
                payload: json!({}),
                metadata: json!({"gen_ai.agent.name": "child-owner"}),
            })],
        )
        .await
        .unwrap();
    manager.close_all("test_shutdown").await.unwrap();
    flush_subscribers().unwrap();
    subscriber.force_flush().unwrap();
    assert!(subscriber.deregister(subscriber_name).unwrap());
    let spans = exporter.get_finished_spans().unwrap();
    let main_spans = spans
        .iter()
        .filter(|span| span.name == "invoke_agent codex")
        .count();
    assert_eq!(
        main_spans, 2,
        "task and turn must retain main identity: {spans:?}"
    );
    assert!(
        spans
            .iter()
            .any(|span| span.name == "invoke_agent child-owner")
    );
    subscriber.shutdown().unwrap();
}

#[tokio::test]
async fn codex_child_turn_and_tool_inherit_delegated_agent_identity() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let subscriber_name = "cli-codex-child-owner-identity";
    let (subscriber, exporter) = make_gen_ai_test_subscriber(subscriber_name);
    subscriber.register(subscriber_name).unwrap();
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(codex_session_event(
                    "child-owner-session",
                    "SessionStart",
                    json!({"gen_ai.agent.name": "main-owner"}),
                )),
                NormalizedEvent::PromptSubmitted(codex_session_event(
                    "child-owner-session",
                    "UserPromptSubmit",
                    json!({}),
                )),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "child-owner-session".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker-1".into(),
                    payload: json!({}),
                    metadata: json!({"gen_ai.agent.name": "child-owner"}),
                }),
                NormalizedEvent::PromptSubmitted(codex_session_event(
                    "child-owner-session",
                    "UserPromptSubmit",
                    json!({"agent_id": "worker-1", "gen_ai.agent.name": "different-turn-owner"}),
                )),
                NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: "child-owner-session".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "PreToolUse".into(),
                    tool_call_id: "child-tool".into(),
                    tool_name: "Read".into(),
                    subagent_id: Some("worker-1".into()),
                    arguments: json!({"file_path": "README.md"}),
                    result: Value::Null,
                    status: None,
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::ToolEnded(ToolEvent {
                    session_id: "child-owner-session".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "PostToolUse".into(),
                    tool_call_id: "child-tool".into(),
                    tool_name: "Read".into(),
                    subagent_id: Some("worker-1".into()),
                    arguments: Value::Null,
                    result: json!("README contents"),
                    status: Some("success".into()),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "child-owner-session".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker-2".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::PromptSubmitted(codex_session_event(
                    "child-owner-session",
                    "UserPromptSubmit",
                    json!({"agent_id": "worker-2"}),
                )),
            ],
        )
        .await
        .unwrap();
    manager.close_all("test_shutdown").await.unwrap();
    flush_subscribers().unwrap();
    subscriber.force_flush().unwrap();
    assert!(subscriber.deregister(subscriber_name).unwrap());
    let spans = exporter.get_finished_spans().unwrap();
    let task = spans
        .iter()
        .find(|span| span.parent_span_id == opentelemetry::trace::SpanId::INVALID)
        .expect("expected Codex task span");
    let child = spans
        .iter()
        .find(|span| {
            span.name == "invoke_agent child-owner"
                && span.parent_span_id == task.span_context.span_id()
        })
        .expect("expected delegated Agent span");
    let child_turn = spans
        .iter()
        .find(|span| {
            span.parent_span_id == child.span_context.span_id()
                && attr_map(&span.attributes).get("gen_ai.operation.name")
                    == Some(&"invoke_agent".to_string())
        })
        .expect("expected delegated turn span");
    assert_eq!(child_turn.name, "invoke_agent child-owner");
    let tool = spans
        .iter()
        .find(|span| span.parent_span_id == child_turn.span_context.span_id())
        .expect("expected child tool span");
    assert_eq!(
        attr_map(&tool.attributes)["gen_ai.agent.name"],
        "child-owner"
    );
    let unnamed_child = spans
        .iter()
        .find(|span| {
            span.name == "invoke_agent subagent:worker-2"
                && span.parent_span_id == task.span_context.span_id()
        })
        .expect("expected child scope fallback");
    let unnamed_child_turn = spans
        .iter()
        .find(|span| span.parent_span_id == unnamed_child.span_context.span_id())
        .expect("expected child turn fallback");
    assert_eq!(unnamed_child_turn.name, "invoke_agent subagent:worker-2");
    subscriber.shutdown().unwrap();
}

#[tokio::test]
async fn claude_code_sessions_keep_one_conversation_id_per_session_on_gen_ai_spans() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let subscriber_name = "cli-session-conversation-id-per-session";
    let (subscriber, exporter) = make_gen_ai_test_subscriber(subscriber_name);
    subscriber.register(subscriber_name).unwrap();
    let manager = SessionManager::new(session_test_config());
    let sessions = [
        ("conversation-session-1", "worker-1"),
        ("conversation-session-2", "worker-2"),
    ];
    for (session_id, subagent_id) in sessions {
        let hook_metadata = |hook: &str| json!({ "hook_event_name": hook });
        manager
            .apply_events(
                &HeaderMap::new(),
                vec![
                    NormalizedEvent::AgentStarted(SessionEvent {
                        session_id: session_id.into(),
                        agent_kind: AgentKind::ClaudeCode,
                        event_name: "SessionStart".into(),
                        payload: json!({}),
                        metadata: hook_metadata("SessionStart"),
                    }),
                    NormalizedEvent::PromptSubmitted(SessionEvent {
                        session_id: session_id.into(),
                        agent_kind: AgentKind::ClaudeCode,
                        event_name: "UserPromptSubmit".into(),
                        payload: json!({ "prompt": "work" }),
                        metadata: hook_metadata("UserPromptSubmit"),
                    }),
                    NormalizedEvent::SubagentStarted(SubagentEvent {
                        session_id: session_id.into(),
                        agent_kind: AgentKind::ClaudeCode,
                        event_name: "SubagentStart".into(),
                        subagent_id: subagent_id.into(),
                        payload: json!({}),
                        metadata: hook_metadata("SubagentStart"),
                    }),
                    NormalizedEvent::ToolStarted(ToolEvent {
                        session_id: session_id.into(),
                        agent_kind: AgentKind::ClaudeCode,
                        event_name: "PreToolUse".into(),
                        tool_call_id: "call-1".into(),
                        tool_name: "Bash".into(),
                        subagent_id: Some(subagent_id.into()),
                        arguments: json!({ "command": "ls" }),
                        result: Value::Null,
                        status: None,
                        payload: json!({}),
                        metadata: hook_metadata("PreToolUse"),
                    }),
                    NormalizedEvent::ToolEnded(ToolEvent {
                        session_id: session_id.into(),
                        agent_kind: AgentKind::ClaudeCode,
                        event_name: "PostToolUse".into(),
                        tool_call_id: "call-1".into(),
                        tool_name: "Bash".into(),
                        subagent_id: Some(subagent_id.into()),
                        arguments: Value::Null,
                        result: json!({ "stdout": "" }),
                        status: None,
                        payload: json!({}),
                        metadata: hook_metadata("PostToolUse"),
                    }),
                ],
            )
            .await
            .unwrap();
        let prep = manager
            .prepare_gateway_call(
                &HeaderMap::new(),
                llm_start_with_messages_task(session_id, "work"),
            )
            .await
            .unwrap();
        execute_prepared_llm(
            &manager,
            prep,
            json!({
                "model": "claude-test",
                "content": [{"type": "text", "text": "Done."}],
                "stop_reason": "end_turn"
            }),
        )
        .await;
    }
    manager.close_all("test_shutdown").await.unwrap();
    flush_subscribers().unwrap();
    subscriber.force_flush().unwrap();
    assert!(subscriber.deregister(subscriber_name).unwrap());

    let spans = exporter.get_finished_spans().unwrap();
    let mut attributed_spans = 0;
    let mut trace_ids = HashSet::new();
    for (session_id, subagent_id) in sessions {
        let subagent_span_name = format!("invoke_agent subagent:{subagent_id}");
        let trace_id = spans
            .iter()
            .find(|span| span.name == subagent_span_name)
            .map(|span| span.span_context.trace_id())
            .expect("expected the session's subagent span");
        assert!(trace_ids.insert(trace_id), "{session_id}: {spans:?}");
        let session_spans: Vec<_> = spans
            .iter()
            .filter(|span| span.span_context.trace_id() == trace_id)
            .collect();
        attributed_spans += session_spans.len();
        let operations: HashSet<String> = session_spans
            .iter()
            .filter_map(|span| {
                attr_map(&span.attributes)
                    .get("gen_ai.operation.name")
                    .cloned()
            })
            .collect();
        assert_eq!(
            operations,
            HashSet::from([
                "invoke_agent".to_string(),
                "execute_tool".to_string(),
                "chat".to_string(),
            ]),
            "{session_id}: {session_spans:?}"
        );
        assert!(
            session_spans.iter().all(|span| {
                attr_map(&span.attributes).get("gen_ai.conversation.id")
                    == Some(&session_id.to_string())
            }),
            "{session_id}: {session_spans:?}"
        );
    }
    assert_eq!(attributed_spans, spans.len(), "{spans:?}");
    subscriber.shutdown().unwrap();
}

#[tokio::test]
async fn gateway_child_turn_uses_only_explicit_agent_identity() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let subscriber_name = "cli-unnamed-gateway-child-turn";
    let (subscriber, exporter) = make_gen_ai_test_subscriber(subscriber_name);
    subscriber.register(subscriber_name).unwrap();
    let mut config = session_test_config();
    config.metadata = Some(json!({ "gen_ai.agent.name": "root-owner" }));
    let manager = SessionManager::new(config);
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "gateway-child".into(),
                    agent_kind: AgentKind::Gateway,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::PromptSubmitted(SessionEvent {
                    session_id: "gateway-child".into(),
                    agent_kind: AgentKind::Gateway,
                    event_name: "UserPromptSubmit".into(),
                    payload: json!({ "prompt": "work" }),
                    metadata: json!({ "subagent_id": "worker" }),
                }),
                NormalizedEvent::PromptSubmitted(SessionEvent {
                    session_id: "gateway-child".into(),
                    agent_kind: AgentKind::Gateway,
                    event_name: "UserPromptSubmit".into(),
                    payload: json!({ "prompt": "more work" }),
                    metadata: json!({
                        "subagent_id": "worker",
                        "gen_ai.agent.name": "named-worker",
                    }),
                }),
            ],
        )
        .await
        .unwrap();
    manager.close_all("test_shutdown").await.unwrap();
    flush_subscribers().unwrap();
    subscriber.force_flush().unwrap();
    assert!(subscriber.deregister(subscriber_name).unwrap());

    let spans = exporter.get_finished_spans().unwrap();
    let child = spans
        .iter()
        .find(|span| span.name == "invoke_agent subagent:worker")
        .expect("expected child Agent span");
    let turn = spans
        .iter()
        .find(|span| {
            span.parent_span_id == child.span_context.span_id()
                && !attr_map(&span.attributes).contains_key("gen_ai.agent.name")
        })
        .expect("expected unnamed child turn span");
    assert_eq!(turn.name, "invoke_agent");
    assert!(!attr_map(&turn.attributes).contains_key("gen_ai.agent.name"));
    let named_turn = spans
        .iter()
        .find(|span| {
            span.parent_span_id == child.span_context.span_id()
                && attr_map(&span.attributes).get("gen_ai.agent.name")
                    == Some(&"named-worker".to_string())
        })
        .expect("expected explicitly named child turn span");
    assert_eq!(named_turn.name, "invoke_agent named-worker");
    subscriber.shutdown().unwrap();
}

#[tokio::test]
async fn coding_agent_gen_ai_llm_spans_carry_conversation_identity() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let subscriber_name = "cli-coding-agent-gen-ai-conversation-test";
    let _ = deregister_subscriber(subscriber_name);
    let (subscriber, exporter) = make_gen_ai_test_subscriber("coding-agent-gen-ai-test-scope");
    subscriber.register(subscriber_name).unwrap();
    let manager = SessionManager::new(session_test_config());

    let claude = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                conversation_id: Some("claude-conversation".into()),
                ..llm_start_with_messages_task("claude-session", "Inspect the repository.")
            },
        )
        .await
        .unwrap();
    manager
        .end_llm(
            claude,
            json!({
                "model": "claude-test",
                "content": [{"type": "text", "text": "Done."}],
                "stop_reason": "end_turn"
            }),
            json!({}),
        )
        .await
        .unwrap();

    let codex = manager
        .start_llm(
            &HeaderMap::new(),
            llm_start_with_responses_task("codex-session", "Inspect the repository."),
        )
        .await
        .unwrap();
    manager
        .end_llm(
            codex,
            json!({
                "id": "codex-response",
                "model": "gpt-test",
                "status": "completed",
                "output": [{
                    "type": "message",
                    "role": "assistant",
                    "content": [{"type": "output_text", "text": "Done."}]
                }]
            }),
            json!({}),
        )
        .await
        .unwrap();

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: "codex-session".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "PreToolUse".into(),
                    tool_call_id: "tool-call-1".into(),
                    tool_name: "Read".into(),
                    subagent_id: None,
                    arguments: json!({"file_path": "README.md"}),
                    result: Value::Null,
                    status: None,
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::ToolEnded(ToolEvent {
                    session_id: "codex-session".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "PostToolUse".into(),
                    tool_call_id: "tool-call-1".into(),
                    tool_name: "Read".into(),
                    subagent_id: None,
                    arguments: Value::Null,
                    result: json!("README contents"),
                    status: Some("success".into()),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    manager.close_all("test_shutdown").await.unwrap();
    flush_subscribers().unwrap();
    subscriber.force_flush().unwrap();
    assert!(subscriber.deregister(subscriber_name).unwrap());

    let spans = exporter.get_finished_spans().unwrap();
    let attributes_by_model = unique_span_attributes_by_model(
        &spans,
        "gen_ai.request.model",
        &["claude-test", "gpt-test"],
    );
    assert_eq!(
        attributes_by_model["claude-test"]
            .get("gen_ai.conversation.id")
            .map(String::as_str),
        Some("claude-conversation")
    );
    assert_eq!(
        attributes_by_model["gpt-test"]
            .get("gen_ai.conversation.id")
            .map(String::as_str),
        Some("codex-session")
    );
    let tool_attributes = spans
        .iter()
        .find(|span| span.name == "execute_tool Read")
        .map(|span| attr_map(&span.attributes))
        .expect("expected Codex tool span");
    assert_eq!(
        tool_attributes
            .get("gen_ai.conversation.id")
            .map(String::as_str),
        Some("codex-session")
    );
}

#[tokio::test]
async fn managed_gateway_typed_projections_carry_merged_conversation_identity() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let gen_ai_name = "cli-managed-gateway-gen-ai-conversation-test";
    let full_name = "cli-managed-gateway-full-conversation-test";
    let openinference_name = "cli-managed-gateway-openinference-conversation-test";
    for name in [gen_ai_name, full_name, openinference_name] {
        let _ = deregister_subscriber(name);
    }
    let (gen_ai_subscriber, gen_ai_exporter) =
        make_gen_ai_test_subscriber("managed-gen-ai-test-scope");
    let (full_subscriber, full_exporter) =
        make_typed_test_subscriber("managed-full-test-scope", OpenTelemetryType::Full);
    let (openinference_subscriber, openinference_exporter) =
        make_openinference_test_subscriber("managed-openinference-test-scope");
    gen_ai_subscriber.register(gen_ai_name).unwrap();
    full_subscriber.register(full_name).unwrap();
    openinference_subscriber
        .register(openinference_name)
        .unwrap();
    let manager = SessionManager::new(session_test_config());

    let mut claude_start =
        llm_start_with_messages_task("managed-claude-session", "Inspect the repository.");
    claude_start.conversation_id = Some("managed-claude-conversation".into());
    claude_start.metadata = json!({
        "session_id": "untrusted-claude-session",
        "conversation_id": "untrusted-claude-conversation",
        "merge_marker": "claude-preserved"
    });
    let claude_prep = manager
        .prepare_gateway_call(&HeaderMap::new(), claude_start)
        .await
        .unwrap();
    assert_eq!(
        claude_prep.metadata["session_id"],
        json!("managed-claude-session")
    );
    assert_eq!(
        claude_prep.metadata["conversation_id"],
        json!("managed-claude-conversation")
    );
    assert_eq!(claude_prep.metadata["agent_kind"], json!("claude-code"));
    assert_eq!(
        claude_prep.metadata["merge_marker"],
        json!("claude-preserved")
    );
    execute_prepared_llm(
        &manager,
        claude_prep,
        json!({
            "model": "claude-test",
            "content": [{"type": "text", "text": "Done."}],
            "stop_reason": "end_turn"
        }),
    )
    .await;

    let mut codex_start =
        llm_start_with_responses_task("managed-codex-session", "Inspect the repository.");
    codex_start.metadata = json!({
        "session_id": "untrusted-codex-session",
        "conversation_id": "untrusted-codex-conversation",
        "merge_marker": "codex-preserved"
    });
    let codex_prep = manager
        .prepare_gateway_call(&HeaderMap::new(), codex_start)
        .await
        .unwrap();
    assert_eq!(
        codex_prep.metadata["session_id"],
        json!("managed-codex-session")
    );
    assert!(codex_prep.metadata.get("conversation_id").is_none());
    assert_eq!(codex_prep.metadata["agent_kind"], json!("codex"));
    assert_eq!(
        codex_prep.metadata["merge_marker"],
        json!("codex-preserved")
    );
    execute_prepared_llm(
        &manager,
        codex_prep,
        json!({
            "id": "codex-response",
            "model": "gpt-test",
            "status": "completed",
            "output": [{
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "Done."}]
            }]
        }),
    )
    .await;

    manager.close_all("test_shutdown").await.unwrap();
    flush_subscribers().unwrap();
    gen_ai_subscriber.force_flush().unwrap();
    full_subscriber.force_flush().unwrap();
    openinference_subscriber.force_flush().unwrap();
    assert!(gen_ai_subscriber.deregister(gen_ai_name).unwrap());
    assert!(full_subscriber.deregister(full_name).unwrap());
    assert!(
        openinference_subscriber
            .deregister(openinference_name)
            .unwrap()
    );

    let gen_ai_spans = gen_ai_exporter.get_finished_spans().unwrap();
    let gen_ai_by_model = unique_span_attributes_by_model(
        &gen_ai_spans,
        "gen_ai.request.model",
        &["claude-test", "gpt-test"],
    );
    assert_eq!(
        gen_ai_by_model["claude-test"]
            .get("gen_ai.conversation.id")
            .map(String::as_str),
        Some("managed-claude-conversation")
    );
    assert_eq!(
        gen_ai_by_model["gpt-test"]
            .get("gen_ai.conversation.id")
            .map(String::as_str),
        Some("managed-codex-session")
    );

    let full_spans = full_exporter.get_finished_spans().unwrap();
    let full_by_model = unique_span_attributes_by_model(
        &full_spans,
        "nemo_relay.model_name",
        &["claude-test", "gpt-test"],
    );
    let full_claude = &full_by_model["claude-test"];
    assert_eq!(
        full_claude
            .get("nemo_relay.start.metadata.conversation_id")
            .map(String::as_str),
        Some("managed-claude-conversation")
    );
    assert_eq!(
        full_claude
            .get("nemo_relay.start.metadata.session_id")
            .map(String::as_str),
        Some("managed-claude-session")
    );
    assert_eq!(
        full_claude
            .get("nemo_relay.start.metadata.agent_kind")
            .map(String::as_str),
        Some("claude-code")
    );
    let full_codex = &full_by_model["gpt-test"];
    assert_eq!(
        full_codex
            .get("nemo_relay.start.metadata.session_id")
            .map(String::as_str),
        Some("managed-codex-session")
    );
    assert_eq!(
        full_codex
            .get("nemo_relay.start.metadata.agent_kind")
            .map(String::as_str),
        Some("codex")
    );
    assert!(!full_codex.contains_key("nemo_relay.start.metadata.conversation_id"));

    let openinference_spans = openinference_exporter.get_finished_spans().unwrap();
    let openinference_by_model = unique_span_attributes_by_model(
        &openinference_spans,
        "llm.model_name",
        &["claude-test", "gpt-test"],
    );
    let openinference_claude = &openinference_by_model["claude-test"];
    assert_eq!(
        openinference_claude
            .get("openinference.metadata.conversation_id")
            .map(String::as_str),
        Some("managed-claude-conversation")
    );
    assert_eq!(
        openinference_claude
            .get("openinference.metadata.session_id")
            .map(String::as_str),
        Some("managed-claude-session")
    );
    assert_eq!(
        openinference_claude
            .get("openinference.metadata.agent_kind")
            .map(String::as_str),
        Some("claude-code")
    );
    let openinference_codex = &openinference_by_model["gpt-test"];
    assert_eq!(
        openinference_codex
            .get("openinference.metadata.session_id")
            .map(String::as_str),
        Some("managed-codex-session")
    );
    assert_eq!(
        openinference_codex
            .get("openinference.metadata.agent_kind")
            .map(String::as_str),
        Some("codex")
    );
    assert!(!openinference_codex.contains_key("openinference.metadata.conversation_id"));
}

async fn execute_prepared_llm(manager: &SessionManager, prep: GatewayCallPrep, response: Value) {
    let GatewayCallPrep {
        context,
        scope_stack,
        session_id: _,
        provider_name,
        request,
        parent,
        attributes,
        metadata,
        model_name,
        owner_subagent_id: _,
        record_task_response: _,
        session_finish,
    } = prep;
    let surface = match provider_name.as_str() {
        "anthropic.messages" => ProviderSurface::AnthropicMessages,
        "openai.responses" => ProviderSurface::OpenAIResponses,
        provider => panic!("unsupported managed test provider: {provider}"),
    };
    let func = Arc::new(move |_request| {
        let response = response.clone();
        Box::pin(async move { Ok(response) }) as _
    });
    let params = LlmCallExecuteParams::builder()
        .name(provider_name)
        .request(request)
        .func(func)
        .parent_opt(parent)
        .attributes(attributes)
        .metadata(metadata)
        .model_name_opt(model_name)
        .codec(build_request_codec(surface))
        .response_codec(build_response_codec(surface))
        .build();
    TASK_SCOPE_STACK
        .scope(scope_stack, async move { llm_call_execute(params).await })
        .await
        .unwrap();
    manager.finish_gateway_call(&context, session_finish).await;
}

#[tokio::test]
async fn duplicate_agent_end_does_not_overwrite_atif_with_empty_session() {
    // Regression test: integrations can emit terminal hooks more than once
    // per session. Without idempotency in `end_agent`, the second AgentEnded would re-open an
    // empty agent scope via `ensure_agent_started`, close it, and write an empty ATIF on top of
    // the just-written real trajectory.
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let atif_dir = temp.path().join("atif");
    install_test_atif_plugin(&atif_dir).await;
    let config = GatewayConfig {
        system_settings: Default::default(),
        insecure_http_model_hosts: Default::default(),
        response_timeout_secs: 0,
        bind: "127.0.0.1:0".parse().unwrap(),
        openai_base_url: "http://127.0.0.1".into(),
        openai_auth_header: None,
        openai_api_key: None,
        openai_api_key_helper: None,
        anthropic_base_url: "http://127.0.0.1".into(),
        anthropic_auth_header: None,
        anthropic_api_key: None,
        anthropic_api_key_helper: None,
        chatgpt_codex_base_url: None,
        metadata: None,
        plugin_config: None,
        max_hook_payload_bytes: crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
        launched_agent: None,
        max_passthrough_body_bytes: crate::configuration::DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        openai_oidc: None,
        anthropic_oidc: None,
        openai_oidc_ignored: false,
        anthropic_oidc_ignored: false,
        gemini_base_url: "https://generativelanguage.googleapis.com".into(),
    };
    let manager = SessionManager::new(config);
    let headers = HeaderMap::new();

    manager
        .apply_events(
            &headers,
            vec![
                NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: "dup-end".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SessionStart".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::PromptSubmitted(SessionEvent {
                    session_id: "dup-end".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "UserPromptSubmit".into(),
                    payload: json!({ "prompt": "hello" }),
                    metadata: json!({}),
                }),
                NormalizedEvent::AgentEnded(SessionEvent {
                    session_id: "dup-end".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SessionEnd".into(),
                    payload: json!({ "done": true }),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let first = read_atif_for_session(&atif_dir, "dup-end");
    let first_events = first["extra"]["observed_events"].as_array().unwrap().len();
    assert!(
        first_events > 0,
        "first AgentEnded should produce observed ATIF events"
    );

    // Second AgentEnded for the same session — must be a no-op, not overwrite with empty.
    manager
        .apply_events(
            &headers,
            vec![NormalizedEvent::AgentEnded(SessionEvent {
                session_id: "dup-end".into(),
                agent_kind: AgentKind::ClaudeCode,
                event_name: "SessionEnd".into(),
                payload: json!({ "done_again": true }),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();

    test_close_plugin_host().unwrap();
    let second = read_atif_for_session(&atif_dir, "dup-end");
    let second_events = second["extra"]["observed_events"].as_array().unwrap().len();
    assert_eq!(
        first_events, second_events,
        "duplicate AgentEnded must not change the ATIF event count"
    );
}

#[tokio::test]
async fn empty_hook_marks_do_not_create_empty_atif_steps() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let atif_dir = temp.path().join("atif");
    install_test_atif_plugin(&atif_dir).await;
    let config = session_test_config();
    let manager = SessionManager::new(config);

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: "empty-mark".into(),
                    agent_kind: AgentKind::Gateway,
                    event_name: "on_session_start".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::HookMark(SessionEvent {
                    session_id: "empty-mark".into(),
                    agent_kind: AgentKind::Gateway,
                    event_name: "unknown".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::AgentEnded(SessionEvent {
                    session_id: "empty-mark".into(),
                    agent_kind: AgentKind::Gateway,
                    event_name: "on_session_finalize".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    test_close_plugin_host().unwrap();
    let atif = read_atif_for_session(&atif_dir, "empty-mark");
    assert!(atif["steps"].as_array().unwrap().is_empty());
    assert!(atif["subagent_trajectories"].is_null());
}

#[tokio::test]
async fn hook_marks_reach_session_filtered_atof_with_session_metadata() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let exporter = make_atof_test_exporter(temp.path(), "events.jsonl");
    let subscriber_name = "cli-hook-mark-session-metadata";
    let cases = [
        (
            AgentKind::ClaudeCode,
            "mark-claude",
            ["PreCompact", "UserPromptExpansion"],
        ),
        (
            AgentKind::Codex,
            "mark-codex",
            ["PostCompact", "PermissionRequest"],
        ),
        (
            AgentKind::Pi,
            "mark-pi",
            ["session_compact", "session_before_compact"],
        ),
    ];
    let session_ids = tracked_sessions(&["mark-claude", "mark-codex", "mark-pi"]);
    let subscriber = exporter.subscriber();
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            if event
                .metadata()
                .and_then(|metadata| metadata.get("session_id"))
                .and_then(Value::as_str)
                .is_some_and(|id| session_ids.contains(id))
            {
                subscriber(event);
            }
        }),
    )
    .unwrap();
    let mut config = session_test_config();
    config.metadata = Some(json!({
        "experiment": "mark-metadata",
        "team": "configured",
        "agent_version": "untrusted",
        "session_id": "untrusted",
        "session_instance_id": "untrusted"
    }));
    config.launched_agent = Some(crate::configuration::LaunchedAgent {
        kind: AgentKind::ClaudeCode,
        version: "2.1.121".into(),
    });
    let manager = SessionManager::new(config);
    let headers = HeaderMap::new();
    for (kind, session_id, hook_names) in cases {
        manager
            .apply_events(
                &headers,
                vec![NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: session_id.into(),
                    agent_kind: kind,
                    event_name: "SessionStart".into(),
                    payload: json!({}),
                    metadata: json!({"team": "session", "user_id": session_id}),
                })],
            )
            .await
            .unwrap();
        for hook_name in hook_names {
            let payload = json!({
                "session_id": session_id,
                "hook_event_name": hook_name,
                "type": hook_name
            });
            let outcome = match kind {
                AgentKind::ClaudeCode => {
                    crate::agents::shared::adapters::claude_code::adapt(payload, &headers)
                }
                AgentKind::Codex => {
                    crate::agents::shared::adapters::codex::adapt(payload, &headers)
                }
                AgentKind::Pi => crate::agents::shared::adapters::pi::adapt(payload, &headers),
                AgentKind::Gateway => unreachable!(),
            };
            manager
                .apply_events(&headers, outcome.events)
                .await
                .unwrap();
        }
    }
    manager.close_all("test_shutdown").await.unwrap();
    exporter.force_flush().unwrap();
    assert!(deregister_subscriber(subscriber_name).unwrap());
    let events = read_atof_events(exporter.path().unwrap());
    for (kind, session_id, hook_names) in cases {
        let start = events
            .iter()
            .find(|event| {
                event["name"] == "session.start" && event["metadata"]["session_id"] == session_id
            })
            .unwrap();
        for hook_name in hook_names {
            let mark = events
                .iter()
                .find(|event| {
                    event["data"]["session_id"] == session_id && event["data"]["type"] == hook_name
                })
                .unwrap_or_else(|| panic!("session filter dropped {session_id}/{hook_name}"));
            assert_eq!(
                mark["data"],
                json!({
                    "session_id": session_id,
                    "hook_event_name": hook_name,
                    "type": hook_name
                })
            );
            let metadata = &mark["metadata"];
            assert_eq!(metadata["session_id"], session_id);
            assert_eq!(
                metadata["session_instance_id"],
                start["metadata"]["session_instance_id"]
            );
            assert_ne!(metadata["session_instance_id"], "untrusted");
            assert_eq!(metadata["agent_kind"], kind.as_str());
            assert_eq!(metadata["experiment"], "mark-metadata");
            assert_eq!(metadata["team"], "session");
            assert_eq!(metadata["user_id"], session_id);
            assert_eq!(metadata["hook_event_name"], hook_name);
            if kind == AgentKind::ClaudeCode {
                assert_eq!(metadata["agent_version"], "2.1.121");
            } else {
                assert!(metadata.get("agent_version").is_none());
            }
        }
    }
}

#[tokio::test]
async fn inferred_skill_load_hook_marks_use_the_stable_event_contract() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let temp = tempfile::tempdir().unwrap();
    test_close_plugin_host().unwrap();
    let atof_exporter = make_atof_test_exporter(&temp.path().join("atof"), "events.jsonl");
    let subscriber_name = "cli-inferred-skill-load-atof-test";
    let _ = deregister_subscriber(subscriber_name);
    register_subscriber(subscriber_name, atof_exporter.subscriber()).unwrap();
    let manager = SessionManager::new(session_test_config());

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: "inferred-skill-load".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SessionStart".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::HookMark(SessionEvent {
                    session_id: "inferred-skill-load".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "UserPromptExpansion".into(),
                    payload: json!({"skill_name": "review"}),
                    metadata: json!({
                        "agent_kind": "claude-code",
                        "skill_load_source": "prompt_expansion",
                        "inferred": true
                    }),
                }),
                NormalizedEvent::AgentEnded(SessionEvent {
                    session_id: "inferred-skill-load".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SessionEnd".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    atof_exporter.force_flush().unwrap();
    assert!(deregister_subscriber(subscriber_name).unwrap());
    let events = read_atof_events(atof_exporter.path().expect("file sink path"));
    let marks = events
        .iter()
        .filter(|event| event["name"] == "skill.load.inferred")
        .collect::<Vec<_>>();
    assert_eq!(
        marks.len(),
        1,
        "expected one inferred skill mark: {events:#?}"
    );
    assert_eq!(marks[0]["data"], json!({"skill_name": "review"}));
    assert_eq!(marks[0]["metadata"]["session_id"], "inferred-skill-load");
    assert_eq!(marks[0]["metadata"]["agent_kind"], "claude-code");
    assert_eq!(
        marks[0]["metadata"]["skill_load_source"],
        "prompt_expansion"
    );
    assert_eq!(marks[0]["metadata"]["inferred"], true);
}

#[tokio::test]
async fn handles_out_of_order_subagent_and_tool_end_events() {
    let config = GatewayConfig {
        system_settings: Default::default(),
        insecure_http_model_hosts: Default::default(),
        response_timeout_secs: 0,
        bind: "127.0.0.1:0".parse().unwrap(),
        openai_base_url: "http://127.0.0.1".into(),
        openai_auth_header: None,
        openai_api_key: None,
        openai_api_key_helper: None,
        anthropic_base_url: "http://127.0.0.1".into(),
        anthropic_auth_header: None,
        anthropic_api_key: None,
        anthropic_api_key_helper: None,
        chatgpt_codex_base_url: None,
        metadata: None,
        plugin_config: None,
        max_hook_payload_bytes: crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
        launched_agent: None,
        max_passthrough_body_bytes: crate::configuration::DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        openai_oidc: None,
        anthropic_oidc: None,
        openai_oidc_ignored: false,
        anthropic_oidc_ignored: false,
        gemini_base_url: "https://generativelanguage.googleapis.com".into(),
    };
    let manager = SessionManager::new(config);
    let headers = HeaderMap::new();

    manager
        .apply_events(
            &headers,
            vec![
                NormalizedEvent::SubagentEnded(SubagentEvent {
                    session_id: "out-of-order".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "subagentStop".into(),
                    subagent_id: "missing".into(),
                    payload: json!({ "reason": "missing-start" }),
                    metadata: json!({}),
                }),
                NormalizedEvent::ToolEnded(ToolEvent {
                    session_id: "out-of-order".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "postToolUse".into(),
                    tool_call_id: "tool-without-start".into(),
                    tool_name: "Shell".into(),
                    subagent_id: None,
                    arguments: json!({ "cmd": "pwd" }),
                    result: json!({ "stdout": "/repo" }),
                    status: Some("success".into()),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::AgentEnded(SessionEvent {
                    session_id: "out-of-order".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "sessionEnd".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    assert!(manager.inner.lock().await.is_empty());
}

#[tokio::test]
async fn terminal_retry_for_unknown_session_is_ignored() {
    let config = session_test_config();
    let manager = SessionManager::new(config);

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentEnded(SessionEvent {
                session_id: "retry-session".into(),
                agent_kind: AgentKind::Codex,
                event_name: "sessionEnd".into(),
                payload: json!({}),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();

    assert!(manager.inner.lock().await.is_empty());
}

#[tokio::test]
async fn out_of_order_started_subagent_end_does_not_leak_scope() {
    let config = GatewayConfig {
        system_settings: Default::default(),
        insecure_http_model_hosts: Default::default(),
        response_timeout_secs: 0,
        bind: "127.0.0.1:0".parse().unwrap(),
        openai_base_url: "http://127.0.0.1".into(),
        openai_auth_header: None,
        openai_api_key: None,
        openai_api_key_helper: None,
        anthropic_base_url: "http://127.0.0.1".into(),
        anthropic_auth_header: None,
        anthropic_api_key: None,
        anthropic_api_key_helper: None,
        chatgpt_codex_base_url: None,
        metadata: None,
        plugin_config: None,
        max_hook_payload_bytes: crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
        launched_agent: None,
        max_passthrough_body_bytes: crate::configuration::DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        openai_oidc: None,
        anthropic_oidc: None,
        openai_oidc_ignored: false,
        anthropic_oidc_ignored: false,
        gemini_base_url: "https://generativelanguage.googleapis.com".into(),
    };
    let manager = SessionManager::new(config);
    let headers = HeaderMap::new();

    manager
        .apply_events(
            &headers,
            vec![
                NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: "nested".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SessionStart".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "nested".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "parent".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "nested".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "child".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentEnded(SubagentEvent {
                    session_id: "nested".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStop".into(),
                    subagent_id: "parent".into(),
                    payload: json!({ "out_of_order": true }),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentEnded(SubagentEvent {
                    session_id: "nested".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStop".into(),
                    subagent_id: "child".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::AgentEnded(SessionEvent {
                    session_id: "nested".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SessionEnd".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    assert!(manager.inner.lock().await.is_empty());
}

#[tokio::test]
async fn agent_end_closes_nested_active_subagents_lifo() {
    let config = GatewayConfig {
        system_settings: Default::default(),
        insecure_http_model_hosts: Default::default(),
        response_timeout_secs: 0,
        bind: "127.0.0.1:0".parse().unwrap(),
        openai_base_url: "http://127.0.0.1".into(),
        openai_auth_header: None,
        openai_api_key: None,
        openai_api_key_helper: None,
        anthropic_base_url: "http://127.0.0.1".into(),
        anthropic_auth_header: None,
        anthropic_api_key: None,
        anthropic_api_key_helper: None,
        chatgpt_codex_base_url: None,
        metadata: None,
        plugin_config: None,
        max_hook_payload_bytes: crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
        launched_agent: None,
        max_passthrough_body_bytes: crate::configuration::DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        openai_oidc: None,
        anthropic_oidc: None,
        openai_oidc_ignored: false,
        anthropic_oidc_ignored: false,
        gemini_base_url: "https://generativelanguage.googleapis.com".into(),
    };
    let manager = SessionManager::new(config);
    let headers = HeaderMap::new();

    manager
        .apply_events(
            &headers,
            vec![
                NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: "cleanup".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SessionStart".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "cleanup".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "parent".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "cleanup".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "child".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::AgentEnded(SessionEvent {
                    session_id: "cleanup".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SessionEnd".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    assert!(manager.inner.lock().await.is_empty());
}

#[tokio::test]
async fn llm_lifecycle_starts_implicit_gateway_session() {
    let config = GatewayConfig {
        system_settings: Default::default(),
        insecure_http_model_hosts: Default::default(),
        response_timeout_secs: 0,
        bind: "127.0.0.1:0".parse().unwrap(),
        openai_base_url: "http://127.0.0.1".into(),
        openai_auth_header: None,
        openai_api_key: None,
        openai_api_key_helper: None,
        anthropic_base_url: "http://127.0.0.1".into(),
        anthropic_auth_header: None,
        anthropic_api_key: None,
        anthropic_api_key_helper: None,
        chatgpt_codex_base_url: None,
        metadata: None,
        plugin_config: None,
        max_hook_payload_bytes: crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
        launched_agent: None,
        max_passthrough_body_bytes: crate::configuration::DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        openai_oidc: None,
        anthropic_oidc: None,
        openai_oidc_ignored: false,
        anthropic_oidc_ignored: false,
        gemini_base_url: "https://generativelanguage.googleapis.com".into(),
    };
    let manager = SessionManager::new(config);
    let active = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("llm-session".into()),
                provider: "openai.responses".into(),
                model_name: Some("gpt-test".into()),
                subagent_id: None,
                conversation_id: None,
                generation_id: None,
                request_id: None,
                request: LlmRequest {
                    headers: Map::new(),
                    content: json!({ "model": "gpt-test", "input": "hello" }),
                },
                streaming: true,
                metadata: json!({ "gateway_path": "/v1/responses" }),
            },
        )
        .await
        .unwrap();
    manager
        .end_llm(
            active,
            json!({ "output_text": "hello" }),
            json!({ "http_status": 200 }),
        )
        .await
        .unwrap();

    let sessions = manager.inner.lock().await;
    assert!(sessions.contains_key("llm-session"));
}

#[tokio::test]
async fn claude_unclassified_short_request_preserves_distinct_late_prompt_evidence() {
    let subscriber_name = "cli-claude-startup-probe-turn-test";
    let _ = deregister_subscriber(subscriber_name);
    let captured_turn_starts = Arc::new(StdMutex::new(Vec::<Value>::new()));
    let captured = captured_turn_starts.clone();
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            if event.name() == "prompt_submitted"
                && event.data() == Some(&json!({ "prompt": "list contents of this dir" }))
            {
                captured.lock().unwrap().push(json!({
                    "kind": "prompt_mark",
                    "data": event.data().cloned(),
                }));
                return;
            }
            if event.name() == "claude-code-turn"
                && event
                    .metadata()
                    .and_then(|metadata| metadata.get("session_id"))
                    .and_then(Value::as_str)
                    == Some("claude-probe")
            {
                captured.lock().unwrap().push(json!({
                    "kind": if event.scope_category() == Some(ScopeCategory::Start) { "turn_start" } else { "turn_end" },
                    "input": event.input().cloned().unwrap_or(Value::Null),
                    "metadata": event.metadata().cloned().unwrap_or(Value::Null)
                }));
            }
        }),
    )
    .unwrap();

    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(session_event(
                "claude-probe",
                "SessionStart",
            ))],
        )
        .await
        .unwrap();

    let prep = manager
        .prepare_gateway_call(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("claude-probe".into()),
                provider: "anthropic.messages".into(),
                model_name: Some("claude-opus-4-8[1m]".into()),
                request: LlmRequest {
                    headers: Map::from_iter([(
                        "x-claude-code-session-id".to_string(),
                        json!("claude-probe"),
                    )]),
                    content: json!({
                        "model": "claude-opus-4-8[1m]",
                        "max_tokens": 1,
                        "messages": [
                            {
                                "role": "user",
                                "content": "test"
                            }
                        ]
                    }),
                },
                ..llm_start()
            },
        )
        .await
        .unwrap();
    assert!(prep.parent.is_some());
    assert!(prep.record_task_response);
    assert_eq!(prep.metadata["claude_code_request_class"], "unknown");
    manager
        .finish_gateway_call(&prep.context, prep.session_finish)
        .await;

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::PromptSubmitted(SessionEvent {
                session_id: "claude-probe".into(),
                agent_kind: AgentKind::ClaudeCode,
                event_name: "UserPromptSubmit".into(),
                payload: json!({ "prompt": "list contents of this dir" }),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();

    {
        let sessions = manager.inner.lock().await;
        let session = sessions.get("claude-probe").expect("session retained");
        assert!(
            session.root_turn.handle().is_some(),
            "the late prompt must retain the gateway-created turn"
        );
    }

    manager.close_all("test_shutdown").await.unwrap();
    flush_subscribers().unwrap();
    let events = captured_turn_starts.lock().unwrap().clone();
    let starts = events
        .iter()
        .filter(|event| event["kind"] == "turn_start")
        .collect::<Vec<_>>();
    assert_eq!(
        starts.len(),
        1,
        "late prompt must not duplicate the container"
    );
    assert_eq!(
        starts[0]["input"],
        json!({ "prompt": "test" }),
        "opening input remains the request-derived structural evidence"
    );
    assert_eq!(starts[0]["metadata"]["turn_index"], json!(1));
    assert_eq!(starts[0]["metadata"]["turn_source"], "gateway_request");
    let marks = events
        .iter()
        .filter(|event| event["kind"] == "prompt_mark")
        .collect::<Vec<_>>();
    assert_eq!(marks.len(), 1);
    assert_eq!(marks[0]["data"]["prompt"], "list contents of this dir");
    let ends = events
        .iter()
        .filter(|event| event["kind"] == "turn_end")
        .collect::<Vec<_>>();
    assert_eq!(ends.len(), 1);
    assert_eq!(ends[0]["metadata"]["turn_prompt_observed"], true);

    deregister_subscriber(subscriber_name).unwrap();
}

#[tokio::test]
async fn claude_unclassified_short_request_keeps_ordinary_idle_cleanup() {
    let manager = SessionManager::new(session_test_config());
    let prep = manager
        .prepare_gateway_call(&HeaderMap::new(), claude_startup_probe_start("probe-only"))
        .await
        .unwrap();

    assert!(prep.record_task_response);
    assert_eq!(prep.session_finish, GatewaySessionFinish::Retain);
    assert_eq!(prep.metadata["claude_code_request_class"], "unknown");
    assert!(manager.inner.lock().await.contains_key("probe-only"));

    manager
        .finish_gateway_call(&prep.context, prep.session_finish)
        .await;
    assert!(manager.inner.lock().await.contains_key("probe-only"));
    assert_eq!(
        manager
            .close_idle_sessions_at(Instant::now(), Duration::ZERO, "idle_timeout")
            .await
            .unwrap(),
        1
    );
    assert!(!manager.inner.lock().await.contains_key("probe-only"));

    let next = manager
        .prepare_gateway_call(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: None,
                ..llm_start()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        next.session_id, "gateway-gateway",
        "probe-only sessions must not become the single-active fallback"
    );
    manager
        .finish_gateway_call(&next.context, next.session_finish)
        .await;
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn claude_direct_gateway_request_seeds_turn_input_before_prompt_hook() {
    let subscriber_name = "cli-claude-direct-gateway-turn-input-test";
    let _ = deregister_subscriber(subscriber_name);
    let captured_events = Arc::new(StdMutex::new(Vec::<Value>::new()));
    let captured = captured_events.clone();
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            let event_session_id = event
                .metadata()
                .and_then(|metadata| metadata.get("session_id"))
                .and_then(Value::as_str);
            if event_session_id != Some("claude-direct-race") {
                return;
            }
            if event.name() == "prompt_submitted"
                && event.data().cloned().unwrap_or(Value::Null)
                    == json!({ "prompt": "inspect direct mode" })
            {
                captured.lock().unwrap().push(json!({
                    "kind": "prompt_mark",
                    "data": event.data().cloned().unwrap_or(Value::Null),
                    "metadata": event.metadata().cloned().unwrap_or(Value::Null)
                }));
                return;
            }
            if event.scope_category() == Some(ScopeCategory::Start)
                && event.name() == "claude-code-turn"
            {
                captured.lock().unwrap().push(json!({
                    "kind": "turn_start",
                    "input": event.input().cloned().unwrap_or(Value::Null),
                    "metadata": event.metadata().cloned().unwrap_or(Value::Null)
                }));
            }
        }),
    )
    .unwrap();

    let manager = SessionManager::new(session_test_config());
    let prep = manager
        .prepare_gateway_call(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("claude-direct-race".into()),
                provider: "anthropic.messages".into(),
                model_name: Some("claude-sonnet-4-5".into()),
                request: LlmRequest {
                    headers: Map::new(),
                    content: json!({
                        "model": "claude-sonnet-4-5",
                        "messages": [
                            {
                                "role": "user",
                                "content": "inspect direct mode"
                            }
                        ]
                    }),
                },
                metadata: json!({ "gateway_path": "/v1/messages" }),
                ..llm_start()
            },
        )
        .await
        .unwrap();
    assert!(prep.record_task_response);
    manager
        .finish_gateway_call(&prep.context, prep.session_finish)
        .await;

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::PromptSubmitted(SessionEvent {
                session_id: "claude-direct-race".into(),
                agent_kind: AgentKind::ClaudeCode,
                event_name: "UserPromptSubmit".into(),
                payload: json!({ "prompt": "inspect direct mode" }),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();

    flush_subscribers().unwrap();
    let events = captured_events.lock().unwrap().clone();
    let turn_starts = events
        .iter()
        .filter(|event| event["kind"] == json!("turn_start"))
        .collect::<Vec<_>>();
    assert_eq!(
        turn_starts.len(),
        1,
        "later UserPromptSubmit must not create a duplicate turn: {events:#?}"
    );
    assert_eq!(
        turn_starts[0]["input"],
        json!({ "prompt": "inspect direct mode" })
    );
    assert_eq!(
        turn_starts[0]["metadata"]["turn_source"],
        json!("gateway_request")
    );
    assert!(events.iter().any(|event| {
        event["kind"] == json!("prompt_mark")
            && event["data"] == json!({ "prompt": "inspect direct mode" })
    }));

    deregister_subscriber(subscriber_name).unwrap();
}

#[tokio::test]
async fn claude_notifications_preserve_marks_without_opening_turns() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let session_id = "claude-notification-boundaries";
    let subscriber_name = "cli-claude-notification-boundaries-test";
    let marks = Arc::new(StdMutex::new(Vec::<Event>::new()));
    let captured = marks.clone();
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            if event.name() == "notification"
                && event
                    .data()
                    .and_then(|data| data.get("notification_session"))
                    == Some(&json!("claude-notification-boundaries"))
            {
                captured.lock().unwrap().push(event.clone());
            }
        }),
    )
    .unwrap();
    let manager = SessionManager::new(session_test_config());
    let notification = |label: &str, subagent_id: Option<&str>| {
        NormalizedEvent::Notification(SessionEvent {
            session_id: session_id.into(),
            agent_kind: AgentKind::ClaudeCode,
            event_name: "Notification".into(),
            payload: json!({ "notification_session": session_id, "message": label }),
            metadata: json!({ "subagent_id": subagent_id }),
        })
    };
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![notification("before-session", None)],
        )
        .await
        .unwrap();
    assert!(
        manager.inner.lock().await.is_empty(),
        "a notification must not create active session work"
    );

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event(session_id, "SessionStart")),
                notification("before-prompt", None),
            ],
        )
        .await
        .unwrap();
    {
        let sessions = manager.inner.lock().await;
        let session = &sessions[session_id];
        assert!(session.root_turn.handle().is_none());
        assert_eq!(session.turn_index, 0);
        assert!(!session.blocks_plugin_idle_shutdown());
    }
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::PromptSubmitted(session_event(
                session_id,
                "UserPromptSubmit",
            ))],
        )
        .await
        .unwrap();
    let turn_uuid = manager.inner.lock().await[session_id]
        .root_turn
        .handle()
        .unwrap()
        .uuid;
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: session_id.into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker".into(),
                    payload: json!({ "agent_type": "Explore" }),
                    metadata: json!({}),
                }),
                notification("root-with-child", None),
                notification("owned-child", Some("worker")),
            ],
        )
        .await
        .unwrap();
    let child_uuid = manager.inner.lock().await[session_id].subagents["worker"]
        .scope_handle
        .uuid;
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::SubagentEnded(SubagentEvent {
                    session_id: session_id.into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStop".into(),
                    subagent_id: "worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::TurnEnded(session_event(session_id, "Stop")),
                notification("after-turn", None),
            ],
        )
        .await
        .unwrap();
    assert!(
        manager.inner.lock().await[session_id]
            .root_turn
            .handle()
            .is_none()
    );
    assert_eq!(manager.inner.lock().await[session_id].turn_index, 1);
    flush_subscribers().unwrap();
    {
        let captured = marks.lock().unwrap();
        assert_eq!(captured.len(), 5);
        assert_eq!(captured[2].parent_uuid(), Some(turn_uuid));
        assert_eq!(captured[3].parent_uuid(), Some(child_uuid));
        for (event, label) in captured.iter().zip([
            "before-session",
            "before-prompt",
            "root-with-child",
            "owned-child",
            "after-turn",
        ]) {
            assert_eq!(
                event.data(),
                Some(&json!({ "notification_session": session_id, "message": label }))
            );
            assert_eq!(event.metadata().unwrap()["session_id"], json!(session_id));
            assert_eq!(
                event.metadata().unwrap()["agent_kind"],
                json!("claude-code")
            );
            assert!(event.metadata().unwrap().get("start_observed").is_none());
        }
    }
    manager.close_all("test_shutdown").await.unwrap();
    deregister_subscriber(subscriber_name).unwrap();
}

#[tokio::test]
async fn claude_orphan_subagent_stop_after_closed_turn_does_not_open_null_turn() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let atif_dir = temp.path().join("atif");
    install_test_atif_plugin(&atif_dir).await;
    let subscriber_name = "cli-claude-orphan-subagent-stop-no-null-turn-test";
    let _ = deregister_subscriber(subscriber_name);
    let captured_events = Arc::new(StdMutex::new(Vec::<Value>::new()));
    let captured = captured_events.clone();
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            let event_session_id = event
                .metadata()
                .and_then(|metadata| metadata.get("session_id"))
                .and_then(Value::as_str);
            if event_session_id != Some("claude-orphan-stop") {
                return;
            }
            if event.name() == "claude-code-turn" {
                captured.lock().unwrap().push(json!({
                    "kind": "turn",
                    "scope_category": event.scope_category(),
                    "input": event.input().cloned().unwrap_or(Value::Null),
                    "output": event.output().cloned().unwrap_or(Value::Null),
                    "metadata": event.metadata().cloned().unwrap_or(Value::Null)
                }));
            } else if event.name() == "subagent_end_without_start" {
                captured.lock().unwrap().push(json!({
                    "kind": "orphan_mark",
                    "data": event.data().cloned().unwrap_or(Value::Null),
                    "metadata": event.metadata().cloned().unwrap_or(Value::Null)
                }));
            }
        }),
    )
    .unwrap();

    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event("claude-orphan-stop", "SessionStart")),
                NormalizedEvent::PromptSubmitted(SessionEvent {
                    session_id: "claude-orphan-stop".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "UserPromptSubmit".into(),
                    payload: json!({ "prompt": "thanks!" }),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();
    let active_llm = manager
        .start_llm(
            &HeaderMap::new(),
            llm_start_with_messages_task("claude-orphan-stop", "thanks!"),
        )
        .await
        .unwrap();
    manager
        .end_llm(
            active_llm,
            json!({
                "id": "msg_thanks",
                "type": "message",
                "role": "assistant",
                "model": "claude-test",
                "content": [
                    {
                        "type": "text",
                        "text": "You're welcome!"
                    }
                ],
                "stop_reason": "end_turn",
                "usage": {
                    "input_tokens": 2,
                    "output_tokens": 4
                }
            }),
            json!({}),
        )
        .await
        .unwrap();
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::TurnEnded(SessionEvent {
                    session_id: "claude-orphan-stop".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "Stop".into(),
                    payload: json!({ "content": "You're welcome!" }),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentEnded(SubagentEvent {
                    session_id: "claude-orphan-stop".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStop".into(),
                    subagent_id: "missing-worker".into(),
                    payload: json!({
                        "hook_event_name": "SubagentStop",
                        "last_assistant_message": "add the event logs to .gitignore"
                    }),
                    metadata: json!({
                        "hook_event_name": "SubagentStop",
                        "agent_id": "missing-worker"
                    }),
                }),
            ],
        )
        .await
        .unwrap();

    let closed = manager
        .close_idle_sessions_at(
            Instant::now() + AGENT_IDLE_TIMEOUT + Duration::from_secs(1),
            AGENT_IDLE_TIMEOUT,
            "idle_timeout",
        )
        .await
        .unwrap();

    flush_subscribers().unwrap();
    test_close_plugin_host().unwrap();
    let events = captured_events.lock().unwrap().clone();
    let turn_starts: Vec<_> = events
        .iter()
        .filter(|event| {
            event["kind"] == json!("turn") && event["scope_category"] == json!(ScopeCategory::Start)
        })
        .collect();
    let idle_turn_closes: Vec<_> = events
        .iter()
        .filter(|event| {
            event["kind"] == json!("turn")
                && event["scope_category"] == json!(ScopeCategory::End)
                && event["output"]["status"] == json!("idle_timeout")
        })
        .collect();

    assert_eq!(closed, 0, "orphan SubagentStop must not open an idle turn");
    assert_eq!(
        turn_starts.len(),
        1,
        "orphan SubagentStop must not create a second Claude turn: {events:#?}"
    );
    assert_eq!(turn_starts[0]["input"], json!({ "prompt": "thanks!" }));
    assert_eq!(
        idle_turn_closes.len(),
        0,
        "orphan SubagentStop must not create a turn later closed by idle timeout: {events:#?}"
    );
    let marks: Vec<_> = events
        .iter()
        .filter(|event| event["kind"] == "orphan_mark")
        .collect();
    assert_eq!(marks.len(), 1);
    assert_eq!(marks[0]["metadata"]["start_observed"], false);

    let atif = read_atif_for_session(&atif_dir, "claude-orphan-stop");
    assert_eq!(atif["steps"].as_array().unwrap().len(), 2);
    assert!(
        !serde_json::to_string(&atif)
            .unwrap()
            .contains("subagent_end_without_start"),
        "ATIF should not include uncorrelatable Claude orphan stop diagnostics: {}",
        serde_json::to_string_pretty(&atif).unwrap()
    );

    deregister_subscriber(subscriber_name).unwrap();
}

#[tokio::test]
async fn claude_internal_agent_stops_keep_unclassified_marks() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let subscriber_name = "cli-claude-internal-agent-stop-test";
    let _ = deregister_subscriber(subscriber_name);
    let captured_marks = Arc::new(StdMutex::new(Vec::<Value>::new()));
    let captured = captured_marks.clone();
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            let metadata = event.metadata().cloned().unwrap_or(Value::Null);
            if matches!(
                metadata.get("session_id").and_then(Value::as_str),
                Some("claude-untyped-stop" | "claude-named-stop")
            ) && matches!(
                event.name(),
                "subagent_end_without_start" | "claude_agent_stop_unclassified"
            ) {
                captured.lock().unwrap().push(json!({
                    "name": event.name(),
                    "metadata": metadata,
                    "data": event.data().cloned().unwrap_or(Value::Null)
                }));
            }
        }),
    )
    .unwrap();

    let stop = |session_id: &str, id: &str, agent_type: &str, last_message: Option<&str>| {
        NormalizedEvent::SubagentEnded(SubagentEvent {
            session_id: session_id.into(),
            agent_kind: AgentKind::ClaudeCode,
            event_name: "SubagentStop".into(),
            subagent_id: id.into(),
            payload: json!({
                "hook_event_name": "SubagentStop",
                "agent_id": id,
                "agent_type": agent_type,
                "agent_transcript_path": format!("agent-{id}.jsonl"),
                "last_assistant_message": last_message
            }),
            metadata: json!({ "agent_id": id, "agent_type": agent_type }),
        })
    };

    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event("claude-untyped-stop", "SessionStart")),
                NormalizedEvent::PromptSubmitted(SessionEvent {
                    session_id: "claude-untyped-stop".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "UserPromptSubmit".into(),
                    payload: json!({ "prompt": "inspect a subagent" }),
                    metadata: json!({}),
                }),
                stop(
                    "claude-untyped-stop",
                    "internal-fork",
                    "",
                    Some("suggest next prompt"),
                ),
                stop(
                    "claude-untyped-stop",
                    "missing-worker",
                    "general-purpose",
                    Some("finished task"),
                ),
                stop("claude-untyped-stop", "internal-no-message", "", None),
                NormalizedEvent::TurnEnded(SessionEvent {
                    session_id: "claude-untyped-stop".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "Stop".into(),
                    payload: json!({ "last_assistant_message": "done" }),
                    metadata: json!({}),
                }),
                NormalizedEvent::AgentEnded(session_event("claude-untyped-stop", "SessionEnd")),
            ],
        )
        .await
        .unwrap();
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: "claude-named-stop".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SessionStart".into(),
                    payload: json!({ "agent_type": "reviewer" }),
                    metadata: json!({ "agent_type": "reviewer" }),
                }),
                NormalizedEvent::PromptSubmitted(SessionEvent {
                    session_id: "claude-named-stop".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "UserPromptSubmit".into(),
                    payload: json!({ "prompt": "inspect a subagent" }),
                    metadata: json!({}),
                }),
                stop(
                    "claude-named-stop",
                    "internal-named",
                    "reviewer",
                    Some("suggestion"),
                ),
                stop(
                    "claude-named-stop",
                    "missing-explore",
                    "Explore",
                    Some("finished task"),
                ),
                NormalizedEvent::TurnEnded(SessionEvent {
                    session_id: "claude-named-stop".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "Stop".into(),
                    payload: json!({ "last_assistant_message": "done" }),
                    metadata: json!({}),
                }),
                NormalizedEvent::AgentEnded(session_event("claude-named-stop", "SessionEnd")),
            ],
        )
        .await
        .unwrap();

    flush_subscribers().unwrap();
    let marks = captured_marks.lock().unwrap().clone();
    let summaries = marks
        .iter()
        .map(|mark| json!([mark["metadata"]["subagent_id"], mark["name"]]))
        .collect::<Vec<_>>();
    assert_eq!(
        summaries,
        vec![
            json!(["internal-fork", "claude_agent_stop_unclassified"]),
            json!(["missing-worker", "subagent_end_without_start"]),
            json!(["internal-no-message", "claude_agent_stop_unclassified"]),
            json!(["internal-named", "claude_agent_stop_unclassified"]),
            json!(["missing-explore", "subagent_end_without_start"]),
        ]
    );
    assert_eq!(
        marks[0]["data"],
        json!({
            "hook_event_name": "SubagentStop",
            "agent_id": "internal-fork",
            "agent_type": "",
            "agent_transcript_path": "agent-internal-fork.jsonl",
            "last_assistant_message": "suggest next prompt"
        })
    );
    assert_eq!(marks[0]["metadata"]["start_observed"], false);
    assert_eq!(marks[0]["metadata"]["agent_type_matches_session"], true);
    assert_eq!(marks[3]["data"]["agent_type"], "reviewer");
    deregister_subscriber(subscriber_name).unwrap();
}

#[tokio::test]
async fn llm_lifecycle_uses_single_active_hook_session_when_header_is_missing() {
    let config = GatewayConfig {
        system_settings: Default::default(),
        insecure_http_model_hosts: Default::default(),
        response_timeout_secs: 0,
        bind: "127.0.0.1:0".parse().unwrap(),
        openai_base_url: "http://127.0.0.1".into(),
        openai_auth_header: None,
        openai_api_key: None,
        openai_api_key_helper: None,
        anthropic_base_url: "http://127.0.0.1".into(),
        anthropic_auth_header: None,
        anthropic_api_key: None,
        anthropic_api_key_helper: None,
        chatgpt_codex_base_url: None,
        metadata: None,
        plugin_config: None,
        max_hook_payload_bytes: crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
        launched_agent: None,
        max_passthrough_body_bytes: crate::configuration::DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        openai_oidc: None,
        anthropic_oidc: None,
        openai_oidc_ignored: false,
        anthropic_oidc_ignored: false,
        gemini_base_url: "https://generativelanguage.googleapis.com".into(),
    };
    let manager = SessionManager::new(config);
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(SessionEvent {
                session_id: "hook-session".into(),
                agent_kind: AgentKind::Codex,
                event_name: "sessionStart".into(),
                payload: json!({}),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();

    let active = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: None,
                provider: "openai.responses".into(),
                model_name: Some("gpt-test".into()),
                subagent_id: None,
                conversation_id: None,
                generation_id: None,
                request_id: None,
                request: LlmRequest {
                    headers: Map::new(),
                    content: json!({ "model": "gpt-test", "input": "hello" }),
                },
                streaming: false,
                metadata: json!({ "gateway_path": "/v1/responses" }),
            },
        )
        .await
        .unwrap();
    manager
        .end_llm(active, json!({ "output_text": "hello" }), json!({}))
        .await
        .unwrap();

    let sessions = manager.inner.lock().await;
    assert!(sessions.contains_key("hook-session"));
    assert!(!sessions.contains_key("gateway-gateway"));
}

#[tokio::test]
async fn unidentified_concurrent_gateway_calls_use_isolated_ephemeral_sessions() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            ["gateway-a", "gateway-b"]
                .into_iter()
                .map(|session_id| {
                    NormalizedEvent::AgentStarted(SessionEvent {
                        session_id: session_id.into(),
                        agent_kind: AgentKind::Gateway,
                        event_name: "on_session_start".into(),
                        payload: json!({}),
                        metadata: json!({}),
                    })
                })
                .collect(),
        )
        .await
        .unwrap();

    let first = manager
        .prepare_gateway_call(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: None,
                ..llm_start()
            },
        )
        .await
        .unwrap();
    let second = manager
        .prepare_gateway_call(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: None,
                ..llm_start()
            },
        )
        .await
        .unwrap();

    assert_eq!(first.session_finish, GatewaySessionFinish::Close);
    assert_eq!(second.session_finish, GatewaySessionFinish::Close);
    assert_ne!(first.session_id, second.session_id);
    assert!(first.session_id.starts_with("gateway-isolated-"));
    assert!(second.session_id.starts_with("gateway-isolated-"));

    manager
        .finish_gateway_call(&first.context, first.session_finish)
        .await;
    {
        let sessions = manager.inner.lock().await;
        assert!(!sessions.contains_key(&first.session_id));
        assert!(sessions.contains_key(&second.session_id));
        assert!(sessions.contains_key("gateway-a"));
        assert!(sessions.contains_key("gateway-b"));
    }

    manager
        .finish_gateway_call(&second.context, second.session_finish)
        .await;
    assert!(!manager.has_open_sessions().await);
    let sessions = manager.inner.lock().await;
    assert!(!sessions.contains_key(&second.session_id));
    assert!(sessions.contains_key("gateway-a"));
    assert!(sessions.contains_key("gateway-b"));
}

#[tokio::test]
async fn single_pending_llm_hint_claims_next_gateway_llm() {
    let config = GatewayConfig {
        system_settings: Default::default(),
        insecure_http_model_hosts: Default::default(),
        response_timeout_secs: 0,
        bind: "127.0.0.1:0".parse().unwrap(),
        openai_base_url: "http://127.0.0.1".into(),
        openai_auth_header: None,
        openai_api_key: None,
        openai_api_key_helper: None,
        anthropic_base_url: "http://127.0.0.1".into(),
        anthropic_auth_header: None,
        anthropic_api_key: None,
        anthropic_api_key_helper: None,
        chatgpt_codex_base_url: None,
        metadata: None,
        plugin_config: None,
        max_hook_payload_bytes: crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
        launched_agent: None,
        max_passthrough_body_bytes: crate::configuration::DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        openai_oidc: None,
        anthropic_oidc: None,
        openai_oidc_ignored: false,
        anthropic_oidc_ignored: false,
        gemini_base_url: "https://generativelanguage.googleapis.com".into(),
    };
    let manager = SessionManager::new(config);
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: "hint-session".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SessionStart".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "hint-session".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker-1".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::LlmHint(LlmHintEvent {
                    session_id: "hint-session".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "UserPromptSubmit".into(),
                    subagent_id: Some("worker-1".into()),
                    agent_id: None,
                    agent_type: Some("Explore".into()),
                    conversation_id: Some("conv-1".into()),
                    generation_id: None,
                    request_id: None,
                    model: Some("gpt-test".into()),
                    payload: json!({ "prompt": "hello" }),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let subagent_uuid = {
        let sessions = manager.inner.lock().await;
        sessions
            .get("hint-session")
            .unwrap()
            .subagents
            .get("worker-1")
            .unwrap()
            .scope_handle
            .uuid
    };
    let active = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("hint-session".into()),
                provider: "openai.responses".into(),
                model_name: Some("gpt-test".into()),
                subagent_id: None,
                conversation_id: None,
                generation_id: None,
                request_id: None,
                request: LlmRequest {
                    headers: Map::new(),
                    content: json!({ "model": "gpt-test", "input": "hello" }),
                },
                streaming: false,
                metadata: json!({}),
            },
        )
        .await
        .unwrap();

    assert_eq!(active.handle.parent_uuid, Some(subagent_uuid));
    assert_eq!(
        active.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
        json!("single_hint")
    );
    assert_eq!(
        active.handle.metadata.as_ref().unwrap()["llm_correlation_subagent_id"],
        json!("worker-1")
    );
    manager
        .end_llm(active, json!({ "output_text": "hello" }), json!({}))
        .await
        .unwrap();
}

#[tokio::test]
async fn multiple_llm_hints_resolve_by_generation_id() {
    let config = GatewayConfig {
        system_settings: Default::default(),
        insecure_http_model_hosts: Default::default(),
        response_timeout_secs: 0,
        bind: "127.0.0.1:0".parse().unwrap(),
        openai_base_url: "http://127.0.0.1".into(),
        openai_auth_header: None,
        openai_api_key: None,
        openai_api_key_helper: None,
        anthropic_base_url: "http://127.0.0.1".into(),
        anthropic_auth_header: None,
        anthropic_api_key: None,
        anthropic_api_key_helper: None,
        chatgpt_codex_base_url: None,
        metadata: None,
        plugin_config: None,
        max_hook_payload_bytes: crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
        launched_agent: None,
        max_passthrough_body_bytes: crate::configuration::DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        openai_oidc: None,
        anthropic_oidc: None,
        openai_oidc_ignored: false,
        anthropic_oidc_ignored: false,
        gemini_base_url: "https://generativelanguage.googleapis.com".into(),
    };
    let manager = SessionManager::new(config);
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: "multi-session".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "sessionStart".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "multi-session".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "subagentStart".into(),
                    subagent_id: "worker-1".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "multi-session".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "subagentStart".into(),
                    subagent_id: "worker-2".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::LlmHint(LlmHintEvent {
                    session_id: "multi-session".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "afterAgentThought".into(),
                    subagent_id: Some("worker-1".into()),
                    agent_id: None,
                    agent_type: None,
                    conversation_id: Some("conv-1".into()),
                    generation_id: Some("gen-1".into()),
                    request_id: None,
                    model: Some("gpt-test".into()),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::LlmHint(LlmHintEvent {
                    session_id: "multi-session".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "afterAgentThought".into(),
                    subagent_id: Some("worker-2".into()),
                    agent_id: None,
                    agent_type: None,
                    conversation_id: Some("conv-1".into()),
                    generation_id: Some("gen-2".into()),
                    request_id: None,
                    model: Some("gpt-test".into()),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let worker_2_uuid = {
        let sessions = manager.inner.lock().await;
        sessions
            .get("multi-session")
            .unwrap()
            .subagents
            .get("worker-2")
            .unwrap()
            .scope_handle
            .uuid
    };
    let request = llm_start_with_responses_task(
        "multi-session",
        "Inspect the repository and explain the important session ownership boundaries.",
    );
    manager
        .inner
        .lock()
        .await
        .get_mut("multi-session")
        .unwrap()
        .record_llm_request_affinity(&request.provider, &request.request, Some("worker-1"));
    let active = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("multi-session".into()),
                provider: "openai.responses".into(),
                model_name: Some("gpt-test".into()),
                subagent_id: None,
                conversation_id: Some("conv-1".into()),
                generation_id: Some("gen-2".into()),
                request_id: None,
                request: request.request,
                streaming: false,
                metadata: json!({}),
            },
        )
        .await
        .unwrap();

    assert_eq!(active.handle.parent_uuid, Some(worker_2_uuid));
    assert_eq!(
        active.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
        json!("matched_hint")
    );
    let affinity_key = alignment::request_affinity_key(
        "openai.responses",
        &llm_start_with_responses_task(
            "multi-session",
            "Inspect the repository and explain the important session ownership boundaries.",
        )
        .request,
    )
    .unwrap();
    assert_eq!(
        manager.inner.lock().await["multi-session"]
            .correlation
            .llm_request_affinity
            .get(&affinity_key),
        Some(&None),
        "conflicting high-confidence ownership makes the learned affinity ambiguous"
    );
    manager
        .end_llm(active, json!({ "output_text": "hello" }), json!({}))
        .await
        .unwrap();
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn ambiguous_llm_hints_fall_back_to_agent_scope() {
    let config = GatewayConfig {
        system_settings: Default::default(),
        insecure_http_model_hosts: Default::default(),
        response_timeout_secs: 0,
        bind: "127.0.0.1:0".parse().unwrap(),
        openai_base_url: "http://127.0.0.1".into(),
        openai_auth_header: None,
        openai_api_key: None,
        openai_api_key_helper: None,
        anthropic_base_url: "http://127.0.0.1".into(),
        anthropic_auth_header: None,
        anthropic_api_key: None,
        anthropic_api_key_helper: None,
        chatgpt_codex_base_url: None,
        metadata: None,
        plugin_config: None,
        max_hook_payload_bytes: crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
        launched_agent: None,
        max_passthrough_body_bytes: crate::configuration::DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        openai_oidc: None,
        anthropic_oidc: None,
        openai_oidc_ignored: false,
        anthropic_oidc_ignored: false,
        gemini_base_url: "https://generativelanguage.googleapis.com".into(),
    };
    let manager = SessionManager::new(config);
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: "ambiguous-session".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "sessionStart".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::LlmHint(LlmHintEvent {
                    session_id: "ambiguous-session".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "afterAgentThought".into(),
                    subagent_id: None,
                    agent_id: None,
                    agent_type: None,
                    conversation_id: Some("conv-1".into()),
                    generation_id: None,
                    request_id: None,
                    model: Some("gpt-test".into()),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::LlmHint(LlmHintEvent {
                    session_id: "ambiguous-session".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "afterAgentResponse".into(),
                    subagent_id: None,
                    agent_id: None,
                    agent_type: None,
                    conversation_id: Some("conv-1".into()),
                    generation_id: None,
                    request_id: None,
                    model: Some("gpt-test".into()),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let turn_uuid = {
        let sessions = manager.inner.lock().await;
        active_turn_uuid(sessions.get("ambiguous-session").unwrap())
    };
    let active = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("ambiguous-session".into()),
                provider: "openai.responses".into(),
                model_name: Some("gpt-test".into()),
                subagent_id: None,
                conversation_id: Some("conv-1".into()),
                generation_id: None,
                request_id: None,
                request: LlmRequest {
                    headers: Map::new(),
                    content: json!({ "model": "gpt-test", "input": "hello" }),
                },
                streaming: false,
                metadata: json!({}),
            },
        )
        .await
        .unwrap();

    assert_eq!(active.handle.parent_uuid, Some(turn_uuid));
    assert_eq!(
        active.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
        json!("ambiguous_fallback")
    );
    manager
        .end_llm(active, json!({ "output_text": "hello" }), json!({}))
        .await
        .unwrap();
}

#[tokio::test]
async fn unhinted_llm_after_consumed_hint_uses_sole_subagent() {
    let config = GatewayConfig {
        system_settings: Default::default(),
        insecure_http_model_hosts: Default::default(),
        response_timeout_secs: 0,
        bind: "127.0.0.1:0".parse().unwrap(),
        openai_base_url: "http://127.0.0.1".into(),
        openai_auth_header: None,
        openai_api_key: None,
        openai_api_key_helper: None,
        anthropic_base_url: "http://127.0.0.1".into(),
        anthropic_auth_header: None,
        anthropic_api_key: None,
        anthropic_api_key_helper: None,
        chatgpt_codex_base_url: None,
        metadata: None,
        plugin_config: None,
        max_hook_payload_bytes: crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
        launched_agent: None,
        max_passthrough_body_bytes: crate::configuration::DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        openai_oidc: None,
        anthropic_oidc: None,
        openai_oidc_ignored: false,
        anthropic_oidc_ignored: false,
        gemini_base_url: "https://generativelanguage.googleapis.com".into(),
    };
    let manager = SessionManager::new(config);
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: "sole-after-hint".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SessionStart".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "sole-after-hint".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker-1".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::LlmHint(LlmHintEvent {
                    session_id: "sole-after-hint".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "UserPromptSubmit".into(),
                    subagent_id: Some("worker-1".into()),
                    agent_id: None,
                    agent_type: None,
                    conversation_id: Some("conv-1".into()),
                    generation_id: None,
                    request_id: None,
                    model: Some("gpt-test".into()),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let first = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("sole-after-hint".into()),
                provider: "openai.responses".into(),
                model_name: Some("gpt-test".into()),
                subagent_id: None,
                conversation_id: None,
                generation_id: None,
                request_id: None,
                request: LlmRequest {
                    headers: Map::new(),
                    content: json!({ "model": "gpt-test", "input": "hello" }),
                },
                streaming: false,
                metadata: json!({}),
            },
        )
        .await
        .unwrap();
    let worker_uuid = first.handle.parent_uuid;
    manager
        .end_llm(first, json!({ "output_text": "hello" }), json!({}))
        .await
        .unwrap();

    let second = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("sole-after-hint".into()),
                provider: "openai.responses".into(),
                model_name: Some("gpt-test".into()),
                subagent_id: None,
                conversation_id: None,
                generation_id: None,
                request_id: None,
                request: LlmRequest {
                    headers: Map::new(),
                    content: json!({ "model": "gpt-test", "input": "again" }),
                },
                streaming: false,
                metadata: json!({}),
            },
        )
        .await
        .unwrap();

    assert_eq!(second.handle.parent_uuid, worker_uuid);
    assert_eq!(
        second.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
        json!("active_subagent")
    );
    manager
        .end_llm(second, json!({ "output_text": "again" }), json!({}))
        .await
        .unwrap();
}

#[tokio::test]
async fn root_llm_hint_does_not_claim_calls_after_subagent_starts() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event("root-hint", "SessionStart")),
                NormalizedEvent::LlmHint(LlmHintEvent {
                    session_id: "root-hint".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "UserPromptSubmit".into(),
                    subagent_id: None,
                    agent_id: None,
                    agent_type: None,
                    conversation_id: None,
                    generation_id: None,
                    request_id: None,
                    model: Some("gpt-test".into()),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let first = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("root-hint".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        first.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
        json!("single_hint")
    );
    manager
        .end_llm(first, json!({ "output_text": "root" }), json!({}))
        .await
        .unwrap();

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::SubagentStarted(SubagentEvent {
                session_id: "root-hint".into(),
                agent_kind: AgentKind::ClaudeCode,
                event_name: "SubagentStart".into(),
                subagent_id: "worker".into(),
                payload: json!({}),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();

    let worker_uuid = {
        let sessions = manager.inner.lock().await;
        sessions
            .get("root-hint")
            .unwrap()
            .subagents
            .get("worker")
            .unwrap()
            .scope_handle
            .uuid
    };
    let second = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("root-hint".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();

    assert_eq!(second.handle.parent_uuid, Some(worker_uuid));
    assert_eq!(
        second.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
        json!("active_subagent")
    );
    manager
        .end_llm(second, json!({ "output_text": "worker" }), json!({}))
        .await
        .unwrap();
}

#[tokio::test]
async fn unhinted_llm_stays_on_turn_after_sibling_tool_call() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event("tool-owner", "SessionStart")),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "tool-owner".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker-1".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "tool-owner".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker-2".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: "tool-owner".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "PreToolUse".into(),
                    tool_call_id: "tool-1".into(),
                    tool_name: "Read".into(),
                    subagent_id: Some("worker-1".into()),
                    arguments: json!({ "file_path": "README.md" }),
                    result: Value::Null,
                    status: None,
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::ToolEnded(ToolEvent {
                    session_id: "tool-owner".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "PostToolUse".into(),
                    tool_call_id: "tool-1".into(),
                    tool_name: "Read".into(),
                    subagent_id: Some("worker-1".into()),
                    arguments: Value::Null,
                    result: json!({ "ok": true }),
                    status: Some("success".into()),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let turn_uuid = {
        let sessions = manager.inner.lock().await;
        sessions
            .get("tool-owner")
            .unwrap()
            .root_work_scope()
            .unwrap()
            .uuid
    };
    let active = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("tool-owner".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();

    assert_eq!(active.handle.parent_uuid, Some(turn_uuid));
    assert_eq!(active.owner_subagent_id, None);
    assert_eq!(
        active.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
        json!("ambiguous_fallback")
    );
    manager
        .end_llm(active, json!({ "output_text": "again" }), json!({}))
        .await
        .unwrap();
}

#[tokio::test]
async fn request_affinity_pairs_parallel_subagents_across_provider_formats() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: "parallel-affinity".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "SessionStart".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "parallel-affinity".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "SubagentStart".into(),
                    subagent_id: "python-worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "parallel-affinity".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "SubagentStart".into(),
                    subagent_id: "go-worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let python_first = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                subagent_id: Some("python-worker".into()),
                ..llm_start_with_responses_task(
                    "parallel-affinity",
                    "Very thorough analysis of the python/nemo_relay package.",
                )
            },
        )
        .await
        .unwrap();
    manager
        .end_llm(python_first, json!({ "output_text": "python" }), json!({}))
        .await
        .unwrap();

    let go_first = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                subagent_id: Some("go-worker".into()),
                ..llm_start_with_messages_task(
                    "parallel-affinity",
                    "Very thorough analysis of the go/nemo_relay binding.",
                )
            },
        )
        .await
        .unwrap();
    manager
        .end_llm(go_first, json!({ "output_text": "go" }), json!({}))
        .await
        .unwrap();

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: "parallel-affinity".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "PreToolUse".into(),
                    tool_call_id: "go-tool".into(),
                    tool_name: "Read".into(),
                    subagent_id: Some("go-worker".into()),
                    arguments: json!({ "file_path": "go/nemo_relay/nemo_relay.go" }),
                    result: Value::Null,
                    status: None,
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::ToolEnded(ToolEvent {
                    session_id: "parallel-affinity".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "PostToolUse".into(),
                    tool_call_id: "go-tool".into(),
                    tool_name: "Read".into(),
                    subagent_id: Some("go-worker".into()),
                    arguments: Value::Null,
                    result: json!({ "ok": true }),
                    status: Some("success".into()),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let python_uuid = {
        let sessions = manager.inner.lock().await;
        sessions
            .get("parallel-affinity")
            .unwrap()
            .subagents
            .get("python-worker")
            .unwrap()
            .scope_handle
            .uuid
    };
    let python_later = manager
        .start_llm(
            &HeaderMap::new(),
            llm_start_with_chat_completion_task(
                "parallel-affinity",
                "Very thorough analysis of the python/nemo_relay package.",
            ),
        )
        .await
        .unwrap();

    assert_eq!(python_later.handle.parent_uuid, Some(python_uuid));
    assert_eq!(
        python_later.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
        json!("request_affinity")
    );
    assert_eq!(
        python_later.handle.metadata.as_ref().unwrap()["llm_correlation_source"],
        json!("request_payload")
    );
}

#[tokio::test]
async fn claude_agent_tool_completion_closes_subagents_before_final_llm() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event("agent-tool-finish", "SessionStart")),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "agent-tool-finish".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker-1".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "agent-tool-finish".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker-2".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::ToolEnded(ToolEvent {
                    session_id: "agent-tool-finish".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "PostToolUse".into(),
                    tool_call_id: "agent-tool-1".into(),
                    tool_name: "Agent".into(),
                    subagent_id: None,
                    arguments: Value::Null,
                    result: json!({
                        "agentId": "worker-1",
                        "status": "completed"
                    }),
                    status: Some("completed".into()),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::ToolEnded(ToolEvent {
                    session_id: "agent-tool-finish".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "PostToolUse".into(),
                    tool_call_id: "agent-tool-2".into(),
                    tool_name: "Agent".into(),
                    subagent_id: None,
                    arguments: Value::Null,
                    result: json!({
                        "agentId": "worker-2",
                        "status": "completed"
                    }),
                    status: Some("completed".into()),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentEnded(SubagentEvent {
                    session_id: "agent-tool-finish".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStop".into(),
                    subagent_id: "worker-2".into(),
                    payload: json!({ "duplicate": true }),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let turn_uuid = {
        let sessions = manager.inner.lock().await;
        let session = sessions.get("agent-tool-finish").unwrap();
        assert!(session.subagents.is_empty());

        active_turn_uuid(session)
    };
    let final_llm = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("agent-tool-finish".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();

    assert_eq!(final_llm.handle.parent_uuid, Some(turn_uuid));
    assert_eq!(
        final_llm.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
        json!("agent_fallback")
    );
    manager
        .end_llm(final_llm, json!({ "output_text": "final" }), json!({}))
        .await
        .unwrap();
}

#[tokio::test]
async fn claude_agent_tool_async_launch_keeps_subagent_open_for_later_hooks() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event("agent-tool-async", "SessionStart")),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "agent-tool-async".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::ToolEnded(ToolEvent {
                    session_id: "agent-tool-async".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "PostToolUse".into(),
                    tool_call_id: "agent-tool".into(),
                    tool_name: "Agent".into(),
                    subagent_id: None,
                    arguments: Value::Null,
                    result: json!({
                        "agentId": "worker",
                        "status": "async_launched"
                    }),
                    status: Some("success".into()),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let worker_uuid = {
        let sessions = manager.inner.lock().await;
        let session = sessions.get("agent-tool-async").unwrap();
        session.subagents.get("worker").unwrap().scope_handle.uuid
    };

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::ToolStarted(ToolEvent {
                session_id: "agent-tool-async".into(),
                agent_kind: AgentKind::ClaudeCode,
                event_name: "PreToolUse".into(),
                tool_call_id: "worker-tool".into(),
                tool_name: "Read".into(),
                subagent_id: Some("worker".into()),
                arguments: json!({ "file_path": "README.md" }),
                result: Value::Null,
                status: None,
                payload: json!({}),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();

    let sessions = manager.inner.lock().await;
    let tool = sessions
        .get("agent-tool-async")
        .unwrap()
        .tools
        .get("worker-tool")
        .unwrap();
    assert_eq!(tool.parent_uuid, Some(worker_uuid));
    assert_eq!(
        tool.metadata.as_ref().unwrap()["tool_correlation_status"],
        json!("explicit")
    );
    assert_eq!(
        tool.metadata.as_ref().unwrap()["tool_correlation_subagent_id"],
        json!("worker")
    );
    assert_eq!(
        tool.metadata.as_ref().unwrap()["session_id"],
        json!("agent-tool-async")
    );
    assert_eq!(tool.metadata.as_ref().unwrap()["turn_id"], json!("1"));
    assert_eq!(
        tool.metadata.as_ref().unwrap()["identity_quality"],
        json!("native")
    );
}

#[tokio::test]
async fn active_tool_name_args_fallback_requires_matching_subagent_owner() {
    let manager = SessionManager::new(session_test_config());
    let session_id = "tool-owner-fallback";
    let same_args = json!({ "file_path": "README.md" });

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event(session_id, "SessionStart")),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: session_id.into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker-1".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: session_id.into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker-2".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: session_id.into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "PreToolUse".into(),
                    tool_call_id: "worker-1-pre".into(),
                    tool_name: "Read".into(),
                    subagent_id: Some("worker-1".into()),
                    arguments: same_args.clone(),
                    result: Value::Null,
                    status: None,
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: session_id.into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "PreToolUse".into(),
                    tool_call_id: "worker-2-pre".into(),
                    tool_name: "Read".into(),
                    subagent_id: Some("worker-2".into()),
                    arguments: same_args.clone(),
                    result: Value::Null,
                    status: None,
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::ToolEnded(ToolEvent {
                    session_id: session_id.into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "PostToolUse".into(),
                    tool_call_id: "provider-worker-1".into(),
                    tool_name: "Read".into(),
                    subagent_id: Some("worker-1".into()),
                    arguments: same_args,
                    result: json!({ "ok": true }),
                    status: Some("success".into()),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let sessions = manager.inner.lock().await;
    let tools = &sessions.get(session_id).unwrap().tools;
    assert!(!tools.contains_key("worker-1-pre"));
    assert!(tools.contains_key("worker-2-pre"));
    assert!(!tools.contains_key("provider-worker-1"));
}

#[tokio::test]
async fn active_tool_name_args_fallback_uses_unique_global_match_without_owner() {
    let manager = SessionManager::new(session_test_config());
    let session_id = "tool-global-fallback";
    let same_args = json!({ "file_path": "README.md" });

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event(session_id, "SessionStart")),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: session_id.into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker-1".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: session_id.into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "PreToolUse".into(),
                    tool_call_id: "worker-1-pre".into(),
                    tool_name: "Read".into(),
                    subagent_id: Some("worker-1".into()),
                    arguments: same_args.clone(),
                    result: Value::Null,
                    status: None,
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::ToolEnded(ToolEvent {
                    session_id: session_id.into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "PostToolUse".into(),
                    tool_call_id: "provider-worker-1".into(),
                    tool_name: "Read".into(),
                    subagent_id: None,
                    arguments: same_args,
                    result: json!({ "ok": true }),
                    status: Some("success".into()),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let sessions = manager.inner.lock().await;
    let tools = &sessions.get(session_id).unwrap().tools;
    assert!(tools.is_empty());
}

#[tokio::test]
async fn agent_end_closes_active_tools_and_duplicate_starts_are_ignored() {
    let manager = SessionManager::new(session_test_config());
    let headers = HeaderMap::new();

    manager
        .apply_events(
            &headers,
            vec![
                NormalizedEvent::AgentStarted(session_event("active-tool-cleanup", "SessionStart")),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "active-tool-cleanup".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "active-tool-cleanup".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker".into(),
                    payload: json!({ "duplicate": true }),
                    metadata: json!({}),
                }),
                NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: "active-tool-cleanup".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "PreToolUse".into(),
                    tool_call_id: "tool-1".into(),
                    tool_name: "Read".into(),
                    subagent_id: Some("worker".into()),
                    arguments: json!({ "file_path": "README.md" }),
                    result: Value::Null,
                    status: None,
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: "active-tool-cleanup".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "PreToolUse".into(),
                    tool_call_id: "tool-1".into(),
                    tool_name: "Read".into(),
                    subagent_id: Some("worker".into()),
                    arguments: json!({ "file_path": "README.md" }),
                    result: Value::Null,
                    status: None,
                    payload: json!({ "duplicate": true }),
                    metadata: json!({}),
                }),
                NormalizedEvent::AgentEnded(session_event("active-tool-cleanup", "SessionEnd")),
            ],
        )
        .await
        .unwrap();

    assert!(manager.inner.lock().await.is_empty());
}

#[tokio::test]
async fn gateway_shutdown_closes_codex_sessions_without_session_end_hook() {
    let manager = SessionManager::new(session_test_config());
    let headers = HeaderMap::new();

    manager
        .apply_events(
            &headers,
            vec![
                NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: "codex-no-session-end".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "SessionStart".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: "codex-no-session-end".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "PreToolUse".into(),
                    tool_call_id: "tool-1".into(),
                    tool_name: "shell".into(),
                    subagent_id: None,
                    arguments: json!({ "cmd": "pwd" }),
                    result: Value::Null,
                    status: None,
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    manager.close_all("gateway_shutdown").await.unwrap();

    assert!(manager.inner.lock().await.is_empty());
}

#[tokio::test]
async fn idle_timeout_closes_codex_session_without_session_end_hook() {
    let subscriber_name = "cli-idle-timeout-close-reason-test";
    let _ = deregister_subscriber(subscriber_name);
    let close_statuses = Arc::new(StdMutex::new(Vec::<(String, String)>::new()));
    let captured = close_statuses.clone();
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            if event.scope_category() == Some(ScopeCategory::End)
                && event
                    .metadata()
                    .and_then(|metadata| metadata.get("session_id"))
                    .and_then(Value::as_str)
                    == Some("codex-idle")
            {
                let status = event
                    .output()
                    .and_then(|output| output.get("status"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                captured
                    .lock()
                    .unwrap()
                    .push((event.name().to_string(), status));
            }
        }),
    )
    .unwrap();

    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: "codex-idle".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "SessionStart".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "codex-idle".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker".into(),
                    payload: json!({}),
                    metadata: json!({ "session_id": "codex-idle" }),
                }),
            ],
        )
        .await
        .unwrap();

    let closed = manager
        .close_idle_sessions_at(
            Instant::now() + AGENT_IDLE_TIMEOUT + Duration::from_secs(1),
            AGENT_IDLE_TIMEOUT,
            "idle_timeout",
        )
        .await
        .unwrap();

    assert_eq!(closed, 1);
    {
        let sessions = manager.inner.lock().await;
        let session = sessions.get("codex-idle").unwrap();
        assert!(session.root_turn.handle().is_none());
        assert!(session.subagents.is_empty());
    }

    flush_subscribers().unwrap();
    let statuses = close_statuses.lock().unwrap().clone();
    assert!(
        statuses.contains(&("subagent:worker".to_string(), "idle_timeout".to_string())),
        "expected idle timeout to close the child scope, got {statuses:?}"
    );
    assert!(
        statuses.contains(&("codex-turn".to_string(), "idle_timeout".to_string())),
        "expected idle timeout to close the turn scope, got {statuses:?}"
    );

    deregister_subscriber(subscriber_name).unwrap();
}

#[tokio::test]
async fn idle_timeout_keeps_recent_claude_subagent_session_open() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event("claude-recent", "SessionStart")),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "claude-recent".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "recent-worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let closed = manager
        .close_idle_sessions_at(
            Instant::now() + Duration::from_secs(5),
            AGENT_IDLE_TIMEOUT,
            "idle_timeout",
        )
        .await
        .unwrap();

    assert_eq!(closed, 0);
    let sessions = manager.inner.lock().await;
    let session = sessions.get("claude-recent").unwrap();
    assert!(session.root_turn.handle().is_some());
    assert!(session.subagents.contains_key("recent-worker"));
}

#[tokio::test]
async fn idle_timeout_closes_claude_subagent_with_no_followup_activity() {
    let subscriber_name = "cli-claude-idle-subagent-close-reason-test";
    let _ = deregister_subscriber(subscriber_name);
    let close_statuses = Arc::new(StdMutex::new(Vec::<(String, String)>::new()));
    let captured = close_statuses.clone();
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            if event.scope_category() == Some(ScopeCategory::End)
                && (event.name() == "subagent:idle-worker"
                    || event
                        .metadata()
                        .and_then(|metadata| metadata.get("session_id"))
                        .and_then(Value::as_str)
                        == Some("claude-idle"))
            {
                let status = event
                    .output()
                    .and_then(|output| output.get("status"))
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                captured
                    .lock()
                    .unwrap()
                    .push((event.name().to_string(), status));
            }
        }),
    )
    .unwrap();

    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event("claude-idle", "SessionStart")),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "claude-idle".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "idle-worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let closed = manager
        .close_idle_sessions_at(
            Instant::now() + AGENT_IDLE_TIMEOUT + Duration::from_secs(1),
            AGENT_IDLE_TIMEOUT,
            "idle_timeout",
        )
        .await
        .unwrap();

    assert_eq!(closed, 1);
    {
        let sessions = manager.inner.lock().await;
        let session = sessions.get("claude-idle").unwrap();
        assert!(session.root_turn.handle().is_none());
        assert!(session.subagents.is_empty());
    }

    flush_subscribers().unwrap();
    let statuses = close_statuses.lock().unwrap().clone();
    assert!(
        statuses.contains(&(
            "subagent:idle-worker".to_string(),
            "idle_timeout".to_string()
        )),
        "expected idle timeout to close the Claude subagent scope, got {statuses:?}"
    );
    assert!(
        statuses.contains(&("claude-code-turn".to_string(), "idle_timeout".to_string())),
        "expected idle timeout to close the Claude turn scope, got {statuses:?}"
    );

    deregister_subscriber(subscriber_name).unwrap();
}

#[tokio::test]
async fn idle_timeout_waits_for_active_claude_subagent_tool_call() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event("claude-active-tool", "SessionStart")),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "claude-active-tool".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "active-tool-worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: "claude-active-tool".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "PreToolUse".into(),
                    tool_call_id: "tool-1".into(),
                    tool_name: "Read".into(),
                    subagent_id: Some("active-tool-worker".into()),
                    arguments: json!({ "file_path": "README.md" }),
                    result: Value::Null,
                    status: None,
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let closed = manager
        .close_idle_sessions_at(
            Instant::now() + AGENT_IDLE_TIMEOUT + Duration::from_secs(1),
            AGENT_IDLE_TIMEOUT,
            "idle_timeout",
        )
        .await
        .unwrap();

    assert_eq!(closed, 0);
    let sessions = manager.inner.lock().await;
    let session = sessions.get("claude-active-tool").unwrap();
    assert!(session.root_turn.handle().is_some());
    assert!(session.subagents.contains_key("active-tool-worker"));
    assert_eq!(session.tools.len(), 1);
}

#[tokio::test]
async fn idle_timeout_waits_for_active_gateway_llm_call() {
    let manager = SessionManager::new(session_test_config());
    let prep = manager
        .prepare_gateway_call(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("active-gateway-call".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();

    let closed = manager
        .close_idle_sessions_at(
            Instant::now() + AGENT_IDLE_TIMEOUT + Duration::from_secs(1),
            AGENT_IDLE_TIMEOUT,
            "idle_timeout",
        )
        .await
        .unwrap();
    assert_eq!(closed, 0);
    assert!(
        manager
            .inner
            .lock()
            .await
            .contains_key("active-gateway-call")
    );

    manager
        .finish_gateway_call(&prep.context, GatewaySessionFinish::Retain)
        .await;
    let closed = manager
        .close_idle_sessions_at(
            Instant::now() + AGENT_IDLE_TIMEOUT + Duration::from_secs(1),
            AGENT_IDLE_TIMEOUT,
            "idle_timeout",
        )
        .await
        .unwrap();

    assert_eq!(closed, 1);
    assert!(manager.inner.lock().await.is_empty());
}

#[tokio::test]
async fn a_single_stale_retained_session_is_not_used_for_headerless_calls() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::AgentStarted(session_event(
                "stale-session",
                "SessionStart",
            ))],
        )
        .await
        .unwrap();
    let mut sessions = manager.inner.lock().await;
    sessions.get_mut("stale-session").unwrap().last_activity =
        Instant::now() - AGENT_IDLE_TIMEOUT - Duration::from_secs(1);

    assert_eq!(single_active_session_id(&sessions), None);
}

#[tokio::test]
async fn gateway_shutdown_attempts_remaining_sessions_after_close_error() {
    crate::test_support::enable_operational_logs();
    let subscriber_name = "cli-close-all-deferred-error-test";
    let _ = deregister_subscriber(subscriber_name);

    let closed_sessions = Arc::new(StdMutex::new(Vec::<String>::new()));
    let captured = closed_sessions.clone();
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            if event.scope_category() == Some(ScopeCategory::End)
                && let Some(session_id) = event
                    .metadata()
                    .and_then(|metadata| metadata.get("session_id"))
                    .and_then(Value::as_str)
            {
                captured.lock().unwrap().push(session_id.to_string());
            }
        }),
    )
    .unwrap();

    let config = SessionConfig::default();
    let mut bad = Session::new("bad-shutdown".into(), AgentKind::ClaudeCode, config.clone());
    bad.agent_scope = Some(
        ScopeHandle::builder()
            .name("missing-agent-scope")
            .scope_type(ScopeType::Agent)
            .build(),
    );

    let mut good = Session::new("good-shutdown".into(), AgentKind::ClaudeCode, config);
    let stack = good.scope_stack.clone();
    TASK_SCOPE_STACK
        .scope(stack, async {
            good.open_turn(json!({}), json!({ "prompt": "close me" }), "test")
                .unwrap();
        })
        .await;

    let mut sessions = vec![bad, good];
    let error = close_sessions_for_shutdown(&mut sessions, "gateway_shutdown")
        .await
        .unwrap_err();
    assert!(error.to_string().contains("scope handle not found"));

    flush_subscribers().unwrap();
    let closed = closed_sessions.lock().unwrap().clone();
    assert!(
        closed.contains(&"good-shutdown".to_string()),
        "expected later valid session to close after first error, got {closed:?}"
    );

    deregister_subscriber(subscriber_name).unwrap();
}

#[tokio::test]
async fn explicit_gateway_subagent_header_sets_llm_parent() {
    let manager = SessionManager::new(session_test_config());
    let headers = HeaderMap::new();
    manager
        .apply_events(
            &headers,
            vec![
                NormalizedEvent::AgentStarted(session_event("explicit-owner", "SessionStart")),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "explicit-owner".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "explicit-owner".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "hinted-worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::LlmHint(LlmHintEvent {
                    session_id: "explicit-owner".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "afterAgentThought".into(),
                    subagent_id: Some("hinted-worker".into()),
                    agent_id: None,
                    agent_type: None,
                    conversation_id: None,
                    generation_id: None,
                    request_id: None,
                    model: Some("gpt-test".into()),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let subagent_uuid = {
        let sessions = manager.inner.lock().await;
        sessions
            .get("explicit-owner")
            .unwrap()
            .subagents
            .get("worker")
            .unwrap()
            .scope_handle
            .uuid
    };
    let active = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("explicit-owner".into()),
                subagent_id: Some("worker".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();

    assert_eq!(active.handle.parent_uuid, Some(subagent_uuid));
    assert_eq!(
        active.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
        json!("explicit")
    );
    assert_eq!(
        active.handle.metadata.as_ref().unwrap()["llm_correlation_source"],
        json!("gateway_header")
    );
    manager.end_llm(active, json!({}), json!({})).await.unwrap();
    let hinted_call = manager
        .start_llm(
            &headers,
            LlmGatewayStart {
                session_id: Some("explicit-owner".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();
    assert_eq!(
        hinted_call.owner_subagent_id.as_deref(),
        Some("hinted-worker")
    );
    assert_eq!(
        hinted_call.handle.parent_uuid,
        Some(
            manager.inner.lock().await["explicit-owner"].subagents["hinted-worker"]
                .scope_handle
                .uuid
        )
    );
    assert_eq!(
        hinted_call.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
        "single_hint"
    );
    manager
        .end_llm(hinted_call, json!({}), json!({}))
        .await
        .unwrap();
    manager.close_all("test_shutdown").await.unwrap();
}

#[test]
fn session_refactor_correlation_cleanup_preserves_exact_ttl_boundary() {
    for (evidence, lifetime) in [("llm_hint", LLM_HINT_TTL), ("tool_hint", TOOL_HINT_TTL)] {
        let inserted_at = Instant::now();
        let mut correlation = SessionCorrelation::default();
        correlation.pending_llm_hints.push(PendingLlmHint {
            hint: LlmHintEvent {
                session_id: "cleanup-boundary".into(),
                agent_kind: AgentKind::Codex,
                event_name: "afterAgentThought".into(),
                subagent_id: Some("worker".into()),
                agent_id: None,
                agent_type: None,
                conversation_id: None,
                generation_id: None,
                request_id: None,
                model: None,
                payload: json!({}),
                metadata: json!({}),
            },
            inserted_at,
        });
        correlation.pending_tool_hints.push(PendingToolHint {
            hint: ToolHint {
                tool_call_id: Some("boundary-tool".into()),
                tool_name: Some("Read".into()),
                subagent_id: Some("worker".into()),
                owner_ambiguous: false,
                arguments: json!({}),
                source: "test".into(),
            },
            inserted_at,
        });
        for expired in [false, true] {
            correlation.cleanup(
                inserted_at
                    + lifetime
                    + if expired {
                        Duration::from_nanos(1)
                    } else {
                        Duration::ZERO
                    },
            );
            let retained = match evidence {
                "llm_hint" => !correlation.pending_llm_hints.is_empty(),
                _ => !correlation.pending_tool_hints.is_empty(),
            };
            assert_eq!(retained, !expired, "{evidence}: expired={expired}");
        }
    }
}

#[tokio::test]
async fn session_refactor_expired_correlation_does_not_claim_work() {
    SESSION_CLOCK_OVERRIDE.scope(std::cell::Cell::new(Instant::now()), async {

    for evidence in ["llm_hint", "tool_hint"] {
        for expired in [false, true] {
            let session_identifier = format!("correlation-expiry-{evidence}-{expired}");
            let manager = SessionManager::new(session_test_config());
            let headers = HeaderMap::new();
            start_codex_prompt_turn(&manager, &headers, &session_identifier).await;
            for child in ["worker", "sibling"] {
                manager
                    .apply_events(
                        &headers,
                        vec![NormalizedEvent::SubagentStarted(SubagentEvent {
                            session_id: session_identifier.clone(),
                            agent_kind: AgentKind::Codex,
                            event_name: "SubagentStart".into(),
                            subagent_id: child.into(),
                            payload: json!({}),
                            metadata: json!({}),
                        })],
                    )
                    .await
                    .unwrap();
            }
            let affinity_request = llm_start_with_responses_task(
                &session_identifier,
                "Preserve this learned request affinity after pruning expired correlation evidence.",
            );
            let (root_scope, child_scope) = {
                let mut sessions = manager.inner.lock().await;
                let session = sessions.get_mut(&session_identifier).unwrap();
                session.correlation.pending_llm_hints.clear();
                session.record_llm_request_affinity(
                    &affinity_request.provider,
                    &affinity_request.request,
                    Some("worker"),
                );
                match evidence {
                    "llm_hint" => session
                        .add_llm_hint(LlmHintEvent {
                            session_id: session_identifier.clone(),
                            agent_kind: AgentKind::Codex,
                            event_name: "afterAgentThought".into(),
                            subagent_id: Some("worker".into()),
                            agent_id: None,
                            agent_type: None,
                            conversation_id: None,
                            generation_id: None,
                            request_id: None,
                            model: Some("gpt-test".into()),
                            payload: json!({}),
                            metadata: json!({}),
                        })
                        .unwrap(),
                    "tool_hint" => session.add_tool_hints_from_llm_response(
                        &json!({"output": [{"type": "function_call", "call_id": "expiry-tool",
                            "name": "Read", "arguments": "{}"}]}),
                        Some("worker".into()),
                    ),
                    _ => unreachable!(),
                }
                let lifetime = match evidence {
                    "llm_hint" => LLM_HINT_TTL,
                    _ => TOOL_HINT_TTL,
                };
                let inserted_at = session_now();
                if expired {
                    SESSION_CLOCK_OVERRIDE.with(|clock|
                        clock.set(inserted_at + lifetime + Duration::from_secs(1)));
                }
                for hint in &mut session.correlation.pending_llm_hints {
                    hint.inserted_at = inserted_at;
                }
                for hint in &mut session.correlation.pending_tool_hints {
                    hint.inserted_at = inserted_at;
                }
                (
                    session.root_work_scope().unwrap().uuid,
                    session.child_work_scope("worker").unwrap().uuid,
                )
            };
            let expected_parent = if expired { root_scope } else { child_scope };
            if evidence == "tool_hint" {
                manager
                    .apply_events(
                        &headers,
                        vec![NormalizedEvent::ToolStarted(ToolEvent {
                            session_id: session_identifier.clone(),
                            agent_kind: AgentKind::Codex,
                            event_name: "PreToolUse".into(),
                            tool_call_id: "expiry-tool".into(),
                            tool_name: "Read".into(),
                            subagent_id: None,
                            arguments: json!({}),
                            result: Value::Null,
                            status: None,
                            payload: json!({}),
                            metadata: json!({}),
                        })],
                    )
                    .await
                    .unwrap();
                let sessions = manager.inner.lock().await;
                let tool = &sessions[&session_identifier].tools["expiry-tool"];
                assert_eq!(
                    tool.handle.parent_uuid,
                    Some(expected_parent),
                    "{evidence}: expired={expired}"
                );
                assert_eq!(
                    tool.metadata.as_ref().unwrap()["tool_correlation_status"],
                    if expired {
                        "agent_fallback"
                    } else {
                        "single_hint"
                    }
                );
            } else {
                let call = manager
                    .start_llm(
                        &headers,
                        LlmGatewayStart {
                            session_id: Some(session_identifier.clone()),
                            ..llm_start()
                        },
                    )
                    .await
                    .unwrap();
                assert_eq!(
                    call.handle.parent_uuid,
                    Some(expected_parent),
                    "{evidence}: expired={expired}"
                );
                assert_eq!(
                    call.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
                    if expired {
                        "ambiguous_fallback"
                    } else {
                        "single_hint"
                    }
                );
                manager.end_llm(call, json!({}), json!({})).await.unwrap();
            }
            let affinity_call = manager.start_llm(&headers, affinity_request).await.unwrap();
            assert_eq!(affinity_call.handle.parent_uuid, Some(child_scope));
            assert_eq!(
                affinity_call.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
                "request_affinity"
            );
            manager
                .end_llm(affinity_call, json!({}), json!({}))
                .await
                .unwrap();
            manager.close_all("test_shutdown").await.unwrap();
        }
    }
    }).await;
}

#[tokio::test]
async fn session_refactor_root_boundary_preserves_only_live_child_evidence() {
    let session_identifier = "correlation-root-boundary";
    let manager = SessionManager::new(session_test_config());
    let headers = HeaderMap::new();
    start_codex_prompt_turn(&manager, &headers, session_identifier).await;
    for child in ["worker", "sibling"] {
        manager
            .apply_events(
                &headers,
                vec![NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: session_identifier.into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "SubagentStart".into(),
                    subagent_id: child.into(),
                    payload: json!({}),
                    metadata: json!({}),
                })],
            )
            .await
            .unwrap();
    }
    let child_scope = {
        let mut sessions = manager.inner.lock().await;
        let session = sessions.get_mut(session_identifier).unwrap();
        for owner in [None, Some("worker")] {
            session
                .add_llm_hint(LlmHintEvent {
                    session_id: session_identifier.into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "afterAgentThought".into(),
                    subagent_id: owner.map(str::to_string),
                    agent_id: None,
                    agent_type: None,
                    conversation_id: None,
                    generation_id: None,
                    request_id: None,
                    model: Some("gpt-test".into()),
                    payload: json!({}),
                    metadata: json!({}),
                })
                .unwrap();
            let call_identifier = if owner.is_some() {
                "child-proposal"
            } else {
                "root-proposal"
            };
            session.add_tool_hints_from_llm_response(
                &json!({"output": [{"type": "function_call", "call_id": call_identifier,
                    "name": "Read", "arguments": "{}"}]}),
                owner.map(str::to_string),
            );
        }
        session.child_work_scope("worker").unwrap().uuid
    };
    manager
        .apply_events(
            &headers,
            vec![NormalizedEvent::TurnEnded(codex_session_event(
                session_identifier,
                "Stop",
                json!({}),
            ))],
        )
        .await
        .unwrap();
    let call = manager
        .start_llm(
            &headers,
            LlmGatewayStart {
                session_id: Some(session_identifier.into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();
    assert_eq!(call.handle.parent_uuid, Some(child_scope));
    assert_eq!(
        call.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
        "single_hint"
    );
    manager.end_llm(call, json!({}), json!({})).await.unwrap();
    let fallback = manager
        .start_llm(
            &headers,
            LlmGatewayStart {
                session_id: Some(session_identifier.into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();
    assert_eq!(fallback.owner_subagent_id, None);
    assert_eq!(
        fallback.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
        "ambiguous_fallback"
    );
    manager
        .end_llm(fallback, json!({}), json!({}))
        .await
        .unwrap();
    for call_identifier in ["child-proposal", "root-proposal"] {
        manager
            .apply_events(
                &headers,
                vec![NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: session_identifier.into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "PreToolUse".into(),
                    tool_call_id: call_identifier.into(),
                    tool_name: "Read".into(),
                    subagent_id: None,
                    arguments: json!({}),
                    result: Value::Null,
                    status: None,
                    payload: json!({}),
                    metadata: json!({}),
                })],
            )
            .await
            .unwrap();
        let sessions = manager.inner.lock().await;
        let tool = &sessions[session_identifier].tools[call_identifier];
        if call_identifier == "child-proposal" {
            assert_eq!(tool.handle.parent_uuid, Some(child_scope));
            assert_eq!(tool.owner_subagent_id.as_deref(), Some("worker"));
            assert_eq!(
                tool.metadata.as_ref().unwrap()["tool_correlation_status"],
                "single_hint"
            );
        } else {
            assert_eq!(tool.owner_subagent_id, None);
            assert_eq!(
                tool.metadata.as_ref().unwrap()["tool_correlation_status"],
                "agent_fallback"
            );
        }
    }
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn session_refactor_idle_sweep_retries_failed_child_retirement() {
    for missing_scope in [false, true] {
        let subscriber_name = "idle-retirement-retry";
        let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
        let capture = Arc::clone(&captured);
        register_subscriber(
            subscriber_name,
            Arc::new(move |event| capture.lock().unwrap().push(event.clone())),
        )
        .unwrap();
        let manager = SessionManager::new(session_test_config());
        start_authenticated_codex_alias(&manager).await;
        manager
            .apply_authenticated_events(
                &HeaderMap::new(),
                vec![NormalizedEvent::AgentStarted(SessionEvent {
                    session_id: "sibling-thread".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "SessionStart".into(),
                    payload: json!({"source": {"subagent": {"thread_spawn": {
                        "parent_thread_id": "parent-thread"
                    }}}}),
                    metadata: json!({}),
                })],
                "client-a",
            )
            .await
            .unwrap();
        manager
            .apply_authenticated_events(
                &HeaderMap::new(),
                vec![NormalizedEvent::TurnEnded(codex_session_event(
                    "parent-thread",
                    "Stop",
                    json!({}),
                ))],
                "client-a",
            )
            .await
            .unwrap();
        let sweep_at = Instant::now() + AGENT_IDLE_TIMEOUT + Duration::from_secs(1);
        let (
            child_identifier,
            successful_identifier,
            child_stack,
            child_uuid,
            task_uuid,
            child_uuids,
        ) = {
            let sessions = manager.inner.lock().await;
            let parent = &sessions["parent-thread"];
            // Fail the second candidate so the first child's alias must still be cleared.
            let candidates = parent.stale_subagent_ids(sweep_at, AGENT_IDLE_TIMEOUT);
            assert_eq!(candidates.len(), 2);
            let child_identifier = candidates[1].clone();
            let child = &parent.subagents[&child_identifier];
            (
                child_identifier,
                candidates[0].clone(),
                child.scope_stack.clone(),
                child.scope_handle.uuid,
                parent.task_scope.as_ref().unwrap().uuid,
                parent
                    .subagents
                    .values()
                    .map(|child| child.scope_handle.uuid)
                    .collect::<Vec<_>>(),
            )
        };
        let blocker = TASK_SCOPE_STACK
            .scope(child_stack.clone(), async {
                if missing_scope {
                    nemo_relay_runtime::api::scope::pop_scope(
                        PopScopeParams::builder()
                            .handle_uuid(&child_uuid)
                            .output(json!({}))
                            .build(),
                    )
                    .unwrap();
                    None
                } else {
                    Some(
                        push_scope(
                            PushScopeParams::builder()
                                .name("retirement-blocker")
                                .scope_type(ScopeType::Custom)
                                .build(),
                        )
                        .unwrap(),
                    )
                }
            })
            .await;
        let error = manager
            .close_idle_sessions_at(sweep_at, AGENT_IDLE_TIMEOUT, "idle_timeout")
            .await
            .unwrap_err();
        assert!(error.to_string().contains(if missing_scope {
            "scope handle not found"
        } else {
            "scope handle is not at the top"
        }));
        assert!(has_alignment_alias(&manager, &child_identifier).await);
        assert!(!has_alignment_alias(&manager, &successful_identifier).await);
        {
            let sessions = manager.inner.lock().await;
            let parent = &sessions["parent-thread"];
            assert!(parent.subagents.is_empty());
            assert!(parent.retiring_subagents.contains_key(&child_identifier));
            assert_eq!(parent.task_scope.as_ref().unwrap().uuid, task_uuid);
            assert!(parent.blocks_plugin_idle_shutdown());
        }
        if let Some(blocker) = blocker {
            TASK_SCOPE_STACK
                .scope(child_stack, async {
                    nemo_relay_runtime::api::scope::pop_scope(
                        PopScopeParams::builder()
                            .handle_uuid(&blocker.uuid)
                            .output(json!({}))
                            .build(),
                    )
                    .unwrap();
                })
                .await;
        }
        assert_eq!(
            manager
                .close_idle_sessions_at(sweep_at, AGENT_IDLE_TIMEOUT, "idle_timeout")
                .await
                .unwrap(),
            1
        );
        assert!(!has_alignment_alias(&manager, &child_identifier).await);
        {
            let sessions = manager.inner.lock().await;
            let parent = &sessions["parent-thread"];
            assert!(parent.retiring_subagents.is_empty());
            assert!(parent.subagent_stack.is_empty());
            assert!(parent.task_scope.is_none());
        }
        flush_subscribers().unwrap();
        {
            let events = captured.lock().unwrap();
            for scope_uuid in child_uuids.into_iter().chain([task_uuid]) {
                assert_eq!(
                    events
                        .iter()
                        .filter(|event| {
                            event.uuid() == scope_uuid
                                && event.scope_category() == Some(ScopeCategory::End)
                        })
                        .count(),
                    1,
                    "scope={scope_uuid}, missing_scope={missing_scope}"
                );
            }
        }
        manager.close_all("test_shutdown").await.unwrap();
        deregister_subscriber(subscriber_name).unwrap();
    }
}

#[tokio::test]
async fn session_refactor_subagent_pop_error_preserves_unsuccessful_cleanup_state() {
    for missing_scope in [false, true] {
        let session_identifier = format!("child-pop-error-{missing_scope}");
        let manager = SessionManager::new(session_test_config());
        let headers = HeaderMap::new();
        start_codex_prompt_turn(&manager, &headers, &session_identifier).await;
        for child in ["worker", "sibling"] {
            manager
                .apply_events(
                    &headers,
                    vec![NormalizedEvent::SubagentStarted(SubagentEvent {
                        session_id: session_identifier.clone(),
                        agent_kind: AgentKind::Codex,
                        event_name: "SubagentStart".into(),
                        subagent_id: child.into(),
                        payload: json!({}),
                        metadata: json!({}),
                    })],
                )
                .await
                .unwrap();
        }
        let request = llm_start_with_responses_task(
            &session_identifier,
            "Keep child-specific correlation evidence until its scope successfully closes.",
        );
        let affinity_key =
            alignment::request_affinity_key(&request.provider, &request.request).unwrap();
        let (child_stack, child_scope) = {
            let mut sessions = manager.inner.lock().await;
            let session = sessions.get_mut(&session_identifier).unwrap();
            session.correlation.pending_llm_hints.clear();
            session
                .add_llm_hint(LlmHintEvent {
                    session_id: session_identifier.clone(),
                    agent_kind: AgentKind::Codex,
                    event_name: "afterAgentThought".into(),
                    subagent_id: Some("worker".into()),
                    agent_id: None,
                    agent_type: None,
                    conversation_id: None,
                    generation_id: None,
                    request_id: None,
                    model: Some("gpt-test".into()),
                    payload: json!({}),
                    metadata: json!({}),
                })
                .unwrap();
            session.add_tool_hints_from_llm_response(
                &json!({"output": [{"type": "function_call", "call_id": "child-tool",
                    "name": "Read", "arguments": "{}"}]}),
                Some("worker".into()),
            );
            session.record_llm_request_affinity(
                &request.provider,
                &request.request,
                Some("worker"),
            );
            let child = &session.subagents["worker"];
            (child.scope_stack.clone(), child.scope_handle.clone())
        };
        if missing_scope {
            TASK_SCOPE_STACK
                .scope(child_stack, async {
                    nemo_relay_runtime::api::scope::pop_scope(
                        PopScopeParams::builder()
                            .handle_uuid(&child_scope.uuid)
                            .output(json!({}))
                            .build(),
                    )
                    .unwrap();
                })
                .await;
        }
        let result = manager
            .apply_events(
                &headers,
                vec![NormalizedEvent::SubagentEnded(SubagentEvent {
                    session_id: session_identifier.clone(),
                    agent_kind: AgentKind::Codex,
                    event_name: "SubagentStop".into(),
                    subagent_id: "worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                })],
            )
            .await;
        if missing_scope {
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("scope handle not found")
            );
        } else {
            result.unwrap();
        }
        {
            let sessions = manager.inner.lock().await;
            let session = &sessions[&session_identifier];
            assert!(!session.subagents.contains_key("worker"));
            assert_eq!(
                session.retiring_subagents.contains_key("worker"),
                missing_scope
            );
            assert!(session.subagents.contains_key("sibling"));
            assert_eq!(
                session.completed_subagents.contains("worker"),
                !missing_scope
            );
            if missing_scope {
                assert_eq!(session.subagent_stack, ["worker", "sibling"]);
                assert_eq!(session.correlation.pending_llm_hints.len(), 1);
                assert_eq!(
                    session.correlation.pending_llm_hints[0]
                        .hint
                        .subagent_id
                        .as_deref(),
                    Some("worker")
                );
                assert_eq!(session.correlation.pending_tool_hints.len(), 1);
                assert_eq!(
                    session.correlation.pending_tool_hints[0]
                        .hint
                        .subagent_id
                        .as_deref(),
                    Some("worker")
                );
                assert_eq!(
                    session.correlation.llm_request_affinity.get(&affinity_key),
                    Some(&Some("worker".into()))
                );
            } else {
                assert_eq!(session.subagent_stack, ["sibling"]);
                assert!(session.correlation.pending_llm_hints.is_empty());
                assert!(session.correlation.pending_tool_hints.is_empty());
                assert!(
                    !session
                        .correlation
                        .llm_request_affinity
                        .contains_key(&affinity_key)
                );
            }
        }
        manager.close_all("test_shutdown").await.unwrap();
    }
}

#[tokio::test]
async fn single_active_subagent_claims_unhinted_gateway_llm() {
    let manager = SessionManager::new(session_test_config());
    let headers = HeaderMap::new();
    manager
        .apply_events(
            &headers,
            vec![
                NormalizedEvent::AgentStarted(session_event("single-subagent", "SessionStart")),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "single-subagent".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let subagent_uuid = {
        let sessions = manager.inner.lock().await;
        sessions
            .get("single-subagent")
            .unwrap()
            .subagents
            .get("worker")
            .unwrap()
            .scope_handle
            .uuid
    };
    let active = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("single-subagent".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();

    assert_eq!(active.handle.parent_uuid, Some(subagent_uuid));
    assert_eq!(
        active.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
        json!("active_subagent")
    );
}

#[tokio::test]
async fn llm_response_tool_hint_claims_next_tool_hook() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event("tool-hints", "SessionStart")),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "tool-hints".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let subagent_uuid = {
        let sessions = manager.inner.lock().await;
        sessions
            .get("tool-hints")
            .unwrap()
            .subagents
            .get("worker")
            .unwrap()
            .scope_handle
            .uuid
    };
    let active = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("tool-hints".into()),
                subagent_id: Some("worker".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();
    manager
        .end_llm(
            active,
            json!({
                "output": [
                    {
                        "type": "function_call",
                        "call_id": "call-1",
                        "name": "Read",
                        "arguments": "{\"file_path\":\"README.md\"}"
                    }
                ]
            }),
            json!({}),
        )
        .await
        .unwrap();

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::ToolStarted(ToolEvent {
                session_id: "tool-hints".into(),
                agent_kind: AgentKind::ClaudeCode,
                event_name: "PreToolUse".into(),
                tool_call_id: "call-1".into(),
                tool_name: "Read".into(),
                subagent_id: None,
                arguments: Value::Null,
                result: Value::Null,
                status: None,
                payload: json!({}),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();

    let sessions = manager.inner.lock().await;
    let handle = sessions
        .get("tool-hints")
        .unwrap()
        .tools
        .get("call-1")
        .unwrap();
    assert_eq!(handle.parent_uuid, Some(subagent_uuid));
    assert_eq!(
        handle.metadata.as_ref().unwrap()["tool_correlation_status"],
        json!("single_hint")
    );
    assert_eq!(
        handle.metadata.as_ref().unwrap()["tool_correlation_subagent_id"],
        json!("worker")
    );
}

#[tokio::test]
async fn single_tool_hint_does_not_claim_same_name_with_different_call_and_args() {
    for (agent_kind, label, tool_name, expected_args, actual_args) in [
        (
            AgentKind::ClaudeCode,
            "claude",
            "Read",
            json!({ "file_path": "README.md" }),
            json!({ "file_path": "Cargo.toml" }),
        ),
        (
            AgentKind::Codex,
            "codex",
            "exec_command",
            json!({ "cmd": "pwd" }),
            json!({ "cmd": "ls" }),
        ),
        (
            AgentKind::Gateway,
            "gateway",
            "shell",
            json!({ "command": "pwd" }),
            json!({ "command": "ls" }),
        ),
    ] {
        let manager = SessionManager::new(session_test_config());
        let session_id = format!("weak-tool-hint-{label}");
        manager
            .apply_events(
                &HeaderMap::new(),
                vec![
                    NormalizedEvent::AgentStarted(SessionEvent {
                        session_id: session_id.clone(),
                        agent_kind,
                        event_name: "SessionStart".into(),
                        payload: json!({}),
                        metadata: json!({}),
                    }),
                    NormalizedEvent::SubagentStarted(SubagentEvent {
                        session_id: session_id.clone(),
                        agent_kind,
                        event_name: "SubagentStart".into(),
                        subagent_id: "worker".into(),
                        payload: json!({}),
                        metadata: json!({}),
                    }),
                ],
            )
            .await
            .unwrap();

        let turn_uuid = {
            let sessions = manager.inner.lock().await;
            active_turn_uuid(sessions.get(&session_id).unwrap())
        };
        let active = manager
            .start_llm(
                &HeaderMap::new(),
                LlmGatewayStart {
                    session_id: Some(session_id.clone()),
                    subagent_id: Some("worker".into()),
                    ..llm_start()
                },
            )
            .await
            .unwrap();
        manager
            .end_llm(
                active,
                json!({
                    "output": [
                        {
                            "type": "function_call",
                            "call_id": "expected-call",
                            "name": tool_name,
                            "arguments": serde_json::to_string(&expected_args).unwrap()
                        }
                    ]
                }),
                json!({}),
            )
            .await
            .unwrap();

        manager
            .apply_events(
                &HeaderMap::new(),
                vec![NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: session_id.clone(),
                    agent_kind,
                    event_name: "PreToolUse".into(),
                    tool_call_id: "actual-call".into(),
                    tool_name: tool_name.into(),
                    subagent_id: None,
                    arguments: actual_args,
                    result: Value::Null,
                    status: None,
                    payload: json!({}),
                    metadata: json!({}),
                })],
            )
            .await
            .unwrap();

        let sessions = manager.inner.lock().await;
        let handle = sessions
            .get(&session_id)
            .unwrap()
            .tools
            .get("actual-call")
            .unwrap();
        assert_eq!(handle.parent_uuid, Some(turn_uuid), "case {label}");
        assert_eq!(
            handle.metadata.as_ref().unwrap()["tool_correlation_status"],
            json!("ambiguous_fallback"),
            "case {label}"
        );
        assert!(
            handle.metadata.as_ref().unwrap()["tool_correlation_subagent_id"].is_null(),
            "case {label}"
        );
    }
}

#[test]
fn openai_response_tool_hints_ignore_non_tool_output_items() {
    let mut hints = Vec::new();

    collect_openai_response_tool_hints(
        &json!({
            "output": [
                {
                    "type": "message",
                    "id": "msg-1",
                    "name": "Read",
                    "arguments": "{\"file_path\":\"README.md\"}"
                },
                {
                    "type": "function_call",
                    "call_id": "call-1",
                    "name": "Read",
                    "arguments": "{\"file_path\":\"README.md\"}"
                }
            ]
        }),
        Some("worker"),
        &mut hints,
    );

    assert_eq!(hints.len(), 1);
    assert_eq!(hints[0].tool_call_id.as_deref(), Some("call-1"));
}

#[test]
fn provider_tool_hints_require_call_id_or_name_with_arguments() {
    let mut hints = Vec::new();

    collect_openai_response_tool_hints(
        &json!({
            "output": [
                {
                    "type": "function_call",
                    "name": "Read"
                },
                {
                    "type": "function_call",
                    "name": "Read",
                    "arguments": "{\"file_path\":\"README.md\"}"
                }
            ]
        }),
        Some("worker"),
        &mut hints,
    );

    assert_eq!(hints.len(), 1);
    assert_eq!(hints[0].tool_call_id.as_deref(), None);
    assert_eq!(hints[0].tool_name.as_deref(), Some("Read"));
    assert_eq!(hints[0].arguments, json!({ "file_path": "README.md" }));
}

#[tokio::test]
async fn multiple_tool_hints_resolve_by_tool_call_id() {
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event("multi-tool-hints", "SessionStart")),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "multi-tool-hints".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let active = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("multi-tool-hints".into()),
                subagent_id: Some("worker".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();
    manager
        .end_llm(
            active,
            json!({
                "choices": [{
                    "message": {
                        "tool_calls": [
                            { "id": "call-a", "function": { "name": "Read", "arguments": "{}" } },
                            { "id": "call-b", "function": { "name": "Bash", "arguments": "{\"command\":\"pwd\"}" } }
                        ]
                    }
                }]
            }),
            json!({}),
        )
        .await
        .unwrap();

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::ToolStarted(ToolEvent {
                session_id: "multi-tool-hints".into(),
                agent_kind: AgentKind::ClaudeCode,
                event_name: "PreToolUse".into(),
                tool_call_id: "call-b".into(),
                tool_name: "Bash".into(),
                subagent_id: None,
                arguments: json!({ "command": "pwd" }),
                result: Value::Null,
                status: None,
                payload: json!({}),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();

    let sessions = manager.inner.lock().await;
    let handle = sessions
        .get("multi-tool-hints")
        .unwrap()
        .tools
        .get("call-b")
        .unwrap();
    assert_eq!(
        handle.metadata.as_ref().unwrap()["tool_correlation_status"],
        json!("matched_hint")
    );
    assert_eq!(
        handle.metadata.as_ref().unwrap()["tool_correlation_tool_call_id"],
        json!("call-b")
    );
}

#[tokio::test]
async fn hint_for_missing_subagent_falls_back_to_agent_scope() {
    let manager = SessionManager::new(session_test_config());
    let headers = HeaderMap::new();
    manager
        .apply_events(
            &headers,
            vec![
                NormalizedEvent::AgentStarted(session_event("missing-hint-owner", "SessionStart")),
                NormalizedEvent::LlmHint(LlmHintEvent {
                    session_id: "missing-hint-owner".into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "UserPromptSubmit".into(),
                    subagent_id: Some("missing-worker".into()),
                    agent_id: None,
                    agent_type: None,
                    conversation_id: None,
                    generation_id: None,
                    request_id: None,
                    model: Some("gpt-test".into()),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let turn_uuid = {
        let sessions = manager.inner.lock().await;
        active_turn_uuid(sessions.get("missing-hint-owner").unwrap())
    };
    let active = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("missing-hint-owner".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();

    assert_eq!(active.handle.parent_uuid, Some(turn_uuid));
    assert_eq!(
        active.handle.metadata.as_ref().unwrap()["llm_correlation_status"],
        json!("single_hint")
    );
    assert!(
        active
            .handle
            .metadata
            .as_ref()
            .unwrap()
            .get("llm_correlation_subagent_id")
            .is_none()
    );
}

#[test]
fn llm_hint_scoring_and_event_accessors_cover_all_variants() {
    let hint = LlmHintEvent {
        session_id: "score".into(),
        agent_kind: AgentKind::Codex,
        event_name: "afterAgentThought".into(),
        subagent_id: Some("worker".into()),
        agent_id: None,
        agent_type: None,
        conversation_id: Some("conv".into()),
        generation_id: Some("gen".into()),
        request_id: Some("req".into()),
        model: Some("gpt-test".into()),
        payload: json!({}),
        metadata: json!({}),
    };
    let start = LlmGatewayStart {
        session_id: Some("score".into()),
        subagent_id: Some("worker".into()),
        conversation_id: Some("conv".into()),
        generation_id: Some("gen".into()),
        request_id: Some("req".into()),
        ..llm_start()
    };

    assert_eq!(hint_match_score(&hint, &start), 21);

    for event in [
        NormalizedEvent::PromptSubmitted(session_event("variant", "UserPromptSubmit")),
        NormalizedEvent::Compaction(session_event("variant", "PreCompact")),
        NormalizedEvent::Notification(session_event("variant", "Notification")),
        NormalizedEvent::HookMark(session_event("variant", "Custom")),
    ] {
        assert_eq!(event.session_id(), "variant");
        assert_eq!(event_agent_kind(&event), AgentKind::ClaudeCode);
    }
}

#[test]
fn merge_metadata_handles_objects_nulls_and_scalars() {
    assert_eq!(
        merge_metadata(json!({ "a": 1 }), json!({ "b": 2, "c": null })),
        json!({ "a": 1, "b": 2 })
    );
    assert_eq!(
        merge_metadata(Value::Null, json!({ "a": 1 })),
        json!({ "a": 1 })
    );
    assert_eq!(
        merge_metadata(json!({ "a": 1 }), Value::Null),
        json!({ "a": 1 })
    );
    assert_eq!(
        merge_metadata(json!("left"), json!("right")),
        json!({ "metadata": "left", "extra_metadata": "right" })
    );
}

fn session_test_config() -> GatewayConfig {
    crate::test_support::enable_operational_logs();
    GatewayConfig {
        system_settings: Default::default(),
        insecure_http_model_hosts: Default::default(),
        response_timeout_secs: 0,
        bind: "127.0.0.1:0".parse().unwrap(),
        openai_base_url: "http://127.0.0.1".into(),
        openai_auth_header: None,
        openai_api_key: None,
        openai_api_key_helper: None,
        anthropic_base_url: "http://127.0.0.1".into(),
        anthropic_auth_header: None,
        anthropic_api_key: None,
        anthropic_api_key_helper: None,
        chatgpt_codex_base_url: None,
        metadata: None,
        plugin_config: None,
        max_hook_payload_bytes: crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
        launched_agent: None,
        max_passthrough_body_bytes: crate::configuration::DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        openai_oidc: None,
        anthropic_oidc: None,
        openai_oidc_ignored: false,
        anthropic_oidc_ignored: false,
        gemini_base_url: "https://generativelanguage.googleapis.com".into(),
    }
}

#[tokio::test]
async fn late_stop_hooks_do_not_create_phantom_turns() {
    for kind in [AgentKind::ClaudeCode, AgentKind::Codex] {
        for boundary in ["Stop", "SessionEnd", "idle_timeout", "Interrupt"] {
            if boundary == "Interrupt" && kind != AgentKind::Codex {
                continue;
            }
            assert_late_stop_does_not_start_work(kind, boundary).await;
        }
    }
}

async fn assert_late_stop_does_not_start_work(kind: AgentKind, boundary: &str) {
    let session_id = format!("late-stop-{}-{boundary}", kind.as_str());
    let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
    let capture = Arc::clone(&captured);
    let subscriber = "cli-late-stop-replay";
    register_filtered_session_subscriber(
        subscriber,
        tracked_sessions(&[&session_id]),
        Arc::new(move |event| capture.lock().unwrap().push(event.clone())),
    );
    let _cleanup = SessionSubscriberCleanup(subscriber);
    let manager = SessionManager::new(session_test_config());
    let headers = HeaderMap::new();
    let (adapt, start) = if kind == AgentKind::ClaudeCode {
        (
            crate::agents::shared::adapters::claude_code::adapt
                as fn(Value, &HeaderMap) -> AdapterOutcome,
            llm_start_with_messages_task(&session_id, "hello"),
        )
    } else {
        (
            crate::agents::shared::adapters::codex::adapt
                as fn(Value, &HeaderMap) -> AdapterOutcome,
            llm_start_with_responses_task(&session_id, "hello"),
        )
    };
    for hook in ["SessionStart", "UserPromptSubmit"] {
        manager
            .apply_events(
                &headers,
                adapt(
                    json!({"session_id": session_id, "hook_event_name": hook, "prompt": "hello"}),
                    &headers,
                )
                .events,
            )
            .await
            .unwrap();
    }
    let call = manager.start_llm(&headers, start).await.unwrap();
    manager
        .end_llm(call, json!({"message": "done"}), json!({}))
        .await
        .unwrap();
    close_turn_before_late_stop(&manager, &session_id, boundary, adapt).await;
    flush_subscribers().unwrap();
    let starts_before = captured
        .lock()
        .unwrap()
        .iter()
        .filter(|event| event.scope_category() == Some(ScopeCategory::Start))
        .count();
    let index_before = manager.inner.lock().await.get(&session_id).map(|session| {
        assert!(
            !session.root_turn.is_open(),
            "{kind:?} {boundary} must close the turn"
        );
        session.turn_index
    });
    manager
        .apply_events(
            &headers,
            adapt(
                json!({"session_id": session_id, "hook_event_name": "Stop", "model": "late-model"}),
                &headers,
            )
            .events,
        )
        .await
        .unwrap();
    flush_subscribers().unwrap();
    assert_late_stop_events(&captured.lock().unwrap(), kind, boundary, starts_before);
    if let Some(index) = index_before {
        assert_eq!(
            manager
                .inner
                .lock()
                .await
                .get(&session_id)
                .unwrap()
                .turn_index,
            index
        );
    }
    manager
        .apply_events(&headers, adapt(json!({"session_id": session_id, "hook_event_name": "UserPromptSubmit", "prompt": "next"}), &headers).events)
        .await
        .unwrap();
    assert!(
        manager
            .inner
            .lock()
            .await
            .get(&session_id)
            .unwrap()
            .root_turn
            .is_open()
    );
    manager.close_all("test_shutdown").await.unwrap();
}

fn assert_late_stop_events(
    events: &[Event],
    kind: AgentKind,
    boundary: &str,
    starts_before: usize,
) {
    assert_eq!(
        events
            .iter()
            .filter(|event| event.scope_category() == Some(ScopeCategory::Start))
            .count(),
        starts_before,
        "{kind:?} Stop after {boundary} must not start a scope"
    );
    if kind == AgentKind::ClaudeCode {
        assert!(
            events
                .iter()
                .any(|event| event.name() == "turn_end_without_start")
        );
    }
}

async fn close_turn_before_late_stop(
    manager: &SessionManager,
    session_id: &str,
    boundary: &str,
    adapt: fn(Value, &HeaderMap) -> AdapterOutcome,
) {
    let headers = HeaderMap::new();
    if boundary == "idle_timeout" {
        manager
            .close_idle_sessions_at(
                session_now() + AGENT_IDLE_TIMEOUT + Duration::from_secs(1),
                AGENT_IDLE_TIMEOUT,
                "idle_timeout",
            )
            .await
            .unwrap();
    } else {
        for hook in if boundary == "SessionEnd" {
            vec!["Stop", "SessionEnd"]
        } else {
            vec![boundary]
        } {
            manager
                .apply_events(
                    &headers,
                    adapt(
                        json!({"session_id": session_id, "hook_event_name": hook}),
                        &headers,
                    )
                    .events,
                )
                .await
                .unwrap();
        }
    }
}

#[tokio::test]
async fn turn_ended_is_noop_without_active_turn_scope() {
    let temp = tempfile::tempdir().unwrap();
    let config = GatewayConfig {
        system_settings: Default::default(),
        insecure_http_model_hosts: Default::default(),
        response_timeout_secs: 0,
        bind: "127.0.0.1:0".parse().unwrap(),
        openai_base_url: "http://127.0.0.1".into(),
        openai_auth_header: None,
        openai_api_key: None,
        openai_api_key_helper: None,
        anthropic_base_url: "http://127.0.0.1".into(),
        anthropic_auth_header: None,
        anthropic_api_key: None,
        anthropic_api_key_helper: None,
        chatgpt_codex_base_url: None,
        metadata: None,
        plugin_config: None,
        max_hook_payload_bytes: crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
        launched_agent: None,
        max_passthrough_body_bytes: crate::configuration::DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        openai_oidc: None,
        anthropic_oidc: None,
        openai_oidc_ignored: false,
        anthropic_oidc_ignored: false,
        gemini_base_url: "https://generativelanguage.googleapis.com".into(),
    };
    let manager = SessionManager::new(config);
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::TurnEnded(SessionEvent {
                session_id: "no-agent".into(),
                agent_kind: AgentKind::Codex,
                event_name: "Stop".into(),
                payload: json!({}),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();
    // No file should be created — the snapshot needs an active session with installed observers.
    assert!(std::fs::read_dir(temp.path()).unwrap().next().is_none());
}

fn session_event(session_id: &str, event_name: &str) -> SessionEvent {
    SessionEvent {
        session_id: session_id.into(),
        agent_kind: AgentKind::ClaudeCode,
        event_name: event_name.into(),
        payload: json!({ "event": event_name }),
        metadata: json!({}),
    }
}

fn codex_session_event(session_id: &str, event_name: &str, metadata: Value) -> SessionEvent {
    SessionEvent {
        session_id: session_id.into(),
        agent_kind: AgentKind::Codex,
        event_name: event_name.into(),
        payload: json!({ "event": event_name }),
        metadata,
    }
}

fn llm_start() -> LlmGatewayStart {
    LlmGatewayStart {
        session_id: Some("llm".into()),
        provider: "openai.responses".into(),
        model_name: Some("gpt-test".into()),
        subagent_id: None,
        conversation_id: None,
        generation_id: None,
        request_id: None,
        request: LlmRequest {
            headers: Map::new(),
            content: json!({ "model": "gpt-test", "input": "hello" }),
        },
        streaming: false,
        metadata: json!({}),
    }
}

fn claude_startup_probe_start(session_id: &str) -> LlmGatewayStart {
    LlmGatewayStart {
        session_id: Some(session_id.into()),
        provider: "anthropic.messages".into(),
        model_name: Some("claude-opus-4-8[1m]".into()),
        request: LlmRequest {
            headers: Map::from_iter([("x-claude-code-session-id".to_string(), json!(session_id))]),
            content: json!({
                "model": "claude-opus-4-8[1m]",
                "max_tokens": 1,
                "messages": [
                    {
                        "role": "user",
                        "content": "test"
                    }
                ]
            }),
        },
        ..llm_start()
    }
}

fn llm_start_with_messages_task(session_id: &str, task: &str) -> LlmGatewayStart {
    llm_start_with_content(
        session_id,
        "anthropic.messages",
        "claude-test",
        json!({
            "model": "claude-test",
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "<system-reminder>\nToday is 2026-05-19.\n</system-reminder>"
                        },
                        {
                            "type": "text",
                            "text": task
                        }
                    ]
                }
            ]
        }),
    )
}

fn llm_start_with_responses_task(session_id: &str, task: &str) -> LlmGatewayStart {
    llm_start_with_content(
        session_id,
        "openai.responses",
        "gpt-test",
        json!({
            "model": "gpt-test",
            "input": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "input_text",
                            "text": task
                        }
                    ]
                }
            ]
        }),
    )
}

fn llm_start_with_chat_completion_task(session_id: &str, task: &str) -> LlmGatewayStart {
    llm_start_with_content(
        session_id,
        "openai.chat_completions",
        "gpt-test",
        json!({
            "model": "gpt-test",
            "messages": [
                {
                    "role": "system",
                    "content": "You are a coding agent."
                },
                {
                    "role": "user",
                    "content": task
                }
            ]
        }),
    )
}

fn llm_start_with_content(
    session_id: &str,
    provider: &str,
    model_name: &str,
    content: Value,
) -> LlmGatewayStart {
    LlmGatewayStart {
        session_id: Some(session_id.into()),
        provider: provider.into(),
        model_name: Some(model_name.into()),
        subagent_id: None,
        conversation_id: None,
        generation_id: None,
        request_id: None,
        request: LlmRequest {
            headers: Map::new(),
            content,
        },
        streaming: false,
        metadata: json!({}),
    }
}

// --------------------------------------------------------------------------
// pi turn boundaries and attempt attribution, end to end through the adapter
// --------------------------------------------------------------------------

/// Drive one pi hook payload through the real adapter and the session manager.
///
/// Going through `pi::adapt` rather than hand-building `NormalizedEvent`s is the point: the
/// defects this covers -- turn scopes opening at the wrong event, and attribution accepted on the
/// wire and then discarded -- both live in the classification and metadata layers, not in the
/// session manager alone.
async fn apply_pi_hook(manager: &SessionManager, payload: Value) {
    let outcome = crate::agents::shared::adapters::pi::adapt(payload, &HeaderMap::new());
    manager
        .apply_authenticated_events_with_effects(
            &HeaderMap::new(),
            outcome.events,
            "pi-test-client",
        )
        .await
        .unwrap();
}

#[tokio::test]
async fn pi_turn_scopes_open_at_pis_own_boundary_and_carry_attempt_attribution() {
    let subscriber_name = "cli-pi-turn-boundary-test";
    let _ = deregister_subscriber(subscriber_name);
    let captured = Arc::new(StdMutex::new(
        Vec::<(String, Option<ScopeCategory>, Value)>::new(),
    ));
    let events = captured.clone();
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            let Some(metadata) = event.metadata() else {
                return;
            };
            if metadata.get("session_id").and_then(Value::as_str) != Some("pi-boundary-session") {
                return;
            }
            events.lock().unwrap().push((
                event.name().to_string(),
                event.scope_category(),
                metadata.clone(),
            ));
        }),
    )
    .unwrap();

    let manager = SessionManager::new(session_test_config());
    let session = json!({ "session_id": "pi-boundary-session" });
    // One prompt, one attempt, one turn, one tool -- the shape every trace starts from.
    for payload in [
        json!({ "hook_event_name": "session_start", "reason": "startup" }),
        json!({ "hook_event_name": "agent_start", "attempt_index": 0 }),
        json!({
            "hook_event_name": "turn_start", "turn_index": 0, "turn_seq": 0, "attempt_index": 0
        }),
        json!({
            "hook_event_name": "tool_call", "tool_call_id": "call-1", "tool_name": "read",
            "input": { "path": "README.md" }, "attempt_index": 0, "turn_seq": 0
        }),
        json!({
            "hook_event_name": "tool_execution_end", "tool_call_id": "call-1",
            "tool_name": "read", "status": "ok", "attempt_index": 0, "turn_seq": 0
        }),
        json!({
            "hook_event_name": "turn_end", "turn_index": 0, "turn_seq": 0, "attempt_index": 0
        }),
        // The run-level tail. These trail the last turn_end and used to open an empty turn.
        json!({ "hook_event_name": "agent_end", "attempt_index": 0 }),
        json!({ "hook_event_name": "agent_settled", "attempts": 1, "attempt_index": 0 }),
        json!({ "hook_event_name": "session_shutdown", "reason": "quit" }),
    ] {
        let mut merged = session.clone();
        merged
            .as_object_mut()
            .unwrap()
            .extend(payload.as_object().unwrap().clone());
        apply_pi_hook(&manager, merged).await;
    }

    flush_subscribers().unwrap();
    let captured = captured.lock().unwrap();

    let turn_starts = captured
        .iter()
        .filter(|(name, category, _)| name == "pi-turn" && *category == Some(ScopeCategory::Start))
        .collect::<Vec<_>>();
    assert_eq!(
        turn_starts.len(),
        1,
        "pi reports one turn, so exactly one turn scope should exist; the run-level marks after \
         turn_end must not open another. captured: {:?}",
        captured
            .iter()
            .map(|(name, category, _)| (name.as_str(), *category))
            .collect::<Vec<_>>()
    );
    let (_, _, turn_metadata) = turn_starts[0];
    assert_eq!(turn_metadata["turn_source"], json!("turn_start"));
    // Attribution on the scope itself, not only on a mark inside it: this is what makes "which
    // attempt did this turn belong to" answerable by walking the scope tree.
    assert_eq!(turn_metadata["attempt_index"], json!(0));
    assert_eq!(turn_metadata["turn_seq"], json!(0));
    // The gateway still assigns its own turn index and never trusts pi's, which resets on re-entry.
    assert_eq!(turn_metadata["turn_index"], json!(1));

    let tool_start = captured
        .iter()
        .find(|(name, category, _)| name == "read" && *category == Some(ScopeCategory::Start))
        .expect("the tool span should exist");
    assert_eq!(tool_start.2["attempt_index"], json!(0));
    assert_eq!(tool_start.2["turn_seq"], json!(0));

    assert_eq!(
        captured
            .iter()
            .filter(|(name, category, _)| name == "pi-turn"
                && *category == Some(ScopeCategory::End))
            .count(),
        1,
        "the one turn should close exactly once"
    );

    // Every scope end names its own closer, not the hook that opened the scope. The session end
    // reported `session_start` while `close_agent_scope` had no metadata channel, so bucketing
    // ATOF by `hook_event_name` never yielded a session end at all.
    let scope_end = |name: &str| {
        captured
            .iter()
            .find(|(candidate, category, _)| {
                candidate == name && *category == Some(ScopeCategory::End)
            })
            .unwrap_or_else(|| panic!("{name} should have closed"))
            .2
            .clone()
    };
    assert_eq!(
        scope_end("pi")["hook_event_name"],
        json!("session_shutdown")
    );
    assert_eq!(scope_end("pi-turn")["hook_event_name"], json!("turn_end"));
    assert_eq!(
        scope_end("read")["hook_event_name"],
        json!("tool_execution_end")
    );
    // The opening identity is untouched, so a start and its end remain distinguishable.
    let session_start = captured
        .iter()
        .find(|(name, category, _)| name == "pi" && *category == Some(ScopeCategory::Start))
        .expect("the session scope should exist");
    assert_eq!(session_start.2["hook_event_name"], json!("session_start"));

    drop(captured);
    deregister_subscriber(subscriber_name).unwrap();
}

// A pi hook that resolves to nothing -- an empty object, an unknown name -- still opens a
// session, under a synthetic id no later `session_shutdown` can ever match. pi's marks land on
// the session scope rather than a turn, which is what `has_explicit_turn_start` is for, and the
// idle sweeper's precondition was an open turn -- so those sessions were resident until process
// shutdown while Codex's and Claude Code's were swept.
#[tokio::test]
async fn pi_sessions_that_only_ever_held_a_mark_are_swept() {
    let manager = SessionManager::new(session_test_config());
    for index in 0..3 {
        apply_pi_hook(
            &manager,
            json!({ "session_id": format!("pi-sparse-{index}") }),
        )
        .await;
    }
    assert_eq!(manager.inner.lock().await.len(), 3);

    let closed = manager
        .close_idle_sessions_at(Instant::now(), Duration::from_secs(0), "idle_timeout")
        .await
        .unwrap();

    assert_eq!(closed, 3, "every unannounced session should be swept");
    assert_eq!(manager.inner.lock().await.len(), 0);
}

// The guard that keeps the sweep narrow. A session pi announced is a user sitting at an idle
// prompt between turns, and closing it there would split one run into two traces.
#[tokio::test]
async fn an_announced_pi_session_idling_between_turns_is_not_swept() {
    let manager = SessionManager::new(session_test_config());
    let session = json!({ "session_id": "pi-announced-session" });
    for payload in [
        json!({ "hook_event_name": "session_start", "reason": "startup" }),
        json!({ "hook_event_name": "turn_start", "turn_index": 0, "turn_seq": 0 }),
        json!({ "hook_event_name": "turn_end", "turn_index": 0, "turn_seq": 0 }),
    ] {
        let mut merged = session.clone();
        merged
            .as_object_mut()
            .unwrap()
            .extend(payload.as_object().unwrap().clone());
        apply_pi_hook(&manager, merged).await;
    }

    let closed = manager
        .close_idle_sessions_at(Instant::now(), Duration::from_secs(0), "idle_timeout")
        .await
        .unwrap();

    assert_eq!(
        closed, 0,
        "an announced session between turns is not idle debris"
    );
    assert_eq!(manager.inner.lock().await.len(), 1);
}

// The re-entry case, which is why `turn_seq` exists: pi's `turn_index` restarts at 0 on every
// attempt, so two turns in one session both call themselves turn 0.
#[tokio::test]
async fn pi_re_entry_produces_two_turns_attributed_to_two_attempts() {
    let subscriber_name = "cli-pi-reentry-attribution-test";
    let _ = deregister_subscriber(subscriber_name);
    let captured = Arc::new(StdMutex::new(Vec::<Value>::new()));
    let events = captured.clone();
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            if event.name() != "pi-turn" || event.scope_category() != Some(ScopeCategory::Start) {
                return;
            }
            let Some(metadata) = event.metadata() else {
                return;
            };
            if metadata.get("session_id").and_then(Value::as_str) != Some("pi-reentry-session") {
                return;
            }
            events.lock().unwrap().push(metadata.clone());
        }),
    )
    .unwrap();

    let manager = SessionManager::new(session_test_config());
    let session = json!({ "session_id": "pi-reentry-session" });
    for payload in [
        json!({ "hook_event_name": "session_start", "reason": "startup" }),
        json!({ "hook_event_name": "agent_start", "attempt_index": 0 }),
        json!({
            "hook_event_name": "turn_start", "turn_index": 0, "turn_seq": 0, "attempt_index": 0
        }),
        json!({
            "hook_event_name": "turn_end", "turn_index": 0, "turn_seq": 0, "attempt_index": 0
        }),
        json!({ "hook_event_name": "agent_end", "attempt_index": 0 }),
        // Re-entry: pi's turn_index collides at 0 while turn_seq keeps counting.
        json!({ "hook_event_name": "agent_start", "attempt_index": 1 }),
        json!({
            "hook_event_name": "turn_start", "turn_index": 0, "turn_seq": 1, "attempt_index": 1
        }),
        json!({
            "hook_event_name": "turn_end", "turn_index": 0, "turn_seq": 1, "attempt_index": 1
        }),
        json!({ "hook_event_name": "agent_end", "attempt_index": 1 }),
        json!({ "hook_event_name": "agent_settled", "attempts": 2, "attempt_index": 1 }),
        json!({ "hook_event_name": "session_shutdown", "reason": "quit" }),
    ] {
        let mut merged = session.clone();
        merged
            .as_object_mut()
            .unwrap()
            .extend(payload.as_object().unwrap().clone());
        apply_pi_hook(&manager, merged).await;
    }

    flush_subscribers().unwrap();
    let captured = captured.lock().unwrap();
    assert_eq!(
        captured.len(),
        2,
        "one turn scope per pi turn: {captured:?}"
    );
    assert_eq!(
        captured
            .iter()
            .map(|metadata| (
                metadata["attempt_index"].clone(),
                metadata["turn_seq"].clone()
            ))
            .collect::<Vec<_>>(),
        vec![(json!(0), json!(0)), (json!(1), json!(1))],
        "each turn scope must name the attempt it belonged to"
    );
    drop(captured);
    deregister_subscriber(subscriber_name).unwrap();
}

// pi's inline shell is the one tool event that can arrive with no turn open: `!git status` typed
// at an idle prompt happens between turns, not inside one. Opening a turn to hold it would invent
// a boundary pi never reported -- the same defect `has_explicit_turn_start` already fixed for
// marks, reached from the tool side instead.
#[tokio::test]
async fn pi_inline_shell_between_turns_does_not_invent_a_turn() {
    let subscriber_name = "cli-pi-inline-shell-scope-test";
    let _ = deregister_subscriber(subscriber_name);
    let captured = Arc::new(StdMutex::new(Vec::<(String, Option<ScopeCategory>)>::new()));
    let events = captured.clone();
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            let Some(metadata) = event.metadata() else {
                return;
            };
            if metadata.get("session_id").and_then(Value::as_str) != Some("pi-inline-shell-session")
            {
                return;
            }
            events
                .lock()
                .unwrap()
                .push((event.name().to_string(), event.scope_category()));
        }),
    )
    .unwrap();

    let manager = SessionManager::new(session_test_config());
    let session = json!({ "session_id": "pi-inline-shell-session" });
    for payload in [
        json!({ "hook_event_name": "session_start", "reason": "startup" }),
        json!({ "hook_event_name": "agent_start", "attempt_index": 0 }),
        json!({
            "hook_event_name": "turn_start", "turn_index": 0, "turn_seq": 0, "attempt_index": 0
        }),
        json!({
            "hook_event_name": "turn_end", "turn_index": 0, "turn_seq": 0, "attempt_index": 0
        }),
        // The user types `!git status` at the prompt, after the turn closed.
        json!({
            "hook_event_name": "user_bash", "tool_call_id": "user-bash-0",
            "tool_name": "user_bash",
            "input": { "command": "git status", "cwd": "/work", "exclude_from_context": false },
            "attempt_index": 0, "turn_seq": 0
        }),
        json!({
            "hook_event_name": "user_bash_end", "tool_call_id": "user-bash-0",
            "tool_name": "user_bash", "status": "ok", "attempt_index": 0, "turn_seq": 0
        }),
        json!({ "hook_event_name": "agent_end", "attempt_index": 0 }),
        json!({ "hook_event_name": "agent_settled", "attempts": 1, "attempt_index": 0 }),
        json!({ "hook_event_name": "session_shutdown", "reason": "quit" }),
    ] {
        let mut merged = session.clone();
        merged
            .as_object_mut()
            .unwrap()
            .extend(payload.as_object().unwrap().clone());
        apply_pi_hook(&manager, merged).await;
    }

    flush_subscribers().unwrap();
    let captured = captured.lock().unwrap();
    let sequence = captured
        .iter()
        .map(|(name, category)| (name.as_str(), *category))
        .collect::<Vec<_>>();

    assert_eq!(
        sequence
            .iter()
            .filter(|(name, category)| *name == "pi-turn" && *category == Some(ScopeCategory::Start))
            .count(),
        1,
        "pi reported one turn; the inline shell command must not open a second. sequence: \
         {sequence:?}"
    );
    // The span still exists -- it is not being dropped, only re-parented onto the session scope,
    // which is where a command typed between turns belongs.
    assert!(
        sequence.contains(&("user_bash", Some(ScopeCategory::Start)))
            && sequence.contains(&("user_bash", Some(ScopeCategory::End))),
        "the inline shell command must still produce a balanced span. sequence: {sequence:?}"
    );
    let turn_end = sequence
        .iter()
        .position(|(name, category)| *name == "pi-turn" && *category == Some(ScopeCategory::End))
        .expect("the one turn should close");
    let shell_start = sequence
        .iter()
        .position(|(name, category)| {
            *name == "user_bash" && *category == Some(ScopeCategory::Start)
        })
        .expect("the inline shell span should open");
    assert!(
        turn_end < shell_start,
        "the command was typed after the turn closed, so its span belongs outside it. sequence: \
         {sequence:?}"
    );
    drop(captured);
    deregister_subscriber(subscriber_name).unwrap();
}

// A tool span parented to the *session* scope has to close with it.
//
// `close_turn` used to return early when no turn was open, before closing active tools -- so a
// span `ensure_tool_scope_started` had parented to the session scope was simply abandoned, and the
// session scope closed over a span that never ended. Reachable without any signal: the extension
// posts `user_bash_end` through a fire-and-forget path that swallows every failure, so one dropped
// post plus `/quit` produced a malformed trace rather than merely an incomplete one.
#[tokio::test]
async fn an_inline_shell_span_closes_even_when_its_end_never_arrives() {
    let subscriber_name = "cli-pi-orphan-shell-span-test";
    let _ = deregister_subscriber(subscriber_name);
    let captured = Arc::new(StdMutex::new(Vec::<(String, Option<ScopeCategory>)>::new()));
    let events = captured.clone();
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            let Some(metadata) = event.metadata() else {
                return;
            };
            if metadata.get("session_id").and_then(Value::as_str) != Some("pi-orphan-shell-session")
            {
                return;
            }
            events
                .lock()
                .unwrap()
                .push((event.name().to_string(), event.scope_category()));
        }),
    )
    .unwrap();

    let manager = SessionManager::new(session_test_config());
    let session = json!({ "session_id": "pi-orphan-shell-session" });
    for payload in [
        json!({ "hook_event_name": "session_start", "reason": "startup" }),
        // No turn is ever opened, and no `user_bash_end` ever arrives.
        json!({
            "hook_event_name": "user_bash", "tool_call_id": "user-bash-0",
            "tool_name": "user_bash",
            "input": { "command": "git status", "cwd": "/work", "exclude_from_context": false },
            "attempt_index": 0, "turn_seq": 0
        }),
        json!({ "hook_event_name": "session_shutdown", "reason": "quit" }),
    ] {
        let mut merged = session.clone();
        merged
            .as_object_mut()
            .unwrap()
            .extend(payload.as_object().unwrap().clone());
        apply_pi_hook(&manager, merged).await;
    }

    flush_subscribers().unwrap();
    let captured = captured.lock().unwrap();
    let sequence = captured
        .iter()
        .map(|(name, category)| (name.as_str(), *category))
        .collect::<Vec<_>>();

    let opened = sequence
        .iter()
        .filter(|(name, category)| *name == "user_bash" && *category == Some(ScopeCategory::Start))
        .count();
    let closed = sequence
        .iter()
        .filter(|(name, category)| *name == "user_bash" && *category == Some(ScopeCategory::End))
        .count();
    assert_eq!(
        (opened, closed),
        (1, 1),
        "the inline shell span must be closed by the shutdown that closes its parent, not left \
         open. sequence: {sequence:?}"
    );

    // And it must close *strictly before* the scope that contains it.
    //
    // Named scopes on both sides, and `<`. The first version of this took the last `End` of
    // any kind as the parent, which the shell's own `End` can satisfy -- so it compared a
    // value against a maximum that included itself, could never fail, and still carried a
    // comment claiming it enforced containment.
    let shell_end = sequence
        .iter()
        .position(|(name, category)| *name == "user_bash" && *category == Some(ScopeCategory::End))
        .expect("the inline shell span should close");
    let session_end = sequence
        .iter()
        .position(|(name, category)| *name == "pi" && *category == Some(ScopeCategory::End))
        .expect("the pi session scope should close");
    assert!(
        shell_end < session_end,
        "no span may outlive the scope that opened it; the shell span closed at index \
         {shell_end} against a session scope closing at {session_end}. sequence: {sequence:?}"
    );
    drop(captured);
    deregister_subscriber(subscriber_name).unwrap();
}

/// Hook completions keep MCP identity and status in raw events and exported spans.
#[tokio::test]
async fn mcp_harness_metadata_reaches_tool_events_and_promoted_spans() {
    for kind in [AgentKind::ClaudeCode, AgentKind::Codex] {
        for ending in [
            "paired",
            "post-only",
            "failure",
            "mcp-error",
            "interrupted",
            "Interrupted",
            "Cancelled",
            "CANCELED",
            "ERROR",
        ] {
            assert_mcp_harness_metadata(kind, ending).await;
        }
    }
}

/// Check raw MCP completion fields and the matching OpenTelemetry spans.
async fn assert_mcp_harness_metadata(kind: AgentKind, ending: &str) {
    let session_id = format!("mcp-{}-{ending}", kind.as_str());
    let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
    let events = Arc::clone(&captured);
    register_filtered_session_subscriber(
        &session_id,
        tracked_sessions(&[&session_id]),
        Arc::new(move |event| events.lock().unwrap().push(event.clone())),
    );
    let manager = SessionManager::new(session_test_config());
    apply_mcp_harness_hooks(&manager, &session_id, kind, ending).await;
    flush_subscribers().unwrap();
    deregister_subscriber(&session_id).unwrap();
    let events = captured.lock().unwrap();
    if ending == "post-only" {
        let mark = events
            .iter()
            .find(|event| event.name() == "tool_end_without_start")
            .unwrap();
        assert_eq!(mark.metadata().unwrap()["mcp.method.name"], "tools/call");
        assert_eq!(mark.data().unwrap()["tool_call_id"], "mcp-call");
        assert_completion_marks_omitted_from_genai(&events);
        return;
    }
    let tool_events: Vec<_> = events
        .iter()
        .filter(|event| event.tool_call_id() == Some("mcp-call"))
        .collect();
    assert_eq!(tool_events.len(), 2, "{session_id}");
    let end = tool_events
        .iter()
        .find(|event| event.scope_category() == Some(ScopeCategory::End))
        .unwrap();
    assert_eq!(end.metadata().unwrap()["mcp.method.name"], "tools/call");
    if ["interrupted", "Interrupted", "Cancelled", "CANCELED"].contains(&ending) {
        assert_eq!(
            end.metadata().unwrap()["tool_completion_outcome"],
            "interrupted"
        );
        assert_eq!(end.metadata().unwrap()["status"], ending);
    }
    assert_mcp_genai_projection(&events, ending);
    if ["failure", "mcp-error", "ERROR"].contains(&ending) {
        assert_eq!(end.metadata().unwrap()["otel.status_code"], "ERROR");
        assert_eq!(
            end.metadata().unwrap()["error.type"],
            "tool_execution_failed"
        );
        assert_mcp_failure_projections(&events);
    }
}

/// Check MCP identity and completion status in the GenAI span.
fn assert_mcp_genai_projection(events: &[Event], ending: &str) {
    let exporter = InMemorySpanExporterBuilder::new().build();
    let provider = opentelemetry_sdk::trace::SdkTracerProvider::builder()
        .with_simple_exporter(exporter.clone())
        .build();
    let subscriber = OpenTelemetrySubscriber::from_tracer_provider_with_type_and_options(
        provider,
        "mcp-normalization",
        OpenTelemetryType::GenAi,
        nemo_relay_observability::otel::OpenTelemetrySubscriberOptions {
            promote_metadata_prefixes: vec!["mcp.method.name".into()],
            ..Default::default()
        },
    )
    .unwrap();
    for event in events.iter() {
        subscriber.subscriber()(event);
    }
    subscriber.force_flush().unwrap();
    let spans = exporter.get_finished_spans().unwrap();
    let tool = spans
        .iter()
        .find(|span| span.name == "execute_tool mcp__docs__search")
        .unwrap();
    let attrs = attr_map(&tool.attributes);
    assert_eq!(attrs["mcp.method.name"], "tools/call");
    assert_eq!(attrs["gen_ai.tool.call.id"], "mcp-call");
    assert!(!attrs.contains_key("server.address"));
    assert!(!attrs.contains_key("mcp.session.id"));
    if ["interrupted", "Interrupted", "Cancelled", "CANCELED"].contains(&ending) {
        assert!(matches!(tool.status, opentelemetry::trace::Status::Unset));
    }
    if ["failure", "mcp-error", "ERROR"].contains(&ending) {
        assert!(matches!(
            tool.status,
            opentelemetry::trace::Status::Error { .. }
        ));
    }
    subscriber.shutdown().unwrap();
}

/// Confirm that Full and OpenInference spans retain the tool failure status.
fn assert_mcp_failure_projections(events: &[Event]) {
    for projection in [OpenTelemetryType::Full, OpenTelemetryType::OpenInference] {
        let exporter = InMemorySpanExporterBuilder::new().build();
        let provider = opentelemetry_sdk::trace::SdkTracerProvider::builder()
            .with_simple_exporter(exporter.clone())
            .build();
        let subscriber = nemo_relay_plugin_host::exporter::opentelemetry_from_provider_with_type(
            provider,
            "tool-failure",
            projection,
        );
        for event in events.iter() {
            subscriber.subscriber()(event);
        }
        subscriber.force_flush().unwrap();
        let spans = exporter.get_finished_spans().unwrap();
        let tool = spans
            .iter()
            .find(|span| span.name.ends_with("mcp__docs__search"))
            .unwrap();
        assert!(matches!(
            tool.status,
            opentelemetry::trace::Status::Error { .. }
        ));
        subscriber.shutdown().unwrap();
    }
}

/// Send MCP hook fixtures through the real adapter and session manager.
async fn apply_mcp_harness_hooks(
    manager: &SessionManager,
    session_id: &str,
    kind: AgentKind,
    ending: &str,
) {
    let adapt = match kind {
        AgentKind::ClaudeCode => crate::agents::shared::adapters::claude_code::adapt,
        AgentKind::Codex => crate::agents::shared::adapters::codex::adapt,
        _ => unreachable!(),
    };
    let headers = HeaderMap::new();
    for hook in ["SessionStart", "PreToolUse", "PostToolUse", "SessionEnd"] {
        if ending == "post-only" && hook == "PreToolUse" {
            continue;
        }
        let hook = if matches!(ending, "failure" | "interrupted") && hook == "PostToolUse" {
            if kind == AgentKind::Codex {
                "toolFailed"
            } else {
                "PostToolUseFailure"
            }
        } else {
            hook
        };
        let outcome = adapt(
            json!({
                "session_id": session_id, "hook_event_name": hook,
                "tool_name": "mcp__docs__search", "tool_use_id": "mcp-call",
                "tool_input": {"query": "example"}, "is_interrupt": ending == "interrupted",
                "status": if ["Interrupted", "Cancelled", "CANCELED", "ERROR"].contains(&ending) {
                    Some(ending)
                } else { None },
                "tool_response": if ending == "mcp-error" {
                    json!({"isError": true, "content": [{"type": "text", "text": "fixture failure"}]})
                } else { json!({"ok": true}) },
            }),
            &headers,
        );
        manager
            .apply_events(&headers, outcome.events)
            .await
            .unwrap();
    }
}

fn assert_completion_marks_omitted_from_genai(events: &[Event]) {
    let exporter = InMemorySpanExporterBuilder::new().build();
    let provider = opentelemetry_sdk::trace::SdkTracerProvider::builder()
        .with_simple_exporter(exporter.clone())
        .build();
    let subscriber = nemo_relay_plugin_host::exporter::opentelemetry_from_provider_with_type(
        provider,
        "partial-hooks",
        OpenTelemetryType::GenAi,
    );
    for event in events {
        subscriber.subscriber()(event);
    }
    subscriber.force_flush().unwrap();
    assert!(
        exporter
            .get_finished_spans()
            .unwrap()
            .iter()
            .all(|span| !span.name.ends_with("_end_without_start")
                && !span.name.starts_with("execute_tool "))
    );
    subscriber.shutdown().unwrap();
}

fn orphan_tool(session: &str, id: &str) -> ToolEvent {
    ToolEvent {
        session_id: session.into(),
        agent_kind: AgentKind::Codex,
        event_name: "PostToolUse".into(),
        tool_call_id: id.into(),
        tool_name: "partial-test-tool".into(),
        subagent_id: None,
        arguments: json!({"secret": "request-secret"}),
        result: json!({"secret": "result-secret"}),
        status: Some("success".into()),
        payload: json!({}),
        metadata: json!({}),
    }
}

#[tokio::test]
async fn unmatched_completions_deduplicate_stable_ids_suppress_late_starts_and_leave_no_owner() {
    let session_id = "orphan-completions";
    let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
    let capture = captured.clone();
    register_filtered_session_subscriber(
        session_id,
        tracked_sessions(&[session_id]),
        Arc::new(move |event| capture.lock().unwrap().push(event.clone())),
    );
    let manager = SessionManager::new(session_test_config());
    let tool = orphan_tool(session_id, "call-1");
    let mut agent = session_event(session_id, "SessionEnd");
    agent.payload = json!({"agent_invocation_id": "agent-1", "completion": "done"});
    let mut turn = session_event(session_id, "Stop");
    turn.payload = json!({"turn_id": "turn-1", "completion": "done"});
    let subagent = SubagentEvent {
        session_id: session_id.into(),
        agent_kind: AgentKind::Codex,
        event_name: "SubagentStop".into(),
        subagent_id: "subagent-1".into(),
        payload: json!({"completion": "done"}),
        metadata: json!({}),
    };
    let endings = vec![
        NormalizedEvent::ToolEnded(tool.clone()),
        NormalizedEvent::AgentEnded(agent.clone()),
        NormalizedEvent::TurnEnded(turn.clone()),
        NormalizedEvent::SubagentEnded(subagent.clone()),
    ];
    for _ in 0..2 {
        manager
            .apply_authenticated_events(&HeaderMap::new(), endings.clone(), "client-a")
            .await
            .unwrap();
    }
    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::ToolStarted(tool.clone()),
                NormalizedEvent::AgentStarted(agent),
                NormalizedEvent::TurnStarted(turn),
                NormalizedEvent::SubagentStarted(subagent),
            ],
            "client-a",
        )
        .await
        .unwrap();
    assert!(manager.inner.lock().await.is_empty());
    assert!(manager.authenticated_owners.lock().await.is_empty());
    flush_subscribers().unwrap();
    {
        let events = captured.lock().unwrap();
        assert_eq!(
            events.len(),
            4,
            "one point-in-time mark per stable completion"
        );
        for event in events.iter() {
            assert_eq!(event.scope_category(), None);
            assert!(event.parent_uuid().is_none());
            assert_eq!(event.metadata().unwrap()["start_observed"], false);
            assert!(event.input().is_none());
            assert!(event.output().is_none());
        }
        assert_completion_marks_omitted_from_genai(&events);
    }
    // Stable identifiers are local to the authenticated owner.
    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::ToolEnded(tool)],
            "client-b",
        )
        .await
        .unwrap();
    let mut without_id = orphan_tool(session_id, "");
    without_id.metadata = json!({"tool_call_id_generated": true});
    let without_subagent_id = SubagentEvent {
        session_id: session_id.into(),
        agent_kind: AgentKind::ClaudeCode,
        event_name: "SubagentStop".into(),
        subagent_id: "subagent".into(),
        payload: json!({}),
        metadata: json!({"subagent_id_generated": true}),
    };
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::ToolEnded(without_id.clone()),
                NormalizedEvent::ToolEnded(without_id),
                NormalizedEvent::SubagentEnded(without_subagent_id.clone()),
                NormalizedEvent::SubagentEnded(without_subagent_id),
            ],
        )
        .await
        .unwrap();
    flush_subscribers().unwrap();
    assert_eq!(captured.lock().unwrap().len(), 9);
    deregister_subscriber(session_id).unwrap();
}

#[tokio::test]
async fn compound_stop_without_observed_start_emits_one_mark_and_keeps_no_session() {
    let manager = SessionManager::new(session_test_config());
    let payload = json!({"session_id": "compound-orphan-stop", "hook_event_name": "Stop", "generation_id": "gen-1"});
    let outcome = crate::agents::shared::adapters::claude_code::adapt(payload, &HeaderMap::new());
    assert!(
        outcome
            .events
            .iter()
            .any(|event| matches!(event, NormalizedEvent::TurnEnded(_)))
    );
    manager
        .apply_authenticated_events(&HeaderMap::new(), outcome.events, "client-a")
        .await
        .unwrap();
    assert!(manager.inner.lock().await.is_empty());
    assert!(manager.authenticated_owners.lock().await.is_empty());
}

#[tokio::test]
async fn unmatched_tool_completion_applies_tool_sanitizers_without_executing_tools() {
    use nemo_relay_runtime::api::registry::{
        deregister_tool_sanitize_request_guardrail, deregister_tool_sanitize_response_guardrail,
        register_tool_sanitize_request_guardrail, register_tool_sanitize_response_guardrail,
    };
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let session_id = "orphan-sanitizers";
    register_tool_sanitize_request_guardrail(
        session_id,
        1,
        Arc::new(|name, args| {
            Box::pin(async move {
                Ok(if name == "partial-test-tool" {
                    json!({"request": "redacted"})
                } else {
                    args
                })
            })
        }),
    )
    .unwrap();
    register_tool_sanitize_response_guardrail(
        session_id,
        1,
        Arc::new(|name, result| {
            Box::pin(async move {
                Ok(if name == "partial-test-tool" {
                    json!({"result": "redacted"})
                } else {
                    result
                })
            })
        }),
    )
    .unwrap();
    let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
    let capture = captured.clone();
    register_filtered_session_subscriber(
        session_id,
        tracked_sessions(&[session_id]),
        Arc::new(move |event| capture.lock().unwrap().push(event.clone())),
    );
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::ToolEnded(orphan_tool(
                session_id, "call-1",
            ))],
        )
        .await
        .unwrap();
    flush_subscribers().unwrap();
    deregister_tool_sanitize_request_guardrail(session_id).unwrap();
    deregister_tool_sanitize_response_guardrail(session_id).unwrap();
    let events = captured.lock().unwrap();
    assert_eq!(events.len(), 1);
    assert_eq!(
        events[0].data().unwrap()["arguments"],
        json!({"request": "redacted"})
    );
    assert_eq!(
        events[0].data().unwrap()["result"],
        json!({"result": "redacted"})
    );
    assert!(
        !serde_json::to_string(&*events)
            .unwrap()
            .contains("request-secret")
    );
    deregister_subscriber(session_id).unwrap();
}

#[tokio::test]
async fn unmatched_turn_end_closes_tools_outside_a_turn_and_allows_idle_shutdown() {
    let session_id = "pi-unmatched-turn-cleanup";
    let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
    let capture = captured.clone();
    register_filtered_session_subscriber(
        session_id,
        tracked_sessions(&[session_id]),
        Arc::new(move |event| capture.lock().unwrap().push(event.clone())),
    );
    let manager = SessionManager::new(session_test_config());
    for payload in [
        json!({"hook_event_name": "session_start", "reason": "startup"}),
        json!({"hook_event_name": "user_bash", "tool_call_id": "shell-1",
            "tool_name": "user_bash", "input": {"command": "git status"}}),
    ] {
        let mut payload = payload;
        payload["session_id"] = json!(session_id);
        apply_pi_hook(&manager, payload).await;
    }
    assert!(manager.has_open_sessions().await);
    assert!(
        manager.inner.lock().await[session_id]
            .root_turn
            .handle()
            .is_none()
    );
    apply_pi_hook(
        &manager,
        json!({"session_id": session_id, "hook_event_name": "turn_end"}),
    )
    .await;
    assert!(!manager.has_open_sessions().await);
    assert!(manager.test_contains_session(session_id).await);
    flush_subscribers().unwrap();
    {
        let events = captured.lock().unwrap();
        let tool_end = events
            .iter()
            .position(|event| {
                event.name() == "user_bash" && event.scope_category() == Some(ScopeCategory::End)
            })
            .unwrap();
        let mark = events
            .iter()
            .position(|event| event.name() == "turn_end_without_start")
            .unwrap();
        assert!(tool_end < mark);
        assert_eq!(events[mark].metadata().unwrap()["start_observed"], false);
    }
    manager.close_all("test_complete").await.unwrap();
    deregister_subscriber(session_id).unwrap();
}

#[tokio::test]
async fn identical_completion_ids_from_different_harnesses_remain_independent() {
    let session_id = "cross-harness-completions";
    let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
    let capture = captured.clone();
    register_filtered_session_subscriber(
        session_id,
        tracked_sessions(&[session_id]),
        Arc::new(move |event| capture.lock().unwrap().push(event.clone())),
    );
    let manager = SessionManager::new(session_test_config());
    for kind in [AgentKind::Codex, AgentKind::ClaudeCode] {
        let mut event = session_event(session_id, "SessionEnd");
        event.agent_kind = kind;
        event.payload = json!({"agent_invocation_id": "same-invocation"});
        manager
            .apply_authenticated_events(
                &HeaderMap::new(),
                vec![NormalizedEvent::AgentEnded(event)],
                "owner",
            )
            .await
            .unwrap();
    }
    flush_subscribers().unwrap();
    assert_eq!(captured.lock().unwrap().len(), 2);
    assert!(manager.authenticated_owners.lock().await.is_empty());
    deregister_subscriber(session_id).unwrap();
}

/// Codex's native child hooks share the root session ID. Exercise that wire shape, including
/// a delayed child prompt after the parent's Stop and overlapping sibling turns.
#[tokio::test]
async fn codex_native_delegation_exports_bounded_owned_task_traces() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    for child_count in [1, 2] {
        let subscriber_name = "cli-codex-native-task-lineage-test";
        let _ = deregister_subscriber(subscriber_name);
        let (subscriber, exporter) = make_openinference_test_subscriber("codex-task-lineage");
        subscriber.register(subscriber_name).unwrap();
        let manager = SessionManager::new(session_test_config());
        for name in ["SessionStart", "UserPromptSubmit"] {
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": "native-root", "hook_event_name": name, "prompt": "inspect files"
                }),
            )
            .await;
        }
        for index in 0..child_count {
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": "native-root", "hook_event_name": "SubagentStart",
                    "agent_id": format!("native-child-{index}"), "agent_type": "explorer"
                }),
            )
            .await;
        }
        let task_uuid = {
            let sessions = manager.inner.lock().await;
            let root = sessions.get("native-root").unwrap();
            let task = root.task_scope.as_ref().unwrap();
            assert_eq!(active_turn_scope(root).parent_uuid, Some(task.uuid));
            for child in root.subagents.values() {
                assert_eq!(child.scope_handle.parent_uuid, Some(task.uuid));
            }
            task.uuid
        };
        // A parent's turn can end before the child's first prompt. Its agent and identity survive.
        apply_owned_codex_hook(
            &manager,
            json!({
                "session_id": "native-root", "hook_event_name": "Stop"
            }),
        )
        .await;
        assert!(manager.has_open_sessions().await);
        for index in 0..child_count {
            let id = format!("native-child-{index}");
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": "native-root", "hook_event_name": "UserPromptSubmit",
                    "agent_id": id, "prompt": "read files"
                }),
            )
            .await;
            let child_turn = {
                let sessions = manager.inner.lock().await;
                let root = sessions.get("native-root").unwrap();
                assert!(
                    root.root_turn.handle().is_none(),
                    "child prompt must not invent a parent turn"
                );
                assert_eq!(root.task_scope.as_ref().unwrap().uuid, task_uuid);
                let turn = root
                    .subagents
                    .get(&id)
                    .unwrap()
                    .child_turn
                    .as_ref()
                    .unwrap();
                assert_eq!(
                    turn.parent_uuid,
                    Some(root.subagents.get(&id).unwrap().scope_handle.uuid)
                );
                turn.uuid
            };
            let child_llm = manager
                .start_llm(
                    &HeaderMap::new(),
                    LlmGatewayStart {
                        session_id: Some("native-root".into()),
                        subagent_id: Some(id.clone()),
                        ..llm_start()
                    },
                )
                .await
                .unwrap();
            assert_eq!(child_llm.owner_subagent_id.as_deref(), Some(id.as_str()));
            assert_eq!(child_llm.handle.parent_uuid, Some(child_turn));
            manager
                .end_llm(
                    child_llm,
                    json!({"output_text": "read README.md"}),
                    json!({}),
                )
                .await
                .unwrap();
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": "native-root", "hook_event_name": "PreToolUse", "agent_id": id,
                    "tool_call_id": format!("read-{index}"), "tool_name": "Bash",
                    "tool_input": { "command": "cat README.md" }
                }),
            )
            .await;
            {
                let sessions = manager.inner.lock().await;
                let root = sessions.get("native-root").unwrap();
                let tool = root.tools.get(&format!("read-{index}")).unwrap();
                assert_eq!(tool.handle.parent_uuid, Some(child_turn));
                assert_eq!(
                    tool.handle.metadata.as_ref().unwrap()["tool_correlation_status"],
                    "explicit"
                );
                assert_eq!(tool.owner_subagent_id.as_deref(), Some(id.as_str()));
            }
        }
        // Superseding a parent turn must retain parallel child turns and their open tools.
        for prompt in ["wait for children", "synthesize findings"] {
            apply_owned_codex_hook(&manager, json!({
                "session_id": "native-root", "hook_event_name": "UserPromptSubmit", "prompt": prompt
            })).await;
        }
        {
            let sessions = manager.inner.lock().await;
            let root = sessions.get("native-root").unwrap();
            assert_eq!(root.tools.len(), child_count);
            assert_eq!(
                root.subagents
                    .values()
                    .filter(|subagent| subagent.child_turn.is_some())
                    .count(),
                child_count
            );
            assert_eq!(root.task_scope.as_ref().unwrap().uuid, task_uuid);
        }
        apply_owned_codex_hook(&manager, json!({
            "session_id": "native-root", "hook_event_name": "PreToolUse", "agent_id": "native-root",
            "tool_name": "wait_agent", "tool_call_id": "parent-wait", "tool_input": {}
        })).await;
        {
            let sessions = manager.inner.lock().await;
            let root = sessions.get("native-root").unwrap();
            let wait = root.tools.get("parent-wait").unwrap();
            assert_eq!(wait.owner_subagent_id, None);
            assert_eq!(wait.handle.parent_uuid, Some(active_turn_uuid(root)));
        }
        // Native root identity keeps the call on the root while the children are still live.
        let mut synthesis = llm_start();
        synthesis.session_id = Some("native-root".into());
        synthesis.request.content = json!({ "client_metadata": {
            "x-codex-installation-id": "test-installation", "thread_id": "native-root"
        }, "input": "synthesize findings" });
        let synthesis = manager
            .start_llm(&HeaderMap::new(), synthesis)
            .await
            .unwrap();
        let parent_turn = {
            let sessions = manager.inner.lock().await;
            active_turn_uuid(sessions.get("native-root").unwrap())
        };
        assert_eq!(synthesis.owner_subagent_id, None);
        assert_eq!(synthesis.handle.parent_uuid, Some(parent_turn));
        manager
            .end_llm(synthesis, json!({"output_text": "findings"}), json!({}))
            .await
            .unwrap();
        for index in (0..child_count).rev() {
            let id = format!("native-child-{index}");
            // Stop must close a dropped child tool end, then its turn, leaving siblings intact.
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": "native-root", "hook_event_name": "Stop", "agent_id": id
                }),
            )
            .await;
            {
                let sessions = manager.inner.lock().await;
                let root = sessions.get("native-root").unwrap();
                assert_eq!(active_turn_uuid(root), parent_turn);
                assert!(
                    root.subagents
                        .get(&id)
                        .is_none_or(|subagent| subagent.child_turn.is_none())
                );
                assert!(root.subagents.contains_key(&id));
                assert!(!root.tools.contains_key(&format!("read-{index}")));
            }
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": "native-root", "hook_event_name": "SubagentStop", "agent_id": id,
                    "status": if index == 0 { "completed" } else { "failed" }
                }),
            )
            .await;
        }
        apply_owned_codex_hook(
            &manager,
            json!({
                "session_id": "native-root", "hook_event_name": "Stop"
            }),
        )
        .await;
        {
            let sessions = manager.inner.lock().await;
            let root = sessions.get("native-root").unwrap();
            assert!(root.task_scope.is_none());
            assert!(root.root_turn.handle().is_none());
            assert!(
                root.subagents
                    .values()
                    .all(|subagent| subagent.child_turn.is_none())
            );
            assert!(root.subagents.is_empty());
            assert!(root.tools.is_empty());
        }
        assert!(!manager.has_open_sessions().await);
        flush_subscribers().unwrap();
        subscriber.force_flush().unwrap();
        let spans = exporter.get_finished_spans().unwrap();
        let trace_ids: HashSet<_> = spans
            .iter()
            .map(|span| span.span_context.trace_id())
            .collect();
        assert_eq!(
            trace_ids.len(),
            1,
            "delegated work must export one trace: {:?}",
            spans
                .iter()
                .map(|s| (
                    &s.name,
                    s.span_context.trace_id(),
                    s.span_context.span_id(),
                    s.parent_span_id
                ))
                .collect::<Vec<_>>()
        );
        let span_ids: HashSet<_> = spans
            .iter()
            .map(|span| span.span_context.span_id())
            .collect();
        for span in &spans {
            assert!(
                span.parent_span_id == opentelemetry::trace::SpanId::INVALID
                    || span_ids.contains(&span.parent_span_id),
                "{} references an unexported parent",
                span.name
            );
        }
        assert_eq!(spans.iter().filter(|s| s.name == "codex-task").count(), 1);
        assert_eq!(
            spans.iter().filter(|s| s.name == "Bash").count(),
            child_count
        );
        for span in spans.iter().filter(|span| span.name == "codex-turn") {
            let attrs = attr_map(&span.attributes);
            let metadata: Value = serde_json::from_str(&attrs["metadata"]).unwrap();
            if metadata.get("subagent_id").is_some() {
                assert_eq!(metadata["hook_event_name"], "Stop");
            }
        }
        let first_trace = *trace_ids.iter().next().unwrap();
        // An unrelated prompt on the same durable session opens a fresh task and trace.
        for name in ["UserPromptSubmit", "Stop"] {
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": "native-root", "hook_event_name": name, "prompt": "new task"
                }),
            )
            .await;
        }
        flush_subscribers().unwrap();
        subscriber.force_flush().unwrap();
        let spans = exporter.get_finished_spans().unwrap();
        let tasks: Vec<_> = spans.iter().filter(|s| s.name == "codex-task").collect();
        assert_eq!(tasks.len(), 2);
        assert!(
            tasks
                .iter()
                .any(|s| s.span_context.trace_id() != first_trace)
        );
        manager.close_all("test_shutdown").await.unwrap();
        assert!(subscriber.deregister(subscriber_name).unwrap());
    }
}

/// Adapt and apply native Codex hooks through the authenticated lineage test owner.
async fn apply_owned_codex_hook(manager: &SessionManager, payload: Value) {
    let outcome = crate::agents::shared::adapters::codex::adapt(payload, &HeaderMap::new());
    manager
        .apply_authenticated_events(&HeaderMap::new(), outcome.events, "lineage-owner")
        .await
        .unwrap();
}

/// A result closes a call only if its MCP call ID and owning agent match.
#[tokio::test]
async fn codex_gateway_results_recover_missing_mcp_completions_by_id_and_owner() {
    for child_request in [false, true] {
        let session_id = if child_request {
            "mcp-recovery-child"
        } else {
            "mcp-recovery-root"
        };
        let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
        let capture = Arc::clone(&captured);
        register_filtered_session_subscriber(
            session_id,
            tracked_sessions(&[session_id]),
            Arc::new(move |event| capture.lock().unwrap().push(event.clone())),
        );
        let manager = SessionManager::new(session_test_config());
        apply_owned_codex_hook(
            &manager,
            json!({
                "session_id": session_id, "hook_event_name": "UserPromptSubmit",
            }),
        )
        .await;
        for id in ["root-call", "other-call", "shell-call", "success-call"] {
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": session_id, "hook_event_name": "PreToolUse", "tool_use_id": id,
                    "tool_name": if id == "shell-call" { "Bash" } else { "mcp__fixture__tool" },
                    "tool_input": {"id": id},
                }),
            )
            .await;
        }
        apply_owned_codex_hook(&manager, json!({
            "session_id": session_id, "hook_event_name": "PostToolUse", "tool_use_id": "success-call",
            "tool_name": "mcp__fixture__tool", "tool_input": {"id": "success-call"},
            "tool_response": {"isError": false}, "status": "success",
        })).await;
        apply_owned_codex_hook(
            &manager,
            json!({
                "session_id": session_id, "hook_event_name": "SubagentStart", "agent_id": "child",
            }),
        )
        .await;
        for id in ["child-call", "child-other-call"] {
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": session_id, "hook_event_name": "PreToolUse", "agent_id": "child",
                    "tool_use_id": id, "tool_name": "mcp__fixture__tool", "tool_input": {},
                }),
            )
            .await;
        }
        // Codex sends the result to the model but skips PostToolUse on failure.
        // The request has results from both agents. Only the agent making this
        // request can close its calls.
        let mut start = llm_start_with_content(
            session_id,
            "openai.responses",
            "gpt-test",
            json!({
                "client_metadata": {"thread_id": session_id, "x-codex-installation-id": "fixture"},
                "input": [
                    {"type": "function_call_output", "call_id": "root-call", "output": "error: fixture failed"},
                    {"type": "function_call_output", "call_id": "child-call", "output": "error: fixture failed"},
                    {"type": "function_call_output", "call_id": "shell-call", "output": "process still running"},
                    {"type": "function_call_output", "call_id": "success-call", "output": "ok"},
                    {"type": "function_call_output", "call_id": "unmatched", "output": "ok"},
                    {"type": "function_call_output", "call_id": "other-call"},
                ],
            }),
        );
        if child_request {
            start.subagent_id = Some("child".into());
        }
        let recovered = if child_request {
            "child-call"
        } else {
            "root-call"
        };
        let retained = if child_request {
            "root-call"
        } else {
            "child-call"
        };
        for _ in 0..2 {
            let prep = manager
                .prepare_gateway_call(&HeaderMap::new(), start.clone())
                .await
                .unwrap();
            {
                let sessions = manager.inner.lock().await;
                let session = &sessions[session_id];
                assert!(!session.tools.contains_key(recovered));
                for id in [retained, "shell-call", "other-call", "child-other-call"] {
                    assert!(session.tools.contains_key(id));
                }
            }
            manager
                .finish_gateway_call(&prep.context, prep.session_finish)
                .await;
        }
        // A late end hook must not close the child's other call with the same arguments.
        // A repeated start hook must not reopen the recovered span.
        for hook in ["PreToolUse", "PostToolUse"] {
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": session_id, "hook_event_name": hook,
                    "agent_id": if child_request { Some("child") } else { None },
                    "tool_use_id": recovered, "tool_name": "mcp__fixture__tool", "tool_input": {},
                    "tool_response": {"isError": true},
                }),
            )
            .await;
        }
        {
            let sessions = manager.inner.lock().await;
            assert!(!sessions[session_id].tools.contains_key(recovered));
            assert!(sessions[session_id].tools.contains_key("child-other-call"));
        }
        flush_subscribers().unwrap();
        {
            let events = captured.lock().unwrap();
            let ends: Vec<_> = events
                .iter()
                .filter(|event| {
                    event.tool_call_id() == Some(recovered)
                        && event.scope_category() == Some(ScopeCategory::End)
                })
                .collect();
            assert_eq!(ends.len(), 1);
            let metadata = ends[0].metadata().unwrap();
            let raw_atof = serde_json::to_value(ends[0]).unwrap();
            assert_eq!(raw_atof["metadata"]["tool_completion_outcome"], "unknown");
            assert_eq!(metadata["tool_completion_source"], "gateway_request");
            assert_eq!(metadata["tool_completion_outcome"], "unknown");
            assert_eq!(metadata["tool_completion_timing"], "upper_bound");
            assert!(metadata.get("otel.status_code").is_none());
            assert!(metadata.get("error.type").is_none());
            // Successful calls keep their original end event and timing.
            assert_eq!(
                events
                    .iter()
                    .filter(|event| event.tool_call_id() == Some("success-call")
                        && event.scope_category() == Some(ScopeCategory::End))
                    .count(),
                1
            );
        }
        manager.close_all("test_shutdown").await.unwrap();
        flush_subscribers().unwrap();
        let events = captured.lock().unwrap();
        let incomplete = events
            .iter()
            .find(|event| {
                event.tool_call_id() == Some(retained)
                    && event.scope_category() == Some(ScopeCategory::End)
            })
            .unwrap();
        assert_eq!(
            incomplete.metadata().unwrap()["tool_completion_outcome"],
            "incomplete"
        );
        assert!(
            incomplete
                .metadata()
                .unwrap()
                .get("otel.status_code")
                .is_none()
        );
        assert_eq!(
            events
                .iter()
                .filter(|event| event.tool_call_id() == Some(recovered)
                    && event.scope_category() == Some(ScopeCategory::End))
                .count(),
            1
        );
        let exporter = InMemorySpanExporterBuilder::new().build();
        let provider = opentelemetry_sdk::trace::SdkTracerProvider::builder()
            .with_simple_exporter(exporter.clone())
            .build();
        let subscriber = nemo_relay_plugin_host::exporter::opentelemetry_from_provider_with_type(
            provider,
            "mcp-recovery",
            OpenTelemetryType::GenAi,
        );
        for event in events.iter() {
            subscriber.subscriber()(event);
        }
        subscriber.force_flush().unwrap();
        let spans = exporter.get_finished_spans().unwrap();
        let recovered_span = spans
            .iter()
            .find(|span| {
                attr_map(&span.attributes)
                    .get("gen_ai.tool.call.id")
                    .is_some_and(|id| id == recovered)
            })
            .unwrap();
        assert!(matches!(
            recovered_span.status,
            opentelemetry::trace::Status::Unset
        ));
        subscriber.shutdown().unwrap();
        deregister_subscriber(session_id).unwrap();
    }
}

/// Verify retained delegation closes on inactivity, shutdown, or final parent completion.
#[tokio::test]
async fn codex_retained_delegation_closes_on_timeout_and_shutdown() {
    for reason in [
        "idle_timeout",
        "gateway_shutdown",
        "parent_stop_after_child_end",
    ] {
        let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
        let capture = Arc::clone(&captured);
        register_filtered_session_subscriber(
            reason,
            tracked_sessions(&["cleanup-root"]),
            Arc::new(move |event| capture.lock().unwrap().push(event.clone())),
        );
        let manager = SessionManager::new(session_test_config());
        for name in ["SessionStart", "UserPromptSubmit"] {
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": "cleanup-root", "hook_event_name": name
                }),
            )
            .await;
        }
        apply_owned_codex_hook(&manager, json!({
            "session_id": "cleanup-root", "hook_event_name": "SubagentStart", "agent_id": "cleanup-child"
        })).await;
        apply_owned_codex_hook(
            &manager,
            json!({
                "session_id": "cleanup-root", "hook_event_name": "Stop"
            }),
        )
        .await;
        apply_owned_codex_hook(&manager, json!({
            "session_id": "cleanup-root", "hook_event_name": "UserPromptSubmit", "agent_id": "cleanup-child"
        })).await;
        let wrong_owner = crate::agents::shared::adapters::codex::adapt(
            json!({
                "session_id": "cleanup-root", "hook_event_name": "UserPromptSubmit", "agent_id": "cleanup-child"
            }),
            &HeaderMap::new(),
        );
        assert!(matches!(
            manager
                .apply_authenticated_events(&HeaderMap::new(), wrong_owner.events, "other-owner")
                .await,
            Err(CliError::Unauthorized(_))
        ));
        let child_turn_uuid = {
            let sessions = manager.inner.lock().await;
            sessions["cleanup-root"].subagents["cleanup-child"]
                .child_turn
                .as_ref()
                .unwrap()
                .uuid
        };
        if reason == "idle_timeout" {
            assert_eq!(
                manager
                    .close_idle_sessions_at(
                        Instant::now() + AGENT_IDLE_TIMEOUT + Duration::from_secs(1),
                        AGENT_IDLE_TIMEOUT,
                        reason
                    )
                    .await
                    .unwrap(),
                1
            );
            let sessions = manager.inner.lock().await;
            let root = sessions.get("cleanup-root").unwrap();
            assert!(root.task_scope.is_none());
            assert!(root.subagents.is_empty());
            drop(sessions);
            flush_subscribers().unwrap();
            assert_eq!(
                captured
                    .lock()
                    .unwrap()
                    .iter()
                    .filter(|event| {
                        event.uuid() == child_turn_uuid
                            && event.scope_category() == Some(ScopeCategory::End)
                    })
                    .count(),
                1
            );
        } else if reason == "gateway_shutdown" {
            manager.close_all(reason).await.unwrap();
            assert!(!manager.test_contains_session("cleanup-root").await);
        } else {
            apply_owned_codex_hook(&manager, json!({
                "session_id": "cleanup-root", "hook_event_name": "SubagentStop", "agent_id": "cleanup-child"
            })).await;
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": "cleanup-root", "hook_event_name": "Stop"
                }),
            )
            .await;
            let sessions = manager.inner.lock().await;
            assert!(sessions.get("cleanup-root").unwrap().task_scope.is_none());
        }
        assert!(!manager.has_open_sessions().await);
        deregister_subscriber(reason).unwrap();
    }
}

/// Verify authenticated sequential child aliases retain one task while awaiting parent synthesis.
#[tokio::test]
async fn codex_sequential_child_aliases_survive_parent_turn_closure() {
    let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
    let capture = Arc::clone(&captured);
    let subscriber_name = "aliased-child-session-end";
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| capture.lock().unwrap().push(event.clone())),
    )
    .unwrap();
    let subscriber_cleanup = SessionSubscriberCleanup(subscriber_name);
    let manager = SessionManager::new(session_test_config());
    start_authenticated_codex_alias(&manager).await;
    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::TurnEnded(codex_session_event(
                "parent-thread",
                "Stop",
                json!({}),
            ))],
            "client-a",
        )
        .await
        .unwrap();
    let task_uuid = {
        let sessions = manager.inner.lock().await;
        let parent = sessions.get("parent-thread").unwrap();
        assert!(parent.root_turn.handle().is_none());
        parent.task_scope.as_ref().unwrap().uuid
    };
    assert!(has_alignment_alias(&manager, "child-thread").await);
    for child in ["child-thread", "next-child"] {
        if child == "next-child" {
            manager
                .apply_authenticated_events(
                    &HeaderMap::new(),
                    vec![NormalizedEvent::AgentStarted(SessionEvent {
                        session_id: child.into(),
                        agent_kind: AgentKind::Codex,
                        event_name: "SessionStart".into(),
                        payload: json!({ "source": {"subagent": {"thread_spawn": {
                            "parent_thread_id": "parent-thread"
                        }}}}),
                        metadata: json!({}),
                    })],
                    "client-a",
                )
                .await
                .unwrap();
        }
        manager
            .apply_authenticated_events(
                &HeaderMap::new(),
                vec![NormalizedEvent::PromptSubmitted(codex_session_event(
                    child,
                    "UserPromptSubmit",
                    json!({}),
                ))],
                "client-a",
            )
            .await
            .unwrap();
        let turn_uuid = {
            let sessions = manager.inner.lock().await;
            let parent = sessions.get("parent-thread").unwrap();
            assert!(parent.root_turn.handle().is_none());
            assert_eq!(
                parent
                    .subagents
                    .get(child)
                    .unwrap()
                    .scope_handle
                    .parent_uuid,
                Some(task_uuid)
            );
            parent
                .subagents
                .get(child)
                .unwrap()
                .child_turn
                .as_ref()
                .unwrap()
                .uuid
        };
        let call = manager
            .start_llm(
                &HeaderMap::new(),
                LlmGatewayStart {
                    session_id: Some(child.into()),
                    ..llm_start()
                },
            )
            .await
            .unwrap();
        assert_eq!(call.handle.parent_uuid, Some(turn_uuid));
        assert_eq!(call.owner_subagent_id.as_deref(), Some(child));
        manager
            .end_llm(call, json!({"output_text":"done"}), json!({}))
            .await
            .unwrap();
        flush_subscribers().unwrap();
        assert_eq!(
            captured
                .lock()
                .unwrap()
                .iter()
                .filter(|event| {
                    event.uuid() == turn_uuid && event.scope_category() == Some(ScopeCategory::End)
                })
                .count(),
            0,
            "model completion must leave the child's turn open until SessionEnd"
        );
        manager
            .apply_authenticated_events(
                &HeaderMap::new(),
                vec![NormalizedEvent::AgentEnded(codex_session_event(
                    child,
                    "SessionEnd",
                    json!({}),
                ))],
                "client-a",
            )
            .await
            .unwrap();
        assert!(!has_alignment_alias(&manager, child).await);
        let sessions = manager.inner.lock().await;
        let parent = sessions.get("parent-thread").unwrap();
        assert!(parent.subagents.is_empty());
        assert_eq!(parent.task_scope.as_ref().unwrap().uuid, task_uuid);
        drop(sessions);
        flush_subscribers().unwrap();
        assert_eq!(
            captured
                .lock()
                .unwrap()
                .iter()
                .filter(|event| {
                    event.uuid() == turn_uuid && event.scope_category() == Some(ScopeCategory::End)
                })
                .count(),
            1,
            "SessionEnd must close this child's turn before the next child starts"
        );
    }
    assert!(
        manager.has_open_sessions().await,
        "awaiting synthesis must keep the sidecar active"
    );
    // A task awaiting parent synthesis is still bounded by the idle sweeper.
    assert_eq!(
        manager
            .close_idle_sessions_at(
                Instant::now() + AGENT_IDLE_TIMEOUT + Duration::from_secs(1),
                AGENT_IDLE_TIMEOUT,
                "idle_timeout"
            )
            .await
            .unwrap(),
        1
    );
    assert!(!manager.has_open_sessions().await);
    let sessions = manager.inner.lock().await;
    assert!(sessions.get("parent-thread").unwrap().task_scope.is_none());
    drop(subscriber_cleanup);
}

/// Verify parent synthesis after all child completions exports in the original task trace.
#[tokio::test]
async fn codex_synthesis_prompt_after_children_finish_preserves_task_trace() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let name = "cli-codex-post-child-synthesis";
    let _ = deregister_subscriber(name);
    let (subscriber, exporter) = make_openinference_test_subscriber("codex-synthesis");
    subscriber.register(name).unwrap();
    let manager = SessionManager::new(session_test_config());
    for event in ["SessionStart", "UserPromptSubmit"] {
        apply_owned_codex_hook(
            &manager,
            json!({
                "session_id": "synthesis-root", "hook_event_name": event
            }),
        )
        .await;
    }
    for child in ["first", "second"] {
        apply_owned_codex_hook(&manager, json!({
            "session_id": "synthesis-root", "hook_event_name": "SubagentStart", "agent_id": child
        })).await;
    }
    let task = manager.inner.lock().await["synthesis-root"]
        .task_scope
        .as_ref()
        .unwrap()
        .uuid;
    apply_owned_codex_hook(
        &manager,
        json!({
            "session_id": "synthesis-root", "hook_event_name": "Stop"
        }),
    )
    .await;
    apply_owned_codex_hook(
        &manager,
        json!({
            "session_id": "synthesis-root", "hook_event_name": "PreCompact", "agent_id": "first"
        }),
    )
    .await;
    {
        let sessions = manager.inner.lock().await;
        let root = &sessions["synthesis-root"];
        assert!(root.root_turn.handle().is_none());
        assert!(root.task_awaiting_synthesis);
    }
    for child in ["second", "first"] {
        apply_owned_codex_hook(
            &manager,
            json!({
                "session_id": "synthesis-root", "hook_event_name": "SubagentStop", "agent_id": child
            }),
        )
        .await;
    }
    assert!(manager.has_open_sessions().await);
    apply_owned_codex_hook(&manager, json!({
        "session_id": "synthesis-root", "hook_event_name": "UserPromptSubmit", "prompt": "synthesize findings"
    })).await;
    {
        let sessions = manager.inner.lock().await;
        let root = &sessions["synthesis-root"];
        assert_eq!(root.task_scope.as_ref().unwrap().uuid, task);
        assert_eq!(active_turn_scope(root).parent_uuid, Some(task));
        assert!(!root.task_awaiting_synthesis);
    }
    apply_owned_codex_hook(
        &manager,
        json!({
            "session_id": "synthesis-root", "hook_event_name": "Stop"
        }),
    )
    .await;
    assert!(
        manager.inner.lock().await["synthesis-root"]
            .task_scope
            .is_none()
    );
    assert!(!manager.has_open_sessions().await);
    flush_subscribers().unwrap();
    subscriber.force_flush().unwrap();
    let spans = exporter.get_finished_spans().unwrap();
    assert_eq!(
        spans
            .iter()
            .filter(|span| span.name == "codex-task")
            .count(),
        1
    );
    assert_eq!(
        spans
            .iter()
            .map(|span| span.span_context.trace_id())
            .collect::<HashSet<_>>()
            .len(),
        1
    );
    assert!(subscriber.deregister(name).unwrap());
}

/// Verify abandoned tools eventually expire at sweeps and parent boundaries despite parent activity.
#[tokio::test]
async fn codex_abandoned_child_tools_expire_without_parent_idle() {
    for boundary in [
        "UserPromptSubmit",
        "Stop",
        "Stop_without_turn",
        "idle_sweep",
        "idle_sweep_without_turn",
    ] {
        let manager = SessionManager::new(session_test_config());
        start_authenticated_codex_alias(&manager).await;
        let task = manager.inner.lock().await["parent-thread"]
            .task_scope
            .as_ref()
            .unwrap()
            .uuid;
        let tool = ToolEvent {
            session_id: "parent-thread".into(),
            agent_kind: AgentKind::Codex,
            event_name: "PreToolUse".into(),
            tool_call_id: "abandoned".into(),
            tool_name: "Bash".into(),
            subagent_id: Some("child-thread".into()),
            arguments: json!({"command": "read files"}),
            result: Value::Null,
            status: None,
            payload: json!({}),
            metadata: json!({}),
        };
        manager
            .apply_authenticated_events(
                &HeaderMap::new(),
                vec![NormalizedEvent::ToolStarted(tool)],
                "client-a",
            )
            .await
            .unwrap();
        if boundary.ends_with("without_turn") {
            manager
                .apply_authenticated_events(
                    &HeaderMap::new(),
                    vec![NormalizedEvent::TurnEnded(codex_session_event(
                        "parent-thread",
                        "Stop",
                        json!({}),
                    ))],
                    "client-a",
                )
                .await
                .unwrap();
        }
        // No PostToolUse, Stop, or SubagentStop ever arrives for this child. Advance the
        // cleanup clock instead of subtracting an hour from a freshly booted Windows clock.
        // Parent activity stays recent, so only the child's clock can expire its scope and tool.
        let cleanup_at = Instant::now() + CODEX_TOOL_IDLE_TIMEOUT + Duration::from_secs(1);
        manager
            .inner
            .lock()
            .await
            .get_mut("parent-thread")
            .unwrap()
            .last_activity = cleanup_at;
        assert_eq!(
            manager
                .close_idle_sessions_at(cleanup_at, AGENT_IDLE_TIMEOUT, "idle_timeout")
                .await
                .unwrap(),
            1
        );
        if !boundary.starts_with("idle_sweep") {
            let event = codex_session_event(
                "parent-thread",
                if boundary == "Stop_without_turn" {
                    "Stop"
                } else {
                    boundary
                },
                json!({}),
            );
            let event = if boundary.starts_with("Stop") {
                NormalizedEvent::TurnEnded(event)
            } else {
                NormalizedEvent::PromptSubmitted(event)
            };
            manager
                .apply_authenticated_events(&HeaderMap::new(), vec![event], "client-a")
                .await
                .unwrap();
        }
        assert!(!has_alignment_alias(&manager, "child-thread").await);
        {
            let sessions = manager.inner.lock().await;
            let root = &sessions["parent-thread"];
            assert!(root.subagents.is_empty());

            assert!(root.tools.is_empty());
            assert!(root.subagents.is_empty());
            assert!(!root.task_awaiting_synthesis);
            if boundary == "UserPromptSubmit" {
                assert_ne!(root.task_scope.as_ref().unwrap().uuid, task);
            }
        }
        if boundary != "UserPromptSubmit" {
            manager
                .apply_authenticated_events(
                    &HeaderMap::new(),
                    vec![NormalizedEvent::PromptSubmitted(codex_session_event(
                        "parent-thread",
                        "UserPromptSubmit",
                        json!({}),
                    ))],
                    "client-a",
                )
                .await
                .unwrap();
            assert_ne!(
                manager.inner.lock().await["parent-thread"]
                    .task_scope
                    .as_ref()
                    .unwrap()
                    .uuid,
                task
            );
        }
        manager.close_all("test_shutdown").await.unwrap();
    }
}

/// Verify the longer tool timeout still bounds abandoned delegation after parent Stop.
#[tokio::test]
async fn codex_idle_sweeper_closes_abandoned_tools_after_parent_stop() {
    let manager = SessionManager::new(session_test_config());
    for event in ["UserPromptSubmit", "SubagentStart", "PreToolUse", "Stop"] {
        apply_owned_codex_hook(&manager, json!({
            "session_id": "idle-root", "hook_event_name": event,
            "agent_id": if event == "SubagentStart" || event == "PreToolUse" { "idle-child" } else { "idle-root" },
            "tool_call_id": "abandoned", "tool_name": "Bash", "tool_input": {"command": "sleep 60"}
        })).await;
    }
    assert_eq!(
        manager
            .close_idle_sessions_at(
                Instant::now() + CODEX_TOOL_IDLE_TIMEOUT + Duration::from_secs(1),
                AGENT_IDLE_TIMEOUT,
                "idle_timeout"
            )
            .await
            .unwrap(),
        1
    );
    assert!(!manager.has_open_sessions().await);
    if let Some(root) = manager.inner.lock().await.get("idle-root") {
        assert!(root.task_scope.is_none());
        assert!(root.tools.is_empty());
        assert!(root.subagents.is_empty());
    }
}

/// Verify stale-child cleanup preserves recently active siblings and in-flight gateway requests.
#[tokio::test]
async fn codex_stale_child_cleanup_preserves_live_siblings_and_gateway_calls() {
    for boundary in ["Stop", "idle_sweep"] {
        let manager = SessionManager::new(session_test_config());
        apply_owned_codex_hook(
            &manager,
            json!({
                "session_id": "activity-root", "hook_event_name": "UserPromptSubmit"
            }),
        )
        .await;
        for child in ["stale", "live"] {
            for event in ["SubagentStart", "UserPromptSubmit", "PreToolUse"] {
                apply_owned_codex_hook(&manager, json!({
                "session_id": "activity-root", "hook_event_name": event, "agent_id": child,
                "tool_call_id": child, "tool_name": "Bash", "tool_input": {"command": "read files"}
            })).await;
            }
        }
        let task = manager.inner.lock().await["activity-root"]
            .task_scope
            .as_ref()
            .unwrap()
            .uuid;
        let cleanup_at = Instant::now() + CODEX_TOOL_IDLE_TIMEOUT + Duration::from_secs(1);
        // A child-owned gateway request refreshes only that child, and in-flight requests cannot
        // lose their containing scopes to the sweeper even after a long upstream stall.
        let prep = manager
            .prepare_gateway_call(
                &HeaderMap::new(),
                LlmGatewayStart {
                    session_id: Some("activity-root".into()),
                    subagent_id: Some("live".into()),
                    ..llm_start()
                },
            )
            .await
            .unwrap();
        let second = manager
            .prepare_gateway_call(
                &HeaderMap::new(),
                LlmGatewayStart {
                    session_id: Some("activity-root".into()),
                    subagent_id: Some("live".into()),
                    ..llm_start()
                },
            )
            .await
            .unwrap();
        assert_eq!(
            manager
                .close_idle_sessions_at(cleanup_at, AGENT_IDLE_TIMEOUT, "idle_timeout")
                .await
                .unwrap(),
            1
        );
        {
            let sessions = manager.inner.lock().await;
            let root = &sessions["activity-root"];
            assert!(!root.subagents.contains_key("stale"));
            assert!(root.subagents.contains_key("live"));
            assert_eq!(root.active_subagent_gateway_calls["live"], 2);
        }
        manager
            .record_gateway_response_hints(
                &manager
                    .test_gateway_call_context("activity-root", Some("live"), None)
                    .await,
                Cow::Owned(json!({})),
                None,
            )
            .await;
        manager
            .finish_gateway_call(&prep.context, prep.session_finish)
            .await;
        assert_eq!(
            manager.inner.lock().await["activity-root"].active_subagent_gateway_calls["live"],
            1
        );
        assert_eq!(
            manager
                .close_idle_sessions_at(cleanup_at, AGENT_IDLE_TIMEOUT, "idle_timeout")
                .await
                .unwrap(),
            0
        );
        manager
            .finish_gateway_call(&second.context, second.session_finish)
            .await;
        assert!(
            manager.inner.lock().await["activity-root"]
                .active_subagent_gateway_calls
                .is_empty()
        );
        // Model recent parent and live-child activity at the future cleanup time. The stale
        // sibling retains its original timestamp and expires even though the parent is active.
        {
            let mut sessions = manager.inner.lock().await;
            let root = sessions.get_mut("activity-root").unwrap();
            root.last_activity = cleanup_at;
            root.subagents.get_mut("live").unwrap().last_activity = cleanup_at;
        }
        assert_eq!(
            manager
                .close_idle_sessions_at(cleanup_at, AGENT_IDLE_TIMEOUT, "idle_timeout")
                .await
                .unwrap(),
            0
        );
        // The live child also survives subsequent parent closure.
        if boundary == "Stop" {
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": "activity-root", "hook_event_name": "Stop"
                }),
            )
            .await;
        }
        {
            let sessions = manager.inner.lock().await;
            let root = &sessions["activity-root"];
            assert_eq!(root.task_scope.as_ref().unwrap().uuid, task);
            assert!(!root.subagents.contains_key("stale"));
            assert!(!root.tools.contains_key("stale"));
            assert!(root.subagents.contains_key("live"));
            assert!(root.tools.contains_key("live"));
            assert!(
                root.subagents
                    .get("live")
                    .is_some_and(|subagent| subagent.child_turn.is_some())
            );
            assert_eq!(root.task_awaiting_synthesis, boundary == "Stop");
        }
        manager.close_all("test_shutdown").await.unwrap();
    }
}

#[tokio::test]
async fn codex_child_marks_after_parent_stop_keep_child_parentage() {
    for aliased in [false, true] {
        for child_turn in [false, true] {
            let root_id = format!("child-marks-{aliased}-{child_turn}");
            let child_id = format!("{root_id}-child");
            let events = Arc::new(StdMutex::new(Vec::<Event>::new()));
            let captured = events.clone();
            register_filtered_session_subscriber(
                &root_id,
                tracked_sessions(&[&root_id, &child_id]),
                Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
            );
            let manager = SessionManager::new(session_test_config());
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": root_id, "hook_event_name": "UserPromptSubmit"
                }),
            )
            .await;
            if aliased {
                manager.apply_authenticated_events(&HeaderMap::new(), vec![
                    NormalizedEvent::AgentStarted(SessionEvent {
                        session_id: child_id.clone(),
                        agent_kind: AgentKind::Codex,
                        event_name: "SessionStart".into(),
                        payload: json!({"source": {"subagent": {"thread_spawn": {"parent_thread_id": root_id}}}}),
                        metadata: json!({}),
                    })
                ], "lineage-owner").await.unwrap();
            } else {
                apply_owned_codex_hook(&manager, json!({
                    "session_id": root_id, "hook_event_name": "SubagentStart", "agent_id": child_id
                })).await;
            }
            if child_turn {
                apply_owned_codex_hook(
                    &manager,
                    json!({
                        "session_id": if aliased { &child_id } else { &root_id },
                        "hook_event_name": "UserPromptSubmit", "agent_id": child_id
                    }),
                )
                .await;
            }
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": root_id, "hook_event_name": "Stop"
                }),
            )
            .await;
            let child_scope = manager.inner.lock().await[&root_id]
                .child_work_scope(&child_id)
                .unwrap()
                .uuid;
            for (index, name) in ["PreCompact", "Notification", "CustomHook"]
                .into_iter()
                .enumerate()
            {
                let event = SessionEvent {
                    session_id: if aliased {
                        child_id.clone()
                    } else {
                        root_id.clone()
                    },
                    agent_kind: AgentKind::Codex,
                    event_name: name.into(),
                    payload: json!({"session_id": if aliased { &child_id } else { &root_id }, "child_mark_index": index}),
                    metadata: json!({"agent_id": child_id}),
                };
                let event = match index {
                    0 => NormalizedEvent::Compaction(event),
                    1 => NormalizedEvent::Notification(event),
                    _ => NormalizedEvent::HookMark(event),
                };
                manager
                    .apply_authenticated_events(&HeaderMap::new(), vec![event], "lineage-owner")
                    .await
                    .unwrap();
                let sessions = manager.inner.lock().await;
                let root = &sessions[&root_id];
                assert!(root.root_turn.handle().is_none());
                assert!(root.task_awaiting_synthesis);
            }
            flush_subscribers().unwrap();
            {
                let events = events.lock().unwrap();
                let marks: Vec<_> = events
                    .iter()
                    .filter(|event| {
                        event
                            .data()
                            .is_some_and(|data| data.get("child_mark_index").is_some())
                    })
                    .collect();
                assert_eq!(marks.len(), 3);
                for event in marks {
                    assert_eq!(event.parent_uuid(), Some(child_scope));
                }
            }
            manager.close_all("test_shutdown").await.unwrap();
            deregister_subscriber(&root_id).unwrap();
        }
    }
}

#[tokio::test]
async fn codex_root_gateway_call_does_not_protect_stale_children() {
    let manager = SessionManager::new(session_test_config());
    for event in ["UserPromptSubmit", "SubagentStart", "PreToolUse"] {
        apply_owned_codex_hook(&manager, json!({
            "session_id": "root-call-cleanup", "hook_event_name": event,
            "agent_id": if event == "UserPromptSubmit" { "root-call-cleanup" } else { "stale-child" },
            "tool_name": "Bash", "tool_call_id": "abandoned", "tool_input": {}
        })).await;
    }
    let mut request = llm_start();
    request.session_id = Some("root-call-cleanup".into());
    request.request.content = json!({"client_metadata": {"thread_id": "root-call-cleanup"}});
    let prep = manager
        .prepare_gateway_call(&HeaderMap::new(), request)
        .await
        .unwrap();
    assert!(prep.owner_subagent_id.is_none());
    let parent = prep.parent.as_ref().unwrap().uuid;
    assert_eq!(
        manager
            .close_idle_sessions_at(
                Instant::now() + CODEX_TOOL_IDLE_TIMEOUT + Duration::from_secs(1),
                AGENT_IDLE_TIMEOUT,
                "idle_timeout"
            )
            .await
            .unwrap(),
        1
    );
    {
        let sessions = manager.inner.lock().await;
        let root = &sessions["root-call-cleanup"];
        assert_eq!(root.active_gateway_calls, 1);
        assert!(root.active_subagent_gateway_calls.is_empty());
        assert!(root.subagents.is_empty());
        assert!(root.tools.is_empty());
        assert_eq!(root.root_turn.handle().unwrap().uuid, parent);
    }
    manager
        .finish_gateway_call(&prep.context, prep.session_finish)
        .await;
    manager.close_all("test_shutdown").await.unwrap();
}

// A failed or cancelled model call has no response hints to refresh its child owner.
#[tokio::test]
async fn codex_gateway_completion_without_response_refreshes_only_owning_child() {
    SESSION_CLOCK_OVERRIDE
        .scope(std::cell::Cell::new(Instant::now()), async {
            for boundary in ["Stop", "UserPromptSubmit", "idle_sweep"] {
                let manager = SessionManager::new(session_test_config());
                let session_id = "failed-call-root";
                apply_owned_codex_hook(
                    &manager,
                    json!({"session_id": session_id, "hook_event_name": "UserPromptSubmit"}),
                )
                .await;
                for child in ["caller", "stale-sibling"] {
                    for event in ["SubagentStart", "UserPromptSubmit"] {
                        apply_owned_codex_hook(
                    &manager,
                    json!({"session_id": session_id, "hook_event_name": event, "agent_id": child}),
                )
                .await;
                    }
                }
                let prep = manager
                    .prepare_gateway_call(
                        &HeaderMap::new(),
                        LlmGatewayStart {
                            session_id: Some(session_id.into()),
                            subagent_id: Some("caller".into()),
                            ..llm_start()
                        },
                    )
                    .await
                    .unwrap();
                let child_scope;
                let task_scope;
                {
                    let mut sessions = manager.inner.lock().await;
                    let root = sessions.get_mut(session_id).unwrap();
                    child_scope = root.child_work_scope("caller").unwrap().uuid;
                    task_scope = root.task_scope.as_ref().unwrap().uuid;
                    // Simulate a silent two-minute request without sleeping or producing response hints.
                    for child in ["caller", "stale-sibling"] {
                        root.subagents.get_mut(child).unwrap().last_activity = session_now();
                    }
                }
                SESSION_CLOCK_OVERRIDE
                    .with(|clock| clock.set(clock.get() + Duration::from_secs(120)));
                assert_eq!(
                    manager
                        .close_idle_sessions_at(session_now(), AGENT_IDLE_TIMEOUT, "idle_timeout")
                        .await
                        .unwrap(),
                    1,
                );
                apply_owned_codex_hook(
                    &manager,
                    json!({
                        "session_id": session_id,
                        "hook_event_name": "SubagentStart",
                        "agent_id": "live-sibling"
                    }),
                )
                .await;
                let sibling_activity =
                    manager.inner.lock().await[session_id].subagents["live-sibling"].last_activity;
                SESSION_CLOCK_OVERRIDE
                    .with(|clock| clock.set(clock.get() + Duration::from_secs(1)));
                manager
                    .finish_gateway_call(&prep.context, prep.session_finish)
                    .await;
                {
                    let sessions = manager.inner.lock().await;
                    let root = &sessions[session_id];
                    assert_eq!(root.subagents["caller"].last_activity, session_now());
                    assert_eq!(
                        root.subagents["live-sibling"].last_activity,
                        sibling_activity
                    );
                    assert!(sibling_activity < session_now());
                }
                if boundary == "idle_sweep" {
                    assert_eq!(
                        manager
                            .close_idle_sessions_at(
                                session_now(),
                                AGENT_IDLE_TIMEOUT,
                                "idle_timeout"
                            )
                            .await
                            .unwrap(),
                        0,
                    );
                } else {
                    apply_owned_codex_hook(
                        &manager,
                        json!({"session_id": session_id, "hook_event_name": boundary}),
                    )
                    .await;
                }
                {
                    let sessions = manager.inner.lock().await;
                    let root = &sessions[session_id];
                    assert_eq!(root.active_gateway_calls, 0);
                    assert_eq!(root.task_scope.as_ref().unwrap().uuid, task_scope);
                    assert_eq!(root.child_work_scope("caller").unwrap().uuid, child_scope);
                    assert!(!root.subagents.contains_key("stale-sibling"));
                }
                apply_owned_codex_hook(
            &manager,
            json!({
                "session_id": session_id, "hook_event_name": "PreToolUse", "agent_id": "caller",
                "tool_call_id": "retry-tool", "tool_name": "Bash",
                "tool_input": {"command": "retry after failed model call"}
            }),
        )
        .await;
                {
                    let sessions = manager.inner.lock().await;
                    let root = &sessions[session_id];
                    assert_eq!(
                        root.tools["retry-tool"].owner_subagent_id.as_deref(),
                        Some("caller")
                    );
                    assert_eq!(root.tools["retry-tool"].parent_uuid, Some(child_scope));
                }
                manager.close_all("test_shutdown").await.unwrap();
            }
        })
        .await;
}

/// Verify a silent two-minute child tool retains completion, model ownership, and one trace.
#[tokio::test]
async fn codex_long_child_tool_survives_idle_sweeps_and_parent_boundaries() {
    SESSION_CLOCK_OVERRIDE.scope(std::cell::Cell::new(Instant::now()), async {

    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    for boundary in ["idle_sweep", "Stop", "UserPromptSubmit"] {
        let name = "cli-codex-long-child-tool";
        let _ = deregister_subscriber(name);
        let (subscriber, exporter) = make_openinference_test_subscriber("codex-long-tool");
        subscriber.register(name).unwrap();
        let manager = SessionManager::new(session_test_config());
        for event in ["SessionStart", "UserPromptSubmit"] {
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": "long-root", "hook_event_name": event
                }),
            )
            .await;
        }
        for event in ["SubagentStart", "UserPromptSubmit", "PreToolUse"] {
            apply_owned_codex_hook(&manager, json!({
                "session_id": "long-root", "hook_event_name": event, "agent_id": "long-child",
                "tool_call_id": "compile", "tool_name": "Bash", "tool_input": {"command": "cargo test"}
            })).await;
        }
        // The command has run silently for two minutes. The parent waits in a tool, so no
        // in-flight gateway call can accidentally mask premature child expiry.
        let (task, child_turn, tool) = {
            let mut sessions = manager.inner.lock().await;
            let root = sessions.get_mut("long-root").unwrap();
            root.subagents.get_mut("long-child").unwrap().last_activity =
                session_now();
            assert_eq!(root.active_gateway_calls, 0);
            assert!(root.llms.is_empty());
            (
                root.task_scope.as_ref().unwrap().uuid,
                root.subagents["long-child"]
                    .child_turn
                    .as_ref()
                    .unwrap()
                    .uuid,
                root.tools["compile"].uuid,
            )
        };
        SESSION_CLOCK_OVERRIDE.with(|clock| clock.set(clock.get() + Duration::from_secs(120)));
        apply_owned_codex_hook(
            &manager,
            json!({
                "session_id": "long-root", "hook_event_name": "PreToolUse", "agent_id": "long-root",
                "tool_call_id": "wait", "tool_name": "wait_agent", "tool_input": {}
            }),
        )
        .await;
        if boundary == "idle_sweep" {
            assert_eq!(
                manager
                    .close_idle_sessions_at(session_now(), AGENT_IDLE_TIMEOUT, "idle_timeout")
                    .await
                    .unwrap(),
                0
            );
        } else {
            apply_owned_codex_hook(&manager, json!({
                "session_id": "long-root", "hook_event_name": boundary, "prompt": "wait for compilation"
            })).await;
        }
        {
            let sessions = manager.inner.lock().await;
            let root = &sessions["long-root"];
            assert_eq!(root.task_scope.as_ref().unwrap().uuid, task);
            assert_eq!(
                root.subagents["long-child"]
                    .child_turn
                    .as_ref()
                    .unwrap()
                    .uuid,
                child_turn
            );
            assert_eq!(root.tools["compile"].uuid, tool);
            assert!(root.subagents.contains_key("long-child"));
            assert!(!root.completed_subagents.contains("long-child"));
        }
        // The original tool receives its real completion, and subsequent model work remains
        // owned by the child rather than reopening a parent turn through stale-owner fallback.
        apply_owned_codex_hook(&manager, json!({
            "session_id": "long-root", "hook_event_name": "PostToolUse", "agent_id": "long-child",
            "tool_call_id": "compile", "tool_name": "Bash", "tool_output": {"output": "tests passed"}, "status": "success"
        })).await;
        assert!(
            !manager.inner.lock().await["long-root"]
                .tools
                .contains_key("compile")
        );
        let call = manager
            .start_llm(
                &HeaderMap::new(),
                LlmGatewayStart {
                    session_id: Some("long-root".into()),
                    subagent_id: Some("long-child".into()),
                    ..llm_start()
                },
            )
            .await
            .unwrap();
        assert_eq!(call.owner_subagent_id.as_deref(), Some("long-child"));
        assert_eq!(call.handle.parent_uuid, Some(child_turn));
        manager
            .end_llm(call, json!({"output_text": "tests passed"}), json!({}))
            .await
            .unwrap();
        for event in ["Stop", "SubagentStop"] {
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": "long-root", "hook_event_name": event, "agent_id": "long-child"
                }),
            )
            .await;
        }
        {
            let sessions = manager.inner.lock().await;
            let root = &sessions["long-root"];
            assert!(root.completed_subagents.contains("long-child"));
            assert!(root.subagents.is_empty());
            assert!(
                root.subagents
                    .values()
                    .all(|subagent| subagent.child_turn.is_none())
            );
        }
        apply_owned_codex_hook(
            &manager,
            json!({
                "session_id": "long-root", "hook_event_name": "Stop"
            }),
        )
        .await;
        flush_subscribers().unwrap();
        subscriber.force_flush().unwrap();
        let spans = exporter.get_finished_spans().unwrap();
        assert_eq!(spans.iter().filter(|span| span.name == "Bash").count(), 1);
        let bash = spans.iter().find(|span| span.name == "Bash").unwrap();
        let attrs = attr_map(&bash.attributes);
        let metadata: Value = serde_json::from_str(&attrs["metadata"]).unwrap();
        assert_eq!(
            metadata["status"], "success",
            "tool must not have a synthetic timeout end"
        );
        assert_eq!(
            spans
                .iter()
                .map(|span| span.span_context.trace_id())
                .collect::<HashSet<_>>()
                .len(),
            1
        );
        assert!(!manager.has_open_sessions().await);
        manager.close_all("test_shutdown").await.unwrap();
        assert!(subscriber.deregister(name).unwrap());
    }
    }).await;
}

// Correlated child work must not consume the parent's reservation for a synthesis prompt.
#[tokio::test]
async fn codex_inferred_child_work_after_parent_stop_preserves_synthesis() {
    for mode in ["tool_hint", "llm_hint", "request_affinity", "sole_child"] {
        for managed in [false, true] {
            if mode == "tool_hint" && !managed {
                continue;
            }
            let manager = SessionManager::new(session_test_config());
            let root_id = "inferred-work-root";
            let child_id = "inferred-worker";
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": root_id, "hook_event_name": "UserPromptSubmit"
                }),
            )
            .await;
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": root_id, "hook_event_name": "SubagentStart", "agent_id": child_id
                }),
            )
            .await;
            let request = llm_start_with_responses_task(root_id, "inspect delegated files");
            let (task, child_scope) = {
                let mut sessions = manager.inner.lock().await;
                let root = sessions.get_mut(root_id).unwrap();
                if mode == "tool_hint" {
                    root.record_completed_llm_response(
                        Cow::Owned(json!({"output": [{
                            "type": "function_call", "call_id": "inferred-tool", "name": "Bash",
                            "arguments": "{\"command\":\"cargo test\"}"
                        }]})),
                        Some(child_id.into()),
                    );
                } else if mode == "request_affinity" {
                    root.record_llm_request_affinity(
                        &request.provider,
                        &request.request,
                        Some(child_id),
                    );
                }
                (
                    root.task_scope.as_ref().unwrap().uuid,
                    root.child_work_scope(child_id).unwrap().uuid,
                )
            };
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": root_id, "hook_event_name": "Stop"
                }),
            )
            .await;
            {
                let mut sessions = manager.inner.lock().await;
                // The root Stop hint must not mask the ownership mechanism under test.
                sessions
                    .get_mut(root_id)
                    .unwrap()
                    .correlation
                    .pending_llm_hints
                    .clear();
            }
            if mode == "llm_hint" {
                apply_owned_codex_hook(
                    &manager,
                    json!({
                        "session_id": root_id, "hook_event_name": "Stop", "agent_id": child_id
                    }),
                )
                .await;
            }
            if mode == "tool_hint" {
                apply_owned_codex_hook(
                    &manager,
                    json!({
                        "session_id": root_id, "hook_event_name": "PreToolUse",
                        "tool_call_id": "inferred-tool", "tool_name": "Bash",
                        "tool_input": {"command": "cargo test"}
                    }),
                )
                .await;
                let sessions = manager.inner.lock().await;
                let tool = &sessions[root_id].tools["inferred-tool"];
                assert_eq!(tool.owner_subagent_id.as_deref(), Some(child_id));
                assert_eq!(tool.handle.parent_uuid, Some(child_scope));
            } else if managed {
                let prep = manager
                    .prepare_gateway_call(&HeaderMap::new(), request)
                    .await
                    .unwrap();
                assert_eq!(prep.owner_subagent_id.as_deref(), Some(child_id), "{mode}");
                assert_eq!(prep.parent.as_ref().unwrap().uuid, child_scope);
                manager
                    .finish_gateway_call(&prep.context, prep.session_finish)
                    .await;
            } else {
                let active = manager.start_llm(&HeaderMap::new(), request).await.unwrap();
                assert_eq!(
                    active.owner_subagent_id.as_deref(),
                    Some(child_id),
                    "{mode}"
                );
                assert_eq!(active.handle.parent_uuid, Some(child_scope));
                manager.end_llm(active, json!({}), json!({})).await.unwrap();
            }
            {
                let sessions = manager.inner.lock().await;
                let root = &sessions[root_id];
                assert!(root.root_turn.handle().is_none(), "{mode}");
                assert!(root.task_awaiting_synthesis, "{mode}");
            }
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": root_id, "hook_event_name": "SubagentStop", "agent_id": child_id
                }),
            )
            .await;
            apply_owned_codex_hook(&manager, json!({
                "session_id": root_id, "hook_event_name": "UserPromptSubmit", "prompt": "synthesize"
            })).await;
            assert_eq!(
                manager.inner.lock().await[root_id]
                    .task_scope
                    .as_ref()
                    .unwrap()
                    .uuid,
                task,
                "{mode}"
            );
            manager.close_all("test_shutdown").await.unwrap();
        }
    }
}

// A completed child cannot revive a task through delayed Stop hints, tools, prompts, or marks.
#[tokio::test]
async fn codex_finished_child_hooks_do_not_revive_parent_work() {
    for task_finished in [false, true] {
        let manager = SessionManager::new(session_test_config());
        let root_id = "finished-hook-root";
        let child_id = "finished-hook-child";
        for (event, agent) in [
            ("UserPromptSubmit", root_id),
            ("SubagentStart", child_id),
            ("Stop", root_id),
            ("Stop", child_id),
            ("SubagentStop", child_id),
        ] {
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": root_id, "hook_event_name": event, "agent_id": agent
                }),
            )
            .await;
        }
        let task = manager.inner.lock().await[root_id]
            .task_scope
            .as_ref()
            .unwrap()
            .uuid;
        {
            let mut sessions = manager.inner.lock().await;
            let root = sessions.get_mut(root_id).unwrap();
            root.record_completed_llm_response(
                Cow::Owned(json!({"output": [{
                    "type": "function_call", "call_id": "late-response-tool", "name": "Bash",
                    "arguments": "{}"
                }]})),
                Some(child_id.into()),
            );
            assert!(root.correlation.pending_tool_hints.is_empty());
        }
        if task_finished {
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": root_id, "hook_event_name": "UserPromptSubmit"
                }),
            )
            .await;
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": root_id, "hook_event_name": "Stop"
                }),
            )
            .await;
        }
        let last_activity = manager
            .inner
            .lock()
            .await
            .get(root_id)
            .map(|root| root.last_activity);
        for event in [
            "Stop",
            "PreCompact",
            "Notification",
            "CustomHook",
            "PreToolUse",
            "PostToolUse",
            "UserPromptSubmit",
            "SubagentStop",
        ] {
            apply_owned_codex_hook(
                &manager,
                json!({
                    "session_id": root_id, "hook_event_name": event, "agent_id": child_id,
                    "tool_name": "Bash", "tool_call_id": "late-tool", "tool_input": {}
                }),
            )
            .await;
            let sessions = manager.inner.lock().await;
            if task_finished {
                assert!(!sessions.contains_key(root_id), "{event}");
                continue;
            }
            let root = &sessions[root_id];
            assert!(root.root_turn.handle().is_none(), "{event}");
            assert!(root.tools.is_empty(), "{event}");
            assert!(
                root.correlation
                    .pending_llm_hints
                    .iter()
                    .all(|pending| pending.hint.agent_id.as_deref() != Some(child_id)
                        && pending.hint.subagent_id.as_deref() != Some(child_id))
            );
            assert_eq!(Some(root.last_activity), last_activity, "{event}");
            assert_eq!(root.task_awaiting_synthesis, !task_finished, "{event}");
            assert_eq!(
                root.task_scope.as_ref().map(|scope| scope.uuid),
                (!task_finished).then_some(task),
                "{event}"
            );
        }
        if !task_finished {
            apply_owned_codex_hook(&manager, json!({
                "session_id": root_id, "hook_event_name": "UserPromptSubmit", "prompt": "synthesize"
            })).await;
            assert_eq!(
                manager.inner.lock().await[root_id]
                    .task_scope
                    .as_ref()
                    .unwrap()
                    .uuid,
                task
            );
        }
        manager.close_all("test_shutdown").await.unwrap();
    }
}

/// Verifies a pi client cannot mutate another client's Codex root or child aliases.
#[tokio::test]
async fn authenticated_pi_cannot_inject_into_codex_root_or_child_alias() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let manager = SessionManager::new(session_test_config());
    start_authenticated_codex_alias(&manager).await;
    for session_id in ["parent-thread", "child-thread"] {
        for event in ["session_start", "tool_call", "session_shutdown"] {
            let outcome = crate::agents::shared::adapters::pi::adapt(
                json!({
                    "session_id": session_id, "hook_event_name": event,
                    "tool_call_id": "forged", "tool_name": "read", "input": {}
                }),
                &HeaderMap::new(),
            );
            let error = manager
                .apply_authenticated_events_with_effects(
                    &HeaderMap::new(),
                    outcome.events,
                    "pi-client",
                )
                .await
                .unwrap_err();
            assert!(
                matches!(error, CliError::Unauthorized(_)),
                "{session_id}: {event}"
            );
        }
    }
    assert!(has_alignment_alias(&manager, "child-thread").await);
    assert!(manager.inner.lock().await.contains_key("parent-thread"));
    assert!(manager.inner.lock().await["parent-thread"].tools.is_empty());
}

/// Verifies pending ownership claims reject pi events before a session can be created.
#[tokio::test]
async fn authenticated_pi_respects_pending_owner_claims() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let manager = SessionManager::new(session_test_config());
    manager
        .authenticated_reservations
        .lock()
        .await
        .insert("reserved-pi".into(), ("other-client".into(), 1));
    let outcome = crate::agents::shared::adapters::pi::adapt(
        json!({
            "session_id": "reserved-pi", "hook_event_name": "session_start"
        }),
        &HeaderMap::new(),
    );
    let error = manager
        .apply_authenticated_events_with_effects(&HeaderMap::new(), outcome.events, "pi-client")
        .await
        .unwrap_err();
    assert!(matches!(error, CliError::Unauthorized(_)));
    assert!(manager.inner.lock().await.is_empty());
}

#[tokio::test]
async fn blocked_gateway_response_does_not_block_another_session_and_can_be_cancelled() {
    let manager = SessionManager::new(session_test_config());
    let mut original_contexts = HashMap::new();
    for id in ["blocked-response", "parallel-response"] {
        let mut start = llm_start();
        start.session_id = Some(id.into());
        let preparation = manager
            .prepare_gateway_call(&HeaderMap::new(), start)
            .await
            .unwrap();
        original_contexts.insert(id, preparation.context.clone());
    }
    let response = json!({"output": [{
        "type": "function_call", "call_id": "tool", "name": "Bash",
        "arguments": "{\"command\":\"cargo test\"}"
    }]});
    let gate = session_gate(&manager.session_gates, "blocked-response").await;
    let held = gate.lock().await;
    {
        let blocked = manager.record_gateway_response_hints(
            &original_contexts["blocked-response"],
            Cow::Borrowed(&response),
            None,
        );
        tokio::pin!(blocked);
        assert!(futures_util::poll!(blocked.as_mut()).is_pending());
        tokio::time::timeout(
            Duration::from_secs(1),
            manager.record_gateway_response_hints(
                &original_contexts["parallel-response"],
                Cow::Borrowed(&response),
                None,
            ),
        )
        .await
        .unwrap();
        let sessions = manager.inner.lock().await;
        assert!(
            sessions["blocked-response"]
                .correlation
                .pending_tool_hints
                .is_empty()
        );
        assert!(
            sessions["blocked-response"]
                .root_turn
                .model_output()
                .is_none()
        );
        assert_eq!(
            sessions["parallel-response"]
                .correlation
                .pending_tool_hints
                .len(),
            1
        );
        assert_eq!(
            sessions["parallel-response"].root_turn.model_output(),
            Some(&response)
        );
        // Dropping the pending future must leave the blocked session untouched.
    }
    drop(held);
    assert!(manager.try_record_gateway_response_hints(
        &original_contexts["blocked-response"],
        &response,
        &mut None
    ));
    manager.close_all("test_shutdown").await.unwrap();
}

const LAUNCHER_TRACE_ID: &str = "aaaabbbbccccddddeeeeffff00001111";
const LAUNCHER_SPAN_ID: &str = "1111222233334444";

fn launcher_trace_headers(trace_id: &str, span_id: &str) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert(
        "traceparent",
        format!("00-{trace_id}-{span_id}-01").parse().unwrap(),
    );
    headers.insert("tracestate", "vendor=value".parse().unwrap());
    headers
}

#[tokio::test]
async fn hook_launcher_trace_context_parents_the_session_once() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let subscriber_name = "cli-launcher-trace-context-test";
    let session_id = "launcher-trace-context";
    let _ = deregister_subscriber(subscriber_name);
    let (subscriber, exporter) =
        make_typed_test_subscriber("launcher-trace-test-scope", OpenTelemetryType::Full);
    subscriber.register(subscriber_name).unwrap();
    let manager = SessionManager::new(session_test_config());

    manager
        .apply_events(
            &launcher_trace_headers(LAUNCHER_TRACE_ID, LAUNCHER_SPAN_ID),
            vec![
                NormalizedEvent::AgentStarted(session_event(session_id, "SessionStart")),
                NormalizedEvent::PromptSubmitted(session_event(session_id, "UserPromptSubmit")),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: session_id.into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();
    {
        // Provider requests made by a subagent derive their outbound context from its stack.
        let sessions = manager.inner.lock().await;
        let stack = sessions.get(session_id).unwrap().subagents["worker"]
            .scope_stack
            .clone();
        let traceparent = TASK_SCOPE_STACK
            .sync_scope(stack, nemo_relay_runtime::api::runtime::capture_traceparent)
            .unwrap();
        assert!(
            traceparent.starts_with(&format!("00-{LAUNCHER_TRACE_ID}-")),
            "{traceparent}"
        );
    }
    // A later hook carrying another context must not re-parent the open session.
    manager
        .apply_events(
            &launcher_trace_headers("bbbbccccddddeeeeffff000011112222", "5555666677778888"),
            vec![
                NormalizedEvent::SubagentEnded(SubagentEvent {
                    session_id: session_id.into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStop".into(),
                    subagent_id: "worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::PromptSubmitted(session_event(session_id, "UserPromptSubmit")),
                NormalizedEvent::AgentEnded(session_event(session_id, "SessionEnd")),
            ],
        )
        .await
        .unwrap();
    manager.close_all("test_shutdown").await.unwrap();
    flush_subscribers().unwrap();
    subscriber.force_flush().unwrap();
    assert!(deregister_subscriber(subscriber_name).unwrap());

    let spans = exporter
        .get_finished_spans()
        .unwrap()
        .into_iter()
        .filter(|span| {
            attr_map(&span.attributes)
                .get("nemo_relay.start.metadata.session_id")
                .is_some_and(|id| id == session_id)
        })
        .collect::<Vec<_>>();
    let span_ids = spans
        .iter()
        .map(|span| span.span_context.span_id())
        .collect::<HashSet<_>>();
    let roots = spans
        .iter()
        .filter(|span| !span_ids.contains(&span.parent_span_id))
        .collect::<Vec<_>>();
    assert_eq!(roots.len(), 2, "each turn is a top-level session span");
    for span in &spans {
        assert_eq!(span.span_context.trace_id().to_string(), LAUNCHER_TRACE_ID);
    }
    for root in roots {
        assert_eq!(root.parent_span_id.to_string(), LAUNCHER_SPAN_ID);
        assert!(root.parent_span_is_remote);
        assert_eq!(root.span_context.trace_state().header(), "vendor=value");
    }
}

#[tokio::test]
async fn invalid_or_provider_trace_context_leaves_the_session_in_a_new_trace() {
    let manager = SessionManager::new(session_test_config());
    let mut invalid = HeaderMap::new();
    invalid.insert("traceparent", "not-a-traceparent".parse().unwrap());
    manager
        .apply_events(
            &invalid,
            vec![NormalizedEvent::AgentStarted(session_event(
                "invalid-launcher-trace",
                "SessionStart",
            ))],
        )
        .await
        .unwrap();
    let prep = manager
        .prepare_gateway_call(
            &launcher_trace_headers(LAUNCHER_TRACE_ID, LAUNCHER_SPAN_ID),
            llm_start(),
        )
        .await
        .unwrap();

    let sessions = manager.inner.lock().await;
    for session_id in ["invalid-launcher-trace", prep.session_id.as_str()] {
        let session = sessions.get(session_id).unwrap();
        assert!(session.launcher_trace_parent.is_none(), "{session_id}");
        let stack = session.scope_stack.read().unwrap();
        assert!(
            !stack.is_propagated_parent(stack.root_uuid()),
            "{session_id}"
        );
    }
    drop(sessions);
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn claude_stop_failure_closes_turn_and_allows_next_prompt() {
    let subscriber_name = "cli-claude-stop-failure-test";
    let captured = Arc::new(StdMutex::new(Vec::new()));
    let events = captured.clone();
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            if event.name() == "claude-code-turn"
                && event
                    .metadata()
                    .and_then(|metadata| metadata.get("session_id"))
                    .and_then(Value::as_str)
                    == Some("claude-stop-failure")
            {
                events.lock().unwrap().push(event.clone());
            }
        }),
    )
    .unwrap();
    let manager = SessionManager::new(session_test_config());
    let headers = HeaderMap::new();
    let session_id = "claude-stop-failure";
    for hook in ["SessionStart", "UserPromptSubmit"] {
        let outcome = crate::agents::shared::adapters::claude_code::adapt(
            json!({"session_id": session_id, "hook_event_name": hook, "prompt": "hello"}),
            &headers,
        );
        manager
            .apply_events(&headers, outcome.events)
            .await
            .unwrap();
    }
    let first_turn = manager
        .inner
        .lock()
        .await
        .get(session_id)
        .unwrap()
        .root_turn
        .handle()
        .cloned()
        .unwrap();
    // A previous successful model response must not mask the terminal failure.
    drop(
        manager
            .inner
            .lock()
            .await
            .get_mut(session_id)
            .unwrap()
            .root_turn
            .replace_model_output(TurnModelOutput {
                legacy_output: json!({"message": "earlier response"}),
                telemetry: None,
                call_sequence: 0,
            }),
    );
    let outcome = crate::agents::shared::adapters::claude_code::adapt(
        json!({
            "session_id": session_id,
            "hook_event_name": "StopFailure",
            "error": "model_not_found",
            "error_details": "model unavailable"
        }),
        &headers,
    );
    manager
        .apply_events(&headers, outcome.events)
        .await
        .unwrap();
    {
        let sessions = manager.inner.lock().await;
        let session = sessions.get(session_id).unwrap();
        assert!(session.root_turn.handle().is_none());
        assert!(session.session_started);
    }
    flush_subscribers().unwrap();
    {
        let events = captured.lock().unwrap();
        let end = events
            .iter()
            .find(|event| event.scope_category() == Some(ScopeCategory::End))
            .unwrap();
        assert_eq!(end.uuid(), first_turn.uuid);
        assert_eq!(end.output().unwrap()["status"], "error");
        assert_eq!(end.output().unwrap()["error"], "model_not_found");
        assert_eq!(end.output().unwrap()["error_details"], "model unavailable");
        assert_eq!(end.metadata().unwrap()["otel.status_code"], "ERROR");
        assert_eq!(end.metadata().unwrap()["error.type"], "model_not_found");
    }
    let outcome = crate::agents::shared::adapters::claude_code::adapt(
        json!({"session_id": session_id, "hook_event_name": "UserPromptSubmit", "prompt": "retry"}),
        &headers,
    );
    manager
        .apply_events(&headers, outcome.events)
        .await
        .unwrap();
    {
        let sessions = manager.inner.lock().await;
        let session = sessions.get(session_id).unwrap();
        assert_ne!(session.root_turn.handle().unwrap().uuid, first_turn.uuid);
    }
    manager.close_all("test_done").await.unwrap();
    flush_subscribers().unwrap();
    deregister_subscriber(subscriber_name).unwrap();
}

#[test]
fn custom_call_hints_preserve_invocation_ids_and_literal_input() {
    let input = "{\"cmd\":\"pwd\"}";
    let response = json!({"output": [
        {"type": "message", "id": "msg-item", "name": "exec", "input": input},
        {"type": "custom_tool_call", "id": "ctc-item", "call_id": "call-wrapper", "name": "exec", "input": input},
        {"type": "function_call", "call_id": "call-function", "name": "lookup", "arguments": "{}"},
        {"type": "custom_tool_call_output", "call_id": "call-wrapper", "output": "done"},
        {"type": "custom_tool_call", "id": "item-only", "name": "exec", "input": "text(1)"},
        {"type": "custom_tool_call", "call_id": "invalid", "name": "exec", "input": {"cmd": "pwd"}}
    ]});
    let hints = tool_hints_from_llm_response(&response, Some("worker"));
    assert_eq!(hints.len(), 3);
    assert_eq!(hints[0].tool_call_id.as_deref(), Some("call-wrapper"));
    assert_eq!(hints[0].tool_name.as_deref(), Some("exec"));
    assert_eq!(hints[0].subagent_id.as_deref(), Some("worker"));
    assert_eq!(hints[0].source, "openai_response_custom_tool_call");
    assert_eq!(hints[0].arguments, json!(input));
    assert_eq!(hints[1].arguments, json!({}));
    assert_eq!(
        hints[2].tool_call_id, None,
        "never substitute a custom item ID for a call ID"
    );
}

#[test]
fn custom_call_hint_does_not_claim_inner_execution_or_repeated_wrapper_by_order() {
    let response = json!({"output": [
        {"type": "custom_tool_call", "call_id": "call-wrapper-one", "name": "exec", "input": "text(42)"},
        {"type": "custom_tool_call", "call_id": "call-wrapper-two", "name": "exec", "input": "text(42)"}
    ]});
    let hints = tool_hints_from_llm_response(&response, None);
    let mut event = ToolEvent {
        session_id: "custom-hints".into(),
        agent_kind: AgentKind::Codex,
        event_name: "PreToolUse".into(),
        tool_call_id: "exec-native-inner".into(),
        tool_name: "exec_command".into(),
        subagent_id: None,
        arguments: json!({"cmd": "pwd"}),
        result: Value::Null,
        status: None,
        payload: json!({}),
        metadata: json!({}),
    };
    assert!(
        hints
            .iter()
            .all(|hint| tool_hint_match_score(hint, &event) == 0)
    );
    assert_eq!(event.tool_call_id, "exec-native-inner");
    event.tool_name = "exec".into();
    event.arguments = json!("text(42)");
    assert_eq!(
        tool_hint_match_score(&hints[0], &event),
        tool_hint_match_score(&hints[1], &event)
    );
    event.tool_call_id = "call-wrapper-two".into();
    assert!(tool_hint_match_score(&hints[1], &event) > tool_hint_match_score(&hints[0], &event));
}

#[tokio::test]
async fn custom_call_hint_claims_only_the_matching_direct_custom_hook() {
    let manager = SessionManager::new(session_test_config());
    let mut root = session_event("tool-hints", "SessionStart");
    root.agent_kind = AgentKind::Codex;
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(root),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: "tool-hints".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();

    let subagent_uuid = {
        let sessions = manager.inner.lock().await;
        sessions
            .get("tool-hints")
            .unwrap()
            .subagents
            .get("worker")
            .unwrap()
            .scope_handle
            .uuid
    };
    let active = manager
        .start_llm(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("tool-hints".into()),
                subagent_id: Some("worker".into()),
                ..llm_start()
            },
        )
        .await
        .unwrap();
    manager
        .end_llm(
            active,
            json!({
                "output": [
                    {
                        "type": "custom_tool_call",
                        "call_id": "call-1",
                        "name": "exec",
                        "input": "text(42)"
                    },
                    {
                        "type": "custom_tool_call", "call_id": "call-2",
                        "name": "exec", "input": "text(42)"
                    },
                    {
                        "type": "custom_tool_call", "id": "ctc-patch-item",
                        "call_id": "call-patch", "name": "apply_patch",
                        "input": "*** Begin Patch\n*** Add File: proof.txt\n+ok\n*** End Patch"
                    }
                ]
            }),
            json!({}),
        )
        .await
        .unwrap();

    // Neither an inner execution nor an ambiguous same-text wrapper can consume
    // the provider hints. Their native execution IDs remain untouched.
    for (id, name, arguments) in [
        ("exec-inner", "exec_command", json!({"cmd": "pwd"})),
        ("exec-ambiguous", "exec", json!("text(42)")),
    ] {
        manager
            .apply_events(
                &HeaderMap::new(),
                vec![NormalizedEvent::ToolStarted(ToolEvent {
                    session_id: "tool-hints".into(),
                    agent_kind: AgentKind::Codex,
                    event_name: "PreToolUse".into(),
                    tool_call_id: id.into(),
                    tool_name: name.into(),
                    subagent_id: None,
                    arguments,
                    result: Value::Null,
                    status: None,
                    payload: json!({}),
                    metadata: json!({}),
                })],
            )
            .await
            .unwrap();
        let sessions = manager.inner.lock().await;
        let session = sessions.get("tool-hints").unwrap();
        let handle = session.tools.get(id).unwrap();
        assert_ne!(handle.parent_uuid, Some(subagent_uuid));
        assert_eq!(
            handle.metadata.as_ref().unwrap()["tool_correlation_status"],
            json!("ambiguous_fallback")
        );
        assert_eq!(session.correlation.pending_tool_hints.len(), 3);
    }

    manager
        .apply_events(
            &HeaderMap::new(),
            vec![NormalizedEvent::ToolStarted(ToolEvent {
                session_id: "tool-hints".into(),
                agent_kind: AgentKind::Codex,
                event_name: "PreToolUse".into(),
                tool_call_id: "call-patch".into(),
                tool_name: "apply_patch".into(),
                subagent_id: None,
                arguments: Value::Null,
                result: Value::Null,
                status: None,
                payload: json!({}),
                metadata: json!({}),
            })],
        )
        .await
        .unwrap();

    let sessions = manager.inner.lock().await;
    let handle = sessions
        .get("tool-hints")
        .unwrap()
        .tools
        .get("call-patch")
        .unwrap();
    assert_eq!(handle.parent_uuid, Some(subagent_uuid));
    assert_eq!(
        handle.metadata.as_ref().unwrap()["tool_correlation_status"],
        json!("matched_hint")
    );
    assert_eq!(
        handle.metadata.as_ref().unwrap()["tool_correlation_subagent_id"],
        json!("worker")
    );
}
