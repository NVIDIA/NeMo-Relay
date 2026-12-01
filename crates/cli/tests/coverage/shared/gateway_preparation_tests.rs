// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[tokio::test]
async fn codex_thread_title_exports_usage_without_task_or_turn_and_prunes_session() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let subscriber_name = "codex-thread-title-genai";
    let (subscriber, exporter) = make_gen_ai_test_subscriber(subscriber_name);
    register_filtered_session_subscriber(
        subscriber_name,
        tracked_sessions(&["codex-title-session"]),
        subscriber.subscriber(),
    );
    let _cleanup = SessionSubscriberCleanup(subscriber_name);
    let manager = SessionManager::new(session_test_config());
    let mut headers = HeaderMap::new();
    headers.insert(
        "x-codex-turn-metadata",
        r#"{"thread_source":"thread_title"}"#.parse().unwrap(),
    );
    let prep = manager
        .prepare_gateway_call(
            &headers,
            llm_start_with_responses_task("codex-title-session", "Generate a thread title"),
        )
        .await
        .unwrap();
    assert!(!prep.record_task_response);
    assert!(prep.parent.is_none());
    assert_eq!(prep.session_finish, GatewaySessionFinish::PruneIfEmpty);
    {
        let sessions = manager.inner.lock().await;
        let session = &sessions["codex-title-session"];
        assert!(session.is_empty());
        assert_eq!(session.active_gateway_calls, 1);
    }
    execute_prepared_llm(
        &manager,
        prep,
        json!({
            "id": "resp-title", "object": "response", "status": "completed",
            "model": "gpt-test",
            "output": [{"type": "message", "role": "assistant", "content": [
                {"type": "output_text", "text": "A thread title"}
            ]}],
            "usage": {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}
        }),
    )
    .await;
    assert!(!manager.test_contains_session("codex-title-session").await);
    assert!(!manager.has_open_sessions().await);
    flush_subscribers().unwrap();
    subscriber.force_flush().unwrap();
    let spans = exporter.get_finished_spans().unwrap();
    assert_eq!(
        spans.len(),
        1,
        "only the completed title LLM span is exported"
    );
    let attributes = attr_map(&spans[0].attributes);
    assert_eq!(attributes["gen_ai.usage.input_tokens"], "7");
    assert_eq!(attributes["gen_ai.usage.output_tokens"], "3");
    subscriber.shutdown().unwrap();
}

#[tokio::test]
async fn codex_thread_title_preserves_active_user_work_and_other_provider_behavior() {
    let manager = SessionManager::new(session_test_config());
    let user = manager
        .prepare_gateway_call(&HeaderMap::new(), llm_start())
        .await
        .unwrap();
    assert!(user.record_task_response);
    let parent_id = user.parent.as_ref().unwrap().uuid;
    let mut headers = HeaderMap::new();
    headers.insert(
        "x-codex-turn-metadata",
        r#"{"thread_source":"thread_title"}"#.parse().unwrap(),
    );
    // Even if a title request shares a known session, it must not advance or close user work.
    let title = manager
        .prepare_gateway_call(&headers, llm_start())
        .await
        .unwrap();
    assert!(!title.record_task_response);
    assert_eq!(title.parent.as_ref().unwrap().uuid, parent_id);
    assert_eq!(title.session_finish, GatewaySessionFinish::Retain);
    manager
        .finish_gateway_call(&title.context, title.session_finish)
        .await;
    {
        let sessions = manager.inner.lock().await;
        let session = &sessions[&user.session_id];
        assert_eq!(session.turn_index, 1);
        assert_eq!(session.active_gateway_calls, 1);
        assert_eq!(session.root_work_scope().unwrap().uuid, parent_id);
    }
    // The Codex marker must not classify calls to other providers as internal.
    let other = manager
        .prepare_gateway_call(
            &headers,
            llm_start_with_messages_task("other-provider", "Ordinary user work"),
        )
        .await
        .unwrap();
    assert!(other.record_task_response);
    assert!(other.parent.is_some());
    manager
        .finish_gateway_call(&other.context, other.session_finish)
        .await;
    manager
        .finish_gateway_call(&user.context, user.session_finish)
        .await;
    manager.close_all("test_shutdown").await.unwrap();
}

// Suspend a preparation after it takes exclusive session ownership, as when it waits to restore.
async fn detached_gateway_preparation(manager: &SessionManager, id: &str) -> InFlightSession {
    let gate = session_gate(&manager.session_gates, id)
        .await
        .lock_owned()
        .await;
    let activity = manager.session_activity.begin();
    let mut sessions = manager.inner.lock().await;
    let session = sessions.remove(id).unwrap();
    manager.gateway_preparing.lock().unwrap().insert(id.into());
    InFlightSession::for_gateway(
        manager.inner.clone(),
        id.into(),
        session,
        gate,
        activity,
        manager.gateway_preparing.clone(),
    )
}

#[tokio::test]
async fn gateway_preparation_keeps_fallback_identity_without_blocking_other_sessions() {
    let manager = SessionManager::new(session_test_config());
    let headers = HeaderMap::new();
    let original = manager
        .prepare_gateway_call(&headers, llm_start())
        .await
        .unwrap();
    let in_flight = detached_gateway_preparation(&manager, &original.session_id).await;
    let unlabelled = manager.prepare_gateway_call(
        &headers,
        LlmGatewayStart {
            session_id: None,
            ..llm_start()
        },
    );
    tokio::pin!(unlabelled);
    assert!(futures_util::poll!(&mut unlabelled).is_pending());

    let other = tokio::time::timeout(
        Duration::from_secs(2),
        manager.prepare_gateway_call(
            &headers,
            LlmGatewayStart {
                session_id: Some("independent".into()),
                ..llm_start()
            },
        ),
    )
    .await
    .expect("unrelated session must not wait for preparation")
    .unwrap();
    assert_eq!(other.session_id, "independent");
    drop(in_flight.restore().await);
    let resumed = unlabelled.await.unwrap();
    assert_eq!(resumed.session_id, original.session_id);
    assert!(manager.gateway_preparing.lock().unwrap().is_empty());
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn cancelled_gateway_preparation_restores_session_and_releases_call_reservation() {
    let manager = SessionManager::new(session_test_config());
    let original = manager
        .prepare_gateway_call(&HeaderMap::new(), llm_start())
        .await
        .unwrap();
    let mut in_flight = detached_gateway_preparation(&manager, &original.session_id).await;
    let prep = in_flight
        .session_mut()
        .prepare_gateway_call(llm_start(), &HeaderMap::new())
        .await
        .unwrap();
    in_flight.gateway_call_prepared(prep.owner_subagent_id, prep.context.candidate_workers);
    let directory = manager.inner.lock().await;
    let mut restore = Box::pin(in_flight.restore());
    assert!(futures_util::poll!(&mut restore).is_pending());
    drop(restore);
    assert!(manager.session_activity.has_active());
    assert!(!manager.gateway_preparing.lock().unwrap().is_empty());
    drop(directory);
    tokio::time::timeout(
        Duration::from_secs(2),
        manager.session_activity.wait_for_idle(),
    )
    .await
    .expect("cancelled preparation must restore its session");
    let directory = manager.inner.lock().await;
    assert_eq!(directory[&original.session_id].active_gateway_calls, 1);
    drop(directory);
    assert!(manager.gateway_preparing.lock().unwrap().is_empty());
    assert!(
        session_gate(&manager.session_gates, &original.session_id)
            .await
            .try_lock()
            .is_ok()
    );
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn cancelled_ambiguous_gateway_preparation_releases_only_its_candidate_reservations() {
    let session_identifier = "cancelled-ambiguous";
    let manager = SessionManager::new(session_test_config());
    manager
        .apply_events(
            &HeaderMap::new(),
            vec![
                NormalizedEvent::AgentStarted(session_event(session_identifier, "SessionStart")),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: session_identifier.into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker-1".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
                NormalizedEvent::SubagentStarted(SubagentEvent {
                    session_id: session_identifier.into(),
                    agent_kind: AgentKind::ClaudeCode,
                    event_name: "SubagentStart".into(),
                    subagent_id: "worker-2".into(),
                    payload: json!({}),
                    metadata: json!({}),
                }),
            ],
        )
        .await
        .unwrap();
    let start = || LlmGatewayStart {
        session_id: Some(session_identifier.into()),
        ..llm_start()
    };
    let reservations = async || {
        manager.inner.lock().await[session_identifier]
            .active_subagent_gateway_calls
            .clone()
    };
    let original = manager
        .prepare_gateway_call(&HeaderMap::new(), start())
        .await
        .unwrap();
    let mut in_flight = detached_gateway_preparation(&manager, session_identifier).await;
    let prep = in_flight
        .session_mut()
        .prepare_gateway_call(start(), &HeaderMap::new())
        .await
        .unwrap();
    assert_eq!(prep.context.candidate_workers.len(), 2);
    in_flight.gateway_call_prepared(prep.owner_subagent_id, prep.context.candidate_workers);

    drop(in_flight);
    tokio::time::timeout(
        Duration::from_secs(2),
        manager.session_activity.wait_for_idle(),
    )
    .await
    .expect("cancelled preparation must restore its session");

    assert_eq!(
        reservations().await,
        HashMap::from([("worker-1".into(), 1), ("worker-2".into(), 1)])
    );
    manager
        .finish_gateway_call(&original.context, original.session_finish)
        .await;
    assert!(reservations().await.is_empty());
    manager.close_all("test_shutdown").await.unwrap();
}
