// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

const WORKER: &str = "worker";
const CLIENT: &str = "finished-subagent-client";
const FINISHED_WORKER_STATES: [(bool, bool); 4] =
    [(true, true), (true, false), (false, true), (false, false)];

async fn apply_claude_hook_as(
    manager: &SessionManager,
    client: &str,
    payload: Value,
) -> Result<(), CliError> {
    let outcome = crate::agents::shared::adapters::claude_code::adapt(payload, &HeaderMap::new());
    manager
        .apply_authenticated_events(&HeaderMap::new(), outcome.events, client)
        .await
}

async fn apply_claude_hook(manager: &SessionManager, payload: Value) -> Result<(), CliError> {
    apply_claude_hook_as(manager, CLIENT, payload).await
}

async fn finish_claude_worker(
    manager: &SessionManager,
    session_id: &str,
    announced: bool,
    stopped: bool,
) {
    let mut hooks = Vec::new();
    if announced {
        hooks.push(json!({"hook_event_name": "SessionStart"}));
    }
    hooks.push(json!({"hook_event_name": "UserPromptSubmit", "prompt": "delegate the work"}));
    hooks.push(json!({
        "hook_event_name": "SubagentStart", "agent_id": WORKER, "agent_type": "Explore"
    }));
    if stopped {
        hooks.push(json!({
            "hook_event_name": "SubagentStop", "agent_id": WORKER, "agent_type": "Explore"
        }));
    }
    hooks.push(json!({"hook_event_name": "Stop"}));
    for mut hook in hooks {
        hook["session_id"] = json!(session_id);
        apply_claude_hook(manager, hook).await.unwrap();
    }
}

fn late_worker_hook(session_id: &str, event: &str, tool_name: &str) -> Value {
    json!({
        "session_id": session_id, "hook_event_name": event,
        "agent_id": WORKER, "agent_type": "Explore",
        "tool_name": tool_name, "tool_use_id": "late-tool", "tool_input": {"command": "ls"},
    })
}

fn turn_starts(events: &[Event], turn_name: &str) -> usize {
    events
        .iter()
        .filter(|event| {
            event.name() == turn_name && event.scope_category() == Some(ScopeCategory::Start)
        })
        .count()
}

#[tokio::test]
async fn claude_finished_subagent_hooks_open_no_turn() {
    for (announced, stopped) in FINISHED_WORKER_STATES {
        let session_id = format!("finished-hooks-{announced}-{stopped}");
        let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
        let capture = Arc::clone(&captured);
        register_filtered_session_subscriber(
            &session_id,
            tracked_sessions(&[&session_id]),
            Arc::new(move |event| capture.lock().unwrap().push(event.clone())),
        );
        let manager = SessionManager::new(session_test_config());
        finish_claude_worker(&manager, &session_id, announced, stopped).await;
        let last_activity = manager
            .inner
            .lock()
            .await
            .get(&session_id)
            .map(|session| session.last_activity);

        for event in [
            "PreToolUse",
            "PostToolUse",
            "PreCompact",
            "Notification",
            "CustomHook",
            "Stop",
            "UserPromptSubmit",
            "SubagentStop",
        ] {
            apply_claude_hook(&manager, late_worker_hook(&session_id, event, "Bash"))
                .await
                .unwrap();
            let sessions = manager.inner.lock().await;
            assert_eq!(
                sessions.contains_key(&session_id),
                announced,
                "{session_id}: {event}"
            );
            if let Some(session) = sessions.get(&session_id) {
                assert!(
                    session.root_turn.handle().is_none(),
                    "{session_id}: {event}"
                );
                assert_eq!(session.turn_index, 1, "{session_id}: {event}");
                assert!(session.tools.is_empty(), "{session_id}: {event}");
                assert!(
                    session.correlation.pending_llm_hints.is_empty(),
                    "{session_id}: {event}"
                );
                assert_eq!(
                    Some(session.last_activity),
                    last_activity,
                    "{session_id}: {event}"
                );
            }
        }

        manager.close_all("test_shutdown").await.unwrap();
        flush_subscribers().unwrap();
        deregister_subscriber(&session_id).unwrap();
        let events = captured.lock().unwrap();
        assert_eq!(turn_starts(&events, "claude-code-turn"), 1, "{session_id}");
        assert!(
            events.iter().all(|event| event.name() != "Bash"),
            "{session_id}"
        );
    }
}

#[tokio::test]
async fn finished_subagent_session_hooks_are_recognized_by_any_child_id_key() {
    for key in ["agent_id", "subagent_id"] {
        let session_id = format!("finished-session-hook-{key}");
        let manager = SessionManager::new(session_test_config());
        finish_claude_worker(&manager, &session_id, false, true).await;

        apply_claude_hook(
            &manager,
            json!({"session_id": session_id, "hook_event_name": "CustomHook", key: WORKER}),
        )
        .await
        .unwrap();
        let opened_session = manager.inner.lock().await.contains_key(&session_id);
        apply_claude_hook(
            &manager,
            json!({
                "session_id": session_id, "hook_event_name": "UserPromptSubmit",
                "prompt": "next task"
            }),
        )
        .await
        .unwrap();
        apply_claude_hook(
            &manager,
            json!({"session_id": session_id, "hook_event_name": "Stop", key: WORKER}),
        )
        .await
        .unwrap();

        assert!(!opened_session, "{key}");
        assert!(
            manager
                .inner
                .lock()
                .await
                .get(&session_id)
                .is_some_and(|session| session.root_turn.is_open()),
            "{key}"
        );
        manager.close_all("test_shutdown").await.unwrap();
    }
}

#[tokio::test]
async fn finished_subagent_tool_start_still_passes_guardrails() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    const GUARDRAIL: &str = "cli-session-finished-subagent-tool";
    const DENIED_TOOL: &str = "finished-subagent-denied-tool";
    let _ = deregister_tool_conditional_execution_guardrail(GUARDRAIL);
    register_tool_conditional_execution_guardrail(
        GUARDRAIL,
        1,
        Arc::new(|name, _| {
            Box::pin(async move { Ok((name == DENIED_TOOL).then(|| "denied".to_string())) })
        }),
    )
    .unwrap();
    let _guardrail_cleanup = ToolGuardrailCleanup(GUARDRAIL);

    for (announced, stopped) in FINISHED_WORKER_STATES {
        let session_id = format!("finished-guardrail-{announced}-{stopped}");
        let manager = SessionManager::new(session_test_config());
        finish_claude_worker(&manager, &session_id, announced, stopped).await;

        let error = apply_claude_hook(
            &manager,
            late_worker_hook(&session_id, "PreToolUse", DENIED_TOOL),
        )
        .await
        .unwrap_err();
        apply_claude_hook(
            &manager,
            late_worker_hook(&session_id, "PreToolUse", "Bash"),
        )
        .await
        .unwrap();

        assert_eq!(error.log_kind(), "guardrail_rejected", "{session_id}");
        let sessions = manager.inner.lock().await;
        assert_eq!(
            sessions.contains_key(&session_id),
            announced,
            "{session_id}"
        );
        if let Some(session) = sessions.get(&session_id) {
            assert!(session.root_turn.handle().is_none(), "{session_id}");
            assert_eq!(session.turn_index, 1, "{session_id}");
            assert!(session.tools.is_empty(), "{session_id}");
        }
        drop(sessions);
        manager.close_all("test_shutdown").await.unwrap();
    }

    let manager = SessionManager::new(session_test_config());
    let child = "finished-guardrail-child-session";
    finish_codex_child_session(&manager, "finished-guardrail-parent-session", child).await;
    let error = manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            late_child_session_hook(child, "PreToolUse", DENIED_TOOL),
            "lineage-owner",
        )
        .await
        .unwrap_err();
    assert_eq!(error.log_kind(), "guardrail_rejected");
    assert!(!manager.inner.lock().await.contains_key(child));
    manager.close_all("test_shutdown").await.unwrap();
}

fn finished_worker_request(
    session_id: &str,
    request_class: Option<&str>,
) -> (HeaderMap, LlmGatewayStart) {
    let mut headers = HeaderMap::new();
    if let Some(request_class) = request_class {
        headers.insert(
            "x-claude-code-request-class",
            request_class.parse().unwrap(),
        );
    }
    let mut start = llm_start_with_messages_task(session_id, "inspect the finished worker task");
    start.subagent_id = Some(WORKER.into());
    (headers, start)
}

#[tokio::test]
async fn claude_finished_subagent_model_calls_open_no_turn() {
    for stopped in [true, false] {
        let session_id = format!("finished-model-call-{stopped}");
        let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
        let capture = Arc::clone(&captured);
        register_filtered_session_subscriber(
            &session_id,
            tracked_sessions(&[&session_id]),
            Arc::new(move |event| capture.lock().unwrap().push(event.clone())),
        );
        let manager = SessionManager::new(session_test_config());
        finish_claude_worker(&manager, &session_id, true, stopped).await;
        let last_activity = manager.inner.lock().await[&session_id].last_activity;

        for request_class in [None, Some("subagent"), Some("main"), Some("auxiliary")] {
            let (headers, start) = finished_worker_request(&session_id, request_class);
            let prep = manager.prepare_gateway_call(&headers, start).await.unwrap();
            manager
                .finish_gateway_call(&prep.context, prep.session_finish)
                .await;

            assert_eq!(
                prep.owner_subagent_id.as_deref(),
                Some(WORKER),
                "{session_id}: {request_class:?}"
            );
            assert!(prep.parent.is_none(), "{session_id}: {request_class:?}");
            assert!(
                !prep.record_task_response,
                "{session_id}: {request_class:?}"
            );
            let sessions = manager.inner.lock().await;
            let session = &sessions[&session_id];
            assert!(
                session.root_turn.handle().is_none(),
                "{session_id}: {request_class:?}"
            );
            assert_eq!(session.turn_index, 1, "{session_id}: {request_class:?}");
            assert!(
                session.correlation.llm_request_affinity.is_empty(),
                "{session_id}: {request_class:?}"
            );
            assert_eq!(
                session.last_activity, last_activity,
                "{session_id}: {request_class:?}"
            );
        }

        apply_claude_hook(
            &manager,
            json!({
                "session_id": session_id, "hook_event_name": "UserPromptSubmit",
                "prompt": "continue without the worker"
            }),
        )
        .await
        .unwrap();
        let (headers, mut parent_start) = finished_worker_request(&session_id, None);
        parent_start.subagent_id = None;
        let parent = manager
            .prepare_gateway_call(&headers, parent_start)
            .await
            .unwrap();
        let parent_response = json!({
            "content": [
                {"type": "text", "text": "parent answer"},
                {"type": "tool_use", "id": "parent-tool", "name": "Read", "input": {}}
            ]
        });
        manager
            .record_gateway_response_hints(&parent.context, Cow::Borrowed(&parent_response), None)
            .await;
        manager
            .finish_gateway_call(&parent.context, parent.session_finish)
            .await;
        let reviewer = llm_start_with_messages_task(&session_id, "review the parent change");
        let (turn, last_activity, affinity) = {
            let mut sessions = manager.inner.lock().await;
            let session = sessions.get_mut(&session_id).unwrap();
            session.record_llm_request_affinity(
                &reviewer.provider,
                &reviewer.request,
                Some("reviewer"),
            );
            (
                session.root_turn.handle().unwrap().uuid,
                session.last_activity,
                session.correlation.llm_request_affinity.clone(),
            )
        };
        let (headers, start) = finished_worker_request(&session_id, None);
        let prep = manager.prepare_gateway_call(&headers, start).await.unwrap();
        manager
            .record_gateway_response_hints(
                &prep.context,
                Cow::Owned(json!({
                    "content": [
                        {"type": "text", "text": "late worker answer"},
                        {"type": "tool_use", "id": "late-worker-tool", "name": "Bash", "input": {}}
                    ]
                })),
                None,
            )
            .await;
        manager
            .finish_gateway_call(&prep.context, prep.session_finish)
            .await;

        assert_eq!(
            prep.owner_subagent_id.as_deref(),
            Some(WORKER),
            "{session_id}"
        );
        assert_eq!(prep.parent.as_ref().unwrap().uuid, turn, "{session_id}");
        {
            let sessions = manager.inner.lock().await;
            let session = &sessions[&session_id];
            assert_eq!(
                session.root_turn.handle().unwrap().uuid,
                turn,
                "{session_id}"
            );
            assert_eq!(session.turn_index, 2, "{session_id}");
            assert_eq!(
                session.root_turn.model_output(),
                Some(&parent_response),
                "{session_id}"
            );
            assert_eq!(
                session
                    .correlation
                    .pending_tool_hints
                    .iter()
                    .map(|pending| pending.hint.tool_call_id.as_deref())
                    .collect::<Vec<_>>(),
                [Some("parent-tool")],
                "{session_id}"
            );
            assert!(!affinity.is_empty(), "{session_id}");
            assert_eq!(
                session.correlation.llm_request_affinity, affinity,
                "{session_id}"
            );
            assert_eq!(session.last_activity, last_activity, "{session_id}");
        }

        manager.close_all("test_shutdown").await.unwrap();
        flush_subscribers().unwrap();
        deregister_subscriber(&session_id).unwrap();
        let events = captured.lock().unwrap();
        assert_eq!(turn_starts(&events, "claude-code-turn"), 2, "{session_id}");
    }
}

#[tokio::test]
async fn codex_finished_child_model_calls_open_no_turn() {
    let root_id = "finished-model-call-root";
    let child_id = "finished-model-call-child";
    let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
    let capture = Arc::clone(&captured);
    register_filtered_session_subscriber(
        root_id,
        tracked_sessions(&[root_id]),
        Arc::new(move |event| capture.lock().unwrap().push(event.clone())),
    );
    let manager = SessionManager::new(session_test_config());
    for (event, agent) in [
        ("SessionStart", root_id),
        ("UserPromptSubmit", root_id),
        ("SubagentStart", child_id),
        ("SubagentStop", child_id),
        ("Stop", root_id),
    ] {
        apply_owned_codex_hook(
            &manager,
            json!({"session_id": root_id, "hook_event_name": event, "agent_id": agent}),
        )
        .await;
    }

    let mut start = llm_start_with_responses_task(root_id, "inspect the finished child task");
    start.subagent_id = Some(child_id.into());
    let prep = manager
        .prepare_gateway_call(&HeaderMap::new(), start)
        .await
        .unwrap();
    manager
        .finish_gateway_call(&prep.context, prep.session_finish)
        .await;

    assert_eq!(prep.owner_subagent_id.as_deref(), Some(child_id));
    assert!(prep.parent.is_none());
    assert!(!prep.record_task_response);
    {
        let sessions = manager.inner.lock().await;
        let root = &sessions[root_id];
        assert!(root.root_turn.handle().is_none());
        assert!(root.task_scope.is_none());
        assert_eq!(root.turn_index, 1);
    }
    manager.close_all("test_shutdown").await.unwrap();
    flush_subscribers().unwrap();
    deregister_subscriber(root_id).unwrap();
    let events = captured.lock().unwrap();
    assert_eq!(turn_starts(&events, "codex-turn"), 1);
    assert_eq!(turn_starts(&events, "codex-task"), 1);
}

#[tokio::test]
async fn claude_finished_subagent_model_call_after_session_removal_opens_no_turn() {
    for stopped in [true, false] {
        let session_id = format!("finished-model-call-removed-{stopped}");
        let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
        let capture = Arc::clone(&captured);
        register_filtered_session_subscriber(
            &session_id,
            tracked_sessions(&[&session_id]),
            Arc::new(move |event| capture.lock().unwrap().push(event.clone())),
        );
        let manager = SessionManager::new(session_test_config());
        finish_claude_worker(&manager, &session_id, false, stopped).await;
        assert!(
            !manager.inner.lock().await.contains_key(&session_id),
            "{session_id}"
        );

        let (headers, start) = finished_worker_request(&session_id, None);
        let prep = manager.prepare_gateway_call(&headers, start).await.unwrap();
        let opened_turn = manager.inner.lock().await[&session_id].root_turn.is_open();
        manager
            .finish_gateway_call(&prep.context, prep.session_finish)
            .await;

        assert_eq!(
            prep.owner_subagent_id.as_deref(),
            Some(WORKER),
            "{session_id}"
        );
        assert!(prep.parent.is_none(), "{session_id}");
        assert!(!prep.record_task_response, "{session_id}");
        assert!(!opened_turn, "{session_id}");
        assert!(
            !manager.inner.lock().await.contains_key(&session_id),
            "{session_id}"
        );
        manager.close_all("test_shutdown").await.unwrap();
        flush_subscribers().unwrap();
        deregister_subscriber(&session_id).unwrap();
        let events = captured.lock().unwrap();
        assert_eq!(turn_starts(&events, "claude-code-turn"), 1, "{session_id}");
    }
}

#[tokio::test]
async fn codex_finished_child_model_call_after_session_removal_opens_no_turn() {
    let root_id = "finished-model-call-removed-root";
    let child_id = "finished-model-call-removed-child";
    let manager = SessionManager::new(session_test_config());
    for (event, agent) in [
        ("UserPromptSubmit", root_id),
        ("SubagentStart", child_id),
        ("SubagentStop", child_id),
        ("Stop", root_id),
    ] {
        apply_owned_codex_hook(
            &manager,
            json!({"session_id": root_id, "hook_event_name": event, "agent_id": agent}),
        )
        .await;
    }
    assert!(!manager.inner.lock().await.contains_key(root_id));

    let mut start = llm_start_with_responses_task(root_id, "inspect the finished child task");
    start.subagent_id = Some(child_id.into());
    let prep = manager
        .prepare_gateway_call(&HeaderMap::new(), start)
        .await
        .unwrap();
    let (opened_turn, opened_task) = {
        let sessions = manager.inner.lock().await;
        let root = &sessions[root_id];
        (root.root_turn.is_open(), root.task_scope.is_some())
    };
    manager
        .finish_gateway_call(&prep.context, prep.session_finish)
        .await;

    assert_eq!(prep.owner_subagent_id.as_deref(), Some(child_id));
    assert!(!prep.record_task_response);
    assert!(!opened_turn);
    assert!(!opened_task);
    assert!(!manager.inner.lock().await.contains_key(root_id));
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn finished_subagent_recall_is_scoped_to_session_owner_and_known_ids() {
    let manager = SessionManager::new(session_test_config());
    for (session_id, client, subagent_id, finished) in [
        ("finished-recall-same-client", CLIENT, WORKER, true),
        (
            "finished-recall-other-client",
            "other-client",
            WORKER,
            false,
        ),
        ("finished-recall-unknown-worker", CLIENT, "stranger", false),
    ] {
        finish_claude_worker(&manager, session_id, false, true).await;
        apply_claude_hook_as(
            &manager,
            client,
            json!({
                "session_id": session_id, "hook_event_name": "UserPromptSubmit",
                "prompt": "continue without the worker"
            }),
        )
        .await
        .unwrap();
        let turn = manager.inner.lock().await[session_id]
            .root_turn
            .handle()
            .unwrap()
            .uuid;

        let (headers, mut start) = finished_worker_request(session_id, None);
        start.subagent_id = Some(subagent_id.into());
        let prep = manager.prepare_gateway_call(&headers, start).await.unwrap();
        manager
            .finish_gateway_call(&prep.context, prep.session_finish)
            .await;

        assert_eq!(
            prep.owner_subagent_id.as_deref(),
            finished.then_some(subagent_id),
            "{session_id}"
        );
        assert_eq!(prep.record_task_response, !finished, "{session_id}");
        assert_eq!(prep.parent.as_ref().unwrap().uuid, turn, "{session_id}");
    }
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn claude_internal_model_call_for_unknown_subagent_stays_on_root() {
    let session_id = "finished-internal-unknown-worker";
    let manager = SessionManager::new(session_test_config());
    finish_claude_worker(&manager, session_id, true, true).await;
    apply_claude_hook(
        &manager,
        json!({
            "session_id": session_id, "hook_event_name": "UserPromptSubmit",
            "prompt": "continue without the worker"
        }),
    )
    .await
    .unwrap();
    let turn = manager.inner.lock().await[session_id]
        .root_turn
        .handle()
        .unwrap()
        .uuid;

    let (headers, mut start) = finished_worker_request(session_id, Some("auxiliary"));
    start.subagent_id = Some("stranger".into());
    let prep = manager.prepare_gateway_call(&headers, start).await.unwrap();
    manager
        .finish_gateway_call(&prep.context, prep.session_finish)
        .await;

    assert!(prep.owner_subagent_id.is_none());
    assert_eq!(prep.metadata["llm_correlation_status"], "harness_internal");
    assert!(!prep.record_task_response);
    assert_eq!(prep.parent.as_ref().unwrap().uuid, turn);
    let sessions = manager.inner.lock().await;
    assert_eq!(sessions[session_id].root_turn.handle().unwrap().uuid, turn);
    assert!(
        !sessions[session_id]
            .completed_subagents
            .contains("stranger")
    );
    drop(sessions);
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn finished_subagent_recall_requires_the_same_harness() {
    let session_id = "finished-recall-other-harness";
    let manager = SessionManager::new(session_test_config());
    finish_claude_worker(&manager, session_id, false, true).await;

    let mut start = llm_start_with_responses_task(session_id, "inspect the finished worker task");
    start.subagent_id = Some(WORKER.into());
    let prep = manager
        .prepare_gateway_call(&HeaderMap::new(), start)
        .await
        .unwrap();
    manager
        .finish_gateway_call(&prep.context, prep.session_finish)
        .await;

    assert!(prep.owner_subagent_id.is_none());
    assert!(prep.record_task_response);
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn claude_subagent_closed_by_turn_end_restarts_on_a_new_start() {
    for announced in [true, false] {
        let session_id = format!("restarted-worker-{announced}");
        let manager = SessionManager::new(session_test_config());
        finish_claude_worker(&manager, &session_id, announced, false).await;

        for mut hook in [
            json!({"hook_event_name": "UserPromptSubmit", "prompt": "resume the worker"}),
            json!({"hook_event_name": "SubagentStart", "agent_id": WORKER, "agent_type": "Explore"}),
        ] {
            hook["session_id"] = json!(session_id);
            apply_claude_hook(&manager, hook).await.unwrap();
        }
        apply_claude_hook(
            &manager,
            late_worker_hook(&session_id, "PreToolUse", "Bash"),
        )
        .await
        .unwrap();
        let tool_owners = {
            let sessions = manager.inner.lock().await;
            let session = &sessions[&session_id];
            assert!(session.subagents.contains_key(WORKER), "{session_id}");
            session
                .tools
                .values()
                .map(|tool| tool.owner_subagent_id.clone())
                .collect::<Vec<_>>()
        };
        for event in ["PostToolUse", "SubagentStop"] {
            apply_claude_hook(&manager, late_worker_hook(&session_id, event, "Bash"))
                .await
                .unwrap();
        }

        assert_eq!(tool_owners, [Some(WORKER.to_owned())], "{session_id}");
        {
            let sessions = manager.inner.lock().await;
            let session = &sessions[&session_id];
            assert!(session.tools.is_empty(), "{session_id}");
            assert!(session.subagents.is_empty(), "{session_id}");
            assert!(session.completed_subagents.contains(WORKER), "{session_id}");
        }
        manager.close_all("test_shutdown").await.unwrap();
    }
}

#[tokio::test]
async fn idle_sweep_remembers_closed_subagent_after_session_removal() {
    for cancelled in [false, true] {
        let session_id = format!("idle-closed-worker-{cancelled}");
        let manager = SessionManager::new(session_test_config());
        for mut hook in [
            json!({"hook_event_name": "UserPromptSubmit", "prompt": "delegate the work"}),
            json!({"hook_event_name": "SubagentStart", "agent_id": WORKER, "agent_type": "Explore"}),
        ] {
            hook["session_id"] = json!(session_id);
            apply_claude_hook(&manager, hook).await.unwrap();
        }
        let sweep_at = Instant::now() + AGENT_IDLE_TIMEOUT + Duration::from_secs(1);
        if cancelled {
            let completions = manager.completions.lock().await;
            let mut sweep = Box::pin(manager.close_idle_sessions_at(
                sweep_at,
                AGENT_IDLE_TIMEOUT,
                "idle_timeout",
            ));
            assert!(futures_util::poll!(&mut sweep).is_pending(), "{session_id}");
            drop(sweep);
            drop(completions);
            manager.session_activity.wait_for_idle().await;
        } else {
            manager
                .close_idle_sessions_at(sweep_at, AGENT_IDLE_TIMEOUT, "idle_timeout")
                .await
                .unwrap();
        }
        assert!(
            manager.completions.lock().await.contains_child(
                Some(CLIENT),
                &session_id,
                AgentKind::ClaudeCode,
                WORKER
            ),
            "{session_id}"
        );

        apply_claude_hook(
            &manager,
            late_worker_hook(&session_id, "PreToolUse", "Bash"),
        )
        .await
        .unwrap();
        assert!(
            !manager.inner.lock().await.contains_key(&session_id),
            "{session_id}"
        );
        let (headers, start) = finished_worker_request(&session_id, None);
        let prep = manager.prepare_gateway_call(&headers, start).await.unwrap();
        let opened_turn = manager.inner.lock().await[&session_id].root_turn.is_open();
        manager
            .finish_gateway_call(&prep.context, prep.session_finish)
            .await;

        assert_eq!(
            prep.owner_subagent_id.as_deref(),
            Some(WORKER),
            "{session_id}"
        );
        assert!(!opened_turn, "{session_id}");
        manager.close_all("test_shutdown").await.unwrap();
    }
}

#[tokio::test]
async fn model_call_finishing_after_its_subagent_closed_keeps_activity() {
    let session_id = "closed-mid-call";
    let manager = SessionManager::new(session_test_config());
    for mut hook in [
        json!({"hook_event_name": "SessionStart"}),
        json!({"hook_event_name": "UserPromptSubmit", "prompt": "delegate the work"}),
        json!({"hook_event_name": "SubagentStart", "agent_id": WORKER, "agent_type": "Explore"}),
    ] {
        hook["session_id"] = json!(session_id);
        apply_claude_hook(&manager, hook).await.unwrap();
    }
    let (headers, start) = finished_worker_request(session_id, None);
    let prep = manager.prepare_gateway_call(&headers, start).await.unwrap();
    apply_claude_hook(
        &manager,
        json!({
            "session_id": session_id, "hook_event_name": "SubagentStop",
            "agent_id": WORKER, "agent_type": "Explore"
        }),
    )
    .await
    .unwrap();
    let last_activity = manager.inner.lock().await[session_id].last_activity;

    manager
        .finish_gateway_call(&prep.context, prep.session_finish)
        .await;

    {
        let sessions = manager.inner.lock().await;
        let session = &sessions[session_id];
        assert_eq!(session.last_activity, last_activity);
        assert_eq!(session.active_gateway_calls, 0);
        assert!(session.active_subagent_gateway_calls.is_empty());
    }
    manager.close_all("test_shutdown").await.unwrap();
}

async fn start_codex_child_session(manager: &SessionManager, parent: &str, child: &str) {
    for payload in [
        json!({"session_id": parent, "hook_event_name": "SessionStart"}),
        json!({"session_id": parent, "hook_event_name": "UserPromptSubmit", "prompt": "delegate"}),
        json!({
            "session_id": child, "hook_event_name": "SessionStart",
            "source": {"subagent": {"thread_spawn": {"parent_thread_id": parent}}}
        }),
    ] {
        apply_owned_codex_hook(manager, payload).await;
    }
}

async fn finish_codex_child_session(manager: &SessionManager, parent: &str, child: &str) {
    start_codex_child_session(manager, parent, child).await;
    apply_owned_codex_hook(
        manager,
        json!({"session_id": child, "hook_event_name": "SessionEnd"}),
    )
    .await;
    assert!(!has_alignment_alias(manager, child).await);
}

fn late_child_session_hook(child: &str, event: &str, tool_name: &str) -> Vec<NormalizedEvent> {
    crate::agents::shared::adapters::codex::adapt(
        json!({
            "session_id": child, "hook_event_name": event,
            "tool_name": tool_name, "tool_call_id": "late-child-tool", "tool_input": {}
        }),
        &HeaderMap::new(),
    )
    .events
}

#[tokio::test]
async fn codex_child_session_hooks_after_its_alias_cleared_open_no_session() {
    let manager = SessionManager::new(session_test_config());
    let parent = "alias-parent-thread";
    let child = "alias-child-thread";
    finish_codex_child_session(&manager, parent, child).await;
    let last_activity = manager.inner.lock().await[parent].last_activity;

    for event in [
        "PreToolUse",
        "PostToolUse",
        "UserPromptSubmit",
        "Stop",
        "SessionEnd",
    ] {
        manager
            .apply_authenticated_events(
                &HeaderMap::new(),
                late_child_session_hook(child, event, "Bash"),
                "lineage-owner",
            )
            .await
            .unwrap();
        let sessions = manager.inner.lock().await;
        assert!(!sessions.contains_key(child), "{event}");
        assert!(sessions[parent].tools.is_empty(), "{event}");
        assert_eq!(sessions[parent].last_activity, last_activity, "{event}");
    }

    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            late_child_session_hook(child, "UserPromptSubmit", "Bash"),
            "another-client",
        )
        .await
        .unwrap();
    assert!(manager.inner.lock().await[child].root_turn.is_open());
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn codex_child_session_model_call_after_its_alias_cleared_opens_no_turn() {
    let manager = SessionManager::new(session_test_config());
    let parent = "alias-call-parent";
    let child = "alias-call-child";
    finish_codex_child_session(&manager, parent, child).await;
    let (turn_index, last_activity) = {
        let sessions = manager.inner.lock().await;
        (sessions[parent].turn_index, sessions[parent].last_activity)
    };

    let prep = manager
        .prepare_gateway_call(
            &HeaderMap::new(),
            llm_start_with_responses_task(child, "inspect the finished child task"),
        )
        .await
        .unwrap();
    let opened_turn = manager.inner.lock().await[child].root_turn.is_open();
    manager
        .finish_gateway_call(&prep.context, prep.session_finish)
        .await;

    assert_eq!(prep.session_id, child);
    assert_eq!(prep.owner_subagent_id.as_deref(), Some(child));
    assert!(prep.parent.is_none());
    assert!(!prep.record_task_response);
    assert!(!opened_turn);
    let sessions = manager.inner.lock().await;
    assert!(!sessions.contains_key(child));
    assert_eq!(sessions[parent].turn_index, turn_index);
    assert_eq!(sessions[parent].last_activity, last_activity);
    drop(sessions);
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn child_session_model_call_is_owned_by_the_child_session_whatever_child_it_names() {
    for finished in [false, true] {
        let manager = SessionManager::new(session_test_config());
        let parent = format!("alias-identity-parent-{finished}");
        let child = format!("alias-identity-child-{finished}");
        if finished {
            finish_codex_child_session(&manager, &parent, &child).await;
        } else {
            start_codex_child_session(&manager, &parent, &child).await;
        }
        let mut start = llm_start_with_responses_task(&child, "work in the child session");
        start.subagent_id = Some("stranger".into());

        let prep = manager
            .prepare_gateway_call(&HeaderMap::new(), start)
            .await
            .unwrap();
        manager
            .finish_gateway_call(&prep.context, prep.session_finish)
            .await;

        assert_eq!(
            prep.owner_subagent_id.as_deref(),
            Some(child.as_str()),
            "{child}"
        );
        manager.close_all("test_shutdown").await.unwrap();
    }
}

#[tokio::test]
async fn restarted_child_session_keeps_its_pending_model_call_counted() {
    let manager = SessionManager::new(session_test_config());
    let parent = "alias-readopted-parent";
    let child = "alias-readopted-child";
    finish_codex_child_session(&manager, parent, child).await;
    let prep = manager
        .prepare_gateway_call(
            &HeaderMap::new(),
            llm_start_with_responses_task(child, "inspect the finished child task"),
        )
        .await
        .unwrap();

    apply_owned_codex_hook(
        &manager,
        json!({
            "session_id": child, "hook_event_name": "SessionStart",
            "source": {"subagent": {"thread_spawn": {"parent_thread_id": parent}}}
        }),
    )
    .await;

    let pending_calls = manager
        .inner
        .lock()
        .await
        .get(child)
        .map(|session| session.active_gateway_calls);
    manager
        .finish_gateway_call(&prep.context, prep.session_finish)
        .await;
    assert!(has_alignment_alias(&manager, child).await);
    assert_eq!(pending_calls, Some(1));
    assert!(!manager.inner.lock().await.contains_key(child));
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn codex_child_session_starts_again_after_its_alias_cleared() {
    for as_child in [true, false] {
        let manager = SessionManager::new(session_test_config());
        let parent = format!("alias-restart-parent-{as_child}");
        let child = format!("alias-restart-child-{as_child}");
        finish_codex_child_session(&manager, &parent, &child).await;

        let mut start = json!({"session_id": child, "hook_event_name": "SessionStart"});
        if as_child {
            start["source"] = json!({"subagent": {"thread_spawn": {"parent_thread_id": parent}}});
        }
        apply_owned_codex_hook(&manager, start).await;
        apply_owned_codex_hook(
            &manager,
            json!({"session_id": child, "hook_event_name": "UserPromptSubmit", "prompt": "resume"}),
        )
        .await;
        manager
            .apply_authenticated_events(
                &HeaderMap::new(),
                late_child_session_hook(&child, "PreToolUse", "Bash"),
                "lineage-owner",
            )
            .await
            .unwrap();

        assert_eq!(
            has_alignment_alias(&manager, &child).await,
            as_child,
            "{child}"
        );
        let sessions = manager.inner.lock().await;
        assert_eq!(
            sessions[&parent].subagents.contains_key(&child),
            as_child,
            "{child}"
        );
        assert_eq!(
            sessions
                .get(&child)
                .is_some_and(|session| session.root_turn.is_open()),
            !as_child,
            "{child}"
        );
        let owner = if as_child { &parent } else { &child };
        assert_eq!(
            sessions[owner]
                .tools
                .values()
                .map(|tool| tool.owner_subagent_id.clone())
                .collect::<Vec<_>>(),
            [as_child.then(|| child.clone())],
            "{child}"
        );
        drop(sessions);
        manager.close_all("test_shutdown").await.unwrap();
    }
}

#[tokio::test]
async fn live_session_with_a_finished_child_id_keeps_its_model_calls() {
    let manager = SessionManager::new(session_test_config());
    let parent = "alias-live-parent";
    let child = "alias-live-child";
    finish_codex_child_session(&manager, parent, child).await;
    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            late_child_session_hook(child, "UserPromptSubmit", "Bash"),
            "another-client",
        )
        .await
        .unwrap();
    let turn = manager.inner.lock().await[child]
        .root_turn
        .handle()
        .unwrap()
        .uuid;

    let prep = manager
        .prepare_gateway_call(
            &HeaderMap::new(),
            llm_start_with_responses_task(child, "work in the live session"),
        )
        .await
        .unwrap();
    manager
        .finish_gateway_call(&prep.context, prep.session_finish)
        .await;

    assert_eq!(prep.session_id, child);
    assert!(prep.owner_subagent_id.is_none());
    assert!(prep.record_task_response);
    assert_eq!(prep.parent.as_ref().unwrap().uuid, turn);
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn finished_child_session_recall_requires_a_matching_known_owner() {
    for (claimant, finished) in [("lineage-owner", true), ("another-client", false)] {
        let manager = SessionManager::new(session_test_config());
        let parent = format!("alias-claimed-parent-{finished}");
        let child = format!("alias-claimed-child-{finished}");
        finish_codex_child_session(&manager, &parent, &child).await;
        manager
            .authenticated_reservations
            .lock()
            .await
            .insert(child.clone(), (claimant.into(), 1));

        let prep = manager
            .prepare_gateway_call(
                &HeaderMap::new(),
                llm_start_with_responses_task(&child, "inspect the finished child task"),
            )
            .await
            .unwrap();
        manager
            .finish_gateway_call(&prep.context, prep.session_finish)
            .await;

        assert_eq!(
            prep.owner_subagent_id.as_deref(),
            finished.then_some(child.as_str()),
            "{claimant}"
        );
        assert_eq!(prep.record_task_response, !finished, "{claimant}");
        manager.close_all("test_shutdown").await.unwrap();
    }
}

#[tokio::test]
async fn late_work_overlapping_a_finished_child_session_call_opens_no_turn() {
    for late_prompt in [false, true] {
        let manager = SessionManager::new(session_test_config());
        let parent = format!("alias-overlap-parent-{late_prompt}");
        let child = format!("alias-overlap-child-{late_prompt}");
        finish_codex_child_session(&manager, &parent, &child).await;
        let first = manager
            .prepare_gateway_call(
                &HeaderMap::new(),
                llm_start_with_responses_task(&child, "inspect the finished child task"),
            )
            .await
            .unwrap();

        if late_prompt {
            manager
                .apply_authenticated_events(
                    &HeaderMap::new(),
                    late_child_session_hook(&child, "UserPromptSubmit", "Bash"),
                    "lineage-owner",
                )
                .await
                .unwrap();
            assert!(manager.inner.lock().await.contains_key(&child), "{child}");
        } else {
            let second = manager
                .prepare_gateway_call(
                    &HeaderMap::new(),
                    llm_start_with_responses_task(&child, "inspect the finished child task again"),
                )
                .await
                .unwrap();
            let opened_turn = manager.inner.lock().await[&child].root_turn.is_open();
            manager
                .finish_gateway_call(&second.context, second.session_finish)
                .await;
            assert_eq!(
                second.owner_subagent_id.as_deref(),
                Some(child.as_str()),
                "{child}"
            );
            assert!(!second.record_task_response, "{child}");
            assert!(!opened_turn, "{child}");
        }
        manager
            .finish_gateway_call(&first.context, first.session_finish)
            .await;

        assert_eq!(
            first.owner_subagent_id.as_deref(),
            Some(child.as_str()),
            "{child}"
        );
        assert!(!manager.inner.lock().await.contains_key(&child), "{child}");
        manager.close_all("test_shutdown").await.unwrap();
    }
}

#[tokio::test]
async fn finished_child_session_recall_requires_the_same_harness() {
    for via_hook in [false, true] {
        let manager = SessionManager::new(session_test_config());
        let parent = format!("alias-other-harness-parent-{via_hook}");
        let child = format!("alias-other-harness-child-{via_hook}");
        finish_codex_child_session(&manager, &parent, &child).await;

        if via_hook {
            apply_claude_hook_as(
                &manager,
                "lineage-owner",
                json!({
                    "session_id": child, "hook_event_name": "UserPromptSubmit",
                    "prompt": "start unrelated work"
                }),
            )
            .await
            .unwrap();
            assert!(
                manager.inner.lock().await[&child].root_turn.is_open(),
                "{child}"
            );
        } else {
            let prep = manager
                .prepare_gateway_call(
                    &HeaderMap::new(),
                    llm_start_with_messages_task(&child, "start unrelated work"),
                )
                .await
                .unwrap();
            manager
                .finish_gateway_call(&prep.context, prep.session_finish)
                .await;
            assert!(prep.owner_subagent_id.is_none(), "{child}");
            assert!(prep.record_task_response, "{child}");
        }
        manager.close_all("test_shutdown").await.unwrap();
    }
}

#[tokio::test]
async fn overlapping_call_from_another_harness_resolves_normally() {
    let manager = SessionManager::new(session_test_config());
    let child = "alias-other-harness-overlap-child";
    finish_codex_child_session(&manager, "alias-other-harness-overlap-parent", child).await;
    let late = manager
        .prepare_gateway_call(
            &HeaderMap::new(),
            llm_start_with_responses_task(child, "inspect the finished child task"),
        )
        .await
        .unwrap();

    let other = manager
        .prepare_gateway_call(
            &HeaderMap::new(),
            llm_start_with_messages_task(child, "start unrelated work"),
        )
        .await
        .unwrap();
    manager
        .finish_gateway_call(&other.context, other.session_finish)
        .await;
    manager
        .finish_gateway_call(&late.context, late.session_finish)
        .await;

    assert_eq!(late.owner_subagent_id.as_deref(), Some(child));
    assert!(other.owner_subagent_id.is_none());
    assert!(other.record_task_response);
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn hooks_that_add_no_work_keep_a_finished_subagent_model_call_counted() {
    for (index, mut hook) in [
        late_worker_hook("", "PreToolUse", "Bash"),
        json!({"hook_event_name": "Notification", "message": "waiting for input"}),
        json!({"hook_event_name": "Stop"}),
        json!({"hook_event_name": "SessionEnd"}),
    ]
    .into_iter()
    .enumerate()
    {
        let session_id = format!("finished-call-kept-{index}");
        hook["session_id"] = json!(session_id);
        let manager = SessionManager::new(session_test_config());
        finish_claude_worker(&manager, &session_id, false, true).await;
        let (headers, start) = finished_worker_request(&session_id, None);
        let prep = manager.prepare_gateway_call(&headers, start).await.unwrap();

        apply_claude_hook(&manager, hook).await.unwrap();

        assert!(manager.has_open_sessions().await, "{session_id}");
        manager
            .finish_gateway_call(&prep.context, prep.session_finish)
            .await;
        assert!(
            !manager.inner.lock().await.contains_key(&session_id),
            "{session_id}"
        );
        manager.close_all("test_shutdown").await.unwrap();
    }
}

#[tokio::test]
async fn pending_model_call_stays_counted_after_the_root_turn_closes() {
    for late_worker_call in [true, false] {
        let session_id = format!("pending-call-after-turn-{late_worker_call}");
        let manager = SessionManager::new(session_test_config());
        let prompt = json!({
            "session_id": session_id, "hook_event_name": "UserPromptSubmit", "prompt": "next task"
        });
        let (headers, mut start) = finished_worker_request(&session_id, None);
        let prep = if late_worker_call {
            finish_claude_worker(&manager, &session_id, false, true).await;
            let prep = manager.prepare_gateway_call(&headers, start).await.unwrap();
            apply_claude_hook(&manager, prompt).await.unwrap();
            prep
        } else {
            apply_claude_hook(&manager, prompt).await.unwrap();
            start.subagent_id = None;
            manager.prepare_gateway_call(&headers, start).await.unwrap()
        };

        apply_claude_hook(
            &manager,
            json!({"session_id": session_id, "hook_event_name": "Stop"}),
        )
        .await
        .unwrap();

        let counted = manager.has_open_sessions().await;
        manager
            .finish_gateway_call(&prep.context, prep.session_finish)
            .await;
        assert!(counted, "{session_id}");
        assert!(
            !manager.inner.lock().await.contains_key(&session_id),
            "{session_id}"
        );
        manager.close_all("test_shutdown").await.unwrap();
    }
}

fn count_tool_guardrail_runs(
    name: &'static str,
    tool: &'static str,
) -> (Arc<AtomicUsize>, ToolGuardrailCleanup) {
    let runs = Arc::new(AtomicUsize::new(0));
    let counter = Arc::clone(&runs);
    let _ = deregister_tool_conditional_execution_guardrail(name);
    register_tool_conditional_execution_guardrail(
        name,
        1,
        Arc::new(move |checked, _| {
            if checked == tool {
                counter.fetch_add(1, Ordering::SeqCst);
            }
            Box::pin(async { Ok(None) })
        }),
    )
    .unwrap();
    (runs, ToolGuardrailCleanup(name))
}

#[tokio::test]
async fn finished_subagent_tool_start_is_checked_against_current_guardrails() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    const GUARDRAIL: &str = "cli-session-finished-subagent-current";
    const TOOL: &str = "finished-subagent-current-tool";

    for (announced, stopped) in FINISHED_WORKER_STATES {
        let session_id = format!("finished-current-{announced}-{stopped}");
        let manager = SessionManager::new(session_test_config());
        finish_claude_worker(&manager, &session_id, announced, stopped).await;
        apply_claude_hook(&manager, late_worker_hook(&session_id, "PreToolUse", TOOL))
            .await
            .unwrap();
        let _ = deregister_tool_conditional_execution_guardrail(GUARDRAIL);
        register_tool_conditional_execution_guardrail(
            GUARDRAIL,
            1,
            Arc::new(|name, _| {
                Box::pin(async move { Ok((name == TOOL).then(|| "denied".to_string())) })
            }),
        )
        .unwrap();
        let _guardrail_cleanup = ToolGuardrailCleanup(GUARDRAIL);

        let repeated =
            apply_claude_hook(&manager, late_worker_hook(&session_id, "PreToolUse", TOOL))
                .await
                .unwrap_err();

        assert_eq!(repeated.log_kind(), "guardrail_rejected", "{session_id}");
        manager.close_all("test_shutdown").await.unwrap();
    }
}

#[tokio::test]
async fn finished_subagent_tool_start_after_its_tool_end_is_still_checked() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    const GUARDRAIL: &str = "cli-session-finished-subagent-after-end";
    const TOOL: &str = "finished-subagent-after-end-tool";
    let _ = deregister_tool_conditional_execution_guardrail(GUARDRAIL);
    register_tool_conditional_execution_guardrail(
        GUARDRAIL,
        1,
        Arc::new(|name, _| {
            Box::pin(async move { Ok((name == TOOL).then(|| "denied".to_string())) })
        }),
    )
    .unwrap();
    let _guardrail_cleanup = ToolGuardrailCleanup(GUARDRAIL);

    for (announced, stopped) in FINISHED_WORKER_STATES {
        let session_id = format!("finished-after-end-{announced}-{stopped}");
        let manager = SessionManager::new(session_test_config());
        finish_claude_worker(&manager, &session_id, announced, stopped).await;
        apply_claude_hook(&manager, late_worker_hook(&session_id, "PostToolUse", TOOL))
            .await
            .unwrap();

        let start = apply_claude_hook(&manager, late_worker_hook(&session_id, "PreToolUse", TOOL))
            .await
            .unwrap_err();

        assert_eq!(start.log_kind(), "guardrail_rejected", "{session_id}");
        manager.close_all("test_shutdown").await.unwrap();
    }
}

#[tokio::test]
async fn finished_subagent_tool_start_without_arguments_is_checked_with_its_hinted_arguments() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    const GUARDRAIL: &str = "cli-session-finished-subagent-hinted";
    const TOOL: &str = "finished-subagent-hinted-tool";
    let checked = Arc::new(std::sync::Mutex::new(Vec::new()));
    let recorded = Arc::clone(&checked);
    let _ = deregister_tool_conditional_execution_guardrail(GUARDRAIL);
    register_tool_conditional_execution_guardrail(
        GUARDRAIL,
        1,
        Arc::new(move |name, arguments| {
            if name == TOOL {
                recorded.lock().unwrap().push(arguments.clone());
            }
            Box::pin(async { Ok(None) })
        }),
    )
    .unwrap();
    let _guardrail_cleanup = ToolGuardrailCleanup(GUARDRAIL);
    let manager = SessionManager::new(session_test_config());
    let session_id = "finished-hinted-arguments";
    for mut hook in [
        json!({"hook_event_name": "UserPromptSubmit", "prompt": "delegate the work"}),
        json!({"hook_event_name": "SubagentStart", "agent_id": WORKER, "agent_type": "Explore"}),
    ] {
        hook["session_id"] = json!(session_id);
        apply_claude_hook(&manager, hook).await.unwrap();
    }
    let turn = manager.inner.lock().await[session_id]
        .root_turn
        .handle()
        .map(|turn| turn.uuid);
    manager
        .record_gateway_response_hints(
            &manager
                .test_gateway_call_context(session_id, None, turn)
                .await,
            Cow::Owned(json!({"output": [{
                "type": "function_call", "call_id": "late-tool", "name": TOOL,
                "arguments": "{\"command\":\"ls\"}"
            }]})),
            None,
        )
        .await;
    apply_claude_hook(
        &manager,
        json!({
            "session_id": session_id, "hook_event_name": "SubagentStop",
            "agent_id": WORKER, "agent_type": "Explore",
        }),
    )
    .await
    .unwrap();

    for _ in 0..2 {
        apply_claude_hook(
            &manager,
            json!({
                "session_id": session_id, "hook_event_name": "PreToolUse",
                "agent_id": WORKER, "agent_type": "Explore",
                "tool_name": TOOL, "tool_use_id": "late-tool",
            }),
        )
        .await
        .unwrap();
    }

    assert_eq!(*checked.lock().unwrap(), vec![json!({"command": "ls"}); 2]);
    manager.close_all("test_shutdown").await.unwrap();
}

async fn recover_finished_codex_tool_call(
    manager: &SessionManager,
    root: &str,
    child: &str,
    tool: &str,
) -> Value {
    let tool_start = json!({
        "session_id": root, "hook_event_name": "PreToolUse", "agent_id": child,
        "tool_use_id": "recovered-call", "tool_name": tool, "tool_input": {},
    });
    for payload in [
        json!({"session_id": root, "hook_event_name": "UserPromptSubmit"}),
        json!({"session_id": root, "hook_event_name": "SubagentStart", "agent_id": child}),
        tool_start.clone(),
    ] {
        apply_owned_codex_hook(manager, payload).await;
    }
    let mut start = llm_start_with_content(
        root,
        "openai.responses",
        "gpt-test",
        json!({
            "client_metadata": {"thread_id": root, "x-codex-installation-id": "fixture"},
            "input": [{
                "type": "function_call_output", "call_id": "recovered-call",
                "output": "error: fixture failed"
            }],
        }),
    );
    start.subagent_id = Some(child.into());
    let prep = manager
        .prepare_gateway_call(&HeaderMap::new(), start)
        .await
        .unwrap();
    manager
        .finish_gateway_call(&prep.context, prep.session_finish)
        .await;
    apply_owned_codex_hook(
        manager,
        json!({"session_id": root, "hook_event_name": "SubagentStop", "agent_id": child}),
    )
    .await;
    tool_start
}

#[tokio::test]
async fn finished_subagent_tool_start_for_a_recovered_call_skips_guardrails() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    const TOOL: &str = "mcp__fixture__recovered";
    let (runs, _cleanup) =
        count_tool_guardrail_runs("cli-session-finished-subagent-recovered", TOOL);
    let manager = SessionManager::new(session_test_config());
    let tool_start = recover_finished_codex_tool_call(
        &manager,
        "finished-recovered-root",
        "finished-recovered-child",
        TOOL,
    )
    .await;
    let before = runs.load(Ordering::SeqCst);

    apply_owned_codex_hook(&manager, tool_start).await;

    assert_eq!(runs.load(Ordering::SeqCst), before);
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn finished_subagent_tool_start_runs_guardrails_after_its_recovery_record_is_gone() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    const TOOL: &str = "mcp__fixture__unrecovered";
    let (runs, _cleanup) =
        count_tool_guardrail_runs("cli-session-finished-subagent-unrecovered", TOOL);
    let manager = SessionManager::new(session_test_config());
    let root = "finished-unrecovered-root";
    let tool_start =
        recover_finished_codex_tool_call(&manager, root, "finished-unrecovered-child", TOOL).await;
    apply_owned_codex_hook(
        &manager,
        json!({"session_id": root, "hook_event_name": "Stop"}),
    )
    .await;
    let session_removed = !manager.inner.lock().await.contains_key(root);
    let before = runs.load(Ordering::SeqCst);

    apply_owned_codex_hook(&manager, tool_start).await;

    assert!(session_removed);
    assert_eq!(runs.load(Ordering::SeqCst) - before, 1);
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn explicitly_ended_subagent_keeps_one_completion_record() {
    let manager = SessionManager::new(session_test_config());
    finish_claude_worker(&manager, "finished-one-record", true, true).await;

    assert_eq!(manager.completions.lock().await.len(), 1);
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn claude_late_work_after_a_stop_without_a_start_opens_no_turn() {
    let session_id = "finished-without-start";
    let manager = SessionManager::new(session_test_config());
    for mut hook in [
        json!({"hook_event_name": "UserPromptSubmit", "prompt": "delegate the work"}),
        json!({"hook_event_name": "SubagentStop", "agent_id": WORKER, "agent_type": "Explore"}),
        json!({"hook_event_name": "Stop"}),
    ] {
        hook["session_id"] = json!(session_id);
        apply_claude_hook(&manager, hook).await.unwrap();
    }

    apply_claude_hook(&manager, late_worker_hook(session_id, "PreToolUse", "Bash"))
        .await
        .unwrap();
    assert!(!manager.inner.lock().await.contains_key(session_id));
    let (headers, start) = finished_worker_request(session_id, None);
    let prep = manager.prepare_gateway_call(&headers, start).await.unwrap();
    let opened_turn = manager.inner.lock().await[session_id].root_turn.is_open();
    manager
        .finish_gateway_call(&prep.context, prep.session_finish)
        .await;

    assert_eq!(prep.owner_subagent_id.as_deref(), Some(WORKER));
    assert!(!opened_turn);
    manager.close_all("test_shutdown").await.unwrap();
}

async fn end_claude_turn(manager: &SessionManager, session_id: &str) {
    for event in ["SessionStart", "UserPromptSubmit", "Stop"] {
        apply_claude_hook(
            manager,
            json!({"session_id": session_id, "hook_event_name": event}),
        )
        .await
        .unwrap();
    }
}

fn has_late_worker_events(events: &[Event]) -> bool {
    events.iter().any(|event| {
        matches!(
            event.name(),
            "Bash" | "tool_end_without_start" | "subagent_end_without_start"
        )
    })
}

#[tokio::test]
async fn claude_subagent_started_after_turn_end_opens_no_turn() {
    for started_in_turn in [true, false] {
        let session_id = format!("late-start-{started_in_turn}");
        let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
        let capture = Arc::clone(&captured);
        register_filtered_session_subscriber(
            &session_id,
            tracked_sessions(&[&session_id]),
            Arc::new(move |event| capture.lock().unwrap().push(event.clone())),
        );
        let manager = SessionManager::new(session_test_config());
        if started_in_turn {
            finish_claude_worker(&manager, &session_id, true, false).await;
        } else {
            end_claude_turn(&manager, &session_id).await;
        }

        for event in ["SubagentStart", "PreToolUse", "PostToolUse"] {
            apply_claude_hook(&manager, late_worker_hook(&session_id, event, "Bash"))
                .await
                .unwrap();
            let sessions = manager.inner.lock().await;
            let session = &sessions[&session_id];
            assert!(
                session.root_turn.handle().is_none(),
                "{session_id}: {event}"
            );
            assert_eq!(session.turn_index, 1, "{session_id}: {event}");
            assert!(session.subagents.is_empty(), "{session_id}: {event}");
            assert!(session.tools.is_empty(), "{session_id}: {event}");
        }
        let (headers, start) = finished_worker_request(&session_id, None);
        let prep = manager.prepare_gateway_call(&headers, start).await.unwrap();
        manager
            .finish_gateway_call(&prep.context, prep.session_finish)
            .await;
        apply_claude_hook(
            &manager,
            late_worker_hook(&session_id, "SubagentStop", "Bash"),
        )
        .await
        .unwrap();

        assert_eq!(
            prep.owner_subagent_id.as_deref(),
            Some(WORKER),
            "{session_id}"
        );
        assert!(prep.parent.is_none(), "{session_id}");
        assert!(!prep.record_task_response, "{session_id}");
        manager.close_all("test_shutdown").await.unwrap();
        flush_subscribers().unwrap();
        deregister_subscriber(&session_id).unwrap();
        let events = captured.lock().unwrap();
        assert_eq!(turn_starts(&events, "claude-code-turn"), 1, "{session_id}");
        assert_eq!(
            turn_starts(&events, &format!("subagent:{WORKER}")),
            usize::from(started_in_turn),
            "{session_id}"
        );
        assert!(!has_late_worker_events(&events), "{session_id}");
    }
}

#[tokio::test]
async fn claude_unknown_subagent_hooks_after_turn_end_open_no_turn() {
    let session_id = "unknown-worker-hooks";
    let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
    let capture = Arc::clone(&captured);
    register_filtered_session_subscriber(
        session_id,
        tracked_sessions(&[session_id]),
        Arc::new(move |event| capture.lock().unwrap().push(event.clone())),
    );
    let manager = SessionManager::new(session_test_config());
    end_claude_turn(&manager, session_id).await;

    for event in [
        "PreToolUse",
        "PostToolUse",
        "PreCompact",
        "Notification",
        "CustomHook",
    ] {
        apply_claude_hook(&manager, late_worker_hook(session_id, event, "Bash"))
            .await
            .unwrap();
        let sessions = manager.inner.lock().await;
        assert!(sessions[session_id].root_turn.handle().is_none(), "{event}");
        assert_eq!(sessions[session_id].turn_index, 1, "{event}");
        assert!(sessions[session_id].tools.is_empty(), "{event}");
    }
    apply_claude_hook(
        &manager,
        json!({
            "session_id": session_id, "hook_event_name": "UserPromptSubmit",
            "prompt": "next task"
        }),
    )
    .await
    .unwrap();
    apply_claude_hook(&manager, late_worker_hook(session_id, "PreToolUse", "Bash"))
        .await
        .unwrap();
    assert!(manager.inner.lock().await[session_id].tools.is_empty());
    for event in ["Stop", "SessionEnd"] {
        apply_claude_hook(
            &manager,
            json!({"session_id": session_id, "hook_event_name": event}),
        )
        .await
        .unwrap();
    }
    for event in ["PreToolUse", "PostToolUse"] {
        apply_claude_hook(&manager, late_worker_hook(session_id, event, "Bash"))
            .await
            .unwrap();
        assert!(
            !manager.inner.lock().await.contains_key(session_id),
            "{event}"
        );
    }

    manager.close_all("test_shutdown").await.unwrap();
    flush_subscribers().unwrap();
    deregister_subscriber(session_id).unwrap();
    let events = captured.lock().unwrap();
    assert_eq!(turn_starts(&events, "claude-code-turn"), 2);
    assert!(!has_late_worker_events(&events));
}

#[tokio::test]
async fn claude_unknown_subagent_model_calls_after_turn_end_open_no_turn() {
    let session_id = "unknown-worker-calls";
    let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
    let capture = Arc::clone(&captured);
    register_filtered_session_subscriber(
        session_id,
        tracked_sessions(&[session_id]),
        Arc::new(move |event| capture.lock().unwrap().push(event.clone())),
    );
    let manager = SessionManager::new(session_test_config());
    end_claude_turn(&manager, session_id).await;

    for (index, request_class) in [None, Some("subagent"), Some("main"), Some("auxiliary")]
        .into_iter()
        .enumerate()
    {
        let worker = format!("late-worker-{index}");
        let (headers, mut start) = finished_worker_request(session_id, request_class);
        start.subagent_id = Some(worker.clone());
        let prep = manager.prepare_gateway_call(&headers, start).await.unwrap();
        manager
            .finish_gateway_call(&prep.context, prep.session_finish)
            .await;

        assert_eq!(
            prep.owner_subagent_id.as_deref(),
            Some(worker.as_str()),
            "{request_class:?}"
        );
        assert!(prep.parent.is_none(), "{request_class:?}");
        assert!(!prep.record_task_response, "{request_class:?}");
        let sessions = manager.inner.lock().await;
        assert!(
            sessions[session_id].root_turn.handle().is_none(),
            "{request_class:?}"
        );
        assert_eq!(sessions[session_id].turn_index, 1, "{request_class:?}");
    }

    manager.close_all("test_shutdown").await.unwrap();
    flush_subscribers().unwrap();
    deregister_subscriber(session_id).unwrap();
    let events = captured.lock().unwrap();
    assert_eq!(turn_starts(&events, "claude-code-turn"), 1);
}

async fn unattributed_call(
    manager: &SessionManager,
    session_id: &str,
    request_class: Option<&str>,
) -> GatewayCallPrep {
    let (headers, mut start) = finished_worker_request(session_id, request_class);
    start.subagent_id = None;
    let prep = manager.prepare_gateway_call(&headers, start).await.unwrap();
    manager
        .finish_gateway_call(&prep.context, prep.session_finish)
        .await;
    prep
}

#[tokio::test]
async fn claude_subagent_labeled_calls_go_to_the_background_subagent() {
    let session_id = "background-worker-calls";
    let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
    let capture = Arc::clone(&captured);
    register_filtered_session_subscriber(
        session_id,
        tracked_sessions(&[session_id]),
        Arc::new(move |event| capture.lock().unwrap().push(event.clone())),
    );
    let manager = SessionManager::new(session_test_config());
    finish_claude_worker(&manager, session_id, true, false).await;

    let labeled = unattributed_call(&manager, session_id, Some("subagent")).await;
    let opened_by_label = manager.inner.lock().await[session_id]
        .root_turn
        .handle()
        .is_some();
    let unlabeled = unattributed_call(&manager, session_id, None).await;

    assert_eq!(labeled.owner_subagent_id.as_deref(), Some(WORKER));
    assert_eq!(
        labeled.metadata["llm_correlation_status"],
        "active_subagent"
    );
    assert!(labeled.parent.is_none());
    assert!(!labeled.record_task_response);
    assert!(!opened_by_label);
    assert!(unlabeled.owner_subagent_id.is_none());
    assert_eq!(
        unlabeled.metadata["llm_correlation_status"],
        "agent_fallback"
    );
    assert!(unlabeled.record_task_response);
    assert_eq!(manager.inner.lock().await[session_id].turn_index, 2);
    manager.close_all("test_shutdown").await.unwrap();
    flush_subscribers().unwrap();
    deregister_subscriber(session_id).unwrap();
    let events = captured.lock().unwrap();
    assert_eq!(turn_starts(&events, "claude-code-turn"), 2);
}

#[tokio::test]
async fn claude_subagent_labeled_calls_never_open_root_turns() {
    let session_id = "background-workers-end";
    let manager = SessionManager::new(session_test_config());
    for mut hook in [
        json!({"hook_event_name": "SessionStart"}),
        json!({"hook_event_name": "UserPromptSubmit", "prompt": "delegate the work"}),
        json!({"hook_event_name": "SubagentStart", "agent_id": "worker-a", "agent_type": "Explore"}),
        json!({"hook_event_name": "SubagentStart", "agent_id": "worker-b", "agent_type": "Explore"}),
        json!({"hook_event_name": "Stop"}),
    ] {
        hook["session_id"] = json!(session_id);
        apply_claude_hook(&manager, hook).await.unwrap();
    }

    let shared = unattributed_call(&manager, session_id, Some("subagent")).await;
    for worker in ["worker-a", "worker-b"] {
        apply_claude_hook(
            &manager,
            json!({
                "session_id": session_id, "hook_event_name": "SubagentStop",
                "agent_id": worker, "agent_type": "Explore"
            }),
        )
        .await
        .unwrap();
    }
    let unknown = unattributed_call(&manager, session_id, Some("subagent")).await;

    assert!(shared.owner_subagent_id.is_none());
    assert_eq!(
        shared.metadata["llm_correlation_status"],
        "ambiguous_fallback"
    );
    assert!(shared.parent.is_none());
    assert!(!shared.record_task_response);
    assert!(unknown.owner_subagent_id.is_none());
    assert_eq!(unknown.metadata["llm_correlation_status"], "agent_fallback");
    assert!(!unknown.record_task_response);
    let sessions = manager.inner.lock().await;
    let session = &sessions[session_id];
    assert!(session.background_subagents.is_empty());
    assert!(session.root_turn.handle().is_none());
    assert_eq!(session.turn_index, 1);
    drop(sessions);
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn claude_subagent_closed_by_relay_rejoins_the_background_on_late_work() {
    let session_id = "background-after-agent-result";
    let manager = SessionManager::new(session_test_config());
    for mut hook in [
        json!({"hook_event_name": "SessionStart"}),
        json!({"hook_event_name": "UserPromptSubmit", "prompt": "delegate the work"}),
        json!({"hook_event_name": "SubagentStart", "agent_id": WORKER, "agent_type": "Explore"}),
        json!({"hook_event_name": "SubagentStart", "agent_id": "ended-worker", "agent_type": "Explore"}),
        json!({
            "hook_event_name": "PostToolUse", "tool_name": "Agent", "tool_use_id": "agent-call",
            "tool_input": {"subagent_type": "Explore"},
            "tool_response": {
                "status": "completed", "agentId": WORKER,
                "content": [{"type": "text", "text": "worker answer"}]
            }
        }),
        json!({"hook_event_name": "SubagentStop", "agent_id": "ended-worker", "agent_type": "Explore"}),
        json!({"hook_event_name": "Stop"}),
    ] {
        hook["session_id"] = json!(session_id);
        apply_claude_hook(&manager, hook).await.unwrap();
    }
    let closed_before_late_work = {
        let sessions = manager.inner.lock().await;
        let session = &sessions[session_id];
        session.completed_subagents.contains(WORKER) && session.background_subagents.is_empty()
    };

    for worker in [WORKER, "ended-worker"] {
        apply_claude_hook(
            &manager,
            json!({
                "session_id": session_id, "hook_event_name": "PreToolUse",
                "agent_id": worker, "agent_type": "Explore", "tool_name": "Bash",
                "tool_use_id": format!("late-{worker}"), "tool_input": {"command": "ls"}
            }),
        )
        .await
        .unwrap();
    }
    let labeled = unattributed_call(&manager, session_id, Some("subagent")).await;

    assert!(closed_before_late_work);
    assert_eq!(labeled.owner_subagent_id.as_deref(), Some(WORKER));
    let sessions = manager.inner.lock().await;
    assert_eq!(
        sessions[session_id].background_subagents,
        HashSet::from([WORKER.to_owned()])
    );
    drop(sessions);
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn claude_stop_that_fails_after_closing_a_worker_keeps_it_in_the_background() {
    let session_id = "background-after-failed-stop";
    let manager = SessionManager::new(session_test_config());
    for mut hook in [
        json!({"hook_event_name": "SessionStart"}),
        json!({"hook_event_name": "UserPromptSubmit", "prompt": "delegate the work"}),
        json!({"hook_event_name": "SubagentStart", "agent_id": WORKER, "agent_type": "Explore"}),
    ] {
        hook["session_id"] = json!(session_id);
        apply_claude_hook(&manager, hook).await.unwrap();
    }
    let worker_scope = manager.inner.lock().await[session_id].subagents[WORKER]
        .work_scope()
        .uuid;
    let stop = json!({"session_id": session_id, "hook_event_name": "Stop"});

    let failed = RETIREMENT_PUBLICATION_FAILURE
        .scope(worker_scope, apply_claude_hook(&manager, stop.clone()))
        .await;
    apply_claude_hook(&manager, stop).await.unwrap();
    let labeled = unattributed_call(&manager, session_id, Some("subagent")).await;

    assert!(failed.is_err());
    assert_eq!(labeled.owner_subagent_id.as_deref(), Some(WORKER));
    let sessions = manager.inner.lock().await;
    let session = &sessions[session_id];
    assert!(session.root_turn.handle().is_none());
    assert!(session.completed_subagents.contains(WORKER));
    assert!(session.background_subagents.contains(WORKER));
    drop(sessions);
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn codex_child_work_after_task_end_opens_no_turn() {
    let root_id = "late-child-root";
    let child_id = "late-child";
    let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
    let capture = Arc::clone(&captured);
    register_filtered_session_subscriber(
        root_id,
        tracked_sessions(&[root_id]),
        Arc::new(move |event| capture.lock().unwrap().push(event.clone())),
    );
    let manager = SessionManager::new(session_test_config());
    for (event, agent) in [
        ("SessionStart", root_id),
        ("UserPromptSubmit", root_id),
        ("Stop", root_id),
        ("SubagentStart", child_id),
    ] {
        apply_owned_codex_hook(
            &manager,
            json!({"session_id": root_id, "hook_event_name": event, "agent_id": agent}),
        )
        .await;
    }

    for child in [child_id, "unknown-child"] {
        let mut start = llm_start_with_responses_task(root_id, "inspect the late child task");
        start.subagent_id = Some(child.into());
        let prep = manager
            .prepare_gateway_call(&HeaderMap::new(), start)
            .await
            .unwrap();
        manager
            .finish_gateway_call(&prep.context, prep.session_finish)
            .await;

        assert_eq!(prep.owner_subagent_id.as_deref(), Some(child));
        assert!(prep.parent.is_none(), "{child}");
        assert!(!prep.record_task_response, "{child}");
    }
    apply_owned_codex_hook(
        &manager,
        json!({"session_id": root_id, "hook_event_name": "SubagentStop", "agent_id": child_id}),
    )
    .await;
    {
        let sessions = manager.inner.lock().await;
        let root = &sessions[root_id];
        assert!(root.root_turn.handle().is_none());
        assert!(root.task_scope.is_none());
        assert!(root.subagents.is_empty());
        assert_eq!(root.turn_index, 1);
    }
    manager.close_all("test_shutdown").await.unwrap();
    flush_subscribers().unwrap();
    deregister_subscriber(root_id).unwrap();
    let events = captured.lock().unwrap();
    assert_eq!(turn_starts(&events, "codex-turn"), 1);
    assert_eq!(turn_starts(&events, "codex-task"), 1);
    assert_eq!(turn_starts(&events, &format!("subagent:{child_id}")), 0);
}

#[tokio::test]
async fn codex_live_child_keeps_working_after_parent_turn_end() {
    let root_id = "live-child-root";
    let child_id = "live-child";
    let manager = SessionManager::new(session_test_config());
    for (event, agent) in [
        ("SessionStart", root_id),
        ("UserPromptSubmit", root_id),
        ("SubagentStart", child_id),
        ("Stop", root_id),
    ] {
        apply_owned_codex_hook(
            &manager,
            json!({"session_id": root_id, "hook_event_name": event, "agent_id": agent}),
        )
        .await;
    }
    let child_tool = |event: &str| {
        json!({
            "session_id": root_id, "hook_event_name": event, "agent_id": child_id,
            "tool_name": "Bash", "tool_call_id": "live-child-tool",
            "tool_input": {"command": "ls"}, "tool_response": {"stdout": "ok"}
        })
    };

    apply_owned_codex_hook(&manager, child_tool("PreToolUse")).await;
    let (tool_owner, tool_parent, work_scope) = {
        let sessions = manager.inner.lock().await;
        let root = &sessions[root_id];
        let tool = &root.tools["live-child-tool"];
        (
            tool.owner_subagent_id.clone(),
            tool.parent_uuid,
            root.subagents[child_id].work_scope().uuid,
        )
    };
    apply_owned_codex_hook(&manager, child_tool("PostToolUse")).await;
    let mut start = llm_start_with_responses_task(root_id, "inspect the live child task");
    start.subagent_id = Some(child_id.into());
    let prep = manager
        .prepare_gateway_call(&HeaderMap::new(), start)
        .await
        .unwrap();
    manager
        .finish_gateway_call(&prep.context, prep.session_finish)
        .await;

    assert_eq!(tool_owner.as_deref(), Some(child_id));
    assert_eq!(tool_parent, Some(work_scope));
    assert_eq!(prep.owner_subagent_id.as_deref(), Some(child_id));
    assert_eq!(prep.parent.as_ref().unwrap().uuid, work_scope);
    assert!(prep.record_task_response);
    let sessions = manager.inner.lock().await;
    let root = &sessions[root_id];
    assert!(root.turn_end_reported);
    assert!(root.root_turn.handle().is_none());
    assert!(root.subagents.contains_key(child_id));
    assert!(!root.completed_subagents.contains(child_id));
    assert!(root.tools.is_empty());
    drop(sessions);
    manager.close_all("test_shutdown").await.unwrap();
}

#[tokio::test]
async fn codex_child_session_started_after_parent_turn_end_opens_no_turn() {
    let parent = "late-alias-parent";
    let child = "late-alias-child";
    let captured = Arc::new(StdMutex::new(Vec::<Event>::new()));
    let capture = Arc::clone(&captured);
    register_filtered_session_subscriber(
        parent,
        tracked_sessions(&[parent, child]),
        Arc::new(move |event| capture.lock().unwrap().push(event.clone())),
    );
    let manager = SessionManager::new(session_test_config());
    for payload in [
        json!({"session_id": parent, "hook_event_name": "SessionStart"}),
        json!({"session_id": parent, "hook_event_name": "UserPromptSubmit", "prompt": "delegate"}),
        json!({"session_id": parent, "hook_event_name": "Stop"}),
        json!({
            "session_id": child, "hook_event_name": "SessionStart",
            "source": {"subagent": {"thread_spawn": {"parent_thread_id": parent}}}
        }),
        json!({"session_id": child, "hook_event_name": "UserPromptSubmit", "prompt": "child task"}),
    ] {
        apply_owned_codex_hook(&manager, payload).await;
    }
    for event in ["PreToolUse", "PostToolUse"] {
        manager
            .apply_authenticated_events(
                &HeaderMap::new(),
                late_child_session_hook(child, event, "Bash"),
                "lineage-owner",
            )
            .await
            .unwrap();
    }

    {
        let sessions = manager.inner.lock().await;
        let root = &sessions[parent];
        assert!(root.root_turn.handle().is_none());
        assert!(root.task_scope.is_none());
        assert!(root.subagents.is_empty());
        assert!(root.tools.is_empty());
        assert_eq!(root.turn_index, 1);
    }
    manager.close_all("test_shutdown").await.unwrap();
    flush_subscribers().unwrap();
    deregister_subscriber(parent).unwrap();
    let events = captured.lock().unwrap();
    assert_eq!(turn_starts(&events, "codex-turn"), 1);
    assert_eq!(turn_starts(&events, &format!("subagent:{child}")), 0);
    assert!(!has_late_worker_events(&events));
}
