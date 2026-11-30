// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

const WORKER: &str = "worker";
const FINISHED_WORKER_STATES: [(bool, bool); 3] = [(true, true), (true, false), (false, true)];

async fn apply_claude_hook(manager: &SessionManager, payload: Value) -> Result<(), CliError> {
    let outcome = crate::agents::shared::adapters::claude_code::adapt(payload, &HeaderMap::new());
    manager
        .apply_authenticated_events(
            &HeaderMap::new(),
            outcome.events,
            "finished-subagent-client",
        )
        .await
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
}
