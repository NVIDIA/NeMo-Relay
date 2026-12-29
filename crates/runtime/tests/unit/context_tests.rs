// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for context in the NeMo Relay core crate.

use std::sync::{Arc, Barrier, Mutex, RwLock};

use serde_json::{Map, json};
use uuid::{Uuid, Version};

use crate::api::event::Event;
use crate::api::llm::LlmRequest;
use crate::api::registry::{ExecutionIntercept, Guardrail, Intercept, RequestIntercept};
use crate::api::runtime::ScopeStack;
use crate::api::runtime::global_context;
use crate::api::runtime::scope_stack::{
    root_scope_stack_snapshot, snapshot_scope_stack, snapshot_scope_stack_through_scope,
};
use crate::api::runtime::{EventSubscriberFn, ToolConditionalFn};
use crate::api::runtime::{NemoRelayContextState, flush_subscribers};
use crate::api::scope::{EndScopeHandleParams, ScopeAttributes, ScopeHandle, ScopeType};
use crate::api::tool::CreateToolHandleParams;
use crate::context::registries::{
    merge_execution_intercept_callables, merge_guardrail_entries, merge_intercept_entries,
};
use crate::registry::SortedRegistry;

#[test]
fn scope_stack_tracks_scope_local_registries_and_subscribers() {
    let mut stack = ScopeStack::new();
    let child = ScopeHandle::builder()
        .name("child".to_string())
        .scope_type(ScopeType::Function)
        .attributes(ScopeAttributes::PARALLEL)
        .parent_uuid(stack.root_uuid())
        .build();
    let child_uuid = child.uuid;
    stack.push(child);

    let subscriber: EventSubscriberFn = Arc::new(|_| {});
    let registries = stack.local_registries_mut(&child_uuid).unwrap();
    registries
        .event_subscribers
        .insert("sub".to_string(), subscriber.clone());
    registries
        .tool_request_intercepts
        .register(Intercept {
            name: "tool".to_string(),
            priority: 10,
            payload: RequestIntercept {
                break_chain: false,
                callable: Arc::new(|_, value| Box::pin(async move { Ok(value) })),
            },
        })
        .unwrap();

    assert_eq!(stack.collect_scope_local_subscribers().len(), 1);
    assert_eq!(
        stack
            .collect_scope_local_registries(|locals| &locals.tool_request_intercepts)
            .len(),
        1
    );
    let removed = stack.remove(&child_uuid).unwrap();
    assert_eq!(removed.uuid, child_uuid);
}

#[test]
fn scope_stack_rejects_removing_non_top_or_root_scopes() {
    let mut stack = ScopeStack::new();
    let root_uuid = stack.root_uuid();
    let parent = ScopeHandle::builder()
        .name("parent".to_string())
        .scope_type(ScopeType::Function)
        .parent_uuid(root_uuid)
        .build();
    let parent_uuid = parent.uuid;
    let child = ScopeHandle::builder()
        .name("child".to_string())
        .scope_type(ScopeType::Tool)
        .parent_uuid(parent_uuid)
        .build();

    stack.push(parent);
    stack.push(child);

    let err = stack.remove(&parent_uuid).unwrap_err();
    assert!(err.to_string().contains("not at the top"));

    let top_uuid = stack.top().uuid;
    let removed_child = stack.remove(&top_uuid).unwrap();
    assert_eq!(removed_child.parent_uuid, Some(parent_uuid));

    let removed_parent = stack.remove(&parent_uuid).unwrap();
    assert_eq!(removed_parent.parent_uuid, Some(root_uuid));

    let err = stack.remove(&root_uuid).unwrap_err();
    assert!(err.to_string().contains("root scope cannot be removed"));
}

#[test]
fn scope_stack_tracks_freshness_per_owning_agent() {
    let mut stack = ScopeStack::new();
    let root_uuid = stack.root_uuid();
    assert!(stack.take_agent_freshness(Some(root_uuid)));
    assert!(!stack.take_agent_freshness(Some(root_uuid)));

    let parent = ScopeHandle::builder()
        .name("parent-agent")
        .scope_type(ScopeType::Agent)
        .parent_uuid(root_uuid)
        .build();
    let parent_uuid = parent.uuid;
    stack.push(parent);
    let turn = ScopeHandle::builder()
        .name("turn")
        .scope_type(ScopeType::Custom)
        .parent_uuid(parent_uuid)
        .build();
    let turn_uuid = turn.uuid;
    stack.push(turn);
    assert!(stack.take_agent_freshness(Some(turn_uuid)));

    let child = ScopeHandle::builder()
        .name("child-agent")
        .scope_type(ScopeType::Agent)
        .parent_uuid(turn_uuid)
        .build();
    let child_uuid = child.uuid;
    stack.push(child);
    assert!(stack.take_agent_freshness(Some(child_uuid)));
    stack.mark_agent_fresh(Some(turn_uuid));
    assert!(!stack.take_agent_freshness(Some(child_uuid)));

    stack.remove(&child_uuid).unwrap();
    assert!(stack.take_agent_freshness(Some(turn_uuid)));
    stack.remove(&turn_uuid).unwrap();
    stack.remove(&parent_uuid).unwrap();
}

#[test]
fn scope_stack_snapshots_share_freshness_and_compaction() {
    let source_stack = Arc::new(RwLock::new(ScopeStack::new()));
    let root_identifier = source_stack.read().unwrap().root_uuid();
    let full_snapshot = snapshot_scope_stack(&source_stack).unwrap();
    let root_snapshot = root_scope_stack_snapshot(&source_stack).unwrap();
    let partial_snapshot = snapshot_scope_stack_through_scope(&source_stack, &root_identifier)
        .unwrap()
        .unwrap();
    let snapshots = [source_stack, full_snapshot, root_snapshot, partial_snapshot];

    let initial = snapshots
        .iter()
        .map(|snapshot| {
            snapshot
                .write()
                .unwrap()
                .take_agent_freshness(Some(root_identifier))
        })
        .collect::<Vec<_>>();
    assert_eq!(initial, [true, false, false, false]);

    snapshots[3]
        .write()
        .unwrap()
        .mark_agent_fresh(Some(root_identifier));
    let renewed = snapshots
        .iter()
        .map(|snapshot| {
            snapshot
                .write()
                .unwrap()
                .take_agent_freshness(Some(root_identifier))
        })
        .collect::<Vec<_>>();
    assert_eq!(renewed, [true, false, false, false]);
}

#[test]
fn scope_stack_snapshots_consume_freshness_once_concurrently() {
    let source_stack = Arc::new(RwLock::new(ScopeStack::new()));
    let root_identifier = source_stack.read().unwrap().root_uuid();
    let snapshots = (0..8)
        .map(|_| snapshot_scope_stack(&source_stack).unwrap())
        .collect::<Vec<_>>();

    for _ in 0..2 {
        let ready = Arc::new(Barrier::new(snapshots.len()));
        let fresh_consumers = std::thread::scope(|threads| {
            let workers = snapshots
                .iter()
                .map(|snapshot| {
                    let snapshot = Arc::clone(snapshot);
                    let ready = Arc::clone(&ready);
                    threads.spawn(move || {
                        ready.wait();
                        snapshot
                            .write()
                            .unwrap()
                            .take_agent_freshness(Some(root_identifier))
                    })
                })
                .collect::<Vec<_>>();
            workers
                .into_iter()
                .map(|worker| usize::from(worker.join().unwrap()))
                .sum::<usize>()
        });
        assert_eq!(fresh_consumers, 1);
        source_stack
            .write()
            .unwrap()
            .mark_agent_fresh(Some(root_identifier));
    }
}

#[test]
fn scope_stack_forked_child_agents_keep_independent_freshness() {
    let mut source = ScopeStack::new();
    let parent = ScopeHandle::builder()
        .name("freshness-parent")
        .scope_type(ScopeType::Agent)
        .parent_uuid(source.root_uuid())
        .build();
    let parent_identifier = parent.uuid;
    source.push(parent);
    let source_stack = Arc::new(RwLock::new(source));
    let fork = snapshot_scope_stack(&source_stack).unwrap();
    let parent_was_fresh = source_stack
        .write()
        .unwrap()
        .take_agent_freshness(Some(parent_identifier));
    assert!(parent_was_fresh);

    let child = ScopeHandle::builder()
        .name("freshness-child")
        .scope_type(ScopeType::Agent)
        .parent_uuid(parent_identifier)
        .build();
    let child_identifier = child.uuid;
    fork.write().unwrap().push(child);
    let child_copy = snapshot_scope_stack(&fork).unwrap();
    let first_child_start = fork
        .write()
        .unwrap()
        .take_agent_freshness(Some(child_identifier));
    let copied_child_start = child_copy
        .write()
        .unwrap()
        .take_agent_freshness(Some(child_identifier));
    assert!(first_child_start);
    assert!(!copied_child_start);

    child_copy
        .write()
        .unwrap()
        .mark_agent_fresh(Some(child_identifier));
    let refreshed_child = fork
        .write()
        .unwrap()
        .take_agent_freshness(Some(child_identifier));
    let parent_after_child = source_stack
        .write()
        .unwrap()
        .take_agent_freshness(Some(parent_identifier));
    assert!(refreshed_child);
    assert!(!parent_after_child);

    drop(child_copy);
    fork.write().unwrap().remove(&child_identifier).unwrap();
    drop(fork);
    source_stack
        .write()
        .unwrap()
        .remove(&parent_identifier)
        .unwrap();
}

#[test]
fn merge_helpers_preserve_global_and_scope_local_priority_order() {
    let mut global_guardrails = SortedRegistry::new();
    global_guardrails
        .register(Guardrail {
            name: "global".to_string(),
            priority: 20,
            payload: "global",
        })
        .unwrap();

    let mut local_guardrails = SortedRegistry::new();
    local_guardrails
        .register(Guardrail {
            name: "local".to_string(),
            priority: 5,
            payload: "local",
        })
        .unwrap();

    let local_guardrail_refs = [&local_guardrails];
    let merged_guardrails = merge_guardrail_entries(
        &global_guardrails,
        &local_guardrail_refs,
        crate::api::registry::RuntimeRegistrationKind::ToolSanitizeRequestGuardrail,
    );
    assert_eq!(
        merged_guardrails
            .iter()
            .map(|entry| entry.payload)
            .collect::<Vec<_>>(),
        vec!["local", "global"]
    );

    let mut global_intercepts = SortedRegistry::new();
    global_intercepts
        .register(Intercept {
            name: "global".to_string(),
            priority: 40,
            payload: RequestIntercept {
                break_chain: false,
                callable: "global",
            },
        })
        .unwrap();

    let mut local_intercepts = SortedRegistry::new();
    local_intercepts
        .register(Intercept {
            name: "local".to_string(),
            priority: 10,
            payload: RequestIntercept {
                break_chain: false,
                callable: "local",
            },
        })
        .unwrap();

    let local_intercept_refs = [&local_intercepts];
    let merged_intercepts = merge_intercept_entries(
        &global_intercepts,
        &local_intercept_refs,
        crate::api::registry::RuntimeRegistrationKind::ToolRequestIntercept,
    );
    assert_eq!(
        merged_intercepts
            .iter()
            .map(|entry| entry.payload.callable)
            .collect::<Vec<_>>(),
        vec!["local", "global"]
    );

    let mut global_exec = SortedRegistry::new();
    global_exec
        .register(ExecutionIntercept {
            name: "global".to_string(),
            priority: 15,
            payload: "global",
        })
        .unwrap();

    let mut local_exec = SortedRegistry::new();
    local_exec
        .register(ExecutionIntercept {
            name: "local".to_string(),
            priority: 1,
            payload: "local",
        })
        .unwrap();

    let merged_exec = merge_execution_intercept_callables(
        &global_exec,
        &[&local_exec],
        crate::api::registry::RuntimeRegistrationKind::ToolExecutionIntercept,
    );
    assert_eq!(merged_exec, vec![("local", 1), ("global", 15)]);
}

#[tokio::test]
async fn conditional_guardrail_snapshots_keep_names_and_callbacks_after_deregister() {
    let mut state = NemoRelayContextState::new();
    let guardrail: ToolConditionalFn =
        Arc::new(|name, _args| Box::pin(async move { Ok(Some(format!("{name} blocked"))) }));
    state
        .tool_conditional_execution_guardrails
        .register(Guardrail {
            name: "snapshot_guardrail".to_string(),
            priority: 1,
            payload: guardrail.into(),
        })
        .unwrap();

    let entries = state.tool_conditional_execution_entries(&[]);
    assert_eq!(entries.len(), 1);
    assert_eq!(entries[0].name, "snapshot_guardrail");
    assert!(
        state
            .tool_conditional_execution_guardrails
            .deregister("snapshot_guardrail")
    );

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    let subscriber: EventSubscriberFn = Arc::new(move |event| {
        captured.lock().unwrap().push(event.clone());
    });
    let subscribers = [subscriber];

    let rejection = NemoRelayContextState::tool_conditional_execution_snapshot_chain(
        "snapshot_target",
        &json!({}),
        &entries,
        &subscribers,
        None,
        None,
    )
    .await
    .unwrap();

    assert_eq!(rejection.as_deref(), Some("snapshot_target blocked"));
    flush_subscribers().unwrap();
    let events = events.lock().unwrap();
    assert_eq!(
        events.iter().map(Event::name).collect::<Vec<_>>(),
        vec!["snapshot_guardrail", "snapshot_guardrail"]
    );
}

#[tokio::test]
async fn context_state_supports_extensions_events_and_builders() {
    let mut state = NemoRelayContextState::new();
    assert!(state.extensions.is_empty());

    let key = format!("ext-{}", Uuid::now_v7());
    state.set_extension(&key, vec![1_u32, 2]);
    state.get_extension_mut::<Vec<u32>>(&key).unwrap().push(3);
    assert_eq!(
        state.get_extension::<Vec<u32>>(&key).unwrap(),
        &vec![1, 2, 3]
    );
    assert!(state.remove_extension(&key));
    assert!(state.get_extension::<Vec<u32>>(&key).is_none());

    let scope = state.create_scope_handle(
        crate::api::scope::CreateScopeHandleParams::builder()
            .name("agent")
            .scope_type(ScopeType::Agent)
            .attributes(ScopeAttributes::RELOCATABLE)
            .data(json!({"phase": "start"}))
            .metadata(json!({"trace": "abc"}))
            .build(),
    );
    let scope_start = state.build_scope_start_event(&scope, Some(json!({"step": 1})));
    assert_eq!(scope_start.kind(), "scope");
    assert_eq!(scope_start.name(), "agent");
    assert_eq!(scope.uuid.get_version(), Some(Version::SortRand));

    let mut tool = state.create_tool_handle(
        CreateToolHandleParams::builder()
            .name("search")
            .parent_uuid(scope.uuid)
            .attributes(crate::api::tool::ToolAttributes::REMOTE)
            .data(json!({"base": true}))
            .metadata(json!({"m": 1}))
            .tool_call_id("tool-1")
            .build(),
    );
    tool.tool_call_id = Some("tool-1".to_string());
    let tool_end =
        state.end_tool_handle(&tool, Some(json!({"extra": true})), Some(json!({"m": 2})));
    assert_eq!(tool_end.output(), Some(&json!({"extra": true})));
    assert_eq!(tool_end.tool_call_id(), Some("tool-1"));
    assert_eq!(tool_end.data(), Some(&json!({"extra": true})));
    assert_eq!(tool_end.metadata(), Some(&json!({"m": 2})));

    let request = LlmRequest {
        headers: Map::new(),
        content: json!({"messages": []}),
    };
    let entries = state.llm_sanitize_request_entries(&[]);
    let sanitized = NemoRelayContextState::llm_sanitize_request_snapshot_chain(
        request.clone(),
        crate::api::runtime::LlmSanitizeRequestContext::default(),
        &entries,
    )
    .await
    .expect("an empty sanitizer chain must retain the request");
    assert!(sanitized.headers.is_empty());

    let events = Arc::new(Mutex::new(Vec::<String>::new()));
    let subscriber_events = events.clone();
    state.event_subscribers.insert(
        "capture".to_string(),
        Arc::new(move |event: &Event| {
            subscriber_events
                .lock()
                .unwrap()
                .push(event.kind().to_string());
        }),
    );
    let event = state.create_event(crate::api::event::MarkEvent::new(
        crate::api::event::BaseEvent::builder().name("mark").build(),
        None,
        None,
    ));
    assert_eq!(event.uuid().get_version(), Some(Version::SortRand));
    let subscribers = state.collect_event_subscribers(&[]);
    NemoRelayContextState::emit_event(&event, &subscribers);
    flush_subscribers().unwrap();
    assert_eq!(events.lock().unwrap().as_slice(), ["mark"]);
}

#[test]
fn scope_end_metadata_merges_with_handle_metadata() {
    let state = NemoRelayContextState::new();
    let scope = state.create_scope_handle(
        crate::api::scope::CreateScopeHandleParams::builder()
            .name("agent")
            .scope_type(ScopeType::Agent)
            .metadata(json!({"a": 1, "b": 2, "c": 3}))
            .build(),
    );

    let scope_end = state.build_scope_end_event(
        EndScopeHandleParams::builder()
            .handle(&scope)
            .metadata(json!({"c": 3.5, "d": 4}))
            .build(),
    );
    assert_eq!(
        scope_end.metadata(),
        Some(&json!({"a": 1, "b": 2, "c": 3.5, "d": 4}))
    );

    let scope_end = state.end_scope_handle(&scope, None, Some(json!({"c": 5, "e": 6})));
    assert_eq!(
        scope_end.metadata(),
        Some(&json!({"a": 1, "b": 2, "c": 5, "e": 6}))
    );
}

#[test]
fn global_context_is_a_singleton_handle() {
    let first = global_context();
    let second = global_context();
    assert!(Arc::ptr_eq(&first, &second));
}
