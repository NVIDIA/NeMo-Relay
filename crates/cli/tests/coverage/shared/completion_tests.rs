// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
fn key(id: usize) -> CompletionKey {
    CompletionKey {
        owner: "a".into(),
        session: "s".into(),
        kind: "tool",
        agent_kind: AgentKind::Codex,
        invocation: id.to_string(),
    }
}
#[test]
fn cache_evicts_oldest_and_expires_at_five_minutes() {
    let mut cache = CompletionCache::default();
    for id in 0..=CAPACITY {
        cache.record(key(id));
    }
    assert_eq!(cache.entries.len(), CAPACITY);
    assert!(!cache.contains(&key(0)));
    assert!(cache.contains(&key(CAPACITY)));
    cache.expire(Instant::now() + RETENTION);
    assert!(cache.entries.is_empty());
    assert!(cache.order.is_empty());
}
#[test]
fn lifecycle_and_owner_identifiers_remain_independent() {
    let mut cache = CompletionCache::default();
    let tool = key(1);
    cache.record(tool.clone());
    let mut other = tool.clone();
    other.kind = "turn";
    assert!(!cache.contains(&other));
    other = tool.clone();
    other.owner = "b".into();
    assert!(!cache.contains(&other));
    other = tool.clone();
    other.agent_kind = AgentKind::ClaudeCode;
    assert!(!cache.contains(&other));
    other = tool;
    other.session = "other".into();
    assert!(!cache.contains(&other));
}
#[test]
fn closed_child_keeps_its_latest_closure_and_yields_to_an_end() {
    let mut cache = CompletionCache::default();
    for _ in 0..2 {
        cache.record_closed_child(Some("a"), "s", AgentKind::Codex, "child");
    }
    let closed = child_key("closed_subagent", Some("a"), "s", AgentKind::Codex, "child");
    assert_eq!(cache.entries.len(), 1);
    assert_eq!(cache.order.len(), 2);
    assert_eq!(cache.entries[&closed], cache.order[1].1);
    assert!(matches!(
        cache.child_completion(Some("a"), "s", AgentKind::Codex, "child"),
        Some(ChildCompletion::Closed)
    ));
    assert!(
        cache
            .child_completion(Some("b"), "s", AgentKind::Codex, "child")
            .is_none()
    );

    let ended = child_key("subagent", Some("a"), "s", AgentKind::Codex, "child");
    for _ in 0..2 {
        cache.record(ended.clone());
    }
    assert_eq!(cache.order.len(), 3);
    assert!(matches!(
        cache.child_completion(Some("a"), "s", AgentKind::Codex, "child"),
        Some(ChildCompletion::Ended)
    ));
    cache.expire(Instant::now() + RETENTION);
    assert!(cache.entries.is_empty());
    assert!(cache.order.is_empty());
}
