// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Bounded tombstones for completion retries and late starts, using source identities only.
use crate::events::{AgentKind, NormalizedEvent};
use base64::{Engine, engine::general_purpose::URL_SAFE_NO_PAD};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, VecDeque};
use std::time::{Duration, Instant};

const CAPACITY: usize = 4_096;
const RETENTION: Duration = Duration::from_secs(300);

/// Build the cache key used to ignore late hooks for a recovered call.
pub(super) fn recovered_tool_key(session: &str, invocation: &str) -> CompletionKey {
    CompletionKey {
        owner: String::new(),
        session: session.into(),
        kind: "tool",
        agent_kind: AgentKind::Codex,
        invocation: invocation.into(),
    }
}

#[derive(Clone, PartialEq, Eq, Hash)]
/// Scope source identifiers to their authenticated owner, session, harness, and lifecycle.
pub(super) struct CompletionKey {
    owner: String,
    session: String,
    kind: &'static str,
    agent_kind: AgentKind,
    invocation: String,
}

pub(super) enum ChildCompletion {
    Ended,
    Closed,
}

#[derive(Default)]
pub(super) struct CompletionCache {
    entries: HashMap<CompletionKey, Instant>,
    order: VecDeque<(CompletionKey, Instant)>,
}

impl CompletionCache {
    fn expire(&mut self, now: Instant) {
        while self
            .order
            .front()
            .is_some_and(|(_, at)| now.saturating_duration_since(*at) >= RETENTION)
        {
            let (key, at) = self.order.pop_front().expect("front exists");
            if self.entries.get(&key) == Some(&at) {
                self.entries.remove(&key);
            }
        }
    }
    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        self.entries.len()
    }
    pub(super) fn contains(&mut self, key: &CompletionKey) -> bool {
        self.expire(Instant::now());
        self.entries.contains_key(key)
    }
    // Child hooks can trail task completion, after the owning Session has been discarded.
    // Reuse the bounded subagent completion identity to recognize the whole late hook stream.
    pub(super) fn child_completion(
        &mut self,
        owner: Option<&str>,
        session: &str,
        agent_kind: AgentKind,
        child: &str,
    ) -> Option<ChildCompletion> {
        self.expire(Instant::now());
        let mut key = child_key("subagent", owner, session, agent_kind, child);
        if self.entries.contains_key(&key) {
            return Some(ChildCompletion::Ended);
        }
        key.kind = "closed_subagent";
        self.entries
            .contains_key(&key)
            .then_some(ChildCompletion::Closed)
    }
    pub(super) fn contains_child(
        &mut self,
        owner: Option<&str>,
        session: &str,
        agent_kind: AgentKind,
        child: &str,
    ) -> bool {
        self.expire(Instant::now());
        self.entries.keys().any(|key| {
            matches!(key.kind, "subagent" | "closed_subagent")
                && key.agent_kind == agent_kind
                && key.invocation == child
                && key.session == session
                && owner.is_none_or(|owner| key.owner == owner)
        })
    }
    /// Record a completion once so retries do not extend its retention period.
    pub(super) fn record(&mut self, key: CompletionKey) {
        let now = Instant::now();
        self.expire(now);
        if !self.entries.contains_key(&key) {
            self.insert(key, now);
        }
    }
    pub(super) fn record_closed_child(
        &mut self,
        owner: Option<&str>,
        session: &str,
        agent_kind: AgentKind,
        child: &str,
    ) {
        let now = Instant::now();
        self.expire(now);
        self.insert(
            child_key("closed_subagent", owner, session, agent_kind, child),
            now,
        );
    }
    fn insert(&mut self, key: CompletionKey, now: Instant) {
        if !self.entries.contains_key(&key) {
            while self.entries.len() >= CAPACITY {
                if let Some((old, at)) = self.order.pop_front()
                    && self.entries.get(&old) == Some(&at)
                {
                    self.entries.remove(&old);
                }
            }
        }
        self.entries.insert(key.clone(), now);
        self.order.push_back((key, now));
    }
}

fn has_generated_subagent_id(metadata: &serde_json::Value) -> bool {
    metadata
        .get("subagent_id_generated")
        .and_then(serde_json::Value::as_bool)
        == Some(true)
}

/// Correlate retries and late starts using stable source IDs, excluding generated IDs.
pub(super) fn completion_key(
    event: &NormalizedEvent,
    owner: Option<&str>,
) -> Option<CompletionKey> {
    use NormalizedEvent::*;
    let (kind, agent_kind, invocation) = match event {
        ToolStarted(event) | ToolEnded(event) => {
            if event
                .metadata
                .get("tool_call_id_generated")
                .and_then(serde_json::Value::as_bool)
                == Some(true)
                || event.tool_call_id.is_empty()
            {
                return None;
            }
            ("tool", event.agent_kind, event.tool_call_id.clone())
        }
        SubagentStarted(event) | SubagentEnded(event) => {
            if has_generated_subagent_id(&event.metadata) {
                return None;
            }
            ("subagent", event.agent_kind, event.subagent_id.clone())
        }
        AgentStarted(event) | AgentEnded(event) => (
            "agent",
            event.agent_kind,
            source_id(&event.payload, &["lifecycle_id", "agent_invocation_id"])?,
        ),
        TurnStarted(event) | TurnEnded(event) => (
            "turn",
            event.agent_kind,
            source_id(&event.payload, &["turn_id", "generation_id"])?,
        ),
        _ => return None,
    };
    if invocation.is_empty() {
        return None;
    }
    Some(CompletionKey {
        owner: owner.unwrap_or("").to_owned(),
        session: event.session_id().to_owned(),
        kind,
        agent_kind,
        invocation,
    })
}

pub(super) fn approved_tool_start_key(
    event: &NormalizedEvent,
    owner: Option<&str>,
) -> Option<CompletionKey> {
    let NormalizedEvent::ToolStarted(tool) = event else {
        return None;
    };
    let mut key = completion_key(event, owner)?;
    let call = serde_json::json!([tool.tool_name, tool.subagent_id, tool.arguments]).to_string();
    key.kind = "approved_tool_start";
    key.invocation.push(':');
    key.invocation
        .push_str(&URL_SAFE_NO_PAD.encode(Sha256::digest(call)));
    Some(key)
}

pub(super) fn hook_child(event: &NormalizedEvent) -> Option<String> {
    use NormalizedEvent::*;
    let id = match event {
        PromptSubmitted(event)
        | TurnStarted(event)
        | TurnEnded(event)
        | Compaction(event)
        | Notification(event)
        | HookMark(event) => super::alignment::aliased_turn_subagent_id(event).or_else(|| {
            event
                .metadata
                .get("agent_id")
                .and_then(serde_json::Value::as_str)
                .map(str::to_owned)
        }),
        LlmHint(event) => event.subagent_id.clone().or_else(|| event.agent_id.clone()),
        ToolStarted(event) | ToolEnded(event) => event.subagent_id.clone(),
        SubagentStarted(event) | SubagentEnded(event) => {
            (!has_generated_subagent_id(&event.metadata)).then(|| event.subagent_id.clone())
        }
        AgentStarted(_) | AgentEnded(_) => None,
    }?;
    (id != event.session_id() && !id.is_empty()).then_some(id)
}

fn child_key(
    kind: &'static str,
    owner: Option<&str>,
    session: &str,
    agent_kind: AgentKind,
    child: &str,
) -> CompletionKey {
    CompletionKey {
        owner: owner.unwrap_or("").to_owned(),
        session: session.to_owned(),
        kind,
        agent_kind,
        invocation: child.to_owned(),
    }
}

fn source_id(payload: &serde_json::Value, names: &[&str]) -> Option<String> {
    names.iter().find_map(|name| {
        payload
            .get(*name)
            .and_then(serde_json::Value::as_str)
            .filter(|value| !value.is_empty())
            .map(str::to_owned)
    })
}

pub(super) fn is_completion(event: &NormalizedEvent) -> bool {
    matches!(
        event,
        NormalizedEvent::AgentEnded(_)
            | NormalizedEvent::TurnEnded(_)
            | NormalizedEvent::SubagentEnded(_)
            | NormalizedEvent::ToolEnded(_)
    )
}

#[cfg(test)]
#[path = "../../tests/coverage/shared/completion_tests.rs"]
mod tests;
