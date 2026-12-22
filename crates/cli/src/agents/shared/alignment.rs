// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Provider-specific alignment and gateway-normalization helpers for the CLI.
//!
//! The session and gateway modules own generic lifecycle mechanics. This module owns the cases
//! where a coding agent's wire format needs interpretation before those generic mechanics can
//! attach LLMs/tools to the right scope or forward the request to the right upstream.

use std::collections::HashMap;
use std::time::{Duration, Instant};

use axum::http::HeaderMap;
use nemo_relay_runtime::api::llm::LlmRequest;
use serde_json::{Map, Value, json};

use crate::configuration::header_string;
pub(crate) use crate::events::json_path::{
    string_at_any as json_string_at, value_at_any as json_value_at,
};
use crate::events::{AgentKind, NormalizedEvent, SessionEvent, SubagentEvent, ToolEvent};

#[path = "../claude/alignment.rs"]
pub(crate) mod claude_code;
#[path = "../codex/alignment.rs"]
pub(crate) mod codex;

const REQUEST_AFFINITY_KEY_MIN_CHARS: usize = 24;
const REQUEST_AFFINITY_KEY_MAX_CHARS: usize = 4096;
const FINISHED_CHILD_CAPACITY: usize = 4_096;
const FINISHED_CHILD_RETENTION: Duration = Duration::from_secs(300);

#[derive(Debug, Clone)]
pub(crate) enum SubagentSessionContext {
    Codex(codex::SubagentContext),
}

impl SubagentSessionContext {
    pub(crate) fn parent_session_id(&self) -> &str {
        match self {
            Self::Codex(context) => &context.parent_session_id,
        }
    }
}

// Minimal route taxonomy used by alignment code. The gateway has richer routing state, but these
// variants are the only distinctions provider-specific correlation needs: Codex-owned OpenAI
// Responses, Claude-owned Anthropic endpoints, and other OpenAI-compatible traffic.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum GatewayRouteKind {
    OpenAiResponses,
    OpenAiChatCompletions,
    OpenAiResponsesCompact,
    OpenAiRealtime,
    OpenAiRealtimeCalls,
    OpenAiLive,
    OpenAiImagesGenerations,
    OpenAiImagesEdits,
    OpenAiMemoriesSummarize,
    OpenAiStandaloneSearch,
    OpenAiModels,
    AnthropicMessages,
    AnthropicCountTokens,
    AnthropicModels,
    GeminiGenerateContent,
}

impl GatewayRouteKind {
    pub(crate) const ALL: [Self; 15] = [
        Self::OpenAiResponses,
        Self::OpenAiChatCompletions,
        Self::OpenAiResponsesCompact,
        Self::OpenAiRealtime,
        Self::OpenAiRealtimeCalls,
        Self::OpenAiLive,
        Self::OpenAiImagesGenerations,
        Self::OpenAiImagesEdits,
        Self::OpenAiMemoriesSummarize,
        Self::OpenAiStandaloneSearch,
        Self::OpenAiModels,
        Self::AnthropicMessages,
        Self::AnthropicCountTokens,
        Self::AnthropicModels,
        Self::GeminiGenerateContent,
    ];

    pub(crate) const fn name(self) -> &'static str {
        match self {
            Self::OpenAiResponses => "openai.responses",
            Self::OpenAiChatCompletions => "openai.chat_completions",
            Self::OpenAiResponsesCompact => "openai.responses.compact",
            Self::OpenAiRealtime => "openai.realtime",
            Self::OpenAiRealtimeCalls => "openai.realtime.calls",
            Self::OpenAiLive => "openai.live",
            Self::OpenAiImagesGenerations => "openai.images.generations",
            Self::OpenAiImagesEdits => "openai.images.edits",
            Self::OpenAiMemoriesSummarize => "openai.memories.trace_summarize",
            Self::OpenAiStandaloneSearch => "openai.alpha.search",
            Self::OpenAiModels => "openai.models",
            Self::AnthropicMessages => "anthropic.messages",
            Self::AnthropicCountTokens => "anthropic.count_tokens",
            Self::AnthropicModels => "anthropic.models",
            Self::GeminiGenerateContent => "gemini.generate_content",
        }
    }

    pub(crate) fn from_provider_name(provider: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|route| route.name() == provider)
    }
}

/// Strategy for extracting provider-request facts used by gateway alignment.
///
/// This stays separate from [`SessionAlignmentState`] because extraction is a
/// stateless read of request JSON, while ownership resolution is stateful and
/// depends on active scopes, hints, aliases, and recent tool activity.
pub(crate) trait ProviderRequestExtractor {
    /// Extract the gateway session id using route-specific header/body rules.
    fn gateway_session_id(&self, headers: &HeaderMap, body: &Value) -> Option<String>;

    /// Build a stable request-affinity key from user task text, when supported.
    fn request_affinity_key(&self, request: &LlmRequest) -> Option<String>;

    /// Build fallback turn input for gateway calls that beat an agent prompt hook.
    fn gateway_turn_input(&self, agent_kind: AgentKind, request: &LlmRequest) -> Option<Value>;
}

struct OpenAiResponsesRequestExtractor;
struct OpenAiChatCompletionsRequestExtractor;
struct OpenAiModelsRequestExtractor;
struct AnthropicMessagesRequestExtractor;
struct AnthropicCountTokensRequestExtractor;

static OPENAI_RESPONSES_REQUEST_EXTRACTOR: OpenAiResponsesRequestExtractor =
    OpenAiResponsesRequestExtractor;
static OPENAI_CHAT_COMPLETIONS_REQUEST_EXTRACTOR: OpenAiChatCompletionsRequestExtractor =
    OpenAiChatCompletionsRequestExtractor;
static OPENAI_MODELS_REQUEST_EXTRACTOR: OpenAiModelsRequestExtractor = OpenAiModelsRequestExtractor;
static ANTHROPIC_MESSAGES_REQUEST_EXTRACTOR: AnthropicMessagesRequestExtractor =
    AnthropicMessagesRequestExtractor;
static ANTHROPIC_COUNT_TOKENS_REQUEST_EXTRACTOR: AnthropicCountTokensRequestExtractor =
    AnthropicCountTokensRequestExtractor;

impl ProviderRequestExtractor for OpenAiResponsesRequestExtractor {
    fn gateway_session_id(&self, headers: &HeaderMap, body: &Value) -> Option<String> {
        gateway_header_session_id(headers)
            .or_else(|| codex::responses_session_id(body, GatewayRouteKind::OpenAiResponses))
            .or_else(|| openai_body_session_id(body, GatewayRouteKind::OpenAiResponses))
    }

    fn request_affinity_key(&self, request: &LlmRequest) -> Option<String> {
        affinity_key_from_task_text(responses_user_task_text(&request.content)?)
    }

    fn gateway_turn_input(&self, _agent_kind: AgentKind, _request: &LlmRequest) -> Option<Value> {
        None
    }
}

impl ProviderRequestExtractor for OpenAiChatCompletionsRequestExtractor {
    fn gateway_session_id(&self, headers: &HeaderMap, body: &Value) -> Option<String> {
        gateway_header_session_id(headers)
            .or_else(|| openai_body_session_id(body, GatewayRouteKind::OpenAiChatCompletions))
    }

    fn request_affinity_key(&self, request: &LlmRequest) -> Option<String> {
        affinity_key_from_task_text(messages_user_task_text(&request.content)?)
    }

    fn gateway_turn_input(&self, _agent_kind: AgentKind, _request: &LlmRequest) -> Option<Value> {
        None
    }
}

impl ProviderRequestExtractor for OpenAiModelsRequestExtractor {
    fn gateway_session_id(&self, headers: &HeaderMap, _body: &Value) -> Option<String> {
        gateway_header_session_id(headers)
    }

    fn request_affinity_key(&self, _request: &LlmRequest) -> Option<String> {
        None
    }

    fn gateway_turn_input(&self, _agent_kind: AgentKind, _request: &LlmRequest) -> Option<Value> {
        None
    }
}

impl ProviderRequestExtractor for AnthropicMessagesRequestExtractor {
    fn gateway_session_id(&self, headers: &HeaderMap, _body: &Value) -> Option<String> {
        gateway_header_session_id(headers)
    }

    fn request_affinity_key(&self, request: &LlmRequest) -> Option<String> {
        affinity_key_from_task_text(messages_user_task_text(&request.content)?)
    }

    fn gateway_turn_input(&self, agent_kind: AgentKind, request: &LlmRequest) -> Option<Value> {
        if agent_kind != AgentKind::ClaudeCode {
            return None;
        }
        messages_user_task_text(&request.content).map(|prompt| json!({ "prompt": prompt }))
    }
}

impl ProviderRequestExtractor for AnthropicCountTokensRequestExtractor {
    fn gateway_session_id(&self, headers: &HeaderMap, _body: &Value) -> Option<String> {
        gateway_header_session_id(headers)
    }

    fn request_affinity_key(&self, _request: &LlmRequest) -> Option<String> {
        None
    }

    fn gateway_turn_input(&self, _agent_kind: AgentKind, _request: &LlmRequest) -> Option<Value> {
        None
    }
}

// Records that a provider-created child session is really a subagent under another session. The
// session manager stores this until the child emits its terminal AgentEnded event, then removes the
// alias so future unrelated events cannot be reparented through stale state.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct SessionAlias {
    pub(crate) parent_session_id: String,
    pub(crate) subagent_id: String,
    agent_kind: AgentKind,
    authenticated_owner: Option<String>,
    // Metadata explains why this alias exists and is stamped on rewritten events. Phoenix traces
    // then stay filterable/debuggable even after the event has been moved under its parent scope.
    metadata: Value,
}

impl SessionAlias {
    // Builds the explicit child-session-to-parent-subagent mapping after an adapter has proven the
    // child session is not an independent root agent.
    pub(crate) fn new(
        parent_session_id: String,
        subagent_id: String,
        agent_kind: AgentKind,
        metadata: Value,
    ) -> Self {
        Self {
            parent_session_id,
            subagent_id,
            agent_kind,
            authenticated_owner: None,
            metadata,
        }
    }

    // Returns owned metadata because routing consumes events by value and may need to merge the
    // same alias explanation into several lifecycle events before the alias is closed.
    pub(crate) fn metadata(&self) -> Value {
        self.metadata.clone()
    }

    pub(crate) fn set_authenticated_owner(&mut self, owner: Option<String>) {
        self.authenticated_owner = owner;
    }

    pub(crate) fn authenticated_owner(&self) -> Option<&str> {
        self.authenticated_owner.as_deref()
    }
}

#[derive(Debug, Clone)]
pub(crate) struct PendingSubagentStart {
    // The original child SessionStart is retained because promotion may happen on a later parent
    // hook or gateway request, after this hook request has already returned.
    pub(crate) event: SessionEvent,
    context: SubagentSessionContext,
    authenticated_owner: Option<String>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct PendingRouteToken(uuid::Uuid);

impl PendingRouteToken {
    fn new() -> Self {
        Self(uuid::Uuid::now_v7())
    }
}

#[derive(Debug)]
struct PendingSubagentRoute {
    token: PendingRouteToken,
    pending: PendingSubagentStart,
}

impl PendingSubagentStart {
    pub(crate) fn parent_session_id(&self) -> &str {
        self.context.parent_session_id()
    }

    pub(crate) fn subagent_start_event(&self) -> SubagentEvent {
        subagent_start_event(&self.event, &self.context)
    }

    pub(crate) fn alias_for_child_session(&self, child_session_id: String) -> SessionAlias {
        alias_for_child_session(child_session_id, &self.context)
    }

    pub(crate) fn set_authenticated_owner(&mut self, owner: Option<String>) {
        self.authenticated_owner = owner;
    }

    pub(crate) fn authenticated_owner(&self) -> Option<&str> {
        self.authenticated_owner.as_deref()
    }
}

// Owns all cross-session correlation state used by the session manager. Keeping aliases and
// pending child starts together makes route snapshots and lifecycle cleanup atomic.
#[derive(Debug, Default)]
pub(crate) struct SessionAlignmentState {
    aliases: HashMap<String, SessionAlias>,
    pending_subagents: HashMap<String, PendingSubagentRoute>,
    finished_children: HashMap<String, FinishedChild>,
}

#[derive(Debug)]
struct FinishedChild {
    owner: Option<String>,
    agent_kind: AgentKind,
    finished_at: Instant,
}

pub(crate) struct SessionRouteCleanup {
    finished_alias: Option<(String, SessionAlias)>,
    ended_aliases: Vec<(String, SessionAlias)>,
    ended_pending_subagents: Vec<(String, PendingRouteToken)>,
}

impl SessionAlignmentState {
    pub(crate) fn clear(&mut self) {
        self.aliases.clear();
        self.pending_subagents.clear();
        self.finished_children.clear();
    }

    pub(crate) fn alias_for_session(&self, session_id: &str) -> Option<SessionAlias> {
        self.aliases.get(session_id).cloned()
    }

    pub(crate) fn is_finished_child(
        &self,
        session_id: &str,
        owner: Option<&str>,
        agent_kind: AgentKind,
    ) -> bool {
        self.is_finished_child_at(session_id, owner, agent_kind, Instant::now())
    }

    fn is_finished_child_at(
        &self,
        session_id: &str,
        owner: Option<&str>,
        agent_kind: AgentKind,
        now: Instant,
    ) -> bool {
        self.finished_children.get(session_id).is_some_and(|child| {
            child.agent_kind == agent_kind
                && now.saturating_duration_since(child.finished_at) < FINISHED_CHILD_RETENTION
                && !matches!(
                    (owner, child.owner.as_deref()),
                    (Some(owner), Some(child_owner)) if owner != child_owner
                )
        })
    }

    pub(crate) fn forget_finished_child(&mut self, session_id: &str) {
        self.finished_children.remove(session_id);
    }

    fn finish_child(&mut self, child_session_id: String, alias: SessionAlias) {
        if !self.finished_children.contains_key(&child_session_id)
            && self.finished_children.len() >= FINISHED_CHILD_CAPACITY
            && let Some(oldest) = self
                .finished_children
                .iter()
                .min_by_key(|(_, child)| child.finished_at)
                .map(|(child_session_id, _)| child_session_id.clone())
        {
            self.finished_children.remove(&oldest);
        }
        self.finished_children.insert(
            child_session_id,
            FinishedChild {
                owner: alias.authenticated_owner,
                agent_kind: alias.agent_kind,
                finished_at: Instant::now(),
            },
        );
    }

    fn retire_alias(&mut self, child_session_id: &str) {
        if let Some(alias) = self.aliases.remove(child_session_id) {
            self.finish_child(child_session_id.to_owned(), alias);
        }
    }

    #[cfg(test)]
    pub(crate) fn has_alias(&self, session_id: &str) -> bool {
        self.aliases.contains_key(session_id)
    }

    #[cfg(test)]
    pub(crate) fn has_pending_session(&self, session_id: &str) -> bool {
        self.pending_subagents.contains_key(session_id)
    }

    pub(crate) fn pending_for_session(
        &self,
        session_id: &str,
    ) -> Option<(PendingRouteToken, PendingSubagentStart)> {
        self.pending_subagents
            .get(session_id)
            .map(|route| (route.token, route.pending.clone()))
    }

    pub(crate) fn pending_token_for_session(&self, session_id: &str) -> Option<PendingRouteToken> {
        self.pending_subagents
            .get(session_id)
            .map(|route| route.token)
    }

    pub(crate) fn insert_pending(
        &mut self,
        child_session_id: String,
        pending: PendingSubagentStart,
    ) {
        self.finished_children.remove(&child_session_id);
        self.pending_subagents.insert(
            child_session_id,
            PendingSubagentRoute {
                token: PendingRouteToken::new(),
                pending,
            },
        );
    }

    pub(crate) fn remove_pending(&mut self, child_session_id: &str) {
        self.pending_subagents.remove(child_session_id);
    }

    pub(crate) fn remove_pending_if_current(
        &mut self,
        child_session_id: &str,
        token: PendingRouteToken,
    ) {
        if self.pending_token_for_session(child_session_id) == Some(token) {
            self.pending_subagents.remove(child_session_id);
        }
    }

    pub(crate) fn insert_alias(&mut self, child_session_id: String, alias: SessionAlias) {
        self.finished_children.remove(&child_session_id);
        self.aliases.insert(child_session_id, alias);
    }

    pub(crate) fn prepare_route(
        &self,
        event: NormalizedEvent,
    ) -> (NormalizedEvent, SessionRouteCleanup) {
        let ended_session_id =
            matches!(&event, NormalizedEvent::AgentEnded(_)).then(|| event.session_id().to_owned());
        let (event, finished_alias) = route_event_through_alias(event, &self.aliases);
        let finished_alias = finished_alias.and_then(|child_session_id| {
            self.aliases
                .get(&child_session_id)
                .cloned()
                .map(|alias| (child_session_id, alias))
        });
        let ended_session_id = ended_session_id.as_deref();
        let ended_aliases = ended_session_id.map_or_else(Vec::new, |session_id| {
            self.aliases
                .iter()
                .filter(|(child_session_id, alias)| {
                    child_session_id.as_str() == session_id || alias.parent_session_id == session_id
                })
                .map(|(child_session_id, alias)| (child_session_id.clone(), alias.clone()))
                .collect()
        });
        let ended_pending_subagents = ended_session_id.map_or_else(Vec::new, |session_id| {
            self.pending_subagents
                .iter()
                .filter(|(child_session_id, route)| {
                    child_session_id.as_str() == session_id
                        || route.pending.parent_session_id() == session_id
                })
                .map(|(child_session_id, route)| (child_session_id.clone(), route.token))
                .collect()
        });
        let cleanup = SessionRouteCleanup {
            finished_alias,
            ended_aliases,
            ended_pending_subagents,
        };
        (event, cleanup)
    }

    pub(crate) fn commit_route(&mut self, cleanup: &SessionRouteCleanup) {
        if let Some((child_session_id, routed_alias)) = cleanup.finished_alias.as_ref()
            && self.aliases.get(child_session_id) == Some(routed_alias)
        {
            // Remove the alias only after its terminal event completes session application. A
            // request cancelled before that boundary can retry without losing its route. The
            // identity check preserves a replacement route for a reused child session id.
            self.retire_alias(child_session_id);
        }
        for (child_session_id, ended_alias) in &cleanup.ended_aliases {
            if self.aliases.get(child_session_id) == Some(ended_alias) {
                self.retire_alias(child_session_id);
            }
        }
        for (child_session_id, ended_pending_token) in &cleanup.ended_pending_subagents {
            self.remove_pending_if_current(child_session_id, *ended_pending_token);
        }
    }

    pub(crate) fn pending_for_parent(
        &mut self,
        parent_session_id: &str,
    ) -> Vec<(String, PendingSubagentStart)> {
        let child_session_ids = self
            .pending_subagents
            .iter()
            .filter_map(|(child_session_id, route)| {
                (route.pending.parent_session_id() == parent_session_id)
                    .then_some(child_session_id.clone())
            })
            .collect::<Vec<_>>();
        child_session_ids
            .into_iter()
            .filter_map(|child_session_id| {
                self.pending_subagents
                    .remove(&child_session_id)
                    .map(|route| (child_session_id, route.pending))
            })
            .collect()
    }

    pub(crate) fn clear_for_ended_subagent(&mut self, parent_session_id: &str, subagent_id: &str) {
        let finished: Vec<_> = self
            .aliases
            .extract_if(|_, alias| {
                alias.parent_session_id == parent_session_id && alias.subagent_id == subagent_id
            })
            .collect();
        for (child_session_id, alias) in finished {
            self.finish_child(child_session_id, alias);
        }
        self.pending_subagents.retain(|_, route| {
            !(route.pending.parent_session_id() == parent_session_id
                && route.pending.event.session_id == subagent_id)
        });
    }
}

// Resolves the session id for a gateway request in precedence order:
// explicit NeMo Relay header, agent-native headers, agent-specific body fallbacks, then the
/// Extract a gateway session id for the selected provider route.
///
/// Keeping provider fallbacks behind one function makes a new agent integration
/// add one small alignment adapter instead of threading bespoke checks through
/// gateway request construction.
pub(crate) fn gateway_session_id(
    headers: &HeaderMap,
    body: &Value,
    route: GatewayRouteKind,
) -> Option<String> {
    provider_request_extractor(route).gateway_session_id(headers, body)
}

fn provider_request_extractor(route: GatewayRouteKind) -> &'static dyn ProviderRequestExtractor {
    match route {
        GatewayRouteKind::OpenAiResponses => &OPENAI_RESPONSES_REQUEST_EXTRACTOR,
        GatewayRouteKind::OpenAiChatCompletions => &OPENAI_CHAT_COMPLETIONS_REQUEST_EXTRACTOR,
        GatewayRouteKind::OpenAiRealtime
        | GatewayRouteKind::OpenAiResponsesCompact
        | GatewayRouteKind::OpenAiRealtimeCalls => &OPENAI_MODELS_REQUEST_EXTRACTOR,
        GatewayRouteKind::OpenAiLive => &OPENAI_MODELS_REQUEST_EXTRACTOR,
        GatewayRouteKind::OpenAiImagesGenerations
        | GatewayRouteKind::OpenAiImagesEdits
        | GatewayRouteKind::OpenAiMemoriesSummarize
        | GatewayRouteKind::OpenAiStandaloneSearch => &OPENAI_MODELS_REQUEST_EXTRACTOR,
        GatewayRouteKind::OpenAiModels => &OPENAI_MODELS_REQUEST_EXTRACTOR,
        GatewayRouteKind::AnthropicMessages => &ANTHROPIC_MESSAGES_REQUEST_EXTRACTOR,
        GatewayRouteKind::AnthropicCountTokens | GatewayRouteKind::AnthropicModels => {
            &ANTHROPIC_COUNT_TOKENS_REQUEST_EXTRACTOR
        }
        // Gemini requests carry no agent-specific session fields, so only the generic headers apply.
        GatewayRouteKind::GeminiGenerateContent => &OPENAI_MODELS_REQUEST_EXTRACTOR,
    }
}

fn provider_request_extractor_for_name(
    provider: &str,
) -> Option<&'static dyn ProviderRequestExtractor> {
    GatewayRouteKind::from_provider_name(provider).map(provider_request_extractor)
}

fn gateway_header_session_id(headers: &HeaderMap) -> Option<String> {
    header_string(headers, "x-nemo-relay-session-id")
        .or_else(|| claude_code::session_id_from_headers(headers))
}

fn openai_body_session_id(body: &Value, route: GatewayRouteKind) -> Option<String> {
    if !matches!(
        route,
        GatewayRouteKind::OpenAiChatCompletions | GatewayRouteKind::OpenAiResponses
    ) {
        return None;
    }
    body.get("session_id")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|session_id| !session_id.is_empty())
        .map(ToOwned::to_owned)
}

/// Select an agent-native upstream before falling back to configured providers.
///
/// Codex uses this for ChatGPT auth tokens that target the ChatGPT backend instead
/// of the public OpenAI API.
pub(crate) fn gateway_upstream_url_override(
    headers: &HeaderMap,
    route: GatewayRouteKind,
    path_and_query: &str,
    has_openai_replacement_key: bool,
) -> Option<String> {
    codex::chatgpt_upstream_url_if_needed(
        headers,
        route,
        path_and_query,
        has_openai_replacement_key,
    )
}

/// Remove or preserve agent-native auth before generic provider auth injection.
///
/// Codex strips ChatGPT auth tokens only when an OpenAI API key is available to replace them.
pub(crate) fn gateway_forward_headers(
    headers: &HeaderMap,
    route: GatewayRouteKind,
    has_openai_replacement_key: bool,
) -> HeaderMap {
    codex::strip_chatgpt_auth_for_openai_route(headers, route, has_openai_replacement_key)
}

/// Resolve subagent ownership from an explicit Relay header or trusted agent metadata.
pub(crate) fn gateway_subagent_id(
    headers: &HeaderMap,
    body: &Value,
    route: GatewayRouteKind,
) -> Option<String> {
    header_string(headers, "x-nemo-relay-subagent-id")
        .or_else(|| claude_code::subagent_id_from_headers(headers, route))
        .or_else(|| codex::responses_subagent_id(body, route))
}

/// Resolve a correlation identifier from a header or known JSON body paths.
///
/// Header precedence lets callers disambiguate requests even when provider
/// payloads contain stale or differently scoped identifiers.
pub(crate) fn gateway_identifier(
    headers: &HeaderMap,
    body: &Value,
    header_name: &'static str,
    body_paths: &[&[&str]],
) -> Option<String> {
    header_string(headers, header_name).or_else(|| json_string_at(body, body_paths))
}

/// Infer the owning agent for a session opened first by a gateway request.
///
/// This is the last chance to label the root scope correctly because exporter
/// identities are baked when the scope opens.
pub(crate) fn agent_kind_for_gateway_provider(provider: &str) -> AgentKind {
    if claude_code::owns_gateway_provider(provider) {
        AgentKind::ClaudeCode
    } else if codex::owns_gateway_provider(provider) {
        AgentKind::Codex
    } else {
        AgentKind::Gateway
    }
}

/// Native root identity takes precedence over heuristic delegated ownership.
pub(crate) fn gateway_has_root_identity(
    agent_kind: AgentKind,
    provider: &str,
    request: &LlmRequest,
    session_id: &str,
) -> bool {
    agent_kind == AgentKind::Codex
        && codex::owns_gateway_provider(provider)
        && codex::root_thread_matches(&request.content, session_id)
}

/// Decide whether this agent kind should emit a long-lived session agent scope.
///
/// Claude Code and Codex session IDs can outlive a user-visible run, so neither
/// exports a durable session agent scope. Claude Code uses bounded Custom turns;
/// Codex groups its Custom turns and delegated agents under a bounded task Agent.
pub(crate) fn should_emit_session_agent_scope(agent_kind: AgentKind) -> bool {
    !matches!(agent_kind, AgentKind::ClaudeCode | AgentKind::Codex)
}

/// Detect child sessions that should become subagents under another session.
///
/// Codex starts child threads with parent-thread metadata. Future
/// harness-specific detectors should plug in here so the session manager can
/// stay provider neutral.
pub(crate) async fn subagent_session_context(
    event: &SessionEvent,
) -> Option<SubagentSessionContext> {
    codex::subagent_context(event)
        .await
        .map(SubagentSessionContext::Codex)
}

/// Convert an agent start into a pending child-session record when possible.
///
/// The caller still decides whether the child session is empty enough to
/// promote.
pub(crate) async fn pending_subagent_start(
    event: &mut NormalizedEvent,
) -> Option<(String, PendingSubagentStart)> {
    let NormalizedEvent::AgentStarted(session_event) = event else {
        return None;
    };
    let context = subagent_session_context(session_event).await?;
    let child_session_id = session_event.session_id.clone();
    if context.parent_session_id() == child_session_id {
        return None;
    }
    session_event.metadata =
        augment_subagent_session_metadata(session_event.metadata.clone(), &context);
    Some((
        child_session_id,
        PendingSubagentStart {
            event: session_event.clone(),
            context,
            authenticated_owner: None,
        },
    ))
}

/// Stamp provider-specific debug fields onto child-session metadata.
///
/// This runs before the generic session manager promotes the child session to a
/// subagent.
pub(crate) fn augment_subagent_session_metadata(
    metadata: Value,
    context: &SubagentSessionContext,
) -> Value {
    match context {
        SubagentSessionContext::Codex(context) => {
            codex::augment_subagent_metadata(metadata, context)
        }
    }
}

/// Convert a child session start into a provider-appropriate subagent start.
///
/// The session manager only knows that a child session should be promoted; the
/// adapter owns how to preserve provider-specific metadata.
pub(crate) fn subagent_start_event(
    event: &SessionEvent,
    context: &SubagentSessionContext,
) -> SubagentEvent {
    match context {
        SubagentSessionContext::Codex(context) => codex::subagent_start_event(event, context),
    }
}

/// Build the alias used to route later child-session events through a parent.
///
/// The adapter supplies provider-specific metadata explaining why the alias
/// exists.
pub(crate) fn alias_for_child_session(
    child_session_id: String,
    context: &SubagentSessionContext,
) -> SessionAlias {
    match context {
        SubagentSessionContext::Codex(context) => {
            codex::alias_for_child_session(child_session_id, context)
        }
    }
}

/// Recover provider-specific metadata that should follow owned LLM spans.
///
/// Codex contributes thread identifiers today; other harnesses can add filters
/// here without changing session ownership code.
pub(crate) fn llm_owner_metadata(scope_metadata: Option<&Value>) -> Value {
    codex::llm_owner_metadata(scope_metadata)
}

/// Build a route-specific affinity key from provider request user task text.
///
/// Coding agents often replay the same task prompt on later provider calls
/// without a worker id; this key lets session correlation pair those calls with
/// the subagent that first owned the same task.
pub(crate) fn request_affinity_key(provider: &str, request: &LlmRequest) -> Option<String> {
    provider_request_extractor_for_name(provider)?.request_affinity_key(request)
}

/// Build fallback turn input when a gateway request arrives before a prompt hook.
///
/// This is intentionally limited to Claude-owned Anthropic Messages requests
/// because Claude installed mode is the path where provider requests can race
/// the `UserPromptSubmit` hook.
pub(crate) fn gateway_turn_input(
    agent_kind: AgentKind,
    provider: &str,
    request: &LlmRequest,
) -> Option<Value> {
    provider_request_extractor_for_name(provider)?.gateway_turn_input(agent_kind, request)
}

/// Detect tool results that imply a subagent completed.
///
/// Claude Code reports this through the `Agent` tool today; keeping the check
/// here avoids leaking that tool shape into session teardown.
pub(crate) fn completed_subagent_from_tool(event: &ToolEvent) -> Option<String> {
    claude_code::completed_subagent_from_agent_tool(event)
}

/// Return the aliased subagent id that should own a child turn end.
///
/// A child turn end should close that subagent, not the parent turn containing
/// all sibling work.
pub(crate) fn aliased_turn_subagent_id(event: &SessionEvent) -> Option<String> {
    json_string_at(
        &event.metadata,
        &[
            &["subagent_id"][..],
            &["codex_subagent_session_id"][..],
            &["subagent_session_id"][..],
        ],
    )
}

/// Route events from an aliased child session through the parent/subagent pair.
///
/// The alias records why the child is not a top-level agent; this generic router
/// only rewrites ownership and preserves the adapter-supplied metadata for
/// filtering and debugging in Phoenix.
pub(crate) fn route_event_through_alias(
    event: NormalizedEvent,
    aliases: &HashMap<String, SessionAlias>,
) -> (NormalizedEvent, Option<String>) {
    let child_session_id = event.session_id().to_string();
    let Some(alias) = aliases.get(&child_session_id).cloned() else {
        return (event, None);
    };
    let metadata = alias.metadata();
    match event {
        NormalizedEvent::AgentStarted(event) => (
            NormalizedEvent::SubagentStarted(SubagentEvent {
                session_id: alias.parent_session_id,
                agent_kind: event.agent_kind,
                event_name: event.event_name,
                subagent_id: alias.subagent_id,
                payload: event.payload,
                metadata: merge_metadata(event.metadata, metadata),
            }),
            None,
        ),
        NormalizedEvent::AgentEnded(event) => (
            NormalizedEvent::SubagentEnded(SubagentEvent {
                session_id: alias.parent_session_id,
                agent_kind: event.agent_kind,
                event_name: event.event_name,
                subagent_id: alias.subagent_id,
                payload: event.payload,
                metadata: merge_metadata(event.metadata, metadata),
            }),
            Some(child_session_id),
        ),
        // Unlike `TurnEnded`, a turn start is never reused as a subagent-completion signal, so it
        // reports no child session id -- there is nothing for the parent to close on it.
        NormalizedEvent::TurnStarted(mut event) => {
            route_session_event(&mut event, &alias, metadata);
            (NormalizedEvent::TurnStarted(event), None)
        }
        NormalizedEvent::TurnEnded(mut event) => {
            route_session_event(&mut event, &alias, metadata);
            (NormalizedEvent::TurnEnded(event), Some(child_session_id))
        }
        NormalizedEvent::PromptSubmitted(mut event) => {
            route_session_event(&mut event, &alias, metadata);
            (NormalizedEvent::PromptSubmitted(event), None)
        }
        NormalizedEvent::Compaction(mut event) => {
            route_session_event(&mut event, &alias, metadata);
            (NormalizedEvent::Compaction(event), None)
        }
        NormalizedEvent::Notification(mut event) => {
            route_session_event(&mut event, &alias, metadata);
            (NormalizedEvent::Notification(event), None)
        }
        NormalizedEvent::HookMark(mut event) => {
            route_session_event(&mut event, &alias, metadata);
            (NormalizedEvent::HookMark(event), None)
        }
        NormalizedEvent::SubagentStarted(mut event) => {
            route_subagent_event(&mut event, &alias, metadata);
            (NormalizedEvent::SubagentStarted(event), None)
        }
        NormalizedEvent::SubagentEnded(mut event) => {
            route_subagent_event(&mut event, &alias, metadata);
            (NormalizedEvent::SubagentEnded(event), None)
        }
        NormalizedEvent::LlmHint(mut event) => {
            event.session_id = alias.parent_session_id;
            event.subagent_id = Some(alias.subagent_id);
            event.metadata = merge_metadata(event.metadata, metadata);
            (NormalizedEvent::LlmHint(event), None)
        }
        NormalizedEvent::ToolStarted(mut event) => {
            route_tool_event(&mut event, &alias, metadata);
            (NormalizedEvent::ToolStarted(event), None)
        }
        NormalizedEvent::ToolEnded(mut event) => {
            route_tool_event(&mut event, &alias, metadata);
            (NormalizedEvent::ToolEnded(event), None)
        }
    }
}

// Rewrites session-level child events after an alias match. These events still describe the parent
// session's timeline once the child thread is known to be a subagent, so only the session id and
// debug metadata change.
fn route_session_event(event: &mut SessionEvent, alias: &SessionAlias, metadata: Value) {
    event.session_id = alias.parent_session_id.clone();
    event.metadata = merge_metadata(event.metadata.clone(), metadata);
}

// Rewrites nested subagent events that appeared inside an aliased child session. The inner
// subagent id remains intact, while the containing session id moves to the real parent session.
fn route_subagent_event(event: &mut SubagentEvent, alias: &SessionAlias, metadata: Value) {
    event.session_id = alias.parent_session_id.clone();
    event.metadata = merge_metadata(event.metadata.clone(), metadata);
}

// Rewrites tool calls emitted by an aliased child session so they attach under the aliased
// subagent. This is the common case for Codex child-thread tool activity that would otherwise show
// up as root-agent tool calls.
fn route_tool_event(event: &mut ToolEvent, alias: &SessionAlias, metadata: Value) {
    event.session_id = alias.parent_session_id.clone();
    event.subagent_id = Some(alias.subagent_id.clone());
    event.metadata = merge_metadata(event.metadata.clone(), metadata);
}

fn messages_user_task_text(payload: &Value) -> Option<String> {
    payload
        .get("messages")
        .and_then(Value::as_array)
        .and_then(|messages| messages.iter().rev().find_map(user_message_task_text))
}

fn responses_user_task_text(payload: &Value) -> Option<String> {
    payload
        .get("input")
        .and_then(responses_input_task_text)
        .or_else(|| payload.get("prompt").and_then(prompt_task_text))
}

fn affinity_key_from_task_text(task_text: String) -> Option<String> {
    let normalized = normalize_affinity_text(&task_text);
    (normalized.chars().count() >= REQUEST_AFFINITY_KEY_MIN_CHARS)
        .then(|| truncate_affinity_text(&normalized, REQUEST_AFFINITY_KEY_MAX_CHARS))
}

fn user_message_task_text(message: &Value) -> Option<String> {
    if message.get("role").and_then(Value::as_str) != Some("user") {
        return None;
    }
    content_task_text(message.get("content")?)
}

fn responses_input_task_text(input: &Value) -> Option<String> {
    match input {
        Value::String(text) => affinity_candidate_text(text),
        Value::Array(items) => items.iter().rev().find_map(user_message_task_text),
        _ => None,
    }
}

fn prompt_task_text(prompt: &Value) -> Option<String> {
    prompt.as_str().and_then(affinity_candidate_text)
}

fn content_task_text(content: &Value) -> Option<String> {
    match content {
        Value::String(text) => affinity_candidate_text(text),
        Value::Array(blocks) => blocks.iter().rev().find_map(content_block_task_text),
        _ => None,
    }
}

fn content_block_task_text(block: &Value) -> Option<String> {
    if let Some(block_type) = block.get("type").and_then(Value::as_str)
        && !matches!(block_type, "text" | "input_text")
    {
        return None;
    }
    block
        .get("text")
        .and_then(Value::as_str)
        .and_then(affinity_candidate_text)
}

fn affinity_candidate_text(text: &str) -> Option<String> {
    let cleaned = text.trim();
    if cleaned.is_empty() || looks_like_json_payload(cleaned) {
        return None;
    }
    Some(cleaned.to_string())
}

fn looks_like_json_payload(text: &str) -> bool {
    let trimmed = text.trim_start();
    if !matches!(trimmed.chars().next(), Some('{' | '[')) {
        return false;
    }
    matches!(
        serde_json::from_str::<Value>(trimmed),
        Ok(Value::Object(_) | Value::Array(_))
    )
}

fn normalize_affinity_text(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn truncate_affinity_text(text: &str, max_chars: usize) -> String {
    text.chars().take(max_chars).collect()
}

/// Insert an optional string value into a JSON object.
///
/// Absent fields are omitted entirely to keep correlation metadata compact and
/// avoid serializing nulls as meaningful observations.
pub(crate) fn insert_optional(object: &mut Map<String, Value>, key: &str, value: Option<&str>) {
    if let Some(value) = value {
        object.insert(key.to_string(), json!(value));
    }
}

// Merges metadata objects with right-hand values taking precedence and null right-hand fields
// ignored. Non-object values are preserved under separate keys so callers do not lose unusual
// metadata shapes supplied by configuration or hooks.
pub(crate) fn merge_metadata(left: Value, right: Value) -> Value {
    match (left, right) {
        (Value::Object(mut left), Value::Object(right)) => {
            for (key, value) in right {
                if !value.is_null() {
                    left.insert(key, value);
                }
            }
            Value::Object(left)
        }
        (Value::Null, right) => right,
        (left, Value::Null) => left,
        (left, right) => {
            let mut object = Map::new();
            object.insert("metadata".into(), left);
            object.insert("extra_metadata".into(), right);
            Value::Object(object)
        }
    }
}

#[cfg(test)]
#[path = "../../../tests/coverage/agents/alignment_tests.rs"]
mod tests;
