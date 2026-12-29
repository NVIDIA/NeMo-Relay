// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Provider route classification and agent alignment policy.

use super::*;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum ProviderRoute {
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

#[derive(Clone)]
pub(super) struct ProviderForwarding {
    pub(super) source_route: ProviderRoute,
    pub(super) authorization: crate::provider_auth::ProviderRequestAuthorization,
    pub(super) config: Arc<crate::configuration::GatewayConfig>,
}

impl ProviderForwarding {
    pub(super) fn new(
        source_route: ProviderRoute,
        authorization: crate::provider_auth::ProviderRequestAuthorization,
        config: &crate::configuration::GatewayConfig,
    ) -> Self {
        Self {
            source_route,
            authorization,
            config: Arc::new(config.clone()),
        }
    }

    #[cfg(test)]
    pub(super) fn configured_auth_header(&self, route: ProviderRoute) -> Option<&str> {
        configured_auth_header(
            route,
            self.config.openai_auth_header.as_deref(),
            self.config.anthropic_auth_header.as_deref(),
        )
    }
}

impl ProviderRoute {
    pub(super) fn is_anthropic(self) -> bool {
        matches!(
            self,
            Self::AnthropicMessages | Self::AnthropicCountTokens | Self::AnthropicModels
        )
    }

    // Gemini forwards only the caller's own credential; Relay-owned credentials never apply to it.
    pub(super) const fn is_gemini(self) -> bool {
        matches!(self, Self::GeminiGenerateContent)
    }

    pub(super) fn has_helper(self, config: &crate::configuration::GatewayConfig) -> bool {
        !self.is_gemini() && crate::upstream_auth::mints_credential(config, self.is_anthropic())
    }

    pub(super) fn has_replacement(self, config: &crate::configuration::GatewayConfig) -> bool {
        !self.is_gemini() && crate::upstream_auth::has_replacement(config, self.is_anthropic())
    }

    /// Managed provider routes and model discovery may spend Relay-owned credentials.
    pub(super) const fn allows_relay_auth(self) -> bool {
        matches!(
            self,
            Self::OpenAiResponses
                | Self::OpenAiChatCompletions
                | Self::OpenAiModels
                | Self::AnthropicMessages
                | Self::AnthropicCountTokens
                | Self::AnthropicModels
        )
    }

    // Maps public gateway paths to known upstream provider routes. Unsupported paths return `None`
    // so the caller can fail as a bad hook/gateway payload instead of constructing arbitrary URLs.
    pub(super) fn from_path(path: &str) -> Option<Self> {
        match path {
            "/responses" => Some(Self::OpenAiResponses),
            "/v1/responses" => Some(Self::OpenAiResponses),
            "/backend-api/codex/responses" => Some(Self::OpenAiResponses),
            "/chat/completions" => Some(Self::OpenAiChatCompletions),
            "/v1/chat/completions" => Some(Self::OpenAiChatCompletions),
            "/responses/compact"
            | "/v1/responses/compact"
            | "/backend-api/codex/responses/compact" => Some(Self::OpenAiResponsesCompact),
            "/realtime" | "/v1/realtime" => Some(Self::OpenAiRealtime),
            "/realtime/calls" | "/v1/realtime/calls" | "/backend-api/codex/realtime/calls" => {
                Some(Self::OpenAiRealtimeCalls)
            }
            "/live" | "/v1/live" | "/live/sessions" | "/v1/live/sessions" => Some(Self::OpenAiLive),
            path if super::websocket::live_sideband_path(path) => Some(Self::OpenAiLive),
            "/v1/images/generations" => Some(Self::OpenAiImagesGenerations),
            "/images/edits" | "/v1/images/edits" => Some(Self::OpenAiImagesEdits),
            "/memories/trace_summarize" | "/v1/memories/trace_summarize" => {
                Some(Self::OpenAiMemoriesSummarize)
            }
            "/alpha/search" | "/v1/alpha/search" => Some(Self::OpenAiStandaloneSearch),
            "/models" => Some(Self::OpenAiModels),
            "/v1/models" => Some(Self::OpenAiModels),
            "/v1/messages" => Some(Self::AnthropicMessages),
            "/v1/messages/count_tokens" => Some(Self::AnthropicCountTokens),
            path if gemini_generate_content_model(path).is_some() => {
                Some(Self::GeminiGenerateContent)
            }
            _ => None,
        }
    }

    pub(super) fn from_request(path: &str, headers: &HeaderMap) -> Option<Self> {
        if super::is_anthropic_models_request(path, headers) {
            Some(Self::AnthropicModels)
        } else {
            Self::from_path(path)
        }
    }

    pub(super) fn from_dispatch_override(value: &str) -> Option<Self> {
        match value {
            "openai_chat"
            | "openai_chat_completions"
            | "openai.chat_completions"
            | "/v1/chat/completions" => Some(Self::OpenAiChatCompletions),
            "openai_responses" | "openai.responses" | "/v1/responses" => {
                Some(Self::OpenAiResponses)
            }
            "openai_images_generations"
            | "openai.images.generations"
            | "/v1/images/generations" => Some(Self::OpenAiImagesGenerations),
            "openai_models" | "openai.models" | "/models" | "/v1/models" => {
                Some(Self::OpenAiModels)
            }
            "gemini_generate_content" | "gemini.generate_content" => {
                Some(Self::GeminiGenerateContent)
            }
            "anthropic_messages" | "anthropic.messages" | "/v1/messages" => {
                Some(Self::AnthropicMessages)
            }
            "anthropic_count_tokens" | "anthropic.count_tokens" | "/v1/messages/count_tokens" => {
                Some(Self::AnthropicCountTokens)
            }
            _ => None,
        }
    }

    pub(super) const fn provider_surface(self) -> Option<ProviderSurface> {
        match self {
            Self::OpenAiResponses => Some(ProviderSurface::OpenAIResponses),
            Self::OpenAiChatCompletions => Some(ProviderSurface::OpenAIChat),
            Self::AnthropicMessages => Some(ProviderSurface::AnthropicMessages),
            Self::GeminiGenerateContent => Some(ProviderSurface::GeminiGenerateContent),
            Self::AnthropicCountTokens
            | Self::AnthropicModels
            | Self::OpenAiResponsesCompact
            | Self::OpenAiRealtime
            | Self::OpenAiRealtimeCalls
            | Self::OpenAiLive
            | Self::OpenAiImagesGenerations
            | Self::OpenAiImagesEdits
            | Self::OpenAiMemoriesSummarize
            | Self::OpenAiStandaloneSearch
            | Self::OpenAiModels => None,
        }
    }

    // Returns the provider route name recorded on managed LLM events. These names split OpenAI API
    // variants because their request/response schemas differ even when they share a base URL, and
    // they double as codec hints for ambiguous provider request shapes.
    pub(super) const fn name(self) -> &'static str {
        self.alignment_route().name()
    }

    // Builds the upstream URL by combining the configured provider base with the original path and
    // query string. Trailing slashes are stripped from the base to avoid double-slash variants in
    // configured enterprise or local proxy endpoints.
    pub(super) fn upstream_url(
        self,
        config: &crate::configuration::GatewayConfig,
        path_and_query: &str,
    ) -> String {
        let base = match self {
            Self::OpenAiResponses
            | Self::OpenAiChatCompletions
            | Self::OpenAiResponsesCompact
            | Self::OpenAiRealtime
            | Self::OpenAiRealtimeCalls
            | Self::OpenAiLive
            | Self::OpenAiImagesGenerations
            | Self::OpenAiImagesEdits
            | Self::OpenAiMemoriesSummarize
            | Self::OpenAiStandaloneSearch
            | Self::OpenAiModels => config.openai_base_url.as_str(),
            Self::AnthropicMessages | Self::AnthropicCountTokens | Self::AnthropicModels => {
                config.anthropic_base_url.as_str()
            }
            Self::GeminiGenerateContent => config.gemini_base_url.as_str(),
        };
        self.upstream_url_with_base(base, path_and_query)
    }

    #[cfg(test)]
    pub(super) fn configured_auth_header(
        self,
        config: &crate::configuration::GatewayConfig,
    ) -> Option<&str> {
        configured_auth_header(
            self,
            config.openai_auth_header.as_deref(),
            config.anthropic_auth_header.as_deref(),
        )
    }

    // Like `upstream_url` but with an explicit base URL. This keeps `/v1` normalization in one
    // place for configured public, enterprise, or local proxy bases.
    pub(super) fn upstream_url_with_base(self, base: &str, path_and_query: &str) -> String {
        let base = base.trim_end_matches('/');
        let path_and_query = self.canonical_path_and_query(path_and_query);
        // Gemini paths carry their own API version (`/v1beta/...`), so they skip `/v1` normalization.
        if self.is_gemini() {
            return format!("{base}{path_and_query}");
        }
        let path_and_query = normalize_v1_path_for_base(base, &path_and_query);
        format!("{base}{path_and_query}")
    }

    fn canonical_path_and_query(self, path_and_query: &str) -> String {
        if self == Self::OpenAiRealtimeCalls
            && let Some(suffix) = path_and_query.strip_prefix("/backend-api/codex/realtime/calls")
        {
            return format!("/realtime/calls{suffix}");
        }
        if matches!(self, Self::OpenAiResponses | Self::OpenAiResponsesCompact)
            && let Some(suffix) = path_and_query.strip_prefix("/backend-api/codex/responses")
        {
            return format!("/responses{suffix}");
        }
        path_and_query.to_string()
    }

    // Narrows gateway routing to the smaller taxonomy used by trace alignment. Keeping this
    // conversion here prevents provider-specific alignment code from depending on gateway URL
    // routing internals.
    pub(super) const fn alignment_route(self) -> GatewayRouteKind {
        match self {
            Self::OpenAiResponses => GatewayRouteKind::OpenAiResponses,
            Self::OpenAiChatCompletions => GatewayRouteKind::OpenAiChatCompletions,
            Self::OpenAiResponsesCompact => GatewayRouteKind::OpenAiResponsesCompact,
            Self::OpenAiRealtime => GatewayRouteKind::OpenAiRealtime,
            Self::OpenAiRealtimeCalls => GatewayRouteKind::OpenAiRealtimeCalls,
            Self::OpenAiLive => GatewayRouteKind::OpenAiLive,
            Self::OpenAiImagesGenerations => GatewayRouteKind::OpenAiImagesGenerations,
            Self::OpenAiImagesEdits => GatewayRouteKind::OpenAiImagesEdits,
            Self::OpenAiMemoriesSummarize => GatewayRouteKind::OpenAiMemoriesSummarize,
            Self::OpenAiStandaloneSearch => GatewayRouteKind::OpenAiStandaloneSearch,
            Self::OpenAiModels => GatewayRouteKind::OpenAiModels,
            Self::AnthropicMessages => GatewayRouteKind::AnthropicMessages,
            Self::AnthropicCountTokens => GatewayRouteKind::AnthropicCountTokens,
            Self::AnthropicModels => GatewayRouteKind::AnthropicModels,
            Self::GeminiGenerateContent => GatewayRouteKind::GeminiGenerateContent,
        }
    }
}

#[cfg(test)]
fn configured_auth_header<'a>(
    route: ProviderRoute,
    openai_auth_header: Option<&'a str>,
    anthropic_auth_header: Option<&'a str>,
) -> Option<&'a str> {
    match route {
        ProviderRoute::OpenAiResponses
        | ProviderRoute::OpenAiChatCompletions
        | ProviderRoute::OpenAiResponsesCompact
        | ProviderRoute::OpenAiRealtime
        | ProviderRoute::OpenAiRealtimeCalls
        | ProviderRoute::OpenAiLive
        | ProviderRoute::OpenAiImagesGenerations
        | ProviderRoute::OpenAiImagesEdits
        | ProviderRoute::OpenAiMemoriesSummarize
        | ProviderRoute::OpenAiStandaloneSearch
        | ProviderRoute::OpenAiModels => openai_auth_header,
        ProviderRoute::AnthropicMessages
        | ProviderRoute::AnthropicCountTokens
        | ProviderRoute::AnthropicModels => anthropic_auth_header,
        ProviderRoute::GeminiGenerateContent => None,
    }
}

/// The action a Gemini model path names.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum GeminiAction {
    /// `:generateContent`, a buffered response.
    Generate,
    /// `:streamGenerateContent`, a streamed response.
    Stream,
}

// Returns the model and action named by a Gemini `/v1beta/models/{model}:generateContent` or
// `:streamGenerateContent` path. The model must be a plain name: ASCII letters, digits, `-`, `.`, or
// `_`, and not `.` or `..`. This rejects separators, backslashes, percent-encoded characters, and
// dot segments, which URL normalization or an upstream could otherwise resolve outside the
// configured path prefix.
pub(super) fn gemini_model_and_action(path: &str) -> Option<(&str, GeminiAction)> {
    let path = path.split_once('?').map_or(path, |(path, _)| path);
    let rest = path.strip_prefix("/v1beta/models/")?;
    let (model, action) = match rest.strip_suffix(":streamGenerateContent") {
        Some(model) => (model, GeminiAction::Stream),
        None => (
            rest.strip_suffix(":generateContent")?,
            GeminiAction::Generate,
        ),
    };
    let plain_name = model
        .bytes()
        .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_'));
    (!model.is_empty() && model != "." && model != ".." && plain_name).then_some((model, action))
}

// Returns the model named by a Gemini model path, for either action.
pub(super) fn gemini_generate_content_model(path: &str) -> Option<&str> {
    gemini_model_and_action(path).map(|(model, _)| model)
}

// Returns the Gemini model and action named anywhere in a resolved upstream path, so a configured
// base path such as `/relay` does not hide them. The model segment keeps the same restrictions.
fn gemini_model_and_action_in_path(path: &str) -> Option<(&str, GeminiAction)> {
    let start = path.rfind("/v1beta/models/")?;
    gemini_model_and_action(&path[start..])
}

pub(super) fn gemini_generate_content_model_in_path(path: &str) -> Option<&str> {
    gemini_model_and_action_in_path(path).map(|(model, _)| model)
}

pub(super) fn gemini_action_in_path(path: &str) -> Option<GeminiAction> {
    gemini_model_and_action_in_path(path).map(|(_, action)| action)
}

pub(super) fn normalize_v1_path_for_base(base: &str, path_and_query: &str) -> String {
    match (base.ends_with("/v1"), path_and_query.starts_with("/v1/")) {
        (true, true) => path_and_query
            .strip_prefix("/v1")
            .expect("path was checked to start with /v1")
            .to_string(),
        (false, false) => format!("/v1{path_and_query}"),
        _ => path_and_query.to_string(),
    }
}

// Gives alignment adapters a chance to choose an agent-native upstream before default provider
// routing runs. Today this supports Codex ChatGPT auth; future harness fallbacks should stay in
// alignment rather than adding provider-shaped checks here. The one exception is rebasing the
// Codex ChatGPT backend onto `chatgpt_codex_base_url`, because only the gateway holds config.
pub(super) fn gateway_upstream_url_override(
    route: ProviderRoute,
    headers: &HeaderMap,
    path_and_query: &str,
    allow_environment_provider_auth: bool,
    config: &crate::configuration::GatewayConfig,
) -> Option<String> {
    // Explicit ChatGPT voice calls keep their separate backend. Keep the custom OpenAI endpoint
    // for other calls, even when the gateway cannot supply a replacement credential.
    if !path_and_query.starts_with("/backend-api/codex/realtime/calls")
        && config.openai_base_url.trim_end_matches('/') != "https://api.openai.com/v1"
    {
        return None;
    }
    gateway_upstream_url_override_with_openai_key_state(
        route,
        headers,
        path_and_query,
        has_openai_replacement_auth(
            route,
            allow_environment_provider_auth,
            if route.has_replacement(config) {
                Some("configured")
            } else {
                None
            },
        ),
    )
    .map(|url| {
        match (
            &config.chatgpt_codex_base_url,
            url.strip_prefix(alignment::codex::CHATGPT_CODEX_BASE_URL),
        ) {
            (Some(base), Some(path)) => format!("{}{path}", base.trim_end_matches('/')),
            _ => url,
        }
    })
}

// The upstream this request names for itself, composed with the request path.
//
// Separate from `gateway_upstream_url_override` because the two answer different questions: that
// one asks alignment which upstream a *harness* implies, from evidence the client did not choose
// (ChatGPT credential metadata); this one is the client stating a destination outright, which is only
// honored when it proved it is this invocation's own agent. Composition stays here so the OpenAI
// `/v1` normalization has one home.
// Composed by plain concatenation, deliberately *not* through `upstream_url_with_base`.
//
// That helper normalizes `/v1` for a *configured* base, where the operator may or may not have
// included it and Relay has to reconcile the two. A named base is not that: it is the endpoint
// the client would otherwise have called itself, and the path is the one its own SDK produced.
// Reconciling them changes the destination. Concretely, Relay registers its root as pi's base,
// so pi's OpenAI SDK sends `/chat/completions`; normalizing that against a base of
// `https://api.example.com` yields `https://api.example.com/v1/chat/completions`, while pi
// unredirected would have called `https://api.example.com/chat/completions`. Bases that already
// end in `/v1` hide the difference, which is why it survived a live run against one.
pub(super) fn client_named_upstream_url(
    route: ProviderRoute,
    headers: &HeaderMap,
    path_and_query: &str,
    invocation_authenticated: bool,
) -> crate::agents::pi::alignment::NamedUpstream {
    let _ = route;
    match crate::agents::pi::alignment::client_named_upstream_base(
        headers,
        invocation_authenticated,
    ) {
        crate::agents::pi::alignment::NamedUpstream::Named(base) => {
            log_named_upstream(&base);
            crate::agents::pi::alignment::NamedUpstream::Named(format!(
                "{}{path_and_query}",
                base.trim_end_matches('/')
            ))
        }
        crate::agents::pi::alignment::NamedUpstream::Rejected(reason) => {
            log::warn!(
                target: "nemo_relay.gateway",
                event = "named_upstream_rejected",
                reason = reason;
                "Rejected a client-named upstream"
            );
            crate::agents::pi::alignment::NamedUpstream::Rejected(reason)
        }
        other => other,
    }
}

/// Records each distinct origin a caller sends traffic to, once per process, so an operator can
/// audit where named upstreams went without a log line on every model call.
///
/// The set is bounded so a caller cycling through fresh hostnames cannot grow it without limit;
/// past the bound, new origins are logged on every use instead of being remembered.
fn log_named_upstream(base: &str) {
    const MAX_REMEMBERED: usize = 1024;
    static SEEN: std::sync::Mutex<Option<std::collections::HashSet<String>>> =
        std::sync::Mutex::new(None);
    let Ok(origin) = reqwest::Url::parse(base).map(|url| url.origin().ascii_serialization()) else {
        return;
    };
    let first = {
        let mut seen = SEEN
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let seen = seen.get_or_insert_default();
        !seen.contains(&origin) && (seen.len() >= MAX_REMEMBERED || seen.insert(origin.clone()))
    };
    if first {
        log::info!(
            target: "nemo_relay.gateway",
            event = "named_upstream_used",
            origin = origin.as_str();
            "Forwarding to a client-named upstream"
        );
    }
}

pub(super) fn gateway_upstream_url_override_with_openai_key_state(
    route: ProviderRoute,
    headers: &HeaderMap,
    path_and_query: &str,
    has_openai_replacement_key: bool,
) -> Option<String> {
    // An explicit Codex backend call URL preserves ChatGPT's request format and credentials.
    let has_openai_replacement_key = has_openai_replacement_key
        && !path_and_query.starts_with("/backend-api/codex/realtime/calls");
    let path_and_query = if path_and_query.starts_with("/backend-api/codex/") {
        path_and_query.to_owned()
    } else {
        route.canonical_path_and_query(path_and_query)
    };
    alignment::gateway_upstream_url_override(
        headers,
        route.alignment_route(),
        &path_and_query,
        has_openai_replacement_key,
    )
}

// Managed routes and model discovery replace agent-native auth when Relay holds a key.
// Other unmanaged routes cannot spend Relay credentials and strip ChatGPT auth before using
// a custom OpenAI base, even without a replacement key.
pub(super) fn strip_replaceable_agent_auth_headers(
    headers: &HeaderMap,
    route: ProviderRoute,
    path: &str,
    allow_environment_provider_auth: bool,
    config: &crate::configuration::GatewayConfig,
) -> HeaderMap {
    if !route.allows_relay_auth()
        && config.openai_base_url.trim_end_matches('/') != "https://api.openai.com/v1"
        && !path.starts_with("/backend-api/codex/realtime/calls")
    {
        return alignment::codex::strip_chatgpt_auth(headers);
    }
    strip_replaceable_agent_auth_headers_with_openai_key_state(
        headers,
        route,
        has_openai_replacement_auth(
            route,
            allow_environment_provider_auth,
            if route.has_replacement(config) {
                Some("configured")
            } else {
                None
            },
        ),
    )
}

pub(super) fn strip_replaceable_agent_auth_headers_with_openai_key_state(
    headers: &HeaderMap,
    route: ProviderRoute,
    has_openai_replacement_key: bool,
) -> HeaderMap {
    alignment::gateway_forward_headers(headers, route.alignment_route(), has_openai_replacement_key)
}

fn has_openai_replacement_auth(
    route: ProviderRoute,
    allow_environment_provider_auth: bool,
    configured_auth_header: Option<&str>,
) -> bool {
    allow_environment_provider_auth
        && route.allows_relay_auth()
        && matches!(
            route,
            ProviderRoute::OpenAiResponses
                | ProviderRoute::OpenAiChatCompletions
                | ProviderRoute::OpenAiResponsesCompact
                | ProviderRoute::OpenAiRealtime
                | ProviderRoute::OpenAiRealtimeCalls
                | ProviderRoute::OpenAiLive
                | ProviderRoute::OpenAiImagesGenerations
                | ProviderRoute::OpenAiImagesEdits
                | ProviderRoute::OpenAiMemoriesSummarize
                | ProviderRoute::OpenAiStandaloneSearch
                | ProviderRoute::OpenAiModels
        )
        && (configured_auth_header.is_some()
            || std::env::var("OPENAI_API_KEY")
                .ok()
                .is_some_and(|key| !key.trim().is_empty()))
}

// Delegates provider-specific session fallbacks to `alignment` so request construction stays
// generic and each coding-agent quirk has one documented adapter.
pub(super) fn gateway_session_id(
    headers: &HeaderMap,
    body: &Value,
    route: ProviderRoute,
) -> Option<String> {
    alignment::gateway_session_id(headers, body, route.alignment_route())
}

pub(super) fn gateway_subagent_id(
    headers: &HeaderMap,
    body: &Value,
    route: ProviderRoute,
) -> Option<String> {
    alignment::gateway_subagent_id(headers, body, route.alignment_route())
}

// Keeps the gateway-facing helper local for tests while the generic extraction pattern lives in
// `alignment`.
pub(super) fn gateway_identifier(
    headers: &HeaderMap,
    body: &Value,
    header_name: &'static str,
    body_paths: &[&[&str]],
) -> Option<String> {
    alignment::gateway_identifier(headers, body, header_name, body_paths)
}

// Copies only non-sensitive, forwardable request headers into LLM request metadata. This preserves
// correlation headers while excluding credentials and hop-by-hop transport details.
