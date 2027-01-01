// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Stable public route classification shared by daemon pass-through and workers.

use crate::configuration::GatewayConfig;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum PublicRoute {
    Hook(HookRoute),
    Provider(ProviderRoute),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HookRoute {
    Codex,
    Claude,
    Pi,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProviderRoute {
    OpenAi,
    Anthropic,
    Gemini,
}

impl PublicRoute {
    pub(crate) fn from_request(path: &str, headers: &axum::http::HeaderMap) -> Option<Self> {
        if crate::gateway::is_anthropic_models_request(path, headers) {
            Some(Self::Provider(ProviderRoute::Anthropic))
        } else {
            Self::from_path(path)
        }
    }

    pub(crate) fn from_path(path: &str) -> Option<Self> {
        match path {
            "/hooks/codex" => Some(Self::Hook(HookRoute::Codex)),
            "/hooks/claude-code" => Some(Self::Hook(HookRoute::Claude)),
            "/hooks/pi" => Some(Self::Hook(HookRoute::Pi)),
            "/responses"
            | "/chat/completions"
            | "/models"
            | "/v1/responses"
            | "/backend-api/codex/responses"
            | "/v1/chat/completions"
            | "/responses/compact"
            | "/v1/responses/compact"
            | "/backend-api/codex/responses/compact"
            | "/realtime/calls"
            | "/v1/realtime/calls"
            | "/backend-api/codex/realtime/calls"
            | "/realtime"
            | "/v1/realtime"
            | "/live"
            | "/v1/live"
            | "/live/sessions"
            | "/v1/live/sessions"
            | "/v1/images/generations"
            | "/images/edits"
            | "/v1/images/edits"
            | "/memories/trace_summarize"
            | "/v1/memories/trace_summarize"
            | "/alpha/search"
            | "/v1/alpha/search"
            | "/v1/models" => Some(Self::Provider(ProviderRoute::OpenAi)),
            "/v1/messages" | "/v1/messages/count_tokens" => {
                Some(Self::Provider(ProviderRoute::Anthropic))
            }
            path if crate::gateway::websocket::live_sideband_path(path) => {
                Some(Self::Provider(ProviderRoute::OpenAi))
            }
            // Both Gemini actions, through the gateway's strict model and action parser.
            path if crate::gateway::is_gemini_generate_content_path(path) => {
                Some(Self::Provider(ProviderRoute::Gemini))
            }
            _ => None,
        }
    }
}

impl HookRoute {
    pub(crate) const fn pass_through_body(self) -> &'static [u8] {
        match self {
            Self::Codex | Self::Pi => b"{}",
            Self::Claude => br#"{"continue":true}"#,
        }
    }
}

impl ProviderRoute {
    pub(crate) const fn as_str(self) -> &'static str {
        match self {
            Self::OpenAi => "openai",
            Self::Anthropic => "anthropic",
            Self::Gemini => "gemini",
        }
    }

    pub(crate) fn upstream_url(self, config: &GatewayConfig, path_and_query: &str) -> String {
        let base = match self {
            Self::OpenAi => config.openai_base_url.as_str(),
            Self::Anthropic => config.anthropic_base_url.as_str(),
            Self::Gemini => config.gemini_base_url.as_str(),
        }
        .trim_end_matches('/');
        let path = match self {
            Self::OpenAi => canonical_openai_path(path_and_query),
            Self::Anthropic | Self::Gemini => path_and_query.to_owned(),
        };
        // Gemini paths carry their own `/v1beta` version, so they are not normalized to `/v1`.
        let path = if self == Self::Gemini {
            path
        } else {
            normalize_v1_path(base, &path)
        };
        format!("{base}{path}")
    }
}

fn canonical_openai_path(path_and_query: &str) -> String {
    path_and_query
        .strip_prefix("/backend-api/codex/responses")
        .map_or_else(
            || path_and_query.to_owned(),
            |suffix| format!("/responses{suffix}"),
        )
}

fn normalize_v1_path(base: &str, path_and_query: &str) -> String {
    match (base.ends_with("/v1"), path_and_query.starts_with("/v1/")) {
        (true, true) => path_and_query
            .strip_prefix("/v1")
            .expect("prefix was checked")
            .to_owned(),
        (false, false) => format!("/v1{path_and_query}"),
        _ => path_and_query.to_owned(),
    }
}

#[cfg(test)]
#[path = "../../../tests/coverage/daemon/routes_tests.rs"]
mod tests;

// Chooses credentials for a provider request on every broker and worker path. Gemini forwards only
// the caller's `x-goog-api-key`: unrelated credential headers are removed, and Relay never adds
// configured or environment credentials or runs a credential helper or OIDC for it. The remote HTTP
// credential stripping in `apply_for_destination` still applies.
pub(crate) async fn apply_provider_credentials(
    headers: &mut axum::http::HeaderMap,
    destination: &str,
    route: ProviderRoute,
    allow_configured_auth: bool,
    config: &GatewayConfig,
) -> Result<(), crate::error::CliError> {
    let gemini = route == ProviderRoute::Gemini;
    if gemini {
        apply_gemini_header_policy(headers);
    }
    crate::upstream_auth::apply_for_destination(
        headers,
        destination,
        route == ProviderRoute::Anthropic,
        allow_configured_auth && !gemini,
        config,
    )
    .await
}

// Whether a credential helper or OIDC would mint a credential for this route. Never for Gemini.
pub(crate) fn mints_provider_credential(config: &GatewayConfig, route: ProviderRoute) -> bool {
    route != ProviderRoute::Gemini
        && crate::upstream_auth::mints_credential(config, route == ProviderRoute::Anthropic)
}

// The daemon does not support client-named upstreams for Gemini, so such a request is rejected.
pub(crate) fn gemini_named_upstream_error(
    route: ProviderRoute,
    headers: &axum::http::HeaderMap,
) -> Option<crate::error::CliError> {
    (route == ProviderRoute::Gemini
        && headers.contains_key(crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER))
    .then(|| {
        crate::error::CliError::InvalidPayload(
            "client-named upstreams are not supported for Gemini requests".into(),
        )
    })
}

// The Gemini header policy: among credentials, only the caller's `x-goog-api-key` is kept. Other
// provider credentials, cookies, the Relay client token, and the Codex client proof are removed. The broker applies it
// before either hop, the worker before recording, and the provider hop again before sending.
pub(crate) fn apply_gemini_header_policy(headers: &mut axum::http::HeaderMap) {
    crate::provider_auth::retain_only_gemini_credential(headers);
    headers.remove(axum::http::header::COOKIE);
    headers.remove(super::control::CLIENT_TOKEN_HEADER);
    // The Codex client proof that `consume_codex_client_proof` recognizes, in every value.
    let project = crate::provider_auth::CODEX_CLIENT_PROOF_HEADER;
    let prefix = crate::provider_auth::CODEX_CLIENT_PROOF_PREFIX.as_bytes();
    let kept: Vec<_> = headers
        .get_all(project)
        .iter()
        .filter(|value| !value.as_bytes().starts_with(prefix))
        .cloned()
        .collect();
    headers.remove(project);
    for value in kept {
        headers.append(project, value);
    }
}

// Request trailers follow the broker's full private-field and proxy-credential rules as well as the
// Gemini credential policy: every `x-nemo-relay-*` field, including the transparent proxy token, and
// `proxy-authorization` are removed.
pub(crate) fn apply_gemini_trailer_policy(trailers: &mut axum::http::HeaderMap) {
    apply_gemini_header_policy(trailers);
    strip_relay_response_headers(trailers);
    trailers.remove(axum::http::header::PROXY_AUTHORIZATION);
}

// Only Relay sets its own control headers. A provider response must not carry any `x-nemo-relay-*`
// header, which the broker could otherwise read, for example as a worker route failure.
pub(crate) fn strip_relay_response_headers(headers: &mut axum::http::HeaderMap) {
    let names: Vec<_> = headers
        .keys()
        .filter(|name| name.as_str().starts_with("x-nemo-relay-"))
        .cloned()
        .collect();
    for name in names {
        headers.remove(name);
    }
}
