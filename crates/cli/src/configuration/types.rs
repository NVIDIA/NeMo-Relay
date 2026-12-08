// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Resolved runtime configuration model.

use std::future::Future;
use std::net::SocketAddr;
use std::path::PathBuf;
use std::time::Duration;

use axum::http::HeaderMap;
use nemo_relay_logging::LoggingConfig;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};
use strum::{Display, IntoStaticStr};

use crate::events::AgentKind;
use crate::plugins::policy::{DynamicPluginHostPolicy, WorkerPathPolicy};

use super::{
    DEFAULT_MAX_HOOK_PAYLOAD_BYTES, DEFAULT_MAX_PASSTHROUGH_BODY_BYTES, header_json, header_string,
};

#[derive(Debug, Clone)]
pub(crate) struct LaunchedAgent {
    pub(crate) kind: AgentKind,
    pub(crate) version: String,
}

#[derive(Debug, Clone)]
pub(crate) struct GatewayConfig {
    pub(crate) bind: SocketAddr,
    /// Explicit system settings cannot be replaced by environment or command-line overrides.
    pub(crate) system_settings: std::collections::BTreeSet<String>,
    pub(crate) openai_base_url: String,
    pub(crate) insecure_http_model_hosts: super::HttpModelHosts,
    pub(crate) openai_auth_header: Option<String>,
    pub(crate) openai_api_key: Option<String>,
    pub(crate) openai_api_key_helper: Option<crate::upstream_auth::ApiKeyHelper>,
    pub(crate) openai_oidc: Option<crate::oidc::OidcSource>,
    /// An environment URL override removed the file's OIDC configuration.
    pub(crate) openai_oidc_ignored: bool,
    pub(crate) anthropic_base_url: String,
    pub(crate) anthropic_auth_header: Option<String>,
    pub(crate) anthropic_api_key: Option<String>,
    pub(crate) anthropic_api_key_helper: Option<crate::upstream_auth::ApiKeyHelper>,
    pub(crate) anthropic_oidc: Option<crate::oidc::OidcSource>,
    /// An environment URL override removed the file's OIDC configuration.
    pub(crate) anthropic_oidc_ignored: bool,
    pub(crate) gemini_base_url: String,
    /// Replaces the ChatGPT backend for Codex requests that carry ChatGPT auth and have no
    /// replacement OpenAI credential. The caller's ChatGPT credential is forwarded to this endpoint.
    pub(crate) chatgpt_codex_base_url: Option<String>,
    /// Provider response wait in seconds; zero leaves cancellation to the caller.
    pub(crate) response_timeout_secs: u64,
    pub(crate) metadata: Option<Value>,
    /// Runtime-only identity from the launched executable's version probe.
    pub(crate) launched_agent: Option<LaunchedAgent>,
    pub(crate) plugin_config: Option<Value>,
    pub(crate) max_hook_payload_bytes: usize,
    pub(crate) max_passthrough_body_bytes: usize,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct DaemonConfig {
    pub(crate) gateway: GatewayConfig,
    /// Route retention after its last MCP session leaves; zero disables retention.
    pub(crate) worker_idle_timeout_secs: u64,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct SessionConfig {
    pub(crate) metadata: Option<Value>,
    pub(crate) launched_agent: Option<LaunchedAgent>,
    pub(crate) plugin_config: Option<Value>,
    pub(crate) profile: Option<String>,
    pub(crate) gateway_mode: Option<String>,
    /// W3C trace context a hook request inherited from the process that launched the agent.
    pub(crate) launcher_trace_context: Option<LauncherTraceContext>,
}

/// Unvalidated W3C `traceparent` and `tracestate` values carried by a hook request.
///
/// Sessions validate the pair when they open their scope stack, so invalid values fall back to a
/// new trace instead of rejecting the hook.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct LauncherTraceContext {
    pub(crate) traceparent: String,
    pub(crate) tracestate: Option<String>,
}

impl GatewayConfig {
    pub(crate) fn system_provider_credentials(&self, anthropic: bool) -> bool {
        let provider = if anthropic { "anthropic" } else { "openai" };
        ["api_key", "auth_header", "api_key_helper", "oidc"]
            .iter()
            .any(|field| {
                let root = format!("upstream.{provider}_{field}");
                self.system_settings
                    .iter()
                    .any(|key| key == &root || key.starts_with(&format!("{root}.")))
            })
    }

    pub(crate) fn accepts_override(&self, key: &str) -> bool {
        !self.system_settings.contains(key)
            && match key {
                "upstream.openai_base_url" => !self.system_provider_credentials(false),
                "upstream.anthropic_base_url" => !self.system_provider_credentials(true),
                _ => true,
            }
    }

    pub(crate) fn accepts_environment_header(&self, anthropic: bool) -> bool {
        let owned = if anthropic {
            self.anthropic_api_key_helper.is_some() || self.anthropic_oidc.is_some()
        } else {
            self.openai_api_key_helper.is_some() || self.openai_oidc.is_some()
        };
        !owned
            && !self.system_provider_credentials(anthropic)
            && self.environment_destination_matches(anthropic)
    }

    pub(crate) fn environment_destination_matches(&self, anthropic: bool) -> bool {
        let (variable, url) = if anthropic {
            ("NEMO_RELAY_ANTHROPIC_BASE_URL", &self.anthropic_base_url)
        } else {
            ("NEMO_RELAY_OPENAI_BASE_URL", &self.openai_base_url)
        };
        match std::env::var(variable) {
            Ok(selected) => selected.trim() == url,
            Err(std::env::VarError::NotPresent) => true,
            Err(std::env::VarError::NotUnicode(_)) => false,
        }
    }

    pub(crate) fn response_timeout(&self) -> Option<Duration> {
        (self.response_timeout_secs > 0).then(|| Duration::from_secs(self.response_timeout_secs))
    }

    pub(crate) async fn wait_for_response<F: Future>(
        &self,
        response: F,
    ) -> Result<F::Output, tokio::time::error::Elapsed> {
        match self.response_timeout() {
            Some(timeout) => tokio::time::timeout(timeout, response).await,
            None => Ok(response.await),
        }
    }

    pub(crate) fn session_config_from_headers(&self, headers: &HeaderMap) -> SessionConfig {
        let metadata =
            header_json(headers, "x-nemo-relay-session-metadata").or_else(|| self.metadata.clone());
        let plugin_config = header_json(headers, "x-nemo-relay-plugin-config")
            .or_else(|| self.plugin_config.clone());
        let profile = header_string(headers, "x-nemo-relay-config-profile");
        let gateway_mode = header_string(headers, "x-nemo-relay-gateway-mode");
        SessionConfig {
            metadata,
            launched_agent: self.launched_agent.clone(),
            plugin_config,
            profile,
            gateway_mode,
            launcher_trace_context: None,
        }
    }

    /// Resolves session configuration for a hook request.
    ///
    /// Hook forwarders run in the coding agent's environment, so their `traceparent` and
    /// `tracestate` headers identify the process that launched the agent. Provider requests carry
    /// per-request agent context instead and must not parent a whole session.
    pub(crate) fn hook_session_config_from_headers(&self, headers: &HeaderMap) -> SessionConfig {
        let mut config = self.session_config_from_headers(headers);
        config.launcher_trace_context = header_string(headers, crate::hooks::TRACEPARENT_HEADER)
            .map(|traceparent| LauncherTraceContext {
                traceparent,
                tracestate: header_string(headers, crate::hooks::TRACESTATE_HEADER),
            });
        config
    }
}

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OpenShellMiddlewareConfig {
    pub(crate) http_request: Option<OpenShellRequestCheck>,
    pub(crate) http_response: Option<String>,
    pub(crate) websocket: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub(crate) enum OpenShellRequestCheck {
    Traffic(String),
    Legacy(OpenShellLegacyRequestCheck),
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(crate) struct OpenShellLegacyRequestCheck {
    pub(crate) legacy_intercept: String,
    pub(crate) input: OpenShellLegacyInput,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(crate) enum OpenShellLegacyInput {
    Decoded,
    ProviderJson,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct ResolvedConfig {
    pub(crate) openshell_middleware: OpenShellMiddlewareConfig,
    pub(crate) daemon_worker_idle_timeout_secs: u64,
    pub(crate) diagnostics: super::RuntimeDiagnosticsConfig,
    pub(crate) gateway: GatewayConfig,
    pub(crate) agents: AgentConfigs,
    pub(crate) logging: LoggingConfig,
    pub(crate) unknown_config_keys: Vec<String>,
    pub(crate) dynamic_plugins: Vec<ResolvedDynamicPluginConfig>,
    pub(crate) dynamic_plugin_policy: DynamicPluginHostPolicy,
    pub(crate) worker_paths: WorkerPathPolicy,
    pub(crate) bootstrap_fingerprint: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ResolvedDynamicPluginConfig {
    pub(crate) plugin_id: String,
    pub(crate) manifest_ref: String,
    pub(crate) config: Map<String, Value>,
    pub(crate) has_explicit_config: bool,
    pub(crate) source: PathBuf,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Display, IntoStaticStr)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub(crate) enum DynamicPluginHostConfigStatus {
    Absent,
    Present,
}

impl ResolvedDynamicPluginConfig {
    pub(crate) fn host_config_status(&self) -> DynamicPluginHostConfigStatus {
        if self.has_explicit_config {
            DynamicPluginHostConfigStatus::Present
        } else {
            DynamicPluginHostConfigStatus::Absent
        }
    }
}

#[derive(Debug, Clone, Default)]
pub(crate) struct AgentConfigs {
    pub(crate) claude: AgentCommandConfig,
    pub(crate) codex: AgentCommandConfig,
    pub(crate) pi: AgentCommandConfig,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct AgentCommandConfig {
    pub(crate) command: Option<String>,
}

impl Default for GatewayConfig {
    fn default() -> Self {
        Self {
            system_settings: Default::default(),
            bind: "127.0.0.1:4040"
                .parse()
                .expect("valid default bind address"),
            openai_base_url: "https://api.openai.com/v1".into(),
            insecure_http_model_hosts: super::HttpModelHosts::default(),
            openai_auth_header: None,
            openai_api_key: None,
            openai_api_key_helper: None,
            openai_oidc: None,
            openai_oidc_ignored: false,
            anthropic_base_url: "https://api.anthropic.com".into(),
            anthropic_auth_header: None,
            anthropic_api_key: None,
            anthropic_api_key_helper: None,
            anthropic_oidc: None,
            anthropic_oidc_ignored: false,
            gemini_base_url: "https://generativelanguage.googleapis.com".into(),
            chatgpt_codex_base_url: None,
            response_timeout_secs: 0,
            metadata: None,
            launched_agent: None,
            plugin_config: None,
            max_hook_payload_bytes: DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
            max_passthrough_body_bytes: DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        }
    }
}
