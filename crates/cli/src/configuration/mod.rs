// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod http_model_hosts;
pub(crate) mod inspection;
mod logging;
mod presets;
mod runtime_diagnostics;
pub(crate) use runtime_diagnostics::{
    PreparedConfig, RuntimeDiagnosticsConfig, apply_system_diagnostics,
};
mod types;

pub(crate) use http_model_hosts::{HttpModelHosts, remote_http};
pub(crate) use presets::upstream_table_paths;
pub(crate) use types::*;

use crate::runtime_diagnostics::{self as diag, Operation};
use nemo_relay_diagnostics::CliFailureCode;

use std::collections::{BTreeMap, HashMap, HashSet};
use std::env;
use std::fs::{self, OpenOptions};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Component, Path, PathBuf};
use std::thread;
use std::time::{Duration, Instant};

use axum::http::{HeaderMap, HeaderValue};
use nemo_relay_logging::LoggingConfig;
use ring::rand::{SecureRandom, SystemRandom};
use ring::{digest, hmac};
use serde::Deserialize;
use serde_json::{Map, Value};
use {
    nemo_relay_plugin_host::PluginError, nemo_relay_plugin_host::deduplicate_plugin_config_paths,
    nemo_relay_plugin_host::merge_plugin_config_documents,
};
use {
    nemo_relay_plugin_host::dynamic::DYNAMIC_PLUGIN_MANIFEST_FILENAME,
    nemo_relay_plugin_host::dynamic::DynamicPluginManifest,
    nemo_relay_plugin_host::dynamic::DynamicPluginManifestLoad,
};

use crate::error::CliError;
use crate::filesystem::{LockAttempt, try_lock_exclusive, try_lock_shared};
#[cfg(test)]
use crate::plugins::lifecycle::active_dynamic_plugin_components;
use crate::plugins::lifecycle::{
    ActiveDynamicPluginComponent, active_dynamic_plugin_components_for_identity,
    dynamic_plugin_runtime_closure_digest, enforce_required_dynamic_plugin_startup,
};
use crate::plugins::policy::DynamicPluginHostPolicy;
use crate::process::RunOverrides;
use crate::server::GatewayOverrides;

pub(crate) const BOOTSTRAP_FINGERPRINT_ENV: &str = "NEMO_RELAY_BOOTSTRAP_FINGERPRINT";
pub(crate) const PLUGIN_IDLE_TIMEOUT_ENV: &str = "NEMO_RELAY_PLUGIN_IDLE_TIMEOUT_SECS";
pub(crate) const PLUGIN_HEARTBEAT_INTERVAL_ENV: &str = "NEMO_RELAY_PLUGIN_HEARTBEAT_INTERVAL_SECS";
pub(crate) const RELAY_PLUGIN_ID: &str = "nemo-relay-plugin@nemo-relay-local";
pub(crate) const RELAY_SOURCE_PLUGIN_ID: &str = "nemo-relay-plugin@nemo-relay";
pub(crate) const DEFAULT_MAX_HOOK_PAYLOAD_BYTES: usize = 20 * 1024 * 1024;
pub(crate) const DEFAULT_MAX_PASSTHROUGH_BODY_BYTES: usize = 100 * 1024 * 1024;
pub(crate) const GATEWAY_URL_ENV: &str = "NEMO_RELAY_GATEWAY_URL";
pub(crate) const TRANSPARENT_RUN_ENV: &str = "NEMO_RELAY_TRANSPARENT_RUN";

#[cfg(feature = "__skip-implicit-config")]
const TEST_SKIP_IMPLICIT_CONFIG_ENV: &str = "NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG";

// TOML file shape grouped by user intent. Sections map 1:1 onto fields already present on
// `GatewayConfig` / `AgentConfigs`; plugin configuration lives in `plugins.toml`.
#[derive(Debug, Clone, Default, Deserialize)]
struct FileConfig {
    daemon: Option<FileDaemonConfig>,
    gateway: Option<FileGatewayConfig>,
    upstream: Option<FileUpstreamConfig>,
    agents: Option<FileAgentsConfig>,
    logging: Option<logging::FileLoggingConfig>,
    diagnostics: Option<RuntimeDiagnosticsConfig>,
    #[serde(flatten)]
    unknown: BTreeMap<String, toml::Value>,
}

impl FileConfig {
    /// Unknown root keys and dotted names of unknown daemon, gateway, upstream, and agent keys.
    fn unknown_keys(&self) -> Vec<String> {
        let mut keys: Vec<String> = self
            .unknown
            .keys()
            .map(|key| inspection::key_component(key))
            .collect();
        let mut collect = |section: &str, unknown: &BTreeMap<String, toml::Value>| {
            keys.extend(
                unknown
                    .keys()
                    .map(|key| format!("{section}.{}", inspection::key_component(key))),
            );
        };
        if let Some(gateway) = &self.gateway {
            collect("gateway", &gateway.unknown);
        }
        if let Some(daemon) = &self.daemon {
            collect("daemon", &daemon.unknown);
        }
        if let Some(upstream) = &self.upstream {
            collect("upstream", &upstream.unknown);
        }
        if let Some(agents) = &self.agents {
            collect("agents", &agents.unknown);
            for (name, agent) in [
                ("claude", &agents.claude),
                ("codex", &agents.codex),
                ("pi", &agents.pi),
            ] {
                if let Some(agent) = agent {
                    collect(&format!("agents.{name}"), &agent.unknown);
                }
            }
        }
        keys
    }
}

// Configuration is fail-open: unknown keys in these sections are collected in `unknown` and
// reported as warnings instead of rejecting the file.
#[derive(Debug, Clone, Default, Deserialize)]
struct FileDaemonConfig {
    worker_idle_timeout_secs: Option<u64>,
    // Daemon logging is resolved and validated through its existing independent path.
    #[serde(rename = "logging")]
    _logging: Option<toml::Value>,
    // The daemon diagnostics collector has its own startup configuration path.
    #[serde(rename = "diagnostics")]
    _diagnostics: Option<toml::Value>,
    #[serde(flatten)]
    unknown: BTreeMap<String, toml::Value>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct FileGatewayConfig {
    max_hook_payload_bytes: Option<usize>,
    max_passthrough_body_bytes: Option<usize>,
    #[serde(flatten)]
    unknown: BTreeMap<String, toml::Value>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct FileUpstreamConfig {
    insecure_http_model_hosts: Option<Vec<String>>,
    response_timeout_secs: Option<u64>,
    openai_base_url: Option<String>,
    openai_auth_header: Option<String>,
    openai_api_key: Option<String>,
    openai_api_key_helper: Option<crate::upstream_auth::ApiKeyHelper>,
    openai_oidc: Option<crate::oidc::OidcSource>,
    anthropic_base_url: Option<String>,
    gemini_base_url: Option<String>,
    anthropic_auth_header: Option<String>,
    anthropic_api_key: Option<String>,
    anthropic_api_key_helper: Option<crate::upstream_auth::ApiKeyHelper>,
    anthropic_oidc: Option<crate::oidc::OidcSource>,
    chatgpt_codex_base_url: Option<String>,
    #[serde(flatten)]
    unknown: BTreeMap<String, toml::Value>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct FileAgentsConfig {
    // Keys match the agent's CLI invocation name (`claude`, `codex`) — the
    // word the user types at the shell — not the product name ("Claude Code") or the internal
    // `CodingAgent` enum kebab spelling. Same convention as the bare-agent shortcut in Phase 2.
    claude: Option<FileAgentCommandConfig>,
    codex: Option<FileAgentCommandConfig>,
    pi: Option<FileAgentCommandConfig>,
    #[serde(flatten)]
    unknown: BTreeMap<String, toml::Value>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct FileAgentCommandConfig {
    command: Option<String>,
    #[serde(flatten)]
    unknown: BTreeMap<String, toml::Value>,
}

/// Resolves server-mode configuration from shared config files plus server CLI/environment overrides.
///
/// File discovery and merge behavior live in `load_shared_config`; this function only applies the
/// server-facing command-line layer so launcher-only settings cannot leak into daemon mode.
pub(crate) fn resolve_server_config(args: &GatewayOverrides) -> Result<ResolvedConfig, CliError> {
    let result = resolve_server_config_inner(args);
    diag::result(
        Operation::Configuration,
        CliFailureCode::Configuration,
        None,
        &result,
    );
    result
}

fn resolve_server_config_inner(args: &GatewayOverrides) -> Result<ResolvedConfig, CliError> {
    let mut resolved = load_shared_config_prepared(
        args.config.as_ref(),
        args.plugin_config_path.as_ref(),
        args.prepared.as_deref(),
    )?;
    apply_server_overrides(&mut resolved.gateway, args)?;
    let explicit_plugin_config =
        explicit_plugin_config_path(args.config.as_ref(), args.plugin_config_path.as_ref());
    enforce_required_dynamic_plugin_startup(explicit_plugin_config.as_ref(), &resolved)?;
    log::info!(
        target: "nemo_relay.configuration",
        event = "configuration_resolved",
        mode = "server",
        dynamic_plugin_count = resolved.dynamic_plugins.len();
        "Runtime configuration resolved"
    );
    crate::upstream_auth::warn_ignored_environment(&resolved.gateway);
    Ok(resolved)
}

/// Loads routing settings for the daemon without reading plugin files.
/// Gateways and daemon workers check the plugins they run.
pub(crate) fn resolve_daemon_config(args: &GatewayOverrides) -> Result<DaemonConfig, CliError> {
    let explicit = args.config.as_ref();
    let paths = config_paths(explicit)
        .into_iter()
        .map(|path| {
            let required = explicit == Some(&path);
            (path, required)
        })
        .collect();
    let mut resolved = match args
        .prepared
        .as_deref()
        .and_then(PreparedConfig::take_document)
    {
        Some(document) => finish_shared_config(document, Vec::new(), apply_env_config)?,
        None => load_config_from_paths(paths, Vec::new(), apply_env_config)?,
    };
    apply_server_overrides(&mut resolved.gateway, args)?;
    log::info!(
        target: "nemo_relay.configuration",
        event = "configuration_resolved",
        mode = "daemon";
        "Daemon configuration resolved"
    );
    Ok(DaemonConfig {
        gateway: resolved.gateway,
        worker_idle_timeout_secs: resolved.daemon_worker_idle_timeout_secs,
    })
}

/// Layered configuration for a daemon-managed, machine-user worker.
///
/// System configuration retains precedence over the user's configuration. `plugin_config_path`
/// selects the user layer for dynamic plugin lifecycle loading; the system layer still applies.
#[derive(Debug, Clone)]
pub(crate) struct ManagedWorkerConfig {
    pub(crate) resolved: ResolvedConfig,
    pub(crate) plugin_config_path: PathBuf,
}

/// Resolves daemon-worker configuration from user and system layers.
pub(crate) fn resolve_managed_worker_config(
    prepared: Option<&PreparedConfig>,
) -> Result<ManagedWorkerConfig, CliError> {
    let system_directory = system_config_dir();
    resolve_managed_worker_config_from_paths(
        system_directory.join("config.toml"),
        system_directory.join(PLUGINS_TOML),
        prepared,
    )
}

fn resolve_managed_worker_config_from_paths(
    config_path: PathBuf,
    plugin_config_path: PathBuf,
    prepared: Option<&PreparedConfig>,
) -> Result<ManagedWorkerConfig, CliError> {
    let mut config_paths = Vec::new();
    if let Some(user_path) = user_config_path() {
        config_paths.push((user_path, false));
    }
    config_paths.push((config_path, false));
    let mut plugin_paths = Vec::new();
    let selected_plugin_path = user_plugin_config_path().unwrap_or(plugin_config_path.clone());
    if selected_plugin_path != plugin_config_path {
        plugin_paths.push(selected_plugin_path.clone());
    }
    plugin_paths.push(plugin_config_path);
    let plugin_config_path = selected_plugin_path;
    let resolved = match prepared.and_then(PreparedConfig::take_document) {
        Some(document) => {
            finish_shared_config(document, plugin_paths, apply_managed_worker_env_config)?
        }
        None => {
            load_config_from_paths(config_paths, plugin_paths, apply_managed_worker_env_config)?
        }
    };
    enforce_required_dynamic_plugin_startup(Some(&plugin_config_path), &resolved)?;
    log::info!(
        target: "nemo_relay.configuration",
        event = "configuration_resolved",
        mode = "managed_worker",
        dynamic_plugin_count = resolved.dynamic_plugins.len();
        "Managed worker configuration resolved"
    );
    crate::upstream_auth::warn_ignored_environment(&resolved.gateway);
    Ok(ManagedWorkerConfig {
        resolved,
        plugin_config_path,
    })
}

/// Resolves only operational logging from the normal config discovery scope.
///
/// This intentionally avoids plugin discovery and activation so logging can be initialized before
/// operational command dispatch. Missing `[logging]` configuration resolves to built-in defaults.
pub(crate) fn resolve_logging_config(explicit: Option<&Path>) -> Result<LoggingConfig, CliError> {
    resolve_logging_config_section(explicit, &["logging"])
}

/// Resolves operational logging for the primary daemon from `[daemon.logging]` only.
///
/// Daemon logging shares configuration discovery and precedence with the rest of daemon
/// configuration, but deliberately never inherits the user-space `[logging]` section.
pub(crate) fn resolve_daemon_logging_config(
    explicit: Option<&Path>,
) -> Result<LoggingConfig, CliError> {
    resolve_logging_config_section(explicit, &["daemon", "logging"])
}

fn resolve_logging_config_section(
    explicit: Option<&Path>,
    section: &[&str],
) -> Result<LoggingConfig, CliError> {
    let explicit = explicit.map(Path::to_path_buf);
    let paths = config_paths(explicit.as_ref())
        .into_iter()
        .map(|path| {
            let required = explicit.as_ref() == Some(&path);
            (path, required)
        })
        .collect();
    let merged = read_shared_documents_for_startup(paths, false)?.merged;

    resolve_logging_from_document(&merged, section)
}

pub(crate) fn resolve_logging_from_document(
    document: &toml::Value,
    section: &[&str],
) -> Result<LoggingConfig, CliError> {
    let Some(logging) = toml_value_at_path(document, section).cloned() else {
        return Ok(LoggingConfig::default());
    };
    let mut document = toml::map::Map::new();
    document.insert("logging".into(), logging);
    let document = toml::to_string(&toml::Value::Table(document)).map_err(|error| {
        CliError::Config(format!("failed to resolve logging configuration: {error}"))
    })?;
    LoggingConfig::from_toml_document(&document).map_err(|error| match error {
        nemo_relay_types::error::FlowError::InvalidArgument(message) => CliError::Config(message),
        other => CliError::Flow(other),
    })
}

fn toml_value_at_path<'a>(value: &'a toml::Value, path: &[&str]) -> Option<&'a toml::Value> {
    path.iter().try_fold(value, |value, key| value.get(*key))
}

/// Resolves the shared plugin MCP gateway from system and user layers only.
pub(crate) fn resolve_persistent_server_config(
    args: &GatewayOverrides,
) -> Result<ResolvedConfig, CliError> {
    let mut resolved = persistent_server_settings(args)?;
    resolved.bootstrap_fingerprint = Some(persistent_gateway_fingerprint(&resolved, None)?);
    Ok(resolved)
}

/// Resolve configured limits before a hook reads stdin and learns its event deadline.
pub(crate) fn persistent_server_settings(
    args: &GatewayOverrides,
) -> Result<ResolvedConfig, CliError> {
    let result = persistent_server_settings_inner(args);
    diag::result(
        Operation::Configuration,
        CliFailureCode::Configuration,
        None,
        &result,
    );
    result
}

fn persistent_server_settings_inner(args: &GatewayOverrides) -> Result<ResolvedConfig, CliError> {
    if args.config.is_some() || args.plugin_config_path.is_some() || args.ready_file.is_some() {
        return Err(CliError::Config(
            "nemo-relay mcp uses system and user configuration only; use `nemo-relay run` for explicit configuration"
                .into(),
        ));
    }
    let mut resolved = load_shared_config_prepared(None, None, args.prepared.as_deref())?;
    apply_server_overrides(&mut resolved.gateway, args)?;
    crate::upstream_auth::warn_ignored_environment(&resolved.gateway);
    Ok(resolved)
}

pub(crate) fn persistent_gateway_fingerprint(
    resolved: &ResolvedConfig,
    deadline: Option<Instant>,
) -> Result<String, CliError> {
    let result = active_dynamic_plugin_components_for_identity(None, resolved)
        .and_then(|plugins| persistent_bootstrap_fingerprint_until(resolved, &plugins, deadline));
    diag::result(
        Operation::Configuration,
        CliFailureCode::Configuration,
        None,
        &result,
    );
    result
}

/// Parent-computed identity and inputs needed to reverify a managed persistent gateway child.
#[derive(Debug, Clone)]
pub(crate) struct ManagedBootstrapIdentity {
    expected: String,
    persistent_args: GatewayOverrides,
    resolved: ResolvedConfig,
    active_dynamic_plugins: Vec<ActiveDynamicPluginComponent>,
}

impl ManagedBootstrapIdentity {
    pub(crate) fn fingerprint(&self) -> &str {
        &self.expected
    }

    pub(crate) fn verify_current(&self) -> Result<(), CliError> {
        let snapshot_actual =
            persistent_bootstrap_fingerprint(&self.resolved, &self.active_dynamic_plugins)?;
        verify_managed_bootstrap_fingerprint(&self.expected, &snapshot_actual)?;
        let resolved = resolve_persistent_server_config(&self.persistent_args)?;
        let actual = resolved
            .bootstrap_fingerprint
            .expect("persistent gateway resolution sets a bootstrap fingerprint");
        verify_managed_bootstrap_fingerprint(&self.expected, &actual)
    }
}

/// Verifies and retains the parent-computed identity for a managed persistent gateway child.
///
/// Ordinary daemon launches remain stateless: the internal ready-file contract identifies a child
/// spawned by the plugin bootstrap path. The child recomputes identity from the configuration and
/// active lifecycle records it is about to activate before publishing ownership or readiness.
pub(crate) fn managed_bootstrap_identity(
    args: &GatewayOverrides,
    resolved: &ResolvedConfig,
    active_dynamic_plugins: &[ActiveDynamicPluginComponent],
) -> Result<Option<ManagedBootstrapIdentity>, CliError> {
    if args.ready_file.is_none() {
        return Ok(None);
    }
    let Some(expected) = env::var(BOOTSTRAP_FINGERPRINT_ENV)
        .ok()
        .filter(|fingerprint| !fingerprint.is_empty())
    else {
        return Err(CliError::Config(format!(
            "{BOOTSTRAP_FINGERPRINT_ENV} must be set and non-empty when a managed readiness file is requested"
        )));
    };
    let actual = persistent_bootstrap_fingerprint(resolved, active_dynamic_plugins)?;
    verify_managed_bootstrap_fingerprint(&expected, &actual)?;
    let mut persistent_args = args.clone();
    persistent_args.ready_file = None;
    Ok(Some(ManagedBootstrapIdentity {
        expected,
        persistent_args,
        resolved: resolved.clone(),
        active_dynamic_plugins: active_dynamic_plugins.to_vec(),
    }))
}

fn verify_managed_bootstrap_fingerprint(expected: &str, actual: &str) -> Result<(), CliError> {
    if actual == expected {
        return Ok(());
    }
    Err(CliError::Config(
        "persistent gateway identity changed during managed bootstrap; retry so the parent can resolve the current configuration"
            .into(),
    ))
}

fn persistent_bootstrap_fingerprint(
    resolved: &ResolvedConfig,
    active_dynamic_plugins: &[ActiveDynamicPluginComponent],
) -> Result<String, CliError> {
    persistent_bootstrap_fingerprint_until(resolved, active_dynamic_plugins, None)
}

fn persistent_bootstrap_fingerprint_until(
    resolved: &ResolvedConfig,
    active_dynamic_plugins: &[ActiveDynamicPluginComponent],
    deadline: Option<Instant>,
) -> Result<String, CliError> {
    let dynamic_plugins = active_dynamic_plugins
        .iter()
        .map(dynamic_plugin_bootstrap_identity)
        .collect::<Result<Vec<_>, _>>()?;
    let gateway = &resolved.gateway;
    let idle_timeout_secs = crate::bootstrap::plugin_idle_timeout()
        .map_err(CliError::Config)?
        .as_secs();
    let document = serde_json::json!({
        "bootstrap_protocol": crate::bootstrap::BOOTSTRAP_PROTOCOL_VERSION,
        "relay_version": env!("CARGO_PKG_VERSION"),
        "openai_base_url": gateway.openai_base_url,
        "insecure_http_model_hosts": gateway.insecure_http_model_hosts,
        "openai_auth_header": gateway.openai_auth_header,
        "openai_api_key": gateway.openai_api_key,
        "openai_api_key_helper": gateway.openai_api_key_helper,
        "openai_oidc": gateway.openai_oidc,
        "anthropic_base_url": gateway.anthropic_base_url,
        "gemini_base_url": gateway.gemini_base_url,
        "anthropic_auth_header": gateway.anthropic_auth_header,
        "anthropic_api_key": gateway.anthropic_api_key,
        "anthropic_api_key_helper": gateway.anthropic_api_key_helper,
        "anthropic_oidc": gateway.anthropic_oidc,
        "chatgpt_codex_base_url": gateway.chatgpt_codex_base_url,
        "response_timeout_secs": gateway.response_timeout_secs,
        "metadata": gateway.metadata,
        "plugin_config": gateway.plugin_config,
        "max_hook_payload_bytes": gateway.max_hook_payload_bytes,
        "max_passthrough_body_bytes": gateway.max_passthrough_body_bytes,
        "plugin_idle_timeout_secs": idle_timeout_secs,
        "dynamic_plugins": dynamic_plugins,
        "dynamic_plugin_policy": format!("{:?}", resolved.dynamic_plugin_policy),
    });
    let key = BootstrapChallengeKey::load_until(deadline)?;
    let mut digest = hmac::Context::with_key(&key.0);
    digest.update(
        &serde_json::to_vec(&document).expect("persistent gateway fingerprint serializes to JSON"),
    );
    let environment = env::vars_os().filter_map(|(name, _)| name.into_string().ok());
    for name in crate::mcp_environment::forwarded_names(environment, gateway.plugin_config.as_ref())
    {
        if name == PLUGIN_IDLE_TIMEOUT_ENV
            || name == PLUGIN_HEARTBEAT_INTERVAL_ENV
            || name.eq_ignore_ascii_case("NEMO_RELAY_DIAGNOSTICS")
            || name.eq_ignore_ascii_case("NEMO_RELAY_DIAGNOSTICS_HTTP")
        {
            continue;
        }
        digest.update(&[0]);
        digest.update(name.as_bytes());
        digest.update(&[0]);
        if let Some(value) = env::var_os(&name) {
            digest.update(value.to_string_lossy().as_bytes());
        }
    }
    let tag = digest.sign();
    Ok(format!(
        "hmac-sha256:{}",
        tag.as_ref()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    ))
}

fn dynamic_plugin_bootstrap_identity(
    plugin: &ActiveDynamicPluginComponent,
) -> Result<Value, CliError> {
    let manifest_identity = match (&plugin.activation_snapshot, plugin.manifest_ref.as_deref()) {
        (Some(snapshot), _) => Some(dynamic_plugin_snapshot_identity(snapshot)?),
        (None, Some(manifest_ref)) => Some(dynamic_plugin_manifest_identity(
            manifest_ref,
            plugin.environment_ref.as_deref(),
        )?),
        (None, None) => None,
    };
    Ok(serde_json::json!({
        "plugin_id": plugin.plugin_id,
        "kind": format!("{:?}", plugin.kind),
        "lifecycle_generation": plugin.lifecycle_generation,
        "manifest": manifest_identity,
        "environment_ref": plugin.environment_ref,
        "config": plugin.config,
    }))
}

fn dynamic_plugin_snapshot_identity(
    snapshot: &crate::plugins::lifecycle::DynamicPluginActivationSnapshot,
) -> Result<Value, CliError> {
    let (manifest, _) = load_bounded_dynamic_plugin_manifest(snapshot.identity_manifest())?;
    let manifest_path = PathBuf::from(snapshot.original_manifest_ref());
    let manifest_digest = bootstrap_file_digest(
        snapshot.identity_manifest(),
        "dynamic plugin manifest snapshot",
    )?;
    let artifact_ref = manifest
        .source
        .as_ref()
        .and_then(|source| source.artifact.as_deref())
        .or(match &manifest.load {
            DynamicPluginManifestLoad::RustDynamic(load) => load.library.as_deref(),
            DynamicPluginManifestLoad::Worker(_) => None,
        });
    let artifact = artifact_ref
        .map(|artifact_ref| {
            let logical_path = resolve_dynamic_plugin_relative_path(&manifest_path, artifact_ref);
            let snapshot_path = snapshot.identity_file(&logical_path).ok_or_else(|| {
                CliError::Config(format!(
                    "dynamic plugin activation snapshot is missing artifact {}",
                    logical_path.display()
                ))
            })?;
            bootstrap_file_digest(snapshot_path, "dynamic plugin artifact snapshot")
                .map(|digest| serde_json::json!({ "path": logical_path, "sha256": digest }))
        })
        .transpose()?;
    let signature = manifest
        .integrity
        .as_ref()
        .and_then(|integrity| integrity.signature.as_deref())
        .map(|signature_ref| {
            let logical_path = resolve_dynamic_plugin_relative_path(&manifest_path, signature_ref);
            let snapshot_path = snapshot.identity_file(&logical_path).ok_or_else(|| {
                CliError::Config(format!(
                    "dynamic plugin activation snapshot is missing signature {}",
                    logical_path.display()
                ))
            })?;
            bootstrap_file_digest(snapshot_path, "dynamic plugin signature snapshot")
                .map(|digest| serde_json::json!({ "path": logical_path, "sha256": digest }))
        })
        .transpose()?;
    Ok(serde_json::json!({
        "path": snapshot.original_manifest_ref(),
        "sha256": manifest_digest,
        "artifact": artifact,
        "signature": signature,
        "runtime_closure_sha256": snapshot.closure_digest(),
    }))
}

fn dynamic_plugin_manifest_identity(
    manifest_ref: &str,
    environment_ref: Option<&str>,
) -> Result<Value, CliError> {
    let (manifest, normalized_ref) = load_bounded_dynamic_plugin_manifest(manifest_ref)?;
    let manifest_path = PathBuf::from(&normalized_ref);
    let manifest_digest = bootstrap_file_digest(&manifest_path, "dynamic plugin manifest")?;
    let artifact_ref = manifest
        .source
        .as_ref()
        .and_then(|source| source.artifact.as_deref())
        .or(match &manifest.load {
            DynamicPluginManifestLoad::RustDynamic(load) => load.library.as_deref(),
            DynamicPluginManifestLoad::Worker(_) => None,
        });
    let artifact = artifact_ref
        .map(|artifact_ref| {
            let path = resolve_dynamic_plugin_relative_path(&manifest_path, artifact_ref);
            bootstrap_file_digest(&path, "dynamic plugin artifact")
                .map(|digest| serde_json::json!({ "path": path, "sha256": digest }))
        })
        .transpose()?;
    let signature = manifest
        .integrity
        .as_ref()
        .and_then(|integrity| integrity.signature.as_deref())
        .map(|signature_ref| {
            let path = resolve_dynamic_plugin_relative_path(&manifest_path, signature_ref);
            bootstrap_file_digest(&path, "dynamic plugin signature")
                .map(|digest| serde_json::json!({ "path": path, "sha256": digest }))
        })
        .transpose()?;
    let closure_digest = dynamic_plugin_runtime_closure_digest(&normalized_ref, environment_ref)?;
    Ok(serde_json::json!({
        "path": normalized_ref,
        "sha256": manifest_digest,
        "artifact": artifact,
        "signature": signature,
        "runtime_closure_sha256": closure_digest,
    }))
}

fn resolve_dynamic_plugin_relative_path(manifest_path: &Path, reference: &str) -> PathBuf {
    let path = PathBuf::from(reference);
    if path.is_absolute() {
        path
    } else {
        manifest_path
            .parent()
            .map(|parent| parent.join(&path))
            .unwrap_or(path)
    }
}

fn bootstrap_file_digest(path: &Path, description: &str) -> Result<String, CliError> {
    let mut context = digest::Context::new(&digest::SHA256);
    crate::filesystem::bounded::stream_bounded_regular_file(path, description, |bytes| {
        context.update(bytes)
    })
    .map_err(CliError::Config)?;
    Ok(context
        .finish()
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
}

pub(crate) fn load_bounded_dynamic_plugin_manifest(
    path: impl AsRef<Path>,
) -> Result<(DynamicPluginManifest, String), CliError> {
    let (manifest, normalized, _) = load_bounded_dynamic_plugin_manifest_bytes(path)?;
    Ok((manifest, normalized))
}

pub(crate) fn load_bounded_dynamic_plugin_manifest_bytes(
    path: impl AsRef<Path>,
) -> Result<(DynamicPluginManifest, String, Vec<u8>), CliError> {
    load_bounded_dynamic_plugin_manifest_bytes_impl(path.as_ref(), false)
}

pub(crate) fn load_bounded_dynamic_plugin_manifest_for_inspection(
    path: impl AsRef<Path>,
) -> Result<(DynamicPluginManifest, String), CliError> {
    let (manifest, normalized, _) =
        load_bounded_dynamic_plugin_manifest_bytes_impl(path.as_ref(), true)?;
    Ok((manifest, normalized))
}

fn load_bounded_dynamic_plugin_manifest_bytes_impl(
    path: &Path,
    inspect: bool,
) -> Result<(DynamicPluginManifest, String, Vec<u8>), CliError> {
    let manifest_path = if path.is_dir() {
        path.join(DYNAMIC_PLUGIN_MANIFEST_FILENAME)
    } else {
        path.to_path_buf()
    };
    let normalized = fs::canonicalize(&manifest_path).map_err(|error| {
        CliError::Config(format!(
            "failed to normalize dynamic plugin manifest {}: {error}",
            manifest_path.display()
        ))
    })?;
    let bytes = crate::filesystem::bounded::read_bounded_regular_file(
        &normalized,
        "dynamic plugin manifest",
    )
    .map_err(CliError::Config)?;
    let contents = std::str::from_utf8(&bytes).map_err(|error| {
        CliError::Config(format!(
            "dynamic plugin manifest {} is not UTF-8: {error}",
            normalized.display()
        ))
    })?;
    let manifest = if inspect {
        DynamicPluginManifest::parse_toml_for_inspection(contents)
    } else {
        DynamicPluginManifest::parse_toml(contents)
    }
    .map_err(|error| {
        CliError::Config(format!(
            "dynamic plugin manifest '{}': {error}",
            normalized.display()
        ))
    })?;
    Ok((manifest, normalized.to_string_lossy().into_owned(), bytes))
}

const BOOTSTRAP_HMAC_KEY_BYTES: usize = 32;
const BOOTSTRAP_HMAC_LOCK_TIMEOUT: Duration = Duration::from_secs(5);
const BOOTSTRAP_CHALLENGE_DOMAIN: &[u8] = b"nemo-relay/bootstrap-health/v2\0";
const BOOTSTRAP_CLIENT_TOKEN_DOMAIN: &[u8] = b"nemo-relay/bootstrap-client/v1\0";
const HOOK_CLIENT_TOKEN_DOMAIN: &[u8] = b"nemo-relay/hook-client/v1\0";
const TRANSPARENT_GATEWAY_DOMAIN: &[u8] = b"nemo-relay/transparent-gateway/v1\0";
const PYTHON_ENVIRONMENT_ATTESTATION_DOMAIN: &[u8] =
    b"nemo-relay/python-environment-attestation/v1\0";

/// Private proof installed into supported coding-agent provider configuration.
pub(crate) const BOOTSTRAP_CLIENT_TOKEN_HEADER: &str = "x-nemo-relay-client-token";
pub(crate) const HOOK_CLIENT_TOKEN_HEADER: &str = "x-nemo-relay-hook-client";
pub(crate) const PROVIDER_CAPABILITY_PATH_SEGMENT: &str = "nemo-relay";

/// Returns the legacy capability endpoint accepted for existing persistent Codex installations.
/// New installs use a plain URL and deliver the proof through Codex's startup .env header.
pub(crate) fn persistent_openai_base_url(gateway_url: &str, client_token: &str) -> String {
    format!(
        "{}/v1/{PROVIDER_CAPABILITY_PATH_SEGMENT}/{client_token}",
        gateway_url.trim_end_matches('/').trim_end_matches("/v1")
    )
}

/// Stable health-proof context shared by a transparent wrapper and plugin-owned MCP client.
pub(crate) fn transparent_gateway_fingerprint(gateway_url: &str) -> String {
    let mut context = digest::Context::new(&digest::SHA256);
    context.update(TRANSPARENT_GATEWAY_DOMAIN);
    context.update(gateway_url.as_bytes());
    let encoded = context
        .finish()
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    format!("transparent-sha256:{encoded}")
}

/// Per-user secret used to authenticate a managed bootstrap listener without exposing key bytes.
#[derive(Clone)]
pub(crate) struct BootstrapChallengeKey(hmac::Key);

impl BootstrapChallengeKey {
    pub(crate) fn load() -> Result<Self, CliError> {
        Self::load_until(None)
    }

    pub(crate) fn load_until(deadline: Option<Instant>) -> Result<Self, CliError> {
        let limit = Instant::now() + BOOTSTRAP_HMAC_LOCK_TIMEOUT;
        Ok(Self(hmac::Key::new(
            hmac::HMAC_SHA256,
            &load_or_create_bootstrap_hmac_key_until(
                &bootstrap_hmac_key_path()?,
                deadline.unwrap_or(limit).min(limit),
            )?,
        )))
    }

    /// Loads an existing key without creating bootstrap state. Read-only diagnostics use this so
    /// checking an uninstalled integration cannot mutate the user's configuration directory.
    pub(crate) fn load_existing() -> Result<Option<Self>, CliError> {
        load_existing_bootstrap_hmac_key()
            .map(|key| key.map(|key| Self(hmac::Key::new(hmac::HMAC_SHA256, &key))))
    }

    pub(crate) fn proof(&self, fingerprint: &str, nonce: &str) -> String {
        let mut context = hmac::Context::with_key(&self.0);
        context.update(BOOTSTRAP_CHALLENGE_DOMAIN);
        context.update(fingerprint.as_bytes());
        context.update(&[0]);
        context.update(nonce.as_bytes());
        encode_hmac_tag(context.sign())
    }

    pub(crate) fn verify(&self, fingerprint: &str, nonce: &str, proof: &str) -> bool {
        let Some(encoded) = proof.strip_prefix("hmac-sha256:") else {
            return false;
        };
        let Some(tag) = decode_fixed_hex::<32>(encoded) else {
            return false;
        };
        let mut message = Vec::with_capacity(
            BOOTSTRAP_CHALLENGE_DOMAIN.len() + fingerprint.len() + nonce.len() + 1,
        );
        message.extend_from_slice(BOOTSTRAP_CHALLENGE_DOMAIN);
        message.extend_from_slice(fingerprint.as_bytes());
        message.push(0);
        message.extend_from_slice(nonce.as_bytes());
        hmac::verify(&self.0, &message, &tag).is_ok()
    }

    /// Domain-separated read capability; provider and shutdown credentials cannot authorize it.
    pub(crate) fn diagnostics_token(&self) -> String {
        encode_hmac_tag(hmac::sign(&self.0, b"nemo-relay/diagnostics-read/v1"))
    }
    pub(crate) fn verify_diagnostics_token(&self, token: &str) -> bool {
        token
            .strip_prefix("hmac-sha256:")
            .and_then(decode_fixed_hex::<32>)
            .is_some_and(|tag| {
                hmac::verify(&self.0, b"nemo-relay/diagnostics-read/v1", &tag).is_ok()
            })
    }

    /// Stable per-user provider proof; coding-agent configuration receives no read authority.
    pub(crate) fn client_token(&self) -> String {
        encode_hmac_tag(hmac::sign(&self.0, BOOTSTRAP_CLIENT_TOKEN_DOMAIN))
    }

    pub(crate) fn verify_client_token(&self, token: &str) -> bool {
        let Some(encoded) = token.strip_prefix("hmac-sha256:") else {
            return false;
        };
        let Some(tag) = decode_fixed_hex::<32>(encoded) else {
            return false;
        };
        hmac::verify(&self.0, BOOTSTRAP_CLIENT_TOKEN_DOMAIN, &tag).is_ok()
    }

    pub(crate) fn hook_client_token(&self, identity: &str) -> String {
        let identity = digest::digest(&digest::SHA256, identity.as_bytes())
            .as_ref()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        let mut context = hmac::Context::with_key(&self.0);
        context.update(HOOK_CLIENT_TOKEN_DOMAIN);
        context.update(identity.as_bytes());
        format!("{identity}.{}", encode_hmac_tag(context.sign()))
    }

    pub(crate) fn verify_hook_client_token(&self, token: &str) -> Option<String> {
        let (identity, signature) = token.split_once('.')?;
        if identity.len() != 64 || !identity.bytes().all(|byte| byte.is_ascii_hexdigit()) {
            return None;
        }
        let encoded = signature.strip_prefix("hmac-sha256:")?;
        let tag = decode_fixed_hex::<32>(encoded)?;
        let mut message = Vec::with_capacity(HOOK_CLIENT_TOKEN_DOMAIN.len() + identity.len());
        message.extend_from_slice(HOOK_CLIENT_TOKEN_DOMAIN);
        message.extend_from_slice(identity.as_bytes());
        hmac::verify(&self.0, &message, &tag)
            .is_ok()
            .then(|| format!("hook-client:{identity}"))
    }

    #[cfg(test)]
    pub(crate) fn from_bytes(bytes: &[u8]) -> Self {
        Self(hmac::Key::new(hmac::HMAC_SHA256, bytes))
    }
}

fn encode_hmac_tag(tag: hmac::Tag) -> String {
    format!(
        "hmac-sha256:{}",
        tag.as_ref()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    )
}

fn decode_fixed_hex<const N: usize>(encoded: &str) -> Option<[u8; N]> {
    if encoded.len() != N * 2 || !encoded.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return None;
    }
    let mut decoded = [0_u8; N];
    for (index, byte) in decoded.iter_mut().enumerate() {
        *byte = u8::from_str_radix(&encoded[index * 2..index * 2 + 2], 16).ok()?;
    }
    Some(decoded)
}

#[cfg(test)]
pub(crate) fn verify_python_environment_attestation(
    source_artifact_sha256: &str,
    environment_sha256: &str,
    authentication: &str,
) -> Result<bool, CliError> {
    let Some(encoded) = authentication.strip_prefix("hmac-sha256:") else {
        return Ok(false);
    };
    let Some(tag) = decode_fixed_hex::<32>(encoded) else {
        return Ok(false);
    };
    let key = hmac::Key::new(hmac::HMAC_SHA256, &load_or_create_bootstrap_hmac_key()?);
    Ok(hmac::verify(
        &key,
        &python_environment_attestation_message(source_artifact_sha256, environment_sha256),
        &tag,
    )
    .is_ok())
}

pub(crate) fn sign_python_environment_attestation_for_environment(
    environment: &Path,
    source_artifact_sha256: &str,
    environment_sha256: &str,
) -> Result<String, CliError> {
    let key = hmac::Key::new(
        hmac::HMAC_SHA256,
        &load_or_create_python_environment_hmac_key(environment)?,
    );
    let tag = hmac::sign(
        &key,
        &python_environment_attestation_message(source_artifact_sha256, environment_sha256),
    );
    Ok(format!(
        "hmac-sha256:{}",
        tag.as_ref()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    ))
}

pub(crate) fn ensure_python_environment_attestation_key(
    environment: &Path,
) -> Result<(), CliError> {
    load_or_create_python_environment_hmac_key(environment).map(|_| ())
}

pub(crate) fn verify_python_environment_attestation_for_environment(
    environment: &Path,
    source_artifact_sha256: &str,
    environment_sha256: &str,
    authentication: &str,
) -> Result<bool, CliError> {
    let Some(encoded) = authentication.strip_prefix("hmac-sha256:") else {
        return Ok(false);
    };
    let Some(tag) = decode_fixed_hex::<32>(encoded) else {
        return Ok(false);
    };
    let path = environment.join(".nemo-relay-environment.key");
    let key = match load_python_environment_hmac_key(&path)? {
        Some(key) => key,
        None => {
            // Legacy attestations require the installing user's original bootstrap key.
            // Verification must not create a replacement key or trust an unsigned digest.
            let Some(key) = load_existing_bootstrap_hmac_key()? else {
                return Ok(false);
            };
            key
        }
    };
    let key = hmac::Key::new(hmac::HMAC_SHA256, &key);
    Ok(hmac::verify(
        &key,
        &python_environment_attestation_message(source_artifact_sha256, environment_sha256),
        &tag,
    )
    .is_ok())
}

fn load_or_create_python_environment_hmac_key(
    environment: &Path,
) -> Result<[u8; BOOTSTRAP_HMAC_KEY_BYTES], CliError> {
    const KEY_FILENAME: &str = ".nemo-relay-environment.key";
    let path = environment.join(KEY_FILENAME);
    if let Some(key) = load_python_environment_hmac_key(&path)? {
        return Ok(key);
    }

    let mut key = [0_u8; BOOTSTRAP_HMAC_KEY_BYTES];
    SystemRandom::new().fill(&mut key).map_err(|_| {
        CliError::Config("failed to generate Python environment attestation key".into())
    })?;
    let (temporary_path, mut temporary_file) =
        create_python_environment_hmac_key_temp_file(environment, KEY_FILENAME)?;
    let publish_result = (|| -> std::io::Result<()> {
        temporary_file.write_all(&key)?;
        temporary_file.sync_all()?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            temporary_file.set_permissions(fs::Permissions::from_mode(0o644))?;
        }
        drop(temporary_file);
        fs::hard_link(&temporary_path, &path)
    })();
    let _ = fs::remove_file(&temporary_path);
    match publish_result {
        Ok(()) => Ok(key),
        Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => {
            load_python_environment_hmac_key(&path)?.ok_or_else(|| {
                CliError::Config(format!(
                    "Python environment attestation key {} disappeared",
                    path.display()
                ))
            })
        }
        Err(error) => Err(CliError::Config(format!(
            "failed to publish Python environment attestation key {}: {error}",
            path.display()
        ))),
    }
}

fn create_python_environment_hmac_key_temp_file(
    environment: &Path,
    key_filename: &str,
) -> Result<(PathBuf, fs::File), CliError> {
    for _ in 0..10 {
        let mut suffix = [0_u8; 16];
        SystemRandom::new().fill(&mut suffix).map_err(|_| {
            CliError::Config("failed to generate Python environment attestation temp name".into())
        })?;
        let suffix = suffix
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        let path = environment.join(format!("{key_filename}.{suffix}.tmp"));
        let mut options = OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        match options.open(&path) {
            Ok(file) => return Ok((path, file)),
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(CliError::Config(format!(
                    "failed to create temporary Python environment attestation key in {}: {error}",
                    environment.display()
                )));
            }
        }
    }
    Err(CliError::Config(format!(
        "failed to allocate a unique temporary Python environment attestation key in {}",
        environment.display()
    )))
}

fn load_python_environment_hmac_key(
    path: &Path,
) -> Result<Option<[u8; BOOTSTRAP_HMAC_KEY_BYTES]>, CliError> {
    let mut file = match OpenOptions::new().read(true).open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(CliError::Config(format!(
                "failed to open Python environment attestation key {}: {error}",
                path.display()
            )));
        }
    };
    let mut key = [0_u8; BOOTSTRAP_HMAC_KEY_BYTES];
    file.read_exact(&mut key).map_err(|error| {
        CliError::Config(format!(
            "failed to read Python environment attestation key {}: {error}",
            path.display()
        ))
    })?;
    if file.metadata().map(|metadata| metadata.len()).unwrap_or(0)
        != BOOTSTRAP_HMAC_KEY_BYTES as u64
    {
        return Err(CliError::Config(format!(
            "Python environment attestation key {} has invalid length",
            path.display()
        )));
    }
    Ok(Some(key))
}

fn python_environment_attestation_message(
    source_artifact_sha256: &str,
    environment_sha256: &str,
) -> Vec<u8> {
    let mut message = Vec::with_capacity(
        PYTHON_ENVIRONMENT_ATTESTATION_DOMAIN.len()
            + source_artifact_sha256.len()
            + environment_sha256.len()
            + 1,
    );
    message.extend_from_slice(PYTHON_ENVIRONMENT_ATTESTATION_DOMAIN);
    message.extend_from_slice(source_artifact_sha256.trim().as_bytes());
    message.push(0);
    message.extend_from_slice(environment_sha256.as_bytes());
    message
}

#[cfg(test)]
fn load_or_create_bootstrap_hmac_key() -> Result<[u8; BOOTSTRAP_HMAC_KEY_BYTES], CliError> {
    load_or_create_bootstrap_hmac_key_at(&bootstrap_hmac_key_path()?)
}

fn bootstrap_hmac_key_path() -> Result<PathBuf, CliError> {
    user_config_dir()
        .map(|directory| directory.join("bootstrap").join("fingerprint-hmac.key"))
        .ok_or_else(|| {
            CliError::Config(
                "cannot determine the per-user NeMo Relay bootstrap state directory; set HOME or USERPROFILE"
                    .into(),
            )
        })
}

fn load_existing_bootstrap_hmac_key() -> Result<Option<[u8; BOOTSTRAP_HMAC_KEY_BYTES]>, CliError> {
    let path = bootstrap_hmac_key_path()?;
    load_existing_bootstrap_hmac_key_at(&path, Instant::now() + BOOTSTRAP_HMAC_LOCK_TIMEOUT)
}

fn load_existing_bootstrap_hmac_key_at(
    path: &Path,
    deadline: Instant,
) -> Result<Option<[u8; BOOTSTRAP_HMAC_KEY_BYTES]>, CliError> {
    let mut file = match OpenOptions::new().read(true).open(path) {
        Ok(file) => file,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(CliError::Config(format!(
                "failed to open bootstrap HMAC key {}: {error}",
                path.display()
            )));
        }
    };
    loop {
        match try_lock_shared(&file) {
            Ok(LockAttempt::Acquired) => break,
            Ok(LockAttempt::Contended) if Instant::now() < deadline => {
                thread::sleep(
                    Duration::from_millis(25)
                        .min(deadline.saturating_duration_since(Instant::now())),
                );
            }
            Ok(LockAttempt::Contended) => {
                return Err(CliError::Config(format!(
                    "timed out waiting for bootstrap HMAC key lock {}",
                    path.display()
                )));
            }
            Err(error) => {
                return Err(CliError::Config(format!(
                    "failed to lock bootstrap HMAC key {}: {error}",
                    path.display()
                )));
            }
        }
    }
    let length = file
        .metadata()
        .map_err(|error| {
            CliError::Config(format!(
                "failed to inspect bootstrap HMAC key {}: {error}",
                path.display()
            ))
        })?
        .len();
    if length != BOOTSTRAP_HMAC_KEY_BYTES as u64 {
        return Err(CliError::Config(format!(
            "bootstrap HMAC key {} has invalid length {length}; expected {BOOTSTRAP_HMAC_KEY_BYTES} bytes",
            path.display()
        )));
    }
    let mut key = [0_u8; BOOTSTRAP_HMAC_KEY_BYTES];
    file.read_exact(&mut key).map_err(|error| {
        CliError::Config(format!(
            "failed to read bootstrap HMAC key {}: {error}",
            path.display()
        ))
    })?;
    Ok(Some(key))
}

fn bootstrap_hmac_key_permissions_are_private(path: &Path) -> Result<bool, CliError> {
    let Some(parent) = path.parent() else {
        return Ok(false);
    };
    for candidate in [parent, path] {
        match candidate.try_exists() {
            Ok(true) => {}
            Ok(false) => return Ok(false),
            Err(error) if error.kind() == std::io::ErrorKind::NotADirectory => return Ok(false),
            Err(error) => {
                return Err(CliError::Config(format!(
                    "failed to inspect bootstrap path {}: {error}",
                    candidate.display()
                )));
            }
        }
    }

    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        let directory_mode = fs::metadata(parent)
            .map_err(|error| {
                CliError::Config(format!(
                    "failed to inspect bootstrap state directory {}: {error}",
                    parent.display()
                ))
            })?
            .permissions()
            .mode();
        let key_mode = fs::metadata(path)
            .map_err(|error| {
                CliError::Config(format!(
                    "failed to inspect bootstrap HMAC key {}: {error}",
                    path.display()
                ))
            })?
            .permissions()
            .mode();
        Ok(directory_mode & 0o077 == 0
            && directory_mode & 0o500 == 0o500
            && key_mode & 0o077 == 0
            && key_mode & 0o400 == 0o400)
    }

    #[cfg(windows)]
    {
        let directory_is_private =
            crate::filesystem::windows_path_is_private(parent).map_err(|error| {
                CliError::Config(format!(
                    "failed to inspect bootstrap state directory {}: {error}",
                    parent.display()
                ))
            })?;
        let key_is_private = crate::filesystem::windows_path_is_private(path).map_err(|error| {
            CliError::Config(format!(
                "failed to inspect bootstrap HMAC key {}: {error}",
                path.display()
            ))
        })?;
        Ok(directory_is_private && key_is_private)
    }

    #[cfg(not(any(unix, windows)))]
    Ok(false)
}

#[cfg(test)]
fn load_or_create_bootstrap_hmac_key_at(
    path: &Path,
) -> Result<[u8; BOOTSTRAP_HMAC_KEY_BYTES], CliError> {
    load_or_create_bootstrap_hmac_key_until(path, Instant::now() + BOOTSTRAP_HMAC_LOCK_TIMEOUT)
}

fn load_or_create_bootstrap_hmac_key_until(
    path: &Path,
    deadline: Instant,
) -> Result<[u8; BOOTSTRAP_HMAC_KEY_BYTES], CliError> {
    if bootstrap_hmac_key_permissions_are_private(path)?
        && fs::metadata(path)
            .map(|metadata| metadata.len() == BOOTSTRAP_HMAC_KEY_BYTES as u64)
            .unwrap_or(false)
        && let Some(key) = load_existing_bootstrap_hmac_key_at(path, deadline)?
    {
        return Ok(key);
    }
    initialize_bootstrap_hmac_key_until(path, deadline)
}

fn initialize_bootstrap_hmac_key_until(
    path: &Path,
    lock_deadline: Instant,
) -> Result<[u8; BOOTSTRAP_HMAC_KEY_BYTES], CliError> {
    let parent = path.parent().ok_or_else(|| {
        CliError::Config(format!(
            "bootstrap HMAC key path {} has no parent directory",
            path.display()
        ))
    })?;
    crate::filesystem::create_private_dir_all(parent).map_err(|error| {
        CliError::Config(format!(
            "failed to create bootstrap state directory {}: {error}",
            parent.display()
        ))
    })?;
    #[cfg(windows)]
    crate::filesystem::protect_private_windows_path(parent).map_err(|error| {
        CliError::Config(format!(
            "failed to protect bootstrap state directory {}: {error}",
            parent.display()
        ))
    })?;
    #[cfg(unix)]
    fs::set_permissions(parent, {
        use std::os::unix::fs::PermissionsExt;
        fs::Permissions::from_mode(0o700)
    })
    .map_err(|error| {
        CliError::Config(format!(
            "failed to protect bootstrap state directory {}: {error}",
            parent.display()
        ))
    })?;

    #[cfg(windows)]
    let mut file = crate::filesystem::open_private_windows_file(path).map_err(|error| {
        CliError::Config(format!(
            "failed to open bootstrap HMAC key {}: {error}",
            path.display()
        ))
    })?;
    #[cfg(not(windows))]
    let mut file = {
        let mut options = OpenOptions::new();
        options.create(true).truncate(false).read(true).write(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        options.open(path).map_err(|error| {
            CliError::Config(format!(
                "failed to open bootstrap HMAC key {}: {error}",
                path.display()
            ))
        })?
    };
    loop {
        match try_lock_exclusive(&file) {
            Ok(LockAttempt::Acquired) => break,
            Ok(LockAttempt::Contended) => {
                if Instant::now() >= lock_deadline {
                    return Err(CliError::Config(format!(
                        "timed out waiting for bootstrap HMAC key lock {}",
                        path.display()
                    )));
                }
                thread::sleep(
                    Duration::from_millis(25)
                        .min(lock_deadline.saturating_duration_since(Instant::now())),
                );
            }
            Err(error) => {
                return Err(CliError::Config(format!(
                    "failed to lock bootstrap HMAC key {}: {error}",
                    path.display()
                )));
            }
        }
    }
    #[cfg(unix)]
    file.set_permissions({
        use std::os::unix::fs::PermissionsExt;
        fs::Permissions::from_mode(0o600)
    })
    .map_err(|error| {
        CliError::Config(format!(
            "failed to protect bootstrap HMAC key {}: {error}",
            path.display()
        ))
    })?;

    let length = file
        .metadata()
        .map_err(|error| {
            CliError::Config(format!(
                "failed to inspect bootstrap HMAC key {}: {error}",
                path.display()
            ))
        })?
        .len();
    if length == 0 {
        let mut key = [0_u8; BOOTSTRAP_HMAC_KEY_BYTES];
        SystemRandom::new()
            .fill(&mut key)
            .map_err(|_| CliError::Config("failed to generate bootstrap HMAC key".into()))?;
        file.write_all(&key).map_err(|error| {
            CliError::Config(format!(
                "failed to write bootstrap HMAC key {}: {error}",
                path.display()
            ))
        })?;
        file.sync_all().map_err(|error| {
            CliError::Config(format!(
                "failed to persist bootstrap HMAC key {}: {error}",
                path.display()
            ))
        })?;
        return Ok(key);
    }
    if length != BOOTSTRAP_HMAC_KEY_BYTES as u64 {
        return Err(CliError::Config(format!(
            "bootstrap HMAC key {} has invalid length {length}; expected {BOOTSTRAP_HMAC_KEY_BYTES} bytes",
            path.display()
        )));
    }
    file.seek(SeekFrom::Start(0)).map_err(|error| {
        CliError::Config(format!(
            "failed to read bootstrap HMAC key {}: {error}",
            path.display()
        ))
    })?;
    let mut key = [0_u8; BOOTSTRAP_HMAC_KEY_BYTES];
    file.read_exact(&mut key).map_err(|error| {
        CliError::Config(format!(
            "failed to read bootstrap HMAC key {}: {error}",
            path.display()
        ))
    })?;
    Ok(key)
}

/// Resolves shared config for plugin-facing CLI commands without mutating gateway runtime fields.
#[cfg(test)]
pub(crate) fn resolve_plugins_config(
    explicit: Option<&PathBuf>,
) -> Result<ResolvedConfig, CliError> {
    resolve_plugins_config_with_path(explicit, None)
}

pub(crate) fn resolve_plugins_config_with_path(
    explicit: Option<&PathBuf>,
    plugin_config_path: Option<&PathBuf>,
) -> Result<ResolvedConfig, CliError> {
    let resolved = load_shared_config(explicit, plugin_config_path)?;
    log::info!(
        target: "nemo_relay.configuration",
        event = "plugin_configuration_resolved",
        dynamic_plugin_count = resolved.dynamic_plugins.len();
        "Plugin configuration resolved"
    );
    Ok(resolved)
}

/// Resolve only the selected plugin configuration files for scoped CLI diagnostics.
pub(crate) fn resolve_plugin_config_from_paths(
    paths: impl IntoIterator<Item = PathBuf>,
) -> Result<ResolvedConfig, CliError> {
    let plugin_toml = load_plugin_toml_config_from_paths(paths)?;
    let mut resolved = ResolvedConfig::default();
    apply_plugin_toml_config(&mut resolved, plugin_toml);
    Ok(resolved)
}

/// Read the effective host policy without loading manifests from other scopes.
pub(crate) fn resolve_dynamic_plugin_policy_from_paths(
    paths: impl IntoIterator<Item = PathBuf>,
) -> Result<DynamicPluginHostPolicy, CliError> {
    resolve_dynamic_plugin_policy_with_replacement(paths, None)
}

/// Resolve policy with one proposed document in place of the corresponding file.
pub(crate) fn resolve_dynamic_plugin_policy_with_replacement(
    paths: impl IntoIterator<Item = PathBuf>,
    replacement: Option<(&Path, &toml::Value)>,
) -> Result<DynamicPluginHostPolicy, CliError> {
    let mut policy = DynamicPluginHostPolicy::default();
    for path in deduplicate_plugin_config_paths(paths) {
        let parsed = if let Some((replaced_path, value)) = replacement
            && path == replaced_path
        {
            value
                .as_table()
                .expect("plugin TOML root is a table")
                .clone()
        } else {
            let Some(raw) = read_config_file(&path, false, "plugin configuration")? else {
                continue;
            };
            raw.parse::<toml::Table>().map_err(|error| {
                CliError::Config(format!(
                    "invalid plugin TOML in {}: {error}",
                    path.display()
                ))
            })?
        };
        let Some(plugins) = parsed.get("plugins") else {
            continue;
        };
        let plugins = plugins.as_table().ok_or_else(|| {
            CliError::Config(format!(
                "invalid plugin TOML in {}: [plugins] must be a table",
                path.display()
            ))
        })?;
        if let Some(value) = plugins.get("policy") {
            let file_policy: crate::plugins::policy::FileDynamicPluginHostPolicy =
                value.clone().try_into().map_err(|error| {
                    CliError::Config(format!(
                        "invalid dynamic plugin policy in {}: {error}",
                        path.display()
                    ))
                })?;
            policy.merge_from(file_policy.into());
        }
    }
    Ok(policy)
}

/// Resolves transparent `run` configuration and switches the gateway to an ephemeral bind address.
///
/// Explicit run arguments override inherited top-level flags and user settings; explicit system
/// settings remain authoritative.
/// Session metadata and plugin config are parsed as JSON here so malformed CLI values fail before
/// the child agent is spawned.
pub(crate) fn resolve_run_config(
    command: &RunOverrides,
    inherited: Option<&GatewayOverrides>,
) -> Result<ResolvedConfig, CliError> {
    let result = resolve_run_config_inner(command, inherited);
    diag::result(
        Operation::Configuration,
        CliFailureCode::Configuration,
        None,
        &result,
    );
    result
}

fn resolve_run_config_inner(
    command: &RunOverrides,
    inherited: Option<&GatewayOverrides>,
) -> Result<ResolvedConfig, CliError> {
    let config = command
        .config
        .as_ref()
        .or_else(|| inherited.and_then(|args| args.config.as_ref()));
    let plugin_config_path = command
        .plugin_config_path
        .as_ref()
        .or_else(|| inherited.and_then(|args| args.plugin_config_path.as_ref()));
    let mut resolved = load_shared_config_prepared(
        config,
        plugin_config_path,
        inherited.and_then(|args| args.prepared.as_deref()),
    )?;
    if let Some(args) = inherited {
        apply_server_overrides(&mut resolved.gateway, args)?;
    }
    apply_run_overrides(&mut resolved.gateway, command)?;
    resolved.gateway.bind = "127.0.0.1:0"
        .parse()
        .expect("valid transparent bind address");
    if !command.dry_run {
        let explicit_plugin_config = explicit_plugin_config_path(config, plugin_config_path);
        enforce_required_dynamic_plugin_startup(explicit_plugin_config.as_ref(), &resolved)?;
    }
    log::info!(
        target: "nemo_relay.configuration",
        event = "configuration_resolved",
        mode = "run",
        dynamic_plugin_count = resolved.dynamic_plugins.len();
        "Runtime configuration resolved"
    );
    crate::upstream_auth::warn_ignored_environment(&resolved.gateway);
    Ok(resolved)
}

// Applies subcommand-specific `run` overrides after inherited top-level flags. JSON-bearing fields
// are parsed here so invalid metadata or plugin config fails before the gateway binds a port.
fn apply_run_overrides(config: &mut GatewayConfig, command: &RunOverrides) -> Result<(), CliError> {
    apply_run_url_overrides(config, command)?;
    apply_run_json_overrides(config, command)?;
    Ok(())
}

// Applies upstream URL overrides before parsing JSON-bearing options.
fn apply_run_url_overrides(
    config: &mut GatewayConfig,
    command: &RunOverrides,
) -> Result<(), CliError> {
    if let Some(value) = &command.openai_base_url
        && config.accepts_override("upstream.openai_base_url")
    {
        if config.openai_base_url != *value {
            config.openai_api_key = None;
            config.openai_api_key_helper = None;
            config.openai_oidc = None;
        }
        replace_upstream_base_url(
            &mut config.openai_base_url,
            &mut config.openai_auth_header,
            validate_upstream_base_url_with_hosts(
                "--openai-base-url",
                value.clone(),
                &config.insecure_http_model_hosts,
            )?,
        );
    }
    if let Some(value) = &command.anthropic_base_url
        && config.accepts_override("upstream.anthropic_base_url")
    {
        if config.anthropic_base_url != *value {
            config.anthropic_api_key = None;
            config.anthropic_api_key_helper = None;
            config.anthropic_oidc = None;
        }
        replace_upstream_base_url(
            &mut config.anthropic_base_url,
            &mut config.anthropic_auth_header,
            validate_upstream_base_url_with_hosts(
                "--anthropic-base-url",
                value.clone(),
                &config.insecure_http_model_hosts,
            )?,
        );
    }
    if let Some(value) = &command.gemini_base_url
        && config.accepts_override("upstream.gemini_base_url")
    {
        config.gemini_base_url = validate_upstream_base_url_with_hosts(
            "--gemini-base-url",
            value.clone(),
            &config.insecure_http_model_hosts,
        )?;
    }
    if let Some(value) = &command.chatgpt_codex_base_url
        && !config
            .system_settings
            .contains("upstream.chatgpt_codex_base_url")
    {
        config.chatgpt_codex_base_url = Some(validate_chatgpt_codex_base_url(
            "--chatgpt-codex-base-url",
            value.clone(),
        )?);
    }
    crate::upstream_auth::validate_config(config)?;
    Ok(())
}

// Parses JSON-bearing run overrides after simple values. Invalid metadata or plugin config fails
// before transparent run mode binds its ephemeral gateway listener.
fn apply_run_json_overrides(
    config: &mut GatewayConfig,
    command: &RunOverrides,
) -> Result<(), CliError> {
    if let Some(value) = &command.session_metadata {
        config.metadata = Some(parse_json_option("session metadata", value)?);
    }
    Ok(())
}

// Applies direct server flags on top of already-merged configuration. Only present options mutate
// the config so lower-priority file values survive when a flag was omitted.
fn apply_server_overrides(
    config: &mut GatewayConfig,
    args: &GatewayOverrides,
) -> Result<(), CliError> {
    if let Some(value) = args.bind
        && !config.system_settings.contains("gateway.bind")
    {
        config.bind = value;
    }
    if let Some(value) = &args.openai_base_url
        && config.accepts_override("upstream.openai_base_url")
    {
        if config.openai_base_url != *value {
            config.openai_api_key = None;
            config.openai_api_key_helper = None;
            config.openai_oidc = None;
        }
        replace_upstream_base_url(
            &mut config.openai_base_url,
            &mut config.openai_auth_header,
            validate_upstream_base_url_with_hosts(
                "--openai-base-url",
                value.clone(),
                &config.insecure_http_model_hosts,
            )?,
        );
    }
    if let Some(value) = &args.anthropic_base_url
        && config.accepts_override("upstream.anthropic_base_url")
    {
        if config.anthropic_base_url != *value {
            config.anthropic_api_key = None;
            config.anthropic_api_key_helper = None;
            config.anthropic_oidc = None;
        }
        replace_upstream_base_url(
            &mut config.anthropic_base_url,
            &mut config.anthropic_auth_header,
            validate_upstream_base_url_with_hosts(
                "--anthropic-base-url",
                value.clone(),
                &config.insecure_http_model_hosts,
            )?,
        );
    }
    if let Some(value) = &args.gemini_base_url
        && config.accepts_override("upstream.gemini_base_url")
    {
        config.gemini_base_url = validate_upstream_base_url_with_hosts(
            "--gemini-base-url",
            value.clone(),
            &config.insecure_http_model_hosts,
        )?;
    }
    if let Some(value) = &args.chatgpt_codex_base_url
        && !config
            .system_settings
            .contains("upstream.chatgpt_codex_base_url")
    {
        config.chatgpt_codex_base_url = Some(validate_chatgpt_codex_base_url(
            "--chatgpt-codex-base-url",
            value.clone(),
        )?);
    }
    if let Some(value) = args.max_hook_payload_bytes
        && !config
            .system_settings
            .contains("gateway.max_hook_payload_bytes")
    {
        config.max_hook_payload_bytes = validate_body_limit("max hook payload bytes", value)?;
    }
    if let Some(value) = args.max_passthrough_body_bytes
        && !config
            .system_settings
            .contains("gateway.max_passthrough_body_bytes")
    {
        config.max_passthrough_body_bytes =
            validate_body_limit("max passthrough body bytes", value)?;
    }
    crate::upstream_auth::validate_config(config)?;
    Ok(())
}

pub(crate) const PLUGINS_TOML: &str = "plugins.toml";

// Loads config from the ordered shared locations, deep-merges TOML tables, maps the typed file
// shape onto runtime structs, applies a sibling/discovered plugins.toml when present, then lets
// environment variables override settings not fixed by the system file. Invalid TOML or typed
// shapes fail closed because
// they indicate an operator configuration error.
fn load_shared_config(
    explicit: Option<&PathBuf>,
    plugin_config_path: Option<&PathBuf>,
) -> Result<ResolvedConfig, CliError> {
    let config_paths = config_paths(explicit)
        .into_iter()
        .map(|path| {
            let required = explicit == Some(&path);
            (path, required)
        })
        .collect();
    load_config_from_paths(
        config_paths,
        plugin_config_paths(explicit, plugin_config_path),
        apply_env_config,
    )
}

fn load_shared_config_prepared(
    explicit: Option<&PathBuf>,
    plugin_config_path: Option<&PathBuf>,
    prepared: Option<&PreparedConfig>,
) -> Result<ResolvedConfig, CliError> {
    match prepared.and_then(PreparedConfig::take_document) {
        Some(document) => finish_shared_config(
            document,
            plugin_config_paths(explicit, plugin_config_path),
            apply_env_config,
        ),
        None => load_shared_config(explicit, plugin_config_path),
    }
}

fn load_config_from_paths(
    config_paths: Vec<(PathBuf, bool)>,
    plugin_config_paths: Vec<PathBuf>,
    apply_environment: fn(&mut GatewayConfig) -> Result<(), CliError>,
) -> Result<ResolvedConfig, CliError> {
    let document = read_shared_documents_for_startup(config_paths, true)?;
    finish_shared_config(document, plugin_config_paths, apply_environment)
}

#[cfg(test)]
fn read_shared_documents(config_paths: Vec<(PathBuf, bool)>) -> Result<toml::Value, CliError> {
    read_shared_documents_for_startup(config_paths, true).map(|document| document.merged)
}

#[derive(Debug)]
struct LegacyConfigSource {
    path: PathBuf,
    sections: Vec<&'static str>,
}

#[derive(Debug)]
struct PreparedSharedDocument {
    merged: toml::Value,
    system: toml::Value,
    legacy_sources: Vec<LegacyConfigSource>,
    origins: inspection::Origins,
}

pub(crate) fn parse_shared_document(raw: &str, path: &Path) -> Result<toml::Value, CliError> {
    raw.parse::<toml::Table>()
        .map(toml::Value::Table)
        .map_err(|error| {
            let offset = error.span().map_or(0, |span| span.start).min(raw.len());
            let prefix = &raw.as_bytes()[..offset];
            let line = prefix.iter().filter(|byte| **byte == b'\n').count() + 1;
            let column = prefix
                .iter()
                .rposition(|byte| *byte == b'\n')
                .map_or(offset + 1, |newline| offset - newline);
            CliError::Config(format!(
                "invalid TOML in {} at line {line}, column {column}",
                path.display()
            ))
        })
}

pub(crate) fn direct_system_config() -> Result<toml::Value, CliError> {
    let path = system_config_dir().join("config.toml");
    if !skip_implicit_config()
        && let Some(raw) = read_config_file(&path, false, "system configuration")?
    {
        return presets::explicit_layer(parse_shared_document(&raw, &path)?);
    }
    Ok(toml::Value::Table(Default::default()))
}

// System credentials must not inherit a destination controlled by a lower file layer.
fn validate_system_credential_destinations(
    system: &toml::Value,
    path: &Path,
) -> Result<(), CliError> {
    if let Some(upstream) = system.get("upstream").and_then(toml::Value::as_table) {
        for provider in ["openai", "anthropic"] {
            let has_credential = ["api_key", "auth_header", "api_key_helper", "oidc"]
                .iter()
                .any(|field| upstream.contains_key(&format!("{provider}_{field}")));
            if has_credential && !upstream.contains_key(&format!("{provider}_base_url")) {
                return Err(CliError::Config(format!(
                    "system upstream.{provider} credentials require upstream.{provider}_base_url written directly in the system file {}. Ask the administrator to add the URL or remove these credentials",
                    path.display()
                )));
            }
        }
    }
    Ok(())
}

fn read_shared_documents_for_startup(
    config_paths: Vec<(PathBuf, bool)>,
    validate_runtime: bool,
) -> Result<PreparedSharedDocument, CliError> {
    let mut layers = Vec::new();
    let mut system = toml::Value::Table(Default::default());
    let mut legacy_sources = Vec::new();
    for (path, required) in config_paths {
        let Some(raw) = read_config_file(&path, required, "configuration")? else {
            continue;
        };
        let parsed = parse_shared_document(&raw, &path)?;
        let legacy_observability = legacy_observability_sections(&parsed);
        if validate_runtime && !legacy_observability.is_empty() {
            return Err(CliError::Config(format!(
                "legacy observability config in {} is no longer supported: {}; configure \
                 observability in plugins.toml with `nemo-relay plugins edit`",
                path.display(),
                legacy_observability.join(", ")
            )));
        }
        if validate_runtime && parsed.get("plugins").is_some() {
            return Err(CliError::Config(format!(
                "plugin configuration in {} is no longer supported; move it to plugins.toml",
                path.display()
            )));
        }
        if !validate_runtime {
            let mut sections = legacy_observability;
            if parsed.get("plugins").is_some() {
                sections.push("plugins");
            }
            if !sections.is_empty() {
                legacy_sources.push(LegacyConfigSource {
                    path: path.clone(),
                    sections,
                });
            }
        }
        let origin = inspection::file_origin(&path, required);
        if origin.is_system() {
            system = presets::explicit_layer(parsed.clone())?;
            validate_system_credential_destinations(&system, &path)?;
        }
        layers.push((parsed, origin));
    }
    let (merged, origins) = presets::resolve_with_origins(layers)?;
    if validate_runtime
        && (merged.get("plugins").is_some() || !legacy_observability_sections(&merged).is_empty())
    {
        return Err(CliError::Config(
            "configure plugins and observability in plugins.toml with `nemo-relay plugins edit`"
                .into(),
        ));
    }
    Ok(PreparedSharedDocument {
        merged,
        system,
        legacy_sources,
        origins,
    })
}

fn finish_shared_config(
    shared: PreparedSharedDocument,
    plugin_config_paths: Vec<PathBuf>,
    apply_environment: fn(&mut GatewayConfig) -> Result<(), CliError>,
) -> Result<ResolvedConfig, CliError> {
    let mut sections = legacy_observability_sections(&shared.merged);
    if shared.merged.get("plugins").is_some() && !sections.contains(&"plugins") {
        sections.push("plugins");
    }
    if !sections.is_empty() {
        let sources = shared
            .legacy_sources
            .iter()
            .map(|source| format!("{} ({})", source.path.display(), source.sections.join(", ")))
            .collect::<Vec<_>>()
            .join("; ");
        let context = if sources.is_empty() {
            sections.join(", ")
        } else {
            sources
        };
        return Err(CliError::Config(format!(
            "legacy observability/plugin sections in config.toml ({context}) are unsupported; configure them in plugins.toml with `nemo-relay plugins edit`"
        )));
    }
    let plugin_toml = load_plugin_toml_config_from_paths(plugin_config_paths)?;
    let mut resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        ..ResolvedConfig::default()
    };
    apply_file_config(&mut resolved, shared.merged)?;
    apply_plugin_toml_config(&mut resolved, plugin_toml);
    resolved.gateway.system_settings = shared
        .origins
        .iter()
        .filter(|(key, origin)| {
            origin.is_system()
                && !resolved
                    .unknown_config_keys
                    .iter()
                    .any(|unknown| *key == unknown || key.starts_with(&format!("{unknown}.")))
        })
        .map(|(key, _)| key.clone())
        .collect();
    apply_environment(&mut resolved.gateway)?;
    Ok(resolved)
}

fn read_config_file(
    path: &Path,
    required: bool,
    description: &str,
) -> Result<Option<String>, CliError> {
    match path.try_exists() {
        Ok(false) if !required => Ok(None),
        Ok(false) => Err(CliError::Config(format!(
            "explicit {description} file {} does not exist",
            path.display()
        ))),
        Err(error) => Err(CliError::Config(format!(
            "failed to inspect {description} file {}: {error}",
            path.display()
        ))),
        Ok(true) => std::fs::read_to_string(path).map(Some).map_err(|error| {
            CliError::Config(format!(
                "failed to read {description} file {}: {error}",
                path.display()
            ))
        }),
    }
}

/// Returns true if any of the implicit config file locations exists on disk. Used by the
/// easy-path dispatcher to decide whether to launch setup (no config found) or proceed
/// with config-driven settings. Mirrors `config_paths(None)` but only checks existence.
pub(crate) fn any_config_file_exists() -> bool {
    config_paths(None).iter().any(|path| path.exists())
}

// Returns the config search path from lowest to highest precedence. An explicit path replaces the
// ambient user file; the system layer still applies.
fn config_paths(explicit: Option<&PathBuf>) -> Vec<PathBuf> {
    if let Some(path) = explicit {
        let mut paths = vec![path.clone()];
        if !skip_implicit_config() {
            paths.push(system_config_dir().join("config.toml"));
        }
        return paths;
    }
    if skip_implicit_config() {
        return Vec::new();
    }
    let mut paths = Vec::new();
    if let Some(user) = user_config_path() {
        paths.push(user);
    }
    paths.push(system_config_dir().join("config.toml"));
    paths
}

// Returns the plugin config search path from lowest to highest precedence. An explicit plugin
// target replaces the ambient user file; the system layer still applies.
fn plugin_config_paths(
    explicit: Option<&PathBuf>,
    plugin_config_path: Option<&PathBuf>,
) -> Vec<PathBuf> {
    if let Some(path) = explicit_plugin_config_path(explicit, plugin_config_path) {
        let mut paths = vec![path];
        paths.extend(implicit_plugin_config_paths(None));
        return paths;
    }
    implicit_plugin_config_paths(user_config_dir())
}

/// Resolves the low-precedence plugin document selected by explicit gateway configuration.
///
/// An explicit plugin path wins over the ambient user file. Otherwise an explicit `config.toml`
/// selects its sibling `plugins.toml`, matching runtime loading. `None` means normal user-layer
/// discovery applies.
pub(crate) fn explicit_plugin_config_path(
    config_path: Option<&PathBuf>,
    plugin_config_path: Option<&PathBuf>,
) -> Option<PathBuf> {
    plugin_config_path.cloned().or_else(|| {
        config_path.and_then(|path| path.parent().map(|parent| parent.join(PLUGINS_TOML)))
    })
}

fn implicit_plugin_config_paths(user_config_dir: Option<PathBuf>) -> Vec<PathBuf> {
    // The search-path logic lives in core; the gateway shares it so discovery stays identical.
    nemo_relay_plugin_host::default_plugin_config_paths(user_config_dir)
}

pub(crate) fn user_plugin_config_path() -> Option<PathBuf> {
    user_config_dir().map(|dir| dir.join(PLUGINS_TOML))
}

pub(crate) fn user_plugin_runtime_config() -> Result<Option<Value>, CliError> {
    Ok(
        load_plugin_toml_config_from_paths(plugin_config_paths(None, None))?
            .and_then(|config| config.value),
    )
}

#[cfg(feature = "__skip-implicit-config")]
fn skip_implicit_config() -> bool {
    env::var(TEST_SKIP_IMPLICIT_CONFIG_ENV).ok().as_deref() == Some("1")
}

#[cfg(not(feature = "__skip-implicit-config"))]
fn skip_implicit_config() -> bool {
    false
}

pub(crate) fn global_plugin_config_path() -> PathBuf {
    system_config_dir().join(PLUGINS_TOML)
}

// Resolves the user config using XDG first and HOME/USERPROFILE second. Returning `None` keeps
// config loading portable in minimal environments where no home directory is visible.
fn user_config_path() -> Option<PathBuf> {
    user_config_dir().map(|dir| dir.join("config.toml"))
}

/// Resolves the nemo-relay user config DIRECTORY (without trailing filename). Delegates to core's
/// resolver so the gateway, the editor, and the plugin runtime agree on the location.
pub(crate) fn user_config_dir() -> Option<PathBuf> {
    nemo_relay_plugin_host::user_config_dir()
}

/// Resolves the platform system config directory shared with the core plugin runtime.
pub(crate) fn system_config_dir() -> PathBuf {
    #[cfg(test)]
    if let Some(path) = TEST_SYSTEM_CONFIG_DIR.with(|value| value.borrow().clone()) {
        return path;
    }
    nemo_relay_plugin_host::system_config_dir()
}

#[cfg(test)]
thread_local! {
    static TEST_SYSTEM_CONFIG_DIR: std::cell::RefCell<Option<PathBuf>> = const { std::cell::RefCell::new(None) };
}

#[cfg(test)]
pub(crate) fn set_test_system_config_dir(path: Option<PathBuf>) -> Option<PathBuf> {
    TEST_SYSTEM_CONFIG_DIR.with(|value| value.replace(path))
}

// Applies the typed TOML config model to the resolved runtime config. Missing sections and fields
// are ignored, preserving defaults and prior merge layers.
fn apply_file_config(resolved: &mut ResolvedConfig, value: toml::Value) -> Result<(), CliError> {
    let config = parse_file_config(value)?;
    resolved.unknown_config_keys = config.unknown_keys();
    for key in &resolved.unknown_config_keys {
        log::warn!(
            target: "nemo_relay.configuration",
            event = "configuration_unknown_key",
            key = key.as_str();
            "Unknown configuration key ignored"
        );
    }
    if let Some(diagnostics) = config.diagnostics {
        diagnostics.validate()?;
        resolved.diagnostics = diagnostics;
    }
    apply_file_gateway_config(&mut resolved.gateway, config.gateway)?;
    if let Some(seconds) = config
        .daemon
        .and_then(|daemon| daemon.worker_idle_timeout_secs)
    {
        seconds.checked_mul(1_000).ok_or_else(|| {
            CliError::Config(
                "daemon.worker_idle_timeout_secs exceeds the supported duration".into(),
            )
        })?;
        std::time::Instant::now()
            .checked_add(std::time::Duration::from_secs(seconds))
            .ok_or_else(|| {
                CliError::Config(
                    "daemon.worker_idle_timeout_secs exceeds the supported duration".into(),
                )
            })?;
        resolved.daemon_worker_idle_timeout_secs = seconds;
    }
    apply_file_upstream_config(&mut resolved.gateway, config.upstream)?;
    apply_file_agents_config(&mut resolved.agents, config.agents);
    logging::apply_file_logging_config(&mut resolved.logging, config.logging)?;
    Ok(())
}

/// Checks the shared config shape and returns the unknown keys it would ignore.
pub(crate) fn validate_shared_config_shape(value: toml::Value) -> Result<Vec<String>, CliError> {
    Ok(parse_file_config(presets::validate_layer(value)?)?.unknown_keys())
}

/// Validate one editor target with runtime rules, without loading other files or credentials.
pub(crate) fn validate_config_document(value: toml::Value) -> Result<(), CliError> {
    let value = presets::validate_layer(value)?;
    if value.get("plugins").is_some() || !legacy_observability_sections(&value).is_empty() {
        return Err(CliError::Config(
            "configure plugins and observability in plugins.toml with `nemo-relay plugins edit`"
                .into(),
        ));
    }
    if let Some(logging) = value.get("daemon").and_then(|daemon| daemon.get("logging")) {
        let logging = logging.clone().try_into().map_err(|error| {
            CliError::Config(format!(
                "invalid daemon logging configuration shape: {error}"
            ))
        })?;
        logging::apply_file_logging_config(&mut LoggingConfig::default(), Some(logging))?;
    }
    // Deserialization diagnostics can include secret field values. Report shape errors without
    // their payload, then use the runtime's semantic checks for actionable validation errors.
    validate_shared_config_shape(value.clone()).map_err(|_| {
        CliError::Config(
            "invalid configuration shape; check field names and types in daemon, gateway, upstream, agents, and logging".into(),
        )
    })?;
    apply_file_config(&mut ResolvedConfig::default(), value)
}

fn parse_file_config(value: toml::Value) -> Result<FileConfig, CliError> {
    value
        .try_into()
        .map_err(|error| CliError::Config(format!("invalid gateway configuration shape: {error}")))
}

fn apply_file_gateway_config(
    gateway: &mut GatewayConfig,
    config: Option<FileGatewayConfig>,
) -> Result<(), CliError> {
    let Some(config) = config else {
        return Ok(());
    };
    if let Some(value) = config.max_hook_payload_bytes {
        gateway.max_hook_payload_bytes =
            validate_body_limit("gateway.max_hook_payload_bytes", value)?;
    }
    if let Some(value) = config.max_passthrough_body_bytes {
        gateway.max_passthrough_body_bytes =
            validate_body_limit("gateway.max_passthrough_body_bytes", value)?;
    }
    Ok(())
}

// Applies upstream LLM provider URLs. These are the bases for OpenAI- and Anthropic-shaped
// gateway routes; transparent `run` mode can still override them per invocation.
fn apply_file_upstream_config(
    gateway: &mut GatewayConfig,
    upstream: Option<FileUpstreamConfig>,
) -> Result<(), CliError> {
    let Some(upstream) = upstream else {
        return Ok(());
    };
    let FileUpstreamConfig {
        response_timeout_secs,
        insecure_http_model_hosts,
        openai_base_url,
        openai_auth_header,
        openai_api_key,
        openai_api_key_helper,
        openai_oidc,
        anthropic_base_url,
        gemini_base_url,
        anthropic_auth_header,
        anthropic_api_key,
        anthropic_api_key_helper,
        anthropic_oidc,
        chatgpt_codex_base_url,
        unknown: _,
    } = upstream;
    if let Some(hosts) = insecure_http_model_hosts {
        gateway.insecure_http_model_hosts = HttpModelHosts::parse(hosts)?;
    }
    if let Some(value) = response_timeout_secs {
        gateway.response_timeout_secs = value;
    }
    if let Some(value) = openai_base_url {
        if gateway.openai_base_url != value {
            gateway.openai_api_key = None;
            gateway.openai_api_key_helper = None;
            gateway.openai_oidc = None;
        }
        gateway.openai_base_url = validate_upstream_base_url_with_hosts(
            "upstream.openai_base_url",
            value,
            &gateway.insecure_http_model_hosts,
        )?;
        if openai_auth_header.is_none() {
            gateway.openai_auth_header = None;
        }
    }
    if let Some(value) = openai_auth_header {
        gateway.openai_auth_header =
            Some(validate_auth_header("upstream.openai_auth_header", value)?);
    }
    if let Some(value) = anthropic_base_url {
        if gateway.anthropic_base_url != value {
            gateway.anthropic_api_key = None;
            gateway.anthropic_api_key_helper = None;
            gateway.anthropic_oidc = None;
        }
        gateway.anthropic_base_url = validate_upstream_base_url_with_hosts(
            "upstream.anthropic_base_url",
            value,
            &gateway.insecure_http_model_hosts,
        )?;
        if anthropic_auth_header.is_none() {
            gateway.anthropic_auth_header = None;
        }
    }
    if let Some(value) = gemini_base_url {
        gateway.gemini_base_url = validate_upstream_base_url_with_hosts(
            "upstream.gemini_base_url",
            value,
            &gateway.insecure_http_model_hosts,
        )?;
    }
    if let Some(value) = anthropic_auth_header {
        gateway.anthropic_auth_header = Some(validate_auth_header(
            "upstream.anthropic_auth_header",
            value,
        )?);
    }
    if let Some(value) = openai_api_key {
        gateway.openai_api_key = Some(crate::upstream_auth::validate_api_key(
            "upstream.openai_api_key",
            value,
        )?);
    }
    if let Some(value) = openai_api_key_helper {
        gateway.openai_api_key_helper = Some(value);
    }
    if let Some(value) = openai_oidc {
        gateway.openai_oidc = Some(value);
    }
    if let Some(value) = anthropic_api_key {
        gateway.anthropic_api_key = Some(crate::upstream_auth::validate_api_key(
            "upstream.anthropic_api_key",
            value,
        )?);
    }
    if let Some(value) = anthropic_api_key_helper {
        gateway.anthropic_api_key_helper = Some(value);
    }
    if let Some(value) = anthropic_oidc {
        gateway.anthropic_oidc = Some(value);
    }
    if let Some(value) = chatgpt_codex_base_url {
        gateway.chatgpt_codex_base_url = Some(validate_chatgpt_codex_base_url(
            "upstream.chatgpt_codex_base_url",
            value,
        )?);
    }
    crate::upstream_auth::validate_config(gateway)?;
    Ok(())
}

#[derive(Debug, Clone)]
struct PluginTomlConfig {
    value: Option<Value>,
    dynamic_plugins: Vec<ResolvedDynamicPluginConfig>,
    dynamic_plugin_policy: DynamicPluginHostPolicy,
    contributing_sources: Vec<PathBuf>,
}

#[derive(Debug, Clone, Default, Deserialize)]
struct PluginTomlPluginsSection {
    #[serde(default)]
    dynamic: Vec<FileDynamicPluginConfig>,
    #[serde(default)]
    policy: Option<crate::plugins::policy::FileDynamicPluginHostPolicy>,
}

#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
struct FileDynamicPluginConfig {
    manifest: String,
    #[serde(default, rename = "managed")]
    _managed: bool,
    #[serde(default)]
    config: Option<Map<String, Value>>,
}

/// Returns the plugin configuration paths selected by the same rules as runtime resolution.
///
/// Diagnostics use this so they report the same explicit-or-user and system layers as
/// runtime resolution.
pub(crate) fn diagnostic_plugin_config_paths(
    explicit: Option<&PathBuf>,
    plugin_config_path: Option<&PathBuf>,
) -> Vec<PathBuf> {
    plugin_config_paths(explicit, plugin_config_path)
}

/// Returns the physical `plugins.toml` files that contribute effective runtime or dynamic
/// plugin configuration for the selected gateway configuration scope.
pub(crate) fn effective_plugin_toml_sources(
    explicit: Option<&PathBuf>,
    plugin_config_path: Option<&PathBuf>,
) -> Result<Vec<PathBuf>, CliError> {
    effective_plugin_toml_sources_from_paths(plugin_config_paths(explicit, plugin_config_path))
}

fn effective_plugin_toml_sources_from_paths<I>(paths: I) -> Result<Vec<PathBuf>, CliError>
where
    I: IntoIterator<Item = PathBuf>,
{
    let Some(config) = load_plugin_toml_config_from_paths(paths)? else {
        return Ok(Vec::new());
    };
    let mut sources = config.contributing_sources;
    sources.sort();
    sources.dedup();
    Ok(sources)
}

fn load_plugin_toml_config_from_paths<I>(paths: I) -> Result<Option<PluginTomlConfig>, CliError>
where
    I: IntoIterator<Item = PathBuf>,
{
    let paths = deduplicate_plugin_config_paths(paths);
    let mut dynamic_plugins = Vec::new();
    let mut dynamic_plugin_policy = DynamicPluginHostPolicy::default();
    let mut dynamic_plugin_indices = HashMap::new();
    let mut contributing_sources = Vec::new();
    let mut runtime_documents = Vec::new();

    for path in &paths {
        let Some(raw) = read_config_file(path, false, "plugin configuration")? else {
            continue;
        };
        let mut parsed = raw
            .parse::<toml::Table>()
            .map(toml::Value::Table)
            .map_err(|error| {
                CliError::Config(format!(
                    "invalid plugin TOML in {}: {error}",
                    path.display()
                ))
            })?;
        let resolved_plugins = resolve_dynamic_plugin_refs(path, &mut parsed)?;
        if !resolved_plugins.dynamic_plugins.is_empty()
            || resolved_plugins.dynamic_plugin_policy != DynamicPluginHostPolicy::default()
        {
            contributing_sources.push(path.clone());
        }
        for plugin in resolved_plugins.dynamic_plugins {
            if let Some(index) = dynamic_plugin_indices.get(&plugin.plugin_id) {
                // Dynamic plugin declarations layer by manifest ID. The later source owns the
                // effective manifest, lifecycle state, and opaque configuration.
                dynamic_plugins[*index] = plugin;
            } else {
                dynamic_plugin_indices.insert(plugin.plugin_id.clone(), dynamic_plugins.len());
                dynamic_plugins.push(plugin);
            }
        }
        dynamic_plugin_policy.merge_from(resolved_plugins.dynamic_plugin_policy);
        runtime_documents.push((
            path.clone(),
            serde_json::to_value(remove_dynamic_plugin_sections(parsed))
                .expect("toml value serializes to JSON"),
        ));
    }

    // Delegate merged runtime plugin config to the shared core primitive after dynamic refs have
    // been validated independently. Documents remain ordered from lowest to highest precedence.
    let resolved = merge_plugin_config_documents(runtime_documents).map_err(|err| match err {
        PluginError::InvalidConfig(message) => CliError::Config(message),
        other => CliError::Config(other.to_string()),
    })?;
    match resolved {
        Some((value, sources)) => {
            contributing_sources.extend(sources.iter().cloned());
            contributing_sources.sort();
            contributing_sources.dedup();
            Ok(Some(PluginTomlConfig {
                value: plugin_toml_runtime_value(value),
                dynamic_plugins,
                dynamic_plugin_policy,
                contributing_sources,
            }))
        }
        None => Ok((!dynamic_plugins.is_empty()
            || dynamic_plugin_policy != DynamicPluginHostPolicy::default())
        .then_some(PluginTomlConfig {
            value: None,
            dynamic_plugins,
            dynamic_plugin_policy,
            contributing_sources,
        })),
    }
}

fn apply_plugin_toml_config(resolved: &mut ResolvedConfig, plugin_toml: Option<PluginTomlConfig>) {
    let Some(plugin_toml) = plugin_toml else {
        return;
    };
    if let Some(value) = plugin_toml.value {
        resolved.gateway.plugin_config = Some(value);
    }
    resolved.dynamic_plugins = plugin_toml.dynamic_plugins;
    resolved.dynamic_plugin_policy = plugin_toml.dynamic_plugin_policy;
}

struct ResolvedDynamicPluginRefs {
    dynamic_plugins: Vec<ResolvedDynamicPluginConfig>,
    dynamic_plugin_policy: DynamicPluginHostPolicy,
}

fn resolve_dynamic_plugin_refs(
    source: &Path,
    value: &mut toml::Value,
) -> Result<ResolvedDynamicPluginRefs, CliError> {
    let Some(root) = value.as_table_mut() else {
        return Ok(ResolvedDynamicPluginRefs {
            dynamic_plugins: Vec::new(),
            dynamic_plugin_policy: DynamicPluginHostPolicy::default(),
        });
    };

    let plugins_value = root.get("plugins").cloned();
    let Some(plugins_value) = plugins_value else {
        return Ok(ResolvedDynamicPluginRefs {
            dynamic_plugins: Vec::new(),
            dynamic_plugin_policy: DynamicPluginHostPolicy::default(),
        });
    };

    let plugins: PluginTomlPluginsSection = plugins_value.try_into().map_err(|error| {
        CliError::Config(format!(
            "invalid dynamic plugin config in {}: {error}",
            source.display()
        ))
    })?;

    if let Some(toml::Value::Table(plugins_table)) = root.get_mut("plugins") {
        plugins_table.remove("dynamic");
        plugins_table.remove("policy");
        if plugins_table.is_empty() {
            root.remove("plugins");
        }
    }

    let mut resolved = Vec::with_capacity(plugins.dynamic.len());
    let mut seen_plugin_ids = HashSet::new();
    for dynamic in plugins.dynamic {
        let manifest_path = resolve_dynamic_manifest_path(source, &dynamic.manifest);
        let (manifest, manifest_ref) = load_bounded_dynamic_plugin_manifest_for_inspection(
            &manifest_path,
        )
        .map_err(|error| {
            CliError::Config(format!(
                "invalid dynamic plugin manifest referenced by {}: {error}",
                source.display()
            ))
        })?;
        let plugin_id = manifest.plugin.id.trim().to_owned();
        if !seen_plugin_ids.insert(plugin_id.clone()) {
            return Err(CliError::Config(format!(
                "duplicate dynamic plugin id '{}' in {}",
                plugin_id,
                source.display()
            )));
        }
        resolved.push(ResolvedDynamicPluginConfig {
            plugin_id,
            manifest_ref,
            has_explicit_config: dynamic.config.is_some(),
            config: dynamic.config.unwrap_or_default(),
            source: source.to_path_buf(),
        });
    }
    Ok(ResolvedDynamicPluginRefs {
        dynamic_plugins: resolved,
        dynamic_plugin_policy: plugins.policy.map(Into::into).unwrap_or_default(),
    })
}

fn resolve_dynamic_manifest_path(source: &Path, manifest: &str) -> PathBuf {
    let manifest = PathBuf::from(manifest);
    if manifest.is_absolute() {
        manifest
    } else {
        source
            .parent()
            .map(|parent| parent.join(&manifest))
            .unwrap_or(manifest)
    }
}

fn plugin_toml_runtime_value(value: Value) -> Option<Value> {
    match value {
        Value::Object(ref object) if object.is_empty() => None,
        other => Some(other),
    }
}

fn remove_dynamic_plugin_sections(mut value: toml::Value) -> toml::Value {
    if let Some(root) = value.as_table_mut()
        && let Some(toml::Value::Table(plugins)) = root.get_mut("plugins")
    {
        plugins.remove("dynamic");
        plugins.remove("policy");
        if plugins.is_empty() {
            root.remove("plugins");
        }
    }
    value
}

// Applies configured agent commands from the merged file configuration.
fn apply_file_agents_config(agents: &mut AgentConfigs, file_agents: Option<FileAgentsConfig>) {
    let Some(file_agents) = file_agents else {
        return;
    };
    if let Some(value) = file_agents.claude {
        agents.claude.command = value.command;
    }
    if let Some(value) = file_agents.codex {
        agents.codex.command = value.command;
    }
    if let Some(value) = file_agents.pi {
        agents.pi.command = value.command;
    }
}

// Applies environment variables after file configuration. Invalid bind values are ignored here to
// preserve existing startup behavior, while string values replace earlier layers when present.
fn apply_env_config(config: &mut GatewayConfig) -> Result<(), CliError> {
    if !config.system_settings.contains("gateway.bind")
        && let Ok(value) = std::env::var("NEMO_RELAY_GATEWAY_BIND")
        && let Ok(value) = value.parse()
    {
        config.bind = value;
    }
    if config.accepts_override("upstream.openai_base_url")
        && let Ok(value) = std::env::var("NEMO_RELAY_OPENAI_BASE_URL")
    {
        if config.openai_base_url != value {
            config.openai_api_key = None;
            config.openai_api_key_helper = None;
            config.openai_oidc_ignored |= config.openai_oidc.take().is_some();
        }
        replace_upstream_base_url(
            &mut config.openai_base_url,
            &mut config.openai_auth_header,
            validate_upstream_base_url_with_hosts(
                "NEMO_RELAY_OPENAI_BASE_URL",
                value,
                &config.insecure_http_model_hosts,
            )?,
        );
    }
    let allow_header = config.accepts_environment_header(false);
    apply_environment_auth_header(
        "NEMO_RELAY_OPENAI_AUTH_HEADER",
        &mut config.openai_auth_header,
        &mut config.openai_api_key,
        !allow_header,
    )?;
    if config.accepts_override("upstream.anthropic_base_url")
        && let Ok(value) = std::env::var("NEMO_RELAY_ANTHROPIC_BASE_URL")
    {
        if config.anthropic_base_url != value {
            config.anthropic_api_key = None;
            config.anthropic_api_key_helper = None;
            config.anthropic_oidc_ignored |= config.anthropic_oidc.take().is_some();
        }
        replace_upstream_base_url(
            &mut config.anthropic_base_url,
            &mut config.anthropic_auth_header,
            validate_upstream_base_url_with_hosts(
                "NEMO_RELAY_ANTHROPIC_BASE_URL",
                value,
                &config.insecure_http_model_hosts,
            )?,
        );
    }
    if config.accepts_override("upstream.gemini_base_url")
        && let Ok(value) = std::env::var("NEMO_RELAY_GEMINI_BASE_URL")
    {
        config.gemini_base_url = validate_upstream_base_url_with_hosts(
            "NEMO_RELAY_GEMINI_BASE_URL",
            value,
            &config.insecure_http_model_hosts,
        )?;
    }
    let allow_header = config.accepts_environment_header(true);
    apply_environment_auth_header(
        "NEMO_RELAY_ANTHROPIC_AUTH_HEADER",
        &mut config.anthropic_auth_header,
        &mut config.anthropic_api_key,
        !allow_header,
    )?;
    if !config
        .system_settings
        .contains("upstream.chatgpt_codex_base_url")
        && let Ok(value) = std::env::var("NEMO_RELAY_CHATGPT_CODEX_BASE_URL")
    {
        config.chatgpt_codex_base_url = Some(validate_chatgpt_codex_base_url(
            "NEMO_RELAY_CHATGPT_CODEX_BASE_URL",
            value,
        )?);
    }
    if !config
        .system_settings
        .contains("gateway.max_hook_payload_bytes")
        && let Ok(value) = std::env::var("NEMO_RELAY_MAX_HOOK_PAYLOAD_BYTES")
    {
        config.max_hook_payload_bytes =
            parse_env_body_limit("NEMO_RELAY_MAX_HOOK_PAYLOAD_BYTES", &value)?;
    }
    if !config
        .system_settings
        .contains("gateway.max_passthrough_body_bytes")
        && let Ok(value) = std::env::var("NEMO_RELAY_MAX_PASSTHROUGH_BODY_BYTES")
    {
        config.max_passthrough_body_bytes =
            parse_env_body_limit("NEMO_RELAY_MAX_PASSTHROUGH_BODY_BYTES", &value)?;
    }
    crate::upstream_auth::validate_config(config)?;
    Ok(())
}

// Managed workers accept provider secrets from their inherited environment but never allow a
// user's environment to change administrator-selected endpoints, limits, or listener settings.
// Provider environment credentials are ignored when that provider has an API key helper.
fn apply_managed_worker_env_config(config: &mut GatewayConfig) -> Result<(), CliError> {
    let allow_header = config.accepts_environment_header(false);
    apply_environment_auth_header(
        "NEMO_RELAY_OPENAI_AUTH_HEADER",
        &mut config.openai_auth_header,
        &mut config.openai_api_key,
        !allow_header,
    )?;
    let allow_header = config.accepts_environment_header(true);
    apply_environment_auth_header(
        "NEMO_RELAY_ANTHROPIC_AUTH_HEADER",
        &mut config.anthropic_auth_header,
        &mut config.anthropic_api_key,
        !allow_header,
    )?;
    crate::upstream_auth::validate_config(config)?;
    Ok(())
}

/// Credential owners and destination policy can block an environment header.
fn apply_environment_auth_header(
    name: &str,
    header: &mut Option<String>,
    key: &mut Option<String>,
    protected: bool,
) -> Result<(), CliError> {
    if !protected && let Ok(value) = std::env::var(name) {
        *header = Some(validate_auth_header(name, value)?);
        *key = None;
    }
    Ok(())
}

fn replace_upstream_base_url(
    base_url: &mut String,
    auth_header: &mut Option<String>,
    replacement: String,
) {
    if *base_url != replacement {
        *auth_header = None;
    }
    *base_url = replacement;
}

// Preserve Codex's normalized URL serialization, including a bare host's trailing slash.
fn validate_chatgpt_codex_base_url(name: &str, value: String) -> Result<String, CliError> {
    Ok(parse_upstream_base_url(name, &value)?.to_string())
}

// Preserve the trimmed spelling used to compare OpenAI and Anthropic credential destinations.
#[cfg(test)]
fn validate_upstream_base_url(name: &str, value: String) -> Result<String, CliError> {
    validate_upstream_base_url_with_hosts(name, value, &HttpModelHosts::default())
}
fn validate_upstream_base_url_with_hosts(
    name: &str,
    value: String,
    hosts: &HttpModelHosts,
) -> Result<String, CliError> {
    parse_upstream_base_url_with_hosts(name, &value, hosts)?;
    Ok(value.trim().to_string())
}

// Provider credentials may only travel over TLS, except to a loopback proxy. Reject URL
// components that would change the meaning of the request path appended by the gateway.
fn parse_upstream_base_url(name: &str, value: &str) -> Result<reqwest::Url, CliError> {
    parse_upstream_base_url_with_hosts(name, value, &HttpModelHosts::default())
}
fn parse_upstream_base_url_with_hosts(
    name: &str,
    value: &str,
    hosts: &HttpModelHosts,
) -> Result<reqwest::Url, CliError> {
    let value = value.trim();
    if value.is_empty() {
        return Err(CliError::Config(format!("{name} must not be empty")));
    }
    let url = reqwest::Url::parse(value)
        .map_err(|_| CliError::Config(format!("{name} must be a valid URL")))?;
    let host = url
        .host_str()
        .ok_or_else(|| CliError::Config(format!("{name} must include a host")))?;
    let loopback = host.eq_ignore_ascii_case("localhost")
        || host
            .trim_matches(['[', ']'])
            .parse::<std::net::IpAddr>()
            .is_ok_and(|address| address.is_loopback());
    if url.scheme() != "https"
        && !(url.scheme() == "http" && (loopback || hosts.allows_base_url(value, &url)))
    {
        return Err(CliError::Config(format!(
            "{name} must use https unless the host is loopback"
        )));
    }
    if !url.username().is_empty()
        || url.password().is_some()
        || url.query().is_some()
        || url.fragment().is_some()
    {
        return Err(CliError::Config(format!(
            "{name} must not include user information, a query, or a fragment"
        )));
    }
    Ok(url)
}

fn validate_auth_header(name: &str, value: String) -> Result<String, CliError> {
    let value = value.trim().to_string();
    if value.is_empty() {
        return Err(CliError::Config(format!("{name} must not be empty")));
    }
    HeaderValue::from_str(&value)
        .map_err(|_| CliError::Config(format!("{name} must be a valid HTTP header value")))?;
    Ok(value)
}

fn parse_env_body_limit(name: &str, raw: &str) -> Result<usize, CliError> {
    let value = raw.parse::<usize>().map_err(|error| {
        CliError::Config(format!("{name} must be a positive byte count: {error}"))
    })?;
    validate_body_limit(name, value)
}

fn validate_body_limit(name: &str, value: usize) -> Result<usize, CliError> {
    if value == 0 {
        return Err(CliError::Config(format!("{name} must be greater than 0")));
    }
    Ok(value)
}

// Recursively merges TOML tables and replaces scalar/array values from the higher-priority side.
// This lets user/project configs override individual nested keys without restating whole sections.
fn merge_toml(left: &mut toml::Value, right: toml::Value) {
    match (left, right) {
        (toml::Value::Table(left), toml::Value::Table(right)) => {
            for (key, value) in right {
                match left.get_mut(&key) {
                    Some(existing) => merge_toml(existing, value),
                    None => {
                        left.insert(key, value);
                    }
                }
            }
        }
        (left, right) => *left = right,
    }
}

// Upstream credentials are bound to the exact configured base URL, which is the identity of the
// provider's singleton upstream. A higher-priority layer that changes that identity without
// supplying a replacement credential must not inherit the credential for the old endpoint.
fn merge_gateway_config_toml(left: &mut toml::Value, mut right: toml::Value) {
    clear_credentials_for_replaced_upstreams(left, &right);
    merge_logging_sinks_by_path(left, &mut right, &["logging"]);
    merge_logging_sinks_by_path(left, &mut right, &["daemon", "logging"]);
    merge_toml(left, right);
}

fn clear_credentials_for_replaced_upstreams(left: &mut toml::Value, right: &toml::Value) {
    if let (Some(existing), Some(override_upstream)) = (
        left.get_mut("upstream").and_then(toml::Value::as_table_mut),
        right.get("upstream").and_then(toml::Value::as_table),
    ) {
        let defaults = GatewayConfig::default();
        for (base_url, default_url, credentials) in [
            (
                "openai_base_url",
                defaults.openai_base_url.as_str(),
                [
                    "openai_auth_header",
                    "openai_api_key",
                    "openai_api_key_helper",
                    "openai_oidc",
                ],
            ),
            (
                "anthropic_base_url",
                defaults.anthropic_base_url.as_str(),
                [
                    "anthropic_auth_header",
                    "anthropic_api_key",
                    "anthropic_api_key_helper",
                    "anthropic_oidc",
                ],
            ),
        ] {
            let endpoint_changed = override_upstream.get(base_url).is_some_and(|value| {
                value.as_str()
                    != Some(
                        existing
                            .get(base_url)
                            .and_then(toml::Value::as_str)
                            .unwrap_or(default_url),
                    )
            });
            for credential in credentials {
                // Replace a helper or a sign-in as a whole, even when the endpoint is unchanged:
                // mixing one layer's issuer with another layer's client ID names no real client.
                let whole_section =
                    credential.ends_with("_api_key_helper") || credential.ends_with("_oidc");
                let clear = if whole_section {
                    endpoint_changed || override_upstream.contains_key(credential)
                } else {
                    endpoint_changed && !override_upstream.contains_key(credential)
                };
                if clear {
                    existing.remove(credential);
                }
            }
        }
    }
}

fn merge_logging_sinks_by_path(left: &toml::Value, right: &mut toml::Value, section: &[&str]) {
    let lower = toml_value_at_path(left, section)
        .and_then(|logging| logging.get("sinks"))
        .and_then(toml::Value::as_array)
        .cloned()
        .unwrap_or_default();
    let Some(higher_value) = toml_value_at_path_mut(right, section)
        .and_then(toml::Value::as_table_mut)
        .and_then(|logging| logging.get_mut("sinks"))
    else {
        return;
    };
    let Some(higher) = higher_value.as_array().cloned() else {
        return;
    };
    *higher_value = toml::Value::Array(merge_logging_sink_lists(lower, higher));
}

fn toml_value_at_path_mut<'a>(
    value: &'a mut toml::Value,
    path: &[&str],
) -> Option<&'a mut toml::Value> {
    path.iter()
        .try_fold(value, |value, key| value.get_mut(*key))
}

fn merge_logging_sink_lists(lower: Vec<toml::Value>, higher: Vec<toml::Value>) -> Vec<toml::Value> {
    let lower = coalesce_logging_sinks(lower);
    let higher = coalesce_logging_sinks(higher);
    let mut lower_used = vec![false; lower.len()];
    let mut merged = Vec::with_capacity(lower.len() + higher.len());

    for higher_sink in higher {
        let identity = logging_sink_identity(&higher_sink);
        let lower_match = identity.as_ref().and_then(|path| {
            lower
                .iter()
                .position(|sink| logging_sink_identity(sink).as_ref() == Some(path))
        });
        if let Some(index) = lower_match {
            let mut sink = lower[index].clone();
            merge_toml(&mut sink, higher_sink);
            lower_used[index] = true;
            merged.push(sink);
        } else {
            merged.push(higher_sink);
        }
    }

    merged.extend(
        lower
            .into_iter()
            .enumerate()
            .filter_map(|(index, sink)| (!lower_used[index]).then_some(sink)),
    );
    merged
}

fn coalesce_logging_sinks(sinks: Vec<toml::Value>) -> Vec<toml::Value> {
    let mut coalesced: Vec<toml::Value> = Vec::with_capacity(sinks.len());
    for sink in sinks {
        let identity = logging_sink_identity(&sink);
        let existing = identity.as_ref().and_then(|path| {
            coalesced
                .iter()
                .position(|candidate| logging_sink_identity(candidate).as_ref() == Some(path))
        });
        if let Some(index) = existing {
            merge_toml(&mut coalesced[index], sink);
        } else {
            coalesced.push(sink);
        }
    }
    coalesced
}

fn logging_sink_path(sink: &toml::Value) -> Option<&str> {
    sink.as_table()?.get("path")?.as_str()
}

fn logging_sink_identity(sink: &toml::Value) -> Option<PathBuf> {
    let path = Path::new(logging_sink_path(sink)?);
    let absolute = if path.is_absolute() {
        path.to_path_buf()
    } else {
        std::env::current_dir().ok()?.join(path)
    };
    Some(logging_path_identity(&absolute))
}

// Keep merge-time identity aligned with core logging's runtime duplicate-path detection: prefer
// canonical paths, canonicalize an existing parent for not-yet-created sinks, then fall back to
// lexical component normalization.
fn logging_path_identity(path: &Path) -> PathBuf {
    if let Ok(canonical) = std::fs::canonicalize(path) {
        return canonical;
    }
    match path.parent() {
        Some(parent) if !parent.as_os_str().is_empty() => {
            let file_name = path.file_name().unwrap_or_default();
            if let Ok(canonical_parent) = std::fs::canonicalize(parent) {
                return canonical_parent.join(file_name);
            }
            normalize_path_components(parent).join(file_name)
        }
        _ => normalize_path_components(path),
    }
}

fn normalize_path_components(path: &Path) -> PathBuf {
    let mut normalized = PathBuf::new();
    for component in path.components() {
        match component {
            Component::CurDir => {}
            Component::ParentDir => {
                normalized.pop();
            }
            other => normalized.push(other.as_os_str()),
        }
    }
    normalized
}

fn legacy_observability_sections(value: &toml::Value) -> Vec<&'static str> {
    let mut sections = Vec::new();
    if value.get("exporters").is_some() {
        sections.push("[exporters]");
    }
    if value.get("observability").is_some() {
        sections.push("[observability]");
    }
    if value
        .get("export")
        .and_then(|export| export.get("openinference"))
        .is_some()
    {
        sections.push("[export.openinference]");
    }
    sections
}

// Parses JSON-valued CLI options into runtime metadata/config values and labels errors with the
// user-facing option name so callers can report which structured argument was malformed.
fn parse_json_option(name: &str, value: &str) -> Result<Value, CliError> {
    serde_json::from_str::<Value>(value)
        .map_err(|error| CliError::Config(format!("invalid {name}: {error}")))
}

/// Reads a non-empty UTF-8 header value as an owned string.
///
/// Invalid header bytes and empty strings are treated as absent so callers can preserve their
/// explicit fallback order without surfacing HTTP parsing details as gateway errors.
pub(crate) fn header_string(headers: &HeaderMap, name: &str) -> Option<String> {
    headers
        .get(name)
        .and_then(|value| value.to_str().ok())
        .filter(|value| !value.is_empty())
        .map(ToOwned::to_owned)
}

fn header_json(headers: &HeaderMap, name: &str) -> Option<Value> {
    header_string(headers, name).and_then(|raw| serde_json::from_str(&raw).ok())
}

#[cfg(test)]
#[path = "../../tests/coverage/shared/config_tests.rs"]
mod tests;
