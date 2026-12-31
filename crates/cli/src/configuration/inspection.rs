// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Configuration provenance and a redacted, non-activating inspection view.

use super::*;
use serde::Serialize;

pub(crate) type Origins = BTreeMap<String, Origin>;

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum Origin {
    #[default]
    Default,
    UserFile {
        #[serde(serialize_with = "serialize_origin_path")]
        path: PathBuf,
    },
    ExplicitFile {
        #[serde(serialize_with = "serialize_origin_path")]
        path: PathBuf,
    },
    SystemFile {
        #[serde(serialize_with = "serialize_origin_path")]
        path: PathBuf,
    },
    LoggingFile {
        #[serde(serialize_with = "serialize_origin_path")]
        path: PathBuf,
        selection: Box<Origin>,
    },
    Preset {
        name: String,
        definition: Box<Origin>,
        selection: Box<Origin>,
    },
    Environment {
        variable: String,
    },
    Flag {
        name: String,
    },
    Cleared {
        by: Box<Origin>,
    },
    Merged {
        sources: Vec<Origin>,
    },
}

fn serialize_origin_path<S: serde::Serializer>(
    path: &Path,
    serializer: S,
) -> Result<S::Ok, S::Error> {
    serializer.collect_str(&path.display())
}

impl Origin {
    pub(crate) fn is_system(&self) -> bool {
        matches!(self, Self::SystemFile { .. })
            || matches!(self, Self::Merged { sources } if sources.iter().any(Self::is_system))
    }
}

impl std::fmt::Display for Origin {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Default => f.write_str("built-in default"),
            Self::UserFile { path } => write!(f, "user file {}", path.display()),
            Self::ExplicitFile { path } => write!(f, "--config file {}", path.display()),
            Self::SystemFile { path } => write!(f, "system file {}", path.display()),
            Self::LoggingFile { path, selection } => write!(
                f,
                "logging file {}, selected by {selection}",
                path.display()
            ),
            Self::Preset {
                name,
                definition,
                selection,
            } => write!(
                f,
                "preset {name:?} defined in {definition}, selected by {selection}"
            ),
            Self::Environment { variable } => write!(f, "environment {variable}"),
            Self::Flag { name } => write!(f, "flag {name}"),
            Self::Cleared { by } => write!(f, "cleared by {by}"),
            Self::Merged { sources } => {
                for (index, source) in sources.iter().enumerate() {
                    if index > 0 {
                        f.write_str(" + ")?;
                    }
                    write!(f, "{source}")?;
                }
                Ok(())
            }
        }
    }
}

pub(super) fn file_origin(path: &Path, explicit: bool) -> Origin {
    if path == system_config_dir().join("config.toml") {
        Origin::SystemFile { path: path.into() }
    } else if explicit {
        Origin::ExplicitFile { path: path.into() }
    } else {
        Origin::UserFile { path: path.into() }
    }
}

/// Quote path components that could otherwise collide with nested setting names.
pub(super) fn key_component(key: &str) -> String {
    if !key.is_empty()
        && key
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'-'))
    {
        key.into()
    } else {
        serde_json::to_string(key).expect("string serialization cannot fail")
    }
}

/// Tables merge recursively; arrays are values. In particular a sink list can retain
/// entries from several files, so its origin names all contributing merge layers.
fn leaves(value: &toml::Value, prefix: &str, out: &mut BTreeMap<String, toml::Value>) {
    if let Some(table) = value.as_table() {
        for (key, child) in table {
            let component = key_component(key);
            let key = if prefix.is_empty() {
                component
            } else {
                format!("{prefix}.{component}")
            };
            leaves(child, &key, out);
        }
    } else {
        out.insert(prefix.into(), value.clone());
    }
}

pub(super) fn merge_with_origins(
    left: &mut toml::Value,
    origins: &mut Origins,
    right: toml::Value,
    origin: &Origin,
) {
    let mut incoming = BTreeMap::new();
    leaves(&right, "", &mut incoming);
    merge_gateway_config_toml(left, right);
    let mut effective = BTreeMap::new();
    leaves(left, "", &mut effective);
    let removed_credentials: std::collections::BTreeSet<_> = origins
        .iter()
        .filter_map(|(key, source)| {
            if matches!(source, Origin::Cleared { .. }) {
                return None;
            }
            let mut parts = key.split('.');
            let section = parts.next()?;
            let field = parts.next()?;
            if section != "upstream"
                || !["_auth_header", "_api_key", "_api_key_helper", "_oidc"]
                    .iter()
                    .any(|suffix| field.ends_with(suffix))
            {
                return None;
            }
            let root = format!("upstream.{field}");
            (!effective
                .keys()
                .any(|path| path == &root || path.starts_with(&format!("{root}."))))
            .then_some(root)
        })
        .collect();
    origins.retain(|key, source| {
        effective.contains_key(key)
            || (matches!(source, Origin::Cleared { .. })
                && !effective
                    .keys()
                    .any(|path| path.starts_with(&format!("{key}."))))
    });
    for key in removed_credentials {
        origins.insert(
            key,
            Origin::Cleared {
                by: Box::new(origin.clone()),
            },
        );
    }
    for (key, value) in incoming {
        if !effective.contains_key(&key) {
            continue;
        }
        let source = if matches!(key.as_str(), "logging.sinks" | "daemon.logging.sinks")
            && effective[&key] != value
        {
            match origins.get(&key) {
                Some(previous) if value.as_array().is_some_and(Vec::is_empty) => previous.clone(),
                Some(previous) => Origin::Merged {
                    sources: vec![previous.clone(), origin.clone()],
                },
                None => origin.clone(),
            }
        } else {
            origin.clone()
        };
        origins.insert(key, source);
    }
}

#[derive(Debug, Serialize)]
pub(crate) struct Setting {
    pub setting: String,
    pub value: Value,
    pub origin: Origin,
}

pub(crate) struct Inspection {
    pub settings: BTreeMap<String, Setting>,
    pub origins: Origins,
    pub document: toml::Value,
    pub system_document: toml::Value,
    pub unknown_keys: Vec<String>,
}

impl Inspection {
    pub(crate) fn insert(&mut self, key: &str, value: Value) {
        let origin = self
            .origins
            .get(key)
            .cloned()
            .or_else(|| {
                let mut sources = Vec::new();
                for (path, origin) in &self.origins {
                    if path.starts_with(&format!("{key}.")) && !sources.contains(origin) {
                        sources.push(origin.clone());
                    }
                }
                match sources.len() {
                    0 => None,
                    1 => sources.pop(),
                    _ => Some(Origin::Merged { sources }),
                }
            })
            .unwrap_or_default();
        self.settings.insert(
            key.into(),
            Setting {
                setting: key.into(),
                value,
                origin,
            },
        );
    }

    pub(crate) fn insert_tree(&mut self, prefix: &str, value: Value) {
        if let Value::Object(fields) = value {
            for (key, value) in fields {
                self.insert_tree(&format!("{prefix}.{}", key_component(&key)), value);
            }
        } else {
            self.insert(prefix, value);
        }
    }
}

pub(crate) const SERVER_SETTINGS: [(&str, &str, &str); 7] = [
    ("bind", "gateway.bind", "NEMO_RELAY_GATEWAY_BIND"),
    (
        "openai_base_url",
        "upstream.openai_base_url",
        "NEMO_RELAY_OPENAI_BASE_URL",
    ),
    (
        "anthropic_base_url",
        "upstream.anthropic_base_url",
        "NEMO_RELAY_ANTHROPIC_BASE_URL",
    ),
    (
        "gemini_base_url",
        "upstream.gemini_base_url",
        "NEMO_RELAY_GEMINI_BASE_URL",
    ),
    (
        "chatgpt_codex_base_url",
        "upstream.chatgpt_codex_base_url",
        "NEMO_RELAY_CHATGPT_CODEX_BASE_URL",
    ),
    (
        "max_hook_payload_bytes",
        "gateway.max_hook_payload_bytes",
        "NEMO_RELAY_MAX_HOOK_PAYLOAD_BYTES",
    ),
    (
        "max_passthrough_body_bytes",
        "gateway.max_passthrough_body_bytes",
        "NEMO_RELAY_MAX_PASSTHROUGH_BODY_BYTES",
    ),
];

/// Uses the runtime's file decoder and override functions, without loading plugins,
/// opening listeners, invoking key helpers, or reading sign-in tokens.
pub(crate) fn inspect(
    args: &GatewayOverrides,
    flag_sources: &Origins,
    separate_logging_file: bool,
) -> Result<Inspection, CliError> {
    let shared = match args
        .prepared
        .as_deref()
        .and_then(PreparedConfig::take_document)
    {
        Some(shared) => shared,
        None => read_shared_documents_for_startup(
            config_paths(args.config.as_ref())
                .into_iter()
                .map(|path| {
                    let required = args.config.as_ref() == Some(&path);
                    (path, required)
                })
                .collect(),
            true,
        )?,
    };
    let mut resolved = ResolvedConfig::default();
    // Fail without echoing any untrusted TOML value into a configuration dump.
    let mut runtime_document = shared.merged.clone();
    if separate_logging_file && let Some(table) = runtime_document.as_table_mut() {
        table.remove("logging");
    }
    apply_file_config(&mut resolved, runtime_document).map_err(|_| {
        CliError::Config("invalid shared configuration; run doctor to diagnose it".into())
    })?;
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
    let before_env = resolved.gateway.clone();
    apply_env_config(&mut resolved.gateway)?;
    let mut origins = shared.origins;
    origins.retain(|key, _| {
        !resolved
            .unknown_config_keys
            .iter()
            .any(|unknown| key == unknown || key.starts_with(&format!("{unknown}.")))
    });
    for (_, key, variable) in SERVER_SETTINGS {
        if env::var(variable).is_ok() && resolved.gateway.accepts_override(key) {
            origins.insert(
                key.into(),
                Origin::Environment {
                    variable: variable.into(),
                },
            );
        }
    }
    for (provider, anthropic) in [("openai", false), ("anthropic", true)] {
        let key = format!("upstream.{provider}_auth_header");
        let variable = format!("NEMO_RELAY_{}_AUTH_HEADER", provider.to_uppercase());
        if resolved.gateway.accepts_environment_header(anthropic) && env::var(&variable).is_ok() {
            origins.insert(key, Origin::Environment { variable });
        }
    }
    mark_cleared_credentials(&before_env, &resolved.gateway, &mut origins);
    let before_flags = resolved.gateway.clone();
    apply_server_overrides(&mut resolved.gateway, args)?;
    for (key, source) in flag_sources {
        if resolved.gateway.accepts_override(key) {
            origins.insert(key.clone(), source.clone());
        }
    }
    mark_cleared_credentials(&before_flags, &resolved.gateway, &mut origins);
    let mut report = Inspection {
        settings: BTreeMap::new(),
        origins,
        document: shared.merged,
        system_document: shared.system,
        unknown_keys: resolved.unknown_config_keys,
    };
    let g = &resolved.gateway;
    for (key, value) in [
        ("gateway.bind", serde_json::json!(g.bind)),
        (
            "gateway.max_hook_payload_bytes",
            serde_json::json!(g.max_hook_payload_bytes),
        ),
        (
            "gateway.max_passthrough_body_bytes",
            serde_json::json!(g.max_passthrough_body_bytes),
        ),
        (
            "upstream.openai_base_url",
            serde_json::json!(g.openai_base_url),
        ),
        (
            "upstream.anthropic_base_url",
            serde_json::json!(g.anthropic_base_url),
        ),
        (
            "upstream.gemini_base_url",
            serde_json::json!(g.gemini_base_url),
        ),
        (
            "upstream.chatgpt_codex_base_url",
            serde_json::json!(g.chatgpt_codex_base_url),
        ),
        (
            "upstream.response_timeout_secs",
            serde_json::json!(g.response_timeout_secs),
        ),
        (
            "upstream.insecure_http_model_hosts",
            serde_json::json!(g.insecure_http_model_hosts),
        ),
        (
            "agents.claude.command",
            serde_json::json!(resolved.agents.claude.command),
        ),
        (
            "agents.codex.command",
            serde_json::json!(resolved.agents.codex.command),
        ),
        (
            "agents.pi.command",
            serde_json::json!(resolved.agents.pi.command),
        ),
        (
            "daemon.worker_idle_timeout_secs",
            serde_json::json!(resolved.daemon_worker_idle_timeout_secs),
        ),
    ] {
        report.insert(key, value);
    }
    // Credential-bearing sections are intentionally opaque, including helper commands and
    // OIDC extra parameters. Unknown fields and inactive presets are never dumped.
    for (field, present) in credential_presence(g) {
        report.insert(
            &format!("upstream.{field}"),
            if present {
                Value::String("<redacted>".into())
            } else {
                Value::Null
            },
        );
    }
    for (provider, anthropic, variable) in [
        ("openai", false, "OPENAI_API_KEY"),
        ("anthropic", true, "ANTHROPIC_API_KEY"),
    ] {
        if crate::upstream_auth::fallback_api_key(g, anthropic)?.is_some() {
            let key = format!("upstream.{provider}_api_key");
            report.origins.insert(
                key.clone(),
                Origin::Environment {
                    variable: variable.into(),
                },
            );
            report.insert(&key, Value::String("<redacted>".into()));
        }
    }
    for (key, value) in [
        (
            "http_request",
            serde_json::json!(resolved.openshell_middleware.http_request),
        ),
        (
            "http_response",
            serde_json::json!(resolved.openshell_middleware.http_response),
        ),
        (
            "websocket",
            serde_json::json!(resolved.openshell_middleware.websocket),
        ),
    ] {
        report.insert_tree(&format!("openshell_middleware.{key}"), value);
    }
    report.insert_tree("diagnostics", serde_json::json!({"enabled": resolved.diagnostics.enabled, "http_read": resolved.diagnostics.http_read, "limits": resolved.diagnostics.limits}));
    Ok(report)
}

fn credential_presence(config: &GatewayConfig) -> [(&'static str, bool); 8] {
    [
        ("openai_auth_header", config.openai_auth_header.is_some()),
        ("openai_api_key", config.openai_api_key.is_some()),
        (
            "openai_api_key_helper",
            config.openai_api_key_helper.is_some(),
        ),
        ("openai_oidc", config.openai_oidc.is_some()),
        (
            "anthropic_auth_header",
            config.anthropic_auth_header.is_some(),
        ),
        ("anthropic_api_key", config.anthropic_api_key.is_some()),
        (
            "anthropic_api_key_helper",
            config.anthropic_api_key_helper.is_some(),
        ),
        ("anthropic_oidc", config.anthropic_oidc.is_some()),
    ]
}

fn mark_cleared_credentials(before: &GatewayConfig, after: &GatewayConfig, origins: &mut Origins) {
    for ((field, was), (_, now)) in credential_presence(before)
        .into_iter()
        .zip(credential_presence(after))
    {
        if !was || now {
            continue;
        }
        let (provider, url_changed) = if field.starts_with("openai_") {
            ("openai", before.openai_base_url != after.openai_base_url)
        } else {
            (
                "anthropic",
                before.anthropic_base_url != after.anthropic_base_url,
            )
        };
        let has_header = if provider == "openai" {
            after.openai_auth_header.is_some()
        } else {
            after.anthropic_auth_header.is_some()
        };
        let cause = if field.ends_with("_api_key") && !url_changed && has_header {
            "auth_header"
        } else {
            "base_url"
        };
        let by = origins
            .get(&format!("upstream.{provider}_{cause}"))
            .cloned()
            .unwrap_or_default();
        let key = format!("upstream.{field}");
        origins.retain(|path, _| !path.starts_with(&format!("{key}.")));
        origins.insert(key, Origin::Cleared { by: Box::new(by) });
    }
}

pub(crate) fn enforce_system_logging_document(
    config: &mut LoggingConfig,
    system: &toml::Value,
    prefix: &str,
) -> Result<(), CliError> {
    let section: Vec<_> = prefix.split('.').collect();
    let Some(_) = toml_value_at_path(system, &section) else {
        return Ok(());
    };
    // Start with the selected logger, not the old personal configuration. Convert
    // through the existing file shape so sink identity and partial system entries
    // use the same merge and validation rules as ordinary file configuration.
    fn omit_nulls(value: &mut Value) {
        match value {
            Value::Object(fields) => {
                fields.retain(|_, value| !value.is_null());
                for value in fields.values_mut() {
                    omit_nulls(value);
                }
            }
            Value::Array(values) => {
                for value in values {
                    omit_nulls(value);
                }
            }
            _ => {}
        }
    }
    let mut selected = serde_json::Map::new();
    for (key, mut value) in logging_values(config) {
        omit_nulls(&mut value);
        selected.insert(key.trim_start_matches("logging.").into(), value);
    }
    let selected =
        toml::Value::try_from(Value::Object(selected)).expect("logging settings serialize to TOML");
    let mut document = toml::Value::Table([("logging".into(), selected)].into_iter().collect());
    merge_system_logging_document(&mut document, system, prefix);
    *config = resolve_logging_from_document(&document, &["logging"])?;
    Ok(())
}

pub(crate) fn merge_system_logging_document(
    document: &mut toml::Value,
    system: &toml::Value,
    prefix: &str,
) {
    let section: Vec<_> = prefix.split('.').collect();
    if let Some(policy) = toml_value_at_path(system, &section) {
        let patch = toml::Value::Table([("logging".into(), policy.clone())].into_iter().collect());
        merge_gateway_config_toml(document, patch);
    }
}

// A matching system sink replaces only the fields written in that entry.
pub(crate) fn selected_sinks_contribute(selected: &toml::Value, policy: &toml::Value) -> bool {
    let lower = coalesce_logging_sinks(selected.as_array().cloned().unwrap_or_default());
    let higher = coalesce_logging_sinks(policy.as_array().cloned().unwrap_or_default());
    lower.iter().any(|sink| {
        let identity = logging_sink_identity(sink);
        let replacement = higher
            .iter()
            .find(|candidate| identity.is_some() && logging_sink_identity(candidate) == identity);
        match replacement {
            None => true,
            Some(replacement) => sink
                .as_table()
                .is_some_and(|fields| fields.keys().any(|key| replacement.get(key).is_none())),
        }
    })
}

pub(crate) fn logging_values(config: &LoggingConfig) -> BTreeMap<String, Value> {
    use nemo_relay_logging::{FileLogSinkFailurePolicy, LogFormat, LogLevel, LogSinkConfig};
    fn level(value: LogLevel) -> &'static str {
        match value {
            LogLevel::Error => "error",
            LogLevel::Warn => "warn",
            LogLevel::Info => "info",
            LogLevel::Debug => "debug",
            LogLevel::Trace => "trace",
        }
    }
    fn format(value: LogFormat) -> &'static str {
        match value {
            LogFormat::Human => "human",
            LogFormat::Jsonl => "jsonl",
        }
    }
    BTreeMap::from([
        ("logging.level".into(), serde_json::json!(level(config.level))),
        ("logging.stderr_enabled".into(), serde_json::json!(config.stderr_enabled)),
        ("logging.stderr_format".into(), serde_json::json!(format(config.stderr_format))),
        ("logging.flush_interval_millis".into(), serde_json::json!(config.flush_interval_millis)),
        ("logging.sinks".into(), Value::Array(config.sinks.iter().map(|sink| {
            let LogSinkConfig::File(sink) = sink;
            serde_json::json!({
                "path": sink.path, "level": level(sink.level), "format": format(sink.format),
                "queue_capacity": sink.queue_capacity,
                "failure_policy": match sink.failure_policy { FileLogSinkFailurePolicy::Required => "required", FileLogSinkFailurePolicy::Optional => "optional" },
                "max_file_size_bytes": sink.rotation.map(|rotation| rotation.max_file_size_bytes()),
                "retained_files": sink.rotation.map(|rotation| rotation.retained_files()),
            })
        }).collect())),
    ])
}

#[cfg(test)]
#[path = "../../tests/coverage/shared/config_inspection_tests.rs"]
mod tests;
