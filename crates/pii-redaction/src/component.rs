// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! PII redaction plugin component contract.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use nemo_relay_codecs::resolve::{ProviderSurface, supported_codec_names};
use nemo_relay_diagnostics::{ComponentRegistration, DiagnosticOutcome, ExtensionRegistration};
use nemo_relay_plugin_host::{
    ConfigDiagnostic, ConfigPolicy, DiagnosticLevel, Plugin, PluginComponentSpec, PluginError,
    Result as PluginResult, UnsupportedBehavior, apply_global_config_policy, deregister_plugin,
};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as Json};

use super::builtin::{
    CompiledBuiltinBackend, is_valid_json_pointer, llm_sanitize_request_callback,
    llm_sanitize_response_callback, tool_sanitize_callback,
    trajectory_llm_request_projection_callback, trajectory_llm_response_projection_callback,
};
#[cfg(test)]
pub(crate) use super::builtin::{hex_sha256, mask_text};
use super::detectors::{detector_regex_pattern, supported_detector_summary};
use super::local::register_local_backend;
pub use super::local::{clear_local_backend_provider, register_local_backend_provider};
pub use super::local_edits::{LocalDocument, LocalTextDetector, register_local_llm_edits};
use super::publication_diagnostics::PublicationDiagnostics;

/// The plugin kind reserved for the built-in privacy component.
pub const PII_REDACTION_PLUGIN_KIND: &str = "pii_redaction";
pub(super) const DEFAULT_CUSTOM_MARK_PAYLOAD_POLICY: &str = "redact_all_leaves";

/// Top-level PII redaction component wrapper.
#[derive(Debug, Clone)]
pub struct ComponentSpec {
    /// Whether the component should be activated.
    pub enabled: bool,
    /// Component-local PII redaction config.
    pub config: PiiRedactionConfig,
}

impl ComponentSpec {
    /// Creates an enabled PII redaction component spec.
    pub fn new(config: PiiRedactionConfig) -> Self {
        Self {
            enabled: true,
            config,
        }
    }
}

impl From<ComponentSpec> for PluginComponentSpec {
    fn from(value: ComponentSpec) -> Self {
        let Json::Object(config) = serde_json::to_value(value.config)
            .expect("PII redaction config should serialize to an object")
        else {
            unreachable!("PII redaction config must serialize to an object");
        };

        PluginComponentSpec {
            kind: PII_REDACTION_PLUGIN_KIND.to_string(),
            enabled: value.enabled,
            config,
        }
    }
}

/// A document against which an explicit managed LLM selector is evaluated.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize, schemars::JsonSchema,
)]
pub enum TargetDocument {
    /// Serialized request annotation.
    #[serde(rename = "llm.request.normalized")]
    RequestNormalized,
    /// Provider request body (without headers).
    #[serde(rename = "llm.request.provider")]
    RequestProvider,
    /// Serialized response annotation.
    #[serde(rename = "llm.response.normalized")]
    ResponseNormalized,
    /// Provider response body, or finalized aggregate for streams.
    #[serde(rename = "llm.response.provider")]
    ResponseProvider,
}

/// Exact and recursive selectors for one recording document.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(deny_unknown_fields)]
pub struct DocumentTarget {
    /// Document root used to resolve all selectors in this group.
    pub document: TargetDocument,
    /// Exact RFC 6901 pointers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub paths: Vec<String>,
    /// Pointer globs with whole-segment wildcards.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub globs: Vec<String>,
}

/// Canonical config document for the PII redaction component.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PiiRedactionConfig {
    /// PII redaction config schema version.
    #[serde(default = "default_pii_redaction_config_version")]
    pub version: u32,
    /// Backend mode: `builtin`, `targeted`, or `local_model`.
    #[serde(default = "default_mode", skip_serializing_if = "is_default_mode")]
    #[schemars(schema_with = "mode_schema")]
    pub mode: String,
    /// Whether to sanitize managed LLM request payloads.
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub input: bool,
    /// Whether to sanitize managed LLM response payloads.
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub output: bool,
    /// Whether to sanitize mark event observability fields.
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub mark: bool,
    /// Whether to sanitize managed tool request payloads.
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub tool_input: bool,
    /// Whether to sanitize managed tool response payloads.
    #[serde(default = "default_true", skip_serializing_if = "is_true")]
    pub tool_output: bool,
    /// Guardrail priority. Lower values run earlier.
    #[serde(
        default = "default_priority",
        skip_serializing_if = "is_default_priority"
    )]
    pub priority: i32,
    /// Compatibility fallback codec for LLM-managed surfaces without an active
    /// per-call codec.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(schema_with = "codec_schema")]
    pub codec: Option<String>,
    /// Ordered redaction profiles. When present, legacy backend and surface
    /// fields must be omitted. Targeted profiles apply to their named documents.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub profiles: Vec<PiiRedactionProfile>,
    /// Document-scoped selectors for `mode = "targeted"`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub targets: Vec<DocumentTarget>,
    /// Built-in backend settings used when `mode = "builtin"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub builtin: Option<BuiltinBackendConfig>,
    /// Local-backend settings used when `mode = "local_model"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local: Option<LocalBackendConfig>,
    /// Component-local unsupported-config policy.
    #[serde(default)]
    pub policy: ConfigPolicy,
}

impl Default for PiiRedactionConfig {
    fn default() -> Self {
        Self {
            version: default_pii_redaction_config_version(),
            mode: default_mode(),
            input: true,
            output: true,
            mark: true,
            tool_input: true,
            tool_output: true,
            priority: default_priority(),
            codec: None,
            profiles: Vec::new(),
            targets: Vec::new(),
            builtin: None,
            local: None,
            policy: ConfigPolicy::default(),
        }
    }
}

/// One ordered redaction policy within the singleton PII component.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct PiiRedactionProfile {
    /// Whether this profile registers runtime sanitizers.
    #[serde(default = "default_true")]
    pub enabled: bool,
    /// Backend mode: `builtin`, `targeted`, or `local_model`.
    #[serde(default = "default_mode")]
    #[schemars(schema_with = "mode_schema")]
    pub mode: String,
    /// Guardrail priority. Lower values run earlier; array order breaks ties.
    #[serde(default = "default_priority")]
    pub priority: i32,
    /// Document-scoped selectors for `mode = "targeted"`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub targets: Vec<DocumentTarget>,
    /// Built-in backend settings used when `mode = "builtin"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub builtin: Option<BuiltinBackendConfig>,
    /// Local-backend settings used when `mode = "local_model"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub local: Option<LocalBackendConfig>,
}

impl Default for PiiRedactionProfile {
    fn default() -> Self {
        Self {
            enabled: true,
            mode: default_mode(),
            priority: default_priority(),
            targets: Vec::new(),
            builtin: None,
            local: None,
        }
    }
}

/// Built-in redaction backend settings.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct BuiltinBackendConfig {
    /// Optional semantic sanitization preset.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(schema_with = "builtin_preset_schema")]
    pub preset: Option<String>,
    /// Action applied to matching string leaves.
    #[serde(
        default = "default_builtin_action",
        skip_serializing_if = "is_default_builtin_action"
    )]
    #[schemars(schema_with = "builtin_action_schema")]
    pub action: String,
    /// Exact RFC 6901 JSON-pointer paths to sanitize. Empty together with
    /// [`Self::target_path_globs`] means every string leaf, except that
    /// `action = "remove"` requires an explicit selector.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_paths: Vec<String>,
    /// JSON-pointer glob paths to sanitize. A whole `*` segment matches one
    /// object key or array index; a whole `**` segment matches zero or more segments.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub target_path_globs: Vec<String>,
    /// Regex pattern used when `action = "regex_replace"` or `action = "redact"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pattern: Option<String>,
    /// Built-in detector preset used when you do not want to write a regex.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detector: Option<String>,
    /// Replacement text used when `action = "regex_replace"` or `action = "redact"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub replacement: Option<String>,
    /// Masking token used when `action = "mask"`. Defaults to `*`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub mask_char: Option<String>,
    /// Number of leading characters to keep when `action = "mask"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unmasked_prefix: Option<usize>,
    /// Number of trailing characters to keep when `action = "mask"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub unmasked_suffix: Option<usize>,
    /// How the trajectory preset handles opaque custom-mark payloads.
    #[serde(
        default = "default_custom_mark_payload_policy",
        skip_serializing_if = "is_default_custom_mark_payload_policy"
    )]
    #[schemars(schema_with = "custom_mark_payload_policy_schema")]
    pub custom_mark_payload_policy: String,
    /// Exact string values that the trajectory preset may preserve for each typed metric attribute.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metric_string_attribute_allowlist: BTreeMap<String, Vec<String>>,
}

impl Default for BuiltinBackendConfig {
    fn default() -> Self {
        Self {
            preset: None,
            action: default_builtin_action(),
            target_paths: Vec::new(),
            target_path_globs: Vec::new(),
            pattern: None,
            detector: None,
            replacement: None,
            mask_char: None,
            unmasked_prefix: None,
            unmasked_suffix: None,
            custom_mark_payload_policy: default_custom_mark_payload_policy(),
            metric_string_attribute_allowlist: BTreeMap::new(),
        }
    }
}

/// Local-backend settings for a future in-process local-model runtime.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct LocalBackendConfig {
    /// Optional local-model backend identifier.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    /// Optional model identifier reserved for future local-model runtimes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model_id: Option<String>,
    /// Optional detector profile reserved for future local-model runtimes.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detector_profile: Option<String>,
    /// Whether a future local-model backend may use network calls.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_network: Option<bool>,
    /// Target latency budget hint for a future local-model backend.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_latency_ms: Option<u64>,
}

nemo_relay_runtime::editor_config! {
    impl PiiRedactionConfig {
        mode => {
            label: "mode",
            kind: Enum,
            values: ["builtin", "targeted", "local_model"],
        },
        input => { label: "input", kind: Boolean },
        output => { label: "output", kind: Boolean },
        mark => { label: "mark", kind: Boolean },
        tool_input => { label: "tool_input", kind: Boolean },
        tool_output => { label: "tool_output", kind: Boolean },
        priority => { label: "priority", kind: Integer },
        codec => {
            label: "codec",
            kind: Enum,
            values: ["openai_chat", "openai_responses", "anthropic_messages", "oci_genai", "gemini_generate_content"],
            optional: true,
        },
        profiles => { label: "profiles", kind: List, list: &PII_REDACTION_PROFILE_LIST_ITEM },
        targets => { label: "targets", kind: List, list: &DOCUMENT_TARGET_ITEM },
        builtin => {
            label: "builtin",
            kind: Section,
            optional: true,
            nested: BuiltinBackendConfig,
            default: BuiltinBackendConfig,
        },
        local => {
            label: "local",
            kind: Section,
            optional: true,
            nested: LocalBackendConfig,
            default: LocalBackendConfig,
        },
        policy => {
            label: "policy",
            kind: Section,
            nested: ConfigPolicy,
            default: ConfigPolicy,
        },
    }
}

nemo_relay_runtime::editor_config! {
    impl PiiRedactionProfile {
        enabled => { label: "enabled", kind: Boolean },
        mode => {
            label: "mode",
            kind: Enum,
            values: ["builtin", "targeted", "local_model"],
        },
        priority => { label: "priority", kind: Integer },
        targets => { label: "targets", kind: List, list: &DOCUMENT_TARGET_ITEM },
        builtin => {
            label: "builtin",
            kind: Section,
            optional: true,
            nested: BuiltinBackendConfig,
            default: BuiltinBackendConfig,
        },
        local => {
            label: "local",
            kind: Section,
            optional: true,
            nested: LocalBackendConfig,
            default: LocalBackendConfig,
        },
    }
}

nemo_relay_runtime::editor_config! {
    impl DocumentTarget {
        document => { label: "document", kind: Enum, values: ["llm.request.normalized", "llm.request.provider", "llm.response.normalized", "llm.response.provider"] },
        paths => { label: "paths", kind: List, list: &nemo_relay_runtime::config_editor::STRING_LIST_ITEM },
        globs => { label: "globs", kind: List, list: &nemo_relay_runtime::config_editor::STRING_LIST_ITEM },
    }
}

static DOCUMENT_TARGET_ITEM: nemo_relay_runtime::config_editor::EditorListItemSpec =
    nemo_relay_runtime::config_editor::EditorListItemSpec {
        kind: nemo_relay_runtime::config_editor::EditorFieldKind::Section,
        schema: Some(
            <DocumentTarget as nemo_relay_runtime::config_editor::EditorConfig>::editor_schema,
        ),
        default: Some(
            || serde_json::json!({"document": "llm.response.normalized", "globs": ["/reasoning_parts/*/text"]}),
        ),
        tagged_union: None,
        list_item: None,
    };

fn pii_redaction_profile_editor_schema() -> &'static nemo_relay_runtime::config_editor::EditorSchema
{
    <PiiRedactionProfile as nemo_relay_runtime::config_editor::EditorConfig>::editor_schema()
}

fn default_pii_redaction_profile_editor_value() -> Json {
    serde_json::to_value(PiiRedactionProfile::default())
        .expect("PII redaction profile should serialize")
}

static PII_REDACTION_PROFILE_LIST_ITEM: nemo_relay_runtime::config_editor::EditorListItemSpec =
    nemo_relay_runtime::config_editor::EditorListItemSpec {
        kind: nemo_relay_runtime::config_editor::EditorFieldKind::Section,
        schema: Some(pii_redaction_profile_editor_schema),
        default: Some(default_pii_redaction_profile_editor_value),
        tagged_union: None,
        list_item: None,
    };

nemo_relay_runtime::editor_config! {
    impl BuiltinBackendConfig {
        preset => {
            label: "preset",
            kind: Enum,
            values: ["trajectory_context"],
            optional: true,
        },
        action => {
            label: "action",
            kind: Enum,
            values: ["remove", "redact", "regex_replace", "hash", "mask"],
        },
        target_paths => { label: "target_paths", kind: List, list: &nemo_relay_runtime::config_editor::STRING_LIST_ITEM },
        target_path_globs => { label: "target_path_globs", kind: List, list: &nemo_relay_runtime::config_editor::STRING_LIST_ITEM },
        pattern => { label: "pattern", kind: String, optional: true },
        detector => {
            label: "detector",
            kind: Enum,
            values: [
                "email",
                "phone",
                "api_key",
                "ip_address",
                "ipv6",
                "url",
                "uuid",
                "bearer_token",
                "jwt",
                "credit_card",
                "aws_access_key_id",
                "aws_secret_access_key",
                "gcp_api_key",
                "azure_storage_account_key",
            ],
            optional: true,
        },
        replacement => { label: "replacement", kind: String, optional: true },
        mask_char => { label: "mask_char", kind: String, optional: true },
        unmasked_prefix => { label: "unmasked_prefix", kind: Integer, optional: true },
        unmasked_suffix => { label: "unmasked_suffix", kind: Integer, optional: true },
        custom_mark_payload_policy => {
            label: "custom_mark_payload_policy",
            kind: Enum,
            values: ["preserve", "redact_all_leaves"],
        },
        metric_string_attribute_allowlist => {
            label: "metric_string_attribute_allowlist",
            kind: Json,
        },
    }
}

nemo_relay_runtime::editor_config! {
    impl LocalBackendConfig {
        backend => { label: "backend", kind: String, optional: true },
        model_id => { label: "model_id", kind: String, optional: true },
        detector_profile => { label: "detector_profile", kind: String, optional: true },
        allow_network => { label: "allow_network", kind: Boolean, optional: true },
        max_latency_ms => { label: "max_latency_ms", kind: Integer, optional: true },
    }
}

struct PiiRedactionPlugin;

impl Plugin for PiiRedactionPlugin {
    fn plugin_kind(&self) -> &str {
        PII_REDACTION_PLUGIN_KIND
    }

    fn allows_multiple_components(&self) -> bool {
        false
    }

    fn validate(&self, plugin_config: &Map<String, Json>) -> Vec<ConfigDiagnostic> {
        validate_pii_redaction_plugin_config(plugin_config)
    }

    fn validate_with_policy(
        &self,
        plugin_config: &Map<String, Json>,
        policy: &ConfigPolicy,
    ) -> Vec<ConfigDiagnostic> {
        validate_pii_redaction_plugin_config_with_policy(plugin_config, Some(policy))
    }

    fn register<'a>(
        &'a self,
        plugin_config: &Map<String, Json>,
        ctx: &'a mut dyn nemo_relay_plugin_host::PluginRegistrationContext,
    ) -> Pin<Box<dyn Future<Output = PluginResult<()>> + Send + 'a>> {
        let parsed = parse_pii_redaction_config(plugin_config);
        let has_profiles = plugin_config.contains_key("profiles");
        Box::pin(async move {
            let config = parsed?;
            if has_profiles {
                validate_profile_targets(&config).map_err(PluginError::InvalidConfig)?;
            }
            register_pii_redaction_backend(config, ctx)
        })
    }
}

/// Registers the `pii_redaction` component kind in the plugin registry.
pub fn register_pii_redaction_component() -> PluginResult<()> {
    nemo_relay_plugin_host::register_builtin_plugin(Arc::new(PiiRedactionPlugin))
}

/// Deregisters the `pii_redaction` component kind from the plugin registry.
pub fn deregister_pii_redaction_component() -> bool {
    deregister_plugin(PII_REDACTION_PLUGIN_KIND)
}

/// Returns the JSON Schema for the PII redaction component configuration.
pub fn pii_redaction_config_schema() -> serde_json::Value {
    serde_json::to_value(schemars::schema_for!(PiiRedactionConfig))
        .expect("PII redaction config schema should serialize")
}

fn mode_schema(generator: &mut schemars::r#gen::SchemaGenerator) -> schemars::schema::Schema {
    string_enum_schema(
        generator,
        &["builtin", "targeted", "local_model"],
        Some("builtin"),
    )
}

fn builtin_action_schema(
    generator: &mut schemars::r#gen::SchemaGenerator,
) -> schemars::schema::Schema {
    string_enum_schema(
        generator,
        &["remove", "redact", "regex_replace", "hash", "mask"],
        Some("remove"),
    )
}

fn builtin_preset_schema(
    generator: &mut schemars::r#gen::SchemaGenerator,
) -> schemars::schema::Schema {
    string_enum_schema(generator, &["trajectory_context"], None)
}

fn custom_mark_payload_policy_schema(
    generator: &mut schemars::r#gen::SchemaGenerator,
) -> schemars::schema::Schema {
    string_enum_schema(
        generator,
        &["preserve", "redact_all_leaves"],
        Some(DEFAULT_CUSTOM_MARK_PAYLOAD_POLICY),
    )
}

fn codec_schema(generator: &mut schemars::r#gen::SchemaGenerator) -> schemars::schema::Schema {
    let codec_names = supported_codec_names();
    string_enum_schema(generator, &codec_names, None)
}

fn string_enum_schema(
    generator: &mut schemars::r#gen::SchemaGenerator,
    values: &[&str],
    default: Option<&str>,
) -> schemars::schema::Schema {
    let mut schema: schemars::schema::SchemaObject =
        <String as schemars::JsonSchema>::json_schema(generator).into();
    schema.enum_values = Some(
        values
            .iter()
            .map(|value| Json::String((*value).into()))
            .collect(),
    );
    if let Some(default) = default {
        schema.metadata().default = Some(Json::String(default.into()));
    }
    schema.into()
}

fn register_pii_redaction_backend(
    config: PiiRedactionConfig,
    ctx: &mut dyn nemo_relay_plugin_host::PluginRegistrationContext,
) -> PluginResult<()> {
    let diagnostics = PublicationDiagnostics::new(
        ctx.diagnostics_context()
            .and_then(|context| context.downcast_ref::<nemo_relay_diagnostics::Diagnostics>()),
    );
    if !config.profiles.is_empty() {
        let profiles = config.profiles.clone();
        for (index, profile) in profiles.into_iter().enumerate() {
            if !profile.enabled {
                continue;
            }
            let profile_name = format!("profile_{index}");
            let profile_config = profile_as_legacy_config(&config, profile);
            register_single_pii_redaction_backend(
                profile_config,
                ctx,
                Some(&profile_name),
                &diagnostics,
            )?;
        }
        return Ok(());
    }

    register_single_pii_redaction_backend(config, ctx, None, &diagnostics)
}

fn register_single_pii_redaction_backend(
    config: PiiRedactionConfig,
    ctx: &mut dyn nemo_relay_plugin_host::PluginRegistrationContext,
    profile_name: Option<&str>,
    diagnostics: &PublicationDiagnostics,
) -> PluginResult<()> {
    validate_targets(&config).map_err(PluginError::InvalidConfig)?;
    match config.mode.as_str() {
        "targeted" => register_targeted_backend(config, ctx, profile_name, diagnostics),
        "builtin" => register_builtin_backend(config, ctx, profile_name, diagnostics),
        "local_model" => register_local_backend(config, ctx, profile_name),
        other => Err(PluginError::InvalidConfig(format!(
            "unsupported PII redaction mode '{other}'"
        ))),
    }
}

fn profile_as_legacy_config(
    component: &PiiRedactionConfig,
    profile: PiiRedactionProfile,
) -> PiiRedactionConfig {
    PiiRedactionConfig {
        version: component.version,
        mode: profile.mode,
        input: true,
        output: true,
        mark: true,
        tool_input: true,
        tool_output: true,
        priority: profile.priority,
        codec: component.codec.clone(),
        profiles: Vec::new(),
        targets: profile.targets,
        builtin: profile.builtin,
        local: profile.local,
        policy: component.policy,
    }
}

fn parse_pii_redaction_config(
    plugin_config: &Map<String, Json>,
) -> PluginResult<PiiRedactionConfig> {
    serde_json::from_value(Json::Object(plugin_config.clone())).map_err(|err| {
        PluginError::InvalidConfig(format!("invalid PII redaction plugin config: {err}"))
    })
}

fn validate_pii_redaction_plugin_config(
    plugin_config: &Map<String, Json>,
) -> Vec<ConfigDiagnostic> {
    validate_pii_redaction_plugin_config_with_policy(plugin_config, None)
}

fn validate_pii_redaction_plugin_config_with_policy(
    plugin_config: &Map<String, Json>,
    policy: Option<&ConfigPolicy>,
) -> Vec<ConfigDiagnostic> {
    let mut config = match parse_pii_redaction_config(plugin_config) {
        Ok(config) => config,
        Err(err) => {
            return vec![ConfigDiagnostic {
                level: DiagnosticLevel::Error,
                code: "pii_redaction.invalid_plugin_config".to_string(),
                component: Some(PII_REDACTION_PLUGIN_KIND.to_string()),
                field: None,
                message: err.to_string(),
            }];
        }
    };
    if let Some(policy) = policy {
        config.policy = apply_global_config_policy(config.policy, policy);
    }

    let mut diagnostics = vec![];

    validate_unknown_fields(
        &mut diagnostics,
        &config.policy,
        Some(PII_REDACTION_PLUGIN_KIND.to_string()),
        plugin_config,
        &[
            "version",
            "mode",
            "input",
            "output",
            "mark",
            "tool_input",
            "tool_output",
            "priority",
            "codec",
            "profiles",
            "targets",
            "builtin",
            "local",
            "policy",
        ],
    );
    validate_policy_fields(&mut diagnostics, &config.policy, plugin_config);
    if plugin_config.contains_key("profiles") {
        validate_profile_configuration(&mut diagnostics, plugin_config, &config);
        validate_version(&mut diagnostics, &config.policy, config.version);
        validate_codec_requirements(&mut diagnostics, &config.policy, &config);
        return diagnostics;
    }

    validate_section_fields(
        &mut diagnostics,
        &config.policy,
        plugin_config,
        "builtin",
        &[
            "preset",
            "action",
            "target_paths",
            "target_path_globs",
            "pattern",
            "detector",
            "replacement",
            "mask_char",
            "unmasked_prefix",
            "unmasked_suffix",
            "custom_mark_payload_policy",
            "metric_string_attribute_allowlist",
        ],
    );
    validate_section_fields(
        &mut diagnostics,
        &config.policy,
        plugin_config,
        "local",
        &[
            "backend",
            "model_id",
            "detector_profile",
            "allow_network",
            "max_latency_ms",
        ],
    );
    validate_version(&mut diagnostics, &config.policy, config.version);
    validate_mode(&mut diagnostics, &config.policy, &config);
    validate_surface_selection(&mut diagnostics, &config.policy, &config);
    validate_codec_requirements(&mut diagnostics, &config.policy, &config);
    validate_builtin_mode_requirements(&mut diagnostics, &config.policy, plugin_config, &config);
    validate_builtin_action_requirements(&mut diagnostics, &config.policy, plugin_config, &config);
    validate_local_mode_requirements(&mut diagnostics, &config.policy, plugin_config, &config);

    diagnostics
}

fn validate_profile_configuration(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    plugin_config: &Map<String, Json>,
    config: &PiiRedactionConfig,
) {
    if let Err(message) = validate_profile_targets(config) {
        diagnostics.push(ConfigDiagnostic {
            level: DiagnosticLevel::Error,
            code: "pii_redaction.invalid_targets".into(),
            component: Some(PII_REDACTION_PLUGIN_KIND.into()),
            field: Some("targets".into()),
            message,
        });
    }
    const LEGACY_FIELDS: &[&str] = &[
        "mode",
        "input",
        "output",
        "mark",
        "targets",
        "tool_input",
        "tool_output",
        "priority",
        "builtin",
        "local",
    ];
    for field in LEGACY_FIELDS {
        if plugin_config.contains_key(*field) && (*field != "targets" || config.targets.is_empty())
        {
            push_policy_diag(
                diagnostics,
                config.policy.unsupported_value,
                "pii_redaction.unsupported_value",
                Some(PII_REDACTION_PLUGIN_KIND.to_string()),
                Some((*field).to_string()),
                format!("legacy field '{field}' cannot be combined with profiles"),
            );
        }
    }

    if !config.profiles.iter().any(|profile| profile.enabled) {
        push_policy_diag(
            diagnostics,
            config.policy.unsupported_value,
            "pii_redaction.unsupported_value",
            Some(PII_REDACTION_PLUGIN_KIND.to_string()),
            Some("profiles".to_string()),
            "profiles must contain at least one enabled redaction profile".to_string(),
        );
        return;
    }

    let raw_profiles = plugin_config
        .get("profiles")
        .and_then(Json::as_array)
        .expect("successfully parsed profiles must be an array");
    for (index, (profile, raw_profile)) in
        config.profiles.iter().zip(raw_profiles.iter()).enumerate()
    {
        let Json::Object(raw_profile) = raw_profile else {
            continue;
        };
        let profile_config = profile_as_legacy_config(config, profile.clone());
        let mut profile_diagnostics = Vec::new();
        validate_unknown_fields(
            &mut profile_diagnostics,
            &config.policy,
            Some(PII_REDACTION_PLUGIN_KIND.to_string()),
            raw_profile,
            &["enabled", "mode", "priority", "targets", "builtin", "local"],
        );
        validate_section_fields(
            &mut profile_diagnostics,
            &config.policy,
            raw_profile,
            "builtin",
            &[
                "preset",
                "action",
                "target_paths",
                "target_path_globs",
                "pattern",
                "detector",
                "replacement",
                "mask_char",
                "unmasked_prefix",
                "unmasked_suffix",
                "custom_mark_payload_policy",
                "metric_string_attribute_allowlist",
            ],
        );
        validate_section_fields(
            &mut profile_diagnostics,
            &config.policy,
            raw_profile,
            "local",
            &[
                "backend",
                "model_id",
                "detector_profile",
                "allow_network",
                "max_latency_ms",
            ],
        );
        validate_mode(&mut profile_diagnostics, &config.policy, &profile_config);
        validate_builtin_mode_requirements(
            &mut profile_diagnostics,
            &config.policy,
            raw_profile,
            &profile_config,
        );
        validate_builtin_action_requirements(
            &mut profile_diagnostics,
            &config.policy,
            raw_profile,
            &profile_config,
        );
        validate_local_mode_requirements(
            &mut profile_diagnostics,
            &config.policy,
            raw_profile,
            &profile_config,
        );
        if profile.mode == "local_model" && !raw_profile.contains_key("local") {
            push_policy_diag(
                &mut profile_diagnostics,
                config.policy.unsupported_value,
                "pii_redaction.unsupported_value",
                Some(PII_REDACTION_PLUGIN_KIND.to_string()),
                Some("local".to_string()),
                "`local` settings are required for a local-model profile".to_string(),
            );
        }
        prefix_profile_diagnostics(&mut profile_diagnostics, index);
        diagnostics.extend(profile_diagnostics);
    }
}

fn validate_profile_targets(config: &PiiRedactionConfig) -> std::result::Result<(), String> {
    if config.targets.is_empty() {
        Ok(())
    } else {
        Err(
            "top-level targets cannot be combined with profiles; move them into a targeted profile"
                .into(),
        )
    }
}

fn prefix_profile_diagnostics(diagnostics: &mut [ConfigDiagnostic], index: usize) {
    let prefix = format!("profiles[{index}]");
    for diagnostic in diagnostics {
        diagnostic.field = Some(match diagnostic.field.take() {
            Some(field) => format!("{prefix}.{field}"),
            None => prefix.clone(),
        });
    }
}

fn validate_mode(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    config: &PiiRedactionConfig,
) {
    if let Err(message) = validate_targets(config) {
        diagnostics.push(ConfigDiagnostic {
            level: DiagnosticLevel::Error,
            code: "pii_redaction.invalid_targets".into(),
            component: Some(PII_REDACTION_PLUGIN_KIND.into()),
            field: Some("targets".into()),
            message,
        });
    }
    if matches!(config.mode.as_str(), "builtin" | "targeted" | "local_model") {
        return;
    }

    push_policy_diag(
        diagnostics,
        policy.unsupported_value,
        "pii_redaction.unsupported_value",
        Some(PII_REDACTION_PLUGIN_KIND.to_string()),
        Some("mode".to_string()),
        "mode must be 'builtin', 'targeted', or 'local_model'".to_string(),
    );
}

fn validate_surface_selection(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    config: &PiiRedactionConfig,
) {
    if config.input || config.output || config.mark || config.tool_input || config.tool_output {
        return;
    }

    push_policy_diag(
        diagnostics,
        policy.unsupported_value,
        "pii_redaction.unsupported_value",
        Some(PII_REDACTION_PLUGIN_KIND.to_string()),
        None,
        "at least one redaction surface must be enabled".to_string(),
    );
}

fn validate_local_mode_requirements(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    plugin_config: &Map<String, Json>,
    config: &PiiRedactionConfig,
) {
    if config.mode == "local_model" {
        return;
    }
    if !plugin_config.contains_key("local") {
        return;
    }

    push_policy_diag(
        diagnostics,
        policy.unsupported_value,
        "pii_redaction.unsupported_value",
        Some(PII_REDACTION_PLUGIN_KIND.to_string()),
        Some("local".to_string()),
        "`local` settings are valid only when mode = 'local_model'".to_string(),
    );
}

fn validate_builtin_mode_requirements(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    plugin_config: &Map<String, Json>,
    config: &PiiRedactionConfig,
) {
    if matches!(config.mode.as_str(), "builtin" | "targeted") {
        if plugin_config.contains_key("builtin") {
            return;
        }
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "pii_redaction.unsupported_value",
            Some(PII_REDACTION_PLUGIN_KIND.to_string()),
            Some("builtin".to_string()),
            "`builtin` settings are required when mode = 'builtin'".to_string(),
        );
        return;
    }
    if !plugin_config.contains_key("builtin") {
        return;
    }

    push_policy_diag(
        diagnostics,
        policy.unsupported_value,
        "pii_redaction.unsupported_value",
        Some(PII_REDACTION_PLUGIN_KIND.to_string()),
        Some("builtin".to_string()),
        "`builtin` settings are valid only when mode = 'builtin'".to_string(),
    );
}

fn validate_builtin_action_requirements(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    plugin_config: &Map<String, Json>,
    config: &PiiRedactionConfig,
) {
    let Some(builtin) = config.builtin.as_ref() else {
        return;
    };

    for (index, target_path) in builtin.target_paths.iter().enumerate() {
        if !is_valid_json_pointer(target_path) {
            push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "pii_redaction.unsupported_value",
                Some(PII_REDACTION_PLUGIN_KIND.to_string()),
                Some(format!("builtin.target_paths[{index}]")),
                "builtin.target_paths entries must be valid RFC 6901 JSON pointers".to_string(),
            );
        }
    }
    for (index, target_path_glob) in builtin.target_path_globs.iter().enumerate() {
        if !is_valid_json_pointer(target_path_glob) {
            push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "pii_redaction.unsupported_value",
                Some(PII_REDACTION_PLUGIN_KIND.to_string()),
                Some(format!("builtin.target_path_globs[{index}]")),
                "builtin.target_path_globs entries must be valid RFC 6901 JSON pointers"
                    .to_string(),
            );
        }
    }

    if builtin.preset.is_some() {
        validate_builtin_preset_requirements(diagnostics, policy, plugin_config, builtin);
        return;
    }

    if builtin.action == "remove"
        && config.targets.is_empty()
        && builtin.target_paths.is_empty()
        && builtin.target_path_globs.is_empty()
    {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "pii_redaction.unsupported_value",
            Some(PII_REDACTION_PLUGIN_KIND.to_string()),
            Some("builtin.target_paths".to_string()),
            "builtin.action = 'remove' requires at least one builtin.target_paths or builtin.target_path_globs selector"
                .to_string(),
        );
    }

    let custom_policy_configured = plugin_config
        .get("builtin")
        .and_then(Json::as_object)
        .is_some_and(|builtin| builtin.contains_key("custom_mark_payload_policy"));
    if custom_policy_configured {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "pii_redaction.unsupported_value",
            Some(PII_REDACTION_PLUGIN_KIND.to_string()),
            Some("builtin.custom_mark_payload_policy".to_string()),
            "builtin.custom_mark_payload_policy requires builtin.preset = 'trajectory_context'"
                .to_string(),
        );
    }

    let metric_allowlist_configured = plugin_config
        .get("builtin")
        .and_then(Json::as_object)
        .is_some_and(|builtin| builtin.contains_key("metric_string_attribute_allowlist"));
    if metric_allowlist_configured {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "pii_redaction.unsupported_value",
            Some(PII_REDACTION_PLUGIN_KIND.to_string()),
            Some("builtin.metric_string_attribute_allowlist".to_string()),
            "builtin.metric_string_attribute_allowlist requires builtin.preset = 'trajectory_context'"
                .to_string(),
        );
    }

    if !matches!(
        builtin.action.as_str(),
        "remove" | "redact" | "regex_replace" | "hash" | "mask"
    ) {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "pii_redaction.unsupported_value",
            Some(PII_REDACTION_PLUGIN_KIND.to_string()),
            Some("builtin.action".to_string()),
            "builtin.action must be 'remove', 'redact', 'regex_replace', 'hash', or 'mask'"
                .to_string(),
        );
    }

    if matches!(builtin.action.as_str(), "regex_replace" | "redact")
        && builtin.pattern.is_none()
        && builtin.detector.is_none()
    {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "pii_redaction.unsupported_value",
            Some(PII_REDACTION_PLUGIN_KIND.to_string()),
            Some("builtin.pattern".to_string()),
            "builtin.pattern or builtin.detector is required when builtin.action = 'regex_replace' or 'redact'"
                .to_string(),
        );
    }

    if builtin.pattern.is_some() && builtin.detector.is_some() {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "pii_redaction.unsupported_value",
            Some(PII_REDACTION_PLUGIN_KIND.to_string()),
            Some("builtin.detector".to_string()),
            "builtin.pattern and builtin.detector cannot both be set".to_string(),
        );
    }

    if let Some(pattern) = builtin.pattern.as_deref()
        && let Err(err) = Regex::new(pattern)
    {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "pii_redaction.unsupported_value",
            Some(PII_REDACTION_PLUGIN_KIND.to_string()),
            Some("builtin.pattern".to_string()),
            format!("invalid builtin matcher regex '{pattern}': {err}"),
        );
    }

    if builtin
        .detector
        .as_deref()
        .is_some_and(|detector| detector_regex_pattern(detector).is_none())
    {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "pii_redaction.unsupported_value",
            Some(PII_REDACTION_PLUGIN_KIND.to_string()),
            Some("builtin.detector".to_string()),
            format!(
                "builtin.detector must be one of the supported built-in detector presets ({})",
                supported_detector_summary()
            ),
        );
    }

    if builtin.action == "mask"
        && builtin
            .mask_char
            .as_deref()
            .is_some_and(|mask_char| mask_char.is_empty())
    {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "pii_redaction.unsupported_value",
            Some(PII_REDACTION_PLUGIN_KIND.to_string()),
            Some("builtin.mask_char".to_string()),
            "builtin.mask_char must not be empty when builtin.action = 'mask'".to_string(),
        );
    }
}

fn validate_builtin_preset_requirements(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    plugin_config: &Map<String, Json>,
    builtin: &BuiltinBackendConfig,
) {
    if builtin.preset.as_deref() != Some("trajectory_context") {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "pii_redaction.unsupported_value",
            Some(PII_REDACTION_PLUGIN_KIND.to_string()),
            Some("builtin.preset".to_string()),
            "builtin.preset must be 'trajectory_context'".to_string(),
        );
    }
    if !matches!(
        builtin.custom_mark_payload_policy.as_str(),
        "preserve" | "redact_all_leaves"
    ) {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "pii_redaction.unsupported_value",
            Some(PII_REDACTION_PLUGIN_KIND.to_string()),
            Some("builtin.custom_mark_payload_policy".to_string()),
            "builtin.custom_mark_payload_policy must be 'preserve' or 'redact_all_leaves'"
                .to_string(),
        );
    }
    if let Err(message) =
        validate_metric_string_attribute_allowlist(&builtin.metric_string_attribute_allowlist)
    {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "pii_redaction.unsupported_value",
            Some(PII_REDACTION_PLUGIN_KIND.to_string()),
            Some("builtin.metric_string_attribute_allowlist".to_string()),
            message,
        );
    }
    let raw_builtin = plugin_config.get("builtin").and_then(Json::as_object);
    for field in [
        "action",
        "detector",
        "pattern",
        "target_paths",
        "target_path_globs",
        "mask_char",
        "unmasked_prefix",
        "unmasked_suffix",
    ] {
        if raw_builtin.is_some_and(|raw| raw.contains_key(field)) {
            push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "pii_redaction.unsupported_value",
                Some(PII_REDACTION_PLUGIN_KIND.to_string()),
                Some(format!("builtin.{field}")),
                format!("builtin.{field} cannot be combined with builtin.preset"),
            );
        }
    }
}

pub(super) fn validate_metric_string_attribute_allowlist(
    allowlist: &BTreeMap<String, Vec<String>>,
) -> Result<(), String> {
    for (attribute, values) in allowlist {
        if attribute.trim().is_empty() {
            return Err(
                "builtin.metric_string_attribute_allowlist keys must not be blank".to_string(),
            );
        }
        if values.is_empty() {
            return Err(format!(
                "builtin.metric_string_attribute_allowlist['{attribute}'] must contain at least one value"
            ));
        }

        let mut seen = BTreeSet::new();
        for (index, value) in values.iter().enumerate() {
            if value.trim().is_empty() {
                return Err(format!(
                    "builtin.metric_string_attribute_allowlist['{attribute}'][{index}] must not be blank"
                ));
            }
            if !seen.insert(value) {
                return Err(format!(
                    "builtin.metric_string_attribute_allowlist['{attribute}'] contains duplicate value '{value}'"
                ));
            }
        }
    }
    Ok(())
}

fn validate_version(diagnostics: &mut Vec<ConfigDiagnostic>, policy: &ConfigPolicy, version: u32) {
    if version != default_pii_redaction_config_version() {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "pii_redaction.unsupported_config_version",
            Some(PII_REDACTION_PLUGIN_KIND.to_string()),
            Some("version".to_string()),
            format!("PII redaction config version {version} is unsupported"),
        );
    }
}

fn validate_codec_requirements(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    config: &PiiRedactionConfig,
) {
    let llm_surface_enabled = config.input || config.output;
    if !llm_surface_enabled {
        return;
    }

    let Some(codec) = config.codec.as_deref() else {
        return;
    };

    if ProviderSurface::from_codec_name(codec).is_none() {
        let supported = supported_codec_names();
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "pii_redaction.unsupported_value",
            Some(PII_REDACTION_PLUGIN_KIND.to_string()),
            Some("codec".to_string()),
            format!("codec must be one of: {}", supported.join(", ")),
        );
    }
}

fn validate_targets(config: &PiiRedactionConfig) -> std::result::Result<(), String> {
    if config.mode != "targeted" {
        return if config.targets.is_empty() {
            Ok(())
        } else {
            Err("targets require mode = 'targeted'".into())
        };
    }
    let builtin = config
        .builtin
        .as_ref()
        .ok_or("targeted mode requires builtin action settings")?;
    if config.targets.is_empty()
        || builtin.preset.is_some()
        || !builtin.target_paths.is_empty()
        || !builtin.target_path_globs.is_empty()
    {
        return Err("targeted mode requires explicit targets and cannot combine them with legacy selectors or presets".into());
    }
    for target in &config.targets {
        if target.paths.is_empty() && target.globs.is_empty() {
            return Err("each target requires at least one path or glob".into());
        }
        if !target
            .paths
            .iter()
            .chain(&target.globs)
            .all(|s| is_valid_json_pointer(s))
        {
            return Err("target paths and globs must be valid JSON pointers".into());
        }
        let enabled = match target.document {
            TargetDocument::RequestProvider | TargetDocument::RequestNormalized => config.input,
            TargetDocument::ResponseProvider | TargetDocument::ResponseNormalized => config.output,
        };
        if !enabled {
            return Err("a target cannot address a disabled LLM surface".into());
        }
    }
    Ok(())
}

fn register_targeted_backend(
    config: PiiRedactionConfig,
    ctx: &mut dyn nemo_relay_plugin_host::PluginRegistrationContext,
    profile_name: Option<&str>,
    diagnostics: &PublicationDiagnostics,
) -> PluginResult<()> {
    use TargetDocument::*;
    let settings = config
        .builtin
        .as_ref()
        .ok_or_else(|| PluginError::InvalidConfig("missing action".into()))?;
    let mut groups = BTreeMap::new();
    for target in config.targets {
        let group = groups
            .entry(target.document)
            .or_insert_with(|| settings.clone());
        group.target_paths.extend(target.paths);
        group.target_path_globs.extend(target.globs);
    }
    let mut compiled = BTreeMap::new();
    for (document, settings) in groups {
        let label = match document {
            RequestNormalized => "request.normalized",
            RequestProvider => "request.provider",
            ResponseNormalized => "response.normalized",
            ResponseProvider => "response.provider",
        };
        let key = format!("{}.{label}", profile_name.unwrap_or("targeted"));
        compiled.insert(
            document,
            with_selector_diagnostics(
                CompiledBuiltinBackend::new(settings, config.codec.clone())?,
                ctx,
                Some(&key),
            )
            .with_publication_diagnostics(diagnostics.clone()),
        );
    }
    if let Some(sanitize) = super::builtin::targeted_request(
        compiled.remove(&RequestNormalized),
        compiled.remove(&RequestProvider),
    ) {
        ctx.register_llm_sanitize_request_guardrail(
            &registration_name(profile_name, "input"),
            config.priority,
            sanitize,
        )?;
        register_gateway_prompt_omission(ctx, profile_name, config.priority)?;
    }
    if let Some(sanitize) = super::builtin::targeted_response(
        compiled.remove(&ResponseNormalized),
        compiled.remove(&ResponseProvider),
    ) {
        ctx.register_llm_sanitize_response_guardrail(
            &registration_name(profile_name, "output"),
            config.priority,
            sanitize,
        )?;
    }
    Ok(())
}

pub(super) fn register_gateway_prompt_omission(
    ctx: &mut dyn nemo_relay_plugin_host::PluginRegistrationContext,
    profile_name: Option<&str>,
    priority: i32,
) -> PluginResult<()> {
    ctx.register_scope_sanitize_start_guardrail(
        &registration_name(profile_name, "gateway_request_prompt"),
        priority,
        Arc::new(|_, mut fields| {
            Box::pin(async move {
                if nemo_relay_runtime::api::scope::gateway::has_projected_gateway_request_prompt() {
                    // This generated scope input consists only of a prompt copied from
                    // the provider request. The sanitized LLM start records that request.
                    fields.data = None;
                }
                Ok(fields)
            })
        }),
    )
}

fn register_builtin_backend(
    config: PiiRedactionConfig,
    ctx: &mut dyn nemo_relay_plugin_host::PluginRegistrationContext,
    profile_name: Option<&str>,
    diagnostics: &PublicationDiagnostics,
) -> PluginResult<()> {
    let builtin = config.builtin.clone().ok_or_else(|| {
        PluginError::InvalidConfig("built-in PII redaction config is missing".to_string())
    })?;
    let compiled = with_selector_diagnostics(
        CompiledBuiltinBackend::new(builtin, config.codec.clone())?,
        ctx,
        profile_name,
    )
    .with_publication_diagnostics(diagnostics.clone());
    log::info!(
        target: "nemo_relay.plugin",
        event = "plugin_resource_validation_completed",
        plugin_kind = PII_REDACTION_PLUGIN_KIND,
        profile = profile_name.unwrap_or("legacy"),
        resource_count = 0;
        "Plugin resource validation completed"
    );

    if config.mark {
        ctx.register_mark_sanitize_guardrail(
            &registration_name(profile_name, "mark"),
            config.priority,
            super::builtin::event_sanitize_callback(compiled.clone()),
        )?;
    }

    if config.tool_input {
        let sanitizer = tool_sanitize_callback(compiled.clone());
        ctx.register_tool_sanitize_request_guardrail(
            &registration_name(profile_name, "tool_input"),
            config.priority,
            sanitizer,
        )?;
    }
    if config.tool_output {
        let sanitizer = tool_sanitize_callback(compiled.clone());
        ctx.register_tool_sanitize_response_guardrail(
            &registration_name(profile_name, "tool_output"),
            config.priority,
            sanitizer,
        )?;
    }
    if config.input {
        let sanitizer = if compiled.is_trajectory() {
            trajectory_llm_request_projection_callback(compiled.clone())
        } else {
            llm_sanitize_request_callback(compiled.clone())
        };
        ctx.register_llm_sanitize_request_guardrail(
            &registration_name(profile_name, "input"),
            config.priority,
            sanitizer,
        )?;
    }
    if config.input && !compiled.is_trajectory() {
        register_gateway_prompt_omission(ctx, profile_name, config.priority)?;
    }
    if config.input || config.tool_input {
        ctx.register_scope_sanitize_start_guardrail(
            &registration_name(
                profile_name,
                if profile_name.is_some() {
                    "scope_start"
                } else {
                    "input"
                },
            ),
            config.priority,
            super::builtin::scope_event_sanitize_callback(
                compiled.clone(),
                config.input,
                config.tool_input,
            ),
        )?;
    }
    if config.output {
        let sanitizer = if compiled.is_trajectory() {
            trajectory_llm_response_projection_callback(compiled.clone())
        } else {
            llm_sanitize_response_callback(compiled.clone())
        };
        ctx.register_llm_sanitize_response_guardrail(
            &registration_name(profile_name, "output"),
            config.priority,
            sanitizer,
        )?;
    }
    if config.output || config.tool_output {
        ctx.register_scope_sanitize_end_guardrail(
            &registration_name(
                profile_name,
                if profile_name.is_some() {
                    "scope_end"
                } else {
                    "output"
                },
            ),
            config.priority,
            super::builtin::scope_event_sanitize_callback(
                compiled,
                config.output,
                config.tool_output,
            ),
        )?;
    }

    Ok(())
}

fn with_selector_diagnostics(
    mut compiled: CompiledBuiltinBackend,
    ctx: &dyn nemo_relay_plugin_host::PluginRegistrationContext,
    profile_name: Option<&str>,
) -> CompiledBuiltinBackend {
    let component_key = profile_name.map_or_else(
        || "pii_redaction.selector".to_string(),
        |name| format!("pii_redaction.selector.{name}"),
    );
    if !compiled.is_trajectory()
        && let Some(diagnostics) = ctx
            .diagnostics_context()
            .and_then(|context| context.downcast_ref::<nemo_relay_diagnostics::Diagnostics>())
        && let Ok(recorder) =
            diagnostics.register_component(ComponentRegistration::new(&component_key, &[]))
        && let Ok(Some(code)) = recorder.register_extension(ExtensionRegistration {
            namespace: "pii_redaction",
            name: "selector_evaluated",
            description: "Counts of selected nodes, selected string leaves, and changed values",
            allowed_classes: &[],
            outcome: DiagnosticOutcome::Success,
        })
    {
        compiled = compiled.with_match_diagnostics(recorder, code);
    }
    compiled
}

fn registration_name(profile_name: Option<&str>, callback_name: &str) -> String {
    profile_name.map_or_else(
        || callback_name.to_string(),
        |profile_name| {
            format!(
                "{}/{callback_name}",
                profile_registration_prefix(profile_name)
            )
        },
    )
}

pub(super) fn profile_registration_prefix(profile_name: &str) -> String {
    profile_name
        .strip_prefix("profile_")
        .and_then(|index| index.parse::<usize>().ok())
        .map_or_else(
            || profile_name.to_string(),
            |index| {
                let digits = index.to_string();
                // Sort by decimal digit count, then by digits, without a fixed-width suffix.
                let length_code = char::from(b'a' + (digits.len() - 1) as u8);
                format!("profile_{length_code}_{digits}")
            },
        )
}

fn validate_unknown_fields(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    component: Option<String>,
    plugin_config: &Map<String, Json>,
    supported: &[&str],
) {
    for field in plugin_config.keys() {
        if supported
            .iter()
            .any(|supported_field| supported_field == field)
        {
            continue;
        }
        push_policy_diag(
            diagnostics,
            policy.unknown_field,
            "pii_redaction.unknown_field",
            component.clone(),
            Some(field.clone()),
            format!("unknown field '{field}'"),
        );
    }
}

fn validate_policy_fields(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    plugin_config: &Map<String, Json>,
) {
    validate_section_fields(
        diagnostics,
        policy,
        plugin_config,
        "policy",
        &["unknown_component", "unknown_field", "unsupported_value"],
    );
}

fn validate_section_fields(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    plugin_config: &Map<String, Json>,
    section_name: &str,
    supported: &[&str],
) {
    let Some(value) = plugin_config.get(section_name) else {
        return;
    };

    let Json::Object(section) = value else {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "pii_redaction.unsupported_value",
            Some(PII_REDACTION_PLUGIN_KIND.to_string()),
            Some(section_name.to_string()),
            format!("'{section_name}' must be an object"),
        );
        return;
    };

    for field in section.keys() {
        if supported
            .iter()
            .any(|supported_field| supported_field == field)
        {
            continue;
        }
        push_policy_diag(
            diagnostics,
            policy.unknown_field,
            "pii_redaction.unknown_field",
            Some(PII_REDACTION_PLUGIN_KIND.to_string()),
            Some(format!("{section_name}.{field}")),
            format!("unknown field '{section_name}.{field}'"),
        );
    }
}

fn push_policy_diag(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    behavior: UnsupportedBehavior,
    code: &str,
    component: Option<String>,
    field: Option<String>,
    message: String,
) {
    let level = match behavior {
        UnsupportedBehavior::Ignore => return,
        UnsupportedBehavior::Warn => DiagnosticLevel::Warning,
        UnsupportedBehavior::Error => DiagnosticLevel::Error,
    };

    diagnostics.push(ConfigDiagnostic {
        level,
        code: code.to_string(),
        component,
        field,
        message,
    });
}

fn default_pii_redaction_config_version() -> u32 {
    1
}

fn default_mode() -> String {
    "builtin".to_string()
}

fn default_builtin_action() -> String {
    "remove".to_string()
}

fn default_custom_mark_payload_policy() -> String {
    DEFAULT_CUSTOM_MARK_PAYLOAD_POLICY.to_string()
}

fn default_true() -> bool {
    true
}

fn default_priority() -> i32 {
    100
}

fn is_default_mode(mode: &str) -> bool {
    mode == "builtin"
}

fn is_default_builtin_action(action: &str) -> bool {
    action == "remove"
}

fn is_default_custom_mark_payload_policy(policy: &str) -> bool {
    policy == DEFAULT_CUSTOM_MARK_PAYLOAD_POLICY
}

fn is_true(value: &bool) -> bool {
    *value
}

fn is_default_priority(priority: &i32) -> bool {
    *priority == default_priority()
}

#[cfg(test)]
#[path = "../tests/unit/component_tests.rs"]
mod tests;
