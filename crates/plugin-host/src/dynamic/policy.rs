// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Dynamic-plugin host trust policy.
//!
//! Policy is deliberately file-shaped: embedding APIs provide plugin
//! configuration, while authorization decisions remain auditable in
//! `plugins.toml` layers.

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::path::Path;

use serde::{Deserialize, Deserializer, Serialize, de};

use super::{
    DynamicPluginAttestationMode, DynamicPluginCheckState, DynamicPluginFailure,
    DynamicPluginFailurePhase, DynamicPluginKind, DynamicPluginManifest, DynamicPluginStartupClass,
};

// The publisher maintains this key in NVIDIA/NeMo-Relay-Plugins/keys/release-signing.pub.
const NVIDIA_RELEASE_SIGNING_KEY: &str = "ed25519:YPaSUvA6dPPrkDurLLIkzje1MtuXSkxUUSGqYpRgEmw=";

const NVIDIA_RELEASE_PLUGIN_IDS: &[&str] = &[
    "nvidia.response_cache",
    "nvidia.switchyard",
    "nvidia.nemo_guardrails",
];

/// Effective host policy for dynamic plugins.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DynamicPluginHostPolicy {
    /// Rules applied to every plugin before matching rules and ID overrides.
    pub defaults: DynamicPluginHostPolicyEffect,
    /// Ordered matching rules.
    pub rules: Vec<DynamicPluginHostPolicyRule>,
    /// Per-plugin overrides.
    pub overrides: BTreeMap<String, DynamicPluginHostPolicyEffect>,
}

impl DynamicPluginHostPolicy {
    /// Overlays a higher-precedence policy onto this policy.
    pub fn merge_from(&mut self, other: Self) {
        self.defaults.merge_from(other.defaults);
        self.rules.extend(other.rules);
        for (plugin_id, effect) in other.overrides {
            self.overrides
                .entry(plugin_id)
                .or_default()
                .merge_from(effect);
        }
    }

    /// Applies Relay's fail-closed production defaults when fields were omitted.
    pub fn apply_secure_defaults(&mut self) {
        self.defaults
            .startup
            .get_or_insert(DynamicPluginStartupClass::Required);
        self.defaults
            .attestation
            .get_or_insert(DynamicPluginAttestationMode::SignatureRequired);
    }
}

/// A partial policy effect that may overlay another effect.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DynamicPluginHostPolicyEffect {
    /// Whether matching plugins are permitted to load.
    pub allowed: Option<bool>,
    /// Explicit whole-context diagnostic read grant for native plugins only.
    pub native_diagnostics_read_context: Option<bool>,
    /// Whether failure blocks startup.
    pub startup: Option<DynamicPluginStartupClass>,
    /// Required artifact attestation mode.
    pub attestation: Option<DynamicPluginAttestationMode>,
    /// Host-approved digest of the artifact.
    pub artifact_sha256: Option<String>,
    /// Trusted Ed25519 public keys using the `ed25519:<base64>` encoding.
    pub trusted_public_keys: Option<Vec<String>>,
}

impl DynamicPluginHostPolicyEffect {
    fn merge_from(&mut self, other: Self) {
        if other.native_diagnostics_read_context.is_some() {
            self.native_diagnostics_read_context = other.native_diagnostics_read_context;
        }
        if other.allowed.is_some() {
            self.allowed = other.allowed;
        }
        if other.startup.is_some() {
            self.startup = other.startup;
        }
        if other.attestation.is_some() {
            self.attestation = other.attestation;
        }
        // A new attestation setting cannot inherit a previous approval.
        if other.attestation.is_some() || other.artifact_sha256.is_some() {
            self.artifact_sha256 = other.artifact_sha256;
        }
        if other.trusted_public_keys.is_some() {
            self.trusted_public_keys = other.trusted_public_keys;
        }
    }
}

/// One ordered policy rule.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct DynamicPluginHostPolicyRule {
    /// Optional dynamic plugin kind selector.
    pub match_kind: Option<DynamicPluginKind>,
    /// Optional exact plugin ID selector.
    pub match_plugin_id: Option<String>,
    /// Effect applied when every selector matches.
    pub effect: DynamicPluginHostPolicyEffect,
}

/// The TOML representation accepted below `[plugins.policy]`.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct FileDynamicPluginHostPolicy {
    /// Default effect.
    #[serde(default)]
    pub defaults: FileDynamicPluginHostPolicyEffect,
    /// Ordered rules.
    #[serde(default)]
    pub rules: Vec<FileDynamicPluginHostPolicyRule>,
    /// ID-specific effects.
    #[serde(default)]
    pub overrides: BTreeMap<String, FileDynamicPluginHostPolicyEffect>,
}

/// File-level partial policy effect.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct FileDynamicPluginHostPolicyEffect {
    allowed: Option<bool>,
    native_diagnostics_read_context: Option<bool>,
    startup: Option<DynamicPluginStartupClass>,
    attestation: Option<DynamicPluginAttestationMode>,
    #[serde(
        default,
        deserialize_with = "deserialize_artifact_sha256",
        skip_serializing_if = "Option::is_none"
    )]
    artifact_sha256: Option<String>,
    trusted_public_keys: Option<Vec<String>>,
    #[serde(
        default,
        deserialize_with = "deserialize_worker_path",
        skip_serializing_if = "Option::is_none"
    )]
    worker_path: Option<Vec<String>>,
}

/// File-level ordered policy rule.
#[derive(Debug, Clone, Default, Deserialize, Serialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct FileDynamicPluginHostPolicyRule {
    match_kind: Option<DynamicPluginKind>,
    match_plugin_id: Option<String>,
    allowed: Option<bool>,
    native_diagnostics_read_context: Option<bool>,
    startup: Option<DynamicPluginStartupClass>,
    attestation: Option<DynamicPluginAttestationMode>,
    #[serde(
        default,
        deserialize_with = "deserialize_artifact_sha256",
        skip_serializing_if = "Option::is_none"
    )]
    artifact_sha256: Option<String>,
    trusted_public_keys: Option<Vec<String>>,
    #[serde(
        default,
        deserialize_with = "deserialize_worker_path",
        skip_serializing_if = "Option::is_none"
    )]
    worker_path: Option<Vec<String>>,
}

fn deserialize_artifact_sha256<'de, D>(deserializer: D) -> Result<Option<String>, D::Error>
where
    D: Deserializer<'de>,
{
    let value = String::deserialize(deserializer)?;
    let value = value.trim();
    if !value
        .strip_prefix("sha256:")
        .is_some_and(|hex| hex.len() == 64 && hex.bytes().all(|byte| byte.is_ascii_hexdigit()))
    {
        return Err(de::Error::custom(
            "artifact_sha256 must use sha256: followed by 64 hexadecimal digits",
        ));
    }
    Ok(Some(value.to_ascii_lowercase()))
}

fn deserialize_worker_path<'de, D>(deserializer: D) -> Result<Option<Vec<String>>, D::Error>
where
    D: Deserializer<'de>,
{
    let directories = Vec::<String>::deserialize(deserializer)?;
    join_worker_path(&directories).map_err(de::Error::custom)?;
    Ok(Some(directories))
}

pub(super) fn join_worker_path(directories: &[String]) -> Result<OsString, &'static str> {
    if directories.is_empty() {
        return Err("worker_path must contain at least one directory");
    }
    if directories
        .iter()
        .any(|directory| !Path::new(directory).is_absolute() || directory.contains('\0'))
    {
        return Err("worker_path entries must be absolute directories without NUL characters");
    }
    #[cfg(windows)]
    if directories.iter().any(|directory| directory.contains(';')) {
        // Some consumers split PATH on semicolons even inside quoted entries.
        return Err("worker_path entries must not contain the PATH separator ';'");
    }
    std::env::join_paths(directories)
        .map_err(|_| "worker_path entries must each fit in one PATH entry")
}

/// Worker launch policy parsed alongside the public trust policy.
#[doc(hidden)]
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct WorkerPathPolicy {
    defaults: Option<Vec<String>>,
    rules: Vec<WorkerPathRule>,
    overrides: BTreeMap<String, Vec<String>>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct WorkerPathRule {
    match_kind: Option<DynamicPluginKind>,
    match_plugin_id: Option<String>,
    path: Vec<String>,
}

impl FileDynamicPluginHostPolicy {
    /// Splits one file layer into trust and worker launch policies.
    #[doc(hidden)]
    pub fn into_policies(mut self) -> (DynamicPluginHostPolicy, WorkerPathPolicy) {
        self.normalize_override_ids();
        let worker_paths = WorkerPathPolicy {
            defaults: self.defaults.worker_path.take(),
            rules: self
                .rules
                .iter_mut()
                .filter_map(|rule| {
                    Some(WorkerPathRule {
                        path: rule.worker_path.take()?,
                        match_kind: rule.match_kind,
                        match_plugin_id: rule
                            .match_plugin_id
                            .as_ref()
                            .map(|id| id.trim().to_owned()),
                    })
                })
                .collect(),
            overrides: self
                .overrides
                .iter_mut()
                .filter_map(|(id, effect)| Some((id.clone(), effect.worker_path.take()?)))
                .collect(),
        };
        (self.into_trust_policy(), worker_paths)
    }

    fn normalize_override_ids(&mut self) {
        // Within one file, the last sorted spelling of an ID replaces the entire override.
        self.overrides = std::mem::take(&mut self.overrides)
            .into_iter()
            .map(|(id, effect)| (id.trim().to_owned(), effect))
            .collect();
    }

    fn into_trust_policy(self) -> DynamicPluginHostPolicy {
        DynamicPluginHostPolicy {
            defaults: self.defaults.into(),
            rules: self.rules.into_iter().map(Into::into).collect(),
            overrides: self
                .overrides
                .into_iter()
                .map(|(id, effect)| (id, effect.into()))
                .collect(),
        }
    }
}

impl WorkerPathPolicy {
    /// Adds a higher-precedence file layer.
    pub fn merge_from(&mut self, other: Self) {
        if other.defaults.is_some() {
            self.defaults = other.defaults;
        }
        self.rules.extend(other.rules);
        self.overrides.extend(other.overrides);
    }

    /// Resolves the search path for one worker using the host policy's precedence.
    pub fn for_manifest(&self, manifest: &DynamicPluginManifest) -> Option<&[String]> {
        if manifest.plugin.kind != DynamicPluginKind::Worker {
            return None;
        }
        self.overrides
            .get(manifest.plugin.id.trim())
            .map(Vec::as_slice)
            .or_else(|| {
                self.rules
                    .iter()
                    .rev()
                    .find(|rule| {
                        rule_matches(rule.match_kind, rule.match_plugin_id.as_deref(), manifest)
                    })
                    .map(|rule| rule.path.as_slice())
            })
            .or(self.defaults.as_deref())
    }
}

fn rule_matches(
    kind: Option<DynamicPluginKind>,
    plugin_id: Option<&str>,
    manifest: &DynamicPluginManifest,
) -> bool {
    kind.is_none_or(|kind| kind == manifest.plugin.kind)
        && plugin_id.is_none_or(|id| id == manifest.plugin.id.trim())
}

impl From<FileDynamicPluginHostPolicy> for DynamicPluginHostPolicy {
    fn from(mut value: FileDynamicPluginHostPolicy) -> Self {
        value.normalize_override_ids();
        value.into_trust_policy()
    }
}

impl From<FileDynamicPluginHostPolicyEffect> for DynamicPluginHostPolicyEffect {
    fn from(value: FileDynamicPluginHostPolicyEffect) -> Self {
        Self {
            allowed: value.allowed,
            native_diagnostics_read_context: value.native_diagnostics_read_context,
            startup: value.startup,
            attestation: value.attestation,
            artifact_sha256: value.artifact_sha256,
            trusted_public_keys: value
                .trusted_public_keys
                .map(|keys| keys.into_iter().map(|key| key.trim().to_owned()).collect()),
        }
    }
}

impl From<FileDynamicPluginHostPolicyRule> for DynamicPluginHostPolicyRule {
    fn from(value: FileDynamicPluginHostPolicyRule) -> Self {
        Self {
            match_kind: value.match_kind,
            match_plugin_id: value.match_plugin_id.map(|id| id.trim().to_owned()),
            effect: DynamicPluginHostPolicyEffect {
                allowed: value.allowed,
                native_diagnostics_read_context: value.native_diagnostics_read_context,
                startup: value.startup,
                attestation: value.attestation,
                artifact_sha256: value.artifact_sha256,
                trusted_public_keys: value
                    .trusted_public_keys
                    .map(|keys| keys.into_iter().map(|key| key.trim().to_owned()).collect()),
            },
        }
    }
}

/// The result of applying the effective host policy to one manifest.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvaluatedDynamicPluginHostPolicy {
    /// Whether policy allows this plugin.
    pub policy_satisfied: bool,
    /// Native-only read authority; never grants worker snapshot access.
    pub native_diagnostics_read_context: bool,
    /// Effective startup class.
    pub startup_class: DynamicPluginStartupClass,
    /// Effective artifact-attestation mode.
    pub attestation_mode: DynamicPluginAttestationMode,
    /// Effective host-approved artifact digest.
    pub artifact_sha256: Option<String>,
    /// Whether an ID-specific exception lacks an artifact approval.
    pub unpinned_id_exception: bool,
    /// Effective trusted signing keys.
    pub trusted_public_keys: Vec<String>,
    /// Policy failure, if denied.
    pub failure: Option<DynamicPluginHostPolicyFailure>,
}

/// A policy refusal.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum DynamicPluginHostPolicyFailure {
    /// A matching policy explicitly denied the plugin.
    Blocked,
}

impl DynamicPluginHostPolicyFailure {
    /// Returns a stable human-readable refusal description.
    pub fn display(self, plugin_id: &str) -> String {
        match self {
            Self::Blocked => format!("dynamic plugin '{plugin_id}' is blocked by host policy"),
        }
    }
}

impl EvaluatedDynamicPluginHostPolicy {
    /// Converts policy evaluation into the persisted check state.
    pub fn check_state(&self) -> DynamicPluginCheckState {
        if self.policy_satisfied {
            DynamicPluginCheckState::Valid
        } else {
            DynamicPluginCheckState::Invalid
        }
    }

    /// Returns the corresponding structured failure when denied.
    pub fn last_error(&self, plugin_id: &str) -> Option<DynamicPluginFailure> {
        self.failure.map(|failure| DynamicPluginFailure {
            phase: DynamicPluginFailurePhase::Policy,
            code: "policy_blocked".into(),
            message: failure.display(plugin_id),
        })
    }

    /// Returns the policy refusal, if any.
    pub fn failure(&self) -> Option<&DynamicPluginHostPolicyFailure> {
        self.failure.as_ref()
    }
}

/// Evaluates a dynamic plugin manifest against a resolved host policy.
pub fn evaluate_dynamic_plugin_host_policy(
    policy: &DynamicPluginHostPolicy,
    manifest: &DynamicPluginManifest,
) -> EvaluatedDynamicPluginHostPolicy {
    let plugin_id = manifest.plugin.id.trim();
    let mut effect = DynamicPluginHostPolicyEffect {
        allowed: Some(true),
        native_diagnostics_read_context: Some(false),
        startup: Some(DynamicPluginStartupClass::Optional),
        attestation: Some(DynamicPluginAttestationMode::SignatureRequired),
        ..Default::default()
    };
    effect.merge_from(policy.defaults.clone());
    let mut id_attestation = false;
    for rule in &policy.rules {
        if !rule_matches(rule.match_kind, rule.match_plugin_id.as_deref(), manifest) {
            continue;
        }
        if rule.effect.attestation.is_some() {
            id_attestation = rule.match_plugin_id.is_some();
        }
        effect.merge_from(rule.effect.clone());
    }
    if let Some(effect_override) = policy.overrides.get(plugin_id) {
        id_attestation |= effect_override.attestation.is_some();
        effect.merge_from(effect_override.clone());
    }

    let attestation_mode = effect
        .attestation
        .unwrap_or(DynamicPluginAttestationMode::SignatureRequired);
    let unpinned_id_exception = id_attestation
        && attestation_mode != DynamicPluginAttestationMode::SignatureRequired
        && effect.artifact_sha256.is_none();
    let failure =
        (effect.allowed == Some(false)).then_some(DynamicPluginHostPolicyFailure::Blocked);
    EvaluatedDynamicPluginHostPolicy {
        policy_satisfied: failure.is_none(),
        native_diagnostics_read_context: manifest.plugin.kind == DynamicPluginKind::RustDynamic
            && effect.native_diagnostics_read_context == Some(true),
        startup_class: effect
            .startup
            .unwrap_or(DynamicPluginStartupClass::Optional),
        attestation_mode: if unpinned_id_exception {
            DynamicPluginAttestationMode::SignatureRequired
        } else {
            attestation_mode
        },
        artifact_sha256: effect.artifact_sha256,
        unpinned_id_exception,
        trusted_public_keys: effect.trusted_public_keys.unwrap_or_else(|| {
            if manifest.plugin.kind == DynamicPluginKind::RustDynamic
                && NVIDIA_RELEASE_PLUGIN_IDS.contains(&plugin_id)
            {
                vec![NVIDIA_RELEASE_SIGNING_KEY.to_owned()]
            } else {
                Vec::new()
            }
        }),
        failure,
    }
}

#[cfg(test)]
#[path = "../../tests/unit/plugin_dynamic_policy_tests.rs"]
mod tests;
