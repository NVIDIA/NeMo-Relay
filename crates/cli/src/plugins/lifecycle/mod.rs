// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use nemo_relay_plugin_host::managed_environment::snapshot::*;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::fs;
use std::path::Path;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;

use serde_json::{Map, Value};
use sha2::{Digest, Sha256};
use {
    nemo_relay_plugin_host::dynamic::DynamicPluginAttestationMode,
    nemo_relay_plugin_host::dynamic::DynamicPluginCheckState,
    nemo_relay_plugin_host::dynamic::DynamicPluginCompatibility,
    nemo_relay_plugin_host::dynamic::DynamicPluginFailure,
    nemo_relay_plugin_host::dynamic::DynamicPluginFailurePhase,
    nemo_relay_plugin_host::dynamic::DynamicPluginKind,
    nemo_relay_plugin_host::dynamic::DynamicPluginLoadContract,
    nemo_relay_plugin_host::dynamic::DynamicPluginManifest,
    nemo_relay_plugin_host::dynamic::DynamicPluginManifestLoad,
    nemo_relay_plugin_host::dynamic::DynamicPluginRecord,
    nemo_relay_plugin_host::dynamic::DynamicPluginValidationStatus,
    nemo_relay_plugin_host::dynamic::WorkerRuntime,
    nemo_relay_plugin_host::dynamic::validate_dynamic_plugin_config_schema,
    nemo_relay_plugin_host::dynamic::validate_dynamic_plugin_config_schema_definition,
    nemo_relay_plugin_host::dynamic::verify_dynamic_plugin_integrity,
};

#[cfg(test)]
use crate::configuration::resolve_plugins_config;
use crate::configuration::{
    ResolvedConfig, ResolvedDynamicPluginConfig, diagnostic_plugin_config_paths,
    explicit_plugin_config_path, load_bounded_dynamic_plugin_manifest_bytes,
    resolve_dynamic_plugin_policy_from_paths, resolve_dynamic_plugin_policy_with_replacement,
    resolve_plugin_config_from_paths, resolve_plugins_config_with_path,
};
use crate::error::{CliError, PluginLifecycleFailureKind, RequiredPluginStartupFailure};
use crate::filesystem::bounded::{
    MAX_BOUNDED_FILE_BYTES as MAX_BOOTSTRAP_IDENTITY_FILE_BYTES, open_bounded_regular_file,
};
use crate::plugins::policy::{
    EvaluatedDynamicPluginHostPolicy, evaluate_dynamic_plugin_host_policy,
};
use crate::server::GatewayOverrides;

use super::config_io::{
    append_dynamic_plugin_reference, dynamic_manifest_refs, lock_plugin_toml, plugin_toml_contents,
    plugin_toml_with_approval, remove_dynamic_plugin_reference_with_revision,
    restore_plugin_toml_if_current, target_scope,
};
use super::{
    PluginsAddRequest, PluginsDisableRequest, PluginsEnableRequest, PluginsInspectRequest,
    PluginsListRequest, PluginsRemoveRequest, PluginsValidateRequest,
};

mod environment;
pub(crate) mod installation;
mod preflight;
mod render;
mod responses;
mod state;
mod target;
mod trust;

use self::environment::{
    ENVIRONMENT_ATTESTATION_FILE, MANAGED_ENVIRONMENTS_DIR, ProcessPythonEnvironmentCommandRunner,
    PythonEnvironmentCommandRunner, environment_state, make_global_environment_readable,
    provision_python_environment, read_environment_attestation, remove_managed_environment,
    remove_managed_environment_for_plugin, validate_python_entrypoint_artifact,
    verify_environment_attestation,
};
pub(crate) use self::preflight::activation_path_failures;
use self::render::*;
pub(crate) use self::render::{render_generic_plugin_json_error, render_plugin_error};
use self::responses::{
    ValidateResponseInput, failure, generic_failure, inspect_data, inspect_success, list_success,
    print_response_json, validate_success,
};
use self::state::{
    RegistryScope, ScopedDynamicPluginRecord, ScopedRegistry, collect_records, find_record_by_id,
    find_record_in_source, load_scoped_registries, load_scoped_registries_matching,
    scoped_paths_for_add,
};
use self::target::PluginTarget;
use self::trust::{EvaluatedDynamicPluginTrust, evaluate_dynamic_plugin_trust};

impl From<SnapshotError> for CliError {
    fn from(error: SnapshotError) -> Self {
        Self::Config(error.0)
    }
}

const VALIDATION_MESSAGE: &str = "validated by CLI";
const STORED_RUNTIME_STATE_NOTE: &str = "Runtime state is stored CLI lifecycle state, not live gateway health. A running worker can appear stopped. These commands do not query the gateway for readiness.";
#[cfg(test)]
pub(crate) fn attest_test_python_environment(
    environment: &Path,
    source_artifact_sha256: &str,
) -> Result<(), String> {
    self::environment::write_environment_attestation(environment, source_artifact_sha256)
}

#[cfg(test)]
pub(crate) fn reset_test_python_environment_digest_calls() {
    self::environment::reset_environment_tree_digest_calls();
}

#[cfg(test)]
pub(crate) fn test_python_environment_digest_calls() -> usize {
    self::environment::environment_tree_digest_calls()
}

fn lifecycle_plugin_config_path(server: &GatewayOverrides) -> Option<PathBuf> {
    explicit_plugin_config_path(server.config.as_ref(), server.plugin_config_path.as_ref())
}

pub(crate) fn add(command: PluginsAddRequest, server: &GatewayOverrides) -> Result<(), CliError> {
    add_with_environment_runner(command, server, &ProcessPythonEnvironmentCommandRunner)
}

pub(super) enum InstallApproval<'a> {
    Manual(&'a str),
    Signed(&'a str),
}

pub(super) fn add_verified_install(
    command: PluginsAddRequest,
    server: &GatewayOverrides,
    approval: InstallApproval<'_>,
) -> Result<(), CliError> {
    add_with_environment_runner_mode(
        command,
        server,
        &ProcessPythonEnvironmentCommandRunner,
        Some(approval),
    )
}

fn add_with_environment_runner(
    command: PluginsAddRequest,
    server: &GatewayOverrides,
    environment_runner: &impl PythonEnvironmentCommandRunner,
) -> Result<(), CliError> {
    add_with_environment_runner_mode(command, server, environment_runner, None)
}

fn add_with_environment_runner_mode(
    command: PluginsAddRequest,
    server: &GatewayOverrides,
    environment_runner: &impl PythonEnvironmentCommandRunner,
    approval: Option<InstallApproval<'_>>,
) -> Result<(), CliError> {
    const COMMAND: &str = "plugins add";

    let explicit_plugin_config = lifecycle_plugin_config_path(server);
    if explicit_plugin_config.is_some() && scope_flags_selected(&command.scope) {
        return Err(CliError::Config(
            "--config cannot be combined with --user or --global for `plugins add`; the same applies to --plugin-config-path"
                .into(),
        ));
    }

    let (plugins_toml_path, state_path, scope) = scoped_paths_for_add(
        target_scope(&command.scope)?,
        explicit_plugin_config.as_ref(),
    )?;
    let _lock = lock_plugin_toml(&plugins_toml_path)?;
    let original_plugins_toml = plugin_toml_contents(&plugins_toml_path)?;
    let resolved = resolve_plugins_config_with_path(
        server.config.as_ref(),
        server.plugin_config_path.as_ref(),
    )?;
    let (manifest, manifest_ref) = load_manifest_for_action("add", &command.path)?;
    let plugin_id = manifest.plugin.id.trim().to_owned();
    let mut scopes = load_and_hydrate_scopes(explicit_plugin_config.as_ref(), &resolved)?;
    validate_manifest_schema(&manifest, &manifest_ref)?;
    let revived = match find_record_by_id(&scopes, &plugin_id)? {
        Some(existing) if !existing.record.is_tombstoned() => {
            return Err(CliError::Config(format!(
                "dynamic plugin '{}' is already registered in the {} lifecycle scope",
                plugin_id, existing.scope
            )));
        }
        Some(_) => true,
        None => false,
    };

    let scope_index = ensure_scope(&mut scopes, scope, plugins_toml_path.clone(), state_path);
    let approval = if let Some(approval) = approval {
        let (digest, mode) = match approval {
            InstallApproval::Signed(digest) => {
                let policy =
                    evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest);
                if let Some(expected) = &policy.artifact_sha256
                    && !expected.eq_ignore_ascii_case(digest)
                {
                    return Err(CliError::Config(format!(
                        "dynamic plugin '{plugin_id}' does not match artifact_sha256 in host policy: expected {expected}, got {digest}"
                    )));
                }
                (digest, DynamicPluginAttestationMode::SignatureRequired)
            }
            InstallApproval::Manual(digest) => {
                let mut configured = resolved.dynamic_plugin_policy.clone();
                configured
                    .defaults
                    .attestation
                    .get_or_insert(DynamicPluginAttestationMode::SignatureIfPresent);
                let configured = evaluate_dynamic_plugin_host_policy(&configured, &manifest);
                let mode = if configured.attestation_mode
                    == DynamicPluginAttestationMode::SignatureRequired
                    && !configured.unpinned_id_exception
                {
                    DynamicPluginAttestationMode::SignatureRequired
                } else {
                    DynamicPluginAttestationMode::SignatureIfPresent
                };
                (digest, mode)
            }
        };
        Some((plugin_id.as_str(), digest, mode))
    } else {
        None
    };
    let policy = if let Some((_, digest, mode)) = approval {
        let proposed = plugin_toml_with_approval(
            &plugins_toml_path,
            original_plugins_toml.as_deref(),
            approval,
        )?;
        let mut configured = resolve_dynamic_plugin_policy_with_replacement(
            diagnostic_plugin_config_paths(
                server.config.as_ref(),
                server.plugin_config_path.as_ref(),
            ),
            Some((&plugins_toml_path, &proposed)),
        )?;
        crate::plugins::policy::apply_secure_runtime_defaults(&mut configured);
        let policy = evaluate_dynamic_plugin_host_policy(&configured, &manifest);
        if policy.artifact_sha256.as_deref() != Some(digest) || policy.attestation_mode != mode {
            return Err(CliError::Config(format!(
                "effective host policy would override the artifact approval for '{plugin_id}'"
            )));
        }
        policy
    } else {
        evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest)
    };
    let trust = evaluate_dynamic_plugin_trust(&manifest, &manifest_ref, &policy);
    if !policy.policy_satisfied {
        return Err(plugin_refused_with_code(
            COMMAND,
            Some(plugin_id.clone()),
            "policy_blocked",
            policy
                .failure()
                .map(|failure| failure.display(&plugin_id).to_string())
                .unwrap_or_else(|| {
                    format!("dynamic plugin '{}' is blocked by host policy", plugin_id)
                }),
        ));
    }
    if let Some(failure) = trust.failure() {
        return Err(plugin_refused_with_code(
            COMMAND,
            Some(plugin_id.clone()),
            trust_refusal_code(&trust),
            failure.display(&plugin_id).to_string(),
        ));
    }
    // A valid signature covers the entry point, even under signature_if_present.
    // Only a verified archive can also approve the package setup code.
    if approval.is_none()
        && environment::is_python_worker(&manifest)
        && (policy.artifact_sha256.is_some()
            || trust.authenticity == DynamicPluginCheckState::Valid)
    {
        return Err(plugin_refused_with_code(
            COMMAND,
            Some(plugin_id),
            "attestation_failed",
            "a source module pin or signature cannot approve Python package setup; install a verified release or approve a reviewed archive with --approve-sha256",
        ));
    }
    let environment_ref = provision_python_environment(
        &manifest,
        &manifest_ref,
        &scopes[scope_index].state_path,
        #[cfg(windows)]
        approval.is_some(),
        environment_runner,
    )
    .map_err(|message| {
        plugin_failed_with_code(
            COMMAND,
            Some(plugin_id.clone()),
            "environment_failed",
            message,
        )
    })?;
    if approval.is_some()
        && scope == RegistryScope::Global
        && let Some(environment) = environment_ref.as_deref()
        && let Err(message) = make_global_environment_readable(environment)
    {
        cleanup_provisioned_environment(
            &scopes[scope_index].state_path,
            &plugin_id,
            environment_ref.as_deref(),
        );
        return Err(plugin_failed_with_code(
            COMMAND,
            Some(plugin_id),
            "environment_failed",
            message,
        ));
    }
    let environment_ref_string = environment_ref
        .as_ref()
        .map(|environment| environment.display().to_string());
    let record = match validated_record_from_manifest(
        manifest,
        manifest_ref.clone(),
        environment_ref_string,
        &scopes[scope_index].state_path,
        &policy,
        &trust,
    ) {
        Ok(record) => record,
        Err(error) => {
            cleanup_provisioned_environment(
                &scopes[scope_index].state_path,
                &plugin_id,
                environment_ref.as_deref(),
            );
            return Err(error);
        }
    };

    if let Err(error) = scopes[scope_index]
        .registry
        .add(record)
        .map_err(|error| CliError::Config(error.to_string()))
    {
        cleanup_provisioned_environment(
            &scopes[scope_index].state_path,
            &plugin_id,
            environment_ref.as_deref(),
        );
        return Err(error);
    }
    let published = match append_dynamic_plugin_reference(
        &plugins_toml_path,
        &manifest_ref,
        approval,
        original_plugins_toml.as_deref(),
    ) {
        Ok(published) => published,
        Err(error) => {
            cleanup_provisioned_environment(
                &scopes[scope_index].state_path,
                &plugin_id,
                environment_ref.as_deref(),
            );
            return Err(error);
        }
    };
    if let Err(error) = scopes[scope_index].save() {
        let _ = restore_plugin_toml_if_current(
            &plugins_toml_path,
            original_plugins_toml.as_deref(),
            &published,
        );
        cleanup_provisioned_environment(
            &scopes[scope_index].state_path,
            &plugin_id,
            environment_ref.as_deref(),
        );
        return Err(error);
    }

    println!(
        "{} dynamic plugin {}",
        if revived { "Revived" } else { "Added" },
        plugin_id
    );
    Ok(())
}

fn cleanup_provisioned_environment(state_path: &Path, plugin_id: &str, environment: Option<&Path>) {
    if let Some(environment) = environment {
        let _ = remove_managed_environment(
            state_path,
            plugin_id,
            environment.to_string_lossy().as_ref(),
        );
    }
}

pub(crate) fn enforce_required_dynamic_plugin_startup(
    explicit_plugin_config: Option<&PathBuf>,
    resolved: &ResolvedConfig,
) -> Result<(), CliError> {
    let mut resolved = resolved.clone();
    crate::plugins::policy::apply_secure_runtime_defaults(&mut resolved.dynamic_plugin_policy);
    let scopes = load_and_hydrate_scopes(explicit_plugin_config, &resolved)?;
    let required_failures = collect_records(&scopes, false)
        .into_iter()
        .filter(|entry| entry.record.spec.enabled)
        .filter_map(|entry| {
            required_startup_failure(&entry, resolved.dynamic_plugins.as_slice()).map(|message| {
                RequiredPluginStartupFailure {
                    plugin_id: entry.record.metadata.id,
                    message,
                }
            })
        })
        .collect::<Vec<_>>();

    if required_failures.is_empty() {
        return Ok(());
    }

    Err(CliError::RequiredPluginStartup(required_failures))
}

fn validation_compatibility_error(
    manifest: &DynamicPluginManifest,
    entry: Option<&ScopedDynamicPluginRecord>,
) -> Option<String> {
    if let Some(entry) = entry
        && entry.record.status.validation.compatibility == DynamicPluginCheckState::Invalid
    {
        return Some(
            entry
                .record
                .status
                .validation
                .message
                .clone()
                .unwrap_or_else(|| "invalid registered compatibility declaration".into()),
        );
    }
    manifest
        .validate()
        .err()
        .or_else(|| {
            manifest
                .compat
                .native_api
                .as_deref()
                .and_then(|api| nemo_relay_plugin_host::dynamic::native_api_support(api).err())
        })
        .map(|error| error.to_string())
}

pub(crate) fn validate(
    command: PluginsValidateRequest,
    server: &GatewayOverrides,
) -> Result<ExitCode, CliError> {
    match PluginTarget::parse(&command.target) {
        PluginTarget::Path(path) => {
            if !path.exists() {
                return Err(plugin_not_found(
                    "plugins validate",
                    Some(command.target.clone()),
                    format!("dynamic plugin target '{}' does not exist", command.target),
                ));
            }
            let mut resolved = resolve_plugins_config_with_path(
                server.config.as_ref(),
                server.plugin_config_path.as_ref(),
            )?;
            crate::plugins::policy::apply_secure_runtime_defaults(
                &mut resolved.dynamic_plugin_policy,
            );
            let (manifest, manifest_ref) = load_manifest_for_action("validate", &path)?;
            validate_python_entrypoint_artifact(&manifest, &manifest_ref)
                .map_err(CliError::Config)?;
            validate_manifest_schema(&manifest, &manifest_ref)?;
            let policy =
                evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest);
            let trust = evaluate_dynamic_plugin_trust(&manifest, &manifest_ref, &policy);
            render_validation(
                ValidateResponseInput {
                    command: "plugins validate",
                    target: Some(command.target.as_str()),
                    target_kind: "path",
                    resolved_plugin_id: Some(manifest.plugin.id.as_str()),
                    manifest: &manifest,
                    manifest_ref: &manifest_ref,
                    entry: None,
                    host_config: None,
                    policy: &policy,
                    trust: &trust,
                },
                command.json,
            )
        }
        PluginTarget::Id(plugin_id) => {
            let explicit_plugin_config = lifecycle_plugin_config_path(server);
            let mut resolved = resolve_plugins_config_with_path(
                server.config.as_ref(),
                server.plugin_config_path.as_ref(),
            )?;
            crate::plugins::policy::apply_secure_runtime_defaults(
                &mut resolved.dynamic_plugin_policy,
            );
            let mut scopes = load_and_hydrate_scopes(explicit_plugin_config.as_ref(), &resolved)?;
            let entry =
                find_registered_entry(&scopes, Some(&resolved), "plugins validate", &plugin_id)?;
            let host_config = require_host_config(&resolved, &entry, "plugins validate")?;
            let manifest_ref = manifest_ref_from_record(&entry.record)?;
            let (manifest, manifest_ref) = load_manifest_for_action("validate", &manifest_ref)?;
            validate_python_entrypoint_artifact(&manifest, &manifest_ref)
                .map_err(CliError::Config)?;
            validate_dynamic_plugin_config_schema(
                &manifest,
                &manifest_ref,
                &Value::Object(host_config.config.clone()),
            )
            .map_err(|error| {
                match validation_compatibility_error(&manifest, Some(&entry)) {
                    Some(reason) => CliError::Config(format!("{reason}; {error}")),
                    None => CliError::Config(error.to_string()),
                }
            })?;
            preflight::validate_python_snapshot_paths(
                &manifest,
                entry.record.source.environment_ref.as_deref(),
            )?;
            let policy =
                evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest);
            let trust = evaluate_dynamic_plugin_trust(&manifest, &manifest_ref, &policy);
            update_registry_validation_status(
                &mut scopes[entry.scope_index],
                &plugin_id,
                &manifest,
                &policy,
                &trust,
            )?;
            scopes[entry.scope_index].save()?;
            let refreshed = find_effective_record_by_id(&scopes, Some(&resolved), &plugin_id)?
                .expect("validated registry record should still exist");
            render_validation(
                ValidateResponseInput {
                    command: "plugins validate",
                    target: Some(plugin_id.as_str()),
                    target_kind: "plugin_id",
                    resolved_plugin_id: Some(plugin_id.as_str()),
                    manifest: &manifest,
                    manifest_ref: &manifest_ref,
                    entry: Some(&refreshed),
                    host_config: Some(host_config),
                    policy: &policy,
                    trust: &trust,
                },
                command.json,
            )
        }
    }
}

#[cfg(test)]
pub(crate) fn list(command: PluginsListRequest, server: &GatewayOverrides) -> Result<(), CliError> {
    list_scoped(command, crate::plugins::ConfigurationScope::Default, server)
}

pub(crate) fn list_scoped(
    command: PluginsListRequest,
    requested_scope: crate::plugins::ConfigurationScope,
    server: &GatewayOverrides,
) -> Result<(), CliError> {
    if requested_scope == crate::plugins::ConfigurationScope::Invalid {
        return Err(CliError::Config(
            "choose only one of --user or --global".into(),
        ));
    }
    let explicit_plugin_config = lifecycle_plugin_config_path(server);
    let (scopes, resolved) = if requested_scope == crate::plugins::ConfigurationScope::Default {
        let mut resolved = resolve_plugins_config_with_path(
            server.config.as_ref(),
            server.plugin_config_path.as_ref(),
        )?;
        crate::plugins::policy::apply_secure_runtime_defaults(&mut resolved.dynamic_plugin_policy);
        let scopes = load_and_hydrate_scopes(explicit_plugin_config.as_ref(), &resolved)?;
        (scopes, resolved)
    } else {
        hydrate_selected_scopes(
            load_scoped_registries_matching(explicit_plugin_config.as_ref(), |scope| {
                scope_matches(scope, requested_scope)
            })?,
            requested_scope,
            diagnostic_plugin_config_paths(
                server.config.as_ref(),
                server.plugin_config_path.as_ref(),
            ),
        )?
    };
    let host_config_by_id = host_config_by_id(&resolved);
    let records = collect_records(&scopes, command.all)
        .into_iter()
        .filter(|entry| scope_matches(entry.scope, requested_scope))
        .collect::<Vec<_>>();
    if records.is_empty() {
        if command.json {
            print_response_json(&list_success(
                "plugins list",
                None,
                &records,
                &host_config_by_id,
            ))?;
        } else {
            println!("No dynamic plugins registered.");
        }
        return Ok(());
    }
    if command.json {
        print_response_json(&list_success(
            "plugins list",
            None,
            &records,
            &host_config_by_id,
        ))?;
    } else {
        println!(
            "{}",
            PluginListView {
                records: &records,
                host_config_by_id: &host_config_by_id,
            }
        );
    }
    Ok(())
}

fn hydrate_selected_scopes(
    mut scopes: Vec<ScopedRegistry>,
    requested_scope: crate::plugins::ConfigurationScope,
    effective_policy_paths: Vec<PathBuf>,
) -> Result<(Vec<ScopedRegistry>, ResolvedConfig), CliError> {
    scopes.retain(|scope| scope_matches(scope.scope, requested_scope));
    let mut resolved = resolve_plugin_config_from_paths(
        scopes.iter().map(|scope| scope.plugins_toml_path.clone()),
    )?;
    resolved.dynamic_plugin_policy =
        resolve_dynamic_plugin_policy_from_paths(effective_policy_paths)?;
    crate::plugins::policy::apply_secure_runtime_defaults(&mut resolved.dynamic_plugin_policy);
    hydrate_scoped_registries(&mut scopes, &resolved)?;
    Ok((scopes, resolved))
}

pub(crate) fn inspect(
    command: PluginsInspectRequest,
    server: &GatewayOverrides,
) -> Result<(), CliError> {
    let explicit_plugin_config = lifecycle_plugin_config_path(server);
    let mut resolved = resolve_plugins_config_with_path(
        server.config.as_ref(),
        server.plugin_config_path.as_ref(),
    )?;
    crate::plugins::policy::apply_secure_runtime_defaults(&mut resolved.dynamic_plugin_policy);
    let host_config_by_id = host_config_by_id(&resolved);
    let scopes = load_and_hydrate_scopes(explicit_plugin_config.as_ref(), &resolved)?;
    let entry = find_registered_entry(&scopes, Some(&resolved), "plugins inspect", &command.id)?;
    let manifest_ref = manifest_ref_from_record(&entry.record)?;
    let (manifest, manifest_ref) = load_manifest_for_action("inspect", &manifest_ref)?;
    let policy = evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest);
    if command.json {
        print_response_json(&inspect_success(
            "plugins inspect",
            command.id.as_str(),
            &entry,
            &manifest,
            &manifest_ref,
            host_config_by_id.get(&command.id),
            &policy,
        ))?;
    } else {
        println!(
            "{}",
            PluginInspectView {
                entry: &entry,
                manifest: &manifest,
                manifest_ref: &manifest_ref,
                host_config: host_config_by_id.get(&command.id),
                policy: &policy,
            }
        );
    }
    Ok(())
}

pub(crate) fn enable(
    command: PluginsEnableRequest,
    server: &GatewayOverrides,
) -> Result<(), CliError> {
    mutate_enabled_state(command.id, server, true)
}

pub(crate) fn disable(
    command: PluginsDisableRequest,
    server: &GatewayOverrides,
) -> Result<(), CliError> {
    mutate_enabled_state(command.id, server, false)
}

#[cfg(test)]
pub(crate) fn remove(
    command: PluginsRemoveRequest,
    server: &GatewayOverrides,
) -> Result<(), CliError> {
    remove_scoped(command, crate::plugins::ConfigurationScope::Default, server)
}

pub(crate) fn remove_scoped(
    command: PluginsRemoveRequest,
    requested_scope: crate::plugins::ConfigurationScope,
    server: &GatewayOverrides,
) -> Result<(), CliError> {
    if requested_scope == crate::plugins::ConfigurationScope::Invalid {
        return Err(CliError::Config(
            "choose only one of --user or --global".into(),
        ));
    }
    let explicit_plugin_config = lifecycle_plugin_config_path(server);
    let mut scopes = load_scoped_registries_matching(explicit_plugin_config.as_ref(), |scope| {
        scope_matches(scope, requested_scope)
    })?;
    if requested_scope == crate::plugins::ConfigurationScope::Default {
        ensure_remove_scope_unambiguous(&scopes, &command.id)?;
    }
    let resolved = match find_record_by_id(&scopes, &command.id) {
        Ok(Some(_)) => None,
        Err(error) => return Err(error),
        Ok(None) => {
            let resolved = if requested_scope == crate::plugins::ConfigurationScope::Default {
                let resolved = resolve_plugins_config_with_path(
                    server.config.as_ref(),
                    server.plugin_config_path.as_ref(),
                )?;
                scopes = load_and_hydrate_scopes(explicit_plugin_config.as_ref(), &resolved)?;
                resolved
            } else {
                let (selected_scopes, resolved) = hydrate_selected_scopes(
                    scopes,
                    requested_scope,
                    diagnostic_plugin_config_paths(
                        server.config.as_ref(),
                        server.plugin_config_path.as_ref(),
                    ),
                )?;
                scopes = selected_scopes;
                resolved
            };
            find_record_by_id(&scopes, &command.id)?;
            Some(resolved)
        }
    };
    let entry = find_registered_entry(&scopes, resolved.as_ref(), "plugins remove", &command.id)?;
    let _lock = lock_plugin_toml(&entry.plugins_toml_path)?;
    let original_plugins_toml = plugin_toml_contents(&entry.plugins_toml_path)?;
    let environment_ref = entry.record.source.environment_ref.clone();

    scopes[entry.scope_index]
        .registry
        .remove(&command.id)
        .map_err(|error| CliError::Config(error.to_string()))?;
    let published = remove_dynamic_plugin_reference_with_revision(
        &entry.plugins_toml_path,
        &command.id,
        entry.record.source.manifest_ref.as_deref(),
        original_plugins_toml.as_deref(),
    )?;
    if let Err(error) = scopes[entry.scope_index].save() {
        if let Some(published) = published {
            let _ = restore_plugin_toml_if_current(
                &entry.plugins_toml_path,
                original_plugins_toml.as_deref(),
                &published,
            );
        }
        return Err(error);
    }

    if let Some(environment_ref) = environment_ref {
        remove_managed_environment(&entry.state_path, &command.id, &environment_ref)
            .map_err(CliError::Config)?;
        scopes[entry.scope_index]
            .registry
            .update_environment(&command.id, None, DynamicPluginCheckState::Unknown)
            .map_err(|error| CliError::Config(error.to_string()))?;
        scopes[entry.scope_index].save()?;
    }

    println!("Removed dynamic plugin {}", command.id);
    Ok(())
}

fn ensure_remove_scope_unambiguous(scopes: &[ScopedRegistry], id: &str) -> Result<(), CliError> {
    let mut matches = 0;
    for scope in scopes {
        let registered = scope
            .registry
            .get(id)
            .is_some_and(|record| !record.is_tombstoned());
        let declared = if registered {
            false
        } else {
            dynamic_manifest_refs(&scope.plugins_toml_path)?
                .iter()
                .any(|manifest_ref| {
                    crate::configuration::load_bounded_dynamic_plugin_manifest(manifest_ref)
                        .map(|(manifest, _)| manifest.plugin.id.trim() == id)
                        .unwrap_or(false)
                })
        };
        if registered || declared {
            matches += 1;
        }
    }
    if matches > 1 {
        return Err(CliError::Config(format!(
            "dynamic plugin '{id}' is configured in multiple lifecycle scopes; use --user or --global"
        )));
    }
    Ok(())
}

fn scope_matches(actual: RegistryScope, requested: crate::plugins::ConfigurationScope) -> bool {
    match requested {
        crate::plugins::ConfigurationScope::Default => true,
        crate::plugins::ConfigurationScope::User => {
            matches!(actual, RegistryScope::User | RegistryScope::Explicit)
        }
        crate::plugins::ConfigurationScope::Global => actual == RegistryScope::Global,
        crate::plugins::ConfigurationScope::Invalid => false,
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ActiveDynamicPluginComponent {
    pub(crate) plugin_id: String,
    pub(crate) kind: DynamicPluginKind,
    pub(crate) startup_class: nemo_relay_plugin_host::dynamic::DynamicPluginStartupClass,
    pub(crate) lifecycle_generation: u64,
    pub(crate) manifest_ref: Option<String>,
    pub(crate) environment_ref: Option<String>,
    pub(crate) config: Map<String, Value>,
    pub(crate) activation_snapshot: Option<Arc<DynamicPluginActivationSnapshot>>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct DynamicPluginActivationSnapshot {
    root: SnapshotRootGuard,
    original_manifest_ref: String,
    identity_manifest: PathBuf,
    activation_manifest: PathBuf,
    activation_environment_ref: Option<String>,
    identity_files: HashMap<PathBuf, PathBuf>,
    closure_digest: String,
    verification_digest: String,
    worker_path: Option<Vec<String>>,
}

impl DynamicPluginActivationSnapshot {
    pub(crate) fn worker_path(&self) -> Option<Vec<String>> {
        self.worker_path.clone()
    }

    #[cfg(test)]
    fn create(
        manifest_ref: &str,
        expected_plugin_id: &str,
        expected_kind: DynamicPluginKind,
        environment_ref: Option<&str>,
        host_policy: &crate::plugins::policy::DynamicPluginHostPolicy,
    ) -> Result<Arc<Self>, CliError> {
        Self::create_with_snapshot_source_directories(
            manifest_ref,
            expected_plugin_id,
            expected_kind,
            environment_ref,
            host_policy,
            &crate::plugins::policy::WorkerPathPolicy::default(),
            &[],
        )
    }

    /// Snapshot the runtime closure without placing copies inside source or lifecycle directories.
    fn create_with_snapshot_source_directories(
        manifest_ref: &str,
        expected_plugin_id: &str,
        expected_kind: DynamicPluginKind,
        environment_ref: Option<&str>,
        host_policy: &crate::plugins::policy::DynamicPluginHostPolicy,
        worker_paths: &crate::plugins::policy::WorkerPathPolicy,
        snapshot_source_directories: &[PathBuf],
    ) -> Result<Arc<Self>, CliError> {
        let (mut manifest, original_manifest_ref, manifest_bytes) =
            load_bounded_dynamic_plugin_manifest_bytes(manifest_ref)?;
        if manifest.plugin.id.trim() != expected_plugin_id || manifest.plugin.kind != expected_kind
        {
            return Err(CliError::Config(format!(
                "dynamic plugin manifest identity changed before activation for '{expected_plugin_id}'"
            )));
        }
        let policy = evaluate_dynamic_plugin_host_policy(host_policy, &manifest);
        validate_python_entrypoint_artifact(&manifest, &original_manifest_ref)
            .map_err(CliError::Config)?;

        let root_guard = create_snapshot_root()?;
        let root = root_guard.path();

        let identity_manifest = root.join("identity-manifest.toml");
        fs::write(&identity_manifest, &manifest_bytes).map_err(|error| {
            CliError::Config(format!(
                "failed to write dynamic plugin activation snapshot {}: {error}",
                identity_manifest.display()
            ))
        })?;
        let original_manifest_path = PathBuf::from(&original_manifest_ref);
        let manifest_directory = original_manifest_path
            .parent()
            .ok_or_else(|| {
                CliError::Config(format!(
                    "dynamic plugin manifest {} has no parent directory",
                    original_manifest_path.display()
                ))
            })?
            .to_path_buf();
        let canonical_manifest_directory =
            fs::canonicalize(&manifest_directory).map_err(|error| {
                CliError::Config(format!(
                    "failed to normalize dynamic plugin manifest directory {}: {error}",
                    manifest_directory.display()
                ))
            })?;
        if std::iter::once(&canonical_manifest_directory)
            .chain(snapshot_source_directories)
            .any(|directory| root.starts_with(directory))
        {
            return Err(CliError::Config(format!(
                "dynamic plugin activation snapshot {} must not be inside an active plugin directory",
                root.display()
            )));
        }
        let runtime_root = root.join("runtime");
        let mut budget = SnapshotBudget::default();
        let mut copied_files = HashMap::new();
        copy_snapshot_directory(
            &manifest_directory,
            &runtime_root,
            &mut copied_files,
            &mut budget,
            false,
            &mut Vec::new(),
        )?;
        let declared_artifact = manifest
            .source
            .as_ref()
            .and_then(|source| source.artifact.as_deref())
            .map(|artifact| fs::canonicalize(resolve_manifest_relative_path(&original_manifest_path, artifact)))
            .transpose()
            .map_err(|error| {
                CliError::Config(format!(
                    "failed to normalize dynamic plugin artifact for '{expected_plugin_id}': {error}"
                ))
            })?;
        let mut identity_files = HashMap::new();

        match &mut manifest.load {
            DynamicPluginManifestLoad::RustDynamic(load) => {
                if let Some(library) = load.library.as_deref() {
                    let (logical, _, copied) = copy_snapshot_file(
                        root,
                        &original_manifest_path,
                        library,
                        "library",
                        &mut copied_files,
                        &mut budget,
                    )?;
                    identity_files
                        .entry(logical)
                        .or_insert_with(|| copied.clone());
                    load.library = Some(copied.to_string_lossy().into_owned());
                }
            }
            DynamicPluginManifestLoad::Worker(load)
                if matches!(
                    load.runtime,
                    Some(WorkerRuntime::Rust | WorkerRuntime::Command)
                ) =>
            {
                if let Some(entrypoint) = load.entrypoint.as_deref() {
                    let (logical, canonical, copied) = copy_snapshot_file(
                        root,
                        &original_manifest_path,
                        entrypoint,
                        "entrypoint",
                        &mut copied_files,
                        &mut budget,
                    )?;
                    if declared_artifact.as_ref() != Some(&canonical) {
                        return Err(CliError::Config(format!(
                            "command worker dynamic plugin '{expected_plugin_id}' must declare its load.entrypoint as the integrity-checked source.artifact"
                        )));
                    }
                    identity_files
                        .entry(logical)
                        .or_insert_with(|| copied.clone());
                    load.entrypoint = Some(copied.to_string_lossy().into_owned());
                }
            }
            DynamicPluginManifestLoad::Worker(_) => {}
        }

        if let Some(source) = manifest.source.as_mut()
            && let Some(artifact) = source.artifact.as_deref()
        {
            let (logical, _, copied) = copy_snapshot_file(
                root,
                &original_manifest_path,
                artifact,
                "artifact",
                &mut copied_files,
                &mut budget,
            )?;
            identity_files.insert(logical, copied.clone());
            source.artifact = Some(copied.to_string_lossy().into_owned());
        }
        if let Some(integrity) = manifest.integrity.as_mut() {
            for signature in integrity.signature.iter_mut().chain(
                integrity
                    .dependencies
                    .values_mut()
                    .filter_map(|dependency| dependency.signature.as_mut()),
            ) {
                let (logical, _, copied) = copy_snapshot_file(
                    root,
                    &original_manifest_path,
                    signature,
                    "signature",
                    &mut copied_files,
                    &mut budget,
                )?;
                identity_files.insert(logical, copied.clone());
                *signature = copied.to_string_lossy().into_owned();
            }
        }

        let activation_environment_ref = snapshot_python_environment(
            &manifest,
            environment_ref,
            expected_plugin_id,
            root,
            &mut copied_files,
            &mut budget,
        )?;

        let activation_manifest = runtime_root.join("relay-plugin.toml");
        let rendered = toml::to_string(&manifest).map_err(|error| {
            CliError::Config(format!(
                "failed to encode dynamic plugin activation snapshot for '{expected_plugin_id}': {error}"
            ))
        })?;
        if rendered.len() as u64 > MAX_BOOTSTRAP_IDENTITY_FILE_BYTES {
            return Err(CliError::Config(format!(
                "dynamic plugin activation manifest for '{expected_plugin_id}' exceeds the {MAX_BOOTSTRAP_IDENTITY_FILE_BYTES}-byte activation snapshot budget"
            )));
        }
        fs::write(&activation_manifest, rendered).map_err(|error| {
            CliError::Config(format!(
                "failed to write dynamic plugin activation manifest {}: {error}",
                activation_manifest.display()
            ))
        })?;

        let trust = evaluate_dynamic_plugin_trust(
            &manifest,
            activation_manifest.to_string_lossy().as_ref(),
            &policy,
        );
        if !policy.policy_satisfied {
            return Err(CliError::Config(format!(
                "dynamic plugin '{expected_plugin_id}' activation snapshot violates host policy"
            )));
        }
        if let Some(failure) = trust.failure() {
            return Err(CliError::Config(
                failure.display(expected_plugin_id).to_string(),
            ));
        }
        if policy.artifact_sha256.is_some() || trust.authenticity == DynamicPluginCheckState::Valid
        {
            nemo_relay_plugin_host::dynamic::verify_snapshot_dependencies(
                &manifest,
                activation_manifest.to_string_lossy().as_ref(),
                &policy,
            )
            .map_err(|error| CliError::Config(error.to_string()))?;
        }

        let closure_digest = snapshot_tree_digest(root, Some(expected_plugin_id))?;
        let verification_digest = snapshot_tree_digest(root, None)?;
        #[cfg(unix)]
        protect_snapshot_tree(root)?;
        #[cfg(windows)]
        protect_snapshot_tree(root)?;
        Ok(Arc::new(Self {
            root: root_guard,
            original_manifest_ref,
            identity_manifest,
            activation_manifest,
            activation_environment_ref,
            identity_files,
            closure_digest,
            verification_digest,
            worker_path: worker_paths.for_manifest(&manifest).map(<[String]>::to_vec),
        }))
    }

    pub(crate) fn activation_manifest_ref(&self) -> String {
        self.activation_manifest.to_string_lossy().into_owned()
    }

    pub(crate) fn activation_environment_ref(&self) -> Option<&str> {
        self.activation_environment_ref.as_deref()
    }

    pub(crate) fn closure_digest(&self) -> &str {
        &self.closure_digest
    }

    pub(crate) fn verify_current(&self) -> Result<(), CliError> {
        verify_snapshot(self.root.path(), &self.verification_digest).map_err(Into::into)
    }

    pub(crate) fn original_manifest_ref(&self) -> &str {
        &self.original_manifest_ref
    }

    pub(crate) fn identity_manifest(&self) -> &Path {
        &self.identity_manifest
    }

    pub(crate) fn identity_file(&self, logical_path: &Path) -> Option<&Path> {
        self.identity_files.get(logical_path).map(PathBuf::as_path)
    }
}

fn snapshot_python_environment(
    manifest: &DynamicPluginManifest,
    environment_ref: Option<&str>,
    expected_plugin_id: &str,
    root: &Path,
    copied_files: &mut HashMap<PathBuf, PathBuf>,
    budget: &mut SnapshotBudget,
) -> Result<Option<String>, CliError> {
    if !matches!(
        &manifest.load,
        DynamicPluginManifestLoad::Worker(load) if load.runtime == Some(WorkerRuntime::Python)
    ) {
        return Ok(None);
    }
    let environment = environment_ref.ok_or_else(|| {
        CliError::Config(format!(
            "Python worker dynamic plugin '{expected_plugin_id}' has no managed environment"
        ))
    })?;
    let source_artifact_sha256 = trusted_source_artifact_sha256(manifest)?;
    let environment = PathBuf::from(environment);
    let expected_digest = verify_environment_attestation(&environment, source_artifact_sha256)
        .map_err(CliError::Config)?;
    let copied_environment = copy_verified_environment(
        root,
        &environment,
        expected_plugin_id,
        &expected_digest,
        copied_files,
        budget,
    )?;
    Ok(Some(copied_environment.to_string_lossy().into_owned()))
}

/// Assign a distinct external file destination to each canonical source path.
fn external_snapshot_file_path(source: &Path, label: &str) -> PathBuf {
    let identity = Sha256::digest(source.as_os_str().as_encoded_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    PathBuf::from(format!("external-{label}"))
        .join(identity)
        .join(source.file_name().unwrap_or_default())
}

/// Copy a declared file while preserving dependency directories and source identity.
fn copy_snapshot_file(
    root: &Path,
    manifest_path: &Path,
    reference: &str,
    label: &str,
    copied_files: &mut HashMap<PathBuf, PathBuf>,
    budget: &mut SnapshotBudget,
) -> Result<(PathBuf, PathBuf, PathBuf), CliError> {
    let logical = resolve_manifest_relative_path(manifest_path, reference);
    let canonical = fs::canonicalize(&logical).map_err(|error| {
        CliError::Config(format!(
            "failed to normalize dynamic plugin {label} {}: {error}",
            logical.display()
        ))
    })?;
    if let Some(copied) = copied_files.get(&canonical)
        && !matches!(label, "library" | "entrypoint")
    {
        return Ok((logical, canonical, copied.clone()));
    }
    if matches!(label, "library" | "entrypoint") {
        let manifest_directory = manifest_path
            .parent()
            .and_then(|parent| fs::canonicalize(parent).ok());
        if manifest_directory
            .as_ref()
            .is_some_and(|directory| canonical.starts_with(directory))
            && let Some(copied) = copied_files.get(&canonical)
        {
            // The manifest directory is copied as a complete closure before declared paths are
            // rewritten, so in-tree load targets already retain adjacent resources.
            return Ok((logical, canonical, copied.clone()));
        }
    }
    let external = root.join(format!("external-{label}"));
    if matches!(label, "library" | "entrypoint") {
        let parent = canonical.parent().ok_or_else(|| {
            CliError::Config(format!(
                "dynamic plugin {label} {} has no parent directory",
                canonical.display()
            ))
        })?;
        copy_snapshot_directory(
            parent,
            &external,
            copied_files,
            budget,
            false,
            &mut Vec::new(),
        )?;
    } else {
        let destination = root.join(external_snapshot_file_path(&canonical, label));
        fs::create_dir_all(destination.parent().expect("external file has parent"))
            .map_err(|error| CliError::Config(error.to_string()))?;
        copy_snapshot_regular_file(&canonical, &destination, copied_files, budget, label)?;
    }
    let copied = copied_files.get(&canonical).cloned().ok_or_else(|| {
        CliError::Config(format!(
            "dynamic plugin {label} {} was not included in its activation snapshot",
            canonical.display()
        ))
    })?;
    Ok((logical, canonical, copied))
}

fn resolve_manifest_relative_path(manifest_path: &Path, reference: &str) -> PathBuf {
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

/// Hash a manifest and its runtime closure using the same logical paths as activation snapshots.
pub(crate) fn dynamic_plugin_runtime_closure_digest(
    manifest_ref: &str,
    environment_ref: Option<&str>,
) -> Result<String, CliError> {
    let (manifest, normalized_manifest_ref, manifest_bytes) =
        load_bounded_dynamic_plugin_manifest_bytes(manifest_ref)?;
    let manifest_path = PathBuf::from(normalized_manifest_ref);
    let manifest_directory = manifest_path.parent().ok_or_else(|| {
        CliError::Config(format!(
            "dynamic plugin manifest {} has no parent directory",
            manifest_path.display()
        ))
    })?;
    let mut closure = RuntimeClosureSources::default();
    closure.record_bytes(PathBuf::from("identity-manifest.toml"), manifest_bytes)?;
    collect_runtime_closure_directory(
        manifest_directory,
        Path::new("runtime"),
        false,
        &mut Vec::new(),
        &mut closure,
    )?;

    let declared_artifact = manifest
        .source
        .as_ref()
        .and_then(|source| source.artifact.as_deref())
        .map(|artifact| fs::canonicalize(resolve_manifest_relative_path(&manifest_path, artifact)))
        .transpose()
        .map_err(|error| {
            CliError::Config(format!(
                "failed to normalize dynamic plugin artifact for '{}': {error}",
                manifest.plugin.id
            ))
        })?;
    match &manifest.load {
        DynamicPluginManifestLoad::RustDynamic(load) => {
            if let Some(library) = load.library.as_deref() {
                collect_declared_runtime_closure_file(
                    &manifest_path,
                    library,
                    "library",
                    &mut closure,
                )?;
            }
        }
        DynamicPluginManifestLoad::Worker(load)
            if matches!(
                load.runtime,
                Some(WorkerRuntime::Rust | WorkerRuntime::Command)
            ) =>
        {
            if let Some(entrypoint) = load.entrypoint.as_deref() {
                let canonical_entrypoint =
                    fs::canonicalize(resolve_manifest_relative_path(&manifest_path, entrypoint))
                        .map_err(|error| {
                            CliError::Config(format!(
                                "failed to normalize dynamic plugin entrypoint for '{}': {error}",
                                manifest.plugin.id
                            ))
                        })?;
                if declared_artifact.as_ref() != Some(&canonical_entrypoint) {
                    return Err(CliError::Config(format!(
                        "command worker dynamic plugin '{}' must declare its load.entrypoint as the integrity-checked source.artifact",
                        manifest.plugin.id
                    )));
                }
                collect_declared_runtime_closure_file(
                    &manifest_path,
                    entrypoint,
                    "entrypoint",
                    &mut closure,
                )?;
            }
        }
        DynamicPluginManifestLoad::Worker(load) if load.runtime == Some(WorkerRuntime::Python) => {
            let environment_ref = environment_ref.ok_or_else(|| {
                CliError::Config(format!(
                    "Python worker dynamic plugin '{}' has no managed environment",
                    manifest.plugin.id
                ))
            })?;
            let environment = Path::new(environment_ref);
            let source_artifact_sha256 = trusted_source_artifact_sha256(&manifest)?;
            read_environment_attestation(environment, source_artifact_sha256)
                .map_err(CliError::Config)?;
            let environment_name = environment.file_name().ok_or_else(|| {
                CliError::Config(format!(
                    "managed Python environment {} has no lifecycle environment name",
                    environment.display()
                ))
            })?;
            closure.record_file(
                Path::new(MANAGED_ENVIRONMENTS_DIR)
                    .join(environment_name)
                    .join(ENVIRONMENT_ATTESTATION_FILE),
                environment.join(ENVIRONMENT_ATTESTATION_FILE),
            )?;
        }
        DynamicPluginManifestLoad::Worker(_) => {}
    }
    if let Some(artifact) = manifest
        .source
        .as_ref()
        .and_then(|source| source.artifact.as_deref())
    {
        collect_declared_runtime_closure_file(&manifest_path, artifact, "artifact", &mut closure)?;
    }
    if let Some(integrity) = &manifest.integrity {
        for signature in integrity.signature.iter().chain(
            integrity
                .dependencies
                .values()
                .filter_map(|dependency| dependency.signature.as_ref()),
        ) {
            collect_declared_runtime_closure_file(
                &manifest_path,
                signature,
                "signature",
                &mut closure,
            )?;
        }
    }

    closure.digest()
}

fn trusted_source_artifact_sha256(manifest: &DynamicPluginManifest) -> Result<&str, CliError> {
    manifest
        .integrity
        .as_ref()
        .and_then(|integrity| integrity.sha256.as_deref())
        .map(str::trim)
        .filter(|digest| !digest.is_empty())
        .ok_or_else(|| {
            CliError::Config(format!(
                "Python worker dynamic plugin '{}' requires integrity.sha256 to bind its complete installed environment to the trusted source artifact",
                manifest.plugin.id
            ))
        })
}

enum RuntimeClosureSource {
    File(PathBuf),
    Bytes(Vec<u8>),
}

#[derive(Default)]
struct RuntimeClosureSources {
    files: BTreeMap<PathBuf, RuntimeClosureSource>,
    copied_files: HashMap<PathBuf, PathBuf>,
    entries: usize,
}

impl RuntimeClosureSources {
    fn record_file(&mut self, relative: PathBuf, source: PathBuf) -> Result<(), CliError> {
        self.entries = self.entries.saturating_add(1);
        self.record_reserved_file(relative, source);
        self.enforce_file_budget()
    }

    fn record_reserved_file(&mut self, relative: PathBuf, source: PathBuf) {
        self.files
            .insert(relative.clone(), RuntimeClosureSource::File(source.clone()));
        self.copied_files.insert(source, relative);
    }

    fn record_bytes(&mut self, relative: PathBuf, bytes: Vec<u8>) -> Result<(), CliError> {
        self.entries = self.entries.saturating_add(1);
        self.files
            .insert(relative, RuntimeClosureSource::Bytes(bytes));
        self.enforce_file_budget()
    }

    fn enforce_file_budget(&self) -> Result<(), CliError> {
        if self.entries > MAX_SNAPSHOT_FILES {
            Err(CliError::Config(format!(
                "dynamic plugin runtime closure exceeds the {MAX_SNAPSHOT_FILES}-entry activation snapshot budget"
            )))
        } else {
            Ok(())
        }
    }

    fn record_entry(&mut self) -> Result<(), CliError> {
        self.entries = self.entries.saturating_add(1);
        self.enforce_file_budget()
    }

    fn record_entries(&mut self, count: usize) -> Result<(), CliError> {
        self.entries = self.entries.saturating_add(count);
        self.enforce_file_budget()
    }

    fn digest(self) -> Result<String, CliError> {
        let activation_manifest = Path::new("runtime").join("relay-plugin.toml");
        let mut digest = Sha256::new();
        let mut budget = SnapshotBudget::default();
        for (relative, source) in self.files {
            if relative == activation_manifest {
                continue;
            }
            match source {
                RuntimeClosureSource::File(path) => {
                    digest_snapshot_file(
                        &mut digest,
                        &relative,
                        &path,
                        "dynamic plugin runtime closure file",
                        &mut budget,
                    )?;
                }
                RuntimeClosureSource::Bytes(bytes) => {
                    budget.record(&relative, bytes.len())?;
                    update_snapshot_entry_digest(
                        &mut digest,
                        &relative,
                        SnapshotEntryKind::File,
                        &bytes,
                    );
                }
            }
        }
        Ok(digest
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect())
    }
}

/// Record a declared file under the logical destination used by snapshot copying.
fn collect_declared_runtime_closure_file(
    manifest_path: &Path,
    reference: &str,
    label: &str,
    closure: &mut RuntimeClosureSources,
) -> Result<(), CliError> {
    let logical = resolve_manifest_relative_path(manifest_path, reference);
    let canonical = fs::canonicalize(&logical).map_err(|error| {
        CliError::Config(format!(
            "failed to normalize dynamic plugin {label} {}: {error}",
            logical.display()
        ))
    })?;
    if closure.copied_files.contains_key(&canonical) && !matches!(label, "library" | "entrypoint") {
        return Ok(());
    }
    if matches!(label, "library" | "entrypoint") {
        let manifest_directory = manifest_path
            .parent()
            .and_then(|parent| fs::canonicalize(parent).ok());
        if manifest_directory
            .as_ref()
            .is_some_and(|directory| canonical.starts_with(directory))
            && closure.copied_files.contains_key(&canonical)
        {
            return Ok(());
        }
        let parent = canonical.parent().ok_or_else(|| {
            CliError::Config(format!(
                "dynamic plugin {label} {} has no parent directory",
                canonical.display()
            ))
        })?;
        return collect_runtime_closure_directory(
            parent,
            Path::new(&format!("external-{label}")),
            false,
            &mut Vec::new(),
            closure,
        );
    }
    closure.record_file(external_snapshot_file_path(&canonical, label), canonical)
}

fn collect_runtime_closure_directory(
    source: &Path,
    destination: &Path,
    skip_python_cache: bool,
    ancestors: &mut Vec<PathBuf>,
    closure: &mut RuntimeClosureSources,
) -> Result<(), CliError> {
    closure.record_entry()?;
    collect_runtime_closure_directory_contents(
        source,
        destination,
        skip_python_cache,
        ancestors,
        closure,
    )
}

fn collect_runtime_closure_directory_contents(
    source: &Path,
    destination: &Path,
    skip_python_cache: bool,
    ancestors: &mut Vec<PathBuf>,
    closure: &mut RuntimeClosureSources,
) -> Result<(), CliError> {
    if ancestors.len() >= MAX_SNAPSHOT_DEPTH {
        return Err(CliError::Config(format!(
            "dynamic plugin runtime closure exceeds the {MAX_SNAPSHOT_DEPTH}-directory traversal depth at {}",
            source.display()
        )));
    }
    let canonical = fs::canonicalize(source).map_err(|error| {
        CliError::Config(format!(
            "failed to normalize dynamic plugin runtime directory {}: {error}",
            source.display()
        ))
    })?;
    if ancestors.contains(&canonical) {
        return Err(CliError::Config(format!(
            "dynamic plugin runtime closure contains a directory symlink cycle at {}",
            source.display()
        )));
    }
    ancestors.push(canonical.clone());
    let mut entries = bounded_runtime_directory_entries(
        &canonical,
        MAX_SNAPSHOT_FILES.saturating_sub(closure.entries),
    )?;
    closure.record_entries(entries.len())?;
    entries.sort_by_key(fs::DirEntry::file_name);
    for entry in entries {
        let source_path = entry.path();
        if skip_python_cache
            && (entry.file_name() == "__pycache__"
                || source_path.extension().and_then(|value| value.to_str()) == Some("pyc"))
        {
            continue;
        }
        let metadata = fs::symlink_metadata(&source_path)
            .map_err(|error| CliError::Config(error.to_string()))?;
        let resolved = if metadata.file_type().is_symlink() {
            fs::canonicalize(&source_path).map_err(|error| {
                CliError::Config(format!(
                    "failed to resolve dynamic plugin runtime symlink {}: {error}",
                    source_path.display()
                ))
            })?
        } else {
            source_path.clone()
        };
        let resolved_metadata =
            fs::metadata(&resolved).map_err(|error| CliError::Config(error.to_string()))?;
        let relative = destination.join(entry.file_name());
        if resolved_metadata.is_dir() {
            collect_runtime_closure_directory_contents(
                &resolved,
                &relative,
                skip_python_cache,
                ancestors,
                closure,
            )?;
        } else if resolved_metadata.is_file() {
            closure.record_reserved_file(relative, resolved);
        } else {
            return Err(CliError::Config(format!(
                "dynamic plugin runtime entry {} must resolve to a regular file or directory",
                source_path.display()
            )));
        }
    }
    ancestors.pop();
    Ok(())
}

pub(crate) fn active_dynamic_plugin_components(
    explicit_plugin_config: Option<&PathBuf>,
    resolved: &ResolvedConfig,
) -> Result<Vec<ActiveDynamicPluginComponent>, CliError> {
    active_dynamic_plugin_components_inner(explicit_plugin_config, resolved, true)
}

pub(crate) fn active_dynamic_plugin_components_for_identity(
    explicit_plugin_config: Option<&PathBuf>,
    resolved: &ResolvedConfig,
) -> Result<Vec<ActiveDynamicPluginComponent>, CliError> {
    let mut resolved = resolved.clone();
    crate::plugins::policy::apply_secure_runtime_defaults(&mut resolved.dynamic_plugin_policy);
    let scopes = load_scoped_registries(explicit_plugin_config)?;
    active_dynamic_plugin_components_from_scopes(&scopes, &resolved, false)
}

fn active_dynamic_plugin_components_inner(
    explicit_plugin_config: Option<&PathBuf>,
    resolved: &ResolvedConfig,
    create_activation_snapshots: bool,
) -> Result<Vec<ActiveDynamicPluginComponent>, CliError> {
    let mut resolved = resolved.clone();
    crate::plugins::policy::apply_secure_runtime_defaults(&mut resolved.dynamic_plugin_policy);
    let scopes = load_and_hydrate_scopes(explicit_plugin_config, &resolved)?;
    active_dynamic_plugin_components_from_scopes(&scopes, &resolved, create_activation_snapshots)
}

fn active_dynamic_plugin_components_from_scopes(
    scopes: &[ScopedRegistry],
    resolved: &ResolvedConfig,
    create_activation_snapshots: bool,
) -> Result<Vec<ActiveDynamicPluginComponent>, CliError> {
    let host_config_by_id = host_config_by_id(resolved);
    let snapshot_source_directories = if create_activation_snapshots {
        resolved
            .dynamic_plugins
            .iter()
            .filter_map(|resolved_plugin| {
                scopes
                    .iter()
                    .find(|scope| scope.plugins_toml_path == resolved_plugin.source)
                    .and_then(|scope| scope.registry.get(&resolved_plugin.plugin_id))
            })
            .filter(|record| {
                !record.is_tombstoned()
                    && record.spec.enabled
                    && record.status.validation.compatibility != DynamicPluginCheckState::Invalid
                    && !optional_trust_failure(record)
            })
            .filter_map(|record| match record.metadata.kind {
                DynamicPluginKind::RustDynamic => Some(manifest_ref_from_record(record)),
                DynamicPluginKind::Worker => record.source.manifest_ref.clone().map(Ok),
            })
            .map(|manifest_ref| {
                let manifest_ref = manifest_ref?;
                let manifest_path = Path::new(&manifest_ref);
                let manifest_directory = manifest_path.parent().ok_or_else(|| {
                    CliError::Config(format!(
                        "dynamic plugin manifest {} has no parent directory",
                        manifest_path.display()
                    ))
                })?;
                fs::canonicalize(manifest_directory).map_err(|error| {
                    CliError::Config(format!(
                        "failed to normalize dynamic plugin manifest directory {}: {error}",
                        manifest_directory.display()
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        Vec::new()
    };
    let mut components = Vec::new();

    for resolved_plugin in &resolved.dynamic_plugins {
        let Some(record) = scopes
            .iter()
            .find(|scope| scope.plugins_toml_path == resolved_plugin.source)
            .and_then(|scope| scope.registry.get(&resolved_plugin.plugin_id))
        else {
            return Err(CliError::Config(format!(
                "dynamic plugin '{}' is present in resolved config but not lifecycle state",
                resolved_plugin.plugin_id
            )));
        };
        if record.is_tombstoned() || !record.spec.enabled {
            continue;
        }
        if record.status.validation.compatibility == DynamicPluginCheckState::Invalid {
            if create_activation_snapshots {
                log::error!(
                    target: "nemo_relay.plugin",
                    event = "dynamic_plugin_incompatible",
                    plugin_id = record.metadata.id.as_str();
                    "Skipping enabled dynamic plugin '{}': {}. Remove its old registration with `nemo-relay plugins remove`, then rebuild and reinstall the plugin.",
                    record.metadata.id,
                    record.status.validation.message.as_deref().unwrap_or("invalid compatibility")
                );
            }
            continue;
        }
        if optional_trust_failure(record) {
            continue;
        }
        let host_config = host_config_by_id.get(&record.metadata.id).ok_or_else(|| {
            CliError::Config(format!(
                "dynamic plugin '{}' is enabled but has no resolved host config",
                record.metadata.id
            ))
        })?;
        let manifest_ref = match record.metadata.kind {
            DynamicPluginKind::RustDynamic => Some(manifest_ref_from_record(record)?),
            DynamicPluginKind::Worker => record.source.manifest_ref.clone(),
        };
        let activation_snapshot = if create_activation_snapshots {
            manifest_ref
                .as_deref()
                .map(|manifest_ref| {
                    DynamicPluginActivationSnapshot::create_with_snapshot_source_directories(
                        manifest_ref,
                        &record.metadata.id,
                        record.metadata.kind,
                        record.source.environment_ref.as_deref(),
                        &resolved.dynamic_plugin_policy,
                        &resolved.worker_paths,
                        &snapshot_source_directories,
                    )
                })
                .transpose()?
        } else {
            None
        };
        components.push(ActiveDynamicPluginComponent {
            plugin_id: record.metadata.id.clone(),
            kind: record.metadata.kind,
            startup_class: record
                .status
                .startup_class
                .unwrap_or(nemo_relay_plugin_host::dynamic::DynamicPluginStartupClass::Required),
            lifecycle_generation: record.metadata.generation,
            manifest_ref,
            environment_ref: record.source.environment_ref.clone(),
            config: host_config.config.clone(),
            activation_snapshot,
        });
    }

    Ok(components)
}

fn mutate_enabled_state(
    plugin_id: String,
    server: &GatewayOverrides,
    enabled: bool,
) -> Result<(), CliError> {
    let command = if enabled {
        "plugins enable"
    } else {
        "plugins disable"
    };
    let explicit_plugin_config = lifecycle_plugin_config_path(server);
    let (mut scopes, resolved) = if enabled {
        let mut resolved = resolve_plugins_config_with_path(
            server.config.as_ref(),
            server.plugin_config_path.as_ref(),
        )?;
        crate::plugins::policy::apply_secure_runtime_defaults(&mut resolved.dynamic_plugin_policy);
        let mut scopes = load_and_hydrate_scopes(explicit_plugin_config.as_ref(), &resolved)?;
        let entry = find_registered_entry(&scopes, Some(&resolved), command, &plugin_id)?;
        let host_config = require_host_config(&resolved, &entry, command)?;
        let manifest_ref = manifest_ref_from_record(&entry.record)?;
        let (manifest, manifest_ref) = load_manifest_for_action(command, &manifest_ref)?;
        let policy =
            evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest);
        let trust = evaluate_dynamic_plugin_trust(&manifest, &manifest_ref, &policy);
        update_registry_validation_status(
            &mut scopes[entry.scope_index],
            &plugin_id,
            &manifest,
            &policy,
            &trust,
        )?;
        if !policy.policy_satisfied {
            scopes[entry.scope_index].save()?;
            return Err(plugin_refused_with_code(
                command,
                Some(plugin_id.clone()),
                "policy_blocked",
                policy
                    .failure()
                    .map(|failure| failure.display(&plugin_id).to_string())
                    .unwrap_or_else(|| {
                        format!("dynamic plugin '{}' is blocked by host policy", plugin_id)
                    }),
            ));
        }
        if let Some(failure) = trust.failure() {
            scopes[entry.scope_index].save()?;
            return Err(plugin_refused_with_code(
                command,
                Some(plugin_id.clone()),
                trust_refusal_code(&trust),
                failure.display(&plugin_id).to_string(),
            ));
        }
        if let Some(environment_error) = scopes[entry.scope_index]
            .registry
            .get(&plugin_id)
            .and_then(|record| record.status.last_error.as_ref())
            .filter(|error| error.code == "environment_failed")
        {
            let message = environment_error.message.clone();
            scopes[entry.scope_index].save()?;
            return Err(plugin_refused_with_code(
                command,
                Some(plugin_id.clone()),
                "environment_failed",
                message,
            ));
        }
        validate_dynamic_plugin_config_schema(
            &manifest,
            &manifest_ref,
            &Value::Object(host_config.config.clone()),
        )
        .map_err(|error| {
            plugin_refused_with_code(
                command,
                Some(plugin_id.clone()),
                "config_schema_failed",
                format!(
                    "dynamic plugin '{plugin_id}' failed the configuration check: {error}. Check its configuration in {} and retry",
                    host_config.source.display()
                ),
            )
        })?;
        (scopes, Some(resolved))
    } else {
        let mut scopes = load_scoped_registries(explicit_plugin_config.as_ref())?;
        let resolved = match find_record_by_id(&scopes, &plugin_id) {
            Ok(Some(_)) => None,
            Ok(None) | Err(_) => {
                let resolved = resolve_plugins_config_with_path(
                    server.config.as_ref(),
                    server.plugin_config_path.as_ref(),
                )?;
                scopes = load_and_hydrate_scopes(explicit_plugin_config.as_ref(), &resolved)?;
                Some(resolved)
            }
        };
        (scopes, resolved)
    };
    let entry = find_registered_entry(&scopes, resolved.as_ref(), command, &plugin_id)?;
    if entry.record.is_tombstoned() {
        return Err(plugin_refused(
            command,
            Some(plugin_id.clone()),
            format!(
                "dynamic plugin '{}' is tombstoned and cannot be {}d",
                plugin_id,
                if enabled { "enable" } else { "disable" }
            ),
        ));
    }
    if enabled {
        scopes[entry.scope_index]
            .registry
            .enable(&plugin_id)
            .map_err(|error| CliError::Config(error.to_string()))?;
    } else {
        scopes[entry.scope_index]
            .registry
            .disable(&plugin_id)
            .map_err(|error| CliError::Config(error.to_string()))?;
    }
    scopes[entry.scope_index].save()?;

    println!(
        "{} dynamic plugin {}",
        if enabled { "Enabled" } else { "Disabled" },
        plugin_id
    );
    if enabled && let Some(error) = native_api_error_message(&entry.record) {
        warn_incompatible_native_plugin(&plugin_id, error);
    }
    Ok(())
}

fn load_and_hydrate_scopes(
    explicit_plugin_config: Option<&PathBuf>,
    resolved: &ResolvedConfig,
) -> Result<Vec<ScopedRegistry>, CliError> {
    let mut scopes = load_scoped_registries(explicit_plugin_config)?;
    hydrate_scoped_registries(&mut scopes, resolved)?;
    Ok(scopes)
}

fn hydrate_scoped_registries(
    scopes: &mut [ScopedRegistry],
    resolved: &ResolvedConfig,
) -> Result<BTreeSet<usize>, CliError> {
    let mut touched = BTreeSet::new();
    for plugin in &resolved.dynamic_plugins {
        let scope_index = scopes
            .iter()
            .position(|scope| scope.plugins_toml_path == plugin.source)
            .ok_or_else(|| {
                CliError::Config(format!(
                    "dynamic plugin '{}' resolved from {} but no matching lifecycle scope exists",
                    plugin.plugin_id,
                    plugin.source.display()
                ))
            })?;
        let (manifest, manifest_ref) = load_manifest_for_action("hydrate", &plugin.manifest_ref)?;
        let policy =
            evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest);
        let trust = evaluate_dynamic_plugin_trust(&manifest, &manifest_ref, &policy);
        if let Some(existing) = scopes[scope_index].registry.get(&plugin.plugin_id)
            && existing.source.manifest_ref.is_some()
        {
            let environment_ref = existing.source.environment_ref.clone();
            let record = validated_record_from_manifest(
                manifest,
                manifest_ref,
                environment_ref,
                &scopes[scope_index].state_path,
                &policy,
                &trust,
            )?;
            scopes[scope_index]
                .registry
                .replace_declaration(&plugin.plugin_id, record)
                .map_err(|error| CliError::Config(error.to_string()))?;
        } else if scopes[scope_index]
            .registry
            .get(&plugin.plugin_id)
            .is_some()
        {
            update_registry_validation_status(
                &mut scopes[scope_index],
                &plugin.plugin_id,
                &manifest,
                &policy,
                &trust,
            )?;
        } else {
            let state_path = scopes[scope_index].state_path.clone();
            let record = validated_record_from_manifest(
                manifest,
                manifest_ref,
                None,
                &state_path,
                &policy,
                &trust,
            )?;
            if record.status.validation.compatibility == DynamicPluginCheckState::Invalid {
                let mut records = scopes[scope_index].registry.cloned_records(true);
                records.push(record);
                scopes[scope_index].registry =
                    nemo_relay_plugin_host::dynamic::DynamicPluginRegistry::from_records(records)
                        .map_err(|error| CliError::Config(error.to_string()))?;
            } else {
                scopes[scope_index]
                    .registry
                    .add(record)
                    .map_err(|error| CliError::Config(error.to_string()))?;
            }
        }
        touched.insert(scope_index);
    }
    Ok(touched)
}

/// Build an inspectable registry record with native API, trust, and policy validation results.
fn validated_record_from_manifest(
    manifest: DynamicPluginManifest,
    manifest_ref: String,
    environment_ref: Option<String>,
    state_path: &Path,
    policy: &EvaluatedDynamicPluginHostPolicy,
    trust: &EvaluatedDynamicPluginTrust,
) -> Result<DynamicPluginRecord, CliError> {
    let native_error = manifest
        .compat
        .native_api
        .as_deref()
        .and_then(|api| nemo_relay_plugin_host::dynamic::native_api_support(api).err());
    let environment = environment_state(&manifest, state_path, environment_ref.as_deref());
    let compatibility_error = manifest.validate().err();
    let mut record = manifest
        .into_record_for_inspection(Some(manifest_ref))
        .map_err(|error| CliError::Config(error.to_string()))?;
    record.source.environment_ref = environment_ref;
    record.status.validation = DynamicPluginValidationStatus {
        manifest: DynamicPluginCheckState::Valid,
        compatibility: if compatibility_error.is_some() || native_error.is_some() {
            DynamicPluginCheckState::Invalid
        } else {
            DynamicPluginCheckState::Valid
        },
        integrity: trust.integrity,
        environment,
        authenticity: trust.authenticity,
        policy_satisfied: policy.check_state(),
        checked_at: None,
        message: Some(
            native_error
                .as_ref()
                .or(compatibility_error.as_ref())
                .map_or_else(|| VALIDATION_MESSAGE.into(), |error| error.to_string()),
        ),
    };
    record.status.startup_class = Some(policy.startup_class);
    record.status.attestation_mode = Some(policy.attestation_mode);
    record.status.last_error = native_error
        .map(
            |error| nemo_relay_plugin_host::dynamic::DynamicPluginFailure {
                phase: nemo_relay_plugin_host::dynamic::DynamicPluginFailurePhase::Validation,
                code: "native_api_unsupported".into(),
                message: error.to_string(),
            },
        )
        .or_else(|| {
            policy
                .last_error(&record.metadata.id)
                .or_else(|| trust.last_error(&record.metadata.id))
                .or_else(|| {
                    environment_last_error(
                        &record.metadata.id,
                        environment,
                        record.source.environment_ref.as_deref(),
                    )
                })
        });
    Ok(record)
}

fn host_config_by_id(resolved: &ResolvedConfig) -> HashMap<String, ResolvedDynamicPluginConfig> {
    resolved
        .dynamic_plugins
        .iter()
        .cloned()
        .map(|plugin| (plugin.plugin_id.clone(), plugin))
        .collect()
}

fn update_registry_policy_status(
    scope: &mut ScopedRegistry,
    plugin_id: &str,
    policy: &EvaluatedDynamicPluginHostPolicy,
) -> Result<(), CliError> {
    scope
        .registry
        .update_policy_status(
            plugin_id,
            policy.check_state(),
            policy.startup_class,
            policy.attestation_mode,
            policy.last_error(plugin_id),
        )
        .map_err(|error| CliError::Config(error.to_string()))
}

fn native_api_error_message(record: &DynamicPluginRecord) -> Option<&str> {
    record
        .status
        .last_error
        .as_ref()
        .filter(|error| error.code == "native_api_unsupported")
        .map(|error| error.message.as_str())
}

/// Refresh stored validation results while retaining unsupported native API failures.
fn update_registry_validation_status(
    scope: &mut ScopedRegistry,
    plugin_id: &str,
    manifest: &DynamicPluginManifest,
    policy: &EvaluatedDynamicPluginHostPolicy,
    trust: &EvaluatedDynamicPluginTrust,
) -> Result<(), CliError> {
    let environment_ref = scope
        .registry
        .get(plugin_id)
        .and_then(|record| record.source.environment_ref.as_deref());
    let environment = environment_state(manifest, &scope.state_path, environment_ref);
    let environment_error = environment_last_error(plugin_id, environment, environment_ref);
    let native_error = manifest
        .compat
        .native_api
        .as_deref()
        .and_then(|api| nemo_relay_plugin_host::dynamic::native_api_support(api).err());
    let compatibility_error = manifest.validate().err();
    scope
        .registry
        .update_validation_status(
            plugin_id,
            DynamicPluginValidationStatus {
                manifest: DynamicPluginCheckState::Valid,
                compatibility: if compatibility_error.is_some() || native_error.is_some() {
                    DynamicPluginCheckState::Invalid
                } else {
                    DynamicPluginCheckState::Valid
                },
                integrity: trust.integrity,
                environment,
                authenticity: trust.authenticity,
                policy_satisfied: policy.check_state(),
                checked_at: None,
                message: Some(
                    native_error
                        .as_ref()
                        .or(compatibility_error.as_ref())
                        .map_or_else(|| VALIDATION_MESSAGE.into(), |error| error.to_string()),
                ),
            },
        )
        .map_err(|error| CliError::Config(error.to_string()))?;
    update_registry_policy_status(scope, plugin_id, policy)?;
    scope
        .registry
        .update_last_error(
            plugin_id,
            native_error
                .map(|error| DynamicPluginFailure {
                    phase: DynamicPluginFailurePhase::Validation,
                    code: "native_api_unsupported".into(),
                    message: error.to_string(),
                })
                .or_else(|| policy.last_error(plugin_id))
                .or_else(|| trust.last_error(plugin_id))
                .or(environment_error),
        )
        .map_err(|error| CliError::Config(error.to_string()))
}

fn environment_last_error(
    plugin_id: &str,
    environment: DynamicPluginCheckState,
    environment_ref: Option<&str>,
) -> Option<DynamicPluginFailure> {
    (environment == DynamicPluginCheckState::Invalid).then(|| DynamicPluginFailure {
        phase: DynamicPluginFailurePhase::Validation,
        code: "environment_failed".into(),
        message: environment_ref.map_or_else(
            || {
                format!(
                    "dynamic plugin '{}' has no lifecycle-managed Python environment; run `nemo-relay plugins remove {}` to remove the manual registration, then run `nemo-relay plugins add <path>`",
                    plugin_id, plugin_id
                )
            },
            |environment_ref| {
                format!(
                    "dynamic plugin '{}' configured Python environment {} is unavailable",
                    plugin_id, environment_ref
                )
            },
        ),
    })
}

fn find_effective_record_by_id(
    scopes: &[ScopedRegistry],
    resolved: Option<&ResolvedConfig>,
    plugin_id: &str,
) -> Result<Option<ScopedDynamicPluginRecord>, CliError> {
    if let Some(plugin) = resolved.and_then(|resolved| {
        resolved
            .dynamic_plugins
            .iter()
            .find(|plugin| plugin.plugin_id == plugin_id)
    }) {
        return Ok(find_record_in_source(scopes, &plugin.source, plugin_id));
    }
    find_record_by_id(scopes, plugin_id)
}

fn find_registered_entry(
    scopes: &[ScopedRegistry],
    resolved: Option<&ResolvedConfig>,
    command: &'static str,
    plugin_id: &str,
) -> Result<self::state::ScopedDynamicPluginRecord, CliError> {
    find_effective_record_by_id(scopes, resolved, plugin_id)?.ok_or_else(|| {
        plugin_not_found(
            command,
            Some(plugin_id.to_owned()),
            format!(
                "dynamic plugin '{}' is not registered; run `nemo-relay plugins add <path>`",
                plugin_id
            ),
        )
    })
}

fn load_manifest_for_action(
    action: &str,
    path: impl Into<PathBuf>,
) -> Result<(DynamicPluginManifest, String), CliError> {
    let path = path.into();
    let result = if matches!(action, "hydrate" | "inspect" | "validate") {
        crate::configuration::load_bounded_dynamic_plugin_manifest_for_inspection(&path)
    } else {
        crate::configuration::load_bounded_dynamic_plugin_manifest(&path)
    };
    result.map_err(|error| CliError::Config(format!("dynamic plugin {action} failed: {error}")))
}

fn validate_manifest_schema(
    manifest: &DynamicPluginManifest,
    manifest_ref: &str,
) -> Result<(), CliError> {
    validate_dynamic_plugin_config_schema_definition(manifest, manifest_ref)
        .map_err(|error| CliError::Config(error.to_string()))
}

fn require_host_config<'a>(
    resolved: &'a ResolvedConfig,
    entry: &ScopedDynamicPluginRecord,
    command: &'static str,
) -> Result<&'a ResolvedDynamicPluginConfig, CliError> {
    let plugin_id = &entry.record.metadata.id;
    if entry.record.is_tombstoned() {
        return Err(plugin_refused(
            command,
            Some(plugin_id.clone()),
            format!(
                "dynamic plugin '{plugin_id}' is tombstoned. Register it again with `nemo-relay plugins add <path>`"
            ),
        ));
    }
    resolved
        .dynamic_plugins
        .iter()
        .find(|plugin| &plugin.plugin_id == plugin_id)
        .ok_or_else(|| {
            plugin_refused_with_code(
                command,
                Some(plugin_id.clone()),
                "host_config_missing",
                format!(
                    "dynamic plugin '{plugin_id}' has no resolved host config. Restore its `[[plugins.dynamic]]` entry in {} and retry",
                    entry.plugins_toml_path.display()
                ),
            )
        })
}

fn manifest_ref_from_record(record: &DynamicPluginRecord) -> Result<String, CliError> {
    record.source.manifest_ref.clone().ok_or_else(|| {
        CliError::Config(format!(
            "dynamic plugin '{}' has no manifest_ref in lifecycle state",
            record.metadata.id
        ))
    })
}

fn ensure_scope(
    scopes: &mut Vec<ScopedRegistry>,
    scope: RegistryScope,
    plugins_toml_path: PathBuf,
    state_path: PathBuf,
) -> usize {
    if let Some(index) = scopes.iter().position(|existing| {
        existing.scope == scope
            && existing.plugins_toml_path == plugins_toml_path
            && existing.state_path == state_path
    }) {
        return index;
    }
    scopes.push(ScopedRegistry {
        scope,
        plugins_toml_path,
        state_path,
        registry: nemo_relay_plugin_host::dynamic::DynamicPluginRegistry::new(),
    });
    scopes.len() - 1
}

fn scope_flags_selected(scope: &crate::plugins::ConfigurationScope) -> bool {
    !matches!(scope, crate::plugins::ConfigurationScope::Default)
}

fn optional_trust_failure(record: &nemo_relay_plugin_host::dynamic::DynamicPluginRecord) -> bool {
    record.status.startup_class
        == Some(nemo_relay_plugin_host::dynamic::DynamicPluginStartupClass::Optional)
        && (record.status.validation.integrity == DynamicPluginCheckState::Invalid
            || record.status.validation.authenticity == DynamicPluginCheckState::Invalid)
}

fn required_startup_failure(
    entry: &ScopedDynamicPluginRecord,
    resolved_plugins: &[ResolvedDynamicPluginConfig],
) -> Option<String> {
    if entry.record.status.startup_class
        != Some(nemo_relay_plugin_host::dynamic::DynamicPluginStartupClass::Required)
    {
        return None;
    }

    if entry.record.status.validation.compatibility == DynamicPluginCheckState::Invalid {
        return Some(
            entry.record.status.validation.message.as_deref().unwrap_or(
                "required dynamic plugin is incompatible; remove its old registration, then rebuild and reinstall the plugin"
            )
            .to_owned(),
        );
    }

    if entry.record.status.validation.policy_satisfied == DynamicPluginCheckState::Invalid {
        return Some(
            entry
                .record
                .status
                .last_error
                .as_ref()
                .map(|error| error.message.as_str())
                .unwrap_or("blocked by host policy")
                .to_owned(),
        );
    }
    if entry.record.status.validation.integrity == DynamicPluginCheckState::Invalid
        || entry.record.status.validation.authenticity == DynamicPluginCheckState::Invalid
    {
        return Some(
            entry
                .record
                .status
                .last_error
                .as_ref()
                .map(|error| error.message.as_str())
                .unwrap_or("required dynamic plugin trust verification failed")
                .to_owned(),
        );
    }
    if entry.record.status.validation.environment == DynamicPluginCheckState::Invalid {
        return Some(
            entry
                .record
                .status
                .last_error
                .as_ref()
                .map(|error| error.message.as_str())
                .unwrap_or("required dynamic plugin environment is unavailable")
                .to_owned(),
        );
    }

    let manifest_ref = entry
        .record
        .source
        .manifest_ref
        .as_deref()
        .map(Path::new)
        .map(Path::to_path_buf);
    if manifest_ref.is_none() {
        return Some("required dynamic plugin has no manifest_ref in lifecycle state".to_owned());
    }

    let manifest_ref = manifest_ref.expect("manifest_ref checked above");
    if !resolved_plugins
        .iter()
        .any(|plugin| plugin.plugin_id == entry.record.metadata.id)
    {
        if !manifest_ref.exists() {
            return Some(format!(
                "required dynamic plugin manifest is no longer available at {}",
                manifest_ref.display()
            ));
        }

        if let Err(error) =
            crate::configuration::load_bounded_dynamic_plugin_manifest(&manifest_ref)
        {
            return Some(format!(
                "required dynamic plugin manifest at {} is unreadable: {}",
                manifest_ref.display(),
                error
            ));
        }
    }

    None
}

#[cfg(test)]
#[path = "../../../tests/coverage/shared/plugins_lifecycle_tests.rs"]
mod tests;
