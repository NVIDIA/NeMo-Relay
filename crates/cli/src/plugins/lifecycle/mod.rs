// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fmt;
use std::fs;
use std::io::Write;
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
use crate::error::{CliError, PluginLifecycleFailureKind};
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
use super::schema::PluginConfigSchema;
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
    PythonEnvironmentCommandRunner, environment_state, environment_tree_digest,
    make_global_environment_readable, provision_python_environment, read_environment_attestation,
    remove_managed_environment, remove_managed_environment_for_plugin,
    validate_python_entrypoint_artifact, verify_environment_attestation,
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

const VALIDATION_MESSAGE: &str = "validated by CLI";
const STORED_RUNTIME_STATE_NOTE: &str = "Runtime state is stored CLI lifecycle state, not live gateway health. A running worker can appear stopped. These commands do not query the gateway for readiness.";
const ACTIVATION_SNAPSHOT_DIR_ENV: &str = "NEMO_RELAY_PLUGIN_SNAPSHOT_DIR";
const ACTIVATION_SNAPSHOT_DIRECTORY_PREFIX: &str = "nrs";
// Keep the Windows snapshot layout aligned with the worker host's path validation.
// Persisted managed environments retain their existing directory names.
const SNAPSHOT_ENVIRONMENTS_DIR: &str = if cfg!(windows) {
    "e"
} else {
    MANAGED_ENVIRONMENTS_DIR
};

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
    load_config_schema_for_manifest(&manifest, &manifest_ref)?;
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
    // A managed install authenticates the archive before reaching package setup.
    if approval.is_none()
        && environment::is_python_worker(&manifest)
        && (policy.artifact_sha256.is_some()
            || policy.attestation_mode == DynamicPluginAttestationMode::SignatureRequired)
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
        .filter_map(|entry| required_startup_failure(&entry, resolved.dynamic_plugins.as_slice()))
        .collect::<Vec<_>>();

    if required_failures.is_empty() {
        return Ok(());
    }

    Err(CliError::Config(format!(
        "required dynamic plugin startup preflight failed:\n{}",
        required_failures.join("\n")
    )))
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
            load_config_schema_for_manifest(&manifest, &manifest_ref)?;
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
            let host_config_by_id = host_config_by_id(&resolved);
            let mut scopes = load_and_hydrate_scopes(explicit_plugin_config.as_ref(), &resolved)?;
            let entry =
                find_registered_entry(&scopes, Some(&resolved), "plugins validate", &plugin_id)?;
            let manifest_ref = manifest_ref_from_record(&entry.record)?;
            let (manifest, manifest_ref) = load_manifest_for_action("validate", &manifest_ref)?;
            validate_python_entrypoint_artifact(&manifest, &manifest_ref)
                .map_err(CliError::Config)?;
            load_config_schema_for_manifest(&manifest, &manifest_ref)
                .and_then(|schema| {
                    let Some(schema) = schema else {
                        return Ok(());
                    };
                    let config = host_config_by_id
                        .get(&plugin_id)
                        .map(|host_config| Value::Object(host_config.config.clone()))
                        .unwrap_or_else(|| Value::Object(Map::new()));
                    schema.validate(&config)
                })
                .map_err(
                    |error| match validation_compatibility_error(&manifest, Some(&entry)) {
                        Some(reason) => CliError::Config(format!("{reason}; {error}")),
                        None => error,
                    },
                )?;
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
                    host_config: host_config_by_id.get(&plugin_id),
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
    pub(crate) lifecycle_generation: u64,
    pub(crate) manifest_ref: Option<String>,
    pub(crate) environment_ref: Option<String>,
    pub(crate) config: Map<String, Value>,
    pub(crate) activation_snapshot: Option<Arc<DynamicPluginActivationSnapshot>>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) struct DynamicPluginActivationSnapshot {
    root: PathBuf,
    original_manifest_ref: String,
    identity_manifest: PathBuf,
    activation_manifest: PathBuf,
    activation_environment_ref: Option<String>,
    identity_files: HashMap<PathBuf, PathBuf>,
    closure_digest: String,
    verification_digest: String,
}

impl DynamicPluginActivationSnapshot {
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

        let root = activation_snapshot_root()?;
        fs::create_dir(&root).map_err(|error| {
            CliError::Config(format!(
                "failed to create dynamic plugin activation snapshot {}: {error}",
                root.display()
            ))
        })?;
        let root = fs::canonicalize(&root).map_err(|error| {
            CliError::Config(format!(
                "failed to normalize dynamic plugin activation snapshot {}: {error}",
                root.display()
            ))
        })?;
        let mut root_guard = SnapshotRootGuard(Some(root.clone()));
        #[cfg(unix)]
        fs::set_permissions(&root, {
            use std::os::unix::fs::PermissionsExt;
            fs::Permissions::from_mode(0o700)
        })
        .map_err(|error| {
            CliError::Config(format!(
                "failed to protect dynamic plugin activation snapshot {}: {error}",
                root.display()
            ))
        })?;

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
                        &root,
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
                        &root,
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
                &root,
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
                    &root,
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
            &root,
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

        let closure_digest = snapshot_tree_digest(&root, true)?;
        let verification_digest = snapshot_tree_digest(&root, false)?;
        #[cfg(unix)]
        protect_snapshot_tree(&root)?;
        #[cfg(windows)]
        protect_snapshot_tree(&root)?;
        root_guard.0 = None;
        Ok(Arc::new(Self {
            root,
            original_manifest_ref,
            identity_manifest,
            activation_manifest,
            activation_environment_ref,
            identity_files,
            closure_digest,
            verification_digest,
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
        let actual = snapshot_tree_digest(&self.root, false)?;
        if actual == self.verification_digest {
            Ok(())
        } else {
            Err(CliError::Config(format!(
                "dynamic plugin activation snapshot {} changed before code load",
                self.root.display()
            )))
        }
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

fn activation_snapshot_parent() -> PathBuf {
    std::env::var_os(ACTIVATION_SNAPSHOT_DIR_ENV)
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
}

fn activation_snapshot_root() -> Result<PathBuf, CliError> {
    let parent = activation_snapshot_parent();
    fs::create_dir_all(&parent).map_err(|error| {
        CliError::Config(format!(
            "failed to create dynamic plugin activation snapshot parent {}: {error}",
            parent.display()
        ))
    })?;
    Ok(activation_snapshot_path(&parent, uuid::Uuid::now_v7()))
}

fn activation_snapshot_path(parent: &Path, snapshot_id: uuid::Uuid) -> PathBuf {
    // Encode the complete UUID more compactly on Windows without truncating its identity.
    #[cfg(windows)]
    let snapshot_id = {
        use base64::Engine;
        base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(snapshot_id.as_bytes())
    };
    #[cfg(not(windows))]
    let snapshot_id = snapshot_id.simple();
    parent.join(format!(
        "{ACTIVATION_SNAPSHOT_DIRECTORY_PREFIX}-{snapshot_id}"
    ))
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
    let copied_environment =
        snapshot_python_environment_path(root, &environment, expected_plugin_id)?;
    copy_snapshot_directory(
        &environment,
        &copied_environment,
        copied_files,
        budget,
        true,
        &mut Vec::new(),
    )?;
    let copied_digest = environment_tree_digest(&copied_environment).map_err(CliError::Config)?;
    if copied_digest != expected_digest {
        return Err(CliError::Config(format!(
            "managed Python environment snapshot {} changed during copying",
            copied_environment.display()
        )));
    }
    Ok(Some(copied_environment.to_string_lossy().into_owned()))
}

/// Keep read-only preflight and activation on the same environment layout.
fn snapshot_python_environment_path(
    root: &Path,
    environment: &Path,
    expected_plugin_id: &str,
) -> Result<PathBuf, CliError> {
    let environment_name = environment.file_name().ok_or_else(|| {
        CliError::Config(format!(
            "managed Python environment {} has no lifecycle environment name",
            environment.display()
        ))
    })?;
    #[cfg(windows)]
    let environment_name = {
        use base64::Engine;
        let hash = Sha256::digest(expected_plugin_id.as_bytes());
        let expected_name = hash
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        // Do not turn a mismatched source name into a valid managed path.
        if environment_name == std::ffi::OsStr::new(&expected_name) {
            std::ffi::OsString::from(base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(hash))
        } else {
            environment_name.to_os_string()
        }
    };
    #[cfg(not(windows))]
    let _ = expected_plugin_id;
    Ok(root.join(SNAPSHOT_ENVIRONMENTS_DIR).join(environment_name))
}

struct SnapshotRootGuard(Option<PathBuf>);

impl Drop for SnapshotRootGuard {
    fn drop(&mut self) {
        if let Some(root) = self.0.take() {
            make_snapshot_removable(&root);
            let _ = fs::remove_dir_all(root);
        }
    }
}

impl Drop for DynamicPluginActivationSnapshot {
    fn drop(&mut self) {
        make_snapshot_removable(&self.root);
        let _ = fs::remove_dir_all(&self.root);
    }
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

const MAX_SNAPSHOT_FILES: usize = 100_000;
const MAX_SNAPSHOT_DEPTH: usize = 128;

#[derive(Default)]
struct SnapshotBudget {
    entries: usize,
    bytes: u64,
}

impl SnapshotBudget {
    fn record(&mut self, path: &Path, bytes: usize) -> Result<(), CliError> {
        self.record_entries(path, 1)?;
        self.record_bytes(path, bytes)
    }

    fn record_entries(&mut self, path: &Path, count: usize) -> Result<(), CliError> {
        self.entries = self.entries.saturating_add(count);
        if self.entries > MAX_SNAPSHOT_FILES {
            return Err(CliError::Config(format!(
                "dynamic plugin runtime closure exceeds the {MAX_SNAPSHOT_FILES}-entry activation snapshot budget at {}",
                path.display()
            )));
        }
        Ok(())
    }

    fn record_bytes(&mut self, path: &Path, bytes: usize) -> Result<(), CliError> {
        self.bytes = self.bytes.saturating_add(bytes as u64);
        if self.bytes > MAX_BOOTSTRAP_IDENTITY_FILE_BYTES {
            return Err(CliError::Config(format!(
                "dynamic plugin runtime closure exceeds the {MAX_BOOTSTRAP_IDENTITY_FILE_BYTES}-byte activation snapshot budget at {}",
                path.display()
            )));
        }
        Ok(())
    }

    fn record_directory(&mut self, path: &Path) -> Result<(), CliError> {
        self.record_entries(path, 1)
    }
}

fn copy_snapshot_directory(
    source: &Path,
    destination: &Path,
    copied_files: &mut HashMap<PathBuf, PathBuf>,
    budget: &mut SnapshotBudget,
    skip_python_cache: bool,
    ancestors: &mut Vec<PathBuf>,
) -> Result<(), CliError> {
    budget.record_directory(source)?;
    copy_snapshot_directory_contents(
        source,
        destination,
        copied_files,
        budget,
        skip_python_cache,
        ancestors,
    )
}

fn copy_snapshot_directory_contents(
    source: &Path,
    destination: &Path,
    copied_files: &mut HashMap<PathBuf, PathBuf>,
    budget: &mut SnapshotBudget,
    skip_python_cache: bool,
    ancestors: &mut Vec<PathBuf>,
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
    if destination.starts_with(&canonical) {
        return Err(CliError::Config(format!(
            "dynamic plugin activation snapshot directory {} must not be inside a directory copied into the activation snapshot {}",
            destination.display(),
            canonical.display()
        )));
    }
    if ancestors.contains(&canonical) {
        return Err(CliError::Config(format!(
            "dynamic plugin runtime closure contains a directory symlink cycle at {}",
            source.display()
        )));
    }
    ancestors.push(canonical.clone());
    fs::create_dir_all(destination).map_err(|error| {
        CliError::Config(format!(
            "failed to create dynamic plugin snapshot directory {}: {error}",
            destination.display()
        ))
    })?;
    let mut entries = bounded_runtime_directory_entries(
        &canonical,
        MAX_SNAPSHOT_FILES.saturating_sub(budget.entries),
    )?;
    budget.record_entries(source, entries.len())?;
    entries.sort_by_key(fs::DirEntry::file_name);
    for entry in entries {
        copy_snapshot_entry(
            entry,
            destination,
            copied_files,
            budget,
            skip_python_cache,
            ancestors,
        )?;
    }
    ancestors.pop();
    Ok(())
}

fn copy_snapshot_entry(
    entry: fs::DirEntry,
    destination: &Path,
    copied_files: &mut HashMap<PathBuf, PathBuf>,
    budget: &mut SnapshotBudget,
    skip_python_cache: bool,
    ancestors: &mut Vec<PathBuf>,
) -> Result<(), CliError> {
    let source_path = entry.path();
    if skip_python_cache
        && (entry.file_name() == "__pycache__"
            || source_path.extension().and_then(|value| value.to_str()) == Some("pyc"))
    {
        return Ok(());
    }
    let destination_path = destination.join(entry.file_name());
    // Rust can copy extended-length paths that Python cannot import with the default
    // Windows long-path policy. Fail before launch rather than timing out in the worker.
    #[cfg(windows)]
    if skip_python_cache && !windows_long_paths_enabled() {
        validate_windows_python_snapshot_path(&destination_path)?;
    }
    let metadata =
        fs::symlink_metadata(&source_path).map_err(|error| CliError::Config(error.to_string()))?;
    let resolved = resolve_snapshot_entry(&source_path, &metadata)?;
    let resolved_metadata =
        fs::metadata(&resolved).map_err(|error| CliError::Config(error.to_string()))?;
    if resolved_metadata.is_dir() {
        // Expanding the standard Linux venv alias would duplicate all installed packages in the
        // activation snapshot and can exhaust the snapshot byte budget.
        if skip_python_cache
            && preserve_python_lib64_alias(&source_path, &destination_path, &metadata)?
        {
            return Ok(());
        }
        return copy_snapshot_directory_contents(
            &resolved,
            &destination_path,
            copied_files,
            budget,
            skip_python_cache,
            ancestors,
        );
    }
    if !resolved_metadata.is_file() {
        return Err(CliError::Config(format!(
            "dynamic plugin runtime entry {} must resolve to a regular file or directory",
            source_path.display()
        )));
    }
    if preserve_python_launcher(
        &source_path,
        &destination_path,
        &resolved,
        &metadata,
        copied_files,
    )? {
        return Ok(());
    }
    copy_snapshot_regular_file(
        &resolved,
        &destination_path,
        copied_files,
        budget,
        "runtime file",
    )
}

#[cfg(windows)]
fn windows_long_paths_enabled() -> bool {
    use std::sync::OnceLock;
    use windows_sys::Win32::Foundation::ERROR_SUCCESS;
    use windows_sys::Win32::System::Registry::{
        HKEY_LOCAL_MACHINE, RRF_RT_REG_DWORD, RegGetValueW,
    };
    use windows_sys::core::w;

    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        let mut enabled = 0_u32;
        let mut size = std::mem::size_of_val(&enabled) as u32;
        // SAFETY: The key/value strings are NUL-terminated and the writable buffer
        // and its size describe a DWORD. The predefined key does not need closing.
        let status = unsafe {
            RegGetValueW(
                HKEY_LOCAL_MACHINE,
                w!("SYSTEM\\CurrentControlSet\\Control\\FileSystem"),
                w!("LongPathsEnabled"),
                RRF_RT_REG_DWORD,
                std::ptr::null_mut(),
                (&mut enabled as *mut u32).cast(),
                &mut size,
            )
        };
        status == ERROR_SUCCESS && enabled == 1
    })
}

#[cfg(windows)]
fn validate_windows_python_snapshot_path(path: &Path) -> Result<(), CliError> {
    use std::os::windows::ffi::OsStrExt;

    let mut length = path.as_os_str().encode_wide().count();
    // canonicalize adds a verbatim prefix. Python's import machinery also uses
    // ordinary DOS/UNC paths, so measure the path without that prefix.
    if let Some(std::path::Component::Prefix(prefix)) = path.components().next() {
        match prefix.kind() {
            std::path::Prefix::VerbatimDisk(_) => length -= 4,
            std::path::Prefix::VerbatimUNC(_, _) => length -= 6,
            _ => {}
        }
    }
    if length >= 260 {
        return Err(CliError::Config(format!(
            "Python worker activation snapshot path too long ({length} UTF-16 code units; Windows MAX_PATH is 260 including the terminator): {}. Set {ACTIVATION_SNAPSHOT_DIR_ENV} to a shorter directory (for example C:\\rt), or enable Windows long paths (LongPathsEnabled) and restart Relay",
            path.display()
        )));
    }
    Ok(())
}

#[cfg(unix)]
fn preserve_python_lib64_alias(
    source: &Path,
    destination: &Path,
    metadata: &fs::Metadata,
) -> Result<bool, CliError> {
    if !metadata.file_type().is_symlink()
        || source.file_name() != Some(std::ffi::OsStr::new("lib64"))
        || source
            .parent()
            .is_none_or(|root| !root.join("pyvenv.cfg").is_file())
    {
        return Ok(false);
    }
    let target = fs::read_link(source).map_err(|error| {
        CliError::Config(format!(
            "failed to read Python venv lib64 symlink {}: {error}",
            source.display()
        ))
    })?;
    if target != Path::new("lib") {
        return Ok(false);
    }
    std::os::unix::fs::symlink(&target, destination).map_err(|error| {
        CliError::Config(format!(
            "failed to preserve Python venv lib64 symlink {}: {error}",
            destination.display()
        ))
    })?;
    Ok(true)
}

#[cfg(not(unix))]
fn preserve_python_lib64_alias(
    _source: &Path,
    _destination: &Path,
    _metadata: &fs::Metadata,
) -> Result<bool, CliError> {
    Ok(false)
}

fn resolve_snapshot_entry(path: &Path, metadata: &fs::Metadata) -> Result<PathBuf, CliError> {
    if metadata.file_type().is_symlink() {
        fs::canonicalize(path).map_err(|error| {
            CliError::Config(format!(
                "failed to resolve dynamic plugin runtime symlink {}: {error}",
                path.display()
            ))
        })
    } else {
        Ok(path.to_path_buf())
    }
}

#[cfg(unix)]
fn preserve_python_launcher(
    source: &Path,
    destination: &Path,
    resolved: &Path,
    metadata: &fs::Metadata,
    copied_files: &mut HashMap<PathBuf, PathBuf>,
) -> Result<bool, CliError> {
    if !metadata.file_type().is_symlink() || !is_python_venv_launcher(source) {
        return Ok(false);
    }
    let target = fs::read_link(source).map_err(|error| {
        CliError::Config(format!(
            "failed to read Python venv launcher symlink {}: {error}",
            source.display()
        ))
    })?;
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent).map_err(|error| CliError::Config(error.to_string()))?;
    }
    std::os::unix::fs::symlink(&target, destination).map_err(|error| {
        CliError::Config(format!(
            "failed to preserve Python venv launcher symlink {}: {error}",
            destination.display()
        ))
    })?;
    copied_files.insert(resolved.to_path_buf(), destination.to_path_buf());
    Ok(true)
}

#[cfg(not(unix))]
fn preserve_python_launcher(
    _source: &Path,
    _destination: &Path,
    _resolved: &Path,
    _metadata: &fs::Metadata,
    _copied_files: &mut HashMap<PathBuf, PathBuf>,
) -> Result<bool, CliError> {
    Ok(false)
}

#[cfg(unix)]
fn is_python_venv_launcher(path: &Path) -> bool {
    let Some(parent) = path.parent() else {
        return false;
    };
    parent.file_name() == Some(std::ffi::OsStr::new("bin"))
        && path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name == "python" || name.starts_with("python3"))
}

fn copy_snapshot_regular_file(
    source: &Path,
    destination: &Path,
    copied_files: &mut HashMap<PathBuf, PathBuf>,
    budget: &mut SnapshotBudget,
    description: &str,
) -> Result<(), CliError> {
    let description = format!("dynamic plugin {description}");
    let source_file = open_bounded_regular_file(source, &description).map_err(CliError::Config)?;
    budget.record_bytes(source, source_file.len())?;
    let write_error = |error| {
        format!(
            "failed to write dynamic plugin snapshot file {}: {error}",
            destination.display()
        )
    };
    let mut output =
        fs::File::create(destination).map_err(|error| CliError::Config(write_error(error)))?;
    source_file
        .stream(|chunk| output.write_all(chunk).map_err(write_error))
        .map_err(CliError::Config)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(source)
            .map_err(|error| CliError::Config(error.to_string()))?
            .permissions()
            .mode();
        fs::set_permissions(destination, fs::Permissions::from_mode(mode))
            .map_err(|error| CliError::Config(error.to_string()))?;
    }
    copied_files.insert(source.to_path_buf(), destination.to_path_buf());
    Ok(())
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

#[cfg(unix)]
fn protect_snapshot_tree(root: &Path) -> Result<(), CliError> {
    use std::os::unix::fs::PermissionsExt;
    for entry in fs::read_dir(root).map_err(|error| CliError::Config(error.to_string()))? {
        let path = entry
            .map_err(|error| CliError::Config(error.to_string()))?
            .path();
        let metadata =
            fs::symlink_metadata(&path).map_err(|error| CliError::Config(error.to_string()))?;
        if metadata.is_dir() {
            protect_snapshot_tree(&path)?;
            continue;
        }
        if metadata.file_type().is_symlink() {
            continue;
        }
        let mode = metadata.permissions().mode() & !0o222;
        fs::set_permissions(&path, fs::Permissions::from_mode(mode))
            .map_err(|error| CliError::Config(error.to_string()))?;
    }
    fs::set_permissions(root, fs::Permissions::from_mode(0o500))
        .map_err(|error| CliError::Config(error.to_string()))
}

#[cfg(windows)]
fn protect_snapshot_tree(root: &Path) -> Result<(), CliError> {
    for entry in fs::read_dir(root).map_err(|error| CliError::Config(error.to_string()))? {
        let path = entry
            .map_err(|error| CliError::Config(error.to_string()))?
            .path();
        let metadata =
            fs::symlink_metadata(&path).map_err(|error| CliError::Config(error.to_string()))?;
        if metadata.is_dir() {
            protect_snapshot_tree(&path)?;
        } else if !metadata.file_type().is_symlink() {
            let mut permissions = metadata.permissions();
            permissions.set_readonly(true);
            fs::set_permissions(&path, permissions)
                .map_err(|error| CliError::Config(error.to_string()))?;
        }
    }
    Ok(())
}

/// Preserve the installed environment's logical identity when hashing compact Windows snapshots.
fn snapshot_logical_path(relative: &Path) -> PathBuf {
    #[cfg(windows)]
    if let Ok(suffix) = relative.strip_prefix(SNAPSHOT_ENVIRONMENTS_DIR) {
        use base64::Engine;
        let mut components = suffix.components();
        if let Some(name) = components.next().and_then(|part| part.as_os_str().to_str())
            && let Ok(hash) = base64::engine::general_purpose::URL_SAFE_NO_PAD.decode(name)
            && hash.len() == 32
        {
            let name = hash
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>();
            return Path::new(MANAGED_ENVIRONMENTS_DIR)
                .join(name)
                .join(components.as_path());
        }
        return Path::new(MANAGED_ENVIRONMENTS_DIR).join(suffix);
    }
    relative.to_path_buf()
}

fn snapshot_tree_digest(root: &Path, stable_identity: bool) -> Result<String, CliError> {
    let mut files = Vec::new();
    let mut entries = 0_usize;
    collect_snapshot_files(root, root, &mut files, None, &mut entries)?;
    // Stable closure identity uses the persisted environment's logical path,
    // including its sort order, independently of the physical snapshot layout.
    let mut files = files
        .into_iter()
        .map(|physical| {
            let logical = if stable_identity {
                snapshot_logical_path(&physical)
            } else {
                physical.clone()
            };
            (logical, physical)
        })
        .collect::<Vec<_>>();
    files.sort();
    let mut digest = Sha256::new();
    let mut budget = SnapshotBudget::default();
    for (relative, physical) in files {
        if stable_identity {
            let activation_manifest = Path::new("runtime").join("relay-plugin.toml");
            let is_python_environment_content = relative.starts_with(MANAGED_ENVIRONMENTS_DIR)
                && relative.file_name() != Some(std::ffi::OsStr::new(ENVIRONMENT_ATTESTATION_FILE));
            if relative == activation_manifest || is_python_environment_content {
                continue;
            }
        }
        let path = root.join(&physical);
        let metadata = fs::symlink_metadata(&path).map_err(|error| {
            CliError::Config(format!(
                "failed to inspect dynamic plugin activation snapshot entry {}: {error}",
                path.display()
            ))
        })?;
        if metadata.file_type().is_symlink() {
            let target = fs::read_link(&path).map_err(|error| {
                CliError::Config(format!(
                    "failed to read dynamic plugin activation snapshot symlink {}: {error}",
                    path.display()
                ))
            })?;
            let target = target.as_os_str().as_encoded_bytes();
            budget.record(&path, target.len())?;
            update_snapshot_entry_digest(
                &mut digest,
                &relative,
                SnapshotEntryKind::Symlink,
                target,
            );
        } else {
            digest_snapshot_file(
                &mut digest,
                &relative,
                &path,
                "dynamic plugin activation snapshot file",
                &mut budget,
            )?;
        }
    }
    Ok(digest
        .finalize()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect())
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

#[derive(Clone, Copy)]
enum SnapshotEntryKind {
    File = 0,
    Symlink = 1,
}

fn update_snapshot_entry_digest(
    digest: &mut Sha256,
    relative: &Path,
    kind: SnapshotEntryKind,
    payload: &[u8],
) {
    begin_snapshot_entry_digest(digest, relative, kind, payload.len());
    digest.update(payload);
}

fn begin_snapshot_entry_digest(
    digest: &mut Sha256,
    relative: &Path,
    kind: SnapshotEntryKind,
    length: usize,
) {
    let relative = relative.as_os_str().as_encoded_bytes();
    digest.update([kind as u8]);
    digest.update((relative.len() as u64).to_le_bytes());
    digest.update(relative);
    digest.update((length as u64).to_le_bytes());
}

fn digest_snapshot_file(
    digest: &mut Sha256,
    relative: &Path,
    path: &Path,
    description: &str,
    budget: &mut SnapshotBudget,
) -> Result<(), CliError> {
    let file = open_bounded_regular_file(path, description).map_err(CliError::Config)?;
    budget.record(path, file.len())?;
    begin_snapshot_entry_digest(digest, relative, SnapshotEntryKind::File, file.len());
    file.stream(|chunk| {
        digest.update(chunk);
        Ok(())
    })
    .map_err(CliError::Config)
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

fn bounded_runtime_directory_entries(
    directory: &Path,
    remaining_entries: usize,
) -> Result<Vec<fs::DirEntry>, CliError> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(directory).map_err(|error| CliError::Config(error.to_string()))? {
        if entries.len() >= remaining_entries {
            return Err(CliError::Config(format!(
                "dynamic plugin runtime closure exceeds the {MAX_SNAPSHOT_FILES}-entry activation snapshot budget at {}",
                directory.display()
            )));
        }
        entries.push(entry.map_err(|error| CliError::Config(error.to_string()))?);
    }
    Ok(entries)
}

fn collect_snapshot_files(
    root: &Path,
    directory: &Path,
    files: &mut Vec<PathBuf>,
    logical_depth: Option<usize>,
    entries: &mut usize,
) -> Result<(), CliError> {
    if let Some(depth) = logical_depth
        && depth >= MAX_SNAPSHOT_DEPTH
    {
        return Err(CliError::Config(format!(
            "dynamic plugin activation snapshot exceeds the {MAX_SNAPSHOT_DEPTH}-directory traversal depth at {}",
            directory.display()
        )));
    }
    let resets_child_depth = directory == root || directory == root.join(SNAPSHOT_ENVIRONMENTS_DIR);
    for entry in fs::read_dir(directory).map_err(|error| CliError::Config(error.to_string()))? {
        *entries = entries.saturating_add(1);
        if *entries > MAX_SNAPSHOT_FILES {
            return Err(CliError::Config(format!(
                "dynamic plugin activation snapshot exceeds the {MAX_SNAPSHOT_FILES}-entry verification budget at {}",
                directory.display()
            )));
        }
        let path = entry
            .map_err(|error| CliError::Config(error.to_string()))?
            .path();
        let metadata =
            fs::symlink_metadata(&path).map_err(|error| CliError::Config(error.to_string()))?;
        if metadata.is_dir() {
            let child_depth = if resets_child_depth {
                0
            } else {
                logical_depth.unwrap_or(0).saturating_add(1)
            };
            collect_snapshot_files(root, &path, files, Some(child_depth), entries)?;
        } else {
            files.push(
                path.strip_prefix(root)
                    .map_err(|error| CliError::Config(error.to_string()))?
                    .to_path_buf(),
            );
        }
    }
    Ok(())
}

fn make_snapshot_removable(root: &Path) {
    let Ok(entries) = fs::read_dir(root) else {
        return;
    };
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let _ = fs::set_permissions(root, fs::Permissions::from_mode(0o700));
    }
    for entry in entries.flatten() {
        let path = entry.path();
        let Ok(metadata) = fs::symlink_metadata(&path) else {
            continue;
        };
        if metadata.is_dir() {
            make_snapshot_removable(&path);
        } else {
            #[cfg(windows)]
            if !metadata.file_type().is_symlink() {
                let mut permissions = metadata.permissions();
                permissions.set_readonly(false);
                let _ = fs::set_permissions(&path, permissions);
            }
        }
    }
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
        let host_config = resolved
            .dynamic_plugins
            .iter()
            .find(|plugin| plugin.plugin_id == plugin_id)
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
            })?;
        nemo_relay_plugin_host::dynamic::validate_dynamic_plugin_config_schema(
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

fn load_config_schema_for_manifest(
    manifest: &DynamicPluginManifest,
    manifest_ref: &str,
) -> Result<Option<PluginConfigSchema>, CliError> {
    let schema_path = manifest
        .resolve_config_schema_path(manifest_ref)
        .map_err(|error| {
            CliError::Config(format!(
                "dynamic plugin '{}' config schema path could not be resolved from '{}': {error}",
                manifest.plugin.id, manifest_ref
            ))
        })?;
    schema_path
        .map(|path| PluginConfigSchema::load(manifest.plugin.id.trim(), path))
        .transpose()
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
        return Some(format!(
            "- {}: {}",
            entry.record.metadata.id,
            entry.record.status.validation.message.as_deref().unwrap_or(
                "required dynamic plugin is incompatible; remove its old registration, then rebuild and reinstall the plugin"
            )
        ));
    }

    if entry.record.status.validation.policy_satisfied == DynamicPluginCheckState::Invalid {
        return Some(format!(
            "- {}: {}",
            entry.record.metadata.id,
            entry
                .record
                .status
                .last_error
                .as_ref()
                .map(|error| error.message.as_str())
                .unwrap_or("blocked by host policy")
        ));
    }
    if entry.record.status.validation.integrity == DynamicPluginCheckState::Invalid
        || entry.record.status.validation.authenticity == DynamicPluginCheckState::Invalid
    {
        return Some(format!(
            "- {}: {}",
            entry.record.metadata.id,
            entry
                .record
                .status
                .last_error
                .as_ref()
                .map(|error| error.message.as_str())
                .unwrap_or("required dynamic plugin trust verification failed")
        ));
    }
    if entry.record.status.validation.environment == DynamicPluginCheckState::Invalid {
        return Some(format!(
            "- {}: {}",
            entry.record.metadata.id,
            entry
                .record
                .status
                .last_error
                .as_ref()
                .map(|error| error.message.as_str())
                .unwrap_or("required dynamic plugin environment is unavailable")
        ));
    }

    let manifest_ref = entry
        .record
        .source
        .manifest_ref
        .as_deref()
        .map(Path::new)
        .map(Path::to_path_buf);
    if manifest_ref.is_none() {
        return Some(format!(
            "- {}: required dynamic plugin has no manifest_ref in lifecycle state",
            entry.record.metadata.id
        ));
    }

    let manifest_ref = manifest_ref.expect("manifest_ref checked above");
    if !resolved_plugins
        .iter()
        .any(|plugin| plugin.plugin_id == entry.record.metadata.id)
    {
        if !manifest_ref.exists() {
            return Some(format!(
                "- {}: required dynamic plugin manifest is no longer available at {}",
                entry.record.metadata.id,
                manifest_ref.display()
            ));
        }

        if let Err(error) =
            crate::configuration::load_bounded_dynamic_plugin_manifest(&manifest_ref)
        {
            return Some(format!(
                "- {}: required dynamic plugin manifest at {} is unreadable: {}",
                entry.record.metadata.id,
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
