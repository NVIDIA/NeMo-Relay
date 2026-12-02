// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Read-only checks for the CLI-owned activation snapshot layout.

use super::*;

pub(crate) fn activation_path_failures(
    explicit_plugin_config: Option<&PathBuf>,
    resolved: &ResolvedConfig,
) -> Result<Vec<(String, String)>, CliError> {
    #[cfg(windows)]
    if !windows_long_paths_enabled() && !resolved.dynamic_plugins.is_empty() {
        let scopes = load_and_hydrate_scopes(explicit_plugin_config, resolved)?;
        let mut failures = Vec::new();
        for plugin in &resolved.dynamic_plugins {
            let Some(entry) =
                find_effective_record_by_id(&scopes, Some(resolved), &plugin.plugin_id)?
            else {
                continue;
            };
            if !entry.record.spec.enabled {
                continue;
            }
            let id = &entry.record.metadata.id;
            let manifest_ref = manifest_ref_from_record(&entry.record)?;
            let (manifest, _) = DynamicPluginManifest::load_from_path(&manifest_ref)
                .map_err(|error| CliError::Config(error.to_string()))?;
            if let Err(error) = validate_python_snapshot_paths(
                &manifest,
                entry.record.source.environment_ref.as_deref(),
            ) {
                failures.push((id.clone(), error.to_string()));
            }
        }
        return Ok(failures);
    }
    let _ = (explicit_plugin_config, resolved);
    Ok(Vec::new())
}

pub(super) fn validate_python_snapshot_paths(
    manifest: &DynamicPluginManifest,
    environment_ref: Option<&str>,
) -> Result<(), CliError> {
    #[cfg(windows)]
    if environment::is_python_worker(manifest) && !windows_long_paths_enabled() {
        // An unprovisioned plugin has no dependency tree to project. Its environment
        // readiness is reported by the existing lifecycle validation.
        if let Some(environment) = environment_ref {
            let root = projected_snapshot_root(&activation_snapshot_parent())?;
            let environment = Path::new(environment);
            let name = environment.file_name().ok_or_else(|| {
                CliError::Config("managed Python environment has no directory name".into())
            })?;
            validate_python_environment_paths(
                environment,
                &root.join(MANAGED_ENVIRONMENTS_DIR).join(name),
                &mut SnapshotBudget::default(),
                &mut Vec::new(),
            )?;
        }
    }
    let _ = (manifest, environment_ref);
    Ok(())
}

#[cfg(windows)]
fn projected_snapshot_root(parent: &Path) -> Result<PathBuf, CliError> {
    let absolute =
        std::path::absolute(parent).map_err(|error| CliError::Config(error.to_string()))?;
    // Resolve existing junctions just as activation's canonicalize does, without
    // creating a configured parent that does not exist yet.
    let ancestor = absolute
        .ancestors()
        .find(|path| path.exists())
        .ok_or_else(|| {
            CliError::Config(format!(
                "snapshot parent {} has no existing ancestor",
                parent.display()
            ))
        })?;
    let normalized =
        fs::canonicalize(ancestor).map_err(|error| CliError::Config(error.to_string()))?;
    Ok(normalized
        .join(absolute.strip_prefix(ancestor).expect("ancestor prefix"))
        .join(format!(
            "{ACTIVATION_SNAPSHOT_DIRECTORY_PREFIX}-{}",
            "0".repeat(32)
        )))
}

#[cfg(windows)]
pub(super) fn validate_python_environment_paths(
    source: &Path,
    destination: &Path,
    budget: &mut SnapshotBudget,
    ancestors: &mut Vec<PathBuf>,
) -> Result<(), CliError> {
    if ancestors.len() >= MAX_SNAPSHOT_DEPTH {
        return Err(CliError::Config(
            "Python environment exceeds activation snapshot traversal depth".into(),
        ));
    }
    let canonical =
        fs::canonicalize(source).map_err(|error| CliError::Config(error.to_string()))?;
    if ancestors.contains(&canonical) {
        return Err(CliError::Config(
            "Python environment contains a directory symlink cycle".into(),
        ));
    }
    ancestors.push(canonical.clone());
    let mut entries = bounded_runtime_directory_entries(
        &canonical,
        MAX_SNAPSHOT_FILES.saturating_sub(budget.entries),
    )?;
    budget.record_entries(source, entries.len())?;
    entries.sort_by_key(fs::DirEntry::file_name);
    for entry in entries {
        let path = entry.path();
        if entry.file_name() == "__pycache__"
            || path.extension().and_then(|value| value.to_str()) == Some("pyc")
        {
            continue;
        }
        let projected = destination.join(entry.file_name());
        validate_windows_python_snapshot_path(&projected)?;
        let metadata =
            fs::symlink_metadata(&path).map_err(|error| CliError::Config(error.to_string()))?;
        let resolved = resolve_snapshot_entry(&path, &metadata)?;
        if resolved.is_dir() {
            validate_python_environment_paths(&resolved, &projected, budget, ancestors)?;
        }
    }
    ancestors.pop();
    Ok(())
}
