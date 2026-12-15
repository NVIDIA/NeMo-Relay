// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::Command;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use nemo_relay_plugin_host::managed_environment::EnvironmentAttestation;
#[cfg(unix)]
use nemo_relay_plugin_host::managed_environment::MAX_ENVIRONMENT_FILES;
pub(super) use nemo_relay_plugin_host::managed_environment::{
    ENVIRONMENT_ATTESTATION_FILE, MANAGED_ENVIRONMENTS_DIR, environment_python_path,
    managed_environment_name, read_environment_attestation,
};
use {
    nemo_relay_plugin_host::dynamic::DynamicPluginCheckState,
    nemo_relay_plugin_host::dynamic::DynamicPluginManifest,
    nemo_relay_plugin_host::dynamic::DynamicPluginManifestLoad,
    nemo_relay_plugin_host::dynamic::WorkerRuntime,
};

#[cfg(test)]
pub(super) use nemo_relay_plugin_host::managed_environment::MAX_ENVIRONMENT_DEPTH;
#[cfg(test)]
static ENVIRONMENT_TREE_DIGEST_CALLS: AtomicUsize = AtomicUsize::new(0);

pub(super) trait PythonEnvironmentCommandRunner {
    #[cfg(windows)]
    fn windows_long_paths_enabled(&self) -> bool {
        super::windows_long_paths_enabled()
    }

    fn run(&self, program: &OsStr, args: &[OsString]) -> Result<(), String>;
}

pub(super) struct ProcessPythonEnvironmentCommandRunner;

impl PythonEnvironmentCommandRunner for ProcessPythonEnvironmentCommandRunner {
    fn run(&self, program: &OsStr, args: &[OsString]) -> Result<(), String> {
        let status = Command::new(program).args(args).status().map_err(|error| {
            format!("failed to start {}: {error}", Path::new(program).display())
        })?;
        if status.success() {
            Ok(())
        } else {
            Err(format!(
                "{} exited with status {status}",
                Path::new(program).display()
            ))
        }
    }
}

pub(super) fn is_python_worker(manifest: &DynamicPluginManifest) -> bool {
    matches!(
        &manifest.load,
        DynamicPluginManifestLoad::Worker(load)
            if load.runtime == Some(WorkerRuntime::Python)
    )
}

pub(super) use nemo_relay_plugin_host::dynamic::validate_python_entrypoint_artifact;

pub(super) fn provision_python_environment(
    manifest: &DynamicPluginManifest,
    manifest_ref: &str,
    state_path: &Path,
    #[cfg(windows)] verified_install: bool,
    runner: &impl PythonEnvironmentCommandRunner,
) -> Result<Option<PathBuf>, String> {
    if !is_python_worker(manifest) {
        return Ok(None);
    }
    validate_python_entrypoint_artifact(manifest, manifest_ref)?;

    let manifest_root = manifest
        .source
        .as_ref()
        .and_then(|source| source.manifest_root.as_deref())
        .map(str::trim)
        .filter(|root| !root.is_empty())
        .ok_or_else(|| {
            "Python worker plugins added through the CLI must declare source.manifest_root"
                .to_string()
        })?;
    let manifest_path = Path::new(manifest_ref);
    let manifest_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let manifest_root = resolve_relative_path(manifest_dir, manifest_root);
    let manifest_root = manifest_root.canonicalize().map_err(|error| {
        format!(
            "could not resolve Python plugin source.manifest_root {}: {error}",
            manifest_root.display()
        )
    })?;
    if !manifest_root.is_dir() {
        return Err(format!(
            "Python plugin source.manifest_root {} is not a directory",
            manifest_root.display()
        ));
    }

    let environment = managed_environment_path(state_path, &manifest.plugin.id)?;
    remove_directory_if_present(&environment, "reset")?;
    let environment_parent = environment.parent().ok_or_else(|| {
        format!(
            "managed Python environment {} has no parent directory",
            environment.display()
        )
    })?;
    std::fs::create_dir_all(environment_parent).map_err(|error| {
        format!(
            "could not create managed Python environment directory {}: {error}",
            environment_parent.display()
        )
    })?;

    let base_python = configured_python_executable();
    let create_args = vec![
        OsString::from("-m"),
        OsString::from("venv"),
        environment.as_os_str().to_owned(),
    ];
    if let Err(error) = runner.run(&base_python, &create_args) {
        let _ = remove_directory_if_present(&environment, "clean up");
        return Err(format!(
            "failed to create managed Python environment {}: {error}",
            environment.display()
        ));
    }

    let environment_python = environment_python_path(&environment);
    if !environment_python.is_file() {
        let _ = remove_directory_if_present(&environment, "clean up");
        return Err(format!(
            "managed Python environment {} did not create interpreter {}",
            environment.display(),
            environment_python.display()
        ));
    }

    let install = |source: &Path| {
        let args = [
            OsString::from("-m"),
            OsString::from("pip"),
            OsString::from("install"),
            source.as_os_str().to_owned(),
        ];
        runner.run(environment_python.as_os_str(), &args)
    };
    // Local adds can reference a package outside the manifest directory.
    #[cfg(windows)]
    let result = if verified_install && !runner.windows_long_paths_enabled() {
        super::installation::stage_python_build(
            &std::env::temp_dir(),
            manifest_dir,
            &manifest_root,
            install,
        )
    } else {
        install(&manifest_root)
    };
    #[cfg(not(windows))]
    let result = install(&manifest_root);
    if let Err(error) = result {
        let _ = remove_directory_if_present(&environment, "clean up");
        return Err(format!(
            "failed to install Python plugin from {} into {}: {error}",
            manifest_root.display(),
            environment.display()
        ));
    }

    let source_artifact_sha256 = manifest
        .integrity
        .as_ref()
        .and_then(|integrity| integrity.sha256.as_deref())
        .map(str::trim)
        .filter(|digest| !digest.is_empty())
        .ok_or_else(|| {
            "Python worker plugins require integrity.sha256 to bind the installed environment to the trusted source artifact"
                .to_string()
        })?;
    write_environment_attestation(&environment, source_artifact_sha256)?;

    Ok(Some(environment))
}

#[cfg(unix)]
pub(super) fn make_global_environment_readable(environment: &Path) -> Result<(), String> {
    use std::os::unix::fs::PermissionsExt;

    let parent = environment.parent().ok_or_else(|| {
        format!(
            "managed Python environment {} has no parent",
            environment.display()
        )
    })?;
    for directory in [parent, environment] {
        if !std::fs::symlink_metadata(directory)
            .map_err(|error| format!("failed to inspect {}: {error}", directory.display()))?
            .file_type()
            .is_dir()
        {
            return Err(format!(
                "managed Python environment directory {} must not be a symbolic link",
                directory.display()
            ));
        }
    }
    std::fs::set_permissions(parent, std::fs::Permissions::from_mode(0o755))
        .map_err(|error| format!("failed to set permissions on {}: {error}", parent.display()))?;

    let mut pending = vec![environment.to_path_buf()];
    let mut entries = 0_usize;
    while let Some(directory) = pending.pop() {
        std::fs::set_permissions(&directory, std::fs::Permissions::from_mode(0o755)).map_err(
            |error| {
                format!(
                    "failed to set permissions on {}: {error}",
                    directory.display()
                )
            },
        )?;
        for entry in std::fs::read_dir(&directory)
            .map_err(|error| format!("failed to read {}: {error}", directory.display()))?
        {
            let entry = entry.map_err(|error| error.to_string())?;
            entries += 1;
            if entries > MAX_ENVIRONMENT_FILES {
                return Err(format!(
                    "managed Python environment exceeds the {MAX_ENVIRONMENT_FILES}-entry permission budget"
                ));
            }
            let path = entry.path();
            let metadata = std::fs::symlink_metadata(&path)
                .map_err(|error| format!("failed to inspect {}: {error}", path.display()))?;
            if metadata.file_type().is_dir() {
                pending.push(path);
            } else if metadata.file_type().is_file() {
                let mode = if metadata.permissions().mode() & 0o111 != 0 {
                    0o755
                } else {
                    0o644
                };
                std::fs::set_permissions(&path, std::fs::Permissions::from_mode(mode)).map_err(
                    |error| format!("failed to set permissions on {}: {error}", path.display()),
                )?;
            }
        }
    }
    Ok(())
}

#[cfg(not(unix))]
pub(super) fn make_global_environment_readable(_environment: &Path) -> Result<(), String> {
    Ok(())
}

pub(super) fn verify_environment_attestation(
    environment: &Path,
    expected_source_artifact_sha256: &str,
) -> Result<String, String> {
    #[cfg(test)]
    ENVIRONMENT_TREE_DIGEST_CALLS.fetch_add(1, Ordering::Relaxed);
    nemo_relay_plugin_host::managed_environment::verify_environment_attestation(
        environment,
        expected_source_artifact_sha256,
    )
}

pub(super) fn write_environment_attestation(
    environment: &Path,
    source_artifact_sha256: &str,
) -> Result<(), String> {
    crate::configuration::ensure_python_environment_attestation_key(environment)
        .map_err(|error| error.to_string())?;
    let digest = environment_tree_digest(environment)?;
    let path = environment.join(ENVIRONMENT_ATTESTATION_FILE);
    let authentication = crate::configuration::sign_python_environment_attestation_for_environment(
        environment,
        source_artifact_sha256,
        &digest,
    )
    .map_err(|error| error.to_string())?;
    let mut bytes = serde_json::to_vec_pretty(&EnvironmentAttestation {
        version: 1,
        source_artifact_sha256: source_artifact_sha256.trim().to_owned(),
        environment_sha256: digest,
        authentication,
    })
    .map_err(|error| format!("failed to encode {}: {error}", path.display()))?;
    bytes.push(b'\n');
    std::fs::write(&path, bytes)
        .map_err(|error| format!("failed to write {}: {error}", path.display()))
}

pub(super) fn environment_tree_digest(environment: &Path) -> Result<String, String> {
    #[cfg(test)]
    ENVIRONMENT_TREE_DIGEST_CALLS.fetch_add(1, Ordering::Relaxed);
    nemo_relay_plugin_host::managed_environment::digest(environment)
}

#[cfg(test)]
pub(super) fn test_environment_tree_digest_with_entry_limit(
    environment: &Path,
    max_entries: usize,
) -> Result<String, String> {
    nemo_relay_plugin_host::managed_environment::environment_tree_digest(
        environment,
        max_entries,
        crate::filesystem::bounded::MAX_BOUNDED_FILE_BYTES,
    )
}

#[cfg(all(test, unix))]
pub(super) fn test_environment_tree_digest_with_budget(
    environment: &Path,
    max_entries: usize,
    max_bytes: u64,
) -> Result<String, String> {
    nemo_relay_plugin_host::managed_environment::environment_tree_digest(
        environment,
        max_entries,
        max_bytes,
    )
}

#[cfg(test)]
pub(super) fn reset_environment_tree_digest_calls() {
    ENVIRONMENT_TREE_DIGEST_CALLS.store(0, Ordering::Relaxed);
}

#[cfg(test)]
pub(super) fn environment_tree_digest_calls() -> usize {
    ENVIRONMENT_TREE_DIGEST_CALLS.load(Ordering::Relaxed)
}

pub(super) fn remove_managed_environment(
    state_path: &Path,
    plugin_id: &str,
    environment_ref: &str,
) -> Result<(), String> {
    let expected = managed_environment_path(state_path, plugin_id)?;
    let configured = absolute_path(Path::new(environment_ref))?;
    if configured != expected {
        return Err(format!(
            "refusing to delete Python environment {} because the lifecycle-managed path is {}",
            configured.display(),
            expected.display()
        ));
    }
    remove_directory_if_present(&configured, "delete")
}

pub(super) fn remove_managed_environment_for_plugin(
    state_path: &Path,
    plugin_id: &str,
) -> Result<(), String> {
    let expected = managed_environment_path(state_path, plugin_id)?;
    remove_directory_if_present(&expected, "delete")
}

/// Checks the managed location, interpreter, and attestation of an installed Python environment.
pub(super) fn environment_state(
    manifest: &DynamicPluginManifest,
    state_path: &Path,
    environment_ref: Option<&str>,
) -> DynamicPluginCheckState {
    if !is_python_worker(manifest) {
        return DynamicPluginCheckState::Unknown;
    }
    let Some(environment_ref) = environment_ref else {
        return DynamicPluginCheckState::Invalid;
    };
    let Ok(expected) = managed_environment_path(state_path, &manifest.plugin.id) else {
        return DynamicPluginCheckState::Invalid;
    };
    let Ok(configured) = absolute_path(Path::new(environment_ref)) else {
        return DynamicPluginCheckState::Invalid;
    };
    if configured != expected
        || std::fs::metadata(&configured)
            .map(|metadata| !metadata.file_type().is_dir())
            .unwrap_or(true)
        || !environment_python_path(&configured).is_file()
        || manifest
            .integrity
            .as_ref()
            .and_then(|integrity| integrity.sha256.as_deref())
            .is_none_or(|digest| verify_environment_attestation(&configured, digest).is_err())
    {
        return DynamicPluginCheckState::Invalid;
    }
    DynamicPluginCheckState::Valid
}

fn managed_environment_path(state_path: &Path, plugin_id: &str) -> Result<PathBuf, String> {
    let state_path = absolute_path(state_path)?;
    let parent = state_path.parent().ok_or_else(|| {
        format!(
            "dynamic plugin lifecycle state {} has no parent directory",
            state_path.display()
        )
    })?;
    Ok(parent
        .join(MANAGED_ENVIRONMENTS_DIR)
        .join(managed_environment_name(plugin_id)))
}

fn configured_python_executable() -> OsString {
    std::env::var_os("NEMO_RELAY_PYTHON").unwrap_or_else(|| {
        if cfg!(windows) {
            OsString::from("python")
        } else {
            OsString::from("python3")
        }
    })
}

fn resolve_relative_path(base: &Path, value: &str) -> PathBuf {
    let path = PathBuf::from(value);
    if path.is_absolute() {
        path
    } else {
        base.join(path)
    }
}

fn absolute_path(path: &Path) -> Result<PathBuf, String> {
    if path.is_absolute() {
        Ok(path.to_path_buf())
    } else {
        std::env::current_dir()
            .map(|current| current.join(path))
            .map_err(|error| format!("could not resolve {}: {error}", path.display()))
    }
}

/// Removes an owned environment directory or unlinks its alias without traversing the target.
fn remove_directory_if_present(path: &Path, operation: &str) -> Result<(), String> {
    let metadata = match std::fs::symlink_metadata(path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => {
            return Err(format!(
                "could not inspect managed Python environment {} before {operation}: {error}",
                path.display()
            ));
        }
    };
    if metadata.file_type().is_symlink() {
        // Remove only the managed name, including dangling links. Never recurse into its target.
        #[cfg(windows)]
        let result = {
            use std::os::windows::fs::FileTypeExt;
            if metadata.file_type().is_symlink_dir() {
                std::fs::remove_dir(path)
            } else {
                std::fs::remove_file(path)
            }
        };
        #[cfg(not(windows))]
        let result = std::fs::remove_file(path);
        return result.map_err(|error| {
            format!(
                "could not {operation} managed Python environment link {}: {error}",
                path.display()
            )
        });
    }
    if !metadata.file_type().is_dir() {
        return Err(format!(
            "refusing to {operation} managed Python environment {} because it is not a directory",
            path.display()
        ));
    }
    std::fs::remove_dir_all(path).map_err(|error| {
        format!(
            "could not {operation} managed Python environment {}: {error}",
            path.display()
        )
    })
}
