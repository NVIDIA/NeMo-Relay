// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::ffi::{OsStr, OsString};
use std::path::{Path, PathBuf};
use std::process::Command;
#[cfg(test)]
use std::sync::atomic::{AtomicUsize, Ordering};

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use {
    nemo_relay_plugin_host::dynamic::DynamicPluginCheckState,
    nemo_relay_plugin_host::dynamic::DynamicPluginManifest,
    nemo_relay_plugin_host::dynamic::DynamicPluginManifestLoad,
    nemo_relay_plugin_host::dynamic::WorkerRuntime,
};

pub(super) const MANAGED_ENVIRONMENTS_DIR: &str = ".dynamic-plugin-environments";
pub(super) const ENVIRONMENT_ATTESTATION_FILE: &str = ".nemo-relay-environment.sha256";
const MAX_ENVIRONMENT_FILES: usize = 100_000;
pub(super) const MAX_ENVIRONMENT_DEPTH: usize = 128;
#[cfg(test)]
static ENVIRONMENT_TREE_DIGEST_CALLS: AtomicUsize = AtomicUsize::new(0);

#[derive(Deserialize, Serialize)]
struct EnvironmentAttestation {
    version: u8,
    source_artifact_sha256: String,
    environment_sha256: String,
    authentication: String,
}

pub(super) trait PythonEnvironmentCommandRunner {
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

pub(super) fn validate_python_entrypoint_artifact(
    manifest: &DynamicPluginManifest,
    manifest_ref: &str,
) -> Result<(), String> {
    let DynamicPluginManifestLoad::Worker(load) = &manifest.load else {
        return Ok(());
    };
    if load.runtime != Some(WorkerRuntime::Python) {
        return Ok(());
    }

    let source = manifest.source.as_ref().ok_or_else(|| {
        "Python worker plugins must declare source.manifest_root and source.artifact".to_string()
    })?;
    let manifest_root = source
        .manifest_root
        .as_deref()
        .map(str::trim)
        .filter(|root| !root.is_empty())
        .ok_or_else(|| {
            "Python worker plugins added through the CLI must declare source.manifest_root"
                .to_string()
        })?;
    let artifact = source
        .artifact
        .as_deref()
        .map(str::trim)
        .filter(|artifact| !artifact.is_empty())
        .ok_or_else(|| "Python worker plugins must declare source.artifact".to_string())?;
    let entrypoint = load
        .entrypoint
        .as_deref()
        .map(str::trim)
        .filter(|entrypoint| !entrypoint.is_empty())
        .ok_or_else(|| "Python worker plugins must declare load.entrypoint".to_string())?;
    let (module, callable) = entrypoint.split_once(':').ok_or_else(|| {
        format!(
            "Python worker load.entrypoint '{entrypoint}' must use the unambiguous module:function form"
        )
    })?;
    if callable.is_empty()
        || callable.contains(':')
        || module.is_empty()
        || module
            .split('.')
            .any(|segment| segment.is_empty() || segment.contains(['/', '\\', ':']))
    {
        return Err(format!(
            "Python worker load.entrypoint '{entrypoint}' must use the unambiguous module:function form"
        ));
    }

    let manifest_path = Path::new(manifest_ref);
    let manifest_dir = manifest_path.parent().unwrap_or_else(|| Path::new("."));
    let unresolved_manifest_root = resolve_relative_path(manifest_dir, manifest_root);
    let manifest_root = unresolved_manifest_root.canonicalize().map_err(|error| {
        format!(
            "could not resolve Python plugin source.manifest_root {}: {error}",
            unresolved_manifest_root.display()
        )
    })?;
    let artifact = resolve_relative_path(manifest_dir, artifact)
        .canonicalize()
        .map_err(|error| format!("could not resolve Python source.artifact: {error}"))?;
    let module_path = module
        .split('.')
        .fold(manifest_root.clone(), |path, segment| path.join(segment));
    let module_file = module_path.with_extension("py");
    let package_file = module_path.join("__init__.py");
    let mut candidates = [module_file, package_file]
        .into_iter()
        .filter(|path| path.is_file())
        .map(|path| {
            path.canonicalize().map_err(|error| {
                format!(
                    "could not resolve Python entrypoint module file {}: {error}",
                    path.display()
                )
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    candidates.sort();
    candidates.dedup();
    let [entrypoint_artifact] = candidates.as_slice() else {
        return Err(format!(
            "Python worker load.entrypoint '{entrypoint}' must resolve to exactly one source module under source.manifest_root; expected {} or {}",
            module_path.with_extension("py").display(),
            module_path.join("__init__.py").display()
        ));
    };
    if entrypoint_artifact != &artifact {
        return Err(format!(
            "Python worker load.entrypoint '{entrypoint}' resolves to {}, but integrity-checked source.artifact resolves to {}; the executed entrypoint module must be the integrity-checked artifact",
            entrypoint_artifact.display(),
            artifact.display()
        ));
    }
    Ok(())
}

pub(super) fn provision_python_environment(
    manifest: &DynamicPluginManifest,
    manifest_ref: &str,
    state_path: &Path,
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

    let install_args = vec![
        OsString::from("-m"),
        OsString::from("pip"),
        OsString::from("install"),
        manifest_root.as_os_str().to_owned(),
    ];
    if let Err(error) = runner.run(environment_python.as_os_str(), &install_args) {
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

pub(super) fn read_environment_attestation(
    environment: &Path,
    expected_source_artifact_sha256: &str,
) -> Result<String, String> {
    let attestation_path = environment.join(ENVIRONMENT_ATTESTATION_FILE);
    let raw = std::fs::read_to_string(&attestation_path)
        .map_err(|error| format!("failed to read {}: {error}", attestation_path.display()))?;
    let attestation = serde_json::from_str::<EnvironmentAttestation>(&raw).map_err(|error| {
        format!(
            "managed Python environment attestation {} is invalid: {error}",
            attestation_path.display()
        )
    })?;
    if attestation.version != 1
        || attestation.source_artifact_sha256 != expected_source_artifact_sha256.trim()
        || attestation.environment_sha256.len() != 64
        || !attestation
            .environment_sha256
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(format!(
            "managed Python environment attestation {} does not match the trusted source artifact",
            attestation_path.display()
        ));
    }
    if !crate::configuration::verify_python_environment_attestation_for_environment(
        environment,
        &attestation.source_artifact_sha256,
        &attestation.environment_sha256,
        &attestation.authentication,
    )
    .map_err(|error| error.to_string())?
    {
        return Err(format!(
            "managed Python environment attestation {} failed authentication",
            attestation_path.display()
        ));
    }
    Ok(attestation.environment_sha256)
}

pub(super) fn verify_environment_attestation(
    environment: &Path,
    expected_source_artifact_sha256: &str,
) -> Result<String, String> {
    let expected = read_environment_attestation(environment, expected_source_artifact_sha256)?;
    let actual = environment_tree_digest(environment)?;
    if actual != expected {
        return Err(format!(
            "managed Python environment {} changed after provisioning",
            environment.display()
        ));
    }
    Ok(actual)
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
    environment_tree_digest_with_entry_limit(environment, MAX_ENVIRONMENT_FILES)
}

fn environment_tree_digest_with_entry_limit(
    environment: &Path,
    max_entries: usize,
) -> Result<String, String> {
    environment_tree_digest_with_budget(
        environment,
        max_entries,
        crate::filesystem::bounded::MAX_BOUNDED_FILE_BYTES,
    )
}

fn environment_tree_digest_with_budget(
    environment: &Path,
    max_entries: usize,
    max_bytes: u64,
) -> Result<String, String> {
    let mut digest = EnvironmentDigest::new(max_entries, max_bytes);
    digest_environment_directory(
        environment,
        Path::new(""),
        &mut Vec::new(),
        &mut digest,
        true,
    )?;
    Ok(digest.finalize())
}

struct EnvironmentDigest {
    hasher: Sha256,
    total_bytes: u64,
    entries: usize,
    max_entries: usize,
    max_bytes: u64,
}

impl EnvironmentDigest {
    fn new(max_entries: usize, max_bytes: u64) -> Self {
        Self {
            hasher: Sha256::new(),
            total_bytes: 0,
            entries: 0,
            max_entries,
            max_bytes,
        }
    }

    fn charge_entry(&mut self, directory: &Path) -> Result<(), String> {
        self.entries = self.entries.saturating_add(1);
        if self.entries > self.max_entries {
            return Err(format!(
                "managed Python environment exceeds the {}-entry attestation budget at {}",
                self.max_entries,
                directory.display()
            ));
        }
        Ok(())
    }

    fn charge_bytes(&mut self, bytes: usize) -> Result<(), String> {
        self.total_bytes = self.total_bytes.saturating_add(bytes as u64);
        if self.total_bytes > self.max_bytes {
            return Err(format!(
                "managed Python environment exceeds the {}-byte attestation budget",
                self.max_bytes
            ));
        }
        Ok(())
    }

    fn update(&mut self, entry_type: u8, path: &Path, payload: &[u8]) {
        self.begin_entry(entry_type, path, payload.len());
        self.hasher.update(payload);
    }

    fn begin_entry(&mut self, entry_type: u8, path: &Path, length: usize) {
        let path = raw_path_bytes(path);
        self.hasher.update([entry_type]);
        self.hasher.update((path.len() as u64).to_le_bytes());
        self.hasher.update(&path);
        self.hasher.update((length as u64).to_le_bytes());
    }

    fn finalize(self) -> String {
        self.hasher
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }
}

#[cfg(test)]
pub(super) fn test_environment_tree_digest_with_entry_limit(
    environment: &Path,
    max_entries: usize,
) -> Result<String, String> {
    environment_tree_digest_with_entry_limit(environment, max_entries)
}

#[cfg(all(test, unix))]
pub(super) fn test_environment_tree_digest_with_budget(
    environment: &Path,
    max_entries: usize,
    max_bytes: u64,
) -> Result<String, String> {
    environment_tree_digest_with_budget(environment, max_entries, max_bytes)
}

#[cfg(test)]
pub(super) fn reset_environment_tree_digest_calls() {
    ENVIRONMENT_TREE_DIGEST_CALLS.store(0, Ordering::Relaxed);
}

#[cfg(test)]
pub(super) fn environment_tree_digest_calls() -> usize {
    ENVIRONMENT_TREE_DIGEST_CALLS.load(Ordering::Relaxed)
}

fn digest_environment_directory(
    directory: &Path,
    relative_directory: &Path,
    ancestors: &mut Vec<PathBuf>,
    digest: &mut EnvironmentDigest,
    charge_bytes: bool,
) -> Result<(), String> {
    if ancestors.len() >= MAX_ENVIRONMENT_DEPTH {
        return Err(format!(
            "managed Python environment exceeds the {MAX_ENVIRONMENT_DEPTH}-directory traversal depth at {}",
            directory.display()
        ));
    }
    let canonical_directory = std::fs::canonicalize(directory)
        .map_err(|error| format!("failed to normalize {}: {error}", directory.display()))?;
    if ancestors.contains(&canonical_directory) {
        return Err(format!(
            "managed Python environment contains a directory symlink cycle at {}",
            directory.display()
        ));
    }
    ancestors.push(canonical_directory.clone());
    let mut children = Vec::new();
    for child in std::fs::read_dir(directory)
        .map_err(|error| format!("failed to read {}: {error}", directory.display()))?
    {
        digest.charge_entry(directory)?;
        children.push(
            child.map_err(|error| format!("failed to read {}: {error}", directory.display()))?,
        );
    }
    children.sort_by_key(std::fs::DirEntry::file_name);
    for child in children {
        digest_environment_entry(child, relative_directory, ancestors, digest, charge_bytes)?;
    }
    ancestors.pop();
    Ok(())
}

fn digest_environment_entry(
    child: std::fs::DirEntry,
    relative_directory: &Path,
    ancestors: &mut Vec<PathBuf>,
    digest: &mut EnvironmentDigest,
    charge_bytes: bool,
) -> Result<(), String> {
    let path = child.path();
    let relative = relative_directory.join(child.file_name());
    if environment_entry_is_ignored(&path, &relative) {
        return Ok(());
    }
    let source = resolve_environment_entry(&path)?;
    let metadata = std::fs::metadata(&source)
        .map_err(|error| format!("failed to inspect {}: {error}", source.display()))?;
    if metadata.is_dir() {
        digest.update(b'd', &relative, &[]);
        // Linux venvs expose the same installed tree through `lib` and `lib64 -> lib`.
        // Keep hashing the alias for digest compatibility, but charge its bytes through `lib` only.
        let charge_bytes = charge_bytes && !is_python_lib64_alias(&path, &relative)?;
        return digest_environment_directory(&source, &relative, ancestors, digest, charge_bytes);
    }
    if !metadata.is_file() {
        return Err(format!(
            "managed Python environment entry {} must resolve to a regular file or directory",
            path.display()
        ));
    }
    let file = crate::filesystem::bounded::open_bounded_regular_file(
        &source,
        "managed Python environment file",
    )?;
    if charge_bytes {
        digest.charge_bytes(file.len())?;
    }
    digest.begin_entry(b'f', &relative, file.len());
    file.stream(|chunk| {
        digest.hasher.update(chunk);
        Ok(())
    })?;
    Ok(())
}

fn is_python_lib64_alias(path: &Path, relative: &Path) -> Result<bool, String> {
    if !cfg!(unix)
        || relative != Path::new("lib64")
        || path
            .parent()
            .is_none_or(|root| !root.join("pyvenv.cfg").is_file())
    {
        return Ok(false);
    }
    let metadata = std::fs::symlink_metadata(path)
        .map_err(|error| format!("failed to inspect {}: {error}", path.display()))?;
    if !metadata.file_type().is_symlink() {
        return Ok(false);
    }
    std::fs::read_link(path)
        .map(|target| target == Path::new("lib"))
        .map_err(|error| format!("failed to read Python venv lib64 symlink: {error}"))
}

fn environment_entry_is_ignored(path: &Path, relative: &Path) -> bool {
    relative == Path::new(ENVIRONMENT_ATTESTATION_FILE)
        || path.file_name().and_then(|name| name.to_str()) == Some("__pycache__")
        || path.extension().and_then(|extension| extension.to_str()) == Some("pyc")
}

fn resolve_environment_entry(path: &Path) -> Result<PathBuf, String> {
    let metadata = std::fs::symlink_metadata(path)
        .map_err(|error| format!("failed to inspect {}: {error}", path.display()))?;
    if metadata.file_type().is_symlink() {
        std::fs::canonicalize(path)
            .map_err(|error| format!("failed to resolve {}: {error}", path.display()))
    } else {
        Ok(path.to_path_buf())
    }
}

#[cfg(unix)]
fn raw_path_bytes(path: &Path) -> Vec<u8> {
    use std::os::unix::ffi::OsStrExt;
    path.as_os_str().as_bytes().to_vec()
}

#[cfg(windows)]
fn raw_path_bytes(path: &Path) -> Vec<u8> {
    use std::os::windows::ffi::OsStrExt;
    path.as_os_str()
        .encode_wide()
        .flat_map(u16::to_le_bytes)
        .collect()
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

pub(super) fn environment_python_path(environment: &Path) -> PathBuf {
    if cfg!(windows) {
        environment.join("Scripts").join("python.exe")
    } else {
        environment.join("bin").join("python")
    }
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

pub(super) fn managed_environment_name(plugin_id: &str) -> String {
    Sha256::digest(plugin_id.trim().as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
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
