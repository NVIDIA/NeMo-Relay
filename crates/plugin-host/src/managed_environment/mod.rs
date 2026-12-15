// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Check and copy Python worker environments that the CLI installs.

mod attestation;
pub use attestation::*;
pub mod bounded;
pub mod snapshot;

use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

pub const MANAGED_ENVIRONMENTS_DIR: &str = ".dynamic-plugin-environments";
pub const ENVIRONMENT_ATTESTATION_FILE: &str = ".nemo-relay-environment.sha256";
pub const MAX_ENVIRONMENT_FILES: usize = 100_000;
pub const MAX_ENVIRONMENT_DEPTH: usize = 128;

pub fn managed_environment_name(plugin_id: &str) -> String {
    Sha256::digest(plugin_id.trim().as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect()
}

/// Compute the same digest as the CLI. Limit the number of entries and bytes read.
#[doc(hidden)]
pub fn environment_tree_digest(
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
    let file = bounded::open_bounded_regular_file(&source, "managed Python environment file")?;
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

pub fn digest(environment: &Path) -> Result<String, String> {
    environment_tree_digest(
        environment,
        MAX_ENVIRONMENT_FILES,
        bounded::MAX_BOUNDED_FILE_BYTES,
    )
}

/// Authenticate the marker before trusting its digest of the installation.
pub fn verify_environment_attestation(
    environment: &Path,
    expected_source_artifact_sha256: &str,
) -> Result<String, String> {
    let expected = read_environment_attestation(environment, expected_source_artifact_sha256)?;
    let actual = digest(environment)?;
    if actual != expected {
        return Err(format!(
            "managed Python environment {} changed after provisioning",
            environment.display()
        ));
    }
    Ok(actual)
}

/// Check the installed environment without changing it or making a copy.
pub(crate) fn verified_python_environment<'a>(
    manifest: &crate::DynamicPluginManifest,
    environment_ref: Option<&'a str>,
) -> Result<(&'a Path, String), String> {
    let id = manifest.plugin.id.trim();
    let environment = Path::new(environment_ref.ok_or_else(|| {
        format!(
            "Python worker '{id}' requires a CLI-verified package environment for artifact approval"
        )
    })?);
    let source_digest = manifest
        .integrity
        .as_ref()
        .and_then(|value| value.sha256.as_deref())
        .ok_or_else(|| format!("Python worker '{id}' requires integrity.sha256"))?;
    let expected = verify_environment_attestation(environment, source_digest)?;
    if !environment_python_path(environment).is_file() {
        return Err(format!("Python worker '{id}' has no managed interpreter"));
    }
    Ok((environment, expected))
}

pub fn environment_python_path(environment: &Path) -> PathBuf {
    if cfg!(windows) {
        environment.join("Scripts").join("python.exe")
    } else {
        environment.join("bin").join("python")
    }
}

pub(crate) fn matches_registry(config: &Path, plugin_id: &str, environment: &Path) -> bool {
    let Some(managed) = environment.parent() else {
        return false;
    };
    let (Some(profile), Some(registry)) = (managed.parent(), config.parent()) else {
        return false;
    };
    // Check the exact directory entries. A trailing slash or dot would make
    // the OS follow a symlink even when we request symlink metadata.
    let name = managed_environment_name(plugin_id);
    let expected_parent = profile.join(MANAGED_ENVIRONMENTS_DIR);
    let expected = expected_parent.join(name);
    environment.is_absolute()
        && !environment.components().any(|part| part == std::path::Component::ParentDir)
        && environment == expected
        && expected_parent.symlink_metadata().is_ok_and(|meta| meta.is_dir())
        && expected.symlink_metadata().is_ok_and(|meta| meta.is_dir())
        // The profile itself can have aliases such as /tmp on macOS.
        && profile.canonicalize().is_ok_and(|path| {
            registry
                .join(".")
                .canonicalize()
                .is_ok_and(|actual| path == actual)
        })
}
