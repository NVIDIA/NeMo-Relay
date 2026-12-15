// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Create and verify private snapshots for the gateway and embedded hosts.

use super::bounded::{
    MAX_BOUNDED_FILE_BYTES as MAX_BOOTSTRAP_IDENTITY_FILE_BYTES, open_bounded_regular_file,
};
use super::{ENVIRONMENT_ATTESTATION_FILE, MANAGED_ENVIRONMENTS_DIR};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub struct SnapshotError(pub String);

impl std::fmt::Display for SnapshotError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.0)
    }
}
impl std::error::Error for SnapshotError {}

pub const ACTIVATION_SNAPSHOT_DIR_ENV: &str = "NEMO_RELAY_PLUGIN_SNAPSHOT_DIR";
const ACTIVATION_SNAPSHOT_DIRECTORY_PREFIX: &str = "nrs";
// Keep the Windows snapshot layout aligned with the worker host's path validation.
// Persisted managed environments retain their existing directory names.
pub const SNAPSHOT_ENVIRONMENTS_DIR: &str = if cfg!(windows) {
    "e"
} else {
    MANAGED_ENVIRONMENTS_DIR
};

pub fn activation_snapshot_parent() -> PathBuf {
    std::env::var_os(ACTIVATION_SNAPSHOT_DIR_ENV)
        .filter(|path| !path.is_empty())
        .map(PathBuf::from)
        .unwrap_or_else(std::env::temp_dir)
}

pub fn activation_snapshot_root() -> Result<PathBuf, SnapshotError> {
    let parent = activation_snapshot_parent();
    fs::create_dir_all(&parent).map_err(|error| {
        SnapshotError(format!(
            "failed to create dynamic plugin activation snapshot parent {}: {error}",
            parent.display()
        ))
    })?;
    Ok(activation_snapshot_path(&parent, uuid::Uuid::now_v7()))
}

pub fn activation_snapshot_path(parent: &Path, snapshot_id: uuid::Uuid) -> PathBuf {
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

/// Keep read-only preflight and activation on the same environment layout.
pub fn snapshot_python_environment_path(
    root: &Path,
    environment: &Path,
    expected_plugin_id: &str,
) -> Result<PathBuf, SnapshotError> {
    let environment_name = environment.file_name().ok_or_else(|| {
        SnapshotError(format!(
            "managed Python environment {} has no lifecycle environment name",
            environment.display()
        ))
    })?;
    #[cfg(windows)]
    {
        let expected_name = super::managed_environment_name(expected_plugin_id);
        if environment_name != std::ffi::OsStr::new(&expected_name)
            || environment.parent().and_then(Path::file_name)
                != Some(std::ffi::OsStr::new(MANAGED_ENVIRONMENTS_DIR))
        {
            return Err(SnapshotError(format!(
                "Python worker environment '{}' is not the lifecycle-managed path for plugin '{expected_plugin_id}'",
                environment.display()
            )));
        }
        Ok(root.join(SNAPSHOT_ENVIRONMENTS_DIR))
    }
    #[cfg(not(windows))]
    {
        let _ = expected_plugin_id;
        Ok(root.join(SNAPSHOT_ENVIRONMENTS_DIR).join(environment_name))
    }
}

pub const MAX_SNAPSHOT_FILES: usize = 100_000;
pub const MAX_SNAPSHOT_DEPTH: usize = 128;

#[derive(Default)]
pub struct SnapshotBudget {
    pub entries: usize,
    pub bytes: u64,
}

impl SnapshotBudget {
    pub fn record(&mut self, path: &Path, bytes: usize) -> Result<(), SnapshotError> {
        self.record_entries(path, 1)?;
        self.record_bytes(path, bytes)
    }

    pub fn record_entries(&mut self, path: &Path, count: usize) -> Result<(), SnapshotError> {
        self.entries = self.entries.saturating_add(count);
        if self.entries > MAX_SNAPSHOT_FILES {
            return Err(SnapshotError(format!(
                "dynamic plugin runtime closure exceeds the {MAX_SNAPSHOT_FILES}-entry activation snapshot budget at {}",
                path.display()
            )));
        }
        Ok(())
    }

    pub fn record_bytes(&mut self, path: &Path, bytes: usize) -> Result<(), SnapshotError> {
        self.bytes = self.bytes.saturating_add(bytes as u64);
        if self.bytes > MAX_BOOTSTRAP_IDENTITY_FILE_BYTES {
            return Err(SnapshotError(format!(
                "dynamic plugin runtime closure exceeds the {MAX_BOOTSTRAP_IDENTITY_FILE_BYTES}-byte activation snapshot budget at {}",
                path.display()
            )));
        }
        Ok(())
    }

    pub fn record_directory(&mut self, path: &Path) -> Result<(), SnapshotError> {
        self.record_entries(path, 1)
    }
}

pub fn copy_snapshot_directory(
    source: &Path,
    destination: &Path,
    copied_files: &mut HashMap<PathBuf, PathBuf>,
    budget: &mut SnapshotBudget,
    skip_python_cache: bool,
    ancestors: &mut Vec<PathBuf>,
) -> Result<(), SnapshotError> {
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

pub fn copy_snapshot_directory_contents(
    source: &Path,
    destination: &Path,
    copied_files: &mut HashMap<PathBuf, PathBuf>,
    budget: &mut SnapshotBudget,
    skip_python_cache: bool,
    ancestors: &mut Vec<PathBuf>,
) -> Result<(), SnapshotError> {
    if ancestors.len() >= MAX_SNAPSHOT_DEPTH {
        return Err(SnapshotError(format!(
            "dynamic plugin runtime closure exceeds the {MAX_SNAPSHOT_DEPTH}-directory traversal depth at {}",
            source.display()
        )));
    }
    let canonical = fs::canonicalize(source).map_err(|error| {
        SnapshotError(format!(
            "failed to normalize dynamic plugin runtime directory {}: {error}",
            source.display()
        ))
    })?;
    if destination.starts_with(&canonical) {
        return Err(SnapshotError(format!(
            "dynamic plugin activation snapshot directory {} must not be inside a directory copied into the activation snapshot {}",
            destination.display(),
            canonical.display()
        )));
    }
    if ancestors.contains(&canonical) {
        return Err(SnapshotError(format!(
            "dynamic plugin runtime closure contains a directory symlink cycle at {}",
            source.display()
        )));
    }
    ancestors.push(canonical.clone());
    fs::create_dir_all(destination).map_err(|error| {
        SnapshotError(format!(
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
) -> Result<(), SnapshotError> {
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
        fs::symlink_metadata(&source_path).map_err(|error| SnapshotError(error.to_string()))?;
    let resolved = resolve_snapshot_entry(&source_path, &metadata)?;
    let resolved_metadata =
        fs::metadata(&resolved).map_err(|error| SnapshotError(error.to_string()))?;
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
        return Err(SnapshotError(format!(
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
pub fn windows_long_paths_enabled() -> bool {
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
pub fn validate_windows_python_snapshot_path(path: &Path) -> Result<(), SnapshotError> {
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
        return Err(SnapshotError(format!(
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
) -> Result<bool, SnapshotError> {
    if !metadata.file_type().is_symlink()
        || source.file_name() != Some(std::ffi::OsStr::new("lib64"))
        || source
            .parent()
            .is_none_or(|root| !root.join("pyvenv.cfg").is_file())
    {
        return Ok(false);
    }
    let target = fs::read_link(source).map_err(|error| {
        SnapshotError(format!(
            "failed to read Python venv lib64 symlink {}: {error}",
            source.display()
        ))
    })?;
    if target != Path::new("lib") {
        return Ok(false);
    }
    std::os::unix::fs::symlink(&target, destination).map_err(|error| {
        SnapshotError(format!(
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
) -> Result<bool, SnapshotError> {
    Ok(false)
}

pub fn resolve_snapshot_entry(
    path: &Path,
    metadata: &fs::Metadata,
) -> Result<PathBuf, SnapshotError> {
    if metadata.file_type().is_symlink() {
        fs::canonicalize(path).map_err(|error| {
            SnapshotError(format!(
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
) -> Result<bool, SnapshotError> {
    if !metadata.file_type().is_symlink() || !is_python_venv_launcher(source) {
        return Ok(false);
    }
    let target = fs::read_link(source).map_err(|error| {
        SnapshotError(format!(
            "failed to read Python venv launcher symlink {}: {error}",
            source.display()
        ))
    })?;
    if let Some(parent) = destination.parent() {
        fs::create_dir_all(parent).map_err(|error| SnapshotError(error.to_string()))?;
    }
    std::os::unix::fs::symlink(&target, destination).map_err(|error| {
        SnapshotError(format!(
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
) -> Result<bool, SnapshotError> {
    Ok(false)
}

#[cfg(unix)]
pub fn is_python_venv_launcher(path: &Path) -> bool {
    let Some(parent) = path.parent() else {
        return false;
    };
    parent.file_name() == Some(std::ffi::OsStr::new("bin"))
        && path
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| name == "python" || name.starts_with("python3"))
}

pub fn copy_snapshot_regular_file(
    source: &Path,
    destination: &Path,
    copied_files: &mut HashMap<PathBuf, PathBuf>,
    budget: &mut SnapshotBudget,
    description: &str,
) -> Result<(), SnapshotError> {
    let description = format!("dynamic plugin {description}");
    let source_file = open_bounded_regular_file(source, &description).map_err(SnapshotError)?;
    budget.record_bytes(source, source_file.len())?;
    let write_error = |error| {
        format!(
            "failed to write dynamic plugin snapshot file {}: {error}",
            destination.display()
        )
    };
    let mut output =
        fs::File::create(destination).map_err(|error| SnapshotError(write_error(error)))?;
    source_file
        .stream(|chunk| output.write_all(chunk).map_err(write_error))
        .map_err(SnapshotError)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(source)
            .map_err(|error| SnapshotError(error.to_string()))?
            .permissions()
            .mode();
        fs::set_permissions(destination, fs::Permissions::from_mode(mode))
            .map_err(|error| SnapshotError(error.to_string()))?;
    }
    copied_files.insert(source.to_path_buf(), destination.to_path_buf());
    Ok(())
}

#[cfg(unix)]
pub fn protect_snapshot_tree(root: &Path) -> Result<(), SnapshotError> {
    use std::os::unix::fs::PermissionsExt;
    for entry in fs::read_dir(root).map_err(|error| SnapshotError(error.to_string()))? {
        let path = entry
            .map_err(|error| SnapshotError(error.to_string()))?
            .path();
        let metadata =
            fs::symlink_metadata(&path).map_err(|error| SnapshotError(error.to_string()))?;
        if metadata.is_dir() {
            protect_snapshot_tree(&path)?;
            continue;
        }
        if metadata.file_type().is_symlink() {
            continue;
        }
        let mode = metadata.permissions().mode() & !0o222;
        fs::set_permissions(&path, fs::Permissions::from_mode(mode))
            .map_err(|error| SnapshotError(error.to_string()))?;
    }
    fs::set_permissions(root, fs::Permissions::from_mode(0o500))
        .map_err(|error| SnapshotError(error.to_string()))
}

#[cfg(windows)]
pub fn protect_snapshot_tree(root: &Path) -> Result<(), SnapshotError> {
    for entry in fs::read_dir(root).map_err(|error| SnapshotError(error.to_string()))? {
        let path = entry
            .map_err(|error| SnapshotError(error.to_string()))?
            .path();
        let metadata =
            fs::symlink_metadata(&path).map_err(|error| SnapshotError(error.to_string()))?;
        if metadata.is_dir() {
            protect_snapshot_tree(&path)?;
        } else if !metadata.file_type().is_symlink() {
            let mut permissions = metadata.permissions();
            permissions.set_readonly(true);
            fs::set_permissions(&path, permissions)
                .map_err(|error| SnapshotError(error.to_string()))?;
        }
    }
    Ok(())
}

pub fn snapshot_tree_digest(
    root: &Path,
    stable_plugin_id: Option<&str>,
) -> Result<String, SnapshotError> {
    #[cfg(windows)]
    let logical_environment = stable_plugin_id
        .map(|id| Path::new(MANAGED_ENVIRONMENTS_DIR).join(super::managed_environment_name(id)));
    let mut files = Vec::new();
    let mut entries = 0_usize;
    collect_snapshot_files(root, root, &mut files, None, &mut entries)?;
    // Stable closure identity uses the persisted environment's logical path,
    // including its sort order, independently of the physical snapshot layout.
    let mut files = files
        .into_iter()
        .map(|physical| {
            #[cfg(windows)]
            if let Some(logical_environment) = &logical_environment
                && let Ok(relative) = physical.strip_prefix(SNAPSHOT_ENVIRONMENTS_DIR)
            {
                return (logical_environment.join(relative), physical);
            }
            (physical.clone(), physical)
        })
        .collect::<Vec<_>>();
    files.sort();
    let mut digest = Sha256::new();
    let mut budget = SnapshotBudget::default();
    for (relative, physical) in files {
        if stable_plugin_id.is_some() {
            let activation_manifest = Path::new("runtime").join("relay-plugin.toml");
            let is_python_environment_content = relative.starts_with(MANAGED_ENVIRONMENTS_DIR)
                && relative.file_name() != Some(std::ffi::OsStr::new(ENVIRONMENT_ATTESTATION_FILE));
            if relative == activation_manifest || is_python_environment_content {
                continue;
            }
        }
        let path = root.join(&physical);
        let metadata = fs::symlink_metadata(&path).map_err(|error| {
            SnapshotError(format!(
                "failed to inspect dynamic plugin activation snapshot entry {}: {error}",
                path.display()
            ))
        })?;
        if metadata.file_type().is_symlink() {
            let target = fs::read_link(&path).map_err(|error| {
                SnapshotError(format!(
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

#[derive(Clone, Copy)]
pub enum SnapshotEntryKind {
    File = 0,
    Symlink = 1,
}

pub fn update_snapshot_entry_digest(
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

pub fn digest_snapshot_file(
    digest: &mut Sha256,
    relative: &Path,
    path: &Path,
    description: &str,
    budget: &mut SnapshotBudget,
) -> Result<(), SnapshotError> {
    let file = open_bounded_regular_file(path, description).map_err(SnapshotError)?;
    budget.record(path, file.len())?;
    begin_snapshot_entry_digest(digest, relative, SnapshotEntryKind::File, file.len());
    file.stream(|chunk| {
        digest.update(chunk);
        Ok(())
    })
    .map_err(SnapshotError)
}

pub fn bounded_runtime_directory_entries(
    directory: &Path,
    remaining_entries: usize,
) -> Result<Vec<fs::DirEntry>, SnapshotError> {
    let mut entries = Vec::new();
    for entry in fs::read_dir(directory).map_err(|error| SnapshotError(error.to_string()))? {
        if entries.len() >= remaining_entries {
            return Err(SnapshotError(format!(
                "dynamic plugin runtime closure exceeds the {MAX_SNAPSHOT_FILES}-entry activation snapshot budget at {}",
                directory.display()
            )));
        }
        entries.push(entry.map_err(|error| SnapshotError(error.to_string()))?);
    }
    Ok(entries)
}

pub fn collect_snapshot_files(
    root: &Path,
    directory: &Path,
    files: &mut Vec<PathBuf>,
    logical_depth: Option<usize>,
    entries: &mut usize,
) -> Result<(), SnapshotError> {
    if let Some(depth) = logical_depth
        && depth >= MAX_SNAPSHOT_DEPTH
    {
        return Err(SnapshotError(format!(
            "dynamic plugin activation snapshot exceeds the {MAX_SNAPSHOT_DEPTH}-directory traversal depth at {}",
            directory.display()
        )));
    }
    let resets_child_depth =
        directory == root || (!cfg!(windows) && directory == root.join(SNAPSHOT_ENVIRONMENTS_DIR));
    for entry in fs::read_dir(directory).map_err(|error| SnapshotError(error.to_string()))? {
        *entries = entries.saturating_add(1);
        if *entries > MAX_SNAPSHOT_FILES {
            return Err(SnapshotError(format!(
                "dynamic plugin activation snapshot exceeds the {MAX_SNAPSHOT_FILES}-entry verification budget at {}",
                directory.display()
            )));
        }
        let path = entry
            .map_err(|error| SnapshotError(error.to_string()))?
            .path();
        let metadata =
            fs::symlink_metadata(&path).map_err(|error| SnapshotError(error.to_string()))?;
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
                    .map_err(|error| SnapshotError(error.to_string()))?
                    .to_path_buf(),
            );
        }
    }
    Ok(())
}

pub fn make_snapshot_removable(root: &Path) {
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

/// Keep the snapshot until the last worker releases it.
#[derive(Debug)]
pub struct SnapshotRootGuard {
    root: PathBuf,
    #[cfg(windows)]
    directory: Option<fs::File>,
}

impl PartialEq for SnapshotRootGuard {
    fn eq(&self, other: &Self) -> bool {
        self.root == other.root
    }
}

impl Eq for SnapshotRootGuard {}

impl Drop for SnapshotRootGuard {
    fn drop(&mut self) {
        make_snapshot_removable(&self.root);
        #[cfg(windows)]
        drop(self.directory.take());
        let _ = fs::remove_dir_all(&self.root);
    }
}

impl SnapshotRootGuard {
    pub fn path(&self) -> &Path {
        &self.root
    }
}

pub fn create_snapshot_root() -> Result<SnapshotRootGuard, SnapshotError> {
    let root = activation_snapshot_root()?;
    let create_error = |error| {
        SnapshotError(format!(
            "failed to create dynamic plugin activation snapshot {}: {error}",
            root.display()
        ))
    };
    #[cfg(windows)]
    let directory =
        crate::windows_security::create_snapshot_directory(&root).map_err(create_error)?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::DirBuilderExt;
        fs::DirBuilder::new()
            .mode(0o700)
            .create(&root)
            .map_err(create_error)?;
    }
    #[cfg(not(any(unix, windows)))]
    fs::create_dir(&root).map_err(create_error)?;
    let mut root_guard = SnapshotRootGuard {
        root,
        #[cfg(windows)]
        directory: Some(directory),
    };
    root_guard.root = fs::canonicalize(root_guard.path()).map_err(|error| {
        SnapshotError(format!(
            "failed to normalize dynamic plugin activation snapshot {}: {error}",
            root_guard.path().display()
        ))
    })?;
    // Restore any owner permissions removed by a restrictive umask.
    #[cfg(unix)]
    fs::set_permissions(root_guard.path(), {
        use std::os::unix::fs::PermissionsExt;
        fs::Permissions::from_mode(0o700)
    })
    .map_err(|error| {
        SnapshotError(format!(
            "failed to protect dynamic plugin activation snapshot {}: {error}",
            root_guard.path().display()
        ))
    })?;

    Ok(root_guard)
}

/// Copy the environment and check the copy against the verified digest.
pub fn copy_verified_environment(
    root: &Path,
    environment: &Path,
    plugin_id: &str,
    expected_digest: &str,
    copied_files: &mut HashMap<PathBuf, PathBuf>,
    budget: &mut SnapshotBudget,
) -> Result<PathBuf, SnapshotError> {
    let destination = snapshot_python_environment_path(root, environment, plugin_id)?;
    copy_snapshot_directory(
        environment,
        &destination,
        copied_files,
        budget,
        true,
        &mut Vec::new(),
    )?;
    if super::digest(&destination).map_err(SnapshotError)? != expected_digest {
        return Err(SnapshotError(format!(
            "managed Python environment snapshot {} changed during copying",
            destination.display()
        )));
    }
    Ok(destination)
}

/// The supervisor keeps this copy across worker restarts.
#[derive(Debug)]
pub(crate) struct PythonSnapshot {
    root: SnapshotRootGuard,
    pub(crate) environment: PathBuf,
    verification_digest: String,
}

impl PythonSnapshot {
    pub(crate) fn capture(
        manifest: &crate::DynamicPluginManifest,
        environment_ref: Option<&str>,
    ) -> Result<Self, SnapshotError> {
        let id = manifest.plugin.id.trim();
        let (environment, expected) =
            super::verified_python_environment(manifest, environment_ref).map_err(SnapshotError)?;
        let root = create_snapshot_root()?;
        let environment = copy_verified_environment(
            root.path(),
            environment,
            id,
            &expected,
            &mut HashMap::new(),
            &mut SnapshotBudget::default(),
        )?;
        if !super::environment_python_path(&environment).is_file() {
            return Err(SnapshotError(format!(
                "Python worker '{id}' has no managed interpreter"
            )));
        }
        // Never add the mutable source directory to the worker's import path.
        let runtime = root.path().join("runtime");
        fs::create_dir(&runtime).map_err(|error| SnapshotError(error.to_string()))?;
        let encoded =
            toml::to_string(manifest).map_err(|error| SnapshotError(error.to_string()))?;
        fs::write(runtime.join("relay-plugin.toml"), encoded)
            .map_err(|error| SnapshotError(error.to_string()))?;
        protect_snapshot_tree(root.path())?;
        let verification_digest = snapshot_tree_digest(root.path(), None)?;
        Ok(Self {
            root,
            environment,
            verification_digest,
        })
    }

    pub(crate) fn manifest_path(&self) -> PathBuf {
        self.root.path().join("runtime/relay-plugin.toml")
    }

    pub(crate) fn verify_current(&self) -> crate::Result<()> {
        verify_snapshot(self.root.path(), &self.verification_digest)
            .map_err(|error| crate::PluginError::InvalidConfig(error.0))
    }
}

pub fn verify_snapshot(root: &Path, expected: &str) -> Result<(), SnapshotError> {
    if snapshot_tree_digest(root, None)? == expected {
        Ok(())
    } else {
        Err(SnapshotError(format!(
            "dynamic plugin activation snapshot {} changed before code load",
            root.display()
        )))
    }
}
