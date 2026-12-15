// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Atomic replacement and private-file permission handling.

use std::fs::{self, File, OpenOptions, Permissions};
use std::io::{self, Write};
use std::path::Path;
#[cfg(test)]
use std::path::PathBuf;

#[cfg(windows)]
pub(super) use nemo_relay_plugin_host::windows_security::create_private_windows_dir;
#[cfg(windows)]
pub(crate) use nemo_relay_plugin_host::windows_security::{
    read_windows_dacl, windows_path_is_private, windows_wide,
};
#[cfg(windows)]
use nemo_relay_plugin_host::windows_security::{
    windows_handle_is_private, windows_path_owned_by_current_user, with_current_windows_user_sid,
    with_private_windows_descriptor,
};

/// Atomically replace `path` with `bytes`, creating its parent directory when needed.
pub(crate) fn atomic_write(path: &Path, bytes: &[u8]) -> Result<(), String> {
    let permissions = fs::metadata(path)
        .ok()
        .filter(|metadata| metadata.is_file())
        .map(|metadata| metadata.permissions());
    atomic_write_with_permissions(path, bytes, permissions.as_ref())
}

/// Atomically replace a secret-bearing file with owner-only access.
///
/// The restriction is applied to the temporary file at creation, before its name is visible to
/// another process. This avoids both a permissive umask on Unix and inherited broad directory
/// access-control entries on Windows.
pub(crate) fn atomic_write_private(path: &Path, bytes: &[u8]) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        atomic_write_impl(
            path,
            bytes,
            Some(&Permissions::from_mode(0o600)),
            AtomicWritePrivacy::Private,
            None,
            None,
        )
    }
    #[cfg(windows)]
    {
        atomic_write_impl(path, bytes, None, AtomicWritePrivacy::Private, None, None)
    }
    #[cfg(not(any(unix, windows)))]
    {
        atomic_write_impl(path, bytes, None, AtomicWritePrivacy::Standard, None, None)
    }
}

/// Atomically replace a system configuration file with owner-writable, world-readable access.
pub(crate) fn atomic_write_system_readable(path: &Path, bytes: &[u8]) -> Result<(), String> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;

        atomic_write_impl(
            path,
            bytes,
            Some(&Permissions::from_mode(0o644)),
            AtomicWritePrivacy::Standard,
            None,
            None,
        )
    }
    #[cfg(not(unix))]
    {
        atomic_write(path, bytes)
    }
}

/// Atomically replace `path` while applying `permissions` before the new bytes become visible.
pub(crate) fn atomic_write_with_permissions(
    path: &Path,
    bytes: &[u8],
    permissions: Option<&Permissions>,
) -> Result<(), String> {
    atomic_write_impl(
        path,
        bytes,
        permissions,
        AtomicWritePrivacy::Standard,
        None,
        None,
    )
}

/// Atomically restore bytes with an exact Windows discretionary access-control descriptor.
#[cfg(windows)]
pub(crate) fn atomic_write_with_windows_dacl(
    path: &Path,
    bytes: &[u8],
    dacl: &[u8],
) -> Result<(), String> {
    atomic_write_impl(
        path,
        bytes,
        None,
        AtomicWritePrivacy::Standard,
        Some(dacl),
        None,
    )
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum AtomicWritePrivacy {
    Standard,
    Private,
}

/// Check the original contents after staging the replacement, immediately before rename.
pub(crate) fn atomic_write_if_unchanged(
    path: &Path,
    original: &[u8],
    bytes: &[u8],
) -> Result<(), String> {
    let permissions = fs::metadata(path)
        .map_err(|error| format!("failed to inspect {}: {error}", path.display()))?
        .permissions();
    atomic_write_impl(
        path,
        bytes,
        Some(&permissions),
        AtomicWritePrivacy::Standard,
        None,
        Some(original),
    )
}

fn atomic_write_impl(
    path: &Path,
    bytes: &[u8],
    permissions: Option<&Permissions>,
    privacy: AtomicWritePrivacy,
    windows_dacl: Option<&[u8]>,
    original: Option<&[u8]>,
) -> Result<(), String> {
    #[cfg(test)]
    if take_injected_atomic_write_failure(path) {
        return Err(format!(
            "failed to write {}: injected test failure",
            path.display()
        ));
    }
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)
            .map_err(|error| format!("failed to create {}: {error}", parent.display()))?;
    }
    let file_name = path
        .file_name()
        .and_then(|value| value.to_str())
        .unwrap_or("nemo-relay");
    let tmp = path.with_file_name(format!(".{file_name}.{}.tmp", uuid::Uuid::now_v7()));
    let result = (|| {
        let mut file = open_atomic_temp(&tmp, path, permissions, privacy, windows_dacl)
            .map_err(|error| format!("failed to create {}: {error}", tmp.display()))?;
        file.write_all(bytes)
            .map_err(|error| format!("failed to write {}: {error}", tmp.display()))?;
        file.sync_all()
            .map_err(|error| format!("failed to sync {}: {error}", tmp.display()))?;
        if let Some(permissions) = permissions {
            fs::set_permissions(&tmp, permissions.clone()).map_err(|error| {
                format!("failed to set permissions on {}: {error}", tmp.display())
            })?;
        }
        drop(file);
        if let Some(original) = original
            && fs::read(path)
                .map_err(|error| format!("failed to recheck {}: {error}", path.display()))?
                != original
        {
            return Err(format!("{} changed during cleanup", path.display()));
        }
        replace_file(&tmp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&tmp);
    }
    result
}

#[cfg(unix)]
fn open_atomic_temp(
    tmp: &Path,
    _target: &Path,
    permissions: Option<&Permissions>,
    _privacy: AtomicWritePrivacy,
    _windows_dacl: Option<&[u8]>,
) -> io::Result<File> {
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

    let mut options = OpenOptions::new();
    options.create_new(true).write(true);
    if let Some(permissions) = permissions {
        options.mode(permissions.mode() & 0o7777);
    }
    options.open(tmp)
}

#[cfg(windows)]
fn open_atomic_temp(
    tmp: &Path,
    target: &Path,
    _permissions: Option<&Permissions>,
    privacy: AtomicWritePrivacy,
    windows_dacl: Option<&[u8]>,
) -> io::Result<File> {
    if let Some(descriptor) = windows_dacl {
        return create_windows_file(tmp, descriptor.as_ptr().cast_mut().cast());
    }
    if privacy == AtomicWritePrivacy::Private {
        return create_private_windows_file(tmp);
    }
    if target.exists() {
        let mut descriptor = read_windows_dacl(target)?;
        return create_windows_file(tmp, descriptor.as_mut_ptr().cast());
    }
    OpenOptions::new().create_new(true).write(true).open(tmp)
}

#[cfg(not(any(unix, windows)))]
fn open_atomic_temp(
    tmp: &Path,
    _target: &Path,
    _permissions: Option<&Permissions>,
    _privacy: AtomicWritePrivacy,
    _windows_dacl: Option<&[u8]>,
) -> io::Result<File> {
    OpenOptions::new().create_new(true).write(true).open(tmp)
}

#[cfg(windows)]
fn create_private_windows_file(path: &Path) -> io::Result<File> {
    with_private_windows_descriptor(|descriptor| create_windows_file(path, descriptor))
}

/// Creates missing directories privately, leaving existing ancestors unchanged.
#[cfg(windows)]
pub(super) fn create_private_windows_dir_all(path: &Path) -> io::Result<()> {
    if path.as_os_str().is_empty() {
        return Ok(());
    }
    match fs::metadata(path) {
        Ok(metadata) if metadata.is_dir() => return Ok(()),
        Ok(_) => {
            return Err(io::Error::new(
                io::ErrorKind::AlreadyExists,
                format!("{} is not a directory", path.display()),
            ));
        }
        Err(error) if error.kind() == io::ErrorKind::NotFound => {}
        Err(error) => return Err(error),
    }
    if let Some(parent) = path.parent() {
        create_private_windows_dir_all(parent)?;
    }
    match create_private_windows_dir(path) {
        // Another creator may have won the race. Callers still validate the owner and DACL
        // before using existing private state; this helper never takes ownership of it.
        Err(error) if error.kind() == io::ErrorKind::AlreadyExists && path.is_dir() => Ok(()),
        result => result,
    }
}

/// Opens or creates a secret-bearing file without inheriting a broad Windows DACL.
///
/// The protected owner/System descriptor is applied by `CreateFileW` when the file is created and
/// repaired before an existing file is returned to the caller. The containing directory must be
/// protected separately before this function is called.
#[cfg(windows)]
pub(crate) fn open_private_windows_file(path: &Path) -> io::Result<File> {
    use windows_sys::Win32::Foundation::{GENERIC_READ, GENERIC_WRITE};
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_ATTRIBUTE_NORMAL, FILE_SHARE_DELETE, FILE_SHARE_READ, FILE_SHARE_WRITE, OPEN_ALWAYS,
    };

    let file = with_private_windows_descriptor(|descriptor| {
        open_windows_file(
            path,
            descriptor,
            GENERIC_READ | GENERIC_WRITE,
            FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
            OPEN_ALWAYS,
            FILE_ATTRIBUTE_NORMAL,
        )
    })?;
    protect_private_windows_path(path)?;
    Ok(file)
}

/// Opens an existing private file without following a reparse point.
#[cfg(windows)]
pub(crate) fn open_private_windows_file_for_read(path: &Path) -> io::Result<File> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::GENERIC_READ;
    use windows_sys::Win32::Storage::FileSystem::{
        BY_HANDLE_FILE_INFORMATION, FILE_ATTRIBUTE_NORMAL, FILE_ATTRIBUTE_REPARSE_POINT,
        FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_READ, GetFileInformationByHandle, OPEN_EXISTING,
    };

    let file = with_private_windows_descriptor(|descriptor| {
        open_windows_file(
            path,
            descriptor,
            GENERIC_READ,
            FILE_SHARE_READ,
            OPEN_EXISTING,
            FILE_ATTRIBUTE_NORMAL | FILE_FLAG_OPEN_REPARSE_POINT,
        )
    })?;
    let mut information = BY_HANDLE_FILE_INFORMATION::default();
    // SAFETY: `file` owns a valid handle and `information` points to writable storage.
    if unsafe { GetFileInformationByHandle(file.as_raw_handle().cast(), &mut information) } == 0 {
        return Err(io::Error::last_os_error());
    }
    if information.dwFileAttributes & FILE_ATTRIBUTE_REPARSE_POINT != 0 {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "private file must not be a reparse point",
        ));
    }
    if !windows_handle_is_private(&file)? {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "private file must have the Relay private owner/System access control list",
        ));
    }
    Ok(file)
}

/// Applies and verifies the protected owner/System DACL used for secret-bearing Windows paths.
#[cfg(windows)]
pub(crate) fn protect_private_windows_path(path: &Path) -> io::Result<()> {
    use windows_sys::Win32::Security::{
        DACL_SECURITY_INFORMATION, PROTECTED_DACL_SECURITY_INFORMATION, SetFileSecurityW,
    };

    if !windows_path_owned_by_current_user(path)? {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!("{} is not owned by the current user", path.display()),
        ));
    }
    let path_wide = windows_wide(path.as_os_str());
    with_private_windows_descriptor(|descriptor| {
        // SAFETY: The path and descriptor remain valid for the duration of the call.
        if unsafe {
            SetFileSecurityW(
                path_wide.as_ptr(),
                DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
                descriptor,
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    })?;
    if !windows_path_is_private(path)? {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            format!(
                "failed to verify protected owner/System access on {}",
                path.display()
            ),
        ));
    }
    Ok(())
}

/// Checks the security descriptor of the opened object, following any resolved file links.
#[cfg(windows)]
pub(crate) fn windows_file_is_administrator_controlled(file: &File) -> io::Result<bool> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{ERROR_SUCCESS, GENERIC_ALL, GENERIC_WRITE, LocalFree};
    use windows_sys::Win32::Security::Authorization::{GetSecurityInfo, SE_FILE_OBJECT};
    use windows_sys::Win32::Security::{
        ACCESS_ALLOWED_ACE, ACE_HEADER, DACL_SECURITY_INFORMATION, EqualSid, GetAce,
        INHERIT_ONLY_ACE, IsWellKnownSid, OWNER_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR,
        WinBuiltinAdministratorsSid, WinLocalSystemSid,
    };
    use windows_sys::Win32::Storage::FileSystem::{
        DELETE, FILE_APPEND_DATA, FILE_DELETE_CHILD, FILE_WRITE_ATTRIBUTES, FILE_WRITE_DATA,
        FILE_WRITE_EA, WRITE_DAC, WRITE_OWNER,
    };

    let mut owner = std::ptr::null_mut();
    let mut dacl = std::ptr::null_mut();
    let mut descriptor: PSECURITY_DESCRIPTOR = std::ptr::null_mut();
    // SAFETY: The File owns a live handle and the output pointers are writable.
    let status = unsafe {
        GetSecurityInfo(
            file.as_raw_handle(),
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
            &mut owner,
            std::ptr::null_mut(),
            &mut dacl,
            std::ptr::null_mut(),
            &mut descriptor,
        )
    };
    if status != ERROR_SUCCESS {
        return Err(io::Error::from_raw_os_error(status as i32));
    }
    let result = with_current_windows_user_sid(|user| {
        let trusted = |sid| {
            // SAFETY: Owner and ACE SIDs belong to the live security descriptor; user is live
            // throughout this callback. Null owner SIDs are rejected before reaching here.
            unsafe {
                EqualSid(sid, user) != 0
                    || IsWellKnownSid(sid, WinBuiltinAdministratorsSid) != 0
                    || IsWellKnownSid(sid, WinLocalSystemSid) != 0
            }
        };
        // A null DACL grants everyone full access. The owner can replace the DACL.
        if owner.is_null() || dacl.is_null() || !trusted(owner) {
            return Ok(false);
        }
        let write_access = GENERIC_ALL
            | GENERIC_WRITE
            | DELETE
            | WRITE_DAC
            | WRITE_OWNER
            | FILE_WRITE_DATA
            | FILE_APPEND_DATA
            | FILE_WRITE_EA
            | FILE_WRITE_ATTRIBUTES
            | FILE_DELETE_CHILD;
        // SAFETY: GetSecurityInfo returned a valid ACL backed by descriptor.
        for index in 0..u32::from(unsafe { (*dacl).AceCount }) {
            let mut ace = std::ptr::null_mut();
            // SAFETY: The ACL is live and ace is a writable output pointer.
            if unsafe { GetAce(dacl, index, &mut ace) } == 0 {
                return Err(io::Error::last_os_error());
            }
            // SAFETY: GetAce returned a valid ACE, whose common prefix is ACE_HEADER.
            let header = unsafe { &*ace.cast::<ACE_HEADER>() };
            if u32::from(header.AceFlags) & INHERIT_ONLY_ACE != 0 {
                continue;
            }
            match header.AceType {
                // ACCESS_DENIED_ACE_TYPE cannot grant write access.
                1 => continue,
                // ACCESS_ALLOWED_ACE_TYPE has a mask followed by its trustee SID.
                0 => {
                    let allowed = ace.cast::<ACCESS_ALLOWED_ACE>();
                    // SAFETY: This ACE type has the ACCESS_ALLOWED_ACE layout and a valid SID.
                    let (mask, sid) = unsafe {
                        (
                            (*allowed).Mask,
                            std::ptr::addr_of_mut!((*allowed).SidStart).cast(),
                        )
                    };
                    if mask & write_access != 0 && !trusted(sid) {
                        return Ok(false);
                    }
                }
                // Fail closed for conditional or object-specific grants we cannot establish.
                _ => return Ok(false),
            }
        }
        Ok(true)
    });
    // SAFETY: GetSecurityInfo allocated descriptor for the caller, including on validation errors.
    unsafe { LocalFree(descriptor.cast()) };
    result
}

#[cfg(windows)]
fn create_windows_file(
    path: &Path,
    descriptor: windows_sys::Win32::Security::PSECURITY_DESCRIPTOR,
) -> io::Result<File> {
    use windows_sys::Win32::Foundation::GENERIC_WRITE;
    use windows_sys::Win32::Storage::FileSystem::{CREATE_NEW, FILE_ATTRIBUTE_NORMAL};

    open_windows_file(
        path,
        descriptor,
        GENERIC_WRITE,
        0,
        CREATE_NEW,
        FILE_ATTRIBUTE_NORMAL,
    )
}

#[cfg(windows)]
fn open_windows_file(
    path: &Path,
    descriptor: windows_sys::Win32::Security::PSECURITY_DESCRIPTOR,
    desired_access: u32,
    share_mode: u32,
    creation_disposition: u32,
    flags_and_attributes: u32,
) -> io::Result<File> {
    use std::os::windows::io::FromRawHandle;
    use windows_sys::Win32::Foundation::INVALID_HANDLE_VALUE;
    use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
    use windows_sys::Win32::Storage::FileSystem::CreateFileW;

    let path = windows_wide(path.as_os_str());
    let attributes = SECURITY_ATTRIBUTES {
        nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
        lpSecurityDescriptor: descriptor,
        bInheritHandle: 0,
    };
    // SAFETY: The path and security descriptor remain valid for the call, and a successful owned
    // handle is transferred to File.
    let handle = unsafe {
        CreateFileW(
            path.as_ptr(),
            desired_access,
            share_mode,
            &attributes,
            creation_disposition,
            flags_and_attributes,
            std::ptr::null_mut(),
        )
    };
    if handle == INVALID_HANDLE_VALUE {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: `handle` is a newly created, valid, owned file handle.
    Ok(unsafe { File::from_raw_handle(handle) })
}

#[cfg(test)]
pub(crate) fn fail_next_atomic_write(path: &Path) {
    injected_atomic_write_failures()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .insert(path.to_path_buf());
}

#[cfg(test)]
fn take_injected_atomic_write_failure(path: &Path) -> bool {
    injected_atomic_write_failures()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
        .remove(path)
}

#[cfg(test)]
fn injected_atomic_write_failures() -> &'static std::sync::Mutex<std::collections::HashSet<PathBuf>>
{
    use std::collections::HashSet;
    use std::sync::{Mutex, OnceLock};

    static FAILURES: OnceLock<Mutex<HashSet<PathBuf>>> = OnceLock::new();
    FAILURES.get_or_init(Default::default)
}

#[cfg(not(windows))]
fn replace_file(tmp: &Path, path: &Path) -> Result<(), String> {
    fs::rename(tmp, path).map_err(|error| format!("failed to replace {}: {error}", path.display()))
}

#[cfg(windows)]
fn replace_file(tmp: &Path, path: &Path) -> Result<(), String> {
    use windows_sys::Win32::Storage::FileSystem::{
        MOVEFILE_REPLACE_EXISTING, MOVEFILE_WRITE_THROUGH, MoveFileExW,
    };

    let tmp = windows_wide(tmp.as_os_str());
    let path_wide = windows_wide(path.as_os_str());
    // SAFETY: Both paths are NUL-terminated and remain valid for the call. The files share a
    // directory, so Windows performs one replace-existing rename without a missing-target window.
    if unsafe {
        MoveFileExW(
            tmp.as_ptr(),
            path_wide.as_ptr(),
            MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH,
        )
    } == 0
    {
        return Err(format!(
            "failed to replace {}: {}",
            path.display(),
            io::Error::last_os_error()
        ));
    }
    Ok(())
}
