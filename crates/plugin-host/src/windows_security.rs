// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Create and check private Windows directories and files for the CLI and plugin host.

use std::fs::File;
use std::io;
use std::path::Path;

/// Create the directory with a protected ACL and check it before the first copy.
/// Keep the directory open without delete sharing so the parent cannot replace it.
pub(crate) fn create_snapshot_directory(path: &Path) -> io::Result<File> {
    create_directory(path, Access::Snapshot)?;
    let result = open_snapshot_directory(path);
    if result.is_err() {
        // The directory must still be empty. Never follow or remove unexpected contents.
        let _ = std::fs::remove_dir(path);
    }
    result
}

fn open_snapshot_directory(path: &Path) -> io::Result<File> {
    use std::os::windows::fs::OpenOptionsExt;
    use windows_sys::Win32::Storage::FileSystem::{
        FILE_FLAG_BACKUP_SEMANTICS, FILE_FLAG_OPEN_REPARSE_POINT, FILE_SHARE_READ, FILE_SHARE_WRITE,
    };

    let directory = File::options()
        .read(true)
        .share_mode(FILE_SHARE_READ | FILE_SHARE_WRITE)
        .custom_flags(FILE_FLAG_BACKUP_SEMANTICS | FILE_FLAG_OPEN_REPARSE_POINT)
        .open(path)?;
    if !directory.metadata()?.is_dir() || !handle_has_access(&directory, Access::Snapshot)? {
        return Err(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "the snapshot directory must allow access only to the process user",
        ));
    }
    Ok(directory)
}

/// Creates a directory with the process user as owner and a protected owner/System DACL.
pub fn create_private_windows_dir(path: &Path) -> io::Result<()> {
    create_directory(path, Access::Private)
}

fn create_directory(path: &Path, access: Access) -> io::Result<()> {
    use windows_sys::Win32::Security::SECURITY_ATTRIBUTES;
    use windows_sys::Win32::Storage::FileSystem::CreateDirectoryW;

    // Like Rust's directory creator, normalize before adding a verbatim prefix when
    // approaching CreateDirectoryW's legacy 248-code-unit limit. This also resolves
    // relative paths and normalizes separators without requiring the target to exist.
    let absolute = std::path::absolute(path)?;
    let mut path = windows_wide(absolute.as_os_str());
    if path.len() >= 248 {
        use std::path::{Component, Prefix};

        let (prefix, skip) = match absolute.components().next() {
            Some(Component::Prefix(component)) => match component.kind() {
                Prefix::Disk(_) => (r"\\?\", 0),
                Prefix::UNC(_, _) => (r"\\?\UNC\", 2),
                Prefix::DeviceNS(_) => (r"\\?\", 4),
                _ => ("", 0),
            },
            _ => ("", 0),
        };
        path = prefix
            .encode_utf16()
            .chain(path[skip..].iter().copied())
            .collect();
    }
    with_descriptor(access, |descriptor| {
        let attributes = SECURITY_ATTRIBUTES {
            nLength: std::mem::size_of::<SECURITY_ATTRIBUTES>() as u32,
            lpSecurityDescriptor: descriptor,
            bInheritHandle: 0,
        };
        // SAFETY: The path, attributes, and security descriptor remain valid for the call.
        if unsafe { CreateDirectoryW(path.as_ptr(), &attributes) } == 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(())
    })
}

#[derive(Clone, Copy)]
enum Access {
    Private,
    Snapshot,
}

pub fn with_private_windows_descriptor<T>(
    operation: impl FnOnce(windows_sys::Win32::Security::PSECURITY_DESCRIPTOR) -> io::Result<T>,
) -> io::Result<T> {
    with_descriptor(Access::Private, operation)
}

fn with_descriptor<T>(
    access: Access,
    operation: impl FnOnce(windows_sys::Win32::Security::PSECURITY_DESCRIPTOR) -> io::Result<T>,
) -> io::Result<T> {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Authorization::{
        ConvertSidToStringSidW, ConvertStringSecurityDescriptorToSecurityDescriptorW,
        SDDL_REVISION_1,
    };
    use windows_sys::Win32::Security::PSECURITY_DESCRIPTOR;

    // LocalSystem's default token owner can be Administrators. Set the actual
    // process user explicitly so newly created private files and directories pass the same
    // ownership checks as existing files, without weakening those checks.
    let owner = with_current_windows_user_sid(|sid| {
        let mut text = std::ptr::null_mut();
        // SAFETY: The SID remains valid in this callback; `text` is writable.
        if unsafe { ConvertSidToStringSidW(sid, &mut text) } == 0 {
            return Err(io::Error::last_os_error());
        }
        let mut length = 0;
        // SAFETY: The API returned a valid NUL-terminated UTF-16 SID string.
        while unsafe { *text.add(length) } != 0 {
            length += 1;
        }
        // SAFETY: The preceding scan found the allocation's string length.
        let owner = String::from_utf16_lossy(unsafe { std::slice::from_raw_parts(text, length) });
        // SAFETY: ConvertSidToStringSidW allocated this string with LocalAlloc.
        unsafe { LocalFree(text.cast()) };
        Ok(owner)
    })?;
    // Protect the root from inherited permissions. Snapshot files and directories
    // inherit full access for the process user alone.
    let descriptor_sddl = windows_wide(match access {
        Access::Private => format!("O:{owner}D:P(A;;FA;;;OW)(A;;FA;;;SY)"),
        Access::Snapshot => format!("O:{owner}D:P(A;OICI;FA;;;{owner})"),
    });
    let mut descriptor: PSECURITY_DESCRIPTOR = std::ptr::null_mut();
    // SAFETY: The SDDL string is NUL-terminated and `descriptor` points to writable storage. The
    // returned allocation is released with LocalFree below.
    if unsafe {
        ConvertStringSecurityDescriptorToSecurityDescriptorW(
            descriptor_sddl.as_ptr(),
            SDDL_REVISION_1,
            &mut descriptor,
            std::ptr::null_mut(),
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    let result = operation(descriptor);
    // SAFETY: `descriptor` was allocated by ConvertStringSecurityDescriptor... and has not been
    // freed or transferred.
    unsafe { LocalFree(descriptor.cast()) };
    result
}

pub fn windows_path_owned_by_current_user(path: &Path) -> io::Result<bool> {
    use windows_sys::Win32::Security::{
        EqualSid, GetSecurityDescriptorOwner, OWNER_SECURITY_INFORMATION, PSID,
    };

    let mut descriptor = read_windows_security_descriptor(path, OWNER_SECURITY_INFORMATION)?;
    let mut owner: PSID = std::ptr::null_mut();
    let mut defaulted = 0;
    // SAFETY: The self-relative descriptor buffer is valid and both outputs point to writable
    // storage for the duration of the call.
    if unsafe {
        GetSecurityDescriptorOwner(descriptor.as_mut_ptr().cast(), &mut owner, &mut defaulted)
    } == 0
        || owner.is_null()
    {
        return Err(io::Error::last_os_error());
    }

    with_current_windows_user_sid(|user| {
        // SAFETY: Both SID pointers remain valid in this callback.
        Ok(unsafe { EqualSid(owner, user) != 0 })
    })
}

pub fn with_current_windows_user_sid<T>(
    operation: impl FnOnce(windows_sys::Win32::Security::PSID) -> io::Result<T>,
) -> io::Result<T> {
    use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
    use windows_sys::Win32::Security::{GetTokenInformation, TOKEN_QUERY, TOKEN_USER, TokenUser};
    use windows_sys::Win32::System::Threading::{GetCurrentProcess, OpenProcessToken};

    let mut token: HANDLE = std::ptr::null_mut();
    // SAFETY: GetCurrentProcess returns a valid pseudo-handle and `token` is writable.
    if unsafe { OpenProcessToken(GetCurrentProcess(), TOKEN_QUERY, &mut token) } == 0 {
        return Err(io::Error::last_os_error());
    }
    let result = (|| {
        let mut required = 0;
        // SAFETY: This sizing call intentionally supplies a null output buffer.
        unsafe { GetTokenInformation(token, TokenUser, std::ptr::null_mut(), 0, &mut required) };
        if required == 0 {
            return Err(io::Error::last_os_error());
        }
        let word = std::mem::size_of::<usize>();
        let mut buffer = vec![0_usize; (required as usize).div_ceil(word)];
        // SAFETY: The aligned buffer has at least `required` writable bytes.
        if unsafe {
            GetTokenInformation(
                token,
                TokenUser,
                buffer.as_mut_ptr().cast(),
                required,
                &mut required,
            )
        } == 0
        {
            return Err(io::Error::last_os_error());
        }
        // SAFETY: GetTokenInformation initialized a TOKEN_USER at the aligned buffer address.
        let user = unsafe { &*buffer.as_ptr().cast::<TOKEN_USER>() };
        operation(user.User.Sid)
    })();
    // SAFETY: `token` is an owned handle returned by OpenProcessToken.
    unsafe { CloseHandle(token) };
    result
}

pub fn windows_path_is_private(path: &Path) -> io::Result<bool> {
    use windows_sys::Win32::Security::{DACL_SECURITY_INFORMATION, OWNER_SECURITY_INFORMATION};

    if !windows_path_owned_by_current_user(path)? {
        return Ok(false);
    }
    let mut actual = read_windows_security_descriptor(
        path,
        OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
    )?;
    let actual = windows_dacl_sddl(actual.as_mut_ptr().cast())?;
    with_private_windows_descriptor(|expected| Ok(actual == windows_dacl_sddl(expected)?))
}

pub fn windows_handle_is_private(file: &File) -> io::Result<bool> {
    handle_has_access(file, Access::Private)
}

fn handle_has_access(file: &File, access: Access) -> io::Result<bool> {
    use std::os::windows::io::AsRawHandle;
    use windows_sys::Win32::Foundation::{ERROR_SUCCESS, LocalFree};
    use windows_sys::Win32::Security::Authorization::{GetSecurityInfo, SE_FILE_OBJECT};
    use windows_sys::Win32::Security::{
        DACL_SECURITY_INFORMATION, EqualSid, OWNER_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR,
    };

    let handle = file.as_raw_handle();
    let mut owner = std::ptr::null_mut();
    let mut descriptor: PSECURITY_DESCRIPTOR = std::ptr::null_mut();
    // SAFETY: `handle` is valid and the output pointers remain writable for the call.
    let status = unsafe {
        GetSecurityInfo(
            handle,
            SE_FILE_OBJECT,
            OWNER_SECURITY_INFORMATION | DACL_SECURITY_INFORMATION,
            &mut owner,
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            std::ptr::null_mut(),
            &mut descriptor,
        )
    };
    if status != ERROR_SUCCESS || descriptor.is_null() || owner.is_null() {
        return Err(io::Error::from_raw_os_error(status as i32));
    }
    let result = with_current_windows_user_sid(|user| {
        // SAFETY: Both SIDs remain valid while their backing storage is alive.
        if unsafe { EqualSid(owner, user) } == 0 {
            return Ok(false);
        }
        let actual = windows_dacl_sddl(descriptor)?;
        with_descriptor(
            access,
            |expected| Ok(actual == windows_dacl_sddl(expected)?),
        )
    });
    // SAFETY: GetSecurityInfo allocated `descriptor` for the caller.
    unsafe { LocalFree(descriptor.cast()) };
    result
}

fn windows_dacl_sddl(
    descriptor: windows_sys::Win32::Security::PSECURITY_DESCRIPTOR,
) -> io::Result<String> {
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Authorization::{
        ConvertSecurityDescriptorToStringSecurityDescriptorW, SDDL_REVISION_1,
    };
    use windows_sys::Win32::Security::DACL_SECURITY_INFORMATION;

    let mut rendered = std::ptr::null_mut();
    let mut rendered_len = 0;
    // SAFETY: The descriptor is valid and both output pointers reference writable storage.
    if unsafe {
        ConvertSecurityDescriptorToStringSecurityDescriptorW(
            descriptor,
            SDDL_REVISION_1,
            DACL_SECURITY_INFORMATION,
            &mut rendered,
            &mut rendered_len,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    // SAFETY: The API returned `rendered_len` initialized UTF-16 code units.
    let value = String::from_utf16_lossy(unsafe {
        std::slice::from_raw_parts(rendered, rendered_len as usize)
    })
    .trim_end_matches('\0')
    .to_string();
    // SAFETY: `rendered` was allocated by ConvertSecurityDescriptor... above.
    unsafe { LocalFree(rendered.cast()) };
    Ok(value)
}

pub fn read_windows_dacl(path: &Path) -> io::Result<Vec<u8>> {
    use windows_sys::Win32::Security::DACL_SECURITY_INFORMATION;

    read_windows_security_descriptor(path, DACL_SECURITY_INFORMATION)
}

fn read_windows_security_descriptor(
    path: &Path,
    information: windows_sys::Win32::Security::OBJECT_SECURITY_INFORMATION,
) -> io::Result<Vec<u8>> {
    use windows_sys::Win32::Security::GetFileSecurityW;

    let path = windows_wide(path.as_os_str());
    let mut required = 0;
    // SAFETY: This sizing call intentionally supplies a null output buffer and valid length
    // pointer, as required by GetFileSecurityW.
    unsafe {
        GetFileSecurityW(
            path.as_ptr(),
            information,
            std::ptr::null_mut(),
            0,
            &mut required,
        )
    };
    if required == 0 {
        return Err(io::Error::last_os_error());
    }
    let mut descriptor = vec![0_u8; required as usize];
    // SAFETY: The path is NUL-terminated and the allocated output buffer is `required` bytes.
    if unsafe {
        GetFileSecurityW(
            path.as_ptr(),
            information,
            descriptor.as_mut_ptr().cast(),
            required,
            &mut required,
        )
    } == 0
    {
        return Err(io::Error::last_os_error());
    }
    Ok(descriptor)
}

pub fn windows_wide(value: impl AsRef<std::ffi::OsStr>) -> Vec<u16> {
    use std::os::windows::ffi::OsStrExt;

    value.as_ref().encode_wide().chain(Some(0)).collect()
}
