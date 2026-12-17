// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

/// Asks the kernel directly, so a broken watch cannot pass as an unsupported host. Linux has no
/// `pidfd_open` before 5.3, and a seccomp filter can block it.
#[cfg(target_os = "linux")]
pub(crate) fn host_can_watch_processes() -> bool {
    // SAFETY: pidfd_open takes a PID and flags by value and returns a new descriptor or -1.
    let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, std::process::id(), 0) };
    if fd < 0 {
        let error = std::io::Error::last_os_error();
        assert!(
            matches!(error.raw_os_error(), Some(libc::ENOSYS | libc::EPERM)),
            "pidfd_open failed on a host that has it: {error}"
        );
        return false;
    }
    // SAFETY: the successful call returned a descriptor nothing else owns.
    unsafe { libc::close(fd.try_into().unwrap()) };
    true
}

#[cfg(not(target_os = "linux"))]
pub(crate) fn host_can_watch_processes() -> bool {
    true
}
