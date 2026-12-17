// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exit notification for a process this one did not launch.

use crate::bootstrap::state::process_identity;

/// Identifies the namespace that this process's PIDs belong to.
#[cfg(target_os = "linux")]
pub(crate) fn pid_namespace() -> Option<u64> {
    use std::os::unix::fs::MetadataExt;

    // The link resolves to the namespace itself, whose inode is its identity on this host.
    std::fs::metadata("/proc/self/ns/pid")
        .ok()
        .map(|namespace| namespace.ino())
}

/// Every process on these platforms shares one PID namespace.
#[cfg(not(target_os = "linux"))]
pub(crate) fn pid_namespace() -> Option<u64> {
    Some(0)
}

/// Watches one process until the operating system reports that it exited.
pub(crate) struct ProcessExitWatch(platform::Handle);

impl ProcessExitWatch {
    /// Attaches to the expected process, or returns `None` if another one holds the PID or the
    /// platform cannot watch it. A missing process is not evidence of an exit: the caller may lack
    /// permission to see it.
    pub(crate) fn attach(pid: u32, start_identity: u64, namespace: u64) -> Option<Self> {
        // Another namespace can have an unrelated process with the same PID and start tick.
        if pid_namespace()? != namespace {
            return None;
        }
        // The handle pins whichever process holds the PID now, so checking the identity after
        // opening it rules out a PID reused before or during the attach.
        let handle = platform::open(pid)?;
        (process_identity(pid) == Some(start_identity)).then_some(Self(handle))
    }

    /// Returns whether the operating system reported the exit. An error counts as still running.
    pub(crate) fn has_exited(&self) -> bool {
        platform::has_exited(&self.0)
    }
}

#[cfg(target_os = "linux")]
mod platform {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};

    pub(super) type Handle = OwnedFd;

    /// Needs Linux 5.3; older kernels and filtered syscalls return an error.
    pub(super) fn open(pid: u32) -> Option<Handle> {
        let pid = libc::pid_t::try_from(pid).ok().filter(|pid| *pid > 0)?;
        // SAFETY: pidfd_open takes a PID and flags by value and returns a new descriptor or -1.
        let fd = unsafe { libc::syscall(libc::SYS_pidfd_open, pid, 0) };
        let fd = i32::try_from(fd).ok().filter(|fd| *fd >= 0)?;
        // SAFETY: the successful call returned a descriptor nothing else owns.
        Some(unsafe { OwnedFd::from_raw_fd(fd) })
    }

    pub(super) fn has_exited(handle: &Handle) -> bool {
        let mut poll = libc::pollfd {
            fd: handle.as_raw_fd(),
            events: libc::POLLIN,
            revents: 0,
        };
        // SAFETY: `poll` is one valid entry, and the zero timeout returns at once.
        let ready = unsafe { libc::poll(&mut poll, 1, 0) };
        ready == 1 && poll.revents & libc::POLLIN != 0
    }
}

#[cfg(target_os = "macos")]
mod platform {
    use std::os::fd::{AsRawFd, FromRawFd, OwnedFd};
    use std::ptr;

    pub(super) type Handle = OwnedFd;

    pub(super) fn open(pid: u32) -> Option<Handle> {
        let pid = libc::pid_t::try_from(pid).ok().filter(|pid| *pid > 0)?;
        // SAFETY: kqueue takes no arguments and returns a new descriptor or -1.
        let queue = unsafe { libc::kqueue() };
        if queue < 0 {
            return None;
        }
        // SAFETY: the successful call returned a descriptor nothing else owns.
        let queue = unsafe { OwnedFd::from_raw_fd(queue) };
        let exit = libc::kevent {
            ident: pid as libc::uintptr_t,
            filter: libc::EVFILT_PROC,
            flags: libc::EV_ADD,
            fflags: libc::NOTE_EXIT,
            data: 0,
            udata: ptr::null_mut(),
        };
        // SAFETY: one valid change is read and no events are requested.
        let added =
            unsafe { libc::kevent(queue.as_raw_fd(), &exit, 1, ptr::null_mut(), 0, ptr::null()) };
        (added == 0).then_some(queue)
    }

    /// The kernel delivers the exit once, so callers stop asking after `true`.
    pub(super) fn has_exited(handle: &Handle) -> bool {
        // SAFETY: `kevent` is a plain C struct for which all-zero bytes are a valid value.
        let mut event: libc::kevent = unsafe { std::mem::zeroed() };
        let now = libc::timespec {
            tv_sec: 0,
            tv_nsec: 0,
        };
        // SAFETY: `event` is valid for one entry, and the zero timeout returns at once.
        let received =
            unsafe { libc::kevent(handle.as_raw_fd(), ptr::null(), 0, &mut event, 1, &now) };
        received == 1 && event.flags & libc::EV_ERROR == 0 && event.fflags & libc::NOTE_EXIT != 0
    }
}

#[cfg(windows)]
mod platform {
    use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};

    use windows_sys::Win32::Foundation::WAIT_OBJECT_0;
    use windows_sys::Win32::System::Threading::{
        OpenProcess, PROCESS_SYNCHRONIZE, WaitForSingleObject,
    };

    pub(super) type Handle = OwnedHandle;

    pub(super) fn open(pid: u32) -> Option<Handle> {
        // SAFETY: OpenProcess takes a PID and returns a handle owned by the caller on success.
        let handle = unsafe { OpenProcess(PROCESS_SYNCHRONIZE, 0, pid) };
        if handle.is_null() {
            return None;
        }
        // SAFETY: the successful call returned an owned, non-null handle. Holding it keeps
        // Windows from reusing the PID.
        Some(unsafe { OwnedHandle::from_raw_handle(handle) })
    }

    pub(super) fn has_exited(handle: &Handle) -> bool {
        // SAFETY: the owned handle is open with PROCESS_SYNCHRONIZE access.
        unsafe { WaitForSingleObject(handle.as_raw_handle(), 0) == WAIT_OBJECT_0 }
    }
}

#[cfg(not(any(target_os = "linux", target_os = "macos", windows)))]
mod platform {
    pub(super) enum Handle {}

    pub(super) fn open(_pid: u32) -> Option<Handle> {
        None
    }

    pub(super) fn has_exited(handle: &Handle) -> bool {
        match *handle {}
    }
}

#[cfg(test)]
#[path = "../../tests/coverage/shared/exit_watch_tests.rs"]
pub(crate) mod tests;
