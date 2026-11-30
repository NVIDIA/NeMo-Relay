// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! An independent pipe reader survives even an uncatchable supervisor exit.
//!
//! Use the system shell rather than forking Rust code in the multithreaded runtime. The shell
//! receives only a process-group ID and literal directory arguments, never agent configuration
//! or credentials. Its pipe is close-on-exec in the agent, so descendants cannot keep it alive.

use std::io::Write;
use std::os::fd::AsRawFd;
use std::os::unix::process::CommandExt;
use std::path::PathBuf;
use std::process::{Child, ChildStdin, Command, Stdio};

pub(super) struct Watchdog {
    pipe: Option<ChildStdin>,
    child: Child,
}

impl Watchdog {
    pub(super) fn disarm(&mut self) {
        // The owner already terminated the group. Do not signal a potentially reused group ID
        // when this guard is later dropped, after gateway shutdown has finished.
        if let Some(pipe) = self.pipe.as_mut() {
            let _ = pipe.write_all(b"done\n");
        }
    }

    pub(super) fn start(
        command: &mut tokio::process::Command,
        temp_dirs: &[PathBuf],
    ) -> std::io::Result<Self> {
        // `read` is a shell builtin: no polling process or extra pipe writer can outlive Relay.
        // An empty stream means agent creation never reached pre_exec. In that case there is no
        // group to kill, but the launch directories still belong to this run.
        let mut child = Command::new("/bin/sh")
            .args([
                "-c",
                r#"if IFS= read -r group; then
    IFS= read -r done || /bin/kill -s KILL -- "-$group" 2>/dev/null
fi
if [ "$#" -gt 0 ]; then exec /bin/rm -rf -- "$@"; fi"#,
                "nemo-relay-watchdog",
            ])
            .args(temp_dirs)
            .env_clear()
            .stdin(Stdio::piped())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .process_group(0)
            .spawn()?;
        let pipe = child.stdin.take().expect("watchdog stdin was piped");
        let fd = pipe.as_raw_fd();
        // SAFETY: The closure only uses stack storage and async-signal-safe getpid/write. Register
        // from the child, after setpgid and before exec: Relay dying during spawn must not create
        // an unregistered agent. The pipe remains owned by Watchdog until spawn completes.
        unsafe {
            command.pre_exec(move || {
                let mut pid = libc::getpid() as u32;
                let mut buffer = [b'\n'; 12];
                let mut start = buffer.len() - 1;
                while pid != 0 {
                    start -= 1;
                    buffer[start] = b'0' + (pid % 10) as u8;
                    pid /= 10;
                }
                let bytes = &buffer[start..];
                loop {
                    let written = libc::write(fd, bytes.as_ptr().cast(), bytes.len());
                    if written == bytes.len() as isize {
                        return Ok(());
                    }
                    let error = std::io::Error::last_os_error();
                    if written == -1 && error.raw_os_error() == Some(libc::EINTR) {
                        continue;
                    }
                    return Err(std::io::Error::from_raw_os_error(libc::EIO));
                }
            });
        }
        Ok(Self {
            pipe: Some(pipe),
            child,
        })
    }
}

impl Drop for Watchdog {
    fn drop(&mut self) {
        // Reap on ordinary shutdown. After SIGKILL the kernel closes this pipe instead, and the
        // watchdog performs the same cleanup independently of Relay's runtime and destructors.
        drop(self.pipe.take());
        let _ = self.child.wait();
    }
}
