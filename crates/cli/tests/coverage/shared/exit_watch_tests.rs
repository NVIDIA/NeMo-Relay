// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use super::*;
use crate::bootstrap::state::process_identity;

#[path = "pidfd_probe.rs"]
pub(crate) mod pidfd_probe;

#[test]
fn waiting_child_fixture() {
    if std::env::var_os("NEMO_RELAY_TEST_EXIT_WATCH_FIXTURE").is_some() {
        let _ = std::io::stdin().read_line(&mut String::new());
    }
}

/// A child that stays alive until its stdin closes.
fn waiting_child() -> Child {
    Command::new(std::env::current_exe().unwrap())
        .args([
            "--exact",
            "process::exit_watch::tests::waiting_child_fixture",
        ])
        .env("NEMO_RELAY_TEST_EXIT_WATCH_FIXTURE", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::null())
        .stderr(Stdio::null())
        .spawn()
        .unwrap()
}

fn attach(pid: u32, start_identity: u64) -> Option<ProcessExitWatch> {
    ProcessExitWatch::attach(pid, start_identity, pid_namespace().unwrap())
}

#[test]
fn an_exit_is_reported_only_once_it_happened() {
    let mut child = waiting_child();
    let watch = attach(child.id(), process_identity(child.id()).unwrap());
    if !pidfd_probe::host_can_watch_processes() {
        assert!(watch.is_none(), "an unsupported host gives no watch");
        drop(child.stdin.take());
        child.wait().unwrap();
        return;
    }
    let watch = watch.expect("a live process is watched");
    std::thread::sleep(Duration::from_millis(100));
    assert!(!watch.has_exited());
    drop(child.stdin.take());
    let deadline = Instant::now() + Duration::from_secs(10);
    while !watch.has_exited() {
        assert!(Instant::now() < deadline, "the exit was not reported");
        std::thread::sleep(Duration::from_millis(10));
    }
    child.wait().unwrap();
}

/// A PID alone proves nothing: it can be reused, belong to a process that is already gone, or
/// name a different process in another PID namespace.
#[test]
fn only_the_expected_live_process_is_watched() {
    let mut child = waiting_child();
    let pid = child.id();
    let identity = process_identity(pid).unwrap();
    let another_namespace = pid_namespace().unwrap() + 1;
    assert!(ProcessExitWatch::attach(pid, identity, another_namespace).is_none());
    assert!(attach(pid, identity + 1).is_none());
    assert!(attach(0, identity).is_none());
    drop(child.stdin.take());
    child.wait().unwrap();
    // Windows keeps an exited process visible while anything holds a handle to it.
    assert!(attach(pid, identity).is_none_or(|watch| watch.has_exited()));
}
