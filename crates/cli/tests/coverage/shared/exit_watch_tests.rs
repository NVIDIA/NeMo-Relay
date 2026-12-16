// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::process::{Child, Command, Stdio};
use std::time::{Duration, Instant};

use super::*;
use crate::bootstrap::state::process_identity;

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

#[test]
fn an_exit_is_reported_only_once_it_happened() {
    let mut child = waiting_child();
    let identity = process_identity(child.id()).unwrap();
    let watch = ProcessExitWatch::attach(child.id(), identity).expect("a live process is watched");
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

/// A PID alone proves nothing: it can be reused, or belong to a process that is already gone.
#[test]
fn only_the_expected_live_process_is_watched() {
    let mut child = waiting_child();
    let pid = child.id();
    let identity = process_identity(pid).unwrap();
    assert!(ProcessExitWatch::attach(pid, identity + 1).is_none());
    assert!(ProcessExitWatch::attach(0, identity).is_none());
    drop(child.stdin.take());
    child.wait().unwrap();
    // Windows keeps an exited process visible while anything holds a handle to it.
    assert!(ProcessExitWatch::attach(pid, identity).is_none_or(|watch| watch.has_exited()));
}
