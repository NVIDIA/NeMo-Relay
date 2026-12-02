// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[test]
fn shutdown_without_running_calls_closes_immediately() {
    let entries = NativeEntries::new();

    entries.close();

    assert_eq!(entries.load().phase, Phase::Closed);
    assert_eq!(entries.admit(), None);
}

#[test]
fn shutdown_admits_calls_while_calls_running_at_shutdown_remain() {
    let entries = NativeEntries::new();
    let running = entries.admit().expect("open entries admit calls");

    entries.close();
    let dependent = entries.admit();

    assert_eq!(running, Admission::BeforeDrain);
    assert_eq!(dependent, Some(Admission::DuringDrain));
    assert_eq!(entries.load().phase, Phase::Draining);
}

#[test]
fn shutdown_refuses_calls_after_calls_running_at_shutdown_finish() {
    let entries = NativeEntries::new();
    let running = entries.admit().expect("open entries admit calls");
    entries.close();
    let dependent = entries
        .admit()
        .expect("draining entries admit calls while running calls remain");

    entries.release(running);

    assert_eq!(entries.admit(), None);
    assert_eq!(entries.load().phase, Phase::Draining);
    entries.release(dependent);
    assert_eq!(entries.load().phase, Phase::Closed);
}

#[test]
fn shutdown_wait_returns_after_last_call_releases() {
    let entries = NativeEntries::new();
    let running = entries.admit().expect("open entries admit calls");
    entries.close();

    std::thread::scope(|scope| {
        let waiter = scope.spawn(|| entries.wait_closed());
        entries.release(running);
        waiter.join().expect("shutdown wait completes");
    });

    assert_eq!(entries.load().phase, Phase::Closed);
}

#[cfg(unix)]
#[test]
fn fork_reset_discards_calls_from_other_threads() {
    let entries = NativeEntries::new();
    entries.admit().expect("open entries admit calls");

    entries.reset_after_fork(None);

    assert_eq!(
        entries.load(),
        Entries {
            phase: Phase::Open,
            active: 0,
            remaining: 0,
        }
    );
}

#[cfg(unix)]
#[test]
fn fork_reset_keeps_the_forking_threads_call() {
    let entries = NativeEntries::new();
    let forking = entries.admit().expect("open entries admit calls");
    entries.admit().expect("open entries admit calls");

    entries.reset_after_fork(Some(forking));
    entries.release(forking);

    assert_eq!(
        entries.load(),
        Entries {
            phase: Phase::Open,
            active: 0,
            remaining: 0,
        }
    );
    assert_eq!(entries.admit(), Some(Admission::BeforeDrain));
}

#[cfg(unix)]
#[test]
fn fork_reset_while_draining_waits_for_the_forking_threads_call() {
    let entries = NativeEntries::new();
    let forking = entries.admit().expect("open entries admit calls");
    entries.admit().expect("open entries admit calls");
    entries.close();

    entries.reset_after_fork(Some(forking));

    assert_eq!(
        entries.load(),
        Entries {
            phase: Phase::Draining,
            active: 1,
            remaining: 1,
        }
    );
    entries.release(forking);
    assert_eq!(entries.load().phase, Phase::Closed);
}
