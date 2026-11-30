// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for callable private in the NeMo Relay FFI crate.

use super::*;

#[test]
fn test_callable_private_helper_paths() {
    clear_last_error();
    let err = json_result_from_ptr(std::ptr::null_mut(), "fallback helper message").unwrap_err();
    assert!(err.to_string().contains("fallback helper message"));

    assert_eq!(ptr_to_opt_string(std::ptr::null_mut()), None);

    let raw = CString::new("ffi-string").unwrap().into_raw();
    assert_eq!(ptr_to_opt_string(raw), Some("ffi-string".into()));
    unsafe { nemo_relay_string_free_internal(raw) };
}

#[test]
fn source_read_stop_serializes_with_selecting_a_result() {
    use std::{
        sync::{
            atomic::{AtomicBool, Ordering},
            mpsc,
        },
        task::Poll,
        time::Duration,
    };

    let state = Arc::new(StreamCallbackState::default());
    let provider_cancelled = Arc::new(AtomicBool::new(false));
    let (entered, read_entered) = mpsc::channel();
    let (resume, read_resume) = mpsc::channel();
    let reader_state = state.clone();
    let reader_cancelled = provider_cancelled.clone();
    let reader = std::thread::spawn(move || {
        reader_state.poll_source_read(|| {
            entered.send(()).unwrap();
            // Model preemption while choosing a completed foreign read.
            read_resume.recv_timeout(Duration::from_secs(3)).unwrap();
            assert!(!reader_cancelled.load(Ordering::Acquire));
            Poll::Ready(Err::<(), _>("selected provider error"))
        })
    });
    read_entered.recv_timeout(Duration::from_secs(3)).unwrap();
    let stop_state = state.clone();
    let (stopped, stop_finished) = mpsc::channel();
    let stopper = std::thread::spawn(move || {
        stop_state.stop_source_reads();
        provider_cancelled.store(true, Ordering::Release);
        stopped.send(()).unwrap();
    });
    let returned_early = stop_finished
        .recv_timeout(Duration::from_millis(50))
        .is_ok();
    resume.send(()).unwrap();
    let selected = reader.join().unwrap();
    stopper.join().unwrap();

    assert!(
        !returned_early,
        "provider cancelled before read selection finished"
    );
    assert_eq!(selected, Poll::Ready(Err("selected provider error")));
    assert!(
        state
            .poll_source_read::<()>(|| panic!("read polled after stop"))
            .is_pending()
    );
}
