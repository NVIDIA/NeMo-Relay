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

fn openshell_callback_test_input(state: Vec<u8>) -> nemo_relay_types::api::openshell::HookInput {
    serde_json::from_value(serde_json::json!({
        "context": {
            "hook": "http_request", "request_id": "callback-regression",
            "sandbox_id": "unit", "sandbox": "unit", "workspace": "unit",
            "binding_phase": {"code": 0, "name": null}, "middleware_name": "unit",
            "config": null, "session_id": null, "method": "POST", "scheme": "https",
            "host": "example.test", "port": 443, "path": "/v1/responses", "query": "",
            "process": null, "status": null, "headers": [], "request_headers": []
        },
        "event": {"phase": "http_begin", "headers": []},
        "state": state
    }))
    .unwrap()
}

struct OpenShellCallbackGate {
    entered: Arc<tokio::sync::Notify>,
    observed: std::sync::mpsc::Sender<()>,
    resume: std::sync::Mutex<std::sync::mpsc::Receiver<()>>,
    released: Arc<std::sync::atomic::AtomicUsize>,
    freed: Arc<tokio::sync::Notify>,
}

unsafe extern "C" fn gated_openshell_callback(
    user_data: *mut libc::c_void,
    _input: *const std::ffi::c_char,
    output: *mut *mut std::ffi::c_char,
) -> NemoRelayStatus {
    let state = unsafe { &*user_data.cast::<OpenShellCallbackGate>() };
    state.entered.notify_one();
    let _ = state.observed.send(());
    let resumed = state.resume.lock().is_ok_and(|resume| {
        resume
            .recv_timeout(std::time::Duration::from_secs(7))
            .is_ok()
    });
    if !resumed {
        set_last_error("gated OpenShell callback was not released");
        return NemoRelayStatus::Internal;
    }
    unsafe {
        *output = crate::convert::nemo_relay_string_clone(
            c"{\"decision\":{\"action\":\"allow\"}}".as_ptr(),
        );
    }
    NemoRelayStatus::Ok
}

unsafe extern "C" fn release_openshell_callback_gate(user_data: *mut libc::c_void) {
    let state = unsafe { Box::from_raw(user_data.cast::<OpenShellCallbackGate>()) };
    state
        .released
        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    state.freed.notify_one();
}

#[test]
fn openshell_callback_allows_progress_and_retains_data_after_cancellation() {
    use std::{
        sync::{
            atomic::{AtomicUsize, Ordering},
            mpsc,
        },
        time::Duration,
    };

    let entered = Arc::new(tokio::sync::Notify::new());
    let freed = Arc::new(tokio::sync::Notify::new());
    let released = Arc::new(AtomicUsize::new(0));
    let (observed, callback_entered) = mpsc::channel();
    let (resume, callback_resume) = mpsc::channel();
    let (progress, observed_progress) = mpsc::channel();
    let (release, requested_release) = mpsc::channel();
    let state = Box::new(OpenShellCallbackGate {
        entered: entered.clone(),
        observed,
        resume: std::sync::Mutex::new(callback_resume),
        released: released.clone(),
        freed: freed.clone(),
    });
    let check = openshell_callback(
        gated_openshell_callback,
        Box::into_raw(state).cast(),
        Some(release_openshell_callback_gate),
    );
    // An OS thread can release the callback even if an inline regression stalls Tokio.
    let controller = std::thread::spawn(move || {
        let entered = callback_entered
            .recv_timeout(Duration::from_secs(3))
            .is_ok();
        let progressed = entered
            && observed_progress
                .recv_timeout(Duration::from_secs(2))
                .is_ok();
        let _ = requested_release.recv_timeout(Duration::from_secs(3));
        let _ = resume.send(());
        (entered, progressed)
    });

    let (cancelled, released_before_resume, completed) = test_support::resolve(async {
        let callback = tokio::spawn(check(openshell_callback_test_input(Vec::new())));
        let observed_entry = tokio::time::timeout(Duration::from_secs(4), entered.notified())
            .await
            .is_ok();
        let independent = tokio::spawn(async move { progress.send(()).is_ok() });
        let progressed = independent.await.unwrap();
        callback.abort();
        let cancelled = callback.await.is_err_and(|error| error.is_cancelled());
        drop(check);
        let released_before_resume = released.load(Ordering::SeqCst);
        let _ = release.send(());
        let completed = tokio::time::timeout(Duration::from_secs(3), freed.notified())
            .await
            .is_ok();
        (
            cancelled && progressed && observed_entry,
            released_before_resume,
            completed,
        )
    });
    let (entered, progressed) = controller.join().unwrap();

    assert!(entered, "callback never entered");
    assert!(
        progressed,
        "blocked callback stalled an independent Tokio task"
    );
    assert!(cancelled, "callback waiter finished before cancellation");
    assert_eq!(
        released_before_resume, 0,
        "in-flight callback data was freed"
    );
    assert!(
        completed,
        "callback data was not released after callback return"
    );
    assert_eq!(released.load(Ordering::SeqCst), 1);
}

unsafe extern "C" fn openshell_callback_result_cases(
    _user_data: *mut libc::c_void,
    input: *const std::ffi::c_char,
    output: *mut *mut std::ffi::c_char,
) -> NemoRelayStatus {
    let input = unsafe { CStr::from_ptr(input) };
    let input: nemo_relay_types::api::openshell::HookInput =
        match serde_json::from_slice(input.to_bytes()) {
            Ok(input) => input,
            Err(error) => {
                set_last_error(&error.to_string());
                return NemoRelayStatus::InvalidJson;
            }
        };
    let (value, status) = match input.state.first().copied().unwrap_or_default() {
        1 => {
            set_last_error("OpenShell callback thread-local failure");
            (c"{\"callback\":\"failed\"}", NemoRelayStatus::Internal)
        }
        2 => (c"not-json", NemoRelayStatus::Ok),
        3 => return NemoRelayStatus::Ok,
        4 => (
            c"{\"decision\":{\"action\":\"unknown\"}}",
            NemoRelayStatus::Ok,
        ),
        _ => (
            c"{\"decision\":{\"action\":\"allow\"},\"state\":[42]}",
            NemoRelayStatus::Ok,
        ),
    };
    unsafe { *output = crate::convert::nemo_relay_string_clone(value.as_ptr()) };
    status
}

#[test]
fn openshell_callback_preserves_outcomes_and_thread_local_errors() {
    use nemo_relay_types::api::openshell::HookDecision;

    let check = openshell_callback(openshell_callback_result_cases, std::ptr::null_mut(), None);
    test_support::resolve(async {
        let outcome = check(openshell_callback_test_input(vec![0])).await.unwrap();
        assert!(matches!(outcome.decision, HookDecision::Allow));
        assert_eq!(outcome.state, vec![42]);

        for (mode, message) in [
            (1, "OpenShell callback thread-local failure"),
            (2, "invalid JSON"),
            (3, "traffic callback returned no output"),
            (4, "unknown variant"),
        ] {
            let error = check(openshell_callback_test_input(vec![mode]))
                .await
                .unwrap_err();
            assert!(error.to_string().contains(message), "mode {mode}: {error}");
        }
        let recovered = check(openshell_callback_test_input(Vec::new()))
            .await
            .unwrap();
        assert!(matches!(recovered.decision, HookDecision::Allow));
        assert_eq!(recovered.state, vec![42]);
    });
}
