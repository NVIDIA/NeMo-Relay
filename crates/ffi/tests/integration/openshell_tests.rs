// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use std::{
    path::PathBuf,
    process::Command,
    ptr,
    sync::atomic::{AtomicUsize, Ordering},
};

#[derive(Clone, Copy)]
enum CheckBehavior {
    Inspect,
    Deny,
    MissingOutput,
    InvalidJson,
}

struct CheckState {
    behavior: CheckBehavior,
    inputs: Arc<Mutex<Vec<Json>>>,
    released: Arc<AtomicUsize>,
}

unsafe extern "C" fn release_check(user_data: *mut libc::c_void) {
    let state = unsafe { Box::from_raw(user_data.cast::<CheckState>()) };
    state.released.fetch_add(1, Ordering::SeqCst);
}

fn decide(state: &CheckState, input: &Json) -> Result<Json, String> {
    let context = &input["context"];
    if context["path"] == "/relay-fixture/error" {
        return Err("direct C OpenShell callback failed".into());
    }
    let header_matches = |expected: &str| {
        context["headers"].as_array().is_some_and(|headers| {
            headers
                .iter()
                .any(|header| header[0] == "x-relay-smoke-case" && header[1] == expected)
        })
    };
    let decision = match input["event"]["phase"].as_str() {
        Some("http_head") if context["path"] == "/relay-fixture/invalid" => {
            json!({"action": "replace_text", "text": "invalid at preflight"})
        }
        Some("http_head")
            if matches!(state.behavior, CheckBehavior::Deny)
                || header_matches("http_request_deny") =>
        {
            json!({"action": "deny"})
        }
        Some("http_head") => json!({"action": "inspect_body"}),
        Some("http_body") => {
            let bytes: Vec<u8> = serde_json::from_value(input["event"]["data"].clone())
                .map_err(|error| error.to_string())?;
            let mut body: Json =
                serde_json::from_slice(&bytes).map_err(|error| error.to_string())?;
            if body["model"] != "fixture-model" || body["input"] != "fixture input" {
                return Err("unexpected OpenShell request body".into());
            }
            if header_matches("http_request_raw_rewrite") {
                body["metadata"]["relay_smoke_marker"] = json!("raw-request-rewritten");
                let bytes = serde_json::to_vec(&body).map_err(|error| error.to_string())?;
                json!({"action": "replace_bytes", "data": bytes})
            } else {
                json!({"action": "allow"})
            }
        }
        _ => json!({"action": "allow"}),
    };
    Ok(json!({"decision": decision, "state": [42]}))
}

unsafe extern "C" fn check(
    user_data: *mut libc::c_void,
    input: *const c_char,
    output: *mut *mut c_char,
) -> NemoRelayStatus {
    let state = unsafe { &*user_data.cast::<CheckState>() };
    let input = unsafe { CStr::from_ptr(input) };
    let input: Json = match serde_json::from_slice(input.to_bytes()) {
        Ok(input) => input,
        Err(error) => {
            set_last_error(&error.to_string());
            return NemoRelayStatus::InvalidJson;
        }
    };
    match state.inputs.lock() {
        Ok(mut inputs) => inputs.push(input.clone()),
        Err(error) => {
            set_last_error(&error.to_string());
            return NemoRelayStatus::Internal;
        }
    }
    if matches!(state.behavior, CheckBehavior::MissingOutput) {
        return NemoRelayStatus::Ok;
    }
    if matches!(state.behavior, CheckBehavior::InvalidJson) {
        unsafe { *output = nemo_relay_string_clone(c"not-json".as_ptr()) };
        return NemoRelayStatus::Ok;
    }
    let (status, outcome) = match decide(state, &input) {
        Ok(outcome) => (NemoRelayStatus::Ok, outcome),
        Err(error) => {
            set_last_error(&error);
            (NemoRelayStatus::Internal, json!({"callback": "failed"}))
        }
    };
    // Relay owns this copied string, including when the callback reports an error.
    let outcome = CString::new(outcome.to_string()).unwrap();
    unsafe { *output = nemo_relay_string_clone(outcome.as_ptr()) };
    status
}

struct CheckRegistration(CString);

impl CheckRegistration {
    fn new(name: &str, behavior: CheckBehavior) -> (Self, Arc<Mutex<Vec<Json>>>, Arc<AtomicUsize>) {
        let name = CString::new(name).unwrap();
        let inputs = Arc::new(Mutex::new(Vec::new()));
        let released = Arc::new(AtomicUsize::new(0));
        let state = Box::new(CheckState {
            behavior,
            inputs: inputs.clone(),
            released: released.clone(),
        });
        assert_eq!(
            unsafe {
                nemo_relay_openshell_register_check(
                    name.as_ptr(),
                    check,
                    Box::into_raw(state).cast(),
                    Some(release_check),
                )
            },
            NemoRelayStatus::Ok
        );
        (Self(name), inputs, released)
    }

    fn deregister(&self) {
        assert_eq!(
            unsafe { nemo_relay_openshell_deregister_check(self.0.as_ptr()) },
            NemoRelayStatus::Ok
        );
    }
}

impl Drop for CheckRegistration {
    fn drop(&mut self) {
        unsafe { nemo_relay_openshell_deregister_check(self.0.as_ptr()) };
    }
}

struct Listener(*mut FfiOpenShellService);

impl Listener {
    fn start(name: &CStr, address: &str) -> Result<Self, NemoRelayStatus> {
        let address = CString::new(address).unwrap();
        let config =
            CString::new(json!({"http_request": name.to_str().unwrap()}).to_string()).unwrap();
        let mut service = ptr::null_mut();
        let status =
            unsafe { nemo_relay_openshell_start(address.as_ptr(), config.as_ptr(), &mut service) };
        if status == NemoRelayStatus::Ok {
            assert!(!service.is_null());
            Ok(Self(service))
        } else {
            assert!(service.is_null());
            Err(status)
        }
    }

    fn address(&self) -> String {
        let address = unsafe { nemo_relay_openshell_address(self.0) };
        assert!(!address.is_null());
        let value = unsafe { CStr::from_ptr(address) }
            .to_str()
            .unwrap()
            .to_owned();
        unsafe { nemo_relay_string_free(address) };
        value
    }

    fn close(mut self) {
        let service = std::mem::replace(&mut self.0, ptr::null_mut());
        assert_eq!(
            unsafe { nemo_relay_openshell_close(service) },
            NemoRelayStatus::Ok
        );
    }
}

impl Drop for Listener {
    fn drop(&mut self) {
        if !self.0.is_null() {
            unsafe { nemo_relay_openshell_close(self.0) };
        }
    }
}

fn exchange(listener: &Listener, scenario: &str) {
    let executable = std::env::var_os("NEMO_RELAY_TEST_OPENSHELL_HOOK_CLIENT")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/debug")
                .join(format!(
                    "nemo-relay-openshell-hook-client{}",
                    std::env::consts::EXE_SUFFIX
                ))
        });
    let output = Command::new(executable)
        .args([
            "--endpoint",
            &format!("http://{}", listener.address()),
            "--scenario",
            scenario,
        ])
        .output()
        .expect("build the repository's OpenShell hook-client fixture before running this test");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let result: Json = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(result["scenario"], scenario);
    let action = match scenario {
        "rewrite" => "replace",
        "deny" => "deny",
        "callback-error" | "invalid-decision" => "error",
        _ => "allow",
    };
    assert_eq!(result["action"], action);
    if action == "error" {
        assert_eq!(result["grpc_code"], "FailedPrecondition");
    } else {
        assert!(result["grpc_code"].is_null());
    }
    if scenario == "rewrite" {
        let body: Json = serde_json::from_str(result["replacement"].as_str().unwrap()).unwrap();
        assert_eq!(
            body["metadata"]["relay_smoke_marker"],
            "raw-request-rewritten"
        );
    }
}

#[test]
fn openshell_callback_exchanges_preserve_state_and_recover_after_errors() {
    let (registration, inputs, released) =
        CheckRegistration::new("ffi-openshell-exchanges", CheckBehavior::Inspect);
    let listener = Listener::start(&registration.0, "127.0.0.1:0").unwrap();
    for scenario in [
        "allow",
        "rewrite",
        "deny",
        "callback-error",
        "invalid-decision",
        "allow",
    ] {
        exchange(&listener, scenario);
    }
    let inputs = inputs.lock().unwrap();
    let mut heads = 0;
    let mut bodies = 0;
    for input in inputs.iter() {
        assert_eq!(input["context"]["hook"], "http_request");
        assert!(!input["context"]["request_id"].as_str().unwrap().is_empty());
        assert!(!input["context"]["sandbox_id"].as_str().unwrap().is_empty());
        match input["event"]["phase"].as_str() {
            Some("http_head") => {
                heads += 1;
                assert_eq!(input["state"], json!([]));
            }
            Some("http_body") => {
                bodies += 1;
                assert_eq!(input["state"], json!([42]));
            }
            _ => {}
        }
    }
    assert_eq!((heads, bodies), (6, 3));
    drop(inputs);
    listener.close();
    assert_eq!(released.load(Ordering::SeqCst), 0);
    registration.deregister();
    assert_eq!(released.load(Ordering::SeqCst), 1);
}

#[test]
fn openshell_deregistration_keeps_selected_callbacks_and_releases_each_owner_once() {
    let (registration, _, released) =
        CheckRegistration::new("ffi-openshell-selected", CheckBehavior::Inspect);
    let selected = Listener::start(&registration.0, "127.0.0.1:0").unwrap();
    let address = selected.address();
    assert_eq!(selected.address(), address);
    registration.deregister();
    assert_eq!(released.load(Ordering::SeqCst), 0);
    assert!(Listener::start(&registration.0, "127.0.0.1:0").is_err());
    let (replacement_registration, _, replacement_released) =
        CheckRegistration::new("ffi-openshell-selected", CheckBehavior::Deny);
    let replacement = Listener::start(&replacement_registration.0, "127.0.0.1:0").unwrap();
    exchange(&replacement, "deny");
    exchange(&selected, "allow");
    replacement_registration.deregister();
    assert_eq!(replacement_released.load(Ordering::SeqCst), 0);
    selected.close();
    assert_eq!(released.load(Ordering::SeqCst), 1);
    assert_eq!(replacement_released.load(Ordering::SeqCst), 0);
    replacement.close();
    assert_eq!(replacement_released.load(Ordering::SeqCst), 1);
    let (restarted_registration, _, _) =
        CheckRegistration::new("ffi-openshell-selected", CheckBehavior::Inspect);
    let restarted = Listener::start(&restarted_registration.0, &address).unwrap();
    exchange(&restarted, "allow");
    restarted.close();
}

#[test]
fn openshell_failed_registration_releases_transferred_user_data() {
    let (registration, _, released) =
        CheckRegistration::new("ffi-openshell-registration-errors", CheckBehavior::Inspect);
    for (name, expected) in [
        (ptr::null(), NemoRelayStatus::NullPointer),
        (registration.0.as_ptr(), NemoRelayStatus::AlreadyExists),
    ] {
        let failed_released = Arc::new(AtomicUsize::new(0));
        let state = Box::new(CheckState {
            behavior: CheckBehavior::Inspect,
            inputs: Arc::new(Mutex::new(Vec::new())),
            released: failed_released.clone(),
        });
        assert_eq!(
            unsafe {
                nemo_relay_openshell_register_check(
                    name,
                    check,
                    Box::into_raw(state).cast(),
                    Some(release_check),
                )
            },
            expected
        );
        assert_eq!(failed_released.load(Ordering::SeqCst), 1);
        assert_eq!(released.load(Ordering::SeqCst), 0);
    }
    drop(registration);
    assert_eq!(released.load(Ordering::SeqCst), 1);
}

#[test]
fn openshell_missing_or_malformed_callback_strings_fail_closed() {
    for (name, behavior) in [
        ("ffi-openshell-null-output", CheckBehavior::MissingOutput),
        ("ffi-openshell-invalid-json", CheckBehavior::InvalidJson),
    ] {
        let (registration, inputs, released) = CheckRegistration::new(name, behavior);
        let listener = Listener::start(&registration.0, "127.0.0.1:0").unwrap();
        exchange(&listener, "callback-error");
        assert_eq!(inputs.lock().unwrap().len(), 1);
        registration.deregister();
        listener.close();
        assert_eq!(released.load(Ordering::SeqCst), 1);
    }
}
