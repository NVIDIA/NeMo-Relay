// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Named application traffic checks and the embedded listener's C lifecycle.

use super::*;
use crate::callable::{NemoRelayFreeFn, NemoRelayTrafficCheckCb, traffic_callback};
use nemo_relay_runtime::api::traffic as registry;

/// Owned OpenShell listener. Close it once with `nemo_relay_openshell_middleware_close`.
pub struct FfiOpenShellMiddlewareService(nemo_relay_openshell::RunningService);

/// Register a named callback. Relay takes ownership of user data even on error.
///
/// # Safety
/// The name must be a valid C string. The callback and user data must support
/// concurrent invocation and outlive their registration until the free callback runs.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_relay_register_traffic_check(
    name: *const c_char,
    callback: NemoRelayTrafficCheckCb,
    user_data: *mut libc::c_void,
    free: NemoRelayFreeFn,
) -> NemoRelayStatus {
    clear_last_error();
    let callback = traffic_callback(callback, user_data, free);
    let name = match c_str_to_string(name) {
        Ok(name) => name,
        Err(status) => return status,
    };
    match registry::register_traffic_check(&name, callback) {
        Ok(()) => NemoRelayStatus::Ok,
        Err(error) => status_from_error(&error),
    }
}

/// Remove the application callback from future listeners.
///
/// # Safety
/// The name must be a valid C string.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_relay_deregister_traffic_check(
    name: *const c_char,
) -> NemoRelayStatus {
    clear_last_error();
    let name = match c_str_to_string(name) {
        Ok(name) => name,
        Err(status) => return status,
    };
    match registry::deregister_traffic_check(&name) {
        Ok(_) => NemoRelayStatus::Ok,
        Err(error) => status_from_error(&error),
    }
}

/// Start an OpenShell listener with the registered callbacks selected by config JSON.
///
/// # Safety
/// Both input pointers must be valid C strings and out must be writable.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_relay_openshell_middleware_start(
    address: *const c_char,
    config: *const c_char,
    out: *mut *mut FfiOpenShellMiddlewareService,
) -> NemoRelayStatus {
    clear_last_error();
    if out.is_null() {
        return NemoRelayStatus::NullPointer;
    }
    unsafe { *out = std::ptr::null_mut() };
    let address = match c_str_to_string(address) {
        Ok(address) => address,
        Err(status) => return status,
    };
    let config = match c_str_to_string(config) {
        Ok(config) => config,
        Err(status) => return status,
    };
    let result = async move {
        let address = address
            .parse::<std::net::SocketAddr>()
            .map_err(|error| FlowError::InvalidArgument(error.to_string()))?;
        let config = serde_json::from_str(&config)
            .map_err(|error| FlowError::InvalidArgument(error.to_string()))?;
        nemo_relay_openshell::start(address, config).await
    };
    match block_on(result) {
        Ok(service) => {
            unsafe { *out = Box::into_raw(Box::new(FfiOpenShellMiddlewareService(service))) };
            NemoRelayStatus::Ok
        }
        Err(error) => status_from_error(&error),
    }
}

/// Get the bound address as an owned Relay string.
///
/// # Safety
/// The pointer must address a live service. Free the result with `nemo_relay_string_free`.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_relay_openshell_middleware_address(
    service: *const FfiOpenShellMiddlewareService,
) -> *mut c_char {
    match unsafe { service.as_ref() } {
        Some(service) => str_to_c_string(&service.0.address().to_string()),
        None => std::ptr::null_mut(),
    }
}

/// Shut down the listener and consume the service handle.
///
/// # Safety
/// Pass the live handle at most once and exclude concurrent access to it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn nemo_relay_openshell_middleware_close(
    service: *mut FfiOpenShellMiddlewareService,
) -> NemoRelayStatus {
    clear_last_error();
    if service.is_null() {
        return NemoRelayStatus::NullPointer;
    }
    let service = unsafe { Box::from_raw(service) };
    match block_on(service.0.shutdown()) {
        Ok(()) => NemoRelayStatus::Ok,
        Err(error) => status_from_error(&error),
    }
}
