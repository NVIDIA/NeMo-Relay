// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(clippy::type_complexity)]
//! C function pointer typedefs and wrapper functions for FFI callbacks.
//!
//! This module defines the callback signatures used by the C API for tool and
//! LLM guardrails, intercepts, execution functions, and event subscribers. Each
//! `pub type` alias corresponds to a C function pointer that appears in the
//! generated `nemo_relay.h` header.
//!
//! The `wrap_*` functions convert C callbacks (with opaque `user_data` pointers)
//! into Rust closures that the core runtime can invoke. Registry-stored
//! callbacks return `Arc`-backed closures, while one-shot or mutable callback
//! shapes remain boxed. Each wrapper captures the user data and its optional
//! free function in an `Arc<UserData>` so the closure is `Send + Sync` and the
//! free function is called exactly once when all references are dropped.

use std::collections::BTreeMap;
use std::ffi::{CStr, CString};
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

use libc::c_char;
use nemo_relay_runtime::api::runtime::{
    EventMetadataInjectorFn, EventSanitizeFn, EventSubscriberFn, LlmCodecIdentity, LlmCollectorFn,
    LlmConditionalFn, LlmExecutionContext, LlmExecutionFn, LlmExecutionNextFn,
    LlmFallibleFinalizerFn, LlmJsonStream, LlmRequestInterceptFn, LlmSanitizeRequestContext,
    LlmSanitizeRequestFn, LlmSanitizeResponseContext, LlmSanitizeResponseFn, LlmStreamExecutionFn,
    LlmStreamExecutionNextFn, ToolConditionalFn, ToolExecutionContext, ToolExecutionFn,
    ToolExecutionNextFn, ToolInterceptFn, ToolSanitizeFn,
};
use serde_json::Value as Json;
use tokio_stream::StreamExt;

use nemo_relay_runtime::api::event::{Event, EventSanitizeFields};
use nemo_relay_runtime::api::llm::{LlmRequest, LlmRequestInterceptOutcome};
use nemo_relay_runtime::api::tool::{ToolExecutionInterceptOutcome, ToolExecutionResult};
use nemo_relay_types::codec::request::AnnotatedLlmRequest as AnnotatedLLMRequest;
use nemo_relay_types::codec::traits::LlmCodec;
use nemo_relay_types::error::{FlowError, Result};

use crate::convert::json_to_c_string;
use crate::error::{
    NemoRelayStatus, callback_cause_ids, clear_last_error, flow_error_with_callback_causes,
    last_error_as_flow_error, last_error_message, set_last_error, status_from_error,
};
use crate::types::{FfiEvent, FfiLLMRequest, FfiPluginContext};

// ---------------------------------------------------------------------------
// Callback typedefs (mirrored in the C header)
// ---------------------------------------------------------------------------

/// Optional destructor for user data passed to callbacks.
/// Called when the runtime no longer needs the associated callback.
///
/// Middleware callbacks may run concurrently on Relay runtime or publication
/// threads. Callers must keep `user_data` valid and thread-safe until this
/// destructor runs.
pub type NemoRelayFreeFn = Option<unsafe extern "C" fn(user_data: *mut libc::c_void)>;

/// Callback for tool request/response sanitization guardrails and intercepts.
/// Receives tool name and arguments as JSON, returns sanitized arguments as JSON.
/// Allocate the returned string with `nemo_relay_string_clone`.
pub type NemoRelayToolSanitizeCb = unsafe extern "C" fn(
    user_data: *mut libc::c_void,
    name: *const c_char,
    args_json: *const c_char,
) -> *mut c_char;

/// Callback for tool conditional execution guardrails.
/// Receives tool name and arguments as JSON.
/// Returns NULL to allow execution, or an error message string to reject.
pub type NemoRelayToolConditionalCb = unsafe extern "C" fn(
    user_data: *mut libc::c_void,
    name: *const c_char,
    args_json: *const c_char,
) -> *mut c_char;

/// Callback for a conditional middleware guardrail. `kinds_json` is a JSON
/// array of configured runtime-registration kind strings. `kinds_json` and
/// `registration_name` are borrowed for the callback invocation only. Returns
/// NULL to enable the target or a reason string allocated compatibly with
/// `nemo_relay_string_free` to disable it. Ownership of a non-null return value
/// transfers to Relay.
pub type NemoRelayConditionalMiddlewareGuardrailCb = Option<
    unsafe extern "C" fn(
        user_data: *mut libc::c_void,
        kinds_json: *const c_char,
        registration_name: *const c_char,
    ) -> *mut c_char,
>;

type FfiConditionalMiddlewareGuardrailFn = unsafe extern "C" fn(
    user_data: *mut libc::c_void,
    kinds_json: *const c_char,
    registration_name: *const c_char,
) -> *mut c_char;

/// Wrap a C conditional middleware guardrail callback for the core runtime.
pub fn wrap_conditional_middleware_guardrail_fn(
    cb: FfiConditionalMiddlewareGuardrailFn,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> nemo_relay_runtime::api::runtime::ConditionalMiddlewareGuardrailFn {
    let ud = make_user_data(user_data, free_fn);
    Arc::new(move |kinds, registration_name| {
        clear_last_error();
        let kinds = kinds.iter().map(|kind| kind.as_str()).collect::<Vec<_>>();
        let c_kinds = json_to_c_string(&serde_json::to_value(kinds).unwrap_or_default());
        let c_name = CString::new(registration_name).unwrap_or_default();
        let result_ptr = unsafe { cb(ud.ptr, c_kinds, c_name.as_ptr()) };
        unsafe { nemo_relay_string_free_internal(c_kinds) };
        if result_ptr.is_null() {
            return last_error_message();
        }
        let result = ptr_to_opt_string(result_ptr);
        unsafe { nemo_relay_string_free_internal(result_ptr) };
        result
    })
}

/// Callback for tool execution (default callable). Receives arguments as JSON
/// and returns a serialized `ToolExecutionResult` with required `result` and
/// optional `annotation` fields. Allocate the returned string with
/// `nemo_relay_string_clone`.
pub type NemoRelayToolExecCb =
    unsafe extern "C" fn(user_data: *mut libc::c_void, args_json: *const c_char) -> *mut c_char;

/// Runtime-provided "next" callback for tool execution middleware chain.
/// Call this from an intercept to invoke the next layer (or original function).
/// The returned string contains a serialized `ToolExecutionResult`.
/// `next_ctx` is borrowed and valid only until the intercept callback returns;
/// callers must not retain it or invoke `next_fn` asynchronously. The returned
/// string belongs to the caller and must be released with
/// `nemo_relay_string_free`.
pub type NemoRelayToolExecNextFn =
    unsafe extern "C" fn(args_json: *const c_char, next_ctx: *mut libc::c_void) -> *mut c_char;

/// Callback for tool execution intercepts. Receives arguments as JSON plus
/// a `next` callback and its context. Call `next_fn(args, next_ctx)` to invoke
/// the next layer in the middleware chain, or return directly to short-circuit.
/// The `result` and optional `annotation` fields are passed to the remaining
/// middleware and application;
/// `pending_marks` are Relay-owned lifecycle metadata emitted after the
/// tool-end event and are not included in the application-visible result.
/// The returned JSON must contain a `result` field and may contain `annotation`
/// and `pending_marks` fields. Allocate the returned string with
/// `nemo_relay_string_clone`.
/// Ownership transfers to Relay when the callback returns; the callback must
/// not free or reuse the string afterward, and Relay frees it exactly once.
/// Tool execution intercept callback receiving the full call context.
///
/// `context_json` is a JSON object with `tool_name`, `args`, and
/// `tool_call_id` fields. `tool_call_id` is `null` when the managed tool call
/// did not record one. New context fields may be added to this object without
/// another ABI change, so callbacks must ignore unknown fields.
///
/// The returned JSON must contain a `result` field and may contain `annotation`
/// and `pending_marks`; ownership transfers to Relay on return.
pub type NemoRelayToolExecInterceptCb = unsafe extern "C" fn(
    user_data: *mut libc::c_void,
    context_json: *const c_char,
    next_fn: NemoRelayToolExecNextFn,
    next_ctx: *mut libc::c_void,
) -> *mut c_char;

/// Codec identity kind supplied to an LLM sanitizer.
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NemoRelayLlmSanitizeCodecKind {
    /// No codec was active.
    None = 0,
    /// A Relay built-in codec was active.
    BuiltIn = 1,
    /// A runtime-registered codec was active.
    Runtime = 2,
    /// A codec was active but has no registered identity.
    Opaque = 3,
}

/// Request codec context shared by LLM sanitizer and execution callbacks.
/// `codec_id` is null for `None` and `Opaque`, and is valid only for the
/// duration of the callback.
#[repr(C)]
pub struct NemoRelayLlmSanitizeRequestContext {
    /// Kind of active codec identity.
    pub codec_kind: NemoRelayLlmSanitizeCodecKind,
    /// Built-in or runtime codec ID, when applicable.
    pub codec_id: *const c_char,
    /// Borrowed request codec capability, or null when no codec is active.
    pub codec: *const crate::types::FfiLlmSanitizeRequestCodec,
}

/// Response codec context shared by LLM sanitizer and execution callbacks.
#[repr(C)]
pub struct NemoRelayLlmSanitizeResponseContext {
    /// Kind of active codec identity.
    pub codec_kind: NemoRelayLlmSanitizeCodecKind,
    /// Built-in or runtime codec ID, when applicable.
    pub codec_id: *const c_char,
    /// Borrowed response codec capability, or null when no codec is active.
    pub codec: *const crate::types::FfiLlmSanitizeResponseCodec,
}

/// Request codec context exposed to an LLM execution intercept.
pub type NemoRelayLlmRequestContext = NemoRelayLlmSanitizeRequestContext;

/// Response codec context exposed to an LLM execution intercept.
pub type NemoRelayLlmResponseContext = NemoRelayLlmSanitizeResponseContext;

/// Directional codec context supplied to an LLM execution intercept.
///
/// `request_codec` is always present. `response_codec` is non-null for unary
/// execution and null for streaming execution, where Relay has no completed
/// response to decode. Pointers reachable from this value are borrowed and
/// valid only until the intercept callback returns.
#[repr(C)]
pub struct NemoRelayLlmExecutionContext {
    /// Borrowed LLM application context JSON, or null when omitted.
    pub execution_context_json: *const c_char,
    /// Active request codec identity and capability.
    pub request_codec: NemoRelayLlmRequestContext,
    /// Active unary-response codec context, or null for streaming execution.
    pub response_codec: *const NemoRelayLlmResponseContext,
    /// Borrowed capability for recording optimization evidence on this call.
    pub optimization_recorder: *const crate::types::FfiLlmOptimizationRecorder,
}

/// LLM request sanitizer. It receives the request first and its codec context
/// second. Return null to omit the observability payload. The request is
/// borrowed, but returning that same pointer is supported as a pass-through.
/// Any other non-null result transfers ownership to Relay.
pub type NemoRelayLlmSanitizeRequestCb = unsafe extern "C" fn(
    user_data: *mut libc::c_void,
    request: *const FfiLLMRequest,
    context: NemoRelayLlmSanitizeRequestContext,
) -> *mut FfiLLMRequest;

/// LLM response sanitizer. It receives response JSON first and its codec
/// context second. Return null to omit the observability payload. The response
/// is borrowed, but returning that same pointer is supported as a pass-through.
/// Any other non-null result transfers ownership to Relay.
pub type NemoRelayLlmSanitizeResponseCb = unsafe extern "C" fn(
    user_data: *mut libc::c_void,
    response_json: *const c_char,
    context: NemoRelayLlmSanitizeResponseContext,
) -> *mut c_char;

/// Callback for LLM conditional execution guardrails.
/// Returns NULL to allow execution, or an error message string to reject.
pub type NemoRelayLlmConditionalCb = unsafe extern "C" fn(
    user_data: *mut libc::c_void,
    request: *const FfiLLMRequest,
) -> *mut c_char;

/// Callback for LLM execution (default callable). Receives a native JSON C string,
/// returns the response as a JSON C string.
pub type NemoRelayLlmExecCb =
    unsafe extern "C" fn(user_data: *mut libc::c_void, native_json: *const c_char) -> *mut c_char;

/// Nullable version of [`NemoRelayLlmExecCb`]. Pass null to omit this callback.
pub type NemoRelayOptionalLlmExecCb = Option<
    unsafe extern "C" fn(user_data: *mut libc::c_void, native_json: *const c_char) -> *mut c_char,
>;

/// Runtime-provided "next" callback for LLM execution middleware chain.
/// Takes a native JSON C string, returns a response JSON C string.
/// `next_ctx` is borrowed and valid only until the intercept callback returns;
/// callers must not retain it or invoke `next_fn` asynchronously. The returned
/// string belongs to the caller and must be released with
/// `nemo_relay_string_free`.
pub type NemoRelayLlmExecNextFn =
    unsafe extern "C" fn(native_json: *const c_char, next_ctx: *mut libc::c_void) -> *mut c_char;

/// Callback for LLM execution intercepts with middleware chain support.
/// Receives the managed LLM call name, native JSON C string, execution context,
/// plus a `next` callback and its context.
pub type NemoRelayLlmExecInterceptCb = unsafe extern "C" fn(
    user_data: *mut libc::c_void,
    name: *const c_char,
    native_json: *const c_char,
    context: NemoRelayLlmExecutionContext,
    next_fn: NemoRelayLlmExecNextFn,
    next_ctx: *mut libc::c_void,
) -> *mut c_char;

/// Nullable version of [`NemoRelayLlmExecInterceptCb`]. Pass null to omit this callback.
pub type NemoRelayOptionalLlmExecInterceptCb = Option<
    unsafe extern "C" fn(
        user_data: *mut libc::c_void,
        name: *const c_char,
        native_json: *const c_char,
        context: NemoRelayLlmExecutionContext,
        next_fn: NemoRelayLlmExecNextFn,
        next_ctx: *mut libc::c_void,
    ) -> *mut c_char,
>;

/// Callback for event subscribers. Invoked on each lifecycle event emitted by
/// the runtime. The `FfiEvent` pointer is only valid for the duration of the call.
pub type NemoRelayEventSubscriberCb =
    unsafe extern "C" fn(user_data: *mut libc::c_void, event: *const FfiEvent);

/// Callback for event metadata injection.
///
/// The returned string must contain a JSON object whose properties are proposed
/// metadata additions. It transfers to Relay and is freed exactly once. Return
/// null after setting the last error message to report a callback failure.
pub type NemoRelayEventMetadataInjectorCb = Option<
    unsafe extern "C" fn(user_data: *mut libc::c_void, event: *const FfiEvent) -> *mut c_char,
>;

type FfiEventMetadataInjectorFn =
    unsafe extern "C" fn(user_data: *mut libc::c_void, event: *const FfiEvent) -> *mut c_char;

/// Callback for mark and scope event sanitizers.
/// The returned JSON string transfers to Relay and is freed exactly once.
pub type NemoRelayEventSanitizeCb = unsafe extern "C" fn(
    user_data: *mut libc::c_void,
    event: *const FfiEvent,
    fields_json: *const c_char,
) -> *mut c_char;

/// Callback for Codec decode: translates an opaque `FfiLLMRequest` into
/// an `AnnotatedLLMRequest` JSON string. Returns a heap-allocated C string
/// on success, or null on error (after setting the last error message).
pub type NemoRelayCodecDecodeCb = unsafe extern "C" fn(
    user_data: *mut libc::c_void,
    request: *const FfiLLMRequest,
) -> *mut c_char;

/// Nullable version of [`NemoRelayCodecDecodeCb`] for use as an optional
/// parameter in FFI execute functions. Supply decode and encode together, or
/// pass null for both. Use a request codec handle or this callback pair, never both.
pub type NemoRelayCodecDecodeFn = Option<
    unsafe extern "C" fn(
        user_data: *mut libc::c_void,
        request: *const FfiLLMRequest,
    ) -> *mut c_char,
>;

/// Callback for Codec encode: merges structured changes back into opaque
/// request content. Receives the annotated request as a JSON C string and
/// the original `FfiLLMRequest`. Returns a heap-allocated JSON C string
/// representing the new `LlmRequest` content on success, or null on error.
pub type NemoRelayCodecEncodeCb = unsafe extern "C" fn(
    user_data: *mut libc::c_void,
    annotated_json: *const c_char,
    original_request: *const FfiLLMRequest,
) -> *mut c_char;

/// Nullable version of [`NemoRelayCodecEncodeCb`] for use as an optional
/// parameter in FFI execute functions. Supply decode and encode together, or
/// pass null for both. Use a request codec handle or this callback pair, never both.
pub type NemoRelayCodecEncodeFn = Option<
    unsafe extern "C" fn(
        user_data: *mut libc::c_void,
        annotated_json: *const c_char,
        original_request: *const FfiLLMRequest,
    ) -> *mut c_char,
>;

/// C callback type for LLM request intercepts with unified annotated-aware
/// signature. Receives the intercept name, the opaque `FfiLLMRequest`, and
/// optionally the annotated request as a JSON C string (null if no Codec
/// resolved). Writes one owned canonical outcome JSON string to
/// `out_outcome_json`. Any non-null string written there must be allocated by
/// `nemo_relay_llm_request_intercept_outcome_json_new` or by an allocation
/// compatible with `nemo_relay_string_free`. Ownership transfers to Relay
/// when the callback returns; the callback must not free or reuse the string
/// afterward. Relay frees it exactly once, even when the callback returns an
/// error status. With a Codec, the outcome must preserve request content and
/// return the annotation; only request headers and annotation fields are
/// writable. Returns `NemoRelayStatus`.
pub type NemoRelayLlmRequestInterceptCb = unsafe extern "C" fn(
    user_data: *mut libc::c_void,
    name: *const c_char,
    request: *const FfiLLMRequest,
    annotated_json: *const c_char,
    out_outcome_json: *mut *mut c_char,
) -> NemoRelayStatus;

/// Callback for collecting intercepted stream chunks. Invoked with each chunk
/// (after stream execution intercepts have been applied) as a null-terminated
/// C string. The string is only valid for the duration of the call. Non-zero
/// ends the stream.
pub type NemoRelayCollectorCb =
    unsafe extern "C" fn(user_data: *mut libc::c_void, chunk: *const c_char) -> i32;

/// Nullable version of [`NemoRelayCollectorCb`]. Pass null to omit this callback.
pub type NemoRelayOptionalCollectorCb =
    Option<unsafe extern "C" fn(user_data: *mut libc::c_void, chunk: *const c_char) -> i32>;

/// Callback for finalizing a collected stream. Invoked once when the stream is
/// exhausted or closed early. Must return a JSON C string representing the
/// aggregated response. Allocate the returned string with `nemo_relay_string_clone`.
/// The runtime frees the result.
pub type NemoRelayFinalizerCb = unsafe extern "C" fn(user_data: *mut libc::c_void) -> *mut c_char;

/// Nullable version of [`NemoRelayFinalizerCb`]. Pass null to omit this callback.
pub type NemoRelayOptionalFinalizerCb =
    Option<unsafe extern "C" fn(user_data: *mut libc::c_void) -> *mut c_char>;

/// Callback for plugin validation.
/// Receives plugin config JSON and returns a JSON array of diagnostics.
pub type NemoRelayPluginValidateCb = unsafe extern "C" fn(
    user_data: *mut libc::c_void,
    plugin_config_json: *const c_char,
) -> *mut c_char;

/// Nullable version of [`NemoRelayPluginValidateCb`]. Pass null to omit this callback.
pub type NemoRelayOptionalPluginValidateCb = Option<
    unsafe extern "C" fn(
        user_data: *mut libc::c_void,
        plugin_config_json: *const c_char,
    ) -> *mut c_char,
>;

/// Callback for plugin registration.
/// Receives plugin config JSON and a plugin context pointer that is
/// only valid for the duration of the call.
pub type NemoRelayPluginRegisterCb = unsafe extern "C" fn(
    user_data: *mut libc::c_void,
    plugin_config_json: *const c_char,
    ctx: *mut FfiPluginContext,
) -> NemoRelayStatus;

// ---------------------------------------------------------------------------
// Shared user_data wrapper (ensures cleanup)
// ---------------------------------------------------------------------------

/// RAII wrapper around a C user-data pointer and its associated free function.
/// Ensures the free function is called exactly once when dropped.
pub(crate) struct UserData {
    ptr: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
}

impl UserData {
    pub(crate) fn new(ptr: *mut libc::c_void, free_fn: NemoRelayFreeFn) -> Self {
        Self { ptr, free_fn }
    }
    pub(crate) fn into_parts(mut self) -> (*mut libc::c_void, NemoRelayFreeFn) {
        (self.ptr, self.free_fn.take())
    }
}

unsafe impl Send for UserData {}
unsafe impl Sync for UserData {}

impl Drop for UserData {
    fn drop(&mut self) {
        if let Some(free) = self.free_fn {
            unsafe { free(self.ptr) };
        }
    }
}

fn make_user_data(
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> std::sync::Arc<UserData> {
    std::sync::Arc::new(UserData {
        ptr: user_data,
        free_fn,
    })
}

// ---------------------------------------------------------------------------
// Wrapper functions: C callback -> core trait objects
// ---------------------------------------------------------------------------

/// Wrap a C tool sanitize callback into a Rust closure for use by the core runtime.
pub fn wrap_tool_sanitize_fn(
    cb: NemoRelayToolSanitizeCb,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> ToolSanitizeFn {
    let ud = make_user_data(user_data, free_fn);
    Arc::new(move |name: String, args: Json| {
        let ud = ud.clone();
        Box::pin(async move {
            clear_last_error();
            let c_name = CString::new(name).unwrap_or_default();
            let c_args = json_to_c_string(&args);
            let result_ptr = unsafe { cb(ud.ptr, c_name.as_ptr(), c_args) };
            unsafe { nemo_relay_string_free_internal(c_args) };
            let result = json_result_from_ptr(result_ptr, "tool sanitize callback returned null");
            unsafe { nemo_relay_string_free_internal(result_ptr) };
            result
        })
    })
}

/// Wrap a C tool conditional callback into a Rust closure for use by the core runtime.
pub fn wrap_tool_conditional_fn(
    cb: NemoRelayToolConditionalCb,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> ToolConditionalFn {
    let ud = make_user_data(user_data, free_fn);
    Arc::new(move |name: String, args: Json| {
        let ud = ud.clone();
        Box::pin(async move {
            clear_last_error();
            let c_name = CString::new(name).unwrap_or_default();
            let c_args = json_to_c_string(&args);
            let result_ptr = unsafe { cb(ud.ptr, c_name.as_ptr(), c_args) };
            unsafe { nemo_relay_string_free_internal(c_args) };
            let result = if result_ptr.is_null() {
                match last_error_message() {
                    Some(message) => Err(last_error_as_flow_error(&message)),
                    None => Ok(None),
                }
            } else {
                Ok(ptr_to_opt_string(result_ptr))
            };
            unsafe { nemo_relay_string_free_internal(result_ptr) };
            result
        })
    })
}

/// Wrap a C tool request intercept callback into a Rust closure for use by the core runtime.
pub fn wrap_tool_request_intercept_fn(
    cb: NemoRelayToolSanitizeCb,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> ToolInterceptFn {
    let ud = make_user_data(user_data, free_fn);
    Arc::new(move |name: String, args: Json| {
        let ud = ud.clone();
        Box::pin(async move {
            clear_last_error();
            let c_name = CString::new(name).unwrap_or_default();
            let c_args = json_to_c_string(&args);
            let result_ptr = unsafe { cb(ud.ptr, c_name.as_ptr(), c_args) };
            unsafe { nemo_relay_string_free_internal(c_args) };
            let result =
                json_result_from_ptr(result_ptr, "tool request intercept callback returned null");
            unsafe { nemo_relay_string_free_internal(result_ptr) };
            result
        })
    })
}

/// Wrap a C tool execution callback into an async Rust closure.
pub fn wrap_tool_exec_fn(
    cb: NemoRelayToolExecCb,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> Box<
    dyn Fn(Json) -> Pin<Box<dyn Future<Output = Result<ToolExecutionResult>> + Send>> + Send + Sync,
> {
    let ud = make_user_data(user_data, free_fn);
    Box::new(move |args: Json| {
        let ud = ud.clone();
        Box::pin(async move {
            clear_last_error();
            let c_args = json_to_c_string(&args);
            let result_ptr = unsafe { cb(ud.ptr, c_args) };
            unsafe { nemo_relay_string_free_internal(c_args) };
            let result = json_result_from_ptr(result_ptr, "tool execution callback failed")
                .and_then(|value| {
                    serde_json::from_value::<ToolExecutionResult>(value).map_err(|error| {
                        FlowError::Internal(format!("invalid tool execution result JSON: {error}"))
                    })
                });
            unsafe { nemo_relay_string_free_internal(result_ptr) };
            result
        })
    })
}

/// Wrap a C tool execution intercept callback into a [`ToolExecutionFn`].
///
/// The wrapper packages the Rust `ToolExecutionNextFn` into a C-callable
/// `(next_fn, next_ctx)` pair and passes both to the C intercept callback. The
/// callback must return a serialized [`ToolExecutionInterceptOutcome`].
pub fn wrap_tool_exec_intercept_fn(
    cb: NemoRelayToolExecInterceptCb,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> ToolExecutionFn {
    let ud = make_user_data(user_data, free_fn);
    Arc::new(
        move |context: ToolExecutionContext, next: ToolExecutionNextFn| {
            let ud = ud.clone();
            Box::pin(async move {
                let mut context_json = serde_json::json!({
                    "tool_name": context.tool_name(),
                    "args": context.args(),
                    "tool_call_id": context.tool_call_id(),
                });
                // The JSON callback envelope is extensible without changing
                // its C signature. Keep invocation-only context separate from
                // tool arguments and omit it for existing context-free calls.
                if let Some(execution_context) = context.execution_context() {
                    context_json["execution_context"] = execution_context.to_json();
                }
                call_tool_exec_intercept_cb(cb, ud, context_json, next).await
            })
        },
    )
}

/// Invoke a C tool execution intercept callback and decode its outcome.
///
/// `primary` is the serialized tool execution context passed to the callback.
async fn call_tool_exec_intercept_cb(
    cb: NemoRelayToolExecInterceptCb,
    ud: std::sync::Arc<UserData>,
    primary: Json,
    next: ToolExecutionNextFn,
) -> Result<ToolExecutionInterceptOutcome> {
    {
        {
            // Package the Rust next fn into an FFI-safe pair
            let next_box = Box::new(next);
            let next_ctx = Box::into_raw(next_box) as *mut libc::c_void;

            /// C trampoline that calls the boxed Rust next fn
            unsafe extern "C" fn tool_next_trampoline(
                args_json: *const c_char,
                next_ctx: *mut libc::c_void,
            ) -> *mut c_char {
                let next_arc = unsafe { &*(next_ctx as *const ToolExecutionNextFn) };
                let next = next_arc.clone();
                let args = if args_json.is_null() {
                    Json::Null
                } else {
                    let s = unsafe { CStr::from_ptr(args_json) }.to_string_lossy();
                    serde_json::from_str(&s).unwrap_or(Json::Null)
                };
                // Use block_in_place to allow nested block_on within the
                // multi-threaded tokio runtime (the outer block_on in
                // nemo_relay_tool_call_execute already occupies this worker).
                let handle = tokio::runtime::Handle::current();
                let result = tokio::task::block_in_place(|| handle.block_on(next(args)));
                match result {
                    Ok(execution_result) => match serde_json::to_value(execution_result) {
                        Ok(json) => json_to_c_string(&json),
                        Err(error) => {
                            set_last_error(&format!(
                                "failed to serialize tool execution result: {error}"
                            ));
                            std::ptr::null_mut()
                        }
                    },
                    Err(e) => {
                        status_from_error(&e);
                        std::ptr::null_mut()
                    }
                }
            }

            let c_args = json_to_c_string(&primary);
            clear_last_error();
            let result_ptr = unsafe { cb(ud.ptr, c_args, tool_next_trampoline, next_ctx) };
            unsafe { drop(Box::from_raw(next_ctx as *mut ToolExecutionNextFn)) };
            unsafe { nemo_relay_string_free_internal(c_args) };
            let outcome_json =
                json_result_from_ptr(result_ptr, "tool execution intercept callback failed");
            unsafe { nemo_relay_string_free_internal(result_ptr) };
            let outcome_json = outcome_json?;
            serde_json::from_value::<ToolExecutionInterceptOutcome>(outcome_json).map_err(|error| {
                FlowError::Internal(format!(
                    "invalid tool execution intercept outcome JSON: {error}"
                ))
            })
        }
    }
}

/// Wrap a C LLM execution intercept callback.
pub fn wrap_llm_exec_intercept_fn(
    cb: NemoRelayLlmExecInterceptCb,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> LlmExecutionFn {
    let ud = make_user_data(user_data, free_fn);
    Arc::new(
        move |name: &str,
              request: LlmRequest,
              context: LlmExecutionContext,
              next: LlmExecutionNextFn| {
            let ud = ud.clone();
            let c_name = CString::new(name).unwrap_or_default();
            Box::pin(async move {
                let next_box = Box::new(next);
                let next_ctx = Box::into_raw(next_box) as *mut libc::c_void;

                /// C trampoline that calls the boxed Rust next fn.
                /// Takes a JSON string representing an LlmRequest, deserializes it,
                /// and calls the Rust LlmExecutionNextFn.
                unsafe extern "C" fn llm_next_trampoline(
                    native_json: *const c_char,
                    next_ctx: *mut libc::c_void,
                ) -> *mut c_char {
                    let next_arc = unsafe { &*(next_ctx as *const LlmExecutionNextFn) };
                    let next = next_arc.clone();
                    let request = if native_json.is_null() {
                        LlmRequest {
                            headers: serde_json::Map::new(),
                            content: Json::Null,
                        }
                    } else {
                        let s = unsafe { CStr::from_ptr(native_json) }.to_string_lossy();
                        serde_json::from_str::<LlmRequest>(&s).unwrap_or(LlmRequest {
                            headers: serde_json::Map::new(),
                            content: Json::Null,
                        })
                    };
                    let handle = tokio::runtime::Handle::current();
                    let result = tokio::task::block_in_place(|| handle.block_on(next(request)));
                    match result {
                        Ok(json) => json_to_c_string(&json),
                        Err(e) => {
                            status_from_error(&e);
                            std::ptr::null_mut()
                        }
                    }
                }

                let request_json = serde_json::to_value(&request).unwrap_or(Json::Null);
                let c_request = json_to_c_string(&request_json);
                clear_last_error();
                let result_ptr =
                    match with_ffi_llm_execution_context(&context, |ffi_context| unsafe {
                        cb(
                            ud.ptr,
                            c_name.as_ptr(),
                            c_request,
                            ffi_context,
                            llm_next_trampoline,
                            next_ctx,
                        )
                    }) {
                        Ok(result) => result,
                        Err(error) => {
                            unsafe { drop(Box::from_raw(next_ctx as *mut LlmExecutionNextFn)) };
                            unsafe { nemo_relay_string_free_internal(c_request) };
                            return Err(error);
                        }
                    };
                unsafe { drop(Box::from_raw(next_ctx as *mut LlmExecutionNextFn)) };
                unsafe { nemo_relay_string_free_internal(c_request) };
                let result =
                    json_result_from_ptr(result_ptr, "LLM execution intercept callback failed");
                unsafe { nemo_relay_string_free_internal(result_ptr) };
                result
            })
        },
    )
}

/// Create an owned stream source for a provider invocation. Ownership transfers
/// to Relay on return. Return null and set the last error to report failure.
pub type NemoRelayLlmStreamExecCb = unsafe extern "C" fn(
    user_data: *mut libc::c_void,
    request_json: *const c_char,
) -> *mut crate::api::FfiLlmStreamSource;

/// Nullable version of [`NemoRelayLlmStreamExecCb`]. Pass null to omit this callback.
pub type NemoRelayOptionalLlmStreamExecCb = Option<
    unsafe extern "C" fn(
        user_data: *mut libc::c_void,
        request_json: *const c_char,
    ) -> *mut crate::api::FfiLlmStreamSource,
>;
/// Invoke the rest of a streaming chain. The continuation expires on callback return.
/// The returned source is owned and can outlive that callback.
pub type NemoRelayLlmStreamExecNextFn = unsafe extern "C" fn(
    request_json: *const c_char,
    next_context: *mut libc::c_void,
)
    -> *mut crate::api::FfiLlmStreamSource;
/// Transform a complete stream. Return the owned continuation source or an owned
/// replacement source. Never free or reuse a source after returning it to Relay.
pub type NemoRelayLlmStreamExecInterceptCb =
    unsafe extern "C" fn(
        user_data: *mut libc::c_void,
        name: *const c_char,
        request_json: *const c_char,
        context: NemoRelayLlmExecutionContext,
        next: NemoRelayLlmStreamExecNextFn,
        next_context: *mut libc::c_void,
    ) -> *mut crate::api::FfiLlmStreamSource;

/// Nullable version of [`NemoRelayLlmStreamExecInterceptCb`]. Pass null to omit this callback.
pub type NemoRelayOptionalLlmStreamExecInterceptCb = Option<
    unsafe extern "C" fn(
        user_data: *mut libc::c_void,
        name: *const c_char,
        request_json: *const c_char,
        context: NemoRelayLlmExecutionContext,
        next: NemoRelayLlmStreamExecNextFn,
        next_context: *mut libc::c_void,
    ) -> *mut crate::api::FfiLlmStreamSource,
>;

pub(crate) fn wrap_llm_stream_source_fn(
    cb: NemoRelayLlmStreamExecCb,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> LlmStreamExecutionNextFn {
    let data = make_user_data(user_data, free_fn);
    Arc::new(move |request| {
        let data = data.clone();
        Box::pin(async move {
            let request = json_to_c_string(&serde_json::to_value(request).unwrap_or(Json::Null));
            clear_last_error();
            let source = unsafe { cb(data.ptr, request) };
            unsafe { nemo_relay_string_free_internal(request) };
            unsafe { crate::api::stream_source::into_native(source) }
        })
    })
}

pub(crate) fn wrap_llm_stream_source_intercept_fn(
    cb: NemoRelayLlmStreamExecInterceptCb,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> LlmStreamExecutionFn {
    let data = make_user_data(user_data, free_fn);
    Arc::new(move |name, request, context, next| {
        let data = data.clone();
        let name = CString::new(name).unwrap_or_default();
        Box::pin(async move {
            unsafe extern "C" fn invoke(
                request: *const c_char,
                context: *mut libc::c_void,
            ) -> *mut crate::api::FfiLlmStreamSource {
                unsafe { crate::api::nemo_relay_stream_continuation_call(context.cast(), request) }
            }
            let request = json_to_c_string(&serde_json::to_value(request).unwrap_or(Json::Null));
            let mut next = crate::api::FfiLlmStreamContinuation::capture(next);
            clear_last_error();
            let output = with_ffi_llm_execution_context(&context, |context| unsafe {
                cb(
                    data.ptr,
                    name.as_ptr(),
                    request,
                    context,
                    invoke,
                    std::ptr::from_mut(&mut next).cast(),
                )
            });
            unsafe { nemo_relay_string_free_internal(request) };
            unsafe { crate::api::stream_source::into_native(output?) }
        })
    })
}

/// Wrap a C LLM stream execution intercept callback.
/// The single-value callback transforms the first item. An invoked continuation's
/// remaining items and explicit cleanup are preserved. Full stream callbacks
/// use `wrap_llm_stream_source_intercept_fn`.
struct LegacyStreamNext {
    next: LlmStreamExecutionNextFn,
    tail: std::sync::Mutex<Option<LlmJsonStream>>,
}

/// Adapt a single-value interceptor while retaining the remaining upstream chunks.
pub fn wrap_llm_stream_exec_intercept_fn(
    cb: NemoRelayLlmExecInterceptCb,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> LlmStreamExecutionFn {
    let ud = make_user_data(user_data, free_fn);
    Arc::new(
        move |name: &str,
              request: LlmRequest,
              context: LlmExecutionContext,
              next: LlmStreamExecutionNextFn| {
            let ud = ud.clone();
            let c_name = CString::new(name).unwrap_or_default();
            Box::pin(async move {
                let (result, tail) = {
                    let next_box = Box::new(LegacyStreamNext {
                        next,
                        tail: std::sync::Mutex::new(None),
                    });
                    let next_ctx = Box::into_raw(next_box) as *mut libc::c_void;

                    unsafe extern "C" fn llm_stream_next_trampoline(
                        native_json: *const c_char,
                        next_ctx: *mut libc::c_void,
                    ) -> *mut c_char {
                        let continuation = unsafe { &*(next_ctx as *const LegacyStreamNext) };
                        let next = continuation.next.clone();
                        let request = if native_json.is_null() {
                            LlmRequest {
                                headers: serde_json::Map::new(),
                                content: Json::Null,
                            }
                        } else {
                            let s = unsafe { CStr::from_ptr(native_json) }.to_string_lossy();
                            serde_json::from_str::<LlmRequest>(&s).unwrap_or(LlmRequest {
                                headers: serde_json::Map::new(),
                                content: Json::Null,
                            })
                        };
                        let handle = tokio::runtime::Handle::current();
                        let result = tokio::task::block_in_place(|| {
                            handle.block_on(async move {
                                let previous = continuation
                                    .tail
                                    .lock()
                                    .unwrap_or_else(|e| e.into_inner())
                                    .take();
                                if let Some(mut previous) = previous {
                                    previous.close().await?;
                                }
                                let mut stream = next(request).await?;
                                let item = stream.next().await.unwrap_or(Ok(Json::Null));
                                *continuation.tail.lock().unwrap_or_else(|e| e.into_inner()) =
                                    Some(stream);
                                item
                            })
                        });
                        match result {
                            Ok(json) => json_to_c_string(&json),
                            Err(e) => {
                                status_from_error(&e);
                                std::ptr::null_mut()
                            }
                        }
                    }

                    let request_json = serde_json::to_value(&request).unwrap_or(Json::Null);
                    let c_request = json_to_c_string(&request_json);
                    clear_last_error();
                    let result_ptr =
                        match with_ffi_llm_execution_context(&context, |ffi_context| unsafe {
                            cb(
                                ud.ptr,
                                c_name.as_ptr(),
                                c_request,
                                ffi_context,
                                llm_stream_next_trampoline,
                                next_ctx,
                            )
                        }) {
                            Ok(result) => result,
                            Err(error) => {
                                unsafe { drop(Box::from_raw(next_ctx as *mut LegacyStreamNext)) };
                                unsafe { nemo_relay_string_free_internal(c_request) };
                                return Err(error);
                            }
                        };
                    let continuation = unsafe { Box::from_raw(next_ctx as *mut LegacyStreamNext) };
                    let tail = continuation
                        .tail
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .take();
                    unsafe { nemo_relay_string_free_internal(c_request) };
                    let result = json_result_from_ptr(
                        result_ptr,
                        "LLM stream execution intercept callback failed",
                    );
                    unsafe { nemo_relay_string_free_internal(result_ptr) };
                    (result, tail)
                };
                match result {
                    Ok(result) => Ok(crate::api::stream_source::prefix(result, tail)),
                    Err(error) => {
                        if let Some(mut tail) = tail
                            && let Err(cleanup_error) = tail.close().await
                        {
                            let mut cause_ids = callback_cause_ids(&error);
                            for id in callback_cause_ids(&cleanup_error) {
                                if !cause_ids.contains(&id) {
                                    cause_ids.push(id);
                                }
                            }
                            return Err(flow_error_with_callback_causes(
                                format!("{error}; stream cleanup also failed: {cleanup_error}"),
                                cause_ids,
                            ));
                        }
                        Err(error)
                    }
                }
            })
        },
    )
}

/// Wrap a C LLM request intercept callback (annotated-aware) into a Rust
/// `LlmRequestInterceptFn` closure. The callback receives the intercept name,
/// the opaque `FfiLLMRequest`, and the annotated JSON (or null). It writes one
/// owned canonical outcome JSON string.
pub fn wrap_llm_request_intercept_fn(
    cb: NemoRelayLlmRequestInterceptCb,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> LlmRequestInterceptFn {
    let ud = make_user_data(user_data, free_fn);
    Arc::new(
        move |name: String, request: LlmRequest, annotated: Option<AnnotatedLLMRequest>| {
            let ud = ud.clone();
            Box::pin(async move {
                clear_last_error();
                let c_name = CString::new(name).unwrap_or_default();
                let ffi_req = Box::into_raw(Box::new(FfiLLMRequest(request)));

                // Serialize annotated to JSON C string if present, else null
                let c_annotated = match &annotated {
                    Some(a) => {
                        let s = serde_json::to_string(a).unwrap_or_else(|_| "null".to_string());
                        CString::new(s).unwrap_or_default()
                    }
                    None => CString::default(),
                };
                let annotated_ptr = if annotated.is_some() {
                    c_annotated.as_ptr()
                } else {
                    std::ptr::null()
                };

                let mut out_outcome: *mut c_char = std::ptr::null_mut();

                let status = unsafe {
                    cb(
                        ud.ptr,
                        c_name.as_ptr(),
                        ffi_req,
                        annotated_ptr,
                        &mut out_outcome,
                    )
                };

                // Free the input request
                unsafe { drop(Box::from_raw(ffi_req)) };

                if status != NemoRelayStatus::Ok {
                    unsafe { nemo_relay_string_free_internal(out_outcome) };
                    let message = last_error_message()
                        .unwrap_or_else(|| "request intercept callback failed".to_string());
                    return Err(last_error_as_flow_error(&message));
                }

                if out_outcome.is_null() {
                    return Err(FlowError::Internal(
                        "request intercept returned null out_outcome_json".to_string(),
                    ));
                }
                let outcome = unsafe { CStr::from_ptr(out_outcome) }
                    .to_str()
                    .map_err(|error| FlowError::Internal(format!("invalid outcome UTF-8: {error}")))
                    .and_then(|json| {
                        serde_json::from_str::<LlmRequestInterceptOutcome>(json).map_err(|error| {
                            FlowError::Internal(format!(
                                "invalid LLM request intercept outcome JSON: {error}"
                            ))
                        })
                    });
                unsafe { nemo_relay_string_free_internal(out_outcome) };
                outcome
            })
        },
    )
}

/// Wrap a C LLM request sanitizer into a Rust closure.
pub fn wrap_llm_sanitize_request_fn(
    cb: NemoRelayLlmSanitizeRequestCb,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> LlmSanitizeRequestFn {
    let ud = make_user_data(user_data, free_fn);
    Arc::new(
        move |request: LlmRequest, context: LlmSanitizeRequestContext| {
            let ud = ud.clone();
            Box::pin(async move {
                clear_last_error();
                let (codec_kind, codec_id) = match ffi_codec_identity(context.codec()) {
                    Ok(identity) => identity,
                    Err(error) => {
                        set_last_error(&error.to_string());
                        return Err(error);
                    }
                };
                let codec = context
                    .resolve_codec()
                    .map(crate::types::FfiLlmSanitizeRequestCodec);
                let ffi_context = NemoRelayLlmSanitizeRequestContext {
                    codec_kind,
                    codec_id: codec_id
                        .as_ref()
                        .map_or(std::ptr::null(), |name| name.as_ptr()),
                    codec: codec.as_ref().map_or(std::ptr::null(), std::ptr::from_ref),
                };
                let ffi_req = Box::into_raw(Box::new(FfiLLMRequest(request)));
                let result_ptr = unsafe { cb(ud.ptr, ffi_req, ffi_context) };
                if result_ptr.is_null() {
                    unsafe { drop(Box::from_raw(ffi_req)) };
                    return match last_error_message() {
                        Some(message) => Err(last_error_as_flow_error(&message)),
                        None => Ok(None),
                    };
                }
                if result_ptr == ffi_req {
                    return Ok(Some(unsafe { Box::from_raw(ffi_req) }.0));
                }
                unsafe { drop(Box::from_raw(ffi_req)) };
                Ok(Some(unsafe { Box::from_raw(result_ptr) }.0))
            })
        },
    )
}

/// Wrap a C LLM response sanitizer into a Rust closure.
pub fn wrap_llm_sanitize_response_fn(
    cb: NemoRelayLlmSanitizeResponseCb,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> LlmSanitizeResponseFn {
    let ud = make_user_data(user_data, free_fn);
    Arc::new(move |response: Json, context: LlmSanitizeResponseContext| {
        let ud = ud.clone();
        Box::pin(async move {
            clear_last_error();
            let (codec_kind, codec_id) = match ffi_codec_identity(context.codec()) {
                Ok(identity) => identity,
                Err(error) => {
                    set_last_error(&error.to_string());
                    return Err(error);
                }
            };
            let codec = context
                .resolve_codec()
                .map(crate::types::FfiLlmSanitizeResponseCodec);
            let ffi_context = NemoRelayLlmSanitizeResponseContext {
                codec_kind,
                codec_id: codec_id
                    .as_ref()
                    .map_or(std::ptr::null(), |name| name.as_ptr()),
                codec: codec.as_ref().map_or(std::ptr::null(), std::ptr::from_ref),
            };
            let response_json = json_to_c_string(&response);
            let result_ptr = unsafe { cb(ud.ptr, response_json, ffi_context) };
            if result_ptr.is_null() {
                unsafe { nemo_relay_string_free_internal(response_json) };
                return match last_error_message() {
                    Some(message) => Err(last_error_as_flow_error(&message)),
                    None => Ok(None),
                };
            }
            let result = unsafe { CStr::from_ptr(result_ptr) }
                .to_str()
                .map_err(|error| {
                    FlowError::Internal(format!(
                        "LLM response sanitizer returned invalid UTF-8: {error}"
                    ))
                })
                .and_then(|value| {
                    serde_json::from_str(value).map_err(|error| {
                        FlowError::Internal(format!(
                            "LLM response sanitizer returned invalid JSON: {error}"
                        ))
                    })
                });
            unsafe {
                nemo_relay_string_free_internal(response_json);
                if result_ptr != response_json {
                    nemo_relay_string_free_internal(result_ptr);
                }
            }
            result.map(Some)
        })
    })
}

fn ffi_codec_identity(
    identity: &LlmCodecIdentity,
) -> Result<(NemoRelayLlmSanitizeCodecKind, Option<CString>)> {
    Ok(match identity {
        LlmCodecIdentity::None => (NemoRelayLlmSanitizeCodecKind::None, None),
        LlmCodecIdentity::BuiltIn(codec) => (
            NemoRelayLlmSanitizeCodecKind::BuiltIn,
            Some(CString::new(codec.id()).expect("built-in codec IDs never contain NUL")),
        ),
        LlmCodecIdentity::Runtime(id) => (
            NemoRelayLlmSanitizeCodecKind::Runtime,
            Some(CString::new(id.as_str()).map_err(|_| {
                FlowError::InvalidArgument("runtime codec ID contains an embedded NUL".to_string())
            })?),
        ),
        LlmCodecIdentity::Opaque => (NemoRelayLlmSanitizeCodecKind::Opaque, None),
    })
}

fn with_ffi_llm_execution_context<T>(
    context: &LlmExecutionContext,
    callback: impl FnOnce(NemoRelayLlmExecutionContext) -> T,
) -> Result<T> {
    let request_context = context.request_codec();
    let (request_kind, request_id) = ffi_codec_identity(request_context.codec())?;
    let request_codec = request_context
        .resolve_codec()
        .map(crate::types::FfiLlmSanitizeRequestCodec);
    let response_context = context.response_codec();
    let (response_kind, response_id, response_codec) = match response_context {
        Some(context) => {
            let (kind, id) = ffi_codec_identity(context.codec())?;
            let codec = context
                .resolve_codec()
                .map(crate::types::FfiLlmSanitizeResponseCodec);
            (Some(kind), id, codec)
        }
        None => (None, None, None),
    };
    let request = NemoRelayLlmSanitizeRequestContext {
        codec_kind: request_kind,
        codec_id: request_id
            .as_ref()
            .map_or(std::ptr::null(), |name| name.as_ptr()),
        codec: request_codec
            .as_ref()
            .map_or(std::ptr::null(), std::ptr::from_ref),
    };
    let response = response_kind.map(|codec_kind| NemoRelayLlmSanitizeResponseContext {
        codec_kind,
        codec_id: response_id
            .as_ref()
            .map_or(std::ptr::null(), |name| name.as_ptr()),
        codec: response_codec
            .as_ref()
            .map_or(std::ptr::null(), std::ptr::from_ref),
    });
    // Identity strings and opaque codec wrappers stay in this stack frame for
    // the complete callback. Foreign code must not retain any of their pointers.
    let recorder = nemo_relay_runtime::api::optimization::current_llm_optimization_recorder()
        .map(crate::types::FfiLlmOptimizationRecorder);
    let application_context = context
        .execution_context()
        .map(|context| CString::new(context.to_json().to_string()))
        .transpose()
        .map_err(|_| FlowError::InvalidArgument("invalid LLM execution context".into()))?;
    Ok(callback(NemoRelayLlmExecutionContext {
        execution_context_json: application_context
            .as_ref()
            .map_or(std::ptr::null(), |value| value.as_ptr()),
        optimization_recorder: recorder
            .as_ref()
            .map_or(std::ptr::null(), std::ptr::from_ref),
        request_codec: request,
        response_codec: response
            .as_ref()
            .map_or(std::ptr::null(), std::ptr::from_ref),
    }))
}

/// Wrap a C LLM conditional callback into a Rust closure.
pub fn wrap_llm_conditional_fn(
    cb: NemoRelayLlmConditionalCb,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> LlmConditionalFn {
    let ud = make_user_data(user_data, free_fn);
    Arc::new(move |request: LlmRequest| {
        let ud = ud.clone();
        Box::pin(async move {
            clear_last_error();
            let ffi_req = FfiLLMRequest(request);
            let result_ptr = unsafe { cb(ud.ptr, &ffi_req) };
            let result = if result_ptr.is_null() {
                match last_error_message() {
                    Some(message) => Err(last_error_as_flow_error(&message)),
                    None => Ok(None),
                }
            } else {
                Ok(ptr_to_opt_string(result_ptr))
            };
            unsafe { nemo_relay_string_free_internal(result_ptr) };
            result
        })
    })
}

/// Wrap a C LLM execution callback into an async Rust closure.
/// The C callback receives an `LlmRequest` serialized as a JSON string.
pub fn wrap_llm_exec_fn(
    cb: NemoRelayLlmExecCb,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> Box<dyn Fn(LlmRequest) -> Pin<Box<dyn Future<Output = Result<Json>> + Send>> + Send + Sync> {
    let ud = make_user_data(user_data, free_fn);
    Box::new(move |request: LlmRequest| {
        let ud = ud.clone();
        Box::pin(async move {
            clear_last_error();
            let request_json = serde_json::to_value(&request).unwrap_or(Json::Null);
            let c_request = json_to_c_string(&request_json);
            let result_ptr = unsafe { cb(ud.ptr, c_request) };
            unsafe { nemo_relay_string_free_internal(c_request) };
            let result = json_result_from_ptr(result_ptr, "LLM execution callback failed");
            unsafe { nemo_relay_string_free_internal(result_ptr) };
            result
        })
    })
}

/// Wrap a C LLM execution callback into an async Rust closure that returns a stream.
/// The C callback returns the full response as a single JSON string, which is emitted
/// as a single-item stream of Json values.
pub fn wrap_llm_stream_exec_fn(
    cb: NemoRelayLlmExecCb,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> Box<
    dyn Fn(LlmRequest) -> Pin<Box<dyn Future<Output = Result<LlmJsonStream>> + Send>> + Send + Sync,
> {
    let ud = make_user_data(user_data, free_fn);
    Box::new(move |request: LlmRequest| {
        let ud = ud.clone();
        Box::pin(async move {
            clear_last_error();
            let request_json = serde_json::to_value(&request).unwrap_or(Json::Null);
            let c_request = json_to_c_string(&request_json);
            let result_ptr = unsafe { cb(ud.ptr, c_request) };
            unsafe { nemo_relay_string_free_internal(c_request) };
            let result = json_result_from_ptr(result_ptr, "LLM stream execution callback failed");
            unsafe { nemo_relay_string_free_internal(result_ptr) };
            let result = result?;
            // The C callback returns the full response as a single JSON value for stream
            // We emit it as a single-item stream
            let stream = tokio_stream::once(Ok(result));
            Ok(LlmJsonStream::new(stream))
        })
    })
}

/// Callback ownership and source polling shared with the managed stream.
#[derive(Default)]
pub struct StreamCallbackState {
    // Continuations borrow callback data even if no collector/finalizer is set.
    user_data: Option<Arc<UserData>>,
    source_reads_stopped: std::sync::Mutex<bool>,
}

impl StreamCallbackState {
    pub(crate) fn stop_source_reads(&self) {
        *lock_unpoisoned(&self.source_reads_stopped) = true;
    }

    pub(crate) fn poll_source_read<T>(
        &self,
        poll: impl FnOnce() -> std::task::Poll<T>,
    ) -> std::task::Poll<T> {
        // Select a read result before cancellation, or leave it for close to
        // discard. Never hold this gate while running collectors or finalizers.
        let stopped = lock_unpoisoned(&self.source_reads_stopped);
        if *stopped {
            std::task::Poll::Pending
        } else {
            poll()
        }
    }

    pub(crate) fn user_data_ptr(&self) -> *mut libc::c_void {
        self.user_data
            .as_ref()
            .map_or(std::ptr::null_mut(), |data| data.ptr)
    }
}

fn lock_unpoisoned<T>(mutex: &std::sync::Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    mutex
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// Wrap the C collector and finalizer callbacks.
pub fn wrap_stream_callbacks(
    collector: crate::callable::NemoRelayOptionalCollectorCb,
    finalizer: crate::callable::NemoRelayOptionalFinalizerCb,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> (
    LlmCollectorFn,
    LlmFallibleFinalizerFn,
    Arc<StreamCallbackState>,
) {
    let ud = make_user_data(user_data, free_fn);
    let state = Arc::new(StreamCallbackState {
        user_data: Some(ud.clone()),
        ..Default::default()
    });

    let collector_fn: LlmCollectorFn = match collector {
        Some(cb) => {
            let ud = ud.clone();
            Box::new(move |chunk: Json| {
                clear_last_error();
                let c_chunk = json_to_c_string(&chunk);
                let status = unsafe { cb(ud.ptr, c_chunk) };
                unsafe { nemo_relay_string_free_internal(c_chunk) };
                if status == 0 {
                    return Ok(());
                }
                Err(last_error_as_flow_error(&format!(
                    "stream collector callback failed with status {status}"
                )))
            })
        }
        None => Box::new(|_: Json| Ok(())),
    };

    let finalizer_fn: LlmFallibleFinalizerFn = match finalizer {
        Some(cb) => Box::new(move || {
            clear_last_error();
            let result_ptr = unsafe { cb(ud.ptr) };
            let result = json_result_from_ptr(result_ptr, "stream finalizer callback failed");
            unsafe { nemo_relay_string_free_internal(result_ptr) };
            result
        }),
        None => Box::new(|| Ok(Json::Null)),
    };

    (collector_fn, finalizer_fn, state)
}

/// Wrap a C event subscriber callback into a Rust closure.
pub fn wrap_event_subscriber(
    cb: NemoRelayEventSubscriberCb,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> EventSubscriberFn {
    let ud = make_user_data(user_data, free_fn);
    Arc::new(move |event: &Event| {
        let ffi_event = FfiEvent(event.clone());
        unsafe { cb(ud.ptr, &ffi_event) };
    })
}

/// Wrap a C event metadata injector callback into a Rust closure.
pub fn wrap_event_metadata_injector_fn(
    cb: FfiEventMetadataInjectorFn,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> EventMetadataInjectorFn {
    let ud = make_user_data(user_data, free_fn);
    Arc::new(move |event: Arc<Event>| {
        let ud = ud.clone();
        Box::pin(async move {
            clear_last_error();
            let ffi_event = FfiEvent((*event).clone());
            let result_ptr = unsafe { cb(ud.ptr, &ffi_event) };
            let result =
                json_result_from_ptr(result_ptr, "event metadata injector callback returned null")
                    .and_then(|value| {
                        serde_json::from_value::<BTreeMap<String, Json>>(value).map_err(|error| {
                            FlowError::Internal(format!(
                                "invalid event metadata injector result: {error}"
                            ))
                        })
                    });
            unsafe { nemo_relay_string_free_internal(result_ptr) };
            result
        })
    })
}

/// Wrap a C event sanitizer callback into a Rust closure.
pub fn wrap_event_sanitize_fn(
    cb: NemoRelayEventSanitizeCb,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> EventSanitizeFn {
    let ud = make_user_data(user_data, free_fn);
    Arc::new(move |event: Arc<Event>, fields: EventSanitizeFields| {
        let ud = ud.clone();
        Box::pin(async move {
            clear_last_error();
            let ffi_event = FfiEvent((*event).clone());
            let fields_json =
                json_to_c_string(&serde_json::to_value(&fields).unwrap_or(Json::Null));
            let result_ptr = unsafe { cb(ud.ptr, &ffi_event, fields_json) };
            unsafe { nemo_relay_string_free_internal(fields_json) };
            let result = json_result_from_ptr(result_ptr, "event sanitizer callback failed")
                .and_then(|value| {
                    serde_json::from_value(value).map_err(|error| {
                        FlowError::Internal(format!("invalid event sanitizer result: {error}"))
                    })
                });
            unsafe { nemo_relay_string_free_internal(result_ptr) };
            result
        })
    })
}

// ---------------------------------------------------------------------------
// Codec wrapper: C callbacks -> Arc<dyn LlmCodec>
// ---------------------------------------------------------------------------

/// FFI-backed Codec that delegates `decode`/`encode` to C callback pointers.
struct FfiCodec {
    decode_cb: NemoRelayCodecDecodeCb,
    encode_cb: NemoRelayCodecEncodeCb,
    user_data: Arc<UserData>,
}

unsafe impl Send for FfiCodec {}
unsafe impl Sync for FfiCodec {}

impl LlmCodec for FfiCodec {
    fn decode(&self, request: &LlmRequest) -> Result<AnnotatedLLMRequest> {
        clear_last_error();
        let ffi_req = Box::into_raw(Box::new(FfiLLMRequest(request.clone())));
        let result_ptr = unsafe { (self.decode_cb)(self.user_data.ptr, ffi_req) };
        // Free the input request
        unsafe { drop(Box::from_raw(ffi_req)) };
        if result_ptr.is_null() {
            let message = last_error_message()
                .unwrap_or_else(|| "codec decode callback returned null".to_string());
            return Err(last_error_as_flow_error(&message));
        }
        let result_str = unsafe { CStr::from_ptr(result_ptr) }.to_string_lossy();
        let annotated: AnnotatedLLMRequest = serde_json::from_str(&result_str).map_err(|e| {
            unsafe { nemo_relay_string_free_internal(result_ptr) };
            FlowError::Internal(format!("codec decode: invalid JSON: {e}"))
        })?;
        unsafe { nemo_relay_string_free_internal(result_ptr) };
        Ok(annotated)
    }

    fn encode(&self, annotated: &AnnotatedLLMRequest, original: &LlmRequest) -> Result<LlmRequest> {
        clear_last_error();
        let annotated_str = serde_json::to_string(annotated)
            .map_err(|e| FlowError::Internal(format!("codec encode: serialize failed: {e}")))?;
        let c_annotated = CString::new(annotated_str)
            .map_err(|e| FlowError::Internal(format!("codec encode: CString failed: {e}")))?;
        let ffi_req = Box::into_raw(Box::new(FfiLLMRequest(original.clone())));
        let result_ptr =
            unsafe { (self.encode_cb)(self.user_data.ptr, c_annotated.as_ptr(), ffi_req) };
        // Free the input request
        unsafe { drop(Box::from_raw(ffi_req)) };
        if result_ptr.is_null() {
            let message = last_error_message()
                .unwrap_or_else(|| "codec encode callback returned null".to_string());
            return Err(last_error_as_flow_error(&message));
        }
        let result_str = unsafe { CStr::from_ptr(result_ptr) }.to_string_lossy();
        let content: serde_json::Value = serde_json::from_str(&result_str).map_err(|e| {
            unsafe { nemo_relay_string_free_internal(result_ptr) };
            FlowError::Internal(format!("codec encode: invalid result JSON: {e}"))
        })?;
        unsafe { nemo_relay_string_free_internal(result_ptr) };
        Ok(LlmRequest {
            headers: original.headers.clone(),
            content,
        })
    }
}

/// Wrap a pair of C codec callbacks into an `Arc<dyn LlmCodec>`.
pub fn wrap_codec_fn(
    decode_cb: NemoRelayCodecDecodeCb,
    encode_cb: NemoRelayCodecEncodeCb,
    user_data: *mut libc::c_void,
    free_fn: NemoRelayFreeFn,
) -> Arc<dyn LlmCodec> {
    let ud = make_user_data(user_data, free_fn);
    Arc::new(FfiCodec {
        decode_cb,
        encode_cb,
        user_data: ud,
    })
}

/// Response decoder callback. Returns caller-allocated annotated-response JSON.
/// Ownership transfers to Relay. Return null and set the last error to report failure.
pub type NemoRelayCodecResponseDecodeFn = Option<
    unsafe extern "C" fn(user_data: *mut libc::c_void, response_json: *const c_char) -> *mut c_char,
>;

/// Custom codec callbacks, sharing one user-data allocation and destructor.
/// Request decode and encode must be supplied together. At least one direction
/// must be present. Callbacks can run concurrently and must be thread-safe.
#[repr(C)]
#[derive(Clone, Copy)]
pub struct NemoRelayCodecCallbacks {
    /// Optional request decoder.
    pub decode: NemoRelayCodecDecodeFn,
    /// Optional request encoder.
    pub encode: NemoRelayCodecEncodeFn,
    /// Optional response decoder.
    pub decode_response: NemoRelayCodecResponseDecodeFn,
    /// Shared callback state. Relay owns it when the constructor call starts.
    pub user_data: *mut libc::c_void,
    /// Destructor, invoked exactly once after the last codec reference is dropped.
    pub free_fn: NemoRelayFreeFn,
}

struct FfiResponseCodec {
    decode: unsafe extern "C" fn(*mut libc::c_void, *const c_char) -> *mut c_char,
    user_data: Arc<UserData>,
}

impl nemo_relay_types::codec::traits::LlmResponseCodec for FfiResponseCodec {
    fn decode_response(
        &self,
        response: &Json,
    ) -> Result<nemo_relay_types::codec::response::AnnotatedLlmResponse> {
        clear_last_error();
        let input = json_to_c_string(response);
        let output = unsafe { (self.decode)(self.user_data.ptr, input) };
        unsafe { nemo_relay_string_free_internal(input) };
        let result =
            json_result_from_ptr(output, "response codec decode failed").and_then(|value| {
                serde_json::from_value(value).map_err(|error| {
                    FlowError::Internal(format!("invalid annotated response: {error}"))
                })
            });
        unsafe { nemo_relay_string_free_internal(output) };
        result
    }
}

pub(crate) fn codec_from_callbacks(
    callbacks: NemoRelayCodecCallbacks,
) -> Result<crate::types::FfiCodecHandle> {
    let user_data = make_user_data(callbacks.user_data, callbacks.free_fn);
    let codec: Option<Arc<dyn LlmCodec>> = match (callbacks.decode, callbacks.encode) {
        (Some(decode_cb), Some(encode_cb)) => Some(Arc::new(FfiCodec {
            decode_cb,
            encode_cb,
            user_data: user_data.clone(),
        })),
        (None, None) => None,
        _ => {
            return Err(FlowError::InvalidArgument(
                "request decode and encode must be supplied together".into(),
            ));
        }
    };
    let response_codec = callbacks.decode_response.map(|decode| {
        Arc::new(FfiResponseCodec { decode, user_data })
            as Arc<dyn nemo_relay_types::codec::traits::LlmResponseCodec>
    });
    if codec.is_none() && response_codec.is_none() {
        return Err(FlowError::InvalidArgument(
            "at least one codec direction is required".into(),
        ));
    }
    Ok(crate::types::FfiCodecHandle {
        codec,
        response_codec,
    })
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn json_result_from_ptr(ptr: *mut c_char, fallback: &str) -> Result<Json> {
    if ptr.is_null() {
        let message = last_error_message().unwrap_or_else(|| fallback.to_string());
        return Err(last_error_as_flow_error(&message));
    }
    let value = unsafe { CStr::from_ptr(ptr) }
        .to_str()
        .map_err(|error| FlowError::Internal(format!("{fallback}: invalid UTF-8: {error}")))?;
    serde_json::from_str(value)
        .map_err(|error| FlowError::Internal(format!("{fallback}: invalid JSON: {error}")))
}

fn ptr_to_opt_string(ptr: *mut c_char) -> Option<String> {
    if ptr.is_null() {
        return None;
    }
    Some(
        unsafe { CStr::from_ptr(ptr) }
            .to_string_lossy()
            .into_owned(),
    )
}

/// Internal helper to free C strings we allocated.
unsafe fn nemo_relay_string_free_internal(ptr: *mut c_char) {
    if !ptr.is_null() {
        drop(unsafe { CString::from_raw(ptr) });
    }
}

#[cfg(test)]
#[path = "../tests/support/mod.rs"]
mod test_support;

#[cfg(test)]
#[path = "../tests/unit/callable_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../tests/unit/callable_private_tests.rs"]
mod private_tests;

/// Evaluate one OpenShell event using canonical HookInput and HookOutcome JSON.
/// The input is borrowed for this call. Allocate the output with Relay's string allocator.
pub type NemoRelayOpenShellCheckCb = unsafe extern "C" fn(
    user_data: *mut libc::c_void,
    input_json: *const c_char,
    outcome_json: *mut *mut c_char,
) -> NemoRelayStatus;

pub(crate) fn openshell_callback(
    callback: NemoRelayOpenShellCheckCb,
    user_data: *mut libc::c_void,
    free: NemoRelayFreeFn,
) -> nemo_relay_types::api::openshell::HookCheck {
    let owned = make_user_data(user_data, free);
    Arc::new(move |input| {
        let owned = owned.clone();
        Box::pin(async move {
            tokio::task::spawn_blocking(move || {
                let value = serde_json::to_string(&input)
                    .map_err(|error| FlowError::Internal(error.to_string()))?;
                let input =
                    CString::new(value).map_err(|error| FlowError::Internal(error.to_string()))?;
                let mut output = std::ptr::null_mut();
                clear_last_error();
                let status = unsafe { callback(owned.ptr, input.as_ptr(), &mut output) };
                let outcome = if status == NemoRelayStatus::Ok {
                    json_result_from_ptr(output, "traffic callback returned no output")
                } else {
                    Err(last_error_as_flow_error("traffic callback failed"))
                };
                unsafe { nemo_relay_string_free_internal(output) };
                serde_json::from_value(outcome?)
                    .map_err(|error| FlowError::InvalidArgument(error.to_string()))
            })
            .await
            .map_err(|error| {
                FlowError::Internal(format!("OpenShell callback task failed: {error}"))
            })?
        })
    })
}
