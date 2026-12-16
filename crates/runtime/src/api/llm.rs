// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use nemo_relay_types::api::runtime::callbacks::AnnotationRefresh;
use std::future::Future;
use std::sync::Arc;
use std::time::Instant;

use chrono::{DateTime, TimeDelta, Utc};
use serde::{Deserialize, Serialize};
use serde_json::json;

pub use crate::api::execution::ExecutionOptions;
use typed_builder::TypedBuilder;
use uuid::Uuid;

use crate::api::event::{
    BaseEvent, CategoryProfile, DataSchema, Event, EventCategory, MarkEvent, PendingMarkSpec,
};
use crate::api::optimization::{
    LlmOptimizationRecorder, finalize_optimization_summary, scope_llm_optimization_recorder,
};
use crate::api::registry::{Guardrail, RuntimeRegistrationKind};
#[cfg(test)]
use crate::api::runtime::LlmCodecIdentity;
use crate::api::runtime::LlmSanitizeRequestFn;
use crate::api::runtime::NemoRelayContextState;
use crate::api::runtime::global_context;
use crate::api::runtime::scope_stack::with_active_event_trace_context;
use crate::api::runtime::state::contextualize_stream;
use crate::api::runtime::subscriber_dispatcher::{
    EventObserverFn, EventTransformFn, PendingPublication, dispatch_observed_transformed_event,
    dispatch_reserved_sanitized_event, dispatch_sanitized_event, dispatch_transformed_event,
    register_pending_publication,
};
use crate::api::runtime::{
    EventSubscriberFn, LlmCollector, LlmExecutionContext, LlmExecutionNextFn, LlmFinalizer,
    LlmJsonStream, LlmSanitizeRequestContext, LlmSanitizeResponseContext, LlmStreamExecutionNextFn,
    MiddlewareContinuationContext,
};
use crate::api::runtime::{ScopeStackHandle, capture_trace_context, current_scope_stack};
use crate::api::scope::event;
use crate::api::scope::{EmitMarkEventParams, ScopeHandle, metadata_with_log_severity};
use crate::api::shared::{
    ensure_runtime_owner, inject_dynamo_session_ids, inject_trace_context_value,
    inject_traceparent, metadata_with_otel_error, metadata_with_otel_status, resolve_parent_uuid,
    run_request_intercepts_with_codec_and_recorder, snapshot_event_sanitizers,
    snapshot_event_subscribers,
};
use crate::error::{FlowError, Result};
use crate::json::{Json, enforce_json_depth};
use crate::pricing::attach_estimated_cost_for_provider;
use crate::stream::{LlmStreamWrapper, ManagedLlmStreamTelemetry};
use nemo_relay_types::codec::request::{AnnotatedLlmRequest, Message};
use nemo_relay_types::codec::response::AnnotatedLlmResponse;
use nemo_relay_types::codec::traits::{LlmCodec, LlmResponseCodec};

pub use nemo_relay_types::api::llm::{
    ApplicationExecutionContext, LLM_REQUEST_INTERCEPT_OUTCOME_SCHEMA, LlmAttributes, LlmRequest,
    LlmRequestInterceptOutcome,
};

const OBSERVABILITY_CREDENTIAL_HEADERS: [&str; 7] = [
    "authorization",
    "proxy-authorization",
    "cookie",
    "x-api-key",
    "api-key",
    "anthropic-api-key",
    "x-goog-api-key",
];

fn queue_sanitized_event_with_scope_stack(
    event: Event,
    subscribers: &[EventSubscriberFn],
    scope_stack: &ScopeStackHandle,
) -> bool {
    let sanitizers = snapshot_event_sanitizers(&event, scope_stack).unwrap_or_default();
    dispatch_sanitized_event(event, sanitizers, subscribers, scope_stack.clone())
}

#[derive(Clone)]
struct CapturedLlmScopeStack(ScopeStackHandle);

impl Default for CapturedLlmScopeStack {
    fn default() -> Self {
        Self(current_scope_stack())
    }
}

impl std::fmt::Debug for CapturedLlmScopeStack {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("CapturedLlmScopeStack(..)")
    }
}

/// Runtime-owned handle identifying an active or completed LLM call.
#[derive(Debug, Clone, Serialize, Deserialize, TypedBuilder)]
#[builder(field_defaults(setter(strip_option(ignore_invalid, fallback_suffix = "_opt"))))]
pub struct LlmHandle {
    /// Unique LLM-call identifier.
    #[builder(default = Uuid::now_v7())]
    pub uuid: Uuid,
    /// Timestamp captured when the LLM handle was created.
    #[builder(default = Utc::now())]
    pub started_at: DateTime<Utc>,
    /// Provider or logical call name recorded on lifecycle events.
    ///
    /// Gateway-managed provider calls use provider route names such as
    /// `anthropic.messages`; event normalization may reuse those route names as
    /// codec hints when raw request shapes overlap across providers.
    #[builder(setter(into))]
    pub name: String,
    /// Optional application payload stored on the handle.
    #[builder(default)]
    pub data: Option<Json>,
    /// Optional metadata attached to the LLM span.
    #[builder(default)]
    pub metadata: Option<Json>,
    /// LLM behavior flags.
    #[builder(default = LlmAttributes::empty())]
    pub attributes: LlmAttributes,
    /// UUID of the parent scope, if any.
    #[builder(default)]
    pub parent_uuid: Option<Uuid>,
    /// Optional normalized model name for observability.
    #[builder(default, setter(into))]
    pub model_name: Option<String>,
    /// Bounded, in-memory optimization evidence recorder for this call.
    #[serde(skip, default)]
    #[builder(default)]
    pub optimization_recorder: LlmOptimizationRecorder,
    /// Scope stack captured when the LLM lifecycle starts.
    ///
    /// Close-time work can run from a different task, especially for streams,
    /// so optimization marks must not consult the poller's ambient scope.
    #[serde(skip, default)]
    #[builder(setter(skip), default)]
    captured_scope_stack: CapturedLlmScopeStack,
}

impl LlmHandle {
    pub(crate) fn captured_scope_stack(&self) -> &ScopeStackHandle {
        &self.captured_scope_stack.0
    }
}

/// Builder parameters for [`NemoRelayContextState::create_llm_handle`].
#[derive(Debug, Clone, TypedBuilder)]
#[builder(field_defaults(setter(strip_option(ignore_invalid, fallback_suffix = "_opt"))))]
pub struct CreateLlmHandleParams<'a> {
    /// Logical provider or model family name. Gateway-managed provider calls
    /// should pass the provider route name, for example `anthropic.messages`.
    pub name: &'a str,
    /// Optional UUID reserved before request interception so outbound
    /// propagation can identify the emitted LLM span.
    #[builder(default)]
    pub uuid: Option<Uuid>,
    /// Optional parent scope UUID.
    #[builder(default)]
    pub parent_uuid: Option<uuid::Uuid>,
    /// LLM attribute bitflags.
    #[builder(default = LlmAttributes::empty())]
    pub attributes: LlmAttributes,
    /// Optional application payload stored on the handle.
    #[builder(default)]
    pub data: Option<Json>,
    /// Optional metadata stored on the handle.
    #[builder(default)]
    pub metadata: Option<Json>,
    /// Optional normalized model name stored on the handle.
    #[builder(default, setter(into))]
    pub model_name: Option<String>,
    /// Optional timestamp captured as the handle start time and reused by the
    /// emitted start event. When omitted, the current UTC time is used.
    #[builder(default)]
    pub timestamp: Option<DateTime<Utc>>,
}

/// Builder parameters for [`NemoRelayContextState::build_llm_end_event`].
#[derive(Clone, TypedBuilder)]
#[builder(field_defaults(setter(strip_option(ignore_invalid, fallback_suffix = "_opt"))))]
pub struct EndLlmHandleParams<'a> {
    /// LLM handle to serialize into the emitted end event.
    pub handle: &'a LlmHandle,
    /// Optional data payload merged over the handle data.
    #[builder(default)]
    pub data: Option<Json>,
    /// Optional metadata payload merged over the handle metadata.
    #[builder(default)]
    pub metadata: Option<Json>,
    /// Optional normalized response annotation produced by a response codec.
    #[builder(default)]
    pub annotated_response: Option<Arc<AnnotatedLlmResponse>>,
    /// Elapsed seconds from managed stream execution to its first received
    /// chunk. Omitted for non-streaming calls and streams that never yield a
    /// chunk.
    #[builder(default)]
    pub time_to_first_chunk: Option<f64>,
    /// Optional timestamp recorded on the emitted end event. When omitted, the
    /// runtime records the current UTC time, or one microsecond after the
    /// handle start time if the current time is not later.
    #[builder(default)]
    pub timestamp: Option<DateTime<Utc>>,
}

/// Builder parameters for [`llm_call`].
#[derive(TypedBuilder)]
#[builder(field_defaults(setter(strip_option(ignore_invalid, fallback_suffix = "_opt"))))]
pub struct LlmCallParams<'a> {
    /// Logical provider or model family name recorded on the span.
    pub name: &'a str,
    /// Raw request associated with the span.
    pub request: &'a LlmRequest,
    /// Optional explicit parent scope.
    #[builder(default)]
    pub parent: Option<&'a ScopeHandle>,
    /// LLM attribute bitflags applied to the span.
    #[builder(default = LlmAttributes::empty())]
    pub attributes: LlmAttributes,
    /// Optional application payload stored on the handle but not emitted as
    /// Agent Trajectory Observability Format (ATOF) data.
    #[builder(default)]
    pub data: Option<Json>,
    /// Optional JSON metadata recorded on the start event.
    #[builder(default)]
    pub metadata: Option<Json>,
    /// Optional normalized model name recorded separately from the request payload.
    #[builder(default, setter(into))]
    pub model_name: Option<String>,
    /// Optional normalized request annotation produced by a codec.
    #[builder(default)]
    pub annotated_request: Option<Arc<AnnotatedLlmRequest>>,
    /// Optional codec for sanitizing and annotating the request copy saved in telemetry.
    /// Relay leaves the caller's request unchanged.
    #[builder(default)]
    pub codec: Option<Arc<dyn LlmCodec>>,
    /// Optional timestamp captured as the handle start time and reused by the
    /// emitted start event. When omitted, the current UTC time is used.
    #[builder(default)]
    pub timestamp: Option<DateTime<Utc>>,
}

/// Builder parameters for [`llm_call_execute`].
#[derive(TypedBuilder)]
#[builder(field_defaults(setter(strip_option(ignore_invalid, fallback_suffix = "_opt"))))]
pub struct LlmCallExecuteParams {
    /// Application data for this call. Only execution intercepts receive it.
    #[builder(default)]
    pub execution_context: Option<nemo_relay_types::api::llm::ApplicationExecutionContext>,
    /// Logical provider or model family name recorded on emitted events.
    #[builder(setter(into))]
    pub name: String,
    /// Raw request passed into the managed pipeline.
    pub request: LlmRequest,
    /// Provider callback or execution continuation.
    pub func: LlmExecutionNextFn,
    /// Optional explicit parent scope for the emitted LLM span.
    #[builder(default)]
    pub parent: Option<ScopeHandle>,
    /// LLM attribute bitflags applied to the managed span.
    #[builder(default = LlmAttributes::empty())]
    pub attributes: LlmAttributes,
    /// Optional application payload stored on the handle but not emitted as
    /// Agent Trajectory Observability Format (ATOF) data.
    #[builder(default)]
    pub data: Option<Json>,
    /// Optional JSON metadata recorded on emitted events.
    #[builder(default)]
    pub metadata: Option<Json>,
    /// Optional normalized model name for observability output.
    #[builder(default, setter(into))]
    pub model_name: Option<String>,
    /// Optional request codec used to produce annotated request data.
    #[builder(default)]
    pub codec: Option<Arc<dyn LlmCodec>>,
    /// Optional response codec used to attach annotated response data.
    #[builder(default)]
    pub response_codec: Option<Arc<dyn LlmResponseCodec>>,
    /// Choose which stages run for this call. All stages run by default.
    #[builder(default)]
    pub execution_options: ExecutionOptions,
}

/// Builder parameters for [`llm_stream_call_execute`].
#[derive(TypedBuilder)]
#[builder(field_defaults(setter(strip_option(ignore_invalid, fallback_suffix = "_opt"))))]
pub struct LlmStreamCallExecuteParams {
    /// Application data for this call. Only execution intercepts receive it.
    #[builder(default)]
    pub execution_context: Option<nemo_relay_types::api::llm::ApplicationExecutionContext>,
    /// Logical provider or model family name recorded on emitted events.
    #[builder(setter(into))]
    pub name: String,
    /// Raw request passed into the managed pipeline.
    pub request: LlmRequest,
    /// Streaming provider callback or execution continuation.
    pub func: LlmStreamExecutionNextFn,
    /// Per-chunk collector used to accumulate stream state.
    #[builder(setter(into))]
    pub collector: LlmCollector,
    /// Optional callback that reads each chunk by reference.
    /// If set, the runtime calls this callback instead of `collector`.
    #[builder(default)]
    pub borrowed_collector: Option<crate::api::runtime::LlmBorrowedCollectorFn>,
    /// Finalizer used to construct the completed response.
    #[builder(setter(into))]
    pub finalizer: LlmFinalizer,
    /// Optional explicit parent scope for the emitted LLM span.
    #[builder(default)]
    pub parent: Option<ScopeHandle>,
    /// LLM attribute bitflags applied to the managed span.
    #[builder(default = LlmAttributes::empty())]
    pub attributes: LlmAttributes,
    /// Optional application payload stored on the handle but not emitted as
    /// Agent Trajectory Observability Format (ATOF) data.
    #[builder(default)]
    pub data: Option<Json>,
    /// Optional JSON metadata recorded on emitted events.
    #[builder(default)]
    pub metadata: Option<Json>,
    /// Optional normalized model name for observability output.
    #[builder(default, setter(into))]
    pub model_name: Option<String>,
    /// Optional request codec used to produce annotated request data.
    #[builder(default)]
    pub codec: Option<Arc<dyn LlmCodec>>,
    /// Optional response codec used to attach annotated response data.
    #[builder(default)]
    pub response_codec: Option<Arc<dyn LlmResponseCodec>>,
    /// Choose which stages run for this call. All stages run by default.
    #[builder(default)]
    pub execution_options: ExecutionOptions,
}

/// Builder parameters for [`llm_call_end`].
#[derive(TypedBuilder)]
#[builder(field_defaults(setter(strip_option(ignore_invalid, fallback_suffix = "_opt"))))]
pub struct LlmCallEndParams<'a> {
    /// LLM handle to close.
    pub handle: &'a LlmHandle,
    /// Raw provider response associated with the end event.
    pub response: Json,
    /// Optional application payload retained for compatibility; Agent
    /// Trajectory Observability Format (ATOF) data is the response.
    #[builder(default)]
    pub data: Option<Json>,
    /// Optional JSON metadata recorded on the end event.
    #[builder(default)]
    pub metadata: Option<Json>,
    /// Optional normalized response annotation produced by a response codec.
    #[builder(default)]
    pub annotated_response: Option<Arc<AnnotatedLlmResponse>>,
    /// Optional response codec used to produce an annotation from sanitized event data.
    #[builder(default)]
    pub response_codec: Option<Arc<dyn LlmResponseCodec>>,
    /// Optional timestamp recorded on the emitted end event. When omitted, the
    /// runtime records the current UTC time, or one microsecond after the
    /// handle start time if the current time is not later.
    #[builder(default)]
    pub timestamp: Option<DateTime<Utc>>,
}

fn create_llm_handle(params: CreateLlmHandleParams<'_>) -> Result<LlmHandle> {
    ensure_runtime_owner()?;
    let context = global_context();
    let state = context
        .read()
        .map_err(|error| FlowError::Internal(error.to_string()))?;
    Ok(state.create_llm_handle(params))
}

fn request_turn_projection_needed<T>(
    items: &[T],
    is_user: &impl Fn(&T) -> bool,
    is_instruction: &impl Fn(&T) -> bool,
) -> bool {
    let Some(last_index) = items.len().checked_sub(1) else {
        return false;
    };
    match items.iter().rposition(is_user) {
        Some(start) => items[..start].iter().any(|item| !is_instruction(item)),
        None => items
            .iter()
            .enumerate()
            .any(|(index, item)| index != last_index && !is_instruction(item)),
    }
}

fn retain_current_request_turn<T>(
    items: &mut Vec<T>,
    is_user: impl Fn(&T) -> bool,
    is_instruction: impl Fn(&T) -> bool,
) -> bool {
    if !request_turn_projection_needed(items, &is_user, &is_instruction) {
        return false;
    }
    let last_index = items.len() - 1;
    let Some(start) = items.iter().rposition(is_user) else {
        let mut index = 0;
        items.retain(|item| {
            let retain = index == last_index || is_instruction(item);
            index += 1;
            retain
        });
        return true;
    };
    let mut current_turn = items.split_off(start);
    items.retain(is_instruction);
    items.append(&mut current_turn);
    true
}

// Responses messages with provider fields (for example an item ID) stay native
// for lossless encoding. Their explicit role still defines the telemetry turn.
fn request_message_role(message: &Message) -> Option<&str> {
    match message {
        Message::User { .. } => Some("user"),
        Message::System { .. } => Some("system"),
        Message::Developer { .. } => Some("developer"),
        Message::ProviderNative {
            provider,
            kind,
            value,
        } if provider == "openai_responses" && kind == "message" => {
            value.get("role").and_then(Json::as_str)
        }
        _ => None,
    }
}

fn project_llm_request_to_current_user_turn(
    request: &mut LlmRequest,
    annotated_request: &mut Option<Arc<AnnotatedLlmRequest>>,
    request_codec: Option<&dyn LlmCodec>,
) {
    let Some(annotation) = annotated_request.as_mut() else {
        return;
    };
    if !request_turn_projection_needed(
        &annotation.messages,
        &|message| request_message_role(message) == Some("user"),
        &|message| matches!(request_message_role(message), Some("system" | "developer")),
    ) {
        return;
    }
    let original_annotation = request_codec.map(|_| Arc::clone(annotation));
    let projected = limit_annotated_request_history_to_current_user_turn(Arc::make_mut(annotation));
    debug_assert!(projected);
    if let Some(codec) = request_codec {
        match codec.encode(annotation, request) {
            Ok(encoded) => *request = encoded,
            Err(_) => {
                log::warn!(
                    target: "nemo_relay.observability",
                    event = "projection_failed",
                    projection = "llm_current_turn",
                    recovery = "preserve_full_history";
                    "LLM request projection failed; preserving full event history"
                );
                *annotation = original_annotation
                    .expect("codec-backed projection should preserve the original annotation")
            }
        }
    }
}

fn limit_annotated_request_history_to_current_user_turn(
    annotated_request: &mut AnnotatedLlmRequest,
) -> bool {
    retain_current_request_turn(
        &mut annotated_request.messages,
        |message| request_message_role(message) == Some("user"),
        |message| matches!(request_message_role(message), Some("system" | "developer")),
    )
}

// Keep a comparison copy only when sanitizers can change request annotations.
async fn sanitize_observable_llm_request(
    request: LlmRequest,
    request_codec: &Option<Arc<dyn LlmCodec>>,
    entries: &[Guardrail<LlmSanitizeRequestFn>],
) -> (Option<LlmRequest>, bool) {
    if entries.is_empty() {
        return (Some(request), false);
    }
    let mut context = LlmSanitizeRequestContext::for_request_codec(request_codec.clone());
    let refresh = AnnotationRefresh::tracked();
    context.annotation_refresh = refresh.clone();
    let sanitized = NemoRelayContextState::llm_sanitize_request_snapshot_chain(
        request.clone(),
        context,
        entries,
    )
    .await;
    let changed = refresh.is_required()
        || sanitized
            .as_ref()
            .is_some_and(|sanitized| sanitized != &request);
    (sanitized, changed)
}

#[cfg(test)]
async fn emit_llm_start_with_subscribers(
    handle: &LlmHandle,
    request: &LlmRequest,
    annotated_request: Option<Arc<AnnotatedLlmRequest>>,
    request_codec: Option<Arc<dyn LlmCodec>>,
    subscribers: &[EventSubscriberFn],
) -> Result<()> {
    ensure_runtime_owner()?;
    let (entries, full_payloads_enabled) = {
        let scope_stack = handle.captured_scope_stack();
        let scope_locals = scope_stack
            .read()
            .expect("scope stack lock poisoned")
            .snapshot_scope_local_registries(|registries| {
                &registries.llm_sanitize_request_guardrails
            });
        let scope_local_refs = scope_locals.iter().collect::<Vec<_>>();
        let context = global_context();
        let state = context
            .read()
            .map_err(|error| FlowError::Internal(error.to_string()))?
            .registry_snapshot(&[RuntimeRegistrationKind::LlmSanitizeRequestGuardrail]);
        (
            state.llm_sanitize_request_entries(&scope_local_refs),
            state.observability_full_payloads_enabled,
        )
    };
    let observable_request = remove_observability_credential_headers(request.clone());
    let (mut sanitized_request, refresh_annotation) =
        sanitize_observable_llm_request(observable_request, &request_codec, &entries).await;
    let mut annotated_request = match (sanitized_request.as_ref(), request_codec.as_deref()) {
        (Some(sanitized_request), Some(codec)) if refresh_annotation => {
            codec.decode(sanitized_request).ok().map(Arc::new)
        }
        (Some(_), _) if !refresh_annotation => annotated_request,
        (None, _) => None,
        (Some(_), _) => None,
    };
    let scope_stack = handle.captured_scope_stack();
    let agent_is_fresh = {
        let mut scope_guard = scope_stack.write().expect("scope stack lock poisoned");
        scope_guard.take_agent_freshness(handle.parent_uuid)
    };
    if !full_payloads_enabled
        && !agent_is_fresh
        && let Some(sanitized_request) = sanitized_request.as_mut()
    {
        project_llm_request_to_current_user_turn(
            sanitized_request,
            &mut annotated_request,
            request_codec.as_deref(),
        );
    }
    let input = sanitized_request.map(llm_request_event_input);
    let event = {
        let context = global_context();
        let state = context
            .read()
            .map_err(|error| FlowError::Internal(error.to_string()))?;
        state.build_llm_start_event(handle, input, annotated_request)
    };
    queue_sanitized_event_with_scope_stack(event, subscribers, scope_stack);
    Ok(())
}

fn queue_llm_start_with_subscribers(
    handle: &LlmHandle,
    request: LlmRequest,
    annotated_request: Option<Arc<AnnotatedLlmRequest>>,
    request_codec: Option<Arc<dyn LlmCodec>>,
    subscribers: &[EventSubscriberFn],
) -> Result<()> {
    ensure_runtime_owner()?;
    let scope_stack = handle.captured_scope_stack().clone();
    let scope_locals = {
        let scope_guard = scope_stack.read().expect("scope stack lock poisoned");
        scope_guard.snapshot_scope_local_registries(|registries| {
            &registries.llm_sanitize_request_guardrails
        })
    };
    let (entries, full_payloads_enabled) = {
        let scope_local_refs = scope_locals.iter().collect::<Vec<_>>();
        let context = global_context();
        let state = context
            .read()
            .map_err(|error| FlowError::Internal(error.to_string()))?
            .registry_snapshot(&[RuntimeRegistrationKind::LlmSanitizeRequestGuardrail]);
        (
            state.llm_sanitize_request_entries(&scope_local_refs),
            state.observability_full_payloads_enabled,
        )
    };
    let agent_is_fresh = {
        let mut scope_guard = scope_stack.write().expect("scope stack lock poisoned");
        scope_guard.take_agent_freshness(handle.parent_uuid)
    };
    let observable_request = remove_observability_credential_headers(request);
    let queued_handle = handle.clone();
    let event = {
        let context = global_context();
        let state = context
            .read()
            .map_err(|error| FlowError::Internal(error.to_string()))?;
        state.build_llm_start_event(handle, None, None)
    };
    let event_sanitizers = snapshot_event_sanitizers(&event, &scope_stack).unwrap_or_default();
    dispatch_transformed_event(
        event,
        Box::new(move |event| {
            Box::pin(async move {
                let (mut sanitized_request, refresh_annotation) =
                    sanitize_observable_llm_request(observable_request, &request_codec, &entries)
                        .await;
                let mut annotation = match (sanitized_request.as_ref(), request_codec.as_deref()) {
                    (Some(sanitized), Some(codec)) if refresh_annotation => {
                        codec.decode(sanitized).ok().map(Arc::new)
                    }
                    (Some(_), _) if !refresh_annotation => annotated_request,
                    _ => None,
                };
                if !full_payloads_enabled
                    && !agent_is_fresh
                    && let Some(sanitized_request) = sanitized_request.as_mut()
                {
                    project_llm_request_to_current_user_turn(
                        sanitized_request,
                        &mut annotation,
                        request_codec.as_deref(),
                    );
                }
                let input = sanitized_request.map(llm_request_event_input);
                global_context()
                    .read()
                    .map(|state| state.build_llm_start_event(&queued_handle, input, annotation))
                    .unwrap_or(event)
            })
        }),
        event_sanitizers,
        subscribers,
        scope_stack,
    );
    Ok(())
}

// Preserve the serialized request envelope while moving its already-JSON fields.
fn llm_request_event_input(request: LlmRequest) -> Json {
    Json::Object(serde_json::Map::from_iter([
        ("headers".into(), Json::Object(request.headers)),
        ("content".into(), request.content),
    ]))
}

/// Header-name segments that mark a credential, such as `x-custom-auth` or
/// `x-amz-security-token`. Names are split on `-` and `_` and compared whole,
/// so `x-author` or `x-tokenizer` are kept.
const OBSERVABILITY_CREDENTIAL_HEADER_SEGMENTS: [&str; 11] = [
    "auth",
    "authorization",
    "oauth",
    "token",
    "secret",
    "password",
    "passwd",
    "cookie",
    "credential",
    "credentials",
    "signature",
];

fn is_observability_credential_header(name: &str) -> bool {
    if OBSERVABILITY_CREDENTIAL_HEADERS
        .iter()
        .any(|credential_header| name.eq_ignore_ascii_case(credential_header))
    {
        return true;
    }
    let name = name.to_ascii_lowercase();
    let segments: Vec<&str> = name.split(['-', '_']).collect();
    segments
        .iter()
        .any(|segment| OBSERVABILITY_CREDENTIAL_HEADER_SEGMENTS.contains(segment))
        || segments.contains(&"apikey")
        || segments.windows(2).any(|pair| pair == ["api", "key"])
}

fn remove_observability_credential_headers(mut request: LlmRequest) -> LlmRequest {
    request
        .headers
        .retain(|name, _| !is_observability_credential_header(name));
    request
}

/// Synchronous test seam retained for lifecycle unit tests. Public manual
/// lifecycle emission is synchronous too, but its work is queued; this helper
/// exercises the managed start-event transformation directly.
#[cfg(test)]
fn emit_llm_start(
    handle: &LlmHandle,
    request: &LlmRequest,
    annotated_request: Option<Arc<AnnotatedLlmRequest>>,
    request_codec: Option<Arc<dyn LlmCodec>>,
) -> Result<()> {
    let scope_subscribers = {
        let scope_stack = handle.captured_scope_stack();
        let scope_guard = scope_stack.read().expect("scope stack lock poisoned");
        scope_guard.collect_scope_local_subscribers()
    };
    let subscribers = snapshot_event_subscribers(scope_subscribers)?;
    crate::api::runtime::subscriber_dispatcher::block_on_sanitizer_future(
        emit_llm_start_with_subscribers(
            handle,
            request,
            annotated_request,
            request_codec,
            &subscribers,
        ),
    )
    .map_err(FlowError::Internal)?
}

async fn emit_pending_request_marks(
    handle: &LlmHandle,
    marks: Vec<PendingMarkSpec>,
    subscribers: &[EventSubscriberFn],
) -> Result<()> {
    if marks.is_empty() {
        return Ok(());
    }
    ensure_runtime_owner()?;
    let timestamp = handle.started_at + TimeDelta::microseconds(1);
    for (index, mark) in marks.into_iter().enumerate() {
        let metadata = match metadata_with_log_severity(mark.metadata, mark.severity) {
            Ok(metadata) => metadata,
            Err(error) => {
                let llm_uuid = handle.uuid.to_string();
                log::warn!(
                    target: "nemo_relay.observability",
                    event = "llm_pending_mark_dropped",
                    llm_name = handle.name.as_str(),
                    llm_uuid = llm_uuid.as_str(),
                    pending_mark_index = index,
                    pending_mark_name = mark.name.as_str();
                    "LLM pending mark was dropped because its severity metadata is invalid: {error}"
                );
                continue;
            }
        };
        let event = Event::Mark(MarkEvent::new(
            BaseEvent::builder()
                .name(mark.name)
                .parent_uuid(handle.uuid)
                .timestamp(timestamp)
                .data_opt(mark.data)
                .data_schema_opt(mark.data_schema)
                .metadata_opt(metadata)
                .build(),
            mark.category,
            mark.category_profile,
        ));
        queue_sanitized_event_with_scope_stack(event, subscribers, handle.captured_scope_stack());
    }
    Ok(())
}

pub(crate) async fn emit_optimization_marks(handle: &LlmHandle, subscribers: &[EventSubscriberFn]) {
    emit_optimization_marks_with_async(
        handle,
        subscribers,
        |event| async { Some(event) },
        |event, subscribers| {
            queue_sanitized_event_with_scope_stack(
                event.clone(),
                subscribers,
                handle.captured_scope_stack(),
            )
        },
    )
    .await;
}

pub(crate) async fn emit_reserved_optimization_marks(
    handle: &LlmHandle,
    subscribers: &[EventSubscriberFn],
) {
    emit_optimization_marks_with_async(
        handle,
        subscribers,
        |event| async { Some(event) },
        |event, subscribers| {
            let sanitizers =
                snapshot_event_sanitizers(event, handle.captured_scope_stack()).unwrap_or_default();
            dispatch_reserved_sanitized_event(
                event.clone(),
                sanitizers,
                subscribers,
                handle.captured_scope_stack().clone(),
                None,
            )
        },
    )
    .await;
}

/// Queue optimization marks from a synchronous lifecycle API.
///
/// The public manual lifecycle APIs must not await middleware. Capture each
/// event's sanitizer chain now and enqueue the immutable snapshots ahead of
/// the corresponding end event, preserving publication order.
fn enqueue_optimization_marks(handle: &LlmHandle, subscribers: &[EventSubscriberFn]) {
    let contributions = handle.optimization_recorder.unemitted_with_timestamps();
    if contributions.is_empty() || ensure_runtime_owner().is_err() {
        return;
    }
    let scope_stack = handle.captured_scope_stack().clone();
    for (contribution, recorded_at) in contributions {
        let event = optimization_mark_event(handle, &contribution, recorded_at);
        let sanitizers = snapshot_event_sanitizers(&event, &scope_stack).unwrap_or_default();
        if dispatch_sanitized_event(event, sanitizers, subscribers, scope_stack.clone()) {
            handle.optimization_recorder.mark_emitted(1);
        } else {
            break;
        }
    }
}

async fn emit_optimization_marks_with_async<F, Fut>(
    handle: &LlmHandle,
    subscribers: &[EventSubscriberFn],
    mut sanitize: F,
    mut enqueue: impl FnMut(&Event, &[EventSubscriberFn]) -> bool,
) where
    F: FnMut(Event) -> Fut,
    Fut: Future<Output = Option<Event>>,
{
    let contributions = handle.optimization_recorder.unemitted_with_timestamps();
    if contributions.is_empty() {
        return;
    }
    if ensure_runtime_owner().is_err() {
        log::warn!(
            target: "nemo_relay.observability",
            event = "optimization_marks_skipped",
            reason = "runtime_owner_unavailable",
            contribution_count = contributions.len();
            "LLM optimization marks were skipped"
        );
        return;
    }
    for (contribution, recorded_at) in contributions {
        let event = optimization_mark_event(handle, &contribution, recorded_at);
        let Some(event) = sanitize(event).await else {
            // Sanitizers currently rewrite fields rather than intentionally
            // dropping events. `None` means the sanitizer context was
            // unavailable, so preserve this ordered suffix for a later retry.
            break;
        };
        if enqueue(&event, subscribers) {
            handle.optimization_recorder.mark_emitted(1);
        } else {
            // Preserve this item and the remaining ordered suffix for a later
            // lifecycle boundary. Accounting remains best effort and must not
            // alter the provider result.
            break;
        }
    }
}

fn optimization_mark_event(
    handle: &LlmHandle,
    contribution: &nemo_relay_types::codec::optimization::LlmOptimizationContribution,
    recorded_at: DateTime<Utc>,
) -> Event {
    let offset = contribution.sequence.unwrap_or(0).saturating_add(2);
    let offset = i64::try_from(offset).unwrap_or(i64::MAX);
    let request_ordered_timestamp = handle.started_at + TimeDelta::microseconds(offset);
    Event::Mark(MarkEvent::new(
        BaseEvent::builder()
            .name("nemo_relay.llm.optimization")
            .parent_uuid(handle.uuid)
            .timestamp(recorded_at.max(request_ordered_timestamp))
            .data(serde_json::to_value(contribution).unwrap_or(Json::Null))
            .data_schema(DataSchema {
                name: "nemo.relay.llm_optimization_contribution".to_string(),
                version: "1".to_string(),
            })
            .build(),
        Some(EventCategory::custom()),
        Some(
            CategoryProfile::builder()
                .subtype("nemo_relay.llm.optimization")
                .build(),
        ),
    ))
}

/// Synchronous test seam for optimization-mark accounting. Production paths
/// always use [`emit_optimization_marks_with_async`]; unit tests use this seam
/// to isolate cursor behavior from asynchronous event publication.
#[cfg(test)]
fn emit_optimization_marks_with<F>(
    handle: &LlmHandle,
    subscribers: &[EventSubscriberFn],
    mut sanitize: F,
    mut enqueue: impl FnMut(&Event, &[EventSubscriberFn]) -> bool,
) where
    F: FnMut(Event) -> Option<Event>,
{
    let contributions = handle.optimization_recorder.unemitted_with_timestamps();
    if contributions.is_empty() || ensure_runtime_owner().is_err() {
        return;
    }
    for (contribution, recorded_at) in contributions {
        let event = optimization_mark_event(handle, &contribution, recorded_at);
        let Some(event) = sanitize(event) else {
            break;
        };
        if enqueue(&event, subscribers) {
            handle.optimization_recorder.mark_emitted(1);
        } else {
            break;
        }
    }
}

/// Start a manual LLM lifecycle span.
///
/// This emits an LLM-start event after applying sanitize-request guardrails to
/// the payload recorded for observability.
///
/// If a sanitizer errors or panics, Relay omits the payload and request
/// annotation and does not run remaining sanitizers.
///
/// # Parameters
/// - `name`: Logical provider or model family name recorded on the span.
/// - `request`: Raw [`LlmRequest`] associated with the span.
/// - `parent`: Optional explicit parent scope.
/// - `attributes`: LLM attribute bitflags applied to the span.
/// - `data`: Optional application payload stored on the returned handle. The
///   emitted start event data is the sanitized `request` payload.
/// - `metadata`: Optional JSON metadata recorded on the start event.
/// - `model_name`: Optional normalized model name recorded separately from the
///   request payload.
/// - `annotated_request`: Optional normalized request annotation produced by a
///   codec.
/// - `codec`: Optional codec for sanitizing the request copy saved in telemetry.
///   Relay also uses it to create or update that copy's request annotation.
/// - `timestamp`: Optional timestamp recorded as the handle start time and on
///   the emitted start event. When `None`, the current UTC time is used.
///
/// # Returns
/// A [`Result`] containing the created [`LlmHandle`] after its start-event
/// snapshot has been submitted for queued publication.
///
/// # Errors
/// Returns an error when the runtime owner check fails or when internal state
/// cannot be read safely. Dispatcher submission failures are logged because
/// observability publication is best effort.
///
/// # Notes
/// The runtime removes credential headers from the event-only request copy
/// before sanitize-request guardrails run: the standard names
/// (`authorization`, `proxy-authorization`, `cookie`, `x-api-key`, `api-key`,
/// `anthropic-api-key`, and `x-goog-api-key`) and any name with a `-`/`_`
/// segment such as `auth`, `token`, `secret`, `password`, `cookie`,
/// `credential`, `signature` or `api-key` (for example `x-custom-auth` or
/// `x-amz-security-token`). This does not change the
/// caller-owned [`LlmRequest`]. By default, Relay records the full request
/// history for the first LLM call in an agent scope and the first call after
/// compaction. For later calls, Relay limits the request annotation to the
/// current user turn. With a request codec, Relay applies the same limit to the
/// request copy saved in the event. Both managed and manual calls use this rule.
/// The provider request stays unchanged. Set the observability plugin's
/// `enable_full_payloads` option to keep the full request history in events.
pub fn llm_call(mut params: LlmCallParams<'_>) -> Result<LlmHandle> {
    let annotation_depth = AnnotatedLlmRequest::enforce_json_depth(&mut params.annotated_request);
    enforce_json_depth(params.data.iter_mut().chain(&mut params.metadata)).and(annotation_depth)?;
    params.request.validate_json_depth()?;
    let handle_params = CreateLlmHandleParams::builder()
        .name(params.name)
        .parent_uuid_opt(resolve_parent_uuid(params.parent))
        .attributes(params.attributes)
        .data_opt(params.data)
        .metadata_opt(params.metadata)
        .model_name_opt(params.model_name)
        .timestamp_opt(params.timestamp)
        .build();
    let handle = create_llm_handle(handle_params)?;
    let scope_stack = handle.captured_scope_stack().clone();
    let (scope_locals, scope_subscribers, agent_is_fresh) = {
        let mut scope_guard = scope_stack
            .write()
            .map_err(|error| FlowError::Internal(error.to_string()))?;
        let scope_locals = scope_guard.snapshot_scope_local_registries(|registries| {
            &registries.llm_sanitize_request_guardrails
        });
        let scope_subscribers = scope_guard.collect_scope_local_subscribers();
        let agent_is_fresh = scope_guard.take_agent_freshness(handle.parent_uuid);
        (scope_locals, scope_subscribers, agent_is_fresh)
    };
    let (entries, subscribers, full_payloads_enabled) = {
        let scope_local_refs = scope_locals.iter().collect::<Vec<_>>();
        let context = global_context();
        let state = context
            .read()
            .map_err(|error| FlowError::Internal(error.to_string()))?
            .registry_snapshot(&[
                RuntimeRegistrationKind::LlmSanitizeRequestGuardrail,
                RuntimeRegistrationKind::Subscriber,
            ]);
        let subscribers = state.collect_event_subscribers(&scope_subscribers);
        let entries = state.llm_sanitize_request_entries(&scope_local_refs);
        let full_payloads_enabled = state.observability_full_payloads_enabled;
        (entries, subscribers, full_payloads_enabled)
    };
    // Middleware and event publication only observe a credential-free copy.
    // Keep `params.request` untouched: it remains the caller/provider request.
    let request = remove_observability_credential_headers(params.request.clone());
    let annotated_request = params.annotated_request;
    let request_codec = params.codec;
    let event = {
        let context = global_context();
        let state = context
            .read()
            .map_err(|error| FlowError::Internal(error.to_string()))?;
        state.build_llm_start_event(&handle, None, None)
    };
    let queued_handle = handle.clone();
    let event_sanitizers = snapshot_event_sanitizers(&event, &scope_stack).unwrap_or_default();
    dispatch_transformed_event(
        event,
        Box::new(move |event| {
            Box::pin(async move {
                let (mut sanitized_request, refresh_annotation) =
                    sanitize_observable_llm_request(request, &request_codec, &entries).await;
                let mut annotation = match (sanitized_request.as_ref(), request_codec.as_deref()) {
                    (Some(sanitized), Some(codec))
                        if refresh_annotation || annotated_request.is_none() =>
                    {
                        codec.decode(sanitized).ok().map(Arc::new)
                    }
                    (Some(_), _) if !refresh_annotation => annotated_request,
                    _ => None,
                };
                if !full_payloads_enabled
                    && !agent_is_fresh
                    && let Some(sanitized_request) = sanitized_request.as_mut()
                {
                    project_llm_request_to_current_user_turn(
                        sanitized_request,
                        &mut annotation,
                        request_codec.as_deref(),
                    );
                }
                let input = sanitized_request.map(llm_request_event_input);
                let context = global_context();
                match context.read() {
                    Ok(state) => state.build_llm_start_event(&queued_handle, input, annotation),
                    Err(_) => event,
                }
            })
        }),
        event_sanitizers,
        &subscribers,
        scope_stack,
    );
    Ok(handle)
}

struct LlmEndPayload {
    data: Option<Json>,
    annotated_response: Option<Arc<AnnotatedLlmResponse>>,
    decode_error: Option<FlowError>,
}

/// Queue a provisional LLM END event and replace its observability-only
/// payload on the serial publication path before event sanitizers run.
fn queue_llm_end_event(
    event: Event,
    transform: EventTransformFn,
    subscribers: &[EventSubscriberFn],
    scope_stack: ScopeStackHandle,
    observer: Option<EventObserverFn>,
) {
    let event_sanitizers = snapshot_event_sanitizers(&event, &scope_stack).unwrap_or_default();
    dispatch_observed_transformed_event(
        event,
        transform,
        event_sanitizers,
        subscribers,
        scope_stack,
        observer,
    );
}

async fn build_llm_end_payload(
    handle: &LlmHandle,
    response: Json,
    fallback_data: Option<Json>,
    annotated_response: Option<Arc<AnnotatedLlmResponse>>,
    response_codec: Option<Arc<dyn LlmResponseCodec>>,
    entries: &[crate::api::registry::Guardrail<crate::api::runtime::LlmSanitizeResponseFn>],
    telemetry_policy: Option<gateway::ResponseTelemetryPolicy>,
) -> LlmEndPayload {
    let response_was_null_without_fallback = response.is_null() && fallback_data.is_none();
    let response = if response.is_null() {
        fallback_data.unwrap_or(response)
    } else {
        response
    };
    // Comparing payloads matters only when a sanitizer can invalidate a supplied annotation.
    let original_response =
        (!entries.is_empty() && annotated_response.is_some()).then(|| response.clone());
    let refresh = telemetry_policy
        .as_ref()
        .map(|policy| policy.annotation_refresh.clone())
        .unwrap_or_else(|| {
            if original_response.is_some() {
                AnnotationRefresh::tracked()
            } else {
                Default::default()
            }
        });
    let sanitized_response = if entries.is_empty() {
        Some(response)
    } else {
        let mut context = LlmSanitizeResponseContext::for_response_codec(response_codec.clone());
        context.annotation_refresh = refresh.clone();
        NemoRelayContextState::llm_sanitize_response_snapshot_chain(response, context, entries)
            .await
    };
    let refresh_annotation = refresh.is_required()
        || original_response
            .as_ref()
            .zip(sanitized_response.as_ref())
            .is_some_and(|(original, sanitized)| original != sanitized);
    if let Some(policy) = telemetry_policy {
        policy.record_response_acceptance(sanitized_response.is_some());
    }
    let data = match sanitized_response {
        Some(response) if response_was_null_without_fallback && response.is_null() => None,
        response => response,
    };
    let annotation_omitted = data.as_ref().is_none_or(Json::is_null);
    let (mut annotated_response, decode_error) = if annotation_omitted {
        (None, None)
    } else {
        resolve_llm_end_annotation(
            (!refresh_annotation)
                .then_some(annotated_response)
                .flatten(),
            response_codec,
            data.as_ref(),
            &handle.name,
        )
    };
    let pricing = crate::pricing::active_pricing_resolver();
    let summary = finalize_optimization_summary(
        &handle.optimization_recorder,
        annotated_response.as_mut(),
        handle.model_name.as_deref(),
        pricing.as_ref(),
    );
    if !annotation_omitted
        && annotated_response.is_none()
        && let Some(summary) = summary
    {
        annotated_response = Some(AnnotatedLlmResponse {
            optimization_summary: Some(summary),
            ..AnnotatedLlmResponse::default()
        });
    }
    LlmEndPayload {
        data,
        annotated_response: annotated_response.map(Arc::new),
        decode_error,
    }
}

/// Finish a manual LLM lifecycle span.
///
/// This emits an LLM-end event for a handle previously returned by
/// [`llm_call`].
///
/// # Parameters
/// - `handle`: LLM handle to close.
/// - `response`: Raw provider response associated with the end event.
/// - `data`: Optional application payload retained for compatibility. When the
///   raw `response` is JSON null, this payload is sanitized in its place.
/// - `metadata`: Optional JSON metadata recorded on the end event.
/// - `annotated_response`: Optional normalized response annotation produced by
///   a response codec. When omitted and `response_codec` is supplied, the
///   annotation is decoded from the sanitized end-event payload.
/// - `response_codec`: Optional response codec used to produce a normalized
///   response annotation from the sanitized end-event payload.
/// - `timestamp`: Optional timestamp recorded on the emitted end event. When
///   `None`, the runtime uses the current UTC time, or one microsecond after
///   the handle start time if the current time is not later.
///
/// # Returns
/// A [`Result`] that is `Ok(())` when the end event has been queued for
/// sanitization and publication.
///
/// # Errors
/// Returns an error when the runtime owner check fails or internal state cannot
/// be read safely. Dispatcher submission failures are logged because
/// observability publication is best effort. Sanitizer errors discovered during
/// queued publication are logged and fail closed by omitting the governed payload.
/// Response-codec errors retain their documented fallback behavior.
///
/// # Notes
/// Sanitize-response guardrails affect only the emitted end-event payload, not
/// the caller-owned `response` value. If a sanitizer errors or panics, Relay
/// omits the payload and response annotation and does not run remaining sanitizers.
/// When model pricing is configured, Relay estimates missing cost on a supplied
/// or decoded response annotation that contains matching model and usage data.
/// To report a failed call, pass `otel.status_code: "ERROR"` in `metadata`, with
/// an optional `otel.status_description` and `error.type`. For a neutral outcome,
/// such as a client cancelling a response, pass `otel.status_code: "UNSET"`.
/// Relay keeps that status and removes any status description. If you do not set
/// `"ERROR"` or `"UNSET"`, the end event defaults to `OK`.
pub fn llm_call_end(params: LlmCallEndParams<'_>) -> Result<()> {
    llm_call_end_inner(params, None)
}

fn llm_call_end_inner(
    mut params: LlmCallEndParams<'_>,
    telemetry: Option<gateway::ResponseTelemetrySender>,
) -> Result<()> {
    let annotation_depth = AnnotatedLlmResponse::enforce_json_depth(&mut params.annotated_response);
    enforce_json_depth(
        [&mut params.response]
            .into_iter()
            .chain(&mut params.data)
            .chain(&mut params.metadata),
    )
    .and(annotation_depth)?;
    ensure_runtime_owner()?;
    let scope_stack = params.handle.captured_scope_stack().clone();
    let (scope_locals, scope_subscribers) = {
        let scope_guard = scope_stack
            .read()
            .map_err(|error| FlowError::Internal(error.to_string()))?;
        (
            scope_guard.snapshot_scope_local_registries(|registries| {
                &registries.llm_sanitize_response_guardrails
            }),
            scope_guard.collect_scope_local_subscribers(),
        )
    };
    let (entries, subscribers) = {
        let scope_local_refs = scope_locals.iter().collect::<Vec<_>>();
        let context = global_context();
        let state = context
            .read()
            .map_err(|error| FlowError::Internal(error.to_string()))?
            .registry_snapshot(&[
                RuntimeRegistrationKind::LlmSanitizeResponseGuardrail,
                RuntimeRegistrationKind::Subscriber,
            ]);
        let subscribers = state.collect_event_subscribers(&scope_subscribers);
        (
            state.llm_sanitize_response_entries(&scope_local_refs),
            subscribers,
        )
    };
    let response = params.response;
    let fallback_data = params.data;
    let handle = params.handle.clone();
    let metadata = params.metadata;
    let timestamp = params.timestamp;
    let annotated_response = params.annotated_response;
    let response_codec = params.response_codec;
    handle.optimization_recorder.close_for_finalization(None);
    enqueue_optimization_marks(&handle, &subscribers);
    let event = {
        let context = global_context();
        let state = context
            .read()
            .map_err(|error| FlowError::Internal(error.to_string()))?;
        state.build_llm_end_event(
            EndLlmHandleParams::builder()
                .handle(&handle)
                .data(Json::Null)
                .metadata_opt(metadata.clone())
                .annotated_response_opt(annotated_response.clone())
                .timestamp_opt(timestamp)
                .build(),
        )
    };
    let event_sanitizers = snapshot_event_sanitizers(&event, &scope_stack).unwrap_or_default();
    let (telemetry_policy, observer) = gateway::observe_response_telemetry(telemetry);
    dispatch_observed_transformed_event(
        event,
        Box::new(move |event| {
            Box::pin(async move {
                let payload = build_llm_end_payload(
                    &handle,
                    response,
                    fallback_data,
                    annotated_response,
                    response_codec,
                    &entries,
                    telemetry_policy,
                )
                .await;
                if let Some(error) = payload.decode_error {
                    log::error!(
                        target: "nemo_relay.runtime",
                        event = "manual_llm_response_codec_failed";
                        "Manual LLM response annotation failed during queued publication: {error}"
                    );
                }
                let context = global_context();
                let Ok(state) = context.read() else {
                    return event;
                };
                let end_metadata = match metadata
                    .as_ref()
                    .and_then(|value| value.get("otel.status_code"))
                    .and_then(Json::as_str)
                {
                    Some("ERROR") => metadata,
                    Some("UNSET") => metadata_with_otel_status(metadata, "UNSET", None),
                    _ => metadata_with_otel_status(metadata, "OK", None),
                };
                state.build_llm_end_event(
                    EndLlmHandleParams::builder()
                        .handle(&handle)
                        .data_opt(payload.data)
                        .metadata_opt(end_metadata)
                        .annotated_response_opt(payload.annotated_response)
                        .timestamp_opt(timestamp)
                        .build(),
                )
            })
        }),
        event_sanitizers,
        &subscribers,
        scope_stack,
        observer,
    );
    Ok(())
}

async fn managed_llm_call_end(
    params: LlmCallEndParams<'_>,
    lifecycle_subscribers: Option<&[EventSubscriberFn]>,
    telemetry: Option<gateway::ResponseTelemetrySender>,
) -> Result<()> {
    let LlmCallEndParams {
        handle,
        response,
        data,
        metadata,
        annotated_response,
        response_codec,
        timestamp,
    } = params;
    let timestamp = timestamp.unwrap_or_else(Utc::now);
    ensure_runtime_owner()?;
    let (scope_locals, scope_subscribers) = {
        let scope_stack = handle.captured_scope_stack();
        let scope_guard = scope_stack.read().expect("scope stack lock poisoned");
        (
            scope_guard.snapshot_scope_local_registries(|registries| {
                &registries.llm_sanitize_response_guardrails
            }),
            scope_guard.collect_scope_local_subscribers(),
        )
    };
    let (entries, subscribers) = {
        let scope_local_refs = scope_locals.iter().collect::<Vec<_>>();
        let subscribers = match lifecycle_subscribers {
            Some(subscribers) => subscribers.to_vec(),
            None => snapshot_event_subscribers(scope_subscribers)?,
        };
        let context = global_context();
        let state = context
            .read()
            .map_err(|error| FlowError::Internal(error.to_string()))?
            .registry_snapshot(&[RuntimeRegistrationKind::LlmSanitizeResponseGuardrail]);
        let entries = state.llm_sanitize_response_entries(&scope_local_refs);
        (entries, subscribers)
    };
    handle.optimization_recorder.close_for_finalization(None);
    enqueue_optimization_marks(handle, &subscribers);
    let queued_handle = handle.clone();
    let event = {
        let context = global_context();
        let state = context
            .read()
            .map_err(|error| FlowError::Internal(error.to_string()))?;
        let end_metadata = metadata_with_otel_status(metadata.clone(), "OK", None);
        state.build_llm_end_event(
            EndLlmHandleParams::builder()
                .handle(handle)
                .data(Json::Null)
                .metadata_opt(end_metadata)
                .timestamp(timestamp)
                .build(),
        )
    };
    let scope_stack = handle.captured_scope_stack().clone();
    let (telemetry_policy, observer) = gateway::observe_response_telemetry(telemetry);
    queue_llm_end_event(
        event,
        Box::new(move |event| {
            Box::pin(async move {
                let payload = build_llm_end_payload(
                    &queued_handle,
                    response,
                    data,
                    annotated_response,
                    response_codec,
                    &entries,
                    telemetry_policy,
                )
                .await;
                if let Some(error) = payload.decode_error {
                    log::error!(
                        target: "nemo_relay.runtime",
                        event = "managed_llm_response_codec_failed";
                        "Managed LLM response annotation failed during queued publication: {error}"
                    );
                }
                let context = global_context();
                let Ok(state) = context.read() else {
                    return event;
                };
                let end_metadata = metadata_with_otel_status(metadata, "OK", None);
                state.build_llm_end_event(
                    EndLlmHandleParams::builder()
                        .handle(&queued_handle)
                        .data_opt(payload.data)
                        .metadata_opt(end_metadata)
                        .annotated_response_opt(payload.annotated_response)
                        .timestamp(timestamp)
                        .build(),
                )
            })
        }),
        &subscribers,
        scope_stack,
        observer,
    );
    Ok(())
}

#[cfg(test)]
fn sanitize_context_for_request_codec(codec: Option<&dyn LlmCodec>) -> LlmSanitizeRequestContext {
    LlmSanitizeRequestContext::with_identity(
        codec.map_or(LlmCodecIdentity::None, LlmCodec::codec_identity),
    )
}

#[cfg(test)]
pub(crate) fn sanitize_context_for_response_codec(
    codec: Option<&dyn LlmResponseCodec>,
) -> LlmSanitizeResponseContext {
    LlmSanitizeResponseContext::with_identity(
        codec.map_or(LlmCodecIdentity::None, LlmResponseCodec::codec_identity),
    )
}

fn resolve_llm_end_annotation(
    annotated_response: Option<Arc<AnnotatedLlmResponse>>,
    response_codec: Option<Arc<dyn LlmResponseCodec>>,
    data: Option<&Json>,
    provider_name: &str,
) -> (Option<AnnotatedLlmResponse>, Option<FlowError>) {
    if let Some(annotated_response) = annotated_response {
        let mut annotated_response = (*annotated_response).clone();
        if data.is_none_or(|response| {
            response_codec
                .as_ref()
                .is_none_or(|codec| codec.allows_estimated_cost(response))
        }) {
            attach_estimated_cost_for_provider(&mut annotated_response, Some(provider_name));
        }
        return (Some(annotated_response), None);
    }
    let (Some(codec), Some(response)) = (response_codec, data) else {
        return (None, None);
    };
    match codec.decode_response(response) {
        Ok(mut decoded) => {
            if codec.allows_estimated_cost(response) {
                attach_estimated_cost_for_provider(&mut decoded, Some(provider_name));
            }
            (Some(decoded), None)
        }
        Err(error) => (None, Some(error)),
    }
}

async fn emit_llm_end_without_output(
    handle: &LlmHandle,
    metadata: Option<Json>,
    response_codec: Option<Arc<dyn LlmResponseCodec>>,
    lifecycle_subscribers: Option<&[EventSubscriberFn]>,
) -> Result<()> {
    ensure_runtime_owner()?;
    let timestamp = Utc::now();
    let (scope_locals, scope_subscribers) = {
        let scope_stack = handle.captured_scope_stack();
        let scope_guard = scope_stack.read().expect("scope stack lock poisoned");
        (
            scope_guard.snapshot_scope_local_registries(|registries| {
                &registries.llm_sanitize_response_guardrails
            }),
            scope_guard.collect_scope_local_subscribers(),
        )
    };
    let (entries, subscribers) = {
        let scope_local_refs = scope_locals.iter().collect::<Vec<_>>();
        let subscribers = match lifecycle_subscribers {
            Some(subscribers) => subscribers.to_vec(),
            None => snapshot_event_subscribers(scope_subscribers)?,
        };
        let context = global_context();
        let state = context
            .read()
            .map_err(|error| FlowError::Internal(error.to_string()))?
            .registry_snapshot(&[RuntimeRegistrationKind::LlmSanitizeResponseGuardrail]);
        let entries = state.llm_sanitize_response_entries(&scope_local_refs);
        (entries, subscribers)
    };
    handle.optimization_recorder.close_for_finalization(None);
    enqueue_optimization_marks(handle, &subscribers);
    let queued_handle = handle.clone();
    let fallback_data = handle.data.clone();
    let event = {
        let context = global_context();
        let state = context
            .read()
            .map_err(|error| FlowError::Internal(error.to_string()))?;
        state.build_llm_end_event(
            EndLlmHandleParams::builder()
                .handle(handle)
                .data(Json::Null)
                .metadata_opt(metadata.clone())
                .timestamp(timestamp)
                .build(),
        )
    };
    let scope_stack = handle.captured_scope_stack().clone();
    queue_llm_end_event(
        event,
        Box::new(move |event| {
            Box::pin(async move {
                let had_fallback_data = fallback_data.is_some();
                let data = match fallback_data {
                    Some(data) => {
                        NemoRelayContextState::llm_sanitize_response_snapshot_chain(
                            data,
                            LlmSanitizeResponseContext::for_response_codec(response_codec),
                            &entries,
                        )
                        .await
                    }
                    None => None,
                };
                let annotation_omitted = (had_fallback_data && data.is_none())
                    || data.as_ref().is_some_and(Json::is_null);
                let pricing = crate::pricing::active_pricing_resolver();
                let annotated_response = (!annotation_omitted)
                    .then(|| {
                        finalize_optimization_summary(
                            &queued_handle.optimization_recorder,
                            None,
                            queued_handle.model_name.as_deref(),
                            pricing.as_ref(),
                        )
                    })
                    .flatten()
                    .map(|summary| {
                        Arc::new(AnnotatedLlmResponse {
                            optimization_summary: Some(summary),
                            ..AnnotatedLlmResponse::default()
                        })
                    });
                global_context()
                    .read()
                    .map(|state| {
                        state.build_llm_end_event(
                            EndLlmHandleParams::builder()
                                .handle(&queued_handle)
                                .data_opt(data)
                                .metadata_opt(metadata)
                                .annotated_response_opt(annotated_response)
                                .timestamp(timestamp)
                                .build(),
                        )
                    })
                    .unwrap_or(event)
            })
        }),
        &subscribers,
        scope_stack,
        None,
    );
    Ok(())
}

struct ManagedLlmCompletion {
    handle: Option<LlmHandle>,
    metadata: Option<Json>,
    response_codec: Option<Arc<dyn LlmResponseCodec>>,
    subscribers: Vec<EventSubscriberFn>,
    pending_publication: Option<PendingPublication>,
    cancelled: Option<Arc<std::sync::atomic::AtomicBool>>,
}

impl ManagedLlmCompletion {
    fn new(
        handle: &LlmHandle,
        metadata: Option<Json>,
        response_codec: Option<Arc<dyn LlmResponseCodec>>,
        subscribers: &[EventSubscriberFn],
        cancelled: Option<Arc<std::sync::atomic::AtomicBool>>,
    ) -> Self {
        Self {
            handle: Some(handle.clone()),
            metadata,
            response_codec,
            subscribers: subscribers.to_vec(),
            pending_publication: (!subscribers.is_empty())
                .then(register_pending_publication)
                .flatten(),
            cancelled,
        }
    }

    fn disarm(&mut self) {
        self.handle = None;
        drop(self.pending_publication.take());
    }
}

impl Drop for ManagedLlmCompletion {
    fn drop(&mut self) {
        let Some(handle) = self.handle.take() else {
            return;
        };
        let cancelled = self
            .cancelled
            .as_ref()
            .is_some_and(|cancelled| cancelled.load(std::sync::atomic::Ordering::SeqCst));
        let metadata = if cancelled {
            metadata_with_otel_status(self.metadata.take(), "UNSET", None)
        } else {
            metadata_with_otel_status(
                self.metadata.take(),
                "ERROR",
                Some("LLM execution cancelled".into()),
            )
        };
        let scope_stack = handle.captured_scope_stack().clone();
        let scope_locals = scope_stack.read().ok().map(|scope_guard| {
            scope_guard.snapshot_scope_local_registries(|registries| {
                &registries.llm_sanitize_response_guardrails
            })
        });
        let entries = match scope_locals {
            Some(scope_locals) => {
                let scope_local_refs = scope_locals.iter().collect::<Vec<_>>();
                global_context()
                    .read()
                    .ok()
                    .map(|state| {
                        state.registry_snapshot(&[
                            RuntimeRegistrationKind::LlmSanitizeResponseGuardrail,
                        ])
                    })
                    .map(|state| state.llm_sanitize_response_entries(&scope_local_refs))
            }
            None => None,
        };
        handle
            .optimization_recorder
            .close_for_finalization(Some("execution_cancelled"));
        PendingPublication::sync_scope(self.pending_publication.as_ref(), || {
            enqueue_optimization_marks(&handle, &self.subscribers);
        });
        let event = global_context()
            .read()
            .ok()
            .map(|state| state.end_llm_handle(&handle, None, metadata.clone(), None));
        let Some(event) = event else {
            return;
        };
        let event_sanitizers = snapshot_event_sanitizers(&event, &scope_stack).unwrap_or_default();
        let response_codec = self.response_codec.take();
        let subscribers = std::mem::take(&mut self.subscribers);
        let fallback_data = handle.data.clone();
        let transform: EventTransformFn = Box::new(move |event| {
            Box::pin(async move {
                let (Some(data), Some(entries)) = (fallback_data, entries) else {
                    return event;
                };
                let data = NemoRelayContextState::llm_sanitize_response_snapshot_chain(
                    data,
                    LlmSanitizeResponseContext::for_response_codec(response_codec),
                    &entries,
                )
                .await;
                let annotation_omitted = data.as_ref().is_none_or(Json::is_null);
                let annotated_response = (!annotation_omitted)
                    .then(|| {
                        let pricing = crate::pricing::active_pricing_resolver();
                        finalize_optimization_summary(
                            &handle.optimization_recorder,
                            None,
                            handle.model_name.as_deref(),
                            pricing.as_ref(),
                        )
                    })
                    .flatten()
                    .map(|summary| {
                        Arc::new(AnnotatedLlmResponse {
                            optimization_summary: Some(summary),
                            ..AnnotatedLlmResponse::default()
                        })
                    });
                global_context()
                    .read()
                    .map(|state| state.end_llm_handle(&handle, data, metadata, annotated_response))
                    .unwrap_or(event)
            })
        });
        PendingPublication::sync_scope(self.pending_publication.as_ref(), || {
            dispatch_transformed_event(
                event,
                transform,
                event_sanitizers,
                &subscribers,
                scope_stack,
            );
        });
    }
}

/// Execute an LLM call through the managed middleware pipeline.
///
/// By default, this runs conditional-execution guardrails, request intercepts, and
/// sanitize-request guardrails, emits the LLM-start event, then runs execution
/// intercepts, the provider callback when it is not replaced, and
/// sanitize-response guardrails in the runtime-defined order.
///
/// Use `execution_options` to choose which middleware stages run for this call.
/// All stages run by default. Relay still sanitizes event data, uses codecs,
/// and handles call completion.
///
/// # Parameters
/// - `name`: Logical provider or model family name recorded on emitted events.
/// - `request`: Raw [`LlmRequest`] passed into the managed pipeline.
/// - `func`: Provider callback or execution continuation.
/// - `parent`: Optional explicit parent scope for the emitted LLM span.
/// - `attributes`: LLM attribute bitflags applied to the managed span.
/// - `data`: Optional application payload stored on the managed LLM handle. It
///   may be used on failure end events that have no output payload.
/// - `metadata`: Optional JSON metadata recorded on emitted events.
/// - `model_name`: Optional normalized model name for observability output.
/// - `codec`: Optional request codec used to produce annotated request data for
///   intercepts and events.
/// - `response_codec`: Optional response codec used to attach annotated
///   response data to the end event.
/// - `execution_options`: Choose which stages run for this call. All stages run by default.
///
/// # Returns
/// A [`Result`] containing the raw JSON response returned by the callback or
/// an execution intercept.
///
/// # Errors
/// Returns [`FlowError::GuardrailRejected`] when conditional-execution
/// guardrails block the call, or any error raised by request intercepts,
/// execution intercepts, codecs, or the callback itself.
///
/// # Notes
/// The LLM-start event is emitted before execution intercepts run. Before
/// sanitize-request guardrails run, the runtime removes standard credential
/// headers from the event-only request copy; the request passed to execution is
/// unchanged. When execution fails after that point, the runtime still emits an
/// LLM-end event without an output payload.
///
/// Response codecs enrich observability output only and do not change the
/// value returned to the caller.
pub async fn llm_call_execute(params: LlmCallExecuteParams) -> Result<Json> {
    llm_call_execute_with_cancellation(params, None, None).await
}

/// Runs [`llm_call_execute`], recording a dropped call as `UNSET` once `cancelled` is set.
async fn llm_call_execute_with_cancellation(
    params: LlmCallExecuteParams,
    cancelled: Option<Arc<std::sync::atomic::AtomicBool>>,
    telemetry: Option<gateway::ResponseTelemetrySender>,
) -> Result<Json> {
    let LlmCallExecuteParams {
        execution_context: application_context,
        name,
        mut request,
        func,
        parent,
        attributes,
        mut data,
        mut metadata,
        model_name,
        codec,
        response_codec,
        execution_options,
    } = params;
    let request_depth = request.enforce_json_depth();
    enforce_json_depth(data.iter_mut().chain(&mut metadata)).and(request_depth)?;
    if let Some(context) = &application_context {
        context
            .validate()
            .map_err(|error| FlowError::InvalidArgument(error.to_string()))?;
    }
    ensure_runtime_owner()?;
    if execution_options.conditional_execution {
        let (entries, subscribers, parent_uuid, guardrail_metadata) = {
            let scope_stack = current_scope_stack();
            let (scope_locals, scope_subscribers) = {
                let scope_guard = scope_stack.read().expect("scope stack lock poisoned");
                (
                    scope_guard.snapshot_scope_local_registries(|registries| {
                        &registries.llm_conditional_execution_guardrails
                    }),
                    scope_guard.collect_scope_local_subscribers(),
                )
            };
            let scope_local_refs = scope_locals.iter().collect::<Vec<_>>();
            let context = global_context();
            let state = context
                .read()
                .map_err(|error| FlowError::Internal(error.to_string()))?
                .registry_snapshot(&[
                    RuntimeRegistrationKind::LlmConditionalExecutionGuardrail,
                    RuntimeRegistrationKind::Subscriber,
                ]);
            let entries = state.llm_conditional_execution_entries(&scope_local_refs);
            let subscribers = state.collect_event_subscribers(&scope_subscribers);
            (
                entries,
                subscribers,
                resolve_parent_uuid(parent.as_ref()),
                metadata.clone(),
            )
        };
        if let Some(error) = NemoRelayContextState::llm_conditional_execution_snapshot_chain(
            &request,
            &entries,
            &subscribers,
            parent_uuid,
            guardrail_metadata,
        )
        .await?
        {
            let mut rejection_data = json!({});
            if let Some(object) = rejection_data.as_object_mut() {
                object.insert("rejected".into(), json!(true));
                object.insert("rejection_reason".into(), json!(&error));
            }
            let _ = event(
                EmitMarkEventParams::builder()
                    .name(&name)
                    .parent_opt(parent.as_ref())
                    .data(rejection_data)
                    .metadata_opt(metadata.clone())
                    .build(),
            );
            return Err(FlowError::GuardrailRejected(error));
        }
    }

    let request_codec = codec.clone();
    let llm_uuid = Uuid::now_v7();
    let optimization_recorder = LlmOptimizationRecorder::default();
    let (mut intercepted_request, annotated_request, pending_marks, optimization_contributions) =
        scope_llm_optimization_recorder(optimization_recorder.clone(), async {
            run_request_intercepts_with_codec_and_recorder(
                &name,
                request,
                codec,
                &optimization_recorder,
                execution_options.request_intercepts,
            )
            .await
        })
        .await?;

    let mut handle = create_llm_handle(
        CreateLlmHandleParams::builder()
            .name(name.as_str())
            .uuid(llm_uuid)
            .parent_uuid_opt(resolve_parent_uuid(parent.as_ref()))
            .attributes(attributes)
            .data_opt(data.clone())
            .metadata_opt(metadata.clone())
            .model_name_opt(model_name)
            .build(),
    )?;
    handle.optimization_recorder = optimization_recorder;
    let scope_subscribers = {
        let scope_stack = handle.captured_scope_stack();
        let scope_guard = scope_stack.read().expect("scope stack lock poisoned");
        scope_guard.collect_scope_local_subscribers()
    };
    let lifecycle_subscribers = snapshot_event_subscribers(scope_subscribers)?;
    let observability_request = intercepted_request.clone();
    let active_trace_context =
        inject_traceparent(&mut intercepted_request, handle.uuid, handle.parent_uuid)?;
    queue_llm_start_with_subscribers(
        &handle,
        observability_request,
        annotated_request.clone(),
        request_codec.clone(),
        &lifecycle_subscribers,
    )?;
    emit_pending_request_marks(&handle, pending_marks, &lifecycle_subscribers).await?;
    handle
        .optimization_recorder
        .record_all(optimization_contributions);
    emit_optimization_marks(&handle, &lifecycle_subscribers).await;

    let mut completion = ManagedLlmCompletion::new(
        &handle,
        metadata.clone(),
        response_codec.clone(),
        &lifecycle_subscribers,
        cancelled,
    );
    let execution_name = name.clone();
    let event_uuid = handle.uuid;
    let execution_context =
        LlmExecutionContext::for_non_streaming(request_codec, response_codec.clone())
            .with_execution_context(application_context);
    let execution = with_active_event_trace_context(
        event_uuid,
        Some(active_trace_context),
        scope_llm_optimization_recorder(handle.optimization_recorder.clone(), async move {
            let execution = if execution_options.execution_intercepts {
                let scope_stack = current_scope_stack();
                let scope_locals = scope_stack
                    .read()
                    .expect("scope stack lock poisoned")
                    .snapshot_scope_local_registries(|registries| {
                        &registries.llm_execution_intercepts
                    });
                let scope_local_refs = scope_locals.iter().collect::<Vec<_>>();
                let context = global_context();
                let state = context
                    .read()
                    .map_err(|error| FlowError::Internal(error.to_string()))?
                    .registry_snapshot(&[RuntimeRegistrationKind::LlmExecutionIntercept]);
                state.llm_build_execution_chain(
                    &execution_name,
                    func,
                    &scope_local_refs,
                    execution_context,
                )
            } else {
                func
            };
            execution(intercepted_request).await
        }),
    )
    .await
    .and_then(|mut response| enforce_json_depth([&mut response]).map(|()| response));

    match execution {
        Ok(response) => {
            PendingPublication::scope(
                completion.pending_publication.as_ref(),
                managed_llm_call_end(
                    LlmCallEndParams::builder()
                        .handle(&handle)
                        .response(response.clone())
                        .data_opt(data)
                        .metadata_opt(metadata)
                        .response_codec_opt(response_codec)
                        .build(),
                    Some(&lifecycle_subscribers),
                    telemetry,
                ),
            )
            .await?;
            completion.disarm();
            Ok(response)
        }
        Err(error) => {
            let end_metadata = metadata_with_otel_error(metadata, &error);
            let _ = PendingPublication::scope(
                completion.pending_publication.as_ref(),
                emit_llm_end_without_output(
                    &handle,
                    end_metadata,
                    response_codec,
                    Some(&lifecycle_subscribers),
                ),
            )
            .await;
            completion.disarm();
            Err(error)
        }
    }
}

/// Execute a streaming LLM call through the managed middleware pipeline.
///
/// By default, this runs the same middleware as [`llm_call_execute`], emits
/// the LLM-start event, and then wraps the provider stream so chunk callbacks
/// and finalization can emit a single LLM-end event when streaming completes.
///
/// Use `execution_options` to choose which middleware stages run for this call.
/// All stages run by default. Relay still sanitizes event data, uses codecs,
/// and handles call completion.
///
/// # Parameters
/// - `name`: Logical provider or model family name recorded on emitted events.
/// - `request`: Raw [`LlmRequest`] passed into the managed pipeline.
/// - `func`: Streaming provider callback or execution continuation.
/// - `collector`: Per-chunk collector callback used to accumulate stream state.
/// - `finalizer`: Finalizer callback used to construct the completed response.
/// - `parent`: Optional explicit parent scope for the emitted LLM span.
/// - `attributes`: LLM attribute bitflags applied to the managed span.
/// - `data`: Optional application payload stored on the managed LLM handle. It
///   may be used on failure end events that have no output payload.
/// - `metadata`: Optional JSON metadata recorded on emitted events.
/// - `model_name`: Optional normalized model name for observability output.
/// - `codec`: Optional request codec used to produce annotated request data for
///   intercepts and events.
/// - `response_codec`: Optional response codec used to attach annotated
///   response data to the end event.
/// - `execution_options`: Choose which stages run for this call. All stages run by default.
///
/// # Returns
/// A [`Result`] containing a boxed stream of JSON chunks.
///
/// # Errors
/// Returns [`FlowError::GuardrailRejected`] when conditional-execution
/// guardrails block the call, or any error raised by request intercepts,
/// execution intercepts, stream callbacks, codecs, or the provider callback.
///
/// # Notes
/// The LLM-start event is emitted before stream execution intercepts run.
/// Before sanitize-request guardrails run, the runtime removes standard
/// credential headers from the event-only request copy; the request passed to
/// stream execution is unchanged.
///
/// The returned stream emits chunk-level results while the runtime defers the
/// LLM-end event until the collector and finalizer complete.
pub async fn llm_stream_call_execute(params: LlmStreamCallExecuteParams) -> Result<LlmJsonStream> {
    llm_stream_call_execute_inner(params, None, None).await
}

/// Internal gateway support. This module has no compatibility guarantee.
#[doc(hidden)]
pub mod gateway {
    use super::*;
    use std::sync::atomic::{AtomicBool, Ordering};

    /// Internal callback for saving gateway response state before sanitization.
    pub type ResponseCompletionFn = crate::api::runtime::callbacks::LlmStreamResponseCompletionFn;

    /// Payload decision for a turn that retains the same managed LLM response.
    pub enum ResponseTelemetry {
        /// Preserve the legacy turn output and its scope sanitizer behavior.
        Legacy,
        /// Reuse the LLM sanitizer chain's approved payload, including omission.
        Sanitized(Option<Json>),
    }

    /// Delivers observability-only response state without blocking gateway execution.
    pub type ResponseTelemetrySender = tokio::sync::oneshot::Sender<ResponseTelemetry>;

    #[derive(Clone)]
    pub(crate) struct ResponseTelemetryPolicy {
        pub(crate) annotation_refresh: AnnotationRefresh,
        accepted: Arc<AtomicBool>,
    }

    impl ResponseTelemetryPolicy {
        pub(crate) fn record_response_acceptance(&self, accepted: bool) {
            self.accepted.store(accepted, Ordering::Relaxed);
        }
    }

    pub(crate) fn observe_response_telemetry(
        telemetry: Option<ResponseTelemetrySender>,
    ) -> (Option<ResponseTelemetryPolicy>, Option<EventObserverFn>) {
        let Some(telemetry) = telemetry else {
            return (None, None);
        };
        let policy = ResponseTelemetryPolicy {
            annotation_refresh: AnnotationRefresh::tracked(),
            accepted: Arc::new(AtomicBool::new(false)),
        };
        let decision_policy = policy.clone();
        let observe: EventObserverFn = Box::new(move |event| {
            let decision = if !decision_policy.accepted.load(Ordering::Relaxed) {
                // An incomplete chain may prevent a response guardrail from running.
                // Keep the turn closed if the LLM response was omitted.
                ResponseTelemetry::Sanitized(None)
            } else if decision_policy
                .annotation_refresh
                .requires_telemetry_reuse()
            {
                ResponseTelemetry::Sanitized(event.data().filter(|value| !value.is_null()).cloned())
            } else {
                ResponseTelemetry::Legacy
            };
            let _ = telemetry.send(decision);
        });
        (Some(policy), Some(observe))
    }

    /// Run a buffered gateway call, recording a dropped call as `UNSET` once `cancelled` is set.
    pub async fn execute_buffered(
        params: LlmCallExecuteParams,
        cancelled: Arc<std::sync::atomic::AtomicBool>,
    ) -> Result<Json> {
        execute_buffered_with_telemetry(params, cancelled, None).await
    }

    /// Run a buffered gateway call with a turn telemetry output receipt.
    pub async fn execute_buffered_with_telemetry(
        params: LlmCallExecuteParams,
        cancelled: Arc<std::sync::atomic::AtomicBool>,
        telemetry: Option<ResponseTelemetrySender>,
    ) -> Result<Json> {
        super::llm_call_execute_with_cancellation(params, Some(cancelled), telemetry).await
    }

    /// Run a gateway stream and save response state before sanitization.
    pub async fn execute(
        params: LlmStreamCallExecuteParams,
        completion: ResponseCompletionFn,
    ) -> Result<LlmJsonStream> {
        execute_with_telemetry(params, completion, None).await
    }

    /// Run a gateway stream with independent private and telemetry completions.
    pub async fn execute_with_telemetry(
        params: LlmStreamCallExecuteParams,
        completion: ResponseCompletionFn,
        telemetry: Option<ResponseTelemetrySender>,
    ) -> Result<LlmJsonStream> {
        super::llm_stream_call_execute_inner(params, Some(completion), telemetry).await
    }

    /// Close a manually observed gateway LLM call with a turn telemetry receipt.
    pub fn end_with_telemetry(
        params: LlmCallEndParams<'_>,
        telemetry: Option<ResponseTelemetrySender>,
    ) -> Result<()> {
        super::llm_call_end_inner(params, telemetry)
    }
}

async fn llm_stream_call_execute_inner(
    params: LlmStreamCallExecuteParams,
    response_completion: Option<crate::api::runtime::callbacks::LlmStreamResponseCompletionFn>,
    response_telemetry: Option<gateway::ResponseTelemetrySender>,
) -> Result<LlmJsonStream> {
    let LlmStreamCallExecuteParams {
        execution_context: application_context,
        name,
        mut request,
        func,
        collector,
        borrowed_collector,
        finalizer,
        parent,
        attributes,
        mut data,
        mut metadata,
        model_name,
        codec,
        response_codec,
        execution_options,
    } = params;
    let request_depth = request.enforce_json_depth();
    enforce_json_depth(data.iter_mut().chain(&mut metadata)).and(request_depth)?;
    if let Some(context) = &application_context {
        context
            .validate()
            .map_err(|error| FlowError::InvalidArgument(error.to_string()))?;
    }
    ensure_runtime_owner()?;
    if execution_options.conditional_execution {
        let (entries, subscribers, parent_uuid, guardrail_metadata) = {
            let scope_stack = current_scope_stack();
            let (scope_locals, scope_subscribers) = {
                let scope_guard = scope_stack.read().expect("scope stack lock poisoned");
                (
                    scope_guard.snapshot_scope_local_registries(|registries| {
                        &registries.llm_conditional_execution_guardrails
                    }),
                    scope_guard.collect_scope_local_subscribers(),
                )
            };
            let scope_local_refs = scope_locals.iter().collect::<Vec<_>>();
            let context = global_context();
            let state = context
                .read()
                .map_err(|error| FlowError::Internal(error.to_string()))?
                .registry_snapshot(&[
                    RuntimeRegistrationKind::LlmConditionalExecutionGuardrail,
                    RuntimeRegistrationKind::Subscriber,
                ]);
            let entries = state.llm_conditional_execution_entries(&scope_local_refs);
            let subscribers = state.collect_event_subscribers(&scope_subscribers);
            (
                entries,
                subscribers,
                resolve_parent_uuid(parent.as_ref()),
                metadata.clone(),
            )
        };
        if let Some(error) = NemoRelayContextState::llm_conditional_execution_snapshot_chain(
            &request,
            &entries,
            &subscribers,
            parent_uuid,
            guardrail_metadata,
        )
        .await?
        {
            let mut rejection_data = json!({});
            if let Some(object) = rejection_data.as_object_mut() {
                object.insert("rejected".into(), json!(true));
                object.insert("rejection_reason".into(), json!(&error));
            }
            let _ = event(
                EmitMarkEventParams::builder()
                    .name(&name)
                    .parent_opt(parent.as_ref())
                    .data(rejection_data)
                    .metadata_opt(metadata.clone())
                    .build(),
            );
            return Err(FlowError::GuardrailRejected(error));
        }
    }

    let request_codec = codec.clone();
    let llm_uuid = Uuid::now_v7();
    let optimization_recorder = LlmOptimizationRecorder::default();
    let (mut intercepted_request, annotated_request, pending_marks, optimization_contributions) =
        scope_llm_optimization_recorder(optimization_recorder.clone(), async {
            run_request_intercepts_with_codec_and_recorder(
                &name,
                request,
                codec,
                &optimization_recorder,
                execution_options.request_intercepts,
            )
            .await
        })
        .await?;

    let mut handle = create_llm_handle(
        CreateLlmHandleParams::builder()
            .name(name.as_str())
            .uuid(llm_uuid)
            .parent_uuid_opt(resolve_parent_uuid(parent.as_ref()))
            .attributes(attributes)
            .data_opt(data.clone())
            .metadata_opt(metadata.clone())
            .model_name_opt(model_name)
            .build(),
    )?;
    handle.optimization_recorder = optimization_recorder;
    let scope_subscribers = {
        let scope_stack = handle.captured_scope_stack();
        let scope_guard = scope_stack.read().expect("scope stack lock poisoned");
        scope_guard.collect_scope_local_subscribers()
    };
    let lifecycle_subscribers = snapshot_event_subscribers(scope_subscribers)?;
    let observability_request = intercepted_request.clone();
    let active_trace_context =
        inject_traceparent(&mut intercepted_request, handle.uuid, handle.parent_uuid)?;
    queue_llm_start_with_subscribers(
        &handle,
        observability_request,
        annotated_request,
        request_codec.clone(),
        &lifecycle_subscribers,
    )?;
    emit_pending_request_marks(&handle, pending_marks, &lifecycle_subscribers).await?;
    handle
        .optimization_recorder
        .record_all(optimization_contributions);
    emit_optimization_marks(&handle, &lifecycle_subscribers).await;

    let mut completion = ManagedLlmCompletion::new(
        &handle,
        metadata.clone(),
        response_codec.clone(),
        &lifecycle_subscribers,
        None,
    );
    let execution_name = name.clone();
    let event_uuid = handle.uuid;
    let stream_started_at = Instant::now();
    let execution_context = LlmExecutionContext::for_streaming(request_codec)
        .with_execution_context(application_context);
    let execution = with_active_event_trace_context(
        event_uuid,
        Some(active_trace_context),
        scope_llm_optimization_recorder(handle.optimization_recorder.clone(), async move {
            let execution = if execution_options.execution_intercepts {
                let scope_stack = current_scope_stack();
                let scope_locals = scope_stack
                    .read()
                    .expect("scope stack lock poisoned")
                    .snapshot_scope_local_registries(|registries| {
                        &registries.llm_stream_execution_intercepts
                    });
                let scope_local_refs = scope_locals.iter().collect::<Vec<_>>();
                let context = global_context();
                let state = context
                    .read()
                    .map_err(|error| FlowError::Internal(error.to_string()))?
                    .registry_snapshot(&[RuntimeRegistrationKind::LlmStreamExecutionIntercept]);
                state.llm_stream_build_execution_chain(
                    &execution_name,
                    func,
                    &scope_local_refs,
                    execution_context,
                )
            } else {
                func
            };
            let continuation_context = MiddlewareContinuationContext::capture();
            execution(intercepted_request)
                .await
                .map(|stream| contextualize_stream(stream, continuation_context))
        }),
    )
    .await;

    match execution {
        Ok(raw_stream) => {
            let wrapper = LlmStreamWrapper::new_managed(
                raw_stream,
                handle,
                match borrowed_collector {
                    Some(collector) => crate::stream::LlmChunkCollector::Borrowed(collector),
                    None => crate::stream::LlmChunkCollector::Owned(collector),
                },
                finalizer,
                metadata,
                response_codec,
                ManagedLlmStreamTelemetry::new(lifecycle_subscribers, stream_started_at)
                    .with_response_completion(response_completion, response_telemetry),
            );
            completion.disarm();
            Ok(LlmJsonStream::from_closeable(wrapper))
        }
        Err(error) => {
            let end_metadata = metadata_with_otel_error(metadata, &error);
            let _ = PendingPublication::scope(
                completion.pending_publication.as_ref(),
                emit_llm_end_without_output(
                    &handle,
                    end_metadata,
                    response_codec,
                    Some(&lifecycle_subscribers),
                ),
            )
            .await;
            completion.disarm();
            Err(error)
        }
    }
}

/// Run only the LLM request-intercept chain.
///
/// This applies the currently active global and scope-local request intercepts
/// without emitting lifecycle events or invoking provider execution.
///
/// # Parameters
/// - `name`: Logical provider or model family name used when resolving the
///   intercept chain.
/// - `request`: Raw [`LlmRequest`] to transform.
///
/// # Returns
/// A [`Result`] containing the transformed [`LlmRequest`].
///
/// # Errors
/// Returns any error raised by the request-intercept chain.
///
/// # Notes
/// Conditional guardrails, codecs, and execution intercepts are not run by
/// this helper.
/// Run the LLM request-intercept chain and return its complete outcome.
///
/// This helper does not emit the returned marks because it does not own an LLM
/// lifecycle. Callers must attach them to the lifecycle they own.
pub async fn llm_request_intercepts(
    name: &str,
    request: LlmRequest,
) -> Result<LlmRequestInterceptOutcome> {
    llm_request_intercepts_inner(name, request, false)
        .await
        .map(|(outcome, _)| outcome)
}

/// Invoke one named global request intercept with an optional host-decoded request.
///
/// The caller owns codec selection, encoding, and provider execution. When an
/// annotation is supplied, it is the only way for the intercept to edit the body.
///
/// # Errors
/// Returns an error when the registration is unavailable or the intercept fails.
#[doc(hidden)]
pub async fn invoke_llm_request_intercept(
    effective_name: &str,
    name: &str,
    mut request: LlmRequest,
    annotated: Option<AnnotatedLlmRequest>,
) -> Result<LlmRequestInterceptOutcome> {
    request.enforce_json_depth()?;
    ensure_runtime_owner()?;
    let entry = {
        let context = global_context();
        let snapshot = context
            .read()
            .map_err(|error| FlowError::Internal(error.to_string()))?
            .registry_snapshot(&[RuntimeRegistrationKind::LlmRequestIntercept]);
        snapshot
            .llm_request_intercept_entries(&[])
            .into_iter()
            .find(|entry| entry.name == effective_name)
            .ok_or_else(|| FlowError::NotFound(effective_name.to_owned()))?
    };
    let codec_active = annotated.is_some();
    NemoRelayContextState::llm_request_intercepts_snapshot_chain(
        name,
        request,
        annotated,
        &[entry],
        codec_active,
    )
    .await
}

/// Run request intercepts and keep the source content only if needed.
///
/// Keep a copy only if the callback list for this call has request intercepts.
/// A `None` source means this call left the input body unchanged. Built-in
/// session and trace helpers only change headers. Use this call's callback list
/// to decide whether to keep a copy. An earlier check could miss a callback
/// registered between checks.
#[doc(hidden)]
pub async fn llm_request_intercepts_with_source(
    name: &str,
    request: LlmRequest,
) -> Result<(LlmRequestInterceptOutcome, Option<Json>)> {
    llm_request_intercepts_inner(name, request, true).await
}

async fn llm_request_intercepts_inner(
    name: &str,
    mut request: LlmRequest,
    retain_source: bool,
) -> Result<(LlmRequestInterceptOutcome, Option<Json>)> {
    request.enforce_json_depth()?;
    ensure_runtime_owner()?;
    let entries = {
        let scope_stack = current_scope_stack();
        let scope_locals = scope_stack
            .read()
            .expect("scope stack lock poisoned")
            .snapshot_scope_local_registries(|registries| &registries.llm_request_intercepts);
        let scope_local_refs = scope_locals.iter().collect::<Vec<_>>();
        let context = global_context();
        let state = context
            .read()
            .map_err(|error| FlowError::Internal(error.to_string()))?
            .registry_snapshot(&[RuntimeRegistrationKind::LlmRequestIntercept]);
        state.llm_request_intercept_entries(&scope_local_refs)
    };
    let source = (retain_source && !entries.is_empty()).then(|| request.content.clone());
    let mut outcome = NemoRelayContextState::llm_request_intercepts_snapshot_chain(
        name, request, None, &entries, false,
    )
    .await?;
    inject_dynamo_session_ids(&mut outcome.request);
    if let Ok((traceparent, tracestate)) = capture_trace_context() {
        inject_trace_context_value(&mut outcome.request, traceparent, tracestate);
    }
    Ok((outcome, source))
}

/// Run only the LLM conditional-execution guardrail chain.
///
/// This evaluates whether an LLM call should be allowed to proceed without
/// invoking request intercepts or execution. Each evaluated guardrail emits an
/// automatic guardrail scope start/end pair for observability.
///
/// # Parameters
/// - `request`: Raw [`LlmRequest`] to validate.
///
/// # Returns
/// A [`Result`] that is `Ok(())` when all guardrails allow execution.
///
/// # Errors
/// Returns [`FlowError::GuardrailRejected`] when a guardrail blocks execution,
/// or any error raised by the guardrail chain itself.
///
/// # Notes
/// This helper is useful for preflight checks when the caller needs the
/// rejection result without starting an LLM span. Guardrail scopes are still
/// emitted for the conditional checks themselves.
pub async fn llm_conditional_execution(request: &LlmRequest) -> Result<()> {
    request.validate_json_depth()?;
    ensure_runtime_owner()?;
    let (entries, subscribers, parent_uuid) = {
        let scope_stack = current_scope_stack();
        let (scope_locals, scope_subscribers) = {
            let scope_guard = scope_stack.read().expect("scope stack lock poisoned");
            (
                scope_guard.snapshot_scope_local_registries(|registries| {
                    &registries.llm_conditional_execution_guardrails
                }),
                scope_guard.collect_scope_local_subscribers(),
            )
        };
        let scope_local_refs = scope_locals.iter().collect::<Vec<_>>();
        let context = global_context();
        let state = context
            .read()
            .map_err(|error| FlowError::Internal(error.to_string()))?
            .registry_snapshot(&[
                RuntimeRegistrationKind::LlmConditionalExecutionGuardrail,
                RuntimeRegistrationKind::Subscriber,
            ]);
        let entries = state.llm_conditional_execution_entries(&scope_local_refs);
        let subscribers = state.collect_event_subscribers(&scope_subscribers);
        (entries, subscribers, resolve_parent_uuid(None))
    };
    if let Some(error) = NemoRelayContextState::llm_conditional_execution_snapshot_chain(
        request,
        &entries,
        &subscribers,
        parent_uuid,
        None,
    )
    .await?
    {
        return Err(FlowError::GuardrailRejected(error));
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/unit/llm_api_tests.rs"]
mod tests;
