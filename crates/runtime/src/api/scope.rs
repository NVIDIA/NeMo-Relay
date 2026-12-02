// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::api::event::{
    BaseEvent, CategoryProfile, DataSchema, EventCategory, LOG_SEVERITY_METADATA_KEY, LogSeverity,
    METRIC_DATA_SCHEMA_NAME, METRIC_DATA_SCHEMA_VERSION, MarkEvent, MetricEnvelope,
    MetricMeasurement,
};
use crate::api::runtime::global_context;
use crate::api::runtime::scope_stack::ScopeStackHandle;
use crate::api::runtime::scope_stack::snapshot_scope_stack;
use crate::api::runtime::subscriber_dispatcher::{self, EventTransformFn, SubscriberDelivery};
use crate::api::runtime::{
    current_scope_stack, task_scope_push, task_scope_remove, task_scope_top,
};
use crate::api::shared::{
    ensure_runtime_owner, resolve_parent_uuid, snapshot_event_sanitizers,
    snapshot_event_subscribers,
};
use crate::error::{FlowError, Result};
use crate::json::{Json, enforce_json_depth};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use typed_builder::TypedBuilder;
use uuid::Uuid;

pub use nemo_relay_types::api::scope::{HandleAttributes, ScopeAttributes, ScopeType};

/// Canonical mark-event name used to indicate agent context compaction.
pub const COMPACTION_EVENT_NAME: &str = "compaction";

/// Runtime-owned handle identifying an active or completed scope.
#[derive(Debug, Clone, Serialize, Deserialize, TypedBuilder)]
#[builder(field_defaults(setter(strip_option(ignore_invalid, fallback_suffix = "_opt"))))]
pub struct ScopeHandle {
    /// Unique scope identifier.
    #[builder(default = Uuid::now_v7())]
    pub uuid: Uuid,
    /// Timestamp captured when the scope handle was created.
    #[builder(default = Utc::now())]
    pub started_at: DateTime<Utc>,
    /// Semantic category of the scope.
    pub scope_type: ScopeType,
    /// Human-readable scope name.
    #[builder(setter(into))]
    pub name: String,
    /// Optional application payload stored on the handle.
    #[builder(default)]
    pub data: Option<Json>,
    /// Optional metadata attached to the scope.
    #[builder(default)]
    pub metadata: Option<Json>,
    /// Scope behavior flags.
    #[builder(default = ScopeAttributes::empty())]
    pub attributes: ScopeAttributes,
    /// UUID of the parent scope, if any.
    #[builder(default)]
    pub parent_uuid: Option<Uuid>,
}

fn scope_stack_lock_error(error: impl std::fmt::Display, operation: &'static str) -> FlowError {
    log::error!(
        target: "nemo_relay.runtime",
        event = "scope_stack_unavailable",
        operation = operation;
        "Scope operation failed because the scope stack lock is poisoned: {error}"
    );
    FlowError::Internal(error.to_string())
}

/// Builder parameters for [`push_scope`].
#[derive(TypedBuilder)]
#[builder(field_defaults(setter(strip_option(ignore_invalid, fallback_suffix = "_opt"))))]
pub struct PushScopeParams<'a> {
    /// Human-readable scope name recorded on emitted lifecycle events.
    pub name: &'a str,
    /// Semantic category for the new scope.
    pub scope_type: ScopeType,
    /// Optional explicit parent scope.
    #[builder(default)]
    pub parent: Option<&'a ScopeHandle>,
    /// Scope attribute bitflags applied to the new scope.
    #[builder(default = ScopeAttributes::empty())]
    pub attributes: ScopeAttributes,
    /// Optional application payload stored on the scope handle.
    #[builder(default)]
    pub data: Option<Json>,
    /// Optional JSON metadata recorded on the emitted start event.
    #[builder(default)]
    pub metadata: Option<Json>,
    /// Optional JSON payload exported as the scope start event data.
    #[builder(default)]
    pub input: Option<Json>,
    /// Optional timestamp recorded on the emitted start event.
    #[builder(default)]
    pub timestamp: Option<DateTime<Utc>>,
}

/// Builder parameters for [`NemoRelayContextState::create_scope_handle`](crate::api::runtime::NemoRelayContextState::create_scope_handle).
#[derive(Debug, Clone, TypedBuilder)]
#[builder(field_defaults(setter(strip_option(ignore_invalid, fallback_suffix = "_opt"))))]
pub struct CreateScopeHandleParams<'a> {
    /// Human-readable scope name.
    pub name: &'a str,
    /// Optional parent scope UUID.
    #[builder(default)]
    pub parent_uuid: Option<Uuid>,
    /// Semantic category of the scope.
    pub scope_type: ScopeType,
    /// Scope attribute bitflags.
    #[builder(default = ScopeAttributes::empty())]
    pub attributes: ScopeAttributes,
    /// Optional application payload stored on the handle.
    #[builder(default)]
    pub data: Option<Json>,
    /// Optional metadata stored on the handle.
    #[builder(default)]
    pub metadata: Option<Json>,
    /// Optional timestamp captured as the handle start time and reused by the
    /// emitted start event. When omitted, the current UTC time is used.
    #[builder(default)]
    pub timestamp: Option<DateTime<Utc>>,
}

/// Builder parameters for [`NemoRelayContextState::build_scope_end_event`](crate::api::runtime::NemoRelayContextState::build_scope_end_event).
#[derive(Debug, Clone, TypedBuilder)]
#[builder(field_defaults(setter(strip_option(ignore_invalid, fallback_suffix = "_opt"))))]
pub struct EndScopeHandleParams<'a> {
    /// Scope handle to serialize into the emitted end event.
    pub handle: &'a ScopeHandle,
    /// Optional JSON payload exported as the semantic scope output.
    #[builder(default)]
    pub data: Option<Json>,
    /// Optional metadata to be appended to the metadata set when the scope was created.
    #[builder(default)]
    pub metadata: Option<Json>,
    /// Optional timestamp recorded on the emitted end event. When omitted, the
    /// runtime records the current UTC time, or one microsecond after the
    /// handle start time if the current time is not later.
    #[builder(default)]
    pub timestamp: Option<DateTime<Utc>>,
}

/// Builder parameters for [`pop_scope`].
#[derive(TypedBuilder)]
#[builder(field_defaults(setter(strip_option(ignore_invalid, fallback_suffix = "_opt"))))]
pub struct PopScopeParams<'a> {
    /// UUID of the scope that should be popped.
    pub handle_uuid: &'a Uuid,
    /// Optional JSON payload exported as the semantic scope output.
    #[builder(default)]
    pub output: Option<Json>,
    /// Optional JSON payload metadata to be appended to the metadata set when the scope was created.
    #[builder(default)]
    pub metadata: Option<Json>,
    /// Optional timestamp recorded on the emitted end event. When omitted, the
    /// runtime records the current UTC time, or one microsecond after the
    /// handle start time if the current time is not later.
    #[builder(default)]
    pub timestamp: Option<DateTime<Utc>>,
}

/// Builder parameters for [`event`].
#[derive(TypedBuilder)]
#[builder(field_defaults(setter(strip_option(ignore_invalid, fallback_suffix = "_opt"))))]
pub struct EmitMarkEventParams<'a> {
    /// Event name to emit.
    pub name: &'a str,
    /// Optional explicit parent scope.
    #[builder(default)]
    pub parent: Option<&'a ScopeHandle>,
    /// Optional JSON payload recorded as the mark data.
    #[builder(default)]
    pub data: Option<Json>,
    /// Optional schema identifier for the mark data.
    #[builder(default)]
    pub data_schema: Option<DataSchema>,
    /// Optional JSON metadata recorded on the emitted event.
    #[builder(default)]
    pub metadata: Option<Json>,
    /// Optional typed log severity stored authoritatively in mark metadata.
    #[builder(default)]
    pub severity: Option<LogSeverity>,
    /// Optional semantic category for the mark.
    #[builder(default)]
    pub category: Option<EventCategory>,
    /// Optional category-specific mark profile.
    #[builder(default)]
    pub category_profile: Option<CategoryProfile>,
    /// Optional timestamp recorded on the emitted mark event. When omitted, the
    /// current UTC time is used.
    #[builder(default)]
    pub timestamp: Option<DateTime<Utc>>,
}

/// Builder parameters for [`metric`].
#[derive(TypedBuilder)]
#[builder(field_defaults(setter(strip_option(ignore_invalid, fallback_suffix = "_opt"))))]
pub struct EmitMetricEventParams<'a> {
    /// Mark name to emit for the metric recording operations.
    pub name: &'a str,
    /// Metric measurements recorded atomically by downstream metric exporters.
    pub measurements: Vec<MetricMeasurement>,
    /// Optional explicit parent scope.
    #[builder(default)]
    pub parent: Option<&'a ScopeHandle>,
    /// Optional JSON metadata recorded on the emitted event.
    #[builder(default)]
    pub metadata: Option<Json>,
    /// Optional timestamp recorded on the emitted metric mark.
    #[builder(default)]
    pub timestamp: Option<DateTime<Utc>>,
}

pub(crate) fn metadata_with_log_severity(
    metadata: Option<Json>,
    severity: Option<LogSeverity>,
) -> Result<Option<Json>> {
    let Some(severity) = severity else {
        return Ok(metadata);
    };
    let mut metadata = metadata.unwrap_or_else(|| Json::Object(serde_json::Map::new()));
    let object = metadata.as_object_mut().ok_or_else(|| {
        FlowError::InvalidArgument(
            "mark metadata must be a JSON object when severity is provided".into(),
        )
    })?;
    object.insert(
        LOG_SEVERITY_METADATA_KEY.into(),
        Json::String(severity.as_str().into()),
    );
    Ok(Some(metadata))
}

/// Return the current scope at the top of the active stack.
///
/// This reads the task-local or thread-local scope stack without mutating it
/// and returns a clone of the current top-most [`ScopeHandle`].
///
/// # Returns
/// A [`Result`] containing the current [`ScopeHandle`] when the runtime owner
/// check succeeds.
///
/// # Errors
/// Returns an error when the current binding has not initialized the shared
/// runtime ownership correctly.
pub fn get_handle() -> Result<ScopeHandle> {
    ensure_runtime_owner()?;
    Ok(task_scope_top())
}

/// Push a new scope onto the active scope stack.
///
/// This creates a new [`ScopeHandle`], emits a scope-start event to global and
/// scope-local subscribers, and makes the new scope the current top of stack.
///
/// # Parameters
/// - `name`: Human-readable scope name recorded on emitted lifecycle events.
/// - `scope_type`: Semantic category for the new scope.
/// - `parent`: Optional explicit parent scope. When `None`, the current top of
///   stack is used as the parent.
/// - `attributes`: Bitflags that modify scope behavior and observability.
/// - `data`: Optional application payload stored on the returned handle.
/// - `metadata`: Optional JSON metadata recorded on the emitted start event.
/// - `input`: Optional JSON payload exported as the Agent Trajectory
///   Observability Format (ATOF) data payload.
/// - `timestamp`: Optional timestamp recorded as the handle start time and on
///   the emitted start event. When `None`, the current UTC time is used.
///
/// # Returns
/// A [`Result`] containing the newly created [`ScopeHandle`].
///
/// # Errors
/// Returns an error when the runtime owner check fails or when internal state
/// cannot be read safely.
///
/// # Notes
/// The start event is queued with subscriber and sanitizer snapshots captured
/// while the new scope is active.
pub fn push_scope(params: PushScopeParams<'_>) -> Result<ScopeHandle> {
    push_scope_inner(params, None)
}

fn push_scope_inner(
    mut params: PushScopeParams<'_>,
    transform: Option<EventTransformFn>,
) -> Result<ScopeHandle> {
    enforce_json_depth(
        params
            .data
            .iter_mut()
            .chain(&mut params.metadata)
            .chain(&mut params.input),
    )?;
    ensure_runtime_owner()?;
    let parent_uuid = resolve_parent_uuid(params.parent);
    let (handle, event, subscribers, emission_scope_stack) = {
        let scope_stack = current_scope_stack();
        let scope_guard = scope_stack
            .read()
            .map_err(|error| scope_stack_lock_error(error, "push"))?;
        let scope_subscribers = scope_guard.collect_scope_local_subscribers();
        drop(scope_guard);
        let subscribers = snapshot_event_subscribers(scope_subscribers)?;
        let context = global_context();
        let state = context
            .read()
            .map_err(|error| FlowError::Internal(error.to_string()))?;
        let handle_params = CreateScopeHandleParams::builder()
            .name(params.name)
            .parent_uuid_opt(parent_uuid)
            .scope_type(params.scope_type)
            .attributes(params.attributes)
            .data_opt(params.data)
            .metadata_opt(params.metadata)
            .timestamp_opt(params.timestamp)
            .build();
        let handle = state.create_scope_handle(handle_params);
        let event = state.build_scope_start_event(&handle, params.input);
        (handle, event, subscribers, scope_stack.clone())
    };
    task_scope_push(handle.clone());
    if handle.scope_type == ScopeType::Agent {
        crate::api::resource_metrics::register_agent_scope(handle.clone(), current_scope_stack());
    }
    let sanitizers = snapshot_event_sanitizers(&event, &emission_scope_stack).unwrap_or_default();
    if let Some(transform) = transform {
        let _ = subscriber_dispatcher::dispatch_transformed_event(
            event,
            transform,
            sanitizers,
            &subscribers,
            emission_scope_stack,
        );
    } else {
        let _ = subscriber_dispatcher::dispatch_sanitized_event(
            event,
            sanitizers,
            &subscribers,
            emission_scope_stack,
        );
    }
    Ok(handle)
}

/// Pop the current scope from the active scope stack.
///
/// This emits a scope-end event for the target scope and removes any
/// scope-local registrations owned by that scope.
///
/// # Parameters
/// - `handle_uuid`: UUID of the scope that should be popped.
/// - `output`: Optional JSON payload exported as the semantic scope output.
/// - `timestamp`: Optional timestamp recorded on the emitted end event. When
///   `None`, the runtime uses the current UTC time, or one microsecond after
///   the handle start time if the current time is not later.
///
/// # Returns
/// A [`Result`] that is `Ok(())` when the scope was popped successfully.
///
/// # Errors
/// Returns [`FlowError::InvalidArgument`] when the target scope exists but is
/// not the current top of stack, and [`FlowError::NotFound`] when the UUID is
/// unknown to the active stack.
///
/// # Notes
/// The implicit root scope cannot be removed.
///
/// Scope-end emission snapshots the visible scope-local sanitizers before
/// removing the scope. Publication is then queued after removal using that
/// snapshot, so cleanup does not change the middleware applied to the emitted
/// event.
pub fn pop_scope(params: PopScopeParams<'_>) -> Result<()> {
    pop_scope_inner(params, false, None).map(|_| ())
}

/// Pop the current scope and return a receipt for its scope-end subscriber delivery.
///
/// The receipt covers sanitizer and subscriber processing for the scope-end event.
/// It does not wait for unrelated events queued after that event.
#[doc(hidden)]
pub fn pop_scope_with_subscriber_delivery(
    params: PopScopeParams<'_>,
) -> Result<SubscriberDelivery> {
    pop_scope_with_transform(params, None)
}

fn pop_scope_with_transform(
    params: PopScopeParams<'_>,
    transform: Option<EventTransformFn>,
) -> Result<SubscriberDelivery> {
    pop_scope_inner(params, true, transform)?.ok_or_else(|| {
        FlowError::Internal("tracked scope pop did not create a subscriber delivery receipt".into())
    })
}

/// Internal gateway support. This module has no compatibility guarantee.
#[doc(hidden)]
pub mod gateway {
    use super::*;
    use crate::api::llm::gateway::ResponseTelemetry;
    use crate::api::runtime::subscriber_dispatcher::ProjectionApproval;
    use std::sync::LazyLock;
    use tokio::sync::oneshot;

    static LLM_RESPONSE_PROJECTION: LazyLock<ProjectionApproval> =
        LazyLock::new(ProjectionApproval::default);
    static GATEWAY_REQUEST_PROMPT: LazyLock<ProjectionApproval> =
        LazyLock::new(ProjectionApproval::default);

    /// Open a turn whose input text was copied from the current provider request.
    pub fn push_scope_with_request_prompt(params: PushScopeParams<'_>) -> Result<ScopeHandle> {
        push_scope_inner(
            params,
            Some(Box::new(|event| {
                Box::pin(async move {
                    GATEWAY_REQUEST_PROMPT.record(|| Json::Null);
                    event
                })
            })),
        )
    }

    /// True for the turn START publication that copied a gateway request prompt.
    pub fn has_projected_gateway_request_prompt() -> bool {
        GATEWAY_REQUEST_PROMPT.matches(&Json::Null)
    }

    /// True when the data exactly matches the sanitized LLM response reused for this turn.
    pub fn response_telemetry_derived(data: &Json) -> bool {
        LLM_RESPONSE_PROJECTION.matches(data)
    }

    /// Resolve turn output on the publication queue after the LLM end event.
    /// Keep the boundary and its metadata when response telemetry is missing,
    /// omitted, or out of order. The hook payload can contain a second copy of
    /// the response, so only a legacy decision can restore response data from
    /// outside the sanitized LLM event.
    pub fn pop_scope_with_response_delivery(
        params: PopScopeParams<'_>,
        legacy_output: Json,
        mut response: oneshot::Receiver<ResponseTelemetry>,
    ) -> Result<SubscriberDelivery> {
        pop_scope_with_transform(
            params,
            Some(Box::new(move |mut event| {
                Box::pin(async move {
                    // Never wait on the serial dispatcher for another event.
                    let data = match response.try_recv() {
                        Ok(ResponseTelemetry::Legacy) => Some(legacy_output),
                        Ok(ResponseTelemetry::Sanitized(Some(data))) => {
                            LLM_RESPONSE_PROJECTION.record(|| data.clone());
                            Some(data)
                        }
                        Ok(ResponseTelemetry::Sanitized(None)) | Err(_) => None,
                    };
                    if let crate::api::event::Event::Scope(scope) = &mut event {
                        scope.base.data = data;
                    }
                    event
                })
            })),
        )
    }
}

fn pop_scope_inner(
    mut params: PopScopeParams<'_>,
    track_delivery: bool,
    transform: Option<EventTransformFn>,
) -> Result<Option<SubscriberDelivery>> {
    enforce_json_depth(params.output.iter_mut().chain(&mut params.metadata))?;
    ensure_runtime_owner()?;
    let scope_stack = current_scope_stack();
    let (scope, event, subscribers, emission_scope_stack) = {
        let scope_guard = scope_stack
            .read()
            .map_err(|error| scope_stack_lock_error(error, "pop"))?;
        let top = scope_guard.top();
        if top.uuid != *params.handle_uuid {
            if scope_guard.find(params.handle_uuid).is_some() {
                return Err(FlowError::InvalidArgument(
                    "scope handle is not at the top of the stack".into(),
                ));
            }
            return Err(FlowError::NotFound("scope handle not found".into()));
        }
        let scope = top.clone();
        let scope_subscribers = scope_guard.collect_scope_local_subscribers();
        drop(scope_guard);
        let subscribers = snapshot_event_subscribers(scope_subscribers)?;
        let context = global_context();
        let state = context
            .read()
            .map_err(|error| FlowError::Internal(error.to_string()))?;
        let event = state.build_scope_end_event(
            EndScopeHandleParams::builder()
                .handle(&scope)
                .data_opt(params.output)
                .timestamp_opt(params.timestamp)
                .metadata_opt(params.metadata)
                .build(),
        );
        (scope, event, subscribers, scope_stack.clone())
    };
    // Capture the scope-local chain before removing its owner. The event is
    // published later, but scope cleanup must not change the middleware that
    // was visible when the end event was emitted.
    let sanitizers = snapshot_event_sanitizers(&event, &emission_scope_stack).unwrap_or_default();
    let publication_scope_stack = snapshot_scope_stack(&emission_scope_stack)?;
    let removed = task_scope_remove(params.handle_uuid)?;
    debug_assert_eq!(removed.uuid, scope.uuid);
    if scope.scope_type == ScopeType::Agent {
        crate::api::resource_metrics::unregister_agent_scope(&scope.uuid);
    }
    if track_delivery {
        subscriber_dispatcher::dispatch_sanitized_event_with_delivery(
            event,
            transform,
            sanitizers,
            &subscribers,
            publication_scope_stack,
        )
        .map(Some)
    } else {
        let _ = subscriber_dispatcher::dispatch_sanitized_event(
            event,
            sanitizers,
            &subscribers,
            publication_scope_stack,
        );
        Ok(None)
    }
}

/// Emit a standalone mark event under the current or provided scope.
///
/// This creates a point-in-time lifecycle event without pushing or popping a
/// new scope.
///
/// # Parameters
/// - `name`: Event name to emit.
/// - `parent`: Optional explicit parent scope. When `None`, the current top of
///   stack is used.
/// - `data`: Optional JSON payload recorded on the emitted event.
/// - `data_schema`: Optional name and version identifying the data payload.
/// - `metadata`: Optional JSON metadata recorded on the emitted event.
/// - `severity`: Optional typed severity stored in reserved mark metadata.
/// - `category`: Optional semantic mark category.
/// - `category_profile`: Optional category-specific profile.
/// - `timestamp`: Optional timestamp recorded on the emitted mark event. When
///   `None`, the current UTC time is used.
///
/// # Returns
/// A [`Result`] that is `Ok(())` after the event has been queued for
/// sanitization and publication.
///
/// # Errors
/// Returns an error when the runtime owner check fails or when internal state
/// cannot be read safely. Returns [`FlowError::InvalidArgument`] when a typed
/// severity is provided with non-object metadata or when a reserved
/// `tool_end_without_start` mark lacks a nonblank string in `data.tool_name`.
///
/// # Notes
/// The mark event is queued with subscriber and sanitizer snapshots captured
/// from the active scope stack.
pub fn event(mut params: EmitMarkEventParams<'_>) -> Result<()> {
    enforce_json_depth(params.data.iter_mut().chain(&mut params.metadata))?;
    ensure_runtime_owner()?;
    let metadata = metadata_with_log_severity(params.metadata, params.severity)?;
    let scope_stack = current_scope_stack();
    let partial_completion = matches!(
        params.name,
        "agent_end_without_start"
            | "turn_end_without_start"
            | "subagent_end_without_start"
            | "tool_end_without_start"
    ) && metadata
        .as_ref()
        .and_then(|value| value.get("start_observed"))
        == Some(&Json::Bool(false));
    let parent_uuid = if partial_completion && params.parent.is_none() && {
        let stack = scope_stack
            .read()
            .map_err(|error| scope_stack_lock_error(error, "mark"))?;
        stack.top().uuid == stack.root_uuid()
    } {
        None
    } else {
        resolve_parent_uuid(params.parent)
    };
    let (event, subscribers, emission_scope_stack) = {
        let scope_subscribers = {
            let scope_guard = scope_stack
                .read()
                .map_err(|error| scope_stack_lock_error(error, "mark"))?;
            scope_guard.collect_scope_local_subscribers()
        };
        // Subscriber selection can invoke plugin gates that snapshot this stack.
        // Release the scope lock first, and preserve selection before freshness.
        let subscribers = snapshot_event_subscribers(scope_subscribers)?;
        if params.name == COMPACTION_EVENT_NAME {
            scope_stack
                .write()
                .map_err(|error| scope_stack_lock_error(error, "mark"))?
                .mark_agent_fresh(parent_uuid);
        }
        let context = global_context();
        let state = context
            .read()
            .map_err(|error| FlowError::Internal(error.to_string()))?;
        let event = state.create_event(MarkEvent::new(
            BaseEvent::builder()
                .name(params.name)
                .parent_uuid_opt(parent_uuid)
                .timestamp(params.timestamp.unwrap_or_else(Utc::now))
                .data_opt(params.data)
                .data_schema_opt(params.data_schema)
                .metadata_opt(metadata)
                .build(),
            params.category,
            params.category_profile,
        ));
        (event, subscribers, scope_stack.clone())
    };
    let sanitizers = snapshot_event_sanitizers(&event, &emission_scope_stack).unwrap_or_default();
    if let Some(transform) = super::tool::completion_mark_transform(&event, &emission_scope_stack)?
    {
        let _ = subscriber_dispatcher::dispatch_transformed_event(
            event,
            transform,
            sanitizers,
            &subscribers,
            emission_scope_stack,
        );
    } else {
        let _ = subscriber_dispatcher::dispatch_sanitized_event(
            event,
            sanitizers,
            &subscribers,
            emission_scope_stack,
        );
    }
    Ok(())
}

/// Emit a Relay metric mark under the current or provided scope.
///
/// The measurements are validated as one atomic envelope before the mark is
/// queued. The emitted mark uses the Relay-owned metric data schema so metric
/// exporters can route it without relying on mutable metadata.
///
/// # Errors
/// Returns [`FlowError::InvalidArgument`] when the measurement envelope is
/// invalid, or any error returned while emitting the underlying mark.
pub fn metric(params: EmitMetricEventParams<'_>) -> Result<()> {
    ensure_runtime_owner()?;
    let envelope = MetricEnvelope {
        measurements: params.measurements,
    };
    envelope
        .validate()
        .map_err(|error| FlowError::InvalidArgument(error.to_string()))?;
    let data = serde_json::to_value(envelope).map_err(|error| {
        FlowError::InvalidArgument(format!("metric envelope could not be serialized: {error}"))
    })?;
    event(
        EmitMarkEventParams::builder()
            .name(params.name)
            .parent_opt(params.parent)
            .data(data)
            .data_schema(
                DataSchema::builder()
                    .name(METRIC_DATA_SCHEMA_NAME)
                    .version(METRIC_DATA_SCHEMA_VERSION)
                    .build(),
            )
            .metadata_opt(params.metadata)
            .timestamp_opt(params.timestamp)
            .build(),
    )
}

/// Emit a metric mark using the target scope's captured stack context.
///
/// Polling runs outside the caller's task and must still use the target
/// Agent's local subscriber and sanitizer chain.
/// Returns `false` if the target scope closed before the mark could be queued.
pub(crate) fn metric_on_scope_stack(
    name: &str,
    measurements: Vec<MetricMeasurement>,
    parent: &ScopeHandle,
    timestamp: DateTime<Utc>,
    scope_stack: ScopeStackHandle,
) -> Result<bool> {
    ensure_runtime_owner()?;
    let target_scope_stack = {
        let guard = scope_stack
            .read()
            .map_err(|error| scope_stack_lock_error(error, "metric"))?;
        let Some(snapshot) = guard.snapshot_through_scope(&parent.uuid) else {
            return Ok(false);
        };
        std::sync::Arc::new(std::sync::RwLock::new(snapshot))
    };
    let envelope = MetricEnvelope { measurements };
    envelope
        .validate()
        .map_err(|error| FlowError::InvalidArgument(error.to_string()))?;
    let data = serde_json::to_value(envelope).map_err(|error| {
        FlowError::InvalidArgument(format!("metric envelope could not be serialized: {error}"))
    })?;
    let scope_subscribers = {
        let guard = target_scope_stack
            .read()
            .map_err(|error| scope_stack_lock_error(error, "metric"))?;
        guard.collect_scope_local_subscribers()
    };
    let subscribers = snapshot_event_subscribers(scope_subscribers)?;
    let event = {
        let context = global_context();
        let state = context
            .read()
            .map_err(|error| FlowError::Internal(error.to_string()))?;
        state.create_event(MarkEvent::new(
            BaseEvent::builder()
                .name(name)
                .parent_uuid(parent.uuid)
                .timestamp(timestamp)
                .data(data)
                .data_schema(
                    DataSchema::builder()
                        .name(METRIC_DATA_SCHEMA_NAME)
                        .version(METRIC_DATA_SCHEMA_VERSION)
                        .build(),
                )
                .build(),
            None,
            None,
        ))
    };
    let sanitizers = snapshot_event_sanitizers(&event, &target_scope_stack).unwrap_or_default();
    let _ = subscriber_dispatcher::dispatch_sanitized_event(
        event,
        sanitizers,
        &subscribers,
        target_scope_stack,
    );
    Ok(true)
}

#[cfg(test)]
#[path = "../../tests/unit/scope_api_tests.rs"]
mod tests;
