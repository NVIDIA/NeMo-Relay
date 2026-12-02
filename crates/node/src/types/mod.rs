// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod resource_metrics;

use std::sync::Arc;

use napi_derive::napi;

use crate::callback_factory::CallbackScope;
use crate::convert::parse_json;
use crate::error::{Error, Result};
use crate::json::Json;
use nemo_relay_runtime::api::runtime::subscriber_dispatcher::PublicationBuffer;
use nemo_relay_runtime::api::runtime::{ScopeStackHandle, create_scope_stack};
use serde::{Deserialize, Serialize};
use serde_json::Value;

use nemo_relay_codecs::resolve::ProviderSurface;
use nemo_relay_observability::otel_metrics::MetricTemporality as CoreMetricTemporality;
use nemo_relay_runtime::api::event::{
    DataSchema as CoreDataSchema, LogSeverity as CoreLogSeverity, MetricKind as CoreMetricKind,
    MetricMeasurement as CoreMetricMeasurement, MetricValueType as CoreMetricValueType,
};
use nemo_relay_runtime::api::llm::{LlmHandle as CoreLlmHandle, LlmRequest as CoreLlmRequest};
use nemo_relay_runtime::api::scope::{ScopeHandle as CoreScopeHandle, ScopeType as CoreScopeType};
use nemo_relay_runtime::api::tool::{
    ToolExecutionResult as CoreToolExecutionResult, ToolHandle as CoreToolHandle,
};
use nemo_relay_types::codec::request::AnnotatedLlmRequest;
use nemo_relay_types::codec::traits::{LlmCodec, LlmResponseCodec};
use nemo_relay_types::error::FlowError;

macro_rules! mirror_variants {
    ($local:ident <=> $core:ident { $($variant:ident),+ $(,)? }) => {
        mirror_variants!($local => $core { $($variant),+ });

        impl From<$core> for $local {
            fn from(value: $core) -> Self {
                match value {
                    $($core::$variant => Self::$variant,)+
                }
            }
        }
    };
    ($local:ident => $core:ident { $($variant:ident),+ $(,)? }) => {
        impl From<$local> for $core {
            fn from(value: $local) -> Self {
                match value {
                    $($local::$variant => Self::$variant,)+
                }
            }
        }
    };
}

macro_rules! mirror_fields {
    ($local:ident <=> $core:ty { $($field:ident),+ $(,)? }) => {
        mirror_fields!($local => $core { $($field),+ });
        mirror_fields!($local <= $core { $($field),+ });
    };
    ($local:ident => $core:ty { $($field:ident),+ $(,)? }) => {
        impl From<$local> for $core {
            fn from(value: $local) -> Self {
                Self {
                    $($field: value.$field.into(),)+
                }
            }
        }
    };
    ($local:ident <= $core:ty { $($field:ident),+ $(,)? }) => {
        impl From<$core> for $local {
            fn from(value: $core) -> Self {
                Self {
                    $($field: value.$field.into(),)+
                }
            }
        }
    };
}

pub(crate) use {mirror_fields, mirror_variants};

/// Identity of one visible Relay scope.
#[napi(object)]
pub struct ScopeStackEntry {
    /// Canonical UUID of the scope handle.
    pub scope_id: String,
    /// Existing Relay scope category.
    pub scope_type: ScopeType,
}

/// Detached root-to-top values including implicit and synthetic roots.
#[napi(object)]
pub struct ScopeStackSnapshot {
    /// Ordered owned entries from one coherent read.
    pub scopes: Vec<ScopeStackEntry>,
}

mirror_fields!(
    ScopeStackEntry
        <= nemo_relay_runtime::api::runtime::ScopeStackEntry {
            scope_id,
            scope_type,
        }
);

impl From<nemo_relay_runtime::api::runtime::ScopeStackSnapshot> for ScopeStackSnapshot {
    fn from(snapshot: nemo_relay_runtime::api::runtime::ScopeStackSnapshot) -> Self {
        Self {
            scopes: snapshot.scopes.into_iter().map(Into::into).collect(),
        }
    }
}

/// The type of an execution scope in the agent runtime hierarchy.
#[napi]
pub enum ScopeType {
    /// An autonomous agent scope.
    Agent,
    /// A generic function invocation scope.
    Function,
    /// A tool execution scope.
    Tool,
    /// A large language model call scope.
    Llm,
    /// A retriever (vector search / RAG) scope.
    Retriever,
    /// An embedding model scope.
    Embedder,
    /// A reranker model scope.
    Reranker,
    /// A guardrail evaluation scope.
    Guardrail,
    /// An evaluator / scoring scope.
    Evaluator,
    /// A user-defined custom scope type.
    Custom,
    /// An unknown or unclassified scope type.
    Unknown,
}

mirror_variants!(ScopeType <=> CoreScopeType {
    Agent, Function, Tool, Llm, Retriever, Embedder, Reranker, Guardrail, Evaluator, Custom,
    Unknown,
});

/// Severity attached to a mark projected as an OpenTelemetry log.
#[napi]
pub enum LogSeverity {
    Trace,
    Debug,
    Info,
    Warn,
    Error,
}

mirror_variants!(LogSeverity => CoreLogSeverity { Trace, Debug, Info, Warn, Error });

/// OpenTelemetry instrument kind recorded by a metric measurement.
#[napi]
pub enum MetricKind {
    Counter,
    UpDownCounter,
    Gauge,
    Histogram,
}

mirror_variants!(MetricKind => CoreMetricKind { Counter, UpDownCounter, Gauge, Histogram });

/// Explicit numeric representation used by a metric measurement.
#[napi]
pub enum MetricValueType {
    U64,
    I64,
    F64,
}

mirror_variants!(MetricValueType => CoreMetricValueType { U64, I64, F64 });

/// Preferred aggregation temporality for OTLP metric export.
#[napi]
pub enum MetricTemporality {
    Cumulative,
    Delta,
    LowMemory,
}

mirror_variants!(MetricTemporality => CoreMetricTemporality { Cumulative, Delta, LowMemory });

/// Schema identifier attached to an event's opaque data payload.
#[napi(object)]
pub struct DataSchema {
    pub name: String,
    pub version: String,
}

mirror_fields!(DataSchema => CoreDataSchema { name, version });

/// One typed recording operation emitted by `metric`.
#[napi(object)]
pub struct MetricMeasurement {
    pub name: String,
    pub kind: MetricKind,
    pub value_type: MetricValueType,
    #[napi(ts_type = "number")]
    pub value: Json,
    pub unit: Option<String>,
    pub description: Option<String>,
    pub attributes: Option<Json>,
    pub boundaries: Option<Vec<f64>>,
}

impl From<MetricMeasurement> for CoreMetricMeasurement {
    fn from(value: MetricMeasurement) -> Self {
        Self {
            name: value.name,
            kind: value.kind.into(),
            value_type: value.value_type.into(),
            value: value.value.0,
            unit: value.unit,
            description: value.description,
            attributes: value.attributes.map(Value::from),
            boundaries: value.boundaries,
        }
    }
}

/// Canonical application-visible result of tool execution.
///
/// `result` is application-owned JSON. `annotation` is optional opaque adjacent
/// metadata that Relay transports without interpretation.
#[napi(object)]
pub struct ToolExecutionResult {
    pub result: Json,
    pub annotation: Option<Json>,
}

impl From<ToolExecutionResult> for CoreToolExecutionResult {
    fn from(value: ToolExecutionResult) -> Self {
        Self {
            result: value.result.0,
            annotation: value
                .annotation
                .map(Value::from)
                .filter(|annotation| !annotation.is_null()),
        }
    }
}

impl From<CoreToolExecutionResult> for ToolExecutionResult {
    fn from(value: CoreToolExecutionResult) -> Self {
        Self {
            result: Json(value.result),
            annotation: value.annotation.map(Json),
        }
    }
}

/// Per-call context delivered to a tool execution intercept.
///
/// `toolCallId` is the provider-issued correlation identifier recorded on
/// the managed tool call, or `null` when the call did not record one. It lets
/// an intercept that completes execution without invoking the remaining chain
/// associate its result with the originating tool call.
#[allow(dead_code, reason = "declared for generated TypeScript only")]
#[napi(object, use_nullable = true)]
pub struct ToolExecutionContext {
    pub tool_name: String,
    pub args: Json,
    pub tool_call_id: Option<String>,
    /// Host-supplied invocation-local JSON object; absent is null. Not event metadata or authority.
    #[napi(ts_type = "ApplicationExecutionContext")]
    pub execution_context: Option<Json>,
}

/// A mark Relay materializes under a managed lifecycle.
#[allow(dead_code, reason = "declared for generated TypeScript only")]
#[napi(object)]
pub struct PendingMarkSpec {
    pub name: String,
    #[napi(ts_type = "string | null")]
    pub category: Option<String>,
    pub category_profile: Option<Json>,
    pub data: Option<Json>,
    #[napi(ts_type = "{ name: string; version: string } | null")]
    pub data_schema: Option<Json>,
    pub metadata: Option<Json>,
    #[napi(ts_type = "'trace' | 'debug' | 'info' | 'warn' | 'warning' | 'error' | null")]
    pub severity: Option<String>,
}

/// Handle to an isolated scope stack for per-request/per-task isolation.
#[napi]
pub struct ScopeStack {
    pub(crate) inner: ScopeStackHandle,
    pub(crate) publication_buffer: Option<PublicationBuffer>,
    pub(crate) captured_scope: Option<CallbackScope>,
}

#[napi]
impl ScopeStack {
    /// Creates a new isolated scope stack with its own root scope.
    #[napi(constructor, catch_unwind)]
    pub fn new() -> Self {
        create_scope_stack().into()
    }
}

impl From<ScopeStackHandle> for ScopeStack {
    fn from(h: ScopeStackHandle) -> Self {
        Self {
            inner: h,
            publication_buffer: None,
            captured_scope: None,
        }
    }
}

/// A handle to an execution scope in the agent runtime.
///
/// Scopes form a hierarchical stack representing the current execution context
/// (e.g., agent -> function -> tool). Use this handle to reference a specific scope
/// when pushing child scopes, emitting events, or making tool/LLM calls.
#[napi]
pub struct ScopeHandle {
    pub(crate) inner: CoreScopeHandle,
}

#[napi]
impl ScopeHandle {
    /// The unique identifier for this scope.
    #[napi(getter, catch_unwind)]
    pub fn uuid(&self) -> String {
        self.inner.uuid.to_string()
    }

    /// The human-readable name of this scope.
    #[napi(getter, catch_unwind)]
    pub fn name(&self) -> String {
        self.inner.name.clone()
    }

    /// The type of this scope (Agent, Tool, Llm, etc.).
    #[napi(getter, catch_unwind)]
    pub fn scope_type(&self) -> ScopeType {
        self.inner.scope_type.into()
    }

    /// Bitfield of scope attributes (e.g., PARALLEL, RELOCATABLE).
    #[napi(getter, catch_unwind)]
    pub fn attributes(&self) -> u32 {
        self.inner.attributes.bits()
    }

    /// The UUID of this scope's parent, or `null` if this is the root scope.
    #[napi(getter, catch_unwind)]
    pub fn parent_uuid(&self) -> Option<String> {
        self.inner.parent_uuid.map(|u| u.to_string())
    }

    /// Optional user-defined data associated with this scope.
    #[napi(getter, catch_unwind, ts_return_type = "Json | null")]
    pub fn data(&self) -> Option<serde_json::Value> {
        self.inner.data.clone()
    }

    /// Optional metadata associated with this scope.
    #[napi(getter, catch_unwind, ts_return_type = "Json | null")]
    pub fn metadata(&self) -> Option<serde_json::Value> {
        self.inner.metadata.clone()
    }
}

impl From<CoreScopeHandle> for ScopeHandle {
    fn from(h: CoreScopeHandle) -> Self {
        Self { inner: h }
    }
}

/// A handle representing an in-progress tool call.
///
/// Returned by `toolCall()` and used to signal completion via `toolCallEnd()`.
#[napi]
pub struct ToolHandle {
    pub(crate) inner: CoreToolHandle,
}

#[napi]
impl ToolHandle {
    /// The unique identifier for this tool call.
    #[napi(getter, catch_unwind)]
    pub fn uuid(&self) -> String {
        self.inner.uuid.to_string()
    }

    /// The name of the tool being called.
    #[napi(getter, catch_unwind)]
    pub fn name(&self) -> String {
        self.inner.name.clone()
    }

    /// Bitfield of tool attributes (e.g., LOCAL).
    #[napi(getter, catch_unwind)]
    pub fn attributes(&self) -> u32 {
        self.inner.attributes.bits()
    }

    /// The UUID of the parent scope that initiated this tool call, or `null`.
    #[napi(getter, catch_unwind)]
    pub fn parent_uuid(&self) -> Option<String> {
        self.inner.parent_uuid.map(|u| u.to_string())
    }
}

impl From<CoreToolHandle> for ToolHandle {
    fn from(h: CoreToolHandle) -> Self {
        Self { inner: h }
    }
}

/// A handle representing an in-progress LLM call.
///
/// Returned by `llmCall()` and used to signal completion via `llmCallEnd()`.
#[napi]
pub struct LlmHandle {
    pub(crate) inner: CoreLlmHandle,
}

#[napi]
impl LlmHandle {
    /// The unique identifier for this LLM call.
    #[napi(getter, catch_unwind)]
    pub fn uuid(&self) -> String {
        self.inner.uuid.to_string()
    }

    /// The name of the LLM provider being called.
    #[napi(getter, catch_unwind)]
    pub fn name(&self) -> String {
        self.inner.name.clone()
    }

    /// Bitfield of LLM attributes (e.g., STATELESS, STREAMING).
    #[napi(getter, catch_unwind)]
    pub fn attributes(&self) -> u32 {
        self.inner.attributes.bits()
    }

    /// The UUID of the parent scope that initiated this LLM call, or `null`.
    #[napi(getter, catch_unwind)]
    pub fn parent_uuid(&self) -> Option<String> {
        self.inner.parent_uuid.map(|u| u.to_string())
    }
}

impl From<CoreLlmHandle> for LlmHandle {
    fn from(h: CoreLlmHandle) -> Self {
        Self { inner: h }
    }
}

/// Observability fields returned by mark and scope event sanitizers.
#[napi(object)]
#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct EventSanitizeFields {
    pub data: Option<Json>,
    pub category_profile: Option<Json>,
    pub metadata: Option<Json>,
}

pub(crate) fn event_sanitize_fields_from_json(
    value: Value,
) -> serde_json::Result<EventSanitizeFields> {
    let Some(object) = value.as_object() else {
        return Err(serde::de::Error::custom(
            "event sanitizer must return an object",
        ));
    };
    if !["data", "categoryProfile", "metadata"]
        .iter()
        .any(|field| object.contains_key(*field))
    {
        return Err(serde::de::Error::custom(
            "event sanitizer must return at least one sanitizer field",
        ));
    }
    serde_json::from_value(value)
}

fn codec_error(error: FlowError) -> Error {
    match error {
        FlowError::InvalidArgument(_) => Error::invalid_argument(error.to_string()),
        other => Error::Flow(other),
    }
}

pub(crate) fn decode_request(codec: &dyn LlmCodec, request: Json) -> Result<Json> {
    let request: CoreLlmRequest = parse_json(request.0, "LlmRequest")?;
    serde_json::to_value(codec.decode(&request).map_err(codec_error)?)
        .map(Json)
        .map_err(Error::from)
}

pub(crate) fn encode_request(
    codec: &dyn LlmCodec,
    annotated: Json,
    original: Json,
) -> Result<Json> {
    let annotated: AnnotatedLlmRequest = parse_json(annotated.0, "AnnotatedLlmRequest")?;
    let original: CoreLlmRequest = parse_json(original.0, "LlmRequest")?;
    serde_json::to_value(codec.encode(&annotated, &original).map_err(codec_error)?)
        .map(Json)
        .map_err(Error::from)
}

pub(crate) fn decode_response(codec: &dyn LlmResponseCodec, response: &Value) -> Result<Json> {
    serde_json::to_value(codec.decode_response(response).map_err(codec_error)?)
        .map(Json)
        .map_err(Error::from)
}

macro_rules! builtin_codec {
    ($(#[$meta:meta])* $name:ident($codec:path, $surface:expr);) => {
        builtin_codec! {
            $(#[$meta])*
            $name($codec, $surface);

            #[doc = " Decode a raw LLM response into structured form."]
            #[napi(
                js_name = "decodeResponse",
                ts_generic_types = "TResponse extends JsonCompatible<TResponse>",
                catch_unwind
            )]
            pub fn decode_response(
                &self,
                #[napi(ts_arg_type = "TResponse")] response: Json,
            ) -> Result<Json> {
                decode_response(&*self.response_codec, &response.0)
            }
        }
    };
    ($(#[$meta:meta])* $name:ident($codec:path, $surface:expr); $($decode_response:tt)+) => {
        $(#[$meta])*
        pub struct $name {
            codec: $codec,
            response_codec: Arc<dyn LlmResponseCodec>,
        }

        #[napi]
        impl $name {
            #[napi(constructor, catch_unwind)]
            pub fn new() -> Self {
                Self {
                    codec: $codec,
                    response_codec: nemo_relay_runtime::codec::response_codec($surface),
                }
            }

            /// Decode an opaque LLM request into structured form.
            #[napi(
                ts_generic_types = "TRequest extends LlmRequestCompatible<TRequest>",
                catch_unwind
            )]
            pub fn decode(
                &self,
                #[napi(ts_arg_type = "TRequest")] request: Json,
            ) -> Result<Json> {
                decode_request(&self.codec, request)
            }

            /// Encode structured changes back into an opaque LLM request.
            #[napi(
                ts_generic_types = "TAnnotated extends JsonCompatible<TAnnotated>, TOriginal extends LlmRequestCompatible<TOriginal>",
                ts_return_type = "LlmRequestShape",
                catch_unwind
            )]
            pub fn encode(
                &self,
                #[napi(ts_arg_type = "TAnnotated")] annotated: Json,
                #[napi(ts_arg_type = "TOriginal")] original: Json,
            ) -> Result<Json> {
                encode_request(&self.codec, annotated, original)
            }

            $($decode_response)+
        }
    };
}

builtin_codec! {
    #[doc = " Built-in codec for the OpenAI Chat Completions API."]
    #[doc = ""]
    #[doc = " Implements both request codec (decode/encode) and response codec"]
    #[doc = " (decodeResponse). Construct with `new OpenAIChatCodec()`."]
    #[napi(js_name = "OpenAIChatCodec")]
    OpenAIChatCodec(nemo_relay_codecs::openai_chat::OpenAIChatCodec, ProviderSurface::OpenAIChat);
}

builtin_codec! {
    #[doc = " Built-in codec for the OpenAI Responses API."]
    #[doc = ""]
    #[doc = " Implements both request codec (decode/encode) and response codec"]
    #[doc = " (decodeResponse). Construct with `new OpenAIResponsesCodec()`."]
    #[napi(js_name = "OpenAIResponsesCodec")]
    OpenAIResponsesCodec(
        nemo_relay_codecs::openai_responses::OpenAIResponsesCodec,
        ProviderSurface::OpenAIResponses
    );
}

builtin_codec! {
    #[doc = " Built-in codec for the Gemini generateContent API."]
    #[doc = ""]
    #[doc = " Implements both request codec (decode/encode) and response codec"]
    #[doc = " (decodeResponse). Construct with `new GeminiGenerateContentCodec()`."]
    #[napi(js_name = "GeminiGenerateContentCodec")]
    GeminiGenerateContentCodec(
        nemo_relay_codecs::gemini_generate_content::GeminiGenerateContentCodec,
        ProviderSurface::GeminiGenerateContent
    );

    #[doc = " Decode a raw LLM response into structured form."]
    #[doc = " Throws a TypeError if the response contains a BigInt value."]
    #[napi(
        js_name = "decodeResponse",
        ts_generic_types = "TResponse extends JsonCompatible<TResponse>",
        catch_unwind
    )]
    pub fn decode_response(
        &self,
        #[napi(ts_arg_type = "TResponse")] response: Json,
    ) -> Result<Json> {
        decode_response(&*self.response_codec, &response.0)
    }
}

builtin_codec! {
    #[doc = " Built-in codec for the Anthropic Messages API."]
    #[doc = ""]
    #[doc = " Implements both request codec (decode/encode) and response codec"]
    #[doc = " (decodeResponse). Construct with `new AnthropicMessagesCodec()`."]
    #[napi]
    AnthropicMessagesCodec(
        nemo_relay_codecs::anthropic::AnthropicMessagesCodec,
        ProviderSurface::AnthropicMessages
    );
}

builtin_codec! {
    #[doc = " Built-in codec for the OCI Generative AI chat API."]
    #[doc = ""]
    #[doc = " Implements both request codec (decode/encode) and response codec"]
    #[doc = " (decodeResponse). Construct with `new OCIGenAIChatCodec()`."]
    #[napi(js_name = "OCIGenAIChatCodec")]
    OCIGenAIChatCodec(nemo_relay_codecs::oci_genai::OCIGenAIChatCodec, ProviderSurface::OCIGenAI);
}
