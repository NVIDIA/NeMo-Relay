// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Callback type aliases used by the runtime middleware pipeline.
//!
//! The public middleware registration APIs accept callback closures with the
//! signatures defined in this module. These aliases centralize those signatures
//! so the runtime can compose tool and LLM middleware consistently across
//! bindings.

use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::pin::Pin;
use std::sync::{
    Arc,
    atomic::{AtomicU8, Ordering},
};
use std::task::{Context, Poll};

use tokio_stream::Stream;

use crate::Json;
use crate::api::event::{Event, EventSanitizeFields};
use crate::api::llm::{LlmRequest, LlmRequestInterceptOutcome};
use crate::api::registry::RuntimeRegistrationKind;
use crate::api::tool::{ToolExecutionInterceptOutcome, ToolExecutionResult};
pub use crate::codec::identity::{BuiltinLlmCodec, LlmCodecIdentity};
use crate::codec::request::AnnotatedLlmRequest;
use crate::codec::traits::{LlmCodec, LlmResponseCodec};
use crate::error::Result;

/// Decide whether matching global runtime registrations remain eligible.
///
/// Relay invokes this callback with the gate's configured registration kinds
/// and the target registration's effective name. Returning `None` enables the
/// target. Returning a reason string disables it for the current snapshot.
pub type ConditionalMiddlewareGuardrailFn =
    Arc<dyn Fn(&BTreeSet<RuntimeRegistrationKind>, &str) -> Option<String> + Send + Sync>;

/// Sanitize mutable observability fields on a fully constructed event.
///
/// The callback receives the current event as immutable context and the fields
/// it may replace. Later callbacks observe fields returned by earlier entries.
pub type EventSanitizeFn = Arc<
    dyn Fn(
            Arc<Event>,
            EventSanitizeFields,
        ) -> Pin<Box<dyn Future<Output = Result<EventSanitizeFields>> + Send>>
        + Send
        + Sync,
>;

/// Add flat metadata attributes to a fully constructed event.
///
/// The callback receives immutable event context and returns dotted metadata
/// keys to insert. Relay validates the returned keys and values before merging
/// them, and never overwrites metadata that is already present.
pub type EventMetadataInjectorFn = Arc<
    dyn Fn(Arc<Event>) -> Pin<Box<dyn Future<Output = Result<BTreeMap<String, Json>>> + Send>>
        + Send
        + Sync,
>;

/// Sanitize a tool request payload before the runtime records it.
///
/// Tool sanitize callbacks are used only for observability payloads. They can
/// rewrite the JSON arguments recorded on tool-start events without changing
/// the caller-owned request that is passed to the tool implementation.
///
/// # Parameters
/// - First argument: Tool name associated with the request payload.
/// - Second argument: JSON payload to sanitize for observability.
///
/// # Returns
/// Sanitized JSON payload for the emitted event.
pub type ToolSanitizeFn =
    Arc<dyn Fn(String, Json) -> Pin<Box<dyn Future<Output = Result<Json>> + Send>> + Send + Sync>;
/// Decide whether a tool call is allowed to continue.
///
/// The callback receives the tool name and the current argument payload. It can
/// return `Ok(None)` to allow execution, `Ok(Some(reason))` to reject the call
/// with a guardrail message, or an error to abort evaluation entirely.
///
/// This alias is [`Arc`]-backed so the runtime can clone conditional
/// guardrails into an evaluation snapshot and invoke them after registry locks
/// are released.
///
/// # Parameters
/// - First argument: Tool name being evaluated.
/// - Second argument: Current tool argument payload.
///
/// # Returns
/// A [`Result`] containing `Ok(None)` when execution is allowed or
/// `Ok(Some(reason))` when the guardrail rejects the call.
///
/// # Errors
/// The callback can return any [`FlowError`](crate::error::FlowError) to abort
/// guardrail evaluation.
pub type ToolConditionalFn = Arc<
    dyn Fn(String, Json) -> Pin<Box<dyn Future<Output = Result<Option<String>>> + Send>>
        + Send
        + Sync,
>;
/// Rewrite tool arguments before execution.
///
/// Tool request intercepts run in priority order and can transform the JSON
/// payload that is eventually passed into the tool execution callback.
///
/// # Parameters
/// - First argument: Tool name associated with the request.
/// - Second argument: JSON argument payload to transform.
///
/// # Returns
/// A [`Result`] containing the transformed JSON argument payload.
///
/// # Errors
/// The callback can return any [`FlowError`](crate::error::FlowError) to abort
/// the request-intercept chain.
pub type ToolInterceptFn =
    Arc<dyn Fn(String, Json) -> Pin<Box<dyn Future<Output = Result<Json>> + Send>> + Send + Sync>;
/// Continuation type invoked by tool execution intercepts.
///
/// Execution intercepts receive this callable as their `next` continuation and
/// can call it with modified arguments, wrap it, or skip it entirely.
///
/// # Parameters
/// - First argument: JSON argument payload to pass to the remaining execution
///   chain.
///
/// # Returns
/// A future resolving to the downstream tool result and optional opaque
/// annotation. Pending marks from downstream intercepts are retained by the
/// runtime and are not exposed through this continuation.
///
/// # Errors
/// The future resolves to an error when the remaining execution chain fails.
///
/// # Lifetime
/// This continuation can be called repeatedly or concurrently while its
/// execution-intercept callback is still running. Each invocation receives an
/// isolated snapshot of the scopes visible when `next` is called. Calls that
/// remain unfinished or begin after the interceptor settles are rejected.
pub type ToolExecutionNextFn = Arc<
    dyn Fn(Json) -> Pin<Box<dyn Future<Output = Result<ToolExecutionResult>> + Send>> + Send + Sync,
>;
/// Per-call context delivered to a tool execution intercept.
///
/// The context carries the tool name, the argument payload entering this
/// intercept, and the provider-issued tool-call correlation identifier recorded
/// on the managed tool handle. Intercepts that complete execution without
/// invoking the remaining chain use `tool_call_id` to associate their result
/// with the originating tool call.
#[derive(Clone, Default)]
pub struct ToolExecutionContext {
    tool_name: String,
    args: Json,
    tool_call_id: Option<String>,
    execution_context: Option<crate::api::tool::ApplicationExecutionContext>,
}

impl std::fmt::Debug for ToolExecutionContext {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("ToolExecutionContext")
            .field("tool_name", &self.tool_name)
            .field("tool_call_id", &self.tool_call_id)
            .finish_non_exhaustive()
    }
}

impl ToolExecutionContext {
    /// Construct a context for a tool name and argument payload.
    #[must_use]
    pub fn new(tool_name: impl Into<String>, args: Json) -> Self {
        Self {
            tool_name: tool_name.into(),
            args,
            tool_call_id: None,
            execution_context: None,
        }
    }

    /// Attach the provider-issued tool-call correlation identifier.
    #[must_use]
    pub fn with_tool_call_id(mut self, tool_call_id: Option<String>) -> Self {
        self.tool_call_id = tool_call_id;
        self
    }

    /// Attach invocation-local application context, separate from tool arguments.
    /// Managed execution validates the Relay envelope and resource limits at admission.
    /// Application-specific keys and policy belong under its `data` field.
    #[must_use]
    pub fn with_execution_context(
        mut self,
        execution_context: Option<crate::api::tool::ApplicationExecutionContext>,
    ) -> Self {
        self.execution_context = execution_context;
        self
    }

    /// Inspect the caller-supplied context. Relay assigns no authorization meaning.
    /// It is not emitted in lifecycle events or inherited by nested calls.
    #[must_use]
    pub fn execution_context(&self) -> Option<&crate::api::tool::ApplicationExecutionContext> {
        self.execution_context.as_ref()
    }

    /// Replace the argument payload, preserving the remaining fields.
    #[must_use]
    #[doc(hidden)]
    pub fn with_args(mut self, args: Json) -> Self {
        self.args = args;
        self
    }

    /// Return the tool name associated with the execution.
    #[must_use]
    pub fn tool_name(&self) -> &str {
        &self.tool_name
    }

    /// Return the JSON argument payload entering this intercept.
    #[must_use]
    pub fn args(&self) -> &Json {
        &self.args
    }

    /// Consume the context and return its JSON argument payload.
    #[must_use]
    pub fn into_args(self) -> Json {
        self.args
    }

    /// Return the provider-issued tool-call correlation identifier, when the
    /// managed tool call recorded one.
    #[must_use]
    pub fn tool_call_id(&self) -> Option<&str> {
        self.tool_call_id.as_deref()
    }
}

/// Wrap or replace tool execution with access to the full call context.
///
/// The argument payload is carried on the context rather than passed
/// separately, and the managed `tool_call_id` is available.
///
/// # Parameters
/// - First argument: Per-call [`ToolExecutionContext`].
/// - Second argument: Continuation for the remaining execution chain.
///
/// # Returns
/// A future resolving to the canonical tool execution outcome, containing the
/// tool result and any pending lifecycle marks produced by this intercept.
///
/// # Errors
/// The future resolves to an error when the intercept or remaining execution
/// chain fails.
pub type ToolExecutionFn = Arc<
    dyn Fn(
            ToolExecutionContext,
            ToolExecutionNextFn,
        ) -> Pin<Box<dyn Future<Output = Result<ToolExecutionInterceptOutcome>> + Send>>
        + Send
        + Sync,
>;

/// One-way flags for publishing sanitized bodies and their annotations.
/// Cloned sanitizer contexts for one publication share these decisions.
#[derive(Clone, Debug, Default)]
pub struct AnnotationRefresh(Option<Arc<AtomicU8>>);

impl AnnotationRefresh {
    const REFRESH: u8 = 1;
    const REUSE_RESPONSE_TELEMETRY: u8 = 2;

    /// Track whether a callback invalidates an independently supplied annotation.
    #[doc(hidden)]
    pub fn tracked() -> Self {
        Self(Some(Arc::new(AtomicU8::new(0))))
    }

    /// Discard the supplied annotation even if the selected body is already clean.
    pub fn require(&self) {
        self.set(Self::REFRESH);
    }

    /// Whether a sanitizer requires decoding the accepted body again.
    #[must_use]
    pub fn is_required(&self) -> bool {
        self.contains(Self::REFRESH)
    }

    /// Refresh the response annotation and reuse the accepted LLM payload for derived telemetry.
    #[doc(hidden)]
    pub fn require_for_telemetry_reuse(&self) {
        self.set(Self::REFRESH | Self::REUSE_RESPONSE_TELEMETRY);
    }

    /// Reuse the accepted response for derived telemetry with the existing annotation policy.
    #[doc(hidden)]
    pub fn reuse_response_telemetry(&self) {
        self.set(Self::REUSE_RESPONSE_TELEMETRY);
    }

    /// Whether sanitized response data must also govern a derived telemetry record.
    #[must_use]
    #[doc(hidden)]
    pub fn requires_telemetry_reuse(&self) -> bool {
        self.contains(Self::REUSE_RESPONSE_TELEMETRY)
    }

    fn set(&self, bits: u8) {
        if let Some(flag) = &self.0 {
            flag.fetch_or(bits, Ordering::Relaxed);
        }
    }

    fn contains(&self, bit: u8) -> bool {
        self.0
            .as_ref()
            .is_some_and(|flag| flag.load(Ordering::Relaxed) & bit != 0)
    }
}

/// Per-call codec identity and capability for an LLM request.
///
/// The context distinguishes no codec, Relay built-ins, runtime-registered
/// codecs, and active codecs with no stable identity.
#[derive(Clone, Default)]
pub struct LlmSanitizeRequestContext {
    /// Controls reuse of a supplied telemetry annotation for this payload.
    pub annotation_refresh: AnnotationRefresh,
    /// Identity of the codec active for this payload direction.
    codec: LlmCodecIdentity,
    request_codec: Option<Arc<dyn LlmCodec>>,
}

/// Request codec context exposed to an LLM execution intercept.
///
/// This is the same context passed to request sanitizers. The alias keeps the
/// execution API independent of sanitizer-specific naming.
pub type LlmRequestContext = LlmSanitizeRequestContext;

impl std::fmt::Debug for LlmSanitizeRequestContext {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LlmSanitizeRequestContext")
            .field("codec", &self.codec)
            .finish_non_exhaustive()
    }
}

impl LlmSanitizeRequestContext {
    /// Construct a context that carries only a codec identity.
    ///
    /// Identity-only contexts do not carry a codec handle, so
    /// [`Self::resolve_codec`] returns `None` even when the identity describes
    /// an active codec.
    #[must_use]
    pub fn with_identity(codec: LlmCodecIdentity) -> Self {
        Self {
            codec,
            ..Self::default()
        }
    }

    /// Construct request codec context from the active request codec.
    #[must_use]
    pub fn for_request_codec(codec: Option<Arc<dyn LlmCodec>>) -> Self {
        let identity = codec
            .as_deref()
            .map_or(LlmCodecIdentity::None, LlmCodec::codec_identity);
        Self {
            codec: identity,
            request_codec: codec,
            ..Self::default()
        }
    }

    /// Return the identity of the codec active for this payload direction.
    #[must_use]
    pub fn codec(&self) -> &LlmCodecIdentity {
        &self.codec
    }

    /// Resolve the active request codec.
    ///
    /// Returns `None` for contexts constructed with [`Self::with_identity`].
    #[must_use]
    pub fn resolve_codec(&self) -> Option<Arc<dyn LlmCodec>> {
        self.request_codec.clone()
    }
}

/// Per-call codec identity and capability for an LLM response.
///
/// The context distinguishes no codec, Relay built-ins, runtime-registered
/// codecs, and active codecs with no stable identity.
#[derive(Clone, Default)]
pub struct LlmSanitizeResponseContext {
    /// Controls reuse of a supplied telemetry annotation for this payload.
    pub annotation_refresh: AnnotationRefresh,
    /// Identity of the codec active for this payload direction.
    codec: LlmCodecIdentity,
    response_codec: Option<Arc<dyn LlmResponseCodec>>,
}

/// Response codec context exposed to a non-streaming LLM execution intercept.
///
/// This is the same context passed to response sanitizers. The alias keeps the
/// execution API independent of sanitizer-specific naming.
pub type LlmResponseContext = LlmSanitizeResponseContext;

impl std::fmt::Debug for LlmSanitizeResponseContext {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("LlmSanitizeResponseContext")
            .field("codec", &self.codec)
            .finish_non_exhaustive()
    }
}

impl LlmSanitizeResponseContext {
    /// Construct a context that carries only a codec identity.
    ///
    /// Identity-only contexts do not carry a codec handle, so
    /// [`Self::resolve_codec`] returns `None` even when the identity describes
    /// an active codec.
    #[must_use]
    pub fn with_identity(codec: LlmCodecIdentity) -> Self {
        Self {
            codec,
            ..Self::default()
        }
    }

    /// Construct response codec context from the active response codec.
    #[must_use]
    pub fn for_response_codec(codec: Option<Arc<dyn LlmResponseCodec>>) -> Self {
        let identity = codec
            .as_deref()
            .map_or(LlmCodecIdentity::None, LlmResponseCodec::codec_identity);
        Self {
            codec: identity,
            response_codec: codec,
            ..Self::default()
        }
    }

    /// Return the identity of the codec active for this payload direction.
    #[must_use]
    pub fn codec(&self) -> &LlmCodecIdentity {
        &self.codec
    }

    /// Resolve the active response codec.
    ///
    /// Returns `None` for contexts constructed with [`Self::with_identity`].
    #[must_use]
    pub fn resolve_codec(&self) -> Option<Arc<dyn LlmResponseCodec>> {
        self.response_codec.clone()
    }
}

/// Sanitize an LLM request before the runtime records it.
///
/// LLM request sanitizers affect the serialized request payload emitted on
/// start events. They do not mutate the caller-owned [`LlmRequest`] unless a
/// separate request intercept does so.
///
/// # Parameters
/// - First argument: LLM request payload to sanitize for observability.
/// - Second argument: Per-call request codec identity and capability.
///
/// # Returns
/// `Some` contains the sanitized request for the emitted event. `None` omits
/// both the raw request payload and its annotation from that event.
///
/// The context is always supplied and distinguishes no codec, built-in codecs,
/// runtime-registered codecs, and opaque active codecs.
pub type LlmSanitizeRequestFn = Arc<
    dyn Fn(
            LlmRequest,
            LlmSanitizeRequestContext,
        ) -> Pin<Box<dyn Future<Output = Result<Option<LlmRequest>>> + Send>>
        + Send
        + Sync,
>;
/// Sanitize an LLM response before the runtime records it.
///
/// These callbacks rewrite the JSON response payload captured on LLM-end
/// events, which is useful for redaction or payload normalization.
///
/// # Parameters
/// - First argument: JSON response payload to sanitize for observability.
/// - Second argument: Per-call response codec identity and capability.
///
/// # Returns
/// `Some` contains the sanitized response for the emitted event. `None` omits
/// both the raw response payload and its annotation from that event.
///
/// The context is always supplied and distinguishes no codec, built-in codecs,
/// runtime-registered codecs, and opaque active codecs.
pub type LlmSanitizeResponseFn = Arc<
    dyn Fn(
            Json,
            LlmSanitizeResponseContext,
        ) -> Pin<Box<dyn Future<Output = Result<Option<Json>>> + Send>>
        + Send
        + Sync,
>;
/// Decide whether an LLM call is allowed to continue.
///
/// The callback receives the current [`LlmRequest`] and can allow execution,
/// reject it with a guardrail reason, or return an error.
///
/// This alias is [`Arc`]-backed so the runtime can clone conditional
/// guardrails into an evaluation snapshot and invoke them after registry locks
/// are released.
///
/// # Parameters
/// - First argument: Current [`LlmRequest`] being evaluated.
///
/// # Returns
/// A [`Result`] containing `Ok(None)` when execution is allowed or
/// `Ok(Some(reason))` when the guardrail rejects the call.
///
/// # Errors
/// The callback can return any [`FlowError`](crate::error::FlowError) to abort
/// guardrail evaluation.
pub type LlmConditionalFn = Arc<
    dyn Fn(LlmRequest) -> Pin<Box<dyn Future<Output = Result<Option<String>>> + Send>>
        + Send
        + Sync,
>;
/// Rewrite or annotate an LLM request before execution.
///
/// Request intercepts can transform the wire request, attach or replace a
/// normalized [`AnnotatedLlmRequest`], or both.
///
/// # Parameters
/// - First argument: Logical provider or model family name.
/// - Second argument: LLM request to transform.
/// - Third argument: Optional normalized request annotation to carry forward.
///
/// # Returns
/// A [`Result`] containing the canonical request-intercept outcome.
/// Without a request codec, the returned request is authoritative. With a
/// request codec, its headers remain writable while its content must remain
/// unchanged; provider-body edits must be returned through the required
/// annotation.
///
/// # Errors
/// The callback can return any [`FlowError`](crate::error::FlowError) to abort
/// the request-intercept chain.
pub type LlmRequestInterceptFn = Arc<
    dyn Fn(
            String,
            LlmRequest,
            Option<AnnotatedLlmRequest>,
        ) -> Pin<Box<dyn Future<Output = Result<LlmRequestInterceptOutcome>> + Send>>
        + Send
        + Sync,
>;
/// Continuation type invoked by non-streaming LLM execution intercepts.
///
/// Execution intercepts use this callable to continue the non-streaming LLM
/// pipeline after applying their own logic.
///
/// # Parameters
/// - First argument: LLM request to pass to the remaining execution chain.
///
/// # Returns
/// A future resolving to the provider response JSON.
///
/// # Errors
/// The future resolves to an error when the remaining execution chain fails.
///
/// # Lifetime
/// This continuation can be called repeatedly or concurrently while its
/// execution-intercept callback is still running. Each invocation receives an
/// isolated snapshot of the scopes visible when `next` is called. Calls that
/// remain unfinished or begin after the interceptor settles are rejected.
pub type LlmExecutionNextFn =
    Arc<dyn Fn(LlmRequest) -> Pin<Box<dyn Future<Output = Result<Json>> + Send>> + Send + Sync>;
/// Wrap or replace non-streaming LLM execution.
///
/// A non-streaming execution intercept receives the logical provider name, the
/// current request, the invocation codec context, and the continuation
/// representing the rest of the chain.
///
/// # Parameters
/// - First argument: Logical provider or model family name.
/// - Second argument: Current LLM request.
/// - Third argument: Request and unary-response codec context.
/// - Fourth argument: Continuation for the remaining execution chain.
///
/// # Returns
/// A future resolving to the provider response JSON.
///
/// # Errors
/// The future resolves to an error when the intercept or remaining execution
/// chain fails.
pub type LlmExecutionFn = Arc<
    dyn Fn(
            &str,
            LlmRequest,
            super::llm_execution_context::LlmExecutionContext,
            LlmExecutionNextFn,
        ) -> Pin<Box<dyn Future<Output = Result<Json>> + Send>>
        + Send
        + Sync,
>;
/// Stream of JSON chunks produced by the managed streaming LLM pipeline.
///
/// In addition to ordinary stream polling, managed streams provide an explicit
/// asynchronous close operation. A successful close means the producer has
/// released its resources; subsequent polls return no more chunks.
pub struct LlmJsonStream {
    inner: Pin<Box<dyn LlmStreamInner>>,
}

impl LlmJsonStream {
    /// Wrap a stream whose producer has no asynchronous teardown work.
    pub fn new<S>(stream: S) -> Self
    where
        S: Stream<Item = Result<Json>> + Send + 'static,
    {
        Self {
            inner: Box::pin(DefaultLlmStream {
                stream: Some(Box::pin(stream)),
            }),
        }
    }

    /// Wrap a stream that implements explicit asynchronous teardown.
    pub fn from_closeable<S>(stream: S) -> Self
    where
        S: LlmStreamInner + 'static,
    {
        Self {
            inner: Box::pin(stream),
        }
    }

    /// Stop the producer and wait for its cleanup to complete.
    pub async fn close(&mut self) -> Result<()> {
        self.inner.as_mut().close().await
    }

    /// Close the stream and return cleanup and finalizer results apart.
    pub async fn close_outcome(&mut self) -> LlmStreamCloseOutcome {
        self.inner.as_mut().close_outcome().await
    }

    /// Record that the consumer stopped reading before the stream ended.
    pub fn cancel(&mut self) {
        self.inner.as_mut().cancel();
    }

    #[doc(hidden)]
    pub fn terminalize(&mut self) {
        self.inner.as_mut().terminalize();
    }
}

impl Stream for LlmJsonStream {
    type Item = Result<Json>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        self.get_mut().inner.as_mut().poll_next(cx)
    }
}

/// Internal close-aware stream implementation.
pub trait LlmStreamInner: Stream<Item = Result<Json>> + Send {
    /// Release lifecycle guards once the consumer-visible stream has ended
    /// while retaining the producer for a later explicit close.
    fn terminalize(self: Pin<&mut Self>) {}

    /// Record that the consumer stopped reading before the stream ended.
    fn cancel(self: Pin<&mut Self>) {}

    /// Stop the producer and wait for cleanup. Implementations must be idempotent.
    fn close(self: Pin<&mut Self>) -> Pin<Box<dyn Future<Output = Result<()>> + Send + '_>>;

    /// Close the stream and return cleanup and finalizer results apart.
    fn close_outcome(
        self: Pin<&mut Self>,
    ) -> Pin<Box<dyn Future<Output = LlmStreamCloseOutcome> + Send + '_>> {
        Box::pin(async move {
            LlmStreamCloseOutcome {
                cleanup: self.close().await,
                finalizer: Ok(()),
            }
        })
    }
}

/// Results of closing a managed stream.
#[derive(Clone, Debug)]
pub struct LlmStreamCloseOutcome {
    /// Unreported stream error, or producer cleanup failure.
    pub cleanup: Result<()>,
    /// Finalizer failure.
    pub finalizer: Result<()>,
}

impl LlmStreamCloseOutcome {
    /// Returns the cleanup error first, then the finalizer error.
    pub fn into_result(self) -> Result<()> {
        self.cleanup.and(self.finalizer)
    }
}

struct DefaultLlmStream<S> {
    stream: Option<Pin<Box<S>>>,
}

impl<S> Stream for DefaultLlmStream<S>
where
    S: Stream<Item = Result<Json>> + Send,
{
    type Item = Result<Json>;

    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        match this.stream.as_mut() {
            Some(stream) => stream.as_mut().poll_next(cx),
            None => Poll::Ready(None),
        }
    }
}

impl<S> LlmStreamInner for DefaultLlmStream<S>
where
    S: Stream<Item = Result<Json>> + Send,
{
    fn close(self: Pin<&mut Self>) -> Pin<Box<dyn Future<Output = Result<()>> + Send + '_>> {
        self.get_mut().stream.take();
        Box::pin(async { Ok(()) })
    }
}
/// Per-chunk collector used by the streaming LLM runtime.
///
/// # Parameters
/// - First argument: One JSON chunk emitted by the provider stream.
///
/// # Returns
/// A [`Result`] that is `Ok(())` when the chunk was collected.
///
/// # Errors
/// The callback can return any [`FlowError`](crate::error::FlowError) to abort
/// stream processing.
pub type LlmCollectorFn = Box<dyn FnMut(Json) -> Result<()> + Send>;
/// Future returned by an asynchronous collector.
pub type LlmCollectorFuture = Pin<Box<dyn Future<Output = Result<()>> + Send>>;
/// Collector that is awaited; see [`LlmCollector`].
pub type LlmAsyncCollectorFn = Box<dyn FnMut(Json) -> LlmCollectorFuture + Send>;

/// Collector used to accumulate streaming response chunks.
///
/// An asynchronous collector still pending at `close()` is awaited after the
/// producer closes, so it must settle once the producer does. Any
/// `FnMut(Json) -> Result<()>` converts into the synchronous form.
pub enum LlmCollector {
    /// Runs inline while the stream is polled.
    Sync(LlmCollectorFn),
    /// Awaited before its chunk is yielded.
    Async(LlmAsyncCollectorFn),
}

impl LlmCollector {
    /// Wrap a future-returning closure as an asynchronous collector.
    pub fn new_async<F, Fut>(mut collector: F) -> Self
    where
        F: FnMut(Json) -> Fut + Send + 'static,
        Fut: Future<Output = Result<()>> + Send + 'static,
    {
        Self::Async(Box::new(move |chunk| Box::pin(collector(chunk))))
    }
}

impl<F> From<F> for LlmCollector
where
    F: FnMut(Json) -> Result<()> + Send + 'static,
{
    fn from(collector: F) -> Self {
        Self::Sync(Box::new(collector))
    }
}

/// Collector that reads each provider JSON chunk without copying it.
///
/// Copy any data you need after the callback returns. An error stops the stream
/// with the same cleanup steps as [`LlmCollectorFn`].
pub type LlmBorrowedCollectorFn = Box<dyn FnMut(&Json) -> Result<()> + Send>;
/// Finalizer used to synthesize the aggregate streaming response payload.
///
/// # Parameters
/// This callback takes no arguments.
///
/// # Returns
/// Aggregate response JSON synthesized from collected stream chunks.
pub type LlmFinalizerFn = Box<dyn FnOnce() -> Json + Send>;
/// Finalizer that can fail; see [`LlmFinalizer`].
pub type LlmFallibleFinalizerFn = Box<dyn FnOnce() -> Result<Json> + Send>;
/// Future returned by an asynchronous finalizer.
pub type LlmFinalizerFuture = Pin<Box<dyn Future<Output = Result<Json>> + Send>>;
/// Finalizer that is awaited; see [`LlmFinalizer`].
pub type LlmAsyncFinalizerFn = Box<dyn FnOnce() -> LlmFinalizerFuture + Send>;

/// Finalizer used to synthesize the aggregate streaming response payload.
///
/// A failed finalizer yields a `null` aggregate with no `data` fallback and
/// marks the END event ERROR. Any `FnOnce() -> Json` converts into the
/// infallible form.
pub enum LlmFinalizer {
    /// Returns the aggregate directly.
    Sync(LlmFinalizerFn),
    /// Returns the aggregate or a failure.
    Fallible(LlmFallibleFinalizerFn),
    /// Awaited before the END publication, so a flush inside it does not wait on this
    /// stream or other unfinished terminal publications.
    Async(LlmAsyncFinalizerFn),
}

impl LlmFinalizer {
    /// Wrap a future-returning closure as an asynchronous finalizer.
    pub fn new_async<F, Fut>(finalizer: F) -> Self
    where
        F: FnOnce() -> Fut + Send + 'static,
        Fut: Future<Output = Result<Json>> + Send + 'static,
    {
        Self::Async(Box::new(move || Box::pin(finalizer())))
    }
}

impl<F> From<F> for LlmFinalizer
where
    F: FnOnce() -> Json + Send + 'static,
{
    fn from(finalizer: F) -> Self {
        Self::Sync(Box::new(finalizer))
    }
}
/// Continuation type invoked by streaming LLM execution intercepts.
///
/// This callable represents the remainder of the streaming LLM execution chain
/// and resolves to a stream of JSON response chunks.
///
/// # Parameters
/// - First argument: LLM request to pass to the remaining streaming execution
///   chain.
///
/// # Returns
/// A future resolving to a JSON chunk stream.
///
/// # Errors
/// The future resolves to an error when the remaining streaming execution
/// chain fails.
///
/// # Lifetime
/// This continuation can be called repeatedly or concurrently while its
/// execution-intercept callback is still running. Each invocation receives an
/// isolated snapshot of the scopes visible when `next` is called. Calls that
/// remain unfinished or begin after the interceptor settles are rejected.
/// Returning an interceptor stream extends that active lifetime until the
/// stream closes, which permits lazy stream adapters to call `next` while they
/// are being consumed. A stream successfully returned by `next` keeps its
/// ordinary stream lifetime.
pub type LlmStreamExecutionNextFn = Arc<
    dyn Fn(LlmRequest) -> Pin<Box<dyn Future<Output = Result<LlmJsonStream>> + Send>> + Send + Sync,
>;
/// Wrap or replace streaming LLM execution.
///
/// A streaming execution intercept can observe or modify the request before
/// invoking the continuation, and it can also replace the returned stream.
/// Its execution context exposes the request codec but deliberately omits a
/// response codec because Relay codecs decode complete responses, not chunks.
///
/// # Parameters
/// - First argument: Logical provider or model family name.
/// - Second argument: Current LLM request.
/// - Third argument: Request codec context with no response direction.
/// - Fourth argument: Continuation for the remaining streaming execution chain.
///
/// # Returns
/// A future resolving to a JSON chunk stream.
///
/// # Errors
/// The future resolves to an error when the intercept or remaining streaming
/// execution chain fails.
pub type LlmStreamExecutionFn = Arc<
    dyn Fn(
            &str,
            LlmRequest,
            super::llm_execution_context::LlmExecutionContext,
            LlmStreamExecutionNextFn,
        ) -> Pin<Box<dyn Future<Output = Result<LlmJsonStream>> + Send>>
        + Send
        + Sync,
>;

/// Consume runtime lifecycle events after they are emitted.
///
/// Event subscribers are invoked for scope, tool, LLM, and mark events after
/// the runtime has built the final event payload.
///
/// # Parameters
/// - First argument: Runtime event that was just emitted.
///
/// # Returns
/// `()`.
pub type EventSubscriberFn = Arc<dyn Fn(&Event) + Send + Sync>;
