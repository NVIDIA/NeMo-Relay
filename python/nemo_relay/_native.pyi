# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Stubs for the compiled ``nemo_relay._native`` extension module.

Summary:
    Type and documentation surface for the compiled Rust extension.

Description:
    The native module owns scope-stack state, lifecycle handles, event objects,
    observability exporters, codec bridges, middleware registries, plugin
    activation, and adaptive runtime hooks. Python wrapper modules generally
    provide user-facing names and examples, while this file records the native
    API shape that those wrappers import.

Exceptional flow:
    Native functions may raise exceptions produced by the Rust runtime, by
    Python callbacks invoked from middleware, or by invalid JSON-like values.
    Individual declarations call out the main exceptional paths where the
    behavior is specific.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping, Sequence
from datetime import datetime
from types import GenericAlias
from typing import ClassVar, Generic, Literal, Optional, Self, TypeAlias, TypedDict, TypeVar, final

from nemo_relay import ApplicationExecutionContext

__all__ = [
    "AdaptiveRuntime",
    "AnnotatedLLMRequest",
    "AnnotatedLLMResponse",
    "AnthropicMessagesCodec",
    "AtifExporter",
    "AtofExporter",
    "AtofExporterConfig",
    "AtofExporterMode",
    "AtofStreamSinkConfig",
    "ContentEntry",
    "ContentIterator",
    "ContentLocation",
    "DiagnosticsReader",
    "ExecutionOptions",
    "ExporterRuntimeDiagnostic",
    "ExporterRuntimeDiagnostics",
    "GeminiGenerateContentCodec",
    "LLMAttributes",
    "LLMHandle",
    "LLMRequest",
    "LLMRequestInterceptOutcome",
    "LlmCodecIdentity",
    "LlmExecutionContext",
    "LlmRequestContext",
    "LlmResponseContext",
    "LlmSanitizeRequestCodec",
    "LlmSanitizeRequestContext",
    "LlmSanitizeResponseCodec",
    "LlmSanitizeResponseContext",
    "LlmStream",
    "LogSeverity",
    "MarkEvent",
    "MessageView",
    "MetricKind",
    "MetricMeasurement",
    "MetricTemporality",
    "MetricValueType",
    "OCIGenAIChatCodec",
    "OpenAIChatCodec",
    "OpenAIResponsesCodec",
    "OpenTelemetryConfig",
    "OpenTelemetryFileSinkConfig",
    "OpenTelemetryLogConfig",
    "OpenTelemetryLogSubscriber",
    "OpenTelemetryMetricConfig",
    "OpenTelemetryMetricSubscriber",
    "OpenTelemetrySubscriber",
    "OpenTelemetryTlsConfig",
    "PayloadView",
    "PendingMarkSpec",
    "PluginContext",
    "PropagationContext",
    "ScopeAttributes",
    "ScopeEvent",
    "ScopeHandle",
    "ScopeStack",
    "ScopeStackEntry",
    "ScopeStackSnapshot",
    "ScopeType",
    "ToolAttributes",
    "ToolCallView",
    "ToolExecutionContext",
    "ToolExecutionInterceptOutcome",
    "ToolExecutionResult",
    "ToolHandle",
    "ToolResultView",
    "_PluginHostActivation",
    "_TextIterator",
    "_ThreadScopeStackBinding",
    "_ToolInterruption",
    "_collect_resource_metrics",
    "_diagnostics_query_contract",
    "_shutdown_default_logging",
    "_tool_call_execute_with_interruption",
    "active_scope_stack",
    "build_cache_telemetry_event",
    "capture_propagation_context",
    "capture_propagation_context_with_root",
    "capture_rootless_propagation_context",
    "capture_thread_scope_stack",
    "capture_traceparent",
    "create_scope_stack",
    "create_scope_stack_from_propagation",
    "current_scope_stack_snapshot",
    "deregister_conditional_middleware_guardrail",
    "deregister_event_metadata_injector",
    "deregister_llm_conditional_execution_guardrail",
    "deregister_llm_execution_intercept",
    "deregister_llm_request_intercept",
    "deregister_llm_sanitize_request_guardrail",
    "deregister_llm_sanitize_response_guardrail",
    "deregister_llm_stream_execution_intercept",
    "deregister_mark_sanitize_guardrail",
    "deregister_plugin",
    "deregister_scope_sanitize_end_guardrail",
    "deregister_scope_sanitize_start_guardrail",
    "deregister_subscriber",
    "deregister_tool_conditional_execution_guardrail",
    "deregister_tool_execution_intercept",
    "deregister_tool_request_intercept",
    "deregister_tool_sanitize_request_guardrail",
    "deregister_tool_sanitize_response_guardrail",
    "diagnostics_reader",
    "event",
    "flush_subscribers",
    "fork_scope_stack",
    "get_handle",
    "initialize",
    "list_plugin_kinds",
    "list_runtime_registrations",
    "llm_call",
    "llm_call_end",
    "llm_call_execute",
    "llm_conditional_execution",
    "llm_request_intercepts",
    "llm_stream_call_execute",
    "log",
    "metric",
    "pop_scope",
    "push_scope",
    "register_conditional_middleware_guardrail",
    "register_event_metadata_injector",
    "register_llm_conditional_execution_guardrail",
    "register_llm_execution_intercept",
    "register_llm_request_intercept",
    "register_llm_sanitize_request_guardrail",
    "register_llm_sanitize_response_guardrail",
    "register_llm_stream_execution_intercept",
    "register_mark_sanitize_guardrail",
    "register_plugin",
    "register_scope_sanitize_end_guardrail",
    "register_scope_sanitize_start_guardrail",
    "register_subscriber",
    "register_tool_conditional_execution_guardrail",
    "register_tool_execution_intercept",
    "register_tool_request_intercept",
    "register_tool_sanitize_request_guardrail",
    "register_tool_sanitize_response_guardrail",
    "restore_thread_scope_stack",
    "scope_deregister_event_metadata_injector",
    "scope_deregister_llm_conditional_execution_guardrail",
    "scope_deregister_llm_execution_intercept",
    "scope_deregister_llm_request_intercept",
    "scope_deregister_llm_sanitize_request_guardrail",
    "scope_deregister_llm_sanitize_response_guardrail",
    "scope_deregister_llm_stream_execution_intercept",
    "scope_deregister_mark_sanitize_guardrail",
    "scope_deregister_scope_sanitize_end_guardrail",
    "scope_deregister_scope_sanitize_start_guardrail",
    "scope_deregister_subscriber",
    "scope_deregister_tool_conditional_execution_guardrail",
    "scope_deregister_tool_execution_intercept",
    "scope_deregister_tool_request_intercept",
    "scope_deregister_tool_sanitize_request_guardrail",
    "scope_deregister_tool_sanitize_response_guardrail",
    "scope_register_event_metadata_injector",
    "scope_register_llm_conditional_execution_guardrail",
    "scope_register_llm_execution_intercept",
    "scope_register_llm_request_intercept",
    "scope_register_llm_sanitize_request_guardrail",
    "scope_register_llm_sanitize_response_guardrail",
    "scope_register_llm_stream_execution_intercept",
    "scope_register_mark_sanitize_guardrail",
    "scope_register_scope_sanitize_end_guardrail",
    "scope_register_scope_sanitize_start_guardrail",
    "scope_register_subscriber",
    "scope_register_tool_conditional_execution_guardrail",
    "scope_register_tool_execution_intercept",
    "scope_register_tool_request_intercept",
    "scope_register_tool_sanitize_request_guardrail",
    "scope_register_tool_sanitize_response_guardrail",
    "scope_stack_active",
    "set_latency_sensitivity",
    "set_thread_scope_stack",
    "subscriber_dispatcher_after_fork_child",
    "subscriber_dispatcher_after_fork_parent",
    "subscriber_dispatcher_before_fork",
    "sync_thread_scope_stack",
    "tool_call",
    "tool_call_end",
    "tool_call_execute",
    "tool_conditional_execution",
    "tool_request_intercepts",
    "validate",
    "validate_adaptive_config",
    "validate_exact",
]

_JsonPrimitive: TypeAlias = str | int | float | bool | None
_JsonValue: TypeAlias = _JsonPrimitive | list["_JsonValue"] | dict[str, "_JsonValue"]
_JsonObject: TypeAlias = dict[str, _JsonValue]
_Json: TypeAlias = _JsonValue
_MessageContent: TypeAlias = str | Sequence[Mapping[str, _JsonValue]]
_TToolResult = TypeVar("_TToolResult")

@final
class ExecutionOptions:
    """Choose which stages run for one call. All stages run by default."""

    def __new__(
        cls, *, conditional_execution: bool = True, request_intercepts: bool = True, execution_intercepts: bool = True
    ) -> Self: ...
    @property
    def conditional_execution(self) -> bool: ...
    @property
    def request_intercepts(self) -> bool: ...
    @property
    def execution_intercepts(self) -> bool: ...

class _RuntimeRegistrationOwner(TypedDict):
    kind: str
    plugin_kind: str | None
    component_ordinal: int | None

class _RuntimeRegistrationIdentity(TypedDict):
    kind: str
    local_name: str
    effective_name: str
    owner: _RuntimeRegistrationOwner

def register_conditional_middleware_guardrail(
    name: str,
    kinds: set[str],
    registration_name: str,
    guardrail: Callable[[set[str], str], str | None],
) -> None:
    """Register a global runtime-registration eligibility gate."""
    ...

def deregister_conditional_middleware_guardrail(name: str) -> bool:
    """Remove a global runtime-registration eligibility gate."""
    ...

def list_runtime_registrations(kinds: set[str] | None = None) -> list[_RuntimeRegistrationIdentity]:
    """List global gateable runtime registrations."""
    ...

def _shutdown_default_logging() -> None: ...
def log(level: str, message: str, target: str = "", fields: _JsonObject | None = None) -> None: ...
def _collect_resource_metrics() -> Awaitable[_JsonObject]: ...

class _EventSanitizeFields(TypedDict):
    data: _Json | None
    category_profile: _JsonObject | None
    metadata: _Json | None

class _DataSchema(TypedDict):
    name: str
    version: str

_ToolSanitizeGuardrail: TypeAlias = Callable[[str, _Json], _Json | Awaitable[_Json]]
_ToolConditionalExecutionGuardrail: TypeAlias = Callable[[str, _Json], Optional[str] | Awaitable[Optional[str]]]
_LlmSanitizeRequestGuardrail: TypeAlias = Callable[
    ["LLMRequest", "LlmSanitizeRequestContext"],
    Optional["LLMRequest"] | Awaitable[Optional["LLMRequest"]],
]
_LlmSanitizeResponseGuardrail: TypeAlias = Callable[
    [_Json, "LlmSanitizeResponseContext"],
    Optional[_Json] | Awaitable[Optional[_Json]],
]
_EventSanitizeGuardrail: TypeAlias = Callable[
    [ScopeEvent | MarkEvent, _EventSanitizeFields],
    _EventSanitizeFields | Awaitable[_EventSanitizeFields],
]
_EventMetadataScalar: TypeAlias = str | int | float | bool
_EventMetadataValue: TypeAlias = _EventMetadataScalar | list[str] | list[int] | list[float] | list[bool]
_EventMetadata: TypeAlias = dict[str, _EventMetadataValue]
_EventMetadataInjector: TypeAlias = Callable[
    [ScopeEvent | MarkEvent],
    _EventMetadata | Awaitable[_EventMetadata],
]
_LlmConditionalExecutionGuardrail: TypeAlias = Callable[["LLMRequest"], Optional[str] | Awaitable[Optional[str]]]
_ToolRequestIntercept: TypeAlias = Callable[[str, _Json], _Json | Awaitable[_Json]]
_ToolExecutionIntercept: TypeAlias = Callable[
    ["ToolExecutionContext", Callable[[_Json], Awaitable["ToolExecutionResult[_Json]"]]],
    "ToolExecutionInterceptOutcome | Awaitable[ToolExecutionInterceptOutcome]",
]
_LlmRequestIntercept: TypeAlias = Callable[
    [str, "LLMRequest", "AnnotatedLLMRequest | None"],
    "LLMRequestInterceptOutcome | Awaitable[LLMRequestInterceptOutcome]",
]
_LlmExecutionIntercept: TypeAlias = Callable[
    [str, "LLMRequest", "LlmExecutionContext", Callable[["LLMRequest"], Awaitable[_Json]]],
    _Json | Awaitable[_Json],
]
_LlmStreamExecutionIntercept: TypeAlias = Callable[
    [
        str,
        "LLMRequest",
        "LlmExecutionContext",
        Callable[["LLMRequest"], Awaitable[AsyncIterator[_Json]]],
    ],
    AsyncIterator[_Json] | Awaitable[AsyncIterator[_Json]],
]

@final
class LlmCodecIdentity:
    """Structured identity of the active managed LLM codec."""

    @property
    def kind(self) -> Literal["none", "builtin", "runtime", "opaque"]: ...
    @property
    def id(self) -> str | None: ...

@final
class LlmSanitizeRequestContext:
    """Request codec context shared by sanitizer and execution callbacks."""

    @property
    def codec(self) -> LlmCodecIdentity: ...
    def resolve_codec(self) -> LlmSanitizeRequestCodec | None: ...

@final
class LlmSanitizeResponseContext:
    """Response codec context shared by sanitizer and execution callbacks."""

    @property
    def codec(self) -> LlmCodecIdentity: ...
    def resolve_codec(self) -> LlmSanitizeResponseCodec | None: ...

LlmRequestContext: TypeAlias = LlmSanitizeRequestContext
LlmResponseContext: TypeAlias = LlmSanitizeResponseContext

class _LlmApplicationExecutionContext(TypedDict, total=False):
    data: dict[str, _Json]

@final
class LlmExecutionContext:
    """Codec access and application data for one managed LLM call."""

    @property
    def request_codec(self) -> LlmRequestContext: ...
    @property
    def response_codec(self) -> LlmResponseContext | None: ...
    @property
    def execution_context(self) -> _LlmApplicationExecutionContext | None: ...

@final
class LlmSanitizeRequestCodec:
    def decode(self, request: LLMRequest) -> AnnotatedLLMRequest: ...
    def encode(self, annotated: AnnotatedLLMRequest, original: LLMRequest) -> LLMRequest: ...

@final
class LlmSanitizeResponseCodec:
    def decode_response(self, response: _Json) -> AnnotatedLLMResponse: ...

@final
class ScopeAttributes:
    """Bitflags describing scope properties.

    Summary:
        Compact flag container attached to scope handles and scope events.

    Description:
        ``ScopeAttributes`` values can be created from a raw integer bitmask and
        combined with ``|`` or intersected with ``&``. The native runtime uses
        these flags to record semantic execution properties on scopes.

    Flag constants:
        ``PARALLEL`` indicates child work may execute in parallel.
        ``RELOCATABLE`` indicates work may move to another execution context.

    Exceptional flow:
        Construction or bit operations may raise native type errors when values
        cannot be converted to the expected bitmask representation.
    """

    PARALLEL: int
    RELOCATABLE: int

    def __new__(cls, value: int = 0) -> Self:
        """Create a scope-attribute bitmask.

        Args:
            value: Raw integer bitmask. Defaults to no flags.
        """
        ...
    @property
    def is_parallel(self) -> bool:
        """Return whether the ``PARALLEL`` flag is set."""
        ...
    @property
    def is_relocatable(self) -> bool:
        """Return whether the ``RELOCATABLE`` flag is set."""
        ...
    @property
    def value(self) -> int:
        """Return the raw integer bitmask."""
        ...
    def __or__(self, other: ScopeAttributes, /) -> ScopeAttributes:
        """Return the union of two scope-attribute bitmasks."""
        ...
    def __ror__(self, other: ScopeAttributes, /) -> ScopeAttributes: ...
    def __and__(self, other: ScopeAttributes, /) -> ScopeAttributes:
        """Return the intersection of two scope-attribute bitmasks."""
        ...
    def __rand__(self, other: ScopeAttributes, /) -> ScopeAttributes: ...

@final
class ToolAttributes:
    """Bitflags describing tool call properties.

    Summary:
        Compact flag container attached to tool handles and tool events.

    Description:
        ``ToolAttributes`` records semantic properties of a tool call. Values
        can be created from raw integer bitmasks and combined with bit
        operators.

    Flag constants:
        ``REMOTE`` indicates that the tool call is remote.
    """

    REMOTE: int

    def __new__(cls, value: int = 0) -> Self:
        """Create a tool-attribute bitmask.

        Args:
            value: Raw integer bitmask. Defaults to no flags.
        """
        ...
    @property
    def is_remote(self) -> bool:
        """Return whether the ``REMOTE`` flag is set."""
        ...
    @property
    def value(self) -> int:
        """Return the raw integer bitmask."""
        ...
    def __or__(self, other: ToolAttributes, /) -> ToolAttributes:
        """Return the union of two tool-attribute bitmasks."""
        ...
    def __ror__(self, other: ToolAttributes, /) -> ToolAttributes: ...
    def __and__(self, other: ToolAttributes, /) -> ToolAttributes:
        """Return the intersection of two tool-attribute bitmasks."""
        ...
    def __rand__(self, other: ToolAttributes, /) -> ToolAttributes: ...

@final
class LLMAttributes:
    """Bitflags describing LLM call properties.

    Summary:
        Compact flag container attached to LLM handles and LLM events.

    Description:
        ``LLMAttributes`` records semantic properties of an LLM call. Values can
        be created from raw integer bitmasks and combined with bit operators.

    Flag constants:
        ``STATEFUL`` indicates that the LLM call uses stateful context.
        ``STREAMING`` indicates that the LLM call returns a stream.
    """

    STATEFUL: int
    STREAMING: int

    def __new__(cls, value: int = 0) -> Self:
        """Create an LLM-attribute bitmask.

        Args:
            value: Raw integer bitmask. Defaults to no flags.
        """
        ...
    @property
    def is_stateful(self) -> bool:
        """Return whether the ``STATEFUL`` flag is set."""
        ...
    @property
    def is_streaming(self) -> bool:
        """Return whether the ``STREAMING`` flag is set."""
        ...
    @property
    def value(self) -> int:
        """Return the raw integer bitmask."""
        ...
    def __or__(self, other: LLMAttributes, /) -> LLMAttributes:
        """Return the union of two LLM-attribute bitmasks."""
        ...
    def __ror__(self, other: LLMAttributes, /) -> LLMAttributes: ...
    def __and__(self, other: LLMAttributes, /) -> LLMAttributes:
        """Return the intersection of two LLM-attribute bitmasks."""
        ...
    def __rand__(self, other: LLMAttributes, /) -> LLMAttributes: ...

@final
class ScopeType:
    """Enum identifying the kind of execution scope.

    Summary:
        Native scope category used when creating scopes.

    Description:
        The selected ``ScopeType`` is recorded on handles and emitted events so
        subscribers can distinguish agents, tools, LLM calls, guardrails, and
        other semantic units of work.
    """

    Agent: ScopeType
    """Autonomous agent scope."""
    Function: ScopeType
    """Generic function-call scope."""
    Tool: ScopeType
    """Tool invocation scope."""
    Llm: ScopeType
    """LLM call scope."""
    Retriever: ScopeType
    """Retriever or RAG lookup scope."""
    Embedder: ScopeType
    """Embedding model scope."""
    Reranker: ScopeType
    """Reranking model scope."""
    Guardrail: ScopeType
    """Guardrail evaluation scope."""
    Evaluator: ScopeType
    """Evaluator or judge scope."""
    Custom: ScopeType
    """User-defined scope type."""
    Unknown: ScopeType
    """Unknown or unspecified scope type."""

@final
class LogSeverity:
    """Typed severity attached to marks exported as OpenTelemetry logs."""

    Trace: ClassVar[LogSeverity]
    Debug: ClassVar[LogSeverity]
    Info: ClassVar[LogSeverity]
    Warn: ClassVar[LogSeverity]
    Error: ClassVar[LogSeverity]

@final
class MetricKind:
    """OpenTelemetry instrument kind recorded by a metric measurement."""

    Counter: ClassVar[MetricKind]
    UpDownCounter: ClassVar[MetricKind]
    Gauge: ClassVar[MetricKind]
    Histogram: ClassVar[MetricKind]

@final
class MetricValueType:
    """Explicit numeric representation used by a metric measurement."""

    U64: ClassVar[MetricValueType]
    I64: ClassVar[MetricValueType]
    F64: ClassVar[MetricValueType]

@final
class MetricMeasurement:
    """One typed recording operation emitted by ``scope.metric``."""

    def __new__(
        cls,
        name: str,
        kind: MetricKind,
        value_type: MetricValueType,
        value: int | float,
        unit: str | None = None,
        description: str | None = None,
        attributes: Mapping[str, _JsonValue] | None = None,
        boundaries: Sequence[float] | None = None,
    ) -> Self: ...
    @property
    def name(self) -> str: ...
    @property
    def kind(self) -> MetricKind: ...
    @property
    def value_type(self) -> MetricValueType: ...
    @property
    def value(self) -> int | float: ...
    @property
    def unit(self) -> str | None: ...
    @property
    def description(self) -> str | None: ...
    @property
    def attributes(self) -> _JsonObject | None: ...
    @property
    def boundaries(self) -> list[float] | None: ...

@final
class ScopeHandle:
    """An active execution scope in the scope stack.

    Summary:
        Immutable native handle returned by scope creation APIs.

    Description:
        A ``ScopeHandle`` identifies one pushed scope. Pass it back to
        ``pop_scope`` or wrapper APIs to close the scope, attach child work, or
        register scope-local middleware.

    Exceptional flow:
        Accessing properties may propagate native errors if the handle has been
        invalidated by the runtime.
    """

    @property
    def uuid(self) -> str:
        """Return the globally unique scope identifier."""
        ...
    @property
    def name(self) -> str:
        """Return the human-readable scope name."""
        ...
    @property
    def scope_type(self) -> ScopeType:
        """Return the semantic scope type."""
        ...
    @property
    def attributes(self) -> ScopeAttributes:
        """Return the scope attribute bitmask."""
        ...
    @property
    def parent_uuid(self) -> Optional[str]:
        """Return the parent scope UUID, or ``None`` for a root scope."""
        ...
    @property
    def data(self) -> Optional[_Json]:
        """Return application data captured on the scope, if any."""
        ...
    @property
    def metadata(self) -> Optional[_Json]:
        """Return metadata captured on the scope, if any."""
        ...

@final
class ToolHandle:
    """An active tool call.

    Summary:
        Native handle returned by manual tool-call start APIs.

    Description:
        Pass this handle to ``tool_call_end`` or wrapper APIs to close the tool
        lifecycle span and emit the corresponding end event.
    """

    @property
    def uuid(self) -> str:
        """Return the globally unique tool-call identifier."""
        ...
    @property
    def name(self) -> str:
        """Return the tool name."""
        ...
    @property
    def attributes(self) -> ToolAttributes:
        """Return the tool attribute bitmask."""
        ...
    @property
    def parent_uuid(self) -> Optional[str]:
        """Return the parent scope UUID, if any."""
        ...
    @property
    def data(self) -> Optional[_Json]:
        """Return application data captured on the tool call, if any."""
        ...
    @property
    def metadata(self) -> Optional[_Json]:
        """Return metadata captured on the tool call, if any."""
        ...

@final
class LLMHandle:
    """An active LLM call.

    Summary:
        Native handle returned by manual LLM-call start APIs.

    Description:
        Pass this handle to ``llm_call_end`` or wrapper APIs to close the LLM
        lifecycle span and emit the corresponding end event.
    """

    @property
    def uuid(self) -> str:
        """Return the globally unique LLM-call identifier."""
        ...
    @property
    def name(self) -> str:
        """Return the LLM provider or logical call name."""
        ...
    @property
    def attributes(self) -> LLMAttributes:
        """Return the LLM attribute bitmask."""
        ...
    @property
    def parent_uuid(self) -> Optional[str]:
        """Return the parent scope UUID, if any."""
        ...
    @property
    def data(self) -> Optional[_Json]:
        """Return application data captured on the LLM call, if any."""
        ...
    @property
    def metadata(self) -> Optional[_Json]:
        """Return metadata captured on the LLM call, if any."""
        ...

@final
class LLMRequest:
    """An LLM request carrying headers and a content payload.

    Summary:
        Provider request object passed through LLM middleware.

    Description:
        ``headers`` stores provider or transport metadata. ``content`` stores
        a JSON-compatible request body: an object, array, string, number,
        boolean, or null. Request intercepts and codecs consume this object
        to normalize, rewrite, and execute LLM calls. Provider codecs validate
        their own payload shapes and required fields.
    """

    def __new__(cls, headers: Mapping[str, _JsonValue], content: _Json) -> Self:
        """Create an LLM request.

        Args:
            headers: Header-like metadata mapping.
            content: Any JSON-compatible request payload. Provider codecs may
                require an object with specific fields.

        Exceptional flow:
            Raises native conversion errors for invalid headers or content
            that is not JSON-compatible.
        """
        ...
    @property
    def headers(self) -> _JsonObject:
        """Return the request headers as a JSON object."""
        ...
    @property
    def content(self) -> _Json:
        """Return the request content as a JSON-compatible value."""
        ...

@final
class PendingMarkSpec:
    """A runtime-owned mark specification returned by lifecycle middleware."""
    def __new__(
        cls,
        name: str,
        category: Optional[str] = None,
        category_profile: Optional[_Json] = None,
        data: Optional[_Json] = None,
        metadata: Optional[_Json] = None,
        data_schema: Optional[_DataSchema] = None,
        severity: Optional[LogSeverity] = None,
    ) -> Self: ...
    @property
    def name(self) -> str: ...
    @property
    def category(self) -> Optional[str]: ...
    @property
    def category_profile(self) -> Optional[_Json]: ...
    @property
    def data(self) -> Optional[_Json]: ...
    @property
    def data_schema(self) -> Optional[_DataSchema]: ...
    @property
    def metadata(self) -> Optional[_Json]: ...
    @property
    def severity(self) -> Optional[LogSeverity]: ...

@final
class LLMRequestInterceptOutcome:
    """Canonical result returned by an LLM request intercept."""
    def __new__(
        cls,
        request: LLMRequest,
        annotated_request: Optional[AnnotatedLLMRequest] = None,
        pending_marks: list[PendingMarkSpec] = ...,
        optimization_contributions: Optional[Sequence[Mapping[str, _JsonValue]]] = None,
    ) -> Self: ...
    @property
    def request(self) -> LLMRequest: ...
    @property
    def annotated_request(self) -> Optional[AnnotatedLLMRequest]: ...
    @property
    def pending_marks(self) -> list[PendingMarkSpec]: ...
    @property
    def optimization_contributions(self) -> list[_JsonObject]:
        """Return ordered plugin-neutral optimization contribution objects."""
        ...

@final
class ToolExecutionResult(Generic[_TToolResult]):
    """Canonical application-visible result of tool execution.

    ``result`` is owned by the application. ``annotation`` is an optional opaque
    adjacent metadata value that Relay transports without interpretation.
    """
    def __new__(cls, result: _TToolResult, annotation: _Json | None = None) -> Self: ...
    @property
    def result(self) -> _TToolResult: ...
    @property
    def annotation(self) -> _Json | None: ...
    def __class_getitem__(cls, key: object) -> GenericAlias: ...

@final
class ToolExecutionContext:
    """Per-call context delivered to a tool execution intercept.

    ``tool_call_id`` is the provider-issued correlation identifier recorded on
    the managed tool call, or ``None`` when the call did not record one. It
    lets an intercept that completes execution without invoking the remaining
    chain associate its result with the originating tool call.
    """
    @property
    def tool_name(self) -> str: ...
    @property
    def args(self) -> _Json: ...
    @property
    def tool_call_id(self) -> str | None: ...
    @property
    def execution_context(self) -> ApplicationExecutionContext | None:
        """A defensive copy of the host-supplied invocation object; not metadata or authority."""
        ...

@final
class ToolExecutionInterceptOutcome:
    """Canonical result returned by a tool execution intercept.

    ``result`` and ``annotation`` are passed to the remaining middleware and application.
    ``pending_marks`` are Relay-owned lifecycle metadata emitted after the
    tool-end event and are not included in the application-visible result.
    """
    def __new__(
        cls,
        result: _Json,
        pending_marks: list[PendingMarkSpec] = ...,
        *,
        annotation: _Json | None = None,
    ) -> Self: ...
    @property
    def result(self) -> _Json: ...
    @property
    def annotation(self) -> _Json | None: ...
    @property
    def pending_marks(self) -> list[PendingMarkSpec]: ...

@final
class MessageView:
    """Read-only snapshot; entries retain selected Rust content independently of annotations."""

    @staticmethod
    def from_message(message: Mapping[str, _JsonValue]) -> MessageView:
        """Snapshot one normalized history item, including its role and tool semantics."""
        ...
    @staticmethod
    def from_content(content: str | Sequence[_JsonValue]) -> MessageView:
        """Snapshot standalone normalized content, including instructions."""
        ...
    def parts(self) -> ContentIterator:
        """Iterate typed entries backed by shared snapshot storage."""
        ...
    def text_parts(self) -> Iterator[str]:
        """Iterate Python-owned text/refusal strings using shared extraction rules."""
        ...
    def text(self) -> str | None:
        """Join eligible text with newlines; preserve empty strings and whitespace."""
        ...

@final
class _TextIterator(Iterator[str]):
    def __iter__(self) -> _TextIterator: ...
    def __next__(self) -> str: ...

@final
class ContentIterator(Iterator[ContentEntry]):
    """Single-pass typed iterator retaining its snapshot."""

    def __iter__(self) -> ContentIterator:
        """Return this iterator."""
        ...
    def __next__(self) -> ContentEntry:
        """Return the next typed entry, or raise StopIteration."""
        ...

@final
class ContentLocation:
    """Read-only location in a normalized snapshot, not an editing handle."""

    @property
    def root(self) -> Literal["request_message", "message", "response", "content"]:
        """Return the normalized source category."""
        ...
    @property
    def message_index(self) -> int | None:
        """Return the original request history index, when selected from a request."""
        ...
    @property
    def field(
        self,
    ) -> Literal[
        "content",
        "message",
        "tool_calls",
        "tool_call_item",
        "output",
        "value",
        "native_content",
        "native_refusal",
        "native_tool_calls",
    ]:
        """Return the normalized field containing this entry."""
        ...
    @property
    def index(self) -> int | None:
        """Return the content/tool-call array index, or None for a scalar."""
        ...

@final
class ContentEntry:
    """Typed read-only entry sharing its snapshot; returned Python values are independent."""

    @property
    def kind(
        self,
    ) -> Literal[
        "text",
        "refusal",
        "tool_call",
        "tool_result",
        "image_url",
        "image",
        "audio",
        "file",
        "provider_native",
        "unknown",
    ]:
        """Return the content discriminator."""
        ...
    @property
    def location(self) -> ContentLocation:
        """Return the normalized source location."""
        ...
    @property
    def text(self) -> str | None:
        """Return explicit text/refusal content; None for other kinds."""
        ...
    @property
    def tool_call(self) -> ToolCallView | None:
        """Return a typed invocation when kind is tool_call."""
        ...
    @property
    def tool_result(self) -> ToolResultView | None:
        """Return a typed result when kind is tool_result."""
        ...
    @property
    def value(self) -> _JsonValue:
        """Materialize an independent media/native Python value; None for text/tools."""
        ...
    @property
    def provider(self) -> str | None:
        """Return the owning provider for native content."""
        ...
    @property
    def native_kind(self) -> str | None:
        """Return the provider-native discriminator."""
        ...

@final
class ToolCallView:
    """Read-only tool invocation backed by shared snapshot storage."""

    @property
    def id(self) -> str | None:
        """Return the item/tool-call identifier."""
        ...
    @property
    def call_id(self) -> str | None:
        """Return the separate correlation identifier."""
        ...
    @property
    def name(self) -> str:
        """Return the tool/function name."""
        ...
    @property
    def arguments(self) -> PayloadView:
        """Return arguments without parsing strings or rendering JSON."""
        ...

@final
class ToolResultView:
    """Read-only tool result whose payload is excluded from default text."""

    @property
    def id(self) -> str | None:
        """Return the item identifier."""
        ...
    @property
    def call_id(self) -> str | None:
        """Return the corresponding tool-call identifier."""
        ...
    @property
    def name(self) -> str | None:
        """Return the legacy function-result name, if supplied."""
        ...
    @property
    def is_error(self) -> bool | None:
        """Return the explicit failure flag, if supplied."""
        ...
    @property
    def payload(self) -> PayloadView:
        """Return the complete result payload without recursive text extraction."""
        ...

@final
class PayloadView:
    """Original tool payload representation backed by shared snapshot storage."""

    @property
    def kind(self) -> Literal["null", "string", "json", "content"]:
        """Return the normalized representation; JSON strings remain json."""
        ...
    @property
    def value(self) -> _JsonValue:
        """Materialize an independent Python value without parsing/rendering strings."""
        ...

@final
class AnnotatedLLMRequest:
    """Structured view of an LLM request produced by a codec.

    Summary:
        Provider-neutral request view for annotated LLM middleware.

    Description:
        Codecs decode provider-specific request bodies into this normalized
        shape so request intercepts can operate on messages, model name,
        parameters, tools, and extra provider fields.
    """

    def __new__(
        cls,
        messages: Sequence[Mapping[str, _JsonValue]],
        *,
        instructions: Optional[_MessageContent] = None,
        model: Optional[str] = None,
        params: Optional[Mapping[str, _JsonValue]] = None,
        tools: Optional[Sequence[Mapping[str, _JsonValue]]] = None,
        tool_choice: Optional[str | Mapping[str, _JsonValue]] = None,
        api_specific: Optional[Mapping[str, _JsonValue]] = None,
        extra: Optional[Mapping[str, _JsonValue]] = None,
    ) -> Self:
        """Create a normalized LLM request view.

        Args:
            messages: Provider-normalized message objects.
            instructions: Optional provider-level instructions.
            model: Optional model name.
            params: Optional provider parameters.
            tools: Optional tool declarations.
            tool_choice: Optional tool-selection directive.
            api_specific: Optional tagged provider-specific request fields.
            extra: Optional unknown future top-level fields.

        Exceptional flow:
            Raises conversion errors when JSON-like inputs cannot be converted
            to the native normalized representation.
        """
        ...
    @property
    def messages(self) -> list[_JsonObject]:
        """Return normalized message objects."""
        ...
    @messages.setter
    def messages(self, value: Sequence[Mapping[str, _JsonValue]]) -> None:
        """Replace normalized message objects."""
        ...
    @property
    def instructions(self) -> Optional[_MessageContent]:
        """Return provider-level instructions, if present."""
        ...
    @instructions.setter
    def instructions(self, value: Optional[_MessageContent]) -> None:
        """Set or clear provider-level instructions."""
        ...
    @property
    def model(self) -> Optional[str]:
        """Return the normalized model name, if present."""
        ...
    @model.setter
    def model(self, value: Optional[str]) -> None:
        """Set or clear the normalized model name."""
        ...
    @property
    def params(self) -> Optional[_JsonObject]:
        """Return provider parameters, if present."""
        ...
    @params.setter
    def params(self, value: Optional[Mapping[str, _JsonValue]]) -> None:
        """Set or clear provider parameters."""
        ...
    @property
    def tools(self) -> Optional[list[_JsonObject]]:
        """Return normalized tool declarations, if present."""
        ...
    @tools.setter
    def tools(self, value: Optional[Sequence[Mapping[str, _JsonValue]]]) -> None:
        """Set or clear normalized tool declarations."""
        ...
    @property
    def tool_choice(self) -> Optional[str | _JsonObject]:
        """Return the normalized tool-choice directive, if present."""
        ...
    @tool_choice.setter
    def tool_choice(self, value: Optional[str | Mapping[str, _JsonValue]]) -> None:
        """Set or clear the normalized tool-choice directive."""
        ...
    @property
    def store(self) -> Optional[bool]:
        """Return the response storage setting, if present."""
        ...
    @store.setter
    def store(self, value: Optional[bool]) -> None:
        """Set or clear the response storage setting."""
        ...
    @property
    def previous_response_id(self) -> Optional[str]:
        """Return the previous response identifier, if present."""
        ...
    @previous_response_id.setter
    def previous_response_id(self, value: Optional[str]) -> None:
        """Set or clear the previous response identifier."""
        ...
    @property
    def truncation(self) -> _JsonValue:
        """Return the truncation setting, or None."""
        ...
    @truncation.setter
    def truncation(self, value: _JsonValue) -> None:
        """Set or clear the truncation setting."""
        ...
    @property
    def reasoning(self) -> _JsonValue:
        """Return reasoning settings, or None."""
        ...
    @reasoning.setter
    def reasoning(self, value: _JsonValue) -> None:
        """Set or clear reasoning settings."""
        ...
    @property
    def include(self) -> _JsonValue:
        """Return requested additional response fields, or None."""
        ...
    @include.setter
    def include(self, value: _JsonValue) -> None:
        """Set or clear requested additional response fields."""
        ...
    @property
    def user(self) -> Optional[str]:
        """Return the user identifier, if present."""
        ...
    @user.setter
    def user(self, value: Optional[str]) -> None:
        """Set or clear the user identifier."""
        ...
    @property
    def metadata(self) -> _JsonValue:
        """Return request metadata, or None."""
        ...
    @metadata.setter
    def metadata(self, value: _JsonValue) -> None:
        """Set or clear request metadata."""
        ...
    @property
    def service_tier(self) -> Optional[str]:
        """Return the service tier, if present."""
        ...
    @service_tier.setter
    def service_tier(self, value: Optional[str]) -> None:
        """Set or clear the service tier."""
        ...
    @property
    def parallel_tool_calls(self) -> Optional[bool]:
        """Return the parallel tool call setting, if present."""
        ...
    @parallel_tool_calls.setter
    def parallel_tool_calls(self, value: Optional[bool]) -> None:
        """Set or clear the parallel tool call setting."""
        ...
    @property
    def max_output_tokens(self) -> Optional[int]:
        """Return the maximum output token count, if present."""
        ...
    @max_output_tokens.setter
    def max_output_tokens(self, value: Optional[int]) -> None:
        """Set or clear the nonnegative maximum output token count."""
        ...
    @property
    def max_tool_calls(self) -> Optional[int]:
        """Return the maximum tool call count, if present."""
        ...
    @max_tool_calls.setter
    def max_tool_calls(self, value: Optional[int]) -> None:
        """Set or clear the nonnegative maximum tool call count."""
        ...
    @property
    def top_logprobs(self) -> Optional[int]:
        """Return the requested top log probability count, if present."""
        ...
    @top_logprobs.setter
    def top_logprobs(self, value: Optional[int]) -> None:
        """Set or clear the nonnegative top log probability count."""
        ...
    @property
    def stream(self) -> Optional[bool]:
        """Return the streaming setting, if present."""
        ...
    @stream.setter
    def stream(self, value: Optional[bool]) -> None:
        """Set or clear the streaming setting."""
        ...
    @property
    def api_specific(self) -> Optional[_JsonObject]:
        """Return tagged provider-specific request fields, if present."""
        ...
    @api_specific.setter
    def api_specific(self, value: Optional[Mapping[str, _JsonValue]]) -> None:
        """Set or clear tagged provider-specific request fields."""
        ...
    @property
    def extra(self) -> _JsonObject:
        """Return unknown future top-level request fields."""
        ...
    @extra.setter
    def extra(self, value: Mapping[str, _JsonValue]) -> None:
        """Replace unknown future top-level request fields."""
        ...
    def last_message(self) -> MessageView | None:
        """Snapshot exactly the final supplied request item, or None for empty history."""
        ...
    def message(self, index: int) -> MessageView:
        """Snapshot a history item by Python index; raise IndexError if out of bounds."""
        ...
    def instructions_view(self) -> MessageView | None:
        """Snapshot top-level instructions without searching history."""
        ...
    def system_prompt(self) -> Optional[str]:
        """Join text/refusals from instructions or the first system/developer item with newlines."""
        ...
    def last_user_message(self) -> Optional[str]:
        """Join text/refusals from the last user item; do not skip textless items."""
        ...
    def has_tool_calls(self) -> bool:
        """Return whether the normalized request includes tool declarations."""
        ...

@final
class AnnotatedLLMResponse:
    """Structured view of an LLM response produced by a response codec.

    Summary:
        Provider-neutral response view for LLM end-event annotations.

    Description:
        Response codecs decode provider responses into this normalized shape so
        subscribers can inspect model, text, tool-call, usage, and
        provider-specific fields consistently.
    """

    def __new__(
        cls,
        id: Optional[str] = None,
        model: Optional[str] = None,
        message: Optional[_JsonValue] = None,
        tool_calls: Optional[Sequence[Mapping[str, _JsonValue]]] = None,
        finish_reason: Optional[str | Mapping[str, _JsonValue]] = None,
        usage: Optional[Mapping[str, _JsonValue]] = None,
        api_specific: Optional[Mapping[str, _JsonValue]] = None,
        extra: Optional[Mapping[str, _JsonValue]] = None,
        reasoning_parts: Optional[Sequence[Mapping[str, str]]] = None,
    ) -> Self:
        """Create a normalized LLM response view.

        Args:
            id: Optional provider response identifier.
            model: Optional model that served the response.
            message: Optional normalized assistant response content.
            tool_calls: Optional normalized response tool-call payloads.
            finish_reason: Optional normalized finish reason.
            usage: Optional normalized usage accounting.
            api_specific: Optional API-specific response fields.
            extra: Optional additional response fields.

        Exceptional flow:
            Raises conversion errors when JSON-like inputs cannot be converted
            to the native normalized representation.
        """
        ...
    @property
    def reasoning_parts(self) -> list[dict[str, str]]: ...
    @property
    def id(self) -> Optional[str]:
        """Return the provider response identifier, if present."""
        ...
    @property
    def model(self) -> Optional[str]:
        """Return the provider model name, if present."""
        ...
    @property
    def message(self) -> Optional[_Json]:
        """Return the normalized primary message payload, if present."""
        ...
    @property
    def tool_calls(self) -> Optional[list[_JsonObject]]:
        """Return normalized tool-call payloads, if present."""
        ...
    @property
    def finish_reason(self) -> Optional[str]:
        """Return the provider finish reason, if present."""
        ...
    @property
    def usage(self) -> Optional[_JsonObject]:
        """Return normalized usage accounting, if present."""
        ...
    @property
    def optimization_summary(self) -> Optional[_JsonObject]:
        """Return Relay's close-time optimization accounting, if present."""
        ...
    @property
    def api_specific(self) -> Optional[_JsonObject]:
        """Return provider-specific response fields, if present."""
        ...
    @property
    def extra(self) -> _JsonObject:
        """Return additional normalized response fields."""
        ...
    def output(self) -> MessageView:
        """Snapshot current message and separate tool calls, including textless output."""
        ...
    def response_text(self) -> Optional[str]:
        """Join output text/refusals with newlines, excluding tool payloads."""
        ...
    def has_tool_calls(self) -> bool:
        """Return whether the response contains tool-call payloads."""
        ...

@final
class ScopeEvent:
    """ATOF scope lifecycle event emitted to subscribers.

    Summary:
        Event emitted when a scope, tool call, or LLM call starts or ends.

    Description:
        Scope events contain hierarchy identifiers, semantic category data,
        user payloads, metadata, and optional normalized LLM request/response
        annotations.
    """

    @property
    def kind(self) -> Literal["scope"]:
        """Return the discriminant value ``"scope"``."""
        ...
    @property
    def scope_category(self) -> Literal["start", "end"]:
        """Return whether this is a start or end lifecycle event."""
        ...
    @property
    def atof_version(self) -> str:
        """Return the ATOF schema version used for this event."""
        ...
    @property
    def parent_uuid(self) -> Optional[str]:
        """Return the parent event UUID, if present."""
        ...
    @property
    def uuid(self) -> str:
        """Return the event UUID."""
        ...
    @property
    def timestamp(self) -> str:
        """Return the event timestamp as an RFC 3339 string."""
        ...
    @property
    def name(self) -> str:
        """Return the event or scope name."""
        ...
    @property
    def data(self) -> Optional[_Json]:
        """Return application data attached to the event, if any."""
        ...
    @property
    def metadata(self) -> Optional[_Json]:
        """Return metadata attached to the event, if any."""
        ...
    @property
    def attributes(self) -> list[str]:
        """Return stringified semantic attributes attached to the event."""
        ...
    @property
    def category(self) -> str:
        """Return the semantic event category."""
        ...
    @property
    def category_profile(self) -> Optional[_JsonObject]:
        """Return category-specific profile data, if any."""
        ...
    @property
    def data_schema(self) -> Optional[_DataSchema]:
        """Return a schema descriptor for ``data``, if one is present."""
        ...
    @property
    def annotated_request(self) -> Optional[AnnotatedLLMRequest]:
        """Return the normalized LLM request annotation, if present."""
        ...
    @property
    def annotated_response(self) -> Optional[AnnotatedLLMResponse]:
        """Return the normalized LLM response annotation, if present."""
        ...
    def to_dict(self) -> _JsonObject:
        """Return this event as the canonical subscriber JSON dictionary."""
        ...
    def to_json(self) -> str:
        """Return this event as canonical subscriber JSON."""
        ...

@final
class MarkEvent:
    """ATOF point-in-time mark event emitted to subscribers.

    Summary:
        Event emitted for standalone marks and guardrail rejections.

    Description:
        Mark events record a named point in time under the current scope
        hierarchy. They do not have a start/end lifecycle pair.
    """

    @property
    def kind(self) -> Literal["mark"]:
        """Return the discriminant value ``"mark"``."""
        ...
    @property
    def atof_version(self) -> str:
        """Return the ATOF schema version used for this event."""
        ...
    @property
    def parent_uuid(self) -> Optional[str]:
        """Return the parent event UUID, if present."""
        ...
    @property
    def uuid(self) -> str:
        """Return the event UUID."""
        ...
    @property
    def timestamp(self) -> str:
        """Return the event timestamp as an RFC 3339 string."""
        ...
    @property
    def name(self) -> str:
        """Return the mark event name."""
        ...
    @property
    def data(self) -> Optional[_Json]:
        """Return application data attached to the event, if any."""
        ...
    @property
    def metadata(self) -> Optional[_Json]:
        """Return metadata attached to the event, if any."""
        ...
    @property
    def severity(self) -> Optional[LogSeverity]:
        """Return the typed log severity, if one is present."""
        ...
    @property
    def category(self) -> Optional[str]:
        """Return the semantic mark category, if present."""
        ...
    @property
    def category_profile(self) -> Optional[_JsonObject]:
        """Return category-specific profile data, if any."""
        ...
    @property
    def data_schema(self) -> Optional[_DataSchema]:
        """Return a schema descriptor for ``data``, if one is present."""
        ...
    def to_dict(self) -> _JsonObject:
        """Return this event as the canonical subscriber JSON dictionary."""
        ...
    def to_json(self) -> str:
        """Return this event as canonical subscriber JSON."""
        ...

@final
class AtifExporter:
    """ATIF trajectory exporter that collects events and exports trajectories.

    Summary:
        Subscriber implementation that accumulates lifecycle events.

    Description:
        Register the exporter under a subscriber name, run application code, and
        export the collected event set as an ATIF trajectory dictionary or JSON
        string.
    """

    def __new__(
        cls,
        session_id: str,
        agent_name: str,
        agent_version: str,
        *,
        model_name: Optional[str] = None,
        tool_definitions: Optional[list[_JsonObject]] = None,
        extra: Optional[_Json] = None,
    ) -> Self:
        """Create an ATIF exporter.

        Args:
            session_id: Stable session identifier for exported trajectories.
            agent_name: Human-readable agent name.
            agent_version: Agent version string.
            model_name: Optional primary model name.
            tool_definitions: Optional tool schema objects.
            extra: Optional additional JSON-compatible trajectory metadata.
        """
        ...
    def register(self, name: str) -> None:
        """Register this exporter as a global event subscriber."""
        ...
    def deregister(self, name: str) -> bool:
        """Deregister this exporter and return whether a subscriber was removed."""
        ...
    def export(self) -> _JsonObject:
        """Return collected events as an ATIF trajectory object."""
        ...
    def export_json(self) -> str:
        """Return collected events as an ATIF trajectory JSON string."""
        ...
    def clear(self) -> None:
        """Clear collected events without changing subscriber registration."""
        ...

@final
class AtofExporterMode:
    """File write mode for ``AtofExporter``."""

    Append: ClassVar[AtofExporterMode]
    Overwrite: ClassVar[AtofExporterMode]

@final
class AtofStreamSinkConfig:
    """One stream sink for raw ATOF events."""

    url: str
    transport: str
    headers: dict[str, str]
    header_env: dict[str, str]
    timeout_millis: int
    field_name_policy: str
    allow_insecure: bool
    """Allow ``http://`` or ``ws://`` to any host; events and configured headers travel unencrypted."""

    def __new__(
        cls,
        url: str,
        *,
        transport: str = "http_post",
        headers: dict[str, str] | None = None,
        header_env: dict[str, str] | None = None,
        timeout_millis: int = 3000,
        field_name_policy: str = "preserve",
        allow_insecure: bool = False,
    ) -> Self:
        """Create an ATOF stream sink config.

        ``headers=None`` is converted to an empty dict; the instance field is
        always non-optional.
        """

@final
class AtofExporterConfig:
    """One tagged sink configuration for the manual ATOF exporter."""

    sink_type: str
    output_directory: str
    mode: AtofExporterMode
    filename: str
    url: str
    transport: str
    headers: dict[str, str]
    header_env: dict[str, str]
    timeout_millis: int
    field_name_policy: str
    allow_insecure: bool

    def __new__(cls) -> Self:
        """Create an ATOF exporter config with native defaults."""
        ...

@final
class AtofExporter:
    """Single-sink exporter that writes or streams raw ATOF events."""

    def __new__(cls, config: AtofExporterConfig) -> Self:
        """Create an ATOF JSONL exporter from config."""
        ...
    @property
    def path(self) -> str | None:
        """Return the JSONL output path, or ``None`` for a stream sink."""
        ...
    def register(self, name: str) -> None:
        """Register the exporter under ``name``."""
        ...
    def deregister(self, name: str) -> bool:
        """Deregister ``name`` and return whether it existed."""
        ...
    def force_flush(self) -> None:
        """Flush the exporter.

        Outside subscriber and middleware callbacks, wait for queued
        subscriber delivery, then flush the file sink or ask the stream sink
        to drain up to its timeout. A stream timeout is logged and does not by
        itself return an error.
        """
        ...
    def shutdown(self) -> None:
        """Flush the exporter and shut it down.

        Outside subscriber and middleware callbacks, wait for queued
        subscriber delivery, then flush the file sink or ask the stream sink
        to drain and close up to its timeout. A stream timeout is logged and
        does not by itself return an error.
        """
        ...
    def runtime_diagnostics(self) -> ExporterRuntimeDiagnostics:
        """Return delivery diagnostics recorded by a stream sink."""
        ...

@final
class ScopeStack:
    """An isolated scope stack for per-request or per-task isolation.

    Summary:
        Native stack object containing active scope hierarchy state.

    Description:
        Scope stacks are installed into Python context variables or native
        thread-local storage so nested scope, tool, and LLM events share the
        correct hierarchy.
    """

    def __repr__(self) -> str:
        """Return a debug representation of the native scope stack."""
        ...

@final
class LlmStream:
    """An async iterator of JSON chunks from a streaming LLM response.

    Summary:
        Native stream returned by managed streaming LLM execution.

    Description:
        Await managed streaming execution to obtain this object, then use
        ``async for`` to receive post-intercept JSON chunks. Await ``aclose()``
        when stopping iteration early to release native stream resources.
    """

    def __aiter__(self) -> AsyncIterator[_Json]:
        """Return the async iterator for stream chunks."""
        ...
    async def __anext__(self) -> _Json:
        """Return the next JSON chunk or raise ``StopAsyncIteration``."""
        ...
    async def aclose(self) -> None:
        """Cancel the producer and release native stream resources.

        When awaited, this method raises an exception if producer cleanup or
        finalization fails.
        """
        ...

@final
class OpenTelemetryTlsConfig:
    """Paths to PEM certificate and private key files for one OTLP endpoint."""

    certificate: str | None
    client_certificate: str | None
    private_key: str | None
    def __new__(
        cls, certificate: str | None = None, client_certificate: str | None = None, private_key: str | None = None
    ) -> Self: ...

@final
class OpenTelemetryConfig:
    """Mutable configuration for ``OpenTelemetrySubscriber``.

    Summary:
        Native OpenTelemetry exporter configuration object.

    Description:
        Configure transport, endpoint, service identity, exporter timeout,
        headers, and resource attributes before constructing a subscriber.
    """

    transport: str
    type: Literal["full", "gen_ai", "openinference"]
    endpoint: str
    tls: OpenTelemetryTlsConfig | None
    service_name: str
    service_namespace: Optional[str]
    service_version: Optional[str]
    instrumentation_scope: str
    timeout_millis: int
    completed_span_context_ttl_millis: int
    mark_projection: Literal["inherit", "event", "tool"]
    mark_exclude_names: list[str]
    promote_metadata_prefixes: list[str]
    promote_resource_metadata_prefixes: list[str]

    def __new__(
        cls,
        otel_type: Literal["full", "gen_ai", "openinference"],
        endpoint: str,
    ) -> Self:
        """Create a typed OpenTelemetry config for the required endpoint."""
        ...
    @property
    def headers(self) -> dict[str, str]:
        """Return additional exporter headers."""
        ...
    @headers.setter
    def headers(self, value: dict[str, str]) -> None:
        """Replace additional exporter headers."""
        ...
    @property
    def header_env(self) -> dict[str, str]:
        """Return header names mapped to environment variable names."""
        ...
    @header_env.setter
    def header_env(self, value: dict[str, str]) -> None:
        """Replace environment-backed exporter header references."""
        ...
    allow_insecure: bool
    """Allow plain HTTP to any host; spans and configured headers travel unencrypted."""
    @property
    def resource_attributes(self) -> dict[str, str]:
        """Return additional OpenTelemetry resource attributes."""
        ...
    @resource_attributes.setter
    def resource_attributes(self, value: dict[str, str]) -> None:
        """Replace additional OpenTelemetry resource attributes."""
        ...
    @property
    def attribute_mappings(self) -> list[dict[str, str]]:
        """Return configured full/OpenInference attribute aliases."""
        ...
    @attribute_mappings.setter
    def attribute_mappings(self, value: list[dict[str, str]]) -> None:
        """Replace configured full/OpenInference attribute aliases."""
        ...
    def set_header(self, key: str, value: str) -> None:
        """Set one exporter header key/value pair."""
        ...
    def set_header_from_env(self, key: str, variable: str) -> None:
        """Map one exporter header to an environment variable."""
        ...
    def set_resource_attribute(self, key: str, value: str) -> None:
        """Set one OpenTelemetry resource attribute key/value pair."""
        ...

@final
class OpenTelemetryFileSinkConfig:
    """Configuration for a subscriber that writes OTLP to a local file.

    Description:
        Carries no endpoint, transport, headers, or timeout: a file
        destination has no use for them. ``json_lines`` is the OpenTelemetry
        file-exporter specification's serialization; ``proto`` writes each
        record length-delimited.
    """

    type: Literal["full", "gen_ai", "openinference"]
    output_directory: str
    filename: Optional[str]
    format: Literal["json_lines", "proto"]
    mode: Literal["append", "overwrite"]
    service_name: str
    service_namespace: Optional[str]
    service_version: Optional[str]
    instrumentation_scope: str
    completed_span_context_ttl_millis: int
    mark_projection: Literal["inherit", "event", "tool"]
    mark_exclude_names: list[str]
    promote_metadata_prefixes: list[str]
    promote_resource_metadata_prefixes: list[str]

    def __new__(
        cls,
        otel_type: Literal["full", "gen_ai", "openinference"],
        output_directory: str,
        filename: Optional[str] = None,
        format: Literal["json_lines", "proto"] = "json_lines",
        mode: Literal["append", "overwrite"] = "overwrite",
    ) -> Self:
        """Create a file sink config."""
        ...
    def set_resource_attribute(self, key: str, value: str) -> None:
        """Add an OpenTelemetry resource attribute."""
        ...
    @property
    def attribute_mappings(self) -> list[dict[str, str]]:
        """Return configured full/OpenInference attribute aliases."""
        ...
    @attribute_mappings.setter
    def attribute_mappings(self, value: list[dict[str, str]]) -> None:
        """Replace configured full/OpenInference attribute aliases."""
        ...

@final
class OpenTelemetrySubscriber:
    """OpenTelemetry-backed NeMo Relay event subscriber.

    Summary:
        Native subscriber that exports lifecycle events as OpenTelemetry spans.

    Description:
        Register the subscriber under a name to receive runtime events. Flush or
        shut it down before process exit when deterministic export is required.
    """

    def __new__(cls, config: OpenTelemetryConfig | OpenTelemetryFileSinkConfig) -> Self:
        """Create a subscriber from an endpoint or file sink configuration."""
        ...
    def register(self, name: str) -> None:
        """Register the subscriber under ``name``."""
        ...
    def deregister(self, name: str) -> bool:
        """Deregister ``name`` and return whether it existed."""
        ...
    def force_flush(self) -> None:
        """Flush pending telemetry through the configured exporter."""
        ...
    def shutdown(self) -> None:
        """Shut down native OpenTelemetry resources."""
        ...
    def runtime_diagnostics(self) -> ExporterRuntimeDiagnostics:
        """Return a bounded snapshot of exporter and event-processing diagnostics."""
        ...

@final
class ExporterRuntimeDiagnostic:
    """One runtime diagnostic recorded by an exporter or subscriber."""

    @property
    def code(self) -> str: ...
    @property
    def message(self) -> str: ...
    @property
    def count(self) -> int: ...

@final
class ExporterRuntimeDiagnostics:
    """Snapshot of runtime diagnostics from an exporter or subscriber."""

    @property
    def entries(self) -> list[ExporterRuntimeDiagnostic]: ...
    def get(self, code: str) -> ExporterRuntimeDiagnostic | None: ...

@final
class OpenTelemetryLogConfig:
    """Mutable configuration for ``OpenTelemetryLogSubscriber``."""

    transport: Literal["http_binary", "grpc"]
    endpoint: str
    tls: OpenTelemetryTlsConfig | None
    service_name: str
    service_namespace: str | None
    service_version: str | None
    instrumentation_scope: str
    timeout_millis: int
    minimum_severity: LogSeverity
    max_queue_size: int
    max_export_batch_size: int
    scheduled_delay_millis: int
    completed_span_context_ttl_millis: int

    def __new__(cls, endpoint: str) -> Self: ...
    @property
    def headers(self) -> dict[str, str]: ...
    @headers.setter
    def headers(self, value: dict[str, str]) -> None: ...
    @property
    def header_env(self) -> dict[str, str]: ...
    @header_env.setter
    def header_env(self, value: dict[str, str]) -> None: ...
    allow_insecure: bool
    @property
    def resource_attributes(self) -> dict[str, str]: ...
    @resource_attributes.setter
    def resource_attributes(self, value: dict[str, str]) -> None: ...
    def set_header(self, key: str, value: str) -> None: ...
    def set_header_from_env(self, key: str, variable: str) -> None: ...
    def set_resource_attribute(self, key: str, value: str) -> None: ...

@final
class OpenTelemetryLogSubscriber:
    """Subscriber that exports severity-tagged marks through OTLP logs."""

    def __new__(cls, config: OpenTelemetryLogConfig) -> Self: ...
    def register(self, name: str) -> None: ...
    def deregister(self, name: str) -> bool: ...
    def force_flush(self) -> None: ...
    def shutdown(self) -> None: ...
    def runtime_diagnostics(self) -> ExporterRuntimeDiagnostics: ...

@final
class MetricTemporality:
    """Preferred aggregation temporality for OTLP metric export."""

    Cumulative: ClassVar[MetricTemporality]
    Delta: ClassVar[MetricTemporality]
    LowMemory: ClassVar[MetricTemporality]

@final
class OpenTelemetryMetricConfig:
    """Mutable configuration for ``OpenTelemetryMetricSubscriber``."""

    transport: Literal["http_binary", "grpc"]
    endpoint: str
    tls: OpenTelemetryTlsConfig | None
    service_name: str
    service_namespace: str | None
    service_version: str | None
    instrumentation_scope: str
    timeout_millis: int
    export_interval_millis: int
    temporality: MetricTemporality
    max_instruments: int
    cardinality_limit: int

    def __new__(cls, endpoint: str) -> Self: ...
    @property
    def headers(self) -> dict[str, str]: ...
    @headers.setter
    def headers(self, value: dict[str, str]) -> None: ...
    @property
    def header_env(self) -> dict[str, str]: ...
    @header_env.setter
    def header_env(self, value: dict[str, str]) -> None: ...
    allow_insecure: bool
    @property
    def resource_attributes(self) -> dict[str, str]: ...
    @resource_attributes.setter
    def resource_attributes(self, value: dict[str, str]) -> None: ...
    def set_header(self, key: str, value: str) -> None: ...
    def set_header_from_env(self, key: str, variable: str) -> None: ...
    def set_resource_attribute(self, key: str, value: str) -> None: ...

@final
class OpenTelemetryMetricSubscriber:
    """Subscriber that records metric marks and exports them through OTLP metrics."""

    def __new__(cls, config: OpenTelemetryMetricConfig) -> Self: ...
    def register(self, name: str) -> None: ...
    def deregister(self, name: str) -> bool: ...
    def force_flush(self) -> None: ...
    def shutdown(self) -> None: ...
    def runtime_diagnostics(self) -> ExporterRuntimeDiagnostics: ...

@final
class OpenAIChatCodec:
    """Built-in codec for OpenAI Chat Completions requests and responses.

    Summary:
        Native codec bridge for Chat Completions payloads.
    """

    def __new__(cls) -> Self:
        """Create an OpenAI Chat codec."""
        ...
    def decode(self, request: LLMRequest) -> AnnotatedLLMRequest:
        """Decode a Chat Completions request into a normalized request view."""
        ...
    def encode(self, annotated: AnnotatedLLMRequest, original: LLMRequest) -> LLMRequest:
        """Encode a normalized request back into Chat Completions shape."""
        ...
    def decode_response(self, response: _Json) -> AnnotatedLLMResponse:
        """Decode a Chat Completions response into a normalized response view."""
        ...

@final
class OpenAIResponsesCodec:
    """Built-in codec for OpenAI Responses requests and responses.

    Summary:
        Native codec bridge for OpenAI Responses payloads.
    """

    def __new__(cls) -> Self:
        """Create an OpenAI Responses codec."""
        ...
    def decode(self, request: LLMRequest) -> AnnotatedLLMRequest:
        """Decode a Responses request into a normalized request view."""
        ...
    def encode(self, annotated: AnnotatedLLMRequest, original: LLMRequest) -> LLMRequest:
        """Encode a normalized request back into Responses shape."""
        ...
    def decode_response(self, response: _Json) -> AnnotatedLLMResponse:
        """Decode a Responses response into a normalized response view."""
        ...

@final
class AnthropicMessagesCodec:
    """Built-in codec for Anthropic Messages requests and responses.

    Summary:
        Native codec bridge for Anthropic Messages payloads.
    """

    def __new__(cls) -> Self:
        """Create an Anthropic Messages codec."""
        ...
    def decode(self, request: LLMRequest) -> AnnotatedLLMRequest:
        """Decode an Anthropic Messages request into a normalized request view."""
        ...
    def encode(self, annotated: AnnotatedLLMRequest, original: LLMRequest) -> LLMRequest:
        """Encode a normalized request back into Anthropic Messages shape."""
        ...
    def decode_response(self, response: _Json) -> AnnotatedLLMResponse:
        """Decode an Anthropic response into a normalized response view."""
        ...

@final
class OCIGenAIChatCodec:
    """Built-in codec for OCI Generative AI chat requests and responses.

    Summary:
        Native codec bridge for OCI Generative AI chat payloads.
    """

    def __new__(cls) -> Self:
        """Create an OCI Generative AI chat codec."""
        ...
    def decode(self, request: LLMRequest) -> AnnotatedLLMRequest:
        """Decode an OCI GenAI chat request into a normalized request view."""
        ...
    def encode(self, annotated: AnnotatedLLMRequest, original: LLMRequest) -> LLMRequest:
        """Encode a normalized request back into OCI GenAI chat shape."""
        ...
    def decode_response(self, response: _Json) -> AnnotatedLLMResponse:
        """Decode an OCI GenAI chat response into a normalized response view."""
        ...

@final
class GeminiGenerateContentCodec:
    """Built-in codec for Gemini generateContent requests and responses.

    Summary:
        Native codec bridge for Gemini generateContent payloads.
    """

    def __new__(cls) -> Self:
        """Create a Gemini generateContent codec."""
        ...
    def decode(self, request: LLMRequest) -> AnnotatedLLMRequest:
        """Decode a Gemini generateContent request into a normalized request view."""
        ...
    def encode(self, annotated: AnnotatedLLMRequest, original: LLMRequest) -> LLMRequest:
        """Encode a normalized request back into Gemini generateContent shape."""
        ...
    def decode_response(self, response: _Json) -> AnnotatedLLMResponse:
        """Decode a Gemini response into a normalized response view."""
        ...

@final
class AdaptiveRuntime:
    """Hosted adaptive runtime bridge implemented by the native extension.

    Summary:
        Native runtime for configured adaptive components.

    Description:
        ``AdaptiveRuntime`` validates and owns adaptive state for external
        integrations that need lifecycle-managed adaptive features.
    """

    def __new__(cls, config: object) -> Self:
        """Create a runtime from an adaptive config object or mapping."""
        ...
    def register(self) -> Awaitable[None]:
        """Validate and register configured adaptive components."""
        ...
    def deregister(self) -> None:
        """Deregister adaptive components owned by this runtime."""
        ...
    def shutdown(self) -> Awaitable[None]:
        """Deregister components and release owned native resources."""
        ...
    def wait_for_idle(self) -> None:
        """Block until the adaptive telemetry drain has processed pending work."""
        ...
    def report(self) -> _JsonObject:
        """Return the runtime validation report."""
        ...
    def bind_scope(self, scope_handle: ScopeHandle) -> None:
        """Bind runtime ACG behavior to an active scope handle."""
        ...
    def build_cache_request_facts(
        self,
        *,
        provider: str,
        request_id: str,
        annotated_request: object,
        agent_id: str,
        timestamp: Optional[str] = None,
    ) -> Optional[_JsonObject]:
        """Build cache-diagnostics facts for a provider request.

        Args:
            provider: Logical provider name.
            request_id: Stable request identifier.
            annotated_request: Normalized request or equivalent mapping.
            agent_id: Agent identifier associated with the request.
            timestamp: Optional RFC 3339 timestamp override.

        Returns:
            Derived cache facts, or ``None`` when there is not enough state to
            produce a valid event.
        """
        ...

@final
class PluginContext:
    """Native plugin registration context passed to plugin implementations.

    Summary:
        Internal bridge used by the native plugin system.

    Description:
        Python plugin protocols expose the public shape. The native class exists
        for runtime registration callbacks.
    """
    def register_subscriber(self, name: str, callback: Callable[[ScopeEvent | MarkEvent], None]) -> None: ...
    def register_conditional_middleware_guardrail(
        self,
        name: str,
        kinds: set[str],
        registration_name: str,
        guardrail: Callable[[set[str], str], str | None],
    ) -> None: ...
    def register_event_metadata_injector(self, name: str, priority: int, callback: _EventMetadataInjector) -> None: ...
    def register_mark_sanitize_guardrail(self, name: str, priority: int, callback: _EventSanitizeGuardrail) -> None: ...
    def register_scope_sanitize_start_guardrail(
        self, name: str, priority: int, callback: _EventSanitizeGuardrail
    ) -> None: ...
    def register_scope_sanitize_end_guardrail(
        self, name: str, priority: int, callback: _EventSanitizeGuardrail
    ) -> None: ...
    def register_tool_sanitize_request_guardrail(
        self, name: str, priority: int, callback: _ToolSanitizeGuardrail
    ) -> None: ...
    def register_tool_sanitize_response_guardrail(
        self, name: str, priority: int, callback: _ToolSanitizeGuardrail
    ) -> None: ...
    def register_tool_conditional_execution_guardrail(
        self, name: str, priority: int, callback: _ToolConditionalExecutionGuardrail
    ) -> None: ...
    def register_llm_sanitize_request_guardrail(
        self, name: str, priority: int, callback: _LlmSanitizeRequestGuardrail
    ) -> None: ...
    def register_llm_sanitize_response_guardrail(
        self, name: str, priority: int, callback: _LlmSanitizeResponseGuardrail
    ) -> None: ...
    def register_llm_conditional_execution_guardrail(
        self, name: str, priority: int, callback: _LlmConditionalExecutionGuardrail
    ) -> None: ...
    def register_llm_request_intercept(
        self, name: str, priority: int, break_chain: bool, callback: _LlmRequestIntercept
    ) -> None: ...
    def register_llm_execution_intercept(self, name: str, priority: int, callback: _LlmExecutionIntercept) -> None: ...
    def register_llm_stream_execution_intercept(
        self, name: str, priority: int, callback: _LlmStreamExecutionIntercept
    ) -> None: ...
    def register_tool_request_intercept(
        self, name: str, priority: int, break_chain: bool, callback: _ToolRequestIntercept
    ) -> None: ...
    def register_tool_execution_intercept(
        self, name: str, priority: int, callback: _ToolExecutionIntercept
    ) -> None: ...

def register_event_metadata_injector(name: str, priority: int, injector: _EventMetadataInjector) -> None: ...
def deregister_event_metadata_injector(name: str) -> bool: ...
def register_mark_sanitize_guardrail(name: str, priority: int, guardrail: _EventSanitizeGuardrail) -> None: ...
def deregister_mark_sanitize_guardrail(name: str) -> bool: ...
def register_scope_sanitize_start_guardrail(name: str, priority: int, guardrail: _EventSanitizeGuardrail) -> None: ...
def deregister_scope_sanitize_start_guardrail(name: str) -> bool: ...
def register_scope_sanitize_end_guardrail(name: str, priority: int, guardrail: _EventSanitizeGuardrail) -> None: ...
def deregister_scope_sanitize_end_guardrail(name: str) -> bool: ...
def scope_register_mark_sanitize_guardrail(
    scope_uuid: str, name: str, priority: int, guardrail: _EventSanitizeGuardrail
) -> None: ...
def scope_deregister_mark_sanitize_guardrail(scope_uuid: str, name: str) -> bool: ...
def scope_register_scope_sanitize_start_guardrail(
    scope_uuid: str, name: str, priority: int, guardrail: _EventSanitizeGuardrail
) -> None: ...
def scope_deregister_scope_sanitize_start_guardrail(scope_uuid: str, name: str) -> bool: ...
def scope_register_scope_sanitize_end_guardrail(
    scope_uuid: str, name: str, priority: int, guardrail: _EventSanitizeGuardrail
) -> None: ...
def scope_deregister_scope_sanitize_end_guardrail(scope_uuid: str, name: str) -> bool: ...
def scope_register_event_metadata_injector(
    scope_uuid: str, name: str, priority: int, injector: _EventMetadataInjector
) -> None: ...
def scope_deregister_event_metadata_injector(scope_uuid: str, name: str) -> bool: ...
def create_scope_stack() -> ScopeStack:
    """Create a fresh native scope stack.

    Returns:
        A new ``ScopeStack`` that is not installed into any Python context or
        native thread-local slot.

    Exceptional flow:
        Native allocation errors propagate unchanged.
    """
    ...
@final
class PropagationContext:
    """Transport-neutral Relay causal context."""
    def __new__(
        cls,
        parent_uuid: str,
        root_uuid: str | None = None,
        version: int = 1,
        traceparent: str | None = None,
        tracestate: str | None = None,
    ) -> Self: ...
    @property
    def version(self) -> int: ...
    @property
    def root_uuid(self) -> str | None: ...
    @property
    def parent_uuid(self) -> str: ...
    @property
    def traceparent(self) -> str | None: ...
    @property
    def tracestate(self) -> str | None: ...
    def to_json(self) -> str:
        """Serialize this context to the Relay JSON wire format."""
        ...
    def to_traceparent(self) -> str:
        """Convert this context to a W3C traceparent value."""
        ...
    @staticmethod
    def from_json(value: str) -> PropagationContext:
        """Deserialize and validate a Relay JSON wire context."""
        ...

def capture_propagation_context() -> PropagationContext: ...
def capture_rootless_propagation_context() -> PropagationContext: ...
def capture_propagation_context_with_root(root_uuid: str | None) -> PropagationContext: ...
def capture_traceparent() -> str: ...
def create_scope_stack_from_propagation(context: PropagationContext) -> ScopeStack: ...
def fork_scope_stack(stack: ScopeStack | None = None) -> ScopeStack: ...
@final
class _ThreadScopeStackBinding: ...

def capture_thread_scope_stack() -> _ThreadScopeStackBinding: ...
def restore_thread_scope_stack(binding: _ThreadScopeStackBinding) -> None: ...
def set_thread_scope_stack(stack: ScopeStack, publication_scope: ScopeStack | None = None) -> None:
    """Install a scope stack into native thread-local storage.

    Args:
        stack: Scope stack to use for subsequent native calls on this thread.
        publication_scope: Optional owner of the selected Python publication context.

    Returns:
        ``None``.
    """
    ...

def sync_thread_scope_stack(stack: ScopeStack, publication_scope: ScopeStack | None = None) -> None:
    """Synchronize thread-local storage without marking it explicitly active.

    Args:
        stack: Scope stack to synchronize into the native thread-local slot.
        publication_scope: Optional owner of the selected Python publication context.

    Returns:
        ``None``.
    """
    ...

def scope_stack_active() -> bool:
    """Return whether native thread-local storage has an explicitly active stack."""
    ...

def active_scope_stack() -> ScopeStack | None: ...
def get_handle() -> ScopeHandle:
    """Return the current top-of-stack scope handle.

    Returns:
        The active ``ScopeHandle``.

    Exceptional flow:
        Raises a native runtime error if the active stack has no current scope.
    """
    ...

def push_scope(
    name: str,
    scope_type: ScopeType,
    *,
    handle: ScopeHandle | None = None,
    attributes: ScopeAttributes | None = None,
    data: _Json | None = None,
    metadata: _Json | None = None,
    input: _Json | None = None,
    timestamp: datetime | None = None,
) -> ScopeHandle:
    """Push a new scope onto the active native stack.

    Args:
        name: Human-readable scope name.
        scope_type: Semantic scope type.
        handle: Optional parent scope handle. When omitted, the current
            top-of-stack scope becomes the parent.
        attributes: Optional scope attribute bitflags.
        data: Optional JSON application payload stored on the scope handle.
        metadata: Optional JSON metadata recorded on the start event.
        input: Optional JSON payload exported as semantic scope input on the
            start event.
        timestamp: Optional timezone-aware datetime recorded as the handle
            start time and on the start event. When omitted, the current runtime
            time is used.

    Returns:
        Handle for the newly pushed scope.

    Exceptional flow:
        Raises native runtime errors for invalid parent handles, invalid JSON
        payloads, invalid timestamp types, naive datetimes, or inactive stack
        state.
    """
    ...

def pop_scope(
    handle: ScopeHandle,
    output: Optional[_Json] = None,
    metadata: Optional[_Json] = None,
    timestamp: datetime | None = None,
) -> None:
    """Pop a scope and emit its end event.

    Args:
        handle: Handle returned by ``push_scope``.
        output: Optional semantic output payload recorded on the end event.
        metadata: Optional JSON metadata recorded on the end event.
        timestamp: Optional timezone-aware datetime recorded on the end event.
            When omitted, the runtime default end timestamp is used.

    Returns:
        ``None``.

    Exceptional flow:
        Raises native runtime errors if ``handle`` is not the current scope or
        if ``output`` or ``metadata`` cannot be converted to JSON-compatible data.
        Raises for invalid timestamp types or naive datetimes.
    """
    ...

def event(
    name: str,
    *,
    handle: ScopeHandle | None = None,
    data: _Json | None = None,
    data_schema: _DataSchema | None = None,
    metadata: _Json | None = None,
    severity: LogSeverity | None = None,
    timestamp: datetime | None = None,
) -> None:
    """Emit a point-in-time mark event.

    Args:
        name: Mark event name.
        handle: Optional parent scope handle. When omitted, the current
            top-of-stack scope becomes the parent.
        data: Optional JSON data payload recorded on the mark event.
        data_schema: Optional name and version identifying the data schema.
        metadata: Optional JSON metadata payload recorded on the mark event.
        severity: Optional typed severity used by OpenTelemetry log export.
        timestamp: Optional timezone-aware datetime recorded on the mark event.
            When omitted, the current runtime time is used.

    Returns:
        ``None``.

    Exceptional flow:
        Raises for invalid JSON payloads, invalid timestamp types, or naive
        datetimes.
    """
    ...

def metric(
    name: str,
    measurements: list[MetricMeasurement],
    *,
    handle: ScopeHandle | None = None,
    metadata: _Json | None = None,
    timestamp: datetime | None = None,
) -> None:
    """Emit an atomic, validated group of metric recording operations."""
    ...

def tool_call(
    name: str,
    args: _Json,
    *,
    handle: ScopeHandle | None = None,
    attributes: ToolAttributes | None = None,
    data: _Json | None = None,
    metadata: _Json | None = None,
    tool_call_id: str | None = None,
    timestamp: datetime | None = None,
) -> ToolHandle:
    """Begin a manual tool lifecycle span.

    Args:
        name: Tool name.
        args: JSON-compatible tool arguments recorded on the start event after
            sanitize-request guardrails.
        handle: Optional parent scope handle. When omitted, the current
            top-of-stack scope becomes the parent.
        attributes: Optional tool attribute bitflags.
        data: Optional JSON application payload stored on the tool handle.
        metadata: Optional JSON metadata recorded on the start event.
        tool_call_id: Optional provider-specific tool-call correlation ID.
        timestamp: Optional timezone-aware datetime recorded on the start event.
            When omitted, the current runtime time is used.

    Returns:
        Tool handle that must be passed to ``tool_call_end``.

    Exceptional flow:
        Raises for invalid JSON payloads, invalid timestamp types, or naive
        datetimes.
    """
    ...

def tool_call_end(
    handle: ToolHandle,
    result: ToolExecutionResult[_Json],
    *,
    data: _Json | None = None,
    metadata: _Json | None = None,
    timestamp: datetime | None = None,
) -> None:
    """End a manual tool lifecycle span.

    Args:
        handle: Tool handle returned by ``tool_call``.
        result: Canonical tool result. Its ``result`` is recorded on the end
            event after sanitize-response guardrails, and its opaque
            ``annotation`` is recorded in the tool category profile.
        data: Optional JSON payload used when the sanitized result is JSON null.
        metadata: Optional JSON metadata recorded on the end event.
        timestamp: Optional timezone-aware datetime recorded on the end event.
            When omitted, the runtime default end timestamp is used.

    Returns:
        ``None``.

    Exceptional flow:
        Raises for invalid JSON payloads, invalid timestamp types, or naive
        datetimes.
    """
    ...
@final
class _ToolInterruption:
    """Internal check that records a tool call that raised one of ``exception_types`` as ``UNSET``."""

    def __new__(cls, exception_types: type[BaseException] | tuple[type[BaseException], ...]) -> Self: ...

def _tool_call_execute_with_interruption(
    name: str,
    args: _Json,
    func: Callable[[_Json], ToolExecutionResult[_Json] | Awaitable[ToolExecutionResult[_Json]]],
    *,
    handle: ScopeHandle | None = None,
    attributes: ToolAttributes | None = None,
    data: _Json | None = None,
    metadata: _Json | None = None,
    tool_call_id: str | None = None,
    execution_options: ExecutionOptions | None = None,
    execution_context: ApplicationExecutionContext | None = None,
    interruption: _ToolInterruption | None = None,
) -> Awaitable[ToolExecutionResult[_Json]]:
    """Execute a tool, recording a call paused by ``interruption`` as ``UNSET``."""

def tool_call_execute(
    name: str,
    args: _Json,
    func: Callable[[_Json], ToolExecutionResult[_Json] | Awaitable[ToolExecutionResult[_Json]]],
    *,
    handle: ScopeHandle | None = None,
    attributes: ToolAttributes | None = None,
    data: _Json | None = None,
    metadata: _Json | None = None,
    tool_call_id: str | None = None,
    execution_options: ExecutionOptions | None = None,
    execution_context: ApplicationExecutionContext | None = None,
) -> Awaitable[ToolExecutionResult[_Json]]:
    """Execute a tool through the managed native middleware pipeline.

    Args:
        name: Tool name.
        args: Initial JSON-compatible tool arguments.
        func: Synchronous or asynchronous tool implementation called with final
            arguments. It must return ``ToolExecutionResult``.
        handle: Optional parent scope handle.
        attributes: Optional tool attribute bitflags.
        data: Optional JSON application payload stored on the managed handle.
        metadata: Optional JSON metadata recorded on emitted events.
        tool_call_id: Optional provider-specific tool-call correlation ID.
        execution_context: Optional invocation-local host JSON object, limited to
            16 KiB and visible only to execution intercepts, not lifecycle events.
            It is not inherited by nested calls and grants no authority.
        execution_options: Choose which middleware stages run for this call.
            Omit this option to run all stages. Relay still sanitizes event data,
            uses codecs, and handles call completion.

    Returns:
        Awaitable that resolves to the canonical tool result.

    Exceptional flow:
        Conditional guardrails may reject execution. Callback and native errors
        propagate through the returned awaitable.
    """
    ...

def llm_call(
    name: str,
    request: LLMRequest,
    *,
    handle: ScopeHandle | None = None,
    attributes: LLMAttributes | None = None,
    data: _Json | None = None,
    metadata: _Json | None = None,
    model_name: str | None = None,
    timestamp: datetime | None = None,
    codec: object | None = None,
) -> LLMHandle:
    """Begin a manual LLM lifecycle span.

    Args:
        name: Provider or logical call name.
        request: LLM request recorded on the start event after
            sanitize-request guardrails.
        handle: Optional parent scope handle. When omitted, the current
            top-of-stack scope becomes the parent.
        attributes: Optional LLM attribute bitflags.
        data: Optional JSON application payload stored on the LLM handle.
        metadata: Optional JSON metadata recorded on the start event.
        model_name: Optional normalized model name recorded in the LLM event
            category profile.
        timestamp: Optional timezone-aware datetime recorded on the start event.
            When omitted, the current runtime time is used.
        codec: Optional request codec used to sanitize and annotate the request
            copy saved in telemetry. The caller's request stays unchanged.

    Returns:
        LLM handle that must be passed to ``llm_call_end``.

    Exceptional flow:
        Raises for invalid timestamp types or naive datetimes.
    """
    ...

def llm_call_end(
    handle: LLMHandle,
    response: _Json,
    *,
    data: _Json | None = None,
    metadata: _Json | None = None,
    annotated_response: AnnotatedLLMResponse | Mapping[str, _JsonValue] | None = None,
    response_codec: object | None = None,
    timestamp: datetime | None = None,
) -> None:
    """End a manual LLM lifecycle span.

    Args:
        handle: LLM handle returned by ``llm_call``.
        response: JSON-compatible LLM response recorded on the end event after
            sanitize-response guardrails unless it sanitizes to JSON null.
        data: Optional JSON payload used when the sanitized response is JSON null.
        metadata: Optional JSON metadata recorded on the end event.
        annotated_response: Optional normalized response annotation attached to
            the end event. Accepts an ``AnnotatedLLMResponse`` instance or a
            JSON-compatible mapping matching that schema.
        response_codec: Optional object implementing ``decode_response`` used
            to derive ``annotated_response`` from ``response`` for observability
            when ``annotated_response`` is omitted.
        timestamp: Optional timezone-aware datetime recorded on the end event.
            When omitted, the runtime default end timestamp is used.

    Returns:
        ``None``.

    Exceptional flow:
        Raises for invalid JSON payloads, invalid timestamp types, or naive
        datetimes.
    """
    ...

def llm_call_execute(
    name: str,
    request: LLMRequest,
    func: Callable[[LLMRequest], _Json | Awaitable[_Json]],
    *,
    handle: ScopeHandle | None = None,
    attributes: LLMAttributes | None = None,
    data: _Json | None = None,
    metadata: _Json | None = None,
    model_name: str | None = None,
    codec: object | None = None,
    response_codec: object | None = None,
    execution_options: ExecutionOptions | None = None,
    execution_context: _LlmApplicationExecutionContext | None = None,
) -> Awaitable[_Json]:
    """Execute a non-streaming LLM call through native middleware.

    Args:
        name: Provider or logical call name.
        request: Initial LLM request.
        func: Awaitable provider implementation called with the final request.
        handle: Optional parent scope handle.
        attributes: Optional LLM attribute bitflags.
        data: Optional JSON application payload.
        metadata: Optional JSON metadata recorded on emitted events.
        model_name: Optional normalized model name.
        codec: Optional request codec.
        response_codec: Optional response codec for observability.
        execution_options: Choose which middleware stages run for this call.
            Omit this option to run all stages. Relay still sanitizes event data,
            uses codecs, and handles call completion.

    Returns:
        Awaitable that resolves to a JSON-compatible LLM response.

    Exceptional flow:
        Conditional guardrails may reject execution. Request intercept,
        execution intercept, codec, callback, and native errors propagate
        through the returned awaitable.
    """
    ...

def llm_stream_call_execute(
    name: str,
    request: LLMRequest,
    func: Callable[[LLMRequest], AsyncIterator[_Json]],
    collector: Callable[[_Json], None | Awaitable[None]],
    finalizer: Callable[[], _Json | Awaitable[_Json]],
    *,
    handle: ScopeHandle | None = None,
    attributes: LLMAttributes | None = None,
    data: _Json | None = None,
    metadata: _Json | None = None,
    model_name: str | None = None,
    codec: object | None = None,
    response_codec: object | None = None,
    execution_options: ExecutionOptions | None = None,
    execution_context: _LlmApplicationExecutionContext | None = None,
) -> Awaitable[LlmStream]:
    """Execute a streaming LLM call through native middleware.

    Args:
        name: Provider or logical call name.
        request: Initial LLM request.
        func: Provider implementation returning an async iterator of chunks.
        collector: Callback invoked for each post-intercept chunk.
        finalizer: Callback that returns the aggregate final response.
        handle: Optional parent scope handle.
        attributes: Optional LLM attribute bitflags.
        data: Optional JSON application payload.
        metadata: Optional JSON metadata recorded on emitted events.
        model_name: Optional normalized model name.
        codec: Optional request codec.
        response_codec: Optional response codec for observability.
        execution_options: Choose which middleware stages run for this call.
            Omit this option to run all stages. Relay still sanitizes event data,
            uses codecs, and handles call completion.

    Returns:
        ``LlmStream`` async iterator of JSON-compatible chunks.

    Exceptional flow:
        Conditional guardrails may reject execution. Streaming callback,
        collector, finalizer, codec, and native errors propagate while awaiting
        or iterating the stream.
    """
    ...

def tool_request_intercepts(name: str, args: _Json) -> _Json | Awaitable[_Json]:
    """Run the registered tool request-intercept chain.

    Args:
        name: Tool name used to select and invoke intercept callbacks.
        args: Current JSON-compatible tool arguments.

    Returns:
        Transformed tool arguments directly outside an event loop, or an
        awaitable resolving to them from an async caller.

    Exceptional flow:
        Callback exceptions and native middleware errors propagate unchanged.
    """
    ...

def tool_conditional_execution(name: str, args: _Json) -> None | Awaitable[None]:
    """Run tool conditional-execution guardrails.

    Args:
        name: Tool name used to select and invoke guardrail callbacks.
        args: Current JSON-compatible tool arguments.

    Returns:
        ``None`` when all guardrails allow execution, directly outside an event
        loop or through an awaitable from an async caller.

    Exceptional flow:
        Raises a native rejection error when a guardrail returns a rejection
        message. Callback exceptions also propagate.
    """
    ...

def llm_request_intercepts(
    name: str, request: LLMRequest
) -> LLMRequestInterceptOutcome | Awaitable[LLMRequestInterceptOutcome]:
    """Run the registered LLM request-intercept chain.

    Args:
        name: Provider or logical LLM call name.
        request: Current LLM request.

    Returns:
        Transformed request directly outside an event loop, or an awaitable
        resolving to it from an async caller.

    Exceptional flow:
        Callback exceptions and native middleware errors propagate unchanged.
    """
    ...

def llm_conditional_execution(request: LLMRequest) -> None | Awaitable[None]:
    """Run LLM conditional-execution guardrails.

    Args:
        request: LLM request to evaluate.

    Returns:
        ``None`` when all guardrails allow execution, directly outside an event
        loop or through an awaitable from an async caller.

    Exceptional flow:
        Raises a native rejection error when a guardrail returns a rejection
        message. Callback exceptions also propagate.
    """
    ...

def register_tool_sanitize_request_guardrail(name: str, priority: int, guardrail: _ToolSanitizeGuardrail) -> None:
    """Register a global tool sanitize-request guardrail.

    Args:
        name: Unique guardrail name.
        priority: Execution order; lower values run first.
        guardrail: Callback that returns the request payload recorded on start
            events.

    Returns:
        ``None``.
    """
    ...

def deregister_tool_sanitize_request_guardrail(name: str) -> bool:
    """Remove a global tool sanitize-request guardrail by name.

    Args:
        name: Guardrail name to remove.

    Returns:
        ``True`` if a guardrail was removed, otherwise ``False``.
    """
    ...

def register_tool_sanitize_response_guardrail(name: str, priority: int, guardrail: _ToolSanitizeGuardrail) -> None:
    """Register a global tool sanitize-response guardrail.

    Args:
        name: Unique guardrail name.
        priority: Execution order; lower values run first.
        guardrail: Callback that returns the response payload recorded on end
            events.

    Returns:
        ``None``.
    """
    ...

def deregister_tool_sanitize_response_guardrail(name: str) -> bool:
    """Remove a global tool sanitize-response guardrail by name.

    Returns:
        ``True`` if a guardrail was removed, otherwise ``False``.
    """
    ...

def register_tool_conditional_execution_guardrail(
    name: str, priority: int, guardrail: _ToolConditionalExecutionGuardrail
) -> None:
    """Register a global tool conditional-execution guardrail.

    Args:
        name: Unique guardrail name.
        priority: Execution order; lower values run first.
        guardrail: Callback that returns ``None`` to allow execution or a
            rejection message to block execution.

    Returns:
        ``None``.
    """
    ...

def deregister_tool_conditional_execution_guardrail(name: str) -> bool:
    """Remove a global tool conditional-execution guardrail by name.

    Returns:
        ``True`` if a guardrail was removed, otherwise ``False``.
    """
    ...

def register_llm_sanitize_request_guardrail(name: str, priority: int, guardrail: _LlmSanitizeRequestGuardrail) -> None:
    """Register a global LLM sanitize-request guardrail.

    Args:
        name: Unique guardrail name.
        priority: Execution order; lower values run first.
        guardrail: Callback that returns the request recorded on start events.

    Returns:
        ``None``.
    """
    ...

def deregister_llm_sanitize_request_guardrail(name: str) -> bool:
    """Remove a global LLM sanitize-request guardrail by name.

    Returns:
        ``True`` if a guardrail was removed, otherwise ``False``.
    """
    ...

def register_llm_sanitize_response_guardrail(
    name: str, priority: int, guardrail: _LlmSanitizeResponseGuardrail
) -> None:
    """Register a global LLM sanitize-response guardrail.

    Args:
        name: Unique guardrail name.
        priority: Execution order; lower values run first.
        guardrail: Callback that returns the response object recorded on end
            events.

    Returns:
        ``None``.
    """
    ...

def deregister_llm_sanitize_response_guardrail(name: str) -> bool:
    """Remove a global LLM sanitize-response guardrail by name.

    Returns:
        ``True`` if a guardrail was removed, otherwise ``False``.
    """
    ...

def register_llm_conditional_execution_guardrail(
    name: str, priority: int, guardrail: _LlmConditionalExecutionGuardrail
) -> None:
    """Register a global LLM conditional-execution guardrail.

    Args:
        name: Unique guardrail name.
        priority: Execution order; lower values run first.
        guardrail: Callback that returns ``None`` to allow execution or a
            rejection message to block execution.

    Returns:
        ``None``.
    """
    ...

def deregister_llm_conditional_execution_guardrail(name: str) -> bool:
    """Remove a global LLM conditional-execution guardrail by name.

    Returns:
        ``True`` if a guardrail was removed, otherwise ``False``.
    """
    ...

def register_tool_request_intercept(
    name: str,
    priority: int,
    break_chain: bool,
    callable: _ToolRequestIntercept,
) -> None:
    """Register a global tool request intercept.

    Args:
        name: Unique intercept name.
        priority: Execution order; lower values run first.
        break_chain: Whether later request intercepts should be skipped after
            this one runs.
        callable: Callback that rewrites tool arguments.

    Returns:
        ``None``.
    """
    ...

def deregister_tool_request_intercept(name: str) -> bool:
    """Remove a global tool request intercept and return whether it existed."""
    ...

def register_tool_execution_intercept(name: str, priority: int, callable: _ToolExecutionIntercept) -> None:
    """Register a global tool execution intercept.

    Args:
        name: Unique intercept name.
        priority: Execution order; lower values run first.
        callable: Middleware callback invoked as ``callable(context, next)``.
            The context carries ``tool_name``, ``args``, and
            ``tool_call_id``.

    Returns:
        ``None``.
    """
    ...

def deregister_tool_execution_intercept(name: str) -> bool:
    """Remove a global tool execution intercept.

    Returns:
        ``True`` if an intercept was removed, otherwise ``False``.
    """
    ...

def register_llm_request_intercept(
    name: str,
    priority: int,
    break_chain: bool,
    callable: _LlmRequestIntercept,
) -> None:
    """Register a global LLM request intercept.

    Args:
        name: Unique intercept name.
        priority: Execution order; lower values run first.
        break_chain: Whether lower-priority request intercepts are skipped
            after this callback.
        callable: Callback that rewrites the raw and optional annotated request.

    Returns:
        ``None``.
    """
    ...

def deregister_llm_request_intercept(name: str) -> bool:
    """Remove a global LLM request intercept.

    Returns:
        ``True`` if an intercept was removed, otherwise ``False``.
    """
    ...

def register_llm_execution_intercept(name: str, priority: int, callable: _LlmExecutionIntercept) -> None:
    """Register a global LLM execution intercept.

    Args:
        name: Unique intercept name.
        priority: Execution order; lower values run first.
        callable: Middleware callback that may call or short-circuit ``next``.

    Returns:
        ``None``.
    """
    ...

def deregister_llm_execution_intercept(name: str) -> bool:
    """Remove a global LLM execution intercept.

    Returns:
        ``True`` if an intercept was removed, otherwise ``False``.
    """
    ...

def register_llm_stream_execution_intercept(
    name: str,
    priority: int,
    callable: _LlmStreamExecutionIntercept,
) -> None:
    """Register a global LLM stream-execution intercept.

    Args:
        name: Unique intercept name.
        priority: Execution order; lower values run first.
        callable: Streaming middleware callback.

    Returns:
        ``None``.
    """
    ...

def deregister_llm_stream_execution_intercept(name: str) -> bool:
    """Remove a global LLM stream-execution intercept.

    Returns:
        ``True`` if an intercept was removed, otherwise ``False``.
    """
    ...

def register_subscriber(name: str, callback: Callable[[ScopeEvent | MarkEvent], None]) -> None:
    """Register a global event subscriber callback.

    Args:
        name: Unique subscriber name.
        callback: Function invoked for each emitted scope or mark event.

    Returns:
        ``None``.

    Notes:
        Native event emission queues subscriber callbacks and does not wait for
        observer work before returning.
    """
    ...

def deregister_subscriber(name: str) -> bool:
    """Remove a global event subscriber.

    Returns:
        ``True`` if a subscriber was removed, otherwise ``False``.
    """
    ...

def flush_subscribers() -> None:
    """Wait for queued callbacks and registered managed terminal publications.

    Call this function outside subscribers, event sanitizers, conditional
    guardrails, and request or execution intercepts. The public Python wrapper
    handles the limited queued tool/LLM observability-sanitizer exception.
    """
    ...

def subscriber_dispatcher_before_fork() -> None:
    """Lock subscriber dispatcher resources before a process forks."""
    ...

def subscriber_dispatcher_after_fork_parent() -> None:
    """Unlock subscriber dispatcher resources in the parent after a fork."""
    ...

def subscriber_dispatcher_after_fork_child() -> None:
    """Reset and unlock inherited subscriber dispatcher resources in a child."""
    ...

def scope_register_tool_sanitize_request_guardrail(
    scope_uuid: str, name: str, priority: int, guardrail: _ToolSanitizeGuardrail
) -> None:
    """Register a scope-local tool sanitize-request guardrail.

    Args:
        scope_uuid: UUID of the owning scope.
        name: Unique guardrail name within that scope.
        priority: Execution order; lower values run first.
        guardrail: Callback used while the owning scope is active.

    Returns:
        ``None``.
    """
    ...

def scope_deregister_tool_sanitize_request_guardrail(scope_uuid: str, name: str) -> bool:
    """Remove a scope-local tool sanitize-request guardrail.

    Returns:
        ``True`` if a guardrail was removed, otherwise ``False``.
    """
    ...

def scope_register_tool_sanitize_response_guardrail(
    scope_uuid: str, name: str, priority: int, guardrail: _ToolSanitizeGuardrail
) -> None:
    """Register a scope-local tool sanitize-response guardrail.

    Args:
        scope_uuid: UUID of the owning scope.
        name: Unique guardrail name within that scope.
        priority: Execution order; lower values run first.
        guardrail: Callback used while the owning scope is active.

    Returns:
        ``None``.
    """
    ...

def scope_deregister_tool_sanitize_response_guardrail(scope_uuid: str, name: str) -> bool:
    """Remove a scope-local tool sanitize-response guardrail.

    Returns:
        ``True`` if a guardrail was removed, otherwise ``False``.
    """
    ...

def scope_register_tool_conditional_execution_guardrail(
    scope_uuid: str, name: str, priority: int, guardrail: _ToolConditionalExecutionGuardrail
) -> None:
    """Register a scope-local tool conditional-execution guardrail.

    Args:
        scope_uuid: UUID of the owning scope.
        name: Unique guardrail name within that scope.
        priority: Execution order; lower values run first.
        guardrail: Callback used while the owning scope is active.

    Returns:
        ``None``.
    """
    ...

def scope_deregister_tool_conditional_execution_guardrail(scope_uuid: str, name: str) -> bool:
    """Remove a scope-local tool conditional-execution guardrail.

    Returns:
        ``True`` if a guardrail was removed, otherwise ``False``.
    """
    ...

def scope_register_tool_request_intercept(
    scope_uuid: str,
    name: str,
    priority: int,
    break_chain: bool,
    callable: _ToolRequestIntercept,
) -> None:
    """Register a scope-local tool request intercept.

    Args:
        scope_uuid: UUID of the owning scope.
        name: Unique intercept name within that scope.
        priority: Execution order; lower values run first.
        break_chain: Whether lower-priority request intercepts are skipped.
        callable: Callback used while the owning scope is active.

    Returns:
        ``None``.
    """
    ...

def scope_deregister_tool_request_intercept(scope_uuid: str, name: str) -> bool:
    """Remove a scope-local tool request intercept.

    Returns:
        ``True`` if an intercept was removed, otherwise ``False``.
    """
    ...

def scope_register_tool_execution_intercept(
    scope_uuid: str,
    name: str,
    priority: int,
    callable: _ToolExecutionIntercept,
) -> None:
    """Register a scope-local tool execution intercept.

    Args:
        scope_uuid: UUID of the owning scope.
        name: Unique intercept name within that scope.
        priority: Execution order; lower values run first.
        callable: Middleware callback invoked as ``callable(context, next)``
            while the owning scope is active.

    Returns:
        ``None``.
    """
    ...

def scope_deregister_tool_execution_intercept(scope_uuid: str, name: str) -> bool:
    """Remove a scope-local tool execution intercept.

    Returns:
        ``True`` if an intercept was removed, otherwise ``False``.
    """
    ...

def scope_register_llm_sanitize_request_guardrail(
    scope_uuid: str, name: str, priority: int, guardrail: _LlmSanitizeRequestGuardrail
) -> None:
    """Register a scope-local LLM sanitize-request guardrail.

    Args:
        scope_uuid: UUID of the owning scope.
        name: Unique guardrail name within that scope.
        priority: Execution order; lower values run first.
        guardrail: Callback used while the owning scope is active.

    Returns:
        ``None``.
    """
    ...

def scope_deregister_llm_sanitize_request_guardrail(scope_uuid: str, name: str) -> bool:
    """Remove a scope-local LLM sanitize-request guardrail.

    Returns:
        ``True`` if a guardrail was removed, otherwise ``False``.
    """
    ...

def scope_register_llm_sanitize_response_guardrail(
    scope_uuid: str, name: str, priority: int, guardrail: _LlmSanitizeResponseGuardrail
) -> None:
    """Register a scope-local LLM sanitize-response guardrail.

    Args:
        scope_uuid: UUID of the owning scope.
        name: Unique guardrail name within that scope.
        priority: Execution order; lower values run first.
        guardrail: Callback used while the owning scope is active.

    Returns:
        ``None``.
    """
    ...

def scope_deregister_llm_sanitize_response_guardrail(scope_uuid: str, name: str) -> bool:
    """Remove a scope-local LLM sanitize-response guardrail.

    Returns:
        ``True`` if a guardrail was removed, otherwise ``False``.
    """
    ...

def scope_register_llm_conditional_execution_guardrail(
    scope_uuid: str, name: str, priority: int, guardrail: _LlmConditionalExecutionGuardrail
) -> None:
    """Register a scope-local LLM conditional-execution guardrail.

    Args:
        scope_uuid: UUID of the owning scope.
        name: Unique guardrail name within that scope.
        priority: Execution order; lower values run first.
        guardrail: Callback used while the owning scope is active.

    Returns:
        ``None``.
    """
    ...

def scope_deregister_llm_conditional_execution_guardrail(scope_uuid: str, name: str) -> bool:
    """Remove a scope-local LLM conditional-execution guardrail.

    Returns:
        ``True`` if a guardrail was removed, otherwise ``False``.
    """
    ...

def scope_register_llm_request_intercept(
    scope_uuid: str,
    name: str,
    priority: int,
    break_chain: bool,
    callable: _LlmRequestIntercept,
) -> None:
    """Register a scope-local LLM request intercept.

    Args:
        scope_uuid: UUID of the owning scope.
        name: Unique intercept name within that scope.
        priority: Execution order; lower values run first.
        break_chain: Whether lower-priority request intercepts are skipped.
        callable: Callback used while the owning scope is active.

    Returns:
        ``None``.
    """
    ...

def scope_deregister_llm_request_intercept(scope_uuid: str, name: str) -> bool:
    """Remove a scope-local LLM request intercept.

    Returns:
        ``True`` if an intercept was removed, otherwise ``False``.
    """
    ...

def scope_register_llm_execution_intercept(
    scope_uuid: str,
    name: str,
    priority: int,
    callable: _LlmExecutionIntercept,
) -> None:
    """Register a scope-local LLM execution intercept.

    Args:
        scope_uuid: UUID of the owning scope.
        name: Unique intercept name within that scope.
        priority: Execution order; lower values run first.
        callable: Middleware callback used while the owning scope is active.

    Returns:
        ``None``.
    """
    ...

def scope_deregister_llm_execution_intercept(scope_uuid: str, name: str) -> bool:
    """Remove a scope-local LLM execution intercept.

    Returns:
        ``True`` if an intercept was removed, otherwise ``False``.
    """
    ...

def scope_register_llm_stream_execution_intercept(
    scope_uuid: str,
    name: str,
    priority: int,
    callable: _LlmStreamExecutionIntercept,
) -> None:
    """Register a scope-local LLM stream-execution intercept.

    Args:
        scope_uuid: UUID of the owning scope.
        name: Unique intercept name within that scope.
        priority: Execution order; lower values run first.
        callable: Streaming middleware callback used while the owning scope is
            active.

    Returns:
        ``None``.
    """
    ...

def scope_deregister_llm_stream_execution_intercept(scope_uuid: str, name: str) -> bool:
    """Remove a scope-local LLM stream-execution intercept.

    Returns:
        ``True`` if an intercept was removed, otherwise ``False``.
    """
    ...

def scope_register_subscriber(
    scope_uuid: str,
    name: str,
    callback: Callable[[ScopeEvent | MarkEvent], None],
) -> None:
    """Register a scope-local event subscriber callback.

    Args:
        scope_uuid: UUID of the owning scope.
        name: Unique subscriber name within that scope.
        callback: Event callback used while the owning scope is active.

    Returns:
        ``None``.
    """
    ...

def scope_deregister_subscriber(scope_uuid: str, name: str) -> bool:
    """Remove a scope-local event subscriber.

    Returns:
        ``True`` if a subscriber was removed, otherwise ``False``.
    """
    ...
@final
class _PluginHostActivation:
    """Native owner for one process-wide static and dynamic plugin host."""

    @property
    def report(self) -> _JsonObject:
        """Return the validation report captured during activation."""
        ...

    @property
    def is_active(self) -> bool:
        """Return whether this activation handle has not begun teardown.

        Failed teardown leaves the activation active so ``close()`` can retry.
        """
        ...

    def close(self) -> Awaitable[None]:
        """Clear and unload this activation; repeated calls are safe."""
        ...

def initialize(config: object, additional_plugins_toml: str | None = None) -> Awaitable[_PluginHostActivation]:
    """Initialize the core-owned static and dynamic plugin host."""
    ...

def validate(config: object, additional_plugins_toml: str | None = None) -> _JsonObject:
    """Validate static configuration and dynamic plugins without activating them."""
    ...

def validate_exact(config: object) -> _JsonObject:
    """Validate only the supplied static plugin configuration."""
    ...

def list_plugin_kinds() -> list[str]:
    """Return registered custom plugin kind names.

    Returns:
        Sorted plugin kind names known to the native registry.
    """
    ...

def register_plugin(plugin_kind: str, plugin: object) -> None:
    """Register a custom plugin implementation under a kind string.

    Args:
        plugin_kind: Unique top-level component kind string.
        plugin: Plugin implementation object.

    Returns:
        ``None``.

    Exceptional flow:
        Raises native registry errors for duplicate or invalid registrations.
    """
    ...

def deregister_plugin(plugin_kind: str) -> bool:
    """Deregister a custom plugin kind.

    Args:
        plugin_kind: Kind string to remove.

    Returns:
        ``True`` if a plugin kind was removed, otherwise ``False``.
    """
    ...

def build_cache_telemetry_event(
    *,
    provider: str,
    request_id: str,
    usage: Mapping[str, _JsonValue] | None = None,
    request_facts: Mapping[str, _JsonValue] | None = None,
    agent_id: str,
    template_version: str,
    toolset_hash: str,
    model_family: str,
    tenant_scope: str,
    timestamp: str | None = None,
) -> _JsonObject | None:
    """Build a normalized adaptive cache telemetry event.

    Returns:
        Cache telemetry event as a JSON object, or ``None`` when the inputs
        do not produce one.
    """
    ...

def validate_adaptive_config(config: object) -> _JsonObject:
    """Validate adaptive configuration.

    Args:
        config: Adaptive configuration object or equivalent mapping.

    Returns:
        Validation report as a JSON object.

    Exceptional flow:
        Native conversion and validation errors propagate unchanged.
    """
    ...

def set_latency_sensitivity(level: int) -> None:
    """Set the process-local manual latency-sensitivity override.

    Args:
        level: Positive integer sensitivity value for the current execution
            context.

    Returns:
        ``None``.

    Exceptional flow:
        Native validation errors propagate when ``level`` is unsupported.
    """
    ...
@final
class ScopeStackEntry:
    """Immutable UUID and canonical type of one visible scope."""
    @property
    def scope_id(self) -> str: ...
    @property
    def scope_type(self) -> ScopeType: ...

@final
class ScopeStackSnapshot:
    """Detached root-to-top scope identities."""
    @property
    def scopes(self) -> list[ScopeStackEntry]: ...

def current_scope_stack_snapshot(stack: ScopeStack | None = None) -> ScopeStackSnapshot | None: ...
@final
class DiagnosticsReader:
    """Restricted in-process reader; returned pages never retain core leases."""

    def snapshot_json(self, query_json: str = "{}") -> str:
        """Return canonical JSON using a bounded canonical query."""
        ...

    def snapshot(self, query_json: str = "{}") -> dict[str, object]:
        """Return a snapshot dictionary with lossless integer values."""
        ...

    def inspect_memory_json(self, query_json: str = "{}") -> str:
        """Return canonical memory-page JSON using a bounded canonical query."""
        ...

    def inspect_memory(self, query_json: str = "{}") -> dict[str, object]:
        """Return a memory-page dictionary with lossless integer values."""
        ...

    def info(self) -> dict[str, object]:
        """Return core/adapter budgets, memory usage, and integration coverage."""
        ...

def _diagnostics_query_contract() -> str:
    """Return the internal core query contract consumed by the Python adapter."""
    ...

def diagnostics_reader() -> DiagnosticsReader:
    """Obtain inspection authority without initializing diagnostics."""
    ...
