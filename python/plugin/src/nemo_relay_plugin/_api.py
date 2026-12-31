# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""High-level Python API for NeMo Relay ``nvidia.nemo.relay.worker.v1`` worker plugins.

The module exposes the authoring contract for out-of-process Python plugins.
Callbacks can be synchronous or asynchronous unless a method documents a more
specific return type. Synchronous callbacks run on the worker event-loop thread
and must not block. Asynchronous callbacks overlap only when they yield control
at an ``await``. Callback exceptions are returned to the Relay host as
structured worker errors.

Public data types:
    ApplicationExecutionContext: Extensible, structured per-invocation application context.
    Json: Any JSON-serializable Python value.
    Event: A Relay event represented as a JSON object.
    LlmRequest: A Relay LLM request represented as a JSON object.
    LlmApplicationExecutionContext: Invocation-local application data supplied
        separately from provider requests to LLM execution intercepts.
    AnnotatedLlmRequest: An annotated Relay LLM request represented as a JSON
        object.
    PendingMarkSpec: A mark Relay emits under its managed lifecycle scope.
    LlmOptimizationContribution: Plugin-neutral LLM optimization evidence.
    LlmOptimizationDataSchema: Schema tag for custom optimization evidence.
    LlmOptimizationEvidenceQuality: Whether token evidence was observed or estimated.
    LlmOptimizationModel: Model identity used by optimization accounting.
    LlmOptimizationModelTransition: Baseline and effective model identities.
    LlmOptimizationTokens: Explicit token evidence by category.
    LlmOptimizationTokenImpact: Baseline, effective, and saved token evidence.
    LlmRequestInterceptOutcome: Canonical LLM request-intercept result.
    EventCategory: Well-known semantic categories for Relay events.
    DiagnosticLevel: Severity of a configuration diagnostic.
    ConfigDiagnostic: Structured configuration warning or error.
    ScopeType: Semantic category for a Relay execution scope.
    WorkerSdkError: SDK, host-call, or worker protocol error.

Public authoring types:
    WorkerPlugin: Base validation and registration contract for a plugin.
    PluginContext: Component-scoped callback registration context.
    PluginRuntime: Host runtime handle for event and scope operations.
    ToolNext: Continuation for a tool execution intercept.
    LlmNext: Continuation for a unary LLM execution intercept.
    LlmStreamNext: Continuation for a streaming LLM execution intercept.

Public callback aliases used in registration annotations:
    ConditionalMiddlewareCallback: Runtime registration eligibility callback.
    SubscriberCallback: Event subscriber callback.
    EventMetadataInjectorCallback: Event metadata injector callback.
    ToolSanitizeCallback: Tool request or response sanitizer callback.
    ToolConditionalCallback: Tool execution guardrail callback.
    ToolRequestCallback: Tool request intercept callback.
    ToolExecutionCallback: Tool execution intercept callback.
    LlmSanitizeRequestCallback: LLM request sanitizer callback.
    LlmSanitizeResponseCallback: LLM response sanitizer callback.
    LlmConditionalCallback: LLM execution guardrail callback.
    LlmRequestCallback: LLM request intercept callback.
    LlmExecutionCallback: Unary LLM execution intercept callback.
    LlmStreamExecutionCallback: Streaming LLM execution intercept callback.

Public functions:
    http_error_message: Format an upstream HTTP error status for forwarding.
    serve_plugin: Run a local ``nvidia.nemo.relay.worker.v1`` worker until host shutdown.
"""

from __future__ import annotations

import asyncio
import contextlib
import contextvars
import copy
import hmac
import importlib
import inspect
import ipaddress
import json
import math
import os
import platform
import signal
import stat
import sys
import tempfile
import threading
import time
import tomllib
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Generator, Iterable, Mapping, Set
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from enum import Enum
from importlib import metadata
from pathlib import Path
from typing import Any, ClassVar, Literal, NotRequired, Protocol, TypeAlias, TypedDict, cast
from urllib.parse import urlsplit

from . import _protocol, codecs
from . import openshell as openshell_hooks
from ._diagnostics import DiagnosticDeliveryError, WorkerDiagnostics, _open_diagnostic_channel
from ._message_limits import (
    CALLBACK_NAME,
    MessageLimitInterceptor,
    RpcHostChannel,
    named_message_limits,
    paired_request_transport_limit,
)
from ._proto.nvidia.nemo.relay.worker.v1 import (
    common_pb2 as common_pb,
)
from ._proto.nvidia.nemo.relay.worker.v1 import content_pb2 as content_pb
from ._proto.nvidia.nemo.relay.worker.v1 import (
    event_pb2 as event_pb,
)
from ._proto.nvidia.nemo.relay.worker.v1 import (
    llm_pb2 as llm_pb,
)
from ._proto.nvidia.nemo.relay.worker.v1 import (
    plugin_worker_service_pb2 as worker_pb,
)
from ._proto.nvidia.nemo.relay.worker.v1 import (
    plugin_worker_service_pb2_grpc as worker_grpc,
)
from ._proto.nvidia.nemo.relay.worker.v1 import (
    relay_diagnostics_service_pb2_grpc as diagnostics_grpc,
)
from ._proto.nvidia.nemo.relay.worker.v1 import (
    relay_host_runtime_service_pb2 as host_pb,
)
from ._proto.nvidia.nemo.relay.worker.v1 import (
    relay_host_runtime_service_pb2_grpc as host_grpc,
)
from ._proto.nvidia.nemo.relay.worker.v1 import (
    runtime_pb2 as runtime_pb,
)

grpc: Any = importlib.import_module("grpc")


#: Any JSON-serializable Python value accepted by the worker protocol.
Json: TypeAlias = Any


class ApplicationExecutionContext(TypedDict, total=False):
    """Concrete invocation context with optional application-owned JSON data.

    Relay reserves the outer fields for its API. Application-specific fields
    belong inside ``data`` and are interpreted and validated by middleware.
    The complete context is limited to 16 KiB and 64 object/array levels.
    Supplying context does not establish authorization.
    """

    data: dict[str, Json]


#: A Relay event represented as a JSON object.
Event: TypeAlias = dict[str, Any]


class EventSanitizeFields(TypedDict):
    """Observability fields returned by event sanitizer callbacks."""

    data: Json | None
    category_profile: dict[str, Any] | None
    metadata: Json | None


#: A Relay LLM request represented as a JSON object.
LlmRequest: TypeAlias = dict[str, Any]
#: An annotated Relay LLM request represented as a JSON object.
AnnotatedLlmRequest: TypeAlias = dict[str, Any]


@dataclass(frozen=True)
class LlmCodecIdentity:
    """Structured identity of the codec active for one worker invocation."""

    kind: str
    id: str | None = None


@dataclass(frozen=True)
class RuntimeDiagnostic:
    """One bounded runtime diagnostic reported by the Relay host."""

    code: str
    message: str
    count: int


class RuntimeRegistrationKind(str, Enum):
    """Global runtime registration surfaces that a worker can gate."""

    SUBSCRIBER = "subscriber"
    EVENT_METADATA_INJECTOR = "event_metadata_injector"
    MARK_SANITIZE_GUARDRAIL = "mark_sanitize_guardrail"
    SCOPE_SANITIZE_START_GUARDRAIL = "scope_sanitize_start_guardrail"
    SCOPE_SANITIZE_END_GUARDRAIL = "scope_sanitize_end_guardrail"
    TOOL_SANITIZE_REQUEST_GUARDRAIL = "tool_sanitize_request_guardrail"
    TOOL_SANITIZE_RESPONSE_GUARDRAIL = "tool_sanitize_response_guardrail"
    TOOL_CONDITIONAL_EXECUTION_GUARDRAIL = "tool_conditional_execution_guardrail"
    TOOL_REQUEST_INTERCEPT = "tool_request_intercept"
    TOOL_EXECUTION_INTERCEPT = "tool_execution_intercept"
    LLM_SANITIZE_REQUEST_GUARDRAIL = "llm_sanitize_request_guardrail"
    LLM_SANITIZE_RESPONSE_GUARDRAIL = "llm_sanitize_response_guardrail"
    LLM_CONDITIONAL_EXECUTION_GUARDRAIL = "llm_conditional_execution_guardrail"
    LLM_REQUEST_INTERCEPT = "llm_request_intercept"
    LLM_EXECUTION_INTERCEPT = "llm_execution_intercept"
    LLM_STREAM_EXECUTION_INTERCEPT = "llm_stream_execution_intercept"


class RuntimeRegistrationOwnerKind(str, Enum):
    """Owner categories reported by host registration discovery."""

    CORE = "core"
    GLOBAL_API = "global_api"
    PLUGIN = "plugin"


@dataclass(frozen=True)
class RuntimeRegistrationOwner:
    """Owner metadata for a discovered runtime registration."""

    kind: RuntimeRegistrationOwnerKind
    plugin_kind: str | None = None
    component_ordinal: int | None = None


@dataclass(frozen=True)
class RuntimeRegistrationIdentity:
    """Structured identity for a global gateable runtime registration."""

    kind: RuntimeRegistrationKind
    local_name: str
    effective_name: str
    owner: RuntimeRegistrationOwner


@dataclass(frozen=True)
class ConditionalMiddlewareGuardrailHandle:
    """Opaque activation-owned key for removing a worker-created gate."""

    _value: str = field(repr=False)
    _callback_name: str = field(repr=False)


@dataclass(frozen=True)
class RestoredMiddlewareGate:
    """A callback gate inherited from the previous worker process."""

    name: str
    kinds: frozenset[RuntimeRegistrationKind]
    registration_name: str
    handle: ConditionalMiddlewareGuardrailHandle


@dataclass(frozen=True)
class RuntimeDiagnostics:
    """Bounded snapshot of active host runtime diagnostics."""

    entries: tuple[RuntimeDiagnostic, ...]

    def get(self, code: str) -> RuntimeDiagnostic | None:
        """Return the diagnostic with ``code``, when present."""
        return next((diagnostic for diagnostic in self.entries if diagnostic.code == code), None)


@dataclass(frozen=True)
class LlmSanitizeRequestContext:
    """Request codec context shared by sanitizer and execution callbacks."""

    codec: LlmCodecIdentity
    _runtime: "PluginRuntime | None" = field(default=None, repr=False, compare=False)
    _capability_id: str | None = field(default=None, repr=False, compare=False)
    _invocation_id: str | None = field(default=None, repr=False, compare=False)

    def resolve_codec(self) -> "WorkerRequestCodec | None":
        """Return the active request-codec proxy for this invocation."""
        if self._runtime is None or self._capability_id is None:
            return None
        if self._invocation_id is None:
            return None
        return WorkerRequestCodec(self._runtime, self._capability_id, self._invocation_id)


@dataclass(frozen=True)
class LlmSanitizeResponseContext:
    """Response codec context shared by sanitizer and execution callbacks."""

    codec: LlmCodecIdentity
    _runtime: "PluginRuntime | None" = field(default=None, repr=False, compare=False)
    _capability_id: str | None = field(default=None, repr=False, compare=False)
    _invocation_id: str | None = field(default=None, repr=False, compare=False)

    def resolve_codec(self) -> "WorkerResponseCodec | None":
        """Return the active response-codec proxy for this invocation."""
        if self._runtime is None or self._capability_id is None:
            return None
        if self._invocation_id is None:
            return None
        return WorkerResponseCodec(self._runtime, self._capability_id, self._invocation_id)


LlmRequestContext: TypeAlias = LlmSanitizeRequestContext
LlmResponseContext: TypeAlias = LlmSanitizeResponseContext


@dataclass(frozen=True)
class WorkerRequestCodec:
    """Invocation-scoped async proxy for an active request codec."""

    _runtime: "PluginRuntime"
    _capability_id: str
    _invocation_id: str

    async def decode(self, request: LlmRequest) -> AnnotatedLlmRequest:
        """Decode a wire request with the active host codec."""
        return await self._runtime._decode_llm_codec_request(self._capability_id, self._invocation_id, request)

    async def encode(self, annotated: AnnotatedLlmRequest, original: LlmRequest) -> LlmRequest:
        """Encode an annotated request with the active host codec."""
        return await self._runtime._encode_llm_codec_request(
            self._capability_id, self._invocation_id, annotated, original
        )


@dataclass(frozen=True)
class WorkerResponseCodec:
    """Invocation-scoped async proxy for an active response codec."""

    _runtime: "PluginRuntime"
    _capability_id: str
    _invocation_id: str

    async def decode(self, response: Json) -> Json:
        """Decode a wire response with the active host codec."""
        return await self._runtime._decode_llm_codec_response(self._capability_id, self._invocation_id, response)


class LlmApplicationExecutionContext(TypedDict, total=False):
    """Application data for one LLM call.

    Relay checks its structure. Middleware decides whether to trust its contents.
    """

    data: dict[str, Json]


def _llm_context_number_size(number: int | float) -> int:
    """Size a finite JSON number with serde_json's float formatting thresholds."""
    text = repr(number)
    if "e" not in text:
        return len(text)
    mantissa, exponent_text = text.split("e")
    exponent = int(exponent_text)
    if -5 <= exponent <= 15:
        sign = int(mantissa.startswith("-"))
        digits = len(mantissa.lstrip("-").replace(".", ""))
        point = exponent + 1
        if point <= 0:
            return sign + 2 - point + digits
        if point >= digits:
            return sign + point + 2  # Preserve the float's trailing .0.
        return sign + digits + 1
    # Rust omits zero padding in exponents, keeping the sign for positive ones.
    return len(mantissa) + 1 + len(str(exponent)) + int(exponent >= 0)


def _llm_context_scalar_size(child: Any) -> int:
    if child is None:
        return 4
    if isinstance(child, bool):
        return 4 if child else 5
    if isinstance(child, (int, float)):
        try:
            finite = math.isfinite(child)
        except OverflowError:
            finite = False
        if not finite:
            raise WorkerSdkError("LLM execution context contains an out-of-range number")
        return _llm_context_number_size(child)
    try:
        return len(json.dumps(child, ensure_ascii=False).encode("utf-8"))
    except UnicodeEncodeError as error:
        raise WorkerSdkError("LLM execution context contains an unpaired UTF-16 surrogate") from error


def _llm_context_container_size(child: dict | list, depth: int, pending: list[tuple[Any, int]]) -> int:
    if depth > 64:
        raise WorkerSdkError("LLM execution context exceeds 64 container levels")
    if isinstance(child, dict):
        pending.extend((key, depth + 1) for key in child)
    size = 2 + max(0, len(child) - 1) + (len(child) if isinstance(child, dict) else 0)
    children = child.values() if isinstance(child, dict) else child
    pending.extend((item, depth + 1) for item in children)
    return size


def _llm_application_execution_context(invocation: Any) -> LlmApplicationExecutionContext | None:
    if not invocation.HasField("execution_context"):
        return None
    raw = invocation.execution_context.json
    try:
        value = _protocol.unpack_llm_context(raw)
    except (ValueError, RecursionError) as error:
        raise WorkerSdkError(str(error)) from error
    if (
        not isinstance(value, dict)
        or value.keys() - {"data"}
        or ("data" in value and not isinstance(value["data"], dict))
    ):
        raise WorkerSdkError("invalid LLM application execution context")
    pending = [(value, 1)]
    remaining_bytes = 16_384
    while pending:
        child, depth = pending.pop()
        if isinstance(child, (dict, list)):
            size = _llm_context_container_size(child, depth, pending)
        else:
            size = _llm_context_scalar_size(child)
        remaining_bytes -= size
        if remaining_bytes < 0:
            raise WorkerSdkError("LLM execution context exceeds 16384 serialized bytes")
    return value


@dataclass(frozen=True)
class LlmExecutionContext:
    """Directional codec context for one LLM execution invocation.

    The identities describe the codecs selected when Relay created the managed
    invocation. Rewriting a request into another provider's wire format does
    not select a new codec; incompatible codec operations fail.
    """

    request_codec: LlmRequestContext
    response_codec: LlmResponseContext | None
    execution_context: LlmApplicationExecutionContext | None = field(default=None, repr=False)


def _codec_identity(codec: Any) -> LlmCodecIdentity:
    if codec is None:
        raise WorkerSdkError("missing codec identity")
    if not codec.kind:
        raise WorkerSdkError("missing codec reference namespace")
    return LlmCodecIdentity(codec.kind, codec.id if codec.HasField("id") else None)


def _llm_execution_context(
    invocation: runtime_pb.LlmExecutionInvocation | worker_pb.InvokeStreamRequest,
    runtime: "PluginRuntime",
    invocation_id: str,
    *,
    response_required: bool,
) -> LlmExecutionContext:
    if not invocation.HasField("request_codec"):
        raise WorkerSdkError("malformed LLM execution codec context: request context is missing")
    request = invocation.request_codec
    if not request.HasField("codec"):
        raise WorkerSdkError("malformed LLM execution codec context: request codec identity is missing")
    request_context = LlmRequestContext(
        codec=_codec_identity(request.codec),
        _runtime=runtime,
        _capability_id=request.capability_id if request.HasField("capability_id") else None,
        _invocation_id=invocation_id,
    )
    response_context: LlmResponseContext | None = None
    if isinstance(invocation, runtime_pb.LlmExecutionInvocation) and invocation.HasField("response_codec"):
        response = invocation.response_codec
        if not response.HasField("codec"):
            raise WorkerSdkError("malformed LLM execution codec context: response codec identity is missing")
        response_context = LlmResponseContext(
            codec=_codec_identity(response.codec),
            _runtime=runtime,
            _capability_id=response.capability_id if response.HasField("capability_id") else None,
            _invocation_id=invocation_id,
        )
    elif response_required:
        raise WorkerSdkError("malformed LLM execution codec context: response context is missing")
    return LlmExecutionContext(
        request_codec=request_context,
        response_codec=response_context,
        execution_context=_llm_application_execution_context(invocation),
    )


WORKER_PROTOCOL = _protocol.PACKAGE
_WORKER_MAX_MESSAGE_BYTES_ENV = "NEMO_RELAY_WORKER_MAX_MESSAGE_BYTES"
_HOST_LOSS_EXIT_DELAY_SECONDS = 2.0
_DEFAULT_WORKER_MAX_MESSAGE_BYTES = 4 * 1024 * 1024


def _worker_max_message_bytes() -> int:
    """Read a finite host-owned byte limit, rejecting invalid overrides at startup."""
    value = os.environ.get(_WORKER_MAX_MESSAGE_BYTES_ENV)
    if value is None:
        return _DEFAULT_WORKER_MAX_MESSAGE_BYTES
    # Keep this grammar and ceiling aligned with nemo-relay-worker-proto.
    if value.isascii() and value.isdecimal():
        try:
            limit = int(value)
        except ValueError:
            pass
        else:
            if 1 <= limit <= 2_147_483_647:
                return limit
    raise WorkerSdkError(f"{_WORKER_MAX_MESSAGE_BYTES_ENV} must be a decimal integer in 1..=2147483647")


def _worker_grpc_options(limit: int) -> tuple[tuple[str, int], ...]:
    """Apply the same finite cap to both directions of an execution RPC endpoint."""
    return (("grpc.max_receive_message_length", limit), ("grpc.max_send_message_length", limit))


METRIC_DATA_SCHEMA_NAME = "nemo.relay.metric_measurements"
METRIC_DATA_SCHEMA_VERSION = "1"
_UNREGISTERED = object()
_SCOPE_CONTEXT: contextvars.ContextVar[_BoundScopeContext | None] = contextvars.ContextVar(
    "nemo_relay_plugin_scope_context",
    default=None,
)


@dataclass(frozen=True)
class DataSchema:
    """Identify the schema of a mark's opaque data payload."""

    name: str
    version: str

    def __post_init__(self) -> None:
        """Validate required schema identity fields."""
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("data schema name must be a non-empty string")
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("data schema version must be a non-empty string")

    def to_json(self) -> dict[str, str]:
        """Return the canonical JSON representation."""
        return {"name": self.name, "version": self.version}


class LogSeverity(str, Enum):
    """Telemetry severity assigned to an exported mark log."""

    TRACE = "trace"
    DEBUG = "debug"
    INFO = "info"
    WARN = "warn"
    WARNING = "warn"
    ERROR = "error"


class EventCategory(str, Enum):
    """Well-known semantic categories for Relay events.

    Pass a string instead to preserve a producer-defined category that is not
    represented here.
    """

    AGENT = "agent"
    FUNCTION = "function"
    LLM = "llm"
    TOOL = "tool"
    RETRIEVER = "retriever"
    EMBEDDER = "embedder"
    RERANKER = "reranker"
    GUARDRAIL = "guardrail"
    EVALUATOR = "evaluator"
    CUSTOM = "custom"
    UNKNOWN = "unknown"


class MetricKind(str, Enum):
    """OpenTelemetry instrument kind recorded by a metric mark."""

    COUNTER = "counter"
    UP_DOWN_COUNTER = "up_down_counter"
    GAUGE = "gauge"
    HISTOGRAM = "histogram"


class MetricValueType(str, Enum):
    """Explicit numeric representation of a metric measurement value."""

    U64 = "u64"
    I64 = "i64"
    F64 = "f64"


class MetricMeasurement(TypedDict):
    """One recording operation in a Relay metric-measurement mark."""

    name: str
    kind: MetricKind | str
    value_type: MetricValueType | str
    value: int | float
    unit: NotRequired[str]
    description: NotRequired[str]
    attributes: NotRequired[dict[str, Json]]
    boundaries: NotRequired[list[float] | None]


class WorkerSdkError(Exception):
    """Report a worker SDK, host-call, or protocol error to plugin code.

    The SDK raises this exception when a host runtime call fails, a host
    response is malformed, a required worker setting is missing, or a local
    operation violates the worker protocol.
    """


# The host validates this marker against the current invocation's continuation.
_DOWNSTREAM_CONTINUATION_METADATA = "nemo-relay-downstream-continuation"


class _DownstreamError(WorkerSdkError):
    """Preserve origin when an unchanged continuation error is re-raised."""

    def __init__(self, original: WorkerSdkError, continuation_id: str) -> None:
        super().__init__(str(original))
        self.original = original
        self.continuation_id = continuation_id


def _optimization_object(value: Json, field_name: str) -> Mapping[str, Json]:
    if not isinstance(value, Mapping):
        raise WorkerSdkError(f"optimization contribution {field_name} must be a JSON object")
    return value


def _optimization_string(value: Json, field_name: str) -> str:
    if not isinstance(value, str):
        raise WorkerSdkError(f"optimization contribution {field_name} must be a string")
    return value


def _optimization_optional_string(value: Json, field_name: str) -> str | None:
    if value is None:
        return None
    return _optimization_string(value, field_name)


def _optimization_optional_u64(value: Json, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int) or value < 0 or value > 2**64 - 1:
        raise WorkerSdkError(f"optimization contribution {field_name} must be an unsigned 64-bit integer")
    return value


def _sdk_version() -> str:
    try:
        return metadata.version("nemo-relay-plugin")
    except metadata.PackageNotFoundError:
        pyproject_path = Path(__file__).resolve().parents[2] / "pyproject.toml"
        try:
            project = tomllib.loads(pyproject_path.read_text(encoding="utf-8")).get("project")
        except (OSError, tomllib.TOMLDecodeError):
            return "0+unknown"
        if isinstance(project, dict):
            version = project.get("version")
            if isinstance(version, str) and version:
                return version
        return "0+unknown"


_SDK_VERSION = _sdk_version()


class DiagnosticLevel(str, Enum):
    """Identify the severity of a plugin configuration diagnostic.

    Attributes:
        WARNING: Report a non-blocking configuration problem.
        ERROR: Report a configuration problem that blocks activation.
    """

    WARNING = "warning"
    ERROR = "error"


@dataclass(slots=True)
class ConfigDiagnostic:
    """Describe one problem found while validating plugin configuration.

    Args:
        level: Diagnostic severity. Use :class:`DiagnosticLevel` or the
            equivalent ``"warning"`` or ``"error"`` string.
        code: Stable, plugin-defined machine-readable diagnostic code.
        message: Human-readable explanation of the problem.
        component: Optional component or plugin identifier associated with the
            problem.
        field: Optional configuration field associated with the problem.
    """

    level: DiagnosticLevel | str
    code: str
    message: str
    component: str | None = None
    field: str | None = None

    def to_json(self) -> dict[str, Any]:
        """Convert the diagnostic to its Relay JSON representation.

        Returns:
            A JSON object containing required fields and any populated optional
            fields. Enum severity values are converted to strings.

        Raises:
            WorkerSdkError: The severity or another diagnostic field is
                invalid.
        """
        return _normalize_diagnostic(asdict(self))


@dataclass(slots=True)
class PendingMarkSpec:
    """Describe a mark Relay emits under a managed lifecycle scope."""

    name: str
    category: EventCategory | str | None = None
    category_profile: Json | None = None
    data: Json | None = None
    metadata: Json | None = None
    data_schema: DataSchema | Mapping[str, Json] | None = None
    severity: LogSeverity | str | None = None

    def to_json(self) -> dict[str, Json]:
        """Convert this pending mark to its canonical JSON object."""
        if not isinstance(self.name, str):
            raise WorkerSdkError("pending mark name must be a string")
        if self.category is not None and not isinstance(self.category, str):
            raise WorkerSdkError("pending mark category must be a string or None")
        severity = _log_severity_value(self.severity)
        encoded = asdict(self)
        encoded["data_schema"] = _data_schema_json(self.data_schema)
        encoded["severity"] = severity or None
        return encoded


@dataclass(slots=True)
class LlmOptimizationDataSchema:
    """Identify the schema of an opaque optimization contribution payload."""

    name: str
    version: str

    def to_json(self) -> dict[str, Json]:
        """Convert the schema tag to its canonical wire representation."""
        return {"name": self.name, "version": self.version}

    @classmethod
    def from_json(cls, value: Mapping[str, Json]) -> LlmOptimizationDataSchema:
        """Decode a canonical schema tag."""
        return cls(
            name=_optimization_string(value.get("name"), "payload_schema.name"),
            version=_optimization_string(value.get("version"), "payload_schema.version"),
        )


@dataclass(slots=True)
class LlmOptimizationModel:
    """Identify one model for optimization accounting and repricing."""

    model: str
    provider: str | None = None

    def to_json(self) -> dict[str, Json]:
        """Convert the model identity to canonical JSON."""
        value: dict[str, Json] = {"model": self.model}
        if self.provider is not None:
            value["provider"] = self.provider
        return value

    @classmethod
    def from_json(cls, value: Mapping[str, Json]) -> LlmOptimizationModel:
        """Decode a canonical model identity."""
        return cls(
            model=_optimization_string(value.get("model"), "model"),
            provider=_optimization_optional_string(value.get("provider"), "provider"),
        )


@dataclass(slots=True)
class LlmOptimizationModelTransition:
    """Describe the counterfactual and effective models for one optimization."""

    baseline: LlmOptimizationModel | None = None
    effective: LlmOptimizationModel | None = None

    def to_json(self) -> dict[str, Json]:
        """Convert the model transition to canonical JSON."""
        value: dict[str, Json] = {}
        if self.baseline is not None:
            value["baseline"] = self.baseline.to_json()
        if self.effective is not None:
            value["effective"] = self.effective.to_json()
        return value

    @classmethod
    def from_json(cls, value: Mapping[str, Json]) -> LlmOptimizationModelTransition:
        """Decode a canonical model transition."""
        baseline = value.get("baseline")
        effective = value.get("effective")
        return cls(
            baseline=(
                LlmOptimizationModel.from_json(_optimization_object(baseline, "model_transition.baseline"))
                if baseline is not None
                else None
            ),
            effective=(
                LlmOptimizationModel.from_json(_optimization_object(effective, "model_transition.effective"))
                if effective is not None
                else None
            ),
        )


@dataclass(slots=True)
class LlmOptimizationTokens:
    """Retain token evidence independently from monetary pricing."""

    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cache_read_tokens: int | None = None
    cache_write_tokens: int | None = None
    total_tokens: int | None = None

    def to_json(self) -> dict[str, Json]:
        """Convert populated token fields to canonical JSON."""
        return {
            name: value
            for name, value in (
                ("prompt_tokens", self.prompt_tokens),
                ("completion_tokens", self.completion_tokens),
                ("cache_read_tokens", self.cache_read_tokens),
                ("cache_write_tokens", self.cache_write_tokens),
                ("total_tokens", self.total_tokens),
            )
            if value is not None
        }

    @classmethod
    def from_json(cls, value: Mapping[str, Json]) -> LlmOptimizationTokens:
        """Decode canonical token evidence."""
        return cls(
            prompt_tokens=_optimization_optional_u64(value.get("prompt_tokens"), "prompt_tokens"),
            completion_tokens=_optimization_optional_u64(value.get("completion_tokens"), "completion_tokens"),
            cache_read_tokens=_optimization_optional_u64(value.get("cache_read_tokens"), "cache_read_tokens"),
            cache_write_tokens=_optimization_optional_u64(value.get("cache_write_tokens"), "cache_write_tokens"),
            total_tokens=_optimization_optional_u64(value.get("total_tokens"), "total_tokens"),
        )


class LlmOptimizationEvidenceQuality(str, Enum):
    """Classify token evidence as directly observed or estimated."""

    OBSERVED = "observed"
    ESTIMATED = "estimated"


@dataclass(slots=True)
class LlmOptimizationTokenImpact:
    """Describe baseline, effective, and explicitly saved token evidence."""

    baseline: LlmOptimizationTokens | None = None
    effective: LlmOptimizationTokens | None = None
    saved: LlmOptimizationTokens | None = None
    quality: LlmOptimizationEvidenceQuality | str | None = None
    estimation_method: str | None = None

    def to_json(self) -> dict[str, Json]:
        """Convert the token impact to canonical JSON."""
        value: dict[str, Json] = {}
        if self.baseline is not None:
            value["baseline"] = self.baseline.to_json()
        if self.effective is not None:
            value["effective"] = self.effective.to_json()
        if self.saved is not None:
            value["saved"] = self.saved.to_json()
        if self.quality is not None:
            value["quality"] = self.quality.value if isinstance(self.quality, Enum) else self.quality
        if self.estimation_method is not None:
            value["estimation_method"] = self.estimation_method
        return value

    @classmethod
    def from_json(cls, value: Mapping[str, Json]) -> LlmOptimizationTokenImpact:
        """Decode a canonical token impact."""

        def tokens(name: str) -> LlmOptimizationTokens | None:
            item = value.get(name)
            if item is None:
                return None
            return LlmOptimizationTokens.from_json(_optimization_object(item, f"token_impact.{name}"))

        quality = value.get("quality")
        if quality is not None:
            quality_string = _optimization_string(quality, "token_impact.quality")
            try:
                quality = LlmOptimizationEvidenceQuality(quality_string)
            except ValueError:
                quality = quality_string
        return cls(
            baseline=tokens("baseline"),
            effective=tokens("effective"),
            saved=tokens("saved"),
            quality=quality,
            estimation_method=_optimization_optional_string(
                value.get("estimation_method"), "token_impact.estimation_method"
            ),
        )


@dataclass(slots=True)
class LlmOptimizationContribution:
    """One plugin's lossless, forward-compatible optimization evidence."""

    producer: str
    kind: str
    applied: bool = False
    id: str | None = None
    sequence: int | None = None
    model_transition: LlmOptimizationModelTransition | None = None
    token_impact: LlmOptimizationTokenImpact | None = None
    payload_schema: LlmOptimizationDataSchema | None = None
    payload: Json | None = None
    extra: dict[str, Json] = field(default_factory=dict)

    INPUT_COMPRESSION = "input_compression"
    MODEL_ROUTING = "model_routing"

    def to_json(self) -> dict[str, Json]:
        """Convert this contribution while flattening unknown top-level fields."""
        if self.payload is not None and self.payload_schema is None:
            raise WorkerSdkError("optimization contribution payload requires payload_schema")
        known_fields = {
            "id",
            "sequence",
            "producer",
            "kind",
            "applied",
            "model_transition",
            "token_impact",
            "payload_schema",
            "payload",
        }
        value = {name: item for name, item in self.extra.items() if name not in known_fields}
        value.update({"producer": self.producer, "kind": self.kind, "applied": self.applied})
        if self.id is not None:
            value["id"] = self.id
        if self.sequence is not None:
            value["sequence"] = self.sequence
        if self.model_transition is not None:
            value["model_transition"] = self.model_transition.to_json()
        if self.token_impact is not None:
            value["token_impact"] = self.token_impact.to_json()
        if self.payload_schema is not None:
            value["payload_schema"] = self.payload_schema.to_json()
        if self.payload is not None:
            value["payload"] = self.payload
        return value

    @classmethod
    def from_json(cls, value: Mapping[str, Json]) -> LlmOptimizationContribution:
        """Decode all known fields and retain unknown top-level fields in ``extra``."""
        value = _optimization_object(value, "value")
        known = {
            "id",
            "sequence",
            "producer",
            "kind",
            "applied",
            "model_transition",
            "token_impact",
            "payload_schema",
            "payload",
        }
        transition = value.get("model_transition")
        impact = value.get("token_impact")
        schema = value.get("payload_schema")
        applied = value.get("applied", False)
        if not isinstance(applied, bool):
            raise WorkerSdkError("optimization contribution applied must be a boolean")
        contribution = cls(
            id=_optimization_optional_string(value.get("id"), "id"),
            sequence=_optimization_optional_u64(value.get("sequence"), "sequence"),
            producer=_optimization_string(value.get("producer"), "producer"),
            kind=_optimization_string(value.get("kind"), "kind"),
            applied=applied,
            model_transition=(
                LlmOptimizationModelTransition.from_json(_optimization_object(transition, "model_transition"))
                if transition is not None
                else None
            ),
            token_impact=(
                LlmOptimizationTokenImpact.from_json(_optimization_object(impact, "token_impact"))
                if impact is not None
                else None
            ),
            payload_schema=(
                LlmOptimizationDataSchema.from_json(_optimization_object(schema, "payload_schema"))
                if schema is not None
                else None
            ),
            payload=value.get("payload"),
            extra={name: item for name, item in value.items() if name not in known},
        )
        if contribution.payload is not None and contribution.payload_schema is None:
            raise WorkerSdkError("optimization contribution payload requires payload_schema")
        return contribution


@dataclass(slots=True)
class LlmRequestInterceptOutcome:
    """Canonical result returned by a Python worker LLM request intercept."""

    request: LlmRequest
    annotated_request: AnnotatedLlmRequest | None = None
    pending_marks: list[PendingMarkSpec] = field(default_factory=list)
    optimization_contributions: list[LlmOptimizationContribution] = field(default_factory=list)

    def to_json(self) -> dict[str, Json]:
        """Convert this outcome to the canonical worker-envelope payload."""
        if not isinstance(self.request, dict):
            raise WorkerSdkError("LLM request intercept outcome request must be a JSON object")
        if self.annotated_request is not None and not isinstance(self.annotated_request, dict):
            raise WorkerSdkError("LLM request intercept outcome annotated_request must be a JSON object or None")
        marks = []
        for mark in self.pending_marks:
            if not isinstance(mark, PendingMarkSpec):
                raise WorkerSdkError("LLM request intercept outcome pending_marks must contain PendingMarkSpec values")
            marks.append(mark.to_json())
        contributions = []
        for contribution in self.optimization_contributions:
            if not isinstance(contribution, LlmOptimizationContribution):
                raise WorkerSdkError(
                    "LLM request intercept outcome optimization_contributions must contain "
                    "LlmOptimizationContribution values"
                )
            contributions.append(contribution.to_json())
        return {
            "request": self.request,
            "annotated_request": self.annotated_request,
            "pending_marks": marks,
            "optimization_contributions": contributions,
        }


class _ApplicationExecutionContextSnapshot:
    """Copy one tool context while sharing its serialized-byte budget."""

    def __init__(self) -> None:
        self._remaining_bytes = 16_384

    def _charge(self, amount: int) -> None:
        self._remaining_bytes -= amount
        if self._remaining_bytes < 0:
            raise WorkerSdkError("tool execution context exceeds 16384 serialized bytes")

    def _encoded_string(self, text: str) -> str:
        if len(text) > self._remaining_bytes:
            raise WorkerSdkError("tool execution context exceeds 16384 serialized bytes")
        try:
            self._charge(len(json.dumps(text, ensure_ascii=False).encode("utf-8")))
        except UnicodeError as error:
            raise WorkerSdkError("invalid application execution context") from error
        return str.__str__(text)

    def _snapshot_integer(self, item: int) -> int:
        if (int.bit_length(item) + 3) // 4 > self._remaining_bytes:
            raise WorkerSdkError("tool execution context exceeds 16384 serialized bytes")
        number = int.__int__(item)
        try:
            self._charge(len(str(number)))
        except (ValueError, OverflowError) as error:
            raise WorkerSdkError("invalid application execution context") from error
        return number

    def _snapshot_float(self, item: Any) -> float:
        number = float.__float__(item)
        if not math.isfinite(number):
            raise WorkerSdkError("invalid application execution context")
        # Both serializers use shortest-roundtrip digits. Rust uses fixed
        # notation at exponent -5 and unpadded scientific exponents elsewhere.
        text = repr(number)
        if "e" in text:
            mantissa, exponent_text = text.split("e")
            exponent = int(exponent_text)
            if exponent == -5:
                sign = "-" if mantissa.startswith("-") else ""
                digits = mantissa.lstrip("-").replace(".", "")
                text = sign + "0.0000" + digits
            else:
                text = f"{mantissa}e{exponent:+d}"
        self._charge(len(text))
        return number

    def _snapshot_container(self, item: dict | list, depth: int) -> Any:
        if isinstance(item, dict):
            result = {}
            for index, (key, child) in enumerate(item.items()):
                if not isinstance(key, str):
                    raise WorkerSdkError("invalid application execution context")
                self._charge(1 + (index > 0))
                key = self._encoded_string(key)
                result[key] = self.snapshot(child, depth)
            return result
        result_list = []
        for index, child in enumerate(item):
            self._charge(index > 0)
            result_list.append(self.snapshot(child, depth))
        return result_list

    def snapshot(self, item: object, parent_depth: int) -> Any:
        if isinstance(item, (dict, list)):
            depth = parent_depth + 1
            if depth > 64:
                raise WorkerSdkError("tool execution context exceeds 64 container levels")
            self._charge(2)
            if len(item) > self._remaining_bytes + 1:
                raise WorkerSdkError("tool execution context exceeds 16384 serialized bytes")
            return self._snapshot_container(item, depth)
        if isinstance(item, str):
            return self._encoded_string(item)
        if item is None:
            self._charge(4)
            return None
        if isinstance(item, bool):
            self._charge(4 if item else 5)
            return item
        if isinstance(item, int):
            return self._snapshot_integer(item)
        if isinstance(item, float):
            return self._snapshot_float(item)
        raise WorkerSdkError("invalid application execution context")


def _validate_application_execution_context(value: object) -> ApplicationExecutionContext:
    """Validate and snapshot context using the Rust serializer's byte budget."""
    if not isinstance(value, dict):
        raise WorkerSdkError("tool execution context must be an object")
    copied = _ApplicationExecutionContextSnapshot().snapshot(value, 0)
    if any(key != "data" for key in copied) or ("data" in copied and not isinstance(copied["data"], dict)):
        raise WorkerSdkError("invalid application execution context")
    return cast(ApplicationExecutionContext, copied)


def _application_execution_context_from_proto(value: Any) -> ApplicationExecutionContext:
    """Decode Relay's concrete context without interpreting application data."""
    try:
        _protocol.preflight_application_execution_context(value)
    except ValueError as error:
        raise WorkerSdkError(str(error)) from error
    if value.HasField("data"):
        return {"data": _decode_payload(value.data, "tool execution context data")}
    return {}


@dataclass(frozen=True, slots=True)
class ToolExecutionContext:
    """Per-call context provided to a tool execution intercept.

    ``tool_call_id`` is the provider-issued correlation identifier recorded on
    the managed tool call, or ``None`` when the call did not record one. It lets
    an intercept that completes execution without calling
    :meth:`ToolNext.call` associate its result with the originating tool call.

    ``execution_context`` is structured application context, separate from tool arguments
    and event metadata; it grants no authority. Construction snapshots it and
    each read returns a defensive copy. Standard ``dataclasses.replace()`` can
    preserve, replace or clear it without sharing mutable context data.
    """

    tool_name: str
    args: Json
    tool_call_id: str | None = None
    execution_context: ApplicationExecutionContext | None = field(default=None, repr=False)

    def __post_init__(self) -> None:
        # Read the stored value directly: the public getter returns a copy.
        supplied = object.__getattribute__(self, "execution_context")
        snapshot = _validate_application_execution_context(supplied) if supplied is not None else None
        object.__setattr__(self, "execution_context", snapshot)

    def __getattribute__(self, name: str) -> Any:
        """Return an independent snapshot when inspecting execution context."""
        value = object.__getattribute__(self, name)
        # Keep this a real constructor/dataclass field so dataclasses.replace()
        # can preserve or replace it. Only this field needs copy-on-read;
        # existing business arguments retain their original access semantics.
        return copy.deepcopy(value) if name == "execution_context" else value


@dataclass(slots=True)
class ToolExecutionResult:
    """Canonical application-visible result of tool execution."""

    result: Json
    annotation: Json | None = None

    def to_json(self) -> dict[str, Json]:
        """Convert this result to its canonical JSON representation."""
        payload: dict[str, Json] = {"result": self.result}
        if self.annotation is not None:
            payload["annotation"] = self.annotation
        return payload

    @classmethod
    def from_json(cls, value: Json) -> "ToolExecutionResult":
        """Decode and validate a canonical JSON representation."""
        if not isinstance(value, dict) or "result" not in value:
            raise WorkerSdkError("tool execution result must be an object with a result field")
        return cls(result=value["result"], annotation=value.get("annotation"))


@dataclass(slots=True)
class ToolExecutionInterceptOutcome:
    """Canonical result returned by a Python worker tool execution intercept."""

    result: Json
    pending_marks: list[PendingMarkSpec] = field(default_factory=list)
    annotation: Json | None = field(default=None, kw_only=True)

    def to_json(self) -> dict[str, Json]:
        """Convert this outcome to its canonical JSON representation."""
        marks = []
        for mark in self.pending_marks:
            if not isinstance(mark, PendingMarkSpec):
                raise WorkerSdkError(
                    "tool execution intercept outcome pending_marks must contain PendingMarkSpec values"
                )
            marks.append(mark.to_json())
        payload: dict[str, Json] = {
            "result": self.result,
            "pending_marks": marks,
        }
        if self.annotation is not None:
            payload["annotation"] = self.annotation
        return payload


def _normalize_diagnostic(value: Mapping[str, Any]) -> dict[str, Any]:
    try:
        level = DiagnosticLevel(value.get("level")).value
    except (TypeError, ValueError) as exc:
        raise WorkerSdkError("diagnostic level must be 'warning' or 'error'") from exc

    code = value.get("code")
    if not isinstance(code, str):
        raise WorkerSdkError("diagnostic code must be a string")
    message = value.get("message")
    if not isinstance(message, str):
        raise WorkerSdkError("diagnostic message must be a string")

    normalized: dict[str, Any] = {
        "level": level,
        "code": code,
        "message": message,
    }
    for field_name in ("component", "field"):
        field_value = value.get(field_name)
        if field_value is None:
            continue
        if not isinstance(field_value, str):
            raise WorkerSdkError(f"diagnostic {field_name} must be a string")
        normalized[field_name] = field_value
    return normalized


class ScopeType(str, Enum):
    """Identify the semantic category of a Relay execution scope.

    Attributes:
        AGENT: Agent execution.
        FUNCTION: General function execution.
        TOOL: Tool execution.
        LLM: LLM execution.
        RETRIEVER: Retrieval execution.
        EMBEDDER: Embedding execution.
        RERANKER: Reranking execution.
        GUARDRAIL: Guardrail execution.
        EVALUATOR: Evaluation execution.
        CUSTOM: Plugin-defined execution.
        UNKNOWN: Execution with no known semantic category.
    """

    AGENT = "agent"
    FUNCTION = "function"
    TOOL = "tool"
    LLM = "llm"
    RETRIEVER = "retriever"
    EMBEDDER = "embedder"
    RERANKER = "reranker"
    GUARDRAIL = "guardrail"
    EVALUATOR = "evaluator"
    CUSTOM = "custom"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class ScopeStackEntry:
    """Canonical scope UUID and semantic type from the visible stack."""

    scope_id: str
    scope_type: ScopeType


@dataclass(frozen=True, slots=True)
class ScopeStackSnapshot:
    """Detached root-to-top entries including implicit and synthetic roots."""

    scopes: list[ScopeStackEntry]


@dataclass(frozen=True, slots=True)
class _BoundScopeContext:
    scope_stack_id: str
    parent_scope_id: str | None = None

    def __post_init__(self) -> None:
        if not self.scope_stack_id:
            raise WorkerSdkError("scope_stack_id must not be empty")
        if self.parent_scope_id == "":
            raise WorkerSdkError("parent_scope_id must not be empty")


class WorkerPlugin:
    """Define the validation and registration contract for a worker plugin.

    Subclass ``WorkerPlugin``, set :attr:`plugin_id`, and implement
    :meth:`register`. The Relay host calls :meth:`validate` before registration
    for each enabled component. Implementations may define either lifecycle
    method synchronously or asynchronously.

    Attributes:
        plugin_id: Stable plugin identifier. It must match ``plugin.id`` in
            ``relay-plugin.toml`` and must not be empty.
        allows_multiple_components: Whether Relay can install this activation's
            registered behavior plan for more than one namespaced component.
            One worker activation still has one configuration and one
            successful ``Register`` call.
    """

    plugin_id: str = ""
    allows_multiple_components: bool = False

    def validate(
        self,
        config: Json,
    ) -> list[ConfigDiagnostic | dict[str, Any]] | Awaitable[list[ConfigDiagnostic | dict[str, Any]]]:
        """Validate one component configuration before registration.

        Args:
            config: JSON configuration from the dynamic plugin record.

        Returns:
            Diagnostics describing configuration warnings or errors. Return an
            empty list when the configuration is valid. Error diagnostics block
            activation. Asynchronous implementations return the diagnostics
            from their coroutine.

        Raises:
            Exception: Any exception becomes a structured validation failure
                returned to the Relay host.
        """
        del config
        return []

    def register(self, ctx: PluginContext, config: Json) -> None | Awaitable[None]:
        """Register plugin callbacks for one component configuration.

        Args:
            ctx: Component-scoped context used to register subscribers,
                guardrails, and intercepts and to access the host runtime.
            config: JSON configuration from the dynamic plugin record.

        Raises:
            Exception: Any exception aborts registration. The Relay host rolls
                back registrations from the failed activation.

        Note:
            Asynchronous implementations may await setup before registering
            callbacks on ``ctx``.
        """
        del ctx, config
        raise NotImplementedError("WorkerPlugin.register must be implemented")


class _SupportsWorkerPlugin(Protocol):
    plugin_id: str
    allows_multiple_components: bool

    def validate(
        self,
        config: Json,
    ) -> list[ConfigDiagnostic | dict[str, Any]] | Awaitable[list[ConfigDiagnostic | dict[str, Any]]]: ...

    def register(self, ctx: PluginContext, config: Json) -> None | Awaitable[None]: ...


SubscriberCallback: TypeAlias = Callable[[Event], None | Awaitable[None]]
EventMetadataInjectorCallback: TypeAlias = Callable[[Event], dict[str, Json] | Awaitable[dict[str, Json]]]
EventSanitizeCallback: TypeAlias = Callable[
    [Event, EventSanitizeFields],
    EventSanitizeFields | Awaitable[EventSanitizeFields],
]
ToolSanitizeCallback: TypeAlias = Callable[[str, Json], Json | Awaitable[Json]]
ToolConditionalCallback: TypeAlias = Callable[[str, Json], str | None | Awaitable[str | None]]
ConditionalMiddlewareCallback: TypeAlias = Callable[
    [set[RuntimeRegistrationKind], str], str | None | Awaitable[str | None]
]
ToolRequestCallback: TypeAlias = Callable[[str, Json], Json | Awaitable[Json]]
ToolExecutionCallback: TypeAlias = Callable[
    ["ToolExecutionContext", "ToolNext"],
    ToolExecutionInterceptOutcome | Awaitable[ToolExecutionInterceptOutcome],
]
LlmSanitizeRequestCallback: TypeAlias = Callable[
    [LlmRequest, LlmSanitizeRequestContext], LlmRequest | None | Awaitable[LlmRequest | None]
]
LlmSanitizeResponseCallback: TypeAlias = Callable[
    [Json, LlmSanitizeResponseContext], Json | None | Awaitable[Json | None]
]
LlmConditionalCallback: TypeAlias = Callable[[LlmRequest], str | None | Awaitable[str | None]]
LlmRequestCallback: TypeAlias = Callable[
    [str, LlmRequest, AnnotatedLlmRequest | None],
    LlmRequestInterceptOutcome | Awaitable[LlmRequestInterceptOutcome],
]
LlmExecutionCallback: TypeAlias = Callable[[str, LlmRequest, LlmExecutionContext, "LlmNext"], Json | Awaitable[Json]]
LlmStreamExecutionCallback: TypeAlias = Callable[
    [str, LlmRequest, LlmExecutionContext, "LlmStreamNext"],
    Iterable[Json] | AsyncIterator[Json] | Awaitable[Iterable[Json] | AsyncIterator[Json]],
]


@dataclass(slots=True)
class _Handlers:
    registrations: list[Any]
    conditional_middleware_guardrails: list[Any]
    conditional_middleware_callbacks: dict[str, ConditionalMiddlewareCallback]
    subscribers: dict[str, SubscriberCallback]
    event_metadata_injectors: dict[str, EventMetadataInjectorCallback]
    mark_sanitizers: dict[str, EventSanitizeCallback]
    scope_start_sanitizers: dict[str, EventSanitizeCallback]
    scope_end_sanitizers: dict[str, EventSanitizeCallback]
    tool_sanitize_requests: dict[str, ToolSanitizeCallback]
    tool_sanitize_responses: dict[str, ToolSanitizeCallback]
    tool_conditionals: dict[str, ToolConditionalCallback]
    tool_requests: dict[str, ToolRequestCallback]
    tool_executions: dict[str, ToolExecutionCallback]
    llm_sanitize_requests: dict[str, LlmSanitizeRequestCallback]
    llm_sanitize_responses: dict[str, LlmSanitizeResponseCallback]
    llm_conditionals: dict[str, LlmConditionalCallback]
    traffic_checks: dict[str, Callable[[dict[str, Json]], dict[str, Json] | Awaitable[dict[str, Json]]]]
    llm_requests: dict[str, LlmRequestCallback]
    llm_executions: dict[str, LlmExecutionCallback]
    llm_stream_executions: dict[str, LlmStreamExecutionCallback]

    @classmethod
    def empty(cls) -> _Handlers:
        return cls(
            registrations=[],
            conditional_middleware_guardrails=[],
            conditional_middleware_callbacks={},
            subscribers={},
            event_metadata_injectors={},
            mark_sanitizers={},
            scope_start_sanitizers={},
            scope_end_sanitizers={},
            tool_sanitize_requests={},
            tool_sanitize_responses={},
            tool_conditionals={},
            tool_requests={},
            tool_executions={},
            llm_sanitize_requests={},
            llm_sanitize_responses={},
            llm_conditionals={},
            traffic_checks={},
            llm_requests={},
            llm_executions={},
            llm_stream_executions={},
        )


class PluginContext:
    """Register component-scoped callbacks and access the Relay host runtime.

    Registrations form a declarative activation plan installed and executed by
    the Relay host. Scope-local middleware lifetime, merged priority ordering,
    and ``break_chain`` behavior belong to the host runtime; pushing a scope
    through :class:`PluginRuntime` does not make later registrations scope-local.

    The SDK creates this context and passes it to :meth:`WorkerPlugin.register`.
    Plugin authors normally do not construct it directly. Registration names
    need to be unique only within a registration surface; the Relay host
    qualifies them with the plugin component identity.

    Args:
        runtime: Host runtime handle. ``None`` is supported for constructing a
            context without host access, primarily for tests.
    """

    _EVENT_SANITIZER_HANDLER_ATTRIBUTES: ClassVar[dict[int, str]] = {
        common_pb.REGISTRATION_SURFACE_MARK_SANITIZE_GUARDRAIL: "mark_sanitizers",
        common_pb.REGISTRATION_SURFACE_SCOPE_SANITIZE_START_GUARDRAIL: "scope_start_sanitizers",
        common_pb.REGISTRATION_SURFACE_SCOPE_SANITIZE_END_GUARDRAIL: "scope_end_sanitizers",
    }
    _LLM_HANDLER_ATTRIBUTES: ClassVar[frozenset[int]] = frozenset(
        {
            common_pb.REGISTRATION_SURFACE_LLM_SANITIZE_REQUEST_GUARDRAIL,
            common_pb.REGISTRATION_SURFACE_LLM_SANITIZE_RESPONSE_GUARDRAIL,
            common_pb.REGISTRATION_SURFACE_LLM_CONDITIONAL_EXECUTION_GUARDRAIL,
            common_pb.REGISTRATION_SURFACE_LLM_REQUEST_INTERCEPT,
            common_pb.REGISTRATION_SURFACE_LLM_EXECUTION_INTERCEPT,
        }
    )

    def __init__(self, runtime: PluginRuntime | None = None, *, relay_version: str | None = None) -> None:
        self._relay_version = relay_version
        self._runtime = runtime
        self._handlers = _Handlers.empty()
        self._restored_middleware_gates: tuple[RestoredMiddlewareGate, ...] = ()

    @property
    def openshell(self) -> openshell_hooks.Registration:
        """Access this component's OpenShell hook registrations."""
        return openshell_hooks.Registration(self._register_openshell_check)

    @property
    def relay_version(self) -> str | None:
        """Return the host build version supplied during the worker handshake."""
        return self._relay_version

    @property
    def restored_middleware_gates(self) -> tuple[RestoredMiddlewareGate, ...]:
        """Return inherited gates that need a callback or removal during recovery."""
        return self._restored_middleware_gates

    @property
    def runtime(self) -> PluginRuntime:
        """Return the host runtime handle for event and scope operations.

        Returns:
            The runtime associated with this plugin activation.

        Raises:
            WorkerSdkError: The context was created without a runtime handle.
        """
        if self._runtime is None:
            raise WorkerSdkError("PluginContext has no runtime handle")
        return self._runtime

    def register_subscriber(self, name: str, callback: SubscriberCallback) -> None:
        """Register a callback that receives Relay events.

        Args:
            name: Component-local registration name.
            callback: Function called with one :data:`Event`. It can return
                ``None`` or an awaitable that resolves to ``None``.

        Callback errors:
            An exception becomes a structured worker invocation error.
        """
        self._push_registration(name, common_pb.REGISTRATION_SURFACE_SUBSCRIBER, 0, False)
        self._handlers.subscribers[name] = callback

    def register_conditional_middleware_guardrail(
        self,
        name: str,
        kinds: set[RuntimeRegistrationKind],
        registration_name: str,
        callback: ConditionalMiddlewareCallback,
    ) -> None:
        """Declare a callback-based gate installed with this activation."""
        self._handlers.conditional_middleware_guardrails.append(
            runtime_pb.ConditionalMiddlewareGuardrailRegistration(
                name=name,
                kinds=[_runtime_registration_surface(kind) for kind in kinds],
                registration_name=registration_name,
                callback=True,
            )
        )
        self._handlers.conditional_middleware_callbacks[name] = callback

    def register_event_metadata_injector(
        self,
        name: str,
        callback: EventMetadataInjectorCallback,
        *,
        priority: int = 0,
    ) -> None:
        """Register a callback that proposes additions to Event metadata.

        Args:
            name: Component-local registration name.
            callback: Function receiving a detached :data:`Event` snapshot and
                returning a flat metadata dictionary, directly or through an
                awaitable. Mutating the snapshot does not modify Relay's Event.
            priority: Execution order. Lower values run first.

        Callback errors:
            An exception becomes a structured worker invocation error. Relay
            omits this callback's additions and continues processing the Event.
        """
        self._push_registration(name, common_pb.REGISTRATION_SURFACE_EVENT_METADATA_INJECTOR, priority, False)
        self._handlers.event_metadata_injectors[name] = callback

    def _register_event_sanitizer(
        self,
        name: str,
        callback: EventSanitizeCallback,
        surface: common_pb.RegistrationSurface,
        priority: int,
    ) -> None:
        self._push_registration(name, surface, priority, False)
        handlers: dict[str, EventSanitizeCallback] = getattr(
            self._handlers,
            self._EVENT_SANITIZER_HANDLER_ATTRIBUTES[surface],
        )
        handlers[name] = callback

    def register_mark_sanitize_guardrail(
        self, name: str, callback: EventSanitizeCallback, *, priority: int = 0
    ) -> None:
        """Register a sanitizer for mark event observability fields.

        Args:
            name: Component-local registration name.
            callback: Function receiving the event and its observability fields.
                It can return sanitized fields directly or through an awaitable.
            priority: Execution order. Lower values run first.

        Callback errors:
            An exception becomes a structured worker invocation error.
        """
        self._register_event_sanitizer(
            name,
            callback,
            common_pb.REGISTRATION_SURFACE_MARK_SANITIZE_GUARDRAIL,
            priority,
        )

    def register_scope_sanitize_start_guardrail(
        self, name: str, callback: EventSanitizeCallback, *, priority: int = 0
    ) -> None:
        """Register a sanitizer for scope start event observability fields.

        Args:
            name: Component-local registration name.
            callback: Function receiving the event and its observability fields.
                It can return sanitized fields directly or through an awaitable.
            priority: Execution order. Lower values run first.

        Callback errors:
            An exception becomes a structured worker invocation error.
        """
        self._register_event_sanitizer(
            name,
            callback,
            common_pb.REGISTRATION_SURFACE_SCOPE_SANITIZE_START_GUARDRAIL,
            priority,
        )

    def register_scope_sanitize_end_guardrail(
        self, name: str, callback: EventSanitizeCallback, *, priority: int = 0
    ) -> None:
        """Register a sanitizer for scope end event observability fields.

        Args:
            name: Component-local registration name.
            callback: Function receiving the event and its observability fields.
                It can return sanitized fields directly or through an awaitable.
            priority: Execution order. Lower values run first.

        Callback errors:
            An exception becomes a structured worker invocation error.
        """
        self._register_event_sanitizer(
            name,
            callback,
            common_pb.REGISTRATION_SURFACE_SCOPE_SANITIZE_END_GUARDRAIL,
            priority,
        )

    def register_tool_sanitize_request_guardrail(
        self,
        name: str,
        callback: ToolSanitizeCallback,
        *,
        priority: int = 0,
    ) -> None:
        """Register a guardrail that sanitizes tool input for observability.

        Args:
            name: Component-local registration name.
            callback: Function receiving ``(tool_name, arguments)`` and
                returning the JSON recorded on the tool start event. The
                callback can return the value directly or through an awaitable.
                It does not change the arguments passed to the real tool.
            priority: Execution order. Lower values run first.
        """
        self._push_registration(name, common_pb.REGISTRATION_SURFACE_TOOL_SANITIZE_REQUEST_GUARDRAIL, priority, False)
        self._handlers.tool_sanitize_requests[name] = callback

    def register_tool_sanitize_response_guardrail(
        self,
        name: str,
        callback: ToolSanitizeCallback,
        *,
        priority: int = 0,
    ) -> None:
        """Register a guardrail that sanitizes tool output for observability.

        Args:
            name: Component-local registration name.
            callback: Function receiving ``(tool_name, result)`` and returning
                the JSON recorded on the tool end event. The callback can
                return the value directly or through an awaitable. It does not
                change the real tool result.
            priority: Execution order. Lower values run first.
        """
        self._push_registration(name, common_pb.REGISTRATION_SURFACE_TOOL_SANITIZE_RESPONSE_GUARDRAIL, priority, False)
        self._handlers.tool_sanitize_responses[name] = callback

    def register_tool_conditional_execution_guardrail(
        self,
        name: str,
        callback: ToolConditionalCallback,
        *,
        priority: int = 0,
    ) -> None:
        """Register a guardrail that can block tool execution.

        Args:
            name: Component-local registration name.
            callback: Function receiving ``(tool_name, arguments)``. Return
                ``None`` to allow execution or a string explaining why Relay
                must block it. The callback can return an awaitable.
            priority: Execution order. Lower values run first.
        """
        self._push_registration(
            name, common_pb.REGISTRATION_SURFACE_TOOL_CONDITIONAL_EXECUTION_GUARDRAIL, priority, False
        )
        self._handlers.tool_conditionals[name] = callback

    def register_tool_request_intercept(
        self,
        name: str,
        callback: ToolRequestCallback,
        *,
        priority: int = 0,
        break_chain: bool = False,
    ) -> None:
        """Register an intercept that rewrites tool arguments.

        Args:
            name: Component-local registration name.
            callback: Function receiving ``(tool_name, arguments)`` and
                returning replacement JSON arguments, directly or through an
                awaitable.
            priority: Execution order. Lower values run first.
            break_chain: Whether Relay skips later, lower-priority request
                intercepts after this callback runs.
        """
        self._push_registration(name, common_pb.REGISTRATION_SURFACE_TOOL_REQUEST_INTERCEPT, priority, break_chain)
        self._handlers.tool_requests[name] = callback

    def register_tool_execution_intercept(
        self,
        name: str,
        callback: ToolExecutionCallback,
        *,
        priority: int = 0,
    ) -> None:
        """Register middleware around real tool execution.

        Args:
            name: Component-local registration name.
            callback: Function receiving ``(context, next_call)``
                and returning :class:`ToolExecutionInterceptOutcome`, directly
                or through an awaitable. It can call :meth:`ToolNext.call`
                zero, one, or multiple times while the invocation is active.
            priority: Execution order. Lower values run first.
        """
        self._push_registration(name, common_pb.REGISTRATION_SURFACE_TOOL_EXECUTION_INTERCEPT, priority, False)
        self._handlers.tool_executions[name] = callback

    def register_llm_sanitize_request_guardrail(
        self,
        name: str,
        callback: LlmSanitizeRequestCallback,
        *,
        priority: int = 0,
    ) -> None:
        """Register a guardrail that sanitizes an LLM request for observability.

        Args:
            name: Component-local registration name.
            callback: Function receiving ``(request, context)`` and returning
                the request recorded on the LLM start event, directly or
                through an awaitable. Return ``None`` to omit observability.
            priority: Execution order. Lower values run first.
        """
        self._push_registration(name, common_pb.REGISTRATION_SURFACE_LLM_SANITIZE_REQUEST_GUARDRAIL, priority, False)
        self._handlers.llm_sanitize_requests[name] = callback

    def register_llm_sanitize_response_guardrail(
        self,
        name: str,
        callback: LlmSanitizeResponseCallback,
        *,
        priority: int = 0,
    ) -> None:
        """Register a guardrail that sanitizes an LLM response for observability.

        Args:
            name: Component-local registration name.
            callback: Function receiving ``(response, context)`` and returning
                the value recorded on the LLM end event, directly or through an
                awaitable. Return ``None`` to omit observability.
            priority: Execution order. Lower values run first.
        """
        self._push_registration(name, common_pb.REGISTRATION_SURFACE_LLM_SANITIZE_RESPONSE_GUARDRAIL, priority, False)
        self._handlers.llm_sanitize_responses[name] = callback

    def register_llm_conditional_execution_guardrail(
        self,
        name: str,
        callback: LlmConditionalCallback,
        *,
        priority: int = 0,
    ) -> None:
        """Register a guardrail that can block LLM execution.

        Args:
            name: Component-local registration name.
            callback: Function receiving an :data:`LlmRequest`. Return ``None``
                to allow execution or a string explaining why Relay must block
                it. The callback can return an awaitable.
            priority: Execution order. Lower values run first.
        """
        self._push_registration(
            name, common_pb.REGISTRATION_SURFACE_LLM_CONDITIONAL_EXECUTION_GUARDRAIL, priority, False
        )
        self._handlers.llm_conditionals[name] = callback

    def _register_openshell_check(
        self,
        name: str,
        callback: Callable[[dict[str, Json]], dict[str, Json] | Awaitable[dict[str, Json]]],
    ) -> None:
        """Register a named check for an external traffic hook.

        The check receives context, a phase-tagged event, and evaluation-local
        state. Return a decision and optional state. Use `bytes(event["data"])`
        to recover the original octets of a body, chunk, or binary message.
        For an HTTP model request, return `inspect_model_request` at preflight
        and inspect the buffered body's `model` result. At WebSocket upgrade on
        `/v1/responses`, the same decision decodes outbound `response.create`
        messages. Read the original message from `text` and the decoded result
        from `model`. Other valid JSON events have no decoded model. Return
        `replace_decoded_request` with the edited `request` to apply changes.
        """

        self._push_registration(name, common_pb.REGISTRATION_SURFACE_TRAFFIC_CHECK, 0, False)
        self._handlers.traffic_checks[name] = callback

    def register_llm_request_intercept(
        self,
        name: str,
        callback: LlmRequestCallback,
        *,
        priority: int = 0,
        break_chain: bool = False,
    ) -> None:
        """Register an intercept that rewrites an LLM request.

        Args:
            name: Component-local registration name.
            callback: Function receiving ``(model_name, request,
                annotated_request)``. Return
                :class:`LlmRequestInterceptOutcome`, directly or through an
                awaitable. ``annotated_request`` is ``None`` when the host did
                not provide one. When present, it is authoritative for provider
                body content and the raw request content must remain unchanged.
            priority: Execution order. Lower values run first.
            break_chain: Whether Relay skips later, lower-priority request
                intercepts after this callback runs.
        """
        self._push_registration(name, common_pb.REGISTRATION_SURFACE_LLM_REQUEST_INTERCEPT, priority, break_chain)
        self._handlers.llm_requests[name] = callback

    def register_llm_execution_intercept(
        self,
        name: str,
        callback: LlmExecutionCallback,
        *,
        priority: int = 0,
    ) -> None:
        """Register middleware around real LLM execution.

        Args:
            name: Component-local registration name.
            callback: Function receiving ``(model_name, request, context,
                next_call)`` and returning response JSON, directly or through
                an awaitable.
                It can call :meth:`LlmNext.call` zero, one, or multiple times
                while the invocation is active.
            priority: Execution order. Lower values run first.
        """
        self._push_registration(name, common_pb.REGISTRATION_SURFACE_LLM_EXECUTION_INTERCEPT, priority, False)
        self._handlers.llm_executions[name] = callback

    def register_llm_stream_execution_intercept(
        self,
        name: str,
        callback: LlmStreamExecutionCallback,
        *,
        priority: int = 0,
    ) -> None:
        """Register middleware around real streaming LLM execution.

        Args:
            name: Component-local registration name.
            callback: Function receiving ``(model_name, request, context,
                next_call)``. Return an iterable, an async iterator, or an
                awaitable resolving to either. Every yielded item must be JSON.
                Strings, byte sequences, mappings, and scalar values are not
                valid streams. The callback can call
                :meth:`LlmStreamNext.call` zero, one, or multiple times while
                the invocation is active.
            priority: Execution order. Lower values run first.

        Streaming behavior:
            Relay forwards chunks in callback yield order. Callback and item
            errors terminate the replacement stream with a structured worker
            error.
        """
        self._push_registration(name, common_pb.REGISTRATION_SURFACE_LLM_STREAM_EXECUTION_INTERCEPT, priority, False)
        self._handlers.llm_stream_executions[name] = callback

    def _push_registration(
        self,
        name: str,
        surface: common_pb.RegistrationSurface,
        priority: int,
        break_chain: bool,
    ) -> None:
        if any(
            registration.local_name == name and registration.surface == surface
            for registration in self._handlers.registrations
        ):
            raise WorkerSdkError(f"handler {name!r} is already registered for surface {surface}")
        self._handlers.registrations.append(
            runtime_pb.Registration(
                local_name=name,
                surface=surface,
                priority=priority,
                break_chain=break_chain,
            )
        )


class PluginRuntime:
    """Call event, scope, and continuation operations on the Relay host.

    The SDK creates one runtime per worker activation. Plugin authors access it
    through :attr:`PluginContext.runtime` instead of constructing it directly.
    Scope bindings use :mod:`contextvars`, so concurrent asyncio tasks retain
    independent bindings.

    Args:
        activation_id: Opaque activation identifier supplied by the Relay host.
        auth_token: Activation token attached to every host runtime request.
        host_stub: ``RelayHostRuntime`` gRPC client used for host calls.

    Scope selection:
        An explicit ``scope_stack_id`` on a host call takes precedence over the
        locally bound stack. If only ``parent_scope_id`` is explicit, it
        overrides the parent on the bound stack. Passing a parent without an
        explicit or bound stack raises :class:`WorkerSdkError`.
    """

    def __init__(self, *, activation_id: str, auth_token: str, host_stub: Any, diagnostic_stub: Any = None) -> None:
        self._activation_id = activation_id
        self._auth_token = auth_token
        self._host_stub = host_stub
        self._diagnostic_stub = diagnostic_stub
        self._diagnostics_task: asyncio.Future[WorkerDiagnostics] | None = None
        self._conditional_middleware_callbacks: dict[str, ConditionalMiddlewareCallback] = {}

    def _callback_rpc(self, method: str, callback_name: str | None, request: Any) -> Any:
        token = CALLBACK_NAME.set(callback_name)
        try:
            return getattr(self._host_stub, method)(request)
        finally:
            CALLBACK_NAME.reset(token)

    async def diagnostics(self) -> WorkerDiagnostics:
        """Negotiate once; disabled/unsupported facades skip diagnostic factories."""
        if self._diagnostics_task is None:
            self._diagnostics_task = asyncio.create_task(
                WorkerDiagnostics.connect(
                    self._diagnostic_stub,
                    self._activation_id,
                    self._auth_token,
                )
            )
        return await asyncio.shield(self._diagnostics_task)

    async def _close_diagnostics(self) -> None:
        if self._diagnostics_task is not None:
            if not self._diagnostics_task.done():
                self._diagnostics_task.cancel()
                try:
                    await self._diagnostics_task
                except asyncio.CancelledError:
                    pass
            if self._diagnostics_task.cancelled():
                inert = asyncio.get_running_loop().create_future()
                inert.set_result(
                    WorkerDiagnostics.inert(
                        self._diagnostic_stub,
                        self._activation_id,
                        self._auth_token,
                    )
                )
                self._diagnostics_task = inert
                return
            try:
                await self._diagnostics_task.result().close()
            except DiagnosticDeliveryError:
                pass  # Delivery cannot postpone or fail plugin termination.

    async def log(
        self,
        level: str,
        message: str,
        *,
        target: str = "",
        fields: Mapping[str, Json] | None = None,
    ) -> None:
        """Emit one operational log record through Relay's configured sinks.

        Args:
            level: One of ``error``, ``warn``, ``info``, ``debug``, or ``trace``.
            message: Human-readable log message.
            target: Optional plugin subsystem name.
            fields: Optional structured JSON attributes retained by Relay's log formatter.

        Raises:
            ValueError: ``level`` is not supported.
            WorkerSdkError: The host rejects the authenticated log request.
        """
        levels = {
            "error": common_pb.LOG_SEVERITY_ERROR,
            "warn": common_pb.LOG_SEVERITY_WARN,
            "warning": common_pb.LOG_SEVERITY_WARN,
            "info": common_pb.LOG_SEVERITY_INFO,
            "debug": common_pb.LOG_SEVERITY_DEBUG,
            "trace": common_pb.LOG_SEVERITY_TRACE,
        }
        try:
            wire_level = levels[level.lower()]
        except (AttributeError, KeyError) as exc:
            raise ValueError(f"invalid plugin log level: {level!r}") from exc
        if fields is not None and not isinstance(fields, Mapping):
            raise TypeError("fields must be a mapping or None")
        response = await self._host_stub.Log(
            host_pb.LogRequest(
                level=wire_level,
                target=target,
                message=message,
                fields=_encode_payload(common_pb.JsonObject, dict(fields)) if fields is not None else None,
                credentials=common_pb.Credentials(activation_id=self._activation_id, auth_token=self._auth_token),
            )
        )
        _ack_to_result(response)

    async def trace(self, message: str, *, target: str = "", fields: Mapping[str, Json] | None = None) -> None:
        """Emit a trace-level operational log record through Relay."""
        await self.log("trace", message, target=target, fields=fields)

    async def debug(self, message: str, *, target: str = "", fields: Mapping[str, Json] | None = None) -> None:
        """Emit a debug-level operational log record through Relay."""
        await self.log("debug", message, target=target, fields=fields)

    async def info(self, message: str, *, target: str = "", fields: Mapping[str, Json] | None = None) -> None:
        """Emit an info-level operational log record through Relay."""
        await self.log("info", message, target=target, fields=fields)

    async def warn(self, message: str, *, target: str = "", fields: Mapping[str, Json] | None = None) -> None:
        """Emit a warn-level operational log record through Relay."""
        await self.log("warn", message, target=target, fields=fields)

    async def error(self, message: str, *, target: str = "", fields: Mapping[str, Json] | None = None) -> None:
        """Emit an error-level operational log record through Relay."""
        await self.log("error", message, target=target, fields=fields)

    async def list_runtime_registrations(
        self, kinds: Iterable[RuntimeRegistrationKind] | None = None
    ) -> list[RuntimeRegistrationIdentity]:
        """List global gateable registrations known to the Relay host."""
        selected = [] if kinds is None else [_runtime_registration_surface(kind) for kind in kinds]
        response = await self._host_stub.ListRuntimeRegistrations(
            host_pb.ListRuntimeRegistrationsRequest(
                kinds=selected,
                credentials=common_pb.Credentials(activation_id=self._activation_id, auth_token=self._auth_token),
            )
        )
        for registration in response.registrations:
            _runtime_registration_kind(registration.kind)
            if registration.owner.WhichOneof("owner") is None:
                raise WorkerSdkError("unknown runtime registration owner kind")
        _validate_response(response)
        return [
            RuntimeRegistrationIdentity(
                kind=_runtime_registration_kind(registration.kind),
                local_name=registration.local_name,
                effective_name=registration.effective_name,
                owner=RuntimeRegistrationOwner(
                    kind=RuntimeRegistrationOwnerKind(registration.owner.WhichOneof("owner")),
                    plugin_kind=(
                        registration.owner.plugin.plugin_kind
                        if registration.owner.WhichOneof("owner") == "plugin"
                        else None
                    ),
                    component_ordinal=(
                        registration.owner.plugin.component_ordinal
                        if registration.owner.WhichOneof("owner") == "plugin"
                        and registration.owner.plugin.HasField("component_ordinal")
                        else None
                    ),
                ),
            )
            for registration in response.registrations
        ]

    async def register_conditional_middleware_guardrail(
        self,
        name: str,
        kinds: Set[RuntimeRegistrationKind],
        registration_name: str,
        callback: ConditionalMiddlewareCallback,
    ) -> ConditionalMiddlewareGuardrailHandle:
        """Register a callback-based gate owned by this worker activation."""
        if name in self._conditional_middleware_callbacks:
            raise WorkerSdkError(f"conditional middleware callback {name!r} is already registered")
        self._conditional_middleware_callbacks[name] = callback
        try:
            response = await self._host_stub.RegisterConditionalMiddlewareGuardrail(
                host_pb.RegisterConditionalMiddlewareGuardrailRequest(
                    credentials=common_pb.Credentials(activation_id=self._activation_id, auth_token=self._auth_token),
                    registration=runtime_pb.ConditionalMiddlewareGuardrailRegistration(
                        name=name,
                        kinds=[_runtime_registration_surface(kind) for kind in kinds],
                        registration_name=registration_name,
                        callback=True,
                    ),
                )
            )
            _validate_response(response)
        except Exception:
            self._conditional_middleware_callbacks.pop(name, None)
            raise
        return ConditionalMiddlewareGuardrailHandle(response.handle, name)

    async def deregister_conditional_middleware_guardrail(self, handle: ConditionalMiddlewareGuardrailHandle) -> bool:
        """Remove a callback-based gate owned by this worker activation."""
        if not isinstance(handle, ConditionalMiddlewareGuardrailHandle):
            raise TypeError("handle must be a ConditionalMiddlewareGuardrailHandle")
        response = await self._host_stub.DeregisterConditionalMiddlewareGuardrail(
            host_pb.DeregisterConditionalMiddlewareGuardrailRequest(
                handle=handle._value,
                credentials=common_pb.Credentials(activation_id=self._activation_id, auth_token=self._auth_token),
            )
        )
        if response.removed:
            self._conditional_middleware_callbacks.pop(handle._callback_name, None)
        return response.removed

    async def inspect_llm_content(
        self,
        source: Literal["request", "response", "message", "content"],
        value: Json,
        selection: Literal[
            "last_message", "message_index", "instructions", "system_prompt", "last_user_message", "output", "all"
        ],
        *,
        message_index: int | None = None,
    ) -> codecs.MessageView | None:
        """Select normalized content through the Rust host and retain an owned snapshot.

        Args:
            source: Normalized request, response, standalone message, or content.
            value: Caller-supplied normalized dictionary/content; no provider decoding occurs.
            selection: Host selection applied before text extraction.
            message_index: Signed history index when selection is message_index.

        Returns:
            An independent read-only snapshot, or None for an absent selection.

        Raises:
            WorkerSdkError: Unsupported host, expired activation, malformed input, or transport failure.
            IndexError: The explicit history index is out of range.
        """
        source_types = {
            "request": llm_pb.AnnotatedLlmRequest,
            "response": llm_pb.AnnotatedLlmResponse,
            "message": llm_pb.LlmMessage,
            "content": llm_pb.MessageContent,
        }
        if source in {"request", "response"}:
            if not isinstance(value, Mapping):
                raise WorkerSdkError("normalized annotation must be an object")
            # Transport only content fields; selection and extraction remain entirely in Rust.
            value = (
                {"messages": value.get("messages", []), "instructions": value.get("instructions")}
                if source == "request"
                else {"message": value.get("message"), "tool_calls": value.get("tool_calls")}
            )
        elif isinstance(value, Mapping):
            value = dict(value)
        try:
            selector = content_pb.LlmContentSelection()
            if selection == "message_index":
                if message_index is None:
                    raise ValueError("message_index selection requires an index")
                selector.message_index = message_index
            else:
                getattr(selector, selection).SetInParent()
            request = host_pb.InspectLlmContentRequest(
                credentials=common_pb.Credentials(activation_id=self._activation_id, auth_token=self._auth_token),
                selection=selector,
                **{source: _encode_payload(source_types[source], value)},
            )
        except (AttributeError, KeyError, TypeError, ValueError) as error:
            raise WorkerSdkError(f"invalid content inspection input: {error}") from error
        try:
            response = await self._host_stub.InspectLlmContent(request)
        except grpc.aio.AioRpcError as error:
            if error.code() == grpc.StatusCode.UNIMPLEMENTED:
                raise WorkerSdkError(
                    "content inspection is unsupported by this host; upgrade the Relay host"
                ) from error
            if error.code() == grpc.StatusCode.OUT_OF_RANGE:
                raise IndexError("message index out of range") from error
            raise WorkerSdkError(f"InspectLlmContent failed: {error.details()}") from error
        _validate_response(response)
        if response.WhichOneof("result") == "no_selection":
            return None
        return codecs._from_proto(response.snapshot)

    async def _decode_llm_codec_request(
        self, capability_id: str, invocation_id: str, request: LlmRequest
    ) -> AnnotatedLlmRequest:
        result = await self._host_stub.DecodeLlmCodecRequest(
            host_pb.DecodeLlmCodecRequestRequest(
                codec_capability_id=capability_id,
                invocation_id=invocation_id,
                request=_encode_payload(llm_pb.LlmRequest, request),
                credentials=common_pb.Credentials(activation_id=self._activation_id, auth_token=self._auth_token),
            )
        )
        return _json_result_to_value(result)

    async def _encode_llm_codec_request(
        self, capability_id: str, invocation_id: str, annotated: AnnotatedLlmRequest, original: LlmRequest
    ) -> LlmRequest:
        result = await self._host_stub.EncodeLlmCodecRequest(
            host_pb.EncodeLlmCodecRequestRequest(
                codec_capability_id=capability_id,
                invocation_id=invocation_id,
                annotated_request=_encode_payload(llm_pb.AnnotatedLlmRequest, annotated),
                original_request=_encode_payload(llm_pb.LlmRequest, original),
                credentials=common_pb.Credentials(activation_id=self._activation_id, auth_token=self._auth_token),
            )
        )
        return _json_result_to_value(result)

    async def _decode_llm_codec_response(self, capability_id: str, invocation_id: str, response: Json) -> Json:
        result = await self._host_stub.DecodeLlmCodecResponse(
            host_pb.DecodeLlmCodecResponseRequest(
                codec_capability_id=capability_id,
                invocation_id=invocation_id,
                response=_encode_payload(common_pb.JsonValue, response),
                credentials=common_pb.Credentials(activation_id=self._activation_id, auth_token=self._auth_token),
            )
        )
        return _json_result_to_value(result)

    async def emit_mark(
        self,
        name: str,
        data: Json | None = None,
        metadata: Json | None = None,
        *,
        data_schema: DataSchema | Mapping[str, Json] | None = None,
        severity: LogSeverity | str | None = None,
        category: EventCategory | str | None = None,
        scope_stack_id: str | None = None,
        parent_scope_id: str | None = None,
    ) -> None:
        """Emit a mark event through the Relay host runtime.

        Args:
            name: Mark event name.
            data: Optional JSON application payload.
            metadata: Optional JSON metadata attached to the event.
            data_schema: Optional typed schema identity for ``data``.
            severity: Optional telemetry log severity. ``warning`` is accepted
                as an alias for ``warn``.
            category: Optional semantic category for the mark. Accepts an
                :class:`EventCategory` value or a producer-defined string.
            scope_stack_id: Optional host-issued stack to correlate the event
                with. When omitted, the current local binding is used.
            parent_scope_id: Optional parent scope for the event. When omitted,
                the parent from the selected stack binding is used.

        Raises:
            WorkerSdkError: The scope selection is invalid or the host rejects
                the request.
            TypeError: A payload is not JSON-serializable, or ``category`` is
                neither a string nor ``None``.
        """
        if category is not None and not isinstance(category, str):
            raise TypeError("category must be a string or None")
        response = await self._host_stub.EmitMark(
            host_pb.EmitMarkRequest(
                scope=self._scope_context(scope_stack_id, parent_scope_id),
                credentials=common_pb.Credentials(activation_id=self._activation_id, auth_token=self._auth_token),
                mark=event_pb.PendingMarkSpec(
                    name=name,
                    data=_optional_payload(data),
                    metadata=_optional_payload(metadata),
                    data_schema=_optional_payload(_data_schema_json(data_schema), common_pb.DataSchema),
                    severity=(
                        common_pb.LogSeverity.Value("LOG_SEVERITY_" + _log_severity_value(severity).upper())
                        if severity is not None
                        else None
                    ),
                    category=category or None,
                ),
            )
        )
        _ack_to_result(response)

    async def current_scope_stack_snapshot(self) -> ScopeStackSnapshot | None:
        """Return owned scope UUIDs/types, or None when no context is bound.

        Raises:
            WorkerSdkError: Unsupported hosts or invalid/expired bindings.
                Inspection never creates a stack.
        """
        try:
            response = await self._host_stub.GetCurrentScopeStackSnapshot(
                host_pb.GetCurrentScopeStackSnapshotRequest(
                    scope=self._scope_context(),
                    credentials=common_pb.Credentials(activation_id=self._activation_id, auth_token=self._auth_token),
                )
            )
        except grpc.aio.AioRpcError as error:
            if error.code() == grpc.StatusCode.UNIMPLEMENTED:
                raise WorkerSdkError(
                    "scope stack snapshots are unsupported by this host; require the worker v1 snapshot contract"
                ) from error
            raise WorkerSdkError(f"GetCurrentScopeStackSnapshot failed: {error.details()}") from error
        _validate_response(response)
        if response.WhichOneof("result") == "no_context":
            return None
        categories = {_proto_scope_type(category): category for category in ScopeType}
        entries = []
        for entry in response.snapshot.scopes:
            category = categories.get(entry.scope_type, ScopeType.UNKNOWN)
            entries.append(ScopeStackEntry(entry.scope_id, category))
        return ScopeStackSnapshot(entries)

    async def runtime_diagnostics(self) -> RuntimeDiagnostics:
        """Return a bounded snapshot of active host runtime diagnostics.

        Raises:
            WorkerSdkError: The host rejects the request or lacks the additive
                ``nvidia.nemo.relay.worker.v1`` runtime-diagnostics operation.
        """
        try:
            response = await self._host_stub.GetRuntimeDiagnostics(
                host_pb.GetRuntimeDiagnosticsRequest(
                    credentials=common_pb.Credentials(activation_id=self._activation_id, auth_token=self._auth_token)
                )
            )
        except grpc.aio.AioRpcError as exc:
            if exc.code() == grpc.StatusCode.UNIMPLEMENTED:
                raise WorkerSdkError(
                    "runtime diagnostics require a Relay host with the worker v1 diagnostics contract"
                ) from exc
            raise WorkerSdkError(f"GetRuntimeDiagnostics failed: {exc.details()}") from exc
        _validate_response(response)
        return RuntimeDiagnostics(
            entries=tuple(
                RuntimeDiagnostic(code=entry.code, message=entry.message, count=entry.count)
                for entry in response.entries
            )
        )

    async def emit_metric(
        self,
        name: str,
        measurements: Iterable[MetricMeasurement | Mapping[str, Json]],
        metadata: Json | None = None,
        *,
        category: EventCategory | str | None = None,
        scope_stack_id: str | None = None,
        parent_scope_id: str | None = None,
    ) -> None:
        """Emit a Relay metric-measurement mark through the host runtime.

        Relay performs authoritative metric-schema validation after the mark is
        sanitized. This helper supplies the reserved schema and preserves each
        measurement mapping without maintaining a second validator in the SDK.
        The optional category is forwarded to the emitted mark.
        """
        encoded: list[dict[str, Json]] = []
        for measurement in measurements:
            if not isinstance(measurement, Mapping):
                raise TypeError("measurements must contain mappings")
            encoded.append({key: value for key, value in measurement.items()})
        await self.emit_mark(
            name,
            {"measurements": encoded},
            metadata,
            data_schema=DataSchema(METRIC_DATA_SCHEMA_NAME, METRIC_DATA_SCHEMA_VERSION),
            category=category,
            scope_stack_id=scope_stack_id,
            parent_scope_id=parent_scope_id,
        )

    async def create_scope_stack(self) -> str:
        """Create an isolated, host-owned scope stack.

        Returns:
            An opaque stack identifier accepted by scope and event operations.

        Raises:
            WorkerSdkError: The host cannot create the stack.
        """
        response = await self._host_stub.CreateScopeStack(
            host_pb.CreateScopeStackRequest(
                credentials=common_pb.Credentials(activation_id=self._activation_id, auth_token=self._auth_token)
            )
        )
        _validate_response(response)
        return response.scope_stack_id

    async def drop_scope_stack(self, scope_stack_id: str) -> None:
        """Drop an isolated, host-owned scope stack.

        Args:
            scope_stack_id: Opaque identifier returned by
                :meth:`create_scope_stack`.

        Raises:
            WorkerSdkError: The host rejects the request.

        Note:
            Do not use the identifier after this call succeeds. Clear any local
            binding that still references it.
        """
        if not scope_stack_id:
            raise WorkerSdkError("scope_stack_id must not be empty")
        response = await self._host_stub.DropScopeStack(
            host_pb.DropScopeStackRequest(
                scope_stack_id=scope_stack_id,
                credentials=common_pb.Credentials(activation_id=self._activation_id, auth_token=self._auth_token),
            )
        )
        _ack_to_result(response)

    async def push_scope(
        self,
        name: str,
        *,
        scope_type: ScopeType = ScopeType.CUSTOM,
        data: Json | None = None,
        metadata: Json | None = None,
        input: Json | None = None,
        scope_stack_id: str | None = None,
        parent_scope_id: str | None = None,
        timestamp: datetime | None = None,
    ) -> str:
        """Start a scope on a Relay host-owned stack.

        Args:
            name: Human-readable scope name.
            scope_type: Semantic category for the scope.
            data: Optional JSON application payload associated with the scope.
            metadata: Optional JSON metadata attached to the scope start event.
            input: Optional JSON semantic input attached to the start event.
            scope_stack_id: Optional host-issued target stack. When omitted,
                the current local binding is used.
            parent_scope_id: Optional parent scope. When omitted, the parent
                from the selected stack binding is used.
            timestamp: Optional timezone-aware start time recorded on the
                scope handle and start event. When omitted, Relay uses the
                current time.

        Returns:
            An opaque scope handle to pass to :meth:`pop_scope`.

        Raises:
            WorkerSdkError: The scope selection is invalid or the host rejects
                the request.
            TypeError: A payload is not JSON-serializable or ``timestamp`` is
                not a :class:`datetime.datetime`.
            ValueError: ``scope_type`` is unsupported or ``timestamp`` is
                timezone-naive.
        """
        request = host_pb.PushScopeRequest(
            scope=self._scope_context(scope_stack_id, parent_scope_id),
            name=name,
            scope_type=_proto_scope_type(scope_type),
            data=_optional_payload(data),
            metadata=_optional_payload(metadata),
            input=_optional_payload(input),
            credentials=common_pb.Credentials(activation_id=self._activation_id, auth_token=self._auth_token),
        )
        timestamp_unix_micros = _datetime_to_unix_micros(timestamp)
        if timestamp_unix_micros is not None:
            request.time.FromMicroseconds(timestamp_unix_micros)
        response = await self._host_stub.PushScope(request)
        _validate_response(response)
        return response.scope_handle_id

    async def pop_scope(
        self,
        scope_handle_id: str,
        *,
        output: Json | None = None,
        metadata: Json | None = None,
        timestamp: datetime | None = None,
    ) -> None:
        """End a host scope by its handle identifier.

        Args:
            scope_handle_id: Opaque handle returned by :meth:`push_scope`.
            output: Optional JSON semantic output attached to the scope end
                event.
            metadata: Optional JSON metadata attached to the end event.
            timestamp: Optional timezone-aware time recorded on the end event.
                When omitted, Relay uses its default end time.

        Raises:
            WorkerSdkError: The host rejects the request.
            TypeError: A payload is not JSON-serializable or ``timestamp`` is
                not a :class:`datetime.datetime`.
            ValueError: ``timestamp`` is timezone-naive.
        """
        request = host_pb.PopScopeRequest(
            scope_handle_id=scope_handle_id,
            output=_optional_payload(output),
            metadata=_optional_payload(metadata),
            credentials=common_pb.Credentials(activation_id=self._activation_id, auth_token=self._auth_token),
        )
        timestamp_unix_micros = _datetime_to_unix_micros(timestamp)
        if timestamp_unix_micros is not None:
            request.time.FromMicroseconds(timestamp_unix_micros)
        response = await self._host_stub.PopScope(request)
        _ack_to_result(response)

    @contextlib.contextmanager
    def bind_scope_stack(self, scope_stack_id: str | None, *, parent_scope_id: str | None = None) -> Generator[None]:
        """Temporarily bind host calls to a worker-selected scope stack.

        Args:
            scope_stack_id: Host-issued stack identifier. Pass ``None`` to
                temporarily clear correlation.
            parent_scope_id: Optional parent scope used by mark and scope-start
                calls that do not provide an explicit parent.

        Yields:
            ``None`` while the binding is active.

        Note:
            The previous binding is restored on exit, including when the body
            raises. The binding is local to the current contextvars context.
        """
        if scope_stack_id is None:
            if parent_scope_id is not None:
                raise WorkerSdkError("parent_scope_id requires a scope_stack_id")
            scope = None
        else:
            scope = _BoundScopeContext(scope_stack_id, parent_scope_id)
        token = _SCOPE_CONTEXT.set(scope)
        try:
            yield
        finally:
            _SCOPE_CONTEXT.reset(token)

    @contextlib.contextmanager
    def clear_scope_stack(self) -> Generator[None]:
        """Temporarily clear worker scope-stack correlation.

        Yields:
            ``None`` while no local scope stack is bound.

        Note:
            The previous binding is restored on exit.
        """
        with self.bind_scope_stack(None):
            yield

    def current_scope_stack_id(self) -> str | None:
        """Return the locally bound scope stack identifier.

        Returns:
            The current opaque stack identifier, or ``None`` when no stack is
            bound.
        """
        scope = _SCOPE_CONTEXT.get()
        return scope.scope_stack_id if scope else None

    def current_parent_scope_id(self) -> str | None:
        """Return the locally bound parent scope identifier.

        Returns:
            The current parent scope identifier, or ``None`` when the binding
            does not define one.
        """
        scope = _SCOPE_CONTEXT.get()
        return scope.parent_scope_id if scope else None

    def _scope_context(self, scope_stack_id: str | None = None, parent_scope_id: str | None = None) -> Any:
        if parent_scope_id == "":
            raise WorkerSdkError("parent_scope_id must not be empty")
        if scope_stack_id is not None:
            effective_scope = _BoundScopeContext(scope_stack_id, parent_scope_id)
        else:
            bound_scope = _SCOPE_CONTEXT.get()
            if bound_scope is not None:
                effective_scope = _BoundScopeContext(
                    bound_scope.scope_stack_id,
                    parent_scope_id if parent_scope_id is not None else bound_scope.parent_scope_id,
                )
            elif parent_scope_id is not None:
                raise WorkerSdkError("parent_scope_id requires an explicit or bound scope stack")
            else:
                effective_scope = None
        if not effective_scope:
            return None
        return runtime_pb.ScopeContext(
            scope_stack_id=effective_scope.scope_stack_id,
            parent_scope_id=effective_scope.parent_scope_id or "",
        )


class ToolNext:
    """Continue the remaining tool execution chain.

    The SDK creates this handle for a tool execution-intercept invocation. It
    remains valid only while that invocation is active.

    Args:
        runtime: Runtime used to call the Relay host.
        continuation_id: Opaque host-issued continuation identifier.
    """

    def __init__(self, runtime: PluginRuntime, continuation_id: str, *, callback_name: str | None = None) -> None:
        self._runtime = runtime
        self._continuation_id = continuation_id
        self._callback_name = callback_name if callback_name is not None else CALLBACK_NAME.get()

    async def call(self, value: Json) -> ToolExecutionResult:
        """Call the remaining tool execution chain with replacement arguments.

        Args:
            value: JSON arguments passed to the next intercept or real tool.

        Returns:
            Canonical result and optional annotation returned by the remaining
            chain.

        Raises:
            WorkerSdkError: The continuation is invalid, complete, cancelled,
                or fails in the host.
            TypeError: ``value`` is not JSON-serializable.

        Note:
            An intercept can call this method zero, one, or multiple times while
            its invocation is active, including concurrently. Each call gets an
            isolated scope-stack branch. Finish every call before the
            interceptor returns; unfinished and later calls are rejected.
        """
        response = await self._runtime._callback_rpc(
            "ToolNext",
            self._callback_name,
            host_pb.ToolNextRequest(
                continuation_id=self._continuation_id,
                value=_encode_payload(common_pb.JsonValue, value),
                scope=self._runtime._scope_context(),
                credentials=common_pb.Credentials(
                    activation_id=self._runtime._activation_id, auth_token=self._runtime._auth_token
                ),
            ),
        )
        _validate_response(response)
        if response.HasField("error"):
            raise _worker_error_to_sdk(response.error)
        if not response.HasField("value"):
            raise WorkerSdkError("tool execution result is missing")
        return _tool_execution_result_from_proto(response.value)


class LlmNext:
    """Continue the remaining unary LLM execution chain.

    The SDK creates this handle for an LLM execution-intercept invocation. It
    remains valid only while that invocation is active.

    Args:
        runtime: Runtime used to call the Relay host.
        continuation_id: Opaque host-issued continuation identifier.
    """

    def __init__(self, runtime: PluginRuntime, continuation_id: str, *, callback_name: str | None = None) -> None:
        self._runtime = runtime
        self._continuation_id = continuation_id
        self._callback_name = callback_name if callback_name is not None else CALLBACK_NAME.get()

    async def call(self, request: LlmRequest) -> Json:
        """Call the remaining LLM execution chain with a replacement request.

        Args:
            request: LLM request passed to the next intercept or real model.

        Returns:
            JSON response returned by the remaining chain.

        Raises:
            WorkerSdkError: The continuation is invalid, complete, cancelled,
                or fails in the host.
            TypeError: ``request`` is not JSON-serializable.

        Note:
            An intercept can call this method zero, one, or multiple times while
            its invocation is active, including concurrently. Each call gets an
            isolated scope-stack branch. Finish every call before the
            interceptor returns; unfinished and later calls are rejected.
        """
        response = await self._runtime._callback_rpc(
            "LlmNext",
            self._callback_name,
            host_pb.LlmNextRequest(
                continuation_id=self._continuation_id,
                request=_encode_payload(llm_pb.LlmRequest, request),
                scope=self._runtime._scope_context(),
                credentials=common_pb.Credentials(
                    activation_id=self._runtime._activation_id, auth_token=self._runtime._auth_token
                ),
            ),
        )
        return _json_result_to_value(response)


class LlmStreamNext:
    """Continue the remaining streaming LLM execution chain.

    The SDK creates this handle for an LLM stream execution-intercept
    invocation. It remains valid only while that invocation is active.

    Args:
        runtime: Runtime used to call the Relay host.
        continuation_id: Opaque host-issued continuation identifier.
    """

    def __init__(self, runtime: PluginRuntime, continuation_id: str, *, callback_name: str | None = None) -> None:
        self._runtime = runtime
        self._continuation_id = continuation_id
        self._callback_name = callback_name if callback_name is not None else CALLBACK_NAME.get()

    def call(self, request: LlmRequest) -> AsyncIterator[Json]:
        """Call the remaining LLM stream chain with a replacement request.

        Args:
            request: LLM request passed to the next intercept or real model.

        Returns:
            An async iterator of ordered JSON chunks. The iterator preserves
            the scope context active when this method was called.

        Raises:
            WorkerSdkError: Iteration encounters a host stream error, an empty
                chunk, or an invalid continuation.
            TypeError: ``request`` is not JSON-serializable.

        Note:
            An intercept can call this method zero, one, or multiple times while
            its invocation is active, including concurrently. Each call gets an
            isolated scope-stack branch. The interceptor's returned iterator
            extends the active invocation until it closes, so it can call this
            method lazily. Unfinished and later calls are rejected after that
            iterator closes. A downstream iterator returned successfully by
            this method keeps its normal streaming lifetime.
        """
        scope_context = _SCOPE_CONTEXT.get()
        stream = self._runtime._callback_rpc(
            "LlmStreamNext",
            self._callback_name,
            host_pb.LlmStreamNextRequest(
                continuation_id=self._continuation_id,
                request=_encode_payload(llm_pb.LlmRequest, request),
                scope=self._runtime._scope_context(),
                credentials=common_pb.Credentials(
                    activation_id=self._runtime._activation_id, auth_token=self._runtime._auth_token
                ),
            ),
        )

        async def values() -> AsyncIterator[Json]:
            token = _SCOPE_CONTEXT.set(scope_context)
            try:
                async for chunk in stream:
                    yield _stream_chunk_to_value(chunk)
            finally:
                _SCOPE_CONTEXT.reset(token)

        return values()


async def serve_plugin(plugin: _SupportsWorkerPlugin) -> None:
    """Run a local ``nvidia.nemo.relay.worker.v1`` worker until the Relay host shuts it down.

    Args:
        plugin: Plugin implementation with a non-empty ``plugin_id`` plus
            ``validate`` and ``register`` methods. Subclassing
            :class:`WorkerPlugin` is the standard authoring path.

    Required environment variables:
        ``NEMO_RELAY_WORKER_SOCKET``: Worker listen endpoint. Use
        ``unix:///path/to/socket`` on Unix or ``tcp://host:port`` and
        ``http://host:port`` for loopback TCP. Port ``0`` requests an ephemeral
        port.
        ``NEMO_RELAY_HOST_SOCKET``: Relay host runtime endpoint in the same
        endpoint formats.
        ``NEMO_RELAY_WORKER_ID``: Opaque activation identifier.
        ``NEMO_RELAY_WORKER_TOKEN``: Activation authentication token.

    Optional environment variables:
        ``NEMO_RELAY_WORKER_ENDPOINT_FILE``: File where the SDK writes the
        resolved worker endpoint after the gRPC server is accepting requests.
        ``NEMO_RELAY_WORKER_MAX_MESSAGE_BYTES``: Host-supplied positive decimal
        fallback for each complete sent or received gRPC message. Defaults to
        4194304 (4 MiB); maximum 2147483647.
        ``NEMO_RELAY_WORKER_MAX_MESSAGE_BYTES_BY_NAME``: Host-resolved JSON map
        from exact callback registration names to byte limits, overriding the
        fallback for each callback and its continuations.
        Restart the host and workers after changing either setting. These are
        not model context or HTTP body limits.

    Callback concurrency:
        The gRPC AsyncIO server can keep multiple RPCs in flight. Asynchronous
        callbacks overlap only when they yield control at an ``await``.
        Synchronous callbacks and synchronous stream iterators run on the
        worker event-loop thread. Blocking I/O, ``time.sleep``, or long-running
        CPU work in those callbacks stalls all worker RPCs. Wrap blocking work
        in an asynchronous callback and offload it with
        :func:`asyncio.to_thread` or another appropriate executor.

        The SDK does not configure ``maximum_concurrent_rpcs``, so gRPC does
        not enforce an application-level RPC admission limit.

    Raises:
        WorkerSdkError: A required environment variable is empty or missing,
            the worker message limit is invalid, or the endpoint cannot be bound.
        OSError: Standard input inspection, Unix socket cleanup, or endpoint-file
            creation fails.
        grpc.RpcError: gRPC server or host-channel startup fails.
        asyncio.CancelledError: The task running the worker is cancelled.

    Note:
        The function closes the gRPC server and both host channels during shutdown or
        cancellation. It returns after a host shutdown request, or after EOF on a
        standard input pipe from the host. Pipe EOF ends the process two seconds
        later, including after this function has already returned. A process that
        leads its own process group takes that group down with it.
    """
    _plugin_id(plugin)
    worker_endpoint = _required_env("NEMO_RELAY_WORKER_SOCKET")
    host_endpoint = _required_env("NEMO_RELAY_HOST_SOCKET")
    activation_id = _required_env("NEMO_RELAY_WORKER_ID")
    auth_token = _required_env("NEMO_RELAY_WORKER_TOKEN")
    host_pipe = _is_pipe(0)
    endpoint_file = os.environ.get("NEMO_RELAY_WORKER_ENDPOINT_FILE")
    max_message_bytes = _worker_max_message_bytes()
    try:
        by_name = named_message_limits()
    except ValueError as exc:
        raise WorkerSdkError(str(exc)) from exc

    worker_target = _grpc_target(worker_endpoint)
    await _unlink_unix_socket(worker_endpoint)
    host_channel = _open_host_channel(host_endpoint, max_message_bytes=max_message_bytes, by_name=by_name)
    authority = (("grpc.default_authority", "localhost"),) if host_endpoint.startswith("unix://") else ()
    diagnostic_channel = _open_diagnostic_channel(_grpc_target(host_endpoint), authority)
    runtime = PluginRuntime(
        activation_id=activation_id,
        auth_token=auth_token,
        host_stub=host_grpc.RelayHostRuntimeServiceStub(host_channel),
        diagnostic_stub=diagnostics_grpc.RelayDiagnosticsServiceStub(diagnostic_channel),
    )
    shutdown_event = asyncio.Event()
    host_lost = threading.Event()
    service = _WorkerService(plugin, runtime, shutdown_event)
    server = grpc.aio.server(
        options=_worker_grpc_options(paired_request_transport_limit(max([max_message_bytes, *by_name.values()]))),
        interceptors=(MessageLimitInterceptor(max_message_bytes, by_name),),
    )
    health_service = None
    try:
        worker_grpc.add_PluginWorkerServiceServicer_to_server(service, server)
        from grpc_health.v1 import health, health_pb2, health_pb2_grpc

        health_service = health.aio.HealthServicer()
        health_pb2_grpc.add_HealthServicer_to_server(health_service, server)
        await health_service.set("", health_pb2.HealthCheckResponse.SERVING)
        await health_service.set(f"{WORKER_PROTOCOL}.PluginWorkerService", health_pb2.HealthCheckResponse.SERVING)
        bound_port = server.add_insecure_port(worker_target)
        if bound_port == 0:
            raise WorkerSdkError(f"failed to bind worker endpoint {worker_endpoint}")
        await server.start()
        if endpoint_file:
            path = Path(endpoint_file)
            _write_endpoint_file(path, _announced_worker_endpoint(worker_endpoint, bound_port))
        if host_pipe:
            _start_host_liveness_watcher(0, asyncio.get_running_loop(), shutdown_event, host_lost)
        await shutdown_event.wait()
    finally:
        if health_service is not None:
            await health_service.enter_graceful_shutdown()
        await server.stop(grace=2)
        try:
            await runtime._close_diagnostics()
        finally:
            await asyncio.gather(host_channel.close(), diagnostic_channel.close())
        if host_lost.is_set():
            _terminate_own_process_group()


def _is_pipe(descriptor: int) -> bool:
    return stat.S_ISFIFO(os.fstat(descriptor).st_mode)


def _start_host_liveness_watcher(
    descriptor: int,
    loop: asyncio.AbstractEventLoop,
    shutdown_event: asyncio.Event,
    host_lost: threading.Event,
) -> threading.Thread:
    duplicate = os.dup(descriptor)
    # Host stdin pipes are already blocking on Windows. Changing their mode
    # requires FILE_WRITE_ATTRIBUTES, which the host's read-only handle lacks.
    if sys.platform != "win32":
        os.set_blocking(duplicate, True)
    pipe = os.fdopen(duplicate, "rb", buffering=0)

    def confirm_host_loss() -> None:
        if not shutdown_event.is_set():
            host_lost.set()
            shutdown_event.set()

    def watch() -> None:
        try:
            with pipe:
                while pipe.read(1):
                    pass
        finally:
            with contextlib.suppress(RuntimeError):
                loop.call_soon_threadsafe(confirm_host_loss)
            time.sleep(_HOST_LOSS_EXIT_DELAY_SECONDS)
            _terminate_own_process_group()
            os._exit(0)

    watcher = threading.Thread(target=watch, name="nemo-relay-host-liveness", daemon=True)
    watcher.start()
    return watcher


def _terminate_own_process_group() -> None:
    if sys.platform != "win32" and os.getpgrp() == os.getpid():
        os.killpg(os.getpid(), signal.SIGKILL)


@dataclass(slots=True)
class _ActiveInvocation:
    task: asyncio.Task[Any]
    cancel_reason: str | None = None
    cancel_requested: bool = False
    cancel_callback: Callable[[str], None] | None = None


class _WorkerService(worker_grpc.PluginWorkerServiceServicer):
    def __init__(
        self,
        plugin: _SupportsWorkerPlugin,
        runtime: PluginRuntime,
        shutdown_event: asyncio.Event,
    ) -> None:
        self._plugin = plugin
        self._runtime = runtime
        self._shutdown_event = shutdown_event
        self._handlers = _Handlers.empty()
        self._relay_version: str | None = None
        self._registered_config: Json | object = _UNREGISTERED
        self._registration_lock = asyncio.Lock()
        self._active_invocations: dict[str, _ActiveInvocation] = {}
        self._draining = False

    async def Handshake(self, request: Any, context: Any) -> Any:
        await self._authorize(request, context)
        if (
            request.plugin_id != _plugin_id(self._plugin)
            or request.protocol.name != WORKER_PROTOCOL
            or request.protocol.version != _protocol.VERSION
        ):
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "worker identity or protocol mismatch")
        self._relay_version = request.relay_version or None
        return worker_pb.HandshakeResponse(
            identity=self._identity(),
            allows_multiple_components=bool(getattr(self._plugin, "allows_multiple_components", False)),
            supported_surfaces=_all_surfaces(),
        )

    def _identity(self) -> Any:
        return runtime_pb.WorkerIdentity(
            plugin_id=_plugin_id(self._plugin),
            plugin_kind=_plugin_id(self._plugin),
            protocol=common_pb.ProtocolIdentity(name=WORKER_PROTOCOL, version=_protocol.VERSION),
            sdk_name="nemo-relay-plugin",
            sdk_version=_SDK_VERSION,
            runtime_name="python",
            runtime_version=platform.python_version(),
        )

    async def Health(self, request: Any, context: Any) -> Any:
        await self._authorize(request, context)
        return worker_pb.HealthResponse(
            status=runtime_pb.WORKER_HEALTH_STATUS_UNHEALTHY
            if self._draining
            else runtime_pb.WORKER_HEALTH_STATUS_READY,
            message="draining" if self._draining else "ready",
            identity=self._identity(),
        )

    async def Validate(self, request: Any, context: Any) -> Any:
        await self._authorize(request, context)
        if request.plugin_id != _plugin_id(self._plugin):
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "plugin identity mismatch")
        if self._draining:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "worker is draining")
        config = await _decode_optional_config_or_abort(request, context)
        try:
            diagnostics = [_diagnostic_to_json(item) for item in await _maybe_await(self._plugin.validate(config))]
            return worker_pb.ValidateResponse(
                diagnostics=runtime_pb.ConfigDiagnostics(
                    entries=[_protocol.pack(runtime_pb.ConfigDiagnostic, item) for item in diagnostics]
                ),
            )
        except Exception as exc:  # noqa: BLE001 - callback failure is protocol data.
            return worker_pb.ValidateResponse(error=_sdk_error_to_worker(exc))

    async def Register(self, request: Any, context: Any) -> Any:
        await self._authorize(request, context)
        if request.plugin_id != _plugin_id(self._plugin):
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "plugin identity mismatch")
        if self._draining:
            await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "worker is draining")
        config = await _decode_optional_config_or_abort(request, context)
        async with self._registration_lock:
            if self._draining:
                await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "worker is draining")
            if self._registered_config is not _UNREGISTERED:
                if json.dumps(config, sort_keys=True, allow_nan=False) != json.dumps(
                    self._registered_config, sort_keys=True, allow_nan=False
                ):
                    await context.abort(
                        grpc.StatusCode.FAILED_PRECONDITION,
                        "worker is already registered with a different component config",
                    )
                return worker_pb.RegisterResponse(
                    plan=runtime_pb.RegistrationPlan(
                        registrations=self._handlers.registrations,
                        conditional_middleware_guardrails=self._handlers.conditional_middleware_guardrails,
                    )
                )
            try:
                registered_config = copy.deepcopy(config)
                ctx = PluginContext(runtime=self._runtime, relay_version=self._relay_version)
                ctx._restored_middleware_gates = tuple(
                    RestoredMiddlewareGate(
                        name=entry.registration.name,
                        kinds=frozenset(_runtime_registration_kind(kind) for kind in entry.registration.kinds),
                        registration_name=entry.registration.registration_name,
                        handle=ConditionalMiddlewareGuardrailHandle(entry.handle, entry.registration.name),
                    )
                    for entry in request.restored_gates
                )
                await _maybe_await(self._plugin.register(ctx, config))
            except Exception as exc:  # noqa: BLE001 - callback failure is protocol data.
                return worker_pb.RegisterResponse(error=_sdk_error_to_worker(exc))
            if self._draining:
                await context.abort(grpc.StatusCode.FAILED_PRECONDITION, "worker is draining")
            try:
                previous_callbacks = self._handlers.conditional_middleware_callbacks
                collisions = ctx._handlers.conditional_middleware_callbacks.keys() & (
                    self._runtime._conditional_middleware_callbacks.keys() - previous_callbacks.keys()
                )
                if collisions:
                    name = min(collisions)
                    raise WorkerSdkError(f"conditional middleware callback {name!r} is already registered")
                for name in previous_callbacks:
                    self._runtime._conditional_middleware_callbacks.pop(name, None)
                self._runtime._conditional_middleware_callbacks.update(ctx._handlers.conditional_middleware_callbacks)
                self._handlers = ctx._handlers
                self._registered_config = registered_config
                return worker_pb.RegisterResponse(
                    plan=runtime_pb.RegistrationPlan(
                        registrations=ctx._handlers.registrations,
                        conditional_middleware_guardrails=ctx._handlers.conditional_middleware_guardrails,
                    )
                )
            except Exception as exc:  # noqa: BLE001 - callback failure is protocol data.
                return worker_pb.RegisterResponse(error=_sdk_error_to_worker(exc))

    async def Invoke(self, request: Any, context: Any) -> Any:
        await self._authorize(request, context)
        try:
            active = self._start_invocation(request.invocation_id, self._invoke_result(request))
        except Exception as exc:  # noqa: BLE001 - callback failure is protocol data.
            return worker_pb.InvokeResponse(error=_sdk_error_to_worker(exc))
        try:
            return await active.task
        except asyncio.CancelledError:
            if active.cancel_reason is None:
                raise
            return worker_pb.InvokeResponse(error=_cancelled_worker_error(active.cancel_reason))
        except Exception as exc:  # noqa: BLE001 - callback failure is protocol data.
            return worker_pb.InvokeResponse(error=_sdk_error_to_worker(exc))
        finally:
            self._forget_invocation(request.invocation_id, active)

    async def InvokeStream(self, request: Any, context: Any) -> AsyncIterator[Any]:
        await self._authorize(request, context)
        queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=16)

        def cancel_stream(reason: str) -> None:
            while not queue.empty():
                queue.get_nowait()
            queue.put_nowait(worker_pb.InvokeStreamResponse(error=_cancelled_worker_error(reason)))

        try:
            active = self._start_invocation(request.invocation_id, self._produce_stream(request, queue))
            active.cancel_callback = cancel_stream
        except Exception as exc:  # noqa: BLE001 - callback failure is protocol data.
            yield worker_pb.InvokeStreamResponse(error=_sdk_error_to_worker(exc))
            return
        try:
            while True:
                if active.task.done() and queue.empty():
                    break
                next_item = asyncio.create_task(queue.get())
                done, _ = await asyncio.wait((next_item, active.task), return_when=asyncio.FIRST_COMPLETED)
                if next_item in done:
                    item = next_item.result()
                    if active.cancel_requested and item.error.code != "worker.cancelled":
                        continue
                    yield item
                    continue
                next_item.cancel()
                await asyncio.gather(next_item, return_exceptions=True)
                while not queue.empty():
                    yield queue.get_nowait()
                break
            if active.task.cancelled() and active.cancel_reason is None:
                yield worker_pb.InvokeStreamResponse(
                    error=_cancelled_worker_error("stream callback cancelled without a host request")
                )
        finally:
            if not active.task.done() and not active.cancel_requested:
                active.cancel_requested = True
                active.task.cancel()
            await asyncio.shield(asyncio.gather(active.task, return_exceptions=True))
            self._forget_invocation(request.invocation_id, active)

    async def _produce_stream(self, request: Any, queue: asyncio.Queue[Any]) -> None:
        try:
            handler = self._handler(self._handlers.llm_stream_executions, request.registration_name)
            payload = request
            llm_request = _decode_payload(payload.request, "llm request")
            execution_context = _llm_execution_context(
                payload,
                self._runtime,
                request.invocation_id,
                response_required=False,
            )
            next_call = LlmStreamNext(self._runtime, request.continuation_id, callback_name=request.registration_name)
            with _bind_invocation_scope(request):
                stream = await _maybe_await(handler(payload.model_name, llm_request, execution_context, next_call))
                iterator = _as_async_iter(stream)
                try:
                    async for value in iterator:
                        await queue.put(
                            worker_pb.InvokeStreamResponse(value=_encode_payload(common_pb.JsonValue, value))
                        )
                finally:
                    await iterator.aclose()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - callback failure is protocol data.
            await queue.put(worker_pb.InvokeStreamResponse(error=_sdk_error_to_worker(exc)))

    async def CancelInvocation(self, request: Any, context: Any) -> Any:
        await self._authorize(request, context)
        active = self._active_invocations.get(request.invocation_id)
        if active is None:
            return worker_pb.CancelInvocationResponse(accepted=False, message="invocation is not active")
        if active.cancel_requested:
            await asyncio.shield(asyncio.gather(active.task, return_exceptions=True))
            return worker_pb.CancelInvocationResponse(accepted=False, message="invocation is not active")
        if active.task.done() and active.cancel_callback is None:
            return worker_pb.CancelInvocationResponse(accepted=False, message="invocation is not active")
        active.cancel_requested = True
        active.cancel_reason = request.reason or "host requested cancellation"
        if active.cancel_callback is not None:
            active.cancel_callback(active.cancel_reason)
        if not active.task.done():
            active.task.cancel()
        await asyncio.shield(asyncio.gather(active.task, return_exceptions=True))
        return worker_pb.CancelInvocationResponse(
            accepted=True, message=f"cancellation accepted: {active.cancel_reason}"
        )

    async def Shutdown(self, request: Any, context: Any) -> Any:
        await self._authorize(request, context)
        self._draining = True
        tasks = []
        for active in list(self._active_invocations.values()):
            active.cancel_requested = True
            active.cancel_reason = request.reason or "worker shutdown"
            if active.cancel_callback is not None:
                active.cancel_callback(active.cancel_reason)
            active.task.cancel()
            tasks.append(active.task)
        if tasks:
            await asyncio.wait(tasks, timeout=2)
        await self._runtime._close_diagnostics()
        asyncio.get_running_loop().call_soon(self._shutdown_event.set)
        return worker_pb.ShutdownResponse()

    async def _invoke_result(self, request: Any) -> Any:
        selected = request.WhichOneof("invocation")
        if selected is None:
            raise WorkerSdkError("missing invocation alternative")
        payload = getattr(request, selected)
        surface = common_pb.RegistrationSurface.Value("REGISTRATION_SURFACE_" + selected.upper())
        with _bind_invocation_scope(request):
            if surface == common_pb.REGISTRATION_SURFACE_CONDITIONAL_MIDDLEWARE_GUARDRAIL:
                callback = self._runtime._conditional_middleware_callbacks.get(request.registration_name)
                if callback is None:
                    raise WorkerSdkError(
                        f"conditional middleware callback {request.registration_name!r} is not registered"
                    )
                kinds = {_runtime_registration_kind(kind) for kind in payload.kinds}
                result = await _maybe_await(callback(kinds, payload.registration_name))
                return worker_pb.InvokeResponse(guardrail=_guardrail(result))
            if surface == common_pb.REGISTRATION_SURFACE_TRAFFIC_CHECK:
                value = _decode_json_value(payload, "traffic check input")
                if not isinstance(value, dict):
                    raise WorkerSdkError("traffic check input must be an object")
                callback = self._handler(self._handlers.traffic_checks, request.registration_name)
                outcome = await _maybe_await(callback(value))
                if not isinstance(outcome, dict):
                    raise WorkerSdkError("traffic check outcome must be an object")
                return worker_pb.InvokeResponse(traffic_outcome=_json_value(outcome))
            if surface in PluginContext._LLM_HANDLER_ATTRIBUTES:
                return await self._invoke_llm_result(request, surface, payload)
            if surface == common_pb.REGISTRATION_SURFACE_SUBSCRIBER:
                event = _decode_payload(payload, "event")
                await _maybe_await(self._handler(self._handlers.subscribers, request.registration_name)(event))
                return worker_pb.InvokeResponse(completed=_empty())
            if surface == common_pb.REGISTRATION_SURFACE_EVENT_METADATA_INJECTOR:
                event = _decode_payload(payload, "event")
                result = await _maybe_await(
                    self._handler(
                        self._handlers.event_metadata_injectors,
                        request.registration_name,
                    )(event)
                )
                return worker_pb.InvokeResponse(metadata_additions=_encode_payload(common_pb.JsonObject, result))
            if surface in PluginContext._EVENT_SANITIZER_HANDLER_ATTRIBUTES:
                event = _decode_payload(payload, "event")
                fields: EventSanitizeFields = {
                    "data": event.get("data"),
                    "category_profile": event.get("category_profile"),
                    "metadata": event.get("metadata"),
                }
                handlers = getattr(
                    self._handlers,
                    PluginContext._EVENT_SANITIZER_HANDLER_ATTRIBUTES[surface],
                )
                handler = self._handler(handlers, request.registration_name)
                return worker_pb.InvokeResponse(
                    event_sanitize=_encode_payload(
                        event_pb.EventSanitizeFields, await _maybe_await(handler(event, fields))
                    )
                )
            if surface == common_pb.REGISTRATION_SURFACE_TOOL_SANITIZE_REQUEST_GUARDRAIL:
                return _json_response(
                    await _maybe_await(
                        self._handler(self._handlers.tool_sanitize_requests, request.registration_name)(
                            payload.tool_name,
                            _decode_payload(payload.value, "tool value"),
                        )
                    )
                )
            if surface == common_pb.REGISTRATION_SURFACE_TOOL_SANITIZE_RESPONSE_GUARDRAIL:
                return _json_response(
                    await _maybe_await(
                        self._handler(self._handlers.tool_sanitize_responses, request.registration_name)(
                            payload.tool_name,
                            _decode_payload(payload.value, "tool value"),
                        )
                    )
                )
            if surface == common_pb.REGISTRATION_SURFACE_TOOL_CONDITIONAL_EXECUTION_GUARDRAIL:
                result = await _maybe_await(
                    self._handler(self._handlers.tool_conditionals, request.registration_name)(
                        payload.tool_name,
                        _decode_payload(payload.value, "tool value"),
                    )
                )
                return worker_pb.InvokeResponse(guardrail=_guardrail(result))
            if surface == common_pb.REGISTRATION_SURFACE_TOOL_REQUEST_INTERCEPT:
                result = await _maybe_await(
                    self._handler(self._handlers.tool_requests, request.registration_name)(
                        payload.tool_name,
                        _decode_payload(payload.value, "tool value"),
                    )
                )
                return _json_response(result)
            if surface == common_pb.REGISTRATION_SURFACE_TOOL_EXECUTION_INTERCEPT:
                context = ToolExecutionContext(
                    tool_name=payload.tool_name,
                    args=_decode_payload(payload.args, "tool value"),
                    tool_call_id=(payload.tool_call_id if payload.HasField("tool_call_id") else None),
                    execution_context=(
                        _application_execution_context_from_proto(payload.execution_context)
                        if payload.HasField("execution_context")
                        else None
                    ),
                )
                result = await _maybe_await(
                    self._handler(self._handlers.tool_executions, request.registration_name)(
                        context,
                        ToolNext(self._runtime, payload.continuation_id, callback_name=request.registration_name),
                    )
                )
                if not isinstance(result, ToolExecutionInterceptOutcome):
                    raise WorkerSdkError("tool execution intercept must return ToolExecutionInterceptOutcome")
                return worker_pb.InvokeResponse(
                    tool_execution_outcome=_tool_execution_intercept_outcome_to_proto(result)
                )
            raise WorkerSdkError(f"unsupported registration surface {surface}")

    async def _invoke_llm_result(self, request: Any, surface: common_pb.RegistrationSurface, payload: Any) -> Any:
        if surface == common_pb.REGISTRATION_SURFACE_LLM_SANITIZE_REQUEST_GUARDRAIL:
            callback = self._handler(self._handlers.llm_sanitize_requests, request.registration_name)
            value = _decode_payload(payload.request, "llm request")
            return await self._invoke_llm_sanitizer(
                callback, value, payload.context, request.invocation_id, LlmSanitizeRequestContext
            )
        if surface == common_pb.REGISTRATION_SURFACE_LLM_SANITIZE_RESPONSE_GUARDRAIL:
            callback = self._handler(self._handlers.llm_sanitize_responses, request.registration_name)
            value = _decode_payload(payload.response, "llm response")
            return await self._invoke_llm_sanitizer(
                callback, value, payload.context, request.invocation_id, LlmSanitizeResponseContext
            )
        if surface == common_pb.REGISTRATION_SURFACE_LLM_CONDITIONAL_EXECUTION_GUARDRAIL:
            result = await _maybe_await(
                self._handler(self._handlers.llm_conditionals, request.registration_name)(
                    _decode_payload(payload.request, "llm request")
                )
            )
            return worker_pb.InvokeResponse(guardrail=_guardrail(result))
        if surface == common_pb.REGISTRATION_SURFACE_LLM_REQUEST_INTERCEPT:
            llm_request = _decode_payload(payload.request, "llm request")
            annotated = (
                _decode_payload(payload.annotated_request, "annotated llm request")
                if payload.HasField("annotated_request")
                else None
            )
            result = await _maybe_await(
                self._handler(self._handlers.llm_requests, request.registration_name)(
                    payload.model_name,
                    llm_request,
                    annotated,
                )
            )
            if not isinstance(result, LlmRequestInterceptOutcome):
                raise WorkerSdkError("LLM request intercept must return LlmRequestInterceptOutcome")
            return worker_pb.InvokeResponse(
                llm_request_outcome=_encode_payload(runtime_pb.LlmRequestInterceptOutcome, result.to_json())
            )
        if surface == common_pb.REGISTRATION_SURFACE_LLM_EXECUTION_INTERCEPT:
            result = await _maybe_await(
                self._handler(self._handlers.llm_executions, request.registration_name)(
                    payload.model_name,
                    _decode_payload(payload.request, "llm request"),
                    _llm_execution_context(
                        payload,
                        self._runtime,
                        request.invocation_id,
                        response_required=True,
                    ),
                    LlmNext(self._runtime, payload.continuation_id, callback_name=request.registration_name),
                )
            )
            return worker_pb.InvokeResponse(llm_response=_json_value(result))
        raise WorkerSdkError(f"unsupported LLM registration surface {surface}")

    async def _invoke_llm_sanitizer(
        self,
        callback: Any,
        payload: Any,
        codec_context: Any,
        invocation_id: str,
        context_type: type[LlmSanitizeRequestContext] | type[LlmSanitizeResponseContext],
    ) -> Any:
        context = context_type(
            _codec_identity(codec_context.codec),
            self._runtime,
            codec_context.capability_id if codec_context.HasField("capability_id") else None,
            invocation_id,
        )
        result = await _maybe_await(callback(payload, context))
        if result is None:
            return worker_pb.InvokeResponse(unchanged=_empty())
        if context_type is LlmSanitizeRequestContext:
            return worker_pb.InvokeResponse(llm_request=_encode_payload(llm_pb.LlmRequest, result))
        return worker_pb.InvokeResponse(llm_response=_json_value(result))

    def _start_invocation(
        self,
        invocation_id: str,
        coroutine: Any,
    ) -> _ActiveInvocation:
        if self._draining:
            coroutine.close()
            raise WorkerSdkError("worker is draining")
        if not invocation_id:
            coroutine.close()
            raise WorkerSdkError("invocation_id must not be empty")
        current = self._active_invocations.get(invocation_id)
        if current is not None:
            coroutine.close()
            raise WorkerSdkError(f"invocation '{invocation_id}' is already active")
        task = asyncio.create_task(coroutine)
        active = _ActiveInvocation(task=task)
        self._active_invocations[invocation_id] = active
        return active

    def _forget_invocation(self, invocation_id: str, active: _ActiveInvocation) -> None:
        if self._active_invocations.get(invocation_id) is active:
            self._active_invocations.pop(invocation_id, None)

    async def _authorize(self, request: Any, context: Any) -> None:
        if not request.HasField("credentials"):
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "missing credentials")
        if request.credentials.activation_id != self._runtime._activation_id or not hmac.compare_digest(
            request.credentials.auth_token.encode(), self._runtime._auth_token.encode()
        ):
            await context.abort(grpc.StatusCode.UNAUTHENTICATED, "invalid activation credentials")
        try:
            _protocol.validate(request)
        except (ValueError, TypeError, _protocol.protovalidate.ValidationError) as error:
            await context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(error))

    def _handler(self, handlers: dict[str, Any], name: str) -> Any:
        try:
            return handlers[name]
        except KeyError as exc:
            raise WorkerSdkError(f"handler {name!r} is not registered") from exc


def _plugin_id(plugin: _SupportsWorkerPlugin) -> str:
    plugin_id = getattr(plugin, "plugin_id", "")
    if callable(plugin_id):
        plugin_id = plugin_id()
    if not isinstance(plugin_id, str) or not plugin_id:
        raise WorkerSdkError("plugin_id must be a non-empty string")
    return plugin_id


def _all_surfaces() -> list[common_pb.RegistrationSurface]:
    return [
        *(_runtime_registration_surface(kind) for kind in RuntimeRegistrationKind),
        common_pb.REGISTRATION_SURFACE_CONDITIONAL_MIDDLEWARE_GUARDRAIL,
        common_pb.REGISTRATION_SURFACE_TRAFFIC_CHECK,
    ]


def _diagnostic_to_json(value: ConfigDiagnostic | dict[str, Any]) -> dict[str, Any]:
    if isinstance(value, ConfigDiagnostic):
        return value.to_json()
    return _normalize_diagnostic(value)


def _json_value(value: Json) -> Any:
    _validate_json_object_keys(value)
    return common_pb.JsonValue(json=json.dumps(value, separators=(",", ":"), allow_nan=False).encode("utf-8"))


def _decode_json_value(value: Any, field: str) -> Json:
    try:
        decoded = json.loads(value.json.decode("utf-8"), parse_constant=_reject_json_constant)
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise WorkerSdkError(f"{field} contains invalid JSON") from exc
    _validate_json_object_keys(decoded)
    return decoded


def _tool_execution_result_from_proto(value: Any) -> ToolExecutionResult:
    if not value.HasField("result"):
        raise WorkerSdkError("tool execution result is missing result")
    annotation = (
        _decode_json_value(value.annotation, "tool execution result annotation")
        if value.HasField("annotation")
        else None
    )
    return ToolExecutionResult(
        result=_decode_json_value(value.result, "tool execution result"),
        annotation=annotation,
    )


def _tool_execution_intercept_outcome_to_proto(value: ToolExecutionInterceptOutcome) -> Any:
    return _encode_payload(runtime_pb.ToolExecutionInterceptOutcome, value.to_json())


def _encode_payload(message_type: Any, value: Json) -> Any:
    if message_type not in (common_pb.JsonValue, llm_pb.MessageContent) and not isinstance(value, dict):
        raise WorkerSdkError(f"{message_type.DESCRIPTOR.name} payload must be a JSON object")
    _validate_json_object_keys(value)
    return _protocol.pack(message_type, value)


def _optional_payload(value: Json | None, message_type: Any = common_pb.JsonValue) -> Any:
    return None if value is None else _encode_payload(message_type, value)


def _datetime_to_unix_micros(value: datetime | None) -> int | None:
    if value is None:
        return None
    if not isinstance(value, datetime):
        raise TypeError("timestamp must be a datetime.datetime object")
    if value.tzinfo is None or value.utcoffset() is None:
        raise ValueError("timestamp datetime must be timezone-aware")
    epoch = datetime(1970, 1, 1, tzinfo=timezone.utc)
    delta = value.astimezone(timezone.utc) - epoch
    return (delta.days * 86_400 + delta.seconds) * 1_000_000 + delta.microseconds


def _data_schema_json(value: DataSchema | Mapping[str, Json] | None) -> dict[str, str] | None:
    if value is None:
        return None
    if isinstance(value, DataSchema):
        return value.to_json()
    if not isinstance(value, Mapping):
        raise TypeError("data_schema must be DataSchema, a mapping, or None")
    if set(value) != {"name", "version"}:
        raise ValueError("data_schema must contain exactly name and version")
    name = value["name"]
    version = value["version"]
    if not isinstance(name, str) or not isinstance(version, str):
        raise ValueError("data_schema name and version must be strings")
    return DataSchema(name=name, version=version).to_json()


def _log_severity_value(value: LogSeverity | str | None) -> str:
    if value is None:
        return ""
    if isinstance(value, LogSeverity):
        return value.value
    if not isinstance(value, str):
        raise TypeError("severity must be LogSeverity, a string, or None")
    normalized = value.strip().lower()
    if normalized == "warning":
        normalized = "warn"
    try:
        return LogSeverity(normalized).value
    except ValueError as exc:
        raise ValueError(f"invalid log severity: {value!r}") from exc


def _decode_payload(envelope: Any, field: str) -> Json:
    if envelope is None:
        raise WorkerSdkError(f"{field} is missing")
    try:
        value = _protocol.unpack(envelope)
        _validate_json_object_keys(value)
        return value
    except (ValueError, UnicodeDecodeError, json.JSONDecodeError) as error:
        raise WorkerSdkError(f"invalid {field}: {error}") from error


def _reject_json_constant(value: str) -> Json:
    raise WorkerSdkError(f"non-standard JSON constant {value!r} is not allowed")


def _validate_json_object_keys(value: Json) -> None:
    try:
        _protocol.validate_json_object_keys(value)
    except ValueError as error:
        raise WorkerSdkError(str(error)) from error


def _decode_optional_json(message: Any, field: str, *, default: Json) -> Json:
    if hasattr(message, "HasField") and not message.HasField(field):
        return default
    return _decode_payload(getattr(message, field), field)


async def _decode_optional_config_or_abort(message: Any, context: Any) -> Json:
    try:
        return _decode_optional_json(message, "config", default=None)
    except Exception as exc:  # noqa: BLE001 - malformed config is a protocol error.
        await context.abort(grpc.StatusCode.INVALID_ARGUMENT, f"invalid config: {exc}")
        raise AssertionError("context.abort should not return") from exc


def _json_response(value: Json) -> Any:
    return worker_pb.InvokeResponse(tool_value=_json_value(value))


def _validate_response(response: Any) -> None:
    try:
        _protocol.validate(response)
    except Exception as exc:  # noqa: BLE001 - invalid peer data is an SDK error.
        raise WorkerSdkError(f"invalid host response: {exc}") from exc


def _json_result_to_value(result: Any) -> Json:
    _validate_response(result)
    selected = result.WhichOneof("result")
    if selected == "error":
        raise _worker_error_to_sdk(result.error)
    if selected != "value":
        raise WorkerSdkError("missing RPC result")
    return _decode_payload(result.value, "RPC result")


def _stream_chunk_to_value(chunk: Any) -> Json:
    _validate_response(chunk)
    item = chunk.WhichOneof("item")
    if item == "error":
        raise _worker_error_to_sdk(chunk.error)
    if item != "value":
        raise WorkerSdkError("stream chunk is empty")
    return _decode_payload(chunk.value, "stream chunk")


def _worker_error_to_sdk(error: Any) -> WorkerSdkError:
    if error.code != "worker.cancelled" and error.HasField("http_status") and not _is_http_error_message(error.message):
        original = WorkerSdkError(http_error_message(error.http_status, error.message))
        return (
            _DownstreamError(original, error.downstream_continuation_id)
            if error.downstream_continuation_id
            else original
        )
    if error.code != "worker.cancelled" and _is_http_error_message(error.message):
        original = WorkerSdkError(error.message)
    else:
        original = WorkerSdkError(f"{error.code}: {error.message}")
    if error.downstream_continuation_id:
        return _DownstreamError(original, error.downstream_continuation_id)
    return original


def _sdk_error_to_worker(error: BaseException) -> Any:
    continuation_id = None
    if isinstance(error, _DownstreamError):
        continuation_id = error.continuation_id
        error = error.original
    elif isinstance(error, grpc.aio.AioRpcError):
        continuation_id = dict(error.trailing_metadata() or ()).get(_DOWNSTREAM_CONTINUATION_METADATA)
    code = "worker.error"
    if isinstance(error, WorkerSdkError):
        code = "worker.sdk_error"
    result = common_pb.WorkerError(code=code, message=str(error), retryable=False)
    if _is_http_error_message(str(error)):
        result.http_status = int(str(error).split(":", 1)[0][5:])
    if isinstance(continuation_id, str) and continuation_id:
        result.downstream_continuation_id = continuation_id
    return result


def _cancelled_worker_error(reason: str) -> Any:
    return common_pb.WorkerError(
        code="worker.cancelled",
        message=f"worker invocation was cancelled: {reason}",
        retryable=False,
    )


def _ack_to_result(response: Any) -> None:
    # Runtime operation failures arrive as standard gRPC status.
    return None


@contextlib.contextmanager
def _bind_invocation_scope(request: Any) -> Generator[None]:
    scope = None
    if request.HasField("scope"):
        scope_stack_id = request.scope.scope_stack_id
        parent_scope_id = request.scope.parent_scope_id or None
        if not scope_stack_id:
            if parent_scope_id is not None:
                raise WorkerSdkError("parent_scope_id requires scope_stack_id")
            raise WorkerSdkError("scope_stack_id must not be empty")
        scope = _BoundScopeContext(
            scope_stack_id=scope_stack_id,
            parent_scope_id=parent_scope_id,
        )
    token = _SCOPE_CONTEXT.set(scope)
    callback_token = CALLBACK_NAME.set(request.registration_name)
    try:
        yield
    finally:
        CALLBACK_NAME.reset(callback_token)
        _SCOPE_CONTEXT.reset(token)


async def _maybe_await(value: Any) -> Any:
    if inspect.isawaitable(value):
        return await value
    return value


async def _as_async_iter(value: Iterable[Json] | AsyncIterator[Json]) -> AsyncGenerator[Json, None]:
    if isinstance(value, AsyncIterator):
        try:
            async for item in value:
                yield item
        finally:
            close = getattr(value, "aclose", None)
            if close is not None:
                await close()
        return
    if isinstance(value, (str, bytes, bytearray, Mapping)):
        raise WorkerSdkError("stream callback must return an iterable of JSON chunks, not a scalar or mapping")
    if not isinstance(value, Iterable):
        raise WorkerSdkError("stream callback must return an iterable or async iterator of JSON chunks")
    iterator = iter(value)
    try:
        for item in iterator:
            yield item
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()


def _runtime_registration_surface(kind: RuntimeRegistrationKind | str) -> common_pb.RegistrationSurface:
    return common_pb.RegistrationSurface.Value("REGISTRATION_SURFACE_" + RuntimeRegistrationKind(kind).value.upper())


def _runtime_registration_kind(surface: int) -> RuntimeRegistrationKind:
    try:
        name = common_pb.RegistrationSurface.Name(surface).removeprefix("REGISTRATION_SURFACE_").lower()
        return RuntimeRegistrationKind(name)
    except ValueError as exc:
        raise WorkerSdkError(f"unknown runtime registration kind: {surface}") from exc


def _proto_scope_type(scope_type: ScopeType | str) -> common_pb.ScopeType:
    return common_pb.ScopeType.Value("SCOPE_TYPE_" + ScopeType(scope_type).value.upper())


def _required_env(name: str) -> str:
    value = os.environ.get(name)
    if not value:
        raise WorkerSdkError(f"environment variable {name} is required")
    return value


def _grpc_target(endpoint: str) -> str:
    if endpoint.startswith("unix://"):
        path = endpoint.removeprefix("unix://")
        if not path:
            raise WorkerSdkError("unix endpoint path cannot be empty")
        return "unix:" + path
    if not endpoint.startswith(("tcp://", "http://")):
        raise WorkerSdkError(f"unsupported endpoint {endpoint!r}")

    parsed = urlsplit(endpoint)
    try:
        port = parsed.port
    except ValueError as exc:
        raise WorkerSdkError(f"invalid endpoint {endpoint!r}: {exc}") from exc
    if (
        parsed.username is not None
        or parsed.password is not None
        or parsed.hostname is None
        or port is None
        or parsed.path not in ("", "/")
        or parsed.query
        or parsed.fragment
    ):
        raise WorkerSdkError(f"invalid endpoint {endpoint!r}")

    host = parsed.hostname
    if host.lower() != "localhost":
        try:
            address = ipaddress.ip_address(host)
        except ValueError as exc:
            raise WorkerSdkError(f"endpoint host {host!r} must be an explicit loopback address") from exc
        if not address.is_loopback:
            raise WorkerSdkError(f"endpoint host {host!r} is not a loopback address")
    return parsed.netloc


def _open_host_channel(
    endpoint: str, *, max_message_bytes: int | None = None, by_name: dict[str, int] | None = None
) -> Any:
    """Open a bounded continuation channel while retaining Unix socket authority."""
    target = _grpc_target(endpoint)
    limit = _worker_max_message_bytes() if max_message_bytes is None else max_message_bytes
    if by_name is None:
        by_name = named_message_limits()
    authority = (("grpc.default_authority", "localhost"),) if endpoint.startswith("unix://") else ()
    return RpcHostChannel(target, limit, by_name, authority)


def _announced_worker_endpoint(worker_endpoint: str, bound_port: int) -> str:
    target = _grpc_target(worker_endpoint)
    if target.startswith("unix:"):
        return worker_endpoint
    host, _, port = target.rpartition(":")
    if port == "0":
        return f"http://{host}:{bound_port}"
    return f"http://{host}:{port}"


def _write_endpoint_file(path: Path, endpoint: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as temporary_file:
            temporary_path = Path(temporary_file.name)
            temporary_file.write(endpoint)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


async def _unlink_unix_socket(endpoint: str) -> None:
    if endpoint.startswith("unix://"):
        path = Path(endpoint.removeprefix("unix://"))
        try:
            mode = path.lstat().st_mode
        except FileNotFoundError:
            return
        if not stat.S_ISSOCK(mode):
            raise WorkerSdkError(f"worker socket path {path} exists and is not a socket")
        try:
            _, writer = await asyncio.wait_for(asyncio.open_unix_connection(path), timeout=1)
        except (ConnectionRefusedError, FileNotFoundError):
            path.unlink(missing_ok=True)
        except TimeoutError as exc:
            raise WorkerSdkError(f"timed out while probing worker socket path {path}") from exc
        except OSError as exc:
            raise WorkerSdkError(f"unable to determine whether worker socket path {path} is active") from exc
        else:
            writer.close()
            with contextlib.suppress(TimeoutError):
                await asyncio.wait_for(writer.wait_closed(), timeout=1)
            raise WorkerSdkError(f"worker socket path {path} is already active")


def http_error_message(status: int, message: str) -> str:
    """Format an HTTP error status (400–599) for Relay plugin error forwarding."""
    if not isinstance(status, int) or not 400 <= status <= 599:
        raise ValueError("plugin HTTP error status must be between 400 and 599")
    return f"HTTP {status}: {message}"


def _is_http_error_message(message: str) -> bool:
    prefix = "HTTP "
    if not message.startswith(prefix):
        return False
    code, separator, _body = message[len(prefix) :].partition(": ")
    return bool(separator) and len(code) == 3 and code.isascii() and code.isdigit() and 400 <= int(code) <= 599


def _empty() -> Any:
    from google.protobuf.empty_pb2 import Empty

    return Empty()


def _guardrail(reason: str | None) -> Any:
    return (
        runtime_pb.GuardrailDecision(allow=_empty())
        if reason is None
        else runtime_pb.GuardrailDecision(block_reason=reason)
    )
