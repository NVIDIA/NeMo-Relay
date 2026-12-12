# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for NeMo Relay Python type bindings."""

import gc
import http.server
import json
import subprocess
import sys
import textwrap
import threading
import weakref
from collections import UserList
from collections.abc import Callable, Generator, Iterable
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from pathlib import Path
from typing import Final, Protocol, TypedDict, cast
from uuid import uuid4

import pytest

import nemo_relay
from nemo_relay import (
    AnnotatedLLMRequest,
    AtifExporter,
    AtofExporter,
    AtofExporterConfig,
    AtofExporterMode,
    AtofStreamSinkConfig,
    ExporterRuntimeDiagnostic,
    ExporterRuntimeDiagnostics,
    Json,
    JsonObject,
    LLMAttributes,
    LLMRequest,
    LogSeverity,
    MarkEvent,
    MetricKind,
    MetricMeasurement,
    MetricTemporality,
    MetricValueType,
    OpenTelemetryConfig,
    OpenTelemetryFileSinkConfig,
    OpenTelemetryLogConfig,
    OpenTelemetryLogSubscriber,
    OpenTelemetryMetricConfig,
    OpenTelemetryMetricSubscriber,
    OpenTelemetrySubscriber,
    OpenTelemetryTlsConfig,
    ScopeAttributes,
    ScopeEvent,
    ScopeType,
    ToolAttributes,
    ToolExecutionResult,
    _native,
    llm,
    scope,
    subscribers,
    tools,
)
from nemo_relay.codecs import OpenAIChatCodec


class _OtelCollectorHandler(http.server.BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        length = int(self.headers.get("content-length", "0"))
        body = self.rfile.read(length)
        server = cast("_OtelCollectorServer", self.server)
        server.requests.append(
            {
                "path": self.path,
                "headers": dict(self.headers.items()),
                "body": body,
            }
        )
        self.send_response(server.response_status)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:  # noqa: ARG002
        return


class _CollectorRequest(TypedDict):
    path: str
    headers: dict[str, str]
    body: bytes


class _OtelCollector:
    server: "_OtelCollectorServer"

    def __init__(self, response_status: int = 200) -> None:
        self.response_status = response_status

    def __enter__(self) -> "_OtelCollector":
        self.server = _OtelCollectorServer(("127.0.0.1", 0), _OtelCollectorHandler)
        self.server.requests = []
        self.server.response_status = self.response_status
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=1)

    @property
    def endpoint(self) -> str:
        return f"http://127.0.0.1:{self.server.server_port}/v1/traces"

    def requests(self) -> list[_CollectorRequest]:
        return list(self.server.requests)


class _OtelCollectorServer(http.server.ThreadingHTTPServer):
    requests: list[_CollectorRequest]
    response_status: int


def _encode_varint(value: int) -> bytes:
    result = bytearray()
    while value >= 0x80:
        result.append((value & 0x7F) | 0x80)
        value >>= 7
    result.append(value)
    return bytes(result)


def _otlp_string_attribute(key: str, value: str) -> bytes:
    key_bytes = key.encode()
    value_bytes = value.encode()
    any_value = b"\x0a" + _encode_varint(len(value_bytes)) + value_bytes
    return b"\x0a" + _encode_varint(len(key_bytes)) + key_bytes + b"\x12" + _encode_varint(len(any_value)) + any_value


def _exported(requests: Iterable[_CollectorRequest], payload: bytes) -> bool:
    return any(payload in request["body"] for request in requests)


def _scope_event(events, name: str, category: str, scope_category: str) -> ScopeEvent:
    return next(
        event
        for event in events
        if event.name == name
        and isinstance(event, ScopeEvent)
        and event.category == category
        and event.scope_category == scope_category
    )


class _Exporter(Protocol):
    def register(self, name: str) -> None: ...
    def deregister(self, name: str) -> bool: ...
    def force_flush(self) -> None: ...
    def shutdown(self) -> None: ...


@contextmanager
def _registered(exporter: _Exporter) -> Generator[None]:
    subscriber_name = f"py_registered_{uuid4().hex}"
    exporter.register(subscriber_name)
    try:
        yield
        subscribers.flush()
        exporter.force_flush()
    finally:
        exporter.deregister(subscriber_name)
        exporter.shutdown()


class _Held(str):
    holder: object


def _atof_exporter_config_holding(held: _Held) -> object:
    config = AtofExporterConfig()
    config.headers["held"] = held
    config.header_env["held"] = held
    return config


def _atof_stream_sink_config_holding(held: _Held) -> object:
    config = AtofStreamSinkConfig("http://localhost:8080/events")
    config.headers["held"] = held
    config.header_env["held"] = held
    return config


def _trace_config_holding(held: _Held) -> object:
    config = OpenTelemetryConfig("full", "http://localhost:4318/v1/traces")
    config.headers["held"] = held
    config.header_env["held"] = held
    config.resource_attributes["held"] = held
    config.mark_exclude_names.append(held)
    config.attribute_mappings.append({"key": held, "alias": "alias"})
    config.promote_metadata_prefixes.append(held)
    config.promote_resource_metadata_prefixes.append(held)
    return config


def _file_sink_config_holding(held: _Held) -> object:
    config = OpenTelemetryFileSinkConfig("full", "traces")
    config.mark_exclude_names.append(held)
    config.attribute_mappings.append({"key": held, "alias": "alias"})
    config.promote_metadata_prefixes.append(held)
    config.promote_resource_metadata_prefixes.append(held)
    return config


def _log_config_holding(held: _Held) -> object:
    config = OpenTelemetryLogConfig("http://localhost:4318/v1/logs")
    config.headers["held"] = held
    config.header_env["held"] = held
    config.resource_attributes["held"] = held
    return config


def _metric_config_holding(held: _Held) -> object:
    config = OpenTelemetryMetricConfig("http://localhost:4318/v1/metrics")
    config.headers["held"] = held
    config.header_env["held"] = held
    config.resource_attributes["held"] = held
    return config


_CONVERSION_WAIT_SECONDS: Final = 10.0


class _ConvertedList(UserList[Json]):
    def __init__(self, items: list[Json], during_conversion: Callable[[], None]) -> None:
        super().__init__(items)
        self._during_conversion = during_conversion

    def __len__(self) -> int:
        self._during_conversion()
        return super().__len__()


def _annotated_request() -> object:
    return AnnotatedLLMRequest(messages=[{"role": "user", "content": "before"}])


def _trace_config() -> object:
    return OpenTelemetryConfig("full", "http://localhost:4318/v1/traces")


class TestScopeType:
    def test_all_variants_exist(self) -> None:
        variants = [
            ScopeType.Agent,
            ScopeType.Function,
            ScopeType.Tool,
            ScopeType.Llm,
            ScopeType.Retriever,
            ScopeType.Embedder,
            ScopeType.Reranker,
            ScopeType.Guardrail,
            ScopeType.Evaluator,
            ScopeType.Custom,
            ScopeType.Unknown,
        ]
        assert len(variants) == 11

    def test_repr(self) -> None:
        assert "Agent" in repr(ScopeType.Agent)


class TestScopeAttributes:
    def test_parallel_is_int(self) -> None:
        assert isinstance(ScopeAttributes.PARALLEL, int)
        assert ScopeAttributes.PARALLEL == 0b01

    def test_relocatable_is_int(self) -> None:
        assert isinstance(ScopeAttributes.RELOCATABLE, int)
        assert ScopeAttributes.RELOCATABLE == 0b10

    def test_construct_from_value(self) -> None:
        attrs = ScopeAttributes(ScopeAttributes.PARALLEL)
        assert attrs.is_parallel
        assert not attrs.is_relocatable

    def test_construct_combined(self) -> None:
        attrs = ScopeAttributes(ScopeAttributes.PARALLEL | ScopeAttributes.RELOCATABLE)
        assert attrs.is_parallel
        assert attrs.is_relocatable

    def test_or_operator(self) -> None:
        a = ScopeAttributes(ScopeAttributes.PARALLEL)
        b = ScopeAttributes(ScopeAttributes.RELOCATABLE)
        combined = a | b
        assert combined.is_parallel
        assert combined.is_relocatable

    def test_value_getter(self) -> None:
        attrs = ScopeAttributes(ScopeAttributes.PARALLEL)
        assert attrs.value == ScopeAttributes.PARALLEL

    def test_and_operator_and_repr(self) -> None:
        combined = ScopeAttributes(ScopeAttributes.PARALLEL | ScopeAttributes.RELOCATABLE)
        parallel_only = ScopeAttributes(ScopeAttributes.PARALLEL)
        intersected = combined & parallel_only
        assert intersected.is_parallel
        assert not intersected.is_relocatable
        assert "ScopeAttributes" in repr(intersected)


class TestToolAttributes:
    def test_remote_is_int(self) -> None:
        assert isinstance(ToolAttributes.REMOTE, int)
        assert ToolAttributes.REMOTE == 0b01

    def test_construct(self) -> None:
        attrs = ToolAttributes(ToolAttributes.REMOTE)
        assert attrs.is_remote

    def test_empty(self) -> None:
        attrs = ToolAttributes(0)
        assert not attrs.is_remote

    def test_or_and_and_repr(self) -> None:
        remote = ToolAttributes(ToolAttributes.REMOTE)
        empty = ToolAttributes(0)
        combined = remote | empty
        intersected = remote & empty
        assert combined.is_remote
        assert not intersected.is_remote
        assert remote.value == ToolAttributes.REMOTE
        assert "ToolAttributes" in repr(remote)


class TestLLMAttributes:
    def test_stateful_is_int(self) -> None:
        assert isinstance(LLMAttributes.STATEFUL, int)

    def test_streaming_is_int(self) -> None:
        assert isinstance(LLMAttributes.STREAMING, int)

    def test_construct_combined(self) -> None:
        attrs = LLMAttributes(LLMAttributes.STATEFUL | LLMAttributes.STREAMING)
        assert attrs.is_stateful
        assert attrs.is_streaming

    def test_or_and_and_repr(self) -> None:
        stateful = LLMAttributes(LLMAttributes.STATEFUL)
        streaming = LLMAttributes(LLMAttributes.STREAMING)
        combined = stateful | streaming
        intersected = combined & stateful
        assert combined.is_streaming
        assert intersected.is_stateful
        assert not intersected.is_streaming
        assert combined.value == LLMAttributes.STATEFUL | LLMAttributes.STREAMING
        assert "LLMAttributes" in repr(combined)


class TestLLMRequest:
    @pytest.mark.parametrize(
        "content",
        [
            pytest.param({"nested": ["payload", None]}, id="object"),
            pytest.param(["payload"], id="list"),
            pytest.param("payload", id="string"),
            pytest.param(42, id="integer"),
            pytest.param(1.5, id="float"),
            pytest.param(True, id="boolean"),
            pytest.param(None, id="null"),
        ],
    )
    def test_content_preserves_json_value_and_type(self, content: Json) -> None:
        request = LLMRequest({}, content)
        observed = request.content
        assert observed == content
        assert type(observed) is type(content)

    def test_constructor(self) -> None:
        req = LLMRequest({"Authorization": "Bearer token"}, {"messages": []})
        assert req.headers == {"Authorization": "Bearer token"}
        assert req.content == {"messages": []}

    def test_empty_headers(self) -> None:
        req = LLMRequest({}, {"q": "test"})
        assert req.headers == {}

    def test_repr(self) -> None:
        req = LLMRequest({}, {"model": "gpt-4"})
        r = repr(req)
        assert "LLMRequest" in r

    def test_headers_must_be_dict(self) -> None:
        with pytest.raises(TypeError, match="not an instance of 'dict'"):
            LLMRequest(cast(dict[str, str], []), {"model": "gpt-4"})


class TestHandleTypes:
    def test_scope_type_roundtrip_all_variants(self) -> None:
        variants = [
            ScopeType.Agent,
            ScopeType.Function,
            ScopeType.Tool,
            ScopeType.Llm,
            ScopeType.Retriever,
            ScopeType.Embedder,
            ScopeType.Reranker,
            ScopeType.Guardrail,
            ScopeType.Evaluator,
            ScopeType.Custom,
            ScopeType.Unknown,
        ]

        for variant in variants:
            handle = scope.push(f"scope-{variant!r}", variant)
            try:
                assert handle.scope_type == variant
            finally:
                scope.pop(handle)

    def test_scope_handle_properties_and_repr(self) -> None:
        handle = scope.push(
            "typed_scope",
            ScopeType.Agent,
            attributes=ScopeAttributes(ScopeAttributes.PARALLEL | ScopeAttributes.RELOCATABLE),
            data={"scope": True},
            metadata={"meta": "scope"},
        )
        try:
            assert handle.name == "typed_scope"
            assert handle.scope_type == ScopeType.Agent
            assert handle.attributes.is_parallel
            assert handle.attributes.is_relocatable
            assert handle.data == {"scope": True}
            assert handle.metadata == {"meta": "scope"}
            assert "ScopeHandle" in repr(handle)
        finally:
            scope.pop(handle)

    def test_tool_handle_properties_and_repr(self) -> None:
        parent = scope.push("typed_tool_parent", ScopeType.Agent)
        try:
            handle = tools.call(
                "typed_tool",
                {"x": 1},
                attributes=ToolAttributes(ToolAttributes.REMOTE),
                data={"tool": "data"},
                metadata={"tool": "meta"},
            )
            try:
                assert handle.name == "typed_tool"
                assert handle.attributes.is_remote
                assert handle.parent_uuid == parent.uuid
                assert handle.data == {"tool": "data"}
                assert handle.metadata == {"tool": "meta"}
                assert "ToolHandle" in repr(handle)
            finally:
                tools.call_end(handle, ToolExecutionResult({"ok": True}))
        finally:
            scope.pop(parent)

    def test_llm_handle_properties_and_repr(self) -> None:
        parent = scope.push("typed_llm_parent", ScopeType.Agent)
        request = LLMRequest({}, {"messages": [], "model": "typed-model"})
        try:
            handle = llm.call(
                "typed_llm",
                request,
                attributes=LLMAttributes(LLMAttributes.STATEFUL | LLMAttributes.STREAMING),
                data={"llm": "data"},
                metadata={"llm": "meta"},
                model_name="typed-model",
            )
            try:
                assert handle.name == "typed_llm"
                assert handle.attributes.is_stateful
                assert handle.attributes.is_streaming
                assert handle.parent_uuid == parent.uuid
                assert handle.data == {"llm": "data"}
                assert handle.metadata == {"llm": "meta"}
                assert "LLMHandle" in repr(handle)
            finally:
                llm.call_end(handle, {"ok": True})
        finally:
            scope.pop(parent)


class TestConcreteEvents:
    def test_event_properties_include_tool_and_llm_fields(self) -> None:
        events = []
        subscribers.register("py_event_types_sub", lambda event: events.append(event))
        parent = scope.push("event_root", ScopeType.Agent, data={"root": True}, metadata={"meta": "root"})
        request = LLMRequest({}, {"messages": [{"role": "user", "content": "hi"}], "model": "event-model"})

        try:
            tool_handle = tools.call(
                "event_tool",
                {"x": 1},
                data={"tool": "start"},
                metadata={"tool_meta": True},
                tool_call_id="tool-call-123",
            )
            tools.call_end(
                tool_handle,
                ToolExecutionResult({"y": 2}),
                data={"tool": "end"},
                metadata={"tool_end": True},
            )

            llm_handle = llm.call(
                "event_llm",
                request,
                data={"llm": "start"},
                metadata={"llm_meta": True},
                model_name="event-model",
            )
            llm.call_end(llm_handle, {"message": "hello"}, data={"llm": "end"}, metadata={"llm_end": True})

            scope.event("event_mark", handle=parent, data={"mark": True}, metadata={"mark_meta": True})
        finally:
            scope.pop(parent)
            try:
                subscribers.flush()
            finally:
                subscribers.deregister("py_event_types_sub")

        tool_start = _scope_event(events, "event_tool", "tool", "start")
        tool_end = _scope_event(events, "event_tool", "tool", "end")
        llm_start = _scope_event(events, "event_llm", "llm", "start")
        llm_end = _scope_event(events, "event_llm", "llm", "end")
        mark = next(event for event in events if event.name == "event_mark" and isinstance(event, MarkEvent))

        assert tool_start.data == {"x": 1}
        assert tool_start.category_profile == {"tool_call_id": "tool-call-123"}
        assert tool_end.uuid == tool_start.uuid
        assert tool_end.data == {"y": 2}
        assert tool_end.metadata == {"tool_meta": True, "tool_end": True}

        assert llm_start.data == {"headers": request.headers, "content": request.content}
        assert llm_start.category_profile == {"model_name": "event-model"}
        assert llm_end.uuid == llm_start.uuid
        assert llm_end.data == {"message": "hello"}
        assert llm_end.metadata == {"llm_meta": True, "llm_end": True, "otel.status_code": "OK"}

        assert mark.kind == "mark"
        assert mark.parent_uuid == parent.uuid
        assert mark.data == {"mark": True}
        assert mark.metadata == {"mark_meta": True}
        assert "MarkEvent" in repr(mark)
        assert "T" in mark.timestamp

    def test_scope_type_is_only_present_on_scope_events(self) -> None:
        events = []
        subscribers.register("py_scope_type_contract_sub", lambda event: events.append(event))
        parent = scope.push("scope_contract_root", ScopeType.Agent)

        try:
            child = scope.push("scope_contract_child", ScopeType.Function)
            tool_handle = tools.call("scope_contract_tool", {"x": 1})
            tools.call_end(tool_handle, ToolExecutionResult({"y": 2}))
            llm_handle = llm.call("scope_contract_llm", LLMRequest({}, {"messages": [], "model": "m"}))
            llm.call_end(llm_handle, {"done": True})
            scope.pop(child)
        finally:
            scope.pop(parent)
            try:
                subscribers.flush()
            finally:
                subscribers.deregister("py_scope_type_contract_sub")

        scope_start = _scope_event(events, "scope_contract_child", "function", "start")
        tool_start = _scope_event(events, "scope_contract_tool", "tool", "start")
        llm_start = _scope_event(events, "scope_contract_llm", "llm", "start")

        assert scope_start.category == "function"
        assert tool_start.category == "tool"
        assert llm_start.category == "llm"


class TestAtifExporterType:
    def test_exporter_register_export_clear_and_repr(self) -> None:
        exporter = AtifExporter(
            "session-types",
            "py-agent",
            "1.0.0",
            model_name="typed-model",
            tool_definitions=[{"name": "typed_tool"}],
            extra={"team": "qa"},
        )
        assert "<AtifExporter>" in repr(exporter)

        exporter.register("py_atif_exporter")
        parent = scope.push("atif_root", ScopeType.Agent)
        request = LLMRequest({}, {"messages": [{"role": "user", "content": "hello"}], "model": "typed-model"})

        try:
            handle = llm.call("atif_llm", request, model_name="typed-model")
            llm.call_end(handle, {"content": "world"})

            exported_all = exporter.export()
            exported = exporter.export()
            exported_json_all = json.loads(exporter.export_json())
            exported_json = json.loads(exporter.export_json())
            agent = cast(JsonObject, exported["agent"])

            assert exported_all["session_id"] == "session-types"
            assert exported["session_id"] == "session-types"
            assert cast(str, agent["name"]) == "py-agent"
            assert cast(list[JsonObject], agent["tool_definitions"]) == [{"name": "typed_tool"}]
            assert cast(JsonObject, agent["extra"]) == {"team": "qa"}
            assert exported["steps"]
            assert exported_json_all["session_id"] == "session-types"
            assert exported_json["session_id"] == "session-types"

            exporter.clear()
            assert exporter.export()["steps"] == []
        finally:
            scope.pop(parent)
            assert exporter.deregister("py_atif_exporter") is True
            assert exporter.deregister("py_atif_exporter") is False


class TestAtofExporterRuntimeDiagnostics:
    def test_file_sink_records_nothing(self, tmp_path: Path) -> None:
        config = AtofExporterConfig()
        config.output_directory = str(tmp_path)
        config.filename = "events.jsonl"
        exporter = AtofExporter(config)
        exporter.register("py_atof_file_diagnostics")
        try:
            scope.event("py_atof_file_mark")
            subscribers.flush()
            exporter.force_flush()
        finally:
            exporter.deregister("py_atof_file_diagnostics")
            exporter.shutdown()
        diagnostics = exporter.runtime_diagnostics()
        assert isinstance(diagnostics, ExporterRuntimeDiagnostics)
        assert diagnostics.entries == []
        assert diagnostics.get("atof.stream_delivery_failed") is None

    def test_rejected_stream_deliveries_are_recorded(self) -> None:
        with _OtelCollector(response_status=503) as collector:
            config = AtofExporterConfig()
            config.sink_type = "stream"
            config.url = collector.endpoint
            config.transport = "http_post"
            exporter = AtofExporter(config)
            assert exporter.runtime_diagnostics().entries == []
            exporter.register("py_atof_rejected_diagnostics")
            try:
                scope.event("py_atof_rejected_mark")
                subscribers.flush()
                exporter.force_flush()
            finally:
                exporter.deregister("py_atof_rejected_diagnostics")
                exporter.shutdown()
            origin = f"http://127.0.0.1:{collector.server.server_port}"

        failed = exporter.runtime_diagnostics().get("atof.stream_delivery_failed")
        assert isinstance(failed, ExporterRuntimeDiagnostic)
        assert failed.count == 1
        assert failed.message == f"ATOF http_post stream to {origin} returned status 503 Service Unavailable"
        assert collector.endpoint not in failed.message
        assert [entry.code for entry in exporter.runtime_diagnostics().entries] == ["atof.stream_delivery_failed"]

    @pytest.mark.parametrize(
        ("former_name", "replacement"),
        [
            ("OpenTelemetryRuntimeDiagnostic", ExporterRuntimeDiagnostic),
            ("OpenTelemetryRuntimeDiagnostics", ExporterRuntimeDiagnostics),
        ],
    )
    def test_former_opentelemetry_names_warn_and_resolve_to_the_exporter_types(
        self,
        former_name: str,
        replacement: type[ExporterRuntimeDiagnostic] | type[ExporterRuntimeDiagnostics],
    ) -> None:
        with pytest.warns(DeprecationWarning, match=f"use nemo_relay.{replacement.__name__}$"):
            assert getattr(nemo_relay, former_name) is replacement

    def test_star_import_keeps_the_former_names(self) -> None:
        namespace: dict[str, object] = {}
        with pytest.warns(DeprecationWarning, match="OpenTelemetryRuntimeDiagnostic"):
            exec("from nemo_relay import *", namespace)
        assert namespace["OpenTelemetryRuntimeDiagnostic"] is ExporterRuntimeDiagnostic
        assert namespace["OpenTelemetryRuntimeDiagnostics"] is ExporterRuntimeDiagnostics

    def test_unknown_module_attribute_raises_attribute_error(self) -> None:
        missing = "does_not_exist"
        with pytest.raises(AttributeError, match=missing):
            getattr(nemo_relay, missing)


class TestAtofExporterType:
    def test_config_defaults_mutation_and_repr(self, tmp_path) -> None:
        config = AtofExporterConfig()

        assert config.mode == AtofExporterMode.Append
        assert config.filename.startswith("nemo-relay-events-")
        assert config.filename.endswith(".jsonl")
        assert config.sink_type == "file"
        assert "AtofExporterConfig" in repr(config)

        config.output_directory = str(tmp_path)
        config.mode = AtofExporterMode.Overwrite
        config.filename = "events.jsonl"
        config.sink_type = "stream"
        config.url = "http://localhost:8080/events"
        config.transport = "http_post"
        config.headers = {"X-Test": "yes"}
        config.header_env = {"authorization": "NEMO_RELAY_ATOF_AUTH"}
        config.timeout_millis = 1000
        config.field_name_policy = "replace_dots"

        assert config.output_directory == str(tmp_path)
        assert config.mode == AtofExporterMode.Overwrite
        assert config.filename == "events.jsonl"
        assert config.url == "http://localhost:8080/events"
        assert config.transport == "http_post"
        assert config.headers == {"X-Test": "yes"}
        assert config.header_env == {"authorization": "NEMO_RELAY_ATOF_AUTH"}
        assert config.timeout_millis == 1000
        assert config.field_name_policy == "replace_dots"

    def test_stream_sink_headers_over_plain_http_need_allow_insecure(self) -> None:
        config = AtofExporterConfig()
        config.sink_type = "stream"
        config.url = "http://collector.example:8080/events"
        config.headers = {"authorization": "Bearer token"}
        assert config.allow_insecure is False

        with pytest.raises(RuntimeError, match="configured headers require https"):
            AtofExporter(config)

        config.allow_insecure = True
        exporter = AtofExporter(config)
        exporter.shutdown()

    def test_stream_sink_requires_url(self) -> None:
        config = AtofExporterConfig()
        config.sink_type = "stream"

        with pytest.raises(ValueError, match="stream sink requires url"):
            AtofExporter(config)

    def test_endpoint_field_name_policy_is_validated(self) -> None:
        config = AtofExporterConfig()
        config.sink_type = "stream"
        config.url = "http://localhost:8080/events"
        config.field_name_policy = "bogus"

        with pytest.raises(ValueError, match="field_name_policy"):
            AtofExporter(config)

    def test_stream_sink_in_place_header_edits_reach_the_exporter(self, monkeypatch: pytest.MonkeyPatch) -> None:
        variable = f"NEMO_RELAY_PY_ATOF_IN_PLACE_HEADER_{uuid4().hex}"
        monkeypatch.setenv(variable, "from-env")
        with _OtelCollector() as collector:
            config = AtofExporterConfig()
            config.sink_type = "stream"
            config.url = collector.endpoint
            config.headers["x-relay-route"] = "in-place"
            config.header_env["x-relay-env"] = variable

            with _registered(AtofExporter(config)):
                scope.pop(scope.push("atof_in_place_scope", ScopeType.Agent))
            requests = collector.requests()

        assert {request["headers"]["x-relay-route"] for request in requests} == {"in-place"}
        assert {request["headers"]["x-relay-env"] for request in requests} == {"from-env"}

    def test_exporter_lifecycle_writes_raw_jsonl_events(self, tmp_path) -> None:
        config = AtofExporterConfig()
        config.output_directory = str(tmp_path)
        config.mode = AtofExporterMode.Overwrite
        config.filename = "events.jsonl"

        exporter = AtofExporter(config)
        assert "<AtofExporter>" in repr(exporter)
        assert exporter.path is not None
        assert exporter.path.endswith("events.jsonl")

        subscriber_name = f"py_atof_{uuid4().hex}"
        exporter.register(subscriber_name)
        try:
            handle = scope.push("atof_scope", ScopeType.Agent, input={"scope": True})
            try:
                scope.event("atof_mark", handle=handle, data={"step": 1})
            finally:
                scope.pop(handle, output={"done": True})
        finally:
            assert exporter.deregister(subscriber_name) is True
            assert exporter.deregister(subscriber_name) is False
            exporter.force_flush()
            exporter.shutdown()
            subscribers.deregister(subscriber_name)

        lines = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
        assert [line["kind"] for line in lines] == ["scope", "mark", "scope"]
        assert lines[0]["name"] == "atof_scope"
        assert lines[1]["data"] == {"step": 1}
        assert lines[2]["scope_category"] == "end"

    def test_append_and_overwrite_modes(self, tmp_path) -> None:
        path = tmp_path / "events.jsonl"
        path.write_text('{"existing": true}\n')

        append_config = AtofExporterConfig()
        append_config.output_directory = str(tmp_path)
        append_config.filename = "events.jsonl"
        append_exporter = AtofExporter(append_config)
        append_exporter.shutdown()
        assert path.read_text().startswith('{"existing": true}\n')

        overwrite_config = AtofExporterConfig()
        overwrite_config.output_directory = str(tmp_path)
        overwrite_config.mode = AtofExporterMode.Overwrite
        overwrite_config.filename = "events.jsonl"
        overwrite_exporter = AtofExporter(overwrite_config)
        overwrite_exporter.shutdown()
        assert path.read_text() == ""


class TestOpenTelemetryTypes:
    @pytest.mark.parametrize("signal", ["traces", "logs", "metrics"])
    def test_signal_subscribers_expose_runtime_diagnostics(self, signal) -> None:
        if signal == "traces":
            subscriber = OpenTelemetrySubscriber(OpenTelemetryConfig("full", "http://127.0.0.1:4318"))
        elif signal == "logs":
            subscriber = OpenTelemetryLogSubscriber(OpenTelemetryLogConfig("http://127.0.0.1:4318"))
        else:
            subscriber = OpenTelemetryMetricSubscriber(OpenTelemetryMetricConfig("http://127.0.0.1:4318"))

        subscriber_name = f"py_otel_{signal}_diagnostics_{uuid4().hex}"
        subscriber.register(subscriber_name)
        try:
            for _ in range(3):
                scope.event(
                    "invalid_metric",
                    data={"measurements": []},
                    data_schema={"name": "nemo.relay.metric_measurements", "version": "999"},
                )
            subscribers.flush()

            diagnostics = subscriber.runtime_diagnostics()
            assert isinstance(diagnostics, ExporterRuntimeDiagnostics)
            diagnostic = diagnostics.get("otel.metric_mark_invalid")
            assert diagnostic is not None
            assert diagnostic.count == 3
            assert "unsupported metric schema version" in diagnostic.message
            assert [entry.code for entry in diagnostics.entries] == ["otel.metric_mark_invalid"]
        finally:
            subscriber.deregister(subscriber_name)
            subscriber.shutdown()

    @pytest.mark.parametrize("signal", ["traces", "logs", "metrics"])
    def test_signal_subscriber_release_delivers_queued_event(self, signal: str) -> None:
        script = textwrap.dedent(
            """
            import sys
            import threading

            from nemo_relay import (
                Event,
                OpenTelemetryConfig,
                OpenTelemetryLogConfig,
                OpenTelemetryLogSubscriber,
                OpenTelemetryMetricConfig,
                OpenTelemetryMetricSubscriber,
                OpenTelemetrySubscriber,
                scope,
                subscribers,
            )

            sys.setswitchinterval(1000)
            entered = threading.Event()
            released = threading.Event()
            delivered: list[str] = []


            def sink(event: Event) -> None:
                if event.name == "pending":
                    entered.set()
                    released.wait()
                delivered.append(event.name)


            subscribers.register("release-sink", sink)
            signal = sys.argv[1]
            if signal == "traces":
                subscriber = OpenTelemetrySubscriber(OpenTelemetryConfig("full", "http://127.0.0.1:4318"))
            elif signal == "logs":
                subscriber = OpenTelemetryLogSubscriber(OpenTelemetryLogConfig("http://127.0.0.1:4318"))
            else:
                subscriber = OpenTelemetryMetricSubscriber(OpenTelemetryMetricConfig("http://127.0.0.1:4318"))
            scope.event("pending")
            entered.wait()
            scope.event("queued")
            released.set()
            del subscriber
            assert delivered == ["pending", "queued"], delivered
            subscribers.flush()
            """
        )
        completed = subprocess.run(
            [sys.executable, "-c", script, signal],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert completed.returncode == 0, completed.stderr

    def test_signal_config_defaults_and_lifecycle(self, monkeypatch: pytest.MonkeyPatch) -> None:
        variable = f"NEMO_RELAY_PY_SIGNAL_HEADER_{uuid4().hex}"
        monkeypatch.setenv(variable, "signal-route")
        log_config = OpenTelemetryLogConfig("http://localhost:4318/v1/logs")
        assert log_config.minimum_severity == LogSeverity.Info
        assert log_config.max_queue_size == 2048
        assert log_config.max_export_batch_size == 512
        assert log_config.scheduled_delay_millis == 1000
        assert log_config.completed_span_context_ttl_millis == 60000
        assert log_config.header_env == {}
        assert log_config.allow_insecure is False
        log_config.minimum_severity = LogSeverity.Warn
        log_config.headers = {"authorization": "Bearer token"}
        log_config.set_header_from_env("x-relay-route", variable)
        log_config.resource_attributes = {"deployment.environment": "test"}
        assert log_config.header_env == {"x-relay-route": variable}

        log_subscriber = OpenTelemetryLogSubscriber(log_config)
        log_name = f"py_otel_log_{uuid4().hex}"
        log_subscriber.register(log_name)
        try:
            assert log_subscriber.deregister(log_name)
            log_subscriber.force_flush()
        finally:
            subscribers.deregister(log_name)
            log_subscriber.shutdown()

        metric_config = OpenTelemetryMetricConfig("http://localhost:4318/v1/metrics")
        assert metric_config.export_interval_millis == 60000
        assert metric_config.temporality == MetricTemporality.Cumulative
        assert metric_config.max_instruments == 256
        assert metric_config.cardinality_limit == 2000
        assert metric_config.header_env == {}
        assert metric_config.allow_insecure is False
        metric_config.temporality = MetricTemporality.Delta
        metric_config.headers = {"authorization": "Bearer token"}
        metric_config.set_header_from_env("x-relay-route", variable)
        metric_config.resource_attributes = {"deployment.environment": "test"}
        assert metric_config.header_env == {"x-relay-route": variable}

        metric_subscriber = OpenTelemetryMetricSubscriber(metric_config)
        metric_name = f"py_otel_metric_{uuid4().hex}"
        metric_subscriber.register(metric_name)
        try:
            assert metric_subscriber.deregister(metric_name)
            metric_subscriber.force_flush()
        finally:
            subscribers.deregister(metric_name)
            metric_subscriber.shutdown()

    def test_signal_subscribers_validate_limits(self) -> None:
        log_config = OpenTelemetryLogConfig("http://localhost:4318/v1/logs")
        log_config.max_queue_size = 0
        with pytest.raises(RuntimeError, match="max_queue_size must be greater than 0"):
            OpenTelemetryLogSubscriber(log_config)

        log_config = OpenTelemetryLogConfig("http://localhost:4318/v1/logs")
        log_config.completed_span_context_ttl_millis = 0
        with pytest.raises(RuntimeError, match="completed_span_context_ttl must be greater than 0"):
            OpenTelemetryLogSubscriber(log_config)

        metric_config = OpenTelemetryMetricConfig("http://localhost:4318/v1/metrics")
        metric_config.cardinality_limit = 0
        with pytest.raises(RuntimeError, match="cardinality_limit must be greater than 0"):
            OpenTelemetryMetricSubscriber(metric_config)

    def test_otel_configs_need_allow_insecure_for_remote_plain_http(self) -> None:
        trace_config = OpenTelemetryConfig("full", "http://collector.example:4318/v1/traces")
        with pytest.raises(RuntimeError, match="require HTTPS"):
            OpenTelemetrySubscriber(trace_config)
        trace_config.allow_insecure = True
        OpenTelemetrySubscriber(trace_config).shutdown()

        log_config = OpenTelemetryLogConfig("http://collector.example:4318/v1/logs")
        log_config.headers = {"authorization": "Bearer token"}
        with pytest.raises(RuntimeError, match="configured headers require https"):
            OpenTelemetryLogSubscriber(log_config)
        log_config.allow_insecure = True
        OpenTelemetryLogSubscriber(log_config).shutdown()

        metric_config = OpenTelemetryMetricConfig("http://collector.example:4318/v1/metrics")
        metric_config.headers = {"authorization": "Bearer token"}
        with pytest.raises(RuntimeError, match="configured headers require https"):
            OpenTelemetryMetricSubscriber(metric_config)
        metric_config.allow_insecure = True
        OpenTelemetryMetricSubscriber(metric_config).shutdown()

    def test_signal_subscribers_export_to_signal_relative_paths(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with _OtelCollector() as collector:
            variable = f"NEMO_RELAY_PY_LOG_HEADER_{uuid4().hex}"
            secret = "python-log-activation-route"
            monkeypatch.setenv(variable, secret)
            log_config = OpenTelemetryLogConfig(collector.endpoint)
            log_config.header_env = {"x-relay-route": variable}
            log_subscriber = OpenTelemetryLogSubscriber(log_config)
            monkeypatch.setenv(variable, "python-log-changed-route")
            log_name = f"py_otel_log_e2e_{uuid4().hex}"
            log_subscriber.register(log_name)
            try:
                scope.event("log_mark", severity=LogSeverity.Info, data={"message": "ready"})
                log_subscriber.force_flush()
                requests = collector.requests()
                assert {request["path"] for request in requests} == {"/v1/logs"}
                assert {request["headers"]["x-relay-route"] for request in requests} == {secret}
                assert all(request["body"] for request in requests)
                assert not _exported(requests, secret.encode())
                assert all(secret not in entry.message for entry in log_subscriber.runtime_diagnostics().entries)
            finally:
                log_subscriber.deregister(log_name)
                log_subscriber.shutdown()

        with _OtelCollector() as collector:
            variable = f"NEMO_RELAY_PY_METRIC_HEADER_{uuid4().hex}"
            secret = "python-metric-activation-route"
            monkeypatch.setenv(variable, secret)
            metric_config = OpenTelemetryMetricConfig(collector.endpoint)
            metric_config.export_interval_millis = 100
            metric_config.header_env = {"x-relay-route": variable}
            metric_subscriber = OpenTelemetryMetricSubscriber(metric_config)
            monkeypatch.setenv(variable, "python-metric-changed-route")
            metric_name = f"py_otel_metric_e2e_{uuid4().hex}"
            metric_subscriber.register(metric_name)
            try:
                scope.metric(
                    "metric_mark",
                    [MetricMeasurement("relay.tokens", MetricKind.Counter, MetricValueType.U64, 3)],
                )
                metric_subscriber.force_flush()
                requests = collector.requests()
                assert {request["path"] for request in requests} == {"/v1/metrics"}
                assert {request["headers"]["x-relay-route"] for request in requests} == {secret}
                assert all(request["body"] for request in requests)
                assert not _exported(requests, secret.encode())
                assert all(secret not in entry.message for entry in metric_subscriber.runtime_diagnostics().entries)
            finally:
                metric_subscriber.deregister(metric_name)
                metric_subscriber.shutdown()

    def test_direct_log_subscriber_reports_queue_drops_after_force_flush(self) -> None:
        emitted = 200
        with _OtelCollector() as collector:
            config = OpenTelemetryLogConfig(collector.endpoint)
            config.max_queue_size = 2
            config.max_export_batch_size = 1
            config.scheduled_delay_millis = 60_000
            subscriber = OpenTelemetryLogSubscriber(config)
            subscriber_name = f"py_otel_log_drops_{uuid4().hex}"
            subscriber.register(subscriber_name)
            try:
                for index in range(emitted):
                    scope.event(
                        f"log-overflow-{index}",
                        data={"index": index},
                        severity=LogSeverity.Info,
                    )
                subscribers.flush()
                subscriber.force_flush()

                arrived = len(collector.server.requests)
                assert arrived < emitted, "the fixture must overflow the log queue"
                diagnostic = subscriber.runtime_diagnostics().get("otel.logs_dropped")
                assert diagnostic is not None
                assert diagnostic.count == emitted - arrived
                assert collector.endpoint in diagnostic.message
            finally:
                subscriber.deregister(subscriber_name)
                subscriber.shutdown()

    def test_config_defaults_mutation_and_repr(self) -> None:
        config = OpenTelemetryConfig("full", "http://localhost:4318/v1/traces")

        assert config.transport == "http_binary"
        assert config.endpoint == "http://localhost:4318/v1/traces"
        assert config.service_name == "unknown_service"
        assert config.completed_span_context_ttl_millis == 60_000
        assert config.instrumentation_scope == "opentelemetry"
        assert config.timeout_millis == 3000
        assert config.headers == {}
        assert config.header_env == {}
        assert config.resource_attributes == {}
        assert config.mark_projection == "inherit"
        assert config.mark_exclude_names == ["llm.chunk"]
        assert config.attribute_mappings == []
        assert config.promote_metadata_prefixes == []
        assert config.promote_resource_metadata_prefixes == []

        config.service_name = "py-agent"
        config.service_namespace = "agents"
        config.service_version = "1.0.0"
        config.instrumentation_scope = "py-tests"
        config.timeout_millis = 1250
        config.set_header("authorization", "Bearer token")
        config.set_header_from_env("x-api-key", "NEMO_RELAY_API_KEY")
        config.set_resource_attribute("deployment.environment", "test")
        config.mark_projection = "tool"
        config.mark_exclude_names = ["custom.mark"]
        config.attribute_mappings = [{"key": "nemo_relay.model_name", "alias": "model.alias"}]
        config.promote_metadata_prefixes = ["nv."]
        config.promote_resource_metadata_prefixes = ["deployment."]

        assert config.headers == {"authorization": "Bearer token"}
        assert config.header_env == {"x-api-key": "NEMO_RELAY_API_KEY"}
        assert config.resource_attributes == {"deployment.environment": "test"}
        assert config.mark_projection == "tool"
        assert config.mark_exclude_names == ["custom.mark"]
        assert config.attribute_mappings == [{"key": "nemo_relay.model_name", "alias": "model.alias"}]
        assert config.promote_metadata_prefixes == ["nv."]
        assert config.promote_resource_metadata_prefixes == ["deployment."]
        assert "OpenTelemetryConfig" in repr(config)

    def test_config_in_place_edits_reach_the_subscriber(self, monkeypatch: pytest.MonkeyPatch) -> None:
        variable = f"NEMO_RELAY_PY_IN_PLACE_HEADER_{uuid4().hex}"
        monkeypatch.setenv(variable, "from-env")
        with _OtelCollector() as collector:
            config = OpenTelemetryConfig("full", collector.endpoint)
            config.headers["x-relay-route"] = "in-place"
            config.header_env["x-relay-env"] = variable
            config.resource_attributes["deployment.environment"] = "test"
            config.mark_projection = "tool"
            config.mark_exclude_names.append("dropped.mark")
            config.attribute_mappings.append({"key": "nemo_relay.scope_type", "alias": "scope.kind"})
            config.promote_metadata_prefixes.append("nv.")
            config.promote_resource_metadata_prefixes.append("region.")

            with _registered(OpenTelemetrySubscriber(config)):
                handle = scope.push(
                    "in_place_scope",
                    ScopeType.Agent,
                    metadata={"nv.binding": "python", "region.name": "us"},
                )
                scope.event("dropped.mark", handle=handle)
                scope.event("kept.mark", handle=handle)
                scope.pop(handle)
            requests = collector.requests()

        assert {request["headers"]["x-relay-route"] for request in requests} == {"in-place"}
        assert {request["headers"]["x-relay-env"] for request in requests} == {"from-env"}
        assert _exported(requests, _otlp_string_attribute("deployment.environment", "test"))
        assert _exported(requests, _otlp_string_attribute("scope.kind", "agent"))
        assert _exported(requests, _otlp_string_attribute("nv.binding", "python"))
        assert _exported(requests, _otlp_string_attribute("region.name", "us"))
        assert _exported(requests, b"mark:kept.mark")
        assert not _exported(requests, b"mark:dropped.mark")

    def test_log_config_in_place_edits_reach_the_subscriber(self, monkeypatch: pytest.MonkeyPatch) -> None:
        variable = f"NEMO_RELAY_PY_IN_PLACE_LOG_HEADER_{uuid4().hex}"
        monkeypatch.setenv(variable, "from-env")
        with _OtelCollector() as collector:
            config = OpenTelemetryLogConfig(collector.endpoint)
            config.headers["x-relay-route"] = "in-place"
            config.header_env["x-relay-env"] = variable
            config.resource_attributes["deployment.environment"] = "test"

            with _registered(OpenTelemetryLogSubscriber(config)):
                scope.event("in_place_log", severity=LogSeverity.Info, data={"message": "ready"})
            requests = collector.requests()

        assert {request["headers"]["x-relay-route"] for request in requests} == {"in-place"}
        assert {request["headers"]["x-relay-env"] for request in requests} == {"from-env"}
        assert _exported(requests, _otlp_string_attribute("deployment.environment", "test"))

    def test_metric_config_in_place_edits_reach_the_subscriber(self, monkeypatch: pytest.MonkeyPatch) -> None:
        variable = f"NEMO_RELAY_PY_IN_PLACE_METRIC_HEADER_{uuid4().hex}"
        monkeypatch.setenv(variable, "from-env")
        with _OtelCollector() as collector:
            config = OpenTelemetryMetricConfig(collector.endpoint)
            config.headers["x-relay-route"] = "in-place"
            config.header_env["x-relay-env"] = variable
            config.resource_attributes["deployment.environment"] = "test"

            with _registered(OpenTelemetryMetricSubscriber(config)):
                scope.metric(
                    "in_place_metric",
                    [MetricMeasurement("relay.tokens", MetricKind.Counter, MetricValueType.U64, 3)],
                )
            requests = collector.requests()

        assert {request["headers"]["x-relay-route"] for request in requests} == {"in-place"}
        assert {request["headers"]["x-relay-env"] for request in requests} == {"from-env"}
        assert _exported(requests, _otlp_string_attribute("deployment.environment", "test"))

    def test_signal_subscribers_export_a_reserved_json_key_resource_attribute(self) -> None:
        key = "$serde_json::private::RawValue"
        with _OtelCollector() as collector:
            trace_config = OpenTelemetryConfig("full", collector.endpoint)
            trace_config.set_resource_attribute(key, "enabled")
            log_config = OpenTelemetryLogConfig(collector.endpoint)
            log_config.set_resource_attribute(key, "enabled")
            metric_config = OpenTelemetryMetricConfig(collector.endpoint)
            metric_config.set_resource_attribute(key, "enabled")

            with (
                _registered(OpenTelemetrySubscriber(trace_config)),
                _registered(OpenTelemetryLogSubscriber(log_config)),
                _registered(OpenTelemetryMetricSubscriber(metric_config)),
            ):
                handle = scope.push("reserved_key_scope", ScopeType.Agent)
                scope.pop(handle)
                scope.event("reserved_key_log", severity=LogSeverity.Info, data={"message": "ready"})
                scope.metric(
                    "reserved_key_metric",
                    [MetricMeasurement("relay.tokens", MetricKind.Counter, MetricValueType.U64, 3)],
                )
            requests = collector.requests()

        attribute = _otlp_string_attribute(key, "enabled")
        assert {request["path"] for request in requests} == {"/v1/traces", "/v1/logs", "/v1/metrics"}
        assert [request["path"] for request in requests if attribute not in request["body"]] == []

    def test_in_place_tls_edits_reach_the_subscribers(self) -> None:
        trace_config = OpenTelemetryConfig("full", "https://127.0.0.1:4318/v1/traces")
        trace_config.tls = OpenTelemetryTlsConfig()
        trace_config.tls.client_certificate = "client.pem"
        with pytest.raises(RuntimeError, match="must be supplied together"):
            OpenTelemetrySubscriber(trace_config)

        log_config = OpenTelemetryLogConfig("https://127.0.0.1:4318/v1/logs")
        log_config.tls = OpenTelemetryTlsConfig()
        log_config.tls.client_certificate = "client.pem"
        with pytest.raises(RuntimeError, match="must be supplied together"):
            OpenTelemetryLogSubscriber(log_config)

        metric_config = OpenTelemetryMetricConfig("https://127.0.0.1:4318/v1/metrics")
        metric_config.tls = OpenTelemetryTlsConfig()
        metric_config.tls.client_certificate = "client.pem"
        with pytest.raises(RuntimeError, match="must be supplied together"):
            OpenTelemetryMetricSubscriber(metric_config)

    @pytest.mark.parametrize(
        ("edit", "error", "message"),
        [
            pytest.param(
                lambda config: cast(dict[str, object], config.headers).update(authorization=1),
                ValueError,
                r"headers must be a dict\[str, str\]",
                id="headers",
            ),
            pytest.param(
                lambda config: cast(list[object], config.mark_exclude_names).append(1),
                TypeError,
                "'int' object",
                id="mark_exclude_names",
            ),
            pytest.param(
                lambda config: config.attribute_mappings.append({"key": "", "alias": "x"}),
                ValueError,
                "attribute mapping key must not be blank",
                id="attribute_mappings",
            ),
            pytest.param(
                lambda config: config.promote_metadata_prefixes.append("nv.*"),
                ValueError,
                "literal prefix, not a glob",
                id="promote_metadata_prefixes",
            ),
        ],
    )
    def test_subscriber_rejects_invalid_in_place_config_edits(
        self, edit: Callable[[OpenTelemetryConfig], None], error: type[Exception], message: str
    ) -> None:
        config = OpenTelemetryConfig("full", "http://localhost:4318/v1/traces")
        edit(config)

        with pytest.raises(error, match=message):
            OpenTelemetrySubscriber(config)

    def test_file_sink_config_writes_a_trace_file(self, tmp_path) -> None:
        config = OpenTelemetryFileSinkConfig("full", str(tmp_path), "py-trace.jsonl")

        subscriber = OpenTelemetrySubscriber(config)
        try:
            assert (tmp_path / "py-trace.jsonl").is_file()
        finally:
            subscriber.shutdown()

    @pytest.mark.parametrize("fmt", ["json_lines", "proto"])
    def test_file_sink_exports_a_projected_scope(self, tmp_path, fmt: str) -> None:
        filename = "py-export.jsonl" if fmt == "json_lines" else "py-export.otlp.pb"
        subscriber = OpenTelemetrySubscriber(OpenTelemetryFileSinkConfig("full", str(tmp_path), filename, format=fmt))
        subscriber_name = f"py_otel_file_sink_{uuid4().hex}"
        subscriber.register(subscriber_name)
        try:
            handle = scope.push("py-file-sink-agent", ScopeType.Agent)
            scope.pop(handle)
            subscribers.flush()
        finally:
            subscriber.deregister(subscriber_name)
            subscriber.shutdown()

        payload = (tmp_path / filename).read_bytes()
        assert b"py-file-sink-agent" in payload
        if fmt == "json_lines":
            lines = payload.decode().splitlines()
            assert len(lines) == 1
            assert json.loads(lines[0])["resourceSpans"]
        else:
            # A length-delimited frame: a big-endian byte count, then the body.
            length = int.from_bytes(payload[:4], "big")
            assert length == len(payload) - 4

    def test_file_sink_append_mode_preserves_earlier_records(self, tmp_path) -> None:
        path = tmp_path / "py-append.jsonl"
        path.write_bytes(b'{"resourceSpans":[]}\n')
        subscriber = OpenTelemetrySubscriber(
            OpenTelemetryFileSinkConfig("full", str(tmp_path), path.name, mode="append")
        )
        subscriber_name = f"py_otel_file_sink_append_{uuid4().hex}"
        subscriber.register(subscriber_name)
        try:
            handle = scope.push("py-append-agent", ScopeType.Agent)
            scope.pop(handle)
            subscribers.flush()
        finally:
            subscriber.deregister(subscriber_name)
            subscriber.shutdown()

        lines = path.read_text().splitlines()
        assert len(lines) == 2
        assert json.loads(lines[0])["resourceSpans"] == []
        assert "py-append-agent" in lines[1]

    def test_file_sink_defaults_name_the_file_after_the_format(self, tmp_path) -> None:
        subscriber = OpenTelemetrySubscriber(OpenTelemetryFileSinkConfig("full", str(tmp_path), format="proto"))
        try:
            defaulted = list(tmp_path.glob("nemo-relay-otlp-*.otlp.pb"))
            assert len(defaulted) == 1, defaulted
        finally:
            subscriber.shutdown()

    @pytest.mark.parametrize(
        ("kwargs", "expected"),
        [
            ({"format": "yaml"}, "format must be"),
            ({"mode": "truncate"}, "mode must be"),
            ({"filename": "../escape.jsonl"}, "single path component"),
        ],
    )
    def test_file_sink_rejects_invalid_inputs(self, tmp_path, kwargs, expected) -> None:
        config = OpenTelemetryFileSinkConfig("full", str(tmp_path), **kwargs)

        with pytest.raises(ValueError, match=expected):
            OpenTelemetrySubscriber(config)

    def test_file_sink_applies_every_optional_setting(self, tmp_path) -> None:
        config = OpenTelemetryFileSinkConfig("full", str(tmp_path), "full.jsonl", mode="append")
        config.service_name = "py-file-sink"
        config.service_namespace = "agents"
        config.service_version = "1.2.3"
        config.instrumentation_scope = "py-scope"
        config.set_resource_attribute("deployment.environment", "test")

        assert config.service_namespace == "agents"
        assert config.service_version == "1.2.3"
        assert config.mode == "append"
        assert "OpenTelemetryFileSinkConfig" in repr(config)

        subscriber = OpenTelemetrySubscriber(config)
        subscriber_name = f"py_otel_file_sink_full_{uuid4().hex}"
        subscriber.register(subscriber_name)
        try:
            handle = scope.push("py-optional-agent", ScopeType.Agent)
            scope.pop(handle)
            subscribers.flush()
        finally:
            subscriber.deregister(subscriber_name)
            subscriber.shutdown()

        # Asserted on the exported resource, not read back off the config object.
        record = json.loads((tmp_path / "full.jsonl").read_text().splitlines()[0])
        resource = record["resourceSpans"][0]["resource"]["attributes"]
        attributes = {entry["key"]: entry["value"]["stringValue"] for entry in resource}
        assert attributes["service.name"] == "py-file-sink"
        assert attributes["service.namespace"] == "agents"
        assert attributes["service.version"] == "1.2.3"
        assert attributes["deployment.environment"] == "test"
        assert record["resourceSpans"][0]["scopeSpans"][0]["scope"]["name"] == "py-scope"

    def test_file_sink_leaves_an_untouched_service_name_to_the_sdk(self, tmp_path) -> None:
        # An untouched default must not be sent as a configured value, or it
        # would shadow OTEL_SERVICE_NAME on a file sink while an endpoint in the
        # same configuration honours it.
        subscriber = OpenTelemetrySubscriber(OpenTelemetryFileSinkConfig("full", str(tmp_path), "sdk-default.jsonl"))
        subscriber_name = f"py_otel_file_sink_default_{uuid4().hex}"
        subscriber.register(subscriber_name)
        try:
            handle = scope.push("py-default-agent", ScopeType.Agent)
            scope.pop(handle)
            subscribers.flush()
        finally:
            subscriber.deregister(subscriber_name)
            subscriber.shutdown()

        record = json.loads((tmp_path / "sdk-default.jsonl").read_text().splitlines()[0])
        resource = record["resourceSpans"][0]["resource"]["attributes"]
        assert any(entry["key"] == "service.name" for entry in resource)

    @pytest.mark.parametrize("projection", ["full", "gen_ai", "openinference"])
    def test_file_sink_applies_shared_projection_options(self, tmp_path, projection) -> None:
        config = OpenTelemetryFileSinkConfig(projection, str(tmp_path), "projected.jsonl")
        config.mark_projection = "tool"
        config.mark_exclude_names = ["custom.mark"]
        config.attribute_mappings = [
            {"key": "nemo_relay.scope_type", "alias": "scope.kind"},
            {"key": "nemo_relay.scope_type", "alias": "llm.system"},
        ]
        config.promote_metadata_prefixes = ["nv."]
        config.promote_resource_metadata_prefixes = ["deployment."]
        config.completed_span_context_ttl_millis = 30_000

        assert config.mark_projection == "tool"

        subscriber = OpenTelemetrySubscriber(config)
        subscriber_name = f"py_otel_file_sink_projection_{uuid4().hex}"
        subscriber.register(subscriber_name)
        try:
            handle = scope.push(
                "py-projection-agent",
                ScopeType.Agent,
                metadata={"nv.tenant": "acme", "deployment.environment": "test"},
            )
            scope.event("custom.mark", handle=handle)
            scope.event("kept.mark", handle=handle)
            scope.pop(handle)
            subscribers.flush()
        finally:
            subscriber.deregister(subscriber_name)
            subscriber.shutdown()

        records = [json.loads(line) for line in (tmp_path / "projected.jsonl").read_text(encoding="utf-8").splitlines()]
        resource_keys = {
            attribute["key"]
            for record in records
            for resource_spans in record["resourceSpans"]
            for attribute in resource_spans["resource"]["attributes"]
        }
        spans = [
            span
            for record in records
            for resource_spans in record["resourceSpans"]
            for scope_spans in resource_spans["scopeSpans"]
            for span in scope_spans["spans"]
        ]
        span_keys = {attribute["key"] for span in spans for attribute in span["attributes"]}
        span_names = [span["name"] for span in spans]

        # Asserted per option: a setting parsed but never applied must fail here.
        assert "scope.kind" in span_keys
        agent = next(span for span in spans if span["name"].endswith("py-projection-agent"))
        agent_attributes = {entry["key"]: entry["value"] for entry in agent["attributes"]}
        assert agent_attributes["llm.system"] == {"stringValue": "agent"}
        assert "nv.tenant" in span_keys
        assert "deployment.environment" in resource_keys
        assert ("mark:kept.mark" in span_names) == (projection != "gen_ai"), span_names
        assert not any("custom.mark" in name for name in span_names), span_names

    def test_file_sink_in_place_edits_reach_the_subscriber(self, tmp_path: Path) -> None:
        config = OpenTelemetryFileSinkConfig("full", str(tmp_path), "in-place.jsonl")
        config.mark_projection = "tool"
        config.mark_exclude_names.append("dropped.mark")
        config.attribute_mappings.append({"key": "nemo_relay.scope_type", "alias": "scope.kind"})
        config.promote_metadata_prefixes.append("nv.")
        config.promote_resource_metadata_prefixes.append("deployment.")

        with _registered(OpenTelemetrySubscriber(config)):
            handle = scope.push(
                "in_place_agent",
                ScopeType.Agent,
                metadata={"nv.tenant": "acme", "deployment.environment": "test"},
            )
            scope.event("dropped.mark", handle=handle)
            scope.event("kept.mark", handle=handle)
            scope.pop(handle)

        records = [json.loads(line) for line in (tmp_path / "in-place.jsonl").read_text(encoding="utf-8").splitlines()]
        resource_keys = {
            attribute["key"]
            for record in records
            for resource_spans in record["resourceSpans"]
            for attribute in resource_spans["resource"]["attributes"]
        }
        spans = [
            span
            for record in records
            for resource_spans in record["resourceSpans"]
            for scope_spans in resource_spans["scopeSpans"]
            for span in scope_spans["spans"]
        ]
        span_keys = {attribute["key"] for span in spans for attribute in span["attributes"]}
        span_names = [span["name"] for span in spans]
        assert "scope.kind" in span_keys
        assert "nv.tenant" in span_keys
        assert "deployment.environment" in resource_keys
        assert "mark:kept.mark" in span_names
        assert "mark:dropped.mark" not in span_names

    @pytest.mark.parametrize(
        ("field", "value", "expected"),
        [
            ("mark_projection", "sideways", "unknown variant"),
            ("promote_metadata_prefixes", [""], "prefix"),
            ("promote_resource_metadata_prefixes", [""], "prefix"),
            ("completed_span_context_ttl_millis", 0, "greater than 0"),
        ],
    )
    def test_file_sink_rejects_invalid_shared_options(self, tmp_path, field: str, value: object, expected: str) -> None:
        config = OpenTelemetryFileSinkConfig("full", str(tmp_path))
        setattr(config, field, value)

        with pytest.raises(ValueError, match=expected):
            OpenTelemetrySubscriber(config)

    def test_file_sink_rejects_an_unknown_projection_type(self, tmp_path) -> None:
        config = OpenTelemetryFileSinkConfig("unsupported", str(tmp_path))

        with pytest.raises(ValueError, match="type must be"):
            OpenTelemetrySubscriber(config)

    def test_file_sink_rejects_a_blank_output_directory(self) -> None:
        config = OpenTelemetryFileSinkConfig("full", "   ")

        with pytest.raises(ValueError, match="output_directory"):
            OpenTelemetrySubscriber(config)

    def test_file_sink_has_no_endpoint_only_attributes(self, tmp_path) -> None:
        config = OpenTelemetryFileSinkConfig("full", str(tmp_path))

        # The options are absent from the type rather than rejected at runtime.
        for attribute in ("endpoint", "transport", "timeout_millis", "set_header"):
            assert not hasattr(config, attribute)

    def test_subscriber_rejects_an_unrelated_object(self) -> None:
        with pytest.raises(TypeError, match="OpenTelemetryConfig"):
            OpenTelemetrySubscriber(object())

    def test_config_rejects_invalid_map_values(self, tmp_path) -> None:
        config = OpenTelemetryConfig("full", "http://localhost:4318/v1/traces")

        with pytest.raises(ValueError, match="dict\\[str, str\\]"):
            config.headers = cast(dict[str, str], [])

        with pytest.raises(ValueError, match="dict\\[str, str\\]"):
            config.header_env = cast(dict[str, str], {"authorization": 1})

        with pytest.raises(ValueError, match="dict\\[str, str\\]"):
            config.resource_attributes = cast(dict[str, str], {"env": 1})

        with pytest.raises(ValueError, match="attribute mapping key must not be blank"):
            config.attribute_mappings = [{"key": "", "alias": "x"}]

        for mapping_config in (config, OpenTelemetryFileSinkConfig("gen_ai", str(tmp_path))):
            for alias, message in [
                (" gen_ai.tool.name", "surrounding whitespace"),
                ("gen_ai.tool.name ", "surrounding whitespace"),
                ("app\nx", "control characters"),
            ]:
                with pytest.raises(ValueError, match=message):
                    mapping_config.attribute_mappings = [{"key": "nemo_relay.scope_type", "alias": alias}]

        config.attribute_mappings = []
        config.promote_metadata_prefixes = ["nv.*"]
        with pytest.raises(ValueError, match="literal prefix, not a glob"):
            OpenTelemetrySubscriber(config)

        config.promote_metadata_prefixes = []
        config.promote_resource_metadata_prefixes = ["deployment.*"]
        with pytest.raises(ValueError, match="literal prefix, not a glob"):
            OpenTelemetrySubscriber(config)

    def test_subscriber_lifecycle_and_invalid_transport(self) -> None:
        config = OpenTelemetryConfig("full", "http://localhost:4318/v1/traces")
        config.service_name = "py-agent"

        subscriber = OpenTelemetrySubscriber(config)
        assert "<OpenTelemetrySubscriber>" in repr(subscriber)

        subscriber_name = f"py_otel_subscriber_{uuid4().hex}"
        subscriber.register(subscriber_name)
        try:
            assert subscriber.deregister(subscriber_name) is True
            assert subscriber.deregister(subscriber_name) is False
            subscriber.force_flush()
            subscriber.shutdown()
        finally:
            subscribers.deregister(subscriber_name)

        bad = OpenTelemetryConfig("full", "http://localhost:4318/v1/traces")
        bad.transport = "invalid"
        with pytest.raises(ValueError, match="transport must be"):
            OpenTelemetrySubscriber(bad)

    async def test_grpc_subscriber_released_in_codec_callback(self, monkeypatch: pytest.MonkeyPatch) -> None:
        unraisable: list[str] = []
        monkeypatch.setattr(sys, "unraisablehook", lambda args: unraisable.append(str(args.exc_value)))
        config = OpenTelemetryConfig("full", "http://127.0.0.1:4317")
        config.transport = "grpc"
        held = [OpenTelemetrySubscriber(config)]

        class ReleasingCodec:
            def __init__(self) -> None:
                self.inner = OpenAIChatCodec()

            def decode(self, request: LLMRequest) -> AnnotatedLLMRequest:
                held.clear()
                return self.inner.decode(request)

            def encode(self, annotated: AnnotatedLLMRequest, original: LLMRequest) -> LLMRequest:
                return self.inner.encode(annotated, original)

        response: JsonObject = {"id": "chatcmpl-python", "model": "test-model", "choices": []}

        await llm.execute(
            "py_otel_grpc_release",
            LLMRequest({}, {"messages": [], "model": "test-model"}),
            lambda _request: response,
            codec=ReleasingCodec(),
        )

        assert held == []
        assert unraisable == []

    def test_grpc_subscriber_exports_spans(self) -> None:
        grpc = pytest.importorskip("grpc")
        requests: list[bytes] = []

        def export(request: bytes, _context: object) -> bytes:
            requests.append(request)
            return b""

        with ThreadPoolExecutor(max_workers=1) as executor:
            server = grpc.server(executor)
            server.add_generic_rpc_handlers(
                (
                    grpc.method_handlers_generic_handler(
                        "opentelemetry.proto.collector.trace.v1.TraceService",
                        {"Export": grpc.unary_unary_rpc_method_handler(export)},
                    ),
                )
            )
            port = server.add_insecure_port("127.0.0.1:0")
            server.start()
            config = OpenTelemetryConfig("full", f"http://127.0.0.1:{port}")
            config.transport = "grpc"
            config.service_name = "py-agent-grpc"
            subscriber = OpenTelemetrySubscriber(config)
            subscriber_name = f"py_otel_grpc_{uuid4().hex}"
            subscriber.register(subscriber_name)
            try:
                with scope.scope("py_otel_grpc_scope", ScopeType.Agent):
                    pass
                subscriber.force_flush()
            finally:
                subscribers.deregister(subscriber_name)
                subscriber.shutdown()
                server.stop(None)

        assert any(b"py-agent-grpc" in request for request in requests)
        assert any(b"py_otel_grpc_scope" in request for request in requests)

    def test_subscriber_rejects_missing_or_invalid_required_fields(self) -> None:
        with pytest.raises(TypeError):
            OpenTelemetryConfig()  # ty: ignore[missing-argument]

        invalid_type = OpenTelemetryConfig(
            "invalid",
            "http://localhost:4318/v1/traces",
        )
        with pytest.raises(ValueError, match="type must be"):
            OpenTelemetrySubscriber(invalid_type)

        blank_endpoint = OpenTelemetryConfig("full", " \t")
        with pytest.raises(ValueError, match="endpoint is required and must be nonblank"):
            OpenTelemetrySubscriber(blank_endpoint)

        zero_ttl = OpenTelemetryConfig("full", "http://localhost:4318/v1/traces")
        zero_ttl.completed_span_context_ttl_millis = 0
        with pytest.raises(RuntimeError, match="completed_span_context_ttl must be greater than 0"):
            OpenTelemetrySubscriber(zero_ttl)

    def test_subscriber_exports_scope_and_mark_events_end_to_end(self, monkeypatch: pytest.MonkeyPatch) -> None:
        with _OtelCollector() as collector:
            source = "python-é" * 20
            variable = f"NEMO_RELAY_PY_HEADER_{uuid4().hex}"
            secret = "Bearer python-activation-secret"
            monkeypatch.setenv(variable, secret)
            config = OpenTelemetryConfig("full", collector.endpoint)
            config.service_name = "py-agent"
            config.promote_metadata_prefixes = ["nv."]
            config.header_env = {"authorization": variable}

            subscriber = OpenTelemetrySubscriber(config)
            monkeypatch.setenv(variable, "Bearer python-changed-secret")
            subscriber_name = f"py_otel_e2e_{uuid4().hex}"
            subscriber.register(subscriber_name)

            try:
                handle = scope.push(
                    "otel_scope",
                    ScopeType.Agent,
                    data={"scope": True},
                    metadata={"nv.binding": "python"},
                )
                try:
                    scope.event(
                        "otel_mark",
                        handle=handle,
                        data={"step": 1},
                        metadata={"source": source},
                    )
                finally:
                    scope.pop(handle, metadata={"nv.binding": "python"})

                subscriber.force_flush()
                requests = collector.requests()
                assert {request["path"] for request in requests} == {"/v1/traces"}
                assert {request["headers"]["content-type"] for request in requests} == {"application/x-protobuf"}
                assert {request["headers"]["authorization"] for request in requests} == {secret}
                assert all(request["body"] for request in requests)
                assert not _exported(requests, secret.encode())
                assert _exported(requests, b"nemo_relay.mark.metadata.source")
                assert _exported(requests, _otlp_string_attribute("nv.binding", "python"))
                assert all(secret not in entry.message for entry in subscriber.runtime_diagnostics().entries)
            finally:
                subscriber.deregister(subscriber_name)
                subscriber.shutdown()

    def test_subscriber_rejects_header_env_case_collision(self, monkeypatch: pytest.MonkeyPatch) -> None:
        variable = f"NEMO_RELAY_PY_DUPLICATE_HEADER_{uuid4().hex}"
        monkeypatch.setenv(variable, "Bearer secret")
        config = OpenTelemetryConfig("full", "http://localhost:4318/v1/traces")
        config.headers = {"Authorization": "static"}
        config.header_env = {"authorization": variable}

        with pytest.raises(RuntimeError, match="unique across headers and header_env"):
            OpenTelemetrySubscriber(config)

    def test_subscriber_rejects_unset_blank_and_invalid_header_env_values(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        variable = f"NEMO_RELAY_PY_INVALID_HEADER_{uuid4().hex}"
        config = OpenTelemetryConfig("full", "http://localhost:4318/v1/traces")
        config.header_env = {"authorization": variable}

        monkeypatch.delenv(variable, raising=False)
        with pytest.raises(RuntimeError, match="is not set"):
            OpenTelemetrySubscriber(config)

        monkeypatch.setenv(variable, "  ")
        with pytest.raises(RuntimeError, match="nonblank value"):
            OpenTelemetrySubscriber(config)

        secret = "relay-python-secret"
        monkeypatch.setenv(variable, f"{secret}\ninvalid")
        with pytest.raises(RuntimeError, match="valid header value") as failure:
            OpenTelemetrySubscriber(config)
        assert secret not in str(failure.value)

    def test_trace_export_failure_stays_unhealthy_until_a_later_export_succeeds(self) -> None:
        with _OtelCollector(response_status=503) as collector:
            subscriber = OpenTelemetrySubscriber(OpenTelemetryConfig("full", collector.endpoint))
            subscriber_name = f"py_otel_trace_failure_{uuid4().hex}"
            subscriber.register(subscriber_name)
            try:
                failed_scope = scope.push("trace-export-failure", ScopeType.Agent)
                scope.pop(failed_scope)
                with pytest.raises(RuntimeError):
                    subscriber.force_flush()

                diagnostic = subscriber.runtime_diagnostics().get("otel.traces_export_failed")
                assert diagnostic is not None
                assert diagnostic.count == 1
                endpoint_origin = f"http://127.0.0.1:{collector.server.server_port}"
                assert endpoint_origin in diagnostic.message
                assert collector.endpoint not in diagnostic.message

                with pytest.raises(RuntimeError, match=r"otel\.traces_export_failed \(1\)"):
                    subscriber.force_flush()

                collector.server.response_status = 200
                recovered_scope = scope.push("trace-export-recovery", ScopeType.Agent)
                scope.pop(recovered_scope)
                subscriber.force_flush()
            finally:
                subscriber.deregister(subscriber_name)
                subscriber.shutdown()

    def test_gen_ai_subscriber_exports_standardized_agent_span(self) -> None:
        with _OtelCollector() as collector:
            config = OpenTelemetryConfig("gen_ai", collector.endpoint)
            subscriber = OpenTelemetrySubscriber(config)
            subscriber_name = f"py_gen_ai_e2e_{uuid4().hex}"
            subscriber.register(subscriber_name)

            try:
                handle = scope.push("research-agent", ScopeType.Agent)
                scope.pop(handle)

                subscriber.force_flush()
                requests = collector.requests()
                assert {request["path"] for request in requests} == {"/v1/traces"}
                assert _exported(requests, b"invoke_agent research-agent")
                assert _exported(requests, b"gen_ai.operation.name")
                assert not _exported(requests, b"nemo_relay.")
            finally:
                subscriber.deregister(subscriber_name)
                subscriber.shutdown()


class TestOpenInferenceTypes:
    def test_config_defaults_mutation_and_repr(self) -> None:
        config = OpenTelemetryConfig("openinference", "http://localhost:4318/v1/traces")

        assert config.transport == "http_binary"
        assert config.service_name == "unknown_service"
        assert config.instrumentation_scope == "opentelemetry"
        assert config.timeout_millis == 3000
        assert config.headers == {}
        assert config.resource_attributes == {}

        config.service_name = "py-agent"
        config.service_namespace = "agents"
        config.service_version = "1.0.0"
        config.instrumentation_scope = "py-tests"
        config.timeout_millis = 1250
        config.set_header("authorization", "Bearer token")
        config.set_resource_attribute("deployment.environment", "test")

        assert config.headers == {"authorization": "Bearer token"}
        assert config.resource_attributes == {"deployment.environment": "test"}
        assert "OpenTelemetryConfig" in repr(config)

    def test_config_rejects_invalid_map_values(self) -> None:
        config = OpenTelemetryConfig("openinference", "http://localhost:4318/v1/traces")

        with pytest.raises(ValueError, match="dict\\[str, str\\]"):
            config.headers = cast(dict[str, str], [])

        with pytest.raises(ValueError, match="dict\\[str, str\\]"):
            config.resource_attributes = cast(dict[str, str], {"env": 1})

    def test_subscriber_lifecycle_and_invalid_transport(self) -> None:
        config = OpenTelemetryConfig("openinference", "http://localhost:4318/v1/traces")
        config.service_name = "py-agent"

        subscriber = OpenTelemetrySubscriber(config)
        assert "<OpenTelemetrySubscriber>" in repr(subscriber)

        subscriber_name = f"py_openinference_subscriber_{uuid4().hex}"
        subscriber.register(subscriber_name)
        try:
            assert subscriber.deregister(subscriber_name) is True
            assert subscriber.deregister(subscriber_name) is False
            subscriber.force_flush()
            subscriber.shutdown()
        finally:
            subscribers.deregister(subscriber_name)

        grpc = OpenTelemetryConfig("openinference", "http://127.0.0.1:4317")
        grpc.transport = "grpc"
        grpc.service_name = "py-agent-grpc"
        grpc_subscriber = OpenTelemetrySubscriber(grpc)
        grpc_subscriber.shutdown()

        bad = OpenTelemetryConfig("openinference", "http://localhost:4318/v1/traces")
        bad.transport = "invalid"
        with pytest.raises(ValueError, match="transport must be"):
            OpenTelemetrySubscriber(bad)

    def test_subscriber_exports_scope_and_mark_events_end_to_end(self) -> None:
        with _OtelCollector() as collector:
            source = "python-é" * 20
            config = OpenTelemetryConfig("openinference", collector.endpoint)
            config.service_name = "py-agent"
            subscriber = OpenTelemetrySubscriber(config)
            subscriber_name = f"py_openinference_e2e_{uuid4().hex}"
            subscriber.register(subscriber_name)

            try:
                handle = scope.push("openinference_scope", ScopeType.Agent, data={"scope": True})
                try:
                    scope.event(
                        "openinference_mark",
                        handle=handle,
                        data={"step": 1},
                        metadata={"source": source},
                    )
                finally:
                    scope.pop(handle)

                subscriber.force_flush()
                requests = collector.requests()
                assert {request["path"] for request in requests} == {"/v1/traces"}
                assert {request["headers"]["content-type"] for request in requests} == {"application/x-protobuf"}
                assert all(request["body"] for request in requests)
                assert _exported(requests, b"openinference.span.kind")
                assert _exported(requests, b"AGENT")
                assert _exported(requests, b"metadata")
                assert _exported(requests, b"openinference_mark")
            finally:
                subscriber.deregister(subscriber_name)
                subscriber.shutdown()


class TestConfigReferenceCycles:
    @pytest.mark.parametrize(
        "hold",
        [
            _atof_exporter_config_holding,
            _atof_stream_sink_config_holding,
            _trace_config_holding,
            _file_sink_config_holding,
            _log_config_holding,
            _metric_config_holding,
        ],
    )
    def test_config_reference_cycle_is_collected(self, hold: Callable[[_Held], object]) -> None:
        held = _Held("held")
        held.holder = hold(held)
        reference = weakref.ref(held)

        del held
        gc.collect()

        assert reference() is None


@pytest.mark.parametrize(
    ("make", "attribute", "before", "items"),
    [
        pytest.param(
            _annotated_request,
            "messages",
            [{"role": "user", "content": "before"}],
            [{"role": "user", "content": "after"}],
            id="request-messages",
        ),
        pytest.param(_annotated_request, "metadata", None, ["after"], id="request-metadata"),
        pytest.param(
            _trace_config,
            "attribute_mappings",
            [],
            [{"key": "nemo_relay.model_name", "alias": "model.alias"}],
            id="config-attribute-mappings",
        ),
    ],
)
class TestReadsDuringSetterConversion:
    def test_assigned_value_reads_the_object_during_conversion(
        self, make: Callable[[], object], attribute: str, before: Json, items: list[Json]
    ) -> None:
        target = make()
        seen: list[object] = []
        value = _ConvertedList(items, lambda: seen.append(getattr(target, attribute)))

        setattr(target, attribute, value)

        assert seen[:1] == [before]
        assert getattr(target, attribute) == items

    def test_another_thread_reads_the_object_during_conversion(
        self, make: Callable[[], object], attribute: str, before: Json, items: list[Json]
    ) -> None:
        target = make()
        entered = threading.Event()
        release = threading.Event()

        def wait_for_release() -> None:
            entered.set()
            release.wait(_CONVERSION_WAIT_SECONDS)

        value = _ConvertedList(items, wait_for_release)

        with ThreadPoolExecutor(max_workers=1) as executor:
            writer = executor.submit(setattr, target, attribute, value)
            try:
                assert entered.wait(_CONVERSION_WAIT_SECONDS)
                during = getattr(target, attribute)
            finally:
                release.set()
            writer.result(_CONVERSION_WAIT_SECONDS)

        assert during == before
        assert getattr(target, attribute) == items


class TestNativeClassModules:
    def test_native_classes_name_the_native_module(self) -> None:
        misplaced = {
            name: value.__module__
            for name, value in vars(_native).items()
            if isinstance(value, type) and value.__module__ != _native.__name__
        }

        assert misplaced == {}
