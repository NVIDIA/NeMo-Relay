# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the Deep Agents NeMo Relay integration."""

from __future__ import annotations

import asyncio
import contextvars
import http.server
import inspect
import json
import threading
import time
import types
from concurrent.futures import ThreadPoolExecutor
from enum import IntEnum
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypedDict, cast
from unittest.mock import AsyncMock, MagicMock
from uuid import uuid4

import pytest
from opentelemetry.proto.collector.trace.v1.trace_service_pb2 import ExportTraceServiceRequest

import nemo_relay
from nemo_relay.integrations.deepagents._events import json_safe

if TYPE_CHECKING:
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

    import nemo_relay.integrations.deepagents as deepagents_integration


@pytest.fixture(name="deepagents_integration_module", scope="session")
def deepagents_integration_module_fixture() -> types.ModuleType:
    import nemo_relay.integrations.deepagents as deepagents_integration

    return deepagents_integration


@pytest.fixture(name="callback_handler")
def callback_handler_fixture(
    deepagents_integration_module: types.ModuleType,
) -> deepagents_integration.NemoRelayDeepAgentsCallbackHandler:
    return deepagents_integration_module.NemoRelayDeepAgentsCallbackHandler()


def _mock_deepagents_chat_model(responses: list[Any]) -> FakeMessagesListChatModel:
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

    class _MockDeepAgentsChatModel(FakeMessagesListChatModel):
        model: str = "mock-model"

        def bind_tools(self, _tools: Any, *_args: Any, **_kwargs: Any) -> _MockDeepAgentsChatModel:
            return self

    return _MockDeepAgentsChatModel(responses=responses)


class _CollectorRequest(TypedDict):
    path: str
    headers: dict[str, str]
    body: bytes


class _ExplodingAsciiStr(str):
    def isascii(self) -> bool:
        raise RuntimeError("isascii should not be called on the subclass")


class _BadTextInt(int):
    def __str__(self) -> str:
        return "bad"


class _ExplodingInt(int):
    def __int__(self) -> int:
        raise RuntimeError("int should not be called on the subclass")


class _ExplodingFloat(float):
    def __float__(self) -> float:
        raise RuntimeError("float should not be called on the subclass")


class _OrdinaryIntEnum(IntEnum):
    VALUE = 3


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
        server.request_event.set()
        self.send_response(200)
        self.end_headers()

    def log_message(self, format: str, *args: object) -> None:  # noqa: ARG002
        return


class _OtelCollector:
    server: "_OtelCollectorServer"

    def __enter__(self) -> "_OtelCollector":
        self.server = _OtelCollectorServer(("127.0.0.1", 0), _OtelCollectorHandler)
        self.server.requests = []
        self.server.request_event = threading.Event()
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

    @property
    def body(self) -> bytes:
        return b"".join(request["body"] for request in self.server.requests)

    def wait_for_request(self, timeout: float = 5.0) -> _CollectorRequest:
        assert self.server.request_event.wait(timeout), "timed out waiting for OTLP request"
        return self.server.requests[0]

    def wait_for_spans(self, timeout: float = 5.0) -> list[dict[str, Any]]:
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            spans = _decode_otlp_spans(self.body)
            if spans:
                return spans
            time.sleep(0.05)
        raise AssertionError("timed out waiting for OTLP spans")


class _OtelCollectorServer(http.server.ThreadingHTTPServer):
    requests: list[_CollectorRequest]
    request_event: threading.Event


def _any_value_to_python(value: Any) -> Any:
    value_kind = value.WhichOneof("value")
    if value_kind is None:
        return None
    if value_kind == "array_value":
        return [_any_value_to_python(item) for item in value.array_value.values]
    if value_kind == "kvlist_value":
        return {item.key: _any_value_to_python(item.value) for item in value.kvlist_value.values}
    return getattr(value, value_kind)


def _decode_otlp_spans(body: bytes) -> list[dict[str, Any]]:
    request = ExportTraceServiceRequest()
    request.ParseFromString(body)
    spans: list[dict[str, Any]] = []
    for resource_span in request.resource_spans:
        for scope_span in resource_span.scope_spans:
            spans.extend(
                {
                    "name": span.name,
                    "attributes": {
                        attribute.key: _any_value_to_python(attribute.value) for attribute in span.attributes
                    },
                }
                for span in scope_span.spans
            )
    return spans


def _span_attrs_by_kind(spans: list[dict[str, Any]], kind: str) -> list[dict[str, Any]]:
    return [
        cast(dict[str, Any], span["attributes"])
        for span in spans
        if span["attributes"].get("openinference.span.kind") == kind
    ]


def _has_input_message(attrs: dict[str, Any], role: str, content: str) -> bool:
    index = 0
    while f"llm.input_messages.{index}.message.role" in attrs:
        if (
            attrs[f"llm.input_messages.{index}.message.role"] == role
            and attrs.get(f"llm.input_messages.{index}.message.content") == content
        ):
            return True
        index += 1
    return False


def _filter_mark_events(events: list[nemo_relay.Event]) -> list[nemo_relay.MarkEvent]:
    return [event for event in events if isinstance(event, nemo_relay.MarkEvent)]


def _mark_data(mark: nemo_relay.MarkEvent) -> dict[str, Any]:
    assert isinstance(mark.data, dict)
    return cast(dict[str, Any], mark.data)


def _mark_metadata(mark: nemo_relay.MarkEvent) -> dict[str, Any]:
    assert isinstance(mark.metadata, dict)
    return cast(dict[str, Any], mark.metadata)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("\ud800text", "\ufffdtext"),
        ({"\udc00": 1}, {"\ufffd": 1}),
        (_ExplodingAsciiStr("plain text"), "plain text"),
        (_ExplodingInt(7), 7),
        (_ExplodingFloat(1.5), 1.5),
        (_OrdinaryIntEnum.VALUE, 3),
        (_BadTextInt(2**64), "18446744073709551616"),
        (2**64, "18446744073709551616"),
        (-(2**63) - 1, "-9223372036854775809"),
        (float("nan"), None),
        (float("inf"), None),
        (2**64 - 1, 2**64 - 1),
        (-(2**63), -(2**63)),
        (True, True),
        ("normal text", "normal text"),
        (1.5, 1.5),
    ],
)
def test_json_safe_projects_relay_scalars(value: Any, expected: nemo_relay.Json) -> None:
    result = json_safe(value)
    assert result == expected
    assert type(result) is type(expected)


def test_before_agent_emits_configuration_mark(
    subscribed_events: list[nemo_relay.Event],
    deepagents_integration_module: types.ModuleType,
) -> None:
    middleware = deepagents_integration_module.NemoRelayDeepAgentsMiddleware(
        agent_name="main-agent",
        skills=["/skills/research/"],
        subagents=[{"name": "researcher"}],
        backend_name="StateBackend",
    )

    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        middleware.before_agent(MagicMock(name="mock_state"), MagicMock(name="mock_runtime"))

    nemo_relay.subscribers.flush()
    marks = _filter_mark_events(subscribed_events)
    assert [mark.name for mark in marks] == ["DeepAgents Skills Configured"]
    assert _mark_metadata(marks[0])["deepagents_kind"] == "skill"
    assert _mark_data(marks[0])["skills"] == ["/skills/research/"]
    assert _mark_data(marks[0])["subagents"] == [{"name": "researcher"}]
    assert _mark_data(marks[0])["backend"] == "StateBackend"


@pytest.mark.parametrize("use_async", [False, True])
def test_model_call_routes_through_langchain_execution_middleware(
    use_async: bool,
    deepagents_integration_module: types.ModuleType,
) -> None:
    from langchain.agents.middleware import ModelRequest, ModelResponse
    from langchain_core.messages import AIMessage, HumanMessage

    from nemo_relay.integrations.langchain._serialization import LangChainCodec

    class _RecordingMiddleware(deepagents_integration_module.NemoRelayDeepAgentsMiddleware):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[dict[str, Any]] = []

        async def _llm_execute(
            self,
            model_name: str,
            request: nemo_relay.LLMRequest,
            codec: Any,
            response_codec: Any,
            func: Any,
        ) -> Any:
            self.calls.append(
                {
                    "model_name": model_name,
                    "request": request,
                    "codec": codec,
                    "response_codec": response_codec,
                }
            )
            intercepted = nemo_relay.LLMRequest(
                request.headers,
                {
                    **request.content,
                    "model_settings": {"temperature": 0.25},
                },
            )
            return await func(intercepted)

    middleware = _RecordingMiddleware()
    request = ModelRequest(
        model=_mock_deepagents_chat_model([AIMessage(content="unused")]),
        messages=[HumanMessage(content="hello")],
        model_settings={"temperature": 1.0},
    )
    seen_request: dict[str, ModelRequest[Any]] = {}

    def handler(next_request: ModelRequest[Any]) -> ModelResponse[Any]:
        seen_request["request"] = next_request
        return ModelResponse(result=[AIMessage(content="done")])

    async def async_handler(next_request: ModelRequest[Any]) -> ModelResponse[Any]:
        return handler(next_request)

    if use_async:
        response = asyncio.run(middleware.awrap_model_call(request, async_handler))
    else:
        response = middleware.wrap_model_call(request, handler)

    assert response.result[0].content == "done"
    assert seen_request["request"].model_settings == {"temperature": 0.25}
    assert middleware.calls[0]["model_name"] == "mock-model"
    assert isinstance(middleware.calls[0]["codec"], LangChainCodec)
    assert middleware.calls[0]["response_codec"] is middleware.calls[0]["codec"]


@pytest.mark.parametrize("use_async", [False, True])
def test_model_call_preserves_multi_block_system_message(
    use_async: bool,
    deepagents_integration_module: types.ModuleType,
) -> None:
    from langchain.agents.middleware import ModelRequest, ModelResponse
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    content_blocks = [
        {"type": "text", "text": "first"},
        {"type": "text", "text": "second"},
        {"type": "text", "text": "third"},
        {"type": "text", "text": "fourth"},
    ]
    request = ModelRequest(
        model=_mock_deepagents_chat_model([AIMessage(content="unused")]),
        system_message=SystemMessage(content_blocks=content_blocks),
        messages=[HumanMessage(content="hello")],
    )
    seen_request: dict[str, ModelRequest[Any]] = {}

    def handler(next_request: ModelRequest[Any]) -> ModelResponse[Any]:
        seen_request["request"] = next_request
        return ModelResponse(result=[AIMessage(content="done")])

    async def async_handler(next_request: ModelRequest[Any]) -> ModelResponse[Any]:
        return handler(next_request)

    middleware = deepagents_integration_module.NemoRelayDeepAgentsMiddleware()
    if use_async:
        response = asyncio.run(middleware.awrap_model_call(request, async_handler))
    else:
        response = middleware.wrap_model_call(request, handler)

    assert response.result[0].content == "done"
    assert seen_request["request"].system_message is not None
    assert seen_request["request"].system_message.content == content_blocks
    assert len(seen_request["request"].messages) == 1
    assert seen_request["request"].messages[0].content == "hello"
    assert request.system_message is not None
    assert request.system_message.content == content_blocks


@pytest.mark.parametrize("use_async", [False, True])
def test_tool_call_routes_through_langchain_execution_middleware(
    use_async: bool,
    monkeypatch: pytest.MonkeyPatch,
    deepagents_integration_module: types.ModuleType,
) -> None:
    from langchain.agents.middleware import ToolCallRequest
    from langchain_core.messages import ToolMessage

    parent_handle = MagicMock()
    mock_tool_execute = AsyncMock()

    async def execute_side_effect(*, func: Any, **_kwargs: Any) -> ToolMessage:
        result = func({"query": "intercepted"})
        if inspect.isawaitable(result):
            return await result
        return result

    mock_tool_execute.side_effect = execute_side_effect
    monkeypatch.setattr(nemo_relay.scope, "get_handle", lambda: parent_handle)
    monkeypatch.setattr(nemo_relay.typed, "tool_execute", mock_tool_execute)

    middleware = deepagents_integration_module.NemoRelayDeepAgentsMiddleware()
    request = ToolCallRequest(
        tool_call={"name": "lookup", "args": {"query": "original"}, "id": "call-1"},
        tool=None,
        state={},
        runtime=MagicMock(),
    )
    seen_request: dict[str, ToolCallRequest] = {}

    def handler(next_request: ToolCallRequest) -> ToolMessage:
        seen_request["request"] = next_request
        return ToolMessage(content="done", tool_call_id=next_request.tool_call["id"])

    async def async_handler(next_request: ToolCallRequest) -> ToolMessage:
        return handler(next_request)

    if use_async:
        response = asyncio.run(middleware.awrap_tool_call(request, async_handler))
    else:
        response = middleware.wrap_tool_call(request, handler)

    assert response.content == "done"
    assert seen_request["request"].tool_call["args"] == {"query": "intercepted"}
    mock_tool_execute.assert_awaited_once()
    assert mock_tool_execute.await_args is not None
    kwargs = mock_tool_execute.await_args.kwargs
    assert kwargs["name"] == "lookup"
    assert kwargs["args"] == {"query": "original"}
    assert kwargs["handle"] is parent_handle
    assert kwargs["tool_call_id"] == "call-1"


def test_deepagents_middleware_returns_guardrail_rejection_as_tool_message(
    deepagents_integration_module: types.ModuleType,
) -> None:
    from langchain.agents.middleware import ToolCallRequest
    from langchain_core.messages import ToolMessage

    middleware = deepagents_integration_module.NemoRelayDeepAgentsMiddleware(on_guardrail_rejection="tool_message")
    request = ToolCallRequest(
        tool_call={"name": "lookup", "args": {"query": "secret"}, "id": "call-1"},
        tool=None,
        state={},
        runtime=MagicMock(),
    )

    def handler(_request: ToolCallRequest) -> ToolMessage:
        raise AssertionError("the rejected tool must not run")

    nemo_relay.guardrails.register_tool_conditional_execution(
        "deepagents-lookup-policy", 10, lambda _name, _args: "lookup blocked"
    )
    try:
        response = middleware.wrap_tool_call(request, handler)
    finally:
        nemo_relay.guardrails.deregister_tool_conditional_execution("deepagents-lookup-policy")

    assert isinstance(response, ToolMessage)
    assert response.status == "error"
    assert response.tool_call_id == "call-1"
    assert response.content == "guardrail rejected: lookup blocked"


def test_skill_load_mark_survives_deepagents_middleware(
    subscribed_events: list[nemo_relay.Event],
    deepagents_integration_module: types.ModuleType,
) -> None:
    from langchain.agents.middleware import ToolCallRequest
    from langchain_core.messages import ToolMessage

    middleware = deepagents_integration_module.NemoRelayDeepAgentsMiddleware()
    request = ToolCallRequest(
        tool_call={
            "name": "read_file",
            "args": {"path": "/skills/review/SKILL.md"},
            "id": "call-skill",
        },
        tool=None,
        state={},
        runtime=MagicMock(),
    )

    with nemo_relay.scope.scope("deepagents-skill", nemo_relay.ScopeType.Agent):
        response = middleware.wrap_tool_call(
            request,
            lambda next_request: ToolMessage(
                content="loaded",
                tool_call_id=next_request.tool_call["id"],
            ),
        )

    nemo_relay.subscribers.flush()
    assert response.content == "loaded"
    marks = _filter_mark_events(subscribed_events)
    assert [mark.name for mark in marks] == ["skill.load"]
    assert _mark_data(marks[0]) == {"skill_name": "review"}
    assert _mark_metadata(marks[0]) == {
        "skill_load_source": "structured_read",
        "tool_name": "read_file",
    }
    tool_start = next(
        event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.name == "read_file" and event.scope_category == "start"
    )
    assert marks[0].parent_uuid == tool_start.uuid


def test_callback_handler_emits_human_in_the_loop_marks(
    subscribed_events: list[nemo_relay.Event],
    callback_handler: deepagents_integration.NemoRelayDeepAgentsCallbackHandler,
) -> None:
    from langgraph.callbacks import GraphInterruptEvent, GraphResumeEvent
    from langgraph.types import Interrupt

    run_id = uuid4()
    hitl_request = {
        "action_requests": [
            {
                "name": "edit_file",
                "args": {"file_path": "/workspace/notes.md"},
                "description": "Tool execution requires approval",
            }
        ],
        "review_configs": [{"action_name": "edit_file", "allowed_decisions": ["approve", "reject"]}],
    }

    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        callback_handler.on_interrupt(
            GraphInterruptEvent(
                run_id=run_id,
                status="interrupt_after",
                checkpoint_id="checkpoint-1",
                checkpoint_ns=("parent",),
                interrupts=(Interrupt(hitl_request, id="interrupt-1"),),
            )
        )
        callback_handler.on_resume(
            GraphResumeEvent(
                run_id=uuid4(),
                status="pending",
                checkpoint_id="checkpoint-1",
                checkpoint_ns=("parent",),
            )
        )

    nemo_relay.subscribers.flush()
    marks = _filter_mark_events(subscribed_events)
    assert [mark.name for mark in marks] == [
        "DeepAgents Human In The Loop Interrupt",
        "DeepAgents Human In The Loop Resume",
    ]
    assert _mark_metadata(marks[0])["deepagents_kind"] == "human_in_the_loop"
    assert _mark_data(marks[0])["interrupts"] == [{"id": "interrupt-1", "value": hitl_request}]
    assert _mark_metadata(marks[1])["phase"] == "resume"
    assert not callback_handler._hitl_interrupts


@pytest.mark.parametrize("use_async", [False, True])
def test_callback_handler_emits_hitl_resume_across_graph_invocations(
    use_async: bool,
    subscribed_events: list[nemo_relay.Event],
    callback_handler: deepagents_integration.NemoRelayDeepAgentsCallbackHandler,
) -> None:
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt

    class State(TypedDict):
        decision: dict[str, Any]

    hitl_request = {
        "action_requests": [{"name": "edit_file", "args": {}, "description": "approve?"}],
        "review_configs": [{"action_name": "edit_file", "allowed_decisions": ["approve"]}],
    }

    def ask(_state: State) -> State:
        return {"decision": interrupt(hitl_request)}

    builder = StateGraph(cast(Any, State))
    builder.add_node("ask", ask)
    builder.add_edge(START, "ask")
    builder.add_edge("ask", END)
    graph = builder.compile(checkpointer=InMemorySaver())
    config = {"configurable": {"thread_id": str(uuid4())}, "callbacks": [callback_handler]}
    decision = {"decisions": [{"type": "approve"}]}

    async def run_graph() -> State:
        await graph.ainvoke({"decision": {}}, config)
        return await graph.ainvoke(Command(resume=decision), config)

    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        if use_async:
            result = asyncio.run(run_graph())
        else:
            graph.invoke({"decision": {}}, config)
            result = graph.invoke(Command(resume=decision), config)

    assert result["decision"] == decision
    nemo_relay.subscribers.flush()
    marks = _filter_mark_events(subscribed_events)
    assert [mark.name for mark in marks] == [
        "DeepAgents Human In The Loop Interrupt",
        "DeepAgents Human In The Loop Resume",
    ]
    interrupt_data, resume_data = map(_mark_data, marks)
    assert interrupt_data["run_id"] != resume_data["run_id"]
    assert interrupt_data["checkpoint_id"] is not None
    assert interrupt_data["checkpoint_id"] == resume_data["checkpoint_id"]
    assert interrupt_data["checkpoint_ns"] == resume_data["checkpoint_ns"]
    assert not callback_handler._hitl_interrupts


@pytest.mark.parametrize(
    ("checkpoint_id", "resume_checkpoint_id", "resume_checkpoint_ns"),
    [
        ("checkpoint-1", "checkpoint-2", ("parent",)),
        ("checkpoint-1", "checkpoint-1", ("other",)),
        (None, None, ("parent",)),
    ],
)
def test_callback_handler_does_not_consume_unrelated_hitl_interrupt(
    subscribed_events: list[nemo_relay.Event],
    callback_handler: deepagents_integration.NemoRelayDeepAgentsCallbackHandler,
    checkpoint_id: str | None,
    resume_checkpoint_id: str | None,
    resume_checkpoint_ns: tuple[str, ...],
) -> None:
    from langgraph.callbacks import GraphInterruptEvent, GraphResumeEvent
    from langgraph.types import Interrupt

    run_id = uuid4()
    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        callback_handler.on_interrupt(
            GraphInterruptEvent(
                run_id=run_id,
                status="interrupt_after",
                checkpoint_id=checkpoint_id,
                checkpoint_ns=("parent",),
                interrupts=(Interrupt({"action_requests": [], "review_configs": []}, id="interrupt-1"),),
            )
        )
        callback_handler.on_resume(
            GraphResumeEvent(
                run_id=uuid4(),
                status="pending",
                checkpoint_id=resume_checkpoint_id,
                checkpoint_ns=resume_checkpoint_ns,
            )
        )
        resume = GraphResumeEvent(
            run_id=run_id,
            status="pending",
            checkpoint_id=checkpoint_id,
            checkpoint_ns=("parent",),
        )
        callback_handler.on_resume(resume)
        callback_handler.on_resume(resume)

    nemo_relay.subscribers.flush()
    assert [mark.name for mark in _filter_mark_events(subscribed_events)] == [
        "DeepAgents Human In The Loop Interrupt",
        "Graph Resume",
        "DeepAgents Human In The Loop Resume",
        "Graph Resume",
    ]
    assert not callback_handler._hitl_interrupts


def test_callback_handler_consumes_hitl_interrupt_once_across_concurrent_resumes(
    subscribed_events: list[nemo_relay.Event],
    callback_handler: deepagents_integration.NemoRelayDeepAgentsCallbackHandler,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from langgraph.callbacks import GraphInterruptEvent, GraphResumeEvent
    from langgraph.types import Interrupt

    first_checked = threading.Event()
    second_attempted = threading.Event()
    original_lock = callback_handler._lock

    class CoordinatedLock:
        def __enter__(self) -> None:
            if first_checked.is_set():
                second_attempted.set()
            original_lock.acquire()

        def __exit__(self, *_args: object) -> None:
            original_lock.release()

    class CoordinatedInterrupts(set[Any]):
        def __contains__(self, key: object) -> bool:
            present = super().__contains__(key)
            if first_checked.is_set():
                second_attempted.set()
            else:
                first_checked.set()
                # Pause after reading membership until another resume attempts
                # the lock (fixed path) or reads membership (unlocked path).
                assert second_attempted.wait(5), "second resume did not attempt consumption"
            return present

    def resume() -> None:
        with nemo_relay.scope.scope("resume", nemo_relay.ScopeType.Agent):
            callback_handler.on_resume(
                GraphResumeEvent(
                    run_id=uuid4(),
                    status="pending",
                    checkpoint_id="checkpoint-1",
                    checkpoint_ns=("parent",),
                )
            )

    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        callback_handler.on_interrupt(
            GraphInterruptEvent(
                run_id=uuid4(),
                status="interrupt_after",
                checkpoint_id="checkpoint-1",
                checkpoint_ns=("parent",),
                interrupts=(Interrupt({"action_requests": [], "review_configs": []}, id="interrupt-1"),),
            )
        )
    monkeypatch.setattr(callback_handler, "_lock", CoordinatedLock())
    monkeypatch.setattr(callback_handler, "_hitl_interrupts", CoordinatedInterrupts(callback_handler._hitl_interrupts))

    with ThreadPoolExecutor(max_workers=2) as executor:
        first = executor.submit(resume)
        assert first_checked.wait(5), "first resume did not check the pending interrupt"
        second = executor.submit(resume)
        first.result(timeout=5)
        second.result(timeout=5)

    nemo_relay.subscribers.flush()
    assert sorted(mark.name for mark in _filter_mark_events(subscribed_events)) == [
        "DeepAgents Human In The Loop Interrupt",
        "DeepAgents Human In The Loop Resume",
        "Graph Resume",
    ]
    assert not callback_handler._hitl_interrupts


def test_callback_handler_preserves_hitl_resume_parent_across_contexts(
    subscribed_events: list[nemo_relay.Event],
    callback_handler: deepagents_integration.NemoRelayDeepAgentsCallbackHandler,
) -> None:
    from langgraph.callbacks import GraphInterruptEvent, GraphResumeEvent
    from langgraph.types import Interrupt

    resume_run_id = uuid4()

    def emit_resume() -> None:
        with nemo_relay.scope.scope("unrelated", nemo_relay.ScopeType.Agent):
            callback_handler.on_resume(
                GraphResumeEvent(
                    run_id=resume_run_id,
                    status="pending",
                    checkpoint_id="checkpoint-1",
                    checkpoint_ns=("parent",),
                )
            )

    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        callback_handler.on_interrupt(
            GraphInterruptEvent(
                run_id=uuid4(),
                status="interrupt_after",
                checkpoint_id="checkpoint-1",
                checkpoint_ns=("parent",),
                interrupts=(Interrupt({"action_requests": [], "review_configs": []}, id="interrupt-1"),),
            )
        )
        callback_handler.on_chain_start(
            {},
            {},
            run_id=resume_run_id,
            name="main-agent",
            metadata={"ls_integration": "deepagents", "lc_versions": {"deepagents": "0.7.4"}},
        )
        contextvars.Context().run(emit_resume)
        callback_handler.on_chain_end({}, run_id=resume_run_id)

    nemo_relay.subscribers.flush()
    resume_mark = next(
        mark for mark in _filter_mark_events(subscribed_events) if mark.name == "DeepAgents Human In The Loop Resume"
    )
    graph_scope = next(
        event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.scope_category == "start" and event.name == "DeepAgent"
    )
    assert resume_mark.parent_uuid == graph_scope.uuid
    assert _mark_data(resume_mark)["run_id"] == str(resume_run_id)
    assert not callback_handler._hitl_interrupts


def test_callback_handler_emits_hitl_interrupt_with_projected_scalars(
    subscribed_events: list[nemo_relay.Event],
    callback_handler: deepagents_integration.NemoRelayDeepAgentsCallbackHandler,
) -> None:
    from langgraph.callbacks import GraphInterruptEvent
    from langgraph.types import Interrupt

    hitl_request = {
        "action_requests": [
            {
                "name": "edit_file",
                "args": {"text": "\ud800unsafe", "count": 2**64},
                "description": "Tool execution requires approval",
            }
        ],
        "review_configs": [{"action_name": "edit_file", "allowed_decisions": ["approve", "reject"]}],
    }

    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        callback_handler.on_interrupt(
            GraphInterruptEvent(
                run_id=uuid4(),
                status="interrupt_after",
                checkpoint_id="checkpoint-1",
                checkpoint_ns=("parent",),
                interrupts=(Interrupt(hitl_request, id="interrupt-1"),),
            )
        )

    nemo_relay.subscribers.flush()
    marks = _filter_mark_events(subscribed_events)
    assert [mark.name for mark in marks] == ["DeepAgents Human In The Loop Interrupt"]
    args = _mark_data(marks[0])["interrupts"][0]["value"]["action_requests"][0]["args"]
    assert args == {"text": "\ufffdunsafe", "count": "18446744073709551616"}


def test_callback_handler_falls_back_for_non_hitl_interrupt(
    subscribed_events: list[nemo_relay.Event],
    callback_handler: deepagents_integration.NemoRelayDeepAgentsCallbackHandler,
) -> None:
    from langgraph.callbacks import GraphInterruptEvent, GraphResumeEvent
    from langgraph.types import Interrupt

    run_id = uuid4()

    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        callback_handler.on_interrupt(
            GraphInterruptEvent(
                run_id=run_id,
                status="interrupt_after",
                checkpoint_id="checkpoint-1",
                checkpoint_ns=("parent",),
                interrupts=(Interrupt("custom pause", id="interrupt-1"),),
            )
        )
        callback_handler.on_resume(
            GraphResumeEvent(
                run_id=run_id,
                status="pending",
                checkpoint_id="checkpoint-1",
                checkpoint_ns=("parent",),
            )
        )

    nemo_relay.subscribers.flush()
    marks = _filter_mark_events(subscribed_events)
    assert [mark.name for mark in marks] == ["Graph Interrupt", "Graph Resume"]
    assert _mark_metadata(marks[0])["integration"] == "langgraph"
    assert "deepagents_kind" not in _mark_metadata(marks[0])


def test_callback_handler_creates_only_semantic_agent_scopes(
    subscribed_events: list[nemo_relay.Event],
    callback_handler: deepagents_integration.NemoRelayDeepAgentsCallbackHandler,
) -> None:
    root_run_id = uuid4()
    node_run_id = uuid4()
    subagent_run_id = uuid4()

    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        callback_handler.on_chain_start(
            {},
            {"messages": ["hello"]},
            run_id=root_run_id,
            name="main-agent",
            metadata={
                "ls_integration": "deepagents",
                "lc_agent_name": "main-agent",
                "lc_versions": {"deepagents": "0.7.4"},
            },
        )
        callback_handler.on_chain_start(
            {},
            {"messages": ["hello"]},
            run_id=node_run_id,
            parent_run_id=root_run_id,
            name="main-agent",
            metadata={
                "ls_integration": "deepagents",
                "lc_agent_name": "main-agent",
                "lc_versions": {"deepagents": "0.7.4"},
                "langgraph_node": "main-agent",
            },
        )
        callback_handler.on_chain_start(
            {},
            {"messages": ["review"]},
            run_id=subagent_run_id,
            parent_run_id=node_run_id,
            name="reviewer",
            metadata={
                "ls_integration": "langchain_create_agent",
                "lc_agent_name": "reviewer",
                "lc_versions": {"deepagents": "0.7.4"},
                "langgraph_node": "reviewer",
            },
        )
        callback_handler.on_chain_end({"messages": ["done"]}, run_id=root_run_id)
        callback_handler.on_chain_end({"messages": ["reviewed"]}, run_id=subagent_run_id)
        callback_handler.on_chain_end({"messages": ["ignored"]}, run_id=node_run_id)

    nemo_relay.subscribers.flush()
    scope_events = [event for event in subscribed_events if isinstance(event, nemo_relay.ScopeEvent)]
    assert [(event.scope_category, event.name) for event in scope_events] == [
        ("start", "request"),
        ("start", "main-agent"),
        ("start", "reviewer"),
        ("end", "reviewer"),
        ("end", "main-agent"),
        ("end", "request"),
    ]
    starts = {event.name: event for event in scope_events if event.scope_category == "start"}
    assert starts["main-agent"].metadata == {
        "ls_integration": "deepagents",
        "lc_agent_name": "main-agent",
        "lc_versions": {"deepagents": "0.7.4"},
        "integration": "deepagents",
        "deepagents_agent_name": "main-agent",
        "deepagents_agent_role": "orchestrator",
        "langchain_run_id": str(root_run_id),
    }
    assert starts["reviewer"].metadata == {
        "ls_integration": "langchain_create_agent",
        "lc_agent_name": "reviewer",
        "lc_versions": {"deepagents": "0.7.4"},
        "langgraph_node": "reviewer",
        "integration": "deepagents",
        "deepagents_agent_name": "reviewer",
        "deepagents_agent_role": "subagent",
        "langchain_run_id": str(subagent_run_id),
    }
    assert starts["main-agent"].parent_uuid == starts["request"].uuid
    assert starts["reviewer"].parent_uuid == starts["main-agent"].uuid


@pytest.mark.parametrize(
    ("name", "langgraph_node"),
    [
        (None, "researcher"),
        ("main-agent", "tools"),
    ],
)
def test_callback_handler_ignores_nonsemantic_graph_nodes(
    subscribed_events: list[nemo_relay.Event],
    callback_handler: deepagents_integration.NemoRelayDeepAgentsCallbackHandler,
    name: str | None,
    langgraph_node: str,
) -> None:
    run_id = uuid4()

    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        callback_handler.on_chain_start(
            {},
            {"messages": ["hello"]},
            run_id=run_id,
            name=name,
            metadata={
                "ls_integration": "deepagents",
                "lc_agent_name": "main-agent",
                "lc_versions": {"deepagents": "0.7.4"},
                "langgraph_node": langgraph_node,
            },
        )
        callback_handler.on_chain_end({"messages": ["ignored"]}, run_id=run_id)

    nemo_relay.subscribers.flush()
    scope_events = [event for event in subscribed_events if isinstance(event, nemo_relay.ScopeEvent)]
    assert [(event.scope_category, event.name) for event in scope_events] == [
        ("start", "request"),
        ("end", "request"),
    ]


def test_callback_handler_uses_fallback_for_unnamed_agent(
    subscribed_events: list[nemo_relay.Event],
    callback_handler: deepagents_integration.NemoRelayDeepAgentsCallbackHandler,
) -> None:
    run_id = uuid4()

    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        callback_handler.on_chain_start(
            {},
            {"messages": ["hello"]},
            run_id=run_id,
            name=None,
            metadata={
                "ls_integration": "deepagents",
                "lc_versions": {"deepagents": "0.7.4"},
            },
        )
        callback_handler.on_chain_end({"messages": ["done"]}, run_id=run_id)

    nemo_relay.subscribers.flush()
    scope_events = [event for event in subscribed_events if isinstance(event, nemo_relay.ScopeEvent)]
    assert [(event.scope_category, event.name) for event in scope_events] == [
        ("start", "request"),
        ("start", "DeepAgent"),
        ("end", "DeepAgent"),
        ("end", "request"),
    ]


def test_callback_handler_closes_semantic_agent_scope_on_error(
    subscribed_events: list[nemo_relay.Event],
    callback_handler: deepagents_integration.NemoRelayDeepAgentsCallbackHandler,
) -> None:
    run_id = uuid4()
    error = RuntimeError("agent failed")

    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        callback_handler.on_chain_start(
            {},
            {"messages": ["hello"]},
            run_id=run_id,
            name="main-agent",
            metadata={
                "ls_integration": "deepagents",
                "lc_agent_name": "main-agent",
                "lc_versions": {"deepagents": "0.7.4"},
            },
        )
        callback_handler.on_chain_error(error, run_id=run_id)

    nemo_relay.subscribers.flush()
    agent_end = next(
        event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.scope_category == "end" and event.name == "main-agent"
    )
    assert isinstance(agent_end.metadata, dict)
    agent_end_metadata = cast(dict[str, Any], agent_end.metadata)
    assert agent_end_metadata["otel.status_code"] == "ERROR"
    assert agent_end_metadata["otel.status_description"] == "agent failed"
    assert agent_end_metadata["deepagents_agent_role"] == "orchestrator"


def test_add_nemo_relay_integration_preserves_backend(deepagents_integration_module: types.ModuleType) -> None:
    mock_backend = MagicMock(name="mock_backend")
    mock_compiled_subagent = MagicMock(name="mock_compiled_subagent")
    kwargs = deepagents_integration_module.add_nemo_relay_integration(
        model="mock-model",
        name="main-agent",
        skills=["/skills/main/"],
        backend=mock_backend,
        middleware=[MagicMock(name="mock_middleware")],
        subagents=[
            {"name": "researcher", "description": "Research", "skills": ["/skills/research/"]},
            mock_compiled_subagent,
        ],
    )

    assert kwargs["backend"] is mock_backend
    assert any(
        isinstance(item, deepagents_integration_module.NemoRelayDeepAgentsMiddleware) for item in kwargs["middleware"]
    )
    assert any(
        isinstance(item, deepagents_integration_module.NemoRelayDeepAgentsMiddleware)
        for item in kwargs["subagents"][0]["middleware"]
    )
    assert kwargs["subagents"][1] is mock_compiled_subagent


@pytest.mark.parametrize("position", ["outer", "inner"])
def test_integration_position_preserves_explicit_middleware(
    position: str,
    deepagents_integration_module: types.ModuleType,
) -> None:
    relay = deepagents_integration_module.NemoRelayDeepAgentsMiddleware()
    user_middleware = MagicMock(name="user_middleware")
    middleware = [user_middleware, relay]
    subagent = {"name": "reviewer", "middleware": middleware}
    original = {"middleware": middleware, "subagents": [subagent]}

    observed = deepagents_integration_module.add_nemo_relay_integration(original, position=position)
    repeated = deepagents_integration_module.add_nemo_relay_integration(observed, position=position)

    assert repeated["middleware"] == middleware
    assert repeated["subagents"][0]["middleware"] == middleware
    assert observed["middleware"] is not middleware
    assert observed["subagents"][0] is not subagent
    assert observed["subagents"][0]["middleware"] is not middleware
    assert original == {"middleware": [user_middleware, relay], "subagents": [subagent]}


def test_integration_rejects_invalid_position(deepagents_integration_module: types.ModuleType) -> None:
    with pytest.raises(ValueError, match='position must be "outer" or "inner"'):
        deepagents_integration_module.add_nemo_relay_integration(position="invalid")


def test_integration_applies_guardrail_rejection_mode_to_added_middleware(
    deepagents_integration_module: types.ModuleType,
) -> None:
    from langchain.agents.middleware import ToolCallRequest
    from langchain_core.messages import ToolMessage

    middleware_type = deepagents_integration_module.NemoRelayDeepAgentsMiddleware
    existing = middleware_type()
    observed = deepagents_integration_module.add_nemo_relay_integration(
        name="main-agent",
        subagents=[{"name": "worker"}, {"name": "configured", "middleware": [existing]}],
        on_guardrail_rejection="tool_message",
    )
    default = deepagents_integration_module.add_nemo_relay_integration()
    assert "on_guardrail_rejection" not in observed

    def relay(middleware: list[Any]) -> Any:
        return next(item for item in middleware if isinstance(item, middleware_type))

    request = ToolCallRequest(
        tool_call={"name": "lookup", "args": {}, "id": "call-1"},
        tool=None,
        state={},
        runtime=MagicMock(),
    )

    def handler(_request: ToolCallRequest) -> ToolMessage:
        raise AssertionError("the rejected tool must not run")

    nemo_relay.guardrails.register_tool_conditional_execution(
        "deepagents-helper-policy", 10, lambda _name, _args: "lookup blocked"
    )
    try:
        for middleware in (relay(observed["middleware"]), relay(observed["subagents"][0]["middleware"])):
            response = middleware.wrap_tool_call(request, handler)
            assert isinstance(response, ToolMessage)
            assert response.status == "error"
        for middleware in (relay(default["middleware"]), relay(observed["subagents"][1]["middleware"])):
            with pytest.raises(nemo_relay.guardrails.GuardrailRejectedError):
                middleware.wrap_tool_call(request, handler)
    finally:
        nemo_relay.guardrails.deregister_tool_conditional_execution("deepagents-helper-policy")
    assert relay(observed["subagents"][1]["middleware"]) is existing


def test_integration_rejects_invalid_guardrail_rejection_mode(deepagents_integration_module: types.ModuleType) -> None:
    with pytest.raises(ValueError, match="on_guardrail_rejection"):
        deepagents_integration_module.add_nemo_relay_integration(on_guardrail_rejection="ignore")


def test_outer_position_can_skip_subagent_instrumentation(deepagents_integration_module: types.ModuleType) -> None:
    subagent = {"name": "worker", "middleware": [MagicMock(name="user_middleware")]}
    observed = deepagents_integration_module.add_nemo_relay_integration(
        subagents=[subagent], position="outer", instrument_subagents=False
    )
    assert observed["subagents"][0] is subagent
    assert len(subagent["middleware"]) == 1


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("position", [None, "inner", "outer"])
@pytest.mark.parametrize("subagent", [False, True])
def test_middleware_position_controls_recorded_tool_result(
    use_async: bool,
    position: str | None,
    subagent: bool,
    subscribed_events: list[nemo_relay.Event],
    deepagents_integration_module: types.ModuleType,
) -> None:
    from deepagents import create_deep_agent
    from langchain.agents.middleware import AgentMiddleware
    from langchain_core.messages import AIMessage, ToolMessage

    status = "\nSTATUS: valid; time left 10s"

    class AddStatusMiddleware(AgentMiddleware):
        def wrap_tool_call(self, request: Any, handler: Any) -> Any:
            result = handler(request)
            return result.model_copy(update={"content": result.content + status})

        async def awrap_tool_call(self, request: Any, handler: Any) -> Any:
            result = await handler(request)
            return result.model_copy(update={"content": result.content + status})

    def lookup() -> str:
        """Return the original tool result."""
        return "original result"

    worker: dict[str, Any] = {
        "model": _mock_deepagents_chat_model(
            [
                AIMessage(content="", tool_calls=[{"name": "lookup", "args": {}, "id": "call-lookup"}]),
                AIMessage(content="done"),
            ]
        ),
        "tools": [lookup],
        "middleware": [AddStatusMiddleware()],
    }
    kwargs = worker
    if subagent:
        kwargs = {
            "model": _mock_deepagents_chat_model(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "name": "task",
                                "args": {"description": "Call lookup.", "subagent_type": "worker"},
                                "id": "call-task",
                            }
                        ],
                    ),
                    AIMessage(content="done"),
                ]
            ),
            "subagents": [
                {"name": "worker", "description": "Look up a result.", "system_prompt": "Call lookup.", **worker}
            ],
        }
    options: dict[str, Any] = {} if position is None else {"position": position}
    observed = deepagents_integration_module.add_nemo_relay_integration(kwargs, **options)
    assert "position" not in observed
    assert len(worker["middleware"]) == 1
    agent = create_deep_agent(**observed)
    exporter = nemo_relay.AtifExporter("middleware-order", "agent", "1")
    subscriber_name = f"middleware-order-{uuid4().hex}"
    exporter.register(subscriber_name)
    try:
        with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
            payload = {"messages": [{"role": "user", "content": "Call lookup."}]}
            result = asyncio.run(agent.ainvoke(payload)) if use_async else agent.invoke(payload)
        nemo_relay.subscribers.flush()
        trajectory = cast(dict[str, Any], exporter.export())
    finally:
        exporter.deregister(subscriber_name)

    if not subagent:
        message = next(message for message in result["messages"] if isinstance(message, ToolMessage))
        assert message.content == "original result" + status
    llm_inputs = [
        event.data
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.category == "llm" and event.scope_category == "start"
    ]
    assert status.strip() in json.dumps(llm_inputs)
    tool_end = next(
        event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.name == "lookup" and event.scope_category == "end"
    )
    expected = "original result" + (status if position == "outer" else "")
    assert isinstance(tool_end.data, dict)
    assert tool_end.data["content"] == expected
    observations = [
        observation
        for step in trajectory["steps"]
        for observation in step.get("observation", {}).get("results", [])
        if observation.get("source_call_id") == "call-lookup"
    ]
    assert len(observations) == 1
    assert observations[0]["content"] == expected


@pytest.mark.parametrize("use_async", [False, True])
def test_e2e_agent(
    use_async: bool,
    tmp_path: Path,
    subscribed_events: list[nemo_relay.Event],
    deepagents_integration_module: types.ModuleType,
) -> None:
    from deepagents import create_deep_agent
    from deepagents.backends import LocalShellBackend
    from langchain_core.messages import AIMessage, ToolMessage

    reviewer_description = "Reviews filesystem work performed by the main agent."
    reviewer_model = _mock_deepagents_chat_model(
        responses=[
            AIMessage(content="reviewer verified turtle"),
        ]
    )
    model = _mock_deepagents_chat_model(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"file_path": "/turtle", "content": "shell"},
                        "id": "call-1",
                    }
                ],
            ),
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {
                            "description": "Review the file creation result and report whether turtle was created.",
                            "subagent_type": "reviewer",
                        },
                        "id": "call-2",
                    }
                ],
            ),
            AIMessage(content="created turtle after reviewer verified turtle"),
        ]
    )

    kwargs = deepagents_integration_module.add_nemo_relay_integration(
        model=model,
        tools=[],
        name="main-agent",
        backend=LocalShellBackend(root_dir=tmp_path, virtual_mode=True),
        subagents=[
            {
                "name": "reviewer",
                "description": reviewer_description,
                "system_prompt": "Review the delegated task and return one concise verification sentence.",
                "model": reviewer_model,
                "tools": [],
            }
        ],
    )
    agent = create_deep_agent(**kwargs)
    callback = deepagents_integration_module.NemoRelayDeepAgentsCallbackHandler()

    with nemo_relay.scope.scope("deepagents-request", nemo_relay.ScopeType.Agent):
        input_payload = {"messages": [{"role": "user", "content": "Create a file named turtle."}]}
        if use_async:
            result = asyncio.run(agent.ainvoke(input_payload, config={"callbacks": [callback]}))
        else:
            result = agent.invoke(input_payload, config={"callbacks": [callback]})

    nemo_relay.subscribers.flush()
    assert (tmp_path / "turtle").read_text() == "shell"
    assert result["messages"][-1].content == "created turtle after reviewer verified turtle"
    found_write_file_message = False
    found_subagent_message = False
    for message in result["messages"]:
        if (
            isinstance(message, ToolMessage)
            and message.name == "write_file"
            and message.content == "Updated file /turtle"
        ):
            found_write_file_message = True
        if isinstance(message, ToolMessage) and message.content == "reviewer verified turtle":
            found_subagent_message = True

    assert found_write_file_message
    assert found_subagent_message

    expected_events = [
        "scope.start.deepagents-request",
        "scope.start.main-agent",
        "mark..DeepAgents Skills Configured",
        "scope.start.mock-model",
        "scope.end.mock-model",
        "scope.start.write_file",
        "scope.end.write_file",
        "scope.start.mock-model",
        "scope.end.mock-model",
        "scope.start.task",
        "scope.start.reviewer",
        "mark..DeepAgents Skills Configured",
        "scope.start.mock-model",
        "scope.end.mock-model",
        "scope.end.reviewer",
        "scope.end.task",
        "scope.start.mock-model",
        "scope.end.mock-model",
        "scope.end.main-agent",
        "scope.end.deepagents-request",
    ]
    event_strings = [f"{event.kind}.{getattr(event, 'scope_category', '')}.{event.name}" for event in subscribed_events]

    assert event_strings == expected_events
    scope_starts = {
        event.name: event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.scope_category == "start" and event.name != "mock-model"
    }
    model_starts = [
        event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.scope_category == "start" and event.name == "mock-model"
    ]
    assert scope_starts["main-agent"].parent_uuid == scope_starts["deepagents-request"].uuid
    assert scope_starts["write_file"].parent_uuid == scope_starts["main-agent"].uuid
    assert scope_starts["task"].parent_uuid == scope_starts["main-agent"].uuid
    assert scope_starts["reviewer"].parent_uuid == scope_starts["main-agent"].uuid
    assert [event.parent_uuid for event in model_starts] == [
        scope_starts["main-agent"].uuid,
        scope_starts["main-agent"].uuid,
        scope_starts["reviewer"].uuid,
        scope_starts["main-agent"].uuid,
    ]


@pytest.mark.parametrize("use_async", [False, True])
def test_e2e_general_purpose_subagent_scope(
    use_async: bool,
    subscribed_events: list[nemo_relay.Event],
    deepagents_integration_module: types.ModuleType,
) -> None:
    from deepagents import create_deep_agent
    from langchain_core.messages import AIMessage

    model = _mock_deepagents_chat_model(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "task",
                        "args": {
                            "description": "Return one concise result.",
                            "subagent_type": "general-purpose",
                        },
                        "id": "call-1",
                    }
                ],
            ),
            AIMessage(content="general-purpose result"),
            AIMessage(content="done"),
        ]
    )
    agent = create_deep_agent(
        **deepagents_integration_module.add_nemo_relay_integration(
            model=model,
            tools=[],
            name="main-agent",
        )
    )
    callback = deepagents_integration_module.NemoRelayDeepAgentsCallbackHandler()

    with nemo_relay.scope.scope("deepagents-request", nemo_relay.ScopeType.Agent):
        input_payload = {"messages": [{"role": "user", "content": "Delegate this task."}]}
        if use_async:
            result = asyncio.run(agent.ainvoke(input_payload, config={"callbacks": [callback]}))
        else:
            result = agent.invoke(input_payload, config={"callbacks": [callback]})

    nemo_relay.subscribers.flush()
    assert result["messages"][-1].content == "done"
    starts = [
        event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.scope_category == "start"
    ]
    main_agent = next(event for event in starts if event.name == "main-agent")
    general_purpose = next(event for event in starts if event.name == "general-purpose")
    model_starts = [event for event in starts if event.name == "mock-model"]
    assert general_purpose.parent_uuid == main_agent.uuid
    assert isinstance(general_purpose.metadata, dict)
    general_purpose_metadata = cast(dict[str, Any], general_purpose.metadata)
    assert general_purpose_metadata["deepagents_agent_role"] == "subagent"
    assert [event.parent_uuid for event in model_starts] == [main_agent.uuid, main_agent.uuid]


def test_e2e_agent_exports_openinference_output_contract(
    tmp_path: Path,
    deepagents_integration_module: types.ModuleType,
) -> None:
    from deepagents import create_deep_agent
    from deepagents.backends import LocalShellBackend
    from langchain_core.messages import AIMessage

    events: list[nemo_relay.Event] = []
    model = _mock_deepagents_chat_model(
        responses=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "name": "write_file",
                        "args": {"file_path": "/turtle", "content": "shell"},
                        "id": "call-1",
                    }
                ],
            ),
            AIMessage(content="created turtle"),
        ]
    )
    kwargs = deepagents_integration_module.add_nemo_relay_integration(
        model=model,
        tools=[],
        name="main-agent",
        backend=LocalShellBackend(root_dir=tmp_path, virtual_mode=True),
    )
    agent = create_deep_agent(**kwargs)

    with _OtelCollector() as collector:
        config = nemo_relay.OpenTelemetryConfig("openinference", collector.endpoint)
        config.service_name = "deepagents-test"
        subscriber = nemo_relay.OpenTelemetrySubscriber(config)
        subscriber_name = f"deepagents_openinference_{uuid4().hex}"
        event_recorder_name = f"deepagents_events_{uuid4().hex}"
        subscriber.register(subscriber_name)
        nemo_relay.subscribers.register(event_recorder_name, events.append)
        try:
            with nemo_relay.scope.scope("deepagents-request", nemo_relay.ScopeType.Agent):
                agent.invoke({"messages": [{"role": "user", "content": "Create a file named turtle."}]})

            nemo_relay.subscribers.flush()
            subscriber.force_flush()
            spans = collector.wait_for_spans()
        finally:
            nemo_relay.subscribers.deregister(event_recorder_name)
            subscriber.deregister(subscriber_name)
            subscriber.shutdown()

        llm_end_events = [
            event
            for event in events
            if isinstance(event, nemo_relay.ScopeEvent) and event.category == "llm" and event.scope_category == "end"
        ]
        assert len(llm_end_events) == 2
        assert all(event.annotated_response is not None for event in llm_end_events)
        first_response = llm_end_events[0].annotated_response
        final_response = llm_end_events[1].annotated_response
        assert first_response is not None
        assert final_response is not None
        assert first_response.tool_calls == [
            {
                "id": "call-1",
                "name": "write_file",
                "arguments": {"content": "shell", "file_path": "/turtle"},
            }
        ]
        assert final_response.response_text() == "created turtle"

        agent_spans = _span_attrs_by_kind(spans, "AGENT")
        llm_spans = _span_attrs_by_kind(spans, "LLM")
        tool_spans = _span_attrs_by_kind(spans, "TOOL")
        assert len(agent_spans) == 1
        assert len(llm_spans) == 2
        assert len(tool_spans) == 1

        first_llm_span = next(
            span for span in llm_spans if "llm.output_messages.0.message.tool_calls.0.tool_call.function.name" in span
        )
        final_llm_span = next(span for span in llm_spans if span.get("llm.output_messages.0.message.content"))
        tool_span = tool_spans[0]
        expected_tool_args = {"content": "shell", "file_path": "/turtle"}
        assert first_llm_span["llm.input_messages.0.message.role"] == "system"
        assert _has_input_message(first_llm_span, "user", "Create a file named turtle.")
        assert first_llm_span["llm.output_messages.0.message.role"] == "assistant"
        assert first_llm_span["llm.output_messages.0.message.tool_calls.0.tool_call.id"] == "call-1"
        assert first_llm_span["llm.output_messages.0.message.tool_calls.0.tool_call.function.name"] == "write_file"
        first_llm_args = json.loads(
            first_llm_span["llm.output_messages.0.message.tool_calls.0.tool_call.function.arguments"]
        )
        assert first_llm_args == expected_tool_args
        assert final_llm_span["llm.output_messages.0.message.content"] == "created turtle"
        assert json.loads(tool_span["tool.parameters"]) == expected_tool_args
        assert json.loads(tool_span["tool_call.function.arguments"]) == expected_tool_args
