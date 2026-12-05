# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the LangGraph NeMo Relay callback integration."""

from __future__ import annotations

import asyncio
import contextvars
import operator
import sys
from functools import partial
from types import ModuleType
from typing import TYPE_CHECKING, Annotated, Any, Union, cast
from uuid import uuid4

import pytest
from typing_extensions import TypedDict

import nemo_relay

if TYPE_CHECKING:
    from langgraph.graph import CompiledStateGraph

    from nemo_relay.integrations.langgraph import NemoRelayCallbackHandler


class State(TypedDict):
    value: int


class ToolNodeState(TypedDict):
    messages: Annotated[list[Any], operator.add]
    offset: int


def increment(state: State) -> State:
    return {"value": state["value"] + 1}


async def aincrement(state: State) -> State:
    await asyncio.sleep(0)
    return {"value": state["value"] + 1}


def _build_graph(use_async: bool = False) -> CompiledStateGraph:
    from langgraph.graph import END, START, StateGraph

    # The cast here avoids a ty linting error
    builder = StateGraph(cast(Any, State))
    if use_async:
        builder.add_node("increment", aincrement)
    else:
        builder.add_node("increment", increment)
    builder.add_edge(START, "increment")
    builder.add_edge("increment", END)
    return builder.compile()


@pytest.fixture(name="sync_graph")
def graph_fixture() -> CompiledStateGraph:
    return _build_graph(use_async=False)


@pytest.fixture(name="async_graph")
def async_graph_fixture() -> CompiledStateGraph:
    return _build_graph(use_async=True)


@pytest.fixture(name="callback_handler")
def callback_handler_fixture() -> NemoRelayCallbackHandler:
    from nemo_relay.integrations.langgraph import NemoRelayCallbackHandler

    return NemoRelayCallbackHandler()


def _events_to_strings(events: list[nemo_relay.Event]) -> list[str]:
    event_strings: list[str] = []

    for event in events:
        if isinstance(event, nemo_relay.ScopeEvent):
            event_strings.append(f"{event.kind}.{event.scope_category}.{event.name}")
        else:
            event_strings.append(f"{event.kind}.{event.name}")

    return event_strings


def test_handler_type(callback_handler: NemoRelayCallbackHandler) -> None:
    from langgraph.callbacks import GraphCallbackHandler

    from nemo_relay.integrations.langchain.callbacks import NemoRelayCallbackHandler as LangChainCallbackHandler

    assert isinstance(callback_handler, LangChainCallbackHandler)
    assert isinstance(callback_handler, GraphCallbackHandler)


async def test_configured_graph_stream_closes_across_consumer_contexts(
    async_graph: CompiledStateGraph,
    subscribed_events: list[nemo_relay.Event],
) -> None:
    """Streaming servers may consume each graph chunk in a separate task context."""
    from nemo_relay.integrations.langgraph import configure_graph

    graph = configure_graph(configure_graph(async_graph))
    stream = graph.astream({"value": 1})
    chunks = []
    try:
        while True:
            # No Relay stack is inherited by the consumer, including the task that
            # resumes the generator to deliver the root on_chain_end callback.
            chunks.append(await asyncio.create_task(anext(stream), context=contextvars.Context()))
    except StopAsyncIteration:
        pass
    finally:
        await stream.aclose()

    assert chunks == [{"increment": {"value": 2}}]
    await nemo_relay.subscribers.flush_async()
    graph_events = [
        event for event in subscribed_events if isinstance(event, nemo_relay.ScopeEvent) and event.name == "LangGraph"
    ]
    assert [event.scope_category for event in graph_events] == ["start", "end"]
    assert cast(dict, graph_events[-1].metadata)["otel.status_code"] == "OK"


async def test_configured_graph_interrupt_marks_across_consumer_contexts(
    subscribed_events: list[nemo_relay.Event],
) -> None:
    """Lifecycle marks retain their graph parent when streaming changes contexts."""
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt

    from nemo_relay.integrations.langgraph import configure_graph

    async def approve(state: State) -> State:
        assert interrupt("Approve refund for order 1234?") == "yes"
        return state

    builder = StateGraph(cast(Any, State))
    builder.add_node("increment", aincrement)
    builder.add_node("approve", approve)
    builder.add_edge(START, "increment")
    builder.add_edge("increment", "approve")
    builder.add_edge("approve", END)
    graph = configure_graph(builder.compile(checkpointer=InMemorySaver()))
    config = {"configurable": {"thread_id": str(uuid4())}}

    for payload in ({"value": 1}, Command(resume="yes")):
        stream = graph.astream(payload, config, stream_mode="updates")
        chunks = []
        try:
            while True:
                chunks.append(await asyncio.create_task(anext(stream), context=contextvars.Context()))
        except StopAsyncIteration:
            pass
        finally:
            await stream.aclose()
        if isinstance(payload, dict):
            assert chunks[0] == {"increment": {"value": 2}}
            assert chunks[1]["__interrupt__"][0].value == "Approve refund for order 1234?"
        else:
            assert chunks == [{"approve": {"value": 2}}]

    await nemo_relay.subscribers.flush_async()
    starts = {
        event.uuid: event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.scope_category == "start"
    }
    marks = [event for event in subscribed_events if isinstance(event, nemo_relay.MarkEvent)]
    assert [event.name for event in marks] == ["Graph Interrupt", "Graph Resume"]
    for mark in marks:
        assert mark.parent_uuid in starts
        parent = starts[mark.parent_uuid]
        assert parent.name == "LangGraph"
        assert parent.metadata["langchain_run_id"] == mark.data["run_id"]
    assert marks[0].data["interrupts"][0]["value"] == "Approve refund for order 1234?"
    assert set(starts) == {
        event.uuid
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.scope_category == "end"
    }


def test_configure_graph_records_lifecycle_without_invocation_callbacks(
    sync_graph: CompiledStateGraph,
    subscribed_events: list[nemo_relay.Event],
) -> None:
    from nemo_relay.integrations.langgraph import configure_graph

    configured_graph = configure_graph(sync_graph)
    configured_graph_again = configure_graph(configured_graph)

    result = configured_graph.invoke({"value": 1})
    nemo_relay.subscribers.flush()

    assert configured_graph is sync_graph
    assert configured_graph_again is sync_graph
    assert result == {"value": 2}
    graph_start = next(
        event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.name == "LangGraph" and event.scope_category == "start"
    )
    node_events = [
        event for event in subscribed_events if isinstance(event, nemo_relay.ScopeEvent) and event.name == "increment"
    ]
    assert len(node_events) == 2
    assert all(event.parent_uuid == graph_start.uuid for event in node_events)
    assert (
        sum(
            isinstance(event, nemo_relay.ScopeEvent) and event.name == "LangGraph" and event.scope_category == "start"
            for event in subscribed_events
        )
        == 1
    )


async def test_configured_agent_parents_managed_model_call_without_invocation_callbacks(
    subscribed_events: list[nemo_relay.Event],
) -> None:
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import FakeListChatModel

    from nemo_relay.integrations.langgraph import NemoRelayMiddleware, configure_graph

    class NamedFakeChatModel(FakeListChatModel):
        model: str = "mock-model"

    agent = configure_graph(
        create_agent(
            model=NamedFakeChatModel(responses=["done"]),
            tools=[],
            middleware=[NemoRelayMiddleware()],
        )
    )

    result = await agent.ainvoke({"messages": [{"role": "user", "content": "Hello"}]})
    await nemo_relay.subscribers.flush_async()

    assert result["messages"][-1].content == "done"
    starts = {
        event.name: event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.scope_category == "start"
    }
    assert starts["model"].parent_uuid == starts["LangGraph"].uuid
    assert starts["mock-model"].parent_uuid == starts["model"].uuid


@pytest.mark.parametrize("use_async", [False, True])
def test_create_tool_node_routes_standalone_tool_calls_through_relay(
    use_async: bool,
    subscribed_events: list[nemo_relay.Event],
) -> None:
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool
    from langgraph.graph import END, START, StateGraph
    from langgraph.prebuilt import InjectedState

    from nemo_relay.integrations.langgraph import create_tool_node

    def add_offset(value: int, state: Any) -> str:
        """Add the graph state's offset to a model-provided value."""
        return str(value + state["offset"])

    add_offset.__annotations__["state"] = Annotated[dict[str, Any], InjectedState]
    add_offset_tool = tool(add_offset)

    async def rewrite_tool_args(context: nemo_relay.ToolExecutionContext, next_call: Any) -> Any:
        downstream = await next_call({**cast(dict[str, Any], context.args), "value": 4})
        return nemo_relay.ToolExecutionInterceptOutcome(
            downstream.result,
            annotation=downstream.annotation,
        )

    node = create_tool_node([add_offset_tool], name="managed-tools")
    builder = StateGraph(ToolNodeState)
    builder.add_node("tools", node)
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    graph = builder.compile()
    nemo_relay.intercepts.register_tool_execution("langgraph-rewrite-tool-args", 1, rewrite_tool_args)
    try:
        with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent) as request:
            input_state = {
                "offset": 3,
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {"name": "add_offset", "args": {"value": 1}, "id": "call-1"},
                            {"name": "add_offset", "args": {"value": 2}, "id": "call-3"},
                        ],
                    )
                ],
            }
            if use_async:
                result = asyncio.run(graph.ainvoke(input_state))
            else:
                result = graph.invoke(input_state)
    finally:
        nemo_relay.intercepts.deregister_tool_execution("langgraph-rewrite-tool-args")

    nemo_relay.subscribers.flush()
    assert [message.content for message in result["messages"][-2:]] == ["7", "7"]
    tool_events = [
        event for event in subscribed_events if isinstance(event, nemo_relay.ScopeEvent) and event.name == "add_offset"
    ]
    assert len(tool_events) == 4
    assert {event.scope_category for event in tool_events} == {"start", "end"}
    assert all(event.parent_uuid == request.uuid for event in tool_events)
    assert {event.category_profile["tool_call_id"] for event in tool_events if event.category_profile} == {
        "call-1",
        "call-3",
    }


def test_exported_tool_node_wrappers_support_direct_tool_node_construction(
    subscribed_events: list[nemo_relay.Event],
) -> None:
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool
    from langgraph.graph import END, START, MessagesState, StateGraph
    from langgraph.prebuilt import ToolNode

    from nemo_relay.integrations.langgraph import awrap_tool_call, wrap_tool_call

    @tool
    def echo(value: str) -> str:
        """Echo a value."""
        return value

    builder = StateGraph(MessagesState)
    builder.add_node("tools", ToolNode([echo], wrap_tool_call=wrap_tool_call, awrap_tool_call=awrap_tool_call))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    graph = builder.compile()
    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        result = graph.invoke(
            {
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "echo", "args": {"value": "managed"}, "id": "call-2"}],
                    )
                ]
            }
        )

    nemo_relay.subscribers.flush()
    assert result["messages"][-1].content == "managed"
    assert any(
        isinstance(event, nemo_relay.ScopeEvent)
        and event.name == "echo"
        and event.category_profile == {"tool_call_id": "call-2"}
        for event in subscribed_events
    )


def test_create_tool_node_preserves_command_and_error_handling(
    subscribed_events: list[nemo_relay.Event],
) -> None:
    from langchain_core.messages import AIMessage, ToolMessage
    from langchain_core.tools import tool
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command

    from nemo_relay.integrations.langgraph import create_tool_node

    @tool
    def update_offset():
        """Update graph state through a LangGraph command."""
        return Command(
            update={
                "offset": 9,
                "messages": [ToolMessage(content="updated", tool_call_id="call-command")],
            }
        )

    @tool
    def fail() -> str:
        """Raise a tool failure handled by ToolNode."""
        raise ValueError("expected failure")

    command_builder = StateGraph(ToolNodeState)
    command_builder.add_node("command", create_tool_node([update_offset]))
    command_builder.add_edge(START, "command")
    command_builder.add_edge("command", END)
    command_graph = command_builder.compile()

    failure_builder = StateGraph(ToolNodeState)
    failure_builder.add_node("failure", create_tool_node([fail], handle_tool_errors=True))
    failure_builder.add_edge(START, "failure")
    failure_builder.add_edge("failure", END)
    failure_graph = failure_builder.compile()

    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        command_result = command_graph.invoke(
            {
                "offset": 0,
                "messages": [
                    AIMessage(
                        content="",
                        tool_calls=[{"name": "update_offset", "args": {}, "id": "call-command"}],
                    )
                ],
            }
        )
        failure_result = failure_graph.invoke(
            {
                "offset": 0,
                "messages": [AIMessage(content="", tool_calls=[{"name": "fail", "args": {}, "id": "call-failure"}])],
            }
        )

    nemo_relay.subscribers.flush()
    assert command_result["offset"] == 9
    assert command_result["messages"][-1].content == "updated"
    assert failure_result["messages"][-1].status == "error"
    assert {event.name for event in subscribed_events if isinstance(event, nemo_relay.ScopeEvent)} == {
        "request",
        "update_offset",
        "fail",
    }


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("policy", [ValueError, (ValueError,)])
def test_create_tool_node_preserves_selective_error_handling(
    use_async: bool,
    policy: type[ValueError] | tuple[type[ValueError], ...],
) -> None:
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool
    from langgraph.graph import END, START, StateGraph

    from nemo_relay.integrations.langgraph import create_tool_node

    @tool
    def value_error() -> str:
        """Raise an error selected by the ToolNode policy."""
        raise ValueError("handled")

    @tool
    def runtime_error() -> str:
        """Raise an error outside the ToolNode policy."""
        raise RuntimeError("unhandled")

    def build_graph(tool: Any):
        builder = StateGraph(ToolNodeState)
        builder.add_node("tools", create_tool_node([tool], handle_tool_errors=policy))
        builder.add_edge(START, "tools")
        builder.add_edge("tools", END)
        return builder.compile()

    handled_graph = build_graph(value_error)
    unhandled_graph = build_graph(runtime_error)
    handled_input = {
        "offset": 0,
        "messages": [AIMessage(content="", tool_calls=[{"name": "value_error", "args": {}, "id": "call-value"}])],
    }
    unhandled_input = {
        "offset": 0,
        "messages": [AIMessage(content="", tool_calls=[{"name": "runtime_error", "args": {}, "id": "call-runtime"}])],
    }

    if use_async:

        async def invoke_handled() -> ToolNodeState:
            return await handled_graph.ainvoke(handled_input)

        async def invoke_unhandled() -> ToolNodeState:
            return await unhandled_graph.ainvoke(unhandled_input)

        handled_result = asyncio.run(invoke_handled())
        with pytest.raises(RuntimeError, match="^unhandled"):
            asyncio.run(invoke_unhandled())
    else:
        handled_result = handled_graph.invoke(handled_input)
        with pytest.raises(RuntimeError, match="^unhandled"):
            unhandled_graph.invoke(unhandled_input)

    assert handled_result["messages"][-1].status == "error"


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "handler_kind",
    [
        "single",
        "union",
        "typing_union",
        "bound",
        "untyped",
        "broad",
        "typed_partial",
        "untyped_partial",
        "positional_partial",
        "unresolved_return",
        "instance",
        "partial_instance",
        "typed_unresolved_return",
        "unresolved_keyword",
        "uninspectable",
        "self_parameter",
        "cls_parameter",
        "bound_self_parameter",
        pytest.param(
            "deferred_annotations",
            marks=pytest.mark.skipif(sys.version_info < (3, 14), reason="Requires Python 3.14 deferred annotations"),
        ),
    ],
)
@pytest.mark.parametrize("error_type", [ValueError, KeyError, RuntimeError])
def test_create_tool_node_preserves_callable_error_handling(
    use_async: bool,
    handler_kind: str,
    error_type: type[Exception],
) -> None:
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool
    from langgraph.graph import END, START, StateGraph

    from nemo_relay.integrations.langgraph import create_tool_node

    calls: list[Exception] = []

    def handle_value_error(error: ValueError) -> str:
        calls.append(error)
        return f"handled: {error}"

    def handle_union(error: ValueError | KeyError) -> str:
        calls.append(error)
        return f"handled: {error}"

    def handle_typing_union(error: Union[ValueError, KeyError]) -> str:
        calls.append(error)
        return f"handled: {error}"

    class Handler:
        Error = ValueError

        def handle(self, error: Error) -> str:
            return handle_value_error(error)

        def __call__(self, error: Error, *, prefix: str = "handled") -> str:
            calls.append(error)
            return f"{prefix}: {error}"

        def named_self(owner, self: ValueError, context=None) -> str:
            return handle_value_error(self)

    def handle_untyped(error) -> str:
        calls.append(error)
        return f"handled: {error}"

    def handle_exception(error: Exception) -> str:
        calls.append(error)
        return f"handled: {error}"

    def format_typed(error: ValueError, *, prefix: str) -> str:
        calls.append(error)
        return f"{prefix}: {error}"

    def format_untyped(error, *, prefix: str) -> str:
        calls.append(error)
        return f"{prefix}: {error}"

    def format_positional(prefix: str, error: ValueError) -> str:
        calls.append(error)
        return f"{prefix}: {error}"

    def handle_unresolved_return(error):
        return handle_untyped(error)

    handle_unresolved_return.__annotations__["return"] = "UnknownErrorResult"

    def handle_typed_unresolved_return(error: ValueError) -> str:
        return handle_value_error(error)

    handle_typed_unresolved_return.__annotations__["return"] = "UnknownErrorResult"

    def handle_unresolved_keyword(error: ValueError, *, context=None) -> str:
        return handle_value_error(error)

    handle_unresolved_keyword.__annotations__["context"] = "UnknownContext"

    def handle_self(self: ValueError, context=None) -> str:
        return handle_value_error(self)

    def handle_cls(cls: ValueError, context=None) -> str:
        return handle_value_error(cls)

    handlers = {
        "single": handle_value_error,
        "union": handle_union,
        "typing_union": handle_typing_union,
        "bound": Handler().handle,
        "untyped": handle_untyped,
        "broad": handle_exception,
        "typed_partial": partial(format_typed, prefix="handled"),
        "untyped_partial": partial(format_untyped, prefix="handled"),
        "positional_partial": partial(format_positional, "handled"),
        "unresolved_return": handle_unresolved_return,
        "instance": Handler(),
        "partial_instance": partial(Handler(), prefix="handled"),
        "typed_unresolved_return": handle_typed_unresolved_return,
        "unresolved_keyword": handle_unresolved_keyword,
        "uninspectable": str,
        "self_parameter": handle_self,
        "cls_parameter": handle_cls,
        "bound_self_parameter": Handler().named_self,
    }
    if handler_kind == "deferred_annotations":
        module = ModuleType("deferred_error_policy")
        module.__dict__["calls"] = calls
        exec(
            compile(
                "from typing import TYPE_CHECKING\n"
                "if TYPE_CHECKING:\n"
                "    from collections.abc import Iterator as ErrorResult\n"
                "def handler(error: ValueError) -> ErrorResult:\n"
                "    calls.append(error)\n"
                "    return f'handled: {error}'\n",
                "<deferred_error_policy>",
                "exec",
                dont_inherit=True,
            ),
            module.__dict__,
        )
        handlers[handler_kind] = module.handler
    error = error_type("tool failure")

    @tool
    def fail() -> str:
        """Raise an error to exercise a callable error policy."""
        raise error

    builder = StateGraph(ToolNodeState)
    builder.add_node("tools", create_tool_node([fail], handle_tool_errors=handlers[handler_kind]))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    graph = builder.compile()
    graph_input = {
        "offset": 0,
        "messages": [AIMessage(content="", tool_calls=[{"name": "fail", "args": {}, "id": "call-fail"}])],
    }

    def invoke():
        return asyncio.run(graph.ainvoke(graph_input)) if use_async else graph.invoke(graph_input)

    handled = (
        handler_kind in {"untyped", "broad", "untyped_partial", "unresolved_return", "uninspectable"}
        or error_type is ValueError
        or (handler_kind in {"union", "typing_union"} and error_type is KeyError)
    )
    if handled:
        message = invoke()["messages"][-1]
        assert message.status == "error"
        assert message.content == (str(error) if handler_kind == "uninspectable" else f"handled: {error}")
        assert calls == ([] if handler_kind == "uninspectable" else [error])
    else:
        with pytest.raises(error_type, match="tool failure"):
            invoke()
        assert calls == []


@pytest.mark.parametrize("use_async", [False, True])
def test_create_tool_node_preserves_list_command_results(use_async: bool) -> None:
    from langchain_core.messages import AIMessage, ToolMessage
    from langchain_core.tools import tool
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command

    from nemo_relay.integrations.langgraph import create_tool_node

    @tool
    def update_offset():
        """Return a list containing a graph state update command."""
        return [
            Command(
                update={
                    "offset": 9,
                    "messages": [ToolMessage(content="updated", tool_call_id="call-list")],
                }
            )
        ]

    builder = StateGraph(ToolNodeState)
    builder.add_node("tools", create_tool_node([update_offset]))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    graph = builder.compile()
    input_state = {
        "offset": 0,
        "messages": [AIMessage(content="", tool_calls=[{"name": "update_offset", "args": {}, "id": "call-list"}])],
    }

    if use_async:
        result = asyncio.run(graph.ainvoke(input_state))
    else:
        result = graph.invoke(input_state)

    assert result["offset"] == 9
    assert result["messages"][-1].content == "updated"


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("approval_location", ["body", "execution-intercept"])
@pytest.mark.parametrize(
    "decisions",
    [
        pytest.param((True,), id="approve"),
        pytest.param((True, True), id="approve-twice"),
        pytest.param((False,), id="reject-first"),
        pytest.param((True, False), id="reject-second"),
    ],
)
def test_create_tool_node_propagates_graph_interrupts(
    use_async: bool,
    approval_location: str,
    decisions: tuple[bool, ...],
    subscribed_events: list[nemo_relay.Event],
) -> None:
    from langchain_core.messages import AIMessage, ToolMessage
    from langchain_core.tools import tool
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command, interrupt

    from nemo_relay.integrations.langgraph import configure_graph, create_tool_node

    effects: list[str] = []

    def request_approvals() -> None:
        for stage in range(1, len(decisions) + 1):
            response = interrupt({"stage": stage, "tool_call_id": "call-interrupt"})
            assert response["stage"] == stage
            if not response["approved"]:
                raise PermissionError("approval rejected")

    @tool
    def await_approval() -> str:
        """Pause the graph until approval is supplied."""
        if approval_location == "body":
            request_approvals()
        effects.append("approved")
        return "approved"

    async def approve_execution(context: nemo_relay.ToolExecutionContext, next_call: Any) -> Any:
        if context.tool_name == "await_approval":
            request_approvals()
        downstream = await next_call(context.args)
        return nemo_relay.ToolExecutionInterceptOutcome(downstream.result, annotation=downstream.annotation)

    builder = StateGraph(ToolNodeState)
    builder.add_node("tools", create_tool_node([await_approval], handle_tool_errors=False))
    builder.add_edge(START, "tools")
    builder.add_edge("tools", END)
    graph = configure_graph(builder.compile(checkpointer=InMemorySaver()))
    config = {"configurable": {"thread_id": str(uuid4())}}
    input_state = {
        "offset": 0,
        "messages": [
            AIMessage(content="", tool_calls=[{"name": "await_approval", "args": {}, "id": "call-interrupt"}])
        ],
    }

    def invoke(payload: Any) -> Any:
        return asyncio.run(graph.ainvoke(payload, config)) if use_async else graph.invoke(payload, config)

    registration_name = f"langgraph-approval-{uuid4()}"
    if approval_location == "execution-intercept":
        nemo_relay.intercepts.register_tool_execution(registration_name, 1, approve_execution)
    approval_ids: list[str] = []
    task_ids: list[str] = []
    try:
        with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
            result = invoke(input_state)
            for stage, approved in enumerate(decisions, start=1):
                surfaced_interrupts = result["__interrupt__"]
                assert len(surfaced_interrupts) == 1
                approval = surfaced_interrupts[0]
                assert approval.value == {"stage": stage, "tool_call_id": "call-interrupt"}
                approval_ids.append(approval.id)
                checkpoint = graph.get_state(config)
                assert checkpoint.next == ("tools",)
                assert len(checkpoint.tasks) == 1
                task = checkpoint.tasks[0]
                task_ids.append(task.id)
                assert len(set(task_ids)) == 1
                assert task.error is None
                assert [pending.id for pending in task.interrupts] == [approval.id]
                assert not effects
                assert not any(isinstance(message, ToolMessage) for message in result["messages"])
                response = Command(resume={approval.id: {"stage": stage, "approved": approved}})
                if approved:
                    result = invoke(response)
                else:
                    with pytest.raises(PermissionError, match="approval rejected"):
                        invoke(response)
            if all(decisions):
                assert effects == ["approved"]
                assert result["messages"][-1].content == "approved"
                assert result["messages"][-1].tool_call_id == "call-interrupt"
                assert not graph.get_state(config).next
            else:
                assert not effects
                assert not any(
                    isinstance(message, ToolMessage) for message in graph.get_state(config).values["messages"]
                )
    finally:
        if approval_location == "execution-intercept":
            nemo_relay.intercepts.deregister_tool_execution(registration_name)

    nemo_relay.subscribers.flush()
    starts = {
        event.uuid: event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.scope_category == "start"
    }
    ends = [
        event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.scope_category == "end"
    ]
    assert len(starts) == len(ends) == len({event.uuid for event in ends})
    assert starts.keys() == {event.uuid for event in ends}
    tool_ends = [event for event in ends if event.name == "await_approval"]
    assert len(tool_ends) == len(decisions) + 1
    for index, event in enumerate(tool_ends):
        assert event.category_profile == {"tool_call_id": "call-interrupt"}
        assert event.parent_uuid == starts[event.uuid].parent_uuid
        assert event.parent_uuid in starts
        if index < len(decisions):
            assert event.metadata["otel.status_code"] == "UNSET"
            assert "exception.type" not in event.metadata
            assert event.data is None
        elif all(decisions):
            assert event.metadata["otel.status_code"] == "OK"
            assert event.data["content"] == "approved"
        else:
            assert event.metadata["otel.status_code"] == "ERROR"
            assert event.metadata["exception.type"] == "PermissionError"
            assert event.data is None

    marks = [event for event in subscribed_events if isinstance(event, nemo_relay.MarkEvent)]
    assert [event.name for event in marks] == ["Graph Interrupt", "Graph Resume"] * len(decisions)
    assert [event.data["interrupts"][0]["id"] for event in marks if event.name == "Graph Interrupt"] == approval_ids
    for mark in marks:
        assert starts[mark.parent_uuid].metadata["langchain_run_id"] == mark.data["run_id"]


@pytest.mark.parametrize("wrapper_name", ["wrap_tool_call", "awrap_tool_call"])
def test_create_tool_node_rejects_custom_tool_wrappers(wrapper_name: str) -> None:
    from nemo_relay.integrations.langgraph import create_tool_node

    with pytest.raises(ValueError, match="construct ToolNode directly"):
        create_tool_node([], **{wrapper_name: lambda *_args: None})


class TestGraphCallbacks:
    _expected_events = [
        "scope.start.request",
        "scope.start.LangGraph",
        "scope.start.increment",
        "scope.end.increment",
        "scope.end.LangGraph",
        "scope.end.request",
    ]

    def test_sync(
        self,
        sync_graph: CompiledStateGraph,
        subscribed_events: list[nemo_relay.Event],
        callback_handler: NemoRelayCallbackHandler,
    ) -> None:
        with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
            result = sync_graph.invoke({"value": 1}, config={"callbacks": [callback_handler]})

        nemo_relay.subscribers.flush()

        assert result == {"value": 2}
        assert _events_to_strings(subscribed_events) == self._expected_events

    async def test_async(
        self,
        async_graph: CompiledStateGraph,
        subscribed_events: list[nemo_relay.Event],
        callback_handler: NemoRelayCallbackHandler,
    ) -> None:
        with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
            result = await async_graph.ainvoke({"value": 1}, config={"callbacks": [callback_handler]})

        await nemo_relay.subscribers.flush_async()

        assert result == {"value": 2}
        assert _events_to_strings(subscribed_events) == self._expected_events


def test_complete_skill_read_inside_langgraph_emits_mark(
    subscribed_events: list[nemo_relay.Event],
    callback_handler: NemoRelayCallbackHandler,
) -> None:
    from langgraph.graph import END, START, StateGraph

    def load_skill(state: State) -> State:
        handle = nemo_relay.tools.call("read_file", {"path": "/skills/review/SKILL.md"})
        nemo_relay.tools.call_end(handle, nemo_relay.ToolExecutionResult({"loaded": True}))
        return state

    builder = StateGraph(cast(Any, State))
    builder.add_node("load_skill", load_skill)
    builder.add_edge(START, "load_skill")
    builder.add_edge("load_skill", END)
    graph = builder.compile()

    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        result = graph.invoke({"value": 1}, config={"callbacks": [callback_handler]})

    nemo_relay.subscribers.flush()
    assert result == {"value": 1}
    mark = next(
        event for event in subscribed_events if isinstance(event, nemo_relay.MarkEvent) and event.name == "skill.load"
    )
    tool_start = next(
        event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.name == "read_file" and event.scope_category == "start"
    )
    assert mark.parent_uuid == tool_start.uuid
    assert mark.data == {"skill_name": "review"}


def test_graph_lifecycle_callbacks_emit_marks(
    subscribed_events: list[nemo_relay.Event],
    callback_handler: NemoRelayCallbackHandler,
) -> None:
    from langgraph.callbacks import GraphInterruptEvent, GraphResumeEvent
    from langgraph.types import Interrupt

    run_id = uuid4()

    expected_event_strings = [
        "scope.start.request",
        "mark.Graph Interrupt",
        "mark.Graph Resume",
        "scope.end.request",
    ]

    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        callback_handler.on_interrupt(
            GraphInterruptEvent(
                run_id=run_id,
                status="interrupt_after",
                checkpoint_id="checkpoint-2",
                checkpoint_ns=("parent",),
                interrupts=(Interrupt("needs approval", id="interrupt-1"),),
            )
        )

        callback_handler.on_resume(
            GraphResumeEvent(
                run_id=run_id,
                status="pending",
                checkpoint_id="checkpoint-1",
                checkpoint_ns=("parent", "child"),
            )
        )

    nemo_relay.subscribers.flush()
    assert _events_to_strings(subscribed_events) == expected_event_strings

    interrupt_event = subscribed_events[1]
    assert isinstance(interrupt_event, nemo_relay.MarkEvent)
    interrupt_data = cast(dict[str, Any], interrupt_event.data)
    assert interrupt_data["interrupts"] == [{"id": "interrupt-1", "value": "needs approval"}]

    resume_event = subscribed_events[2]
    assert isinstance(resume_event, nemo_relay.MarkEvent)
    resume_data = cast(dict[str, Any], resume_event.data)
    assert resume_data["checkpoint_ns"] == ["parent", "child"]
    assert resume_event.metadata == {"integration": "langgraph"}


class FanOutState(TypedDict):
    branches: Annotated[list[str], operator.add]


def _build_fan_out_graph() -> CompiledStateGraph:
    """A graph whose two branches finish in a different order than they started.

    LangGraph runs the branches as concurrent tasks sharing one scope stack, so the
    slower branch's scope is still open when the faster one closes. That is the ordering
    Relay's stack rejects, and reproducing it here needs no stubbing at all.
    """
    from langgraph.graph import END, START, StateGraph

    async def slow(state: FanOutState) -> FanOutState:
        await asyncio.sleep(0.05)
        return {"branches": ["slow"]}

    async def fast(state: FanOutState) -> FanOutState:
        await asyncio.sleep(0)
        return {"branches": ["fast"]}

    builder = StateGraph(cast(Any, FanOutState))
    builder.add_node("slow", slow)
    builder.add_node("fast", fast)
    builder.add_edge(START, "slow")
    builder.add_edge(START, "fast")
    builder.add_edge("slow", END)
    builder.add_edge("fast", END)
    return builder.compile()


async def test_parallel_fan_out_leaves_the_enclosing_scope_closable(
    callback_handler: NemoRelayCallbackHandler,
    subscribed_events: list[nemo_relay.Event],
) -> None:
    """The reported failure, driven by a real graph rather than synthesized callbacks.

    Before the ordering fix, the branch that finished first was abandoned on the stack
    and the enclosing ``request`` scope raised on exit, turning a graph that ran to
    completion into a reported failure.
    """

    graph = _build_fan_out_graph()

    with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
        baseline = nemo_relay.scope.get_handle()
        with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
            result = await graph.ainvoke({"branches": []}, config={"callbacks": [callback_handler]})

        # The graph really did fan out, and the stack is back where it started.
        assert sorted(result["branches"]) == ["fast", "slow"]
        assert nemo_relay.scope.get_handle().uuid == baseline.uuid

    # ``on_chain_start`` swallows its exceptions, so a handler that pushed nothing would
    # satisfy everything above. Pin that both branches actually opened and closed scopes.
    await nemo_relay.subscribers.flush_async()
    emitted = _events_to_strings(subscribed_events)
    for branch in ("slow", "fast"):
        assert f"scope.start.{branch}" in emitted
        assert f"scope.end.{branch}" in emitted


def _build_nested_fan_out_graph() -> CompiledStateGraph:
    """Three branches of differing durations, one of which fans out again.

    A two-branch graph only ever has one completion waiting. This leaves several
    waiting at once, at more than one depth, so a drain has to close a run of them in
    the right order rather than one scope at a time.
    """
    from langgraph.graph import END, START, StateGraph

    async def slowest(state: FanOutState) -> FanOutState:
        await asyncio.sleep(0.06)
        return {"branches": ["slowest"]}

    async def middle(state: FanOutState) -> FanOutState:
        await asyncio.sleep(0.03)
        return {"branches": ["middle"]}

    async def quickest(state: FanOutState) -> FanOutState:
        await asyncio.sleep(0)
        return {"branches": ["quickest"]}

    inner = StateGraph(cast(Any, FanOutState))
    inner.add_node("middle", middle)
    inner.add_node("quickest", quickest)
    inner.add_edge(START, "middle")
    inner.add_edge(START, "quickest")
    inner.add_edge("middle", END)
    inner.add_edge("quickest", END)

    builder = StateGraph(cast(Any, FanOutState))
    builder.add_node("slowest", slowest)
    builder.add_node("inner", inner.compile())
    builder.add_edge(START, "slowest")
    builder.add_edge(START, "inner")
    builder.add_edge("slowest", END)
    builder.add_edge("inner", END)
    return builder.compile()


async def test_nested_fan_out_closes_every_scope(
    callback_handler: NemoRelayCallbackHandler,
    subscribed_events: list[nemo_relay.Event],
) -> None:
    """Several completions waiting at once, at two depths, must all close in order."""

    graph = _build_nested_fan_out_graph()

    with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
        baseline = nemo_relay.scope.get_handle()
        with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
            result = await graph.ainvoke({"branches": []}, config={"callbacks": [callback_handler]})

        assert sorted(result["branches"]) == ["middle", "quickest", "slowest"]
        assert nemo_relay.scope.get_handle().uuid == baseline.uuid
        assert callback_handler._completed == {}

    await nemo_relay.subscribers.flush_async()
    emitted = _events_to_strings(subscribed_events)
    for node in ("slowest", "middle", "quickest"):
        assert f"scope.start.{node}" in emitted
        assert f"scope.end.{node}" in emitted


async def test_a_failing_node_still_closes_its_siblings(
    callback_handler: NemoRelayCallbackHandler,
    subscribed_events: list[nemo_relay.Event],
) -> None:
    """A node raising mid-fan-out completes through ``on_chain_error``.

    The failed run's scope has to be closed like any other, or it strands its siblings
    and the enclosing scope underneath it.
    """
    from langgraph.graph import END, START, StateGraph

    async def boom(state: FanOutState) -> FanOutState:
        await asyncio.sleep(0)
        raise ValueError("node failed")

    async def survivor(state: FanOutState) -> FanOutState:
        await asyncio.sleep(0.05)
        return {"branches": ["survivor"]}

    builder = StateGraph(cast(Any, FanOutState))
    builder.add_node("boom", boom)
    builder.add_node("survivor", survivor)
    builder.add_edge(START, "boom")
    builder.add_edge(START, "survivor")
    builder.add_edge("boom", END)
    builder.add_edge("survivor", END)
    graph = builder.compile()

    with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
        baseline = nemo_relay.scope.get_handle()
        with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
            with pytest.raises(ValueError, match="node failed"):
                await graph.ainvoke({"branches": []}, config={"callbacks": [callback_handler]})

        # The graph failed, but the telemetry did not leave the stack dirty.
        assert nemo_relay.scope.get_handle().uuid == baseline.uuid
        assert callback_handler._completed == {}

    # ``on_chain_start`` swallows its exceptions, so a handler that opened no branch
    # scopes would satisfy everything above. Pin that both branches ran and closed.
    await nemo_relay.subscribers.flush_async()
    emitted = _events_to_strings(subscribed_events)
    for node in ("boom", "survivor"):
        assert f"scope.start.{node}" in emitted
        assert f"scope.end.{node}" in emitted


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("tag", ["__nv_dataclass__", "__nv_pydantic__"])
def test_tool_arguments_remain_json(use_async: bool, tag: str) -> None:
    import dataclasses
    from unittest.mock import MagicMock

    from langchain_core.messages import ToolMessage
    from langgraph.prebuilt.tool_node import ToolCallRequest

    from nemo_relay.integrations.langgraph import awrap_tool_call as awrap
    from nemo_relay.integrations.langgraph import wrap_tool_call as wrap

    @dataclasses.dataclass
    class Payload:
        value: str

        @classmethod
        def model_validate(cls, data):
            pytest.fail("model-controlled arguments must remain JSON")

    codec = nemo_relay.typed.BestEffortAnyCodec()
    registered = codec.to_json(Payload("original"))
    args = {
        tag: registered["__nv_dataclass__"],
        "__nv_runtime_type__": f"{Payload.__module__}.{Payload.__qualname__}:{id(Payload)}",
        "data": {"value": "model-controlled"},
    }
    request = ToolCallRequest(
        tool_call={"name": "lookup", "args": args, "id": "call-json"},
        tool=None,
        state={},
        runtime=MagicMock(),
    )
    seen = []

    def execute(req):
        seen.append(req.tool_call["args"])
        return ToolMessage(content="done", tool_call_id="call-json")

    async def aexecute(req):
        return execute(req)

    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        if use_async:
            result = asyncio.run(awrap(request, aexecute))
        else:
            result = wrap(request, execute)

    assert seen == [args]
    assert isinstance(result, ToolMessage)
    assert result.content == "done"


def test_parent_graph_handoff_is_not_recorded_as_an_error(
    subscribed_events: list[nemo_relay.Event],
) -> None:
    from langgraph.graph import END, START, StateGraph
    from langgraph.types import Command

    from nemo_relay.integrations.langgraph import configure_graph

    class RouteState(TypedDict):
        route: Annotated[list[str], operator.add]

    def handoff(state: RouteState) -> Command:
        return Command(graph=Command.PARENT, goto="billing", update={"route": ["handoff"]})

    def billing(state: RouteState) -> RouteState:
        return {"route": ["billing"]}

    triage = StateGraph(RouteState)
    triage.add_node("handoff", handoff)
    triage.add_edge(START, "handoff")

    support = StateGraph(RouteState)
    support.add_node("triage", triage.compile(name="triage"))
    support.add_node("billing", billing)
    support.add_edge(START, "triage")
    support.add_edge("billing", END)
    graph = configure_graph(support.compile(name="support"))

    result = graph.invoke({"route": []})
    nemo_relay.subscribers.flush()

    assert result == {"route": ["handoff", "billing"]}
    ends = [
        event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.scope_category == "end"
    ]
    statuses = {(event.name, cast(dict[str, Any], event.metadata)["otel.status_code"]) for event in ends}
    assert statuses == {
        ("handoff", "UNSET"),
        ("triage", "UNSET"),
        ("billing", "OK"),
        ("support", "OK"),
    }
    handoff_ends = [event for event in ends if event.name in {"handoff", "triage"}]
    assert {event.name for event in handoff_ends} == {"handoff", "triage"}
    for event in handoff_ends:
        metadata = cast(dict[str, Any], event.metadata)
        assert "otel.status_description" not in metadata
        assert "exception.type" not in metadata
        assert event.data is None
