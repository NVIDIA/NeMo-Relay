# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for per-request scope stack isolation via ContextVar."""

import asyncio
import contextvars
import json
import uuid
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
from async_helpers import resolve_async_result

import nemo_relay
from nemo_relay._native import capture_thread_scope_stack, restore_thread_scope_stack


@pytest.fixture
def restore_native_scope_stack():
    """Restore the test thread's native scope binding after each test."""
    binding = capture_thread_scope_stack()
    try:
        yield
    finally:
        restore_thread_scope_stack(binding)


def test_create_scope_stack_returns_scope_stack() -> None:
    """create_scope_stack returns a ScopeStack instance."""
    stack = nemo_relay.create_scope_stack()
    assert isinstance(stack, nemo_relay.ScopeStack)
    assert repr(stack) == "<ScopeStack>"


def _fork_scope_stack_entries() -> list[tuple[str, nemo_relay.ScopeType]]:
    snapshot = nemo_relay.current_scope_stack_snapshot()
    assert snapshot is not None
    return [(entry.scope_id, entry.scope_type) for entry in snapshot.scopes]


def test_fork_scope_stack_rejects_an_inactive_thread() -> None:
    def inspect_worker() -> None:
        assert not nemo_relay.scope_stack_active()
        with pytest.raises(RuntimeError, match="without an active Relay context"):
            nemo_relay.fork_scope_stack()
        assert not nemo_relay.scope_stack_active()

    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(inspect_worker).result(timeout=5)


@pytest.mark.parametrize("use_async", [False, True])
async def test_publication_callbacks_keep_lexical_parents_and_explicit_fork_context(
    use_async: bool, restore_native_scope_stack, subscribed_events
) -> None:
    with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
        with nemo_relay.scope.scope("publication-parent", nemo_relay.ScopeType.Agent) as parent:
            original = _fork_scope_stack_entries()

            def callback(arguments):
                with nemo_relay.scope.scope("publication-child", nemo_relay.ScopeType.Agent):
                    nemo_relay.scope.event("publication-child-mark")
                with nemo_relay.use_scope_stack(nemo_relay.fork_scope_stack()):
                    nemo_relay.scope.event("publication-explicit-fork")
                return nemo_relay.ToolExecutionResult(arguments)

            async def asynchronous_callback(arguments):
                await asyncio.sleep(0)
                return callback(arguments)

            await nemo_relay.tools.execute(
                "publication-parent-tool", {}, asynchronous_callback if use_async else callback
            )
            assert _fork_scope_stack_entries() == original
        await nemo_relay.subscribers.flush_async()

    starts = {
        event.name: event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.scope_category == "start"
    }
    marks = {event.name: event for event in subscribed_events if isinstance(event, nemo_relay.MarkEvent)}
    child = starts["publication-child"]
    tool = starts["publication-parent-tool"]
    assert child.parent_uuid == parent.uuid
    assert marks["publication-child-mark"].parent_uuid == child.uuid
    assert marks["publication-explicit-fork"].parent_uuid == tool.uuid


async def test_fork_scope_stack_retains_ancestry_without_duplicate_lifecycles(
    restore_native_scope_stack, subscribed_events
) -> None:
    with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
        with nemo_relay.scope.scope("fork-lifecycle-agent", nemo_relay.ScopeType.Agent):
            with nemo_relay.scope.scope("fork-lifecycle-function", nemo_relay.ScopeType.Function):
                original = _fork_scope_stack_entries()
                copied = nemo_relay.fork_scope_stack()
                assert _fork_scope_stack_entries() == original
                failure = ValueError("fork callback failed")
                with pytest.raises(ValueError) as observed:
                    with nemo_relay.use_scope_stack(copied):
                        assert _fork_scope_stack_entries() == original
                        raise failure
                assert observed.value is failure
                assert _fork_scope_stack_entries() == original
    await nemo_relay.subscribers.flush_async()
    for name in ("fork-lifecycle-agent", "fork-lifecycle-function"):
        assert [event.scope_category for event in subscribed_events if event.name == name] == ["start", "end"]


async def test_fork_scope_stack_isolates_registration_membership_and_shares_callback_state(
    restore_native_scope_stack,
) -> None:
    with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
        with nemo_relay.scope.scope("fork-registrations", nemo_relay.ScopeType.Agent) as agent:
            invocations = 0

            def inherited(_name, arguments):
                nonlocal invocations
                invocations += 1
                return {**arguments, "invocation": invocations}

            nemo_relay.scope_local.register_tool_request(agent, "inherited", 0, False, inherited)
            first = nemo_relay.fork_scope_stack()
            second = nemo_relay.fork_scope_stack()
            nemo_relay.scope_local.register_tool_request(
                agent, "parent-only", 1, False, lambda _name, arguments: {**arguments, "parent": True}
            )
            assert await resolve_async_result(nemo_relay.tools.request_intercepts("request", {})) == {
                "invocation": 1,
                "parent": True,
            }
            with nemo_relay.use_scope_stack(first):
                assert nemo_relay.scope_local.deregister_tool_request(agent, "inherited")
                assert await resolve_async_result(nemo_relay.tools.request_intercepts("request", {})) == {}
            with nemo_relay.use_scope_stack(second):
                assert await resolve_async_result(nemo_relay.tools.request_intercepts("request", {})) == {
                    "invocation": 2
                }
            assert nemo_relay.scope_local.deregister_tool_request(agent, "inherited")
            with nemo_relay.use_scope_stack(second):
                assert await resolve_async_result(nemo_relay.tools.request_intercepts("request", {})) == {
                    "invocation": 3
                }
            assert await resolve_async_result(nemo_relay.tools.request_intercepts("request", {})) == {"parent": True}


async def test_fork_scope_stack_isolates_awaited_siblings(restore_native_scope_stack) -> None:
    with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
        with nemo_relay.scope.scope("fork-siblings", nemo_relay.ScopeType.Agent) as agent:
            original = _fork_scope_stack_entries()
            stacks = [nemo_relay.fork_scope_stack(), nemo_relay.fork_scope_stack()]

            async def child(stack: nemo_relay.ScopeStack) -> str | None:
                with nemo_relay.use_scope_stack(stack):
                    with nemo_relay.scope.scope("fork-child", nemo_relay.ScopeType.Function) as handle:
                        await asyncio.sleep(0)
                        assert _fork_scope_stack_entries() == [*original, (handle.uuid, nemo_relay.ScopeType.Function)]
                        return handle.parent_uuid

            outcomes = await asyncio.gather(*(child(stack) for stack in stacks), return_exceptions=True)
            assert outcomes == [agent.uuid, agent.uuid]
            assert _fork_scope_stack_entries() == original


async def test_fork_scope_stack_restores_the_parent_after_cancellation(restore_native_scope_stack) -> None:
    ready = asyncio.Event()
    with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
        original = _fork_scope_stack_entries()
        stack = nemo_relay.fork_scope_stack()

        async def child() -> None:
            with nemo_relay.use_scope_stack(stack):
                with nemo_relay.scope.scope("cancelled-fork", nemo_relay.ScopeType.Function):
                    ready.set()
                    await asyncio.Future()

        task = asyncio.create_task(child())
        try:
            await asyncio.wait_for(ready.wait(), timeout=2)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        assert _fork_scope_stack_entries() == original


def test_fork_scope_stack_supports_explicit_worker_threads(restore_native_scope_stack) -> None:
    with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
        with nemo_relay.scope.scope("fork-thread-agent", nemo_relay.ScopeType.Agent):
            with nemo_relay.scope.scope("fork-thread-function", nemo_relay.ScopeType.Function):
                original = _fork_scope_stack_entries()
                stacks = [nemo_relay.fork_scope_stack(), nemo_relay.fork_scope_stack()]

                def worker(stack: nemo_relay.ScopeStack) -> str:
                    assert nemo_relay.current_scope_stack_snapshot() is None
                    with nemo_relay.use_scope_stack(stack):
                        assert _fork_scope_stack_entries() == original
                        with nemo_relay.scope.scope("worker-child", nemo_relay.ScopeType.Function) as child:
                            assert child.parent_uuid == original[-1][0]
                            child_identifier = child.uuid
                        assert _fork_scope_stack_entries() == original
                    assert nemo_relay.current_scope_stack_snapshot() is None
                    assert not nemo_relay.scope_stack_active()
                    return child_identifier

                with ThreadPoolExecutor(max_workers=2) as executor:
                    futures = [executor.submit(worker, stack) for stack in stacks]
                    identifiers = [future.result(timeout=5) for future in futures]
                assert identifiers[0] != identifiers[1]
                assert _fork_scope_stack_entries() == original


async def test_fork_scope_stack_correlates_model_and_tool_callbacks_with_reused_ids(restore_native_scope_stack) -> None:
    async def run_agent(name: str):
        with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
            with nemo_relay.scope.scope(name, nemo_relay.ScopeType.Agent) as agent:
                with nemo_relay.scope.scope(f"{name}-workflow", nemo_relay.ScopeType.Function):
                    original = _fork_scope_stack_entries()
                    observations = []

                    async def observe_fork(boundary: str) -> None:
                        propagation = nemo_relay.capture_propagation_context()
                        traceparent = nemo_relay.capture_traceparent()
                        with nemo_relay.use_scope_stack(nemo_relay.fork_scope_stack()):
                            await asyncio.sleep(0)
                            assert _fork_scope_stack_entries() == original
                            assert nemo_relay.capture_propagation_context().parent_uuid == propagation.parent_uuid
                            assert nemo_relay.capture_traceparent() == traceparent
                            with nemo_relay.scope.scope(f"{boundary}-nested", nemo_relay.ScopeType.Function) as nested:
                                assert nemo_relay.capture_propagation_context().parent_uuid == nested.uuid
                            assert nemo_relay.capture_propagation_context().parent_uuid == propagation.parent_uuid
                            observations.append((boundary, agent.uuid))

                    async def model(_request):
                        await observe_fork("model")
                        return {"tool_call_id": "shared-call"}

                    async def tool(arguments):
                        await observe_fork("tool")
                        return nemo_relay.ToolExecutionResult(arguments)

                    with nemo_relay.use_scope_stack(nemo_relay.fork_scope_stack()):
                        response = await nemo_relay.llm.execute(
                            "fork-model", nemo_relay.LLMRequest({}, {"messages": []}), model
                        )
                    with nemo_relay.use_scope_stack(nemo_relay.fork_scope_stack()):
                        result = await nemo_relay.tools.execute(
                            "fork-tool",
                            {"tool_call_id": response["tool_call_id"]},
                            tool,
                            tool_call_id=response["tool_call_id"],
                        )
                    assert result.result == {"tool_call_id": "shared-call"}
                    assert observations == [("model", agent.uuid), ("tool", agent.uuid)]
                    return agent.uuid

    outcomes = await asyncio.gather(
        run_agent("first-fork-agent"), run_agent("second-fork-agent"), return_exceptions=True
    )
    for outcome in outcomes:
        if isinstance(outcome, BaseException):
            raise outcome
    assert outcomes[0] != outcomes[1]


@pytest.mark.parametrize("early_close", [False, True], ids=["completion", "early-close"])
async def test_fork_scope_stack_retains_context_until_stream_cleanup(
    restore_native_scope_stack, early_close: bool
) -> None:
    with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
        with nemo_relay.scope.scope("fork-stream-agent", nemo_relay.ScopeType.Agent):
            original = _fork_scope_stack_entries()
            cleanups = []
            finalizations = []

            async def stream_response(_request):
                try:
                    assert _fork_scope_stack_entries() == original
                    yield {"index": 0}
                    if early_close:
                        await asyncio.Future()
                    else:
                        await asyncio.sleep(0)
                        assert _fork_scope_stack_entries() == original
                        yield {"index": 1}
                finally:
                    assert _fork_scope_stack_entries() == original
                    cleanups.append("closed")

            def finalize():
                finalizations.append("finalized")
                return {}

            with nemo_relay.use_scope_stack(nemo_relay.fork_scope_stack()):
                stream = await nemo_relay.llm.stream_execute(
                    "fork-stream",
                    nemo_relay.LLMRequest({}, {"messages": []}),
                    stream_response,
                    lambda _chunk: None,
                    finalize,
                )
                try:
                    assert await anext(stream) == {"index": 0}
                    if not early_close:
                        assert await anext(stream) == {"index": 1}
                        with pytest.raises(StopAsyncIteration):
                            await anext(stream)
                finally:
                    await stream.aclose()
            assert cleanups == ["closed"]
            assert finalizations == ["finalized"]
            assert _fork_scope_stack_entries() == original


async def test_fork_scope_stack_routes_publications_from_an_awaited_event_sanitizer(restore_native_scope_stack) -> None:
    names = []
    with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
        with nemo_relay.scope.scope("fork-publication-agent", nemo_relay.ScopeType.Agent):
            original = _fork_scope_stack_entries()

            def subscriber(runtime_event):
                if runtime_event.name.startswith("fork-publication-"):
                    names.append(runtime_event.name)

            async def sanitize(runtime_event, fields):
                if runtime_event.name == "fork-publication-parent":
                    with nemo_relay.use_scope_stack(nemo_relay.fork_scope_stack()):
                        await asyncio.sleep(0)
                        assert _fork_scope_stack_entries() == original
                        nemo_relay.scope.event("fork-publication-child")
                return fields

            nemo_relay.subscribers.register("fork-publications", subscriber)
            nemo_relay.guardrails.register_mark_sanitize("fork-publication-sanitizer", 0, sanitize)
            try:
                nemo_relay.scope.event("fork-publication-parent")
                await asyncio.wait_for(nemo_relay.subscribers.flush_async(), timeout=3)
                assert names == ["fork-publication-parent", "fork-publication-child"]
            finally:
                await nemo_relay.subscribers.flush_async()
                nemo_relay.guardrails.deregister_mark_sanitize("fork-publication-sanitizer")
                nemo_relay.subscribers.deregister("fork-publications")


async def test_fork_scope_stack_keeps_other_task_out_of_sanitizer_publication(restore_native_scope_stack) -> None:
    entered = asyncio.Event()
    release = asyncio.Event()
    delivered = []

    def record(runtime_event):
        if runtime_event.name.startswith("isolated-publication-"):
            delivered.append(runtime_event.name)

    async def sanitize(runtime_event, fields):
        if runtime_event.name == "isolated-publication-outer":
            with nemo_relay.use_scope_stack(nemo_relay.fork_scope_stack()):
                entered.set()
                await release.wait()
                with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
                    nemo_relay.scope.event("isolated-publication-fresh")
                nemo_relay.scope.event("isolated-publication-fork")
        return fields

    with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
        with nemo_relay.scope.scope("publication-isolation-agent", nemo_relay.ScopeType.Agent):
            original = _fork_scope_stack_entries()
            nemo_relay.subscribers.register("isolated-publication-capture", record)
            nemo_relay.guardrails.register_mark_sanitize("isolated-publication-sanitizer", 0, sanitize)
            try:
                nemo_relay.scope.event("isolated-publication-outer")
                await asyncio.wait_for(entered.wait(), timeout=3)
                nemo_relay.scope.event("isolated-publication-independent")
                release.set()
                await asyncio.wait_for(nemo_relay.subscribers.flush_async(), timeout=3)
                assert delivered == [
                    "isolated-publication-outer",
                    "isolated-publication-fresh",
                    "isolated-publication-fork",
                    "isolated-publication-independent",
                ]
                assert _fork_scope_stack_entries() == original
            finally:
                release.set()
                try:
                    await asyncio.wait_for(nemo_relay.subscribers.flush_async(), timeout=3)
                finally:
                    nemo_relay.guardrails.deregister_mark_sanitize("isolated-publication-sanitizer")
                    nemo_relay.subscribers.deregister("isolated-publication-capture")


def test_propagation_context_installs_and_restores_a_scoped_stack() -> None:
    original = nemo_relay.get_scope_stack()
    root_uuid = str(uuid.uuid4())
    parent_uuid = str(uuid.uuid4())
    context = nemo_relay.PropagationContext(parent_uuid, root_uuid)
    stack = nemo_relay.create_scope_stack_from_propagation(context)

    with nemo_relay.use_scope_stack(stack):
        assert nemo_relay.get_scope_stack() is stack
        assert nemo_relay.scope.get_handle().uuid == parent_uuid

    assert nemo_relay.get_scope_stack() is original


def test_propagation_context_capture_and_constructor_validation() -> None:
    root_uuid = str(uuid.uuid4())

    with nemo_relay.scope.scope("sender", nemo_relay.ScopeType.Agent) as sender:
        rooted_default = nemo_relay.capture_propagation_context()
        rootless = nemo_relay.capture_rootless_propagation_context()
        rooted = nemo_relay.capture_propagation_context_with_root(root_uuid)

    assert rooted_default.version == 1
    assert rooted_default.root_uuid == sender.uuid
    assert rooted_default.parent_uuid == sender.uuid
    assert rootless.version == 1
    assert rootless.root_uuid is None
    assert rootless.parent_uuid == sender.uuid
    assert rootless.traceparent is None
    assert rootless.tracestate is None
    assert rooted.version == 1
    assert rooted.root_uuid == root_uuid
    assert rooted.parent_uuid == sender.uuid
    assert rooted.traceparent is None
    assert rooted.tracestate is None
    assert rooted.to_traceparent().split("-")[1] == root_uuid.replace("-", "")

    with pytest.raises(ValueError, match="invalid character"):
        nemo_relay.PropagationContext("not-a-uuid")
    with pytest.raises(ValueError, match="invalid character"):
        nemo_relay.PropagationContext(str(uuid.uuid4()), "not-a-uuid")
    with pytest.raises(ValueError, match="unsupported propagation context version 2; expected 1"):
        nemo_relay.PropagationContext(str(uuid.uuid4()), version=2)
    with pytest.raises(ValueError, match="invalid character"):
        nemo_relay.capture_propagation_context_with_root("not-a-uuid")


def test_propagation_context_json_round_trip_and_validation() -> None:
    context = nemo_relay.PropagationContext(str(uuid.uuid4()), str(uuid.uuid4()))

    encoded = context.to_json()
    decoded = nemo_relay.PropagationContext.from_json(encoded)

    assert decoded.version == context.version
    assert decoded.root_uuid == context.root_uuid
    assert decoded.parent_uuid == context.parent_uuid
    with pytest.raises(ValueError, match="invalid propagation context JSON"):
        nemo_relay.PropagationContext.from_json("not JSON")
    with pytest.raises(ValueError, match="unsupported propagation context version 2; expected 1"):
        nemo_relay.PropagationContext.from_json(f'{{"version":2,"parent_uuid":"{uuid.uuid4()}"}}')


def test_propagation_context_preserves_w3c_trace_context() -> None:
    context = nemo_relay.PropagationContext(
        str(uuid.uuid4()),
        str(uuid.uuid4()),
        traceparent="00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01",
        tracestate="vendor=value",
    )
    decoded = nemo_relay.PropagationContext.from_json(context.to_json())
    assert decoded.traceparent == context.traceparent
    assert decoded.tracestate == context.tracestate

    invalid = nemo_relay.PropagationContext.from_json(
        f'{{"version":1,"parent_uuid":"{uuid.uuid4()}","traceparent":"invalid","tracestate":"vendor=value"}}'
    )
    assert invalid.traceparent is None
    assert invalid.tracestate is None

    constructed_invalid = nemo_relay.PropagationContext(
        str(uuid.uuid4()),
        traceparent="invalid",
        tracestate="vendor=value",
    )
    assert constructed_invalid.traceparent is None
    assert constructed_invalid.tracestate is None


@pytest.mark.parametrize(
    "tracestate",
    [
        "vendor=bad\r\nX-Injected: yes",
        "vendor=one,vendor=two",
        ",".join(f"v{i}=x" for i in range(33)),
        "vendor=" + "z" * 300,
    ],
)
def test_invalid_tracestate_keeps_valid_traceparent(tracestate: str) -> None:
    traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
    parent_uuid, root_uuid = str(uuid.uuid4()), str(uuid.uuid4())
    context = nemo_relay.PropagationContext(parent_uuid, root_uuid, traceparent=traceparent, tracestate=tracestate)
    decoded = nemo_relay.PropagationContext.from_json(context.to_json())
    for imported in (context, decoded):
        assert imported.traceparent == traceparent
        assert imported.tracestate is None
        assert imported.parent_uuid == parent_uuid
        assert imported.root_uuid == root_uuid
        with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack_from_propagation(imported)):
            assert nemo_relay.capture_traceparent() == traceparent


def test_rootless_and_root_parent_propagation_contexts_install_current_handle() -> None:
    parent_uuid = str(uuid.uuid4())
    rootless_stack = nemo_relay.create_scope_stack_from_propagation(nemo_relay.PropagationContext(parent_uuid))

    with nemo_relay.use_scope_stack(rootless_stack):
        assert nemo_relay.scope.get_handle().uuid == parent_uuid

    root_stack = nemo_relay.create_scope_stack_from_propagation(nemo_relay.PropagationContext(parent_uuid, parent_uuid))
    with nemo_relay.use_scope_stack(root_stack):
        assert nemo_relay.scope.get_handle().uuid == parent_uuid


async def test_fork_asyncio_context_isolates_siblings_and_preserves_parentage() -> None:
    marker = contextvars.ContextVar("fork-marker", default="missing")
    marker.set("parent")

    async def child(name, delay):
        assert marker.get() == "parent"
        with nemo_relay.scope.scope(name, nemo_relay.ScopeType.Function) as handle:
            await asyncio.sleep(delay)
            result = await nemo_relay.tools.execute(
                "forked-tool",
                {"name": name},
                lambda args: nemo_relay.ToolExecutionResult(args),
            )
            return handle, result, nemo_relay.get_scope_stack()

    with nemo_relay.scope.scope("fork-parent", nemo_relay.ScopeType.Agent) as parent:
        parent_stack = nemo_relay.get_scope_stack()
        nemo_relay.scope_local.register_tool_request(
            parent,
            "fork-parent-local",
            1,
            False,
            lambda name, args: {**args, "scope_local": True},
        )
        first = asyncio.create_task(child("first", 0.0), context=nemo_relay.fork_asyncio_context())
        second = asyncio.create_task(child("second", 0.01), context=nemo_relay.fork_asyncio_context())
        (first_handle, first_result, first_stack), (second_handle, second_result, second_stack) = await asyncio.gather(
            first, second
        )

        assert nemo_relay.get_scope_stack() is parent_stack
        assert nemo_relay.scope.get_handle().uuid == parent.uuid

    assert first_handle.parent_uuid == parent.uuid
    assert second_handle.parent_uuid == parent.uuid
    assert first_stack is not second_stack
    assert first_stack is not parent_stack
    assert second_stack is not parent_stack
    assert first_result.result == {"name": "first"}
    assert second_result.result == {"name": "second"}


async def test_fork_asyncio_context_works_from_implicit_root():
    parent_stack = nemo_relay.get_scope_stack()
    child_context = nemo_relay.fork_asyncio_context()

    async def child() -> nemo_relay.ScopeStack:
        return nemo_relay.get_scope_stack()

    child_stack = await asyncio.create_task(child(), context=child_context)
    assert child_stack is not parent_stack
    assert nemo_relay.get_scope_stack() is parent_stack


async def test_fork_asyncio_context_preserves_parent_trace_for_llm(subscribed_events):
    captured_traceparents = []

    async def provider(request):
        captured_traceparents.append(request.headers["traceparent"])
        return {"ok": True}

    async def child():
        return await nemo_relay.llm.execute(
            "forked-context-llm",
            nemo_relay.LLMRequest({}, {"prompt": "hello"}),
            provider,
        )

    with nemo_relay.scope.scope("forked-llm-turn", nemo_relay.ScopeType.Custom):
        parent_trace_id = nemo_relay.capture_traceparent().split("-")[1]
        task = asyncio.create_task(
            child(),
            context=nemo_relay.fork_asyncio_context(),
        )
        assert await task == {"ok": True}

    await nemo_relay.subscribers.flush_async()
    start = next(
        event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent)
        and event.name == "forked-context-llm"
        and event.scope_category == "start"
    )
    expected = f"00-{parent_trace_id}-{start.uuid.replace('-', '')[-16:]}-01"
    assert captured_traceparents == [expected]


async def test_fork_asyncio_context_inside_managed_callback_preserves_event_parent(subscribed_events):
    async def child() -> tuple[str, str]:
        with nemo_relay.scope.scope("callback-fork-child", nemo_relay.ScopeType.Function) as handle:
            await asyncio.sleep(0)
            return handle.uuid, nemo_relay.capture_propagation_context().parent_uuid

    async def provider(_request):
        task = asyncio.create_task(child(), context=nemo_relay.fork_asyncio_context())
        child_uuid, captured_parent_uuid = await task
        return {"child_uuid": child_uuid, "captured_parent_uuid": captured_parent_uuid}

    with nemo_relay.scope.scope("callback-fork-outer", nemo_relay.ScopeType.Custom):
        result = await nemo_relay.llm.execute(
            "callback-fork-llm",
            nemo_relay.LLMRequest({}, {"prompt": "hello"}),
            provider,
        )

    await nemo_relay.subscribers.flush_async()
    llm_start = next(
        event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent)
        and event.name == "callback-fork-llm"
        and event.scope_category == "start"
    )
    child_start = next(
        event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent)
        and event.name == "callback-fork-child"
        and event.scope_category == "start"
    )
    assert child_start.parent_uuid == llm_start.uuid
    assert result == {
        "child_uuid": child_start.uuid,
        "captured_parent_uuid": child_start.uuid,
    }


def test_use_scope_stack_restores_a_previously_bound_native_stack(restore_native_scope_stack) -> None:
    previous = nemo_relay.create_scope_stack()
    replacement = nemo_relay.create_scope_stack()
    nemo_relay.set_thread_scope_stack(previous)
    previous_uuid = nemo_relay.scope.get_handle().uuid
    assert nemo_relay.scope_stack_active()

    with nemo_relay.use_scope_stack(replacement):
        assert nemo_relay.scope.get_handle().uuid != previous_uuid

    assert nemo_relay.scope.get_handle().uuid == previous_uuid
    assert nemo_relay.scope_stack_active()


def test_use_scope_stack_restores_nested_and_failing_contexts(restore_native_scope_stack) -> None:
    previous = nemo_relay.create_scope_stack()
    outer = nemo_relay.create_scope_stack()
    inner = nemo_relay.create_scope_stack()
    nemo_relay.set_thread_scope_stack(previous)
    previous_uuid = nemo_relay.scope.get_handle().uuid

    with nemo_relay.use_scope_stack(outer):
        outer_uuid = nemo_relay.scope.get_handle().uuid
        with pytest.raises(RuntimeError, match="expected failure"):
            with nemo_relay.use_scope_stack(inner):
                assert nemo_relay.scope.get_handle().uuid != outer_uuid
                raise RuntimeError("expected failure")
        assert nemo_relay.scope.get_handle().uuid == outer_uuid

    assert nemo_relay.scope.get_handle().uuid == previous_uuid


def test_get_scope_stack_returns_same_in_same_context() -> None:
    """get_scope_stack returns the same instance within the same context."""
    s1 = nemo_relay.get_scope_stack()
    s2 = nemo_relay.get_scope_stack()
    assert s1 is s2


def test_get_scope_stack_different_across_tasks() -> None:
    """Two asyncio tasks get different scope stacks."""
    results = {}

    async def task(name) -> None:
        # Each task gets its own context (asyncio.create_task copies ContextVar)
        # But since the ContextVar hasn't been set yet at fork time,
        # each task creates its own when get_scope_stack is first called.
        # We need to reset the ContextVar in each task to test isolation.
        nemo_relay._scope_stack_var.set(nemo_relay.create_scope_stack())
        stack = nemo_relay.get_scope_stack()
        results[name] = id(stack)

    async def main() -> None:
        t1 = asyncio.create_task(task("a"))
        t2 = asyncio.create_task(task("b"))
        await t1
        await t2

    asyncio.run(main())
    assert results["a"] != results["b"], "Tasks should have different scope stacks"


def test_scope_context_manager_closes_on_its_own_task_stack() -> None:
    """Concurrent scope exits restore the stack owned by the exiting task."""
    completed = []

    async def run_scope(name) -> None:
        token = nemo_relay._scope_stack_var.set(nemo_relay.create_scope_stack())
        try:
            with nemo_relay.scope.scope(name, nemo_relay.ScopeType.Agent):
                await asyncio.sleep(0)
            completed.append(name)
        finally:
            nemo_relay._scope_stack_var.reset(token)

    async def main() -> None:
        await asyncio.gather(run_scope("agent-a"), run_scope("agent-b"))

    asyncio.run(main())
    assert completed == ["agent-a", "agent-b"]


def test_concurrent_tool_lifecycle_uses_owning_task_stack(subscribed_events) -> None:
    """Tool lifecycle helpers preserve task-local middleware and event ancestry."""

    async def run_tool(owner):
        token = nemo_relay._scope_stack_var.set(nemo_relay.create_scope_stack())
        try:
            with nemo_relay.scope.scope(f"tool-scope-{owner}", nemo_relay.ScopeType.Agent) as handle:
                scope_local = nemo_relay.scope_local
                scope_local.register_tool_request(
                    handle,
                    f"tool-request-{owner}",
                    1,
                    False,
                    lambda name, args: {**args, "intercepted_by": owner},
                )
                scope_local.register_tool_conditional_execution(
                    handle,
                    f"tool-condition-{owner}",
                    1,
                    lambda name, args: None if args["owner"] == owner else "wrong task scope",
                )

                await asyncio.sleep(0)
                args = await resolve_async_result(nemo_relay.tools.request_intercepts("task-tool", {"owner": owner}))
                await resolve_async_result(nemo_relay.tools.conditional_execution("task-tool", args))

                manual_handle = nemo_relay.tools.call(f"manual-tool-{owner}", args)
                await asyncio.sleep(0)
                nemo_relay.tools.call_end(manual_handle, nemo_relay.ToolExecutionResult({"owner": owner}))

                result = await nemo_relay.tools.execute(
                    f"managed-tool-{owner}",
                    {"owner": owner},
                    lambda managed_args: nemo_relay.ToolExecutionResult(managed_args),
                )
                return handle.uuid, result
        finally:
            nemo_relay._scope_stack_var.reset(token)

    async def main():
        return await asyncio.gather(run_tool("agent-a"), run_tool("agent-b"))

    results = asyncio.run(main())
    nemo_relay.subscribers.flush()

    for owner, (scope_uuid, result) in zip(("agent-a", "agent-b"), results, strict=True):
        assert result.result == {"owner": owner, "intercepted_by": owner}
        for tool_name in (f"manual-tool-{owner}", f"managed-tool-{owner}"):
            tool_events = [
                event
                for event in subscribed_events
                if isinstance(event, nemo_relay.ScopeEvent) and event.category == "tool" and event.name == tool_name
            ]
            assert {event.scope_category for event in tool_events} == {"start", "end"}
            assert {event.parent_uuid for event in tool_events} == {scope_uuid}


def test_concurrent_llm_lifecycle_uses_owning_task_stack(subscribed_events) -> None:
    """LLM lifecycle helpers preserve task-local middleware and event ancestry."""

    async def run_llm(owner):
        token = nemo_relay._scope_stack_var.set(nemo_relay.create_scope_stack())
        try:
            with nemo_relay.scope.scope(f"llm-scope-{owner}", nemo_relay.ScopeType.Agent) as handle:
                scope_local = nemo_relay.scope_local

                def intercept(name, request, annotated):
                    return nemo_relay.LLMRequestInterceptOutcome(
                        nemo_relay.LLMRequest(request.headers, {**request.content, "intercepted_by": owner}),
                        annotated,
                    )

                scope_local.register_llm_request(handle, f"llm-request-{owner}", 1, False, intercept)
                scope_local.register_llm_conditional_execution(
                    handle,
                    f"llm-condition-{owner}",
                    1,
                    lambda request: None if request.content["owner"] == owner else "wrong task scope",
                )

                request = nemo_relay.LLMRequest({}, {"messages": [], "owner": owner})
                await asyncio.sleep(0)
                intercepted = await resolve_async_result(nemo_relay.llm.request_intercepts("task-llm", request))
                assert intercepted.request.content["intercepted_by"] == owner
                await resolve_async_result(nemo_relay.llm.conditional_execution(request))

                manual_handle = nemo_relay.llm.call(f"manual-llm-{owner}", request)
                await asyncio.sleep(0)
                nemo_relay.llm.call_end(manual_handle, {"owner": owner})

                result = await nemo_relay.llm.execute(
                    f"managed-llm-{owner}",
                    request,
                    lambda managed_request: managed_request.content,
                )

                collected = []

                async def stream_func(stream_request):
                    yield {
                        "owner": stream_request.content["owner"],
                        "intercepted_by": stream_request.content["intercepted_by"],
                    }

                stream = await nemo_relay.llm.stream_execute(
                    f"stream-llm-{owner}",
                    request,
                    stream_func,
                    collected.append,
                    lambda: {"count": len(collected)},
                )
                chunks = [chunk async for chunk in stream]
                return handle.uuid, result, chunks
        finally:
            nemo_relay._scope_stack_var.reset(token)

    async def main():
        return await asyncio.gather(run_llm("agent-a"), run_llm("agent-b"))

    results = asyncio.run(main())
    nemo_relay.subscribers.flush()

    for owner, (scope_uuid, result, chunks) in zip(("agent-a", "agent-b"), results, strict=True):
        expected = {"messages": [], "owner": owner, "intercepted_by": owner}
        assert result == expected
        assert chunks == [{"owner": owner, "intercepted_by": owner}]
        for llm_name in (f"manual-llm-{owner}", f"managed-llm-{owner}", f"stream-llm-{owner}"):
            llm_events = [
                event
                for event in subscribed_events
                if isinstance(event, nemo_relay.ScopeEvent) and event.category == "llm" and event.name == llm_name
            ]
            assert {event.scope_category for event in llm_events} == {"start", "end"}
            assert {event.parent_uuid for event in llm_events} == {scope_uuid}


def test_scope_stack_repr() -> None:
    """ScopeStack has a meaningful repr."""
    stack = nemo_relay.create_scope_stack()
    assert "<ScopeStack>" in repr(stack)


def test_scope_stack_active_false_by_default() -> None:
    """scope_stack_active returns False before any scope stack is initialized."""
    import threading

    result = {}

    def worker() -> None:
        # Fresh thread, no ContextVar set
        result["active"] = nemo_relay.scope_stack_active()

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert result["active"] is False


def test_scope_stack_active_true_after_get_scope_stack() -> None:
    """scope_stack_active returns True after get_scope_stack is called (ContextVar path)."""
    import threading

    result = {}

    def worker() -> None:
        nemo_relay.get_scope_stack()
        result["active"] = nemo_relay.scope_stack_active()

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert result["active"] is True


def test_scope_stack_active_true_after_set_thread() -> None:
    """scope_stack_active returns True after set_thread_scope_stack on a fresh thread."""
    import threading

    result = {}
    stack = nemo_relay.create_scope_stack()

    def worker() -> None:
        nemo_relay.set_thread_scope_stack(stack)
        result["active"] = nemo_relay.scope_stack_active()

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert result["active"] is True


def test_propagate_scope_to_thread_fails_when_inactive() -> None:
    """propagate_scope_to_thread raises RuntimeError when no scope is active."""
    import threading

    result = {}

    def worker() -> None:
        try:
            nemo_relay.propagate_scope_to_thread()
            result["raised"] = False
        except RuntimeError:
            result["raised"] = True

    t = threading.Thread(target=worker)
    t.start()
    t.join()
    assert result["raised"] is True


def test_propagate_scope_to_thread_returns_scope_stack() -> None:
    """propagate_scope_to_thread returns the current ScopeStack."""
    nemo_relay.get_scope_stack()
    stack = nemo_relay.propagate_scope_to_thread()
    assert isinstance(stack, nemo_relay.ScopeStack)


def test_propagate_scope_to_thread_cross_thread() -> None:
    """Propagated scope stack works on a worker thread."""
    import threading

    # Initialize scope stack and push a scope
    nemo_relay.get_scope_stack()
    handle = nemo_relay.scope.push("parent_scope", nemo_relay.ScopeType.Agent)

    propagated = nemo_relay.propagate_scope_to_thread()
    result = {}

    def worker() -> None:
        nemo_relay.set_thread_scope_stack(propagated)
        h = nemo_relay.scope.get_handle()
        result["name"] = h.name

    t = threading.Thread(target=worker)
    t.start()
    t.join()

    assert result["name"] == "parent_scope"
    nemo_relay.scope.pop(handle)


def test_propagate_scope_to_thread_uses_native_active_stack_without_contextvar() -> None:
    """Verify propagate_scope_to_thread uses current_scope_stack().

    This covers the case where set_thread_scope_stack() initializes only the
    Rust thread-local and the Python ContextVar is not initialized, so
    propagate_scope_to_thread does not need get_scope_stack() in that case.
    """
    import threading

    result = {}
    stack = nemo_relay.create_scope_stack()

    def worker() -> None:
        nemo_relay.set_thread_scope_stack(stack)
        propagated = nemo_relay.propagate_scope_to_thread()
        result["active"] = nemo_relay.scope_stack_active()
        result["repr"] = repr(propagated)

    t = threading.Thread(target=worker)
    t.start()
    t.join()

    assert result["active"] is True
    assert result["repr"] == "<ScopeStack>"


@pytest.mark.parametrize(
    "read_context",
    [
        pytest.param(nemo_relay.get_scope_stack, id="get-scope-stack"),
        pytest.param(nemo_relay.propagate_scope_to_thread, id="propagate-scope-to-thread"),
        pytest.param(nemo_relay.capture_propagation_context, id="capture-propagation-context"),
        pytest.param(nemo_relay.capture_rootless_propagation_context, id="capture-rootless-propagation-context"),
        pytest.param(nemo_relay.capture_traceparent, id="capture-traceparent"),
        pytest.param(nemo_relay.fork_asyncio_context, id="fork-asyncio-context"),
    ],
)
def test_context_readers_keep_a_thread_bound_stack(read_context: Callable[[], object]) -> None:
    stack = nemo_relay.create_scope_stack()

    def inspect_worker() -> None:
        nemo_relay.set_thread_scope_stack(stack)
        with nemo_relay.scope.scope("bound-parent", nemo_relay.ScopeType.Agent):
            bound = _fork_scope_stack_entries()
            read_context()
            assert _fork_scope_stack_entries() == bound

    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(inspect_worker).result(timeout=5)


def test_propagate_scope_to_thread_shares_a_thread_bound_stack() -> None:
    stack = nemo_relay.create_scope_stack()

    def inspect_second_worker(propagated: nemo_relay.ScopeStack) -> list[tuple[str, nemo_relay.ScopeType]]:
        nemo_relay.set_thread_scope_stack(propagated)
        return _fork_scope_stack_entries()

    def inspect_worker() -> None:
        nemo_relay.set_thread_scope_stack(stack)
        with nemo_relay.scope.scope("bound-parent", nemo_relay.ScopeType.Agent):
            propagated = nemo_relay.propagate_scope_to_thread()
            with ThreadPoolExecutor(max_workers=1) as second:
                shared = second.submit(inspect_second_worker, propagated).result(timeout=5)
            assert shared == _fork_scope_stack_entries()

    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(inspect_worker).result(timeout=5)


@pytest.mark.parametrize(
    "read_stack",
    [
        pytest.param(nemo_relay.get_scope_stack, id="get-scope-stack"),
        pytest.param(nemo_relay.propagate_scope_to_thread, id="propagate-scope-to-thread"),
    ],
)
def test_stack_readers_return_the_thread_bound_object(read_stack: Callable[[], nemo_relay.ScopeStack]) -> None:
    stack = nemo_relay.create_scope_stack()

    def read_bound() -> nemo_relay.ScopeStack:
        nemo_relay.set_thread_scope_stack(stack)
        return read_stack()

    with ThreadPoolExecutor(max_workers=1) as executor:
        assert executor.submit(read_bound).result(timeout=5) is stack


@pytest.mark.parametrize(
    "read_stack",
    [
        pytest.param(nemo_relay.get_scope_stack, id="get-scope-stack"),
        pytest.param(nemo_relay.propagate_scope_to_thread, id="propagate-scope-to-thread"),
    ],
)
def test_stack_readers_return_the_thread_bound_object_on_a_reused_worker(
    read_stack: Callable[[], nemo_relay.ScopeStack],
) -> None:
    stack = nemo_relay.create_scope_stack()

    def use_unbound() -> None:
        with nemo_relay.scope.scope("unbound", nemo_relay.ScopeType.Function):
            pass

    def read_bound() -> nemo_relay.ScopeStack:
        nemo_relay.set_thread_scope_stack(stack)
        return read_stack()

    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(use_unbound).result(timeout=5)
        assert executor.submit(read_bound).result(timeout=5) is stack


@pytest.mark.parametrize(
    "read_stack",
    [
        pytest.param(nemo_relay.get_scope_stack, id="get-scope-stack"),
        pytest.param(nemo_relay.propagate_scope_to_thread, id="propagate-scope-to-thread"),
    ],
)
async def test_stack_readers_return_the_thread_bound_object_in_a_copied_caller_context(
    read_stack: Callable[[], nemo_relay.ScopeStack],
) -> None:
    stack = nemo_relay.create_scope_stack()

    def read_bound() -> nemo_relay.ScopeStack:
        nemo_relay.set_thread_scope_stack(stack)
        return read_stack()

    with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
        assert await asyncio.wait_for(asyncio.to_thread(read_bound), timeout=5) is stack


def test_scope_stacks_compare_by_the_stack_they_wrap() -> None:
    bound = nemo_relay.create_scope_stack()
    scoped = nemo_relay.create_scope_stack()
    reads: list[nemo_relay.ScopeStack] = []

    def read_stack(name: str, arguments: nemo_relay.Json) -> None:
        reads.append(contextvars.Context().run(nemo_relay.get_scope_stack))

    def read_scoped() -> None:
        nemo_relay.set_thread_scope_stack(bound)
        nemo_relay.guardrails.register_tool_conditional_execution("scope-stack-equality", 0, read_stack)
        try:
            with nemo_relay.use_scope_stack(scoped):
                nemo_relay.tools.conditional_execution("scope-stack-equality", {})
        finally:
            nemo_relay.guardrails.deregister_tool_conditional_execution("scope-stack-equality")

    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(read_scoped).result(timeout=5)

    [read] = reads
    assert read is not scoped
    assert read == scoped
    assert hash(read) == hash(scoped)
    assert read != bound


def test_bound_thread_hides_a_sibling_task_stack() -> None:
    bound = nemo_relay.create_scope_stack()

    async def sibling() -> None:
        nemo_relay._scope_stack_var.set(nemo_relay.create_scope_stack())
        with nemo_relay.scope.scope("sibling", nemo_relay.ScopeType.Agent):
            await asyncio.sleep(0)

    async def read_after_sibling() -> tuple[nemo_relay.ScopeStack, str]:
        await asyncio.create_task(sibling())
        return nemo_relay.get_scope_stack(), nemo_relay.scope.get_handle().uuid

    def run_on_bound_thread() -> tuple[str, tuple[nemo_relay.ScopeStack, str]]:
        nemo_relay.set_thread_scope_stack(bound)
        return nemo_relay.scope.get_handle().uuid, asyncio.run(read_after_sibling())

    with ThreadPoolExecutor(max_workers=1) as executor:
        bound_root, (stack, handle_uuid) = executor.submit(run_on_bound_thread).result(timeout=5)

    assert stack is bound
    assert handle_uuid == bound_root


async def test_scope_local_registration_uses_its_task_stack_after_a_sibling_call() -> None:
    owner_ready = asyncio.Event()
    sibling_called = asyncio.Event()

    async def owner() -> bool:
        nemo_relay._scope_stack_var.set(nemo_relay.create_scope_stack())
        with nemo_relay.scope.scope("registration-owner", nemo_relay.ScopeType.Agent) as handle:
            owner_ready.set()
            await sibling_called.wait()
            nemo_relay.scope_local.register_tool_conditional_execution(
                handle, "owner-condition", 1, lambda name, args: None
            )
            return nemo_relay.scope_local.deregister_tool_conditional_execution(handle, "owner-condition")

    async def sibling() -> None:
        await owner_ready.wait()
        nemo_relay._scope_stack_var.set(nemo_relay.create_scope_stack())
        nemo_relay.scope.get_handle()
        sibling_called.set()

    removed, _ = await asyncio.wait_for(asyncio.gather(owner(), sibling()), timeout=5)

    assert removed


async def test_fork_bound_thread_hands_its_fork_to_further_threads(
    restore_native_scope_stack: None, subscribed_events: list[nemo_relay.Event]
) -> None:
    def current_parent() -> str:
        return nemo_relay.capture_propagation_context().parent_uuid

    def bound_parent(stack: nemo_relay.ScopeStack) -> str:
        nemo_relay.set_thread_scope_stack(stack)
        return current_parent()

    def hand_onward(fork: nemo_relay.ScopeStack) -> list[str]:
        nemo_relay.set_thread_scope_stack(fork)
        with ThreadPoolExecutor(max_workers=1) as second:
            propagated = second.submit(bound_parent, nemo_relay.propagate_scope_to_thread()).result(timeout=5)
        return [propagated, bound_parent(nemo_relay.get_scope_stack())]

    parents: list[str] = []

    def tool(arguments: nemo_relay.Json) -> nemo_relay.ToolExecutionResult[nemo_relay.Json]:
        with ThreadPoolExecutor(max_workers=1) as first:
            parents.extend(first.submit(hand_onward, nemo_relay.fork_scope_stack()).result(timeout=5))
        return nemo_relay.ToolExecutionResult(arguments)

    with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
        with nemo_relay.scope.scope("fork-owner", nemo_relay.ScopeType.Agent):
            await nemo_relay.tools.execute("fork-tool", {}, tool)
        await nemo_relay.subscribers.flush_async()

    tool_start = next(
        event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.scope_category == "start" and event.name == "fork-tool"
    )
    assert parents == [tool_start.uuid, tool_start.uuid]


def test_scope_stack_snapshot_absence_and_contextvar_only_root() -> None:
    """Inspection does not activate a stack and honors Python-only bindings."""

    def inspect_fresh_thread() -> None:
        assert nemo_relay.current_scope_stack_snapshot() is None
        assert nemo_relay.current_scope_stack_snapshot() is None
        assert not nemo_relay.scope_stack_active()
        stack = nemo_relay.create_scope_stack()
        token = nemo_relay._scope_stack_var.set(stack)
        try:
            snapshot = nemo_relay.current_scope_stack_snapshot()
            assert snapshot is not None
            assert len(snapshot.scopes) == 1
            assert snapshot.scopes[0].scope_type == nemo_relay.ScopeType.Agent
            uuid.UUID(snapshot.scopes[0].scope_id)
            from nemo_relay._native import scope_stack_active

            assert not scope_stack_active()
        finally:
            nemo_relay._scope_stack_var.reset(token)
        assert nemo_relay.current_scope_stack_snapshot() is None

    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(inspect_fresh_thread).result()


def test_scope_stack_snapshot_orders_actual_handles_and_retains_values(restore_native_scope_stack) -> None:
    with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
        root = nemo_relay.current_scope_stack_snapshot()
        assert root is not None
        with nemo_relay.scope.scope("agent", nemo_relay.ScopeType.Agent) as agent:
            with nemo_relay.scope.scope("function", nemo_relay.ScopeType.Function) as function:
                with nemo_relay.scope.scope("tool", nemo_relay.ScopeType.Tool) as tool:
                    retained = nemo_relay.current_scope_stack_snapshot()
                    assert retained is not None
                    expected = [
                        (root.scopes[0].scope_id, nemo_relay.ScopeType.Agent),
                        (agent.uuid, nemo_relay.ScopeType.Agent),
                        (function.uuid, nemo_relay.ScopeType.Function),
                        (tool.uuid, nemo_relay.ScopeType.Tool),
                    ]
                    assert [(entry.scope_id, entry.scope_type) for entry in retained.scopes] == expected
                    repeated = nemo_relay.current_scope_stack_snapshot()
                    assert repeated is not None
                    assert [(entry.scope_id, entry.scope_type) for entry in repeated.scopes] == expected
                after_pop = nemo_relay.current_scope_stack_snapshot()
                assert after_pop is not None
                assert [entry.scope_id for entry in after_pop.scopes] == [entry[0] for entry in expected[:-1]]
                with nemo_relay.scope.scope("replacement", nemo_relay.ScopeType.Llm):
                    assert [(entry.scope_id, entry.scope_type) for entry in retained.scopes] == expected
                    returned_entries = retained.scopes
                    returned_entries.clear()
                    assert [(entry.scope_id, entry.scope_type) for entry in retained.scopes] == expected


async def test_scope_stack_snapshot_isolates_awaited_siblings_and_nested_bindings(restore_native_scope_stack) -> None:
    async def inspect_sibling(name: str) -> str:
        with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
            with nemo_relay.scope.scope(name, nemo_relay.ScopeType.Agent) as agent:
                await asyncio.sleep(0)
                before = nemo_relay.current_scope_stack_snapshot()
                assert before is not None
                assert before.scopes[-1].scope_id == agent.uuid
                with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
                    await asyncio.sleep(0)
                    nested = nemo_relay.current_scope_stack_snapshot()
                    assert nested is not None
                    assert len(nested.scopes) == 1
                    assert nested.scopes[0].scope_id != before.scopes[0].scope_id
                await asyncio.sleep(0)
                restored = nemo_relay.current_scope_stack_snapshot()
                assert restored is not None
                assert [entry.scope_id for entry in restored.scopes] == [entry.scope_id for entry in before.scopes]
                return agent.uuid

    first, second = await asyncio.gather(inspect_sibling("first"), inspect_sibling("second"))
    assert first != second


def test_scope_stack_snapshot_preserves_fixture_propagation_uuids(restore_native_scope_stack) -> None:
    fixture_path = Path(__file__).resolve().parents[2] / "crates/types/tests/fixtures/scope_stack_snapshot.json"
    entries = json.loads(fixture_path.read_text())["scopes"]
    root_identifier, parent_identifier = entries[0]["scope_id"], entries[3]["scope_id"]
    stack = nemo_relay.create_scope_stack_from_propagation(
        nemo_relay.PropagationContext(parent_identifier, root_identifier)
    )
    with nemo_relay.use_scope_stack(stack):
        snapshot = nemo_relay.current_scope_stack_snapshot()
        assert snapshot is not None
        assert [(entry.scope_id, entry.scope_type) for entry in snapshot.scopes] == [
            (root_identifier, nemo_relay.ScopeType.Agent),
            (parent_identifier, nemo_relay.ScopeType.Unknown),
        ]


async def test_scope_stack_snapshot_preserves_parent_after_child_cancellation(restore_native_scope_stack) -> None:
    ready = asyncio.Event()

    async def child() -> None:
        with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
            with nemo_relay.scope.scope("cancelled-agent", nemo_relay.ScopeType.Agent):
                ready.set()
                await asyncio.Future()

    with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
        before = nemo_relay.current_scope_stack_snapshot()
        assert before is not None
        task = asyncio.create_task(child())
        await ready.wait()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        after = nemo_relay.current_scope_stack_snapshot()
        assert after is not None
        assert [(entry.scope_id, entry.scope_type) for entry in after.scopes] == [
            (entry.scope_id, entry.scope_type) for entry in before.scopes
        ]


async def test_scope_stack_snapshot_correlates_managed_callbacks_with_reused_tool_call_ids(
    restore_native_scope_stack,
) -> None:
    """Each callback sees its enclosing Agent before and after awaited continuations."""

    async def run_agent(name: str) -> tuple[str, list[tuple[str, str | None, str]]]:
        observations: list[tuple[str, str | None, str]] = []
        with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
            with nemo_relay.scope.scope(name, nemo_relay.ScopeType.Agent) as agent:

                def observe(boundary: str, tool_call_id: str | None = None) -> None:
                    snapshot = nemo_relay.current_scope_stack_snapshot()
                    assert snapshot is not None
                    nearest_agent = next(
                        entry for entry in reversed(snapshot.scopes) if entry.scope_type == nemo_relay.ScopeType.Agent
                    )
                    assert nearest_agent.scope_id == agent.uuid
                    observations.append((boundary, tool_call_id, nearest_agent.scope_id))

                async def llm_intercept(_name, request, _context, next_call):
                    observe("llm-before")
                    await asyncio.sleep(0)
                    response = await next_call(request)
                    observe("llm-after")
                    return response

                async def tool_intercept(context, next_call):
                    observe("tool-before", context.tool_call_id)
                    await asyncio.sleep(0)
                    response = await next_call(context.args)
                    observe("tool-after", context.tool_call_id)
                    return nemo_relay.ToolExecutionInterceptOutcome(response.result)

                nemo_relay.scope_local.register_llm_execution(agent, f"snapshot-llm-{name}", 1, llm_intercept)
                nemo_relay.scope_local.register_tool_execution(agent, f"snapshot-tool-{name}", 1, tool_intercept)
                with nemo_relay.scope.scope(f"workflow-{name}", nemo_relay.ScopeType.Function):
                    response = await nemo_relay.llm.execute(
                        "snapshot-llm",
                        nemo_relay.LLMRequest({}, {"messages": []}),
                        lambda request: {"tool_call_id": "call_1"},
                    )
                    for attempt in range(2):
                        result = await nemo_relay.tools.execute(
                            "snapshot-tool",
                            {"attempt": attempt},
                            lambda arguments: nemo_relay.ToolExecutionResult(arguments),
                            tool_call_id=response["tool_call_id"],
                        )
                        assert result.result == {"attempt": attempt}
                return agent.uuid, observations

    first, second = await asyncio.gather(run_agent("first"), run_agent("second"))
    assert first[0] != second[0]
    for identifier, observations in (first, second):
        assert observations == [
            ("llm-before", None, identifier),
            ("llm-after", None, identifier),
            ("tool-before", "call_1", identifier),
            ("tool-after", "call_1", identifier),
            ("tool-before", "call_1", identifier),
            ("tool-after", "call_1", identifier),
        ]


async def test_scope_stack_snapshot_preserves_agent_while_streaming_and_after_failure(
    restore_native_scope_stack,
) -> None:
    with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
        with nemo_relay.scope.scope("stream-agent", nemo_relay.ScopeType.Agent) as agent:
            retained = nemo_relay.current_scope_stack_snapshot()
            assert retained is not None
            observed_identifiers: list[str] = []

            async def stream_response(request):
                for number in range(2):
                    await asyncio.sleep(0)
                    snapshot = nemo_relay.current_scope_stack_snapshot()
                    assert snapshot is not None
                    observed_identifiers.append(snapshot.scopes[-1].scope_id)
                    yield {"number": number}
                raise ValueError("expected streaming failure")

            collected = []
            received_chunks = []
            response_stream = await nemo_relay.llm.stream_execute(
                "snapshot-stream",
                nemo_relay.LLMRequest({}, {"messages": []}),
                stream_response,
                collected.append,
                lambda: {"count": len(collected)},
            )
            with pytest.raises(ValueError, match="expected streaming failure"):
                async for chunk in response_stream:
                    snapshot = nemo_relay.current_scope_stack_snapshot()
                    assert snapshot is not None
                    assert snapshot.scopes[-1].scope_id == agent.uuid
                    received_chunks.append(chunk)
            expected_chunks = [{"number": 0}, {"number": 1}]
            assert received_chunks == expected_chunks
            assert collected == expected_chunks
            assert observed_identifiers == [agent.uuid, agent.uuid]
            after = nemo_relay.current_scope_stack_snapshot()
            assert after is not None
            assert [(entry.scope_id, entry.scope_type) for entry in after.scopes] == [
                (entry.scope_id, entry.scope_type) for entry in retained.scopes
            ]
