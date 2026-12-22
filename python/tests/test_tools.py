# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for NeMo Relay tool lifecycle, guardrails, and intercepts."""

import asyncio
import contextvars
import gc
import json
import pickle
import subprocess
import sys
import textwrap
import traceback
import warnings
from collections import UserDict, UserList
from collections.abc import Awaitable, Callable, Iterator, Mapping, ValuesView
from dataclasses import InitVar, dataclass
from typing import Final, Never, cast
from uuid import uuid4

import pytest
from async_helpers import resolve_async_result

from nemo_relay import (
    ApplicationExecutionContext,
    Event,
    Json,
    MarkEvent,
    PendingMarkSpec,
    PropagationContext,
    ScopeEvent,
    ScopeType,
    ToolAttributes,
    ToolExecutionContext,
    ToolExecutionInterceptOutcome,
    ToolExecutionResult,
    ToolHandle,
    capture_propagation_context,
    create_scope_stack,
    create_scope_stack_from_propagation,
    guardrails,
    intercepts,
    scope,
    subscribers,
    tools,
    use_scope_stack,
)

_RAW_VALUE_KEY = "$serde_json::private::RawValue"
_CONTEXT_SCHEMA_MISMATCH: Final = "tool execution context does not match ApplicationExecutionContext JSON Schema"


@dataclass
class _DataclassWithInitVar:
    value: int
    initial: InitVar[int]


def raise_runtime_error(message: str) -> Never:
    raise RuntimeError(message)


def _tool_event(events, name: str, scope_category: str) -> ScopeEvent:
    return next(
        event
        for event in events
        if event.name == name
        and isinstance(event, ScopeEvent)
        and event.category == "tool"
        and event.scope_category == scope_category
    )


def _nested(levels: int) -> Json:
    value: Json = {"leaf": 1}
    for level in range(1, levels):
        value = {"n": value} if level % 2 else [value]
    return value


class _ShiftingMapping(Mapping[str, Json]):
    def __init__(self) -> None:
        self.value_reads = 0

    def __getitem__(self, key: str) -> Json:
        return 1

    def __iter__(self) -> Iterator[str]:
        return iter(["value"])

    def __len__(self) -> int:
        return 1

    def values(self) -> ValuesView[Json]:
        self.value_reads += 1
        return {"value": 1 if self.value_reads == 1 else _nested(100_000)}.values()


async def _execute_nested(args: Json, result: Json) -> None:
    await tools.execute("nested_from_thread", args, lambda _args: ToolExecutionResult(result))


class TestTools:
    def test_call_and_call_end(self) -> None:
        handle = tools.call("my_tool", {"input": "data"})
        assert isinstance(handle, ToolHandle)
        assert handle.name == "my_tool"
        tools.call_end(handle, ToolExecutionResult({"output": "result"}))

    def test_interpreter_exit_waits_for_result_delivery(self) -> None:
        script = textwrap.dedent(
            """
            import asyncio
            import atexit
            import sys
            import threading

            delivery_finished = threading.Event()

            def report_native_close():
                print("delivered before native close:", delivery_finished.is_set(), flush=True)

            atexit.register(report_native_close)

            from nemo_relay import ToolExecutionResult, _shutdown_default_logging, tools

            MAIN_THREAD = threading.get_ident()
            tool_ran = threading.Event()
            release_delivery = threading.Event()

            def finish_delivery():
                print("finalizing", flush=True)
                sys.setswitchinterval(3600)
                release_delivery.set()

            atexit.unregister(_shutdown_default_logging)
            atexit.register(finish_delivery)
            atexit.register(_shutdown_default_logging)

            class HeldDeliveryLoop(asyncio.SelectorEventLoop):
                def call_soon_threadsafe(self, callback, *args, context=None):
                    hold_delivery = threading.get_ident() != MAIN_THREAD and tool_ran.is_set()
                    if hold_delivery:
                        print("delivery held", flush=True)
                    handle = super().call_soon_threadsafe(callback, *args, context=context)
                    if hold_delivery:
                        release_delivery.wait()
                        print("delivered", flush=True)
                        delivery_finished.set()
                    return handle

            async def lookup(_args):
                tool_ran.set()
                return ToolExecutionResult({"ok": True})

            async def main():
                await tools.execute("lookup_ticket", {"id": "x"}, lookup)

            with asyncio.Runner(loop_factory=HeldDeliveryLoop) as runner:
                runner.run(main())
            print("main done", flush=True)
            """
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.splitlines() == [
            "delivery held",
            "main done",
            "finalizing",
            "delivered",
            "delivered before native close: True",
        ]

    def test_async_call_after_interpreter_shutdown_raises(self) -> None:
        script = textwrap.dedent(
            """
            import asyncio
            import atexit

            def call_after_shutdown():
                from nemo_relay import ToolExecutionResult, tools

                async def lookup(_args):
                    return ToolExecutionResult({"ok": True})

                async def main():
                    try:
                        await tools.execute("lookup_ticket", {"id": "x"}, lookup)
                    except RuntimeError as error:
                        print(error, flush=True)

                asyncio.run(main())

            atexit.register(call_after_shutdown)

            import nemo_relay

            print("main done", flush=True)
            """
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.splitlines() == ["main done", "Python interpreter is shutting down"]

    def test_call_end_preserves_result_annotation(self, subscribed_events: list[Event]) -> None:
        handle = tools.call("manual_annotated_tool", {"input": "data"})
        tools.call_end(
            handle,
            ToolExecutionResult(
                {"output": "result"},
                {"provider": "manual"},
            ),
        )
        subscribers.flush()

        end = _tool_event(subscribed_events, "manual_annotated_tool", "end")
        assert end.data == {"output": "result"}
        assert end.category_profile == {
            "tool_result_annotation": {"provider": "manual"},
        }

    def test_call_with_attributes(self) -> None:
        attrs = ToolAttributes(ToolAttributes.REMOTE)
        handle = tools.call("local_tool", {"x": 1}, attributes=attrs)
        assert handle.name == "local_tool"
        tools.call_end(handle, ToolExecutionResult({"y": 2}))

    def test_call_with_data_metadata(self) -> None:
        handle = tools.call(
            "tool_dm",
            {"arg": 1},
            data={"custom": "info"},
            metadata={"trace_id": "abc123"},
        )
        tools.call_end(handle, ToolExecutionResult("ok"), data={"end_data": True}, metadata={"end_meta": True})

    def test_call_with_parent_handle(self) -> None:
        parent = scope.push("tool_parent", ScopeType.Agent)
        handle = tools.call("child_tool", {}, handle=parent)
        assert handle.parent_uuid == parent.uuid
        tools.call_end(handle, ToolExecutionResult({}))
        scope.pop(parent)

    def test_complete_skill_read_emits_minimal_eager_mark(self, subscribed_events: list[Event]) -> None:
        handle = tools.call("read_file", {"path": "/skills/review/SKILL.md"})
        tools.call_end(handle, ToolExecutionResult({"ok": True}))
        subscribers.flush()

        start = _tool_event(subscribed_events, "read_file", "start")
        mark = next(event for event in subscribed_events if isinstance(event, MarkEvent) and event.name == "skill.load")
        end = _tool_event(subscribed_events, "read_file", "end")
        assert subscribed_events.index(start) < subscribed_events.index(mark) < subscribed_events.index(end)
        assert mark.parent_uuid == start.uuid
        assert mark.data == {"skill_name": "review"}
        assert mark.metadata == {"skill_load_source": "structured_read", "tool_name": "read_file"}


class TestToolsAsync:
    async def test_execute_basic(self) -> None:
        # tools.execute wraps a Python callable; use sync func
        def my_func(args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult({"result": args["x"] * 2})

        result = await tools.execute("double", {"x": 5}, my_func)
        assert result.result == {"result": 10}

    async def test_execute_enforces_argument_depth_limit(self, subscribed_events: list[Event]) -> None:
        at_limit: Json = {"value": _RAW_VALUE_KEY}
        for _ in range(127):
            at_limit = {"n": at_limit}
        received: list[Json] = []

        def record_args(args: Json) -> ToolExecutionResult[Json]:
            received.append(args)
            return ToolExecutionResult("ok")

        with pytest.raises(ValueError, match="maximum JSON nesting depth of 128 containers"):
            await tools.execute("over_depth_limit", {"n": at_limit}, record_args)
        assert not received

        result = await tools.execute("at_depth_limit", at_limit, record_args)
        assert result.result == "ok"
        assert received == [at_limit]

        await subscribers.flush_async()
        start = _tool_event(subscribed_events, "at_depth_limit", "start")
        end = _tool_event(subscribed_events, "at_depth_limit", "end")
        assert start.uuid == end.uuid
        assert not any(
            isinstance(event, ScopeEvent) and event.category == "tool" and event.name == "over_depth_limit"
            for event in subscribed_events
        )

    async def test_execute_uses_first_observed_mapping_values(self) -> None:
        # The top-level dict and the mapping add two containers to this value.
        over_limit: Json = {"value": "second read"}
        for _ in range(126):
            over_limit = {"n": over_limit}

        class ChangingMapping(UserDict[str, Json]):
            reads = 0

            def values(self) -> ValuesView[Json]:
                self.reads += 1
                if self.reads == 1:
                    return super().values()
                return {"n": over_limit}.values()

        def echo(args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult(args)

        mapping = ChangingMapping({"n": "first read"})
        result = await tools.execute("stateful_mapping", {"outer": mapping}, echo)

        assert result.result == {"outer": {"n": "first read"}}
        assert mapping.reads == 1

    @pytest.mark.parametrize(
        "args",
        [
            pytest.param({"obj": _DataclassWithInitVar(1, 2)}, id="dataclass-init-var"),
            pytest.param({"\ud800": 1}, id="lone-surrogate-key"),
        ],
    )
    async def test_execute_raises_plain_value_error_for_unconvertible_arguments(self, args: dict[str, object]) -> None:
        received: list[Json] = []

        def record_args(value: Json) -> ToolExecutionResult[str]:
            received.append(value)
            return ToolExecutionResult("ok")

        with pytest.raises(ValueError, match="^Failed to convert to JSON: ") as error:
            await tools.execute("unconvertible_arguments", args, record_args)

        assert type(error.value) is ValueError
        assert received == []

    async def test_execute_accepts_shared_dataclass_arguments(self) -> None:
        @dataclass
        class Payload:
            value: int

        shared = Payload(1)
        result = await tools.execute(
            "shared_dataclass_arguments",
            {"first": shared, "second": shared},
            lambda args: ToolExecutionResult(args),
        )

        assert result.result == {"first": {"value": 1}, "second": {"value": 1}}

    async def test_execute_rejects_cyclic_arguments(self) -> None:
        cyclic: dict[str, Json] = {}
        cyclic["self"] = cyclic

        with pytest.raises(ValueError, match="circular reference detected"):
            await tools.execute("cyclic_arguments", cyclic, lambda _: pytest.fail("Tool callback ran"))

    @pytest.mark.parametrize("stages", [pytest.param(20, id="recursive"), pytest.param(0, id="nested")])
    async def test_execute_rejects_reserved_raw_value_key(self, stages: int, subscribed_events: list[Event]) -> None:
        raw = "0"
        for _ in range(stages):
            # Each document fits the parser's depth limit on its own.
            raw = "[" * 126 + json.dumps({_RAW_VALUE_KEY: raw}) + "]" * 126
        args: Json = {_RAW_VALUE_KEY: raw} if stages else {"n": [{_RAW_VALUE_KEY: raw}]}
        received: list[Json] = []

        def record_args(value: Json) -> ToolExecutionResult[str]:
            received.append(value)
            return ToolExecutionResult("ok")

        with pytest.raises(
            ValueError, match="^Failed to convert to JSON: reserved RawValue key in tool arguments$"
        ) as error:
            await tools.execute("reserved_raw_value", args, record_args)

        assert type(error.value) is ValueError
        assert received == []
        await subscribers.flush_async()
        assert not any(
            isinstance(event, ScopeEvent) and event.category == "tool" and event.name == "reserved_raw_value"
            for event in subscribed_events
        )

    @pytest.mark.parametrize("callback_kind", ["sync", "async", "returned-awaitable"])
    async def test_execute_isolates_concurrent_callback_contexts(self, callback_kind: str) -> None:
        caller_context = contextvars.ContextVar("tool_execution_owner", default="outside")
        originating_loop = asyncio.get_running_loop()
        callbacks_ready = asyncio.Barrier(2)

        async def execute_caller(owner: str) -> None:
            context_token = caller_context.set(owner)
            propagation = PropagationContext(str(uuid4()), str(uuid4()))
            callback_parents: set[str] = set()

            def observe(expected_context: str) -> None:
                assert caller_context.get() == expected_context
                assert asyncio.get_running_loop() is originating_loop
                observed = capture_propagation_context()
                assert observed.root_uuid == propagation.root_uuid
                assert observed.parent_uuid != propagation.parent_uuid
                callback_parents.add(observed.parent_uuid)
                assert len(callback_parents) == 1
                nested = PropagationContext(str(uuid4()), str(uuid4()))
                with use_scope_stack(create_scope_stack_from_propagation(nested)):
                    assert capture_propagation_context().parent_uuid == nested.parent_uuid
                assert capture_propagation_context().parent_uuid == observed.parent_uuid
                assert capture_propagation_context().root_uuid == observed.root_uuid

            def callback_result(arguments: Json) -> ToolExecutionResult[Json]:
                assert arguments == {"value": 10}
                return ToolExecutionResult({"owner": owner, "value": 10}, annotation={"owner": owner})

            def synchronous(arguments: Json) -> ToolExecutionResult[Json]:
                observe(owner)
                caller_context.set("callback:" + owner)
                return callback_result(arguments)

            async def finish(arguments: Json) -> ToolExecutionResult[Json]:
                await callbacks_ready.wait()
                observe("callback:" + owner)
                return callback_result(arguments)

            def returning_awaitable(arguments: Json) -> Awaitable[ToolExecutionResult[Json]]:
                observe(owner)
                caller_context.set("callback:" + owner)
                return finish(arguments)

            async def asynchronous(arguments: Json) -> ToolExecutionResult[Json]:
                return await returning_awaitable(arguments)

            callback = {
                "sync": synchronous,
                "async": asynchronous,
                "returned-awaitable": returning_awaitable,
            }[callback_kind]
            try:
                with use_scope_stack(create_scope_stack_from_propagation(propagation)):
                    result = await tools.execute("concurrent_context_tool", {"value": 10}, callback)
                    assert result.result == {"owner": owner, "value": 10}
                    assert result.annotation == {"owner": owner}
                    assert caller_context.get() == owner
                    restored = capture_propagation_context()
                    assert restored.parent_uuid == propagation.parent_uuid
                    assert restored.root_uuid == propagation.root_uuid
            finally:
                caller_context.reset(context_token)

        await asyncio.wait_for(asyncio.gather(execute_caller("first"), execute_caller("second")), timeout=3)
        await subscribers.flush_async()

    async def test_execute_rejects_legacy_raw_result(self) -> None:
        with pytest.raises(RuntimeError, match="must return ToolExecutionResult") as error:
            await tools.execute(
                "legacy_raw_result",
                {},
                lambda _args: {"legacy": True},
            )
        assert "ToolExecutionResult(payload), not a raw dict" in str(error.value)
        assert "internal error" not in str(error.value)

    async def test_execute_rejects_cyclic_results_and_remains_usable(self) -> None:
        def cyclic_result(_args: Json) -> ToolExecutionResult[Json]:
            result = {}
            result["self"] = result
            return ToolExecutionResult(result)

        with pytest.raises(RuntimeError, match="circular reference detected"):
            await tools.execute("cyclic_result", {}, cyclic_result)

        async def async_cyclic_result(_args: Json) -> ToolExecutionResult[Json]:
            return cyclic_result(_args)

        with pytest.raises(RuntimeError, match="circular reference detected"):
            await tools.execute("async_cyclic_result", {}, async_cyclic_result)

        cyclic_mapping = UserDict()
        cyclic_mapping["self"] = cyclic_mapping
        with pytest.raises(RuntimeError, match="circular reference detected"):
            await tools.execute("cyclic_mapping", {}, lambda _args: ToolExecutionResult(cyclic_mapping))

        cyclic_sequence = UserList()
        cyclic_sequence.append(cyclic_sequence)
        with pytest.raises(RuntimeError, match="circular reference detected"):
            await tools.execute("cyclic_sequence", {}, lambda _args: ToolExecutionResult(cyclic_sequence))

        @dataclass
        class CyclicDataclass:
            child: object | None = None

        cyclic_dataclass = CyclicDataclass()
        cyclic_dataclass.child = cyclic_dataclass
        with pytest.raises(RuntimeError, match="circular reference detected"):
            await tools.execute("cyclic_dataclass", {}, lambda _args: ToolExecutionResult(cyclic_dataclass))

        result = await tools.execute(
            "post_cycle_result",
            {},
            lambda _args: ToolExecutionResult({"status": "ok"}),
        )
        assert result.result == {"status": "ok"}

    async def test_execute_allows_shared_non_cyclic_results(self) -> None:
        shared = {"value": True}

        result = await tools.execute(
            "shared_result",
            {},
            lambda _args: ToolExecutionResult({"first": shared, "second": shared}),
        )

        assert result.result == {
            "first": {"value": True},
            "second": {"value": True},
        }

    async def test_execute_rejects_json_past_nesting_limit(self) -> None:
        at_limit = _nested(128)
        past_limit = _nested(129)

        accepted = await tools.execute("nested_at_limit", at_limit, lambda _args: ToolExecutionResult(at_limit))
        assert accepted.result == at_limit

        with pytest.raises(ValueError, match="maximum JSON nesting depth"):
            await tools.execute("nested_args", past_limit, lambda _args: ToolExecutionResult({}))
        with pytest.raises(RuntimeError, match="maximum JSON nesting depth"):
            await tools.execute("nested_result", {}, lambda _args: ToolExecutionResult(past_limit))
        with pytest.raises(ValueError, match="maximum JSON nesting depth"):
            await tools.execute("nested_metadata", {}, lambda _args: ToolExecutionResult({}), metadata=past_limit)

        result = await tools.execute("post_nested_result", {}, lambda _args: ToolExecutionResult({"status": "ok"}))
        assert result.result == {"status": "ok"}

    async def test_execute_reads_mapping_result_once(self) -> None:
        mapping = _ShiftingMapping()

        result = await tools.execute("shifting_result", {}, lambda _args: ToolExecutionResult(mapping))

        assert result.result == {"value": 1}
        assert mapping.value_reads == 1

    @pytest.mark.parametrize("position", ["args", "result"])
    async def test_execute_rejects_deeply_nested_json_from_thread(self, position: str) -> None:
        deep = _nested(100_000)

        def execute() -> BaseException | None:
            args, result = (deep, {}) if position == "args" else ({}, deep)
            try:
                asyncio.run(_execute_nested(args, result))
            except (ValueError, RuntimeError) as error:
                return error
            return None

        error = await asyncio.to_thread(execute)

        assert error is not None
        assert "maximum JSON nesting depth" in str(error)

    async def test_execute_returns_string(self) -> None:
        def func(_args: Json) -> ToolExecutionResult[str]:
            return ToolExecutionResult("hello")

        result = await tools.execute("str_tool", {}, func)
        assert result.result == "hello"

    async def test_execute_with_attributes(self) -> None:
        def func(args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult(args)

        attrs = ToolAttributes(ToolAttributes.REMOTE)
        result = await tools.execute(
            "attr_tool",
            {"test": True},
            func,
            attributes=attrs,
        )
        assert result.result["test"] is True

    async def test_execute_async_func(self) -> None:
        """tools.execute should accept async functions."""

        async def my_async_func(args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult({"result": args["x"] + 1})

        result = await tools.execute("async_tool", {"x": 10}, my_async_func)
        assert result.result == {"result": 11}

    async def test_execute_async_func_returns_string(self) -> None:
        async def func(_args: Json) -> ToolExecutionResult[str]:
            return ToolExecutionResult("async_hello")

        result = await tools.execute("async_str_tool", {}, func)
        assert result.result == "async_hello"

    async def test_execute_async_func_with_attributes(self) -> None:
        async def func(args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult(args)

        attrs = ToolAttributes(ToolAttributes.REMOTE)
        result = await tools.execute(
            "async_attr_tool",
            {"key": "value"},
            func,
            attributes=attrs,
        )
        assert result.result["key"] == "value"

    async def test_execute_propagates_tool_call_id_to_lifecycle(self, subscribed_events: list[Event]) -> None:
        result = await tools.execute(
            "managed_tool_call_id",
            {"value": 1},
            lambda args: ToolExecutionResult(args),
            tool_call_id="managed-call-123",
        )
        assert result.result == {"value": 1}

        await subscribers.flush_async()
        lifecycle = [
            event
            for event in subscribed_events
            if isinstance(event, ScopeEvent) and event.name == "managed_tool_call_id"
        ]
        assert [event.scope_category for event in lifecycle] == ["start", "end"]
        assert all(
            event.category_profile is not None and event.category_profile.get("tool_call_id") == "managed-call-123"
            for event in lifecycle
        )

    async def test_execute_failure_emits_end_event(self) -> None:
        events = []
        subscribers.register("py_tool_exec_failure_sub", lambda e: events.append(e))

        raised: list[ValueError] = []

        def failing(_args: Json) -> Never:
            error = ValueError("boom")
            raised.append(error)
            raise error

        with pytest.raises(ValueError, match="boom") as error:
            await tools.execute(
                "failing_tool",
                {"x": 1},
                failing,
                tool_call_id="managed-failure-123",
            )
        assert error.value is raised[0]

        try:
            await subscribers.flush_async()
        finally:
            subscribers.deregister("py_tool_exec_failure_sub")

        assert [e.kind for e in events] == ["scope", "scope"]
        assert all(isinstance(event, ScopeEvent) for event in events)
        assert [e.scope_category for e in events] == ["start", "end"]
        assert all(e.category == "tool" for e in events)
        assert all(
            event.category_profile is not None and event.category_profile.get("tool_call_id") == "managed-failure-123"
            for event in events
        )
        assert events[0].uuid == events[1].uuid
        assert events[1].data is None
        assert events[1].metadata["error.type"] == "application_error"
        assert events[1].metadata["exception.type"] == "ValueError"
        assert events[1].metadata["otel.status_description"] == "boom"

    async def test_execute_propagates_cancelled_error_raised_by_func(self) -> None:
        async def cancelling(_args: Json) -> Never:
            raise asyncio.CancelledError("callback cancelled itself")

        with pytest.raises(asyncio.CancelledError):
            await tools.execute("cancelling_tool", {}, cancelling)

        current = asyncio.current_task()
        assert current is not None and current.cancelling() == 0

    async def test_execute_rewraps_stop_iteration_raised_by_coroutine(self) -> None:
        async def stopping(_args: Json) -> Never:
            raise StopIteration("done")

        with pytest.raises(RuntimeError) as error:
            await tools.execute("stopping_tool", {}, stopping)

        assert isinstance(error.value.__cause__, StopIteration)

    async def test_execute_reraises_with_original_traceback_and_no_chaining(self) -> None:
        def deep() -> Never:
            raise ValueError("deep")

        with pytest.raises(ValueError) as error:
            await tools.execute("deep_tool", {}, lambda _args: deep())

        frames = [frame.name for frame in traceback.extract_tb(error.value.__traceback__)]
        assert "deep" in frames
        assert error.value.__cause__ is None
        assert error.value.__context__ is None


class TestToolGuardrails:
    def test_sanitize_request_guardrail(self) -> None:
        def sanitizer(_name: str, args: Json) -> Json:
            assert isinstance(args, dict)
            args["sanitized"] = True
            return args

        guardrails.register_tool_sanitize_request("py_san_req", 1, sanitizer)

        events = []
        subscribers.register("py_san_req_sub", lambda e: events.append(e))
        handle = tools.call("guarded_tool", {"input": "data"})
        tools.call_end(handle, ToolExecutionResult({}))
        subscribers.flush()
        subscribers.deregister("py_san_req_sub")
        guardrails.deregister_tool_sanitize_request("py_san_req")

        start_events = [e for e in events if isinstance(e, ScopeEvent) and e.category == "tool"]
        assert len(start_events) >= 1

    def test_sanitize_response_guardrail(self) -> None:
        def resp_sanitizer(_name: str, result: Json) -> Json:
            assert isinstance(result, dict)
            result["cleaned"] = True
            return result

        guardrails.register_tool_sanitize_response("py_san_resp", 1, resp_sanitizer)
        handle = tools.call("tool", {})
        tools.call_end(handle, ToolExecutionResult({"output": "raw"}))
        guardrails.deregister_tool_sanitize_response("py_san_resp")

    def test_conditional_execution_guardrail(self) -> None:
        def blocker(_name: str, args: Json) -> str | None:
            assert isinstance(args, dict)
            if args.get("blocked"):
                return "execution blocked"
            return None

        guardrails.register_tool_conditional_execution("py_cond", 1, blocker)
        guardrails.deregister_tool_conditional_execution("py_cond")

    def test_conditional_execution_direct(self) -> None:
        guardrails.register_tool_conditional_execution("py_cond_direct", 1, lambda name, args: "blocked directly")
        with pytest.raises(guardrails.GuardrailRejectedError, match="^guardrail rejected: blocked directly$") as error:
            tools.conditional_execution("direct_tool", {})
        guardrails.deregister_tool_conditional_execution("py_cond_direct")
        assert error.value.reason == "blocked directly"
        assert error.value.tool_name is None
        assert error.value.tool_call_id is None

    def test_conditional_execution_registration_metadata(self) -> None:
        events = []
        subscribers.register("py_cond_metadata_sub", events.append)
        guardrails.register_tool_conditional_execution(
            "py_cond_metadata",
            1,
            lambda name, args: "blocked by policy",
            metadata={"policy.id": "refund-policy", "policy.version": 2},
        )
        try:
            with pytest.raises(guardrails.GuardrailRejectedError):
                tools.conditional_execution("refund", {})
        finally:
            guardrails.deregister_tool_conditional_execution("py_cond_metadata")
            subscribers.flush()
            subscribers.deregister("py_cond_metadata_sub")
        guardrail_metadata = [event.metadata for event in events if event.name == "py_cond_metadata"]
        labels = {"policy.id": "refund-policy", "policy.version": 2}
        # The rejected end event keeps the labels next to the runtime's status keys.
        rejected = {
            **labels,
            "otel.status_code": "ERROR",
            "error.type": "guardrail_rejected",
            "nemo_relay.guardrail.outcome": "rejected",
        }
        assert guardrail_metadata == [labels, rejected]

    def test_conditional_registration_keeps_runtime_error_for_runtime_owner_failures(self) -> None:
        # Only metadata validation raises ValueError. Another binding owning the
        # process still raises RuntimeError, with or without metadata.
        script = textwrap.dedent(
            """
            import os

            from nemo_relay import ScopeType, guardrails, scope, scope_local

            with scope.scope("owner-check", ScopeType.Agent) as handle:
                token = os.environ["NEMO_RELAY_RUNTIME_OWNER"]
                os.environ["NEMO_RELAY_RUNTIME_OWNER"] = (
                    f"pid={os.getpid()};binding=other;version={token.rsplit('version=', 1)[1]}"
                )
                registrations = {
                    "global tool": lambda **kwargs: guardrails.register_tool_conditional_execution(
                        "policy", 1, lambda name, args: None, **kwargs
                    ),
                    "global llm": lambda **kwargs: guardrails.register_llm_conditional_execution(
                        "policy", 1, lambda request: None, **kwargs
                    ),
                    "scope tool": lambda **kwargs: scope_local.register_tool_conditional_execution(
                        handle, "policy", 1, lambda name, args: None, **kwargs
                    ),
                    "scope llm": lambda **kwargs: scope_local.register_llm_conditional_execution(
                        handle, "policy", 1, lambda request: None, **kwargs
                    ),
                }
                for label, register in registrations.items():
                    for kwargs, expected in (
                        ({}, RuntimeError),
                        ({"metadata": {"policy.id": "refund-policy"}}, RuntimeError),
                        ({"metadata": {"error.type": "policy"}}, ValueError),
                    ):
                        try:
                            register(**kwargs)
                        except Exception as error:
                            assert type(error) is expected, (label, kwargs, type(error), error)
                        else:
                            raise AssertionError((label, kwargs, "registered"))
                os.environ["NEMO_RELAY_RUNTIME_OWNER"] = token
            print("ok")
            """
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert completed.returncode == 0, completed.stderr
        assert completed.stdout.splitlines() == ["ok"]

    @pytest.mark.parametrize(
        "metadata",
        [
            "refund-policy",
            ["refund-policy"],
            {"otel.status_code": "ERROR"},
            {"session_id": "s-1"},
            {"agent_kind": "planner"},
            {"request": {"conversation_id": "c-1"}},
        ],
    )
    def test_conditional_execution_registration_metadata_is_validated(self, metadata: Json) -> None:
        with pytest.raises(ValueError, match="conditional guardrail metadata"):
            guardrails.register_tool_conditional_execution(
                "py_cond_invalid_metadata", 1, lambda name, args: None, metadata=metadata
            )
        assert not guardrails.deregister_tool_conditional_execution("py_cond_invalid_metadata")

    def test_duplicate_guardrail_raises(self) -> None:
        guardrails.register_tool_sanitize_request("py_dup_guard", 1, lambda n, a: a)
        with pytest.raises(RuntimeError):
            guardrails.register_tool_sanitize_request("py_dup_guard", 1, lambda n, a: a)
        guardrails.deregister_tool_sanitize_request("py_dup_guard")

    def test_sanitize_request_failure_omits_observability_input(self) -> None:
        events = []
        subscribers.register("py_tool_sanitize_req_sub", lambda event: events.append(event))
        guardrails.register_tool_sanitize_request(
            "py_tool_sanitize_req_fail",
            1,
            lambda name, args: raise_runtime_error("boom"),
        )
        try:
            handle = tools.call("tool_sanitize_req_fail", {"value": 1})
            tools.call_end(handle, ToolExecutionResult({"ok": True}))
        finally:
            guardrails.deregister_tool_sanitize_request("py_tool_sanitize_req_fail")
            subscribers.flush()
            subscribers.deregister("py_tool_sanitize_req_sub")

        start = _tool_event(events, "tool_sanitize_req_fail", "start")
        assert start.data is None

    def test_sanitize_response_invalid_return_omits_observability_output(self) -> None:
        events = []
        subscribers.register("py_tool_sanitize_resp_sub", lambda event: events.append(event))
        guardrails.register_tool_sanitize_response(
            "py_tool_sanitize_resp_bad",
            1,
            cast(guardrails.ToolSanitizeGuardrail, lambda name, result: object()),
        )
        try:
            handle = tools.call("tool_sanitize_resp_bad", {"value": 1})
            tools.call_end(handle, ToolExecutionResult({"ok": True}))
        finally:
            guardrails.deregister_tool_sanitize_response("py_tool_sanitize_resp_bad")
            subscribers.flush()
            subscribers.deregister("py_tool_sanitize_resp_sub")

        end = _tool_event(events, "tool_sanitize_resp_bad", "end")
        assert end.data is None

    def test_deregister_nonexistent(self) -> None:
        assert not guardrails.deregister_tool_sanitize_request("nonexistent")
        assert not guardrails.deregister_tool_sanitize_response("nonexistent")
        assert not guardrails.deregister_tool_conditional_execution("nonexistent")


class TestToolGuardrailsAsync:
    async def test_async_conditional_runs_on_originating_loop(self) -> None:
        originating_loop = asyncio.get_running_loop()

        async def allow(_name, _args) -> None:
            await asyncio.sleep(0)
            assert asyncio.get_running_loop() is originating_loop
            return None

        guardrails.register_tool_conditional_execution("py_async_conditional_loop", 1, allow)
        try:
            result = await tools.execute("allowed_tool", {}, lambda args: ToolExecutionResult(args))
        finally:
            guardrails.deregister_tool_conditional_execution("py_async_conditional_loop")

        assert result.result == {}

    async def test_manual_async_sanitizers_publish_transformed_payloads_and_can_flush(self) -> None:
        events = []
        request_flushed = False
        response_flushed = False

        async def sanitize_request(name, args):
            nonlocal request_flushed
            await asyncio.sleep(0)
            subscribers.flush()
            request_flushed = True
            return {**args, "request_sanitized": True}

        async def sanitize_response(name, response):
            nonlocal response_flushed
            await asyncio.sleep(0)
            subscribers.flush()
            response_flushed = True
            return {**response, "response_sanitized": True}

        subscribers.register("py_manual_tool_flush_subscriber", events.append)
        guardrails.register_tool_sanitize_request("py_manual_tool_flush_request", 1, sanitize_request)
        guardrails.register_tool_sanitize_response("py_manual_tool_flush_response", 1, sanitize_response)
        try:
            handle = tools.call("py_manual_tool_flush", {"original": True})
            tools.call_end(handle, ToolExecutionResult({"ok": True}))
            await asyncio.wait_for(subscribers.flush_async(), timeout=2)
        finally:
            guardrails.deregister_tool_sanitize_request("py_manual_tool_flush_request")
            guardrails.deregister_tool_sanitize_response("py_manual_tool_flush_response")
            subscribers.deregister("py_manual_tool_flush_subscriber")

        assert request_flushed
        assert response_flushed
        assert _tool_event(events, "py_manual_tool_flush", "start").data == {
            "original": True,
            "request_sanitized": True,
        }
        assert _tool_event(events, "py_manual_tool_flush", "end").data == {
            "ok": True,
            "response_sanitized": True,
        }

    async def test_conditional_blocks_execution(self) -> None:
        callback_invocations = 0

        def rejected_callback(_arguments: Json) -> ToolExecutionResult[Json]:
            nonlocal callback_invocations
            callback_invocations += 1
            return ToolExecutionResult({"should": "not reach"})

        guardrails.register_tool_conditional_execution(
            "py_async_blocker", 1, lambda name, arguments: "blocked by policy"
        )
        try:
            with pytest.raises(guardrails.GuardrailRejectedError) as error:
                await tools.execute("blocked_tool", {}, rejected_callback, tool_call_id="call-7")
            assert callback_invocations == 0
        finally:
            guardrails.deregister_tool_conditional_execution("py_async_blocker")
        # Existing ``except RuntimeError`` handlers still catch rejections.
        assert isinstance(error.value, RuntimeError)
        assert str(error.value) == "guardrail rejected: blocked by policy"
        assert error.value.reason == "blocked by policy"
        assert error.value.tool_name == "blocked_tool"
        assert error.value.tool_call_id == "call-7"
        error.value.add_note("handled by caller")
        restored = pickle.loads(pickle.dumps(error.value))
        assert (str(restored), restored.reason, restored.tool_name, restored.tool_call_id) == (
            "guardrail rejected: blocked by policy",
            "blocked by policy",
            "blocked_tool",
            "call-7",
        )
        assert restored.__notes__ == ["handled by caller"]

    async def test_conditional_rejection_falls_back_to_runtime_error(self, monkeypatch: pytest.MonkeyPatch) -> None:
        """The binding still raises RuntimeError when it cannot build GuardrailRejectedError."""
        monkeypatch.delattr(guardrails, "GuardrailRejectedError")
        guardrails.register_tool_conditional_execution(
            "py_async_fallback_blocker", 1, lambda name, arguments: "blocked by policy"
        )
        try:
            with pytest.raises(RuntimeError) as error:
                await tools.execute("blocked_tool", {}, lambda _arguments: ToolExecutionResult({}))
        finally:
            guardrails.deregister_tool_conditional_execution("py_async_fallback_blocker")
        assert type(error.value) is RuntimeError
        assert str(error.value) == "guardrail rejected: blocked by policy"

    async def test_conditional_execution_direct_rejects_inside_event_loop(self) -> None:
        """Inside an event loop, the standalone helper returns a future that raises the typed rejection."""
        guardrails.register_tool_conditional_execution(
            "py_async_cond_direct", 1, lambda name, arguments: "blocked directly"
        )
        try:
            pending = tools.conditional_execution("direct_tool", {})
            assert asyncio.isfuture(pending)
            with pytest.raises(
                guardrails.GuardrailRejectedError, match="^guardrail rejected: blocked directly$"
            ) as error:
                await pending
        finally:
            guardrails.deregister_tool_conditional_execution("py_async_cond_direct")
        assert error.value.reason == "blocked directly"
        assert error.value.tool_name is None
        assert error.value.tool_call_id is None


class TestToolIntercepts:
    def test_request_intercept_register_deregister(self) -> None:
        intercepts.register_tool_request("py_req_int", 1, False, lambda n, a: a)
        assert intercepts.deregister_tool_request("py_req_int")
        assert not intercepts.deregister_tool_request("py_req_int")

    def test_request_intercepts_direct(self) -> None:
        def intercept_fn(name, args):
            args["direct"] = True
            return args

        intercepts.register_tool_request("py_req_int_direct", 1, False, intercept_fn)
        transformed = tools.request_intercepts("direct_tool", {"input": True})
        intercepts.deregister_tool_request("py_req_int_direct")

        assert not isinstance(transformed, Awaitable)
        assert transformed == {"input": True, "direct": True}

    def test_execution_intercept_register_deregister(self) -> None:
        intercepts.register_tool_execution(
            "py_exec_int",
            1,
            lambda context, next_call: ToolExecutionInterceptOutcome({"intercepted": True}),
        )
        assert intercepts.deregister_tool_execution("py_exec_int")

    async def test_execution_intercept_next_raises_original_exception(self) -> None:
        class ToolFailure(ValueError):
            pass

        raised: list[ToolFailure] = []
        seen: list[BaseException] = []

        def failing(_args: Json) -> Never:
            error = ToolFailure("boom")
            raised.append(error)
            raise error

        async def observing_intercept(context, next_call):
            try:
                return await next_call(context.args)
            except ToolFailure as error:
                seen.append(error)
                raise

        intercepts.register_tool_execution("py_exec_next_raise", 1, observing_intercept)
        try:
            with pytest.raises(ToolFailure, match="boom") as error:
                await tools.execute("next_raise_tool", {"x": 1}, failing)
        finally:
            assert intercepts.deregister_tool_execution("py_exec_next_raise")

        assert seen == raised
        assert error.value is raised[0]

    async def test_execution_intercept_receives_tool_call_id(self) -> None:
        seen = {}

        async def context_intercept(context, next_call):
            seen["tool_name"] = context.tool_name
            seen["tool_call_id"] = context.tool_call_id
            seen["arguments"] = context.args
            downstream = await next_call(context.args)
            return ToolExecutionInterceptOutcome(downstream.result)

        intercepts.register_tool_execution("py_exec_ctx", 1, context_intercept)
        try:
            result = await tools.execute(
                "ctx_tool",
                {"value": 42},
                lambda args: ToolExecutionResult(args),
                tool_call_id="call-abc123",
            )
        finally:
            assert intercepts.deregister_tool_execution("py_exec_ctx")

        assert result.result == {"value": 42}
        assert seen["tool_name"] == "ctx_tool"
        assert seen["tool_call_id"] == "call-abc123"
        assert seen["arguments"] == {"value": 42}

    async def test_execution_context_is_private_copied_and_not_inherited(self, subscribed_events) -> None:
        seen = []
        host = {"data": {"review": {"state": "host-only-sentinel"}}}

        async def outer(context, next_call):
            if context.tool_name == "execution_context_parent":
                assert context.execution_context == {"data": {"review": {"state": "host-only-sentinel"}}}
                context.execution_context["data"]["review"]["state"] = "changed"
                await tools.execute("execution_context_nested", {}, lambda args: ToolExecutionResult(args))
            downstream = await next_call(context.args)
            return ToolExecutionInterceptOutcome(downstream.result)

        async def inner(context, next_call):
            seen.append((context.tool_name, context.execution_context))
            downstream = await next_call({**context.args, "rewritten": True})
            return ToolExecutionInterceptOutcome(downstream.result)

        intercepts.register_tool_execution("py_execution_context_outer", 1, outer)
        intercepts.register_tool_execution("py_execution_context_inner", 2, inner)
        try:
            pending = tools.execute(
                "execution_context_parent", {"value": 1}, lambda args: ToolExecutionResult(args), execution_context=host
            )
            host["data"]["review"]["state"] = "changed-by-caller"
            result = await pending
            await tools.execute("execution_context_omitted", {}, lambda args: ToolExecutionResult(args))
            assert result.result == {"value": 1, "rewritten": True}
            assert seen == [
                ("execution_context_nested", None),
                ("execution_context_parent", {"data": {"review": {"state": "host-only-sentinel"}}}),
                ("execution_context_omitted", None),
            ]
            await subscribers.flush_async()
            assert all("host-only-sentinel" not in event.to_json() for event in subscribed_events)
        finally:
            assert intercepts.deregister_tool_execution("py_execution_context_outer")
            assert intercepts.deregister_tool_execution("py_execution_context_inner")

    @pytest.mark.parametrize(
        "execution_context",
        [[], "text", 1, True, {"data": None}, {"data": []}, {"unexpected": 1}, {"data": {"value": "x" * 16384}}],
    )
    async def test_invalid_execution_context_rejected_before_callbacks(self, execution_context) -> None:
        calls = []

        async def observing(context, next_call):
            calls.append("intercept")
            downstream = await next_call(context.args)
            return ToolExecutionInterceptOutcome(downstream.result)

        intercepts.register_tool_execution("py_invalid_execution_context", 1, observing)
        try:
            with pytest.raises((RuntimeError, ValueError, TypeError)):
                await tools.execute(
                    "invalid_context",
                    {},
                    lambda args: calls.append("tool") or ToolExecutionResult(args),
                    execution_context=execution_context,
                )
            assert calls == []
        finally:
            assert intercepts.deregister_tool_execution("py_invalid_execution_context")

    @pytest.mark.parametrize("supplied", [None, {}, {"data": {}}])
    async def test_execution_context_preserves_absent_and_empty_data(self, supplied) -> None:
        seen = []

        async def observing(context, next_call):
            seen.append(context.execution_context)
            downstream = await next_call(context.args)
            return ToolExecutionInterceptOutcome(downstream.result)

        intercepts.register_tool_execution("py_empty_data_context", 1, observing)
        try:
            await tools.execute("empty_context", {}, lambda args: ToolExecutionResult(args), execution_context=supplied)
            assert seen == [supplied]
        finally:
            assert intercepts.deregister_tool_execution("py_empty_data_context")

    async def test_application_data_is_opaque_and_roundtrips(self) -> None:
        supplied = ApplicationExecutionContext(
            data={
                "host_approval": {"decision": "application-defined", "version": 2},
                "com.example.request": {"id": "request-123"},
            }
        )
        seen = []

        async def observing(context, next_call):
            seen.append(context.execution_context)
            downstream = await next_call(context.args)
            return ToolExecutionInterceptOutcome(downstream.result)

        intercepts.register_tool_execution("py_standard_context", 1, observing)
        try:
            await tools.execute(
                "standard_context", {}, lambda args: ToolExecutionResult(args), execution_context=supplied
            )
            assert seen == [supplied]
        finally:
            assert intercepts.deregister_tool_execution("py_standard_context")

    @pytest.mark.parametrize(
        "invalid", [{"host_approval": {}}, {"data": {}, "extra": 1}, {"data": None}, {"data": []}, {"data": 1}]
    )
    async def test_concrete_context_rejects_unknown_fields_and_nonobject_data(self, invalid) -> None:
        calls = []
        with pytest.raises(ValueError, match=_CONTEXT_SCHEMA_MISMATCH):
            await tools.execute(
                "invalid_context",
                {},
                lambda args: calls.append(args) or ToolExecutionResult(args),
                execution_context=invalid,
            )
        assert not calls

    async def test_deep_execution_context_rejected_before_recursive_conversion(self) -> None:
        supplied = {}
        for _ in range(2_000):
            supplied = {"child": supplied}
        with pytest.raises(ValueError, match="64 container levels"):
            await tools.execute("deep_context", {}, lambda args: ToolExecutionResult(args), execution_context=supplied)

    async def test_context_resource_budget_checks_serialized_bytes_before_callbacks(self) -> None:
        import json

        overhead_bytes = len(json.dumps({"data": {"value": ""}}, separators=(",", ":")).encode("utf-8"))
        boundary = {"data": {"value": "x" * (16_384 - overhead_bytes)}}
        callback_calls = []

        async def observing(context, next_call):
            callback_calls.append("intercept")
            downstream = await next_call(context.args)
            return ToolExecutionInterceptOutcome(downstream.result)

        def execute(arguments):
            callback_calls.append("tool")
            return ToolExecutionResult(arguments)

        intercepts.register_tool_execution("context-resource-budget-bytes", 1, observing)
        try:
            result = await tools.execute("boundary", {"value": 1}, execute, execution_context=boundary)
            assert result.result == {"value": 1}
            assert callback_calls == ["intercept", "tool"]
            callback_calls.clear()
            for supplied in (
                {"data": {"value": boundary["data"]["value"] + "x"}},
                {"data": {"value": "\0" * 3_000}},
            ):
                with pytest.raises(ValueError, match="execution context"):
                    await tools.execute("over-budget", {}, execute, execution_context=supplied)
                assert callback_calls == []
            arguments = {"value": "x" * 20_000}
            result = await tools.execute("ordinary-arguments", arguments, execute)
            assert result.result == arguments
            assert callback_calls == ["intercept", "tool"]
        finally:
            assert intercepts.deregister_tool_execution("context-resource-budget-bytes")

    async def test_context_resource_budget_bounds_shared_container_expansion(self) -> None:
        class CountedList(list):
            expanded_visits = 0

            def __getitem__(self, index):
                type(self).expanded_visits += 1
                if type(self).expanded_visits > 16_384:
                    raise AssertionError("context traversal exceeded its resource budget")
                return super().__getitem__(index)

        shared = CountedList([None, None])
        await tools.execute(
            "small-shared-context",
            {},
            lambda arguments: ToolExecutionResult(arguments),
            execution_context={"data": {"value": [shared, shared]}},
        )
        supplied = None
        for _ in range(18):
            supplied = CountedList([supplied, supplied])
        CountedList.expanded_visits = 0
        callback_calls = []
        with pytest.raises(ValueError, match="16384 serialized bytes"):
            await tools.execute(
                "large-shared-context",
                {},
                lambda arguments: callback_calls.append("tool") or ToolExecutionResult(arguments),
                execution_context={"data": {"value": supplied}},
            )
        assert 0 < CountedList.expanded_visits <= 16_384
        assert callback_calls == []

    @pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
    async def test_context_conversion_refuses_nonfinite_numbers_before_callbacks(self, invalid) -> None:
        calls = []

        async def observe(context, next_call):
            calls.append("intercept")
            downstream = await next_call(context.args)
            return ToolExecutionInterceptOutcome(downstream.result)

        def execute(arguments):
            calls.append("tool")
            return ToolExecutionResult(arguments)

        intercepts.register_tool_execution("finite-context-conversion", 1, observe)
        try:
            with pytest.raises(ValueError, match=_CONTEXT_SCHEMA_MISMATCH):
                await tools.execute("invalid-number", {}, execute, execution_context={"data": {"value": invalid}})
            assert calls == []
            await tools.execute("valid-after-number", {}, execute, execution_context={"data": {"value": None}})
            assert calls == ["intercept", "tool"]
        finally:
            assert intercepts.deregister_tool_execution("finite-context-conversion")

    @pytest.mark.parametrize("invalid", [b"not-json", bytearray(b"not-json")])
    async def test_context_conversion_retains_binary_value_refusal(self, invalid) -> None:
        calls = []
        with pytest.raises(ValueError, match=_CONTEXT_SCHEMA_MISMATCH):
            await tools.execute(
                "binary-context",
                {},
                lambda arguments: calls.append(arguments) or ToolExecutionResult(arguments),
                execution_context={"data": {"value": invalid}},
            )
        assert calls == []

    async def test_context_conversion_copies_python_values_as_json(self) -> None:
        @dataclass
        class Point:
            x: int

        seen: list[ApplicationExecutionContext | None] = []

        async def observing(
            context: ToolExecutionContext,
            next_call: Callable[[Json], Awaitable[ToolExecutionResult[Json]]],
        ) -> ToolExecutionInterceptOutcome:
            seen.append(context.execution_context)
            downstream = await next_call(context.args)
            return ToolExecutionInterceptOutcome(downstream.result)

        escaped = '"\\\b\f\n\r\t'
        intercepts.register_tool_execution("py_context_python_values", 1, observing)
        try:
            await tools.execute(
                "python-values-context",
                {},
                lambda arguments: ToolExecutionResult(arguments),
                execution_context={
                    "data": {
                        "number": 1.5,
                        "escaped": escaped,
                        "set": {1},
                        "frozenset": frozenset({2}),
                        "dataclass": Point(3),
                    }
                },
            )
        finally:
            assert intercepts.deregister_tool_execution("py_context_python_values")
        assert seen == [
            {"data": {"number": 1.5, "escaped": escaped, "set": [1], "frozenset": [2], "dataclass": {"x": 3}}}
        ]

    @pytest.mark.parametrize(
        "invalid",
        [
            pytest.param({"value": "\ud800"}, id="unpaired-surrogate-value"),
            pytest.param({"\udc00": 1}, id="unpaired-surrogate-key"),
            pytest.param({1: "value"}, id="non-string-key"),
            pytest.param({"value": 2**70}, id="large-integer"),
            pytest.param({"value": object()}, id="unsupported-type"),
            pytest.param({"value": _DataclassWithInitVar(1, 2)}, id="dataclass-init-var"),
        ],
    )
    async def test_context_conversion_refuses_non_json_values(self, invalid: object) -> None:
        calls: list[Json] = []
        with pytest.raises(ValueError, match=_CONTEXT_SCHEMA_MISMATCH):
            await tools.execute(
                "non-json-context",
                {},
                lambda arguments: calls.append(arguments) or ToolExecutionResult(arguments),
                execution_context={"data": invalid},
            )
        assert calls == []

    async def test_context_conversion_snapshots_each_sequence_value_once(self) -> None:
        class ChangingList(list):
            reads = 0

            def __getitem__(self, index):
                self.reads += 1
                return None if self.reads == 1 else [None] * 20_000

        class UnreadLargeList(list):
            def __getitem__(self, index):
                raise AssertionError("oversized child must be refused before reading its items")

        source = ChangingList([None])
        seen = []

        async def observe(context, next_call):
            seen.append(context.execution_context)
            downstream = await next_call(context.args)
            return ToolExecutionInterceptOutcome(downstream.result)

        intercepts.register_tool_execution("single-pass-context-conversion", 1, observe)
        try:
            await tools.execute(
                "changing-context",
                {},
                lambda value: ToolExecutionResult(value),
                execution_context={"data": {"value": source}},
            )
            assert source.reads == 1
            assert seen == [{"data": {"value": [None]}}]
            with pytest.raises(ValueError, match="16384 serialized bytes"):
                await tools.execute(
                    "oversized-child",
                    {},
                    lambda _: pytest.fail("tool must stay uncalled"),
                    execution_context={"data": {"value": [UnreadLargeList([None] * 20_000)]}},
                )
            assert len(seen) == 1
        finally:
            assert intercepts.deregister_tool_execution("single-pass-context-conversion")

    async def test_execution_intercept_tool_call_id_is_none_when_absent(self) -> None:
        seen = {}

        async def context_intercept(context, next_call):
            seen["tool_call_id"] = context.tool_call_id
            downstream = await next_call(context.args)
            return ToolExecutionInterceptOutcome(downstream.result)

        intercepts.register_tool_execution("py_exec_ctx_none", 1, context_intercept)
        try:
            await tools.execute("plain_tool", {}, lambda args: ToolExecutionResult(args))
        finally:
            assert intercepts.deregister_tool_execution("py_exec_ctx_none")

        assert seen["tool_call_id"] is None

    def test_duplicate_intercept_raises(self) -> None:
        intercepts.register_tool_request("py_dup_int", 1, False, lambda n, a: a)
        with pytest.raises(RuntimeError):
            intercepts.register_tool_request("py_dup_int", 1, False, lambda n, a: a)
        intercepts.deregister_tool_request("py_dup_int")

    def test_request_intercept_raises_on_exception(self) -> None:
        intercepts.register_tool_request("py_req_raise", 1, False, lambda n, a: raise_runtime_error("boom"))
        try:
            with pytest.raises(RuntimeError, match="^boom$"):
                tools.request_intercepts("raise_tool", {"value": 1})
        finally:
            intercepts.deregister_tool_request("py_req_raise")

    def test_request_intercept_raises_original_exception_outside_event_loop(self) -> None:
        class InterceptFailure(ValueError):
            pass

        raised: list[InterceptFailure] = []

        def failing(_name, _args) -> Never:
            error = InterceptFailure("boom")
            raised.append(error)
            raise error

        intercepts.register_tool_request("py_req_raise_original", 1, False, failing)
        try:
            with pytest.raises(InterceptFailure, match="^boom$") as error:
                tools.request_intercepts("raise_tool", {"value": 1})
        finally:
            intercepts.deregister_tool_request("py_req_raise_original")

        assert error.value is raised[0]

    def test_request_intercept_propagates_system_exit_outside_event_loop(self) -> None:
        def exiting(_name, _args) -> Never:
            raise SystemExit(3)

        intercepts.register_tool_request("py_req_system_exit", 1, False, exiting)
        try:
            with pytest.raises(SystemExit) as error:
                tools.request_intercepts("exit_tool", {})
        finally:
            intercepts.deregister_tool_request("py_req_system_exit")

        assert error.value.code == 3

    def test_request_intercept_raises_on_unserializable_return(self) -> None:
        intercepts.register_tool_request(
            "py_req_bad_return",
            1,
            False,
            cast(intercepts.ToolRequestIntercept, lambda n, a: object()),
        )
        try:
            with pytest.raises(RuntimeError, match="unsupported type object"):
                tools.request_intercepts("bad_return_tool", {"value": 1})
        finally:
            intercepts.deregister_tool_request("py_req_bad_return")


class TestToolInterceptsAsync:
    def test_loop_shutdown_cancels_pending_middleware_without_unraisable_errors(self, capsys) -> None:
        started = asyncio.Event()

        async def request_intercept(_name, args):
            started.set()
            await asyncio.Event().wait()
            return args

        async def scenario() -> None:
            execution = asyncio.ensure_future(
                tools.execute("shutdown_tool", {}, lambda args: ToolExecutionResult(args))
            )
            # Shut down only once middleware is awaiting, rather than racing
            # native scheduling on slower runners.
            await asyncio.wait_for(started.wait(), timeout=5)
            assert not execution.done()

        intercepts.register_tool_request("py_tool_shutdown_request", 1, False, request_intercept)
        try:
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                asyncio.run(scenario())
                gc.collect()
        finally:
            intercepts.deregister_tool_request("py_tool_shutdown_request")

        diagnostics = capsys.readouterr().err + "\n".join(str(item.message) for item in caught)
        assert "Event loop is closed" not in diagnostics
        assert "Task was destroyed but it is pending" not in diagnostics
        assert "was never awaited" not in diagnostics

    async def test_cancelling_conditional_guardrail_closes_guardrail_scope(self) -> None:
        started = asyncio.Event()
        cancelled = asyncio.Event()
        events: list[Event] = []

        async def conditional(_name, _args) -> None:
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise

        guardrails.register_tool_conditional_execution("py_tool_cancel_conditional", 1, conditional)
        subscribers.register("py_tool_cancel_conditional_events", events.append)
        try:
            execution = asyncio.ensure_future(
                tools.execute("cancel_conditional_tool", {}, lambda x: ToolExecutionResult(x))
            )
            await asyncio.wait_for(started.wait(), timeout=1)
            execution.cancel()
            with pytest.raises(asyncio.CancelledError):
                await execution
            await asyncio.wait_for(cancelled.wait(), timeout=1)
            await subscribers.flush_async()
        finally:
            guardrails.deregister_tool_conditional_execution("py_tool_cancel_conditional")
            subscribers.deregister("py_tool_cancel_conditional_events")

        guardrail_lifecycle = [
            event.scope_category
            for event in events
            if isinstance(event, ScopeEvent) and event.name == "py_tool_cancel_conditional"
        ]
        assert guardrail_lifecycle == ["start", "end"]

    async def test_cancelling_execute_cancels_pending_request_intercept(self) -> None:
        started = asyncio.Event()
        cancelled = asyncio.Event()
        provider_calls: list[dict] = []

        async def request_intercept(_name, args):
            started.set()
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                cancelled.set()
                raise
            return args

        def provider(args):
            provider_calls.append(args)
            return ToolExecutionResult(args)

        intercepts.register_tool_request("py_tool_cancel_request", 1, False, request_intercept)
        try:
            execution = asyncio.ensure_future(tools.execute("cancel_request_tool", {}, provider))
            await asyncio.wait_for(started.wait(), timeout=1)
            execution.cancel()
            with pytest.raises(asyncio.CancelledError):
                await execution
            await asyncio.wait_for(cancelled.wait(), timeout=1)
        finally:
            intercepts.deregister_tool_request("py_tool_cancel_request")

        assert provider_calls == []

    async def test_cancelling_execute_cancels_pending_execution_intercept(self) -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        cancelled = asyncio.Event()
        provider_calls: list[dict] = []
        events: list[Event] = []

        async def middleware(context, next_call):
            started.set()
            try:
                await release.wait()
                downstream = await next_call(context.args)
                return ToolExecutionInterceptOutcome(
                    downstream.result,
                    annotation=downstream.annotation,
                )
            except asyncio.CancelledError:
                cancelled.set()
                raise

        def provider(args):
            provider_calls.append(args)
            return ToolExecutionResult(args)

        intercepts.register_tool_execution("py_tool_cancel_intercept", 1, middleware)
        subscribers.register("py_tool_cancel_events", events.append)
        try:
            execution = asyncio.ensure_future(
                tools.execute(
                    "cancel_tool",
                    {"ok": True},
                    provider,
                    tool_call_id="managed-cancel-123",
                )
            )
            await asyncio.wait_for(started.wait(), timeout=1)
            execution.cancel()
            with pytest.raises(asyncio.CancelledError):
                await execution
            await asyncio.wait_for(cancelled.wait(), timeout=1)
            await subscribers.flush_async()
        finally:
            release.set()
            intercepts.deregister_tool_execution("py_tool_cancel_intercept")
            subscribers.deregister("py_tool_cancel_events")

        assert provider_calls == []
        lifecycle = [event for event in events if isinstance(event, ScopeEvent) and event.name == "cancel_tool"]
        assert [event.scope_category for event in lifecycle] == ["start", "end"]
        assert all(
            event.category_profile is not None and event.category_profile.get("tool_call_id") == "managed-cancel-123"
            for event in lifecycle
        )

    async def test_sync_middleware_preserves_async_caller_context(self) -> None:
        request_id = contextvars.ContextVar("tool_middleware_request_id", default="registration")
        observed: list[tuple[str, str]] = []

        def conditional(_name, _args) -> None:
            observed.append(("conditional", request_id.get()))
            return None

        def request_intercept(_name, args):
            observed.append(("request", request_id.get()))
            return args

        def execution_intercept(context, _next_call):
            observed.append(("execution", request_id.get()))
            return ToolExecutionInterceptOutcome(context.args)

        guardrails.register_tool_conditional_execution("py_tool_context_conditional", 1, conditional)
        intercepts.register_tool_request("py_tool_context_request", 1, False, request_intercept)
        intercepts.register_tool_execution("py_tool_context_execution", 1, execution_intercept)
        token = request_id.set("emitter")
        try:
            result = await tools.execute("context_tool", {"ok": True}, lambda args: ToolExecutionResult(args))
            assert result.result == {"ok": True}
            await resolve_async_result(tools.conditional_execution("context_tool_standalone", {}))
            assert await resolve_async_result(tools.request_intercepts("context_tool_standalone", {"ok": True})) == {
                "ok": True
            }
        finally:
            request_id.reset(token)
            intercepts.deregister_tool_execution("py_tool_context_execution")
            intercepts.deregister_tool_request("py_tool_context_request")
            guardrails.deregister_tool_conditional_execution("py_tool_context_conditional")

        assert observed == [
            ("conditional", "emitter"),
            ("request", "emitter"),
            ("execution", "emitter"),
            ("conditional", "emitter"),
            ("request", "emitter"),
        ]

    async def test_async_request_intercept_runs_on_originating_loop(self) -> None:
        originating_loop = asyncio.get_running_loop()

        async def intercept_fn(_name, args):
            await asyncio.sleep(0)
            assert asyncio.get_running_loop() is originating_loop
            return {**args, "intercepted": True}

        intercepts.register_tool_request("py_async_request_loop", 1, False, intercept_fn)
        try:
            result = await tools.execute("intercepted_tool", {}, lambda args: ToolExecutionResult(args))
        finally:
            intercepts.deregister_tool_request("py_async_request_loop")

        assert result.result == {"intercepted": True}

    async def test_request_intercept_modifies_args(self) -> None:
        def intercept_fn(name, args):
            args["intercepted"] = True
            return args

        intercepts.register_tool_request("py_req_mod", 1, False, intercept_fn)

        def func(args):
            return ToolExecutionResult(args)

        result = await tools.execute("intercepted_tool", {"original": True}, func)
        assert result.result["original"] is True
        assert result.result["intercepted"] is True

        intercepts.deregister_tool_request("py_req_mod")

    async def test_execution_intercept_replaces_func(self) -> None:
        intercepts.register_tool_execution(
            "py_exec_replace",
            1,
            lambda context, next_call: ToolExecutionInterceptOutcome({"from_intercept": True}),
        )

        def original_func(args):
            return ToolExecutionResult({"from_original": True})

        result = await tools.execute("replaced_tool", {}, original_func)
        assert result.result["from_intercept"] is True
        assert "from_original" not in result.result

        intercepts.deregister_tool_execution("py_exec_replace")

    async def test_execution_intercept_can_await_next(self) -> None:
        events = []

        async def middleware(context, next_call):
            downstream = await next_call({"value": context.args["value"] + 1})
            result = dict(downstream.result)
            result["from_intercept"] = True
            return ToolExecutionInterceptOutcome(
                result,
                [PendingMarkSpec("python.tool.execution")],
                annotation=downstream.annotation,
            )

        intercepts.register_tool_execution("py_exec_next", 1, middleware)
        subscribers.register("py_exec_mark_sub", lambda event: events.append(event))

        def original(args):
            return ToolExecutionResult({"value": args["value"] * 2}, {"source": "provider"})

        try:
            result = await tools.execute("next_tool", {"value": 2}, original)
            assert result.result == {"value": 6, "from_intercept": True}
            assert result.annotation == {"source": "provider"}
            await subscribers.flush_async()
            start = _tool_event(events, "next_tool", "start")
            end = _tool_event(events, "next_tool", "end")
            assert end.category_profile == {
                "tool_result_annotation": {"source": "provider"},
            }
            mark = next(
                event for event in events if isinstance(event, MarkEvent) and event.name == "python.tool.execution"
            )
            assert mark.parent_uuid == start.uuid
            assert events.index(end) < events.index(mark)
        finally:
            intercepts.deregister_tool_execution("py_exec_next")
            subscribers.deregister("py_exec_mark_sub")

    async def test_execution_intercept_rejects_detached_next_after_settlement(self) -> None:
        release_late_next = asyncio.Event()
        late_task: asyncio.Task[dict] | None = None
        provider_calls: list[dict] = []

        async def middleware(context, next_call):
            nonlocal late_task

            async def invoke_late():
                await release_late_next.wait()
                return await next_call(context.args)

            late_task = asyncio.create_task(invoke_late())
            return ToolExecutionInterceptOutcome({"source": "intercept"})

        def provider(args):
            provider_calls.append(args)
            return ToolExecutionResult(args)

        intercepts.register_tool_execution("py_exec_late_next", 1, middleware)
        try:
            result = await tools.execute("late_next_tool", {"value": 1}, provider)
            assert result.result == {"source": "intercept"}
            assert late_task is not None
            release_late_next.set()
            with pytest.raises(RuntimeError, match="execution continuation is no longer active"):
                await late_task
        finally:
            release_late_next.set()
            if late_task is not None and not late_task.done():
                late_task.cancel()
            intercepts.deregister_tool_execution("py_exec_late_next")

        assert provider_calls == []

    async def test_execution_intercept_isolates_concurrent_next_scope_branches(self) -> None:
        both_pushed = asyncio.Event()
        pushed = 0

        async def middleware(_context, next_call):
            first, second = await asyncio.gather(
                next_call({"branch": "first"}),
                next_call({"branch": "second"}),
            )
            return ToolExecutionInterceptOutcome([first.result, second.result])

        async def provider(args):
            nonlocal pushed
            handle = scope.push(f"python-next-{args['branch']}", ScopeType.Custom)
            try:
                pushed += 1
                if pushed == 2:
                    both_pushed.set()
                await both_pushed.wait()
                if args["branch"] == "first":
                    await asyncio.sleep(0)
                assert scope.get_handle().uuid == handle.uuid
                return ToolExecutionResult(args)
            finally:
                scope.pop(handle)

        intercepts.register_tool_execution("py_exec_concurrent_next_scopes", 1, middleware)
        try:
            result = await tools.execute("concurrent_next_tool", {}, provider)
            assert result.result == [{"branch": "first"}, {"branch": "second"}]
        finally:
            intercepts.deregister_tool_execution("py_exec_concurrent_next_scopes")

    async def test_execution_next_honors_concurrent_scope_stack_replacements(self) -> None:
        first_stack = create_scope_stack()
        second_stack = create_scope_stack()
        both_entered = asyncio.Event()
        entered = 0
        with use_scope_stack(first_stack):
            first_scope = scope.get_handle().uuid
        with use_scope_stack(second_stack):
            second_scope = scope.get_handle().uuid

        async def middleware(_context, next_call):
            async def invoke(stack, branch):
                nonlocal entered
                with use_scope_stack(stack):
                    entered += 1
                    if entered == 2:
                        both_entered.set()
                    await both_entered.wait()
                    await asyncio.sleep(0)
                    return await next_call({"branch": branch})

            first, second = await asyncio.gather(
                invoke(first_stack, "first"),
                invoke(second_stack, "second"),
            )
            return ToolExecutionInterceptOutcome([first.result, second.result])

        async def provider(args):
            await asyncio.sleep(0)
            return ToolExecutionResult({"branch": args["branch"], "scope": scope.get_handle().uuid})

        intercepts.register_tool_execution("py_exec_replaced_next_scopes", 1, middleware)
        try:
            result = await tools.execute("replaced_next_scopes", {}, provider)
            assert result.result == [
                {"branch": "first", "scope": first_scope},
                {"branch": "second", "scope": second_scope},
            ]
        finally:
            intercepts.deregister_tool_execution("py_exec_replaced_next_scopes")

    async def test_plain_next_uses_each_concurrent_middleware_invocation_scope(self) -> None:
        first_stack = create_scope_stack()
        second_stack = create_scope_stack()
        both_entered = asyncio.Event()
        entered = 0

        async def middleware(context, next_call):
            nonlocal entered
            entered += 1
            if entered == 2:
                both_entered.set()
            await both_entered.wait()
            await asyncio.sleep(0)
            downstream = await next_call(context.args)
            return ToolExecutionInterceptOutcome(
                downstream.result,
                annotation=downstream.annotation,
            )

        async def provider(args):
            await asyncio.sleep(0)
            return ToolExecutionResult({"branch": args["branch"], "scope": scope.get_handle().uuid})

        async def invoke(stack, branch):
            with use_scope_stack(stack):
                expected_scope = scope.get_handle().uuid
                result = await tools.execute(
                    f"plain_next_{branch}",
                    {"branch": branch},
                    provider,
                )
                return result.result, expected_scope

        intercepts.register_tool_execution("py_exec_plain_next_scopes", 1, middleware)
        try:
            (first, first_scope), (second, second_scope) = await asyncio.gather(
                invoke(first_stack, "first"),
                invoke(second_stack, "second"),
            )
            assert first == {"branch": "first", "scope": first_scope}
            assert second == {"branch": "second", "scope": second_scope}
        finally:
            intercepts.deregister_tool_execution("py_exec_plain_next_scopes")

    async def test_execution_intercept_rejects_legacy_raw_result(self) -> None:
        intercepts.register_tool_execution(
            "py_exec_legacy",
            1,
            lambda context, next_call: {"legacy_result": True},  # type: ignore[arg-type]
        )
        try:
            with pytest.raises(RuntimeError, match="must return ToolExecutionInterceptOutcome") as error:
                await tools.execute("legacy_tool", {}, lambda args: ToolExecutionResult(args))
            assert "after await next(args)" in str(error.value)
            assert "internal error" not in str(error.value)
        finally:
            intercepts.deregister_tool_execution("py_exec_legacy")

    async def test_execution_intercept_rejects_downstream_result_without_unwrapping(self) -> None:
        async def leftover(context, next_call):
            downstream = await next_call(context.args)
            return ToolExecutionInterceptOutcome(downstream)  # type: ignore[arg-type]

        intercepts.register_tool_execution("py_exec_leftover", 1, leftover)
        try:
            with pytest.raises(RuntimeError, match="must return ToolExecutionInterceptOutcome") as error:
                await tools.execute("leftover_tool", {}, lambda args: ToolExecutionResult(args))
            assert "result=downstream.result, annotation=downstream.annotation" in str(error.value)
            assert "internal error" not in str(error.value)
        finally:
            intercepts.deregister_tool_execution("py_exec_leftover")

    async def test_execution_intercept_rejects_downstream_result_as_its_outcome(self) -> None:
        async def leftover_return(context, next_call):
            return await next_call(context.args)  # type: ignore[return-value]

        intercepts.register_tool_execution("py_exec_leftover_return", 1, leftover_return)
        try:
            with pytest.raises(RuntimeError, match="must return ToolExecutionInterceptOutcome") as error:
                await tools.execute("leftover_return_tool", {}, lambda args: ToolExecutionResult(args))
            assert "result=downstream.result, annotation=downstream.annotation" in str(error.value)
            assert "internal error" not in str(error.value)
        finally:
            intercepts.deregister_tool_execution("py_exec_leftover_return")

    async def test_request_intercept_break_chain(self) -> None:
        def first_fn(name, args):
            args["from_first"] = True
            return args

        def second_fn(name, args):
            args["from_second"] = True
            return args

        intercepts.register_tool_request("py_chain1", 1, True, first_fn)
        intercepts.register_tool_request("py_chain2", 2, False, second_fn)

        def func(args):
            return ToolExecutionResult(args)

        result = await tools.execute("chain_tool", {}, func)
        assert result.result["from_first"] is True
        assert "from_second" not in result.result

        intercepts.deregister_tool_request("py_chain1")
        intercepts.deregister_tool_request("py_chain2")


class TestToolGuardrailsEdgeCases:
    def test_conditional_execution_invalid_return_type_raises(self) -> None:
        guardrails.register_tool_conditional_execution(
            "py_cond_bad_type",
            1,
            cast(guardrails.ToolConditionalExecutionGuardrail, lambda name, args: 123),
        )
        try:
            with pytest.raises(RuntimeError, match="unexpected type"):
                tools.conditional_execution("bad_type_tool", {})
        finally:
            guardrails.deregister_tool_conditional_execution("py_cond_bad_type")

    def test_conditional_execution_callable_error_raises(self) -> None:
        guardrails.register_tool_conditional_execution(
            "py_cond_error",
            1,
            lambda name, args: raise_runtime_error("boom"),
        )
        try:
            with pytest.raises(RuntimeError, match="^boom$"):
                tools.conditional_execution("error_tool", {})
        finally:
            guardrails.deregister_tool_conditional_execution("py_cond_error")

    def test_conditional_execution_raises_original_exception_outside_event_loop(self) -> None:
        class GuardrailFailure(ValueError):
            pass

        raised: list[GuardrailFailure] = []

        def failing(_name, _args) -> Never:
            error = GuardrailFailure("boom")
            raised.append(error)
            raise error

        guardrails.register_tool_conditional_execution("py_cond_error_original", 1, failing)
        try:
            with pytest.raises(GuardrailFailure, match="^boom$") as error:
                tools.conditional_execution("error_tool", {})
        finally:
            guardrails.deregister_tool_conditional_execution("py_cond_error_original")

        assert error.value is raised[0]


class TestPrivateToolInterruption:
    @pytest.mark.parametrize(
        ("error", "status"),
        [(ValueError("paused"), "UNSET"), (TypeError("failed"), "ERROR")],
    )
    def test_execute_with_interruption_records_matching_exceptions_as_unset(
        self, error: Exception, status: str, subscribed_events: list[Event]
    ) -> None:
        from typing import Any, cast

        import nemo_relay
        from nemo_relay._native import _ToolInterruption

        def func(args: object) -> object:
            raise error

        async def run() -> object:
            return await nemo_relay.tools._execute_with_interruption(
                "interruption_tool", {}, func, interruption=_ToolInterruption((ValueError,))
            )

        with pytest.raises(type(error)):
            asyncio.run(run())
        nemo_relay.subscribers.flush()
        end = _tool_event(subscribed_events, "interruption_tool", "end")
        assert cast(dict[str, Any], end.metadata)["otel.status_code"] == status
