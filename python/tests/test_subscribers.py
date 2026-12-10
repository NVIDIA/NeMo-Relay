# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for NeMo Relay subscriber and event handling."""

import os
import subprocess
import sys
import textwrap
import threading
import time
from datetime import datetime, timezone
from typing import Any, cast

import pytest

from nemo_relay import (
    LLMRequest,
    MarkEvent,
    ScopeEvent,
    ScopeType,
    ToolExecutionResult,
    llm,
    scope,
    subscribers,
    tools,
)

EVENT_VARIANTS = (
    ScopeEvent,
    MarkEvent,
)


def make_request():
    return LLMRequest({}, {"messages": [], "model": "test-model"})


def parse_event_timestamp(value: str) -> datetime:
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


class TestSubscribers:
    def test_register_and_deregister(self) -> None:
        events = []
        subscribers.register("py_test_sub", lambda e: events.append(e))
        handle = scope.push("sub_test", ScopeType.Function)
        scope.pop(handle)
        subscribers.flush()
        assert subscribers.deregister("py_test_sub")
        assert len(events) >= 2

    def test_event_emission_does_not_wait_for_blocked_subscriber(self) -> None:
        started = threading.Event()
        release = threading.Event()

        def block(_event: Any) -> None:
            started.set()
            assert release.wait(timeout=5)

        subscribers.register("py_blocked_sub", block)
        try:
            before = time.perf_counter()
            scope.event("py_nonblocking_mark")
            elapsed = time.perf_counter() - before
            assert started.wait(timeout=2)
            assert elapsed < 1.0
        finally:
            release.set()
            subscribers.flush()
            subscribers.deregister("py_blocked_sub")

    def test_flush_waits_for_queued_subscriber_delivery(self) -> None:
        events = []
        subscribers.register("py_flush_sub", events.append)
        try:
            scope.event("py_flush_mark")
            subscribers.flush()
            assert any(isinstance(event, MarkEvent) and event.name == "py_flush_mark" for event in events)
        finally:
            subscribers.deregister("py_flush_sub")

    def test_raising_subscriber_reports_to_stderr(self, capfd: pytest.CaptureFixture[str]) -> None:
        events: list[ScopeEvent | MarkEvent] = []

        def raises(_event: ScopeEvent | MarkEvent) -> None:
            raise RuntimeError("subscriber boom")

        subscribers.register("py_raising_sub", raises)
        subscribers.register("py_raising_sub_peer", events.append)
        try:
            capfd.readouterr()
            scope.event("py_raising_mark")
            subscribers.flush()
        finally:
            subscribers.deregister("py_raising_sub")
            subscribers.deregister("py_raising_sub_peer")

        reported = capfd.readouterr().err
        assert "nemo_relay: Python event subscriber callable failed: RuntimeError: subscriber boom" in reported
        assert any(isinstance(event, MarkEvent) and event.name == "py_raising_mark" for event in events)

    def test_subscriber_receives_event_objects(self) -> None:
        events = []
        subscribers.register("py_evt_sub", events.append)
        handle = scope.push("evt_obj_test", ScopeType.Agent)
        scope.pop(handle)
        subscribers.flush()
        subscribers.deregister("py_evt_sub")

        assert len(events) >= 2
        for e in events:
            assert isinstance(e, EVENT_VARIANTS)
            assert e.uuid is not None
            assert e.kind is not None

    def test_duplicate_subscriber_raises(self) -> None:
        subscribers.register("py_dup_sub", lambda e: None)
        with pytest.raises(RuntimeError):
            subscribers.register("py_dup_sub", lambda e: None)
        subscribers.deregister("py_dup_sub")

    def test_deregister_nonexistent(self) -> None:
        assert not subscribers.deregister("nonexistent_sub")

    @pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
    def test_fork_does_not_wait_for_pending_async_sanitizer(self) -> None:
        script = textwrap.dedent(
            """
            import asyncio
            import os
            import threading

            from nemo_relay import guardrails, scope, subscribers

            entered = threading.Event()

            async def stuck(_event, fields):
                entered.set()
                await asyncio.Event().wait()
                return fields

            subscribers.register("fork-pending-sink", lambda _event: None)
            guardrails.register_mark_sanitize("fork-pending-sanitizer", 0, stuck)
            scope.event("fork-pending")
            assert entered.wait(2)
            child = os.fork()
            if child == 0:
                async def flush():
                    await asyncio.wait_for(subscribers.flush_async(), timeout=1)

                try:
                    asyncio.run(flush())
                except BaseException:
                    os._exit(42)
                os._exit(0)

            _, status = os.waitpid(child, 0)
            os._exit(os.waitstatus_to_exitcode(status))
            """
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert completed.returncode == 0, completed.stderr

    @pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
    def test_fork_does_not_wait_for_continued_parent_publication(self) -> None:
        script = textwrap.dedent(
            """
            import asyncio
            import os
            import threading

            import nemo_relay
            from nemo_relay import scope, subscribers

            captured = threading.Event()
            delivered = threading.Event()
            release = threading.Event()
            forks = []

            def sink(event):
                if event.name == "fork-continued-parent":
                    forks.append(nemo_relay.fork_scope_stack())
                    captured.set()
                    release.wait(5)
                elif event.name == "fork-continued-child":
                    delivered.set()

            subscribers.register("fork-continued-sink", sink)
            scope.event("fork-continued-parent")
            assert captured.wait(2)
            with nemo_relay.use_scope_stack(forks[0]):
                child = os.fork()
                if child == 0:
                    scope.event("fork-continued-child")

                    async def flush():
                        await asyncio.wait_for(subscribers.flush_async(), timeout=1)

                    try:
                        asyncio.run(flush())
                    except BaseException:
                        os._exit(42)
                    os._exit(0 if delivered.is_set() else 43)

            _, status = os.waitpid(child, 0)
            release.set()
            os._exit(os.waitstatus_to_exitcode(status))
            """
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert completed.returncode == 0, completed.stderr

    def test_concurrent_cancelled_async_flushes_share_one_bridge_thread(self) -> None:
        script = textwrap.dedent(
            """
            import asyncio
            import threading

            from nemo_relay import subscribers

            entered = threading.Event()
            release = threading.Event()

            def blocked_flush():
                entered.set()
                release.wait(2)

            subscribers._native_flush = blocked_flush

            async def run():
                tasks = [
                    asyncio.create_task(subscribers.flush_async())
                    for _ in range(100)
                ]
                assert await asyncio.to_thread(entered.wait, 1)
                await asyncio.sleep(0.05)
                bridge_threads = [
                    thread
                    for thread in threading.enumerate()
                    if thread.name == "nemo-relay-flush"
                ]
                assert len(bridge_threads) == 1
                for task in tasks:
                    task.cancel()
                await asyncio.gather(*tasks, return_exceptions=True)
                release.set()

            asyncio.run(run())
            """
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert completed.returncode == 0, completed.stderr

    def test_async_flush_recovers_after_bridge_thread_fails_to_start(self) -> None:
        script = textwrap.dedent(
            """
            import asyncio
            import threading

            from nemo_relay import subscribers

            start = threading.Thread.start

            def refuse_start(thread):
                raise RuntimeError("can't start new thread")

            async def run():
                threading.Thread.start = refuse_start
                try:
                    await subscribers.flush_async()
                except RuntimeError as error:
                    assert str(error) == "can't start new thread"
                else:
                    raise AssertionError("flush_async did not raise")
                finally:
                    threading.Thread.start = start
                await subscribers.flush_async()

            asyncio.run(run())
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

    def test_async_flush_bridge_thread_starts_with_empty_context(self) -> None:
        script = textwrap.dedent(
            """
            import asyncio
            import contextvars

            from nemo_relay import subscribers

            request_id = contextvars.ContextVar("request_id", default="unset")
            observed = []
            subscribers._native_flush = lambda: observed.append(request_id.get())

            async def run():
                request_id.set("caller")
                await subscribers.flush_async()

            asyncio.run(run())
            assert observed == ["unset"], observed
            """
        )
        completed = subprocess.run(
            [sys.executable, "-X", "thread_inherit_context=1", "-c", script],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert completed.returncode == 0, completed.stderr

    def test_cancelled_async_flush_does_not_block_process_exit(self) -> None:
        script = textwrap.dedent(
            """
            import asyncio
            import threading

            from nemo_relay import guardrails, scope, subscribers

            entered = threading.Event()

            async def stuck(_event, fields):
                entered.set()
                await asyncio.Event().wait()
                return fields

            subscribers.register("cancel-flush-sink", lambda _event: None)
            guardrails.register_mark_sanitize("cancel-flush-sanitizer", 0, stuck)
            scope.event("cancel-flush")

            async def run():
                flush = asyncio.create_task(subscribers.flush_async())
                assert await asyncio.to_thread(entered.wait, 2)
                flush.cancel()
                try:
                    await flush
                except asyncio.CancelledError:
                    pass

            asyncio.run(run())
            """
        )
        completed = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )
        assert completed.returncode == 0, completed.stderr

    def test_interpreter_exit_waits_for_running_subscriber(self) -> None:
        script = textwrap.dedent(
            """
            import atexit
            import threading
            import time

            from nemo_relay import scope, subscribers

            started = threading.Event()
            exiting = threading.Event()
            atexit.register(exiting.set)

            def slow(event):
                if event.name != "exit-while-delivering":
                    return
                started.set()
                exiting.wait()
                time.sleep(0.5)
                print("delivered", flush=True)

            subscribers.register("exit-slow-sink", slow)
            scope.event("exit-while-delivering")
            assert started.wait(5)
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
        assert completed.stdout.splitlines() == ["main done", "delivered"]

    def test_interpreter_exit_lets_running_subscriber_finish_tool_call(self) -> None:
        script = textwrap.dedent(
            """
            import asyncio
            import atexit
            import threading

            from nemo_relay import ToolExecutionResult, scope, subscribers, tools

            started = threading.Event()
            exiting = threading.Event()
            atexit.register(exiting.set)

            async def lookup(_args):
                return ToolExecutionResult({"ok": True})

            async def call_tool():
                return await tools.execute("lookup_ticket", {"id": "x"}, lookup)

            def sink(event):
                if event.name != "exit-while-calling-tool":
                    return
                started.set()
                exiting.wait()
                print(f"tool result {asyncio.run(call_tool()).result}", flush=True)

            subscribers.register("exit-tool-sink", sink)
            scope.event("exit-while-calling-tool")
            assert started.wait(5)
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
        assert completed.stdout.splitlines() == ["main done", "tool result {'ok': True}"]

    @pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
    def test_forked_child_exit_ignores_parent_running_subscriber(self) -> None:
        script = textwrap.dedent(
            """
            import os
            import threading

            from nemo_relay import scope, subscribers

            started = threading.Event()
            release = threading.Event()

            def blocked(_event):
                started.set()
                release.wait(5)

            subscribers.register("fork-exit-sink", blocked)
            scope.event("fork-while-delivering")
            assert started.wait(5)
            child = os.fork()
            if child == 0:
                raise SystemExit(0)
            _, status = os.waitpid(child, 0)
            release.set()
            raise SystemExit(os.waitstatus_to_exitcode(status))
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


class TestSubscriberEventDetails:
    def test_scope_events_have_correct_types(self) -> None:
        events = []
        subscribers.register("py_detail_sub", lambda e: events.append(e))
        handle = scope.push("detail_test", ScopeType.Evaluator)
        scope.pop(handle)
        subscribers.flush()
        subscribers.deregister("py_detail_sub")

        assert len(events) >= 2
        assert isinstance(events[0], ScopeEvent)
        assert isinstance(events[1], ScopeEvent)
        assert events[0].scope_category == "start"
        assert events[1].scope_category == "end"
        assert events[0].category == "evaluator"
        assert events[1].category == "evaluator"

    def test_tool_events(self) -> None:
        events = []
        subscribers.register("py_tool_evt", lambda e: events.append(e))
        handle = tools.call("evt_tool", {"x": 1})
        tools.call_end(handle, ToolExecutionResult({"y": 2}))
        subscribers.flush()
        subscribers.deregister("py_tool_evt")

        start_events = [
            e for e in events if isinstance(e, ScopeEvent) and e.category == "tool" and e.scope_category == "start"
        ]
        end_events = [
            e for e in events if isinstance(e, ScopeEvent) and e.category == "tool" and e.scope_category == "end"
        ]
        assert len(start_events) >= 1
        assert len(end_events) >= 1

    def test_llm_events(self) -> None:
        events = []
        subscribers.register("py_llm_evt", lambda e: events.append(e))
        request = make_request()
        handle = llm.call("evt_llm", request)
        llm.call_end(handle, {"done": True})
        subscribers.flush()
        subscribers.deregister("py_llm_evt")

        start_events = [
            e for e in events if isinstance(e, ScopeEvent) and e.category == "llm" and e.scope_category == "start"
        ]
        end_events = [
            e for e in events if isinstance(e, ScopeEvent) and e.category == "llm" and e.scope_category == "end"
        ]
        assert len(start_events) >= 1
        assert len(end_events) >= 1

    def test_mark_event(self) -> None:
        events = []
        subscribers.register("py_mark_evt", lambda e: events.append(e))
        scope.event("test_mark", data={"info": "test"})
        subscribers.flush()
        subscribers.deregister("py_mark_evt")

        mark_events = [e for e in events if isinstance(e, MarkEvent)]
        assert len(mark_events) >= 1

    def test_manual_lifecycle_timestamps_accept_datetime(self) -> None:
        events = []
        subscribers.register("py_timestamp_evt", lambda e: events.append(e))
        timestamps = [
            datetime(2026, 1, 1, 0, 0, second, 123456 + (second * 1000), tzinfo=timezone.utc) for second in range(7)
        ]
        scope_handle = scope.push("py_ts_scope", ScopeType.Agent, timestamp=timestamps[0])
        scope.event("py_ts_mark", handle=scope_handle, timestamp=timestamps[1])
        tool_handle = tools.call("py_ts_tool", {"x": 1}, timestamp=timestamps[2])
        tools.call_end(tool_handle, ToolExecutionResult({"ok": True}), timestamp=timestamps[3])
        llm_handle = llm.call("py_ts_llm", make_request(), timestamp=timestamps[4])
        llm.call_end(llm_handle, {"ok": True}, timestamp=timestamps[5])
        scope.pop(scope_handle, timestamp=timestamps[6])
        subscribers.flush()
        subscribers.deregister("py_timestamp_evt")

        observed = [
            (event.name, parse_event_timestamp(event.timestamp)) for event in events if event.name.startswith("py_ts_")
        ]
        assert observed == [
            ("py_ts_scope", timestamps[0]),
            ("py_ts_mark", timestamps[1]),
            ("py_ts_tool", timestamps[2]),
            ("py_ts_tool", timestamps[3]),
            ("py_ts_llm", timestamps[4]),
            ("py_ts_llm", timestamps[5]),
            ("py_ts_scope", timestamps[6]),
        ]

    @pytest.mark.parametrize(
        ("bad_timestamp", "error_type", "message"),
        [
            (cast(Any, "2026-01-01T00:00:00Z"), TypeError, "datetime.datetime"),
            (datetime(2026, 1, 1), ValueError, "timezone-aware"),
        ],
    )
    def test_manual_lifecycle_timestamps_reject_invalid_datetime_values(
        self, bad_timestamp, error_type, message
    ) -> None:
        with pytest.raises(error_type, match=message):
            scope.push("py_bad_ts_scope_start", ScopeType.Agent, timestamp=bad_timestamp)

        scope_handle = scope.push("py_bad_ts_scope", ScopeType.Agent)
        try:
            with pytest.raises(error_type, match=message):
                scope.event("py_bad_ts_mark", handle=scope_handle, timestamp=bad_timestamp)

            with pytest.raises(error_type, match=message):
                tools.call("py_bad_ts_tool_start", {"x": 1}, timestamp=bad_timestamp)

            tool_handle = tools.call("py_bad_ts_tool", {"x": 1})
            try:
                with pytest.raises(error_type, match=message):
                    tools.call_end(tool_handle, ToolExecutionResult({"ok": True}), timestamp=bad_timestamp)
            finally:
                tools.call_end(tool_handle, ToolExecutionResult({"ok": True}))

            with pytest.raises(error_type, match=message):
                llm.call("py_bad_ts_llm_start", make_request(), timestamp=bad_timestamp)

            llm_handle = llm.call("py_bad_ts_llm", make_request())
            try:
                with pytest.raises(error_type, match=message):
                    llm.call_end(llm_handle, {"ok": True}, timestamp=bad_timestamp)
            finally:
                llm.call_end(llm_handle, {"ok": True})

            with pytest.raises(error_type, match=message):
                scope.pop(scope_handle, timestamp=bad_timestamp)
        finally:
            scope.pop(scope_handle)

    @pytest.mark.parametrize(
        ("bad_timestamp", "error_type", "message"),
        [
            (cast(Any, "2026-01-01T00:00:00Z"), TypeError, "datetime.datetime"),
            (datetime(2026, 1, 1), ValueError, "timezone-aware"),
        ],
    )
    def test_scope_context_manager_timestamps_reject_invalid_datetime_values(
        self, bad_timestamp, error_type, message
    ) -> None:
        with pytest.raises(error_type, match=message):
            with scope.scope("py_bad_ts_context_start", ScopeType.Agent, timestamp=bad_timestamp):
                raise AssertionError("invalid start timestamp should fail before entering the body")

        pushed_handle = None
        with pytest.raises(error_type, match=message):
            with scope.scope("py_bad_ts_context_end", ScopeType.Agent, end_timestamp=bad_timestamp) as handle:
                pushed_handle = handle
        if pushed_handle is not None:
            scope.pop(pushed_handle)


class TestHandleProperties:
    def test_scope_handle_all_properties(self) -> None:
        handle = scope.push("prop_test", ScopeType.Embedder)
        assert isinstance(handle.uuid, str)
        assert len(handle.uuid) > 0
        assert handle.name == "prop_test"
        assert handle.scope_type == ScopeType.Embedder
        assert handle.parent_uuid is not None  # root is parent
        # data and metadata are None by default for scope handles
        scope.pop(handle)

    def test_tool_handle_all_properties(self) -> None:
        handle = tools.call("prop_tool", {"x": 1}, data={"d": "v"}, metadata={"m": "v"})
        assert isinstance(handle.uuid, str)
        assert handle.name == "prop_tool"
        # data includes sanitized_args from the call
        assert handle.data is not None
        tools.call_end(handle, ToolExecutionResult({}))

    def test_llm_handle_all_properties(self) -> None:
        request = make_request()
        handle = llm.call("prop_llm", request, data={"d": 1}, metadata={"m": 2})
        assert isinstance(handle.uuid, str)
        assert handle.name == "prop_llm"
        assert handle.data is not None
        llm.call_end(handle, {})

    def test_event_all_properties(self) -> None:
        events = []
        subscribers.register("py_prop_evt", lambda e: events.append(e))
        scope.event("prop_mark", data={"key": "val"}, metadata={"meta": "data"})
        subscribers.flush()
        subscribers.deregister("py_prop_evt")

        assert len(events) >= 1
        e = events[0]
        assert isinstance(e, MarkEvent)
        assert isinstance(e.uuid, str)
        assert e.name == "prop_mark"
        assert e.kind == "mark"
        assert e.timestamp is not None
        assert isinstance(e.timestamp, str)
