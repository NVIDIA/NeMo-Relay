# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import asyncio
import contextvars
import gc
import os
import subprocess
import sys
import textwrap
import threading
import weakref
from collections.abc import AsyncGenerator, Iterator
from concurrent.futures import Future, ThreadPoolExecutor, as_completed, wait
from pathlib import Path
from typing import Never, cast

import pytest

import nemo_relay
from nemo_relay import EventSanitizeFields, guardrails, plugin, scope, scope_local, subscribers
from nemo_relay._event_sanitizer_context import DetachedLoop, _DetachedOutcome


@pytest.fixture(name="capture_events")
def capture_events_fixture() -> Iterator[tuple[str, list[nemo_relay.Event]]]:
    events: list[nemo_relay.Event] = []
    name = "test-event-sanitizer-capture"
    subscribers.register(name, events.append)
    yield name, events
    subscribers.deregister(name)


def test_plugin_host_close_is_asyncio_safe_with_pending_sanitizer(tmp_path) -> None:
    script = textwrap.dedent(
        """
        import asyncio

        from nemo_relay import plugin, scope

        delivered = []

        async def main():
            teardown_started = asyncio.Event()
            allow_teardown = asyncio.Event()

            class SanitizedSubscriberPlugin:
                def validate(self, _config):
                    return None

                def register(self, _config, context):
                    async def sanitize(_event, fields):
                        teardown_started.set()
                        await allow_teardown.wait()
                        fields["data"] = {"sanitized": True}
                        return fields

                    context.register_mark_sanitize_guardrail("sanitize", 0, sanitize)
                    context.register_subscriber("capture", delivered.append)

            kind = "python.test_async_clear"
            plugin.register(kind, SanitizedSubscriberPlugin())
            try:
                activation = await plugin.initialize(
                    plugin.PluginConfig(components=[plugin.ComponentSpec(kind=kind)])
                )
                scope.event("pending-clear", data={"raw": True})

                first_clear = asyncio.create_task(activation.close())
                await asyncio.wait_for(teardown_started.wait(), timeout=2)
                first_clear.cancel()
                try:
                    await first_clear
                except asyncio.CancelledError:
                    pass
                else:
                    raise AssertionError("activation.close() did not propagate cancellation")

                second_clear = asyncio.create_task(activation.close())
                await asyncio.sleep(0.05)
                assert not second_clear.done()

                allow_teardown.set()
                await asyncio.wait_for(second_clear, timeout=2)
                assert not activation.is_active
                assert len(delivered) == 1
                assert delivered[0].data == {"sanitized": True}

                replacement = await plugin.initialize(plugin.PluginConfig())
                assert replacement.is_active
                await replacement.close()
                assert not replacement.is_active
            finally:
                allow_teardown.set()
                if "activation" in locals():
                    await activation.close()
                plugin.deregister(kind)

        asyncio.run(main())
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        cwd=tmp_path,
        text=True,
        timeout=5,
    )
    assert completed.returncode == 0, completed.stderr


def test_detached_callback_loop_does_not_retain_caller_context() -> None:
    script = textwrap.dedent(
        """
        import contextvars
        import gc
        import weakref

        from nemo_relay._event_sanitizer_context import DetachedLoop

        class Request:
            pass

        request_var = contextvars.ContextVar("request")

        async def complete():
            return None

        request = Request()
        released = weakref.ref(request)
        request_var.set(request)
        DetachedLoop().submit(complete(), None).result(timeout=5)
        request_var.set(None)
        del request
        gc.collect()
        assert released() is None
        """
    )
    completed = subprocess.run(
        [sys.executable, "-X", "thread_inherit_context=1", "-c", script],
        check=False,
        capture_output=True,
        text=True,
        timeout=10,
    )
    assert completed.returncode == 0, completed.stderr


def test_global_mark_sanitizers_order_convert_fields_and_remove_values(capture_events) -> None:
    _capture_name, events = capture_events
    calls: list[tuple[str, object]] = []

    def first(event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        calls.append((event.name, fields["data"]))
        return {
            "data": {"stage": "first"},
            "category_profile": fields["category_profile"],
            "metadata": None,
        }

    def second(event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        calls.append((event.kind, fields["data"]))
        return {
            "data": {"stage": "second"},
            "category_profile": fields["category_profile"],
            "metadata": fields["metadata"],
        }

    guardrails.register_mark_sanitize("python-mark-second", 20, second)
    guardrails.register_mark_sanitize("python-mark-first", 10, first)
    try:
        scope.event("checkpoint", data={"secret": "raw"}, metadata={"secret": "raw"})
        subscribers.flush()
    finally:
        guardrails.deregister_mark_sanitize("python-mark-first")
        guardrails.deregister_mark_sanitize("python-mark-second")

    mark = events[-1]
    assert mark.data == {"stage": "second"}
    assert mark.metadata is None
    assert calls == [("checkpoint", {"secret": "raw"}), ("mark", {"stage": "first"})]


def test_mark_sanitizer_exception_clears_observability_fields(capture_events, capfd) -> None:
    _capture_name, events = capture_events

    def seed_category_profile(_event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        return {
            "data": fields["data"],
            "category_profile": {"subtype": "seeded"},
            "metadata": fields["metadata"],
        }

    def raises(_event: nemo_relay.Event, _fields: EventSanitizeFields) -> EventSanitizeFields:
        raise RuntimeError("sanitize boom")

    guardrails.register_mark_sanitize("python-mark-seed-category-profile", 1, seed_category_profile)
    guardrails.register_mark_sanitize("python-mark-raises", 0, raises)
    try:
        capfd.readouterr()
        scope.event("checkpoint", data={"kept": True})
        subscribers.flush()
    finally:
        guardrails.deregister_mark_sanitize("python-mark-raises")
        guardrails.deregister_mark_sanitize("python-mark-seed-category-profile")

    assert events[-1].data is None
    assert events[-1].category_profile is None
    assert events[-1].metadata is None
    assert "Python event sanitizer callable failed" in capfd.readouterr().err


async def test_async_mark_sanitizer_runs_on_originating_loop(capture_events) -> None:
    _capture_name, events = capture_events
    originating_loop = asyncio.get_running_loop()

    async def sanitize(_event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        await asyncio.sleep(0)
        assert asyncio.get_running_loop() is originating_loop
        return {
            "data": {"async": True},
            "category_profile": fields["category_profile"],
            "metadata": fields["metadata"],
        }

    guardrails.register_mark_sanitize("python-async-mark", 0, sanitize)
    try:
        scope.event("async-checkpoint", data={"raw": True})
        await subscribers.flush_async()
    finally:
        guardrails.deregister_mark_sanitize("python-async-mark")

    assert events[-1].data == {"async": True}


async def test_nested_async_sanitizer_event_precedes_already_queued_event(capture_events) -> None:
    _capture_name, events = capture_events
    entered = asyncio.Event()
    release = asyncio.Event()

    async def sanitize(event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        if event.name == "python-outer-event":
            entered.set()
            await release.wait()
            with nemo_relay.use_scope_stack(nemo_relay.create_scope_stack()):
                scope.event("python-nested-event")
        return fields

    guardrails.register_mark_sanitize("python-nested-event-order", 0, sanitize)
    try:
        scope.event("python-outer-event")
        await entered.wait()
        scope.event("python-later-event")
        release.set()
        await subscribers.flush_async()
    finally:
        guardrails.deregister_mark_sanitize("python-nested-event-order")

    assert [event.name for event in events] == [
        "python-outer-event",
        "python-nested-event",
        "python-later-event",
    ]


async def test_scope_start_sanitizer_uses_started_scope_context(capture_events) -> None:
    _capture_name, events = capture_events
    observed_scope_uuids: list[str] = []

    async def sanitize(event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        if event.name == "python-start-context":
            await asyncio.sleep(0)
            observed_scope_uuids.append(scope.get_handle().uuid)
            scope.event("python-start-context-nested")
        return fields

    guardrails.register_scope_sanitize_start("python-start-context", 0, sanitize)
    handle = scope.push("python-start-context", nemo_relay.ScopeType.Agent)
    try:
        await subscribers.flush_async()
    finally:
        scope.pop(handle)
        await subscribers.flush_async()
        guardrails.deregister_scope_sanitize_start("python-start-context")

    nested = next(event for event in events if event.name == "python-start-context-nested")
    assert observed_scope_uuids == [handle.uuid]
    assert nested.parent_uuid == handle.uuid


async def test_async_mark_sanitizer_uses_each_emitter_context(capture_events) -> None:
    request_id = contextvars.ContextVar("request_id", default="registration")
    observed: dict[str, str] = {}

    async def sanitize(event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        await asyncio.sleep(0)
        observed[event.name] = request_id.get()
        return fields

    async def emit(name: str) -> None:
        token = request_id.set(name)
        try:
            scope.event(name)
        finally:
            request_id.reset(token)

    guardrails.register_mark_sanitize("python-emitter-context", 0, sanitize)
    try:
        await asyncio.gather(emit("request-a"), emit("request-b"))
        await subscribers.flush_async()
    finally:
        guardrails.deregister_mark_sanitize("python-emitter-context")

    assert observed == {"request-a": "request-a", "request-b": "request-b"}


async def test_async_mark_sanitizer_uses_cross_thread_emitter_context(capture_events) -> None:
    request_id = contextvars.ContextVar("cross_thread_request_id", default="registration")
    observed: list[str] = []

    async def sanitize(_event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        observed.append(request_id.get())
        await asyncio.sleep(0)
        observed.append(request_id.get())
        return fields

    guardrails.register_mark_sanitize("python-cross-thread-emitter-context", 0, sanitize)
    token = request_id.set("emission")
    try:
        await asyncio.to_thread(scope.event, "cross-thread-emitter-context")
        await subscribers.flush_async()
    finally:
        request_id.reset(token)
        guardrails.deregister_mark_sanitize("python-cross-thread-emitter-context")

    assert observed == ["emission", "emission"]


def test_sync_mark_sanitizer_uses_emitter_context(capture_events) -> None:
    request_id = contextvars.ContextVar("request_id", default="registration")
    observed: list[str] = []

    def sanitize(_event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        observed.append(request_id.get())
        return fields

    guardrails.register_mark_sanitize("python-sync-emitter-context", 0, sanitize)
    try:
        token = request_id.set("emission")
        try:
            scope.event("sync-emitter-context")
        finally:
            request_id.reset(token)
        subscribers.flush()
    finally:
        guardrails.deregister_mark_sanitize("python-sync-emitter-context")

    assert observed == ["emission"]


async def test_async_flush_keeps_originating_sanitizer_loop_running(capture_events) -> None:
    _capture_name, events = capture_events

    async def sanitize(_event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        await asyncio.sleep(0)
        return {
            "data": {"async_flush": True},
            "category_profile": fields["category_profile"],
            "metadata": fields["metadata"],
        }

    guardrails.register_mark_sanitize("python-async-flush", 0, sanitize)
    try:
        scope.event("async-flush-checkpoint", data={"raw": True})
        with pytest.raises(RuntimeError, match=r"await subscribers\.flush_async"):
            subscribers.flush()
        await asyncio.wait_for(subscribers.flush_async(), timeout=2)
    finally:
        guardrails.deregister_mark_sanitize("python-async-flush")

    assert events[-1].data == {"async_flush": True}


async def test_queued_sanitizer_keeps_emission_scope_after_pop(capture_events) -> None:
    _capture_name, events = capture_events
    handle = scope.push("python-emission-scope", nemo_relay.ScopeType.Agent)
    entered = asyncio.Event()
    release = asyncio.Event()
    observed: list[str] = []

    async def sanitize(event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        if event.name != "python-scope-snapshot":
            return fields
        entered.set()
        await release.wait()
        observed.append(scope.get_handle().uuid)
        scope.event("python-scope-snapshot-nested")
        return fields

    guardrails.register_mark_sanitize("python-scope-snapshot", 0, sanitize)
    try:
        scope.event("python-scope-snapshot")
        await asyncio.wait_for(entered.wait(), timeout=1)
        scope.pop(handle)
        release.set()
        await asyncio.wait_for(subscribers.flush_async(), timeout=2)
        await asyncio.wait_for(subscribers.flush_async(), timeout=2)
    finally:
        release.set()
        guardrails.deregister_mark_sanitize("python-scope-snapshot")

    assert observed == [handle.uuid]
    nested = next(event for event in events if event.name == "python-scope-snapshot-nested")
    assert nested.parent_uuid == handle.uuid


async def test_async_flush_does_not_consume_default_executor(capture_events) -> None:
    _capture_name, events = capture_events
    asyncio.get_running_loop().set_default_executor(ThreadPoolExecutor(max_workers=1))

    async def sanitize(_event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        await asyncio.to_thread(lambda: None)
        return {
            "data": {"default_executor": True},
            "category_profile": fields["category_profile"],
            "metadata": fields["metadata"],
        }

    guardrails.register_mark_sanitize("python-async-flush-executor", 0, sanitize)
    try:
        scope.event("async-flush-executor-checkpoint", data={"raw": True})
        await asyncio.wait_for(subscribers.flush_async(), timeout=2)
    finally:
        guardrails.deregister_mark_sanitize("python-async-flush-executor")

    assert events[-1].data == {"default_executor": True}


def test_async_sanitizer_registered_on_closed_loop_uses_fallback(capture_events) -> None:
    _capture_name, events = capture_events
    request_id = contextvars.ContextVar("fallback_request_id", default="registration")
    observed: list[str] = []

    async def sanitize(_event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        observed.append(request_id.get())
        await asyncio.sleep(0)
        observed.append(request_id.get())
        return {
            "data": {"fresh_loop": True},
            "category_profile": fields["category_profile"],
            "metadata": fields["metadata"],
        }

    async def register() -> None:
        guardrails.register_mark_sanitize("python-closed-loop-fallback", 0, sanitize)

    asyncio.run(register())
    token = request_id.set("emission")
    try:
        scope.event("closed-loop-checkpoint", data={"raw": True})
        subscribers.flush()
    finally:
        request_id.reset(token)
        guardrails.deregister_mark_sanitize("python-closed-loop-fallback")

    assert events[-1].data == {"fresh_loop": True}
    assert observed == ["emission", "emission"]


def test_async_sanitizers_without_loop_share_one_event_loop(
    capture_events: tuple[str, list[nemo_relay.Event]],
) -> None:
    _capture_name, events = capture_events
    names = [f"shared-callback-loop-{index}" for index in range(3)]
    queue: asyncio.Queue[str] = asyncio.Queue()
    loops: list[asyncio.AbstractEventLoop] = []

    async def sanitize(event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        loops.append(asyncio.get_running_loop())
        producer = asyncio.create_task(queue.put(event.name))
        queued = await queue.get()
        await producer
        return {
            "data": {"queued": queued},
            "category_profile": fields["category_profile"],
            "metadata": fields["metadata"],
        }

    guardrails.register_mark_sanitize("python-shared-callback-loop", 0, sanitize)
    try:
        for name in names:
            scope.event(name, data={"raw": True})
        subscribers.flush()
    finally:
        guardrails.deregister_mark_sanitize("python-shared-callback-loop")

    assert [event.data for event in events[-3:]] == [{"queued": name} for name in names]
    assert len(set(loops)) == 1


def test_async_sanitizer_without_loop_survives_garbage_collection(
    capture_events: tuple[str, list[nemo_relay.Event]],
) -> None:
    _capture_name, events = capture_events
    entered = threading.Event()
    waiting: list[tuple[asyncio.AbstractEventLoop, weakref.ref[asyncio.Event]]] = []

    async def sanitize(_event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        release = asyncio.Event()
        waiting.append((asyncio.get_running_loop(), weakref.ref(release)))
        entered.set()
        await release.wait()
        return {
            "data": {"released": True},
            "category_profile": fields["category_profile"],
            "metadata": fields["metadata"],
        }

    def collect(reference: weakref.ref[asyncio.Event]) -> None:
        gc.collect()
        release = reference()
        if release is not None:
            release.set()

    guardrails.register_mark_sanitize("python-callback-collection", 0, sanitize)
    try:
        scope.event("callback-collection", data={"raw": True})
        assert entered.wait(timeout=5)
        loop, reference = waiting[0]
        loop.call_soon_threadsafe(collect, reference)
        subscribers.flush()
    finally:
        guardrails.deregister_mark_sanitize("python-callback-collection")

    assert events[-1].data == {"released": True}


@pytest.mark.parametrize("error", ["SystemExit", "KeyboardInterrupt"])
def test_async_sanitizer_without_loop_runs_after_earlier_sanitizer_exits(tmp_path: Path, error: str) -> None:
    script = textwrap.dedent(
        """
        import asyncio
        import builtins
        import sys

        from nemo_relay import guardrails, scope, subscribers

        delivered = []

        async def sanitize(event, fields):
            await asyncio.sleep(0)
            if event.name == "callback-loop-exit":
                raise getattr(builtins, sys.argv[1])
            fields["data"] = {"sanitized": True}
            return fields

        subscribers.register("callback-loop-exit-sink", delivered.append)
        guardrails.register_mark_sanitize("callback-loop-exit-sanitizer", 0, sanitize)
        scope.event("callback-loop-exit", data={"raw": True})
        scope.event("callback-loop-after-exit", data={"raw": True})
        subscribers.flush()
        assert [(event.name, event.data) for event in delivered] == [
            ("callback-loop-exit", None),
            ("callback-loop-after-exit", {"sanitized": True}),
        ]
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script, error],
        check=False,
        capture_output=True,
        cwd=tmp_path,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr


def test_async_sanitizer_without_loop_runs_after_callback_thread_fails_to_start(tmp_path: Path) -> None:
    script = textwrap.dedent(
        """
        import threading

        from nemo_relay import guardrails, scope, subscribers

        delivered = []
        start = threading.Thread.start

        def refuse(_thread):
            raise RuntimeError("can't start new thread")

        async def sanitize(_event, fields):
            fields["data"] = {"sanitized": True}
            return fields

        subscribers.register("callback-thread-sink", delivered.append)
        guardrails.register_mark_sanitize("callback-thread-sanitizer", 0, sanitize)
        threading.Thread.start = refuse
        try:
            scope.event("callback-thread-refused", data={"raw": True})
            subscribers.flush()
        finally:
            threading.Thread.start = start
        scope.event("callback-thread-started", data={"raw": True})
        subscribers.flush()
        assert [(event.name, event.data) for event in delivered] == [
            ("callback-thread-refused", None),
            ("callback-thread-started", {"sanitized": True}),
        ]
        """
    )
    completed = subprocess.run(
        [sys.executable, "-W", "error::ResourceWarning", "-c", script],
        check=False,
        capture_output=True,
        cwd=tmp_path,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr
    assert "ResourceWarning" not in completed.stderr


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_async_sanitizer_without_loop_runs_in_forked_child(tmp_path: Path) -> None:
    script = textwrap.dedent(
        """
        import asyncio
        import os

        from nemo_relay import guardrails, scope, subscribers

        sanitized = []

        async def sanitize(event, fields):
            await asyncio.sleep(0)
            sanitized.append((event.name, os.getpid()))
            return fields

        subscribers.register("callback-loop-fork-sink", lambda _event: None)
        guardrails.register_mark_sanitize("callback-loop-fork-sanitizer", 0, sanitize)
        scope.event("callback-loop-parent")
        subscribers.flush()
        assert sanitized == [("callback-loop-parent", os.getpid())]
        child = os.fork()
        if child == 0:
            try:
                scope.event("callback-loop-child")
                asyncio.run(asyncio.wait_for(subscribers.flush_async(), timeout=10))
                assert sanitized[-1] == ("callback-loop-child", os.getpid())
            except BaseException:
                os._exit(42)
            os._exit(0)

        _, status = os.waitpid(child, 0)
        assert os.waitstatus_to_exitcode(status) == 0
        scope.event("callback-loop-parent-after-fork")
        subscribers.flush()
        assert sanitized[-1] == ("callback-loop-parent-after-fork", os.getpid())
        """
    )
    completed = subprocess.run(
        [sys.executable, "-c", script],
        check=False,
        capture_output=True,
        cwd=tmp_path,
        text=True,
        timeout=30,
    )
    assert completed.returncode == 0, completed.stderr


def test_async_sanitizer_without_loop_cancels_tasks_it_leaves_running() -> None:
    cancelled: list[str] = []
    leftovers: list[asyncio.Task[None]] = []
    delivered: list[tuple[nemo_relay.Json | None, list[str]]] = []

    async def linger(name: str, started: asyncio.Event) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.append(name)
            raise

    async def branch(started: asyncio.Event) -> None:
        nested = asyncio.Event()
        leftovers.append(asyncio.create_task(linger("grandchild", nested)))
        await nested.wait()
        try:
            await linger("child", started)
        finally:
            leftovers.append(asyncio.create_task(linger("successor", asyncio.Event())))

    async def sanitize(_event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        started = asyncio.Event()
        leftovers.append(asyncio.create_task(branch(started)))
        await started.wait()
        return {
            "data": {"sanitized": True},
            "category_profile": fields["category_profile"],
            "metadata": fields["metadata"],
        }

    def record(event: nemo_relay.Event) -> None:
        if event.name == "leftover-tasks":
            delivered.append((event.data, sorted(cancelled)))

    subscribers.register("python-leftover-tasks-sink", record)
    guardrails.register_mark_sanitize("python-leftover-tasks", 0, sanitize)
    try:
        scope.event("leftover-tasks", data={"raw": True})
        subscribers.flush()
    finally:
        guardrails.deregister_mark_sanitize("python-leftover-tasks")
        subscribers.deregister("python-leftover-tasks-sink")

    assert delivered == [({"sanitized": True}, ["child", "grandchild", "successor"])]
    assert all(task.cancelled() for task in leftovers)


def test_sync_sanitizer_runs_event_loop_for_event_emitted_by_async_sanitizer_without_loop(
    capture_events: tuple[str, list[nemo_relay.Event]],
) -> None:
    _capture_name, events = capture_events

    async def resolve() -> str:
        await asyncio.sleep(0)
        return "resolved"

    async def emit(event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        if event.name == "detached-emitter":
            scope.event("detached-emitted", data={"raw": True})
        await asyncio.sleep(0)
        return fields

    def sanitize(_event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        return {
            "data": {"answer": asyncio.run(resolve())},
            "category_profile": fields["category_profile"],
            "metadata": fields["metadata"],
        }

    guardrails.register_mark_sanitize("python-detached-emitter", 0, emit)
    guardrails.register_mark_sanitize("python-detached-emitted", 1, sanitize)
    try:
        scope.event("detached-emitter", data={"raw": True})
        subscribers.flush()
    finally:
        guardrails.deregister_mark_sanitize("python-detached-emitted")
        guardrails.deregister_mark_sanitize("python-detached-emitter")

    assert [(event.name, event.data) for event in events[-2:]] == [
        ("detached-emitter", {"answer": "resolved"}),
        ("detached-emitted", {"answer": "resolved"}),
    ]


def test_detached_callback_outlives_callback_whose_context_started_it() -> None:
    detached_loop = DetachedLoop()

    def start(
        context: contextvars.Context | None,
    ) -> tuple[asyncio.AbstractEventLoop, contextvars.Context, asyncio.Event, Future[str]]:
        entered: Future[tuple[asyncio.AbstractEventLoop, contextvars.Context, asyncio.Event]] = Future()

        async def callback() -> str:
            release = asyncio.Event()
            entered.set_result((asyncio.get_running_loop(), contextvars.copy_context(), release))
            await release.wait()
            return "finished"

        finished = detached_loop.submit(callback(), context)
        return (*entered.result(timeout=5), finished)

    loop, context, release, finished = start(None)
    nested_loop, _nested_context, nested_release, nested_finished = start(context)

    loop.call_soon_threadsafe(release.set)
    assert finished.result(timeout=5) == "finished"
    nested_loop.call_soon_threadsafe(nested_release.set)
    assert nested_finished.result(timeout=5) == "finished"


def test_detached_callback_reports_its_own_cancellation() -> None:
    async def callback() -> None:
        task = asyncio.current_task()
        assert task is not None
        task.cancel("stop")
        await asyncio.sleep(0)

    finished = DetachedLoop().submit(callback(), None)

    with pytest.raises(asyncio.CancelledError, match="^stop$"):
        finished.result(timeout=5)
    assert not finished.cancelled()


def test_cancelling_detached_callback_future_cancels_its_task() -> None:
    detached_loop = DetachedLoop()
    entered: Future[None] = Future()
    cancelled = threading.Event()

    async def callback() -> None:
        entered.set_result(None)
        try:
            await asyncio.Event().wait()
        finally:
            cancelled.set()

    finished = detached_loop.submit(callback(), None)
    entered.result(timeout=5)

    assert finished.cancel()
    assert cancelled.wait(timeout=5)


@pytest.mark.filterwarnings("ignore:This process .* is multi-threaded:DeprecationWarning")
@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_forked_child_fails_detached_callback_outcome_inherited_in_flight() -> None:
    detached_loop = DetachedLoop()
    entered: Future[None] = Future()

    async def callback() -> None:
        entered.set_result(None)
        await asyncio.Event().wait()

    finished = detached_loop.submit(callback(), None)
    entered.result(timeout=5)
    callback_ran = threading.Event()
    finished.add_done_callback(lambda _outcome: callback_ran.set())
    child = os.fork()
    if child == 0:
        if callback_ran.is_set():
            os._exit(5)
        done, pending = wait([finished], timeout=0)
        if done != {finished} or pending:
            os._exit(6)
        if next(as_completed([finished], timeout=0)) is not finished:
            os._exit(7)
        try:
            finished.result(timeout=5)
        except RuntimeError as error:
            expected = str(error) == "detached callback was interrupted by process fork"
            os._exit(0 if expected else 2)
        except BaseException:
            os._exit(3)
        os._exit(4)

    _, status = os.waitpid(child, 0)
    assert os.waitstatus_to_exitcode(status) == 0
    assert finished.cancel()


def test_fork_child_reset_preserves_an_outcome_that_already_completed() -> None:
    detached_loop = DetachedLoop()
    scheduled: Future[None] = Future()
    outcome: _DetachedOutcome[str] = _DetachedOutcome()
    outcome.set_result("finished")
    detached_loop._pending[scheduled] = outcome

    detached_loop._after_fork_child()

    assert outcome.result(timeout=0) == "finished"


def test_blocked_detached_loop_does_not_stall_another_detached_loop() -> None:
    released = threading.Event()

    async def blocked() -> bool:
        return released.wait(timeout=5)

    async def release() -> None:
        released.set()

    waiting = DetachedLoop().submit(blocked(), None)
    DetachedLoop().submit(release(), None).result(timeout=5)

    assert waiting.result(timeout=5)


def test_detached_loop_finishes_pending_callback_before_closing() -> None:
    entered: Future[tuple[asyncio.AbstractEventLoop, threading.Thread, asyncio.Event]] = Future()

    async def callback() -> str:
        release = asyncio.Event()
        entered.set_result((asyncio.get_running_loop(), threading.current_thread(), release))
        await release.wait()
        return "finished"

    finished = DetachedLoop().submit(callback(), None)
    loop, thread, release = entered.result(timeout=5)
    loop.call_soon_threadsafe(release.set)

    assert finished.result(timeout=5) == "finished"
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert loop.is_closed()


def test_detached_loop_keeps_serving_after_its_callback_stops_it() -> None:
    detached_loop = DetachedLoop()
    entered: Future[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = Future()

    async def waiting() -> str:
        release = asyncio.Event()
        entered.set_result((asyncio.get_running_loop(), release))
        await release.wait()
        return "released"

    async def stop() -> None:
        asyncio.get_running_loop().stop()

    waited = detached_loop.submit(waiting(), None)
    loop, release = entered.result(timeout=5)
    detached_loop.submit(stop(), None).result(timeout=5)
    loop.call_soon_threadsafe(release.set)

    assert waited.result(timeout=5) == "released"


async def _record_exit(exits: list[str]) -> AsyncGenerator[int, None]:
    try:
        yield 1
    except GeneratorExit:
        await asyncio.sleep(0)
        exits.append("closed")
        raise


def test_detached_loop_cancels_timers_its_callback_leaves_scheduled() -> None:
    fired: list[str] = []

    async def callback() -> asyncio.TimerHandle:
        return asyncio.get_running_loop().call_later(60, fired.append, "fired")

    timer = DetachedLoop().submit(callback(), None).result(timeout=5)

    assert timer.cancelled()


def test_detached_loop_closes_async_generator_its_callback_abandons() -> None:
    exits: list[str] = []

    async def callback() -> int:
        return await anext(_record_exit(exits))

    assert DetachedLoop().submit(callback(), None).result(timeout=5) == 1
    assert exits == ["closed"]


def test_detached_loop_closes_async_generator_its_callback_keeps() -> None:
    exits: list[str] = []
    kept: list[AsyncGenerator[int, None]] = []

    async def callback() -> int:
        iterator = _record_exit(exits)
        kept.append(iterator)
        return await anext(iterator)

    assert DetachedLoop().submit(callback(), None).result(timeout=5) == 1
    assert exits == ["closed"]


def test_detached_loop_closes_async_generator_its_callback_drops_in_another_thread() -> None:
    exits: list[str] = []

    async def callback() -> int:
        iterators = [_record_exit(exits)]
        number = await anext(iterators[0])
        await asyncio.get_running_loop().run_in_executor(None, iterators.clear)
        return number

    assert DetachedLoop().submit(callback(), None).result(timeout=5) == 1
    assert exits == ["closed"]


def test_detached_loop_closes_abandoned_async_generator_while_callback_runs() -> None:
    async def holding(lock: asyncio.Lock) -> AsyncGenerator[None, None]:
        async with lock:
            yield None

    async def callback() -> bool:
        lock = asyncio.Lock()
        await anext(holding(lock))
        async with asyncio.timeout(5):
            await lock.acquire()
        return lock.locked()

    assert DetachedLoop().submit(callback(), None).result(timeout=10)


def test_detached_loop_retires_timers_scheduled_while_closing_async_generators() -> None:
    timers: list[asyncio.TimerHandle] = []

    async def scheduling() -> AsyncGenerator[None, None]:
        try:
            yield None
        finally:
            timers.append(asyncio.get_running_loop().call_later(60, timers.clear))

    async def callback() -> None:
        await anext(scheduling())

    DetachedLoop().submit(callback(), None).result(timeout=5)

    assert [timer.cancelled() for timer in timers] == [True]


def test_detached_loop_keeps_timers_and_async_generators_of_running_callbacks() -> None:
    detached_loop = DetachedLoop()
    exits: list[str] = []
    kept: list[AsyncGenerator[int, None]] = []
    entered: Future[tuple[asyncio.AbstractEventLoop, asyncio.TimerHandle, asyncio.Event]] = Future()

    async def waiting() -> None:
        loop = asyncio.get_running_loop()
        release = asyncio.Event()
        iterator = _record_exit(exits)
        kept.append(iterator)
        await anext(iterator)
        entered.set_result((loop, loop.call_later(60, release.set), release))
        await release.wait()

    waited = detached_loop.submit(waiting(), None)
    loop, timer, release = entered.result(timeout=5)
    detached_loop.submit(asyncio.sleep(0), None).result(timeout=5)

    assert (timer.cancelled(), exits) == (False, [])
    loop.call_soon_threadsafe(release.set)
    waited.result(timeout=5)
    assert (timer.cancelled(), exits) == (True, ["closed"])


def test_detached_loop_closes_async_generator_abandoned_after_its_callback() -> None:
    detached_loop = DetachedLoop()
    closed: Future[str] = Future()

    async def numbers() -> AsyncGenerator[int, None]:
        try:
            yield 1
        except GeneratorExit:
            closed.set_result("closed")
            raise

    async def late() -> None:
        await anext(numbers())

    async def callback() -> None:
        asyncio.get_running_loop().call_soon(asyncio.ensure_future, late())

    detached_loop.submit(callback(), None).result(timeout=5)

    assert closed.result(timeout=5) == "closed"


@pytest.mark.usefixtures("capture_events")
def test_async_sanitizers_without_loop_run_on_separate_event_loops() -> None:
    loops: dict[str, asyncio.AbstractEventLoop] = {}

    async def first(_event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        loops["first"] = asyncio.get_running_loop()
        return fields

    async def second(_event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        loops["second"] = asyncio.get_running_loop()
        return fields

    guardrails.register_mark_sanitize("python-separate-callback-loop-first", 0, first)
    guardrails.register_mark_sanitize("python-separate-callback-loop-second", 1, second)
    try:
        scope.event("separate-callback-loops", data={"raw": True})
        subscribers.flush()
    finally:
        guardrails.deregister_mark_sanitize("python-separate-callback-loop-second")
        guardrails.deregister_mark_sanitize("python-separate-callback-loop-first")

    assert loops["first"] is not loops["second"]


@pytest.mark.usefixtures("capture_events")
def test_async_sanitizer_without_loop_closes_its_event_loop_after_deregistration() -> None:
    served: list[tuple[asyncio.AbstractEventLoop, threading.Thread]] = []

    async def sanitize(_event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        served.append((asyncio.get_running_loop(), threading.current_thread()))
        return fields

    guardrails.register_mark_sanitize("python-closed-callback-loop", 0, sanitize)
    try:
        scope.event("closed-callback-loop", data={"raw": True})
        subscribers.flush()
    finally:
        guardrails.deregister_mark_sanitize("python-closed-callback-loop")

    loop, thread = served[0]
    thread.join(timeout=5)
    assert not thread.is_alive()
    assert loop.is_closed()


def test_scope_start_and_end_sanitizers_cover_category_profile(capture_events) -> None:
    _capture_name, events = capture_events

    def sanitize(_event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        profile = dict(fields["category_profile"] or {})
        profile["subtype"] = "sanitized"
        return {"data": None, "category_profile": profile, "metadata": {"safe": True}}

    guardrails.register_scope_sanitize_start("python-scope-start", 0, sanitize)
    guardrails.register_scope_sanitize_end("python-scope-end", 0, sanitize)
    try:
        handle = scope.push(
            "generic",
            nemo_relay.ScopeType.Custom,
            data={"secret": "start"},
            metadata={"secret": "start"},
            input={"secret": "input"},
        )
        scope.pop(handle, output={"secret": "output"}, metadata={"secret": "end"})
        subscribers.flush()
    finally:
        guardrails.deregister_scope_sanitize_start("python-scope-start")
        guardrails.deregister_scope_sanitize_end("python-scope-end")

    lifecycle = [event for event in events if event.name == "generic"]
    assert len(lifecycle) == 2
    assert all(event.data is None for event in lifecycle)
    assert all(event.metadata == {"safe": True} for event in lifecycle)
    assert all(event.category_profile["subtype"] == "sanitized" for event in lifecycle)


def test_scope_local_event_sanitizers_are_inherited_and_cleaned_up(capture_events) -> None:
    _capture_name, events = capture_events

    def sanitize(_event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
        return {
            "data": {"scope_local": True},
            "category_profile": fields["category_profile"],
            "metadata": fields["metadata"],
        }

    owner = scope.push("owner", nemo_relay.ScopeType.Agent)
    try:
        scope_local.register_mark_sanitize(owner, "python-local-mark", 0, sanitize)
        scope.event("inside", data={"raw": True})
        child = scope.push("child", nemo_relay.ScopeType.Function)
        try:
            scope.event("inherited", data={"raw": True})
        finally:
            scope.pop(child)
    finally:
        scope.pop(owner)
    scope.event("outside", data={"raw": True})
    subscribers.flush()

    marks = {event.name: event for event in events if event.kind == "mark"}
    assert marks["inside"].data == {"scope_local": True}
    assert marks["inherited"].data == {"scope_local": True}
    assert marks["outside"].data == {"raw": True}


async def test_in_process_plugin_event_sanitizers_are_removed_on_clear(capture_events) -> None:
    class EventPlugin:
        def validate(self, _config) -> None:
            return None

        def register(self, _config, context) -> None:
            def sanitize(_event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
                return {
                    "data": {"plugin": True},
                    "category_profile": fields["category_profile"],
                    "metadata": fields["metadata"],
                }

            context.register_mark_sanitize_guardrail("mark", 0, sanitize)

    kind = "python.test_event_sanitizer"
    _capture_name, events = capture_events
    plugin.register(kind, cast(plugin.Plugin, EventPlugin()))
    activation: plugin.PluginHostActivation | None = None
    try:
        activation = await plugin.initialize(plugin.PluginConfig(components=[plugin.ComponentSpec(kind=kind)]))
        scope.event("configured", data={"raw": True})
        await subscribers.flush_async()
        await activation.close()
        scope.event("cleared", data={"raw": True})
        await subscribers.flush_async()
    finally:
        if activation is not None:
            await activation.close()
        plugin.deregister(kind)

    marks = {event.name: event for event in events if event.kind == "mark"}
    assert marks["configured"].data == {"plugin": True}
    assert marks["cleared"].data == {"raw": True}


async def test_in_process_plugin_rolls_back_event_sanitizer_when_registration_fails(capture_events) -> None:
    class FailingPlugin:
        def validate(self, _config) -> None:
            return None

        def register(self, _config, context) -> Never:
            def sanitize(_event: nemo_relay.Event, fields: EventSanitizeFields) -> EventSanitizeFields:
                return {
                    "data": {"leaked": True},
                    "category_profile": fields["category_profile"],
                    "metadata": fields["metadata"],
                }

            context.register_mark_sanitize_guardrail("mark", 0, sanitize)
            raise RuntimeError("registration failed")

    kind = "python.test_event_sanitizer_rollback"
    plugin.register(kind, cast(plugin.Plugin, FailingPlugin()))
    _capture_name, events = capture_events
    try:
        with pytest.raises(RuntimeError, match="registration failed"):
            await plugin.initialize(plugin.PluginConfig(components=[plugin.ComponentSpec(kind=kind)]))
        scope.event("after-failure", data={"raw": True})
        await subscribers.flush_async()
        assert events[-1].data == {"raw": True}
    finally:
        plugin.deregister(kind)
