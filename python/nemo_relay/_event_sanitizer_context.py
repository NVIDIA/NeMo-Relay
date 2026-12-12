# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Track queued publication callbacks on their originating event loop."""

from __future__ import annotations

import asyncio
import inspect
import os
from collections.abc import AsyncIterator, Awaitable, Callable, Coroutine, Generator
from concurrent.futures import Future
from contextlib import suppress
from contextvars import Context, ContextVar
from threading import Event, Lock, Thread
from typing import Any, Final, TypeVar
from weakref import WeakSet

_T = TypeVar("_T")


class _CallbackState:
    """Shared liveness for contexts copied from one publication callback."""

    __slots__ = ("active",)

    def __init__(self) -> None:
        self.active = True


_ACTIVE: ContextVar[_CallbackState | None] = ContextVar("nemo_relay_event_sanitizer_active", default=None)


def callback_active() -> bool:
    """Return whether the current context is running queued publication work."""
    state = _ACTIVE.get()
    return state is not None and state.active


async def _await_result(result: Awaitable[Any], state: _CallbackState, owner: bool) -> Any:
    token = _ACTIVE.set(state)
    try:
        return await result
    finally:
        if owner:
            state.active = False
        _ACTIVE.reset(token)


class _CallbackOwner:
    __slots__ = ("active", "loop", "tasks")

    def __init__(self, loop: asyncio.AbstractEventLoop) -> None:
        self.active = True
        self.loop = loop
        self.tasks: set[asyncio.Task[object]] = set()


_OWNER: Final[ContextVar[_CallbackOwner | None]] = ContextVar("nemo_relay_detached_callback", default=None)


def loop_serves(loop: asyncio.AbstractEventLoop, context: Context) -> bool:
    owner = context.get(_OWNER)
    return owner is None or owner.active or owner.loop is not loop


def _owned_task(
    loop: asyncio.AbstractEventLoop,
    coro: Generator[Any, None, _T] | Coroutine[Any, Any, _T],
    **kwargs: Any,
) -> asyncio.Task[_T]:
    task = asyncio.Task(coro, loop=loop, **kwargs)
    owner = _OWNER.get()
    if owner is not None and owner.active and owner.loop is loop:
        owner.tasks.add(task)
        task.add_done_callback(owner.tasks.discard)
    return task


async def _own(awaitable: Awaitable[_T]) -> _T:
    owner = _CallbackOwner(asyncio.get_running_loop())
    _OWNER.set(owner)
    try:
        return await awaitable
    finally:
        try:
            while owner.tasks:
                for task in owner.tasks:
                    task.cancel()
                await asyncio.wait(owner.tasks)
        finally:
            owner.active = False


def _new_loop() -> asyncio.AbstractEventLoop:
    loop = asyncio.new_event_loop()
    loop.set_task_factory(_owned_task)
    return loop


def _serve(runner: asyncio.Runner, closing: Event) -> None:
    with runner:
        loop = runner.get_loop()
        while not closing.is_set():
            with suppress(KeyboardInterrupt, SystemExit):
                loop.run_forever()


def _stop_serving(loop: asyncio.AbstractEventLoop, closing: Event) -> None:
    closing.set()
    loop.stop()


_DETACHED_LOOPS: Final[WeakSet[DetachedLoop]] = WeakSet()


class DetachedLoop:
    __slots__ = ("__weakref__", "_closing", "_lock", "_loop", "_pending")

    def __init__(self) -> None:
        self._closing = Event()
        self._lock = Lock()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._pending: set[Future[None]] = set()
        _DETACHED_LOOPS.add(self)

    def __del__(self) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(_stop_serving, self._loop, self._closing, context=Context())

    def submit(self, awaitable: Awaitable[_T], context: Context | None) -> Future[_T]:
        with self._lock:
            loop = self._loop
            if loop is None:
                runner = asyncio.Runner(loop_factory=_new_loop)
                loop = Context().run(runner.get_loop)
                serving = Thread(target=_serve, args=(runner, self._closing), name="nemo-relay-callback", daemon=True)
                try:
                    Context().run(serving.start)
                except RuntimeError:
                    loop.close()
                    raise
                self._loop = loop
        scheduling = Context() if context is None else context.copy()
        scheduling.run(_OWNER.set, None)
        outcome: Future[_T] = Future()
        scheduled = scheduling.run(lambda: asyncio.run_coroutine_threadsafe(self._settle(awaitable, outcome), loop))
        self._pending.add(scheduled)
        scheduled.add_done_callback(self._pending.discard)
        return outcome

    async def _settle(self, awaitable: Awaitable[_T], outcome: Future[_T]) -> None:
        try:
            result = await _own(awaitable)
        except BaseException as error:
            outcome.set_exception(error)
            raise
        outcome.set_result(result)

    def _after_fork_child(self) -> None:
        self._lock = Lock()
        self._loop = None
        self._pending = set()


def _after_fork_child() -> None:
    for detached_loop in _DETACHED_LOOPS:
        detached_loop._after_fork_child()


if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork_child)


async def drive_stream_future(driver: Any) -> Any:
    """Poll a native streaming future locally, awaiting only pending work."""
    try:
        while True:
            ready, result = driver.poll()
            if ready:
                return result
            await result
    finally:
        driver.cancel()


def loop_affine(callback: Callable[..., Any], *, sanitizer: bool = False) -> Callable[..., Awaitable[Any]]:
    """Defer a callback's synchronous prelude to the awaiting event-loop task."""

    async def wrapped(*args: Any) -> Any:
        result = invoke(callback, *args) if sanitizer else callback(*args)
        if inspect.isawaitable(result):
            return await result
        return result

    return wrapped


def async_iter_next(iterator: Any) -> Coroutine[Any, Any, Any]:
    """Validate the iterator then await its next item on event-loop thread."""
    if not isinstance(iterator, AsyncIterator):
        raise TypeError(f"expected an asynchronous iterator, got {type(iterator).__name__!r}.")

    return _anext_on_event_loop(iterator)


async def _anext_on_event_loop(iterator: AsyncIterator[Any]) -> Any:
    return await anext(iterator)


async def async_iter_close(iterator: Any) -> None:
    """Invoke and await ``aclose`` on the current event-loop thread when present."""
    close = getattr(iterator, "aclose", None)
    if close is not None:
        await close()


def invoke(callback: Callable[..., Any], *args: Any) -> Any:
    """Invoke queued publication work while marking its execution context."""
    state = _ACTIVE.get()
    owner = state is None or not state.active
    if owner:
        state = _CallbackState()
    assert state is not None
    token = _ACTIVE.set(state)
    try:
        result = callback(*args)
    except BaseException:
        if owner:
            state.active = False
        raise
    finally:
        _ACTIVE.reset(token)
    if inspect.isawaitable(result):
        return _await_result(result, state, owner)
    if owner:
        state.active = False
    return result
