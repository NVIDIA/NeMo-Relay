# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Track queued publication callbacks on their originating event loop."""

from __future__ import annotations

import asyncio
import inspect
import os
import sys
from collections import deque
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable, Coroutine, Generator
from concurrent.futures import Future, InvalidStateError, _base
from contextlib import suppress
from contextvars import Context, ContextVar, copy_context
from threading import Event, Lock, Thread
from typing import Any, Final, Never, TypeVar, TypeVarTuple, Unpack
from weakref import WeakSet, ref

_T = TypeVar("_T")
_Ts = TypeVarTuple("_Ts")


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
    __slots__ = ("abandoned", "active", "closing", "has_asyncgens", "loop", "tasks", "timers")

    def __init__(self, loop: _DetachedEventLoop) -> None:
        self.active = True
        self.loop = loop
        self.tasks: set[asyncio.Task[object]] = set()
        self.closing: set[asyncio.Task[object]] = set()
        self.timers: WeakSet[asyncio.TimerHandle] | None = None
        self.has_asyncgens = False
        self.abandoned: deque[tuple[AsyncGenerator[object, Never], Context]] = deque()

    def own_timer(self, timer: asyncio.TimerHandle) -> None:
        if self.timers is None:
            self.timers = WeakSet()
        self.timers.add(timer)

    def own_asyncgen(self, asyncgen: AsyncGenerator[object, Never]) -> None:
        self.has_asyncgens = True
        self.loop.asyncgen_owners[id(asyncgen)] = (self, ref(asyncgen), copy_context())

    def abandon(self, asyncgen: AsyncGenerator[object, Never], context: Context) -> None:
        self.abandoned.append((asyncgen, context))
        self.loop.call_soon_threadsafe(self.close_abandoned)

    def abandon_kept(self) -> None:
        self.has_asyncgens = False
        owners = self.loop.asyncgen_owners
        for key, (owner, asyncgen, context) in list(owners.items()):
            if owner is self and owners.pop(key, None) is not None:
                kept = asyncgen()
                if kept is not None:
                    self.abandoned.append((kept, context))

    def close_abandoned(self) -> None:
        while self.abandoned:
            asyncgen, context = self.abandoned.popleft()
            closing = self.loop.create_task(asyncgen.aclose(), context=context)
            self.closing.add(closing)
            closing.add_done_callback(self.closing.discard)


_OWNER: Final[ContextVar[_CallbackOwner | None]] = ContextVar("nemo_relay_detached_callback", default=None)


def loop_serves(loop: asyncio.AbstractEventLoop, context: Context) -> bool:
    owner = context.get(_OWNER)
    return owner is None or owner.active or owner.loop is not loop


def _owned_task(
    loop: asyncio.AbstractEventLoop,
    coro: Generator[Any, None, _T] | Coroutine[Any, Any, _T],
    *,
    context: Context | None = None,
    **kwargs: Any,
) -> asyncio.Task[_T]:
    task = asyncio.Task(coro, loop=loop, context=context, **kwargs)
    owner = _OWNER.get() if context is None else context.get(_OWNER)
    if owner is not None and owner.active and owner.loop is loop:
        owner.tasks.add(task)
        task.add_done_callback(owner.tasks.discard)
    return task


async def _own(loop: _DetachedEventLoop, awaitable: Awaitable[_T]) -> _T:
    owner = _CallbackOwner(loop)
    _OWNER.set(owner)
    try:
        return await awaitable
    finally:
        try:
            while owner.tasks or owner.abandoned or owner.has_asyncgens:
                owner.close_abandoned()
                if owner.tasks:
                    for task in owner.tasks:
                        if task not in owner.closing:
                            task.cancel()
                    await asyncio.wait(owner.tasks)
                elif owner.has_asyncgens:
                    owner.abandon_kept()
        finally:
            owner.active = False
            if owner.timers is not None:
                for timer in owner.timers:
                    timer.cancel()


def _track_asyncgens(loop: _DetachedEventLoop) -> None:
    hooks = sys.get_asyncgen_hooks()
    loop_firstiter = hooks.firstiter
    loop_finalizer = hooks.finalizer
    assert loop_firstiter is not None and loop_finalizer is not None

    def firstiter(asyncgen: AsyncGenerator[object, Never]) -> None:
        owner = _OWNER.get()
        if owner is not None and owner.active and owner.loop is loop:
            owner.own_asyncgen(asyncgen)
        else:
            loop.asyncgen_owners.pop(id(asyncgen), None)
        loop_firstiter(asyncgen)

    def finalizer(asyncgen: AsyncGenerator[object, Never]) -> None:
        entry = loop.asyncgen_owners.pop(id(asyncgen), None)
        if entry is None or loop.is_closed():
            loop_finalizer(asyncgen)
        else:
            owner, _, context = entry
            owner.abandon(asyncgen, context)

    sys.set_asyncgen_hooks(firstiter=firstiter, finalizer=finalizer)


if sys.platform == "win32":
    _EventLoop = asyncio.ProactorEventLoop
else:
    _EventLoop = asyncio.SelectorEventLoop


class _DetachedEventLoop(_EventLoop):
    def __init__(self) -> None:
        super().__init__()
        self.asyncgen_owners: dict[int, tuple[_CallbackOwner, ref[AsyncGenerator[object, Never]], Context]] = {}
        self.set_task_factory(_owned_task)

    def call_at(
        self,
        when: float,
        callback: Callable[[Unpack[_Ts]], object],
        *args: Unpack[_Ts],
        context: Context | None = None,
    ) -> asyncio.TimerHandle:
        timer = super().call_at(when, callback, *args, context=context)
        owner = _OWNER.get() if context is None else context.get(_OWNER)
        if owner is not None and owner.active and owner.loop is self:
            owner.own_timer(timer)
        return timer

    def run_forever(self) -> None:
        self.call_soon(_track_asyncgens, self)
        super().run_forever()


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


class _DetachedOutcome(Future[_T]):
    __slots__ = ("_scheduled",)

    def __init__(self) -> None:
        super().__init__()
        self._scheduled: Future[None] | None = None

    def bind(self, scheduled: Future[None]) -> None:
        self._scheduled = scheduled

    def cancel(self) -> bool:
        cancelled = super().cancel()
        if cancelled and self._scheduled is not None:
            self._scheduled.cancel()
        return cancelled

    def unlink(self) -> None:
        self._scheduled = None

    def interrupt_by_fork(self) -> None:
        self._scheduled = None
        self._condition._at_fork_reinit()
        if self._state != _base.PENDING:
            return
        # Public settlement invokes callbacks while the process is still in
        # the at-fork hook. Reset inherited synchronization and mark the
        # child-only copy complete without running parent callbacks.
        self._waiters.clear()
        self._done_callbacks.clear()
        self._exception = RuntimeError("detached callback was interrupted by process fork")
        self._state = _base.FINISHED


class DetachedLoop:
    __slots__ = ("__weakref__", "_closing", "_lock", "_loop", "_pending")

    def __init__(self) -> None:
        self._closing = Event()
        self._lock = Lock()
        self._loop: _DetachedEventLoop | None = None
        self._pending: dict[Future[None], _DetachedOutcome[Any]] = {}
        _DETACHED_LOOPS.add(self)

    def __del__(self) -> None:
        if self._loop is not None:
            self._loop.call_soon_threadsafe(_stop_serving, self._loop, self._closing, context=Context())

    def submit(self, awaitable: Awaitable[_T], context: Context | None) -> Future[_T]:
        with self._lock:
            loop = self._loop
            if loop is None:
                created = Context().run(_DetachedEventLoop)
                runner = asyncio.Runner(loop_factory=lambda: created)
                serving = Thread(target=_serve, args=(runner, self._closing), name="nemo-relay-callback", daemon=True)
                try:
                    Context().run(serving.start)
                except RuntimeError:
                    created.close()
                    raise
                loop = self._loop = created
        scheduling = Context() if context is None else context.copy()
        scheduling.run(_OWNER.set, None)
        outcome = _DetachedOutcome[_T]()
        scheduled = scheduling.run(
            lambda: asyncio.run_coroutine_threadsafe(self._settle(loop, awaitable, outcome), loop)
        )
        outcome.bind(scheduled)
        with self._lock:
            self._pending[scheduled] = outcome
        owner = ref(self)

        def discard(completed: Future[None]) -> None:
            outcome.unlink()
            if detached_loop := owner():
                detached_loop._discard(completed)

        scheduled.add_done_callback(discard)
        return outcome

    async def _settle(self, loop: _DetachedEventLoop, awaitable: Awaitable[_T], outcome: Future[_T]) -> None:
        try:
            result = await _own(loop, awaitable)
        except BaseException as error:
            try:
                outcome.set_exception(error)
            except InvalidStateError:
                if not outcome.cancelled():
                    raise
            raise
        try:
            outcome.set_result(result)
        except InvalidStateError:
            if not outcome.cancelled():
                raise

    def _discard(self, scheduled: Future[None]) -> None:
        with self._lock:
            self._pending.pop(scheduled, None)

    def _after_fork_child(self) -> None:
        pending = tuple(self._pending.values())
        self._closing = Event()
        self._lock = Lock()
        self._loop = None
        self._pending = {}
        for outcome in pending:
            outcome.interrupt_by_fork()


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
