# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for Python utility helpers."""

import asyncio
import os
import subprocess
import sys
import textwrap
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

import nemo_relay
from nemo_relay.utils import run_sync


@pytest.mark.parametrize("from_async", [False, True])
def test_run_sync(from_async: bool) -> None:
    """
    Test that run_sync correctly propagates the NeMo Relay scope stack to the worker thread,
    and that it can be called from inside a running loop and outside a running loop.
    """
    scope_stack = nemo_relay.get_scope_stack()
    assert scope_stack is not None

    async def coro_fn() -> int:
        thread_scope_stack = nemo_relay.get_scope_stack()
        assert thread_scope_stack is scope_stack
        return 1

    if from_async:

        async def runner() -> int:
            return run_sync(coro_fn())

        assert asyncio.run(runner()) == 1
    else:
        assert run_sync(coro_fn()) == 1


def test_run_sync_nests_beyond_a_default_thread_pool() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import asyncio

                from nemo_relay.utils import run_sync

                async def nest(depth):
                    if depth == 0:
                        return 0
                    return run_sync(nest(depth - 1)) + 1

                assert asyncio.run(nest(33)) == 33
                """
            ),
        ],
        capture_output=True,
        text=True,
        timeout=40,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires os.fork")
def test_run_sync_runs_in_a_forked_child() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import asyncio
                import os
                import signal
                import traceback

                from nemo_relay.utils import run_sync

                async def value():
                    return 1

                async def call():
                    return run_sync(value())

                assert asyncio.run(call()) == 1
                child = os.fork()
                if child == 0:
                    signal.alarm(15)
                    try:
                        assert asyncio.run(call()) == 1
                        os._exit(0)
                    except BaseException:
                        traceback.print_exc()
                        os._exit(1)
                _, status = os.waitpid(child, 0)
                assert os.waitstatus_to_exitcode(status) == 0, status
                """
            ),
        ],
        capture_output=True,
        text=True,
        timeout=40,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


def test_run_sync_keeps_a_thread_bound_stack() -> None:
    stack = nemo_relay.create_scope_stack()

    async def current_scope() -> str:
        return nemo_relay.scope.get_handle().uuid

    async def read_through_run_sync() -> str:
        return run_sync(current_scope())

    def inspect_worker() -> None:
        nemo_relay.set_thread_scope_stack(stack)
        with nemo_relay.scope.scope("bound-parent", nemo_relay.ScopeType.Agent) as parent:
            assert asyncio.run(read_through_run_sync()) == parent.uuid

    with ThreadPoolExecutor(max_workers=1) as executor:
        executor.submit(inspect_worker).result(timeout=5)


async def test_run_sync_closes_the_coroutine_when_its_thread_cannot_start(monkeypatch: pytest.MonkeyPatch) -> None:
    async def value() -> int:
        return 1

    def refuse_start(thread: threading.Thread) -> None:
        raise RuntimeError("can't start new thread")

    coroutine = value()
    with monkeypatch.context() as patch:
        patch.setattr(threading.Thread, "start", refuse_start)
        with pytest.raises(RuntimeError, match="can't start new thread"):
            run_sync(coroutine)

    with pytest.raises(RuntimeError, match="cannot reuse already awaited coroutine"):
        coroutine.send(None)
