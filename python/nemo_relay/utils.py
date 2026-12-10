# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Run async work synchronously while preserving NeMo Relay scope context."""

import asyncio
import contextvars
from collections.abc import Coroutine
from concurrent.futures import ThreadPoolExecutor
from typing import Any, TypeVar

from nemo_relay._context import ensure_scope_stack
from nemo_relay._native import capture_thread_scope_stack, restore_thread_scope_stack

_T = TypeVar("_T")


# ---------------------------------------------------------------------------
# Sync-to-async bridge
# ---------------------------------------------------------------------------
def run_sync(coro: Coroutine[Any, Any, _T]) -> _T:
    """Run *coro* synchronously, handling the case where an event loop is
    already running.

    When offloading to a ThreadPoolExecutor worker, this helper propagates
    both Python contextvars and the Rust thread-local scope stack so that
    NeMo Relay telemetry is preserved on the worker thread.
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        # No loop running -- we can just use asyncio.run.
        return asyncio.run(coro)

    # Loop already running -- offload to a worker thread.
    # Propagate contextvars and scope stack to the worker thread.
    ensure_scope_stack()
    context = contextvars.copy_context()
    binding = capture_thread_scope_stack()

    def _run_with_scope_stack() -> _T:
        restore_thread_scope_stack(binding)
        return context.run(lambda: asyncio.run(coro))

    with ThreadPoolExecutor(max_workers=1) as executor:
        try:
            future = executor.submit(_run_with_scope_stack)
        except RuntimeError:
            coro.close()
            raise
        return future.result()
