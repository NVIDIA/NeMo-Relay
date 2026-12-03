# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exercise runtime inheritance in isolated processes with bounded child lifetimes."""

import os
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires Python fork hooks")
@pytest.mark.parametrize("method", ["direct", "fork", "spawn", "early-callback"])
@pytest.mark.parametrize("initialize_parent", [False, True])
@pytest.mark.parametrize("api", ["async", "sync", "stream"])
def test_runtime_after_fork(tmp_path: Path, method: str, initialize_parent: bool, api: str) -> None:
    script = tmp_path / "runtime_fork.py"
    script.write_text(
        textwrap.dedent(
            """
            import asyncio
            import multiprocessing
            import os
            import signal
            import sys

            callback_results = []
            if sys.argv[1] == "early-callback":
                # Exercise application-first Python child-callback ordering.
                os.register_at_fork(after_in_child=lambda: callback_results.append(job(0)))

            from nemo_relay import LLMRequest, ToolExecutionResult, llm, tools

            async def execute():
                result = await tools.execute("fork-test", {}, lambda args: ToolExecutionResult(args))
                assert result.result == {}

            async def execute_stream():
                async def chunks(_request):
                    yield {"text": "ok"}

                stream = await llm.stream_execute(
                    "fork-stream", LLMRequest({}, {}), chunks, lambda _chunk: None, lambda: {}
                )
                assert [chunk async for chunk in stream] == [{"text": "ok"}]

            def call():
                if sys.argv[3] == "sync":
                    assert tools.request_intercepts("fork-test", {}) == {}
                elif sys.argv[3] == "stream":
                    asyncio.run(execute_stream())
                else:
                    asyncio.run(execute())

            def job(_):
                signal.alarm(15)
                try:
                    call()
                except RuntimeError as error:
                    assert "after fork" in str(error), str(error)
                    assert "spawn" in str(error), str(error)
                    return "rejected"
                finally:
                    signal.alarm(0)
                return "ok"

            if __name__ == "__main__":
                method, initialize = sys.argv[1:3]
                if initialize == "True":
                    call()
                expected = "rejected" if initialize == "True" and method != "spawn" else "ok"
                if method in ("direct", "early-callback"):
                    child = os.fork()
                    if child == 0:
                        try:
                            if method == "early-callback":
                                assert callback_results == [expected], callback_results
                            result = job(0)
                            os._exit(0 if result == expected else 1)
                        except BaseException:
                            import traceback
                            traceback.print_exc()
                            os._exit(2)
                    _, status = os.waitpid(child, 0)
                    assert os.waitstatus_to_exitcode(status) == 0, status
                else:
                    with multiprocessing.get_context(method).Pool(2) as pool:
                        results = pool.map_async(job, range(4)).get(timeout=20)
                        assert results == [expected] * 4, results
                # Forking must not invalidate the parent's runtime.
                call()
            """
        ),
        encoding="utf-8",
    )
    completed = subprocess.run(
        [sys.executable, str(script), method, str(initialize_parent), api],
        capture_output=True,
        text=True,
        timeout=40,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires Python fork hooks")
def test_overlapping_forks_keep_earlier_child_callbacks_guarded() -> None:
    completed = subprocess.run(
        [
            sys.executable,
            "-c",
            textwrap.dedent(
                """
                import asyncio
                import os
                import signal
                import threading
                import traceback

                waiting = threading.Event()
                release = threading.Event()
                statuses = []

                def before_fork():
                    if threading.current_thread().name == "delayed-fork":
                        waiting.set()
                        assert release.wait(timeout=15)

                def after_child():
                    signal.alarm(10)
                    try:
                        asyncio.run(execute())
                    except RuntimeError as error:
                        if "after fork" in str(error):
                            os._exit(0)
                    except BaseException:
                        traceback.print_exc()
                    os._exit(1)

                # Register before Relay so a Python-only child guard would run last.
                os.register_at_fork(before=before_fork, after_in_child=after_child)

                from nemo_relay import ToolExecutionResult, tools

                async def execute():
                    await tools.execute("overlapping-fork", {}, lambda args: ToolExecutionResult(args))

                def fork_and_wait():
                    child = os.fork()
                    if child == 0:
                        os._exit(2)
                    _, status = os.waitpid(child, 0)
                    return os.waitstatus_to_exitcode(status)

                asyncio.run(execute())
                delayed = threading.Thread(
                    name="delayed-fork", target=lambda: statuses.append(fork_and_wait())
                )
                delayed.start()
                try:
                    assert waiting.wait(timeout=10)
                    # Finish another fork while the first before callback is waiting.
                    assert fork_and_wait() == 0
                finally:
                    release.set()
                    delayed.join(timeout=20)
                assert not delayed.is_alive()
                assert statuses == [0], statuses
                asyncio.run(execute())
                """
            ),
        ],
        capture_output=True,
        text=True,
        timeout=40,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr


@pytest.mark.skipif(not hasattr(os, "fork"), reason="requires Python fork hooks")
def test_plugin_close_after_fork_rejects_before_teardown() -> None:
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

                from nemo_relay import plugin

                activation = asyncio.run(plugin.initialize(plugin.PluginConfig()))
                child = os.fork()
                if child == 0:
                    signal.alarm(15)
                    try:
                        for _ in range(2):
                            try:
                                asyncio.run(activation.close())
                            except RuntimeError as error:
                                assert "after fork" in str(error), str(error)
                            else:
                                raise AssertionError("inherited runtime was accepted")
                            assert activation.is_active
                        os._exit(0)
                    except BaseException:
                        traceback.print_exc()
                        os._exit(1)
                _, status = os.waitpid(child, 0)
                assert os.waitstatus_to_exitcode(status) == 0, status
                asyncio.run(activation.close())
                assert not activation.is_active
                """
            ),
        ],
        capture_output=True,
        text=True,
        timeout=40,
    )
    assert completed.returncode == 0, completed.stdout + completed.stderr
