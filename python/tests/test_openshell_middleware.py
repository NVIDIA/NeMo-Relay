# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
import json
import os
from collections.abc import Callable
from pathlib import Path
from uuid import uuid4

import pytest

from nemo_relay import openshell


@pytest.mark.asyncio
async def test_openshell_middleware_restarts_with_registered_callback() -> None:
    name = f"python-openshell-{uuid4()}"
    config = {"http_request": name}

    async def allow(_input: openshell.HookInput) -> openshell.HookOutcome:
        return {"decision": {"action": "allow"}}

    openshell.register_check(name, allow)
    try:
        address = "127.0.0.1:0"
        for _ in range(3):
            service = await openshell.start(address, config)
            try:
                address = service.address
                host, port = address.rsplit(":", 1)
                assert host == "127.0.0.1"
                assert int(port) > 0
                _, writer = await asyncio.wait_for(asyncio.open_connection(host, int(port)), 5)
                writer.close()
                await writer.wait_closed()
            finally:
                first, second = await asyncio.gather(service.close(), service.close())
            assert first is second is None
            assert await service.close() is None

        assert openshell.deregister_check(name)
        with pytest.raises(RuntimeError, match=name):
            await openshell.start(address, config)
    finally:
        openshell.deregister_check(name)


@pytest.mark.asyncio
async def test_openshell_concurrent_close_shares_timeout_after_cancelling_first_waiter() -> None:
    grpc = pytest.importorskip("grpc")
    name = f"python-openshell-close-{uuid4()}"
    openshell.register_check(name, lambda _input: {"decision": {"action": "allow"}})
    try:
        service = await openshell.start("127.0.0.1:0", {"http_request": name})
        try:
            async with grpc.aio.insecure_channel(service.address) as channel:
                # Keep the request side open while Relay waits for the first hook event.
                call = channel.stream_stream("/openshell.middleware.v1.HttpHooks/EvaluateHttpRequestHook")(timeout=12)
                try:
                    await asyncio.wait_for(call.initial_metadata(), 5)
                    first = asyncio.ensure_future(service.close())
                    second = asyncio.ensure_future(service.close())
                    third = asyncio.ensure_future(service.close())
                    done, _ = await asyncio.wait(
                        (first, second, third), timeout=0.2, return_when=asyncio.FIRST_COMPLETED
                    )
                    assert not done, "close finished while the gRPC stream was active"

                    first.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await first
                    outcomes = await asyncio.wait_for(asyncio.gather(second, third, return_exceptions=True), 8)
                    assert all(isinstance(outcome, RuntimeError) for outcome in outcomes)
                    assert str(outcomes[0]) == str(outcomes[1])
                    assert "OpenShell middleware shutdown timed out" in str(outcomes[0])
                finally:
                    call.cancel()
        finally:
            # A failed assertion should still release the listener.
            await asyncio.gather(service.close(), return_exceptions=True)
    finally:
        openshell.deregister_check(name)


async def run_hook_exchange(service: openshell.Service, scenario: str) -> dict:
    executable = os.environ.get(
        "NEMO_RELAY_TEST_OPENSHELL_HOOK_CLIENT",
        str(Path(__file__).resolve().parents[2] / "target/debug/nemo-relay-openshell-hook-client"),
    )
    process = await asyncio.create_subprocess_exec(
        executable,
        "--endpoint",
        f"http://{service.address}",
        "--scenario",
        scenario,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        output, errors = await asyncio.wait_for(process.communicate(), 15)
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()
    assert process.returncode == 0, errors.decode()
    result = json.loads(output)
    assert result["scenario"] == scenario
    return result


def hook_callback(
    scenario: str, observed: list[openshell.HookInput]
) -> Callable[[openshell.HookInput], openshell.HookOutcome]:
    def check(value: openshell.HookInput) -> openshell.HookOutcome:
        observed.append(value)
        context = value["context"]
        event = value["event"]
        assert isinstance(context, dict)
        assert isinstance(event, dict)
        assert context["hook"] == "http_request"
        request_id = context["request_id"]
        assert isinstance(request_id, str)
        exchange_token = list(request_id.encode())
        phase = event["phase"]
        if phase == "http_head":
            assert value["state"] == []
            if context["path"] == "/relay-fixture/error":
                raise RuntimeError("application hook failed")
            if context["path"] == "/relay-fixture/invalid":
                return {"decision": {"action": "replace_text", "text": "invalid at HTTP head"}}
            assert context["path"] == "/v1/responses"
            return {"decision": {"action": "inspect_body"}, "state": [*exchange_token, 1]}
        if phase == "http_begin":
            assert value["state"] == [*exchange_token, 1]
            return {"decision": {"action": "allow"}, "state": [*exchange_token, 2]}
        if phase == "http_body":
            assert value["state"] == [*exchange_token, 2]
            data = event["data"]
            assert isinstance(data, list)
            assert all(isinstance(byte, int) for byte in data)
            body = json.loads(bytes(data))
            assert body == {
                "model": "fixture-model",
                "input": "fixture input",
                "metadata": {"relay_smoke_marker": "original"},
            }
            if scenario == "rewrite":
                body["metadata"]["relay_smoke_marker"] = "raw-request-rewritten"
                return {
                    "decision": {"action": "replace_bytes", "data": list(json.dumps(body).encode())},
                    "state": [*exchange_token, 3],
                }
            return {"decision": {"action": "deny" if scenario == "deny" else "allow"}, "state": [*exchange_token, 3]}
        assert phase == "session_end"
        return {"decision": {"action": "allow"}}

    return check


@pytest.mark.asyncio
@pytest.mark.parametrize("asynchronous", [False, True], ids=["sync", "async"])
@pytest.mark.parametrize("scenario", ["allow", "rewrite", "deny", "callback-error", "invalid-decision"])
async def test_openshell_application_callback_exchange(scenario: str, asynchronous: bool) -> None:
    name = f"python-openshell-exchange-{uuid4()}"
    observed: list[openshell.HookInput] = []
    check = hook_callback(scenario, observed)

    async def asynchronous_check(value: openshell.HookInput) -> openshell.HookOutcome:
        await asyncio.sleep(0)
        return check(value)

    openshell.register_check(name, asynchronous_check if asynchronous else check)
    try:
        service = await openshell.start("127.0.0.1:0", {"http_request": name})
        try:
            assert isinstance(service, openshell.Service)
            result = await run_hook_exchange(service, scenario)
            expected_action = {"rewrite": "replace", "callback-error": "error", "invalid-decision": "error"}.get(
                scenario, scenario
            )
            assert result["action"] == expected_action
            if scenario == "rewrite":
                assert json.loads(result["replacement"])["metadata"]["relay_smoke_marker"] == "raw-request-rewritten"
            else:
                assert result["replacement"] is None
            if scenario in {"callback-error", "invalid-decision"}:
                assert result["grpc_code"] == "FailedPrecondition"
                assert not any(value["event"]["phase"] == "http_body" for value in observed)
                assert (await run_hook_exchange(service, "allow"))["action"] == "allow"
            else:
                assert result["grpc_code"] is None
                # Concurrent exchanges must each start with empty state and retain their own transitions.
                results = await asyncio.gather(
                    run_hook_exchange(service, scenario), run_hook_exchange(service, scenario)
                )
                assert all(result["action"] == expected_action for result in results)
            phases = [value["event"]["phase"] for value in observed]
            assert "http_head" in phases
            assert "http_begin" in phases
            assert "http_body" in phases
            request_ids = [
                value["context"]["request_id"] for value in observed if value["event"]["phase"] == "http_head"
            ]
            assert len(set(request_ids)) == len(request_ids)
        finally:
            await service.close()
    finally:
        openshell.deregister_check(name)


@pytest.mark.asyncio
async def test_openshell_listener_retains_selected_callback_after_deregistration() -> None:
    name = f"python-openshell-selection-{uuid4()}"
    original_events: list[openshell.HookInput] = []
    replacement_events: list[openshell.HookInput] = []
    openshell.register_check(name, hook_callback("allow", original_events))
    try:
        original_service = await openshell.start("127.0.0.1:0", {"http_request": name})
        try:
            assert openshell.deregister_check(name)
            assert not openshell.deregister_check(name)
            with pytest.raises(RuntimeError, match=name):
                await openshell.start("127.0.0.1:0", {"http_request": name})
            assert (await run_hook_exchange(original_service, "allow"))["action"] == "allow"
            openshell.register_check(name, hook_callback("rewrite", replacement_events))
            replacement_service = await openshell.start("127.0.0.1:0", {"http_request": name})
            try:
                assert (await run_hook_exchange(replacement_service, "rewrite"))["action"] == "replace"
                original_count = len(original_events)
                replacement_count = len(replacement_events)
                assert (await run_hook_exchange(original_service, "allow"))["action"] == "allow"
                assert len(original_events) > original_count
                assert len(replacement_events) == replacement_count
            finally:
                await replacement_service.close()
        finally:
            await original_service.close()
    finally:
        openshell.deregister_check(name)
    with pytest.raises(RuntimeError, match=name):
        await openshell.start("127.0.0.1:0", {"http_request": name})
