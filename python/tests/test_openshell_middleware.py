# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

import asyncio
from uuid import uuid4

import pytest

from nemo_relay import (
    Json,
    deregister_traffic_check,
    register_traffic_check,
    start_openshell_middleware,
)


@pytest.mark.asyncio
async def test_openshell_middleware_restarts_with_registered_callback() -> None:
    name = f"python-openshell-{uuid4()}"
    config = {"http_request": name}

    async def allow(_input: Json) -> Json:
        return {"decision": {"action": "allow"}}

    register_traffic_check(name, allow)
    try:
        address = "127.0.0.1:0"
        for _ in range(3):
            service = await start_openshell_middleware(address, config)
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

        assert deregister_traffic_check(name)
        with pytest.raises(RuntimeError, match=name):
            await start_openshell_middleware(address, config)
    finally:
        deregister_traffic_check(name)


@pytest.mark.asyncio
async def test_openshell_concurrent_close_shares_timeout_after_cancelling_first_waiter() -> None:
    grpc = pytest.importorskip("grpc")
    name = f"python-openshell-close-{uuid4()}"
    register_traffic_check(name, lambda _input: {"decision": {"action": "allow"}})
    try:
        service = await start_openshell_middleware("127.0.0.1:0", {"http_request": name})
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
        deregister_traffic_check(name)
