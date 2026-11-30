# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Callbacks sharing the same RPC retain independent limits in both directions."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from typing import Any

import pytest

grpc = pytest.importorskip("grpc")
from nemo_relay_plugin import _api as api  # noqa: E402
from nemo_relay_plugin._message_limits import (  # noqa: E402
    CALLBACK_METADATA,
    CALLBACK_NAME,
    LIMITS_BY_NAME_ENV,
    MessageLimitInterceptor,
    named_message_limits,
)
from nemo_relay_plugin._proto.nvidia.nemo.relay.worker.v1 import (  # noqa: E402
    common_pb2 as common_pb,
)
from nemo_relay_plugin._proto.nvidia.nemo.relay.worker.v1 import (  # noqa: E402
    llm_pb2 as llm_pb,
)
from nemo_relay_plugin._proto.nvidia.nemo.relay.worker.v1 import (  # noqa: E402
    plugin_worker_service_pb2 as worker_pb,
)
from nemo_relay_plugin._proto.nvidia.nemo.relay.worker.v1 import (  # noqa: E402
    plugin_worker_service_pb2_grpc as worker_grpc,
)
from nemo_relay_plugin._proto.nvidia.nemo.relay.worker.v1 import (  # noqa: E402
    relay_host_runtime_service_pb2 as host_pb,
)
from nemo_relay_plugin._proto.nvidia.nemo.relay.worker.v1 import (  # noqa: E402
    relay_host_runtime_service_pb2_grpc as host_grpc,
)
from nemo_relay_plugin._proto.nvidia.nemo.relay.worker.v1 import (  # noqa: E402
    runtime_pb2 as runtime_pb,
)

MIB = 1024 * 1024


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "null",
        "[]",
        "1",
        '{"Invoke":true}',
        '{"Invoke":0}',
        '{"Invoke":-1}',
        '{"Invoke":2147483648}',
        '{"Invoke":"8"}',
        '{"Invoke":1.5}',
        '{"":8}',
        '{" Invoke":8}',
        '{"guardrail ":8}',
        '{"   ":8}',
    ],
)
def test_invalid_named_limits(raw: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject malformed maps without echoing their supplied content."""
    monkeypatch.setenv(LIMITS_BY_NAME_ENV, raw)
    with pytest.raises(ValueError, match=LIMITS_BY_NAME_ENV):
        named_message_limits()


def test_named_limit_defaults_and_boundaries(monkeypatch: pytest.MonkeyPatch) -> None:
    """Accept absent, empty, and finite positive callback maps."""
    monkeypatch.delenv(LIMITS_BY_NAME_ENV, raising=False)
    assert named_message_limits() == {}
    for values in ({}, {"large.guardrail-α": 1, "1/guardrail": 2_147_483_647}):
        monkeypatch.setenv(LIMITS_BY_NAME_ENV, json.dumps(values))
        assert named_message_limits() == values


def result_value(request: Any, worker: bool) -> Any:
    """Generate a response independently of request size when requested."""
    if worker and request.DESCRIPTOR.name == "InvokeRequest":
        value = api._protocol.unpack(request.tool_request_intercept.value)
    else:
        value = api._protocol.unpack(request.request)["content"]
    return {"text": "x" * value["response_bytes"]} if "response_bytes" in value else value


class WorkerPeer(worker_grpc.PluginWorkerServiceServicer):
    """Permissive synthetic worker; production codec/interceptor supplies the limit."""

    async def Invoke(self, request: Any, context: Any) -> Any:
        if request.HasField("llm_request_intercept"):
            request = request.llm_request_intercept
            return worker_pb.InvokeResponse(
                llm_request_outcome=runtime_pb.LlmRequestInterceptOutcome(
                    request=request.request, annotated_request=request.annotated_request
                )
            )
        return worker_pb.InvokeResponse(
            tool_value=api._encode_payload(common_pb.JsonValue, result_value(request, True))
        )

    async def InvokeStream(self, request: Any, context: Any) -> Any:
        yield worker_pb.InvokeStreamResponse(
            value=api._encode_payload(common_pb.JsonValue, result_value(request, True))
        )

    async def Health(self, request: Any, context: Any) -> Any:
        return worker_pb.HealthResponse(status=runtime_pb.WORKER_HEALTH_STATUS_READY)


class HostPeer(host_grpc.RelayHostRuntimeServiceServicer):
    """Permissive continuation peer isolates the maintained SDK channel limits."""

    async def ToolNext(self, request: Any, context: Any) -> Any:
        value = api._decode_payload(request.value, "request")
        return host_pb.ToolNextResponse(value=runtime_pb.ToolExecutionResult(result=api._json_value(value)))

    async def LlmNext(self, request: Any, context: Any) -> Any:
        return host_pb.LlmNextResponse(value=api._encode_payload(common_pb.JsonValue, result_value(request, False)))

    async def EncodeLlmCodecRequest(self, request: Any, context: Any) -> Any:
        return host_pb.EncodeLlmCodecRequestResponse(value=request.original_request)

    async def LlmStreamNext(self, request: Any, context: Any) -> Any:
        yield host_pb.LlmStreamNextResponse(
            value=api._encode_payload(common_pb.JsonValue, result_value(request, False))
        )

    async def Log(self, request: Any, context: Any) -> Any:
        return host_pb.LogResponse()


@asynccontextmanager
async def method_peer(limits: dict[str, int], enforce_server: bool) -> Any:
    """Serve real unary and stream RPCs with a permissive 16 MiB outer transport."""
    server = grpc.aio.server(
        options=api._worker_grpc_options(16 * MIB),
        interceptors=(MessageLimitInterceptor(4 * MIB, limits),) if enforce_server else (),
    )
    worker_grpc.add_PluginWorkerServiceServicer_to_server(WorkerPeer(), server)
    host_grpc.add_RelayHostRuntimeServiceServicer_to_server(HostPeer(), server)
    port = server.add_insecure_port("127.0.0.1:0")
    await server.start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        await server.stop(grace=0)


async def _assert_callback_metadata_rejected(stub: Any, rpc: str, callback: str, stream: bool) -> None:
    for metadata in ((), ((CALLBACK_METADATA, b"wrong-callback"),)):
        request = (
            worker_pb.InvokeStreamRequest(
                registration_name=callback,
                request=api._protocol.pack(
                    llm_pb.LlmRequest,
                    {
                        "headers": {},
                        "content": api._protocol.unpack(api._encode_payload(common_pb.JsonValue, {"text": ""})),
                    },
                ),
            )
            if stream
            else worker_pb.InvokeRequest(
                registration_name=callback,
                tool_request_intercept=runtime_pb.ToolValueInvocation(
                    value=api._encode_payload(common_pb.JsonValue, {"text": ""})
                ),
            )
        )
        with pytest.raises(grpc.aio.AioRpcError) as error:
            response = getattr(stub, rpc)(request, timeout=5, metadata=metadata)
            if stream:
                _ = [item async for item in response]
            else:
                await response
        assert error.value.code() == grpc.StatusCode.INVALID_ARGUMENT


@pytest.mark.parametrize("worker", [True, False])
@pytest.mark.parametrize("stream", [True, False])
@pytest.mark.parametrize("direction", ["request", "response"])
@pytest.mark.parametrize("enforce_server", [True, False])
async def test_callbacks_on_the_same_rpc_have_independent_limits(
    worker: bool, stream: bool, direction: str, enforce_server: bool
) -> None:
    """A raised callback accepts 5 MiB without widening another on the same RPC."""
    rpc = ("InvokeStream" if stream else "Invoke") if worker else ("LlmStreamNext" if stream else "LlmNext")
    callback = "large.guardrail-α"
    limits = {callback: 8 * MIB}
    async with method_peer(limits, enforce_server) as endpoint:
        channel = (
            grpc.aio.insecure_channel(api._grpc_target(endpoint), options=api._worker_grpc_options(16 * MIB))
            if enforce_server
            else api._open_host_channel(endpoint, max_message_bytes=4 * MIB, by_name=limits)
        )
        try:
            stub = (
                worker_grpc.PluginWorkerServiceStub(channel)
                if worker
                else host_grpc.RelayHostRuntimeServiceStub(channel)
            )

            async def call(size: int, name: str = callback) -> Any:
                value = {"response_bytes": size} if direction == "response" else {"text": "x" * size}
                request = (
                    (
                        worker_pb.InvokeStreamRequest(
                            registration_name=name,
                            request=api._protocol.pack(
                                llm_pb.LlmRequest,
                                {
                                    "headers": {},
                                    "content": api._protocol.unpack(api._encode_payload(common_pb.JsonValue, value)),
                                },
                            ),
                        )
                        if stream
                        else worker_pb.InvokeRequest(
                            registration_name=name,
                            tool_request_intercept=runtime_pb.ToolValueInvocation(
                                value=api._encode_payload(common_pb.JsonValue, value)
                            ),
                        )
                    )
                    if worker
                    else (host_pb.LlmStreamNextRequest if stream else host_pb.LlmNextRequest)(
                        request=api._protocol.pack(llm_pb.LlmRequest, {"headers": {}, "content": value})
                    )
                )
                if direction == "response":
                    assert request.ByteSize() < 128
                token = CALLBACK_NAME.set(name)
                try:
                    metadata = ((CALLBACK_METADATA, name.encode("utf-8")),) if enforce_server else ()
                    response = getattr(stub, rpc)(request, timeout=10, metadata=metadata)
                    if stream:
                        chunks = [item async for item in response]
                        envelope = chunks[0].value
                    else:
                        response = await response
                        envelope = response.tool_value if worker else response.value
                    return api._decode_payload(envelope, "response")
                finally:
                    CALLBACK_NAME.reset(token)

            async def small_callback_is_bounded() -> None:
                with pytest.raises(grpc.aio.AioRpcError) as error:
                    await call(5 * MIB, "small-guardrail")
                assert error.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED

            assert len((await call(5 * MIB))["text"]) == 5 * MIB
            with pytest.raises(grpc.aio.AioRpcError) as error:
                await call(9 * MIB)
            assert error.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
            await asyncio.gather(call(5 * MIB), small_callback_is_bounded(), call(5 * MIB), small_callback_is_bounded())
            control = getattr(stub, "Health" if worker else "Log")
            request = (
                worker_pb.HealthRequest(credentials=common_pb.Credentials(activation_id="", auth_token="x" * (5 * MIB)))
                if worker
                else host_pb.LogRequest(message="x" * (5 * MIB))
            )
            with pytest.raises(grpc.aio.AioRpcError) as error:
                control_metadata = ((CALLBACK_METADATA, callback.encode("utf-8")),) if worker and enforce_server else ()
                await control(request, timeout=10, metadata=control_metadata)
            assert error.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED
            assert (await call(0))["text"] == ""
            assert (await call(0, "small-guardrail"))["text"] == ""
            assert CALLBACK_NAME.get() is None
            await control(worker_pb.HealthRequest() if worker else host_pb.LogRequest(), timeout=5)
            if enforce_server:
                if worker:
                    await _assert_callback_metadata_rejected(stub, rpc, callback, stream)
                with pytest.raises(grpc.aio.AioRpcError) as error:
                    await channel.unary_unary("/missing/Unknown")(b"", timeout=5)
                assert error.value.code() == grpc.StatusCode.UNIMPLEMENTED
        finally:
            await channel.close()


async def test_paired_llm_request_uses_each_representation_size() -> None:
    limit = 1024
    callback = "llm-request"
    metadata = ((CALLBACK_METADATA, callback.encode()),)
    provider = api._protocol.pack(llm_pb.LlmRequest, {"headers": {}, "content": "x" * 900})
    annotation = api._protocol.pack(llm_pb.AnnotatedLlmRequest, {"messages": [{"role": "user", "content": "y" * 900}]})
    invocation = worker_pb.InvokeRequest(
        registration_name=callback,
        llm_request_intercept=runtime_pb.LlmRequestInvocation(request=provider, annotated_request=annotation),
    )
    encode = host_pb.EncodeLlmCodecRequestRequest(original_request=provider, annotated_request=annotation)
    assert invocation.ByteSize() > limit and encode.ByteSize() > limit

    async with method_peer({callback: limit}, True) as endpoint:
        async with grpc.aio.insecure_channel(api._grpc_target(endpoint)) as channel:
            stub = worker_grpc.PluginWorkerServiceStub(channel)
            response = await stub.Invoke(invocation, metadata=metadata, timeout=5)
            assert response.llm_request_outcome.annotated_request == annotation
            invocation.llm_request_intercept.annotated_request.model = "z" * 200
            with pytest.raises(grpc.aio.AioRpcError, match="configured limit of 1024 bytes") as error:
                await stub.Invoke(invocation, metadata=metadata, timeout=5)
            assert error.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED

    async with method_peer({}, False) as endpoint:
        channel = api._open_host_channel(endpoint, max_message_bytes=limit, by_name={})
        try:
            stub = host_grpc.RelayHostRuntimeServiceStub(channel)
            response = await stub.EncodeLlmCodecRequest(encode, timeout=5)
            assert response.value == provider
            encode.annotated_request.model = "z" * 200
            with pytest.raises(ValueError, match="configured limit of 1024 bytes"):
                await stub.EncodeLlmCodecRequest(encode, timeout=5)
        finally:
            await channel.close()


@pytest.mark.parametrize("kind", [api.ToolNext, api.LlmNext, api.LlmStreamNext])
@pytest.mark.parametrize("explicit", [True, False])
async def test_continuations_keep_their_owners_limit_in_a_foreign_callback(kind: Any, explicit: bool) -> None:
    """A handle carries its owning callback, not the task that happens to call it."""
    large, small = "large.guardrail-α", "small-guardrail"
    async with method_peer({}, False) as endpoint:
        channel = api._open_host_channel(endpoint, max_message_bytes=4 * MIB, by_name={large: 8 * MIB})
        try:
            runtime = api.PluginRuntime(
                activation_id="test", auth_token="test", host_stub=host_grpc.RelayHostRuntimeServiceStub(channel)
            )

            def handle(owner: str) -> Any:
                token = CALLBACK_NAME.set(owner)
                try:
                    return kind(runtime, owner, **({"callback_name": owner} if explicit else {}))
                finally:
                    CALLBACK_NAME.reset(token)

            raised, bounded = handle(large), handle(small)

            async def call(next_call: Any, foreign: str) -> Any:
                token = CALLBACK_NAME.set(foreign)
                try:
                    result = next_call.call(
                        {"text": "x" * (5 * MIB)}
                        if kind is api.ToolNext
                        else {"headers": {}, "content": {"text": "x" * (5 * MIB)}}
                    )
                    if kind is api.LlmStreamNext:
                        return [value async for value in result][0]
                    value = await result
                    return value.result if kind is api.ToolNext else value
                finally:
                    CALLBACK_NAME.reset(token)

            async def rejected() -> None:
                with pytest.raises(grpc.aio.AioRpcError) as error:
                    await call(bounded, large)
                assert error.value.code() == grpc.StatusCode.RESOURCE_EXHAUSTED

            results = await asyncio.gather(call(raised, small), rejected(), call(raised, small))
            assert len(results[0]["text"]) == 5 * MIB
            assert len(results[2]["text"]) == 5 * MIB
            assert CALLBACK_NAME.get() is None
        finally:
            await channel.close()
