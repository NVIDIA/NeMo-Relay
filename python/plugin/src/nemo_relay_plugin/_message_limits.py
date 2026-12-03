# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Callback registration limits carried across worker RPCs and continuations."""

from __future__ import annotations

import asyncio
import contextvars
import importlib
import json
import os
from dataclasses import dataclass
from typing import Any

grpc: Any = importlib.import_module("grpc")
LIMITS_BY_NAME_ENV = "NEMO_RELAY_WORKER_MAX_MESSAGE_BYTES_BY_NAME"
CALLBACK_METADATA = "nemo-relay-worker-callback-bin"
CALLBACK_NAME: contextvars.ContextVar[str | None] = contextvars.ContextVar("worker_callback_name", default=None)
_WORKER_INVOKE = "/nvidia.nemo.relay.worker.v1.PluginWorkerService/Invoke"
_ENCODE_LLM_REQUEST = "/nvidia.nemo.relay.worker.v1.RelayHostRuntimeService/EncodeLlmCodecRequest"


def paired_request_transport_limit(limit: int) -> int:
    return min(2 * limit, 2_147_483_647)


def _size_error(size: int, limit: int) -> str:
    return (
        f"worker gRPC message exceeds the configured limit of {limit} bytes ({size} bytes). "
        "Set load.max_message_bytes.default_bytes or load.max_message_bytes.by_name"
    )


def _request_representation_size(size: int, provider: Any, annotated: Any) -> int:
    # Count the shared envelope against both representations, as the Rust host does.
    return size - min(provider.ByteSize(), annotated.ByteSize())


def named_message_limits() -> dict[str, int]:
    """Read exact callback-name overrides resolved by the host, like timeouts."""
    raw = os.environ.get(LIMITS_BY_NAME_ENV)
    if raw is None:
        return {}
    try:
        values = json.loads(raw)
        if isinstance(values, dict) and all(
            isinstance(name, str)
            and bool(name.strip())
            and name == name.strip()
            and type(limit) is int
            and 1 <= limit <= 2_147_483_647
            for name, limit in values.items()
        ):
            return values
    except (ValueError, UnicodeError):
        pass
    raise ValueError(
        f"{LIMITS_BY_NAME_ENV} must map non-empty callback registration names "
        "without surrounding whitespace to integers in 1..=2147483647"
    )


class RpcHostChannel:
    """Select a bounded channel at call time from the task's callback context."""

    def __init__(self, target: str, default: int, by_name: dict[str, int], authority: tuple[tuple[str, str], ...]):
        self._target = target
        self._default = default
        self._by_name = by_name
        self._authority = authority
        self._channels: dict[tuple[int, int], Any] = {}
        if not by_name:
            self._channel(default, default)

    def _channel(self, receive: int, send: int) -> Any:
        key = (receive, send)
        if key not in self._channels:
            self._channels[key] = grpc.aio.insecure_channel(
                self._target,
                options=(
                    ("grpc.max_receive_message_length", receive),
                    ("grpc.max_send_message_length", send),
                    *self._authority,
                ),
            )
        return self._channels[key]

    def unary_unary(self, method: str, *args: Any, **kwargs: Any) -> Any:
        return self._callable("unary_unary", method, args, kwargs)

    def unary_stream(self, method: str, *args: Any, **kwargs: Any) -> Any:
        return self._callable("unary_stream", method, args, kwargs)

    def _callable(self, kind: str, method: str, args: Any, kwargs: Any) -> Any:
        def call(
            request: Any,
            timeout: Any = None,
            metadata: Any = None,
            credentials: Any = None,
            wait_for_ready: Any = None,
            compression: Any = None,
        ) -> Any:
            callback = CALLBACK_NAME.get()
            forwarded = tuple((key, value) for key, value in (metadata or ()) if key != CALLBACK_METADATA)
            if callback is not None:
                forwarded += ((CALLBACK_METADATA, callback.encode("utf-8")),)
            limit = self._by_name.get(callback or "", self._default)
            send = limit
            if method == _ENCODE_LLM_REQUEST:
                send = paired_request_transport_limit(limit)
                size = request.ByteSize()
                representation = _request_representation_size(size, request.original_request, request.annotated_request)
                if representation > limit:
                    raise ValueError(_size_error(representation, limit))
                if size > send:
                    raise ValueError(_size_error(size, send))
            rpc = getattr(self._channel(limit, send), kind)(method, *args, **kwargs)
            return rpc(
                request,
                timeout=timeout,
                metadata=forwarded,
                credentials=credentials,
                wait_for_ready=wait_for_ready,
                compression=compression,
            )

        return call

    async def close(self) -> None:
        await asyncio.gather(*(channel.close() for channel in self._channels.values()))


@dataclass(frozen=True)
class _OversizedRequest:
    size: int


def _callback_name(details: Any) -> str | None:
    raw_name = next((value for key, value in details.invocation_metadata if key == CALLBACK_METADATA), None)
    try:
        return raw_name.decode("utf-8") if raw_name is not None else None
    except (UnicodeError, AttributeError):
        return None


def _request_deserializer(handler: Any, paired: bool, transport_limit: int, limit: int) -> Any:
    def deserialize(raw: bytes) -> Any:
        if len(raw) > transport_limit:
            return _OversizedRequest(len(raw))
        request = handler.request_deserializer(raw)
        size = len(raw)
        if paired and request.HasField("llm_request_intercept"):
            payload = request.llm_request_intercept
            size = _request_representation_size(size, payload.request, payload.annotated_request)
        return _OversizedRequest(size) if size > limit else request

    return deserialize


def _paired_response_size(response: Any, size: int, paired: bool) -> int:
    if paired and response.HasField("llm_request_outcome"):
        outcome = response.llm_request_outcome
        return _request_representation_size(size, outcome.request, outcome.annotated_request)
    return size


def _callback_registration_mismatch(callback: str | None, request: Any, limits: dict[str, int]) -> bool:
    return (callback is not None and callback != request.registration_name) or (
        callback is None and request.registration_name in limits
    )


class MessageLimitInterceptor(grpc.aio.ServerInterceptor):
    """Reject over-limit bytes before protobuf decoding, and bound each reply/chunk."""

    def __init__(self, default: int, by_name: dict[str, int]):
        self._default = default
        self._by_name = by_name

    async def intercept_service(self, continuation: Any, details: Any) -> Any:
        handler = await continuation(details)
        # The standard health Watch uses context.write rather than an async iterator.
        if handler is None or details.method == "/grpc.health.v1.Health/Watch":
            return handler
        method = details.method.rsplit("/", 1)[-1]
        worker = details.method.startswith("/nvidia.nemo.relay.worker.v1.PluginWorkerService/")
        invocation = worker and method in ("Invoke", "InvokeStream")
        paired = details.method == _WORKER_INVOKE
        callback = _callback_name(details)
        limit = self._by_name.get(callback or "", self._default) if not worker or invocation else self._default

        transport_limit = paired_request_transport_limit(limit) if paired else limit

        deserialize = _request_deserializer(handler, paired, transport_limit, limit)

        async def reject(context: Any, size: int) -> None:
            await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, _size_error(size, limit))

        async def validate(request: Any, context: Any) -> None:
            if isinstance(request, _OversizedRequest):
                await reject(context, request.size)
            if invocation and _callback_registration_mismatch(callback, request, self._by_name):
                await context.abort(
                    grpc.StatusCode.INVALID_ARGUMENT, "callback metadata does not match registration_name"
                )

        async def unary(request: Any, context: Any) -> Any:
            await validate(request, context)
            response = await handler.unary_unary(request, context)
            wire_size = response.ByteSize()
            size = _paired_response_size(response, wire_size, paired)
            if size > limit:
                await reject(context, size)
            if wire_size > transport_limit:
                await context.abort(grpc.StatusCode.RESOURCE_EXHAUSTED, _size_error(wire_size, transport_limit))
            return response

        async def stream(request: Any, context: Any) -> Any:
            await validate(request, context)
            async for response in handler.unary_stream(request, context):
                if response.ByteSize() > limit:
                    await reject(context, response.ByteSize())
                yield response

        factory = (
            grpc.unary_stream_rpc_method_handler if handler.response_streaming else grpc.unary_unary_rpc_method_handler
        )
        return factory(
            stream if handler.response_streaming else unary,
            request_deserializer=deserialize,
            response_serializer=handler.response_serializer,
        )
