# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for NeMo Relay LLM lifecycle, guardrails, intercepts, and streaming."""

import asyncio
import contextvars
import copy
import subprocess
import sys
import textwrap
import threading
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Final, Never, NoReturn, TypeAlias, cast
from uuid import uuid4

import pytest
from async_helpers import resolve_async_result

from nemo_relay import (
    AnnotatedLLMRequest,
    Event,
    EventSanitizeFields,
    Json,
    LLMAttributes,
    LlmExecutionContext,
    LLMHandle,
    LLMRequest,
    LLMRequestInterceptOutcome,
    LlmSanitizeRequestContext,
    LlmSanitizeResponseContext,
    LogSeverity,
    PendingMarkSpec,
    PropagationContext,
    ScopeEvent,
    ScopeType,
    capture_propagation_context,
    capture_propagation_context_with_root,
    capture_rootless_propagation_context,
    capture_traceparent,
    create_scope_stack_from_propagation,
    guardrails,
    intercepts,
    llm,
    scope,
    subscribers,
    use_scope_stack,
)
from nemo_relay.codecs import OpenAIChatCodec

_CONTEXT_SCHEMA_MISMATCH: Final = "LLM execution context does not match ApplicationExecutionContext JSON Schema"


def make_request() -> LLMRequest:
    return LLMRequest({}, {"messages": [], "model": "test-model"})


def raise_runtime_error(message: str) -> NoReturn:
    raise RuntimeError(message)


def _llm_event(events: list[Event], name: str, scope_category: str) -> ScopeEvent:
    return next(
        event
        for event in events
        if event.name == name
        and isinstance(event, ScopeEvent)
        and event.category == "llm"
        and event.scope_category == scope_category
    )


def _nested(levels: int) -> Json:
    value: Json = {"leaf": 1}
    for level in range(1, levels):
        value = {"n": value} if level % 2 else [value]
    return value


class TestLLM:
    @pytest.mark.parametrize("custom_codec", [False, True])
    @pytest.mark.parametrize("sanitize", [False, True])
    def test_manual_request_codec(self, subscribed_events: list[Event], custom_codec: bool, sanitize: bool) -> None:
        """Check manual codecs annotate telemetry and preserve caller requests."""

        class CustomCodec:
            """Route custom codec calls through the OpenAI Chat codec."""

            def decode(self, request: LLMRequest) -> AnnotatedLLMRequest:
                """Decode the provider request into Relay's shared request format."""
                return OpenAIChatCodec().decode(request)

            def encode(self, annotated: AnnotatedLLMRequest, original: LLMRequest) -> LLMRequest:
                """Merge shared request changes into the provider request."""
                return OpenAIChatCodec().encode(annotated, original)

        request = LLMRequest(
            {"Authorization": "Bearer secret"},
            {"model": "test-model", "messages": [{"role": "user", "content": "private"}]},
        )

        def sanitizer(request: LLMRequest, context: LlmSanitizeRequestContext) -> LLMRequest:
            """Redact request text through the codec supplied by the call."""
            assert context.codec.kind == ("opaque" if custom_codec else "builtin")
            codec = context.resolve_codec()
            assert codec is not None
            annotated = codec.decode(request)
            annotated.messages = [{"role": "user", "content": "redacted"}]
            return codec.encode(annotated, request)

        def intercept(_name, _request, _annotated):
            """Fail if a manual call enters request middleware."""
            pytest.fail("Manual calls must not run request intercepts")

        intercepts.register_llm_request("manual_codec_intercept", 1, False, intercept)
        if sanitize:
            guardrails.register_llm_sanitize_request("manual_codec_sanitizer", 1, sanitizer)
        try:
            handle = llm.call("manual_codec", request, codec=CustomCodec() if custom_codec else OpenAIChatCodec())
            llm.call_end(handle, {})
            subscribers.flush()
        finally:
            intercepts.deregister_llm_request("manual_codec_intercept")
            if sanitize:
                guardrails.deregister_llm_sanitize_request("manual_codec_sanitizer")

        start = _llm_event(subscribed_events, "manual_codec", "start")
        expected = "redacted" if sanitize else "private"
        assert start.data["content"]["messages"][0]["content"] == expected
        assert start.data["headers"] == {}
        assert start.annotated_request is not None
        assert start.annotated_request.messages[0]["content"] == expected
        assert request.content["messages"][0]["content"] == "private"
        assert request.headers == {"Authorization": "Bearer secret"}

    @pytest.mark.parametrize("status", ["OK", "ERROR", "UNSET"])
    def test_manual_call_end_status(self, subscribed_events: list[Event], status: str) -> None:
        metadata: dict[str, Json] = {"request_id": "request-123"}
        failed = status == "ERROR"
        if status == "UNSET":
            metadata["otel.status_code"] = "UNSET"
        if failed:
            metadata.update(
                {
                    "otel.status_code": "ERROR",
                    "otel.status_description": "provider timed out",
                    "error.type": "TimeoutError",
                }
            )
        handle = llm.call("manual_status", make_request(), metadata={"otel.status_description": "stale at call start"})
        llm.call_end(handle, None if failed else {"text": "hello"}, metadata=metadata)
        subscribers.flush()

        end = _llm_event(subscribed_events, "manual_status", "end")
        assert end.metadata == {**metadata, "otel.status_code": status}

    def test_call_and_call_end(self) -> None:
        request = make_request()
        handle = llm.call("my_llm", request)
        assert isinstance(handle, LLMHandle)
        assert handle.name == "my_llm"
        llm.call_end(handle, {"response": "ok"})

    def test_call_with_attributes(self) -> None:
        request = make_request()
        attrs = LLMAttributes(LLMAttributes.STREAMING)
        handle = llm.call("streaming_llm", request, attributes=attrs)
        llm.call_end(handle, {})

    def test_call_with_data_metadata(self) -> None:
        request = make_request()
        handle = llm.call(
            "llm_dm",
            request,
            data={"custom": "data"},
            metadata={"trace": "xyz"},
        )
        llm.call_end(handle, {"result": "ok"}, data={"end": True})

    def test_call_with_parent(self) -> None:
        parent = scope.push("llm_parent", ScopeType.Agent)
        request = make_request()
        handle = llm.call("child_llm", request, handle=parent)
        assert handle.parent_uuid == parent.uuid
        llm.call_end(handle, {})
        scope.pop(parent)


class TestLLMAsync:
    async def test_execute_basic(self) -> None:
        # LLM execute receives an LLMRequest object
        def func(request: LLMRequest) -> dict[str, Json]:
            return {"model": request.content["model"]}

        request = make_request()
        result = await llm.execute("exec_llm", request, func)
        assert result["model"] == "test-model"

    @pytest.mark.parametrize("async_provider", [False, True])
    @pytest.mark.parametrize("nested", [False, True])
    async def test_execute_rejects_non_json_provider_output(self, async_provider: bool, nested: bool) -> None:
        output = {"content": object()} if nested else object()

        def synchronous(_request: LLMRequest) -> Json:
            return cast(Json, output)

        async def asynchronous(_request: LLMRequest) -> Json:
            await asyncio.sleep(0)
            return synchronous(_request)

        provider = asynchronous if async_provider else synchronous
        with pytest.raises(
            RuntimeError, match="^invalid argument: LLM provider callback must return a JSON-compatible value"
        ) as error:
            await llm.execute("invalid_output", make_request(), provider)
        assert "unsupported type object" in str(error.value)

    @pytest.mark.parametrize("async_provider", [False, True])
    async def test_execute_preserves_provider_exception(self, async_provider: bool) -> None:
        original = ValueError("provider failed")
        cause = LookupError("upstream lookup failed")

        def synchronous(_request: LLMRequest) -> Never:
            raise original from cause

        async def asynchronous(_request: LLMRequest) -> Never:
            await asyncio.sleep(0)
            synchronous(_request)

        provider = asynchronous if async_provider else synchronous
        with pytest.raises(ValueError) as error:
            await llm.execute("provider_exception", make_request(), provider)
        assert error.value is original
        assert error.value.__cause__ is cause

    async def test_execute_rejects_json_past_nesting_limit(self) -> None:
        at_limit = _nested(128)
        past_limit = _nested(129)

        accepted = await llm.execute("nested_at_limit", LLMRequest({}, at_limit), lambda _request: at_limit)
        assert accepted == at_limit

        with pytest.raises(ValueError, match="exceeded maximum JSON nesting depth"):
            LLMRequest({}, past_limit)
        with pytest.raises(ValueError, match="exceeded maximum JSON nesting depth"):
            LLMRequest({"x-nested": past_limit}, {})
        with pytest.raises(ValueError, match="exceeded maximum JSON nesting depth"):
            AnnotatedLLMRequest([], extra={"nested": _nested(100_000)})
        with pytest.raises(RuntimeError, match="exceeded maximum JSON nesting depth"):
            await llm.execute("nested_response", make_request(), lambda _request: past_limit)

        assert await llm.execute("post_nested_response", make_request(), lambda _request: {"ok": True}) == {"ok": True}

    @pytest.mark.parametrize("async_provider", [False, True])
    @pytest.mark.parametrize("output", [None, ["text", 42, True, {"content": "ok"}]])
    async def test_execute_accepts_json_provider_output(self, async_provider: bool, output: Json) -> None:
        def synchronous(_request: LLMRequest) -> Json:
            return output

        async def asynchronous(_request: LLMRequest) -> Json:
            await asyncio.sleep(0)
            return output

        provider = asynchronous if async_provider else synchronous
        assert await llm.execute("json_output", make_request(), provider) == output

    @pytest.mark.parametrize("callback_kind", ["sync", "async", "returned-awaitable"])
    async def test_execute_isolates_concurrent_callback_contexts(self, callback_kind: str) -> None:
        caller_context = contextvars.ContextVar("llm_execution_owner", default="outside")
        originating_loop = asyncio.get_running_loop()
        callbacks_ready = asyncio.Barrier(2)

        async def execute_caller(owner: str) -> None:
            context_token = caller_context.set(owner)
            propagation = PropagationContext(str(uuid4()), str(uuid4()))
            callback_parents: set[str] = set()

            def observe(expected_context: str) -> None:
                assert caller_context.get() == expected_context
                assert asyncio.get_running_loop() is originating_loop
                observed = capture_propagation_context()
                assert observed.root_uuid == propagation.root_uuid
                assert observed.parent_uuid != propagation.parent_uuid
                callback_parents.add(observed.parent_uuid)
                assert len(callback_parents) == 1
                nested = PropagationContext(str(uuid4()), str(uuid4()))
                with use_scope_stack(create_scope_stack_from_propagation(nested)):
                    assert capture_propagation_context().parent_uuid == nested.parent_uuid
                assert capture_propagation_context().parent_uuid == observed.parent_uuid
                assert capture_propagation_context().root_uuid == observed.root_uuid

            def callback_result(request: LLMRequest) -> dict[str, Json]:
                assert request.content == {"value": 10}
                return {"owner": owner, "value": 10}

            def synchronous(request: LLMRequest) -> dict[str, Json]:
                observe(owner)
                caller_context.set("callback:" + owner)
                return callback_result(request)

            async def finish(request: LLMRequest) -> dict[str, Json]:
                await callbacks_ready.wait()
                observe("callback:" + owner)
                return callback_result(request)

            def returning_awaitable(request: LLMRequest) -> Awaitable[dict[str, Json]]:
                observe(owner)
                caller_context.set("callback:" + owner)
                return finish(request)

            async def asynchronous(request: LLMRequest) -> dict[str, Json]:
                return await returning_awaitable(request)

            callback = {
                "sync": synchronous,
                "async": asynchronous,
                "returned-awaitable": returning_awaitable,
            }[callback_kind]
            try:
                with use_scope_stack(create_scope_stack_from_propagation(propagation)):
                    result = await llm.execute("concurrent_context_llm", LLMRequest({}, {"value": 10}), callback)
                    assert result == {"owner": owner, "value": 10}
                    assert caller_context.get() == owner
                    restored = capture_propagation_context()
                    assert restored.parent_uuid == propagation.parent_uuid
                    assert restored.root_uuid == propagation.root_uuid
            finally:
                caller_context.reset(context_token)

        await asyncio.wait_for(asyncio.gather(execute_caller("first"), execute_caller("second")), timeout=3)
        await subscribers.flush_async()

    async def test_execute_with_sync_func(self) -> None:
        def func(request: LLMRequest) -> dict[str, Json]:
            return {"echoed_messages": request.content["messages"]}

        request = make_request()
        result = await llm.execute("sync_llm", request, func)
        assert result["echoed_messages"] == []

    async def test_execute_async_func(self) -> None:
        """llm.execute should accept async functions."""

        async def func(request: LLMRequest) -> dict[str, Json]:
            return {"model": request.content["model"], "async": True}

        request = make_request()
        result = await llm.execute("async_exec_llm", request, func)
        assert result["model"] == "test-model"
        assert result["async"] is True

    async def test_execute_async_func_with_messages(self) -> None:
        async def func(request: LLMRequest) -> dict[str, Json]:
            return {"messages": request.content["messages"]}

        request = make_request()
        result = await llm.execute("async_method_llm", request, func)
        assert result["messages"] == []

    async def test_event_and_response_sanitizers_use_independent_context_snapshots(self) -> None:
        events = []
        start_entered = threading.Event()
        release_start = threading.Event()
        response_called = False

        def sanitize_start(event: Event, fields: EventSanitizeFields) -> EventSanitizeFields:
            if event.name == "context_snapshot_llm":
                start_entered.set()
                assert release_start.wait(timeout=2)
            return fields

        def sanitize_response(response: Json, context: LlmSanitizeResponseContext) -> Json:
            nonlocal response_called
            del response, context
            response_called = True
            return {"sanitized": True}

        async def provider(request: LLMRequest) -> Json:
            del request
            assert await asyncio.to_thread(start_entered.wait, 2)
            return {"raw": True}

        subscribers.register("py_llm_context_snapshot_sub", events.append)
        guardrails.register_scope_sanitize_start("py_llm_context_snapshot_start", 0, sanitize_start)
        guardrails.register_llm_sanitize_response(
            "py_llm_context_snapshot_response",
            0,
            sanitize_response,
        )
        try:
            assert await llm.execute("context_snapshot_llm", make_request(), provider) == {"raw": True}
        finally:
            release_start.set()
            guardrails.deregister_scope_sanitize_start("py_llm_context_snapshot_start")
            guardrails.deregister_llm_sanitize_response("py_llm_context_snapshot_response")
            try:
                await subscribers.flush_async()
            finally:
                subscribers.deregister("py_llm_context_snapshot_sub")

        assert response_called
        assert _llm_event(events, "context_snapshot_llm", "end").data == {"sanitized": True}


class TestLLMGuardrails:
    @pytest.mark.parametrize(
        ("register", "callback"),
        [
            (guardrails.register_llm_sanitize_request, lambda request: request),
            (guardrails.register_llm_sanitize_response, lambda response: response),
            (guardrails.register_llm_sanitize_request, object()),
            (guardrails.register_llm_sanitize_response, object()),
        ],
    )
    def test_sanitizer_registration_rejects_legacy_or_uninspectable_callbacks(self, register, callback) -> None:
        with pytest.raises(TypeError, match="payload, context"):
            register("py_llm_invalid_signature", 1, callback)

    def test_sanitize_request_guardrail(self) -> None:
        def sanitizer(request: LLMRequest, context: LlmSanitizeRequestContext) -> LLMRequest:
            del context
            # request is an LLMRequest object; must return a new LLMRequest
            headers = request.headers
            headers["X-Sanitized"] = "true"
            return LLMRequest(headers, request.content)

        guardrails.register_llm_sanitize_request("py_llm_san_req", 1, sanitizer)
        guardrails.deregister_llm_sanitize_request("py_llm_san_req")

    def test_sanitize_response_guardrail(self) -> None:
        def sanitizer(response: Json, context: LlmSanitizeResponseContext) -> Json:
            del context
            # response is a plain dict
            assert isinstance(response, dict)
            response["cleaned"] = True
            return response

        guardrails.register_llm_sanitize_response("py_llm_san_resp", 1, sanitizer)
        guardrails.deregister_llm_sanitize_response("py_llm_san_resp")

    def test_sanitizers_receive_a_structured_codec_context(self) -> None:
        request_contexts = []
        response_contexts = []

        def sanitize_request(request: LLMRequest, context: LlmSanitizeRequestContext) -> LLMRequest:
            request_contexts.append(context)
            return request

        def sanitize_response(response: Json, context: LlmSanitizeResponseContext) -> Json:
            response_contexts.append(context)
            return response

        guardrails.register_llm_sanitize_request("py_llm_structured_context_request", 1, sanitize_request)
        guardrails.register_llm_sanitize_response("py_llm_structured_context_response", 1, sanitize_response)
        try:
            handle = llm.call("py_llm_structured_context", make_request())
            llm.call_end(handle, {"response": "ok"})
            subscribers.flush()
        finally:
            guardrails.deregister_llm_sanitize_request("py_llm_structured_context_request")
            guardrails.deregister_llm_sanitize_response("py_llm_structured_context_response")

        assert len(request_contexts) == 1
        assert len(response_contexts) == 1
        for context in [*request_contexts, *response_contexts]:
            assert context.codec.kind == "none"
            assert context.codec.id is None

    async def test_manual_async_sanitizers_can_flush_subscribers(self) -> None:
        request_flushed = False
        response_flushed = False

        async def sanitize_request(request, context) -> LLMRequest:
            nonlocal request_flushed
            del context
            await asyncio.sleep(0)
            subscribers.flush()
            request_flushed = True
            return request

        async def sanitize_response(response, context) -> dict:
            nonlocal response_flushed
            del context
            await asyncio.sleep(0)
            subscribers.flush()
            response_flushed = True
            return response

        guardrails.register_llm_sanitize_request("py_manual_flush_request", 1, sanitize_request)
        guardrails.register_llm_sanitize_response("py_manual_flush_response", 1, sanitize_response)
        subscribers.register("py_manual_flush_subscriber", lambda _event: None)
        try:
            handle = llm.call("py_manual_flush", make_request())
            llm.call_end(handle, {"response": "ok"})
            await asyncio.wait_for(subscribers.flush_async(), timeout=2)
        finally:
            guardrails.deregister_llm_sanitize_request("py_manual_flush_request")
            guardrails.deregister_llm_sanitize_response("py_manual_flush_response")
            subscribers.deregister("py_manual_flush_subscriber")

        assert request_flushed
        assert response_flushed

    async def test_sanitizers_resolve_active_builtin_codecs(self) -> None:
        request_codec_used = False
        response_codec_used = False

        def sanitize_request(request, context):
            nonlocal request_codec_used
            assert context.codec.kind == "builtin"
            assert context.codec.id == "openai_chat"
            codec = context.resolve_codec()
            assert codec is not None
            annotated = codec.decode(request)
            request_codec_used = True
            return codec.encode(annotated, request)

        def sanitize_response(response, context):
            nonlocal response_codec_used
            assert context.codec.kind == "builtin"
            assert context.codec.id == "openai_chat"
            codec = context.resolve_codec()
            assert codec is not None
            assert codec.decode_response(response).model == "test-model"
            response_codec_used = True
            return response

        codec = OpenAIChatCodec()
        response = {
            "id": "chatcmpl-python",
            "model": "test-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
        }
        guardrails.register_llm_sanitize_request("py_llm_builtin_context_request", 1, sanitize_request)
        guardrails.register_llm_sanitize_response("py_llm_builtin_context_response", 1, sanitize_response)
        try:
            result = await llm.execute(
                "py_llm_builtin_context",
                make_request(),
                lambda request: response,
                codec=codec,
                response_codec=codec,
            )
            await subscribers.flush_async()
        finally:
            guardrails.deregister_llm_sanitize_request("py_llm_builtin_context_request")
            guardrails.deregister_llm_sanitize_response("py_llm_builtin_context_response")

        assert result == response
        assert request_codec_used is True
        assert response_codec_used is True

    async def test_execution_context_exposes_codec_states_operations_and_lifetime(self) -> None:
        class OpaqueCodec:
            def __init__(self) -> None:
                self.inner = OpenAIChatCodec()

            def decode(self, request):
                return self.inner.decode(request)

            def encode(self, annotated, original):
                return self.inner.encode(annotated, original)

            def decode_response(self, response):
                return self.inner.decode_response(response)

        expected = {
            "py_llm_execution_context_builtin": ("builtin", "openai_chat"),
            "py_llm_execution_context_opaque": ("opaque", None),
            "py_llm_execution_context_absent": ("none", None),
        }
        seen: list[str] = []
        retained_codec = None

        async def execution_intercept(name, request, context, next_call):
            nonlocal retained_codec
            seen.append(name)
            expected_kind, expected_id = expected[name]
            assert context.request_codec.codec.kind == expected_kind
            assert context.response_codec is not None
            assert context.response_codec.codec.kind == expected_kind

            if expected_id is not None:
                assert context.request_codec.codec.id == expected_id
                assert context.response_codec.codec.id == expected_id

            if expected_kind == "none":
                assert context.request_codec.resolve_codec() is None
                assert context.response_codec.resolve_codec() is None
                return await next_call(request)

            request_codec = context.request_codec.resolve_codec()
            assert request_codec is not None
            request = request_codec.encode(request_codec.decode(request), request)
            retained_codec = retained_codec or request_codec

            response = await next_call(request)
            resolved_response_codec = context.response_codec.resolve_codec()
            assert resolved_response_codec is not None
            assert resolved_response_codec.decode_response(response).model == "test-model"
            return response

        response = {
            "id": "chatcmpl-execution-context-matrix",
            "model": "test-model",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "ok"}}],
        }
        intercepts.register_llm_execution("py_llm_execution_context_matrix", 1, execution_intercept)
        try:
            results = []
            for name, codec in (
                ("py_llm_execution_context_builtin", OpenAIChatCodec()),
                ("py_llm_execution_context_opaque", OpaqueCodec()),
                ("py_llm_execution_context_absent", None),
            ):
                codec_options = {} if codec is None else {"codec": codec, "response_codec": codec}
                results.append(
                    await llm.execute(
                        name,
                        make_request(),
                        lambda _request: response,
                        **codec_options,
                    )
                )
        finally:
            intercepts.deregister_llm_execution("py_llm_execution_context_matrix")

        assert results == [response, response, response]
        assert seen == list(expected)
        assert retained_codec is not None
        with pytest.raises(ValueError, match="LLM execution codec capability is no longer active"):
            retained_codec.decode(make_request())

    @pytest.mark.parametrize("close_early", [False, True])
    async def test_stream_execution_context_has_no_response_codec(self, close_early: bool) -> None:
        observed = False
        retained_codec = None
        producer_pending = asyncio.Event()
        finish_producer = asyncio.Event()

        async def execution_intercept(name, request, context, next_call):
            nonlocal observed, retained_codec
            assert name == "py_llm_stream_execution_context"
            assert context.request_codec.codec.kind == "builtin"
            retained_codec = context.request_codec.resolve_codec()
            assert retained_codec is not None
            assert context.response_codec is None
            observed = True
            return await next_call(request)

        async def provider(_request):
            yield {"token": "ok"}
            # The bridge prefetches: keep native EOF behind an explicit gate so
            # the active-codec assertion cannot race producer completion.
            producer_pending.set()
            await finish_producer.wait()

        codec = OpenAIChatCodec()
        intercepts.register_llm_stream_execution("py_llm_stream_execution_context", 1, execution_intercept)
        stream = None
        try:
            stream = await llm.stream_execute(
                "py_llm_stream_execution_context",
                make_request(),
                provider,
                lambda _chunk: None,
                lambda: {},
                codec=codec,
                response_codec=codec,
            )
            await asyncio.wait_for(producer_pending.wait(), timeout=2)
            assert retained_codec is not None
            assert retained_codec.decode(make_request()).model == "test-model"
            assert await anext(stream) == {"token": "ok"}
            assert retained_codec.decode(make_request()).model == "test-model"
            if close_early:
                await asyncio.wait_for(stream.aclose(), timeout=2)
            else:
                finish_producer.set()
            assert [chunk async for chunk in stream] == []
            with pytest.raises(ValueError, match="LLM execution codec capability is no longer active"):
                retained_codec.decode(make_request())
        finally:
            finish_producer.set()
            if stream is not None:
                await stream.aclose()
            intercepts.deregister_llm_stream_execution("py_llm_stream_execution_context")

        assert observed

    def test_none_omits_payload_and_short_circuits_later_sanitizers(self) -> None:
        events = []
        later_called = False

        def omit(request: LLMRequest, context: LlmSanitizeRequestContext) -> None:
            return None

        def later(request: LLMRequest, context: LlmSanitizeRequestContext) -> LLMRequest:
            nonlocal later_called
            later_called = True
            return request

        subscribers.register("py_llm_none_sanitize_sub", events.append)
        guardrails.register_llm_sanitize_request("py_llm_none_sanitize_first", 1, omit)
        guardrails.register_llm_sanitize_request("py_llm_none_sanitize_later", 2, later)
        try:
            handle = llm.call("py_llm_none_sanitize", make_request())
            llm.call_end(handle, {"ok": True})
        finally:
            guardrails.deregister_llm_sanitize_request("py_llm_none_sanitize_first")
            guardrails.deregister_llm_sanitize_request("py_llm_none_sanitize_later")
            try:
                subscribers.flush()
            finally:
                subscribers.deregister("py_llm_none_sanitize_sub")

        start = _llm_event(events, "py_llm_none_sanitize", "start")
        assert start.data is None
        assert start.annotated_request is None
        assert later_called is False

    def test_conditional_execution_guardrail(self) -> None:
        def checker(request: LLMRequest) -> None:
            return None

        guardrails.register_llm_conditional_execution("py_llm_cond", 1, checker)
        guardrails.deregister_llm_conditional_execution("py_llm_cond")

    def test_conditional_execution_direct(self) -> None:
        guardrails.register_llm_conditional_execution("py_llm_cond_direct", 1, lambda request: "blocked directly")
        with pytest.raises(RuntimeError, match="guardrail rejected"):
            llm.conditional_execution(make_request())
        guardrails.deregister_llm_conditional_execution("py_llm_cond_direct")

    def test_duplicate_raises(self) -> None:
        guardrails.register_llm_sanitize_request("py_llm_dup", 1, lambda r, context: r)
        with pytest.raises(RuntimeError):
            guardrails.register_llm_sanitize_request("py_llm_dup", 1, lambda r, context: r)
        guardrails.deregister_llm_sanitize_request("py_llm_dup")

    def test_sanitize_request_callable_error_omits_observability_input(self) -> None:
        events = []
        subscribers.register("py_llm_sanitize_req_sub", lambda event: events.append(event))
        guardrails.register_llm_sanitize_request(
            "py_llm_sanitize_req_fail",
            1,
            lambda request, context: raise_runtime_error("boom"),
        )
        try:
            request = LLMRequest(
                {"authorization": "secret", "x-request-id": "safe"},
                make_request().content,
            )
            handle = llm.call("llm_sanitize_req_fail", request)
            llm.call_end(handle, {"ok": True})
        finally:
            guardrails.deregister_llm_sanitize_request("py_llm_sanitize_req_fail")
            try:
                subscribers.flush()
            finally:
                subscribers.deregister("py_llm_sanitize_req_sub")

        start = _llm_event(events, "llm_sanitize_req_fail", "start")
        assert start.data is None
        assert start.annotated_request is None

    def test_sanitize_request_invalid_return_omits_observability_input(self) -> None:
        events = []
        subscribers.register("py_llm_sanitize_req_bad_sub", lambda event: events.append(event))
        guardrails.register_llm_sanitize_request(
            "py_llm_sanitize_req_bad",
            1,
            cast(guardrails.LlmSanitizeRequestGuardrail, lambda request, context: object()),
        )
        try:
            request = LLMRequest(
                {"authorization": "secret", "x-request-id": "safe"},
                make_request().content,
            )
            handle = llm.call("llm_sanitize_req_bad", request)
            llm.call_end(handle, {"ok": True})
        finally:
            guardrails.deregister_llm_sanitize_request("py_llm_sanitize_req_bad")
            try:
                subscribers.flush()
            finally:
                subscribers.deregister("py_llm_sanitize_req_bad_sub")

        start = _llm_event(events, "llm_sanitize_req_bad", "start")
        assert start.data is None
        assert start.annotated_request is None

    def test_sanitize_response_callable_error_omits_observability_output(self) -> None:
        events = []
        subscribers.register("py_llm_sanitize_resp_sub", lambda event: events.append(event))
        guardrails.register_llm_sanitize_response(
            "py_llm_sanitize_resp_fail",
            1,
            lambda response, context: raise_runtime_error("boom"),
        )
        try:
            handle = llm.call("llm_sanitize_resp_fail", make_request())
            llm.call_end(handle, {"ok": True})
        finally:
            guardrails.deregister_llm_sanitize_response("py_llm_sanitize_resp_fail")
            try:
                subscribers.flush()
            finally:
                subscribers.deregister("py_llm_sanitize_resp_sub")

        end = _llm_event(events, "llm_sanitize_resp_fail", "end")
        assert end.data is None
        assert end.annotated_response is None

    def test_sanitize_response_invalid_return_omits_observability_output(self) -> None:
        events = []
        subscribers.register("py_llm_sanitize_resp_bad_sub", lambda event: events.append(event))
        guardrails.register_llm_sanitize_response(
            "py_llm_sanitize_resp_bad",
            1,
            cast(guardrails.LlmSanitizeResponseGuardrail, lambda response, context: object()),
        )
        try:
            handle = llm.call("llm_sanitize_resp_bad", make_request())
            llm.call_end(handle, {"ok": True})
        finally:
            guardrails.deregister_llm_sanitize_response("py_llm_sanitize_resp_bad")
            try:
                subscribers.flush()
            finally:
                subscribers.deregister("py_llm_sanitize_resp_bad_sub")

        end = _llm_event(events, "llm_sanitize_resp_bad", "end")
        assert end.data is None
        assert end.annotated_response is None

    def test_sanitize_response_guardrail_accepts_scalar_json_payloads(self) -> None:
        events = []
        subscribers.register("py_llm_sanitize_scalar_sub", lambda event: events.append(event))
        guardrails.register_llm_sanitize_response(
            "py_llm_sanitize_scalar",
            1,
            lambda response, context: f"sanitized:{response}",
        )
        try:
            handle = llm.call("llm_sanitize_scalar", make_request())
            llm.call_end(handle, "raw-response")
        finally:
            guardrails.deregister_llm_sanitize_response("py_llm_sanitize_scalar")
            try:
                subscribers.flush()
            finally:
                subscribers.deregister("py_llm_sanitize_scalar_sub")

        end = _llm_event(events, "llm_sanitize_scalar", "end")
        assert end.data == "sanitized:raw-response"

    def test_deregister_nonexistent(self) -> None:
        assert not guardrails.deregister_llm_sanitize_request("nope")
        assert not guardrails.deregister_llm_sanitize_response("nope")
        assert not guardrails.deregister_llm_conditional_execution("nope")

    def test_conditional_execution_invalid_return_type_raises(self) -> None:
        guardrails.register_llm_conditional_execution(
            "py_llm_cond_bad_type",
            1,
            cast(guardrails.LlmConditionalExecutionGuardrail, lambda request: 123),
        )
        try:
            with pytest.raises(RuntimeError, match="unexpected type"):
                llm.conditional_execution(make_request())
        finally:
            guardrails.deregister_llm_conditional_execution("py_llm_cond_bad_type")

    def test_conditional_execution_callable_error_raises(self) -> None:
        guardrails.register_llm_conditional_execution(
            "py_llm_cond_error",
            1,
            lambda request: raise_runtime_error("boom"),
        )
        try:
            with pytest.raises(RuntimeError, match="^boom$"):
                llm.conditional_execution(make_request())
        finally:
            guardrails.deregister_llm_conditional_execution("py_llm_cond_error")

    def test_conditional_execution_raises_original_exception_outside_event_loop(self) -> None:
        class GuardrailFailure(ValueError):
            pass

        raised: list[GuardrailFailure] = []

        def failing(_request) -> Never:
            error = GuardrailFailure("boom")
            raised.append(error)
            raise error

        guardrails.register_llm_conditional_execution("py_llm_cond_error_original", 1, failing)
        try:
            with pytest.raises(GuardrailFailure, match="^boom$") as error:
                llm.conditional_execution(make_request())
        finally:
            guardrails.deregister_llm_conditional_execution("py_llm_cond_error_original")

        assert error.value is raised[0]


class TestLLMGuardrailsAsync:
    async def test_conditional_blocks_execution(self) -> None:
        callback_invocations = 0

        def rejected_callback(_request: LLMRequest) -> Json:
            nonlocal callback_invocations
            callback_invocations += 1
            return {"should": "not reach"}

        guardrails.register_llm_conditional_execution("py_llm_blocker", 1, lambda request: "LLM blocked")
        try:
            with pytest.raises(guardrails.GuardrailRejectedError, match="^guardrail rejected: LLM blocked$") as error:
                await llm.execute("blocked_llm", make_request(), rejected_callback)
            assert callback_invocations == 0
        finally:
            guardrails.deregister_llm_conditional_execution("py_llm_blocker")
        assert error.value.reason == "LLM blocked"
        assert error.value.tool_name is None

    async def test_conditional_blocks_stream_execution(self) -> None:
        provider_calls = 0

        def rejected_stream(_request: LLMRequest) -> AsyncIterator[Json]:
            nonlocal provider_calls
            provider_calls += 1

            async def gen() -> AsyncIterator[Json]:
                yield {"should": "not reach"}

            return gen()

        guardrails.register_llm_conditional_execution("py_llm_stream_blocker", 1, lambda request: "stream blocked")
        try:
            with pytest.raises(
                guardrails.GuardrailRejectedError, match="^guardrail rejected: stream blocked$"
            ) as error:
                await llm.stream_execute(
                    "blocked_stream_llm", make_request(), rejected_stream, lambda chunk: None, lambda: {}
                )
            assert provider_calls == 0
        finally:
            guardrails.deregister_llm_conditional_execution("py_llm_stream_blocker")
        assert error.value.reason == "stream blocked"
        assert error.value.tool_name is None
        assert error.value.tool_call_id is None


class TestLLMIntercepts:
    def test_request_intercept(self) -> None:
        # Request intercepts now operate on LLMRequest
        intercepts.register_llm_request(
            "py_llm_req",
            1,
            False,
            lambda name, request, annotated: LLMRequestInterceptOutcome(request, annotated),
        )
        assert intercepts.deregister_llm_request("py_llm_req")

    def test_request_intercepts_direct(self) -> None:
        pending_mark = PendingMarkSpec(
            "request.direct",
            data={"source": "python"},
            data_schema={"name": "example.pending", "version": "1"},
            severity=LogSeverity.Info,
        )

        def intercept_fn(
            _name: str, request: LLMRequest, annotated: AnnotatedLLMRequest | None
        ) -> LLMRequestInterceptOutcome:
            content = request.content
            assert isinstance(content, dict)
            content["direct"] = True
            return LLMRequestInterceptOutcome(
                LLMRequest(request.headers, content),
                annotated,
                [pending_mark],
            )

        intercepts.register_llm_request("py_llm_req_direct", 1, False, intercept_fn)
        transformed = llm.request_intercepts("direct_llm", make_request())
        intercepts.deregister_llm_request("py_llm_req_direct")

        assert not isinstance(transformed, Awaitable)
        assert transformed.request.content["direct"] is True
        assert len(transformed.pending_marks) == 1
        assert transformed.pending_marks[0].name == pending_mark.name
        assert transformed.pending_marks[0].data == pending_mark.data
        assert transformed.pending_marks[0].data_schema == pending_mark.data_schema
        assert transformed.pending_marks[0].severity == LogSeverity.Info

    def test_request_intercept_raises_on_exception(self) -> None:
        intercepts.register_llm_request(
            "py_llm_req_raise",
            1,
            False,
            lambda name, request, annotated: raise_runtime_error("boom"),
        )
        try:
            with pytest.raises(RuntimeError, match="^boom$"):
                llm.request_intercepts("raise_llm", make_request())
        finally:
            intercepts.deregister_llm_request("py_llm_req_raise")

    def test_request_intercept_raises_on_invalid_return(self) -> None:
        intercepts.register_llm_request("py_llm_req_bad_return", 1, False, lambda name, request, annotated: object())  # type: ignore[arg-type]
        try:
            with pytest.raises(RuntimeError, match="must return LLMRequestInterceptOutcome"):
                llm.request_intercepts("bad_return_llm", make_request())
        finally:
            intercepts.deregister_llm_request("py_llm_req_bad_return")

    def test_execution_intercept(self) -> None:
        # Execution intercepts now take LLMRequest
        intercepts.register_llm_execution(
            "py_llm_exec",
            1,
            lambda name, request, context, next: {"intercepted": True},
        )
        assert intercepts.deregister_llm_execution("py_llm_exec")

    def test_stream_execution_intercept(self) -> None:
        def stream_fn(name, request, context, next):
            async def gen():
                yield {"token": "test"}

            return gen()

        intercepts.register_llm_stream_execution(
            "py_llm_sexec",
            1,
            stream_fn,
        )
        assert intercepts.deregister_llm_stream_execution("py_llm_sexec")

    def test_deregister_nonexistent(self) -> None:
        assert not intercepts.deregister_llm_request("nope")
        assert not intercepts.deregister_llm_execution("nope")
        assert not intercepts.deregister_llm_stream_execution("nope")
        assert not intercepts.deregister_tool_request("nope")
        assert not intercepts.deregister_tool_execution("nope")


class TestLLMInterceptsAsync:
    async def test_execution_callback_capture_traceparent_matches_llm_scope(self) -> None:
        events = []
        observed = []
        subscribers.register("py_llm_capture_traceparent", events.append)

        async def execution_intercept(_name, request, _context, next_handler):
            context = capture_propagation_context()
            explicit_root = "018f13f0-7c1a-7a80-8000-000000000799"
            rooted = capture_propagation_context_with_root(explicit_root)
            assert rooted.root_uuid == explicit_root
            assert rooted.parent_uuid == context.parent_uuid
            assert rooted.traceparent is None
            assert rooted.tracestate is None
            rootless = capture_rootless_propagation_context()
            observed.append((context.parent_uuid, context.root_uuid, capture_traceparent(), rootless.traceparent))
            return await next_handler(request)

        async def provider(_request):
            context = capture_propagation_context()
            rootless = capture_rootless_propagation_context()
            observed.append((context.parent_uuid, context.root_uuid, capture_traceparent(), rootless.traceparent))
            return {"ok": True}

        try:
            intercepts.register_llm_execution("py_llm_capture_traceparent", 10, execution_intercept)
            with scope.scope("py-llm-callback-root", ScopeType.Custom) as turn:
                assert await llm.execute("py_llm_capture_traceparent", make_request(), provider) == {"ok": True}
            await subscribers.flush_async()
            start = _llm_event(events, "py_llm_capture_traceparent", "start")
            expected = f"00-{turn.uuid.replace('-', '')}-{start.uuid.replace('-', '')[-16:]}-01"
            assert observed == [
                (start.uuid, turn.uuid, expected, None),
                (start.uuid, turn.uuid, expected, None),
            ]
        finally:
            intercepts.deregister_llm_execution("py_llm_capture_traceparent")
            subscribers.deregister("py_llm_capture_traceparent")

    async def test_execution_callback_capture_traceparent_preserves_imported_root(self) -> None:
        root_uuid = "018f13f0-7c1a-7a80-8000-000000000701"
        parent_uuid = "018f13f0-7c1a-7a80-8000-000000000702"
        stack = create_scope_stack_from_propagation(PropagationContext(parent_uuid, root_uuid))
        events = []
        observed = []
        subscribers.register("py_llm_capture_propagated_trace_root", events.append)

        async def execution_intercept(_name, request, _context, next_handler):
            observed.append(capture_traceparent())
            return await next_handler(request)

        async def provider(_request):
            observed.append(capture_traceparent())
            return {"ok": True}

        try:
            intercepts.register_llm_execution("py_llm_capture_propagated_trace_root", 10, execution_intercept)
            with use_scope_stack(stack):
                assert await llm.execute("py_llm_propagated_trace_root", make_request(), provider) == {"ok": True}
            await subscribers.flush_async()
            start = _llm_event(events, "py_llm_propagated_trace_root", "start")
            expected = f"00-{root_uuid.replace('-', '')}-{start.uuid.replace('-', '')[-16:]}-01"
            assert observed == [expected, expected]
        finally:
            intercepts.deregister_llm_execution("py_llm_capture_propagated_trace_root")
            subscribers.deregister("py_llm_capture_propagated_trace_root")

    async def test_pre_event_callbacks_preserve_exact_imported_w3c_trace_context(self):
        root_uuid = "018f13f0-7c1a-7a80-8000-000000000721"
        parent_uuid = "018f13f0-7c1a-7a80-8000-000000000722"
        traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00"
        stack = create_scope_stack_from_propagation(
            PropagationContext(
                parent_uuid,
                root_uuid,
                traceparent=traceparent,
                tracestate="vendor=value",
            )
        )
        observed = []

        def capture(label):
            context = capture_propagation_context()
            observed.append(
                (
                    label,
                    context.parent_uuid,
                    context.root_uuid,
                    context.traceparent,
                    context.tracestate,
                    capture_traceparent(),
                )
            )

        def conditional(_request):
            capture("conditional")
            return None

        def request_intercept(_name, request, annotated):
            capture("request")
            return LLMRequestInterceptOutcome(request, annotated)

        guardrails.register_llm_conditional_execution("py_llm_imported_w3c_conditional", 10, conditional)
        intercepts.register_llm_request("py_llm_imported_w3c_request", 10, False, request_intercept)
        try:
            with use_scope_stack(stack):
                assert await llm.execute("py_llm_imported_w3c_pre_event", make_request(), lambda _request: {}) == {}
        finally:
            intercepts.deregister_llm_request("py_llm_imported_w3c_request")
            guardrails.deregister_llm_conditional_execution("py_llm_imported_w3c_conditional")

        expected = (parent_uuid, root_uuid, traceparent, "vendor=value", traceparent)
        assert observed == [
            ("conditional", *expected),
            ("request", *expected),
        ]

    async def test_execution_callback_preserves_imported_w3c_trace_context(self) -> None:
        root_uuid = "018f13f0-7c1a-7a80-8000-000000000711"
        parent_uuid = "018f13f0-7c1a-7a80-8000-000000000712"
        stack = create_scope_stack_from_propagation(
            PropagationContext(
                parent_uuid,
                root_uuid,
                traceparent="00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-00",
                tracestate="vendor=value",
            )
        )
        events = []
        observed = []
        subscribers.register("py_llm_capture_propagated_w3c", events.append)

        async def execution_intercept(_name, request, _context, next_handler):
            context = capture_propagation_context()
            rootless = capture_rootless_propagation_context()
            explicit_root = capture_propagation_context_with_root(root_uuid)
            observed.append(
                (
                    context.parent_uuid,
                    context.root_uuid,
                    context.traceparent,
                    context.tracestate,
                    capture_traceparent(),
                    rootless.traceparent,
                    rootless.tracestate,
                    explicit_root.traceparent,
                    explicit_root.tracestate,
                )
            )
            return await next_handler(request)

        try:
            intercepts.register_llm_execution("py_llm_capture_propagated_w3c", 10, execution_intercept)
            with use_scope_stack(stack):
                assert await llm.execute("py_llm_propagated_w3c", make_request(), lambda _request: {"ok": True}) == {
                    "ok": True
                }
            await subscribers.flush_async()
            start = _llm_event(events, "py_llm_propagated_w3c", "start")
            expected = f"00-4bf92f3577b34da6a3ce929d0e0e4736-{start.uuid.replace('-', '')[-16:]}-00"
            assert observed == [
                (
                    start.uuid,
                    root_uuid,
                    expected,
                    "vendor=value",
                    expected,
                    expected,
                    "vendor=value",
                    expected,
                    "vendor=value",
                )
            ]
        finally:
            intercepts.deregister_llm_execution("py_llm_capture_propagated_w3c")
            subscribers.deregister("py_llm_capture_propagated_w3c")

    async def test_use_scope_stack_inside_callback_overrides_callback_context(self):
        root_uuid = "018f13f0-7c1a-7a80-8000-000000000711"
        parent_uuid = "018f13f0-7c1a-7a80-8000-000000000712"
        stack = create_scope_stack_from_propagation(PropagationContext(parent_uuid, root_uuid))
        observed = []

        async def provider(_request):
            before = capture_propagation_context()
            with use_scope_stack(stack):
                imported = capture_propagation_context()
                observed.append((imported.parent_uuid, imported.root_uuid, capture_traceparent()))
            after = capture_propagation_context()
            observed.append((before.parent_uuid, after.parent_uuid))
            return {"ok": True}

        assert await llm.execute("py_llm_use_imported_stack", make_request(), provider) == {"ok": True}

        expected = f"00-{root_uuid.replace('-', '')}-{parent_uuid.replace('-', '')[-16:]}-01"
        assert observed[0] == (parent_uuid, root_uuid, expected)
        assert observed[1][0] == observed[1][1]
        assert observed[1][0] != parent_uuid

    async def test_cancelling_execute_cancels_pending_execution_intercept(self) -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        cancelled = asyncio.Event()
        provider_calls: list[LLMRequest] = []
        events: list[Event] = []

        async def middleware(_name, request, _context, next):
            started.set()
            try:
                await release.wait()
                return await next(request)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        def provider(request):
            provider_calls.append(request)
            return {"ok": True}

        intercepts.register_llm_execution("py_llm_cancel_intercept", 1, middleware)
        subscribers.register("py_llm_cancel_events", events.append)
        try:
            execution = asyncio.ensure_future(llm.execute("cancel_llm", make_request(), provider))
            await asyncio.wait_for(started.wait(), timeout=1)
            execution.cancel()
            with pytest.raises(asyncio.CancelledError):
                await execution
            await asyncio.wait_for(cancelled.wait(), timeout=1)
            await subscribers.flush_async()
        finally:
            release.set()
            intercepts.deregister_llm_execution("py_llm_cancel_intercept")
            subscribers.deregister("py_llm_cancel_events")

        assert provider_calls == []
        lifecycle = [
            event.scope_category for event in events if isinstance(event, ScopeEvent) and event.name == "cancel_llm"
        ]
        assert lifecycle == ["start", "end"]

    async def test_cancelling_stream_execute_cancels_pending_stream_intercept(self) -> None:
        started = asyncio.Event()
        release = asyncio.Event()
        cancelled = asyncio.Event()
        provider_calls: list[LLMRequest] = []
        events: list[Event] = []

        async def middleware(_name, request, _context, next):
            started.set()
            try:
                await release.wait()
                return await next(request)
            except asyncio.CancelledError:
                cancelled.set()
                raise

        def provider(request):
            provider_calls.append(request)

            async def generate():
                yield {"token": "unexpected"}

            return generate()

        intercepts.register_llm_stream_execution("py_llm_stream_cancel_intercept", 1, middleware)
        subscribers.register("py_llm_stream_cancel_events", events.append)
        try:
            execution = asyncio.ensure_future(
                llm.stream_execute(
                    "cancel_stream_llm",
                    make_request(),
                    provider,
                    lambda _chunk: None,
                    lambda: {},
                )
            )
            await asyncio.wait_for(started.wait(), timeout=1)
            execution.cancel()
            with pytest.raises(asyncio.CancelledError):
                await execution
            await asyncio.wait_for(cancelled.wait(), timeout=1)
            await subscribers.flush_async()
        finally:
            release.set()
            intercepts.deregister_llm_stream_execution("py_llm_stream_cancel_intercept")
            subscribers.deregister("py_llm_stream_cancel_events")

        assert provider_calls == []
        lifecycle = [
            event.scope_category
            for event in events
            if isinstance(event, ScopeEvent) and event.name == "cancel_stream_llm"
        ]
        assert lifecycle == ["start", "end"]

    async def test_sync_middleware_preserves_async_caller_context(self) -> None:
        request_id = contextvars.ContextVar("llm_middleware_request_id", default="registration")
        observed: list[tuple[str, str]] = []

        def conditional(_request) -> None:
            observed.append(("conditional", request_id.get()))
            return None

        def request_intercept(_name, request, annotated):
            observed.append(("request", request_id.get()))
            return LLMRequestInterceptOutcome(request, annotated)

        def execution_intercept(_name, _request, _context, _next):
            observed.append(("execution", request_id.get()))
            return {"ok": True}

        guardrails.register_llm_conditional_execution("py_llm_context_conditional", 1, conditional)
        intercepts.register_llm_request("py_llm_context_request", 1, False, request_intercept)
        intercepts.register_llm_execution("py_llm_context_execution", 1, execution_intercept)
        token = request_id.set("emitter")
        try:
            assert await llm.execute("context_llm", make_request(), lambda _request: {}) == {"ok": True}
            await resolve_async_result(llm.conditional_execution(make_request()))
            standalone = await resolve_async_result(llm.request_intercepts("context_llm_standalone", make_request()))
            assert standalone.request.content == make_request().content
        finally:
            request_id.reset(token)
            intercepts.deregister_llm_execution("py_llm_context_execution")
            intercepts.deregister_llm_request("py_llm_context_request")
            guardrails.deregister_llm_conditional_execution("py_llm_context_conditional")

        assert observed == [
            ("conditional", "emitter"),
            ("request", "emitter"),
            ("execution", "emitter"),
            ("conditional", "emitter"),
            ("request", "emitter"),
        ]

    async def test_sync_stream_intercept_preserves_async_caller_context(self) -> None:
        request_id = contextvars.ContextVar("llm_stream_middleware_request_id", default="registration")
        observed: list[tuple[str, str]] = []

        def middleware(_name, request, _context, next):
            observed.append(("callback", request_id.get()))

            async def generate():
                observed.append(("generator-before", request_id.get()))
                await asyncio.sleep(0)
                observed.append(("generator-after", request_id.get()))
                upstream = await next(request)
                async for chunk in upstream:
                    yield chunk

            return generate()

        def provider(_request):
            async def generate():
                yield {"token": "ok"}

            return generate()

        intercepts.register_llm_stream_execution("py_llm_stream_context", 1, middleware)
        token = request_id.set("emitter")
        try:
            stream = await llm.stream_execute(
                "context_stream_llm",
                make_request(),
                provider,
                lambda _chunk: None,
                lambda: {},
            )
            assert [chunk async for chunk in stream] == [{"token": "ok"}]
        finally:
            request_id.reset(token)
            intercepts.deregister_llm_stream_execution("py_llm_stream_context")

        assert observed == [
            ("callback", "emitter"),
            ("generator-before", "emitter"),
            ("generator-after", "emitter"),
        ]

    async def test_custom_stream_iterator_methods_preserve_async_caller_context(self) -> None:
        request_id = contextvars.ContextVar("llm_custom_iterator_request_id", default="registration")
        observed: list[tuple[str, str]] = []

        class CustomIterator:
            def __aiter__(self):
                return self

            def __anext__(self):
                observed.append(("anext-sync", request_id.get()))

                async def step():
                    observed.append(("anext-before", request_id.get()))
                    await asyncio.sleep(0)
                    observed.append(("anext-after", request_id.get()))
                    return {"token": "ok"}

                return step()

            def aclose(self):
                observed.append(("aclose-sync", request_id.get()))

                async def close() -> None:
                    observed.append(("aclose-before", request_id.get()))
                    await asyncio.sleep(0)
                    observed.append(("aclose-after", request_id.get()))

                return close()

        def middleware(_name, _request, _context, _next):
            observed.append(("callback", request_id.get()))
            return CustomIterator()

        intercepts.register_llm_stream_execution("py_llm_custom_iterator_context", 1, middleware)
        token = request_id.set("emitter")
        try:
            stream = await llm.stream_execute(
                "custom_iterator_context_llm",
                make_request(),
                lambda _request: None,
                lambda _chunk: None,
                lambda: {},
            )
            assert await anext(stream) == {"token": "ok"}
            await stream.aclose()
        finally:
            request_id.reset(token)
            intercepts.deregister_llm_stream_execution("py_llm_custom_iterator_context")

        assert observed[:4] == [
            ("callback", "emitter"),
            ("anext-sync", "emitter"),
            ("anext-before", "emitter"),
            ("anext-after", "emitter"),
        ]
        assert [label for label, _value in observed[-3:]] == [
            "aclose-sync",
            "aclose-before",
            "aclose-after",
        ]
        assert all(value == "emitter" for _label, value in observed)

    async def test_default_lazy_stream_preserves_managed_parent_context(self) -> None:
        events = []
        subscribers.register("py_default_lazy_stream_context", events.append)
        owner = scope.push("py-default-lazy-stream-owner", ScopeType.Agent)

        def provider(_request):
            async def generate():
                yield {"parent_uuid": capture_propagation_context().parent_uuid}

            return generate()

        try:
            stream = await llm.stream_execute(
                "py_default_lazy_stream_context",
                make_request(),
                provider,
                lambda _chunk: None,
                lambda: {},
            )
            chunks = [chunk async for chunk in stream]
            await subscribers.flush_async()
        finally:
            scope.pop(owner)
            subscribers.deregister("py_default_lazy_stream_context")

        start = _llm_event(events, "py_default_lazy_stream_context", "start")
        assert chunks == [{"parent_uuid": start.uuid}]

    async def test_terminal_stream_error_close_waits_for_real_producer_cleanup(self) -> None:
        cleanup_started = asyncio.Event()
        release_cleanup = asyncio.Event()
        cleanup_finished = asyncio.Event()

        class FailingIterator:
            def __aiter__(self):
                return self

            async def __anext__(self):
                raise RuntimeError("provider stream failed")

            async def aclose(self) -> None:
                cleanup_started.set()
                await release_cleanup.wait()
                cleanup_finished.set()

        stream = await llm.stream_execute(
            "py_terminal_error_cleanup",
            make_request(),
            lambda _request: FailingIterator(),
            lambda _chunk: None,
            lambda: {},
        )
        with pytest.raises(RuntimeError, match="provider stream failed"):
            await anext(stream)
        await asyncio.wait_for(cleanup_started.wait(), timeout=2)

        closing = asyncio.ensure_future(stream.aclose())
        await asyncio.sleep(0)
        assert not closing.done()
        assert not cleanup_finished.is_set()
        release_cleanup.set()
        await asyncio.wait_for(closing, timeout=2)
        assert cleanup_finished.is_set()

    async def test_async_request_intercept_runs_on_originating_loop(self) -> None:
        originating_loop = asyncio.get_running_loop()

        async def intercept_fn(_name, request, annotated):
            await asyncio.sleep(0)
            assert asyncio.get_running_loop() is originating_loop
            content = {**request.content, "intercepted": True}
            return LLMRequestInterceptOutcome(LLMRequest(request.headers, content), annotated)

        intercepts.register_llm_request("py_llm_async_request_loop", 1, False, intercept_fn)
        try:
            result = await llm.execute(
                "async_request_llm",
                make_request(),
                lambda request: {"intercepted": request.content["intercepted"]},
            )
        finally:
            intercepts.deregister_llm_request("py_llm_async_request_loop")

        assert result == {"intercepted": True}

    async def test_request_intercept_modifies(self) -> None:
        def intercept_fn(name, request, annotated):
            # Request intercepts now operate on LLMRequest
            content = request.content
            content["intercepted"] = True
            return LLMRequestInterceptOutcome(LLMRequest(request.headers, content), annotated)

        intercepts.register_llm_request("py_llm_req_mod", 1, False, intercept_fn)

        def func(request):
            return {"saw_intercepted": request.content.get("intercepted", False)}

        request = make_request()
        result = await llm.execute("int_llm", request, func)
        assert result["saw_intercepted"] is True

        intercepts.deregister_llm_request("py_llm_req_mod")

    async def test_execution_intercept_replaces(self) -> None:
        intercepts.register_llm_execution(
            "py_llm_exec_rep",
            1,
            lambda name, request, context, next: {"from_intercept": True},
        )

        def original_func(request):
            return {"from_original": True}

        request = make_request()
        result = await llm.execute("exec_llm", request, original_func)
        assert result["from_intercept"] is True
        assert "from_original" not in result

        intercepts.deregister_llm_execution("py_llm_exec_rep")

    async def test_execution_intercept_can_await_next(self) -> None:
        async def middleware(name, request, context, next):
            updated = LLMRequest(request.headers, {**request.content, "model": "via-next"})
            result = await next(updated)
            result["from_intercept"] = True
            return result

        intercepts.register_llm_execution("py_llm_exec_next", 1, middleware)

        def original_func(request):
            return {"model": request.content["model"]}

        try:
            result = await llm.execute("exec_llm_next", make_request(), original_func)
            assert result == {"model": "via-next", "from_intercept": True}
        finally:
            intercepts.deregister_llm_execution("py_llm_exec_next")

    async def test_execution_intercept_rejects_next_after_settlement(self) -> None:
        captured_next = None
        provider_calls = 0

        async def middleware(_name, _request, _context, next):
            nonlocal captured_next
            captured_next = next
            return {"source": "intercept"}

        def provider(_request):
            nonlocal provider_calls
            provider_calls += 1
            return {"source": "provider"}

        intercepts.register_llm_execution("py_llm_late_next", 1, middleware)
        try:
            result = await llm.execute("late_next_llm", make_request(), provider)
            assert result == {"source": "intercept"}
            assert captured_next is not None
            with pytest.raises(RuntimeError, match="execution continuation is no longer active"):
                await captured_next(make_request())
        finally:
            intercepts.deregister_llm_execution("py_llm_late_next")

        assert provider_calls == 0

    async def test_stream_execution_intercept_can_await_next(self) -> None:
        def middleware(_name, request, _context, next):
            async def gen():
                updated = LLMRequest(request.headers, {**request.content, "prefix": "wrapped"})
                stream = await next(updated)
                async for chunk in stream:
                    yield {"token": f"{updated.content['prefix']}:{chunk['token']}"}

            return gen()

        def stream_func(request):
            async def gen():
                yield {"token": request.content["model"]}
                yield {"token": "done"}

            return gen()

        intercepts.register_llm_stream_execution("py_llm_stream_next", 1, middleware)
        try:
            stream = await llm.stream_execute(
                "stream_next_llm", make_request(), stream_func, lambda chunk: None, lambda: {}
            )
            chunks = []
            async for chunk in stream:
                chunks.append(chunk)

            assert chunks == [{"token": "wrapped:test-model"}, {"token": "wrapped:done"}]
        finally:
            intercepts.deregister_llm_stream_execution("py_llm_stream_next")

    async def test_stream_execution_intercept_rejects_next_after_settlement(self) -> None:
        captured_next = None
        provider_calls = 0

        async def middleware(_name, _request, _context, next):
            nonlocal captured_next
            captured_next = next

            async def replacement():
                yield {"source": "intercept"}

            return replacement()

        def provider(_request):
            nonlocal provider_calls
            provider_calls += 1

            async def stream():
                yield {"source": "provider"}

            return stream()

        intercepts.register_llm_stream_execution("py_llm_stream_late_next", 1, middleware)
        try:
            stream = await llm.stream_execute(
                "late_next_stream_llm", make_request(), provider, lambda _chunk: None, lambda: {}
            )
            assert [chunk async for chunk in stream] == [{"source": "intercept"}]
            assert captured_next is not None
            with pytest.raises(RuntimeError, match="execution continuation is no longer active"):
                await captured_next(make_request())
        finally:
            intercepts.deregister_llm_stream_execution("py_llm_stream_late_next")

        assert provider_calls == 0

    async def test_stream_execution_intercept_async_function_is_supported(self) -> None:
        def middleware(_name, request, _context, next):
            updated = LLMRequest(request.headers, {**request.content, "prefix": "async"})

            async def gen():
                upstream = await next(updated)
                async for chunk in upstream:
                    yield {"token": f"{updated.content['prefix']}:{chunk['token']}"}

            return gen()

        def stream_func(request):
            async def gen():
                yield {"token": request.content["model"]}
                yield {"token": "done"}

            return gen()

        intercepts.register_llm_stream_execution("py_llm_stream_async", 1, middleware)
        try:
            stream = await llm.stream_execute(
                "stream_async_llm", make_request(), stream_func, lambda chunk: None, lambda: {}
            )
            chunks = []
            async for chunk in stream:
                chunks.append(chunk)

            assert chunks == [{"token": "async:test-model"}, {"token": "async:done"}]
        finally:
            intercepts.deregister_llm_stream_execution("py_llm_stream_async")


class TestLLMStreaming:
    @pytest.mark.parametrize("collector_kind", ["sync", "async", "awaitable"])
    @pytest.mark.parametrize("finalizer_kind", ["sync", "async", "awaitable"])
    @pytest.mark.parametrize("close_early", [False, True])
    async def test_stream_callbacks_await_before_yield_and_finalize(
        self, collector_kind: str, finalizer_kind: str, close_early: bool
    ) -> None:
        loop = asyncio.get_running_loop()
        request_id = contextvars.ContextVar("stream_callbacks_request_id")
        request_id.set("caller")
        collected = []
        finalizer_calls = []
        events = []

        def check_context():
            assert asyncio.get_running_loop() is loop
            assert request_id.get() == "caller"

        async def provider(_request):
            yield {"d": 0}
            if close_early:
                await asyncio.Event().wait()
            yield {"d": 1}

        def collect(chunk):
            check_context()
            collected.append(chunk)

        def finish():
            check_context()
            finalizer_calls.append(True)
            return {"chunks": collected}

        async def async_collect(chunk):
            await asyncio.sleep(0)
            collect(chunk)

        async def async_finish():
            await asyncio.sleep(0)
            return finish()

        # Regular functions returning Futures exercise awaitable detection
        # independently of coroutine-function detection.
        def future_collect(chunk):
            return asyncio.ensure_future(async_collect(chunk))

        def future_finish():
            return asyncio.ensure_future(async_finish())

        callbacks = {
            "sync": (collect, finish),
            "async": (async_collect, async_finish),
            "awaitable": (future_collect, future_finish),
        }
        subscribers.register("py_stream_callbacks", events.append)
        stream = None
        try:
            stream = await llm.stream_execute(
                "stream_callbacks", make_request(), provider, callbacks[collector_kind][0], callbacks[finalizer_kind][1]
            )
            chunks = [await asyncio.wait_for(anext(stream), 5)]
            assert collected[: len(chunks)] == chunks
            if close_early:
                await asyncio.wait_for(stream.aclose(), 5)
            else:
                chunks.extend([chunk async for chunk in stream])
            assert collected == chunks
            assert finalizer_calls == [True]
            await asyncio.wait_for(stream.aclose(), 5)
            assert finalizer_calls == [True]
        finally:
            if stream is not None:
                await stream.aclose()
            await subscribers.flush_async()
            subscribers.deregister("py_stream_callbacks")

        end = _llm_event(events, "stream_callbacks", "end")
        assert end.data == {"chunks": chunks}
        assert end.metadata["otel.status_code"] == ("ERROR" if close_early else "OK")

    @pytest.mark.skipif(sys.platform not in {"darwin", "linux"}, reason="local polling requires native stack bounds")
    @pytest.mark.parametrize("layers", [0, 2])
    async def test_stream_chunks_stay_on_event_loop_and_isolate_collector_mutations(self, layers: int) -> None:
        loop = asyncio.get_running_loop()
        loop_thread = threading.get_ident()
        original = {"token": "hello", "nested": {"value": 1}}
        collected = []
        finalized = []

        async def provider(_request):
            for _ in range(100):
                await asyncio.sleep(0)
                yield original

        def middleware(_name, request, _context, next_call):
            async def wrapped():
                upstream = await next_call(request)
                try:
                    async for chunk in upstream:
                        assert asyncio.get_running_loop() is loop
                        yield chunk
                finally:
                    await upstream.aclose()

            return wrapped()

        def collect(chunk):
            assert threading.get_ident() == loop_thread
            assert asyncio.get_running_loop() is loop
            chunk["nested"]["value"] = 2
            collected.append(chunk)

        def finalize():
            finalized.append(True)
            return {"chunks": collected}

        names = [f"py_stream_local_loop_{index}" for index in range(layers)]
        for name in names:
            intercepts.register_llm_stream_execution(name, 1, middleware)
        try:
            stream = await llm.stream_execute("local_loop_stream", make_request(), provider, collect, finalize)
            try:
                chunks = [chunk async for chunk in stream]
            finally:
                await stream.aclose()
        finally:
            for name in names:
                intercepts.deregister_llm_stream_execution(name)

        assert chunks == [original] * 100
        assert original == {"token": "hello", "nested": {"value": 1}}
        assert len(collected) == 100
        assert all(chunk["nested"]["value"] == 2 for chunk in collected)
        assert all(chunk is not observed for chunk, observed in zip(chunks, collected, strict=True))
        assert finalized == [True]

    def test_execute_on_small_thread_stack(self) -> None:
        """Check small-stack LLM calls and isolation between synchronous callers."""
        # musl defaults to 128 KiB thread stacks. Isolate a native stack
        # overflow so a regression reports a failed test instead of killing pytest.
        script = textwrap.dedent(
            """
            import asyncio
            import contextvars
            import threading
            from concurrent.futures import Future, ThreadPoolExecutor

            from nemo_relay import (
                LLMRequest, LLMRequestInterceptOutcome, PendingMarkSpec,
                intercepts, llm, subscribers,
            )

            request_id = contextvars.ContextVar("small-stack-request-id")
            concurrent_intercept_barrier = threading.Barrier(2)

            def intercept(name, request, annotated):
                "Check each callback's context before and after overlapping calls."
                expected_context = request.content.get("expected_context", "small-stack")
                assert request_id.get() == expected_context
                if name.startswith("concurrent-"):
                    concurrent_intercept_barrier.wait(timeout=5)
                    assert request_id.get() == expected_context
                content = request.content
                content["intercepted"] = True
                return LLMRequestInterceptOutcome(
                    LLMRequest(request.headers, content), annotated,
                    [PendingMarkSpec("small-stack-intercept")],
                )

            def check_request_outcome(outcome):
                "Check that request rewriting and pending marks survive the bridge."
                assert outcome.request.content["intercepted"] is True
                assert [mark.name for mark in outcome.pending_marks] == ["small-stack-intercept"]

            async def main():
                "Exercise asynchronous LLM APIs on the constrained caller stack."
                outcome = await llm.request_intercepts(
                    "small-stack-request", LLMRequest({}, {"messages": []}),
                )
                check_request_outcome(outcome)
                collected = []
                events = []
                finalized = []
                subscribers.register("small-stack", events.append)

                async def provider(request):
                    "Produce a deterministic stream for lifecycle checks."
                    yield {"token": "hello"}
                    yield {"token": "world"}

                async def collect(chunk):
                    "Await collection on the constrained caller's loop."
                    await asyncio.sleep(0)
                    assert request_id.get() == "small-stack"
                    collected.append(chunk)

                async def finalize():
                    "Record finalization and return the collected stream payload."
                    await asyncio.sleep(0)
                    assert request_id.get() == "small-stack"
                    finalized.append(True)
                    return {"chunks": collected}

                try:
                    stream = await llm.stream_execute(
                        "small-stack",
                        LLMRequest({}, {"messages": [], "model": "test-model"}),
                        provider,
                        collect,
                        finalize,
                    )
                    chunks = [chunk async for chunk in stream]
                    assert chunks == [{"token": "hello"}, {"token": "world"}]
                    assert collected == chunks
                    assert finalized == [True]
                    await subscribers.flush_async()
                    lifecycle = [e for e in events if e.name == "small-stack"]
                    assert [e.scope_category for e in lifecycle] == ["start", "end"]
                    assert lifecycle[-1].data == {"chunks": chunks}
                    response = await llm.execute(
                        "small-stack-single",
                        LLMRequest({}, {"messages": [], "model": "test-model"}),
                        lambda request: {"ok": True},
                    )
                    assert response == {"ok": True}
                finally:
                    try:
                        # Deregistration leaves queued callbacks active. Drain
                        # the final LLM events before closing the loop and Python.
                        await subscribers.flush_async()
                        final_events = [e for e in events if e.name == "small-stack-single"]
                        assert [e.scope_category for e in final_events] == ["start", "end"]
                    finally:
                        subscribers.deregister("small-stack")

            result = Future()

            def run():
                "Run synchronous, concurrent, and asynchronous caller scenarios."
                try:
                    request_id.set("small-stack")
                    intercepts.register_llm_request("small-stack-intercept", 1, False, intercept)
                    try:
                        outcome = llm.request_intercepts(
                            "small-stack-request", LLMRequest({}, {"messages": []}),
                        )
                        check_request_outcome(outcome)

                        def check_concurrent_context(value):
                            "Invoke synchronous middleware with a distinct caller context."
                            request_id.set(value)
                            outcome = llm.request_intercepts(
                                f"concurrent-{value}",
                                LLMRequest({}, {"messages": [], "expected_context": value}),
                            )
                            check_request_outcome(outcome)

                        with ThreadPoolExecutor(max_workers=2) as pool:
                            futures = [
                                pool.submit(check_concurrent_context, value)
                                for value in ("request-a", "request-b")
                            ]
                            for future in futures:
                                future.result(timeout=10)
                        asyncio.run(main())
                    finally:
                        intercepts.deregister_llm_request("small-stack-intercept")
                except BaseException as error:
                    result.set_exception(error)
                else:
                    result.set_result(None)

            threading.stack_size(128 * 1024)
            worker = threading.Thread(target=run)
            worker.start()
            worker.join()
            result.result()
            """
        )
        completed = subprocess.run(
            [sys.executable, "-X", "faulthandler", "-c", script],
            check=False,
            capture_output=True,
            text=True,
            timeout=30,
        )
        assert completed.returncode == 0, completed.stderr

    async def test_stream_execute(self) -> None:
        # Stream functions now take LLMRequest and return async iterator of Json
        def stream_func(request):
            async def gen():
                yield {"token": "hello"}
                yield {"token": "world"}

            return gen()

        collected = []

        def collector(chunk) -> None:
            collected.append(chunk)

        def finalizer():
            return {"chunks": collected}

        request = make_request()
        stream = await llm.stream_execute("stream_llm", request, stream_func, collector, finalizer)
        chunks = []
        async for chunk in stream:
            chunks.append(chunk)

        assert len(chunks) >= 2
        # Collector should have received all chunks
        assert len(collected) == len(chunks)

        assert await asyncio.wait_for(stream.aclose(), timeout=1) is None
        assert await asyncio.wait_for(stream.aclose(), timeout=1) is None

    async def test_async_response_sanitizer_runs_during_stream_finalization(self) -> None:
        events = []
        originating_loop = asyncio.get_running_loop()
        subscribers.register("py_llm_async_stream_sanitizer_sub", events.append)

        async def sanitize_response(response, context) -> dict:
            del context
            await asyncio.sleep(0)
            assert asyncio.get_running_loop() is originating_loop
            return {"sanitized": response["raw"]}

        async def stream_func(request) -> AsyncIterator[dict]:
            del request
            yield {"token": "hello"}

        guardrails.register_llm_sanitize_response("py_llm_async_stream_sanitizer", 1, sanitize_response)
        try:
            stream = await llm.stream_execute(
                "stream_async_response_sanitizer",
                make_request(),
                stream_func,
                lambda _chunk: None,
                lambda: {"raw": True},
            )
            assert [chunk async for chunk in stream] == [{"token": "hello"}]
            await subscribers.flush_async()
        finally:
            guardrails.deregister_llm_sanitize_response("py_llm_async_stream_sanitizer")
            subscribers.deregister("py_llm_async_stream_sanitizer_sub")

        end = _llm_event(events, "stream_async_response_sanitizer", "end")
        assert end.data == {"sanitized": True}

    async def test_stream_response_sanitizer_preserves_emitter_contextvars(self) -> None:
        request_id = contextvars.ContextVar("stream_request_id", default="registration")
        observed = []

        async def sanitize_response(response, context):
            del context
            observed.append(request_id.get())
            await asyncio.sleep(0)
            observed.append(request_id.get())
            return response

        async def stream_func(request):
            del request
            yield {"token": "hello"}

        guardrails.register_llm_sanitize_response(
            "py_llm_stream_contextvars",
            1,
            sanitize_response,
        )
        token = request_id.set("caller")
        try:
            stream = await llm.stream_execute(
                "stream_contextvars",
                make_request(),
                stream_func,
                lambda _chunk: None,
                lambda: {"done": True},
            )
            assert [chunk async for chunk in stream] == [{"token": "hello"}]
            await subscribers.flush_async()
        finally:
            request_id.reset(token)
            guardrails.deregister_llm_sanitize_response("py_llm_stream_contextvars")

        assert observed == ["caller", "caller"]

    async def test_stream_execute_aclose_stops_partially_consumed_stream(self) -> None:
        producer_closed = asyncio.Event()
        wait_for_more_chunks = asyncio.Event()

        async def stream_func(request):
            try:
                yield {"token": "first"}
                await wait_for_more_chunks.wait()
            finally:
                producer_closed.set()

        stream = await llm.stream_execute(
            "stream_aclose_llm",
            make_request(),
            stream_func,
            lambda chunk: None,
            lambda: {},
        )
        assert await anext(stream) == {"token": "first"}

        assert await asyncio.wait_for(stream.aclose(), timeout=1) is None
        assert producer_closed.is_set()
        assert await asyncio.wait_for(stream.aclose(), timeout=1) is None
        with pytest.raises(StopAsyncIteration):
            await asyncio.wait_for(anext(stream), timeout=1)

    async def test_stream_execute_propagates_generator_error(self) -> None:
        def stream_func(request):
            async def gen():
                yield {"token": "hello"}
                raise RuntimeError("stream boom")

            return gen()

        stream = await llm.stream_execute(
            "stream_error_llm", make_request(), stream_func, lambda chunk: None, lambda: {}
        )
        assert await anext(stream) == {"token": "hello"}
        with pytest.raises(RuntimeError, match="stream boom"):
            await anext(stream)

    async def test_stream_execute_rejects_invalid_iterator(self) -> None:
        stream = await llm.stream_execute(
            "stream_invalid_iter_llm",
            make_request(),
            lambda request: object(),
            lambda chunk: None,
            lambda: {},
        )
        with pytest.raises(TypeError, match="expected an asynchronous iterator"):
            await anext(stream)

    async def test_stream_execute_handles_iterator_that_stops_in___anext__(self) -> None:
        stream = await llm.stream_execute(
            "stream_direct_stop_llm",
            make_request(),
            lambda request: _ImmediateStopAsyncIter(),
            lambda chunk: None,
            lambda: {},
        )
        chunks = []
        async for chunk in stream:
            chunks.append(chunk)
        assert chunks == []

    async def test_stream_execute_propagates_direct___anext__error(self) -> None:
        stream = await llm.stream_execute(
            "stream_direct_error_llm",
            make_request(),
            lambda request: _BrokenAsyncIter(),
            lambda chunk: None,
            lambda: {},
        )
        with pytest.raises(RuntimeError, match="direct __anext__ boom"):
            await anext(stream)

    async def test_stream_execute_propagates_cancelled_error_raised_by_iterator(self) -> None:
        stream = await llm.stream_execute(
            "stream_cancelled_error_llm",
            make_request(),
            lambda request: _CancelledAsyncIter(),
            lambda chunk: None,
            lambda: {},
        )
        with pytest.raises(asyncio.CancelledError):
            await anext(stream)

        current = asyncio.current_task()
        assert current is not None and current.cancelling() == 0

    async def test_stream_execution_intercept_rejects_invalid_iterator(self) -> None:
        intercepts.register_llm_stream_execution(
            "py_llm_stream_bad_iter",
            1,
            cast(intercepts.LlmStreamExecutionIntercept, lambda name, request, context, next: object()),
        )
        try:
            stream = await llm.stream_execute(
                "stream_intercept_invalid_iter_llm",
                make_request(),
                lambda request: _single_chunk_stream(),
                lambda chunk: None,
                lambda: {},
            )
            with pytest.raises(TypeError, match="expected an asynchronous iterator"):
                await anext(stream)
        finally:
            intercepts.deregister_llm_stream_execution("py_llm_stream_bad_iter")

    async def test_stream_execution_intercept_handles_iterator_that_stops_in___anext__(self) -> None:
        intercepts.register_llm_stream_execution(
            "py_llm_stream_direct_stop",
            1,
            lambda name, request, context, next: _ImmediateStopAsyncIter(),
        )
        try:
            stream = await llm.stream_execute(
                "stream_intercept_direct_stop_llm",
                make_request(),
                lambda request: _single_chunk_stream(),
                lambda chunk: None,
                lambda: {},
            )
            chunks = []
            async for chunk in stream:
                chunks.append(chunk)
            assert chunks == []
        finally:
            intercepts.deregister_llm_stream_execution("py_llm_stream_direct_stop")

    async def test_stream_execution_intercept_propagates_direct___anext__error(self) -> None:
        intercepts.register_llm_stream_execution(
            "py_llm_stream_direct_error",
            1,
            lambda name, request, context, next: _BrokenAsyncIter(),
        )
        try:
            stream = await llm.stream_execute(
                "stream_intercept_direct_error_llm",
                make_request(),
                lambda request: _single_chunk_stream(),
                lambda chunk: None,
                lambda: {},
            )
            with pytest.raises(RuntimeError, match="direct __anext__ boom"):
                await anext(stream)
        finally:
            intercepts.deregister_llm_stream_execution("py_llm_stream_direct_error")

    @pytest.mark.parametrize("chunks_before_error", [0, 1])
    async def test_stream_execution_intercept_forwards_a_provider_stream_error(self, chunks_before_error: int) -> None:
        def forward(
            name: str, request: LLMRequest, context: LlmExecutionContext, next_call: _StreamNext
        ) -> AsyncIterator[Json]:
            async def gen() -> AsyncIterator[Json]:
                async for chunk in await next_call(request):
                    yield chunk

            return gen()

        intercepts.register_llm_stream_execution("py_llm_stream_forwarded_error", 1, forward)
        try:
            stream = await llm.stream_execute(
                "stream_forwarded_error_llm",
                make_request(),
                lambda request: _failing_stream(chunks_before_error),
                lambda chunk: None,
                lambda: {},
            )
            chunks: list[Json] = []
            with pytest.raises(ConnectionError, match="provider stream cut"):
                async for chunk in stream:
                    chunks.append(chunk)
            assert chunks == [{"token": index} for index in range(chunks_before_error)]
        finally:
            intercepts.deregister_llm_stream_execution("py_llm_stream_forwarded_error")

    @pytest.mark.parametrize("chunks_before_error", [0, 1])
    async def test_stream_execution_intercept_recovers_from_a_provider_stream_error(
        self, chunks_before_error: int
    ) -> None:
        def recover(
            name: str, request: LLMRequest, context: LlmExecutionContext, next_call: _StreamNext
        ) -> AsyncIterator[Json]:
            async def gen() -> AsyncIterator[Json]:
                try:
                    async for chunk in await next_call(request):
                        yield chunk
                except ConnectionError:
                    yield {"token": "recovered"}

            return gen()

        intercepts.register_llm_stream_execution("py_llm_stream_recovered_error", 1, recover)
        try:
            stream = await llm.stream_execute(
                "stream_recovered_error_llm",
                make_request(),
                lambda request: _failing_stream(chunks_before_error),
                lambda chunk: None,
                lambda: {},
            )
            chunks = [chunk async for chunk in stream]
            assert chunks == [*({"token": index} for index in range(chunks_before_error)), {"token": "recovered"}]
        finally:
            intercepts.deregister_llm_stream_execution("py_llm_stream_recovered_error")

    async def test_stream_execution_intercept_failure_emits_exception_type(self) -> None:
        events = []
        subscribers.register("py_llm_stream_intercept_failure_sub", events.append)

        def failing_middleware(name, request, context, next) -> Never:
            raise ValueError("stream intercept boom")

        intercepts.register_llm_stream_execution(
            "py_llm_stream_failure",
            1,
            failing_middleware,
        )
        try:
            with pytest.raises(ValueError, match="stream intercept boom"):
                await llm.stream_execute(
                    "stream_intercept_failure_llm",
                    make_request(),
                    lambda request: _single_chunk_stream(),
                    lambda chunk: None,
                    lambda: {},
                )
        finally:
            intercepts.deregister_llm_stream_execution("py_llm_stream_failure")
            await subscribers.flush_async()
            subscribers.deregister("py_llm_stream_intercept_failure_sub")

        metadata = _llm_event(events, "stream_intercept_failure_llm", "end").metadata
        assert isinstance(metadata, dict)
        assert metadata["exception.type"] == "ValueError"
        assert metadata["error.type"] == "application_error"

    @pytest.mark.parametrize("async_callback", [False, True])
    async def test_stream_execute_collector_failure_raises(self, async_callback: bool) -> None:
        events = []
        subscribers.register("py_llm_stream_collector_failure_sub", events.append)

        def stream_func(request):
            async def gen():
                yield {"token": "hello"}

            return gen()

        failure = RuntimeError("collector boom")

        def collect(_chunk):
            raise failure

        async def async_collect(chunk):
            await asyncio.sleep(0)
            collect(chunk)

        try:
            stream = await llm.stream_execute(
                "stream_collector_fail_llm",
                make_request(),
                stream_func,
                async_collect if async_callback else collect,
                lambda: {},
            )
            with pytest.raises(RuntimeError, match="collector boom") as caught:
                await asyncio.wait_for(anext(stream), 5)
            assert caught.value is failure
            await stream.aclose()
            await subscribers.flush_async()
        finally:
            subscribers.deregister("py_llm_stream_collector_failure_sub")

        metadata = _llm_event(events, "stream_collector_fail_llm", "end").metadata
        assert isinstance(metadata, dict)
        assert metadata["exception.type"] == "RuntimeError"

    async def test_stream_execute_callback_failure_emits_exception_type(self) -> None:
        events = []
        subscribers.register("py_llm_stream_callback_failure_sub", events.append)

        def stream_func(request) -> Never:
            raise ValueError("stream callback boom")

        async def async_stream_func(request) -> Never:
            raise TypeError("async stream callback boom")

        try:
            with pytest.raises(ValueError, match="stream callback boom"):
                await llm.stream_execute(
                    "stream_callback_fail_llm",
                    make_request(),
                    stream_func,
                    lambda chunk: None,
                    lambda: {},
                )
            with pytest.raises(TypeError, match="async stream callback boom"):
                await llm.stream_execute(
                    "async_stream_callback_fail_llm",
                    make_request(),
                    async_stream_func,
                    lambda chunk: None,
                    lambda: {},
                )
            await subscribers.flush_async()
        finally:
            subscribers.deregister("py_llm_stream_callback_failure_sub")

        metadata = _llm_event(events, "stream_callback_fail_llm", "end").metadata
        assert isinstance(metadata, dict)
        assert metadata["exception.type"] == "ValueError"
        assert metadata["error.type"] == "application_error"
        metadata = _llm_event(events, "async_stream_callback_fail_llm", "end").metadata
        assert isinstance(metadata, dict)
        assert metadata["exception.type"] == "TypeError"
        assert metadata["error.type"] == "application_error"
        assert metadata["otel.status_description"] == "async stream callback boom"

    @pytest.mark.parametrize("async_callback", [False, True])
    @pytest.mark.parametrize("close_early", [False, True])
    @pytest.mark.parametrize("invalid_output", [False, True])
    async def test_stream_execute_finalizer_failure_propagates(
        self, close_early: bool, invalid_output: bool, async_callback: bool
    ) -> None:
        events: list[Event] = []
        subscriber_name = "py_llm_finalizer_failure"
        name = "finalizer_failure"
        finalizer_calls = 0
        cleanup_calls = 0
        finalizer_exception = RuntimeError("finalizer boom")
        subscribers.register(subscriber_name, events.append)

        async def stream_func(_request: LLMRequest) -> AsyncIterator[Json]:
            nonlocal cleanup_calls
            try:
                yield {"token": "hello"}
                if close_early:
                    await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                cleanup_calls += 1

        def finish() -> Json:
            nonlocal finalizer_calls
            finalizer_calls += 1
            if invalid_output:
                return cast(Json, object())
            raise finalizer_exception

        async def async_finish():
            await asyncio.sleep(0)
            return finish()

        stream = None
        try:
            stream = await llm.stream_execute(
                name, make_request(), stream_func, lambda chunk: None, async_finish if async_callback else finish
            )
            assert await asyncio.wait_for(anext(stream), timeout=5) == {"token": "hello"}
            expected_exception = ValueError if invalid_output else RuntimeError
            expected_message = "Failed to convert to JSON" if invalid_output else "finalizer boom"
            with pytest.raises(expected_exception, match=expected_message) as caught:
                if close_early:
                    await asyncio.wait_for(stream.aclose(), timeout=5)
                else:
                    await asyncio.wait_for(anext(stream), timeout=5)
            if not invalid_output:
                assert caught.value is finalizer_exception
            assert cleanup_calls == 1
            assert finalizer_calls == 1
            await asyncio.wait_for(stream.aclose(), timeout=5)
        finally:
            try:
                if stream is not None:
                    await asyncio.wait_for(stream.aclose(), timeout=5)
                await subscribers.flush_async()
            finally:
                subscribers.deregister(subscriber_name)

        endings = [
            event
            for event in events
            if isinstance(event, ScopeEvent) and event.name == name and event.scope_category == "end"
        ]
        assert len(endings) == 1
        end = endings[0]
        assert end.data is None
        assert isinstance(end.metadata, dict)
        assert end.metadata["otel.status_code"] == "ERROR"
        assert end.metadata["exception.type"] == expected_exception.__name__

    @pytest.mark.parametrize("async_callback", [False, True])
    @pytest.mark.parametrize("response", [None, {"text": "hello"}])
    async def test_stream_execute_finalizer_success_preserves_aggregate(
        self, response: Json, async_callback: bool
    ) -> None:
        events: list[Event] = []
        subscriber_name = "py_llm_finalizer_success"
        finalizer_calls = 0
        subscribers.register(subscriber_name, events.append)

        async def stream_func(_request: LLMRequest) -> AsyncIterator[Json]:
            yield {"token": "hello"}

        def finish() -> Json:
            nonlocal finalizer_calls
            finalizer_calls += 1
            return response

        async def async_finish():
            await asyncio.sleep(0)
            return finish()

        stream = None
        try:
            stream = await llm.stream_execute(
                "finalizer_success",
                make_request(),
                stream_func,
                lambda chunk: None,
                async_finish if async_callback else finish,
            )
            assert [chunk async for chunk in stream] == [{"token": "hello"}]
            assert finalizer_calls == 1
        finally:
            try:
                if stream is not None:
                    await stream.aclose()
                await subscribers.flush_async()
            finally:
                subscribers.deregister(subscriber_name)

        end = _llm_event(events, "finalizer_success", "end")
        assert end.data == response
        assert isinstance(end.metadata, dict)
        assert end.metadata["otel.status_code"] == "OK"

    @pytest.mark.parametrize("async_callback", [False, True])
    @pytest.mark.parametrize("close_with_unread_error", [False, True])
    async def test_stream_execute_source_failure_precedes_finalizer_failure(
        self, close_with_unread_error: bool, async_callback: bool
    ) -> None:
        events: list[Event] = []
        subscriber_name = "py_llm_finalizer_precedence"
        name = "finalizer_error_precedence"
        source_exception = ValueError("source failed")
        finalizer_calls = 0
        cleanup_calls = 0
        source_ended = asyncio.Event()
        event_loop = asyncio.get_running_loop()

        def observe(event: Event) -> None:
            events.append(event)
            if isinstance(event, ScopeEvent) and event.name == name and event.scope_category == "end":
                event_loop.call_soon_threadsafe(source_ended.set)

        async def stream_func(_request: LLMRequest) -> AsyncIterator[Json]:
            nonlocal cleanup_calls
            try:
                yield {"token": "hello"}
                raise source_exception
            finally:
                await asyncio.sleep(0)
                cleanup_calls += 1

        def finish() -> Never:
            nonlocal finalizer_calls
            finalizer_calls += 1
            raise RuntimeError("finalizer failed")

        subscribers.register(subscriber_name, observe)

        async def async_finish():
            await asyncio.sleep(0)
            return finish()

        stream = None
        try:
            stream = await llm.stream_execute(
                name, make_request(), stream_func, lambda chunk: None, async_finish if async_callback else finish
            )
            assert await asyncio.wait_for(anext(stream), timeout=5) == {"token": "hello"}
            if close_with_unread_error:
                await asyncio.wait_for(source_ended.wait(), timeout=5)
                await subscribers.flush_async()
            with pytest.raises(ValueError, match="source failed") as caught:
                if close_with_unread_error:
                    await asyncio.wait_for(stream.aclose(), timeout=5)
                else:
                    await asyncio.wait_for(anext(stream), timeout=5)
            assert caught.value is source_exception
            assert cleanup_calls == 1
            assert finalizer_calls == 1
            await asyncio.wait_for(stream.aclose(), timeout=5)
        finally:
            try:
                if stream is not None:
                    await asyncio.wait_for(stream.aclose(), timeout=5)
                await subscribers.flush_async()
            finally:
                subscribers.deregister(subscriber_name)

        end = _llm_event(events, name, "end")
        assert isinstance(end.metadata, dict)
        assert end.metadata["otel.status_code"] == "ERROR"
        assert end.metadata["exception.type"] == "ValueError"
        assert "source failed" in str(end.metadata["otel.status_description"])
        assert "finalizer failed" not in str(end.metadata["otel.status_description"])

    async def test_subscriber_exception_does_not_break_streaming(self) -> None:
        seen = []
        subscribers.register("py_llm_bad_sub", lambda event: raise_runtime_error("subscriber boom"))
        subscribers.register("py_llm_good_sub", lambda event: seen.append(event.kind))
        try:
            handle = llm.call("llm_subscriber_error", make_request())
            llm.call_end(handle, {"ok": True})
        finally:
            try:
                await subscribers.flush_async()
            finally:
                subscribers.deregister("py_llm_bad_sub")
                subscribers.deregister("py_llm_good_sub")

        assert seen == ["scope", "scope"]


async def _single_chunk_stream():
    yield {"token": "downstream"}


_StreamNext: TypeAlias = Callable[[LLMRequest], Awaitable[AsyncIterator[Json]]]


async def _failing_stream(chunks: int) -> AsyncIterator[Json]:
    for index in range(chunks):
        yield {"token": index}
    raise ConnectionError("provider stream cut")


class _ImmediateStopAsyncIter:
    def __aiter__(self):
        return self

    def __anext__(self):
        raise StopAsyncIteration


class _BrokenAsyncIter:
    def __aiter__(self):
        return self

    def __anext__(self):
        raise RuntimeError("direct __anext__ boom")


class _CancelledAsyncIter:
    def __aiter__(self):
        return self

    async def __anext__(self):
        raise asyncio.CancelledError("iterator cancelled itself")


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("supplied", [None, {}, {"data": {}}, {"data": {"private": "llm-context-sentinel"}}])
async def test_llm_application_context_isolated_snapshot_and_nested_calls(streaming, supplied):
    seen = []
    expected = copy.deepcopy(supplied)

    async def inner(name, request, context, next_call):
        seen.append((name, copy.deepcopy(context.execution_context)))
        return await next_call(request)

    async def outer(name, request, context, next_call):
        if name == "nested":
            return await next_call(request)
        snapshot = context.execution_context
        if snapshot is not None:
            snapshot["data"] = {"changed": True}
        await llm.execute("nested", make_request(), lambda request: {"nested": True})
        return await next_call(request)

    register = intercepts.register_llm_stream_execution if streaming else intercepts.register_llm_execution
    deregister = intercepts.deregister_llm_stream_execution if streaming else intercepts.deregister_llm_execution
    intercepts.register_llm_execution("application-inner", 10, inner)
    if streaming:
        intercepts.register_llm_stream_execution("application-stream-inner", 10, inner)
    register("application-outer", 1, outer)

    async def provider(request):
        yield {"chunk": 1}

    try:
        if streaming:
            stream = await llm.stream_execute(
                "parent", make_request(), provider, lambda chunk: None, lambda: {}, execution_context=supplied
            )
            assert [chunk async for chunk in stream] == [{"chunk": 1}]
        else:
            assert await llm.execute(
                "parent", make_request(), lambda request: {"ok": True}, execution_context=supplied
            ) == {"ok": True}
        assert supplied == expected
        assert seen == [("nested", None), ("parent", expected)]
    finally:
        deregister("application-outer")
        intercepts.deregister_llm_execution("application-inner")
        if streaming:
            intercepts.deregister_llm_stream_execution("application-stream-inner")


@pytest.mark.parametrize(
    ("value", "message"),
    [
        ([], _CONTEXT_SCHEMA_MISMATCH),
        ({"unknown": {}}, _CONTEXT_SCHEMA_MISMATCH),
        ({"data": {}, "extra": 1}, _CONTEXT_SCHEMA_MISMATCH),
        ({"data": None}, _CONTEXT_SCHEMA_MISMATCH),
        ({"data": []}, _CONTEXT_SCHEMA_MISMATCH),
        ({"data": {"value": "\ud800"}}, _CONTEXT_SCHEMA_MISMATCH),
        ({"data": {"huge": "x" * 16384}}, "LLM execution context exceeds 16384 serialized bytes"),
    ],
)
async def test_llm_application_context_rejected_before_callbacks(value: object, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        await llm.execute(
            "invalid", make_request(), lambda request: pytest.fail("provider ran"), execution_context=value
        )


async def test_llm_application_context_bounds_python_conversion():
    deep = {}
    for _ in range(2000):
        deep = {"child": deep}
    with pytest.raises(ValueError, match="64 container levels"):
        llm.execute("deep", make_request(), lambda request: {}, execution_context=deep)
    shared = None
    for _ in range(18):
        shared = [shared, shared]
    with pytest.raises(ValueError, match="16384 serialized bytes"):
        llm.execute("shared", make_request(), lambda request: {}, execution_context={"data": {"value": shared}})


@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("number", [float("nan"), float("inf"), -float("inf")])
async def test_llm_context_rejects_nonfinite_numbers_before_middleware(streaming, number):
    calls = []

    async def intercept(name, request, context, next_call):
        calls.append("intercept")
        return await next_call(request)

    register = intercepts.register_llm_stream_execution if streaming else intercepts.register_llm_execution
    deregister = intercepts.deregister_llm_stream_execution if streaming else intercepts.deregister_llm_execution
    register("nonfinite-context", 1, intercept)
    try:

        def provider(request):
            calls.append("provider")
            return {}

        with pytest.raises(ValueError, match=_CONTEXT_SCHEMA_MISMATCH):
            if streaming:
                await llm.stream_execute(
                    "invalid-context",
                    make_request(),
                    provider,
                    lambda chunk: None,
                    lambda: {},
                    execution_context={"data": {"number": number}},
                )
            else:
                await llm.execute(
                    "invalid-context", make_request(), provider, execution_context={"data": {"number": number}}
                )
        assert calls == []
        valid_context = {"data": {"recovery": True}}
        if streaming:

            async def recovery_provider(request):
                calls.append("provider")
                yield {"recovered": True}

            stream = await llm.stream_execute(
                "recovery",
                make_request(),
                recovery_provider,
                lambda chunk: None,
                lambda: {},
                execution_context=valid_context,
            )
            assert [chunk async for chunk in stream] == [{"recovered": True}]
            assert calls == ["intercept", "provider"]
        else:
            assert await llm.execute("recovery", make_request(), provider, execution_context=valid_context) == {}
            assert calls == ["intercept", "provider"]
    finally:
        deregister("nonfinite-context")


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("message", ["ticket lookup failed", ""])
async def test_application_callback_failure_has_plain_trace_message(asynchronous: bool, message: str) -> None:
    class TicketError(TypeError):
        pass

    failure = TicketError(message)
    events: list[Event] = []

    def failing(_request) -> Never:
        raise failure

    async def async_failing(_request) -> Never:
        raise failure

    subscribers.register("application_llm_failure", events.append)
    try:
        with pytest.raises(TicketError) as raised:
            await llm.execute("application_llm_failure", make_request(), async_failing if asynchronous else failing)
        assert raised.value is failure
        await subscribers.flush_async()
        metadata = _llm_event(events, "application_llm_failure", "end").metadata
        assert isinstance(metadata, dict)
        assert metadata["otel.status_code"] == "ERROR"
        assert metadata["otel.status_description"] == message
        assert metadata["error.type"] == "application_error"
        assert metadata["exception.type"] == "TicketError"
    finally:
        subscribers.deregister("application_llm_failure")
