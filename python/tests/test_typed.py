# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for NeMo Relay typed wrappers with explicit Codec protocol."""

import asyncio
import base64
import dataclasses
import inspect
import json
import os
import pickle
from collections.abc import AsyncGenerator, AsyncIterator, Awaitable, Callable
from http import HTTPStatus
from typing import Any, Never, SupportsIndex, cast

import pytest
from pydantic import BaseModel

from nemo_relay import (
    ApplicationExecutionContext,
    Json,
    JsonObject,
    LLMRequest,
    ScopeEvent,
    ToolExecutionContext,
    ToolExecutionInterceptOutcome,
    ToolExecutionResult,
    intercepts,
    subscribers,
    typed,
)
from nemo_relay.typed import BestEffortAnyCodec, Codec, DataclassCodec, JsonPassthrough

# ---------------------------------------------------------------------------
# Test models
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class SearchArgs:
    query: str
    limit: int = 10


@dataclasses.dataclass
class SearchResult:
    items: list[str]
    total: int


@dataclasses.dataclass
class DcArgs:
    x: int
    y: int = 0


@dataclasses.dataclass
class DcResult:
    value: int


@dataclasses.dataclass
class StreamChunk:
    token: str


@dataclasses.dataclass
class StreamResponse:
    chunks: list[str]


@dataclasses.dataclass
class NullableArguments:
    value: str | None


@dataclasses.dataclass
class DefaultedNullableArguments:
    value: str | None = "fallback"


@dataclasses.dataclass
class ConstructorExcludedArguments(DefaultedNullableArguments):
    excluded_null: str | None = dataclasses.field(init=False, default=None)
    excluded_text: str = dataclasses.field(init=False, default="derived")


class StreamSourceWithoutClose(AsyncIterator[StreamChunk]):
    def __init__(self, chunk_count: int | None = 2, *, iteration_error: ValueError | None = None) -> None:
        self.chunk_count = chunk_count
        self.iteration_error = iteration_error
        self.produced_count = 0
        self.iteration_started = asyncio.Event()
        self.iteration_release = asyncio.Event()
        self.iteration_release.set()

    def __aiter__(self) -> "StreamSourceWithoutClose":
        return self

    async def __anext__(self) -> StreamChunk:
        self.iteration_started.set()
        await self.iteration_release.wait()
        await asyncio.sleep(0)
        if self.iteration_error is not None and self.produced_count == 1:
            raise self.iteration_error
        if self.chunk_count is not None and self.produced_count >= self.chunk_count:
            raise StopAsyncIteration
        chunk = StreamChunk(token=str(self.produced_count))
        self.produced_count += 1
        return chunk


class StreamSourceWithClose(StreamSourceWithoutClose):
    def __init__(
        self,
        chunk_count: int | None = 2,
        *,
        iteration_error: ValueError | None = None,
        cleanup_error: ValueError | None = None,
    ) -> None:
        super().__init__(chunk_count, iteration_error=iteration_error)
        self.cleanup_error = cleanup_error
        self.cleanup_calls = 0
        self.closed = False
        self.cleanup_started = asyncio.Event()
        self.cleanup_release = asyncio.Event()
        self.cleanup_release.set()

    async def aclose(self) -> None:
        self.cleanup_calls += 1
        self.cleanup_started.set()
        await self.cleanup_release.wait()
        await asyncio.sleep(0)
        self.closed = True
        if self.cleanup_error is not None:
            raise self.cleanup_error


# Codec instances
search_args_codec = DataclassCodec(SearchArgs)
search_result_codec = DataclassCodec(SearchResult)
dc_args_codec = DataclassCodec(DcArgs)
dc_result_codec = DataclassCodec(DcResult)
stream_chunk_codec = DataclassCodec(StreamChunk)
stream_response_codec = DataclassCodec(StreamResponse)
passthrough = JsonPassthrough()


class PrefixCodec(Codec[str]):
    """Custom codec that wraps a plain string in an envelope dict."""

    def to_json(self, value: str) -> Json:
        return {"text": f"pfx:{value}"}

    def from_json(self, data: Json) -> str:
        text = data["text"]
        assert isinstance(text, str)
        return text.removeprefix("pfx:")


class SumCodec(Codec[int]):
    """Custom codec that stores an int under a 'total' key."""

    def to_json(self, value: int) -> Json:
        return {"total": value}

    def from_json(self, data: Json) -> int:
        total = data["total"]
        assert isinstance(total, int)
        return total


prefix_codec = PrefixCodec()
sum_codec = SumCodec()


@dataclasses.dataclass
class NestedResult:
    """Hold JSON or nested typed values to test dataclass replay fidelity."""

    value: object


class DictReducingValue:
    """Model an opaque value whose pickle reconstructs as a builtin dictionary."""

    def __reduce__(self) -> tuple[object, tuple[dict[str, int]]]:
        """Produce a safe pickle whose reconstructed type differs from the original class."""
        return dict, ({"answer": 42},)


class SearchModel(BaseModel):
    """Provide a Pydantic result for replay tests with and without an allowlist."""

    answer: str


class BrokenValidatedModel:
    @classmethod
    def model_validate(cls, data: Json) -> Never:
        raise ValueError("broken validation")


class FaultyDumpValue:
    def model_dump(self, mode: str | None = None) -> Never:
        raise RuntimeError("broken dump")


class UnpickleableValue:
    def __reduce_ex__(self, protocol: SupportsIndex) -> str | tuple[Any, ...]:
        raise TypeError("cannot pickle")

    def __str__(self) -> str:
        return "unpickleable"


class PickleRceValue:
    def __init__(self, command: str) -> None:
        self.command = command

    def __reduce__(self) -> tuple[object, tuple[str]]:
        return (os.system, (self.command,))


# ---------------------------------------------------------------------------
# Codec unit tests
# ---------------------------------------------------------------------------


class TestJsonPassthrough:
    def test_to_json_identity(self) -> None:
        p = JsonPassthrough()
        obj = {"a": 1}
        assert p.to_json(obj) is obj

    def test_from_json_identity(self) -> None:
        p = JsonPassthrough()
        obj = {"b": 2}
        assert p.from_json(obj) is obj

    def test_primitive_passthrough(self) -> None:
        p = JsonPassthrough()
        assert p.to_json(42) == 42
        assert p.from_json("hello") == "hello"


class TestDataclassCodec:
    def test_to_json(self) -> None:
        result = dc_args_codec.to_json(DcArgs(x=1, y=2))
        assert result == {"x": 1, "y": 2}

    def test_from_json(self) -> None:
        obj = dc_args_codec.from_json({"x": 1, "y": 2})
        assert isinstance(obj, DcArgs)
        assert obj.x == 1

    def test_roundtrip(self) -> None:
        original = DcResult(value=42)
        restored = dc_result_codec.from_json(dc_result_codec.to_json(original))
        assert restored == original

    @pytest.mark.parametrize(
        "argument_type", [NullableArguments, DefaultedNullableArguments, ConstructorExcludedArguments]
    )
    def test_explicit_none_roundtrip(
        self,
        argument_type: type[NullableArguments] | type[DefaultedNullableArguments] | type[ConstructorExcludedArguments],
    ) -> None:
        codec = DataclassCodec(argument_type)
        original = argument_type(value=None)

        encoded = codec.to_json(original)

        assert encoded == {"value": None}
        assert codec.from_json(encoded) == original

    def test_omitted_field_uses_default(self) -> None:
        assert DataclassCodec(DefaultedNullableArguments).from_json({}).value == "fallback"

    def test_omitted_required_field_raises(self) -> None:
        with pytest.raises(TypeError, match="value"):
            DataclassCodec(NullableArguments).from_json({})

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(NullableArguments(None), {"value": None}, id="nested-dataclass"),
            pytest.param(ConstructorExcludedArguments(None), {"value": None}, id="constructor-excluded-dataclass"),
            pytest.param([ConstructorExcludedArguments(None)], [{"value": None}], id="constructor-excluded-list"),
            pytest.param(
                {"nested": ConstructorExcludedArguments(None)},
                {"nested": {"value": None}},
                id="constructor-excluded-dictionary",
            ),
            pytest.param([NullableArguments(None)], [{"value": None}], id="nested-list"),
            pytest.param({"nested": NullableArguments(None)}, {"nested": {"value": None}}, id="nested-dictionary"),
        ],
    )
    def test_nested_dataclass_preserves_none(self, value: object, expected: Json) -> None:
        assert DataclassCodec(NestedResult).to_json(NestedResult(value)) == {"value": expected}


class TestCustomCodec:
    def test_custom_codec(self) -> None:
        class EnvelopeCodec(Codec[int]):
            def to_json(self, value: int) -> Json:
                return {"value": value}

            def from_json(self, data: Json) -> int:
                value = data["value"]
                assert isinstance(value, int)
                return value

        codec = EnvelopeCodec()
        assert codec.to_json(42) == {"value": 42}
        assert codec.from_json({"value": 99}) == 99

    def test_base_codec_methods_raise(self) -> None:
        codec = Codec()
        with pytest.raises(NotImplementedError):
            codec.to_json("value")
        with pytest.raises(NotImplementedError):
            codec.from_json("value")


class TestPydanticCodec:
    def test_direct_roundtrip(self) -> None:
        import pydantic

        class Point(pydantic.BaseModel):
            x: int
            y: int

        codec = typed.PydanticCodec(Point)
        encoded = codec.to_json(Point(x=2, y=3))
        restored = codec.from_json({"x": 5, "y": 8})

        assert encoded == {"x": 2, "y": 3}
        assert restored == Point(x=5, y=8)


class TestTypedHelpers:
    def test_serialize_value_normalizes_nested_collections(self) -> None:
        serialized = typed._serialize_value(
            {"items": [DcArgs(x=3, y=4)], "labels": ["alpha", "beta"]},
        )

        assert serialized == {
            "items": [{"x": 3, "y": 4}],
            "labels": ["alpha", "beta"],
        }


# ---------------------------------------------------------------------------
# tool_execute tests
# ---------------------------------------------------------------------------


class TestTypedToolExecute:
    async def test_forwards_host_execution_context_separately_from_arguments(self) -> None:
        seen = []
        arguments: Json = {"value": 1}
        host_context = cast(ApplicationExecutionContext, {"data": {"audit": {"label": "typed-host-context"}}})

        def execute(arguments: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult(arguments)

        async def observing(context, next_call):
            seen.append(context.execution_context)
            downstream = await next_call(context.args)
            return ToolExecutionInterceptOutcome(downstream.result)

        intercepts.register_tool_execution("typed_execution_context", 1, observing)
        try:
            result = await typed.tool_execute(
                "typed_context",
                arguments,
                execute,
                JsonPassthrough(),
                JsonPassthrough(),
                execution_context=host_context,
            )
            assert result.result == {"value": 1}
            assert seen == [{"data": {"audit": {"label": "typed-host-context"}}}]
        finally:
            assert intercepts.deregister_tool_execution("typed_execution_context")

    @pytest.mark.parametrize(
        "argument_type", [NullableArguments, DefaultedNullableArguments, ConstructorExcludedArguments]
    )
    @pytest.mark.parametrize("value", [None, "control"])
    async def test_nullable_argument_reaches_tool(
        self,
        argument_type: type[NullableArguments] | type[DefaultedNullableArguments] | type[ConstructorExcludedArguments],
        value: str | None,
    ) -> None:
        received_values: list[str | None] = []

        def execute(
            arguments: NullableArguments | DefaultedNullableArguments | ConstructorExcludedArguments,
        ) -> ToolExecutionResult[Json]:
            received_values.append(arguments.value)
            return ToolExecutionResult({"value": arguments.value})

        outcome = await typed.tool_execute(
            "nullable_argument",
            argument_type(value),
            execute,
            args_codec=DataclassCodec(argument_type),
            result_codec=JsonPassthrough(),
        )

        assert received_values == [value]
        assert outcome.result == {"value": value}

    async def test_best_effort_tool_result_envelope_reaches_events(self, subscribed_events) -> None:
        """Expose the normalized result in scope events while preserving opaque annotations."""

        def execute(_args: Json) -> ToolExecutionResult[object]:
            """Return a displayable result with a separate annotation for the event assertion."""
            return ToolExecutionResult("answer", {"source": "test"})

        outcome = await typed.tool_execute(
            "best_effort_tool_result",
            {},
            execute,
            JsonPassthrough(),
            BestEffortAnyCodec(tool_result=True),
        )
        assert outcome.result == "answer"
        assert outcome.annotation == {"source": "test"}
        await subscribers.flush_async()
        event = next(
            event
            for event in subscribed_events
            if isinstance(event, ScopeEvent)
            and event.name == "best_effort_tool_result"
            and event.scope_category == "end"
        )
        assert event.data == {
            "schema": "nemo.relay.tool_result@1",
            "content": "answer",
            "is_error": False,
            "result": "answer",
            "cache": {"replayable": True},
        }
        assert event.category_profile is not None
        assert event.category_profile["tool_result_annotation"] == {"source": "test"}

    @pytest.mark.parametrize(
        ("value", "allowed_types", "replayable"),
        [
            pytest.param("answer", (), True, id="string"),
            pytest.param({"answer": 42}, (), True, id="json"),
            pytest.param({"items": [None, False, 2.5, {"answer": 42}]}, (), True, id="nested-json"),
            pytest.param({1: "first", "1": "second"}, (), False, id="colliding-keys"),
            pytest.param([{"items": {2: "answer"}}], (), False, id="nested-integer-key"),
            pytest.param(("a", "b"), (), False, id="tuple"),
            pytest.param([HTTPStatus.OK], (), False, id="nested-int-enum"),
            pytest.param({"items": [(1, 2)]}, (), False, id="nested-tuple"),
            pytest.param(SearchResult(items=["answer"], total=1), (SearchResult,), True, id="allowed-dataclass"),
            pytest.param(SearchModel(answer="answer"), (SearchModel,), True, id="allowed-pydantic"),
            pytest.param(frozenset({1, 2}), (), True, id="builtin-pickle"),
            pytest.param(SearchResult(items=["answer"], total=1), (), False, id="unlisted-dataclass"),
            pytest.param(SearchModel(answer="answer"), (), False, id="unlisted-pydantic"),
            pytest.param(FaultyDumpValue(), (), False, id="unsupported-pickle"),
            pytest.param({FaultyDumpValue()}, (), False, id="nested-unsupported-pickle"),
            pytest.param(UnpickleableValue(), (), False, id="string-fallback"),
            pytest.param(DictReducingValue(), (), False, id="type-changing-pickle"),
            pytest.param(
                NestedResult(SearchResult(["answer"], 1)), (NestedResult, SearchResult), False, id="nested-dataclass"
            ),
            pytest.param(
                NestedResult([SearchResult(["answer"], 1)]),
                (NestedResult, SearchResult),
                False,
                id="nested-dataclass-list",
            ),
            pytest.param(
                NestedResult({"answer": SearchResult(["answer"], 1)}),
                (NestedResult, SearchResult),
                False,
                id="nested-dataclass-dict",
            ),
            pytest.param(NestedResult({"answer": 42}), (NestedResult,), True, id="dataclass-with-json"),
        ],
    )
    async def test_best_effort_tool_result_replays_with_a_fresh_codec(self, value, allowed_types, replayable) -> None:
        """Mark portable results replayable and restore them with a fresh codec."""
        codec = BestEffortAnyCodec(tool_result=True, allowed_types=allowed_types)
        encoded = cast(JsonObject, codec.to_json(value))
        assert encoded["cache"] == {"replayable": replayable}
        if replayable:
            restored = BestEffortAnyCodec(tool_result=True, allowed_types=allowed_types).from_json(encoded)
            assert restored == value
            assert type(restored) is type(value)

    @pytest.mark.parametrize(
        ("value", "expected_calls"),
        [({1: "first", "1": "second"}, 2), ({"1": "second"}, 1)],
    )
    async def test_tool_cache_only_reuses_lossless_json(self, value: object, expected_calls: int) -> None:
        calls = 0
        cached: Json = None

        def lookup(_args: Json) -> ToolExecutionResult[object]:
            nonlocal calls
            calls += 1
            return ToolExecutionResult(value)

        async def cache(
            context: ToolExecutionContext,
            next_call: Callable[[Json], Awaitable[ToolExecutionResult[Json]]],
        ) -> ToolExecutionInterceptOutcome:
            nonlocal cached
            if cached is not None:
                return ToolExecutionInterceptOutcome(cached)
            downstream = await next_call(context.args)
            result = cast(JsonObject, downstream.result)
            if cast(JsonObject, result["cache"])["replayable"] is True:
                cached = result
            return ToolExecutionInterceptOutcome(result)

        intercepts.register_tool_execution("typed_replay", 1, cache)
        try:
            for _ in range(2):
                result = await typed.tool_execute(
                    "lookup", None, lookup, JsonPassthrough(), BestEffortAnyCodec(tool_result=True)
                )
                assert result.result == {"1": "second"}
        finally:
            intercepts.deregister_tool_execution("typed_replay")
        assert calls == expected_calls

    async def test_dataclass_roundtrip(self) -> None:
        async def search(args: SearchArgs) -> ToolExecutionResult[SearchResult]:
            return ToolExecutionResult(SearchResult(items=[args.query], total=1), {"provider": "typed"})

        result = await typed.tool_execute(
            "search",
            SearchArgs(query="hello", limit=5),
            search,
            search_args_codec,
            search_result_codec,
        )
        assert isinstance(result.result, SearchResult)
        assert result.result.items == ["hello"]
        assert result.result.total == 1
        assert result.annotation == {"provider": "typed"}

    async def test_annotation_passes_through_json_intercepts_unchanged(self) -> None:
        seen_annotations = []

        async def intercept(
            context: ToolExecutionContext,
            next_call: Callable[[Json], Awaitable[ToolExecutionResult[Json]]],
        ) -> ToolExecutionInterceptOutcome:
            downstream = await next_call(context.args)
            seen_annotations.append(downstream.annotation)
            return ToolExecutionInterceptOutcome(
                downstream.result,
                annotation=downstream.annotation,
            )

        async def search(args: SearchArgs) -> ToolExecutionResult[SearchResult]:
            return ToolExecutionResult(
                SearchResult(items=[args.query], total=1),
                {"provider": "typed-intercept"},
            )

        intercepts.register_tool_execution("typed_annotation", 1, intercept)
        try:
            result = await typed.tool_execute(
                "typed_annotation_tool",
                SearchArgs(query="hello"),
                search,
                search_args_codec,
                search_result_codec,
            )
        finally:
            intercepts.deregister_tool_execution("typed_annotation")

        assert result.result == SearchResult(items=["hello"], total=1)
        assert result.annotation == {"provider": "typed-intercept"}
        assert seen_annotations == [{"provider": "typed-intercept"}]

    async def test_rejects_legacy_raw_results(self) -> None:
        def sync_legacy(_args: SearchArgs) -> SearchResult:
            return SearchResult(items=[], total=0)

        async def async_legacy(_args: SearchArgs) -> SearchResult:
            return SearchResult(items=[], total=0)

        for producer in (sync_legacy, async_legacy):
            with pytest.raises(TypeError, match="typed tool callback must return ToolExecutionResult"):
                await typed.tool_execute(
                    "typed_legacy_result",
                    SearchArgs(query="hello"),
                    cast(Callable[[SearchArgs], ToolExecutionResult[SearchResult]], producer),
                    search_args_codec,
                    search_result_codec,
                )

    async def test_tool_call_id_reaches_managed_lifecycle(self, subscribed_events) -> None:
        result = await typed.tool_execute(
            "typed_tool_call_id",
            SearchArgs(query="hello"),
            lambda args: ToolExecutionResult(SearchResult(items=[args.query], total=1)),
            search_args_codec,
            search_result_codec,
            tool_call_id="typed-call-123",
        )
        assert result.result == SearchResult(items=["hello"], total=1)

        await subscribers.flush_async()
        lifecycle = [
            event for event in subscribed_events if isinstance(event, ScopeEvent) and event.name == "typed_tool_call_id"
        ]
        assert [event.scope_category for event in lifecycle] == ["start", "end"]
        assert all(
            event.category_profile is not None and event.category_profile.get("tool_call_id") == "typed-call-123"
            for event in lifecycle
        )

    async def test_dataclass_add(self) -> None:
        async def add(args: DcArgs) -> ToolExecutionResult[DcResult]:
            return ToolExecutionResult(DcResult(value=args.x + args.y))

        result = await typed.tool_execute(
            "add",
            DcArgs(x=3, y=7),
            add,
            dc_args_codec,
            dc_result_codec,
        )
        assert isinstance(result.result, DcResult)
        assert result.result.value == 10

    async def test_passthrough(self) -> None:
        """With JsonPassthrough codecs, dicts pass through unchanged."""

        async def echo(args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult({"echoed": args})

        args: Json = {"key": "value"}
        result = await typed.tool_execute(
            "echo",
            args,
            echo,
            passthrough,
            passthrough,
        )
        assert result.result == {"echoed": {"key": "value"}}

    async def test_sync_func(self) -> None:
        def double(args: SearchArgs) -> ToolExecutionResult[SearchResult]:
            return ToolExecutionResult(SearchResult(items=[args.query, args.query], total=2))

        result = await typed.tool_execute(
            "sync_search",
            SearchArgs(query="hi"),
            double,
            search_args_codec,
            search_result_codec,
        )
        assert isinstance(result.result, SearchResult)
        assert result.result.total == 2

    async def test_intercepts_see_json(self) -> None:
        """Request intercepts operate on JSON dicts, not typed objects."""
        seen_args = []

        def intercept_fn(_name: str, args: Json) -> Json:
            assert isinstance(args, dict)
            seen_args.append(args)
            args["limit"] = 99
            return args

        intercepts.register_tool_request("typed_req_int", 1, False, intercept_fn)

        async def search(args: SearchArgs) -> ToolExecutionResult[SearchResult]:
            assert args.limit == 99
            return ToolExecutionResult(SearchResult(items=[], total=0))

        result = await typed.tool_execute(
            "intercepted_search",
            SearchArgs(query="test", limit=5),
            search,
            search_args_codec,
            search_result_codec,
        )
        assert isinstance(result.result, SearchResult)
        assert len(seen_args) == 1
        assert isinstance(seen_args[0], dict)

        intercepts.deregister_tool_request("typed_req_int")

    async def test_mixed_codecs(self) -> None:
        """Use different codec types for args and result."""

        async def convert(args: SearchArgs) -> ToolExecutionResult[DcResult]:
            return ToolExecutionResult(DcResult(value=len(args.query)))

        result = await typed.tool_execute(
            "mixed",
            SearchArgs(query="hello"),
            convert,
            search_args_codec,
            dc_result_codec,
        )
        assert isinstance(result.result, DcResult)
        assert result.result.value == 5


# ---------------------------------------------------------------------------
# llm_execute tests
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class LLMResponse:
    text: str
    tokens: int


@dataclasses.dataclass
class DcLLMResponse:
    content: str


llm_response_codec = DataclassCodec(LLMResponse)
dc_llm_response_codec = DataclassCodec(DcLLMResponse)


def make_request():
    return LLMRequest({}, {"messages": [], "model": "test-model"})


class TestTypedLlmExecute:
    async def test_dataclass_response(self) -> None:
        async def call_llm(request) -> LLMResponse:
            return LLMResponse(text="hello", tokens=5)

        result = await typed.llm_execute(
            "gpt-4",
            make_request(),
            call_llm,
            llm_response_codec,
        )
        assert isinstance(result, LLMResponse)
        assert result.text == "hello"
        assert result.tokens == 5

    async def test_alternate_dataclass_response(self) -> None:
        async def call_llm(request) -> DcLLMResponse:
            return DcLLMResponse(content="world")

        result = await typed.llm_execute(
            "model",
            make_request(),
            call_llm,
            dc_llm_response_codec,
        )
        assert isinstance(result, DcLLMResponse)
        assert result.content == "world"

    async def test_passthrough(self) -> None:
        """With JsonPassthrough codec, dicts pass through."""

        async def call_llm(request) -> dict:
            return {"response": "ok"}

        result = await typed.llm_execute(
            "model",
            make_request(),
            call_llm,
            passthrough,
        )
        assert result == {"response": "ok"}

    async def test_sync_func(self) -> None:
        def call_llm(request) -> LLMResponse:
            return LLMResponse(text="sync", tokens=1)

        result = await typed.llm_execute(
            "sync_model",
            make_request(),
            call_llm,
            llm_response_codec,
        )
        assert isinstance(result, LLMResponse)
        assert result.text == "sync"

    async def test_with_model_name(self) -> None:
        async def call_llm(request) -> LLMResponse:
            return LLMResponse(text="named", tokens=2)

        result = await typed.llm_execute(
            "provider",
            make_request(),
            call_llm,
            llm_response_codec,
            model_name="gpt-4-turbo",
        )
        assert isinstance(result, LLMResponse)


# ---------------------------------------------------------------------------
# llm_stream_execute tests
# ---------------------------------------------------------------------------


class TestTypedLlmStreamExecute:
    async def test_early_close_releases_source_through_native_stream(self) -> None:
        source = StreamSourceWithClose(chunk_count=None)
        stream = await typed.llm_stream_execute(
            "source_cleanup",
            make_request(),
            lambda request: source,
            lambda chunk: None,
            lambda: {},
            stream_chunk_codec,
            passthrough,
        )
        try:
            assert await asyncio.wait_for(anext(stream), 5) == {"token": "0"}
            await asyncio.wait_for(stream.aclose(), 5)
            assert source.closed
            assert source.cleanup_calls == 1
        finally:
            await asyncio.wait_for(stream.aclose(), 5)

    async def test_stream_passthrough(self) -> None:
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
        stream = await typed.llm_stream_execute(
            "stream_model",
            request,
            stream_func,
            collector,
            finalizer,
            passthrough,
            passthrough,
        )
        chunks = []
        async for chunk in stream:
            chunks.append(chunk)

        assert len(chunks) >= 2
        assert len(collected) == len(chunks)

    @pytest.mark.parametrize("async_callbacks", [False, True])
    async def test_stream_dataclass_codec(self, async_callbacks: bool) -> None:
        """Streaming with DataclassCodec produces typed dataclass instances."""

        def stream_func(request):
            async def gen():
                yield StreamChunk(token="hello")
                yield StreamChunk(token="world")

            return gen()

        collected: list[StreamChunk] = []

        def collector(chunk) -> None:
            collected.append(chunk)

        def finalizer():
            return StreamResponse(chunks=[c.token for c in collected])

        async def async_collector(chunk):
            await asyncio.sleep(0)
            collector(chunk)

        async def async_finalizer():
            await asyncio.sleep(0)
            return finalizer()

        request = make_request()
        stream = await typed.llm_stream_execute(
            "dc_stream",
            request,
            stream_func,
            async_collector if async_callbacks else collector,
            async_finalizer if async_callbacks else finalizer,
            stream_chunk_codec,
            stream_response_codec,
        )
        chunks = []
        async for chunk in stream:
            chunks.append(chunk)

        assert len(chunks) >= 2
        assert len(collected) == len(chunks)
        # Collector must receive typed StreamChunk instances, not raw dicts
        for c in collected:
            assert isinstance(c, StreamChunk)
            assert isinstance(c.token, str)
        assert collected[0].token == "hello"
        assert collected[1].token == "world"

    async def test_stream_custom_codec(self) -> None:
        """Streaming with a custom Codec subclass encodes/decodes correctly."""

        def stream_func(request):
            async def gen():
                yield "alpha"
                yield "beta"

            return gen()

        collected: list[str] = []

        def collector(chunk) -> None:
            collected.append(chunk)

        def finalizer():
            return len(collected)

        request = make_request()
        stream = await typed.llm_stream_execute(
            "custom_stream",
            request,
            stream_func,
            collector,
            finalizer,
            prefix_codec,
            sum_codec,
        )
        chunks = []
        async for chunk in stream:
            chunks.append(chunk)

        assert len(chunks) >= 2
        assert len(collected) == len(chunks)
        # Verify the custom codec round-tripped: collector gets decoded strings
        assert collected[0] == "alpha"
        assert collected[1] == "beta"

    async def test_stream_wrapper_closures_are_executed(self, monkeypatch) -> None:
        collected: list[StreamChunk] = []

        async def fake_stream_execute(name, request, func, collector, finalizer, **kwargs):
            json_chunks = []
            async for chunk in func(request):
                json_chunks.append(chunk)
                result = collector(chunk)
                if inspect.isawaitable(result):
                    await result
            response = finalizer()
            if inspect.isawaitable(response):
                response = await response
            return {"chunks": json_chunks, "final": response, "kwargs": kwargs}

        async def stream_func(request):
            yield StreamChunk(token="hello")
            yield StreamChunk(token="world")

        def collector(chunk) -> None:
            collected.append(chunk)

        def finalizer():
            return StreamResponse(chunks=[chunk.token for chunk in collected])

        monkeypatch.setattr(typed.llm, "stream_execute", fake_stream_execute)

        result = cast(
            JsonObject,
            await typed.llm_stream_execute(
                "wrapped_stream",
                make_request(),
                stream_func,
                collector,
                finalizer,
                stream_chunk_codec,
                stream_response_codec,
            ),
        )

        assert result["chunks"] == [{"token": "hello"}, {"token": "world"}]
        assert result["final"] == {"chunks": ["hello", "world"]}
        assert [chunk.token for chunk in collected] == ["hello", "world"]


class TestTypedStreamLifecycle:
    @pytest.fixture(autouse=True)
    def isolate_native_executor(self, monkeypatch: pytest.MonkeyPatch) -> None:
        async def return_forwarding_iterator(name, request, source_factory, collector, finalizer, **options):
            return source_factory(request)

        monkeypatch.setattr(typed.llm, "stream_execute", return_forwarding_iterator)

    async def _create_stream(
        self,
        source: AsyncIterator[StreamChunk],
        chunk_codec: Codec[StreamChunk] = stream_chunk_codec,
    ) -> AsyncGenerator[Json, None]:
        return cast(
            AsyncGenerator[Json, None],
            await typed.llm_stream_execute(
                "source_lifecycle",
                make_request(),
                lambda request: source,
                lambda chunk: None,
                lambda: {},
                chunk_codec,
                passthrough,
            ),
        )

    @pytest.mark.parametrize("source_type", [StreamSourceWithoutClose, StreamSourceWithClose])
    async def test_natural_exhaustion_preserves_chunks(self, source_type) -> None:
        source = source_type()
        stream = await self._create_stream(source)

        assert [chunk async for chunk in stream] == [{"token": "0"}, {"token": "1"}]
        if isinstance(source, StreamSourceWithClose):
            assert source.closed
            assert source.cleanup_calls == 1

    async def test_early_close_awaits_cleanup_and_repeated_close_is_safe(self) -> None:
        source = StreamSourceWithClose(chunk_count=None)
        stream = await self._create_stream(source)
        assert await anext(stream) == {"token": "0"}
        source.cleanup_release.clear()
        closing_task = asyncio.create_task(stream.aclose())
        try:
            await asyncio.wait_for(source.cleanup_started.wait(), 5)
            assert not closing_task.done()
            assert not source.closed
        finally:
            source.cleanup_release.set()
            await asyncio.wait_for(closing_task, 5)

        assert source.closed
        await stream.aclose()
        assert source.cleanup_calls == 1

    @pytest.mark.parametrize("failure", ["iteration", "encoding", "cleanup"])
    async def test_failure_attempts_cleanup_and_propagates(self, failure: str) -> None:
        message = f"{failure} failed"
        source = StreamSourceWithClose(
            iteration_error=ValueError(message) if failure == "iteration" else None,
            cleanup_error=ValueError(message) if failure == "cleanup" else None,
        )

        class FailingChunkCodec(Codec[StreamChunk]):
            def to_json(self, value: StreamChunk) -> Json:
                raise ValueError(message)

        stream = await self._create_stream(source, FailingChunkCodec() if failure == "encoding" else stream_chunk_codec)
        with pytest.raises(ValueError, match=message):
            async for _chunk in stream:
                pass

        assert source.closed
        assert source.cleanup_calls == 1

    async def test_cancelled_iteration_awaits_source_cleanup(self) -> None:
        source = StreamSourceWithClose(chunk_count=None)
        stream = await self._create_stream(source)
        assert await anext(stream) == {"token": "0"}
        source.iteration_started.clear()
        source.iteration_release.clear()
        pending_chunk = asyncio.create_task(anext(stream))
        try:
            await asyncio.wait_for(source.iteration_started.wait(), 5)
            pending_chunk.cancel()
            with pytest.raises(asyncio.CancelledError):
                await pending_chunk
            assert source.closed
            assert source.cleanup_calls == 1
        finally:
            pending_chunk.cancel()
            source.iteration_release.set()
            await asyncio.gather(pending_chunk, return_exceptions=True)
            await stream.aclose()


# ---------------------------------------------------------------------------
# Additional sync-function tests with custom codecs
# ---------------------------------------------------------------------------


class TestTypedToolExecuteCustomCodec:
    async def test_sync_func_custom_codec(self) -> None:
        """Sync tool function with a fully custom Codec subclass."""

        def repeat(value: str) -> ToolExecutionResult[int]:
            return ToolExecutionResult(len(value))

        result = await typed.tool_execute(
            "repeat_tool",
            "hello",
            repeat,
            prefix_codec,
            sum_codec,
        )
        assert isinstance(result.result, int)
        assert result.result == 5


class TestTypedLlmExecuteCustomCodec:
    async def test_sync_func_custom_codec(self) -> None:
        """Sync LLM function with a fully custom Codec subclass."""

        def call_llm(request) -> int:
            return 42

        result = await typed.llm_execute(
            "custom_llm",
            make_request(),
            call_llm,
            sum_codec,
        )
        assert isinstance(result, int)
        assert result == 42


# ---------------------------------------------------------------------------
# BestEffortAnyCodec tests
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class BEPoint:
    x: int
    y: int


class ToListValue:
    def __init__(self, value: object) -> None:
        self.value = value

    def tolist(self) -> object:
        return self.value


class EqualToListValue(ToListValue):
    def __eq__(self, other: object) -> bool:
        return self.value == other


class OpaqueValue:
    def __str__(self) -> str:
        return "opaque"


class RaisingToListValue:
    def tolist(self) -> Never:
        raise RuntimeError("broken tolist")

    def __str__(self) -> str:
        return "raising-tolist"


class CircularToListValue:
    def tolist(self) -> object:
        return self


class RaisingStrValue:
    def __str__(self) -> Never:
        raise RuntimeError("broken str")


@dataclasses.dataclass
class RaisingStrDataclass:
    value: object

    def __str__(self) -> Never:
        raise RuntimeError("broken str")


class TestBestEffortAnyCodec:
    """Tests for BestEffortAnyCodec round-trip and from_json edge cases."""

    def setup_method(self) -> None:
        self.codec = BestEffortAnyCodec()

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(DefaultedNullableArguments(None), {}, id="nullable-field"),
            pytest.param(
                ConstructorExcludedArguments(None),
                {"excluded_text": "derived"},
                id="constructor-excluded-fields",
            ),
            pytest.param(NestedResult(NullableArguments(None)), {"value": {}}, id="nested-nullable-field"),
        ],
    )
    def test_dataclass_none_omission_is_unchanged(self, value: object, expected: Json) -> None:
        encoded = cast(JsonObject, self.codec.to_json(value))
        assert encoded["data"] == expected

    def test_omitted_dataclass_field_still_uses_default(self) -> None:
        codec = BestEffortAnyCodec(allowed_types=[DefaultedNullableArguments])

        restored = codec.from_json(codec.to_json(DefaultedNullableArguments(None)))

        assert restored == DefaultedNullableArguments("fallback")

    @pytest.mark.parametrize(
        ("value", "expected"),
        [
            pytest.param(NestedResult(ToListValue([1, 2])), {"value": [1, 2]}, id="tolist-list"),
            pytest.param(NestedResult(ToListValue(True)), {"value": True}, id="tolist-scalar"),
            pytest.param(NestedResult({"b", "a"}), {"value": ["a", "b"]}, id="set"),
            pytest.param(NestedResult(frozenset({"b", "a"})), {"value": ["a", "b"]}, id="frozenset"),
            pytest.param(NestedResult(OpaqueValue()), {"value": "opaque"}, id="object"),
            pytest.param(
                NestedResult({"items": [ToListValue([1, 2]), OpaqueValue()]}),
                {"value": {"items": [[1, 2], "opaque"]}},
                id="nested",
            ),
        ],
    )
    def test_dataclass_non_json_leaves_are_coerced(self, value: object, expected: Json) -> None:
        encoded = cast(JsonObject, self.codec.to_json(value))

        json.dumps(encoded)
        assert encoded == {
            "__nv_dataclass__": f"{NestedResult.__module__}.{NestedResult.__qualname__}",
            "data": expected,
        }

    def test_dataclass_json_fast_path_preserves_tuple(self) -> None:
        encoded = cast(JsonObject, self.codec.to_json(NestedResult((0, 1))))

        assert encoded["data"] == {"value": (0, 1)}
        assert isinstance(cast(JsonObject, encoded["data"])["value"], tuple)

    def test_dataclass_raising_tolist_uses_string(self) -> None:
        encoded = cast(JsonObject, self.codec.to_json(NestedResult(RaisingToListValue())))

        json.dumps(encoded)
        assert encoded["data"] == {"value": "raising-tolist"}

    def test_dataclass_failed_leaf_coercion_uses_tagged_string(self) -> None:
        encoded = cast(JsonObject, self.codec.to_json(NestedResult(CircularToListValue())))

        assert encoded["__nv_fallback_str__"] == f"{NestedResult.__module__}.{NestedResult.__qualname__}"
        json.dumps(encoded)

    def test_dataclass_raising_leaf_str_uses_type_name(self) -> None:
        encoded = cast(JsonObject, self.codec.to_json(NestedResult(RaisingStrValue())))

        assert encoded == {
            "__nv_dataclass__": f"{NestedResult.__module__}.{NestedResult.__qualname__}",
            "data": {"value": "<RaisingStrValue>"},
        }
        json.dumps(encoded)

    def test_dataclass_failed_normalization_and_str_uses_type_name(self) -> None:
        encoded = cast(JsonObject, self.codec.to_json(RaisingStrDataclass(CircularToListValue())))

        assert encoded == {
            "__nv_fallback_str__": f"{RaisingStrDataclass.__module__}.{RaisingStrDataclass.__qualname__}",
            "data": "<RaisingStrDataclass>",
        }

    @pytest.mark.parametrize("value", [pytest.param([], id="list"), pytest.param({}, id="dict")])
    def test_dataclass_cyclic_container_uses_tagged_string(self, value: list[object] | dict[str, object]) -> None:
        if isinstance(value, list):
            value.append(value)
        else:
            value["self"] = value
        result = NestedResult(value)
        tag = f"{NestedResult.__module__}.{NestedResult.__qualname__}"

        encoded = cast(JsonObject, self.codec.to_json(result))

        assert encoded["__nv_fallback_str__"] == tag
        assert isinstance(encoded["data"], str)

        tool_result = cast(JsonObject, BestEffortAnyCodec(tool_result=True).to_json(result))
        tool_encoded = cast(JsonObject, tool_result["result"])
        assert tool_encoded["__nv_fallback_str__"] == tag
        assert isinstance(tool_encoded["data"], str)
        assert tool_result["cache"] == {"replayable": False}

    def test_dataclass_mixed_type_set_is_coerced_to_list(self) -> None:
        encoded = cast(JsonObject, self.codec.to_json(NestedResult({1, "a"})))

        data = cast(JsonObject, encoded["data"])
        assert isinstance(data["value"], list)
        assert sorted(data["value"], key=str) == [1, "a"]

    def test_tool_result_with_coerced_dataclass_is_json_and_not_replayable(self) -> None:
        codec = BestEffortAnyCodec(tool_result=True)

        encoded = cast(JsonObject, codec.to_json(NestedResult(ToListValue(True))))

        json.dumps(encoded)
        assert cast(JsonObject, encoded["result"])["data"] == {"value": True}
        assert cast(JsonObject, encoded["cache"])["replayable"] is False

    def test_allowed_coerced_dataclass_is_not_replayable_when_values_compare_equal(self) -> None:
        codec = BestEffortAnyCodec(tool_result=True, allowed_types=[NestedResult])

        encoded = cast(JsonObject, codec.to_json(NestedResult(EqualToListValue(3))))

        assert cast(JsonObject, encoded["result"])["data"] == {"value": 3}
        assert cast(JsonObject, encoded["cache"])["replayable"] is False

    # -- Round-trip: JSON-native types --

    def test_roundtrip_int(self) -> None:
        assert self.codec.from_json(self.codec.to_json(42)) == 42

    def test_roundtrip_zero(self) -> None:
        assert self.codec.from_json(self.codec.to_json(0)) == 0

    def test_roundtrip_float(self) -> None:
        assert self.codec.from_json(self.codec.to_json(3.14)) == 3.14

    def test_roundtrip_string(self) -> None:
        assert self.codec.from_json(self.codec.to_json("hello")) == "hello"

    def test_roundtrip_empty_string(self) -> None:
        assert self.codec.from_json(self.codec.to_json("")) == ""

    def test_roundtrip_string_containing_data(self) -> None:
        """String containing 'data' should not trigger tag dispatch."""
        assert self.codec.from_json(self.codec.to_json("some data here")) == "some data here"

    def test_roundtrip_bool_true(self) -> None:
        assert self.codec.from_json(self.codec.to_json(True)) is True

    def test_roundtrip_bool_false(self) -> None:
        assert self.codec.from_json(self.codec.to_json(False)) is False

    def test_roundtrip_none(self) -> None:
        assert self.codec.from_json(self.codec.to_json(None)) is None

    def test_roundtrip_list(self) -> None:
        assert self.codec.from_json(self.codec.to_json([1, 2, 3])) == [1, 2, 3]

    def test_roundtrip_empty_list(self) -> None:
        assert self.codec.from_json(self.codec.to_json([])) == []

    def test_roundtrip_dict(self) -> None:
        assert self.codec.from_json(self.codec.to_json({"a": 1})) == {"a": 1}

    def test_roundtrip_empty_dict(self) -> None:
        assert self.codec.from_json(self.codec.to_json({})) == {}

    def test_roundtrip_nested(self) -> None:
        val = {"items": [1, "two", None, {"nested": True}]}
        assert self.codec.from_json(self.codec.to_json(val)) == val

    @pytest.mark.parametrize(
        ("value", "content"),
        [
            ("answer", "answer"),
            ("", ""),
            (
                ["answer", {"type": "text", "text": "42"}],
                [{"type": "text", "text": "answer"}, {"type": "text", "text": "42"}],
            ),
            ({"answer": 42, "status": "error"}, None),
            ([1, 2], None),
            (42, None),
            (None, None),
        ],
    )
    def test_tool_result_projection_and_legacy_decoding(self, value, content) -> None:
        codec = BestEffortAnyCodec(tool_result=True)
        encoded = cast(JsonObject, codec.to_json(value))
        assert encoded["schema"] == "nemo.relay.tool_result@1"
        assert encoded["content"] == content
        assert encoded["is_error"] is False
        assert encoded["result"] == value
        # Either codec configuration accepts both legacy and enveloped input.
        assert self.codec.from_json(encoded) == value
        assert codec.from_json(encoded) == value
        assert codec.from_json(self.codec.to_json(value)) == value

    def test_tool_result_keeps_explicit_content_and_failure_status(self) -> None:
        envelope = {
            "schema": "nemo.relay.tool_result@1",
            "content": "handled failure",
            "is_error": True,
            "result": {"native": "failure payload"},
        }
        codec = BestEffortAnyCodec(tool_result=True)
        assert codec.to_json(envelope) == envelope
        assert codec.from_json(envelope) == envelope["result"]

    @pytest.mark.parametrize("allowed", [False, True])
    def test_tool_result_preserves_type_allowlist(self, allowed: bool) -> None:
        point = BEPoint(1, 2)
        encoded = cast(JsonObject, BestEffortAnyCodec(tool_result=True).to_json(point))
        assert encoded["content"] is None
        codec = BestEffortAnyCodec(allowed_types=[BEPoint] if allowed else [])
        restored = codec.from_json(encoded)
        assert restored == (point if allowed else encoded["result"])

    def test_tool_result_does_not_authorize_python_imports(self, tmp_path, monkeypatch: pytest.MonkeyPatch) -> None:
        marker = tmp_path / "import-marker"
        module = tmp_path / "untrusted_tool_result.py"
        module.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\nclass Payload: pass\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        payload = {"__nv_pydantic__": "untrusted_tool_result.Payload", "data": {}}
        envelope = {
            "schema": "nemo.relay.tool_result@1",
            "content": "answer",
            "is_error": False,
            "result": payload,
        }
        assert self.codec.from_json(envelope) is payload
        assert not marker.exists()

    @pytest.mark.parametrize(
        "change",
        [
            {"schema": "nemo.relay.tool_result@2"},
            {"content": 42},
            {"is_error": "true"},
        ],
    )
    def test_unrecognized_tool_result_envelopes_remain_json(self, change) -> None:
        envelope = {"schema": "nemo.relay.tool_result@1", "content": "answer", "is_error": False, "result": 42}
        envelope.update(change)
        assert self.codec.from_json(envelope) is envelope

    @pytest.mark.parametrize("missing", ["content", "is_error", "result"])
    def test_incomplete_tool_result_envelopes_remain_json(self, missing) -> None:
        envelope = {"schema": "nemo.relay.tool_result@1", "content": "answer", "is_error": False, "result": 42}
        del envelope[missing]
        assert self.codec.from_json(envelope) is envelope

    # -- Round-trip: dataclass --

    def test_roundtrip_dataclass(self) -> None:
        pt = BEPoint(x=1, y=2)
        encoded = self.codec.to_json(pt)
        assert isinstance(encoded, dict)
        assert "__nv_dataclass__" in encoded
        restored = BestEffortAnyCodec(allowed_types=[BEPoint]).from_json(encoded)
        assert isinstance(restored, BEPoint)
        assert restored == pt

    def test_roundtrip_function_local_dataclass(self) -> None:
        @dataclasses.dataclass
        class LocalPoint:
            x: int
            y: int

        pt = LocalPoint(x=7, y=8)
        encoded = self.codec.to_json(pt)
        assert isinstance(encoded, dict)
        assert "__nv_dataclass__" in encoded
        restored = BestEffortAnyCodec(allowed_types=[LocalPoint]).from_json(encoded)
        assert isinstance(restored, LocalPoint)
        assert restored == pt

    # -- Round-trip: pydantic (if available) --

    def test_roundtrip_pydantic(self) -> None:
        import pydantic

        class PydPoint(pydantic.BaseModel):
            x: int
            y: int

        pt = PydPoint(x=3, y=4)
        encoded = self.codec.to_json(pt)
        assert isinstance(encoded, dict)
        assert "__nv_pydantic__" in encoded
        assert encoded["data"] == {"x": 3, "y": 4}
        restored = BestEffortAnyCodec(allowed_types=[PydPoint]).from_json(encoded)
        assert isinstance(restored, PydPoint)
        assert restored.x == 3
        assert restored.y == 4

    # -- Round-trip: pickle fallback (BestEffortAnyCodec uses pickle
    #    internally for non-JSON-serializable types; this tests that
    #    existing code path) --

    def test_roundtrip_frozenset(self) -> None:
        """Non-JSON-serializable objects use the pickle fallback path."""
        val = frozenset([1, 2, 3])
        encoded = self.codec.to_json(val)
        assert isinstance(encoded, dict)
        assert "__nv_pickle__" in encoded
        restored = self.codec.from_json(encoded)
        assert restored == val

    def test_faulty_model_dump_falls_back_to_pickle(self) -> None:
        encoded = self.codec.to_json(FaultyDumpValue())
        assert "__nv_pickle__" in cast(JsonObject, encoded)

    def test_unpickleable_value_falls_back_to_string(self) -> None:
        encoded = cast(JsonObject, self.codec.to_json(UnpickleableValue()))
        assert cast(str, encoded["__nv_fallback_str__"]).endswith(".UnpickleableValue")
        assert cast(str, encoded["data"]) == "unpickleable"

    # -- from_json: non-dict inputs (the original bug) --

    @pytest.mark.parametrize(
        "value",
        [42, 0, -1, 3.14, "hello", "data", "", [1, 2], [], [1, "data", 3]],
        ids=[
            "int",
            "zero",
            "negative",
            "float",
            "string",
            "string_data",
            "empty_string",
            "list",
            "empty_list",
            "list_with_data",
        ],
    )
    def test_from_json_non_dict_passthrough(self, value) -> None:
        """from_json must return non-dict values unchanged without raising."""
        assert self.codec.from_json(value) == value

    @pytest.mark.parametrize("value", [None, True, False])
    def test_from_json_singleton_passthrough(self, value) -> None:
        """from_json must return singletons by identity."""
        assert self.codec.from_json(value) is value

    # -- from_json: untagged dicts pass through --

    def test_from_json_untagged_dict(self) -> None:
        val = {"key": "value", "data": 123}
        assert self.codec.from_json(val) == val

    def test_from_json_empty_dict(self) -> None:
        assert self.codec.from_json({}) == {}

    @pytest.mark.parametrize("tag", ["__nv_dataclass__", "__nv_pydantic__"])
    @pytest.mark.parametrize("runtime_token", [None, "unregistered.Type:123", 123])
    def test_unregistered_tags_do_not_import(
        self, tag: str, runtime_token: object, tmp_path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        marker = tmp_path / "import-marker"
        module = tmp_path / "untrusted_codec_module.py"
        module.write_text(f"from pathlib import Path\nPath({str(marker)!r}).touch()\nclass Payload: pass\n")
        monkeypatch.syspath_prepend(str(tmp_path))
        data = {tag: "untrusted_codec_module.Payload", "__nv_runtime_type__": runtime_token, "data": {}}

        assert self.codec.from_json(data) is data
        assert not marker.exists()

    @pytest.mark.parametrize("tag", ["__nv_dataclass__", "__nv_pydantic__"])
    def test_unregistered_importable_types_do_not_construct(self, tag: str, monkeypatch: pytest.MonkeyPatch) -> None:
        def fail(*args, **kwargs):
            pytest.fail("unregistered type must not be reconstructed")

        cls = BEPoint if tag == "__nv_dataclass__" else BrokenValidatedModel
        monkeypatch.setattr(cls, "__init__" if tag == "__nv_dataclass__" else "model_validate", fail)
        data = {tag: f"{cls.__module__}.{cls.__qualname__}", "data": {"x": 1, "y": 2}}

        assert self.codec.from_json(data) is data

    @pytest.mark.parametrize("tag", ["__nv_dataclass__", "__nv_pydantic__"])
    def test_encoding_does_not_authorize_reconstruction(self, tag: str, monkeypatch: pytest.MonkeyPatch) -> None:
        import pydantic

        class Model(pydantic.BaseModel):
            value: str

        cls = BEPoint if tag == "__nv_dataclass__" else Model
        value = BEPoint(1, 2) if tag == "__nv_dataclass__" else Model(value="original")
        encoder = BestEffortAnyCodec(allowed_types=[cls])
        encoded = cast(JsonObject, encoder.to_json(value))
        # Simulate a copied token emitted by an older version of the codec.
        encoded["__nv_runtime_type__"] = f"{cls.__module__}.{cls.__qualname__}:{id(cls)}"
        encoded["data"] = {"x": 9, "y": 8} if tag == "__nv_dataclass__" else {"value": "modified"}

        def fail(*args, **kwargs):
            pytest.fail("encoding must not authorize constructors or validators")

        monkeypatch.setattr(cls, "__init__" if tag == "__nv_dataclass__" else "model_validate", fail)
        for codec in (self.codec, BestEffortAnyCodec(), BestEffortAnyCodec(allowed_types=[SearchArgs])):
            assert codec.from_json(encoded) is encoded

    def test_default_same_codec_roundtrip_remains_json(self) -> None:
        encoded = self.codec.to_json(BEPoint(1, 2))
        assert self.codec.from_json(encoded) is encoded

    def test_allowlist_is_copied_and_does_not_allow_subclasses(self) -> None:
        @dataclasses.dataclass
        class ChildPoint(BEPoint):
            pass

        allowed = [BEPoint]
        codec = BestEffortAnyCodec(allowed_types=allowed)
        allowed.append(ChildPoint)
        encoded = self.codec.to_json(ChildPoint(1, 2))
        assert codec.from_json(encoded) is encoded
        assert codec.from_json(self.codec.to_json(BEPoint(1, 2))) == BEPoint(1, 2)

    def test_runtime_token_cannot_override_tag_allowlist(self) -> None:
        encoded = cast(JsonObject, self.codec.to_json(BEPoint(1, 2)))
        encoded["__nv_runtime_type__"] = f"{BEPoint.__module__}.{BEPoint.__qualname__}:{id(BEPoint)}"
        encoded["__nv_dataclass__"] = "untrusted.Payload"
        assert BestEffortAnyCodec(allowed_types=[BEPoint]).from_json(encoded) is encoded

    def test_allowlist_rejects_non_class_entries(self) -> None:
        with pytest.raises(TypeError, match="class objects"):
            BestEffortAnyCodec(allowed_types=["untrusted.Payload"])  # type: ignore[list-item]

    def test_allowlist_rejects_ambiguous_names(self) -> None:
        first = dataclasses.make_dataclass("Payload", [("x", int)], namespace={"__module__": __name__})
        second = dataclasses.make_dataclass("Payload", [("x", int)], namespace={"__module__": __name__})
        with pytest.raises(ValueError, match="distinct classes"):
            BestEffortAnyCodec(allowed_types=[first, second])

    def test_from_json_pydantic_validation_failure_returns_raw_dict(self) -> None:
        data = {
            "__nv_pydantic__": f"{BrokenValidatedModel.__module__}.{BrokenValidatedModel.__qualname__}",
            "data": {"x": 1},
        }
        assert BestEffortAnyCodec(allowed_types=[BrokenValidatedModel]).from_json(data) == data

    def test_from_json_dataclass_reconstruction_failure_returns_raw_dict(self) -> None:
        data = {
            "__nv_dataclass__": f"{BEPoint.__module__}.{BEPoint.__qualname__}",
            "data": {"x": 1},
        }
        assert BestEffortAnyCodec(allowed_types=[BEPoint]).from_json(data) == data

    def test_from_json_dataclass_with_non_mapping_payload_returns_raw_dict(self) -> None:
        data = {
            "__nv_dataclass__": f"{BEPoint.__module__}.{BEPoint.__qualname__}",
            "data": "not-a-mapping",
        }
        assert BestEffortAnyCodec(allowed_types=[BEPoint]).from_json(data) == data

    def test_from_json_invalid_pickle_returns_raw_dict(self) -> None:
        data = {"__nv_pickle__": "broken.Type", "data": "not-base64"}
        assert self.codec.from_json(data) == data

    def test_from_json_pickle_with_non_string_payload_returns_raw_dict(self) -> None:
        data = {"__nv_pickle__": "broken.Type", "data": {"not": "a-string"}}
        assert self.codec.from_json(data) == data

    @pytest.mark.parametrize("allowed_types", [(), (PickleRceValue,)])
    def test_from_json_pickle_rejects_callable_globals(self, tmp_path, allowed_types) -> None:
        marker = tmp_path / "pickle-rce-marker"
        payload = base64.b64encode(pickle.dumps(PickleRceValue(f"touch {marker}"))).decode("ascii")
        data = {"__nv_pickle__": "posix.system", "data": payload}

        assert BestEffortAnyCodec(allowed_types=allowed_types).from_json(data) is data
        assert not marker.exists()

    def test_from_json_fallback_string_returns_string(self) -> None:
        data = {"__nv_fallback_str__": "broken.Type", "data": "fallback-value"}
        assert self.codec.from_json(data) == "fallback-value"

    # -- to_json: tagging --

    def test_to_json_dataclass_tagged(self) -> None:
        encoded = cast(JsonObject, self.codec.to_json(BEPoint(x=0, y=0)))
        assert "__nv_dataclass__" in encoded
        assert cast(JsonObject, encoded["data"]) == {"x": 0, "y": 0}

    def test_to_json_native_types_untagged(self) -> None:
        """JSON-native types should pass through without tags."""
        for val in [42, "text", 3.14, True, None, [1], {"k": "v"}]:
            encoded = self.codec.to_json(val)
            if isinstance(encoded, dict):
                assert not any(k.startswith("__nv_") for k in encoded)
