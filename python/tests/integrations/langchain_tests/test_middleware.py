# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the LangChain NeMo Relay middleware."""

from __future__ import annotations

import asyncio
import copy
import inspect
from collections.abc import Awaitable, Callable, Iterator
from typing import TYPE_CHECKING, Any, Literal, Protocol, cast
from unittest.mock import AsyncMock, MagicMock

import pytest

import nemo_relay

if TYPE_CHECKING:
    from langchain.agents.middleware import ModelRequest, ModelResponse, ToolCallRequest
    from langchain_core.messages import AIMessage, ToolMessage

    from nemo_relay.integrations.langchain.middleware import NemoRelayMiddleware

_DEFAULT_MOCK_RESPONSE_MSG = "nemo_relay unittest result"


@pytest.fixture(name="model_request_handler")
def model_request_handler_fixture() -> tuple[
    Callable[[ModelRequest[Any]], ModelResponse[Any]], dict[str, ModelRequest[Any]]
]:
    from langchain.agents.middleware import ModelResponse
    from langchain_core.messages import AIMessage

    seen_request: dict[str, ModelRequest[Any]] = {}

    def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
        seen_request["request"] = request
        return ModelResponse(result=[AIMessage(content="done")])

    return handler, seen_request


@pytest.fixture(name="async_model_request_handler")
def async_model_request_handler_fixture(
    model_request_handler: tuple[Callable[[ModelRequest[Any]], ModelResponse[Any]], dict[str, ModelRequest[Any]]],
) -> tuple[Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]], dict[str, ModelRequest[Any]]]:
    (sync_handler, seen_request) = model_request_handler

    async def handler(request: ModelRequest[Any]) -> ModelResponse[Any]:
        return sync_handler(request)

    return handler, seen_request


@pytest.fixture(name="tool_request_handler")
def tool_request_handler_fixture() -> tuple[Callable[[ToolCallRequest], ToolMessage], dict[str, ToolCallRequest]]:
    from langchain_core.messages import ToolMessage

    seen_request: dict[str, ToolCallRequest] = {}

    def handler(request: ToolCallRequest) -> ToolMessage:
        seen_request["request"] = request
        return ToolMessage(content="done", tool_call_id=request.tool_call["id"])

    return handler, seen_request


@pytest.fixture(name="async_tool_request_handler")
def async_tool_request_handler_fixture(
    tool_request_handler: tuple[Callable[[ToolCallRequest], ToolMessage], dict[str, ToolCallRequest]],
) -> tuple[Callable[[ToolCallRequest], Awaitable[ToolMessage]], dict[str, ToolCallRequest]]:
    (sync_handler, seen_request) = tool_request_handler

    async def handler(request: ToolCallRequest) -> ToolMessage:
        return sync_handler(request)

    return handler, seen_request


@pytest.fixture(name="mock_tool_execute")
def mock_tool_execute_fixture() -> AsyncMock:
    async def execute_side_effect(*, func: Any, **kwargs: Any) -> nemo_relay.ToolExecutionResult[ToolMessage]:
        result = func({"query": "intercepted"})
        if inspect.isawaitable(result):
            return await result
        return result

    return AsyncMock(side_effect=execute_side_effect)


def _mk_mock_model(returned_message: str | list[AIMessage] = _DEFAULT_MOCK_RESPONSE_MSG) -> MagicMock:
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage

    mock_model = MagicMock(spec=BaseChatModel)
    mock_model.bind.return_value = mock_model
    mock_model.bind_tools.return_value = mock_model
    mock_model.model = "mock-model"

    if isinstance(returned_message, str):
        msg = AIMessage(content=returned_message)
        mock_model.invoke.return_value = msg
        mock_model.ainvoke = AsyncMock(return_value=msg)
    else:
        mock_model.invoke.side_effect = list(returned_message)
        mock_model.ainvoke = AsyncMock(side_effect=list(returned_message))

    return mock_model


@pytest.fixture(name="nemo_relay_middleware")
def nemo_relay_middleware_fixture() -> NemoRelayMiddleware:
    from nemo_relay.integrations.langchain.middleware import NemoRelayMiddleware

    return NemoRelayMiddleware()


class RecordingMiddleware(Protocol):
    calls: list[dict[str, Any]]

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]: ...

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]: ...


@pytest.fixture(name="recording_middleware")
def recording_middleware_fixture() -> RecordingMiddleware:
    from nemo_relay.integrations.langchain.middleware import NemoRelayMiddleware

    class _RecordingMiddleware(NemoRelayMiddleware, RecordingMiddleware):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[dict[str, Any]] = []

        async def _llm_execute(
            self,
            model_name: str,
            request: nemo_relay.LLMRequest,
            codec: Any,
            response_codec: Any,
            func: Any,
        ) -> Any:
            self.calls.append(
                {
                    "model_name": model_name,
                    "request": request,
                    "codec": codec,
                    "response_codec": response_codec,
                }
            )
            intercepted = nemo_relay.LLMRequest(
                request.headers,
                {
                    **request.content,
                    "model_settings": {"temperature": 0.25},
                },
            )
            return await func(intercepted)

    return _RecordingMiddleware()


@pytest.fixture(name="model_request")
def model_request_fixture() -> ModelRequest[Any]:
    from langchain.agents.middleware import ModelRequest
    from langchain_core.messages import HumanMessage

    mock_model = _mk_mock_model()

    return ModelRequest(
        model=mock_model,
        messages=[HumanMessage(content="hello")],
        model_settings={"temperature": 1.0},
    )


@pytest.fixture(name="tool_call_request")
def tool_call_request_fixture() -> ToolCallRequest:
    from langchain.agents.middleware import ToolCallRequest

    return ToolCallRequest(
        tool_call={"name": "lookup", "args": {"query": "original"}, "id": "call-1"},
        tool=None,
        state={},
        runtime=MagicMock(),
    )


def test_wrap_model_call_routes_through_llm_execute(
    model_request: ModelRequest[Any],
    model_request_handler: tuple[Callable[[ModelRequest[Any]], ModelResponse[Any]], dict[str, ModelRequest[Any]]],
    recording_middleware: RecordingMiddleware,
) -> None:
    (handler, seen_request) = model_request_handler

    response = recording_middleware.wrap_model_call(model_request, handler)

    assert response.result[0].content == "done"
    assert seen_request["request"].model_settings == {"temperature": 0.25}
    assert recording_middleware.calls[0]["model_name"] == "mock-model"
    assert recording_middleware.calls[0]["request"].content["model"] == "mock-model"
    from nemo_relay.integrations.langchain._serialization import LangChainCodec

    assert isinstance(recording_middleware.calls[0]["codec"], LangChainCodec)
    assert recording_middleware.calls[0]["response_codec"] is recording_middleware.calls[0]["codec"]


def test_awrap_model_call_routes_through_llm_execute(
    model_request: ModelRequest[Any],
    async_model_request_handler: tuple[
        Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]], dict[str, ModelRequest[Any]]
    ],
    recording_middleware: RecordingMiddleware,
) -> None:
    (handler, seen_request) = async_model_request_handler

    response = asyncio.run(recording_middleware.awrap_model_call(model_request, handler))

    assert response.result[0].content == "done"
    assert seen_request["request"].model_settings == {"temperature": 0.25}
    assert recording_middleware.calls[0]["model_name"] == "mock-model"
    assert recording_middleware.calls[0]["request"].content["model"] == "mock-model"
    from nemo_relay.integrations.langchain._serialization import LangChainCodec

    assert isinstance(recording_middleware.calls[0]["codec"], LangChainCodec)
    assert recording_middleware.calls[0]["response_codec"] is recording_middleware.calls[0]["codec"]


@pytest.mark.parametrize(
    "content",
    [
        pytest.param(["payload"], id="list"),
        pytest.param("payload", id="string"),
        pytest.param(42, id="integer"),
        pytest.param(1.5, id="float"),
        pytest.param(True, id="boolean"),
        pytest.param(None, id="null"),
    ],
)
@pytest.mark.parametrize("operation", ["decode", "encode", "write-back"])
def test_langchain_rejects_non_object_request_content(
    model_request: ModelRequest[Any], content: nemo_relay.Json, operation: str
) -> None:
    from nemo_relay.integrations.langchain._serialization import (
        LangChainCodec,
        model_request_to_payload,
        payload_to_model_request,
    )

    codec = LangChainCodec()
    control = nemo_relay.LLMRequest({}, model_request_to_payload("mock-model", model_request))
    annotation = codec.decode(control)
    malformed = nemo_relay.LLMRequest({}, content)

    with pytest.raises(TypeError, match="LangChain request content must be an object"):
        if operation == "decode":
            codec.decode(malformed)
        elif operation == "encode":
            codec.encode(annotation, malformed)
        else:
            payload_to_model_request(model_request, malformed)


def test_langchain_model_request_codec_round_trips_messages(model_request: ModelRequest[Any]) -> None:
    from nemo_relay.integrations.langchain._serialization import (
        LangChainCodec,
        model_request_to_payload,
        payload_to_model_request,
    )

    codec = LangChainCodec()
    request = nemo_relay.LLMRequest({}, model_request_to_payload("mock-model", model_request))

    annotated = codec.decode(request)
    assert annotated.messages == [{"role": "user", "content": "hello"}]

    annotated.messages = [{"role": "user", "content": "hello from intercept"}]
    encoded = codec.encode(annotated, request)
    round_tripped = payload_to_model_request(model_request, encoded)

    assert round_tripped.messages[0].content == "hello from intercept"


def test_langchain_model_request_exposes_tools_without_replacing_unchanged_definitions() -> None:
    from langchain.agents.middleware import ModelRequest
    from langchain_core.messages import HumanMessage
    from langchain_core.tools import tool

    from nemo_relay.integrations.langchain._serialization import (
        LangChainCodec,
        model_request_to_payload,
        payload_to_model_request,
    )

    @tool
    def get_weather(location: str) -> str:
        """Get weather for a location."""
        return location

    built_in_tool = {"type": "web_search_preview"}
    original = ModelRequest(
        model=_mk_mock_model(),
        messages=[HumanMessage(content="hello")],
        tools=[get_weather, built_in_tool],
    )

    payload = model_request_to_payload("mock-model", original)
    assert payload["tools"][0]["function"]["name"] == "get_weather"
    assert payload["tools"][1] == {
        "type": "provider_native",
        "provider": "langchain",
        "kind": "tool",
        "value": built_in_tool,
    }
    assert LangChainCodec().decode(nemo_relay.LLMRequest({}, payload)).tools[1] == payload["tools"][1]

    returned = payload_to_model_request(original, nemo_relay.LLMRequest({}, payload))
    assert returned.tools[0] is get_weather
    assert returned.tools[1] is built_in_tool

    payload["tools"][1]["value"]["search_context_size"] = "low"
    assert built_in_tool == {"type": "web_search_preview"}
    edited = payload_to_model_request(original, nemo_relay.LLMRequest({}, payload))
    assert edited.tools[0] is get_weather
    assert edited.tools[1] == {"type": "web_search_preview", "search_context_size": "low"}
    assert edited.tools[1] is not built_in_tool


def test_langchain_model_request_preserves_gemini_native_tool_definition() -> None:
    from langchain.agents.middleware import ModelRequest
    from langchain_core.messages import HumanMessage

    from nemo_relay.integrations.langchain._serialization import (
        LangChainCodec,
        model_request_to_payload,
        payload_to_model_request,
    )

    gemini_search = {"google_search": {}}
    original = ModelRequest(
        model=_mk_mock_model(),
        messages=[HumanMessage(content="Search the web")],
        tools=[gemini_search],
    )
    payload = model_request_to_payload("mock-model", original)
    assert payload["tools"][0]["value"] == gemini_search
    assert LangChainCodec().decode(nemo_relay.LLMRequest({}, payload)).tools[0] == payload["tools"][0]

    restored = payload_to_model_request(original, nemo_relay.LLMRequest({}, payload))
    assert restored.tools[0] is gemini_search

    payload["tools"][0]["value"] = {"google_maps": {}}
    with pytest.raises(ValueError, match="cannot change a LangChain provider tool's identity"):
        payload_to_model_request(original, nemo_relay.LLMRequest({}, payload))


def test_langchain_model_request_applies_provider_definition_edit_to_tool_copy() -> None:
    from langchain.agents.middleware import ModelRequest
    from langchain_core.messages import HumanMessage
    from langchain_core.tools import BaseTool, tool

    from nemo_relay.integrations.langchain._serialization import model_request_to_payload, payload_to_model_request

    @tool
    def search(query: str) -> str:
        """Search for information."""
        return query

    provider_definition = {"type": "web_search_20250305", "name": "web_search", "max_uses": 5}
    provider_tool = search.model_copy(update={"extras": {"provider_tool_definition": provider_definition}})
    original = ModelRequest(
        model=_mk_mock_model(),
        messages=[HumanMessage(content="Search the web")],
        tools=[provider_tool],
    )
    payload = model_request_to_payload("mock-model", original)
    payload["tools"][0]["value"]["max_uses"] = 2

    restored = payload_to_model_request(original, nemo_relay.LLMRequest({}, payload))
    restored_tool = restored.tools[0]
    assert isinstance(restored_tool, BaseTool)
    assert restored_tool is not provider_tool
    assert restored_tool.extras["provider_tool_definition"]["max_uses"] == 2
    assert provider_tool.extras["provider_tool_definition"]["max_uses"] == 5

    payload["tools"][0]["value"]["type"] = "computer_20250124"
    with pytest.raises(ValueError, match="cannot change a LangChain provider tool's identity"):
        payload_to_model_request(original, nemo_relay.LLMRequest({}, payload))


def test_langchain_anthropic_adapter_receives_mixed_edited_tools() -> None:
    from langchain.agents.middleware import ModelRequest
    from langchain_core.messages import HumanMessage
    from langchain_core.runnables import RunnableBinding
    from langchain_core.tools import tool

    from nemo_relay.integrations.langchain._serialization import model_request_to_payload, payload_to_model_request

    ChatAnthropic = pytest.importorskip("langchain_anthropic").ChatAnthropic

    @tool
    def get_weather(location: str) -> str:
        """Get weather for a location."""
        return location

    provider_definition = {"type": "web_search_20250305", "name": "web_search", "max_uses": 5}
    provider_tool = get_weather.model_copy(update={"extras": {"provider_tool_definition": provider_definition}})
    original = ModelRequest(
        model=ChatAnthropic.model_construct(model="claude-test"),
        messages=[HumanMessage(content="Check the weather")],
        tools=[get_weather, provider_tool],
    )
    payload = model_request_to_payload("claude-test", original)
    payload["tools"][0]["function"]["description"] = "Return a brief forecast."
    payload["tools"][1]["value"]["max_uses"] = 2

    restored = payload_to_model_request(original, nemo_relay.LLMRequest({}, payload))
    bound_model = original.model.bind_tools(restored.tools)
    assert isinstance(bound_model, RunnableBinding)
    prepared_tools = bound_model.kwargs["tools"]

    assert prepared_tools[0]["name"] == "get_weather"
    assert prepared_tools[0]["description"] == "Return a brief forecast."
    assert prepared_tools[1] == {"type": "web_search_20250305", "name": "web_search", "max_uses": 2}
    assert get_weather.description == "Get weather for a location."
    assert provider_definition["max_uses"] == 5


def test_langchain_gemini_adapter_receives_mixed_edited_tools() -> None:
    from langchain.agents.middleware import ModelRequest
    from langchain_core.messages import HumanMessage
    from langchain_core.runnables import RunnableBinding
    from langchain_core.tools import tool

    from nemo_relay.integrations.langchain._serialization import model_request_to_payload, payload_to_model_request

    ChatGoogleGenerativeAI = pytest.importorskip("langchain_google_genai").ChatGoogleGenerativeAI

    @tool
    def get_weather(location: str) -> str:
        """Get weather for a location."""
        return location

    google_search = {"google_search": {"exclude_domains": ["example.com"]}}
    original = ModelRequest(
        model=ChatGoogleGenerativeAI.model_construct(model="gemini-test"),
        messages=[HumanMessage(content="Check the weather")],
        tools=[get_weather, google_search],
    )
    payload = model_request_to_payload("gemini-test", original)
    payload["tools"][0]["function"]["description"] = "Return a brief forecast."
    payload["tools"][1]["value"]["google_search"]["exclude_domains"].append("example.org")

    restored = payload_to_model_request(original, nemo_relay.LLMRequest({}, payload))
    bound_model = original.model.bind_tools(restored.tools)
    assert isinstance(bound_model, RunnableBinding)
    prepared_tools = bound_model.kwargs["tools"]
    function_declarations = [
        function for prepared_tool in prepared_tools for function in prepared_tool.get("function_declarations") or []
    ]
    search_tools = [
        prepared_tool["google_search"] for prepared_tool in prepared_tools if prepared_tool.get("google_search")
    ]

    assert function_declarations[0]["name"] == "get_weather"
    assert function_declarations[0]["description"] == "Return a brief forecast."
    assert search_tools[0]["exclude_domains"] == ["example.com", "example.org"]
    assert get_weather.description == "Get weather for a location."
    assert google_search == {"google_search": {"exclude_domains": ["example.com"]}}


def test_langchain_model_request_rejects_malformed_tool_schemas() -> None:
    from langchain.agents.middleware import ModelRequest
    from langchain_core.messages import HumanMessage

    from nemo_relay.integrations.langchain._serialization import payload_to_model_request

    original = ModelRequest(model=_mk_mock_model(), messages=[HumanMessage(content="hello")])
    with pytest.raises(ValueError, match="tools must be a list of tool schema objects"):
        payload_to_model_request(original, nemo_relay.LLMRequest({}, {"tools": ["invalid"]}))


def test_langchain_request_codec_preserves_provider_tool_calls() -> None:
    from langchain_core.messages import AIMessage, messages_from_dict, messages_to_dict

    from nemo_relay.integrations.langchain._serialization import LangChainCodec

    provider_tool_calls = [
        {
            "id": "call-weather",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"SF"}'},
        }
    ]
    request = nemo_relay.LLMRequest(
        {},
        {
            "messages": messages_to_dict(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "call-weather",
                                "name": "get_weather",
                                "args": {"city": "SF"},
                                "type": "tool_call",
                            }
                        ],
                        additional_kwargs={"tool_calls": provider_tool_calls},
                    )
                ]
            )
        },
    )

    codec = LangChainCodec()
    encoded = codec.encode(codec.decode(request), request)
    rebuilt = messages_from_dict(cast(list[dict[str, Any]], encoded.content["messages"]))[0]
    assert isinstance(rebuilt, AIMessage)

    assert rebuilt.tool_calls == [
        {
            "id": "call-weather",
            "name": "get_weather",
            "args": {"city": "SF"},
            "type": "tool_call",
        }
    ]
    assert rebuilt.additional_kwargs["tool_calls"] == provider_tool_calls


def test_langchain_request_codec_preserves_chat_nvidia_tool_call_payload_after_prepending_message() -> None:
    from langchain_core.messages import AIMessage, messages_from_dict, messages_to_dict

    from nemo_relay.integrations.langchain._serialization import LangChainCodec

    convert_message_to_dict = pytest.importorskip("langchain_nvidia_ai_endpoints._utils").convert_message_to_dict
    provider_tool_calls = [
        {
            "id": "call-weather",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"SF"}'},
        }
    ]
    request = nemo_relay.LLMRequest(
        {},
        {
            "messages": messages_to_dict(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "call-weather",
                                "name": "get_weather",
                                "args": {"city": "SF"},
                                "type": "tool_call",
                            }
                        ],
                        additional_kwargs={"tool_calls": provider_tool_calls},
                    )
                ]
            )
        },
    )

    codec = LangChainCodec()
    annotated = codec.decode(request)
    annotated.messages = [{"role": "user", "content": "Prepended by an interceptor"}, *annotated.messages]
    encoded = codec.encode(annotated, request)
    rebuilt = messages_from_dict(cast(list[dict[str, Any]], encoded.content["messages"]))[1]

    assert convert_message_to_dict(rebuilt) == {
        "role": "assistant",
        "content": None,
        "tool_calls": provider_tool_calls,
    }


def test_langchain_request_codec_preserves_reordered_provider_tool_calls() -> None:
    from langchain_core.messages import AIMessage, messages_from_dict, messages_to_dict

    from nemo_relay.integrations.langchain._serialization import LangChainCodec

    first_provider_tool_calls = [
        {
            "id": "call-one",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
            "provider_field": "first",
        }
    ]
    second_provider_tool_calls = [
        {
            "id": "call-two",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city": "NY"}'},
            "provider_field": "second",
        }
    ]
    request = nemo_relay.LLMRequest(
        {},
        {
            "messages": messages_to_dict(
                [
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "call-one",
                                "name": "get_weather",
                                "args": {"city": "SF"},
                                "type": "tool_call",
                            }
                        ],
                        additional_kwargs={"tool_calls": first_provider_tool_calls},
                    ),
                    AIMessage(
                        content="",
                        tool_calls=[
                            {
                                "id": "call-two",
                                "name": "get_weather",
                                "args": {"city": "NY"},
                                "type": "tool_call",
                            }
                        ],
                        additional_kwargs={"tool_calls": second_provider_tool_calls},
                    ),
                ]
            )
        },
    )

    codec = LangChainCodec()
    annotated = codec.decode(request)
    annotated.messages = list(reversed(annotated.messages))
    rebuilt = messages_from_dict(cast(list[dict[str, Any]], codec.encode(annotated, request).content["messages"]))

    assert [message.additional_kwargs["tool_calls"] for message in rebuilt] == [
        second_provider_tool_calls,
        first_provider_tool_calls,
    ]


def test_langchain_request_codec_rebuilds_provider_tool_calls_after_content_edit() -> None:
    from langchain_core.messages import AIMessage, messages_from_dict, messages_to_dict

    from nemo_relay.integrations.langchain._serialization import LangChainCodec

    request = nemo_relay.LLMRequest(
        {},
        {
            "messages": messages_to_dict(
                [
                    AIMessage(
                        content="sensitive content",
                        tool_calls=[
                            {
                                "id": "call-weather",
                                "name": "get_weather",
                                "args": {"city": "SF"},
                                "type": "tool_call",
                            }
                        ],
                        additional_kwargs={
                            "tool_calls": [
                                {
                                    "id": "call-weather",
                                    "type": "function",
                                    "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
                                }
                            ]
                        },
                    )
                ]
            )
        },
    )

    codec = LangChainCodec()
    annotated = codec.decode(request)
    annotated.messages = [{**annotated.messages[0], "content": "[redacted]"}]
    rebuilt = messages_from_dict(cast(list[dict[str, Any]], codec.encode(annotated, request).content["messages"]))[0]

    assert isinstance(rebuilt, AIMessage)
    assert rebuilt.additional_kwargs["tool_calls"] == [
        {
            "id": "call-weather",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"SF"}'},
        }
    ]


def test_langchain_request_codec_builds_provider_tool_calls_for_new_assistant() -> None:
    from langchain_core.messages import AIMessage, HumanMessage, messages_from_dict, messages_to_dict

    from nemo_relay.integrations.langchain._serialization import LangChainCodec

    request = nemo_relay.LLMRequest({}, {"messages": messages_to_dict([HumanMessage(content="hello")])})

    codec = LangChainCodec()
    annotated = codec.decode(request)
    annotated.messages = [
        *annotated.messages,
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": "call-weather",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": '{"city":"SF"}'},
                }
            ],
        },
    ]
    rebuilt = messages_from_dict(cast(list[dict[str, Any]], codec.encode(annotated, request).content["messages"]))[1]

    assert isinstance(rebuilt, AIMessage)
    assert rebuilt.additional_kwargs["tool_calls"] == [
        {
            "id": "call-weather",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"SF"}'},
        }
    ]


def test_langchain_request_codec_preserves_multi_block_assistant_message() -> None:
    from langchain_core.messages import AIMessage, messages_from_dict, messages_to_dict

    from nemo_relay.integrations.langchain._serialization import LangChainCodec

    request = nemo_relay.LLMRequest(
        {},
        {
            "messages": messages_to_dict(
                [
                    AIMessage(
                        content=[{"type": "text", "text": "first"}, {"type": "text", "text": "second"}],
                        tool_calls=[
                            {
                                "id": "call-weather",
                                "name": "get_weather",
                                "args": {"city": "SF"},
                                "type": "tool_call",
                            }
                        ],
                        additional_kwargs={
                            "tool_calls": [
                                {
                                    "id": "call-weather",
                                    "type": "function",
                                    "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
                                }
                            ]
                        },
                    )
                ]
            )
        },
    )

    codec = LangChainCodec()
    rebuilt = messages_from_dict(
        cast(list[dict[str, Any]], codec.encode(codec.decode(request), request).content["messages"])
    )
    assert len(rebuilt) == 1
    rebuilt_assistant = rebuilt[0]
    assert isinstance(rebuilt_assistant, AIMessage)

    assert rebuilt_assistant.content == [
        {"type": "text", "text": "first"},
        {"type": "text", "text": "second"},
    ]
    assert rebuilt_assistant.tool_calls == [
        {"id": "call-weather", "name": "get_weather", "args": {"city": "SF"}, "type": "tool_call"}
    ]
    assert rebuilt_assistant.additional_kwargs == {
        "tool_calls": [
            {
                "id": "call-weather",
                "type": "function",
                "function": {"name": "get_weather", "arguments": '{"city": "SF"}'},
            }
        ]
    }


def test_langchain_request_codec_preserves_unchanged_bare_string_content_parts() -> None:
    from langchain_core.messages import HumanMessage, messages_from_dict, messages_to_dict

    from nemo_relay.integrations.langchain._serialization import LangChainCodec

    original_content = ["first", {"type": "text", "text": "second"}]
    request = nemo_relay.LLMRequest({}, {"messages": messages_to_dict([HumanMessage(content=original_content)])})

    codec = LangChainCodec()
    rebuilt = messages_from_dict(
        cast(list[dict[str, Any]], codec.encode(codec.decode(request), request).content["messages"])
    )

    assert rebuilt[0].content == original_content


def test_langchain_request_codec_uses_canonical_blocks_after_bare_string_content_edit() -> None:
    from langchain_core.messages import HumanMessage, messages_from_dict, messages_to_dict

    from nemo_relay.integrations.langchain._serialization import LangChainCodec

    request = nemo_relay.LLMRequest(
        {},
        {"messages": messages_to_dict([HumanMessage(content=["first", {"type": "text", "text": "second"}])])},
    )

    codec = LangChainCodec()
    annotated = codec.decode(request)
    message = dict(annotated.messages[0])
    content = [dict(part) for part in cast(list[dict[str, Any]], message["content"])]
    content[0]["text"] = "first from intercept"
    message["content"] = [*content]
    annotated.messages = [message]
    rebuilt = messages_from_dict(cast(list[dict[str, Any]], codec.encode(annotated, request).content["messages"]))

    assert rebuilt[0].content == [
        {"type": "text", "text": "first from intercept"},
        {"type": "text", "text": "second"},
    ]


@pytest.mark.parametrize("message_list_edit", ["prepend", "append", "delete"])
def test_langchain_request_codec_preserves_bare_strings_across_message_list_edits(message_list_edit: str) -> None:
    from langchain_core.messages import AIMessage, HumanMessage, messages_from_dict, messages_to_dict

    from nemo_relay.integrations.langchain._serialization import LangChainCodec

    request = nemo_relay.LLMRequest(
        {},
        {"messages": messages_to_dict([HumanMessage(content=["first"]), AIMessage(content=["second"])])},
    )

    codec = LangChainCodec()
    annotated = codec.decode(request)
    if message_list_edit == "prepend":
        annotated.messages = [{"role": "system", "content": "new"}, *annotated.messages]
    elif message_list_edit == "append":
        annotated.messages = [*annotated.messages, {"role": "assistant", "content": "new", "tool_calls": []}]
    else:
        annotated.messages = annotated.messages[:1]
    rebuilt = messages_from_dict(cast(list[dict[str, Any]], codec.encode(annotated, request).content["messages"]))

    preserved_messages = [message for message in rebuilt if message.content != "new"]
    assert preserved_messages[0].content == ["first"]
    if message_list_edit != "delete":
        assert preserved_messages[1].content == ["second"]


def test_langchain_request_codec_preserves_bare_strings_after_name_edit() -> None:
    from langchain_core.messages import HumanMessage, messages_from_dict, messages_to_dict

    from nemo_relay.integrations.langchain._serialization import LangChainCodec

    request = nemo_relay.LLMRequest({}, {"messages": messages_to_dict([HumanMessage(content=["first"])])})

    codec = LangChainCodec()
    annotated = codec.decode(request)
    message = dict(annotated.messages[0])
    message["name"] = "renamed"
    annotated.messages = [message]
    rebuilt = messages_from_dict(cast(list[dict[str, Any]], codec.encode(annotated, request).content["messages"]))

    assert rebuilt[0].name == "renamed"
    assert rebuilt[0].content == ["first"]


def test_langchain_request_codec_round_trips_unedited_messages_unchanged() -> None:
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, messages_to_dict

    from nemo_relay.integrations.langchain._serialization import LangChainCodec

    original_messages = messages_to_dict(
        [
            SystemMessage(content="system", id="system-1"),
            HumanMessage(content="hello", id="human-1", additional_kwargs={"client": "cli"}),
            AIMessage(
                content="",
                id="ai-1",
                tool_calls=[{"id": "call-1", "name": "lookup", "args": {"q": "x"}, "type": "tool_call"}],
                additional_kwargs={"reasoning": {"id": "rs_1"}},
                response_metadata={"model_provider": "openai", "id": "resp_1"},
                usage_metadata={"input_tokens": 1, "output_tokens": 2, "total_tokens": 3},
            ),
            ToolMessage(
                content="lookup failed",
                tool_call_id="call-1",
                name="lookup",
                id="tool-1",
                status="error",
                artifact={"raw": 1},
            ),
        ]
    )
    request = nemo_relay.LLMRequest({}, {"messages": copy.deepcopy(original_messages)})

    codec = LangChainCodec()
    encoded = codec.encode(codec.decode(request), request)

    assert encoded.content["messages"] == original_messages


def test_langchain_request_codec_keeps_message_fields_after_tool_call_edit() -> None:
    from langchain_core.messages import AIMessage, messages_from_dict, messages_to_dict

    from nemo_relay.integrations.langchain._serialization import LangChainCodec

    request = nemo_relay.LLMRequest(
        {},
        {
            "messages": messages_to_dict(
                [
                    AIMessage(
                        content="",
                        id="ai-1",
                        tool_calls=[{"id": "call-1", "name": "lookup", "args": {"q": "x"}, "type": "tool_call"}],
                        additional_kwargs={"reasoning": {"id": "rs_1"}},
                        response_metadata={"model_provider": "openai"},
                    )
                ]
            )
        },
    )

    codec = LangChainCodec()
    annotated = codec.decode(request)
    message = cast(dict[str, Any], copy.deepcopy(dict(annotated.messages[0])))
    message["tool_calls"][0]["function"]["arguments"] = '{"q":"y"}'
    annotated.messages = [message]
    rebuilt = messages_from_dict(cast(list[dict[str, Any]], codec.encode(annotated, request).content["messages"]))[0]
    assert isinstance(rebuilt, AIMessage)

    assert rebuilt.tool_calls == [{"id": "call-1", "name": "lookup", "args": {"q": "y"}, "type": "tool_call"}]
    assert rebuilt.id == "ai-1"
    assert rebuilt.response_metadata == {"model_provider": "openai"}
    assert rebuilt.additional_kwargs["reasoning"] == {"id": "rs_1"}
    assert rebuilt.additional_kwargs["tool_calls"][0]["function"]["arguments"] == '{"q":"y"}'


def test_langchain_request_codec_keeps_each_assistant_fields_after_swapping_tool_exchanges() -> None:
    from langchain_core.messages import AIMessage, ToolMessage, messages_from_dict, messages_to_dict

    from nemo_relay.integrations.langchain._serialization import LangChainCodec

    def exchange(label: str) -> list[AIMessage | ToolMessage]:
        return [
            AIMessage(
                content="",
                id=f"ai-{label}",
                tool_calls=[{"id": f"call-{label}", "name": "lookup", "args": {"q": label}, "type": "tool_call"}],
                additional_kwargs={"reasoning": {"id": f"rs-{label}"}},
            ),
            ToolMessage(content=f"result-{label}", tool_call_id=f"call-{label}", id=f"tool-{label}"),
        ]

    request = nemo_relay.LLMRequest({}, {"messages": messages_to_dict([*exchange("a"), *exchange("b")])})

    codec = LangChainCodec()
    annotated = codec.decode(request)
    first_assistant, first_tool, second_assistant, second_tool = annotated.messages
    annotated.messages = [second_assistant, second_tool, first_assistant, first_tool]
    rebuilt = messages_from_dict(cast(list[dict[str, Any]], codec.encode(annotated, request).content["messages"]))

    assert [message.id for message in rebuilt] == ["ai-b", "tool-b", "ai-a", "tool-a"]
    for assistant, label in ((rebuilt[0], "b"), (rebuilt[2], "a")):
        assert isinstance(assistant, AIMessage)
        assert assistant.tool_calls[0]["id"] == f"call-{label}"
        assert assistant.additional_kwargs == {"reasoning": {"id": f"rs-{label}"}}


def test_langchain_request_codec_does_not_guess_bare_string_shape_for_ambiguous_messages() -> None:
    from langchain_core.messages import HumanMessage, messages_from_dict, messages_to_dict

    from nemo_relay.integrations.langchain._serialization import LangChainCodec

    request = nemo_relay.LLMRequest(
        {},
        {
            "messages": messages_to_dict(
                [
                    HumanMessage(content=["same"]),
                    HumanMessage(content=[{"type": "text", "text": "same"}]),
                ]
            )
        },
    )

    codec = LangChainCodec()
    annotated = codec.decode(request)
    annotated.messages = annotated.messages[1:]
    rebuilt = messages_from_dict(cast(list[dict[str, Any]], codec.encode(annotated, request).content["messages"]))

    assert rebuilt[0].content == [{"type": "text", "text": "same"}]


def test_langchain_request_codec_preserves_distinct_system_messages_and_native_blocks() -> None:
    from langchain_core.messages import HumanMessage, SystemMessage, messages_from_dict, messages_to_dict

    from nemo_relay.integrations.langchain._serialization import LangChainCodec

    original_messages = [
        SystemMessage(content="first system message"),
        SystemMessage(content="second system message"),
        HumanMessage(content=[{"type": "image", "url": "https://example.com/image.png"}]),
    ]
    request = nemo_relay.LLMRequest({}, {"messages": messages_to_dict(original_messages)})

    codec = LangChainCodec()
    annotated = codec.decode(request)
    rebuilt = messages_from_dict(cast(list[dict[str, Any]], codec.encode(annotated, request).content["messages"]))

    assert [message.type for message in rebuilt] == ["system", "system", "human"]
    assert [message.content for message in rebuilt] == [message.content for message in original_messages]


def test_model_call_applies_edit_to_one_system_content_block(
    nemo_relay_middleware: NemoRelayMiddleware,
) -> None:
    from langchain.agents.middleware import ModelRequest, ModelResponse
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    content_blocks = [
        {"type": "text", "text": "first"},
        {"type": "text", "text": "second"},
        {"type": "text", "text": "third"},
        {"type": "text", "text": "fourth"},
    ]
    request = ModelRequest(
        model=_mk_mock_model(),
        system_message=SystemMessage(content_blocks=content_blocks),
        messages=[HumanMessage(content="hello")],
    )
    seen_request: dict[str, ModelRequest[Any]] = {}

    def edit_system_block(
        _name: str,
        llm_request: nemo_relay.LLMRequest,
        annotated: nemo_relay.AnnotatedLLMRequest | None,
    ) -> nemo_relay.LLMRequestInterceptOutcome:
        assert annotated is not None
        messages = annotated.messages
        system_message = dict(messages[0])
        system_content = [dict(part) for part in cast(list[dict[str, Any]], system_message["content"])]
        system_content[1]["text"] = "second from intercept"
        system_message["content"] = [*system_content]
        annotated.messages = [system_message, *messages[1:]]
        return nemo_relay.LLMRequestInterceptOutcome(llm_request, annotated)

    def handler(next_request: ModelRequest[Any]) -> ModelResponse[Any]:
        seen_request["request"] = next_request
        return ModelResponse(result=[AIMessage(content="done")])

    nemo_relay.intercepts.register_llm_request("edit_system_content_block", 1, False, edit_system_block)
    try:
        response = nemo_relay_middleware.wrap_model_call(request, handler)
    finally:
        nemo_relay.intercepts.deregister_llm_request("edit_system_content_block")

    assert response.result[0].content == "done"
    assert seen_request["request"].system_message is not None
    assert seen_request["request"].system_message.content == [
        content_blocks[0],
        {"type": "text", "text": "second from intercept"},
        content_blocks[2],
        content_blocks[3],
    ]
    assert request.system_message is not None
    assert request.system_message.content == content_blocks


def test_model_call_intercept_rebuilds_provider_tool_calls(
    nemo_relay_middleware: NemoRelayMiddleware,
    model_request: ModelRequest[Any],
    model_request_handler: tuple[Callable[[ModelRequest[Any]], ModelResponse[Any]], dict[str, ModelRequest[Any]]],
) -> None:
    from langchain_core.messages import AIMessage

    provider_tool_calls = [
        {
            "id": "call-weather",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"SF"}'},
        }
    ]
    original = model_request.override(
        messages=[
            AIMessage(
                content="",
                tool_calls=[
                    {
                        "id": "call-weather",
                        "name": "get_weather",
                        "args": {"city": "SF"},
                        "type": "tool_call",
                    }
                ],
                additional_kwargs={"tool_calls": provider_tool_calls},
            )
        ]
    )

    def change_tool_call(_: str, request: nemo_relay.LLMRequest, annotated: Any):
        assert annotated is not None
        annotated.messages = [
            {
                **message,
                "tool_calls": [
                    {
                        **message["tool_calls"][0],
                        "function": {
                            **message["tool_calls"][0]["function"],
                            "arguments": '{"city":"San Jose"}',
                        },
                    }
                ],
            }
            if message.get("role") == "assistant"
            else message
            for message in annotated.messages
        ]
        return nemo_relay.LLMRequestInterceptOutcome(request, annotated)

    nemo_relay.intercepts.register_llm_request("test_langchain_change_tool_call", 1, False, change_tool_call)
    try:
        (handler, seen_request) = model_request_handler
        nemo_relay_middleware.wrap_model_call(original, handler)
    finally:
        nemo_relay.intercepts.deregister_llm_request("test_langchain_change_tool_call")

    rebuilt = next(message for message in seen_request["request"].messages if message.type == "ai")
    assert isinstance(rebuilt, AIMessage)
    assert rebuilt.tool_calls[0]["args"] == {"city": "San Jose"}
    assert rebuilt.additional_kwargs["tool_calls"] == [
        {
            "id": "call-weather",
            "type": "function",
            "function": {"name": "get_weather", "arguments": '{"city":"San Jose"}'},
        }
    ]


def test_payload_to_model_request_moves_relay_headers_to_chat_nvidia_transport(
    model_request: ModelRequest[Any],
) -> None:
    from nemo_relay.integrations.langchain._serialization import (
        model_request_to_payload,
        payload_to_model_request,
    )

    ChatNVIDIA = pytest.importorskip("langchain_nvidia_ai_endpoints").ChatNVIDIA
    original_model = ChatNVIDIA.model_construct(default_headers={"x-existing": "existing", "X-Shared": "provider"})
    original = model_request.override(model=original_model)
    relay_request = nemo_relay.LLMRequest(
        {
            "x-dynamo-session-id": "session-1",
            "x-shared": "relay",
            "x-json": {"enabled": True},
        },
        model_request_to_payload("mock-model", original),
    )

    converted = payload_to_model_request(original, relay_request)

    assert converted.model is not original_model
    assert cast(Any, converted.model).default_headers == {
        "x-existing": "existing",
        "x-shared": "relay",
        "x-dynamo-session-id": "session-1",
        "x-json": '{"enabled":true}',
    }
    assert original_model.default_headers == {"x-existing": "existing", "X-Shared": "provider"}
    assert converted.model_settings == {"temperature": 1.0}


def test_payload_to_model_request_leaves_chat_nvidia_model_unchanged_without_relay_headers(
    model_request: ModelRequest[Any],
) -> None:
    from nemo_relay.integrations.langchain._serialization import (
        model_request_to_payload,
        payload_to_model_request,
    )

    ChatNVIDIA = pytest.importorskip("langchain_nvidia_ai_endpoints").ChatNVIDIA
    original_model = ChatNVIDIA.model_construct(default_headers={"x-existing": "existing"})
    original = model_request.override(model=original_model)
    converted = payload_to_model_request(
        original,
        nemo_relay.LLMRequest({}, model_request_to_payload("mock-model", original)),
    )

    assert converted.model is original_model
    assert converted.model_settings == {"temperature": 1.0}


def test_payload_to_model_request_does_not_inject_relay_headers_for_generic_models(
    model_request: ModelRequest[Any],
) -> None:
    from nemo_relay.integrations.langchain._serialization import (
        model_request_to_payload,
        payload_to_model_request,
    )

    relay_request = nemo_relay.LLMRequest(
        {"x-relay-header": "value"},
        model_request_to_payload("mock-model", model_request),
    )

    converted = payload_to_model_request(model_request, relay_request)

    assert converted.model is model_request.model
    assert converted.model_settings == {"temperature": 1.0}


def test_payload_to_model_request_forwards_relay_headers_as_extra_headers_for_anthropic(
    model_request: ModelRequest[Any],
) -> None:
    from nemo_relay.integrations.langchain._serialization import (
        model_request_to_payload,
        payload_to_model_request,
    )

    ChatAnthropic = pytest.importorskip("langchain_anthropic").ChatAnthropic
    original = model_request.override(model=ChatAnthropic.model_construct(model="claude-test"))
    relay_request = nemo_relay.LLMRequest(
        {"x-relay-header": "value"},
        model_request_to_payload("mock-model", original),
    )

    converted = payload_to_model_request(original, relay_request)

    assert converted.model is original.model
    assert converted.model_settings == {
        "temperature": 1.0,
        "extra_headers": {"x-relay-header": "value"},
    }


def test_payload_to_model_request_merges_relay_headers_into_configured_extra_headers(
    model_request: ModelRequest[Any],
) -> None:
    from nemo_relay.integrations.langchain._serialization import (
        model_request_to_payload,
        payload_to_model_request,
    )

    configured_headers = {"x-team": "platform"}
    original = model_request.override(model_settings={"temperature": 1.0, "extra_headers": configured_headers})
    relay_request = nemo_relay.LLMRequest(
        {"x-relay-header": "value"},
        model_request_to_payload("mock-model", original),
    )

    converted = payload_to_model_request(original, relay_request)

    assert converted.model_settings == {
        "temperature": 1.0,
        "extra_headers": {"x-team": "platform", "x-relay-header": "value"},
    }
    assert configured_headers == {"x-team": "platform"}


def test_wrap_model_call_does_not_inject_extra_headers_for_models_that_reject_them(
    nemo_relay_middleware: NemoRelayMiddleware,
) -> None:
    from langchain.agents.middleware import ModelRequest, ModelResponse
    from langchain_core.language_models import BaseChatModel
    from langchain_core.messages import AIMessage, HumanMessage
    from langchain_core.outputs import ChatGeneration, ChatResult

    class StrictKwargsChatModel(BaseChatModel):
        """Provider whose SDK rejects unknown request fields."""

        model: str = "strict-model"

        def _generate(self, messages: Any, stop: Any = None, run_manager: Any = None, **kwargs: Any) -> ChatResult:
            unexpected = sorted(set(kwargs) - {"temperature"})
            if unexpected:
                raise TypeError(f"Unrecognized keyword arguments: {', '.join(unexpected)}")
            return ChatResult(generations=[ChatGeneration(message=AIMessage(content="strict-ok"))])

        @property
        def _llm_type(self) -> str:
            return "strict-kwargs"

    request = ModelRequest(
        model=StrictKwargsChatModel(),
        messages=[HumanMessage(content="hello")],
        model_settings={"temperature": 0.0},
    )
    seen_request: dict[str, ModelRequest[Any]] = {}

    def add_relay_header(
        _name: str,
        llm_request: nemo_relay.LLMRequest,
        annotated: nemo_relay.AnnotatedLLMRequest | None,
    ) -> nemo_relay.LLMRequestInterceptOutcome:
        llm_request.headers["x-relay-header"] = "value"
        return nemo_relay.LLMRequestInterceptOutcome(llm_request, annotated)

    def handler(model_request: ModelRequest[Any]) -> ModelResponse[Any]:
        seen_request["request"] = model_request
        result = model_request.model.invoke(model_request.messages, **model_request.model_settings)
        return ModelResponse(result=[result])

    nemo_relay.intercepts.register_llm_request("test_strict_model_relay_header", 1, False, add_relay_header)
    try:
        response = nemo_relay_middleware.wrap_model_call(request, handler)
    finally:
        nemo_relay.intercepts.deregister_llm_request("test_strict_model_relay_header")

    assert response.result[0].content == "strict-ok"
    assert seen_request["request"].model_settings == {"temperature": 0.0}


def test_langchain_model_response_codec_decodes_text_and_tool_calls() -> None:
    from langchain.agents.middleware import ModelResponse
    from langchain_core.messages import AIMessage

    from nemo_relay import AnnotatedLLMResponse
    from nemo_relay.integrations.langchain._serialization import LangChainCodec, model_response_to_json

    codec = LangChainCodec()
    response = ModelResponse(
        result=[
            AIMessage(
                content="I will search docs.",
                tool_calls=[
                    {
                        "name": "search_docs",
                        "args": {"query": "Deep Agents"},
                        "id": "call-search-docs",
                    }
                ],
                response_metadata={"finish_reason": "tool_calls", "model_name": "mock-model"},
                usage_metadata={"input_tokens": 11, "output_tokens": 7, "total_tokens": 18},
            )
        ]
    )

    annotated = codec.decode_response(model_response_to_json(response, nemo_relay.typed.BestEffortAnyCodec()))

    assert isinstance(annotated, AnnotatedLLMResponse)
    assert annotated.model == "mock-model"
    assert annotated.response_text() == "I will search docs."
    assert annotated.finish_reason == "tool_use"
    assert annotated.usage == {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18}
    assert annotated.tool_calls == [
        {
            "id": "call-search-docs",
            "name": "search_docs",
            "arguments": {"query": "Deep Agents"},
        }
    ]

    unknown_response = ModelResponse(
        result=[
            AIMessage(
                content="done",
                response_metadata={"finish_reason": "provider_custom_stop"},
            )
        ]
    )
    unknown_annotated = codec.decode_response(
        model_response_to_json(unknown_response, nemo_relay.typed.BestEffortAnyCodec())
    )
    assert unknown_annotated.finish_reason == "provider_custom_stop"


@pytest.mark.parametrize(
    ("metadata_key", "finish_reason", "expected_finish_reason"),
    [
        ("stop_reason", "refusal", "content_filter"),
        ("stop_reason", "model_context_window_exceeded", "length"),
        ("finish_reason", "function_call", "tool_use"),
        ("finish_reason", "STOP", "complete"),
        ("finish_reason", "MAX_TOKENS", "length"),
        ("finish_reason", "SAFETY", "content_filter"),
        ("finish_reason", "MODEL_ARMOR", "content_filter"),
        ("finish_reason", "MALFORMED_FUNCTION_CALL", "MALFORMED_FUNCTION_CALL"),
    ],
)
def test_langchain_model_response_codec_maps_finish_reasons(
    metadata_key: str,
    finish_reason: str,
    expected_finish_reason: str,
) -> None:
    from langchain.agents.middleware import ModelResponse
    from langchain_core.messages import AIMessage

    from nemo_relay.integrations.langchain._serialization import LangChainCodec, model_response_to_json

    codec = LangChainCodec()
    response = ModelResponse(
        result=[
            AIMessage(
                content="done",
                response_metadata={metadata_key: finish_reason},
            )
        ]
    )

    annotated = codec.decode_response(model_response_to_json(response, nemo_relay.typed.BestEffortAnyCodec()))

    assert annotated.finish_reason == expected_finish_reason


@pytest.mark.parametrize(
    ("finish_reason", "normalized_finish_reason", "has_tool_call", "expected_finish_reason"),
    [
        ("completed", "stop", False, "complete"),
        ("completed", "tool_call", True, "tool_use"),
        ("completed", "stop", True, "tool_use"),
        ("completed", "refusal", False, "content_filter"),
        ("incomplete", "length", False, "length"),
        ("incomplete", "content_filter", False, "content_filter"),
        ("incomplete", "other", False, "incomplete"),
        ("length", "stop", False, "length"),
    ],
)
def test_langchain_model_response_codec_uses_normalized_finish_reasons(
    finish_reason: str,
    normalized_finish_reason: str,
    has_tool_call: bool,
    expected_finish_reason: str,
) -> None:
    from langchain.agents.middleware import ModelResponse
    from langchain_core.messages import AIMessage

    from nemo_relay.integrations.langchain._serialization import LangChainCodec, model_response_to_json

    response = ModelResponse(
        result=[
            AIMessage(
                content="done",
                tool_calls=[{"name": "get_weather", "args": {}, "id": "call-1"}] if has_tool_call else [],
                response_metadata={
                    "finish_reason": finish_reason,
                    "normalized_finish_reason": normalized_finish_reason,
                },
            )
        ]
    )

    annotated = LangChainCodec().decode_response(
        model_response_to_json(response, nemo_relay.typed.BestEffortAnyCodec())
    )

    assert annotated.finish_reason == expected_finish_reason


@pytest.mark.parametrize(
    ("finish_reason", "expected_finish_reason"),
    [("STOP", "tool_use"), ("MAX_TOKENS", "length")],
)
def test_langchain_model_response_codec_maps_gemini_finish_reasons_with_tool_calls(
    finish_reason: str,
    expected_finish_reason: str,
) -> None:
    from langchain.agents.middleware import ModelResponse
    from langchain_core.messages import AIMessage

    from nemo_relay.integrations.langchain._serialization import LangChainCodec, model_response_to_json

    response = ModelResponse(
        result=[
            AIMessage(
                content="",
                tool_calls=[{"name": "get_weather", "args": {"city": "Paris"}, "id": "call-1"}],
                response_metadata={"finish_reason": finish_reason},
            )
        ]
    )

    annotated = LangChainCodec().decode_response(
        model_response_to_json(response, nemo_relay.typed.BestEffortAnyCodec())
    )

    assert annotated.finish_reason == expected_finish_reason


@pytest.mark.parametrize("use_async", [False, True])
def test_model_call_applies_annotated_llm_request_intercept(
    use_async: bool,
    nemo_relay_middleware: NemoRelayMiddleware,
    model_request: ModelRequest[Any],
    model_request_handler: tuple[Callable[[ModelRequest[Any]], ModelResponse[Any]], dict[str, ModelRequest[Any]]],
    async_model_request_handler: tuple[
        Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]], dict[str, ModelRequest[Any]]
    ],
) -> None:
    captured: dict[str, Any] = {}

    def change_request(name: str, request: nemo_relay.LLMRequest, annotated: Any):
        assert name == "mock-model"
        assert annotated is not None
        captured["before"] = annotated.messages
        annotated.messages = [
            {
                **message,
                "content": str(message["content"]).replace("hello", "hello from intercept"),
            }
            if message.get("role") == "user"
            else message
            for message in annotated.messages
        ]
        return nemo_relay.LLMRequestInterceptOutcome(request, annotated)

    nemo_relay.intercepts.register_llm_request("test_langchain_change_request", 1, False, change_request)
    try:
        if use_async:
            (handler, seen_request) = async_model_request_handler
            response = asyncio.run(nemo_relay_middleware.awrap_model_call(model_request, handler))
        else:
            (handler, seen_request) = model_request_handler
            response = nemo_relay_middleware.wrap_model_call(model_request, handler)
    finally:
        nemo_relay.intercepts.deregister_llm_request("test_langchain_change_request")

    assert response.result[0].content == "done"
    assert captured["before"] == [{"role": "user", "content": "hello"}]
    assert seen_request["request"].messages[0].content == "hello from intercept"


def test_wrap_tool_call_routes_through_tool_execute(
    monkeypatch: pytest.MonkeyPatch,
    nemo_relay_middleware: NemoRelayMiddleware,
    mock_tool_execute: AsyncMock,
    tool_call_request: ToolCallRequest,
    tool_request_handler: tuple[Callable[[ToolCallRequest], ToolMessage], dict[str, ToolCallRequest]],
) -> None:
    (handler, seen_request) = tool_request_handler
    parent_handle = MagicMock()

    monkeypatch.setattr(nemo_relay.scope, "get_handle", lambda: parent_handle)
    monkeypatch.setattr(nemo_relay.typed, "tool_execute", mock_tool_execute)

    response = nemo_relay_middleware.wrap_tool_call(tool_call_request, handler)

    assert response.content == "done"
    assert seen_request["request"].tool_call["args"] == {"query": "intercepted"}
    mock_tool_execute.assert_awaited_once()
    assert mock_tool_execute.await_args is not None
    kwargs = mock_tool_execute.await_args.kwargs
    assert kwargs["name"] == "lookup"
    assert kwargs["args"] == {"query": "original"}
    assert kwargs["handle"] is parent_handle
    assert kwargs["tool_call_id"] == "call-1"
    from nemo_relay.integrations.langchain._tool_codec import LangChainToolArgumentsCodec, LangChainToolResultCodec

    assert isinstance(kwargs["args_codec"], LangChainToolArgumentsCodec)
    assert isinstance(kwargs["result_codec"], LangChainToolResultCodec)


def test_awrap_tool_call_routes_through_tool_execute(
    monkeypatch: pytest.MonkeyPatch,
    nemo_relay_middleware: NemoRelayMiddleware,
    mock_tool_execute: AsyncMock,
    tool_call_request: ToolCallRequest,
    async_tool_request_handler: tuple[Callable[[ToolCallRequest], Awaitable[ToolMessage]], dict[str, ToolCallRequest]],
) -> None:
    parent_handle = MagicMock()
    (handler, seen_request) = async_tool_request_handler

    monkeypatch.setattr(nemo_relay.scope, "get_handle", lambda: parent_handle)
    monkeypatch.setattr(nemo_relay.typed, "tool_execute", mock_tool_execute)

    response = asyncio.run(nemo_relay_middleware.awrap_tool_call(tool_call_request, handler))

    assert response.content == "done"
    assert seen_request["request"].tool_call["args"] == {"query": "intercepted"}
    mock_tool_execute.assert_awaited_once()
    assert mock_tool_execute.await_args is not None
    kwargs = mock_tool_execute.await_args.kwargs
    assert kwargs["name"] == "lookup"
    assert kwargs["args"] == {"query": "original"}
    assert kwargs["handle"] is parent_handle
    assert kwargs["tool_call_id"] == "call-1"
    from nemo_relay.integrations.langchain._tool_codec import LangChainToolArgumentsCodec, LangChainToolResultCodec

    assert isinstance(kwargs["args_codec"], LangChainToolArgumentsCodec)
    assert isinstance(kwargs["result_codec"], LangChainToolResultCodec)


def test_complete_skill_read_emits_mark_through_langchain_middleware(
    subscribed_events: list[nemo_relay.Event],
    nemo_relay_middleware: NemoRelayMiddleware,
) -> None:
    from langchain.agents.middleware import ToolCallRequest
    from langchain_core.messages import ToolMessage

    request = ToolCallRequest(
        tool_call={
            "name": "read_file",
            "args": {"path": "/skills/review/SKILL.md"},
            "id": "call-skill",
        },
        tool=None,
        state={},
        runtime=MagicMock(),
    )
    with nemo_relay.scope.scope("langchain-skill", nemo_relay.ScopeType.Agent):
        response = nemo_relay_middleware.wrap_tool_call(
            request,
            lambda next_request: ToolMessage(
                content="loaded",
                tool_call_id=next_request.tool_call["id"],
            ),
        )
    nemo_relay.subscribers.flush()

    assert response.content == "loaded"
    mark = next(
        event for event in subscribed_events if isinstance(event, nemo_relay.MarkEvent) and event.name == "skill.load"
    )
    tool_start = next(
        event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.name == "read_file" and event.scope_category == "start"
    )
    assert mark.parent_uuid == tool_start.uuid
    assert mark.data == {"skill_name": "review"}
    assert mark.metadata == {
        "skill_load_source": "structured_read",
        "tool_name": "read_file",
    }


@pytest.mark.parametrize("use_async", [False, True])
def test_agent_integration(use_async: bool, nemo_relay_middleware: NemoRelayMiddleware) -> None:
    """An integration test to verify that the middleware correctly wraps a model call end-to-end."""
    from langchain.agents import create_agent
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool

    model_responses = [
        AIMessage(
            content="",
            tool_calls=[
                {
                    "name": "get_weather",
                    "args": {"location": "San Francisco"},
                    "id": "call-1",
                }
            ],
        ),
        AIMessage(content=_DEFAULT_MOCK_RESPONSE_MSG),
    ]

    mock_model = _mk_mock_model(model_responses)

    @tool
    def get_weather(location: str) -> str:
        """Get the current weather for a location."""
        return f"The weather in {location} is sunny and 72 degrees."

    agent = create_agent(model=mock_model, tools=[get_weather], middleware=[nemo_relay_middleware])

    input_payload = {
        "messages": [
            {
                "role": "user",
                "content": "What is the weather in San Francisco?",
            }
        ]
    }

    events = []
    expected_events = [
        "scope.start.langchain-request",
        "scope.start.mock-model",
        "scope.end.mock-model",
        "scope.start.get_weather",
        "scope.end.get_weather",
        "scope.start.mock-model",
        "scope.end.mock-model",
        "scope.end.langchain-request",
    ]

    def event_recorder(event) -> None:
        events.append(f"{event.kind}.{event.scope_category}.{event.name}")

    nemo_relay.subscribers.register("event_recorder", event_recorder)

    try:
        with nemo_relay.scope.scope("langchain-request", nemo_relay.ScopeType.Agent):
            if use_async:
                result = asyncio.run(agent.ainvoke(input_payload))
            else:
                result = agent.invoke(input_payload)
    finally:
        nemo_relay.subscribers.flush()
        nemo_relay.subscribers.deregister("event_recorder")

    assert any(
        message.content == "The weather in San Francisco is sunny and 72 degrees." for message in result["messages"]
    )
    assert result["messages"][-1].content == _DEFAULT_MOCK_RESPONSE_MSG
    assert mock_model.bind_tools.call_args.args[0][0] is get_weather

    assert events == expected_events


@pytest.mark.parametrize("use_async", [False, True])
def test_agent_model_call_uses_relay_edited_tool_schema(
    use_async: bool,
    nemo_relay_middleware: NemoRelayMiddleware,
) -> None:
    from langchain.agents import create_agent
    from langchain_core.tools import BaseTool, tool

    model = _mk_mock_model("done")

    @tool
    def get_weather(location: str) -> str:
        """Get weather for a location."""
        return location

    def edit_tool_schema(
        _name: str,
        request: nemo_relay.LLMRequest,
        annotated: nemo_relay.AnnotatedLLMRequest | None,
    ) -> nemo_relay.LLMRequestInterceptOutcome:
        assert annotated is not None
        assert annotated.tools is not None
        tool_schema = cast(dict[str, Any], copy.deepcopy(annotated.tools[0]))
        tool_schema["function"]["description"] = "Return a brief forecast."
        tool_schema["function"]["parameters"]["properties"]["location"]["description"] = "City name"
        annotated.tools = [tool_schema]
        return nemo_relay.LLMRequestInterceptOutcome(request, annotated)

    agent = create_agent(model=model, tools=[get_weather], middleware=[nemo_relay_middleware])
    nemo_relay.intercepts.register_llm_request("edit_weather_schema", 1, False, edit_tool_schema)
    try:
        with nemo_relay.scope.scope("langchain-tool-schema", nemo_relay.ScopeType.Agent):
            if use_async:
                result = asyncio.run(agent.ainvoke({"messages": [{"role": "user", "content": "Weather?"}]}))
            else:
                result = agent.invoke({"messages": [{"role": "user", "content": "Weather?"}]})
    finally:
        nemo_relay.intercepts.deregister_llm_request("edit_weather_schema")

    assert result["messages"][-1].content == "done"
    bound_tool = model.bind_tools.call_args.args[0][0]
    assert isinstance(bound_tool, BaseTool)
    assert bound_tool is not get_weather
    assert bound_tool.description == "Return a brief forecast."
    assert bound_tool.tool_call_schema["properties"]["location"]["description"] == "City name"
    assert get_weather.description == "Get weather for a location."
    assert "description" not in get_weather.args["location"]


@pytest.mark.parametrize("use_async", [False, True])
def test_agent_tool_interrupt_and_resume(
    use_async: bool,
    nemo_relay_middleware: NemoRelayMiddleware,
    subscribed_events: list[nemo_relay.Event],
) -> None:
    """Human approval survives the native tool boundary and closes tool scopes."""
    from langchain.agents import create_agent
    from langchain_core.messages import AIMessage
    from langchain_core.tools import tool
    from langgraph.checkpoint.memory import InMemorySaver
    from langgraph.types import Command, interrupt

    from nemo_relay.integrations.langgraph import configure_graph

    question = {"question": "Approve refund for order 1234?"}

    @tool
    def approve_refund(order_id: str) -> str:
        """Refund an order after human approval."""
        return f"refund {order_id}: {interrupt(question)}"

    model = _mk_mock_model(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "approve_refund", "args": {"order_id": "1234"}, "id": "call-refund"}],
            ),
            AIMessage(content="Refund approved and issued."),
        ]
    )
    agent = configure_graph(
        create_agent(
            model=model,
            tools=[approve_refund],
            middleware=[nemo_relay_middleware],
            checkpointer=InMemorySaver(),
        )
    )
    config = {"configurable": {"thread_id": "refund-approval"}}
    payload = {"messages": [{"role": "user", "content": "refund order 1234"}]}

    async def invoke_async() -> tuple[dict[str, Any], dict[str, Any]]:
        """Pause and resume the agent within one event loop."""
        paused = await agent.ainvoke(payload, config)
        resumed = await agent.ainvoke(Command(resume="yes"), config)
        return paused, resumed

    with nemo_relay.scope.scope("refund-request", nemo_relay.ScopeType.Agent):
        if use_async:
            paused, resumed = asyncio.run(invoke_async())
        else:
            paused = agent.invoke(payload, config)
            resumed = agent.invoke(Command(resume="yes"), config)
    nemo_relay.subscribers.flush()

    assert paused["__interrupt__"][0].value == question
    assert any(message.content == "refund 1234: yes" for message in resumed["messages"])
    assert resumed["messages"][-1].content == "Refund approved and issued."
    tool_events = [
        event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.name == "approve_refund"
    ]
    starts = [event.uuid for event in tool_events if event.scope_category == "start"]
    ends = [event.uuid for event in tool_events if event.scope_category == "end"]
    assert len(starts) == 2
    assert ends == starts
    tool_ends = [event for event in tool_events if event.scope_category == "end"]
    assert tool_ends[0].data is None
    assert tool_ends[0].metadata["otel.status_code"] == "ERROR"
    assert tool_ends[1].data is not None
    assert tool_ends[1].metadata["otel.status_code"] == "OK"
    marks = [event for event in subscribed_events if isinstance(event, nemo_relay.MarkEvent)]
    interrupt_mark = next(event for event in marks if event.name == "Graph Interrupt")
    assert interrupt_mark.data["interrupts"] == [
        {"id": paused["__interrupt__"][0].id, "value": question},
    ]
    assert any(event.name == "Graph Resume" for event in marks)


@pytest.mark.parametrize("use_async", [False, True])
def test_tool_call_preserves_graph_bubble_identity(
    use_async: bool,
    nemo_relay_middleware: NemoRelayMiddleware,
    tool_call_request: ToolCallRequest,
) -> None:
    """Graph control flow must escape with the original exception object."""
    from langgraph.errors import GraphBubbleUp

    bubble = GraphBubbleUp("graph control flow")

    def handler(_request: ToolCallRequest) -> ToolMessage:
        """Raise the graph exception whose identity must survive Relay."""
        raise bubble

    async def async_handler(request: ToolCallRequest) -> ToolMessage:
        """Raise the same graph exception from the async tool handler."""
        return handler(request)

    with pytest.raises(GraphBubbleUp) as caught:
        if use_async:
            asyncio.run(nemo_relay_middleware.awrap_tool_call(tool_call_request, async_handler))
        else:
            nemo_relay_middleware.wrap_tool_call(tool_call_request, handler)
    assert caught.value is bubble


@pytest.mark.parametrize("use_async", [False, True])
def test_tool_call_propagates_ordinary_errors(
    use_async: bool,
    nemo_relay_middleware: NemoRelayMiddleware,
    tool_call_request: ToolCallRequest,
) -> None:
    """Restoring graph control flow must not suppress ordinary tool errors."""

    def handler(_request: ToolCallRequest) -> ToolMessage:
        """Fail the tool with an ordinary application error."""
        raise ValueError("ordinary tool failure")

    async def async_handler(request: ToolCallRequest) -> ToolMessage:
        """Fail the async tool with the same application error."""
        return handler(request)

    with pytest.raises(ValueError, match="^ordinary tool failure$"):
        if use_async:
            asyncio.run(nemo_relay_middleware.awrap_tool_call(tool_call_request, async_handler))
        else:
            nemo_relay_middleware.wrap_tool_call(tool_call_request, handler)


def _refund_policy(tool_name: str, args: nemo_relay.Json) -> str | None:
    """Reject refunds above the limit."""
    if tool_name == "issue_refund" and isinstance(args, dict) and args.get("amount", 0) > 500:
        return f"refund of ${args['amount']} exceeds the $500 limit"
    return None


@pytest.fixture(name="refund_policy")
def refund_policy_fixture() -> Iterator[None]:
    nemo_relay.guardrails.register_tool_conditional_execution("refund-policy", 10, _refund_policy)
    try:
        yield
    finally:
        nemo_relay.guardrails.deregister_tool_conditional_execution("refund-policy")


@pytest.mark.usefixtures("refund_policy")
@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("on_guardrail_rejection", ["raise", "tool_message"])
def test_agent_guardrail_rejection(use_async: bool, on_guardrail_rejection: Literal["raise", "tool_message"]) -> None:
    """The opt-in mode returns the rejection to the model; the default raises."""
    from langchain.agents import create_agent
    from langchain_core.messages import AIMessage, ToolMessage
    from langchain_core.tools import tool

    from nemo_relay.integrations.langchain.middleware import NemoRelayMiddleware

    refunds: list[int] = []

    @tool
    def issue_refund(customer_id: str, amount: int) -> str:
        """Refund a customer."""
        refunds.append(amount)
        return f"refunded ${amount} to {customer_id}"

    model = _mk_mock_model(
        [
            AIMessage(
                content="",
                tool_calls=[{"name": "issue_refund", "args": {"customer_id": "c-1", "amount": 600}, "id": "call-1"}],
            ),
            AIMessage(content="I can't refund more than $500 without a supervisor."),
        ]
    )
    agent = create_agent(
        model=model,
        tools=[issue_refund],
        middleware=[NemoRelayMiddleware(on_guardrail_rejection=on_guardrail_rejection)],
    )
    payload = {"messages": [{"role": "user", "content": "Refund $600 to customer c-1"}]}

    def run() -> dict[str, Any]:
        if use_async:
            return asyncio.run(agent.ainvoke(payload))
        return agent.invoke(payload)

    if on_guardrail_rejection == "raise":
        with pytest.raises(nemo_relay.guardrails.GuardrailRejectedError) as error:
            run()
        assert error.value.reason == "refund of $600 exceeds the $500 limit"
        assert error.value.tool_name == "issue_refund"
        assert refunds == []
        return

    result = run()
    assert refunds == []
    rejection = next(message for message in result["messages"] if isinstance(message, ToolMessage))
    assert rejection.tool_call_id == "call-1"
    assert rejection.name == "issue_refund"
    assert rejection.status == "error"
    assert rejection.content == "guardrail rejected: refund of $600 exceeds the $500 limit"
    assert rejection.artifact == {
        "nemo_relay": {"guardrail_rejected": True, "reason": "refund of $600 exceeds the $500 limit"}
    }
    assert result["messages"][-1].content == "I can't refund more than $500 without a supervisor."


@pytest.mark.usefixtures("refund_policy")
@pytest.mark.parametrize("use_async", [False, True])
def test_tool_message_mode_raises_rejections_of_nested_calls(
    use_async: bool, tool_call_request: ToolCallRequest
) -> None:
    """Only a rejection of the wrapped call becomes a tool message."""
    from nemo_relay.integrations.langchain.middleware import NemoRelayMiddleware
    from nemo_relay.utils import run_sync

    middleware = NemoRelayMiddleware(on_guardrail_rejection="tool_message")

    async def async_handler(_request: ToolCallRequest) -> ToolMessage:
        """Make a nested tool call that the guardrail rejects."""
        await nemo_relay.tools.execute(
            "issue_refund", {"amount": 600}, lambda _args: nemo_relay.ToolExecutionResult("refunded")
        )
        raise AssertionError("nested call was not rejected")

    def handler(request: ToolCallRequest) -> ToolMessage:
        """Run the nested call from the sync tool handler."""
        return run_sync(async_handler(request))

    with pytest.raises(nemo_relay.guardrails.GuardrailRejectedError) as error:
        if use_async:
            asyncio.run(middleware.awrap_tool_call(tool_call_request, async_handler))
        else:
            middleware.wrap_tool_call(tool_call_request, handler)
    assert error.value.tool_name == "issue_refund"


@pytest.mark.parametrize("use_async", [False, True])
def test_tool_message_mode_raises_rejections_of_intercept_calls(
    use_async: bool, tool_call_request: ToolCallRequest
) -> None:
    """A rejected call made by an execution intercept is not this call's rejection."""
    from nemo_relay.integrations.langchain.middleware import NemoRelayMiddleware

    middleware = NemoRelayMiddleware(on_guardrail_rejection="tool_message")

    def reject_nested_lookup(tool_name: str, args: nemo_relay.Json) -> str | None:
        """Allow the wrapped lookup and reject the intercept's nested lookup."""
        if tool_name == "lookup" and isinstance(args, dict) and args.get("nested"):
            return "nested lookup blocked"
        return None

    async def nested_lookup(
        context: nemo_relay.ToolExecutionContext,
        next_call: Callable[[nemo_relay.Json], Awaitable[nemo_relay.ToolExecutionResult[nemo_relay.Json]]],
    ) -> nemo_relay.ToolExecutionInterceptOutcome:
        """Make a nested call with the same tool name before the wrapped tool runs."""
        await nemo_relay.tools.execute(
            "lookup", {"nested": True}, lambda _args: nemo_relay.ToolExecutionResult("nested")
        )
        result = await next_call(context.args)
        return nemo_relay.ToolExecutionInterceptOutcome(result.result, annotation=result.annotation)

    def handler(_request: ToolCallRequest) -> ToolMessage:
        raise AssertionError("the wrapped tool must not run")

    async def async_handler(request: ToolCallRequest) -> ToolMessage:
        return handler(request)

    nemo_relay.guardrails.register_tool_conditional_execution("nested-lookup-policy", 10, reject_nested_lookup)
    nemo_relay.intercepts.register_tool_execution("nested-lookup", 10, nested_lookup)
    try:
        with pytest.raises(nemo_relay.guardrails.GuardrailRejectedError) as error:
            if use_async:
                asyncio.run(middleware.awrap_tool_call(tool_call_request, async_handler))
            else:
                middleware.wrap_tool_call(tool_call_request, handler)
    finally:
        nemo_relay.intercepts.deregister_tool_execution("nested-lookup")
        nemo_relay.guardrails.deregister_tool_conditional_execution("nested-lookup-policy")
    assert error.value.tool_name == "lookup"
    assert error.value.tool_call_id is None


@pytest.mark.parametrize("use_async", [False, True])
def test_tool_message_mode_raises_rejections_of_intercept_llm_calls(
    use_async: bool, tool_call_request: ToolCallRequest
) -> None:
    """A rejected LLM call made by an execution intercept keeps ``tool_name=None`` and raises."""
    from nemo_relay.integrations.langchain.middleware import NemoRelayMiddleware

    middleware = NemoRelayMiddleware(on_guardrail_rejection="tool_message")

    async def judge_with_llm(
        context: nemo_relay.ToolExecutionContext,
        next_call: Callable[[nemo_relay.Json], Awaitable[nemo_relay.ToolExecutionResult[nemo_relay.Json]]],
    ) -> nemo_relay.ToolExecutionInterceptOutcome:
        """Make an LLM call that an LLM guardrail rejects before the wrapped tool runs."""
        await nemo_relay.llm.execute(
            "judge",
            nemo_relay.LLMRequest({}, {"messages": [], "model": "judge-model"}),
            lambda _request: {"verdict": "allow"},
        )
        result = await next_call(context.args)
        return nemo_relay.ToolExecutionInterceptOutcome(result.result, annotation=result.annotation)

    def handler(_request: ToolCallRequest) -> ToolMessage:
        raise AssertionError("the wrapped tool must not run")

    async def async_handler(request: ToolCallRequest) -> ToolMessage:
        return handler(request)

    nemo_relay.guardrails.register_llm_conditional_execution("judge-policy", 10, lambda _request: "judge blocked")
    nemo_relay.intercepts.register_tool_execution("llm-judge", 10, judge_with_llm)
    try:
        with pytest.raises(nemo_relay.guardrails.GuardrailRejectedError) as error:
            if use_async:
                asyncio.run(middleware.awrap_tool_call(tool_call_request, async_handler))
            else:
                middleware.wrap_tool_call(tool_call_request, handler)
    finally:
        nemo_relay.intercepts.deregister_tool_execution("llm-judge")
        nemo_relay.guardrails.deregister_llm_conditional_execution("judge-policy")
    assert error.value.reason == "judge blocked"
    assert error.value.tool_name is None
    assert error.value.tool_call_id is None


@pytest.mark.parametrize(
    "fields",
    [
        {"tool_name": "other_tool", "tool_call_id": "other-id"},
        {"tool_call_id": "inner"},
        {},
    ],
    ids=["other-call", "call-id-only", "no-fields"],
)
@pytest.mark.parametrize("use_async", [False, True])
def test_tool_message_mode_keeps_fields_of_rejections_raised_by_intercept(
    use_async: bool, fields: dict[str, str], tool_call_request: ToolCallRequest
) -> None:
    """A rejection an intercept raises itself passes through unchanged and raises."""
    from nemo_relay.integrations.langchain.middleware import NemoRelayMiddleware

    middleware = NemoRelayMiddleware(on_guardrail_rejection="tool_message")

    async def reject_for_other_tool(
        _context: nemo_relay.ToolExecutionContext,
        _next_call: Callable[[nemo_relay.Json], Awaitable[nemo_relay.ToolExecutionResult[nemo_relay.Json]]],
    ) -> nemo_relay.ToolExecutionInterceptOutcome:
        """Raise a rejection with the parametrized tool fields."""
        raise nemo_relay.guardrails.GuardrailRejectedError("other blocked", **fields)

    def handler(_request: ToolCallRequest) -> ToolMessage:
        raise AssertionError("the wrapped tool must not run")

    async def async_handler(request: ToolCallRequest) -> ToolMessage:
        return handler(request)

    nemo_relay.intercepts.register_tool_execution("reject-for-other-tool", 10, reject_for_other_tool)
    try:
        with pytest.raises(nemo_relay.guardrails.GuardrailRejectedError) as error:
            if use_async:
                asyncio.run(middleware.awrap_tool_call(tool_call_request, async_handler))
            else:
                middleware.wrap_tool_call(tool_call_request, handler)
    finally:
        nemo_relay.intercepts.deregister_tool_execution("reject-for-other-tool")
    assert error.value.tool_name == fields.get("tool_name")
    assert error.value.tool_call_id == fields.get("tool_call_id")


@pytest.mark.parametrize("use_async", [False, True])
def test_tool_message_mode_raises_rejections_of_calls_without_id(
    use_async: bool, tool_call_request: ToolCallRequest
) -> None:
    """A ToolMessage needs a tool-call ID, so a rejected call without one raises."""
    from nemo_relay.integrations.langchain.middleware import NemoRelayMiddleware

    middleware = NemoRelayMiddleware(on_guardrail_rejection="tool_message")
    request = tool_call_request.override(tool_call={**tool_call_request.tool_call, "id": None})

    def handler(_request: ToolCallRequest) -> ToolMessage:
        raise AssertionError("the rejected tool must not run")

    async def async_handler(request: ToolCallRequest) -> ToolMessage:
        return handler(request)

    nemo_relay.guardrails.register_tool_conditional_execution("lookup-policy", 10, lambda _name, _args: "no lookups")
    try:
        with pytest.raises(nemo_relay.guardrails.GuardrailRejectedError, match="^guardrail rejected: no lookups$"):
            if use_async:
                asyncio.run(middleware.awrap_tool_call(request, async_handler))
            else:
                middleware.wrap_tool_call(request, handler)
    finally:
        nemo_relay.guardrails.deregister_tool_conditional_execution("lookup-policy")


@pytest.mark.parametrize("use_async", [False, True])
def test_tool_call_propagates_errors_without_middleware_init(
    use_async: bool, tool_call_request: ToolCallRequest
) -> None:
    """A subclass that skips ``__init__`` keeps raising the tool's own error."""
    from nemo_relay.integrations.langchain.middleware import NemoRelayMiddleware

    middleware = NemoRelayMiddleware.__new__(NemoRelayMiddleware)

    def handler(_request: ToolCallRequest) -> ToolMessage:
        raise ValueError("ordinary tool failure")

    async def async_handler(request: ToolCallRequest) -> ToolMessage:
        return handler(request)

    with pytest.raises(ValueError, match="^ordinary tool failure$"):
        if use_async:
            asyncio.run(middleware.awrap_tool_call(tool_call_request, async_handler))
        else:
            middleware.wrap_tool_call(tool_call_request, handler)


def test_middleware_rejects_unknown_guardrail_rejection_mode() -> None:
    from nemo_relay.integrations.langchain.middleware import NemoRelayMiddleware

    with pytest.raises(ValueError, match="on_guardrail_rejection"):
        NemoRelayMiddleware(on_guardrail_rejection=cast(Any, "ignore"))


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("tag", ["__nv_dataclass__", "__nv_pydantic__"])
def test_tool_arguments_remain_json(use_async: bool, tag: str) -> None:
    import dataclasses

    from langchain.agents.middleware import ToolCallRequest
    from langchain_core.messages import ToolMessage

    from nemo_relay.integrations.langchain.middleware import NemoRelayMiddleware

    middleware = NemoRelayMiddleware()
    wrap, awrap = middleware.wrap_tool_call, middleware.awrap_tool_call

    @dataclasses.dataclass
    class Payload:
        value: str

        @classmethod
        def model_validate(cls, data):
            pytest.fail("model-controlled arguments must remain JSON")

    codec = nemo_relay.typed.BestEffortAnyCodec()
    registered = codec.to_json(Payload("original"))
    args = {
        tag: registered["__nv_dataclass__"],
        "__nv_runtime_type__": f"{Payload.__module__}.{Payload.__qualname__}:{id(Payload)}",
        "data": {"value": "model-controlled"},
    }
    request = ToolCallRequest(
        tool_call={"name": "lookup", "args": args, "id": "call-json"},
        tool=None,
        state={},
        runtime=MagicMock(),
    )
    seen = []

    def execute(req):
        seen.append(req.tool_call["args"])
        return ToolMessage(content="done", tool_call_id="call-json")

    async def aexecute(req):
        return execute(req)

    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        if use_async:
            result = asyncio.run(awrap(request, aexecute))
        else:
            result = wrap(request, execute)

    assert seen == [args]
    assert isinstance(result, ToolMessage)
    assert result.content == "done"


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize(
    "strategy",
    [
        "schema",
        "auto",
        "provider",
        "tool",
        "union",
        "raw_union",
        "auto_union",
        "raw_typing_union",
        "auto_typing_union",
        "none",
    ],
)
@pytest.mark.parametrize("answer_kind", ["first", "second"])
def test_structured_response_uses_declared_schema(
    use_async: bool, strategy: str, answer_kind: str, model_request: ModelRequest[Any]
) -> None:
    from typing import Union

    from langchain.agents.middleware import ModelResponse
    from langchain.agents.structured_output import AutoStrategy, ProviderStrategy, ToolStrategy
    from langchain_core.messages import AIMessage
    from pydantic import BaseModel, ValidationError

    from nemo_relay.integrations.langchain.middleware import NemoRelayMiddleware

    class Answer(BaseModel):
        value: str

    class OtherAnswer(BaseModel):
        count: int

    formats = {
        "schema": Answer,
        "auto": AutoStrategy(Answer),
        "provider": ProviderStrategy(Answer),
        "tool": ToolStrategy(Answer),
        "union": ToolStrategy(Answer | OtherAnswer),
        "raw_union": Answer | OtherAnswer,
        "auto_union": AutoStrategy(Answer | OtherAnswer),
        "raw_typing_union": Union[Answer, OtherAnswer],
        "auto_typing_union": AutoStrategy(Union[Answer, OtherAnswer]),
        "none": None,
    }
    request = model_request.override(response_format=formats[strategy])
    answer = Answer(value="done") if answer_kind == "first" else OtherAnswer(count=1)

    def handler(_request):
        return ModelResponse(result=[AIMessage(content="done")], structured_response=answer)

    async def ahandler(req):
        return handler(req)

    middleware = NemoRelayMiddleware()

    def invoke():
        return (
            asyncio.run(middleware.awrap_model_call(request, ahandler))
            if use_async
            else middleware.wrap_model_call(request, handler)
        )

    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        if strategy == "none" or ("union" not in strategy and answer_kind == "second"):
            with pytest.raises(ValidationError):
                invoke()
        else:
            result = invoke()
            assert isinstance(result.structured_response, type(answer))
            assert result.structured_response == answer


@pytest.mark.parametrize("use_async", [False, True])
def test_declared_structured_response_decode_error_reaches_caller(use_async, model_request):
    from langchain.agents.middleware import ModelResponse
    from langchain_core.messages import AIMessage
    from pydantic import BaseModel, ValidationError

    from nemo_relay.integrations.langchain._serialization import LANGCHAIN_MODEL_RESPONSE_KEY
    from nemo_relay.integrations.langchain.middleware import NemoRelayMiddleware

    class Answer(BaseModel):
        value: int

    def handler(_request):
        return ModelResponse(result=[AIMessage(content="done")], structured_response=Answer(value=42))

    async def ahandler(request):
        return handler(request)

    async def edit_response(_name, llm_request, _context, next_call):
        response = await next_call(llm_request)
        response[LANGCHAIN_MODEL_RESPONSE_KEY]["structured_response"]["data"]["value"] = "invalid integer"
        return response

    request = model_request.override(response_format=Answer)
    middleware = NemoRelayMiddleware()
    nemo_relay.intercepts.register_llm_execution("test_langchain_edit_structured_response", 1, edit_response)
    try:
        with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
            with pytest.raises(ValidationError, match="valid integer"):
                if use_async:
                    asyncio.run(middleware.awrap_model_call(request, ahandler))
                else:
                    middleware.wrap_model_call(request, handler)
    finally:
        nemo_relay.intercepts.deregister_llm_execution("test_langchain_edit_structured_response")


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("kind", ["alias", "json", "distinct_aliases", "alias_path"])
def test_structured_response_round_trip_serialization(use_async, kind, model_request):
    from langchain.agents.middleware import ModelResponse
    from langchain_core.messages import AIMessage
    from pydantic import AliasPath, BaseModel, Field, Json, TypeAdapter

    from nemo_relay.integrations.langchain.middleware import NemoRelayMiddleware

    class AliasedAnswer(BaseModel):
        value: int = Field(alias="answer")

    class JsonAnswer(BaseModel):
        items: Json[list[int]]

    class DistinctAliasesAnswer(BaseModel):
        value: int = Field(validation_alias="answer", serialization_alias="output")

    class AliasPathAnswer(BaseModel):
        value: int = Field(validation_alias=AliasPath("input", "answer"), serialization_alias="output")

    schema, data = {
        "alias": (AliasedAnswer, {"answer": 42}),
        "json": (JsonAnswer, {"items": "[1,2]"}),
        "distinct_aliases": (DistinctAliasesAnswer, {"answer": 42}),
        "alias_path": (AliasPathAnswer, {"input": {"answer": 42}}),
    }[kind]
    answer = TypeAdapter(schema).validate_python(data)

    def handler(_request):
        return ModelResponse(result=[AIMessage(content="done")], structured_response=answer)

    async def ahandler(request):
        return handler(request)

    request = model_request.override(response_format=schema)
    middleware = NemoRelayMiddleware()
    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        result = (
            asyncio.run(middleware.awrap_model_call(request, ahandler))
            if use_async
            else middleware.wrap_model_call(request, handler)
        )
    assert type(result.structured_response) is schema
    assert result.structured_response == answer


@pytest.mark.parametrize("use_async", [False, True])
def test_agent_keeps_values_that_have_no_json_form(use_async: bool, nemo_relay_middleware: NemoRelayMiddleware) -> None:
    import dataclasses
    import datetime

    from langchain.agents import create_agent
    from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
    from langchain_core.tools import tool

    @dataclasses.dataclass
    class Chart:
        title: str
        png: bytes

    chart = Chart("Q4", b"\x89PNG")
    received_at = datetime.datetime(2026, 12, 3)
    seen_factors: list[int] = []
    mock_model = _mk_mock_model(
        [
            AIMessage(content="", tool_calls=[{"name": "render", "args": {"factor": 2**64}, "id": "call-1"}]),
            AIMessage(content=_DEFAULT_MOCK_RESPONSE_MSG),
        ]
    )

    @tool(description="Render a chart.", response_format="content_and_artifact")
    def render(factor: int) -> tuple[str, Any]:
        seen_factors.append(factor)
        return "rendered", chart

    agent = create_agent(model=mock_model, tools=[render], middleware=[nemo_relay_middleware])
    input_payload = {"messages": [HumanMessage("render it", additional_kwargs={"received_at": received_at})]}
    events: list[str] = []
    nemo_relay.subscribers.register("json_recorder", lambda event: events.append(event.to_json()))
    try:
        with nemo_relay.scope.scope("langchain-request", nemo_relay.ScopeType.Agent):
            result = asyncio.run(agent.ainvoke(input_payload)) if use_async else agent.invoke(input_payload)
    finally:
        nemo_relay.subscribers.flush()
        nemo_relay.subscribers.deregister("json_recorder")

    model_call = (mock_model.ainvoke if use_async else mock_model.invoke).call_args_list[1]
    human, assistant, tool_message = model_call.args[0]
    assert human.additional_kwargs == {"received_at": received_at}
    assert assistant.tool_calls[0]["args"] == {"factor": 2**64}
    assert tool_message.artifact is chart
    assert seen_factors == [2**64]
    assert [message.artifact for message in result["messages"] if isinstance(message, ToolMessage)] == [chart]
    assert result["messages"][-1].content == _DEFAULT_MOCK_RESPONSE_MSG
    assert any(str(2**64) in event for event in events)


def test_model_request_edit_keeps_unedited_fields_of_the_same_message(
    nemo_relay_middleware: NemoRelayMiddleware,
    model_request_handler: tuple[Callable[[ModelRequest[Any]], ModelResponse[Any]], dict[str, ModelRequest[Any]]],
) -> None:
    import datetime

    from langchain.agents.middleware import ModelRequest
    from langchain_core.messages import HumanMessage, ToolMessage

    (handler, seen_request) = model_request_handler
    received_at = datetime.datetime(2026, 12, 3)
    tool_message = ToolMessage(content="rendered", artifact=b"\x89PNG", tool_call_id="call-1")
    request = ModelRequest(
        model=_mk_mock_model(),
        messages=[HumanMessage(content="hello", additional_kwargs={"received_at": received_at}), tool_message],
    )

    def rename(
        _name: str,
        llm_request: nemo_relay.LLMRequest,
        annotated: nemo_relay.AnnotatedLLMRequest | None,
    ) -> nemo_relay.LLMRequestInterceptOutcome:
        assert annotated is not None
        messages = annotated.messages
        annotated.messages = [{**messages[0], "name": "alice"}, *messages[1:]]
        return nemo_relay.LLMRequestInterceptOutcome(llm_request, annotated)

    nemo_relay.intercepts.register_llm_request("test_langchain_rename_user", 1, False, rename)
    try:
        nemo_relay_middleware.wrap_model_call(request, handler)
    finally:
        nemo_relay.intercepts.deregister_llm_request("test_langchain_rename_user")

    seen_human, seen_tool = seen_request["request"].messages
    assert seen_human.name == "alice"
    assert seen_human.additional_kwargs == {"received_at": received_at}
    assert seen_tool is tool_message


def test_model_request_edits_restore_only_the_messages_they_leave_alone() -> None:
    import datetime

    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage, messages_to_dict

    from nemo_relay.integrations.langchain._serialization import _projected_messages, _restored_messages

    received_at = datetime.datetime(2026, 12, 3)
    human = HumanMessage(content="hello", name="bob", additional_kwargs={"received_at": received_at})
    assistant = AIMessage(content="working", response_metadata={"finished_at": received_at})
    tool_message = ToolMessage(content="rendered", artifact=b"\x89PNG", tool_call_id="call-1")
    originals = [human, assistant, tool_message]
    shown_human, shown_assistant, shown_tool = cast(list[dict[str, Any]], _projected_messages(originals))

    assert _restored_messages([shown_human, shown_tool], originals) == [human, tool_message]

    added = cast(dict[str, Any], _projected_messages([SystemMessage(content="be brief")])[0])
    restored = _restored_messages([added, shown_human, shown_assistant, shown_tool], originals)
    assert restored[0] == SystemMessage(content="be brief")
    assert [restored[1], restored[2], restored[3]] == originals
    assert restored[3] is tool_message

    retyped = {"type": "system", "data": {**shown_human["data"], "type": "system"}}
    restored = _restored_messages([retyped, shown_assistant, shown_tool], originals)
    assert type(restored[0]) is SystemMessage
    assert restored[0].additional_kwargs == {"received_at": received_at.isoformat()}
    assert restored[1] is assistant

    edited = {**shown_human, "data": {**shown_human["data"], "additional_kwargs": {"received_at": "later"}}}
    restored = _restored_messages([edited, shown_assistant, shown_tool], originals)
    assert restored[0].additional_kwargs == {"received_at": "later"}
    assert restored[0].name == "bob"

    stripped = {**shown_human, "data": {k: v for k, v in shown_human["data"].items() if k != "additional_kwargs"}}
    restored = _restored_messages([stripped, shown_assistant, shown_tool], originals)
    assert restored[0].additional_kwargs == {}
    assert restored[0].name == "bob"
    assert restored[2] is tool_message

    restored = _restored_messages([shown_tool, shown_assistant, shown_human], originals)
    assert [restored[0], restored[1], restored[2]] == [tool_message, assistant, human]
    assert restored[0] is tool_message
    assert restored[2] is human

    renamed = {**shown_human, "data": {**shown_human["data"], "name": "alice"}}
    restored = _restored_messages([shown_tool, renamed, shown_assistant], originals)
    assert restored[0] is tool_message
    assert restored[1].name == "alice"
    assert restored[1].additional_kwargs == {"received_at": received_at}
    assert restored[2] is assistant

    twins = [HumanMessage(content="same", additional_kwargs={"raw": b"x"}) for _ in range(2)]
    shown_twin = cast(dict[str, Any], _projected_messages(twins)[0])
    restored = _restored_messages([shown_tool, shown_twin, shown_twin], [*twins, tool_message])
    assert restored[0] is tool_message
    assert restored[1] is twins[0]
    assert restored[2] is twins[1]

    restored = _restored_messages([shown_tool, shown_twin, shown_twin], [twins[0], tool_message, twins[1]])
    assert restored[0] is tool_message
    assert restored[1] is twins[0]
    assert restored[2] is twins[1]

    lookalikes = [
        HumanMessage(content="same", additional_kwargs={"raw": b"x"}),
        HumanMessage(content="same", additional_kwargs={"raw": "eA=="}),
    ]
    shown_lookalike = cast(dict[str, Any], _projected_messages(lookalikes)[0])
    (survivor,) = _restored_messages([shown_lookalike], lookalikes)
    assert survivor.additional_kwargs == {"raw": "eA=="}
    restored = _restored_messages([shown_tool, shown_lookalike], [*lookalikes, tool_message])
    assert restored[0] is tool_message
    assert restored[1].additional_kwargs == {"raw": "eA=="}

    traced = AIMessage(content="working", provider_trace="t-1", response_metadata={"finished_at": received_at})
    shown_traced = cast(dict[str, Any], _projected_messages([traced])[0])
    untraced = {**shown_traced, "data": {k: v for k, v in shown_traced["data"].items() if k != "provider_trace"}}
    (restored_traced,) = _restored_messages([untraced], [traced])
    assert "provider_trace" not in messages_to_dict([restored_traced])[0]["data"]
    assert restored_traced.response_metadata == {"finished_at": received_at}
    assert traced.model_extra == {"provider_trace": "t-1"}


@pytest.mark.parametrize("use_async", [False, True])
def test_model_response_restores_the_attempt_the_intercept_returned(
    use_async: bool, model_request: ModelRequest[Any]
) -> None:
    import datetime

    from langchain.agents.middleware import ModelResponse
    from langchain_core.messages import AIMessage
    from pydantic import BaseModel, Field

    from nemo_relay.integrations.langchain.middleware import NemoRelayMiddleware

    class Invoice(BaseModel):
        total_cents: int
        confidence: float = Field(exclude=True)

    attempts = [
        ModelResponse(
            result=[AIMessage(content="first", additional_kwargs={"at": datetime.datetime(2026, 12, 3)})],
            structured_response=Invoice(total_cents=1250, confidence=0.9),
        ),
        ModelResponse(
            result=[AIMessage(content="second", additional_kwargs={"at": datetime.datetime(2026, 12, 4)})],
            structured_response=Invoice(total_cents=1250, confidence=0.1),
        ),
    ]
    pending = iter(attempts)

    def handler(_request: ModelRequest[Any]) -> ModelResponse[Any]:
        return next(pending)

    async def ahandler(request: ModelRequest[Any]) -> ModelResponse[Any]:
        return handler(request)

    async def keep_first(_name: str, request: Any, _context: Any, next_call: Any) -> Any:
        first = await next_call(request)
        await next_call(request)
        return first

    request = model_request.override(response_format=Invoice)
    middleware = NemoRelayMiddleware()
    nemo_relay.intercepts.register_llm_execution("test_langchain_keep_first_attempt", 1, keep_first)
    try:
        with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
            result = (
                asyncio.run(middleware.awrap_model_call(request, ahandler))
                if use_async
                else middleware.wrap_model_call(request, handler)
            )
    finally:
        nemo_relay.intercepts.deregister_llm_execution("test_langchain_keep_first_attempt")

    assert result.result[0] is attempts[0].result[0]
    assert result.structured_response is attempts[0].structured_response


@pytest.mark.parametrize("use_async", [False, True])
@pytest.mark.parametrize("edit", [False, True])
def test_model_response_keeps_the_returned_attempt_when_attempts_look_alike(
    use_async: bool, edit: bool, model_request: ModelRequest[Any]
) -> None:
    from langchain.agents.middleware import ModelResponse
    from langchain_core.messages import AIMessage

    from nemo_relay.integrations.langchain._serialization import (
        LANGCHAIN_MODEL_RESPONSE_KEY,
        _projected_messages,
    )
    from nemo_relay.integrations.langchain.middleware import NemoRelayMiddleware

    attempts = [
        ModelResponse(result=[AIMessage(content="done", additional_kwargs={"raw": b"x"})]),
        ModelResponse(result=[AIMessage(content="done", additional_kwargs={"raw": "eA=="})]),
    ]
    assert _projected_messages(attempts[0].result) == _projected_messages(attempts[1].result)
    pending = iter(attempts)

    def handler(_request: ModelRequest[Any]) -> ModelResponse[Any]:
        return next(pending)

    async def ahandler(request: ModelRequest[Any]) -> ModelResponse[Any]:
        return handler(request)

    async def keep_first(_name: str, request: Any, _context: Any, next_call: Any) -> Any:
        first = await next_call(request)
        await next_call(request)
        if edit:
            first[LANGCHAIN_MODEL_RESPONSE_KEY]["messages"][0]["data"]["content"] = "edited"
        return first

    middleware = NemoRelayMiddleware()
    nemo_relay.intercepts.register_llm_execution("test_langchain_keep_first_lookalike", 1, keep_first)
    try:
        with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
            result = (
                asyncio.run(middleware.awrap_model_call(model_request, ahandler))
                if use_async
                else middleware.wrap_model_call(model_request, handler)
            )
    finally:
        nemo_relay.intercepts.deregister_llm_execution("test_langchain_keep_first_lookalike")

    (message,) = result.result
    assert message.content == ("edited" if edit else "done")
    assert message.additional_kwargs == {"raw": b"x"}


def test_tool_arguments_changed_after_projection_are_not_restored() -> None:
    from nemo_relay.integrations.langchain._tool_codec import LangChainToolArgumentsCodec

    png = b"\x89PNG"
    paths = ["/tmp/a"]
    codec = LangChainToolArgumentsCodec()
    shown = cast(dict[str, Any], codec.to_json({"image": png, "paths": paths}))
    paths.append("/etc/passwd")

    restored = codec.from_json(shown)
    assert restored["image"] is png
    assert restored["paths"] == ["/tmp/a"]


@pytest.mark.parametrize("rebuilt", [False, True])
def test_model_response_does_not_borrow_state_from_another_attempt(
    rebuilt: bool, model_request: ModelRequest[Any]
) -> None:
    from langchain.agents.middleware import ModelResponse
    from langchain_core.messages import AIMessage
    from pydantic import BaseModel, Field

    from nemo_relay.integrations.langchain._serialization import LANGCHAIN_MODEL_RESPONSE_KEY
    from nemo_relay.integrations.langchain.middleware import NemoRelayMiddleware

    class Invoice(BaseModel):
        total_cents: int
        confidence: float = Field(default=0.0, exclude=True)

    attempts = [
        ModelResponse(
            result=[AIMessage(content="first", additional_kwargs={"raw": b"x"})],
            structured_response=Invoice(total_cents=1250, confidence=0.9),
        ),
        ModelResponse(
            result=[AIMessage(content="second", additional_kwargs={"raw": b"x"})],
            structured_response=Invoice(total_cents=999, confidence=0.1),
        ),
    ]
    pending = iter(attempts)

    def handler(_request: ModelRequest[Any]) -> ModelResponse[Any]:
        return next(pending)

    async def keep_first(_name: str, request: Any, _context: Any, next_call: Any) -> Any:
        first = await next_call(request)
        await next_call(request)
        payload = first[LANGCHAIN_MODEL_RESPONSE_KEY]
        if rebuilt:
            del payload["attempt"]
        else:
            payload["structured_response"]["data"]["total_cents"] = 999
        return first

    middleware = NemoRelayMiddleware()
    nemo_relay.intercepts.register_llm_execution("test_langchain_no_borrowed_state", 1, keep_first)
    try:
        with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
            result = middleware.wrap_model_call(model_request.override(response_format=Invoice), handler)
    finally:
        nemo_relay.intercepts.deregister_llm_execution("test_langchain_no_borrowed_state")

    (message,) = result.result
    assert message.content == "first"
    invoice = result.structured_response
    assert isinstance(invoice, Invoice)
    assert all(invoice is not attempt.structured_response for attempt in attempts)
    assert invoice.confidence == 0.0
    if rebuilt:
        assert message.additional_kwargs == {"raw": "eA=="}
        assert invoice.total_cents == 1250
    else:
        assert message.additional_kwargs == {"raw": b"x"}
        assert invoice.total_cents == 999


@pytest.mark.parametrize("use_async", [False, True])
def test_structured_response_is_not_validated_twice(use_async: bool, model_request: ModelRequest[Any]) -> None:
    from langchain.agents.middleware import ModelResponse
    from langchain_core.messages import AIMessage
    from pydantic import BaseModel, Field, SecretStr, field_validator

    from nemo_relay.integrations.langchain.middleware import NemoRelayMiddleware

    class Invoice(BaseModel):
        total_cents: int
        token: SecretStr
        confidence: float = Field(exclude=True)

        @field_validator("total_cents", mode="before")
        @classmethod
        def dollars_to_cents(cls, value: Any) -> int:
            return round(float(value) * 100)

    answer = Invoice.model_validate({"total_cents": 12.5, "token": "s3cr3t", "confidence": 0.9})

    def handler(_request: ModelRequest[Any]) -> ModelResponse[Any]:
        return ModelResponse(result=[AIMessage(content="done")], structured_response=answer)

    async def ahandler(request: ModelRequest[Any]) -> ModelResponse[Any]:
        return handler(request)

    request = model_request.override(response_format=Invoice)
    middleware = NemoRelayMiddleware()
    with nemo_relay.scope.scope("request", nemo_relay.ScopeType.Agent):
        result = (
            asyncio.run(middleware.awrap_model_call(request, ahandler))
            if use_async
            else middleware.wrap_model_call(request, handler)
        )
    assert result.structured_response is answer
    assert answer.total_cents == 1250
    assert answer.token.get_secret_value() == "s3cr3t"
