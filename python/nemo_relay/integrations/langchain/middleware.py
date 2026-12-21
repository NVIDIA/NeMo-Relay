# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""LangChain AgentMiddleware implementation for NeMo Relay."""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from types import UnionType
from typing import TYPE_CHECKING, Any, Literal, TypeAlias, Union, get_args, get_origin

from langchain.agents.middleware import AgentMiddleware
from langchain.agents.structured_output import AutoStrategy, ProviderStrategy, ToolStrategy
from langchain_core.messages import ToolMessage
from langgraph.errors import GraphBubbleUp
from langgraph.types import Command

import nemo_relay
from nemo_relay.guardrails import GuardrailRejectedError
from nemo_relay.integrations.langchain._serialization import (
    LangChainCodec,
    get_model_name,
    model_request_to_payload,
    model_response_from_json,
    model_response_to_json,
    payload_to_model_request,
)
from nemo_relay.integrations.langchain._structured_codec import LangChainStructuredResponseCodec
from nemo_relay.integrations.langchain._tool_codec import LangChainToolArgumentsCodec, LangChainToolResultCodec
from nemo_relay.utils import run_sync

if TYPE_CHECKING:
    from langchain.agents.middleware import ModelRequest, ModelResponse, ToolCallRequest
    from langchain_core.messages import ToolCall

    from nemo_relay.codecs import LlmCodec, LlmResponseCodec


GuardrailRejectionMode: TypeAlias = Literal["raise", "tool_message"]
"""How the middleware handles a conditional-execution guardrail rejection."""


def _schema_types(schema: Any) -> list[type[object]]:
    """Return the classes declared by a schema or a union of schemas."""
    if isinstance(schema, type):
        return [schema]
    if get_origin(schema) in (Union, UnionType):
        return [cls for member in get_args(schema) for cls in _schema_types(member)]
    return []


def _guardrail_rejection_message(error: GuardrailRejectedError, tool_call: ToolCall, tool_call_id: str) -> ToolMessage:
    """Return the error ``ToolMessage`` the model sees for a rejected tool call."""
    return ToolMessage(
        content=str(error),
        name=tool_call["name"],
        tool_call_id=tool_call_id,
        status="error",
        artifact={"nemo_relay": {"guardrail_rejected": True, "reason": error.reason}},
    )


class NemoRelayMiddleware(AgentMiddleware):
    """Route LangChain agent model and tool calls through NeMo Relay.

    This uses LangChain's public ``AgentMiddleware`` hooks. It applies to agents
    built with ``langchain.agents.create_agent(..., middleware=[...])``.

    Args:
        name: Middleware name used by LangChain graph nodes and traces.
        on_guardrail_rejection: What to do when a conditional-execution
            guardrail rejects a tool call. ``"raise"`` (the default) raises
            ``GuardrailRejectedError`` and ends the agent run. ``"tool_message"``
            returns a ``ToolMessage`` with ``status="error"`` instead, so the
            model sees the rejection and the agent loop continues.
    """

    # Class default for subclasses that do not call ``__init__``.
    _on_guardrail_rejection: GuardrailRejectionMode = "raise"

    def __init__(
        self,
        *,
        name: str = "NemoRelayMiddleware",
        on_guardrail_rejection: GuardrailRejectionMode = "raise",
    ) -> None:
        super().__init__()
        if on_guardrail_rejection not in get_args(GuardrailRejectionMode):
            raise ValueError(
                f"on_guardrail_rejection must be 'raise' or 'tool_message', got {on_guardrail_rejection!r}"
            )
        self._name = name
        self._on_guardrail_rejection = on_guardrail_rejection

    @property
    def name(self) -> str:
        """Middleware name used by LangChain graph nodes and traces."""
        return self._name

    def _rejection_result(self, error: Exception, invoked: bool, request: ToolCallRequest) -> ToolMessage | None:
        """Return the opt-in tool message when a guardrail rejected this tool call."""
        if self._on_guardrail_rejection != "tool_message" or not isinstance(error, GuardrailRejectedError):
            return None
        # Convert only the rejection of this call. A rejection raised after the
        # handler ran, or by a nested call without this call's ID (for example,
        # one made by an execution intercept), raises. A call without an ID
        # cannot become a ToolMessage, so its rejection raises too.
        tool_call_id = request.tool_call.get("id")
        if invoked or tool_call_id is None:
            return None
        if error.tool_name != request.tool_call["name"] or error.tool_call_id != tool_call_id:
            return None
        return _guardrail_rejection_message(error, request.tool_call, tool_call_id)

    async def _llm_execute(
        self,
        model_name: str,
        request: nemo_relay.LLMRequest,
        codec: LlmCodec | None,
        response_codec: LlmResponseCodec | None,
        func: Callable[..., Any],
    ) -> Any:
        """Execute a non-streaming LLM call through the NeMo Relay pipeline."""
        return await nemo_relay.llm.execute(
            model_name,
            request,
            func,
            model_name=model_name,
            codec=codec,
            response_codec=response_codec,
        )

    def _prepare_model_call(self, request: ModelRequest[Any]) -> tuple:
        """Boilerplate code common to both wrap_model_call and awrap_model_call"""
        response_format = request.response_format
        if isinstance(response_format, ToolStrategy):
            schemas = [spec.schema for spec in response_format.schema_specs]
        elif isinstance(response_format, ProviderStrategy):
            schemas = [response_format.schema]
        elif isinstance(response_format, AutoStrategy):
            schemas = _schema_types(response_format.schema)
        else:
            schemas = _schema_types(response_format)
        object_codec = LangChainStructuredResponseCodec(schemas)
        model_name = get_model_name(request.model)
        llm_request = nemo_relay.LLMRequest({}, model_request_to_payload(model_name, request))
        model_codec = LangChainCodec()
        return (object_codec, llm_request, model_name, model_codec)

    def wrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], ModelResponse[Any]],
    ) -> ModelResponse[Any]:
        """Wrap a sync LangChain agent model call in NeMo Relay LLM execution."""
        (object_codec, llm_request, model_name, model_codec) = self._prepare_model_call(request)
        produced: list[ModelResponse[Any]] = []

        async def _call(req: nemo_relay.LLMRequest) -> Any:
            response = handler(payload_to_model_request(request, req))
            produced.append(response)
            return model_response_to_json(response, object_codec, len(produced) - 1)

        result = run_sync(
            self._llm_execute(
                model_name=model_name,
                request=llm_request,
                func=_call,
                codec=model_codec,
                response_codec=model_codec,
            )
        )
        return model_response_from_json(result, object_codec, produced)

    async def awrap_model_call(
        self,
        request: ModelRequest[Any],
        handler: Callable[[ModelRequest[Any]], Awaitable[ModelResponse[Any]]],
    ) -> ModelResponse[Any]:
        """Wrap an async LangChain agent model call in NeMo Relay LLM execution."""
        (object_codec, llm_request, model_name, model_codec) = self._prepare_model_call(request)
        produced: list[ModelResponse[Any]] = []

        async def _call(req: nemo_relay.LLMRequest) -> Any:
            response = await handler(payload_to_model_request(request, req))
            produced.append(response)
            return model_response_to_json(response, object_codec, len(produced) - 1)

        result = await self._llm_execute(
            model_name=model_name,
            request=llm_request,
            func=_call,
            codec=model_codec,
            response_codec=model_codec,
        )
        return model_response_from_json(result, object_codec, produced)

    def _prepare_tool_call(self, request: ToolCallRequest) -> tuple:
        """Boilerplate code common to both wrap_tool_call and awrap_tool_call"""
        parent = nemo_relay.scope.get_handle()
        tool_name = request.tool_call["name"]
        tool_args = request.tool_call.get("args") or {}
        tool_call_id = request.tool_call.get("id")
        codec = LangChainToolResultCodec(tool_call_id)
        return (parent, codec, tool_name, tool_args, tool_call_id)

    def wrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
    ) -> ToolMessage | Command[Any]:
        """Wrap a sync LangChain agent tool call in NeMo Relay tool execution."""

        (parent, codec, tool_name, tool_args, tool_call_id) = self._prepare_tool_call(request)
        graph_bubble: GraphBubbleUp | None = None
        invoked = False

        def _call(args: Any) -> nemo_relay.ToolExecutionResult[ToolMessage | Command[Any]]:
            """Retain graph control flow while Relay closes the interrupted tool."""
            nonlocal graph_bubble, invoked
            invoked = True
            try:
                result = handler(request.override(tool_call={**request.tool_call, "args": args}))
            except GraphBubbleUp as error:
                # Save control flow before the native boundary converts it.
                # Relay can then close the tool scope without a result.
                graph_bubble = error
                raise
            return nemo_relay.ToolExecutionResult(result)

        try:
            outcome = run_sync(
                nemo_relay.typed.tool_execute(
                    name=tool_name,
                    args=tool_args,
                    func=_call,
                    args_codec=LangChainToolArgumentsCodec(),
                    result_codec=codec,
                    handle=parent,
                    tool_call_id=tool_call_id,
                )
            )
        except Exception as error:
            if graph_bubble is not None:
                raise graph_bubble from None
            rejection = self._rejection_result(error, invoked, request)
            if rejection is not None:
                return rejection
            raise
        if graph_bubble is not None:
            raise graph_bubble
        return outcome.result

    async def awrap_tool_call(
        self,
        request: ToolCallRequest,
        handler: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
    ) -> ToolMessage | Command[Any]:
        """Wrap an async LangChain agent tool call in NeMo Relay tool execution."""

        (parent, codec, tool_name, tool_args, tool_call_id) = self._prepare_tool_call(request)
        graph_bubble: GraphBubbleUp | None = None
        invoked = False

        async def _call(args: Any) -> nemo_relay.ToolExecutionResult[ToolMessage | Command[Any]]:
            """Retain graph control flow while Relay closes the interrupted tool."""
            nonlocal graph_bubble, invoked
            invoked = True
            try:
                result = await handler(request.override(tool_call={**request.tool_call, "args": args}))
            except GraphBubbleUp as error:
                # Save control flow and let Relay close the scope without output.
                graph_bubble = error
                raise
            return nemo_relay.ToolExecutionResult(result)

        try:
            outcome = await nemo_relay.typed.tool_execute(
                name=tool_name,
                args=tool_args,
                func=_call,
                args_codec=LangChainToolArgumentsCodec(),
                result_codec=codec,
                handle=parent,
                tool_call_id=tool_call_id,
            )
        except Exception as error:
            if graph_bubble is not None:
                raise graph_bubble from None
            rejection = self._rejection_result(error, invoked, request)
            if rejection is not None:
                return rejection
            raise
        if graph_bubble is not None:
            raise graph_bubble
        return outcome.result
