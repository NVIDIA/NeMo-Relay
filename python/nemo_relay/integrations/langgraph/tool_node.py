# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Managed NeMo Relay wrappers for standalone LangGraph ``ToolNode`` objects."""

from __future__ import annotations

import sys
from collections.abc import Awaitable, Callable, Sequence
from functools import partial
from inspect import Parameter, isroutine, signature, unwrap
from types import SimpleNamespace, UnionType
from typing import Any, Union, cast, get_args, get_origin, get_type_hints

from langchain_core.messages import ToolMessage
from langchain_core.tools import BaseTool
from langgraph.errors import GraphBubbleUp
from langgraph.prebuilt import ToolNode
from langgraph.prebuilt.tool_node import ToolCallRequest, ToolInvocationError
from langgraph.types import Command

import nemo_relay
from nemo_relay._native import _ToolInterruption
from nemo_relay.integrations.langchain._tool_codec import LangChainToolResultCodec
from nemo_relay.typed import Codec
from nemo_relay.utils import run_sync

_DEFAULT_HANDLE_TOOL_ERRORS = object()
_TOOL_CALL_ERROR_TEMPLATE = "Error: {error}\n Please fix your mistakes."

if sys.version_info >= (3, 14):
    from annotationlib import Format


def _handle_tool_error(error: Exception, policy: object) -> str:
    """Preserve ToolNode error handling while allowing graph bubbles to escape."""
    if isinstance(error, GraphBubbleUp):
        raise error
    if policy is _DEFAULT_HANDLE_TOOL_ERRORS:
        if isinstance(error, ToolInvocationError):
            return error.message
        raise error
    if isinstance(policy, tuple):
        if not isinstance(error, policy):
            raise error
        return _TOOL_CALL_ERROR_TEMPLATE.format(error=repr(error))
    if isinstance(policy, type) and issubclass(policy, Exception):
        if not isinstance(error, policy):
            raise error
        return _TOOL_CALL_ERROR_TEMPLATE.format(error=repr(error))
    if policy is True:
        return _TOOL_CALL_ERROR_TEMPLATE.format(error=repr(error))
    if isinstance(policy, str):
        return policy
    if callable(policy):
        # ToolNode's wrapper-error path does not filter callable policies by type.
        try:
            if sys.version_info >= (3, 14):
                policy_signature = signature(policy, annotation_format=Format.FORWARDREF)
            else:
                policy_signature = signature(policy)
            parameters = list(policy_signature.parameters.values())
        except (TypeError, ValueError):
            # Some untyped callables, including str, have no inspectable signature.
            parameters = []
        if parameters:
            # signature() already removes the receiver from bound methods.
            parameter = parameters[0]
            annotation = Exception
            if parameter.annotation is not Parameter.empty:
                hint_source = policy
                while isinstance(hint_source, partial):
                    hint_source = hint_source.func
                if not isroutine(hint_source):
                    hint_source = hint_source.__call__
                owner = getattr(hint_source, "__self__", None)
                localns = {}
                if owner is not None:
                    owner_type = owner if isinstance(owner, type) else type(owner)
                    for cls in reversed(owner_type.__mro__):
                        localns.update(vars(cls))
                # Resolve only the error parameter in the defining function's globals.
                # Return types and other parameters may only exist under TYPE_CHECKING.
                annotation = get_type_hints(
                    SimpleNamespace(__annotations__={parameter.name: parameter.annotation}),
                    globalns=getattr(unwrap(hint_source), "__globals__", {}),
                    localns=localns,
                )[parameter.name]
            handled_types = get_args(annotation) if get_origin(annotation) in {Union, UnionType} else (annotation,)
            if not all(isinstance(kind, type) and issubclass(kind, Exception) for kind in handled_types):
                raise ValueError("Error handler annotations must be Exception types or a union of Exception types")
            if not isinstance(error, handled_types):
                raise error
        return cast(Callable[[Exception], str], policy)(error)
    raise ValueError(f"unexpected handle_tool_errors value: {policy}")


def _tool_details(request: ToolCallRequest) -> tuple[nemo_relay.ScopeHandle, str, dict[str, Any], str | None]:
    """Extract the model-controlled tool-call fields managed by Relay."""
    return (
        nemo_relay.scope.get_handle(),
        request.tool_call["name"],
        request.tool_call.get("args") or {},
        request.tool_call.get("id"),
    )


def wrap_tool_call(
    request: ToolCallRequest,
    execute: Callable[[ToolCallRequest], ToolMessage | Command[Any]],
) -> ToolMessage | Command[Any]:
    """Run one synchronous LangGraph tool call through NeMo Relay.

    Args:
        request: LangGraph's tool-call request.
        execute: LangGraph callback that invokes the requested tool.

    Returns:
        The LangGraph tool result after managed Relay execution.
    """
    parent, tool_name, tool_args, tool_call_id = _tool_details(request)
    args_codec = cast(Codec[dict[str, Any]], nemo_relay.typed.JsonPassthrough())
    result_codec = cast(Codec[ToolMessage | Command[Any]], LangChainToolResultCodec(tool_call_id))
    graph_bubble: GraphBubbleUp | None = None
    interruption = _ToolInterruption()

    def _call(args: dict[str, Any]) -> nemo_relay.ToolExecutionResult[ToolMessage | Command[Any]]:
        nonlocal graph_bubble
        try:
            result = execute(request.override(tool_call={**request.tool_call, "args": args}))
        except GraphBubbleUp as error:
            interruption.interrupt()
            graph_bubble = error
            raise
        return nemo_relay.ToolExecutionResult(result)

    try:
        outcome = run_sync(
            nemo_relay.typed._tool_execute(
                name=tool_name,
                args=tool_args,
                func=_call,
                args_codec=args_codec,
                result_codec=result_codec,
                handle=parent,
                tool_call_id=tool_call_id,
                interruption=interruption,
            )
        )
    except Exception:
        if graph_bubble is not None:
            raise graph_bubble from None
        raise
    if graph_bubble is not None:
        raise graph_bubble
    return cast(ToolMessage | Command[Any], outcome.result)


async def awrap_tool_call(
    request: ToolCallRequest,
    execute: Callable[[ToolCallRequest], Awaitable[ToolMessage | Command[Any]]],
) -> ToolMessage | Command[Any]:
    """Run one asynchronous LangGraph tool call through NeMo Relay.

    Args:
        request: LangGraph's tool-call request.
        execute: Async LangGraph callback that invokes the requested tool.

    Returns:
        The LangGraph tool result after managed Relay execution.
    """
    parent, tool_name, tool_args, tool_call_id = _tool_details(request)
    args_codec = cast(Codec[dict[str, Any]], nemo_relay.typed.JsonPassthrough())
    result_codec = cast(Codec[ToolMessage | Command[Any]], LangChainToolResultCodec(tool_call_id))
    graph_bubble: GraphBubbleUp | None = None
    interruption = _ToolInterruption()

    async def _call(args: dict[str, Any]) -> nemo_relay.ToolExecutionResult[ToolMessage | Command[Any]]:
        nonlocal graph_bubble
        try:
            result = await execute(request.override(tool_call={**request.tool_call, "args": args}))
        except GraphBubbleUp as error:
            interruption.interrupt()
            graph_bubble = error
            raise
        return nemo_relay.ToolExecutionResult(result)

    try:
        outcome = await nemo_relay.typed._tool_execute(
            name=tool_name,
            args=tool_args,
            func=_call,
            args_codec=args_codec,
            result_codec=result_codec,
            handle=parent,
            tool_call_id=tool_call_id,
            interruption=interruption,
        )
    except Exception:
        if graph_bubble is not None:
            raise graph_bubble from None
        raise
    if graph_bubble is not None:
        raise graph_bubble
    return outcome.result


def create_tool_node(
    tools: Sequence[BaseTool | Callable[..., Any]],
    **tool_node_kwargs: Any,
) -> ToolNode:
    """Create a LangGraph ``ToolNode`` whose tool calls use managed Relay execution.

    For custom LangGraph wrapper composition, construct ``ToolNode`` directly
    and pass :func:`wrap_tool_call` and :func:`awrap_tool_call` explicitly.

    Args:
        tools: LangGraph tools available to the returned node.
        **tool_node_kwargs: Remaining native ``ToolNode`` constructor options,
            excluding the Relay-managed wrapper options.

    Returns:
        A native ``ToolNode`` configured with Relay's sync and async wrappers.
    """
    configured_wrappers = {"wrap_tool_call", "awrap_tool_call"}.intersection(tool_node_kwargs)
    if configured_wrappers:
        names = ", ".join(sorted(configured_wrappers))
        raise ValueError(f"create_tool_node configures {names}; construct ToolNode directly to compose custom wrappers")
    error_policy = tool_node_kwargs.pop("handle_tool_errors", _DEFAULT_HANDLE_TOOL_ERRORS)
    if error_policy is False:
        error_handler: bool | Callable[[Exception], str] = False
    else:

        def error_handler(error: Exception) -> str:
            return _handle_tool_error(error, error_policy)

    return ToolNode(
        tools,
        wrap_tool_call=wrap_tool_call,
        awrap_tool_call=awrap_tool_call,
        handle_tool_errors=error_handler,
        **tool_node_kwargs,
    )


__all__ = ["awrap_tool_call", "create_tool_node", "wrap_tool_call"]
