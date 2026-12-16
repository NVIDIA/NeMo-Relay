# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Global guardrail registration for tools and LLMs.

Guardrails can either sanitize data recorded on lifecycle events or reject a
call before it runs.

In managed ``tools.execute()`` and ``llm.execute()`` flows, sanitize
guardrails are observability-only: they change the payload written to emitted
events, not the value passed to the user callback or returned to the caller.

Example::

    import nemo_relay

    def redact(tool_name, args):
        return {**args, "api_key": "***"}

    nemo_relay.guardrails.register_tool_sanitize_request("redact", 10, redact)
"""

import asyncio
from typing import Any, TypeVar, cast

from nemo_relay import (
    EventSanitizeGuardrail,
    LlmConditionalExecutionGuardrail,
    LlmSanitizeRequestGuardrail,
    LlmSanitizeResponseGuardrail,
    ToolConditionalExecutionGuardrail,
    ToolSanitizeGuardrail,
)
from nemo_relay._native import (
    deregister_llm_conditional_execution_guardrail as _native_deregister_llm_conditional_execution,
)
from nemo_relay._native import (
    deregister_llm_sanitize_request_guardrail as _native_deregister_llm_sanitize_request,
)
from nemo_relay._native import (
    deregister_llm_sanitize_response_guardrail as _native_deregister_llm_sanitize_response,
)
from nemo_relay._native import deregister_mark_sanitize_guardrail as _native_deregister_mark_sanitize
from nemo_relay._native import (
    deregister_scope_sanitize_end_guardrail as _native_deregister_scope_sanitize_end,
)
from nemo_relay._native import (
    deregister_scope_sanitize_start_guardrail as _native_deregister_scope_sanitize_start,
)
from nemo_relay._native import (
    deregister_tool_conditional_execution_guardrail as _native_deregister_tool_conditional_execution,
)
from nemo_relay._native import (
    deregister_tool_sanitize_request_guardrail as _native_deregister_tool_sanitize_request,
)
from nemo_relay._native import (
    deregister_tool_sanitize_response_guardrail as _native_deregister_tool_sanitize_response,
)
from nemo_relay._native import (
    register_llm_conditional_execution_guardrail as _native_register_llm_conditional_execution,
)
from nemo_relay._native import (
    register_llm_sanitize_request_guardrail as _native_register_llm_sanitize_request,
)
from nemo_relay._native import (
    register_llm_sanitize_response_guardrail as _native_register_llm_sanitize_response,
)
from nemo_relay._native import register_mark_sanitize_guardrail as _native_register_mark_sanitize
from nemo_relay._native import (
    register_scope_sanitize_end_guardrail as _native_register_scope_sanitize_end,
)
from nemo_relay._native import (
    register_scope_sanitize_start_guardrail as _native_register_scope_sanitize_start,
)
from nemo_relay._native import (
    register_tool_conditional_execution_guardrail as _native_register_tool_conditional_execution,
)
from nemo_relay._native import (
    register_tool_sanitize_request_guardrail as _native_register_tool_sanitize_request,
)
from nemo_relay._native import (
    register_tool_sanitize_response_guardrail as _native_register_tool_sanitize_response,
)


class GuardrailRejectedError(RuntimeError):
    """A conditional-execution guardrail rejected a tool or LLM call.

    Subclasses ``RuntimeError``, so existing ``except RuntimeError`` handlers
    still catch rejections. The message keeps the ``guardrail rejected: <reason>``
    form.

    Attributes:
        reason: Rejection reason returned by the guardrail.
        tool_name: Name of the rejected tool, or ``None`` for LLM calls and
            for rejections raised outside a tool call.
        tool_call_id: Provider tool-call ID passed to the rejected managed
            tool call, or ``None`` when the call had no ID.
    """

    # Set by the first Relay wrapper the rejection reaches, which is the call
    # that was rejected. Outer wrappers leave claimed rejections unchanged.
    _claimed: bool = False

    def __init__(self, reason: str, *, tool_name: str | None = None, tool_call_id: str | None = None) -> None:
        super().__init__(f"guardrail rejected: {reason}")
        self.reason = reason
        self.tool_name = tool_name
        self.tool_call_id = tool_call_id

    def __reduce__(self) -> tuple[object, ...]:
        # The default reduction would pass the formatted message back as ``reason``.
        return type(self), (self.reason,), self.__dict__.copy()


# Bound at import so claiming does not depend on the module attribute.
_GuardrailRejectedError = GuardrailRejectedError


def _claim_rejection(
    error: BaseException | None, *, tool_name: str | None = None, tool_call_id: str | None = None
) -> None:
    """Record which managed call a guardrail rejection belongs to.

    The native layer re-raises exceptions from callbacks as the original object,
    so a rejection of a nested call (for example, one made by an execution
    intercept) reaches every enclosing wrapper. The innermost wrapper sees the
    rejection first and claims it. Outer wrappers leave it unchanged.
    """
    if not isinstance(error, _GuardrailRejectedError) or error._claimed:
        return
    error._claimed = True
    # Keep tool fields that the code raising the rejection set itself.
    if tool_name is not None and error.tool_name is None:
        error.tool_name = tool_name
        error.tool_call_id = tool_call_id


_T = TypeVar("_T")


def _claim_rejection_on_done(future: _T, *, tool_name: str | None = None, tool_call_id: str | None = None) -> _T:
    """Return a future that claims a rejection raised by a native ``asyncio.Future``.

    The returned future mirrors the native one: it takes the native result,
    exception or cancellation, and cancelling it cancels the native future. It
    stays an ``asyncio.Future``, so callers can still cancel it before it is
    awaited. An exception the caller never retrieves is still reported by
    asyncio. Values that are not futures, such as the ``None`` returned by a
    synchronous ``conditional_execution`` call, are returned unchanged.
    """
    if not asyncio.isfuture(future):
        return future
    source = cast("asyncio.Future[Any]", future)
    claimed: asyncio.Future[Any] = source.get_loop().create_future()

    def _copy_outcome(done: asyncio.Future[Any]) -> None:
        if claimed.done():
            return
        if done.cancelled():
            claimed.cancel()
            return
        error = done.exception()
        if error is None:
            claimed.set_result(done.result())
            return
        try:
            _claim_rejection(error, tool_name=tool_name, tool_call_id=tool_call_id)
        finally:
            # Always settle the returned future, so the caller cannot hang.
            claimed.set_exception(error)

    def _cancel_source(done: asyncio.Future[Any]) -> None:
        if done.cancelled() and not source.done():
            source.cancel()

    source.add_done_callback(_copy_outcome)
    claimed.add_done_callback(_cancel_source)
    return cast("_T", claimed)


# ---------------------------------------------------------------------------
# Mark and scope event guardrails
# ---------------------------------------------------------------------------


def register_mark_sanitize(name: str, priority: int, guardrail: EventSanitizeGuardrail) -> None:
    """Register a global mark-event sanitizer.

    Args:
        name: Unique registration name.
        priority: Execution order; lower values run first.
        guardrail: Callback that sanitizes emitted mark-event fields.

    Returns:
        None: The registration is active until deregistered.
    """
    return _native_register_mark_sanitize(name, priority, guardrail)


def deregister_mark_sanitize(name: str) -> bool:
    """Remove a global mark-event sanitizer.

    Args:
        name: Registration name to remove.

    Returns:
        bool: Whether a registration was removed.
    """
    return _native_deregister_mark_sanitize(name)


def register_scope_sanitize_start(name: str, priority: int, guardrail: EventSanitizeGuardrail) -> None:
    """Register a global sanitizer for scope-start event fields.

    Args:
        name: Unique registration name.
        priority: Execution order; lower values run first.
        guardrail: Callback that sanitizes emitted scope-start event fields.

    Returns:
        None: The registration is active until deregistered.
    """
    return _native_register_scope_sanitize_start(name, priority, guardrail)


def deregister_scope_sanitize_start(name: str) -> bool:
    """Remove a global scope-start sanitizer.

    Args:
        name: Registration name to remove.

    Returns:
        bool: Whether a registration was removed.
    """
    return _native_deregister_scope_sanitize_start(name)


def register_scope_sanitize_end(name: str, priority: int, guardrail: EventSanitizeGuardrail) -> None:
    """Register a global sanitizer for scope-end event fields.

    Args:
        name: Unique registration name.
        priority: Execution order; lower values run first.
        guardrail: Callback that sanitizes emitted scope-end event fields.

    Returns:
        None: The registration is active until deregistered.
    """
    return _native_register_scope_sanitize_end(name, priority, guardrail)


def deregister_scope_sanitize_end(name: str) -> bool:
    """Remove a global scope-end sanitizer.

    Args:
        name: Registration name to remove.

    Returns:
        bool: Whether a registration was removed.
    """
    return _native_deregister_scope_sanitize_end(name)


# ---------------------------------------------------------------------------
# Tool guardrails
# ---------------------------------------------------------------------------


def register_tool_sanitize_request(name: str, priority: int, guardrail: ToolSanitizeGuardrail) -> None:
    """Register a guardrail that sanitizes tool inputs for emitted start events.

    Args:
        name: Unique guardrail name used for later replacement or removal.
        priority: Execution order for the guardrail. Lower values run first.
        guardrail: Callable invoked as ``guardrail(tool_name, args)`` that must
            return the sanitized payload to record on the emitted start event.

    Returns:
        None: This function returns after the guardrail is registered.

    Notes:
        In managed ``nemo_relay.tools.execute()`` flows, sanitize guardrails are
        observability-only. They change the payload written to events, not the
        arguments passed to the tool callback.

    Example::

        import nemo_relay

        def redact(tool_name, args):
            return {**args, "api_key": "***"}

        nemo_relay.guardrails.register_tool_sanitize_request("redact", 10, redact)
    """
    return _native_register_tool_sanitize_request(name, priority, guardrail)


def deregister_tool_sanitize_request(name: str) -> bool:
    """Remove a previously registered tool sanitize-request guardrail.

    Args:
        name: Guardrail name previously passed to
            ``register_tool_sanitize_request()``.

    Returns:
        bool: ``True`` if a guardrail was removed, otherwise ``False``.

    Notes:
        Removal affects only future executions. In-flight calls continue using
        the guardrail chain they already resolved.
    """
    return _native_deregister_tool_sanitize_request(name)


def register_tool_sanitize_response(name: str, priority: int, guardrail: ToolSanitizeGuardrail) -> None:
    """Register a guardrail that sanitizes tool outputs for emitted end events.

    Args:
        name: Unique guardrail name used for later replacement or removal.
        priority: Execution order for the guardrail. Lower values run first.
        guardrail: Callable invoked as ``guardrail(tool_name, result)`` that
            must return the sanitized payload to record on emitted end events.

    Returns:
        None: This function returns after the guardrail is registered.

    Notes:
        This guardrail affects event payloads only. The caller still receives
        the original tool result.
    """
    return _native_register_tool_sanitize_response(name, priority, guardrail)


def deregister_tool_sanitize_response(name: str) -> bool:
    """Remove a previously registered tool sanitize-response guardrail.

    Args:
        name: Guardrail name previously passed to
            ``register_tool_sanitize_response()``.

    Returns:
        bool: ``True`` if a guardrail was removed, otherwise ``False``.

    Notes:
        Removal affects only future executions. In-flight calls continue using
        the guardrail chain they already resolved.
    """
    return _native_deregister_tool_sanitize_response(name)


def register_tool_conditional_execution(name: str, priority: int, guardrail: ToolConditionalExecutionGuardrail) -> None:
    """Register a guardrail that can reject a tool call before execution.

    Args:
        name: Unique guardrail name used for later replacement or removal.
        priority: Execution order for the guardrail. Lower values run first.
        guardrail: Callable invoked as ``guardrail(tool_name, args)``. Return
            ``None`` to allow execution or a rejection message to block it.

    Returns:
        None: This function returns after the guardrail is registered.

    Notes:
        Conditional-execution guardrails run before request intercepts and
        before the tool callback is invoked.
    """
    return _native_register_tool_conditional_execution(name, priority, guardrail)


def deregister_tool_conditional_execution(name: str) -> bool:
    """Remove a previously registered tool conditional-execution guardrail.

    Args:
        name: Guardrail name previously passed to
            ``register_tool_conditional_execution()``.

    Returns:
        bool: ``True`` if a guardrail was removed, otherwise ``False``.

    Notes:
        Removal affects only future executions. In-flight calls continue using
        the guardrail chain they already resolved.
    """
    return _native_deregister_tool_conditional_execution(name)


# ---------------------------------------------------------------------------
# LLM guardrails
# ---------------------------------------------------------------------------


def register_llm_sanitize_request(name: str, priority: int, guardrail: LlmSanitizeRequestGuardrail) -> None:
    """Register a guardrail that sanitizes LLM requests for emitted start events.

    Args:
        name: Unique guardrail name used for later replacement or removal.
        priority: Execution order for the guardrail. Lower values run first.
        guardrail: Callable invoked as ``guardrail(request, context)`` that
            returns the sanitized request, or ``None`` to omit the LLM
            observability payload and its annotation. ``context`` contains
            a ``LlmSanitizeRequestContext`` whose ``codec`` is a structured identity
            with ``kind`` of ``none``, ``builtin``, ``runtime``, or ``opaque``.
            ``builtin`` and ``runtime`` identities include ``id``. Use
            ``context.resolve_codec()`` to access the active codec for normalized
            processing.

    Returns:
        None: This function returns after the guardrail is registered.

    Notes:
        In managed ``nemo_relay.llm.execute()`` and
        ``nemo_relay.llm.stream_execute()`` flows, this is observability-only
        and does not mutate the request forwarded to the provider callback.

    Example::

        import nemo_relay

        def strip_auth(request, context):
            headers = {k: v for k, v in request.headers.items() if k.lower() != "authorization"}
            return nemo_relay.LLMRequest(headers, request.content)

        nemo_relay.guardrails.register_llm_sanitize_request("strip-auth", 10, strip_auth)
    """
    return _native_register_llm_sanitize_request(name, priority, guardrail)


def deregister_llm_sanitize_request(name: str) -> bool:
    """Remove a previously registered LLM sanitize-request guardrail.

    Args:
        name: Guardrail name previously passed to
            ``register_llm_sanitize_request()``.

    Returns:
        bool: ``True`` if a guardrail was removed, otherwise ``False``.

    Notes:
        Removal affects only future executions. In-flight calls continue using
        the guardrail chain they already resolved.
    """
    return _native_deregister_llm_sanitize_request(name)


def register_llm_sanitize_response(name: str, priority: int, guardrail: LlmSanitizeResponseGuardrail) -> None:
    """Register a guardrail that sanitizes LLM outputs for emitted end events.

    Args:
        name: Unique guardrail name used for later replacement or removal.
        priority: Execution order for the guardrail. Lower values run first.
        guardrail: Callable invoked as ``guardrail(response, context)`` that
            returns the sanitized payload, or ``None`` to omit the LLM
            observability payload and its annotation. ``context`` contains
            a ``LlmSanitizeResponseContext`` whose ``codec`` is a structured identity
            with ``kind`` of ``none``, ``builtin``, ``runtime``, or ``opaque``.
            ``builtin`` and ``runtime`` identities include ``id``. Use
            ``context.resolve_codec()`` to access the active codec for normalized
            processing.

    Returns:
        None: This function returns after the guardrail is registered.

    Notes:
        This guardrail changes only event payloads. The raw provider response
        returned to the caller is left unchanged.
    """
    return _native_register_llm_sanitize_response(name, priority, guardrail)


def deregister_llm_sanitize_response(name: str) -> bool:
    """Remove a previously registered LLM sanitize-response guardrail.

    Args:
        name: Guardrail name previously passed to
            ``register_llm_sanitize_response()``.

    Returns:
        bool: ``True`` if a guardrail was removed, otherwise ``False``.

    Notes:
        Removal affects only future executions. In-flight calls continue using
        the guardrail chain they already resolved.
    """
    return _native_deregister_llm_sanitize_response(name)


def register_llm_conditional_execution(name: str, priority: int, guardrail: LlmConditionalExecutionGuardrail) -> None:
    """Register a guardrail that can reject an LLM call before execution.

    Args:
        name: Unique guardrail name used for later replacement or removal.
        priority: Execution order for the guardrail. Lower values run first.
        guardrail: Callable invoked as ``guardrail(request)``. Return ``None``
            to allow execution or a rejection message to block the call.

    Returns:
        None: This function returns after the guardrail is registered.

    Notes:
        Conditional-execution guardrails run before request intercepts, codecs,
        and provider execution.
    """
    return _native_register_llm_conditional_execution(name, priority, guardrail)


def deregister_llm_conditional_execution(name: str) -> bool:
    """Remove a previously registered LLM conditional-execution guardrail.

    Args:
        name: Guardrail name previously passed to
            ``register_llm_conditional_execution()``.

    Returns:
        bool: ``True`` if a guardrail was removed, otherwise ``False``.

    Notes:
        Removal affects only future executions. In-flight calls continue using
        the guardrail chain they already resolved.
    """
    return _native_deregister_llm_conditional_execution(name)


__all__ = [
    "GuardrailRejectedError",
    "register_mark_sanitize",
    "deregister_mark_sanitize",
    "register_scope_sanitize_start",
    "deregister_scope_sanitize_start",
    "register_scope_sanitize_end",
    "deregister_scope_sanitize_end",
    "register_tool_sanitize_request",
    "deregister_tool_sanitize_request",
    "register_tool_sanitize_response",
    "deregister_tool_sanitize_response",
    "register_tool_conditional_execution",
    "deregister_tool_conditional_execution",
    "register_llm_sanitize_request",
    "deregister_llm_sanitize_request",
    "register_llm_sanitize_response",
    "deregister_llm_sanitize_response",
    "register_llm_conditional_execution",
    "deregister_llm_conditional_execution",
]
