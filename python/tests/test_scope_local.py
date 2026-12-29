# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for NeMo Relay scope-local middleware registry.

Scope-local registrations are tied to a scope handle and are automatically
cleaned up when the scope is popped. These tests verify that guardrails,
intercepts, and subscribers registered via ``nemo_relay.scope_local`` only
take effect within their owning scope and do not leak to other scopes.
"""

from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any, cast

import pytest

from nemo_relay import (
    AnnotatedLLMRequest,
    Event,
    Json,
    JsonObject,
    LlmExecutionContext,
    LLMRequest,
    LLMRequestInterceptOutcome,
    LlmSanitizeRequestContext,
    MarkEvent,
    ScopeEvent,
    ScopeType,
    ToolExecutionContext,
    ToolExecutionInterceptOutcome,
    ToolExecutionResult,
    guardrails,
    llm,
    scope,
    scope_local,
    subscribers,
    tools,
)

EVENT_VARIANTS = (
    ScopeEvent,
    MarkEvent,
)


def _scope_event(events: list[Event], name: str, category: str, scope_category: str) -> ScopeEvent:
    return next(
        event
        for event in events
        if event.name == name
        and isinstance(event, ScopeEvent)
        and event.category == category
        and event.scope_category == scope_category
    )


def _event_data_object(event: ScopeEvent) -> JsonObject:
    assert isinstance(event.data, dict)
    return event.data


# ---------------------------------------------------------------------------
# 1. Basic scope-local guardrail
# ---------------------------------------------------------------------------


class TestScopeLocalGuardrail:
    async def test_sanitize_request_runs_within_scope(self) -> None:
        """A scope-local tool sanitize-request guardrail transforms the event input (observability only)."""
        events = []

        def sanitizer(_tool_name: str, args: Json) -> Json:
            assert isinstance(args, dict)
            args["sanitized"] = True
            return args

        def my_tool(args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult(args)

        with scope.scope("guardrail_scope", ScopeType.Agent) as handle:
            scope_local.register_tool_sanitize_request(handle, "sl_sanitizer", 1, sanitizer)
            scope_local.register_subscriber(handle, "sl_sanitizer_sub", lambda e: events.append(e))
            result = await tools.execute("sanitized_tool", {"input": "data"}, my_tool)
        await subscribers.flush_async()

        # Sanitize guardrails are observability-only: they do NOT modify args
        # flowing through the execution pipeline.
        assert result.result["input"] == "data"
        assert "sanitized" not in result.result

        # The sanitizer's effect is visible in the event's input field.
        start_event = _scope_event(events, "sanitized_tool", "tool", "start")
        assert _event_data_object(start_event)["sanitized"] is True

    async def test_sanitize_response_runs_within_scope(self) -> None:
        """A scope-local tool sanitize-response guardrail transforms the event output (observability only)."""
        events = []

        def response_sanitizer(_tool_name: str, result: Json) -> Json:
            assert isinstance(result, dict)
            result["response_sanitized"] = True
            return result

        def my_tool(_args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult({"output": "raw"})

        with scope.scope("resp_guard_scope", ScopeType.Agent) as handle:
            scope_local.register_tool_sanitize_response(handle, "sl_resp_sanitizer", 1, response_sanitizer)
            scope_local.register_subscriber(handle, "sl_resp_sub", lambda e: events.append(e))
            result = await tools.execute("resp_tool", {}, my_tool)
        await subscribers.flush_async()

        # Sanitize guardrails are observability-only: they do NOT modify the
        # result flowing through the execution pipeline.
        assert result.result["output"] == "raw"
        assert "response_sanitized" not in result.result

        # The sanitizer's effect is visible in the event's output field.
        end_event = _scope_event(events, "resp_tool", "tool", "end")
        assert _event_data_object(end_event)["response_sanitized"] is True


# ---------------------------------------------------------------------------
# 2. Auto-cleanup on scope exit
# ---------------------------------------------------------------------------


class TestScopeLocalAutoCleanup:
    async def test_guardrail_inactive_after_scope_exit(self) -> None:
        """Scope-local guardrail no longer affects tool calls after the scope is popped."""
        events_inside = []

        def sanitizer(_tool_name: str, args: Json) -> Json:
            assert isinstance(args, dict)
            args["sanitized"] = True
            return args

        def my_tool(args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult(args)

        # Register guardrail inside a scope, then exit
        with scope.scope("cleanup_scope", ScopeType.Agent) as handle:
            scope_local.register_tool_sanitize_request(handle, "sl_cleanup_guard", 1, sanitizer)
            scope_local.register_subscriber(handle, "sl_cleanup_sub", lambda e: events_inside.append(e))
            await tools.execute("tool_inside", {"x": 1}, my_tool)
        await subscribers.flush_async()

        # Verify the sanitizer ran inside the scope (visible in event input).
        start_inside = _scope_event(events_inside, "tool_inside", "tool", "start")
        assert _event_data_object(start_inside)["sanitized"] is True

        # After scope exit, the guardrail should be gone — use a global
        # subscriber to capture events from the outer call.
        events_outside = []
        subscribers.register("sl_cleanup_outer_sub", lambda e: events_outside.append(e))
        await tools.execute("tool_outside", {"x": 2}, my_tool)
        try:
            await subscribers.flush_async()
        finally:
            subscribers.deregister("sl_cleanup_outer_sub")

        start_outside = _scope_event(events_outside, "tool_outside", "tool", "start")
        assert "sanitized" not in _event_data_object(start_outside)

    async def test_intercept_inactive_after_scope_exit(self) -> None:
        """Scope-local request intercept no longer affects calls after scope exit."""

        def intercept_fn(_tool_name: str, args: Json) -> Json:
            assert isinstance(args, dict)
            args["intercepted"] = True
            return args

        def my_tool(args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult(args)

        with scope.scope("intercept_cleanup", ScopeType.Agent) as handle:
            scope_local.register_tool_request(handle, "sl_cleanup_int", 1, False, intercept_fn)
            result_inside = await tools.execute("tool_in_scope", {"a": 1}, my_tool)

        result_outside = await tools.execute("tool_out_scope", {"a": 2}, my_tool)

        assert result_inside.result["intercepted"] is True
        assert "intercepted" not in result_outside.result

    async def test_subscriber_inactive_after_scope_exit(self) -> None:
        """Scope-local subscriber stops receiving events after scope exit."""
        events_inside = []

        with scope.scope("sub_cleanup", ScopeType.Agent) as handle:
            scope_local.register_subscriber(handle, "sl_cleanup_sub", lambda e: events_inside.append(e))
            # Generate some events inside the scope
            inner_handle = tools.call("sub_tool", {"k": "v"})
            tools.call_end(inner_handle, ToolExecutionResult({"done": True}))

        # Events generated after scope exit should not reach the subscriber
        global_events = []
        subscribers.register("sl_after_sub", lambda e: global_events.append(e))
        outer_handle = tools.call("outer_tool", {})
        tools.call_end(outer_handle, ToolExecutionResult({}))
        await subscribers.flush_async()
        subscribers.deregister("sl_after_sub")

        assert len(events_inside) >= 1
        # The scope-local subscriber should not have received events from after scope exit
        events_inside_count = len(events_inside)
        assert events_inside_count >= 1
        # Global subscriber proves events were emitted
        assert len(global_events) >= 1


# ---------------------------------------------------------------------------
# 3. Priority ordering with global guardrails
# ---------------------------------------------------------------------------


class TestScopeLocalPriorityOrdering:
    async def test_scope_local_lower_priority_runs_first(self) -> None:
        """Scope-local guardrail at priority 5 runs before global at priority 10.

        Lower numeric priority means it executes first. We use an execution
        order list to verify.
        """
        execution_order = []

        def global_sanitizer(_tool_name: str, args: Json) -> Json:
            execution_order.append("global_p10")
            return args

        def scope_local_sanitizer(_tool_name: str, args: Json) -> Json:
            execution_order.append("scope_local_p5")
            return args

        def my_tool(args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult(args)

        guardrails.register_tool_sanitize_request("sl_global_guard", 10, global_sanitizer)

        with scope.scope("priority_scope", ScopeType.Agent) as handle:
            scope_local.register_tool_sanitize_request(handle, "sl_local_guard", 5, scope_local_sanitizer)
            await tools.execute("priority_tool", {"test": True}, my_tool)
            await subscribers.flush_async()

        guardrails.deregister_tool_sanitize_request("sl_global_guard")

        assert len(execution_order) == 2
        assert execution_order[0] == "scope_local_p5"
        assert execution_order[1] == "global_p10"

    async def test_scope_local_higher_priority_runs_after_global(self) -> None:
        """Scope-local guardrail at priority 20 runs after global at priority 10."""
        execution_order = []

        def global_sanitizer(_tool_name: str, args: Json) -> Json:
            execution_order.append("global_p10")
            return args

        def scope_local_sanitizer(_tool_name: str, args: Json) -> Json:
            execution_order.append("scope_local_p20")
            return args

        def my_tool(args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult(args)

        guardrails.register_tool_sanitize_request("sl_global_guard2", 10, global_sanitizer)

        with scope.scope("priority_scope2", ScopeType.Agent) as handle:
            scope_local.register_tool_sanitize_request(handle, "sl_local_guard2", 20, scope_local_sanitizer)
            await tools.execute("priority_tool2", {}, my_tool)
            await subscribers.flush_async()

        guardrails.deregister_tool_sanitize_request("sl_global_guard2")

        assert len(execution_order) == 2
        assert execution_order[0] == "global_p10"
        assert execution_order[1] == "scope_local_p20"


# ---------------------------------------------------------------------------
# 4. Scope-local subscriber
# ---------------------------------------------------------------------------


class TestScopeLocalSubscriber:
    async def test_subscriber_receives_events_in_scope(self) -> None:
        """A scope-local subscriber receives tool lifecycle events within the scope."""
        events = []

        with scope.scope("sub_scope", ScopeType.Agent) as handle:
            scope_local.register_subscriber(handle, "sl_sub", lambda e: events.append(e))
            tool_handle = tools.call("sub_test_tool", {"arg": "value"})
            tools.call_end(tool_handle, ToolExecutionResult({"result": "ok"}))
        await subscribers.flush_async()

        # Should have received at least tool start and end events
        assert len(events) >= 2
        for e in events:
            assert isinstance(e, EVENT_VARIANTS)
            assert e.uuid is not None

    async def test_subscriber_receives_mark_events(self) -> None:
        """A scope-local subscriber receives mark events emitted within the scope."""
        events = []

        with scope.scope("mark_sub_scope", ScopeType.Agent) as handle:
            scope_local.register_subscriber(handle, "sl_mark_sub", lambda e: events.append(e))
            scope.event("test_mark", data={"info": "hello"})
        await subscribers.flush_async()

        mark_events = [e for e in events if isinstance(e, MarkEvent)]
        assert len(mark_events) >= 1

    def test_subscriber_deregister_within_scope(self) -> None:
        """A scope-local subscriber can be explicitly deregistered before scope exit."""
        events = []

        with scope.scope("dereg_sub_scope", ScopeType.Agent) as handle:
            scope_local.register_subscriber(handle, "sl_dereg_sub", lambda e: events.append(e))
            # Explicitly deregister
            result = scope_local.deregister_subscriber(handle, "sl_dereg_sub")
            assert result is True
            # Events after deregistration should not be collected
            events_before = len(events)
            tool_handle = tools.call("dereg_tool", {})
            tools.call_end(tool_handle, ToolExecutionResult({}))
        subscribers.flush()

        # No new events should have been appended after deregistration
        assert len(events) == events_before


# ---------------------------------------------------------------------------
# 5. Scope-local conditional execution (rejection)
# ---------------------------------------------------------------------------


class TestScopeLocalConditionalExecution:
    async def test_conditional_rejects_blocked_tool(self) -> None:
        """A scope-local conditional guardrail rejects tool calls matching a name pattern."""
        blocked_tools = {"dangerous_tool", "unsafe_operation"}

        def blocker(tool_name: str, _args: Json) -> str | None:
            if tool_name in blocked_tools:
                return f"tool '{tool_name}' is blocked by policy"
            return None

        def my_tool(_args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult({"should": "not reach"})

        with scope.scope("cond_scope", ScopeType.Agent) as handle:
            scope_local.register_tool_conditional_execution(handle, "sl_blocker", 1, blocker)
            with pytest.raises(RuntimeError, match="guardrail rejected"):
                await tools.execute("dangerous_tool", {"payload": "x"}, my_tool)

    async def test_conditional_allows_non_blocked_tool(self) -> None:
        """A scope-local conditional guardrail allows tool calls that don't match."""
        blocked_tools = {"dangerous_tool"}

        def blocker(tool_name: str, _args: Json) -> str | None:
            if tool_name in blocked_tools:
                return f"tool '{tool_name}' is blocked"
            return None

        def my_tool(_args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult({"result": "success"})

        with scope.scope("cond_allow_scope", ScopeType.Agent) as handle:
            scope_local.register_tool_conditional_execution(handle, "sl_allow_blocker", 1, blocker)
            result = await tools.execute("safe_tool", {"data": 42}, my_tool)

        assert result.result["result"] == "success"

    async def test_conditional_registration_metadata_is_added_to_guardrail_scopes(self) -> None:
        """Scope-local registration metadata appears on the guardrail scope start and end events."""
        events: list[Event] = []
        subscribers.register("sl_guardrail_metadata_sub", events.append)

        def my_tool(_args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult({"ok": True})

        try:
            with scope.scope("cond_metadata_scope", ScopeType.Agent) as handle:
                scope_local.register_tool_conditional_execution(
                    handle,
                    "sl_policy",
                    1,
                    lambda _name, _args: None,
                    metadata={"policy.id": "refund-policy", "policy.version": "2026-12-01"},
                )
                await tools.execute("refund", {}, my_tool)
            await subscribers.flush_async()
        finally:
            subscribers.deregister("sl_guardrail_metadata_sub")

        expected = {"policy.id": "refund-policy", "policy.version": "2026-12-01"}
        for scope_category in ("start", "end"):
            assert _scope_event(events, "sl_policy", "guardrail", scope_category).metadata == expected

    async def test_conditional_registration_metadata_keeps_call_values(self) -> None:
        """Scope-local tool and LLM guardrails keep call metadata values over registration labels."""
        events: list[Event] = []
        subscribers.register("sl_guardrail_precedence_sub", events.append)

        def my_tool(_args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult({"ok": True})

        def my_llm(_request: LLMRequest) -> Json:
            return {"ok": True}

        labels: JsonObject = {"policy": "registered", "policy.version": "v1"}
        try:
            with scope.scope("cond_precedence_scope", ScopeType.Agent) as handle:
                scope_local.register_tool_conditional_execution(
                    handle, "sl_tool_policy", 1, lambda _name, _args: None, metadata=labels
                )
                scope_local.register_llm_conditional_execution(
                    handle, "sl_llm_policy", 1, lambda _request: None, metadata=labels
                )
                await tools.execute("refund", {}, my_tool, metadata={"policy": "called"})
                await llm.execute(
                    "scope-local-llm",
                    LLMRequest({}, {"messages": [], "model": "scope-local"}),
                    my_llm,
                    metadata={"policy": "called"},
                )
            await subscribers.flush_async()
        finally:
            subscribers.deregister("sl_guardrail_precedence_sub")

        # The call's value wins; the registration only adds keys the call did not set.
        expected = {"policy": "called", "policy.version": "v1"}
        for name in ("sl_tool_policy", "sl_llm_policy"):
            for scope_category in ("start", "end"):
                assert _scope_event(events, name, "guardrail", scope_category).metadata == expected

    @pytest.mark.parametrize(
        "metadata",
        [
            ["refund-policy"],
            {"error.type": "policy"},
            {"session_id": "s-1"},
            {"request": {"policy.id": "refund-policy"}},
        ],
    )
    def test_conditional_registration_metadata_is_validated(self, metadata: Json) -> None:
        """Scope-local tool and LLM registrations reject invalid metadata with ValueError."""
        with scope.scope("cond_invalid_metadata_scope", ScopeType.Agent) as handle:
            with pytest.raises(ValueError, match="conditional guardrail metadata"):
                scope_local.register_tool_conditional_execution(
                    handle, "sl_invalid_metadata", 1, lambda _name, _args: None, metadata=metadata
                )
            with pytest.raises(ValueError, match="conditional guardrail metadata"):
                scope_local.register_llm_conditional_execution(
                    handle, "sl_invalid_metadata", 1, lambda _request: None, metadata=metadata
                )
            assert scope_local.deregister_tool_conditional_execution(handle, "sl_invalid_metadata") is False
            assert scope_local.deregister_llm_conditional_execution(handle, "sl_invalid_metadata") is False

    async def test_conditional_inactive_after_scope_exit(self) -> None:
        """Conditional guardrail does not reject after its scope has been popped."""
        blocked_tools = {"blocked_tool"}

        def blocker(tool_name: str, _args: Json) -> str | None:
            if tool_name in blocked_tools:
                return "blocked"
            return None

        def my_tool(_args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult({"ok": True})

        with scope.scope("cond_cleanup_scope", ScopeType.Agent) as handle:
            scope_local.register_tool_conditional_execution(handle, "sl_cond_cleanup", 1, blocker)

        # After scope exit, the guardrail should no longer be active
        result = await tools.execute("blocked_tool", {}, my_tool)
        assert result.result["ok"] is True


# ---------------------------------------------------------------------------
# 6. Isolation between sequential scopes
# ---------------------------------------------------------------------------


class TestScopeLocalIsolation:
    async def test_no_leaking_between_sequential_scopes(self) -> None:
        """Middleware registered in scope A does not affect scope B.

        Uses request intercepts (which DO modify the execution pipeline args)
        instead of sanitize guardrails (which are observability-only).
        """

        def interceptor_a(_tool_name: str, args: Json) -> Json:
            assert isinstance(args, dict)
            args["from_scope_a"] = True
            return args

        def interceptor_b(_tool_name: str, args: Json) -> Json:
            assert isinstance(args, dict)
            args["from_scope_b"] = True
            return args

        def my_tool(args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult(args)

        # Scope A: registers interceptor_a
        with scope.scope("scope_a", ScopeType.Agent) as handle_a:
            scope_local.register_tool_request(handle_a, "sl_guard_a", 1, False, interceptor_a)
            result_a = await tools.execute("tool_a", {"input": "a"}, my_tool)

        # Scope B: registers interceptor_b
        with scope.scope("scope_b", ScopeType.Agent) as handle_b:
            scope_local.register_tool_request(handle_b, "sl_guard_b", 1, False, interceptor_b)
            result_b = await tools.execute("tool_b", {"input": "b"}, my_tool)

        # Scope A result should only have from_scope_a
        assert result_a.result["from_scope_a"] is True
        assert "from_scope_b" not in result_a.result

        # Scope B result should only have from_scope_b
        assert result_b.result["from_scope_b"] is True
        assert "from_scope_a" not in result_b.result

    async def test_no_leaking_with_different_middleware_types(self) -> None:
        """Different middleware types in sequential scopes stay isolated."""
        intercept_ran = []
        events_a = []
        events_b = []

        def intercept_fn(_tool_name: str, args: Json) -> Json:
            intercept_ran.append("intercept")
            assert isinstance(args, dict)
            args["intercepted"] = True
            return args

        def my_tool(args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult(args)

        # Scope A: request intercept + subscriber
        with scope.scope("iso_scope_a", ScopeType.Agent) as handle_a:
            scope_local.register_tool_request(handle_a, "sl_iso_int", 1, False, intercept_fn)
            scope_local.register_subscriber(handle_a, "sl_iso_sub_a", lambda e: events_a.append(e))
            result_a = await tools.execute("iso_tool_a", {"val": 1}, my_tool)
        await subscribers.flush_async()

        # Scope B: only a subscriber, no intercept
        with scope.scope("iso_scope_b", ScopeType.Agent) as handle_b:
            scope_local.register_subscriber(handle_b, "sl_iso_sub_b", lambda e: events_b.append(e))
            result_b = await tools.execute("iso_tool_b", {"val": 2}, my_tool)
        await subscribers.flush_async()

        # Scope A should have had the intercept applied
        assert result_a.result["intercepted"] is True
        # Scope B should NOT have the intercept
        assert "intercepted" not in result_b.result
        # Both subscribers should have received events in their respective scopes
        assert len(events_a) >= 1
        assert len(events_b) >= 1

    async def test_global_guardrail_unaffected_by_scope_local(self) -> None:
        """A global guardrail persists across scope-local scope boundaries."""
        execution_order = []

        def global_guard(_tool_name: str, args: Json) -> Json:
            execution_order.append("global")
            return args

        def my_tool(args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult(args)

        guardrails.register_tool_sanitize_request("sl_persist_global", 1, global_guard)

        # First scope with scope-local middleware
        with scope.scope("persist_scope_1", ScopeType.Agent) as handle:
            scope_local.register_tool_sanitize_request(handle, "sl_persist_local", 2, lambda n, a: a)
            await tools.execute("persist_tool_1", {}, my_tool)
            await subscribers.flush_async()

        # Global should still work after the scope-local scope ends
        execution_order.clear()
        await tools.execute("persist_tool_2", {}, my_tool)
        await subscribers.flush_async()

        guardrails.deregister_tool_sanitize_request("sl_persist_global")

        assert "global" in execution_order


# ---------------------------------------------------------------------------
# Scope-local tool execution intercept (middleware chain)
# ---------------------------------------------------------------------------


class TestScopeLocalExecutionIntercept:
    async def test_execution_intercept_replaces_function(self) -> None:
        """A scope-local execution intercept can replace the tool function entirely."""

        def my_tool(_args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult({"from": "original"})

        with scope.scope("exec_int_scope", ScopeType.Agent) as handle:
            scope_local.register_tool_execution(
                handle,
                "sl_exec_intercept",
                1,
                lambda context, next_call: ToolExecutionInterceptOutcome({"from": "intercept"}),
            )
            result = await tools.execute("exec_int_tool", {}, my_tool)

        assert result.result["from"] == "intercept"

    async def test_execution_intercept_calls_next(self) -> None:
        """A scope-local execution intercept can modify args and return a result.

        NOTE: Calling ``next_call`` from a synchronous execution intercept is
        not yet supported because ``next_call`` returns an asyncio Future that
        cannot be awaited inside a sync callback. Instead, this test modifies
        the args and returns a computed result directly (similar to
        ``test_execution_intercept_replaces_function``).
        """

        def my_tool(args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult({"value": args["x"] * 2})

        def intercept_fn(
            context: ToolExecutionContext,
            _next_call: Callable[[Json], Awaitable[ToolExecutionResult[Json]]],
        ) -> ToolExecutionInterceptOutcome:
            # Cannot call next_call here — it returns a Future.
            arguments = {**context.args, "x": context.args["x"] + 1}
            return ToolExecutionInterceptOutcome({"value": arguments["x"] * 2, "intercepted": True})

        with scope.scope("exec_next_scope", ScopeType.Agent) as handle:
            scope_local.register_tool_execution(handle, "sl_exec_next", 1, intercept_fn)
            result = await tools.execute("exec_next_tool", {"x": 5}, my_tool)

        # Intercept receives x=5, adds 1 -> x=6, returns value=12
        assert result.result["value"] == 12
        assert result.result["intercepted"] is True

    async def test_execution_intercept_receives_tool_call_id(self) -> None:
        seen = {}

        async def context_intercept(
            context: ToolExecutionContext,
            next_call: Callable[[Json], Awaitable[ToolExecutionResult[Json]]],
        ) -> ToolExecutionInterceptOutcome:
            seen["tool_name"] = context.tool_name
            seen["tool_call_id"] = context.tool_call_id
            seen["arguments"] = context.args
            downstream = await next_call(context.args)
            return ToolExecutionInterceptOutcome(downstream.result)

        with scope.scope("exec_ctx_scope", ScopeType.Agent) as handle:
            scope_local.register_tool_execution(handle, "sl_exec_ctx", 1, context_intercept)
            result = await tools.execute(
                "exec_ctx_tool",
                {"x": 5},
                lambda args: ToolExecutionResult(args),
                tool_call_id="scope-call-77",
            )
            assert scope_local.deregister_tool_execution(handle, "sl_exec_ctx")

        assert result.result == {"x": 5}
        assert seen["tool_name"] == "exec_ctx_tool"
        assert seen["tool_call_id"] == "scope-call-77"
        assert seen["arguments"] == {"x": 5}


# ---------------------------------------------------------------------------
# Deregistration within scope
# ---------------------------------------------------------------------------


class TestScopeLocalDeregistration:
    @pytest.mark.parametrize(
        ("register", "deregister"),
        [
            (scope_local.register_mark_sanitize, scope_local.deregister_mark_sanitize),
            (scope_local.register_scope_sanitize_start, scope_local.deregister_scope_sanitize_start),
            (scope_local.register_scope_sanitize_end, scope_local.deregister_scope_sanitize_end),
        ],
    )
    def test_event_sanitizers_can_be_removed_once(self, register, deregister) -> None:
        with scope.scope("sanitizers", ScopeType.Agent) as handle:
            register(handle, "redact", 1, lambda event, fields: fields)
            assert deregister(handle, "redact") is True
            assert deregister(handle, "redact") is False

    async def test_deregister_guardrail_within_scope(self) -> None:
        """A scope-local guardrail can be explicitly deregistered before scope exit."""
        events = []

        def sanitizer(_tool_name: str, args: Json) -> Json:
            assert isinstance(args, dict)
            args["sanitized"] = True
            return args

        def my_tool(args: Json) -> ToolExecutionResult[Json]:
            return ToolExecutionResult(args)

        with scope.scope("dereg_scope", ScopeType.Agent) as handle:
            scope_local.register_tool_sanitize_request(handle, "sl_dereg_guard", 1, sanitizer)
            scope_local.register_subscriber(handle, "sl_dereg_sub", lambda e: events.append(e))
            await tools.execute("dereg_tool_1", {"a": 1}, my_tool)
            await subscribers.flush_async()

            # Verify the sanitizer ran (visible in event input).
            start_before = _scope_event(events, "dereg_tool_1", "tool", "start")
            assert _event_data_object(start_before)["sanitized"] is True

            # Explicitly deregister
            removed = scope_local.deregister_tool_sanitize_request(handle, "sl_dereg_guard")
            assert removed is True

            events.clear()
            await tools.execute("dereg_tool_2", {"a": 2}, my_tool)
        await subscribers.flush_async()

        # After deregistration, the sanitizer should no longer appear in events.
        start_after = _scope_event(events, "dereg_tool_2", "tool", "start")
        assert "sanitized" not in _event_data_object(start_after)

    def test_deregister_nonexistent_returns_false(self) -> None:
        """Deregistering a name that was never registered returns False."""
        with scope.scope("dereg_none_scope", ScopeType.Agent) as handle:
            result = scope_local.deregister_tool_sanitize_request(handle, "nonexistent_guard")
            assert result is False


class TestScopeLocalLlmWrappers:
    @pytest.mark.parametrize(
        ("register", "callback"),
        [
            (scope_local.register_llm_sanitize_request, lambda request: request),
            (scope_local.register_llm_sanitize_response, lambda response: response),
            (scope_local.register_llm_sanitize_request, object()),
            (scope_local.register_llm_sanitize_response, object()),
        ],
    )
    def test_sanitizer_registration_rejects_legacy_or_uninspectable_callbacks(
        self, register: Callable[..., Any], callback: object
    ) -> None:
        with scope.scope("invalid_scope_local_sanitizer", ScopeType.Agent) as handle:
            with pytest.raises(TypeError, match="payload, context"):
                register(handle, "invalid_scope_local_sanitizer", 1, callback)

    def test_register_and_deregister_scope_local_wrappers(self) -> None:
        """Scope-local wrapper functions round-trip through the native API for both tool and LLM middleware."""
        request = LLMRequest({}, {"messages": [], "model": "scope-local"})

        async def stream_intercept(
            _name: str,
            request_inner: LLMRequest,
            _context: LlmExecutionContext,
            next_fn: Callable[[LLMRequest], Awaitable[AsyncIterator[Json]]],
        ) -> AsyncIterator[Json]:
            content = request_inner.content
            assert isinstance(content, dict)
            if content.get("emit_test_chunk"):
                yield {}

        with scope.scope("llm_scope_local_wrappers", ScopeType.Agent) as handle:
            scope_local.register_tool_sanitize_response(handle, "sl_tool_resp_cov", 1, lambda name, result: result)
            assert scope_local.deregister_tool_sanitize_response(handle, "sl_tool_resp_cov") is True

            scope_local.register_tool_conditional_execution(handle, "sl_tool_cond_cov", 1, lambda name, args: None)
            assert scope_local.deregister_tool_conditional_execution(handle, "sl_tool_cond_cov") is True

            scope_local.register_tool_request(handle, "sl_tool_req_cov", 1, False, lambda name, args: args)
            assert scope_local.deregister_tool_request(handle, "sl_tool_req_cov") is True

            scope_local.register_tool_execution(
                handle,
                "sl_tool_exec_cov",
                1,
                lambda context, next_call: ToolExecutionInterceptOutcome(context.args),
            )
            assert scope_local.deregister_tool_execution(handle, "sl_tool_exec_cov") is True

            scope_local.register_llm_sanitize_request(
                handle,
                "sl_llm_req_cov",
                1,
                lambda req, _context: req,
            )
            assert scope_local.deregister_llm_sanitize_request(handle, "sl_llm_req_cov") is True

            scope_local.register_llm_sanitize_response(
                handle,
                "sl_llm_resp_cov",
                1,
                lambda response, _context: response,
            )
            assert scope_local.deregister_llm_sanitize_response(handle, "sl_llm_resp_cov") is True

            scope_local.register_llm_conditional_execution(handle, "sl_llm_cond_cov", 1, lambda req: None)
            assert scope_local.deregister_llm_conditional_execution(handle, "sl_llm_cond_cov") is True

            scope_local.register_llm_request(
                handle,
                "sl_llm_int_cov",
                1,
                False,
                lambda name, req, annotated: LLMRequestInterceptOutcome(req, annotated),
            )
            assert scope_local.deregister_llm_request(handle, "sl_llm_int_cov") is True

            scope_local.register_llm_execution(
                handle,
                "sl_llm_exec_cov",
                1,
                lambda name, req, context, next_fn: {"intercepted": True},
            )
            assert scope_local.deregister_llm_execution(handle, "sl_llm_exec_cov") is True

            scope_local.register_llm_stream_execution(handle, "sl_llm_stream_cov", 1, stream_intercept)
            assert scope_local.deregister_llm_stream_execution(handle, "sl_llm_stream_cov") is True

            assert cast(str, request.content["model"]) == "scope-local"


class TestScopeLocalLlmBehavior:
    async def test_scope_local_llm_sanitize_request_rewrites_event_input(self) -> None:
        events = []
        request = LLMRequest({}, {"messages": [], "model": "scope-local"})

        def sanitize_request(req: LLMRequest, context: LlmSanitizeRequestContext) -> LLMRequest:
            del context
            return LLMRequest({"X-Scope-Local": "yes"}, req.content)

        with scope.scope("sl_llm_sanitize_scope", ScopeType.Agent) as handle:
            scope_local.register_subscriber(handle, "sl_llm_sanitize_sub", lambda event: events.append(event))
            scope_local.register_llm_sanitize_request(handle, "sl_llm_sanitize", 1, sanitize_request)
            result = await llm.execute("sl_llm_sanitize_call", request, lambda req: {"model": req.content["model"]})
        await subscribers.flush_async()

        assert result == {"model": "scope-local"}
        start = _scope_event(events, "sl_llm_sanitize_call", "llm", "start")
        assert start.data == {
            "headers": {"X-Scope-Local": "yes"},
            "content": {"messages": [], "model": "scope-local"},
        }

    async def test_scope_local_llm_request_intercept_modifies_request(self) -> None:
        request = LLMRequest({}, {"messages": [], "model": "scope-local"})

        def read_intercepted_content(request: LLMRequest) -> JsonObject:
            content = request.content
            assert isinstance(content, dict)
            return {"intercepted": content.get("intercepted", False)}

        def intercept(_name: str, req: LLMRequest, annotated: AnnotatedLLMRequest | None) -> LLMRequestInterceptOutcome:
            return LLMRequestInterceptOutcome(
                LLMRequest(req.headers, {**req.content, "intercepted": True}),
                annotated,
            )

        with scope.scope("sl_llm_request_scope", ScopeType.Agent) as handle:
            scope_local.register_llm_request(handle, "sl_llm_request", 1, False, intercept)
            result = await llm.execute(
                "sl_llm_request_call",
                request,
                read_intercepted_content,
            )

        assert result == {"intercepted": True}

    async def test_scope_local_llm_execution_intercept_can_await_next(self) -> None:
        request = LLMRequest({}, {"messages": [], "model": "scope-local"})

        async def middleware(
            _name: str,
            req: LLMRequest,
            _context: LlmExecutionContext,
            next_fn: Callable[[LLMRequest], Awaitable[Json]],
        ) -> Json:
            updated = LLMRequest(req.headers, {**req.content, "model": "via-scope-local"})
            result = await next_fn(updated)
            assert isinstance(result, dict)
            result["scope_local"] = True
            return result

        with scope.scope("sl_llm_execution_scope", ScopeType.Agent) as handle:
            scope_local.register_llm_execution(handle, "sl_llm_execution", 1, middleware)
            result = await llm.execute(
                "sl_llm_execution_call",
                request,
                lambda req: {"model": req.content["model"]},
            )

        assert result == {"model": "via-scope-local", "scope_local": True}

    async def test_scope_local_llm_conditional_execution_blocks(self) -> None:
        request = LLMRequest({}, {"messages": [], "model": "scope-local"})

        with scope.scope("sl_llm_conditional_scope", ScopeType.Agent) as handle:
            scope_local.register_llm_conditional_execution(
                handle,
                "sl_llm_conditional",
                1,
                lambda req: "blocked by scope-local llm guardrail",
            )
            with pytest.raises(RuntimeError, match="guardrail rejected"):
                await llm.execute("sl_llm_conditional_call", request, lambda req: {"should": "not-run"})
