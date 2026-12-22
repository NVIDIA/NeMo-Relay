# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Compare a local agent before and after adding Relay to its call sites."""

import asyncio
from typing import NamedTuple

import nemo_relay as relay


def model(request: relay.Json) -> dict[str, relay.Json]:
    """Stand in for an application-owned model client."""
    assert isinstance(request, dict)
    if "tool_result" in request:
        stock = request["tool_result"]
        assert type(stock) is int, "The model expects an integer stock count"
        return {"answer": f"In stock: {stock}"}
    return {"tool_args": {"item": request["item"]}}


class InventoryLookup:
    def __init__(self, error: LookupError | None) -> None:
        self.error = error
        self.calls = 0

    def __call__(self, args: relay.Json) -> int:
        self.calls += 1
        assert args == {"item": "demo"}
        if self.error is not None:
            raise self.error
        return 2


async def before(lookup: InventoryLookup) -> relay.Json:
    turn = model({"item": "demo"})
    stock = lookup(turn["tool_args"])
    return model({"tool_result": stock})


async def after(lookup: InventoryLookup) -> relay.Json:
    def call_model(request: relay.LLMRequest) -> relay.Json:
        return model(request.content)

    with relay.scope.scope("inventory-agent", relay.ScopeType.Agent):
        turn = await relay.llm.execute("request-tool", relay.LLMRequest({}, {"item": "demo"}), call_model)
        assert isinstance(turn, dict)
        stock = await relay.tools.execute(
            "lookup-stock", turn["tool_args"], lambda args: relay.ToolExecutionResult(lookup(args))
        )
        return await relay.llm.execute(
            "answer",
            relay.LLMRequest({}, {"tool_result": stock.result}),
            call_model,
        )


class Lifecycle(NamedTuple):
    name: str
    category: str
    phase: str
    uuid: str
    parent_uuid: str | None
    status: relay.Json


def check_trace(events: list[Lifecycle], original_scope: str, *, failed: bool) -> None:
    expected = {
        "inventory-agent": ("agent", "ERROR" if failed else "OK"),
        "request-tool": ("llm", "OK"),
        "lookup-stock": ("tool", "ERROR" if failed else "OK"),
    }
    if not failed:
        expected["answer"] = ("llm", "OK")
    observed_names = {event.name for event in events}
    assert observed_names == set(expected), (
        f"After flush, expected {sorted(expected)}, received {sorted(observed_names)}"
    )
    parent_uuid = original_scope
    for name, (category, status) in expected.items():
        starts = [event for event in events if event.name == name and event.phase == "start"]
        ends = [event for event in events if event.name == name and event.phase == "end"]
        assert len(starts) == len(ends) == 1, (
            f"{name}: expected one start and one end after flush, got {len(starts)} start and {len(ends)} end"
        )
        start, end = starts[0], ends[0]
        assert start.category == end.category == category, f"{name}: expected {category} events"
        assert start.uuid == end.uuid, f"{name}: start and end UUIDs differ"
        assert start.parent_uuid == end.parent_uuid == parent_uuid, f"{name}: unexpected parent UUID"
        assert end.status == status, f"{name}: expected end status {status}, got {end.status}"
        if name == "inventory-agent":
            parent_uuid = start.uuid


async def compare_runs(error: LookupError | None) -> None:
    baseline = InventoryLookup(error)
    instrumented = InventoryLookup(error)
    if error is None:
        expected = await before(baseline)
        actual = await after(instrumented)
        assert expected == {"answer": "In stock: 2"}
        assert actual == expected
    else:
        for run, lookup in ((before, baseline), (after, instrumented)):
            try:
                await run(lookup)
            except LookupError as raised:
                assert raised is error
            else:
                raise AssertionError("Expected the original tool exception")

    assert baseline.calls == instrumented.calls == 1, (baseline.calls, instrumented.calls)


async def main() -> None:
    if not __debug__:
        raise RuntimeError("Run the walkthrough with Python assertions enabled")

    events: list[Lifecycle] = []

    def record_lifecycle(event: relay.Event) -> None:
        if event.kind == "scope" and event.name in {"inventory-agent", "request-tool", "lookup-stock", "answer"}:
            metadata = event.metadata
            status = metadata.get("otel.status_code") if isinstance(metadata, dict) else None
            events.append(
                Lifecycle(event.name, event.category, event.scope_category, event.uuid, event.parent_uuid, status)
            )

    relay.subscribers.register("inventory-lifecycle", record_lifecycle)
    try:
        original_scope = relay.scope.get_handle().uuid
        for error in (None, LookupError("demo inventory unavailable")):
            try:
                await compare_runs(error)
            finally:
                await relay.subscribers.flush_async()
            assert relay.scope.get_handle().uuid == original_scope, "Agent scope is still active"
            check_trace(events, original_scope, failed=error is not None)
            events.clear()
    finally:
        removed = relay.subscribers.deregister("inventory-lifecycle")

    assert removed, "The demo subscriber was not registered at cleanup"
    print("Success and failure verified: same result or exception, one tool call per run, and complete Relay traces.")


if __name__ == "__main__":
    asyncio.run(main())
