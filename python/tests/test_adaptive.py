# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the adaptive plugin component API."""

import asyncio
from collections.abc import AsyncIterator, Awaitable, Callable
from dataclasses import dataclass, fields
from pathlib import Path
from typing import cast
from uuid import uuid4

import pytest
from async_helpers import resolve_async_result
from plugin_host_test_helper import activated_plugin_host, validate_plugin_config

from nemo_relay import (
    AnnotatedLLMRequest,
    Json,
    JsonObject,
    LlmExecutionContext,
    LLMRequest,
    LLMRequestInterceptOutcome,
    ScopeType,
    ToolExecutionResult,
    llm,
    plugin,
    scope,
    subscribers,
    tools,
)
from nemo_relay import adaptive as adaptive_module
from nemo_relay.adaptive import (
    ADAPTIVE_PLUGIN_KIND,
    AcgConfig,
    AcgStabilityThresholds,
    AdaptiveConfig,
    AdaptiveHintsConfig,
    BackendSpec,
    ComponentSpec,
    StateConfig,
    TelemetryConfig,
    ToolParallelismConfig,
)
from nemo_relay.runtime_registrations import RuntimeRegistrationKind


class TestAdaptiveConfigHelpers:
    def test_file_covers_native_cache_request_facts_regression(self) -> None:
        source = Path(__file__).read_text()
        runtime_call = "runtime" + ".build_cache_request_facts("
        annotated_request = "AnnotatedLLMRequest" + "("
        assert runtime_call in source
        assert annotated_request in source

    def test_backend_helpers(self) -> None:
        assert BackendSpec.in_memory().to_dict() == {"kind": "in_memory", "config": {}}
        assert BackendSpec.redis("redis://127.0.0.1:6379").to_dict() == {
            "kind": "redis",
            "config": {"url": "redis://127.0.0.1:6379", "key_prefix": "nemo_relay:"},
        }

    def test_backend_helper_normalizes_nested_dataclass_config(self) -> None:
        @dataclass
        class NestedHint:
            path: str
            enabled: bool = True

        backend = BackendSpec(
            kind="custom",
            config={"hints": [NestedHint(path="nvext.agent_hints")]},
        )

        assert backend.to_dict() == {
            "kind": "custom",
            "config": {"hints": [{"path": "nvext.agent_hints", "enabled": True}]},
        }

    def test_section_helpers(self) -> None:
        assert TelemetryConfig(learners=["latency_sensitivity"]).to_dict() == {"learners": ["latency_sensitivity"]}
        assert AdaptiveHintsConfig().to_dict()["priority"] == 100
        assert ToolParallelismConfig().to_dict()["mode"] == "observe_only"

    def test_adaptive_component_wraps_as_plugin_component(self) -> None:
        wrapped = ComponentSpec(AdaptiveConfig()).to_dict()
        assert wrapped["kind"] == ADAPTIVE_PLUGIN_KIND

    def test_validate_adaptive_plugin_component_warns_missing_state(self) -> None:
        report = validate_plugin_config(
            plugin.PluginConfig(components=[ComponentSpec(AdaptiveConfig(telemetry=TelemetryConfig()))])
        )
        assert any(diag["code"] == "adaptive.section_disabled_missing_state" for diag in report["diagnostics"])

    def test_plugin_component_spec_normalizes_lists_of_dataclasses(self) -> None:
        @dataclass
        class ExampleConfig:
            name: str
            weights: list[int]

        component = plugin.ComponentSpec(
            kind="python.example_plugin",
            config={"rules": [ExampleConfig(name="alpha", weights=[1, 2, 3])]},
        )

        assert component.to_dict()["config"] == {
            "rules": [{"name": "alpha", "weights": [1, 2, 3]}],
        }

    def test_direct_entrypoints_reject_the_moved_response_cache_section(self) -> None:
        legacy: dict[str, object] = {"version": 1, "response_cache": {"namespace": "dev", "ttl_seconds": 60}}
        report = adaptive_module.validate_config(legacy)
        errors = [diag["code"] for diag in report["diagnostics"] if diag["level"] == "error"]
        assert errors == ["adaptive.response_cache_moved"]
        with pytest.raises(RuntimeError, match="nvidia.response_cache"):
            adaptive_module.AdaptiveRuntime(legacy)
        assert adaptive_module.validate_config({"version": 1})["diagnostics"] == []

    def test_set_latency_sensitivity_accepts_positive_integer(self) -> None:
        adaptive_module.set_latency_sensitivity(1)

    def test_acg_config_exposes_canonical_threshold_shape(self) -> None:
        assert [field.name for field in fields(AcgConfig)] == [
            "provider",
            "observation_window",
            "priority",
            "stability_thresholds",
        ]
        assert AcgStabilityThresholds().to_dict() == {
            "stable_threshold": 0.95,
            "semi_stable_threshold": 0.5,
            "min_observations_for_full_confidence": 20,
        }
        assert AcgConfig(provider="openai").to_dict() == {
            "provider": "openai",
            "observation_window": 100,
            "priority": 50,
            "stability_thresholds": {
                "stable_threshold": 0.95,
                "semi_stable_threshold": 0.5,
                "min_observations_for_full_confidence": 20,
            },
        }


class TestAdaptivePluginConfiguration:
    async def test_adaptive_runtime_build_cache_request_facts_uses_native_bridge(self) -> None:
        runtime = adaptive_module.AdaptiveRuntime(
            AdaptiveConfig(
                agent_id="test-adaptive-request-facts",
                state=StateConfig(backend=BackendSpec.in_memory()),
                acg=AcgConfig(provider="anthropic"),
            ).to_dict()
        )

        await runtime.register()
        try:
            facts = runtime.build_cache_request_facts(
                provider="anthropic",
                request_id="00000000-0000-0000-0000-000000000101",
                annotated_request=AnnotatedLLMRequest(
                    [
                        {"role": "system", "content": "You are a careful planner"},
                        {"role": "user", "content": "Find sources about caching"},
                    ],
                    model="claude-sonnet-4-20250514",
                ),
                agent_id="test-adaptive-request-facts",
            )
            assert facts == {
                "missing_facts": ["acg_stability_unavailable"],
                "provider": "anthropic",
                "stable_prefix_length": 0,
            }
        finally:
            runtime.deregister()
            await runtime.shutdown()

    async def test_adaptive_runtime_build_cache_request_facts_supports_openai_provider(self) -> None:
        runtime = adaptive_module.AdaptiveRuntime(
            AdaptiveConfig(
                agent_id="test-adaptive-openai-request-facts",
                state=StateConfig(backend=BackendSpec.in_memory()),
                acg=AcgConfig(provider="openai"),
            ).to_dict()
        )

        await runtime.register()
        try:
            facts = runtime.build_cache_request_facts(
                provider="openai",
                request_id="00000000-0000-0000-0000-000000000103",
                annotated_request=AnnotatedLLMRequest(
                    [
                        {"role": "system", "content": "You are a careful planner"},
                        {"role": "user", "content": "Find sources about caching"},
                    ],
                    model="gpt-4.1-mini",
                ),
                agent_id="test-adaptive-openai-request-facts",
            )
            assert facts == {
                "missing_facts": ["acg_stability_unavailable"],
                "provider": "openai",
                "stable_prefix_length": 0,
            }
        finally:
            runtime.deregister()
            await runtime.shutdown()

    def test_adaptive_runtime_bind_scope_requires_registration(self) -> None:
        runtime = adaptive_module.AdaptiveRuntime(
            AdaptiveConfig(
                agent_id="test-adaptive-translate-registration",
                state=StateConfig(backend=BackendSpec.in_memory()),
                acg=AcgConfig(provider="anthropic"),
            ).to_dict()
        )

        with scope.scope("adaptive-runtime-registration", ScopeType.Agent) as handle:
            with pytest.raises(RuntimeError, match="must be registered"):
                runtime.bind_scope(handle)

    async def test_adaptive_runtime_bind_scope_passes_through_without_state(self) -> None:
        runtime = adaptive_module.AdaptiveRuntime(
            AdaptiveConfig(
                agent_id="test-adaptive-translate-runtime",
                state=StateConfig(backend=BackendSpec.in_memory()),
                acg=AcgConfig(provider="anthropic"),
            ).to_dict()
        )

        await runtime.register()
        try:
            request = LLMRequest(
                {},
                {
                    "messages": [{"role": "user", "content": "Hello"}],
                    "system": "You are helpful.",
                    "model": "claude-sonnet-4-20250514",
                },
            )
            with scope.scope("adaptive-runtime-translate", ScopeType.Agent) as handle:
                runtime.bind_scope(handle)
                translated = await resolve_async_result(llm.request_intercepts("anthropic", request))
                assert translated.request.content == {
                    "messages": [{"role": "user", "content": "Hello"}],
                    "system": "You are helpful.",
                    "model": "claude-sonnet-4-20250514",
                }
        finally:
            runtime.deregister()
            await runtime.shutdown()

    async def test_adaptive_runtime_register_retries_after_cancellation(self) -> None:
        attempts: asyncio.Queue[None] = asyncio.Queue()
        released = asyncio.Event()

        async def hold_connection(_reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
            attempts.put_nowait(None)
            await released.wait()
            writer.close()
            await writer.wait_closed()

        server = await asyncio.start_server(hold_connection, "127.0.0.1", 0)
        port = server.sockets[0].getsockname()[1]
        runtime = adaptive_module.AdaptiveRuntime(
            AdaptiveConfig(
                agent_id="test-adaptive-cancelled-register",
                state=StateConfig(backend=BackendSpec.redis(f"redis://127.0.0.1:{port}")),
            ).to_dict()
        )
        try:
            async with asyncio.timeout(5):
                first = asyncio.ensure_future(runtime.register())
                await attempts.get()
                first.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await first

                second = asyncio.ensure_future(runtime.register())
                reached = asyncio.ensure_future(attempts.get())
                done, _ = await asyncio.wait({second, reached}, return_when=asyncio.FIRST_COMPLETED)
                assert reached in done
                second.cancel()
                await asyncio.wait({second})

                await runtime.shutdown()
        finally:
            released.set()
            server.close()
            await server.wait_closed()

    async def test_configure_report_and_clear(self) -> None:
        activation = await plugin.initialize(
            plugin.PluginConfig(
                components=[
                    ComponentSpec(
                        AdaptiveConfig(
                            state=StateConfig(backend=BackendSpec.in_memory()),
                            telemetry=TelemetryConfig(learners=["latency_sensitivity"]),
                            adaptive_hints=AdaptiveHintsConfig(),
                            tool_parallelism=ToolParallelismConfig(),
                        )
                    )
                ]
            )
        )
        try:
            report = activation.report["config"]
            assert report["diagnostics"] == []
            assert activation.report["config"] == report
            assert activation.is_active
        finally:
            await activation.close()
        assert not activation.is_active

    async def test_configure_allows_normal_llm_call(self) -> None:
        async with activated_plugin_host(
            plugin.PluginConfig(
                components=[
                    ComponentSpec(
                        AdaptiveConfig(
                            state=StateConfig(backend=BackendSpec.in_memory()),
                            telemetry=TelemetryConfig(learners=["latency_sensitivity"]),
                            adaptive_hints=AdaptiveHintsConfig(),
                            tool_parallelism=ToolParallelismConfig(),
                        )
                    )
                ]
            )
        ):

            def my_llm(_request: LLMRequest) -> Json:
                return {"response": "ok"}

            request = LLMRequest({}, {"messages": []})
            result = await llm.execute("test-model", request, my_llm)
            assert result["response"] == "ok"

    async def test_python_plugin_is_called_from_core_plugin_system(self) -> None:
        class HeaderPlugin:
            def validate(self, plugin_config: dict[str, Json]) -> list[dict[str, str]]:
                return [
                    {
                        "level": "warning",
                        "code": "plugin.python_validate_called",
                        "component": "python.test_plugin",
                        "message": f"validated priority={plugin_config.get('priority', 0)}",
                    }
                ]

            def register(self, plugin_config: dict[str, Json], context: plugin.PluginContext) -> None:
                priority = plugin_config.get("priority", 33)

                def intercept(
                    _name: str, request: LLMRequest, annotated: AnnotatedLLMRequest | None
                ) -> LLMRequestInterceptOutcome:
                    headers = dict(request.headers)
                    headers["x-python-plugin"] = f"priority:{priority}"
                    return LLMRequestInterceptOutcome(LLMRequest(headers, request.content), annotated)

                async def llm_exec_intercept(
                    _name: str,
                    request: LLMRequest,
                    _context: LlmExecutionContext,
                    next_call: Callable[[LLMRequest], Awaitable[Json]],
                ) -> Json:
                    response = await next_call(request)
                    assert isinstance(response, dict)
                    response["x-python-llm-exec"] = f"priority:{priority}"
                    return response

                async def llm_stream_exec_intercept(
                    _name: str,
                    request: LLMRequest,
                    _context: LlmExecutionContext,
                    next_call: Callable[[LLMRequest], Awaitable[AsyncIterator[Json]]],
                ) -> AsyncIterator[Json]:
                    stream = await next_call(request)

                    async def gen() -> AsyncIterator[Json]:
                        async for chunk in stream:
                            assert isinstance(chunk, dict)
                            chunk["x-python-llm-stream-exec"] = f"priority:{priority}"
                            yield chunk

                    return gen()

                def tool_request_intercept(_name: str, args: Json) -> Json:
                    return {**args, "x-python-tool-plugin": f"priority:{priority}"}

                context.register_llm_request_intercept(
                    "python_header",
                    priority,
                    False,
                    intercept,
                )
                context.register_llm_execution_intercept(
                    "python_exec",
                    priority,
                    llm_exec_intercept,
                )
                context.register_llm_stream_execution_intercept(
                    "python_stream_exec",
                    priority,
                    llm_stream_exec_intercept,
                )
                context.register_tool_request_intercept(
                    "python_tool_request",
                    priority,
                    False,
                    tool_request_intercept,
                )

        plugin.register("python.test_plugin", HeaderPlugin())
        wrapped_config = plugin.PluginConfig(
            components=[
                ComponentSpec(AdaptiveConfig(adaptive_hints=AdaptiveHintsConfig())),
                plugin.ComponentSpec(
                    kind="python.test_plugin",
                    config={"priority": 17},
                ),
            ]
        )
        try:
            report = validate_plugin_config(wrapped_config)
            assert any(diag["code"] == "plugin.python_validate_called" for diag in report["diagnostics"])

            async with activated_plugin_host(wrapped_config):

                def my_llm(request: LLMRequest) -> Json:
                    return {
                        "seen_header": request.headers["x-python-plugin"],
                        "seen_exec": request.headers.get("x-missing", "base"),
                    }

                request = LLMRequest({}, {"messages": []})
                result = await llm.execute("test-model", request, my_llm)
                assert result["seen_header"] == "priority:17"
                assert result["x-python-llm-exec"] == "priority:17"

                def my_tool(args: Json) -> ToolExecutionResult[Json]:
                    return ToolExecutionResult(args)

                tool_result = await tools.execute("search", {"query": "test"}, my_tool)
                assert tool_result.result["x-python-tool-plugin"] == "priority:17"

                def my_stream_llm(_request: LLMRequest) -> AsyncIterator[Json]:
                    async def gen() -> AsyncIterator[Json]:
                        yield {"token": "hello"}

                    return gen()

                collected: list[JsonObject] = []

                def collector(chunk: Json) -> None:
                    collected.append(cast(JsonObject, chunk))

                def finalizer() -> Json:
                    return {"count": len(collected)}

                stream = await llm.stream_execute(
                    "test-model-stream",
                    request,
                    my_stream_llm,
                    collector,
                    finalizer,
                )
                async for chunk in stream:
                    assert isinstance(chunk, dict)
                    assert chunk["x-python-llm-stream-exec"] == "priority:17"
                assert collected[0]["x-python-llm-stream-exec"] == "priority:17"
        finally:
            plugin.deregister("python.test_plugin")

    def test_list_kinds_includes_registered_plugin(self) -> None:
        class MarkerPlugin(plugin.Plugin):
            def validate(self, plugin_config: dict[str, Json]) -> None:
                return None

            def register(self, plugin_config: dict[str, Json], context: plugin.PluginContext) -> None:
                return None

        plugin.register("python.list_kinds_plugin", MarkerPlugin())
        try:
            assert "python.list_kinds_plugin" in plugin.list_kinds()
        finally:
            plugin.deregister("python.list_kinds_plugin")


async def test_plugin_context_conditional_gate_fails_open_and_clears() -> None:
    suffix = uuid4().hex
    kind = f"python.context_gate.{suffix}"
    target = f"python-context-gate-target-{suffix}"
    observed: list[str] = []
    observed_kinds: list[set[RuntimeRegistrationKind]] = []

    class GatePlugin(plugin.Plugin):
        def validate(self, plugin_config: JsonObject) -> list[plugin.ConfigDiagnostic] | None:
            return None

        def register(self, plugin_config: JsonObject, context: plugin.PluginContext) -> None:
            def fail(kinds: set[RuntimeRegistrationKind], _name: str) -> str | None:
                observed_kinds.append(kinds)
                raise RuntimeError("expected gate failure")

            context.register_conditional_middleware_guardrail(
                "failing-gate",
                {RuntimeRegistrationKind.SUBSCRIBER},
                target,
                fail,
            )

    subscribers.register(target, lambda event: observed.append(event.name))
    plugin.register(kind, GatePlugin())
    activation: plugin.PluginHostActivation | None = None
    try:
        activation = await plugin.initialize(plugin.PluginConfig(components=[plugin.ComponentSpec(kind=kind)]))
        scope.event("python-context-gate-fail-open")
        await subscribers.flush_async()
        assert observed[-1] == "python-context-gate-fail-open"
        assert observed_kinds[-1] == {RuntimeRegistrationKind.SUBSCRIBER}
        assert all(type(kind) is RuntimeRegistrationKind for kind in observed_kinds[-1])
        await activation.close()
        scope.event("python-context-gate-cleared")
        await subscribers.flush_async()
        assert observed[-1] == "python-context-gate-cleared"
    finally:
        if activation is not None:
            await activation.close()
        plugin.deregister(kind)
        subscribers.deregister(target)


async def test_failed_plugin_activation_rolls_back_conditional_gate() -> None:
    suffix = uuid4().hex
    kind = f"python.context_gate_rollback.{suffix}"
    target = f"python-context-gate-rollback-target-{suffix}"
    observed: list[str] = []

    class FailingPlugin(plugin.Plugin):
        def validate(self, plugin_config: JsonObject) -> list[plugin.ConfigDiagnostic] | None:
            return None

        def register(self, plugin_config: JsonObject, context: plugin.PluginContext) -> None:
            context.register_conditional_middleware_guardrail(
                "rollback-gate",
                {RuntimeRegistrationKind.SUBSCRIBER},
                target,
                lambda _kinds, _name: "activation in progress",
            )
            raise RuntimeError("expected activation failure")

    subscribers.register(target, lambda event: observed.append(event.name))
    plugin.register(kind, FailingPlugin())
    try:
        with pytest.raises(RuntimeError, match="expected activation failure"):
            await plugin.initialize(plugin.PluginConfig(components=[plugin.ComponentSpec(kind=kind)]))
        scope.event("python-context-gate-rolled-back")
        await subscribers.flush_async()
        assert observed[-1] == "python-context-gate-rolled-back"
    finally:
        plugin.deregister(kind)
        subscribers.deregister(target)
