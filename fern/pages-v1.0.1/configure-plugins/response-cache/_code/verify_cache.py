# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Verify model caching, tool caching, and offline trace playback."""

import argparse
import asyncio
import json
from pathlib import Path

import nemo_relay as relay
from nemo_relay import codecs, llm, plugin, tools


async def verify(phase, config):
    provider_calls = 0
    tool_calls = 0

    async def provider(request):
        nonlocal provider_calls
        provider_calls += 1
        if phase == "replay":
            raise RuntimeError("The live provider is unavailable during replay")
        return {
            "id": f"chatcmpl-{provider_calls}",
            "object": "chat.completion",
            "created": 0,
            "model": "verification-model",
            "choices": [
                {
                    "index": 0,
                    "message": {"role": "assistant", "content": "local answer"},
                    "finish_reason": "stop",
                }
            ],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        }

    async def call_model(prompt):
        request = relay.LLMRequest(
            {},
            {
                "model": "verification-model",
                "messages": [{"role": "user", "content": prompt}],
                "temperature": 0,
            },
        )
        return await llm.execute(
            "verification-provider",
            request,
            provider,
            model_name="verification-model",
            codec=codecs.OpenAIChatCodec(),
            response_codec=codecs.OpenAIChatCodec(),
        )

    async def lookup_product(arguments):
        nonlocal tool_calls
        tool_calls += 1
        return relay.ToolExecutionResult({"id": arguments["id"], "name": "Sample product"})

    async with plugin.activate({}, config) as activation:
        selected = {entry["plugin_id"] for entry in activation.report["dynamic_plugins"] if entry["selected"]}
        assert "nvidia.response_cache" in selected, "Response Cache plugin is not loaded"

        first = await call_model("verification request")
        assert first["choices"][0]["message"]["content"] == "local answer", first

        if phase == "cache":
            second = await call_model("verification request")
            assert first == second, "The cached response changed"
            assert provider_calls == 1, f"Expected one provider call, got {provider_calls}"
            await call_model("a different request")
            assert provider_calls == 2, "A different request did not call the provider"

            one = await tools.execute("lookup_product", {"id": "A"}, lookup_product)
            two = await tools.execute("lookup_product", {"id": "A"}, lookup_product)
            assert one.result == two.result, "The cached tool result changed"
            assert tool_calls == 1, f"Expected one tool execution, got {tool_calls}"
        else:
            expected_calls = 1 if phase == "record" else 0
            assert provider_calls == expected_calls, f"Unexpected provider calls: {provider_calls}"

    if phase == "cache":
        events = [json.loads(line) for line in Path("logs/events.jsonl").read_text().splitlines()]
        hits = {
            event.get("metadata", {}).get("nemo_relay.response_cache.surface")
            for event in events
            if event.get("kind") == "mark"
            and event.get("name") == "response_cache"
            and event.get("data", {}).get("status") == "hit"
        }
        assert {"llm", "tool"} <= hits, f"Missing model or tool hit marks: {hits}"
        print("RELAY_CACHE_MODEL_OK")
        print("RELAY_CACHE_TOOL_OK")
        print("RELAY_CACHE_EVENTS_OK")
    elif phase == "record":
        print("RELAY_CACHE_RECORD_OK")
    else:
        print("RELAY_CACHE_REPLAY_OFFLINE_OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["cache", "record", "replay"])
    parser.add_argument("--config", type=Path, help="Explicit plugins.toml file")
    args = parser.parse_args()
    if args.config is not None and not args.config.is_file():
        parser.error("--config must point to a file")
    asyncio.run(verify(args.phase, args.config))
