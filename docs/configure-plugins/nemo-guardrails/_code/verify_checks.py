# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Check the native plugin against a real Guardrails hooks server."""

import argparse
import asyncio
from pathlib import Path

import nemo_relay as relay
from nemo_relay import plugin, tools


async def verify(phase, config):
    calls = 0

    async def search(arguments):
        nonlocal calls
        calls += 1
        return relay.ToolExecutionResult({"query": arguments["query"]})

    async with plugin.activate({}, config) as activation:
        selected = {entry["plugin_id"] for entry in activation.report["dynamic_plugins"] if entry["selected"]}
        assert "nvidia.nemo_guardrails" in selected, "Guardrails plugin is not loaded"

        if phase == "allow-deny":
            result = await tools.execute("search", {"query": "weather"}, search)
            assert result.result == {"query": "weather"}, result.result
            assert calls == 1, f"Expected one tool execution, got {calls}"
            print("RELAY_GUARDRAILS_ALLOW_OK")
            query = ""
            expected_error = "NeMo Guardrails blocked tool call 'search'"
        else:
            query = "weather"
            expected_error = "NeMo Guardrails check failed for tool call 'search'"

        calls_before = calls
        try:
            await tools.execute("search", {"query": query}, search)
        except RuntimeError as error:
            assert expected_error in str(error), str(error)
        else:
            raise AssertionError("Expected the plugin to block the tool call")
        assert calls == calls_before, "The blocked tool body executed"

    if phase == "allow-deny":
        print("RELAY_GUARDRAILS_DENY_OK")
    else:
        print("RELAY_GUARDRAILS_UNAVAILABLE_OK")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["allow-deny", "unavailable"])
    parser.add_argument("--config", type=Path, help="Explicit plugins.toml file")
    args = parser.parse_args()
    if args.config is not None and not args.config.is_file():
        parser.error("--config must point to a file")
    asyncio.run(verify(args.phase, args.config))
