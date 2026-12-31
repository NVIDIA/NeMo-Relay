# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A real Python worker fixture for loaded OpenShell callback exchanges."""

from __future__ import annotations

import asyncio
import json
from typing import Any

from nemo_relay_plugin import PluginContext, WorkerPlugin, serve_plugin


def check(input_value: dict[str, Any]) -> dict[str, Any]:
    """Return phase-specific decisions with exchange-owned state."""
    context, event = input_value["context"], input_value["event"]
    state = json.loads(bytes(input_value["state"])) if input_value["state"] else {"counter": 0}
    for name, value in context["headers"] + context["request_headers"]:
        if name.lower() == "x-relay-smoke-case":
            state["case"] = value
    phase = event["phase"]
    if phase == "http_head":
        if state["counter"] != 0:
            raise ValueError("new exchange reused callback state")
        state["request_id"] = context["request_id"]
    elif phase in {"http_begin", "http_body"}:
        expected = 1 if phase == "http_begin" else 2
        if state["counter"] != expected or state["request_id"] != context["request_id"]:
            raise ValueError("exchange callback state was lost or shared")
    if context["path"] == "/relay-fixture/error":
        raise ValueError("intentional OpenShell fixture callback error")
    if context["path"] == "/relay-fixture/invalid":
        decision = {"action": "replace_text", "text": "invalid at preflight"}
    elif event["phase"] == "http_head":
        decision = {"action": "inspect_body"}
    elif state.get("case") == "http_request_deny" and event["phase"] == "http_body":
        decision = {"action": "deny"}
    elif state.get("case") == "http_request_raw_rewrite" and event["phase"] == "http_body":
        document = json.loads(bytes(event["data"]))
        document["metadata"]["relay_smoke_marker"] = "raw-request-rewritten"
        decision = {"action": "replace_bytes", "data": list(json.dumps(document).encode())}
    elif event["phase"] == "web_socket_upgrade":
        decision = {"action": "inspect_messages"}
    else:
        decision = {"action": "allow"}
    state["counter"] += 1
    return {"decision": decision, "state": list(json.dumps(state).encode())}


class OpenShellPlugin(WorkerPlugin):
    """Register the fixture through the regular worker SDK."""

    plugin_id = "fixture_openshell_python"

    def register(self, ctx: PluginContext, config: Any) -> None:
        del config
        ctx.openshell.register_check("smoke-policy", check)


if __name__ == "__main__":
    asyncio.run(serve_plugin(OpenShellPlugin()))
