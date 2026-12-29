# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Exact plugin validation rejects settings owned by the layered host."""

from typing import cast

import pytest

from nemo_relay import plugin


@pytest.mark.parametrize("diagnostics", [None, True, {}, {"enabled": True}, {"enabled": "invalid"}])
def test_exact_validation_rejects_host_diagnostics(diagnostics):
    with pytest.raises(ValueError, match="diagnostics.*layered validation"):
        plugin.validate_exact({"version": 1, "components": [], "diagnostics": diagnostics})


def test_exact_validation_rejects_typed_host_diagnostics():
    with pytest.raises(ValueError, match="diagnostics.*layered validation"):
        plugin.validate_exact(plugin.PluginConfig(diagnostics={"enabled": True}))


def test_exact_validation_reports_non_json_plugin_diagnostics():
    class InvalidPlugin:
        def validate(self, config):
            return [object()]

    kind = "test.invalid-diagnostics"
    plugin.register(kind, cast(plugin.Plugin, InvalidPlugin()))
    try:
        report = plugin.validate_exact(plugin.PluginConfig(components=[plugin.ComponentSpec(kind=kind)]))
        assert any(
            item["code"] == "plugin.validate_failed" and "non-JSON diagnostics" in item["message"]
            for item in report["config"]["diagnostics"]
        )
    finally:
        plugin.deregister(kind)


def test_exact_validation_accepts_static_plugin_config():
    report = plugin.validate_exact(plugin.PluginConfig())
    assert report["dynamic_plugins"] == []


def test_all_builtin_kinds_are_available_without_component_helpers() -> None:
    assert {"observability", "pricing", "resource_metrics", "adaptive", "pii_redaction"} <= set(plugin.list_kinds())


@pytest.mark.parametrize("policy", ["ignore", "warn", "error"])
async def test_removed_guardrails_fails_validation_and_activation(policy):
    config = {
        "components": [{"kind": "nemo_guardrails", "enabled": True}],
        "policy": {"unknown_component": policy},
    }
    diagnostics = plugin.validate_exact(config)["config"]["diagnostics"]
    assert any(d["level"] == "error" and "removed in 1.0" in d["message"] for d in diagnostics)
    with pytest.raises(ValueError, match="removed in 1.0.*migration-guides"):
        await plugin.initialize(config)


async def test_disabled_removed_guardrails_does_not_block_activation():
    config = {"components": [{"kind": "nemo_guardrails", "enabled": False}]}
    assert plugin.validate_exact(config)["config"]["diagnostics"] == []
    async with plugin.activate(config):
        pass
