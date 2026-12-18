# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the built-in PII redaction plugin config helpers."""

from __future__ import annotations

from pathlib import Path

import pytest
from plugin_host_test_helper import validate_plugin_config

from nemo_relay import AnnotatedLLMRequest, LLMRequest, codecs, llm, plugin, subscribers
from nemo_relay.pii_redaction import (
    PII_REDACTION_PLUGIN_KIND,
    BuiltinConfig,
    ComponentSpec,
    ConfigPolicy,
    DocumentTarget,
    LocalModelConfig,
    PiiRedactionConfig,
    PiiRedactionProfile,
    validate_config,
)


class TestPiiRedactionConfigHelpers:
    def test_targeted_profile_validates(self) -> None:
        config = PiiRedactionConfig(
            mode="targeted",
            targets=[DocumentTarget("llm.response.normalized", globs=["/reasoning_parts/*/text"])],
            builtin=BuiltinConfig(action="redact", detector="email"),
        )
        assert not validate_config(config)["diagnostics"]

    def test_profiles_omit_default_legacy_fields(self) -> None:
        config = PiiRedactionConfig(
            profiles=[
                PiiRedactionProfile(priority=10, builtin=BuiltinConfig(action="mask", detector="email")),
                PiiRedactionProfile(
                    mode="targeted",
                    targets=[DocumentTarget("llm.response.normalized", globs=["/reasoning_parts/*/text"])],
                    builtin=BuiltinConfig(action="redact", detector="api_key"),
                ),
                {"enabled": False, "builtin": {"action": "redact", "detector": "phone"}},
            ]
        )

        assert config.to_dict() == {
            "version": 1,
            "profiles": [
                {
                    "enabled": True,
                    "mode": "builtin",
                    "priority": 10,
                    "builtin": {"action": "mask", "target_paths": [], "target_path_globs": [], "detector": "email"},
                },
                {
                    "enabled": True,
                    "mode": "targeted",
                    "priority": 100,
                    "targets": [
                        {"document": "llm.response.normalized", "paths": [], "globs": ["/reasoning_parts/*/text"]}
                    ],
                    "builtin": {"action": "redact", "target_paths": [], "target_path_globs": [], "detector": "api_key"},
                },
                {"enabled": False, "builtin": {"action": "redact", "detector": "phone"}},
            ],
            "policy": {"unknown_component": "warn", "unknown_field": "warn", "unsupported_value": "error"},
        }
        assert validate_config(config)["diagnostics"] == []

        mixed = validate_config(
            PiiRedactionConfig(
                input=False, profiles=[PiiRedactionProfile(builtin=BuiltinConfig(action="redact", detector="email"))]
            )
        )
        assert [(item["field"], item["message"]) for item in mixed["diagnostics"]] == [
            ("input", "legacy field 'input' cannot be combined with profiles")
        ]

    def test_empty_profiles_list_reaches_relay(self) -> None:
        builtin = BuiltinConfig(action="redact", detector="email")

        empty = PiiRedactionConfig(builtin=builtin, profiles=[])
        assert empty.to_dict()["profiles"] == []
        diagnostics = validate_config(empty)["diagnostics"]
        assert ("profiles", "profiles must contain at least one enabled redaction profile") in [
            (item["field"], item["message"]) for item in diagnostics
        ]

        omitted = PiiRedactionConfig(builtin=builtin)
        assert "profiles" not in omitted.to_dict()
        assert omitted.to_dict()["mode"] == "builtin"
        assert validate_config(omitted)["diagnostics"] == []

    @pytest.mark.parametrize("preserve_edits", [True, False])
    async def test_targeted_request_verifies_opted_in_python_codec(self, preserve_edits: bool) -> None:
        class CustomCodec:
            supports_request_redaction = True

            def decode(self, request: LLMRequest) -> AnnotatedLLMRequest:
                return codecs.OpenAIChatCodec().decode(request)

            def encode(self, annotated: AnnotatedLLMRequest, original: LLMRequest) -> LLMRequest:
                if preserve_edits:
                    return codecs.OpenAIChatCodec().encode(annotated, original)
                return original

        secret = "private-fixture-text"
        content = {"model": "fixture", "messages": [{"role": "user", "content": secret}]}
        config = plugin.PluginConfig(
            components=[
                ComponentSpec(
                    PiiRedactionConfig(
                        mode="targeted",
                        targets=[DocumentTarget("llm.request.normalized", paths=["/messages/0/content"])],
                        builtin=BuiltinConfig(action="redact", pattern=secret),
                    )
                )
            ]
        )
        events = []
        name = "targeted-python-codec"
        subscribers.register(name, events.append)

        def upstream(request: LLMRequest) -> str:
            assert request.content == content
            return "answer"

        try:
            async with plugin.activate(config):
                assert await llm.execute(name, LLMRequest({}, content), upstream, codec=CustomCodec()) == "answer"
                await subscribers.flush_async()
        finally:
            subscribers.deregister(name)

        (start,) = [e for e in events if e.name == name and e.scope_category == "start"]
        if preserve_edits:
            assert start.data == {
                "content": {"model": "fixture", "messages": [{"role": "user", "content": "[REDACTED]"}]},
                "headers": {},
            }
        else:
            assert start.data is None

    def test_defaults_and_component_wrapper(self) -> None:
        assert BuiltinConfig().to_dict() == {
            "action": "remove",
            "target_paths": [],
            "target_path_globs": [],
        }
        assert ConfigPolicy().to_dict() == {
            "unknown_component": "warn",
            "unknown_field": "warn",
            "unsupported_value": "error",
        }
        assert LocalModelConfig().to_dict() == {}

        assert BuiltinConfig(
            preset="trajectory_context",
            custom_mark_payload_policy="preserve",
            metric_string_attribute_allowlist={"gen_ai.operation.name": ["chat"]},
        ).to_dict() == {
            "preset": "trajectory_context",
            "custom_mark_payload_policy": "preserve",
            "metric_string_attribute_allowlist": {"gen_ai.operation.name": ["chat"]},
        }

        trajectory_report = validate_config(PiiRedactionConfig(builtin=BuiltinConfig(preset="trajectory_context")))
        assert trajectory_report["diagnostics"] == []

        wrapped = ComponentSpec(PiiRedactionConfig()).to_dict()
        assert wrapped["kind"] == PII_REDACTION_PLUGIN_KIND
        assert wrapped["enabled"] is True
        wrapped_config = wrapped["config"]
        assert isinstance(wrapped_config, dict)
        assert wrapped_config["version"] == 1
        assert wrapped_config["mode"] == "builtin"
        assert wrapped_config["mark"] is True

        opted_out = PiiRedactionConfig(mark=False).to_dict()
        assert opted_out["mark"] is False

    def test_validation_rejects_bad_values(self, tmp_path: Path, monkeypatch) -> None:
        config_home = tmp_path / "config"
        relay_config = config_home / "nemo-relay"
        relay_config.mkdir(parents=True)
        (relay_config / "plugins.toml").write_text("{", encoding="utf-8")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))

        report = validate_config(
            PiiRedactionConfig(
                input=False,
                output=False,
                builtin=BuiltinConfig(
                    action="mask",
                    detector="not_a_detector",
                ),
            )
        )
        assert any(diag.get("field") == "builtin.detector" for diag in report["diagnostics"])

    def test_component_configures_plugin_validation(self) -> None:
        report = validate_plugin_config(
            plugin.PluginConfig(
                components=[
                    ComponentSpec(
                        PiiRedactionConfig(
                            input=False,
                            output=False,
                            builtin=BuiltinConfig(
                                action="mask",
                                detector="email",
                            ),
                        )
                    )
                ]
            )
        )
        assert report["diagnostics"] == []

    async def test_initialize_and_activate_reject_no_enabled_surfaces_with_value_error(self) -> None:
        config = plugin.PluginConfig(
            components=[
                ComponentSpec(
                    PiiRedactionConfig(
                        input=False,
                        output=False,
                        mark=False,
                        tool_input=False,
                        tool_output=False,
                    )
                )
            ]
        )

        report = validate_plugin_config(config)
        assert any(
            diagnostic["message"] == "at least one redaction surface must be enabled"
            for diagnostic in report["diagnostics"]
        )

        with pytest.raises(ValueError, match="at least one redaction surface must be enabled"):
            await plugin.initialize(config)

        with pytest.raises(ValueError, match="at least one redaction surface must be enabled"):
            async with plugin.activate(config):
                pass

    def test_list_kinds_includes_builtin_pii_redaction(self) -> None:
        assert PII_REDACTION_PLUGIN_KIND in plugin.list_kinds()
