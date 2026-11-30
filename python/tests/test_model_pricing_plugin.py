# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Tests for the built-in model pricing plugin config helpers."""

from __future__ import annotations

from pathlib import Path

import pytest

from nemo_relay import plugin
from nemo_relay.model_pricing import (
    PRICING_PLUGIN_KIND,
    CacheWriteRate,
    ComponentSpec,
    ConfigReport,
    FileSource,
    InlineSource,
    ModelPricing,
    PricingCatalog,
    PricingConfig,
    PromptCachePricing,
    PromptTokenThresholdRateSchedule,
    TokenPricingRates,
    TokenRateTier,
    validate_config,
)


class TestPricingConfigHelpers:
    def test_defaults_and_component_wrapper(self, tmp_path: Path) -> None:
        pricing_file = tmp_path / "pricing.json"
        rates = TokenPricingRates(1.0, 2.0, cache_read_per_million=0.25)
        entry = ModelPricing(
            provider="test",
            model_id="priced-model",
            pricing_as_of="2026-06-15",
            pricing_source="https://example.com/pricing",
            rates=rates,
        )
        config = PricingConfig(
            sources=[
                InlineSource(PricingCatalog(entries=[entry])),
                FileSource(str(pricing_file)),
            ]
        )

        assert PromptCachePricing().to_dict() == {
            "read_accounting": "included_in_prompt_tokens",
        }
        wrapped = ComponentSpec(config).to_dict()
        assert wrapped["kind"] == PRICING_PLUGIN_KIND
        assert wrapped["enabled"] is True
        wrapped_config = wrapped["config"]
        assert isinstance(wrapped_config, dict)
        assert wrapped_config["sources"][0]["type"] == "inline"
        assert wrapped_config["sources"][1] == {
            "type": "file",
            "path": str(pricing_file),
        }

    def test_rate_schedule_serialization(self) -> None:
        schedule = PromptTokenThresholdRateSchedule(
            tiers=[
                TokenRateTier(
                    min_prompt_tokens=128,
                    rates=TokenPricingRates(1.0, 2.0),
                )
            ]
        )

        assert schedule.to_dict() == {
            "type": "prompt_token_threshold",
            "applies_to": "full_request",
            "tiers": [
                {
                    "min_prompt_tokens": 128,
                    "rates": {
                        "input_per_million": 1.0,
                        "output_per_million": 2.0,
                    },
                }
            ],
        }

    def test_component_configures_plugin_validation(self, tmp_path: Path, monkeypatch) -> None:
        config_home = tmp_path / "config"
        relay_config = config_home / "nemo-relay"
        relay_config.mkdir(parents=True)
        (relay_config / "plugins.toml").write_text("{", encoding="utf-8")
        monkeypatch.setenv("XDG_CONFIG_HOME", str(config_home))

        report = validate_config(
            PricingConfig(
                sources=[
                    InlineSource(
                        PricingCatalog(
                            entries=[
                                ModelPricing(
                                    provider="test",
                                    model_id="priced-model",
                                    pricing_as_of="2026-06-15",
                                    pricing_source="https://example.com/pricing",
                                    rates=TokenPricingRates(1.0, 2.0),
                                )
                            ]
                        )
                    )
                ]
            )
        )
        assert report["diagnostics"] == []

    def test_validation_rejects_invalid_catalog(self) -> None:
        report = validate_config(
            PricingConfig(
                sources=[
                    InlineSource(
                        PricingCatalog(
                            entries=[
                                ModelPricing(
                                    provider="test",
                                    model_id="priced-model",
                                    pricing_as_of="2026-06-15",
                                    pricing_source="https://example.com/pricing",
                                    rates=TokenPricingRates(-1.0, 2.0),
                                )
                            ]
                        )
                    )
                ]
            )
        )
        assert any(diag["code"] == "pricing.invalid_config" for diag in report["diagnostics"])

    def test_cache_write_rates(self) -> None:
        def report_for(price: float) -> ConfigReport:
            return validate_config(
                PricingConfig(
                    sources=[
                        InlineSource(
                            PricingCatalog(
                                entries=[
                                    ModelPricing(
                                        provider="test",
                                        model_id="priced-model",
                                        pricing_as_of="2026-06-15",
                                        pricing_source="https://example.com/pricing",
                                        rates=TokenPricingRates(
                                            1.0,
                                            2.0,
                                            cache_write_rates=[
                                                CacheWriteRate(price, duration=3600),
                                                CacheWriteRate(3.0),
                                            ],
                                        ),
                                    )
                                ]
                            )
                        )
                    ]
                )
            )

        rates = TokenPricingRates(1.0, 2.0, cache_write_rates=[CacheWriteRate(6.0, duration=3600), CacheWriteRate(3.0)])
        assert rates.to_dict()["cache_write_rates"] == [
            {"duration": 3600, "per_million": 6.0},
            {"per_million": 3.0},
        ]
        assert "cache_write_rates" not in TokenPricingRates(1.0, 2.0).to_dict()
        assert report_for(6.0)["diagnostics"] == []
        assert [d["code"] for d in report_for(-1.0)["diagnostics"]] == ["pricing.invalid_config"]

    @pytest.mark.parametrize(
        ("duration", "repeated_rate"),
        [(300, "cache write duration 300"), (None, "the cache write rate without a duration")],
    )
    def test_repeated_cache_write_duration_diagnostic(self, duration: int | None, repeated_rate: str) -> None:
        entry = ModelPricing(
            provider="test",
            model_id="priced-model",
            pricing_as_of="2026-06-15",
            pricing_source="https://example.com/pricing",
            rates=TokenPricingRates(
                1.0,
                2.0,
                cache_write_rates=[CacheWriteRate(3.75, duration=duration), CacheWriteRate(4.0, duration=duration)],
            ),
        )
        report = validate_config(PricingConfig(sources=[InlineSource(PricingCatalog(entries=[entry]))]))
        assert len(report["diagnostics"]) == 1
        diagnostic = report["diagnostics"][0]
        assert diagnostic["code"] == "pricing.invalid_config"
        assert diagnostic["message"] == (
            f"invalid model pricing config: model pricing entry 0 repeats {repeated_rate} at rates.cache_write_rates[1]"
        )

    def test_list_kinds_includes_builtin_pricing(self) -> None:
        assert PRICING_PLUGIN_KIND in plugin.list_kinds()
