# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from typing import Any

import pytest

import nemo_relay


def _cached_response() -> Any:
    from langchain_core.messages import AIMessage

    return AIMessage(
        content="done",
        response_metadata={"finish_reason": "stop", "model_name": "priced-model"},
        usage_metadata={
            "input_tokens": 1_000_000,
            "output_tokens": 0,
            "total_tokens": 1_000_000,
            "input_token_details": {"cache_read": 900_000},
        },
    )


def test_codec_keeps_cache_read_tokens_from_usage_metadata() -> None:
    from langchain.agents.middleware import ModelResponse

    from nemo_relay.integrations.langchain._serialization import LangChainCodec, model_response_to_json

    response = ModelResponse(result=[_cached_response()])
    annotated = LangChainCodec().decode_response(
        model_response_to_json(response, nemo_relay.typed.BestEffortAnyCodec())
    )

    assert annotated.usage is not None
    assert annotated.usage["prompt_tokens"] == 1_000_000
    assert annotated.usage.get("cache_read_tokens") == 900_000


def test_codec_ignores_a_negative_cache_read_count() -> None:
    from langchain.agents.middleware import ModelResponse
    from langchain_core.messages import AIMessage

    from nemo_relay.integrations.langchain._serialization import LangChainCodec, model_response_to_json

    message = AIMessage(
        content="done",
        usage_metadata={
            "input_tokens": 10,
            "output_tokens": 2,
            "total_tokens": 12,
            "input_token_details": {"cache_read": -1},
        },
    )
    annotated = LangChainCodec().decode_response(
        model_response_to_json(ModelResponse(result=[message]), nemo_relay.typed.BestEffortAnyCodec())
    )

    assert annotated.usage is not None
    assert annotated.usage["prompt_tokens"] == 10
    assert "cache_read_tokens" not in annotated.usage


async def test_cached_prompt_tokens_are_priced_at_the_cache_read_rate(
    subscribed_events: list[nemo_relay.Event],
) -> None:
    from langchain.agents import create_agent
    from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel

    from nemo_relay import plugin
    from nemo_relay.integrations.langchain.middleware import NemoRelayMiddleware
    from nemo_relay.model_pricing import (
        ComponentSpec,
        InlineSource,
        ModelPricing,
        PricingCatalog,
        PricingConfig,
        TokenPricingRates,
    )

    class PricedModel(FakeMessagesListChatModel):
        model: str = "priced-model"

    entry = ModelPricing(
        provider="test",
        model_id="priced-model",
        pricing_as_of="2026-01-01",
        pricing_source="test",
        rates=TokenPricingRates(input_per_million=10.0, output_per_million=20.0, cache_read_per_million=1.0),
    )
    pricing = PricingConfig(sources=[InlineSource(PricingCatalog(entries=[entry]))])
    agent = create_agent(PricedModel(responses=[_cached_response()]), tools=[], middleware=[NemoRelayMiddleware()])

    async with plugin.activate(plugin.PluginConfig(components=[ComponentSpec(pricing)])):
        await agent.ainvoke({"messages": [("user", "hi")]})
        await nemo_relay.subscribers.flush_async()

    (llm_end,) = [
        event
        for event in subscribed_events
        if isinstance(event, nemo_relay.ScopeEvent) and event.category == "llm" and event.scope_category == "end"
    ]
    assert llm_end.annotated_response is not None
    usage = llm_end.annotated_response.usage
    assert usage is not None
    assert usage["cost"]["total"] == pytest.approx(100_000 * 10.0 / 1e6 + 900_000 * 1.0 / 1e6)
