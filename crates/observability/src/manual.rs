// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(missing_docs)]

//! Shared best-effort extraction for non-provider/manual LLM output, used as the
//! fallback by observability exporters before they project into exporter-specific
//! schemas.

use serde_json::Map;

use nemo_relay_types::Json;
use nemo_relay_types::codec::response::{CacheWriteTokenCounts, Usage};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)]
pub enum ManualCostPolicy {
    AnyCurrency,
    UsdOnly,
    AtifUsdOnly,
}

pub(crate) fn model_name_from_manual_llm_output(output: Option<&Json>) -> Option<&str> {
    output?.as_object()?.get("model").and_then(Json::as_str)
}

pub(crate) fn usage_from_manual_llm_output(output: Option<&Json>) -> Option<Usage> {
    let object = output?.as_object()?;
    let usage = object.get("usage").and_then(Json::as_object);
    let token_usage = object.get("token_usage").and_then(Json::as_object);
    if usage.is_none() && token_usage.is_none() {
        return None;
    }

    let prompt_tokens = first_u64_from_manual_usage(
        usage,
        token_usage,
        &["prompt_tokens", "input_tokens", "inputTokens", "input"],
    );
    let completion_tokens = first_u64_from_manual_usage(
        usage,
        token_usage,
        &[
            "completion_tokens",
            "output_tokens",
            "completionTokens",
            "outputTokens",
            "output",
        ],
    );
    let reported_total_tokens = first_u64_from_manual_usage(
        usage,
        token_usage,
        &["total_tokens", "totalTokens", "total"],
    );
    // Keep the legacy ATIF cache-read alias order for conflicting manual
    // payloads while sharing the scalar reader across exporters.
    let cache_read_tokens =
        first_u64_from_manual_usage(usage, token_usage, &["cached_tokens", "cachedTokens"])
            .or_else(|| {
                first_nested_u64_from_manual_usage(
                    usage,
                    token_usage,
                    "prompt_tokens_details",
                    "cached_tokens",
                )
            })
            .or_else(|| {
                first_nested_u64_from_manual_usage(
                    usage,
                    token_usage,
                    "input_tokens_details",
                    "cached_tokens",
                )
            })
            .or_else(|| {
                first_u64_from_manual_usage(
                    usage,
                    token_usage,
                    &[
                        "cache_read_tokens",
                        "cache_read_input_tokens",
                        "cacheReadTokens",
                        "cacheReadInputTokens",
                        "cacheRead",
                    ],
                )
            });
    let cache_write_aliases = [
        "cache_write_tokens",
        "cache_creation_input_tokens",
        "cacheWriteTokens",
        "cacheCreationInputTokens",
        "cacheWrite",
    ];
    let cache_write_tokens = first_u64_from_manual_usage(usage, token_usage, &cache_write_aliases);
    let cache_write_5m_tokens = first_nested_u64_from_manual_usage(
        usage,
        token_usage,
        "cache_creation",
        "ephemeral_5m_input_tokens",
    );
    let cache_write_1h_aliases = [
        "cache_creation_1h_input_tokens",
        "cacheCreation1hInputTokens",
    ];
    // Preserve map precedence: inspect all supported shapes in `usage`
    // before falling back to the lower-priority `token_usage` map.
    let (cache_write_1h_tokens, inferred_rest_duration) = [usage, token_usage]
        .into_iter()
        .flatten()
        .find_map(|value| {
            first_u64(value, &cache_write_1h_aliases)
                .map(|count| (count, None))
                .or_else(|| {
                    nested_u64(value, "cache_creation", "ephemeral_1h_input_tokens")
                        .map(|count| (count, Some(300)))
                })
        })
        .map_or((None, None), |(count, duration)| (Some(count), duration));
    let uncached_input_tokens = first_u64_from_manual_usage(
        usage,
        token_usage,
        &["uncached_input_tokens", "uncachedInputTokens"],
    );
    // Usage output carries a per-duration list; read it back as-is,
    // keeping `usage` ahead of `token_usage` like the scalar fields.
    let cache_write_list = |map: Option<&Map<String, Json>>| {
        map?.get("cache_write_tokens")
            .filter(|value| value.is_array())
            .and_then(|value| {
                serde_json::from_value::<Vec<CacheWriteTokenCounts>>(value.clone()).ok()
            })
    };
    let scalar_writes = || {
        // Anthropic's nested split identifies the remainder as five-minute writes.
        // Explicit partial counts still leave unreported writes unknown.
        let rest_duration = if cache_write_5m_tokens.is_none() {
            inferred_rest_duration
        } else {
            None
        };
        let mut writes = CacheWriteTokenCounts::from_total_and_one_hour(
            cache_write_tokens,
            cache_write_1h_tokens,
            rest_duration,
        )?;
        if let Some(five_minute) = cache_write_5m_tokens
            && let Some(rest) = writes.first_mut().filter(|write| write.duration.is_none())
        {
            // Keep the total authoritative and leave unclassified writes unknown.
            let count = five_minute.min(rest.count);
            if count == rest.count {
                rest.duration = Some(300);
            } else if count > 0 {
                rest.count -= count;
                writes.push(CacheWriteTokenCounts {
                    count,
                    duration: Some(300),
                });
            }
        }
        Some(writes)
    };
    let cache_writes = cache_write_list(usage)
        .or_else(|| {
            usage
                .and_then(|value| first_u64(value, &cache_write_aliases))
                .and_then(|_| scalar_writes())
        })
        .or_else(|| cache_write_list(token_usage))
        .or_else(scalar_writes);

    if prompt_tokens.is_none()
        && completion_tokens.is_none()
        && reported_total_tokens.is_none()
        && cache_read_tokens.is_none()
        && cache_writes.is_none()
        && uncached_input_tokens.is_none()
    {
        return None;
    }
    let total_tokens =
        normalize_total_tokens(reported_total_tokens, prompt_tokens, completion_tokens);

    Some(Usage {
        prompt_tokens,
        completion_tokens,
        total_tokens,
        cache_read_tokens,
        cache_write_tokens: cache_writes,
        uncached_input_tokens,
        cost: None,
    })
}

pub(crate) fn cost_from_manual_llm_output(
    output: Option<&Json>,
    policy: ManualCostPolicy,
) -> Option<(f64, String)> {
    let object = output?.as_object()?;
    let usage = object.get("usage").and_then(Json::as_object);
    let token_usage = object.get("token_usage").and_then(Json::as_object);
    usage
        .and_then(|usage| cost_from_manual_usage(usage, policy))
        .or_else(|| token_usage.and_then(|usage| cost_from_manual_usage(usage, policy)))
}

pub(crate) fn cost_from_manual_usage(
    usage: &Map<String, Json>,
    policy: ManualCostPolicy,
) -> Option<(f64, String)> {
    if let Some(total) = usage.get("cost_usd").and_then(Json::as_f64) {
        return Some((total, "USD".to_string()));
    }
    let cost = usage.get("cost")?.as_object()?;
    let currency = cost.get("currency").and_then(Json::as_str);
    if !policy.accepts_currency(currency, cost) {
        return None;
    }
    let total = cost.get("total").and_then(Json::as_f64).or_else(|| {
        let (has_component, component_total) = ["input", "output", "cache_read", "cache_write"]
            .iter()
            .filter_map(|field| cost.get(*field).and_then(Json::as_f64))
            .fold((false, 0.0), |(_, total), value| (true, total + value));
        has_component.then_some(component_total)
    })?;
    Some((total, currency.unwrap_or("USD").to_string()))
}

impl ManualCostPolicy {
    #[doc(hidden)]
    pub fn accepts_currency(self, currency: Option<&str>, cost: &Map<String, Json>) -> bool {
        match self {
            Self::AnyCurrency => true,
            Self::UsdOnly => currency
                .map(|currency| currency.eq_ignore_ascii_case("USD"))
                .unwrap_or(true),
            Self::AtifUsdOnly => currency
                .map(|currency| currency.eq_ignore_ascii_case("USD"))
                .unwrap_or_else(|| {
                    let source_is_relay_normalized = cost
                        .get("source")
                        .and_then(Json::as_str)
                        .is_some_and(|source| {
                            matches!(source, "provider_reported" | "model_pricing")
                        });
                    let has_legacy_provider_total =
                        cost.get("total").and_then(Json::as_f64).is_some();
                    source_is_relay_normalized || has_legacy_provider_total
                }),
        }
    }
}

// Keep a reported total only when it is internally consistent with the component
// counts. Deriving a total from components is a provider-specific concern owned by
// the provider codecs, not this manual fallback, so an absent total stays absent.
pub(crate) fn normalize_total_tokens(
    total_tokens: Option<u64>,
    prompt_tokens: Option<u64>,
    completion_tokens: Option<u64>,
) -> Option<u64> {
    let total_tokens = total_tokens?;
    let minimum_total = prompt_tokens
        .unwrap_or(0)
        .saturating_add(completion_tokens.unwrap_or(0));
    if minimum_total == 0 || total_tokens >= minimum_total {
        Some(total_tokens)
    } else {
        None
    }
}

pub(crate) fn first_u64_from_manual_usage(
    usage: Option<&Map<String, Json>>,
    token_usage: Option<&Map<String, Json>>,
    keys: &[&str],
) -> Option<u64> {
    usage
        .and_then(|value| first_u64(value, keys))
        .or_else(|| token_usage.and_then(|value| first_u64(value, keys)))
}

pub(crate) fn first_nested_u64_from_manual_usage(
    usage: Option<&Map<String, Json>>,
    token_usage: Option<&Map<String, Json>>,
    parent_key: &str,
    child_key: &str,
) -> Option<u64> {
    usage
        .and_then(|value| nested_u64(value, parent_key, child_key))
        .or_else(|| token_usage.and_then(|value| nested_u64(value, parent_key, child_key)))
}

pub(crate) fn first_u64(usage: &Map<String, Json>, keys: &[&str]) -> Option<u64> {
    keys.iter()
        .find_map(|key| usage.get(*key).and_then(Json::as_u64))
}

pub(crate) fn nested_u64(
    usage: &Map<String, Json>,
    parent_key: &str,
    child_key: &str,
) -> Option<u64> {
    usage
        .get(parent_key)
        .and_then(Json::as_object)
        .and_then(|details| details.get(child_key))
        .and_then(Json::as_u64)
}

#[cfg(test)]
#[path = "../tests/unit/manual_tests.rs"]
mod manual_tests;
