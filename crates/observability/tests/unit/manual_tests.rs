// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for the shared manual/non-provider fallback helpers, focused on
//! exporter-specific policy boundaries and shared scalar extraction.

use super::*;
use nemo_relay_types::codec::response::CacheWriteTokenCounts;
use serde_json::json;

#[test]
fn cost_otel_policy_emits_any_currency() {
    let output = json!({"usage": {"cost": {"total": 0.5, "currency": "EUR"}}});
    assert_eq!(
        cost_from_manual_llm_output(Some(&output), ManualCostPolicy::AnyCurrency),
        Some((0.5, "EUR".to_string()))
    );
}

#[test]
fn cost_openinference_policy_drops_non_usd() {
    let output = json!({"usage": {"cost": {"total": 0.5, "currency": "EUR"}}});
    assert_eq!(
        cost_from_manual_llm_output(Some(&output), ManualCostPolicy::UsdOnly),
        None
    );
}

#[test]
fn cost_component_sum_emits_currency_for_otel() {
    let output = json!({"usage": {"cost": {"input": 0.5, "output": 0.375, "currency": "EUR"}}});
    assert_eq!(
        cost_from_manual_llm_output(Some(&output), ManualCostPolicy::AnyCurrency),
        Some((0.875, "EUR".to_string()))
    );
}

#[test]
fn cost_usd_field_passes_usd_only() {
    let output = json!({"usage": {"cost_usd": 1.25}});
    assert_eq!(
        cost_from_manual_llm_output(Some(&output), ManualCostPolicy::UsdOnly),
        Some((1.25, "USD".to_string()))
    );
}

#[test]
fn cost_absent_currency_treated_as_usd() {
    let output = json!({"usage": {"cost": {"total": 0.9}}});
    assert_eq!(
        cost_from_manual_llm_output(Some(&output), ManualCostPolicy::UsdOnly),
        Some((0.9, "USD".to_string()))
    );
}

#[test]
fn cost_atif_policy_rejects_component_only_cost_without_currency() {
    let output = json!({"usage": {"cost": {"input": 0.5, "output": 0.375}}});
    assert_eq!(
        cost_from_manual_llm_output(Some(&output), ManualCostPolicy::AtifUsdOnly),
        None
    );
}

#[test]
fn cost_atif_policy_accepts_relay_normalized_component_cost_without_currency() {
    let output = json!({
        "usage": {
            "cost": {
                "input": 0.5,
                "output": 0.375,
                "source": "provider_reported"
            }
        }
    });
    assert_eq!(
        cost_from_manual_llm_output(Some(&output), ManualCostPolicy::AtifUsdOnly),
        Some((0.875, "USD".to_string()))
    );
}

#[test]
fn cost_per_map_fallthrough_under_usd_only() {
    // A non-USD `usage` cost is skipped under usd_only; `token_usage` USD wins.
    let output = json!({
        "usage": {"cost": {"total": 0.5, "currency": "EUR"}},
        "token_usage": {"cost_usd": 0.2}
    });
    assert_eq!(
        cost_from_manual_llm_output(Some(&output), ManualCostPolicy::UsdOnly),
        Some((0.2, "USD".to_string()))
    );
}

#[test]
fn first_u64_is_map_major() {
    // `usage`'s `total` (5) wins over `token_usage`'s `total_tokens` (10):
    // all keys are tried against `usage` before `token_usage`.
    let usage = json!({"total": 5});
    let token_usage = json!({"total_tokens": 10});
    let got = first_u64_from_manual_usage(
        usage.as_object(),
        token_usage.as_object(),
        &["total_tokens", "totalTokens", "total"],
    );
    assert_eq!(got, Some(5));
}

#[test]
fn normalize_total_strict_drops_absent_and_inconsistent() {
    assert_eq!(normalize_total_tokens(None, Some(5), Some(5)), None);
    assert_eq!(normalize_total_tokens(Some(3), Some(5), Some(5)), None); // 3 < 10
    assert_eq!(normalize_total_tokens(Some(12), Some(5), Some(5)), Some(12));
    assert_eq!(normalize_total_tokens(Some(7), None, None), Some(7)); // minimum 0
}

#[test]
fn usage_extracts_aliases_and_returns_none_without_tokens() {
    let output = json!({"usage": {"inputTokens": 3, "outputTokens": 4}});
    let usage = usage_from_manual_llm_output(Some(&output)).expect("has tokens");
    assert_eq!(usage.prompt_tokens, Some(3));
    assert_eq!(usage.completion_tokens, Some(4));
    assert!(usage_from_manual_llm_output(Some(&json!({"usage": {"foo": 1}}))).is_none());
    assert!(usage_from_manual_llm_output(Some(&json!({}))).is_none());
}

#[test]
fn usage_cache_read_prefers_legacy_atif_order_for_conflicts() {
    let output = json!({
        "usage": {
            "cache_read_tokens": 99,
            "cache_read_input_tokens": 77,
            "prompt_tokens_details": {"cached_tokens": 42},
            "input_tokens_details": {"cached_tokens": 24},
            "cached_tokens": 12
        }
    });
    let usage = usage_from_manual_llm_output(Some(&output)).expect("has tokens");
    assert_eq!(usage.cache_read_tokens, Some(12));
}

#[test]
fn usage_extracts_nested_anthropic_one_hour_cache_writes() {
    for (total, one_hour, expected) in [
        (50, 0, vec![(50, Some(300))]),
        (50, 20, vec![(30, Some(300)), (20, Some(3_600))]),
        (50, 50, vec![(50, Some(3_600))]),
        (50, 60, vec![(50, Some(3_600))]),
        (0, 0, vec![(0, Some(300))]),
    ] {
        for map in ["usage", "token_usage"] {
            let output = json!({
                (map): {
                    "cache_creation_input_tokens": total,
                    "cache_creation": {"ephemeral_1h_input_tokens": one_hour}
                }
            });
            let usage = usage_from_manual_llm_output(Some(&output)).expect("has cache usage");
            assert_eq!(usage.cache_write_total(), Some(total));
            let writes: Vec<_> = usage
                .cache_write_tokens
                .unwrap()
                .into_iter()
                .map(|write| (write.count, write.duration))
                .collect();
            assert_eq!(writes, expected, "{output}");
        }
    }
}

#[test]
fn usage_keeps_cache_durations_unknown_without_a_valid_anthropic_split() {
    for output in [
        json!({"usage": {"cache_creation_input_tokens": 50}}),
        json!({"usage": {
            "cache_creation_input_tokens": 50,
            "cache_creation": {"ephemeral_1h_input_tokens": null}
        }}),
        json!({"usage": {
            "cache_creation_input_tokens": 50,
            "cache_creation": {"ephemeral_1h_input_tokens": "20"}
        }}),
    ] {
        let usage = usage_from_manual_llm_output(Some(&output)).expect("has cache usage");
        assert_eq!(
            usage.cache_write_tokens,
            Some(vec![CacheWriteTokenCounts {
                count: 50,
                duration: None
            }]),
            "{output}"
        );
    }
}

#[test]
fn usage_keeps_remainder_duration_unknown_for_flat_one_hour_counts() {
    for output in [
        json!({"usage": {
            "cache_creation_input_tokens": 50,
            "cache_creation_1h_input_tokens": 20
        }}),
        json!({"usage": {
            "cache_creation_input_tokens": 50,
            "cache_creation_1h_input_tokens": 20,
            "cache_creation": {"ephemeral_1h_input_tokens": 40}
        }}),
        json!({
            "usage": {"cache_creation_input_tokens": 50, "cache_creation_1h_input_tokens": 20},
            "token_usage": {"cache_creation": {"ephemeral_1h_input_tokens": 40}}
        }),
    ] {
        let usage = usage_from_manual_llm_output(Some(&output)).expect("has cache usage");
        assert_eq!(
            usage.cache_write_tokens,
            Some(vec![
                CacheWriteTokenCounts {
                    count: 30,
                    duration: None
                },
                CacheWriteTokenCounts {
                    count: 20,
                    duration: Some(3_600)
                },
            ]),
            "{output}"
        );
    }
}

#[test]
fn usage_preserves_explicit_five_minute_cache_writes_within_the_total() {
    for (total, five_minute, one_hour, expected) in [
        (50, 50, 0, vec![(50, Some(300))]),
        (50, 30, 20, vec![(30, Some(300)), (20, Some(3_600))]),
        (50, 0, 20, vec![(30, None), (20, Some(3_600))]),
        (
            50,
            10,
            20,
            vec![(20, None), (20, Some(3_600)), (10, Some(300))],
        ),
        (50, 60, 20, vec![(30, Some(300)), (20, Some(3_600))]),
        (50, 10, 60, vec![(50, Some(3_600))]),
        (0, 0, 0, vec![(0, Some(300))]),
    ] {
        for map in ["usage", "token_usage"] {
            let output = json!({
                (map): {
                    "cache_creation_input_tokens": total,
                    "cache_creation": {
                        "ephemeral_5m_input_tokens": five_minute,
                        "ephemeral_1h_input_tokens": one_hour
                    }
                }
            });
            let usage = usage_from_manual_llm_output(Some(&output)).expect("has cache usage");
            assert_eq!(usage.cache_write_total(), Some(total));
            let writes: Vec<_> = usage
                .cache_write_tokens
                .unwrap()
                .into_iter()
                .map(|write| (write.count, write.duration))
                .collect();
            assert_eq!(writes, expected, "{output}");
        }
    }
}

#[test]
fn usage_prefers_five_minute_cache_writes_from_usage_map() {
    let output = json!({
        "usage": {
            "cache_creation_input_tokens": 50,
            "cache_creation": {"ephemeral_5m_input_tokens": 0}
        },
        "token_usage": {
            "cache_creation": {"ephemeral_5m_input_tokens": 50}
        }
    });
    let usage = usage_from_manual_llm_output(Some(&output)).expect("has cache usage");
    assert_eq!(
        usage.cache_write_tokens,
        Some(vec![CacheWriteTokenCounts {
            count: 50,
            duration: None
        }])
    );
}

#[test]
fn usage_prefers_nested_one_hour_cache_writes_from_usage_map() {
    let output = json!({
        "usage": {
            "cache_creation_input_tokens": 50,
            "cache_creation": {"ephemeral_1h_input_tokens": 20}
        },
        "token_usage": {
            "cache_creation_1h_input_tokens": 0
        }
    });
    let usage = usage_from_manual_llm_output(Some(&output)).expect("has cache usage");
    assert_eq!(
        usage.cache_write_tokens,
        Some(vec![
            CacheWriteTokenCounts {
                count: 30,
                duration: Some(300)
            },
            CacheWriteTokenCounts {
                count: 20,
                duration: Some(3_600)
            },
        ])
    );
}

#[test]
fn model_name_extraction() {
    assert_eq!(
        model_name_from_manual_llm_output(Some(&json!({"model": "m"}))),
        Some("m")
    );
    assert_eq!(model_name_from_manual_llm_output(Some(&json!({}))), None);
    assert_eq!(model_name_from_manual_llm_output(None), None);
}

#[test]
fn usage_reads_the_per_duration_cache_write_list_back() {
    let output = json!({
        "usage": {
            "cache_write_tokens": [{"count": 30, "duration": 300}, {"count": 20, "duration": 3600}],
            "cache_creation_input_tokens": 100,
            "cache_creation": {"ephemeral_5m_input_tokens": 100}
        }
    });
    let usage = usage_from_manual_llm_output(Some(&output)).expect("has cache usage");
    assert_eq!(
        usage.cache_write_tokens,
        Some(vec![
            CacheWriteTokenCounts {
                count: 30,
                duration: Some(300)
            },
            CacheWriteTokenCounts {
                count: 20,
                duration: Some(3_600)
            },
        ])
    );
}

#[test]
fn usage_map_cache_writes_win_over_a_token_usage_list() {
    let output = json!({
        "usage": {"cacheWriteTokens": 10},
        "token_usage": {"cache_write_tokens": [{"count": 5}]}
    });
    let usage = usage_from_manual_llm_output(Some(&output)).expect("has cache usage");
    assert_eq!(usage.cache_write_total(), Some(10));
}

#[test]
fn usage_without_a_cache_write_total_does_not_infer_writes_from_duration_counts() {
    // Without a total there are no cache writes, so nothing else makes it usage.
    let output = json!({"usage": {"cache_creation_1h_input_tokens": 3}});
    assert_eq!(usage_from_manual_llm_output(Some(&output)), None);
    let output = json!({"usage": {"cache_creation": {"ephemeral_5m_input_tokens": 3}}});
    assert_eq!(usage_from_manual_llm_output(Some(&output)), None);
    let output = json!({"usage": {"cache_creation": {"ephemeral_1h_input_tokens": 3}}});
    assert_eq!(usage_from_manual_llm_output(Some(&output)), None);
}
