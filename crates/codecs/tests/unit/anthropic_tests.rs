// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for anthropic in the NeMo Relay core crate.

use super::*;
use crate::response::CacheWriteTokenCounts;
use serde_json::json;

use super::super::request::{
    ContentPart, FunctionDefinition, Message, MessageContent, ProviderNativeComponent, ToolChoice,
    ToolChoiceFunction, ToolChoiceFunctionName,
};
use super::super::response::{ApiSpecificResponse, FinishReason};

// -------------------------------------------------------------------
// Helpers
// -------------------------------------------------------------------

fn make_request(content: Json) -> LlmRequest {
    LlmRequest {
        headers: serde_json::Map::new(),
        content,
    }
}

/// Full Anthropic Messages response with text, tool_use, thinking, usage, etc.
fn full_anthropic_response() -> Json {
    json!({
        "id": "msg_abc123",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-20250514",
        "content": [
            {
                "type": "thinking",
                "thinking": "Let me analyze...",
                "signature": "sig_xxx"
            },
            {
                "type": "text",
                "text": "Here is my answer."
            },
            {
                "type": "tool_use",
                "id": "toolu_abc123",
                "name": "get_weather",
                "input": { "city": "NYC" }
            },
            {
                "type": "redacted_thinking",
                "data": "gAAAAABo..."
            }
        ],
        "stop_reason": "end_turn",
        "stop_sequence": null,
        "usage": {
            "input_tokens": 1024,
            "output_tokens": 256,
            "cache_creation_input_tokens": 512,
            "cache_creation": {"ephemeral_1h_input_tokens": 200},
            "cache_read_input_tokens": 0
        }
    })
}

// ===================================================================
// Response decode tests
// ===================================================================

#[test]
fn test_decode_full_response() {
    let codec = AnthropicMessagesCodec;
    let resp = codec.decode_response(&full_anthropic_response()).unwrap();

    assert_eq!(resp.id, Some("msg_abc123".into()));
    assert_eq!(resp.model, Some("claude-sonnet-4-20250514".into()));
    assert_eq!(
        resp.message,
        Some(MessageContent::Text("Here is my answer.".into()))
    );
    assert_eq!(resp.finish_reason, Some(FinishReason::Complete));

    let tool_calls = resp.tool_calls.unwrap();
    assert_eq!(tool_calls.len(), 1);
    assert_eq!(tool_calls[0].id, "toolu_abc123");
    assert_eq!(tool_calls[0].name, "get_weather");
    assert_eq!(tool_calls[0].arguments, json!({"city": "NYC"}));

    let usage = resp.usage.unwrap();
    assert_eq!(usage.prompt_tokens, Some(1024));
    assert_eq!(usage.completion_tokens, Some(256));
    assert_eq!(usage.total_tokens, Some(1280));
    assert_eq!(usage.cache_read_tokens, Some(0));
    assert_eq!(
        usage.cache_write_tokens,
        Some(vec![
            CacheWriteTokenCounts {
                count: 312,
                duration: Some(300)
            },
            CacheWriteTokenCounts {
                count: 200,
                duration: Some(3_600)
            }
        ])
    );
}

#[test]
fn test_decode_response_usage_prefers_iteration_totals() {
    let response = json!({
        "id": "msg_compaction",
        "model": "claude-opus-5-5",
        "content": [{
            "type": "compaction",
            "content": "summary",
            "signature": "signed"
        }],
        "stop_reason": "compaction",
        "usage": {
            "input_tokens": 11,
            "output_tokens": 7,
            "cache_read_input_tokens": 3,
            "cache_creation_input_tokens": 5,
            "iterations": [
                {
                    "type": "compaction",
                    "input_tokens": 144,
                    "output_tokens": 276,
                    "cache_read_input_tokens": 20,
                    "cache_creation_input_tokens": 30,
                    "cache_creation": {"ephemeral_1h_input_tokens": 20}
                },
                {
                    "type": "message",
                    "input_tokens": 11,
                    "output_tokens": 7,
                    "cache_read_input_tokens": 3,
                    "cache_creation_input_tokens": 5,
                    "cache_creation": {"ephemeral_1h_input_tokens": 2}
                }
            ]
        }
    });

    let usage = AnthropicMessagesCodec
        .decode_response(&response)
        .unwrap()
        .usage
        .unwrap();

    assert_eq!(usage.prompt_tokens, Some(155));
    assert_eq!(usage.completion_tokens, Some(283));
    assert_eq!(usage.total_tokens, Some(438));
    assert_eq!(usage.cache_read_tokens, Some(23));
    assert_eq!(
        usage.cache_write_tokens,
        Some(vec![
            CacheWriteTokenCounts {
                count: 13,
                duration: Some(300)
            },
            CacheWriteTokenCounts {
                count: 22,
                duration: Some(3_600)
            }
        ])
    );
}

#[test]
fn test_decode_response_uses_matching_top_level_one_hour_split_when_iterations_omit_it() {
    let response = json!({
        "id": "msg_iteration_without_cache_breakdown",
        "model": "claude-sonnet-5-5",
        "content": [{"type": "text", "text": "answer"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 10,
            "output_tokens": 2,
            "cache_creation_input_tokens": 50,
            "cache_creation": {"ephemeral_1h_input_tokens": 20},
            "iterations": [{
                "input_tokens": 10,
                "output_tokens": 2,
                "cache_creation_input_tokens": 50,
                "cache_creation": null
            }]
        }
    });

    let usage = AnthropicMessagesCodec
        .decode_response(&response)
        .unwrap()
        .usage
        .unwrap();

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
            }
        ])
    );
}

#[test]
fn test_decode_response_does_not_apply_top_level_split_to_larger_iteration_total() {
    let response = json!({
        "id": "msg_compaction_without_cache_breakdown",
        "model": "claude-sonnet-5-5",
        "content": [{"type": "text", "text": "answer"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 10,
            "output_tokens": 2,
            "cache_creation_input_tokens": 50,
            "cache_creation": {"ephemeral_1h_input_tokens": 20},
            "iterations": [{
                "input_tokens": 30,
                "output_tokens": 4,
                "cache_creation_input_tokens": 70,
                "cache_creation": null
            }]
        }
    });

    let usage = AnthropicMessagesCodec
        .decode_response(&response)
        .unwrap()
        .usage
        .unwrap();

    assert_eq!(
        usage.cache_write_tokens,
        Some(vec![CacheWriteTokenCounts {
            count: 70,
            duration: None
        }])
    );
}

#[test]
fn anthropic_cost_eligibility_rejects_mixed_models_with_malformed_usage() {
    let response = json!({
        "model": "claude-fallback",
        "usage": {
            "iterations": [
                {"model": "claude-primary", "input_tokens": "invalid"},
                {"model": "claude-fallback", "input_tokens": 412}
            ]
        }
    });

    assert!(serde_json::from_value::<RawAnthropicResponse>(response.clone()).is_err());
    assert!(!AnthropicMessagesCodec.allows_estimated_cost(&response));
}

#[test]
fn test_decode_response_multiple_text_blocks() {
    let codec = AnthropicMessagesCodec;
    let response = json!({
        "id": "msg_multi",
        "model": "claude-sonnet-4-20250514",
        "content": [
            { "type": "text", "text": "First paragraph." },
            { "type": "text", "text": "Second paragraph." }
        ],
        "stop_reason": "end_turn",
        "usage": { "input_tokens": 10, "output_tokens": 20 }
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(
        resp.message,
        Some(MessageContent::Text(
            "First paragraph.\nSecond paragraph.".into()
        ))
    );
}

#[test]
fn test_decode_response_tool_use_input_stored_as_json() {
    let codec = AnthropicMessagesCodec;
    let response = json!({
        "id": "msg_tool",
        "model": "claude-sonnet-4-20250514",
        "content": [
            {
                "type": "tool_use",
                "id": "toolu_xyz",
                "name": "search",
                "input": { "query": "weather", "limit": 5 }
            }
        ],
        "stop_reason": "tool_use",
        "usage": { "input_tokens": 10, "output_tokens": 20 }
    });
    let resp = codec.decode_response(&response).unwrap();
    let tc = &resp.tool_calls.unwrap()[0];
    assert_eq!(tc.id, "toolu_xyz");
    assert_eq!(tc.name, "search");
    assert_eq!(tc.arguments, json!({"query": "weather", "limit": 5}));
    // Arguments should be a Json object, not a Json::String
    assert!(tc.arguments.is_object());
}

#[test]
fn test_decode_response_finish_reason_end_turn() {
    let codec = AnthropicMessagesCodec;
    let response = json!({
        "content": [{ "type": "text", "text": "done" }],
        "stop_reason": "end_turn",
        "usage": { "input_tokens": 1, "output_tokens": 1 }
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(resp.finish_reason, Some(FinishReason::Complete));
}

#[test]
fn test_decode_response_finish_reason_max_tokens() {
    let codec = AnthropicMessagesCodec;
    let response = json!({
        "content": [{ "type": "text", "text": "truncated" }],
        "stop_reason": "max_tokens",
        "usage": { "input_tokens": 1, "output_tokens": 1 }
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(resp.finish_reason, Some(FinishReason::Length));
}

#[test]
fn test_decode_response_finish_reason_tool_use() {
    let codec = AnthropicMessagesCodec;
    let response = json!({
        "content": [{
            "type": "tool_use",
            "id": "toolu_1",
            "name": "fn",
            "input": {}
        }],
        "stop_reason": "tool_use",
        "usage": { "input_tokens": 1, "output_tokens": 1 }
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(resp.finish_reason, Some(FinishReason::ToolUse));
}

#[test]
fn test_decode_response_finish_reason_stop_sequence() {
    let codec = AnthropicMessagesCodec;
    let response = json!({
        "content": [{ "type": "text", "text": "stopped" }],
        "stop_reason": "stop_sequence",
        "usage": { "input_tokens": 1, "output_tokens": 1 }
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(
        resp.finish_reason,
        Some(FinishReason::Unknown("stop_sequence".into()))
    );
}

#[test]
fn test_decode_response_finish_reason_refusal() {
    let codec = AnthropicMessagesCodec;
    let response = json!({
        "content": [],
        "stop_reason": "refusal",
        "usage": { "input_tokens": 1, "output_tokens": 1 }
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(resp.finish_reason, Some(FinishReason::ContentFilter));
}

#[test]
fn test_decode_response_finish_reason_model_context_window_exceeded() {
    let codec = AnthropicMessagesCodec;
    let response = json!({
        "content": [{ "type": "text", "text": "partial" }],
        "stop_reason": "model_context_window_exceeded",
        "usage": { "input_tokens": 1, "output_tokens": 1 }
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(resp.finish_reason, Some(FinishReason::Length));
}

#[test]
fn test_decode_response_usage_mapping() {
    let codec = AnthropicMessagesCodec;
    let response = json!({
        "id": "msg_usage",
        "model": "claude-sonnet-4-20250514",
        "content": [],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 100,
            "output_tokens": 50,
            "cache_read_input_tokens": 25,
            "cache_creation_input_tokens": 10
        }
    });
    let resp = codec.decode_response(&response).unwrap();
    let usage = resp.usage.unwrap();
    assert_eq!(usage.prompt_tokens, Some(100));
    assert_eq!(usage.completion_tokens, Some(50));
    assert_eq!(usage.total_tokens, Some(150));
    assert_eq!(usage.cache_read_tokens, Some(25));
    assert_eq!(usage.cache_write_total(), Some(10));
    assert_eq!(usage.uncached_input_tokens, Some(100));
}

#[test]
fn test_decode_response_thinking_blocks_in_api_specific() {
    let codec = AnthropicMessagesCodec;
    let resp = codec.decode_response(&full_anthropic_response()).unwrap();
    match resp.api_specific.unwrap() {
        ApiSpecificResponse::AnthropicMessages {
            object_type,
            role,
            stop_reason,
            content_blocks,
            stop_sequence,
            service_tier,
            container,
        } => {
            let blocks = content_blocks.unwrap();
            // Should contain ALL content blocks
            assert_eq!(blocks.len(), 4);
            // Verify thinking and redacted_thinking are present
            let types: Vec<&str> = blocks
                .iter()
                .filter_map(|b| b.get("type").and_then(|t| t.as_str()))
                .collect();
            assert!(types.contains(&"thinking"));
            assert!(types.contains(&"redacted_thinking"));
            assert!(types.contains(&"text"));
            assert!(types.contains(&"tool_use"));
            assert_eq!(object_type.as_deref(), Some("message"));
            assert_eq!(role.as_deref(), Some("assistant"));
            assert_eq!(stop_reason.as_deref(), Some("end_turn"));
            assert_eq!(stop_sequence, None);
            assert_eq!(service_tier, None);
            assert_eq!(container, None);
        }
        other => panic!("Expected AnthropicMessages, got {other:?}"),
    }
}

#[test]
fn test_decode_response_stop_sequence_value() {
    let codec = AnthropicMessagesCodec;
    let response = json!({
        "id": "msg_seq",
        "model": "claude-sonnet-4-20250514",
        "content": [{ "type": "text", "text": "stopped" }],
        "stop_reason": "stop_sequence",
        "stop_sequence": "\n\nHuman:",
        "usage": { "input_tokens": 1, "output_tokens": 1 }
    });
    let resp = codec.decode_response(&response).unwrap();
    match resp.api_specific.unwrap() {
        ApiSpecificResponse::AnthropicMessages {
            stop_sequence,
            content_blocks: _,
            object_type: _,
            role: _,
            stop_reason: _,
            service_tier: _,
            container: _,
        } => {
            assert_eq!(stop_sequence, Some("\n\nHuman:".into()));
        }
        other => panic!("Expected AnthropicMessages, got {other:?}"),
    }
}

#[test]
fn test_decode_response_extra_fields_preserved() {
    let codec = AnthropicMessagesCodec;
    let response = json!({
        "id": "msg_extra",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-20250514",
        "content": [{ "type": "text", "text": "hi" }],
        "stop_reason": "end_turn",
        "usage": { "input_tokens": 1, "output_tokens": 1 },
        "container": { "id": "container_abc123" }
    });
    let resp = codec.decode_response(&response).unwrap();
    // type/role/container are now modeled in api_specific.
    assert!(resp.extra.get("type").is_none());
    assert!(resp.extra.get("role").is_none());
    assert!(resp.extra.get("container").is_none());
    match resp.api_specific.unwrap() {
        ApiSpecificResponse::AnthropicMessages {
            object_type,
            role,
            container,
            ..
        } => {
            assert_eq!(object_type.as_deref(), Some("message"));
            assert_eq!(role.as_deref(), Some("assistant"));
            assert_eq!(container, Some(json!({"id":"container_abc123"})));
        }
        other => panic!("Expected AnthropicMessages, got {other:?}"),
    }
}

#[test]
fn test_decode_minimal_response() {
    let codec = AnthropicMessagesCodec;
    let response = json!({
        "content": [],
        "usage": { "input_tokens": 0, "output_tokens": 0 }
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(resp.id, None);
    assert_eq!(resp.model, None);
    assert_eq!(resp.message, None);
    assert!(resp.tool_calls.is_none() || resp.tool_calls.as_ref().is_some_and(|t| t.is_empty()));
    assert_eq!(resp.finish_reason, None);
}

#[test]
fn test_decode_invalid_json() {
    let codec = AnthropicMessagesCodec;
    let response = json!("not an object");
    let result = codec.decode_response(&response);
    assert!(result.is_err());
}

#[test]
fn test_decode_response_mcp_tool_use_not_in_tool_calls() {
    let codec = AnthropicMessagesCodec;
    let response = json!({
        "id": "msg_mcp",
        "model": "claude-sonnet-4-20250514",
        "content": [
            {
                "type": "mcp_tool_use",
                "id": "mcptoolu_abc123",
                "name": "search",
                "server_name": "my_server",
                "input": { "query": "test" }
            },
            {
                "type": "server_tool_use",
                "id": "srvtoolu_abc123",
                "name": "code_execution",
                "input": { "code": "print(1+1)" }
            }
        ],
        "stop_reason": "end_turn",
        "usage": { "input_tokens": 1, "output_tokens": 1 }
    });
    let resp = codec.decode_response(&response).unwrap();
    // mcp_tool_use and server_tool_use should NOT appear in normalized tool_calls
    assert!(resp.tool_calls.is_none() || resp.tool_calls.as_ref().is_some_and(|t| t.is_empty()));
    // But they should appear in api_specific content_blocks
    match resp.api_specific.unwrap() {
        ApiSpecificResponse::AnthropicMessages { content_blocks, .. } => {
            let blocks = content_blocks.unwrap();
            assert_eq!(blocks.len(), 2);
            let types: Vec<&str> = blocks
                .iter()
                .filter_map(|b| b.get("type").and_then(|t| t.as_str()))
                .collect();
            assert!(types.contains(&"mcp_tool_use"));
            assert!(types.contains(&"server_tool_use"));
        }
        other => panic!("Expected AnthropicMessages, got {other:?}"),
    }
}

// ===================================================================
// Request decode tests
// ===================================================================

#[test]
fn test_decode_request_full() {
    let codec = AnthropicMessagesCodec;
    let request = make_request(json!({
        "system": "Be helpful",
        "messages": [
            { "role": "user", "content": "Hello" }
        ],
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 1024,
        "tools": [{
            "name": "get_weather",
            "description": "Get weather",
            "input_schema": { "type": "object", "properties": { "city": { "type": "string" } } }
        }],
        "tool_choice": { "type": "auto" }
    }));
    let annotated = codec.decode(&request).unwrap();

    assert_eq!(annotated.messages.len(), 1);
    assert_eq!(
        annotated.instructions,
        Some(MessageContent::Text("Be helpful".into()))
    );
    assert!(matches!(&annotated.messages[0], Message::User { .. }));

    assert_eq!(annotated.model, Some("claude-sonnet-4-20250514".into()));

    let params = annotated.params.unwrap();
    assert_eq!(params.max_tokens, Some(1024));

    // Tools should be normalized: input_schema -> parameters
    let tools = annotated.tools.unwrap();
    assert_eq!(tools.len(), 1);
    let ToolDefinition::Function { function, .. } = &tools[0] else {
        panic!("expected a portable function tool");
    };
    assert_eq!(function.name, "get_weather");
    assert_eq!(function.description, Some("Get weather".into()));
    assert!(function.parameters.is_some());

    assert_eq!(annotated.tool_choice, Some(ToolChoice::Auto));
}

#[test]
fn test_decode_request_system_array() {
    let codec = AnthropicMessagesCodec;
    let request = make_request(json!({
        "system": [
            { "type": "text", "text": "First instruction." },
            { "type": "text", "text": "Second instruction." }
        ],
        "messages": [
            { "role": "user", "content": "Hello" }
        ],
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 100
    }));
    let annotated = codec.decode(&request).unwrap();
    assert_eq!(annotated.messages.len(), 1);
    assert!(matches!(
        &annotated.instructions,
        Some(MessageContent::Parts(parts)) if parts.len() == 2
    ));
}

#[test]
fn test_decode_request_stop_sequences() {
    let codec = AnthropicMessagesCodec;
    let request = make_request(json!({
        "messages": [{ "role": "user", "content": "Hi" }],
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 100,
        "stop_sequences": ["\n\nHuman:", "END"]
    }));
    let annotated = codec.decode(&request).unwrap();
    let params = annotated.params.unwrap();
    assert_eq!(params.stop, Some(vec!["\n\nHuman:".into(), "END".into()]));
}

#[test]
fn test_decode_request_tool_choice_auto() {
    let codec = AnthropicMessagesCodec;
    let request = make_request(json!({
        "messages": [{ "role": "user", "content": "Hi" }],
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 100,
        "tool_choice": { "type": "auto" }
    }));
    let annotated = codec.decode(&request).unwrap();
    assert_eq!(annotated.tool_choice, Some(ToolChoice::Auto));
}

#[test]
fn test_decode_request_tool_choice_any() {
    let codec = AnthropicMessagesCodec;
    let request = make_request(json!({
        "messages": [{ "role": "user", "content": "Hi" }],
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 100,
        "tool_choice": { "type": "any" }
    }));
    let annotated = codec.decode(&request).unwrap();
    assert_eq!(annotated.tool_choice, Some(ToolChoice::Required));
}

#[test]
fn test_decode_request_tool_choice_specific() {
    let codec = AnthropicMessagesCodec;
    let request = make_request(json!({
        "messages": [{ "role": "user", "content": "Hi" }],
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 100,
        "tool_choice": { "type": "tool", "name": "get_weather" }
    }));
    let annotated = codec.decode(&request).unwrap();
    match annotated.tool_choice.unwrap() {
        ToolChoice::Specific(tc) => {
            assert_eq!(tc.function.name, "get_weather");
        }
        other => panic!("Expected Specific, got {other:?}"),
    }
}

#[test]
fn test_decode_request_extra_fields() {
    let codec = AnthropicMessagesCodec;
    let request = make_request(json!({
        "messages": [{ "role": "user", "content": "Hi" }],
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 100,
        "metadata": { "user_id": "abc" },
        "stream": true
    }));
    let annotated = codec.decode(&request).unwrap();
    assert_eq!(annotated.metadata, Some(json!({"user_id": "abc"})));
    assert_eq!(annotated.stream, Some(true));
}

#[test]
fn test_decode_request_service_tier_and_parallel_tool_calls() {
    let codec = AnthropicMessagesCodec;
    let request = make_request(json!({
        "messages": [{ "role": "user", "content": "Hi" }],
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 100,
        "service_tier": "default",
        "tool_choice": { "type": "auto", "disable_parallel_tool_use": true }
    }));
    let annotated = codec.decode(&request).unwrap();
    assert_eq!(annotated.service_tier.as_deref(), Some("default"));
    assert_eq!(annotated.parallel_tool_calls, Some(false));
}

#[test]
fn test_decode_request_vllm_tool_choice_none_and_extensions_preserved() {
    let codec = AnthropicMessagesCodec;
    let request = make_request(json!({
        "model": "claude-sonnet-4-20250514",
        "messages": [{ "role": "user", "content": "Hi" }],
        "max_tokens": 100,
        "tool_choice": { "type": "none", "disable_parallel_tool_use": true },
        "kv_transfer_params": { "mode": "decode" },
        "chat_template_kwargs": { "include_system": true }
    }));
    let annotated = codec.decode(&request).unwrap();
    assert_eq!(annotated.tool_choice, Some(ToolChoice::None));
    assert_eq!(annotated.parallel_tool_calls, Some(false));
    assert_eq!(
        annotated.extra.get("kv_transfer_params"),
        Some(&json!({"mode":"decode"}))
    );
    assert_eq!(
        annotated.extra.get("chat_template_kwargs"),
        Some(&json!({"include_system":true}))
    );
}

#[test]
fn test_decode_request_vllm_system_array_ignores_non_text_blocks() {
    let codec = AnthropicMessagesCodec;
    let request = make_request(json!({
        "model": "claude-sonnet-4-20250514",
        "messages": [{ "role": "user", "content": "Describe this" }],
        "max_tokens": 100,
        "system": [
            {
                "type": "image",
                "source": { "type": "base64", "media_type": "image/png", "data": "abcd" }
            },
            { "type": "text", "text": "Only answer in one sentence." }
        ]
    }));
    let annotated = codec.decode(&request).unwrap();
    assert_eq!(
        annotated.system_prompt(),
        Some("Only answer in one sentence.".into())
    );
}

#[test]
fn test_decode_request_litellm_bridge_thinking_output_config_preserved_in_extra() {
    let codec = AnthropicMessagesCodec;
    let request = make_request(json!({
        "model": "claude-sonnet-4-20250514",
        "messages": [{ "role": "user", "content": "Hi" }],
        "max_tokens": 128,
        "thinking": { "type": "enabled", "budget_tokens": 2048 },
        "output_config": { "effort": "low" },
        "reasoning_effort": "minimal",
        "tool_choice": { "type": "any", "disable_parallel_tool_use": false }
    }));
    let annotated = codec.decode(&request).unwrap();
    // stable extraction
    assert_eq!(annotated.tool_choice, Some(ToolChoice::Required));
    assert_eq!(annotated.parallel_tool_calls, Some(true));
    let Some(ApiSpecificRequest::AnthropicMessages {
        thinking,
        output_config,
        ..
    }) = annotated.api_specific
    else {
        panic!("expected Anthropic-specific request controls");
    };
    assert_eq!(
        thinking,
        Some(json!({"type":"enabled","budget_tokens":2048}))
    );
    assert_eq!(output_config, Some(json!({"effort":"low"})));
    assert_eq!(
        annotated.extra.get("reasoning_effort"),
        Some(&json!("minimal"))
    );
}

#[test]
fn test_decode_request_litellm_cache_control_blocks_preserved() {
    let codec = AnthropicMessagesCodec;
    let request = make_request(json!({
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 128,
        "system": [
            { "type": "text", "text": "Be terse", "cache_control": { "type": "ephemeral" } }
        ],
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "text",
                        "text": "Hello",
                        "cache_control": { "type": "ephemeral", "scope": "global" }
                    }
                ]
            }
        ]
    }));
    let annotated = codec.decode(&request).unwrap();
    // System text should still extract.
    assert_eq!(annotated.system_prompt(), Some("Be terse".into()));
    // `system` is a modeled key in Anthropic decode and should not live in extra.
    assert!(annotated.extra.get("system").is_none());
    let Some(MessageContent::Parts(parts)) = &annotated.instructions else {
        panic!("expected block-form system instructions");
    };
    let super::super::request::ContentPart::Text { extra, .. } = &parts[0] else {
        panic!("expected a portable text block");
    };
    assert_eq!(
        extra.get("cache_control"),
        Some(&json!({"type": "ephemeral"}))
    );
    assert_eq!(codec.encode(&annotated, &request).unwrap(), request);
}

#[test]
fn request_schema_fixture_round_trips_and_issue_501_edit_is_surgical() {
    let codec = AnthropicMessagesCodec;
    let original = make_request(json!({
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 512,
        "system": [{
            "type": "text",
            "text": "You are precise.",
            "cache_control": {"type": "ephemeral"}
        }],
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Inspect these", "cache_control": {"type": "ephemeral"}},
                    {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "abcd"}},
                    {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": "notes"}, "title": "Notes"},
                    {"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "sunny"}], "is_error": false}
                ]
            },
            {
                "role": "assistant",
                "content": [
                    {"type": "text", "text": "Calling a tool"},
                    {"type": "tool_use", "id": "toolu_1", "name": "weather", "input": {"city": "NYC"}},
                    {"type": "server_tool_use", "id": "srv_1", "name": "web_search", "input": {"query": "weather"}},
                    {"type": "thinking", "thinking": "private", "signature": "sig"}
                ]
            }
        ],
        "cache_control": {"type": "ephemeral"},
        "container": "container_1",
        "inference_geo": "us",
        "metadata": {"user_id": "user_1"},
        "output_config": {"effort": "high"},
        "service_tier": "auto",
        "stop_sequences": ["END"],
        "stream": true,
        "temperature": 0.2,
        "thinking": {"type": "enabled", "budget_tokens": 1024},
        "tool_choice": {"type": "auto", "disable_parallel_tool_use": false},
        "tools": [
            {"name": "weather", "description": "Weather", "input_schema": {"type": "object"}, "cache_control": {"type": "ephemeral"}},
            {"type": "web_search_20250305", "name": "web_search", "max_uses": 2}
        ],
        "top_k": 20,
        "top_p": 0.9,
        "anthropic-user-profile-id": "profile_1",
        "future_field": null
    }));

    let mut annotated = codec.decode(&original).unwrap();
    assert_eq!(codec.encode(&annotated, &original).unwrap(), original);

    let Some(MessageContent::Parts(parts)) = &mut annotated.instructions else {
        panic!("expected block-form instructions");
    };
    let super::super::request::ContentPart::Text { text, extra } = &mut parts[0] else {
        panic!("expected portable instruction text");
    };
    *text = "You are concise.".into();
    assert_eq!(
        extra.get("cache_control"),
        Some(&json!({"type": "ephemeral"}))
    );

    let encoded = codec.encode(&annotated, &original).unwrap();
    let mut expected = original.clone();
    expected.content["system"][0]["text"] = json!("You are concise.");
    assert_eq!(encoded, expected);
}

#[test]
fn anthropic_tool_edits_preserve_nested_unknown_fields_and_explicit_nulls() {
    let codec = AnthropicMessagesCodec;
    let original = make_request(json!({
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 64,
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [{
            "name": "lookup_before",
            "description": null,
            "input_schema": {"type": "object"},
            "strict": null,
            "future_tool": {"mode": "keep"}
        }],
        "tool_choice": {
            "type": "auto",
            "disable_parallel_tool_use": false,
            "future_choice": null
        }
    }));
    let mut annotated = codec.decode(&original).unwrap();
    let ToolDefinition::Function { function, .. } = &mut annotated.tools.as_mut().unwrap()[0]
    else {
        panic!("expected portable function tool");
    };
    function.name = "lookup_after".into();
    annotated.parallel_tool_calls = Some(false);

    let encoded = codec.encode(&annotated, &original).unwrap();
    let mut expected = original;
    expected.content["tools"][0]["name"] = json!("lookup_after");
    expected.content["tool_choice"]["disable_parallel_tool_use"] = json!(true);
    assert_eq!(encoded, expected);
}

#[test]
fn request_schema_rejects_malformed_known_anthropic_components() {
    let codec = AnthropicMessagesCodec;
    for content in [
        json!([{"type": "tool_use", "id": "toolu_1", "input": {}}]),
        json!([{"type": "tool_result", "tool_use_id": "toolu_1"}]),
    ] {
        let error = codec
            .decode(&make_request(json!({
                "model": "claude-sonnet-4-20250514",
                "max_tokens": 64,
                "messages": [{"role": "user", "content": content}]
            })))
            .unwrap_err();
        assert!(error.to_string().contains("missing"));
    }

    let error = codec
        .decode(&make_request(json!({
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 64,
            "messages": [],
            "stop_sequences": ["ok", 7]
        })))
        .unwrap_err();
    assert!(error.to_string().contains("stop_sequences"));

    for (field, malformed) in [
        ("top_k", json!("many")),
        ("temperature", json!("high")),
        ("stream", json!("yes")),
        ("container", json!(7)),
        ("metadata", json!("user-123")),
        ("cache_control", json!("ephemeral")),
        ("output_config", json!("high")),
        ("thinking", json!("enabled")),
    ] {
        let mut content = json!({
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 64,
            "messages": []
        });
        content[field] = malformed;
        let error = codec.decode(&make_request(content)).unwrap_err();
        assert!(
            error.to_string().contains(field),
            "unexpected error: {error}"
        );
    }

    let error = codec
        .decode(&make_request(json!({
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 64,
            "messages": [],
            "tools": [{
                "name": "lookup",
                "input_schema": {"type": "object"},
                "strict": "yes"
            }]
        })))
        .unwrap_err();
    assert!(error.to_string().contains("strict"));
}

// ===================================================================
// Request encode tests
// ===================================================================

#[test]
fn test_encode_round_trip_preserves_unmodeled_fields() {
    let codec = AnthropicMessagesCodec;
    let original = make_request(json!({
        "system": "Be helpful",
        "messages": [{ "role": "user", "content": "Hello" }],
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 100,
        "metadata": { "user_id": "abc" },
        "stream": true
    }));
    let annotated = codec.decode(&original).unwrap();
    let encoded = codec.encode(&annotated, &original).unwrap();
    let obj = encoded.content.as_object().unwrap();
    // Unmodeled fields preserved
    assert_eq!(obj.get("metadata"), Some(&json!({"user_id": "abc"})));
    assert_eq!(obj.get("stream"), Some(&json!(true)));
}

#[test]
fn test_encode_writes_anthropic_modeled_controls() {
    let codec = AnthropicMessagesCodec;
    let mut annotated = codec
        .decode(&make_request(json!({
            "messages": [{ "role": "user", "content": "Hi" }],
            "model": "claude-sonnet-4-20250514",
            "max_tokens": 100,
            "tool_choice": { "type": "auto" }
        })))
        .unwrap();
    annotated.metadata = Some(json!({"user_id":"abc"}));
    annotated.service_tier = Some("default".into());
    annotated.parallel_tool_calls = Some(false);
    let encoded = codec
        .encode(
            &annotated,
            &make_request(json!({
                "messages": [{ "role": "user", "content": "Hi" }],
                "model": "claude-sonnet-4-20250514",
                "max_tokens": 100,
                "tool_choice": { "type": "auto" }
            })),
        )
        .unwrap();
    let obj = encoded.content.as_object().unwrap();
    assert_eq!(obj.get("metadata"), Some(&json!({"user_id":"abc"})));
    assert_eq!(obj.get("service_tier"), Some(&json!("default")));
    assert_eq!(
        obj.get("tool_choice")
            .and_then(|v| v.get("disable_parallel_tool_use")),
        Some(&json!(true))
    );
}

#[test]
fn test_encode_synthesizes_tool_choice_for_parallel_tool_calls_edit() {
    let codec = AnthropicMessagesCodec;
    let original = make_request(json!({
        "messages": [{ "role": "user", "content": "Hi" }],
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 100
    }));
    let mut annotated = codec.decode(&original).unwrap();
    annotated.parallel_tool_calls = Some(false);

    let encoded = codec.encode(&annotated, &original).unwrap();
    assert_eq!(
        encoded.content["tool_choice"],
        json!({"type": "auto", "disable_parallel_tool_use": true})
    );
}

#[test]
fn test_encode_system_as_top_level() {
    let codec = AnthropicMessagesCodec;
    let original = make_request(json!({
        "system": "Original system",
        "messages": [{ "role": "user", "content": "Hello" }],
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 100
    }));
    let annotated = codec.decode(&original).unwrap();
    let encoded = codec.encode(&annotated, &original).unwrap();
    let obj = encoded.content.as_object().unwrap();
    // System should be a top-level field, not in messages
    assert_eq!(obj.get("system"), Some(&json!("Original system")));
    // Messages array should not contain a system role message
    let messages = obj.get("messages").unwrap().as_array().unwrap();
    for msg in messages {
        assert_ne!(msg.get("role").and_then(|r| r.as_str()), Some("system"));
    }
}

#[test]
fn test_encode_stop_sequences() {
    let codec = AnthropicMessagesCodec;
    let original = make_request(json!({
        "messages": [{ "role": "user", "content": "Hi" }],
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 100,
        "stop_sequences": ["\n\nHuman:"]
    }));
    let annotated = codec.decode(&original).unwrap();
    let encoded = codec.encode(&annotated, &original).unwrap();
    let obj = encoded.content.as_object().unwrap();
    // Should write stop_sequences (not stop)
    assert_eq!(obj.get("stop_sequences"), Some(&json!(["\n\nHuman:"])));
    assert!(!obj.contains_key("stop"));
}

#[test]
fn test_encode_tools_with_input_schema() {
    let codec = AnthropicMessagesCodec;
    let original = make_request(json!({
        "messages": [{ "role": "user", "content": "Hi" }],
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 100,
        "tools": [{
            "name": "get_weather",
            "description": "Get weather",
            "input_schema": { "type": "object" }
        }]
    }));
    let annotated = codec.decode(&original).unwrap();
    let encoded = codec.encode(&annotated, &original).unwrap();
    let obj = encoded.content.as_object().unwrap();
    let tools = obj.get("tools").unwrap().as_array().unwrap();
    assert_eq!(tools.len(), 1);
    // Should write input_schema (not parameters), and no function wrapper
    assert!(tools[0].get("input_schema").is_some());
    assert!(!tools[0].as_object().unwrap().contains_key("parameters"));
    assert!(!tools[0].as_object().unwrap().contains_key("type"));
    assert!(!tools[0].as_object().unwrap().contains_key("function"));
}

#[test]
fn test_encode_tool_choice_anthropic_format() {
    let codec = AnthropicMessagesCodec;
    let original = make_request(json!({
        "messages": [{ "role": "user", "content": "Hi" }],
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 100,
        "tool_choice": { "type": "auto" }
    }));
    let annotated = codec.decode(&original).unwrap();
    let encoded = codec.encode(&annotated, &original).unwrap();
    let obj = encoded.content.as_object().unwrap();
    assert_eq!(obj.get("tool_choice"), Some(&json!({"type": "auto"})));
}

#[test]
fn test_encode_max_tokens() {
    let codec = AnthropicMessagesCodec;
    let original = make_request(json!({
        "messages": [{ "role": "user", "content": "Hi" }],
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 200
    }));
    let annotated = codec.decode(&original).unwrap();
    let encoded = codec.encode(&annotated, &original).unwrap();
    let obj = encoded.content.as_object().unwrap();
    // Should write max_tokens (not max_completion_tokens or max_output_tokens)
    assert_eq!(obj.get("max_tokens"), Some(&json!(200)));
}

#[test]
fn test_helper_and_error_paths_cover_remaining_anthropic_branches() {
    assert_anthropic_helper_branches();
    assert_anthropic_codec_error_and_encode_paths();
}

fn assert_anthropic_helper_branches() {
    assert_eq!(json_f64(f64::NAN), Json::Null);
    assert_eq!(
        decode_anthropic_tool_choice(&json!({"type": "mystery"})),
        None
    );
    assert_eq!(decode_anthropic_tool_choice(&json!({"type": "tool"})), None);
    assert!(matches!(
        decode_anthropic_content(&json!([{ "type": "image", "source": "ignored" }])).unwrap(),
        MessageContent::Parts(parts)
            if matches!(parts.as_slice(), [super::super::request::ContentPart::Image { .. }])
    ));
}

fn assert_anthropic_codec_error_and_encode_paths() {
    let system_parts = MessageContent::Parts(vec![
        super::super::request::ContentPart::Text {
            text: "First".into(),
            extra: serde_json::Map::new(),
        },
        super::super::request::ContentPart::Text {
            text: "Second".into(),
            extra: serde_json::Map::new(),
        },
    ]);

    let codec = AnthropicMessagesCodec;

    match codec
        .decode(&make_request(json!("not-an-object")))
        .unwrap_err()
    {
        FlowError::InvalidArgument(message) => {
            assert!(message.contains("request content is not an object"))
        }
        other => panic!("unexpected decode error: {other}"),
    }

    let partial_usage = codec
        .decode_response(&json!({
            "content": [{ "type": "text", "text": "hi" }],
            "usage": { "input_tokens": 7 }
        }))
        .unwrap();
    assert_eq!(partial_usage.usage.unwrap().total_tokens, None);

    let annotated = AnnotatedLlmRequest {
        instructions: Some(system_parts),
        api_specific: None,
        messages: vec![],
        model: Some("claude-sonnet-4-20250514".into()),
        params: Some(GenerationParams {
            temperature: Some(0.3),
            max_tokens: Some(128),
            top_p: Some(0.8),
            stop: Some(vec!["END".into()]),
        }),
        tools: Some(vec![ToolDefinition::Function {
            function: FunctionDefinition {
                name: "lookup".into(),
                description: None,
                parameters: None,
                strict: None,
                extra: serde_json::Map::new(),
            },
            extra: serde_json::Map::new(),
        }]),
        tool_choice: Some(ToolChoice::None),
        store: None,
        previous_response_id: None,
        truncation: None,
        reasoning: None,
        include: None,
        user: None,
        metadata: None,
        service_tier: None,
        parallel_tool_calls: None,
        max_output_tokens: None,
        max_tool_calls: None,
        top_logprobs: None,
        stream: None,
        extra: serde_json::Map::new(),
    };

    let encoded = codec
        .encode(
            &annotated,
            &make_request(json!({
                "messages": [],
                "model": "claude-sonnet-4-20250514"
            })),
        )
        .unwrap();
    let obj = encoded.content.as_object().unwrap();
    assert_eq!(obj.get("temperature"), Some(&json!(0.3)));
    assert_eq!(obj.get("top_p"), Some(&json!(0.8)));
    assert_eq!(obj.get("stop_sequences"), Some(&json!(["END"])));
    assert_eq!(obj.get("tool_choice"), Some(&json!({"type": "none"})));
    assert_eq!(
        obj.get("system"),
        Some(&json!([
            {"type": "text", "text": "First"},
            {"type": "text", "text": "Second"}
        ]))
    );

    let tools = obj.get("tools").unwrap().as_array().unwrap();
    assert_eq!(tools[0].get("name"), Some(&json!("lookup")));
    assert!(tools[0].get("description").is_none());
    assert!(tools[0].get("input_schema").is_none());

    match codec.encode(&annotated, &make_request(json!("still-not-an-object"))) {
        Err(FlowError::InvalidArgument(message)) => {
            assert!(message.contains("not an object"));
        }
        other => panic!("unexpected encode result: {other:?}"),
    }
}

#[test]
fn anthropic_request_component_branch_matrix() {
    assert_anthropic_tool_choice_and_content_branches();
    assert_anthropic_message_and_tool_branches();
}

fn assert_anthropic_tool_choice_and_content_branches() {
    let specific = ToolChoice::Specific(ToolChoiceFunction {
        choice_type: "function".into(),
        function: ToolChoiceFunctionName {
            name: "lookup".into(),
        },
    });
    assert_eq!(
        encode_anthropic_tool_choice(&ToolChoice::Required).unwrap(),
        json!({"type": "any"})
    );
    assert_eq!(
        encode_anthropic_tool_choice(&specific).unwrap(),
        json!({"type": "tool", "name": "lookup"})
    );
    assert_eq!(
        encode_tool_choice_with_parallel_hint(&specific, Some(false)).unwrap(),
        json!({"type": "tool", "name": "lookup", "disable_parallel_tool_use": true})
    );
    let native_choice = ToolChoice::ProviderNative(ProviderNativeComponent {
        provider: "anthropic_messages".into(),
        kind: "future".into(),
        value: json!({"type": "future"}),
    });
    assert_eq!(
        encode_anthropic_tool_choice(&native_choice).unwrap(),
        json!({"type": "future"})
    );
    let mismatched_choice = ToolChoice::ProviderNative(ProviderNativeComponent {
        provider: "openai_chat".into(),
        kind: "future".into(),
        value: json!({"type": "future"}),
    });
    assert!(encode_anthropic_tool_choice(&mismatched_choice).is_err());

    for invalid in [json!(42), json!({"type": "text"})] {
        assert!(decode_anthropic_content_part(&invalid).is_err());
    }
    for invalid in [
        json!({"type": "tool_use", "name": "lookup", "input": {}}),
        json!({"type": "tool_use", "id": "call", "input": {}}),
        json!({"type": "tool_use", "id": "call", "name": "lookup"}),
        json!({"type": "tool_result", "content": "ok"}),
        json!({"type": "tool_result", "tool_use_id": "call"}),
        json!({"type": "tool_result", "tool_use_id": "call", "content": "ok", "is_error": "no"}),
    ] {
        assert!(decode_anthropic_content_part(&invalid).is_err());
    }
    assert!(decode_anthropic_content(&json!({})).is_err());

    let content = MessageContent::Parts(vec![
        ContentPart::Text {
            text: "hello".into(),
            extra: serde_json::Map::from_iter([(
                "cache_control".into(),
                json!({"type": "ephemeral"}),
            )]),
        },
        ContentPart::Image {
            image: json!({"source": {"type": "base64", "data": "a"}}),
            extra: serde_json::Map::from_iter([("alt".into(), json!("image"))]),
        },
        ContentPart::File {
            file: json!({"source": {"type": "text", "data": "notes"}}),
            extra: serde_json::Map::from_iter([("title".into(), json!("Notes"))]),
        },
        ContentPart::ToolUse {
            id: "call".into(),
            name: "lookup".into(),
            input: json!({"q": "x"}),
            extra: serde_json::Map::from_iter([("caller".into(), json!("client"))]),
        },
        ContentPart::ToolResult {
            tool_use_id: "call".into(),
            content: json!("ok"),
            is_error: Some(false),
            extra: serde_json::Map::from_iter([("future".into(), json!(1))]),
        },
        ContentPart::ProviderNative {
            provider: "anthropic_messages".into(),
            kind: "thinking".into(),
            value: json!({"type": "thinking", "thinking": "private"}),
        },
    ]);
    let encoded_content = encode_anthropic_content(&content).unwrap();
    assert_eq!(encoded_content.as_array().unwrap().len(), 6);
    assert_eq!(encoded_content[4]["is_error"], json!(false));
    assert!(
        encode_anthropic_content_part(&ContentPart::Image {
            image: json!("bad"),
            extra: serde_json::Map::new(),
        })
        .is_err()
    );
    assert!(
        encode_anthropic_content_part(&ContentPart::File {
            file: json!("bad"),
            extra: serde_json::Map::new(),
        })
        .is_err()
    );
    assert!(
        encode_anthropic_content_part(&ContentPart::Audio {
            audio: json!({}),
            extra: serde_json::Map::new(),
        })
        .is_err()
    );
}

fn assert_anthropic_message_and_tool_branches() {
    for invalid in [json!(42), json!({"content": "x"}), json!({"role": "user"})] {
        assert!(decode_anthropic_message(&invalid).is_err());
    }
    assert!(matches!(
        decode_anthropic_message(&json!({"role": "user", "content": "x", "name": "Ada"})).unwrap(),
        Message::ProviderNative { .. }
    ));
    assert!(matches!(
        decode_anthropic_message(&json!({"role": "system", "content": "x"})).unwrap(),
        Message::System { .. }
    ));
    assert!(matches!(
        decode_anthropic_message(&json!({"role": "future", "content": "x"})).unwrap(),
        Message::ProviderNative { .. }
    ));

    let assistant_without_content = Message::Assistant {
        content: None,
        tool_calls: None,
        name: None,
    };
    assert_eq!(
        encode_anthropic_message(&assistant_without_content).unwrap()["content"],
        json!([])
    );
    let native_message = Message::ProviderNative {
        provider: "anthropic_messages".into(),
        kind: "future".into(),
        value: json!({"role": "future", "content": null}),
    };
    assert_eq!(
        encode_anthropic_message(&native_message).unwrap()["role"],
        json!("future")
    );
    assert!(
        encode_anthropic_message(&Message::Developer {
            content: MessageContent::Text("no".into()),
            name: None,
        })
        .is_err()
    );

    assert!(decode_anthropic_tool(&json!(42)).is_err());
    assert!(matches!(
        decode_anthropic_tool(&json!({"type": "web_search_20250305", "name": "search"})).unwrap(),
        ToolDefinition::ProviderNative { .. }
    ));
    let rich_tool = ToolDefinition::Function {
        function: FunctionDefinition {
            name: "lookup".into(),
            description: Some("Lookup".into()),
            parameters: Some(json!({"type": "object"})),
            strict: Some(true),
            extra: serde_json::Map::from_iter([("future_function".into(), json!(1))]),
        },
        extra: serde_json::Map::from_iter([("cache_control".into(), json!({"type": "ephemeral"}))]),
    };
    assert_eq!(
        encode_anthropic_tool(&rich_tool).unwrap()["strict"],
        json!(true)
    );
    let native_tool = ToolDefinition::ProviderNative {
        provider: "anthropic_messages".into(),
        kind: "web_search".into(),
        value: json!({"type": "web_search", "name": "search"}),
    };
    assert_eq!(
        encode_anthropic_tool(&native_tool).unwrap()["type"],
        json!("web_search")
    );
    let mismatched_tool = ToolDefinition::ProviderNative {
        provider: "openai_chat".into(),
        kind: "custom".into(),
        value: json!({"type": "custom"}),
    };
    assert!(encode_anthropic_tool(&mismatched_tool).is_err());
}

#[test]
fn test_encode_tool_choice_any_to_anthropic() {
    let codec = AnthropicMessagesCodec;
    let original = make_request(json!({
        "messages": [{ "role": "user", "content": "Hi" }],
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 100,
        "tool_choice": { "type": "any" }
    }));
    let annotated = codec.decode(&original).unwrap();
    let encoded = codec.encode(&annotated, &original).unwrap();
    let obj = encoded.content.as_object().unwrap();
    assert_eq!(obj.get("tool_choice"), Some(&json!({"type": "any"})));
}

#[test]
fn test_encode_tool_choice_specific_to_anthropic() {
    let codec = AnthropicMessagesCodec;
    let original = make_request(json!({
        "messages": [{ "role": "user", "content": "Hi" }],
        "model": "claude-sonnet-4-20250514",
        "max_tokens": 100,
        "tool_choice": { "type": "tool", "name": "my_func" }
    }));
    let annotated = codec.decode(&original).unwrap();
    let encoded = codec.encode(&annotated, &original).unwrap();
    let obj = encoded.content.as_object().unwrap();
    assert_eq!(
        obj.get("tool_choice"),
        Some(&json!({"type": "tool", "name": "my_func"}))
    );
}

// ===================================================================
// Streaming codec tests
// ===================================================================

use nemo_relay_types::codec::streaming::StreamingCodec;

#[test]
fn anthropic_streaming_codec_stores_extreme_indices_sparsely() {
    let codec = AnthropicMessagesStreamingCodec::new();
    let mut collector = codec.collector();

    // Check a safe sparse index first so a dense-storage regression fails before the
    // extreme indices could exhaust memory. These indices must also remain distinct
    // on platforms where usize is narrower than the provider's unsigned index.
    for (count, index) in [4096_u64, u64::MAX, 1_u64 << 32, 0].into_iter().enumerate() {
        collector(json!({
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "text", "text": ""}
        }))
        .unwrap();
        {
            let state = codec.state.lock().unwrap();
            assert_eq!(state.sparse_blocks.len(), (count + 1).min(3));
            assert_eq!(state.dense_blocks.len(), usize::from(index == 0));
        }
        collector(json!({
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "text_delta", "text": index.to_string()}
        }))
        .unwrap();
    }

    assert_eq!(
        codec.finalizer()()["content"],
        json!([
            {"type": "text", "text": "0"},
            {"type": "text", "text": "4096"},
            {"type": "text", "text": "4294967296"},
            {"type": "text", "text": "18446744073709551615"}
        ])
    );
}

#[test]
fn anthropic_streaming_codec_bounds_dense_storage_at_2048_indices() {
    let codec = AnthropicMessagesStreamingCodec::new();
    let mut collector = codec.collector();

    for index in [2048, 2047, 0] {
        collector(json!({
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "text", "text": ""}
        }))
        .unwrap();
        collector(json!({
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "text_delta", "text": index.to_string()}
        }))
        .unwrap();
    }
    {
        let state = codec.state.lock().unwrap();
        assert_eq!(state.dense_blocks.len(), 2048);
        assert_eq!(state.sparse_blocks.len(), 1);
    }
    assert_eq!(
        codec.finalizer()()["content"],
        json!([
            {"type": "text", "text": "0"},
            {"type": "text", "text": "2047"},
            {"type": "text", "text": "2048"}
        ])
    );
}

#[test]
fn anthropic_streaming_codec_preserves_sparse_block_replacement_and_order() {
    let codec = AnthropicMessagesStreamingCodec::new();
    let mut collector = codec.collector();

    for index in [2048, 3, 1, 3, 2048] {
        collector(json!({
            "type": "content_block_start",
            "index": index,
            "content_block": {"type": "text", "text": ""}
        }))
        .unwrap();
        collector(json!({
            "type": "content_block_delta",
            "index": index,
            "delta": {"type": "text_delta", "text": index.to_string()}
        }))
        .unwrap();
    }
    collector(json!({
        "type": "content_block_delta",
        "index": 2,
        "delta": {"type": "text_delta", "text": "orphaned"}
    }))
    .unwrap();

    assert_eq!(
        codec.finalizer()()["content"],
        json!([
            {"type": "text", "text": "1"},
            {"type": "text", "text": "3"},
            {"type": "text", "text": "2048"}
        ])
    );
}

#[test]
fn anthropic_streaming_codec_assembles_text_response() {
    let codec = AnthropicMessagesStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    collector(json!({
        "type": "message_start",
        "message": {
            "id": "msg_01ABC",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5-20251001",
            "content": [],
            "stop_reason": null,
            "stop_sequence": null,
            "usage": {"input_tokens": 100, "output_tokens": 0}
        }
    }))
    .unwrap();
    collector(json!({
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""}
    }))
    .unwrap();
    collector(json!({
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "Hello, "}
    }))
    .unwrap();
    collector(json!({
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "world."}
    }))
    .unwrap();
    collector(json!({"type": "content_block_stop", "index": 0})).unwrap();
    collector(json!({
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": null},
        "usage": {"input_tokens": 100, "output_tokens": 5}
    }))
    .unwrap();
    collector(json!({"type": "message_stop"})).unwrap();

    let assembled = finalizer();
    // Wire-compatible with RawAnthropicResponse — feed it back through the existing decoder.
    let annotated = AnthropicMessagesCodec
        .decode_response(&assembled)
        .expect("assembled response should decode");
    assert_eq!(annotated.id.as_deref(), Some("msg_01ABC"));
    assert_eq!(
        annotated.model.as_deref(),
        Some("claude-haiku-4-5-20251001")
    );
    assert_eq!(annotated.finish_reason, Some(FinishReason::Complete));
    assert_eq!(
        annotated.message,
        Some(MessageContent::Text("Hello, world.".to_string()))
    );
    let usage = annotated.usage.as_ref().unwrap();
    assert_eq!(usage.prompt_tokens, Some(100));
    assert_eq!(usage.completion_tokens, Some(5));
}

#[test]
fn anthropic_streaming_codec_preserves_usage_across_partial_updates() {
    let codec = AnthropicMessagesStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    collector(json!({
        "type": "message_start",
        "message": {
            "id": "msg_usage",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5-20251001",
            "content": [],
            "usage": {
                "input_tokens": 100,
                "output_tokens": 0,
                "cache_read_input_tokens": 25,
                "cache_creation_input_tokens": 10
            }
        }
    }))
    .unwrap();
    collector(json!({
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": null},
        "usage": {"output_tokens": 5}
    }))
    .unwrap();

    let annotated = AnthropicMessagesCodec
        .decode_response(&finalizer())
        .expect("assembled response should decode");
    let usage = annotated.usage.expect("usage should be retained");
    assert_eq!(usage.prompt_tokens, Some(100));
    assert_eq!(usage.completion_tokens, Some(5));
    assert_eq!(usage.total_tokens, Some(105));
    assert_eq!(usage.cache_read_tokens, Some(25));
    assert_eq!(usage.cache_write_total(), Some(10));
}

#[test]
fn anthropic_streaming_codec_accumulates_live_compaction_shape() {
    for (delta, expected) in [
        // A live Anthropic response omitted encrypted_content entirely.
        (
            json!({"type": "compaction_delta", "content": "<summary>state</summary>"}),
            json!({"type": "compaction", "content": "<summary>state</summary>"}),
        ),
        (
            json!({
                "type": "compaction_delta", "content": "<summary>state</summary>",
                "encrypted_content": "opaque"
            }),
            json!({
                "type": "compaction", "content": "<summary>state</summary>",
                "encrypted_content": "opaque"
            }),
        ),
        (
            json!({
                "type": "compaction_delta", "content": "<summary>state</summary>",
                "encrypted_content": null
            }),
            json!({
                "type": "compaction", "content": "<summary>state</summary>",
                "encrypted_content": null
            }),
        ),
    ] {
        let codec = AnthropicMessagesStreamingCodec::new();
        let mut collector = codec.collector();
        let finalizer = codec.finalizer();
        for event in [
            json!({
                "type": "message_start", "message": {
                    "id": "msg_compact", "type": "message", "role": "assistant",
                    "model": "claude-sonnet-4-6", "content": [],
                    "container": null, "stop_details": null, "diagnostics": null,
                    "service_tier": "standard",
                    "usage": {"input_tokens": 0, "output_tokens": 0}
                }
            }),
            json!({
                "type": "content_block_start", "index": 0,
                "content_block": {"type": "compaction", "content": null}
            }),
            json!({"type": "content_block_delta", "index": 0, "delta": delta}),
            json!({"type": "content_block_stop", "index": 0}),
            json!({
                "type": "message_delta",
                "delta": {"stop_reason": "compaction", "stop_sequence": null,
                    "container": null, "stop_details": null},
                "usage": {"input_tokens": 0, "output_tokens": 0},
                "context_management": {"applied_edits": []}
            }),
            json!({"type": "message_stop"}),
        ] {
            collector(event).unwrap();
        }
        let aggregate = finalizer();
        assert_eq!(aggregate["content"][0], expected);
        assert_eq!(aggregate.get("container"), Some(&Json::Null));
        assert_eq!(aggregate.get("stop_details"), Some(&Json::Null));
        assert_eq!(aggregate.get("diagnostics"), Some(&Json::Null));
        assert_eq!(aggregate["service_tier"], "standard");
        assert_eq!(
            aggregate["context_management"],
            json!({"applied_edits": []})
        );
    }
}

#[test]
fn anthropic_streaming_codec_preserves_extended_thinking_text_and_signature() {
    let codec = AnthropicMessagesStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    for event in [
        json!({
            "type": "message_start", "message": {
                "id": "msg_thinking", "type": "message", "role": "assistant",
                "model": "claude-sonnet-4-6", "content": [],
                "usage": {"input_tokens": 10, "output_tokens": 0}
            }
        }),
        json!({
            "type": "content_block_start", "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""}
        }),
        json!({
            "type": "content_block_delta", "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "Let me think."}
        }),
        json!({
            "type": "content_block_delta", "index": 0,
            "delta": {"type": "signature_delta", "signature": "EqQBCkYIBRgCKkA"}
        }),
        json!({"type": "content_block_stop", "index": 0}),
        json!({
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": null},
            "usage": {"input_tokens": 10, "output_tokens": 5}
        }),
        json!({"type": "message_stop"}),
    ] {
        collector(event).unwrap();
    }

    let aggregate = finalizer();
    assert_eq!(
        aggregate["content"][0],
        json!({
            "type": "thinking",
            "thinking": "Let me think.",
            "signature": "EqQBCkYIBRgCKkA"
        })
    );
}

#[test]
fn anthropic_streaming_codec_accumulates_thinking_split_across_deltas() {
    let codec = AnthropicMessagesStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    for event in [
        json!({
            "type": "message_start", "message": {
                "id": "msg_thinking_split", "type": "message", "role": "assistant",
                "model": "claude-sonnet-4-6", "content": [],
                "usage": {"input_tokens": 10, "output_tokens": 0}
            }
        }),
        json!({
            "type": "content_block_start", "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""}
        }),
        json!({
            "type": "content_block_delta", "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "Let me "}
        }),
        json!({
            "type": "content_block_delta", "index": 0,
            "delta": {"type": "thinking_delta", "thinking": "think."}
        }),
        json!({
            "type": "content_block_delta", "index": 0,
            "delta": {"type": "signature_delta", "signature": "first-half-"}
        }),
        json!({
            "type": "content_block_delta", "index": 0,
            "delta": {"type": "signature_delta", "signature": "second-half"}
        }),
        json!({"type": "content_block_stop", "index": 0}),
        json!({
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": null},
            "usage": {"input_tokens": 10, "output_tokens": 5}
        }),
        json!({"type": "message_stop"}),
    ] {
        collector(event).unwrap();
    }

    let aggregate = finalizer();
    assert_eq!(
        aggregate["content"][0],
        json!({
            "type": "thinking",
            "thinking": "Let me think.",
            "signature": "first-half-second-half"
        })
    );
}

#[test]
fn anthropic_streaming_codec_keeps_thinking_block_shape_when_no_delta_arrives() {
    // `content_block_start` is the only place a thinking block's shape is declared. A block that
    // receives neither a `thinking_delta` nor a `signature_delta` must keep that shape with the
    // fields preserved and empty rather than having them dropped.
    let codec = AnthropicMessagesStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    for event in [
        json!({
            "type": "message_start", "message": {
                "id": "msg_thinking_empty", "type": "message", "role": "assistant",
                "model": "claude-sonnet-4-6", "content": [],
                "usage": {"input_tokens": 10, "output_tokens": 0}
            }
        }),
        json!({
            "type": "content_block_start", "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""}
        }),
        json!({"type": "content_block_stop", "index": 0}),
        json!({
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": null},
            "usage": {"input_tokens": 10, "output_tokens": 0}
        }),
        json!({"type": "message_stop"}),
    ] {
        collector(event).unwrap();
    }

    let aggregate = finalizer();
    assert_eq!(
        aggregate["content"][0],
        json!({
            "type": "thinking",
            "thinking": "",
            "signature": ""
        })
    );
}

#[test]
fn anthropic_streaming_codec_preserves_signature_without_thinking_text() {
    // Thinking content can be withheld while the signature still arrives; the block has to keep
    // the empty `thinking` field and the signature it actually received.
    let codec = AnthropicMessagesStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    for event in [
        json!({
            "type": "message_start", "message": {
                "id": "msg_thinking_redacted", "type": "message", "role": "assistant",
                "model": "claude-sonnet-4-6", "content": [],
                "usage": {"input_tokens": 10, "output_tokens": 0}
            }
        }),
        json!({
            "type": "content_block_start", "index": 0,
            "content_block": {"type": "thinking", "thinking": "", "signature": ""}
        }),
        json!({
            "type": "content_block_delta", "index": 0,
            "delta": {"type": "signature_delta", "signature": "EqQBCkYIBRgCKkA"}
        }),
        json!({"type": "content_block_stop", "index": 0}),
        json!({
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": null},
            "usage": {"input_tokens": 10, "output_tokens": 0}
        }),
        json!({"type": "message_stop"}),
    ] {
        collector(event).unwrap();
    }

    let aggregate = finalizer();
    assert_eq!(
        aggregate["content"][0],
        json!({
            "type": "thinking",
            "thinking": "",
            "signature": "EqQBCkYIBRgCKkA"
        })
    );
}

#[test]
fn anthropic_streaming_codec_omits_unreported_message_metadata() {
    let codec = AnthropicMessagesStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    for event in [
        json!({
            "type": "message_start", "message": {
                "id": "msg_omitted_metadata", "type": "message", "role": "assistant",
                "model": "claude-sonnet-4-6", "content": [],
                "usage": {"input_tokens": 0, "output_tokens": 0}
            }
        }),
        json!({"type": "message_stop"}),
    ] {
        collector(event).unwrap();
    }

    let aggregate = finalizer();
    for field in ["container", "stop_details", "diagnostics"] {
        assert!(
            aggregate.get(field).is_none(),
            "{field} should stay absent when Anthropic omits it"
        );
    }
}

#[test]
fn anthropic_streaming_codec_assembles_tool_use_input_from_partial_json() {
    let codec = AnthropicMessagesStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    collector(json!({
        "type": "message_start",
        "message": {
            "id": "msg_tool",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5-20251001",
            "content": [],
            "usage": {"input_tokens": 50, "output_tokens": 0}
        }
    }))
    .unwrap();
    collector(json!({
        "type": "content_block_start",
        "index": 0,
        "content_block": {
            "type": "tool_use",
            "id": "toolu_01",
            "name": "lookup",
            "input": {}
        }
    }))
    .unwrap();
    for fragment in &["{\"q", "uery\":", " \"weath", "er\"}"] {
        collector(json!({
            "type": "content_block_delta",
            "index": 0,
            "delta": {"type": "input_json_delta", "partial_json": fragment}
        }))
        .unwrap();
    }
    collector(json!({"type": "content_block_stop", "index": 0})).unwrap();
    collector(json!({
        "type": "message_delta",
        "delta": {"stop_reason": "tool_use"},
        "usage": {"input_tokens": 50, "output_tokens": 12}
    }))
    .unwrap();

    let assembled = finalizer();
    let annotated = AnthropicMessagesCodec
        .decode_response(&assembled)
        .expect("assembled response should decode");
    assert_eq!(annotated.finish_reason, Some(FinishReason::ToolUse));
    let tool_calls = annotated.tool_calls.expect("tool_calls present");
    assert_eq!(tool_calls.len(), 1);
    assert_eq!(tool_calls[0].id, "toolu_01");
    assert_eq!(tool_calls[0].name, "lookup");
    assert_eq!(tool_calls[0].arguments, json!({"query": "weather"}));
}

#[test]
fn anthropic_streaming_codec_preserves_unknown_block_types() {
    // Server-side tool blocks (web_search_tool_result) ship full content at content_block_start
    // and have no deltas; the codec must preserve them in the assembled content array.
    let codec = AnthropicMessagesStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    collector(json!({
        "type": "message_start",
        "message": {
            "id": "msg_ws",
            "type": "message",
            "role": "assistant",
            "model": "claude-haiku-4-5-20251001",
            "usage": {"input_tokens": 1, "output_tokens": 0}
        }
    }))
    .unwrap();
    collector(json!({
        "type": "content_block_start",
        "index": 0,
        "content_block": {
            "type": "web_search_tool_result",
            "tool_use_id": "srvtoolu_42",
            "content": [
                {"type": "web_search_result", "title": "First", "url": "https://a"},
                {"type": "web_search_result", "title": "Second", "url": "https://b"}
            ]
        }
    }))
    .unwrap();
    collector(json!({"type": "content_block_stop", "index": 0})).unwrap();

    let assembled = finalizer();
    let block = &assembled["content"][0];
    assert_eq!(block["type"], json!("web_search_tool_result"));
    assert_eq!(block["tool_use_id"], json!("srvtoolu_42"));
    assert_eq!(block["content"][0]["title"], json!("First"));
    assert_eq!(block["content"][1]["url"], json!("https://b"));
}

#[test]
fn anthropic_streaming_codec_attaches_citations_to_text_blocks() {
    let codec = AnthropicMessagesStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    collector(json!({
        "type": "message_start",
        "message": {
            "id": "msg_c", "type": "message", "role": "assistant",
            "model": "claude-haiku-4-5-20251001", "usage": {}
        }
    }))
    .unwrap();
    collector(json!({
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "text", "text": ""}
    }))
    .unwrap();
    collector(json!({
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "citations_delta", "citation": {
            "type": "web_search_result_location",
            "cited_text": "Hello",
            "url": "https://example.com",
            "title": "Source"
        }}
    }))
    .unwrap();
    collector(json!({
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "text_delta", "text": "Hello"}
    }))
    .unwrap();

    let assembled = finalizer();
    let block = &assembled["content"][0];
    assert_eq!(block["text"], json!("Hello"));
    let citations = block["citations"].as_array().expect("citations array");
    assert_eq!(citations.len(), 1);
    assert_eq!(citations[0]["url"], json!("https://example.com"));
}

#[test]
fn anthropic_streaming_codec_keeps_empty_object_input_for_tool_without_arguments() {
    // A tool called with no arguments streams a single empty `partial_json` fragment. The
    // assembled input stays the `{}` from content_block_start instead of becoming "".
    let codec = AnthropicMessagesStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    collector(json!({
        "type": "message_start",
        "message": {
            "id": "msg_e", "type": "message", "role": "assistant",
            "model": "claude-haiku-4-5-20251001", "usage": {}
        }
    }))
    .unwrap();
    collector(json!({
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "tool_use", "id": "toolu_e", "name": "get_time", "input": {}}
    }))
    .unwrap();
    collector(json!({
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "input_json_delta", "partial_json": ""}
    }))
    .unwrap();
    collector(json!({"type": "content_block_stop", "index": 0})).unwrap();

    let assembled = finalizer();
    let block = &assembled["content"][0];
    assert_eq!(block["type"], json!("tool_use"));
    assert_eq!(block["id"], json!("toolu_e"));
    assert_eq!(block["input"], json!({}));
}

#[test]
fn anthropic_streaming_codec_keeps_partial_json_when_unparseable() {
    // Truncated stream: input_json_delta fragments don't form valid JSON. Codec must not drop
    // the tool_use block; surface the raw concatenation as a string fallback so observability
    // captures partial intent.
    let codec = AnthropicMessagesStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    collector(json!({
        "type": "message_start",
        "message": {
            "id": "msg_p", "type": "message", "role": "assistant",
            "model": "claude-haiku-4-5-20251001", "usage": {}
        }
    }))
    .unwrap();
    collector(json!({
        "type": "content_block_start",
        "index": 0,
        "content_block": {"type": "tool_use", "id": "toolu_p", "name": "go", "input": {}}
    }))
    .unwrap();
    collector(json!({
        "type": "content_block_delta",
        "index": 0,
        "delta": {"type": "input_json_delta", "partial_json": "{\"q\": \"trun"}
    }))
    .unwrap();

    let assembled = finalizer();
    let block = &assembled["content"][0];
    assert_eq!(block["type"], json!("tool_use"));
    assert_eq!(block["id"], json!("toolu_p"));
    assert_eq!(block["input"], json!("{\"q\": \"trun"));
}

#[test]
fn anthropic_helpers_cover_invalid_and_provider_native_values() {
    let codec = AnthropicMessagesCodec;
    for invalid_request in [
        json!({}),
        json!({"messages": false}),
        json!({"messages": [], "tools": false}),
    ] {
        assert!(codec.decode(&make_request(invalid_request)).is_err());
    }

    assert!(decode_anthropic_tool_choice(&Json::Null).is_none());
    assert!(decode_anthropic_tool_choice(&json!({"type": "provider_choice"})).is_none());
    assert!(decode_parallel_tool_calls(&json!(false)).unwrap().is_none());

    let mut object = serde_json::Map::from_iter([("remove".into(), json!(true))]);
    set_or_remove_json(&mut object, "remove", None);
    assert!(!object.contains_key("remove"));
    set_or_remove_json(&mut object, "insert", Some(json!(42)));
    assert_eq!(object["insert"], json!(42));

    assert!(AnthropicMessagesStreamingCodec::default().finalizer()().is_object());
}

#[test]
fn anthropic_streaming_codec_ignores_incomplete_lifecycle_frames() {
    // A disconnected SSE stream can leave any lifecycle event only partially
    // populated. The collector must keep the valid usage snapshot while
    // ignoring frames that cannot identify a message or content block.
    let codec = AnthropicMessagesStreamingCodec::default();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    for frame in [
        json!({"type": "message_start"}),
        json!({"type": "content_block_start"}),
        json!({"type": "content_block_start", "index": 0}),
        json!({"type": "content_block_start", "index": 0, "content_block": []}),
        json!({"type": "content_block_delta"}),
        json!({"type": "content_block_delta", "index": 0}),
        json!({
            "type": "content_block_delta",
            "index": 5,
            "delta": {"type": "text_delta", "text": "orphaned"}
        }),
        json!({
            "type": "message_delta",
            "usage": {"input_tokens": 3, "output_tokens": 0}
        }),
    ] {
        collector(frame).unwrap();
    }

    assert_eq!(
        finalizer(),
        json!({
            "content": [],
            "usage": {"input_tokens": 3, "output_tokens": 0},
        })
    );
}

#[test]
fn response_decode_preserves_retained_array_validation_and_unknown_fields() {
    let codec = AnthropicMessagesCodec;
    for response in [
        json!({"content": {}}),
        json!({"content": "invalid"}),
        json!([1]),
    ] {
        assert!(codec.decode_response(&response).is_err(), "{response}");
    }
    for response in [json!({}), json!({"content": null})] {
        let decoded = codec.decode_response(&response).unwrap();
        assert!(decoded.message.is_none());
        assert!(!decoded.extra.contains_key("content"));
    }
    let response = json!({
        "content": [{"type": "vendor_extension", "nested": [{"payload": "🦀\nquoted \"text\"", "value": null}]}],
        "vendor_field": {"preserved": [1, true, "yes"]}
    });
    let decoded = codec.decode_response(&response).unwrap();
    assert_eq!(decoded.extra["vendor_field"], response["vendor_field"]);
    assert!(!decoded.extra.contains_key("content"));
    let retained = match decoded.api_specific.unwrap() {
        ApiSpecificResponse::AnthropicMessages { content_blocks, .. } => content_blocks,
        other => panic!("unexpected response: {other:?}"),
    };
    assert_eq!(retained.as_ref(), response["content"].as_array());
}

#[test]
fn anthropic_streaming_codec_keeps_message_start_usage_when_delta_reports_null() {
    let codec = AnthropicMessagesStreamingCodec::new();
    let mut collector = codec.collector();
    collector(json!({
        "type": "message_start",
        "message": {
            "id": "msg_1",
            "type": "message",
            "role": "assistant",
            "model": "claude-sonnet-4-20250514",
            "content": [],
            "stop_reason": null,
            "stop_sequence": null,
            "usage": {
                "input_tokens": 10,
                "cache_creation_input_tokens": 200,
                "cache_read_input_tokens": 900,
                "output_tokens": 1
            }
        }
    }))
    .unwrap();
    collector(json!({
        "type": "message_delta",
        "delta": {"stop_reason": "end_turn", "stop_sequence": null},
        "usage": {
            "input_tokens": null,
            "cache_creation_input_tokens": null,
            "cache_read_input_tokens": null,
            "output_tokens": 15
        }
    }))
    .unwrap();

    let usage = &codec.finalizer()()["usage"];
    assert_eq!(usage["input_tokens"], json!(10));
    assert_eq!(usage["cache_creation_input_tokens"], json!(200));
    assert_eq!(usage["cache_read_input_tokens"], json!(900));
    assert_eq!(usage["output_tokens"], json!(15));
}
