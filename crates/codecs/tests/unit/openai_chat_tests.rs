// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for openai chat in the NeMo Relay core crate.

use super::*;
use serde_json::json;

use super::super::request::{
    ContentPart, FunctionCall, FunctionDefinition, Message, MessageContent, OpenAiImageUrl,
    ProviderNativeComponent, ToolCall, ToolChoiceFunction, ToolChoiceFunctionName,
};
use super::super::response::{ApiSpecificResponse, CostSource, FinishReason};

// -------------------------------------------------------------------
// Helpers
// -------------------------------------------------------------------

fn make_request(content: Json) -> LlmRequest {
    LlmRequest {
        headers: serde_json::Map::new(),
        content,
    }
}

#[test]
fn owned_encode_reuses_unchanged_image_buffers() {
    let codec = OpenAIChatCodec;
    for change_model in [false, true] {
        let original = make_request(json!({
            "model": "gpt-4o",
            "messages": [{"role": "user", "content": [{
                "type": "image_url",
                "image_url": {"url": format!("data:image/jpeg;base64,{}", "A".repeat(1024 * 1024))}
            }]}],
            "vendor_payload": "preserve me"
        }));
        let image_pointer = original.content["messages"][0]["content"][0]["image_url"]["url"]
            .as_str()
            .unwrap()
            .as_ptr();
        let baseline = codec.decode(&original).unwrap();
        let mut annotated = baseline.clone();
        if change_model {
            annotated.model = Some("gpt-4.1".into());
        }
        let expected = codec
            .encode_with_baseline(&annotated, &original, &baseline)
            .unwrap();

        let encoded = codec
            .encode_owned_with_baseline(&annotated, original, &baseline)
            .unwrap();

        assert_eq!(encoded, expected);
        assert_eq!(
            encoded.content["messages"][0]["content"][0]["image_url"]["url"]
                .as_str()
                .unwrap()
                .as_ptr(),
            image_pointer,
            "owned encoding must retain the original image allocation"
        );
    }
}

/// Full Chat Completions response with text + tool calls + usage + cached tokens.
fn full_chat_response() -> Json {
    json!({
        "id": "chatcmpl-abc123",
        "object": "chat.completion",
        "created": 1677858242,
        "model": "gpt-4o-2024-08-06",
        "service_tier": "default",
        "system_fingerprint": "fp_44709d6fcb",
        "choices": [{
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Hello!",
                "tool_calls": [{
                    "id": "call_abc123",
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": "{\"city\":\"NYC\"}"
                    }
                }]
            },
            "finish_reason": "stop",
            "logprobs": {
                "content": [{
                    "token": "Hello",
                    "logprob": -0.317
                }]
            }
        }],
        "usage": {
            "prompt_tokens": 9,
            "completion_tokens": 12,
            "total_tokens": 21,
            "prompt_tokens_details": {
                "cached_tokens": 5
            }
        }
    })
}

// ===================================================================
// Response decode tests
// ===================================================================

#[test]
fn test_decode_full_response() {
    let codec = OpenAIChatCodec;
    let resp = codec.decode_response(&full_chat_response()).unwrap();

    assert_eq!(resp.id, Some("chatcmpl-abc123".into()));
    assert_eq!(resp.model, Some("gpt-4o-2024-08-06".into()));
    assert_eq!(resp.message, Some(MessageContent::Text("Hello!".into())));
    assert_eq!(resp.finish_reason, Some(FinishReason::Complete));

    let tool_calls = resp.tool_calls.unwrap();
    assert_eq!(tool_calls.len(), 1);
    assert_eq!(tool_calls[0].id, "call_abc123");
    assert_eq!(tool_calls[0].name, "get_weather");
    assert_eq!(tool_calls[0].arguments, json!({"city": "NYC"}));

    let usage = resp.usage.unwrap();
    assert_eq!(usage.prompt_tokens, Some(9));
    assert_eq!(usage.completion_tokens, Some(12));
    assert_eq!(usage.total_tokens, Some(21));
    assert_eq!(usage.cache_read_tokens, Some(5));
    assert_eq!(usage.cache_write_tokens, None);
}

#[test]
fn chat_cache_writes_are_part_of_prompt_tokens() {
    let mut response = full_chat_response();
    response["usage"]["cache_write_tokens"] = json!(3);
    for (reads, expected) in [(json!(5), Some(1)), (Json::Null, Some(6)), (json!(7), None)] {
        response["usage"]["prompt_tokens_details"]["cached_tokens"] = reads;
        let usage = OpenAIChatCodec
            .decode_response(&response)
            .unwrap()
            .usage
            .unwrap();
        assert_eq!(usage.cache_write_total(), Some(3));
        assert_eq!(usage.uncached_input_tokens, expected);
    }
}

#[test]
fn test_decode_response_cached_tokens() {
    let codec = OpenAIChatCodec;
    let response = json!({
        "id": "chatcmpl-cached",
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": "Hi" },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "prompt_tokens_details": {
                "cached_tokens": 42
            }
        }
    });
    let resp = codec.decode_response(&response).unwrap();
    let usage = resp.usage.unwrap();
    assert_eq!(usage.cache_read_tokens, Some(42));
    assert_eq!(usage.uncached_input_tokens, Some(58));
}

#[test]
fn test_decode_response_drops_completion_tokens_details() {
    let codec = OpenAIChatCodec;
    let response = json!({
        "id": "chatcmpl-reasoning",
        "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "message": { "role": "assistant", "content": "Hi" },
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 100,
            "completion_tokens": 50,
            "total_tokens": 150,
            "completion_tokens_details": { "reasoning_tokens": 40 }
        }
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(resp.usage.as_ref().unwrap().completion_tokens, Some(50));
    let serialized = serde_json::to_string(&resp).unwrap();
    assert!(!serialized.contains("completion_tokens_details"));
    assert!(!serialized.contains("reasoning_tokens"));
}

#[test]
fn test_decode_response_provider_reported_cost() {
    let codec = OpenAIChatCodec;
    let response = json!({
        "id": "chatcmpl_cost",
        "object": "chat.completion",
        "model": "gpt-4o-mini",
        "choices": [{
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "cost": {
                "total": 0.0123,
                "input": 0.004,
                "output": 0.0083
            }
        }
    });

    let resp = codec.decode_response(&response).unwrap();
    let cost = resp.usage.unwrap().cost.unwrap();

    assert_eq!(cost.total, Some(0.0123));
    assert_eq!(cost.input, Some(0.004));
    assert_eq!(cost.output, Some(0.0083));
    assert_eq!(cost.source, CostSource::ProviderReported);
}

#[test]
fn test_decode_response_openrouter_scalar_provider_reported_cost() {
    let codec = OpenAIChatCodec;
    let response = json!({
        "id": "gen-openrouter-cost",
        "object": "chat.completion",
        "model": "nvidia/nemotron-3-ultra-550b-a55b:free",
        "provider": "Nvidia",
        "choices": [{
            "message": {"role": "assistant", "content": "ok"},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 10,
            "completion_tokens": 5,
            "total_tokens": 15,
            "cost": 0,
            "cost_details": {"upstream_inference_cost": 0}
        }
    });

    let resp = codec.decode_response(&response).unwrap();
    let cost = resp.usage.unwrap().cost.unwrap();

    assert_eq!(cost.total, Some(0.0));
    assert_eq!(cost.currency, "USD");
    assert_eq!(cost.source, CostSource::ProviderReported);
}

#[test]
fn test_decode_response_scalar_provider_reported_cost_honors_cost_usd_precedence() {
    let codec = OpenAIChatCodec;
    let scalar_response = json!({"usage": {"cost": 0.0123}});
    let scalar_cost = codec
        .decode_response(&scalar_response)
        .unwrap()
        .usage
        .unwrap()
        .cost
        .unwrap();

    assert_eq!(scalar_cost.total, Some(0.0123));
    assert_eq!(scalar_cost.source, CostSource::ProviderReported);

    let conflicting_response = json!({"usage": {"cost_usd": 0.0456, "cost": 0.0123}});
    let conflicting_cost = codec
        .decode_response(&conflicting_response)
        .unwrap()
        .usage
        .unwrap()
        .cost
        .unwrap();

    assert_eq!(conflicting_cost.total, Some(0.0456));
    assert_eq!(conflicting_cost.source, CostSource::ProviderReported);

    let conflicting_detailed_response = json!({
        "usage": {
            "cost_usd": 0.0456,
            "cost": {
                "total": 0.0123,
                "input": 0.004,
                "output": 0.0083
            }
        }
    });
    let conflicting_detailed_cost = codec
        .decode_response(&conflicting_detailed_response)
        .unwrap()
        .usage
        .unwrap()
        .cost
        .unwrap();

    assert_eq!(conflicting_detailed_cost.total, Some(0.0456));
    assert_eq!(
        conflicting_detailed_cost.source,
        CostSource::ProviderReported
    );
}

#[test]
fn test_decode_response_finish_reason_stop() {
    let codec = OpenAIChatCodec;
    let response = json!({
        "choices": [{
            "message": { "content": "done" },
            "finish_reason": "stop"
        }]
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(resp.finish_reason, Some(FinishReason::Complete));
}

#[test]
fn test_decode_response_finish_reason_tool_calls() {
    let codec = OpenAIChatCodec;
    let response = json!({
        "choices": [{
            "message": { "content": null },
            "finish_reason": "tool_calls"
        }]
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(resp.finish_reason, Some(FinishReason::ToolUse));
}

#[test]
fn test_decode_response_finish_reason_length() {
    let codec = OpenAIChatCodec;
    let response = json!({
        "choices": [{
            "message": { "content": "truncated" },
            "finish_reason": "length"
        }]
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(resp.finish_reason, Some(FinishReason::Length));
}

#[test]
fn test_decode_response_finish_reason_content_filter() {
    let codec = OpenAIChatCodec;
    let response = json!({
        "choices": [{
            "message": { "content": "" },
            "finish_reason": "content_filter"
        }]
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(resp.finish_reason, Some(FinishReason::ContentFilter));
}

#[test]
fn test_decode_response_finish_reason_unknown() {
    let codec = OpenAIChatCodec;
    let response = json!({
        "choices": [{
            "message": { "content": "" },
            "finish_reason": "some_new_reason"
        }]
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(
        resp.finish_reason,
        Some(FinishReason::Unknown("some_new_reason".into()))
    );
}

#[test]
fn test_decode_response_tool_call_arguments_parsed() {
    let codec = OpenAIChatCodec;
    let response = json!({
        "choices": [{
            "message": {
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "search",
                        "arguments": "{\"query\":\"weather\",\"limit\":5}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    });
    let resp = codec.decode_response(&response).unwrap();
    let tc = &resp.tool_calls.unwrap()[0];
    assert_eq!(tc.arguments, json!({"query": "weather", "limit": 5}));
    // Arguments should be a Json object, not a Json::String
    assert!(tc.arguments.is_object());
}

#[test]
fn test_decode_response_custom_tool_call_preserves_string_input() {
    let input = r#"{"query":"weather"}"#;
    let response = json!({
        "choices": [{
            "message": {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_custom",
                    "type": "custom",
                    "custom": {"name": "code_exec", "input": input}
                }]
            },
            "finish_reason": "tool_calls"
        }]
    });
    let resp = OpenAIChatCodec.decode_response(&response).unwrap();
    let calls = resp.tool_calls.unwrap();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "call_custom");
    assert_eq!(calls[0].name, "code_exec");
    assert_eq!(calls[0].arguments, json!(input));
}

#[test]
fn test_decode_response_api_specific_fields() {
    let codec = OpenAIChatCodec;
    let resp = codec.decode_response(&full_chat_response()).unwrap();
    match resp.api_specific.unwrap() {
        ApiSpecificResponse::OpenAIChat {
            logprobs,
            system_fingerprint,
            service_tier,
        } => {
            assert!(logprobs.is_some());
            assert_eq!(system_fingerprint, Some("fp_44709d6fcb".into()));
            assert_eq!(service_tier, Some("default".into()));
        }
        other => panic!("Expected OpenAIChat, got {other:?}"),
    }
}

#[test]
fn test_decode_response_extra_fields_preserved() {
    let codec = OpenAIChatCodec;
    let response = json!({
        "id": "chatcmpl-test",
        "object": "chat.completion",
        "created": 1234567890,
        "model": "gpt-4",
        "choices": [{
            "message": { "content": "hi" },
            "finish_reason": "stop"
        }],
        "custom_future_field": "preserved_value",
        "another_field": 42
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(resp.extra.get("object"), Some(&json!("chat.completion")));
    assert_eq!(resp.extra.get("created"), Some(&json!(1234567890)));
    assert_eq!(
        resp.extra.get("custom_future_field"),
        Some(&json!("preserved_value"))
    );
    assert_eq!(resp.extra.get("another_field"), Some(&json!(42)));
}

#[test]
fn test_decode_minimal_response() {
    let codec = OpenAIChatCodec;
    let response = json!({});
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(resp.id, None);
    assert_eq!(resp.model, None);
    assert_eq!(resp.message, None);
    assert_eq!(resp.tool_calls, None);
    assert_eq!(resp.finish_reason, None);
    assert_eq!(resp.usage, None);
}

#[test]
fn test_decode_invalid_json_type() {
    let codec = OpenAIChatCodec;
    // A JSON string (not an object) should fail to decode
    let response = json!("not an object");
    let result = codec.decode_response(&response);
    assert!(result.is_err());
}

// ===================================================================
// Tool call robustness: partial / missing fields (issue #6)
// ===================================================================

#[test]
fn test_decode_response_tool_call_missing_function() {
    let codec = OpenAIChatCodec;
    let response = json!({
        "choices": [{
            "message": {
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function"
                }]
            },
            "finish_reason": "tool_calls"
        }]
    });
    let resp = codec.decode_response(&response).unwrap();
    let tool_calls = resp.tool_calls.unwrap();
    assert!(
        tool_calls.is_empty(),
        "tool call without function body should be skipped"
    );
}

#[test]
fn test_decode_response_tool_call_null_function() {
    let codec = OpenAIChatCodec;
    let response = json!({
        "choices": [{
            "message": {
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": null
                }]
            },
            "finish_reason": "tool_calls"
        }]
    });
    let resp = codec.decode_response(&response).unwrap();
    let tool_calls = resp.tool_calls.unwrap();
    assert!(
        tool_calls.is_empty(),
        "tool call with null function should be skipped"
    );
}

#[test]
fn test_decode_response_tool_call_missing_id() {
    let codec = OpenAIChatCodec;
    let response = json!({
        "choices": [{
            "message": {
                "content": null,
                "tool_calls": [{
                    "type": "function",
                    "function": {
                        "name": "get_weather",
                        "arguments": "{\"city\":\"NYC\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    });
    let resp = codec.decode_response(&response).unwrap();
    let tool_calls = resp.tool_calls.unwrap();
    assert_eq!(tool_calls.len(), 1);
    assert_eq!(
        tool_calls[0].id, "",
        "missing id should default to empty string"
    );
    assert_eq!(tool_calls[0].name, "get_weather");
}

#[test]
fn test_decode_response_tool_call_missing_function_name() {
    let codec = OpenAIChatCodec;
    let response = json!({
        "choices": [{
            "message": {
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "arguments": "{\"city\":\"NYC\"}"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    });
    let resp = codec.decode_response(&response).unwrap();
    let tool_calls = resp.tool_calls.unwrap();
    assert!(
        tool_calls.is_empty(),
        "tool call without function name should be skipped"
    );
}

#[test]
fn test_decode_response_tool_call_missing_arguments() {
    let codec = OpenAIChatCodec;
    let response = json!({
        "choices": [{
            "message": {
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {
                        "name": "get_time"
                    }
                }]
            },
            "finish_reason": "tool_calls"
        }]
    });
    let resp = codec.decode_response(&response).unwrap();
    let tool_calls = resp.tool_calls.unwrap();
    assert_eq!(tool_calls.len(), 1);
    assert_eq!(tool_calls[0].name, "get_time");
    assert_eq!(
        tool_calls[0].arguments,
        json!({}),
        "missing arguments should default to empty object"
    );
}

#[test]
fn test_decode_response_mixed_valid_and_partial_tool_calls() {
    let codec = OpenAIChatCodec;
    let response = json!({
        "choices": [{
            "message": {
                "content": null,
                "tool_calls": [
                    {
                        "id": "call_good",
                        "type": 42,
                        "function": {
                            "name": "get_weather",
                            "arguments": "{\"city\":\"NYC\"}"
                        }
                    },
                    {
                        "type": "custom",
                        "custom": {"name": "invalid", "input": {}}
                    },
                    {
                        "id": "call_partial",
                        "type": "function"
                    },
                    {
                        "type": "function",
                        "function": {
                            "name": "get_time",
                            "arguments": "{}"
                        }
                    }
                ]
            },
            "finish_reason": "tool_calls"
        }]
    });
    let resp = codec.decode_response(&response).unwrap();
    let tool_calls = resp.tool_calls.unwrap();
    assert_eq!(
        tool_calls.len(),
        2,
        "only complete tool calls should be kept"
    );
    assert_eq!(tool_calls[0].id, "call_good");
    assert_eq!(tool_calls[0].name, "get_weather");
    assert_eq!(tool_calls[1].id, "", "missing id defaults to empty string");
    assert_eq!(tool_calls[1].name, "get_time");
}

#[test]
fn test_decode_response_tool_call_empty_tool_calls_array() {
    let codec = OpenAIChatCodec;
    let response = json!({
        "choices": [{
            "message": {
                "content": "No tools needed",
                "tool_calls": []
            },
            "finish_reason": "stop"
        }]
    });
    let resp = codec.decode_response(&response).unwrap();
    let tool_calls = resp.tool_calls.unwrap();
    assert!(tool_calls.is_empty());
    assert_eq!(
        resp.message,
        Some(MessageContent::Text("No tools needed".into()))
    );
}

// ===================================================================
// Request decode tests
// ===================================================================

#[test]
fn test_decode_request_full() {
    let codec = OpenAIChatCodec;
    let request = make_request(json!({
        "messages": [
            {"role": "system", "content": "Be helpful"},
            {"role": "user", "content": "Hello"}
        ],
        "model": "gpt-4o",
        "temperature": 0.7,
        "max_tokens": 100,
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Get weather",
                "parameters": {"type": "object"}
            }
        }],
        "tool_choice": "auto"
    }));
    let annotated = codec.decode(&request).unwrap();
    assert_eq!(annotated.messages.len(), 2);
    assert_eq!(annotated.model, Some("gpt-4o".into()));

    let params = annotated.params.unwrap();
    assert_eq!(params.temperature, Some(0.7));
    assert_eq!(params.max_tokens, Some(100));

    let tools = annotated.tools.unwrap();
    assert_eq!(tools.len(), 1);
    let ToolDefinition::Function { function, .. } = &tools[0] else {
        panic!("expected a portable function tool");
    };
    assert_eq!(function.name, "get_weather");

    assert_eq!(annotated.tool_choice, Some(ToolChoice::Auto));
}

#[test]
fn test_decode_request_max_completion_tokens() {
    let codec = OpenAIChatCodec;
    let request = make_request(json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "model": "gpt-4o",
        "max_completion_tokens": 200
    }));
    let annotated = codec.decode(&request).unwrap();
    let params = annotated.params.unwrap();
    assert_eq!(params.max_tokens, Some(200));
}

#[test]
fn test_decode_request_extra_fields() {
    let codec = OpenAIChatCodec;
    let request = make_request(json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "model": "gpt-4o",
        "stream": true,
        "seed": 42,
        "response_format": {"type": "json_object"}
    }));
    let annotated = codec.decode(&request).unwrap();
    assert_eq!(annotated.stream, Some(true));
    let Some(ApiSpecificRequest::OpenAIChat {
        seed,
        response_format,
        ..
    }) = annotated.api_specific
    else {
        panic!("expected Chat-specific request controls");
    };
    assert_eq!(seed, Some(42));
    assert_eq!(response_format, Some(json!({"type": "json_object"})));
}

#[test]
fn test_decode_request_openai_chat_typed_controls() {
    let codec = OpenAIChatCodec;
    let request = make_request(json!({
        "messages": [{"role": "user", "content": "Hi"}],
        "model": "gpt-4o",
        "store": true,
        "user": "u1",
        "metadata": {"k":"v"},
        "service_tier": "default",
        "parallel_tool_calls": true,
        "top_logprobs": 2,
        "stream": true
    }));
    let annotated = codec.decode(&request).unwrap();
    assert_eq!(annotated.store, Some(true));
    assert_eq!(annotated.user.as_deref(), Some("u1"));
    assert_eq!(annotated.metadata, Some(json!({"k":"v"})));
    assert_eq!(annotated.service_tier.as_deref(), Some("default"));
    assert_eq!(annotated.parallel_tool_calls, Some(true));
    assert_eq!(annotated.top_logprobs, Some(2));
    assert_eq!(annotated.stream, Some(true));
}

#[test]
fn test_decode_request_no_messages_key() {
    let codec = OpenAIChatCodec;
    let request = make_request(json!({
        "model": "gpt-4o"
    }));
    let error = codec.decode(&request).unwrap_err();
    assert!(error.to_string().contains("missing messages"));
}

#[test]
fn test_decode_request_multimodal_image_url_parts() {
    let codec = OpenAIChatCodec;
    let request = make_request(json!({
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "describe this"},
                {"type": "image_url", "image_url": {"url": "https://example.com/cat.png", "detail": "high"}}
            ]
        }],
        "model": "gpt-4o"
    }));
    let annotated = codec.decode(&request).unwrap();
    match &annotated.messages[0] {
        Message::User { content, .. } => match content {
            MessageContent::Parts(parts) => {
                assert_eq!(
                    parts,
                    &vec![
                        ContentPart::Text {
                            text: "describe this".into(),
                            extra: serde_json::Map::new(),
                        },
                        ContentPart::ImageUrl {
                            image_url: OpenAiImageUrl {
                                url: "https://example.com/cat.png".into(),
                                detail: Some("high".into())
                            },
                            extra: serde_json::Map::new(),
                        }
                    ]
                );
            }
            _ => panic!("expected parts content"),
        },
        _ => panic!("expected user message"),
    }
}

// ===================================================================
// Request encode tests
// ===================================================================

#[test]
fn test_encode_round_trip_preserves_unmodeled_fields() {
    let codec = OpenAIChatCodec;
    let original = make_request(json!({
        "messages": [{"role": "user", "content": "Hello"}],
        "model": "gpt-4o",
        "stream": true,
        "seed": 42,
        "temperature": 0.7
    }));
    let annotated = codec.decode(&original).unwrap();
    let encoded = codec.encode(&annotated, &original).unwrap();
    let obj = encoded.content.as_object().unwrap();
    // Unmodeled fields preserved
    assert_eq!(obj.get("stream"), Some(&json!(true)));
    assert_eq!(obj.get("seed"), Some(&json!(42)));
    // Modeled fields present
    assert!(obj.contains_key("messages"));
    assert_eq!(obj.get("model"), Some(&json!("gpt-4o")));
}

#[test]
fn test_encode_with_modified_model() {
    let codec = OpenAIChatCodec;
    let original = make_request(json!({
        "messages": [{"role": "user", "content": "Hello"}],
        "model": "gpt-4o"
    }));
    let mut annotated = codec.decode(&original).unwrap();
    annotated.model = Some("gpt-4o-mini".into());
    let encoded = codec.encode(&annotated, &original).unwrap();
    let obj = encoded.content.as_object().unwrap();
    assert_eq!(obj.get("model"), Some(&json!("gpt-4o-mini")));
}

#[test]
fn test_encode_writes_openai_chat_typed_controls() {
    let codec = OpenAIChatCodec;
    let mut annotated = codec
        .decode(&make_request(json!({
            "messages": [{"role":"user","content":"hi"}],
            "model": "gpt-4o"
        })))
        .unwrap();
    annotated.store = Some(false);
    annotated.user = Some("u2".into());
    annotated.metadata = Some(json!({"m":1}));
    annotated.service_tier = Some("default".into());
    annotated.parallel_tool_calls = Some(false);
    annotated.top_logprobs = Some(1);
    annotated.stream = Some(true);
    let encoded = codec
        .encode(
            &annotated,
            &make_request(json!({"messages":[{"role":"user","content":"hi"}],"model":"gpt-4o"})),
        )
        .unwrap();
    let obj = encoded.content.as_object().unwrap();
    assert_eq!(obj.get("store"), Some(&json!(false)));
    assert_eq!(obj.get("user"), Some(&json!("u2")));
    assert_eq!(obj.get("metadata"), Some(&json!({"m":1})));
    assert_eq!(obj.get("service_tier"), Some(&json!("default")));
    assert_eq!(obj.get("parallel_tool_calls"), Some(&json!(false)));
    assert_eq!(obj.get("top_logprobs"), Some(&json!(1)));
    assert_eq!(obj.get("stream"), Some(&json!(true)));
}

#[test]
fn test_encode_chat_extra_overrides_typed_controls() {
    let codec = OpenAIChatCodec;
    let mut annotated = codec
        .decode(&make_request(json!({
            "messages": [{"role":"user","content":"hi"}],
            "model": "gpt-4o"
        })))
        .unwrap();
    annotated.store = Some(false);
    annotated.extra.insert("store".into(), json!(true));
    let encoded = codec
        .encode(
            &annotated,
            &make_request(json!({"messages":[{"role":"user","content":"hi"}],"model":"gpt-4o"})),
        )
        .unwrap();
    let obj = encoded.content.as_object().unwrap();
    assert_eq!(obj.get("store"), Some(&json!(true)));
}

#[test]
fn test_encode_request_multimodal_image_url_parts() {
    let codec = OpenAIChatCodec;
    let original = make_request(json!({
        "messages": [{"role":"user","content":"hi"}],
        "model": "gpt-4o"
    }));
    let mut annotated = codec.decode(&original).unwrap();
    annotated.messages = vec![Message::User {
        content: MessageContent::Parts(vec![
            ContentPart::Text {
                text: "describe this".into(),
                extra: serde_json::Map::new(),
            },
            ContentPart::ImageUrl {
                image_url: OpenAiImageUrl {
                    url: "https://example.com/cat.png".into(),
                    detail: Some("low".into()),
                },
                extra: serde_json::Map::new(),
            },
        ]),
        name: None,
    }];
    let encoded = codec.encode(&annotated, &original).unwrap();
    assert_eq!(
        encoded.content["messages"][0]["content"][1]["type"],
        json!("image_url")
    );
    assert_eq!(
        encoded.content["messages"][0]["content"][1]["image_url"]["url"],
        json!("https://example.com/cat.png")
    );
}

#[test]
fn test_encode_restores_max_completion_tokens_key() {
    let codec = OpenAIChatCodec;
    let original = make_request(json!({
        "messages": [{"role": "user", "content": "Hello"}],
        "model": "gpt-4o",
        "max_completion_tokens": 200
    }));
    let annotated = codec.decode(&original).unwrap();
    let encoded = codec.encode(&annotated, &original).unwrap();
    let obj = encoded.content.as_object().unwrap();
    // Should write back to max_completion_tokens, not max_tokens
    assert_eq!(obj.get("max_completion_tokens"), Some(&json!(200)));
    assert!(!obj.contains_key("max_tokens"));
}

#[test]
fn test_helper_and_error_paths_cover_remaining_chat_branches() {
    assert_eq!(
        parse_arguments("{not-json"),
        Json::String("{not-json".into())
    );
    assert_eq!(json_f64(f64::NAN), Json::Null);

    let codec = OpenAIChatCodec;

    match codec
        .decode(&make_request(json!("not-an-object")))
        .unwrap_err()
    {
        FlowError::InvalidArgument(message) => {
            assert!(message.contains("request content is not an object"))
        }
        other => panic!("unexpected decode error: {other}"),
    }

    match codec
        .decode(&make_request(json!({
            "messages": [],
            "tools": "bad-tools"
        })))
        .unwrap_err()
    {
        FlowError::InvalidArgument(message) => {
            assert!(message.contains("tools must be an array"))
        }
        other => panic!("unexpected tools decode error: {other}"),
    }

    let native_choice = codec
        .decode(&make_request(json!({
            "messages": [],
            "tool_choice": []
        })))
        .unwrap();
    assert!(matches!(
        native_choice.tool_choice,
        Some(ToolChoice::ProviderNative(_))
    ));

    let annotated = AnnotatedLlmRequest {
        instructions: None,
        api_specific: None,
        messages: vec![],
        model: Some("gpt-4.1-mini".into()),
        params: Some(GenerationParams {
            temperature: Some(0.2),
            max_tokens: Some(64),
            top_p: Some(0.9),
            stop: Some(vec!["END".into()]),
        }),
        tools: Some(vec![ToolDefinition::Function {
            function: super::super::request::FunctionDefinition {
                name: "lookup".into(),
                description: Some("Look up data".into()),
                parameters: Some(json!({"type": "object"})),
                strict: None,
                extra: serde_json::Map::new(),
            },
            extra: serde_json::Map::new(),
        }]),
        tool_choice: Some(ToolChoice::Required),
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
                "model": "gpt-4o"
            })),
        )
        .unwrap();
    let obj = encoded.content.as_object().unwrap();
    assert_eq!(obj.get("temperature"), Some(&json!(0.2)));
    assert_eq!(obj.get("top_p"), Some(&json!(0.9)));
    assert_eq!(obj.get("stop"), Some(&json!(["END"])));
    assert_eq!(obj.get("max_completion_tokens"), Some(&json!(64)));
    assert!(obj.get("tools").unwrap().is_array());
    assert_eq!(obj.get("tool_choice"), Some(&json!("required")));

    match codec.encode(&annotated, &make_request(json!("still-not-an-object"))) {
        Err(FlowError::InvalidArgument(message)) => {
            assert!(message.contains("not an object"));
        }
        other => panic!("unexpected encode result: {other:?}"),
    }
}

#[test]
fn chat_request_component_branch_matrix() {
    assert_chat_content_and_tool_call_branches();
    assert_chat_message_decode_branches();
    assert_chat_message_encoding_tool_and_choice_branches();
}

fn assert_chat_content_and_tool_call_branches() {
    assert!(decode_chat_content(&json!({})).is_err());
    for invalid in [
        json!(42),
        json!({"type": "text"}),
        json!({"type": "image_url"}),
        json!({"type": "image_url", "image_url": {"detail": "high"}}),
        json!({"type": "input_audio"}),
        json!({"type": "file"}),
        json!({"type": "refusal"}),
    ] {
        assert!(decode_chat_content_part(&invalid).is_err());
    }
    let parts = MessageContent::Parts(vec![
        ContentPart::Text {
            text: "hello".into(),
            extra: serde_json::Map::from_iter([("future".into(), json!(1))]),
        },
        ContentPart::ImageUrl {
            image_url: OpenAiImageUrl {
                url: "https://example.com/image.png".into(),
                detail: Some("high".into()),
            },
            extra: serde_json::Map::new(),
        },
        ContentPart::Audio {
            audio: json!({"data": "audio", "format": "wav"}),
            extra: serde_json::Map::new(),
        },
        ContentPart::File {
            file: json!({"file_id": "file_1"}),
            extra: serde_json::Map::new(),
        },
        ContentPart::Refusal {
            refusal: "no".into(),
            extra: serde_json::Map::new(),
        },
        ContentPart::ProviderNative {
            provider: "openai_chat".into(),
            kind: "future".into(),
            value: json!({"type": "future", "value": 1}),
        },
    ]);
    assert_eq!(
        encode_chat_content(&parts)
            .unwrap()
            .as_array()
            .unwrap()
            .len(),
        6
    );
    assert!(
        encode_chat_content(&MessageContent::Parts(vec![ContentPart::Image {
            image: json!({}),
            extra: serde_json::Map::new(),
        }]))
        .is_err()
    );

    for invalid in [
        json!(42),
        json!({"type": "function"}),
        json!({"id": "call", "type": "function", "function": {"name": "lookup", "arguments": "{}"}, "future": 1}),
        json!({"id": "call", "type": "function", "function": {"name": "lookup", "arguments": "{}", "future": 1}}),
        json!({"type": "function", "function": {"name": "lookup", "arguments": "{}"}}),
        json!({"id": "call", "type": "function", "function": {"arguments": "{}"}}),
        json!({"id": "call", "type": "function", "function": {"name": "lookup"}}),
    ] {
        let result = decode_chat_tool_call(&invalid);
        assert!(result.is_err() || result.unwrap().is_none());
    }
    assert!(
        decode_chat_tool_call(&json!({"type": "custom"}))
            .unwrap()
            .is_none()
    );
    assert!(
        decode_chat_tool_call(&json!({
            "id": "call",
            "type": "function",
            "function": {"name": "lookup", "arguments": "{}"}
        }))
        .unwrap()
        .is_some()
    );
}

fn assert_chat_message_decode_branches() {
    for invalid in [
        json!(42),
        json!({"content": "x"}),
        json!({"role": "user"}),
        json!({"role": "user", "content": "x", "name": 7}),
        json!({"role": "assistant", "tool_calls": 7}),
        json!({"role": "tool", "content": "x"}),
        json!({"role": "function", "content": null}),
    ] {
        assert!(decode_chat_message(&invalid).is_err());
    }
    for native in [
        json!({"role": "user", "content": "x", "future": 1}),
        json!({"role": "assistant", "content": null, "future": 1}),
        json!({"role": "assistant", "content": null, "tool_calls": [{"type": "custom"}]}),
        json!({"role": "future", "content": "x"}),
        json!({"role": "assistant", "content": null, "refusal": "no"}),
        json!({"role": "assistant", "content": "x", "annotations": [{"type": "url_citation"}]}),
    ] {
        assert!(matches!(
            decode_chat_message(&native).unwrap(),
            Message::ProviderNative { .. }
        ));
    }
    for portable in [
        json!({"role": "system", "content": "s", "name": null}),
        json!({"role": "developer", "content": "d", "name": "dev"}),
        json!({"role": "user", "content": "u"}),
        json!({"role": "assistant", "content": null, "tool_calls": null, "name": "bot"}),
        json!({"role": "tool", "content": "ok", "tool_call_id": "call"}),
        json!({"role": "function", "content": null, "name": "legacy"}),
        json!({
            "role": "assistant", "content": null, "refusal": null, "annotations": [],
            "audio": null, "function_call": null,
            "tool_calls": [{"id": "call", "type": "function",
                "function": {"name": "lookup", "arguments": "{}"}}]
        }),
    ] {
        assert!(!matches!(
            decode_chat_message(&portable).unwrap(),
            Message::ProviderNative { .. }
        ));
    }
}

fn assert_chat_message_encoding_tool_and_choice_branches() {
    let tool_call = ToolCall {
        id: "call".into(),
        call_type: "function".into(),
        function: FunctionCall {
            name: "lookup".into(),
            arguments: "{}".into(),
        },
    };
    let messages = vec![
        Message::System {
            content: MessageContent::Text("s".into()),
            name: Some("system".into()),
        },
        Message::Developer {
            content: MessageContent::Text("d".into()),
            name: None,
        },
        Message::User {
            content: MessageContent::Text("u".into()),
            name: None,
        },
        Message::Assistant {
            content: Some(MessageContent::Text("a".into())),
            tool_calls: Some(vec![tool_call]),
            name: Some("bot".into()),
        },
        Message::Tool {
            content: MessageContent::Text("ok".into()),
            tool_call_id: "call".into(),
        },
        Message::Function {
            content: None,
            name: "legacy".into(),
        },
        Message::ProviderNative {
            provider: "openai_chat".into(),
            kind: "future".into(),
            value: json!({"role": "future"}),
        },
    ];
    for message in &messages {
        assert!(encode_chat_message(message).is_ok());
    }
    assert!(
        encode_chat_message(&Message::ToolCallItem {
            id: None,
            call_id: "call".into(),
            name: "lookup".into(),
            arguments: json!({}),
            extra: serde_json::Map::new(),
        })
        .is_err()
    );

    for invalid in [
        json!(42),
        json!({"type": "function"}),
        json!({"type": "function", "function": {}}),
    ] {
        assert!(decode_chat_tool(&invalid).is_err());
    }
    assert!(matches!(
        decode_chat_tool(&json!({"type": "custom", "name": "grammar"})).unwrap(),
        ToolDefinition::ProviderNative { .. }
    ));
    let function_tool = ToolDefinition::Function {
        function: FunctionDefinition {
            name: "lookup".into(),
            description: Some("Lookup".into()),
            parameters: Some(json!({"type": "object"})),
            strict: Some(true),
            extra: serde_json::Map::from_iter([("future_function".into(), json!(1))]),
        },
        extra: serde_json::Map::from_iter([("future_wrapper".into(), json!(2))]),
    };
    assert_eq!(
        encode_chat_tool(&function_tool).unwrap()["function"]["strict"],
        json!(true)
    );
    let native_tool = ToolDefinition::ProviderNative {
        provider: "openai_chat".into(),
        kind: "custom".into(),
        value: json!({"type": "custom"}),
    };
    assert_eq!(
        encode_chat_tool(&native_tool).unwrap()["type"],
        json!("custom")
    );
    let mismatched_tool = ToolDefinition::ProviderNative {
        provider: "openai_responses".into(),
        kind: "custom".into(),
        value: json!({"type": "custom"}),
    };
    assert!(encode_chat_tool(&mismatched_tool).is_err());

    let specific = ToolChoice::Specific(ToolChoiceFunction {
        choice_type: "function".into(),
        function: ToolChoiceFunctionName {
            name: "lookup".into(),
        },
    });
    assert_eq!(
        encode_chat_tool_choice(&ToolChoice::None).unwrap(),
        json!("none")
    );
    assert_eq!(
        encode_chat_tool_choice(&specific).unwrap()["type"],
        json!("function")
    );
    let native_choice = ToolChoice::ProviderNative(ProviderNativeComponent {
        provider: "openai_chat".into(),
        kind: "tool_choice".into(),
        value: json!({"type": "custom"}),
    });
    assert_eq!(
        encode_chat_tool_choice(&native_choice).unwrap()["type"],
        json!("custom")
    );
    let mismatched_choice = ToolChoice::ProviderNative(ProviderNativeComponent {
        provider: "anthropic_messages".into(),
        kind: "tool_choice".into(),
        value: json!({"type": "tool"}),
    });
    assert!(encode_chat_tool_choice(&mismatched_choice).is_err());
}
// ===================================================================
// stream_options identity tests
// ===================================================================

/// Request codecs do not enrich streaming requests as a side effect.
#[test]
fn test_encode_does_not_inject_stream_options_on_streaming_request() {
    let codec = OpenAIChatCodec;
    let original = make_request(json!({
        "messages": [],
        "model": "gpt-4o",
        "stream": true
    }));
    let annotated = codec.decode(&original).unwrap();
    let encoded = codec.encode(&annotated, &original).unwrap();
    assert_eq!(encoded, original);
    assert!(encoded.content.get("stream_options").is_none());
}

/// Caller-supplied `stream_options` must be preserved verbatim. This matters
/// for callers that deliberately opt out of usage reporting or pass other
/// options (e.g., `include_usage: false`, future fields).
#[test]
fn test_encode_preserves_caller_stream_options() {
    let codec = OpenAIChatCodec;
    let original = make_request(json!({
        "messages": [],
        "model": "gpt-4o",
        "stream": true,
        "stream_options": { "include_usage": false }
    }));
    let annotated = codec.decode(&original).unwrap();
    let encoded = codec.encode(&annotated, &original).unwrap();
    assert_eq!(encoded, original);
}

/// Per the OpenAI Chat Completions spec, `stream_options` is only valid on
/// streaming requests (`stream: true`). The encoder must not inject it
/// when `stream` is false or absent, even though usage telemetry would
/// otherwise be desirable.
#[test]
fn test_encode_does_not_inject_stream_options_on_non_streaming() {
    let codec = OpenAIChatCodec;
    for content in [
        json!({"messages": [], "model": "gpt-4o"}),
        json!({"messages": [], "model": "gpt-4o", "stream": false}),
    ] {
        let original = make_request(content);
        let annotated = codec.decode(&original).unwrap();
        let encoded = codec.encode(&annotated, &original).unwrap();
        assert_eq!(encoded, original);
        assert!(encoded.content.get("stream_options").is_none());
    }
}

#[test]
fn native_chat_assistant_preserves_empty_refusal_without_content() {
    use nemo_relay_types::codec::content::ContentField;

    let decoded = OpenAIChatCodec
        .decode(&make_request(json!({
            "messages": [{"role":"assistant", "content":null, "refusal":""}]
        })))
        .unwrap();
    let empty = decoded.last_message().unwrap();
    assert_eq!(empty.text().as_deref(), Some(""));
    assert_eq!(empty.parts().count(), 1);
    assert_eq!(
        empty.parts().next().unwrap().location.field,
        ContentField::NativeRefusal
    );
}

#[test]
fn native_chat_assistant_preserves_refusal_and_tool_call_locations() {
    use nemo_relay_types::codec::content::{
        ContentField, ContentRoot, SnapshotKind, SnapshotPayload,
    };

    let args = r#"{ "x" : 1 }"#;
    let request = make_request(json!({"messages": [
        {"role":"assistant", "content":"partial", "refusal":"declined", "extension":true,
         "tool_calls":[{"type":"future", "text":"diagnostic"}, {
             "type":"function", "id":"c", "function":{"name":"lookup", "arguments":args}
         }]}
    ]}));
    let codec = OpenAIChatCodec;
    let decoded = codec.decode(&request).unwrap();
    let view = decoded.last_message().unwrap();
    assert_eq!(view.text().as_deref(), Some("partial\ndeclined"));
    let snapshot = view.snapshot();
    assert_eq!(snapshot.text_parts, ["partial", "declined"]);
    let [content, refusal, extension, call] = snapshot.parts.as_slice() else {
        panic!("expected content, refusal, and both tool-call slots")
    };
    assert_eq!(content.location.field, ContentField::NativeContent);
    assert_eq!(refusal.location.field, ContentField::NativeRefusal);
    assert_eq!(refusal.location.index, None);
    assert!(matches!(&refusal.kind, SnapshotKind::Refusal(s) if s == "declined"));
    assert!(matches!(
        &extension.kind,
        SnapshotKind::ProviderNative { .. }
    ));
    assert_eq!(call.location.root, ContentRoot::RequestMessage(0));
    assert_eq!(call.location.field, ContentField::NativeToolCalls);
    assert_eq!(call.location.index, Some(1));
    let SnapshotKind::ToolCall(tool) = &call.kind else {
        panic!("expected a function call")
    };
    assert_eq!(tool.id.as_deref(), Some("c"));
    assert_eq!(tool.name, "lookup");
    assert_eq!(tool.arguments, SnapshotPayload::String(args.to_owned()));
    assert_eq!(codec.encode(&decoded, &request).unwrap(), request);
}

#[test]
fn request_schema_fixture_round_trips_and_preserves_adjacent_native_messages() {
    let codec = OpenAIChatCodec;
    let original = make_request(json!({
        "model": "gpt-4.1",
        "messages": [
            {"role": "developer", "content": "Be exact.", "name": "policy"},
            {"role": "user", "content": [
                {"type": "text", "text": "Describe this", "future_part": 1},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png", "detail": "high"}},
                {"type": "input_audio", "input_audio": {"data": "AAAA", "format": "wav"}},
                {"type": "file", "file": {"file_id": "file_1"}}
            ]},
            {"role": "assistant", "content": null, "refusal": null, "audio": {"id": "audio_1"}, "tool_calls": [{
                "id": "call_1", "type": "function", "function": {"name": "lookup", "arguments": "{ \"q\" : \"x\" }"}
            }]},
            {"role": "tool", "tool_call_id": "call_1", "content": "result"},
            {"role": "function", "name": "legacy", "content": null}
        ],
        "audio": {"format": "wav", "voice": "alloy"},
        "frequency_penalty": 0.1,
        "function_call": "auto",
        "functions": [{"name": "legacy", "parameters": {"type": "object"}}],
        "logit_bias": {"42": 1},
        "logprobs": true,
        "max_completion_tokens": 128,
        "metadata": {"tenant": "a"},
        "modalities": ["text", "audio"],
        "moderation": {"mode": "auto"},
        "n": 1,
        "parallel_tool_calls": true,
        "prediction": {"type": "content", "content": "prefix"},
        "presence_penalty": 0.2,
        "prompt_cache_key": "cache-key",
        "prompt_cache_options": {"scope": "request"},
        "prompt_cache_retention": "24h",
        "reasoning_effort": "medium",
        "response_format": {"type": "json_object"},
        "safety_identifier": "safe-user",
        "seed": 7,
        "service_tier": "auto",
        "stop": "END",
        "store": true,
        "stream": true,
        "stream_options": {"include_usage": false},
        "temperature": 0.3,
        "tool_choice": {"type": "function", "function": {"name": "lookup"}},
        "tools": [
            {"type": "function", "function": {"name": "lookup", "description": "Lookup", "parameters": {"type": "object"}, "strict": true}},
            {"type": "custom", "custom": {"name": "grammar", "format": {"type": "grammar", "grammar": "start: WORD"}}}
        ],
        "top_logprobs": 3,
        "top_p": 0.8,
        "user": "user_1",
        "verbosity": "low",
        "web_search_options": {"search_context_size": "low"},
        "future_field": null
    }));

    let mut annotated = codec.decode(&original).unwrap();
    assert_eq!(codec.encode(&annotated, &original).unwrap(), original);

    let Message::User {
        content: MessageContent::Parts(parts),
        ..
    } = &mut annotated.messages[1]
    else {
        panic!("expected portable user message parts");
    };
    let ContentPart::Text { text, extra } = &mut parts[0] else {
        panic!("expected portable text part");
    };
    *text = "Summarize this".into();
    assert_eq!(extra.get("future_part"), Some(&json!(1)));

    let encoded = codec.encode(&annotated, &original).unwrap();
    let mut expected = original.clone();
    expected.content["messages"][1]["content"][0]["text"] = json!("Summarize this");
    assert_eq!(encoded, expected);
}

#[test]
fn chat_tool_edits_preserve_nested_unknown_fields_and_explicit_nulls() {
    let codec = OpenAIChatCodec;
    let original = make_request(json!({
        "model": "gpt-4.1",
        "messages": [{"role": "user", "content": "hello"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup_before",
                "description": null,
                "parameters": {"type": "object"},
                "strict": null,
                "future_function": {"mode": "keep"}
            },
            "future_wrapper": null
        }],
        "tool_choice": {
            "type": "function",
            "function": {"name": "lookup_before", "future_nested": null},
            "future_choice": {"mode": "keep"}
        }
    }));
    let mut annotated = codec.decode(&original).unwrap();
    let ToolDefinition::Function { function, .. } = &mut annotated.tools.as_mut().unwrap()[0]
    else {
        panic!("expected portable function tool");
    };
    function.name = "lookup_after".into();
    let Some(ToolChoice::Specific(choice)) = &mut annotated.tool_choice else {
        panic!("expected specific tool choice");
    };
    choice.function.name = "lookup_after".into();

    let encoded = codec.encode(&annotated, &original).unwrap();
    let mut expected = original;
    expected.content["tools"][0]["function"]["name"] = json!("lookup_after");
    expected.content["tool_choice"]["function"]["name"] = json!("lookup_after");
    assert_eq!(encoded, expected);
}

#[test]
fn chat_reordered_content_parts_keep_nested_provider_fields_with_their_items() {
    let codec = OpenAIChatCodec;
    let original = make_request(json!({
        "model": "gpt-4.1",
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "a", "vendor_marker": "A"}
                },
                {
                    "type": "image_url",
                    "image_url": {"url": "b", "vendor_marker": "B"}
                }
            ]
        }]
    }));
    let mut annotated = codec.decode(&original).unwrap();
    let Message::User {
        content: MessageContent::Parts(parts),
        ..
    } = &mut annotated.messages[0]
    else {
        panic!("expected portable user content parts");
    };
    parts.swap(0, 1);

    let encoded = codec.encode(&annotated, &original).unwrap();
    assert_eq!(
        encoded.content["messages"][0]["content"],
        json!([
            {
                "type": "image_url",
                "image_url": {"url": "b", "vendor_marker": "B"}
            },
            {
                "type": "image_url",
                "image_url": {"url": "a", "vendor_marker": "A"}
            }
        ])
    );
}

#[test]
fn chat_reordered_and_edited_content_parts_are_replaced_without_provenance() {
    let codec = OpenAIChatCodec;
    let original = make_request(json!({
        "model": "gpt-4.1",
        "messages": [{
            "role": "user",
            "content": [
                {
                    "type": "image_url",
                    "image_url": {"url": "a", "vendor_marker": "A"}
                },
                {
                    "type": "image_url",
                    "image_url": {"url": "b", "vendor_marker": "B"}
                }
            ]
        }]
    }));
    let mut annotated = codec.decode(&original).unwrap();
    let Message::User {
        content: MessageContent::Parts(parts),
        ..
    } = &mut annotated.messages[0]
    else {
        panic!("expected portable user content parts");
    };
    parts.swap(0, 1);
    for (part, url) in parts.iter_mut().zip(["b-edited", "a-edited"]) {
        let ContentPart::ImageUrl { image_url, .. } = part else {
            panic!("expected image URL part");
        };
        image_url.url = url.into();
    }

    let encoded = codec.encode(&annotated, &original).unwrap();
    assert_eq!(
        encoded.content["messages"][0]["content"],
        json!([
            {"type": "image_url", "image_url": {"url": "b-edited"}},
            {"type": "image_url", "image_url": {"url": "a-edited"}}
        ])
    );
}

#[test]
fn native_chat_tool_choices_round_trip_without_fallback_loss() {
    let codec = OpenAIChatCodec;
    for tool_choice in [
        json!({"type": "custom", "custom": {"name": "grammar"}}),
        json!({"type": "future_tool", "name": "next"}),
    ] {
        let original = make_request(json!({
            "model": "gpt-4.1",
            "messages": [],
            "tool_choice": tool_choice
        }));
        let annotated = codec.decode(&original).unwrap();
        assert!(matches!(
            annotated.tool_choice,
            Some(ToolChoice::ProviderNative(_))
        ));
        assert_eq!(codec.encode(&annotated, &original).unwrap(), original);
    }
}

#[test]
fn request_schema_rejects_malformed_known_chat_components() {
    let codec = OpenAIChatCodec;
    for message in [
        json!({"role": "function", "name": "legacy", "content": 7}),
        json!({
            "role": "assistant",
            "content": null,
            "tool_calls": [{
                "id": "call_1",
                "type": "function",
                "function": {"name": "lookup"}
            }]
        }),
    ] {
        let error = codec
            .decode(&make_request(
                json!({"model": "gpt-4.1", "messages": [message]}),
            ))
            .unwrap_err();
        assert!(error.to_string().contains("OpenAI Chat"));
    }

    for (field, malformed) in [
        ("frequency_penalty", json!("high")),
        ("parallel_tool_calls", json!("yes")),
        ("top_logprobs", json!(-1)),
        ("prompt_cache_key", json!(7)),
        ("seed", json!(1.5)),
        ("metadata", json!("tenant")),
        ("audio", json!("wav")),
        ("logit_bias", json!("42")),
        ("moderation", json!("auto")),
        ("prediction", json!("content")),
        ("prompt_cache_options", json!("request")),
        ("response_format", json!("json_object")),
        ("stream_options", json!("include_usage")),
        ("web_search_options", json!("low")),
    ] {
        let mut content = json!({"model": "gpt-4.1", "messages": []});
        content[field] = malformed;
        let error = codec.decode(&make_request(content)).unwrap_err();
        assert!(
            error.to_string().contains(field),
            "unexpected error: {error}"
        );
    }

    let error = codec
        .decode(&make_request(json!({
            "model": "gpt-4.1",
            "messages": [],
            "tools": [{
                "type": "function",
                "function": {"name": "lookup", "strict": "yes"}
            }]
        })))
        .unwrap_err();
    assert!(error.to_string().contains("strict"));
}

// ===================================================================
// Streaming codec tests
// ===================================================================

use nemo_relay_types::codec::streaming::StreamingCodec;

#[test]
fn openai_chat_streaming_metadata_matches_buffered_decoding() {
    let first_token = json!({"token": "Hello", "logprob": -0.1, "bytes": [72], "top_logprobs": []});
    let second_token = json!({"token": "!", "logprob": -0.2, "bytes": [33], "top_logprobs": []});
    let refusal_token = json!({"token": "No", "logprob": -0.3, "top_logprobs": []});
    for borrowed in [false, true] {
        let codec = OpenAIChatStreamingCodec::new();
        let mut owned = codec.collector();
        let mut by_ref = codec.borrowed_collector().unwrap();
        for chunk in [
            json!({"system_fingerprint": null, "service_tier": null, "choices": [
                {"index": 0, "delta": {"content": "Hello"}, "logprobs": {"content": [first_token], "refusal": null}},
                {"index": 1, "delta": {"refusal": "No"}, "logprobs": {"content": null, "refusal": [refusal_token]}}
            ]}),
            json!({"system_fingerprint": "fp_test", "service_tier": "default", "choices": [
                {"index": 0, "delta": {"content": "!"}, "logprobs": {"content": [second_token]}}
            ]}),
            json!({"system_fingerprint": null, "service_tier": null, "choices": [
                {"index": 1, "delta": {}, "logprobs": null, "finish_reason": "content_filter"},
                {"index": 0, "delta": {}, "logprobs": {"content": null, "refusal": null}, "finish_reason": "stop"}
            ]}),
        ] {
            if borrowed {
                by_ref(&chunk).unwrap();
            } else {
                owned(chunk).unwrap();
            }
        }
        let aggregate = codec.finalizer()();
        assert_eq!(
            aggregate["choices"][1]["logprobs"]["refusal"],
            json!([refusal_token])
        );
        let buffered = json!({
            "system_fingerprint": "fp_test", "service_tier": "default",
            "choices": [{"message": {"content": "Hello!"}, "finish_reason": "stop",
                "logprobs": {"content": [first_token, second_token], "refusal": null}}]
        });
        assert_eq!(
            serde_json::to_value(OpenAIChatCodec.decode_response(&aggregate).unwrap()).unwrap(),
            serde_json::to_value(OpenAIChatCodec.decode_response(&buffered).unwrap()).unwrap()
        );
    }
}

#[test]
fn openai_chat_streaming_omits_unreported_metadata() {
    let codec = OpenAIChatStreamingCodec::new();
    codec.collector()(
        json!({"choices": [{"index": 0, "delta": {"content": "hi"}, "logprobs": null}]}),
    )
    .unwrap();
    let aggregate = codec.finalizer()();
    assert!(aggregate.get("system_fingerprint").is_none());
    assert!(aggregate.get("service_tier").is_none());
    assert!(aggregate["choices"][0].get("logprobs").is_none());
}

#[test]
fn openai_chat_streaming_codec_assembles_text_response() {
    let codec = OpenAIChatStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    // First chunk: top-level fields + role-only delta.
    collector(json!({
        "id": "chatcmpl-1",
        "object": "chat.completion.chunk",
        "created": 1_700_000_000,
        "model": "gpt-4o",
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
    }))
    .unwrap();
    // Content deltas.
    for part in &["Hello, ", "world", "."] {
        collector(json!({
            "id": "chatcmpl-1", "object": "chat.completion.chunk",
            "choices": [{"index": 0, "delta": {"content": part}, "finish_reason": null}]
        }))
        .unwrap();
    }
    // Final chunk with finish_reason and usage (when stream_options.include_usage was set).
    collector(json!({
        "id": "chatcmpl-1", "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}
    }))
    .unwrap();

    let assembled = finalizer();
    // Verify the assembled object is wire-compatible with non-streaming Chat Completions and
    // round-trips through the existing decoder.
    assert_eq!(assembled["object"], json!("chat.completion"));
    let annotated = OpenAIChatCodec
        .decode_response(&assembled)
        .expect("assembled response should decode");
    assert_eq!(annotated.id.as_deref(), Some("chatcmpl-1"));
    assert_eq!(annotated.model.as_deref(), Some("gpt-4o"));
    assert_eq!(annotated.finish_reason, Some(FinishReason::Complete));
    assert_eq!(
        annotated.message,
        Some(MessageContent::Text("Hello, world.".to_string()))
    );
    let usage = annotated.usage.as_ref().unwrap();
    assert_eq!(usage.prompt_tokens, Some(10));
    assert_eq!(usage.completion_tokens, Some(4));
    assert_eq!(usage.total_tokens, Some(14));
}

#[test]
fn openai_chat_streaming_codec_skips_empty_metadata_from_azure_filter_chunk() {
    // Azure OpenAI sends a prompt-filter chunk first, with empty metadata and no choices.
    // The real id, model and created arrive on the next chunk.
    let codec = OpenAIChatStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    collector(json!({
        "choices": [],
        "created": 0,
        "id": "",
        "model": "",
        "object": "",
        "prompt_filter_results": [{"prompt_index": 0, "content_filter_results": {}}]
    }))
    .unwrap();
    collector(json!({
        "id": "chatcmpl-azure",
        "object": "chat.completion.chunk",
        "created": 1_730_000_000,
        "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": {"role": "assistant", "content": "hi"}, "finish_reason": null}]
    }))
    .unwrap();
    collector(json!({
        "id": "chatcmpl-azure", "object": "chat.completion.chunk",
        "created": 1_730_000_000, "model": "gpt-4o-mini",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]
    }))
    .unwrap();

    let assembled = finalizer();
    assert_eq!(assembled["id"], json!("chatcmpl-azure"));
    assert_eq!(assembled["object"], json!("chat.completion"));
    assert_eq!(assembled["created"], json!(1_730_000_000));
    assert_eq!(assembled["model"], json!("gpt-4o-mini"));
    let annotated = OpenAIChatCodec
        .decode_response(&assembled)
        .expect("assembled response should decode");
    assert_eq!(annotated.model.as_deref(), Some("gpt-4o-mini"));
    assert_eq!(
        annotated.message,
        Some(MessageContent::Text("hi".to_string()))
    );
}

#[test]
fn openai_chat_streaming_codec_assembles_tool_call_arguments_from_fragments() {
    let codec = OpenAIChatStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    // Initial chunk: role + tool_call header (id, type, function.name).
    collector(json!({
        "id": "chatcmpl-tc", "object": "chat.completion.chunk", "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "delta": {
                "role": "assistant",
                "tool_calls": [{
                    "index": 0,
                    "id": "call_a",
                    "type": "function",
                    "function": {"name": "lookup", "arguments": ""}
                }]
            },
            "finish_reason": null
        }]
    }))
    .unwrap();
    // Argument fragments arrive over multiple chunks.
    for fragment in &["{\"q", "uery\":", " \"weath", "er\"}"] {
        collector(json!({
            "id": "chatcmpl-tc", "object": "chat.completion.chunk",
            "choices": [{
                "index": 0,
                "delta": {"tool_calls": [{
                    "index": 0,
                    "function": {"arguments": fragment}
                }]},
                "finish_reason": null
            }]
        }))
        .unwrap();
    }
    collector(json!({
        "id": "chatcmpl-tc", "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]
    }))
    .unwrap();

    let assembled = finalizer();
    let annotated = OpenAIChatCodec
        .decode_response(&assembled)
        .expect("assembled response should decode");
    assert_eq!(annotated.finish_reason, Some(FinishReason::ToolUse));
    let tool_calls = annotated.tool_calls.expect("tool_calls present");
    assert_eq!(tool_calls.len(), 1);
    assert_eq!(tool_calls[0].id, "call_a");
    assert_eq!(tool_calls[0].name, "lookup");
    assert_eq!(tool_calls[0].arguments, json!({"query": "weather"}));
}

#[test]
fn openai_chat_streaming_preserves_unindexed_custom_calls() {
    let codec = OpenAIChatStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();
    let calls = json!([
        {"id": "call_a", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
        {"id": "call_custom", "type": "custom", "custom": {"name": "code_exec", "input": "print('hello')"}}
    ]);
    collector(json!({
        "choices": [{
            "index": 0,
            "delta": {"role": "assistant", "tool_calls": calls},
            "finish_reason": "tool_calls"
        }]
    }))
    .unwrap();
    assert_eq!(finalizer()["choices"][0]["message"]["tool_calls"], calls);
}

#[test]
fn openai_chat_streaming_assembles_interleaved_custom_and_function_fragments() {
    let codec = OpenAIChatStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();
    for calls in [
        json!([
            {"index": 0, "id": "c", "type": "custom", "custom": {"name": "run", "input": "  {"}},
            {"index": 1, "id": "f", "type": "function", "function": {"name": "lookup", "arguments": "{"}},
            {"index": 2, "id": "d", "custom": {"name": "echo", "input": ""}}
        ]),
        json!([
            {"index": 1, "function": {"arguments": "}"}},
            {"index": 0, "id": "", "custom": {"name": "", "input": "}\n"}},
            {"index": 2, "custom": {"input": "hello"}}
        ]),
    ] {
        collector(json!({"choices": [{"index": 0, "delta": {"tool_calls": calls}}]})).unwrap();
    }
    assert_eq!(
        finalizer()["choices"][0]["message"]["tool_calls"],
        json!([
            {"id": "c", "type": "custom", "custom": {"name": "run", "input": "  {}\n"}},
            {"id": "f", "type": "function", "function": {"name": "lookup", "arguments": "{}"}},
            {"id": "d", "type": "custom", "custom": {"name": "echo", "input": "hello"}}
        ])
    );
}

#[test]
fn openai_chat_streaming_codec_keeps_parallel_tool_calls_without_index() {
    // Gemini's OpenAI-compatible endpoint streams each tool call whole and omits `index`.
    let codec = OpenAIChatStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    for (name, arguments) in [
        ("get_weather", r#"{"city":"Paris"}"#),
        ("get_time", r#"{"tz":"CET"}"#),
    ] {
        collector(json!({
            "id": "chatcmpl-g", "object": "chat.completion.chunk", "created": 1, "model": "gemini-2.5-flash",
            "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [{
                "id": "", "type": "function", "function": {"name": name, "arguments": arguments}
            }]}, "finish_reason": null}]
        }))
        .unwrap();
    }
    collector(json!({
        "id": "chatcmpl-g", "object": "chat.completion.chunk", "created": 1, "model": "gemini-2.5-flash",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]
    }))
    .unwrap();

    let assembled = finalizer();
    let calls = assembled["choices"][0]["message"]["tool_calls"]
        .as_array()
        .expect("tool calls");
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    assert_eq!(calls[0]["function"]["arguments"], r#"{"city":"Paris"}"#);
    assert_eq!(calls[1]["function"]["name"], "get_time");
    assert_eq!(calls[1]["function"]["arguments"], r#"{"tz":"CET"}"#);
}

#[test]
fn openai_chat_streaming_codec_emits_null_content_when_only_tool_calls_streamed() {
    // OpenAI's non-streaming wire format uses `content: null` when the assistant only emitted
    // tool calls. The streaming codec must preserve that distinction so downstream consumers
    // (or anyone manually inspecting the assembled JSON) match what a non-streaming response
    // would have shown.
    let codec = OpenAIChatStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    collector(json!({
        "id": "chatcmpl-nc", "object": "chat.completion.chunk", "model": "gpt-4o",
        "choices": [{
            "index": 0,
            "delta": {
                "role": "assistant",
                "tool_calls": [{
                    "index": 0, "id": "call_x", "type": "function",
                    "function": {"name": "go", "arguments": "{}"}
                }]
            },
            "finish_reason": null
        }]
    }))
    .unwrap();
    collector(json!({
        "id": "chatcmpl-nc", "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]
    }))
    .unwrap();

    let assembled = finalizer();
    let message = &assembled["choices"][0]["message"];
    assert_eq!(message["content"], json!(null));
    assert!(message["tool_calls"].is_array());
}

#[test]
fn openai_chat_streaming_codec_handles_multiple_choices() {
    // OpenAI Chat Completions supports `n > 1` requesting multiple completions; each gets its
    // own choice index. Streaming codec must keep them separate.
    let codec = OpenAIChatStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    collector(json!({
        "id": "chatcmpl-multi", "object": "chat.completion.chunk", "model": "gpt-4o",
        "choices": [
            {"index": 0, "delta": {"role": "assistant"}, "finish_reason": null},
            {"index": 1, "delta": {"role": "assistant"}, "finish_reason": null}
        ]
    }))
    .unwrap();
    collector(json!({
        "id": "chatcmpl-multi", "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {"content": "First"}, "finish_reason": null},
            {"index": 1, "delta": {"content": "Second"}, "finish_reason": null}
        ]
    }))
    .unwrap();
    collector(json!({
        "id": "chatcmpl-multi", "object": "chat.completion.chunk",
        "choices": [
            {"index": 0, "delta": {}, "finish_reason": "stop"},
            {"index": 1, "delta": {}, "finish_reason": "stop"}
        ]
    }))
    .unwrap();

    let assembled = finalizer();
    let choices = assembled["choices"].as_array().expect("choices array");
    assert_eq!(choices.len(), 2);
    assert_eq!(choices[0]["index"], json!(0));
    assert_eq!(choices[0]["message"]["content"], json!("First"));
    assert_eq!(choices[1]["index"], json!(1));
    assert_eq!(choices[1]["message"]["content"], json!("Second"));
}

#[test]
fn openai_chat_streaming_codec_assembles_reasoning_aliases() {
    for field in ["reasoning_content", "reasoning"] {
        let codec = OpenAIChatStreamingCodec::new();
        let mut collector = codec.collector();
        let finalizer = codec.finalizer();

        for (fragment, role) in [("Let me ", true), ("check.", false)] {
            let mut delta = json!({});
            if role {
                delta["role"] = json!("assistant");
            }
            delta[field] = json!(fragment);
            collector(json!({
                "id": "chatcmpl-r", "object": "chat.completion.chunk", "model": "deepseek",
                "choices": [{"index": 0, "delta": delta, "finish_reason": null}]
            }))
            .unwrap();
        }
        collector(json!({
            "id": "chatcmpl-r", "object": "chat.completion.chunk", "model": "deepseek",
            "choices": [{"index": 0, "delta": {"content": "Done."}, "finish_reason": null}]
        }))
        .unwrap();

        let assembled = finalizer();
        let mut expected = json!({"role": "assistant", "content": "Done."});
        expected[field] = json!("Let me check.");
        assert_eq!(
            assembled["choices"][0]["message"], expected,
            "field: {field}"
        );
    }
}

#[test]
fn openai_chat_streaming_codec_skips_null_usage_chunks() {
    // Some streams emit `usage: null` on every chunk and the real usage only on the final chunk.
    // Codec must not let intermediate nulls overwrite a captured usage object.
    let codec = OpenAIChatStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    collector(json!({
        "id": "chatcmpl-u", "object": "chat.completion.chunk", "model": "gpt-4o", "usage": null,
        "choices": [{"index": 0, "delta": {"role": "assistant"}, "finish_reason": null}]
    }))
    .unwrap();
    collector(json!({
        "id": "chatcmpl-u", "object": "chat.completion.chunk", "usage": null,
        "choices": [{"index": 0, "delta": {"content": "hi"}, "finish_reason": null}]
    }))
    .unwrap();
    collector(json!({
        "id": "chatcmpl-u", "object": "chat.completion.chunk",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2}
    }))
    .unwrap();

    let assembled = finalizer();
    assert_eq!(assembled["usage"]["prompt_tokens"], json!(1));
    assert_eq!(assembled["usage"]["total_tokens"], json!(2));
}

#[test]
fn openai_chat_helpers_cover_provider_edge_values() {
    let refusal = decode_chat_content_part(&json!({
        "type": "refusal",
        "refusal": "cannot comply",
        "provider_field": true
    }))
    .unwrap();
    assert!(matches!(
        refusal,
        ContentPart::Refusal { refusal, extra }
            if refusal == "cannot comply" && extra["provider_field"] == json!(true)
    ));

    assert!(decode_chat_message(&json!({"role": "tool"})).is_err());
    assert!(matches!(
        decode_chat_tool_choice(&json!("none")),
        ToolChoice::None
    ));
    assert!(matches!(
        decode_chat_tool_choice(&json!("required")),
        ToolChoice::Required
    ));
    assert_eq!(
        encode_chat_tool_choice(&ToolChoice::Auto).unwrap(),
        json!("auto")
    );

    let mut object = serde_json::Map::from_iter([("remove".into(), json!(true))]);
    set_or_remove_json(&mut object, "remove", None);
    assert!(!object.contains_key("remove"));
    set_or_remove_json(&mut object, "insert", Some(json!(42)));
    assert_eq!(object["insert"], json!(42));

    let codec = OpenAIChatCodec;
    for invalid_request in [
        json!({"messages": [], "stop": false}),
        json!({"messages": [], "functions": {}}),
        json!({"messages": [], "modalities": false}),
    ] {
        assert!(codec.decode(&make_request(invalid_request)).is_err());
    }
    assert!(OpenAIChatStreamingCodec::default().finalizer()().is_object());
}

#[test]
fn openai_chat_streaming_codec_keeps_sparse_choice_frames_replayable() {
    // A provider can terminate or truncate a stream after declaring a choice
    // index but before sending its delta. Response-cache must still be able to
    // assemble a safe buffered body instead of panicking or inventing content.
    let codec = OpenAIChatStreamingCodec::default();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    collector(json!({"choices": [{"index": 2}]})).unwrap();

    let assembled = finalizer();
    assert_eq!(
        assembled["choices"],
        json!([{
            "index": 2,
            "message": {"role": "assistant", "content": null},
            "finish_reason": null,
        }])
    );
}

#[test]
fn openai_chat_streaming_codec_keeps_tool_call_id_and_name_across_empty_continuations() {
    // Qwen-style streams repeat `id: ""` (and some proxies `name: ""` or `type: ""`) on argument-only chunks.
    let codec = OpenAIChatStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    collector(json!({
        "id": "chatcmpl-q", "object": "chat.completion.chunk", "created": 1, "model": "qwen-plus",
        "choices": [{"index": 0, "delta": {"role": "assistant", "tool_calls": [{
            "index": 0, "id": "call_q1", "type": "function",
            "function": {"name": "get_weather", "arguments": ""}
        }]}, "finish_reason": null}]
    }))
    .unwrap();
    for fragment in [r#"{"city":"#, r#""Paris"}"#] {
        collector(json!({
            "id": "chatcmpl-q", "object": "chat.completion.chunk", "created": 1, "model": "qwen-plus",
            "choices": [{"index": 0, "delta": {"tool_calls": [{
                "index": 0, "id": "", "type": "",
                "function": {"name": "", "arguments": fragment}
            }]}, "finish_reason": null}]
        }))
        .unwrap();
    }
    collector(json!({
        "id": "chatcmpl-q", "object": "chat.completion.chunk", "created": 1, "model": "qwen-plus",
        "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}]
    }))
    .unwrap();

    let assembled = finalizer();
    let calls = assembled["choices"][0]["message"]["tool_calls"]
        .as_array()
        .expect("tool calls");
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0]["id"], "call_q1");
    assert_eq!(calls[0]["type"], "function");
    assert_eq!(calls[0]["function"]["name"], "get_weather");
    assert_eq!(calls[0]["function"]["arguments"], r#"{"city":"Paris"}"#);
}

#[test]
fn test_decode_sdk_echoed_assistant_message_keeps_tool_calls() {
    // OpenAI SDKs serialize an appended `completion.choices[0].message` with its
    // empty response fields, so history assistant turns carry these keys.
    let message = decode_chat_message(&json!({
        "role": "assistant",
        "content": null,
        "refusal": null,
        "annotations": [],
        "tool_calls": [{
            "id": "call_1",
            "type": "function",
            "function": {"name": "lookup", "arguments": "{\"q\":\"x\"}"}
        }]
    }))
    .unwrap();
    let Message::Assistant {
        tool_calls: Some(calls),
        ..
    } = message
    else {
        panic!("expected a portable assistant message, got {message:?}");
    };
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0].id, "call_1");
    assert_eq!(calls[0].function.name, "lookup");
}
