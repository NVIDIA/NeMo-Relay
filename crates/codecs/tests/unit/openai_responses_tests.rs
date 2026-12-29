// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for openai responses in the NeMo Relay core crate.

use super::*;
use serde_json::json;

use super::super::request::{
    ContentPart, FunctionDefinition, Message, MessageContent, OpenAiImageUrl,
    ProviderNativeComponent, ToolChoiceFunction, ToolChoiceFunctionName,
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

/// Full Responses API response with message, function_call, reasoning, and usage.
fn full_responses_response() -> Json {
    json!({
        "id": "resp_abc123",
        "object": "response",
        "created_at": 1746989954.0,
        "model": "gpt-4o-2024-08-06",
        "status": "completed",
        "output": [
            {
                "id": "rs_abc123",
                "type": "reasoning",
                "summary": [],
                "status": null,
                "encrypted_content": "gAAAAABo..."
            },
            {
                "id": "msg_abc123",
                "type": "message",
                "role": "assistant",
                "status": "completed",
                "content": [
                    {
                        "type": "output_text",
                        "text": "Hello!",
                        "annotations": []
                    }
                ]
            },
            {
                "type": "function_call",
                "id": "fc_abc123",
                "name": "get_weather",
                "call_id": "call_abc123",
                "arguments": "{\"city\":\"NYC\"}",
                "status": "completed"
            }
        ],
        "usage": {
            "input_tokens": 75,
            "output_tokens": 1186,
            "total_tokens": 1261,
            "input_tokens_details": { "cached_tokens": 10 },
            "output_tokens_details": { "reasoning_tokens": 1024 }
        }
    })
}

// ===================================================================
// Response decode tests
// ===================================================================

#[test]
fn test_decode_full_response() {
    let codec = OpenAIResponsesCodec;
    let resp = codec.decode_response(&full_responses_response()).unwrap();

    assert_eq!(resp.id, Some("resp_abc123".into()));
    assert_eq!(resp.model, Some("gpt-4o-2024-08-06".into()));

    // Text from output_text items
    assert_eq!(resp.message, Some(MessageContent::Text("Hello!".into())));

    // Tool calls from function_call items
    let tool_calls = resp.tool_calls.unwrap();
    assert_eq!(tool_calls.len(), 1);
    assert_eq!(tool_calls[0].id, "call_abc123"); // call_id, NOT id
    assert_eq!(tool_calls[0].name, "get_weather");
    assert_eq!(tool_calls[0].arguments, json!({"city": "NYC"}));

    // Finish reason from status
    assert_eq!(resp.finish_reason, Some(FinishReason::Complete));

    // Usage mapping
    let usage = resp.usage.unwrap();
    assert_eq!(usage.prompt_tokens, Some(75)); // input_tokens -> prompt_tokens
    assert_eq!(usage.completion_tokens, Some(1186)); // output_tokens -> completion_tokens
    assert_eq!(usage.total_tokens, Some(1261));
    assert_eq!(usage.cache_read_tokens, Some(10));
    assert_eq!(usage.cache_write_tokens, None);

    assert_full_response_api_specific(resp.api_specific.unwrap());
}

fn assert_full_response_api_specific(api_specific: ApiSpecificResponse) {
    match api_specific {
        ApiSpecificResponse::OpenAIResponses {
            output_items,
            status,
            incomplete_details,
            previous_response_id,
            store,
            service_tier,
            truncation,
            reasoning,
            input_tokens_details,
            output_tokens_details,
        } => {
            assert_eq!(status, Some("completed".into()));
            assert!(output_items.is_some());
            assert_eq!(output_items.unwrap().len(), 3);
            assert!(incomplete_details.is_none());
            assert_eq!(previous_response_id, None);
            assert_eq!(store, None);
            assert_eq!(service_tier, None);
            assert_eq!(truncation, None);
            assert_eq!(reasoning, None);
            assert_eq!(input_tokens_details, Some(json!({"cached_tokens": 10})));
            assert_eq!(
                output_tokens_details,
                Some(json!({"reasoning_tokens": 1024}))
            );
        }
        other => panic!("Expected OpenAIResponses, got {other:?}"),
    }
}

#[test]
fn test_decode_response_openai_responses_api_specific_top_level_fields() {
    let codec = OpenAIResponsesCodec;
    let response = json!({
        "id": "resp_abc123",
        "status": "completed",
        "output": [],
        "previous_response_id": "resp_prev_1",
        "store": true,
        "service_tier": "default",
        "truncation": "auto",
        "reasoning": {"effort": "high"}
    });
    let resp = codec.decode_response(&response).unwrap();
    match resp.api_specific.unwrap() {
        ApiSpecificResponse::OpenAIResponses {
            previous_response_id,
            store,
            service_tier,
            truncation,
            reasoning,
            ..
        } => {
            assert_eq!(previous_response_id.as_deref(), Some("resp_prev_1"));
            assert_eq!(store, Some(true));
            assert_eq!(service_tier.as_deref(), Some("default"));
            assert_eq!(truncation, Some(json!("auto")));
            assert_eq!(reasoning, Some(json!({"effort":"high"})));
        }
        other => panic!("Expected OpenAIResponses, got {other:?}"),
    }
}

#[test]
fn test_decode_response_status_completed() {
    let codec = OpenAIResponsesCodec;
    let response = json!({
        "status": "completed",
        "output": []
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(resp.finish_reason, Some(FinishReason::Complete));
}

#[test]
fn test_decode_response_status_incomplete_max_output_tokens() {
    let codec = OpenAIResponsesCodec;
    let response = json!({
        "status": "incomplete",
        "output": [],
        "incomplete_details": { "reason": "max_output_tokens" }
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(resp.finish_reason, Some(FinishReason::Length));
}

#[test]
fn test_decode_response_status_incomplete_content_filter() {
    let codec = OpenAIResponsesCodec;
    let response = json!({
        "status": "incomplete",
        "output": [],
        "incomplete_details": { "reason": "content_filter" }
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(resp.finish_reason, Some(FinishReason::ContentFilter));
}

#[test]
fn test_decode_response_status_failed() {
    let codec = OpenAIResponsesCodec;
    let response = json!({
        "status": "failed",
        "output": []
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(
        resp.finish_reason,
        Some(FinishReason::Unknown("failed".into()))
    );
}

#[test]
fn test_decode_response_status_incomplete_no_details() {
    let codec = OpenAIResponsesCodec;
    let response = json!({
        "status": "incomplete",
        "output": []
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(
        resp.finish_reason,
        Some(FinishReason::Unknown("incomplete".into()))
    );
}

#[test]
fn test_decode_response_function_call_uses_call_id() {
    let codec = OpenAIResponsesCodec;
    let response = json!({
        "output": [{
            "type": "function_call",
            "id": "fc_should_not_be_used",
            "name": "search",
            "call_id": "call_correct_id",
            "arguments": "{}",
            "status": "completed"
        }]
    });
    let resp = codec.decode_response(&response).unwrap();
    let tc = &resp.tool_calls.unwrap()[0];
    assert_eq!(tc.id, "call_correct_id");
    assert_ne!(tc.id, "fc_should_not_be_used");
}

#[test]
fn test_decode_response_tool_call_arguments_parsed() {
    let codec = OpenAIResponsesCodec;
    let response = json!({
        "output": [{
            "type": "function_call",
            "id": "fc_1",
            "name": "search",
            "call_id": "call_1",
            "arguments": "{\"query\":\"weather\",\"limit\":5}",
            "status": "completed"
        }]
    });
    let resp = codec.decode_response(&response).unwrap();
    let tc = &resp.tool_calls.unwrap()[0];
    assert_eq!(tc.arguments, json!({"query": "weather", "limit": 5}));
    assert!(tc.arguments.is_object());
}

#[test]
fn test_decode_response_usage_mapping() {
    let codec = OpenAIResponsesCodec;
    let response = json!({
        "output": [],
        "usage": {
            "input_tokens": 75,
            "output_tokens": 1186,
            "total_tokens": 1261,
            "input_tokens_details": { "cached_tokens": 42 }
        }
    });
    let resp = codec.decode_response(&response).unwrap();
    let usage = resp.usage.unwrap();
    assert_eq!(usage.prompt_tokens, Some(75));
    assert_eq!(usage.completion_tokens, Some(1186));
    assert_eq!(usage.total_tokens, Some(1261));
    assert_eq!(usage.cache_read_tokens, Some(42));
    assert_eq!(usage.cache_write_tokens, None);
    assert_eq!(usage.uncached_input_tokens, Some(33));
}

#[test]
fn test_decode_response_multiple_output_text_items() {
    let codec = OpenAIResponsesCodec;
    let response = json!({
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [
                    { "type": "output_text", "text": "First part." },
                    { "type": "output_text", "text": "Second part." }
                ]
            }
        ]
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(
        resp.message,
        Some(MessageContent::Text("First part.\nSecond part.".into()))
    );
}

#[test]
fn test_decode_response_item_level_output_text() {
    // A top-level `output_text` output item (sibling of `message`/`function_call`).
    let codec = OpenAIResponsesCodec;
    let response = json!({
        "output": [
            { "type": "output_text", "text": "Item text." }
        ]
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(
        resp.message,
        Some(MessageContent::Text("Item text.".into()))
    );
}

#[test]
fn test_decode_response_top_level_output_text_fallback() {
    // The flattened top-level `output_text` is used when `output` yields no text.
    let codec = OpenAIResponsesCodec;
    let response = json!({
        "output": [],
        "output_text": "Aggregated text."
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(
        resp.message,
        Some(MessageContent::Text("Aggregated text.".into()))
    );
}

#[test]
fn test_decode_response_output_items_take_precedence_over_top_level_output_text() {
    // Structured `output` message text wins over the flattened `output_text`.
    let codec = OpenAIResponsesCodec;
    let response = json!({
        "output": [
            {
                "type": "message",
                "role": "assistant",
                "content": [ { "type": "output_text", "text": "Structured." } ]
            }
        ],
        "output_text": "Aggregate that should be ignored."
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(
        resp.message,
        Some(MessageContent::Text("Structured.".into()))
    );
}

#[test]
fn test_decode_response_only_reasoning_items() {
    let codec = OpenAIResponsesCodec;
    let response = json!({
        "output": [{
            "type": "reasoning",
            "id": "rs_1",
            "summary": [],
            "encrypted_content": "gAAAAABo..."
        }]
    });
    let resp = codec.decode_response(&response).unwrap();
    // No message content when there's only reasoning
    assert_eq!(resp.message, None);
    // Reasoning items captured in api_specific
    match resp.api_specific.unwrap() {
        ApiSpecificResponse::OpenAIResponses { output_items, .. } => {
            let items = output_items.unwrap();
            assert_eq!(items.len(), 1);
            assert_eq!(items[0]["type"], "reasoning");
        }
        other => panic!("Expected OpenAIResponses, got {other:?}"),
    }
}

#[test]
fn test_decode_response_extra_fields_preserved() {
    let codec = OpenAIResponsesCodec;
    let response = json!({
        "id": "resp_test",
        "object": "response",
        "created_at": 1234567890.0,
        "model": "gpt-4o",
        "status": "completed",
        "output": [],
        "custom_future_field": "preserved_value",
        "another_field": 42
    });
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(resp.extra.get("object"), Some(&json!("response")));
    assert_eq!(resp.extra.get("created_at"), Some(&json!(1234567890.0)));
    assert_eq!(
        resp.extra.get("custom_future_field"),
        Some(&json!("preserved_value"))
    );
    assert_eq!(resp.extra.get("another_field"), Some(&json!(42)));
}

#[test]
fn test_decode_minimal_response() {
    let codec = OpenAIResponsesCodec;
    let response = json!({});
    let resp = codec.decode_response(&response).unwrap();
    assert_eq!(resp.id, None);
    assert_eq!(resp.model, None);
    assert_eq!(resp.message, None);
    assert!(resp.tool_calls.is_none() || resp.tool_calls.as_ref().unwrap().is_empty());
    assert_eq!(resp.usage, None);
}

#[test]
fn test_decode_invalid_json() {
    let codec = OpenAIResponsesCodec;
    let response = json!("not an object");
    let result = codec.decode_response(&response);
    assert!(result.is_err());
}

// ===================================================================
// Request decode tests
// ===================================================================

#[test]
fn test_decode_request_with_input_array() {
    let codec = OpenAIResponsesCodec;
    let mut request_json = json!({
        "model": "gpt-4o",
        "instructions": "Be helpful.",
        "input": [
            { "role": "user", "content": "What is 2+2?" },
            { "role": "assistant", "content": "4" },
            { "role": "user", "content": "And 3+3?" }
        ]
    });
    request_json["tools"] = json!([{
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "Calculate math",
            "parameters": {"type": "object"}
        }
    }]);
    let request = make_request(request_json);
    let annotated = codec.decode(&request).unwrap();
    assert_eq!(annotated.model, Some("gpt-4o".into()));

    assert_eq!(
        annotated.instructions,
        Some(MessageContent::Text("Be helpful.".into()))
    );
    assert_eq!(annotated.system_prompt(), Some("Be helpful.".into()));

    assert_eq!(annotated.messages.len(), 3);

    // Tools present
    let tools = annotated.tools.unwrap();
    assert_eq!(tools.len(), 1);
    let ToolDefinition::Function { function, .. } = &tools[0] else {
        panic!("expected a portable function tool");
    };
    assert_eq!(function.name, "calculate");
}

#[test]
fn test_decode_request_with_input_string() {
    let codec = OpenAIResponsesCodec;
    let request = make_request(json!({
        "model": "gpt-4o",
        "input": "Hello, world!"
    }));
    let annotated = codec.decode(&request).unwrap();
    assert_eq!(annotated.messages.len(), 1);
    assert_eq!(annotated.last_user_message(), Some("Hello, world!".into()));
}

#[test]
fn test_decode_request_max_output_tokens() {
    let codec = OpenAIResponsesCodec;
    let request = make_request(json!({
        "model": "gpt-4o",
        "input": "Hi",
        "max_output_tokens": 500
    }));
    let annotated = codec.decode(&request).unwrap();
    let params = annotated.params.unwrap();
    assert_eq!(params.max_tokens, Some(500));
}

#[test]
fn test_decode_request_extra_fields() {
    let codec = OpenAIResponsesCodec;
    let request = make_request(json!({
        "model": "gpt-4o",
        "input": "Hi",
        "store": true,
        "metadata": { "key": "value" },
        "tool_choice": "auto"
    }));
    let annotated = codec.decode(&request).unwrap();
    assert_eq!(annotated.store, Some(true));
    assert_eq!(annotated.metadata, Some(json!({"key": "value"})));
}

#[test]
fn test_decode_request_openai_controls_typed() {
    let codec = OpenAIResponsesCodec;
    let request = make_request(json!({
        "model": "gpt-4o",
        "input": "Hi",
        "store": true,
        "previous_response_id": "resp_prev",
        "truncation": "disabled",
        "reasoning": { "effort": "high" },
        "include": ["reasoning.encrypted_content"],
        "user": "u123",
        "metadata": { "k": "v" },
        "service_tier": "default",
        "parallel_tool_calls": true,
        "max_output_tokens": 777,
        "max_tool_calls": 3,
        "top_logprobs": 2,
        "stream": true
    }));
    let annotated = codec.decode(&request).unwrap();
    assert_eq!(annotated.store, Some(true));
    assert_eq!(annotated.previous_response_id.as_deref(), Some("resp_prev"));
    assert_eq!(annotated.truncation, Some(json!("disabled")));
    assert_eq!(annotated.reasoning, Some(json!({"effort":"high"})));
    assert_eq!(
        annotated.include,
        Some(json!(["reasoning.encrypted_content"]))
    );
    assert_eq!(annotated.user.as_deref(), Some("u123"));
    assert_eq!(annotated.metadata, Some(json!({"k":"v"})));
    assert_eq!(annotated.service_tier.as_deref(), Some("default"));
    assert_eq!(annotated.parallel_tool_calls, Some(true));
    assert_eq!(annotated.max_output_tokens, Some(777));
    assert_eq!(annotated.max_tool_calls, Some(3));
    assert_eq!(annotated.top_logprobs, Some(2));
    assert_eq!(annotated.stream, Some(true));
}

#[test]
fn test_decode_request_input_array_preserves_unparsed_items_in_extra() {
    let codec = OpenAIResponsesCodec;
    let request = make_request(json!({
        "model": "gpt-4o",
        "input": [
            { "role": "user", "content": "hello" },
            { "type": "function_call_output", "call_id": "call_1", "output": "ok" }
        ]
    }));
    let annotated = codec.decode(&request).unwrap();
    assert!(matches!(annotated.messages[0], Message::User { .. }));
    assert!(matches!(
        &annotated.messages[1],
        Message::ToolResultItem { call_id, output, .. }
            if call_id == "call_1" && output == &json!("ok")
    ));
    assert!(
        !annotated
            .extra
            .contains_key("_openai_responses_unparsed_input_items")
    );
}

#[test]
fn test_decode_request_accepts_anthropic_hint_tool_choice() {
    let codec = OpenAIResponsesCodec;
    let request = make_request(json!({
        "model": "gpt-4o",
        "input": "Hi",
        "tool_choice": { "type": "auto", "disable_parallel_tool_use": true }
    }));
    let annotated = codec.decode(&request).unwrap();
    assert_eq!(annotated.tool_choice, Some(ToolChoice::Auto));
    assert_eq!(annotated.parallel_tool_calls, Some(false));
}

#[test]
fn test_decode_request_accepts_anthropic_none_tool_choice_object() {
    let codec = OpenAIResponsesCodec;
    let request = make_request(json!({
        "model": "gpt-4o",
        "input": "hello",
        "tool_choice": {"type": "none"}
    }));
    let annotated = codec.decode(&request).unwrap();
    assert_eq!(annotated.tool_choice, Some(ToolChoice::None));
}

#[test]
fn test_decode_request_litellm_reasoning_input_item_preserved_and_controls_extracted() {
    let codec = OpenAIResponsesCodec;
    let request = make_request(json!({
        "model": "gpt-5-mini",
        "input": [
            { "type": "reasoning", "id": "rs_1", "summary": "work", "status": null },
            {
                "type": "message",
                "role": "user",
                "content": [{ "type": "input_text", "text": "What is 2+2?" }]
            }
        ],
        "reasoning": { "effort": "minimal" },
        "truncation": "disabled",
        "store": true,
        "parallel_tool_calls": true
    }));
    let annotated = codec.decode(&request).unwrap();
    assert!(matches!(
        &annotated.messages[0],
        Message::ProviderNative { provider, kind, .. }
            if provider == "openai_responses" && kind == "reasoning"
    ));
    assert!(matches!(annotated.messages[1], Message::User { .. }));
    // stable controls still extracted
    assert_eq!(annotated.store, Some(true));
    assert_eq!(annotated.parallel_tool_calls, Some(true));
    assert_eq!(annotated.truncation, Some(json!("disabled")));
    assert_eq!(annotated.reasoning, Some(json!({"effort":"minimal"})));
}

#[test]
fn test_decode_request_sglang_extensions_preserved_in_extra() {
    let codec = OpenAIResponsesCodec;
    let request = make_request(json!({
        "model": "gpt-oss-120b",
        "input": "Summarize this",
        "request_id": "resp_custom_1",
        "priority": 3,
        "extra_key": "tenant-a",
        "cache_salt": "salt-123",
        "frequency_penalty": 0.1,
        "presence_penalty": 0.2,
        "top_k": 40,
        "min_p": 0.05,
        "repetition_penalty": 1.02,
        "store": true,
        "truncation": "auto",
        "reasoning": { "effort": "low" },
        "parallel_tool_calls": true,
        "tool_choice": "none"
    }));
    let annotated = codec.decode(&request).unwrap();
    // core controls extracted
    assert_eq!(annotated.store, Some(true));
    assert_eq!(annotated.parallel_tool_calls, Some(true));
    assert_eq!(annotated.truncation, Some(json!("auto")));
    assert_eq!(annotated.reasoning, Some(json!({"effort":"low"})));
    assert_eq!(annotated.tool_choice, Some(ToolChoice::None));
    // sglang-specific extensions retained losslessly
    assert_eq!(
        annotated.extra.get("request_id"),
        Some(&json!("resp_custom_1"))
    );
    assert_eq!(annotated.extra.get("priority"), Some(&json!(3)));
    assert_eq!(annotated.extra.get("extra_key"), Some(&json!("tenant-a")));
    assert_eq!(annotated.extra.get("cache_salt"), Some(&json!("salt-123")));
    assert_eq!(annotated.extra.get("top_k"), Some(&json!(40)));
    assert_eq!(annotated.extra.get("min_p"), Some(&json!(0.05)));
    assert_eq!(
        annotated.extra.get("repetition_penalty"),
        Some(&json!(1.02))
    );
}

#[test]
fn request_schema_fixture_round_trips_ordered_native_items_and_surgical_edits() {
    let codec = OpenAIResponsesCodec;
    let original = make_request(json!({
        "model": "gpt-5",
        "instructions": "Be exact.",
        "input": [
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "Solve this", "future_part": 1},
                {"type": "input_image", "image_url": "https://example.com/a.png", "detail": "high"},
                {"type": "input_file", "file_id": "file_1", "filename": "notes.txt"}
            ]},
            {"type": "function_call", "id": "fc_1", "call_id": "call_1", "name": "lookup", "arguments": "{ \"q\" : \"x\" }", "status": "completed"},
            {"type": "function_call_output", "id": "fco_1", "call_id": "call_1", "output": [{"type": "input_text", "text": "result"}], "status": "completed"},
            {"type": "reasoning", "id": "rs_1", "summary": [{"type": "summary_text", "text": "work"}], "encrypted_content": "cipher"},
            {"type": "mcp_call", "id": "mcp_1", "server_label": "docs", "name": "search", "arguments": "{}"},
            {"type": "computer_call", "id": "cmp_1", "call_id": "cmp_call", "action": {"type": "screenshot"}},
            {"type": "shell_call", "id": "sh_1", "call_id": "sh_call", "action": {"commands": ["pwd"]}},
            {"type": "apply_patch_call", "id": "patch_1", "call_id": "patch_call", "operation": {"type": "create_file", "path": "a.txt", "diff": "+a"}},
            {"type": "file_search_call", "id": "fs_1", "queries": ["docs"], "status": "completed"}
        ],
        "background": true,
        "context_management": [{"type": "compaction", "compact_threshold": 1000}],
        "conversation": "conv_1",
        "include": ["reasoning.encrypted_content"],
        "max_output_tokens": 256,
        "max_tool_calls": 4,
        "metadata": {"tenant": "a"},
        "moderation": {"mode": "auto"},
        "parallel_tool_calls": true,
        "previous_response_id": "resp_prev",
        "prompt": {"id": "pmpt_1", "variables": {"name": "Ada"}},
        "prompt_cache_key": "cache-key",
        "prompt_cache_options": {"scope": "request"},
        "prompt_cache_retention": "24h",
        "reasoning": {"effort": "high", "summary": "auto"},
        "safety_identifier": "safe-user",
        "service_tier": "auto",
        "store": true,
        "stream": true,
        "stream_options": {"include_obfuscation": true},
        "temperature": 0.2,
        "text": {"format": {"type": "json_object"}, "verbosity": "low"},
        "tool_choice": {"type": "mcp", "server_label": "docs"},
        "tools": [
            {"type": "function", "name": "lookup", "description": "Lookup", "parameters": {"type": "object"}, "strict": true},
            {"type": "file_search", "vector_store_ids": ["vs_1"]},
            {"type": "web_search_preview", "search_context_size": "low"},
            {"type": "computer_use_preview", "display_width": 1024, "display_height": 768, "environment": "browser"},
            {"type": "mcp", "server_label": "docs", "server_url": "https://example.com/mcp"},
            {"type": "custom", "name": "grammar", "format": {"type": "text"}}
        ],
        "top_logprobs": 2,
        "top_p": 0.9,
        "truncation": "auto",
        "user": "user_1",
        "future_field": null
    }));

    let mut annotated = codec.decode(&original).unwrap();
    assert_eq!(annotated.messages.len(), 9);
    assert!(matches!(
        &annotated.messages[3],
        Message::ProviderNative { kind, .. } if kind == "reasoning"
    ));
    assert_eq!(codec.encode(&annotated, &original).unwrap(), original);

    let Message::User {
        content: MessageContent::Parts(parts),
        ..
    } = &mut annotated.messages[0]
    else {
        panic!("expected portable Responses message");
    };
    let ContentPart::Text { text, extra } = &mut parts[0] else {
        panic!("expected portable Responses text part");
    };
    *text = "Solve carefully".into();
    assert_eq!(extra.get("future_part"), Some(&json!(1)));

    let encoded = codec.encode(&annotated, &original).unwrap();
    let mut expected = original.clone();
    expected.content["input"][0]["content"][0]["text"] = json!("Solve carefully");
    assert_eq!(encoded, expected);

    let mut without_future = codec.decode(&original).unwrap();
    without_future.extra.remove("future_field");
    let encoded = codec.encode(&without_future, &original).unwrap();
    assert!(encoded.content.get("future_field").is_none());
}

#[test]
fn codex_namespaced_function_output_without_call_id_round_trips_losslessly() {
    let codec = OpenAIResponsesCodec;
    let native_output = json!({
        "type": "function_call_output",
        "namespace": "codex_app",
        "name": "automation_update",
        "output": {"status": "created"},
        "future": {"preserve": true}
    });
    let original = make_request(json!({
        "model": "gpt-5",
        "client_metadata": {"x-codex-installation-id": "installation-1"},
        "input": [
            {"type": "message", "role": "user", "content": "Create an automation."},
            native_output.clone()
        ]
    }));

    let mut annotated = codec.decode(&original).unwrap();
    assert!(matches!(
        &annotated.messages[1],
        Message::ProviderNative { provider, kind, value }
            if provider == "openai_responses"
                && kind == "function_call_output"
                && value == &native_output
    ));
    assert_eq!(codec.encode(&annotated, &original).unwrap(), original);

    let mut explicit_null = original.clone();
    explicit_null.content["input"][1]["call_id"] = Json::Null;
    let explicit_null_annotated = codec.decode(&explicit_null).unwrap();
    assert!(matches!(
        &explicit_null_annotated.messages[1],
        Message::ProviderNative { value, .. } if value.get("call_id") == Some(&Json::Null)
    ));
    assert_eq!(
        codec
            .encode(&explicit_null_annotated, &explicit_null)
            .unwrap(),
        explicit_null
    );

    let Message::User {
        content: MessageContent::Text(text),
        ..
    } = &mut annotated.messages[0]
    else {
        panic!("expected portable Responses user message");
    };
    *text = "Create a daily automation.".into();
    let encoded = codec.encode(&annotated, &original).unwrap();
    assert_eq!(encoded.content["input"][1], native_output);
    assert_eq!(
        encoded.content["input"][0]["content"],
        json!("Create a daily automation.")
    );
}

#[test]
fn unpaired_function_outputs_remain_strict_outside_codex_namespaced_items() {
    let codec = OpenAIResponsesCodec;
    let codex_metadata = json!({"x-codex-installation-id": "installation-1"});
    let invalid_items = [
        (
            None,
            json!({
                "type": "function_call_output",
                "namespace": "codex_app",
                "name": "automation_update",
                "output": "ok"
            }),
        ),
        (
            Some(json!({"x-codex-installation-id": ""})),
            json!({
                "type": "function_call_output",
                "namespace": "codex_app",
                "name": "automation_update",
                "output": "ok"
            }),
        ),
        (
            Some(codex_metadata.clone()),
            json!({"type": "function_call_output", "output": "ok"}),
        ),
        (
            Some(codex_metadata.clone()),
            json!({
                "type": "function_call_output",
                "namespace": "codex_app",
                "name": "",
                "output": "ok"
            }),
        ),
        (
            Some(codex_metadata.clone()),
            json!({
                "type": "function_call_output",
                "namespace": "",
                "name": "automation_update",
                "output": "ok"
            }),
        ),
        (
            Some(codex_metadata.clone()),
            json!({
                "type": "function_call_output",
                "namespace": 7,
                "name": "automation_update",
                "output": "ok"
            }),
        ),
        (
            Some(codex_metadata.clone()),
            json!({
                "type": "function_call_output",
                "namespace": "codex_app",
                "name": false,
                "output": "ok"
            }),
        ),
        (
            Some(codex_metadata.clone()),
            json!({
                "type": "function_call_output",
                "namespace": "codex_app",
                "name": "automation_update",
                "call_id": 7,
                "output": "ok"
            }),
        ),
        (
            Some(codex_metadata),
            json!({
                "type": "function_call_output",
                "namespace": "codex_app",
                "name": "automation_update"
            }),
        ),
    ];

    for (client_metadata, item) in invalid_items {
        let mut content = json!({"model": "gpt-5", "input": [item]});
        if let Some(client_metadata) = client_metadata {
            content["client_metadata"] = client_metadata;
        }
        assert!(codec.decode(&make_request(content)).is_err());
    }
}

#[test]
fn responses_tool_edits_preserve_unknown_fields_and_explicit_nulls() {
    let codec = OpenAIResponsesCodec;
    let original = make_request(json!({
        "model": "gpt-5",
        "input": "hello",
        "tools": [{
            "type": "function",
            "name": "lookup_before",
            "description": null,
            "parameters": {"type": "object"},
            "strict": null,
            "future_tool": {"mode": "keep"}
        }],
        "tool_choice": {
            "type": "function",
            "name": "lookup_before",
            "future_choice": null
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
    expected.content["tools"][0]["name"] = json!("lookup_after");
    expected.content["tool_choice"]["name"] = json!("lookup_after");
    assert_eq!(encoded, expected);
}

#[test]
fn responses_wrapped_function_tool_edits_preserve_the_wrapped_representation() {
    let codec = OpenAIResponsesCodec;
    let original = make_request(json!({
        "model": "gpt-5",
        "input": "hello",
        "tools": [{
            "type": "function",
            "function": {
                "name": "lookup_before",
                "description": null,
                "strict": null,
                "future_function": {"mode": "keep"}
            },
            "future_wrapper": null
        }]
    }));
    let mut annotated = codec.decode(&original).unwrap();
    let ToolDefinition::Function { function, .. } = &mut annotated.tools.as_mut().unwrap()[0]
    else {
        panic!("expected portable function tool");
    };
    function.name = "lookup_after".into();

    let encoded = codec.encode(&annotated, &original).unwrap();
    let mut expected = original;
    expected.content["tools"][0]["function"]["name"] = json!("lookup_after");
    assert_eq!(encoded, expected);
    assert!(encoded.content["tools"][0].get("name").is_none());
}

#[test]
fn responses_string_input_and_native_surface_mismatch_are_explicit() {
    let codec = OpenAIResponsesCodec;
    let original = make_request(json!({
        "model": "gpt-5",
        "input": "hello",
        "stream_options": null
    }));
    let mut annotated = codec.decode(&original).unwrap();
    assert_eq!(codec.encode(&annotated, &original).unwrap(), original);

    annotated.messages.push(Message::ProviderNative {
        provider: "anthropic_messages".into(),
        kind: "thinking".into(),
        value: json!({"type": "thinking", "thinking": "private"}),
    });
    let error = codec.encode(&annotated, &original).unwrap_err();
    assert!(
        error
            .to_string()
            .contains("cannot be encoded for OpenAI Responses")
    );
}

#[test]
fn request_schema_rejects_malformed_known_responses_items() {
    let codec = OpenAIResponsesCodec;
    for item in [
        json!({
            "type": "function_call",
            "call_id": "call_1",
            "name": "lookup"
        }),
        json!({"type": "function_call_output", "call_id": "call_1"}),
    ] {
        let error = codec
            .decode(&make_request(json!({"model": "gpt-5", "input": [item]})))
            .unwrap_err();
        assert!(error.to_string().contains("missing"));
    }

    for (field, malformed) in [
        ("background", json!("yes")),
        ("max_output_tokens", json!(-1)),
        ("parallel_tool_calls", json!("yes")),
        ("previous_response_id", json!(7)),
        ("reasoning", json!("high")),
        ("include", json!("reasoning.encrypted_content")),
        ("metadata", json!("tenant")),
        ("context_management", json!("compaction")),
        ("moderation", json!("auto")),
        ("prompt", json!("pmpt_1")),
        ("prompt_cache_options", json!("request")),
        ("stream_options", json!("obfuscation")),
        ("text", json!("json_object")),
    ] {
        let mut content = json!({"model": "gpt-5", "input": []});
        content[field] = malformed;
        let error = codec.decode(&make_request(content)).unwrap_err();
        assert!(
            error.to_string().contains(field),
            "unexpected error: {error}"
        );
    }

    let error = codec
        .decode(&make_request(json!({
            "model": "gpt-5",
            "input": [],
            "tools": [{"type": "function", "name": "lookup", "strict": "yes"}]
        })))
        .unwrap_err();
    assert!(error.to_string().contains("strict"));
}

// ===================================================================
// Request encode tests
// ===================================================================

#[test]
fn test_encode_round_trip_preserves_unmodeled_fields() {
    let codec = OpenAIResponsesCodec;
    let original = make_request(json!({
        "model": "gpt-4o",
        "instructions": "Be helpful.",
        "input": [
            { "role": "user", "content": "Hello" }
        ],
        "store": true,
        "metadata": { "session": "abc" },
        "max_output_tokens": 100,
        "temperature": 0.7
    }));
    let annotated = codec.decode(&original).unwrap();
    let encoded = codec.encode(&annotated, &original).unwrap();
    let obj = encoded.content.as_object().unwrap();
    // Unmodeled fields preserved
    assert_eq!(obj.get("store"), Some(&json!(true)));
    assert_eq!(obj.get("metadata"), Some(&json!({"session": "abc"})));
}

#[test]
fn test_encode_writes_instructions_and_input() {
    let codec = OpenAIResponsesCodec;
    let original = make_request(json!({
        "model": "gpt-4o",
        "instructions": "Be concise.",
        "input": [
            { "role": "user", "content": "Hello" }
        ]
    }));
    let annotated = codec.decode(&original).unwrap();
    let encoded = codec.encode(&annotated, &original).unwrap();
    let obj = encoded.content.as_object().unwrap();
    // instructions should be present
    assert!(obj.contains_key("instructions"));
    // input should be present
    assert!(obj.contains_key("input"));
    // Should NOT contain "messages"
    assert!(!obj.contains_key("messages"));
}

#[test]
fn test_encode_writes_max_output_tokens() {
    let codec = OpenAIResponsesCodec;
    let original = make_request(json!({
        "model": "gpt-4o",
        "input": "Hi",
        "max_output_tokens": 200
    }));
    let annotated = codec.decode(&original).unwrap();
    let encoded = codec.encode(&annotated, &original).unwrap();
    let obj = encoded.content.as_object().unwrap();
    // Should use max_output_tokens, not max_tokens
    assert_eq!(obj.get("max_output_tokens"), Some(&json!(200)));
    assert!(!obj.contains_key("max_tokens"));
}

#[test]
fn test_encode_request_openai_controls_typed() {
    let codec = OpenAIResponsesCodec;
    let mut annotated = codec
        .decode(&make_request(json!({"model":"gpt-4o","input":"hello"})))
        .unwrap();
    annotated.store = Some(false);
    annotated.previous_response_id = Some("resp_1".into());
    annotated.truncation = Some(json!("auto"));
    annotated.reasoning = Some(json!({"effort":"low"}));
    annotated.include = Some(json!(["reasoning.encrypted_content"]));
    annotated.user = Some("abc".into());
    annotated.metadata = Some(json!({"x":1}));
    annotated.service_tier = Some("default".into());
    annotated.parallel_tool_calls = Some(false);
    annotated.max_output_tokens = Some(222);
    annotated.max_tool_calls = Some(5);
    annotated.top_logprobs = Some(1);
    annotated.stream = Some(true);

    let encoded = codec
        .encode(
            &annotated,
            &make_request(json!({"model":"gpt-4o","input":"hello"})),
        )
        .unwrap();
    let obj = encoded.content.as_object().unwrap();
    assert_eq!(obj.get("store"), Some(&json!(false)));
    assert_eq!(obj.get("previous_response_id"), Some(&json!("resp_1")));
    assert_eq!(obj.get("truncation"), Some(&json!("auto")));
    assert_eq!(obj.get("reasoning"), Some(&json!({"effort":"low"})));
    assert_eq!(
        obj.get("include"),
        Some(&json!(["reasoning.encrypted_content"]))
    );
    assert_eq!(obj.get("user"), Some(&json!("abc")));
    assert_eq!(obj.get("metadata"), Some(&json!({"x":1})));
    assert_eq!(obj.get("service_tier"), Some(&json!("default")));
    assert_eq!(obj.get("parallel_tool_calls"), Some(&json!(false)));
    assert_eq!(obj.get("max_output_tokens"), Some(&json!(222)));
    assert_eq!(obj.get("max_tool_calls"), Some(&json!(5)));
    assert_eq!(obj.get("top_logprobs"), Some(&json!(1)));
    assert_eq!(obj.get("stream"), Some(&json!(true)));
}

#[test]
fn test_encode_extra_overrides_typed_controls() {
    let codec = OpenAIResponsesCodec;
    let mut annotated = codec
        .decode(&make_request(json!({"model":"gpt-4o","input":"hello"})))
        .unwrap();
    annotated.store = Some(false);
    annotated.extra.insert("store".into(), json!(true));
    let encoded = codec
        .encode(
            &annotated,
            &make_request(json!({"model":"gpt-4o","input":"hello"})),
        )
        .unwrap();
    let obj = encoded.content.as_object().unwrap();
    assert_eq!(obj.get("store"), Some(&json!(true)));
}

#[test]
fn test_helper_and_error_paths_cover_remaining_responses_branches() {
    assert_eq!(
        parse_arguments("{not-json"),
        Json::String("{not-json".into())
    );
    assert_eq!(json_f64(f64::NAN), Json::Null);
    assert_eq!(
        map_responses_finish_reason(Some("incomplete"), Some(&json!({"reason": "new_reason"}))),
        Some(FinishReason::Unknown("new_reason".into()))
    );

    let codec = OpenAIResponsesCodec;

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
            "input": "hello",
            "tools": "bad-tools"
        })))
        .unwrap_err()
    {
        FlowError::InvalidArgument(message) => {
            assert!(message.contains("tools must be an array"));
        }
        other => panic!("unexpected tools decode error: {other}"),
    }

    let annotated = AnnotatedLlmRequest {
        instructions: None,
        api_specific: None,
        messages: vec![super::super::request::Message::User {
            content: MessageContent::Text("hello".into()),
            name: None,
        }],
        model: Some("gpt-4.1-mini".into()),
        params: Some(GenerationParams {
            temperature: Some(0.1),
            max_tokens: Some(32),
            top_p: Some(0.95),
            stop: None,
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
        tool_choice: Some(ToolChoice::Auto),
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
                "model": "gpt-4o",
                "instructions": "drop me",
                "input": []
            })),
        )
        .unwrap();
    let obj = encoded.content.as_object().unwrap();
    assert!(!obj.contains_key("instructions"));
    assert_eq!(obj.get("temperature"), Some(&json!(0.1)));
    assert_eq!(obj.get("top_p"), Some(&json!(0.95)));
    assert_eq!(obj.get("max_output_tokens"), Some(&json!(32)));
    assert!(obj.get("tools").unwrap().is_array());
    assert_eq!(obj.get("tool_choice"), Some(&json!("auto")));

    match codec.encode(&annotated, &make_request(json!("still-not-an-object"))) {
        Err(FlowError::InvalidArgument(message)) => {
            assert!(message.contains("not an object"));
        }
        other => panic!("unexpected encode result: {other:?}"),
    }
}

#[test]
fn responses_request_component_branch_matrix() {
    assert_responses_decode_component_branches();
    assert_responses_encode_content_and_item_branches();
    assert_responses_tool_and_choice_branches();
}

fn assert_responses_decode_component_branches() {
    assert!(decode_responses_content(&json!({})).is_err());
    for invalid in [
        json!(42),
        json!({"type": "input_text"}),
        json!({"type": "refusal"}),
    ] {
        assert!(decode_responses_content_part(&invalid).is_err());
    }
    for valid in [
        json!({"type": "input_text", "text": "hello", "future": 1}),
        json!({"type": "output_text", "text": "hello"}),
        json!({"type": "input_image", "image_url": "https://example.com/a.png", "detail": "high", "future": 1}),
        json!({"type": "input_file", "file_id": "file_1", "filename": "a.txt", "future": 1}),
        json!({"type": "refusal", "refusal": "no", "future": 1}),
        json!({"type": "future_part", "payload": 1}),
    ] {
        assert!(decode_responses_content_part(&valid).is_ok());
    }

    for invalid in [
        json!(42),
        json!({"role": "user"}),
        json!({"type": "function_call", "name": "lookup", "arguments": "{}"}),
        json!({"type": "function_call", "call_id": "call", "arguments": "{}"}),
        json!({"type": "function_call", "call_id": "call", "name": "lookup"}),
        json!({"type": "function_call", "id": 7, "call_id": "call", "name": "lookup", "arguments": "{}"}),
        json!({"type": "function_call_output", "output": "ok"}),
        json!({"type": "function_call_output", "call_id": "call"}),
        json!({"type": "function_call_output", "id": 7, "call_id": "call", "output": "ok"}),
    ] {
        assert!(decode_responses_input_item(&invalid, false).is_err());
    }
    for portable in [
        json!({"type": "message", "role": "user", "content": "u"}),
        json!({"type": "message", "role": "system", "content": "s"}),
        json!({"type": "message", "role": "developer", "content": "d"}),
        json!({"type": "message", "role": "assistant", "content": "a"}),
        json!({"type": "function_call", "id": null, "call_id": "call", "name": "lookup", "arguments": "raw"}),
        json!({"type": "function_call_output", "id": null, "call_id": "call", "output": "ok"}),
    ] {
        assert!(!matches!(
            decode_responses_input_item(&portable, false).unwrap(),
            Message::ProviderNative { .. }
        ));
    }
    for native in [
        json!({"type": "message", "role": "user", "content": "u", "future": 1}),
        json!({"type": "message", "role": "future", "content": "x"}),
        json!({"type": "reasoning", "summary": []}),
    ] {
        assert!(matches!(
            decode_responses_input_item(&native, false).unwrap(),
            Message::ProviderNative { .. }
        ));
    }
}

fn assert_responses_encode_content_and_item_branches() {
    let content = MessageContent::Parts(vec![
        ContentPart::Text {
            text: "hello".into(),
            extra: serde_json::Map::from_iter([("future".into(), json!(1))]),
        },
        ContentPart::ImageUrl {
            image_url: OpenAiImageUrl {
                url: "https://example.com/a.png".into(),
                detail: Some("high".into()),
            },
            extra: serde_json::Map::new(),
        },
        ContentPart::Image {
            image: json!({"file_id": "file_1"}),
            extra: serde_json::Map::from_iter([("detail".into(), json!("low"))]),
        },
        ContentPart::File {
            file: json!({"file_id": "file_2"}),
            extra: serde_json::Map::from_iter([("filename".into(), json!("a.txt"))]),
        },
        ContentPart::ProviderNative {
            provider: "openai_responses".into(),
            kind: "future".into(),
            value: json!({"type": "future"}),
        },
    ]);
    assert_eq!(
        encode_responses_content(&content, false)
            .unwrap()
            .as_array()
            .unwrap()
            .len(),
        5
    );
    let assistant_content = MessageContent::Parts(vec![
        ContentPart::Text {
            text: "answer".into(),
            extra: serde_json::Map::new(),
        },
        ContentPart::Refusal {
            refusal: "no".into(),
            extra: serde_json::Map::new(),
        },
    ]);
    assert_eq!(
        encode_responses_content(&assistant_content, true).unwrap()[0]["type"],
        json!("output_text")
    );
    for invalid in [
        ContentPart::Image {
            image: json!("bad"),
            extra: serde_json::Map::new(),
        },
        ContentPart::File {
            file: json!("bad"),
            extra: serde_json::Map::new(),
        },
        ContentPart::Refusal {
            refusal: "not user input".into(),
            extra: serde_json::Map::new(),
        },
    ] {
        assert!(encode_responses_content(&MessageContent::Parts(vec![invalid]), false).is_err());
    }

    let items = vec![
        Message::User {
            content: MessageContent::Text("u".into()),
            name: None,
        },
        Message::System {
            content: MessageContent::Text("s".into()),
            name: None,
        },
        Message::Developer {
            content: MessageContent::Text("d".into()),
            name: None,
        },
        Message::Assistant {
            content: Some(assistant_content),
            tool_calls: None,
            name: None,
        },
        Message::ToolCallItem {
            id: Some("fc_1".into()),
            call_id: "call_1".into(),
            name: "lookup".into(),
            arguments: json!({"q": "x"}),
            extra: serde_json::Map::from_iter([("status".into(), json!("completed"))]),
        },
        Message::ToolCallItem {
            id: None,
            call_id: "call_2".into(),
            name: "lookup".into(),
            arguments: json!("{ raw }"),
            extra: serde_json::Map::new(),
        },
        Message::ToolResultItem {
            id: Some("fco_1".into()),
            call_id: "call_1".into(),
            output: json!({"ok": true}),
            extra: serde_json::Map::new(),
        },
        Message::ProviderNative {
            provider: "openai_responses".into(),
            kind: "reasoning".into(),
            value: json!({"type": "reasoning"}),
        },
    ];
    for item in &items {
        assert!(encode_responses_input_item(item).is_ok());
    }
    assert!(
        encode_responses_input_item(&Message::Assistant {
            content: None,
            tool_calls: None,
            name: None,
        })
        .is_err()
    );
}

fn assert_responses_tool_and_choice_branches() {
    for invalid in [
        json!(42),
        json!({"type": "function"}),
        json!({"type": "function", "function": {}}),
    ] {
        assert!(decode_responses_tool(&invalid).is_err());
    }
    assert!(matches!(
        decode_responses_tool(&json!({"type": "web_search_preview"})).unwrap(),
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
        encode_responses_tool(&function_tool).unwrap()["strict"],
        json!(true)
    );
    let native_tool = ToolDefinition::ProviderNative {
        provider: "openai_responses".into(),
        kind: "web_search".into(),
        value: json!({"type": "web_search_preview"}),
    };
    assert_eq!(
        encode_responses_tool(&native_tool).unwrap()["type"],
        json!("web_search_preview")
    );
    let mismatched_tool = ToolDefinition::ProviderNative {
        provider: "openai_chat".into(),
        kind: "custom".into(),
        value: json!({"type": "custom"}),
    };
    assert!(encode_responses_tool(&mismatched_tool).is_err());

    for (wire, expected) in [
        (json!("required"), ToolChoice::Required),
        (json!({"type": "any"}), ToolChoice::Required),
        (json!({"type": "none"}), ToolChoice::None),
        (
            json!({"type": "tool", "name": "lookup"}),
            ToolChoice::Specific(ToolChoiceFunction {
                choice_type: "function".into(),
                function: ToolChoiceFunctionName {
                    name: "lookup".into(),
                },
            }),
        ),
    ] {
        assert_eq!(decode_openai_or_anthropic_tool_choice(&wire), expected);
    }
    let specific = ToolChoice::Specific(ToolChoiceFunction {
        choice_type: "function".into(),
        function: ToolChoiceFunctionName {
            name: "lookup".into(),
        },
    });
    assert_eq!(
        encode_responses_tool_choice(&ToolChoice::None).unwrap(),
        json!("none")
    );
    assert_eq!(
        encode_responses_tool_choice(&specific).unwrap()["name"],
        json!("lookup")
    );
    let native_choice = ToolChoice::ProviderNative(ProviderNativeComponent {
        provider: "openai_responses".into(),
        kind: "mcp".into(),
        value: json!({"type": "mcp"}),
    });
    assert_eq!(
        encode_responses_tool_choice(&native_choice).unwrap()["type"],
        json!("mcp")
    );
    let mismatched_choice = ToolChoice::ProviderNative(ProviderNativeComponent {
        provider: "anthropic_messages".into(),
        kind: "tool".into(),
        value: json!({"type": "tool"}),
    });
    assert!(encode_responses_tool_choice(&mismatched_choice).is_err());
}

// ===================================================================
// Streaming codec tests
// ===================================================================

use nemo_relay_types::codec::streaming::StreamingCodec;

/// Later lifecycle and terminal events cannot replace the first final snapshot.
#[test]
fn openai_responses_streaming_codec_retains_first_terminal_snapshot() {
    for terminal_type in [
        "response.completed",
        "response.failed",
        "response.incomplete",
    ] {
        for later_type in [
            "response.created",
            "response.in_progress",
            "response.completed",
            "response.failed",
            "response.incomplete",
        ] {
            let codec = OpenAIResponsesStreamingCodec::new();
            let mut collector = codec.collector();
            let finalizer = codec.finalizer();
            let mut terminal = full_responses_response();
            terminal["status"] = json!(terminal_type.strip_prefix("response.").unwrap());
            collector(json!({"type": terminal_type, "response": terminal})).unwrap();
            collector(json!({
                "type": later_type,
                "response": {"id": "resp_abc123", "status": "in_progress", "output": [], "usage": null}
            }))
            .unwrap();

            assert_eq!(finalizer(), terminal, "{terminal_type} then {later_type}");
        }
    }
}

#[test]
fn terminal_output_releases_fallback_items_and_ignores_later_items() {
    for event_type in [
        "response.completed",
        "response.failed",
        "response.incomplete",
    ] {
        let mut state = OpenAIResponsesStreamingState::default();
        let item = json!({"type": "message", "content": [{"text": "fallback"}]});
        let item_event =
            json!({"type": "response.output_item.done", "output_index": 0, "item": item});
        state.observe(&item_event);
        assert_eq!(state.items.len(), 1);

        let response = json!({"id": "resp_1", "output": [{"type": "message", "content": [{"text": "final"}]}]});
        state.observe(&json!({"type": event_type, "response": response}));
        assert!(state.items.is_empty());
        state.observe(&item_event);
        assert!(state.items.is_empty());
        assert_eq!(state.finalize(), response);
    }
}

#[test]
fn terminal_snapshots_without_output_keep_accepting_fallback_items() {
    for output in [Json::Null, json!([]), json!({}), json!("invalid")] {
        let mut state = OpenAIResponsesStreamingState::default();
        state.observe(&json!({"type": "response.completed", "response": {"output": output}}));
        let item = json!({"type": "message", "content": [{"text": "fallback"}]});
        state.observe(
            &json!({"type": "response.output_item.done", "output_index": 0, "item": item}),
        );
        assert_eq!(state.items.len(), 1);
        assert_eq!(state.finalize()["output"], json!([item]));
    }
}

/// The end-of-stream check must not depend on the collector having seen the terminal event:
/// middleware between the validated source and the runtime wrapper can drain the source first.
#[tokio::test]
async fn openai_responses_validate_stream_accepts_forwarded_terminal_event_before_collection() {
    use futures_util::StreamExt;

    let created = json!({"type": "response.created", "response": {"status": "in_progress"}});
    let completed = json!({"type": "response.completed", "response": full_responses_response()});
    for (chunks, expect_error) in [
        (vec![created.clone(), completed.clone()], false),
        (vec![created.clone()], true),
    ] {
        let codec = OpenAIResponsesStreamingCodec::new();
        let mut stream = codec.validate_stream(LlmJsonStream::new(futures_util::stream::iter(
            chunks.clone().into_iter().map(Ok),
        )));
        // Drain the source without running the collector, as a prefetching consumer would.
        for expected in &chunks {
            assert_eq!(&stream.next().await.unwrap().unwrap(), expected);
        }
        match stream.next().await {
            None => assert!(
                !expect_error,
                "a missing terminal event must still be reported"
            ),
            Some(Err(error)) => {
                assert!(
                    expect_error,
                    "unexpected error after a forwarded terminal event: {error}"
                );
                assert!(
                    error
                        .to_string()
                        .contains("stream ended before its final response event")
                );
            }
            Some(Ok(extra)) => panic!("unexpected chunk after the source ended: {extra}"),
        }
        assert!(stream.next().await.is_none());
    }
}

#[test]
fn openai_responses_streaming_codec_uses_terminal_snapshot() {
    // Common case: response.completed carries the full final state. Streaming codec emits that
    // verbatim; per-item accumulator is unused.
    let codec = OpenAIResponsesStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    collector(json!({
        "type": "response.created",
        "response": {"id": "resp_1", "model": "gpt-5.5", "status": "in_progress",
                     "output": [], "usage": null}
    }))
    .unwrap();
    collector(json!({
        "type": "response.completed",
        "response": {
            "id": "resp_1",
            "model": "gpt-5.5",
            "status": "completed",
            "output": [
                {"type": "message", "content": [
                    {"type": "output_text", "text": "Hello, world."}
                ]}
            ],
            "usage": {"input_tokens": 10, "output_tokens": 4, "total_tokens": 14}
        }
    }))
    .unwrap();

    let assembled = finalizer();
    let annotated = OpenAIResponsesCodec
        .decode_response(&assembled)
        .expect("assembled response should decode through the existing codec");
    assert_eq!(annotated.id.as_deref(), Some("resp_1"));
    assert_eq!(annotated.model.as_deref(), Some("gpt-5.5"));
    assert_eq!(annotated.finish_reason, Some(FinishReason::Complete));
    assert_eq!(
        annotated.message,
        Some(MessageContent::Text("Hello, world.".to_string()))
    );
    let usage = annotated.usage.as_ref().unwrap();
    assert_eq!(usage.prompt_tokens, Some(10));
    assert_eq!(usage.completion_tokens, Some(4));
}

#[test]
fn openai_responses_streaming_codec_assembles_from_output_item_done_when_terminal_lacks_output() {
    // Schema variant: terminal `response.completed` event omits `output` (or sends empty array).
    // Codec falls back to per-item accumulator populated by output_item.done.
    let codec = OpenAIResponsesStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    collector(json!({
        "type": "response.created",
        "response": {"id": "resp_x", "model": "gpt-5.5", "status": "in_progress", "output": []}
    }))
    .unwrap();
    collector(json!({
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {"type": "message", "content": [
            {"type": "output_text", "text": "Hi from item 0."}
        ]}
    }))
    .unwrap();
    collector(json!({
        "type": "response.output_item.done",
        "output_index": 1,
        "item": {
            "type": "function_call",
            "call_id": "call_42",
            "name": "lookup",
            "arguments": "{\"q\": \"weather\"}"
        }
    }))
    .unwrap();
    collector(json!({
        "type": "response.completed",
        "response": {
            "id": "resp_x",
            "model": "gpt-5.5",
            "status": "completed",
            "usage": {"input_tokens": 5, "output_tokens": 3}
        }
    }))
    .unwrap();

    let assembled = finalizer();
    let annotated = OpenAIResponsesCodec
        .decode_response(&assembled)
        .expect("assembled response should decode");
    assert_eq!(
        annotated.message,
        Some(MessageContent::Text("Hi from item 0.".to_string()))
    );
    let tool_calls = annotated.tool_calls.expect("function call extracted");
    assert_eq!(tool_calls.len(), 1);
    assert_eq!(tool_calls[0].id, "call_42");
    assert_eq!(tool_calls[0].name, "lookup");
    assert_eq!(tool_calls[0].arguments, json!({"q": "weather"}));
}

#[test]
fn openai_responses_streaming_codec_preserves_incomplete_terminal_state() {
    // response.incomplete with `reason: max_output_tokens` should map to FinishReason::Length
    // through the existing decoder. The streaming codec must surface incomplete_details intact.
    let codec = OpenAIResponsesStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    collector(json!({
        "type": "response.incomplete",
        "response": {
            "id": "resp_inc",
            "model": "gpt-5.5",
            "status": "incomplete",
            "incomplete_details": {"reason": "max_output_tokens"},
            "output": [
                {"type": "message", "content": [
                    {"type": "output_text", "text": "partial..."}
                ]}
            ]
        }
    }))
    .unwrap();

    let assembled = finalizer();
    let annotated = OpenAIResponsesCodec
        .decode_response(&assembled)
        .expect("assembled response should decode");
    assert_eq!(annotated.finish_reason, Some(FinishReason::Length));
    assert_eq!(
        annotated.message,
        Some(MessageContent::Text("partial...".to_string()))
    );
}

#[test]
fn openai_responses_streaming_codec_completed_items_do_not_duplicate_deltas() {
    // Completed items replace provisional content; deltas alone never invent an item.
    let codec = OpenAIResponsesStreamingCodec::new();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    collector(json!({
        "type": "response.created",
        "response": {"id": "resp_d", "model": "gpt-5.5", "status": "in_progress", "output": []}
    }))
    .unwrap();
    collector(json!({
        "type": "response.output_text.delta",
        "output_index": 0, "content_index": 0, "delta": "Hel"
    }))
    .unwrap();
    collector(json!({
        "type": "response.output_text.delta",
        "output_index": 0, "content_index": 0, "delta": "lo"
    }))
    .unwrap();
    collector(json!({
        "type": "response.output_item.done",
        "output_index": 0,
        "item": {"type": "message", "content": [
            {"type": "output_text", "text": "Hello"}
        ]}
    }))
    .unwrap();
    collector(json!({
        "type": "response.completed",
        "response": {"id": "resp_d", "model": "gpt-5.5", "status": "completed", "output": []}
    }))
    .unwrap();

    let assembled = finalizer();
    let annotated = OpenAIResponsesCodec
        .decode_response(&assembled)
        .expect("assembled response should decode");
    assert_eq!(
        annotated.message,
        Some(MessageContent::Text("Hello".to_string()))
    );
}

#[test]
fn responses_interrupted_stream_retains_text_refusal_and_partial_tool_inputs() {
    for borrowed in [false, true] {
        let codec = OpenAIResponsesStreamingCodec::new();
        let mut collect = codec.collector();
        let mut collect_ref = codec.borrowed_collector().unwrap();
        for event in [
            json!({"type": "response.created", "response": {"id": "r", "status": "in_progress", "output": []}}),
            json!({"type": "response.output_item.added", "output_index": 0,
                "item": {"type": "message", "id": "m", "role": "assistant", "status": "in_progress", "content": []}}),
            json!({"type": "response.output_item.added", "output_index": 1,
                "item": {"type": "function_call", "id": "f", "call_id": "call_1", "name": "weather", "arguments": ""}}),
            json!({"type": "response.output_item.added", "output_index": 2,
                "item": {"type": "custom_tool_call", "id": "ct", "call_id": "call_2", "name": "render", "input": ""}}),
            json!({"type": "response.content_part.added", "output_index": 0, "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []}}),
            json!({"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "Hel"}),
            json!({"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "lo"}),
            json!({"type": "response.refusal.delta", "output_index": 0, "content_index": 1, "delta": ""}),
            json!({"type": "response.function_call_arguments.delta", "output_index": 1, "delta": "{\"city\":\"Pa"}),
            json!({"type": "response.custom_tool_call_input.delta", "item_id": "ct",
                "output_index": 2, "delta": "plain text "}),
            json!({"type": "response.custom_tool_call_input.delta", "item_id": "ct",
                "output_index": 2, "delta": "to render"}),
        ] {
            if borrowed {
                collect_ref(&event).unwrap();
            } else {
                collect(event).unwrap();
            }
        }
        let aggregate = codec.finalizer()();
        assert_eq!(aggregate["status"], "in_progress");
        assert_eq!(
            aggregate["output"][0]["content"],
            json!([
                {"type": "output_text", "text": "Hello", "annotations": []},
                {"type": "refusal", "refusal": ""}
            ])
        );
        assert_eq!(aggregate["output"][1]["call_id"], "call_1");
        assert_eq!(aggregate["output"][2]["input"], "plain text to render");
        let decoded = OpenAIResponsesCodec.decode_response(&aggregate).unwrap();
        assert_eq!(decoded.response_text().as_deref(), Some("Hello\n"));
        assert_ne!(decoded.finish_reason, Some(FinishReason::Complete));
        let calls = decoded.tool_calls.unwrap();
        assert_eq!(calls[0].name, "weather");
        assert_eq!(calls[0].arguments, json!("{\"city\":\"Pa"));
        assert_eq!(calls[1].name, "render");
        assert_eq!(calls[1].arguments, json!("plain text to render"));
    }
}

#[test]
fn responses_completed_fields_parts_items_and_snapshots_replace_provisional_data() {
    for stage in 0..4 {
        let codec = OpenAIResponsesStreamingCodec::new();
        let mut collect = codec.collector();
        for event in [
            json!({"type": "response.output_item.added", "output_index": 0, "item": {"type": "message", "content": []}}),
            json!({"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "provisional"}),
            json!({"type": "response.output_text.done", "output_index": 0, "content_index": 0, "text": "field"}),
            json!({"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "ignored"}),
        ] {
            collect(event).unwrap();
        }
        if stage >= 1 {
            collect(json!({"type": "response.content_part.done", "output_index": 0, "content_index": 0,
                "part": {"type": "output_text", "text": "part", "annotations": [{"type": "citation"}]}})).unwrap();
            collect(json!({"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "ignored"})).unwrap();
        }
        if stage >= 2 {
            collect(
                json!({"type": "response.output_item.done", "output_index": 0,
                "item": {"type": "message", "content": [{"type": "output_text", "text": "item"}]}}),
            )
            .unwrap();
            collect(
                json!({"type": "response.content_part.done", "output_index": 0, "content_index": 0,
                "part": {"type": "output_text", "text": "ignored"}}),
            )
            .unwrap();
        }
        if stage >= 3 {
            collect(
                json!({"type": "response.completed", "response": {"status": "completed", "output": [
                    {"type": "message", "content": [{"type": "output_text", "text": "snapshot"}]}
                ]}}),
            )
            .unwrap();
            collect(json!({"type": "response.output_item.done", "output_index": 0,
                "item": {"type": "message", "content": [{"type": "output_text", "text": "ignored"}]}})).unwrap();
        }
        let aggregate = codec.finalizer()();
        let decoded = OpenAIResponsesCodec.decode_response(&aggregate).unwrap();
        assert_eq!(
            decoded.response_text().as_deref(),
            Some(["field", "part", "item", "snapshot"][stage])
        );
        if stage == 1 {
            assert_eq!(
                aggregate["output"][0]["content"][0]["annotations"],
                json!([{"type": "citation"}])
            );
        }
    }
}

#[tokio::test]
async fn responses_partial_aggregate_still_fails_missing_terminal_validation() {
    use futures_util::StreamExt;
    let codec = OpenAIResponsesStreamingCodec::new();
    let mut collect = codec.collector();
    let events = [
        json!({"type": "response.output_item.added", "output_index": 0,
            "item": {"type": "message", "content": []}}),
        json!({"type": "response.output_text.delta", "output_index": 0, "content_index": 0, "delta": "partial"}),
    ];
    let mut stream = codec.validate_stream(LlmJsonStream::new(futures_util::stream::iter(
        events.into_iter().map(Ok),
    )));
    for _ in 0..2 {
        collect(stream.next().await.unwrap().unwrap()).unwrap();
    }
    let error = stream.next().await.unwrap().unwrap_err();
    assert!(
        error
            .to_string()
            .contains("before its final response event")
    );
    assert!(stream.next().await.is_none());
    let aggregate = codec.finalizer()();
    let decoded = OpenAIResponsesCodec.decode_response(&aggregate).unwrap();
    assert_eq!(decoded.response_text().as_deref(), Some("partial"));
    assert!(decoded.finish_reason.is_none());
    assert!(decoded.usage.is_none());
}

#[test]
fn responses_completed_refusal_and_tool_inputs_replace_deltas_in_terminal_fallback() {
    let codec = OpenAIResponsesStreamingCodec::new();
    let mut collect = codec.collector();
    for event in [
        json!({"type": "response.output_item.added", "output_index": 0, "item": {"type": "message", "content": []}}),
        json!({"type": "response.refusal.delta", "output_index": 0, "content_index": 0, "delta": "partial"}),
        json!({"type": "response.refusal.done", "output_index": 0, "content_index": 0, "refusal": "no"}),
        json!({"type": "response.refusal.delta", "output_index": 0, "content_index": 0, "delta": "ignored"}),
        json!({"type": "response.output_item.added", "output_index": 1,
            "item": {"type": "function_call", "name": "weather", "call_id": "c", "arguments": ""}}),
        json!({"type": "response.function_call_arguments.delta", "output_index": 1, "delta": "{"}),
        json!({"type": "response.function_call_arguments.done", "output_index": 1, "arguments": "{\"city\":\"Paris\"}"}),
        json!({"type": "response.function_call_arguments.delta", "output_index": 1, "delta": "ignored"}),
        json!({"type": "response.output_item.added", "output_index": 2,
            "item": {"type": "custom_tool_call", "id": "ct", "name": "render", "call_id": "custom", "input": ""}}),
        json!({"type": "response.custom_tool_call_input.delta", "item_id": "ct",
            "output_index": 2, "delta": "draft"}),
        json!({"type": "response.custom_tool_call_input.done", "item_id": "ct",
            "output_index": 2, "input": "final text"}),
        json!({"type": "response.custom_tool_call_input.delta", "item_id": "ct",
            "output_index": 2, "delta": "ignored"}),
        json!({"type": "response.completed", "response": {"status": "completed", "output": []}}),
    ] {
        collect(event).unwrap();
    }
    let aggregate = codec.finalizer()();
    let decoded = OpenAIResponsesCodec.decode_response(&aggregate).unwrap();
    assert_eq!(decoded.response_text().as_deref(), Some("no"));
    let calls = decoded.tool_calls.unwrap();
    assert_eq!(calls[0].arguments, json!({"city": "Paris"}));
    assert_eq!(calls[1].arguments, json!("final text"));
}

#[test]
fn responses_empty_added_item_preserves_snapshot_until_item_done() {
    let snapshot = json!({"type":"message","id":"msg","content":[
        {"type":"output_text","text":"already observed","annotations":[]}
    ]});
    let empty = json!({"type":"message","id":"msg","content":[]});
    for done in [false, true] {
        let codec = OpenAIResponsesStreamingCodec::new();
        let mut collect = codec.collector();
        collect(json!({"type":"response.in_progress","response":{"output":[snapshot]}})).unwrap();
        collect(json!({"type":"response.output_item.added","output_index":0,"item":empty}))
            .unwrap();
        if done {
            collect(json!({"type":"response.output_item.done","output_index":0,"item":empty}))
                .unwrap();
        }
        let expected = if done { &empty } else { &snapshot };
        assert_eq!(&codec.finalizer()()["output"][0], expected);
    }
}

#[test]
fn responses_snapshot_survives_empty_fields_and_sparse_placeholders() {
    let codec = OpenAIResponsesStreamingCodec::new();
    let mut collect = codec.collector();
    let message = json!({"type":"message","content":[{"type":"output_text","text":"keep"}]});
    let call = json!({"type":"function_call","name":"tool","arguments":"original"});
    let placeholder = json!({"type":"message","content":[]});
    collect(json!({"type":"response.in_progress","response":{"output":[message,call]}})).unwrap();
    collect(json!({"type":"response.output_item.added","output_index":0,
        "item":{"type":"message","content":[{"type":"output_text","text":""}]}}))
    .unwrap();
    collect(json!({"type":"response.output_item.added","output_index":1,
        "item":{"type":"function_call","name":"tool","arguments":""}}))
    .unwrap();
    collect(json!({"type":"response.output_item.added","output_index":100,"item":placeholder}))
        .unwrap();
    assert_eq!(
        codec.finalizer()()["output"],
        json!([message, call, placeholder])
    );
}

#[test]
fn responses_partial_items_override_stale_snapshots_without_losing_other_items() {
    let codec = OpenAIResponsesStreamingCodec::new();
    let mut collect = codec.collector();
    collect(
        json!({"type": "response.in_progress", "response": {"status": "in_progress", "output": [
            {"type": "message", "content": [{"type": "output_text", "text": "stale"}]},
            {"type": "reasoning", "summary": []}
        ]}}),
    )
    .unwrap();
    collect(
        json!({"type": "response.output_item.added", "output_index": 0,
        "item": {"type": "message", "content": []}}),
    )
    .unwrap();
    // Sparse indices must not cause a proportional allocation or invent intervening parts.
    collect(json!({"type": "response.output_text.delta", "output_index": 0, "content_index": u64::MAX, "delta": "new"})).unwrap();
    let aggregate = codec.finalizer()();
    assert_eq!(aggregate["output"].as_array().unwrap().len(), 2);
    assert_eq!(
        aggregate["output"][1],
        json!({"type": "reasoning", "summary": []})
    );
    assert_eq!(
        OpenAIResponsesCodec
            .decode_response(&aggregate)
            .unwrap()
            .response_text()
            .as_deref(),
        Some("new")
    );
}

#[test]
fn responses_helpers_cover_invalid_and_provider_edge_values() {
    let codec = OpenAIResponsesCodec;
    for invalid_request in [
        json!({}),
        json!({"input": false}),
        json!({"input": [], "instructions": false}),
    ] {
        assert!(codec.decode(&make_request(invalid_request)).is_err());
    }

    assert!(matches!(
        decode_openai_or_anthropic_tool_choice(&json!({
            "type": "function",
            "function": {"name": "lookup"}
        })),
        ToolChoice::Specific(_)
    ));
    assert_eq!(
        encode_responses_tool_choice(&ToolChoice::Required).unwrap(),
        json!("required")
    );

    let mut object = serde_json::Map::from_iter([("remove".into(), json!(true))]);
    set_or_remove_json(&mut object, "remove", None);
    assert!(!object.contains_key("remove"));
    set_or_remove_json(&mut object, "insert", Some(json!(42)));
    assert_eq!(object["insert"], json!(42));

    assert!(OpenAIResponsesStreamingCodec::default().finalizer()().is_object());
}

#[test]
fn openai_responses_streaming_codec_ignores_incomplete_lifecycle_frames() {
    // Truncated Responses streams can contain envelope events without their
    // optional payload. Treat those frames as no-ops so cache aggregation stays
    // fail-open and never creates a synthetic response or output item.
    let codec = OpenAIResponsesStreamingCodec::default();
    let mut collector = codec.collector();
    let finalizer = codec.finalizer();

    collector(json!({"type": "response.created"})).unwrap();
    collector(json!({"type": "response.output_item.done", "item": {"type": "message"}})).unwrap();
    collector(json!({"type": "response.output_item.done", "output_index": 0})).unwrap();

    assert_eq!(finalizer(), json!({}));
}

#[test]
fn response_decode_preserves_retained_array_validation_and_unknown_fields() {
    let codec = OpenAIResponsesCodec;
    for response in [
        json!({"output": {}}),
        json!({"output": "invalid"}),
        json!([1]),
    ] {
        assert!(codec.decode_response(&response).is_err(), "{response}");
    }
    for response in [json!({}), json!({"output": null})] {
        let decoded = codec.decode_response(&response).unwrap();
        assert!(decoded.message.is_none());
        assert!(!decoded.extra.contains_key("output"));
    }
    let response = json!({
        "output": [{"type": "vendor_extension", "nested": [{"payload": "🦀\nquoted \"text\"", "value": null}]}],
        "vendor_field": {"preserved": [1, true, "yes"]}
    });
    let decoded = codec.decode_response(&response).unwrap();
    assert_eq!(decoded.extra["vendor_field"], response["vendor_field"]);
    assert!(!decoded.extra.contains_key("output"));
    let retained = match decoded.api_specific.unwrap() {
        ApiSpecificResponse::OpenAIResponses { output_items, .. } => output_items,
        other => panic!("unexpected response: {other:?}"),
    };
    assert_eq!(retained.as_ref(), response["output"].as_array());
}

#[test]
fn custom_calls_preserve_provider_ids_and_free_form_input_without_changing_wire_items() {
    let codec = OpenAIResponsesCodec;
    for input in [
        "const r = await tools.exec_command({cmd: 'pwd'}); text(r.output);",
        "{\"looks_like\":\"json\"}",
        "42",
        "",
    ] {
        let call = json!({"type": "custom_tool_call", "id": "ctc-item", "call_id": "call-wrapper", "name": "exec", "input": input, "status": "completed", "caller": {"type": "program", "caller_id": "call-program"}, "namespace": "functions", "future": {"keep": true}});
        let result = json!({"type": "custom_tool_call_output", "id": "ctco-item", "call_id": "call-wrapper", "output": [{"type": "input_text", "text": "done"}], "future": 2});
        let request =
            make_request(json!({"model": "codex", "input": [call.clone(), result.clone()]}));
        let annotation = codec.decode(&request).unwrap();
        assert_eq!(codec.encode(&annotation, &request).unwrap(), request);
        assert!(matches!(
            annotation.messages[0],
            Message::ProviderNative { .. }
        ));
        let portable = custom_tool_message(&annotation.messages[0]).unwrap();
        assert!(
            matches!(portable, Message::ToolCallItem { id, call_id, arguments, .. }
            if id.as_deref() == Some("ctc-item") && call_id == "call-wrapper" && arguments == json!(input))
        );
        let portable = custom_tool_message(&annotation.messages[1]).unwrap();
        assert!(
            matches!(portable, Message::ToolResultItem { call_id, output, .. }
            if call_id == "call-wrapper" && output == result["output"])
        );
        let response = codec
            .decode_response(&json!({"output": [call.clone()]}))
            .unwrap();
        let tool = &response.tool_calls.as_ref().unwrap()[0];
        assert_eq!(tool.id, "call-wrapper");
        assert_eq!(tool.name, "exec");
        assert_eq!(tool.arguments, json!(input));
        let Some(ApiSpecificResponse::OpenAIResponses {
            output_items: Some(items),
            ..
        }) = response.api_specific
        else {
            panic!("raw output items missing")
        };
        assert_eq!(items, vec![call]);
    }
}

#[test]
fn custom_call_projection_does_not_guess_unknown_or_incomplete_provider_shapes() {
    for value in [
        json!({"type": "custom_tool_call", "id": "ctc-only", "name": "exec", "input": "text(1)"}),
        json!({"type": "custom_tool_call", "call_id": "", "name": "exec", "input": "text(1)"}),
        json!({"type": "custom_tool_call", "call_id": "call", "input": "text(1)"}),
        json!({"type": "custom_tool_call", "call_id": "call", "name": "exec", "input": {"cmd": "pwd"}}),
    ] {
        assert!(custom_tool_call_fields(&value).is_none());
        let response = OpenAIResponsesCodec
            .decode_response(&json!({"output": [value]}))
            .unwrap();
        assert!(response.tool_calls.is_none());
    }
    let message = Message::ProviderNative {
        provider: "unknown".into(),
        kind: "custom_tool_call".into(),
        value: json!({"type": "custom_tool_call", "call_id": "call", "name": "exec", "input": "text(1)"}),
    };
    assert!(custom_tool_message(&message).is_none());
}
