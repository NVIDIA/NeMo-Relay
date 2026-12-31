// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for stream in the NeMo Relay core crate.

use super::*;
use nemo_relay_types::codec::response::{FinishReason, Usage};
use serde_json::json;

fn assert_no_top_level_fields(data: &Json, fields: &[&str]) {
    let object = data.as_object().expect("mark data must be an object");
    for field in fields {
        assert!(
            !object.contains_key(*field),
            "unexpected top-level field {field}"
        );
    }
}

#[test]
fn partial_stream_usage_is_not_treated_as_authoritative_without_terminal_evidence() {
    let partial = AnnotatedLlmResponse {
        usage: Some(Usage {
            prompt_tokens: Some(10),
            completion_tokens: Some(2),
            total_tokens: Some(12),
            ..Usage::default()
        }),
        ..AnnotatedLlmResponse::default()
    };
    assert!(!has_authoritative_final_usage(Some(&partial)));

    for finish_reason in [
        FinishReason::Complete,
        FinishReason::Length,
        FinishReason::ToolUse,
        FinishReason::ContentFilter,
    ] {
        let terminal = AnnotatedLlmResponse {
            finish_reason: Some(finish_reason),
            ..partial.clone()
        };
        assert!(has_authoritative_final_usage(Some(&terminal)));
        assert!(has_authoritative_terminal_outcome(Some(&terminal)));
    }

    let failed = AnnotatedLlmResponse {
        finish_reason: Some(FinishReason::Unknown("failed".to_string())),
        ..partial
    };
    assert!(has_authoritative_final_usage(Some(&failed)));
    assert!(!has_authoritative_terminal_outcome(Some(&failed)));
}

#[test]
fn openai_chat_chunk_summary_keeps_only_compact_metadata() {
    let data = llm_chunk_mark_data(
        7,
        &json!({
            "id": "chatcmpl-123",
            "object": "chat.completion.chunk",
            "choices": [{
                "index": 0,
                "delta": {
                    "role": "assistant",
                    "content": "classified text",
                    "tool_calls": [{
                        "index": 0,
                        "function": {"arguments": "{\"secret\":true}"}
                    }]
                },
                "finish_reason": "stop"
            }],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "total_tokens": 14,
                "prompt_tokens_details": {"cached_tokens": 3}
            }
        }),
    );

    assert_eq!(
        data,
        json!({
            "chunk_index": 7,
            "provider": "openai_chat_completions",
            "event_type": "chat.completion.chunk",
            "choice_indices": [0],
            "finish_reasons": [{"choice_index": 0, "finish_reason": "stop"}],
            "usage": {
                "prompt_tokens": 10,
                "completion_tokens": 4,
                "total_tokens": 14,
                "cache_read_tokens": 3
            }
        })
    );
    assert_no_top_level_fields(&data, &["choices", "delta", "content", "tool_calls"]);
    assert!(!data.to_string().contains("classified text"));
    assert!(!data.to_string().contains("secret"));
}

#[test]
fn openai_responses_chunk_summary_omits_response_output_item_and_delta() {
    let delta_data = llm_chunk_mark_data(
        0,
        &json!({
            "type": "response.output_text.delta",
            "output_index": 1,
            "content_index": 2,
            "delta": "classified text"
        }),
    );
    assert_eq!(
        delta_data,
        json!({
            "chunk_index": 0,
            "provider": "openai_responses",
            "event_type": "response.output_text.delta",
            "indices": {"output_index": 1, "content_index": 2}
        })
    );
    assert_no_top_level_fields(&delta_data, &["response", "output", "item", "delta"]);
    assert!(!delta_data.to_string().contains("classified text"));

    let completed_data = llm_chunk_mark_data(
        1,
        &json!({
            "type": "response.completed",
            "response": {
                "status": "completed",
                "output": [{
                    "type": "message",
                    "content": [{"type": "output_text", "text": "classified text"}]
                }],
                "usage": {
                    "input_tokens": 12,
                    "output_tokens": 5,
                    "total_tokens": 17,
                    "input_tokens_details": {"cached_tokens": 8}
                }
            }
        }),
    );
    assert_eq!(
        completed_data,
        json!({
            "chunk_index": 1,
            "provider": "openai_responses",
            "event_type": "response.completed",
            "status": "completed",
            "usage": {
                "prompt_tokens": 12,
                "completion_tokens": 5,
                "total_tokens": 17,
                "cache_read_tokens": 8
            }
        })
    );
    assert_no_top_level_fields(&completed_data, &["response", "output", "item", "delta"]);
    assert!(!completed_data.to_string().contains("classified text"));
}

#[test]
fn anthropic_chunk_summary_omits_content_blocks_and_delta_payloads() {
    let delta_data = llm_chunk_mark_data(
        3,
        &json!({
            "type": "content_block_delta",
            "index": 0,
            "content_block": {"type": "text", "text": "classified text"},
            "delta": {"type": "input_json_delta", "partial_json": "{\"secret\":true}"}
        }),
    );
    assert_eq!(
        delta_data,
        json!({
            "chunk_index": 3,
            "provider": "anthropic_messages",
            "event_type": "content_block_delta",
            "indices": {"index": 0}
        })
    );
    assert_no_top_level_fields(
        &delta_data,
        &["content_block", "delta", "text", "partial_json"],
    );
    assert!(!delta_data.to_string().contains("classified text"));
    assert!(!delta_data.to_string().contains("secret"));

    let usage_data = llm_chunk_mark_data(
        4,
        &json!({
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": null},
            "usage": {
                "input_tokens": 100,
                "output_tokens": 5,
                "cache_read_input_tokens": 11,
                "cache_creation_input_tokens": 2
            }
        }),
    );
    assert_eq!(
        usage_data,
        json!({
            "chunk_index": 4,
            "provider": "anthropic_messages",
            "event_type": "message_delta",
            "stop_reason": "end_turn",
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 5,
                "total_tokens": 105,
                "cache_read_tokens": 11,
                "cache_write_tokens": 2
            }
        })
    );
}

#[test]
fn unknown_chunk_summary_only_records_receipt() {
    let data = llm_chunk_mark_data(
        2,
        &json!({
            "delta": "classified text",
            "choices": [{"index": 0, "delta": {"content": "still unknown"}}],
            "response": {"output": [{"item": {"text": "secret"}}]}
        }),
    );

    assert_eq!(data, json!({"chunk_index": 2, "provider": "unknown"}));
}

#[test]
fn chunks_with_new_output_are_recognized() {
    let chat = |delta: Json| json!({"choices": [{"index": 0, "delta": delta}]});
    let responses_item = |item: Json| json!({"type": "response.output_item.done", "item": item});
    let gemini = |part: Json| json!({"candidates": [{"index": 0, "content": {"parts": [part]}}]});
    for chunk in [
        // OpenAI Chat
        chat(json!({"role": "assistant", "content": "Hi"})),
        chat(json!({"content": [{"type": "text", "text": "Hi"}]})),
        chat(json!({"content": null, "refusal": "No"})),
        chat(json!({"reasoning_content": "First"})),
        chat(json!({"content": "", "reasoning": "First"})),
        chat(json!({"reasoning_details": [{"type": "reasoning.text", "text": "First"}]})),
        chat(json!({"reasoning_details": [{"type": "reasoning.summary", "summary": "First"}]})),
        chat(json!({"reasoning_details": [{"type": "reasoning.encrypted", "data": "eyJl"}]})),
        chat(json!({"thinking_blocks": [{"type": "redacted_thinking", "data": "EmwK"}]})),
        chat(json!({"tool_calls": [{"id": "call_1", "function": {"name": "f", "arguments": ""}}]})),
        chat(json!({"tool_calls": [{"function": {"arguments": "{"}}]})),
        chat(json!({"tool_calls": [{"id": "call_1", "custom": {"name": "f", "input": ""}}]})),
        chat(json!({"function_call": {"name": "f", "arguments": ""}})),
        chat(json!({"audio": {"id": "audio_1", "transcript": "Hi"}})),
        chat(json!({"audio": {"id": "audio_1", "data": "aQ=="}})),
        chat(json!({"images": [{"type": "image_url", "image_url": {"url": "data:,"}}]})),
        json!({"object": "text_completion", "choices": [{"index": 0, "text": "Hi"}]}),
        // OpenAI Responses
        json!({"type": "response.output_text.delta", "delta": "Hi"}),
        json!({"type": "response.refusal.delta", "delta": "No"}),
        json!({"type": "response.reasoning_summary_text.delta", "delta": "First"}),
        json!({"type": "response.function_call_arguments.delta", "delta": "{"}),
        json!({"type": "response.shell_call_command.added", "command": "ls"}),
        json!({"type": "response.image_generation_call.partial_image",
            "partial_image_b64": "aQ=="}),
        responses_item(json!({"type": "message", "content": [{"refusal": "No"}]})),
        responses_item(json!({"type": "output_text", "text": "Hi"})),
        responses_item(json!({"type": "reasoning", "encrypted_content": "gAAA", "summary": []})),
        responses_item(json!({"type": "reasoning", "summary": [{"text": "First"}]})),
        responses_item(json!({"type": "reasoning", "summary": [], "content": [{"text": "First"}]})),
        responses_item(json!({"type": "reasoning", "summary": [], "text": "First"})),
        responses_item(json!({"type": "function_call", "name": "f", "arguments": ""})),
        responses_item(json!({"type": "custom_tool_call", "name": "f", "input": ""})),
        responses_item(json!({"type": "tool_search_call", "arguments": {"query": "f"}})),
        responses_item(json!({"type": "web_search_call", "action": {"query": "f"}})),
        responses_item(json!({"type": "local_shell_call", "action": {"command": ["ls"]}})),
        responses_item(json!({"type": "computer_call", "action": {"type": "screenshot"}})),
        responses_item(json!({"type": "computer_call", "actions": [{"type": "screenshot"}]})),
        responses_item(json!({"type": "code_interpreter_call", "code": "1"})),
        responses_item(json!({"type": "apply_patch_call", "operation": {"path": "a.txt"}})),
        responses_item(json!({"type": "file_search_call", "queries": ["f"]})),
        responses_item(json!({"type": "image_generation_call", "result": "aQ=="})),
        json!({"type": "response.completed", "response": {"output": [
            {"type": "message", "content": [{"type": "output_text", "text": "Hi"}]}
        ]}}),
        // Anthropic Messages
        json!({"type": "content_block_start",
            "content_block": {"type": "tool_use", "id": "toolu_1", "name": "f", "input": {}}}),
        json!({"type": "content_block_start",
            "content_block": {"type": "redacted_thinking", "data": "EmwK"}}),
        json!({"type": "content_block_start", "content_block": {"type": "text", "text": "Hi"}}),
        json!({"type": "content_block_start",
            "content_block": {"type": "thinking", "thinking": "First", "signature": ""}}),
        json!({"type": "content_block_delta", "delta": {"type": "text_delta", "text": "Hi"}}),
        json!({"type": "content_block_delta",
            "delta": {"type": "thinking_delta", "thinking": "First"}}),
        json!({"type": "content_block_delta",
            "delta": {"type": "input_json_delta", "partial_json": "{"}}),
        // Gemini generateContent
        gemini(json!({"text": "Hi"})),
        gemini(json!({"text": "First", "thought": true})),
        gemini(json!({"functionCall": {"name": "f", "args": {}}})),
        gemini(json!({"function_call": {"name": "f", "args": {}}})),
        gemini(json!({"toolCall": {"toolType": "URL_CONTEXT", "args": {"urls": ["https://x"]}}})),
        gemini(json!({"tool_call": {"tool_type": "URL_CONTEXT", "args": {}}})),
        gemini(json!({"fileData": {"mimeType": "image/png", "fileUri": "gs://b/i.png"}})),
        gemini(json!({"file_data": {"mime_type": "image/png", "file_uri": "gs://b/i.png"}})),
        gemini(json!({"inlineData": {"mimeType": "image/png", "data": "aQ=="}})),
        gemini(json!({"inline_data": {"mime_type": "image/png", "data": "aQ=="}})),
        gemini(json!({"executableCode": {"language": "PYTHON", "code": "1"}})),
        gemini(json!({"executable_code": {"language": "PYTHON", "code": "1"}})),
        // Google ADK
        json!({"content": {"parts": [{"text": "Hi"}], "role": "model"}, "partial": true}),
        // OCI Generative AI
        json!({"index": 0, "message": {"content": [{"type": "TEXT", "text": "Hi"}]}}),
        json!({"index": 0, "message": {"content": [{"type": "THINKING", "thinking": "First"}]}}),
        json!({"index": 0, "message": {"content": null, "reasoningContent": "First"}}),
        json!({"index": 0, "message": {"content": [], "toolCalls": [{"id": "1", "name": "f"}]}}),
        json!({"index": 0, "message": {"content": [], "toolCalls": [{"arguments": "{"}]}}),
        json!({"message": {"content": [], "toolCalls": [{"id": "1", "function": {"name": "f"}}]}}),
        json!({"apiFormat": "COHEREV2", "message": {"content": [], "toolPlan": "First"}}),
        json!({"apiFormat": "COHERE", "text": "Hi"}),
        json!({"chatResponse": {"apiFormat": "GENERIC", "choices": [
            {"index": 0, "message": {"content": [{"type": "TEXT", "text": "Hi"}]}}
        ]}}),
        // Formats that Relay cannot read
        json!({"token": "Hi"}),
        json!({"type": "text-delta", "text": "Hi", "usage": {"output_tokens": 1}}),
        json!({"token": "Hi", "finishReason": "stop"}),
        json!({"message": {"answer": "Hi"}}),
        json!({"message": {"role": "assistant", "content": "", "thinking": "First"}}),
        json!("Hi"),
    ] {
        assert!(chunk_has_output(&chunk), "{chunk}");
    }
}

#[test]
fn chunks_without_new_output_are_recognized() {
    let chat = |delta: Json| json!({"choices": [{"index": 0, "delta": delta}]});
    let responses = |event_type: &str| {
        json!({"type": event_type, "response": {
            "output": [], "text": {"format": {"type": "text"}}, "reasoning": {"effort": "low"}
        }})
    };
    let responses_item = |item: Json| json!({"type": "response.output_item.added", "item": item});
    let gemini = |part: Json| json!({"candidates": [{"index": 0, "content": {"parts": [part]}}]});
    for chunk in [
        // OpenAI Chat
        chat(json!({"role": "assistant", "content": "", "refusal": null, "tool_calls": null})),
        chat(json!({"tool_calls": [{"id": "call_1", "function": {"name": "", "arguments": ""}}]})),
        chat(json!({"audio": {"id": "audio_1", "expires_at": 1}})),
        chat(
            json!({"content": [{"type": "thinking", "thinking": [{"type": "text", "text": ""}]}]}),
        ),
        chat(json!({"reasoning_details": [{"type": "reasoning.text", "signature": "EqQB"}]})),
        json!({"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
        json!({"choices": [{"index": 0, "content_filter_results": {"hate": {"filtered": false}}}]}),
        json!({"object": "", "choices": [], "prompt_filter_results": [{"prompt_index": 0}]}),
        json!({"object": "chat.completion.chunk", "choices": [], "usage": {"total_tokens": 1}}),
        json!({"error": {"code": "server_error", "message": "failed"}}),
        // OpenAI Responses
        responses("response.created"),
        responses("response.in_progress"),
        responses("response.completed"),
        responses_item(json!({"type": "message", "role": "assistant", "content": []})),
        responses_item(json!({"type": "reasoning", "id": "rs_1", "summary": []})),
        responses_item(json!({"type": "reasoning", "encrypted_content": "gAAA", "summary": []})),
        responses_item(
            json!({"type": "web_search_call", "action": {"type": "search", "query": ""}}),
        ),
        responses_item(json!({"type": "local_shell_call",
            "action": {"type": "exec", "command": [], "env": {}}})),
        responses_item(json!({"type": "computer_call", "actions": [], "status": "in_progress"})),
        responses_item(json!({"type": "image_generation_call", "action": "generate"})),
        responses_item(json!({"type": "mcp_list_tools", "tools": [{"name": "f"}]})),
        responses_item(json!({"type": "function_call_output", "name": "f", "output": "Hi"})),
        json!({"type": "response.content_part.added", "part": {"type": "output_text", "text": ""}}),
        json!({"type": "response.output_text.delta", "delta": ""}),
        json!({"type": "response.web_search_call.searching", "item_id": "ws_1"}),
        json!({"type": "codex.rate_limits", "plan_type": "plus", "rate_limits": {}}),
        json!({"type": "keepalive", "sequence_number": 5}),
        json!({"type": "error", "code": "server_error", "message": "failed"}),
        // Anthropic Messages
        json!({"type": "message_start", "message": {"id": "msg_1", "content": [], "usage": {}}}),
        json!({"type": "ping"}),
        json!({"type": "vertex_event", "usage": {"input_tokens": 15, "output_tokens": 2}}),
        json!({"type": "content_block_start", "content_block": {"type": "text", "text": ""}}),
        json!({"type": "content_block_start",
            "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
        json!({"type": "content_block_delta",
            "delta": {"type": "signature_delta", "signature": "EqQB"}}),
        json!({"type": "content_block_stop", "index": 0}),
        json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {}}),
        json!({"type": "message_stop", "amazon-bedrock-invocationMetrics": {"inputTokenCount": 1}}),
        // Gemini generateContent
        gemini(json!({"text": ""})),
        gemini(json!({"text": "", "thoughtSignature": "EqQB"})),
        gemini(json!({"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "1"}})),
        json!({"candidates": [{"index": 0, "finishReason": "STOP"}]}),
        json!({"promptFeedback": {"blockReason": "SAFETY"}, "modelVersion": "gemini"}),
        json!({"prompt_feedback": {"block_reason": "SAFETY"}, "model_version": "gemini"}),
        json!({"usageMetadata": {"totalTokenCount": 1}, "responseId": "1"}),
        // Google ADK
        json!({"content": {"parts": [{"text": ""}], "role": "model"}, "partial": true}),
        json!({"error_code": "SAFETY", "partial": true, "model_version": "gemini"}),
        // OCI Generative AI
        json!({"index": 0, "message": {"role": "ASSISTANT", "content": null}}),
        json!({"index": 0, "message": {"content": [{"type": "TEXT", "text": ""}]}}),
        json!({"modelId": "cohere.command", "chatResponse": {"apiFormat": "COHERE", "text": ""}}),
        json!({"apiFormat": "COHERE", "text": "", "finishReason": "COMPLETE"}),
        json!({"finishReason": "max_tokens", "serviceTier": "default"}),
        json!({"usage": {"totalTokens": 1}, "pad": "aaaa"}),
    ] {
        assert!(!chunk_has_output(&chunk), "{chunk}");
    }
}
