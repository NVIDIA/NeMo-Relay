// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use nemo_relay_types::{Json, codec::traits::LlmResponseCodec};

/// Return whether a raw chunk carries new model output: text, a refusal, reasoning, audio, an
/// image, or a tool-call name or arguments.
///
/// Time to first chunk stops at the first such chunk. Start events and events with only roles, IDs,
/// signatures, usage, status, errors, or end markers do not count.
pub fn chunk_has_output(codec: Option<&dyn LlmResponseCodec>, raw_chunk: &Json) -> bool {
    if let Some(output) = codec.and_then(|codec| codec.chunk_has_output(raw_chunk)) {
        return output;
    }
    // Managed callbacks can supply raw events without registering a response codec.
    // OCI can wrap an event in a `chatResponse` envelope.
    let chunk = raw_chunk.get("chatResponse").unwrap_or(raw_chunk);
    let has = |field: &str| chunk.get(field).is_some();
    match chunk["type"].as_str() {
        // Codex adds its own `codex.` status events to a Responses stream.
        Some(event_type)
            if event_type.starts_with("response.") || event_type.starts_with("codex.") =>
        {
            openai_responses_event_has_output(chunk)
        }
        Some("content_block_start") => has_text(
            &chunk["content_block"],
            &["text", "thinking", "data", "name"],
        ),
        Some("content_block_delta") => {
            has_text(&chunk["delta"], &["text", "thinking", "partial_json"])
        }
        Some(
            "message_start" | "content_block_stop" | "message_delta" | "message_stop" | "ping"
            | "keepalive" | "error",
        ) => false,
        _ if has("choices") => any_item(&chunk["choices"], choice_has_output),
        // Gemini omits `candidates` when a chunk has only usage or a blocked prompt.
        _ if has("candidates")
            || has("usageMetadata")
            || has("promptFeedback")
            || has("prompt_feedback") =>
        {
            any_item(&chunk["candidates"], gemini_candidate_has_output)
        }
        // A Google ADK response is one candidate, or an error code when it has no content.
        _ if chunk["content"].get("parts").is_some() || chunk["error_code"].is_string() => {
            gemini_candidate_has_output(chunk)
        }
        // OCI streams one bare choice per event.
        _ if has("apiFormat")
            || chunk["message"].get("content").is_some()
            || chunk["message"]["role"] == "ASSISTANT" =>
        {
            choice_has_output(chunk)
        }
        // Relay cannot read other formats, so count any chunk that has more than these fields.
        _ => chunk.as_object().is_none_or(|fields| {
            fields.keys().any(|field| {
                !matches!(
                    field.as_str(),
                    "cache_metadata"
                        | "citation_metadata"
                        | "custom_metadata"
                        | "error"
                        | "error_code"
                        | "error_message"
                        | "finishReason"
                        | "finish_reason"
                        | "grounding_metadata"
                        | "interaction_id"
                        | "model_version"
                        | "pad"
                        | "partial"
                        | "provider_reported"
                        | "serviceTier"
                        | "type"
                        | "usage"
                        | "usage_metadata"
                )
            })
        }),
    }
}

/// Chat puts output in `delta`, OCI in `message`, and Completions and OCI Cohere in the choice.
fn choice_has_output(choice: &Json) -> bool {
    let message = choice
        .get("delta")
        .or_else(|| choice.get("message"))
        .unwrap_or(choice);
    let content = &message["content"];
    let tool_calls = message.get("tool_calls").unwrap_or(&message["toolCalls"]);
    content.as_str().is_some_and(|text| !text.is_empty())
        || any_item(content, |part| has_text(part, &["text", "thinking"]))
        || any_item(tool_calls, |call| {
            has_text(call, &["name", "arguments", "function", "custom"])
        })
        // Some gateways, such as OpenRouter, can send reasoning only in these lists.
        || ["reasoning_details", "thinking_blocks"].iter().any(|list| {
            any_item(&message[*list], |part| has_text(part, &["text", "summary", "data", "thinking"]))
        })
        || has_text(&message["audio"], &["data", "transcript"])
        || has_text(
            message,
            &[
                "text",
                "refusal",
                "reasoning",
                "reasoning_content",
                "reasoningContent",
                "thinking",
                "toolPlan",
                "function_call",
                "images",
            ],
        )
}

fn openai_responses_event_has_output(event: &Json) -> bool {
    // A reasoning item can start with encrypted content, but it may be incomplete until the item is done.
    let reasoning_start =
        event["type"] == "response.output_item.added" && event["item"]["type"] == "reasoning";
    let finalized = match event["type"].as_str() {
        Some("response.output_text.done") => has_text(event, &["text"]),
        Some("response.refusal.done") => has_text(event, &["refusal"]),
        Some("response.function_call_arguments.done") => has_text(event, &["arguments"]),
        Some("response.custom_tool_call_input.done") => has_text(event, &["input"]),
        Some("response.content_part.added" | "response.content_part.done") => {
            has_text(&event["part"], &["text", "refusal"])
        }
        _ => false,
    };
    finalized || has_text(event, &["command", "delta", "partial_image_b64"])
        || (!reasoning_start && openai_responses_item_has_output(&event["item"]))
        // Without deltas, the final response is the first event with output.
        || any_item(&event["response"]["output"], openai_responses_item_has_output)
}

fn openai_responses_item_has_output(item: &Json) -> bool {
    let has_part =
        |field: &str| any_item(&item[field], |part| has_text(part, &["text", "refusal"]));
    match item["type"].as_str() {
        Some("message") => has_part("content"),
        Some("reasoning") => {
            has_text(item, &["encrypted_content", "text"])
                || has_part("summary")
                || has_part("content")
        }
        Some("image_generation_call") => has_text(item, &["result"]),
        // A computer action such as a screenshot can have nothing but a type.
        Some("computer_call") => {
            item["action"].is_object() || any_item(&item["actions"], Json::is_object)
        }
        // A tool result is not model output, although some name the tool.
        Some(item_type) if item_type.ends_with("_output") => false,
        _ => has_text(
            item,
            &[
                "text",
                "name",
                "arguments",
                "action",
                "code",
                "operation",
                "queries",
            ],
        ),
    }
}

/// Gemini sends camelCase part names. Python SDK dumps and Google ADK use snake_case.
fn gemini_candidate_has_output(candidate: &Json) -> bool {
    any_item(&candidate["content"]["parts"], |part| {
        has_text(
            part,
            &[
                "text",
                "functionCall",
                "function_call",
                "toolCall",
                "tool_call",
                "inlineData",
                "inline_data",
                "fileData",
                "file_data",
                "executableCode",
                "executable_code",
            ],
        )
    })
}

fn any_item(items: &Json, predicate: impl Fn(&Json) -> bool) -> bool {
    items
        .as_array()
        .is_some_and(|items| items.iter().any(predicate))
}

/// Return whether any of `fields` holds a non-empty string at any depth. A `type` tag is not output.
fn has_text(object: &Json, fields: &[&str]) -> bool {
    fn holds_text(value: &Json) -> bool {
        match value {
            Json::String(text) => !text.is_empty(),
            Json::Array(values) => values.iter().any(holds_text),
            Json::Object(values) => values
                .iter()
                .any(|(field, value)| field != "type" && holds_text(value)),
            _ => false,
        }
    }
    fields.iter().any(|field| holds_text(&object[*field]))
}

#[cfg(test)]
#[path = "../tests/unit/stream_output_tests.rs"]
mod tests;
