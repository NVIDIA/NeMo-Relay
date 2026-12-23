// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::{Map, Value as Json};

use crate::resolve::ProviderSurface;
use nemo_relay_types::codec::request::{ContentPart, MessageContent};
use nemo_relay_types::codec::response::{AnnotatedLlmResponse, FinishReason, ResponseToolCall};

#[derive(Clone, Copy)]
pub(super) struct ResponseFields {
    id: bool,
    model: bool,
    message: bool,
    finish_reason: bool,
    tool_calls: bool,
}

impl ResponseFields {
    pub(super) fn between(before: &AnnotatedLlmResponse, after: &AnnotatedLlmResponse) -> Self {
        Self {
            id: before.id != after.id,
            model: before.model != after.model,
            message: before.message != after.message,
            finish_reason: before.finish_reason != after.finish_reason,
            tool_calls: before.tool_calls != after.tool_calls,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum BuiltinCodecName {
    OpenAIChat,
    OpenAIResponses,
    AnthropicMessages,
    OCIGenAI,
    GeminiGenerateContent,
}

impl BuiltinCodecName {
    pub(crate) fn from_provider_surface(surface: ProviderSurface) -> Self {
        match surface {
            ProviderSurface::OpenAIChat => Self::OpenAIChat,
            ProviderSurface::OpenAIResponses => Self::OpenAIResponses,
            ProviderSurface::AnthropicMessages => Self::AnthropicMessages,
            ProviderSurface::OCIGenAI => Self::OCIGenAI,
            ProviderSurface::GeminiGenerateContent => Self::GeminiGenerateContent,
        }
    }

    pub(super) fn overlay_response_fields(
        self,
        payload: Json,
        annotated: &AnnotatedLlmResponse,
        fields: ResponseFields,
    ) -> Json {
        match self {
            Self::OpenAIChat => overlay_openai_chat_response(payload, annotated, fields),
            Self::OpenAIResponses => overlay_openai_responses_response(payload, annotated, fields),
            Self::AnthropicMessages => overlay_anthropic_response(payload, annotated, fields),
            Self::OCIGenAI => overlay_oci_genai_response(payload, annotated, fields),
            Self::GeminiGenerateContent => overlay_gemini_response(payload, annotated, fields),
        }
    }
}

fn gemini_message_parts_for_overlay(message: Option<&MessageContent>) -> Option<Vec<Json>> {
    let MessageContent::Parts(parts) = message? else {
        return None;
    };
    Some(
        parts
            .iter()
            .filter_map(|part| match part {
                ContentPart::Text { text, extra } => {
                    let mut obj = extra.clone();
                    obj.insert("text".into(), Json::String(text.clone()));
                    Some(Json::Object(obj))
                }
                ContentPart::ProviderNative {
                    provider, value, ..
                } if provider == "gemini" => Some(value.clone()),
                ContentPart::ImageUrl { .. }
                | ContentPart::Image { .. }
                | ContentPart::Audio { .. }
                | ContentPart::File { .. }
                | ContentPart::Refusal { .. }
                | ContentPart::ToolUse { .. }
                | ContentPart::ToolResult { .. }
                | ContentPart::ProviderNative { .. } => None,
            })
            .collect(),
    )
}

fn overlay_gemini_response(
    mut payload: Json,
    annotated: &AnnotatedLlmResponse,
    fields: ResponseFields,
) -> Json {
    let Some(root) = payload.as_object_mut() else {
        return payload;
    };

    if fields.id {
        set_optional_string_field(root, "responseId", annotated.id.as_deref());
    }
    if fields.model {
        set_optional_string_field(root, "modelVersion", annotated.model.as_deref());
    }

    let Some(candidate) = root
        .get_mut("candidates")
        .and_then(Json::as_array_mut)
        .and_then(|arr| arr.first_mut())
        .and_then(Json::as_object_mut)
    else {
        return payload;
    };

    // finishReason is NOT overlaid here.  The normalized FinishReason::ToolUse can
    // originate from STOP + functionCall parts, so re-emitting it as TOOL_CODE would
    // corrupt a response that the API legitimately sent as STOP.  The raw provider
    // value is already correct and must be preserved.

    let Some(parts) = candidate
        .get_mut("content")
        .and_then(Json::as_object_mut)
        .and_then(|c| c.get_mut("parts"))
        .and_then(Json::as_array_mut)
    else {
        return payload;
    };

    if fields.message {
        overlay_gemini_message_parts(parts, annotated.message.as_ref());
    }

    // Overlay functionCall parts.
    if fields.tool_calls {
        overlay_gemini_tool_calls(parts, annotated.tool_calls.as_deref());
    }

    payload
}

fn overlay_gemini_message_parts(parts: &mut Vec<Json>, message: Option<&MessageContent>) {
    if let Some(message_parts) = gemini_message_parts_for_overlay(message) {
        let mut sanitized = message_parts.into_iter();
        parts.retain_mut(|part| {
            if part.get("thought").and_then(Json::as_bool) == Some(true)
                || part.get("functionCall").is_some()
            {
                return true;
            }
            let Some(next) = sanitized.next() else {
                return false;
            };
            *part = next;
            true
        });
        parts.extend(sanitized);
        return;
    }

    let message_text = joined_message_text(message, None);
    let mut wrote_text = false;
    parts.retain_mut(|part| {
        if part.get("text").is_none() || part.get("thought").and_then(Json::as_bool) == Some(true) {
            return true;
        }
        let Some(part) = part.as_object_mut() else {
            return false;
        };
        let Some(text) = message_text.as_deref() else {
            return false;
        };
        if wrote_text {
            return false;
        }
        set_optional_string_field(part, "text", Some(text));
        wrote_text = true;
        true
    });
}

fn overlay_gemini_tool_calls(parts: &mut Vec<Json>, tool_calls: Option<&[ResponseToolCall]>) {
    let Some(tool_calls) = tool_calls else {
        parts.retain(|part| {
            part.as_object()
                .map(|object| !object.contains_key("functionCall"))
                .unwrap_or(true)
        });
        return;
    };

    let mut sanitized = tool_calls.iter();
    parts.retain_mut(|part| {
        let Some(function_call) = part
            .as_object_mut()
            .and_then(|object| object.get_mut("functionCall"))
            .and_then(Json::as_object_mut)
        else {
            return true;
        };
        let Some(call) = sanitized.next() else {
            return false;
        };
        if function_call.contains_key("id") {
            set_optional_string_field(function_call, "id", Some(call.id.as_str()));
        }
        set_optional_string_field(function_call, "name", Some(call.name.as_str()));
        function_call.insert("args".into(), call.arguments.clone());
        true
    });
}

fn overlay_openai_chat_response(
    mut payload: Json,
    annotated: &AnnotatedLlmResponse,
    fields: ResponseFields,
) -> Json {
    let Some(root) = payload.as_object_mut() else {
        return payload;
    };
    if fields.id {
        set_optional_string_field(root, "id", annotated.id.as_deref());
    }
    if fields.model {
        set_optional_string_field(root, "model", annotated.model.as_deref());
    }

    let Some(choice) = root
        .get_mut("choices")
        .and_then(Json::as_array_mut)
        .and_then(|choices| choices.first_mut())
        .and_then(Json::as_object_mut)
    else {
        return payload;
    };

    if fields.finish_reason {
        set_optional_string_field(
            choice,
            "finish_reason",
            annotated
                .finish_reason
                .as_ref()
                .map(openai_chat_finish_reason),
        );
    }

    let Some(message) = choice.get_mut("message").and_then(Json::as_object_mut) else {
        return payload;
    };
    if fields.message {
        let text = joined_message_text(annotated.message.as_ref(), Some("text"));
        let refusal = joined_message_text(annotated.message.as_ref(), Some("refusal"));
        set_optional_string_field(message, "content", text.as_deref());
        if message.contains_key("refusal") || refusal.is_some() {
            set_optional_string_field(message, "refusal", refusal.as_deref());
        }
    }
    if fields.tool_calls {
        overlay_openai_chat_tool_calls(message, annotated.tool_calls.as_deref());
    }
    payload
}

fn overlay_openai_responses_response(
    mut payload: Json,
    annotated: &AnnotatedLlmResponse,
    fields: ResponseFields,
) -> Json {
    let Some(root) = payload.as_object_mut() else {
        return payload;
    };
    if fields.id {
        set_optional_string_field(root, "id", annotated.id.as_deref());
    }
    if fields.model {
        set_optional_string_field(root, "model", annotated.model.as_deref());
    }
    if fields.finish_reason {
        set_optional_string_field(
            root,
            "status",
            annotated
                .finish_reason
                .as_ref()
                .map(openai_responses_status),
        );
    }

    let message_text = joined_message_text(annotated.message.as_ref(), Some("text"));
    if fields.message && root.contains_key("output_text") {
        set_optional_string_field(root, "output_text", message_text.as_deref());
    }
    if let Some(items) = root.get_mut("output").and_then(Json::as_array_mut) {
        if fields.message {
            let has_refusal = items
                .iter()
                .filter(|item| item.get("type").and_then(Json::as_str) == Some("message"))
                .filter_map(|item| item.get("content").and_then(Json::as_array))
                .flatten()
                .any(|block| block.get("type").and_then(Json::as_str) == Some("refusal"));
            if matches!(annotated.message, Some(MessageContent::Parts(_))) || has_refusal {
                overlay_structured_output_blocks(items, annotated.message.as_ref());
            } else {
                overlay_output_text_blocks(items, message_text);
            }
        }
        if fields.tool_calls {
            overlay_openai_responses_tool_calls(items, annotated.tool_calls.as_deref());
        }
    }
    payload
}

fn overlay_anthropic_response(
    mut payload: Json,
    annotated: &AnnotatedLlmResponse,
    fields: ResponseFields,
) -> Json {
    let Some(root) = payload.as_object_mut() else {
        return payload;
    };
    if fields.id {
        set_optional_string_field(root, "id", annotated.id.as_deref());
    }
    if fields.model {
        set_optional_string_field(root, "model", annotated.model.as_deref());
    }
    if fields.finish_reason {
        set_optional_string_field(
            root,
            "stop_reason",
            annotated.finish_reason.as_ref().map(anthropic_stop_reason),
        );
    }

    if let Some(blocks) = root.get_mut("content").and_then(Json::as_array_mut) {
        if fields.message {
            overlay_anthropic_text_blocks(
                blocks,
                joined_message_text(annotated.message.as_ref(), None),
            );
        }
        if fields.tool_calls {
            overlay_anthropic_tool_calls(blocks, annotated.tool_calls.as_deref());
        }
    }
    payload
}

fn overlay_oci_genai_response(
    mut payload: Json,
    annotated: &AnnotatedLlmResponse,
    fields: ResponseFields,
) -> Json {
    let Some(root) = payload.as_object_mut() else {
        return payload;
    };
    if fields.model && root.contains_key("modelId") {
        set_optional_string_field(root, "modelId", annotated.model.as_deref());
    }
    if root.get("chatResponse").is_some_and(Json::is_object) {
        if let Some(chat_response) = root.get_mut("chatResponse").and_then(Json::as_object_mut) {
            overlay_oci_chat_response(chat_response, annotated, fields);
        }
    } else {
        overlay_oci_chat_response(root, annotated, fields);
    }
    payload
}

fn overlay_oci_chat_response(
    chat_response: &mut Map<String, Json>,
    annotated: &AnnotatedLlmResponse,
    fields: ResponseFields,
) {
    let api_format = chat_response
        .get("apiFormat")
        .and_then(Json::as_str)
        .unwrap_or("GENERIC")
        .to_uppercase();

    if api_format == "COHERE" {
        if fields.message {
            set_optional_string_field(
                chat_response,
                "text",
                joined_message_text(annotated.message.as_ref(), None).as_deref(),
            );
        }
        if fields.finish_reason {
            set_optional_string_field(
                chat_response,
                "finishReason",
                annotated
                    .finish_reason
                    .as_ref()
                    .map(oci_cohere_finish_reason),
            );
        }
        if fields.tool_calls {
            overlay_oci_cohere_tool_calls(chat_response, annotated.tool_calls.as_deref());
        }
        return;
    }

    if api_format == "COHEREV2" {
        // COHEREV2 carries a single root-level assistant `message` (typed
        // content parts, nested-function tool calls) instead of `choices`.
        if fields.finish_reason {
            set_optional_string_field(
                chat_response,
                "finishReason",
                annotated
                    .finish_reason
                    .as_ref()
                    .map(oci_cohere_v2_finish_reason),
            );
        }
        let Some(message) = chat_response
            .get_mut("message")
            .and_then(Json::as_object_mut)
        else {
            return;
        };
        overlay_oci_message(message, annotated, fields);
        return;
    }

    let Some(choices) = chat_response
        .get_mut("choices")
        .and_then(Json::as_array_mut)
    else {
        return;
    };
    // The normalized annotation models a single choice; any additional raw
    // choices have no sanitized counterpart and would leak unredacted data.
    if fields.message || fields.tool_calls {
        choices.truncate(1);
    }
    let Some(choice) = choices.first_mut().and_then(Json::as_object_mut) else {
        return;
    };
    if fields.finish_reason {
        set_optional_string_field(
            choice,
            "finishReason",
            annotated
                .finish_reason
                .as_ref()
                .map(oci_generic_finish_reason),
        );
    }
    let Some(message) = choice.get_mut("message").and_then(Json::as_object_mut) else {
        return;
    };
    overlay_oci_message(message, annotated, fields);
}

/// Sanitize an OCI assistant message: typed TEXT parts or a bare string
/// `content` (both shapes the decoder accepts), plus tool calls.
fn overlay_oci_message(
    message: &mut Map<String, Json>,
    annotated: &AnnotatedLlmResponse,
    fields: ResponseFields,
) {
    if fields.message {
        match message.get_mut("content") {
            Some(Json::Array(blocks)) => {
                overlay_oci_text_parts(
                    blocks,
                    joined_message_text(annotated.message.as_ref(), None),
                );
            }
            Some(Json::String(_)) => {
                set_optional_string_field(
                    message,
                    "content",
                    joined_message_text(annotated.message.as_ref(), None).as_deref(),
                );
            }
            _ => {}
        }
    }
    if fields.tool_calls {
        overlay_oci_tool_calls(message, annotated.tool_calls.as_deref());
    }
}

/// Sanitize flat COHERE (v1) tool calls: `{name, parameters}` entries directly
/// on the chat response, with `parameters` as a parsed JSON object and no `id`
/// on the wire.
fn overlay_oci_cohere_tool_calls(
    chat_response: &mut Map<String, Json>,
    tool_calls: Option<&[ResponseToolCall]>,
) {
    let Some(raw_calls) = chat_response
        .get_mut("toolCalls")
        .and_then(Json::as_array_mut)
    else {
        return;
    };
    let Some(tool_calls) = tool_calls else {
        chat_response.remove("toolCalls");
        return;
    };
    // The COHERE wire documents `parameters` as an object; a sanitizer that
    // produced any other shape cannot be overlaid faithfully, so drop the
    // calls rather than emit an invalid wire shape.
    if tool_calls.iter().any(|call| !call.arguments.is_object()) {
        chat_response.remove("toolCalls");
        return;
    }

    raw_calls.truncate(tool_calls.len());

    for (raw_call, sanitized_call) in raw_calls.iter_mut().zip(tool_calls.iter()) {
        let Some(raw_call) = raw_call.as_object_mut() else {
            chat_response.remove("toolCalls");
            return;
        };
        set_optional_string_field(raw_call, "name", Some(sanitized_call.name.as_str()));
        raw_call.insert("parameters".into(), sanitized_call.arguments.clone());
    }
}

fn overlay_oci_text_parts(blocks: &mut [Json], message_text: Option<String>) {
    let text_part_count = blocks
        .iter()
        .filter(|block| block.get("type").and_then(Json::as_str) == Some("TEXT"))
        .count();
    // `splitn` keeps surplus newline-separated text inside the final fragment
    // so a sanitized line that itself contains a newline is never dropped.
    let parts = message_text.as_deref().map(|text| {
        text.splitn(text_part_count.max(1), '\n')
            .collect::<Vec<_>>()
    });
    let mut text_part_index = 0usize;

    for block in blocks {
        if block.get("type").and_then(Json::as_str) != Some("TEXT") {
            continue;
        }
        let Some(block) = block.as_object_mut() else {
            continue;
        };
        if text_part_count <= 1 {
            set_optional_string_field(block, "text", message_text.as_deref());
            text_part_index += 1;
            continue;
        }
        let part = parts
            .as_ref()
            .and_then(|parts| parts.get(text_part_index).copied())
            .or_else(|| {
                (text_part_index == 0)
                    .then_some(message_text.as_deref())
                    .flatten()
            });
        set_optional_string_field(block, "text", part);
        text_part_index += 1;
    }
}

fn overlay_oci_tool_calls(
    message: &mut Map<String, Json>,
    tool_calls: Option<&[ResponseToolCall]>,
) {
    let Some(raw_calls) = message.get_mut("toolCalls").and_then(Json::as_array_mut) else {
        return;
    };
    let Some(tool_calls) = tool_calls else {
        message.remove("toolCalls");
        return;
    };

    raw_calls.truncate(tool_calls.len());

    for (raw_call, sanitized_call) in raw_calls.iter_mut().zip(tool_calls.iter()) {
        let Some(raw_call) = raw_call.as_object_mut() else {
            message.remove("toolCalls");
            return;
        };
        set_optional_string_field(raw_call, "id", Some(sanitized_call.id.as_str()));
        // The OCI decode reads `function.name`/`function.arguments` when a
        // nested `function` object exists, so sanitize that object too; the
        // flat fields are the plain OCI wire shape.
        if let Some(function) = raw_call.get_mut("function").and_then(Json::as_object_mut) {
            set_optional_string_field(function, "name", Some(sanitized_call.name.as_str()));
            set_optional_string_field(
                function,
                "arguments",
                Some(json_string(&sanitized_call.arguments).as_str()),
            );
        } else {
            set_optional_string_field(raw_call, "name", Some(sanitized_call.name.as_str()));
            set_optional_string_field(
                raw_call,
                "arguments",
                Some(json_string(&sanitized_call.arguments).as_str()),
            );
        }
    }
}

fn overlay_openai_chat_tool_calls(
    message: &mut Map<String, Json>,
    tool_calls: Option<&[ResponseToolCall]>,
) {
    let Some(raw_calls) = message.get_mut("tool_calls").and_then(Json::as_array_mut) else {
        return;
    };
    let Some(tool_calls) = tool_calls else {
        message.remove("tool_calls");
        return;
    };

    // Match the decoder's order before pairing edits. A skipped call must
    // never receive the identity or arguments of a later call.
    raw_calls.retain(|call| {
        if let Some(function) = call.get("function").filter(|value| !value.is_null()) {
            return function.get("name").is_some_and(Json::is_string);
        }
        call.get("type").and_then(Json::as_str) == Some("custom")
            && call
                .get("custom")
                .and_then(crate::openai_chat::custom_tool_fields)
                .is_some()
    });
    if raw_calls.len() < tool_calls.len() {
        message.remove("tool_calls");
        return;
    }
    raw_calls.truncate(tool_calls.len());

    for (raw_call, sanitized_call) in raw_calls.iter_mut().zip(tool_calls.iter()) {
        let Some(raw_call) = raw_call.as_object_mut() else {
            message.remove("tool_calls");
            return;
        };
        set_optional_string_field(raw_call, "id", Some(sanitized_call.id.as_str()));
        if raw_call.get("function").is_none_or(Json::is_null) {
            let (Some(custom), Some(input)) = (
                raw_call.get_mut("custom").and_then(Json::as_object_mut),
                sanitized_call.arguments.as_str(),
            ) else {
                message.remove("tool_calls");
                return;
            };
            set_optional_string_field(custom, "name", Some(&sanitized_call.name));
            set_optional_string_field(custom, "input", Some(input));
            continue;
        }
        let Some(function) = raw_call.get_mut("function").and_then(Json::as_object_mut) else {
            message.remove("tool_calls");
            return;
        };
        set_optional_string_field(function, "name", Some(sanitized_call.name.as_str()));
        if function
            .get("arguments")
            .and_then(Json::as_str)
            .map(crate::openai_chat::parse_arguments)
            .as_ref()
            != Some(&sanitized_call.arguments)
        {
            function.insert(
                "arguments".into(),
                Json::String(json_string(&sanitized_call.arguments)),
            );
        }
    }
}

fn overlay_openai_responses_tool_calls(
    items: &mut Vec<Json>,
    tool_calls: Option<&[ResponseToolCall]>,
) {
    let mut sanitized = tool_calls.unwrap_or_default().iter();
    items.retain_mut(|item| {
        let custom = crate::openai_responses::custom_tool_call_fields(item).is_some();
        if !custom && item.get("type").and_then(Json::as_str) != Some("function_call") {
            return true;
        }
        let Some(call) = sanitized.next() else {
            return false;
        };
        if custom {
            let Some(input) = call.arguments.as_str() else {
                return false;
            };
            item["input"] = Json::String(input.to_owned());
        } else if crate::openai_responses::parse_function_call(item).arguments != call.arguments {
            item["arguments"] = Json::String(json_string(&call.arguments));
        }
        if item
            .get("call_id")
            .and_then(Json::as_str)
            .unwrap_or_default()
            != call.id
        {
            item["call_id"] = Json::String(call.id.clone());
        }
        if item.get("name").and_then(Json::as_str).unwrap_or_default() != call.name {
            item["name"] = Json::String(call.name.clone());
        }
        true
    });
}

fn overlay_anthropic_tool_calls(blocks: &mut Vec<Json>, tool_calls: Option<&[ResponseToolCall]>) {
    let Some(tool_calls) = tool_calls else {
        blocks.retain(|block| block.get("type").and_then(Json::as_str) != Some("tool_use"));
        return;
    };

    let mut sanitized_calls = tool_calls.iter();
    blocks.retain_mut(|block| {
        let Some(block_type) = block.get("type").and_then(Json::as_str) else {
            return true;
        };
        if block_type != "tool_use" {
            return true;
        }
        let Some(raw_call) = block.as_object_mut() else {
            return false;
        };
        let Some(sanitized_call) = sanitized_calls.next() else {
            return false;
        };
        set_optional_string_field(raw_call, "id", Some(sanitized_call.id.as_str()));
        set_optional_string_field(raw_call, "name", Some(sanitized_call.name.as_str()));
        raw_call.insert("input".into(), sanitized_call.arguments.clone());
        true
    });
}

// Yield sanitized fields in source order. OpenAI overlays also use the field name
// to keep refusals separate from ordinary text.
fn message_text_fields(
    message: Option<&MessageContent>,
) -> impl Iterator<Item = (&'static str, &str)> {
    let (text, parts): (Option<&str>, &[ContentPart]) = match message {
        Some(MessageContent::Text(text)) => (Some(text), &[]),
        Some(MessageContent::Parts(parts)) => (None, parts),
        None => (None, &[]),
    };
    text.map(|text| ("text", text))
        .into_iter()
        .chain(parts.iter().filter_map(|part| {
            match part {
                ContentPart::Text { text, .. } => Some(("text", text.as_str())),
                ContentPart::Refusal { refusal, .. } => Some(("refusal", refusal.as_str())),
                ContentPart::ProviderNative { value, .. } => value
                    .get("text")
                    .and_then(Json::as_str)
                    .map(|text| ("text", text))
                    .or_else(|| {
                        value
                            .get("refusal")
                            .and_then(Json::as_str)
                            .map(|text| ("refusal", text))
                    }),
                ContentPart::ImageUrl { .. }
                | ContentPart::Image { .. }
                | ContentPart::Audio { .. }
                | ContentPart::File { .. }
                | ContentPart::ToolUse { .. }
                | ContentPart::ToolResult { .. } => None,
            }
        }))
}

fn joined_message_text(
    message: Option<&MessageContent>,
    selected_field: Option<&str>,
) -> Option<String> {
    let mut fields = message_text_fields(message)
        .filter(|(field, _)| selected_field.is_none_or(|selected| selected == *field))
        .map(|(_, text)| text);
    let mut joined = fields.next()?.to_owned();
    for text in fields {
        joined.push('\n');
        joined.push_str(text);
    }
    Some(joined)
}

fn overlay_structured_output_blocks(items: &mut [Json], message: Option<&MessageContent>) {
    let mut fields = message_text_fields(message).peekable();
    let mut overlay_block = |block: &mut Json| {
        let key = match block.get("type").and_then(Json::as_str) {
            Some("output_text") => "text",
            Some("refusal") => "refusal",
            _ => return,
        };
        // Removed parts must not move text across a refusal boundary.
        let value = if fields.peek().is_some_and(|(field, _)| *field == key) {
            fields.next().map(|(_, text)| text)
        } else {
            None
        };
        if let Some(block) = block.as_object_mut() {
            set_optional_string_field(block, key, value);
        }
    };
    for item in items {
        if item.get("type").and_then(Json::as_str) == Some("message") {
            if let Some(content) = item.get_mut("content").and_then(Json::as_array_mut) {
                for block in content {
                    overlay_block(block);
                }
            }
        } else if item.get("type").and_then(Json::as_str) == Some("output_text") {
            overlay_block(item);
        }
    }
}

fn overlay_output_text_blocks(items: &mut [Json], message_text: Option<String>) {
    let text_items = items.iter_mut().filter_map(|item| {
        (item.get("type").and_then(Json::as_str) == Some("message"))
            .then_some(item.get_mut("content"))
            .flatten()
            .and_then(Json::as_array_mut)
    });
    let Some(text) = message_text else {
        for content in text_items {
            for block in content.iter_mut() {
                if block.get("type").and_then(Json::as_str) == Some("output_text")
                    && let Some(block) = block.as_object_mut()
                {
                    block.remove("text");
                }
            }
        }
        return;
    };

    let parts: Vec<&str> = text.split('\n').collect();
    for content in text_items {
        let output_text_count = content
            .iter()
            .filter(|block| block.get("type").and_then(Json::as_str) == Some("output_text"))
            .count();
        let mut text_blocks = content.iter_mut().filter_map(|block| {
            (block.get("type").and_then(Json::as_str) == Some("output_text"))
                .then_some(block.as_object_mut())
                .flatten()
        });

        if output_text_count <= 1 {
            if let Some(block) = text_blocks.next() {
                set_optional_string_field(block, "text", Some(text.as_str()));
            }
            continue;
        }

        for (index, block) in text_blocks.by_ref().enumerate() {
            let part = parts
                .get(index)
                .copied()
                .or_else(|| (index == 0).then_some(text.as_str()));
            set_optional_string_field(block, "text", part);
        }
    }
}

fn overlay_anthropic_text_blocks(blocks: &mut [Json], message_text: Option<String>) {
    let text_block_count = blocks
        .iter()
        .filter(|block| block.get("type").and_then(Json::as_str) == Some("text"))
        .count();
    let parts = message_text
        .as_deref()
        .map(|text| text.split('\n').collect::<Vec<_>>());
    let mut text_block_index = 0usize;

    for block in blocks {
        if block.get("type").and_then(Json::as_str) != Some("text") {
            continue;
        }
        let Some(block) = block.as_object_mut() else {
            continue;
        };
        if text_block_count <= 1 {
            set_optional_string_field(block, "text", message_text.as_deref());
            text_block_index += 1;
            continue;
        }
        let part = parts
            .as_ref()
            .and_then(|parts| parts.get(text_block_index).copied())
            .or_else(|| {
                (text_block_index == 0)
                    .then_some(message_text.as_deref())
                    .flatten()
            });
        set_optional_string_field(block, "text", part);
        text_block_index += 1;
    }
}

fn set_optional_string_field(object: &mut Map<String, Json>, key: &str, value: Option<&str>) {
    match value {
        Some(value) => {
            object.insert(key.to_string(), Json::String(value.to_string()));
        }
        None => {
            object.remove(key);
        }
    }
}

fn json_string(value: &Json) -> String {
    serde_json::to_string(value).unwrap_or_else(|_| "null".to_string())
}

fn openai_chat_finish_reason(reason: &FinishReason) -> &str {
    match reason {
        FinishReason::Complete => "stop",
        FinishReason::Length => "length",
        FinishReason::ToolUse => "tool_calls",
        FinishReason::ContentFilter => "content_filter",
        FinishReason::Unknown(other) => other.as_str(),
    }
}

fn openai_responses_status(reason: &FinishReason) -> &str {
    match reason {
        FinishReason::Complete => "completed",
        FinishReason::Length | FinishReason::ContentFilter => "incomplete",
        FinishReason::ToolUse => "completed",
        FinishReason::Unknown(other) => other.as_str(),
    }
}

fn anthropic_stop_reason(reason: &FinishReason) -> &str {
    match reason {
        FinishReason::Complete => "end_turn",
        FinishReason::Length => "max_tokens",
        FinishReason::ToolUse => "tool_use",
        FinishReason::ContentFilter => "refusal",
        FinishReason::Unknown(other) => other.as_str(),
    }
}

fn oci_generic_finish_reason(reason: &FinishReason) -> &str {
    match reason {
        FinishReason::Complete => "stop",
        FinishReason::Length => "length",
        FinishReason::ToolUse => "tool_calls",
        FinishReason::ContentFilter => "content_filter",
        FinishReason::Unknown(other) => other.as_str(),
    }
}

fn oci_cohere_finish_reason(reason: &FinishReason) -> &str {
    match reason {
        FinishReason::Complete => "COMPLETE",
        FinishReason::Length => "MAX_TOKENS",
        FinishReason::ToolUse | FinishReason::ContentFilter => "COMPLETE",
        FinishReason::Unknown(other) => other.as_str(),
    }
}

fn oci_cohere_v2_finish_reason(reason: &FinishReason) -> &str {
    match reason {
        FinishReason::Complete => "COMPLETE",
        FinishReason::Length => "MAX_TOKENS",
        FinishReason::ToolUse => "TOOL_CALL",
        FinishReason::ContentFilter => "COMPLETE",
        FinishReason::Unknown(other) => other.as_str(),
    }
}

#[cfg(test)]
#[path = "../../tests/unit/redaction_overlay_tests.rs"]
mod tests;
