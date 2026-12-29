// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Built-in codec for the OpenAI Responses API.
//!
//! Implements [`LlmCodec`] (request decode/encode) and [`LlmResponseCodec`]
//! (response decode) for the OpenAI Responses API format.
//!
//! The Responses API differs significantly from Chat Completions:
//! - **Response**: Heterogeneous `output` array (message, function_call, reasoning)
//!   instead of `choices[0].message`.
//! - **Finish reason**: Derived from `status` + `incomplete_details.reason`
//!   instead of `finish_reason` field.
//! - **Request**: Uses `input` (string or array) instead of `messages`, and
//!   `instructions` (top-level) instead of system message.
//! - **Max tokens**: `max_output_tokens` instead of `max_tokens`.

use std::future::Future;
use std::pin::Pin;
use std::task::{Context, Poll};

use serde::Deserialize;
use tokio_stream::Stream;

use nemo_relay_types::Json;
use nemo_relay_types::api::llm::LlmRequest;
use nemo_relay_types::api::runtime::{
    BuiltinLlmCodec, LlmCodecIdentity, LlmJsonStream, LlmStreamInner,
};
use nemo_relay_types::error::{FlowError, Result};

use super::request::{
    AnnotatedLlmRequest, ApiSpecificRequest, ContentPart, FunctionDefinition, GenerationParams,
    Message, MessageContent, ProviderNativeComponent, ToolChoice, ToolChoiceFunction,
    ToolChoiceFunctionName, ToolDefinition,
};
use super::resolve::{ProviderSurface, ProviderSurfaceDescriptor};
use super::response::{
    AnnotatedLlmResponse, ApiSpecificResponse, FinishReason, RawProviderUsageCost,
    ResponseToolCall, Usage, provider_reported_cost,
};
use super::traits::{LlmCodec, LlmResponseCodec};

// ---------------------------------------------------------------------------
// Public codec struct
// ---------------------------------------------------------------------------

/// Built-in codec for the OpenAI Responses API.
pub struct OpenAIResponsesCodec;

pub(crate) const PROVIDER_SURFACE: ProviderSurfaceDescriptor = ProviderSurfaceDescriptor {
    surface: ProviderSurface::OpenAIResponses,
    detect_request: |obj, _| obj.contains_key("input") || obj.contains_key("instructions"),
    detect_response: |obj| {
        obj.get("output").is_some_and(Json::is_array)
            || obj.get("output_text").is_some_and(Json::is_string)
    },
    decode_request: |request| OpenAIResponsesCodec.decode(request),
    decode_response: |raw| OpenAIResponsesCodec.decode_response(raw),
    codec_name: "openai_responses",
    request_codec: || std::sync::Arc::new(OpenAIResponsesCodec),
    response_codec: || std::sync::Arc::new(OpenAIResponsesCodec),
    streaming_codec: || Box::new(OpenAIResponsesStreamingCodec::new()),
};

// ---------------------------------------------------------------------------
// Private intermediate serde structs for response decode
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct RawResponsesResponse {
    id: Option<String>,
    model: Option<String>,
    status: Option<String>,
    output: Option<Vec<Json>>,
    usage: Option<RawResponsesUsage>,
    incomplete_details: Option<Json>,
    previous_response_id: Option<String>,
    store: Option<bool>,
    service_tier: Option<String>,
    truncation: Option<Json>,
    reasoning: Option<Json>,
    #[serde(flatten)]
    extra: serde_json::Map<String, Json>,
}

#[derive(Deserialize)]
struct RawResponsesUsage {
    input_tokens: Option<u64>,
    output_tokens: Option<u64>,
    total_tokens: Option<u64>,
    input_tokens_details: Option<RawInputTokensDetails>,
    output_tokens_details: Option<RawOutputTokensDetails>,
    #[serde(rename = "cost_usd")]
    provider_cost: Option<f64>,
    cost: Option<RawProviderUsageCost>,
}

#[derive(Deserialize, Clone)]
struct RawInputTokensDetails {
    cached_tokens: Option<u64>,
    #[serde(flatten)]
    extra: serde_json::Map<String, Json>,
}

#[derive(Deserialize, Clone)]
struct RawOutputTokensDetails {
    reasoning_tokens: Option<u64>,
    #[serde(flatten)]
    extra: serde_json::Map<String, Json>,
}

// ---------------------------------------------------------------------------
// Helper functions
// ---------------------------------------------------------------------------

/// Map Responses API `status` + `incomplete_details` to normalized [`FinishReason`].
fn map_responses_finish_reason(
    status: Option<&str>,
    incomplete_details: Option<&Json>,
) -> Option<FinishReason> {
    let incomplete_reason = incomplete_details
        .and_then(|d| d.get("reason"))
        .and_then(|r| r.as_str());

    match status {
        Some("completed") => Some(FinishReason::Complete),
        Some("incomplete") => match incomplete_reason {
            Some("max_output_tokens") => Some(FinishReason::Length),
            Some("content_filter") => Some(FinishReason::ContentFilter),
            Some(other) => Some(FinishReason::Unknown(other.to_string())),
            None => Some(FinishReason::Unknown("incomplete".to_string())),
        },
        Some(other) => Some(FinishReason::Unknown(other.to_string())),
        None => None,
    }
}

/// Parse OpenAI tool call arguments from JSON string to [`Json`] value.
///
/// Falls back to [`Json::String`] if parsing fails (malformed model output).
fn parse_arguments(arguments: &str) -> Json {
    serde_json::from_str(arguments).unwrap_or_else(|_| Json::String(arguments.to_string()))
}

fn input_tokens_details_to_json(details: &RawInputTokensDetails) -> Json {
    let mut obj = serde_json::Map::new();
    if let Some(cached_tokens) = details.cached_tokens {
        obj.insert("cached_tokens".into(), Json::from(cached_tokens));
    }
    obj.extend(details.extra.clone());
    Json::Object(obj)
}

fn output_tokens_details_to_json(details: &RawOutputTokensDetails) -> Json {
    let mut obj = serde_json::Map::new();
    if let Some(reasoning_tokens) = details.reasoning_tokens {
        obj.insert("reasoning_tokens".into(), Json::from(reasoning_tokens));
    }
    obj.extend(details.extra.clone());
    Json::Object(obj)
}

/// Keys that are modeled in [`AnnotatedLlmRequest`] and should NOT go into `extra`.
const MODELED_REQUEST_KEYS: &[&str] = &[
    "input",
    "instructions",
    "model",
    "max_output_tokens",
    "temperature",
    "top_p",
    "tools",
    "tool_choice",
    "store",
    "previous_response_id",
    "truncation",
    "reasoning",
    "include",
    "user",
    "metadata",
    "service_tier",
    "parallel_tool_calls",
    "max_tool_calls",
    "top_logprobs",
    "stream",
    "background",
    "context_management",
    "conversation",
    "moderation",
    "prompt",
    "prompt_cache_key",
    "prompt_cache_options",
    "prompt_cache_retention",
    "safety_identifier",
    "stream_options",
    "text",
];

/// Helper to construct a [`Json`] number from an `f64`.
fn json_f64(v: f64) -> Json {
    serde_json::Number::from_f64(v)
        .map(Json::Number)
        .unwrap_or(Json::Null)
}

fn collect_output_parts(items: Option<&[Json]>) -> (Vec<ContentPart>, Vec<ResponseToolCall>) {
    let mut content_parts = Vec::new();
    let mut tool_calls = Vec::new();

    if let Some(items) = items {
        for item in items {
            collect_output_item(item, &mut content_parts, &mut tool_calls);
        }
    }

    (content_parts, tool_calls)
}

fn collect_output_item(
    item: &Json,
    content_parts: &mut Vec<ContentPart>,
    tool_calls: &mut Vec<ResponseToolCall>,
) {
    match item
        .get("type")
        .and_then(|value| value.as_str())
        .unwrap_or("")
    {
        "message" => collect_message_content_parts(item, content_parts),
        "output_text" => {
            if let Some(part) = output_content_part(item) {
                content_parts.push(part);
            }
        }
        "function_call" => tool_calls.push(parse_function_call(item)),
        "custom_tool_call" => {
            if let Some((id, name, input)) = custom_tool_call_fields(item) {
                tool_calls.push(ResponseToolCall {
                    id: id.to_string(),
                    name: name.to_string(),
                    arguments: Json::String(input.to_string()),
                });
            }
        }
        _ => {}
    }
}

fn collect_message_content_parts(item: &Json, content_parts: &mut Vec<ContentPart>) {
    let Some(content) = item.get("content").and_then(|value| value.as_array()) else {
        return;
    };

    for block in content {
        if let Some(part) = output_content_part(block) {
            content_parts.push(part);
        }
    }
}

fn output_content_part(block: &Json) -> Option<ContentPart> {
    match block.get("type")?.as_str()? {
        "output_text" => Some(ContentPart::Text {
            text: block.get("text")?.as_str()?.to_owned(),
            extra: Default::default(),
        }),
        "refusal" => Some(ContentPart::Refusal {
            refusal: block.get("refusal")?.as_str()?.to_owned(),
            extra: Default::default(),
        }),
        _ => None,
    }
}

pub(super) fn parse_function_call(item: &Json) -> ResponseToolCall {
    ResponseToolCall {
        id: item
            .get("call_id")
            .and_then(|value| value.as_str())
            .unwrap_or("")
            .to_string(),
        name: item
            .get("name")
            .and_then(|value| value.as_str())
            .unwrap_or("")
            .to_string(),
        arguments: item
            .get("arguments")
            .and_then(|value| value.as_str())
            .map(parse_arguments)
            .unwrap_or(Json::Object(serde_json::Map::new())),
    }
}

/// Recognize a custom call without interpreting its free-form input as JSON.
pub(crate) fn custom_tool_call_fields(item: &Json) -> Option<(&str, &str, &str)> {
    if item.get("type").and_then(Json::as_str) != Some("custom_tool_call") {
        return None;
    }
    Some((
        item.get("call_id")?
            .as_str()
            .filter(|id| !id.trim().is_empty())?,
        item.get("name")?
            .as_str()
            .filter(|name| !name.trim().is_empty())?,
        item.get("input")?.as_str()?,
    ))
}

/// A portable telemetry view of recognized custom request items. Keep the
/// original native annotation for lossless provider encoding and unknown fields.
pub(crate) fn custom_tool_message(message: &Message) -> Option<Message> {
    let Message::ProviderNative {
        provider,
        kind,
        value,
    } = message
    else {
        return None;
    };
    if provider != "openai_responses" || value.get("type").and_then(Json::as_str) != Some(kind) {
        return None;
    }
    let id = value.get("id").and_then(Json::as_str).map(str::to_string);
    match kind.as_str() {
        "custom_tool_call" => {
            let (call_id, name, input) = custom_tool_call_fields(value)?;
            Some(Message::ToolCallItem {
                id,
                call_id: call_id.to_string(),
                name: name.to_string(),
                arguments: Json::String(input.to_string()),
                extra: serde_json::Map::new(),
            })
        }
        "custom_tool_call_output" => Some(Message::ToolResultItem {
            id,
            call_id: value
                .get("call_id")?
                .as_str()
                .filter(|id| !id.trim().is_empty())?
                .to_string(),
            output: value.get("output")?.clone(),
            extra: serde_json::Map::new(),
        }),
        _ => None,
    }
}

fn top_level_output_text(response: &Json) -> Option<MessageContent> {
    response
        .get("output_text")
        .and_then(|value| value.as_str())
        .filter(|text| !text.is_empty())
        .map(|text| MessageContent::Text(text.to_string()))
}

fn optional_vec<T>(items: Vec<T>) -> Option<Vec<T>> {
    (!items.is_empty()).then_some(items)
}

fn responses_native(kind: &str, value: &Json) -> ProviderNativeComponent {
    ProviderNativeComponent {
        provider: "openai_responses".into(),
        kind: kind.to_string(),
        value: value.clone(),
    }
}

fn decode_responses_content(value: &Json) -> Result<MessageContent> {
    if let Some(text) = value.as_str() {
        return Ok(MessageContent::Text(text.to_string()));
    }
    let parts = value.as_array().ok_or_else(|| {
        FlowError::InvalidArgument(
            "OpenAI Responses message content must be a string or array".into(),
        )
    })?;
    Ok(MessageContent::Parts(
        parts
            .iter()
            .map(decode_responses_content_part)
            .collect::<Result<Vec<_>>>()?,
    ))
}

fn decode_responses_content_part(value: &Json) -> Result<ContentPart> {
    let obj = value.as_object().ok_or_else(|| {
        FlowError::InvalidArgument("OpenAI Responses content part must be an object".into())
    })?;
    let kind = obj.get("type").and_then(Json::as_str).unwrap_or("unknown");
    match kind {
        "input_text" | "output_text" => Ok(ContentPart::Text {
            text: obj
                .get("text")
                .and_then(Json::as_str)
                .ok_or_else(|| {
                    FlowError::InvalidArgument("OpenAI Responses text part is missing text".into())
                })?
                .to_string(),
            extra: obj
                .iter()
                .filter(|(key, _)| !matches!(key.as_str(), "type" | "text"))
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
        }),
        "input_image" => Ok(ContentPart::Image {
            image: Json::Object(
                obj.iter()
                    .filter(|(key, _)| matches!(key.as_str(), "image_url" | "file_id" | "detail"))
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect(),
            ),
            extra: obj
                .iter()
                .filter(|(key, _)| {
                    !matches!(key.as_str(), "type" | "image_url" | "file_id" | "detail")
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
        }),
        "input_file" => Ok(ContentPart::File {
            file: Json::Object(
                obj.iter()
                    .filter(|(key, _)| {
                        matches!(
                            key.as_str(),
                            "file_data" | "file_id" | "file_url" | "filename"
                        )
                    })
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect(),
            ),
            extra: obj
                .iter()
                .filter(|(key, _)| {
                    !matches!(
                        key.as_str(),
                        "type" | "file_data" | "file_id" | "file_url" | "filename"
                    )
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
        }),
        "refusal" => Ok(ContentPart::Refusal {
            refusal: obj
                .get("refusal")
                .and_then(Json::as_str)
                .ok_or_else(|| {
                    FlowError::InvalidArgument(
                        "OpenAI Responses refusal part is missing refusal".into(),
                    )
                })?
                .to_string(),
            extra: obj
                .iter()
                .filter(|(key, _)| !matches!(key.as_str(), "type" | "refusal"))
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
        }),
        _ => Ok(ContentPart::ProviderNative {
            provider: "openai_responses".into(),
            kind: kind.to_string(),
            value: value.clone(),
        }),
    }
}

fn decode_responses_input_item(value: &Json, codex_dialect: bool) -> Result<Message> {
    let obj = value.as_object().ok_or_else(|| {
        FlowError::InvalidArgument("OpenAI Responses input item must be an object".into())
    })?;
    if let Some(role) = obj.get("role").and_then(Json::as_str) {
        if obj
            .keys()
            .any(|key| !matches!(key.as_str(), "type" | "role" | "content"))
        {
            return Ok(Message::ProviderNative {
                provider: "openai_responses".into(),
                kind: "message".into(),
                value: value.clone(),
            });
        }
        let content = decode_responses_content(obj.get("content").ok_or_else(|| {
            FlowError::InvalidArgument("OpenAI Responses message is missing content".into())
        })?)?;
        return Ok(match role {
            "user" => Message::User {
                content,
                name: None,
            },
            "system" => Message::System {
                content,
                name: None,
            },
            "developer" => Message::Developer {
                content,
                name: None,
            },
            "assistant" => Message::Assistant {
                content: Some(content),
                tool_calls: None,
                name: None,
            },
            _ => Message::ProviderNative {
                provider: "openai_responses".into(),
                kind: "message".into(),
                value: value.clone(),
            },
        });
    }

    let kind = obj.get("type").and_then(Json::as_str).unwrap_or("unknown");
    match kind {
        "function_call" => {
            let call_id = obj.get("call_id").and_then(Json::as_str).ok_or_else(|| {
                FlowError::InvalidArgument(
                    "OpenAI Responses function_call is missing call_id".into(),
                )
            })?;
            let name = obj.get("name").and_then(Json::as_str).ok_or_else(|| {
                FlowError::InvalidArgument("OpenAI Responses function_call is missing name".into())
            })?;
            let arguments = obj.get("arguments").and_then(Json::as_str).ok_or_else(|| {
                FlowError::InvalidArgument(
                    "OpenAI Responses function_call is missing arguments".into(),
                )
            })?;
            let id = match obj.get("id") {
                Some(Json::String(id)) => Some(id.clone()),
                Some(Json::Null) | None => None,
                Some(_) => {
                    return Err(FlowError::InvalidArgument(
                        "OpenAI Responses function_call id must be a string or null".into(),
                    ));
                }
            };
            Ok(Message::ToolCallItem {
                id,
                call_id: call_id.to_string(),
                name: name.to_string(),
                arguments: parse_arguments(arguments),
                extra: obj
                    .iter()
                    .filter(|(key, _)| {
                        !matches!(
                            key.as_str(),
                            "type" | "id" | "call_id" | "name" | "arguments"
                        )
                    })
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect(),
            })
        }
        "function_call_output" => {
            // Codex persists namespaced app-tool results in conversation history without the
            // public Responses API's call_id. Keep that Codex-only extension opaque so Relay can
            // forward it losslessly without treating it as a portable, correlated tool result.
            if codex_dialect
                && matches!(obj.get("call_id"), None | Some(Json::Null))
                && obj
                    .get("name")
                    .and_then(Json::as_str)
                    .is_some_and(|name| !name.is_empty())
                && obj
                    .get("namespace")
                    .and_then(Json::as_str)
                    .is_some_and(|namespace| !namespace.is_empty())
                && obj.contains_key("output")
            {
                return Ok(Message::ProviderNative {
                    provider: "openai_responses".into(),
                    kind: kind.into(),
                    value: value.clone(),
                });
            }
            let call_id = obj.get("call_id").and_then(Json::as_str).ok_or_else(|| {
                FlowError::InvalidArgument(
                    "OpenAI Responses function_call_output is missing call_id".into(),
                )
            })?;
            let output = obj.get("output").ok_or_else(|| {
                FlowError::InvalidArgument(
                    "OpenAI Responses function_call_output is missing output".into(),
                )
            })?;
            let id = match obj.get("id") {
                Some(Json::String(id)) => Some(id.clone()),
                Some(Json::Null) | None => None,
                Some(_) => {
                    return Err(FlowError::InvalidArgument(
                        "OpenAI Responses function_call_output id must be a string or null".into(),
                    ));
                }
            };
            Ok(Message::ToolResultItem {
                id,
                call_id: call_id.to_string(),
                output: output.clone(),
                extra: obj
                    .iter()
                    .filter(|(key, _)| {
                        !matches!(key.as_str(), "type" | "id" | "call_id" | "output")
                    })
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect(),
            })
        }
        _ => Ok(Message::ProviderNative {
            provider: "openai_responses".into(),
            kind: kind.into(),
            value: value.clone(),
        }),
    }
}

fn encode_responses_content(content: &MessageContent, assistant: bool) -> Result<Json> {
    match content {
        MessageContent::Text(text) => Ok(Json::String(text.clone())),
        MessageContent::Parts(parts) => Ok(Json::Array(
            parts
                .iter()
                .map(|part| match part {
                    ContentPart::Text { text, extra } => {
                        let mut obj = extra.clone();
                        obj.insert(
                            "type".into(),
                            Json::String(
                                if assistant {
                                    "output_text"
                                } else {
                                    "input_text"
                                }
                                .into(),
                            ),
                        );
                        obj.insert("text".into(), Json::String(text.clone()));
                        Ok(Json::Object(obj))
                    }
                    ContentPart::ImageUrl { image_url, extra } => {
                        let mut obj = extra.clone();
                        obj.insert("type".into(), Json::String("input_image".into()));
                        obj.insert("image_url".into(), Json::String(image_url.url.clone()));
                        if let Some(detail) = &image_url.detail {
                            obj.insert("detail".into(), Json::String(detail.clone()));
                        }
                        Ok(Json::Object(obj))
                    }
                    ContentPart::Image { image, extra } => {
                        let mut obj = image.as_object().cloned().ok_or_else(|| {
                            FlowError::InvalidArgument(
                                "OpenAI Responses image content must be an object".into(),
                            )
                        })?;
                        obj.extend(extra.clone());
                        obj.insert("type".into(), Json::String("input_image".into()));
                        Ok(Json::Object(obj))
                    }
                    ContentPart::File { file, extra } => {
                        let mut obj = file.as_object().cloned().ok_or_else(|| {
                            FlowError::InvalidArgument(
                                "OpenAI Responses file content must be an object".into(),
                            )
                        })?;
                        obj.extend(extra.clone());
                        obj.insert("type".into(), Json::String("input_file".into()));
                        Ok(Json::Object(obj))
                    }
                    ContentPart::Refusal { refusal, extra } if assistant => {
                        let mut obj = extra.clone();
                        obj.insert("type".into(), Json::String("refusal".into()));
                        obj.insert("refusal".into(), Json::String(refusal.clone()));
                        Ok(Json::Object(obj))
                    }
                    ContentPart::ProviderNative {
                        provider, value, ..
                    } if provider == "openai_responses" => Ok(value.clone()),
                    other => Err(FlowError::InvalidArgument(format!(
                        "content part {other:?} cannot be encoded for OpenAI Responses"
                    ))),
                })
                .collect::<Result<Vec<_>>>()?,
        )),
    }
}

fn encode_responses_input_item(message: &Message) -> Result<Json> {
    match message {
        Message::User { content, .. }
        | Message::System { content, .. }
        | Message::Developer { content, .. } => {
            let role = match message {
                Message::User { .. } => "user",
                Message::System { .. } => "system",
                Message::Developer { .. } => "developer",
                _ => unreachable!(),
            };
            let mut obj = serde_json::Map::new();
            obj.insert("type".into(), Json::String("message".into()));
            obj.insert("role".into(), Json::String(role.into()));
            obj.insert("content".into(), encode_responses_content(content, false)?);
            Ok(Json::Object(obj))
        }
        Message::Assistant {
            content: Some(content),
            ..
        } => {
            let mut obj = serde_json::Map::new();
            obj.insert("type".into(), Json::String("message".into()));
            obj.insert("role".into(), Json::String("assistant".into()));
            obj.insert("content".into(), encode_responses_content(content, true)?);
            Ok(Json::Object(obj))
        }
        Message::ToolCallItem {
            id,
            call_id,
            name,
            arguments,
            extra,
        } => {
            let mut obj = extra.clone();
            obj.insert("type".into(), Json::String("function_call".into()));
            if let Some(id) = id {
                obj.insert("id".into(), Json::String(id.clone()));
            }
            obj.insert("call_id".into(), Json::String(call_id.clone()));
            obj.insert("name".into(), Json::String(name.clone()));
            let arguments = match arguments {
                Json::String(raw) => raw.clone(),
                value => serde_json::to_string(value).map_err(|error| {
                    FlowError::Internal(format!(
                        "OpenAI Responses function arguments encode: {error}"
                    ))
                })?,
            };
            obj.insert("arguments".into(), Json::String(arguments));
            Ok(Json::Object(obj))
        }
        Message::ToolResultItem {
            id,
            call_id,
            output,
            extra,
        } => {
            let mut obj = extra.clone();
            obj.insert("type".into(), Json::String("function_call_output".into()));
            if let Some(id) = id {
                obj.insert("id".into(), Json::String(id.clone()));
            }
            obj.insert("call_id".into(), Json::String(call_id.clone()));
            obj.insert("output".into(), output.clone());
            Ok(Json::Object(obj))
        }
        Message::ProviderNative {
            provider, value, ..
        } if provider == "openai_responses" => Ok(value.clone()),
        other => Err(FlowError::InvalidArgument(format!(
            "message {other:?} cannot be encoded for OpenAI Responses"
        ))),
    }
}

fn decode_responses_tool(value: &Json) -> Result<ToolDefinition> {
    let obj = value.as_object().ok_or_else(|| {
        FlowError::InvalidArgument("OpenAI Responses tool must be an object".into())
    })?;
    if obj.get("type").and_then(Json::as_str) != Some("function") {
        let kind = obj.get("type").and_then(Json::as_str).unwrap_or("unknown");
        return Ok(ToolDefinition::ProviderNative {
            provider: "openai_responses".into(),
            kind: kind.into(),
            value: value.clone(),
        });
    }
    let (function, wrapper_extra) =
        if let Some(function) = obj.get("function").and_then(Json::as_object) {
            (
                function,
                obj.iter()
                    .filter(|(key, _)| !matches!(key.as_str(), "type" | "function"))
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect(),
            )
        } else {
            (obj, serde_json::Map::new())
        };
    let name = function.get("name").and_then(Json::as_str).ok_or_else(|| {
        FlowError::InvalidArgument("OpenAI Responses function tool is missing name".into())
    })?;
    let description =
        super::optional_string(function, "description", "OpenAI Responses function tool")?;
    let strict = super::optional_bool(function, "strict", "OpenAI Responses function tool")?;
    Ok(ToolDefinition::Function {
        function: FunctionDefinition {
            name: name.into(),
            description,
            parameters: function.get("parameters").cloned(),
            strict,
            extra: function
                .iter()
                .filter(|(key, _)| {
                    !matches!(
                        key.as_str(),
                        "type" | "name" | "description" | "parameters" | "strict" | "function"
                    )
                })
                .map(|(key, value)| (key.clone(), value.clone()))
                .collect(),
        },
        extra: wrapper_extra,
    })
}

fn encode_responses_tool(tool: &ToolDefinition) -> Result<Json> {
    match tool {
        ToolDefinition::Function { function, extra } => {
            let mut obj = extra.clone();
            let Json::Object(function) = encode_responses_function(function) else {
                unreachable!("function definition encodes as an object")
            };
            obj.extend(function);
            obj.insert("type".into(), Json::String("function".into()));
            Ok(Json::Object(obj))
        }
        ToolDefinition::ProviderNative {
            provider, value, ..
        } if provider == "openai_responses" => Ok(value.clone()),
        other => Err(FlowError::InvalidArgument(format!(
            "tool {other:?} cannot be encoded for OpenAI Responses"
        ))),
    }
}

fn encode_responses_function(function: &FunctionDefinition) -> Json {
    let mut obj = function.extra.clone();
    obj.insert("name".into(), Json::String(function.name.clone()));
    if let Some(description) = &function.description {
        obj.insert("description".into(), Json::String(description.clone()));
    }
    if let Some(parameters) = &function.parameters {
        obj.insert("parameters".into(), parameters.clone());
    }
    if let Some(strict) = function.strict {
        obj.insert("strict".into(), Json::Bool(strict));
    }
    Json::Object(obj)
}

fn patch_responses_tool(
    original: &Json,
    baseline: &ToolDefinition,
    edited: &ToolDefinition,
    baseline_value: &Json,
    edited_value: &Json,
) -> Result<Json> {
    if let (
        Some(original),
        ToolDefinition::Function {
            function: baseline_function,
            extra: baseline_extra,
        },
        ToolDefinition::Function {
            function: edited_function,
            extra: edited_extra,
        },
    ) = (original.as_object(), baseline, edited)
        && let Some(original_function) = original.get("function")
    {
        let mut patched = original.clone();
        patch_extra_fields(&mut patched, baseline_extra, edited_extra);
        patched.insert(
            "function".into(),
            super::patch_changed_json(
                original_function,
                &encode_responses_function(baseline_function),
                &encode_responses_function(edited_function),
            )?,
        );
        return Ok(Json::Object(patched));
    }

    super::patch_changed_json(original, baseline_value, edited_value)
}

fn decode_openai_or_anthropic_tool_choice(value: &Json) -> ToolChoice {
    match value.as_str() {
        Some("auto") => ToolChoice::Auto,
        Some("none") => ToolChoice::None,
        Some("required") => ToolChoice::Required,
        _ => match value.as_object().and_then(|obj| {
            let choice_type = obj.get("type").and_then(Json::as_str)?;
            match choice_type {
                "auto" => Some(ToolChoice::Auto),
                "any" => Some(ToolChoice::Required),
                "none" => Some(ToolChoice::None),
                "tool" | "function" => obj
                    .get("name")
                    .and_then(Json::as_str)
                    .or_else(|| {
                        obj.get("function")
                            .and_then(Json::as_object)
                            .and_then(|function| function.get("name"))
                            .and_then(Json::as_str)
                    })
                    .map(|name| {
                        ToolChoice::Specific(ToolChoiceFunction {
                            choice_type: "function".into(),
                            function: ToolChoiceFunctionName { name: name.into() },
                        })
                    }),
                _ => None,
            }
        }) {
            Some(choice) => choice,
            None => ToolChoice::ProviderNative(responses_native("tool_choice", value)),
        },
    }
}

fn encode_responses_tool_choice(choice: &ToolChoice) -> Result<Json> {
    match choice {
        ToolChoice::Auto => Ok(Json::String("auto".into())),
        ToolChoice::None => Ok(Json::String("none".into())),
        ToolChoice::Required => Ok(Json::String("required".into())),
        ToolChoice::Specific(choice) => Ok(serde_json::json!({
            "type":"function",
            "name":choice.function.name,
        })),
        ToolChoice::ProviderNative(native) if native.provider == "openai_responses" => {
            Ok(native.value.clone())
        }
        ToolChoice::ProviderNative(native) => Err(FlowError::InvalidArgument(format!(
            "tool choice for {} cannot be encoded for OpenAI Responses",
            native.provider
        ))),
    }
}

fn patch_extra_fields(
    obj: &mut serde_json::Map<String, Json>,
    baseline: &serde_json::Map<String, Json>,
    edited: &serde_json::Map<String, Json>,
) {
    for key in baseline.keys().filter(|key| !edited.contains_key(*key)) {
        obj.remove(key);
    }
    for (key, value) in edited {
        if baseline.get(key) != Some(value) {
            obj.insert(key.clone(), value.clone());
        }
    }
}

fn set_or_remove_json(obj: &mut serde_json::Map<String, Json>, key: &str, value: Option<Json>) {
    if let Some(value) = value {
        obj.insert(key.into(), value);
    } else {
        obj.remove(key);
    }
}

fn patch_responses_api_specific(
    obj: &mut serde_json::Map<String, Json>,
    edited: &Option<ApiSpecificRequest>,
    baseline: &Option<ApiSpecificRequest>,
) -> Result<()> {
    match (edited, baseline) {
        (
            Some(ApiSpecificRequest::OpenAIResponses {
                background,
                context_management,
                conversation,
                moderation,
                prompt,
                prompt_cache_key,
                prompt_cache_options,
                prompt_cache_retention,
                safety_identifier,
                stream_options,
                text,
            }),
            Some(ApiSpecificRequest::OpenAIResponses {
                background: old_background,
                context_management: old_context_management,
                conversation: old_conversation,
                moderation: old_moderation,
                prompt: old_prompt,
                prompt_cache_key: old_prompt_cache_key,
                prompt_cache_options: old_prompt_cache_options,
                prompt_cache_retention: old_prompt_cache_retention,
                safety_identifier: old_safety_identifier,
                stream_options: old_stream_options,
                text: old_text,
            }),
        ) => {
            if background != old_background {
                set_or_remove_json(obj, "background", background.map(Json::Bool));
            }
            for (key, value, old_value) in [
                (
                    "context_management",
                    context_management,
                    old_context_management,
                ),
                ("conversation", conversation, old_conversation),
                ("moderation", moderation, old_moderation),
                ("prompt", prompt, old_prompt),
                (
                    "prompt_cache_options",
                    prompt_cache_options,
                    old_prompt_cache_options,
                ),
                ("stream_options", stream_options, old_stream_options),
                ("text", text, old_text),
            ] {
                if value != old_value {
                    set_or_remove_json(obj, key, value.clone());
                }
            }
            for (key, value, old_value) in [
                ("prompt_cache_key", prompt_cache_key, old_prompt_cache_key),
                (
                    "prompt_cache_retention",
                    prompt_cache_retention,
                    old_prompt_cache_retention,
                ),
                (
                    "safety_identifier",
                    safety_identifier,
                    old_safety_identifier,
                ),
            ] {
                if value != old_value {
                    set_or_remove_json(obj, key, value.clone().map(Json::String));
                }
            }
            Ok(())
        }
        (None, Some(ApiSpecificRequest::OpenAIResponses { .. })) => {
            for key in [
                "background",
                "context_management",
                "conversation",
                "moderation",
                "prompt",
                "prompt_cache_key",
                "prompt_cache_options",
                "prompt_cache_retention",
                "safety_identifier",
                "stream_options",
                "text",
            ] {
                obj.remove(key);
            }
            Ok(())
        }
        (Some(_), _) => Err(FlowError::InvalidArgument(
            "api_specific provider does not match OpenAI Responses".into(),
        )),
        (None, Some(_)) => Err(FlowError::InvalidArgument(
            "api_specific provider does not match OpenAI Responses".into(),
        )),
        (None, None) => Ok(()),
    }
}

fn decode_openai_or_anthropic_parallel_tool_calls(
    obj: &serde_json::Map<String, Json>,
) -> Result<Option<bool>> {
    if let Some(value) = super::optional_bool(obj, "parallel_tool_calls", "OpenAI Responses")? {
        return Ok(Some(value));
    }
    let Some(tool_choice) = obj.get("tool_choice").and_then(Json::as_object) else {
        return Ok(None);
    };
    Ok(super::optional_bool(
        tool_choice,
        "disable_parallel_tool_use",
        "OpenAI Responses tool_choice",
    )?
    .map(|disabled| !disabled))
}

fn patch_responses_messages(
    obj: &mut serde_json::Map<String, Json>,
    annotated: &AnnotatedLlmRequest,
    baseline: &AnnotatedLlmRequest,
) -> Result<()> {
    if annotated.messages != baseline.messages {
        let input = if obj.get("input").is_some_and(Json::is_string)
            && matches!(
                annotated.messages.as_slice(),
                [Message::User {
                    content: MessageContent::Text(_),
                    name: None
                }]
            ) {
            match &annotated.messages[0] {
                Message::User {
                    content: MessageContent::Text(text),
                    ..
                } => Json::String(text.clone()),
                _ => unreachable!(),
            }
        } else {
            Json::Array(super::encode_changed_items(
                &annotated.messages,
                &baseline.messages,
                obj.get("input").and_then(Json::as_array).map(Vec::as_slice),
                encode_responses_input_item,
            )?)
        };
        obj.insert("input".into(), input);
    }
    if annotated.instructions != baseline.instructions {
        let instructions = match &annotated.instructions {
            Some(MessageContent::Text(text)) => Some(Json::String(text.clone())),
            Some(MessageContent::Parts(_)) => {
                return Err(FlowError::InvalidArgument(
                    "OpenAI Responses instructions cannot contain content parts".into(),
                ));
            }
            None => None,
        };
        set_or_remove_json(obj, "instructions", instructions);
    }
    Ok(())
}

fn patch_responses_model_and_params(
    obj: &mut serde_json::Map<String, Json>,
    annotated: &AnnotatedLlmRequest,
    baseline: &AnnotatedLlmRequest,
) -> Result<()> {
    if annotated.model != baseline.model {
        set_or_remove_json(obj, "model", annotated.model.clone().map(Json::String));
    }
    if annotated.params != baseline.params {
        let edited = annotated.params.as_ref();
        let before = baseline.params.as_ref();
        let stop = edited.and_then(|params| params.stop.as_ref());
        if stop != before.and_then(|params| params.stop.as_ref()) && stop.is_some() {
            return Err(FlowError::InvalidArgument(
                "OpenAI Responses does not support stop sequences".into(),
            ));
        }
        for (key, value, old_value) in [
            (
                "temperature",
                edited.and_then(|params| params.temperature),
                before.and_then(|params| params.temperature),
            ),
            (
                "top_p",
                edited.and_then(|params| params.top_p),
                before.and_then(|params| params.top_p),
            ),
        ] {
            if value != old_value {
                set_or_remove_json(obj, key, value.map(json_f64));
            }
        }
        let max_tokens = edited.and_then(|params| params.max_tokens);
        if max_tokens != before.and_then(|params| params.max_tokens) {
            set_or_remove_json(obj, "max_output_tokens", max_tokens.map(Json::from));
        }
    }
    Ok(())
}

fn patch_responses_tools(
    obj: &mut serde_json::Map<String, Json>,
    annotated: &AnnotatedLlmRequest,
    baseline: &AnnotatedLlmRequest,
) -> Result<()> {
    if annotated.tools != baseline.tools {
        let tools = annotated
            .tools
            .as_deref()
            .map(|tools| {
                super::encode_changed_items_with_patch(
                    tools,
                    baseline.tools.as_deref().unwrap_or(&[]),
                    obj.get("tools").and_then(Json::as_array).map(Vec::as_slice),
                    encode_responses_tool,
                    patch_responses_tool,
                )
            })
            .transpose()?
            .map(Json::Array);
        set_or_remove_json(obj, "tools", tools);
    }
    if annotated.tool_choice != baseline.tool_choice {
        let tool_choice = match (&annotated.tool_choice, &baseline.tool_choice) {
            (Some(edited), Some(before)) => {
                let edited = encode_responses_tool_choice(edited)?;
                let before = encode_responses_tool_choice(before)?;
                Some(match obj.get("tool_choice") {
                    Some(original) => super::patch_changed_json(original, &before, &edited)?,
                    None => edited,
                })
            }
            (Some(edited), None) => Some(encode_responses_tool_choice(edited)?),
            (None, _) => None,
        };
        set_or_remove_json(obj, "tool_choice", tool_choice);
    }
    Ok(())
}

fn patch_responses_common_fields(
    obj: &mut serde_json::Map<String, Json>,
    annotated: &AnnotatedLlmRequest,
    baseline: &AnnotatedLlmRequest,
) {
    for (key, value, old_value) in [
        ("truncation", &annotated.truncation, &baseline.truncation),
        ("reasoning", &annotated.reasoning, &baseline.reasoning),
        ("include", &annotated.include, &baseline.include),
        ("metadata", &annotated.metadata, &baseline.metadata),
    ] {
        if value != old_value {
            set_or_remove_json(obj, key, value.clone());
        }
    }
    for (key, value, old_value) in [
        (
            "previous_response_id",
            &annotated.previous_response_id,
            &baseline.previous_response_id,
        ),
        ("user", &annotated.user, &baseline.user),
        (
            "service_tier",
            &annotated.service_tier,
            &baseline.service_tier,
        ),
    ] {
        if value != old_value {
            set_or_remove_json(obj, key, value.clone().map(Json::String));
        }
    }
    for (key, value, old_value) in [
        ("store", annotated.store, baseline.store),
        (
            "parallel_tool_calls",
            annotated.parallel_tool_calls,
            baseline.parallel_tool_calls,
        ),
        ("stream", annotated.stream, baseline.stream),
    ] {
        if value != old_value {
            set_or_remove_json(obj, key, value.map(Json::Bool));
        }
    }
    for (key, value, old_value) in [
        (
            "max_output_tokens",
            annotated.max_output_tokens,
            baseline.max_output_tokens,
        ),
        (
            "max_tool_calls",
            annotated.max_tool_calls,
            baseline.max_tool_calls,
        ),
        (
            "top_logprobs",
            annotated.top_logprobs,
            baseline.top_logprobs,
        ),
    ] {
        if value != old_value {
            set_or_remove_json(obj, key, value.map(Json::from));
        }
    }
}

// ---------------------------------------------------------------------------
// LlmResponseCodec implementation
// ---------------------------------------------------------------------------

impl LlmResponseCodec for OpenAIResponsesCodec {
    fn redaction(&self) -> Option<&dyn nemo_relay_types::codec::redaction::LlmResponseRedaction> {
        Some(self)
    }

    fn codec_identity(&self) -> LlmCodecIdentity {
        LlmCodecIdentity::BuiltIn(BuiltinLlmCodec::OpenAiResponses)
    }

    fn decode_response(&self, response: &Json) -> Result<AnnotatedLlmResponse> {
        // The provider payload is already JSON. Clone its retained array directly
        // instead of deserializing every nested value through Serde a second time.
        let decode = || -> std::result::Result<RawResponsesResponse, serde_json::Error> {
            let Some(object) = response.as_object() else {
                return RawResponsesResponse::deserialize(response);
            };
            let fields = object
                .iter()
                .filter(|(key, _)| key.as_str() != "output")
                .map(|(key, value)| (key.as_str(), value));
            let mut raw =
                RawResponsesResponse::deserialize(serde::de::value::MapDeserializer::new(fields))?;
            raw.output = match object.get("output") {
                None | Some(Json::Null) => None,
                Some(Json::Array(items)) => Some(items.clone()),
                // Preserve the codec's existing validation for malformed arrays.
                Some(value) => Some(Vec::<Json>::deserialize(value)?),
            };
            Ok(raw)
        };
        let raw = decode().map_err(|e| {
            FlowError::InvalidArgument(format!("OpenAI Responses response decode: {e}"))
        })?;

        let (content_parts, tool_calls) = collect_output_parts(raw.output.as_deref());
        let message = crate::response::message_from_content_parts(content_parts)
            .or_else(|| top_level_output_text(response));
        let tool_calls = optional_vec(tool_calls);

        // Map finish reason from status + incomplete_details.
        let finish_reason =
            map_responses_finish_reason(raw.status.as_deref(), raw.incomplete_details.as_ref());

        let input_tokens_details = raw.usage.as_ref().and_then(|u| {
            u.input_tokens_details
                .as_ref()
                .map(input_tokens_details_to_json)
        });
        let output_tokens_details = raw.usage.as_ref().and_then(|u| {
            u.output_tokens_details
                .as_ref()
                .map(output_tokens_details_to_json)
        });

        // Map usage.
        let usage = raw.usage.map(|u| {
            let cache_read_tokens = u
                .input_tokens_details
                .as_ref()
                .and_then(|details| details.cached_tokens);
            Usage {
                prompt_tokens: u.input_tokens,
                completion_tokens: u.output_tokens,
                total_tokens: u.total_tokens,
                cache_read_tokens,
                cache_write_tokens: None,
                uncached_input_tokens: u
                    .input_tokens
                    .zip(cache_read_tokens)
                    .and_then(|(total, cached)| total.checked_sub(cached)),
                cost: provider_reported_cost(u.provider_cost, u.cost),
            }
        });

        // Build API-specific fields.
        let api_specific = Some(ApiSpecificResponse::OpenAIResponses {
            output_items: raw.output,
            status: raw.status,
            incomplete_details: raw.incomplete_details,
            previous_response_id: raw.previous_response_id,
            store: raw.store,
            service_tier: raw.service_tier,
            truncation: raw.truncation,
            reasoning: raw.reasoning,
            input_tokens_details,
            output_tokens_details,
        });

        Ok(AnnotatedLlmResponse {
            id: raw.id,
            model: raw.model,
            message,
            tool_calls,
            finish_reason,
            usage,
            reasoning_parts: crate::reasoning::parts(
                crate::resolve::ProviderSurface::OpenAIResponses,
                response,
            ),
            optimization_summary: None,
            api_specific,
            extra: crate::reasoning::response_extras(raw.extra),
        })
    }
}

// ---------------------------------------------------------------------------
// LlmCodec implementation
// ---------------------------------------------------------------------------

impl LlmCodec for OpenAIResponsesCodec {
    fn redaction(&self) -> Option<&dyn nemo_relay_types::codec::redaction::LlmRequestRedaction> {
        Some(self)
    }

    fn codec_identity(&self) -> LlmCodecIdentity {
        LlmCodecIdentity::BuiltIn(BuiltinLlmCodec::OpenAiResponses)
    }

    fn decode(&self, request: &LlmRequest) -> Result<AnnotatedLlmRequest> {
        let obj = super::request_object(request)?;
        let input = obj.get("input").ok_or_else(|| {
            FlowError::InvalidArgument("OpenAI Responses request is missing input".into())
        })?;
        let codex_dialect = obj
            .get("client_metadata")
            .and_then(Json::as_object)
            .and_then(|metadata| metadata.get("x-codex-installation-id"))
            .and_then(Json::as_str)
            .is_some_and(|installation_id| !installation_id.is_empty());
        let messages = if let Some(input) = input.as_str() {
            vec![Message::User {
                content: MessageContent::Text(input.to_string()),
                name: None,
            }]
        } else {
            input
                .as_array()
                .ok_or_else(|| {
                    FlowError::InvalidArgument(
                        "OpenAI Responses input must be a string or an array".into(),
                    )
                })?
                .iter()
                .map(|item| decode_responses_input_item(item, codex_dialect))
                .collect::<Result<Vec<_>>>()?
        };
        let instructions = match obj.get("instructions") {
            Some(Json::String(instructions)) => Some(MessageContent::Text(instructions.clone())),
            Some(Json::Null) | None => None,
            Some(_) => {
                return Err(FlowError::InvalidArgument(
                    "OpenAI Responses instructions must be a string or null".into(),
                ));
            }
        };
        let model = super::optional_string(obj, "model", "OpenAI Responses")?;
        let temperature = super::optional_f64(obj, "temperature", "OpenAI Responses")?;
        let top_p = super::optional_f64(obj, "top_p", "OpenAI Responses")?;
        let max_tokens = super::optional_u64(obj, "max_output_tokens", "OpenAI Responses")?;
        let params = if temperature.is_some() || max_tokens.is_some() || top_p.is_some() {
            Some(GenerationParams {
                temperature,
                max_tokens,
                top_p,
                stop: None,
            })
        } else {
            None
        };
        let tools = obj
            .get("tools")
            .map(|value| {
                value
                    .as_array()
                    .ok_or_else(|| {
                        FlowError::InvalidArgument("OpenAI Responses tools must be an array".into())
                    })?
                    .iter()
                    .map(decode_responses_tool)
                    .collect::<Result<Vec<_>>>()
            })
            .transpose()?;
        let tool_choice = obj
            .get("tool_choice")
            .map(decode_openai_or_anthropic_tool_choice);
        let store = super::optional_bool(obj, "store", "OpenAI Responses")?;
        let previous_response_id =
            super::optional_string(obj, "previous_response_id", "OpenAI Responses")?;
        let user = super::optional_string(obj, "user", "OpenAI Responses")?;
        let service_tier = super::optional_string(obj, "service_tier", "OpenAI Responses")?;
        let parallel_tool_calls = decode_openai_or_anthropic_parallel_tool_calls(obj)?;
        let max_tool_calls = super::optional_u64(obj, "max_tool_calls", "OpenAI Responses")?;
        let top_logprobs = super::optional_u64(obj, "top_logprobs", "OpenAI Responses")?;
        let stream = super::optional_bool(obj, "stream", "OpenAI Responses")?;
        let background = super::optional_bool(obj, "background", "OpenAI Responses")?;
        let prompt_cache_key = super::optional_string(obj, "prompt_cache_key", "OpenAI Responses")?;
        let prompt_cache_retention =
            super::optional_string(obj, "prompt_cache_retention", "OpenAI Responses")?;
        let safety_identifier =
            super::optional_string(obj, "safety_identifier", "OpenAI Responses")?;
        let reasoning = super::optional_object(obj, "reasoning", "OpenAI Responses")?;
        let include = super::optional_array(obj, "include", "OpenAI Responses")?;
        let metadata = super::optional_object(obj, "metadata", "OpenAI Responses")?;
        let context_management =
            super::optional_array(obj, "context_management", "OpenAI Responses")?;
        let moderation = super::optional_object(obj, "moderation", "OpenAI Responses")?;
        let prompt = super::optional_object(obj, "prompt", "OpenAI Responses")?;
        let prompt_cache_options =
            super::optional_object(obj, "prompt_cache_options", "OpenAI Responses")?;
        let stream_options = super::optional_object(obj, "stream_options", "OpenAI Responses")?;
        let text = super::optional_object(obj, "text", "OpenAI Responses")?;
        let extra: serde_json::Map<String, Json> = obj
            .iter()
            .filter(|(k, _)| !MODELED_REQUEST_KEYS.contains(&k.as_str()))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();
        Ok(AnnotatedLlmRequest {
            messages,
            instructions,
            model,
            params,
            tools,
            tool_choice,
            store,
            previous_response_id,
            truncation: obj.get("truncation").cloned(),
            reasoning,
            include,
            user,
            metadata,
            service_tier,
            parallel_tool_calls,
            max_output_tokens: max_tokens,
            max_tool_calls,
            top_logprobs,
            stream,
            api_specific: Some(ApiSpecificRequest::OpenAIResponses {
                background,
                context_management,
                conversation: obj.get("conversation").cloned(),
                moderation,
                prompt,
                prompt_cache_key,
                prompt_cache_options,
                prompt_cache_retention,
                safety_identifier,
                stream_options,
                text,
            }),
            extra,
        })
    }

    fn encode(&self, annotated: &AnnotatedLlmRequest, original: &LlmRequest) -> Result<LlmRequest> {
        let baseline = self.decode(original)?;
        self.encode_with_baseline(annotated, original, &baseline)
    }

    fn encode_with_baseline(
        &self,
        annotated: &AnnotatedLlmRequest,
        original: &LlmRequest,
        baseline: &AnnotatedLlmRequest,
    ) -> Result<LlmRequest> {
        self.encode_owned_with_baseline(annotated, original.clone(), baseline)
    }

    fn encode_owned_with_baseline(
        &self,
        annotated: &AnnotatedLlmRequest,
        mut original: LlmRequest,
        baseline: &AnnotatedLlmRequest,
    ) -> Result<LlmRequest> {
        let obj = super::original_object(&mut original)?;
        patch_responses_messages(obj, annotated, baseline)?;
        patch_responses_model_and_params(obj, annotated, baseline)?;
        patch_responses_tools(obj, annotated, baseline)?;
        patch_responses_common_fields(obj, annotated, baseline);
        patch_responses_api_specific(obj, &annotated.api_specific, &baseline.api_specific)?;
        patch_extra_fields(obj, &baseline.extra, &annotated.extra);

        Ok(original)
    }
}

// ---------------------------------------------------------------------------
// Streaming codec
// ---------------------------------------------------------------------------

/// Streaming counterpart to [`OpenAIResponsesCodec`].
///
/// Replays the OpenAI Responses SSE event sequence into the same JSON shape the API returns for a
/// non-streaming request (`{id, model, status, output, usage, incomplete_details, ...}`). Once
/// finalized, the assembled JSON can be fed back through [`OpenAIResponsesCodec::decode_response`]
/// to produce the canonical [`AnnotatedLlmResponse`].
///
/// # Strategy
///
/// The Responses API is a relatively forgiving streaming target because every event carries
/// either the full `response` snapshot (`response.created`, `response.in_progress`,
/// `response.completed`, `response.failed`, `response.incomplete`) or the final-state output item
/// (`response.output_item.done`). We:
///
/// 1. Track the latest `response` snapshot until the first final response event
///    (`completed`, `failed`, or `incomplete`). Keep that snapshot for the rest of the stream.
/// 2. Track output items by `output_index` — `output_item.done` events deliver the final per-item
///    state, used as a fallback when the terminal `response.output` is missing or empty.
/// 3. Retain text, refusal, and function-argument deltas provisionally for supplied output items.
///    Completed content parts and output items replace provisional data, so interrupted streams
///    retain observed content without duplicating it when a completed snapshot arrives.
///
/// Use [`StreamingCodec::validate_stream`](nemo_relay_types::codec::streaming::StreamingCodec::validate_stream)
/// with this instance's collector and finalizer to report provider failures and streams that end
/// before a final event.
///
/// Internal state lives behind `Arc<Mutex<...>>` so the `&self`-produced collector and finalizer
/// closures share access. Each instance is single-use because [`LlmFinalizerFn`] consumes the
/// finalize step.
///
/// [`AnnotatedLlmResponse`]: nemo_relay_types::codec::response::AnnotatedLlmResponse
/// [`LlmFinalizerFn`]: nemo_relay_types::api::runtime::LlmFinalizerFn
pub struct OpenAIResponsesStreamingCodec {
    state: std::sync::Arc<std::sync::Mutex<OpenAIResponsesStreamingState>>,
}

impl OpenAIResponsesStreamingCodec {
    /// Creates a fresh streaming codec with empty accumulator state.
    pub fn new() -> Self {
        Self {
            state: std::sync::Arc::new(std::sync::Mutex::new(
                OpenAIResponsesStreamingState::default(),
            )),
        }
    }
}

impl Default for OpenAIResponsesStreamingCodec {
    fn default() -> Self {
        Self::new()
    }
}

impl nemo_relay_types::codec::streaming::StreamingCodec for OpenAIResponsesStreamingCodec {
    /// Forwards a failed response or error event before reporting its error on the next poll.
    /// Reports an error at EOF unless a final response event was seen.
    ///
    /// The check passes when this stream forwarded a final response event or when this codec's
    /// collector recorded one. Middleware between this stream and the collector can drain the
    /// source first, so a clean EOF does not mean the collector has finished: the finalizer
    /// reflects only the events that reached the collector.
    fn validate_stream(&self, stream: LlmJsonStream) -> LlmJsonStream {
        LlmJsonStream::from_closeable(ResponsesCompletionStream {
            inner: stream,
            state: std::sync::Arc::clone(&self.state),
            terminal_forwarded: false,
            provider_error: None,
            ended: false,
        })
    }

    /// Collects response snapshots and output items into this codec's shared state.
    fn collector(&self) -> nemo_relay_types::api::runtime::LlmCollectorFn {
        let state = std::sync::Arc::clone(&self.state);
        Box::new(move |event: Json| -> Result<()> {
            let mut guard = state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.observe(&event);
            Ok(())
        })
    }

    fn borrowed_collector(&self) -> Option<nemo_relay_types::api::runtime::LlmBorrowedCollectorFn> {
        let state = std::sync::Arc::clone(&self.state);
        Some(Box::new(move |event: &Json| -> Result<()> {
            let mut guard = state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.observe(event);
            Ok(())
        }))
    }

    /// Takes the collected state and returns the final provider response.
    fn finalizer(&self) -> nemo_relay_types::api::runtime::LlmFinalizerFn {
        let state = std::sync::Arc::clone(&self.state);
        Box::new(move || -> Json {
            let mut guard = state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            std::mem::take(&mut *guard).finalize()
        })
    }
}

/// Checks completion for the paired Responses collector while preserving producer cleanup.
///
/// The stream notes terminal events as it forwards them. The paired collector records them into
/// the shared state only when the runtime wrapper receives them, and middleware between this
/// stream and that wrapper can poll the source to its end first. The end-of-stream check
/// therefore accepts either signal instead of depending on consumer ordering.
///
/// The forwarded signal describes the source as this codec emits it, which is what the provider
/// delivered. Middleware that later drops the final event does not turn the stream into an
/// incomplete one here; the finalized response then lacks that event's snapshot.
struct ResponsesCompletionStream {
    inner: LlmJsonStream,
    state: std::sync::Arc<std::sync::Mutex<OpenAIResponsesStreamingState>>,
    // Keep failure precedence aligned with the collector's first-terminal snapshot, even when
    // middleware reads the source before the collector runs.
    terminal_forwarded: bool,
    provider_error: Option<FlowError>,
    ended: bool,
}

impl Stream for ResponsesCompletionStream {
    type Item = Result<Json>;

    /// Forwards events and reports provider failures before polling the source again.
    fn poll_next(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        let this = self.get_mut();
        if this.ended {
            return Poll::Ready(None);
        }
        if let Some(error) = this.provider_error.take() {
            this.ended = true;
            return Poll::Ready(Some(Err(error)));
        }
        match Pin::new(&mut this.inner).poll_next(cx) {
            Poll::Ready(Some(Ok(event))) => {
                if !this.terminal_forwarded {
                    if event.get("type").and_then(Json::as_str) == Some("error") {
                        this.provider_error = Some(responses_stream_error(&event));
                    } else if is_terminal_response_event(&event) {
                        this.terminal_forwarded = true;
                        if event.get("type").and_then(Json::as_str) == Some("response.failed") {
                            this.provider_error = Some(responses_stream_error(&event));
                        }
                    }
                }
                Poll::Ready(Some(Ok(event)))
            }
            Poll::Ready(None) => {
                this.ended = true;
                let completed = this.terminal_forwarded
                    || this
                        .state
                        .lock()
                        .unwrap_or_else(|poisoned| poisoned.into_inner())
                        .terminal_response_received;
                if completed {
                    Poll::Ready(None)
                } else {
                    log::warn!(
                        target: "nemo_relay.runtime",
                        event = "llm_stream_incomplete",
                        reason = "missing_terminal_response";
                        "Responses stream ended before its final response event"
                    );
                    Poll::Ready(Some(Err(FlowError::Internal(
                        "stream ended before its final response event".to_string(),
                    ))))
                }
            }
            Poll::Ready(Some(Err(error))) => {
                this.ended = true;
                Poll::Ready(Some(Err(error)))
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

/// Describes a provider failure from a `response.failed` or standalone `error` event.
fn responses_stream_error(event: &Json) -> FlowError {
    let error = if event.get("type").and_then(Json::as_str) == Some("error") {
        Some(event)
    } else {
        event
            .get("response")
            .and_then(|response| response.get("error"))
    };
    let code = error
        .and_then(|error| error.get("code"))
        .and_then(Json::as_str)
        .unwrap_or("error");
    let message = error
        .and_then(|error| error.get("message"))
        .and_then(Json::as_str)
        .unwrap_or("response failed");
    // An in-stream failure must not enter the retryable upstream-dispatch path after output.
    FlowError::Internal(format!(
        "OpenAI Responses stream reported {code}: {message}"
    ))
}

impl LlmStreamInner for ResponsesCompletionStream {
    /// Releases the source's lifecycle guards when the managed stream ends.
    fn terminalize(self: Pin<&mut Self>) {
        let this = self.get_mut();
        this.ended = true;
        this.inner.terminalize();
    }

    /// Stops the source and waits for its cleanup.
    fn close(self: Pin<&mut Self>) -> Pin<Box<dyn Future<Output = Result<()>> + Send + '_>> {
        let this = self.get_mut();
        this.ended = true;
        Box::pin(this.inner.close())
    }
}

#[derive(Debug, Default)]
struct OpenAIResponsesStreamingState {
    /// Latest response snapshot. Keep the first final response even if more snapshots arrive.
    response: Option<serde_json::Map<String, Json>>,
    terminal_response_received: bool,
    /// A nonempty terminal output makes per-item fallback data unnecessary.
    has_terminal_output: bool,
    /// Items keyed by `output_index`. Captured from `response.output_item.added` (initial) and
    /// replaced on `response.output_item.done` (final). Used as a fallback for `output` when the
    /// terminal `response` snapshot lacks it.
    items: std::collections::BTreeMap<usize, ResponsesStreamingItem>,
}

/// Provisional data belongs to a supplied item; no item metadata is inferred from deltas.
#[derive(Debug)]
struct ResponsesStreamingItem {
    item: Json,
    complete: bool,
    tool_input_complete: bool,
    content: Option<std::collections::BTreeMap<u64, ResponsesStreamingPart>>,
}

#[derive(Debug)]
struct ResponsesStreamingPart {
    part: Json,
    complete: bool,
}

impl ResponsesStreamingItem {
    fn new(mut item: Json, complete: bool) -> Self {
        let content = if !complete && item.get("content").is_some_and(Json::is_array) {
            let Json::Array(parts) = std::mem::take(&mut item["content"]) else {
                unreachable!("content was checked to be an array");
            };
            Some(
                parts
                    .into_iter()
                    .enumerate()
                    .map(|(index, part)| {
                        (
                            index as u64,
                            ResponsesStreamingPart {
                                part,
                                complete: false,
                            },
                        )
                    })
                    .collect(),
            )
        } else {
            None
        };
        Self {
            item,
            complete,
            tool_input_complete: false,
            content,
        }
    }

    fn observe_content(&mut self, event: &Json, event_type: &str) {
        if self.complete || self.item.get("type").and_then(Json::as_str) != Some("message") {
            return;
        }
        let Some(index) = event.get("content_index").and_then(Json::as_u64) else {
            return;
        };
        if matches!(
            event_type,
            "response.content_part.added" | "response.content_part.done"
        ) {
            let Some(part) = event.get("part").filter(|part| part.is_object()) else {
                return;
            };
            let content = self.content.get_or_insert_with(Default::default);
            if event_type == "response.content_part.done" {
                content.insert(
                    index,
                    ResponsesStreamingPart {
                        part: part.clone(),
                        complete: true,
                    },
                );
            } else {
                content
                    .entry(index)
                    .or_insert_with(|| ResponsesStreamingPart {
                        part: part.clone(),
                        complete: false,
                    });
            }
            return;
        }
        let (kind, field, done) = match event_type {
            "response.output_text.delta" => ("output_text", "text", false),
            "response.output_text.done" => ("output_text", "text", true),
            "response.refusal.delta" => ("refusal", "refusal", false),
            "response.refusal.done" => ("refusal", "refusal", true),
            _ => return,
        };
        let Some(text) = event
            .get(if done { field } else { "delta" })
            .and_then(Json::as_str)
        else {
            return;
        };
        let part = self
            .content
            .get_or_insert_with(Default::default)
            .entry(index)
            .or_insert_with(|| ResponsesStreamingPart {
                part: serde_json::json!({"type": kind}),
                complete: false,
            });
        if !part.complete && part.part.get("type").and_then(Json::as_str) == Some(kind) {
            update_streamed_string(&mut part.part, field, text, done);
            part.complete = done;
        }
    }

    fn observe_tool_input(&mut self, event: &Json, kind: &str, field: &str, done: bool) {
        if self.complete
            || self.tool_input_complete
            || self.item.get("type").and_then(Json::as_str) != Some(kind)
        {
            return;
        }
        let Some(text) = event
            .get(if done { field } else { "delta" })
            .and_then(Json::as_str)
        else {
            return;
        };
        update_streamed_string(&mut self.item, field, text, done);
        self.tool_input_complete = done;
    }

    fn can_replace_snapshot(&self) -> bool {
        if self.complete || self.tool_input_complete {
            return true;
        }
        let has_text = |value: &Json, field: &str| {
            value
                .get(field)
                .and_then(Json::as_str)
                .is_some_and(|s| !s.is_empty())
        };
        let item_payload = match self.item.get("type").and_then(Json::as_str) {
            Some("function_call") => has_text(&self.item, "arguments"),
            Some("custom_tool_call") => has_text(&self.item, "input"),
            Some("output_text") => has_text(&self.item, "text"),
            Some("reasoning") => self
                .item
                .get("summary")
                .and_then(Json::as_array)
                .is_some_and(|parts| !parts.is_empty()),
            _ => false,
        };
        item_payload
            || self
                .content
                .iter()
                .flat_map(|parts| parts.values())
                .any(|part| {
                    // An empty output_text part can announce a slot before any text arrives.
                    // Completed parts and explicit refusals (including "") carry content.
                    part.complete
                        || match part.part.get("type").and_then(Json::as_str) {
                            Some("output_text") => has_text(&part.part, "text"),
                            Some("refusal") => {
                                part.part.get("refusal").is_some_and(Json::is_string)
                            }
                            kind => kind.is_some(),
                        }
                })
    }

    fn finalize(mut self) -> Json {
        if let Some(content) = self.content {
            self.item["content"] =
                Json::Array(content.into_values().map(|part| part.part).collect());
        }
        self.item
    }
}

/// Deltas append; a completed field replaces the provisional string, including an empty one.
fn update_streamed_string(object: &mut Json, field: &str, text: &str, done: bool) {
    if !done && let Some(Json::String(current)) = object.get_mut(field) {
        current.push_str(text);
    } else {
        object[field] = Json::String(text.to_owned());
    }
}

impl OpenAIResponsesStreamingState {
    /// Records a supported response snapshot or output item.
    fn observe(&mut self, event: &Json) {
        let event_type = event.get("type").and_then(Json::as_str).unwrap_or("");
        match event_type {
            "response.created"
            | "response.in_progress"
            | "response.completed"
            | "response.failed"
            | "response.incomplete" => self.observe_response_snapshot(event),
            "response.output_item.added" | "response.output_item.done" => {
                self.observe_output_item(event);
            }
            "response.content_part.added"
            | "response.content_part.done"
            | "response.output_text.delta"
            | "response.output_text.done"
            | "response.refusal.delta"
            | "response.refusal.done"
            | "response.function_call_arguments.delta"
            | "response.function_call_arguments.done"
            | "response.custom_tool_call_input.delta"
            | "response.custom_tool_call_input.done" => {
                if self.has_terminal_output {
                    return;
                }
                let Some(index) = event.get("output_index").and_then(Json::as_u64) else {
                    return;
                };
                let Some(item) = self.items.get_mut(&(index as usize)) else {
                    return;
                };
                match event_type {
                    "response.function_call_arguments.delta"
                    | "response.function_call_arguments.done" => {
                        item.observe_tool_input(
                            event,
                            "function_call",
                            "arguments",
                            event_type.ends_with(".done"),
                        );
                    }
                    "response.custom_tool_call_input.delta"
                    | "response.custom_tool_call_input.done" => {
                        item.observe_tool_input(
                            event,
                            "custom_tool_call",
                            "input",
                            event_type.ends_with(".done"),
                        );
                    }
                    _ => item.observe_content(event, event_type),
                }
            }
            // Unknown provider events remain opaque to aggregation.
            _ => {}
        }
    }

    /// Keeps the latest snapshot until the first final response arrives.
    fn observe_response_snapshot(&mut self, event: &Json) {
        if self.terminal_response_received {
            return;
        }
        let Some(response) = event.get("response") else {
            return;
        };
        if let Json::Object(map) = response {
            self.terminal_response_received = is_terminal_response_event(event);
            self.has_terminal_output = self.terminal_response_received
                && map
                    .get("output")
                    .and_then(Json::as_array)
                    .is_some_and(|output| !output.is_empty());
            if self.has_terminal_output {
                self.items.clear();
            }
            self.response = Some(map.clone());
        }
    }

    /// Stores the latest output item at its provider index.
    fn observe_output_item(&mut self, event: &Json) {
        if self.has_terminal_output {
            return;
        }
        let Some(index) = event.get("output_index").and_then(Json::as_u64) else {
            return;
        };
        let Some(item) = event.get("item") else {
            return;
        };
        if event.get("type").and_then(Json::as_str) == Some("response.output_item.done") {
            self.items.insert(
                index as usize,
                ResponsesStreamingItem::new(item.clone(), true),
            );
        } else {
            self.items
                .entry(index as usize)
                .or_insert_with(|| ResponsesStreamingItem::new(item.clone(), false));
        }
    }

    /// Builds a response, filling missing output from the collected items.
    fn finalize(self) -> Json {
        let mut output = self.response.unwrap_or_default();
        if !self.items.is_empty() {
            let mut items = match output.remove("output") {
                Some(Json::Array(items)) => items,
                _ => Vec::new(),
            };
            // Collected indices are sorted. Append sparse fallback items without padding.
            for (index, item) in self.items {
                if let Some(snapshot) = items.get_mut(index) {
                    if item.can_replace_snapshot() {
                        *snapshot = item.finalize();
                    }
                } else {
                    items.push(item.finalize());
                }
            }
            output.insert("output".to_string(), Json::Array(items));
        }
        Json::Object(output)
    }
}

/// Returns whether the event contains a final response snapshot.
fn is_terminal_response_event(event: &Json) -> bool {
    matches!(
        event.get("type").and_then(Json::as_str),
        Some("response.completed" | "response.failed" | "response.incomplete")
    ) && event.get("response").is_some_and(Json::is_object)
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[path = "../tests/unit/openai_responses_tests.rs"]
mod tests;
