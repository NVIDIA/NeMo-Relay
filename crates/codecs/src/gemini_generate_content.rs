// SPDX-FileCopyrightText: Copyright (c) 2026-2027, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Built-in codec for the Gemini generateContent API.
//!
//! Implements [`LlmCodec`] (request decode/encode) and [`LlmResponseCodec`]
//! (response decode) for the Gemini generateContent API format.
//!
//! Gemini function-call IDs are normalized as tool-call IDs and echoed in
//! `functionResponse.id`. For legacy responses that omit an ID, the codec uses
//! the function name only when it is unambiguous; duplicate effective IDs are
//! rejected because their function responses cannot be correlated safely.

use std::collections::{HashMap, HashSet};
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
    AnnotatedLlmRequest, ContentPart, FunctionCall, FunctionDefinition, GenerationParams, Message,
    MessageContent, ToolCall, ToolDefinition,
};
use super::resolve::{ProviderSurface, ProviderSurfaceDescriptor};
use super::response::{AnnotatedLlmResponse, FinishReason, ResponseToolCall, Usage};
use super::traits::{LlmCodec, LlmResponseCodec};
use nemo_relay_types::codec::billing::SeparateUsageCounts;

const GEMINI_PROVIDER: &str = "gemini";

// ---------------------------------------------------------------------------
// Public codec struct
// ---------------------------------------------------------------------------

/// Built-in codec for the Gemini generateContent API.
pub struct GeminiGenerateContentCodec;

pub(crate) const PROVIDER_SURFACE: ProviderSurfaceDescriptor = ProviderSurfaceDescriptor {
    surface: ProviderSurface::GeminiGenerateContent,
    detect_request: |obj, _hint| obj.contains_key("contents"),
    detect_response: detect_gemini_response,
    decode_request: |request| GeminiGenerateContentCodec.decode(request),
    decode_response: |raw| GeminiGenerateContentCodec.decode_response(raw),
    codec_name: "gemini_generate_content",
    request_codec: || std::sync::Arc::new(GeminiGenerateContentCodec),
    response_codec: || std::sync::Arc::new(GeminiGenerateContentCodec),
    streaming_codec: || Box::new(GeminiGenerateContentStreamingCodec::new()),
};

// ---------------------------------------------------------------------------
// Private serde intermediates for response decode
// ---------------------------------------------------------------------------

#[derive(Deserialize)]
struct RawGeminiGenerateContentResponse {
    candidates: Option<Vec<RawCandidate>>,
    #[serde(rename = "usageMetadata")]
    usage_metadata: Option<RawUsageMetadata>,
    #[serde(rename = "modelVersion")]
    model_version: Option<String>,
    #[serde(rename = "responseId")]
    response_id: Option<String>,
    #[serde(flatten)]
    extra: serde_json::Map<String, Json>,
}

#[derive(Deserialize)]
struct RawCandidate {
    content: Option<RawContent>,
    #[serde(rename = "finishReason")]
    finish_reason: Option<String>,
    #[serde(flatten)]
    extra: serde_json::Map<String, Json>,
}

#[derive(Deserialize)]
struct RawContent {
    parts: Option<Vec<Json>>,
}

#[derive(Deserialize)]
struct RawUsageMetadata {
    #[serde(
        rename = "promptTokenCount",
        default,
        deserialize_with = "deserialize_token_count"
    )]
    prompt_token_count: Option<u64>,
    #[serde(
        rename = "candidatesTokenCount",
        default,
        deserialize_with = "deserialize_token_count"
    )]
    candidates_token_count: Option<u64>,
    #[serde(
        rename = "totalTokenCount",
        default,
        deserialize_with = "deserialize_token_count"
    )]
    total_token_count: Option<u64>,
    #[serde(
        rename = "cachedContentTokenCount",
        default,
        deserialize_with = "deserialize_token_count"
    )]
    cached_content_token_count: Option<u64>,
    #[serde(
        rename = "thoughtsTokenCount",
        default,
        deserialize_with = "deserialize_token_count"
    )]
    thoughts_token_count: Option<u64>,
    #[serde(
        rename = "toolUsePromptTokenCount",
        default,
        deserialize_with = "deserialize_token_count"
    )]
    tool_use_prompt_token_count: Option<u64>,
}

// NAPI represents JavaScript numbers above u32::MAX as JSON floats. Accept
// integral floats without weakening the unsigned integer range checks.
fn deserialize_token_count<'de, D>(deserializer: D) -> std::result::Result<Option<u64>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    let Some(number) = Option::<serde_json::Number>::deserialize(deserializer)? else {
        return Ok(None);
    };
    if let Some(count) = number.as_u64() {
        return Ok(Some(count));
    }
    if let Some(count) = number.as_f64() {
        // u64::MAX rounds up to 2^64 as f64, so the upper bound is exclusive.
        if count.is_finite() && (0.0..u64::MAX as f64).contains(&count) && count.fract() == 0.0 {
            return Ok(Some(count as u64));
        }
    }
    Err(serde::de::Error::custom(
        "token count must be an integer in the u64 range",
    ))
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

/// Top-level request keys modeled by this codec; all others go into `extra`.
const MODELED_REQUEST_KEYS: &[&str] = &[
    "contents",
    "systemInstruction",
    "tools",
    "generationConfig",
    "model",
    "stream",
];

/// Map Gemini `finishReason` (and presence of `functionCall` parts) to [`FinishReason`].
///
/// Explicit provider reasons are always honored first. The `has_tool_calls` heuristic
/// is only applied when the provider either omits the reason entirely or signals
/// successful generation (`STOP` / `TOOL_CODE` / `FINISH_REASON_UNSPECIFIED` / empty).
/// This prevents `MAX_TOKENS`, safety reasons, or error codes like
/// `MALFORMED_FUNCTION_CALL` from being obscured by the presence of function-call parts.
///
/// Reference (GenerateContent API):
/// - absent / empty / `FINISH_REASON_UNSPECIFIED` → derive from content (ToolUse or None)
/// - `STOP` → Complete; or ToolUse when function-call parts are present
/// - `TOOL_CODE` → ToolUse
/// - `MAX_TOKENS` → Length
/// - `SAFETY` / `RECITATION` / `BLOCKLIST` / `PROHIBITED_CONTENT` / `SPII` /
///   `LANGUAGE` / `IMAGE_SAFETY` / `IMAGE_PROHIBITED_CONTENT` / `IMAGE_RECITATION` /
///   `ESCALATION` / `MODEL_ARMOR` (Vertex AI) → ContentFilter
/// - anything else → Unknown (e.g. `MALFORMED_FUNCTION_CALL`, `UNEXPECTED_TOOL_CALL`)
fn map_finish_reason(reason: Option<&str>, has_tool_calls: bool) -> Option<FinishReason> {
    match reason {
        // Absent / unspecified: derive from response content.
        None | Some("") | Some("FINISH_REASON_UNSPECIFIED") => {
            if has_tool_calls {
                Some(FinishReason::ToolUse)
            } else {
                None
            }
        }
        Some(r) => Some(match r {
            // Successful stop: ToolUse when tool calls are present, Complete otherwise.
            "STOP" => {
                if has_tool_calls {
                    FinishReason::ToolUse
                } else {
                    FinishReason::Complete
                }
            }
            "TOOL_CODE" => FinishReason::ToolUse,
            "MAX_TOKENS" => FinishReason::Length,
            // All policy / safety terminations map to ContentFilter, regardless of whether
            // any function-call parts happened to be present.
            "SAFETY"
            | "RECITATION"
            | "BLOCKLIST"
            | "PROHIBITED_CONTENT"
            | "SPII"
            | "LANGUAGE"
            | "IMAGE_SAFETY"
            | "IMAGE_PROHIBITED_CONTENT"
            | "IMAGE_RECITATION"
            | "ESCALATION"
            | "MODEL_ARMOR" => FinishReason::ContentFilter,
            // Unknown / future codes (e.g. MALFORMED_FUNCTION_CALL, UNEXPECTED_TOOL_CALL).
            other => FinishReason::Unknown(other.to_string()),
        }),
    }
}

/// Map `promptFeedback.blockReason` to [`FinishReason`].
///
/// `BLOCKED_REASON_UNSPECIFIED`, `MODEL_ARMOR` and `JAILBREAK` come from Vertex AI.
fn map_prompt_block_reason(reason: Option<&str>) -> Option<FinishReason> {
    match reason {
        None | Some("" | "BLOCK_REASON_UNSPECIFIED" | "BLOCKED_REASON_UNSPECIFIED") => None,
        Some(
            "SAFETY" | "BLOCKLIST" | "PROHIBITED_CONTENT" | "IMAGE_SAFETY" | "MODEL_ARMOR"
            | "JAILBREAK",
        ) => Some(FinishReason::ContentFilter),
        Some(other) => Some(FinishReason::Unknown(other.to_string())),
    }
}

fn detect_gemini_response(obj: &serde_json::Map<String, Json>) -> bool {
    obj.get("candidates").is_some_and(Json::is_array)
        || obj.get("promptFeedback").is_some_and(|feedback| {
            feedback.as_object().is_some_and(|feedback| {
                feedback.get("blockReason").is_some() || feedback.get("safetyRatings").is_some()
            })
        })
}

fn prompt_feedback_block_reason(extra: &serde_json::Map<String, Json>) -> Result<Option<&str>> {
    let Some(feedback) = extra.get("promptFeedback") else {
        return Ok(None);
    };
    let Some(feedback) = feedback.as_object() else {
        return Err(FlowError::InvalidArgument(
            "Gemini response promptFeedback must be an object".into(),
        ));
    };
    match feedback.get("blockReason") {
        Some(Json::String(reason)) => Ok(Some(reason.as_str())),
        Some(_) => Err(FlowError::InvalidArgument(
            "Gemini response promptFeedback.blockReason must be a string".into(),
        )),
        None => Ok(None),
    }
}

/// Extract a `tool_call_id` from a serialized `Message::Tool` JSON object.
///
/// Returns `Err` when the field is absent, empty, or non-string.
fn extract_tool_call_id(obj: &serde_json::Map<String, Json>) -> Result<&str> {
    match obj.get("tool_call_id") {
        Some(Json::String(s)) if !s.is_empty() => Ok(s.as_str()),
        Some(Json::String(_)) => Err(FlowError::InvalidArgument(
            "Gemini encoder: Message::Tool has an empty tool_call_id".into(),
        )),
        Some(_) => Err(FlowError::InvalidArgument(
            "Gemini encoder: Message::Tool tool_call_id must be a string".into(),
        )),
        None => Err(FlowError::Internal(
            "Message::Tool has no tool_call_id".into(),
        )),
    }
}

/// Parse an optional Gemini `id` field: absent → `Ok(None)`; present non-empty string
/// → `Ok(Some(s))`; present empty string or non-string → `Err`.
fn parse_optional_id(obj: &serde_json::Map<String, Json>, context: &str) -> Result<Option<String>> {
    match obj.get("id") {
        None => Ok(None),
        Some(Json::String(s)) if !s.is_empty() => Ok(Some(s.clone())),
        Some(Json::String(_)) => Err(FlowError::InvalidArgument(format!(
            "Gemini generateContent {context}.id must be a non-empty string"
        ))),
        Some(_) => Err(FlowError::InvalidArgument(format!(
            "Gemini generateContent {context}.id must be a string"
        ))),
    }
}

/// Reject an ID that would make function-call correlation ambiguous in one Gemini content item.
fn ensure_unique_gemini_function_id(
    seen_ids: &mut HashSet<String>,
    id: &str,
    part_kind: &str,
) -> Result<()> {
    if seen_ids.insert(id.to_string()) {
        return Ok(());
    }
    Err(FlowError::InvalidArgument(format!(
        "Gemini {part_kind} parts have duplicate effective id '{id}'; distinct ids are required to correlate function responses"
    )))
}

fn is_gemini_part_data_key(key: &str) -> bool {
    matches!(
        key,
        "text"
            | "inlineData"
            | "fileData"
            | "functionCall"
            | "functionResponse"
            | "executableCode"
            | "codeExecutionResult"
    )
}

fn gemini_part_data_keys(obj: &serde_json::Map<String, Json>) -> Vec<&str> {
    obj.keys()
        .map(String::as_str)
        .filter(|key| is_gemini_part_data_key(key))
        .collect()
}

fn validate_single_gemini_part_data_field<'a>(
    obj: &'a serde_json::Map<String, Json>,
    context: &str,
) -> Result<Option<&'a str>> {
    let keys = gemini_part_data_keys(obj);
    if keys.len() > 1 {
        return Err(FlowError::InvalidArgument(format!(
            "Gemini generateContent {context} part must not contain multiple data fields: {}",
            keys.join(", ")
        )));
    }
    Ok(keys.first().copied())
}

/// Convert visible Gemini content parts into normalized message content.
///
/// Thought parts and tool-call/tool-response parts are not user-visible message
/// content. Text-only content stays as `MessageContent::Text` for compatibility;
/// mixed or metadata-bearing Gemini parts are exposed as provider-native content
/// blocks so middleware can inspect and sanitize them.
fn gemini_parts_to_message_content(
    parts: &[Json],
    context: &str,
) -> Result<Option<MessageContent>> {
    let mut content_parts: Vec<ContentPart> = Vec::new();

    for part in parts {
        let obj = part.as_object().ok_or_else(|| {
            FlowError::InvalidArgument(format!(
                "Gemini generateContent {context} parts entry must be an object"
            ))
        })?;
        if obj.get("thought").and_then(Json::as_bool) == Some(true) {
            continue;
        }

        let Some(data_key) = validate_single_gemini_part_data_field(obj, context)? else {
            content_parts.push(ContentPart::ProviderNative {
                provider: GEMINI_PROVIDER.into(),
                kind: "unknown".into(),
                value: part.clone(),
            });
            continue;
        };

        match data_key {
            "functionCall" | "functionResponse" => continue,
            "text" => {
                let text = obj.get("text").and_then(Json::as_str).ok_or_else(|| {
                    FlowError::InvalidArgument(format!(
                        "Gemini generateContent {context} parts[].text must be a string"
                    ))
                })?;
                let extra: serde_json::Map<String, Json> = obj
                    .iter()
                    .filter(|(key, _)| key.as_str() != "text")
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect();
                content_parts.push(ContentPart::Text {
                    text: text.to_string(),
                    extra,
                });
            }
            native_key => {
                content_parts.push(ContentPart::ProviderNative {
                    provider: GEMINI_PROVIDER.into(),
                    kind: native_key.to_string(),
                    value: part.clone(),
                });
            }
        }
    }

    Ok(crate::response::message_from_content_parts(content_parts))
}

fn validate_gemini_nested_function_response_part(part: &Json) -> Result<&str> {
    let obj = part.as_object().ok_or_else(|| {
        FlowError::InvalidArgument("Gemini functionResponse.parts entry must be an object".into())
    })?;
    let data_key = validate_single_gemini_part_data_field(obj, "functionResponse.parts")?;
    if matches!(data_key, Some("functionCall" | "functionResponse")) {
        return Err(FlowError::InvalidArgument(
            "Gemini functionResponse.parts must not contain nested functionCall/functionResponse"
                .into(),
        ));
    }
    if data_key == Some("text") && part.get("text").is_some_and(|v| !v.is_string()) {
        return Err(FlowError::InvalidArgument(
            "Gemini functionResponse.parts[].text must be a string".into(),
        ));
    }
    Ok(data_key.unwrap_or("unknown"))
}

fn gemini_function_response_to_message_content(fr: &Json) -> Result<MessageContent> {
    let response = fr
        .get("response")
        .ok_or_else(|| {
            FlowError::InvalidArgument(
                "Gemini functionResponse is missing required 'response'".into(),
            )
        })?
        .clone();
    let content_str = serde_json::to_string(&response).unwrap_or_else(|_| "{}".into());
    let Some(parts_value) = fr.get("parts") else {
        return Ok(MessageContent::Text(content_str));
    };
    let nested_parts = parts_value.as_array().ok_or_else(|| {
        FlowError::InvalidArgument("Gemini functionResponse.parts must be an array".into())
    })?;

    let mut content_parts = Vec::with_capacity(nested_parts.len() + 1);
    content_parts.push(ContentPart::Text {
        text: content_str,
        extra: Default::default(),
    });
    for nested_part in nested_parts {
        let kind = validate_gemini_nested_function_response_part(nested_part)?;
        content_parts.push(ContentPart::ProviderNative {
            provider: GEMINI_PROVIDER.into(),
            kind: kind.to_string(),
            value: nested_part.clone(),
        });
    }
    Ok(MessageContent::Parts(content_parts))
}

/// Validate and extract content from a Gemini response `parts` array.
///
/// Skips functionCall and thought parts. The Gemini API spec defines `thought`
/// as a boolean; a non-boolean value is treated as an ordinary field, not a
/// thought part.
fn extract_parts_message_content(parts: &[Json]) -> Result<Option<MessageContent>> {
    for part in parts {
        if part.get("functionResponse").is_some() {
            return Err(FlowError::InvalidArgument(
                "Gemini response parts must not contain functionResponse".into(),
            ));
        }
    }
    gemini_parts_to_message_content(parts, "response")
}

/// Extract `functionCall` parts from a Gemini `parts` array as [`ResponseToolCall`]s.
///
/// Uses the `id` field when the model supplies one; falls back to the function name
/// when absent (older models omit it). Returns `Err` for malformed functionCall
/// shapes (non-object, missing name, empty id, non-object args). Non-functionCall
/// parts are skipped; callers must validate text+functionCall conflicts separately.
fn extract_parts_tool_calls(parts: &[Json]) -> Result<Option<Vec<ResponseToolCall>>> {
    let mut calls: Vec<ResponseToolCall> = Vec::new();
    let mut seen_ids = HashSet::new();
    for p in parts {
        let Some(fc) = p.get("functionCall") else {
            continue;
        };
        let fc_obj = fc.as_object().ok_or_else(|| {
            FlowError::InvalidArgument("Gemini response functionCall must be an object".into())
        })?;

        let name = match fc_obj.get("name") {
            Some(Json::String(s)) if !s.is_empty() => s.clone(),
            Some(Json::String(_)) => {
                return Err(FlowError::InvalidArgument(
                    "Gemini response functionCall.name must be a non-empty string".into(),
                ));
            }
            Some(_) => {
                return Err(FlowError::InvalidArgument(
                    "Gemini response functionCall.name must be a string".into(),
                ));
            }
            None => {
                return Err(FlowError::InvalidArgument(
                    "Gemini response functionCall is missing 'name'".into(),
                ));
            }
        };

        let id =
            parse_optional_id(fc_obj, "response functionCall")?.unwrap_or_else(|| name.clone());
        ensure_unique_gemini_function_id(&mut seen_ids, &id, "functionCall")?;

        let arguments = match fc_obj.get("args") {
            None => Json::Object(Default::default()),
            Some(v) if v.is_object() => v.clone(),
            Some(_) => {
                return Err(FlowError::InvalidArgument(
                    "Gemini response functionCall.args must be an object".into(),
                ));
            }
        };

        calls.push(ResponseToolCall {
            id,
            name,
            arguments,
        });
    }
    Ok(if calls.is_empty() { None } else { Some(calls) })
}

/// Map Gemini `usageMetadata` to a normalized [`Usage`] and the counts kept in
/// `ApiSpecificResponse::GeminiGenerateContent`.
fn map_usage(meta: Option<RawUsageMetadata>) -> (Option<Usage>, SeparateUsageCounts) {
    let Some(m) = meta else {
        return (None, SeparateUsageCounts::default());
    };
    let separate = SeparateUsageCounts {
        thoughts_tokens: m.thoughts_token_count,
        tool_use_prompt_tokens: m.tool_use_prompt_token_count,
    };
    let prompt = m.prompt_token_count;
    let completion = m.candidates_token_count;
    // When totalTokenCount is absent, compute a fallback from every count that is
    // available.  Thinking tokens count as billable output and must be included even
    // when candidatesTokenCount is missing (e.g. thinking-only partial responses).
    let total = m.total_token_count.or_else(|| {
        let counts = [
            prompt,
            completion,
            separate.thoughts_tokens,
            separate.tool_use_prompt_tokens,
        ];
        if counts.iter().all(Option::is_none) {
            return None;
        }
        counts
            .into_iter()
            .flatten()
            .try_fold(0_u64, u64::checked_add)
    });
    let uncached_input_tokens = prompt
        .zip(m.cached_content_token_count)
        .and_then(|(total, cached)| total.checked_sub(cached));
    let usage = Usage {
        prompt_tokens: prompt,
        completion_tokens: completion,
        total_tokens: total,
        cache_read_tokens: m.cached_content_token_count,
        cache_write_tokens: None,
        uncached_input_tokens,
        cost: None,
    };
    (Some(usage), separate)
}

/// Validate the shape of a Gemini `systemInstruction` value.
fn validate_system_instruction(val: &Json) -> Result<()> {
    let obj = val.as_object().ok_or_else(|| {
        FlowError::InvalidArgument("Gemini systemInstruction must be an object".into())
    })?;
    if obj.get("role").is_some_and(|v| !v.is_string()) {
        return Err(FlowError::InvalidArgument(
            "Gemini systemInstruction.role must be a string".into(),
        ));
    }
    let parts = obj
        .get("parts")
        .ok_or_else(|| {
            FlowError::InvalidArgument("Gemini systemInstruction must have a 'parts' field".into())
        })?
        .as_array()
        .ok_or_else(|| {
            FlowError::InvalidArgument("Gemini systemInstruction.parts must be an array".into())
        })?;
    for part in parts {
        let part_obj = part.as_object().ok_or_else(|| {
            FlowError::InvalidArgument(
                "Gemini systemInstruction.parts entry must be an object".into(),
            )
        })?;
        let data_key = validate_single_gemini_part_data_field(part_obj, "systemInstruction")?;
        if data_key != Some("text") {
            return Err(FlowError::InvalidArgument(
                "Gemini systemInstruction.parts entries must be text parts".into(),
            ));
        }
        if part.get("text").is_some_and(|v| !v.is_string()) {
            return Err(FlowError::InvalidArgument(
                "Gemini systemInstruction.parts[].text must be a string".into(),
            ));
        }
    }
    Ok(())
}

/// Extract the text content from a Gemini `systemInstruction` value.
fn system_instruction_text(val: &Json) -> Option<String> {
    let parts = val.get("parts")?.as_array()?;
    let text = parts
        .iter()
        .filter_map(|p| p.get("text")?.as_str())
        .collect::<Vec<_>>()
        .join("\n");
    if text.is_empty() { None } else { Some(text) }
}

/// Convert a single Gemini `contents` item to zero or more normalized [`Message`]s.
///
/// - `functionResponse` parts (user role) → one `Message::Tool` per part, each with
///   `tool_call_id` set to the `id` field when present, falling back to `name`.
/// - `functionCall` parts (model role) → `Message::Assistant { tool_calls: Some([…]) }`
/// - text parts → plain message content
fn gemini_content_to_messages(content: &Json) -> Result<Vec<Message>> {
    let obj = content.as_object().ok_or_else(|| {
        FlowError::InvalidArgument("Gemini contents item must be an object".into())
    })?;
    let role = gemini_content_role(obj)?;
    let parts = obj.get("parts").and_then(Json::as_array).ok_or_else(|| {
        FlowError::InvalidArgument("Gemini contents item must have an array 'parts' field".into())
    })?;
    let (fr_parts, fn_call_parts) = validate_gemini_content_parts(parts)?;
    validate_gemini_content_roles(role, &fr_parts, &fn_call_parts)?;
    if !fr_parts.is_empty() {
        return gemini_function_response_messages(parts, &fr_parts);
    }
    let content = gemini_parts_to_message_content(parts, "request")?;
    if !fn_call_parts.is_empty() {
        return gemini_function_call_messages(content, &fn_call_parts);
    }
    Ok(vec![gemini_plain_message(role, content)])
}

fn gemini_content_role(obj: &serde_json::Map<String, Json>) -> Result<&str> {
    match obj.get("role") {
        None => Ok("user"),
        Some(Json::String(role)) if role == "user" || role == "model" => Ok(role),
        Some(Json::String(other)) => Err(FlowError::InvalidArgument(format!(
            "Gemini contents item has unsupported role '{other}'; expected 'user' or 'model'"
        ))),
        Some(_) => Err(FlowError::InvalidArgument(
            "Gemini contents item 'role' must be a string".into(),
        )),
    }
}

fn validate_gemini_content_parts(parts: &[Json]) -> Result<(Vec<&Json>, Vec<&Json>)> {
    let mut responses = Vec::new();
    let mut calls = Vec::new();
    for part in parts {
        let part_obj = part.as_object().ok_or_else(|| {
            FlowError::InvalidArgument("Gemini parts item must be an object".into())
        })?;
        match validate_single_gemini_part_data_field(part_obj, "request")? {
            Some("functionResponse") => {
                validate_gemini_function_response_part(part)?;
                responses.push(part);
            }
            Some("functionCall") => {
                validate_gemini_function_call_part(part)?;
                calls.push(part);
            }
            Some("text") if part.get("text").is_some_and(|value| !value.is_string()) => {
                return Err(FlowError::InvalidArgument(
                    "Gemini parts item 'text' must be a string".into(),
                ));
            }
            _ => {}
        }
    }
    if !responses.is_empty() && !calls.is_empty() {
        return Err(FlowError::InvalidArgument(
            "Gemini contents item must not contain both functionResponse and functionCall parts"
                .into(),
        ));
    }
    Ok((responses, calls))
}

fn validate_gemini_function_response_part(part: &Json) -> Result<()> {
    let response = part
        .get("functionResponse")
        .and_then(Json::as_object)
        .ok_or_else(|| {
            FlowError::InvalidArgument("Gemini functionResponse must be an object".into())
        })?;
    if response
        .get("name")
        .and_then(Json::as_str)
        .is_none_or(str::is_empty)
    {
        return Err(FlowError::InvalidArgument(
            "Gemini functionResponse is missing a non-empty 'name'".into(),
        ));
    }
    match response.get("response") {
        None => {
            return Err(FlowError::InvalidArgument(
                "Gemini functionResponse is missing required 'response'".into(),
            ));
        }
        Some(value) if !value.is_object() => {
            return Err(FlowError::InvalidArgument(
                "Gemini functionResponse.response must be an object".into(),
            ));
        }
        Some(_) => {}
    }
    if let Some(parts) = response.get("parts") {
        for part in parts.as_array().ok_or_else(|| {
            FlowError::InvalidArgument("Gemini functionResponse.parts must be an array".into())
        })? {
            validate_gemini_nested_function_response_part(part)?;
        }
    }
    parse_optional_id(response, "functionResponse")?;
    Ok(())
}

fn validate_gemini_function_call_part(part: &Json) -> Result<()> {
    let call = part
        .get("functionCall")
        .and_then(Json::as_object)
        .ok_or_else(|| {
            FlowError::InvalidArgument("Gemini functionCall must be an object".into())
        })?;
    if call
        .get("name")
        .and_then(Json::as_str)
        .is_none_or(str::is_empty)
    {
        return Err(FlowError::InvalidArgument(
            "Gemini functionCall is missing a non-empty 'name'".into(),
        ));
    }
    if call.get("args").is_some_and(|args| !args.is_object()) {
        return Err(FlowError::InvalidArgument(
            "Gemini functionCall.args must be an object".into(),
        ));
    }
    Ok(())
}

fn validate_gemini_content_roles(role: &str, responses: &[&Json], calls: &[&Json]) -> Result<()> {
    if !responses.is_empty() && role != "user" {
        return Err(FlowError::InvalidArgument(format!(
            "Gemini functionResponse parts must be in a 'user' role content item, got '{role}'"
        )));
    }
    if !calls.is_empty() && role != "model" {
        return Err(FlowError::InvalidArgument(format!(
            "Gemini functionCall parts must be in a 'model' role content item, got '{role}'"
        )));
    }
    Ok(())
}

fn gemini_function_response_messages(parts: &[Json], responses: &[&Json]) -> Result<Vec<Message>> {
    let mut messages = Vec::with_capacity(responses.len() + 1);
    if let Some(content) = gemini_parts_to_message_content(parts, "request")? {
        messages.push(Message::User {
            content,
            name: None,
        });
    }
    let mut seen_ids = HashSet::new();
    for part in responses {
        let response = part
            .get("functionResponse")
            .and_then(Json::as_object)
            .unwrap();
        let name = response
            .get("name")
            .and_then(Json::as_str)
            .unwrap()
            .to_string();
        let id = parse_optional_id(response, "functionResponse")?.unwrap_or(name);
        ensure_unique_gemini_function_id(&mut seen_ids, &id, "functionResponse")?;
        messages.push(Message::Tool {
            content: gemini_function_response_to_message_content(
                part.get("functionResponse").unwrap(),
            )?,
            tool_call_id: id,
        });
    }
    Ok(messages)
}

fn gemini_function_call_messages(
    content: Option<MessageContent>,
    calls: &[&Json],
) -> Result<Vec<Message>> {
    let mut seen_ids = HashSet::new();
    let tool_calls = calls
        .iter()
        .map(|part| {
            let call = part.get("functionCall").and_then(Json::as_object).unwrap();
            let name = call.get("name").and_then(Json::as_str).unwrap().to_string();
            let id = parse_optional_id(call, "functionCall")?.unwrap_or_else(|| name.clone());
            ensure_unique_gemini_function_id(&mut seen_ids, &id, "functionCall")?;
            let args = call
                .get("args")
                .cloned()
                .unwrap_or_else(|| Json::Object(Default::default()));
            Ok(ToolCall {
                id,
                call_type: "function".into(),
                function: FunctionCall {
                    name,
                    arguments: serde_json::to_string(&args).unwrap_or_else(|_| "{}".into()),
                },
            })
        })
        .collect::<Result<Vec<_>>>()?;
    Ok(vec![Message::Assistant {
        content,
        tool_calls: Some(tool_calls),
        name: None,
    }])
}

fn gemini_plain_message(role: &str, content: Option<MessageContent>) -> Message {
    let content = content.unwrap_or_else(|| MessageContent::Text(String::new()));
    if role == "model" {
        Message::Assistant {
            content: Some(content),
            tool_calls: None,
            name: None,
        }
    } else {
        Message::User {
            content,
            name: None,
        }
    }
}

/// Build the `functionCall` JSON object for a single normalized tool call.
///
/// Returns `Err` when the tool call has a missing or empty function name,
/// an invalid `id`, or non-object arguments.
/// Used by both the fresh-encode path and the patch path; the patch path
/// additionally merges this into an original part to preserve part-level metadata.
fn tool_call_to_fc_obj(tc: &Json) -> Result<serde_json::Map<String, Json>> {
    let fn_obj = tc.get("function");
    let name = fn_obj
        .and_then(|f| f.get("name"))
        .and_then(Json::as_str)
        .unwrap_or("");
    if name.is_empty() {
        return Err(FlowError::InvalidArgument(
            "Gemini encoder: tool call is missing a non-empty function name".into(),
        ));
    }
    let id = match tc.get("id") {
        None => None,
        Some(Json::String(s)) if !s.is_empty() => Some(s.as_str()),
        Some(Json::String(_)) => {
            return Err(FlowError::InvalidArgument(format!(
                "Gemini encoder: tool call for '{name}' has an empty 'id'"
            )));
        }
        Some(_) => {
            return Err(FlowError::InvalidArgument(format!(
                "Gemini encoder: tool call for '{name}' has a non-string 'id'"
            )));
        }
    };
    let arguments = fn_obj
        .and_then(|f| f.get("arguments"))
        .and_then(Json::as_str);
    // If arguments is present but not valid JSON, surface the error rather than
    // silently replacing it with {} which would hide model or interceptor output.
    let args: Json = match arguments {
        None => Json::Object(Default::default()),
        Some(a) => {
            let v: Json = serde_json::from_str(a).map_err(|_| {
                FlowError::InvalidArgument(format!(
                    "Gemini encoder: function call '{name}' has arguments that are not valid JSON: {a}"
                ))
            })?;
            if !v.is_object() {
                return Err(FlowError::InvalidArgument(format!(
                    "Gemini encoder: function call '{name}' arguments must be a JSON object, \
                     not {v}"
                )));
            }
            v
        }
    };
    let mut fc_obj = serde_json::Map::new();
    fc_obj.insert("name".into(), Json::String(name.to_string()));
    if let Some(id) = id {
        fc_obj.insert("id".into(), Json::String(id.to_string()));
    }
    fc_obj.insert("args".into(), args);
    Ok(fc_obj)
}

fn gemini_content_parts_from_normalized(content: &Json) -> Result<(Vec<Json>, bool)> {
    match content {
        Json::Null => Ok((Vec::new(), false)),
        Json::String(s) => {
            if s.is_empty() {
                Ok((Vec::new(), false))
            } else {
                Ok((vec![serde_json::json!({"text": s})], false))
            }
        }
        Json::Array(parts) => {
            let mut out = Vec::with_capacity(parts.len());
            for part in parts {
                let obj = part.as_object().ok_or_else(|| {
                    FlowError::InvalidArgument(
                        "Gemini encoder: content parts must be objects".into(),
                    )
                })?;
                let part_type = match obj.get("type") {
                    None => "text",
                    Some(Json::String(s)) => s.as_str(),
                    Some(other) => {
                        return Err(FlowError::InvalidArgument(format!(
                            "Gemini encoder: content part 'type' must be a string, got: {other}"
                        )));
                    }
                };
                match part_type {
                    "text" => {
                        let text = obj.get("text").and_then(Json::as_str).ok_or_else(|| {
                            FlowError::InvalidArgument(
                                "Gemini encoder: text content part must have string 'text'".into(),
                            )
                        })?;
                        let mut gemini_part: serde_json::Map<String, Json> = obj
                            .iter()
                            .filter(|(key, _)| key.as_str() != "type")
                            .map(|(key, value)| (key.clone(), value.clone()))
                            .collect();
                        gemini_part.insert("text".into(), Json::String(text.to_string()));
                        out.push(Json::Object(gemini_part));
                    }
                    "provider_native" => {
                        out.push(provider_native_gemini_part_value(obj)?);
                    }
                    other => {
                        return Err(FlowError::InvalidArgument(format!(
                            "Gemini encoder: normalized content part type '{other}' cannot be \
                             encoded into Gemini content"
                        )));
                    }
                }
            }
            Ok((out, true))
        }
        other => Err(FlowError::InvalidArgument(format!(
            "Gemini encoder: message content must be a string, null, or array, got: {other}"
        ))),
    }
}

/// Convert a serialized normalized message to a Gemini `contents` item.
///
/// Returns `Ok(None)` for system messages (handled via `systemInstruction`).
/// Returns `Err(FlowError::InvalidArgument)` for message roles that have no
/// valid Gemini mapping — callers must surface these rather than silently drop
/// the message, which would be data loss.
///
/// `call_id_to_name` is used to resolve the function name for `Message::Tool`
/// when the caller set `tool_call_id` to the actual call ID. If the ID is not
/// found in the map, `tool_call_id` is used as the name (backward compat with
/// payloads where the name was stored as the ID).
fn normalized_to_gemini_content(
    msg_json: &Json,
    call_id_to_name: &HashMap<String, String>,
) -> Result<Option<Json>> {
    let obj = msg_json
        .as_object()
        .ok_or_else(|| FlowError::Internal("message is not an object".into()))?;
    let role = obj
        .get("role")
        .and_then(Json::as_str)
        .ok_or_else(|| FlowError::Internal("message has no role".into()))?;

    if role == "system" {
        return Ok(None);
    }

    // Message::Tool → functionResponse in a user turn.
    // tool_call_id carries the actual call ID (or function name as fallback).
    if role == "tool" {
        let call_id = extract_tool_call_id(obj)?;
        let fn_name = call_id_to_name
            .get(call_id)
            .map(String::as_str)
            .unwrap_or(call_id);
        let content_val = obj.get("content").unwrap_or(&Json::Null);
        let payload = function_response_payload_from_tool_content(content_val)?;
        let mut fr = serde_json::Map::new();
        fr.insert("id".into(), Json::String(call_id.to_string()));
        fr.insert("name".into(), Json::String(fn_name.to_string()));
        fr.insert("response".into(), payload.response);
        if let Some(parts) = payload.parts {
            fr.insert("parts".into(), Json::Array(parts));
        }
        return Ok(Some(serde_json::json!({
            "role": "user",
            "parts": [{"functionResponse": Json::Object(fr)}]
        })));
    }

    // Gemini only accepts "user" and "model". Return an error for anything else
    // so callers surface the data loss rather than silently dropping the message.
    let gemini_role = match role {
        "assistant" => "model",
        "user" => "user",
        other => {
            return Err(FlowError::InvalidArgument(format!(
                "Gemini encoder: role '{other}' has no Gemini equivalent \
                 (only 'user' and 'assistant' are supported)"
            )));
        }
    };

    let content_val = obj.get("content").unwrap_or(&Json::Null);
    let (content_parts, _) = gemini_content_parts_from_normalized(content_val)?;

    // Message::Assistant with tool_calls → functionCall parts.
    if let Some(tool_calls) = obj.get("tool_calls").and_then(Json::as_array) {
        let mut parts = content_parts.clone();
        for tc in tool_calls {
            let fc_obj = tool_call_to_fc_obj(tc)?;
            parts.push(serde_json::json!({"functionCall": Json::Object(fc_obj)}));
        }
        if !parts.is_empty() {
            return Ok(Some(
                serde_json::json!({"role": gemini_role, "parts": parts}),
            ));
        }
    }

    // Plain content message.
    let mut parts = content_parts;
    if parts.is_empty() {
        parts.push(serde_json::json!({"text": ""}));
    }
    Ok(Some(
        serde_json::json!({"role": gemini_role, "parts": parts}),
    ))
}

/// Reject normalized message content that contains non-text parts.
///
/// Used for normalized surfaces that Gemini can only encode as text
/// (`systemInstruction`). User/assistant and tool content have their own helpers
/// because Gemini-native parts are representable there.
fn reject_non_text_content_parts(content: &Json) -> Result<()> {
    let Json::Array(parts) = content else {
        return Ok(()); // String or Null — always encodable as text
    };
    for part in parts {
        let obj = part.as_object().ok_or_else(|| {
            FlowError::InvalidArgument(
                "Gemini encoder: normalized content parts must be objects".into(),
            )
        })?;
        let part_type = match obj.get("type") {
            None => "text",
            Some(Json::String(s)) => s.as_str(),
            Some(other) => {
                return Err(FlowError::InvalidArgument(format!(
                    "Gemini encoder: content part 'type' must be a string, got: {other}"
                )));
            }
        };
        if part_type != "text" {
            return Err(FlowError::InvalidArgument(format!(
                "Gemini encoder: normalized content part type '{part_type}' cannot be \
                 encoded into a Gemini text part; use a provider-native extra field \
                 for non-text content"
            )));
        }
        match obj.get("text") {
            Some(Json::String(_)) => {}
            Some(_) => {
                return Err(FlowError::InvalidArgument(
                    "Gemini encoder: text content part must have string 'text'".into(),
                ));
            }
            None => {
                return Err(FlowError::InvalidArgument(
                    "Gemini encoder: text content part is missing 'text'".into(),
                ));
            }
        }
    }
    Ok(())
}

/// Parse a tool-result string into a Gemini `functionResponse.response` object.
///
/// Gemini requires `response` to be a JSON object.  If the string parses as an
/// object it is used directly; any other JSON value (or non-JSON text) is wrapped
/// in `{"output": <value>}` so the response field is always object-shaped.
fn ensure_object_response(content_str: String) -> Json {
    match serde_json::from_str::<Json>(&content_str) {
        Ok(Json::Object(m)) => Json::Object(m),
        Ok(other) => serde_json::json!({"output": other}),
        Err(_) => serde_json::json!({"output": content_str}),
    }
}

struct GeminiGenerateContentFunctionResponsePayload {
    response: Json,
    parts: Option<Vec<Json>>,
}

fn provider_native_gemini_part_value(obj: &serde_json::Map<String, Json>) -> Result<Json> {
    let provider = obj.get("provider").and_then(Json::as_str).ok_or_else(|| {
        FlowError::InvalidArgument(
            "Gemini encoder: provider_native provider must be a string".into(),
        )
    })?;
    if provider != GEMINI_PROVIDER {
        return Err(FlowError::InvalidArgument(format!(
            "Gemini encoder: provider_native content part for provider \
             '{provider}' cannot be encoded by the Gemini generateContent codec"
        )));
    }
    match obj.get("kind") {
        Some(Json::String(s)) if !s.is_empty() => {}
        Some(Json::String(_)) => {
            return Err(FlowError::InvalidArgument(
                "Gemini encoder: provider_native content part kind must be non-empty".into(),
            ));
        }
        _ => {
            return Err(FlowError::InvalidArgument(
                "Gemini encoder: provider_native kind must be a string".into(),
            ));
        }
    }
    let value = obj.get("value").ok_or_else(|| {
        FlowError::InvalidArgument(
            "Gemini encoder: provider_native content part is missing 'value'".into(),
        )
    })?;
    let value_obj = value.as_object().ok_or_else(|| {
        FlowError::InvalidArgument("Gemini encoder: provider_native value must be an object".into())
    })?;
    let data_key = validate_single_gemini_part_data_field(value_obj, "provider_native")?;
    if matches!(data_key, Some("functionCall" | "functionResponse")) {
        return Err(FlowError::InvalidArgument(
            "Gemini encoder: provider_native content parts must not encode \
             functionCall or functionResponse; use tool_calls or tool messages"
                .into(),
        ));
    }
    if data_key == Some("text") && value.get("text").is_some_and(|v| !v.is_string()) {
        return Err(FlowError::InvalidArgument(
            "Gemini encoder: provider_native text part must have string 'text'".into(),
        ));
    }
    Ok(value.clone())
}

fn function_response_payload_from_tool_content(
    content: &Json,
) -> Result<GeminiGenerateContentFunctionResponsePayload> {
    match content {
        Json::Null | Json::String(_) => Ok(GeminiGenerateContentFunctionResponsePayload {
            response: ensure_object_response(extract_content_text(content)),
            parts: None,
        }),
        Json::Array(parts) => {
            let mut response_texts = Vec::new();
            let mut native_parts = Vec::new();
            for part in parts {
                let obj = part.as_object().ok_or_else(|| {
                    FlowError::InvalidArgument(
                        "Gemini encoder: normalized tool content parts must be objects".into(),
                    )
                })?;
                let part_type = match obj.get("type") {
                    None => "text",
                    Some(Json::String(s)) => s.as_str(),
                    Some(other) => {
                        return Err(FlowError::InvalidArgument(format!(
                            "Gemini encoder: content part 'type' must be a string, got: {other}"
                        )));
                    }
                };
                match part_type {
                    "text" => match obj.get("text") {
                        Some(Json::String(text)) => response_texts.push(text.clone()),
                        Some(_) => {
                            return Err(FlowError::InvalidArgument(
                                "Gemini encoder: text content part must have string 'text'".into(),
                            ));
                        }
                        None => {
                            return Err(FlowError::InvalidArgument(
                                "Gemini encoder: text content part is missing 'text'".into(),
                            ));
                        }
                    },
                    "provider_native" => {
                        let value = provider_native_gemini_part_value(obj)?;
                        validate_gemini_nested_function_response_part(&value)?;
                        native_parts.push(value);
                    }
                    other => {
                        return Err(FlowError::InvalidArgument(format!(
                            "Gemini encoder: normalized tool content part type '{other}' cannot be \
                             encoded into functionResponse.parts"
                        )));
                    }
                }
            }
            Ok(GeminiGenerateContentFunctionResponsePayload {
                response: ensure_object_response(response_texts.join("\n")),
                parts: Some(native_parts),
            })
        }
        other => Err(FlowError::InvalidArgument(format!(
            "Gemini encoder: message content must be a string, null, or array, got: {other}"
        ))),
    }
}

/// Extract a plain text string from a normalized `content` field.
fn extract_content_text(content: &Json) -> String {
    match content {
        Json::String(s) => s.clone(),
        Json::Array(parts) => parts
            .iter()
            .filter_map(|p| {
                if p.get("type")
                    .map(|ty| ty.as_str() == Some("text"))
                    .unwrap_or(true)
                {
                    p.get("text")?.as_str().map(str::to_string)
                } else {
                    p.as_str().map(str::to_string)
                }
            })
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

fn insert_serialized<T: serde::Serialize>(
    obj: &mut serde_json::Map<String, Json>,
    key: &str,
    value: &T,
    context: &str,
) -> Result<()> {
    let json = serde_json::to_value(value).map_err(|e| {
        FlowError::Internal(format!("Gemini generateContent {context} encode: {e}"))
    })?;
    obj.insert(key.into(), json);
    Ok(())
}

fn json_f64(v: f64, field: &str) -> Result<Json> {
    serde_json::Number::from_f64(v)
        .map(Json::Number)
        .ok_or_else(|| {
            FlowError::InvalidArgument(format!(
                "Gemini encoder: '{field}' value {v} is not a finite number"
            ))
        })
}

fn gemini_native_tool_fields(group: &serde_json::Map<String, Json>) -> Option<Json> {
    let native: serde_json::Map<String, Json> = group
        .iter()
        .filter(|(key, _)| key.as_str() != "functionDeclarations")
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    if native.is_empty() {
        None
    } else {
        Some(Json::Object(native))
    }
}

fn gemini_native_tool_kind(value: &Json) -> String {
    value
        .as_object()
        .and_then(|group| group.keys().next())
        .cloned()
        .unwrap_or_else(|| "unknown".to_string())
}

fn gemini_native_tool_keys(value: &Json) -> Vec<String> {
    let mut keys: Vec<String> = value
        .as_object()
        .map(|group| {
            group
                .keys()
                .filter(|key| key.as_str() != "functionDeclarations")
                .cloned()
                .collect()
        })
        .unwrap_or_default();
    keys.sort();
    keys
}

fn take_matching_native_group(
    native_groups: &[Json],
    native_used: &mut [bool],
    expected_keys: &[String],
) -> Option<Json> {
    for (idx, group) in native_groups.iter().enumerate() {
        if native_used[idx] {
            continue;
        }
        if gemini_native_tool_keys(group) == expected_keys {
            native_used[idx] = true;
            return Some(group.clone());
        }
    }
    None
}

// ---------------------------------------------------------------------------
// LlmResponseCodec
// ---------------------------------------------------------------------------

impl LlmResponseCodec for GeminiGenerateContentCodec {
    fn redaction(&self) -> Option<&dyn nemo_relay_types::codec::redaction::LlmResponseRedaction> {
        Some(self)
    }

    fn codec_identity(&self) -> LlmCodecIdentity {
        LlmCodecIdentity::BuiltIn(BuiltinLlmCodec::GeminiGenerateContent)
    }

    fn decode_response(&self, response: &Json) -> Result<AnnotatedLlmResponse> {
        let raw = RawGeminiGenerateContentResponse::deserialize(response)
            .map_err(|e| FlowError::InvalidArgument(format!("Gemini response decode: {e}")))?;

        let candidate = raw.candidates.and_then(|c| c.into_iter().next());

        let (message, tool_calls, has_tool_calls) = if let Some(c) = candidate.as_ref() {
            let parts = c.content.as_ref().and_then(|ct| ct.parts.as_deref());
            let msg = parts
                .map(extract_parts_message_content)
                .transpose()?
                .flatten();
            let tcs = parts.map(extract_parts_tool_calls).transpose()?.flatten();
            let has = tcs.is_some();
            (msg, tcs, has)
        } else {
            (None, None, false)
        };

        let prompt_block_reason = prompt_feedback_block_reason(&raw.extra)?;
        let finish_reason = candidate
            .as_ref()
            .and_then(|c| map_finish_reason(c.finish_reason.as_deref(), has_tool_calls))
            .or_else(|| map_prompt_block_reason(prompt_block_reason));

        let model = raw.model_version;

        // Capture candidate-level metadata (safetyRatings, groundingMetadata,
        // citationMetadata, thinking token count, …) that cannot be normalized
        // across providers.  thoughts_tokens lives here, not in shared Usage.
        let mut extra = candidate.map(|c| c.extra).unwrap_or_default();
        extra.remove("api");
        let safety_ratings = extra.remove("safetyRatings");
        let grounding_metadata = extra.remove("groundingMetadata");
        let citation_metadata = extra.remove("citationMetadata");
        let (usage, separate) = map_usage(raw.usage_metadata);
        let has_candidate_data = !extra.is_empty()
            || safety_ratings.is_some()
            || grounding_metadata.is_some()
            || citation_metadata.is_some()
            || separate != SeparateUsageCounts::default();
        let api_specific = has_candidate_data.then_some(
            super::response::ApiSpecificResponse::GeminiGenerateContent {
                thoughts_tokens: separate.thoughts_tokens,
                tool_use_prompt_tokens: separate.tool_use_prompt_tokens,
                safety_ratings,
                grounding_metadata,
                citation_metadata,
                extra,
            },
        );

        Ok(AnnotatedLlmResponse {
            id: raw.response_id,
            model,
            message,
            tool_calls,
            finish_reason,
            usage,
            reasoning_parts: crate::reasoning::parts(
                crate::resolve::ProviderSurface::GeminiGenerateContent,
                response,
            ),
            optimization_summary: None,
            api_specific,
            extra: crate::reasoning::response_extras(raw.extra),
        })
    }
}

// ---------------------------------------------------------------------------
// LlmCodec
// ---------------------------------------------------------------------------

impl LlmCodec for GeminiGenerateContentCodec {
    fn redaction(&self) -> Option<&dyn nemo_relay_types::codec::redaction::LlmRequestRedaction> {
        Some(self)
    }

    fn codec_identity(&self) -> LlmCodecIdentity {
        LlmCodecIdentity::BuiltIn(BuiltinLlmCodec::GeminiGenerateContent)
    }

    fn decode(&self, request: &LlmRequest) -> Result<AnnotatedLlmRequest> {
        let obj = super::request_object(request)?;

        let messages = decode_gemini_messages(obj)?;
        let params = decode_gemini_generation_params(obj)?;

        let tools = decode_gemini_tools(obj)?;

        // All unrecognized top-level keys go into extra.
        let extra: serde_json::Map<String, Json> = obj
            .iter()
            .filter(|(k, _)| !MODELED_REQUEST_KEYS.contains(&k.as_str()))
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();

        let model = decode_gemini_model(obj)?;

        Ok(AnnotatedLlmRequest {
            messages,
            instructions: None,
            model,
            params,
            tools,
            tool_choice: None,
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
            stream: super::optional_bool(obj, "stream", "Gemini")?,
            api_specific: None,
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
        validate_gemini_supported_fields(annotated, baseline)?;
        let obj = super::original_object(&mut original)?;

        if annotated.messages != baseline.messages {
            patch_gemini_messages(obj, &annotated.messages, &baseline.messages)?;
        }

        if annotated.params != baseline.params {
            patch_gemini_params(obj, annotated.params.as_ref())?;
        }

        if annotated.tools != baseline.tools {
            patch_gemini_tools(obj, annotated.tools.as_ref())?;
        }

        if annotated.model != baseline.model {
            match &annotated.model {
                Some(m) => {
                    obj.insert("model".into(), Json::String(m.clone()));
                }
                None => {
                    obj.remove("model");
                }
            }
        }

        patch_extra_fields(obj, &baseline.extra, &annotated.extra);

        Ok(original)
    }
}

// ---------------------------------------------------------------------------
// Baseline-aware patch helpers
// ---------------------------------------------------------------------------

/// Return `InvalidArgument` if the interceptor changed a field that the Gemini
/// encoder cannot represent.  These fields are always `None` in the Gemini
/// baseline because the Gemini request format has no equivalent concept.
/// Silently ignoring them would mean data the interceptor intended to act on
/// is lost without any signal.
fn validate_gemini_supported_fields(
    annotated: &AnnotatedLlmRequest,
    baseline: &AnnotatedLlmRequest,
) -> Result<()> {
    for message in &annotated.messages {
        match message {
            Message::System { name: Some(_), .. } => {
                return Err(FlowError::InvalidArgument(
                    "Gemini encoder: Message::System.name is not representable".into(),
                ));
            }
            Message::User { name: Some(_), .. } => {
                return Err(FlowError::InvalidArgument(
                    "Gemini encoder: Message::User.name is not representable".into(),
                ));
            }
            Message::Assistant { name: Some(_), .. } => {
                return Err(FlowError::InvalidArgument(
                    "Gemini encoder: Message::Assistant.name is not representable".into(),
                ));
            }
            _ => {}
        }
    }

    macro_rules! reject_if_changed {
        ($field:ident) => {
            if annotated.$field != baseline.$field {
                return Err(FlowError::InvalidArgument(format!(
                    "Gemini encoder: field '{}' is not representable in the \
                     Gemini generateContent API; use a provider-native extra field instead",
                    stringify!($field)
                )));
            }
        };
    }
    reject_if_changed!(instructions);
    reject_if_changed!(tool_choice);
    reject_if_changed!(store);
    reject_if_changed!(previous_response_id);
    reject_if_changed!(truncation);
    reject_if_changed!(reasoning);
    reject_if_changed!(include);
    reject_if_changed!(user);
    reject_if_changed!(metadata);
    reject_if_changed!(service_tier);
    reject_if_changed!(parallel_tool_calls);
    reject_if_changed!(max_output_tokens);
    reject_if_changed!(max_tool_calls);
    reject_if_changed!(top_logprobs);
    reject_if_changed!(stream);
    reject_if_changed!(api_specific);
    Ok(())
}

/// Patch `systemInstruction` and `contents` using prefix/suffix-aligned merging.
///
/// Computes the longest matching prefix and suffix between the annotated and
/// baseline non-system message lists, then maps each annotated position to its
/// corresponding original `contents` item. Unchanged positions are preserved
/// byte-identically. Pure insertions in the gap between prefix and suffix are
/// encoded fresh. Equal-size gaps (pure edits) pair 1-to-1 with their original
/// item so that `patch_changed_gemini_content` can carry over metadata.
fn patch_gemini_messages(
    obj: &mut serde_json::Map<String, Json>,
    messages: &[Message],
    baseline: &[Message],
) -> Result<()> {
    let msgs_json = serde_json::to_value(messages)
        .map_err(|e| FlowError::Internal(format!("Gemini messages encode: {e}")))?;
    let base_json = serde_json::to_value(baseline)
        .map_err(|e| FlowError::Internal(format!("Gemini baseline encode: {e}")))?;

    let msgs_arr = msgs_json.as_array().map(Vec::as_slice).unwrap_or(&[]);
    let base_arr = base_json.as_array().map(Vec::as_slice).unwrap_or(&[]);

    // Collect all system messages.  Gemini has one systemInstruction so multiple
    // system messages are merged by joining their text content with newlines.
    let is_sys = |m: &&Json| m.get("role").and_then(Json::as_str) == Some("system");
    let ann_sys_msgs: Vec<&Json> = msgs_arr.iter().filter(is_sys).collect();
    let base_sys_msgs: Vec<&Json> = base_arr.iter().filter(is_sys).collect();
    patch_gemini_system_instruction(obj, &ann_sys_msgs, &base_sys_msgs)?;

    let is_non_sys = |m: &&Json| m.get("role").and_then(Json::as_str) != Some("system");
    let ann_non_sys: Vec<&Json> = msgs_arr.iter().filter(is_non_sys).collect();
    let base_non_sys: Vec<&Json> = base_arr.iter().filter(is_non_sys).collect();
    patch_gemini_non_system_contents(obj, messages, &ann_non_sys, &base_non_sys)
}

fn patch_gemini_system_instruction(
    obj: &mut serde_json::Map<String, Json>,
    ann_sys_msgs: &[&Json],
    base_sys_msgs: &[&Json],
) -> Result<()> {
    if ann_sys_msgs == base_sys_msgs {
        return Ok(());
    }

    for m in ann_sys_msgs {
        reject_non_text_content_parts(m.get("content").unwrap_or(&Json::Null))?;
    }
    let text = ann_sys_msgs
        .iter()
        .filter_map(|m| {
            let t = extract_content_text(m.get("content").unwrap_or(&Json::Null));
            if t.is_empty() { None } else { Some(t) }
        })
        .collect::<Vec<_>>()
        .join("\n");
    if text.is_empty() {
        obj.remove("systemInstruction");
        return Ok(());
    }

    let mut si: serde_json::Map<String, Json> = obj
        .get("systemInstruction")
        .and_then(Json::as_object)
        .cloned()
        .unwrap_or_default();
    if si.get("role").is_some_and(|v| !v.is_string()) {
        return Err(FlowError::InvalidArgument(
            "Gemini systemInstruction.role must be a string".into(),
        ));
    }

    let orig_parts = si
        .get("parts")
        .and_then(Json::as_array)
        .cloned()
        .unwrap_or_default();
    validate_editable_gemini_system_parts(&orig_parts)?;
    si.insert(
        "parts".into(),
        Json::Array(rebuild_gemini_system_parts(&orig_parts, text)),
    );
    obj.insert("systemInstruction".into(), Json::Object(si));
    Ok(())
}

fn validate_editable_gemini_system_parts(orig_parts: &[Json]) -> Result<()> {
    let text_part_count = orig_parts
        .iter()
        .filter(|p| {
            p.get("thought").and_then(Json::as_bool) != Some(true) && p.get("text").is_some()
        })
        .count();
    let has_non_text_non_thought = orig_parts
        .iter()
        .any(|p| p.get("thought").and_then(Json::as_bool) != Some(true) && p.get("text").is_none());
    if text_part_count > 1 || has_non_text_non_thought {
        return Err(FlowError::InvalidArgument(
            "Gemini systemInstruction with multiple text parts or non-text parts \
             cannot be edited via the normalized layer; edit the raw provider payload directly"
                .into(),
        ));
    }
    Ok(())
}

fn rebuild_gemini_system_parts(orig_parts: &[Json], text: String) -> Vec<Json> {
    let mut new_parts = Vec::with_capacity(orig_parts.len().max(1));
    let mut text_part_placed = false;
    for orig_part in orig_parts {
        if orig_part.get("thought").and_then(Json::as_bool) == Some(true) {
            new_parts.push(orig_part.clone());
        } else if orig_part.get("text").is_some() && !text_part_placed {
            let mut p = orig_part.as_object().cloned().unwrap_or_default();
            p.insert("text".into(), Json::String(text.clone()));
            new_parts.push(Json::Object(p));
            text_part_placed = true;
        }
    }
    if !text_part_placed {
        new_parts.push(serde_json::json!({"text": text}));
    }
    new_parts
}

#[derive(Debug)]
struct GeminiGenerateContentMessageAlignment {
    indices: Vec<Option<usize>>,
}

impl GeminiGenerateContentMessageAlignment {
    fn new(ann_non_sys: &[&Json], base_non_sys: &[&Json]) -> Result<Self> {
        let mut indices = super::align_changed_items(ann_non_sys, base_non_sys)?;
        // Assistant turns own call signatures. Match their complete call-ID
        // sets after shared alignment, preserving its existing single-edit
        // positional behavior even when that edit adds or removes calls.
        let edited_ids = ann_non_sys
            .iter()
            .map(|message| gemini_assistant_call_ids(message))
            .collect::<Vec<_>>();
        let baseline_ids = base_non_sys
            .iter()
            .map(|message| gemini_assistant_call_ids(message))
            .collect::<Vec<_>>();
        for (index, identity) in edited_ids.iter().enumerate() {
            let Some(identity) = identity else { continue };
            if indices[index].is_some()
                || edited_ids
                    .iter()
                    .filter(|ids| ids.as_ref() == Some(identity))
                    .count()
                    != 1
                || baseline_ids
                    .iter()
                    .filter(|ids| ids.as_ref() == Some(identity))
                    .count()
                    != 1
            {
                continue;
            }
            if let Some(base_index) = baseline_ids
                .iter()
                .position(|ids| ids.as_ref() == Some(identity))
                && !indices.contains(&Some(base_index))
            {
                indices[index] = Some(base_index);
            }
        }
        Ok(Self { indices })
    }

    fn base_idx_for(&self, i: usize) -> Option<usize> {
        self.indices.get(i).copied().flatten()
    }
}

fn gemini_assistant_call_ids(message: &Json) -> Option<Vec<&str>> {
    if message.get("role").and_then(Json::as_str) != Some("assistant") {
        return None;
    }
    let mut ids = message
        .get("tool_calls")?
        .as_array()?
        .iter()
        .map(|call| call.get("id")?.as_str().filter(|id| !id.is_empty()))
        .collect::<Option<Vec<_>>>()?;
    if ids.is_empty() {
        return None;
    }
    ids.sort_unstable();
    if ids.windows(2).any(|pair| pair[0] == pair[1]) {
        return None;
    }
    Some(ids)
}

fn gemini_content_idx_of_base_msg(
    orig_contents: &[Json],
    base_non_sys_len: usize,
) -> Result<Vec<usize>> {
    let mut mapping = Vec::with_capacity(base_non_sys_len);
    for (cidx, content) in orig_contents.iter().enumerate() {
        let n = gemini_content_to_messages(content)?.len().max(1);
        for _ in 0..n {
            if mapping.len() < base_non_sys_len {
                mapping.push(cidx);
            }
        }
    }
    let last = orig_contents.len().saturating_sub(1);
    while mapping.len() < base_non_sys_len {
        mapping.push(last);
    }
    Ok(mapping)
}

fn gemini_content_msg_counts(mapping: &[usize], orig_content_count: usize) -> Vec<usize> {
    let mut counts = vec![0usize; orig_content_count];
    for &cidx in mapping {
        if cidx < counts.len() {
            counts[cidx] += 1;
        }
    }
    counts
}

fn gemini_call_id_to_name(messages: &[Message]) -> HashMap<String, String> {
    messages
        .iter()
        .filter_map(|m| match m {
            Message::Assistant {
                tool_calls: Some(tcs),
                ..
            } => Some(
                tcs.iter()
                    .map(|tc| (tc.id.clone(), tc.function.name.clone())),
            ),
            _ => None,
        })
        .flatten()
        .collect()
}

fn gemini_run_end(
    start: usize,
    ann_len: usize,
    orig_cidx: usize,
    alignment: &GeminiGenerateContentMessageAlignment,
    content_idx_of_base_msg: &[usize],
) -> usize {
    let mut run_end = start + 1;
    while run_end < ann_len {
        match alignment.base_idx_for(run_end) {
            Some(bidx) if content_idx_of_base_msg[bidx] == orig_cidx => run_end += 1,
            _ => break,
        }
    }
    run_end
}

fn gemini_run_is_unchanged(
    start: usize,
    run_end: usize,
    expected_len: usize,
    alignment: &GeminiGenerateContentMessageAlignment,
    ann_non_sys: &[&Json],
    base_non_sys: &[&Json],
) -> bool {
    let run_len = run_end - start;
    run_len == expected_len
        && (start..run_end).all(|j| {
            alignment.base_idx_for(j) == alignment.base_idx_for(start).map(|base| base + j - start)
        })
        && (start..run_end).all(|j| {
            alignment
                .base_idx_for(j)
                .and_then(|bidx| base_non_sys.get(bidx))
                .map(|bm| *bm == ann_non_sys[j])
                .unwrap_or(false)
        })
}

fn patch_gemini_missing_content_run(
    run: &[&Json],
    call_id_to_name: &HashMap<String, String>,
) -> Result<Option<Json>> {
    if run.len() > 1 {
        return Err(FlowError::Internal(
            "Gemini encode: multiple messages map to a missing content item".into(),
        ));
    }
    match run.first() {
        Some(m) => normalized_to_gemini_content(m, call_id_to_name),
        None => Ok(None),
    }
}

fn patch_gemini_non_system_contents(
    obj: &mut serde_json::Map<String, Json>,
    messages: &[Message],
    ann_non_sys: &[&Json],
    base_non_sys: &[&Json],
) -> Result<()> {
    if ann_non_sys == base_non_sys {
        return Ok(());
    }
    let call_id_to_name = gemini_call_id_to_name(messages);
    let orig_contents: Vec<Json> = obj
        .get("contents")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();
    let alignment = GeminiGenerateContentMessageAlignment::new(ann_non_sys, base_non_sys)?;
    let content_idx_of_base_msg =
        gemini_content_idx_of_base_msg(&orig_contents, base_non_sys.len())?;
    let content_msg_count =
        gemini_content_msg_counts(&content_idx_of_base_msg, orig_contents.len());

    let mut new_contents = Vec::new();
    let mut processed_cidxs = HashSet::new();
    let mut fresh_contents = HashSet::new();
    let mut i = 0;
    while i < ann_non_sys.len() {
        let Some(base_idx) = alignment.base_idx_for(i) else {
            if let Some(item) = normalized_to_gemini_content(ann_non_sys[i], &call_id_to_name)? {
                fresh_contents.insert(new_contents.len());
                new_contents.push(item);
            }
            i += 1;
            continue;
        };
        let orig_cidx = content_idx_of_base_msg[base_idx];
        if processed_cidxs.contains(&orig_cidx) {
            if let Some(original) = orig_contents.get(orig_cidx) {
                let mut original = original.clone();
                // The first fragment already carries this turn's thought parts.
                // Later fragments need only their original response metadata.
                if let Some(parts) = original.get_mut("parts").and_then(Json::as_array_mut) {
                    parts.retain(|part| part.get("functionResponse").is_some());
                }
                if let Some(item) = patch_changed_gemini_content(
                    &original,
                    &ann_non_sys[i..i + 1],
                    &call_id_to_name,
                )? {
                    new_contents.push(item);
                }
            }
            i += 1;
            continue;
        }

        let run_end = gemini_run_end(
            i,
            ann_non_sys.len(),
            orig_cidx,
            &alignment,
            &content_idx_of_base_msg,
        );
        processed_cidxs.insert(orig_cidx);
        let expected_len = content_msg_count.get(orig_cidx).copied().unwrap_or(1);
        if gemini_run_is_unchanged(
            i,
            run_end,
            expected_len,
            &alignment,
            ann_non_sys,
            base_non_sys,
        ) {
            if let Some(orig) = orig_contents.get(orig_cidx) {
                new_contents.push(orig.clone());
            }
        } else {
            let run: Vec<&Json> = ann_non_sys[i..run_end].to_vec();
            let item = orig_contents
                .get(orig_cidx)
                .map(|orig| patch_changed_gemini_content(orig, &run, &call_id_to_name))
                .unwrap_or_else(|| patch_gemini_missing_content_run(&run, &call_id_to_name))?;
            if let Some(item) = item {
                new_contents.push(item);
            }
        }

        i = run_end;
    }
    preserve_gemini_function_call_fields(
        &mut new_contents,
        &orig_contents,
        &processed_cidxs,
        &fresh_contents,
    )?;
    obj.insert("contents".into(), Json::Array(new_contents));
    Ok(())
}

// A changed call list can leave its turn unmatched. Preserve the original
// call part's metadata by unique effective call ID even across split/merged
// turns, without borrowing fields from unrelated or ambiguous calls.
fn preserve_gemini_function_call_fields(
    contents: &mut [Json],
    original: &[Json],
    aligned_originals: &HashSet<usize>,
    fresh_contents: &HashSet<usize>,
) -> Result<()> {
    let mut original_parts: HashMap<&str, Option<&Json>> = HashMap::new();
    let mut unclaimed_metadata = HashSet::new();
    for (index, content) in original.iter().enumerate() {
        let Some(parts) = content.get("parts").and_then(Json::as_array) else {
            continue;
        };
        for part in parts {
            if let Some(id) = gemini_function_call_part_id(part) {
                original_parts
                    .entry(id)
                    .and_modify(|part| *part = None)
                    .or_insert(Some(part));
                if !aligned_originals.contains(&index)
                    && part.as_object().is_some_and(|fields| fields.len() > 1)
                {
                    unclaimed_metadata.insert(id);
                }
            }
        }
    }
    let mut edited_counts = HashMap::<String, usize>::new();
    for part in contents
        .iter()
        .filter_map(|content| content.get("parts").and_then(Json::as_array))
        .flatten()
    {
        if let Some(id) = gemini_function_call_part_id(part) {
            *edited_counts.entry(id.to_string()).or_default() += 1;
        }
    }
    for (index, content) in contents.iter_mut().enumerate() {
        let Some(parts) = content.get_mut("parts").and_then(Json::as_array_mut) else {
            continue;
        };
        for part in parts {
            let Some(id) = gemini_function_call_part_id(part) else {
                continue;
            };
            let original_part = original_parts.get(id).copied().flatten();
            let Some(original_part) = original_part.filter(|_| edited_counts.get(id) == Some(&1))
            else {
                if fresh_contents.contains(&index) && unclaimed_metadata.contains(id) {
                    return Err(FlowError::InvalidArgument(
                        "Cannot preserve Gemini part metadata for an ambiguous repeated function call".into(),
                    ));
                }
                continue;
            };
            let mut patched = original_part.as_object().cloned().unwrap_or_default();
            patched.extend(part.as_object().cloned().unwrap_or_default());
            // Name-based IDs are normalized from legacy idless calls. Retain
            // the original wire shape when that same call survives.
            if original_part["functionCall"].get("id").is_none()
                && let Some(call) = patched
                    .get_mut("functionCall")
                    .and_then(Json::as_object_mut)
                && call.get("id") == call.get("name")
            {
                call.remove("id");
            }
            *part = Json::Object(patched);
        }
    }
    Ok(())
}

fn gemini_function_call_part_id(part: &Json) -> Option<&str> {
    let call = part.get("functionCall")?;
    call.get("id")
        .and_then(Json::as_str)
        .or_else(|| call.get("name").and_then(Json::as_str))
}

/// Rebuild a Gemini `contents` item for a position that changed from baseline.
///
/// Applies one or more normalized-message changes to an original Gemini content
/// item in a single pass over the original parts, preserving native metadata
/// (`thoughtSignature`, `thought`, `inlineData`, unmodeled fields). Surrounding
/// non-call parts keep their original positions; function-call slots follow the
/// annotated call order so reordered calls keep the right signatures.
///
/// `ann_msgs` is the slice of annotated messages that map to this content item.
/// For most content items it is a single message; for parallel `functionResponse`
/// items it may be multiple consecutive `Message::Tool` entries.
fn patch_changed_gemini_content(
    original_item: &Json,
    ann_msgs: &[&Json],
    call_id_to_name: &HashMap<String, String>,
) -> Result<Option<Json>> {
    let orig_obj = original_item
        .as_object()
        .ok_or_else(|| FlowError::Internal("original contents item is not an object".into()))?;
    // Missing role is treated as "user" on decode; mirror that here so valid roleless
    // content items are not silently dropped when edited.
    let orig_role = orig_obj
        .get("role")
        .and_then(Json::as_str)
        .unwrap_or("user");
    let orig_parts = orig_obj
        .get("parts")
        .and_then(|v| v.as_array())
        .ok_or_else(|| FlowError::Internal("original contents item has no parts array".into()))?;

    // For multi-message runs (parallel functionResponse), apply changes to one
    // representative message first, then chain the rest.
    let ann_msg = match ann_msgs.first() {
        Some(m) => m,
        None => return Ok(None),
    };
    let msg_obj = match ann_msg.as_object() {
        Some(o) => o,
        None => return Ok(None),
    };

    let ann_role = msg_obj
        .get("role")
        .and_then(Json::as_str)
        .unwrap_or(orig_role);
    // Apply the same role validation as normalized_to_gemini_content to catch
    // unsupported roles injected by interceptors on the edit path.
    let gemini_role = match ann_role {
        "assistant" => "model",
        "tool" => "user",
        "user" => "user",
        other => {
            return Err(FlowError::InvalidArgument(format!(
                "Gemini encoder: role '{other}' has no Gemini equivalent \
                 (only 'user' and 'assistant' are supported)"
            )));
        }
    };

    let has_responses = orig_parts
        .iter()
        .any(|part| part.get("functionResponse").is_some());
    let patched = if has_responses {
        patch_gemini_tool_response_content(orig_parts, ann_msgs, call_id_to_name)?
    } else {
        patch_gemini_visible_content(orig_parts, msg_obj, gemini_role)?
    };
    Ok(patched.map(|value| {
        let mut content = orig_obj.clone();
        content.extend(value.as_object().cloned().unwrap_or_default());
        Json::Object(content)
    }))
}

fn gemini_function_response_updates<'a>(
    ann_msgs: &'a [&Json],
) -> Result<(
    HashMap<&'a str, GeminiGenerateContentFunctionResponsePayload>,
    Vec<&'a str>,
)> {
    let mut updates = HashMap::new();
    let mut update_order = Vec::new();
    for am in ann_msgs {
        let mo = am
            .as_object()
            .ok_or_else(|| FlowError::Internal("tool message is not an object".into()))?;
        let call_id = extract_tool_call_id(mo)?;
        let content_val = mo.get("content").unwrap_or(&Json::Null);
        let payload = function_response_payload_from_tool_content(content_val)?;
        if updates.insert(call_id, payload).is_some() {
            return Err(FlowError::InvalidArgument(format!(
                "Gemini encoder: duplicate Message::Tool tool_call_id '{call_id}'"
            )));
        }
        update_order.push(call_id);
    }
    Ok((updates, update_order))
}

fn function_response_call_id(fr: &Json) -> Option<&str> {
    fr.get("id")
        .and_then(|v| v.as_str())
        .or_else(|| fr.get("name").and_then(|v| v.as_str()))
}

fn build_gemini_function_response_part(
    call_id: &str,
    name: &str,
    payload: GeminiGenerateContentFunctionResponsePayload,
    original_fr: Option<&Json>,
) -> Json {
    let mut new_fr = original_fr
        .and_then(Json::as_object)
        .cloned()
        .unwrap_or_default();
    new_fr.insert("id".into(), Json::String(call_id.to_string()));
    new_fr.insert("name".into(), Json::String(name.to_string()));
    new_fr.insert("response".into(), payload.response);
    if let Some(parts) = payload.parts {
        new_fr.insert("parts".into(), Json::Array(parts));
    }
    serde_json::json!({"functionResponse": Json::Object(new_fr)})
}

fn patch_gemini_tool_response_content(
    orig_parts: &[Json],
    ann_msgs: &[&Json],
    call_id_to_name: &HashMap<String, String>,
) -> Result<Option<Json>> {
    let (visible_msgs, tool_msgs): (Vec<&Json>, Vec<&Json>) = ann_msgs
        .iter()
        .copied()
        .partition(|message| message.get("role").and_then(Json::as_str) != Some("tool"));
    let parts = match visible_msgs.as_slice() {
        [] => orig_parts
            .iter()
            .filter(|part| !is_gemini_visible_part(part))
            .cloned()
            .collect(),
        [message] if message.get("role").and_then(Json::as_str) == Some("user") => {
            patched_gemini_visible_parts(orig_parts, message)?
        }
        [message] => {
            return Err(FlowError::InvalidArgument(format!(
                "Gemini encoder: a functionResponse turn carries a {} message beside its responses; only a user message can share the turn",
                message["role"]
            )));
        }
        _ => {
            return Err(FlowError::InvalidArgument(
                "Gemini encoder: a functionResponse turn carries more than one visible message"
                    .into(),
            ));
        }
    };
    let (mut updates, update_order) = gemini_function_response_updates(&tool_msgs)?;
    let mut new_parts = Vec::new();
    for call_id in update_order {
        let Some(payload) = updates.remove(call_id) else {
            continue;
        };
        let original_part = orig_parts.iter().find(|part| {
            part.get("functionResponse")
                .and_then(function_response_call_id)
                == Some(call_id)
        });
        let original_fr = original_part.and_then(|part| part.get("functionResponse"));
        let name = original_fr
            .and_then(|fr| fr.get("name"))
            .and_then(Json::as_str)
            .or_else(|| call_id_to_name.get(call_id).map(String::as_str))
            .unwrap_or(call_id);
        let mut part = original_part
            .and_then(Json::as_object)
            .cloned()
            .unwrap_or_default();
        let rebuilt = build_gemini_function_response_part(call_id, name, payload, original_fr);
        part.extend(rebuilt.as_object().cloned().unwrap_or_default());
        new_parts.push(Json::Object(part));
    }

    let mut responses = new_parts.into_iter();
    let mut new_parts = Vec::with_capacity(parts.len());
    for part in parts {
        if part.get("functionResponse").is_some() {
            new_parts.extend(responses.next());
        } else {
            new_parts.push(part);
        }
    }
    new_parts.extend(responses);

    Ok(Some(
        serde_json::json!({"role": "user", "parts": new_parts}),
    ))
}

fn is_gemini_visible_part(part: &Json) -> bool {
    part.get("functionResponse").is_none()
        && part.get("functionCall").is_none()
        && part.get("thought").and_then(Json::as_bool) != Some(true)
}

fn patched_gemini_visible_parts(orig_parts: &[Json], message: &Json) -> Result<Vec<Json>> {
    let content = message.get("content").unwrap_or(&Json::Null);
    let baseline = serde_json::to_value(gemini_parts_to_message_content(orig_parts, "request")?)
        .map_err(|error| FlowError::Internal(error.to_string()))?;
    if baseline == *content {
        return Ok(orig_parts.to_vec());
    }
    let (new_content_parts, content_is_parts_form) = gemini_content_parts_from_normalized(content)?;
    Ok(merge_gemini_visible_parts(
        orig_parts,
        new_content_parts,
        Vec::new(),
        content_is_parts_form,
    ))
}

fn original_function_call_entries(orig_parts: &[Json]) -> Vec<(usize, Option<&str>, &str)> {
    orig_parts
        .iter()
        .enumerate()
        .filter_map(|(i, p)| {
            let fc = p.get("functionCall")?;
            let name = fc.get("name")?.as_str()?;
            let id = fc.get("id").and_then(Json::as_str);
            Some((i, id, name))
        })
        .collect()
}

fn matching_function_call_entry(
    entries: &[(usize, Option<&str>, &str)],
    consumed: &std::collections::HashSet<usize>,
    fn_id: Option<&str>,
    fn_name: &str,
) -> Option<(usize, Option<String>)> {
    let matched = fn_id
        .and_then(|id| {
            entries
                .iter()
                .find(|(idx, orig_id, _)| !consumed.contains(idx) && *orig_id == Some(id))
        })
        .or_else(|| {
            entries.iter().find(|(idx, orig_id, name)| {
                !consumed.contains(idx) && orig_id.is_none() && *name == fn_name
            })
        })?;
    Some((matched.0, matched.1.map(str::to_string)))
}

fn rebuilt_gemini_function_call_parts(
    orig_parts: &[Json],
    msg_obj: &serde_json::Map<String, Json>,
) -> Result<Vec<Json>> {
    let entries = original_function_call_entries(orig_parts);
    let mut consumed = std::collections::HashSet::<usize>::new();
    let mut rebuilt = Vec::new();
    let Some(tool_calls) = msg_obj.get("tool_calls").and_then(Json::as_array) else {
        return Ok(rebuilt);
    };

    for tc in tool_calls {
        let mut fc_obj = tool_call_to_fc_obj(tc)?;
        let fn_name = fc_obj
            .get("name")
            .and_then(Json::as_str)
            .unwrap_or("")
            .to_string();
        let fn_id = fc_obj.get("id").and_then(Json::as_str).map(str::to_string);
        if let Some((orig_idx, orig_id)) =
            matching_function_call_entry(&entries, &consumed, fn_id.as_deref(), fn_name.as_str())
        {
            consumed.insert(orig_idx);
            if orig_id.is_none() && fn_id.as_deref() == Some(fn_name.as_str()) {
                fc_obj.remove("id");
            }
            let mut part_obj = orig_parts[orig_idx]
                .as_object()
                .cloned()
                .unwrap_or_default();
            part_obj.insert("functionCall".into(), Json::Object(fc_obj));
            rebuilt.push(Json::Object(part_obj));
        } else {
            rebuilt.push(serde_json::json!({"functionCall": Json::Object(fc_obj)}));
        }
    }
    Ok(rebuilt)
}

fn replacement_content_part(
    orig_part: &Json,
    replacement: Json,
    content_is_parts_form: bool,
) -> Json {
    if content_is_parts_form {
        return replacement;
    }
    let mut part = orig_part.as_object().cloned().unwrap_or_default();
    part.extend(replacement.as_object().cloned().unwrap_or_default());
    Json::Object(part)
}

fn merge_gemini_original_parts(
    orig_parts: &[Json],
    new_content_parts: Vec<Json>,
    rebuilt_fn_calls: Vec<Json>,
    content_is_parts_form: bool,
) -> Vec<Json> {
    let mut parts = merge_gemini_visible_parts(
        orig_parts,
        new_content_parts,
        rebuilt_fn_calls,
        content_is_parts_form,
    );
    if parts.is_empty() {
        parts.push(serde_json::json!({"text": ""}));
    }
    parts
}

fn merge_gemini_visible_parts(
    orig_parts: &[Json],
    new_content_parts: Vec<Json>,
    rebuilt_fn_calls: Vec<Json>,
    content_is_parts_form: bool,
) -> Vec<Json> {
    let mut parts = Vec::new();
    let mut new_content_parts = new_content_parts.into_iter();
    let mut rebuilt_fn_calls = rebuilt_fn_calls.into_iter();
    let mut content_emitted = false;

    for orig_part in orig_parts {
        content_emitted |= merge_gemini_original_part(
            orig_part,
            &mut new_content_parts,
            &mut rebuilt_fn_calls,
            content_is_parts_form,
            &mut parts,
        );
    }

    if content_emitted {
        parts.extend(new_content_parts);
    } else {
        parts.splice(0..0, new_content_parts);
    }
    parts.extend(rebuilt_fn_calls);
    parts
}

fn merge_gemini_original_part(
    orig_part: &Json,
    new_content_parts: &mut impl Iterator<Item = Json>,
    rebuilt_fn_calls: &mut impl Iterator<Item = Json>,
    content_is_parts_form: bool,
    parts: &mut Vec<Json>,
) -> bool {
    if orig_part.get("functionCall").is_some() {
        if let Some(rebuilt) = rebuilt_fn_calls.next() {
            parts.push(rebuilt);
        }
        return false;
    }
    let is_thought = orig_part.get("thought").and_then(Json::as_bool) == Some(true);
    let is_content_part = !is_thought
        && orig_part.get("functionResponse").is_none()
        && (content_is_parts_form || orig_part.get("text").is_some());
    if !is_content_part {
        parts.push(orig_part.clone());
        return false;
    }
    if let Some(replacement) = new_content_parts.next() {
        parts.push(replacement_content_part(
            orig_part,
            replacement,
            content_is_parts_form,
        ));
        return true;
    }
    false
}

fn decode_gemini_messages(obj: &serde_json::Map<String, Json>) -> Result<Vec<Message>> {
    let mut messages = Vec::new();
    if let Some(system) = obj.get("systemInstruction") {
        validate_system_instruction(system)?;
        if let Some(text) = system_instruction_text(system) {
            messages.push(
                serde_json::from_value(serde_json::json!({
                    "role": "system",
                    "content": text,
                }))
                .map_err(|e| {
                    FlowError::Internal(format!("Gemini system instruction decode: {e}"))
                })?,
            );
        }
    }
    let contents = obj
        .get("contents")
        .ok_or_else(|| FlowError::InvalidArgument("Gemini request is missing contents".into()))?;
    let contents = contents.as_array().ok_or_else(|| {
        FlowError::InvalidArgument("Gemini request contents must be an array".into())
    })?;
    for content in contents {
        messages.extend(gemini_content_to_messages(content)?);
    }
    Ok(messages)
}

fn decode_gemini_generation_params(
    obj: &serde_json::Map<String, Json>,
) -> Result<Option<GenerationParams>> {
    let config = match obj.get("generationConfig") {
        Some(value) if !value.is_object() => {
            return Err(FlowError::InvalidArgument(
                "Gemini generationConfig must be an object".into(),
            ));
        }
        value => value,
    };
    let temperature =
        decode_gemini_f64(config, "temperature", "Gemini temperature must be a number")?;
    let top_p = decode_gemini_f64(config, "topP", "Gemini topP must be a number")?;
    let max_tokens = config
        .and_then(|value| value.get("maxOutputTokens"))
        .map(|value| {
            value.as_u64().ok_or_else(|| {
                FlowError::InvalidArgument(
                    "Gemini maxOutputTokens must be a non-negative integer".into(),
                )
            })
        })
        .transpose()?;
    let stop = config
        .and_then(|value| value.get("stopSequences"))
        .map(|value| {
            serde_json::from_value::<Vec<String>>(value.clone()).map_err(|_| {
                FlowError::InvalidArgument(
                    "Gemini stopSequences must be an array of strings".into(),
                )
            })
        })
        .transpose()?;
    if temperature.is_none() && top_p.is_none() && max_tokens.is_none() && stop.is_none() {
        Ok(None)
    } else {
        Ok(Some(GenerationParams {
            temperature,
            max_tokens,
            top_p,
            stop,
        }))
    }
}

fn decode_gemini_f64(config: Option<&Json>, key: &str, error: &str) -> Result<Option<f64>> {
    config
        .and_then(|value| value.get(key))
        .map(|value| {
            value
                .as_f64()
                .ok_or_else(|| FlowError::InvalidArgument(error.into()))
        })
        .transpose()
}

fn decode_gemini_tools(obj: &serde_json::Map<String, Json>) -> Result<Option<Vec<ToolDefinition>>> {
    let Some(value) = obj.get("tools") else {
        return Ok(None);
    };
    let groups = value
        .as_array()
        .ok_or_else(|| FlowError::InvalidArgument("Gemini tools must be an array".into()))?;
    let mut definitions = Vec::new();
    for group in groups {
        decode_gemini_tool_group(group, &mut definitions)?;
    }
    Ok((!definitions.is_empty()).then_some(definitions))
}

fn decode_gemini_tool_group(group: &Json, definitions: &mut Vec<ToolDefinition>) -> Result<()> {
    let group_obj = group.as_object().ok_or_else(|| {
        FlowError::InvalidArgument("Gemini tools[] entry must be an object".into())
    })?;
    let has_declarations = group_obj.contains_key("functionDeclarations");
    if let Some(value) = group_obj.get("functionDeclarations") {
        let declarations = value.as_array().ok_or_else(|| {
            FlowError::InvalidArgument("Gemini functionDeclarations must be an array".into())
        })?;
        for declaration in declarations {
            definitions.push(decode_gemini_function_definition(declaration)?);
        }
    }
    let native_value = has_declarations
        .then(|| gemini_native_tool_fields(group_obj))
        .flatten()
        .or_else(|| (!has_declarations).then(|| group.clone()));
    if let Some(value) = native_value {
        definitions.push(ToolDefinition::ProviderNative {
            provider: GEMINI_PROVIDER.into(),
            kind: gemini_native_tool_kind(&value),
            value,
        });
    }
    Ok(())
}

fn decode_gemini_function_definition(fd: &Json) -> Result<ToolDefinition> {
    const MODELED_FUNCTION_DEFINITION_KEYS: &[&str] = &["name", "description", "parameters"];
    let fd_obj = fd.as_object().ok_or_else(|| {
        FlowError::InvalidArgument("Gemini functionDeclaration entry must be an object".into())
    })?;
    let name = fd_obj
        .get("name")
        .and_then(Json::as_str)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            FlowError::InvalidArgument(
                "Gemini functionDeclaration must have a non-empty 'name'".into(),
            )
        })?;
    let description = match fd_obj.get("description") {
        None => None,
        Some(Json::String(value)) => Some(value.clone()),
        Some(_) => {
            return Err(FlowError::InvalidArgument(
                "Gemini functionDeclaration.description must be a string".into(),
            ));
        }
    };
    let extra = fd_obj
        .iter()
        .filter(|(key, _)| !MODELED_FUNCTION_DEFINITION_KEYS.contains(&key.as_str()))
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect();
    Ok(ToolDefinition::Function {
        function: FunctionDefinition {
            name: name.to_string(),
            description,
            parameters: fd_obj.get("parameters").cloned(),
            strict: None,
            extra,
        },
        extra: Default::default(),
    })
}

fn decode_gemini_model(obj: &serde_json::Map<String, Json>) -> Result<Option<String>> {
    match obj.get("model") {
        None => Ok(None),
        Some(Json::String(value)) => Ok(Some(value.clone())),
        Some(_) => Err(FlowError::InvalidArgument(
            "Gemini request 'model' must be a string".into(),
        )),
    }
}

fn patch_gemini_visible_content(
    orig_parts: &[Json],
    msg_obj: &serde_json::Map<String, Json>,
    gemini_role: &str,
) -> Result<Option<Json>> {
    let content_val = msg_obj.get("content").unwrap_or(&Json::Null);
    let (new_content_parts, content_is_parts_form) =
        gemini_content_parts_from_normalized(content_val)?;
    let rebuilt_fn_calls = rebuilt_gemini_function_call_parts(orig_parts, msg_obj)?;
    let parts = merge_gemini_original_parts(
        orig_parts,
        new_content_parts,
        rebuilt_fn_calls,
        content_is_parts_form,
    );

    Ok(Some(
        serde_json::json!({"role": gemini_role, "parts": parts}),
    ))
}

/// Patch `generationConfig` with the modeled params, preserving unmodeled keys.
///
/// Modeled keys: `temperature`, `topP`, `maxOutputTokens`, `stopSequences`.
/// All other keys (e.g. `responseMimeType`, `responseSchema`, `thinkingConfig`)
/// are preserved regardless of whether `params` is `Some` or `None`.
const MODELED_GEN_CONFIG_KEYS: &[&str] =
    &["temperature", "topP", "maxOutputTokens", "stopSequences"];

fn patch_gemini_params(
    obj: &mut serde_json::Map<String, Json>,
    params: Option<&GenerationParams>,
) -> Result<()> {
    let Some(params) = params else {
        // Params cleared: remove only modeled keys; keep provider-native fields.
        if let Some(gc) = obj
            .get_mut("generationConfig")
            .and_then(|v| v.as_object_mut())
        {
            for key in MODELED_GEN_CONFIG_KEYS {
                gc.remove(*key);
            }
        }
        // If generationConfig is now empty (or was absent), drop the key entirely.
        if obj
            .get("generationConfig")
            .and_then(|v| v.as_object())
            .map(|m| m.is_empty())
            .unwrap_or(false)
        {
            obj.remove("generationConfig");
        }
        return Ok(());
    };

    let mut gen_config: serde_json::Map<String, Json> = obj
        .get("generationConfig")
        .and_then(|v| v.as_object())
        .cloned()
        .unwrap_or_default();

    match params.temperature {
        Some(t) => {
            gen_config.insert("temperature".into(), json_f64(t, "temperature")?);
        }
        None => {
            gen_config.remove("temperature");
        }
    }
    match params.top_p {
        Some(p) => {
            gen_config.insert("topP".into(), json_f64(p, "topP")?);
        }
        None => {
            gen_config.remove("topP");
        }
    }
    match params.max_tokens {
        Some(n) => {
            gen_config.insert("maxOutputTokens".into(), Json::from(n));
        }
        None => {
            gen_config.remove("maxOutputTokens");
        }
    }
    match &params.stop {
        Some(stop) => {
            insert_serialized(&mut gen_config, "stopSequences", stop, "stopSequences")?;
        }
        None => {
            gen_config.remove("stopSequences");
        }
    }

    if gen_config.is_empty() {
        obj.remove("generationConfig");
    } else {
        obj.insert("generationConfig".into(), Json::Object(gen_config));
    }
    Ok(())
}

/// Patch the `functionDeclarations` group inside `tools`, preserving original
/// group order, group-level sibling fields, and all other tool groups
/// (googleSearch, codeExecution, …) in their original positions.
///
/// Provider-native fields captured in `FunctionDefinition.extra`
/// (parametersJsonSchema, responseJsonSchema, response, behavior, …) are merged
/// back into the encoded functionDeclaration, with modeled fields (name,
/// description, parameters) taking precedence.
fn patch_gemini_tools(
    obj: &mut serde_json::Map<String, Json>,
    tools: Option<&Vec<ToolDefinition>>,
) -> Result<()> {
    let fn_declarations = gemini_function_declarations(tools)?;
    let native_groups = gemini_native_tool_groups(tools)?;

    // Walk the original tools array in order: replace the FIRST functionDeclarations
    // group with the rebuilt list, merge any native sibling fields through the
    // normalized ProviderNative item, replace native-only groups from the normalized
    // list, and append any newly added native groups. If there was no original
    // functionDeclarations group, append the new one at the end.
    let orig_tools = obj
        .get("tools")
        .and_then(|v| v.as_array())
        .cloned()
        .unwrap_or_default();

    // If the original request had multiple functionDeclarations groups, the decode path
    // already flattened them into a single normalized list so there is no way to know
    // which function belongs in which group after an edit.  Return an error rather than
    // silently collapsing all functions into the first group and losing the rest.
    let fn_decl_group_count = orig_tools
        .iter()
        .filter(|g| g.get("functionDeclarations").is_some())
        .count();
    if fn_decl_group_count > 1 {
        return Err(FlowError::InvalidArgument(format!(
            "Gemini encoder: the original request has {fn_decl_group_count} \
             functionDeclarations groups; editing tools with multiple groups is not \
             supported because the decode path flattens them and grouping cannot be \
             recovered. Use provider-native extra fields to manage multi-group tools."
        )));
    }
    let new_groups = rebuild_gemini_tool_groups(&orig_tools, &fn_declarations, &native_groups);

    if new_groups.is_empty() {
        obj.remove("tools");
    } else {
        obj.insert("tools".into(), Json::Array(new_groups));
    }
    Ok(())
}

fn gemini_function_declarations(tools: Option<&Vec<ToolDefinition>>) -> Result<Vec<Json>> {
    tools.into_iter().flatten().filter_map(|tool| match tool {
        ToolDefinition::Function { function, .. } => Some(gemini_function_declaration(function)),
        ToolDefinition::ProviderNative { provider, .. } if provider == GEMINI_PROVIDER => None,
        ToolDefinition::ProviderNative { provider, kind, .. } => Some(Err(FlowError::InvalidArgument(
            format!("Gemini encoder: ProviderNative tool '{kind}' (provider '{provider}') cannot be represented on the Gemini surface")
        ))),
    }).collect()
}

fn gemini_function_declaration(fd: &FunctionDefinition) -> Result<Json> {
    if fd.name.is_empty() {
        return Err(FlowError::InvalidArgument(
            "Gemini encoder: FunctionDefinition.name must be non-empty".into(),
        ));
    }
    if fd.strict.is_some() {
        return Err(FlowError::InvalidArgument(
            "Gemini encoder: FunctionDefinition.strict is not supported; remove it or use a provider-native extra field".into(),
        ));
    }
    let mut object = fd.extra.clone();
    object.insert("name".into(), Json::String(fd.name.clone()));
    if let Some(description) = &fd.description {
        object.insert("description".into(), Json::String(description.clone()));
    }
    if let Some(parameters) = &fd.parameters {
        object.insert("parameters".into(), parameters.clone());
    }
    Ok(Json::Object(object))
}

fn gemini_native_tool_groups(tools: Option<&Vec<ToolDefinition>>) -> Result<Vec<Json>> {
    tools
        .into_iter()
        .flatten()
        .filter_map(|tool| match tool {
            ToolDefinition::ProviderNative {
                provider, value, ..
            } if provider == GEMINI_PROVIDER => Some(validate_gemini_native_tool_group(value)),
            _ => None,
        })
        .collect()
}

fn validate_gemini_native_tool_group(value: &Json) -> Result<Json> {
    if !value.is_object() {
        return Err(FlowError::InvalidArgument(
            "Gemini encoder: ProviderNative tool value must be an object".into(),
        ));
    }
    if value.get("functionDeclarations").is_some() {
        return Err(FlowError::InvalidArgument(
            "Gemini encoder: ProviderNative tool value must not contain functionDeclarations; use ToolDefinition::Function instead".into(),
        ));
    }
    Ok(value.clone())
}

fn rebuild_gemini_tool_groups(
    orig_tools: &[Json],
    fn_declarations: &[Json],
    native_groups: &[Json],
) -> Vec<Json> {
    let mut new_groups = Vec::with_capacity(orig_tools.len());
    let mut fn_group_placed = false;
    let mut native_used = vec![false; native_groups.len()];
    for orig_group in orig_tools {
        let (placed, group) = rebuild_gemini_tool_group(
            orig_group,
            fn_declarations,
            native_groups,
            &mut native_used,
            fn_group_placed,
        );
        fn_group_placed |= placed;
        if let Some(group) = group {
            new_groups.push(group);
        }
    }
    if !fn_group_placed && !fn_declarations.is_empty() {
        new_groups.push(serde_json::json!({"functionDeclarations": fn_declarations}));
    }
    new_groups.extend(
        native_groups
            .iter()
            .enumerate()
            .filter(|(index, _)| !native_used[*index])
            .map(|(_, group)| group.clone()),
    );
    new_groups
}

fn rebuild_gemini_tool_group(
    orig_group: &Json,
    fn_declarations: &[Json],
    native_groups: &[Json],
    native_used: &mut [bool],
    fn_group_placed: bool,
) -> (bool, Option<Json>) {
    if orig_group.get("functionDeclarations").is_some() {
        if fn_group_placed {
            return (false, None);
        }
        let mut group = serde_json::Map::new();
        if !fn_declarations.is_empty() {
            group.insert(
                "functionDeclarations".into(),
                Json::Array(fn_declarations.to_vec()),
            );
        }
        merge_gemini_native_sibling_group(orig_group, native_groups, native_used, &mut group);
        return (true, (!group.is_empty()).then_some(Json::Object(group)));
    }
    let group = take_matching_native_group(
        native_groups,
        native_used,
        &gemini_native_tool_keys(orig_group),
    );
    (false, group)
}

fn merge_gemini_native_sibling_group(
    orig_group: &Json,
    native_groups: &[Json],
    native_used: &mut [bool],
    group: &mut serde_json::Map<String, Json>,
) {
    let keys = gemini_native_tool_keys(orig_group);
    if let Some(native_group) = take_matching_native_group(native_groups, native_used, &keys)
        && let Some(native_obj) = native_group.as_object()
    {
        group.extend(native_obj.clone());
    }
}

/// Overlay extra-field changes from `annotated` onto `obj`, guided by `baseline`.
fn patch_extra_fields(
    obj: &mut serde_json::Map<String, Json>,
    baseline: &serde_json::Map<String, Json>,
    annotated: &serde_json::Map<String, Json>,
) {
    for key in baseline.keys().filter(|k| !annotated.contains_key(*k)) {
        obj.remove(key);
    }
    for (key, value) in annotated {
        if baseline.get(key) != Some(value) {
            obj.insert(key.clone(), value.clone());
        }
    }
}

// ---------------------------------------------------------------------------
// Streaming codec
// ---------------------------------------------------------------------------

/// Streaming counterpart to [`GeminiGenerateContentCodec`].
///
/// Accumulates Gemini server-sent event chunks and assembles a complete response
/// that [`GeminiGenerateContentCodec::decode_response`] can consume.
/// Use [`StreamingCodec::validate_stream`](nemo_relay_types::codec::streaming::StreamingCodec::validate_stream)
/// to reject streams that end before a finish reason or a prompt block is received.
pub struct GeminiGenerateContentStreamingCodec {
    state: std::sync::Arc<std::sync::Mutex<GeminiGenerateContentStreamingState>>,
}

/// Default limit on the serialized JSON size, in bytes, of the arguments one Gemini function call
/// can assemble, however they are streamed. Gemini's output-token limits keep legitimate
/// arguments well below it.
pub const DEFAULT_MAX_STREAMED_FUNCTION_ARGS_BYTES: usize = 1024 * 1024;

/// Default limit, in bytes, on the cumulative work of assembling function arguments in one Gemini
/// stream: every byte a write allocates and every value it replaces, across all calls. It bounds
/// repeated growth and replacement that the size limit alone allows.
pub const DEFAULT_MAX_STREAMED_FUNCTION_ARGS_WORK_BYTES: usize = 8 * 1024 * 1024;

impl GeminiGenerateContentStreamingCodec {
    /// Creates a fresh streaming codec with empty accumulator state.
    pub fn new() -> Self {
        Self {
            state: std::sync::Arc::new(std::sync::Mutex::new(
                GeminiGenerateContentStreamingState::default(),
            )),
        }
    }

    /// Creates a streaming codec whose streamed function calls may assemble at most `max` bytes of
    /// arguments, instead of [`DEFAULT_MAX_STREAMED_FUNCTION_ARGS_BYTES`].
    pub fn with_max_function_args_bytes(max: usize) -> Self {
        let codec = Self::new();
        if let Ok(mut state) = codec.state.lock() {
            state.max_function_args_bytes = Some(max);
        }
        codec
    }

    /// Creates a streaming codec whose stream may spend at most `max` bytes of cumulative work
    /// assembling function arguments, instead of [`DEFAULT_MAX_STREAMED_FUNCTION_ARGS_WORK_BYTES`].
    pub fn with_max_function_args_work_bytes(max: usize) -> Self {
        let codec = Self::new();
        if let Ok(mut state) = codec.state.lock() {
            state.args_work.max = Some(max);
        }
        codec
    }
}

impl Default for GeminiGenerateContentStreamingCodec {
    fn default() -> Self {
        Self::new()
    }
}

impl nemo_relay_types::codec::streaming::StreamingCodec for GeminiGenerateContentStreamingCodec {
    fn validate_stream(&self, stream: LlmJsonStream) -> LlmJsonStream {
        LlmJsonStream::from_closeable(GeminiCompletionStream {
            inner: stream,
            provider_error: None,
            candidate_finished: None,
            prompt_blocked: false,
            ended: false,
        })
    }

    fn collector(&self) -> nemo_relay_types::api::runtime::LlmCollectorFn {
        let state = std::sync::Arc::clone(&self.state);
        Box::new(move |event: Json| -> Result<()> {
            let mut guard = state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.observe(&event)?;
            Ok(())
        })
    }

    fn borrowed_collector(&self) -> Option<nemo_relay_types::api::runtime::LlmBorrowedCollectorFn> {
        let state = std::sync::Arc::clone(&self.state);
        Some(Box::new(move |event: &Json| -> Result<()> {
            let mut guard = state
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            guard.observe(event)?;
            Ok(())
        }))
    }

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

struct GeminiCompletionStream {
    inner: LlmJsonStream,
    provider_error: Option<FlowError>,
    // The collector supports one candidate. Track source events before middleware can read ahead.
    candidate_finished: Option<bool>,
    prompt_blocked: bool,
    ended: bool,
}

impl Stream for GeminiCompletionStream {
    type Item = Result<Json>;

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
                if let Some(error) = event.get("error").filter(|error| error.is_object()) {
                    this.provider_error = Some(gemini_stream_error(error));
                } else {
                    if let Some(candidate) = event
                        .get("candidates")
                        .and_then(Json::as_array)
                        .and_then(|candidates| candidates.first())
                    {
                        let finished = this.candidate_finished.get_or_insert(false);
                        *finished |= candidate
                            .get("finishReason")
                            .and_then(Json::as_str)
                            .is_some_and(|reason| {
                                !reason.is_empty() && reason != "FINISH_REASON_UNSPECIFIED"
                            });
                    }
                    this.prompt_blocked |= event
                        .pointer("/promptFeedback/blockReason")
                        .and_then(Json::as_str)
                        .is_some_and(|reason| {
                            !reason.is_empty() && reason != "BLOCK_REASON_UNSPECIFIED"
                        });
                }
                Poll::Ready(Some(Ok(event)))
            }
            Poll::Ready(None) => {
                this.ended = true;
                if this.candidate_finished.unwrap_or(this.prompt_blocked) {
                    Poll::Ready(None)
                } else {
                    log::warn!(
                        target: "nemo_relay.runtime",
                        event = "llm_stream_incomplete",
                        reason = "missing_finish_reason";
                        "Gemini stream ended before the response finished"
                    );
                    Poll::Ready(Some(Err(FlowError::Internal(
                        "Gemini stream ended before the response finished".into(),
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

impl LlmStreamInner for GeminiCompletionStream {
    fn terminalize(self: Pin<&mut Self>) {
        let this = self.get_mut();
        this.ended = true;
        this.inner.terminalize();
    }

    fn close(self: Pin<&mut Self>) -> Pin<Box<dyn Future<Output = Result<()>> + Send + '_>> {
        let this = self.get_mut();
        this.ended = true;
        Box::pin(this.inner.close())
    }
}

#[derive(Debug, Default)]
struct GeminiGenerateContentStreamingState {
    /// Limit on a streamed function call's assembled arguments; the default applies when unset.
    max_function_args_bytes: Option<usize>,
    /// The cumulative work of assembling function arguments in this stream.
    args_work: GeminiArgsWork,
    parts: Vec<Json>,
    active_call: Option<GeminiStreamingFunctionCall>,
    candidate_index: Option<u64>,
    finish_reason: Option<String>,
    usage_metadata: Option<Json>,
    model_version: Option<String>,
    response_id: Option<String>,
    prompt_feedback: Option<Json>,
    /// Merged candidate-level extra fields (safetyRatings, groundingMetadata,
    /// citationMetadata, avgLogprobs, etc.) accumulated across SSE chunks.
    candidate_extra: serde_json::Map<String, Json>,
}

impl GeminiGenerateContentStreamingState {
    fn push_text_part(&mut self, text: &str, part_obj: &serde_json::Map<String, Json>) {
        let mut extra: serde_json::Map<String, Json> = part_obj
            .iter()
            .filter(|(k, _)| k.as_str() != "text")
            .map(|(k, v)| (k.clone(), v.clone()))
            .collect();

        if let Some(last_obj) = self.parts.last_mut().and_then(Json::as_object_mut) {
            let current_has_metadata = !extra.is_empty();
            let previous_has_metadata = last_obj.keys().any(|k| k != "text");
            let can_merge = last_obj.get("text").is_some_and(Json::is_string)
                && !current_has_metadata
                && !previous_has_metadata;
            if can_merge {
                let Some(Json::String(existing)) = last_obj.get_mut("text") else {
                    return;
                };
                existing.push_str(text);
                for (k, v) in extra {
                    last_obj.insert(k, v);
                }
                return;
            }
        }

        extra.insert("text".into(), Json::String(text.to_string()));
        self.parts.push(Json::Object(extra));
    }

    fn observe(&mut self, event: &Json) -> Result<()> {
        if let Some(error) = event.get("error").filter(|error| error.is_object()) {
            return Err(gemini_stream_error(error));
        }
        if let Some(candidates) = event.get("candidates").and_then(Json::as_array) {
            self.observe_candidate(candidates)?;
        }
        if let Some(usage) = event.get("usageMetadata") {
            self.usage_metadata = Some(usage.clone());
        }
        if let Some(feedback) = event.get("promptFeedback") {
            self.prompt_feedback = Some(feedback.clone());
        }
        if let Some(mv_val) = event.get("modelVersion") {
            match mv_val.as_str() {
                Some(s) => self.model_version = Some(s.to_string()),
                None => {
                    return Err(FlowError::InvalidArgument(
                        "Gemini streaming event modelVersion must be a string".into(),
                    ));
                }
            }
        }
        if let Some(rid_val) = event.get("responseId") {
            match rid_val.as_str() {
                Some(s) => self.response_id = Some(s.to_string()),
                None => {
                    return Err(FlowError::InvalidArgument(
                        "Gemini streaming event responseId must be a string".into(),
                    ));
                }
            }
        }
        Ok(())
    }

    fn observe_candidate(&mut self, candidates: &[Json]) -> Result<()> {
        let Some(candidate) = candidates.first() else {
            return Ok(());
        };
        if candidates.len() > 1 {
            return Err(FlowError::InvalidArgument(
                "Gemini streaming chunks with multiple candidates are not supported".into(),
            ));
        }
        let candidate_obj = candidate.as_object().ok_or_else(|| {
            FlowError::InvalidArgument("Gemini streaming candidate must be an object".into())
        })?;
        self.observe_candidate_index(candidate_obj)?;
        if let Some(parts) = candidate_obj
            .get("content")
            .and_then(|content| content.get("parts"))
            .and_then(Json::as_array)
        {
            self.observe_parts(parts)?;
        }
        self.observe_finish_reason(candidate)?;
        for (key, value) in candidate_obj {
            if !matches!(key.as_str(), "content" | "finishReason" | "index") {
                self.candidate_extra.insert(key.clone(), value.clone());
            }
        }
        Ok(())
    }

    fn observe_candidate_index(&mut self, candidate: &serde_json::Map<String, Json>) -> Result<()> {
        let index = candidate
            .get("index")
            .ok_or_else(|| {
                FlowError::InvalidArgument("Gemini streaming candidate index is required".into())
            })?
            .as_u64()
            .ok_or_else(|| {
                FlowError::InvalidArgument(
                    "Gemini streaming candidate index must be an unsigned integer".into(),
                )
            })?;
        match self.candidate_index {
            Some(previous) if previous != index => Err(FlowError::InvalidArgument(
                "Gemini streaming candidate index changed across chunks".into(),
            )),
            Some(_) => Ok(()),
            None if index == 0 => {
                self.candidate_index = Some(index);
                Ok(())
            }
            None => Err(FlowError::InvalidArgument(
                "Gemini streaming only supports candidate index 0".into(),
            )),
        }
    }

    fn observe_parts(&mut self, parts: &[Json]) -> Result<()> {
        for part in parts {
            let part_obj = part.as_object().ok_or_else(|| {
                FlowError::InvalidArgument("Gemini streaming parts entry must be an object".into())
            })?;
            let data_key = validate_single_gemini_part_data_field(part_obj, "streaming")?;
            // A function call marked as a thought is assembled like any other call, so the recorded
            // part is the call that was checked, with its thought metadata.
            if part.get("thought").and_then(Json::as_bool) == Some(true)
                && !part_obj.contains_key("functionCall")
            {
                self.parts.push(part.clone());
            } else {
                self.observe_part(part, part_obj, data_key)?;
            }
        }
        Ok(())
    }

    fn observe_part(
        &mut self,
        part: &Json,
        part_obj: &serde_json::Map<String, Json>,
        data_key: Option<&str>,
    ) -> Result<()> {
        match data_key {
            Some("text") => {
                let text = part.get("text").and_then(Json::as_str).ok_or_else(|| {
                    FlowError::InvalidArgument(
                        "Gemini streaming parts[].text must be a string".into(),
                    )
                })?;
                self.push_text_part(text, part_obj);
            }
            Some("functionResponse") => {
                return Err(FlowError::InvalidArgument(
                    "Gemini streaming response parts must not contain functionResponse".into(),
                ));
            }
            Some("functionCall") => self.observe_function_call_part(part, part_obj)?,
            _ => self.parts.push(part.clone()),
        }
        Ok(())
    }

    fn observe_function_call_part(
        &mut self,
        part: &Json,
        part_obj: &serde_json::Map<String, Json>,
    ) -> Result<()> {
        let call =
            RawStreamedFunctionCall::deserialize(&part_obj["functionCall"]).map_err(|error| {
                FlowError::InvalidArgument(format!("Gemini streaming functionCall: {error}"))
            })?;
        let joins_active = self.active_call.as_ref().is_some_and(|active| {
            !gemini_streamed_call_differs(active.name.as_deref(), call.name.as_deref())
                && !gemini_streamed_call_differs(active.id.as_deref(), call.id.as_deref())
        });
        let max_args = self
            .max_function_args_bytes
            .unwrap_or(DEFAULT_MAX_STREAMED_FUNCTION_ARGS_BYTES);
        if !joins_active {
            self.flush_function_call();
            if call.partial_args.is_empty() && call.will_continue.is_none() {
                // A complete call is checked against the same budget before it is kept.
                let cost = gemini_complete_args_cost(&call.args);
                if cost > max_args {
                    return Err(gemini_args_limit_error(max_args));
                }
                self.args_work.charge(cost)?;
                self.parts.push(part.clone());
                return Ok(());
            }
        }
        // A new call stays local until its first part succeeds, so a call whose first part fails is
        // never recorded. Starting it checks the initial `{}` and charges it to the work once.
        let mut started = None;
        let active = match self.active_call.as_mut() {
            Some(active) => active,
            None => started.insert(GeminiStreamingFunctionCall::start(
                max_args,
                &mut self.args_work,
            )?),
        };
        if active.name.is_none() {
            active.name = call.name;
        }
        if active.id.is_none() {
            active.id = call.id;
        }
        for (key, value) in part_obj {
            if key != "functionCall" && !active.part.contains_key(key) {
                active.part.insert(key.clone(), value.clone());
            }
        }
        for (key, value) in call.args {
            active.set_arg(key, value, &mut self.args_work)?;
        }
        for partial in &call.partial_args {
            active.apply_partial_arg(partial, &mut self.args_work)?;
        }
        if let Some(mut started) = started {
            self.parts.push(Json::Null);
            started.slot = self.parts.len() - 1;
            self.active_call = Some(started);
        }
        if call.will_continue != Some(true) {
            self.flush_function_call();
        }
        Ok(())
    }

    fn flush_function_call(&mut self) {
        let Some(active) = self.active_call.take() else {
            return;
        };
        let slot = active.slot;
        if let Some(part) = active.into_part() {
            self.parts[slot] = part;
        }
    }

    fn observe_finish_reason(&mut self, candidate: &Json) -> Result<()> {
        if let Some(reason) = candidate.get("finishReason") {
            self.finish_reason = Some(
                reason
                    .as_str()
                    .ok_or_else(|| {
                        FlowError::InvalidArgument(
                            "Gemini streaming candidate finishReason must be a string".into(),
                        )
                    })?
                    .to_string(),
            );
        }
        Ok(())
    }

    fn finalize(mut self) -> Json {
        self.flush_function_call();
        self.parts.retain(|part| !part.is_null());
        let mut candidate_obj = serde_json::Map::new();
        candidate_obj.insert(
            "content".into(),
            serde_json::json!({"role": "model", "parts": self.parts}),
        );
        if let Some(reason) = self.finish_reason {
            candidate_obj.insert("finishReason".into(), Json::String(reason));
        }
        candidate_obj.insert(
            "index".into(),
            Json::from(self.candidate_index.unwrap_or(0)),
        );
        // Merge accumulated candidate-level metadata so that decode_response can
        // populate ApiSpecificResponse::GeminiGenerateContent with the same fields as non-streaming.
        for (k, v) in self.candidate_extra {
            candidate_obj.entry(k).or_insert(v);
        }
        // A blocked prompt can finish without ever producing a candidate.
        let candidates = self
            .candidate_index
            .map(|_| Json::Object(candidate_obj))
            .into_iter()
            .collect();

        let mut output = serde_json::Map::new();
        output.insert("candidates".to_string(), Json::Array(candidates));
        if let Some(feedback) = self.prompt_feedback {
            output.insert("promptFeedback".to_string(), feedback);
        }
        if let Some(usage) = self.usage_metadata {
            output.insert("usageMetadata".to_string(), usage);
        }
        if let Some(mv) = self.model_version {
            output.insert("modelVersion".to_string(), Json::String(mv));
        }
        if let Some(rid) = self.response_id {
            output.insert("responseId".to_string(), Json::String(rid));
        }
        Json::Object(output)
    }
}

fn gemini_stream_error(error: &Json) -> FlowError {
    let status = error
        .get("status")
        .and_then(Json::as_str)
        .unwrap_or("error");
    let code = error
        .get("code")
        .and_then(Json::as_i64)
        .map(|code| format!(" ({code})"))
        .unwrap_or_default();
    let message = error
        .get("message")
        .and_then(Json::as_str)
        .unwrap_or("stream failed");
    // A provider failure after partial output must not trigger an automatic retry.
    FlowError::Internal(format!("Gemini stream reported {status}{code}: {message}"))
}

fn gemini_streamed_call_differs(active: Option<&str>, fragment: Option<&str>) -> bool {
    active
        .zip(fragment)
        .is_some_and(|(active, fragment)| active != fragment)
}

const GEMINI_STREAMED_ARG_MAX_INDEX: usize = 10_000;
/// The longest `partialArgs` jsonPath accepted, checked before the path is parsed.
const GEMINI_STREAMED_ARG_MAX_PATH_BYTES: usize = 4096;

const GEMINI_STREAMED_ARG_MAX_DEPTH: usize = 128;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawStreamedFunctionCall {
    name: Option<String>,
    id: Option<String>,
    #[serde(default)]
    args: serde_json::Map<String, Json>,
    #[serde(default)]
    partial_args: Vec<RawPartialArg>,
    will_continue: Option<bool>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct RawPartialArg {
    json_path: Option<String>,
    string_value: Option<String>,
    number_value: Option<serde_json::Number>,
    bool_value: Option<bool>,
    #[serde(default, deserialize_with = "deserialize_gemini_null_value")]
    null_value: bool,
}

fn deserialize_gemini_null_value<'de, D>(deserializer: D) -> std::result::Result<bool, D::Error>
where
    D: serde::Deserializer<'de>,
{
    match Json::deserialize(deserializer)? {
        Json::Null => Ok(true),
        Json::String(name) if name == "NULL_VALUE" => Ok(true),
        other => Err(serde::de::Error::custom(format!(
            "nullValue must be null or \"NULL_VALUE\", got {other}"
        ))),
    }
}

#[derive(Debug)]
struct GeminiStreamingFunctionCall {
    slot: usize,
    part: serde_json::Map<String, Json>,
    name: Option<String>,
    id: Option<String>,
    args: Json,
    /// The exact serialized size of `args`.
    assembled_bytes: usize,
    /// The most argument bytes this call may assemble.
    max_bytes: usize,
}

impl GeminiStreamingFunctionCall {
    fn new(slot: usize, max_bytes: usize) -> Self {
        let args = Json::Object(serde_json::Map::new());
        Self {
            slot,
            part: serde_json::Map::new(),
            name: None,
            id: None,
            assembled_bytes: gemini_json_size(&args),
            args,
            max_bytes,
        }
    }

    // Starts a call. Its initial `{}` must fit the per-call limit, and its two bytes are charged to the
    // stream's work once; continuations of the call reuse that charge.
    fn start(max_bytes: usize, work: &mut GeminiArgsWork) -> Result<Self> {
        let call = Self::new(0, max_bytes);
        if call.assembled_bytes > max_bytes {
            return Err(gemini_args_limit_error(max_bytes));
        }
        work.charge(call.assembled_bytes)?;
        Ok(call)
    }

    fn set_arg(&mut self, key: String, value: Json, work: &mut GeminiArgsWork) -> Result<()> {
        self.write_arg(&[GeminiArgPathToken::Key(key)], value, work)
    }

    // Writes a value only if the arguments' serialized size stays within the budget, and charges the
    // stream's cumulative work for what the write allocates and for any value it replaces. Gaps in an
    // array count as `null`, the written value counts once, and a replaced value is subtracted from
    // the size. A write beneath a value that is not an object or array is rejected.
    fn write_arg(
        &mut self,
        tokens: &[GeminiArgPathToken],
        value: Json,
        work: &mut GeminiArgsWork,
    ) -> Result<()> {
        let Some((added, removed)) =
            gemini_arg_write_delta(&self.args, tokens, gemini_json_size(&value))
        else {
            return Err(FlowError::InvalidArgument(
                "Gemini streamed function arguments write beneath a value that is not an object or array"
                    .into(),
            ));
        };
        let size = self
            .assembled_bytes
            .saturating_add(added)
            .saturating_sub(removed);
        if size > self.max_bytes {
            return Err(gemini_args_limit_error(self.max_bytes));
        }
        work.charge(added.saturating_add(removed))?;
        set_gemini_arg(&mut self.args, tokens, value);
        self.assembled_bytes = size;
        Ok(())
    }

    // Appends a string fragment to the value at its path, so each path keeps one buffer. A path
    // without a string starts one, which preserves an initial empty value; appending an empty
    // fragment to an existing string is a no-op.
    fn append_fragment(
        &mut self,
        tokens: &[GeminiArgPathToken],
        fragment: &str,
        work: &mut GeminiArgsWork,
    ) -> Result<()> {
        if !matches!(get_gemini_arg(&self.args, tokens), Some(Json::String(_))) {
            return self.write_arg(tokens, Json::String(fragment.to_owned()), work);
        }
        let added = gemini_json_size(&Json::String(fragment.to_owned())).saturating_sub(2);
        if added == 0 {
            return Ok(());
        }
        let size = self.assembled_bytes.saturating_add(added);
        if size > self.max_bytes {
            return Err(gemini_args_limit_error(self.max_bytes));
        }
        work.charge(added)?;
        if let Some(Json::String(existing)) = get_gemini_arg_mut(&mut self.args, tokens) {
            existing.push_str(fragment);
        }
        self.assembled_bytes = size;
        Ok(())
    }

    fn apply_partial_arg(
        &mut self,
        partial: &RawPartialArg,
        work: &mut GeminiArgsWork,
    ) -> Result<()> {
        let Some(path) = partial.json_path.as_deref().filter(|path| !path.is_empty()) else {
            return Ok(());
        };
        let tokens = streamed_gemini_arg_path(path)?;
        if let Some(chunk) = &partial.string_value {
            return self.append_fragment(&tokens, chunk, work);
        }
        let value = if let Some(number) = &partial.number_value {
            Json::Number(number.clone())
        } else if let Some(flag) = partial.bool_value {
            Json::Bool(flag)
        } else if partial.null_value {
            Json::Null
        } else {
            return Ok(());
        };
        self.write_arg(&tokens, value, work)
    }

    fn into_part(self) -> Option<Json> {
        let Self {
            mut part,
            name,
            id,
            args,
            ..
        } = self;
        let name = name?;
        let mut call = serde_json::Map::new();
        call.insert("name".into(), Json::String(name));
        if let Some(id) = id {
            call.insert("id".into(), Json::String(id));
        }
        call.insert("args".into(), args);
        part.insert("functionCall".into(), Json::Object(call));
        Some(Json::Object(part))
    }
}

#[derive(Debug, PartialEq)]
enum GeminiArgPathToken {
    Key(String),
    Index(usize),
}

fn streamed_gemini_arg_path(path: &str) -> Result<Vec<GeminiArgPathToken>> {
    if path.len() > GEMINI_STREAMED_ARG_MAX_PATH_BYTES {
        return Err(FlowError::InvalidArgument(format!(
            "Gemini streaming partialArgs jsonPath is longer than {GEMINI_STREAMED_ARG_MAX_PATH_BYTES} bytes"
        )));
    }
    let tokens = parse_gemini_arg_path(path)?;
    if tokens.is_empty() {
        return Err(FlowError::InvalidArgument(format!(
            "Gemini streaming partialArgs jsonPath '{path}' does not address an argument"
        )));
    }
    if tokens.len() > GEMINI_STREAMED_ARG_MAX_DEPTH {
        return Err(FlowError::InvalidArgument(format!(
            "Gemini streaming partialArgs jsonPath '{path}' nests deeper than {GEMINI_STREAMED_ARG_MAX_DEPTH} levels"
        )));
    }
    if tokens.iter().any(|token| {
        matches!(token, GeminiArgPathToken::Index(index) if *index > GEMINI_STREAMED_ARG_MAX_INDEX)
    }) {
        return Err(FlowError::InvalidArgument(format!(
            "Gemini streaming partialArgs jsonPath '{path}' indexes past {GEMINI_STREAMED_ARG_MAX_INDEX}"
        )));
    }
    Ok(tokens)
}

// Parses a path in one pass: a malformed bracket is an error rather than a character to skip.
fn parse_gemini_arg_path(path: &str) -> Result<Vec<GeminiArgPathToken>> {
    let path = path
        .strip_prefix("$.")
        .or_else(|| path.strip_prefix('$'))
        .unwrap_or(path);
    let chars: Vec<char> = path.chars().collect();
    let mut tokens = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '[' => match gemini_arg_path_bracket_token(&chars, i) {
                Some((token, end)) => {
                    tokens.push(token);
                    i = end;
                }
                None => {
                    return Err(FlowError::InvalidArgument(
                        "Gemini streaming partialArgs jsonPath has a malformed bracket".into(),
                    ));
                }
            },
            '.' => i += 1,
            // A closing bracket is consumed with its opening one, so any other is malformed.
            ']' => {
                return Err(FlowError::InvalidArgument(
                    "Gemini streaming partialArgs jsonPath has a stray closing bracket".into(),
                ));
            }
            _ => {
                let (key, end) = gemini_arg_path_bare_key(&chars, i);
                if end == i {
                    i += 1;
                } else {
                    tokens.push(GeminiArgPathToken::Key(key));
                    i = end;
                }
            }
        }
    }
    Ok(tokens)
}

fn gemini_arg_path_bracket_token(
    chars: &[char],
    open: usize,
) -> Option<(GeminiArgPathToken, usize)> {
    match chars.get(open + 1) {
        Some(&quote @ ('\'' | '"')) => gemini_arg_path_quoted_key(chars, open + 1, quote)
            .map(|(key, end)| (GeminiArgPathToken::Key(key), end)),
        _ => {
            let close = open + 1 + chars[open + 1..].iter().position(|c| *c == ']')?;
            let inner = &chars[open + 1..close];
            let start = inner.iter().position(|c| !c.is_whitespace())?;
            let end = inner.iter().rposition(|c| !c.is_whitespace())? + 1;
            let digits = &inner[start..end];
            digits.iter().all(char::is_ascii_digit).then(|| {
                let index = digits
                    .iter()
                    .collect::<String>()
                    .parse()
                    .unwrap_or(usize::MAX);
                (GeminiArgPathToken::Index(index), close + 1)
            })
        }
    }
}

fn gemini_arg_path_quoted_key(chars: &[char], open: usize, quote: char) -> Option<(String, usize)> {
    let mut key = String::new();
    let mut i = open + 1;
    while i < chars.len() && chars[i] != quote {
        if chars[i] == '\\' {
            i = gemini_arg_path_escape(chars, i, &mut key)?;
        } else {
            key.push(chars[i]);
            i += 1;
        }
    }
    (i < chars.len() && chars.get(i + 1) == Some(&']')).then_some((key, i + 2))
}

fn gemini_arg_path_bare_key(chars: &[char], start: usize) -> (String, usize) {
    let mut key = String::new();
    let mut i = start;
    while i < chars.len() {
        match chars[i] {
            '.' | '[' | ']' => break,
            '\\' => match gemini_arg_path_escape(chars, i, &mut key) {
                Some(end) => i = end,
                None => break,
            },
            c => {
                key.push(c);
                i += 1;
            }
        }
    }
    (key, i)
}

fn gemini_arg_path_escape(chars: &[char], backslash: usize, out: &mut String) -> Option<usize> {
    let escaped = *chars.get(backslash + 1)?;
    if escaped == 'u'
        && let Some(high) = gemini_arg_path_hex4(chars, backslash + 2)
    {
        let mut end = backslash + 6;
        let mut units = vec![high];
        if (0xD800..=0xDBFF).contains(&high)
            && chars.get(end..end + 2) == Some(['\\', 'u'].as_slice())
            && let Some(low) = gemini_arg_path_hex4(chars, end + 2)
            && (0xDC00..=0xDFFF).contains(&low)
        {
            units.push(low);
            end += 6;
        }
        out.extend(
            char::decode_utf16(units).map(|unit| unit.unwrap_or(char::REPLACEMENT_CHARACTER)),
        );
        return Some(end);
    }
    out.push(match escaped {
        'n' => '\n',
        'r' => '\r',
        't' => '\t',
        'b' => '\u{8}',
        'f' => '\u{c}',
        other => other,
    });
    Some(backslash + 2)
}

fn gemini_arg_path_hex4(chars: &[char], start: usize) -> Option<u16> {
    let hex = chars.get(start..start + 4)?;
    hex.iter().all(char::is_ascii_hexdigit).then(|| {
        hex.iter()
            .filter_map(|digit| digit.to_digit(16))
            .fold(0, |code, digit| code * 16 + digit as u16)
    })
}

fn get_gemini_arg<'a>(target: &'a Json, tokens: &[GeminiArgPathToken]) -> Option<&'a Json> {
    tokens
        .iter()
        .try_fold(target, |current, token| match token {
            GeminiArgPathToken::Key(key) => current.as_object()?.get(key),
            GeminiArgPathToken::Index(index) => current.as_array()?.get(*index),
        })
}

// The serialized size of a JSON value, as `serde_json` writes it.
fn gemini_json_size(value: &Json) -> usize {
    serde_json::to_string(value).map_or(0, |text| text.len())
}

// The serialized size of an object member's quoted key and colon.
fn gemini_member_size(key: &str) -> usize {
    gemini_json_size(&Json::String(key.to_owned())).saturating_add(1)
}

// The serialized size of the new structure `set_gemini_arg` creates for `tokens`, ending in a value
// of `value_size` bytes.
fn gemini_arg_new_size(tokens: &[GeminiArgPathToken], value_size: usize) -> usize {
    let Some((token, rest)) = tokens.split_first() else {
        return value_size;
    };
    let inner = gemini_arg_new_size(rest, value_size);
    match token {
        GeminiArgPathToken::Key(key) => 2usize
            .saturating_add(gemini_member_size(key))
            .saturating_add(inner),
        GeminiArgPathToken::Index(index) => 2usize
            .saturating_add(index.saturating_mul(5))
            .saturating_add(inner),
    }
}

// The serialized bytes `set_gemini_arg` would add and remove when writing a value of `value_size`
// bytes at `tokens`, or `None` when it would leave the arguments unchanged.
fn gemini_arg_write_delta(
    current: &Json,
    tokens: &[GeminiArgPathToken],
    value_size: usize,
) -> Option<(usize, usize)> {
    let (token, rest) = tokens.split_first()?;
    match token {
        GeminiArgPathToken::Key(key) => {
            let object = current.as_object()?;
            match object.get(key) {
                Some(old) if rest.is_empty() => Some((value_size, gemini_json_size(old))),
                Some(child) => gemini_arg_write_delta(child, rest, value_size),
                None => {
                    let comma = usize::from(!object.is_empty());
                    let member = comma.saturating_add(gemini_member_size(key));
                    Some((
                        member.saturating_add(gemini_arg_new_size(rest, value_size)),
                        0,
                    ))
                }
            }
        }
        GeminiArgPathToken::Index(index) => {
            let array = current.as_array()?;
            match array.get(*index) {
                Some(old) if rest.is_empty() => Some((value_size, gemini_json_size(old))),
                Some(Json::Null) => Some((
                    gemini_arg_new_size(rest, value_size),
                    gemini_json_size(&Json::Null),
                )),
                Some(child) => gemini_arg_write_delta(child, rest, value_size),
                None => {
                    let gaps = *index - array.len();
                    let commas = if array.is_empty() {
                        gaps
                    } else {
                        gaps.saturating_add(1)
                    };
                    Some((
                        gaps.saturating_mul(4)
                            .saturating_add(commas)
                            .saturating_add(gemini_arg_new_size(rest, value_size)),
                        0,
                    ))
                }
            }
        }
    }
}

// The serialized size of a complete set of arguments, as `serde_json` writes the object.
fn gemini_complete_args_cost(args: &serde_json::Map<String, Json>) -> usize {
    let members = args
        .iter()
        .map(|(key, value)| gemini_member_size(key).saturating_add(gemini_json_size(value)))
        .fold(0, usize::saturating_add);
    2usize
        .saturating_add(members)
        .saturating_add(args.len().saturating_sub(1))
}

fn get_gemini_arg_mut<'a>(
    target: &'a mut Json,
    tokens: &[GeminiArgPathToken],
) -> Option<&'a mut Json> {
    tokens
        .iter()
        .try_fold(target, |current, token| match token {
            GeminiArgPathToken::Key(key) => current.as_object_mut()?.get_mut(key),
            GeminiArgPathToken::Index(index) => current.as_array_mut()?.get_mut(*index),
        })
}

// The cumulative work of assembling function arguments in one stream: every byte a write allocates
// and every replaced value it serializes. Unlike the size of the arguments, it never goes down.
#[derive(Debug, Default)]
struct GeminiArgsWork {
    used: usize,
    max: Option<usize>,
}

impl GeminiArgsWork {
    fn charge(&mut self, bytes: usize) -> Result<()> {
        let max = self
            .max
            .unwrap_or(DEFAULT_MAX_STREAMED_FUNCTION_ARGS_WORK_BYTES);
        let used = self.used.saturating_add(bytes);
        if used > max {
            return Err(FlowError::InvalidArgument(format!(
                "Gemini function arguments in this stream exceed {max} bytes of assembly work"
            )));
        }
        self.used = used;
        Ok(())
    }
}

fn gemini_args_limit_error(max: usize) -> FlowError {
    FlowError::InvalidArgument(format!(
        "Gemini streamed function arguments exceed {max} bytes"
    ))
}

fn set_gemini_arg(target: &mut Json, tokens: &[GeminiArgPathToken], value: Json) {
    let Some((last, head)) = tokens.split_last() else {
        return;
    };
    let mut current = target;
    for (position, token) in head.iter().enumerate() {
        let container = || match tokens[position + 1] {
            GeminiArgPathToken::Index(_) => Json::Array(Vec::new()),
            GeminiArgPathToken::Key(_) => Json::Object(serde_json::Map::new()),
        };
        current = match token {
            GeminiArgPathToken::Key(key) => {
                let Some(object) = current.as_object_mut() else {
                    return;
                };
                object.entry(key.clone()).or_insert_with(container)
            }
            GeminiArgPathToken::Index(index) => {
                let Some(array) = current.as_array_mut() else {
                    return;
                };
                while array.len() <= *index {
                    array.push(Json::Null);
                }
                if array[*index].is_null() {
                    array[*index] = container();
                }
                &mut array[*index]
            }
        };
    }
    match last {
        GeminiArgPathToken::Key(key) => {
            if let Some(object) = current.as_object_mut() {
                object.insert(key.clone(), value);
            }
        }
        GeminiArgPathToken::Index(index) => {
            if let Some(array) = current.as_array_mut() {
                while array.len() <= *index {
                    array.push(Json::Null);
                }
                array[*index] = value;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[path = "../tests/unit/gemini_generate_content_tests.rs"]
mod tests;
