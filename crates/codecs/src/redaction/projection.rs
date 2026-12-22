// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Clean provider projections from approved sanitized normalized data.
//!
//! The projection functions in this module deliberately consume normalized,
//! already-sanitized values only. They never receive the original provider
//! payload, so an unmodeled provider field cannot bypass the trajectory policy.

use std::borrow::Cow;

use serde_json::{Map, Value as Json, json};

use crate::resolve::response_codec;
use crate::resolve::{
    ProviderSurface, detect_request_surface_with_hint, detect_response_surface, request_codec,
};
use nemo_relay_types::api::llm::LlmRequest;
use nemo_relay_types::codec::content::ContentKind;
use nemo_relay_types::codec::request::AnnotatedLlmRequest;
use nemo_relay_types::codec::response::{
    AnnotatedLlmResponse, ApiSpecificResponse, FinishReason, ResponseToolCall, Usage,
};

/// Render a sanitized request through a fresh, provider-specific empty template.
///
/// The built-in request codec owns provider wire details. Starting from an
/// empty template prevents it from carrying original fields that the typed
/// trajectory contract does not model.
pub(super) fn render_request(
    surface: ProviderSurface,
    request: &AnnotatedLlmRequest,
) -> Option<LlmRequest> {
    let mut request = Cow::Borrowed(request);
    let template = LlmRequest {
        headers: Map::new(),
        content: request_template(surface, &mut request)?,
    };
    let codec = request_codec(surface);
    let mut rendered = codec.encode(&request, &template).ok()?;
    rendered.headers.clear();
    let provider_hint = match surface {
        ProviderSurface::AnthropicMessages => Some("anthropic.messages"),
        ProviderSurface::OCIGenAI => Some("oci.genai"),
        ProviderSurface::OpenAIChat
        | ProviderSurface::OpenAIResponses
        | ProviderSurface::GeminiGenerateContent => None,
    };
    (detect_request_surface_with_hint(&rendered.content, provider_hint) == Some(surface))
        .then_some(())?;
    codec.decode(&rendered).ok()?;
    Some(rendered)
}

/// Render one minimal, decoder-compatible provider response from normalized data.
///
/// No source-derived field is copied into the result. A source response with
/// multiple choices or candidates is therefore represented by at most the one
/// normalized result that Relay models.
pub(super) fn render_response(
    surface: ProviderSurface,
    response: &AnnotatedLlmResponse,
) -> Option<Json> {
    let rendered = match surface {
        ProviderSurface::OpenAIChat => render_openai_chat_response(response),
        ProviderSurface::OpenAIResponses => render_openai_responses_response(response),
        ProviderSurface::AnthropicMessages => render_anthropic_response(response),
        ProviderSurface::OCIGenAI => render_oci_response(response),
        ProviderSurface::GeminiGenerateContent => render_gemini_response(response),
    };
    (detect_response_surface(&rendered) == Some(surface)).then_some(())?;
    response_codec(surface).decode_response(&rendered).ok()?;
    Some(rendered)
}

fn request_template(
    surface: ProviderSurface,
    request: &mut Cow<'_, AnnotatedLlmRequest>,
) -> Option<Json> {
    Some(match surface {
        ProviderSurface::OpenAIChat | ProviderSurface::AnthropicMessages => {
            json!({"messages": []})
        }
        ProviderSurface::OpenAIResponses => json!({"input": []}),
        ProviderSurface::OCIGenAI => oci_request_template(request)?,
        ProviderSurface::GeminiGenerateContent => json!({"contents": []}),
    })
}

// Rebuild only the approved routing fields. Use the normalized model for the identifier.
fn oci_serving_mode(source: Option<&Json>, model: &str) -> Option<Json> {
    let kind = match source {
        Some(mode) => mode.get("servingType")?.as_str()?,
        None => "ON_DEMAND",
    };
    match kind {
        "ON_DEMAND" => Some(json!({"servingType": kind, "modelId": model})),
        "DEDICATED" => Some(json!({"servingType": kind, "endpointId": model})),
        _ => None,
    }
}

fn oci_request_template(request: &mut Cow<'_, AnnotatedLlmRequest>) -> Option<Json> {
    use nemo_relay_types::codec::request::ApiSpecificRequest;

    let (api_format, compartment_id, source_mode) = match request.api_specific.as_ref() {
        Some(ApiSpecificRequest::OCIGenAI {
            compartment_id,
            serving_mode,
            api_format,
        }) => (
            api_format.as_deref().unwrap_or("GENERIC").to_string(),
            compartment_id.clone(),
            serving_mode.as_ref(),
        ),
        _ => ("GENERIC".to_string(), None, None),
    };
    let chat_request = match api_format.as_str() {
        "COHERE" => json!({"apiFormat": "COHERE"}),
        "COHEREV2" => json!({"apiFormat": "COHEREV2", "messages": []}),
        _ => json!({"apiFormat": "GENERIC", "messages": []}),
    };
    let needs_envelope =
        request.model.is_some() || compartment_id.is_some() || source_mode.is_some();
    if !needs_envelope {
        return Some(chat_request);
    }

    let serving_mode = oci_serving_mode(source_mode, request.model.as_deref()?)?;
    let request = request.to_mut();
    match request.api_specific.as_mut() {
        Some(ApiSpecificRequest::OCIGenAI {
            serving_mode: target,
            ..
        }) => *target = Some(serving_mode.clone()),
        None => {
            request.api_specific = Some(ApiSpecificRequest::OCIGenAI {
                compartment_id: None,
                serving_mode: Some(serving_mode.clone()),
                api_format: Some(api_format),
            });
        }
        Some(_) => return None,
    }

    let mut envelope = Map::new();
    if let Some(compartment_id) = compartment_id {
        envelope.insert("compartmentId".into(), Json::String(compartment_id));
    }
    envelope.insert("servingMode".into(), serving_mode);
    envelope.insert("chatRequest".into(), chat_request);
    Some(Json::Object(envelope))
}

fn render_openai_chat_response(response: &AnnotatedLlmResponse) -> Json {
    let mut root = Map::new();
    insert_string(&mut root, "id", response.id.as_deref());
    insert_string(&mut root, "model", response.model.as_deref());

    let mut message = Map::new();
    message.insert("role".into(), Json::String("assistant".into()));
    let content = join_text_parts(
        response
            .output()
            .parts()
            .filter_map(|entry| match entry.kind {
                ContentKind::Text(text) => Some(text),
                _ => None,
            }),
    );
    let refusal = join_text_parts(
        response
            .output()
            .parts()
            .filter_map(|entry| match entry.kind {
                ContentKind::Refusal(text) => Some(text),
                _ => None,
            }),
    );
    if let Some(text) = content {
        message.insert("content".into(), Json::String(text.into_owned()));
    }
    if let Some(text) = refusal {
        message.insert("refusal".into(), Json::String(text.into_owned()));
    }
    if let Some(calls) = response.tool_calls.as_deref() {
        message.insert("tool_calls".into(), Json::Array(openai_tool_calls(calls)));
    }

    let mut choice = Map::new();
    choice.insert("index".into(), Json::from(0));
    choice.insert("message".into(), Json::Object(message));
    insert_string(
        &mut choice,
        "finish_reason",
        response
            .finish_reason
            .as_ref()
            .and_then(openai_finish_reason),
    );
    root.insert("choices".into(), Json::Array(vec![Json::Object(choice)]));
    insert_usage(
        &mut root,
        "usage",
        response.usage.as_ref(),
        UsageWire::OpenAIChat,
    );
    Json::Object(root)
}

fn render_openai_responses_response(response: &AnnotatedLlmResponse) -> Json {
    let mut root = Map::new();
    insert_string(&mut root, "id", response.id.as_deref());
    insert_string(&mut root, "model", response.model.as_deref());
    insert_string(
        &mut root,
        "status",
        response
            .finish_reason
            .as_ref()
            .and_then(openai_responses_status),
    );

    let mut output = Vec::new();
    let content: Vec<Json> = response
        .output()
        .parts()
        .filter_map(|entry| {
            let (kind, field, text) = match entry.kind {
                ContentKind::Text(text) => ("output_text", "text", text),
                ContentKind::Refusal(text) => ("refusal", "refusal", text),
                _ => return None,
            };
            Some(Json::Object(Map::from_iter([
                ("type".into(), Json::String(kind.into())),
                (field.into(), Json::String(text.to_owned())),
            ])))
        })
        .collect();
    if !content.is_empty() {
        let mut message = json!({
            "type": "message", "role": "assistant",
        });
        message["content"] = Json::Array(content);
        output.push(message);
    }
    output.extend(
        response
            .tool_calls
            .as_deref()
            .unwrap_or_default()
            .iter()
            .map(|call| {
                json!({
                    "type": "function_call",
                    "call_id": call.id,
                    "name": call.name,
                    "arguments": "{}",
                })
            }),
    );
    root.insert("output".into(), Json::Array(output));
    insert_usage(
        &mut root,
        "usage",
        response.usage.as_ref(),
        UsageWire::OpenAIResponses,
    );
    Json::Object(root)
}

fn render_anthropic_response(response: &AnnotatedLlmResponse) -> Json {
    let mut root = Map::new();
    insert_string(&mut root, "id", response.id.as_deref());
    root.insert("type".into(), Json::String("message".into()));
    root.insert("role".into(), Json::String("assistant".into()));
    insert_string(&mut root, "model", response.model.as_deref());
    insert_string(
        &mut root,
        "stop_reason",
        anthropic_response_stop_reason(response),
    );

    let mut content = Vec::new();
    if let Some(text) = response_text(response) {
        let mut part = json!({"type": "text"});
        part["text"] = Json::String(text.into_owned());
        content.push(part);
    }
    content.extend(
        response
            .tool_calls
            .as_deref()
            .unwrap_or_default()
            .iter()
            .map(|call| {
                json!({
                    "type": "tool_use",
                    "id": call.id,
                    "name": call.name,
                    "input": {},
                })
            }),
    );
    root.insert("content".into(), Json::Array(content));
    insert_usage(
        &mut root,
        "usage",
        response.usage.as_ref(),
        UsageWire::Anthropic,
    );
    Json::Object(root)
}

fn render_oci_response(response: &AnnotatedLlmResponse) -> Json {
    let mut chat_response = Map::new();
    chat_response.insert("apiFormat".into(), Json::String("GENERIC".into()));

    let mut message = Map::new();
    message.insert("role".into(), Json::String("ASSISTANT".into()));
    if let Some(text) = response_text(response) {
        let mut part = json!({"type": "TEXT"});
        part["text"] = Json::String(text.into_owned());
        message.insert("content".into(), Json::Array(vec![part]));
    }
    if let Some(calls) = response.tool_calls.as_deref() {
        message.insert(
            "toolCalls".into(),
            Json::Array(
                calls
                    .iter()
                    .map(|call| {
                        json!({
                            "id": call.id,
                            "name": call.name,
                            "arguments": "{}",
                        })
                    })
                    .collect(),
            ),
        );
    }

    let mut choice = Map::new();
    choice.insert("index".into(), Json::from(0));
    choice.insert("message".into(), Json::Object(message));
    insert_string(
        &mut choice,
        "finishReason",
        response
            .finish_reason
            .as_ref()
            .and_then(openai_finish_reason),
    );
    chat_response.insert("choices".into(), Json::Array(vec![Json::Object(choice)]));
    insert_usage(
        &mut chat_response,
        "usage",
        response.usage.as_ref(),
        UsageWire::Oci,
    );

    let mut root = Map::new();
    insert_string(&mut root, "modelId", response.model.as_deref());
    root.insert("chatResponse".into(), Json::Object(chat_response));
    Json::Object(root)
}

fn render_gemini_response(response: &AnnotatedLlmResponse) -> Json {
    let mut root = Map::new();
    insert_string(&mut root, "responseId", response.id.as_deref());
    insert_string(&mut root, "modelVersion", response.model.as_deref());

    let mut parts = Vec::new();
    if let Some(text) = response_text(response) {
        parts.push(Json::Object(Map::from_iter([(
            "text".into(),
            Json::String(text.into_owned()),
        )])));
    }
    parts.extend(
        response
            .tool_calls
            .as_deref()
            .unwrap_or_default()
            .iter()
            .map(|call| {
                json!({
                    "functionCall": {"id": call.id, "name": call.name, "args": {}},
                })
            }),
    );

    let mut candidate = Map::new();
    candidate.insert("content".into(), json!({"role": "model", "parts": parts}));
    insert_string(
        &mut candidate,
        "finishReason",
        response
            .finish_reason
            .as_ref()
            .and_then(gemini_finish_reason),
    );
    root.insert(
        "candidates".into(),
        Json::Array(vec![Json::Object(candidate)]),
    );
    insert_usage(
        &mut root,
        "usageMetadata",
        response.usage.as_ref(),
        UsageWire::Gemini,
    );
    Json::Object(root)
}

fn response_text(response: &AnnotatedLlmResponse) -> Option<Cow<'_, str>> {
    // This fail-closed projection accepts only explicit portable text/refusals.
    // The shared default text accessor also permits native fallbacks, which are
    // deliberately excluded here even if a native value contains a text field.
    join_text_parts(
        response
            .output()
            .parts()
            .filter_map(|entry| match entry.kind {
                ContentKind::Text(text) | ContentKind::Refusal(text) => Some(text),
                _ => None,
            }),
    )
}

fn join_text_parts<'a>(mut parts: impl Iterator<Item = &'a str>) -> Option<Cow<'a, str>> {
    let first = parts.next()?;
    let Some(second) = parts.next() else {
        return Some(Cow::Borrowed(first));
    };
    let mut joined = String::with_capacity(first.len() + 1 + second.len());
    joined.push_str(first);
    joined.push('\n');
    joined.push_str(second);
    for part in parts {
        joined.push('\n');
        joined.push_str(part);
    }
    Some(Cow::Owned(joined))
}

fn openai_tool_calls(calls: &[ResponseToolCall]) -> Vec<Json> {
    calls
        .iter()
        .map(|call| {
            json!({
                "id": call.id,
                // Sanitized calls retain no wire kind. Keep the decoder-compatible
                // envelope without claiming the provider sent a function tag.
                "function": {"name": call.name, "arguments": "{}"},
            })
        })
        .collect()
}

fn insert_string(object: &mut Map<String, Json>, key: &str, value: Option<&str>) {
    if let Some(value) = value {
        object.insert(key.to_string(), Json::String(value.to_string()));
    }
}

fn openai_finish_reason(reason: &FinishReason) -> Option<&'static str> {
    match reason {
        FinishReason::Complete => Some("stop"),
        FinishReason::Length => Some("length"),
        FinishReason::ToolUse => Some("tool_calls"),
        FinishReason::ContentFilter => Some("content_filter"),
        FinishReason::Unknown(_) => None,
    }
}

fn openai_responses_status(reason: &FinishReason) -> Option<&'static str> {
    match reason {
        FinishReason::Complete | FinishReason::ToolUse => Some("completed"),
        FinishReason::Length | FinishReason::ContentFilter => Some("incomplete"),
        FinishReason::Unknown(_) => None,
    }
}

/// Render the response's Anthropic `stop_reason`.
///
/// Several stop reasons share one [`FinishReason`], such as `max_tokens` and
/// `model_context_window_exceeded` for [`FinishReason::Length`]. Keep the sanitized
/// raw value when it maps to the same finish reason, so the projection does not turn
/// one into the other.
fn anthropic_response_stop_reason(response: &AnnotatedLlmResponse) -> Option<&str> {
    let finish_reason = response.finish_reason.as_ref()?;
    if let Some(ApiSpecificResponse::AnthropicMessages {
        stop_reason: Some(raw),
        ..
    }) = response.api_specific.as_ref()
        && crate::anthropic::map_anthropic_stop_reason(raw) == *finish_reason
    {
        return Some(raw);
    }
    anthropic_stop_reason(finish_reason)
}

fn anthropic_stop_reason(reason: &FinishReason) -> Option<&'static str> {
    match reason {
        FinishReason::Complete => Some("end_turn"),
        FinishReason::Length => Some("max_tokens"),
        FinishReason::ToolUse => Some("tool_use"),
        FinishReason::ContentFilter => Some("refusal"),
        FinishReason::Unknown(_) => None,
    }
}

fn gemini_finish_reason(reason: &FinishReason) -> Option<&'static str> {
    match reason {
        FinishReason::Complete | FinishReason::ToolUse => Some("STOP"),
        FinishReason::Length => Some("MAX_TOKENS"),
        FinishReason::ContentFilter => Some("SAFETY"),
        FinishReason::Unknown(_) => None,
    }
}

#[derive(Clone, Copy)]
enum UsageWire {
    OpenAIChat,
    OpenAIResponses,
    Anthropic,
    Oci,
    Gemini,
}

fn insert_usage(object: &mut Map<String, Json>, key: &str, usage: Option<&Usage>, wire: UsageWire) {
    let Some(usage) = usage else {
        return;
    };
    let mut rendered = Map::new();
    match wire {
        UsageWire::OpenAIChat => {
            insert_u64(&mut rendered, "prompt_tokens", usage.prompt_tokens);
            insert_u64(&mut rendered, "completion_tokens", usage.completion_tokens);
            insert_u64(&mut rendered, "total_tokens", usage.total_tokens);
            if let Some(cache_read) = usage.cache_read_tokens {
                rendered.insert(
                    "prompt_tokens_details".into(),
                    json!({"cached_tokens": cache_read}),
                );
            }
        }
        UsageWire::OpenAIResponses => {
            insert_u64(&mut rendered, "input_tokens", usage.prompt_tokens);
            insert_u64(&mut rendered, "output_tokens", usage.completion_tokens);
            insert_u64(&mut rendered, "total_tokens", usage.total_tokens);
            if let Some(cache_read) = usage.cache_read_tokens {
                rendered.insert(
                    "input_tokens_details".into(),
                    json!({"cached_tokens": cache_read}),
                );
            }
        }
        UsageWire::Anthropic => {
            insert_u64(&mut rendered, "input_tokens", usage.prompt_tokens);
            insert_u64(&mut rendered, "output_tokens", usage.completion_tokens);
            insert_u64(
                &mut rendered,
                "cache_read_input_tokens",
                usage.cache_read_tokens,
            );
            insert_u64(
                &mut rendered,
                "cache_creation_input_tokens",
                usage.cache_write_total(),
            );
        }
        UsageWire::Oci => {
            insert_u64(&mut rendered, "promptTokens", usage.prompt_tokens);
            insert_u64(&mut rendered, "completionTokens", usage.completion_tokens);
            insert_u64(&mut rendered, "totalTokens", usage.total_tokens);
            if let Some(cache_read) = usage.cache_read_tokens {
                rendered.insert(
                    "promptTokensDetails".into(),
                    json!({"cachedTokens": cache_read}),
                );
            }
        }
        UsageWire::Gemini => {
            insert_u64(&mut rendered, "promptTokenCount", usage.prompt_tokens);
            insert_u64(
                &mut rendered,
                "candidatesTokenCount",
                usage.completion_tokens,
            );
            insert_u64(&mut rendered, "totalTokenCount", usage.total_tokens);
            insert_u64(
                &mut rendered,
                "cachedContentTokenCount",
                usage.cache_read_tokens,
            );
        }
    }
    if let Some(cost) = usage.cost.as_ref() {
        rendered.insert("cost".into(), cost_json(cost));
    }
    object.insert(key.to_string(), Json::Object(rendered));
}

fn insert_u64(object: &mut Map<String, Json>, key: &str, value: Option<u64>) {
    if let Some(value) = value {
        object.insert(key.to_string(), Json::from(value));
    }
}

fn cost_json(cost: &nemo_relay_types::codec::response::CostEstimate) -> Json {
    let mut rendered = Map::new();
    insert_f64(&mut rendered, "total", cost.total);
    insert_f64(&mut rendered, "input", cost.input);
    insert_f64(&mut rendered, "output", cost.output);
    insert_f64(&mut rendered, "cache_read", cost.cache_read);
    insert_f64(&mut rendered, "cache_write", cost.cache_write);
    rendered.insert("currency".into(), Json::String(cost.currency.clone()));
    Json::Object(rendered)
}

fn insert_f64(object: &mut Map<String, Json>, key: &str, value: Option<f64>) {
    if let Some(value) = value.and_then(serde_json::Number::from_f64) {
        object.insert(key.to_string(), Json::Number(value));
    }
}

#[cfg(test)]
#[path = "../../tests/unit/redaction_projection_tests.rs"]
mod tests;
