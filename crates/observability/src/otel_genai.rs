// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(missing_docs)]

//! OpenTelemetry GenAI semantic-convention projection.

#![allow(deprecated)] // Generated GenAI constants are retained for the pinned v1.42-era schema.

use crate::manual;
use crate::normalization::EventView;
use nemo_relay_types::Json;
use nemo_relay_types::api::scope::ScopeType;
use nemo_relay_types::codec::request::{
    ApiSpecificRequest, ContentPart, Message, MessageContent, tool_definition_identities,
};
use nemo_relay_types::codec::response::{
    AnnotatedLlmResponse, ApiSpecificResponse, FinishReason, Usage,
};
use opentelemetry::KeyValue;
use opentelemetry::trace::SpanKind;
use opentelemetry_semantic_conventions::attribute as semconv;
use serde_json::{Map, Value};
use std::sync::Arc;

#[doc(hidden)]
pub const OPERATION_CHAT: &str = "chat";
#[doc(hidden)]
pub const OPERATION_EMBEDDINGS: &str = "embeddings";
#[doc(hidden)]
pub const OPERATION_EXECUTE_TOOL: &str = "execute_tool";
#[doc(hidden)]
pub const OPERATION_GENERATE_CONTENT: &str = "generate_content";
#[doc(hidden)]
pub const OPERATION_INVOKE_AGENT: &str = "invoke_agent";
#[doc(hidden)]
pub const OPERATION_RETRIEVAL: &str = "retrieval";
#[doc(hidden)]
pub const OPERATION_TEXT_COMPLETION: &str = "text_completion";

// The pinned OpenTelemetry crate does not yet generate these development
// attributes. Keep only those keys projection-local until it does.
#[doc(hidden)]
pub const GEN_AI_REQUEST_PREVIOUS_RESPONSE_ID: &str = "gen_ai.request.previous_response.id";
#[doc(hidden)]
pub const GEN_AI_REQUEST_REASONING_LEVEL: &str = "gen_ai.request.reasoning.level";
#[doc(hidden)]
pub const GEN_AI_RETRIEVAL_TOP_K: &str = "gen_ai.retrieval.top_k";
#[doc(hidden)]
pub const GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS: &str = "gen_ai.usage.cache_write.input_tokens";

pub(crate) fn has_gen_ai_semantics(event: &EventView<'_>) -> bool {
    matches!(
        event.scope_type(),
        Some(
            ScopeType::Agent
                | ScopeType::Llm
                | ScopeType::Tool
                | ScopeType::Embedder
                | ScopeType::Retriever
        )
    ) || is_agent_turn(event)
}

pub(crate) fn is_agent_turn(event: &EventView<'_>) -> bool {
    event.scope_type() == Some(ScopeType::Custom)
        && event
            .metadata()
            .and_then(Json::as_object)
            .and_then(|metadata| metadata.get("nemo_relay_scope_role"))
            .and_then(Json::as_str)
            == Some("turn")
}

#[doc(hidden)]
pub fn span_name(event: &EventView<'_>) -> String {
    if !has_gen_ai_semantics(event) {
        return event.name().to_string();
    }
    let operation = operation_name(event);
    let qualifier = match event.scope_type() {
        Some(ScopeType::Agent) => Some(agent_name(event)),
        Some(ScopeType::Custom) if is_agent_turn(event) => {
            semantic_string(event, semconv::GEN_AI_AGENT_NAME)
        }
        Some(ScopeType::Tool) => Some(tool_name(event)),
        Some(ScopeType::Retriever) => data_source_id(event),
        Some(ScopeType::Llm | ScopeType::Embedder) => request_model(event),
        _ => None,
    };
    qualifier.filter(|value| !value.is_empty()).map_or_else(
        || operation.to_string(),
        |value| format!("{operation} {value}"),
    )
}

pub(crate) fn span_kind(event: &EventView<'_>) -> SpanKind {
    match event.scope_type() {
        Some(ScopeType::Agent | ScopeType::Tool) => SpanKind::Internal,
        Some(ScopeType::Llm | ScopeType::Embedder | ScopeType::Retriever) => SpanKind::Client,
        _ => SpanKind::Internal,
    }
}

#[doc(hidden)]
pub fn start_attributes(
    event: &EventView<'_>,
    explicit_conversation_id: Option<Arc<str>>,
) -> Vec<KeyValue> {
    let mut attributes = Vec::new();
    push_conversation_attribute(&mut attributes, event, explicit_conversation_id);
    if !has_gen_ai_semantics(event) {
        return attributes;
    }
    attributes.push(KeyValue::new(
        semconv::GEN_AI_OPERATION_NAME,
        operation_name(event),
    ));

    match event.scope_type() {
        Some(ScopeType::Agent) => {
            push_agent_attributes(&mut attributes, event);
        }
        Some(ScopeType::Custom) if is_agent_turn(event) => {
            push_explicit_internal_agent_attributes(&mut attributes, event);
        }
        Some(ScopeType::Llm) => {
            push_provider_and_server_attributes(&mut attributes, event);
            push_llm_request_attributes(&mut attributes, event);
            push_tool_definitions(&mut attributes, event);
        }
        Some(ScopeType::Tool) => {
            push_tool_attributes(&mut attributes, event);
            push_tool_content(
                &mut attributes,
                semconv::GEN_AI_TOOL_CALL_ARGUMENTS,
                event.input(),
            );
        }
        Some(ScopeType::Retriever) => {
            push_provider_and_server_attributes(&mut attributes, event);
            push_retrieval_attributes(&mut attributes, event);
        }
        Some(ScopeType::Embedder) => {
            push_provider_and_server_attributes(&mut attributes, event);
            push_embedding_request_attributes(&mut attributes, event);
        }
        _ => {}
    }
    attributes
}

#[doc(hidden)]
pub fn end_attributes(event: &EventView<'_>) -> Vec<KeyValue> {
    let mut attributes = Vec::new();
    push_error_attributes(&mut attributes, event);
    match event.scope_type() {
        Some(ScopeType::Llm) => push_llm_response_attributes(&mut attributes, event),
        Some(ScopeType::Embedder) => push_embedding_response_attributes(&mut attributes, event),
        Some(ScopeType::Tool) => {
            // Correlation can become available only at completion. Never replace
            // the start name with an end-event label.
            push_tool_metadata(&mut attributes, event);
            if !attributes.iter().any(|a| a.key.as_str() == "error.type") {
                push_tool_content(
                    &mut attributes,
                    semconv::GEN_AI_TOOL_CALL_RESULT,
                    event.output(),
                );
            }
        }
        _ => {}
    }
    attributes
}

/// Build the low-cardinality dimensions required by the standard GenAI client
/// metrics. Returns `None` when Relay cannot determine the required provider.
pub(crate) fn client_metric_attributes(event: &EventView<'_>) -> Option<Json> {
    let provider = provider_name(event)?;
    let mut attributes = Map::new();
    attributes.insert(
        semconv::GEN_AI_OPERATION_NAME.to_string(),
        Json::String(operation_name(event).to_string()),
    );
    attributes.insert(
        semconv::GEN_AI_PROVIDER_NAME.to_string(),
        Json::String(provider),
    );
    if let Some(model) = request_model(event) {
        attributes.insert(
            semconv::GEN_AI_REQUEST_MODEL.to_string(),
            Json::String(model),
        );
    }
    if let Some(model) = event
        .annotated_response()
        .and_then(|response| response.model.clone())
    {
        attributes.insert(
            semconv::GEN_AI_RESPONSE_MODEL.to_string(),
            Json::String(model),
        );
    }
    if let Some(address) = scalar_string(event, &[semconv::SERVER_ADDRESS, "server_address"]) {
        attributes.insert(semconv::SERVER_ADDRESS.to_string(), Json::String(address));
    }
    if let Some(port) = scalar_i64(event, &[semconv::SERVER_PORT, "server_port"]) {
        attributes.insert(semconv::SERVER_PORT.to_string(), Json::from(port));
    }
    Some(Json::Object(attributes))
}

pub(crate) fn push_embedding_response_attributes(
    attributes: &mut Vec<KeyValue>,
    event: &EventView<'_>,
) {
    if let Some(value) = scalar_string(
        event,
        &[semconv::GEN_AI_RESPONSE_MODEL, "response_model", "model"],
    ) {
        attributes.push(KeyValue::new(semconv::GEN_AI_RESPONSE_MODEL, value));
    }
    if let Some(value) = scalar_i64(
        event,
        &[
            semconv::GEN_AI_USAGE_INPUT_TOKENS,
            "input_tokens",
            "prompt_tokens",
        ],
    ) {
        attributes.push(KeyValue::new(semconv::GEN_AI_USAGE_INPUT_TOKENS, value));
    }
}

pub(crate) fn operation_name(event: &EventView<'_>) -> &'static str {
    match event.scope_type() {
        Some(ScopeType::Agent) => OPERATION_INVOKE_AGENT,
        Some(ScopeType::Custom) if is_agent_turn(event) => OPERATION_INVOKE_AGENT,
        Some(ScopeType::Tool) => OPERATION_EXECUTE_TOOL,
        Some(ScopeType::Embedder) => OPERATION_EMBEDDINGS,
        Some(ScopeType::Retriever) => OPERATION_RETRIEVAL,
        Some(ScopeType::Llm) => llm_operation_name(event),
        _ => OPERATION_CHAT,
    }
}

pub(crate) fn llm_operation_name(event: &EventView<'_>) -> &'static str {
    let name = event.name().to_ascii_lowercase();
    if name.contains("generate_content") || name.contains("generatecontent") {
        OPERATION_GENERATE_CONTENT
    } else if name.contains("completion") && !name.contains("chat") {
        OPERATION_TEXT_COMPLETION
    } else {
        OPERATION_CHAT
    }
}

pub(crate) fn push_provider_and_server_attributes(
    attributes: &mut Vec<KeyValue>,
    event: &EventView<'_>,
) {
    if let Some(provider) = provider_name(event) {
        attributes.push(KeyValue::new(semconv::GEN_AI_PROVIDER_NAME, provider));
    }
    if let Some(address) = scalar_string(event, &[semconv::SERVER_ADDRESS, "server_address"]) {
        attributes.push(KeyValue::new(semconv::SERVER_ADDRESS, address));
    }
    if let Some(port) = scalar_i64(event, &[semconv::SERVER_PORT, "server_port"]) {
        attributes.push(KeyValue::new(semconv::SERVER_PORT, port));
    }
}

#[doc(hidden)]
pub fn explicit_conversation_id(event: &EventView<'_>) -> Option<Arc<str>> {
    find_scalar(
        event,
        &[
            semconv::GEN_AI_CONVERSATION_ID,
            "conversation_id",
            "session_id",
            "thread_id",
        ],
        |value| match value {
            Json::String(text) => (!text.trim().is_empty()).then(|| Arc::from(text.as_str())),
            Json::Number(_) | Json::Bool(_) => Some(Arc::from(value.to_string())),
            _ => None,
        },
    )
}

pub(crate) fn push_conversation_attribute(
    attributes: &mut Vec<KeyValue>,
    event: &EventView<'_>,
    explicit_conversation_id: Option<Arc<str>>,
) {
    if let Some(conversation_id) = explicit_conversation_id
        .map(opentelemetry::Value::from)
        .or_else(|| {
            event
                .propagation_root_uuid()
                .filter(|root| !event.host.is_implicit_root(*root))
                .map(|root| root.to_string().into())
        })
    {
        attributes.push(KeyValue::new(
            semconv::GEN_AI_CONVERSATION_ID,
            conversation_id,
        ));
    }
}

pub(crate) fn push_agent_attributes(attributes: &mut Vec<KeyValue>, event: &EventView<'_>) {
    attributes.push(KeyValue::new(semconv::GEN_AI_AGENT_NAME, agent_name(event)));
    if let Some(value) = scalar_string(
        event,
        &[semconv::GEN_AI_AGENT_DESCRIPTION, "agent_description"],
    ) {
        attributes.push(KeyValue::new(semconv::GEN_AI_AGENT_DESCRIPTION, value));
    }
    // Internal agent spans may report a model only when the agent is known to
    // use a single configured model. Require the instrumentation source to make
    // that assertion through the canonical key rather than inferring it from a
    // generic `model` label.
    if let Some(value) = semantic_string(event, semconv::GEN_AI_REQUEST_MODEL) {
        attributes.push(KeyValue::new(semconv::GEN_AI_REQUEST_MODEL, value));
    }
}

pub(crate) fn push_explicit_internal_agent_attributes(
    attributes: &mut Vec<KeyValue>,
    event: &EventView<'_>,
) {
    for key in [
        semconv::GEN_AI_AGENT_NAME,
        semconv::GEN_AI_AGENT_DESCRIPTION,
    ] {
        if let Some(value) = semantic_string(event, key) {
            attributes.push(KeyValue::new(key, value));
        }
    }
}

pub(crate) fn push_model_attribute(attributes: &mut Vec<KeyValue>, event: &EventView<'_>) {
    if let Some(model) = request_model(event) {
        attributes.push(KeyValue::new(semconv::GEN_AI_REQUEST_MODEL, model));
    }
}

pub(crate) fn push_embedding_request_attributes(
    attributes: &mut Vec<KeyValue>,
    event: &EventView<'_>,
) {
    push_model_attribute(attributes, event);
    if let Some(value) = scalar_i64(
        event,
        &[semconv::GEN_AI_EMBEDDINGS_DIMENSION_COUNT, "dimensions"],
    )
    .filter(|value| *value > 0)
    {
        attributes.push(KeyValue::new(
            semconv::GEN_AI_EMBEDDINGS_DIMENSION_COUNT,
            value,
        ));
    }
    if let Some(values) = string_values(
        event,
        &[
            semconv::GEN_AI_REQUEST_ENCODING_FORMATS,
            "encoding_formats",
            "encoding_format",
        ],
    ) {
        attributes.push(KeyValue::new(
            semconv::GEN_AI_REQUEST_ENCODING_FORMATS,
            string_array(values),
        ));
    }
}

pub(crate) fn push_llm_request_attributes(attributes: &mut Vec<KeyValue>, event: &EventView<'_>) {
    let Some(request) = event.telemetry_llm_request() else {
        push_model_attribute(attributes, event);
        return;
    };
    let request = request.as_ref();
    if let Some(model) = request
        .model
        .clone()
        .or_else(|| event.model_name().map(ToOwned::to_owned))
    {
        attributes.push(KeyValue::new(semconv::GEN_AI_REQUEST_MODEL, model));
    }
    if let Some(params) = request.params.as_ref() {
        if let Some(value) = params.temperature {
            attributes.push(KeyValue::new(semconv::GEN_AI_REQUEST_TEMPERATURE, value));
        }
        if request.max_output_tokens.is_none()
            && let Some(value) = params.max_tokens.and_then(to_i64)
        {
            attributes.push(KeyValue::new(semconv::GEN_AI_REQUEST_MAX_TOKENS, value));
        }
        if let Some(value) = params.top_p {
            attributes.push(KeyValue::new(semconv::GEN_AI_REQUEST_TOP_P, value));
        }
        if let Some(value) = params.stop.as_ref() {
            attributes.push(KeyValue::new(
                semconv::GEN_AI_REQUEST_STOP_SEQUENCES,
                string_array(value.iter().cloned()),
            ));
        }
    }
    if let Some(value) = request.max_output_tokens.and_then(to_i64) {
        attributes.push(KeyValue::new(semconv::GEN_AI_REQUEST_MAX_TOKENS, value));
    }
    if request.stream == Some(true) {
        attributes.push(KeyValue::new(semconv::GEN_AI_REQUEST_STREAM, true));
    }
    if let Some(value) = request
        .previous_response_id
        .as_deref()
        .filter(|value| !value.trim().is_empty())
    {
        attributes.push(KeyValue::new(
            GEN_AI_REQUEST_PREVIOUS_RESPONSE_ID,
            value.to_string(),
        ));
    }
    if let Some(value) = request_reasoning_level(event, request) {
        attributes.push(KeyValue::new(GEN_AI_REQUEST_REASONING_LEVEL, value));
    }
    if let Some(value) = requested_output_type(event, request.api_specific.as_ref()) {
        attributes.push(KeyValue::new(semconv::GEN_AI_OUTPUT_TYPE, value));
    }
    if let Some(instructions) = request
        .instructions
        .as_ref()
        .and_then(system_instructions_json)
    {
        attributes.push(KeyValue::new(
            semconv::GEN_AI_SYSTEM_INSTRUCTIONS,
            instructions,
        ));
    }
    if let Some(messages) = input_messages_json(&request.messages) {
        attributes.push(KeyValue::new(semconv::GEN_AI_INPUT_MESSAGES, messages));
    }
    push_api_specific_request_attributes(attributes, request.api_specific.as_ref());
}

pub(crate) fn push_api_specific_request_attributes(
    attributes: &mut Vec<KeyValue>,
    api_specific: Option<&ApiSpecificRequest>,
) {
    match api_specific {
        Some(ApiSpecificRequest::AnthropicMessages { top_k, .. }) => {
            if let Some(value) = top_k.and_then(to_i64) {
                attributes.push(KeyValue::new(semconv::GEN_AI_REQUEST_TOP_K, value));
            }
        }
        Some(ApiSpecificRequest::OpenAIChat {
            frequency_penalty,
            n,
            presence_penalty,
            seed,
            ..
        }) => {
            if let Some(value) = frequency_penalty {
                attributes.push(KeyValue::new(
                    semconv::GEN_AI_REQUEST_FREQUENCY_PENALTY,
                    *value,
                ));
            }
            if let Some(value) = n.filter(|value| *value != 1).and_then(to_i64) {
                attributes.push(KeyValue::new(semconv::GEN_AI_REQUEST_CHOICE_COUNT, value));
            }
            if let Some(value) = presence_penalty {
                attributes.push(KeyValue::new(
                    semconv::GEN_AI_REQUEST_PRESENCE_PENALTY,
                    *value,
                ));
            }
            if let Some(value) = seed {
                attributes.push(KeyValue::new(semconv::GEN_AI_REQUEST_SEED, *value));
            }
        }
        _ => {}
    }
}

pub(crate) fn push_llm_response_attributes(attributes: &mut Vec<KeyValue>, event: &EventView<'_>) {
    if let Some(value) = event.time_to_first_chunk() {
        attributes.push(KeyValue::new(
            semconv::GEN_AI_RESPONSE_TIME_TO_FIRST_CHUNK,
            value,
        ));
    }
    let Some(response) = event.normalized_llm_response() else {
        push_manual_usage_attributes(attributes, event);
        return;
    };
    let response = response.as_ref();
    if let Some(value) = response.id.as_ref() {
        attributes.push(KeyValue::new(semconv::GEN_AI_RESPONSE_ID, value.clone()));
    }
    if let Some(value) = response.model.as_ref() {
        attributes.push(KeyValue::new(semconv::GEN_AI_RESPONSE_MODEL, value.clone()));
    }
    if let Some(value) = response.finish_reason.as_ref() {
        attributes.push(KeyValue::new(
            semconv::GEN_AI_RESPONSE_FINISH_REASONS,
            string_array([finish_reason(value).to_string()]),
        ));
    }
    if let Some(messages) = output_messages_json(response, event.output()) {
        attributes.push(KeyValue::new(semconv::GEN_AI_OUTPUT_MESSAGES, messages));
    }
    // Anthropic reports uncached, cache-read, and cache-creation input
    // tokens separately. Other providers such as OpenAI include cache
    // reads in their prompt count, so only combine known Anthropic usage.
    if let Some(input_tokens) = gen_ai_input_tokens(event, response) {
        attributes.push(KeyValue::new(
            semconv::GEN_AI_USAGE_INPUT_TOKENS,
            input_tokens,
        ));
    }
    if let Some(value) = gen_ai_output_tokens(event, response) {
        attributes.push(KeyValue::new(semconv::GEN_AI_USAGE_OUTPUT_TOKENS, value));
    }
    if let Some(usage) = response.usage.as_ref() {
        push_cache_usage_attributes(attributes, usage);
    }
    if let Some(value) = reasoning_output_tokens(event, response) {
        attributes.push(KeyValue::new(
            semconv::GEN_AI_USAGE_REASONING_OUTPUT_TOKENS,
            value,
        ));
    }
}

// A manual lifecycle end, such as a replayed agent-hook turn, can carry usage in
// a response that matches no built-in provider shape. Read it with the shared
// manual scraper, as the ATIF, OpenInference, and full OTel projections do.
fn push_manual_usage_attributes(attributes: &mut Vec<KeyValue>, event: &EventView<'_>) {
    let Some(usage) = manual::usage_from_manual_llm_output(event.output()) else {
        return;
    };
    let provider = provider_name(event);
    if let Some(value) =
        super::input_tokens_including_cache(provider.as_deref(), None, &usage).and_then(to_i64)
    {
        attributes.push(KeyValue::new(semconv::GEN_AI_USAGE_INPUT_TOKENS, value));
    }
    if let Some(value) = usage.completion_tokens.and_then(to_i64) {
        attributes.push(KeyValue::new(semconv::GEN_AI_USAGE_OUTPUT_TOKENS, value));
    }
    push_cache_usage_attributes(attributes, &usage);
}

fn push_cache_usage_attributes(attributes: &mut Vec<KeyValue>, usage: &Usage) {
    if let Some(value) = usage.cache_read_tokens.and_then(to_i64) {
        attributes.push(KeyValue::new(
            semconv::GEN_AI_USAGE_CACHE_READ_INPUT_TOKENS,
            value,
        ));
    }
    if let Some(value) = usage.cache_write_total().and_then(to_i64) {
        attributes.push(KeyValue::new(GEN_AI_USAGE_CACHE_WRITE_INPUT_TOKENS, value));
    }
}

pub(crate) fn request_reasoning_level(
    event: &EventView<'_>,
    request: &nemo_relay_types::codec::request::AnnotatedLlmRequest,
) -> Option<String> {
    semantic_string(event, GEN_AI_REQUEST_REASONING_LEVEL).or_else(|| {
        match request.api_specific.as_ref() {
            Some(ApiSpecificRequest::OpenAIChat {
                reasoning_effort, ..
            }) => reasoning_effort
                .as_deref()
                .filter(|value| !value.trim().is_empty())
                .map(ToOwned::to_owned),
            _ => request
                .reasoning
                .as_ref()
                .and_then(Json::as_object)
                .and_then(|reasoning| reasoning.get("effort"))
                .and_then(Json::as_str)
                .filter(|value| !value.trim().is_empty())
                .map(ToOwned::to_owned),
        }
    })
}

pub(crate) fn requested_output_type(
    event: &EventView<'_>,
    api_specific: Option<&ApiSpecificRequest>,
) -> Option<String> {
    semantic_string(event, semconv::GEN_AI_OUTPUT_TYPE).or_else(|| match api_specific {
        Some(ApiSpecificRequest::OpenAIChat {
            modalities,
            response_format,
            ..
        }) => response_format
            .as_ref()
            .and_then(json_output_type)
            .or_else(|| openai_chat_output_type(modalities.as_deref())),
        Some(ApiSpecificRequest::OpenAIResponses { text, .. }) => text
            .as_ref()
            .and_then(Json::as_object)
            .and_then(|text| text.get("format"))
            .and_then(json_output_type),
        _ => None,
    })
}

pub(crate) fn json_output_type(format: &Json) -> Option<String> {
    matches!(
        format.as_object()?.get("type")?.as_str()?,
        "json_object" | "json_schema"
    )
    .then(|| "json".to_string())
}

pub(crate) fn openai_chat_output_type(modalities: Option<&[String]>) -> Option<String> {
    match modalities? {
        [modality] if modality == "audio" => Some("speech".to_string()),
        [modality] if modality == "text" => Some("text".to_string()),
        _ => None,
    }
}

pub(crate) fn canonical_reasoning_output_tokens(event: &EventView<'_>) -> Option<i64> {
    scalar_i64(event, &[semconv::GEN_AI_USAGE_REASONING_OUTPUT_TOKENS]).filter(|value| *value >= 0)
}

pub(crate) fn reasoning_output_tokens(
    event: &EventView<'_>,
    response: &AnnotatedLlmResponse,
) -> Option<i64> {
    canonical_reasoning_output_tokens(event).or_else(|| match response.api_specific.as_ref() {
        Some(ApiSpecificResponse::OpenAIResponses {
            output_tokens_details: Some(details),
            ..
        }) => details
            .get("reasoning_tokens")
            .and_then(Json::as_u64)
            .and_then(to_i64),
        Some(ApiSpecificResponse::GeminiGenerateContent {
            thoughts_tokens, ..
        }) => thoughts_tokens.and_then(to_i64),
        _ => None,
    })
}

// Gemini reports thinking tokens outside candidatesTokenCount, while GenAI
// output tokens include reasoning. Other providers' completion counts already
// include reasoning, so only Gemini adds the reported reasoning count.
pub(crate) fn gen_ai_output_tokens(
    event: &EventView<'_>,
    response: &AnnotatedLlmResponse,
) -> Option<i64> {
    let completion_tokens = response
        .usage
        .as_ref()
        .and_then(|usage| usage.completion_tokens);
    let thoughts_tokens = match response.api_specific.as_ref() {
        Some(ApiSpecificResponse::GeminiGenerateContent {
            thoughts_tokens, ..
        }) => canonical_reasoning_output_tokens(event)
            .and_then(|value| u64::try_from(value).ok())
            .or(*thoughts_tokens),
        _ => None,
    };
    match (completion_tokens, thoughts_tokens) {
        (Some(completion), Some(thoughts)) => completion.checked_add(thoughts),
        (completion, thoughts) => completion.or(thoughts),
    }
    .and_then(to_i64)
}

pub(crate) fn gen_ai_input_tokens(
    event: &EventView<'_>,
    response: &AnnotatedLlmResponse,
) -> Option<i64> {
    let usage = response.usage.as_ref()?;
    let provider = provider_name(event);
    super::input_tokens_including_cache(provider.as_deref(), Some(response), usage).and_then(to_i64)
}

pub(crate) fn input_messages_json(messages: &[Message]) -> Option<String> {
    if messages.is_empty() {
        return None;
    }
    let messages = messages.iter().map(input_message).collect::<Vec<_>>();
    serde_json::to_string(&messages).ok()
}

pub(crate) fn system_instructions_json(instructions: &MessageContent) -> Option<String> {
    let parts = content_parts(instructions);
    if parts.is_empty() {
        return None;
    }
    serde_json::to_string(&parts).ok()
}

pub(crate) fn input_message(message: &Message) -> Json {
    let (role, name, mut parts) = match message {
        Message::System { content, name } => ("system", name.as_ref(), content_parts(content)),
        Message::Developer { content, name } => {
            ("developer", name.as_ref(), content_parts(content))
        }
        Message::User { content, name } => (
            if is_tool_result_message(content) {
                "tool"
            } else {
                "user"
            },
            name.as_ref(),
            content_parts(content),
        ),
        Message::Assistant {
            content,
            tool_calls,
            name,
        } => {
            let mut parts = content.as_ref().map_or_else(Vec::new, content_parts);
            if let Some(tool_calls) = tool_calls {
                parts.extend(tool_calls.iter().map(|call| {
                    let arguments = serde_json::from_str(&call.function.arguments)
                        .unwrap_or_else(|_| Json::String(call.function.arguments.clone()));
                    serde_json::json!({
                        "type": "tool_call",
                        "id": call.id,
                        "name": call.function.name,
                        "arguments": arguments,
                    })
                }));
            }
            ("assistant", name.as_ref(), parts)
        }
        Message::Tool {
            content,
            tool_call_id,
        } => (
            "tool",
            None,
            vec![serde_json::json!({
                "type": "tool_call_response",
                "id": tool_call_id,
                "response": message_content_value(content),
            })],
        ),
        Message::Function { content, name } => (
            "tool",
            Some(name),
            vec![serde_json::json!({
                "type": "tool_call_response",
                "response": content,
            })],
        ),
        Message::ToolCallItem {
            call_id,
            name,
            arguments,
            ..
        } => (
            "assistant",
            None,
            vec![serde_json::json!({
                "type": "tool_call",
                "id": call_id,
                "name": name,
                "arguments": arguments,
            })],
        ),
        Message::ToolResultItem {
            call_id, output, ..
        } => (
            "tool",
            None,
            vec![serde_json::json!({
                "type": "tool_call_response",
                "id": call_id,
                "response": output,
            })],
        ),
        Message::ProviderNative { kind, value, .. } => (
            value
                .get("role")
                .and_then(Json::as_str)
                .unwrap_or("provider_native"),
            None,
            vec![generic_part(kind, value)],
        ),
    };
    let mut object = Map::from_iter([
        ("role".to_string(), Json::String(role.to_string())),
        ("parts".to_string(), Json::Array(std::mem::take(&mut parts))),
    ]);
    if let Some(name) = name {
        object.insert("name".to_string(), Json::String(name.clone()));
    }
    Json::Object(object)
}

pub(crate) fn is_tool_result_message(content: &MessageContent) -> bool {
    matches!(
        content,
        MessageContent::Parts(parts)
            if !parts.is_empty()
                && parts
                    .iter()
                    .all(|part| matches!(part, ContentPart::ToolResult { .. }))
    )
}

pub(crate) fn output_messages_json(
    response: &AnnotatedLlmResponse,
    raw_output: Option<&Json>,
) -> Option<String> {
    let parts = output_parts(response, raw_output);
    if parts.is_empty() {
        return None;
    }
    let object = Map::from_iter([
        ("role".to_string(), Json::String("assistant".to_string())),
        ("parts".to_string(), Json::Array(parts)),
        (
            "finish_reason".to_string(),
            Json::String(
                response
                    .finish_reason
                    .as_ref()
                    .map_or("unknown", finish_reason)
                    .to_string(),
            ),
        ),
    ]);
    serde_json::to_string(&[Json::Object(object)]).ok()
}

fn output_parts(response: &AnnotatedLlmResponse, raw_output: Option<&Json>) -> Vec<Json> {
    match response.api_specific.as_ref() {
        Some(ApiSpecificResponse::AnthropicMessages {
            content_blocks: Some(blocks),
            ..
        }) => {
            let parts = blocks.iter().filter_map(anthropic_output_part).collect();
            merge_normalized_output_parts(parts, response)
        }
        Some(ApiSpecificResponse::OpenAIResponses {
            output_items: Some(items),
            ..
        }) => {
            let parts = items
                .iter()
                .flat_map(openai_responses_output_parts)
                .collect();
            merge_normalized_output_parts(parts, response)
        }
        _ => normalized_output_parts(response, raw_output),
    }
}

fn merge_normalized_output_parts(
    ordered_parts: Vec<Json>,
    response: &AnnotatedLlmResponse,
) -> Vec<Json> {
    let mut normalized_text = normalized_text_parts_for_order(&ordered_parts, response).into_iter();
    let mut normalized_tool_calls: Vec<Json> = normalized_tool_call_parts(response).collect();
    let mut merged = Vec::with_capacity(
        ordered_parts.len() + normalized_text.len() + normalized_tool_calls.len(),
    );

    for part in ordered_parts {
        match part.get("type").and_then(Json::as_str) {
            Some("text") => merged.extend(normalized_text.next()),
            Some("tool_call") => {
                let id = part.get("id").and_then(Json::as_str);
                if let Some(index) = normalized_tool_calls
                    .iter()
                    .position(|call| call.get("id").and_then(Json::as_str) == id)
                {
                    merged.push(normalized_tool_calls.remove(index));
                }
            }
            _ => merged.push(part),
        }
    }
    merged.extend(normalized_text);
    merged.extend(normalized_tool_calls);
    merged
}

fn normalized_text_parts_for_order(
    ordered_parts: &[Json],
    response: &AnnotatedLlmResponse,
) -> Vec<Json> {
    let Some(message) = response.message.as_ref() else {
        return Vec::new();
    };
    let MessageContent::Text(normalized_text) = message else {
        return content_parts(message);
    };
    let native_text: Vec<&str> = ordered_parts
        .iter()
        .filter(|part| part.get("type").and_then(Json::as_str) == Some("text"))
        .filter_map(|part| part.get("content").and_then(Json::as_str))
        .collect();
    // Codecs join text blocks with "\n", so boundaries are known only when the
    // normalized text is exactly that join; otherwise keep it as one part.
    if native_text.len() < 2 || native_text.join("\n") != *normalized_text {
        return content_parts(message);
    }

    let mut offset = 0;
    native_text
        .iter()
        .map(|native| {
            let part = text_part(&normalized_text[offset..offset + native.len()]);
            offset += native.len() + 1;
            part
        })
        .collect()
}

fn normalized_output_parts(
    response: &AnnotatedLlmResponse,
    raw_output: Option<&Json>,
) -> Vec<Json> {
    let mut parts = Vec::new();
    if matches!(
        response.api_specific.as_ref(),
        Some(ApiSpecificResponse::OpenAIChat { .. })
    ) {
        parts.extend(
            raw_output
                .and_then(|output| output.pointer("/choices/0/message"))
                .and_then(|message| {
                    non_empty_str(message.get("reasoning_content"))
                        .or_else(|| non_empty_str(message.get("reasoning")))
                })
                .map(reasoning_part),
        );
    }
    if let Some(message) = response.message.as_ref() {
        parts.extend(content_parts(message));
    }
    parts.extend(normalized_tool_call_parts(response));
    parts
}

fn normalized_tool_call_parts(response: &AnnotatedLlmResponse) -> impl Iterator<Item = Json> + '_ {
    response.tool_calls.iter().flatten().map(|call| {
        serde_json::json!({
            "type": "tool_call",
            "id": call.id,
            "name": call.name,
            "arguments": call.arguments,
        })
    })
}

fn anthropic_output_part(block: &Json) -> Option<Json> {
    match block.get("type").and_then(Json::as_str)? {
        "thinking" => non_empty_str(block.get("thinking")).map(reasoning_part),
        "text" => block.get("text").and_then(Json::as_str).map(text_part),
        "tool_use" => Some(serde_json::json!({
            "type": "tool_call",
            "id": block.get("id")?.as_str()?,
            "name": block.get("name")?.as_str()?,
            "arguments": block.get("input")?,
        })),
        _ => None,
    }
}

fn openai_responses_output_parts(item: &Json) -> Vec<Json> {
    match item.get("type").and_then(Json::as_str) {
        Some("reasoning") => openai_responses_reasoning_text(item)
            .map(|content| vec![reasoning_part(&content)])
            .unwrap_or_default(),
        Some("message") => item
            .get("content")
            .and_then(Json::as_array)
            .into_iter()
            .flatten()
            .filter_map(openai_responses_text_part)
            .collect(),
        Some("output_text") => openai_responses_text_part(item).into_iter().collect(),
        Some("function_call") => vec![serde_json::json!({
            "type": "tool_call",
            "id": item.get("call_id").and_then(Json::as_str).unwrap_or(""),
            "name": item.get("name").and_then(Json::as_str).unwrap_or(""),
            "arguments": item
                .get("arguments")
                .and_then(Json::as_str)
                .map(parse_tool_arguments)
                .unwrap_or_else(|| Json::Object(Map::new())),
        })],
        Some("custom_tool_call") => custom_tool_call_part(item).into_iter().collect(),
        _ => Vec::new(),
    }
}

fn openai_responses_text_part(block: &Json) -> Option<Json> {
    (block.get("type").and_then(Json::as_str) == Some("output_text"))
        .then(|| block.get("text").and_then(Json::as_str))
        .flatten()
        .map(text_part)
}

fn custom_tool_call_part(item: &Json) -> Option<Json> {
    let id = item
        .get("call_id")?
        .as_str()
        .filter(|id| !id.trim().is_empty())?;
    let name = item
        .get("name")?
        .as_str()
        .filter(|name| !name.trim().is_empty())?;
    Some(serde_json::json!({
        "type": "tool_call",
        "id": id,
        "name": name,
        "arguments": item.get("input")?.as_str()?,
    }))
}

fn parse_tool_arguments(arguments: &str) -> Json {
    serde_json::from_str(arguments).unwrap_or_else(|_| Json::String(arguments.to_string()))
}

fn reasoning_part(content: &str) -> Json {
    serde_json::json!({"type": "reasoning", "content": content})
}

/// Prefers the full `content` reasoning text and falls back to the `summary`.
fn openai_responses_reasoning_text(item: &Json) -> Option<String> {
    ["content", "summary"].into_iter().find_map(|field| {
        let texts: Vec<&str> = item
            .get(field)?
            .as_array()?
            .iter()
            .filter_map(|entry| non_empty_str(entry.get("text")))
            .collect();
        (!texts.is_empty()).then(|| texts.join("\n\n"))
    })
}

fn non_empty_str(value: Option<&Json>) -> Option<&str> {
    value
        .and_then(Json::as_str)
        .filter(|value| !value.is_empty())
}

pub(crate) fn content_parts(content: &MessageContent) -> Vec<Json> {
    match content {
        MessageContent::Text(content) => vec![text_part(content)],
        MessageContent::Parts(parts) => parts.iter().map(content_part).collect(),
    }
}

pub(crate) fn content_part(part: &ContentPart) -> Json {
    match part {
        ContentPart::Text { text, .. } => text_part(text),
        ContentPart::Refusal { refusal, .. } => text_part(refusal),
        ContentPart::ToolUse {
            id, name, input, ..
        } => serde_json::json!({
            "type": "tool_call",
            "id": id,
            "name": name,
            "arguments": input,
        }),
        ContentPart::ToolResult {
            tool_use_id,
            content,
            ..
        } => serde_json::json!({
            "type": "tool_call_response",
            "id": tool_use_id,
            "response": content,
        }),
        ContentPart::ProviderNative { kind, value, .. } => generic_part(kind, value),
        ContentPart::ImageUrl { .. } => serialized_part("image_url", part),
        ContentPart::Image { .. } => serialized_part("image", part),
        ContentPart::Audio { .. } => serialized_part("audio", part),
        ContentPart::File { .. } => serialized_part("file", part),
    }
}

pub(crate) fn serialized_part(kind: &str, part: &ContentPart) -> Json {
    generic_part(kind, &serde_json::to_value(part).unwrap_or(Json::Null))
}

pub(crate) fn text_part(content: &str) -> Json {
    serde_json::json!({"type": "text", "content": content})
}

pub(crate) fn generic_part(kind: &str, value: &Json) -> Json {
    let mut object = value
        .as_object()
        .cloned()
        .unwrap_or_else(|| Map::from_iter([("content".to_string(), value.clone())]));
    object.insert("type".to_string(), Json::String(kind.to_string()));
    Json::Object(object)
}

pub(crate) fn message_content_value(content: &MessageContent) -> Json {
    match content {
        MessageContent::Text(text) => Json::String(text.clone()),
        MessageContent::Parts(parts) => serde_json::to_value(parts).unwrap_or(Json::Null),
    }
}

pub(crate) fn push_tool_attributes(attributes: &mut Vec<KeyValue>, event: &EventView<'_>) {
    attributes.push(KeyValue::new(semconv::GEN_AI_TOOL_NAME, tool_name(event)));
    push_tool_metadata(attributes, event);
}

pub(crate) fn push_tool_metadata(attributes: &mut Vec<KeyValue>, event: &EventView<'_>) {
    if let Some(value) = tool_metadata_string(event, &[semconv::GEN_AI_TOOL_TYPE, "tool_type"]) {
        attributes.push(KeyValue::new(semconv::GEN_AI_TOOL_TYPE, value));
    }
    if let Some(value) = event
        .tool_call_id()
        .filter(|value| !value.trim().is_empty())
        .map(ToOwned::to_owned)
        .or_else(|| tool_metadata_string(event, &[semconv::GEN_AI_TOOL_CALL_ID, "tool_call_id"]))
    {
        attributes.push(KeyValue::new(semconv::GEN_AI_TOOL_CALL_ID, value));
    }
    if let Some(value) = tool_metadata_string(
        event,
        &[
            semconv::GEN_AI_TOOL_DESCRIPTION,
            "tool_description",
            "description",
        ],
    ) {
        attributes.push(KeyValue::new(semconv::GEN_AI_TOOL_DESCRIPTION, value));
    }
    if let Some(value) = tool_metadata_string(event, &[semconv::GEN_AI_AGENT_NAME, "agent_name"]) {
        attributes.push(KeyValue::new(semconv::GEN_AI_AGENT_NAME, value));
    }
}

// Tool data is arbitrary user content: a payload's `description`, `tool_type`,
// or even a dotted semantic key must not masquerade as instrumentation metadata.
pub(crate) fn tool_metadata_string(event: &EventView<'_>, keys: &[&str]) -> Option<String> {
    tool_metadata_with_origin(event, keys).map(|(value, _)| value)
}

// Explicit aliases and typed profile metadata outrank inferred canonical keys.
pub(crate) fn tool_metadata_with_origin(
    event: &EventView<'_>,
    keys: &[&str],
) -> Option<(String, bool)> {
    let mut fallback = None;
    for key in keys {
        let profile = event
            .category_profile()
            .and_then(|profile| profile.extra.get(*key));
        let metadata = event.metadata().and_then(|metadata| metadata.get(*key));
        let inferred = event
            .metadata()
            .and_then(|metadata| metadata.get("nemo_relay.tool.execution.defaults"))
            .and_then(|defaults| defaults.get(*key));
        for (value, is_inferred) in [
            (profile, false),
            (metadata, metadata.is_some() && metadata == inferred),
        ] {
            let Some(value) = value
                .and_then(Json::as_str)
                .filter(|value| !value.trim().is_empty())
            else {
                continue;
            };
            if !is_inferred {
                return Some((value.to_string(), false));
            }
            fallback.get_or_insert_with(|| (value.to_string(), true));
        }
    }
    fallback
}

pub(crate) fn inferred_tool_attribute_keys(
    event: &EventView<'_>,
) -> std::collections::HashSet<String> {
    [
        (
            semconv::GEN_AI_TOOL_TYPE,
            [semconv::GEN_AI_TOOL_TYPE, "tool_type"],
        ),
        (
            semconv::GEN_AI_AGENT_NAME,
            [semconv::GEN_AI_AGENT_NAME, "agent_name"],
        ),
    ]
    .into_iter()
    .filter_map(|(key, aliases)| {
        tool_metadata_with_origin(event, &aliases)
            .and_then(|(_, inferred)| inferred.then(|| key.to_string()))
    })
    .collect()
}

pub(crate) fn push_tool_content(
    attributes: &mut Vec<KeyValue>,
    key: &'static str,
    value: Option<&Json>,
) {
    let Some(value) = value else { return };
    let parsed = value
        .as_str()
        .and_then(|text| serde_json::from_str::<Json>(text).ok());
    let value = parsed.as_ref().unwrap_or(value);
    // Span attributes cannot carry structured JSON directly, so preserve every
    // non-null sanitized payload as canonical JSON text without inventing a
    // wrapper that changes the tool's arguments or result.
    if !value.is_null() {
        attributes.push(KeyValue::new(key, value.to_string()));
    }
}

pub(crate) fn push_tool_definitions(attributes: &mut Vec<KeyValue>, event: &EventView<'_>) {
    let Some(request) = event.normalized_llm_request() else {
        return;
    };
    let Some(tools) = request.as_ref().tools.as_ref() else {
        return;
    };
    let definitions: Vec<Json> = tools
        .iter()
        .flat_map(tool_definition_identities)
        .map(|(tool_type, name)| serde_json::json!({"type": tool_type, "name": name}))
        .collect();
    // Only required schema properties; provider wrappers and optional schemas
    // can be large and need not accompany every inference.
    if !definitions.is_empty() {
        attributes.push(KeyValue::new(
            semconv::GEN_AI_TOOL_DEFINITIONS,
            Json::Array(definitions).to_string(),
        ));
    }
}

pub(crate) fn push_retrieval_attributes(attributes: &mut Vec<KeyValue>, event: &EventView<'_>) {
    if let Some(value) = data_source_id(event) {
        attributes.push(KeyValue::new(semconv::GEN_AI_DATA_SOURCE_ID, value));
    }
    push_model_attribute(attributes, event);
    if let Some(value) = scalar_i64(event, &[GEN_AI_RETRIEVAL_TOP_K, "top_k"]) {
        attributes.push(KeyValue::new(GEN_AI_RETRIEVAL_TOP_K, value));
    }
}

pub(crate) fn finish_reason(reason: &FinishReason) -> &str {
    match reason {
        FinishReason::Complete => "stop",
        FinishReason::Length => "length",
        FinishReason::ToolUse => "tool_call",
        FinishReason::ContentFilter => "content_filter",
        FinishReason::Unknown(value) => value,
    }
}

pub(crate) fn request_model(event: &EventView<'_>) -> Option<String> {
    event
        .normalized_llm_request()
        .and_then(|request| request.as_ref().model.clone())
        .or_else(|| event.model_name().map(ToOwned::to_owned))
        .or_else(|| {
            scalar_string(
                event,
                &[semconv::GEN_AI_REQUEST_MODEL, "model", "model_name"],
            )
        })
}

pub(crate) fn provider_name(event: &EventView<'_>) -> Option<String> {
    scalar_string(
        event,
        &[semconv::GEN_AI_PROVIDER_NAME, "provider_name", "provider"],
    )
    .or_else(|| provider_from_event_name(event))
    .or_else(|| provider_from_normalized_request(event).map(str::to_string))
}

pub(crate) fn provider_from_event_name(event: &EventView<'_>) -> Option<String> {
    let name = event.name().to_ascii_lowercase();
    [
        ("azure_ai_inference", "azure.ai.inference"),
        ("azure ai inference", "azure.ai.inference"),
        ("azure_openai", "azure.ai.openai"),
        ("azure openai", "azure.ai.openai"),
        ("azure_ai", "azure.ai.inference"),
        ("azure", "azure.ai.openai"),
        ("anthropic", "anthropic"),
        ("claude", "anthropic"),
        ("bedrock", "aws.bedrock"),
        ("cohere", "cohere"),
        ("deepseek", "deepseek"),
        ("gemini", "gcp.gemini"),
        ("vertex", "gcp.vertex_ai"),
        ("groq", "groq"),
        ("mistral", "mistral_ai"),
        ("openai", "openai"),
        ("gpt", "openai"),
        ("perplexity", "perplexity"),
    ]
    .into_iter()
    .find_map(|(needle, provider)| name.contains(needle).then(|| provider.to_string()))
}

pub(crate) fn provider_from_normalized_request(event: &EventView<'_>) -> Option<&'static str> {
    let request = event.normalized_llm_request()?;
    match request.as_ref().api_specific.as_ref()? {
        ApiSpecificRequest::AnthropicMessages { .. } => Some("anthropic"),
        ApiSpecificRequest::OpenAIChat { .. } | ApiSpecificRequest::OpenAIResponses { .. } => {
            Some("openai")
        }
        // Not an OTel well-known value yet; follows the dotted cloud-provider
        // convention (`aws.bedrock`, `gcp.gemini`).
        ApiSpecificRequest::OCIGenAI { .. } => Some("oci.genai"),
        ApiSpecificRequest::Custom { .. } => None,
    }
}

pub(crate) fn agent_name(event: &EventView<'_>) -> String {
    scalar_string(event, &[semconv::GEN_AI_AGENT_NAME]).unwrap_or_else(|| event.name().to_string())
}

#[doc(hidden)]
pub fn tool_name(event: &EventView<'_>) -> String {
    tool_metadata_string(event, &[semconv::GEN_AI_TOOL_NAME])
        .unwrap_or_else(|| event.name().to_string())
}

pub(crate) fn data_source_id(event: &EventView<'_>) -> Option<String> {
    scalar_string(
        event,
        &[
            semconv::GEN_AI_DATA_SOURCE_ID,
            "data_source_id",
            "index_name",
            "collection_name",
        ],
    )
}

pub(crate) fn push_error_attributes(attributes: &mut Vec<KeyValue>, event: &EventView<'_>) {
    let is_error = event
        .metadata()
        .and_then(Value::as_object)
        .and_then(|metadata| metadata.get("otel.status_code"))
        .and_then(Value::as_str)
        .is_some_and(|status| status.eq_ignore_ascii_case("ERROR"));
    if !is_error {
        return;
    }
    let error_type = scalar_string(event, &[semconv::ERROR_TYPE, "error_type"])
        .unwrap_or_else(|| "_OTHER".to_string());
    attributes.push(KeyValue::new(semconv::ERROR_TYPE, error_type));
}

pub(crate) fn scalar_string(event: &EventView<'_>, keys: &[&str]) -> Option<String> {
    find_scalar(event, keys, |value| {
        value
            .as_str()
            .map(str::to_string)
            .or_else(|| (value.is_number() || value.is_boolean()).then(|| value.to_string()))
    })
}

pub(crate) fn scalar_i64(event: &EventView<'_>, keys: &[&str]) -> Option<i64> {
    find_scalar(event, keys, |value| {
        value.as_i64().or_else(|| value.as_u64().and_then(to_i64))
    })
}

pub(crate) fn semantic_string(event: &EventView<'_>, key: &str) -> Option<String> {
    find_scalar(event, &[key], |value| {
        value
            .as_str()
            .filter(|value| !value.trim().is_empty())
            .map(ToOwned::to_owned)
    })
}

pub(crate) fn string_values(event: &EventView<'_>, keys: &[&str]) -> Option<Vec<String>> {
    find_scalar(event, keys, |value| match value {
        Json::String(value) if !value.trim().is_empty() => Some(vec![value.clone()]),
        Json::Array(values) => {
            let values = values
                .iter()
                .map(Json::as_str)
                .collect::<Option<Vec<_>>>()?
                .into_iter()
                .filter(|value| !value.trim().is_empty())
                .map(ToOwned::to_owned)
                .collect::<Vec<_>>();
            (!values.is_empty()).then_some(values)
        }
        _ => None,
    })
}

pub(crate) fn find_scalar<T>(
    event: &EventView<'_>,
    keys: &[&str],
    convert: impl Fn(&Json) -> Option<T>,
) -> Option<T> {
    let profile_value = event.category_profile().and_then(|profile| {
        keys.iter()
            .find_map(|key| profile.extra.get(*key).and_then(&convert))
    });
    profile_value.or_else(|| {
        event_objects(event).into_iter().find_map(|object| {
            keys.iter()
                .find_map(|key| object_value(object, key).and_then(&convert))
        })
    })
}

pub(crate) fn object_value<'a>(object: &'a Map<String, Json>, key: &str) -> Option<&'a Json> {
    object.get(key).or_else(|| {
        ["usage", "request", "response"]
            .into_iter()
            .filter_map(|container| object.get(container).and_then(Value::as_object))
            .find_map(|nested| nested.get(key))
    })
}

pub(crate) fn event_objects<'a>(event: &EventView<'a>) -> Vec<&'a Map<String, Json>> {
    let event = event.as_event();
    let mut objects = Vec::new();
    if let Some(value) = event.metadata().and_then(Value::as_object) {
        objects.push(value);
    }
    if let Some(value) = event.data().and_then(Value::as_object) {
        objects.push(value);
    }
    objects
}

pub(crate) fn string_array(values: impl IntoIterator<Item = String>) -> opentelemetry::Value {
    opentelemetry::Value::Array(opentelemetry::Array::String(
        values.into_iter().map(Into::into).collect(),
    ))
}

pub(crate) fn to_i64(value: u64) -> Option<i64> {
    i64::try_from(value).ok()
}
