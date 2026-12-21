// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Normalized LLM response types produced by response codecs.
//!
//! This module defines [`AnnotatedLlmResponse`](crate::codec::response::AnnotatedLlmResponse) and its supporting types
//! for structured, API-agnostic access to LLM response data.

use serde::{Deserialize, Deserializer, Serialize, Serializer};
use serde_json::Map;

use crate::Json;

use super::optimization::LlmOptimizationSummary;
use super::request::MessageContent;

// ---------------------------------------------------------------------------
// AnnotatedLlmResponse type hierarchy
// ---------------------------------------------------------------------------

/// One provider-disclosed reasoning part, in response order.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", content = "text", rename_all = "snake_case")]
pub enum ReasoningPart {
    /// Explicit reasoning text returned by the provider.
    Text(String),
    /// A provider-supplied summary of reasoning.
    Summary(String),
}

/// Structured view of an LLM response, produced by a response codec from
/// raw JSON API output.
///
/// The `extra` field captures any top-level keys not modeled by the known
/// fields, ensuring lossless round-trip through serde.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct AnnotatedLlmResponse {
    /// Response ID from the API (e.g., "chatcmpl-abc123", "resp_abc123", "msg_abc123").
    #[serde(skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,

    /// The model that actually served the request (may differ from requested model).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,

    /// The assistant's response content, reusing [`MessageContent`] from request types.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub message: Option<MessageContent>,

    /// Ordered disclosed reasoning and summaries. The separate wire name
    /// preserves historical provider extras named `reasoning`.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub reasoning_parts: Vec<ReasoningPart>,

    /// Tool calls requested by the model, normalized across APIs.
    ///
    /// Uses [`ResponseToolCall`] (arguments as [`Json`]) NOT the request-side
    /// `ToolCall` (arguments as `String`).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tool_calls: Option<Vec<ResponseToolCall>>,

    /// Why generation stopped, normalized across APIs.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<FinishReason>,

    /// Token usage statistics.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,

    /// Plugin-neutral optimization accounting computed by Relay at LLM close.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub optimization_summary: Option<LlmOptimizationSummary>,

    /// API-specific response data that cannot be normalized across providers.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub api_specific: Option<ApiSpecificResponse>,

    /// Catch-all for unmodeled top-level fields, ensuring lossless round-trip.
    #[serde(flatten)]
    pub extra: serde_json::Map<String, Json>,
}

// ---------------------------------------------------------------------------
// Usage
// ---------------------------------------------------------------------------

/// Token usage statistics from an LLM API response.
///
/// All fields are `Option<u64>` because not every provider supplies every
/// field. For example, cache token counts are only available from providers
/// that support prompt caching.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct Usage {
    /// Tokens consumed by the prompt/input.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prompt_tokens: Option<u64>,
    /// Tokens generated in the completion/output.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub completion_tokens: Option<u64>,
    /// Total tokens (prompt + completion).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total_tokens: Option<u64>,
    /// Tokens served from prompt cache (read).
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_read_tokens: Option<u64>,
    /// Tokens written to prompt cache, one entry per cache duration.
    ///
    /// Use [`Usage::cache_write_total`] for the combined count.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_write_tokens: Option<Vec<CacheWriteTokenCounts>>,
    /// Input tokens that were neither served from nor written to a provider
    /// prompt cache.
    ///
    /// This is present only when the provider's usage contract makes the
    /// split authoritative; its absence must not be interpreted as zero.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub uncached_input_tokens: Option<u64>,
    /// Optional cost reported by provider data or estimated from Relay model pricing.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cost: Option<CostEstimate>,
}

/// Prompt-cache write tokens retained for one cache duration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct CacheWriteTokenCounts {
    /// Tokens written to the cache for this duration.
    pub count: u64,
    /// Cache duration in seconds, or `None` when the provider does not say.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration: Option<u64>,
}

/// One-hour prompt-cache duration, in seconds.
pub const CACHE_WRITE_ONE_HOUR_SECONDS: u64 = 3_600;

impl CacheWriteTokenCounts {
    /// Build entries from a cache-write total and its one-hour subset, the
    /// shape Anthropic reports.
    ///
    /// The rest of the total gets `rest_duration`, and a one-hour count above
    /// the total is capped to it. Returns `None` without a total.
    #[must_use]
    pub fn from_total_and_one_hour(
        total: Option<u64>,
        one_hour: Option<u64>,
        rest_duration: Option<u64>,
    ) -> Option<Vec<Self>> {
        // Without a total there is nothing to split. The total is authoritative,
        // so a one-hour subset above it is capped.
        let total = total?;
        let one_hour = one_hour
            .map(|count| count.min(total))
            .filter(|count| *count > 0);
        let mut writes = Vec::new();
        let rest = total.saturating_sub(one_hour.unwrap_or(0));
        if rest > 0 || one_hour.is_none() {
            writes.push(Self {
                count: rest,
                duration: rest_duration,
            });
        }
        if let Some(count) = one_hour {
            writes.push(Self {
                count,
                duration: Some(CACHE_WRITE_ONE_HOUR_SECONDS),
            });
        }
        Some(writes)
    }
}

impl Usage {
    /// Total prompt-cache write tokens across every cache duration.
    #[must_use]
    pub fn cache_write_total(&self) -> Option<u64> {
        self.cache_write_tokens.as_ref().map(|writes| {
            writes
                .iter()
                .fold(0_u64, |total, write| total.saturating_add(write.count))
        })
    }
}

/// Source of a normalized cost value.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CostSource {
    /// Cost was estimated by applying Relay's model pricing table to usage.
    ModelPricing,
    /// Cost was reported directly by a provider or framework payload.
    ProviderReported,
}

/// Normalized LLM response cost.
///
/// Provider-reported cost is preserved as-is. Model-pricing estimates include
/// source and as-of metadata so downstream systems can audit stale pricing
/// tables without losing a usable estimate.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CostEstimate {
    /// Total cost in `currency`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub total: Option<f64>,
    /// ISO 4217 currency code for the cost fields.
    #[serde(default = "default_cost_currency")]
    pub currency: String,
    /// Uncached prompt/input token cost in `currency`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub input: Option<f64>,
    /// Completion/output token cost in `currency`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<f64>,
    /// Prompt cache read cost in `currency`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_read: Option<f64>,
    /// Prompt cache write cost in `currency`.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub cache_write: Option<f64>,
    /// Origin of this cost value.
    pub source: CostSource,
    /// Provider associated with the cost or pricing estimate, if known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pricing_provider: Option<String>,
    /// Model ID associated with the cost or pricing estimate, if known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pricing_model: Option<String>,
    /// Date the pricing value was last verified, if known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pricing_as_of: Option<String>,
    /// Source URL or label for the pricing value, if known.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub pricing_source: Option<String>,
}

impl CostEstimate {
    /// Returns the explicit total, or for provider-reported costs only, the sum of component
    /// costs when no total was supplied.
    #[must_use]
    pub fn total_or_component_sum(&self) -> Option<f64> {
        self.total.or_else(|| {
            if self.source != CostSource::ProviderReported {
                return None;
            }
            let (has_component, total) =
                [self.input, self.output, self.cache_read, self.cache_write]
                    .into_iter()
                    .flatten()
                    .fold((false, 0.0), |(_, total), value| (true, total + value));
            has_component.then_some(total)
        })
    }

    /// Returns the total only when it is denominated in the requested currency.
    #[must_use]
    pub fn total_for_currency(&self, currency: &str) -> Option<f64> {
        self.currency
            .eq_ignore_ascii_case(currency)
            .then_some(self.total)
            .flatten()
    }

    /// Returns the explicit or component-derived total in the requested currency.
    #[must_use]
    pub fn total_or_component_sum_for_currency(&self, currency: &str) -> Option<f64> {
        self.currency
            .eq_ignore_ascii_case(currency)
            .then(|| self.total_or_component_sum())
            .flatten()
    }
}

fn default_cost_currency() -> String {
    "USD".into()
}

// ---------------------------------------------------------------------------
// FinishReason
// ---------------------------------------------------------------------------

/// Normalized reason why the model stopped generating.
///
/// Maps from provider-specific stop reasons:
/// - **Complete**: OpenAI Chat `"stop"`, Anthropic `"end_turn"`, Responses `"completed"`,
///   Gemini generateContent `"STOP"` (without function-call parts)
/// - **Length**: OpenAI Chat `"length"`, Anthropic `"max_tokens"` / `"model_context_window_exceeded"`,
///   Responses incomplete+max_output_tokens,
///   Gemini generateContent `"MAX_TOKENS"`
/// - **ToolUse**: OpenAI Chat `"tool_calls"`, Anthropic `"tool_use"`,
///   Gemini generateContent `"TOOL_CODE"` (unconditional) or `"STOP"` when function-call parts are present
/// - **ContentFilter**: OpenAI Chat `"content_filter"`, Responses incomplete+content_filter,
///   Gemini generateContent `"SAFETY"` / `"RECITATION"` / `"BLOCKLIST"` / `"PROHIBITED_CONTENT"` and other policy codes
/// - **Unknown**: Forward-compatible catch-all for unrecognized reasons
///   (e.g. Gemini generateContent `"MALFORMED_FUNCTION_CALL"`, `"UNEXPECTED_TOOL_CALL"`)
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum FinishReason {
    /// Model naturally completed its response.
    Complete,
    /// Maximum token limit reached.
    Length,
    /// Model requested a tool call.
    ToolUse,
    /// Content was filtered by safety systems.
    ContentFilter,
    /// Unknown or forward-compatible reason.
    Unknown(String),
}

impl FinishReason {
    /// Returns `true` if the model naturally completed its response.
    ///
    /// Only the [`FinishReason::Complete`] variant returns `true`.
    #[must_use]
    pub fn is_complete(&self) -> bool {
        matches!(self, FinishReason::Complete)
    }
}

// ---------------------------------------------------------------------------
// ResponseToolCall
// ---------------------------------------------------------------------------

/// A tool call requested by the model in its response.
///
/// Unlike the request-side `ToolCall` (which stores arguments as a JSON
/// string per OpenAI convention), response tool calls store arguments as
/// parsed [`Json`]. Codecs parse OpenAI's string arguments during decode;
/// Anthropic's `input` and Gemini generateContent `args` are already parsed JSON objects.
/// OpenAI Responses custom tool input remains a JSON string without parsing.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResponseToolCall {
    /// Unique identifier for this tool call.
    pub id: String,
    /// The function/tool name.
    pub name: String,
    /// Tool input as JSON. Function arguments are parsed; custom free-form input
    /// remains a JSON string.
    pub arguments: Json,
}

// ---------------------------------------------------------------------------
// ApiSpecificResponse
// ---------------------------------------------------------------------------

/// API-specific response data that cannot be normalized across providers.
///
/// Each variant captures fields unique to a particular LLM API, stored via
/// internal tagging on the `"api"` key.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "api")]
pub enum ApiSpecificResponse {
    /// OpenAI Chat Completions-specific fields.
    #[serde(rename = "openai_chat")]
    OpenAIChat {
        /// Token-level log probabilities (raw JSON, too complex to normalize).
        #[serde(skip_serializing_if = "Option::is_none")]
        logprobs: Option<Json>,
        /// System fingerprint for reproducibility.
        #[serde(skip_serializing_if = "Option::is_none")]
        system_fingerprint: Option<String>,
        /// Processing tier used (e.g., "default").
        #[serde(skip_serializing_if = "Option::is_none")]
        service_tier: Option<String>,
    },

    /// OpenAI Responses API-specific fields.
    #[serde(rename = "openai_responses")]
    OpenAIResponses {
        /// Full output items array for direct access.
        #[serde(skip_serializing_if = "Option::is_none")]
        output_items: Option<Vec<Json>>,
        /// Response status (e.g., "completed", "incomplete").
        #[serde(skip_serializing_if = "Option::is_none")]
        status: Option<String>,
        /// Details about why the response is incomplete.
        #[serde(skip_serializing_if = "Option::is_none")]
        incomplete_details: Option<Json>,
        /// Echoed previous response ID for conversation continuation.
        #[serde(skip_serializing_if = "Option::is_none")]
        previous_response_id: Option<String>,
        /// Whether this response is marked for server-side storage.
        #[serde(skip_serializing_if = "Option::is_none")]
        store: Option<bool>,
        /// Service tier used for the response.
        #[serde(skip_serializing_if = "Option::is_none")]
        service_tier: Option<String>,
        /// Truncation behavior metadata.
        #[serde(skip_serializing_if = "Option::is_none")]
        truncation: Option<Json>,
        /// Reasoning configuration/result metadata.
        #[serde(skip_serializing_if = "Option::is_none")]
        reasoning: Option<Json>,
        /// Raw input token details payload.
        #[serde(skip_serializing_if = "Option::is_none")]
        input_tokens_details: Option<Json>,
        /// Raw output token details payload.
        #[serde(skip_serializing_if = "Option::is_none")]
        output_tokens_details: Option<Json>,
    },

    /// Anthropic Messages API-specific fields.
    #[serde(rename = "anthropic_messages")]
    AnthropicMessages {
        /// Anthropic object type (typically `"message"`).
        #[serde(skip_serializing_if = "Option::is_none")]
        object_type: Option<String>,
        /// Anthropic response role (typically `"assistant"`).
        #[serde(skip_serializing_if = "Option::is_none")]
        role: Option<String>,
        /// Raw Anthropic stop_reason.
        #[serde(skip_serializing_if = "Option::is_none")]
        stop_reason: Option<String>,
        /// Which stop sequence was matched (if any).
        #[serde(skip_serializing_if = "Option::is_none")]
        stop_sequence: Option<String>,
        /// Anthropic response service tier when present.
        #[serde(skip_serializing_if = "Option::is_none")]
        service_tier: Option<String>,
        /// Anthropic container payload when present.
        #[serde(skip_serializing_if = "Option::is_none")]
        container: Option<Json>,
        /// Full content blocks array for direct access.
        #[serde(skip_serializing_if = "Option::is_none")]
        content_blocks: Option<Vec<Json>>,
    },

    /// OCI Generative AI-specific fields.
    #[serde(rename = "oci_genai")]
    OCIGenAI {
        /// Chat response API format (`GENERIC`, `COHERE`, or `COHEREV2`).
        #[serde(skip_serializing_if = "Option::is_none")]
        api_format: Option<String>,
        /// Model version reported on the `ChatResult` envelope.
        #[serde(skip_serializing_if = "Option::is_none")]
        model_version: Option<String>,
    },

    /// Gemini generateContent API-specific fields.
    #[serde(rename = "gemini_generate_content")]
    GeminiGenerateContent {
        /// Tokens consumed by the model's internal reasoning (Gemini generateContent thinking).
        #[serde(skip_serializing_if = "Option::is_none")]
        thoughts_tokens: Option<u64>,
        /// Tokens of tool results provided back to the model as input.
        #[serde(skip_serializing_if = "Option::is_none")]
        tool_use_prompt_tokens: Option<u64>,
        /// Candidate-level safety ratings from the Gemini generateContent response.
        #[serde(skip_serializing_if = "Option::is_none")]
        safety_ratings: Option<Json>,
        /// Grounding metadata (web search attribution, etc.).
        #[serde(skip_serializing_if = "Option::is_none")]
        grounding_metadata: Option<Json>,
        /// Citation metadata for grounded responses.
        #[serde(skip_serializing_if = "Option::is_none")]
        citation_metadata: Option<Json>,
        /// Any remaining candidate-level fields not modeled above.
        #[serde(
            flatten,
            default,
            skip_serializing_if = "gemini_extra_is_empty",
            serialize_with = "serialize_gemini_extra",
            deserialize_with = "deserialize_gemini_extra"
        )]
        extra: serde_json::Map<String, Json>,
    },

    /// Custom/unknown API -- catch-all for user-implemented codecs.
    #[serde(rename = "custom")]
    Custom {
        /// API identifier.
        api_name: String,
        /// Opaque API-specific data.
        data: Json,
    },
}

fn gemini_extra_is_empty(extra: &Map<String, Json>) -> bool {
    extra.keys().all(|key| key == "api")
}

fn serialize_gemini_extra<S>(extra: &Map<String, Json>, serializer: S) -> Result<S::Ok, S::Error>
where
    S: Serializer,
{
    let filtered = extra
        .iter()
        .filter(|(key, _)| key.as_str() != "api")
        .map(|(key, value)| (key.clone(), value.clone()))
        .collect::<Map<String, Json>>();
    filtered.serialize(serializer)
}

fn deserialize_gemini_extra<'de, D>(deserializer: D) -> Result<Map<String, Json>, D::Error>
where
    D: Deserializer<'de>,
{
    let mut extra = Map::<String, Json>::deserialize(deserializer)?;
    extra.remove("api");
    Ok(extra)
}

// ---------------------------------------------------------------------------
// Helper methods
// ---------------------------------------------------------------------------

impl AnnotatedLlmResponse {
    /// Inspect current normalized content followed by separate tool calls.
    ///
    /// This does not reconstruct provider ordering between those fields.
    #[must_use]
    pub fn output(&self) -> super::content::MessageView<'_> {
        super::content::MessageView::response(self)
    }

    /// Join all explicit text/refusals in the current output, excluding tools.
    #[must_use]
    pub fn response_text(&self) -> Option<std::borrow::Cow<'_, str>> {
        self.output().text()
    }

    /// Check if the response contains any tool calls.
    ///
    /// Returns `true` if `tool_calls` is `Some` with at least one element.
    #[must_use]
    pub fn has_tool_calls(&self) -> bool {
        self.tool_calls
            .as_ref()
            .is_some_and(|calls| !calls.is_empty())
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
#[path = "../../tests/unit/codec/response_tests.rs"]
mod tests;
