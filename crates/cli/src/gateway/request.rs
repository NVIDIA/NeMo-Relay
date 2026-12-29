// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Gateway request validation, buffering, and normalized LLM start construction.

use std::borrow::Cow;
use std::error::Error;
use std::io::Read;

use axum::body::{Body, Bytes};
use axum::http::{HeaderMap, Method, Request, header};
use http_body_util::LengthLimitError;
use nemo_relay_runtime::api::llm::LlmRequest;
use serde_json::{Value, json};

use crate::configuration::BOOTSTRAP_CLIENT_TOKEN_HEADER;
use crate::error::CliError;
use crate::sessions::LlmGatewayStart;

use super::response::observable_headers;
use super::routes::{
    ProviderRoute, gateway_identifier, gateway_session_id, gateway_subagent_id,
    gateway_upstream_url_override,
};

pub(super) struct PreparedGatewayRequest {
    pub(super) method: Method,
    pub(super) headers: HeaderMap,
    pub(super) path: String,
    pub(super) provider: ProviderRoute,
    pub(super) upstream_url: String,
    pub(super) body_bytes: Bytes,
    pub(super) request_json: Value,
    pub(super) streaming: bool,
    /// How a streamed response is framed. Only meaningful when `streaming` is set.
    pub(super) stream_format: StreamFormat,
    pub(super) authorization: crate::provider_auth::ProviderRequestAuthorization,
    /// Whether the destination came from the caller rather than from configuration.
    ///
    /// Carried through to dispatch because such a request must not follow redirects: the
    /// validation applies to the URL that was named, and a redirect names a different one.
    pub(super) client_named_upstream: bool,
}

/// How a streamed response is framed on the wire.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum StreamFormat {
    /// `text/event-stream` frames, used by every provider's streaming route.
    Sse,
    /// A streamed JSON array of objects, Gemini's `streamGenerateContent` default.
    JsonArray,
}

pub(super) async fn prepare_gateway_request(
    config: &crate::configuration::GatewayConfig,
    request: Request<Body>,
    mut authorization: crate::provider_auth::ProviderRequestAuthorization,
    provider_path: &str,
) -> Result<PreparedGatewayRequest, CliError> {
    let (mut parts, body) = request.into_parts();
    parts.headers.remove(BOOTSTRAP_CLIENT_TOKEN_HEADER);
    let exact_pi_path = parts
        .headers
        .remove(crate::agents::pi::alignment::EXACT_PATH_HEADER)
        .is_some_and(|value| value == "1")
        && parts.method == Method::POST
        && matches!(provider_path, "/chat/completions" | "/responses");
    // Dispatch controls are trusted only when set by in-process middleware.
    super::strip_internal_dispatch_headers(&mut parts.headers);
    let provider = ProviderRoute::from_request(provider_path, &parts.headers).ok_or_else(|| {
        crate::operational::unmatched_route(
            "gateway",
            &parts.method,
            &parts.uri,
            axum::http::StatusCode::BAD_REQUEST,
        );
        CliError::InvalidPayload(format!("unsupported gateway path {provider_path}"))
    })?;
    // Restrict auth before alignment can replace a caller's credential or select an upstream.
    authorization.allow_environment_provider_auth &= provider.allows_relay_auth();
    let body_bytes = axum::body::to_bytes(body, config.max_passthrough_body_bytes)
        .await
        .map_err(passthrough_body_error)?;
    let parsed = request_body_for_observability(
        &body_bytes,
        &parts.headers,
        config.max_passthrough_body_bytes,
    )
    .map(|body| {
        if provider.is_gemini() {
            serde_json::from_slice::<UniqueKeys>(&body)?;
        }
        serde_json::from_slice::<Value>(&body)
    });
    let request_json = match parsed {
        Some(Ok(request_json)) => request_json,
        Some(Err(error)) if provider.provider_surface().is_some() => {
            return Err(CliError::InvalidPayload(format!(
                "request body is not valid JSON: {error}"
            )));
        }
        Some(Err(_)) | None => Value::Null,
    };
    // Relay owns inspection of Gemini bodies, so a body it cannot decode is rejected rather than
    // forwarded uninspected: every Gemini rule must run on what is sent. Parsed JSON that is not an
    // object is rejected by the Gemini codec.
    if provider.is_gemini() && request_json.is_null() {
        return Err(CliError::InvalidPayload(
            "the Gemini route requires a JSON request body that Relay can decode; supported content encodings are identity and zstd".into(),
        ));
    }
    let (body_bytes, request_json) = if provider.is_gemini() {
        normalize_gemini_request(provider_path, body_bytes, request_json, &mut parts.headers)?
    } else {
        (body_bytes, request_json)
    };
    let gemini_streaming = provider.is_gemini()
        && super::routes::gemini_model_and_action(provider_path)
            .is_some_and(|(_, action)| action == super::routes::GeminiAction::Stream);
    let stream_format = if provider.is_gemini() {
        gemini_stream_format(parts.uri.query(), gemini_streaming)?
    } else {
        StreamFormat::Sse
    };
    let path_and_query = provider_path_and_query(provider_path, parts.uri.query());
    // Agent-implied routing first, so an existing harness override keeps its exact behavior; a
    // request that names its own upstream is consulted only when nothing else claimed the route.
    // The two cannot both apply in practice -- one is inferred from a ChatGPT token, the other is
    // sent by the pi extension -- so the order records precedence rather than resolving a clash.
    let mut named_by_client = false;
    let agent_override = gateway_upstream_url_override(
        provider,
        &parts.headers,
        &path_and_query,
        authorization.allow_environment_provider_auth,
        config,
    );
    let chatgpt_call =
        provider_path == "/backend-api/codex/realtime/calls" && agent_override.is_some();
    let upstream_url = match agent_override {
        Some(url) => url,
        None => match super::routes::client_named_upstream_url(
            provider,
            &parts.headers,
            &path_and_query,
            authorization.source_credential.is_relay_proxy_credential(),
        ) {
            crate::agents::pi::alignment::NamedUpstream::Named(url) => {
                named_by_client = true;
                url
            }
            // Refuse rather than reroute. The caller registered this gateway as its provider and
            // is sending a prompt and a provider credential meant for the endpoint it named;
            // falling back to the configured upstream would deliver both to a different company.
            crate::agents::pi::alignment::NamedUpstream::Rejected(reason) => {
                return Err(CliError::InvalidPayload(reason.to_string()));
            }
            // Pi's dispatch wrapper verified the configured destination matches the model's
            // base. Keep using configured upstream auth and append the SDK's exact suffix.
            crate::agents::pi::alignment::NamedUpstream::Absent if exact_pi_path => {
                format!(
                    "{}{path_and_query}",
                    config.openai_base_url.trim_end_matches('/')
                )
            }
            crate::agents::pi::alignment::NamedUpstream::Absent => {
                provider.upstream_url(config, &path_and_query)
            }
        },
    };
    if named_by_client || chatgpt_call {
        // A client-named destination gets only the credentials the client itself sent.
        //
        // Naming a destination must not also be a way to *obtain* one. Environment and
        // configured provider auth exist for the upstream this gateway was configured for, and
        // injection fires precisely when the request carries no credential of its own -- so
        // without this, a request naming any host would have `OPENAI_API_KEY`,
        // `ANTHROPIC_API_KEY` or the configured `Authorization` value attached on the way out.
        // The invocation credential proves the caller is the agent this run launched; it is not
        // an authorization to export a secret this gateway holds to an address the caller chose.
        //
        // Source credentials are deliberately left in place, unlike the intercept-named
        // `ExplicitTarget` path that strips them: pi sends the provider's own key for the
        // provider it named, and that is the credential the request is supposed to travel with.
        authorization.allow_environment_provider_auth = false;
    }
    parts.headers = super::routes::strip_replaceable_agent_auth_headers(
        &parts.headers,
        provider,
        provider_path,
        authorization.allow_environment_provider_auth,
        config,
    );
    if authorization.allow_environment_provider_auth
        && provider.has_replacement(config)
        && crate::upstream_auth::mints_credential(config, provider.is_anthropic())
    {
        crate::provider_auth::remove_provider_credentials(&mut parts.headers);
    }
    authorization.source_credential = authorization
        .source_credential
        .after_source_normalization(&parts.headers);
    // Gemini selects streaming through the URL action (`:streamGenerateContent`), not a body field,
    // so its body's `stream` field is ignored.
    let streaming = if provider.is_gemini() {
        gemini_streaming
    } else {
        request_json
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(false)
    };
    Ok(PreparedGatewayRequest {
        method: parts.method,
        headers: parts.headers,
        path: provider_path.to_string(),
        provider,
        upstream_url,
        body_bytes,
        request_json,
        streaming,
        stream_format,
        authorization,
        client_named_upstream: named_by_client,
    })
}

pub(super) fn provider_path_and_query(provider_path: &str, query: Option<&str>) -> String {
    query
        .map(|query| format!("{provider_path}?{query}"))
        .unwrap_or_else(|| provider_path.to_string())
}

// Decodes the transport body only for Relay's managed request representation. The original bytes
// and Content-Encoding header remain on PreparedGatewayRequest so unsupported or malformed
// encodings still pass through unchanged. When the managed pipeline reserializes decoded JSON,
// effective_dispatch_request removes Content-Encoding from the identity-encoded upstream body.
fn request_body_for_observability<'a>(
    body: &'a [u8],
    headers: &HeaderMap,
    max_decoded_bytes: usize,
) -> Option<Cow<'a, [u8]>> {
    let mut encodings = Vec::new();
    for value in headers.get_all(header::CONTENT_ENCODING) {
        for encoding in value.to_str().ok()?.split(',') {
            let encoding = encoding.trim();
            if encoding.is_empty() {
                return None;
            }
            encodings.push(encoding.to_ascii_lowercase());
        }
    }
    if encodings.is_empty() {
        return Some(Cow::Borrowed(body));
    }

    let mut decoded = Cow::Borrowed(body);
    for encoding in encodings.iter().rev() {
        match encoding.as_str() {
            "identity" => {}
            "zstd" => decoded = Cow::Owned(decode_zstd(&decoded, max_decoded_bytes)?),
            _ => return None,
        }
    }
    (decoded.len() <= max_decoded_bytes).then_some(decoded)
}

fn decode_zstd(body: &[u8], max_decoded_bytes: usize) -> Option<Vec<u8>> {
    let mut decoder = zstd::stream::read::Decoder::new(body).ok()?;
    decoder
        .window_log_max(zstd_window_log_max(max_decoded_bytes))
        .ok()?;
    let limit = u64::try_from(max_decoded_bytes)
        .unwrap_or(u64::MAX)
        .saturating_add(1);
    let mut decoded = Vec::new();
    decoder.take(limit).read_to_end(&mut decoded).ok()?;
    (decoded.len() <= max_decoded_bytes).then_some(decoded)
}

pub(super) fn zstd_window_log_max(max_decoded_bytes: usize) -> u32 {
    const ZSTD_WINDOW_LOG_MIN: u32 = 10;
    const ZSTD_WINDOW_LOG_MAX: u32 = if usize::BITS == 32 { 30 } else { 31 };

    let required_log = usize::BITS - max_decoded_bytes.saturating_sub(1).leading_zeros();
    required_log.clamp(ZSTD_WINDOW_LOG_MIN, ZSTD_WINDOW_LOG_MAX)
}

fn passthrough_body_error(error: axum::Error) -> CliError {
    if error.source().is_some_and(|source| {
        source.is::<LengthLimitError>()
            || source
                .source()
                .is_some_and(|source| source.is::<LengthLimitError>())
    }) {
        CliError::PayloadTooLarge(error.to_string())
    } else {
        CliError::InvalidPayload(error.to_string())
    }
}

#[cfg(test)]
pub(super) fn build_llm_gateway_start(request: &PreparedGatewayRequest) -> LlmGatewayStart {
    build_llm_gateway_start_from_parts(
        &request.headers,
        &request.path,
        request.provider,
        request.request_json.clone(),
        request.streaming,
    )
}

/// Transfers the already-parsed request JSON into the session start event.
///
/// The gateway only needs this representation once after request preparation, so moving it avoids
/// a second full copy for large provider prompts. The borrowed builder above remains available for
/// callers that must retain a prepared request.
pub(super) fn take_llm_gateway_start(request: &mut PreparedGatewayRequest) -> LlmGatewayStart {
    let request_json = std::mem::take(&mut request.request_json);
    build_llm_gateway_start_from_parts(
        &request.headers,
        &request.path,
        request.provider,
        request_json,
        request.streaming,
    )
}

pub(super) fn build_llm_gateway_start_from_parts(
    headers: &HeaderMap,
    path: &str,
    provider: ProviderRoute,
    request_json: Value,
    streaming: bool,
) -> LlmGatewayStart {
    LlmGatewayStart {
        session_id: gateway_session_id(headers, &request_json, provider),
        provider: provider.name().to_string(),
        model_name: if provider.is_gemini() {
            // Gemini names the model in the path, not in the request body.
            super::routes::gemini_generate_content_model(path).map(ToOwned::to_owned)
        } else {
            request_json
                .get("model")
                .and_then(Value::as_str)
                .map(ToOwned::to_owned)
        },
        subagent_id: gateway_subagent_id(headers, &request_json, provider),
        conversation_id: gateway_identifier(
            headers,
            &request_json,
            "x-nemo-relay-conversation-id",
            &[
                &["conversation_id"],
                &["conversationId"],
                &["conversation", "id"],
            ],
        ),
        generation_id: gateway_identifier(
            headers,
            &request_json,
            "x-nemo-relay-generation-id",
            &[&["generation_id"], &["generationId"], &["generation", "id"]],
        ),
        request_id: gateway_identifier(
            headers,
            &request_json,
            "x-nemo-relay-request-id",
            &[
                &["request_id"],
                &["requestId"],
                &["request", "id"],
                &["metadata", "request_id"],
            ],
        )
        .or_else(|| crate::configuration::header_string(headers, "x-request-id")),
        request: LlmRequest {
            headers: observable_headers(headers),
            content: with_gemini_path_model(provider, path, request_json),
        },
        streaming,
        metadata: json!({ "gateway_path": path }),
    }
}

// Gemini names the model and the stream mode in the URL, not the body. The gateway adds both to the
// content that request intercepts decode, so `annotated_request.model` and `annotated_request.stream`
// are set, then removes them before dispatch. The gateway rejects an intercept that changes the
// model, and the Gemini codec rejects one that changes the stream mode.
fn with_gemini_path_model(provider: ProviderRoute, path: &str, mut content: Value) -> Value {
    if provider.is_gemini()
        && let Some((model, action)) = super::routes::gemini_model_and_action(path)
        && let Some(object) = content.as_object_mut()
    {
        object.insert("model".into(), Value::String(model.to_owned()));
        object.insert(
            "stream".into(),
            Value::Bool(action == super::routes::GeminiAction::Stream),
        );
    }
    content
}

// Gemini accepts both camelCase and snake_case field names. The gateway rewrites Gemini's own field
// names to camelCase before request intercepts, recording, or dispatch see the body, so all of them
// see the same request. Values that carry caller data (function arguments and responses, and
// schemas) are left as sent. A field spelled more than one way is ambiguous and rejected, and a body
// `model`, checked after the rewrite, must name the model the URL selects.
fn normalize_gemini_request(
    path: &str,
    body_bytes: Bytes,
    mut request_json: Value,
    headers: &mut HeaderMap,
) -> Result<(Bytes, Value), CliError> {
    let Some(object) = request_json.as_object_mut() else {
        return Ok((body_bytes, request_json));
    };
    let changed = canonicalize_gemini_object(object, &[])?;
    reject_mismatched_gemini_body_model(path, object)?;
    if !changed {
        return Ok((body_bytes, request_json));
    }
    let canonical = serde_json::to_vec(&request_json).map_err(|error| {
        CliError::InvalidPayload(format!("request body could not be normalized: {error}"))
    })?;
    headers.remove(axum::http::header::CONTENT_ENCODING);
    headers.remove(axum::http::header::CONTENT_LENGTH);
    Ok((Bytes::from(canonical), request_json))
}

fn reject_mismatched_gemini_body_model(
    path: &str,
    request: &serde_json::Map<String, Value>,
) -> Result<(), CliError> {
    let Some(body_model) = request.get("model") else {
        return Ok(());
    };
    let path_model = super::routes::gemini_generate_content_model(path);
    let named = body_model
        .as_str()
        .map(|model| model.strip_prefix("models/").unwrap_or(model));
    if named.is_some() && named == path_model {
        Ok(())
    } else {
        Err(CliError::InvalidPayload(
            "the request body names a different Gemini model than the URL".into(),
        ))
    }
}

// Gemini fields whose values carry caller-defined keys rather than Gemini field names: function and
// tool arguments and responses, schemas, request labels, part metadata, and MCP server headers. Their
// contents are left as sent.
const GEMINI_CALLER_DATA_FIELDS: &[&str] = &[
    "args",
    "response",
    "parameters",
    "parametersJsonSchema",
    "responseSchema",
    "responseJsonSchema",
    "schema",
    "labels",
    "partMetadata",
    "headers",
    "_responseJsonSchema",
];

// Returns the camelCase form of a well-formed snake_case name: lowercase ASCII segments joined by
// single underscores. Message-specific JSON names, such as `_responseJsonSchema`, are listed
// separately.
pub(super) fn snake_to_camel(key: &str) -> Option<String> {
    if !key.contains('_') || !key.starts_with(|ch: char| ch.is_ascii_lowercase()) {
        return None;
    }
    let mut camel = String::new();
    for (index, segment) in key.split('_').enumerate() {
        if segment.is_empty()
            || !segment
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte.is_ascii_digit())
        {
            return None;
        }
        if index == 0 {
            camel.push_str(segment);
        } else {
            let mut chars = segment.chars();
            if let Some(head) = chars.next() {
                camel.extend(head.to_uppercase());
                camel.push_str(chars.as_str());
            }
        }
    }
    Some(camel)
}

// Gemini fields whose JSON names are not the camelCase form of their proto names, for the message
// they belong to. In `GenerationConfig`, `response_json_schema` is sent as `_responseJsonSchema`,
// and `response_json_schema_ordered` as `responseJsonSchema`. No other Gemini request message
// declares a custom JSON name.
const GENERATION_CONFIG_JSON_NAMES: &[(&str, &str)] = &[
    ("response_json_schema", "_responseJsonSchema"),
    ("response_json_schema_ordered", "responseJsonSchema"),
];

// Returns the JSON name a key must be renamed to, or `None` when it already is one. A name with an
// underscore that is neither a message-specific JSON name nor well-formed snake_case is malformed.
fn gemini_json_name(key: &str, json_names: &[(&str, &str)]) -> Result<Option<String>, CliError> {
    if let Some((_, json)) = json_names.iter().find(|(proto, _)| *proto == key) {
        return Ok(Some((*json).to_owned()));
    }
    if !key.contains('_') || json_names.iter().any(|(_, json)| *json == key) {
        return Ok(None);
    }
    snake_to_camel(key).map(Some).ok_or_else(|| {
        CliError::InvalidPayload(format!("Gemini request has a malformed field name `{key}`"))
    })
}

// Renames one object's keys to Gemini's JSON names. A malformed name, a rename onto an existing key,
// or two keys with the same JSON name make the request ambiguous.
fn camel_case_keys(
    object: &mut serde_json::Map<String, Value>,
    json_names: &[(&str, &str)],
) -> Result<bool, CliError> {
    let mut renames: Vec<(String, String)> = Vec::new();
    for key in object.keys() {
        if let Some(json) = gemini_json_name(key, json_names)? {
            renames.push((key.clone(), json));
        }
    }
    let mut targets = std::collections::HashSet::new();
    for (snake, camel) in &renames {
        if object.contains_key(camel) || !targets.insert(camel.as_str()) {
            return Err(CliError::InvalidPayload(format!(
                "Gemini request spells `{camel}` more than one way, including `{snake}`"
            )));
        }
    }
    for (snake, camel) in &renames {
        if let Some(value) = object.remove(snake) {
            object.insert(camel.clone(), value);
        }
    }
    Ok(!renames.is_empty())
}

fn canonicalize_gemini_object(
    object: &mut serde_json::Map<String, Value>,
    json_names: &[(&str, &str)],
) -> Result<bool, CliError> {
    let mut changed = camel_case_keys(object, json_names)?;
    for (key, value) in object.iter_mut() {
        if GEMINI_CALLER_DATA_FIELDS.contains(&key.as_str()) {
            continue;
        }
        let nested: &[(&str, &str)] = if key == "generationConfig" {
            GENERATION_CONFIG_JSON_NAMES
        } else {
            &[]
        };
        changed |= canonicalize_gemini_value(value, nested)?;
    }
    Ok(changed)
}

fn canonicalize_gemini_value(
    value: &mut Value,
    json_names: &[(&str, &str)],
) -> Result<bool, CliError> {
    match value {
        Value::Object(object) => canonicalize_gemini_object(object, json_names),
        Value::Array(items) => {
            let mut changed = false;
            for item in items {
                changed |= canonicalize_gemini_value(item, &[])?;
            }
            Ok(changed)
        }
        _ => Ok(false),
    }
}

// Rejects a JSON document in which any object repeats a key, including keys that differ only by JSON
// escapes. serde_json keeps the last value of a repeated key, while an upstream may use the first, so
// request intercepts could otherwise see different content from what the upstream receives.
struct UniqueKeys;

impl<'de> serde::Deserialize<'de> for UniqueKeys {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        deserializer.deserialize_any(UniqueKeysVisitor)
    }
}

struct UniqueKeysVisitor;

impl<'de> serde::de::Visitor<'de> for UniqueKeysVisitor {
    type Value = UniqueKeys;

    fn expecting(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str("a JSON value")
    }

    fn visit_bool<E>(self, _: bool) -> Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_i64<E>(self, _: i64) -> Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_u64<E>(self, _: u64) -> Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_f64<E>(self, _: f64) -> Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_str<E>(self, _: &str) -> Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_unit<E>(self) -> Result<UniqueKeys, E> {
        Ok(UniqueKeys)
    }

    fn visit_seq<A: serde::de::SeqAccess<'de>>(self, mut seq: A) -> Result<UniqueKeys, A::Error> {
        while seq.next_element::<UniqueKeys>()?.is_some() {}
        Ok(UniqueKeys)
    }

    fn visit_map<A: serde::de::MapAccess<'de>>(self, mut map: A) -> Result<UniqueKeys, A::Error> {
        let mut keys = std::collections::HashSet::new();
        while let Some(key) = map.next_key::<String>()? {
            if !keys.insert(key.clone()) {
                return Err(serde::de::Error::custom(format!("duplicate key `{key}`")));
            }
            map.next_value::<UniqueKeys>()?;
        }
        Ok(UniqueKeys)
    }
}

// Google system parameters can change how a request or response is encoded. Buffered
// `generateContent` sends and expects JSON, so `alt` must be `json`. `streamGenerateContent`
// streams SSE with `alt=sse` and a JSON array otherwise (`alt` absent or `json`). Another `alt`
// value, `alt` values that disagree, a content-type override (`$ct`), or a JSONP callback is
// rejected. Names are compared after decoding, so `%24alt` is `$alt`.
pub(super) fn gemini_stream_format(
    query: Option<&str>,
    streaming: bool,
) -> Result<StreamFormat, CliError> {
    let mut alt: Option<String> = None;
    if let Some(query) = query {
        let mut url = reqwest::Url::parse("http://gateway.invalid/").expect("static URL is valid");
        url.set_query(Some(query));
        for (name, value) in url.query_pairs() {
            match name.as_ref() {
                "alt" | "$alt" => {
                    let supported = value == "json" || (streaming && value == "sse");
                    if !supported || alt.as_deref().is_some_and(|seen| seen != value) {
                        return Err(unsupported_gemini_query(&name));
                    }
                    alt = Some(value.into_owned());
                }
                "$ct" | "callback" | "$callback" => return Err(unsupported_gemini_query(&name)),
                _ => {}
            }
        }
    }
    Ok(if streaming && alt.as_deref() != Some("sse") {
        StreamFormat::JsonArray
    } else {
        StreamFormat::Sse
    })
}

fn unsupported_gemini_query(name: &str) -> CliError {
    CliError::InvalidPayload(format!(
        "the Gemini route does not support the `{name}` query parameter with this value"
    ))
}

// The stream format a source request asked for: `None` when buffered, Gemini's `alt` choice on the
// Gemini route, and SSE on every other route.
pub(super) fn source_stream_format(
    route: ProviderRoute,
    url: &str,
    streaming: bool,
) -> Option<StreamFormat> {
    if !streaming {
        return None;
    }
    if !route.is_gemini() {
        return Some(StreamFormat::Sse);
    }
    let query = reqwest::Url::parse(url)
        .ok()
        .and_then(|url| url.query().map(str::to_owned));
    Some(gemini_stream_format(query.as_deref(), true).unwrap_or(StreamFormat::JsonArray))
}
