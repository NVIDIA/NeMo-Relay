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
    pub(super) authorization: crate::provider_auth::ProviderRequestAuthorization,
    /// Whether the destination came from the caller rather than from configuration.
    ///
    /// Carried through to dispatch because such a request must not follow redirects: the
    /// validation applies to the URL that was named, and a redirect names a different one.
    pub(super) client_named_upstream: bool,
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
    .map(|body| serde_json::from_slice::<Value>(&body));
    let request_json = match parsed {
        Some(Ok(request_json)) => request_json,
        Some(Err(error)) if provider.provider_surface().is_some() => {
            return Err(CliError::InvalidPayload(format!(
                "request body is not valid JSON: {error}"
            )));
        }
        Some(Err(_)) | None => Value::Null,
    };
    let (body_bytes, request_json) = if provider.is_gemini() {
        normalize_gemini_request(provider_path, body_bytes, request_json, &mut parts.headers)?
    } else {
        (body_bytes, request_json)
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
    // so a `generateContent` request is buffered whatever its body says.
    let streaming = !provider.is_gemini()
        && request_json
            .get("stream")
            .and_then(Value::as_bool)
            .unwrap_or(false);
    Ok(PreparedGatewayRequest {
        method: parts.method,
        headers: parts.headers,
        path: provider_path.to_string(),
        provider,
        upstream_url,
        body_bytes,
        request_json,
        streaming,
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

// Gemini names the model in the URL, not the body. The gateway adds it to the content that request
// intercepts decode, then removes it before dispatch and rejects an intercept that changes it.
fn with_gemini_path_model(provider: ProviderRoute, path: &str, mut content: Value) -> Value {
    if provider.is_gemini()
        && let Some(model) = super::routes::gemini_generate_content_model(path)
        && let Some(object) = content.as_object_mut()
    {
        object.insert("model".into(), Value::String(model.to_owned()));
    }
    content
}

// Gemini accepts both camelCase and snake_case field names. The gateway rewrites Gemini's own field
// names to camelCase before request intercepts, recording, or dispatch see the body, so all of them
// see the same request; values such as function arguments, responses, and schemas are left as sent.
// A field spelled both ways is ambiguous and rejected, and a body `model` must name the model the
// URL selects.
fn normalize_gemini_request(
    path: &str,
    body_bytes: Bytes,
    mut request_json: Value,
    headers: &mut HeaderMap,
) -> Result<(Bytes, Value), CliError> {
    let Some(object) = request_json.as_object_mut() else {
        return Ok((body_bytes, request_json));
    };
    reject_mismatched_gemini_body_model(path, object)?;
    if !canonicalize_gemini_request(object)? {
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

fn snake_to_camel(key: &str) -> Option<String> {
    if !key.contains('_') {
        return None;
    }
    let mut camel = String::with_capacity(key.len());
    let mut upper = false;
    for ch in key.chars() {
        if ch == '_' {
            upper = true;
        } else if upper {
            camel.extend(ch.to_uppercase());
            upper = false;
        } else {
            camel.push(ch);
        }
    }
    Some(camel)
}

// Renames one object's snake_case keys to camelCase, rejecting a field spelled both ways.
fn camel_case_keys(object: &mut serde_json::Map<String, Value>) -> Result<bool, CliError> {
    let renames: Vec<(String, String)> = object
        .keys()
        .filter_map(|key| snake_to_camel(key).map(|camel| (key.clone(), camel)))
        .collect();
    if let Some((snake, camel)) = renames.iter().find(|(_, camel)| object.contains_key(camel)) {
        return Err(CliError::InvalidPayload(format!(
            "Gemini request sets both `{snake}` and `{camel}`"
        )));
    }
    for (snake, camel) in &renames {
        if let Some(value) = object.remove(snake) {
            object.insert(camel.clone(), value);
        }
    }
    Ok(!renames.is_empty())
}

fn camel_case_object(value: Option<&mut Value>) -> Result<bool, CliError> {
    match value {
        Some(Value::Object(object)) => camel_case_keys(object),
        _ => Ok(false),
    }
}

fn canonicalize_gemini_request(
    request: &mut serde_json::Map<String, Value>,
) -> Result<bool, CliError> {
    let mut changed = camel_case_keys(request)?;
    if let Some(Value::Array(contents)) = request.get_mut("contents") {
        for content in contents {
            changed |= canonicalize_gemini_content(content)?;
        }
    }
    if let Some(content) = request.get_mut("systemInstruction") {
        changed |= canonicalize_gemini_content(content)?;
    }
    if let Some(Value::Object(config)) = request.get_mut("generationConfig") {
        changed |= camel_case_keys(config)?;
        changed |= camel_case_object(config.get_mut("thinkingConfig"))?;
    }
    if let Some(Value::Array(tools)) = request.get_mut("tools") {
        for tool in tools {
            changed |= canonicalize_gemini_tool(tool)?;
        }
    }
    if let Some(Value::Object(tool_config)) = request.get_mut("toolConfig") {
        changed |= camel_case_keys(tool_config)?;
        changed |= camel_case_object(tool_config.get_mut("functionCallingConfig"))?;
    }
    if let Some(Value::Array(settings)) = request.get_mut("safetySettings") {
        for setting in settings {
            changed |= camel_case_object(Some(setting))?;
        }
    }
    Ok(changed)
}

fn canonicalize_gemini_content(content: &mut Value) -> Result<bool, CliError> {
    let Value::Object(content) = content else {
        return Ok(false);
    };
    let mut changed = camel_case_keys(content)?;
    if let Some(Value::Array(parts)) = content.get_mut("parts") {
        for part in parts {
            changed |= canonicalize_gemini_part(part)?;
        }
    }
    Ok(changed)
}

// A part's own fields and its data objects' fields are Gemini field names; function arguments and
// responses inside them are left as sent.
fn canonicalize_gemini_part(part: &mut Value) -> Result<bool, CliError> {
    let Value::Object(part) = part else {
        return Ok(false);
    };
    let mut changed = camel_case_keys(part)?;
    for key in [
        "inlineData",
        "fileData",
        "functionCall",
        "functionResponse",
        "executableCode",
        "codeExecutionResult",
        "videoMetadata",
    ] {
        changed |= camel_case_object(part.get_mut(key))?;
    }
    Ok(changed)
}

fn canonicalize_gemini_tool(tool: &mut Value) -> Result<bool, CliError> {
    let Value::Object(tool) = tool else {
        return Ok(false);
    };
    let mut changed = camel_case_keys(tool)?;
    if let Some(Value::Array(declarations)) = tool.get_mut("functionDeclarations") {
        for declaration in declarations {
            changed |= camel_case_object(Some(declaration))?;
        }
    }
    Ok(changed)
}
