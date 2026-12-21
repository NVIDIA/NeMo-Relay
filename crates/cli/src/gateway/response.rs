// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Observable header policy and downstream response construction.

use axum::body::Body;
use axum::http::{HeaderMap, HeaderName, HeaderValue, Response, StatusCode};
use serde_json::{Map, Value, json};

use crate::configuration::BOOTSTRAP_CLIENT_TOKEN_HEADER;
use crate::error::CliError;

pub(super) fn observable_headers(headers: &HeaderMap) -> Map<String, Value> {
    let mut output = Map::new();
    for name in headers.keys() {
        if matches!(name.as_str(), "anthropic-beta" | "anthropic-version")
            || !should_record_header(name, headers)
        {
            continue;
        }
        let mut values = headers.get_all(name).iter().filter_map(|v| v.to_str().ok());
        let Some(first) = values.next() else { continue };
        let recorded = match values.next() {
            None => json!(first),
            Some(second) => Value::Array(
                [first, second]
                    .into_iter()
                    .chain(values)
                    .map(Value::from)
                    .collect(),
            ),
        };
        output.insert(name.as_str().to_owned(), recorded);
    }
    record_anthropic_protocol_headers(headers, &mut output);
    output
}

/// Keeps the Anthropic protocol identity available to cache policy without changing the
/// public JSON-shaped request-header representation. Repeated beta lines and a single
/// comma-delimited line are equivalent to Anthropic, so the observable view joins them in
/// arrival order. A repeated version remains an array so cache policy can fail closed.
fn record_anthropic_protocol_headers(headers: &HeaderMap, output: &mut Map<String, Value>) {
    for name in ["anthropic-beta", "anthropic-version"] {
        let Ok(header_name) = HeaderName::from_bytes(name.as_bytes()) else {
            continue;
        };
        if !should_record_header(&header_name, headers) {
            continue;
        }
        let values: Vec<_> = headers
            .get_all(&header_name)
            .iter()
            .map(HeaderValue::to_str)
            .collect();
        if values.is_empty() || values.iter().any(|value| value.is_err()) {
            continue;
        }
        let values: Vec<_> = values.into_iter().flatten().collect();
        if name == "anthropic-beta" {
            output.insert(name.to_string(), json!(values.join(",")));
        } else if values.len() == 1 {
            output.insert(name.to_string(), json!(values[0]));
        } else {
            output.insert(name.to_string(), json!(values));
        }
    }
}

// Copies upstream response headers except hop-by-hop transport headers that Axum/hyper must manage
// for the downstream connection. Multiple values are appended to preserve provider behavior.
// Content-Length is also dropped because the gateway re-encodes streaming responses and the
// upstream-reported length will not match the bytes the client sees.
pub(super) fn response_headers(headers: &HeaderMap) -> HeaderMap {
    let mut output = HeaderMap::new();
    for (name, value) in headers {
        if !is_hop_by_hop(name)
            && !named_by_connection_header(name, headers)
            && name != http::header::CONTENT_LENGTH
        {
            output.append(name.clone(), value.clone());
        }
    }
    output
}

/// Builds a downstream response with the upstream status and selected body.
/// Redirects lose their `Location` header so callers cannot resend prompts to another destination.
pub(super) fn build_response(
    status: StatusCode,
    headers: HeaderMap,
    body: Body,
) -> Result<Response<Body>, CliError> {
    let mut builder = Response::builder().status(status);
    for (name, value) in &headers {
        builder = builder.header(name, value);
    }
    let mut response = builder.body(body)?;
    strip_redirect_location(&mut response);
    Ok(response)
}

/// Removes redirect targets so callers cannot resend credentials or prompts to another host.
pub(crate) fn strip_redirect_location<B>(response: &mut Response<B>) {
    if response.status().is_redirection() {
        response.headers_mut().remove(http::header::LOCATION);
    }
}

// Allows provider request headers through unless they are transport-owned or must be recalculated
// for the forwarded body. Host and content length are intentionally excluded because reqwest sets
// them for the upstream connection.
pub(super) fn should_forward_request_header(name: &HeaderName, headers: &HeaderMap) -> bool {
    !is_hop_by_hop(name)
        && !named_by_connection_header(name, headers)
        && name != http::header::HOST
        && name != http::header::CONTENT_LENGTH
        && name.as_str() != BOOTSTRAP_CLIENT_TOKEN_HEADER
        && name.as_str() != crate::operational::OPERATION_ID_HEADER
        && name.as_str() != crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_HEADER
        // Relay consumes the session join key before forwarding the provider request.
        && name.as_str() != "x-nemo-relay-session-id"
        // A routing directive addressed to this gateway, not to the provider. Forwarding it would
        // tell the upstream which endpoint we were steered to, which is infrastructure detail it
        // has no use for, and it is meaningless to every provider API.
        && name.as_str() != crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER
        && name.as_str() != crate::agents::pi::alignment::EXACT_PATH_HEADER
        // Strip Accept-Encoding so upstreams return identity-encoded bodies; otherwise the
        // observability capture (`output.value` on LLM spans, ATIF trajectory bodies) records
        // gzip/br/zstd bytes that downstream consumers can't read. Bandwidth cost is paid only
        // on the gateway-upstream hop. The client never asked for the encoding it would have
        // received from upstream, so its decoders never trigger.
        && name != http::header::ACCEPT_ENCODING
}

// Allows headers into observability metadata only after removing credentials and provider API keys.
// The forwarding filter runs first so hop-by-hop transport headers are also excluded from recorded
// LLM request attributes. The credential blocklist covers the canonical cases we see in
// practice: `Authorization` (most providers), `Cookie` (session credentials), `x-api-key` (OpenAI
// SDK and similar), `anthropic-api-key` (Anthropic), `x-goog-api-key` (Gemini), and the generic
// `api-key` alias used by some providers/proxies (e.g., Azure OpenAI). `HeaderName::as_str()`
// already returns the canonical lowercase form so string comparisons are case-insensitive by
// construction.
pub(super) fn should_record_header(name: &HeaderName, headers: &HeaderMap) -> bool {
    should_forward_request_header(name, headers)
        && name != http::header::AUTHORIZATION
        && name != http::header::COOKIE
        && name.as_str() != "x-api-key"
        && name.as_str() != "api-key"
        && name.as_str() != "anthropic-api-key"
        && name.as_str() != "x-goog-api-key"
        && !name.as_str().starts_with("x-nemo-relay-internal-")
}

fn named_by_connection_header(name: &HeaderName, headers: &HeaderMap) -> bool {
    headers
        .get_all(http::header::CONNECTION)
        .iter()
        .filter_map(|value| value.to_str().ok())
        .flat_map(|value| value.split(','))
        .any(|token| token.trim().eq_ignore_ascii_case(name.as_str()))
}

// Identifies headers that describe a single transport hop and therefore must not be proxied across
// the client-gateway-upstream boundary.
pub(super) fn is_hop_by_hop(name: &HeaderName) -> bool {
    matches!(
        name.as_str(),
        "connection"
            | "keep-alive"
            | "proxy-authenticate"
            | "proxy-authorization"
            | "te"
            | "trailer"
            | "transfer-encoding"
            | "upgrade"
    )
}
