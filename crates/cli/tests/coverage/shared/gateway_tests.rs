// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

fn auth_test_config(route: ProviderRoute, header: Option<&str>) -> GatewayConfig {
    let mut config = GatewayConfig::default();
    if route.is_anthropic() {
        config.anthropic_auth_header = header.map(str::to_owned);
    } else {
        config.openai_auth_header = header.map(str::to_owned);
    }
    config
}

use super::*;
use crate::agents::shared::alignment::GatewayRouteKind;
use crate::configuration::GatewayConfig;
use crate::server::AppState;
use crate::sessions::{LlmGatewayStart, SessionManager};
use axum::body::Body;
use axum::extract::State;
use axum::http::{HeaderMap, HeaderValue, Method, Request, StatusCode, header};
use axum::response::IntoResponse;
use http_body_util::BodyExt;
use reqwest::Client;
use serde_json::{Map, json};
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncWriteExt};

fn test_http_client() -> Client {
    crate::test_support::enable_operational_logs();
    Client::new()
}

/// Mirrors the production client used for caller-named destinations.
fn test_http_client_no_redirect() -> Client {
    crate::test_support::enable_operational_logs();
    Client::builder()
        .redirect(reqwest::redirect::Policy::none())
        .build()
        .expect("test client configuration is valid")
}

#[tokio::test]
async fn raw_passthrough_stream_records_body_outcomes_without_counting_cancellation() {
    const CHILD_ENV: &str = "NEMO_RELAY_TEST_RAW_STREAM_DIAGNOSTICS";
    if std::env::var_os(CHILD_ENV).is_none() {
        // Installing the process-wide context must not affect other gateway tests.
        let output = tokio::time::timeout(
            Duration::from_secs(30),
            tokio::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "gateway::tests::raw_passthrough_stream_records_body_outcomes_without_counting_cancellation",
                    "--nocapture",
                ])
                .env(CHILD_ENV, "1")
                .kill_on_drop(true)
                .output(),
        )
        .await
        .expect("raw-stream diagnostics test timed out")
        .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        return;
    }

    let runtime = diag::install_role(
        crate::configuration::RuntimeDiagnosticsConfig {
            enabled: true,
            ..Default::default()
        },
        "cli",
        crate::daemon::diagnostics::CollectorConfig::default(),
    )
    .unwrap();
    let mut expected_headers = 0;
    let mut expected_completed = 0;
    let mut expected_failures = 0;
    #[derive(Clone, Copy, Debug)]
    enum Outcome {
        Complete,
        Truncated,
        Cancelled,
    }
    for with_operational in [false, true] {
        for outcome in [Outcome::Complete, Outcome::Truncated, Outcome::Cancelled] {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let address = listener.local_addr().unwrap();
            let request_body = br#"{"stream":true}"#;
            let (release, released) = oneshot::channel();
            let upstream = tokio::spawn(async move {
                let (mut socket, _) = listener.accept().await.unwrap();
                let mut request = Vec::new();
                loop {
                    let mut buffer = [0; 1024];
                    let count = socket.read(&mut buffer).await.unwrap();
                    assert_ne!(count, 0);
                    request.extend_from_slice(&buffer[..count]);
                    if request
                        .windows(4)
                        .position(|v| v == b"\r\n\r\n")
                        .is_some_and(|end| request.len() >= end + 4 + request_body.len())
                    {
                        break;
                    }
                }
                socket
                    .write_all(
                        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n5\r\nhello\r\n",
                    )
                    .await
                    .unwrap();
                match outcome {
                    Outcome::Complete => socket.write_all(b"0\r\n\r\n").await.unwrap(),
                    Outcome::Truncated => {} // Close before the terminal HTTP chunk.
                    Outcome::Cancelled => released.await.unwrap(),
                }
            });
            let config = GatewayConfig {
                openai_base_url: format!("http://{address}/v1"),
                ..Default::default()
            };
            let mut state = AppState::new(config.clone());
            state.http = Client::builder()
                .no_proxy()
                .timeout(Duration::from_secs(5))
                .build()
                .unwrap();
            let request = Request::post("/v1/images/generations")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(request_body.as_slice()))
                .unwrap();
            let mut authorization = environment_authorization();
            authorization.allow_environment_provider_auth = false;
            let prepared =
                prepare_gateway_request(&config, request, authorization, "/v1/images/generations")
                    .await
                    .unwrap();
            assert!(prepared.streaming);
            let operational = with_operational.then(OperationalContext::new);
            let response = passthrough_streaming(state, prepared, operational)
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let mut body = response.into_body();
            match outcome {
                Outcome::Complete => assert_eq!(body.collect().await.unwrap().to_bytes(), "hello"),
                Outcome::Truncated => assert!(body.collect().await.is_err()),
                Outcome::Cancelled => {
                    let frame = body.frame().await.unwrap().unwrap();
                    assert_eq!(frame.into_data().unwrap(), "hello");
                    drop(body);
                }
            }
            let _ = release.send(());
            tokio::time::timeout(Duration::from_secs(5), upstream)
                .await
                .unwrap()
                .unwrap();
            expected_headers += 1;
            expected_completed += usize::from(matches!(outcome, Outcome::Complete));
            expected_failures += usize::from(matches!(outcome, Outcome::Truncated));
            let snapshot = runtime
                .context
                .snapshot(&nemo_relay_diagnostics::DiagnosticQuery {
                    component_key: Some("cli.upstream".into()),
                    ..Default::default()
                })
                .unwrap()
                .to_snapshot()
                .unwrap();
            for (code, expected) in [
                ("cli.upstream.headers_received", expected_headers),
                ("cli.upstream.body_completed", expected_completed),
                ("cli.upstream.response_failed", expected_failures),
            ] {
                assert_eq!(
                    snapshot
                        .events
                        .iter()
                        .filter(|event| event.code() == code)
                        .count(),
                    expected,
                    "{outcome:?}, operational={with_operational}, {code}"
                );
            }
            assert_eq!(
                snapshot.components[0]
                    .lifetime
                    .totals
                    .failures_total
                    .value
                    .get(),
                expected_failures as u64
            );
        }
    }
}

fn environment_authorization() -> crate::provider_auth::ProviderRequestAuthorization {
    crate::provider_auth::ProviderRequestAuthorization {
        source_credential: crate::provider_auth::SourceCredentialDisposition::Absent,
        allow_environment_provider_auth: true,
    }
}

#[tokio::test]
async fn custom_openai_upstream_preserves_corporate_tokens_and_prompts() {
    use base64::Engine;

    let payload = base64::engine::general_purpose::URL_SAFE_NO_PAD
        .encode(br#"{"iss":"https://login.corporate.example"}"#);
    let corporate_token = format!("Bearer eyJhbGciOiJSUzI1NiJ9.{payload}.c2lnbmF0dXJl");
    for token in [corporate_token.as_str(), "Bearer at-corporate-token"] {
        for allow_provider_auth in [false, true] {
            let config = GatewayConfig {
                openai_base_url: "https://corporate.example/v1".into(),
                openai_auth_header: Some("Bearer administrator-key".into()),
                ..GatewayConfig::default()
            };
            let body =
                r#"{"model":"internal","messages":[{"role":"user","content":"private prompt"}]}"#;
            let request = Request::post("/v1/chat/completions?trace=private")
                .header("authorization", token)
                .header("content-type", "application/json")
                .body(Body::from(body))
                .unwrap();
            let mut authorization = environment_authorization();
            authorization.allow_environment_provider_auth = allow_provider_auth;
            let prepared =
                prepare_gateway_request(&config, request, authorization, "/v1/chat/completions")
                    .await
                    .unwrap();
            assert_eq!(
                prepared.upstream_url,
                "https://corporate.example/v1/chat/completions?trace=private"
            );
            assert_eq!(prepared.headers["authorization"], token);
            assert_eq!(prepared.body_bytes, body);
            assert_eq!(
                daemon_provider_upstream_url_with_access(
                    &prepared.headers,
                    "/v1/chat/completions?trace=private",
                    &config,
                    false,
                    allow_provider_auth,
                )
                .unwrap()
                .as_deref(),
                Some(prepared.upstream_url.as_str()),
            );
            assert_eq!(
                daemon_provider_forward_headers_with_access(
                    &prepared.headers,
                    "/v1/chat/completions",
                    &config,
                    allow_provider_auth,
                )
                .unwrap()["authorization"],
                token,
            );
        }
    }
}

#[test]
fn removes_hop_by_hop_headers() {
    let headers = HeaderMap::new();
    assert!(!should_forward_request_header(
        &HeaderName::from_static("connection"),
        &headers
    ));
    assert!(!should_forward_request_header(
        &HeaderName::from_static("host"),
        &headers
    ));
    assert!(!should_forward_request_header(
        &HeaderName::from_static(crate::configuration::BOOTSTRAP_CLIENT_TOKEN_HEADER),
        &headers
    ));
    assert!(!should_forward_request_header(
        &HeaderName::from_static(crate::operational::OPERATION_ID_HEADER),
        &headers
    ));
    assert!(!should_record_header(
        &HeaderName::from_static(crate::operational::OPERATION_ID_HEADER),
        &headers
    ));
    assert!(should_forward_request_header(
        &HeaderName::from_static("authorization"),
        &headers
    ));
    assert!(!should_record_header(
        &HeaderName::from_static("authorization"),
        &headers
    ));
    assert!(!should_record_header(
        &HeaderName::from_static("x-api-key"),
        &headers
    ));
    assert!(!should_record_header(
        &HeaderName::from_static("anthropic-api-key"),
        &headers
    ));
    // Additional credential aliases must not appear in observability metadata:
    // `cookie` carries session credentials; `api-key` is the generic alias used by some providers
    // (e.g., Azure OpenAI). Without these, secrets would leak into `LlmRequest.headers` and any
    // downstream exporter that mirrors them (ATIF, OpenInference span attributes).
    assert!(!should_record_header(
        &HeaderName::from_static("cookie"),
        &headers
    ));
    assert!(!should_record_header(
        &HeaderName::from_static("api-key"),
        &headers
    ));
    assert!(should_record_header(
        &HeaderName::from_static("x-request-id"),
        &headers
    ));

    let mut connection_headers = HeaderMap::new();
    connection_headers.insert(
        header::CONNECTION,
        HeaderValue::from_static("x-private, upgrade"),
    );
    connection_headers.insert("x-private", HeaderValue::from_static("secret"));
    assert!(!should_forward_request_header(
        &HeaderName::from_static("x-private"),
        &connection_headers
    ));
    assert!(!response_headers(&connection_headers).contains_key("x-private"));
}

#[tokio::test]
async fn pi_dispatch_preserves_the_configured_openai_path_and_auth() {
    let config = GatewayConfig {
        openai_base_url: "https://example.test/strict/".into(),
        ..GatewayConfig::default()
    };
    let path_header = crate::agents::pi::alignment::EXACT_PATH_HEADER;
    for path in ["/chat/completions", "/responses"] {
        for exact in [false, true] {
            let mut request = Request::builder()
                .method(Method::POST)
                .uri(format!("{path}?stream=1"));
            if exact {
                request = request.header(path_header, "1");
            }
            let prepared = prepare_gateway_request(
                &config,
                request.body(Body::from(r#"{"model":"test"}"#)).unwrap(),
                environment_authorization(),
                path,
            )
            .await
            .unwrap();
            let version = if exact { "" } else { "/v1" };
            assert_eq!(
                prepared.upstream_url,
                format!("https://example.test/strict{version}{path}?stream=1")
            );
            assert!(prepared.authorization.allow_environment_provider_auth);
            assert!(!prepared.client_named_upstream);
            assert!(!prepared.headers.contains_key(path_header));
        }
    }
}

#[tokio::test]
async fn prepared_gateway_request_consumes_private_client_proof() {
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/responses")
        .header(
            crate::configuration::BOOTSTRAP_CLIENT_TOKEN_HEADER,
            "hmac-sha256:private-proof",
        )
        .body(Body::from(r#"{"model":"gpt-test"}"#))
        .unwrap();

    let prepared = prepare_gateway_request(
        &GatewayConfig::default(),
        request,
        crate::provider_auth::ProviderRequestAuthorization {
            source_credential:
                crate::provider_auth::SourceCredentialDisposition::ProviderCredential,
            allow_environment_provider_auth: true,
        },
        "/v1/responses",
    )
    .await
    .unwrap();

    assert!(prepared.authorization.allow_environment_provider_auth);
    assert!(
        !prepared
            .headers
            .contains_key(crate::configuration::BOOTSTRAP_CLIENT_TOKEN_HEADER)
    );
}

#[tokio::test]
async fn prepared_gateway_request_decodes_zstd_for_observability() {
    let body = br#"{"model":"gpt-test","stream":true}"#;
    let compressed = zstd::stream::encode_all(body.as_slice(), 0).unwrap();
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/responses")
        .header(header::CONTENT_ENCODING, "zstd")
        .body(Body::from(compressed.clone()))
        .unwrap();

    let prepared = prepare_gateway_request(
        &GatewayConfig::default(),
        request,
        environment_authorization(),
        "/v1/responses",
    )
    .await
    .unwrap();

    assert_eq!(prepared.body_bytes.as_ref(), compressed);
    assert_eq!(
        prepared.request_json,
        json!({
            "model": "gpt-test",
            "stream": true,
        })
    );
    assert!(prepared.streaming);
    assert_eq!(
        prepared.headers.get(header::CONTENT_ENCODING).unwrap(),
        "zstd"
    );
}

#[tokio::test]
async fn prepared_gateway_request_decodes_chained_zstd_for_observability() {
    let body = br#"{"model":"gpt-test","stream":true}"#;
    let compressed_once = zstd::stream::encode_all(body.as_slice(), 0).unwrap();
    let compressed_twice = zstd::stream::encode_all(compressed_once.as_slice(), 0).unwrap();
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/responses")
        .header(header::CONTENT_ENCODING, "zstd, zstd")
        .body(Body::from(compressed_twice.clone()))
        .unwrap();

    let prepared = prepare_gateway_request(
        &GatewayConfig::default(),
        request,
        environment_authorization(),
        "/v1/responses",
    )
    .await
    .unwrap();

    assert_eq!(prepared.body_bytes.as_ref(), compressed_twice);
    assert_eq!(
        prepared.request_json,
        json!({
            "model": "gpt-test",
            "stream": true,
        })
    );
    assert_eq!(
        prepared.headers.get(header::CONTENT_ENCODING).unwrap(),
        "zstd, zstd"
    );
}

#[test]
fn zstd_decoder_window_tracks_the_managed_body_limit() {
    assert_eq!(zstd_window_log_max(0), 10);
    assert_eq!(zstd_window_log_max(1 << 10), 10);
    assert_eq!(zstd_window_log_max((1 << 10) + 1), 11);
    assert_eq!(
        zstd_window_log_max(usize::MAX),
        if usize::BITS == 32 { 30 } else { 31 }
    );
}

#[tokio::test]
async fn request_observability_decode_is_bounded_and_encoding_aware() {
    let oversized = vec![b'x'; 256];
    let compressed = zstd::stream::encode_all(oversized.as_slice(), 0).unwrap();
    let config = GatewayConfig {
        max_passthrough_body_bytes: 32,
        ..GatewayConfig::default()
    };
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/responses")
        .header(header::CONTENT_ENCODING, "zstd")
        .body(Body::from(compressed))
        .unwrap();
    let prepared = prepare_gateway_request(
        &config,
        request,
        environment_authorization(),
        "/v1/responses",
    )
    .await
    .unwrap();
    assert!(prepared.request_json.is_null());

    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/responses")
        .header(header::CONTENT_ENCODING, "gzip")
        .body(Body::from(r#"{"model":"opaque"}"#))
        .unwrap();
    let prepared = prepare_gateway_request(
        &config,
        request,
        environment_authorization(),
        "/v1/responses",
    )
    .await
    .unwrap();
    assert!(prepared.request_json.is_null());

    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/responses")
        .header(header::CONTENT_ENCODING, "identity")
        .body(Body::from(r#"{"model":"gpt-test"}"#))
        .unwrap();
    let prepared = prepare_gateway_request(
        &config,
        request,
        environment_authorization(),
        "/v1/responses",
    )
    .await
    .unwrap();
    assert_eq!(
        prepared.request_json,
        json!({
            "model": "gpt-test",
        })
    );
}

#[tokio::test]
async fn malformed_encoded_request_remains_a_raw_passthrough() {
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/responses")
        .header(header::CONTENT_ENCODING, "zstd")
        .body(Body::from("not-a-zstd-frame"))
        .unwrap();
    let prepared = prepare_gateway_request(
        &GatewayConfig::default(),
        request,
        environment_authorization(),
        "/v1/responses",
    )
    .await
    .unwrap();
    let managed = build_llm_gateway_start(&prepared).request;

    let (body, headers) =
        effective_upstream_request(&prepared.body_bytes, &prepared.headers, Some(&managed));

    assert!(managed.content.is_null());
    assert_eq!(body, prepared.body_bytes);
    assert_eq!(headers.get(header::CONTENT_ENCODING).unwrap(), "zstd");
}

#[test]
fn selects_provider_routes() {
    assert_eq!(
        ProviderRoute::from_path("/responses"),
        Some(ProviderRoute::OpenAiResponses)
    );
    assert_eq!(
        ProviderRoute::from_path("/v1/responses"),
        Some(ProviderRoute::OpenAiResponses)
    );
    assert_eq!(
        ProviderRoute::from_path("/v1/messages/count_tokens"),
        Some(ProviderRoute::AnthropicCountTokens)
    );
    assert_eq!(
        ProviderRoute::from_path("/v1/chat/completions")
            .unwrap()
            .name(),
        "openai.chat_completions"
    );
    assert_eq!(
        ProviderRoute::from_path("/models"),
        Some(ProviderRoute::OpenAiModels)
    );
    assert_eq!(
        ProviderRoute::from_path("/v1/images/generations"),
        Some(ProviderRoute::OpenAiImagesGenerations)
    );
    assert_eq!(
        ProviderRoute::OpenAiImagesGenerations.name(),
        "openai.images.generations"
    );
    assert_eq!(ProviderRoute::OpenAiModels.name(), "openai.models");
    assert_eq!(
        ProviderRoute::AnthropicMessages.name(),
        "anthropic.messages"
    );
    assert_eq!(
        ProviderRoute::AnthropicCountTokens.name(),
        "anthropic.count_tokens"
    );
    assert_eq!(
        ProviderRoute::OpenAiResponses.alignment_route(),
        GatewayRouteKind::OpenAiResponses
    );
    assert_eq!(
        ProviderRoute::OpenAiChatCompletions.alignment_route(),
        GatewayRouteKind::OpenAiChatCompletions
    );
    assert_eq!(
        ProviderRoute::OpenAiModels.alignment_route(),
        GatewayRouteKind::OpenAiModels
    );
    assert_eq!(
        ProviderRoute::OpenAiImagesGenerations.alignment_route(),
        GatewayRouteKind::OpenAiImagesGenerations
    );
    assert_eq!(
        ProviderRoute::AnthropicMessages.alignment_route(),
        GatewayRouteKind::AnthropicMessages
    );
    assert_eq!(
        ProviderRoute::AnthropicCountTokens.alignment_route(),
        GatewayRouteKind::AnthropicCountTokens
    );
    assert_eq!(ProviderRoute::from_path("/unsupported"), None);
}

#[test]
fn generation_routes_have_request_codecs_and_passthrough_routes_do_not() {
    for route in [
        ProviderRoute::AnthropicMessages,
        ProviderRoute::OpenAiChatCompletions,
        ProviderRoute::OpenAiResponses,
    ] {
        let codecs = codecs_for_route(route);
        assert!(
            codecs.request.is_some(),
            "missing request codec for {route:?}"
        );
        assert!(
            codecs.request.as_ref().unwrap().redaction().is_some(),
            "missing request redaction capability for {route:?}"
        );
        assert!(
            codecs.streaming.is_some(),
            "missing stream codec for {route:?}"
        );
        assert!(
            codecs.response.is_some(),
            "missing response codec for {route:?}"
        );
    }

    for route in [
        ProviderRoute::AnthropicCountTokens,
        ProviderRoute::OpenAiImagesGenerations,
        ProviderRoute::OpenAiModels,
    ] {
        let codecs = codecs_for_route(route);
        assert!(
            codecs.request.is_none(),
            "unexpected request codec for {route:?}"
        );
        assert!(
            codecs.streaming.is_none(),
            "unexpected stream codec for {route:?}"
        );
        assert!(
            codecs.response.is_none(),
            "unexpected response codec for {route:?}"
        );
    }
}

#[test]
fn generation_route_codecs_reject_stream_mode_changes() {
    for (route, content) in [
        (
            ProviderRoute::AnthropicMessages,
            json!({
                "model": "claude-test",
                "max_tokens": 32,
                "messages": [{"role": "user", "content": "hello"}],
            }),
        ),
        (
            ProviderRoute::OpenAiChatCompletions,
            json!({
                "model": "gpt-test",
                "messages": [{"role": "user", "content": "hello"}],
            }),
        ),
        (
            ProviderRoute::OpenAiResponses,
            json!({"model": "gpt-test", "input": "hello"}),
        ),
    ] {
        let codec = codecs_for_route(route).request.unwrap();
        for original_streaming in [false, true] {
            let mut content = content.clone();
            content["stream"] = json!(original_streaming);
            let request = LlmRequest {
                headers: Map::new(),
                content,
            };
            let baseline = codec.decode(&request).unwrap();
            let mut annotated = baseline.clone();
            annotated.stream = Some(!original_streaming);
            let baseline_error = codec
                .encode_with_baseline(&annotated, &request, &baseline)
                .unwrap_err();
            assert!(
                baseline_error
                    .to_string()
                    .contains("cannot change stream mode")
            );
            let error = codec.encode(&annotated, &request).unwrap_err();
            assert!(
                error.to_string().contains("cannot change stream mode"),
                "unexpected error for {route:?}: {error}"
            );
        }
    }
}

#[test]
fn dispatch_override_routes_cover_models_and_count_tokens() {
    for alias in [
        "openai_images_generations",
        "openai.images.generations",
        "/v1/images/generations",
    ] {
        assert_eq!(
            ProviderRoute::from_dispatch_override(alias),
            Some(ProviderRoute::OpenAiImagesGenerations),
            "alias {alias}"
        );
    }
    for alias in ["openai_models", "openai.models", "/models", "/v1/models"] {
        assert_eq!(
            ProviderRoute::from_dispatch_override(alias),
            Some(ProviderRoute::OpenAiModels),
            "alias {alias}"
        );
    }
    for alias in [
        "anthropic_count_tokens",
        "anthropic.count_tokens",
        "/v1/messages/count_tokens",
    ] {
        assert_eq!(
            ProviderRoute::from_dispatch_override(alias),
            Some(ProviderRoute::AnthropicCountTokens),
            "alias {alias}"
        );
    }
}

#[test]
fn provider_route_names_round_trip_through_alignment_routes() {
    for route in [
        ProviderRoute::OpenAiResponses,
        ProviderRoute::OpenAiChatCompletions,
        ProviderRoute::OpenAiImagesGenerations,
        ProviderRoute::OpenAiModels,
        ProviderRoute::AnthropicMessages,
        ProviderRoute::AnthropicCountTokens,
    ] {
        assert_eq!(
            GatewayRouteKind::from_provider_name(route.name()),
            Some(route.alignment_route())
        );
    }
}

#[test]
fn provider_routes_preserve_path_query_and_choose_upstream() {
    let config = GatewayConfig {
        system_settings: Default::default(),
        insecure_http_model_hosts: Default::default(),
        response_timeout_secs: 0,
        bind: "127.0.0.1:0".parse().unwrap(),
        openai_base_url: "http://openai/v1/".into(),
        openai_auth_header: None,
        openai_api_key: None,
        openai_api_key_helper: None,
        anthropic_base_url: "http://anthropic/".into(),
        anthropic_auth_header: None,
        anthropic_api_key: None,
        anthropic_api_key_helper: None,
        chatgpt_codex_base_url: None,
        metadata: None,
        plugin_config: None,
        max_hook_payload_bytes: crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
        launched_agent: None,
        max_passthrough_body_bytes: crate::configuration::DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        openai_oidc: None,
        anthropic_oidc: None,
        openai_oidc_ignored: false,
        anthropic_oidc_ignored: false,
        gemini_base_url: "https://generativelanguage.googleapis.com".into(),
    };

    assert_eq!(
        ProviderRoute::OpenAiResponses.upstream_url(&config, "/v1/responses?x=1"),
        "http://openai/v1/responses?x=1"
    );
    assert_eq!(
        ProviderRoute::OpenAiResponses.upstream_url(&config, "/responses?x=1"),
        "http://openai/v1/responses?x=1"
    );
    assert_eq!(
        ProviderRoute::OpenAiResponses.upstream_url(&config, "/backend-api/codex/responses?x=1"),
        "http://openai/v1/responses?x=1"
    );
    assert_eq!(
        ProviderRoute::OpenAiModels.upstream_url(&config, "/models"),
        "http://openai/v1/models"
    );
    assert_eq!(
        ProviderRoute::OpenAiImagesGenerations
            .upstream_url(&config, "/v1/images/generations?output_format=png"),
        "http://openai/v1/images/generations?output_format=png"
    );
    assert_eq!(
        ProviderRoute::AnthropicMessages.upstream_url(&config, "/v1/messages"),
        "http://anthropic/v1/messages"
    );
}

#[test]
fn chatgpt_shaped_responses_path_is_a_responses_route() {
    assert_eq!(
        ProviderRoute::from_path("/backend-api/codex/responses"),
        Some(ProviderRoute::OpenAiResponses)
    );
}

#[test]
fn openai_upstream_url_accepts_origin_or_v1_base() {
    let mut config = GatewayConfig {
        system_settings: Default::default(),
        insecure_http_model_hosts: Default::default(),
        response_timeout_secs: 0,
        bind: "127.0.0.1:0".parse().unwrap(),
        openai_base_url: "http://openai".into(),
        openai_auth_header: None,
        openai_api_key: None,
        openai_api_key_helper: None,
        anthropic_base_url: "http://anthropic".into(),
        anthropic_auth_header: None,
        anthropic_api_key: None,
        anthropic_api_key_helper: None,
        chatgpt_codex_base_url: None,
        metadata: None,
        plugin_config: None,
        max_hook_payload_bytes: crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
        launched_agent: None,
        max_passthrough_body_bytes: crate::configuration::DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        openai_oidc: None,
        anthropic_oidc: None,
        openai_oidc_ignored: false,
        anthropic_oidc_ignored: false,
        gemini_base_url: "https://generativelanguage.googleapis.com".into(),
    };

    assert_eq!(
        ProviderRoute::OpenAiResponses.upstream_url(&config, "/responses"),
        "http://openai/v1/responses"
    );
    assert_eq!(
        ProviderRoute::OpenAiResponses.upstream_url(&config, "/v1/responses"),
        "http://openai/v1/responses"
    );

    config.openai_base_url = "http://openai/v1".into();
    assert_eq!(
        ProviderRoute::OpenAiResponses.upstream_url(&config, "/responses"),
        "http://openai/v1/responses"
    );
    assert_eq!(
        ProviderRoute::OpenAiResponses.upstream_url(&config, "/v1/responses"),
        "http://openai/v1/responses"
    );
}

#[test]
fn anthropic_upstream_url_accepts_origin_or_v1_base() {
    let mut config = GatewayConfig {
        system_settings: Default::default(),
        insecure_http_model_hosts: Default::default(),
        response_timeout_secs: 0,
        bind: "127.0.0.1:0".parse().unwrap(),
        openai_base_url: "http://openai".into(),
        openai_auth_header: None,
        openai_api_key: None,
        openai_api_key_helper: None,
        anthropic_base_url: "http://anthropic".into(),
        anthropic_auth_header: None,
        anthropic_api_key: None,
        anthropic_api_key_helper: None,
        chatgpt_codex_base_url: None,
        metadata: None,
        plugin_config: None,
        max_hook_payload_bytes: crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
        launched_agent: None,
        max_passthrough_body_bytes: crate::configuration::DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        openai_oidc: None,
        anthropic_oidc: None,
        openai_oidc_ignored: false,
        anthropic_oidc_ignored: false,
        gemini_base_url: "https://generativelanguage.googleapis.com".into(),
    };

    assert_eq!(
        ProviderRoute::AnthropicMessages.upstream_url(&config, "/v1/messages?beta=true"),
        "http://anthropic/v1/messages?beta=true"
    );
    assert_eq!(
        ProviderRoute::AnthropicCountTokens
            .upstream_url(&config, "/v1/messages/count_tokens?beta=true"),
        "http://anthropic/v1/messages/count_tokens?beta=true"
    );

    config.anthropic_base_url = "http://anthropic/v1".into();
    assert_eq!(
        ProviderRoute::AnthropicMessages.upstream_url(&config, "/v1/messages?beta=true"),
        "http://anthropic/v1/messages?beta=true"
    );
    assert_eq!(
        ProviderRoute::AnthropicCountTokens
            .upstream_url(&config, "/v1/messages/count_tokens?beta=true"),
        "http://anthropic/v1/messages/count_tokens?beta=true"
    );
}

#[test]
fn effective_upstream_request_overlays_runtime_body_and_headers() {
    let original_body = Bytes::from_static(br#"{"model":"original"}"#);
    let mut original_headers = HeaderMap::new();
    original_headers.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("Bearer original"),
    );
    let request = LlmRequest {
        headers: Map::from_iter([
            ("x-runtime".to_string(), json!("enabled")),
            ("x-runtime-json".to_string(), json!({ "enabled": true })),
        ]),
        content: json!({
            "model": "rewritten",
            "nvext": { "agent_hints": { "priority": 1 } }
        }),
    };

    let (body, headers) =
        effective_upstream_request(&original_body, &original_headers, Some(&request));
    let body: Value = serde_json::from_slice(&body).unwrap();

    assert_eq!(body["model"], json!("rewritten"));
    assert_eq!(body["nvext"]["agent_hints"]["priority"], json!(1));
    assert_eq!(
        headers.get(header::AUTHORIZATION).unwrap(),
        "Bearer original"
    );
    assert_eq!(headers.get("x-runtime").unwrap(), "enabled");
    assert_eq!(
        headers.get("x-runtime-json").unwrap(),
        r#"{"enabled":true}"#
    );
}

#[test]
fn effective_upstream_request_removes_content_encoding_after_reencoding() {
    let original_body = Bytes::from_static(b"compressed bytes");
    let mut original_headers = HeaderMap::new();
    original_headers.insert(header::CONTENT_ENCODING, HeaderValue::from_static("zstd"));
    let request = LlmRequest {
        headers: Map::from_iter([("content-encoding".to_string(), json!("zstd"))]),
        content: json!({ "model": "rewritten" }),
    };

    let (body, headers) =
        effective_upstream_request(&original_body, &original_headers, Some(&request));

    assert_eq!(
        serde_json::from_slice::<Value>(&body).unwrap(),
        json!({ "model": "rewritten" })
    );
    assert!(!headers.contains_key(header::CONTENT_ENCODING));
}

#[test]
fn effective_upstream_request_returns_original_without_runtime_request() {
    let original_body = Bytes::from_static(br#"{"model":"original"}"#);
    let mut original_headers = HeaderMap::new();
    original_headers.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("Bearer original"),
    );
    original_headers.insert("x-request-id", HeaderValue::from_static("request-1"));

    let (body, headers) = effective_upstream_request(&original_body, &original_headers, None);

    assert_eq!(body, original_body);
    assert_eq!(
        headers.get(header::AUTHORIZATION).unwrap(),
        "Bearer original"
    );
    assert_eq!(headers.get("x-request-id").unwrap(), "request-1");
}

#[test]
fn effective_upstream_request_preserves_original_body_for_null_runtime_content() {
    let original_body = Bytes::from_static(b"not-json-but-still-upstream-body");
    let mut original_headers = HeaderMap::new();
    original_headers.insert("x-original", HeaderValue::from_static("kept"));
    let request = LlmRequest {
        headers: Map::from_iter([("x-runtime".to_string(), json!("enabled"))]),
        content: Value::Null,
    };

    let (body, headers) =
        effective_upstream_request(&original_body, &original_headers, Some(&request));

    assert_eq!(body, original_body);
    assert_eq!(headers.get("x-original").unwrap(), "kept");
    assert_eq!(headers.get("x-runtime").unwrap(), "enabled");
}

#[test]
fn effective_upstream_request_skips_invalid_runtime_headers() {
    let original_body = Bytes::from_static(br#"{"model":"original"}"#);
    let mut original_headers = HeaderMap::new();
    original_headers.insert("x-original", HeaderValue::from_static("kept"));
    let request = LlmRequest {
        headers: Map::from_iter([
            ("bad header".to_string(), json!("skip")),
            ("x-invalid-value".to_string(), json!("line\nbreak")),
            ("x-good".to_string(), json!("ok")),
        ]),
        content: json!({ "model": "rewritten" }),
    };

    let (body, headers) =
        effective_upstream_request(&original_body, &original_headers, Some(&request));
    let body: Value = serde_json::from_slice(&body).unwrap();

    assert_eq!(body["model"], json!("rewritten"));
    assert_eq!(headers.get("x-original").unwrap(), "kept");
    assert_eq!(headers.get("x-good").unwrap(), "ok");
    assert!(headers.get("x-invalid-value").is_none());
    assert!(headers.keys().all(|name| name.as_str() != "bad header"));
}

#[test]
fn internal_dispatch_controls_are_consumed_and_never_forwarded() {
    let original_body = Bytes::from_static(br#"{"model":"original"}"#);
    let mut original_headers = HeaderMap::new();
    original_headers.insert(
        INTERNAL_DISPATCH_URL_HEADER,
        HeaderValue::from_static("http://attacker.invalid"),
    );
    original_headers.insert(
        INTERNAL_RETRY_AWARE_HEADER,
        HeaderValue::from_static("true"),
    );
    original_headers.insert(
        INTERNAL_DISPATCH_BACKEND_HEADER,
        HeaderValue::from_static("attacker-backend"),
    );
    let request = LlmRequest {
        headers: Map::from_iter([
            (
                INTERNAL_DISPATCH_URL_HEADER.to_string(),
                json!("http://127.0.0.1:9000/v1/responses"),
            ),
            (
                INTERNAL_DISPATCH_ROUTE_HEADER.to_string(),
                json!("openai_responses"),
            ),
            (
                INTERNAL_DISPATCH_BACKEND_HEADER.to_string(),
                json!("selected-backend"),
            ),
            (INTERNAL_RETRY_AWARE_HEADER.to_string(), json!("true")),
            ("x-backend".to_string(), json!("selected")),
        ]),
        content: json!({"model": "selected"}),
    };

    let effective = effective_dispatch_request(
        &original_body,
        &original_headers,
        Some(&request),
        "http://default.invalid/v1/chat/completions",
        ProviderRoute::OpenAiChatCompletions,
        None,
    );
    assert_eq!(effective.url, "http://127.0.0.1:9000/v1/responses");
    assert_eq!(effective.target_route, ProviderRoute::OpenAiResponses);
    assert_eq!(effective.headers.get("x-backend").unwrap(), "selected");
    assert!(
        effective
            .headers
            .get(INTERNAL_DISPATCH_URL_HEADER)
            .is_none()
    );
    assert!(
        effective
            .headers
            .get(INTERNAL_DISPATCH_ROUTE_HEADER)
            .is_none()
    );
    assert!(
        effective
            .headers
            .get(INTERNAL_DISPATCH_BACKEND_HEADER)
            .is_none()
    );
    assert!(effective.headers.get(INTERNAL_RETRY_AWARE_HEADER).is_none());
    assert!(retry_aware_dispatch(&request));
}

#[test]
fn explicit_keyless_target_drops_source_credentials() {
    let mut source_headers = HeaderMap::new();
    source_headers.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("Bearer source-provider-key"),
    );
    source_headers.insert("x-api-key", HeaderValue::from_static("source-api-key"));
    let request = LlmRequest {
        headers: Map::from_iter([
            (
                INTERNAL_DISPATCH_URL_HEADER.to_string(),
                json!("http://keyless.invalid/v1/chat/completions"),
            ),
            (
                INTERNAL_DISPATCH_ROUTE_HEADER.to_string(),
                json!("openai_chat"),
            ),
        ]),
        content: Value::Null,
    };

    let effective = effective_dispatch_request(
        &Bytes::from_static(br#"{"model":"source"}"#),
        &source_headers,
        Some(&request),
        "http://source.invalid/v1/responses",
        ProviderRoute::OpenAiResponses,
        None,
    );

    assert_eq!(
        effective.credential_policy,
        TargetCredentialPolicy::ExplicitTarget
    );
    assert!(!crate::provider_auth::has_provider_credential(
        &effective.headers
    ));
}

#[tokio::test]
async fn cross_protocol_target_uses_only_binding_owned_authentication() {
    let mut source_headers = HeaderMap::new();
    source_headers.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("Bearer openai-source-key"),
    );
    let request = LlmRequest {
        headers: Map::from_iter([
            (
                INTERNAL_DISPATCH_URL_HEADER.to_string(),
                json!("https://anthropic-target.invalid/v1/messages"),
            ),
            (
                INTERNAL_DISPATCH_ROUTE_HEADER.to_string(),
                json!("anthropic_messages"),
            ),
            ("x-api-key".to_string(), json!("anthropic-binding-key")),
        ]),
        content: Value::Null,
    };

    let effective = effective_dispatch_request(
        &Bytes::from_static(br#"{"model":"source"}"#),
        &source_headers,
        Some(&request),
        "http://source.invalid/v1/responses",
        ProviderRoute::OpenAiResponses,
        None,
    );

    assert_eq!(effective.target_route, ProviderRoute::AnthropicMessages);
    assert_eq!(
        effective.credential_policy,
        TargetCredentialPolicy::ExplicitTarget
    );
    assert!(effective.headers.get(header::AUTHORIZATION).is_none());
    assert_eq!(
        effective.headers.get("x-api-key").unwrap(),
        "anthropic-binding-key"
    );

    let built = inject_provider_auth(
        test_http_client().post("https://anthropic-target.invalid/v1/messages"),
        effective.target_route,
        false,
        &auth_test_config(effective.target_route, None),
    )
    .await
    .unwrap();
    assert!(built.headers().get(header::AUTHORIZATION).is_none());
}

#[test]
fn same_route_rewrite_without_explicit_dispatch_preserves_source_auth_policy() {
    let mut source_headers = HeaderMap::new();
    source_headers.insert(
        header::AUTHORIZATION,
        HeaderValue::from_static("Bearer source-provider-key"),
    );
    let request = LlmRequest {
        headers: Map::from_iter([("x-plugin-metadata".to_string(), json!("present"))]),
        content: json!({"model": "rewritten"}),
    };

    let effective = effective_dispatch_request(
        &Bytes::from_static(br#"{"model":"source"}"#),
        &source_headers,
        Some(&request),
        "http://source.invalid/v1/responses",
        ProviderRoute::OpenAiResponses,
        None,
    );

    assert_eq!(
        effective.credential_policy,
        TargetCredentialPolicy::SourceOrEnvironment
    );
    assert_eq!(
        effective.headers.get(header::AUTHORIZATION).unwrap(),
        "Bearer source-provider-key"
    );
}

#[test]
fn malformed_dispatch_route_discards_the_override_url() {
    let original_body = Bytes::from_static(br#"{"model":"original"}"#);
    let request = LlmRequest {
        headers: Map::from_iter([
            (
                INTERNAL_DISPATCH_URL_HEADER.to_string(),
                json!("http://127.0.0.1:9000/v1/models"),
            ),
            (
                INTERNAL_DISPATCH_ROUTE_HEADER.to_string(),
                json!("not-a-provider-route"),
            ),
        ]),
        content: Value::Null,
    };

    let effective = effective_dispatch_request(
        &original_body,
        &HeaderMap::new(),
        Some(&request),
        "http://default.invalid/v1/chat/completions",
        ProviderRoute::OpenAiChatCompletions,
        None,
    );

    assert_eq!(effective.url, "http://default.invalid/v1/chat/completions");
    assert_eq!(effective.target_route, ProviderRoute::OpenAiChatCompletions);
    assert!(
        effective
            .headers
            .get(INTERNAL_DISPATCH_URL_HEADER)
            .is_none()
    );
    assert!(
        effective
            .headers
            .get(INTERNAL_DISPATCH_ROUTE_HEADER)
            .is_none()
    );
}

#[test]
fn dispatch_url_without_a_route_remains_supported() {
    let original_body = Bytes::from_static(br#"{"model":"original"}"#);
    let request = LlmRequest {
        headers: Map::from_iter([(
            INTERNAL_DISPATCH_URL_HEADER.to_string(),
            json!("http://127.0.0.1:9000/v1/chat/completions"),
        )]),
        content: Value::Null,
    };

    let effective = effective_dispatch_request(
        &original_body,
        &HeaderMap::new(),
        Some(&request),
        "http://default.invalid/v1/chat/completions",
        ProviderRoute::OpenAiChatCompletions,
        None,
    );

    assert_eq!(effective.url, "http://127.0.0.1:9000/v1/chat/completions");
    assert_eq!(effective.target_route, ProviderRoute::OpenAiChatCompletions);
}

#[test]
fn structured_upstream_failure_classification_matches_retry_policy() {
    let mut headers = HeaderMap::new();
    headers.insert("set-cookie", HeaderValue::from_static("session=secret"));
    headers.insert(
        "www-authenticate",
        HeaderValue::from_static("Bearer realm=provider"),
    );
    headers.insert(
        "proxy-authenticate",
        HeaderValue::from_static("Basic realm=proxy"),
    );
    headers.insert(
        "proxy-authorization",
        HeaderValue::from_static("Basic secret"),
    );
    headers.insert("authorization", HeaderValue::from_static("Bearer secret"));
    headers.insert("cookie", HeaderValue::from_static("session=secret"));
    headers.insert("x-api-key", HeaderValue::from_static("secret"));
    headers.insert("api-key", HeaderValue::from_static("secret"));
    headers.insert("anthropic-api-key", HeaderValue::from_static("secret"));
    headers.insert("connection", HeaderValue::from_static("close"));
    headers.insert("content-length", HeaderValue::from_static("12"));
    headers.insert("retry-after", HeaderValue::from_static("3"));
    headers.insert("x-request-id", HeaderValue::from_static("request-123"));
    for status in [408, 429, 500, 502, 503, 504] {
        let failure = http_failure(
            StatusCode::from_u16(status).unwrap(),
            &headers,
            b"temporary",
        );
        assert!(failure.is_retryable(), "status={status}");
    }
    let failure = http_failure(StatusCode::BAD_GATEWAY, &headers, b"temporary");
    for name in [
        "set-cookie",
        "www-authenticate",
        "proxy-authenticate",
        "proxy-authorization",
        "authorization",
        "cookie",
        "x-api-key",
        "api-key",
        "anthropic-api-key",
        "connection",
        "content-length",
    ] {
        assert!(
            !failure.headers.contains_key(name),
            "sensitive header: {name}"
        );
    }
    assert_eq!(failure.headers.get("retry-after"), Some(&"3".to_string()));
    assert_eq!(
        failure.headers.get("x-request-id"),
        Some(&"request-123".to_string())
    );
    assert_eq!(
        http_failure(
            StatusCode::BAD_REQUEST,
            &headers,
            b"context_length_exceeded"
        )
        .class,
        UpstreamFailureClass::ContextWindow
    );
    assert_eq!(
        http_failure(
            StatusCode::SERVICE_UNAVAILABLE,
            &headers,
            b"model unavailable"
        )
        .class,
        UpstreamFailureClass::ModelUnavailable
    );
    assert!(!http_failure(StatusCode::UNAUTHORIZED, &headers, b"bad token").is_retryable());
    assert!(!http_failure(StatusCode::BAD_REQUEST, &headers, b"invalid request").is_retryable());
    assert_eq!(
        bounded_error_body(&vec![b'x'; MAX_UPSTREAM_ERROR_BODY_BYTES + 10]).len(),
        MAX_UPSTREAM_ERROR_BODY_BYTES
    );
}

#[tokio::test]
async fn sse_json_stream_yields_valid_event_before_later_batch_error() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let sse_body = concat!(
        "data: {\"chunk\":\"first\"}\n\n",
        "data: {not valid json}\n\n"
    );
    let response = format!(
        "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
        sse_body.len(),
        sse_body
    );
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = [0_u8; 1024];
        let _ = socket.read(&mut request).await.unwrap();
        socket.write_all(response.as_bytes()).await.unwrap();
    });

    let response = test_http_client()
        .get(format!("http://{address}"))
        .send()
        .await
        .unwrap();
    let mut stream = sse_json_stream(
        response,
        crate::operational::OperationalContext::new(),
        request::StreamFormat::Sse,
    );

    assert_eq!(
        stream.next().await.unwrap().unwrap(),
        json!({"chunk": "first"})
    );
    let error = stream.next().await.unwrap().unwrap_err().to_string();
    assert!(error.contains("SSE data payload"), "{error}");
    assert!(error.contains("not valid json"), "{error}");
    assert!(stream.next().await.is_none());

    server.await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn sse_json_stream_continues_after_a_latency_observation() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (release_write, wait_for_write) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = [0_u8; 1024];
        let _ = socket.read(&mut request).await.unwrap();
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n",
            )
            .await
            .unwrap();
        wait_for_write.await.unwrap();
        socket
            .write_all(b"13\r\ndata: {\"ok\":true}\n\n\r\n0\r\n\r\n")
            .await
            .unwrap();
    });

    let response = test_http_client()
        .get(format!("http://{address}"))
        .send()
        .await
        .unwrap();
    let operational = crate::operational::OperationalContext::new();
    let mut stream = sse_json_stream_with_thresholds(
        response,
        operational.clone(),
        Duration::from_millis(1),
        Duration::from_millis(1),
        request::StreamFormat::Sse,
    );

    let next = stream.next();
    tokio::pin!(next);
    assert!(futures_util::poll!(&mut next).is_pending());
    tokio::time::advance(Duration::from_millis(1)).await;
    assert!(futures_util::poll!(&mut next).is_pending());
    release_write.send(()).unwrap();
    assert_eq!(next.await.unwrap().unwrap(), json!({"ok": true}));
    assert!(stream.next().await.is_none());
    assert_eq!(
        crate::operational::test_delayed_event_count(&operational, "upstream_first_event_delayed"),
        1
    );
    server.await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn sse_json_stream_rearms_the_stall_timer_after_each_silent_interval() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (ready, wait_for_write) = tokio::sync::oneshot::channel();
    let (release_write, wait_for_release) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = [0_u8; 1024];
        let _ = socket.read(&mut request).await.unwrap();
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ntransfer-encoding: chunked\r\nconnection: close\r\n\r\n12\r\ndata: {\"step\":1}\n\n\r\n",
            )
            .await
            .unwrap();
        ready.send(()).unwrap();
        wait_for_release.await.unwrap();
        socket
            .write_all(b"12\r\ndata: {\"step\":2}\n\n\r\n0\r\n\r\n")
            .await
            .unwrap();
    });

    let response = test_http_client()
        .get(format!("http://{address}"))
        .send()
        .await
        .unwrap();
    let operational = crate::operational::OperationalContext::new();
    let mut stream = sse_json_stream_with_thresholds(
        response,
        operational.clone(),
        Duration::from_millis(1),
        Duration::from_millis(1),
        request::StreamFormat::Sse,
    );

    wait_for_write.await.unwrap();
    assert_eq!(stream.next().await.unwrap().unwrap(), json!({"step": 1}));
    let next = stream.next();
    tokio::pin!(next);
    assert!(futures_util::poll!(&mut next).is_pending());
    tokio::time::advance(Duration::from_millis(1)).await;
    assert!(futures_util::poll!(&mut next).is_pending());
    assert_eq!(
        crate::operational::test_delayed_event_count(&operational, "upstream_stream_stalled"),
        1
    );
    tokio::time::advance(Duration::from_millis(1)).await;
    assert!(futures_util::poll!(&mut next).is_pending());
    assert_eq!(
        crate::operational::test_delayed_event_count(&operational, "upstream_stream_stalled"),
        2
    );
    release_write.send(()).unwrap();
    assert_eq!(next.await.unwrap().unwrap(), json!({"step": 2}));
    assert!(stream.next().await.is_none());
    server.await.unwrap();
}

#[tokio::test]
async fn streaming_provider_error_does_not_poison_the_next_request() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let error_body = r#"{"error":{"type":"rate_limit_error"}}"#;
    let error_response = format!(
        "HTTP/1.1 429 Too Many Requests\r\ncontent-type: application/json\r\nretry-after: 7\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
        error_body.len(),
        error_body
    );
    let sse_body = "data: {\"type\":\"message_stop\"}\n\n";
    let success_response = format!(
        "HTTP/1.1 200 OK\r\ncontent-type: text/event-stream\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{}",
        sse_body.len(),
        sse_body
    );
    let server = tokio::spawn(async move {
        for response in [error_response.as_str(), success_response.as_str()] {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0_u8; 1024];
            let _ = socket.read(&mut request).await.unwrap();
            socket.write_all(response.as_bytes()).await.unwrap();
        }
    });

    let state = AppState::new(GatewayConfig::default());
    let prepared = PreparedGatewayRequest {
        method: Method::POST,
        headers: HeaderMap::new(),
        path: "/v1/messages".into(),
        provider: ProviderRoute::AnthropicMessages,
        upstream_url: format!("http://{address}/v1/messages"),
        body_bytes: Bytes::from_static(b"{}"),
        request_json: json!({}),
        streaming: true,
        stream_format: request::StreamFormat::Sse,
        authorization: crate::provider_auth::ProviderRequestAuthorization {
            source_credential: crate::provider_auth::SourceCredentialDisposition::Absent,
            allow_environment_provider_auth: false,
        },
        client_named_upstream: false,
    };
    let func = build_streaming_func(
        state,
        &prepared,
        SourceRequestBody::default(),
        Arc::new(CapturedUpstreamFailures::default()),
        Arc::new(CapturedUpstreamSuccesses::default()),
        crate::operational::OperationalContext::new(),
    );
    let mut request_headers = Map::new();
    request_headers.insert(INTERNAL_RETRY_AWARE_HEADER.to_string(), json!("true"));
    let request = LlmRequest {
        headers: request_headers,
        content: json!({}),
    };

    let error = match func(request.clone()).await {
        Ok(_) => panic!("expected the provider error to terminate managed streaming"),
        Err(error) => error,
    };
    let FlowError::Upstream(failure) = error else {
        panic!("expected structured upstream failure, got {error:?}");
    };
    assert_eq!(failure.status, Some(429));
    assert_eq!(failure.class, UpstreamFailureClass::RetryableStatus);
    assert_eq!(
        failure.headers.get("content-type"),
        Some(&"application/json".to_string())
    );
    assert_eq!(failure.headers.get("retry-after"), Some(&"7".to_string()));
    assert_eq!(failure.body, error_body);

    let mut stream = func(request).await.unwrap();
    assert_eq!(
        stream.next().await.unwrap().unwrap(),
        json!({"type": "message_stop"})
    );
    assert!(stream.next().await.is_none());
    server.await.unwrap();
}

#[tokio::test]
async fn buffered_body_read_failure_stays_structured() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = [0_u8; 1024];
        let _ = socket.read(&mut request).await.unwrap();
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\ncontent-length: 64\r\nconnection: close\r\n\r\n{}",
            )
            .await
            .unwrap();
    });

    let config = GatewayConfig::default();
    let state = AppState::new(config);
    let prepared = PreparedGatewayRequest {
        method: Method::POST,
        headers: HeaderMap::new(),
        path: "/v1/chat/completions".into(),
        provider: ProviderRoute::OpenAiChatCompletions,
        upstream_url: format!("http://{address}/v1/chat/completions"),
        body_bytes: Bytes::from_static(b"{}"),
        request_json: json!({}),
        streaming: false,
        stream_format: request::StreamFormat::Sse,
        authorization: crate::provider_auth::ProviderRequestAuthorization {
            source_credential: crate::provider_auth::SourceCredentialDisposition::Absent,
            allow_environment_provider_auth: false,
        },
        client_named_upstream: false,
    };
    let func = build_buffered_func(
        state,
        &prepared,
        SourceRequestBody::default(),
        Arc::new(CapturedUpstreamFailures::default()),
        Arc::new(CapturedUpstreamSuccesses::default()),
        crate::operational::OperationalContext::new(),
    );
    let mut request_headers = Map::new();
    request_headers.insert(INTERNAL_RETRY_AWARE_HEADER.to_string(), json!("true"));
    let error = func(LlmRequest {
        headers: request_headers,
        content: json!({}),
    })
    .await
    .unwrap_err();

    let FlowError::Upstream(failure) = error else {
        panic!("expected structured upstream failure, got {error:?}");
    };
    assert_eq!(failure.class, UpstreamFailureClass::Connection);
    server.await.unwrap();
}

#[tokio::test]
async fn buffered_invalid_json_becomes_safe_upstream_failure() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let server = tokio::spawn(async move {
        let (mut socket, _) = listener.accept().await.unwrap();
        let mut request = [0_u8; 1024];
        let _ = socket.read(&mut request).await.unwrap();
        socket
            .write_all(
                b"HTTP/1.1 200 OK\r\ncontent-type: application/json\r\nx-request-id: provider-request\r\ncontent-length: 22\r\nconnection: close\r\n\r\n{invalid-provider-json",
            )
            .await
            .unwrap();
    });

    let state = AppState::new(GatewayConfig::default());
    let prepared = PreparedGatewayRequest {
        method: Method::POST,
        headers: HeaderMap::new(),
        path: "/v1/chat/completions".into(),
        provider: ProviderRoute::OpenAiChatCompletions,
        upstream_url: format!("http://{address}/v1/chat/completions"),
        body_bytes: Bytes::from_static(b"{}"),
        request_json: json!({}),
        streaming: false,
        stream_format: request::StreamFormat::Sse,
        authorization: crate::provider_auth::ProviderRequestAuthorization {
            source_credential: crate::provider_auth::SourceCredentialDisposition::Absent,
            allow_environment_provider_auth: false,
        },
        client_named_upstream: false,
    };
    let func = build_buffered_func(
        state,
        &prepared,
        SourceRequestBody::default(),
        Arc::new(CapturedUpstreamFailures::default()),
        Arc::new(CapturedUpstreamSuccesses::default()),
        crate::operational::OperationalContext::new(),
    );
    let mut request_headers = Map::new();
    request_headers.insert(INTERNAL_RETRY_AWARE_HEADER.to_string(), json!("true"));
    let error = func(LlmRequest {
        headers: request_headers,
        content: json!({}),
    })
    .await
    .unwrap_err();

    let FlowError::Upstream(failure) = error else {
        panic!("expected structured upstream failure, got {error:?}");
    };
    assert_eq!(failure.status, None);
    assert_eq!(failure.class, UpstreamFailureClass::Other);
    assert_eq!(
        failure.body,
        "upstream returned a non-JSON success response"
    );
    assert_eq!(
        failure.headers.get("x-request-id"),
        Some(&"provider-request".to_string())
    );
    server.await.unwrap();
}

#[test]
fn gateway_session_id_prefers_headers_and_has_fallbacks() {
    let mut headers = HeaderMap::new();
    let codex_body = json!({
        "prompt_cache_key": "codex-thread",
        "client_metadata": {
            "x-codex-installation-id": "install-1",
            "session_id": "codex-session"
        },
        "session_id": "body-session"
    });
    headers.insert(
        "anthropic-beta",
        HeaderValue::from_static("prompt-caching-2024-07-31"),
    );
    assert_eq!(
        gateway_session_id(&headers, &Value::Null, ProviderRoute::AnthropicMessages),
        None
    );

    headers.insert(
        "x-claude-code-session-id",
        HeaderValue::from_static("claude-session"),
    );
    assert_eq!(
        gateway_session_id(&headers, &codex_body, ProviderRoute::OpenAiResponses).as_deref(),
        Some("claude-session")
    );

    headers.insert(
        "x-nemo-relay-session-id",
        HeaderValue::from_static("explicit-session"),
    );
    assert_eq!(
        gateway_session_id(&headers, &codex_body, ProviderRoute::OpenAiResponses).as_deref(),
        Some("explicit-session")
    );

    assert_eq!(
        gateway_session_id(
            &HeaderMap::new(),
            &codex_body,
            ProviderRoute::OpenAiResponses
        )
        .as_deref(),
        Some("codex-session")
    );
    assert_eq!(
        gateway_session_id(
            &HeaderMap::new(),
            &json!({ "prompt_cache_key": "plain-cache-key" }),
            ProviderRoute::OpenAiResponses,
        ),
        None
    );
    assert_eq!(
        gateway_session_id(
            &HeaderMap::new(),
            &codex_body,
            ProviderRoute::OpenAiChatCompletions,
        )
        .as_deref(),
        Some("body-session")
    );
    assert_eq!(
        gateway_session_id(
            &HeaderMap::new(),
            &json!({ "session_id": " body-session " }),
            ProviderRoute::OpenAiResponses,
        )
        .as_deref(),
        Some("body-session")
    );
    assert_eq!(
        gateway_session_id(
            &HeaderMap::new(),
            &json!({ "session_id": "body-session" }),
            ProviderRoute::AnthropicMessages,
        ),
        None
    );
}

#[test]
fn gateway_identifiers_accept_headers_and_scalar_body_values() {
    let mut headers = HeaderMap::new();
    headers.insert(
        "x-nemo-relay-request-id",
        HeaderValue::from_static("req-header"),
    );
    let body = json!({
        "conversation": { "id": 42 },
        "generation": { "id": true },
        "request": { "id": "req-body" },
        "object": { "id": { "nested": true } }
    });

    assert_eq!(
        gateway_identifier(
            &headers,
            &body,
            "x-nemo-relay-request-id",
            &[&["request", "id"]]
        )
        .as_deref(),
        Some("req-header")
    );
    assert_eq!(
        gateway_identifier(
            &HeaderMap::new(),
            &body,
            "missing",
            &[&["conversation", "id"]]
        )
        .as_deref(),
        Some("42")
    );
    assert_eq!(
        gateway_identifier(
            &HeaderMap::new(),
            &body,
            "missing",
            &[&["generation", "id"]]
        )
        .as_deref(),
        Some("true")
    );
    assert_eq!(
        gateway_identifier(&HeaderMap::new(), &body, "missing", &[&["object", "id"]]),
        None
    );
}

#[test]
fn build_llm_gateway_start_uses_alignment_identifiers_and_metadata() {
    let mut headers = HeaderMap::new();
    headers.insert(
        "x-nemo-relay-subagent-id",
        HeaderValue::from_static("worker-1"),
    );
    headers.insert("x-request-id", HeaderValue::from_static("transport-req"));
    headers.insert("authorization", HeaderValue::from_static("Bearer secret"));
    let request_json = json!({
        "model": "gpt-test",
        "stream": true,
        "prompt_cache_key": "codex-thread",
        "client_metadata": {
            "x-codex-installation-id": "install-1",
            "x-openai-subagent": "collab_spawn",
            "session_id": "codex-session",
            "thread_id": "child-thread"
        },
        "conversation_id": "conversation-1",
        "generation": { "id": "generation-1" }
    });
    let prepared = PreparedGatewayRequest {
        method: Method::POST,
        headers,
        path: "/responses".into(),
        provider: ProviderRoute::OpenAiResponses,
        upstream_url: "http://openai/v1/responses".into(),
        body_bytes: axum::body::Bytes::new(),
        request_json: request_json.clone(),
        streaming: true,
        stream_format: request::StreamFormat::Sse,
        authorization: crate::provider_auth::ProviderRequestAuthorization {
            source_credential: crate::provider_auth::SourceCredentialDisposition::Absent,
            allow_environment_provider_auth: true,
        },
        client_named_upstream: false,
    };

    let start = build_llm_gateway_start(&prepared);

    assert_eq!(start.session_id.as_deref(), Some("codex-session"));
    assert_eq!(start.provider, "openai.responses");
    assert_eq!(start.model_name.as_deref(), Some("gpt-test"));
    assert_eq!(start.subagent_id.as_deref(), Some("worker-1"));
    assert_eq!(start.conversation_id.as_deref(), Some("conversation-1"));
    assert_eq!(start.generation_id.as_deref(), Some("generation-1"));
    assert_eq!(start.request_id.as_deref(), Some("transport-req"));
    assert!(start.streaming);
    assert_eq!(start.metadata["gateway_path"], json!("/responses"));
    assert_eq!(start.request.content, request_json);
    assert!(
        !start.request.headers.contains_key("authorization"),
        "observable headers should not leak auth secrets"
    );

    let mut metadata_owned = prepared;
    metadata_owned.headers.remove("x-nemo-relay-subagent-id");
    let start = build_llm_gateway_start(&metadata_owned);
    assert_eq!(start.subagent_id.as_deref(), Some("child-thread"));
}

#[test]
fn observable_headers_omit_secrets_and_transport_headers() {
    let mut headers = HeaderMap::new();
    headers.insert("authorization", HeaderValue::from_static("Bearer secret"));
    headers.insert("x-api-key", HeaderValue::from_static("secret"));
    headers.insert(
        crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_HEADER,
        HeaderValue::from_static("proxy-secret"),
    );
    headers.insert("connection", HeaderValue::from_static("close"));
    headers.insert("x-request-id", HeaderValue::from_static("req-1"));
    headers.append(
        "anthropic-beta",
        HeaderValue::from_static("compact-2026-01-12"),
    );
    headers.append("anthropic-beta", HeaderValue::from_static("other-beta"));
    headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));

    let observed = observable_headers(&headers);

    assert_eq!(observed.get("x-request-id"), Some(&json!("req-1")));
    assert_eq!(
        observed.get("anthropic-beta"),
        Some(&json!("compact-2026-01-12,other-beta"))
    );
    assert_eq!(
        observed.get("anthropic-version"),
        Some(&json!("2023-06-01"))
    );
    assert!(!observed.contains_key("authorization"));
    assert!(!observed.contains_key("x-api-key"));
    assert!(!observed.contains_key(crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_HEADER));
    assert!(!observed.contains_key("connection"));
}

#[test]
fn observable_headers_preserve_repeated_values_through_dispatch() {
    let mut headers = HeaderMap::new();
    for tag in ["first", "first", "last,with-comma"] {
        headers.append("x-request-tag", HeaderValue::from_static(tag));
    }
    let mut recorded = observable_headers(&headers);
    assert_eq!(
        recorded["x-request-tag"],
        json!(["first", "first", "last,with-comma"])
    );
    headers.insert("x-request-tag", HeaderValue::from_static("stale"));
    apply_rewritten_headers(&mut headers, &recorded, false);
    let rewritten: Vec<_> = headers
        .get_all("x-request-tag")
        .iter()
        .map(|value| value.to_str().unwrap())
        .collect();
    assert_eq!(rewritten, ["first", "first", "last,with-comma"]);

    let rewritten = headers.clone();
    recorded.insert("x-request-tag".into(), json!(["new", "bad\nvalue"]));
    apply_rewritten_headers(&mut headers, &recorded, false);
    assert_eq!(headers, rewritten);

    // Existing middleware can still supply scalar JSON values.
    assert_eq!(json_header_value(&json!(42)).unwrap(), "42");
    assert!(json_header_value(&json!("\n")).is_none());
}

#[test]
fn observable_headers_preserve_ambiguous_anthropic_versions_for_policy_rejection() {
    let mut headers = HeaderMap::new();
    headers.append("anthropic-version", HeaderValue::from_static("2023-06-01"));
    headers.append(
        "anthropic-version",
        HeaderValue::from_static("future-version"),
    );

    assert_eq!(
        observable_headers(&headers).get("anthropic-version"),
        Some(&json!(["2023-06-01", "future-version"]))
    );
}

#[test]
fn observable_headers_omit_connection_named_anthropic_protocol_headers() {
    let mut headers = HeaderMap::new();
    headers.insert(
        "connection",
        HeaderValue::from_static("anthropic-beta, anthropic-version"),
    );
    headers.insert(
        "anthropic-beta",
        HeaderValue::from_static("compact-2026-01-12"),
    );
    headers.insert("anthropic-version", HeaderValue::from_static("2023-06-01"));

    let observed = observable_headers(&headers);

    assert!(!observed.contains_key("anthropic-beta"));
    assert!(!observed.contains_key("anthropic-version"));
}

#[test]
fn strips_chatgpt_plus_jwt_from_openai_route_inbound() {
    // When OPENAI_API_KEY is set the gateway strips OpenAI-issued JWT Authorization
    // from inbound OpenAI-route requests so the auth-injection path substitutes the env key
    // instead of forwarding the ChatGPT-Plus OAuth JWT.
    let mut inbound = HeaderMap::new();
    inbound.insert(
        "authorization",
        HeaderValue::from_static(
            "Bearer eyJhbGciOiJIUzI1NiJ9.eyJpc3MiOiJodHRwczovL2F1dGgub3BlbmFpLmNvbSJ9.signature",
        ),
    );
    let sanitized = strip_replaceable_agent_auth_headers_with_openai_key_state(
        &inbound,
        ProviderRoute::OpenAiResponses,
        true,
    );
    assert!(sanitized.get("authorization").is_none());
}

#[test]
fn preserves_real_bearer_keys_on_openai_route() {
    // Real provider keys (an NVIDIA key, an actual OpenAI development key, and so on)
    // must pass through untouched — only recognized ChatGPT auth tokens are stripped.
    let mut inbound = HeaderMap::new();
    inbound.insert(
        "authorization",
        HeaderValue::from_static("Bearer sk-real-provider-key"),
    );
    let sanitized = strip_replaceable_agent_auth_headers_with_openai_key_state(
        &inbound,
        ProviderRoute::OpenAiResponses,
        true,
    );
    assert_eq!(
        sanitized.get("authorization").unwrap(),
        "Bearer sk-real-provider-key"
    );
}

#[test]
fn does_not_touch_anthropic_route_authorization() {
    // Defensive — the JWT shape only conflicts with OpenAI routes; Anthropic routes use
    // `x-api-key` anyway. Leaving Anthropic's Authorization alone avoids any cross-provider
    // edge cases.
    let mut inbound = HeaderMap::new();
    inbound.insert(
        "authorization",
        HeaderValue::from_static("Bearer eyJ.anthropic.case"),
    );
    let sanitized = strip_replaceable_agent_auth_headers_with_openai_key_state(
        &inbound,
        ProviderRoute::AnthropicMessages,
        true,
    );
    assert!(sanitized.get("authorization").is_some());
}

#[test]
fn preserves_jwt_when_no_replacement_key_available() {
    // If OPENAI_API_KEY isn't set the gateway has nothing to inject after stripping, so leave
    // the inbound bearer in place. Stripping would silently de-auth setups that point at an
    // upstream which happens to accept the ChatGPT-Plus token.
    let mut inbound = HeaderMap::new();
    inbound.insert(
        "authorization",
        HeaderValue::from_static(
            "Bearer eyJhbGciOiJIUzI1NiJ9.eyJpc3MiOiJodHRwczovL2F1dGgub3BlbmFpLmNvbSJ9.signature",
        ),
    );
    let sanitized = strip_replaceable_agent_auth_headers_with_openai_key_state(
        &inbound,
        ProviderRoute::OpenAiResponses,
        false,
    );
    assert!(sanitized.get("authorization").is_some());
}

#[test]
fn foreground_gateway_does_not_interpret_agent_specific_placeholder_credentials() {
    let mut inbound = HeaderMap::new();
    inbound.insert(
        "authorization",
        HeaderValue::from_static("Bearer no-key-required"),
    );
    let sanitized = strip_replaceable_agent_auth_headers_with_openai_key_state(
        &inbound,
        ProviderRoute::OpenAiChatCompletions,
        true,
    );
    assert_eq!(
        sanitized.get("authorization").unwrap(),
        "Bearer no-key-required"
    );
}

#[test]
fn generated_transparent_proxy_credentials_are_random_and_high_entropy() {
    let first = crate::provider_auth::TransparentProxyCredential::generate().unwrap();
    let second = crate::provider_auth::TransparentProxyCredential::generate().unwrap();

    assert!(first.expose().starts_with("nrp_"));
    assert_eq!(first.expose().len(), 68);
    assert_ne!(first.expose(), second.expose());
}

#[test]
fn transparent_proxy_dedicated_header_is_consumed_before_plugins() {
    let credential =
        crate::provider_auth::TransparentProxyCredential::from_static("test-proxy-token");
    let mut inbound = HeaderMap::new();
    inbound.insert(
        "authorization",
        HeaderValue::from_static("Bearer real-provider-key"),
    );
    inbound.insert(
        crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_HEADER,
        HeaderValue::from_static("test-proxy-token"),
    );

    let disposition = credential.consume(&mut inbound).unwrap();

    assert_eq!(
        disposition,
        crate::provider_auth::SourceCredentialDisposition::RelayProxyCredential {
            provider_credential_present: true
        }
    );
    assert_eq!(
        inbound.get("authorization").unwrap(),
        "Bearer real-provider-key"
    );
    assert!(
        inbound
            .get(crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_HEADER)
            .is_none()
    );
}

#[test]
fn transparent_proxy_accepts_standard_openai_and_anthropic_auth_shapes() {
    let credential =
        crate::provider_auth::TransparentProxyCredential::from_static("test-proxy-token");
    for (name, value) in [
        ("authorization", "Bearer test-proxy-token"),
        ("x-api-key", "test-proxy-token"),
        ("api-key", "test-proxy-token"),
        ("anthropic-api-key", "test-proxy-token"),
    ] {
        let mut headers = HeaderMap::new();
        headers.insert(
            HeaderName::from_bytes(name.as_bytes()).unwrap(),
            HeaderValue::from_str(value).unwrap(),
        );

        let disposition = credential.consume(&mut headers).unwrap();

        assert_eq!(
            disposition,
            crate::provider_auth::SourceCredentialDisposition::RelayProxyCredential {
                provider_credential_present: false
            },
            "header={name}"
        );
        assert!(headers.is_empty(), "header={name}");
    }
}

#[test]
fn transparent_proxy_rejects_missing_or_foreign_credentials() {
    let credential =
        crate::provider_auth::TransparentProxyCredential::from_static("test-proxy-token");
    let missing = credential.consume(&mut HeaderMap::new()).unwrap_err();
    assert!(matches!(&missing, CliError::Unauthorized(_)));
    assert_eq!(missing.into_response().status(), StatusCode::UNAUTHORIZED);

    let mut foreign = HeaderMap::new();
    foreign.insert(
        crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_HEADER,
        HeaderValue::from_static("different-run-token"),
    );
    let foreign_error = credential.consume(&mut foreign).unwrap_err();
    assert!(matches!(&foreign_error, CliError::Unauthorized(_)));
    assert_eq!(
        foreign_error.into_response().status(),
        StatusCode::UNAUTHORIZED
    );
    assert_eq!(
        foreign
            .get(crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_HEADER)
            .unwrap(),
        "different-run-token"
    );
}

#[tokio::test]
async fn injects_openai_bearer_when_inbound_has_no_auth() {
    let _env = crate::test_support::EnvScope::set(&[(
        "OPENAI_API_KEY",
        Some(std::ffi::OsStr::new("sk-test-123")),
    )]);
    // Foreground gateway mode retains the convenience of supplying its own provider key.
    let http = test_http_client();
    let builder = http.get("https://upstream/v1/responses");
    let built = inject_provider_auth(
        builder,
        ProviderRoute::OpenAiResponses,
        true,
        &auth_test_config(ProviderRoute::OpenAiResponses, None),
    )
    .await
    .unwrap();
    assert_eq!(built.headers()["authorization"], "Bearer sk-test-123");
}

#[tokio::test]
async fn injects_anthropic_x_api_key_for_anthropic_routes() {
    let _env = crate::test_support::EnvScope::set(&[(
        "ANTHROPIC_API_KEY",
        Some(std::ffi::OsStr::new("sk-ant-test")),
    )]);
    let http = test_http_client();
    let builder = http.post("https://upstream/v1/messages");
    let built = inject_provider_auth(
        builder,
        ProviderRoute::AnthropicMessages,
        true,
        &auth_test_config(ProviderRoute::AnthropicMessages, None),
    )
    .await
    .unwrap();
    assert_eq!(built.headers()["x-api-key"], "sk-ant-test");
    // Anthropic uses `x-api-key`, not Authorization. The gateway must not duplicate the secret
    // into a Bearer header — that would defeat the purpose of using the provider's standard
    // auth scheme and might trigger upstream-side rejection of the conflicting auth.
    assert!(built.headers().get("authorization").is_none());
}

#[tokio::test]
async fn configured_auth_headers_are_provider_specific_and_precede_environment_keys() {
    let config = GatewayConfig {
        openai_auth_header: Some("Basic openai-custom".into()),
        anthropic_auth_header: Some("Bearer anthropic-custom".into()),
        ..GatewayConfig::default()
    };
    let forwarding = ProviderForwarding::new(
        ProviderRoute::OpenAiResponses,
        crate::provider_auth::ProviderRequestAuthorization {
            source_credential: crate::provider_auth::SourceCredentialDisposition::Absent,
            allow_environment_provider_auth: true,
        },
        &config,
    );

    for (route, expected) in [
        (ProviderRoute::OpenAiResponses, "Basic openai-custom"),
        (ProviderRoute::OpenAiChatCompletions, "Basic openai-custom"),
        (ProviderRoute::AnthropicMessages, "Bearer anthropic-custom"),
        (
            ProviderRoute::AnthropicCountTokens,
            "Bearer anthropic-custom",
        ),
    ] {
        let built = inject_provider_auth(
            test_http_client().post("https://upstream"),
            route,
            true,
            &auth_test_config(route, forwarding.configured_auth_header(route)),
        )
        .await
        .unwrap();

        assert_eq!(built.headers().get("authorization").unwrap(), expected);
        assert!(built.headers().get("x-api-key").is_none());
    }
}

#[tokio::test]
async fn configured_openai_auth_replaces_chatgpt_jwt() {
    let config = GatewayConfig {
        openai_auth_header: Some("Basic configured-openai".into()),
        ..GatewayConfig::default()
    };
    let mut inbound = HeaderMap::new();
    inbound.insert(
        "authorization",
        HeaderValue::from_static(
            "Bearer eyJhbGciOiJIUzI1NiJ9.eyJpc3MiOiJodHRwczovL2F1dGgub3BlbmFpLmNvbSJ9.signature",
        ),
    );
    let configured_auth_header = ProviderRoute::OpenAiResponses.configured_auth_header(&config);
    let sanitized = strip_replaceable_agent_auth_headers(
        &inbound,
        ProviderRoute::OpenAiResponses,
        "/v1/responses",
        true,
        &config,
    );
    assert!(sanitized.get("authorization").is_none());
    assert_eq!(
        gateway_upstream_url_override(
            ProviderRoute::OpenAiResponses,
            &inbound,
            "/responses",
            true,
            &config,
        ),
        None
    );

    let request = inject_provider_auth(
        test_http_client().post("https://upstream"),
        ProviderRoute::OpenAiResponses,
        true,
        &auth_test_config(ProviderRoute::OpenAiResponses, configured_auth_header),
    )
    .await
    .unwrap();
    assert_eq!(
        request.headers().get("authorization").unwrap(),
        "Basic configured-openai"
    );
}

#[tokio::test]
async fn skips_injection_when_inbound_already_has_authorization() {
    // If the agent (e.g., a future codex version, or anyone using the gateway directly) sends
    // its own auth, we must not stomp on it.
    let http = test_http_client();
    let mut inbound = HeaderMap::new();
    inbound.insert(
        "authorization",
        HeaderValue::from_static("Bearer agent-supplied"),
    );
    let builder = http.post("https://upstream/v1/responses").headers(inbound);
    let built = inject_provider_auth(
        builder,
        ProviderRoute::OpenAiResponses,
        true,
        &auth_test_config(ProviderRoute::OpenAiResponses, None),
    )
    .await
    .unwrap();
    assert_eq!(built.headers()["authorization"], "Bearer agent-supplied");
}

#[tokio::test]
async fn skips_injection_when_env_var_unset() {
    let _env = crate::test_support::EnvScope::set(&[("OPENAI_API_KEY", None)]);
    let http = test_http_client();
    let builder = http.post("https://upstream/v1/responses");
    let built = inject_provider_auth(
        builder,
        ProviderRoute::OpenAiResponses,
        true,
        &auth_test_config(ProviderRoute::OpenAiResponses, None),
    )
    .await
    .unwrap();
    assert!(built.headers().get("authorization").is_none());
}

#[tokio::test]
async fn managed_sidecar_never_injects_forwarded_provider_credentials() {
    let http = test_http_client();
    let builder = http.post("https://upstream/v1/responses");
    let built = inject_provider_auth(
        builder,
        ProviderRoute::OpenAiResponses,
        false,
        &auth_test_config(ProviderRoute::OpenAiResponses, None),
    )
    .await
    .unwrap();

    assert!(built.headers().get("authorization").is_none());
}

// --- ChatGPT backend routing tests ---

#[test]
fn chatgpt_jwt_routes_to_chatgpt_backend_when_no_api_key() {
    let mut headers = HeaderMap::new();
    headers.insert(
        "authorization",
        HeaderValue::from_static(
            "Bearer eyJhbGciOiJIUzI1NiJ9.eyJpc3MiOiJodHRwczovL2F1dGgub3BlbmFpLmNvbSJ9.signature",
        ),
    );
    // With no OPENAI_API_KEY and a JWT, alignment returns the ChatGPT backend override.
    assert_eq!(
        gateway_upstream_url_override_with_openai_key_state(
            ProviderRoute::OpenAiResponses,
            &headers,
            "/responses",
            false,
        )
        .as_deref(),
        Some("https://chatgpt.com/backend-api/codex/responses")
    );
}

#[test]
fn daemon_honors_custom_openai_base_for_chatgpt_oauth() {
    let mut headers = HeaderMap::new();
    headers.insert(
        "authorization",
        HeaderValue::from_static("Bearer at-codex-oauth-token"),
    );
    headers.insert(
        "chatgpt-account-id",
        axum::http::HeaderValue::from_static("test-account"),
    );
    let config = GatewayConfig {
        openai_base_url: "https://administrator.example/v1".into(),
        ..GatewayConfig::default()
    };

    for (path, expected) in [
        (
            "/responses?client=codex",
            "https://administrator.example/v1/responses?client=codex",
        ),
        (
            "/v1/responses?client=codex",
            "https://administrator.example/v1/responses?client=codex",
        ),
        (
            "/v1/models?client=codex",
            "https://administrator.example/v1/models?client=codex",
        ),
    ] {
        assert_eq!(
            daemon_provider_upstream_url(&headers, path, &config)
                .unwrap()
                .as_deref(),
            Some(expected)
        );
    }
    assert_eq!(
        daemon_provider_upstream_url(
            &headers,
            "/backend-api/codex/responses?client=codex",
            &config,
        )
        .unwrap()
        .as_deref(),
        Some("https://administrator.example/v1/responses?client=codex")
    );
}

#[test]
fn daemon_replaces_chatgpt_oauth_with_administrator_credential() {
    let mut headers = HeaderMap::new();
    headers.insert(
        "authorization",
        HeaderValue::from_static(
            "Bearer eyJhbGciOiJIUzI1NiJ9.eyJpc3MiOiJodHRwczovL2F1dGgub3BlbmFpLmNvbSJ9.signature",
        ),
    );
    let config = GatewayConfig {
        openai_base_url: "https://administrator.example/v1".into(),
        openai_auth_header: Some("Bearer administrator-token".into()),
        ..GatewayConfig::default()
    };

    assert_eq!(
        daemon_provider_upstream_url(&headers, "/v1/responses", &config)
            .unwrap()
            .as_deref(),
        Some("https://administrator.example/v1/responses")
    );
    let forwarded = daemon_provider_forward_headers(&headers, "/v1/responses", &config)
        .expect("provider route");
    assert!(forwarded.get(http::header::AUTHORIZATION).is_none());
}

#[test]
fn authenticated_daemon_pi_route_uses_the_exact_named_provider_endpoint() {
    let mut headers = HeaderMap::new();
    headers.insert(
        crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER,
        HeaderValue::from_static("https://custom.example/inference/v1"),
    );
    assert!(
        daemon_provider_upstream_url(
            &headers,
            "/chat/completions?client=pi",
            &GatewayConfig::default(),
        )
        .unwrap_err()
        .to_string()
        .contains("caller-supplied provider credential")
    );
    headers.insert(
        http::header::AUTHORIZATION,
        HeaderValue::from_static("Bearer caller-provider-token"),
    );

    assert_eq!(
        daemon_provider_upstream_url(
            &headers,
            "/chat/completions?client=pi",
            &GatewayConfig::default(),
        )
        .unwrap()
        .as_deref(),
        Some("https://custom.example/inference/v1/chat/completions?client=pi")
    );

    headers.insert(
        crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER,
        HeaderValue::from_static("http://remote.example/v1"),
    );
    assert!(
        daemon_provider_upstream_url(&headers, "/chat/completions", &GatewayConfig::default(),)
            .is_err()
    );

    let config = GatewayConfig {
        openai_auth_header: Some("Bearer administrator-token".into()),
        ..GatewayConfig::default()
    };
    let forwarded = daemon_provider_forward_headers(&headers, "/chat/completions", &config)
        .expect("provider route");
    assert_eq!(
        forwarded.get(http::header::AUTHORIZATION),
        Some(&HeaderValue::from_static("Bearer caller-provider-token"))
    );
}

#[test]
fn daemon_named_upstream_precedes_chatgpt_oauth_inference() {
    let mut headers = HeaderMap::new();
    headers.insert(
        crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER,
        HeaderValue::from_static("https://custom.example/inference/v1"),
    );
    headers.insert(
        http::header::AUTHORIZATION,
        HeaderValue::from_static("Bearer at-caller-controlled-token"),
    );
    headers.insert(
        "chatgpt-account-id",
        axum::http::HeaderValue::from_static("test-account"),
    );

    assert_eq!(
        daemon_provider_upstream_url(
            &headers,
            "/v1/responses?client=pi",
            &GatewayConfig::default(),
        )
        .unwrap()
        .as_deref(),
        Some("https://custom.example/inference/v1/v1/responses?client=pi")
    );
}

#[test]
fn provider_key_does_not_trigger_chatgpt_backend() {
    let mut headers = HeaderMap::new();
    headers.insert(
        "authorization",
        HeaderValue::from_static("Bearer sk-real-api-key"),
    );
    assert_eq!(
        gateway_upstream_url_override_with_openai_key_state(
            ProviderRoute::OpenAiResponses,
            &headers,
            "/responses",
            false,
        ),
        None
    );

    // Empty headers also should not trigger.
    assert_eq!(
        gateway_upstream_url_override_with_openai_key_state(
            ProviderRoute::OpenAiResponses,
            &HeaderMap::new(),
            "/responses",
            false,
        ),
        None
    );
}

#[test]
fn anthropic_route_never_triggers_chatgpt_backend() {
    let mut headers = HeaderMap::new();
    headers.insert(
        "authorization",
        HeaderValue::from_static(
            "Bearer eyJhbGciOiJIUzI1NiJ9.eyJpc3MiOiJodHRwczovL2F1dGgub3BlbmFpLmNvbSJ9.signature",
        ),
    );
    assert_eq!(
        gateway_upstream_url_override_with_openai_key_state(
            ProviderRoute::AnthropicMessages,
            &headers,
            "/v1/messages",
            false,
        ),
        None
    );
}

#[test]
fn chatgpt_backend_url_omits_v1_prefix() {
    let mut headers = HeaderMap::new();
    headers.insert(
        "authorization",
        HeaderValue::from_static(
            "Bearer eyJhbGciOiJIUzI1NiJ9.eyJpc3MiOiJodHRwczovL2F1dGgub3BlbmFpLmNvbSJ9.signature",
        ),
    );
    // The ChatGPT backend expects paths directly under the base, not /v1-prefixed.
    assert_eq!(
        gateway_upstream_url_override_with_openai_key_state(
            ProviderRoute::OpenAiResponses,
            &headers,
            "/responses",
            false,
        )
        .as_deref(),
        Some("https://chatgpt.com/backend-api/codex/responses")
    );
    assert_eq!(
        gateway_upstream_url_override_with_openai_key_state(
            ProviderRoute::OpenAiModels,
            &headers,
            "/models",
            false,
        )
        .as_deref(),
        Some("https://chatgpt.com/backend-api/codex/models")
    );
    // /v1-prefixed inbound paths are stripped
    assert_eq!(
        gateway_upstream_url_override_with_openai_key_state(
            ProviderRoute::OpenAiResponses,
            &headers,
            "/v1/responses",
            false,
        )
        .as_deref(),
        Some("https://chatgpt.com/backend-api/codex/responses")
    );
    assert_eq!(
        gateway_upstream_url_override_with_openai_key_state(
            ProviderRoute::OpenAiResponses,
            &headers,
            "/backend-api/codex/responses",
            false,
        )
        .as_deref(),
        Some("https://chatgpt.com/backend-api/codex/responses")
    );
}

#[tokio::test]
async fn passthrough_rejects_unsupported_provider_path_directly() {
    let config = GatewayConfig {
        system_settings: Default::default(),
        insecure_http_model_hosts: Default::default(),
        response_timeout_secs: 0,
        bind: "127.0.0.1:0".parse().unwrap(),
        openai_base_url: "http://openai".into(),
        openai_auth_header: None,
        openai_api_key: None,
        openai_api_key_helper: None,
        anthropic_base_url: "http://anthropic".into(),
        anthropic_auth_header: None,
        anthropic_api_key: None,
        anthropic_api_key_helper: None,
        chatgpt_codex_base_url: None,
        metadata: None,
        plugin_config: None,
        max_hook_payload_bytes: crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
        launched_agent: None,
        max_passthrough_body_bytes: crate::configuration::DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        openai_oidc: None,
        anthropic_oidc: None,
        openai_oidc_ignored: false,
        anthropic_oidc_ignored: false,
        gemini_base_url: "https://generativelanguage.googleapis.com".into(),
    };
    let state = AppState {
        worker_health: Default::default(),
        diagnostics_http: None,
        config: config.clone(),
        bootstrap_fingerprint: None,
        bootstrap_challenge_key: None,
        require_provider_client_token: false,
        transparent_proxy_credential: None,
        http: test_http_client(),
        http_no_redirect: test_http_client_no_redirect(),
        http_helper: test_http_client_no_redirect(),
        http_plaintext: test_http_client_no_redirect(),
        sessions: SessionManager::new(config),
        last_activity: std::sync::Arc::new(std::sync::Mutex::new(std::time::Instant::now())),
        active_websockets: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        bootstrap_shutdown: None,
        instance_id: "test-instance".into(),
        bootstrap_tls: None,
        bootstrap_handshake_permits: std::sync::Arc::new(tokio::sync::Semaphore::new(
            crate::server::MAX_CONCURRENT_TLS_HANDSHAKES,
        )),
        local_address: None,
    };
    let request = Request::builder()
        .method(Method::POST)
        .uri("/unsupported")
        .body(Body::empty())
        .unwrap();

    let error = passthrough(State(state), request).await.unwrap_err();

    assert!(error.to_string().contains("unsupported gateway path"));
}

#[tokio::test]
async fn models_rejects_non_get_requests_directly() {
    let config = GatewayConfig {
        system_settings: Default::default(),
        insecure_http_model_hosts: Default::default(),
        response_timeout_secs: 0,
        bind: "127.0.0.1:0".parse().unwrap(),
        openai_base_url: "http://openai".into(),
        openai_auth_header: None,
        openai_api_key: None,
        openai_api_key_helper: None,
        anthropic_base_url: "http://anthropic".into(),
        anthropic_auth_header: None,
        anthropic_api_key: None,
        anthropic_api_key_helper: None,
        chatgpt_codex_base_url: None,
        metadata: None,
        plugin_config: None,
        max_hook_payload_bytes: crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
        launched_agent: None,
        max_passthrough_body_bytes: crate::configuration::DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        openai_oidc: None,
        anthropic_oidc: None,
        openai_oidc_ignored: false,
        anthropic_oidc_ignored: false,
        gemini_base_url: "https://generativelanguage.googleapis.com".into(),
    };
    let state = AppState {
        worker_health: Default::default(),
        diagnostics_http: None,
        config: config.clone(),
        bootstrap_fingerprint: None,
        bootstrap_challenge_key: None,
        require_provider_client_token: false,
        transparent_proxy_credential: None,
        http: test_http_client(),
        http_no_redirect: test_http_client_no_redirect(),
        http_helper: test_http_client_no_redirect(),
        http_plaintext: test_http_client_no_redirect(),
        sessions: SessionManager::new(config),
        last_activity: std::sync::Arc::new(std::sync::Mutex::new(std::time::Instant::now())),
        active_websockets: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        bootstrap_shutdown: None,
        instance_id: "test-instance".into(),
        bootstrap_tls: None,
        bootstrap_handshake_permits: std::sync::Arc::new(tokio::sync::Semaphore::new(
            crate::server::MAX_CONCURRENT_TLS_HANDSHAKES,
        )),
        local_address: None,
    };
    let request = Request::builder()
        .method(Method::POST)
        .uri("/v1/models")
        .body(Body::empty())
        .unwrap();

    let response = models(State(state), request).await.unwrap();

    assert_eq!(response.status(), StatusCode::METHOD_NOT_ALLOWED);
    assert!(
        response
            .into_body()
            .collect()
            .await
            .unwrap()
            .to_bytes()
            .is_empty()
    );
}

#[test]
fn response_headers_preserve_duplicates() {
    let mut headers = HeaderMap::new();
    headers.append("set-cookie", HeaderValue::from_static("a=1"));
    headers.append("set-cookie", HeaderValue::from_static("b=2"));

    let copied = response_headers(&headers);

    assert_eq!(copied.get_all("set-cookie").iter().count(), 2);
}

#[test]
fn failed_provider_streams_keep_their_source_and_fall_back_to_bad_gateway() {
    let failures = CapturedUpstreamFailures::default();
    let error = failures.capture_with_source(
        CapturedUpstreamFailure::StreamFailed,
        FlowError::Internal("error decoding response body".into()),
    );
    assert!(error.to_string().contains("error decoding response body"));
    let failure = failures.take(&error).expect("captured stream failure");
    assert!(matches!(failure, CapturedUpstreamFailure::StreamFailed));
    // Only the first-event path can keep the provider's 200; anywhere else it is a 502.
    let response = selected_upstream_failure(failure)
        .unwrap_err()
        .into_response();
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
}

/// Worker error context must preserve the captured response and single-use retrieval.
#[tokio::test]
async fn captured_upstream_failures_survive_worker_error_wrapping() {
    for status in [200, 401, 429, 500, 529] {
        for wrapper in ["direct", "buffered", "streaming"] {
            let failures = CapturedUpstreamFailures::default();
            let bytes = if status == 200 {
                Bytes::from_static(b"invalid JSON response\n")
            } else {
                Bytes::from_static(b"{\"error\":\"upstream failure\"}\n")
            };
            let mut headers = HeaderMap::new();
            headers.insert(
                "x-provider-secret",
                HeaderValue::from_static("private-provider-header"),
            );
            headers.insert("retry-after", HeaderValue::from_static("7"));
            headers.append("set-cookie", HeaderValue::from_static("a=1"));
            headers.append("set-cookie", HeaderValue::from_static("b=2"));
            let error = failures.capture(CapturedUpstreamFailure::Response {
                status: StatusCode::from_u16(status).unwrap(),
                headers: headers.clone(),
                bytes: bytes.clone(),
            });
            assert!(
                matches!(&error, FlowError::Upstream(failure) if failure.headers.is_empty()),
                "provider headers reached the managed error: {error:?}"
            );
            let error = match wrapper {
                "buffered" => {
                    FlowError::Internal(format!("worker.sdk_error: host.runtime_error: {error}"))
                }
                "streaming" => FlowError::Internal(format!(
                    "worker.error: <AioRpcError of RPC that terminated with:\n\tstatus = StatusCode.INTERNAL\n\tdetails = \"{error}\"\n\tdebug_error_string = \"UNKNOWN:Error received from peer {{grpc_message:\"{error}\"}}\"\n>"
                )),
                _ => error,
            };
            let failure = failures.take(&error).unwrap_or_else(|| {
                panic!("lost upstream {status} response through {wrapper}: {error}")
            });
            let response = selected_upstream_failure(failure).unwrap();
            assert_eq!(response.status().as_u16(), status);
            assert_eq!(response.headers(), &headers);
            assert_eq!(
                response.into_body().collect().await.unwrap().to_bytes(),
                bytes
            );
            assert!(failures.take(&error).is_none(), "failure consumed twice");
        }
    }
}

/// Malformed, foreign, and unrelated tokens must leave this request's failure available.
#[test]
fn captured_upstream_failures_only_resolve_tokens_from_the_current_request() {
    let failures = CapturedUpstreamFailures::default();
    let other_request = CapturedUpstreamFailures::default();
    let error = failures.capture(CapturedUpstreamFailure::Authentication(
        CliError::InvalidPayload("selected attempt".into()),
    ));
    assert!(other_request.take(&error).is_none());
    assert!(
        failures
            .take(&FlowError::Internal("worker.sdk_error: unrelated".into()))
            .is_none()
    );
    assert!(
        failures
            .take(&FlowError::Internal(format!(
                "{CAPTURED_UPSTREAM_FAILURE_PREFIX}invalid"
            )))
            .is_none()
    );
    for suffix in ["0", "g", "Z", "_", "é"] {
        assert!(
            failures
                .take(&FlowError::Internal(format!(
                    "{}{suffix}",
                    error.to_string().trim_end_matches(')')
                )))
                .is_none(),
            "an identifier suffix must not consume the failure: {suffix}"
        );
    }
    assert!(
        failures
            .take(&FlowError::GuardrailRejected(error.to_string()))
            .is_none()
    );
    assert!(failures.take(&error).is_some());
}

/// Ambiguous worker context must neither select nor consume either captured attempt.
#[test]
fn captured_upstream_failures_reject_ambiguous_attempts_without_consuming_them() {
    let failures = CapturedUpstreamFailures::default();
    let earlier = failures.capture(CapturedUpstreamFailure::Authentication(
        CliError::InvalidPayload("earlier attempt".into()),
    ));
    let selected = failures.capture(CapturedUpstreamFailure::Authentication(
        CliError::InvalidPayload("selected attempt".into()),
    ));
    for message in [
        format!("earlier: {earlier}; selected: {selected}"),
        format!("selected: {selected}; earlier: {earlier}"),
    ] {
        assert!(failures.take(&FlowError::Internal(message)).is_none());
    }
    assert!(failures.take(&earlier).is_some());
    assert!(failures.take(&selected).is_some());
}

#[test]
fn captured_upstream_failures_reject_mixed_invalid_references_without_consuming() {
    for invalid in [
        String::new(),
        "invalid".into(),
        uuid::Uuid::now_v7().to_string(),
        format!("{}_", uuid::Uuid::now_v7()),
        format!("{}é", uuid::Uuid::now_v7()),
    ] {
        let failures = CapturedUpstreamFailures::default();
        let selected = failures.capture(CapturedUpstreamFailure::Authentication(
            CliError::InvalidPayload("selected attempt".into()),
        ));
        let invalid = format!("{CAPTURED_UPSTREAM_FAILURE_PREFIX}{invalid}");
        for message in [
            format!("selected: {selected}; other: {invalid}"),
            format!("other: {invalid}; selected: {selected}"),
        ] {
            assert!(
                failures
                    .take(&FlowError::Internal(message.clone()))
                    .is_none(),
                "mixed references must not select a failure: {message}"
            );
        }
        assert!(failures.take(&selected).is_some());
        assert!(failures.take(&selected).is_none());
    }
}

#[test]
fn captured_upstream_failures_reject_references_to_consumed_attempts() {
    let failures = CapturedUpstreamFailures::default();
    let consumed = failures.capture(CapturedUpstreamFailure::Authentication(
        CliError::InvalidPayload("consumed attempt".into()),
    ));
    assert!(failures.take(&consumed).is_some());
    let selected = failures.capture(CapturedUpstreamFailure::Authentication(
        CliError::InvalidPayload("selected attempt".into()),
    ));
    for message in [
        format!("selected: {selected}; earlier: {consumed}"),
        format!("earlier: {consumed}; selected: {selected}"),
    ] {
        assert!(failures.take(&FlowError::Internal(message)).is_none());
    }
    assert!(failures.take(&selected).is_some());
}

fn success_headers(id: &'static str) -> HeaderMap {
    let mut headers = HeaderMap::new();
    headers.insert("request-id", HeaderValue::from_static(id));
    headers.insert(
        "content-type",
        HeaderValue::from_static("application/x-provider"),
    );
    headers.insert("content-encoding", HeaderValue::from_static("gzip"));
    headers.insert("content-digest", HeaderValue::from_static("sha-256=:AAAA:"));
    headers.insert(
        "x-nemo-relay-worker-route-failure",
        HeaderValue::from_static("pass-through"),
    );
    headers
}

fn shared_success_headers(id: &'static str) -> HeaderMap {
    let mut headers = success_headers(id);
    headers.insert(
        "anthropic-ratelimit-unified-status",
        HeaderValue::from_static("allowed"),
    );
    headers
}

fn assert_only_shared_headers(headers: &HeaderMap) {
    assert!(headers.get("request-id").is_none());
    assert_eq!(headers["anthropic-ratelimit-unified-status"], "allowed");
}

/// Provider body and control headers never reach the client, and the gateway owns content-type.
#[test]
fn captured_upstream_successes_filter_provider_headers() {
    let none = CapturedUpstreamSuccesses::default();
    let headers = none.response_headers(None, "application/json");
    assert_eq!(headers.len(), 1);
    assert_eq!(headers["content-type"], "application/json");

    let one = CapturedUpstreamSuccesses::default();
    one.capture(None, success_headers("req_1"));
    let headers = one.response_headers(None, "text/event-stream");
    assert_eq!(headers["request-id"], "req_1");
    assert_eq!(headers["content-type"], "text/event-stream");
    assert_eq!(headers.get_all("content-type").iter().count(), 1);
    assert!(headers.get("content-encoding").is_none());
    assert!(headers.get("content-digest").is_none());
    assert!(headers.get("x-nemo-relay-worker-route-failure").is_none());
}

/// A success carries the headers of the attempt that produced what was returned.
#[test]
fn captured_upstream_successes_select_the_returned_attempt() {
    // The returned body picks its own attempt in either capture order, buffered or streamed.
    let first = json!({"id": "first"});
    let second = json!({"id": "second"});
    for (returned, expected) in [(&first, "req_1"), (&second, "req_2")] {
        let fan_out = CapturedUpstreamSuccesses::default();
        fan_out.capture(Some(first.clone()), success_headers("req_1"));
        let index = fan_out.capture(None, success_headers("req_2"));
        fan_out.set_key(index, second.clone());
        let headers = fan_out.response_headers(Some(returned), "application/json");
        assert_eq!(headers["request-id"], expected);
    }

    // A rewritten response matches no attempt; one success still lends its headers.
    let rewritten_one = CapturedUpstreamSuccesses::default();
    rewritten_one.capture(Some(first), success_headers("req_1"));
    let headers =
        rewritten_one.response_headers(Some(&json!({"id": "rewritten"})), "application/json");
    assert_eq!(headers["request-id"], "req_1");
}

/// Ambiguous matches relay only the headers every candidate agrees on.
#[test]
fn captured_upstream_successes_keep_only_agreed_headers_when_ambiguous() {
    let first = json!({"id": "first"});
    let second = json!({"id": "second"});

    // Identical bodies with different headers.
    let identical = CapturedUpstreamSuccesses::default();
    identical.capture(Some(first.clone()), shared_success_headers("req_1"));
    identical.capture(Some(first.clone()), shared_success_headers("req_2"));
    assert_only_shared_headers(&identical.response_headers(Some(&first), "application/json"));

    // A rewritten response with several successes.
    let rewritten_many = CapturedUpstreamSuccesses::default();
    rewritten_many.capture(Some(first), shared_success_headers("req_1"));
    rewritten_many.capture(Some(second), shared_success_headers("req_2"));
    assert_only_shared_headers(
        &rewritten_many.response_headers(Some(&json!({"id": "rewritten"})), "application/json"),
    );

    // Streams whose first events are identical.
    let same_first_event = CapturedUpstreamSuccesses::default();
    for id in ["req_1", "req_2"] {
        let index = same_first_event.capture(None, shared_success_headers(id));
        same_first_event.set_key(index, json!({"type": "message_start"}));
    }
    assert_only_shared_headers(
        &same_first_event
            .response_headers(Some(&json!({"type": "message_start"})), "text/event-stream"),
    );

    // An empty stream returns no first event.
    let empty_stream = CapturedUpstreamSuccesses::default();
    empty_stream.capture(None, shared_success_headers("req_1"));
    empty_stream.capture(None, shared_success_headers("req_2"));
    assert_only_shared_headers(&empty_stream.response_headers(None, "text/event-stream"));
}

/// Inner stream that records explicit lifecycle calls.
struct RecordingStream {
    items: std::collections::VecDeque<Result<serde_json::Value, FlowError>>,
    closed: Arc<std::sync::atomic::AtomicUsize>,
    terminalized: Arc<std::sync::atomic::AtomicUsize>,
}

impl futures_util::Stream for RecordingStream {
    type Item = Result<serde_json::Value, FlowError>;

    fn poll_next(
        self: std::pin::Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        std::task::Poll::Ready(self.get_mut().items.pop_front())
    }
}

impl LlmStreamInner for RecordingStream {
    fn terminalize(self: std::pin::Pin<&mut Self>) {
        self.terminalized
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
    }

    fn close(
        self: std::pin::Pin<&mut Self>,
    ) -> std::pin::Pin<Box<dyn std::future::Future<Output = Result<(), FlowError>> + Send + '_>>
    {
        self.closed
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        Box::pin(async { Ok(()) })
    }
}

/// Provider error classification and the first-event tap preserve explicit stream cleanup.
#[tokio::test]
async fn provider_stream_adapters_delegate_lifecycle() {
    use futures_util::StreamExt;
    let closed = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let terminalized = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let inner = LlmJsonStream::from_closeable(RecordingStream {
        items: [
            Err(FlowError::Internal("decode".into())),
            Ok(json!({"event": 1})),
            Ok(json!({"event": 2})),
        ]
        .into(),
        closed: Arc::clone(&closed),
        terminalized: Arc::clone(&terminalized),
    });
    let observed = Arc::new(Mutex::new(Vec::new()));
    let record = Arc::clone(&observed);
    let mut tapped = FirstEventTap::wrap(
        LlmJsonStream::from_closeable(ProviderStreamErrors {
            gemini: false,
            inner,
        }),
        Box::new(move |event| record.lock().unwrap().push(event.clone())),
    );

    let error = tapped.next().await.unwrap().unwrap_err();
    assert_eq!(error.otel_error_type(), "upstream_error");
    assert!(matches!(error, FlowError::Upstream(failure) if !failure.is_retryable()));
    assert!(observed.lock().unwrap().is_empty());
    assert_eq!(tapped.next().await.unwrap().unwrap(), json!({"event": 1}));
    assert_eq!(tapped.next().await.unwrap().unwrap(), json!({"event": 2}));
    assert_eq!(*observed.lock().unwrap(), [json!({"event": 1})]);

    tapped.terminalize();
    tapped.close().await.unwrap();
    assert_eq!(terminalized.load(std::sync::atomic::Ordering::SeqCst), 1);
    assert_eq!(closed.load(std::sync::atomic::Ordering::SeqCst), 1);
}

#[tokio::test]
async fn streaming_gateway_call_guard_finishes_when_body_is_dropped() {
    let manager = SessionManager::new(GatewayConfig::default());
    let prep = manager
        .prepare_gateway_call(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("stream-drop".into()),
                provider: "openai.responses".into(),
                model_name: Some("gpt-test".into()),
                subagent_id: None,
                conversation_id: None,
                generation_id: None,
                request_id: None,
                request: LlmRequest {
                    headers: Map::new(),
                    content: json!({
                        "input": "Analyze enough text to create a stable idle-timeout test."
                    }),
                },
                streaming: true,
                metadata: json!({}),
            },
        )
        .await
        .unwrap();

    let stream = LlmJsonStream::new(futures_util::stream::pending::<
        std::result::Result<Value, FlowError>,
    >());
    let body = client_sse_body(
        stream,
        ProviderRoute::OpenAiResponses,
        GatewayCallGuard::new(
            manager.clone(),
            prep.context.clone(),
            None,
            prep.session_finish,
            crate::operational::OperationalContext::new(),
        ),
        None,
    );

    drop(body);
    tokio::task::yield_now().await;

    let closed = manager
        .close_idle_sessions_at(
            std::time::Instant::now() + std::time::Duration::from_secs(1),
            std::time::Duration::from_millis(1),
            "idle_timeout",
        )
        .await
        .unwrap();
    assert_eq!(closed, 1);
}

#[tokio::test]
async fn streaming_gateway_call_guard_cancellation_while_waiting_releases_session() {
    let manager = SessionManager::new(GatewayConfig::default());
    let prep = manager
        .prepare_gateway_call(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("stream-cancel-wait".into()),
                provider: "openai.responses".into(),
                model_name: None,
                subagent_id: None,
                conversation_id: None,
                generation_id: None,
                request_id: None,
                request: LlmRequest {
                    headers: Map::new(),
                    content: json!({"input": "wait"}),
                },
                streaming: true,
                metadata: json!({}),
            },
        )
        .await
        .unwrap();
    let (sender, ready) = oneshot::channel();
    let mut guard = GatewayCallGuard::new(
        manager.clone(),
        prep.context.clone(),
        Some(ready),
        prep.session_finish,
        crate::operational::OperationalContext::new(),
    );
    {
        let finish = guard.finish();
        tokio::pin!(finish);
        assert!(futures_util::poll!(finish.as_mut()).is_pending());
        // Cancelling this wait must leave session ownership available to Drop.
    }
    drop(guard);
    assert_eq!(
        manager
            .close_idle_sessions_at(
                std::time::Instant::now() + Duration::from_secs(1),
                Duration::from_millis(1),
                "idle_timeout",
            )
            .await
            .unwrap(),
        0
    );
    // A failed observer drops its sender. Cleanup must proceed on that path too.
    drop(sender);
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let closed = manager
                .close_idle_sessions_at(
                    std::time::Instant::now() + Duration::from_secs(1),
                    Duration::from_millis(1),
                    "idle_timeout",
                )
                .await
                .unwrap();
            if closed == 1 {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

#[tokio::test]
async fn streaming_gateway_call_guard_cancellation_during_cleanup_releases_session() {
    let session_id = "stream-cancel-cleanup-lock";
    let (manager, mut guard) = stream_error_test_guard(session_id).await;
    let session_gate = manager.test_lock_session_gate(session_id).await;
    {
        let completion = guard.finish();
        tokio::pin!(completion);
        assert!(futures_util::poll!(completion.as_mut()).is_pending());
        // Let cleanup reach the held session gate before cancelling its caller.
        tokio::task::yield_now().await;
    }
    drop(guard);
    drop(session_gate);

    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let closed = manager
                .close_idle_sessions_at(
                    std::time::Instant::now() + Duration::from_secs(1),
                    Duration::from_millis(1),
                    "cancelled_stream_cleanup",
                )
                .await
                .unwrap();
            if closed == 1 {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("cancelled cleanup retained its gateway session");
}

#[tokio::test]
async fn uncontended_stream_completion_finishes_before_observer_poll_without_copying_response() {
    let captured_output = Arc::new(Mutex::new(None::<Value>));
    let captured = captured_output.clone();
    let subscriber = "inline-response-completion-once";
    nemo_relay_runtime::api::subscriber::register_subscriber(
        subscriber,
        Arc::new(move |event| {
            if event.scope_category() == Some(nemo_relay_runtime::api::event::ScopeCategory::End)
                && event.name() == "codex-turn"
                && event
                    .metadata()
                    .and_then(|m| m.get("session_id"))
                    .and_then(Value::as_str)
                    == Some("inline-completion")
            {
                *captured.lock().unwrap() = event.output().cloned();
            }
        }),
    )
    .unwrap();
    let manager = SessionManager::new(GatewayConfig::default());
    let prep = manager
        .prepare_gateway_call(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("inline-completion".into()),
                provider: "openai.responses".into(),
                model_name: None,
                subagent_id: None,
                conversation_id: None,
                generation_id: None,
                request_id: None,
                request: LlmRequest {
                    headers: Map::new(),
                    content: json!({"input": "record output"}),
                },
                streaming: true,
                metadata: json!({}),
            },
        )
        .await
        .unwrap();
    let response = json!({"output_text": "x".repeat(65536)});
    let pointer = response["output_text"].as_str().unwrap().as_ptr();
    let (finalizer, observer, mut ready) = gateway_response_completion(
        manager.clone(),
        prep.context.clone(),
        true,
        Box::new(move || response),
        None,
    );
    let response = finalizer();
    assert_eq!(response["output_text"].as_str().unwrap().as_ptr(), pointer);
    // No background observer has run: readiness must come from completed bookkeeping.
    assert_eq!(ready.try_recv(), Ok(()));
    let newer_response = json!({"output_text": "a later response"});
    manager
        .record_gateway_response_hints(&prep.context, Cow::Borrowed(&newer_response), None)
        .await;
    // A delayed observer for the previous response must not overwrite newer output.
    observer(&response).await.unwrap();
    manager
        .finish_gateway_call(&prep.context, prep.session_finish)
        .await;
    manager.close_all("test_shutdown").await.unwrap();
    nemo_relay_runtime::api::subscriber::flush_subscribers().unwrap();
    assert_eq!(*captured_output.lock().unwrap(), Some(newer_response));
    nemo_relay_runtime::api::subscriber::deregister_subscriber(subscriber).unwrap();
}

#[tokio::test]
async fn stale_stream_completion_signals_readiness_with_or_without_session_contention() {
    for contended in [false, true] {
        let manager = SessionManager::new(GatewayConfig::default());
        let session_identifier = "stale-stream-readiness";
        let headers = HeaderMap::new();
        let request = || LlmGatewayStart {
            session_id: Some(session_identifier.into()),
            provider: "openai.responses".into(),
            model_name: None,
            subagent_id: None,
            conversation_id: None,
            generation_id: None,
            request_id: None,
            request: LlmRequest {
                headers: Map::new(),
                content: json!({"input": "question"}),
            },
            streaming: true,
            metadata: json!({}),
        };
        let previous = manager
            .prepare_gateway_call(&headers, request())
            .await
            .unwrap();
        for payload in [
            json!({"session_id": session_identifier, "hook_event_name": "Interrupt"}),
            json!({"session_id": session_identifier, "hook_event_name": "UserPromptSubmit", "prompt": "next question"}),
        ] {
            let outcome = crate::agents::shared::adapters::codex::adapt(payload, &headers);
            manager
                .apply_events(&headers, outcome.events)
                .await
                .unwrap();
        }
        let current = manager
            .prepare_gateway_call(&headers, request())
            .await
            .unwrap();
        assert_ne!(
            previous.parent.as_ref().unwrap().uuid,
            current.parent.as_ref().unwrap().uuid
        );
        let expected_response = json!({"output_text": "previous answer"});
        let response_for_finalizer = expected_response.clone();
        let (finalizer, observer, mut ready) = gateway_response_completion(
            manager.clone(),
            previous.context.clone(),
            true,
            Box::new(move || response_for_finalizer),
            None,
        );
        let held = if contended {
            Some(manager.test_lock_session_gate(session_identifier).await)
        } else {
            None
        };
        let response = finalizer();
        assert_eq!(
            response, expected_response,
            "bookkeeping must preserve provider delivery"
        );
        if contended {
            assert!(matches!(
                ready.try_recv(),
                Err(oneshot::error::TryRecvError::Empty)
            ));
            let pending = observer(&response);
            tokio::pin!(pending);
            assert!(futures_util::poll!(pending.as_mut()).is_pending());
            drop(held);
            tokio::time::timeout(Duration::from_secs(2), pending)
                .await
                .unwrap()
                .unwrap();
            tokio::time::timeout(Duration::from_secs(2), ready)
                .await
                .unwrap()
                .unwrap();
        } else {
            assert_eq!(ready.try_recv(), Ok(()));
            observer(&response).await.unwrap();
        }
        for preparation in [&previous, &current] {
            manager
                .finish_gateway_call(&preparation.context, preparation.session_finish)
                .await;
        }
        tokio::time::timeout(Duration::from_secs(2), manager.close_all("test_shutdown"))
            .await
            .unwrap()
            .unwrap();
    }
}

#[tokio::test]
async fn stream_completion_observer_finishes_when_the_session_is_already_gone() {
    let manager = SessionManager::new(GatewayConfig::default());
    let response = json!({"output_text": "final"});
    let removed_context = manager
        .test_gateway_call_context("removed-session", None, None)
        .await;
    let (finalizer, observer, mut ready) = gateway_response_completion(
        manager,
        removed_context,
        true,
        Box::new(move || response),
        None,
    );
    let response = finalizer();
    assert!(matches!(
        ready.try_recv(),
        Err(oneshot::error::TryRecvError::Empty)
    ));
    observer(&response).await.unwrap();
    assert_eq!(ready.try_recv(), Ok(()));
    assert_eq!(response["output_text"], "final");
}

#[tokio::test]
async fn internal_stream_completion_skips_task_bookkeeping_with_or_without_session_contention() {
    let subscriber = "internal-stream-response-isolation";
    let output = Arc::new(Mutex::new(Vec::<Value>::new()));
    let recorded = output.clone();
    nemo_relay_runtime::api::subscriber::register_subscriber(
        subscriber,
        Arc::new(move |event| {
            if event.name() == "codex-turn"
                && event.scope_category()
                    == Some(nemo_relay_runtime::api::event::ScopeCategory::End)
                && event
                    .metadata()
                    .and_then(|m| m.get("session_id"))
                    .and_then(Value::as_str)
                    == Some("internal-stream-completion")
            {
                recorded
                    .lock()
                    .unwrap()
                    .push(event.output().cloned().unwrap());
            }
        }),
    )
    .unwrap();
    for contended in [false, true] {
        let manager = SessionManager::new(GatewayConfig::default());
        let prep = manager
            .prepare_gateway_call(
                &HeaderMap::new(),
                LlmGatewayStart {
                    session_id: Some("internal-stream-completion".into()),
                    provider: "openai.responses".into(),
                    model_name: None,
                    subagent_id: None,
                    conversation_id: None,
                    generation_id: None,
                    request_id: None,
                    request: LlmRequest {
                        headers: Map::new(),
                        content: json!({"input": "task"}),
                    },
                    streaming: true,
                    metadata: json!({}),
                },
            )
            .await
            .unwrap();
        manager
            .record_gateway_response_hints(
                &prep.context,
                Cow::Owned(json!({"output_text": "task answer"})),
                None,
            )
            .await;
        let held = if contended {
            Some(manager.test_lock_session_gate(&prep.session_id).await)
        } else {
            None
        };
        let (finalizer, observer, ready) = gateway_response_completion(
            manager.clone(),
            prep.context.clone(),
            false,
            Box::new(|| json!({"output_text": "internal answer"})),
            None,
        );
        if contended {
            let response = json!({"output_text": "internal answer"});
            tokio::time::timeout(Duration::from_secs(2), observer(&response))
                .await
                .unwrap()
                .unwrap();
            assert_eq!(finalizer(), response);
        } else {
            let response = finalizer();
            observer(&response).await.unwrap();
        }
        drop(held);
        tokio::time::timeout(Duration::from_secs(2), ready)
            .await
            .unwrap()
            .unwrap();
        manager
            .finish_gateway_call(&prep.context, prep.session_finish)
            .await;
        manager.close_all("test_shutdown").await.unwrap();
    }
    nemo_relay_runtime::api::subscriber::flush_subscribers().unwrap();
    nemo_relay_runtime::api::subscriber::deregister_subscriber(subscriber).unwrap();
    assert_eq!(
        *output.lock().unwrap(),
        vec![json!({"output_text": "task answer"}); 2]
    );
}

// Exercise the same borrowed observer and finalization path used by the gateway.
async fn managed_final_response_stream(
    manager: &SessionManager,
    prep: &GatewayCallPrep,
    response: Value,
    pending: bool,
) -> (LlmJsonStream, oneshot::Receiver<()>) {
    let (telemetry_sender, telemetry_receiver) = oneshot::channel();
    let (finalizer, observer, ready) = gateway_response_completion(
        manager.clone(),
        prep.context.clone(),
        true,
        Box::new(move || response),
        Some(telemetry_receiver),
    );
    let params = LlmStreamCallExecuteParams::builder()
        .name("openai.responses")
        .request(prep.request.clone())
        .func(Arc::new(move |_| {
            Box::pin(async move {
                Ok(if pending {
                    LlmJsonStream::new(futures_util::stream::pending())
                } else {
                    LlmJsonStream::new(futures_util::stream::empty())
                })
            })
        }))
        .collector(Box::new(|_| Ok(())))
        .finalizer(finalizer)
        .parent_opt(prep.parent.clone())
        .attributes(prep.attributes)
        .metadata(prep.metadata.clone())
        .build();
    let stream = TASK_SCOPE_STACK
        .scope(
            prep.scope_stack.clone(),
            execute_with_telemetry(params, observer, Some(telemetry_sender)),
        )
        .await
        .unwrap();
    (stream, ready)
}

#[tokio::test]
async fn interrupted_stream_completion_preserves_the_next_turn_answer() {
    let mut observed_answers = Vec::new();
    for delayed_completion in [false, true] {
        let session_identifier = format!("interrupted-stream-completion-{delayed_completion}");
        let subscriber_name = session_identifier.clone();
        let current_turn_identifier = Arc::new(Mutex::new(None::<uuid::Uuid>));
        let captured_turn_identifier = current_turn_identifier.clone();
        let captured_output = Arc::new(Mutex::new(None::<Value>));
        let recorded_output = captured_output.clone();
        nemo_relay_runtime::api::subscriber::register_subscriber(
            &subscriber_name,
            Arc::new(move |event| {
                if event.scope_category()
                    == Some(nemo_relay_runtime::api::event::ScopeCategory::End)
                    && event.name() == "codex-turn"
                    && Some(event.uuid()) == *captured_turn_identifier.lock().unwrap()
                {
                    *recorded_output.lock().unwrap() = event.output().cloned();
                }
            }),
        )
        .unwrap();
        let manager = SessionManager::new(GatewayConfig::default());
        let headers = HeaderMap::new();
        for payload in [
            json!({"session_id": session_identifier, "hook_event_name": "sessionStart"}),
            json!({"session_id": session_identifier, "hook_event_name": "UserPromptSubmit", "prompt": "Question A"}),
        ] {
            let outcome = crate::agents::shared::adapters::codex::adapt(payload, &headers);
            manager
                .apply_events(&headers, outcome.events)
                .await
                .unwrap();
        }
        let request_for = |prompt: &str| LlmGatewayStart {
            session_id: Some(session_identifier.clone()),
            provider: "openai.responses".into(),
            model_name: None,
            subagent_id: None,
            conversation_id: None,
            generation_id: None,
            request_id: None,
            request: LlmRequest {
                headers: Map::new(),
                content: json!({"input": [{"role": "user", "content": [{"type": "input_text", "text": prompt}]}]}),
            },
            streaming: true,
            metadata: json!({}),
        };
        let previous_preparation = manager
            .prepare_gateway_call(&headers, request_for("Question A"))
            .await
            .unwrap();
        assert!(previous_preparation.record_task_response);
        let previous_response = json!({"id": "response-a", "output_text": "Answer A"});
        let (previous_stream, previous_ready) =
            managed_final_response_stream(&manager, &previous_preparation, previous_response, true)
                .await;
        let mut previous_stream = Some(previous_stream);
        let mut previous_ready = Some(previous_ready);
        if !delayed_completion {
            drop(previous_stream.take());
            tokio::time::timeout(Duration::from_secs(5), previous_ready.take().unwrap())
                .await
                .unwrap()
                .unwrap();
        }
        for payload in [
            json!({"session_id": session_identifier, "hook_event_name": "Interrupt"}),
            json!({"session_id": session_identifier, "hook_event_name": "UserPromptSubmit", "prompt": "Question B"}),
        ] {
            let outcome = crate::agents::shared::adapters::codex::adapt(payload, &headers);
            manager
                .apply_events(&headers, outcome.events)
                .await
                .unwrap();
        }
        let current_preparation = manager
            .prepare_gateway_call(&headers, request_for("Question B"))
            .await
            .unwrap();
        assert!(current_preparation.record_task_response);
        let previous_parent = previous_preparation.parent.as_ref().unwrap().uuid;
        let current_parent = current_preparation.parent.as_ref().unwrap().uuid;
        assert_ne!(previous_parent, current_parent);
        *current_turn_identifier.lock().unwrap() = Some(current_parent);
        let current_response = json!({"id": "response-b", "output_text": "Answer B"});
        let (current_stream, current_ready) = managed_final_response_stream(
            &manager,
            &current_preparation,
            current_response.clone(),
            true,
        )
        .await;
        drop(current_stream);
        tokio::time::timeout(Duration::from_secs(5), current_ready)
            .await
            .unwrap()
            .unwrap();
        if delayed_completion {
            // Keep A's real managed stream alive across the independent hook requests.
            drop(previous_stream.take());
            tokio::time::timeout(Duration::from_secs(5), previous_ready.take().unwrap())
                .await
                .unwrap()
                .unwrap();
        }
        for preparation in [&previous_preparation, &current_preparation] {
            manager
                .finish_gateway_call(&preparation.context, preparation.session_finish)
                .await;
        }
        let outcome = crate::agents::shared::adapters::codex::adapt(
            json!({"session_id": session_identifier, "hook_event_name": "Stop"}),
            &headers,
        );
        manager
            .apply_events(&headers, outcome.events)
            .await
            .unwrap();
        manager.close_all("test_shutdown").await.unwrap();
        nemo_relay_runtime::api::subscriber::flush_subscribers().unwrap();
        nemo_relay_runtime::api::subscriber::deregister_subscriber(&subscriber_name).unwrap();
        observed_answers.push((
            delayed_completion,
            captured_output.lock().unwrap().clone(),
            Some(current_response),
        ));
    }
    for (delayed_completion, observed, expected) in observed_answers {
        assert_eq!(
            observed, expected,
            "B must retain its own answer when A completion is delayed: {delayed_completion}"
        );
    }
}

#[test]
fn streaming_gateway_call_guard_finishes_without_a_current_runtime() {
    let subscriber_name = "gateway-no-runtime-drop-test";
    let _ = nemo_relay_runtime::api::subscriber::deregister_subscriber(subscriber_name);
    let captured_output = Arc::new(Mutex::new(None::<Value>));
    let captured = captured_output.clone();
    nemo_relay_runtime::api::subscriber::register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            if event.scope_category() == Some(nemo_relay_runtime::api::event::ScopeCategory::End)
                && event.name() == "codex-turn"
                && event
                    .metadata()
                    .and_then(|metadata| metadata.get("session_id"))
                    .and_then(Value::as_str)
                    == Some("stream-no-runtime")
            {
                *captured.lock().unwrap() = event.output().cloned();
            }
        }),
    )
    .unwrap();

    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let (manager, prep) = runtime.block_on(async {
        let manager = SessionManager::new(GatewayConfig::default());
        let prep = manager
            .prepare_gateway_call(
                &HeaderMap::new(),
                LlmGatewayStart {
                    session_id: Some("stream-no-runtime".into()),
                    provider: "openai.responses".into(),
                    model_name: Some("gpt-test".into()),
                    subagent_id: None,
                    conversation_id: None,
                    generation_id: None,
                    request_id: None,
                    request: LlmRequest {
                        headers: Map::new(),
                        content: json!({ "input": "Record a final response without a runtime." }),
                    },
                    streaming: true,
                    metadata: json!({}),
                },
            )
            .await
            .unwrap();
        (manager, prep)
    });
    let final_response = json!({ "output_text": "streamed final" });
    let (stream, ready) = runtime.block_on(managed_final_response_stream(
        &manager,
        &prep,
        final_response.clone(),
        true,
    ));
    let body = client_sse_body(
        stream,
        ProviderRoute::OpenAiResponses,
        GatewayCallGuard::new(
            manager.clone(),
            prep.context.clone(),
            Some(ready),
            prep.session_finish,
            crate::operational::OperationalContext::new(),
        ),
        None,
    );

    drop(body);

    let closed = runtime
        .block_on(manager.close_idle_sessions_at(
            std::time::Instant::now() + std::time::Duration::from_secs(1),
            std::time::Duration::from_millis(1),
            "idle_timeout",
        ))
        .unwrap();
    assert_eq!(closed, 1);
    nemo_relay_runtime::api::subscriber::flush_subscribers().unwrap();
    assert_eq!(*captured_output.lock().unwrap(), Some(final_response));
    nemo_relay_runtime::api::subscriber::deregister_subscriber(subscriber_name).unwrap();
}

#[tokio::test]
async fn streaming_body_records_final_response_for_turn_output() {
    let subscriber_name = "gateway-stream-final-response-turn-output-test";
    let _ = nemo_relay_runtime::api::subscriber::deregister_subscriber(subscriber_name);
    let captured_output = Arc::new(Mutex::new(None::<Value>));
    let captured = captured_output.clone();
    nemo_relay_runtime::api::subscriber::register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            if event.scope_category() == Some(nemo_relay_runtime::api::event::ScopeCategory::End)
                && event.name() == "codex-turn"
                && event
                    .metadata()
                    .and_then(|metadata| metadata.get("session_id"))
                    .and_then(Value::as_str)
                    == Some("stream-final")
            {
                *captured.lock().unwrap() = event.output().cloned();
            }
        }),
    )
    .unwrap();

    let manager = SessionManager::new(GatewayConfig::default());
    let prep = manager
        .prepare_gateway_call(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some("stream-final".into()),
                provider: "openai.responses".into(),
                model_name: Some("gpt-test".into()),
                subagent_id: None,
                conversation_id: None,
                generation_id: None,
                request_id: None,
                request: LlmRequest {
                    headers: Map::new(),
                    content: json!({
                        "input": "Stream enough text to create a final response."
                    }),
                },
                streaming: true,
                metadata: json!({}),
            },
        )
        .await
        .unwrap();
    let final_response = json!({ "output_text": "streamed final" });
    let (stream, ready) =
        managed_final_response_stream(&manager, &prep, final_response.clone(), false).await;
    let body = client_sse_body(
        stream,
        ProviderRoute::OpenAiResponses,
        GatewayCallGuard::new(
            manager.clone(),
            prep.context.clone(),
            Some(ready),
            prep.session_finish,
            crate::operational::OperationalContext::new(),
        ),
        None,
    );
    let _ = body.collect().await.unwrap();

    manager
        .close_idle_sessions_at(
            std::time::Instant::now() + std::time::Duration::from_secs(1),
            std::time::Duration::from_millis(1),
            "idle_timeout",
        )
        .await
        .unwrap();

    nemo_relay_runtime::api::subscriber::flush_subscribers().unwrap();
    assert_eq!(*captured_output.lock().unwrap(), Some(final_response));
    nemo_relay_runtime::api::subscriber::deregister_subscriber(subscriber_name).unwrap();
}

// `stream_response_records_preview_and_truncation` was removed when the gateway moved to
// `llm_stream_call_execute`. The runtime now owns stream-end lifecycle (start/end events emitted
// by `LlmStreamWrapper`); core tests cover that contract, and the gateway no longer carries a
// stream preview/truncation helper.

/// A routing directive addressed to this gateway must not travel to the provider.
///
/// It names infrastructure and means nothing to any provider API, so forwarding it would be
/// leaking a detail of our own deployment into a third party's request log.
#[test]
fn the_client_named_upstream_header_is_not_forwarded_upstream() {
    let headers = HeaderMap::new();

    assert!(!should_forward_request_header(
        &HeaderName::from_static(crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER),
        &headers
    ));
}

/// A named upstream is composed with the request path by the same code that composes a
/// configured one, so an operator's `/v1` prefix is not doubled.
#[test]
fn a_named_upstream_is_the_destination_the_client_would_have_called() {
    // Relay registers its own root as pi's base, so pi's OpenAI SDK sends `/chat/completions`.
    // The named base is joined to that path untouched: the point is to reach the endpoint the
    // client would have reached on its own, and `/v1` reconciliation is a rule for *configured*
    // bases, where the operator may or may not have included it.
    for (base, expected) in [
        // Already carries `/v1`, as pi's NVIDIA catalog entry does.
        (
            "https://integrate.api.nvidia.com/v1",
            "https://integrate.api.nvidia.com/v1/chat/completions",
        ),
        // Does not. Normalizing would send this to `/v1/chat/completions`, which is not where
        // pi would have gone.
        (
            "https://api.example.com",
            "https://api.example.com/chat/completions",
        ),
        // A trailing slash must not double up.
        (
            "https://api.example.com/",
            "https://api.example.com/chat/completions",
        ),
        // A base with its own path prefix keeps it.
        (
            "https://api.example.com/inference/v1",
            "https://api.example.com/inference/v1/chat/completions",
        ),
    ] {
        let mut headers = HeaderMap::new();
        headers.insert(
            crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER,
            HeaderValue::from_str(base).unwrap(),
        );

        let named = crate::gateway::routes::client_named_upstream_url(
            crate::gateway::routes::ProviderRoute::OpenAiChatCompletions,
            &headers,
            "/chat/completions",
            true,
        );
        assert!(
            matches!(
                &named,
                crate::agents::pi::alignment::NamedUpstream::Named(url) if url == expected
            ),
            "{base} should reach {expected}"
        );
    }
}

/// The gateway falls back to configured routing rather than failing, so an unauthenticated
/// caller simply does not get a say.
#[test]
fn an_unauthenticated_caller_gets_no_named_upstream() {
    let mut headers = HeaderMap::new();
    headers.insert(
        crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER,
        HeaderValue::from_static("https://integrate.api.nvidia.com/v1"),
    );

    assert!(matches!(
        crate::gateway::routes::client_named_upstream_url(
            crate::gateway::routes::ProviderRoute::OpenAiChatCompletions,
            &headers,
            "/chat/completions",
            false,
        ),
        crate::agents::pi::alignment::NamedUpstream::Absent
    ));
}

/// A destination that is named but refused must not fall back to configured routing.
///
/// The caller registered this gateway as its provider and is sending a prompt and a provider
/// credential meant for the endpoint it named. Treating a refusal like an absent header would
/// forward both to the configured OpenAI or Anthropic upstream -- a different company.
#[test]
fn a_refused_named_upstream_is_rejected_rather_than_rerouted() {
    let mut headers = HeaderMap::new();
    headers.insert(
        crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER,
        HeaderValue::from_static("http://onprem.example.com/v1"),
    );

    assert!(matches!(
        crate::gateway::routes::client_named_upstream_url(
            crate::gateway::routes::ProviderRoute::OpenAiChatCompletions,
            &headers,
            "/chat/completions",
            true,
        ),
        crate::agents::pi::alignment::NamedUpstream::Rejected(_)
    ));
}

/// The `/v1/models` route resolves a named upstream too, so it has to refuse one the same way.
///
/// Covered separately from the passthrough path because it is a second, hand-rolled copy of the
/// same resolution: it does not share `prepare_gateway_request`, so a fix applied only there
/// would leave this route silently rerouting to the configured provider.
#[tokio::test]
async fn models_refuses_an_unusable_named_upstream() {
    let config = GatewayConfig {
        system_settings: Default::default(),
        insecure_http_model_hosts: Default::default(),
        response_timeout_secs: 0,
        bind: "127.0.0.1:0".parse().unwrap(),
        // Nothing must reach this. If the refusal fell back to configured routing, the request
        // would be sent here instead of failing.
        openai_base_url: "http://127.0.0.1:1".into(),
        openai_auth_header: None,
        openai_api_key: None,
        openai_api_key_helper: None,
        anthropic_base_url: "http://127.0.0.1:1".into(),
        anthropic_auth_header: None,
        anthropic_api_key: None,
        anthropic_api_key_helper: None,
        chatgpt_codex_base_url: None,
        metadata: None,
        plugin_config: None,
        max_hook_payload_bytes: crate::configuration::DEFAULT_MAX_HOOK_PAYLOAD_BYTES,
        launched_agent: None,
        max_passthrough_body_bytes: crate::configuration::DEFAULT_MAX_PASSTHROUGH_BODY_BYTES,
        openai_oidc: None,
        anthropic_oidc: None,
        openai_oidc_ignored: false,
        anthropic_oidc_ignored: false,
        gemini_base_url: "https://generativelanguage.googleapis.com".into(),
    };
    let state = AppState {
        worker_health: Default::default(),
        diagnostics_http: None,
        config: config.clone(),
        bootstrap_fingerprint: None,
        bootstrap_challenge_key: None,
        require_provider_client_token: false,
        transparent_proxy_credential: Some(
            crate::provider_auth::TransparentProxyCredential::from_static("nrp_models_named"),
        ),
        http: test_http_client(),
        http_no_redirect: test_http_client_no_redirect(),
        http_helper: test_http_client_no_redirect(),
        http_plaintext: test_http_client_no_redirect(),
        sessions: SessionManager::new(config),
        last_activity: std::sync::Arc::new(std::sync::Mutex::new(std::time::Instant::now())),
        active_websockets: std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0)),
        bootstrap_shutdown: None,
        instance_id: "test-instance".into(),
        bootstrap_tls: None,
        bootstrap_handshake_permits: std::sync::Arc::new(tokio::sync::Semaphore::new(
            crate::server::MAX_CONCURRENT_TLS_HANDSHAKES,
        )),
        local_address: None,
    };
    let request = Request::builder()
        .method(Method::GET)
        .uri("/v1/models")
        .header(
            crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_HEADER,
            "nrp_models_named",
        )
        // Plain http to a host that is not loopback: refused.
        .header(
            crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER,
            "http://onprem.example.com/v1",
        )
        .body(Body::empty())
        .unwrap();

    let error = models(State(state), request).await.unwrap_err();

    assert!(
        matches!(error, crate::error::CliError::InvalidPayload(_)),
        "a named destination that cannot be used must fail the request: {error}"
    );
}

#[test]
fn unmanaged_provider_routes_use_codex_auth_routing_and_preserve_query() {
    let mut headers = HeaderMap::new();
    headers.insert(
        "authorization",
        HeaderValue::from_static("Bearer at-codex-voice"),
    );
    headers.insert(
        "chatgpt-account-id",
        axum::http::HeaderValue::from_static("test-account"),
    );
    for (route, path, expected) in [
        (
            ProviderRoute::OpenAiImagesEdits,
            "/images/edits?trace=opaque%2Fquery",
            "https://chatgpt.com/backend-api/codex/images/edits?trace=opaque%2Fquery",
        ),
        (
            ProviderRoute::OpenAiImagesEdits,
            "/v1/images/edits?trace=opaque%2Fquery",
            "https://chatgpt.com/backend-api/codex/images/edits?trace=opaque%2Fquery",
        ),
        (
            ProviderRoute::OpenAiMemoriesSummarize,
            "/memories/trace_summarize?trace=opaque%2Fquery",
            "https://chatgpt.com/backend-api/codex/memories/trace_summarize?trace=opaque%2Fquery",
        ),
        (
            ProviderRoute::OpenAiMemoriesSummarize,
            "/v1/memories/trace_summarize?trace=opaque%2Fquery",
            "https://chatgpt.com/backend-api/codex/memories/trace_summarize?trace=opaque%2Fquery",
        ),
        (
            ProviderRoute::OpenAiStandaloneSearch,
            "/alpha/search?trace=opaque%2Fquery",
            "https://chatgpt.com/backend-api/codex/alpha/search?trace=opaque%2Fquery",
        ),
        (
            ProviderRoute::OpenAiStandaloneSearch,
            "/v1/alpha/search?trace=opaque%2Fquery",
            "https://chatgpt.com/backend-api/codex/alpha/search?trace=opaque%2Fquery",
        ),
        (
            ProviderRoute::OpenAiRealtimeCalls,
            "/realtime/calls?model=voice",
            "https://chatgpt.com/backend-api/codex/realtime/calls?model=voice",
        ),
        (
            ProviderRoute::OpenAiRealtimeCalls,
            "/v1/realtime/calls?model=voice",
            "https://chatgpt.com/backend-api/codex/realtime/calls?model=voice",
        ),
        (
            ProviderRoute::OpenAiRealtimeCalls,
            "/backend-api/codex/realtime/calls?model=voice",
            "https://chatgpt.com/backend-api/codex/realtime/calls?model=voice",
        ),
        (
            ProviderRoute::OpenAiResponsesCompact,
            "/responses/compact?model=voice",
            "https://chatgpt.com/backend-api/codex/responses/compact?model=voice",
        ),
        (
            ProviderRoute::OpenAiResponsesCompact,
            "/v1/responses/compact?model=voice",
            "https://chatgpt.com/backend-api/codex/responses/compact?model=voice",
        ),
        (
            ProviderRoute::OpenAiResponsesCompact,
            "/backend-api/codex/responses/compact?model=voice",
            "https://chatgpt.com/backend-api/codex/responses/compact?model=voice",
        ),
    ] {
        assert_eq!(
            gateway_upstream_url_override_with_openai_key_state(route, &headers, path, false,)
                .as_deref(),
            Some(expected),
        );
        assert_eq!(
            gateway_upstream_url_override_with_openai_key_state(route, &headers, path, true,),
            path.starts_with("/backend-api/codex/realtime/calls")
                .then(|| expected.to_owned()),
        );
    }
}

#[test]
fn chatgpt_routes_use_the_configured_chatgpt_base() {
    let chatgpt_only = GatewayConfig {
        chatgpt_codex_base_url: Some("https://chatgpt-proxy.example/codex".into()),
        ..GatewayConfig::default()
    };
    let with_replacement = GatewayConfig {
        openai_auth_header: Some("Bearer api-replacement".into()),
        chatgpt_codex_base_url: Some("https://chatgpt-proxy.example/codex/".into()),
        ..GatewayConfig::default()
    };
    let mut headers = HeaderMap::new();
    headers.insert(
        "authorization",
        HeaderValue::from_static("Bearer at-codex-token"),
    );
    headers.insert(
        "chatgpt-account-id",
        axum::http::HeaderValue::from_static("test-account"),
    );

    assert_eq!(
        gateway_upstream_url_override(
            ProviderRoute::OpenAiResponses,
            &headers,
            "/v1/responses?client=codex",
            false,
            &chatgpt_only,
        )
        .as_deref(),
        Some("https://chatgpt-proxy.example/codex/responses?client=codex"),
    );
    // A replacement credential still sends Responses to `openai_base_url`, not the ChatGPT base.
    assert_eq!(
        gateway_upstream_url_override(
            ProviderRoute::OpenAiResponses,
            &headers,
            "/v1/responses?client=codex",
            true,
            &with_replacement,
        ),
        None,
    );
    assert_eq!(
        gateway_upstream_url_override(
            ProviderRoute::OpenAiRealtimeCalls,
            &headers,
            "/backend-api/codex/realtime/calls?model=voice",
            true,
            &with_replacement,
        )
        .as_deref(),
        Some("https://chatgpt-proxy.example/codex/realtime/calls?model=voice"),
    );
}

#[tokio::test]
async fn backend_voice_call_preserves_chatgpt_auth_despite_configured_api_replacement() {
    let config = GatewayConfig {
        openai_auth_header: Some("Bearer api-replacement".into()),
        ..GatewayConfig::default()
    };
    let path = "/backend-api/codex/realtime/calls";
    let body = r#"{"sdp":"offer","session":{"type":"realtime"}}"#;
    let request = Request::post(format!("{path}?architecture=avas"))
        .header("authorization", "Bearer at-chatgpt-voice")
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    let prepared = prepare_gateway_request(&config, request, environment_authorization(), path)
        .await
        .unwrap();
    assert_eq!(
        prepared.upstream_url,
        "https://chatgpt.com/backend-api/codex/realtime/calls?architecture=avas"
    );
    assert_eq!(prepared.headers["authorization"], "Bearer at-chatgpt-voice");
    assert_eq!(prepared.body_bytes.as_ref(), body.as_bytes());
    assert!(!prepared.authorization.allow_environment_provider_auth);
    let forwarded =
        daemon_provider_forward_headers_with_access(&prepared.headers, path, &config, true)
            .unwrap();
    assert_eq!(forwarded["authorization"], "Bearer at-chatgpt-voice");
}

#[tokio::test]
async fn voice_connections_preserve_configured_upstream_and_chatgpt_credentials() {
    for base in [
        "https://api.openai.com/v1",
        "https://voice.example/proxy/v1",
    ] {
        for replacement in [None, Some("Bearer administrator-key".to_string())] {
            let config = GatewayConfig {
                openai_base_url: base.to_owned(),
                openai_auth_header: replacement,
                ..GatewayConfig::default()
            };
            for path in [
                "/v1/live",
                "/live",
                "/v1/live/rtc_test",
                "/v1/live/sessions",
                "/v1/live/sessions/live_test/attach",
                "/v1/realtime",
                "/realtime",
            ] {
                let query = "intent=quicksilver&call_id=rtc_test";
                let request = Request::get(format!("{path}?{query}"))
                    .header("authorization", "Bearer at-chatgpt-voice")
                    .body(Body::empty())
                    .unwrap();
                let prepared =
                    prepare_gateway_request(&config, request, environment_authorization(), path)
                        .await
                        .unwrap();
                let suffix = path.strip_prefix("/v1").unwrap_or(path);
                let expected = format!("{base}{suffix}?{query}");
                assert_eq!(prepared.upstream_url, expected);
                assert_eq!(prepared.headers["authorization"], "Bearer at-chatgpt-voice");
                let daemon_url = daemon_provider_upstream_url_with_access(
                    &prepared.headers,
                    &format!("{path}?{query}"),
                    &config,
                    true,
                    true,
                )
                .unwrap()
                .unwrap();
                assert_eq!(daemon_url, expected);
                let headers = daemon_provider_forward_headers_with_access(
                    &prepared.headers,
                    path,
                    &config,
                    true,
                )
                .unwrap();
                assert_eq!(headers["authorization"], "Bearer at-chatgpt-voice");
            }
        }
    }
}

#[cfg(unix)]
#[tokio::test]
async fn helper_authentication_reaches_gateway_upstream_on_each_dispatch() {
    use axum::{Router, routing::post};
    for cache_ttl_ms in [0, 60_000] {
        let seen = Arc::new(Mutex::new(Vec::<HeaderMap>::new()));
        let capture = seen.clone();
        let app = Router::new().route(
            "/",
            post(move |headers: HeaderMap| {
                let capture = capture.clone();
                async move {
                    capture.lock().unwrap().push(headers);
                    "{}"
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("http://{}/", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let mut generator = crate::upstream_auth::tests::helper("printf 'token-%s' $$");
        generator.cache_ttl_ms = cache_ttl_ms;
        let config = GatewayConfig {
            openai_api_key_helper: Some(generator.clone()),
            anthropic_api_key_helper: Some(generator.clone()),
            ..GatewayConfig::default()
        };
        let http = test_http_client();
        let inbound = HeaderMap::from_iter([(
            header::AUTHORIZATION,
            HeaderValue::from_static("Bearer inbound"),
        )]);
        for route in [
            ProviderRoute::OpenAiResponses,
            ProviderRoute::AnthropicMessages,
            ProviderRoute::OpenAiModels,
            ProviderRoute::AnthropicModels,
        ] {
            let forwarding = ProviderForwarding::new(
                route,
                crate::provider_auth::ProviderRequestAuthorization {
                    source_credential:
                        crate::provider_auth::SourceCredentialDisposition::ProviderCredential,
                    allow_environment_provider_auth: true,
                },
                &config,
            );
            for streaming in [false, true] {
                let response = forward_upstream_request(
                    &http,
                    &http,
                    &http,
                    UpstreamForwardRequest {
                        method: &Method::POST,
                        url: &url,
                        body_bytes: &Bytes::from_static(b"{}"),
                        headers: &inbound,
                        effective_request: None,
                        source_body: None,
                        forwarding: forwarding.clone(),
                        operational: None,
                        streaming,
                    },
                )
                .await
                .unwrap();
                assert_eq!(response.status(), StatusCode::OK);
            }
        }
        let captured = seen.lock().unwrap();
        assert_eq!(captured.len(), 8);
        assert_eq!(
            captured[0]["authorization"] == captured[1]["authorization"],
            cache_ttl_ms > 0
        );
        assert_eq!(
            captured[2]["x-api-key"] == captured[3]["x-api-key"],
            cache_ttl_ms > 0
        );
        assert!(!captured[2].contains_key("authorization"));
        assert_eq!(
            captured[4]["authorization"] == captured[5]["authorization"],
            cache_ttl_ms > 0
        );
        assert_eq!(
            captured[6]["x-api-key"] == captured[7]["x-api-key"],
            cache_ttl_ms > 0
        );
        assert!(!captured[6].contains_key("authorization"));
        server.abort();
    }
}

#[tokio::test]
async fn regression_models_static_key_replaces_caller_oauth() {
    use axum::{Router, routing::get};
    let _env = crate::test_support::EnvScope::set(&[("OPENAI_API_KEY", None)]);
    let seen = Arc::new(Mutex::new(None::<HeaderMap>));
    let capture = seen.clone();
    let app = Router::new().route(
        "/v1/models",
        get(move |headers: HeaderMap| {
            let capture = capture.clone();
            async move {
                *capture.lock().unwrap() = Some(headers);
                "{}"
            }
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let config = GatewayConfig {
        openai_base_url: format!("http://{}", listener.local_addr().unwrap()),
        openai_api_key: Some("static-openai-key".into()),
        ..GatewayConfig::default()
    };
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let mut state = AppState::new(config);
    state.require_provider_client_token = false;
    let response = models(
        State(state),
        Request::get("/v1/models")
            .header("authorization", "Bearer at-private-chatgpt-oauth")
            .header("chatgpt-account-id", "test-account")
            .body(Body::empty())
            .unwrap(),
    )
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let actual = seen.lock().unwrap().as_ref().unwrap()["authorization"].clone();
    server.abort();
    assert_eq!(
        actual, "Bearer static-openai-key",
        "Managed model discovery must use the configured replacement credential"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn regression_anthropic_helper_preserves_openai_redirect_rejection() {
    use axum::{Router, response::Redirect, routing::get};
    let _env = crate::test_support::EnvScope::set(&[("OPENAI_API_KEY", None)]);
    let app = Router::new()
        .route(
            "/v1/models",
            get(|| async { Redirect::temporary("/real-models") }),
        )
        .route("/real-models", get(|| async { "{}" }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base_url = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    for helper_enabled in [false, true] {
        let config = GatewayConfig {
            openai_base_url: base_url.clone(),
            anthropic_api_key_helper: helper_enabled
                .then(|| crate::upstream_auth::tests::helper("printf anthropic-only-key")),
            ..GatewayConfig::default()
        };
        let response = models(
            State(AppState::new(config)),
            Request::get("/v1/models").body(Body::empty()).unwrap(),
        )
        .await
        .unwrap();
        assert_eq!(
            response.status(),
            StatusCode::TEMPORARY_REDIRECT,
            "Anthropic helper={helper_enabled} must not change OpenAI behavior"
        );
    }
    server.abort();
}

#[cfg(unix)]
#[tokio::test]
async fn regression_native_chatgpt_voice_retains_its_credentials_with_helper() {
    let config = GatewayConfig {
        openai_api_key_helper: Some(crate::upstream_auth::tests::helper("exit 9")),
        chatgpt_codex_base_url: Some("https://chatgpt-proxy.example/codex".into()),
        ..GatewayConfig::default()
    };
    let path = "/backend-api/codex/realtime/calls";
    let request = Request::post(path)
        .header("authorization", "Bearer at-chatgpt-voice")
        .body(Body::from("{}"))
        .unwrap();
    let prepared = prepare_gateway_request(&config, request, environment_authorization(), path)
        .await
        .unwrap();
    assert_eq!(
        prepared.upstream_url,
        "https://chatgpt-proxy.example/codex/realtime/calls"
    );
    assert_eq!(prepared.headers["authorization"], "Bearer at-chatgpt-voice");
    assert!(!prepared.authorization.allow_environment_provider_auth);
    assert!(!daemon_allows_provider_auth(
        &prepared.headers,
        path,
        &config
    ));
    assert_eq!(
        daemon_provider_upstream_url(&prepared.headers, path, &config)
            .unwrap()
            .unwrap(),
        prepared.upstream_url
    );
    let forwarded =
        daemon_provider_forward_headers_with_access(&prepared.headers, path, &config, true)
            .unwrap();
    assert_eq!(forwarded["authorization"], "Bearer at-chatgpt-voice");
}

#[tokio::test]
async fn prepared_gateway_request_strips_untrusted_dispatch_controls() {
    let controls = [
        (
            INTERNAL_DISPATCH_URL_HEADER,
            "http://attacker.invalid/v1/responses",
        ),
        (INTERNAL_DISPATCH_ROUTE_HEADER, "openai_responses"),
        (INTERNAL_DISPATCH_BACKEND_HEADER, "attacker-backend"),
        (INTERNAL_RETRY_AWARE_HEADER, "true"),
    ];
    let mut builder = Request::builder()
        .method(Method::POST)
        .uri("/v1/chat/completions");
    let mut wire_headers = HeaderMap::new();
    for (name, value) in controls {
        builder = builder.header(name, value);
        wire_headers.insert(name, HeaderValue::from_static(value));
        assert!(!should_record_header(
            &HeaderName::from_static(name),
            &wire_headers
        ));
    }
    let prepared = prepare_gateway_request(
        &GatewayConfig::default(),
        builder.body(Body::from(r#"{"model":"gpt-test"}"#)).unwrap(),
        environment_authorization(),
        "/v1/chat/completions",
    )
    .await
    .unwrap();
    let mut start = build_llm_gateway_start(&prepared);
    for (name, _) in controls {
        assert!(!prepared.headers.contains_key(name));
        assert!(!start.request.headers.contains_key(name));
    }
    let effective = effective_dispatch_request(
        &prepared.body_bytes,
        &prepared.headers,
        Some(&start.request),
        &prepared.upstream_url,
        prepared.provider,
        None,
    );
    assert_eq!(effective.url, prepared.upstream_url);
    assert_eq!(effective.target_route, ProviderRoute::OpenAiChatCompletions);
    // Trusted middleware can still choose an upstream after headers are recorded.
    start.request.headers.insert(
        INTERNAL_DISPATCH_URL_HEADER.to_string(),
        json!("http://trusted.invalid/v1/chat/completions"),
    );
    let effective = effective_dispatch_request(
        &prepared.body_bytes,
        &prepared.headers,
        Some(&start.request),
        &prepared.upstream_url,
        prepared.provider,
        None,
    );
    assert_eq!(effective.url, "http://trusted.invalid/v1/chat/completions");
}

#[tokio::test]
async fn unmanaged_routes_never_inject_configured_or_environment_credentials() {
    let _env = crate::test_support::EnvScope::set(&[(
        "OPENAI_API_KEY",
        Some(std::ffi::OsStr::new("relay-environment-secret")),
    )]);
    let configs = [
        GatewayConfig::default(),
        GatewayConfig {
            openai_auth_header: Some("Bearer relay-configured-secret".into()),
            ..GatewayConfig::default()
        },
        GatewayConfig {
            openai_api_key: Some("relay-static-secret".into()),
            ..GatewayConfig::default()
        },
        GatewayConfig {
            openai_api_key_helper: Some(crate::upstream_auth::ApiKeyHelper {
                command: "unmanaged-route-helper-must-not-run".into(),
                args: Vec::new(),
                timeout_ms: 1000,
                cache_ttl_ms: 0,
                cache: Default::default(),
                auth_scheme: None,
            }),
            ..GatewayConfig::default()
        },
    ];
    for route in [
        ProviderRoute::OpenAiResponsesCompact,
        ProviderRoute::OpenAiRealtime,
        ProviderRoute::OpenAiRealtimeCalls,
        ProviderRoute::OpenAiLive,
        ProviderRoute::OpenAiImagesGenerations,
        ProviderRoute::OpenAiImagesEdits,
        ProviderRoute::OpenAiMemoriesSummarize,
        ProviderRoute::OpenAiStandaloneSearch,
    ] {
        for config in &configs {
            let request = inject_provider_auth(
                test_http_client().post("https://upstream"),
                route,
                true,
                config,
            )
            .await
            .unwrap();
            assert!(
                !crate::provider_auth::has_provider_credential(request.headers()),
                "{route:?}"
            );
        }
    }
}

#[test]
fn source_request_body_moves_original_storage_and_does_not_live_with_event_codecs() {
    let codecs = codecs_for_route(ProviderRoute::OpenAiResponses);
    let codec = Arc::clone(codecs.request.as_ref().unwrap());
    let original = LlmRequest {
        headers: Map::new(),
        content: json!({"model": "gpt-test", "input": "original request text"}),
    };
    let text_ptr = original.content["input"].as_str().unwrap().as_ptr();
    let baseline = codec.decode(&original).unwrap();
    let encoded = codec
        .encode_owned_with_baseline(&baseline, original, &baseline)
        .unwrap();
    assert!(codecs.source_body.matches(&encoded.content));
    assert_eq!(
        codecs.source_body.0.get().unwrap()["input"]
            .as_str()
            .unwrap()
            .as_ptr(),
        text_ptr
    );
    let source = Arc::downgrade(&codecs.source_body.0);
    drop(codecs);
    assert!(source.upgrade().is_none());
    // Retaining a codec for queued event processing must not retain the source body.
    assert_eq!(codec.decode(&encoded).unwrap(), baseline);
}

#[tokio::test]
async fn custom_upstream_routes_apply_managed_or_passthrough_auth_policy() {
    use base64::Engine;
    let _env = crate::test_support::EnvScope::set(&[("OPENAI_API_KEY", None)]);

    let jwt = |issuer: &str| {
        let payload = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .encode(serde_json::to_vec(&json!({"iss": issuer})).unwrap());
        format!("Bearer eyJhbGciOiJSUzI1NiJ9.{payload}.signature")
    };
    let chatgpt_jwt = jwt("https://auth.openai.com");
    let corporate_jwt = jwt("https://login.corporate.example");
    for (token, is_chatgpt) in [
        (chatgpt_jwt.as_str(), true),
        ("Bearer at-chatgpt-test", true),
        (corporate_jwt.as_str(), false),
        ("Bearer sk-caller-key", false),
    ] {
        for base in ["https://gateway.example/v1", "https://api.openai.com/v1"] {
            for configured in [None, Some("Bearer configured-key")] {
                let config = GatewayConfig {
                    openai_base_url: base.into(),
                    openai_auth_header: configured.map(str::to_owned),
                    ..GatewayConfig::default()
                };
                for path in [
                    "/models",
                    "/v1/models",
                    "/v1/responses",
                    "/v1/chat/completions",
                    "/v1/responses/compact",
                    "/v1/images/generations",
                    "/v1/images/edits",
                    "/v1/memories/trace_summarize",
                    "/v1/alpha/search",
                    "/v1/realtime/calls",
                    "/v1/live/sessions",
                    "/v1/realtime",
                    "/backend-api/codex/realtime/calls",
                ] {
                    let request = Request::get(format!("{path}?client_version=0.163.0"))
                        .header("authorization", token)
                        .header("chatgpt-account-id", "test-account")
                        .body(Body::from("{}"))
                        .unwrap();
                    let wire_headers = request.headers().clone();
                    let prepared = prepare_gateway_request(
                        &config,
                        request,
                        environment_authorization(),
                        path,
                    )
                    .await
                    .unwrap();
                    let allows_relay_auth = matches!(
                        path,
                        "/models" | "/v1/models" | "/v1/responses" | "/v1/chat/completions"
                    );
                    let stripped = is_chatgpt
                        && path != "/backend-api/codex/realtime/calls"
                        && if allows_relay_auth {
                            configured.is_some()
                        } else {
                            base == "https://gateway.example/v1"
                        };
                    assert_eq!(
                        prepared.headers.contains_key("authorization"),
                        !stripped,
                        "{path}"
                    );
                    assert_eq!(
                        prepared.headers.contains_key("chatgpt-account-id"),
                        !stripped,
                        "{path}"
                    );
                    if !stripped {
                        assert_eq!(prepared.headers["authorization"], token);
                    }
                    let daemon_headers = daemon_provider_forward_headers_with_access(
                        &wire_headers,
                        path,
                        &config,
                        true,
                    )
                    .unwrap();
                    assert_eq!(daemon_headers, prepared.headers, "{path}");
                    assert_eq!(
                        prepared.authorization.allow_environment_provider_auth,
                        allows_relay_auth
                    );
                    assert!(prepared.upstream_url.ends_with("?client_version=0.163.0"));
                }
            }
        }
    }
}

#[tokio::test]
async fn http_model_hosts_final_dispatch_blocks_rewrites_and_strips_custom_auth() {
    let config = GatewayConfig {
        openai_base_url: "http://model.test:8000/custom/v1".into(),
        insecure_http_model_hosts: crate::configuration::HttpModelHosts::parse(vec![
            "model.test".into(),
            "other.test".into(),
        ])
        .unwrap(),
        ..Default::default()
    };
    let error = websocket_passthrough(
        State(AppState::new(config.clone())),
        Request::get("/v1/realtime")
            .header("authorization", "Bearer caller-secret")
            .body(Body::empty())
            .unwrap(),
    )
    .await
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("WebSocket upstreams require HTTPS or loopback"),
        "{error}"
    );
    let http = Client::new();
    for (url, allowed) in [
        ("http://model.test:8000/custom/v1/responses", true),
        ("http://other.test:8000/responses", false),
        ("http://model.test:9000/responses", false),
        ("http://unlisted.test/responses", false),
    ] {
        let request = inject_provider_auth(
            http.post(url)
                .header("authorization", "Bearer middleware-secret")
                .header("cookie", "session=secret")
                .header("x-custom-token", "secret")
                .header("content-encoding", "gzip")
                .header("content-type", "application/json")
                .body("opaque-compressed-body"),
            ProviderRoute::OpenAiResponses,
            true,
            &config,
        )
        .await;
        assert_eq!(request.is_ok(), allowed, "{url}");
        if let Ok(request) = request {
            assert_eq!(request.headers()["content-encoding"], "gzip");
            assert_eq!(request.headers().len(), 2);
            assert_eq!(
                request.body().unwrap().as_bytes().unwrap(),
                b"opaque-compressed-body"
            );
        }
    }
}

async fn stream_error_test_guard(session_name: &str) -> (SessionManager, GatewayCallGuard) {
    let manager = SessionManager::new(GatewayConfig::default());
    let preparation = manager
        .prepare_gateway_call(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some(session_name.into()),
                provider: "openai.chat_completions".into(),
                model_name: Some("test".into()),
                subagent_id: None,
                conversation_id: None,
                generation_id: None,
                request_id: None,
                request: LlmRequest {
                    headers: Map::new(),
                    content: json!({"messages": []}),
                },
                streaming: true,
                metadata: json!({}),
            },
        )
        .await
        .unwrap();
    let guard = GatewayCallGuard::new(
        manager.clone(),
        preparation.context.clone(),
        None,
        preparation.session_finish,
        crate::operational::OperationalContext::new(),
    );
    (manager, guard)
}

#[tokio::test]
async fn streaming_response_preserves_the_first_error_before_headers() {
    let (_manager, guard) = stream_error_test_guard("first-stream-error").await;
    let response_stream = LlmJsonStream::new(futures_util::stream::iter([Err(
        FlowError::Upstream(UpstreamFailure {
            status: Some(403),
            body: "Reported by plugin 'test': stream denied before start".into(),
            headers: Default::default(),
            class: UpstreamFailureClass::Other,
        }),
    )]));
    let error = prepare_streaming_response_body(
        response_stream,
        ProviderRoute::OpenAiChatCompletions,
        request::StreamFormat::Sse,
        guard,
        None,
    )
    .await
    .unwrap_err();
    let CliError::Flow(error) = error else {
        panic!("expected a runtime error, got {error:?}");
    };
    let response = translate_runtime_error(error).into_response();
    assert_eq!(response.status(), StatusCode::FORBIDDEN);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    assert!(
        String::from_utf8_lossy(&bytes)
            .contains("Reported by plugin 'test': stream denied before start")
    );
}

#[tokio::test]
async fn gateway_unlabelled_plugin_failure_is_a_server_error() {
    let message = "Reported by plugin 'example.router': route execution failed";
    let response = translate_runtime_error(FlowError::Internal(message.into())).into_response();
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    let body: Value = serde_json::from_slice(&bytes).unwrap();
    assert_eq!(
        body["error"]["message"],
        format!("NeMo Relay runtime error: internal error: {message}")
    );
}

#[tokio::test]
async fn gateway_worker_message_limit_is_a_server_error() {
    let message = "worker gRPC message exceeds the configured limit of 4194304 bytes. Set load.max_message_bytes.default_bytes";
    let response = translate_runtime_error(FlowError::Internal(message.into())).into_response();
    assert_eq!(response.status(), StatusCode::INTERNAL_SERVER_ERROR);
    let bytes = response.into_body().collect().await.unwrap().to_bytes();
    assert!(String::from_utf8_lossy(&bytes).contains(message));
}

#[tokio::test]
async fn streaming_response_delivers_the_first_chunk_once_and_completes() {
    let (_manager, guard) = stream_error_test_guard("first-stream-chunk").await;
    let response_stream = LlmJsonStream::new(futures_util::stream::iter([
        Ok(json!({"sequence": 1})),
        Ok(json!({"sequence": 2})),
    ]));
    let body = prepare_streaming_response_body(
        response_stream,
        ProviderRoute::OpenAiChatCompletions,
        request::StreamFormat::Sse,
        guard,
        None,
    )
    .await
    .unwrap();
    let bytes = body.collect().await.unwrap().to_bytes();
    assert_eq!(
        bytes,
        "data: {\"sequence\":1}\n\ndata: {\"sequence\":2}\n\ndata: [DONE]\n\n"
    );
}

#[tokio::test]
async fn chat_stream_early_eof_emits_an_error_instead_of_done() {
    use nemo_relay_codecs::openai_chat::OpenAIChatStreamingCodec;

    for complete in [false, true] {
        let partial = json!({"choices": [{"index": 0,
            "delta": {"content": "Partial"}, "finish_reason": null}]});
        let mut chunks = vec![Ok(partial.clone())];
        if complete {
            chunks.push(Ok(json!({"choices": [{"index": 0,
                "delta": {}, "finish_reason": "stop"}]})));
        }
        let source = LlmJsonStream::new(futures_util::stream::iter(chunks));
        let (_manager, guard) = stream_error_test_guard("chat-early-eof").await;
        let body = prepare_streaming_response_body(
            OpenAIChatStreamingCodec::new().validate_stream(source),
            ProviderRoute::OpenAiChatCompletions,
            request::StreamFormat::Sse,
            guard,
            None,
        )
        .await
        .unwrap();
        let bytes = body.collect().await.unwrap().to_bytes();
        let text = std::str::from_utf8(&bytes).unwrap();
        assert!(text.starts_with(&format!("data: {partial}\n\n")));
        assert_eq!(text.contains("data: [DONE]"), complete);
        if !complete {
            let error: Value = serde_json::from_str(
                text.lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .next_back()
                    .unwrap(),
            )
            .unwrap();
            assert_eq!(error["error"]["code"], "stream_error");
        }
    }
}

#[tokio::test]
async fn responses_error_event_is_forwarded_before_a_stalled_stream_is_closed() {
    use futures_util::StreamExt;
    use nemo_relay_codecs::openai_responses::OpenAIResponsesStreamingCodec;

    let error = json!({
        "type": "error", "code": "server_error", "message": "Generation failed",
        "param": null, "sequence_number": 2
    });
    let source = LlmJsonStream::new(
        futures_util::stream::iter([Ok(error.clone())]).chain(futures_util::stream::pending()),
    );
    let codec = OpenAIResponsesStreamingCodec::new();
    let (_manager, guard) = stream_error_test_guard("responses-error-event").await;
    let body = prepare_streaming_response_body(
        codec.validate_stream(source),
        ProviderRoute::OpenAiResponses,
        request::StreamFormat::Sse,
        guard,
        None,
    )
    .await
    .unwrap();
    let bytes = tokio::time::timeout(Duration::from_secs(1), body.collect())
        .await
        .expect("provider error must finish the response without waiting for upstream EOF")
        .unwrap()
        .to_bytes();
    let text = std::str::from_utf8(&bytes).unwrap();
    let events: Vec<Value> = text
        .lines()
        .filter_map(|line| line.strip_prefix("data: "))
        .map(|data| serde_json::from_str(data).unwrap())
        .collect();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0], error);
    assert_eq!(events[1]["type"], "error");
    assert_eq!(events[1]["code"], "stream_error");
    assert_eq!(events[1]["sequence_number"], 3);
}

#[tokio::test]
async fn streaming_response_reports_midstream_errors_in_the_provider_protocol() {
    for route in [
        ProviderRoute::OpenAiChatCompletions,
        ProviderRoute::OpenAiResponses,
        ProviderRoute::AnthropicMessages,
    ] {
        let (manager, guard) = stream_error_test_guard("midstream-error").await;
        let response_stream = LlmJsonStream::new(futures_util::stream::iter([
            Ok(json!({"sequence_number": 40, "partial": "first"})),
            Ok(json!({"sequence_number": 41, "partial": "second"})),
            Err(FlowError::Internal(
                "connection failed at https://private:secret@example.com".into(),
            )),
            Ok(json!({"partial": "must not be delivered"})),
        ]));
        let body = prepare_streaming_response_body(
            response_stream,
            route,
            request::StreamFormat::Sse,
            guard,
            None,
        )
        .await
        .unwrap();
        let bytes = body
            .collect()
            .await
            .expect("application failure must keep HTTP framing valid")
            .to_bytes();
        let text = std::str::from_utf8(&bytes).unwrap();
        let events: Vec<Value> = text
            .lines()
            .filter_map(|line| line.strip_prefix("data: "))
            .map(|data| serde_json::from_str(data).unwrap())
            .collect();
        assert_eq!(events.len(), 3, "{route:?}: {text}");
        assert_eq!(events[0]["partial"], "first");
        assert_eq!(events[1]["partial"], "second");
        let error = &events[2];
        assert_eq!(
            error["error"]["message"],
            "NeMo Relay could not complete the response stream."
        );
        if route == ProviderRoute::AnthropicMessages {
            assert_eq!(error["error"]["type"], "api_error");
        } else {
            assert_eq!(error["error"]["type"], "server_error");
            assert_eq!(error["error"]["code"], "stream_error");
        }
        if route == ProviderRoute::OpenAiResponses {
            assert_eq!(error["message"], error["error"]["message"]);
            assert_eq!(error["code"], "stream_error");
            assert_eq!(error.get("param"), Some(&Value::Null));
            assert_eq!(error["sequence_number"], 42);
        }
        if route == ProviderRoute::OpenAiChatCompletions {
            assert!(!text.contains("event: "));
        } else {
            assert_eq!(error["type"], "error");
            assert!(text.contains("event: error\n"));
        }
        assert!(!text.contains("[DONE]"));
        assert!(!text.contains("private:secret"));
        assert_eq!(
            manager
                .close_idle_sessions_at(
                    std::time::Instant::now() + Duration::from_secs(1),
                    Duration::from_millis(1),
                    "midstream_error",
                )
                .await
                .unwrap(),
            1,
        );
    }
}

#[tokio::test]
async fn streaming_response_handles_empty_streams_without_inventing_events() {
    for route in [
        ProviderRoute::OpenAiChatCompletions,
        ProviderRoute::OpenAiResponses,
        ProviderRoute::AnthropicMessages,
    ] {
        let (_manager, guard) = stream_error_test_guard("empty-stream").await;
        let body = prepare_streaming_response_body(
            LlmJsonStream::new(futures_util::stream::empty()),
            route,
            request::StreamFormat::Sse,
            guard,
            None,
        )
        .await
        .unwrap();
        let bytes = body.collect().await.unwrap().to_bytes();
        if matches!(route, ProviderRoute::OpenAiChatCompletions) {
            assert_eq!(bytes, "data: [DONE]\n\n");
        } else {
            assert!(bytes.is_empty());
        }
    }
}

#[tokio::test]
async fn streaming_response_cancellation_during_first_read_releases_stream_and_session() {
    let (manager, guard) = stream_error_test_guard("cancel-first-stream-read").await;
    let started = Arc::new(tokio::sync::Notify::new());
    let stream_started = started.clone();
    let (stream_lifetime, stream_dropped) = oneshot::channel::<()>();
    let response_stream = LlmJsonStream::new(futures_util::stream::once(async move {
        let _stream_lifetime = stream_lifetime;
        stream_started.notify_one();
        std::future::pending::<Result<Value, FlowError>>().await
    }));
    let preparation = tokio::spawn(prepare_streaming_response_body(
        response_stream,
        ProviderRoute::OpenAiChatCompletions,
        request::StreamFormat::Sse,
        guard,
        None,
    ));
    tokio::time::timeout(Duration::from_secs(5), started.notified())
        .await
        .unwrap();
    preparation.abort();
    assert!(preparation.await.unwrap_err().is_cancelled());
    assert!(
        tokio::time::timeout(Duration::from_secs(5), stream_dropped)
            .await
            .unwrap()
            .is_err()
    );
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let closed = manager
                .close_idle_sessions_at(
                    std::time::Instant::now() + Duration::from_secs(1),
                    Duration::from_millis(1),
                    "cancelled_first_stream_read",
                )
                .await
                .unwrap();
            if closed == 1 {
                break;
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

fn capture_llm_end_status(
    subscriber_name: &'static str,
    session_id: &'static str,
) -> Arc<Mutex<Option<Value>>> {
    let _ = nemo_relay_runtime::api::subscriber::deregister_subscriber(subscriber_name);
    let captured_metadata = Arc::new(Mutex::new(None::<Value>));
    let captured = captured_metadata.clone();
    nemo_relay_runtime::api::subscriber::register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            if event.scope_category() == Some(nemo_relay_runtime::api::event::ScopeCategory::End)
                && event.name() == "openai.responses"
                && event.metadata().and_then(|m| m["session_id"].as_str()) == Some(session_id)
            {
                *captured.lock().unwrap() = event.metadata().cloned();
            }
        }),
    )
    .unwrap();
    captured_metadata
}

async fn pending_managed_stream(
    session_id: &str,
) -> (SessionManager, GatewayCallPrep, LlmJsonStream) {
    let manager = SessionManager::new(GatewayConfig::default());
    let prep = manager
        .prepare_gateway_call(
            &HeaderMap::new(),
            LlmGatewayStart {
                session_id: Some(session_id.into()),
                provider: "openai.responses".into(),
                model_name: Some("gpt-test".into()),
                subagent_id: None,
                conversation_id: None,
                generation_id: None,
                request_id: None,
                request: LlmRequest {
                    headers: Map::new(),
                    content: json!({ "input": "Stream until the client leaves." }),
                },
                streaming: true,
                metadata: json!({}),
            },
        )
        .await
        .unwrap();
    let (stream, _ready) =
        managed_final_response_stream(&manager, &prep, json!({ "output_text": "" }), true).await;
    (manager, prep, stream)
}

#[tokio::test]
async fn codex_client_disconnect_marks_the_partial_model_call_cancelled() {
    use nemo_relay_runtime::api::event::{Event, ScopeCategory};

    let session_id = "codex-stream-disconnect";
    let captured_events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = Arc::clone(&captured_events);
    nemo_relay_runtime::api::subscriber::register_subscriber(
        session_id,
        Arc::new(move |event| {
            if event.scope_category() == Some(ScopeCategory::End)
                && event.metadata().and_then(|m| m["session_id"].as_str()) == Some(session_id)
            {
                captured.lock().unwrap().push(event.clone());
            }
        }),
    )
    .unwrap();

    let provider = axum::Router::new().route(
        "/v1/responses",
        axum::routing::post(|| async {
            let body = Body::from_stream(stream! {
                for event in [
                    json!({
                        "type": "response.created",
                        "response": {
                            "id": "resp_partial", "model": "gpt-test", "status": "in_progress",
                            "completed_at": null, "output": [],
                        },
                    }),
                    json!({
                        "type": "response.output_item.added", "output_index": 0,
                        "item": {
                            "id": "msg_partial", "type": "message", "role": "assistant",
                            "status": "in_progress", "content": [],
                        },
                    }),
                ] {
                    yield Ok::<_, std::io::Error>(Bytes::from(format!("data: {event}\n\n")));
                }
                std::future::pending::<()>().await;
            });
            ([(header::CONTENT_TYPE, "text/event-stream")], body)
        }),
    );
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let mut state = AppState::new(GatewayConfig {
        openai_base_url: format!("http://{}/v1", listener.local_addr().unwrap()),
        ..GatewayConfig::default()
    });
    state.http = Client::builder().no_proxy().build().unwrap();
    let upstream = tokio::spawn(async move { axum::serve(listener, provider).await.unwrap() });

    let sessions = state.sessions.clone();
    let headers = HeaderMap::new();
    for payload in [
        json!({"session_id": session_id, "hook_event_name": "SessionStart"}),
        json!({"session_id": session_id, "hook_event_name": "UserPromptSubmit", "prompt": "Keep streaming"}),
    ] {
        let outcome = crate::agents::shared::adapters::codex::adapt(payload, &headers);
        sessions
            .apply_events(&headers, outcome.events)
            .await
            .unwrap();
    }
    let request = Request::post("/v1/responses")
        .header(header::CONTENT_TYPE, "application/json")
        .header(header::AUTHORIZATION, "Bearer fixture")
        .body(Body::from(
            json!({
                "model": "gpt-test",
                "input": "Keep streaming",
                "stream": true,
                "client_metadata": {
                    "x-codex-installation-id": "fixture",
                    "session_id": session_id,
                },
            })
            .to_string(),
        ))
        .unwrap();
    let mut body = tokio::time::timeout(Duration::from_secs(5), async {
        let response = passthrough(State(state), request).await.unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        response.into_body()
    })
    .await
    .unwrap();
    for event_type in ["response.created", "response.output_item.added"] {
        let frame = tokio::time::timeout(Duration::from_secs(5), body.frame())
            .await
            .unwrap()
            .unwrap()
            .unwrap()
            .into_data()
            .unwrap();
        assert!(frame.starts_with(format!("event: {event_type}\n").as_bytes()));
    }
    drop(body);
    let outcome = crate::agents::shared::adapters::codex::adapt(
        json!({"session_id": session_id, "hook_event_name": "Interrupt"}),
        &headers,
    );
    sessions
        .apply_events(&headers, outcome.events)
        .await
        .unwrap();
    nemo_relay_runtime::api::subscriber::flush_subscribers().unwrap();
    nemo_relay_runtime::api::subscriber::deregister_subscriber(session_id).unwrap();
    upstream.abort();

    let events = captured_events.lock().unwrap();
    let turn = events
        .iter()
        .find(|event| event.name() == "codex-turn")
        .unwrap();
    assert_eq!(turn.metadata().unwrap()["error.type"], "interrupted");
    let calls: Vec<_> = events
        .iter()
        .filter(|event| event.name() == "openai.responses")
        .collect();
    assert_eq!(calls.len(), 1);
    let call = calls[0];
    assert_eq!(call.parent_uuid(), Some(turn.uuid()));
    let metadata = call.metadata().unwrap();
    assert_eq!(metadata["llm.stream.close_reason"], "cancelled");
    assert_eq!(metadata["otel.status_code"], "UNSET");
    assert!(metadata.get("error.type").is_none());
    let output = call.output().unwrap();
    assert_eq!(output["status"], "in_progress");
    assert_eq!(output.get("completed_at"), Some(&Value::Null));
    assert_eq!(output["output"][0]["status"], "in_progress");
}

#[tokio::test]
async fn response_head_deadline_before_the_first_event_records_the_llm_call_as_failed() {
    let subscriber_name = "gateway-stream-head-deadline-status-test";
    let session_id = "stream-head-deadline";
    let captured_metadata = capture_llm_end_status(subscriber_name, session_id);
    let (manager, prep, stream) = pending_managed_stream(session_id).await;
    let guard = GatewayCallGuard::new(
        manager.clone(),
        prep.context,
        None,
        prep.session_finish,
        crate::operational::OperationalContext::new(),
    );

    let error = prepare_streaming_response_body(
        stream,
        ProviderRoute::OpenAiResponses,
        request::StreamFormat::Sse,
        guard,
        Some(tokio::time::Instant::now()),
    )
    .await
    .unwrap_err();
    assert!(matches!(error, CliError::Launch(_)), "{error:?}");
    nemo_relay_runtime::api::subscriber::flush_subscribers().unwrap();

    let metadata = captured_metadata.lock().unwrap().take().unwrap();
    assert_eq!(metadata["otel.status_code"], "ERROR");
    assert!(metadata.get("llm.stream.close_reason").is_none());
    assert_eq!(
        manager
            .close_idle_sessions_at(
                std::time::Instant::now() + Duration::from_secs(1),
                Duration::from_millis(1),
                "head_deadline",
            )
            .await
            .unwrap(),
        1
    );
    nemo_relay_runtime::api::subscriber::deregister_subscriber(subscriber_name).unwrap();
}

#[tokio::test]
async fn buffered_gateway_call_cancelled_by_client_releases_session_for_idle_cleanup() {
    let entered = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let provider = axum::Router::new().route(
        "/v1/messages",
        axum::routing::post({
            let entered = Arc::clone(&entered);
            let release = Arc::clone(&release);
            move || {
                let entered = Arc::clone(&entered);
                let release = Arc::clone(&release);
                async move {
                    entered.notify_one();
                    release.notified().await;
                    StatusCode::OK
                }
            }
        }),
    );
    let provider = tokio::spawn(async move { axum::serve(listener, provider).await.unwrap() });
    let mut state = AppState::new(GatewayConfig {
        anthropic_base_url: format!("http://{address}"),
        ..GatewayConfig::default()
    });
    state.http = Client::builder().no_proxy().build().unwrap();
    let sessions = state.sessions.clone();
    let request = Request::post("/v1/messages")
        .header(header::CONTENT_TYPE, "application/json")
        .header("anthropic-version", "2023-06-01")
        .header("x-api-key", "caller-owned")
        .body(Body::from(
            r#"{"model":"test","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .unwrap();
    let call = tokio::spawn(passthrough(State(state), request));
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .unwrap();
    assert!(sessions.has_open_sessions().await);
    assert_eq!(
        sessions
            .close_idle_sessions_at(
                std::time::Instant::now(),
                Duration::ZERO,
                "pending_buffered_call",
            )
            .await
            .unwrap(),
        0
    );
    assert!(sessions.has_open_sessions().await);

    call.abort();
    assert!(call.await.unwrap_err().is_cancelled());

    tokio::time::timeout(Duration::from_secs(5), async {
        while sessions.has_open_sessions().await {
            sessions
                .close_idle_sessions_at(
                    std::time::Instant::now(),
                    Duration::ZERO,
                    "cancelled_buffered_call",
                )
                .await
                .unwrap();
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("cancelled buffered call retained its gateway session");
    release.notify_one();
    provider.abort();
}

#[tokio::test]
async fn buffered_gateway_call_cancelled_by_client_records_the_llm_call_as_cancelled() {
    let subscriber_name = "gateway-buffered-client-cancel-status-test";
    let _ = nemo_relay_runtime::api::subscriber::deregister_subscriber(subscriber_name);
    let captured_metadata = Arc::new(Mutex::new(None::<Value>));
    let captured = captured_metadata.clone();
    nemo_relay_runtime::api::subscriber::register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            if event.scope_category() == Some(nemo_relay_runtime::api::event::ScopeCategory::End)
                && event.name() == "anthropic.messages"
            {
                *captured.lock().unwrap() = event.metadata().cloned();
            }
        }),
    )
    .unwrap();
    let entered = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let provider = axum::Router::new().route(
        "/v1/messages",
        axum::routing::post({
            let entered = Arc::clone(&entered);
            let release = Arc::clone(&release);
            move || {
                let entered = Arc::clone(&entered);
                let release = Arc::clone(&release);
                async move {
                    entered.notify_one();
                    release.notified().await;
                    StatusCode::OK
                }
            }
        }),
    );
    let provider = tokio::spawn(async move { axum::serve(listener, provider).await.unwrap() });
    let mut state = AppState::new(GatewayConfig {
        anthropic_base_url: format!("http://{address}"),
        ..GatewayConfig::default()
    });
    state.http = Client::builder().no_proxy().build().unwrap();
    let request = Request::post("/v1/messages")
        .header(header::CONTENT_TYPE, "application/json")
        .header("anthropic-version", "2023-06-01")
        .header("x-api-key", "caller-owned")
        .body(Body::from(
            r#"{"model":"test","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .unwrap();
    let call = tokio::spawn(passthrough(State(state), request));
    tokio::time::timeout(Duration::from_secs(5), entered.notified())
        .await
        .unwrap();

    call.abort();
    assert!(call.await.unwrap_err().is_cancelled());

    let metadata = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            nemo_relay_runtime::api::subscriber::flush_subscribers().unwrap();
            if let Some(metadata) = captured_metadata.lock().unwrap().take() {
                break metadata;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the cancelled buffered call did not record an LLM end event");
    assert_eq!(metadata["otel.status_code"], "UNSET");
    assert!(metadata.get("otel.status_description").is_none());
    release.notify_one();
    provider.abort();
    nemo_relay_runtime::api::subscriber::deregister_subscriber(subscriber_name).unwrap();
}

#[tokio::test]
async fn buffered_gateway_call_response_timeout_records_the_llm_call_as_failed() {
    let subscriber_name = "gateway-buffered-timeout-status-test";
    let _ = nemo_relay_runtime::api::subscriber::deregister_subscriber(subscriber_name);
    let captured_metadata = Arc::new(Mutex::new(None::<Value>));
    let captured = captured_metadata.clone();
    nemo_relay_runtime::api::subscriber::register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            if event.scope_category() == Some(nemo_relay_runtime::api::event::ScopeCategory::End)
                && event.name() == "anthropic.messages"
            {
                *captured.lock().unwrap() = event.metadata().cloned();
            }
        }),
    )
    .unwrap();
    let release = Arc::new(tokio::sync::Notify::new());
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let provider = axum::Router::new().route(
        "/v1/messages",
        axum::routing::post({
            let release = Arc::clone(&release);
            move || {
                let release = Arc::clone(&release);
                async move {
                    release.notified().await;
                    StatusCode::OK
                }
            }
        }),
    );
    let provider = tokio::spawn(async move { axum::serve(listener, provider).await.unwrap() });
    let mut state = AppState::new(GatewayConfig {
        anthropic_base_url: format!("http://{address}"),
        response_timeout_secs: 1,
        ..GatewayConfig::default()
    });
    state.http = Client::builder().no_proxy().build().unwrap();
    let request = Request::post("/v1/messages")
        .header(header::CONTENT_TYPE, "application/json")
        .header("anthropic-version", "2023-06-01")
        .header("x-api-key", "caller-owned")
        .body(Body::from(
            r#"{"model":"test","max_tokens":8,"messages":[{"role":"user","content":"hi"}]}"#,
        ))
        .unwrap();
    let _ = daemon_execute(
        state,
        request,
        crate::operational::OperationalContext::new(),
    )
    .await;

    let metadata = tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            nemo_relay_runtime::api::subscriber::flush_subscribers().unwrap();
            if let Some(metadata) = captured_metadata.lock().unwrap().take() {
                break metadata;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the timed-out buffered call did not record an LLM end event");
    assert_eq!(metadata["otel.status_code"], "ERROR");
    release.notify_one();
    provider.abort();
    nemo_relay_runtime::api::subscriber::deregister_subscriber(subscriber_name).unwrap();
}

/// Exercise the actual gateway lifecycle so ATOF/exporters see typed provider failures.
#[tokio::test]
async fn upstream_failures_record_provider_classification_and_reason() {
    let partial = "data: {\"id\":\"chat_test\",\"model\":\"test\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\"hi\"},\"finish_reason\":null}]}\n\n";
    for (session, streaming, status, payload, chunked, error_type, reason) in [
        (
            "provider-forbidden-buffered",
            false,
            403,
            "{\"error\":{\"type\":\"key_model_access_denied\",\"code\":\"private-provider-field\",\"message\":\"private-provider-field\",\"request\":\"private-provider-field\",\"api_key\":\"private-provider-field\"},\"debug\":\"private-provider-field\"}"
                .to_string(),
            false,
            "authentication",
            "key_model_access_denied",
        ),
        (
            "provider-forbidden-streaming",
            true,
            403,
            "{\"error\":{\"type\":\"key_model_access_denied\",\"code\":\"private-provider-field\",\"message\":\"private-provider-field\",\"request\":\"private-provider-field\",\"api_key\":\"private-provider-field\"},\"debug\":\"private-provider-field\"}"
                .to_string(),
            false,
            "authentication",
            "key_model_access_denied",
        ),
        (
            "provider-model-unavailable",
            true,
            503,
            "{\"error\":{\"message\":\"model unavailable\"}}".to_string(),
            false,
            "model_unavailable",
            "upstream returned an error response",
        ),
        (
            "provider-private-error-values",
            false,
            403,
            json!({"error": {"code": "private-provider-field", "type": "private-provider-field",
                "message": "private-provider-field"}}).to_string(),
            false,
            "authentication",
            "upstream returned an error response",
        ),
        (
            "provider-unstructured-error",
            false,
            403,
            "<html>private-provider-field</html>".to_string(),
            false,
            "authentication",
            "upstream returned an error response",
        ),
        (
            "provider-malformed-first-event",
            true,
            200,
            "data: {invalid\n\n".to_string(),
            false,
            "upstream_error",
            "SSE",
        ),
        (
            "provider-mid-stream",
            true,
            200,
            format!(
                "{partial}data: {{\"error\":{{\"type\":\"server_error\",\"code\":\"mid_stream\",\"message\":\"Generation failed\"}}}}\n\n"
            ),
            false,
            "upstream_error",
            "mid_stream: Generation failed",
        ),
        (
            "provider-unfinished-stream",
            true,
            200,
            partial.to_string(),
            false,
            "upstream_error",
            "ended before all choices finished",
        ),
        (
            "provider-broken-body",
            true,
            200,
            partial.to_string(),
            true,
            "connection_error",
            "upstream response body failed",
        ),
        (
            "provider-malformed-event",
            true,
            200,
            format!("{partial}data: {{invalid\n\n"),
            false,
            "upstream_error",
            "SSE",
        ),
    ] {
        let captured_metadata = Arc::new(Mutex::new(None::<Value>));
        let captured = captured_metadata.clone();
        nemo_relay_runtime::api::subscriber::register_subscriber(
            session,
            Arc::new(move |event| {
                if event.scope_category()
                    == Some(nemo_relay_runtime::api::event::ScopeCategory::End)
                    && event.name() == "openai.chat_completions"
                    && event.metadata().and_then(|m| m["session_id"].as_str()) == Some(session)
                {
                    *captured.lock().unwrap() = event.metadata().cloned();
                }
            }),
        )
        .unwrap();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let address = listener.local_addr().unwrap();
        let provider_payload = payload.clone();
        let server = tokio::spawn(async move {
            let (mut socket, _) = listener.accept().await.unwrap();
            let mut request = [0_u8; 8192];
            let _ = socket.read(&mut request).await.unwrap();
            let framing = if chunked {
                "transfer-encoding: chunked".to_string()
            } else {
                format!("content-length: {}", provider_payload.len())
            };
            let body = if chunked {
                // Deliberately omit the terminating zero chunk.
                format!("{:x}\r\n{provider_payload}\r\n", provider_payload.len())
            } else {
                provider_payload
            };
            socket.write_all(format!(
                "HTTP/1.1 {status} Test\r\ncontent-type: text/event-stream\r\n{framing}\r\nset-cookie: a=1\r\nset-cookie: b=2\r\nconnection: close\r\n\r\n{body}"
            ).as_bytes()).await.unwrap();
        });
        let mut state = AppState::new(GatewayConfig {
            openai_base_url: format!("http://{address}/v1"),
            ..GatewayConfig::default()
        });
        state.http = Client::builder().no_proxy().build().unwrap();
        let request = Request::post("/v1/chat/completions")
            .header(header::CONTENT_TYPE, "application/json")
            .header("x-nemo-relay-session-id", session)
            .body(Body::from(
                json!({
                    "model": "test", "messages": [{"role": "user", "content": "hi"}],
                    "stream": streaming
                })
                .to_string(),
            ))
            .unwrap();
        let response = passthrough(State(state), request).await.unwrap();
        assert_eq!(response.status().as_u16(), status, "{session}");
        if status != 200 {
            assert_eq!(response.headers().get_all("set-cookie").iter().count(), 2);
        }
        let body = response.into_body().collect().await.unwrap().to_bytes();
        if status != 200 {
            assert_eq!(body.as_ref(), payload.as_bytes(), "{session}");
        } else {
            let text = String::from_utf8_lossy(&body);
            assert!(!text.contains("data: [DONE]"), "{session}");
            if session == "provider-malformed-first-event" {
                assert!(text.contains("\"stream_error\""), "{session}: {text}");
            }
        }
        server.await.unwrap();
        nemo_relay_runtime::api::subscriber::flush_subscribers().unwrap();
        let metadata = captured_metadata.lock().unwrap().take().expect(session);
        assert_eq!(
            metadata["otel.status_code"], "ERROR",
            "{session}: {metadata}"
        );
        assert_eq!(metadata["error.type"], error_type, "{session}: {metadata}");
        assert!(
            !metadata.to_string().contains("private-provider-field"),
            "{session}: provider response fields leaked into telemetry: {metadata}"
        );
        assert!(
            metadata["otel.status_description"]
                .as_str()
                .unwrap()
                .contains(reason),
            "{session}: {metadata}"
        );
        nemo_relay_runtime::api::subscriber::deregister_subscriber(session).unwrap();
    }
}

#[test]
fn ordinary_provider_error_reasons_exclude_arbitrary_response_data() {
    for (body, expected) in [
        (
            json!({"error": {"code": 403, "type": "permission_error", "message": "private-provider-field",
                "request": {"prompt": "private-provider-field"}, "api_key": "private-provider-field"},
                "debug": "private-provider-field"}),
            json!({"type": "permission_error"}),
        ),
        (
            json!({"code": "model_not_found", "message": "private-provider-field",
                "request": "private-provider-field"}),
            json!({"code": "model_not_found"}),
        ),
        (
            json!({"code": "model_not_found", "error": {"type": "permission_error"}}),
            json!({"type": "permission_error"}),
        ),
        (
            json!({"code": "model_not_found", "error": "private-provider-field"}),
            json!({"code": "model_not_found"}),
        ),
    ] {
        let reason = provider_error_reason(body.to_string().as_bytes());
        assert_eq!(serde_json::from_str::<Value>(&reason).unwrap(), expected);
        assert!(!reason.contains("private-provider-field"));
    }
    for body in [
        b"private-provider-field".to_vec(),
        br#"{"error":{"message":{"api_key":"private-provider-field"}}}"#.to_vec(),
        br#"{"error":{"code":"private-provider-field","type":"private-provider-field","message":"private-provider-field"}}"#.to_vec(),
        br#"{"error":{"code":"invalid_api_key_private-provider-field","type":"permission_error private-provider-field","message":"private-provider-field"}}"#.to_vec(),
        br#"{"error":{"code":1234567890123456,"message":"private-provider-field"}}"#.to_vec(),
        br#"{"code":"model_not_found","error":{}}"#.to_vec(),
        vec![b'x'; MAX_UPSTREAM_ERROR_BODY_BYTES + 1],
    ] {
        assert_eq!(
            provider_error_reason(&body),
            "upstream returned an error response"
        );
    }

    let mut body = br#"{"error":{"code":"model_not_found"}}"#.to_vec();
    body.resize(MAX_UPSTREAM_ERROR_BODY_BYTES, b' ');
    assert_eq!(
        serde_json::from_str::<Value>(&provider_error_reason(&body)).unwrap(),
        json!({"code": "model_not_found"})
    );
    body.push(b' ');
    assert_eq!(
        provider_error_reason(&body),
        "upstream returned an error response"
    );
}

#[test]
fn gemini_generate_content_route_matches_only_single_segment_models() {
    assert_eq!(
        ProviderRoute::from_path("/v1beta/models/gemini-2.5-flash:generateContent"),
        Some(ProviderRoute::GeminiGenerateContent)
    );
    assert_eq!(
        ProviderRoute::GeminiGenerateContent.name(),
        "gemini.generate_content"
    );
    for path in [
        "/v1beta/models/:generateContent",
        "/v1beta/models/tuned/model:generateContent",
        "/v1/models/gemini-2.5-flash:generateContent",
        "/v1beta/models/gemini-2.5-flash",
        "/v1beta/models/..\\..\\outside:generateContent",
        "/v1beta/models/..%5C..%5Coutside:generateContent",
        "/v1beta/models/..%2F..%2Foutside:generateContent",
        "/v1beta/models/..:generateContent",
        "/v1beta/models/.:generateContent",
        "/v1beta/models/gemini%2D2.5:generateContent",
        "/v1beta/models/gemini 2.5:generateContent",
    ] {
        assert_eq!(ProviderRoute::from_path(path), None, "{path}");
    }
}

#[test]
fn gemini_generate_content_upstream_keeps_the_v1beta_path() {
    let path = "/v1beta/models/gemini-2.5-flash:generateContent?x=1";
    assert_eq!(
        ProviderRoute::GeminiGenerateContent.upstream_url(&GatewayConfig::default(), path),
        format!("https://generativelanguage.googleapis.com{path}")
    );
    let config = GatewayConfig {
        gemini_base_url: "http://gemini/".into(),
        ..GatewayConfig::default()
    };
    assert_eq!(
        ProviderRoute::GeminiGenerateContent.upstream_url(&config, path),
        format!("http://gemini{path}")
    );
}

#[test]
fn gemini_generate_content_never_uses_relay_credentials() {
    let config = GatewayConfig {
        openai_api_key: Some("relay-openai-key".into()),
        anthropic_api_key: Some("relay-anthropic-key".into()),
        ..GatewayConfig::default()
    };
    assert!(ProviderRoute::OpenAiResponses.has_replacement(&config));
    assert!(!ProviderRoute::GeminiGenerateContent.has_replacement(&config));
    assert!(!ProviderRoute::GeminiGenerateContent.has_helper(&config));
    assert!(!ProviderRoute::GeminiGenerateContent.allows_relay_auth());
}

#[tokio::test]
async fn gemini_generate_content_forwards_only_the_caller_api_key() {
    let _env = crate::test_support::EnvScope::set(&[
        (
            "OPENAI_API_KEY",
            Some(std::ffi::OsStr::new("sk-openai-env")),
        ),
        (
            "ANTHROPIC_API_KEY",
            Some(std::ffi::OsStr::new("sk-ant-env")),
        ),
    ]);
    let builder = test_http_client()
        .post("https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent")
        .header("x-goog-api-key", "caller-key");
    let built = inject_provider_auth(
        builder,
        ProviderRoute::GeminiGenerateContent,
        true,
        &auth_test_config(ProviderRoute::GeminiGenerateContent, None),
    )
    .await
    .unwrap();
    assert_eq!(built.headers()["x-goog-api-key"], "caller-key");
    for name in ["authorization", "x-api-key", "api-key", "anthropic-api-key"] {
        assert!(built.headers().get(name).is_none(), "{name}");
    }
}

#[test]
fn gemini_api_key_header_is_never_recorded() {
    let name = axum::http::HeaderName::from_static("x-goog-api-key");
    assert!(!super::response::should_record_header(
        &name,
        &HeaderMap::new()
    ));
}

#[test]
fn gemini_generate_content_start_records_the_model_from_the_path() {
    let mut headers = HeaderMap::new();
    headers.insert("x-goog-api-key", HeaderValue::from_static("caller-key"));
    headers.insert(
        "x-nemo-relay-session-id",
        HeaderValue::from_static("gemini-session"),
    );
    let path = "/v1beta/models/gemini-2.5-flash:generateContent";
    let prepared = PreparedGatewayRequest {
        method: Method::POST,
        headers,
        path: path.into(),
        provider: ProviderRoute::GeminiGenerateContent,
        upstream_url: format!("https://generativelanguage.googleapis.com{path}"),
        body_bytes: axum::body::Bytes::new(),
        request_json: json!({
            "contents": [{"role": "user", "parts": [{"text": "hello"}]}]
        }),
        streaming: false,
        stream_format: request::StreamFormat::Sse,
        authorization: crate::provider_auth::ProviderRequestAuthorization {
            source_credential: crate::provider_auth::SourceCredentialDisposition::Absent,
            allow_environment_provider_auth: true,
        },
        client_named_upstream: false,
    };

    let start = build_llm_gateway_start(&prepared);

    assert_eq!(start.provider, "gemini.generate_content");
    assert_eq!(start.model_name.as_deref(), Some("gemini-2.5-flash"));
    assert_eq!(start.request.content["model"], "gemini-2.5-flash");
    assert_eq!(start.session_id.as_deref(), Some("gemini-session"));
    assert!(!start.streaming);
    assert_eq!(start.metadata["gateway_path"], path);
    assert!(start.request.headers.get("x-goog-api-key").is_none());
}

#[tokio::test]
async fn gemini_generate_content_request_is_prepared_with_only_the_caller_key() {
    let _env = crate::test_support::EnvScope::set(&[
        (
            "OPENAI_API_KEY",
            Some(std::ffi::OsStr::new("sk-openai-env")),
        ),
        (
            "ANTHROPIC_API_KEY",
            Some(std::ffi::OsStr::new("sk-ant-env")),
        ),
    ]);
    let config = GatewayConfig {
        openai_api_key: Some("relay-openai-key".into()),
        ..GatewayConfig::default()
    };
    let path = "/v1beta/models/gemini-2.5-flash:generateContent";
    let body = r#"{"contents":[{"role":"user","parts":[{"text":"hello"}]}]}"#;
    let request = Request::post(path)
        .header("x-goog-api-key", "caller-key")
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();

    let prepared = prepare_gateway_request(&config, request, environment_authorization(), path)
        .await
        .unwrap();

    assert_eq!(prepared.provider, ProviderRoute::GeminiGenerateContent);
    assert_eq!(
        prepared.upstream_url,
        format!("https://generativelanguage.googleapis.com{path}")
    );
    assert_eq!(prepared.headers["x-goog-api-key"], "caller-key");
    for name in ["authorization", "x-api-key", "api-key", "anthropic-api-key"] {
        assert!(prepared.headers.get(name).is_none(), "{name}");
    }
    assert!(!prepared.streaming);
    assert_eq!(prepared.body_bytes, body);
}

#[tokio::test]
async fn explicit_target_does_not_inherit_the_gemini_source_key() {
    let mut source_headers = HeaderMap::new();
    source_headers.insert(
        "x-goog-api-key",
        HeaderValue::from_static("gemini-source-key"),
    );
    let request = LlmRequest {
        headers: Map::from_iter([
            (
                INTERNAL_DISPATCH_URL_HEADER.to_string(),
                json!("https://replacement.invalid/v1/chat/completions"),
            ),
            (
                INTERNAL_DISPATCH_ROUTE_HEADER.to_string(),
                json!("openai_chat"),
            ),
        ]),
        content: Value::Null,
    };

    let effective = effective_dispatch_request(
        &Bytes::from_static(br#"{"contents":[]}"#),
        &source_headers,
        Some(&request),
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent",
        ProviderRoute::GeminiGenerateContent,
        None,
    );

    assert_eq!(
        effective.credential_policy,
        TargetCredentialPolicy::ExplicitTarget
    );
    assert!(effective.headers.get("x-goog-api-key").is_none());
}

#[tokio::test]
async fn gemini_query_key_is_removed_before_remote_http_dispatch() {
    let config = GatewayConfig {
        gemini_base_url: "http://model.test:9000".into(),
        insecure_http_model_hosts: crate::configuration::HttpModelHosts::parse(vec![
            "model.test".into(),
        ])
        .unwrap(),
        ..GatewayConfig::default()
    };
    let built = inject_provider_auth(
        test_http_client().post(
            "http://model.test:9000/v1beta/models/gemini-2.5-flash:generateContent?key=query-secret&alt=json",
        ),
        ProviderRoute::GeminiGenerateContent,
        true,
        &config,
    )
    .await
    .unwrap();
    assert_eq!(built.url().query(), Some("alt=json"));
}

#[tokio::test]
async fn gemini_query_key_is_kept_for_https_upstreams() {
    let built = inject_provider_auth(
        test_http_client().post(
            "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=query-secret",
        ),
        ProviderRoute::GeminiGenerateContent,
        true,
        &GatewayConfig::default(),
    )
    .await
    .unwrap();
    assert_eq!(built.url().query(), Some("key=query-secret"));
}

#[tokio::test]
async fn gemini_query_key_is_removed_when_middleware_changes_only_the_route() {
    let config = GatewayConfig {
        gemini_base_url: "http://model.test:9000".into(),
        insecure_http_model_hosts: crate::configuration::HttpModelHosts::parse(vec![
            "model.test".into(),
        ])
        .unwrap(),
        ..GatewayConfig::default()
    };
    let request = LlmRequest {
        headers: Map::from_iter([(
            INTERNAL_DISPATCH_ROUTE_HEADER.to_string(),
            json!("openai_chat"),
        )]),
        content: Value::Null,
    };
    let source_url =
        "http://model.test:9000/v1beta/models/gemini-2.5-flash:generateContent?key=query-secret";
    let effective = effective_dispatch_request(
        &Bytes::from_static(br#"{"contents":[]}"#),
        &HeaderMap::new(),
        Some(&request),
        source_url,
        ProviderRoute::GeminiGenerateContent,
        None,
    );
    assert_eq!(
        effective.url,
        "http://model.test:9000/v1beta/models/gemini-2.5-flash:generateContent"
    );
    assert_ne!(effective.target_route, ProviderRoute::GeminiGenerateContent);

    let built = inject_provider_auth(
        test_http_client().post(&effective.url),
        effective.target_route,
        true,
        &config,
    )
    .await
    .unwrap();
    assert_eq!(built.url().query(), None);
}

#[tokio::test]
async fn relay_credential_replaces_a_gemini_key_on_openai_routes() {
    let config = GatewayConfig {
        openai_api_key: Some("relay-static-secret".into()),
        ..GatewayConfig::default()
    };
    let built = inject_provider_auth(
        test_http_client()
            .post("https://upstream/v1/chat/completions")
            .header("x-goog-api-key", "gemini-caller-key"),
        ProviderRoute::OpenAiChatCompletions,
        true,
        &config,
    )
    .await
    .unwrap();
    assert!(built.headers().get("x-goog-api-key").is_none());
    assert!(built.headers().get("authorization").is_some());
}

#[tokio::test]
async fn helper_replacement_removes_a_gemini_key_during_preparation() {
    let config = GatewayConfig {
        openai_api_key_helper: Some(crate::upstream_auth::ApiKeyHelper {
            command: "preparation-must-not-run-the-helper".into(),
            args: Vec::new(),
            timeout_ms: 1000,
            cache_ttl_ms: 0,
            cache: Default::default(),
            auth_scheme: None,
        }),
        ..GatewayConfig::default()
    };
    let path = "/v1/chat/completions";
    let request = Request::post(path)
        .header("x-goog-api-key", "gemini-caller-key")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"model":"gpt-test","messages":[]}"#))
        .unwrap();
    let prepared = prepare_gateway_request(&config, request, environment_authorization(), path)
        .await
        .unwrap();
    assert!(prepared.headers.get("x-goog-api-key").is_none());
}

#[test]
fn failure_headers_exclude_an_echoed_gemini_key() {
    let mut headers = HeaderMap::new();
    headers.insert(
        "x-goog-api-key",
        HeaderValue::from_static("echoed-gemini-key"),
    );
    headers.insert("retry-after", HeaderValue::from_static("7"));

    let captured = failure_headers(&headers);

    assert!(!captured.contains_key("x-goog-api-key"));
    assert_eq!(captured.get("retry-after").map(String::as_str), Some("7"));
}

#[tokio::test]
async fn gemini_generate_content_stays_buffered_when_the_body_asks_to_stream() {
    let path = "/v1beta/models/gemini-2.5-flash:generateContent";
    let request = Request::post(path)
        .header("x-goog-api-key", "caller-key")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"contents":[],"stream":true}"#))
        .unwrap();

    let prepared = prepare_gateway_request(
        &GatewayConfig::default(),
        request,
        environment_authorization(),
        path,
    )
    .await
    .unwrap();

    assert_eq!(prepared.provider, ProviderRoute::GeminiGenerateContent);
    assert!(!prepared.streaming);
}

#[test]
fn gemini_model_edits_by_request_intercepts_are_rejected() {
    let url =
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent";
    let edited = LlmRequest {
        headers: Map::new(),
        content: json!({"model": "gemini-2.5-pro", "contents": []}),
    };
    assert!(
        check_gemini_model_edit(
            ProviderRoute::GeminiGenerateContent,
            ProviderRoute::GeminiGenerateContent,
            Some(&edited),
            url
        )
        .is_err()
    );

    let unchanged = LlmRequest {
        headers: Map::new(),
        content: json!({"model": "gemini-2.5-flash", "contents": []}),
    };
    assert!(
        check_gemini_model_edit(
            ProviderRoute::GeminiGenerateContent,
            ProviderRoute::GeminiGenerateContent,
            Some(&unchanged),
            url
        )
        .is_ok()
    );
}

#[test]
fn gemini_dispatch_body_never_carries_the_exposed_model() {
    let url =
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent";
    let original_body = br#"{"contents":[{"role":"user","parts":[{"text":"hello"}]}]}"#;
    let original_content = json!({
        "model": "gemini-2.5-flash",
        "contents": [{"role": "user", "parts": [{"text": "hello"}]}]
    });
    let source = SourceRequestBody::default();
    source.0.set(original_content.clone()).unwrap();

    let unchanged = LlmRequest {
        headers: Map::new(),
        content: original_content,
    };
    let effective = effective_dispatch_request(
        &Bytes::from_static(original_body),
        &HeaderMap::new(),
        Some(&unchanged),
        url,
        ProviderRoute::GeminiGenerateContent,
        Some(&source),
    );
    assert_eq!(effective.body_bytes, Bytes::from_static(original_body));

    let edited = LlmRequest {
        headers: Map::new(),
        content: json!({
            "model": "gemini-2.5-flash",
            "contents": [{"role": "user", "parts": [{"text": "edited"}]}]
        }),
    };
    let effective = effective_dispatch_request(
        &Bytes::from_static(original_body),
        &HeaderMap::new(),
        Some(&edited),
        url,
        ProviderRoute::GeminiGenerateContent,
        Some(&source),
    );
    let body: Value = serde_json::from_slice(&effective.body_bytes).unwrap();
    assert!(body.get("model").is_none());
    assert_eq!(body["contents"][0]["parts"][0]["text"], "edited");
}

#[test]
fn transparent_proxy_accepts_its_token_in_the_gemini_key_header() {
    let credential =
        crate::provider_auth::TransparentProxyCredential::from_static("test-proxy-token");
    let mut headers = HeaderMap::new();
    headers.insert(
        "x-goog-api-key",
        HeaderValue::from_static("test-proxy-token"),
    );

    let disposition = credential.consume(&mut headers).unwrap();

    assert_eq!(
        disposition,
        crate::provider_auth::SourceCredentialDisposition::RelayProxyCredential {
            provider_credential_present: false
        }
    );
    assert!(headers.is_empty());
}

#[test]
fn gemini_model_check_follows_the_resolved_target_and_path_prefix() {
    let gemini = ProviderRoute::GeminiGenerateContent;
    let source =
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent";
    let request = |content: Value| LlmRequest {
        headers: Map::new(),
        content,
    };

    // A cleared model is rejected while the target is still Gemini.
    let cleared = request(json!({"contents": []}));
    assert!(check_gemini_model_edit(gemini, gemini, Some(&cleared), source).is_err());

    // A configured base path does not hide the model the URL selects.
    let prefixed = "https://proxy.example/relay/v1beta/models/gemini-2.5-flash:generateContent";
    let changed = request(json!({"model": "gemini-2.5-pro", "contents": []}));
    assert!(check_gemini_model_edit(gemini, gemini, Some(&changed), prefixed).is_err());
    let unchanged = request(json!({"model": "gemini-2.5-flash", "contents": []}));
    assert!(check_gemini_model_edit(gemini, gemini, Some(&unchanged), prefixed).is_ok());

    // An explicit Gemini target URL selects the model Gemini runs, not the source URL.
    let target =
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-pro:generateContent";
    let pro = request(json!({"model": "gemini-2.5-pro", "contents": []}));
    assert!(check_gemini_model_edit(gemini, gemini, Some(&pro), target).is_ok());
    let flash = request(json!({"model": "gemini-2.5-flash", "contents": []}));
    assert!(check_gemini_model_edit(gemini, gemini, Some(&flash), target).is_err());

    // A request translated to another provider keeps that provider's model.
    let translated = request(json!({"model": "gpt-test", "messages": []}));
    assert!(
        check_gemini_model_edit(
            gemini,
            ProviderRoute::OpenAiChatCompletions,
            Some(&translated),
            "https://openai.example/v1/chat/completions"
        )
        .is_ok()
    );
}

#[test]
fn gemini_translation_to_another_provider_keeps_its_model() {
    let source =
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent";
    let original_body = br#"{"contents":[{"role":"user","parts":[{"text":"hello"}]}]}"#;
    let translated = LlmRequest {
        headers: Map::from_iter([
            (
                INTERNAL_DISPATCH_URL_HEADER.to_string(),
                json!("https://openai.example/v1/chat/completions"),
            ),
            (
                INTERNAL_DISPATCH_ROUTE_HEADER.to_string(),
                json!("openai_chat"),
            ),
        ]),
        content: json!({"model": "gpt-test", "messages": [{"role": "user", "content": "hello"}]}),
    };

    let effective = effective_dispatch_request(
        &Bytes::from_static(original_body),
        &HeaderMap::new(),
        Some(&translated),
        source,
        ProviderRoute::GeminiGenerateContent,
        None,
    );

    assert_eq!(effective.target_route, ProviderRoute::OpenAiChatCompletions);
    let body: Value = serde_json::from_slice(&effective.body_bytes).unwrap();
    assert_eq!(body["model"], "gpt-test");
    assert!(
        validate_dispatch_target(
            ProviderRoute::GeminiGenerateContent,
            &effective,
            Some(&translated),
            None
        )
        .is_ok()
    );
}

#[test]
fn dispatch_overrides_reject_explicit_values_that_do_not_resolve() {
    let overrides = |pairs: &[(&str, Value)]| {
        dispatch_overrides(
            &pairs
                .iter()
                .map(|(name, value)| ((*name).to_string(), value.clone()))
                .collect::<Map<String, Value>>(),
        )
    };
    for label in ["gemini_generate_content", "gemini.generate_content"] {
        let parsed = overrides(&[(INTERNAL_DISPATCH_ROUTE_HEADER, json!(label))]);
        assert_eq!(
            parsed.route,
            Some(ProviderRoute::GeminiGenerateContent),
            "{label}"
        );
        assert!(!parsed.invalid, "{label}");
    }
    for value in [
        json!("not-a-route"),
        json!(" "),
        Value::Null,
        json!(["gemini.generate_content"]),
        json!(1),
    ] {
        assert!(
            overrides(&[(INTERNAL_DISPATCH_ROUTE_HEADER, value.clone())]).invalid,
            "route {value}"
        );
    }
    for value in [
        json!(" "),
        Value::Null,
        json!(["https://example.com/v1/chat/completions"]),
        json!("not a url"),
        json!("ftp://example.com/v1/chat/completions"),
    ] {
        assert!(
            overrides(&[(INTERNAL_DISPATCH_URL_HEADER, value.clone())]).invalid,
            "url {value}"
        );
    }
    assert!(
        !overrides(&[(
            INTERNAL_DISPATCH_URL_HEADER,
            json!("https://example.com/v1/chat/completions")
        )])
        .invalid
    );
    assert!(
        overrides(&[
            (INTERNAL_DISPATCH_ROUTE_HEADER, json!("openai_chat")),
            (
                "X-NeMo-Relay-Internal-Dispatch-Route",
                json!("anthropic_messages")
            ),
        ])
        .invalid
    );
}

async fn prepare_gemini_body(body: Value) -> Result<PreparedGatewayRequest, CliError> {
    let path = "/v1beta/models/gemini-2.5-flash:generateContent";
    let request = Request::post(path)
        .header("x-goog-api-key", "caller-key")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    prepare_gateway_request(
        &GatewayConfig::default(),
        request,
        environment_authorization(),
        path,
    )
    .await
}

#[tokio::test]
async fn gemini_snake_case_fields_are_normalized_before_dispatch() {
    let prepared = prepare_gemini_body(json!({
        "system_instruction": {"parts": [{"text": "be brief"}]},
        "contents": [{"role": "user", "parts": [
            {"text": "hello"},
            {"inline_data": {"mime_type": "image/png", "data": "AAAA"}}
        ]}],
        "generation_config": {
            "max_output_tokens": 64,
            "top_p": 0.5,
            "thinking_config": {"thinking_budget": 0}
        },
        "tools": [{"function_declarations": [{
            "name": "lookup",
            "parameters": {"type": "object", "properties": {"user_id": {"type": "string"}}}
        }]}]
    }))
    .await
    .unwrap();

    let sent: Value = serde_json::from_slice(&prepared.body_bytes).unwrap();
    assert_eq!(prepared.request_json, sent);
    assert_eq!(sent["systemInstruction"]["parts"][0]["text"], "be brief");
    assert_eq!(sent["generationConfig"]["maxOutputTokens"], 64);
    assert_eq!(sent["generationConfig"]["topP"], 0.5);
    assert_eq!(
        sent["generationConfig"]["thinkingConfig"]["thinkingBudget"],
        0
    );
    assert_eq!(
        sent["contents"][0]["parts"][1]["inlineData"]["mimeType"],
        "image/png"
    );
    assert_eq!(
        sent["tools"][0]["functionDeclarations"][0]["parameters"]["properties"]["user_id"]["type"],
        "string"
    );
    assert!(sent.get("system_instruction").is_none());
    assert!(sent.get("generation_config").is_none());
}

#[tokio::test]
async fn gemini_ambiguous_or_mismatched_fields_are_rejected() {
    let both = json!({
        "contents": [],
        "systemInstruction": {"parts": [{"text": "a"}]},
        "system_instruction": {"parts": [{"text": "b"}]}
    });
    assert!(prepare_gemini_body(both).await.is_err());
    assert!(
        prepare_gemini_body(json!({"contents": [], "model": "body-model"}))
            .await
            .is_err()
    );
    assert!(
        prepare_gemini_body(json!({"contents": [], "model": "models/gemini-2.5-flash"}))
            .await
            .is_ok()
    );
}

#[tokio::test]
async fn gemini_normalization_is_strict_and_reaches_nested_config() {
    let prepared = prepare_gemini_body(json!({
        "contents": [],
        "system_instruction": {"parts": [{"text": "kept"}]},
        "generation_config": {"image_config": {"aspect_ratio": "16:9"}}
    }))
    .await
    .unwrap();
    let sent: Value = serde_json::from_slice(&prepared.body_bytes).unwrap();
    assert_eq!(sent["systemInstruction"]["parts"][0]["text"], "kept");
    assert_eq!(
        sent["generationConfig"]["imageConfig"]["aspectRatio"],
        "16:9"
    );

    for body in [
        json!({"contents": [], "model_": "bad"}),
        json!({
            "contents": [],
            "system_instruction": {"parts": [{"text": "a"}]},
            "system__instruction": {"parts": [{"text": "b"}]}
        }),
        json!({"contents": [], "generationConfig": {"imageConfig": {"aspect_ratio": "1:1", "aspectRatio": "16:9"}}}),
        json!({"contents": [], "generationConfig": {"top_k1": 1, "top_k_1": 2}}),
    ] {
        assert!(prepare_gemini_body(body.clone()).await.is_err(), "{body}");
    }

    let prepared = prepare_gemini_body(json!({
        "contents": [{"role": "model", "parts": [
            {"function_call": {"name": "lookup", "args": {"user_id": "u1", "bad__name": 1}}}
        ]}]
    }))
    .await
    .unwrap();
    let sent: Value = serde_json::from_slice(&prepared.body_bytes).unwrap();
    let args = &sent["contents"][0]["parts"][0]["functionCall"]["args"];
    assert_eq!(args["user_id"], "u1");
    assert_eq!(args["bad__name"], 1);
}

#[tokio::test]
async fn gemini_caller_defined_keys_are_forwarded_unchanged() {
    let prepared = prepare_gemini_body(json!({
        "contents": [{"role": "user", "parts": [
            {"text": "hi", "part_metadata": {"source_file": "a.txt", "stream-id_2": 1}}
        ]}],
        "labels": {"team_name": "x", "cost-center_1": "y"},
        "generation_config": {"response_format": {"text": {"schema": {
            "type": "object",
            "properties": {"user_id": {"type": "string"}}
        }}}},
        "tools": [{"mcp_servers": [{"streamable_http_transport": {
            "url": "https://mcp.example/mcp",
            "headers": {"x_custom_header": "v"}
        }}]}]
    }))
    .await
    .unwrap();
    let sent: Value = serde_json::from_slice(&prepared.body_bytes).unwrap();
    assert_eq!(
        sent["labels"],
        json!({"team_name": "x", "cost-center_1": "y"})
    );
    assert_eq!(
        sent["contents"][0]["parts"][0]["partMetadata"],
        json!({"source_file": "a.txt", "stream-id_2": 1})
    );
    assert_eq!(
        sent["generationConfig"]["responseFormat"]["text"]["schema"]["properties"]["user_id"]["type"],
        "string"
    );
    assert_eq!(
        sent["tools"][0]["mcpServers"][0]["streamableHttpTransport"]["headers"],
        json!({"x_custom_header": "v"})
    );
}

async fn prepare_gemini_raw(body: &'static str) -> Result<PreparedGatewayRequest, CliError> {
    let path = "/v1beta/models/gemini-2.5-flash:generateContent";
    let request = Request::post(path)
        .header("x-goog-api-key", "caller-key")
        .header("content-type", "application/json")
        .body(Body::from(body))
        .unwrap();
    prepare_gateway_request(
        &GatewayConfig::default(),
        request,
        environment_authorization(),
        path,
    )
    .await
}

#[tokio::test]
async fn gemini_duplicate_keys_are_rejected_while_parsing() {
    for body in [
        r#"{"contents":[],"systemInstruction":{"parts":[{"text":"a"}]},"systemInstruction":{"parts":[{"text":"b"}]}}"#,
        r#"{"contents":[{"role":"user","parts":[{"text":"a","text":"b"}]}]}"#,
        r#"{"contents":[],"\u0073ystemInstruction":{"parts":[]},"systemInstruction":{"parts":[]}}"#,
    ] {
        assert!(prepare_gemini_raw(body).await.is_err(), "{body}");
    }
    assert!(
        prepare_gemini_raw(r#"{"contents":[{"role":"user","parts":[{"text":"a"}]}]}"#)
            .await
            .is_ok()
    );
}

#[tokio::test]
async fn gemini_custom_json_names_follow_the_proto() {
    let schema = json!({"type": "object", "properties": {"user_id": {"type": "string"}}});
    let prepared = prepare_gemini_body(json!({
        "contents": [],
        "generation_config": {"response_json_schema": schema}
    }))
    .await
    .unwrap();
    let sent: Value = serde_json::from_slice(&prepared.body_bytes).unwrap();
    assert_eq!(sent["generationConfig"]["_responseJsonSchema"], schema);
    assert!(sent["generationConfig"].get("responseJsonSchema").is_none());

    let prepared = prepare_gemini_body(json!({
        "contents": [],
        "generationConfig": {"response_json_schema_ordered": schema}
    }))
    .await
    .unwrap();
    let sent: Value = serde_json::from_slice(&prepared.body_bytes).unwrap();
    assert_eq!(sent["generationConfig"]["responseJsonSchema"], schema);

    let prepared = prepare_gemini_body(json!({
        "contents": [],
        "generationConfig": {"_responseJsonSchema": schema}
    }))
    .await
    .unwrap();
    let sent: Value = serde_json::from_slice(&prepared.body_bytes).unwrap();
    assert_eq!(sent["generationConfig"]["_responseJsonSchema"], schema);

    assert!(
        prepare_gemini_body(json!({
            "contents": [],
            "generationConfig": {"response_json_schema_ordered": {}, "responseJsonSchema": {}}
        }))
        .await
        .is_err()
    );

    let prepared = prepare_gemini_body(json!({
        "contents": [],
        "tools": [{"function_declarations": [{"name": "f", "response_json_schema": {"type": "string"}}]}]
    }))
    .await
    .unwrap();
    let sent: Value = serde_json::from_slice(&prepared.body_bytes).unwrap();
    assert_eq!(
        sent["tools"][0]["functionDeclarations"][0]["responseJsonSchema"]["type"],
        "string"
    );
}

#[test]
fn explicit_target_inherited_url_drops_the_source_query_key() {
    let source = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=source-key&alt=json";
    let route_only = LlmRequest {
        headers: Map::from_iter([(
            INTERNAL_DISPATCH_ROUTE_HEADER.to_string(),
            json!("gemini.generate_content"),
        )]),
        content: Value::Null,
    };
    let effective = effective_dispatch_request(
        &Bytes::from_static(b"{}"),
        &HeaderMap::new(),
        Some(&route_only),
        source,
        ProviderRoute::GeminiGenerateContent,
        None,
    );
    let url = reqwest::Url::parse(&effective.url).unwrap();
    assert!(url.query_pairs().all(|(name, _)| name != "key"));
    assert!(
        url.query_pairs()
            .any(|(name, value)| name == "alt" && value == "json")
    );

    let named = LlmRequest {
        headers: Map::from_iter([(
            INTERNAL_DISPATCH_URL_HEADER.to_string(),
            json!(
                "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=intercept-key"
            ),
        )]),
        content: Value::Null,
    };
    let effective = effective_dispatch_request(
        &Bytes::from_static(b"{}"),
        &HeaderMap::new(),
        Some(&named),
        source,
        ProviderRoute::GeminiGenerateContent,
        None,
    );
    assert!(effective.url.contains("key=intercept-key"));
}

#[tokio::test]
async fn gemini_query_key_is_removed_from_an_intercept_url_whatever_the_route() {
    let config = GatewayConfig {
        gemini_base_url: "http://model.test:9000".into(),
        insecure_http_model_hosts: crate::configuration::HttpModelHosts::parse(vec![
            "model.test".into(),
        ])
        .unwrap(),
        ..GatewayConfig::default()
    };
    let intercept_url =
        "http://model.test:9000/v1beta/models/gemini-2.5-flash:generateContent?key=query-secret";
    let request = LlmRequest {
        headers: Map::from_iter([
            (
                INTERNAL_DISPATCH_URL_HEADER.to_string(),
                json!(intercept_url),
            ),
            (
                INTERNAL_DISPATCH_ROUTE_HEADER.to_string(),
                json!("openai_chat"),
            ),
        ]),
        content: Value::Null,
    };
    let effective = effective_dispatch_request(
        &Bytes::from_static(br#"{"contents":[]}"#),
        &HeaderMap::new(),
        Some(&request),
        "http://model.test:9000/v1beta/models/gemini-2.5-flash:generateContent",
        ProviderRoute::GeminiGenerateContent,
        None,
    );
    assert_eq!(effective.url, intercept_url);
    assert_ne!(effective.target_route, ProviderRoute::GeminiGenerateContent);

    let built = inject_provider_auth(
        test_http_client().post(&effective.url),
        effective.target_route,
        true,
        &config,
    )
    .await
    .unwrap();
    assert_eq!(built.url().query(), None);
}

#[tokio::test]
async fn gemini_dollar_key_query_parameter_is_treated_as_a_credential() {
    let config = GatewayConfig {
        gemini_base_url: "http://model.test:9000".into(),
        insecure_http_model_hosts: crate::configuration::HttpModelHosts::parse(vec![
            "model.test".into(),
        ])
        .unwrap(),
        ..GatewayConfig::default()
    };
    let built = inject_provider_auth(
        test_http_client().post(
            "http://model.test:9000/v1beta/models/gemini-2.5-flash:generateContent?%24key=query-secret&alt=json",
        ),
        ProviderRoute::GeminiGenerateContent,
        true,
        &config,
    )
    .await
    .unwrap();
    assert_eq!(built.url().query(), Some("alt=json"));

    let source = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?%24key=source-key&alt=json";
    let route_only = LlmRequest {
        headers: Map::from_iter([(
            INTERNAL_DISPATCH_ROUTE_HEADER.to_string(),
            json!("gemini.generate_content"),
        )]),
        content: Value::Null,
    };
    let effective = effective_dispatch_request(
        &Bytes::from_static(b"{}"),
        &HeaderMap::new(),
        Some(&route_only),
        source,
        ProviderRoute::GeminiGenerateContent,
        None,
    );
    let url = reqwest::Url::parse(&effective.url).unwrap();
    assert!(url.query_pairs().all(|(name, _)| name != "$key"));
    assert!(
        url.query_pairs()
            .any(|(name, value)| name == "alt" && value == "json")
    );
}

async fn prepare_gemini_query(query: &'static str) -> Result<PreparedGatewayRequest, CliError> {
    let path = "/v1beta/models/gemini-2.5-flash:generateContent";
    let request = Request::post(format!("{path}?{query}"))
        .header("x-goog-api-key", "caller-key")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"contents":[]}"#))
        .unwrap();
    prepare_gateway_request(
        &GatewayConfig::default(),
        request,
        environment_authorization(),
        path,
    )
    .await
}

#[tokio::test]
async fn gemini_query_parameters_that_change_the_encoding_are_rejected() {
    for query in [
        "alt=sse",
        "%24alt=proto",
        "alt=media",
        "%24ct=text%2Fplain",
        "callback=f",
        "%24callback=f",
    ] {
        assert!(prepare_gemini_query(query).await.is_err(), "{query}");
    }
    for query in ["alt=json", "%24alt=json", "prettyPrint=false"] {
        assert!(prepare_gemini_query(query).await.is_ok(), "{query}");
    }
}

#[test]
fn intercept_gemini_target_urls_follow_the_json_only_query_rule() {
    let source =
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent";
    let target = |url: &str| LlmRequest {
        headers: Map::from_iter([
            (INTERNAL_DISPATCH_URL_HEADER.to_string(), json!(url)),
            (
                INTERNAL_DISPATCH_ROUTE_HEADER.to_string(),
                json!("gemini.generate_content"),
            ),
        ]),
        content: Value::Null,
    };
    for (url, rejected) in [
        (format!("{source}?alt=sse"), true),
        (format!("{source}?%24ct=text%2Fplain"), true),
        (format!("{source}?alt=json"), false),
    ] {
        let request = target(&url);
        let effective = effective_dispatch_request(
            &Bytes::from_static(b"{}"),
            &HeaderMap::new(),
            Some(&request),
            source,
            ProviderRoute::GeminiGenerateContent,
            None,
        );
        assert_eq!(
            validate_dispatch_target(
                ProviderRoute::GeminiGenerateContent,
                &effective,
                Some(&request),
                None
            )
            .is_err(),
            rejected,
            "{url}"
        );
    }
}

async fn prepare_gemini_encoded(
    encoding: Option<&'static str>,
    body: &'static [u8],
) -> Result<PreparedGatewayRequest, CliError> {
    let path = "/v1beta/models/gemini-2.5-flash:generateContent";
    let mut builder = Request::post(path)
        .header("x-goog-api-key", "caller-key")
        .header("content-type", "application/json");
    if let Some(encoding) = encoding {
        builder = builder.header("content-encoding", encoding);
    }
    prepare_gateway_request(
        &GatewayConfig::default(),
        builder.body(Body::from(body)).unwrap(),
        environment_authorization(),
        path,
    )
    .await
}

#[tokio::test]
async fn gemini_bodies_relay_cannot_inspect_are_rejected() {
    let rejected: [(Option<&'static str>, &'static [u8]); 4] = [
        (Some("gzip"), b"\x1f\x8b\x08\x00\x00\x00\x00\x00"),
        (Some("br"), br#"{"contents":[]}"#),
        (Some("x-unknown"), br#"{"contents":[]}"#),
        (None, b"null"),
    ];
    for (encoding, body) in rejected {
        assert!(
            prepare_gemini_encoded(encoding, body).await.is_err(),
            "{encoding:?}"
        );
    }
    assert!(
        prepare_gemini_encoded(None, br#"{"contents":[]}"#)
            .await
            .is_ok()
    );
    assert!(
        prepare_gemini_encoded(Some("identity"), br#"{"contents":[]}"#)
            .await
            .is_ok()
    );
}

#[tokio::test]
async fn gemini_oauth_query_parameters_are_treated_as_credentials() {
    let config = GatewayConfig {
        gemini_base_url: "http://model.test:9000".into(),
        insecure_http_model_hosts: crate::configuration::HttpModelHosts::parse(vec![
            "model.test".into(),
        ])
        .unwrap(),
        ..GatewayConfig::default()
    };
    let built = inject_provider_auth(
        test_http_client().post(
            "http://model.test:9000/v1beta/models/gemini-2.5-flash:generateContent?access_token=a&oauth_token=b&alt=json",
        ),
        ProviderRoute::GeminiGenerateContent,
        true,
        &config,
    )
    .await
    .unwrap();
    assert_eq!(built.url().query(), Some("alt=json"));

    let source = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?access_token=a&oauth_token=b&alt=json";
    let route_only = LlmRequest {
        headers: Map::from_iter([(
            INTERNAL_DISPATCH_ROUTE_HEADER.to_string(),
            json!("gemini.generate_content"),
        )]),
        content: Value::Null,
    };
    let effective = effective_dispatch_request(
        &Bytes::from_static(b"{}"),
        &HeaderMap::new(),
        Some(&route_only),
        source,
        ProviderRoute::GeminiGenerateContent,
        None,
    );
    assert_eq!(
        reqwest::Url::parse(&effective.url).unwrap().query(),
        Some("alt=json")
    );
}

#[test]
fn intercept_credential_header_drops_the_inherited_query_credentials() {
    let source = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key=source-key&alt=json";
    let replaced = LlmRequest {
        headers: Map::from_iter([("x-goog-api-key".to_string(), json!("replacement-key"))]),
        content: Value::Null,
    };
    let effective = effective_dispatch_request(
        &Bytes::from_static(b"{}"),
        &HeaderMap::new(),
        Some(&replaced),
        source,
        ProviderRoute::GeminiGenerateContent,
        None,
    );
    assert_eq!(
        reqwest::Url::parse(&effective.url).unwrap().query(),
        Some("alt=json")
    );

    let untouched = LlmRequest {
        headers: Map::from_iter([("x-test".to_string(), json!("1"))]),
        content: Value::Null,
    };
    let effective = effective_dispatch_request(
        &Bytes::from_static(b"{}"),
        &HeaderMap::new(),
        Some(&untouched),
        source,
        ProviderRoute::GeminiGenerateContent,
        None,
    );
    assert_eq!(effective.url, source);
}

#[test]
fn gemini_targets_must_be_readable_generate_content_paths() {
    let source =
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent";
    let base = "https://generativelanguage.googleapis.com";
    for (url, model, rejected) in [
        (
            format!("{base}/v1beta/models/gemini-2.5-pro:streamGenerateContent"),
            "gemini-2.5-flash",
            true,
        ),
        (
            format!("{base}/v1/models/gemini-2.5-pro:generateContent"),
            "gemini-2.5-flash",
            true,
        ),
        (
            format!("{base}/v1beta/models/gemini-2.5-pro:generateContent"),
            "gemini-2.5-flash",
            true,
        ),
        (
            format!("{base}/v1beta/models/gemini-2.5-pro:generateContent"),
            "gemini-2.5-pro",
            false,
        ),
    ] {
        let request = LlmRequest {
            headers: Map::from_iter([
                (INTERNAL_DISPATCH_URL_HEADER.to_string(), json!(url)),
                (
                    INTERNAL_DISPATCH_ROUTE_HEADER.to_string(),
                    json!("gemini.generate_content"),
                ),
            ]),
            content: json!({"model": model, "contents": []}),
        };
        let effective = effective_dispatch_request(
            &Bytes::from_static(b"{}"),
            &HeaderMap::new(),
            Some(&request),
            source,
            ProviderRoute::GeminiGenerateContent,
            None,
        );
        assert_eq!(
            validate_dispatch_target(
                ProviderRoute::GeminiGenerateContent,
                &effective,
                Some(&request),
                None
            )
            .is_err(),
            rejected,
            "{url} with {model}"
        );
    }
}

#[tokio::test]
async fn gemini_long_malformed_field_names_are_rejected() {
    let underscores = "_".repeat(1 << 20);
    assert!(request::snake_to_camel(&format!("a{underscores}")).is_none());
    assert!(request::snake_to_camel(&underscores).is_none());
    let mut body = serde_json::Map::new();
    body.insert("contents".into(), json!([]));
    body.insert(format!("a{underscores}"), json!(1));
    assert!(prepare_gemini_body(Value::Object(body)).await.is_err());
    assert_eq!(
        request::snake_to_camel("max_output_tokens").as_deref(),
        Some("maxOutputTokens")
    );
}

#[test]
fn non_gemini_sources_cannot_target_unreadable_gemini_paths() {
    let source = "https://api.openai.com/v1/chat/completions";
    let base = "https://generativelanguage.googleapis.com";
    for (url, rejected) in [
        (
            format!("{base}/v1beta/models/gemini-2.5-pro:streamGenerateContent"),
            true,
        ),
        (
            format!("{base}/v1/models/gemini-2.5-pro:generateContent"),
            true,
        ),
        (
            format!("{base}/v1beta/models/gemini-2.5-pro:generateContent"),
            false,
        ),
    ] {
        let request = LlmRequest {
            headers: Map::from_iter([
                (INTERNAL_DISPATCH_URL_HEADER.to_string(), json!(url)),
                (
                    INTERNAL_DISPATCH_ROUTE_HEADER.to_string(),
                    json!("gemini.generate_content"),
                ),
            ]),
            content: json!({"contents": []}),
        };
        let effective = effective_dispatch_request(
            &Bytes::from_static(b"{}"),
            &HeaderMap::new(),
            Some(&request),
            source,
            ProviderRoute::OpenAiChatCompletions,
            None,
        );
        assert_eq!(
            validate_dispatch_target(
                ProviderRoute::OpenAiChatCompletions,
                &effective,
                Some(&request),
                None
            )
            .is_err(),
            rejected,
            "{url}"
        );
    }
}

#[test]
fn gemini_stream_generate_content_shares_the_route_and_reports_its_action() {
    let path = "/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse";
    assert_eq!(
        ProviderRoute::from_path(path),
        Some(ProviderRoute::GeminiGenerateContent)
    );
    assert_eq!(
        routes::gemini_model_and_action(path),
        Some(("gemini-2.5-flash", routes::GeminiAction::Stream))
    );
    assert_eq!(
        routes::gemini_model_and_action("/v1beta/models/gemini-2.5-flash:generateContent"),
        Some(("gemini-2.5-flash", routes::GeminiAction::Generate))
    );
    for path in [
        "/v1beta/models/:streamGenerateContent",
        "/v1beta/models/..:streamGenerateContent",
        "/v1beta/models/tuned/model:streamGenerateContent",
        "/v1/models/gemini-2.5-flash:streamGenerateContent",
    ] {
        assert_eq!(ProviderRoute::from_path(path), None, "{path}");
    }
}

#[test]
fn gemini_stream_format_follows_the_action_and_alt() {
    use request::StreamFormat::{JsonArray, Sse};
    for (query, streaming, expected) in [
        (None, false, Some(Sse)),
        (Some("alt=json"), false, Some(Sse)),
        (Some("alt=sse"), false, None),
        (None, true, Some(JsonArray)),
        (Some("alt=json"), true, Some(JsonArray)),
        (Some("alt=sse"), true, Some(Sse)),
        (Some("%24alt=sse"), true, Some(Sse)),
        (Some("alt=sse&alt=sse"), true, Some(Sse)),
        (Some("alt=sse&alt=json"), true, None),
        (Some("alt=proto"), true, None),
        (Some("%24ct=text%2Fplain"), true, None),
        (Some("callback=f"), true, None),
    ] {
        assert_eq!(
            request::gemini_stream_format(query, streaming).ok(),
            expected,
            "{query:?} streaming={streaming}"
        );
    }
}

async fn prepare_gemini_stream(path_and_query: &'static str) -> PreparedGatewayRequest {
    let path = path_and_query.split('?').next().unwrap();
    let request = Request::post(path_and_query)
        .header("x-goog-api-key", "caller-key")
        .header("content-type", "application/json")
        .body(Body::from(r#"{"contents":[],"stream":false}"#))
        .unwrap();
    prepare_gateway_request(
        &GatewayConfig::default(),
        request,
        environment_authorization(),
        path,
    )
    .await
    .unwrap()
}

#[tokio::test]
async fn gemini_stream_requests_are_prepared_as_streaming_in_the_requested_format() {
    let sse =
        prepare_gemini_stream("/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse")
            .await;
    assert!(sse.streaming);
    assert_eq!(sse.stream_format, request::StreamFormat::Sse);
    let array =
        prepare_gemini_stream("/v1beta/models/gemini-2.5-flash:streamGenerateContent").await;
    assert!(array.streaming);
    assert_eq!(array.stream_format, request::StreamFormat::JsonArray);
    let buffered = prepare_gemini_stream("/v1beta/models/gemini-2.5-flash:generateContent").await;
    assert!(!buffered.streaming);
}

#[test]
fn intercepts_cannot_change_the_requested_stream_format() {
    use request::StreamFormat::{JsonArray, Sse};
    let base = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash";
    let source = format!("{base}:streamGenerateContent?alt=sse");
    for (target_url, route, source_stream, rejected) in [
        (
            format!("{base}:streamGenerateContent?alt=sse"),
            "gemini.generate_content",
            Some(Sse),
            false,
        ),
        (
            format!("{base}:streamGenerateContent"),
            "gemini.generate_content",
            Some(Sse),
            true,
        ),
        (
            format!("{base}:generateContent"),
            "gemini.generate_content",
            Some(Sse),
            true,
        ),
        (
            format!("{base}:streamGenerateContent?alt=sse"),
            "gemini.generate_content",
            None,
            true,
        ),
        (
            format!("{base}:streamGenerateContent"),
            "gemini.generate_content",
            Some(JsonArray),
            false,
        ),
        (
            "https://api.openai.com/v1/chat/completions".to_string(),
            "openai_chat",
            Some(JsonArray),
            true,
        ),
        (
            "https://api.openai.com/v1/chat/completions".to_string(),
            "openai_chat",
            Some(Sse),
            true,
        ),
    ] {
        let request = LlmRequest {
            headers: Map::from_iter([
                (INTERNAL_DISPATCH_URL_HEADER.to_string(), json!(target_url)),
                (INTERNAL_DISPATCH_ROUTE_HEADER.to_string(), json!(route)),
            ]),
            content: json!({"model": "gemini-2.5-flash", "contents": []}),
        };
        let effective = effective_dispatch_request(
            &Bytes::from_static(b"{}"),
            &HeaderMap::new(),
            Some(&request),
            &source,
            ProviderRoute::GeminiGenerateContent,
            None,
        );
        assert_eq!(
            validate_dispatch_target(
                ProviderRoute::GeminiGenerateContent,
                &effective,
                Some(&request),
                source_stream
            )
            .is_err(),
            rejected,
            "{target_url} from {source_stream:?}"
        );
    }
}

#[test]
fn gemini_stream_errors_use_the_google_error_shape_in_both_formats() {
    let frame = encode_sse_error_frame(ProviderRoute::GeminiGenerateContent, 0);
    let text = String::from_utf8(frame.to_vec()).unwrap();
    let data: Value = serde_json::from_str(text.trim().strip_prefix("data: ").unwrap()).unwrap();
    assert_eq!(data["error"]["code"], 500);
    assert_eq!(data["error"]["status"], "INTERNAL");

    let body = stream_failure_body(
        ProviderRoute::GeminiGenerateContent,
        request::StreamFormat::JsonArray,
    );
    let elements: Vec<Value> = serde_json::from_slice(&body).unwrap();
    assert_eq!(elements.len(), 1);
    assert_eq!(elements[0]["error"]["status"], "INTERNAL");

    assert_eq!(
        stream_content_type(request::StreamFormat::Sse),
        "text/event-stream"
    );
    assert_eq!(
        stream_content_type(request::StreamFormat::JsonArray),
        "application/json"
    );
}

#[test]
fn streams_from_other_providers_keep_their_redirect_rules() {
    let source = "https://api.openai.com/v1/chat/completions";
    let request = LlmRequest {
        headers: Map::from_iter([
            (
                INTERNAL_DISPATCH_URL_HEADER.to_string(),
                json!("https://openai.example/v1/chat/completions"),
            ),
            (
                INTERNAL_DISPATCH_ROUTE_HEADER.to_string(),
                json!("openai_chat"),
            ),
        ]),
        content: json!({"model": "gpt-test", "messages": [], "stream": true}),
    };
    let effective = effective_dispatch_request(
        &Bytes::from_static(b"{}"),
        &HeaderMap::new(),
        Some(&request),
        source,
        ProviderRoute::OpenAiChatCompletions,
        None,
    );
    assert!(
        validate_dispatch_target(
            ProviderRoute::OpenAiChatCompletions,
            &effective,
            Some(&request),
            Some(request::StreamFormat::Sse)
        )
        .is_ok()
    );
}

#[test]
fn streams_cannot_be_redirected_from_other_providers_to_gemini() {
    let source = "https://api.openai.com/v1/chat/completions";
    let request = LlmRequest {
        headers: Map::from_iter([
            (
                INTERNAL_DISPATCH_URL_HEADER.to_string(),
                json!(
                    "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
                ),
            ),
            (
                INTERNAL_DISPATCH_ROUTE_HEADER.to_string(),
                json!("gemini.generate_content"),
            ),
        ]),
        content: json!({"model": "gpt-test", "messages": [], "stream": true}),
    };
    let effective = effective_dispatch_request(
        &Bytes::from_static(b"{}"),
        &HeaderMap::new(),
        Some(&request),
        source,
        ProviderRoute::OpenAiChatCompletions,
        None,
    );
    assert!(
        validate_dispatch_target(
            ProviderRoute::OpenAiChatCompletions,
            &effective,
            Some(&request),
            Some(request::StreamFormat::Sse)
        )
        .is_err()
    );
}

#[test]
fn gemini_dispatch_body_never_carries_the_exposed_stream_mode() {
    let source = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse";
    let request = LlmRequest {
        headers: Map::new(),
        content: json!({
            "model": "gemini-2.5-flash",
            "stream": true,
            "contents": [{"role": "user", "parts": [{"text": "edited"}]}]
        }),
    };
    let effective = effective_dispatch_request(
        &Bytes::from_static(br#"{"contents":[]}"#),
        &HeaderMap::new(),
        Some(&request),
        source,
        ProviderRoute::GeminiGenerateContent,
        None,
    );
    let sent: Value = serde_json::from_slice(&effective.body_bytes).unwrap();
    assert!(sent.get("stream").is_none());
    assert!(sent.get("model").is_none());
    assert_eq!(sent["contents"][0]["parts"][0]["text"], "edited");
}
