// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;

use nemo_relay_types::error::{FlowError, UpstreamFailure, UpstreamFailureClass};

use super::*;

#[test]
fn log_kinds_cover_every_operational_error_class() {
    let upstream = reqwest::Client::new()
        .get("not a valid URL")
        .build()
        .expect_err("invalid URL should produce a reqwest error");
    let http = http::Request::builder()
        .uri("not a valid URI")
        .body(())
        .expect_err("invalid URI should produce an HTTP error");
    let errors = [
        (
            CliError::HookHttpFailure {
                status: StatusCode::FORBIDDEN,
                message: "denied".into(),
            },
            "hook_http",
        ),
        (
            CliError::GuardrailRejected("blocked".into()),
            "guardrail_rejected",
        ),
        (
            CliError::InvalidPayload("invalid".into()),
            "invalid_payload",
        ),
        (
            CliError::PayloadTooLarge("large".into()),
            "payload_too_large",
        ),
        (
            CliError::Unauthorized("missing token".into()),
            "unauthorized",
        ),
        (CliError::Upstream(upstream), "upstream"),
        (
            CliError::ProviderFailure(UpstreamFailure {
                status: Some(503),
                body: "unavailable".into(),
                headers: BTreeMap::new(),
                class: UpstreamFailureClass::ModelUnavailable,
            }),
            "provider_failure",
        ),
        (CliError::Http(http), "http"),
        (CliError::Io(std::io::Error::other("io")), "io"),
        (CliError::Install("install".into()), "install"),
        (CliError::Config("config".into()), "configuration"),
        (CliError::RequiredPluginStartup(Vec::new()), "configuration"),
        (CliError::Launch("launch".into()), "launch"),
        (
            CliError::GatewayStartup {
                failure: serde_json::from_value(json!({
                    "kind": "gateway",
                    "message": "plugin rejected",
                }))
                .unwrap(),
                remediation: "restart the coding agent",
            },
            "launch",
        ),
        (
            CliError::Launch("launch".into())
                .with_mcp_failure_reason(McpFailureReason::GatewayRecoveryFailed),
            "launch",
        ),
        (
            CliError::HookDelivery {
                source: Box::new(CliError::Install("hook transport".into())),
            },
            "install",
        ),
        (
            CliError::PluginLifecycle {
                command: "add",
                target: None,
                kind: PluginLifecycleFailureKind::Failed,
                code: None,
                message: "plugin".into(),
            },
            "plugin_lifecycle",
        ),
        (
            CliError::Flow(FlowError::Internal("runtime".into())),
            "runtime",
        ),
    ];

    for (error, expected) in errors {
        assert_eq!(error.log_kind(), expected);
    }
}

#[test]
fn required_plugin_startup_failures_list_one_plugin_per_line() {
    let error = CliError::RequiredPluginStartup(vec![
        RequiredPluginStartupFailure {
            plugin_id: "acme.unsigned".into(),
            message: "dynamic plugin 'acme.unsigned' requires integrity.signature".into(),
        },
        RequiredPluginStartupFailure {
            plugin_id: "acme.blocked".into(),
            message: "blocked by host policy".into(),
        },
    ]);

    assert_eq!(
        error.to_string(),
        "configuration error: required dynamic plugin startup preflight failed:\n- acme.unsigned: dynamic plugin 'acme.unsigned' requires integrity.signature\n- acme.blocked: blocked by host policy"
    );
    assert_eq!(
        error.into_response().status(),
        StatusCode::INTERNAL_SERVER_ERROR
    );
}

#[test]
fn mcp_failure_reasons_are_static_and_preserve_source_errors() {
    let source = CliError::Launch("secret local detail".into());
    let error = source.with_mcp_failure_reason(McpFailureReason::GatewayRecoveryFailed);

    assert_eq!(
        error.mcp_failure_reason(),
        Some(McpFailureReason::GatewayRecoveryFailed)
    );
    assert_eq!(error.log_kind(), "launch");
    assert_eq!(error.to_string(), "launcher error: secret local detail");

    for reason in [
        McpFailureReason::GenerationCaptureFailed,
        McpFailureReason::GatewayConfigurationFailed,
        McpFailureReason::HeartbeatConfigurationFailed,
        McpFailureReason::GatewayAcquisitionFailed,
        McpFailureReason::StdinReaderStartFailed,
        McpFailureReason::GatewayHeartbeatTaskFailed,
        McpFailureReason::GenerationLifecycleInvalid,
        McpFailureReason::GenerationLifecycleInvalidDuringRecovery,
        McpFailureReason::GatewayLifecycleVerificationTaskFailed,
        McpFailureReason::GatewayRecoveryTaskFailed,
        McpFailureReason::GatewayRecoveryFailed,
        McpFailureReason::GatewayLeaseClosedDuringRecovery,
        McpFailureReason::GatewayRecoveredThenUnhealthy,
        McpFailureReason::GatewayRecoveredThenReplaced,
        McpFailureReason::GatewayMonitorTaskFailed,
        McpFailureReason::TransparentGatewayInitialVerificationFailed,
        McpFailureReason::TransparentGatewayHeartbeatVerificationFailed,
        McpFailureReason::TransparentGatewayUnavailable,
        McpFailureReason::TransparentGatewayReplaced,
        McpFailureReason::StdinFrameReadFailed,
        McpFailureReason::McpResponseSerializationFailed,
        McpFailureReason::StdoutWriteFailed,
        McpFailureReason::StdoutFlushFailed,
        McpFailureReason::UnknownMcpFailure,
    ] {
        assert!(
            reason
                .as_str()
                .bytes()
                .all(|byte| byte.is_ascii_lowercase() || byte == b'_'),
            "{} must be snake case",
            reason.as_str()
        );
    }
}

#[test]
fn http_error_statuses_survive_runtime_and_delivery_wrappers() {
    for status in 400..=599 {
        for variant in 0..4 {
            let failure = UpstreamFailure {
                status: Some(status),
                body: "backend error".into(),
                headers: BTreeMap::new(),
                class: UpstreamFailureClass::Other,
            };
            let error = match variant {
                0 => CliError::ProviderFailure(failure),
                1 => CliError::Flow(FlowError::Upstream(failure)),
                2 => CliError::HookDelivery {
                    source: Box::new(CliError::Flow(FlowError::Upstream(failure))),
                },
                _ => CliError::HookDelivery {
                    source: Box::new(CliError::McpFailure {
                        reason: McpFailureReason::UnknownMcpFailure,
                        source: Box::new(CliError::ProviderFailure(failure)),
                    }),
                },
            };
            assert_eq!(error.into_response().status().as_u16(), status);
        }
    }
    for status in [None, Some(0), Some(1000)] {
        let error = CliError::ProviderFailure(UpstreamFailure {
            status,
            body: "invalid status".into(),
            headers: BTreeMap::new(),
            class: UpstreamFailureClass::Other,
        });
        assert_eq!(error.into_response().status(), StatusCode::BAD_GATEWAY);
    }
}

#[tokio::test]
async fn upstream_transport_errors_return_bad_gateway_without_hook_payload_prefix() {
    use crate::daemon::common::transport::TransportError;
    use http_body_util::BodyExt;

    let error = CliError::UpstreamTransport(TransportError::InsecureDestination);
    assert_eq!(error.log_kind(), "upstream");
    let response = error.into_response();
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    let body = response.into_body().collect().await.unwrap().to_bytes();
    let body: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(
        body["error"]["message"],
        "upstream forwarding error: plain HTTP upstreams are allowed only for loopback hosts; use https"
    );
}

#[tokio::test]
async fn discovery_failures_return_bad_gateway_through_error_wrappers() {
    use http_body_util::BodyExt;

    for wrapper_index in 0..4 {
        let request_error = reqwest::Client::new()
            .get("not a valid URL")
            .build()
            .expect_err("invalid URL should produce a request error");
        let discovery_error = CliError::SignIn(crate::oidc::SignInError::DiscoveryFailed {
            issuer: "https://issuer.example".into(),
            source: request_error,
        });
        let error = match wrapper_index {
            0 => discovery_error,
            1 => discovery_error.with_mcp_failure_reason(McpFailureReason::UnknownMcpFailure),
            2 => CliError::HookDelivery {
                source: Box::new(discovery_error),
            },
            _ => CliError::HookDelivery {
                source: Box::new(
                    discovery_error.with_mcp_failure_reason(McpFailureReason::UnknownMcpFailure),
                ),
            },
        };
        let expected_message = error.to_string();
        assert_eq!(error.log_kind(), "sign_in");
        let response = error.into_response();

        assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
        let body = response.into_body().collect().await.unwrap().to_bytes();
        let body: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(body["error"]["message"], expected_message);
        assert!(
            expected_message
                .contains("could not discover sign-in provider https://issuer.example:")
        );
    }
}

#[tokio::test]
async fn sign_in_failures_preserve_messages_and_http_statuses_through_delivery_wrappers() {
    use crate::oidc::SignInError;
    use http_body_util::BodyExt;

    type ErrorCase = (fn() -> CliError, StatusCode, &'static str);

    let cases: [ErrorCase; 5] = [
        (
            || SignInError::TemporarilyUnavailable("issuer is unavailable".into()).into(),
            StatusCode::SERVICE_UNAVAILABLE,
            "sign-in temporarily unavailable: issuer is unavailable",
        ),
        (
            || {
                SignInError::RefreshRejected {
                    issuer: "https://issuer.example".into(),
                    detail: "invalid_request".into(),
                }
                .into()
            },
            StatusCode::BAD_GATEWAY,
            "https://issuer.example refused the sign-in refresh: invalid_request",
        ),
        (
            || {
                SignInError::DeviceRequestFailed {
                    issuer: "https://issuer.example".into(),
                    source: reqwest::Client::new()
                        .get("not a valid URL")
                        .build()
                        .expect_err("invalid URL must fail"),
                }
                .into()
            },
            StatusCode::BAD_GATEWAY,
            "could not start device sign-in with https://issuer.example: ",
        ),
        (
            || CliError::SignInRequired("run `nemo-relay auth login`".into()),
            StatusCode::UNAUTHORIZED,
            "sign-in required: run `nemo-relay auth login`",
        ),
        (
            || CliError::Config("issuer URL is invalid".into()),
            StatusCode::INTERNAL_SERVER_ERROR,
            "configuration error: issuer URL is invalid",
        ),
    ];
    for (make_error, expected_status, expected_prefix) in cases {
        for wrapper_index in 0..4 {
            let error = make_error();
            let error = match wrapper_index {
                0 => error,
                1 => error.with_mcp_failure_reason(McpFailureReason::UnknownMcpFailure),
                2 => CliError::HookDelivery {
                    source: Box::new(error),
                },
                _ => CliError::HookDelivery {
                    source: Box::new(
                        error.with_mcp_failure_reason(McpFailureReason::UnknownMcpFailure),
                    ),
                },
            };
            let expected_prefix = if wrapper_index >= 2 {
                format!("nemo-relay hook forward failed: {expected_prefix}")
            } else {
                expected_prefix.to_owned()
            };
            let message = error.to_string();
            assert!(message.starts_with(&expected_prefix), "{message}");

            let response = error.into_response();

            assert_eq!(response.status(), expected_status, "{message}");
            let body = response.into_body().collect().await.unwrap().to_bytes();
            let body: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(body["error"]["message"], message);
        }
    }
}

#[test]
fn a_missing_sign_in_is_an_unauthorized_response_that_names_the_fix() {
    let error = CliError::SignInRequired("run `nemo-relay auth login`".into());

    assert_eq!(response_status(&error), StatusCode::UNAUTHORIZED);
    assert_eq!(error.log_kind(), "sign_in_required");
    assert!(error.to_string().contains("nemo-relay auth login"));
}

#[tokio::test]
async fn upstream_errors_do_not_render_their_url() {
    let error = reqwest::Client::new()
        .get("http://127.0.0.1:9/v1beta/models/gemini-2.5-flash:generateContent?key=review-fake")
        .send()
        .await
        .unwrap_err();
    assert!(error.to_string().contains("review-fake"));

    let rendered = CliError::from(error).to_string();

    assert!(!rendered.contains("review-fake"), "{rendered}");
    assert!(!rendered.contains("127.0.0.1:9"), "{rendered}");
}
