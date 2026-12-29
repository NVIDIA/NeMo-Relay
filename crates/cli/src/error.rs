// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use axum::Json;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use nemo_relay_types::error::{FlowError, UpstreamFailure};
use serde::Serialize;
use serde_json::{Map, Value, json};
use strum::Display;

use crate::bootstrap::startup_failure::StartupFailure;

pub(crate) const REQUIRED_WORKER_UNAVAILABLE_TYPE: &str = "nemo_relay_required_worker_unavailable";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Display)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub(crate) enum PluginLifecycleFailureKind {
    Failed,
    NotFound,
    Refused,
}

pub(crate) type PluginLifecycleErrorContext<'a> = (
    &'static str,
    Option<&'a str>,
    PluginLifecycleFailureKind,
    Option<&'static str>,
    &'a str,
);

/// An allowlisted operational reason for an MCP command failure.
///
/// Values are intentionally static: source errors can contain local paths, endpoints, or
/// configuration values and must remain on stderr rather than becoming operational log fields.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Display)]
#[serde(rename_all = "snake_case")]
#[strum(serialize_all = "snake_case")]
pub(crate) enum McpFailureReason {
    GenerationCaptureFailed,
    GatewayConfigurationFailed,
    HeartbeatConfigurationFailed,
    GatewayAcquisitionFailed,
    StdinReaderStartFailed,
    GatewayHeartbeatTaskFailed,
    GenerationLifecycleInvalid,
    GenerationLifecycleInvalidDuringRecovery,
    GatewayLifecycleVerificationTaskFailed,
    GatewayRecoveryTaskFailed,
    GatewayRecoveryFailed,
    GatewayLeaseClosedDuringRecovery,
    GatewayRecoveredThenUnhealthy,
    GatewayRecoveredThenReplaced,
    GatewayMonitorTaskFailed,
    TransparentGatewayInitialVerificationFailed,
    TransparentGatewayHeartbeatVerificationFailed,
    TransparentGatewayUnavailable,
    TransparentGatewayReplaced,
    StdinFrameReadFailed,
    McpResponseSerializationFailed,
    StdoutWriteFailed,
    StdoutFlushFailed,
    UnknownMcpFailure,
}

impl McpFailureReason {
    pub(crate) fn as_str(self) -> &'static str {
        match self {
            Self::GenerationCaptureFailed => "generation_capture_failed",
            Self::GatewayConfigurationFailed => "gateway_configuration_failed",
            Self::HeartbeatConfigurationFailed => "heartbeat_configuration_failed",
            Self::GatewayAcquisitionFailed => "gateway_acquisition_failed",
            Self::StdinReaderStartFailed => "stdin_reader_start_failed",
            Self::GatewayHeartbeatTaskFailed => "gateway_heartbeat_task_failed",
            Self::GenerationLifecycleInvalid => "generation_lifecycle_invalid",
            Self::GenerationLifecycleInvalidDuringRecovery => {
                "generation_lifecycle_invalid_during_recovery"
            }
            Self::GatewayLifecycleVerificationTaskFailed => {
                "gateway_lifecycle_verification_task_failed"
            }
            Self::GatewayRecoveryTaskFailed => "gateway_recovery_task_failed",
            Self::GatewayRecoveryFailed => "gateway_recovery_failed",
            Self::GatewayLeaseClosedDuringRecovery => "gateway_lease_closed_during_recovery",
            Self::GatewayRecoveredThenUnhealthy => "gateway_recovered_then_unhealthy",
            Self::GatewayRecoveredThenReplaced => "gateway_recovered_then_replaced",
            Self::GatewayMonitorTaskFailed => "gateway_monitor_task_failed",
            Self::TransparentGatewayInitialVerificationFailed => {
                "transparent_gateway_initial_verification_failed"
            }
            Self::TransparentGatewayHeartbeatVerificationFailed => {
                "transparent_gateway_heartbeat_verification_failed"
            }
            Self::TransparentGatewayUnavailable => "transparent_gateway_unavailable",
            Self::TransparentGatewayReplaced => "transparent_gateway_replaced",
            Self::StdinFrameReadFailed => "stdin_frame_read_failed",
            Self::McpResponseSerializationFailed => "mcp_response_serialization_failed",
            Self::StdoutWriteFailed => "stdout_write_failed",
            Self::StdoutFlushFailed => "stdout_flush_failed",
            Self::UnknownMcpFailure => "unknown_mcp_failure",
        }
    }
}

#[derive(Debug)]
pub(crate) struct RequiredPluginStartupFailure {
    pub(crate) plugin_id: String,
    pub(crate) message: String,
}

fn required_plugin_startup_lines(failures: &[RequiredPluginStartupFailure]) -> String {
    failures
        .iter()
        .map(|failure| format!("- {}: {}", failure.plugin_id, failure.message))
        .collect::<Vec<_>>()
        .join("\n")
}

#[derive(Debug, thiserror::Error)]
pub(crate) enum CliError {
    #[error("guardrail rejected: {0}")]
    GuardrailRejected(String),
    #[error("required plugin worker is unavailable")]
    RequiredWorkerUnavailable,
    #[error("invalid hook payload: {0}")]
    InvalidPayload(String),
    #[error("payload too large: {0}")]
    PayloadTooLarge(String),
    #[error("unauthorized gateway client: {0}")]
    Unauthorized(String),
    /// The upstream needs an OpenID Connect sign-in that is missing or no longer valid.
    #[error("sign-in required: {0}")]
    SignInRequired(String),
    /// An OpenID Connect sign-in did not complete.
    #[error(transparent)]
    SignIn(#[from] crate::oidc::SignInError),
    /// The daemon definitively rejected the route credential; retrying cannot succeed.
    #[error("route credential rejected: {0}")]
    RouteCredentialRejected(String),
    #[error("gateway upstream error: {0}")]
    Upstream(reqwest::Error),
    #[error("upstream forwarding error: {0}")]
    UpstreamTransport(#[from] crate::daemon::common::transport::TransportError),
    #[error("{0}")]
    ProviderFailure(UpstreamFailure),
    #[error("hook gateway returned HTTP {status}: {message}")]
    HookHttpFailure { status: StatusCode, message: String },
    #[error("http error: {0}")]
    Http(#[from] http::Error),
    #[error("io error: {0}")]
    Io(#[from] std::io::Error),
    #[error("installer error: {0}")]
    Install(String),
    #[error("configuration error: {0}")]
    Config(String),
    #[error(
        "configuration error: required dynamic plugin startup preflight failed:\n{}",
        required_plugin_startup_lines(.0)
    )]
    RequiredPluginStartup(Vec<RequiredPluginStartupFailure>),
    #[error("launcher error: {0}")]
    Launch(String),
    #[error("Relay gateway startup failed: {failure}; {remediation}")]
    GatewayStartup {
        failure: StartupFailure,
        remediation: &'static str,
    },
    /// The daemon is at a capacity limit and suggested how long to wait before retrying.
    #[error("launcher error: {message}")]
    ControlBusy {
        message: String,
        retry_after: std::time::Duration,
    },
    #[error("{source}")]
    McpFailure {
        reason: McpFailureReason,
        #[source]
        source: Box<CliError>,
    },
    #[error("nemo-relay hook forward failed: {source}")]
    HookDelivery {
        #[source]
        source: Box<CliError>,
    },
    #[error("{message}")]
    PluginLifecycle {
        command: &'static str,
        target: Option<String>,
        kind: PluginLifecycleFailureKind,
        code: Option<&'static str>,
        message: String,
    },
    #[error("NeMo Relay runtime error: {0}")]
    Flow(#[from] nemo_relay_types::error::FlowError),
}

impl CliError {
    pub(crate) fn with_mcp_failure_reason(self, reason: McpFailureReason) -> Self {
        match self {
            Self::McpFailure { .. } => self,
            source => Self::McpFailure {
                reason,
                source: Box::new(source),
            },
        }
    }

    pub(crate) fn mcp_failure_reason(&self) -> Option<McpFailureReason> {
        match self {
            Self::McpFailure { reason, .. } => Some(*reason),
            _ => None,
        }
    }

    pub(crate) fn log_kind(&self) -> &'static str {
        match self {
            Self::GuardrailRejected(_) => "guardrail_rejected",
            Self::RequiredWorkerUnavailable => "required_worker_unavailable",
            Self::InvalidPayload(_) => "invalid_payload",
            Self::PayloadTooLarge(_) => "payload_too_large",
            Self::Unauthorized(_) => "unauthorized",
            Self::SignInRequired(_) => "sign_in_required",
            Self::SignIn(_) => "sign_in",
            Self::RouteCredentialRejected(_) => "route_credential_rejected",
            Self::Upstream(_) | Self::UpstreamTransport(_) => "upstream",
            Self::ProviderFailure(_) => "provider_failure",
            Self::HookHttpFailure { .. } => "hook_http",
            Self::Http(_) => "http",
            Self::Io(_) => "io",
            Self::Install(_) => "install",
            Self::Config(_) | Self::RequiredPluginStartup(_) => "configuration",
            Self::Launch(_) | Self::GatewayStartup { .. } | Self::ControlBusy { .. } => "launch",
            Self::McpFailure { source, .. } => source.log_kind(),
            Self::HookDelivery { source } => source.log_kind(),
            Self::PluginLifecycle { .. } => "plugin_lifecycle",
            Self::Flow(FlowError::GuardrailRejected(_)) => "guardrail_rejected",
            Self::Flow(_) => "runtime",
        }
    }

    pub(crate) fn guardrail_rejection_reason(&self) -> Option<&str> {
        match self {
            Self::GuardrailRejected(reason) => Some(reason),
            Self::Flow(FlowError::GuardrailRejected(reason)) => Some(reason),
            Self::McpFailure { source, .. } => source.guardrail_rejection_reason(),
            Self::HookDelivery { source } => source.guardrail_rejection_reason(),
            _ => None,
        }
    }

    pub(crate) fn as_plugin_lifecycle_error_context(
        &self,
    ) -> Option<PluginLifecycleErrorContext<'_>> {
        match self {
            Self::PluginLifecycle {
                command,
                target,
                kind,
                code,
                message,
            } => Some((command, target.as_deref(), *kind, *code, message.as_str())),
            Self::McpFailure { source, .. } => source.as_plugin_lifecycle_error_context(),
            _ => None,
        }
    }
}

impl IntoResponse for CliError {
    // Maps gateway errors into a compact JSON HTTP response. Bad hook payloads are client errors,
    // network-level upstream failures are bad gateway responses, provider failures mirror the
    // upstream status when available, and local install/config/runtime faults remain internal
    // errors so callers do not mistake them for agent policy decisions.
    fn into_response(self) -> Response {
        let message = self.to_string();
        let guardrail_reason = self.guardrail_rejection_reason().map(ToOwned::to_owned);
        let status = if guardrail_reason.is_some() {
            StatusCode::FORBIDDEN
        } else {
            response_status(&self)
        };
        let error_type = if guardrail_reason.is_some() {
            "nemo_relay_guardrail_rejected"
        } else if matches!(self, Self::RequiredWorkerUnavailable) {
            REQUIRED_WORKER_UNAVAILABLE_TYPE
        } else {
            "nemo_relay_gateway_error"
        };
        let mut error = Map::from_iter([
            ("message".to_string(), json!(message)),
            ("type".to_string(), json!(error_type)),
        ]);
        if let Some(reason) = guardrail_reason {
            error.insert("reason".to_string(), json!(reason));
        }
        let body = Json(json!({
            "error": Value::Object(error)
        }));
        (status, body).into_response()
    }
}

fn response_status(error: &CliError) -> StatusCode {
    match error {
        CliError::PayloadTooLarge(_) => StatusCode::PAYLOAD_TOO_LARGE,
        CliError::Unauthorized(_)
        | CliError::RouteCredentialRejected(_)
        | CliError::SignInRequired(_) => StatusCode::UNAUTHORIZED,
        CliError::InvalidPayload(_) => StatusCode::BAD_REQUEST,
        CliError::RequiredWorkerUnavailable => StatusCode::SERVICE_UNAVAILABLE,
        CliError::HookHttpFailure { status, .. } => *status,
        CliError::SignIn(crate::oidc::SignInError::DiscoveryFailed { .. }) => {
            StatusCode::BAD_GATEWAY
        }
        CliError::SignIn(crate::oidc::SignInError::TemporarilyUnavailable(_)) => {
            StatusCode::SERVICE_UNAVAILABLE
        }
        CliError::SignIn(
            crate::oidc::SignInError::DeviceRequestFailed { .. }
            | crate::oidc::SignInError::RefreshRejected { .. },
        ) => StatusCode::BAD_GATEWAY,
        CliError::Upstream(_) | CliError::UpstreamTransport(_) => StatusCode::BAD_GATEWAY,
        CliError::ProviderFailure(failure) | CliError::Flow(FlowError::Upstream(failure)) => {
            failure
                .status
                .and_then(|status| StatusCode::from_u16(status).ok())
                .unwrap_or(StatusCode::BAD_GATEWAY)
        }
        CliError::McpFailure { source, .. } | CliError::HookDelivery { source } => {
            response_status(source)
        }
        _ => StatusCode::INTERNAL_SERVER_ERROR,
    }
}

impl From<reqwest::Error> for CliError {
    fn from(error: reqwest::Error) -> Self {
        // A transport error's URL can carry credentials, such as Gemini's `key` query parameter,
        // and the rendered message reaches clients and logs.
        Self::Upstream(error.without_url())
    }
}

#[cfg(test)]
#[path = "../tests/coverage/shared/error_tests.rs"]
mod tests;
