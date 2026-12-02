// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use nemo_relay_types::error::{FlowError, UpstreamFailure, UpstreamFailureClass};
use nemo_relay_types::plugin::{http_error_message, parse_http_error_message};

pub(super) fn from_message(message: String) -> FlowError {
    upstream_from_message(&message).unwrap_or(FlowError::Internal(message))
}

pub(super) fn upstream_from_message(message: &str) -> Option<FlowError> {
    let (status, body) = parse_http_error_message(message)?;
    Some(FlowError::Upstream(UpstreamFailure {
        status: Some(status),
        body: body.to_owned(),
        headers: Default::default(),
        class: UpstreamFailureClass::Other,
    }))
}

pub(super) fn to_message(error: &FlowError) -> String {
    if let FlowError::Upstream(failure) = error
        && let Some(status) = failure.status
        && let Ok(message) = http_error_message(status, &failure.body)
    {
        return message;
    }
    error.to_string()
}

/// Prefix a diagnostic with the reporting plugin once per boundary crossing.
pub(super) fn add_reporting_context(message: &mut String, plugin_id: &str) {
    let context = format!("Reported by plugin '{plugin_id}': ");
    if !message.starts_with(&context) {
        message.insert_str(0, &context);
    }
}

/// Adds the host-verified reporting identity without claiming the plugin caused the failure.
pub(super) fn reported_by(
    mut error: FlowError,
    plugin_id: &str,
    boundary: &'static str,
) -> FlowError {
    if let FlowError::Upstream(failure) = &mut error {
        add_reporting_context(&mut failure.body, plugin_id);
        log::error!(
            target: "nemo_relay.plugin",
            event = "plugin_http_error_reported",
            plugin_id,
            boundary,
            status_code = failure.status;
            "Plugin reported an HTTP error"
        );
    }
    error
}

#[cfg(test)]
#[path = "../../tests/unit/plugin_http_reporting_tests.rs"]
mod tests;
