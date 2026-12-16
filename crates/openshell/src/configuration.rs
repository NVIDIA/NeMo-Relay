// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Configuration shared by the Relay CLI and embedded OpenShell hosts.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
/// Named checks to advertise to OpenShell.
pub struct OpenShellMiddlewareConfig {
    /// Check to run on an HTTP request.
    pub http_request: Option<OpenShellRequestCheck>,
    /// Named check to run on an HTTP response.
    pub http_response: Option<String>,
    /// Named check to run on a WebSocket session.
    pub websocket: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
/// Request callback selection.
pub enum OpenShellRequestCheck {
    /// Select a named traffic callback.
    Traffic(String),
    /// Reuse an existing LLM request intercept.
    Legacy(OpenShellLegacyRequestCheck),
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
/// An existing LLM request intercept and its input format.
pub struct OpenShellLegacyRequestCheck {
    /// Name of the existing LLM request intercept.
    pub legacy_intercept: String,
    /// Format supplied to the intercept.
    pub input: OpenShellLegacyInput,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
/// Input supplied to an existing LLM request intercept.
pub enum OpenShellLegacyInput {
    /// Supply the decoded model request.
    Decoded,
    /// Supply the original provider JSON.
    ProviderJson,
}
