// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Configuration shared by the Relay CLI and embedded OpenShell hosts.

use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
/// Named checks to advertise to OpenShell.
pub struct Config {
    /// Check to run on an HTTP request.
    pub http_request: Option<RequestCheck>,
    /// Named check to run on an HTTP response.
    pub http_response: Option<String>,
    /// Traffic check or existing model-request intercept for a WebSocket session.
    pub websocket: Option<RequestCheck>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
/// Callback selection for HTTP requests or WebSocket model messages.
pub enum RequestCheck {
    /// Select a named OpenShell callback.
    Named(String),
    /// Reuse an existing LLM request intercept.
    Legacy(LegacyRequestCheck),
}

#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
/// An existing LLM request intercept and its input format.
pub struct LegacyRequestCheck {
    /// Name of the existing LLM request intercept.
    pub legacy_intercept: String,
    /// Format supplied to the intercept.
    pub input: LegacyInput,
}

#[derive(Debug, Clone, Copy, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
/// Input supplied to an existing LLM request intercept.
pub enum LegacyInput {
    /// Supply the decoded model request.
    Decoded,
    /// Supply the original provider JSON.
    ProviderJson,
}
