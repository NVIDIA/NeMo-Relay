// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Event projection adapters. Provider rendering belongs to the codec.

use nemo_relay_codecs::resolve::{ProviderSurface, request_codec, response_codec};
use nemo_relay_types::{
    Json,
    api::llm::LlmRequest,
    codec::{request::AnnotatedLlmRequest, response::AnnotatedLlmResponse},
    error::Result,
};

pub(super) fn render_request(
    surface: ProviderSurface,
    request: &AnnotatedLlmRequest,
) -> Result<Option<LlmRequest>> {
    match request_codec(surface).redaction() {
        Some(capability) => capability.project_request(request),
        None => Ok(None),
    }
}

pub(super) fn render_response(
    surface: ProviderSurface,
    response: &AnnotatedLlmResponse,
) -> Result<Option<Json>> {
    match response_codec(surface).redaction() {
        Some(capability) => capability.project_response(response),
        None => Ok(None),
    }
}

#[cfg(test)]
#[path = "../tests/unit/trajectory_projection_tests.rs"]
mod tests;
