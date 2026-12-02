// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Publication rules for managed LLM redaction callbacks.

use std::{future::Future, sync::Arc};

use nemo_relay_types::{
    Json,
    api::{
        llm::LlmRequest,
        runtime::{
            LlmSanitizeRequestContext, LlmSanitizeRequestFn, LlmSanitizeResponseContext,
            LlmSanitizeResponseFn,
        },
    },
    error::Result,
};

/// Caller-supplied annotations may contain data absent from the recording body.
pub(super) fn request<Fut>(
    edit: impl Fn(LlmRequest, LlmSanitizeRequestContext) -> Fut + Send + Sync + 'static,
) -> LlmSanitizeRequestFn
where
    Fut: Future<Output = Result<Option<LlmRequest>>> + Send + 'static,
{
    Arc::new(move |request, context| {
        context.annotation_refresh.require();
        Box::pin(edit(request, context))
    })
}

/// A derived gateway turn must also inherit the accepted response or omission.
pub(super) fn response<Fut>(
    edit: impl Fn(Json, LlmSanitizeResponseContext) -> Fut + Send + Sync + 'static,
) -> LlmSanitizeResponseFn
where
    Fut: Future<Output = Result<Option<Json>>> + Send + 'static,
{
    Arc::new(move |response, context| {
        context.annotation_refresh.require_for_telemetry_reuse();
        Box::pin(edit(response, context))
    })
}
