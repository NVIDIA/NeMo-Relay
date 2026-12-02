// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{collections::BTreeMap, future::Future, pin::Pin, sync::Arc};

use nemo_relay_plugin_host::{PluginRegistrationContext, Result};
use nemo_relay_types::{Json, codec::redaction::NormalizedEdits};

use super::builtin::{
    is_valid_json_pointer, log_llm_payload_omitted, normalized_request_document,
    normalized_response_document, remove_stale_tokens, token_evidence,
};
use super::component::{PiiRedactionConfig, register_gateway_prompt_omission};

/// Normalized telemetry document passed to an opted-in local provider.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum LocalDocument {
    /// Serialized request annotation, excluding transport headers.
    Request,
    /// Serialized response annotation, including codec-normalized reasoning.
    Response,
}

/// Detect and replace sensitive strings in a codec-normalized telemetry document.
///
/// Return exact RFC 6901 pointers to string leaves and their complete replacement
/// strings. An empty map approves the document. An error requests omission.
/// The callback may borrow the document across awaits.
pub type LocalTextDetector = Arc<
    dyn for<'a> Fn(
            LocalDocument,
            &'a Json,
        )
            -> Pin<Box<dyn Future<Output = Result<BTreeMap<String, String>>> + Send + 'a>>
        + Send
        + Sync,
>;

async fn sanitized_document(
    detect: &LocalTextDetector,
    kind: LocalDocument,
    baseline: &Json,
) -> Option<Json> {
    let replacements = detect(kind, baseline).await.ok()?;
    let mut edited = baseline.clone();
    for (pointer, replacement) in replacements {
        if !is_valid_json_pointer(&pointer) {
            return None;
        }
        let Json::String(text) = edited.pointer_mut(&pointer)? else {
            return None;
        };
        *text = replacement;
    }
    Some(edited)
}

/// Register codec-managed LLM telemetry editing from a local provider’s registration callback.
///
/// Pass the provider's config and registration context to preserve its surface flags,
/// priority, and namespace. The active codec must support normalized editing. Relay
/// omits the recording payload when coverage, detection, or projection fails.
/// The provider can register its other surfaces separately on the same context.
pub fn register_local_llm_edits(
    config: &PiiRedactionConfig,
    ctx: &mut dyn PluginRegistrationContext,
    detect: LocalTextDetector,
) -> Result<()> {
    if config.input {
        let detect = detect.clone();
        ctx.register_llm_sanitize_request_guardrail(
            "input",
            config.priority,
            Arc::new(move |request, context| {
                let detect = detect.clone();
                context.annotation_refresh.require();
                Box::pin(async move {
                    let edited = async {
                        let codec = context.resolve_codec()?;
                        let capability = codec.redaction()?;
                        if !capability.covers_normalized_input(&request) {
                            return None;
                        }
                        let baseline =
                            normalized_request_document(codec.as_ref(), &request, |_| true)?;
                        let sanitized =
                            sanitized_document(&detect, LocalDocument::Request, &baseline).await?;
                        capability
                            .edit_request(
                                &request,
                                NormalizedEdits {
                                    baseline: &baseline,
                                    sanitized: &sanitized,
                                    require_complete_output: false,
                                },
                            )
                            .ok()?
                    }
                    .await;
                    if edited.is_none() {
                        log_llm_payload_omitted(
                            "request",
                            context.codec(),
                            "local normalized edit unavailable",
                        );
                    }
                    Ok(edited)
                })
            }),
        )?;
        register_gateway_prompt_omission(ctx, None, config.priority)?;
    }
    if config.output {
        ctx.register_llm_sanitize_response_guardrail(
            "output",
            config.priority,
            Arc::new(move |payload, context| {
                let detect = detect.clone();
                context.annotation_refresh.require_for_telemetry_reuse();
                Box::pin(async move {
                    let edited = async {
                        let codec = context.resolve_codec()?;
                        let capability = codec.redaction()?;
                        if !capability.covers_normalized_output(&payload) {
                            return None;
                        }
                        let baseline =
                            normalized_response_document(codec.as_ref(), &payload, |_| true)?;
                        let sanitized =
                            sanitized_document(&detect, LocalDocument::Response, &baseline).await?;
                        let edited = capability
                            .edit_response(
                                &payload,
                                NormalizedEdits {
                                    baseline: &baseline,
                                    sanitized: &sanitized,
                                    require_complete_output: true,
                                },
                            )
                            .ok()??;
                        Some(remove_stale_tokens(edited, &token_evidence(&payload)))
                    }
                    .await;
                    if edited.is_none() {
                        log_llm_payload_omitted(
                            "response",
                            context.codec(),
                            "local normalized edit unavailable",
                        );
                    }
                    Ok(edited)
                })
            }),
        )?;
    }
    Ok(())
}
