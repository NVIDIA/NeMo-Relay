// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! AdaptiveHintsIntercept: opt-in LLM request intercept that injects AgentHints
//! from HotCache trie.
//!
//! This module provides [`AdaptiveHintsIntercept`], which builds [`AgentHints`] from
//! the prediction trie in [`HotCache`] and injects them into LLM request
//! headers as a request intercept. AdaptiveHintsIntercept is opt-in and synchronously
//! transforms the [`LlmRequest`] before it reaches the callable.

use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::{Arc, RwLock};

use nemo_relay_runtime::api::llm::LlmRequest;
use nemo_relay_runtime::api::runtime::LlmRequestInterceptFn;
use nemo_relay_types::codec::request::AnnotatedLlmRequest;

use crate::context_helpers::{
    extract_scope_path, read_manual_latency_sensitivity, resolve_agent_id,
};
use crate::intercepts::AGENT_HINTS_HEADER_KEY;
use crate::runtime_diagnostics::{Operation, RuntimeDiagnostics};
use crate::trie::builder::SensitivityConfig;
use crate::trie::lookup::PredictionTrieLookup;
use crate::types::cache::HotCache;
use crate::types::metadata::AgentHints;

/// Builds [`AgentHints`] from a trie prediction and optional default hints.
///
/// Falls back to `default_hints` if no prediction is available.
/// Sets `prefix_id` to `"{agent_id}-d{scope_depth}"` per architecture doc.
pub(crate) fn build_agent_hints(
    prediction: Option<&crate::trie::data_models::LlmCallPrediction>,
    default_hints: &Option<AgentHints>,
    agent_id: &str,
    call_index: u32,
    scope_depth: usize,
) -> Option<AgentHints> {
    if let Some(pred) = prediction {
        let scale = SensitivityConfig::default().sensitivity_scale;
        let ls = pred.latency_sensitivity.unwrap_or(1);
        Some(AgentHints {
            osl: pred.output_tokens.p90.round() as u32,
            iat: pred.interarrival_ms.mean.round() as u32,
            priority: (scale as i32 - ls as i32).max(0),
            latency_sensitivity: ls as f64,
            prefix_id: format!("{agent_id}-d{scope_depth}"),
            total_requests: pred.remaining_calls.mean.round() as u32 + call_index,
        })
    } else {
        default_hints.clone()
    }
}

fn apply_manual_latency_override(
    hints: Option<AgentHints>,
    manual_ls: Option<u32>,
    effective_agent_id: &str,
    scope_depth: usize,
) -> Option<AgentHints> {
    match (hints, manual_ls) {
        (Some(mut hints), Some(manual)) => {
            let manual_f = manual as f64;
            if manual_f > hints.latency_sensitivity {
                let scale = SensitivityConfig::default().sensitivity_scale;
                hints.latency_sensitivity = manual_f;
                hints.priority = (scale as i32 - manual_f.round() as i32).max(0);
            }
            Some(hints)
        }
        (Some(hints), None) => Some(hints),
        (None, Some(manual)) => Some(manual_agent_hints(manual, effective_agent_id, scope_depth)),
        (None, None) => None,
    }
}

fn manual_agent_hints(manual: u32, effective_agent_id: &str, scope_depth: usize) -> AgentHints {
    let scale = SensitivityConfig::default().sensitivity_scale;
    AgentHints {
        osl: 0,
        iat: 0,
        priority: (scale as i32 - manual as i32).max(0),
        latency_sensitivity: manual as f64,
        prefix_id: format!("{effective_agent_id}-d{scope_depth}"),
        total_requests: 0,
    }
}

/// Where [`AgentHints`] are written on each request.
#[derive(Debug, Clone)]
struct HintInjection {
    header: bool,
    /// Object keys leading to the body field; empty skips body injection.
    body_path: Vec<String>,
}

impl Default for HintInjection {
    fn default() -> Self {
        Self::new(true, "nvext.agent_hints")
    }
}

impl HintInjection {
    fn new(header: bool, body_path: &str) -> Self {
        let body_path: Vec<String> = body_path.split('.').map(str::to_string).collect();
        // Validation rejects empty segments; skip body injection rather than write an empty key.
        let body_path = if body_path.iter().any(String::is_empty) {
            Vec::new()
        } else {
            body_path
        };
        Self { header, body_path }
    }
}

fn inject_agent_hints(
    request: &mut LlmRequest,
    annotated: &mut Option<AnnotatedLlmRequest>,
    hints: &AgentHints,
    injection: &HintInjection,
) -> bool {
    let Ok(serialized_hints) = serde_json::to_value(hints) else {
        return false;
    };
    let mut wrote_body = false;

    let path = injection.body_path.as_slice();
    let root = match annotated.as_mut() {
        // `metadata` is a modeled request field. Write through it so the codec keeps the
        // caller's existing metadata; an `extra["metadata"]` entry would replace it on encode.
        Some(annotated) if path.len() > 1 && path[0] == "metadata" => annotated
            .metadata
            .get_or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()))
            .as_object_mut()
            .map(|metadata| (metadata, &path[1..])),
        Some(annotated) => Some((&mut annotated.extra, path)),
        None => request.content.as_object_mut().map(|body| (body, path)),
    };
    if let Some((body, path)) = root
        && let Some((field, parents)) = path.split_last()
    {
        // Missing parents are created; a parent that is not an object leaves the body unchanged.
        let mut target = Some(body);
        for key in parents {
            target = target.and_then(|object| {
                object
                    .entry(key.clone())
                    .or_insert_with(|| serde_json::Value::Object(serde_json::Map::new()))
                    .as_object_mut()
            });
        }
        if let Some(target) = target {
            target.insert(field.clone(), serialized_hints.clone());
            wrote_body = true;
        }
    }

    if injection.header {
        request
            .headers
            .insert(AGENT_HINTS_HEADER_KEY.to_string(), serialized_hints);
    }
    wrote_body || injection.header
}

/// Opt-in LLM request intercept that injects [`AgentHints`] into request
/// headers from the prediction trie in [`HotCache`].
///
/// Constructed via [`AdaptiveHintsIntercept::new`] and converted to an
/// [`LlmRequestInterceptFn`] via [`AdaptiveHintsIntercept::into_request_fn`] for
/// registration with the NeMo Relay runtime.
pub struct AdaptiveHintsIntercept {
    hot_cache: Arc<RwLock<HotCache>>,
    agent_id: String,
    call_counter: AtomicU32,
    injection: HintInjection,
    diagnostics: RuntimeDiagnostics,
}

impl AdaptiveHintsIntercept {
    /// Creates a new `AdaptiveHintsIntercept` that writes hints to the request header and to
    /// `nvext.agent_hints` in the body.
    pub fn new(hot_cache: Arc<RwLock<HotCache>>, agent_id: String) -> Self {
        Self {
            hot_cache,
            agent_id,
            call_counter: AtomicU32::new(1),
            injection: HintInjection::default(),
            diagnostics: RuntimeDiagnostics::default(),
        }
    }

    /// Sets whether hints are added as a request header and the dot-separated body path they
    /// are written to.
    pub fn with_injection(mut self, inject_header: bool, inject_body_path: &str) -> Self {
        self.injection = HintInjection::new(inject_header, inject_body_path);
        self
    }

    pub(crate) fn with_diagnostics(mut self, diagnostics: RuntimeDiagnostics) -> Self {
        self.diagnostics = diagnostics;
        self
    }

    fn effective_agent_id(&self) -> String {
        resolve_agent_id().unwrap_or_else(|| self.agent_id.clone())
    }

    fn load_hints(
        &self,
        scope_path: &[String],
        effective_agent_id: &str,
        call_index: u32,
        scope_depth: usize,
    ) -> Option<AgentHints> {
        let cache_guard = match self.hot_cache.read() {
            Ok(guard) => guard,
            Err(error) => {
                drop(error);
                self.diagnostics.poisoned_cache(
                    Operation::HintsLookup,
                    "Could not read cached adaptive hints because the hot-cache lock is poisoned",
                );
                return None;
            }
        };

        if let Some(ref trie) = cache_guard.trie {
            let lookup = PredictionTrieLookup::new(trie);
            let prediction = lookup.find(scope_path, call_index);
            build_agent_hints(
                prediction,
                &cache_guard.agent_hints_default,
                effective_agent_id,
                call_index,
                scope_depth,
            )
        } else {
            cache_guard.agent_hints_default.clone()
        }
    }

    /// Converts this intercept into an [`LlmRequestInterceptFn`] suitable for
    /// registration with [`register_llm_request_intercept`](nemo_relay_runtime::api::registry::register_llm_request_intercept).
    ///
    /// The returned closure reads the HotCache trie, builds AgentHints,
    /// injects them into the request headers and body, and returns the
    /// transformed request.
    pub fn into_request_fn(self) -> LlmRequestInterceptFn {
        let this = Arc::new(self);
        Arc::new(
            move |_name: String,
                  mut request: LlmRequest,
                  mut annotated: Option<AnnotatedLlmRequest>| {
                let this = this.clone();
                let scope_path = extract_scope_path();
                let manual_ls = read_manual_latency_sensitivity();
                let scope_depth = scope_path.len();
                let call_index = this.call_counter.fetch_add(1, Ordering::Relaxed);
                let effective_agent_id = this.effective_agent_id();
                let cached_hints =
                    this.load_hints(&scope_path, &effective_agent_id, call_index, scope_depth);
                let final_hints = apply_manual_latency_override(
                    cached_hints,
                    manual_ls,
                    &effective_agent_id,
                    scope_depth,
                );

                if let Some(hints) = final_hints
                    && (this.injection.header || !this.injection.body_path.is_empty())
                    && !inject_agent_hints(&mut request, &mut annotated, &hints, &this.injection)
                {
                    this.diagnostics.failed(
                        Operation::HintsInjection,
                        "Could not inject adaptive hints into any configured request destination",
                    );
                }

                let outcome = nemo_relay_runtime::api::llm::LlmRequestInterceptOutcome::new(
                    request, annotated,
                );
                Box::pin(async move { Ok(outcome) })
            },
        )
    }
}

#[cfg(test)]
#[path = "../tests/unit/adaptive_hints_intercept_tests.rs"]
mod tests;
