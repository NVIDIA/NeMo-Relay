// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Session gateway inputs and prepared-call outputs.

#[cfg(test)]
use nemo_relay_runtime::api::llm::LlmHandle;
use nemo_relay_runtime::api::llm::{LlmAttributes, LlmRequest};
use nemo_relay_runtime::api::runtime::ScopeStackHandle;
use nemo_relay_runtime::api::scope::ScopeHandle;
use serde_json::Value;

#[derive(Debug, Clone)]
pub(crate) struct LlmGatewayStart {
    pub(crate) session_id: Option<String>,
    pub(crate) provider: String,
    pub(crate) model_name: Option<String>,
    pub(crate) subagent_id: Option<String>,
    pub(crate) conversation_id: Option<String>,
    pub(crate) generation_id: Option<String>,
    pub(crate) request_id: Option<String>,
    pub(crate) request: LlmRequest,
    pub(crate) streaming: bool,
    pub(crate) metadata: Value,
}

/// Legacy active-LLM record retained for manual-correlation tests.
#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct ActiveLlm {
    pub(super) stack: ScopeStackHandle,
    pub(super) handle: LlmHandle,
    pub(super) session_id: String,
    pub(super) owner_subagent_id: Option<String>,
}

/// Inputs for invoking managed LLM execution after releasing the session lock.
pub(crate) struct GatewayCallPrep {
    pub(crate) context: GatewayCallContext,
    pub(crate) scope_stack: ScopeStackHandle,
    pub(crate) session_id: String,
    pub(crate) provider_name: String,
    pub(crate) request: LlmRequest,
    pub(crate) parent: Option<ScopeHandle>,
    pub(crate) attributes: LlmAttributes,
    pub(crate) metadata: Value,
    pub(crate) model_name: Option<String>,
    pub(crate) owner_subagent_id: Option<String>,
    /// False for internal calls whose responses must not alter conversation output or hints.
    pub(crate) record_task_response: bool,
    pub(crate) session_finish: GatewaySessionFinish,
}

/// Immutable ownership captured before a managed request leaves its session gate.
#[derive(Debug, Clone)]
pub(crate) struct GatewayCallContext {
    pub(crate) session_identifier: String,
    pub(crate) session_instance_identifier: uuid::Uuid,
    pub(crate) owner_subagent_identifier: Option<String>,
    pub(crate) worker_scope_identifier: Option<uuid::Uuid>,
    pub(crate) candidate_workers: Vec<CandidateWorker>,
    pub(crate) original_parent_identifier: Option<uuid::Uuid>,
    pub(crate) call_sequence: u64,
}

#[derive(Debug, Clone)]
pub(crate) struct CandidateWorker {
    pub(crate) identifier: String,
    pub(crate) scope_identifier: uuid::Uuid,
}

/// Cleanup policy for the session selected by one gateway request.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GatewaySessionFinish {
    Retain,
    PruneIfEmpty,
    Close,
}
