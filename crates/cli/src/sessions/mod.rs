// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use axum::http::HeaderMap;
use nemo_relay_runtime::api::llm::gateway::ResponseTelemetry;
use nemo_relay_runtime::api::llm::{
    LlmAttributes, LlmCallEndParams, LlmHandle, LlmRequest, llm_call_end,
};
#[cfg(test)]
use nemo_relay_runtime::api::llm::{LlmCallParams, llm_call};
use nemo_relay_runtime::api::runtime::{
    PropagationContext, ScopeStackHandle, SubscriberDelivery, TASK_SCOPE_STACK, create_scope_stack,
    create_scope_stack_from_propagation, task_scope_push,
};
use nemo_relay_runtime::api::scope::gateway::{
    pop_scope_with_response_delivery, push_scope_with_request_prompt,
};
use nemo_relay_runtime::api::scope::{
    EmitMarkEventParams, PopScopeParams, PushScopeParams, ScopeHandle, ScopeType,
    event as emit_mark_event, get_handle, pop_scope_with_subscriber_delivery, push_scope,
};
use nemo_relay_runtime::api::tool::{
    ToolCallEndParams, ToolCallParams, ToolHandle, tool_call, tool_call_end,
    tool_conditional_execution, tool_request_intercepts,
};
use serde_json::{Map, Value, json};
use tokio::sync::{Mutex, Notify, OwnedMutexGuard, oneshot};

use crate::agents::shared::adapters::{SKILL_LOAD_SOURCE_KEY, SKILL_LOAD_SOURCE_PROMPT_EXPANSION};
use crate::agents::shared::alignment::claude_code::RequestClass;
use crate::agents::shared::alignment::{
    self, SessionAlias, SessionAlignmentState, insert_optional, json_string_at, json_value_at,
    merge_metadata,
};
use crate::configuration::{GatewayConfig, SessionConfig};
use crate::error::CliError;
mod completion;
mod correlation;
mod idle;
mod routing;
mod tool_completion;
mod types;

use correlation::*;
use idle::*;
use routing::*;
use tool_completion::*;
pub(crate) use types::*;

use crate::events::{
    AgentKind, LlmHintEvent, NormalizedEvent, SessionEvent, SubagentEvent, ToolEvent,
};

const LLM_HINT_TTL: Duration = Duration::from_secs(300);
const TOOL_HINT_TTL: Duration = Duration::from_secs(300);
const ROUTING_IDENTITY_HEADERS: &[&str] = &[
    "x-nemo-relay-session-id",
    "x-nemo-relay-agent-kind",
    "x-nemo-relay-turn-id",
    "x-nemo-relay-request-id",
    "x-nemo-relay-owner-id",
    "x-nemo-relay-subagent-id",
    "x-nemo-relay-parent-scope-id",
    "x-nemo-relay-root-scope-id",
    "x-nemo-relay-identity-quality",
    "x-nemo-relay-source",
];

fn session_now() -> Instant {
    #[cfg(test)]
    if let Ok(now) = SESSION_CLOCK_OVERRIDE.try_with(std::cell::Cell::get) {
        return now;
    }
    Instant::now()
}

#[cfg(test)]
tokio::task_local! {
    static SESSION_CLOCK_OVERRIDE: std::cell::Cell<Instant>;
}

/// Arguments a request intercept rewrote, on their way back to the agent that will execute them.
///
/// The gateway cannot apply a transform itself -- it never runs the tool -- so the rewrite has to
/// travel back in the hook response and be applied by the extension. One pi hook post carries at
/// most one `tool_call`, so a single value is enough; `tool_call_id` lets the receiver assert the
/// response belongs to the call it just sent.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ToolArgumentTransform {
    pub(crate) tool_call_id: String,
    pub(crate) arguments: Value,
}

/// What one batch of hook events produced that the HTTP response still has to carry.
///
/// Empty for every agent except pi, and empty for pi unless a request intercept actually changed
/// the arguments.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct HookEffects {
    pub(crate) tool_argument_transform: Option<ToolArgumentTransform>,
}

struct HookEventApplication {
    subscriber_delivery: Option<SubscriberDelivery>,
    tool_argument_transform: Option<ToolArgumentTransform>,
}

struct RoutedHookEvent {
    event: NormalizedEvent,
    cleanup: alignment::SessionRouteCleanup,
    session_gate: OwnedMutexGuard<()>,
}

// Once a routed event has been applied, its alignment cleanup must finish even if the request is
// cancelled while waiting for the routing lock. Retaining the session gate and activity guard
// prevents another event or shutdown from observing the half-committed state.
struct AppliedRouteCleanup {
    alignment: Arc<Mutex<SessionAlignmentState>>,
    alignment_routing: Arc<Mutex<()>>,
    cleanup: Option<alignment::SessionRouteCleanup>,
    closed_subagents: Vec<(String, String)>,
    session_gate: Option<OwnedMutexGuard<()>>,
    activity: Option<SessionActivityGuard>,
}

impl AppliedRouteCleanup {
    /// Retain alignment cleanup and session lifetime guards until commit or cancellation recovery.
    fn new(
        manager: &SessionManager,
        cleanup: Option<alignment::SessionRouteCleanup>,
        closed_subagents: Vec<(String, String)>,
        session_gate: OwnedMutexGuard<()>,
        activity: SessionActivityGuard,
    ) -> Self {
        Self {
            alignment: Arc::clone(&manager.alignment),
            alignment_routing: Arc::clone(&manager.alignment_routing),
            cleanup,
            closed_subagents,
            session_gate: Some(session_gate),
            activity: Some(activity),
        }
    }

    /// Clear terminal and expired child routes before releasing the session guards.
    async fn commit(mut self) {
        let _routing = self.alignment_routing.lock().await;
        let mut alignment = self.alignment.lock().await;
        if let Some(cleanup) = &self.cleanup {
            alignment.commit_route(cleanup);
        }
        for (session_id, id) in &self.closed_subagents {
            alignment.clear_for_ended_subagent(session_id, id);
        }
        self.cleanup.take();
        self.closed_subagents.clear();
        self.session_gate.take();
        self.activity.take();
    }
}

impl Drop for AppliedRouteCleanup {
    /// Finish pending alignment cleanup if the applying request is cancelled.
    fn drop(&mut self) {
        let cleanup = self.cleanup.take();
        if cleanup.is_none() && self.closed_subagents.is_empty() {
            return;
        }
        let alignment = Arc::clone(&self.alignment);
        let alignment_routing = Arc::clone(&self.alignment_routing);
        let closed_subagents = std::mem::take(&mut self.closed_subagents);
        let session_gate = self.session_gate.take();
        let activity = self.activity.take();
        drop(tokio::spawn(async move {
            let _routing = alignment_routing.lock().await;
            let mut alignment = alignment.lock().await;
            if let Some(cleanup) = &cleanup {
                alignment.commit_route(cleanup);
            }
            for (session_id, id) in closed_subagents {
                alignment.clear_for_ended_subagent(&session_id, &id);
            }
            drop(session_gate);
            drop(activity);
        }));
    }
}

impl HookEventApplication {
    fn empty() -> Self {
        Self {
            subscriber_delivery: None,
            tool_argument_transform: None,
        }
    }
}

#[derive(Clone)]
pub(crate) struct SessionManager {
    inner: Arc<Mutex<HashMap<String, Session>>>,
    // The session map is only a directory. Work for one session is serialized by a
    // dedicated gate so middleware awaiting inside that session does not hold the
    // directory lock and block unrelated sessions.
    session_gates: SessionGates,
    // Applying a hook temporarily takes its session out of the directory while middleware runs.
    // Track those operations so an idle shutdown or teardown cannot mistake them for no work.
    session_activity: SessionActivity,
    gateway_preparing: Arc<std::sync::Mutex<HashSet<String>>>,
    completions: Arc<Mutex<completion::CompletionCache>>,
    authenticated_owners: AuthenticatedOwners,
    // Ownership is committed only after the hook batch succeeds. Reservations
    // prevent another client from claiming the same session while that batch is
    // running without holding the owner map across middleware awaits.
    authenticated_reservations: Arc<Mutex<HashMap<String, (String, usize)>>>,
    // Cross-session alignment state owns child-session aliases and child-first SessionStart hooks.
    // Applies to Codex child threads today; the generic state lives in `alignment` so session code
    // only orchestrates when promotion is safe.
    alignment: Arc<Mutex<SessionAlignmentState>>,
    // Alignment routes coordinate ownership checks and session-directory updates. This lock is
    // never held while middleware or subscriber delivery runs.
    alignment_routing: Arc<Mutex<()>>,
    default_config: GatewayConfig,
}

pub(super) type SessionGates = Arc<Mutex<HashMap<String, Arc<Mutex<()>>>>>;
pub(super) type AuthenticatedOwners = Arc<Mutex<HashMap<String, String>>>;
pub(super) type AuthenticatedReservations = Arc<Mutex<HashMap<String, (String, usize)>>>;

#[derive(Clone)]
pub(super) struct SessionActivity {
    active: Arc<AtomicUsize>,
    closing: Arc<AtomicBool>,
    changed: Arc<Notify>,
}

impl SessionActivity {
    fn new() -> Self {
        Self {
            active: Arc::new(AtomicUsize::new(0)),
            closing: Arc::new(AtomicBool::new(false)),
            changed: Arc::new(Notify::new()),
        }
    }

    pub(super) fn begin(&self) -> SessionActivityGuard {
        self.active.fetch_add(1, Ordering::AcqRel);
        SessionActivityGuard(self.clone())
    }

    fn has_active(&self) -> bool {
        self.active.load(Ordering::Acquire) != 0
    }

    fn begin_closing(&self) {
        self.closing.store(true, Ordering::Release);
    }

    pub(super) fn is_closing(&self) -> bool {
        self.closing.load(Ordering::Acquire)
    }

    async fn wait_for_idle(&self) {
        loop {
            let changed = self.changed.notified();
            if !self.has_active() {
                return;
            }
            changed.await;
        }
    }
}

pub(super) struct SessionActivityGuard(SessionActivity);

impl Drop for SessionActivityGuard {
    fn drop(&mut self) {
        if self.0.active.fetch_sub(1, Ordering::AcqRel) == 1 {
            self.0.changed.notify_waiters();
        }
    }
}

pub(super) async fn session_gate(gates: &SessionGates, session_id: &str) -> Arc<Mutex<()>> {
    let mut gates = gates.lock().await;
    gates
        .entry(session_id.to_string())
        .or_insert_with(|| Arc::new(Mutex::new(())))
        .clone()
}

async fn owner_matches(
    owners: &AuthenticatedOwners,
    reservations: &Arc<Mutex<HashMap<String, (String, usize)>>>,
    session_id: &str,
    owner: &str,
) -> bool {
    if owners
        .lock()
        .await
        .get(session_id)
        .is_some_and(|existing| existing == owner)
    {
        return true;
    }
    reservations
        .lock()
        .await
        .get(session_id)
        .is_some_and(|(reserved_owner, _)| reserved_owner == owner)
}

fn release_reservations(
    reservations: &mut HashMap<String, (String, usize)>,
    session_ids: &HashSet<String>,
    owner: &str,
) {
    for session_id in session_ids {
        let remove = match reservations.get_mut(session_id) {
            Some((reserved_owner, pending)) if reserved_owner == owner => {
                *pending = pending.saturating_sub(1);
                *pending == 0
            }
            _ => false,
        };
        if remove {
            reservations.remove(session_id);
        }
    }
}

fn record_released_owner(progress: Option<&mut HashSet<String>>, session_id: String) {
    if let Some(progress) = progress {
        progress.insert(session_id);
    }
}

// A client disconnect must not strand its temporary claims or closed-session owners. The drop path
// first binds any retained session, then releases claims and owners after session cleanup settles.
struct AuthenticatedReservationGuard {
    manager: Option<SessionManager>,
    session_ids: HashSet<String>,
    released_owner_ids: HashSet<String>,
    owner: String,
    reservations_released: bool,
    activity: Option<SessionActivityGuard>,
}

impl AuthenticatedReservationGuard {
    fn new(
        manager: SessionManager,
        session_ids: HashSet<String>,
        owner: &str,
        activity: SessionActivityGuard,
    ) -> Self {
        Self {
            manager: Some(manager),
            session_ids,
            released_owner_ids: HashSet::new(),
            owner: owner.to_string(),
            reservations_released: false,
            activity: Some(activity),
        }
    }

    fn session_ids(&self) -> &HashSet<String> {
        &self.session_ids
    }

    async fn release(mut self) {
        let manager = self
            .manager
            .as_ref()
            .expect("authenticated reservation guard should be armed");
        let mut reservations = manager.authenticated_reservations.lock().await;
        release_reservations(&mut reservations, &self.session_ids, &self.owner);
        self.reservations_released = true;
        drop(reservations);
        release_closed_owner_ids(
            &manager.inner,
            &manager.session_gates,
            &manager.authenticated_owners,
            &self.released_owner_ids,
        )
        .await;
        self.manager.take();
    }
}

impl Drop for AuthenticatedReservationGuard {
    fn drop(&mut self) {
        let Some(manager) = self.manager.take() else {
            return;
        };
        let session_ids = std::mem::take(&mut self.session_ids);
        let released_owner_ids = std::mem::take(&mut self.released_owner_ids);
        let owner = std::mem::take(&mut self.owner);
        let reservations_released = self.reservations_released;
        let activity = self.activity.take();
        drop(tokio::spawn(async move {
            manager
                .bind_retained_session_owners(&session_ids, &owner)
                .await;
            if !reservations_released {
                let mut reservations = manager.authenticated_reservations.lock().await;
                release_reservations(&mut reservations, &session_ids, &owner);
            }
            release_closed_owner_ids(
                &manager.inner,
                &manager.session_gates,
                &manager.authenticated_owners,
                &released_owner_ids,
            )
            .await;
            drop(activity);
        }));
    }
}

struct RoutingIdentityHeaderContext<'a> {
    session_id: &'a str,
    agent_kind: AgentKind,
    turn_index: u64,
    request_id: Option<&'a str>,
    owner_id: Option<&'a str>,
    parent: Option<&'a ScopeHandle>,
    root: Option<&'a ScopeHandle>,
    metadata: &'a Value,
}

fn enrich_routing_identity_headers(
    request: &mut LlmRequest,
    context: RoutingIdentityHeaderContext<'_>,
) {
    request.headers.retain(|name, _| {
        !ROUTING_IDENTITY_HEADERS
            .iter()
            .any(|reserved| name.eq_ignore_ascii_case(reserved))
    });
    insert_routing_identity_header(
        &mut request.headers,
        "x-nemo-relay-session-id",
        context.session_id,
    );
    insert_routing_identity_header(
        &mut request.headers,
        "x-nemo-relay-agent-kind",
        context.agent_kind.as_str(),
    );
    insert_routing_identity_header(
        &mut request.headers,
        "x-nemo-relay-turn-id",
        &context.turn_index.to_string(),
    );
    let request_id = context
        .request_id
        .map(ToOwned::to_owned)
        .or_else(|| {
            json_string_at(
                context.metadata,
                &[
                    &["llm_correlation_request_id"][..],
                    &["request_id"][..],
                    &["requestId"][..],
                ],
            )
        })
        .unwrap_or_else(|| format!("relay-request-{}", uuid::Uuid::now_v7()));
    insert_routing_identity_header(&mut request.headers, "x-nemo-relay-request-id", &request_id);
    if let Some(owner_id) = context.owner_id {
        insert_routing_identity_header(&mut request.headers, "x-nemo-relay-owner-id", owner_id);
        insert_routing_identity_header(&mut request.headers, "x-nemo-relay-subagent-id", owner_id);
    }
    if let Some(parent) = context.parent {
        insert_routing_identity_header(
            &mut request.headers,
            "x-nemo-relay-parent-scope-id",
            &parent.uuid.to_string(),
        );
    }
    if let Some(root) = context.root {
        insert_routing_identity_header(
            &mut request.headers,
            "x-nemo-relay-root-scope-id",
            &root.uuid.to_string(),
        );
    }
    insert_routing_identity_header(
        &mut request.headers,
        "x-nemo-relay-identity-quality",
        "native",
    );
    insert_routing_identity_header(&mut request.headers, "x-nemo-relay-source", "gateway");
}

fn insert_routing_identity_header(headers: &mut Map<String, Value>, name: &str, value: &str) {
    headers.insert(name.to_string(), json!(value));
}

#[derive(Default)]
enum RootTurnState {
    #[default]
    Closed,
    Open(Box<OpenRootTurn>),
}

struct OpenRootTurn {
    scope_handle: ScopeHandle,
    prompt_state: RootTurnPromptState,
    last_model_output: Option<TurnModelOutput>,
    model_output_discarded_before: u64,
}

struct TurnModelOutput {
    legacy_output: Value,
    telemetry: Option<oneshot::Receiver<ResponseTelemetry>>,
    call_sequence: u64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum RootTurnPromptState {
    GatewayAwaitingPrompt,
    Observed,
    Unobserved,
}

impl RootTurnState {
    fn open(&mut self, scope_handle: ScopeHandle, prompt_state: RootTurnPromptState) {
        *self = Self::Open(Box::new(OpenRootTurn {
            scope_handle,
            prompt_state,
            last_model_output: None,
            model_output_discarded_before: 0,
        }));
    }

    fn is_open(&self) -> bool {
        matches!(self, Self::Open(_))
    }

    fn handle(&self) -> Option<&ScopeHandle> {
        match self {
            Self::Open(turn) => Some(&turn.scope_handle),
            Self::Closed => None,
        }
    }

    fn confirm_gateway_prompt(&mut self) -> bool {
        let Self::Open(turn) = self else {
            return false;
        };
        if turn.prompt_state != RootTurnPromptState::GatewayAwaitingPrompt {
            return false;
        }
        turn.prompt_state = RootTurnPromptState::Observed;
        true
    }

    fn replace_model_output(&mut self, output: TurnModelOutput) -> Option<TurnModelOutput> {
        match self {
            Self::Open(turn) if output.call_sequence < turn.model_output_discarded_before => {
                Some(output)
            }
            Self::Open(turn) => turn.last_model_output.replace(output),
            Self::Closed => None,
        }
    }

    fn discard_model_output_before(&mut self, call_sequence: u64) -> Option<TurnModelOutput> {
        match self {
            Self::Open(turn) => {
                turn.model_output_discarded_before =
                    turn.model_output_discarded_before.max(call_sequence);
                turn.last_model_output
                    .take_if(|output| output.call_sequence < call_sequence)
            }
            Self::Closed => None,
        }
    }

    fn discard_model_output(&mut self) {
        if let Self::Open(turn) = self {
            turn.last_model_output = None;
        }
    }

    #[cfg(test)]
    fn model_output(&self) -> Option<&Value> {
        match self {
            Self::Open(turn) => turn
                .last_model_output
                .as_ref()
                .map(|output| &output.legacy_output),
            Self::Closed => None,
        }
    }

    #[cfg(test)]
    fn prompt_observed(&self) -> bool {
        matches!(self, Self::Open(turn) if turn.prompt_state == RootTurnPromptState::Observed)
    }

    fn close(
        &mut self,
        output: Value,
        boundary_metadata: Option<Value>,
        include_prompt_observation: bool,
    ) -> Result<Option<SubscriberDelivery>, CliError> {
        let Self::Open(turn) = std::mem::take(self) else {
            return Ok(None);
        };
        let mut boundary_metadata = boundary_metadata;
        if include_prompt_observation {
            let mut metadata = merge_metadata(json!({}), boundary_metadata.unwrap_or(Value::Null));
            metadata["turn_prompt_observed"] =
                json!(turn.prompt_state == RootTurnPromptState::Observed);
            boundary_metadata = Some(metadata);
        }
        let params = |output| {
            PopScopeParams::builder()
                .handle_uuid(&turn.scope_handle.uuid)
                .output(output)
                .metadata_opt(boundary_metadata)
                .build()
        };
        let subscriber_delivery = match turn.last_model_output {
            Some(TurnModelOutput {
                legacy_output,
                telemetry: Some(telemetry),
                ..
            }) => pop_scope_with_response_delivery(params(output), legacy_output, telemetry)?,
            Some(TurnModelOutput {
                legacy_output,
                telemetry: None,
                ..
            }) => pop_scope_with_subscriber_delivery(params(legacy_output))?,
            None => pop_scope_with_subscriber_delivery(params(output))?,
        };
        Ok(Some(subscriber_delivery))
    }
}

pub(super) struct Session {
    agent_kind: AgentKind,
    session_id: String,
    session_instance_identifier: uuid::Uuid,
    gateway_call_sequence: u64,
    /// Set by `start_tool` when a request intercept rewrote the arguments; taken by the routing
    /// layer once the event batch has been applied, so the hook response can carry it back.
    tool_argument_transform: Option<ToolArgumentTransform>,
    /// Remote W3C parent imported from the hook that created this session. Every scope stack the
    /// session opens starts below it, so subagent work stays in the launcher's trace.
    launcher_trace_parent: Option<PropagationContext>,
    scope_stack: ScopeStackHandle,
    session_started: bool,
    pending_start_mark: bool,
    session_metadata: Value,
    agent_scope: Option<ScopeHandle>,
    // Codex session IDs are durable. A task ancestor exists only while bounded work is active,
    // including delegation that outlives a parent turn; Stop, idle timeout, and shutdown close it.
    task_scope: Option<ScopeHandle>,
    // Consume on the next root prompt, even if every child has already ended.
    task_awaiting_synthesis: bool,
    root_turn: RootTurnState,
    turn_index: u64,
    turn_end_reported: bool,
    subagents: HashMap<String, ActiveSubagent>,
    retiring_subagents: HashMap<String, RetiringSubagent>,
    subagent_stack: Vec<String>,
    // Tracks subagents closed by synthetic or provider-specific completion signals so a later
    // duplicate end hook does not reopen or mark an already-closed worker.
    completed_subagents: HashSet<String>,
    background_subagents: HashSet<String>,
    llms: HashMap<String, LlmHandle>,
    tools: HashMap<String, ActiveTool>,
    recovered_tool_completions: completion::CompletionCache,
    correlation: SessionCorrelation,
    last_activity: Instant,
    active_gateway_calls: usize,
    discard_deferred: bool,
    active_subagent_gateway_calls: HashMap<String, usize>,
    config: SessionConfig,
}

struct ActiveSubagent {
    scope_handle: ScopeHandle,
    scope_stack: ScopeStackHandle,
    last_activity: Instant,
    child_turn: Option<ScopeHandle>,
}

// A failed pop must remain retryable without making the worker available for new work.
struct RetiringSubagent {
    scope: RetiringScope,
    scope_stack: ScopeStackHandle,
    child_turn: Option<RetiringScope>,
    output: Value,
    boundary_metadata: Option<Value>,
    reason: SubagentRetirementReason,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SubagentRetirementReason {
    Completion,
    IdleExpiry,
}

struct RetiringScope {
    handle: ScopeHandle,
    pop_attempted: bool,
    stack_removed: bool,
}

impl RetiringScope {
    fn new(handle: ScopeHandle) -> Self {
        Self {
            handle,
            pop_attempted: false,
            stack_removed: false,
        }
    }

    fn close(
        &mut self,
        stack: &ScopeStackHandle,
        output: Value,
        metadata: Option<Value>,
    ) -> Result<Option<SubscriberDelivery>, CliError> {
        if self.stack_removed {
            return Ok(None);
        }
        let was_present = self.is_present(stack)?;
        if self.pop_attempted && !was_present {
            self.stack_removed = true;
            return Ok(None);
        }
        self.pop_attempted = true;
        let result = pop_retiring_scope(&self.handle.uuid, output, metadata);
        self.stack_removed =
            result.is_ok() || (was_present && matches!(self.is_present(stack), Ok(false)));
        result.map(Some).map_err(CliError::from)
    }

    fn is_present(&self, stack: &ScopeStackHandle) -> Result<bool, CliError> {
        Ok(stack
            .read()
            .map_err(|error| nemo_relay_types::error::FlowError::Internal(error.to_string()))?
            .find(&self.handle.uuid)
            .is_some())
    }
}

fn pop_retiring_scope(
    scope_identifier: &uuid::Uuid,
    output: Value,
    metadata: Option<Value>,
) -> Result<SubscriberDelivery, nemo_relay_types::error::FlowError> {
    // Unit tests model the runtime failing to queue End after actual stack removal.
    #[cfg(test)]
    if RETIREMENT_PUBLICATION_FAILURE
        .try_with(|identifier| identifier == scope_identifier)
        .unwrap_or(false)
    {
        nemo_relay_runtime::api::runtime::task_scope_remove(scope_identifier)?;
        return Err(nemo_relay_types::error::FlowError::Internal(
            "injected failure to queue tracked subscriber delivery".into(),
        ));
    }
    pop_scope_with_subscriber_delivery(
        PopScopeParams::builder()
            .handle_uuid(scope_identifier)
            .output(output)
            .metadata_opt(metadata)
            .build(),
    )
}

#[cfg(test)]
tokio::task_local! {
    static RETIREMENT_PUBLICATION_FAILURE: uuid::Uuid;
}

impl ActiveSubagent {
    fn work_scope(&self) -> &ScopeHandle {
        self.child_turn.as_ref().unwrap_or(&self.scope_handle)
    }
}

#[derive(Debug, Clone)]
struct ActiveTool {
    handle: ToolHandle,
    name: String,
    arguments: Value,
    owner_subagent_id: Option<String>,
}

impl std::ops::Deref for ActiveTool {
    type Target = ToolHandle;

    fn deref(&self) -> &Self::Target {
        &self.handle
    }
}

#[derive(Debug, Clone)]
struct PendingLlmHint {
    hint: LlmHintEvent,
    inserted_at: Instant,
}

#[derive(Debug, Clone)]
struct PendingToolHint {
    hint: ToolHint,
    inserted_at: Instant,
}

// Expensive JSON copies and tool-argument parsing happen while the owning
// session gate is held, without holding the directory lock shared by all sessions.
struct PreparedGatewayResponse {
    hints: Vec<ToolHint>,
    turn_output: PreparedTurnOutput,
    collect_hints: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum TurnOutputPolicy {
    Keep,
    Replace,
    Discard,
}

enum PreparedTurnOutput {
    Keep,
    Replace { response: Value, call_sequence: u64 },
    DiscardBefore { call_sequence: u64 },
}

impl PreparedGatewayResponse {
    fn new(
        response: Cow<'_, Value>,
        context: &GatewayCallContext,
        turn_output: TurnOutputPolicy,
        collect_hints: bool,
    ) -> Self {
        let mut hints = if collect_hints {
            tool_hints_from_llm_response(&response, context.owner_subagent_identifier.as_deref())
        } else {
            Vec::new()
        };
        let owner_ambiguous = !context.candidate_workers.is_empty();
        for hint in &mut hints {
            hint.owner_ambiguous = owner_ambiguous;
        }
        let call_sequence = context.call_sequence;
        Self {
            hints,
            turn_output: match turn_output {
                TurnOutputPolicy::Keep => PreparedTurnOutput::Keep,
                TurnOutputPolicy::Replace => PreparedTurnOutput::Replace {
                    response: response.into_owned(),
                    call_sequence,
                },
                TurnOutputPolicy::Discard => PreparedTurnOutput::DiscardBefore { call_sequence },
            },
            collect_hints,
        }
    }
}

#[derive(Debug, Clone)]
struct ToolHint {
    tool_call_id: Option<String>,
    tool_name: Option<String>,
    subagent_id: Option<String>,
    owner_ambiguous: bool,
    arguments: Value,
    source: String,
}

struct LlmOwnerResolution {
    parent: Option<ScopeHandle>,
    decision: OwnershipDecision,
    hint: Option<LlmHintEvent>,
    metadata: Value,
}

impl LlmOwnerResolution {
    fn source(&self) -> Option<&str> {
        if self.decision.evidence.is_hint() {
            self.hint.as_ref().map(|hint| hint.event_name.as_str())
        } else {
            self.decision.evidence.source()
        }
    }
}

struct ToolOwnerResolution {
    parent: Option<ScopeHandle>,
    decision: OwnershipDecision,
    hint: Option<ToolHint>,
}

impl ToolOwnerResolution {
    fn source(&self) -> Option<&str> {
        if self.decision.evidence.is_hint() {
            self.hint.as_ref().map(|hint| hint.source.as_str())
        } else {
            self.decision.evidence.source()
        }
    }
}

impl SessionManager {
    /// Creates an empty manager that uses the supplied gateway config as the header fallback layer.
    ///
    /// Sessions are stored behind a shared async mutex because hook requests and gateway requests
    /// may arrive concurrently and need to resolve LLM ownership against the same in-memory state.
    pub(crate) fn new(default_config: GatewayConfig) -> Self {
        Self {
            inner: Arc::new(Mutex::new(HashMap::new())),
            session_gates: Arc::new(Mutex::new(HashMap::new())),
            session_activity: SessionActivity::new(),
            gateway_preparing: Arc::default(),
            completions: Arc::new(Mutex::new(completion::CompletionCache::default())),
            authenticated_owners: Arc::new(Mutex::new(HashMap::new())),
            authenticated_reservations: Arc::new(Mutex::new(HashMap::new())),
            alignment: Arc::new(Mutex::new(SessionAlignmentState::default())),
            alignment_routing: Arc::new(Mutex::new(())),
            default_config,
        }
    }

    /// Applies authenticated hook events after binding every named session to its first client.
    pub(crate) async fn apply_authenticated_events(
        &self,
        headers: &HeaderMap,
        events: Vec<NormalizedEvent>,
        owner: &str,
    ) -> Result<(), CliError> {
        self.apply_authenticated_events_with_effects(headers, events, owner)
            .await
            .map(|_| ())
    }

    /// Applies authenticated events while preserving pi's tool argument rewrites.
    pub(crate) async fn apply_authenticated_events_with_effects(
        &self,
        headers: &HeaderMap,
        events: Vec<NormalizedEvent>,
        owner: &str,
    ) -> Result<HookEffects, CliError> {
        let activity = self.session_activity.begin();
        if self.session_activity.is_closing() {
            return Ok(HookEffects::default());
        }
        let owners = self.authenticated_owners.lock().await;
        let mut reservations = self.authenticated_reservations.lock().await;
        let mut reserved_ids = HashSet::new();
        for event in &events {
            let session_id = event.session_id();
            if owners
                .get(session_id)
                .is_some_and(|existing| existing != owner)
                || reservations
                    .get(session_id)
                    .is_some_and(|(existing, _)| existing != owner)
            {
                return Err(CliError::Unauthorized(format!(
                    "Relay hook client does not own session '{session_id}'"
                )));
            }
        }
        for event in &events {
            let session_id = event.session_id();
            if owners.contains_key(session_id) || !reserved_ids.insert(session_id.to_string()) {
                continue;
            }
            reservations
                .entry(session_id.to_string())
                .and_modify(|(_, pending)| *pending += 1)
                .or_insert_with(|| (owner.to_string(), 1));
        }
        drop(owners);
        drop(reservations);
        let mut reservation =
            AuthenticatedReservationGuard::new(self.clone(), reserved_ids, owner, activity);

        let result = self
            .apply_events_inner(
                headers,
                events,
                Some(owner),
                Some(&mut reservation.released_owner_ids),
            )
            .await;

        match result {
            Ok(effects) => {
                self.bind_retained_session_owners(reservation.session_ids(), owner)
                    .await;
                reservation.release().await;
                Ok(effects)
            }
            Err(error) => {
                self.bind_retained_session_owners(reservation.session_ids(), owner)
                    .await;
                reservation.release().await;
                Err(error)
            }
        }
    }

    // A hook batch can have applied an earlier event before a later event fails. The session is
    // retained in that case, so bind the reserving client before releasing its reservation. The
    // session gate makes the directory check and owner insertion one atomic lifecycle decision.
    async fn bind_retained_session_owners(&self, session_ids: &HashSet<String>, owner: &str) {
        for session_id in session_ids {
            let gate = session_gate(&self.session_gates, session_id).await;
            let _gate = gate.lock().await;
            let retained = self
                .inner
                .lock()
                .await
                .get(session_id)
                .is_some_and(|session| !session.is_empty());
            if retained {
                self.authenticated_owners
                    .lock()
                    .await
                    .entry(session_id.clone())
                    .or_insert_with(|| owner.to_string());
            }
        }
    }

    /// Starts the fail-safe idle closer used by the HTTP gateway.
    ///
    /// Some coding agents, notably Codex child threads, do not always emit native agent-end hooks.
    /// The sweeper is provider-neutral: it closes any open turn that has had no hook or gateway
    /// activity for a short interval, while leaving turns with active tools or managed LLM calls
    /// alone. Codex children have their own activity timeout, so abandoned hook tools cannot
    /// keep a task alive through unrelated parent activity. Open child tools get a longer
    /// inactivity allowance, and managed gateway calls are protected.
    /// Weak references keep the task from extending the manager lifetime in tests or
    /// shutdown paths.
    pub(crate) fn start_idle_sweeper(&self) {
        let inner = Arc::downgrade(&self.inner);
        let session_gates = Arc::downgrade(&self.session_gates);
        let authenticated_owners = Arc::downgrade(&self.authenticated_owners);
        let alignment = Arc::downgrade(&self.alignment);
        let completions = Arc::downgrade(&self.completions);
        let activity = self.session_activity.clone();
        tokio::spawn(async move {
            let mut interval = tokio::time::interval(AGENT_IDLE_SWEEP_INTERVAL);
            interval.set_missed_tick_behavior(tokio::time::MissedTickBehavior::Skip);
            loop {
                interval.tick().await;
                let (
                    Some(inner),
                    Some(session_gates),
                    Some(authenticated_owners),
                    Some(alignment),
                    Some(completions),
                ) = (
                    inner.upgrade(),
                    session_gates.upgrade(),
                    authenticated_owners.upgrade(),
                    alignment.upgrade(),
                    completions.upgrade(),
                )
                else {
                    break;
                };
                if activity.is_closing() {
                    break;
                }
                if let Err(error) = IdleSessionCleanup::new(
                    &inner,
                    &session_gates,
                    &authenticated_owners,
                    &alignment,
                    &completions,
                    &activity,
                )
                .close(session_now(), AGENT_IDLE_TIMEOUT, "idle_timeout")
                .await
                {
                    log::warn!(
                        target: "nemo_relay.session",
                        event = "session_cleanup_failed",
                        reason = "idle_timeout",
                        error_kind = error.log_kind();
                        "Idle session cleanup failed"
                    );
                }
            }
        });
    }

    /// Applies normalized hook events to their owning sessions in arrival order.
    ///
    /// Session configuration is re-read from headers for each request so installed hook commands can
    /// override metadata per invocation. Empty sessions are removed after lifecycle
    /// closure to avoid retaining stale correlation state.
    ///
    /// When an `AgentStarted` event arrives for a session that was already created by the gateway
    /// path (i.e., agent_kind is still `Gateway` because an LLM call beat the SessionStart hook),
    /// upgrade the session's agent_kind to the real one carried in the event so subsequent
    /// metadata reflects the actual agent. Note: agent-scope and observer identities are baked at
    /// scope-open time, so this upgrade applies to session metadata only — the
    /// provider-inferred kind set in `start_llm` is the primary defense.
    ///
    /// Ownerless application is reserved for session test fixtures.
    #[cfg(test)]
    pub(crate) async fn apply_events(
        &self,
        headers: &HeaderMap,
        events: Vec<NormalizedEvent>,
    ) -> Result<HookEffects, CliError> {
        self.apply_events_inner(headers, events, None, None).await
    }

    /// Applies one hook batch and returns what its HTTP response must carry.
    async fn apply_events_inner(
        &self,
        headers: &HeaderMap,
        events: Vec<NormalizedEvent>,
        authenticated_owner: Option<&str>,
        mut released_owner_progress: Option<&mut HashSet<String>>,
    ) -> Result<HookEffects, CliError> {
        let mut effects = HookEffects::default();
        let mut subscriber_deliveries = Vec::new();
        let config = self
            .default_config
            .hook_session_config_from_headers(headers);
        let authenticated = AuthenticatedRouting::new(
            authenticated_owner,
            &self.authenticated_owners,
            &self.authenticated_reservations,
        );
        for event in events {
            let application = self
                .apply_hook_event(
                    event,
                    config.clone(),
                    authenticated,
                    released_owner_progress.as_deref_mut(),
                )
                .await?;
            if let Some(subscriber_delivery) = application.subscriber_delivery {
                subscriber_deliveries.push(subscriber_delivery);
            }
            if application.tool_argument_transform.is_some() {
                effects.tool_argument_transform = application.tool_argument_transform;
            }
        }
        for subscriber_delivery in subscriber_deliveries {
            subscriber_delivery.wait().await?;
        }
        Ok(effects)
    }

    /// Route and apply one hook, then commit child-route cleanup while retaining its session gate.
    async fn apply_hook_event(
        &self,
        event: NormalizedEvent,
        config: SessionConfig,
        authenticated: AuthenticatedRouting<'_>,
        mut released_owner_progress: Option<&mut HashSet<String>>,
    ) -> Result<HookEventApplication, CliError> {
        let activity = self.session_activity.begin();
        let original_session_id = event.session_id().to_string();
        let original_was_terminal = event.is_terminal();
        let mut event = event;
        // Provider-specific child discovery can await harness state. Do it before taking the
        // shared directory or alignment locks; the remaining routing work is map-only.
        let pending_child = alignment::pending_subagent_start(&mut event).await;
        let Some(routed) = self
            .route_hook_event(
                pending_child,
                event,
                &original_session_id,
                config.clone(),
                authenticated,
            )
            .await?
        else {
            if original_was_terminal {
                record_released_owner(released_owner_progress, original_session_id);
            }
            return Ok(HookEventApplication::empty());
        };
        let RoutedHookEvent {
            event,
            cleanup,
            session_gate,
        } = routed;
        let session_id = event.session_id().to_string();
        let is_agent_started = matches!(&event, NormalizedEvent::AgentStarted(_));
        let mut application = HookEventApplication::empty();
        if original_was_terminal && original_session_id != session_id {
            record_released_owner(
                released_owner_progress.as_deref_mut(),
                original_session_id.clone(),
            );
        }
        let event_kind = event_agent_kind(&event);
        let applied = SessionEventApplier::new(
            &self.inner,
            &self.alignment,
            &self.session_activity,
            &self.completions,
            authenticated.owner,
            config.clone(),
        )
        .apply(
            &session_id,
            event,
            event_kind,
            is_agent_started,
            session_gate,
            activity,
        )
        .await?;
        let AppliedSessionEvent {
            outcome,
            error,
            closed_subagents,
            session_gate,
            activity,
        } = applied;
        match outcome.as_ref() {
            Some((true, _, _)) => {
                record_released_owner(released_owner_progress, session_id.clone());
            }
            None if original_was_terminal => {
                record_released_owner(released_owner_progress, original_session_id.clone());
            }
            _ => {}
        }
        let cleanup = if error.is_some() { None } else { Some(cleanup) };
        AppliedRouteCleanup::new(self, cleanup, closed_subagents, session_gate, activity)
            .commit()
            .await;
        if let Some(error) = error {
            return Err(error);
        }
        let Some((_, subscriber_delivery, tool_argument_transform)) = outcome else {
            return Ok(application);
        };
        application.subscriber_delivery = subscriber_delivery;
        application.tool_argument_transform = tool_argument_transform;
        if is_agent_started {
            self.promote_pending_children(&session_id, config, authenticated)
                .await?;
        }
        Ok(application)
    }

    async fn route_hook_event(
        &self,
        pending_child: Option<(String, alignment::PendingSubagentStart)>,
        event: NormalizedEvent,
        original_session_id: &str,
        config: SessionConfig,
        authenticated: AuthenticatedRouting<'_>,
    ) -> Result<Option<RoutedHookEvent>, CliError> {
        if let Some((_, pending)) = pending_child.as_ref() {
            let parent_gate = session_gate(&self.session_gates, pending.parent_session_id()).await;
            let _parent_gate = parent_gate.lock().await;
            let _routing = self.alignment_routing.lock().await;
            let mut alignment_state = self.alignment.lock().await;
            let mut sessions = self.inner.lock().await;
            if queue_or_promote_child_start(
                pending_child,
                &mut sessions,
                &mut alignment_state,
                config,
                authenticated,
            )
            .await?
            {
                return Ok(None);
            }
        }

        loop {
            let alias = self
                .alignment
                .lock()
                .await
                .alias_for_session(original_session_id);
            let session_id = alias
                .as_ref()
                .map_or(original_session_id, |alias| &alias.parent_session_id);
            let gate = session_gate(&self.session_gates, session_id).await;
            let session_gate = gate.lock_owned().await;

            let _routing = self.alignment_routing.lock().await;
            let alignment_state = self.alignment.lock().await;
            let current_alias = alignment_state.alias_for_session(original_session_id);
            if current_alias != alias {
                drop(alignment_state);
                drop(_routing);
                drop(session_gate);
                continue;
            }
            drop(alignment_state);
            self.authorize_alias_owner(current_alias.as_ref(), authenticated)
                .await?;
            let mut alignment_state = self.alignment.lock().await;
            if alignment_state.alias_for_session(original_session_id) != current_alias {
                continue;
            }
            if matches!(&event, NormalizedEvent::AgentStarted(_)) {
                alignment_state.forget_finished_child(original_session_id);
            }
            let (event, cleanup) = prepare_event_for_session(event, &alignment_state);
            return Ok(Some(RoutedHookEvent {
                event,
                cleanup,
                session_gate,
            }));
        }
    }

    async fn authorize_alias_owner(
        &self,
        alias: Option<&SessionAlias>,
        authenticated: AuthenticatedRouting<'_>,
    ) -> Result<(), CliError> {
        let (Some(owner), Some(alias), Some(alias_owner)) = (
            authenticated.owner,
            alias,
            alias.and_then(SessionAlias::authenticated_owner),
        ) else {
            return Ok(());
        };
        if alias_owner == owner
            && owner_matches(
                &self.authenticated_owners,
                &self.authenticated_reservations,
                &alias.parent_session_id,
                alias_owner,
            )
            .await
        {
            return Ok(());
        }
        Err(CliError::Unauthorized(format!(
            "Relay hook client does not own session '{}'",
            alias.parent_session_id
        )))
    }

    async fn promote_pending_children(
        &self,
        parent_session_id: &str,
        config: SessionConfig,
        authenticated: AuthenticatedRouting<'_>,
    ) -> Result<(), CliError> {
        let gate = session_gate(&self.session_gates, parent_session_id).await;
        let _gate = gate.lock().await;
        let _routing = self.alignment_routing.lock().await;
        let mut alignment_state = self.alignment.lock().await;
        let mut sessions = self.inner.lock().await;
        promote_pending_subagents_for_parent(
            &mut sessions,
            &mut alignment_state,
            parent_session_id,
            config,
            authenticated,
        )
        .await
    }

    /// Legacy manual-lifecycle entry point retained for tests that drive correlation behavior
    /// directly. Production gateway traffic uses [`Self::prepare_gateway_call`] +
    /// `llm_call_execute` / `llm_stream_call_execute` so the runtime owns start/end events.
    ///
    /// Explicit session IDs win, a single active hook session is reused as a convenience fallback,
    /// and otherwise a synthetic gateway session is created so pure proxy use still emits runtime
    /// events. When this path creates a brand-new session (i.e., a real agent's gateway request
    /// beat its SessionStart hook), the session's agent_kind is inferred from the gateway provider
    /// rather than defaulting to `Gateway`. Without this inference, the session's exported agent
    /// name (in ATIF and Phoenix scope spans) would freeze as "gateway" for the lifetime of the
    /// session, even after a SessionStart hook arrives, because observer identities are baked at
    /// scope-open time. With it, an Anthropic Messages call before SessionStart still labels the
    /// trace as `claude-code`, an OpenAI Responses call as `codex`, etc.
    #[cfg(test)]
    pub(crate) async fn start_llm(
        &self,
        headers: &HeaderMap,
        start: LlmGatewayStart,
    ) -> Result<ActiveLlm, CliError> {
        let mut start = start;
        let config = self.default_config.session_config_from_headers(headers);
        let alias = self.resolve_start_alias(&mut start, config.clone()).await?;
        let session_id = {
            let sessions = self.inner.lock().await;
            start
                .session_id
                .clone()
                .or_else(|| single_active_session_id(&sessions))
                .unwrap_or_else(|| format!("{}-gateway", AgentKind::Gateway.as_str()))
        };
        let gate = session_gate(&self.session_gates, &session_id).await;
        let _gate = gate.lock().await;
        let mut sessions = self.inner.lock().await;
        let inferred_agent_kind = alignment::agent_kind_for_gateway_provider(&start.provider);
        let session = sessions
            .entry(session_id.clone())
            .or_insert_with(|| Session::new(session_id, inferred_agent_kind, config));
        let mut active = session.start_llm(start).await?;
        if let Some(alias) = alias {
            active.session_id = alias.parent_session_id;
            active.owner_subagent_id = active.owner_subagent_id.or(Some(alias.subagent_id));
        }
        Ok(active)
    }

    /// Prepares a managed LLM execution against the right session and scope context.
    ///
    /// Resolves the session, opens the turn scope if needed, computes the parent scope and
    /// correlation metadata, and returns a [`GatewayCallPrep`]. The returned prep carries the
    /// `ScopeStackHandle` that callers must restore around `llm_call_execute` /
    /// `llm_stream_call_execute` so the runtime emits start/end events under the same agent or
    /// subagent scope the prep was opened under.
    ///
    /// Request correlation and scope preparation run under the session gate, outside the
    /// shared directory lock. Cancellation restores the session before releasing its gate.
    pub(crate) async fn prepare_gateway_call(
        &self,
        headers: &HeaderMap,
        start: LlmGatewayStart,
    ) -> Result<GatewayCallPrep, CliError> {
        let activity = self.session_activity.begin();
        if self.session_activity.is_closing() {
            return Err(CliError::Launch("session manager is closing".into()));
        }
        let mut start = start;
        let config = self.default_config.session_config_from_headers(headers);
        self.resolve_start_alias(&mut start, config.clone()).await?;
        let (session_id, session_finish) = {
            let sessions = self.inner.lock().await;
            let preparing = self
                .gateway_preparing
                .lock()
                .expect("gateway preparation lock poisoned");
            gateway_session_for_call_with_preparing(&start, &sessions, &preparing)
        };
        let gate = session_gate(&self.session_gates, &session_id).await;
        let gate = gate.lock_owned().await;
        let (session, created_session) = {
            let mut sessions = self.inner.lock().await;
            let previous = sessions.remove(&session_id);
            let created = previous.is_none();
            let session = previous.unwrap_or_else(|| {
                Session::new(
                    session_id.clone(),
                    alignment::agent_kind_for_gateway_provider(&start.provider),
                    config,
                )
            });
            self.gateway_preparing
                .lock()
                .expect("gateway preparation lock poisoned")
                .insert(session_id.clone());
            (session, created)
        };
        let mut in_flight = InFlightSession::for_gateway(
            self.inner.clone(),
            session_id,
            session,
            gate,
            activity,
            self.gateway_preparing.clone(),
        );
        self.recall_finished_child(in_flight.session_mut(), &mut start)
            .await;
        let result = in_flight
            .session_mut()
            .prepare_gateway_call(start, headers)
            .await;
        match result {
            Ok(mut prep) => {
                in_flight.gateway_call_prepared(
                    prep.owner_subagent_id.clone(),
                    prep.context.candidate_workers.clone(),
                );
                prep.session_finish = if session_finish != GatewaySessionFinish::Close
                    && in_flight.session_mut().is_empty()
                {
                    GatewaySessionFinish::PruneIfEmpty
                } else {
                    session_finish
                };
                drop(in_flight.restore().await);
                Ok(prep)
            }
            Err(error) => {
                if created_session && in_flight.session_mut().is_empty() {
                    drop(in_flight.discard());
                } else {
                    drop(in_flight.restore().await);
                }
                Err(error)
            }
        }
    }

    async fn recall_finished_child(&self, session: &mut Session, start: &mut LlmGatewayStart) {
        let owner = {
            let owners = self.authenticated_owners.lock().await;
            match owners.get(&session.session_id) {
                Some(owner) => Some(owner.clone()),
                None => self
                    .authenticated_reservations
                    .lock()
                    .await
                    .get(&session.session_id)
                    .map(|(owner, _)| owner.clone()),
            }
        };
        if session.is_empty()
            && self.alignment.lock().await.is_finished_child(
                &session.session_id,
                owner.as_deref(),
                alignment::agent_kind_for_gateway_provider(&start.provider),
            )
        {
            let child = session.session_id.clone();
            session.recall_finished_subagent(&child);
            start.subagent_id = Some(child);
            return;
        }
        let Some(child) = start.subagent_id.as_deref() else {
            return;
        };
        if session.subagents.contains_key(child)
            || session.retiring_subagents.contains_key(child)
            || session.completed_subagents.contains(child)
        {
            return;
        }
        if session.turn_end_reported {
            session.recall_background_subagent(child);
        } else if self.completions.lock().await.contains_child(
            owner.as_deref(),
            &session.session_id,
            session.agent_kind,
            child,
        ) {
            session.recall_finished_subagent(child);
        }
    }

    /// Marks a managed gateway LLM call as finished for idle-timeout purposes.
    ///
    /// Runtime-managed LLM spans are emitted outside the session lock, so the session keeps a small
    /// in-flight counter to prevent the idle sweeper from closing a turn while an upstream
    /// provider request or streaming response is still active. Completion also refreshes the
    /// owning child when errors or cancellation leave no response hints.
    pub(crate) async fn finish_gateway_call(
        &self,
        context: &GatewayCallContext,
        finish: GatewaySessionFinish,
    ) {
        let session_id = context.session_identifier.as_str();
        let gate = session_gate(&self.session_gates, session_id).await;
        let gate_guard = gate.lock().await;
        let mut sessions = self.inner.lock().await;
        let Some(session) = sessions.get_mut(session_id) else {
            return;
        };
        if session.session_instance_identifier != context.session_instance_identifier {
            return;
        }
        if session.gateway_worker_is_current(context) {
            session.touch_subagent_activity(context.owner_subagent_identifier.as_deref());
            session.touch_activity();
        }
        session.touch_candidate_workers(&context.candidate_workers);
        // A retired worker still owns its request reservation in this session.
        session.finish_gateway_call(
            context.owner_subagent_identifier.as_deref(),
            &context.candidate_workers,
        );
        let completed = sessions.get(session_id).is_some_and(|session| {
            session.active_gateway_calls == 0
                && match finish {
                    GatewaySessionFinish::Retain => session.discard_deferred && session.is_empty(),
                    GatewaySessionFinish::PruneIfEmpty => session.is_empty(),
                    GatewaySessionFinish::Close => true,
                }
        });
        let mut closing = completed.then(|| sessions.remove(session_id)).flatten();
        drop(sessions);
        drop(gate_guard);

        if completed {
            release_closed_owner_ids(
                &self.inner,
                &self.session_gates,
                &self.authenticated_owners,
                &HashSet::from([session_id.to_string()]),
            )
            .await;
        }

        if finish == GatewaySessionFinish::Close
            && let Some(session) = closing.as_mut()
        {
            match session
                .close_for_shutdown("uncorrelated_gateway_call_complete")
                .await
            {
                Ok(()) => log::info!(
                    target: "nemo_relay.session",
                    event = "session_closed",
                    session_id = session_id;
                    "Session closed"
                ),
                Err(error) => log::warn!(
                    target: "nemo_relay.session",
                    event = "session_cleanup_failed",
                    session_id = session_id,
                    reason = "isolated_session_close",
                    error_kind = error.log_kind();
                    "Session cleanup failed"
                ),
            }
        }
    }

    /// Returns true while any session still owns active observable work.
    ///
    /// Host sessions can remain durable after their current turn ends because Codex may omit
    /// `SessionEnd`. A dormant agent scope must therefore not keep the MCP-managed sidecar alive
    /// forever. Active tasks, turns, subagents, tools, LLMs, and
    /// gateway calls still block idle shutdown; [`Self::close_all`] balances the dormant agent scope
    /// when the gateway exits.
    pub(crate) async fn has_open_sessions(&self) -> bool {
        if self.session_activity.has_active() {
            return true;
        }
        self.inner
            .lock()
            .await
            .values()
            .any(Session::blocks_plugin_idle_shutdown)
    }

    #[cfg(test)]
    pub(crate) async fn test_contains_session(&self, session_id: &str) -> bool {
        self.session_activity.wait_for_idle().await;
        self.inner.lock().await.contains_key(session_id)
    }

    /// Legacy manual-lifecycle close paired with [`Self::start_llm`]. Production gateway traffic
    /// no longer needs this helper because managed execution emits the end event automatically.
    ///
    /// The captured stack is restored around `llm_call_end` so asynchronous gateway body handling
    /// closes the correct scoped event even after the original request task has moved on.
    #[cfg(test)]
    pub(crate) async fn end_llm(
        &self,
        active: ActiveLlm,
        response: Value,
        metadata: Value,
    ) -> Result<(), CliError> {
        let response_for_hints = response.clone();
        let session_id = active.session_id.clone();
        let llm_id = active.handle.uuid.to_string();
        let owner_subagent_id = active.owner_subagent_id.clone();
        let gate = session_gate(&self.session_gates, &session_id).await;
        let _gate = gate.lock().await;
        {
            let mut sessions = self.inner.lock().await;
            let Some(session) = sessions.get_mut(&session_id) else {
                return Ok(());
            };
            if session.llms.remove(&llm_id).is_none() {
                return Ok(());
            }
        }
        TASK_SCOPE_STACK
            .scope(active.stack, async move {
                llm_call_end(
                    LlmCallEndParams::builder()
                        .handle(&active.handle)
                        .response(response)
                        .metadata(metadata)
                        .build(),
                )
                .map_err(CliError::from)
            })
            .await?;
        // Manual lifecycle events publish on the serial dispatcher. This
        // test-only seam returns after the matching end event is observable so
        // a subsequent synthetic provider call cannot overtake it.
        nemo_relay_runtime::api::subscriber::flush_subscribers().map_err(CliError::from)?;
        let mut sessions = self.inner.lock().await;
        if let Some(session) = sessions.get_mut(&session_id) {
            session
                .record_completed_llm_response(Cow::Owned(response_for_hints), owner_subagent_id);
        }
        Ok(())
    }

    /// Records tool-call hints from a completed gateway response onto the owning session.
    ///
    /// The runtime owns the LLM lifecycle when the gateway uses managed execution, so the
    /// per-response tool-hint extraction that `end_llm` would normally do has to be triggered
    /// explicitly after the managed pipeline returns. Missing or already-removed sessions are
    /// silently skipped because hints are advisory.
    /// Borrowed responses are copied only when an active parent turn needs to retain its output;
    /// owned responses can transfer that output directly into the session.
    pub(crate) async fn record_gateway_response_hints(
        &self,
        context: &GatewayCallContext,
        response: Cow<'_, Value>,
        telemetry: Option<oneshot::Receiver<ResponseTelemetry>>,
    ) {
        // A prepared canonical session must never follow a newly assigned child alias.
        if self
            .alignment
            .lock()
            .await
            .alias_for_session(&context.session_identifier)
            .is_some()
        {
            return;
        }
        let session_id = &context.session_identifier;
        let owner_subagent_id = context.owner_subagent_identifier.as_deref();
        let gate = session_gate(&self.session_gates, session_id).await;
        let _gate = gate.lock().await;
        let policy = {
            let sessions = self.inner.lock().await;
            sessions
                .get(session_id)
                .map(|session| session.gateway_response_policy(context))
        };
        let Some((turn_output, collect_hints)) = policy else {
            return;
        };
        if turn_output == TurnOutputPolicy::Keep && !collect_hints {
            return;
        }
        let prepared = PreparedGatewayResponse::new(response, context, turn_output, collect_hints);
        let previous_output = {
            let mut sessions = self.inner.lock().await;
            sessions.get_mut(session_id).and_then(|session| {
                session.record_prepared_gateway_response(prepared, owner_subagent_id, telemetry)
            })
        };
        // Releasing a large previous response can also be costly. Drop it after
        // releasing the directory so unrelated sessions can finish concurrently.
        drop(previous_output);
    }

    /// Record borrowed response hints immediately when all session locks are available.
    /// Returns false without changing session state if the async path must wait.
    pub(crate) fn try_record_gateway_response_hints(
        &self,
        context: &GatewayCallContext,
        response: &Value,
        telemetry: &mut Option<oneshot::Receiver<ResponseTelemetry>>,
    ) -> bool {
        let Ok(alignment) = self.alignment.try_lock() else {
            return false;
        };
        if alignment
            .alias_for_session(&context.session_identifier)
            .is_some()
        {
            return true;
        }
        drop(alignment);
        let session_id = &context.session_identifier;
        let owner_subagent_id = context.owner_subagent_identifier.as_deref();
        let Ok(gates) = self.session_gates.try_lock() else {
            return false;
        };
        let Some(gate) = gates.get(session_id).cloned() else {
            return false;
        };
        drop(gates);
        let Ok(_gate) = gate.try_lock() else {
            return false;
        };
        let policy = {
            let Ok(sessions) = self.inner.try_lock() else {
                return false;
            };
            sessions
                .get(session_id)
                .map(|session| session.gateway_response_policy(context))
        };
        let Some((turn_output, collect_hints)) = policy else {
            return true;
        };
        if turn_output == TurnOutputPolicy::Keep && !collect_hints {
            return true;
        }
        let prepared = PreparedGatewayResponse::new(
            Cow::Borrowed(response),
            context,
            turn_output,
            collect_hints,
        );
        let Ok(mut sessions) = self.inner.try_lock() else {
            // Preparing a response does not mutate session state. Contention here
            // therefore falls back to the async observer without partial updates.
            return false;
        };
        let previous_output = sessions.get_mut(session_id).and_then(|session| {
            session.record_prepared_gateway_response(prepared, owner_subagent_id, telemetry.take())
        });
        drop(sessions);
        drop(previous_output);
        true
    }

    /// Closes every still-open session before gateway teardown.
    ///
    /// Some harnesses can exit without a native `SessionEnd` hook. Gateway shutdown is the last
    /// deterministic lifecycle boundary for those sessions, so close open scopes while
    /// observability plugins are still active. Applies to Codex transparent runs today.
    pub(crate) async fn close_all(&self, reason: &str) -> Result<(), CliError> {
        self.session_activity.begin_closing();
        self.session_activity.wait_for_idle().await;
        self.alignment.lock().await.clear();
        self.authenticated_owners.lock().await.clear();
        let mut sessions = {
            let mut guard = self.inner.lock().await;
            guard
                .drain()
                .map(|(_, session)| session)
                .collect::<Vec<_>>()
        };
        close_sessions_for_shutdown(&mut sessions, reason).await
    }

    #[cfg(test)]
    pub(crate) async fn close_idle_sessions_at(
        &self,
        now: Instant,
        timeout: Duration,
        reason: &str,
    ) -> Result<usize, CliError> {
        IdleSessionCleanup::new(
            &self.inner,
            &self.session_gates,
            &self.authenticated_owners,
            &self.alignment,
            &self.completions,
            &self.session_activity,
        )
        .close(now, timeout, reason)
        .await
    }

    // Applies known or pending child-session aliases before the gateway chooses a session. This is
    // deliberately before the `inner` lock in `start_llm`/`prepare_gateway_call` so a child-thread
    // gateway request can promote its pending parent/subagent relationship instead of creating a
    // synthetic child root.
    async fn resolve_start_alias(
        &self,
        start: &mut LlmGatewayStart,
        config: SessionConfig,
    ) -> Result<Option<SessionAlias>, CliError> {
        let Some(session_id) = start.session_id.clone() else {
            return Ok(None);
        };
        loop {
            let (alias, pending, pending_token, parent_session_id) = {
                let alignment_state = self.alignment.lock().await;
                if let Some(alias) = alignment_state.alias_for_session(&session_id) {
                    let parent_session_id = alias.parent_session_id.clone();
                    (Some(alias), None, None, parent_session_id)
                } else if let Some((token, pending)) =
                    alignment_state.pending_for_session(&session_id)
                {
                    let parent_session_id = pending.parent_session_id().to_string();
                    (None, Some(pending), Some(token), parent_session_id)
                } else {
                    return Ok(None);
                }
            };

            let gate = session_gate(&self.session_gates, &parent_session_id).await;
            let _gate = gate.lock().await;
            let _routing = self.alignment_routing.lock().await;
            let mut owners = self.authenticated_owners.lock().await;
            let mut alignment_state = self.alignment.lock().await;
            let route_is_unchanged = match alias.as_ref() {
                Some(alias) => {
                    alignment_state.alias_for_session(&session_id).as_ref() == Some(alias)
                }
                None => pending_token.is_some_and(|token| {
                    alignment_state.alias_for_session(&session_id).is_none()
                        && alignment_state.pending_token_for_session(&session_id) == Some(token)
                }),
            };
            if !route_is_unchanged {
                continue;
            }
            if let Some(alias) = alias {
                if let Some(alias_owner) = alias.authenticated_owner()
                    && owners
                        .get(&alias.parent_session_id)
                        .is_none_or(|existing| existing != alias_owner)
                {
                    return Err(CliError::Unauthorized(format!(
                        "Relay gateway request does not own session '{}'",
                        alias.parent_session_id
                    )));
                }
                apply_start_alias(start, &alias);
                return Ok(Some(alias));
            }

            let pending = pending.expect("stable route should contain an alias or pending start");
            let pending_token =
                pending_token.expect("stable pending route should contain an identity token");
            if let Some(owner) = pending.authenticated_owner() {
                match owners.get(pending.parent_session_id()) {
                    Some(existing) if existing != owner => {
                        return Err(CliError::Unauthorized(format!(
                            "Relay gateway request does not own session '{}'",
                            pending.parent_session_id()
                        )));
                    }
                    Some(_) => {}
                    None => {
                        owners.insert(pending.parent_session_id().to_string(), owner.to_string());
                    }
                }
            }
            // The parent ownership decision is complete. Do not carry the owner map lock into
            // session promotion, which acquires the session directory before checking ownership.
            drop(owners);
            let mut sessions = self.inner.lock().await;
            let promotion = promote_pending_subagent(
                &mut sessions,
                &mut alignment_state,
                session_id.clone(),
                pending,
                config,
                AuthenticatedRouting::new(
                    None,
                    &self.authenticated_owners,
                    &self.authenticated_reservations,
                ),
            )
            .await;
            alignment_state.remove_pending_if_current(&session_id, pending_token);
            let alias = promotion?;
            if let Some(alias) = alias.as_ref() {
                apply_start_alias(start, alias);
            }
            return Ok(alias);
        }
    }
}

fn explicit_agent_name(metadata: &Value) -> Option<&str> {
    metadata
        .get("gen_ai.agent.name")
        .and_then(Value::as_str)
        .filter(|name| !name.trim().is_empty())
}

fn scope_agent_name(scope: &ScopeHandle) -> Option<&str> {
    scope.metadata.as_ref().and_then(explicit_agent_name)
}

// Keep defaulting consistent with the exporter's canonical and legacy string aliases.
fn set_tool_metadata_default(
    metadata: &mut Map<String, Value>,
    canonical: &str,
    alias: &str,
    default: &str,
) {
    if [canonical, alias].iter().any(|key| {
        metadata
            .get(*key)
            .and_then(Value::as_str)
            .is_some_and(|value| !value.trim().is_empty())
    }) {
        return;
    }
    metadata.insert(canonical.to_string(), json!(default));
    // The exporter uses value-matched provenance to distinguish fallbacks from
    // explicit instrumentation when completion brings better information.
    let defaults = metadata
        .entry("nemo_relay.tool.execution.defaults")
        .or_insert_with(|| json!({}));
    if !defaults.is_object() {
        *defaults = json!({});
    }
    defaults
        .as_object_mut()
        .expect("defaults was normalized to an object")
        .insert(canonical.to_string(), json!(default));
}

/// Import the launcher's W3C context from the hook that creates a session.
///
/// The context is rootless: Relay still roots the session at its first local Agent scope, while
/// OpenTelemetry exports that scope as a child of the launcher's span. Invalid headers are logged
/// and ignored by the runtime, leaving the session in a new trace.
fn launcher_trace_parent(config: &SessionConfig) -> Option<PropagationContext> {
    let launcher = config.launcher_trace_context.as_ref()?;
    let context = PropagationContext {
        version: PropagationContext::VERSION,
        root_uuid: None,
        parent_uuid: uuid::Uuid::now_v7(),
        traceparent: Some(launcher.traceparent.clone()),
        tracestate: launcher.tracestate.clone(),
    }
    .normalized();
    context.traceparent.is_some().then_some(context)
}

/// Open a session or subagent scope stack below the launcher's trace when one was imported.
fn session_scope_stack(launcher_trace_parent: Option<&PropagationContext>) -> ScopeStackHandle {
    launcher_trace_parent
        .and_then(|context| create_scope_stack_from_propagation(context).ok())
        .unwrap_or_else(create_scope_stack)
}

impl Session {
    // Constructs per-session runtime state without creating a scope yet. The root agent scope is
    // opened lazily on the first event or gateway LLM call so sessions created from hints and pure
    // gateway traffic share the same initialization path.
    fn new(session_id: String, agent_kind: AgentKind, config: SessionConfig) -> Self {
        let launcher_trace_parent = launcher_trace_parent(&config);
        Self {
            agent_kind,
            session_id,
            session_instance_identifier: uuid::Uuid::now_v7(),
            gateway_call_sequence: 0,
            tool_argument_transform: None,
            scope_stack: session_scope_stack(launcher_trace_parent.as_ref()),
            launcher_trace_parent,
            session_started: false,
            pending_start_mark: false,
            session_metadata: Value::Null,
            agent_scope: None,
            task_scope: None,
            task_awaiting_synthesis: false,
            root_turn: RootTurnState::default(),
            turn_index: 0,
            turn_end_reported: false,
            subagents: HashMap::new(),
            retiring_subagents: HashMap::new(),
            subagent_stack: Vec::new(),
            completed_subagents: HashSet::new(),
            background_subagents: HashSet::new(),
            llms: HashMap::new(),
            tools: HashMap::new(),
            recovered_tool_completions: completion::CompletionCache::default(),
            correlation: SessionCorrelation::default(),
            last_activity: session_now(),
            active_gateway_calls: 0,
            discard_deferred: false,
            active_subagent_gateway_calls: HashMap::new(),
            config,
        }
    }

    // A child session can only be converted into a subagent before any real scope, LLM, or tool
    // state has been opened for it. Once work exists under the child, reparenting would move only
    // future events and leave an inconsistent trace.
    fn can_reparent_as_subagent_alias(&self) -> bool {
        self.is_empty()
    }

    /// Report whether the session has neither an announced lifecycle nor open runtime work.
    fn is_empty(&self) -> bool {
        !self.session_started
            && self.agent_scope.is_none()
            && self.task_scope.is_none()
            && !self.root_turn.is_open()
            && !self.has_subagent_work()
            && self.subagent_stack.is_empty()
            && self.llms.is_empty()
            && self.tools.is_empty()
    }

    fn holds_only_gateway_calls(&self) -> bool {
        self.is_empty() && self.active_gateway_calls > 0
    }

    fn discard_after_hook(&mut self, session_ended: bool) -> bool {
        self.discard_deferred = !session_ended && self.holds_only_gateway_calls();
        self.is_empty() && !self.discard_deferred
    }

    fn blocks_plugin_idle_shutdown(&self) -> bool {
        self.task_scope.is_some()
            || self.root_turn.is_open()
            || self.has_subagent_work()
            || !self.subagent_stack.is_empty()
            || !self.llms.is_empty()
            || !self.tools.is_empty()
            || self.active_gateway_calls > 0
    }

    fn has_subagent_work(&self) -> bool {
        !self.subagents.is_empty() || !self.retiring_subagents.is_empty()
    }

    fn touch_activity(&mut self) {
        self.last_activity = session_now();
    }

    /// Refresh only the child that produced activity; parent traffic cannot renew a dead child.
    fn touch_subagent_activity(&mut self, id: Option<&str>) {
        if let Some(subagent) = id.and_then(|id| self.subagents.get_mut(id)) {
            subagent.last_activity = session_now();
        }
    }

    fn touch_candidate_workers(&mut self, candidate_workers: &[CandidateWorker]) {
        let now = session_now();
        for candidate in candidate_workers {
            if let Some(worker) = self.subagents.get_mut(&candidate.identifier)
                && worker.scope_handle.uuid == candidate.scope_identifier
            {
                worker.last_activity = now;
            }
        }
    }

    /// Find Codex children that have stopped reporting activity.
    /// Open tools get a longer inactivity allowance because they have no progress hooks.
    /// Managed requests and manually tracked LLM calls protect their containing scopes.
    fn stale_subagent_ids(&self, now: Instant, timeout: Duration) -> Vec<String> {
        if self.agent_kind != AgentKind::Codex {
            return Vec::new();
        }
        self.subagents
            .iter()
            .filter(|(id, subagent)| {
                let child_timeout = if self
                    .tools
                    .values()
                    .any(|tool| tool.owner_subagent_id.as_deref() == Some(id.as_str()))
                {
                    timeout.max(CODEX_TOOL_IDLE_TIMEOUT)
                } else {
                    timeout
                };
                now.checked_duration_since(subagent.last_activity)
                    .is_some_and(|elapsed| elapsed >= child_timeout)
                    && !self.active_subagent_gateway_calls.contains_key(id.as_str())
                    && !self.llms.values().any(|handle| {
                        handle
                            .metadata
                            .as_ref()
                            .and_then(|metadata| metadata.get("llm_correlation_subagent_id"))
                            .and_then(Value::as_str)
                            == Some(id.as_str())
                    })
            })
            .map(|(id, _)| id.clone())
            .collect()
    }

    /// Close stale children independently of root activity and clear their synthesis reservation.
    async fn close_stale_subagents(
        &mut self,
        now: Instant,
        timeout: Duration,
    ) -> Result<(Vec<String>, Option<SubscriberDelivery>), CliError> {
        let identifiers = self
            .stale_subagent_ids(now, timeout)
            .into_iter()
            .map(|identifier| (identifier, SubagentRetirementReason::IdleExpiry))
            .collect();
        self.close_idle_subagent_ids(identifiers).await
    }

    async fn close_idle_subagents(
        &mut self,
        now: Instant,
        timeout: Duration,
    ) -> Result<(Vec<String>, Option<SubscriberDelivery>), CliError> {
        let identifiers = self
            .stale_subagent_ids(now, timeout)
            .into_iter()
            .map(|identifier| (identifier, SubagentRetirementReason::IdleExpiry))
            .chain(
                self.retiring_subagents
                    .iter()
                    .map(|(identifier, retiring)| (identifier.clone(), retiring.reason)),
            )
            .collect();
        self.close_idle_subagent_ids(identifiers).await
    }

    async fn close_idle_subagent_ids(
        &mut self,
        candidates: Vec<(String, SubagentRetirementReason)>,
    ) -> Result<(Vec<String>, Option<SubscriberDelivery>), CliError> {
        let expires_reservation = candidates
            .iter()
            .any(|(_, reason)| *reason == SubagentRetirementReason::IdleExpiry);
        let mut delivery = None;
        let mut first_error = None;
        for (identifier, reason) in &candidates {
            match self
                .close_subagent_scope(identifier, json!({ "status": "idle_timeout" }), None)
                .await
            {
                Ok(receipt) => delivery = receipt.or(delivery),
                Err(error) => {
                    if let Some(retiring) = self.retiring_subagents.get_mut(identifier) {
                        retiring.reason = *reason;
                    }
                    first_error.get_or_insert(error);
                }
            }
        }
        if expires_reservation && !self.has_subagent_work() {
            self.task_awaiting_synthesis = false;
            if !self.root_turn.is_open() {
                match self.close_task_scope(json!({ "status": "idle_timeout" })) {
                    Ok(receipt) => delivery = receipt.or(delivery),
                    Err(error) => {
                        first_error.get_or_insert(error);
                    }
                }
            }
        }
        if let Some(error) = first_error {
            if let Some(receipt) = delivery {
                let _ = receipt.wait().await;
            }
            return Err(error);
        }
        Ok((
            candidates
                .into_iter()
                .map(|(identifier, _)| identifier)
                .collect(),
            delivery,
        ))
    }

    fn recall_finished_subagent(&mut self, id: &str) {
        if !self.subagents.contains_key(id) && !self.retiring_subagents.contains_key(id) {
            self.completed_subagents.insert(id.to_owned());
        }
    }

    fn recall_background_subagent(&mut self, id: &str) {
        self.recall_finished_subagent(id);
        if self.completed_subagents.contains(id) {
            self.background_subagents.insert(id.to_owned());
        }
    }

    fn has_finished_child(&self, event: &NormalizedEvent, child: Option<&str>) -> bool {
        !matches!(event, NormalizedEvent::SubagentStarted(_))
            && child.is_some_and(|id| self.completed_subagents.contains(id))
    }

    fn begin_gateway_call(&mut self) {
        self.active_gateway_calls += 1;
    }

    fn finish_gateway_call(
        &mut self,
        owner_subagent_id: Option<&str>,
        candidate_workers: &[CandidateWorker],
    ) {
        let candidates = candidate_workers
            .iter()
            .map(|worker| worker.identifier.as_str());
        for id in owner_subagent_id.into_iter().chain(candidates) {
            if let Some(count) = self.active_subagent_gateway_calls.get_mut(id) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    self.active_subagent_gateway_calls.remove(id);
                }
            }
        }
        self.active_gateway_calls = self.active_gateway_calls.saturating_sub(1);
    }

    /// Select idle sessions or sessions with expired Codex children for sweeping.
    fn needs_idle_cleanup(&self, now: Instant, timeout: Duration) -> bool {
        self.is_idle_for(now, timeout)
            || !self.retiring_subagents.is_empty()
            || !self.stale_subagent_ids(now, timeout).is_empty()
    }

    /// Allow whole-session idle cleanup only when no tools or model requests remain active.
    fn is_idle_for(&self, now: Instant, timeout: Duration) -> bool {
        (self.root_turn.is_open()
            || self.task_scope.is_some()
            || self.holds_only_an_unannounced_agent_scope())
            && self.active_gateway_calls == 0
            && self.llms.is_empty()
            && self.tools.is_empty()
            && now.duration_since(self.last_activity) >= timeout
    }

    fn is_active_or_recent(&self, now: Instant) -> bool {
        self.blocks_plugin_idle_shutdown()
            || now
                .checked_duration_since(self.last_activity)
                .is_none_or(|elapsed| elapsed < AGENT_IDLE_TIMEOUT)
    }

    // Runs one normalized hook event inside this session's scope stack. Dispatch stays synchronous
    // inside the scoped closure so lifecycle ordering from each hook request is preserved exactly.
    async fn apply(
        &mut self,
        event: NormalizedEvent,
    ) -> Result<Option<SubscriberDelivery>, CliError> {
        let child = completion::hook_child(&event);
        self.touch_activity();
        self.touch_subagent_activity(child.as_deref());
        let stack = self.scope_stack.clone();
        TASK_SCOPE_STACK
            .scope(stack, async move {
                match event {
                    NormalizedEvent::AgentStarted(event) => self.start_agent(event).map(|()| None),
                    NormalizedEvent::AgentEnded(event) => self.end_agent(event).await,
                    NormalizedEvent::TurnStarted(event) => self.start_turn_boundary(event).await,
                    NormalizedEvent::TurnEnded(event) => self.end_turn(event).await,
                    NormalizedEvent::SubagentStarted(event) => {
                        self.start_subagent(event).await.map(|()| None)
                    }
                    NormalizedEvent::SubagentEnded(event) => self.end_subagent(event).await,
                    NormalizedEvent::LlmHint(event) => self.add_llm_hint(event).map(|()| None),
                    NormalizedEvent::ToolStarted(event) => {
                        self.start_tool(event).await.map(|()| None)
                    }
                    NormalizedEvent::ToolEnded(event) => self.end_tool(event).await,
                    NormalizedEvent::PromptSubmitted(event) => self.start_turn(event).await,
                    NormalizedEvent::Compaction(event) => {
                        self.mark("compaction", event).map(|()| None)
                    }
                    NormalizedEvent::Notification(event) => {
                        self.mark("notification", event).map(|()| None)
                    }
                    NormalizedEvent::HookMark(event) => {
                        let name = if event
                            .metadata
                            .get(SKILL_LOAD_SOURCE_KEY)
                            .and_then(Value::as_str)
                            == Some(SKILL_LOAD_SOURCE_PROMPT_EXPANSION)
                        {
                            "skill.load.inferred"
                        } else {
                            "hook_mark"
                        };
                        self.mark(name, event).map(|()| None)
                    }
                }
            })
            .await
    }

    async fn apply_finished_child(
        &mut self,
        event: NormalizedEvent,
    ) -> Result<Option<SubscriberDelivery>, CliError> {
        let NormalizedEvent::ToolStarted(event) = event else {
            return Ok(None);
        };
        if self
            .recovered_tool_completions
            .contains(&completion::recovered_tool_key(
                &self.session_id,
                &event.tool_call_id,
            ))
        {
            return Ok(None);
        }
        let arguments = if event.arguments.is_null() {
            self.cleanup_correlation_state();
            self.matching_tool_hint_index(&event)
                .map(|index| {
                    self.correlation.pending_tool_hints[index]
                        .hint
                        .arguments
                        .clone()
                })
                .unwrap_or(event.arguments)
        } else {
            event.arguments
        };
        let (_, rewrite) = TASK_SCOPE_STACK
            .scope(
                self.scope_stack.clone(),
                Self::gate_tool(
                    self.agent_kind,
                    &event.tool_name,
                    &event.tool_call_id,
                    arguments,
                ),
            )
            .await?;
        self.tool_argument_transform = rewrite;
        Ok(None)
    }

    // Legacy manual-lifecycle gateway start used by tests. Production code uses
    // `prepare_gateway_call` + managed execution.
    #[cfg(test)]
    async fn start_llm(&mut self, start: LlmGatewayStart) -> Result<ActiveLlm, CliError> {
        self.touch_activity();
        let stack = self.scope_stack.clone();
        TASK_SCOPE_STACK
            .scope(stack.clone(), async move {
                let mut owner = self.resolve_llm_owner(&start);
                self.close_codex_mcp_results(&start, owner.decision.owner.subagent_id())?;
                self.ensure_turn_started_for_gateway(&start, &mut owner)?;
                let mut attributes = LlmAttributes::empty();
                if start.streaming {
                    attributes |= LlmAttributes::STREAMING;
                }
                self.touch_subagent_activity(owner.decision.owner.subagent_id());
                self.record_llm_request_affinity(
                    &start.provider,
                    &start.request,
                    owner.decision.owner.subagent_id(),
                );
                let metadata = self.merge_llm_identity_metadata(
                    merge_metadata(
                        llm_correlation_metadata(
                            start.metadata,
                            owner.decision.evidence.status(),
                            owner.source(),
                            owner.decision.owner.subagent_id(),
                            owner.hint.as_ref(),
                        ),
                        owner.metadata,
                    ),
                    start.conversation_id.as_deref(),
                );
                let handle = llm_call(
                    LlmCallParams::builder()
                        .name(start.provider.as_str())
                        .request(&start.request)
                        .parent_opt(owner.parent.as_ref())
                        .attributes(attributes)
                        .metadata(metadata)
                        .model_name_opt(start.model_name)
                        .build(),
                )?;
                let active = ActiveLlm {
                    stack,
                    handle,
                    session_id: self.session_id.clone(),
                    owner_subagent_id: owner.decision.owner.into_subagent_id(),
                };
                self.llms
                    .insert(active.handle.uuid.to_string(), active.handle.clone());
                Ok(active)
            })
            .await
    }

    // Prepare ownership without creating an LLM handle. Internal requests retain their structural
    // parent but cannot open conversation turns or participate in task-response bookkeeping.
    // Managed execution emits the model lifecycle after releasing the session lock.
    async fn prepare_gateway_call(
        &mut self,
        start: LlmGatewayStart,
        headers: &HeaderMap,
    ) -> Result<GatewayCallPrep, CliError> {
        self.begin_gateway_call();
        let stack = self.scope_stack.clone();
        let result = TASK_SCOPE_STACK
            .scope(stack.clone(), async {
                let claude_request = self.agent_kind == AgentKind::ClaudeCode
                    && start.provider == "anthropic.messages";
                let request_class = if claude_request {
                    alignment::claude_code::request_class(headers)
                } else {
                    RequestClass::Unknown
                };
                let codex_title_request = self.agent_kind == AgentKind::Codex
                    && start.provider == "openai.responses"
                    && alignment::codex::is_thread_title_request(headers);
                let internal_request = request_class.is_internal() || codex_title_request;
                let mut attributes = LlmAttributes::empty();
                if start.streaming {
                    attributes |= LlmAttributes::STREAMING;
                }
                let mut owner = if internal_request {
                    self.internal_llm_owner(&start)
                } else if request_class == RequestClass::Main {
                    self.main_llm_owner(&start)
                } else if request_class == RequestClass::Subagent {
                    self.subagent_llm_owner(&start)
                } else {
                    self.resolve_llm_owner(&start)
                };
                let owner_finished = owner.decision.owner.is_finished();
                if !owner_finished {
                    self.touch_activity();
                }
                let record_task_response = !internal_request && !owner_finished;
                if record_task_response {
                    self.close_codex_mcp_results(&start, owner.decision.owner.subagent_id())?;
                    self.ensure_turn_started_for_gateway(&start, &mut owner)?;
                    self.record_llm_request_affinity(
                        &start.provider,
                        &start.request,
                        owner.decision.owner.subagent_id(),
                    );
                }
                self.touch_subagent_activity(owner.decision.owner.subagent_id());
                let mut metadata = self.merge_llm_identity_metadata(
                    merge_metadata(
                        llm_correlation_metadata(
                            start.metadata,
                            owner.decision.evidence.status(),
                            owner.source(),
                            owner.decision.owner.subagent_id(),
                            owner.hint.as_ref(),
                        ),
                        owner.metadata,
                    ),
                    start.conversation_id.as_deref(),
                );
                if claude_request {
                    metadata["claude_code_request_class"] = json!(request_class.as_str());
                }
                let mut request = start.request;
                enrich_routing_identity_headers(
                    &mut request,
                    RoutingIdentityHeaderContext {
                        session_id: &self.session_id,
                        agent_kind: self.agent_kind,
                        turn_index: self.turn_index,
                        request_id: start.request_id.as_deref(),
                        owner_id: owner.decision.owner.subagent_id(),
                        parent: owner.parent.as_ref(),
                        root: self
                            .task_scope
                            .as_ref()
                            .or(self.agent_scope.as_ref())
                            .or(self.root_turn.handle()),
                        metadata: &metadata,
                    },
                );
                let candidate_workers = self.candidate_workers(owner.decision.evidence);
                let candidates = candidate_workers
                    .iter()
                    .map(|worker| worker.identifier.as_str());
                for id in owner
                    .decision
                    .owner
                    .subagent_id()
                    .into_iter()
                    .chain(candidates)
                {
                    *self
                        .active_subagent_gateway_calls
                        .entry(id.to_owned())
                        .or_default() += 1;
                }
                self.gateway_call_sequence += 1;
                Ok(GatewayCallPrep {
                    context: self.gateway_call_context(
                        owner.decision.owner.subagent_id(),
                        candidate_workers,
                        owner.parent.as_ref().map(|parent| parent.uuid),
                    ),
                    scope_stack: stack.clone(),
                    session_id: self.session_id.clone(),
                    provider_name: start.provider,
                    request,
                    parent: owner.parent,
                    attributes,
                    metadata,
                    model_name: start.model_name,
                    owner_subagent_id: owner.decision.owner.into_subagent_id(),
                    record_task_response,
                    session_finish: GatewaySessionFinish::Retain,
                })
            })
            .await;
        if result.is_err() {
            self.finish_gateway_call(None, &[]);
        }
        result
    }

    // Records a harness session start without assuming that every harness exposes a reliable
    // session-length span. Some session ids can outlive user-visible work, so those harnesses store
    // metadata here and wait for a bounded turn scope before emitting trace structure.
    fn start_agent(&mut self, event: SessionEvent) -> Result<(), CliError> {
        let emit_start_mark = !self.session_started;
        self.agent_kind = event.agent_kind;
        self.session_started = true;
        self.session_metadata =
            merge_metadata(self.session_metadata.clone(), event.metadata.clone());
        self.ensure_agent_started(event.metadata.clone())?;
        if emit_start_mark && self.agent_kind == AgentKind::Codex && self.task_scope.is_none() {
            self.pending_start_mark = true;
        } else if emit_start_mark {
            emit_mark_event(
                EmitMarkEventParams::builder()
                    .name("session.start")
                    .parent_opt(self.task_scope.as_ref().or(self.agent_scope.as_ref()))
                    .metadata(self.scope_metadata(event.metadata))
                    .build(),
            )?;
        }
        Ok(())
    }

    // Lazily opens the root agent scope for harnesses that have a meaningful session boundary.
    // Harnesses without a reliable session end deliberately skip this and use bounded Custom turn
    // scopes as the top-level observable unit.
    fn ensure_agent_started(&mut self, event_metadata: Value) -> Result<(), CliError> {
        if self.agent_scope.is_some()
            || !alignment::should_emit_session_agent_scope(self.agent_kind)
        {
            return Ok(());
        }
        let _root = get_handle()?;
        let mut metadata = merge_metadata(
            self.scope_metadata(event_metadata),
            json!({ "nemo_relay_scope_role": "session" }),
        );
        self.set_main_agent_scope_name(&mut metadata);
        let scope = push_scope(
            PushScopeParams::builder()
                .name(self.agent_kind.as_str())
                .scope_type(ScopeType::Agent)
                .metadata(metadata)
                .build(),
        )?;
        self.agent_scope = Some(scope);
        Ok(())
    }

    // Opens a new Custom turn scope for a user prompt. If the previous turn never received a
    // terminal hook, close it first so each user input gets a bounded reviewable trace segment.
    async fn start_turn(
        &mut self,
        event: SessionEvent,
    ) -> Result<Option<SubscriberDelivery>, CliError> {
        if let Some(id) = self.child_turn_owner(&event) {
            if self.subagents.contains_key(&id) {
                self.close_child_calls(&id, "superseded_by_next_turn")?;
                self.close_child_turn(&id, json!({ "status": "superseded_by_next_turn" }), None)
                    .await?;
                self.open_child_turn(&id, event.metadata, event.payload)?;
            }
            return Ok(None);
        }
        let (_, mut subscriber_delivery) = self
            .close_stale_subagents(session_now(), AGENT_IDLE_TIMEOUT)
            .await?;
        if self.root_turn.is_open() {
            if self.root_turn.confirm_gateway_prompt() {
                self.mark("prompt_submitted", event)?;
                return Ok(subscriber_delivery);
            }
            let (_, delivery) = self
                .close_turn_for_reason("superseded_by_next_turn")
                .await?;
            subscriber_delivery = delivery;
        }
        let awaiting_synthesis = std::mem::take(&mut self.task_awaiting_synthesis);
        if !self.has_subagent_work() && !awaiting_synthesis {
            subscriber_delivery = self
                .close_task_scope(json!({ "status": "superseded_by_next_task" }))?
                .or(subscriber_delivery);
        }
        self.open_turn(event.metadata, event.payload, "user_prompt")?;
        Ok(subscriber_delivery)
    }

    // Opens a turn at the harness's own `turn_start`, for harnesses that report one.
    //
    // Distinct from `start_turn`, which handles a *prompt* and has to tolerate a prompt arriving
    // while a turn is open. A turn-start hook is unambiguous: whatever is still open belongs to
    // the previous turn and is closed first, so a dropped or missing `turn_end` degrades into one
    // superseded turn rather than merging two turns into one.
    async fn start_turn_boundary(
        &mut self,
        event: SessionEvent,
    ) -> Result<Option<SubscriberDelivery>, CliError> {
        let mut subscriber_delivery = None;
        if self.root_turn.is_open() {
            let (_, delivery) = self
                .close_turn_for_reason("superseded_by_next_turn")
                .await?;
            subscriber_delivery = delivery;
        }
        self.open_turn(event.metadata, event.payload, "turn_start")?;
        Ok(subscriber_delivery)
    }

    // Lazily creates an implicit turn when gateway/tool/LLM activity arrives before a prompt hook.
    // This keeps direct gateway traffic and sparse hook streams bounded by the same lifecycle as
    // prompt-driven turns.
    fn ensure_turn_started(&mut self, event_metadata: Value) -> Result<(), CliError> {
        if self.root_turn.is_open() {
            return Ok(());
        }
        self.open_turn(event_metadata, Value::Null, "implicit")
    }

    // Chooses the enclosing scope for a tool event that arrives with no turn open.
    //
    // Same reasoning as `mark`: a harness that reports its own turn start is telling the gateway
    // where turns begin, so a tool event between turns is genuinely between turns, and opening one
    // to hold it invents a turn the harness never reported. pi's inline-shell gate is what makes
    // this reachable -- a user typing `!cmd` at an idle prompt is outside every turn, while pi's
    // model-invoked tool calls always arrive inside one. Codex and Claude Code report no turn
    // start, so they keep opening turns lazily and are unaffected.
    fn ensure_tool_scope_started(&mut self, event_metadata: Value) -> Result<(), CliError> {
        if self.agent_kind.has_explicit_turn_start() && !self.root_turn.is_open() {
            return self.ensure_agent_started(event_metadata);
        }
        self.ensure_turn_started(event_metadata)
    }

    /// Open a parent turn when gateway traffic is not already owned by a child.
    fn ensure_turn_started_for_gateway(
        &mut self,
        start: &LlmGatewayStart,
        owner: &mut LlmOwnerResolution,
    ) -> Result<(), CliError> {
        if owner.decision.owner.subagent_id().is_some() {
            return Ok(());
        }
        if !self.root_turn.is_open() {
            if let Some(input) =
                alignment::gateway_turn_input(self.agent_kind, &start.provider, &start.request)
            {
                self.open_turn(start.metadata.clone(), input, "gateway_request")?;
            } else {
                self.open_turn(Value::Null, Value::Null, "implicit")?;
            }
        }
        owner.parent = self.root_work_scope();
        Ok(())
    }

    /// Open a parent turn under its exported task or session ancestor.
    fn open_turn(
        &mut self,
        event_metadata: Value,
        input: Value,
        turn_source: &str,
    ) -> Result<(), CliError> {
        self.ensure_agent_started(event_metadata.clone())?;
        self.ensure_task_started(event_metadata.clone())?;
        self.turn_index += 1;
        let agent_name = self.main_turn_agent_name(&event_metadata);
        let mut metadata = merge_metadata(
            self.scope_metadata(event_metadata),
            json!({
                "nemo_relay_scope_role": "turn",
                "turn_index": self.turn_index,
                "turn_source": turn_source,
            }),
        );
        let prompt_observed = turn_source == "user_prompt";
        if self.agent_kind == AgentKind::ClaudeCode {
            metadata["turn_prompt_observed"] = json!(prompt_observed);
        }
        if let Some(agent_name) = agent_name {
            metadata["gen_ai.agent.name"] = json!(agent_name);
        }
        let turn_name = self.turn_scope_name();
        let params = PushScopeParams::builder()
            .name(turn_name.as_str())
            .scope_type(ScopeType::Custom)
            .parent_opt(self.task_scope.as_ref().or(self.agent_scope.as_ref()))
            .metadata(metadata)
            .input(input)
            .build();
        let scope = if turn_source == "gateway_request" {
            push_scope_with_request_prompt(params)?
        } else {
            push_scope(params)?
        };
        let prompt_state = match turn_source {
            "gateway_request" => RootTurnPromptState::GatewayAwaitingPrompt,
            "user_prompt" => RootTurnPromptState::Observed,
            _ => RootTurnPromptState::Unobserved,
        };
        self.root_turn.open(scope, prompt_state);
        self.task_awaiting_synthesis = false;
        self.turn_end_reported = false;
        Ok(())
    }

    /// Lazily export bounded Codex task lineage and the deferred session-start mark.
    fn ensure_task_started(&mut self, metadata: Value) -> Result<(), CliError> {
        if self.agent_kind != AgentKind::Codex || self.task_scope.is_some() {
            return Ok(());
        }
        let mut scope_metadata = merge_metadata(
            self.scope_metadata(metadata),
            json!({ "nemo_relay_scope_role": "task" }),
        );
        self.set_main_agent_scope_name(&mut scope_metadata);
        self.task_scope = Some(push_scope(
            PushScopeParams::builder()
                .name("codex-task")
                .scope_type(ScopeType::Agent)
                .metadata(scope_metadata)
                .build(),
        )?);
        if self.pending_start_mark {
            emit_mark_event(
                EmitMarkEventParams::builder()
                    .name("session.start")
                    .parent_opt(self.task_scope.as_ref())
                    .metadata(self.scope_metadata(Value::Null))
                    .build(),
            )?;
            self.pending_start_mark = false;
        }
        Ok(())
    }

    /// End the task and clear its parent-synthesis reservation.
    fn close_task_scope(&mut self, output: Value) -> Result<Option<SubscriberDelivery>, CliError> {
        self.task_awaiting_synthesis = false;
        let Some(scope) = self.task_scope.take() else {
            return Ok(None);
        };
        Ok(Some(pop_scope_with_subscriber_delivery(
            PopScopeParams::builder()
                .handle_uuid(&scope.uuid)
                .output(output)
                .build(),
        )?))
    }

    // Modern Codex hooks carry the root session ID and a native child agent_id. Legacy child
    // sessions arrive through an authenticated alias. Neither path may supersede the root turn.
    fn child_turn_owner(&self, event: &SessionEvent) -> Option<String> {
        alignment::aliased_turn_subagent_id(event).or_else(|| {
            (self.agent_kind == AgentKind::Codex)
                .then(|| {
                    event
                        .metadata
                        .get("agent_id")
                        .and_then(Value::as_str)
                        .filter(|id| *id != self.session_id)
                        .map(ToOwned::to_owned)
                })
                .flatten()
        })
    }

    /// Return the active child turn, falling back to its delegated agent scope.
    fn child_work_scope(&self, id: &str) -> Option<ScopeHandle> {
        self.subagents
            .get(id)
            .map(|subagent| subagent.work_scope().clone())
    }

    /// Open a turn under a delegated agent using its independent scope stack.
    fn open_child_turn(&mut self, id: &str, metadata: Value, input: Value) -> Result<(), CliError> {
        let Some(subagent) = self.subagents.get(id) else {
            return Ok(());
        };
        let parent = subagent.scope_handle.clone();
        let stack = subagent.scope_stack.clone();
        let agent_name = scope_agent_name(&parent)
            .or_else(|| explicit_agent_name(&metadata))
            .map(ToOwned::to_owned)
            .or_else(|| (self.agent_kind != AgentKind::Gateway).then(|| parent.name.clone()));
        let mut turn_metadata = merge_metadata(
            self.scope_metadata(metadata),
            json!({ "nemo_relay_scope_role": "turn", "subagent_id": id }),
        );
        if let Some(agent_name) = agent_name {
            turn_metadata["gen_ai.agent.name"] = json!(agent_name);
        } else if let Some(object) = turn_metadata.as_object_mut() {
            object.remove("gen_ai.agent.name");
        }
        let scope = nemo_relay_runtime::api::runtime::with_scope_stack(stack, || {
            push_scope(
                PushScopeParams::builder()
                    .name("codex-turn")
                    .scope_type(ScopeType::Custom)
                    .parent(&parent)
                    .metadata(turn_metadata)
                    .input(input)
                    .build(),
            )
        })?;
        self.subagents
            .get_mut(id)
            .expect("active child opened the turn")
            .child_turn = Some(scope);
        Ok(())
    }

    /// End a child turn and return its ordered subscriber delivery receipt.
    async fn close_child_turn(
        &mut self,
        id: &str,
        output: Value,
        boundary_metadata: Option<Value>,
    ) -> Result<Option<SubscriberDelivery>, CliError> {
        let Some(subagent) = self.subagents.get_mut(id) else {
            return Ok(None);
        };
        let Some(scope) = subagent.child_turn.clone() else {
            return Ok(None);
        };
        let stack = subagent.scope_stack.clone();
        let boundary_metadata = self.trusted_boundary_metadata(boundary_metadata);
        let result = TASK_SCOPE_STACK
            .scope(stack.clone(), async {
                pop_retiring_scope(&scope.uuid, output, boundary_metadata)
            })
            .await;
        let removed = result.is_ok()
            || stack
                .read()
                .map_err(|error| nemo_relay_types::error::FlowError::Internal(error.to_string()))?
                .find(&scope.uuid)
                .is_none();
        if removed {
            self.subagents
                .get_mut(id)
                .expect("active child closed its turn")
                .child_turn = None;
        }
        result.map(Some).map_err(CliError::from)
    }

    /// End only parent-owned model and tool calls.
    fn close_root_calls(&mut self, reason: &str) -> Result<(), CliError> {
        self.close_owned_calls(None, reason)
    }

    /// End only calls owned by the specified delegated agent.
    fn close_child_calls(&mut self, id: &str, reason: &str) -> Result<(), CliError> {
        self.close_owned_calls(Some(id), reason)
    }

    /// Synthesize ends for tracked model and tool calls belonging to one owner.
    fn close_owned_calls(&mut self, owner: Option<&str>, reason: &str) -> Result<(), CliError> {
        let llm_ids: Vec<_> = self
            .llms
            .iter()
            .filter(|(_, handle)| {
                handle
                    .metadata
                    .as_ref()
                    .and_then(|m| m.get("llm_correlation_subagent_id"))
                    .and_then(Value::as_str)
                    == owner
            })
            .map(|(id, _)| id.clone())
            .collect();
        for id in llm_ids {
            let handle = self.llms.remove(&id).expect("collected active call");
            llm_call_end(
                LlmCallEndParams::builder()
                    .handle(&handle)
                    .response(json!({ "status": reason }))
                    .metadata(json!({ "status": reason }))
                    .build(),
            )?;
        }
        let tool_ids: Vec<_> = self
            .tools
            .iter()
            .filter(|(_, tool)| tool.owner_subagent_id.as_deref() == owner)
            .map(|(id, _)| id.clone())
            .collect();
        for id in tool_ids {
            let tool = self.tools.remove(&id).expect("collected active tool");
            tool_call_end(
                ToolCallEndParams::builder()
                    .handle(&tool.handle)
                    .execution_result(json!({ "status": reason }).into())
                    .metadata(incomplete_tool_metadata(reason))
                    .build(),
            )?;
        }
        Ok(())
    }

    fn turn_scope_name(&self) -> String {
        format!("{}-turn", self.agent_kind.as_str())
    }

    fn main_turn_agent_name(&self, event_metadata: &Value) -> Option<String> {
        let owner_name = self
            .task_scope
            .as_ref()
            .or(self.agent_scope.as_ref())
            .and_then(scope_agent_name);
        let explicit_turn_name = explicit_agent_name(event_metadata);
        let configured_name = self.configured_agent_name();
        // An owner named by the session or configuration is authoritative. An explicit turn
        // may override only a harness-derived owner name such as "codex" or "pi".
        if configured_name.is_some()
            || owner_name.is_some_and(|name| name != self.agent_kind.as_str())
        {
            owner_name.or(explicit_turn_name).or(configured_name)
        } else {
            explicit_turn_name.or(owner_name)
        }
        .or_else(|| match self.agent_kind {
            // A subagent hook may open an implicit main turn. Only the session's
            // agent_type identifies the main agent; the hook's type belongs to the child.
            AgentKind::ClaudeCode => self
                .session_metadata
                .get("agent_type")
                .and_then(Value::as_str)
                .filter(|name| !name.trim().is_empty()),
            _ => None,
        })
        .or_else(|| (self.agent_kind != AgentKind::Gateway).then(|| self.agent_kind.as_str()))
        .map(ToOwned::to_owned)
    }

    fn configured_agent_name(&self) -> Option<&str> {
        explicit_agent_name(&self.session_metadata)
            .or_else(|| self.config.metadata.as_ref().and_then(explicit_agent_name))
    }

    fn set_main_agent_scope_name(&self, metadata: &mut Value) {
        let agent_name = self
            .configured_agent_name()
            .or_else(|| (self.agent_kind != AgentKind::Gateway).then(|| self.agent_kind.as_str()));
        if let Some(agent_name) = agent_name {
            metadata["gen_ai.agent.name"] = json!(agent_name);
        } else if let Some(object) = metadata.as_object_mut() {
            object.remove("gen_ai.agent.name");
        }
    }

    fn scope_metadata(&self, event_metadata: Value) -> Value {
        let session_instance_id = self
            .scope_stack
            .read()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .root_uuid()
            .to_string();
        let mut metadata = merge_metadata(
            merge_metadata(
                merge_metadata(
                    self.config.metadata.clone().unwrap_or(Value::Null),
                    self.session_metadata.clone(),
                ),
                event_metadata,
            ),
            json!({
                "session_id": self.session_id,
                "session_instance_id": session_instance_id,
                "agent_kind": self.agent_kind.as_str(),
                "gateway_config_profile": self.config.profile,
                "plugin_config": self.config.plugin_config,
                "gateway_mode": self.config.gateway_mode,
            }),
        );
        if self.agent_kind == AgentKind::ClaudeCode
            && let Some(object) = metadata.as_object_mut()
        {
            object.remove("turn_prompt_observed");
        }
        self.insert_agent_version(&mut metadata);
        metadata
    }

    // Version belongs to the executable Relay launched, not to arbitrary hook/request metadata.
    // A shared gateway or a different harness must not inherit another executable's version.
    fn insert_agent_version(&self, metadata: &mut Value) {
        if let Value::Object(metadata) = metadata {
            metadata.remove("agent_version");
            if let Some(agent) = &self.config.launched_agent
                && agent.kind == self.agent_kind
            {
                metadata.insert("agent_version".into(), json!(agent.version));
            }
        }
    }

    /// Preserve trusted launched-agent identity on scope-end metadata.
    ///
    /// Synthetic closes can include diagnostics without inventing a closing hook.
    fn trusted_boundary_metadata(&self, metadata: Option<Value>) -> Option<Value> {
        metadata.map(|mut metadata| {
            if self.agent_kind == AgentKind::ClaudeCode
                && let Some(object) = metadata.as_object_mut()
            {
                object.remove("turn_prompt_observed");
            }
            self.insert_agent_version(&mut metadata);
            metadata
        })
    }

    // Tool hook payloads do not consistently repeat the harness session id.
    // Mirror the stable managed identity onto each tool event so external
    // consumers can correlate it without reconstructing the parent scope tree.
    fn event_identity_metadata(&self, event_metadata: Value) -> Value {
        let mut metadata = merge_metadata(
            event_metadata,
            json!({
                "session_id": self.session_id,
                "turn_id": self.turn_index.to_string(),
                "harness": self.agent_kind.as_str(),
                "source": "hook",
                "identity_quality": "native",
            }),
        );
        self.insert_agent_version(&mut metadata);
        metadata
    }

    // LLM requests do not consistently repeat hook metadata, so replace reserved identity
    // fields with the resolved session identity on every LLM lifecycle. An explicit provider
    // conversation id takes precedence; the GenAI projection falls back to the stable session
    // id when it is absent.
    fn merge_llm_identity_metadata(
        &self,
        mut metadata: Value,
        conversation_id: Option<&str>,
    ) -> Value {
        if let Value::Object(metadata) = &mut metadata {
            for reserved_key in ["session_id", "agent_kind", "conversation_id"] {
                metadata.remove(reserved_key);
            }
        }
        let mut identity = Map::from_iter([
            ("session_id".to_string(), json!(self.session_id)),
            ("agent_kind".to_string(), json!(self.agent_kind.as_str())),
        ]);
        insert_optional(&mut identity, "conversation_id", conversation_id);
        let mut metadata = merge_metadata(metadata, Value::Object(identity));
        self.insert_agent_version(&mut metadata);
        metadata
    }

    /// Apply root or child completion without closing another worker's turn.
    async fn end_turn(
        &mut self,
        event: SessionEvent,
    ) -> Result<Option<SubscriberDelivery>, CliError> {
        if let Some(id) = self.child_turn_owner(&event) {
            if alignment::aliased_turn_subagent_id(&event).is_some() {
                return self
                    .close_subagent_scope(&id, event.payload, Some(event.metadata))
                    .await;
            }
            self.close_child_calls(&id, "closed_by_turn_end")?;
            return self
                .close_child_turn(
                    &id,
                    event.payload,
                    Some(merge_metadata(
                        event.metadata,
                        json!({ "subagent_id": id, "nemo_relay_scope_role": "turn" }),
                    )),
                )
                .await;
        }
        self.turn_end_reported = true;
        let running: Vec<String> = self.subagents.keys().cloned().collect();
        let ended = self.end_root_turn(event).await;
        self.background_subagents.extend(
            running
                .into_iter()
                .filter(|id| !self.subagents.contains_key(id)),
        );
        ended
    }

    async fn end_root_turn(
        &mut self,
        event: SessionEvent,
    ) -> Result<Option<SubscriberDelivery>, CliError> {
        if !self.root_turn.is_open() {
            let (_, turn_delivery) = self.close_turn_for_reason("closed_by_turn_end").await?;
            if self.agent_kind != AgentKind::Codex || self.task_scope.is_some() {
                self.completion_mark("turn_end_without_start", event.payload, event.metadata)?;
            }
            let task_delivery = if !self.has_subagent_work() {
                self.close_task_scope(json!({ "status": "completed" }))?
            } else {
                None
            };
            return Ok(task_delivery.or(turn_delivery));
        }
        // A failed boundary is authoritative even if an earlier model call succeeded.
        if event.metadata["otel.status_code"] == "ERROR" {
            self.root_turn.discard_model_output();
        }
        let (_, subscriber_delivery) = self
            .close_turn(event.payload, Some(event.metadata), "closed_by_turn_end")
            .await?;
        let task_delivery = if !self.has_subagent_work() {
            self.close_task_scope(json!({ "status": "completed" }))?
        } else {
            None
        };
        Ok(task_delivery.or(subscriber_delivery))
    }

    async fn close_turn_for_reason(
        &mut self,
        reason: &str,
    ) -> Result<(Vec<String>, Option<SubscriberDelivery>), CliError> {
        let metadata = (self.agent_kind == AgentKind::ClaudeCode)
            .then(|| json!({ "turn_close_reason": reason }));
        self.close_turn(json!({ "status": reason }), metadata, reason)
            .await
    }

    /// Close the parent turn, retaining live Codex children only at normal turn boundaries.
    async fn close_turn(
        &mut self,
        output: Value,
        boundary_metadata: Option<Value>,
        reason: &str,
    ) -> Result<(Vec<String>, Option<SubscriberDelivery>), CliError> {
        // Active spans are closed before the turn check, not after it.
        //
        // A tool span does not always live under a turn. `ensure_tool_scope_started` parents
        // one to the *session* scope for a host with explicit turn boundaries when no turn is
        // open, which is exactly what pi's inline shell does between turns -- so returning
        // early here closed the session over a span that never ended, and the trace was
        // malformed rather than merely incomplete. Reachable without a signal: the extension
        // posts `user_bash_end` through a fire-and-forget path that swallows failures, so one
        // dropped post plus `/quit` was enough.
        //
        // All three closers drain empty collections, so running them with no turn open costs
        // nothing when there is nothing to close.
        let retain_children = self.agent_kind == AgentKind::Codex
            && matches!(reason, "closed_by_turn_end" | "superseded_by_next_turn");
        if retain_children {
            self.close_root_calls(reason)?;
        } else {
            self.close_active_llms(reason).await?;
            self.close_active_tools(reason).await?;
        }
        let (closed_subagents, child_delivery) = if retain_children {
            let (closed, delivery) = self
                .close_stale_subagents(session_now(), AGENT_IDLE_TIMEOUT)
                .await?;
            if self.has_subagent_work() {
                self.task_awaiting_synthesis = true;
            }
            (closed, delivery)
        } else {
            (self.close_active_subagents(reason).await?, None)
        };
        if !self.root_turn.is_open() {
            self.clear_correlation_state();
            return Ok((closed_subagents, child_delivery));
        }
        self.clear_correlation_state();
        let subscriber_delivery = self.close_turn_scope(output, boundary_metadata)?;
        Ok((closed_subagents, subscriber_delivery))
    }

    // Closes the session in a fail-safe order: active turn first, then the root agent scope when
    // the harness has one. Duplicate terminal hooks must not reopen scopes.
    async fn end_agent(
        &mut self,
        event: SessionEvent,
    ) -> Result<Option<SubscriberDelivery>, CliError> {
        self.background_subagents.clear();
        if !self.session_started && self.agent_scope.is_none() && !self.root_turn.is_open() {
            self.completion_mark("agent_end_without_start", event.payload, event.metadata)?;
            return Ok(None);
        }
        let (_, turn_delivery) = self.close_turn_for_reason("closed_by_agent_end").await?;
        self.clear_correlation_state();
        let task_delivery = self.close_task_scope(event.payload.clone())?;
        let agent_delivery = self.close_agent_scope(event.payload, Some(event.metadata))?;
        self.session_started = false;
        self.pending_start_mark = false;
        // Agent end is queued after turn end on the serial dispatcher. Waiting for the later
        // receipt therefore covers both terminal events without a process-wide flush.
        Ok(agent_delivery.or(task_delivery).or(turn_delivery))
    }

    // Closes what the idle sweeper found, which is normally the open turn.
    //
    // A session no harness lifecycle event ever announced has no turn to close: for a harness
    // with an explicit turn start, a mark opens only the agent scope, so closing the turn alone
    // would leave that scope -- and the session holding it -- resident until process shutdown.
    // Sessions the harness *did* announce are left alone, because sitting at an idle prompt
    // between turns is normal and closing the session there would split one run into two traces.
    async fn close_idle_scopes_for_reason(
        &mut self,
        reason: &str,
    ) -> Result<(Vec<String>, Option<SubscriberDelivery>), CliError> {
        let (closed_subagents, turn_delivery) = self.close_turn_for_reason(reason).await?;
        let task_delivery = self.close_task_scope(json!({ "status": reason }))?;
        let turn_delivery = task_delivery.or(turn_delivery);
        if !self.holds_only_an_unannounced_agent_scope() {
            return Ok((closed_subagents, turn_delivery));
        }
        let agent_delivery = self.close_agent_scope(json!({ "status": reason }), None)?;
        Ok((closed_subagents, agent_delivery.or(turn_delivery)))
    }

    // Whether this session's only content is an agent scope no harness lifecycle event asked for.
    //
    // `turn_index` stays at zero until the first turn opens, so a session that did real work
    // keeps its agent scope even when its session-start hook was lost -- without that guard, a
    // later `turn_start` would open a second agent scope on the same stack and split the trace.
    fn holds_only_an_unannounced_agent_scope(&self) -> bool {
        !self.session_started
            && self.turn_index == 0
            && self.agent_scope.is_some()
            && !self.root_turn.is_open()
            && !self.has_subagent_work()
            && self.subagent_stack.is_empty()
            && self.llms.is_empty()
            && self.tools.is_empty()
            && self.active_gateway_calls == 0
    }

    /// Close remaining calls, child scopes, and ancestors in dependency order at gateway shutdown.
    async fn close_for_shutdown(&mut self, reason: &str) -> Result<(), CliError> {
        let stack = self.scope_stack.clone();
        let payload = json!({ "status": reason });
        TASK_SCOPE_STACK
            .scope(stack, async move {
                if self.agent_scope.is_none()
                    && self.task_scope.is_none()
                    && !self.root_turn.is_open()
                {
                    return Ok(());
                }
                let _ = self.close_turn_for_reason(reason).await?;
                self.clear_correlation_state();
                let _ = self.close_task_scope(payload.clone())?;
                let _ = self.close_agent_scope(payload, None)?;
                self.session_started = false;
                Ok(())
            })
            .await
    }

    // Ends all active hook-observed LLM calls before closing their containing scopes.
    async fn close_active_llms(&mut self, reason: &str) -> Result<(), CliError> {
        let active_llms: Vec<_> = self.llms.drain().map(|(_, handle)| handle).collect();
        for handle in active_llms {
            llm_call_end(
                LlmCallEndParams::builder()
                    .handle(&handle)
                    .response(json!({ "status": reason }))
                    .metadata(json!({ "status": reason }))
                    .build(),
            )?;
        }
        Ok(())
    }

    // Ends all active tool calls with a synthetic close result before ending their containing scopes.
    // Draining first avoids holding mutable map state while the runtime emits lifecycle events.
    async fn close_active_tools(&mut self, reason: &str) -> Result<(), CliError> {
        let mut active_tools: Vec<_> = self
            .tools
            .drain()
            .map(|(_, active)| active.handle)
            .collect();
        if self.agent_kind == AgentKind::Pi {
            // Runtime tool UUIDs use now_v7, ordered by creation within the process.
            // Unwind interrupted nested calls before their parents.
            active_tools.sort_unstable_by_key(|handle| std::cmp::Reverse(handle.uuid));
        }
        for handle in active_tools {
            tool_call_end(
                ToolCallEndParams::builder()
                    .handle(&handle)
                    .execution_result(json!({ "status": reason }).into())
                    .metadata(incomplete_tool_metadata(reason))
                    .build(),
            )?;
        }
        Ok(())
    }

    // Pops active subagent scopes in reverse start order. Each subagent owns an independent runtime
    // stack so parallel harness workers can still close cleanly when their completion hooks arrive
    // out of order. Applies to Claude Code Agent workers and Codex child threads today.
    async fn close_active_subagents(&mut self, reason: &str) -> Result<Vec<String>, CliError> {
        let mut closed = Vec::new();
        while let Some(subagent_id) = self.subagent_stack.last().cloned() {
            // Subagent ends precede the turn end on the serial dispatcher, so the turn receipt
            // returned by `close_turn` also covers these deliveries.
            let _ = self
                .close_subagent_scope(&subagent_id, json!({ "status": reason }), None)
                .await?;
            self.subagent_stack.retain(|id| id != &subagent_id);
            closed.push(subagent_id);
        }
        self.subagents.clear();
        Ok(closed)
    }

    // Clears parent-turn correlation while preserving hints owned by live delegated agents.
    fn clear_correlation_state(&mut self) {
        self.correlation.clear_root_turn(&self.subagents);
    }

    // Ends the root agent scope when present. Duplicate agent-end hooks can reach this path after the
    // scope is already gone, so absence is treated as a no-op.
    // Takes the closing hook's metadata for the same reason `close_turn_scope` does: a scope end
    // otherwise repeats the metadata its scope was *opened* with, so pi's session end named
    // `session_start` as the hook that produced it and bucketing ATOF by `hook_event_name` never
    // yielded a session end. Synthetic closes pass `None` and keep the opening identity, because
    // no hook stands behind them.
    fn close_agent_scope(
        &mut self,
        payload: Value,
        boundary_metadata: Option<Value>,
    ) -> Result<Option<SubscriberDelivery>, CliError> {
        let Some(scope) = self.agent_scope.take() else {
            return Ok(None);
        };
        let boundary_metadata = self.trusted_boundary_metadata(boundary_metadata);
        let subscriber_delivery = pop_scope_with_subscriber_delivery(
            PopScopeParams::builder()
                .handle_uuid(&scope.uuid)
                .output(payload)
                .metadata_opt(boundary_metadata)
                .build(),
        )?;
        Ok(Some(subscriber_delivery))
    }

    fn close_turn_scope(
        &mut self,
        output: Value,
        boundary_metadata: Option<Value>,
    ) -> Result<Option<SubscriberDelivery>, CliError> {
        let boundary_metadata = self.trusted_boundary_metadata(boundary_metadata);
        self.root_turn.close(
            output,
            boundary_metadata,
            self.agent_kind == AgentKind::ClaudeCode,
        )
    }

    /// Return the nearest open parent turn, task, or session scope for root-owned work.
    fn root_work_scope(&self) -> Option<ScopeHandle> {
        self.root_turn
            .handle()
            .cloned()
            .or_else(|| self.task_scope.clone())
            .or_else(|| self.agent_scope.clone())
    }

    // Starts an Agent subagent scope under the Codex task or the active Custom turn scope. Duplicate subagent starts
    // are ignored so integrations that retry or emit both "start" and "created" style hooks do
    // not double-nest.
    //
    // Subagents get their own runtime stack seeded with the work parent. That keeps Phoenix
    // parentage sibling-shaped within a turn while still allowing parallel workers to end out of
    // order.
    async fn start_subagent(&mut self, event: SubagentEvent) -> Result<(), CliError> {
        if self.retiring_subagents.contains_key(&event.subagent_id) {
            self.close_subagent_scope(&event.subagent_id, json!({ "status": "replaced" }), None)
                .await?;
        }
        if self.task_scope.is_none() {
            if self.turn_end_reported {
                self.recall_background_subagent(&event.subagent_id);
                return Ok(());
            }
            self.ensure_turn_started(Value::Null)?;
        }
        if self.subagents.contains_key(&event.subagent_id) {
            return Ok(());
        }
        let parent_scope = self
            .task_scope
            .clone()
            .or_else(|| self.root_turn.handle().cloned())
            .expect("ensure_turn_started should initialize the work scope");
        let agent_scope = self.agent_scope.clone();
        let subagent_id = event.subagent_id;
        let subagent_name = format!("subagent:{subagent_id}");
        let mut metadata = merge_metadata(
            event.metadata,
            json!({
                "nemo_relay_scope_role": "subagent",
                "session_id": self.session_id,
            }),
        );
        if self.agent_kind == AgentKind::ClaudeCode
            && let Some(object) = metadata.as_object_mut()
        {
            object.remove("turn_prompt_observed");
        }
        let subagent_stack = session_scope_stack(self.launcher_trace_parent.as_ref());
        let scope = TASK_SCOPE_STACK
            .scope(subagent_stack.clone(), async {
                if let Some(agent_scope) = agent_scope {
                    task_scope_push(agent_scope);
                }
                task_scope_push(parent_scope.clone());
                push_scope(
                    PushScopeParams::builder()
                        .name(subagent_name.as_str())
                        .scope_type(ScopeType::Agent)
                        .parent(&parent_scope)
                        .metadata(metadata)
                        .input(event.payload)
                        .build(),
                )
                .map_err(CliError::from)
            })
            .await?;
        self.completed_subagents.remove(&subagent_id);
        self.background_subagents.remove(&subagent_id);
        self.subagent_stack.push(subagent_id.clone());
        self.subagents.insert(
            subagent_id,
            ActiveSubagent {
                scope_handle: scope,
                scope_stack: subagent_stack,
                last_activity: session_now(),
                child_turn: None,
            },
        );
        Ok(())
    }

    // Ends a subagent by id. Unknown endings usually become mark events. Claude
    // Code can also report late orphan stops after a turn has closed; those are logged and ignored
    // when there is no active turn so they cannot create lifecycle-only traces.
    async fn end_subagent(
        &mut self,
        event: SubagentEvent,
    ) -> Result<Option<SubscriberDelivery>, CliError> {
        if !self.subagents.contains_key(&event.subagent_id)
            && !self.retiring_subagents.contains_key(&event.subagent_id)
        {
            // Claude emits SubagentStop for internal agents such as prompt
            // suggestions, but SubagentStart covers Agent-tool subagents.
            // Matching the session type suggests internal work, but cannot
            // prove it when a genuine SubagentStart was missed.
            let session_agent_type = self
                .session_metadata
                .get("agent_type")
                .and_then(Value::as_str)
                .unwrap_or("");
            let internal_claude_stop = self.agent_kind == AgentKind::ClaudeCode
                && event.event_name == "SubagentStop"
                && event
                    .payload
                    .get("agent_type")
                    .and_then(Value::as_str)
                    .is_some_and(|agent_type| agent_type == session_agent_type);
            if internal_claude_stop {
                log::warn!(
                    target: "nemo_relay.session",
                    event = "claude_agent_stop_unclassified",
                    session_id = event.session_id.as_str(),
                    subagent_id = event.subagent_id.as_str();
                    "Claude agent stop matched the session type but had no observed start"
                );
                self.completion_mark(
                    "claude_agent_stop_unclassified",
                    event.payload,
                    merge_metadata(
                        event.metadata,
                        json!({
                            "subagent_id": event.subagent_id,
                            "agent_type_matches_session": true
                        }),
                    ),
                )?;
                return Ok(None);
            }
            log::warn!(
                target: "nemo_relay.session",
                event = "session_correlation_failed",
                session_id = event.session_id.as_str(),
                subagent_id = event.subagent_id.as_str(),
                lifecycle_event = event.event_name.as_str();
                "Subagent lifecycle event had no matching start"
            );
            self.completion_mark(
                "subagent_end_without_start",
                event.payload,
                merge_metadata(event.metadata, json!({ "subagent_id": event.subagent_id })),
            )?;
            return Ok(None);
        };
        self.close_subagent_scope(&event.subagent_id, event.payload, Some(event.metadata))
            .await
    }

    // Closes one subagent using that subagent's own scope stack. This is shared by explicit end
    // hooks, provider-specific tool-completion signals, and agent shutdown so all paths clean up
    // ownership hints the same way. Applies to Claude Code Agent-tool completion today.
    async fn close_subagent_scope(
        &mut self,
        subagent_id: &str,
        output: Value,
        boundary_metadata: Option<Value>,
    ) -> Result<Option<SubscriberDelivery>, CliError> {
        self.close_child_calls(subagent_id, "closed_by_subagent_end")?;
        let boundary_metadata = self.trusted_boundary_metadata(boundary_metadata);
        if let Some(subagent) = self.subagents.remove(subagent_id) {
            self.retiring_subagents.insert(
                subagent_id.to_string(),
                RetiringSubagent {
                    scope: RetiringScope::new(subagent.scope_handle),
                    scope_stack: subagent.scope_stack,
                    child_turn: subagent.child_turn.map(RetiringScope::new),
                    output,
                    boundary_metadata,
                    reason: SubagentRetirementReason::Completion,
                },
            );
        } else if let Some(retiring) = self.retiring_subagents.get_mut(subagent_id)
            && boundary_metadata.is_some()
        {
            retiring.output = output;
            retiring.boundary_metadata = boundary_metadata;
        }
        let Some(retiring) = self.retiring_subagents.get_mut(subagent_id) else {
            return Ok(None);
        };
        let stack = retiring.scope_stack.clone();
        let (mut subscriber_delivery, mut first_error) = TASK_SCOPE_STACK
            .scope(stack.clone(), async {
                let mut delivery = None;
                let mut first_error = None;
                if let Some(child_turn) = &mut retiring.child_turn {
                    match child_turn.close(
                        &stack,
                        retiring.output.clone(),
                        retiring.boundary_metadata.clone(),
                    ) {
                        Ok(receipt) => delivery = receipt,
                        Err(error) if child_turn.stack_removed => {
                            first_error = Some(error);
                        }
                        Err(error) => return Err(error),
                    }
                    retiring.child_turn = None;
                }
                match retiring.scope.close(
                    &stack,
                    retiring.output.clone(),
                    retiring.boundary_metadata.clone(),
                ) {
                    Ok(receipt) => delivery = receipt.or(delivery),
                    Err(error) if retiring.scope.stack_removed => {
                        first_error.get_or_insert(error);
                    }
                    Err(error) => return Err(first_error.unwrap_or(error)),
                }
                Ok::<_, CliError>((delivery, first_error))
            })
            .await?;
        self.retiring_subagents.remove(subagent_id);
        self.subagent_stack.retain(|id| id != subagent_id);
        self.completed_subagents.insert(subagent_id.to_string());
        self.correlation.remove_subagent(subagent_id);
        if self.agent_kind == AgentKind::Codex
            && !self.has_subagent_work()
            && !self.root_turn.is_open()
            && !self.task_awaiting_synthesis
        {
            match self.close_task_scope(json!({ "status": "completed" })) {
                Ok(receipt) => subscriber_delivery = receipt.or(subscriber_delivery),
                Err(error) => {
                    first_error.get_or_insert(error);
                }
            }
        }
        if let Some(error) = first_error {
            if let Some(receipt) = subscriber_delivery {
                let _ = receipt.wait().await;
            }
            return Err(error);
        }
        Ok(subscriber_delivery)
    }

    // Stores an LLM correlation hint from hook activity after pruning expired hints. Hints do not
    // emit runtime events themselves; they are consumed by the next matching gateway LLM call.
    fn add_llm_hint(&mut self, event: LlmHintEvent) -> Result<(), CliError> {
        if !event
            .subagent_id
            .as_ref()
            .or(event.agent_id.as_ref())
            .is_some_and(|id| self.subagents.contains_key(id))
        {
            self.ensure_turn_started(event.metadata.clone())?;
        }
        self.cleanup_correlation_state();
        let owner_subagent_id = event.subagent_id.clone().or_else(|| event.agent_id.clone());
        self.add_tool_hints_from_llm_response(&event.payload, owner_subagent_id);
        self.correlation.pending_llm_hints.push(PendingLlmHint {
            hint: event,
            inserted_at: session_now(),
        });
        Ok(())
    }

    // Pi reports the calling tool explicitly for ctx.executeTool(), including concurrent
    // codemode calls. Resolve only active handles in this session, never an ID prefix.
    fn pi_parent_tool_scope(&self, metadata: &Value) -> Option<ScopeHandle> {
        if self.agent_kind != AgentKind::Pi {
            return None;
        }
        let id = metadata.get("parent_tool_call_id")?.as_str()?;
        let tool = self.tools.get(id)?;
        Some(
            ScopeHandle::builder()
                .uuid(tool.uuid)
                .started_at(tool.started_at)
                .scope_type(ScopeType::Tool)
                .name(tool.name.as_str())
                .parent_uuid_opt(tool.parent_uuid)
                .build(),
        )
    }

    async fn gate_tool(
        agent_kind: AgentKind,
        tool_name: &str,
        tool_call_id: &str,
        arguments: Value,
    ) -> Result<(Value, Option<ToolArgumentTransform>), CliError> {
        tool_conditional_execution(tool_name, &arguments).await?;

        // Guardrails decide whether the call runs; request intercepts decide what it runs with.
        // Only worth running for a harness that can actually execute the rewrite -- see
        // `AgentKind::applies_tool_argument_transforms`. The transformed arguments become the
        // span's arguments too, so the trace records what will execute rather than what was
        // proposed.
        //
        // The verdict above is on the arguments the harness proposed, and the chain is
        // deliberately not re-run on the rewrite. That is the order a managed `tool_call_execute`
        // uses, so a hook-driven tool call is gated exactly as an in-process one is. An intercept
        // is policy, not something policy has to defend against -- re-deciding here would fork
        // the middleware contract for one harness, and would evaluate every conditional guardrail
        // twice, emitting two guardrail scope pairs and billing an LLM-judge guardrail twice for
        // one call.
        if !agent_kind.applies_tool_argument_transforms() {
            return Ok((arguments, None));
        }
        let transformed = tool_request_intercepts(tool_name, arguments.clone()).await?;
        let rewrite = (transformed != arguments).then(|| ToolArgumentTransform {
            tool_call_id: tool_call_id.to_owned(),
            arguments: transformed.clone(),
        });
        Ok((transformed, rewrite))
    }

    // Starts a tool call under its calling tool, explicit subagent, or current turn
    // scope. Duplicate tool IDs are ignored so repeated pre-tool hooks do not create parallel
    // handles for one agent tool invocation.
    async fn start_tool(&mut self, event: ToolEvent) -> Result<(), CliError> {
        if self
            .recovered_tool_completions
            .contains(&completion::recovered_tool_key(
                &self.session_id,
                &event.tool_call_id,
            ))
        {
            return Ok(());
        }
        if self.tools.contains_key(&event.tool_call_id) {
            return Ok(());
        }
        let mut owner = self.resolve_tool_owner(&event);
        if owner.decision.owner.subagent_id().is_none() {
            self.ensure_tool_scope_started(event.metadata.clone())?;
            owner.parent = self.root_work_scope();
        }
        self.touch_subagent_activity(owner.decision.owner.subagent_id());
        let arguments = if event.arguments.is_null() {
            owner
                .hint
                .as_ref()
                .map(|hint| hint.arguments.clone())
                .unwrap_or(event.arguments)
        } else {
            event.arguments
        };
        let (arguments, rewrite) = Self::gate_tool(
            self.agent_kind,
            &event.tool_name,
            &event.tool_call_id,
            arguments,
        )
        .await?;

        let parent_tool = self.pi_parent_tool_scope(&event.metadata);
        let active_tool_arguments = arguments.clone();
        let active_tool_name = event.tool_name.clone();
        let active_tool_owner_subagent_id =
            owner.decision.owner.subagent_id().map(ToOwned::to_owned);
        let mut metadata = tool_correlation_metadata(
            self.event_identity_metadata(event.metadata),
            owner.decision.evidence.status(),
            owner.source(),
            owner.decision.owner.subagent_id(),
            owner.hint.as_ref(),
        );
        self.apply_tool_execution_metadata(
            &mut metadata,
            owner.decision.owner.subagent_id(),
            owner.parent.as_ref(),
        );
        let handle = tool_call(
            ToolCallParams::builder()
                .name(event.tool_name.as_str())
                .args(arguments)
                .parent_opt(parent_tool.as_ref().or(owner.parent.as_ref()))
                .metadata(metadata)
                .tool_call_id(event.tool_call_id.clone())
                .build(),
        )?;
        self.tools.insert(
            event.tool_call_id,
            ActiveTool {
                handle,
                name: active_tool_name,
                arguments: active_tool_arguments,
                owner_subagent_id: active_tool_owner_subagent_id,
            },
        );
        // Published only once the start cannot fail. The field lives on the session until a hook
        // response drains it, so a rewrite recorded before a failing start would ride out on the
        // *next* response instead -- where the extension's `tool_call_id` echo reads it as
        // another call's rewrite and refuses that call.
        //
        // The failing branch has no test of its own, deliberately: `tool_call` is fallible only
        // through process-global state, so inducing it would corrupt every other test in this
        // binary. What is pinned instead is the invariant on the success side -- a rewrite reaches
        // exactly one hook response, never the next one.
        self.tool_argument_transform = rewrite;
        Ok(())
    }

    // Apply execution defaults equally to pre-hook and synthesized post-only starts.
    fn apply_tool_execution_metadata(
        &self,
        metadata: &mut Value,
        subagent_id: Option<&str>,
        parent: Option<&ScopeHandle>,
    ) {
        let Some(metadata) = metadata.as_object_mut() else {
            return;
        };
        // Execution classification is a harness capability, not an inference
        // from tool arguments or names. Explicit instrumentation takes precedence.
        if let Some(tool_type) = self.agent_kind.tool_execution_type() {
            set_tool_metadata_default(metadata, "gen_ai.tool.type", "tool_type", tool_type);
        }
        // Identity is independent of classification. Gateway alone does not
        // identify an executing agent, but a known subagent still does.
        let agent_name = parent
            .and_then(scope_agent_name)
            .map(ToOwned::to_owned)
            .or_else(|| subagent_id.map(|id| format!("subagent:{id}")))
            .or_else(|| {
                (self.agent_kind != AgentKind::Gateway)
                    .then(|| self.agent_kind.as_str().to_string())
            });
        if let Some(agent_name) = agent_name {
            set_tool_metadata_default(metadata, "gen_ai.agent.name", "agent_name", &agent_name);
        }
    }

    // A post-only observation is a mark: no invented execution start or duration.
    async fn end_tool(&mut self, event: ToolEvent) -> Result<Option<SubscriberDelivery>, CliError> {
        // A late end hook must not close another call with the same name and arguments.
        if self
            .recovered_tool_completions
            .contains(&completion::recovered_tool_key(
                &self.session_id,
                &event.tool_call_id,
            ))
        {
            return Ok(None);
        }
        let completed_agent_subagent_id = alignment::completed_subagent_from_tool(&event);
        let Some(handle) = self.remove_tool_handle_for_event(&event) else {
            let mut metadata = self.event_identity_metadata(event.metadata.clone());
            self.apply_tool_execution_metadata(&mut metadata, event.subagent_id.as_deref(), None);
            let metadata = tool_end_metadata(metadata, event.status.as_deref());
            self.completion_mark(
                "tool_end_without_start",
                json!({
                    "tool_name": event.tool_name, "tool_call_id": event.tool_call_id,
                    "subagent_id": event.subagent_id, "arguments": event.arguments,
                    "result": event.result, "status": event.status,
                }),
                metadata,
            )?;
            return match completed_agent_subagent_id {
                Some(id) if self.subagents.contains_key(&id) => {
                    self.close_subagent_scope(&id, event.payload, Some(event.metadata))
                        .await
                }
                _ => Ok(None),
            };
        };
        let metadata = self.event_identity_metadata(event.metadata.clone());
        tool_call_end(
            ToolCallEndParams::builder()
                .handle(&handle)
                .execution_result(event.result.clone().into())
                .metadata(tool_end_metadata(metadata, event.status.as_deref()))
                .build(),
        )?;
        match completed_agent_subagent_id {
            Some(id) => {
                self.close_subagent_scope(&id, event.result, Some(event.metadata))
                    .await
            }
            None => Ok(None),
        }
    }

    fn completion_mark(&self, name: &str, data: Value, metadata: Value) -> Result<(), CliError> {
        let parent_tool = self.pi_parent_tool_scope(&metadata);
        let metadata = merge_metadata(
            self.scope_metadata(metadata),
            json!({ "start_observed": false }),
        );
        emit_mark_event(
            EmitMarkEventParams::builder()
                .name(name)
                .parent_opt(parent_tool.as_ref())
                .data(data)
                .metadata(metadata)
                .build(),
        )?;
        Ok(())
    }

    // Pre/post tool hooks can disagree on call IDs: pre hooks may omit the provider id while post
    // hooks carry the final chat-completions tool id. When the ID misses but exactly
    // one active tool owned by the same subagent/root scope has the same name and arguments, close
    // that start instead of synthesizing a second zero-duration span.
    fn remove_tool_handle_for_event(&mut self, event: &ToolEvent) -> Option<ToolHandle> {
        if let Some(active) = self.tools.remove(&event.tool_call_id) {
            self.touch_subagent_activity(active.owner_subagent_id.as_deref());
            return Some(active.handle);
        }
        let owner_subagent_id = self.tool_event_owner_subagent_id(event);
        let key = self.matching_active_tool_key(event, owner_subagent_id.as_deref())?;
        let active = self.tools.remove(&key)?;
        self.touch_subagent_activity(active.owner_subagent_id.as_deref());
        Some(active.handle)
    }

    fn matching_active_tool_key(
        &self,
        event: &ToolEvent,
        owner_subagent_id: Option<&str>,
    ) -> Option<String> {
        if event.arguments.is_null() {
            return None;
        }
        let matches = self
            .tools
            .iter()
            .filter_map(|(key, active)| {
                (owner_subagent_id
                    .is_none_or(|owner| active.owner_subagent_id.as_deref() == Some(owner))
                    && active.name == event.tool_name
                    && active.arguments == event.arguments)
                    .then_some(key.clone())
            })
            .collect::<Vec<_>>();
        (matches.len() == 1).then(|| matches[0].clone())
    }

    fn tool_event_owner_subagent_id(&self, event: &ToolEvent) -> Option<String> {
        if let Some(subagent_id) = &event.subagent_id
            && self.subagents.contains_key(subagent_id)
        {
            return Some(subagent_id.clone());
        }
        self.matching_tool_hint_index(event)
            .and_then(|index| {
                self.correlation.pending_tool_hints[index]
                    .hint
                    .subagent_id
                    .clone()
            })
            .filter(|subagent_id| self.subagents.contains_key(subagent_id))
    }

    /// Hand over any rewrite produced while applying this batch, clearing it.
    ///
    /// Taken rather than read so a later hook on the same session cannot re-apply a stale
    /// transform to a different tool call.
    fn take_tool_argument_transform(&mut self) -> Option<ToolArgumentTransform> {
        self.tool_argument_transform.take()
    }

    // Most Claude/Codex marks lazily open a turn when none is active. Claude notifications do
    // not establish turn boundaries and can remain orphan marks. Pi reports turn starts
    // explicitly, so marks between its turns must not open one either. Explicit child ownership
    // remains independent of these root-turn rules.
    fn mark(&mut self, name: &str, event_payload: SessionEvent) -> Result<(), CliError> {
        let claude_notification =
            self.agent_kind == AgentKind::ClaudeCode && name == "notification";
        let child_parent = self
            .child_turn_owner(&event_payload)
            .filter(|id| self.subagents.contains_key(id))
            .and_then(|id| self.child_work_scope(&id));
        if child_parent.is_none() && !claude_notification {
            if self.agent_kind.has_explicit_turn_start() {
                self.ensure_agent_started(event_payload.metadata.clone())?;
            } else {
                self.ensure_turn_started(event_payload.metadata.clone())?;
            }
        }
        let metadata = self.scope_metadata(event_payload.metadata);
        emit_mark_event(
            EmitMarkEventParams::builder()
                .name(name)
                .parent_opt(child_parent.as_ref())
                .data(event_payload.payload)
                .metadata(metadata)
                .build(),
        )?;
        Ok(())
    }

    // Prunes expired LLM and tool hints. The TTLs prevent old hook activity from
    // incorrectly capturing later gateway calls when agents reuse a process or session id.
    fn cleanup_correlation_state(&mut self) {
        self.correlation.cleanup(session_now());
    }

    // Resolves the parent scope for a gateway LLM call. The precedence is explicit subagent header,
    // single pending hint, uniquely matched hint, request affinity, sole active subagent, then agent
    // fallback; ambiguous hints intentionally fall back to the agent and are reported in metadata.
    fn resolve_llm_owner(&mut self, start: &LlmGatewayStart) -> LlmOwnerResolution {
        self.cleanup_correlation_state();

        if let Some(resolution) = self.explicit_llm_owner(start) {
            return resolution;
        }
        if alignment::gateway_has_root_identity(
            self.agent_kind,
            &start.provider,
            &start.request,
            &self.session_id,
        ) {
            return LlmOwnerResolution {
                parent: self.root_work_scope(),
                decision: OwnershipDecision::new(None, OwnershipEvidence::RootRequestPayload),
                hint: None,
                metadata: Value::Null,
            };
        }
        if let Some(resolution) = self.single_hint_owner() {
            return resolution;
        }
        if let Some(resolution) = self.matched_hint_owner(start) {
            return resolution;
        }
        if let Some(resolution) = self.request_affinity_owner(start) {
            return resolution;
        }
        if let Some(resolution) = self.sole_subagent_owner() {
            return resolution;
        }

        self.fallback_llm_owner()
    }

    // Uses an explicit gateway subagent id when it names an active or finished subagent. Unknown
    // ids do not produce an explicit result because the caller should still have a chance to use
    // hint-based or fallback ownership.
    fn explicit_llm_owner(&self, start: &LlmGatewayStart) -> Option<LlmOwnerResolution> {
        let subagent_id = start.subagent_id.as_ref()?;
        if let Some(scope) = self.child_work_scope(subagent_id) {
            return Some(LlmOwnerResolution {
                parent: Some(scope),
                decision: OwnershipDecision::new(
                    Some(subagent_id.clone()),
                    OwnershipEvidence::GatewayHeader,
                ),
                hint: None,
                metadata: self.subagent_llm_metadata(subagent_id),
            });
        }
        self.finished_llm_owner(subagent_id)
    }

    fn finished_llm_owner(&self, subagent_id: &str) -> Option<LlmOwnerResolution> {
        self.completed_subagents
            .contains(subagent_id)
            .then(|| LlmOwnerResolution {
                parent: self.root_work_scope(),
                decision: OwnershipDecision::finished(
                    subagent_id.to_owned(),
                    OwnershipEvidence::GatewayHeader,
                ),
                hint: None,
                metadata: Value::Null,
            })
    }

    // Consumes a sole pending hint without scoring. A single hint is unambiguous even when it only
    // contains model or event context, and retaining it would incorrectly affect later LLM calls.
    fn single_hint_owner(&mut self) -> Option<LlmOwnerResolution> {
        if self.correlation.pending_llm_hints.len() == 1 {
            let hint = self.correlation.pending_llm_hints.remove(0).hint;
            return Some(self.resolution_from_hint(hint, HintSelection::Single));
        }
        None
    }

    // Consumes the unique best-scoring hint for this gateway request. Tied scores are treated as
    // ambiguous by `matching_hint_index` so this helper only returns defensible correlations.
    fn matched_hint_owner(&mut self, start: &LlmGatewayStart) -> Option<LlmOwnerResolution> {
        if let Some(index) = self.matching_hint_index(start) {
            let hint = self.correlation.pending_llm_hints.remove(index).hint;
            return Some(self.resolution_from_hint(hint, HintSelection::Matched));
        }
        None
    }

    // Reuses a learned request affinity before falling back to the sole active subagent.
    // The key is derived from provider request payloads, not a harness-specific field, so it can
    // pair unhinted Anthropic Messages, OpenAI Chat Completions, and OpenAI Responses calls with
    // the subagent that first owned the same coding task.
    fn request_affinity_owner(&mut self, start: &LlmGatewayStart) -> Option<LlmOwnerResolution> {
        let key = alignment::request_affinity_key(&start.provider, &start.request)?;
        let subagent_id = self
            .correlation
            .llm_request_affinity
            .get(&key)
            .cloned()
            .flatten()?;
        let parent = match self.child_work_scope(&subagent_id) {
            Some(parent) => parent,
            None => {
                self.correlation.llm_request_affinity.remove(&key);
                return None;
            }
        };
        Some(LlmOwnerResolution {
            parent: Some(parent),
            decision: OwnershipDecision::new(
                Some(subagent_id.clone()),
                OwnershipEvidence::RequestAffinity,
            ),
            hint: None,
            metadata: self.subagent_llm_metadata(&subagent_id),
        })
    }

    // Assigns an unhinted gateway call to the only active subagent. Multiple active subagents are
    // deliberately not guessed here; those cases fall back to the turn scope with ambiguity
    // metadata.
    fn sole_subagent_owner(&self) -> Option<LlmOwnerResolution> {
        if self.subagents.len() == 1
            && let Some((subagent_id, subagent)) = self.subagents.iter().next()
        {
            return Some(LlmOwnerResolution {
                parent: Some(subagent.work_scope().clone()),
                decision: OwnershipDecision::new(
                    Some(subagent_id.clone()),
                    OwnershipEvidence::SoleActiveSubagent,
                ),
                hint: None,
                metadata: self.subagent_llm_metadata(subagent_id),
            });
        }
        None
    }

    // Final fallback for gateway calls that cannot be correlated to a subagent. Pending hints are
    // left intact in ambiguous cases so later calls with stronger identifiers can still match them.
    fn fallback_llm_owner(&self) -> LlmOwnerResolution {
        LlmOwnerResolution {
            parent: self.root_work_scope(),
            decision: OwnershipDecision::new(
                None,
                if self.correlation.pending_llm_hints.is_empty() && self.subagents.len() < 2 {
                    OwnershipEvidence::AgentFallback
                } else {
                    OwnershipEvidence::AmbiguousFallback
                },
            ),
            hint: None,
            metadata: Value::Null,
        }
    }

    // Side requests must not consume conversation hints.
    fn internal_llm_owner(&self, start: &LlmGatewayStart) -> LlmOwnerResolution {
        if let Some(id) = start.subagent_id.as_deref() {
            if let Some(parent) = self.child_work_scope(id) {
                return LlmOwnerResolution {
                    parent: Some(parent),
                    decision: OwnershipDecision::new(
                        Some(id.to_string()),
                        OwnershipEvidence::GatewayHeader,
                    ),
                    hint: None,
                    metadata: self.subagent_llm_metadata(id),
                };
            }
            if let Some(resolution) = self.finished_llm_owner(id) {
                return resolution;
            }
        }
        LlmOwnerResolution {
            parent: self.root_work_scope(),
            decision: OwnershipDecision::new(None, OwnershipEvidence::HarnessInternal),
            hint: None,
            metadata: Value::Null,
        }
    }

    fn main_llm_owner(&mut self, start: &LlmGatewayStart) -> LlmOwnerResolution {
        if let Some(resolution) = self.explicit_llm_owner(start) {
            return resolution;
        }
        self.cleanup_correlation_state();
        LlmOwnerResolution {
            parent: self.root_work_scope(),
            decision: OwnershipDecision::new(None, OwnershipEvidence::MainRequestClass),
            hint: self.correlation.take_root_llm_hint(start),
            metadata: Value::Null,
        }
    }

    fn subagent_llm_owner(&mut self, start: &LlmGatewayStart) -> LlmOwnerResolution {
        if !self.subagents.is_empty() {
            return self.resolve_llm_owner(start);
        }
        if let Some(resolution) = self.explicit_llm_owner(start) {
            return resolution;
        }
        let mut background = self.background_subagents.iter();
        let decision = match (&start.subagent_id, background.next(), background.next()) {
            (Some(subagent_id), _, _) => {
                OwnershipDecision::finished(subagent_id.clone(), OwnershipEvidence::GatewayHeader)
            }
            (None, Some(subagent_id), None) => OwnershipDecision::finished(
                subagent_id.clone(),
                OwnershipEvidence::SoleActiveSubagent,
            ),
            (None, Some(_), Some(_)) => {
                OwnershipDecision::finished_subagents(OwnershipEvidence::AmbiguousFallback)
            }
            (None, None, _) => {
                OwnershipDecision::finished_subagents(OwnershipEvidence::AgentFallback)
            }
        };
        LlmOwnerResolution {
            parent: self.root_work_scope(),
            decision,
            hint: None,
            metadata: Value::Null,
        }
    }

    // Converts a consumed hint into an ownership resolution. If the hinted subagent is not
    // currently active, the LLM is attached to the turn scope but the hint metadata is still
    // preserved for correlation diagnostics.
    fn resolution_from_hint(
        &self,
        hint: LlmHintEvent,
        selection: HintSelection,
    ) -> LlmOwnerResolution {
        let hinted_subagent_id = hint.subagent_id.clone().or_else(|| hint.agent_id.clone());
        let (parent, subagent_id, metadata) = match hinted_subagent_id.as_deref() {
            Some(id) => match self.child_work_scope(id) {
                Some(scope) => (
                    Some(scope),
                    Some(id.to_string()),
                    self.subagent_llm_metadata(id),
                ),
                None => (self.root_work_scope(), None, Value::Null),
            },
            None => (self.root_work_scope(), None, Value::Null),
        };
        let evidence = OwnershipEvidence::hint(
            selection,
            hinted_subagent_id.is_some() && subagent_id.is_none(),
        );
        LlmOwnerResolution {
            parent,
            decision: OwnershipDecision::new(subagent_id, evidence),
            hint: Some(hint),
            metadata,
        }
    }

    fn subagent_llm_metadata(&self, subagent_id: &str) -> Value {
        let Some(subagent) = self.subagents.get(subagent_id) else {
            return Value::Null;
        };
        alignment::llm_owner_metadata(subagent.scope_handle.metadata.as_ref())
    }

    // Finds a single best pending hint for a gateway call. Ties are treated as ambiguous and return
    // `None`, causing the caller to use fallback behavior rather than guessing between subagents.
    fn matching_hint_index(&self, start: &LlmGatewayStart) -> Option<usize> {
        self.correlation.matching_hint_index(start)
    }

    // Learns a subagent owner from LLM calls resolved to a subagent.
    fn record_llm_request_affinity(
        &mut self,
        provider: &str,
        request: &LlmRequest,
        subagent_id: Option<&str>,
    ) {
        self.correlation
            .record_request_affinity(provider, request, subagent_id);
    }

    // Records tool-call suggestions from LLM responses as private correlation hints. These hints
    // are not emitted as events; they only help later tool hooks choose the same subagent scope as
    // the LLM that proposed the call.
    fn add_tool_hints_from_llm_response(
        &mut self,
        response: &Value,
        owner_subagent_id: Option<String>,
    ) {
        // An in-flight gateway response can arrive after SubagentStop removed its owner.
        // Do not let its tool suggestions become hints for unrelated parent work.
        if owner_subagent_id
            .as_ref()
            .is_some_and(|id| self.completed_subagents.contains(id))
        {
            return;
        }
        self.cleanup_correlation_state();
        let hints = tool_hints_from_llm_response(response, owner_subagent_id.as_deref());
        self.correlation
            .pending_tool_hints
            .extend(hints.into_iter().map(|hint| PendingToolHint {
                hint,
                inserted_at: session_now(),
            }));
    }

    fn gateway_call_context(
        &self,
        owner_subagent_identifier: Option<&str>,
        candidate_workers: Vec<CandidateWorker>,
        original_parent_identifier: Option<uuid::Uuid>,
    ) -> GatewayCallContext {
        GatewayCallContext {
            session_identifier: self.session_id.clone(),
            session_instance_identifier: self.session_instance_identifier,
            owner_subagent_identifier: owner_subagent_identifier.map(str::to_owned),
            worker_scope_identifier: owner_subagent_identifier
                .and_then(|identifier| self.subagents.get(identifier))
                .map(|worker| worker.scope_handle.uuid),
            candidate_workers,
            original_parent_identifier,
            call_sequence: self.gateway_call_sequence,
        }
    }

    fn candidate_workers(&self, evidence: OwnershipEvidence) -> Vec<CandidateWorker> {
        if !matches!(evidence, OwnershipEvidence::AmbiguousFallback) {
            return Vec::new();
        }
        self.subagents
            .iter()
            .map(|(identifier, worker)| CandidateWorker {
                identifier: identifier.clone(),
                scope_identifier: worker.scope_handle.uuid,
            })
            .collect()
    }

    fn gateway_worker_is_current(&self, context: &GatewayCallContext) -> bool {
        let worker_scope = |identifier: &str| {
            self.subagents
                .get(identifier)
                .map(|worker| worker.scope_handle.uuid)
        };
        context
            .owner_subagent_identifier
            .as_deref()
            .is_none_or(|identifier| {
                worker_scope(identifier).is_some()
                    && worker_scope(identifier) == context.worker_scope_identifier
            })
            && context.candidate_workers.iter().all(|candidate| {
                worker_scope(&candidate.identifier) == Some(candidate.scope_identifier)
            })
    }

    fn gateway_response_policy(&self, context: &GatewayCallContext) -> (TurnOutputPolicy, bool) {
        if self.session_instance_identifier != context.session_instance_identifier {
            return (TurnOutputPolicy::Keep, false);
        }
        let worker_is_current = self.gateway_worker_is_current(context);
        if context.owner_subagent_identifier.is_some() {
            return (TurnOutputPolicy::Keep, worker_is_current);
        }
        if !context.original_parent_identifier.is_some_and(|parent| {
            self.root_turn
                .handle()
                .is_some_and(|turn| turn.uuid == parent)
        }) {
            return (TurnOutputPolicy::Keep, false);
        }
        let turn_output = if context.candidate_workers.is_empty() {
            TurnOutputPolicy::Replace
        } else {
            TurnOutputPolicy::Discard
        };
        (turn_output, worker_is_current)
    }

    fn record_prepared_gateway_response(
        &mut self,
        prepared: PreparedGatewayResponse,
        owner_subagent_id: Option<&str>,
        telemetry: Option<oneshot::Receiver<ResponseTelemetry>>,
    ) -> Option<TurnModelOutput> {
        self.touch_subagent_activity(owner_subagent_id);
        if prepared.collect_hints {
            self.cleanup_correlation_state();
            let inserted_at = session_now();
            self.correlation.pending_tool_hints.extend(
                prepared
                    .hints
                    .into_iter()
                    .map(|hint| PendingToolHint { hint, inserted_at }),
            );
        }
        match prepared.turn_output {
            PreparedTurnOutput::Keep => None,
            PreparedTurnOutput::Replace {
                response,
                call_sequence,
            } => self.root_turn.replace_model_output(TurnModelOutput {
                legacy_output: response,
                telemetry,
                call_sequence,
            }),
            PreparedTurnOutput::DiscardBefore { call_sequence } => {
                self.root_turn.discard_model_output_before(call_sequence)
            }
        }
    }

    // Remembers the latest completed LLM response owned by the turn or root Agent scope so the
    // enclosing Custom turn scope can export the final assistant output. Subagent-owned responses are
    // deliberately excluded; otherwise a worker's last local answer can overwrite the parent
    // agent's final synthesis.
    #[cfg(test)]
    fn record_completed_llm_response(
        &mut self,
        response: Cow<'_, Value>,
        owner_subagent_id: Option<String>,
    ) {
        self.touch_subagent_activity(owner_subagent_id.as_deref());
        let retain_turn_output = owner_subagent_id.is_none() && self.root_turn.is_open();
        self.add_tool_hints_from_llm_response(&response, owner_subagent_id);
        if retain_turn_output {
            drop(self.root_turn.replace_model_output(TurnModelOutput {
                legacy_output: response.into_owned(),
                telemetry: None,
                call_sequence: self.gateway_call_sequence,
            }));
        }
    }

    // Resolves tool hook ownership from explicit subagent data first, then private tool hints
    // extracted from LLM responses, and finally the turn scope.
    fn resolve_tool_owner(&mut self, event: &ToolEvent) -> ToolOwnerResolution {
        self.cleanup_correlation_state();

        if let Some(subagent_id) = &event.subagent_id
            && let Some(scope) = self.child_work_scope(subagent_id)
        {
            self.consume_matching_tool_hint(event);
            return ToolOwnerResolution {
                parent: Some(scope),
                decision: OwnershipDecision::new(
                    Some(subagent_id.clone()),
                    OwnershipEvidence::HookPayload,
                ),
                hint: None,
            };
        }

        if self.agent_kind == AgentKind::Codex
            && event.subagent_id.as_deref() == Some(self.session_id.as_str())
        {
            return ToolOwnerResolution {
                parent: self.root_work_scope(),
                decision: OwnershipDecision::new(None, OwnershipEvidence::HookPayload),
                hint: None,
            };
        }

        if let Some(index) = self.matching_tool_hint_index(event) {
            let selection = if self.correlation.pending_tool_hints.len() == 1 {
                HintSelection::Single
            } else {
                HintSelection::Matched
            };
            let hint = self.correlation.pending_tool_hints.remove(index).hint;
            return self.tool_resolution_from_hint(hint, selection);
        }

        ToolOwnerResolution {
            parent: self.root_work_scope(),
            decision: OwnershipDecision::new(
                None,
                if self.correlation.pending_tool_hints.is_empty() {
                    OwnershipEvidence::AgentFallback
                } else {
                    OwnershipEvidence::AmbiguousFallback
                },
            ),
            hint: None,
        }
    }

    // Converts a consumed tool hint into a live parent scope, falling back to the turn scope if the
    // hinted subagent has already ended or never existed.
    fn tool_resolution_from_hint(
        &mut self,
        hint: ToolHint,
        selection: HintSelection,
    ) -> ToolOwnerResolution {
        let (parent, subagent_id) = match hint.subagent_id.as_deref() {
            Some(id) => match self.child_work_scope(id) {
                Some(scope) => (Some(scope), Some(id.to_string())),
                None => (self.root_work_scope(), None),
            },
            None => (self.root_work_scope(), None),
        };
        let evidence = if hint.owner_ambiguous {
            OwnershipEvidence::AmbiguousFallback
        } else {
            OwnershipEvidence::hint(
                selection,
                hint.subagent_id.is_some() && subagent_id.is_none(),
            )
        };
        ToolOwnerResolution {
            parent,
            decision: OwnershipDecision::new(subagent_id, evidence),
            hint: Some(hint),
        }
    }

    // Removes a stale matching hint when a hook already carried an explicit subagent owner.
    fn consume_matching_tool_hint(&mut self, event: &ToolEvent) {
        self.correlation.consume_matching_tool_hint(event);
    }

    // Finds a unique best-scoring tool hint by call id or name-plus-argument equality. Ties remain
    // ambiguous and are not consumed. Name-only matches are ignored because high-frequency
    // coding-agent tools repeat across parallel workers and are too weak to prove ownership.
    fn matching_tool_hint_index(&self, event: &ToolEvent) -> Option<usize> {
        self.correlation.matching_tool_hint_index(event)
    }
}

// Scores how strongly a pending hint matches a gateway LLM request. Subagent/agent identity is
// weighted highest, request/conversation/generation identifiers are equal, and model match is only
// a low-confidence tie breaker.
#[cfg(test)]
#[path = "../../tests/coverage/shared/session_tests.rs"]
mod tests;
