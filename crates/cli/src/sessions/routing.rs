// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Child-session aliasing and lifecycle-event routing.

use std::collections::HashMap;
use std::sync::Arc;

use nemo_relay_runtime::api::runtime::SubscriberDelivery;
use serde_json::Value;
use tokio::sync::{Mutex, OwnedMutexGuard};

use crate::agents::shared::alignment::{
    PendingSubagentStart, SessionAlias, SessionAlignmentState, SessionRouteCleanup, merge_metadata,
};
use crate::configuration::SessionConfig;
use crate::error::CliError;
use crate::events::{AgentKind, NormalizedEvent, SessionEvent};

use super::completion::{ChildCompletion, CompletionCache};
use super::{
    AuthenticatedOwners, AuthenticatedReservations, CandidateWorker, LlmGatewayStart, Session,
    SessionActivity, SessionActivityGuard, ToolArgumentTransform,
};

struct PreparedGatewayCall {
    owner: Option<String>,
    candidate_workers: Vec<CandidateWorker>,
}

// Event application temporarily removes a session from the shared directory so unrelated sessions
// can progress during middleware awaits. If the request is cancelled, this guard restores that
// session before releasing its gate or allowing shutdown to proceed.
pub(super) struct InFlightSession {
    sessions: Arc<Mutex<HashMap<String, Session>>>,
    session_id: String,
    session: Option<Session>,
    gate: Option<OwnedMutexGuard<()>>,
    activity: Option<SessionActivityGuard>,
    gateway_preparing: Option<Arc<std::sync::Mutex<std::collections::HashSet<String>>>>,
    gateway_call: Option<PreparedGatewayCall>,
    subagent_closures: Option<SubagentClosures>,
}

struct SubagentClosures {
    alignment: Arc<Mutex<SessionAlignmentState>>,
    completions: Arc<Mutex<CompletionCache>>,
    owner: Option<String>,
    agent_kind: AgentKind,
    tracked_identifiers: Vec<String>,
    unrecorded_child: Option<String>,
}

impl SubagentClosures {
    async fn remember(
        &self,
        session_id: &str,
        closed: &[String],
        finished_unrecorded_child: Option<&str>,
        ended: Option<&str>,
    ) {
        let mut completions = self.completions.lock().await;
        for identifier in closed
            .iter()
            .map(String::as_str)
            .filter(|identifier| ended != Some(*identifier))
            .chain(finished_unrecorded_child)
        {
            completions.record_closed_child(
                self.owner.as_deref(),
                session_id,
                self.agent_kind,
                identifier,
            );
        }
    }
}

impl InFlightSession {
    pub(super) fn new(
        sessions: Arc<Mutex<HashMap<String, Session>>>,
        session_id: String,
        session: Session,
        gate: OwnedMutexGuard<()>,
        activity: SessionActivityGuard,
    ) -> Self {
        Self {
            sessions,
            session_id,
            session: Some(session),
            gate: Some(gate),
            activity: Some(activity),
            gateway_preparing: None,
            gateway_call: None,
            subagent_closures: None,
        }
    }

    pub(super) fn for_gateway(
        sessions: Arc<Mutex<HashMap<String, Session>>>,
        session_id: String,
        session: Session,
        gate: OwnedMutexGuard<()>,
        activity: SessionActivityGuard,
        preparing: Arc<std::sync::Mutex<std::collections::HashSet<String>>>,
    ) -> Self {
        let mut in_flight = Self::new(sessions, session_id, session, gate, activity);
        in_flight.gateway_preparing = Some(preparing);
        in_flight
    }

    pub(super) fn track_subagent_closures(
        &mut self,
        alignment: &Arc<Mutex<SessionAlignmentState>>,
        completions: &Arc<Mutex<CompletionCache>>,
        owner: Option<&str>,
        agent_kind: AgentKind,
        unrecorded_child: Option<&str>,
    ) {
        let session = self.session_mut();
        let tracked_identifiers: Vec<String> = session
            .subagents
            .keys()
            .chain(session.retiring_subagents.keys())
            .cloned()
            .collect();
        let unrecorded_child = unrecorded_child
            .filter(|child| {
                !session.subagents.contains_key(*child)
                    && !session.retiring_subagents.contains_key(*child)
            })
            .map(str::to_owned);
        if tracked_identifiers.is_empty() && unrecorded_child.is_none() {
            return;
        }
        self.subagent_closures = Some(SubagentClosures {
            alignment: Arc::clone(alignment),
            completions: Arc::clone(completions),
            owner: owner.map(str::to_owned),
            agent_kind,
            tracked_identifiers,
            unrecorded_child,
        });
    }

    fn closed_subagent_identifiers(&self) -> Vec<String> {
        let (Some(session), Some(closures)) = (&self.session, &self.subagent_closures) else {
            return Vec::new();
        };
        closures
            .tracked_identifiers
            .iter()
            .filter(|identifier| {
                !session.subagents.contains_key(*identifier)
                    && !session.retiring_subagents.contains_key(*identifier)
            })
            .cloned()
            .collect()
    }

    fn finished_unrecorded_child(&self) -> Option<String> {
        let (Some(session), Some(closures)) = (&self.session, &self.subagent_closures) else {
            return None;
        };
        closures
            .unrecorded_child
            .clone()
            .filter(|child| session.completed_subagents.contains(child))
    }

    pub(super) async fn remember_closed_subagents(&mut self, ended: Option<&str>) -> Vec<String> {
        let closed = self.closed_subagent_identifiers();
        let finished_unrecorded_child = self.finished_unrecorded_child();
        if let Some(closures) = &self.subagent_closures
            && (!closed.is_empty() || finished_unrecorded_child.is_some())
        {
            closures
                .remember(
                    &self.session_id,
                    &closed,
                    finished_unrecorded_child.as_deref(),
                    ended,
                )
                .await;
        }
        closed
    }

    pub(super) fn gateway_call_prepared(
        &mut self,
        owner: Option<String>,
        candidate_workers: Vec<CandidateWorker>,
    ) {
        self.gateway_call = Some(PreparedGatewayCall {
            owner,
            candidate_workers,
        });
    }

    fn clear_gateway_preparing(&mut self) {
        if let Some(preparing) = self.gateway_preparing.take() {
            preparing
                .lock()
                .expect("gateway preparation lock poisoned")
                .remove(&self.session_id);
        }
    }

    pub(super) fn session_mut(&mut self) -> &mut Session {
        self.session
            .as_mut()
            .expect("in-flight session should own its session")
    }

    pub(super) async fn restore(mut self) -> (OwnedMutexGuard<()>, SessionActivityGuard) {
        let directory = self.sessions.clone();
        let mut sessions = directory.lock().await;
        sessions.insert(
            self.session_id.clone(),
            self.session
                .take()
                .expect("in-flight session should own its session"),
        );
        self.gateway_call = None;
        self.clear_gateway_preparing();
        drop(sessions);
        self.take_guards()
    }

    pub(super) fn discard(mut self) -> (OwnedMutexGuard<()>, SessionActivityGuard) {
        self.session.take();
        self.clear_gateway_preparing();
        self.take_guards()
    }

    fn take_guards(&mut self) -> (OwnedMutexGuard<()>, SessionActivityGuard) {
        (
            self.gate
                .take()
                .expect("in-flight session should own its gate"),
            self.activity
                .take()
                .expect("in-flight session should own its activity"),
        )
    }
}

impl Drop for InFlightSession {
    fn drop(&mut self) {
        let closed_subagent_identifiers = self.closed_subagent_identifiers();
        let finished_unrecorded_child = self.finished_unrecorded_child();
        let subagent_closures = self.subagent_closures.take();
        let Some(mut session) = self.session.take() else {
            return;
        };
        if let Some(call) = self.gateway_call.take() {
            session.touch_subagent_activity(call.owner.as_deref());
            session.touch_candidate_workers(&call.candidate_workers);
            if call
                .owner
                .as_deref()
                .is_none_or(|id| session.subagents.contains_key(id))
            {
                session.touch_activity();
            }
            session.finish_gateway_call(call.owner.as_deref(), &call.candidate_workers);
        }
        let preparing = self.gateway_preparing.take();
        let sessions = Arc::clone(&self.sessions);
        let session_id = self.session_id.clone();
        let gate = self.gate.take();
        let activity = self.activity.take();
        drop(tokio::spawn(async move {
            let mut directory = sessions.lock().await;
            directory.insert(session_id.clone(), session);
            if let Some(preparing) = preparing {
                preparing
                    .lock()
                    .expect("gateway preparation lock poisoned")
                    .remove(&session_id);
            }
            drop(directory);
            if let Some(closures) = subagent_closures
                && (!closed_subagent_identifiers.is_empty() || finished_unrecorded_child.is_some())
            {
                closures
                    .remember(
                        &session_id,
                        &closed_subagent_identifiers,
                        finished_unrecorded_child.as_deref(),
                        None,
                    )
                    .await;
                let mut alignment = closures.alignment.lock().await;
                for identifier in closed_subagent_identifiers {
                    alignment.clear_for_ended_subagent(&session_id, &identifier);
                }
            }
            drop(gate);
            drop(activity);
        }));
    }
}

#[derive(Clone, Copy)]
pub(super) struct AuthenticatedRouting<'a> {
    pub(super) owner: Option<&'a str>,
    owners: Option<&'a AuthenticatedOwners>,
    reservations: Option<&'a AuthenticatedReservations>,
}

impl<'a> AuthenticatedRouting<'a> {
    pub(super) fn new(
        owner: Option<&'a str>,
        owners: &'a AuthenticatedOwners,
        reservations: &'a AuthenticatedReservations,
    ) -> Self {
        Self {
            owner,
            owners: owner.map(|_| owners),
            reservations: owner.map(|_| reservations),
        }
    }
}

struct Dispatch {
    result: Result<Option<SubscriberDelivery>, CliError>,
    leaves_record: bool,
    ends_session: bool,
}

pub(super) struct SessionEventApplier<'a> {
    sessions: &'a Arc<Mutex<HashMap<String, Session>>>,
    alignment: &'a Arc<Mutex<SessionAlignmentState>>,
    activity: &'a SessionActivity,
    config: SessionConfig,
    completions: &'a Arc<Mutex<CompletionCache>>,
    owner: Option<&'a str>,
}

pub(super) struct AppliedSessionEvent {
    pub(super) error: Option<CliError>,
    pub(super) outcome: Option<(
        bool,
        Option<SubscriberDelivery>,
        Option<ToolArgumentTransform>,
    )>,
    pub(super) closed_subagents: Vec<(String, String)>,
    pub(super) session_gate: OwnedMutexGuard<()>,
    pub(super) activity: SessionActivityGuard,
}

impl<'a> SessionEventApplier<'a> {
    pub(super) fn new(
        sessions: &'a Arc<Mutex<HashMap<String, Session>>>,
        alignment: &'a Arc<Mutex<SessionAlignmentState>>,
        activity: &'a SessionActivity,
        completions: &'a Arc<Mutex<CompletionCache>>,
        owner: Option<&'a str>,
        config: SessionConfig,
    ) -> Self {
        Self {
            sessions,
            alignment,
            activity,
            config,
            completions,
            owner,
        }
    }

    async fn is_finished_child_session(&self, session: &Session, agent_kind: AgentKind) -> bool {
        session.is_empty()
            && self.alignment.lock().await.is_finished_child(
                &session.session_id,
                self.owner,
                agent_kind,
            )
    }

    async fn dispatch(
        session: &mut Session,
        event: NormalizedEvent,
        child: Option<&str>,
        child_completion: Option<ChildCompletion>,
        finished_child: bool,
    ) -> Dispatch {
        let work_between_turns = session.turn_end_reported
            && matches!(
                event,
                NormalizedEvent::ToolStarted(_)
                    | NormalizedEvent::LlmHint(_)
                    | NormalizedEvent::Compaction(_)
                    | NormalizedEvent::Notification(_)
                    | NormalizedEvent::HookMark(_)
            );
        if let Some(child) = child
            && (work_between_turns || matches!(child_completion, Some(ChildCompletion::Closed)))
        {
            session.recall_finished_subagent(child);
        }
        // Finished children may deliver delayed hooks, including the hint preceding Stop.
        // Divert the entire event before it can revive a parent turn or refresh the idle clock.
        let live = child.is_some_and(|id| session.subagents.contains_key(id));
        let finished = finished_child
            || (matches!(child_completion, Some(ChildCompletion::Ended)) && !live)
            || session.has_finished_child(&event, child);
        if !finished {
            let ends_session = matches!(event, NormalizedEvent::AgentEnded(_));
            return Dispatch {
                result: session.apply(event).await,
                leaves_record: true,
                ends_session,
            };
        }
        let leaves_record = !matches!(event, NormalizedEvent::ToolEnded(_));
        Dispatch {
            result: session.apply_finished_child(event).await,
            leaves_record,
            ends_session: false,
        }
    }

    /// Apply one routed hook while preserving cancellation guards and reporting closed child aliases.
    pub(super) async fn apply(
        &self,
        session_id: &str,
        event: NormalizedEvent,
        event_kind: AgentKind,
        is_agent_started: bool,
        session_gate: OwnedMutexGuard<()>,
        activity: SessionActivityGuard,
    ) -> Result<AppliedSessionEvent, CliError> {
        if self.activity.is_closing() {
            return Ok(AppliedSessionEvent {
                error: None,
                outcome: None,
                closed_subagents: Vec::new(),
                session_gate,
                activity,
            });
        }
        let completion_key = super::completion::completion_key(&event, self.owner);
        let child = super::completion::hook_child(&event);
        let is_completion = super::completion::is_completion(&event);
        let child_completion = {
            let mut completions = self.completions.lock().await;
            if completion_key
                .as_ref()
                .is_some_and(|key| completions.contains(key))
            {
                return Ok(AppliedSessionEvent {
                    error: None,
                    outcome: None,
                    closed_subagents: Vec::new(),
                    session_gate,
                    activity,
                });
            }
            child.as_deref().and_then(|child| {
                completions.child_completion(self.owner, session_id, event_kind, child)
            })
        };
        let session = {
            let mut sessions = self.sessions.lock().await;
            sessions.remove(session_id)
        };
        let created = session.is_none();
        let session = session.unwrap_or_else(|| {
            Session::new(session_id.to_string(), event_kind, self.config.clone())
        });
        let mut in_flight = InFlightSession::new(
            Arc::clone(self.sessions),
            session_id.to_string(),
            session,
            session_gate,
            activity,
        );
        if is_agent_started
            && in_flight.session_mut().agent_kind == AgentKind::Gateway
            && event_kind != AgentKind::Gateway
        {
            in_flight.session_mut().agent_kind = event_kind;
        }
        let finished_child = self
            .is_finished_child_session(in_flight.session_mut(), event_kind)
            .await;
        let child_recorded = child_completion.is_some();
        in_flight.track_subagent_closures(
            self.alignment,
            self.completions,
            self.owner,
            event_kind,
            child
                .as_deref()
                .filter(|_| !child_recorded && !is_completion),
        );
        let ended_child = ended_subagent(&event, completion_key.is_some());
        let held = in_flight.session_mut().holds_only_gateway_calls();
        let Dispatch {
            result,
            leaves_record,
            ends_session,
        } = Self::dispatch(
            in_flight.session_mut(),
            event,
            child.as_deref(),
            child_completion,
            finished_child,
        )
        .await;
        let closed_subagents = in_flight
            .remember_closed_subagents(ended_child.as_deref().filter(|_| result.is_ok()))
            .await
            .into_iter()
            .map(|identifier| (session_id.to_string(), identifier))
            .collect();
        let (outcome, error) = match result {
            Ok(subscriber_delivery) => {
                if is_completion
                    && leaves_record
                    && let Some(key) = completion_key
                {
                    self.completions.lock().await.record(key);
                }
                let session = in_flight.session_mut();
                (
                    Some((
                        session.discard_after_hook(ends_session && !held),
                        subscriber_delivery,
                        session.take_tool_argument_transform(),
                    )),
                    None,
                )
            }
            Err(error) => (None, Some(error)),
        };
        let empty = match &outcome {
            Some((empty, _, _)) => *empty,
            None => created && in_flight.session_mut().is_empty(),
        };
        let (session_gate, activity) = if empty {
            in_flight.discard()
        } else {
            in_flight.restore().await
        };
        Ok(AppliedSessionEvent {
            outcome,
            error,
            closed_subagents,
            session_gate,
            activity,
        })
    }
}

fn ended_subagent(event: &NormalizedEvent, recorded: bool) -> Option<String> {
    match event {
        NormalizedEvent::SubagentEnded(ended) if recorded => Some(ended.subagent_id.clone()),
        _ => None,
    }
}

pub(super) fn apply_start_alias(start: &mut LlmGatewayStart, alias: &SessionAlias) {
    start.session_id = Some(alias.parent_session_id.clone());
    start.subagent_id = Some(alias.subagent_id.clone());
    start.metadata = merge_metadata(start.metadata.clone(), alias.metadata());
}

fn release_adopted_child_session(sessions: &mut HashMap<String, Session>, child_session_id: &str) {
    if !sessions
        .get(child_session_id)
        .is_some_and(Session::holds_only_gateway_calls)
    {
        sessions.remove(child_session_id);
    }
}

pub(super) async fn queue_or_promote_child_start(
    pending_child: Option<(String, PendingSubagentStart)>,
    sessions: &mut HashMap<String, Session>,
    alignment_state: &mut SessionAlignmentState,
    config: SessionConfig,
    authenticated: AuthenticatedRouting<'_>,
) -> Result<bool, CliError> {
    let Some((child_session_id, mut pending)) = pending_child else {
        return Ok(false);
    };
    pending.set_authenticated_owner(authenticated.owner.map(ToOwned::to_owned));
    if sessions
        .get(&child_session_id)
        .is_some_and(|session| !session.can_reparent_as_subagent_alias())
    {
        return Ok(false);
    }
    if sessions.contains_key(pending.parent_session_id()) {
        if !parent_owner_matches(
            authenticated,
            pending.parent_session_id(),
            pending.authenticated_owner(),
        )
        .await
        {
            return Err(CliError::Unauthorized(format!(
                "Relay hook client does not own session '{}'",
                pending.parent_session_id()
            )));
        }
        alignment_state.remove_pending(&child_session_id);
        promote_pending_subagent(
            sessions,
            alignment_state,
            child_session_id,
            pending,
            config,
            authenticated,
        )
        .await?;
    } else {
        release_adopted_child_session(sessions, &child_session_id);
        alignment_state.insert_pending(child_session_id, pending);
    }
    Ok(true)
}

pub(super) async fn promote_pending_subagents_for_parent(
    sessions: &mut HashMap<String, Session>,
    alignment_state: &mut SessionAlignmentState,
    parent_session_id: &str,
    config: SessionConfig,
    authenticated: AuthenticatedRouting<'_>,
) -> Result<(), CliError> {
    for (child_session_id, pending) in alignment_state.pending_for_parent(parent_session_id) {
        if !parent_owner_matches(
            authenticated,
            parent_session_id,
            pending.authenticated_owner(),
        )
        .await
        {
            continue;
        }
        promote_pending_subagent(
            sessions,
            alignment_state,
            child_session_id,
            pending,
            config.clone(),
            authenticated,
        )
        .await?;
    }
    Ok(())
}

pub(super) async fn promote_pending_subagent(
    sessions: &mut HashMap<String, Session>,
    alignment_state: &mut SessionAlignmentState,
    child_session_id: String,
    pending: PendingSubagentStart,
    config: SessionConfig,
    authenticated: AuthenticatedRouting<'_>,
) -> Result<Option<SessionAlias>, CliError> {
    if sessions
        .get(&child_session_id)
        .is_some_and(|session| !session.can_reparent_as_subagent_alias())
    {
        return Ok(None);
    }
    release_adopted_child_session(sessions, &child_session_id);
    let parent_session_id = pending.parent_session_id().to_string();
    if !parent_owner_matches(
        authenticated,
        &parent_session_id,
        pending.authenticated_owner(),
    )
    .await
    {
        return Ok(None);
    }
    let parent_session = sessions
        .entry(parent_session_id.clone())
        .or_insert_with(|| {
            Session::new(parent_session_id.clone(), pending.event.agent_kind, config)
        });
    if !parent_session.session_started && parent_session.agent_scope.is_none() {
        let _ = parent_session
            .apply(NormalizedEvent::AgentStarted(SessionEvent {
                session_id: parent_session_id,
                agent_kind: pending.event.agent_kind,
                event_name: "implicit_parent_for_aligned_subagent".into(),
                payload: Value::Null,
                metadata: Value::Null,
            }))
            .await?;
    }
    let _ = parent_session
        .apply(NormalizedEvent::SubagentStarted(
            pending.subagent_start_event(),
        ))
        .await?;
    let mut alias = pending.alias_for_child_session(child_session_id.clone());
    alias.set_authenticated_owner(pending.authenticated_owner().map(ToOwned::to_owned));
    alignment_state.insert_alias(child_session_id, alias.clone());
    Ok(Some(alias))
}

async fn parent_owner_matches(
    authenticated: AuthenticatedRouting<'_>,
    parent_session_id: &str,
    pending_owner: Option<&str>,
) -> bool {
    match (
        authenticated.owners,
        authenticated.reservations,
        pending_owner,
    ) {
        (Some(owners), Some(reservations), Some(owner)) => {
            super::owner_matches(owners, reservations, parent_session_id, owner).await
        }
        _ => true,
    }
}

pub(super) fn prepare_event_for_session(
    event: NormalizedEvent,
    alignment_state: &SessionAlignmentState,
) -> (NormalizedEvent, SessionRouteCleanup) {
    alignment_state.prepare_route(event)
}
