// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Asynchronous subscriber delivery for native targets.

use crate::api::event::{Event, EventSanitizeFields};
use crate::api::registry::{EventMetadataInjector, Guardrail};
use crate::api::runtime::scope_stack::{active_event_trace_context, active_event_uuid};
use crate::api::runtime::{
    EventSanitizeFn, EventSubscriberFn, NemoRelayContextState, ScopeStackHandle,
};
use crate::api::shared::snapshot_event_metadata_injectors;
use crate::error::{FlowError, Result};
use futures_util::FutureExt;
use futures_util::future::lazy;
use std::any::Any;
use std::cell::RefCell;
use std::future::Future;
use std::pin::Pin;
use std::sync::Arc;

/// Binding-owned context captured when an event is emitted.
///
/// The dispatcher treats this value as opaque. Bindings can use it to carry
/// task-local state from synchronous emission into queued middleware.
pub type PublicationContext = Arc<dyn Any + Send + Sync>;

struct TaskPublication {
    context: Option<PublicationContext>,
    lineage: TaskLineage,
}

#[derive(Clone, Default)]
enum TaskLineage {
    #[default]
    Unbound,
    Bound(Option<Arc<native::PublicationLineage>>),
}

thread_local! {
    static THREAD_PUBLICATION_CONTEXT: RefCell<Option<PublicationContext>> = const { RefCell::new(None) };
}
tokio::task_local! {
    static TASK_PUBLICATION: TaskPublication;
}

/// Identifies one policy's clean projections across the two sanitizer stages of
/// a queued event. Receipts live only for that event and never enter its metadata.
#[derive(Default, Clone)]
pub struct ProjectionApproval(Arc<()>);

tokio::task_local! {
    static APPROVED_PROJECTIONS: RefCell<Vec<(ProjectionApproval, serde_json::Value)>>;
}

impl ProjectionApproval {
    /// Remember a codec-produced clean payload for this policy and publication.
    pub fn record(&self, projection: impl FnOnce() -> serde_json::Value) {
        let _ = APPROVED_PROJECTIONS.try_with(|entries| {
            entries.borrow_mut().push((self.clone(), projection()));
        });
    }

    /// Test exact equality so changes by later middleware always require revalidation.
    pub fn matches(&self, candidate: &serde_json::Value) -> bool {
        APPROVED_PROJECTIONS
            .try_with(|entries| {
                entries
                    .borrow()
                    .iter()
                    .any(|(owner, data)| Arc::ptr_eq(&self.0, &owner.0) && data == candidate)
            })
            .unwrap_or(false)
    }
}

pub(crate) struct ThreadPublicationContextGuard(Option<PublicationContext>);

pub(crate) fn enter_thread_publication_context(
    context: Option<PublicationContext>,
) -> ThreadPublicationContextGuard {
    ThreadPublicationContextGuard(
        THREAD_PUBLICATION_CONTEXT.with(|current| current.replace(context)),
    )
}

impl Drop for ThreadPublicationContextGuard {
    fn drop(&mut self) {
        THREAD_PUBLICATION_CONTEXT.with(|current| {
            current.replace(self.0.take());
        });
    }
}

fn current_publication_context() -> Option<PublicationContext> {
    TASK_PUBLICATION
        .try_with(|publication| publication.context.clone())
        .ok()
        .flatten()
        .or_else(|| THREAD_PUBLICATION_CONTEXT.with(|current| current.borrow().clone()))
}

fn task_lineage() -> TaskLineage {
    TASK_PUBLICATION
        .try_with(|publication| publication.lineage.clone())
        .unwrap_or_default()
}

/// Capture the current opaque binding publication context for a spawned task.
#[doc(hidden)]
pub fn capture_publication_context() -> Option<PublicationContext> {
    current_publication_context()
}

/// Synchronize the publication context selected by a foreign language binding.
#[doc(hidden)]
pub fn sync_thread_publication_context(context: Option<PublicationContext>) {
    THREAD_PUBLICATION_CONTEXT.with(|current| current.replace(context));
}

/// Run synchronous event emission with an opaque binding context snapshot.
#[doc(hidden)]
pub fn with_publication_context<T>(
    context: Option<PublicationContext>,
    f: impl FnOnce() -> T,
) -> T {
    let _guard = enter_thread_publication_context(context);
    f()
}

/// Run asynchronous event emission with an opaque binding context snapshot.
#[doc(hidden)]
pub fn with_task_publication_context<F: Future>(
    context: Option<PublicationContext>,
    future: F,
) -> impl Future<Output = F::Output> {
    lazy(|_| task_lineage())
        .then(move |lineage| TASK_PUBLICATION.scope(TaskPublication { context, lineage }, future))
}

pub(crate) fn with_task_publication<F: Future>(
    context: Option<PublicationContext>,
    lineage: Option<Arc<native::PublicationLineage>>,
    future: F,
) -> impl Future<Output = F::Output> {
    let lineage = TaskLineage::Bound(lineage);
    TASK_PUBLICATION.scope(TaskPublication { context, lineage }, future)
}

/// Return a typed binding context while queued middleware is running.
#[doc(hidden)]
pub fn publication_context<T: Any + Send + Sync>() -> Option<Arc<T>> {
    current_publication_context()?.downcast().ok()
}

fn set_event_w3c_context(event: &mut Event, scope_stack: &ScopeStackHandle) {
    let active_context = (event.parent_uuid() == active_event_uuid())
        .then(active_event_trace_context)
        .flatten();
    let (traceparent, tracestate) = active_context
        .map(|context| {
            (
                Some(context.traceparent().to_owned()),
                context.tracestate().map(ToOwned::to_owned),
            )
        })
        .unwrap_or_else(|| {
            scope_stack
                .read()
                .ok()
                .map(|stack| stack.event_w3c_headers(event.parent_uuid()))
                .unwrap_or_default()
        });
    event.set_propagation_traceparent(traceparent);
    event.set_propagation_tracestate(tracestate);
}

pub(crate) type EventTransformFn = Box<
    dyn FnOnce(Event) -> Pin<Box<dyn Future<Output = Event> + Send + 'static>> + Send + 'static,
>;

pub(crate) type EventObserverFn = Box<dyn FnOnce(&Event) + Send>;

/// Completion receipt for one queued subscriber delivery.
///
/// Unlike [`flush_subscribers`], this receipt waits only for sanitizer and
/// subscriber processing of the event that created it. Events queued later are
/// not part of the wait.
#[doc(hidden)]
pub struct SubscriberDelivery {
    completions: Vec<tokio::sync::oneshot::Receiver<()>>,
}

impl SubscriberDelivery {
    fn completed() -> Self {
        let (completion_tx, completion) = tokio::sync::oneshot::channel();
        let _ = completion_tx.send(());
        Self {
            completions: vec![completion],
        }
    }

    /// Wait for multiple event-specific deliveries with one receipt.
    pub fn combine(deliveries: impl IntoIterator<Item = Option<Self>>) -> Option<Self> {
        let mut deliveries = deliveries.into_iter().flatten();
        let mut first = deliveries.next()?;
        first
            .completions
            .extend(deliveries.flat_map(|delivery| delivery.completions));
        Some(first)
    }

    /// Wait until this event's subscriber delivery is complete.
    ///
    /// Do not call this from a subscriber, event-sanitizer, guardrail, or
    /// intercept callback. Waiting there can create a wait cycle.
    pub async fn wait(self) -> Result<()> {
        let mut result = Ok(());
        for completion in self.completions {
            if let Err(error) = completion.await {
                result = Err(FlowError::Internal(format!(
                    "subscriber delivery completion channel closed: {error}"
                )));
            }
        }
        result
    }
}

mod native {
    use std::cell::{Cell, RefCell};
    use std::collections::HashMap;
    use std::panic::{AssertUnwindSafe, catch_unwind};
    use std::sync::atomic::{AtomicBool, AtomicPtr, AtomicUsize, Ordering};
    use std::sync::mpsc::{self, Receiver, RecvTimeoutError, Sender};
    use std::sync::{Arc, Weak};
    use std::sync::{Mutex, OnceLock};
    use std::time::Duration;

    use futures_util::future::Either;

    use super::*;
    use crate::api::runtime::event_dispatch_diagnostics::{DispatchDiagnostics, Failure};
    #[cfg(test)]
    use crate::api::runtime::scope_stack::current_scope_stack;
    use crate::api::runtime::scope_stack::{
        ScopeStackHandle, capture_thread_scope_stack, restore_thread_scope_stack,
        set_thread_scope_stack, snapshot_scope_stack, trace_context_for_managed_span,
        with_thread_active_event_trace_context,
    };
    use crate::error::FlowError;
    use nemo_relay_diagnostics::Diagnostics;

    pub(super) enum DeliveryCompletion {
        Acknowledge(tokio::sync::oneshot::Sender<()>),
        Observe(EventObserverFn),
    }

    pub(super) enum DispatcherMessage {
        Deliver {
            event: Box<Event>,
            transform: Option<EventTransformFn>,
            injectors: Vec<EventMetadataInjector>,
            sanitizers: Vec<Guardrail<EventSanitizeFn>>,
            subscribers: Vec<EventSubscriberFn>,
            scope_stack: ScopeStackHandle,
            publication_context: Option<PublicationContext>,
            diagnostics: Option<Arc<DispatchDiagnostics>>,
            lineage: Option<PublicationPermit>,
            completion: Option<DeliveryCompletion>,
        },
        Flush {
            done: Sender<()>,
            include_pending: bool,
        },
        RegisterPending {
            lineage: Arc<PublicationLineage>,
        },
        CompletePending {
            permit: PublicationPermit,
        },
        Barrier {
            publications: Receiver<Vec<DispatcherMessage>>,
            lineage: Option<PublicationPermit>,
        },
    }

    pub(crate) struct PublicationLineage {
        outstanding: AtomicUsize,
        queued: AtomicUsize,
        pending_terminal: bool,
        parent: Option<Arc<Self>>,
        generation: usize,
    }

    impl PublicationLineage {
        fn new(pending_terminal: bool) -> Self {
            Self {
                outstanding: AtomicUsize::new(0),
                queued: AtomicUsize::new(0),
                pending_terminal,
                parent: None,
                generation: PROCESS_GENERATION.load(Ordering::Acquire),
            }
        }

        fn in_flight(&self) -> bool {
            self.outstanding.load(Ordering::Acquire) > 0
        }

        fn has_work(&self, include_pending: bool) -> bool {
            if include_pending {
                self.in_flight()
            } else {
                self.queued.load(Ordering::Acquire) > 0
            }
        }

        fn issued_by_this_process(&self) -> bool {
            self.generation == PROCESS_GENERATION.load(Ordering::Acquire)
        }
    }

    impl Default for PublicationLineage {
        fn default() -> Self {
            Self::new(false)
        }
    }

    pub(super) struct PublicationPermit {
        lineage: Arc<PublicationLineage>,
        queued: bool,
        _parent: Option<Box<Self>>,
    }

    impl PublicationPermit {
        pub(super) fn new(lineage: Arc<PublicationLineage>) -> Self {
            let queued = !lineage.pending_terminal;
            Self::acquire(lineage, queued)
        }

        fn acquire(lineage: Arc<PublicationLineage>, queued: bool) -> Self {
            // Ancestors count linked work for full flushes only. Queued-only
            // flushes track each callback lineage from the time it is queued.
            let parent = lineage
                .parent
                .as_ref()
                .map(|parent| Box::new(Self::acquire(Arc::clone(parent), false)));
            lineage.outstanding.fetch_add(1, Ordering::AcqRel);
            Self::from_admitted(lineage, queued, parent)
        }

        fn join(lineage: Arc<PublicationLineage>) -> Option<Self> {
            let queued = !lineage.pending_terminal;
            Self::join_live(lineage, queued)
        }

        fn join_live(lineage: Arc<PublicationLineage>, queued: bool) -> Option<Self> {
            let parent = match &lineage.parent {
                Some(parent) => Some(Box::new(Self::join_live(Arc::clone(parent), false)?)),
                None => None,
            };
            lineage
                .outstanding
                .fetch_update(Ordering::AcqRel, Ordering::Acquire, |outstanding| {
                    (outstanding > 0).then_some(outstanding + 1)
                })
                .ok()?;
            Some(Self::from_admitted(lineage, queued, parent))
        }

        fn from_admitted(
            lineage: Arc<PublicationLineage>,
            queued: bool,
            parent: Option<Box<Self>>,
        ) -> Self {
            if queued {
                lineage.queued.fetch_add(1, Ordering::AcqRel);
            }
            Self {
                lineage,
                queued,
                _parent: parent,
            }
        }

        fn lineage(&self) -> Arc<PublicationLineage> {
            Arc::clone(&self.lineage)
        }
    }

    impl Drop for PublicationPermit {
        fn drop(&mut self) {
            if self.queued {
                self.lineage.queued.fetch_sub(1, Ordering::AcqRel);
            }
            self.lineage.outstanding.fetch_sub(1, Ordering::AcqRel);
        }
    }

    type DispatcherState = Option<std::result::Result<Sender<DispatcherMessage>, String>>;
    type SanitizerRuntimeState = Option<std::result::Result<tokio::runtime::Runtime, String>>;
    type BackgroundPublicationState = Option<std::result::Result<tokio::runtime::Runtime, String>>;

    /// Opaque routing handle for publications emitted on foreign callback threads.
    #[derive(Clone)]
    pub struct PublicationBuffer {
        messages: Arc<Mutex<Option<Vec<DispatcherMessage>>>>,
        lineage: Option<Arc<PublicationLineage>>,
    }

    impl PublicationBuffer {
        fn new(messages: Option<Vec<DispatcherMessage>>) -> Self {
            Self {
                messages: Arc::new(Mutex::new(messages)),
                lineage: direct_publication_lineage(),
            }
        }

        fn enabled() -> Self {
            Self::new(Some(Vec::new()))
        }

        fn push(
            &self,
            message: DispatcherMessage,
        ) -> std::result::Result<(), Box<DispatcherMessage>> {
            let mut messages = self
                .messages
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            match messages.as_mut() {
                Some(messages) => {
                    messages.push(message);
                    Ok(())
                }
                None => Err(Box::new(message)),
            }
        }

        fn take(&self) -> Vec<DispatcherMessage> {
            self.messages
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .take()
                .unwrap_or_default()
        }

        fn is_active(&self) -> bool {
            self.messages
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .is_some()
        }
    }

    struct ProcessState {
        pid: u32,
        diagnostics: Mutex<Option<Arc<DispatchDiagnostics>>>,
        default_diagnostics: OnceLock<Arc<DispatchDiagnostics>>,
        dispatcher: Mutex<DispatcherState>,
        sanitizer_runtime: Mutex<SanitizerRuntimeState>,
        background_publications: Mutex<BackgroundPublicationState>,
        dispatcher_failure_logged: AtomicBool,
        sanitizer_runtime_failure_logged: AtomicBool,
        background_publication_failure_logged: AtomicBool,
    }

    impl ProcessState {
        fn new() -> Self {
            Self {
                pid: std::process::id(),
                diagnostics: Mutex::new(None),
                default_diagnostics: OnceLock::new(),
                dispatcher: Mutex::new(None),
                sanitizer_runtime: Mutex::new(None),
                background_publications: Mutex::new(None),
                dispatcher_failure_logged: AtomicBool::new(false),
                sanitizer_runtime_failure_logged: AtomicBool::new(false),
                background_publication_failure_logged: AtomicBool::new(false),
            }
        }
    }

    // Process states are intentionally never reclaimed after becoming active.
    // A forked child cannot safely drop the inherited state because another
    // vanished parent thread may have held one of its mutexes at fork time.
    static PROCESS_STATE: AtomicPtr<ProcessState> = AtomicPtr::new(std::ptr::null_mut());
    static PROCESS_GENERATION: AtomicUsize = AtomicUsize::new(0);
    thread_local! {
        static IN_DISPATCHER: Cell<bool> = const { Cell::new(false) };
        static ON_PUBLICATION_EXECUTOR: Cell<bool> = const { Cell::new(false) };
        static PREPARED_FORK_STATE: Cell<*mut ProcessState> = const { Cell::new(std::ptr::null_mut()) };
        static THREAD_PUBLICATION_BUFFER: RefCell<Option<PublicationBuffer>> = const { RefCell::new(None) };
        static THREAD_PUBLICATION_LINEAGE: RefCell<Option<Arc<PublicationLineage>>> = const { RefCell::new(None) };
        static THREAD_CONTINUED_LINEAGE: RefCell<Option<Arc<PublicationLineage>>> = const { RefCell::new(None) };
    }
    tokio::task_local! {
        static ASYNC_PUBLICATION_BUFFER: PublicationBuffer;
        static TASK_PUBLICATION_LINEAGE: Arc<PublicationLineage>;
    }

    struct DispatchGuard(bool);
    struct ThreadPublicationBufferGuard(Option<PublicationBuffer>);
    struct ThreadPublicationLineageGuard(Option<Arc<PublicationLineage>>);
    pub(crate) struct ThreadContinuedLineageGuard(Option<Arc<PublicationLineage>>);

    /// A dispatcher reservation retained by an asynchronous operation.
    pub struct AsyncPublication {
        pub(super) sender: Sender<Vec<DispatcherMessage>>,
    }

    pub(crate) struct PendingPublication {
        sender: Sender<DispatcherMessage>,
        permit: Option<PublicationPermit>,
    }

    impl PendingPublication {
        /// Bind terminal events to the pending work that a flush already tracks.
        pub(crate) fn sync_scope<T>(pending: Option<&Self>, publish: impl FnOnce() -> T) -> T {
            match pending.and_then(|pending| pending.permit.as_ref()) {
                Some(permit) => TASK_PUBLICATION_LINEAGE.sync_scope(permit.lineage(), publish),
                None => publish(),
            }
        }

        pub(crate) fn scope<F: Future>(
            pending: Option<&Self>,
            publish: F,
        ) -> impl Future<Output = F::Output> + use<F> {
            match pending.and_then(|pending| pending.permit.as_ref()) {
                Some(permit) => {
                    Either::Left(TASK_PUBLICATION_LINEAGE.scope(permit.lineage(), publish))
                }
                None => Either::Right(publish),
            }
        }
    }

    impl Drop for PendingPublication {
        fn drop(&mut self) {
            let Some(permit) = self.permit.take() else {
                return;
            };
            let _ = self
                .sender
                .send(DispatcherMessage::CompletePending { permit });
        }
    }

    fn process_state() -> &'static ProcessState {
        let mut state = PROCESS_STATE.load(Ordering::Acquire);
        if state.is_null() {
            let fresh = Box::into_raw(Box::new(ProcessState::new()));
            match PROCESS_STATE.compare_exchange(
                std::ptr::null_mut(),
                fresh,
                Ordering::AcqRel,
                Ordering::Acquire,
            ) {
                Ok(_) => state = fresh,
                Err(existing) => {
                    state = existing;
                    unsafe { drop(Box::from_raw(fresh)) };
                }
            }
        }
        unsafe { &*state }
    }

    fn diagnostics_process_state() -> Option<&'static ProcessState> {
        // A forked child inherits process diagnostics and possibly locked mutexes.
        // The existing dispatcher fork reset permits event delivery after fork.
        // Diagnostics contexts require exec before they can be selected again.
        let state = process_state();
        (PROCESS_GENERATION.load(Ordering::Acquire) == 0 && state.pid == std::process::id())
            .then_some(state)
    }

    fn capture_diagnostics() -> Option<Arc<DispatchDiagnostics>> {
        let state = diagnostics_process_state()?;
        let attached = state.diagnostics.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(diagnostics) = attached.as_ref() {
            return diagnostics.enabled().then(|| Arc::clone(diagnostics));
        }
        drop(attached);
        let context = Diagnostics::selected_process_default()?;
        let diagnostics = state
            .default_diagnostics
            .get_or_init(|| Arc::new(DispatchDiagnostics::new(context)));
        diagnostics.enabled().then(|| Arc::clone(diagnostics))
    }

    /// Owns the dispatch diagnostics selection of an active plugin host.
    #[doc(hidden)]
    pub struct DispatchDiagnosticsLease {
        diagnostics: Arc<DispatchDiagnostics>,
    }

    impl Drop for DispatchDiagnosticsLease {
        fn drop(&mut self) {
            let Some(state) = diagnostics_process_state() else {
                return;
            };
            let mut attached = state.diagnostics.lock().unwrap_or_else(|e| e.into_inner());
            if attached
                .as_ref()
                .is_some_and(|current| Arc::ptr_eq(current, &self.diagnostics))
            {
                attached.take();
            }
            drop(attached);
            self.diagnostics.close();
        }
    }

    /// Select dispatch diagnostics for the lifetime of the process's plugin host.
    ///
    /// Delivery captures this selection before it is queued. A disabled host
    /// selection also takes precedence over the standalone process default.
    #[doc(hidden)]
    /// Returns no lease after fork and an error if another selection is active.
    pub fn attach_dispatch_diagnostics(
        context: &Diagnostics,
    ) -> Result<Option<DispatchDiagnosticsLease>> {
        let Some(state) = diagnostics_process_state() else {
            return Ok(None);
        };
        let diagnostics = Arc::new(DispatchDiagnostics::new(context));
        let mut attached = state.diagnostics.lock().unwrap_or_else(|e| e.into_inner());
        if attached.is_some() {
            return Err(FlowError::AlreadyExists(
                "dispatch diagnostics selection".into(),
            ));
        }
        *attached = Some(Arc::clone(&diagnostics));
        Ok(Some(DispatchDiagnosticsLease { diagnostics }))
    }

    impl DispatchGuard {
        fn enter() -> Self {
            Self(IN_DISPATCHER.replace(true))
        }
    }

    impl Drop for DispatchGuard {
        fn drop(&mut self) {
            IN_DISPATCHER.set(self.0);
        }
    }

    impl Drop for ThreadPublicationBufferGuard {
        fn drop(&mut self) {
            THREAD_PUBLICATION_BUFFER.with(|current| {
                current.replace(self.0.take());
            });
        }
    }

    impl Drop for ThreadPublicationLineageGuard {
        fn drop(&mut self) {
            THREAD_PUBLICATION_LINEAGE.with(|current| {
                current.replace(self.0.take());
            });
        }
    }

    impl Drop for ThreadContinuedLineageGuard {
        fn drop(&mut self) {
            THREAD_CONTINUED_LINEAGE.with(|current| {
                current.replace(self.0.take());
            });
        }
    }

    pub(crate) fn current_publication_lineage() -> Option<Arc<PublicationLineage>> {
        direct_publication_lineage()
            .or_else(|| continued_publication_lineage().filter(|lineage| lineage.in_flight()))
    }

    fn current_publication_permit() -> Option<PublicationPermit> {
        direct_publication_lineage()
            .map(PublicationPermit::new)
            .or_else(|| continued_publication_lineage().and_then(PublicationPermit::join))
    }

    fn continued_publication_lineage() -> Option<Arc<PublicationLineage>> {
        match task_lineage() {
            TaskLineage::Bound(lineage) => lineage,
            TaskLineage::Unbound => {
                THREAD_CONTINUED_LINEAGE.with(|lineage| lineage.borrow().clone())
            }
        }
        .filter(|lineage| lineage.issued_by_this_process())
    }

    fn direct_publication_lineage() -> Option<Arc<PublicationLineage>> {
        ASYNC_PUBLICATION_BUFFER
            .try_with(|buffer| buffer.lineage.clone())
            .ok()
            .flatten()
            .or_else(|| {
                THREAD_PUBLICATION_BUFFER.with(|buffer| {
                    buffer
                        .borrow()
                        .as_ref()
                        .and_then(|buffer| buffer.lineage.clone())
                })
            })
            .or_else(|| TASK_PUBLICATION_LINEAGE.try_with(Arc::clone).ok())
            .or_else(|| THREAD_PUBLICATION_LINEAGE.with(|lineage| lineage.borrow().clone()))
    }

    fn with_publication_lineage<T>(lineage: Arc<PublicationLineage>, f: impl FnOnce() -> T) -> T {
        let previous = THREAD_PUBLICATION_LINEAGE.with(|current| current.replace(Some(lineage)));
        let _guard = ThreadPublicationLineageGuard(previous);
        f()
    }

    fn attach_publication_lineage(
        message: &mut DispatcherMessage,
        inherited: Option<&Arc<PublicationLineage>>,
    ) -> Arc<PublicationLineage> {
        if let DispatcherMessage::Deliver {
            lineage: Some(permit),
            ..
        }
        | DispatcherMessage::Barrier {
            lineage: Some(permit),
            ..
        } = message
        {
            return permit.lineage();
        }
        let admitted = inherited
            .cloned()
            .map(PublicationPermit::new)
            .or_else(current_publication_permit)
            .unwrap_or_else(|| PublicationPermit::new(Arc::default()));
        let current = admitted.lineage();
        match message {
            DispatcherMessage::Deliver { lineage, .. }
            | DispatcherMessage::Barrier { lineage, .. } => {
                *lineage = Some(admitted);
                current
            }
            DispatcherMessage::Flush { .. }
            | DispatcherMessage::RegisterPending { .. }
            | DispatcherMessage::CompletePending { .. } => current,
        }
    }

    fn immutable_scope_stack(scope_stack: &ScopeStackHandle) -> Option<ScopeStackHandle> {
        match snapshot_scope_stack(scope_stack) {
            Ok(scope_stack) => Some(scope_stack),
            Err(error) => {
                log::error!(
                    target: "nemo_relay.runtime",
                    event = "subscriber_scope_snapshot_failed";
                    "Queued publication could not snapshot its emitting scope stack: {error}"
                );
                None
            }
        }
    }

    #[cfg(test)]
    pub(super) fn block_on_sanitizer_future<F: Future>(
        future: F,
    ) -> std::result::Result<F::Output, String> {
        let mut runtime = process_state()
            .sanitizer_runtime
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let runtime = runtime.get_or_insert_with(build_sanitizer_runtime);
        runtime
            .as_ref()
            .map(|runtime| runtime.block_on(future))
            .map_err(Clone::clone)
    }

    fn build_sanitizer_runtime() -> std::result::Result<tokio::runtime::Runtime, String> {
        tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .map_err(|error| error.to_string())
    }

    fn build_sanitizer_invocation_runtime() -> std::result::Result<tokio::runtime::Runtime, String>
    {
        let runtime = process_state()
            .sanitizer_runtime
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        if let Some(Err(error)) = runtime.as_ref() {
            return Err(error.clone());
        }
        drop(runtime);
        build_sanitizer_runtime()
    }

    /// Reuse drivers across one event's middleware stages, but never across events.
    /// Shutting down without waiting cancels detached async tasks and lets detached
    /// blocking work finish without stalling subscriber delivery.
    #[derive(Default)]
    struct EventMiddlewareRuntime(Option<std::result::Result<tokio::runtime::Runtime, String>>);

    impl EventMiddlewareRuntime {
        fn get(&mut self) -> std::result::Result<&tokio::runtime::Runtime, String> {
            self.0
                .get_or_insert_with(build_sanitizer_invocation_runtime)
                .as_ref()
                .map_err(Clone::clone)
        }
    }

    impl Drop for EventMiddlewareRuntime {
        fn drop(&mut self) {
            if let Some(Ok(runtime)) = self.0.take() {
                runtime.shutdown_background();
            }
        }
    }

    fn start_background_publication_executor()
    -> std::result::Result<tokio::runtime::Runtime, String> {
        // One worker keeps finalization serial while a blocking flush can hand it off.
        tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .thread_name("nemo-relay-background-publication")
            .on_thread_start(|| ON_PUBLICATION_EXECUTOR.with(|flag| flag.set(true)))
            .enable_all()
            .build()
            .map_err(|error| error.to_string())
    }

    pub(super) fn spawn_background_publication<F>(future: F) -> bool
    where
        F: Future<Output = ()> + Send + 'static,
    {
        let state = process_state();
        let mut executor = state
            .background_publications
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        match executor.get_or_insert_with(start_background_publication_executor) {
            Ok(runtime) => {
                runtime.spawn(future);
                true
            }
            Err(error)
                if !state
                    .background_publication_failure_logged
                    .swap(true, Ordering::AcqRel) =>
            {
                log::error!(
                    target: "nemo_relay.runtime",
                    event = "background_publication_executor_failed";
                    "Background publication executor failed to start: {error}"
                );
                false
            }
            Err(_) => false,
        }
    }

    #[cfg(test)]
    pub(super) fn dispatch_event(event: &Event, subscribers: &[EventSubscriberFn]) -> bool {
        if subscribers.is_empty() {
            return true;
        }
        let Some(scope_stack) = immutable_scope_stack(&current_scope_stack()) else {
            return false;
        };
        let mut event = event.clone();
        event.set_propagation_root_uuid(
            scope_stack
                .read()
                .ok()
                .and_then(|stack| stack.event_propagation_root_uuid()),
        );
        event.set_propagation_parent_uuid(
            scope_stack
                .read()
                .ok()
                .and_then(|stack| stack.event_propagation_parent_uuid()),
        );
        set_event_w3c_context(&mut event, &scope_stack);
        let message = DispatcherMessage::Deliver {
            event: Box::new(event),
            transform: None,
            injectors: snapshot_event_metadata_injectors(&scope_stack),
            sanitizers: Vec::new(),
            subscribers: subscribers.to_vec(),
            scope_stack,
            publication_context: current_publication_context(),
            diagnostics: capture_diagnostics(),
            lineage: None,
            completion: None,
        };
        send_dispatch_message(message)
    }

    pub(super) fn dispatch_sanitized_event(
        mut event: Event,
        sanitizers: Vec<Guardrail<EventSanitizeFn>>,
        subscribers: &[EventSubscriberFn],
        scope_stack: ScopeStackHandle,
    ) -> bool {
        if subscribers.is_empty() {
            return true;
        }
        let Some(scope_stack) = immutable_scope_stack(&scope_stack) else {
            return false;
        };
        event.set_propagation_root_uuid(
            scope_stack
                .read()
                .ok()
                .and_then(|stack| stack.event_propagation_root_uuid()),
        );
        event.set_propagation_parent_uuid(
            scope_stack
                .read()
                .ok()
                .and_then(|stack| stack.event_propagation_parent_uuid()),
        );
        set_event_w3c_context(&mut event, &scope_stack);
        let injectors = snapshot_event_metadata_injectors(&scope_stack);
        let message = DispatcherMessage::Deliver {
            event: Box::new(event),
            transform: None,
            injectors,
            sanitizers,
            subscribers: subscribers.to_vec(),
            scope_stack,
            publication_context: current_publication_context(),
            diagnostics: capture_diagnostics(),
            lineage: None,
            completion: None,
        };
        enqueue_dispatch_message(message)
    }

    pub(super) fn dispatch_sanitized_event_with_delivery(
        mut event: Event,
        transform: Option<EventTransformFn>,
        sanitizers: Vec<Guardrail<EventSanitizeFn>>,
        subscribers: &[EventSubscriberFn],
        scope_stack: ScopeStackHandle,
    ) -> Result<SubscriberDelivery> {
        // A transform can publish events with their own subscribers.
        if subscribers.is_empty() && transform.is_none() {
            return Ok(SubscriberDelivery::completed());
        }
        let Some(scope_stack) = immutable_scope_stack(&scope_stack) else {
            return Err(FlowError::Internal(
                "failed to snapshot scope stack for subscriber delivery".into(),
            ));
        };
        event.set_propagation_root_uuid(
            scope_stack
                .read()
                .ok()
                .and_then(|stack| stack.event_propagation_root_uuid()),
        );
        event.set_propagation_parent_uuid(
            scope_stack
                .read()
                .ok()
                .and_then(|stack| stack.event_propagation_parent_uuid()),
        );
        set_event_w3c_context(&mut event, &scope_stack);
        let injectors = snapshot_event_metadata_injectors(&scope_stack);
        let (completion_tx, completion) = tokio::sync::oneshot::channel();
        let message = DispatcherMessage::Deliver {
            event: Box::new(event),
            transform,
            injectors,
            sanitizers,
            subscribers: subscribers.to_vec(),
            scope_stack,
            publication_context: current_publication_context(),
            diagnostics: capture_diagnostics(),
            lineage: None,
            completion: Some(DeliveryCompletion::Acknowledge(completion_tx)),
        };
        if !enqueue_dispatch_message(message) {
            return Err(FlowError::Internal(
                "failed to queue tracked subscriber delivery".into(),
            ));
        }
        Ok(SubscriberDelivery {
            completions: vec![completion],
        })
    }

    pub(super) fn dispatch_reserved_sanitized_event(
        mut event: Event,
        sanitizers: Vec<Guardrail<EventSanitizeFn>>,
        subscribers: &[EventSubscriberFn],
        scope_stack: ScopeStackHandle,
        observer: Option<EventObserverFn>,
    ) -> bool {
        if subscribers.is_empty() && observer.is_none() {
            return true;
        }
        let Some(scope_stack) = immutable_scope_stack(&scope_stack) else {
            return false;
        };
        event.set_propagation_root_uuid(
            scope_stack
                .read()
                .ok()
                .and_then(|stack| stack.event_propagation_root_uuid()),
        );
        event.set_propagation_parent_uuid(
            scope_stack
                .read()
                .ok()
                .and_then(|stack| stack.event_propagation_parent_uuid()),
        );
        set_event_w3c_context(&mut event, &scope_stack);
        let injectors = snapshot_event_metadata_injectors(&scope_stack);
        let message = DispatcherMessage::Deliver {
            event: Box::new(event),
            transform: None,
            injectors,
            sanitizers,
            subscribers: subscribers.to_vec(),
            scope_stack,
            publication_context: current_publication_context(),
            diagnostics: capture_diagnostics(),
            lineage: None,
            completion: observer.map(DeliveryCompletion::Observe),
        };
        enqueue_dispatch_message(message)
    }

    pub(super) fn dispatch_transformed_event(
        mut event: Event,
        transform: EventTransformFn,
        sanitizers: Vec<Guardrail<EventSanitizeFn>>,
        subscribers: &[EventSubscriberFn],
        scope_stack: ScopeStackHandle,
        observer: Option<EventObserverFn>,
    ) -> bool {
        let Some(scope_stack) = immutable_scope_stack(&scope_stack) else {
            return false;
        };
        event.set_propagation_root_uuid(
            scope_stack
                .read()
                .ok()
                .and_then(|stack| stack.event_propagation_root_uuid()),
        );
        event.set_propagation_parent_uuid(
            scope_stack
                .read()
                .ok()
                .and_then(|stack| stack.event_propagation_parent_uuid()),
        );
        set_event_w3c_context(&mut event, &scope_stack);
        let injectors = snapshot_event_metadata_injectors(&scope_stack);
        let message = DispatcherMessage::Deliver {
            event: Box::new(event),
            transform: Some(transform),
            injectors,
            sanitizers,
            subscribers: subscribers.to_vec(),
            scope_stack,
            publication_context: current_publication_context(),
            diagnostics: capture_diagnostics(),
            lineage: None,
            completion: observer.map(DeliveryCompletion::Observe),
        };
        enqueue_dispatch_message(message)
    }

    /// Reserve a FIFO position for publications produced by an async task.
    /// A later flush waits for the task and drains its buffered publications
    /// at the reserved position before acknowledging the flush.
    pub(super) fn register_async_publication() -> Option<AsyncPublication> {
        let (publication_tx, publication_rx) = mpsc::channel();
        enqueue_dispatch_message(DispatcherMessage::Barrier {
            publications: publication_rx,
            lineage: None,
        })
        .then_some(AsyncPublication {
            sender: publication_tx,
        })
    }

    /// Track asynchronous work without blocking unrelated dispatcher delivery.
    ///
    /// A flush observed after this registration waits until the returned handle
    /// is dropped. Dropping the handle queues completion behind any terminal
    /// publications sent by that work.
    pub(super) fn register_pending_publication() -> Option<PendingPublication> {
        let sender = dispatcher_sender().ok()?;
        let parent = current_publication_permit();
        let lineage = Arc::new(PublicationLineage {
            parent: parent.as_ref().map(PublicationPermit::lineage),
            ..PublicationLineage::new(true)
        });
        let permit = PublicationPermit::new(Arc::clone(&lineage));
        drop(parent);
        sender
            .send(DispatcherMessage::RegisterPending { lineage })
            .ok()?;
        Some(PendingPublication {
            sender,
            permit: Some(permit),
        })
    }

    pub(super) fn retain_current_publication() -> Option<PendingPublication> {
        let lineage = direct_publication_lineage()?;
        // Deferred exporter work stays attached to the terminal publication.
        // A queued-only flush waits for callbacks, then teardown drains exporters.
        let lineage = lineage
            .parent
            .as_ref()
            .filter(|parent| parent.pending_terminal)
            .cloned()
            .unwrap_or(lineage);
        Some(PendingPublication {
            sender: dispatcher_sender().ok()?,
            permit: Some(PublicationPermit::new(lineage)),
        })
    }

    pub(super) fn with_pending_publication<F: Future>(
        pending: Option<PendingPublication>,
        future: F,
    ) -> impl Future<Output = F::Output> {
        PendingPublication::scope(pending.as_ref(), future).map(move |output| {
            drop(pending);
            output
        })
    }

    fn flush_subscribers_inner(include_pending: bool, started: Option<Sender<()>>) -> Result<()> {
        if in_dispatcher_callback() {
            return Ok(());
        }
        let sender = {
            let dispatcher = process_state()
                .dispatcher
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            let Some(sender_result) = dispatcher.as_ref() else {
                return Ok(());
            };
            sender_result
                .as_ref()
                .map_err(|error| FlowError::Internal(error.clone()))?
                .clone()
        };
        // A pending publication's own work must not wait on unfinished terminal publications.
        let include_pending = include_pending
            && !current_publication_lineage().is_some_and(|lineage| lineage.pending_terminal);
        let (done_tx, done_rx) = mpsc::channel();
        sender
            .send(DispatcherMessage::Flush {
                done: done_tx,
                include_pending,
            })
            .map_err(|error| {
                FlowError::Internal(format!("failed to queue subscriber flush: {error}"))
            })?;
        if let Some(started) = started {
            let _ = started.send(());
        }
        let acknowledged = if ON_PUBLICATION_EXECUTOR.with(Cell::get) {
            // The publications this flush waits on may need the executor.
            tokio::task::block_in_place(|| done_rx.recv())
        } else {
            done_rx.recv()
        };
        acknowledged
            .map_err(|error| FlowError::Internal(format!("subscriber flush failed: {error}")))?;
        Ok(())
    }

    pub(super) fn flush_subscribers() -> Result<()> {
        flush_subscribers_inner(true, None)
    }

    pub(super) fn flush_subscribers_with_started_signal(started: Sender<()>) -> Result<()> {
        flush_subscribers_inner(true, Some(started))
    }

    pub(super) fn flush_queued_subscribers() -> Result<()> {
        flush_subscribers_inner(false, None)
    }

    pub(super) fn in_dispatcher_callback() -> bool {
        IN_DISPATCHER.with(Cell::get)
            || ASYNC_PUBLICATION_BUFFER.try_with(|_| ()).is_ok()
            || THREAD_PUBLICATION_BUFFER.with(|buffer| {
                buffer
                    .borrow()
                    .as_ref()
                    .is_some_and(PublicationBuffer::is_active)
            })
    }

    pub(super) fn capture_nested_publication_buffer() -> Option<PublicationBuffer> {
        ASYNC_PUBLICATION_BUFFER
            .try_with(Clone::clone)
            .ok()
            .filter(PublicationBuffer::is_active)
            .or_else(|| {
                THREAD_PUBLICATION_BUFFER
                    .with(|buffer| buffer.borrow().clone())
                    .filter(PublicationBuffer::is_active)
            })
    }

    pub(super) fn with_nested_publication_buffer<T>(
        buffer: Option<PublicationBuffer>,
        f: impl FnOnce() -> T,
    ) -> T {
        let previous = THREAD_PUBLICATION_BUFFER.with(|current| current.replace(buffer));
        let _guard = ThreadPublicationBufferGuard(previous);
        f()
    }

    pub(super) fn enter_thread_publication_buffer(buffer: Option<PublicationBuffer>) -> impl Drop {
        ThreadPublicationBufferGuard(
            THREAD_PUBLICATION_BUFFER.with(|current| current.replace(buffer)),
        )
    }

    pub(super) fn sync_thread_publication_buffer(buffer: Option<PublicationBuffer>) {
        THREAD_PUBLICATION_BUFFER.with(|current| {
            current.replace(buffer);
        });
    }

    pub(super) fn with_task_nested_publication_buffer<F: Future>(
        buffer: Option<PublicationBuffer>,
        future: F,
    ) -> impl Future<Output = F::Output> {
        match buffer {
            Some(buffer) => Either::Left(ASYNC_PUBLICATION_BUFFER.scope(buffer, future)),
            None => Either::Right(future),
        }
    }

    pub(crate) fn enter_thread_continued_lineage(
        lineage: Option<Arc<PublicationLineage>>,
    ) -> ThreadContinuedLineageGuard {
        ThreadContinuedLineageGuard(
            THREAD_CONTINUED_LINEAGE.with(|current| current.replace(lineage)),
        )
    }

    pub(crate) fn sync_thread_continued_lineage(lineage: Option<Arc<PublicationLineage>>) {
        THREAD_CONTINUED_LINEAGE.with(|current| {
            current.replace(lineage);
        });
    }

    struct BufferedAsyncPublication {
        buffer: PublicationBuffer,
        publication: Option<AsyncPublication>,
    }

    impl Drop for BufferedAsyncPublication {
        fn drop(&mut self) {
            drop(self.buffer.take());
        }
    }

    pub(super) fn with_async_publication_context<F: Future>(
        publication: Option<AsyncPublication>,
        future: F,
    ) -> impl Future<Output = F::Output> {
        lazy(|_| ASYNC_PUBLICATION_BUFFER.try_with(|_| ()).is_ok()).then(move |nested| {
            if nested {
                Either::Left(future.map(move |output| {
                    drop(publication);
                    output
                }))
            } else {
                let buffered = BufferedAsyncPublication {
                    buffer: PublicationBuffer::new(publication.as_ref().map(|_| Vec::new())),
                    publication,
                };
                Either::Right(
                    ASYNC_PUBLICATION_BUFFER
                        .scope(buffered.buffer.clone(), future)
                        .map(move |output| {
                            if let Some(publication) = &buffered.publication {
                                let _ = publication.sender.send(buffered.buffer.take());
                            }
                            output
                        }),
                )
            }
        })
    }

    pub(super) fn dispatcher_sender() -> std::result::Result<Sender<DispatcherMessage>, String> {
        dispatcher_sender_with_diagnostics(process_state(), capture_diagnostics().as_deref())
    }

    fn dispatcher_sender_with_diagnostics(
        state: &ProcessState,
        diagnostics: Option<&DispatchDiagnostics>,
    ) -> std::result::Result<Sender<DispatcherMessage>, String> {
        let sender = state
            .dispatcher
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .get_or_insert_with(start_dispatcher)
            .clone();
        if sender.is_err()
            && let Some(diagnostics) = diagnostics
        {
            diagnostics.record(Failure::Start);
        }
        sender
    }

    fn send_dispatch_message(message: DispatcherMessage) -> bool {
        submit_dispatch_message(process_state(), message)
    }

    fn submit_dispatch_message(state: &ProcessState, mut message: DispatcherMessage) -> bool {
        attach_publication_lineage(&mut message, None);
        let (event, diagnostics) = match &message {
            DispatcherMessage::Deliver { diagnostics, .. } => (true, diagnostics.clone()),
            _ => (false, capture_diagnostics()),
        };
        let sender = dispatcher_sender_with_diagnostics(state, diagnostics.as_deref());
        let send = sender.map(|sender| sender.send(message).is_ok());
        if let Some(diagnostics) = &diagnostics
            && event
        {
            match &send {
                Ok(true) => {}
                Ok(false) => diagnostics.record(Failure::EnqueueDisconnected),
                Err(_) => diagnostics.record(Failure::EnqueueDispatcherUnavailable),
            }
        }
        match send {
            Ok(true) => true,
            Ok(false) => {
                log::warn!(
                    target: "nemo_relay.runtime",
                    event = "subscriber_event_dropped",
                    reason = "dispatcher_disconnected";
                    "Subscriber event was dropped because the dispatcher stopped"
                );
                false
            }
            Err(error) if !state.dispatcher_failure_logged.swap(true, Ordering::AcqRel) => {
                log::error!(
                    target: "nemo_relay.runtime",
                    event = "subscriber_dispatcher_failed";
                    "Subscriber dispatcher failed to start: {error}"
                );
                false
            }
            Err(_) => false,
        }
    }

    pub(super) fn enqueue_dispatch_message(mut message: DispatcherMessage) -> bool {
        attach_publication_lineage(&mut message, None);
        let message = if let Ok(buffer) = ASYNC_PUBLICATION_BUFFER.try_with(Clone::clone) {
            match buffer.push(message) {
                Ok(()) => return true,
                Err(message) => *message,
            }
        } else {
            message
        };
        let message = if let Some(buffer) =
            THREAD_PUBLICATION_BUFFER.with(|buffer| buffer.borrow().clone())
        {
            match buffer.push(message) {
                Ok(()) => return true,
                Err(message) => *message,
            }
        } else {
            message
        };
        send_dispatch_message(message)
    }

    fn start_dispatcher() -> std::result::Result<Sender<DispatcherMessage>, String> {
        let (tx, rx) = mpsc::channel::<DispatcherMessage>();
        let sender = std::thread::Builder::new()
            .name("nemo-relay-subscriber-dispatcher".into())
            .spawn(move || run_dispatcher(rx))
            .map(|_| tx)
            .map_err(|error| error.to_string());
        if sender.is_ok() {
            log::info!(
                target: "nemo_relay.runtime",
                event = "subscriber_dispatcher_started";
                "Subscriber dispatcher started"
            );
        }
        sender
    }

    pub(super) struct PendingFlush {
        pub(super) done: Sender<()>,
        pub(super) lineages: Vec<Arc<PublicationLineage>>,
    }

    #[derive(Default)]
    pub(super) struct PendingFlushes {
        pub(super) full: Vec<PendingFlush>,
        queued_only: Vec<PendingFlush>,
    }

    type FlushQueue = Arc<Mutex<PendingFlushes>>;
    type WeakSubscriber = Weak<dyn Fn(&Event) + Send + Sync>;

    struct SubscriberWorker {
        _callback: WeakSubscriber,
        sender: Arc<Mutex<Option<Sender<SubscriberWork>>>>,
    }

    impl SubscriberWorker {
        fn start(
            work: SubscriberWork,
        ) -> std::result::Result<Self, (std::io::Error, SubscriberWork)> {
            let callback = Arc::downgrade(work.callback.as_ref().expect("subscriber callback"));
            let (sender, receiver) = mpsc::channel::<SubscriberWork>();
            let sender = Arc::new(Mutex::new(Some(sender)));
            let worker_sender = Arc::clone(&sender);
            let thread = std::thread::Builder::new()
                .name("nemo-relay-subscriber".into())
                .spawn(move || {
                    // Wait for the initial delivery before the idle timer starts.
                    let Ok(first) = receiver.recv() else { return };
                    first.run();
                    loop {
                        let work = match receiver.recv_timeout(Duration::from_secs(1)) {
                            Ok(work) => work,
                            Err(RecvTimeoutError::Timeout) => {
                                // Check for work under the same lock used to enqueue.
                                // A send either reaches this worker or starts a new one.
                                let mut sender = worker_sender
                                    .lock()
                                    .unwrap_or_else(|error| error.into_inner());
                                match receiver.try_recv() {
                                    Ok(work) => work,
                                    Err(_) => {
                                        sender.take();
                                        break;
                                    }
                                }
                            }
                            Err(RecvTimeoutError::Disconnected) => break,
                        };
                        work.run();
                    }
                });
            if let Err(error) = thread {
                return Err((error, work));
            }
            let worker = Self {
                _callback: callback,
                sender,
            };
            worker.send(work).map_err(|work| {
                (
                    std::io::Error::new(
                        std::io::ErrorKind::BrokenPipe,
                        "subscriber worker stopped",
                    ),
                    work,
                )
            })?;
            Ok(worker)
        }

        fn send(&self, work: SubscriberWork) -> std::result::Result<(), SubscriberWork> {
            let sender = self
                .sender
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            match sender.as_ref() {
                Some(sender) => sender.send(work).map_err(|error| error.0),
                None => Err(work),
            }
        }

        fn is_active(&self) -> bool {
            self.sender
                .lock()
                .unwrap_or_else(|error| error.into_inner())
                .is_some()
        }
    }

    // Retain the tracked receipt through callbacks and middleware-buffered
    // descendants. Callback-emitted publications are tracked by flush instead.
    struct DeliveryReceipt {
        done: Option<tokio::sync::oneshot::Sender<()>>,
        parent: Option<Arc<DeliveryReceipt>>,
        failed: AtomicBool,
    }

    impl DeliveryReceipt {
        fn fail(&self) {
            let mut receipt = Some(self);
            while let Some(current) = receipt {
                current.failed.store(true, Ordering::Relaxed);
                receipt = current.parent.as_deref();
            }
        }
    }

    impl Drop for DeliveryReceipt {
        fn drop(&mut self) {
            if !self.failed.load(Ordering::Relaxed)
                && let Some(done) = self.done.take()
            {
                let _ = done.send(());
            }
        }
    }

    struct SubscriberEvent {
        diagnostics: Option<Arc<DispatchDiagnostics>>,
        event: Event,
        scope_stack: Option<ScopeStackHandle>,
        completion: SubscriberEventCompletion,
    }

    impl Drop for SubscriberEvent {
        fn drop(&mut self) {
            // Either thread can own the last reference. Drop registrations with
            // re-entry blocked, before releasing the receipt and flush permits.
            let _guard = DispatchGuard::enter();
            clean_up_subscriber(|| {
                if let Some(permit) = &self.completion.permit {
                    with_publication_lineage(permit.lineage(), || drop(self.scope_stack.take()));
                } else {
                    drop(self.scope_stack.take());
                }
            });
        }
    }

    fn clean_up_subscriber(cleanup: impl FnOnce()) {
        if let Err(payload) = catch_unwind(AssertUnwindSafe(cleanup)) {
            // Panic payloads can also panic when dropped.
            if let Err(payload) = catch_unwind(AssertUnwindSafe(|| drop(payload))) {
                std::mem::forget(payload);
            }
            log::error!(
                target: "nemo_relay.runtime",
                event = "subscriber_cleanup_panicked";
                "Event subscriber cleanup panicked"
            );
        }
    }

    struct SubscriberEventCompletion {
        receipt: Option<Arc<DeliveryReceipt>>,
        permit: Option<PublicationPermit>,
        flushes: FlushQueue,
    }

    impl Drop for SubscriberEventCompletion {
        fn drop(&mut self) {
            drop(self.receipt.take());
            drop(self.permit.take());
            // A later publication barrier can block the dispatcher.
            // Finish earlier flushes here without waiting for it to receive a message.
            complete_ready_flushes(&self.flushes);
        }
    }

    struct SubscriberWork {
        callback: Option<EventSubscriberFn>,
        delivery: Arc<SubscriberEvent>,
        attempted: bool,
    }

    impl Drop for SubscriberWork {
        fn drop(&mut self) {
            let _guard = DispatchGuard::enter();
            if !self.attempted
                && let Some(receipt) = &self.delivery.completion.receipt
            {
                receipt.fail();
            }
            clean_up_subscriber(|| drop(self.callback.take()));
        }
    }

    impl SubscriberWork {
        fn new(callback: EventSubscriberFn, delivery: &Arc<SubscriberEvent>) -> Self {
            Self {
                callback: Some(callback),
                delivery: Arc::clone(delivery),
                attempted: false,
            }
        }

        fn run(mut self) {
            let _dispatch_guard = DispatchGuard::enter();
            let delivery = &self.delivery;
            let Some(scope_stack) = immutable_scope_stack(
                delivery
                    .scope_stack
                    .as_ref()
                    .expect("subscriber scope stack"),
            ) else {
                return;
            };
            let previous_scope_stack = capture_thread_scope_stack();
            set_thread_scope_stack(scope_stack);
            let event = &delivery.event;
            let callback = self.callback.take().expect("subscriber callback");
            let invoke = || {
                let result = catch_unwind(AssertUnwindSafe(|| callback(event)));
                self.attempted = true;
                if let Err(payload) = result {
                    if let Some(diagnostics) = &delivery.diagnostics {
                        diagnostics.record(Failure::SubscriberPanic);
                    }
                    // Panic payloads can run user code when dropped.
                    if let Err(payload) = catch_unwind(AssertUnwindSafe(|| drop(payload))) {
                        std::mem::forget(payload);
                    }
                    log::error!(
                        target: "nemo_relay.runtime",
                        event = "subscriber_callback_panicked";
                        "Event subscriber callback panicked"
                    );
                }
                clean_up_subscriber(|| drop(callback));
            };
            with_publication_lineage(
                delivery
                    .completion
                    .permit
                    .as_ref()
                    .expect("subscriber publication permit")
                    .lineage(),
                || {
                    if event.scope_type() == Some(crate::api::scope::ScopeType::Tool) {
                        // Derived marks inherit the observed tool even after it closes.
                        let trace_context =
                            trace_context_for_managed_span(event.uuid(), event.parent_uuid()).ok();
                        with_thread_active_event_trace_context(event.uuid(), trace_context, invoke);
                    } else {
                        invoke();
                    }
                    clean_up_subscriber(|| restore_thread_scope_stack(previous_scope_stack));
                },
            );
        }
    }

    #[derive(Default)]
    pub(super) struct DispatcherLoopState {
        pub(super) active_lineages: Vec<Weak<PublicationLineage>>,
        pub(super) pending_flushes: FlushQueue,
        workers: HashMap<usize, SubscriberWorker>,
    }

    impl DispatcherLoopState {
        fn register(&mut self, lineage: &Arc<PublicationLineage>) {
            if !self.active_lineages.iter().any(|active| {
                active
                    .upgrade()
                    .is_some_and(|active| Arc::ptr_eq(&active, lineage))
            }) {
                self.active_lineages.push(Arc::downgrade(lineage));
            }
        }

        pub(super) fn defer_or_complete_flush(&mut self, done: Sender<()>, include_pending: bool) {
            let lineages = self
                .active_lineages
                .iter()
                .filter_map(Weak::upgrade)
                .filter(|lineage| lineage.has_work(include_pending))
                .collect::<Vec<_>>();
            let mut flushes = self
                .pending_flushes
                .lock()
                .unwrap_or_else(|error| error.into_inner());
            let queue = if include_pending {
                &mut flushes.full
            } else {
                &mut flushes.queued_only
            };
            queue.push(PendingFlush { done, lineages });
            acknowledge_ready_flushes(queue, include_pending);
        }

        pub(super) fn complete_ready_flushes(&mut self) {
            self.active_lineages
                .retain(|lineage| lineage.upgrade().is_some_and(|lineage| lineage.in_flight()));
            complete_ready_flushes(&self.pending_flushes);
        }

        fn enqueue_subscribers(
            &mut self,
            subscribers: Vec<EventSubscriberFn>,
            delivery: Arc<SubscriberEvent>,
        ) {
            let mut fallback = Vec::new();
            for callback in subscribers {
                let key = Arc::as_ptr(&callback).cast::<()>() as usize;
                let mut work = SubscriberWork::new(callback, &delivery);
                if let Some(worker) = self.workers.get(&key) {
                    match worker.send(work) {
                        Ok(()) => continue,
                        Err(unsent) => work = unsent,
                    }
                    self.workers.remove(&key);
                }
                match SubscriberWorker::start(work) {
                    Ok(worker) => {
                        self.workers.insert(key, worker);
                    }
                    Err((error, work)) => {
                        log::error!(
                            target: "nemo_relay.runtime",
                            event = "subscriber_worker_start_failed";
                            "Subscriber worker failed to start: {error}"
                        );
                        fallback.push(work);
                    }
                }
            }
            for work in fallback {
                work.run();
            }
        }
    }

    fn complete_ready_flushes(queue: &FlushQueue) {
        let mut flushes = queue.lock().unwrap_or_else(|error| error.into_inner());
        acknowledge_ready_flushes(&mut flushes.full, true);
        // A queued-only flush can be called by work that a full flush is waiting for.
        acknowledge_ready_flushes(&mut flushes.queued_only, false);
    }

    fn acknowledge_ready_flushes(queue: &mut Vec<PendingFlush>, include_pending: bool) {
        let ready = queue
            .iter()
            .take_while(|flush| {
                !flush
                    .lineages
                    .iter()
                    .any(|lineage| lineage.has_work(include_pending))
            })
            .count();
        for flush in queue.drain(..ready) {
            let _ = flush.done.send(());
        }
    }

    fn run_dispatcher(rx: Receiver<DispatcherMessage>) {
        let mut state = DispatcherLoopState::default();
        while let Ok(message) = rx.recv() {
            handle_message(message, &mut state, None, None);
            state.complete_ready_flushes();
            state.workers.retain(|_, worker| worker.is_active());
        }
    }

    fn handle_message(
        mut message: DispatcherMessage,
        state: &mut DispatcherLoopState,
        inherited: Option<&Arc<PublicationLineage>>,
        receipt: Option<Arc<DeliveryReceipt>>,
    ) {
        let lineage = match message {
            DispatcherMessage::Flush {
                done,
                include_pending,
            } => {
                state.defer_or_complete_flush(done, include_pending);
                return;
            }
            DispatcherMessage::RegisterPending { lineage } => {
                state.register(&lineage);
                return;
            }
            DispatcherMessage::CompletePending { permit } => {
                state.register(&permit.lineage());
                drop(permit);
                return;
            }
            _ => attach_publication_lineage(&mut message, inherited),
        };
        state.register(&lineage);
        match message {
            DispatcherMessage::Deliver {
                event,
                transform,
                injectors,
                sanitizers,
                subscribers,
                scope_stack,
                publication_context,
                diagnostics,
                lineage: permit,
                completion,
            } => {
                let (sanitized, nested_publications) =
                    with_publication_lineage(Arc::clone(&lineage), || {
                        let previous_scope_stack = capture_thread_scope_stack();
                        set_thread_scope_stack(scope_stack.clone());
                        let _dispatch_guard = DispatchGuard::enter();
                        let sanitized = sanitize_event_snapshot_with_diagnostics(
                            *event,
                            transform,
                            injectors,
                            sanitizers,
                            publication_context,
                            diagnostics.as_deref(),
                        );
                        clean_up_subscriber(|| restore_thread_scope_stack(previous_scope_stack));
                        sanitized
                    });
                let receipt = match completion {
                    Some(DeliveryCompletion::Acknowledge(done)) => {
                        Some(Arc::new(DeliveryReceipt {
                            done: Some(done),
                            parent: receipt,
                            failed: AtomicBool::new(false),
                        }))
                    }
                    Some(DeliveryCompletion::Observe(observer)) => {
                        if let Some(event) = sanitized.as_ref() {
                            observer(event);
                        }
                        receipt
                    }
                    None => receipt,
                };
                if let Some(event) = sanitized
                    && !subscribers.is_empty()
                {
                    // Queued-only flushes include these callbacks and their descendants.
                    // Full flushes also follow them through the terminal parent.
                    let callback_lineage = if lineage.pending_terminal {
                        let branch = Arc::new(PublicationLineage {
                            parent: Some(Arc::clone(&lineage)),
                            ..PublicationLineage::default()
                        });
                        state.register(&branch);
                        branch
                    } else {
                        Arc::clone(&lineage)
                    };
                    state.enqueue_subscribers(
                        subscribers,
                        Arc::new(SubscriberEvent {
                            diagnostics,
                            event,
                            scope_stack: Some(scope_stack),
                            completion: SubscriberEventCompletion {
                                receipt: receipt.clone(),
                                permit: Some(PublicationPermit::new(callback_lineage)),
                                flushes: Arc::clone(&state.pending_flushes),
                            },
                        }),
                    );
                } else {
                    let _guard = DispatchGuard::enter();
                    clean_up_subscriber(|| drop(scope_stack));
                    clean_up_subscriber(|| drop(subscribers));
                }
                for publication in nested_publications {
                    handle_message(publication, state, Some(&lineage), receipt.clone());
                }
                drop(receipt);
                drop(permit);
            }
            DispatcherMessage::Barrier {
                publications,
                lineage: permit,
            } => {
                if let Ok(publications) = publications.recv() {
                    for publication in publications {
                        handle_message(publication, state, Some(&lineage), receipt.clone());
                    }
                }
                drop(permit);
            }
            DispatcherMessage::Flush { .. }
            | DispatcherMessage::RegisterPending { .. }
            | DispatcherMessage::CompletePending { .. } => unreachable!(),
        }
        state.complete_ready_flushes();
    }

    fn run_with_nested_publication_buffer<F: Future>(
        runtime: &tokio::runtime::Runtime,
        publication_context: Option<PublicationContext>,
        future: F,
    ) -> (std::thread::Result<F::Output>, Vec<DispatcherMessage>) {
        let buffer = PublicationBuffer::enabled();
        let output = catch_unwind(AssertUnwindSafe(|| {
            with_nested_publication_buffer(Some(buffer.clone()), || {
                with_publication_context(publication_context.clone(), || {
                    runtime.block_on(ASYNC_PUBLICATION_BUFFER.scope(
                        buffer.clone(),
                        with_task_publication(publication_context, None, future),
                    ))
                })
            })
        }));
        (output, buffer.take())
    }

    fn inject_event_metadata_snapshot(
        event: Event,
        injectors: Vec<EventMetadataInjector>,
        publication_context: Option<PublicationContext>,
        middleware_runtime: &mut EventMiddlewareRuntime,
    ) -> (Event, Vec<DispatcherMessage>) {
        if injectors.is_empty() {
            return (event, Vec::new());
        }

        let state = process_state();
        let runtime = match middleware_runtime.get() {
            Ok(runtime) => runtime,
            Err(error) => {
                if !state
                    .sanitizer_runtime_failure_logged
                    .swap(true, Ordering::AcqRel)
                {
                    log::error!(
                        target: "nemo_relay.runtime",
                        event = "event_middleware_runtime_failed";
                        "Event middleware runtime failed: {error}"
                    );
                }
                log::error!(
                    target: "nemo_relay.runtime",
                    event = "event_metadata_injector_runtime_failed";
                    "Event metadata injectors could not run; continuing without injection"
                );
                return (event, Vec::new());
            }
        };

        let fallback = event.clone();
        let (injected, nested_publications) = run_with_nested_publication_buffer(
            runtime,
            publication_context,
            NemoRelayContextState::event_metadata_injection_snapshot_chain(event, &injectors),
        );
        match injected {
            Ok(event) => (event, nested_publications),
            Err(_) => {
                log::error!(
                    target: "nemo_relay.runtime",
                    event = "event_metadata_injector_chain_panicked";
                    "Event metadata injector chain panicked; continuing without injection"
                );
                (fallback, nested_publications)
            }
        }
    }

    #[cfg(test)]
    pub(super) fn sanitize_event_snapshot(
        event: Event,
        transform: Option<EventTransformFn>,
        injectors: Vec<EventMetadataInjector>,
        sanitizers: Vec<Guardrail<EventSanitizeFn>>,
        publication_context: Option<PublicationContext>,
    ) -> (Option<Event>, Vec<DispatcherMessage>) {
        sanitize_event_snapshot_with_diagnostics(
            event,
            transform,
            injectors,
            sanitizers,
            publication_context,
            None,
        )
    }

    /// Apply a transform, metadata injectors, and sanitizers on the dispatcher
    /// thread. A transform failure drops the event because it may be responsible
    /// for inserting the sanitized payload. Injector failures preserve the
    /// original Event. A sanitizer failure clears mutable observability fields.
    /// Stages share a lazy runtime whose shutdown cancels detached async work
    /// before subscriber delivery or the next event.
    pub(super) fn sanitize_event_snapshot_with_diagnostics(
        event: Event,
        transform: Option<EventTransformFn>,
        injectors: Vec<EventMetadataInjector>,
        sanitizers: Vec<Guardrail<EventSanitizeFn>>,
        publication_context: Option<PublicationContext>,
        diagnostics: Option<&DispatchDiagnostics>,
    ) -> (Option<Event>, Vec<DispatcherMessage>) {
        let state = process_state();
        let mut middleware_runtime = EventMiddlewareRuntime::default();
        let propagation_root_uuid = event.propagation_root_uuid();
        let propagation_parent_uuid = event.propagation_parent_uuid();
        let propagation_traceparent = event.propagation_traceparent().map(ToOwned::to_owned);
        let propagation_tracestate = event.propagation_tracestate().map(ToOwned::to_owned);
        let mut approvals = RefCell::new(Vec::new());
        let (mut transformed, mut nested_publications) = match transform {
            Some(transform) => {
                let runtime = match middleware_runtime.get() {
                    Ok(runtime) => runtime,
                    Err(error) => {
                        if !state
                            .sanitizer_runtime_failure_logged
                            .swap(true, Ordering::AcqRel)
                        {
                            log::error!(
                                target: "nemo_relay.runtime",
                                event = "event_sanitizer_runtime_failed";
                                "Event sanitizer runtime failed: {error}"
                            );
                        }
                        if let Some(diagnostics) = diagnostics {
                            diagnostics.record(Failure::TransformRuntimeUnavailable);
                        }
                        log::error!(
                            target: "nemo_relay.runtime",
                            event = "event_transform_runtime_unavailable";
                            "Dropping an event because its required asynchronous transform could not run"
                        );
                        return (None, Vec::new());
                    }
                };
                let mut scoped = std::pin::pin!(
                    APPROVED_PROJECTIONS.scope(approvals, async move { transform(event).await })
                );
                let (transformed, nested_publications) = run_with_nested_publication_buffer(
                    runtime,
                    publication_context.clone(),
                    scoped.as_mut(),
                );
                approvals = scoped.as_mut().take_value().unwrap_or_default();
                match transformed {
                    Ok(event) => (event, nested_publications),
                    Err(_) => {
                        if let Some(diagnostics) = diagnostics {
                            diagnostics.record(Failure::TransformPanic);
                        }
                        log::error!(
                            target: "nemo_relay.runtime",
                            event = "event_transform_panicked";
                            "Event transform panicked; dropping the event"
                        );
                        return (None, nested_publications);
                    }
                }
            }
            None => (event, Vec::new()),
        };
        transformed.set_propagation_root_uuid(propagation_root_uuid);
        transformed.set_propagation_parent_uuid(propagation_parent_uuid);
        transformed.set_propagation_traceparent(propagation_traceparent);
        transformed.set_propagation_tracestate(propagation_tracestate);
        let (injected, injector_publications) = inject_event_metadata_snapshot(
            transformed,
            injectors,
            publication_context.clone(),
            &mut middleware_runtime,
        );
        nested_publications.extend(injector_publications);
        if sanitizers.is_empty() {
            return (Some(injected), nested_publications);
        }
        let runtime = match middleware_runtime.get() {
            Ok(runtime) => runtime,
            Err(error) => {
                if !state
                    .sanitizer_runtime_failure_logged
                    .swap(true, Ordering::AcqRel)
                {
                    log::error!(
                        target: "nemo_relay.runtime",
                        event = "event_sanitizer_runtime_failed";
                        "Event sanitizer runtime failed: {error}"
                    );
                }
                log::error!(
                    target: "nemo_relay.runtime",
                    event = "event_sanitizer_runtime_failed";
                    "Event sanitizers could not run; clearing observability fields before publication"
                );
                let mut cleared = injected;
                cleared.apply_sanitize_fields(EventSanitizeFields::default());
                return (Some(cleared), nested_publications);
            }
        };
        let fallback = injected.clone();
        let (sanitized, sanitizer_publications) = run_with_nested_publication_buffer(
            runtime,
            publication_context,
            APPROVED_PROJECTIONS.scope(
                approvals,
                NemoRelayContextState::event_sanitize_snapshot_chain(injected, &sanitizers),
            ),
        );
        nested_publications.extend(sanitizer_publications);
        let event = match sanitized {
            Ok(event) => Some(event),
            Err(_) => {
                log::error!(
                    target: "nemo_relay.runtime",
                    event = "event_sanitizer_panicked";
                    "Event sanitizer panicked; clearing observability fields"
                );
                let mut cleared = fallback;
                cleared.apply_sanitize_fields(EventSanitizeFields::default());
                Some(cleared)
            }
        };
        (event, nested_publications)
    }

    pub(super) fn prepare_for_fork() {
        // Allocate the child's fresh state before fork. Do not lock active
        // dispatcher state here: a pending Python sanitizer may require the
        // forking event-loop thread to make progress.
        PREPARED_FORK_STATE.with(|prepared| {
            assert!(
                prepared.get().is_null(),
                "subscriber fork preparation is nested"
            );
            prepared.set(Box::into_raw(Box::new(ProcessState::new())));
        });
    }

    pub(super) fn resume_after_fork_parent() {
        PREPARED_FORK_STATE.with(|prepared| {
            let state = prepared.replace(std::ptr::null_mut());
            assert!(
                !state.is_null(),
                "subscriber fork parent hook ran without preparation"
            );
            unsafe { drop(Box::from_raw(state)) };
        });
    }

    pub(super) fn reset_after_fork_child() {
        PREPARED_FORK_STATE.with(|prepared| {
            let state = prepared.replace(std::ptr::null_mut());
            assert!(
                !state.is_null(),
                "subscriber fork child hook ran without preparation"
            );
            PROCESS_STATE.store(state, Ordering::Release);
            PROCESS_GENERATION.fetch_add(1, Ordering::AcqRel);
        });
    }

    #[cfg(test)]
    pub(super) fn set_sanitizer_runtime_failure_for_test(error: Option<&str>) {
        let state = process_state();
        let mut runtime = state
            .sanitizer_runtime
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        *runtime = error.map(|error| Err(error.to_string()));
        state
            .sanitizer_runtime_failure_logged
            .store(false, Ordering::Release);
    }

    #[cfg(test)]
    mod diagnostics_tests {
        include!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/unit/event_dispatch_submission_tests.rs"
        ));
    }
}

#[cfg(test)]
#[path = "../../../tests/unit/subscriber_dispatcher_tests.rs"]
mod tests;

#[doc(hidden)]
pub use native::{DispatchDiagnosticsLease, PublicationBuffer, attach_dispatch_diagnostics};

/// Capture the active nested-publication buffer for a foreign callback thread.
#[doc(hidden)]
pub fn capture_nested_publication_buffer() -> Option<PublicationBuffer> {
    native::capture_nested_publication_buffer()
}

/// Route synchronous publications on a foreign callback thread into the
/// dispatcher invocation that scheduled the callback.
#[doc(hidden)]
pub fn with_nested_publication_buffer<T>(
    buffer: Option<PublicationBuffer>,
    f: impl FnOnce() -> T,
) -> T {
    native::with_nested_publication_buffer(buffer, f)
}

/// Route publications from a foreign async callback task into the dispatcher
/// invocation that scheduled the callback.
#[doc(hidden)]
pub fn with_task_nested_publication_buffer<F: Future>(
    buffer: Option<PublicationBuffer>,
    future: F,
) -> impl Future<Output = F::Output> {
    native::with_task_nested_publication_buffer(buffer, future)
}

/// Synchronize a foreign runtime's current callback publication buffer into
/// Relay's thread-local fallback.
#[doc(hidden)]
pub fn sync_thread_publication_buffer(buffer: Option<PublicationBuffer>) {
    native::sync_thread_publication_buffer(buffer);
}

#[cfg(test)]
pub(crate) fn block_on_sanitizer_future<F: Future>(
    future: F,
) -> std::result::Result<F::Output, String> {
    native::block_on_sanitizer_future(future)
}

/// Queue an event for subscriber delivery.
#[cfg(test)]
pub(crate) fn dispatch_event(event: &Event, subscribers: &[EventSubscriberFn]) -> bool {
    native::dispatch_event(event, subscribers)
}

/// Queue a snapshot for serial event sanitization followed by subscriber
/// delivery. Used by synchronous scope and mark APIs.
pub fn dispatch_sanitized_event(
    event: Event,
    sanitizers: Vec<Guardrail<EventSanitizeFn>>,
    subscribers: &[EventSubscriberFn],
    scope_stack: ScopeStackHandle,
) -> bool {
    native::dispatch_sanitized_event(event, sanitizers, subscribers, scope_stack)
}

pub(crate) fn dispatch_sanitized_event_with_delivery(
    event: Event,
    transform: Option<EventTransformFn>,
    sanitizers: Vec<Guardrail<EventSanitizeFn>>,
    subscribers: &[EventSubscriberFn],
    scope_stack: ScopeStackHandle,
) -> Result<SubscriberDelivery> {
    native::dispatch_sanitized_event_with_delivery(
        event,
        transform,
        sanitizers,
        subscribers,
        scope_stack,
    )
}

/// Publish a stream-finalization event at its reserved FIFO position.
pub(crate) fn dispatch_reserved_sanitized_event(
    event: Event,
    sanitizers: Vec<Guardrail<EventSanitizeFn>>,
    subscribers: &[EventSubscriberFn],
    scope_stack: ScopeStackHandle,
    observer: Option<EventObserverFn>,
) -> bool {
    native::dispatch_reserved_sanitized_event(event, sanitizers, subscribers, scope_stack, observer)
}

/// Queue a snapshot for a middleware-specific asynchronous transformation,
/// followed by event sanitization and subscriber delivery.
pub(crate) fn dispatch_transformed_event(
    event: Event,
    transform: EventTransformFn,
    sanitizers: Vec<Guardrail<EventSanitizeFn>>,
    subscribers: &[EventSubscriberFn],
    scope_stack: ScopeStackHandle,
) -> bool {
    dispatch_observed_transformed_event(
        event,
        transform,
        sanitizers,
        subscribers,
        scope_stack,
        None,
    )
}

/// Queue a transform with an optional internal observer of the final sanitized event.
pub(crate) fn dispatch_observed_transformed_event(
    event: Event,
    transform: EventTransformFn,
    sanitizers: Vec<Guardrail<EventSanitizeFn>>,
    subscribers: &[EventSubscriberFn],
    scope_stack: ScopeStackHandle,
    observer: Option<EventObserverFn>,
) -> bool {
    native::dispatch_transformed_event(
        event,
        transform,
        sanitizers,
        subscribers,
        scope_stack,
        observer,
    )
}

/// Register a FIFO barrier for async work that will queue a subscriber event.
///
/// Dropping the returned publication handle releases the barrier, so error
/// paths cannot leave the dispatcher blocked.
pub fn register_async_publication() -> Option<native::AsyncPublication> {
    native::register_async_publication()
}

pub use native::AsyncPublication;
pub(crate) use native::PendingPublication;
pub(crate) use native::{
    PublicationLineage, ThreadContinuedLineageGuard, current_publication_lineage,
    enter_thread_continued_lineage, sync_thread_continued_lineage,
};

/// Register pending asynchronous work that must finish before a later
/// subscriber flush can complete.
///
/// Unlike an async publication barrier, this does not block unrelated
/// dispatcher delivery. Bind terminal publications to this handle before
/// releasing it so pending flushes also wait for their callbacks.
pub(crate) fn register_pending_publication() -> Option<native::PendingPublication> {
    native::register_pending_publication()
}

/// Keep the publication being delivered open for later subscriber flushes.
///
/// A subscriber callback can hand slow work to its own thread and hold this
/// handle until the work ends. The dispatcher moves on to other events, the
/// event's delivery receipt completes normally, and flushes wait for the handle.
/// Returns `None` outside a dispatcher callback.
pub(crate) fn retain_current_publication() -> Option<native::PendingPublication> {
    native::retain_current_publication()
}

/// Capture subscriber flush accounting and scope context for deferred exporter work.
#[doc(hidden)]
pub fn prepare_subscriber_delivery(work: Box<dyn FnOnce() + Send>) -> Box<dyn FnOnce() + Send> {
    let retained = retain_current_publication();
    let scope_stack = crate::api::runtime::current_scope_stack();
    Box::new(move || {
        let _retained = retained;
        crate::api::runtime::with_scope_stack(scope_stack, work);
    })
}

/// Run asynchronous work as part of a registered pending publication and
/// release it when the work completes or is dropped. A flush issued by the
/// work waits for queued publications but not for unfinished terminal
/// publications, including this one.
pub(crate) fn with_pending_publication<F: Future>(
    pending: Option<PendingPublication>,
    future: F,
) -> impl Future<Output = F::Output> {
    native::with_pending_publication(pending, future)
}

/// Run asynchronous middleware as part of an already-registered publication,
/// buffering the finalization publications explicitly assigned to its reserved
/// FIFO position.
///
/// Re-entrant subscriber flushes are no-ops in this context because the
/// publication's FIFO barrier cannot complete until the middleware returns.
pub fn with_async_publication_context<F: Future>(
    publication: Option<native::AsyncPublication>,
    future: F,
) -> impl Future<Output = F::Output> {
    native::with_async_publication_context(publication, future)
}

/// Schedule detached stream-finalization publication on the process-local
/// executor. The executor uses one worker thread and is reset after fork.
pub(crate) fn spawn_background_publication<F>(future: F) -> bool
where
    F: Future<Output = ()> + Send + 'static,
{
    native::spawn_background_publication(future)
}

/// Wait for all queued subscriber callbacks and managed terminal publications
/// registered before this call, including publications emitted transitively by
/// those callbacks.
pub fn flush_subscribers() -> Result<()> {
    native::flush_subscribers()
}

/// Wait for subscriber completion and signal once the flush request has been
/// queued, immediately before waiting for the dispatcher to acknowledge it.
#[doc(hidden)]
pub fn flush_subscribers_with_started_signal(started: std::sync::mpsc::Sender<()>) -> Result<()> {
    native::flush_subscribers_with_started_signal(started)
}

/// Wait only for subscriber publications already queued on the dispatcher.
///
/// Plugin teardown uses this legacy barrier so it can detach registries while
/// managed callbacks from an earlier snapshot remain in flight.
pub fn flush_queued_subscribers() -> Result<()> {
    native::flush_queued_subscribers()
}

/// Acquire process-local dispatcher resources before a Unix `fork`.
#[doc(hidden)]
pub fn prepare_for_fork() {
    native::prepare_for_fork();
}

/// Release process-local dispatcher resources in the parent after a Unix `fork`.
#[doc(hidden)]
pub fn resume_after_fork_parent() {
    native::resume_after_fork_parent();
}

/// Reset and release inherited dispatcher resources in the child after a Unix `fork`.
#[doc(hidden)]
pub fn reset_after_fork_child() {
    native::reset_after_fork_child();
}

/// Return whether the current callback was invoked by queued event publication.
///
/// Bindings use this to make re-entrant flush operations non-blocking while
/// the serial dispatcher is awaiting middleware on another language runtime.
#[doc(hidden)]
#[must_use]
pub fn in_dispatcher_callback() -> bool {
    native::in_dispatcher_callback()
}

// Owned only inside the host library; the aggregate continuation lease is thread-bound.
pub(crate) fn enter_thread_publication_buffer(buffer: Option<PublicationBuffer>) -> impl Drop {
    native::enter_thread_publication_buffer(buffer)
}
