// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Internal task context captured for middleware continuations.

use std::future::Future;
use std::sync::Arc;

use crate::api::optimization::{
    LlmOptimizationRecorder, current_llm_optimization_recorder, scope_llm_optimization_recorder,
};
use crate::api::runtime::scope_stack::{
    AnchoredActiveEvent, ScopeStackHandle, TASK_SCOPE_STACK, W3cTraceContext,
    active_event_trace_context, capture_anchored_active_event, current_context_scope_stack,
    current_scope_stack, rebind_active_event_to_stack, scope_stack_active, snapshot_scope_stack,
    with_anchored_active_event,
};
use crate::api::runtime::scope_stack::{
    install_thread_continuation_context, restore_thread_scope_stack,
};
use crate::api::runtime::subscriber_dispatcher::{
    PublicationBuffer, PublicationContext, PublicationLineage, ThreadContinuedLineageGuard,
    capture_nested_publication_buffer, capture_publication_context, current_publication_lineage,
    enter_thread_continued_lineage, sync_thread_continued_lineage, with_task_continued_lineage,
    with_task_nested_publication_buffer, with_task_publication_context,
};
use crate::error::{FlowError, Result};

/// Opaque Relay task context captured for a middleware `next` continuation.
///
/// This is an internal cross-crate bridge for Relay's language bindings and
/// dynamic-plugin adapters. Its fields intentionally remain private.
#[doc(hidden)]
#[derive(Clone)]
pub struct MiddlewareContinuationContext {
    scope_stack: ScopeStackHandle,
    active_event: Option<AnchoredActiveEvent>,
    active_event_trace_context: Option<W3cTraceContext>,
    publication_context: Option<PublicationContext>,
    publication_buffer: Option<PublicationBuffer>,
    publication_lineage: Option<Arc<PublicationLineage>>,
    optimization_recorder: Option<LlmOptimizationRecorder>,
}

impl MiddlewareContinuationContext {
    /// Capture the Relay task context visible to the current middleware call.
    #[doc(hidden)]
    #[must_use]
    pub fn capture() -> Self {
        Self {
            scope_stack: current_scope_stack(),
            active_event: capture_anchored_active_event(),
            active_event_trace_context: active_event_trace_context(),
            publication_context: capture_publication_context(),
            publication_buffer: capture_nested_publication_buffer(),
            publication_lineage: current_publication_lineage(),
            optimization_recorder: current_llm_optimization_recorder(),
        }
    }

    /// Create an unbound context for a stack without captured execution metadata.
    #[doc(hidden)]
    #[must_use]
    pub fn from_scope_stack(scope_stack: ScopeStackHandle) -> Self {
        Self {
            scope_stack,
            active_event: None,
            active_event_trace_context: None,
            publication_context: None,
            publication_buffer: None,
            publication_lineage: None,
            optimization_recorder: None,
        }
    }

    /// Clone this context with an isolated snapshot of its visible scope stack.
    ///
    /// Execution-intercept continuations use one isolated context per `next`
    /// invocation so concurrent retry or fan-out branches cannot mutate the
    /// same scope stack.
    #[doc(hidden)]
    pub fn isolated(&self) -> Result<Self> {
        self.isolated_with_scope_stack(&self.scope_stack)
    }

    /// Clone this context with an isolated snapshot of `scope_stack`.
    ///
    /// Bindings use this when their own async-local scope selection can differ
    /// from the stack captured when the middleware callback began.
    #[doc(hidden)]
    pub fn isolated_with_scope_stack(&self, scope_stack: &ScopeStackHandle) -> Result<Self> {
        let scope_stack = snapshot_scope_stack(scope_stack)?;
        Ok(Self {
            active_event: self
                .active_event
                .clone()
                .map(|active_event| rebind_active_event_to_stack(active_event, &scope_stack)),
            scope_stack,
            active_event_trace_context: self.active_event_trace_context.clone(),
            publication_context: self.publication_context.clone(),
            publication_buffer: self.publication_buffer.clone(),
            publication_lineage: self.publication_lineage.clone(),
            optimization_recorder: self.optimization_recorder.clone(),
        })
    }

    /// Return the scope stack captured by this continuation.
    pub fn scope_stack(&self) -> ScopeStackHandle {
        self.scope_stack.clone()
    }

    /// Synchronize a captured context into a foreign executor's current thread.
    ///
    /// The binding must capture and restore the previous thread state when its
    /// lexical context ends. Task-local contexts and lexical scope overrides
    /// retain their precedence; no thread guard spans an asynchronous suspension.
    #[doc(hidden)]
    pub fn sync_thread_binding(&self, explicit: bool) {
        install_thread_continuation_context(
            &self.scope_stack,
            self.active_event.clone(),
            self.active_event_trace_context.clone(),
            explicit,
        );
        crate::api::runtime::subscriber_dispatcher::sync_thread_publication_context(
            self.publication_context.clone(),
        );
        crate::api::runtime::subscriber_dispatcher::sync_thread_publication_buffer(
            self.publication_buffer.clone(),
        );
        sync_thread_continued_lineage(self.publication_lineage.clone());
    }

    /// Install this context on a foreign executor thread until the lease drops.
    /// The lease must be restored on the same thread, before returning Pending.
    #[doc(hidden)]
    pub fn enter_thread(&self) -> impl Drop + use<> {
        self.enter_thread_binding(true)
    }

    /// Restore the actual implicit stack without promoting it to an explicit binding.
    #[doc(hidden)]
    pub fn enter_thread_binding(&self, explicit: bool) -> impl Drop + use<> {
        struct Lease {
            previous: Option<crate::api::runtime::ThreadScopeStackBinding>,
            previous_override: Option<ScopeStackHandle>,
            _publication: crate::api::runtime::subscriber_dispatcher::ThreadPublicationContextGuard,
            _buffer: Box<dyn std::any::Any>,
            _lineage: ThreadContinuedLineageGuard,
            _thread: std::marker::PhantomData<std::rc::Rc<()>>,
        }
        impl Drop for Lease {
            /// Restore both the prior thread scope stack and its explicit scope override when the lease ends.
            fn drop(&mut self) {
                if let Some(previous) = self.previous.take() {
                    restore_thread_scope_stack(previous);
                }
                crate::api::runtime::scope_stack::restore_scope_stack_override(
                    self.previous_override.take(),
                );
            }
        }
        Lease {
            previous_override: {
                let previous = crate::api::runtime::scope_stack::current_scope_stack_override();
                crate::api::runtime::scope_stack::restore_scope_stack_override(
                    explicit.then(|| self.scope_stack.clone()),
                );
                previous
            },
            previous: Some(install_thread_continuation_context(
                &self.scope_stack,
                self.active_event.clone(),
                self.active_event_trace_context.clone(),
                explicit,
            )),
            _publication:
                crate::api::runtime::subscriber_dispatcher::enter_thread_publication_context(
                    self.publication_context.clone(),
                ),
            _buffer: Box::new(
                crate::api::runtime::subscriber_dispatcher::enter_thread_publication_buffer(
                    self.publication_buffer.clone(),
                ),
            ),
            _lineage: enter_thread_continued_lineage(self.publication_lineage.clone()),
            _thread: std::marker::PhantomData,
        }
    }

    /// Run a synchronous operation with this continuation installed.
    pub fn run_sync<T>(&self, callback: impl FnOnce() -> T) -> T {
        let _lease = self.enter_thread();
        callback()
    }

    /// Clone this context with the scope selection visible to a continuation call.
    pub fn isolated_for_current_invocation(&self) -> Result<Self> {
        let visible_scope_stack = current_context_scope_stack().unwrap_or_else(|| {
            if tokio::task::try_id().is_none() && scope_stack_active() {
                current_scope_stack()
            } else {
                self.scope_stack.clone()
            }
        });
        self.isolated_with_scope_stack(&visible_scope_stack)
    }

    /// Poll `future` with the captured Relay task context restored.
    #[doc(hidden)]
    pub async fn run<F: Future>(&self, future: F) -> F::Output {
        let scoped = TASK_SCOPE_STACK.scope(self.scope_stack.clone(), future);
        let published = with_task_publication_context(self.publication_context.clone(), scoped);
        let published =
            with_task_nested_publication_buffer(self.publication_buffer.clone(), published);
        let published = with_task_continued_lineage(self.publication_lineage.clone(), published);
        let active = async {
            match self.active_event.clone() {
                Some(active_event) => {
                    with_anchored_active_event(
                        active_event,
                        self.active_event_trace_context.clone(),
                        published,
                    )
                    .await
                }
                None => published.await,
            }
        };
        match &self.optimization_recorder {
            Some(recorder) => scope_llm_optimization_recorder(recorder.clone(), active).await,
            None => active.await,
        }
    }

    /// Invoke a callback and poll its future with the captured Relay context.
    ///
    /// The callback itself can inspect Relay task state before constructing its
    /// future, so it must be invoked only after the context is restored.
    #[doc(hidden)]
    pub async fn invoke<C, F>(&self, callback: C) -> F::Output
    where
        C: FnOnce() -> F,
        F: Future,
    {
        self.run(async move { callback().await }).await
    }
}

/// A continuation that remains valid while its owning interceptor is running.
pub struct MiddlewareContinuationLease {
    context: MiddlewareContinuationContext,
    revoked: tokio::sync::watch::Receiver<bool>,
}

impl Clone for MiddlewareContinuationLease {
    fn clone(&self) -> Self {
        Self {
            context: self.context.clone(),
            revoked: self.revoked.clone(),
        }
    }
}

/// Revokes a middleware continuation when its interceptor settles or is dropped.
pub struct MiddlewareContinuationGuard {
    revoke: tokio::sync::watch::Sender<bool>,
}

impl Drop for MiddlewareContinuationGuard {
    fn drop(&mut self) {
        let _ = self.revoke.send(true);
    }
}

/// One isolated invocation of a middleware continuation.
pub struct MiddlewareContinuationInvocation {
    context: MiddlewareContinuationContext,
    revoked: tokio::sync::watch::Receiver<bool>,
}

impl MiddlewareContinuationLease {
    /// Capture the current Relay context and create its callback-lifetime guard.
    pub fn capture() -> (Self, MiddlewareContinuationGuard) {
        let (revoke, revoked) = tokio::sync::watch::channel(false);
        (
            Self {
                context: MiddlewareContinuationContext::capture(),
                revoked,
            },
            MiddlewareContinuationGuard { revoke },
        )
    }

    /// Begin a `next` call with an invocation-time scope-stack snapshot.
    pub fn begin(&self) -> Result<MiddlewareContinuationInvocation> {
        if *self.revoked.borrow() {
            return Err(inactive_continuation_error());
        }
        let context = self.context.isolated_for_current_invocation()?;
        Ok(MiddlewareContinuationInvocation {
            context,
            revoked: self.revoked.clone(),
        })
    }
}

impl MiddlewareContinuationInvocation {
    /// Return the isolated Relay context for work that outlives construction.
    pub fn context(&self) -> &MiddlewareContinuationContext {
        &self.context
    }

    /// Run downstream work until it completes or the owning interceptor settles.
    pub async fn invoke<C, F, T>(mut self, callback: C) -> Result<T>
    where
        C: FnOnce() -> F,
        F: Future<Output = Result<T>>,
    {
        if *self.revoked.borrow() {
            return Err(inactive_continuation_error());
        }
        let future = self.context.invoke(callback);
        tokio::pin!(future);
        tokio::select! {
            biased;
            _ = self.revoked.changed() => Err(inactive_continuation_error()),
            result = &mut future => result,
        }
    }
}

fn inactive_continuation_error() -> FlowError {
    FlowError::InvalidArgument("execution continuation is no longer active".into())
}

#[cfg(test)]
#[path = "../../../tests/unit/continuation_context_tests.rs"]
mod tests;
