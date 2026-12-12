// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python-to-Rust callback wrappers.
//!
//! Each `wrap_py_*` function takes a Python callable (`Py<PyAny>`) and returns
//! a Rust closure that the core library can store and invoke.  The wrappers
//! handle:
//!
//! - **GIL acquisition** — every call back into Python goes through
//!   `Python::attach`.
//! - **Type conversion** — Python objects are converted to/from
//!   `serde_json::Value` via the helpers in [`crate::convert`].
//! - **Async bridging** — for functions that may return a Python coroutine,
//!   the wrapper detects `__await__` and uses `pyo3_async_runtimes` to drive
//!   the coroutine on the tokio runtime.
//! - **Middleware `next` functions** — execution intercepts receive a
//!   `PyToolNextFn`, `PyLlmNextFn`, or `PyLlmStreamNextFn` wrapper that
//!   Python code can `await` to invoke the next layer in the chain.

#![allow(clippy::type_complexity)]

use std::collections::BTreeMap;
use std::future::Future;
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};
use std::task::{Context, Poll};

use nemo_relay_runtime::api::runtime::subscriber_dispatcher::{
    PublicationBuffer, PublicationContext, capture_nested_publication_buffer, publication_context,
};
use nemo_relay_runtime::api::runtime::{
    EventMetadataInjectorFn, EventSanitizeFn, EventSubscriberFn, LlmCollector, LlmConditionalFn,
    LlmExecutionContext, LlmExecutionFn, LlmExecutionNextFn, LlmFinalizer, LlmJsonStream,
    LlmRequestInterceptFn, LlmSanitizeRequestContext, LlmSanitizeRequestFn,
    LlmSanitizeResponseContext, LlmSanitizeResponseFn, LlmStreamExecutionFn,
    LlmStreamExecutionNextFn, LlmStreamInner, MiddlewareContinuationContext, PropagationContext,
    ScopeStackHandle, ToolConditionalFn, ToolExecutionContext, ToolExecutionNextFn,
    ToolInterceptFn, ToolSanitizeFn, capture_propagation_context, capture_traceparent,
    current_scope_stack,
};
use nemo_relay_types::error::{FlowError, Result as FlowResult};
use pyo3::BoundObject;
use pyo3::exceptions::asyncio::CancelledError;
use pyo3::exceptions::{PyAttributeError, PyImportError, PyRuntimeError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::sync::PyOnceLock;
use pyo3::types::{PyDict, PyTuple};
use pyo3_async_runtimes::TaskLocals;
use serde_json::Value as Json;
use tokio_stream::Stream;
use tokio_stream::wrappers::ReceiverStream;

use nemo_relay_runtime::api::event::{Event, EventSanitizeFields};
use nemo_relay_runtime::api::llm::LlmRequest;
use nemo_relay_runtime::api::tool::{ToolExecutionInterceptOutcome, ToolExecutionResult};
use nemo_relay_types::codec::redaction::{LlmRequestRedaction, NormalizedEdits};
use nemo_relay_types::codec::request::AnnotatedLlmRequest as AnnotatedLLMRequest;
use nemo_relay_types::codec::response::AnnotatedLlmResponse as AnnotatedLLMResponse;
use nemo_relay_types::codec::traits::{LlmCodec, LlmResponseCodec};

use crate::convert::{flow_error_to_py_err, json_to_py, py_to_json};
use crate::py_attach::{InterpreterShutdown, attach, try_attach};
use crate::py_types::{
    PyAnnotatedLLMRequest, PyAnnotatedLLMResponse, PyLLMRequest, PyLLMRequestInterceptOutcome,
    PyLlmExecutionContext, PyLlmSanitizeRequestContext, PyLlmSanitizeResponseContext, PyScopeStack,
    PyToolExecutionContext, PyToolExecutionInterceptOutcome, PyToolExecutionResult,
    TOOL_EXECUTION_INTERCEPT_RESULT_ERROR,
};

type PyValueFuture = Pin<Box<dyn Future<Output = PyResult<Py<PyAny>>> + Send>>;

fn python_callback_error(error: PyErr) -> FlowError {
    let Some((message, exception_type)) = try_attach(|py| {
        let message = error
            .value(py)
            .str()
            .map(|s| s.to_string_lossy().into_owned())
            .unwrap_or_else(|_| "<exception message unavailable>".to_string());
        let exception_type = error
            .get_type(py)
            .getattr("__name__")
            .and_then(|name| name.extract::<String>())
            .unwrap_or_else(|_| "Exception".to_string());
        (message, exception_type)
    }) else {
        return InterpreterShutdown.into();
    };
    FlowError::CallbackException {
        message,
        exception_type,
        source: Some(Arc::new(error)),
    }
}

fn tool_execution_callback_result_error(error: impl std::fmt::Display) -> FlowError {
    FlowError::InvalidArgument(format!(
        "tool execution callback must return ToolExecutionResult; return ToolExecutionResult(payload), not a raw dict: {error}"
    ))
}

fn llm_execution_callback_result_error(error: PyErr) -> FlowError {
    FlowError::InvalidArgument(format!(
        "LLM provider callback must return a JSON-compatible value: {error}"
    ))
}

fn tool_execution_intercept_outcome_error(error: impl std::fmt::Display) -> FlowError {
    FlowError::InvalidArgument(format!(
        "tool execution intercept must return ToolExecutionInterceptOutcome; after await next(args), return ToolExecutionInterceptOutcome(result=downstream.result, annotation=downstream.annotation): {error}"
    ))
}

fn tool_execution_intercept_callback_error(error: PyErr) -> FlowError {
    match try_attach(|_| error.to_string()) {
        Some(message) if message.contains(TOOL_EXECUTION_INTERCEPT_RESULT_ERROR) => {
            tool_execution_intercept_outcome_error(message)
        }
        Some(_) => python_callback_error(error),
        None => InterpreterShutdown.into(),
    }
}

fn python_internal_error(error: PyErr) -> FlowError {
    try_attach(|_| FlowError::Internal(error.to_string()))
        .unwrap_or_else(|| InterpreterShutdown.into())
}

struct CancellablePyFuture {
    inner: PyValueFuture,
    scheduled: Arc<Mutex<ScheduledAwaitable>>,
}

impl Future for CancellablePyFuture {
    type Output = PyResult<Py<PyAny>>;

    fn poll(self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Self::Output> {
        let this = self.get_mut();
        match this.inner.as_mut().poll(cx) {
            Poll::Ready(result) => {
                this.scheduled.lock().expect("scheduled awaitable").task = None;
                Poll::Ready(result)
            }
            Poll::Pending => Poll::Pending,
        }
    }
}

impl Drop for CancellablePyFuture {
    fn drop(&mut self) {
        let task = {
            let mut scheduled = self.scheduled.lock().expect("scheduled awaitable");
            scheduled.cancelled = true;
            scheduled.task.take()
        };
        let Some(task) = task else { return };
        try_attach(|py| {
            let _ = cancel_python_task(py, &task, &self.scheduled);
        });
    }
}

struct ScheduledAwaitable {
    task: Option<Py<PyAny>>,
    task_locals: TaskLocals,
    cancelled: bool,
}

struct ScheduledTask {
    task: Py<PyAny>,
    result: PyValueFuture,
}

#[pyclass(module = "nemo_relay._native", frozen)]
struct SchedulePythonAwaitable {
    awaitable: Mutex<Option<Py<PyAny>>>,
    sender: Mutex<Option<tokio::sync::oneshot::Sender<PyResult<ScheduledTask>>>>,
    scheduled: Arc<Mutex<ScheduledAwaitable>>,
}

#[pymethods]
impl SchedulePythonAwaitable {
    fn __call__(&self, py: Python<'_>) {
        static ENSURE_FUTURE: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

        let awaitable = self
            .awaitable
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let result = match awaitable {
            Some(awaitable) => {
                let result = ENSURE_FUTURE
                    .import(py, "asyncio", "ensure_future")
                    .and_then(|ensure_future| ensure_future.call1((awaitable.bind(py),)))
                    .map(Bound::unbind);
                if result.is_err() {
                    let _ = awaitable.bind(py).call_method0(intern!(py, "close"));
                }
                result
            }
            None => Err(PyRuntimeError::new_err(
                "Python awaitable was already scheduled",
            )),
        };

        if let Ok(task) = &result {
            let cancelled = {
                let mut scheduled = self.scheduled.lock().expect("scheduled awaitable");
                scheduled.task = Some(task.clone_ref(py));
                scheduled.cancelled
            };
            if cancelled {
                let _ = task.bind(py).call_method0(intern!(py, "cancel"));
            }
        }

        let result = result.and_then(|task| {
            crate::py_async::task_result(task.bind(py)).map(|result| ScheduledTask { task, result })
        });
        let sender = self
            .sender
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        if let Some(sender) = sender {
            let _ = sender.send(result);
        }
    }
}

impl Drop for SchedulePythonAwaitable {
    fn drop(&mut self) {
        let awaitable = self
            .awaitable
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner)
            .take();
        let Some(awaitable) = awaitable else {
            return;
        };
        try_attach(|py| {
            let _ = awaitable.bind(py).call_method0(intern!(py, "close"));
        });
    }
}

tokio::task_local! {
    pub(crate) static PY_AWAITABLES_ALLOWED: bool;
}

fn schedule_python_awaitable(
    py: Python<'_>,
    awaitable: Py<PyAny>,
    task_locals: &TaskLocals,
) -> PyResult<(
    tokio::sync::oneshot::Receiver<PyResult<ScheduledTask>>,
    Arc<Mutex<ScheduledAwaitable>>,
)> {
    let (sender, receiver) = tokio::sync::oneshot::channel();
    let scheduled = Arc::new(Mutex::new(ScheduledAwaitable {
        task: None,
        task_locals: task_locals.clone(),
        cancelled: false,
    }));
    let kwargs = PyDict::new(py);
    kwargs.set_item(intern!(py, "context"), task_locals.context(py))?;
    let callback = Py::new(
        py,
        SchedulePythonAwaitable {
            awaitable: Mutex::new(Some(awaitable)),
            sender: Mutex::new(Some(sender)),
            scheduled: scheduled.clone(),
        },
    )?;
    let event_loop = task_locals.event_loop(py);
    if crate::py_async::on_event_loop(py, &event_loop) {
        task_locals
            .context(py)
            .call_method1(intern!(py, "run"), (callback,))?;
    } else {
        event_loop.call_method(
            intern!(py, "call_soon_threadsafe"),
            (callback,),
            Some(&kwargs),
        )?;
    }
    Ok((receiver, scheduled))
}

fn cancel_python_task(
    py: Python<'_>,
    task: &Py<PyAny>,
    scheduled: &Arc<Mutex<ScheduledAwaitable>>,
) -> PyResult<()> {
    let event_loop = {
        let scheduled = scheduled.lock().expect("scheduled awaitable");
        scheduled.task_locals.event_loop(py)
    };
    if event_loop
        .call_method0(intern!(py, "is_closed"))?
        .is_truthy()?
    {
        return Ok(());
    }
    let cancel = task.bind(py).getattr(intern!(py, "cancel"))?;
    if crate::py_async::on_event_loop(py, &event_loop) {
        cancel.call0()?;
    } else {
        event_loop.call_method1(intern!(py, "call_soon_threadsafe"), (cancel,))?;
    }
    Ok(())
}

fn cancellable_future_with_locals(
    py: Python<'_>,
    result: Py<PyAny>,
    task_locals: &TaskLocals,
) -> FlowResult<PyValueFuture> {
    let (receiver, scheduled) = schedule_python_awaitable(py, result, task_locals)
        .map_err(|error| FlowError::Internal(error.to_string()))?;
    let inner = async move {
        receiver
            .await
            .map_err(|_| PyRuntimeError::new_err("Python awaitable scheduling was cancelled"))??
            .result
            .await
    };
    Ok(Box::pin(CancellablePyFuture {
        inner: Box::pin(inner),
        scheduled,
    }))
}

fn reject_awaitable_from_sync_caller(result: &Bound<'_, PyAny>) -> FlowResult<()> {
    if PY_AWAITABLES_ALLOWED
        .try_with(|allowed| *allowed)
        .unwrap_or(true)
    {
        return Ok(());
    }
    let _ = result.call_method0(intern!(result.py(), "close"));
    Err(FlowError::Internal(
        "awaitable Python middleware requires an async caller".into(),
    ))
}

fn validate_python_llm_sanitizer_signature(py_fn: &Py<PyAny>) -> PyResult<()> {
    attach(|py| {
        let inspect = py.import("inspect")?;
        let signature = inspect.call_method1("signature", (py_fn.bind(py),)).map_err(|_| {
            pyo3::exceptions::PyTypeError::new_err(
                "LLM sanitizer callback signature cannot be inspected; use a callable that accepts `(payload, context)`",
            )
        })?;
        if signature
            .call_method1("bind", (py.None(), py.None()))
            .is_ok()
        {
            return Ok(());
        }
        Err(pyo3::exceptions::PyTypeError::new_err(
            "LLM sanitizer callback must accept `(payload, context)`",
        ))
    })
}

fn split_json_or_future_with_locals(
    py: Python<'_>,
    result: Py<PyAny>,
    task_locals: Option<&TaskLocals>,
    conversion_error: fn(PyErr) -> FlowError,
) -> FlowResult<Result<Json, PyValueFuture>> {
    let bound = result.bind(py);
    if matches!(bound.hasattr(intern!(py, "__await__")), Ok(true)) {
        reject_awaitable_from_sync_caller(bound)?;
        let future = match task_locals {
            Some(locals) => cancellable_future_with_locals(py, result, locals)?,
            None => {
                let locals = pyo3_async_runtimes::tokio::get_current_locals(py)
                    .map_err(|error| FlowError::Internal(error.to_string()))?;
                cancellable_future_with_locals(py, result, &locals)?
            }
        };
        Ok(Err(future))
    } else {
        let json = py_to_json(bound).map_err(conversion_error)?;
        Ok(Ok(json))
    }
}

async fn resolve_json_or_future(
    outcome: FlowResult<Result<Json, PyValueFuture>>,
    conversion_error: fn(PyErr) -> FlowError,
) -> FlowResult<Json> {
    match outcome? {
        Ok(json) => Ok(json),
        Err(future) => {
            let py_result = future.await.map_err(python_callback_error)?;
            attach(|py| py_to_json(py_result.bind(py)).map_err(conversion_error))
        }
    }
}

struct DetachedLoop(PyOnceLock<Py<PyAny>>);

impl DetachedLoop {
    fn submit(
        &self,
        py: Python<'_>,
        awaitable: &Bound<'_, PyAny>,
        invocation_context: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyValueFuture> {
        let detached_loop = self.0.get_or_try_init(py, || {
            py.import("nemo_relay._event_sanitizer_context")?
                .getattr("DetachedLoop")?
                .call0()
                .map(Bound::unbind)
        })?;
        let detached = detached_loop
            .bind(py)
            .call_method1(intern!(py, "submit"), (awaitable, invocation_context))?;
        crate::py_async::task_result(&detached)
    }
}

struct PythonCallable {
    callable: Py<PyAny>,
    detached_loop: DetachedLoop,
}

impl PythonCallable {
    fn new(callable: Py<PyAny>) -> Self {
        Self {
            callable,
            detached_loop: DetachedLoop(PyOnceLock::new()),
        }
    }
}

fn split_py_object_or_future_with_locals(
    py: Python<'_>,
    result: Py<PyAny>,
    task_locals: Option<&TaskLocals>,
    invocation_context: Option<&Bound<'_, PyAny>>,
    detached_loop: &DetachedLoop,
) -> FlowResult<Result<Py<PyAny>, PyValueFuture>> {
    let bound = result.bind(py);
    if matches!(bound.hasattr(intern!(py, "__await__")), Ok(true)) {
        reject_awaitable_from_sync_caller(bound)?;
        let future = match task_locals {
            Some(locals) => cancellable_future_with_locals(py, result, locals)?,
            None => detached_loop
                .submit(py, bound, invocation_context)
                .map_err(|error| FlowError::Internal(error.to_string()))?,
        };
        Ok(Err(future))
    } else {
        Ok(Ok(result))
    }
}

fn capture_python_task_locals() -> Option<TaskLocals> {
    attach(pyo3_async_runtimes::tokio::get_current_locals).ok()
}

struct PythonPublicationContext {
    task_locals: Option<TaskLocals>,
    context: Py<PyAny>,
}

pub(crate) fn capture_python_publication_context() -> Option<PublicationContext> {
    static COPY_CONTEXT: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

    try_attach(|py| {
        let context = COPY_CONTEXT
            .import(py, "contextvars", "copy_context")
            .and_then(|copy_context| copy_context.call0())
            .ok()?
            .unbind();
        Some(Arc::new(PythonPublicationContext {
            task_locals: pyo3_async_runtimes::tokio::get_current_locals(py).ok(),
            context,
        }) as PublicationContext)
    })
    .flatten()
}

fn running_task_locals(py: Python<'_>, locals: TaskLocals) -> PyResult<Option<TaskLocals>> {
    let event_loop = locals.event_loop(py);
    let live = event_loop
        .call_method0(intern!(py, "is_running"))?
        .extract::<bool>()?
        && !event_loop
            .call_method0(intern!(py, "is_closed"))?
            .extract::<bool>()?
        && py
            .import(intern!(py, "nemo_relay._event_sanitizer_context"))?
            .getattr(intern!(py, "loop_serves"))?
            .call1((event_loop, locals.context(py)))?
            .extract::<bool>()?;
    Ok(live.then_some(locals))
}

fn fresh_running_task_locals(
    py: Python<'_>,
    locals: Option<TaskLocals>,
) -> PyResult<Option<TaskLocals>> {
    let Some(locals) = locals
        .map(|locals| running_task_locals(py, locals))
        .transpose()?
        .flatten()
    else {
        return Ok(None);
    };
    let context = locals.context(py).call_method0(intern!(py, "copy"))?;
    Ok(Some(
        TaskLocals::new(locals.event_loop(py)).with_context(context),
    ))
}

fn task_locals_with_running_loop(
    registered: Option<&TaskLocals>,
) -> FlowResult<Option<TaskLocals>> {
    try_attach(|py| {
        let publication = publication_context::<PythonPublicationContext>()
            .and_then(|context| context.task_locals.clone());
        if let Some(locals) = fresh_running_task_locals(py, publication)? {
            return Ok(Some(locals));
        }
        let current = pyo3_async_runtimes::tokio::get_current_locals(py).ok();
        if let Some(locals) = fresh_running_task_locals(py, current)? {
            return Ok(Some(locals));
        }
        fresh_running_task_locals(py, registered.cloned())
    })
    .transpose()
    .map(Option::flatten)
    .map_err(python_internal_error)
}

fn copy_publication_invocation<'py>(
    py: Python<'py>,
    context: &PythonPublicationContext,
    fallback_task_locals: Option<TaskLocals>,
) -> PyResult<(Bound<'py, PyAny>, Option<TaskLocals>)> {
    copy_publication_invocation_with_buffer(
        py,
        context,
        fallback_task_locals,
        capture_nested_publication_buffer(),
    )
}

fn copy_publication_invocation_with_buffer<'py>(
    py: Python<'py>,
    context: &PythonPublicationContext,
    fallback_task_locals: Option<TaskLocals>,
    publication_buffer: Option<PublicationBuffer>,
) -> PyResult<(Bound<'py, PyAny>, Option<TaskLocals>)> {
    let invocation_context = context.context.bind(py).call_method0(intern!(py, "copy"))?;
    // The dispatcher already installs an isolated emission-time snapshot.
    // Retain that handle so callback-local scope mutations stay visible to
    // nested events without exposing stack cloning as a public runtime API.
    let scope_stack = current_scope_stack();
    let scope_stack = Py::new(
        py,
        PyScopeStack {
            inner: scope_stack,
            publication_buffer,
            execution_context: Some(MiddlewareContinuationContext::capture()),
            is_explicit_fork: false,
        },
    )?;
    if let Some(scope_stack_var) = python_scope_stack_var(py)? {
        invocation_context.call_method1(
            intern!(py, "run"),
            (scope_stack_var.getattr(intern!(py, "set"))?, &scope_stack),
        )?;
    }
    invocation_context.call_method1(
        intern!(py, "run"),
        (
            python_publication_scope_var(py)?.getattr(intern!(py, "set"))?,
            &scope_stack,
        ),
    )?;
    let task_locals = context
        .task_locals
        .clone()
        .map(|locals| running_task_locals(py, locals))
        .transpose()?
        .flatten()
        .or(fallback_task_locals)
        .map(|locals| {
            TaskLocals::new(locals.event_loop(py)).with_context(invocation_context.clone())
        });
    Ok((invocation_context, task_locals))
}

fn callback_propagation_context() -> FlowResult<PropagationContext> {
    let mut context = capture_propagation_context()?;
    let stack = current_scope_stack();
    let stack = stack
        .read()
        .map_err(|error| FlowError::Internal(error.to_string()))?;
    let has_propagated_parent = stack
        .scopes()
        .iter()
        .any(|scope| stack.is_propagated_parent(scope.uuid));
    drop(stack);
    if !has_propagated_parent {
        context.root_uuid = context
            .traceparent
            .as_deref()
            .and_then(|traceparent| traceparent.get(3..35))
            .and_then(|trace_id| uuid::Uuid::parse_str(trace_id).ok())
            .or_else(|| {
                capture_traceparent().ok().and_then(|traceparent| {
                    traceparent
                        .get(3..35)
                        .and_then(|trace_id| uuid::Uuid::parse_str(trace_id).ok())
                })
            })
            .or(Some(context.parent_uuid));
    }
    Ok(context)
}

fn copy_middleware_invocation<'py>(
    py: Python<'py>,
    fallback_task_locals: Option<TaskLocals>,
) -> PyResult<(Option<Bound<'py, PyAny>>, Option<TaskLocals>)> {
    let (invocation_context, task_locals) =
        if let Some(context) = publication_context::<PythonPublicationContext>() {
            let (context, task_locals) =
                copy_publication_invocation(py, &context, fallback_task_locals)?;
            (Some(context), task_locals)
        } else if let Some(locals) = fallback_task_locals {
            let invocation_context = locals.context(py).call_method0(intern!(py, "copy"))?;
            let task_locals =
                TaskLocals::new(locals.event_loop(py)).with_context(invocation_context.clone());
            (Some(invocation_context), Some(task_locals))
        } else {
            (None, None)
        };
    if let Some(context) = invocation_context.as_ref() {
        let nemo_relay = py.import(intern!(py, "nemo_relay"))?;
        if let Ok(parent_var) = nemo_relay.getattr(intern!(py, "_propagation_parent_var")) {
            let propagation_context = callback_propagation_context().ok();
            context.call_method1(
                intern!(py, "run"),
                (
                    parent_var.getattr(intern!(py, "set"))?,
                    propagation_context
                        .as_ref()
                        .map(|context| context.parent_uuid.to_string()),
                ),
            )?;
            for (name, value) in [
                (
                    intern!(py, "_propagation_root_var"),
                    propagation_context
                        .as_ref()
                        .and_then(|context| context.root_uuid.map(|uuid| uuid.to_string())),
                ),
                (
                    intern!(py, "_propagation_traceparent_var"),
                    propagation_context
                        .as_ref()
                        .and_then(|context| context.traceparent.clone()),
                ),
                (
                    intern!(py, "_propagation_tracestate_var"),
                    propagation_context
                        .as_ref()
                        .and_then(|context| context.tracestate.clone()),
                ),
            ] {
                let variable = nemo_relay.getattr(name)?;
                context.call_method1(
                    intern!(py, "run"),
                    (variable.getattr(intern!(py, "set"))?, value),
                )?;
            }
        }
    }
    Ok((invocation_context, task_locals))
}

fn loop_affine_callback(
    py: Python<'_>,
    callback: &Bound<'_, PyAny>,
    task_locals: Option<&TaskLocals>,
    sanitizer: bool,
) -> PyResult<Py<PyAny>> {
    if task_locals.is_none() {
        return Ok(callback.clone().unbind());
    }
    let kwargs = PyDict::new(py);
    kwargs.set_item(intern!(py, "sanitizer"), sanitizer)?;
    py.import(intern!(py, "nemo_relay._event_sanitizer_context"))?
        .getattr(intern!(py, "loop_affine"))?
        .call((callback,), Some(&kwargs))
        .map(Bound::unbind)
}

struct PythonExecutionCallback {
    python_callback: Arc<PythonCallable>,
    registered_task_locals: Option<TaskLocals>,
}

impl PythonExecutionCallback {
    fn new(python_callback: Py<PyAny>) -> Self {
        Self {
            python_callback: Arc::new(PythonCallable::new(python_callback)),
            registered_task_locals: capture_python_task_locals(),
        }
    }

    fn invoke<
        Arguments,
        ImmediateResult,
        ResolvedResult,
        PrepareArguments,
        SplitResult,
        ResolveResult,
        ResolutionFuture,
    >(
        &self,
        prepare_arguments: PrepareArguments,
        split_result: SplitResult,
        resolve_result: ResolveResult,
    ) -> impl Future<Output = FlowResult<ResolvedResult>>
    + Send
    + use<
        Arguments,
        ImmediateResult,
        ResolvedResult,
        PrepareArguments,
        SplitResult,
        ResolveResult,
        ResolutionFuture,
    >
    where
        Arguments: for<'python> IntoPyObject<'python, Target = PyTuple>,
        ImmediateResult: Send,
        PrepareArguments: for<'python> FnOnce(Python<'python>) -> FlowResult<Arguments> + Send,
        SplitResult: for<'python> FnOnce(
                Python<'python>,
                Py<PyAny>,
                Option<&TaskLocals>,
                Option<&Bound<'python, PyAny>>,
                &DetachedLoop,
            ) -> FlowResult<Result<ImmediateResult, PyValueFuture>>
            + Send,
        ResolveResult:
            FnOnce(FlowResult<Result<ImmediateResult, PyValueFuture>>) -> ResolutionFuture + Send,
        ResolutionFuture: Future<Output = FlowResult<ResolvedResult>> + Send,
    {
        let python_callback = Arc::clone(&self.python_callback);
        // Select the caller's loop before the future moves to Rust's executor.
        let selected_task_locals =
            task_locals_with_running_loop(self.registered_task_locals.as_ref());
        async move {
            let outcome = attach(|python| {
                let (invocation_context, task_locals) =
                    copy_middleware_invocation(python, selected_task_locals?)
                        .map_err(|error| FlowError::Internal(error.to_string()))?;
                let arguments = prepare_arguments(python)?
                    .into_pyobject(python)
                    .map_err(|error| python_callback_error(error.into()))?
                    .into_bound();
                let loop_callback = loop_affine_callback(
                    python,
                    python_callback.callable.bind(python),
                    task_locals.as_ref(),
                    false,
                )
                .map_err(|error| FlowError::Internal(error.to_string()))?;
                let result = match invocation_context.as_ref() {
                    Some(context) => {
                        let mut context_arguments = Vec::with_capacity(arguments.len() + 1);
                        context_arguments.push(loop_callback.bind(python).clone());
                        context_arguments.extend(arguments.iter());
                        PyTuple::new(python, context_arguments)
                            .and_then(|args| context.call_method1(intern!(python, "run"), args))
                    }
                    None => loop_callback.bind(python).call1(arguments),
                }
                .map_err(python_callback_error)?;
                split_result(
                    python,
                    result.unbind(),
                    task_locals.as_ref(),
                    invocation_context.as_ref(),
                    &python_callback.detached_loop,
                )
            });
            resolve_result(outcome).await
        }
    }
}

async fn resolve_py_object_or_future(
    outcome: FlowResult<Result<Py<PyAny>, PyValueFuture>>,
) -> FlowResult<Py<PyAny>> {
    match outcome? {
        Ok(value) => Ok(value),
        Err(future) => future.await.map_err(python_callback_error),
    }
}

async fn resolve_py_tool_execution_intercept_outcome(
    outcome: FlowResult<Result<Py<PyAny>, PyValueFuture>>,
) -> FlowResult<Py<PyAny>> {
    match outcome? {
        Ok(value) => Ok(value),
        Err(future) => future
            .await
            .map_err(tool_execution_intercept_callback_error),
    }
}

fn next_async_iter_coro(async_iter: &Arc<Py<PyAny>>) -> FlowResult<Option<Py<PyAny>>> {
    attach(|py| {
        let next = py
            .import(intern!(py, "nemo_relay._event_sanitizer_context"))
            .and_then(|module| module.getattr(intern!(py, "async_iter_next")))
            .map_err(|error| FlowError::Internal(error.to_string()))?;
        next.call1((async_iter.bind(py),))
            .map(|coro| Some(coro.unbind()))
            .map_err(python_callback_error)
    })
}

async fn schedule_async_iter_task(coro: Py<PyAny>) -> FlowResult<ScheduledTask> {
    let receiver = attach(|py| {
        pyo3_async_runtimes::tokio::get_current_locals(py)
            .and_then(|locals| schedule_python_awaitable(py, coro, &locals))
            .map(|(receiver, _)| receiver)
            .map_err(|error| FlowError::Internal(error.to_string()))
    })?;
    receiver
        .await
        .map_err(|_| FlowError::Internal("Python awaitable scheduling was cancelled".into()))?
        .map_err(python_internal_error)
}

fn cancel_async_iter_task(task: &Py<PyAny>) -> FlowResult<()> {
    attach(|py| {
        pyo3_async_runtimes::tokio::get_current_locals(py)
            .and_then(|locals| {
                let cancel = task.bind(py).getattr(intern!(py, "cancel"))?;
                locals
                    .event_loop(py)
                    .call_method1(intern!(py, "call_soon_threadsafe"), (cancel,))
            })
            .map(|_| ())
            .map_err(|error| FlowError::Internal(error.to_string()))
    })
}

enum AsyncIterTaskResult {
    Item(Json),
    End,
    Cancelled(PyErr),
}

async fn await_async_iter_task_result(result: PyValueFuture) -> FlowResult<AsyncIterTaskResult> {
    match result.await {
        Ok(result) => attach(|py| {
            py_to_json(result.bind(py))
                .map(AsyncIterTaskResult::Item)
                .map_err(|e| FlowError::Internal(e.to_string()))
        }),
        Err(error) => attach(|py| {
            if error.is_instance_of::<pyo3::exceptions::PyStopAsyncIteration>(py) {
                Ok(AsyncIterTaskResult::End)
            } else if error.is_instance_of::<CancelledError>(py) {
                Ok(AsyncIterTaskResult::Cancelled(error))
            } else {
                Err(python_callback_error(error))
            }
        }),
    }
}

#[cfg(test)]
async fn await_async_iter_task(result: PyValueFuture) -> FlowResult<Option<Json>> {
    match await_async_iter_task_result(result).await? {
        AsyncIterTaskResult::Item(value) => Ok(Some(value)),
        AsyncIterTaskResult::End => Ok(None),
        AsyncIterTaskResult::Cancelled(error) => Err(python_callback_error(error)),
    }
}

#[cfg(test)]
async fn await_async_iter_value(coro: Py<PyAny>) -> FlowResult<Option<Json>> {
    await_async_iter_task(schedule_async_iter_task(coro).await?.result).await
}

async fn close_async_iter(async_iter: &Arc<Py<PyAny>>) -> FlowResult<()> {
    let close = attach(|py| {
        py.import(intern!(py, "nemo_relay._event_sanitizer_context"))
            .and_then(|module| module.getattr(intern!(py, "async_iter_close")))
            .and_then(|close| close.call1((async_iter.bind(py),)))
            .map(Bound::unbind)
            .map_err(|error| FlowError::Internal(error.to_string()))
    });
    let close = close?;
    schedule_async_iter_task(close)
        .await?
        .result
        .await
        .map_err(python_internal_error)?;
    Ok(())
}

async fn send_async_iter_value(
    tx: &tokio::sync::mpsc::Sender<FlowResult<Json>>,
    value: FlowResult<Json>,
    cancel: &mut tokio::sync::watch::Receiver<bool>,
    async_iter: &Arc<Py<PyAny>>,
) -> FlowResult<bool> {
    let sent = tokio::select! {
        _ = cancel.changed() => {
            close_async_iter(async_iter).await?;
            return Ok(false);
        }
        sent = tx.send(value) => sent,
    };
    if sent.is_err() {
        close_async_iter(async_iter).await?;
        return Ok(false);
    }
    Ok(true)
}

async fn forward_async_iter_error(
    error: FlowError,
    tx: &tokio::sync::mpsc::Sender<FlowResult<Json>>,
    cancel: &mut tokio::sync::watch::Receiver<bool>,
    async_iter: &Arc<Py<PyAny>>,
) -> Option<FlowResult<()>> {
    Some(
        match send_async_iter_value(tx, Err(error), cancel, async_iter).await {
            Ok(true) => close_async_iter(async_iter).await,
            Ok(false) => Ok(()),
            Err(error) => Err(error),
        },
    )
}

async fn forward_async_iter_result(
    next_value: FlowResult<AsyncIterTaskResult>,
    tx: &tokio::sync::mpsc::Sender<FlowResult<Json>>,
    cancel: &mut tokio::sync::watch::Receiver<bool>,
    async_iter: &Arc<Py<PyAny>>,
) -> Option<FlowResult<()>> {
    match next_value {
        Ok(AsyncIterTaskResult::Item(value)) => {
            match send_async_iter_value(tx, Ok(value), cancel, async_iter).await {
                Ok(true) => None,
                Ok(false) => Some(Ok(())),
                Err(error) => Some(Err(error)),
            }
        }
        Ok(AsyncIterTaskResult::End) => Some(Ok(())),
        Ok(AsyncIterTaskResult::Cancelled(error)) => {
            forward_async_iter_error(python_callback_error(error), tx, cancel, async_iter).await
        }
        Err(error) => forward_async_iter_error(error, tx, cancel, async_iter).await,
    }
}

async fn forward_async_iter(
    async_iter: Arc<Py<PyAny>>,
    tx: tokio::sync::mpsc::Sender<FlowResult<Json>>,
    mut cancel: tokio::sync::watch::Receiver<bool>,
    closed: tokio::sync::watch::Sender<Option<FlowResult<()>>>,
) {
    let result = loop {
        if *cancel.borrow() {
            break close_async_iter(&async_iter).await;
        }
        let next_value = match next_async_iter_coro(&async_iter) {
            Ok(None) => break Ok(()),
            Ok(Some(coro)) => match schedule_async_iter_task(coro).await {
                Ok(ScheduledTask { task, result }) => {
                    let mut next_value = Box::pin(await_async_iter_task_result(result));
                    tokio::select! {
                        _ = cancel.changed() => {
                            let _ = cancel_async_iter_task(&task);
                            let next_result = next_value.await;
                            let close_result = close_async_iter(&async_iter).await;
                            break match next_result {
                                Err(error) => Err(error),
                                Ok(_) => close_result,
                            };
                        }
                        value = &mut next_value => value,
                    }
                }
                Err(error) => Err(error),
            },
            Err(error) => Err(error),
        };

        if let Some(result) =
            forward_async_iter_result(next_value, &tx, &mut cancel, &async_iter).await
        {
            break result;
        }
    };
    closed.send_replace(Some(result));
}

#[derive(Clone)]
struct PythonAsyncIteratorClose {
    cancel: tokio::sync::watch::Sender<bool>,
    closed: tokio::sync::watch::Receiver<Option<FlowResult<()>>>,
}

struct PythonAsyncIteratorStream {
    receiver: ReceiverStream<FlowResult<Json>>,
    close: PythonAsyncIteratorClose,
}

impl Stream for PythonAsyncIteratorStream {
    type Item = FlowResult<Json>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Pin::new(&mut self.receiver).poll_next(cx)
    }
}

impl Drop for PythonAsyncIteratorStream {
    fn drop(&mut self) {
        self.close.cancel.send_replace(true);
    }
}

impl LlmStreamInner for PythonAsyncIteratorStream {
    fn close(self: Pin<&mut Self>) -> Pin<Box<dyn Future<Output = FlowResult<()>> + Send + '_>> {
        let this = self.get_mut();
        this.close.cancel.send_replace(true);
        this.receiver.close();
        while this.receiver.as_mut().try_recv().is_ok() {}
        let close = this.close.clone();
        Box::pin(async move {
            let mut closed = close.closed;
            while closed.borrow().is_none() {
                closed.changed().await.map_err(|_| {
                    FlowError::Internal("Python stream cleanup task ended early".into())
                })?;
            }
            closed.borrow().clone().expect("close state checked above")
        })
    }
}

fn stream_from_async_iter(
    async_iter: Py<PyAny>,
    task_locals: Option<TaskLocals>,
) -> FlowResult<LlmJsonStream> {
    let (tx, rx) = tokio::sync::mpsc::channel::<FlowResult<Json>>(32);
    let task_locals = match task_locals {
        Some(locals) => locals,
        None => attach(|py| {
            pyo3_async_runtimes::tokio::get_current_locals(py)
                .map_err(|e: pyo3::PyErr| FlowError::Internal(e.to_string()))
        })?,
    };

    let async_iter = Arc::new(async_iter);
    let (cancel, cancel_rx) = tokio::sync::watch::channel(false);
    let (closed, closed_rx) = tokio::sync::watch::channel(None);
    let future = pyo3_async_runtimes::tokio::scope(task_locals.clone(), async move {
        forward_async_iter(async_iter, tx, cancel_rx, closed).await;
    });
    attach(|py| {
        crate::py_async::future_into_py_with_locals(py, task_locals.clone(), async move {
            future.await;
            Ok(())
        })
        .and_then(|coroutine| schedule_python_awaitable(py, coroutine.unbind(), &task_locals))
        .map_err(|error| FlowError::Internal(error.to_string()))
    })?;

    let stream = PythonAsyncIteratorStream {
        receiver: ReceiverStream::new(rx),
        close: PythonAsyncIteratorClose {
            cancel,
            closed: closed_rx,
        },
    };
    Ok(LlmJsonStream::from_closeable(stream))
}

/// Start one stream-lifetime pump on Python's loop, with no per-chunk Tokio task.
pub(crate) async fn spawn_stream_pump<F>(future: F) -> PyResult<()>
where
    F: Future<Output = ()> + Send + 'static,
{
    let receiver = attach(|py| {
        let locals = pyo3_async_runtimes::tokio::get_current_locals(py)?;
        let coroutine = crate::py_async::future_into_py(py, async move {
            future.await;
            Ok(())
        })?;
        schedule_python_awaitable(py, coroutine.unbind(), &locals).map(|(receiver, _)| receiver)
    })?;
    receiver
        .await
        .map_err(|_| PyRuntimeError::new_err("Python stream pump scheduling was cancelled"))??;
    Ok(())
}

/// Wrap a Python callable `(str, Json) -> Json` for tool sanitize/intercept fns.
pub fn wrap_py_tool_fn(py_fn: Py<PyAny>) -> ToolSanitizeFn {
    let py_fn = Arc::new(PythonCallable::new(py_fn));
    let task_locals = capture_python_task_locals();
    Arc::new(move |name: String, args: Json| {
        let py_fn = py_fn.clone();
        let task_locals = task_locals_with_running_loop(task_locals.as_ref());
        let publication_context = publication_context::<PythonPublicationContext>();
        let publication_buffer = capture_nested_publication_buffer();
        let publication =
            nemo_relay_runtime::api::runtime::subscriber_dispatcher::in_dispatcher_callback();
        Box::pin(async move {
            let result = resolve_py_object_or_future(attach(|py| {
                let task_locals = task_locals?;
                let (invocation_context, task_locals) = match publication_context.as_ref() {
                    Some(context) => {
                        let (context, publication_task_locals) =
                            copy_publication_invocation_with_buffer(
                                py,
                                context,
                                task_locals,
                                publication_buffer.clone(),
                            )
                            .map_err(|error| FlowError::Internal(error.to_string()))?;
                        (Some(context), publication_task_locals)
                    }
                    None => { copy_middleware_invocation(py, task_locals) }
                        .map_err(|error| FlowError::Internal(error.to_string()))?,
                };
                let py_args = json_to_py(py, &args)
                    .map_err(|e| FlowError::Internal(format!("tool json_to_py failed: {e}")))?;
                let loop_affine = task_locals.is_some();
                let callback = loop_affine_callback(
                    py,
                    py_fn.callable.bind(py),
                    task_locals.as_ref(),
                    publication,
                )
                .map_err(|error| FlowError::Internal(error.to_string()))?;
                let result = match (invocation_context.as_ref(), publication && !loop_affine) {
                    (Some(context), true) => py
                        .import(intern!(py, "nemo_relay._event_sanitizer_context"))
                        .and_then(|module| module.getattr(intern!(py, "invoke")))
                        .and_then(|invoke| {
                            context.call_method1(
                                intern!(py, "run"),
                                (invoke, callback.bind(py), name, py_args),
                            )
                        }),
                    (Some(context), false) => {
                        context.call_method1(intern!(py, "run"), (callback.bind(py), name, py_args))
                    }
                    (None, true) => py
                        .import(intern!(py, "nemo_relay._event_sanitizer_context"))
                        .and_then(|module| module.getattr(intern!(py, "invoke")))
                        .and_then(|invoke| invoke.call1((callback.bind(py), name, py_args))),
                    (None, false) => callback.bind(py).call1((name, py_args)),
                }
                .map_err(|e| FlowError::Internal(format!("Python tool callback failed: {e}")))?;
                split_py_object_or_future_with_locals(
                    py,
                    result.unbind(),
                    task_locals.as_ref(),
                    invocation_context.as_ref(),
                    &py_fn.detached_loop,
                )
            }))
            .await
            .and_then(|result| {
                attach(|py| {
                    py_to_json(result.bind(py))
                        .map_err(|e| FlowError::Internal(format!("tool py_to_json failed: {e}")))
                })
            });
            if let Err(error) = &result {
                eprintln!("nemo_relay: Python tool sanitizer callable failed: {error}");
            }
            result
        })
    })
}

/// Wrap a Python callable `(str, Json) -> Optional[str]` for tool conditional guardrails.
pub fn wrap_py_tool_conditional_fn(py_fn: Py<PyAny>) -> ToolConditionalFn {
    let py_fn = Arc::new(PythonCallable::new(py_fn));
    let task_locals = capture_python_task_locals();
    Arc::new(move |name: String, args: Json| {
        let py_fn = py_fn.clone();
        let task_locals = task_locals_with_running_loop(task_locals.as_ref());
        Box::pin(async move {
            let result = resolve_py_object_or_future(attach(|py| {
                let (invocation_context, task_locals) =
                    copy_middleware_invocation(py, task_locals?)
                        .map_err(|error| FlowError::Internal(error.to_string()))?;
                let py_args =
                    json_to_py(py, &args).map_err(|e| FlowError::Internal(e.to_string()))?;
                let callback =
                    loop_affine_callback(py, py_fn.callable.bind(py), task_locals.as_ref(), false)
                        .map_err(|error| FlowError::Internal(error.to_string()))?;
                let result = match invocation_context.as_ref() {
                    Some(context) => {
                        context.call_method1(intern!(py, "run"), (callback.bind(py), name, py_args))
                    }
                    None => callback.bind(py).call1((name, py_args)),
                }
                .map_err(python_callback_error)?;
                split_py_object_or_future_with_locals(
                    py,
                    result.unbind(),
                    task_locals.as_ref(),
                    invocation_context.as_ref(),
                    &py_fn.detached_loop,
                )
            }))
            .await?;
            attach(|py| {
                let bound = result.bind(py);
                if bound.is_none() {
                    Ok(None)
                } else {
                    bound.extract::<String>().map(Some).map_err(|e| {
                        FlowError::Internal(format!(
                            "tool conditional guardrail returned unexpected type: {e}"
                        ))
                    })
                }
            })
        })
    })
}

/// Wrap a Python callable `(str, Json) -> Json` for tool request intercepts.
pub fn wrap_py_tool_request_intercept_fn(py_fn: Py<PyAny>) -> ToolInterceptFn {
    let py_fn = Arc::new(py_fn);
    let task_locals = capture_python_task_locals();
    Arc::new(move |name: String, args: Json| {
        let py_fn = py_fn.clone();
        let task_locals = task_locals_with_running_loop(task_locals.as_ref());
        Box::pin(async move {
            let outcome = attach(|py| {
                let (invocation_context, task_locals) =
                    copy_middleware_invocation(py, task_locals?)
                        .map_err(|error| FlowError::Internal(error.to_string()))?;
                let py_args =
                    json_to_py(py, &args).map_err(|e| FlowError::Internal(e.to_string()))?;
                let callback =
                    loop_affine_callback(py, py_fn.bind(py), task_locals.as_ref(), false)
                        .map_err(|error| FlowError::Internal(error.to_string()))?;
                let result = match invocation_context.as_ref() {
                    Some(context) => {
                        context.call_method1(intern!(py, "run"), (callback.bind(py), name, py_args))
                    }
                    None => callback.bind(py).call1((name, py_args)),
                }
                .map_err(python_callback_error)?;
                split_json_or_future_with_locals(
                    py,
                    result.unbind(),
                    task_locals.as_ref(),
                    |error| FlowError::Internal(error.to_string()),
                )
            });
            resolve_json_or_future(outcome, |error| FlowError::Internal(error.to_string())).await
        })
    })
}

/// Wrap a Python callable `(Json) -> ToolExecutionResult` for tool execution.
/// Supports both sync and async Python callables. If the callable returns a
/// coroutine, it is awaited via the pyo3-async-runtimes bridge.
pub fn wrap_py_tool_exec_fn(
    py_fn: Py<PyAny>,
) -> Box<
    dyn Fn(Json) -> Pin<Box<dyn Future<Output = FlowResult<ToolExecutionResult>> + Send>>
        + Send
        + Sync,
> {
    let callback = PythonExecutionCallback::new(py_fn);
    Box::new(move |arguments: Json| {
        Box::pin(callback.invoke(
            move |python| {
                json_to_py(python, &arguments)
                    .map(|argument| (argument,))
                    .map_err(|error| FlowError::Internal(error.to_string()))
            },
            split_py_object_or_future_with_locals,
            |outcome| async move {
                let result = resolve_py_object_or_future(outcome).await?;
                attach(|python| {
                    result
                        .extract::<PyRef<'_, PyToolExecutionResult>>(python)
                        .map_err(tool_execution_callback_result_error)?
                        .to_inner(python)
                        .map_err(|error| FlowError::Internal(error.to_string()))
                })
            },
        ))
    })
}

static SCOPE_STACK_VAR: PyOnceLock<Py<PyAny>> = PyOnceLock::new();
static PUBLICATION_SCOPE_VAR: PyOnceLock<Py<PyAny>> = PyOnceLock::new();

fn python_wrapper_context_var<'py>(
    py: Python<'py>,
    context_var: &'static PyOnceLock<Py<PyAny>>,
    name: &str,
) -> PyResult<Option<&'py Bound<'py, PyAny>>> {
    match context_var.import(py, "nemo_relay", name) {
        Ok(context_var) => Ok(Some(context_var)),
        Err(error)
            if error.is_instance_of::<PyImportError>(py)
                || error.is_instance_of::<PyAttributeError>(py) =>
        {
            Ok(None)
        }
        Err(error) => Err(error),
    }
}

pub(crate) fn python_scope_stack_var(py: Python<'_>) -> PyResult<Option<&Bound<'_, PyAny>>> {
    python_wrapper_context_var(py, &SCOPE_STACK_VAR, "_scope_stack_var")
}

fn python_publication_scope_var(py: Python<'_>) -> PyResult<&Bound<'_, PyAny>> {
    PUBLICATION_SCOPE_VAR.import(py, "nemo_relay", "_publication_scope_var")
}

pub(crate) fn python_context_scope_stack<'py>(
    context_var: &Bound<'py, PyAny>,
) -> PyResult<Option<Bound<'py, PyScopeStack>>> {
    let scope_stack = context_var.call_method0(intern!(context_var.py(), "get"))?;
    if scope_stack.is_none() {
        return Ok(None);
    }
    Ok(Some(scope_stack.cast_into()?))
}

pub(crate) fn python_publication_scope(
    py: Python<'_>,
) -> PyResult<Option<Bound<'_, PyScopeStack>>> {
    match python_wrapper_context_var(py, &PUBLICATION_SCOPE_VAR, "_publication_scope_var")? {
        Some(publication_scope_var) => python_context_scope_stack(publication_scope_var),
        None => Ok(None),
    }
}

fn python_invocation_scope_stack(py: Python<'_>) -> PyResult<Option<ScopeStackHandle>> {
    let Some(scope_stack_var) = python_scope_stack_var(py)? else {
        return Ok(None);
    };
    Ok(python_context_scope_stack(scope_stack_var)?
        .map(|scope_stack| scope_stack.get().inner.clone()))
}

fn isolated_python_continuation_context(
    py: Python<'_>,
    context: &MiddlewareContinuationContext,
) -> PyResult<MiddlewareContinuationContext> {
    let context = match python_invocation_scope_stack(py)? {
        Some(scope_stack) => context.isolated_with_scope_stack(&scope_stack),
        None => context.isolated(),
    };
    context.map_err(flow_error_to_py_err)
}

/// Python-callable wrapper for the Rust `ToolExecutionNextFn`.
///
/// The Python intercept calls `await next(args)` to invoke the next layer
/// in the middleware chain (or the original default function).  The wrapper
/// is reusable — calling `next` multiple times is supported (retry patterns).
#[pyclass(module = "nemo_relay._native", frozen)]
struct PyToolNextFn {
    inner: ToolExecutionNextFn,
    context: MiddlewareContinuationContext,
}

#[pymethods]
impl PyToolNextFn {
    fn __call__<'py>(
        &self,
        py: Python<'py>,
        args: &Bound<'py, PyAny>,
    ) -> PyResult<Bound<'py, PyAny>> {
        let next = self.inner.clone();
        let context = isolated_python_continuation_context(py, &self.context)?;
        let json_args = py_to_json(args)?;
        crate::py_api::safe_future_into_py(py, async move {
            let result = context
                .invoke(move || next(json_args))
                .await
                .map_err(flow_error_to_py_err)?;
            attach(|py| PyToolExecutionResult::from_inner(py, result))
        })
    }
}

/// Python-callable wrapper for the Rust `LlmExecutionNextFn`.
/// Reusable — calling `next` multiple times is supported (retry patterns).
#[pyclass(module = "nemo_relay._native", frozen)]
struct PyLlmNextFn {
    inner: LlmExecutionNextFn,
    context: MiddlewareContinuationContext,
}

#[pymethods]
impl PyLlmNextFn {
    fn __call__<'py>(&self, py: Python<'py>, request: PyLLMRequest) -> PyResult<Bound<'py, PyAny>> {
        let next = self.inner.clone();
        let context = isolated_python_continuation_context(py, &self.context)?;
        crate::py_api::safe_future_into_py(py, async move {
            let result = context
                .invoke(move || next(request.inner))
                .await
                .map_err(flow_error_to_py_err)?;
            attach(|py| json_to_py(py, &result))
        })
    }
}

/// Python-callable wrapper for the Rust `LlmStreamExecutionNextFn`.
/// Reusable — calling `next` multiple times is supported (retry patterns).
#[pyclass(module = "nemo_relay._native", frozen)]
struct PyLlmStreamNextFn {
    inner: LlmStreamExecutionNextFn,
    context: MiddlewareContinuationContext,
}

#[pymethods]
impl PyLlmStreamNextFn {
    fn __call__<'py>(&self, py: Python<'py>, request: PyLLMRequest) -> PyResult<Bound<'py, PyAny>> {
        let next = self.inner.clone();
        let context = isolated_python_continuation_context(py, &self.context)?;
        crate::py_api::safe_future_into_py(
            py,
            Box::pin(async move {
                let rust_stream = context
                    .invoke(move || next(request.inner))
                    .await
                    .map_err(flow_error_to_py_err)?;

                // Drain into mpsc channel and return PyLlmStream
                let (tx, rx) = tokio::sync::mpsc::channel::<FlowResult<Json>>(32);
                let (cancel, cancel_rx) = tokio::sync::watch::channel(false);
                let (closed, closed_rx) = tokio::sync::watch::channel(None);
                let finalizer_error = Arc::default();
                let pump_finalizer_error = Arc::clone(&finalizer_error);
                spawn_stream_pump(async move {
                    context
                        .run(crate::py_api::forward_stream_to_channel(
                            rust_stream,
                            tx,
                            cancel_rx,
                            closed,
                            pump_finalizer_error,
                        ))
                        .await;
                })
                .await?;

                Ok(crate::py_types::PyLlmStream {
                    receiver: Arc::new(tokio::sync::Mutex::new(rx)),
                    cancel,
                    closed: closed_rx,
                    finalizer_error,
                })
            }),
        )
    }
}

/// Invoke a Python tool execution intercept.
///
/// `leading` supplies the positional arguments preceding the `next`
/// continuation, which is what distinguishes the legacy `(name, args, next)`
/// shape from the context `(context, next)` shape. Everything else — the
/// continuation, contextvars propagation, loop affinity, and outcome
/// extraction — is identical for both, so the two wrappers share this body.
async fn call_py_tool_exec_intercept<F>(
    py_fn: Arc<PythonCallable>,
    task_locals: FlowResult<Option<TaskLocals>>,
    next: ToolExecutionNextFn,
    leading: F,
) -> FlowResult<ToolExecutionInterceptOutcome>
where
    F: for<'py> FnOnce(Python<'py>) -> FlowResult<Vec<Bound<'py, PyAny>>>,
{
    let result = resolve_py_tool_execution_intercept_outcome(attach(|py| {
        let (invocation_context, task_locals) = copy_middleware_invocation(py, task_locals?)
            .map_err(|error| FlowError::Internal(error.to_string()))?;
        let mut call_args = leading(py)?;
        let py_next = PyToolNextFn {
            inner: next,
            context: MiddlewareContinuationContext::capture(),
        };
        call_args.push(
            py_next
                .into_pyobject(py)
                .map_err(|e| FlowError::Internal(e.to_string()))?
                .into_any(),
        );
        let callback =
            loop_affine_callback(py, py_fn.callable.bind(py), task_locals.as_ref(), false)
                .map_err(|error| FlowError::Internal(error.to_string()))?;
        let result = match invocation_context.as_ref() {
            Some(context) => {
                let mut run_args = Vec::with_capacity(call_args.len() + 1);
                run_args.push(callback.bind(py).clone());
                run_args.extend(call_args);
                let run_args = PyTuple::new(py, run_args)
                    .map_err(|e: PyErr| FlowError::Internal(e.to_string()))?;
                context.call_method1(intern!(py, "run"), run_args)
            }
            None => {
                let call_args = PyTuple::new(py, call_args)
                    .map_err(|e: PyErr| FlowError::Internal(e.to_string()))?;
                callback.bind(py).call1(call_args)
            }
        }
        .map_err(tool_execution_intercept_callback_error)?;
        split_py_object_or_future_with_locals(
            py,
            result.unbind(),
            task_locals.as_ref(),
            invocation_context.as_ref(),
            &py_fn.detached_loop,
        )
    }))
    .await?;
    attach(|py| {
        result
            .extract::<PyToolExecutionInterceptOutcome>(py)
            .map(|value| value.inner)
            .map_err(tool_execution_intercept_outcome_error)
    })
}

/// Wrap a Python callable `(context, next) -> ToolExecutionInterceptOutcome`
/// for tool execution intercepts.
///
/// The callback receives a `ToolExecutionContext` carrying the tool name, the
/// arguments entering this intercept, the managed `tool_call_id`, and optional
/// invocation-local host `execution_context` separate from arguments and events.
pub fn wrap_py_tool_exec_intercept_fn(
    py_fn: Py<PyAny>,
) -> nemo_relay_runtime::api::runtime::ToolExecutionFn {
    let py_fn = Arc::new(PythonCallable::new(py_fn));
    let task_locals = capture_python_task_locals();
    Arc::new(
        move |context: ToolExecutionContext, next: ToolExecutionNextFn| {
            let py_fn = py_fn.clone();
            let task_locals = task_locals_with_running_loop(task_locals.as_ref());
            Box::pin(call_py_tool_exec_intercept(
                py_fn,
                task_locals,
                next,
                move |py| {
                    let py_context = PyToolExecutionContext::from_inner(py, &context)
                        .and_then(|value| value.into_pyobject(py))
                        .map_err(|e: PyErr| FlowError::Internal(e.to_string()))?
                        .into_any();
                    Ok(vec![py_context])
                },
            ))
        },
    )
}

/// Wrap a Python callable `(name, request, context, next) -> dict` for LLM execution intercepts.
pub fn wrap_py_llm_exec_intercept_fn(py_fn: Py<PyAny>) -> LlmExecutionFn {
    let py_fn = Arc::new(PythonCallable::new(py_fn));
    let task_locals = capture_python_task_locals();
    Arc::new(
        move |name: &str,
              request: LlmRequest,
              context: LlmExecutionContext,
              next: LlmExecutionNextFn| {
            let py_fn = py_fn.clone();
            let name = name.to_string();
            let task_locals = task_locals_with_running_loop(task_locals.as_ref());
            Box::pin(async move {
                let result = resolve_py_object_or_future(attach(|py| {
                    let (invocation_context, task_locals) =
                        copy_middleware_invocation(py, task_locals?)
                            .map_err(|error| FlowError::Internal(error.to_string()))?;
                    let py_req = PyLLMRequest { inner: request };
                    let py_context = PyLlmExecutionContext { inner: context };
                    let py_next = PyLlmNextFn {
                        inner: next,
                        context: MiddlewareContinuationContext::capture(),
                    };
                    let py_req = py_req
                        .into_pyobject(py)
                        .map_err(|e| FlowError::Internal(e.to_string()))?
                        .into_any();
                    let py_next = py_next
                        .into_pyobject(py)
                        .map_err(|e| FlowError::Internal(e.to_string()))?
                        .into_any();
                    let callback = loop_affine_callback(
                        py,
                        py_fn.callable.bind(py),
                        task_locals.as_ref(),
                        false,
                    )
                    .map_err(|error| FlowError::Internal(error.to_string()))?;
                    let result = match invocation_context.as_ref() {
                        Some(context) => context.call_method1(
                            intern!(py, "run"),
                            (callback.bind(py), &name, py_req, py_context, py_next),
                        ),
                        None => callback
                            .bind(py)
                            .call1((&name, py_req, py_context, py_next)),
                    }
                    .map_err(python_callback_error)?;
                    split_py_object_or_future_with_locals(
                        py,
                        result.unbind(),
                        task_locals.as_ref(),
                        invocation_context.as_ref(),
                        &py_fn.detached_loop,
                    )
                }))
                .await?;
                attach(|py| {
                    py_to_json(result.bind(py))
                        .map_err(|e: PyErr| FlowError::Internal(e.to_string()))
                })
            })
        },
    )
}

/// Wrap a Python callable `(name, request, context, next) -> AsyncIterator[Any]` for LLM
/// stream execution intercepts.
///
/// The Python callable may return the async iterator directly or return an
/// awaitable that resolves to one. The resulting iterator is drained on the
/// Tokio runtime and forwarded into a Rust `Stream<Item = Result<Json>>`.
pub fn wrap_py_llm_stream_exec_intercept_fn(py_fn: Py<PyAny>) -> LlmStreamExecutionFn {
    let py_fn = Arc::new(PythonCallable::new(py_fn));
    let task_locals = capture_python_task_locals();
    Arc::new(
        move |name: &str,
              request: LlmRequest,
              context: LlmExecutionContext,
              next: LlmStreamExecutionNextFn| {
            let py_fn = py_fn.clone();
            let name = name.to_string();
            let task_locals = task_locals_with_running_loop(task_locals.as_ref());
            Box::pin(async move {
                let (outcome, invocation_task_locals) = attach(|py| {
                    let (invocation_context, task_locals) =
                        copy_middleware_invocation(py, task_locals?)
                            .map_err(|error| FlowError::Internal(error.to_string()))?;
                    let py_req = PyLLMRequest { inner: request };
                    let py_context = PyLlmExecutionContext { inner: context };
                    let py_next = PyLlmStreamNextFn {
                        inner: next,
                        context: MiddlewareContinuationContext::capture(),
                    };
                    let py_req = py_req
                        .into_pyobject(py)
                        .map_err(|e: PyErr| FlowError::Internal(e.to_string()))?
                        .into_any();
                    let py_next = py_next
                        .into_pyobject(py)
                        .map_err(|e: PyErr| FlowError::Internal(e.to_string()))?
                        .into_any();
                    let callback = loop_affine_callback(
                        py,
                        py_fn.callable.bind(py),
                        task_locals.as_ref(),
                        false,
                    )
                    .map_err(|error| FlowError::Internal(error.to_string()))?;
                    let result = match invocation_context.as_ref() {
                        Some(context) => context.call_method1(
                            intern!(py, "run"),
                            (callback.bind(py), &name, py_req, py_context, py_next),
                        ),
                        None => callback
                            .bind(py)
                            .call1((&name, py_req, py_context, py_next)),
                    }
                    .map_err(python_callback_error)?;
                    let outcome = split_py_object_or_future_with_locals(
                        py,
                        result.unbind(),
                        task_locals.as_ref(),
                        invocation_context.as_ref(),
                        &py_fn.detached_loop,
                    )?;
                    Ok::<_, FlowError>((outcome, task_locals))
                })?;
                let async_iter = resolve_py_object_or_future(Ok(outcome)).await?;

                stream_from_async_iter(async_iter, invocation_task_locals)
            })
        },
    )
}

/// Wrap a Python callable `(LlmRequest, LlmSanitizeRequestContext) -> Optional<LlmRequest>`.
fn wrap_py_llm_sanitize_request_callback(py_fn: Py<PyAny>) -> LlmSanitizeRequestFn {
    let py_fn = Arc::new(PythonCallable::new(py_fn));
    let task_locals = capture_python_task_locals();
    Arc::new(
        move |request: LlmRequest, context: LlmSanitizeRequestContext| {
            let py_fn = py_fn.clone();
            let task_locals = task_locals_with_running_loop(task_locals.as_ref());
            let publication_context = publication_context::<PythonPublicationContext>();
            let publication_buffer = capture_nested_publication_buffer();
            let publication =
                nemo_relay_runtime::api::runtime::subscriber_dispatcher::in_dispatcher_callback();
            Box::pin(async move {
                let result = resolve_py_object_or_future(attach(|py| {
                    let task_locals = task_locals?;
                    let (invocation_context, task_locals) = match publication_context.as_ref() {
                        Some(context) => {
                            let (context, publication_task_locals) =
                                copy_publication_invocation_with_buffer(
                                    py,
                                    context,
                                    task_locals,
                                    publication_buffer.clone(),
                                )
                                .map_err(|error| FlowError::Internal(error.to_string()))?;
                            (Some(context), publication_task_locals)
                        }
                        None => { copy_middleware_invocation(py, task_locals) }
                            .map_err(|error| FlowError::Internal(error.to_string()))?,
                    };
                    let args = (
                        PyLLMRequest { inner: request },
                        PyLlmSanitizeRequestContext { inner: context },
                    );
                    let loop_affine = task_locals.is_some();
                    let callback = loop_affine_callback(
                        py,
                        py_fn.callable.bind(py),
                        task_locals.as_ref(),
                        publication,
                    )
                    .map_err(|error| FlowError::Internal(error.to_string()))?;
                    let result = match (invocation_context.as_ref(), publication && !loop_affine) {
                        (Some(context), true) => py
                            .import(intern!(py, "nemo_relay._event_sanitizer_context"))
                            .and_then(|module| module.getattr(intern!(py, "invoke")))
                            .and_then(|invoke| {
                                context.call_method1(
                                    intern!(py, "run"),
                                    (invoke, callback.bind(py), args.0, args.1),
                                )
                            }),
                        (Some(context), false) => context
                            .call_method1(intern!(py, "run"), (callback.bind(py), args.0, args.1)),
                        (None, true) => py
                            .import(intern!(py, "nemo_relay._event_sanitizer_context"))
                            .and_then(|module| module.getattr(intern!(py, "invoke")))
                            .and_then(|invoke| invoke.call1((callback.bind(py), args.0, args.1))),
                        (None, false) => callback.bind(py).call1(args),
                    }
                    .map_err(|e| FlowError::Internal(e.to_string()))?;
                    split_py_object_or_future_with_locals(
                        py,
                        result.unbind(),
                        task_locals.as_ref(),
                        invocation_context.as_ref(),
                        &py_fn.detached_loop,
                    )
                }))
                .await
                .and_then(|result| {
                    attach(|py| {
                        if result.is_none(py) {
                            Ok(None)
                        } else {
                            result
                                .extract::<PyLLMRequest>(py)
                                .map(|request| Some(request.inner))
                                .map_err(|error| {
                                    FlowError::Internal(format!(
                                        "LLM sanitize request returned unexpected type: {error}"
                                    ))
                                })
                        }
                    })
                });
                if let Err(error) = &result {
                    eprintln!("nemo_relay: Python LLM sanitize request callable failed: {error}");
                }
                result
            })
        },
    )
}

/// Wrap a Python callable `(LlmRequest) -> Optional[str]` for LLM conditional guardrails.
pub fn wrap_py_llm_conditional_fn(py_fn: Py<PyAny>) -> LlmConditionalFn {
    let py_fn = Arc::new(PythonCallable::new(py_fn));
    let task_locals = capture_python_task_locals();
    Arc::new(move |request: LlmRequest| {
        let py_fn = py_fn.clone();
        let task_locals = task_locals_with_running_loop(task_locals.as_ref());
        Box::pin(async move {
            let result = resolve_py_object_or_future(attach(|py| {
                let (invocation_context, task_locals) =
                    copy_middleware_invocation(py, task_locals?)
                        .map_err(|error| FlowError::Internal(error.to_string()))?;
                let request = PyLLMRequest { inner: request };
                let callback =
                    loop_affine_callback(py, py_fn.callable.bind(py), task_locals.as_ref(), false)
                        .map_err(|error| FlowError::Internal(error.to_string()))?;
                let result = match invocation_context.as_ref() {
                    Some(context) => {
                        context.call_method1(intern!(py, "run"), (callback.bind(py), request))
                    }
                    None => callback.bind(py).call1((request,)),
                }
                .map_err(python_callback_error)?;
                split_py_object_or_future_with_locals(
                    py,
                    result.unbind(),
                    task_locals.as_ref(),
                    invocation_context.as_ref(),
                    &py_fn.detached_loop,
                )
            }))
            .await?;
            attach(|py| {
                let bound = result.bind(py);
                if bound.is_none() {
                    Ok(None)
                } else {
                    bound.extract::<String>().map(Some).map_err(|e| {
                        FlowError::Internal(format!(
                            "LLM conditional guardrail returned unexpected type: {e}"
                        ))
                    })
                }
            })
        })
    })
}

/// Wrap a Python callable for unified LLM request intercepts.
///
/// The Python function receives ``(name: str, request: LlmRequest, annotated: AnnotatedLLMRequest | None)``
/// and must return ``LLMRequestInterceptOutcome``.
/// When ``annotated`` is present, request content is read-only and provider-body
/// edits must be made through the returned annotation; headers remain writable.
pub fn wrap_py_llm_request_intercept_fn(py_fn: Py<PyAny>) -> LlmRequestInterceptFn {
    let py_fn = Arc::new(PythonCallable::new(py_fn));
    let task_locals = capture_python_task_locals();
    Arc::new(
        move |name: String, request: LlmRequest, annotated: Option<AnnotatedLLMRequest>| {
            let py_fn = py_fn.clone();
            let task_locals = task_locals_with_running_loop(task_locals.as_ref());
            Box::pin(async move {
                let result = resolve_py_object_or_future(attach(|py| {
                    let (invocation_context, task_locals) =
                        copy_middleware_invocation(py, task_locals?)
                            .map_err(|error| FlowError::Internal(error.to_string()))?;
                    let py_req = PyLLMRequest { inner: request };
                    let py_ann: Py<PyAny> = match annotated {
                        Some(ann) => {
                            let wrapper = PyAnnotatedLLMRequest::from(ann);
                            wrapper
                                .into_pyobject(py)
                                .map_err(|e| {
                                    FlowError::Internal(format!(
                                        "Failed to convert AnnotatedLLMRequest to Python: {e}"
                                    ))
                                })?
                                .into_any()
                                .unbind()
                        }
                        None => py.None(),
                    };
                    let callback = loop_affine_callback(
                        py,
                        py_fn.callable.bind(py),
                        task_locals.as_ref(),
                        false,
                    )
                    .map_err(|error| FlowError::Internal(error.to_string()))?;
                    let result = match invocation_context.as_ref() {
                        Some(context) => context.call_method1(
                            intern!(py, "run"),
                            (callback.bind(py), name, py_req, py_ann),
                        ),
                        None => callback.bind(py).call1((name, py_req, py_ann)),
                    }
                    .map_err(python_callback_error)?;

                    split_py_object_or_future_with_locals(
                        py,
                        result.unbind(),
                        task_locals.as_ref(),
                        invocation_context.as_ref(),
                        &py_fn.detached_loop,
                    )
                }))
                .await?;
                attach(|py| {
                    result
                        .extract::<PyLLMRequestInterceptOutcome>(py)
                        .map(|value| value.inner)
                        .map_err(|e| {
                            FlowError::Internal(format!(
                                "LLM request intercept must return LLMRequestInterceptOutcome: {e}"
                            ))
                        })
                })
            })
        },
    )
}

/// Wrap a Python callable `(LlmRequest) -> Json` for LLM execution.
/// Supports both sync and async Python callables.
pub fn wrap_py_llm_exec_fn(
    py_fn: Py<PyAny>,
) -> Box<dyn Fn(LlmRequest) -> Pin<Box<dyn Future<Output = FlowResult<Json>> + Send>> + Send + Sync>
{
    let callback = PythonExecutionCallback::new(py_fn);
    Box::new(move |request: LlmRequest| {
        Box::pin(callback.invoke(
            move |_| Ok((PyLLMRequest { inner: request },)),
            |python, result, task_locals, _invocation_context, _detached_loop| {
                split_json_or_future_with_locals(
                    python,
                    result,
                    task_locals,
                    llm_execution_callback_result_error,
                )
            },
            |outcome| resolve_json_or_future(outcome, llm_execution_callback_result_error),
        ))
    })
}

/// Wrap a Python async generator `(LlmRequest) -> AsyncIterator[Any]` for LLM
/// stream execution.
///
/// The returned future resolves to a Rust stream backed by a Python event-loop
/// pump that awaits `__anext__()` and forwards JSON-converted chunks through a
/// bounded channel. Small caller stacks retain Tokio polling.
pub fn wrap_py_llm_stream_exec_fn(
    py_fn: Py<PyAny>,
) -> Box<
    dyn Fn(LlmRequest) -> Pin<Box<dyn Future<Output = FlowResult<LlmJsonStream>> + Send>>
        + Send
        + Sync,
> {
    let py_fn = Arc::new(PythonCallable::new(py_fn));
    let registered_task_locals = capture_python_task_locals();
    Box::new(move |request: LlmRequest| {
        let py_fn = py_fn.clone();
        let task_locals = task_locals_with_running_loop(registered_task_locals.as_ref());
        Box::pin(async move {
            let (outcome, invocation_task_locals) = attach(|py| {
                let (invocation_context, task_locals) =
                    copy_middleware_invocation(py, task_locals?)
                        .map_err(|error| FlowError::Internal(error.to_string()))?;
                let py_req = PyLLMRequest { inner: request };
                let callback =
                    loop_affine_callback(py, py_fn.callable.bind(py), task_locals.as_ref(), false)
                        .map_err(|error| FlowError::Internal(error.to_string()))?;
                let result = match invocation_context.as_ref() {
                    Some(context) => {
                        context.call_method1(intern!(py, "run"), (callback.bind(py), py_req))
                    }
                    None => callback.bind(py).call1((py_req,)),
                }
                .map_err(python_callback_error)?;
                let outcome = split_py_object_or_future_with_locals(
                    py,
                    result.unbind(),
                    task_locals.as_ref(),
                    invocation_context.as_ref(),
                    &py_fn.detached_loop,
                )?;
                Ok::<_, FlowError>((outcome, task_locals))
            })?;
            let async_iter = resolve_py_object_or_future(Ok(outcome)).await?;
            stream_from_async_iter(async_iter, invocation_task_locals)
        })
    })
}

/// Wrap a sync or async Python callable as a collector for streaming LLM calls.
///
/// The collector is invoked with each intercepted chunk (after stream response
/// intercepts have been applied). It receives a single JSON-converted Python
/// object argument. If the Python callable raises an exception, it is converted
/// to a `FlowError::CallbackException` and returned as `Err`, which terminates the
/// stream. If the callable returns normally (including `None`), the collector
/// returns `Ok(())`.
pub fn wrap_py_collector_fn(py_fn: Py<PyAny>) -> LlmCollector {
    let callback = PythonExecutionCallback::new(py_fn);
    LlmCollector::new_async(move |chunk: Json| {
        callback.invoke(
            move |python| {
                json_to_py(python, &chunk)
                    .map(|chunk| (chunk,))
                    .map_err(|error| {
                        FlowError::Internal(format!("collector json_to_py failed: {error}"))
                    })
            },
            split_py_object_or_future_with_locals,
            |outcome| async move { resolve_py_object_or_future(outcome).await.map(|_| ()) },
        )
    })
}

/// Wrap a sync or async Python callable taking no arguments as a finalizer.
///
/// Called once at completion or explicit close. Await its result before JSON
/// conversion.
pub fn wrap_py_finalizer_fn(python_callable: Py<PyAny>) -> LlmFinalizer {
    let callback = PythonExecutionCallback::new(python_callable);
    LlmFinalizer::new_async(move || {
        callback.invoke(
            |python| Ok(PyTuple::empty(python).unbind()),
            split_py_object_or_future_with_locals,
            |outcome| async move {
                let response = resolve_py_object_or_future(outcome).await?;
                attach(|python| py_to_json(response.bind(python)).map_err(python_callback_error))
            },
        )
    })
}

/// Wrap a Python callable `(Json, LlmSanitizeResponseContext) -> Optional[Json]`.
fn wrap_py_llm_sanitize_response_callback(py_fn: Py<PyAny>) -> LlmSanitizeResponseFn {
    let py_fn = Arc::new(PythonCallable::new(py_fn));
    let task_locals = capture_python_task_locals();
    Arc::new(move |response: Json, context: LlmSanitizeResponseContext| {
        let py_fn = py_fn.clone();
        let task_locals = task_locals_with_running_loop(task_locals.as_ref());
        let publication_context = publication_context::<PythonPublicationContext>();
        let publication_buffer = capture_nested_publication_buffer();
        let publication =
            nemo_relay_runtime::api::runtime::subscriber_dispatcher::in_dispatcher_callback();
        Box::pin(async move {
            let result = resolve_py_object_or_future(attach(|py| {
                let task_locals = task_locals?;
                let (invocation_context, task_locals) = match publication_context.as_ref() {
                    Some(context) => {
                        let (context, publication_task_locals) =
                            copy_publication_invocation_with_buffer(
                                py,
                                context,
                                task_locals,
                                publication_buffer.clone(),
                            )
                            .map_err(|error| FlowError::Internal(error.to_string()))?;
                        (Some(context), publication_task_locals)
                    }
                    None => { copy_middleware_invocation(py, task_locals) }
                        .map_err(|error| FlowError::Internal(error.to_string()))?,
                };
                let py_context = PyLlmSanitizeResponseContext { inner: context };
                let py_response = json_to_py(py, &response)
                    .map_err(|error| FlowError::Internal(error.to_string()))?;
                let loop_affine = task_locals.is_some();
                let callback = loop_affine_callback(
                    py,
                    py_fn.callable.bind(py),
                    task_locals.as_ref(),
                    publication,
                )
                .map_err(|error| FlowError::Internal(error.to_string()))?;
                let result = match (invocation_context.as_ref(), publication && !loop_affine) {
                    (Some(context), true) => py
                        .import(intern!(py, "nemo_relay._event_sanitizer_context"))
                        .and_then(|module| module.getattr(intern!(py, "invoke")))
                        .and_then(|invoke| {
                            context.call_method1(
                                intern!(py, "run"),
                                (invoke, callback.bind(py), py_response, py_context),
                            )
                        }),
                    (Some(context), false) => context.call_method1(
                        intern!(py, "run"),
                        (callback.bind(py), py_response, py_context),
                    ),
                    (None, true) => py
                        .import(intern!(py, "nemo_relay._event_sanitizer_context"))
                        .and_then(|module| module.getattr(intern!(py, "invoke")))
                        .and_then(|invoke| {
                            invoke.call1((callback.bind(py), py_response, py_context))
                        }),
                    (None, false) => callback.bind(py).call1((py_response, py_context)),
                }
                .map_err(|error| FlowError::Internal(error.to_string()))?;
                split_py_object_or_future_with_locals(
                    py,
                    result.unbind(),
                    task_locals.as_ref(),
                    invocation_context.as_ref(),
                    &py_fn.detached_loop,
                )
            }))
            .await
            .and_then(|result| {
                attach(|py| {
                    if result.is_none(py) {
                        Ok(None)
                    } else {
                        py_to_json(result.bind(py))
                            .map(Some)
                            .map_err(|error| FlowError::Internal(error.to_string()))
                    }
                })
            });
            if let Err(error) = &result {
                eprintln!("nemo_relay: Python LLM sanitize response callable failed: {error}");
            }
            result
        })
    })
}

/// Wrap a Python LLM sanitize-request callback.
pub fn wrap_py_llm_sanitize_request_fn(py_fn: Py<PyAny>) -> PyResult<LlmSanitizeRequestFn> {
    validate_python_llm_sanitizer_signature(&py_fn)?;
    Ok(wrap_py_llm_sanitize_request_callback(py_fn))
}

/// Wrap a Python LLM sanitize-response callback.
pub fn wrap_py_llm_sanitize_response_fn(py_fn: Py<PyAny>) -> PyResult<LlmSanitizeResponseFn> {
    validate_python_llm_sanitizer_signature(&py_fn)?;
    Ok(wrap_py_llm_sanitize_response_callback(py_fn))
}

/// Wrap a Python callable `(Event) -> None` for event subscribers.
pub fn wrap_py_event_subscriber(py_fn: Py<PyAny>) -> EventSubscriberFn {
    Arc::new(move |event: &Event| {
        try_attach(|py| {
            let result = match event {
                Event::Scope(inner) => py_fn.call1(
                    py,
                    (crate::py_types::PyScopeEvent {
                        inner: inner.clone(),
                    },),
                ),
                Event::Mark(inner) => py_fn.call1(
                    py,
                    (crate::py_types::PyMarkEvent {
                        inner: inner.clone(),
                    },),
                ),
            };
            if let Err(error) = result {
                eprintln!("nemo_relay: Python event subscriber callable failed: {error}");
            }
        });
    })
}

pub(crate) fn conditional_middleware_guardrail_decision<F>(decide: F) -> Option<String>
where
    F: for<'py> FnOnce(Python<'py>) -> PyResult<Option<String>>,
{
    try_attach(|py| {
        decide(py).unwrap_or_else(|error| {
            error.print(py);
            None
        })
    })
    .unwrap_or_else(|| {
        eprintln!(
            "nemo_relay: Python conditional middleware guardrail failed open: {InterpreterShutdown}"
        );
        None
    })
}

fn prepare_event_sanitizer_invocation<'py>(
    py: Python<'py>,
    publication_context: Option<&PythonPublicationContext>,
    task_locals: Option<TaskLocals>,
    publication_buffer: Option<PublicationBuffer>,
) -> FlowResult<(Option<Bound<'py, PyAny>>, Option<TaskLocals>)> {
    match publication_context {
        Some(context) => {
            let (context, task_locals) = copy_publication_invocation_with_buffer(
                py,
                context,
                task_locals,
                publication_buffer,
            )
            .map_err(|error| FlowError::Internal(error.to_string()))?;
            Ok((Some(context), task_locals))
        }
        None => copy_middleware_invocation(py, task_locals)
            .map_err(|error| FlowError::Internal(error.to_string())),
    }
}

fn py_event_object(py: Python<'_>, event: &Event) -> PyResult<Py<PyAny>> {
    match event {
        Event::Scope(inner) => Py::new(
            py,
            crate::py_types::PyScopeEvent {
                inner: inner.clone(),
            },
        )
        .map(|value| value.into_any()),
        Event::Mark(inner) => Py::new(
            py,
            crate::py_types::PyMarkEvent {
                inner: inner.clone(),
            },
        )
        .map(|value| value.into_any()),
    }
}

fn call_event_sanitizer(
    py: Python<'_>,
    invoke: &Bound<'_, PyAny>,
    callback: &Py<PyAny>,
    invocation_context: Option<&Bound<'_, PyAny>>,
    loop_affine: bool,
    py_event: Py<PyAny>,
    py_fields: Py<PyAny>,
) -> PyResult<Py<PyAny>> {
    let result = match (invocation_context, loop_affine) {
        (Some(context), false) => context.call_method1(
            intern!(py, "run"),
            (invoke, callback.bind(py), py_event, py_fields),
        ),
        (None, false) => invoke.call1((callback.bind(py), py_event, py_fields)),
        (Some(context), true) => {
            context.call_method1(intern!(py, "run"), (callback.bind(py), py_event, py_fields))
        }
        (None, true) => callback.bind(py).call1((py_event, py_fields)),
    }?;
    Ok(result.unbind())
}

fn start_py_event_sanitizer(
    py: Python<'_>,
    py_fn: &PythonCallable,
    event: &Event,
    fields: &EventSanitizeFields,
    publication_context: Option<&PythonPublicationContext>,
    task_locals: Option<TaskLocals>,
    publication_buffer: Option<PublicationBuffer>,
) -> FlowResult<std::result::Result<Py<PyAny>, PyValueFuture>> {
    let (invocation_context, task_locals) = prepare_event_sanitizer_invocation(
        py,
        publication_context,
        task_locals,
        publication_buffer,
    )?;
    let py_event =
        py_event_object(py, event).map_err(|error| FlowError::Internal(error.to_string()))?;
    let fields_json =
        serde_json::to_value(fields).map_err(|error| FlowError::Internal(error.to_string()))?;
    let py_fields =
        json_to_py(py, &fields_json).map_err(|error| FlowError::Internal(error.to_string()))?;
    let invoke = py
        .import(intern!(py, "nemo_relay._event_sanitizer_context"))
        .and_then(|module| module.getattr(intern!(py, "invoke")))
        .map_err(|error| FlowError::Internal(error.to_string()))?;
    let loop_affine = task_locals.is_some();
    let callback = loop_affine_callback(py, py_fn.callable.bind(py), task_locals.as_ref(), true)
        .map_err(|error| FlowError::Internal(error.to_string()))?;
    let result = call_event_sanitizer(
        py,
        &invoke,
        &callback,
        invocation_context.as_ref(),
        loop_affine,
        py_event,
        py_fields,
    )
    .map_err(|error| FlowError::Internal(error.to_string()))?;
    split_py_object_or_future_with_locals(
        py,
        result,
        task_locals.as_ref(),
        invocation_context.as_ref(),
        &py_fn.detached_loop,
    )
}

/// Wrap a Python callable ``(Event, EventSanitizeFields) -> EventSanitizeFields``.
pub fn wrap_py_event_sanitize_fn(py_fn: Py<PyAny>) -> EventSanitizeFn {
    let py_fn = Arc::new(PythonCallable::new(py_fn));
    let task_locals = capture_python_task_locals();
    Arc::new(move |event: Arc<Event>, fields: EventSanitizeFields| {
        let py_fn = py_fn.clone();
        let task_locals = task_locals_with_running_loop(task_locals.as_ref());
        let publication_context = publication_context::<PythonPublicationContext>();
        let publication_buffer = capture_nested_publication_buffer();
        Box::pin(async move {
            let result = attach(|py| {
                start_py_event_sanitizer(
                    py,
                    py_fn.as_ref(),
                    event.as_ref(),
                    &fields,
                    publication_context.as_deref(),
                    task_locals?,
                    publication_buffer,
                )
            });
            let result = resolve_py_object_or_future(result)
                .await
                .and_then(|result| {
                    attach(|py| {
                        py_to_json(result.bind(py))
                            .map_err(|error| FlowError::Internal(error.to_string()))
                            .and_then(|value| {
                                serde_json::from_value(value).map_err(|error| {
                                    FlowError::Internal(format!(
                                        "invalid event sanitizer result: {error}"
                                    ))
                                })
                            })
                    })
                });
            if let Err(error) = &result {
                eprintln!("nemo_relay: Python event sanitizer callable failed: {error}");
            }
            result
        })
    })
}

fn call_event_metadata_injector(
    py: Python<'_>,
    invoke: &Bound<'_, PyAny>,
    callback: &Py<PyAny>,
    invocation_context: Option<&Bound<'_, PyAny>>,
    loop_affine: bool,
    py_event: Py<PyAny>,
) -> PyResult<Py<PyAny>> {
    let result = match (invocation_context, loop_affine) {
        (Some(context), false) => {
            context.call_method1(intern!(py, "run"), (invoke, callback.bind(py), py_event))
        }
        (None, false) => invoke.call1((callback.bind(py), py_event)),
        (Some(context), true) => {
            context.call_method1(intern!(py, "run"), (callback.bind(py), py_event))
        }
        (None, true) => callback.bind(py).call1((py_event,)),
    }?;
    Ok(result.unbind())
}

fn start_py_event_metadata_injector(
    py: Python<'_>,
    py_fn: &PythonCallable,
    event: &Event,
    publication_context: Option<&PythonPublicationContext>,
    task_locals: Option<TaskLocals>,
    publication_buffer: Option<PublicationBuffer>,
) -> FlowResult<std::result::Result<Py<PyAny>, PyValueFuture>> {
    let (invocation_context, task_locals) = prepare_event_sanitizer_invocation(
        py,
        publication_context,
        task_locals,
        publication_buffer,
    )?;
    let py_event =
        py_event_object(py, event).map_err(|error| FlowError::Internal(error.to_string()))?;
    let invoke = py
        .import(intern!(py, "nemo_relay._event_sanitizer_context"))
        .and_then(|module| module.getattr(intern!(py, "invoke")))
        .map_err(|error| FlowError::Internal(error.to_string()))?;
    let loop_affine = task_locals.is_some();
    let callback = loop_affine_callback(py, py_fn.callable.bind(py), task_locals.as_ref(), true)
        .map_err(|error| FlowError::Internal(error.to_string()))?;
    let result = call_event_metadata_injector(
        py,
        &invoke,
        &callback,
        invocation_context.as_ref(),
        loop_affine,
        py_event,
    )
    .map_err(python_callback_error)?;
    split_py_object_or_future_with_locals(
        py,
        result,
        task_locals.as_ref(),
        invocation_context.as_ref(),
        &py_fn.detached_loop,
    )
}

/// Wrap a Python callable ``(Event) -> dict[str, Json]``.
pub fn wrap_py_event_metadata_injector_fn(py_fn: Py<PyAny>) -> EventMetadataInjectorFn {
    let py_fn = Arc::new(PythonCallable::new(py_fn));
    let task_locals = capture_python_task_locals();
    Arc::new(move |event: Arc<Event>| {
        let py_fn = py_fn.clone();
        let task_locals = task_locals_with_running_loop(task_locals.as_ref());
        let publication_context = publication_context::<PythonPublicationContext>();
        let publication_buffer = capture_nested_publication_buffer();
        Box::pin(async move {
            let result = attach(|py| {
                start_py_event_metadata_injector(
                    py,
                    py_fn.as_ref(),
                    event.as_ref(),
                    publication_context.as_deref(),
                    task_locals?,
                    publication_buffer,
                )
            });
            let result = resolve_py_object_or_future(result)
                .await
                .and_then(|result| {
                    attach(|py| {
                        py_to_json(result.bind(py))
                            .map_err(|error| FlowError::Internal(error.to_string()))
                            .and_then(|value| {
                                serde_json::from_value::<BTreeMap<String, Json>>(value).map_err(
                                    |error| {
                                        FlowError::Internal(format!(
                                            "invalid event metadata injector result: {error}"
                                        ))
                                    },
                                )
                            })
                    })
                });
            if let Err(error) = &result {
                eprintln!("nemo_relay: Python event metadata injector failed: {error}");
            }
            result
        })
    })
}
// ---------------------------------------------------------------------------
// LLM Codec wrapper
// ---------------------------------------------------------------------------

/// Wraps a Python object with ``decode``/``encode`` methods into the Rust
/// [`LlmCodec`] trait so it can be stored in the global codec registry.
///
/// The Python codec object must implement:
/// - ``decode(request: LlmRequest) -> AnnotatedLLMRequest``
/// - ``encode(annotated: AnnotatedLLMRequest, original: LlmRequest) -> LlmRequest``
pub(crate) struct PyLlmCodecWrapper {
    pub py_codec: Py<PyAny>,
}

impl LlmRequestRedaction for PyLlmCodecWrapper {
    fn covers_normalized_input(&self, _original: &LlmRequest) -> bool {
        // The wrapper exposes this capability only for codecs that opt in.
        // edit_request still verifies that the encoder represented the edit.
        true
    }

    fn edit_request(
        &self,
        original: &LlmRequest,
        edits: NormalizedEdits<'_>,
    ) -> FlowResult<Option<LlmRequest>> {
        Ok(nemo_relay_codecs::edit_normalized_request(
            self, original, edits,
        ))
    }
}

impl LlmCodec for PyLlmCodecWrapper {
    fn redaction(&self) -> Option<&dyn LlmRequestRedaction> {
        let enabled = attach(|py| {
            self.py_codec
                .bind(py)
                .getattr(intern!(py, "supports_request_redaction"))
                .and_then(|value| value.extract::<bool>())
        })
        .unwrap_or(false);
        enabled.then_some(self)
    }

    fn decode(&self, request: &LlmRequest) -> FlowResult<AnnotatedLLMRequest> {
        attach(|py| {
            let py_req = PyLLMRequest {
                inner: request.clone(),
            };
            let result = self
                .py_codec
                .call_method1(py, intern!(py, "decode"), (py_req,))
                .map_err(|e| FlowError::Internal(format!("Codec decode() failed: {e}")))?;
            result
                .extract::<PyRef<'_, PyAnnotatedLLMRequest>>(py)
                .map(|request| request.snapshot())
                .map_err(|e| {
                    FlowError::Internal(format!(
                        "Codec decode() returned unexpected type (expected AnnotatedLLMRequest): {e}"
                    ))
                })
        })
    }

    fn encode(
        &self,
        annotated: &AnnotatedLLMRequest,
        original: &LlmRequest,
    ) -> FlowResult<LlmRequest> {
        attach(|py| {
            let py_ann = PyAnnotatedLLMRequest::from(annotated.clone());
            let py_orig = PyLLMRequest {
                inner: original.clone(),
            };
            let result = self
                .py_codec
                .call_method1(py, intern!(py, "encode"), (py_ann, py_orig))
                .map_err(|e| FlowError::Internal(format!("Codec encode() failed: {e}")))?;
            result
                .extract::<PyLLMRequest>(py)
                .map(|r| r.inner)
                .map_err(|e| {
                    FlowError::Internal(format!(
                        "Codec encode() returned unexpected type (expected LlmRequest): {e}"
                    ))
                })
        })
    }
}

// ---------------------------------------------------------------------------
// LLM Response Codec wrapper
// ---------------------------------------------------------------------------

/// Wraps a Python object implementing the ``LlmResponseCodec`` protocol (``decode_response``).
///
/// The Python response codec object must implement:
/// - ``decode_response(response: Any) -> AnnotatedLLMResponse``
pub(crate) struct PyLlmResponseCodecWrapper {
    pub py_codec: Py<PyAny>,
}

impl LlmResponseCodec for PyLlmResponseCodecWrapper {
    fn decode_response(&self, response: &Json) -> FlowResult<AnnotatedLLMResponse> {
        attach(|py| {
            let py_resp = json_to_py(py, response).map_err(|e| {
                FlowError::Internal(format!(
                    "Response codec: failed to convert JSON to Python: {e}"
                ))
            })?;
            let result = self
                .py_codec
                .call_method1(py, intern!(py, "decode_response"), (py_resp,))
                .map_err(|e| {
                    FlowError::Internal(format!("Response codec decode_response() failed: {e}"))
                })?;
            // PyAnnotatedLLMResponse has skip_from_py_object, so use downcast
            // on the bound reference instead of extract.
            let bound = result.bind(py);
            let py_ref: pyo3::PyRef<'_, PyAnnotatedLLMResponse> = bound
                .cast::<PyAnnotatedLLMResponse>()
                .map_err(|e| {
                    FlowError::Internal(format!(
                        "Response codec decode_response() returned unexpected type (expected AnnotatedLLMResponse): {e}"
                    ))
                })?
                .borrow();
            Ok(py_ref.inner.clone())
        })
    }
}

#[cfg(test)]
#[path = "../tests/coverage/py_callable_coverage_tests.rs"]
mod coverage_tests;
