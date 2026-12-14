// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Python-facing API functions for the NeMo Relay runtime.
//!
//! Each `#[pyfunction]` here is registered into the `_native` module and
//! delegates to the corresponding function in [`nemo_relay_runtime::api`].
//! The Python wrapper modules (`nemo_relay.scope`, `nemo_relay.tools`, etc.)
//! re-export these under shorter, idiomatic names.

use std::cell::RefCell;
use std::collections::{BTreeSet, HashSet};
use std::future::Future;
use std::panic::resume_unwind;
use std::sync::Arc;

use nemo_relay_plugin_host::resource_metrics as core_resource_metrics_api;
use nemo_relay_runtime::api::event::DataSchema;
use nemo_relay_runtime::api::llm as core_llm_api;
use nemo_relay_runtime::api::llm::LlmAttributes;
use nemo_relay_runtime::api::registry as core_registry_api;
use nemo_relay_runtime::api::runtime::subscriber_dispatcher::{
    capture_nested_publication_buffer, sync_thread_publication_buffer,
    with_nested_publication_buffer, with_publication_context, with_task_nested_publication_buffer,
    with_task_publication_context,
};
use nemo_relay_runtime::api::runtime::{
    LlmExecutionNextFn, LlmJsonStream, LlmStreamExecutionNextFn, ToolExecutionNextFn,
};
use nemo_relay_runtime::api::runtime::{
    MiddlewareContinuationContext, TASK_SCOPE_STACK, ThreadScopeStackBinding,
    capture_propagation_context as capture_propagation_context_handle,
    capture_propagation_context_with_root as capture_propagation_context_with_root_handle,
    capture_rootless_propagation_context as capture_rootless_propagation_context_handle,
    capture_thread_scope_stack as capture_thread_scope_stack_handle,
    capture_traceparent as capture_traceparent_handle,
    create_scope_stack as create_scope_stack_handle,
    create_scope_stack_from_propagation as create_scope_stack_from_propagation_handle,
    current_scope_stack as current_scope_stack_handle, propagate_scope_to_thread,
    restore_thread_scope_stack as restore_thread_scope_stack_handle,
    scope_stack_active as scope_stack_is_active, set_thread_scope_stack as bind_thread_scope_stack,
    sync_thread_scope_stack as sync_bound_thread_scope_stack, task_scope_top, with_scope_stack,
};
use nemo_relay_runtime::api::scope as core_scope_api;
use nemo_relay_runtime::api::scope::ScopeAttributes;
use nemo_relay_runtime::api::subscriber as core_subscriber_api;
use nemo_relay_runtime::api::tool as core_tool_api;
use nemo_relay_runtime::api::tool::ToolAttributes;
use nemo_relay_types::codec::response::AnnotatedLlmResponse;
use nemo_relay_types::codec::traits::{LlmCodec, LlmResponseCodec};
use nemo_relay_types::error::{FlowError, Result as FlowResult};
use pyo3::IntoPyObjectExt;
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::PySet;
use tokio_stream::StreamExt;
use uuid::Uuid;

use crate::convert::{
    flow_error_to_py_err, invalid_argument_to_py_err, json_to_py, opt_py_to_json,
    opt_py_to_timestamp, py_application_execution_context, py_to_json, py_tool_arguments_to_json,
};
use crate::py_attach::{attach, ensure_native_delivery, try_attach};
use crate::py_callable;
use crate::py_types::{
    PyAnnotatedLLMResponse, PyAnthropicMessagesCodec, PyExecutionOptions,
    PyGeminiGenerateContentCodec, PyLLMAttributes, PyLLMHandle, PyLLMRequest, PyLlmStream,
    PyLogSeverity, PyMetricMeasurement, PyOCIGenAIChatCodec, PyOpenAIChatCodec,
    PyOpenAIResponsesCodec, PyPropagationContext, PyScopeAttributes, PyScopeHandle, PyScopeStack,
    PyScopeType, PyThreadContextState, PyThreadScopeStackBinding, PyToolAttributes,
    PyToolExecutionResult, PyToolHandle,
};

pub(crate) type RustJsonStream = LlmJsonStream;

#[pyfunction(name = "_collect_resource_metrics")]
fn py_collect_resource_metrics(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    safe_future_into_py(py, async {
        let snapshot = core_resource_metrics_api::collect()
            .await
            .map_err(flow_error_to_py_err)?;
        let value = serde_json::to_value(snapshot)
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?;
        attach(|py| json_to_py(py, &value))
    })
}

fn runtime_registration_kind(kind: &str) -> PyResult<core_registry_api::RuntimeRegistrationKind> {
    serde_json::from_value(serde_json::Value::String(kind.to_string())).map_err(|_| {
        pyo3::exceptions::PyValueError::new_err(format!(
            "unknown runtime registration kind: {kind}"
        ))
    })
}

#[pyfunction]
fn register_conditional_middleware_guardrail(
    name: &str,
    kinds: HashSet<String>,
    registration_name: &str,
    guardrail: Py<PyAny>,
) -> PyResult<()> {
    let kinds = kinds
        .iter()
        .map(|kind| runtime_registration_kind(kind))
        .collect::<PyResult<BTreeSet<_>>>()?;
    core_registry_api::register_conditional_middleware_guardrail(
        name,
        kinds,
        registration_name,
        Arc::new(move |kinds, effective_name| {
            py_callable::conditional_middleware_guardrail_decision(|py| {
                let python_kinds = PySet::new(py, kinds.iter().map(|kind| kind.as_str()))?;
                guardrail
                    .call1(py, (python_kinds, effective_name))?
                    .extract::<Option<String>>(py)
            })
        }),
    )
    .map_err(flow_error_to_py_err)
}

#[pyfunction]
fn deregister_conditional_middleware_guardrail(name: &str) -> PyResult<bool> {
    core_registry_api::deregister_conditional_middleware_guardrail(name)
        .map_err(flow_error_to_py_err)
}

#[pyfunction]
#[pyo3(signature = (kinds = None))]
fn list_runtime_registrations(
    py: Python<'_>,
    kinds: Option<HashSet<String>>,
) -> PyResult<Py<PyAny>> {
    let kinds = kinds
        .map(|kinds| {
            kinds
                .iter()
                .map(|kind| runtime_registration_kind(kind))
                .collect::<PyResult<BTreeSet<_>>>()
        })
        .transpose()?;
    let registrations = core_registry_api::list_runtime_registrations(kinds.as_ref())
        .map_err(flow_error_to_py_err)?;
    json_to_py(
        py,
        &serde_json::to_value(registrations)
            .map_err(|error| pyo3::exceptions::PyRuntimeError::new_err(error.to_string()))?,
    )
}

#[pyfunction(name = "_shutdown_default_logging")]
fn py_shutdown_default_logging(py: Python<'_>) -> PyResult<()> {
    py.detach(nemo_relay_logging::shutdown_default_logging)
        .map_err(flow_error_to_py_err)
}

#[pyfunction]
#[pyo3(signature = (level, message, target = String::new(), fields = None))]
fn log(
    py: Python<'_>,
    level: String,
    message: String,
    target: String,
    fields: Option<Py<PyAny>>,
) -> PyResult<()> {
    let fields = fields.map(|value| py_to_json(value.bind(py))).transpose()?;
    let fields = match fields {
        None => serde_json::Map::new(),
        Some(serde_json::Value::Object(fields)) => fields,
        Some(_) => {
            return Err(pyo3::exceptions::PyTypeError::new_err(
                "log fields must be an object",
            ));
        }
    };
    let target = if target.is_empty() {
        "nemo_relay.python".into()
    } else {
        format!("nemo_relay.python.{target}")
    };
    nemo_relay_logging::emit_str(&level, &target, &message, fields).map_err(flow_error_to_py_err)
}

fn python_event_loop_running(py: Python<'_>) -> PyResult<bool> {
    match py.import("asyncio")?.call_method0("get_running_loop") {
        Ok(_) => Ok(true),
        Err(error) if error.is_instance_of::<pyo3::exceptions::PyRuntimeError>(py) => Ok(false),
        Err(error) => Err(error),
    }
}

#[pyclass]
struct SafeFutureCanceller {
    sender: Option<tokio::sync::oneshot::Sender<()>>,
}

#[pymethods]
impl SafeFutureCanceller {
    fn __call__(&mut self, future: &Bound<'_, PyAny>) -> PyResult<()> {
        if future.call_method0("cancelled")?.is_truthy()?
            && let Some(sender) = self.sender.take()
        {
            let _ = sender.send(());
        }
        Ok(())
    }
}

#[pyclass]
struct SafeFutureCompleter {
    future: Py<PyAny>,
    result: Option<PyResult<Py<PyAny>>>,
}

#[pymethods]
impl SafeFutureCompleter {
    fn __call__(&mut self, py: Python<'_>) -> PyResult<()> {
        let future = self.future.bind(py);
        if future.call_method0("cancelled")?.is_truthy()? {
            return Ok(());
        }
        match self.result.take().expect("future completion result") {
            Ok(value) => future.call_method1("set_result", (value.bind(py),))?,
            Err(error) => future.call_method1("set_exception", (error.into_bound_py_any(py)?,))?,
        };
        Ok(())
    }
}

pub(crate) fn panic_message(panic: &(dyn std::any::Any + Send)) -> &str {
    if let Some(message) = panic.downcast_ref::<&str>() {
        message
    } else if let Some(message) = panic.downcast_ref::<String>() {
        message.as_str()
    } else {
        "unknown error"
    }
}

pub(crate) fn safe_future_into_py<'py, F, T>(
    py: Python<'py>,
    future: F,
) -> PyResult<Bound<'py, PyAny>>
where
    F: Future<Output = PyResult<T>> + Send + 'static,
    T: for<'a> IntoPyObject<'a> + Send + 'static,
{
    ensure_native_delivery()?;
    let locals = pyo3_async_runtimes::tokio::get_current_locals(py)?;
    let event_loop = locals.event_loop(py).unbind();
    let python_future = event_loop.bind(py).call_method0("create_future")?.unbind();
    let (cancel_sender, mut cancel_receiver) = tokio::sync::oneshot::channel();
    python_future.call_method1(
        py,
        "add_done_callback",
        (SafeFutureCanceller {
            sender: Some(cancel_sender),
        },),
    )?;
    let completion_future = python_future.clone_ref(py);
    crate::py_runtime::get_runtime()?.spawn(async move {
        let mut task = tokio::spawn(pyo3_async_runtimes::tokio::scope(locals, future));
        let result = tokio::select! {
            result = &mut task => Some(
                match result {
                    Ok(result) => result,
                    Err(error) if error.is_panic() => Err(pyo3_async_runtimes::err::RustPanic::new_err(
                        format!("rust future panicked: {}", panic_message(error.into_panic().as_ref())),
                    )),
                    Err(error) => Err(pyo3::exceptions::PyRuntimeError::new_err(error.to_string())),
                },
            ),
            _ = &mut cancel_receiver => {
                task.abort();
                let _ = task.await;
                None
            },
        };
        let Some(result) = result else { return };
        try_attach(|py| {
            let loop_is_closed = event_loop
                .bind(py)
                .call_method0("is_closed")
                .and_then(|closed| closed.is_truthy())
                .unwrap_or(true);
            if loop_is_closed {
                return;
            }
            let _ = event_loop.bind(py).call_method1(
                "call_soon_threadsafe",
                (SafeFutureCompleter {
                    future: completion_future,
                    result: Some(result.and_then(|value| value.into_py_any(py))),
                },),
            );
        });
    });
    Ok(python_future.into_bound(py))
}

fn with_python_context<T>(py: Python<'_>, f: impl FnOnce() -> T) -> PyResult<T> {
    with_python_scope_stack(py, || {
        with_publication_context(py_callable::capture_python_publication_context(), f)
    })
}

/// Poll synchronous middleware on a helper thread and propagate its result or panic.
fn block_on_sync_middleware<F, T>(future: F) -> FlowResult<T>
where
    F: Future<Output = FlowResult<T>> + Send,
    T: Send,
{
    let runtime =
        crate::py_runtime::get_runtime().map_err(|error| FlowError::Internal(error.to_string()))?;
    // Poll on a Rust helper thread even outside Tokio: constructing boxed
    // child futures while polling can still exceed Python's small thread stack.
    // The caller waits synchronously, and reentrant Tokio calls stay supported.
    std::thread::scope(|scope| {
        scope
            .spawn(move || runtime.block_on(future))
            .join()
            .unwrap_or_else(|panic| resume_unwind(panic))
    })
}

fn run_standalone_middleware<'py, F, T, C>(
    py: Python<'py>,
    future: F,
    convert: C,
) -> PyResult<Bound<'py, PyAny>>
where
    F: Future<Output = FlowResult<T>> + Send + 'static,
    T: Send + 'static,
    C: Fn(Python<'_>, T) -> PyResult<Py<PyAny>> + Send + 'static,
{
    let (scope_stack, publication_buffer) = with_python_scope_stack(py, || {
        (
            current_scope_stack_handle(),
            capture_nested_publication_buffer(),
        )
    })?;
    let publication_context = py_callable::capture_python_publication_context();
    if !python_event_loop_running(py)? {
        let result = py
            .detach(|| {
                let future = py_callable::PY_AWAITABLES_ALLOWED
                    .scope(false, TASK_SCOPE_STACK.scope(scope_stack, future));
                let future = with_task_publication_context(publication_context, future);
                let future = with_task_nested_publication_buffer(publication_buffer, future);
                block_on_sync_middleware(future)
            })
            .map_err(flow_error_to_py_err)?;
        return convert(py, result).map(|value| value.into_bound(py));
    }
    safe_future_into_py(py, async move {
        let result = with_task_nested_publication_buffer(
            publication_buffer,
            with_task_publication_context(
                publication_context,
                TASK_SCOPE_STACK.scope(scope_stack, future),
            ),
        )
        .await
        .map_err(flow_error_to_py_err)?;
        attach(|py| convert(py, result))
    })
}

fn py_llm_response_codec(
    response_codec: Option<&Bound<'_, PyAny>>,
) -> Option<Arc<dyn LlmResponseCodec>> {
    response_codec.and_then(|c| -> Option<Arc<dyn LlmResponseCodec>> {
        if c.is_none() {
            return None;
        }
        // Try to extract as a built-in codec first (avoids Python method dispatch overhead)
        if let Ok(builtin) = c.extract::<pyo3::PyRef<'_, PyOpenAIChatCodec>>() {
            return Some(builtin.inner_response_codec.clone());
        }
        if let Ok(builtin) = c.extract::<pyo3::PyRef<'_, PyOpenAIResponsesCodec>>() {
            return Some(builtin.inner_response_codec.clone());
        }
        if let Ok(builtin) = c.extract::<pyo3::PyRef<'_, PyAnthropicMessagesCodec>>() {
            return Some(builtin.inner_response_codec.clone());
        }
        if let Ok(builtin) = c.extract::<pyo3::PyRef<'_, PyOCIGenAIChatCodec>>() {
            return Some(builtin.inner_response_codec.clone());
        }
        if let Ok(builtin) = c.extract::<pyo3::PyRef<'_, PyGeminiGenerateContentCodec>>() {
            return Some(builtin.inner_response_codec.clone());
        }
        // Fall back to wrapping the Python object as a custom response codec
        Some(Arc::new(py_callable::PyLlmResponseCodecWrapper {
            py_codec: c.clone().unbind(),
        }))
    })
}

fn py_llm_codec(codec: Option<&Bound<'_, PyAny>>) -> Option<Arc<dyn LlmCodec>> {
    codec.and_then(|codec| -> Option<Arc<dyn LlmCodec>> {
        if codec.is_none() {
            return None;
        }
        if let Ok(builtin) = codec.extract::<pyo3::PyRef<'_, PyOpenAIChatCodec>>() {
            return Some(builtin.inner_codec.clone());
        }
        if let Ok(builtin) = codec.extract::<pyo3::PyRef<'_, PyOpenAIResponsesCodec>>() {
            return Some(builtin.inner_codec.clone());
        }
        if let Ok(builtin) = codec.extract::<pyo3::PyRef<'_, PyAnthropicMessagesCodec>>() {
            return Some(builtin.inner_codec.clone());
        }
        if let Ok(builtin) = codec.extract::<pyo3::PyRef<'_, PyOCIGenAIChatCodec>>() {
            return Some(builtin.inner_codec.clone());
        }
        if let Ok(builtin) = codec.extract::<pyo3::PyRef<'_, PyGeminiGenerateContentCodec>>() {
            return Some(builtin.inner_codec.clone());
        }
        Some(Arc::new(py_callable::PyLlmCodecWrapper {
            py_codec: codec.clone().unbind(),
        }))
    })
}

fn py_annotated_llm_response(
    annotated_response: Option<&Bound<'_, PyAny>>,
) -> PyResult<Option<Arc<AnnotatedLlmResponse>>> {
    let Some(annotated_response) = annotated_response else {
        return Ok(None);
    };
    if annotated_response.is_none() {
        return Ok(None);
    }

    if let Ok(response) = annotated_response.cast::<PyAnnotatedLLMResponse>() {
        let response = response.borrow();
        return Ok(Some(Arc::new(response.inner.clone())));
    }

    let value = py_to_json(annotated_response)?;
    serde_json::from_value::<AnnotatedLlmResponse>(value)
        .map(|response| Some(Arc::new(response)))
        .map_err(|error| {
            PyErr::new::<pyo3::exceptions::PyValueError, _>(format!(
                "invalid annotated_response: {error}"
            ))
        })
}

pub(crate) async fn forward_stream_to_channel(
    mut stream: RustJsonStream,
    tx: tokio::sync::mpsc::Sender<FlowResult<serde_json::Value>>,
    mut cancel: tokio::sync::watch::Receiver<bool>,
    closed: tokio::sync::watch::Sender<Option<Result<(), String>>>,
    finalizer_error: Arc<std::sync::Mutex<Option<FlowError>>>,
) {
    let mut stream_failed = false;
    loop {
        if *cancel.borrow() {
            break;
        }
        let item = tokio::select! {
            _ = cancel.changed() => break,
            item = stream.next() => item,
        };
        let Some(item) = item else {
            break;
        };
        let failed = item.is_err();
        tokio::select! {
            _ = cancel.changed() => break,
            result = tx.send(item) => {
                if result.is_err() {
                    break;
                }
                stream_failed |= failed;
            }
        }
    }
    let outcome = stream.close_outcome().await;
    if !stream_failed {
        *finalizer_error.lock().expect("stream finalizer error") = outcome.finalizer.err();
    }
    closed.send_replace(Some(outcome.cleanup.map_err(|error| error.to_string())));
}

// ---------------------------------------------------------------------------
// Scope stack creation
// ---------------------------------------------------------------------------

/// Inspect a selected Python binding without synchronizing or activating a stack.
#[pyfunction]
#[pyo3(signature = (stack=None))]
pub fn current_scope_stack_snapshot(
    stack: Option<&PyScopeStack>,
) -> PyResult<Option<crate::py_types::PyScopeStackSnapshot>> {
    let snapshot = match stack {
        Some(stack) => {
            nemo_relay_runtime::api::runtime::scope_stack_snapshot(&stack.inner).map(Some)
        }
        None => nemo_relay_runtime::api::runtime::current_scope_stack_snapshot(),
    };
    snapshot
        .map(|snapshot| snapshot.map(|inner| crate::py_types::PyScopeStackSnapshot { inner }))
        .map_err(flow_error_to_py_err)
}

/// Create a new isolated scope stack with its own root scope.
///
/// Returns:
///     A ``ScopeStack`` that can be used for per-request or per-task isolation.
#[pyfunction]
pub fn create_scope_stack() -> PyScopeStack {
    PyScopeStack {
        inner: create_scope_stack_handle(),
        publication_buffer: None,
        execution_context: None,
        is_explicit_fork: false,
    }
}

/// Copy the selected active stack and its execution context without binding it.
#[pyfunction]
#[pyo3(signature = (stack=None))]
pub fn fork_scope_stack(py: Python<'_>, stack: Option<&PyScopeStack>) -> PyResult<PyScopeStack> {
    match stack {
        Some(stack) => with_selected_scope_stack(py, stack, || copy_scope_stack(Some(stack)))?,
        None => copy_scope_stack(None),
    }
}

fn copy_scope_stack(stack: Option<&PyScopeStack>) -> PyResult<PyScopeStack> {
    if stack.is_none() && !scope_stack_is_active() {
        return Err(pyo3::exceptions::PyRuntimeError::new_err(
            "cannot fork scope stack without an active Relay context",
        ));
    }
    let (context, publication_buffer) = match stack {
        Some(stack) => match &stack.execution_context {
            Some(context) => (context.clone(), stack.publication_buffer.clone()),
            None if Arc::ptr_eq(&current_scope_stack_handle(), &stack.inner) => (
                MiddlewareContinuationContext::capture(),
                capture_nested_publication_buffer(),
            ),
            None => (
                MiddlewareContinuationContext::from_scope_stack(stack.inner.clone()),
                stack.publication_buffer.clone(),
            ),
        },
        None => (
            MiddlewareContinuationContext::capture(),
            capture_nested_publication_buffer(),
        ),
    };
    let context = match stack {
        Some(stack) => context.isolated_with_scope_stack(&stack.inner),
        None => context.isolated(),
    }
    .map_err(flow_error_to_py_err)?;
    Ok(PyScopeStack {
        inner: context.scope_stack(),
        publication_buffer,
        execution_context: Some(context),
        is_explicit_fork: true,
    })
}

thread_local! {
    static FORK_ORIGIN: RefCell<Option<PyThreadContextState>> = const { RefCell::new(None) };
    static BOUND_SCOPE_STACK: RefCell<Option<Py<PyScopeStack>>> = const { RefCell::new(None) };
}

fn replace_bound_scope_stack(stack: Option<Py<PyScopeStack>>) {
    drop(BOUND_SCOPE_STACK.with(|bound| bound.replace(stack)));
}

fn capture_python_thread_context() -> PyThreadContextState {
    PyThreadContextState {
        inner: capture_thread_scope_stack_handle(),
        scope_override: nemo_relay_runtime::api::runtime::current_scope_stack_override(),
        execution_context: MiddlewareContinuationContext::capture(),
    }
}

fn restore_python_thread_context(state: &PyThreadContextState) {
    state.execution_context.sync_thread_binding(false);
    restore_thread_scope_stack_handle(state.inner.clone());
    nemo_relay_runtime::api::runtime::scope_stack::restore_scope_stack_override(
        state.scope_override.clone(),
    );
}

fn synchronize_forked_context(stack: &PyScopeStack) -> bool {
    if stack.is_explicit_fork
        && let Some(context) = &stack.execution_context
    {
        FORK_ORIGIN.with(|origin| {
            let mut origin = origin.borrow_mut();
            if origin.is_none() {
                *origin = Some(capture_python_thread_context());
            }
        });
        context.sync_thread_binding(true);
        sync_thread_publication_buffer(stack.publication_buffer.clone());
        true
    } else {
        let origin = FORK_ORIGIN.with(|origin| origin.borrow_mut().take());
        if let Some(origin) = origin {
            restore_python_thread_context(&origin);
        }
        false
    }
}

struct SyncedThreadScopeStack(Option<ThreadScopeStackBinding>);

impl Drop for SyncedThreadScopeStack {
    fn drop(&mut self) {
        if let Some(binding) = self.0.take() {
            restore_thread_scope_stack_handle(binding);
        }
    }
}

fn with_selected_scope_stack<T>(
    py: Python<'_>,
    stack: &PyScopeStack,
    f: impl FnOnce() -> T,
) -> PyResult<T> {
    if stack.is_explicit_fork
        && let Some(context) = &stack.execution_context
    {
        let _binding = context.enter_thread_binding(true);
        return Ok(with_nested_publication_buffer(
            stack.publication_buffer.clone(),
            f,
        ));
    }
    let publication_buffer = match py_callable::python_publication_scope(py)? {
        Some(publication_scope) => publication_scope.get().publication_buffer.clone(),
        None => stack.publication_buffer.clone(),
    };
    let _binding = SyncedThreadScopeStack(Some(capture_thread_scope_stack_handle()));
    sync_bound_thread_scope_stack(stack.inner.clone());
    Ok(with_scope_stack(stack.inner.clone(), || {
        with_nested_publication_buffer(publication_buffer, f)
    }))
}

pub(crate) fn with_python_scope_stack<T>(py: Python<'_>, f: impl FnOnce() -> T) -> PyResult<T> {
    let Some(scope_stack_var) = py_callable::python_scope_stack_var(py)? else {
        return Ok(f());
    };
    let stack = match py_callable::python_context_scope_stack(scope_stack_var)? {
        Some(stack) => stack,
        None if scope_stack_is_active() => return Ok(f()),
        None => {
            let stack = Bound::new(py, create_scope_stack())?;
            scope_stack_var.call_method1(intern!(py, "set"), (&stack,))?;
            stack
        }
    };
    with_selected_scope_stack(py, stack.get(), f)
}

/// Capture a transport-neutral context from the current Relay scope stack.
#[pyfunction]
pub fn capture_propagation_context(py: Python<'_>) -> PyResult<PyPropagationContext> {
    with_python_scope_stack(py, capture_propagation_context_handle)?
        .map(|inner| PyPropagationContext { inner })
        .map_err(flow_error_to_py_err)
}

/// Capture a context without a propagation root UUID.
#[pyfunction]
pub fn capture_rootless_propagation_context(py: Python<'_>) -> PyResult<PyPropagationContext> {
    with_python_scope_stack(py, capture_rootless_propagation_context_handle)?
        .map(|inner| PyPropagationContext { inner })
        .map_err(flow_error_to_py_err)
}

/// Capture a context with an application-supplied stable session root UUID.
#[pyfunction]
pub fn capture_propagation_context_with_root(
    py: Python<'_>,
    root_uuid: Option<&str>,
) -> PyResult<PyPropagationContext> {
    let root_uuid = root_uuid
        .map(Uuid::parse_str)
        .transpose()
        .map_err(|error| PyErr::new::<pyo3::exceptions::PyValueError, _>(error.to_string()))?;
    with_python_scope_stack(py, || {
        capture_propagation_context_with_root_handle(root_uuid)
    })?
    .map(|inner| PyPropagationContext { inner })
    .map_err(flow_error_to_py_err)
}

/// Capture the current Relay context as a W3C ``traceparent`` value.
#[pyfunction]
pub fn capture_traceparent(py: Python<'_>) -> PyResult<String> {
    with_python_scope_stack(py, capture_traceparent_handle)?.map_err(flow_error_to_py_err)
}

/// Create an isolated scope stack seeded from a received propagation context.
#[pyfunction]
pub fn create_scope_stack_from_propagation(
    context: &PyPropagationContext,
) -> PyResult<PyScopeStack> {
    create_scope_stack_from_propagation_handle(&context.inner)
        .map(|inner| PyScopeStack {
            inner,
            publication_buffer: None,
            execution_context: None,
            is_explicit_fork: false,
        })
        .map_err(flow_error_to_py_err)
}

/// Bind a ``ScopeStack`` to the current thread's thread-local storage.
///
/// This ensures that subsequent NeMo Relay API calls on this thread use the given
/// scope stack rather than a default one. Primarily useful when propagating
/// scope context into worker threads (e.g. ``ThreadPoolExecutor``).
///
/// Args:
///     stack: The ``ScopeStack`` to bind to the current thread.
#[pyfunction]
#[pyo3(signature = (stack, publication_scope=None))]
pub fn set_thread_scope_stack(stack: Py<PyScopeStack>, publication_scope: Option<&PyScopeStack>) {
    let scope_stack = stack.get();
    if !synchronize_forked_context(scope_stack) {
        bind_thread_scope_stack(scope_stack.inner.clone());
        sync_thread_publication_buffer(match publication_scope {
            Some(publication_scope) => publication_scope.publication_buffer.clone(),
            None => scope_stack.publication_buffer.clone(),
        });
    }
    replace_bound_scope_stack(Some(stack));
}

/// Capture the scope stack currently installed in native thread-local storage.
#[pyfunction]
pub fn capture_thread_scope_stack(py: Python<'_>) -> PyThreadScopeStackBinding {
    PyThreadScopeStackBinding {
        state: capture_python_thread_context(),
        fork_origin: FORK_ORIGIN.with(|origin| origin.borrow().clone()),
        bound: BOUND_SCOPE_STACK
            .with(|bound| bound.borrow().as_ref().map(|stack| stack.clone_ref(py))),
    }
}

/// Restore a complete native thread binding captured by
/// `capture_thread_scope_stack`.
#[pyfunction]
pub fn restore_thread_scope_stack(py: Python<'_>, binding: &PyThreadScopeStackBinding) {
    FORK_ORIGIN.with(|origin| *origin.borrow_mut() = binding.fork_origin.clone());
    restore_python_thread_context(&binding.state);
    replace_bound_scope_stack(binding.bound.as_ref().map(|stack| stack.clone_ref(py)));
}

/// Return whether the current execution context has an explicitly-initialized
/// scope stack.
///
/// Returns ``True`` if ``set_thread_scope_stack`` has been called on the
/// current thread, or the caller is inside a tokio task with a task-local
/// scope stack. Returns ``False`` when only the auto-created default is
/// present.
///
/// .. note::
///     The Python-level ``nemo_relay.scope_stack_active()`` wrapper also
///     checks the ``contextvars.ContextVar`` and should be preferred in
///     Python code. This native function is useful for non-async contexts
///     where ``contextvars`` are not involved.
#[pyfunction]
#[pyo3(name = "scope_stack_active")]
pub fn py_scope_stack_active() -> bool {
    scope_stack_is_active()
}

#[pyfunction]
fn active_scope_stack(py: Python<'_>) -> PyResult<Option<Py<PyScopeStack>>> {
    let Ok(inner) = propagate_scope_to_thread() else {
        return Ok(None);
    };
    let bound = BOUND_SCOPE_STACK.with(|bound| {
        bound
            .borrow()
            .as_ref()
            .filter(|stack| Arc::ptr_eq(&stack.get().inner, &inner))
            .map(|stack| stack.clone_ref(py))
    });
    match bound {
        Some(stack) => Ok(Some(stack)),
        None => Py::new(
            py,
            PyScopeStack {
                inner,
                publication_buffer: capture_nested_publication_buffer(),
                execution_context: None,
                is_explicit_fork: false,
            },
        )
        .map(Some),
    }
}

// ---------------------------------------------------------------------------
// Scope / handle operations
// ---------------------------------------------------------------------------

/// Return the current scope handle from the task-local scope stack.
///
/// Returns the topmost `ScopeHandle` or raises `RuntimeError` if the
/// scope stack is empty.
#[pyfunction]
#[pyo3(signature = () -> "ScopeHandle", text_signature = "() -> ScopeHandle")]
fn get_handle(py: Python<'_>) -> PyResult<PyScopeHandle> {
    with_python_scope_stack(py, core_scope_api::get_handle)?
        .map(PyScopeHandle::from)
        .map_err(flow_error_to_py_err)
}

/// Push a new child scope onto the scope stack.
///
/// Args:
///     name: Human-readable scope name (e.g. ``"my-agent"``).
///     scope_type: The kind of scope (``ScopeType.Agent``, etc.).
///     handle: Optional parent scope. Defaults to the current top of stack.
///     attributes: Optional bitflags (e.g. ``ScopeAttributes.PARALLEL``).
///     data: Optional JSON-serializable application payload stored on the scope handle.
///     metadata: Optional JSON-serializable metadata recorded on the start event.
///     input: Optional JSON-serializable semantic input payload for the scope start event.
///     timestamp: Optional timezone-aware ``datetime.datetime`` recorded as the handle
///         start time and on the emitted start event. When omitted, the current
///         runtime time is used.
///
/// Returns:
///     The newly created ``ScopeHandle``.
///
/// Raises:
///     RuntimeError: If the scope stack is empty and no parent handle is given.
///     TypeError: If ``timestamp`` is not a ``datetime.datetime``.
///     ValueError: If ``timestamp`` is a naive datetime.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    name: "str",
    scope_type: "ScopeType",
    *,
    handle: "ScopeHandle | None"=None,
    attributes: "ScopeAttributes | None"=None,
	    data: "object | None"=None,
	    metadata: "object | None"=None,
	    input: "object | None"=None,
	    timestamp: "datetime.datetime | None"=None
) -> "ScopeHandle", text_signature = "(name: str, scope_type: ScopeType, *, handle: ScopeHandle | None = None, attributes: ScopeAttributes | None = None, data: object | None = None, metadata: object | None = None, input: object | None = None, timestamp: datetime.datetime | None = None) -> ScopeHandle")]
fn push_scope(
    py: Python<'_>,
    name: &str,
    scope_type: PyScopeType,
    handle: Option<PyScopeHandle>,
    attributes: Option<PyScopeAttributes>,
    data: Option<&Bound<'_, PyAny>>,
    metadata: Option<&Bound<'_, PyAny>>,
    input: Option<&Bound<'_, PyAny>>,
    timestamp: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyScopeHandle> {
    let attrs = attributes
        .map(|a| a.inner)
        .unwrap_or(ScopeAttributes::empty());
    let d = opt_py_to_json(data)?;
    let meta = opt_py_to_json(metadata)?;
    let input = opt_py_to_json(input)?;
    let timestamp = opt_py_to_timestamp(timestamp)?;
    with_python_context(py, || {
        core_scope_api::push_scope(
            core_scope_api::PushScopeParams::builder()
                .name(name)
                .scope_type(scope_type.into())
                .parent_opt(handle.as_ref().map(|h| &h.inner))
                .attributes(attrs)
                .data_opt(d)
                .metadata_opt(meta)
                .input_opt(input)
                .timestamp_opt(timestamp)
                .build(),
        )
    })?
    .map(PyScopeHandle::from)
    .map_err(flow_error_to_py_err)
}

/// Remove a scope from the stack and emit an ``End`` event.
///
/// Args:
///     handle: The current top-of-stack scope handle returned by ``push``.
///     output: Optional JSON-serializable semantic output payload for the scope end event.
///     metadata: Optional JSON-serializable metadata to append to the metadata set when the scope was created.
///     timestamp: Optional timezone-aware ``datetime.datetime`` for the emitted end event.
///         When omitted, the runtime default end timestamp is used.
///
/// Raises:
///     RuntimeError: If the scope is not the current top scope or is not found
///         on the stack.
///     ValueError: If ``output`` or ``metadata`` cannot be converted to JSON-compatible data.
///     TypeError: If ``timestamp`` is not a ``datetime.datetime``.
///     ValueError: If ``timestamp`` is a naive datetime.
#[pyfunction]
#[pyo3(signature = (handle: "ScopeHandle", output: "object | None"=None, metadata: "object | None"=None, timestamp: "datetime.datetime | None"=None) -> "None", text_signature = "(handle: ScopeHandle, output: object | None = None, metadata: object | None = None, timestamp: datetime.datetime | None = None) -> None")]
fn pop_scope(
    py: Python<'_>,
    handle: &PyScopeHandle,
    output: Option<&Bound<'_, PyAny>>,
    metadata: Option<&Bound<'_, PyAny>>,
    timestamp: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let output = opt_py_to_json(output)?;
    let metadata = opt_py_to_json(metadata)?;
    let timestamp = opt_py_to_timestamp(timestamp)?;
    with_python_context(py, || {
        core_scope_api::pop_scope(
            core_scope_api::PopScopeParams::builder()
                .handle_uuid(&handle.inner.uuid)
                .output_opt(output)
                .metadata_opt(metadata)
                .timestamp_opt(timestamp)
                .build(),
        )
    })?
    .map_err(flow_error_to_py_err)
}

/// Emit a ``Mark`` event under the current or specified scope.
///
/// Args:
///     name: Event name.
///     handle: Optional parent scope handle. Defaults to current top of stack.
///     data: Optional JSON-serializable application data.
///     data_schema: Optional object with string ``name`` and ``version`` fields.
///     metadata: Optional JSON-serializable metadata.
///     severity: Optional typed severity used by OpenTelemetry log export.
///     timestamp: Optional timezone-aware ``datetime.datetime`` for the emitted mark event.
///         When omitted, the current runtime time is used.
///
/// Raises:
///     TypeError: If ``timestamp`` is not a ``datetime.datetime``.
///     ValueError: If ``timestamp`` is a naive datetime.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    name: "str",
    *,
	    handle: "ScopeHandle | None"=None,
	    data: "object | None"=None,
	    data_schema: "dict[str, str] | None"=None,
	    metadata: "object | None"=None,
	    severity: "LogSeverity | None"=None,
	    timestamp: "datetime.datetime | None"=None
) -> "None", text_signature = "(name: str, *, handle: ScopeHandle | None = None, data: object | None = None, data_schema: dict[str, str] | None = None, metadata: object | None = None, severity: LogSeverity | None = None, timestamp: datetime.datetime | None = None) -> None")]
fn event(
    py: Python<'_>,
    name: &str,
    handle: Option<PyScopeHandle>,
    data: Option<&Bound<'_, PyAny>>,
    data_schema: Option<&Bound<'_, PyAny>>,
    metadata: Option<&Bound<'_, PyAny>>,
    severity: Option<PyLogSeverity>,
    timestamp: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let data = opt_py_to_json(data)?;
    let data_schema = data_schema
        .map(py_to_json)
        .transpose()?
        .map(serde_json::from_value::<DataSchema>)
        .transpose()
        .map_err(|error| {
            pyo3::exceptions::PyValueError::new_err(format!(
                "data_schema must contain string name and version fields: {error}"
            ))
        })?;
    let metadata = opt_py_to_json(metadata)?;
    let timestamp = opt_py_to_timestamp(timestamp)?;
    with_python_context(py, || {
        core_scope_api::event(
            core_scope_api::EmitMarkEventParams::builder()
                .name(name)
                .parent_opt(handle.as_ref().map(|h| &h.inner))
                .data_opt(data)
                .data_schema_opt(data_schema)
                .metadata_opt(metadata)
                .severity_opt(severity.map(Into::into))
                .timestamp_opt(timestamp)
                .build(),
        )
    })?
    .map_err(flow_error_to_py_err)
}

/// Emit one validated metric mark under the current or specified scope.
#[pyfunction]
#[pyo3(signature = (
    name: "str",
    measurements: "list[MetricMeasurement]",
    *,
    handle: "ScopeHandle | None"=None,
    metadata: "object | None"=None,
    timestamp: "datetime.datetime | None"=None
) -> "None", text_signature = "(name: str, measurements: list[MetricMeasurement], *, handle: ScopeHandle | None = None, metadata: object | None = None, timestamp: datetime.datetime | None = None) -> None")]
fn metric(
    py: Python<'_>,
    name: &str,
    measurements: Vec<PyMetricMeasurement>,
    handle: Option<PyScopeHandle>,
    metadata: Option<&Bound<'_, PyAny>>,
    timestamp: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let metadata = opt_py_to_json(metadata)?;
    let timestamp = opt_py_to_timestamp(timestamp)?;
    with_python_context(py, || {
        core_scope_api::metric(
            core_scope_api::EmitMetricEventParams::builder()
                .name(name)
                .measurements(
                    measurements
                        .into_iter()
                        .map(|measurement| measurement.inner)
                        .collect(),
                )
                .parent_opt(handle.as_ref().map(|h| &h.inner))
                .metadata_opt(metadata)
                .timestamp_opt(timestamp)
                .build(),
        )
    })?
    .map_err(invalid_argument_to_py_err)
}

// ---------------------------------------------------------------------------
// Tool lifecycle
// ---------------------------------------------------------------------------

/// Begin a tool call — creates a ``ToolHandle`` and emits a ``Start`` event.
///
/// This is the manual (non-execute) entry point: callers are responsible
/// for invoking the tool themselves and later calling ``tool_call_end``.
/// Sanitize-request guardrails affect the emitted start-event payload; request
/// and execution intercepts run only through ``tool_call_execute``.
///
/// Args:
///     name: Tool name.
///     args: JSON-serializable tool arguments recorded on the start event after
///         sanitize-request guardrails.
///     handle: Optional parent scope handle.
///     attributes: Optional ``ToolAttributes`` bitflags.
///     data: Optional JSON-serializable application payload stored on the tool handle.
///     metadata: Optional JSON-serializable metadata recorded on the start event.
///     tool_call_id: Optional provider-specific tool-call correlation ID.
///     timestamp: Optional timezone-aware ``datetime.datetime`` recorded as the handle
///         start time and on the emitted start event. When omitted, the current
///         runtime time is used.
///
/// Returns:
///     A ``ToolHandle`` that must be passed to ``tool_call_end``.
///
/// Raises:
///     TypeError: If ``timestamp`` is not a ``datetime.datetime``.
///     ValueError: If ``timestamp`` is a naive datetime.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    name: "str",
    args: "object",
    *,
    handle: "ScopeHandle | None"=None,
    attributes: "ToolAttributes | None"=None,
	    data: "object | None"=None,
	    metadata: "object | None"=None,
	    tool_call_id: "str | None"=None,
	    timestamp: "datetime.datetime | None"=None
) -> "ToolHandle", text_signature = "(name: str, args: object, *, handle: ScopeHandle | None = None, attributes: ToolAttributes | None = None, data: object | None = None, metadata: object | None = None, tool_call_id: str | None = None, timestamp: datetime.datetime | None = None) -> ToolHandle")]
fn tool_call(
    py: Python<'_>,
    name: &str,
    args: &Bound<'_, PyAny>,
    handle: Option<PyScopeHandle>,
    attributes: Option<PyToolAttributes>,
    data: Option<&Bound<'_, PyAny>>,
    metadata: Option<&Bound<'_, PyAny>>,
    tool_call_id: Option<String>,
    timestamp: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyToolHandle> {
    let args_json = py_to_json(args)?;
    let attrs = attributes
        .map(|a| a.inner)
        .unwrap_or(ToolAttributes::empty());
    let data = opt_py_to_json(data)?;
    let metadata = opt_py_to_json(metadata)?;
    let timestamp = opt_py_to_timestamp(timestamp)?;
    with_python_context(py, || {
        core_tool_api::tool_call(
            core_tool_api::ToolCallParams::builder()
                .name(name)
                .args(args_json)
                .parent_opt(handle.as_ref().map(|h| &h.inner))
                .attributes(attrs)
                .data_opt(data)
                .metadata_opt(metadata)
                .tool_call_id_opt(tool_call_id)
                .timestamp_opt(timestamp)
                .build(),
        )
    })?
    .map(PyToolHandle::from)
    .map_err(flow_error_to_py_err)
}

/// End a tool call — records the result and emits an ``End`` event.
///
/// Sanitize-response guardrails affect the emitted end-event payload; response
/// intercepts run only through ``tool_call_execute``.
///
/// Args:
///     handle: The ``ToolHandle`` returned by ``tool_call``.
///     result: JSON-serializable tool result recorded on the end event after
///         sanitize-response guardrails unless it sanitizes to JSON null.
///     data: Optional JSON-serializable payload used when the sanitized result is JSON null.
///     metadata: Optional JSON-serializable metadata recorded on the end event.
///     timestamp: Optional timezone-aware ``datetime.datetime`` for the emitted end event.
///         When omitted, the runtime default end timestamp is used.
///
/// Raises:
///     TypeError: If ``timestamp`` is not a ``datetime.datetime``.
///     ValueError: If ``timestamp`` is a naive datetime.
#[pyfunction]
#[pyo3(signature = (
    handle: "ToolHandle",
    result: "ToolExecutionResult",
	    *,
	    data: "object | None"=None,
	    metadata: "object | None"=None,
	    timestamp: "datetime.datetime | None"=None
) -> "None", text_signature = "(handle: ToolHandle, result: ToolExecutionResult, *, data: object | None = None, metadata: object | None = None, timestamp: datetime.datetime | None = None) -> None")]
fn tool_call_end(
    py: Python<'_>,
    handle: &PyToolHandle,
    result: PyToolExecutionResult,
    data: Option<&Bound<'_, PyAny>>,
    metadata: Option<&Bound<'_, PyAny>>,
    timestamp: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let execution_result = result.to_inner(py)?;
    let data = opt_py_to_json(data)?;
    let metadata = opt_py_to_json(metadata)?;
    let timestamp = opt_py_to_timestamp(timestamp)?;
    with_python_context(py, || {
        core_tool_api::tool_call_end(
            core_tool_api::ToolCallEndParams::builder()
                .handle(&handle.inner)
                .execution_result(execution_result)
                .data_opt(data)
                .metadata_opt(metadata)
                .timestamp_opt(timestamp)
                .build(),
        )
    })?
    .map_err(flow_error_to_py_err)
}

/// Execute a tool call through the full middleware pipeline.
///
/// Runs conditional-execution guardrails (on raw args) → request intercepts →
/// sanitize-request guardrails (for the emitted ``Start`` event payload) →
/// execution intercepts → the supplied function → sanitize-response
/// guardrails (for the emitted ``End`` event payload), then returns the final
/// result. On rejection, only a standalone ``Mark`` event is emitted (no
/// ``Start``/``End`` pair) and ``GuardrailRejected`` is raised.
///
/// Args:
///     name: Tool name.
///     args: JSON-serializable tool arguments.
///     func: An async callable ``(args) -> ToolExecutionResult`` that performs the tool work.
///     handle: Optional parent scope handle.
///     attributes: Optional ``ToolAttributes`` bitflags.
///     data: Optional JSON-serializable application data.
///     metadata: Optional JSON-serializable metadata.
///         End events receive ``otel.status_code = "OK"`` on success, or
///         ``otel.status_code = "ERROR"`` and ``otel.status_description`` on error.
///     tool_call_id: Optional provider-specific tool-call correlation ID.
///     execution_context: Optional ApplicationExecutionContext (at most 16 KiB),
///         visible only to execution intercepts; not event metadata or authority.
///         Nested calls do not inherit it.
///     execution_options: Choose which middleware stages run for this call.
///         Omit this option to run all stages. Relay still sanitizes event data,
///         uses codecs, and handles call completion.
///
/// Returns:
///     An awaitable that resolves to the tool result after execution
///     intercepts. Sanitize guardrails do not rewrite the value returned to
///     the caller.
#[pyfunction]
#[pyo3(signature = (
    name: "str",
    args: "object",
    func: "object",
    *,
    handle: "ScopeHandle | None"=None,
    attributes: "ToolAttributes | None"=None,
    data: "object | None"=None,
    metadata: "object | None"=None,
    tool_call_id: "str | None"=None,
    execution_options: "ExecutionOptions | None"=None,
    execution_context: "ApplicationExecutionContext | None"=None
) -> "object", text_signature = "(name: str, args: object, func: object, *, handle: ScopeHandle | None = None, attributes: ToolAttributes | None = None, data: object | None = None, metadata: object | None = None, tool_call_id: str | None = None, execution_options: ExecutionOptions | None = None, execution_context: ApplicationExecutionContext | None = None) -> object")]
#[allow(clippy::too_many_arguments)]
fn tool_call_execute<'py>(
    py: Python<'py>,
    name: String,
    args: &Bound<'py, PyAny>,
    func: Py<PyAny>,
    handle: Option<PyScopeHandle>,
    attributes: Option<PyToolAttributes>,
    data: Option<&Bound<'py, PyAny>>,
    metadata: Option<&Bound<'py, PyAny>>,
    tool_call_id: Option<String>,
    execution_options: Option<PyExecutionOptions>,
    execution_context: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    tool_call_execute_with_interruption(
        py,
        name,
        args,
        func,
        handle,
        attributes,
        data,
        metadata,
        tool_call_id,
        execution_options,
        execution_context,
        None,
    )
}

/// Execute a tool, recording a call paused by ``interruption`` as ``UNSET``.
///
/// Internal: used by Relay-owned integrations. Public callers use ``tool_call_execute``.
#[pyfunction(name = "_tool_call_execute_with_interruption")]
#[pyo3(signature = (
    name: "str",
    args: "object",
    func: "object",
    *,
    handle: "ScopeHandle | None"=None,
    attributes: "ToolAttributes | None"=None,
    data: "object | None"=None,
    metadata: "object | None"=None,
    tool_call_id: "str | None"=None,
    execution_options: "ExecutionOptions | None"=None,
    execution_context: "ApplicationExecutionContext | None"=None,
    interruption: "_ToolInterruption | None"=None
) -> "object", text_signature = "(name: str, args: object, func: object, *, handle: ScopeHandle | None = None, attributes: ToolAttributes | None = None, data: object | None = None, metadata: object | None = None, tool_call_id: str | None = None, execution_options: ExecutionOptions | None = None, execution_context: ApplicationExecutionContext | None = None, interruption: _ToolInterruption | None = None) -> object")]
#[allow(clippy::too_many_arguments)]
fn tool_call_execute_with_interruption<'py>(
    py: Python<'py>,
    name: String,
    args: &Bound<'py, PyAny>,
    func: Py<PyAny>,
    handle: Option<PyScopeHandle>,
    attributes: Option<PyToolAttributes>,
    data: Option<&Bound<'py, PyAny>>,
    metadata: Option<&Bound<'py, PyAny>>,
    tool_call_id: Option<String>,
    execution_options: Option<PyExecutionOptions>,
    execution_context: Option<&Bound<'py, PyAny>>,
    interruption: Option<crate::py_types::PyToolInterruption>,
) -> PyResult<Bound<'py, PyAny>> {
    let args_json = py_tool_arguments_to_json(args)?;
    let is_interruption = interruption.map(|interruption| {
        Arc::new(move |error: &FlowError| interruption.matches(error))
            as core_tool_api::ToolInterruptionCheck
    });
    let execution_options = execution_options.map(Into::into).unwrap_or_default();
    let attrs = attributes
        .map(|a| a.inner)
        .unwrap_or(ToolAttributes::empty());
    let data_json = opt_py_to_json(data)?;
    let metadata_json = opt_py_to_json(metadata)?;
    let execution_context_json = py_application_execution_context(execution_context)?;
    let exec_fn = py_callable::wrap_py_tool_exec_fn(func);
    let default_fn: ToolExecutionNextFn = Arc::new(move |args| exec_fn(args));
    let (parent_handle, scope_stack, publication_buffer) = with_python_scope_stack(py, || {
        (
            handle.map(|h| h.inner).unwrap_or_else(task_scope_top),
            current_scope_stack_handle(),
            capture_nested_publication_buffer(),
        )
    })?;
    let publication_context = py_callable::capture_python_publication_context();
    safe_future_into_py(py, async move {
        with_task_nested_publication_buffer(
            publication_buffer,
            with_task_publication_context(
                publication_context,
                TASK_SCOPE_STACK.scope(scope_stack, async move {
                    let result = core_tool_api::tool_call_execute_with_interruption(
                        core_tool_api::ToolCallExecuteParams::builder()
                            .name(name)
                            .args(args_json)
                            .func(default_fn)
                            .execution_options(execution_options)
                            .parent(parent_handle)
                            .attributes(attrs)
                            .data_opt(data_json)
                            .metadata_opt(metadata_json)
                            .tool_call_id_opt(tool_call_id)
                            .execution_context_opt(execution_context_json)
                            .build(),
                        is_interruption,
                    )
                    .await
                    .map_err(flow_error_to_py_err)?;
                    attach(|py| {
                        Py::new(py, PyToolExecutionResult::from_inner(py, result)?)
                            .map(Py::into_any)
                    })
                }),
            ),
        )
        .await
    })
}

// ---------------------------------------------------------------------------
// LLM lifecycle
// ---------------------------------------------------------------------------

/// Begin an LLM call — creates an ``LlmHandle`` and emits a ``Start`` event.
///
/// This is the manual (non-execute) entry point: callers are responsible
/// for performing the LLM request themselves and later calling ``llm_call_end``.
/// Sanitize-request guardrails affect the emitted start-event payload; request
/// and execution intercepts run only through ``llm_call_execute``.
/// An optional request codec helps sanitize and annotate the telemetry copy.
/// The caller's request stays unchanged.
///
/// Args:
///     name: Model/provider name.
///     request: An ``LlmRequest`` with headers and content.
///     handle: Optional parent scope handle.
///     attributes: Optional ``LlmAttributes`` bitflags.
///     data: Optional JSON-serializable application payload stored on the LLM handle.
///     metadata: Optional JSON-serializable metadata recorded on the start event.
///     model_name: Optional normalized model name recorded in the LLM event category profile.
///     codec: Optional request codec used to sanitize and annotate the telemetry copy.
///     timestamp: Optional timezone-aware ``datetime.datetime`` recorded as the handle
///         start time and on the emitted start event. When omitted, the current
///         runtime time is used.
///
/// Returns:
///     An ``LlmHandle`` that must be passed to ``llm_call_end``.
///
/// Raises:
///     TypeError: If ``timestamp`` is not a ``datetime.datetime``.
///     ValueError: If ``timestamp`` is a naive datetime.
#[allow(clippy::too_many_arguments)]
#[pyfunction]
#[pyo3(signature = (
    name: "str",
    request: "LlmRequest",
    *,
    handle: "ScopeHandle | None"=None,
    attributes: "LlmAttributes | None"=None,
	    data: "object | None"=None,
	    metadata: "object | None"=None,
	    model_name: "str | None"=None,
	    timestamp: "datetime.datetime | None"=None,
    codec: "object | None"=None
) -> "LlmHandle", text_signature = "(name: str, request: LlmRequest, *, handle: ScopeHandle | None = None, attributes: LlmAttributes | None = None, data: object | None = None, metadata: object | None = None, model_name: str | None = None, timestamp: datetime.datetime | None = None, codec: object | None = None) -> LlmHandle")]
fn llm_call(
    py: Python<'_>,
    name: &str,
    request: PyLLMRequest,
    handle: Option<PyScopeHandle>,
    attributes: Option<PyLLMAttributes>,
    data: Option<&Bound<'_, PyAny>>,
    metadata: Option<&Bound<'_, PyAny>>,
    model_name: Option<String>,
    timestamp: Option<&Bound<'_, PyAny>>,
    codec: Option<&Bound<'_, PyAny>>,
) -> PyResult<PyLLMHandle> {
    let attrs = attributes
        .map(|a| a.inner)
        .unwrap_or(LlmAttributes::empty());
    let data = opt_py_to_json(data)?;
    let metadata = opt_py_to_json(metadata)?;
    let timestamp = opt_py_to_timestamp(timestamp)?;
    let params = core_llm_api::LlmCallParams::builder()
        .name(name)
        .request(&request.inner)
        .parent_opt(handle.as_ref().map(|h| &h.inner))
        .attributes(attrs)
        .data_opt(data)
        .metadata_opt(metadata)
        .model_name_opt(model_name)
        .timestamp_opt(timestamp)
        .codec_opt(py_llm_codec(codec))
        .build();
    with_python_context(py, || core_llm_api::llm_call(params))?
        .map(PyLLMHandle::from)
        .map_err(flow_error_to_py_err)
}

/// End an LLM call — records the response and emits an ``End`` event.
///
/// Sanitize-response guardrails affect the emitted end-event payload; response
/// intercepts run only through ``llm_call_execute``.
///
/// Args:
///     handle: The ``LlmHandle`` returned by ``llm_call``.
///     response: JSON-serializable LLM response recorded on the end event after
///         sanitize-response guardrails unless it sanitizes to JSON null.
///     data: Optional JSON-serializable payload used when the sanitized response is JSON null.
///     metadata: Optional JSON-serializable metadata recorded on the end event.
///     annotated_response: Optional normalized response annotation, either as an
///         ``AnnotatedLLMResponse`` instance or a JSON object matching that schema.
///     response_codec: Optional response codec used to decode ``response`` into
///         an annotated response for observability when ``annotated_response`` is omitted.
///     timestamp: Optional timezone-aware ``datetime.datetime`` for the emitted end event.
///         When omitted, the runtime default end timestamp is used.
///
/// Raises:
///     TypeError: If ``timestamp`` is not a ``datetime.datetime``.
///     ValueError: If ``timestamp`` is a naive datetime.
#[pyfunction]
#[allow(clippy::too_many_arguments)]
#[pyo3(signature = (
    handle: "LlmHandle",
    response: "object",
	    *,
	    data: "object | None"=None,
	    metadata: "object | None"=None,
	    annotated_response: "AnnotatedLLMResponse | object | None"=None,
	    response_codec: "object | None"=None,
	    timestamp: "datetime.datetime | None"=None
) -> "None", text_signature = "(handle: LlmHandle, response: object, *, data: object | None = None, metadata: object | None = None, annotated_response: AnnotatedLLMResponse | object | None = None, response_codec: object | None = None, timestamp: datetime.datetime | None = None) -> None")]
fn llm_call_end(
    py: Python<'_>,
    handle: &PyLLMHandle,
    response: &Bound<'_, PyAny>,
    data: Option<&Bound<'_, PyAny>>,
    metadata: Option<&Bound<'_, PyAny>>,
    annotated_response: Option<&Bound<'_, PyAny>>,
    response_codec: Option<&Bound<'_, PyAny>>,
    timestamp: Option<&Bound<'_, PyAny>>,
) -> PyResult<()> {
    let response_json = py_to_json(response)?;
    let data = opt_py_to_json(data)?;
    let metadata = opt_py_to_json(metadata)?;
    let response_codec = py_llm_response_codec(response_codec);
    let annotated_response = py_annotated_llm_response(annotated_response)?;
    let timestamp = opt_py_to_timestamp(timestamp)?;
    with_python_context(py, || {
        core_llm_api::llm_call_end(
            core_llm_api::LlmCallEndParams::builder()
                .handle(&handle.inner)
                .response(response_json)
                .data_opt(data)
                .metadata_opt(metadata)
                .annotated_response_opt(annotated_response)
                .response_codec_opt(response_codec)
                .timestamp_opt(timestamp)
                .build(),
        )
    })?
    .map_err(flow_error_to_py_err)
}

/// Execute an LLM call through the full middleware pipeline.
///
/// Runs conditional-execution guardrails (on raw request) → request intercepts →
/// sanitize-request guardrails (for the emitted ``Start`` event payload) →
/// execution intercepts → the supplied function → sanitize-response
/// guardrails (for the emitted ``End`` event payload), then returns the final
/// response. On rejection, only a standalone ``Mark`` event is emitted (no
/// ``Start``/``End`` pair) and ``GuardrailRejected`` is raised.
///
/// Args:
///     name: Model/provider name.
///     request: An ``LlmRequest`` with headers and content.
///     func: An async callable ``(LlmRequest) -> dict`` that performs the LLM call.
///     handle: Optional parent scope handle.
///     attributes: Optional ``LlmAttributes`` bitflags.
///     data: Optional JSON-serializable application data.
///     metadata: Optional JSON-serializable metadata.
///         End events receive ``otel.status_code = "OK"`` on success, or
///         ``otel.status_code = "ERROR"`` and ``otel.status_description`` on error.
///     model_name: Optional normalized model name recorded in emitted LLM events.
///     codec: Optional request codec used for annotated-aware request intercepts.
///     response_codec: Optional response codec used to attach annotated response data
///         to emitted end events.
///     execution_options: Choose which middleware stages run for this call.
///         Omit this option to run all stages. Relay still sanitizes event data,
///         uses codecs, and handles call completion.
///
/// Returns:
///     An awaitable that resolves to the LLM response after execution
///     intercepts. Sanitize guardrails do not rewrite the value returned to
///     the caller.
#[pyfunction]
#[pyo3(signature = (
    name: "str",
    request: "LlmRequest",
    func: "object",
    *,
    handle: "ScopeHandle | None"=None,
    attributes: "LlmAttributes | None"=None,
    data: "object | None"=None,
    metadata: "object | None"=None,
    model_name: "str | None"=None,
    codec: "object | None"=None,
    response_codec: "object | None"=None,
    execution_options: "ExecutionOptions | None"=None,
    execution_context: "object | None"=None
) -> "object", text_signature = "(name: str, request: LlmRequest, func: object, *, handle: ScopeHandle | None = None, attributes: LlmAttributes | None = None, data: object | None = None, metadata: object | None = None, model_name: str | None = None, codec: object | None = None, response_codec: object | None = None, execution_options: ExecutionOptions | None = None, execution_context: object | None = None) -> object")]
#[allow(clippy::too_many_arguments)]
fn llm_call_execute<'py>(
    py: Python<'py>,
    name: String,
    request: PyLLMRequest,
    func: Py<PyAny>,
    handle: Option<PyScopeHandle>,
    attributes: Option<PyLLMAttributes>,
    data: Option<&Bound<'py, PyAny>>,
    metadata: Option<&Bound<'py, PyAny>>,
    model_name: Option<String>,
    codec: Option<&Bound<'py, PyAny>>,
    response_codec: Option<&Bound<'py, PyAny>>,
    execution_options: Option<PyExecutionOptions>,
    execution_context: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let execution_context = py_application_execution_context(execution_context)?;
    let execution_options = execution_options.map(Into::into).unwrap_or_default();
    let attrs = attributes
        .map(|a| a.inner)
        .unwrap_or(LlmAttributes::empty());
    let data_json = opt_py_to_json(data)?;
    let metadata_json = opt_py_to_json(metadata)?;
    let exec_fn = py_callable::wrap_py_llm_exec_fn(func);
    let default_fn: LlmExecutionNextFn = Arc::new(move |req| exec_fn(req));
    let codec_arc = py_llm_codec(codec);
    let response_codec_arc = py_llm_response_codec(response_codec);
    let (parent_handle, scope_stack, publication_buffer) = with_python_scope_stack(py, || {
        (
            handle.map(|h| h.inner).unwrap_or_else(task_scope_top),
            current_scope_stack_handle(),
            capture_nested_publication_buffer(),
        )
    })?;
    let publication_context = py_callable::capture_python_publication_context();
    safe_future_into_py(py, async move {
        with_task_nested_publication_buffer(
            publication_buffer,
            with_task_publication_context(
                publication_context,
                TASK_SCOPE_STACK.scope(scope_stack, async move {
                    let params = core_llm_api::LlmCallExecuteParams::builder()
                        .name(name)
                        .request(request.inner)
                        .func(default_fn)
                        .execution_options(execution_options)
                        .execution_context_opt(execution_context)
                        .parent(parent_handle)
                        .attributes(attrs)
                        .data_opt(data_json)
                        .metadata_opt(metadata_json)
                        .model_name_opt(model_name)
                        .codec_opt(codec_arc)
                        .response_codec_opt(response_codec_arc)
                        .build();
                    // Box the core future on Tokio's thread so the Python entry
                    // point does not construct its large state on the caller's stack.
                    let result = Box::pin(core_llm_api::llm_call_execute(params))
                        .await
                        .map_err(flow_error_to_py_err)?;
                    attach(|py| json_to_py(py, &result))
                }),
            ),
        )
        .await
    })
}

/// Execute a streaming LLM call through the full middleware pipeline.
///
/// Like ``llm_call_execute``, conditional-execution guardrails run first on
/// the raw request. If accepted, the execution function returns an async
/// iterator of JSON chunks. The runtime wraps the stream with
/// ``LlmStreamWrapper`` so that stream execution intercepts can inspect or
/// transform each chunk in flight.
///
/// Args:
///     name: Model/provider name.
///     request: An ``LlmRequest`` with headers and content.
///     func: An async callable ``(LlmRequest) -> AsyncIterator[Any]`` that returns JSON chunks.
///     collector: A callable ``(Any) -> None`` invoked with each intercepted chunk
///         (after stream execution intercepts have been applied).
///     finalizer: A callable ``() -> Any`` invoked once when the stream is exhausted
///         or explicitly closed. Its return value is the aggregated response
///         (converted to JSON).
///     handle: Optional parent scope handle.
///     attributes: Optional ``LlmAttributes`` bitflags.
///     data: Optional JSON-serializable application data.
///     metadata: Optional JSON-serializable metadata.
///     model_name: Optional normalized model name recorded in emitted LLM events.
///     codec: Optional request codec used for annotated-aware request intercepts.
///     response_codec: Optional response codec used to attach annotated response data
///         to emitted end events.
///
/// Consumers that stop reading early must call ``await stream.aclose()`` to
/// wait for producer cleanup and surface cleanup errors.
///     execution_options: Choose which middleware stages run for this call.
///         Omit this option to run all stages. Relay still sanitizes event data,
///         uses codecs, and handles call completion.
///
/// Returns:
///     An awaitable that resolves to an ``LlmStream`` async iterator of JSON chunks.
#[pyfunction]
#[pyo3(signature = (
    name: "str",
    request: "LlmRequest",
    func: "object",
    collector: "object",
    finalizer: "object",
    *,
    handle: "ScopeHandle | None"=None,
    attributes: "LlmAttributes | None"=None,
    data: "object | None"=None,
    metadata: "object | None"=None,
    model_name: "str | None"=None,
    codec: "object | None"=None,
    response_codec: "object | None"=None,
    execution_options: "ExecutionOptions | None"=None,
    execution_context: "object | None"=None
) -> "object", text_signature = "(name: str, request: LlmRequest, func: object, collector: object, finalizer: object, *, handle: ScopeHandle | None = None, attributes: LlmAttributes | None = None, data: object | None = None, metadata: object | None = None, model_name: str | None = None, codec: object | None = None, response_codec: object | None = None, execution_options: ExecutionOptions | None = None, execution_context: object | None = None) -> object")]
#[allow(clippy::too_many_arguments)]
fn llm_stream_call_execute<'py>(
    py: Python<'py>,
    name: String,
    request: PyLLMRequest,
    func: Py<PyAny>,
    collector: Py<PyAny>,
    finalizer: Py<PyAny>,
    handle: Option<PyScopeHandle>,
    attributes: Option<PyLLMAttributes>,
    data: Option<&Bound<'py, PyAny>>,
    metadata: Option<&Bound<'py, PyAny>>,
    model_name: Option<String>,
    codec: Option<&Bound<'py, PyAny>>,
    response_codec: Option<&Bound<'py, PyAny>>,
    execution_options: Option<PyExecutionOptions>,
    execution_context: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let execution_context = py_application_execution_context(execution_context)?;
    let execution_options = execution_options.map(Into::into).unwrap_or_default();
    let attrs = attributes
        .map(|a| a.inner)
        .unwrap_or(LlmAttributes::empty());
    let data_json = opt_py_to_json(data)?;
    let metadata_json = opt_py_to_json(metadata)?;
    let exec_fn = py_callable::wrap_py_llm_stream_exec_fn(func);
    let default_fn: LlmStreamExecutionNextFn = Arc::new(move |req| exec_fn(req));
    let collector_fn = py_callable::wrap_py_collector_fn(collector);
    let finalizer_fn = py_callable::wrap_py_finalizer_fn(finalizer);
    let codec_arc = py_llm_codec(codec);
    let response_codec_arc = py_llm_response_codec(response_codec);
    let (parent_handle, scope_stack, publication_buffer) = with_python_scope_stack(py, || {
        (
            handle.map(|h| h.inner).unwrap_or_else(task_scope_top),
            current_scope_stack_handle(),
            capture_nested_publication_buffer(),
        )
    })?;
    let publication_context = py_callable::capture_python_publication_context();
    let stream_publication_context = publication_context.clone();
    let stream_publication_buffer = publication_buffer.clone();
    safe_future_into_py(
        py,
        Box::pin(async move {
            with_task_nested_publication_buffer(
                publication_buffer,
                with_task_publication_context(
                    publication_context,
                    TASK_SCOPE_STACK.scope(scope_stack, async move {
                        let params = core_llm_api::LlmStreamCallExecuteParams::builder()
                            .name(name)
                            .request(request.inner)
                            .func(default_fn)
                            .execution_options(execution_options)
                            .execution_context_opt(execution_context)
                            .collector(collector_fn)
                            .finalizer(finalizer_fn)
                            .parent(parent_handle)
                            .attributes(attrs)
                            .data_opt(data_json)
                            .metadata_opt(metadata_json)
                            .model_name_opt(model_name)
                            .codec_opt(codec_arc)
                            .response_codec_opt(response_codec_arc)
                            .build();
                        // Keep the large core future out of the bridge future constructed
                        // on Python's thread (musl thread stacks can be only 128 KiB).
                        // Construct and box it here when Tokio polls the bridge instead.
                        let rust_stream = Box::pin(core_llm_api::llm_stream_call_execute(params))
                            .await
                            .map_err(flow_error_to_py_err)?;

                        // Spawn a tokio task that drains the Rust stream into an mpsc channel
                        let (tx, rx) =
                            tokio::sync::mpsc::channel::<FlowResult<serde_json::Value>>(32);
                        let (cancel, cancel_rx) = tokio::sync::watch::channel(false);
                        let (closed, closed_rx) = tokio::sync::watch::channel(None);
                        let finalizer_error = Arc::default();
                        py_callable::spawn_stream_pump(with_task_nested_publication_buffer(
                            stream_publication_buffer,
                            with_task_publication_context(
                                stream_publication_context,
                                forward_stream_to_channel(
                                    rust_stream,
                                    tx,
                                    cancel_rx,
                                    closed,
                                    Arc::clone(&finalizer_error),
                                ),
                            ),
                        ))
                        .await?;

                        Ok(PyLlmStream {
                            receiver: Arc::new(tokio::sync::Mutex::new(rx)),
                            cancel,
                            closed: closed_rx,
                            finalizer_error,
                        })
                    }),
                ),
            )
            .await
        }),
    )
}

// ---------------------------------------------------------------------------
// Event metadata injector and guardrail registrations
// ---------------------------------------------------------------------------

#[pyfunction]
fn register_event_metadata_injector(
    name: &str,
    priority: i32,
    injector: Py<PyAny>,
) -> PyResult<()> {
    core_registry_api::register_event_metadata_injector(
        name,
        priority,
        py_callable::wrap_py_event_metadata_injector_fn(injector),
    )
    .map_err(flow_error_to_py_err)
}

#[pyfunction]
fn deregister_event_metadata_injector(name: &str) -> PyResult<bool> {
    core_registry_api::deregister_event_metadata_injector(name).map_err(flow_error_to_py_err)
}
macro_rules! py_event_guardrail_api {
    ($register_name:ident, $deregister_name:ident, $core_register:path, $core_deregister:path) => {
        #[pyfunction]
        fn $register_name(name: &str, priority: i32, guardrail: Py<PyAny>) -> PyResult<()> {
            $core_register(
                name,
                priority,
                py_callable::wrap_py_event_sanitize_fn(guardrail),
            )
            .map_err(flow_error_to_py_err)
        }

        #[pyfunction]
        fn $deregister_name(name: &str) -> PyResult<bool> {
            $core_deregister(name).map_err(flow_error_to_py_err)
        }
    };
}

py_event_guardrail_api!(
    register_mark_sanitize_guardrail,
    deregister_mark_sanitize_guardrail,
    core_registry_api::register_mark_sanitize_guardrail,
    core_registry_api::deregister_mark_sanitize_guardrail
);
py_event_guardrail_api!(
    register_scope_sanitize_start_guardrail,
    deregister_scope_sanitize_start_guardrail,
    core_registry_api::register_scope_sanitize_start_guardrail,
    core_registry_api::deregister_scope_sanitize_start_guardrail
);
py_event_guardrail_api!(
    register_scope_sanitize_end_guardrail,
    deregister_scope_sanitize_end_guardrail,
    core_registry_api::register_scope_sanitize_end_guardrail,
    core_registry_api::deregister_scope_sanitize_end_guardrail
);

/// Macro that generates a register/deregister pair for tool guardrails
/// whose callback signature is `(tool_name: str, json: Any) -> Any`.
macro_rules! py_guardrail_tool_api {
    ($(#[$reg_meta:meta])* $register_name:ident, $deregister_name:ident, $core_register:path, $core_deregister:path, $wrapper:path) => {
        $(#[$reg_meta])*
        #[pyfunction]
        fn $register_name(name: &str, priority: i32, guardrail: Py<PyAny>) -> PyResult<()> {
            $core_register(name, priority, $wrapper(guardrail)).map_err(flow_error_to_py_err)
        }

        /// Remove the previously registered guardrail by name.
        #[pyfunction]
        fn $deregister_name(name: &str) -> PyResult<bool> {
            $core_deregister(name).map_err(flow_error_to_py_err)
        }
    };
}

py_guardrail_tool_api!(
    /// Register a tool sanitize-request guardrail.
    ///
    /// Callback: ``(tool_name: str, args: Any) -> Any`` — returns sanitized args.
    register_tool_sanitize_request_guardrail,
    deregister_tool_sanitize_request_guardrail,
    core_registry_api::register_tool_sanitize_request_guardrail,
    core_registry_api::deregister_tool_sanitize_request_guardrail,
    py_callable::wrap_py_tool_fn
);

py_guardrail_tool_api!(
    /// Register a tool sanitize-response guardrail.
    ///
    /// Callback: ``(tool_name: str, result: Any) -> Any`` — returns sanitized result.
    register_tool_sanitize_response_guardrail,
    deregister_tool_sanitize_response_guardrail,
    core_registry_api::register_tool_sanitize_response_guardrail,
    core_registry_api::deregister_tool_sanitize_response_guardrail,
    py_callable::wrap_py_tool_fn
);

/// Register a tool conditional-execution guardrail.
///
/// Callback: ``(tool_name: str, args: Any) -> Optional[str]``.
/// Return ``None`` to allow execution, or a rejection reason string to block it.
#[pyfunction]
fn register_tool_conditional_execution_guardrail(
    name: &str,
    priority: i32,
    guardrail: Py<PyAny>,
) -> PyResult<()> {
    core_registry_api::register_tool_conditional_execution_guardrail(
        name,
        priority,
        py_callable::wrap_py_tool_conditional_fn(guardrail),
    )
    .map_err(flow_error_to_py_err)
}

/// Remove a previously registered tool conditional-execution guardrail.
#[pyfunction]
fn deregister_tool_conditional_execution_guardrail(name: &str) -> PyResult<bool> {
    core_registry_api::deregister_tool_conditional_execution_guardrail(name)
        .map_err(flow_error_to_py_err)
}

// ---------------------------------------------------------------------------
// Tool intercept registrations
// ---------------------------------------------------------------------------

/// Macro that generates a register/deregister pair for tool intercepts
/// whose callback signature is `(tool_name: str, json: Any) -> Any`.
macro_rules! py_intercept_tool_api {
    ($(#[$reg_meta:meta])* $register_name:ident, $deregister_name:ident, $core_register:path, $core_deregister:path, $wrapper:path) => {
        $(#[$reg_meta])*
        #[pyfunction]
        fn $register_name(
            name: &str,
            priority: i32,
            break_chain: bool,
            callable: Py<PyAny>,
        ) -> PyResult<()> {
            $core_register(name, priority, break_chain, $wrapper(callable)).map_err(flow_error_to_py_err)
        }

        /// Remove the previously registered intercept by name.
        #[pyfunction]
        fn $deregister_name(name: &str) -> PyResult<bool> {
            $core_deregister(name).map_err(flow_error_to_py_err)
        }
    };
}

py_intercept_tool_api!(
    /// Register a tool request intercept.
    ///
    /// Callback: ``(tool_name: str, args: Any) -> Any`` — transforms tool arguments.
    /// If ``break_chain`` is ``True``, no lower-priority intercepts run after this one.
    register_tool_request_intercept,
    deregister_tool_request_intercept,
    core_registry_api::register_tool_request_intercept,
    core_registry_api::deregister_tool_request_intercept,
    py_callable::wrap_py_tool_request_intercept_fn
);

/// Register a tool execution intercept that can replace the tool function.
///
/// ``callable``: ``async (context: ToolExecutionContext, next) -> Any``.
/// Call ``await next(context.args)`` to invoke the next intercept or original
/// implementation; skip calling ``next`` to short-circuit.
#[pyfunction]
fn register_tool_execution_intercept(
    name: &str,
    priority: i32,
    callable: Py<PyAny>,
) -> PyResult<()> {
    core_registry_api::register_tool_execution_intercept(
        name,
        priority,
        py_callable::wrap_py_tool_exec_intercept_fn(callable),
    )
    .map_err(flow_error_to_py_err)
}

/// Remove a previously registered tool execution intercept.
#[pyfunction]
fn deregister_tool_execution_intercept(name: &str) -> PyResult<bool> {
    core_registry_api::deregister_tool_execution_intercept(name).map_err(flow_error_to_py_err)
}

// ---------------------------------------------------------------------------
// LLM guardrail registrations
// ---------------------------------------------------------------------------

/// Register an LLM sanitize-request guardrail.
///
/// Callback: ``(request: LlmRequest, context: LlmSanitizeRequestContext) ->
/// Optional[LlmRequest]``. Return ``None`` to omit the observability payload and annotation.
#[pyfunction]
fn register_llm_sanitize_request_guardrail(
    name: &str,
    priority: i32,
    guardrail: Py<PyAny>,
) -> PyResult<()> {
    core_registry_api::register_llm_sanitize_request_guardrail(
        name,
        priority,
        py_callable::wrap_py_llm_sanitize_request_fn(guardrail)?,
    )
    .map_err(flow_error_to_py_err)
}

/// Remove a previously registered LLM sanitize-request guardrail.
#[pyfunction]
fn deregister_llm_sanitize_request_guardrail(name: &str) -> PyResult<bool> {
    core_registry_api::deregister_llm_sanitize_request_guardrail(name).map_err(flow_error_to_py_err)
}

/// Register an LLM sanitize-response guardrail.
///
/// Callback: ``(response: Json, context: LlmSanitizeResponseContext) -> Optional[Json]``.
/// Return ``None`` to omit the observability payload and annotation.
#[pyfunction]
fn register_llm_sanitize_response_guardrail(
    name: &str,
    priority: i32,
    guardrail: Py<PyAny>,
) -> PyResult<()> {
    core_registry_api::register_llm_sanitize_response_guardrail(
        name,
        priority,
        py_callable::wrap_py_llm_sanitize_response_fn(guardrail)?,
    )
    .map_err(flow_error_to_py_err)
}

/// Remove a previously registered LLM sanitize-response guardrail.
#[pyfunction]
fn deregister_llm_sanitize_response_guardrail(name: &str) -> PyResult<bool> {
    core_registry_api::deregister_llm_sanitize_response_guardrail(name)
        .map_err(flow_error_to_py_err)
}

/// Register an LLM conditional-execution guardrail.
///
/// Callback: ``(request: LlmRequest) -> Optional[str]``.
/// Return ``None`` to allow execution, or a rejection reason string to block it.
#[pyfunction]
fn register_llm_conditional_execution_guardrail(
    name: &str,
    priority: i32,
    guardrail: Py<PyAny>,
) -> PyResult<()> {
    core_registry_api::register_llm_conditional_execution_guardrail(
        name,
        priority,
        py_callable::wrap_py_llm_conditional_fn(guardrail),
    )
    .map_err(flow_error_to_py_err)
}

/// Remove a previously registered LLM conditional-execution guardrail.
#[pyfunction]
fn deregister_llm_conditional_execution_guardrail(name: &str) -> PyResult<bool> {
    core_registry_api::deregister_llm_conditional_execution_guardrail(name)
        .map_err(flow_error_to_py_err)
}

// ---------------------------------------------------------------------------
// LLM intercept registrations
// ---------------------------------------------------------------------------

/// Register an LLM request intercept.
///
/// Callback: ``(name: str, request: LlmRequest, annotated: AnnotatedLLMRequest | None) -> (LlmRequest, AnnotatedLLMRequest | None)``
/// — transforms the LLM request and optional annotated request.
/// If ``break_chain`` is ``True``, no lower-priority intercepts run after this one.
#[pyfunction]
fn register_llm_request_intercept(
    name: &str,
    priority: i32,
    break_chain: bool,
    callable: Py<PyAny>,
) -> PyResult<()> {
    core_registry_api::register_llm_request_intercept(
        name,
        priority,
        break_chain,
        py_callable::wrap_py_llm_request_intercept_fn(callable),
    )
    .map_err(flow_error_to_py_err)
}

/// Remove a previously registered LLM request intercept.
#[pyfunction]
fn deregister_llm_request_intercept(name: &str) -> PyResult<bool> {
    core_registry_api::deregister_llm_request_intercept(name).map_err(flow_error_to_py_err)
}

/// Register an LLM execution intercept that can replace the LLM call.
///
/// ``callable``: ``async (name, request, context, next) -> Any`` — middleware intercept function.
/// Call ``await next(request)`` to invoke the next intercept or original
/// implementation; skip calling ``next`` to short-circuit.
#[pyfunction]
fn register_llm_execution_intercept(
    name: &str,
    priority: i32,
    callable: Py<PyAny>,
) -> PyResult<()> {
    core_registry_api::register_llm_execution_intercept(
        name,
        priority,
        py_callable::wrap_py_llm_exec_intercept_fn(callable),
    )
    .map_err(flow_error_to_py_err)
}

/// Remove a previously registered LLM execution intercept.
#[pyfunction]
fn deregister_llm_execution_intercept(name: &str) -> PyResult<bool> {
    core_registry_api::deregister_llm_execution_intercept(name).map_err(flow_error_to_py_err)
}

/// Register an LLM stream-execution intercept that can replace the streaming LLM call.
///
/// ``callable``: ``async (name, request, context, next) -> AsyncIterator[Any]`` —
/// middleware streaming intercept function.
/// Call ``await next(request)`` to invoke the next intercept or original
/// streaming implementation; skip calling ``next`` to short-circuit.
#[pyfunction]
fn register_llm_stream_execution_intercept(
    name: &str,
    priority: i32,
    callable: Py<PyAny>,
) -> PyResult<()> {
    core_registry_api::register_llm_stream_execution_intercept(
        name,
        priority,
        py_callable::wrap_py_llm_stream_exec_intercept_fn(callable),
    )
    .map_err(flow_error_to_py_err)
}

/// Remove a previously registered LLM stream-execution intercept.
#[pyfunction]
fn deregister_llm_stream_execution_intercept(name: &str) -> PyResult<bool> {
    core_registry_api::deregister_llm_stream_execution_intercept(name).map_err(flow_error_to_py_err)
}

// ---------------------------------------------------------------------------
// Standalone middleware chains
// ---------------------------------------------------------------------------

/// Run the registered tool request intercept chain on the given arguments.
///
/// Returns the transformed arguments after all intercepts have been applied.
///
/// Args:
///     name: Tool name.
///     args: Tool arguments (any JSON-serializable object).
///
/// Returns:
///     The (possibly transformed) arguments.
#[pyfunction]
fn tool_request_intercepts<'py>(
    py: Python<'py>,
    name: String,
    args: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let args_json = py_to_json(args)?;
    run_standalone_middleware(
        py,
        async move { core_tool_api::tool_request_intercepts(&name, args_json).await },
        |py, result| json_to_py(py, &result),
    )
}

/// Run the registered tool conditional execution guardrail chain.
///
/// Raises ``RuntimeError`` with the rejection reason if any guardrail rejects.
///
/// Args:
///     name: Tool name.
///     args: Tool arguments (any JSON-serializable object).
#[pyfunction]
fn tool_conditional_execution<'py>(
    py: Python<'py>,
    name: String,
    args: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let args_json = py_to_json(args)?;
    run_standalone_middleware(
        py,
        async move { core_tool_api::tool_conditional_execution(&name, &args_json).await },
        |py, ()| Ok(py.None()),
    )
}

/// Run the registered LLM request intercept chain on the given request.
///
/// Returns the transformed request after all intercepts have been applied.
///
/// Args:
///     request: An ``LlmRequest`` object.
///
/// Returns:
///     The (possibly transformed) ``LlmRequest``.
#[pyfunction]
fn llm_request_intercepts<'py>(
    py: Python<'py>,
    name: String,
    request: PyLLMRequest,
) -> PyResult<Bound<'py, PyAny>> {
    run_standalone_middleware(
        py,
        // Keep the core future out of the bridge constructed on Python's thread.
        async move { Box::pin(core_llm_api::llm_request_intercepts(&name, request.inner)).await },
        |py, result| {
            Py::new(
                py,
                crate::py_types::PyLLMRequestInterceptOutcome { inner: result },
            )
            .map(Py::into_any)
        },
    )
}

/// Run the registered LLM conditional execution guardrail chain.
///
/// Raises ``RuntimeError`` with the rejection reason if any guardrail rejects.
///
/// Args:
///     request: An ``LlmRequest`` object.
#[pyfunction]
fn llm_conditional_execution<'py>(
    py: Python<'py>,
    request: PyLLMRequest,
) -> PyResult<Bound<'py, PyAny>> {
    run_standalone_middleware(
        py,
        async move { core_llm_api::llm_conditional_execution(&request.inner).await },
        |py, ()| Ok(py.None()),
    )
}

// ---------------------------------------------------------------------------
// Subscriber registrations
// ---------------------------------------------------------------------------

/// Register an event subscriber.
///
/// Callback: ``(event: Event) -> None`` — called for every lifecycle event
/// (scope start/end, tool start/end, LLM start/end, marks).
///
/// Args:
///     name: Unique subscriber name (used for deregistration).
///     callback: The subscriber callable.
///
/// Raises:
///     RuntimeError: If a subscriber with this name already exists.
#[pyfunction]
fn register_subscriber(name: &str, callback: Py<PyAny>) -> PyResult<()> {
    core_subscriber_api::register_subscriber(name, py_callable::wrap_py_event_subscriber(callback))
        .map_err(flow_error_to_py_err)
}

/// Remove a previously registered event subscriber.
///
/// Returns ``True`` if a subscriber with that name was found and removed.
#[pyfunction]
fn deregister_subscriber(name: &str) -> PyResult<bool> {
    core_subscriber_api::deregister_subscriber(name).map_err(flow_error_to_py_err)
}

/// Wait for queued subscriber callbacks and their transitive native publications.
///
/// Call this function outside subscribers, event sanitizers, conditional
/// guardrails, and request or execution intercepts. The public Python wrapper
/// lets queued tool and LLM observability sanitizers return without waiting on
/// their own publication.
#[pyfunction]
fn flush_subscribers(py: Python<'_>) -> PyResult<()> {
    py.detach(core_subscriber_api::flush_subscribers)
        .map_err(flow_error_to_py_err)
}

/// Lock dispatcher resources before a process forks.
#[pyfunction]
fn subscriber_dispatcher_before_fork() {
    nemo_relay_runtime::api::runtime::subscriber_dispatcher::prepare_for_fork();
}

/// Unlock dispatcher resources in the parent after a process forks.
#[pyfunction]
fn subscriber_dispatcher_after_fork_parent() {
    nemo_relay_runtime::api::runtime::subscriber_dispatcher::resume_after_fork_parent();
}

/// Reset inherited dispatcher resources in the child after a process forks.
#[pyfunction]
fn subscriber_dispatcher_after_fork_child() {
    nemo_relay_runtime::api::runtime::subscriber_dispatcher::reset_after_fork_child();
}

// ---------------------------------------------------------------------------
// Scope-local guardrail registrations (macro-generated)
// ---------------------------------------------------------------------------

/// Parse a UUID string, returning a PyErr on failure.
fn parse_uuid(scope_uuid: &str) -> PyResult<Uuid> {
    Uuid::parse_str(scope_uuid)
        .map_err(|e| PyErr::new::<pyo3::exceptions::PyValueError, _>(format!("invalid UUID: {e}")))
}

#[pyfunction]
fn scope_register_event_metadata_injector(
    py: Python<'_>,
    scope_uuid: &str,
    name: &str,
    priority: i32,
    injector: Py<PyAny>,
) -> PyResult<()> {
    let uuid = parse_uuid(scope_uuid)?;
    with_python_scope_stack(py, || {
        core_registry_api::scope_register_event_metadata_injector(
            &uuid,
            name,
            priority,
            py_callable::wrap_py_event_metadata_injector_fn(injector),
        )
    })?
    .map_err(flow_error_to_py_err)
}

#[pyfunction]
fn scope_deregister_event_metadata_injector(
    py: Python<'_>,
    scope_uuid: &str,
    name: &str,
) -> PyResult<bool> {
    let uuid = parse_uuid(scope_uuid)?;
    with_python_scope_stack(py, || {
        core_registry_api::scope_deregister_event_metadata_injector(&uuid, name)
    })?
    .map_err(flow_error_to_py_err)
}
macro_rules! py_scope_event_guardrail_api {
    ($register_name:ident, $deregister_name:ident, $core_register:path, $core_deregister:path) => {
        #[pyfunction]
        fn $register_name(
            py: Python<'_>,
            scope_uuid: &str,
            name: &str,
            priority: i32,
            guardrail: Py<PyAny>,
        ) -> PyResult<()> {
            let uuid = parse_uuid(scope_uuid)?;
            with_python_scope_stack(py, || {
                $core_register(
                    &uuid,
                    name,
                    priority,
                    py_callable::wrap_py_event_sanitize_fn(guardrail),
                )
            })?
            .map_err(flow_error_to_py_err)
        }

        #[pyfunction]
        fn $deregister_name(py: Python<'_>, scope_uuid: &str, name: &str) -> PyResult<bool> {
            let uuid = parse_uuid(scope_uuid)?;
            with_python_scope_stack(py, || $core_deregister(&uuid, name))?
                .map_err(flow_error_to_py_err)
        }
    };
}

py_scope_event_guardrail_api!(
    scope_register_mark_sanitize_guardrail,
    scope_deregister_mark_sanitize_guardrail,
    core_registry_api::scope_register_mark_sanitize_guardrail,
    core_registry_api::scope_deregister_mark_sanitize_guardrail
);
py_scope_event_guardrail_api!(
    scope_register_scope_sanitize_start_guardrail,
    scope_deregister_scope_sanitize_start_guardrail,
    core_registry_api::scope_register_scope_sanitize_start_guardrail,
    core_registry_api::scope_deregister_scope_sanitize_start_guardrail
);
py_scope_event_guardrail_api!(
    scope_register_scope_sanitize_end_guardrail,
    scope_deregister_scope_sanitize_end_guardrail,
    core_registry_api::scope_register_scope_sanitize_end_guardrail,
    core_registry_api::scope_deregister_scope_sanitize_end_guardrail
);

/// Macro that generates a scope-local register/deregister pair for guardrails
/// whose callback signature is `(tool_name: str, json: Any) -> Any`.
macro_rules! py_scope_local_guardrail_tool_api {
    ($(#[$reg_meta:meta])* $register_name:ident, $deregister_name:ident, $core_register:path, $core_deregister:path, $wrapper:path) => {
        $(#[$reg_meta])*
        #[pyfunction]
        fn $register_name(py: Python<'_>, scope_uuid: &str, name: &str, priority: i32, guardrail: Py<PyAny>) -> PyResult<()> {
            let uuid = parse_uuid(scope_uuid)?;
            with_python_scope_stack(py, || $core_register(&uuid, name, priority, $wrapper(guardrail)))?
                .map_err(flow_error_to_py_err)
        }

        /// Remove the previously registered scope-local guardrail by name.
        #[pyfunction]
        fn $deregister_name(py: Python<'_>, scope_uuid: &str, name: &str) -> PyResult<bool> {
            let uuid = parse_uuid(scope_uuid)?;
            with_python_scope_stack(py, || $core_deregister(&uuid, name))?.map_err(flow_error_to_py_err)
        }
    };
}

py_scope_local_guardrail_tool_api!(
    /// Register a scope-local tool sanitize-request guardrail.
    scope_register_tool_sanitize_request_guardrail,
    scope_deregister_tool_sanitize_request_guardrail,
    core_registry_api::scope_register_tool_sanitize_request_guardrail,
    core_registry_api::scope_deregister_tool_sanitize_request_guardrail,
    py_callable::wrap_py_tool_fn
);

py_scope_local_guardrail_tool_api!(
    /// Register a scope-local tool sanitize-response guardrail.
    scope_register_tool_sanitize_response_guardrail,
    scope_deregister_tool_sanitize_response_guardrail,
    core_registry_api::scope_register_tool_sanitize_response_guardrail,
    core_registry_api::scope_deregister_tool_sanitize_response_guardrail,
    py_callable::wrap_py_tool_fn
);

/// Register a scope-local tool conditional-execution guardrail.
#[pyfunction]
fn scope_register_tool_conditional_execution_guardrail(
    py: Python<'_>,
    scope_uuid: &str,
    name: &str,
    priority: i32,
    guardrail: Py<PyAny>,
) -> PyResult<()> {
    let uuid = parse_uuid(scope_uuid)?;
    with_python_scope_stack(py, || {
        core_registry_api::scope_register_tool_conditional_execution_guardrail(
            &uuid,
            name,
            priority,
            py_callable::wrap_py_tool_conditional_fn(guardrail),
        )
    })?
    .map_err(flow_error_to_py_err)
}

/// Remove a previously registered scope-local tool conditional-execution guardrail.
#[pyfunction]
fn scope_deregister_tool_conditional_execution_guardrail(
    py: Python<'_>,
    scope_uuid: &str,
    name: &str,
) -> PyResult<bool> {
    let uuid = parse_uuid(scope_uuid)?;
    with_python_scope_stack(py, || {
        core_registry_api::scope_deregister_tool_conditional_execution_guardrail(&uuid, name)
    })?
    .map_err(flow_error_to_py_err)
}

// ---------------------------------------------------------------------------
// Scope-local tool intercept registrations
// ---------------------------------------------------------------------------

/// Macro that generates a scope-local register/deregister pair for tool intercepts
/// whose callback signature is `(tool_name: str, json: Any) -> Any`.
macro_rules! py_scope_local_intercept_tool_api {
    ($(#[$reg_meta:meta])* $register_name:ident, $deregister_name:ident, $core_register:path, $core_deregister:path, $wrapper:path) => {
        $(#[$reg_meta])*
        #[pyfunction]
        fn $register_name(
            py: Python<'_>,
            scope_uuid: &str,
            name: &str,
            priority: i32,
            break_chain: bool,
            callable: Py<PyAny>,
        ) -> PyResult<()> {
            let uuid = parse_uuid(scope_uuid)?;
            with_python_scope_stack(py, || $core_register(&uuid, name, priority, break_chain, $wrapper(callable)))?
                .map_err(flow_error_to_py_err)
        }

        /// Remove the previously registered scope-local intercept by name.
        #[pyfunction]
        fn $deregister_name(py: Python<'_>, scope_uuid: &str, name: &str) -> PyResult<bool> {
            let uuid = parse_uuid(scope_uuid)?;
            with_python_scope_stack(py, || $core_deregister(&uuid, name))?.map_err(flow_error_to_py_err)
        }
    };
}

py_scope_local_intercept_tool_api!(
    /// Register a scope-local tool request intercept.
    scope_register_tool_request_intercept,
    scope_deregister_tool_request_intercept,
    core_registry_api::scope_register_tool_request_intercept,
    core_registry_api::scope_deregister_tool_request_intercept,
    py_callable::wrap_py_tool_request_intercept_fn
);

/// Register a scope-local tool execution intercept.
#[pyfunction]
fn scope_register_tool_execution_intercept(
    py: Python<'_>,
    scope_uuid: &str,
    name: &str,
    priority: i32,
    callable: Py<PyAny>,
) -> PyResult<()> {
    let uuid = parse_uuid(scope_uuid)?;
    with_python_scope_stack(py, || {
        core_registry_api::scope_register_tool_execution_intercept(
            &uuid,
            name,
            priority,
            py_callable::wrap_py_tool_exec_intercept_fn(callable),
        )
    })?
    .map_err(flow_error_to_py_err)
}

/// Remove a previously registered scope-local tool execution intercept.
#[pyfunction]
fn scope_deregister_tool_execution_intercept(
    py: Python<'_>,
    scope_uuid: &str,
    name: &str,
) -> PyResult<bool> {
    let uuid = parse_uuid(scope_uuid)?;
    with_python_scope_stack(py, || {
        core_registry_api::scope_deregister_tool_execution_intercept(&uuid, name)
    })?
    .map_err(flow_error_to_py_err)
}

// ---------------------------------------------------------------------------
// Scope-local LLM guardrail registrations
// ---------------------------------------------------------------------------

/// Register a scope-local LLM sanitize-request guardrail.
#[pyfunction]
fn scope_register_llm_sanitize_request_guardrail(
    py: Python<'_>,
    scope_uuid: &str,
    name: &str,
    priority: i32,
    guardrail: Py<PyAny>,
) -> PyResult<()> {
    let uuid = parse_uuid(scope_uuid)?;
    let guardrail = py_callable::wrap_py_llm_sanitize_request_fn(guardrail)?;
    with_python_scope_stack(py, || {
        core_registry_api::scope_register_llm_sanitize_request_guardrail(
            &uuid, name, priority, guardrail,
        )
    })?
    .map_err(flow_error_to_py_err)
}

/// Remove a previously registered scope-local LLM sanitize-request guardrail.
#[pyfunction]
fn scope_deregister_llm_sanitize_request_guardrail(
    py: Python<'_>,
    scope_uuid: &str,
    name: &str,
) -> PyResult<bool> {
    let uuid = parse_uuid(scope_uuid)?;
    with_python_scope_stack(py, || {
        core_registry_api::scope_deregister_llm_sanitize_request_guardrail(&uuid, name)
    })?
    .map_err(flow_error_to_py_err)
}

/// Register a scope-local LLM sanitize-response guardrail.
#[pyfunction]
fn scope_register_llm_sanitize_response_guardrail(
    py: Python<'_>,
    scope_uuid: &str,
    name: &str,
    priority: i32,
    guardrail: Py<PyAny>,
) -> PyResult<()> {
    let uuid = parse_uuid(scope_uuid)?;
    let guardrail = py_callable::wrap_py_llm_sanitize_response_fn(guardrail)?;
    with_python_scope_stack(py, || {
        core_registry_api::scope_register_llm_sanitize_response_guardrail(
            &uuid, name, priority, guardrail,
        )
    })?
    .map_err(flow_error_to_py_err)
}

/// Remove a previously registered scope-local LLM sanitize-response guardrail.
#[pyfunction]
fn scope_deregister_llm_sanitize_response_guardrail(
    py: Python<'_>,
    scope_uuid: &str,
    name: &str,
) -> PyResult<bool> {
    let uuid = parse_uuid(scope_uuid)?;
    with_python_scope_stack(py, || {
        core_registry_api::scope_deregister_llm_sanitize_response_guardrail(&uuid, name)
    })?
    .map_err(flow_error_to_py_err)
}

/// Register a scope-local LLM conditional-execution guardrail.
#[pyfunction]
fn scope_register_llm_conditional_execution_guardrail(
    py: Python<'_>,
    scope_uuid: &str,
    name: &str,
    priority: i32,
    guardrail: Py<PyAny>,
) -> PyResult<()> {
    let uuid = parse_uuid(scope_uuid)?;
    with_python_scope_stack(py, || {
        core_registry_api::scope_register_llm_conditional_execution_guardrail(
            &uuid,
            name,
            priority,
            py_callable::wrap_py_llm_conditional_fn(guardrail),
        )
    })?
    .map_err(flow_error_to_py_err)
}

/// Remove a previously registered scope-local LLM conditional-execution guardrail.
#[pyfunction]
fn scope_deregister_llm_conditional_execution_guardrail(
    py: Python<'_>,
    scope_uuid: &str,
    name: &str,
) -> PyResult<bool> {
    let uuid = parse_uuid(scope_uuid)?;
    with_python_scope_stack(py, || {
        core_registry_api::scope_deregister_llm_conditional_execution_guardrail(&uuid, name)
    })?
    .map_err(flow_error_to_py_err)
}

// ---------------------------------------------------------------------------
// Scope-local LLM intercept registrations
// ---------------------------------------------------------------------------

/// Register a scope-local LLM request intercept.
#[pyfunction]
fn scope_register_llm_request_intercept(
    py: Python<'_>,
    scope_uuid: &str,
    name: &str,
    priority: i32,
    break_chain: bool,
    callable: Py<PyAny>,
) -> PyResult<()> {
    let uuid = parse_uuid(scope_uuid)?;
    with_python_scope_stack(py, || {
        core_registry_api::scope_register_llm_request_intercept(
            &uuid,
            name,
            priority,
            break_chain,
            py_callable::wrap_py_llm_request_intercept_fn(callable),
        )
    })?
    .map_err(flow_error_to_py_err)
}

/// Remove a previously registered scope-local LLM request intercept.
#[pyfunction]
fn scope_deregister_llm_request_intercept(
    py: Python<'_>,
    scope_uuid: &str,
    name: &str,
) -> PyResult<bool> {
    let uuid = parse_uuid(scope_uuid)?;
    with_python_scope_stack(py, || {
        core_registry_api::scope_deregister_llm_request_intercept(&uuid, name)
    })?
    .map_err(flow_error_to_py_err)
}

/// Register a scope-local LLM execution intercept.
#[pyfunction]
fn scope_register_llm_execution_intercept(
    py: Python<'_>,
    scope_uuid: &str,
    name: &str,
    priority: i32,
    callable: Py<PyAny>,
) -> PyResult<()> {
    let uuid = parse_uuid(scope_uuid)?;
    with_python_scope_stack(py, || {
        core_registry_api::scope_register_llm_execution_intercept(
            &uuid,
            name,
            priority,
            py_callable::wrap_py_llm_exec_intercept_fn(callable),
        )
    })?
    .map_err(flow_error_to_py_err)
}

/// Remove a previously registered scope-local LLM execution intercept.
#[pyfunction]
fn scope_deregister_llm_execution_intercept(
    py: Python<'_>,
    scope_uuid: &str,
    name: &str,
) -> PyResult<bool> {
    let uuid = parse_uuid(scope_uuid)?;
    with_python_scope_stack(py, || {
        core_registry_api::scope_deregister_llm_execution_intercept(&uuid, name)
    })?
    .map_err(flow_error_to_py_err)
}

/// Register a scope-local LLM stream-execution intercept.
#[pyfunction]
fn scope_register_llm_stream_execution_intercept(
    py: Python<'_>,
    scope_uuid: &str,
    name: &str,
    priority: i32,
    callable: Py<PyAny>,
) -> PyResult<()> {
    let uuid = parse_uuid(scope_uuid)?;
    with_python_scope_stack(py, || {
        core_registry_api::scope_register_llm_stream_execution_intercept(
            &uuid,
            name,
            priority,
            py_callable::wrap_py_llm_stream_exec_intercept_fn(callable),
        )
    })?
    .map_err(flow_error_to_py_err)
}

/// Remove a previously registered scope-local LLM stream-execution intercept.
#[pyfunction]
fn scope_deregister_llm_stream_execution_intercept(
    py: Python<'_>,
    scope_uuid: &str,
    name: &str,
) -> PyResult<bool> {
    let uuid = parse_uuid(scope_uuid)?;
    with_python_scope_stack(py, || {
        core_registry_api::scope_deregister_llm_stream_execution_intercept(&uuid, name)
    })?
    .map_err(flow_error_to_py_err)
}

// ---------------------------------------------------------------------------
// Scope-local subscriber registrations
// ---------------------------------------------------------------------------

/// Register a scope-local event subscriber.
#[pyfunction]
fn scope_register_subscriber(
    py: Python<'_>,
    scope_uuid: &str,
    name: &str,
    callback: Py<PyAny>,
) -> PyResult<()> {
    let uuid = parse_uuid(scope_uuid)?;
    with_python_scope_stack(py, || {
        core_subscriber_api::scope_register_subscriber(
            &uuid,
            name,
            py_callable::wrap_py_event_subscriber(callback),
        )
    })?
    .map_err(flow_error_to_py_err)
}

/// Remove a previously registered scope-local event subscriber.
#[pyfunction]
fn scope_deregister_subscriber(py: Python<'_>, scope_uuid: &str, name: &str) -> PyResult<bool> {
    let uuid = parse_uuid(scope_uuid)?;
    with_python_scope_stack(py, || {
        core_subscriber_api::scope_deregister_subscriber(&uuid, name)
    })?
    .map_err(flow_error_to_py_err)
}

// ---------------------------------------------------------------------------
// Module registration
// ---------------------------------------------------------------------------

/// Register all API functions into the given `PyModule`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(py_shutdown_default_logging, m)?)?;
    m.add_function(wrap_pyfunction!(log, m)?)?;
    m.add_function(wrap_pyfunction!(py_collect_resource_metrics, m)?)?;

    // Scope stack creation / binding / query
    m.add_function(wrap_pyfunction!(current_scope_stack_snapshot, m)?)?;
    m.add_function(wrap_pyfunction!(create_scope_stack, m)?)?;
    m.add_function(wrap_pyfunction!(fork_scope_stack, m)?)?;
    m.add_function(wrap_pyfunction!(capture_propagation_context, m)?)?;
    m.add_function(wrap_pyfunction!(capture_rootless_propagation_context, m)?)?;
    m.add_function(wrap_pyfunction!(capture_propagation_context_with_root, m)?)?;
    m.add_function(wrap_pyfunction!(capture_traceparent, m)?)?;
    m.add_function(wrap_pyfunction!(create_scope_stack_from_propagation, m)?)?;
    m.add_function(wrap_pyfunction!(set_thread_scope_stack, m)?)?;
    m.add_function(wrap_pyfunction!(capture_thread_scope_stack, m)?)?;
    m.add_function(wrap_pyfunction!(restore_thread_scope_stack, m)?)?;
    m.add_function(wrap_pyfunction!(py_scope_stack_active, m)?)?;
    m.add_function(wrap_pyfunction!(active_scope_stack, m)?)?;

    // Scope/handle ops
    m.add_function(wrap_pyfunction!(get_handle, m)?)?;
    m.add_function(wrap_pyfunction!(push_scope, m)?)?;
    m.add_function(wrap_pyfunction!(pop_scope, m)?)?;
    m.add_function(wrap_pyfunction!(event, m)?)?;
    m.add_function(wrap_pyfunction!(metric, m)?)?;

    // Tool lifecycle
    m.add_function(wrap_pyfunction!(tool_call, m)?)?;
    m.add_function(wrap_pyfunction!(tool_call_end, m)?)?;
    m.add_function(wrap_pyfunction!(tool_call_execute, m)?)?;
    m.add_function(wrap_pyfunction!(tool_call_execute_with_interruption, m)?)?;

    // LLM lifecycle
    m.add_function(wrap_pyfunction!(llm_call, m)?)?;
    m.add_function(wrap_pyfunction!(llm_call_end, m)?)?;
    m.add_function(wrap_pyfunction!(llm_call_execute, m)?)?;
    m.add_function(wrap_pyfunction!(llm_stream_call_execute, m)?)?;

    // Global runtime registration eligibility
    m.add_function(wrap_pyfunction!(
        register_conditional_middleware_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        deregister_conditional_middleware_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(list_runtime_registrations, m)?)?;

    // Tool guardrails
    m.add_function(wrap_pyfunction!(
        register_tool_sanitize_request_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        deregister_tool_sanitize_request_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        register_tool_sanitize_response_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        deregister_tool_sanitize_response_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        register_tool_conditional_execution_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        deregister_tool_conditional_execution_guardrail,
        m
    )?)?;

    // Mark and scope event guardrails
    m.add_function(wrap_pyfunction!(register_event_metadata_injector, m)?)?;
    m.add_function(wrap_pyfunction!(deregister_event_metadata_injector, m)?)?;
    m.add_function(wrap_pyfunction!(register_mark_sanitize_guardrail, m)?)?;
    m.add_function(wrap_pyfunction!(deregister_mark_sanitize_guardrail, m)?)?;
    m.add_function(wrap_pyfunction!(
        register_scope_sanitize_start_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        deregister_scope_sanitize_start_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(register_scope_sanitize_end_guardrail, m)?)?;
    m.add_function(wrap_pyfunction!(
        deregister_scope_sanitize_end_guardrail,
        m
    )?)?;

    // Tool intercepts
    m.add_function(wrap_pyfunction!(register_tool_request_intercept, m)?)?;
    m.add_function(wrap_pyfunction!(deregister_tool_request_intercept, m)?)?;
    m.add_function(wrap_pyfunction!(register_tool_execution_intercept, m)?)?;
    m.add_function(wrap_pyfunction!(deregister_tool_execution_intercept, m)?)?;

    // LLM guardrails
    m.add_function(wrap_pyfunction!(
        register_llm_sanitize_request_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        deregister_llm_sanitize_request_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        register_llm_sanitize_response_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        deregister_llm_sanitize_response_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        register_llm_conditional_execution_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        deregister_llm_conditional_execution_guardrail,
        m
    )?)?;

    // LLM intercepts
    m.add_function(wrap_pyfunction!(register_llm_request_intercept, m)?)?;
    m.add_function(wrap_pyfunction!(deregister_llm_request_intercept, m)?)?;
    m.add_function(wrap_pyfunction!(register_llm_execution_intercept, m)?)?;
    m.add_function(wrap_pyfunction!(deregister_llm_execution_intercept, m)?)?;
    m.add_function(wrap_pyfunction!(
        register_llm_stream_execution_intercept,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        deregister_llm_stream_execution_intercept,
        m
    )?)?;

    // Subscribers
    m.add_function(wrap_pyfunction!(register_subscriber, m)?)?;
    m.add_function(wrap_pyfunction!(deregister_subscriber, m)?)?;
    m.add_function(wrap_pyfunction!(flush_subscribers, m)?)?;
    m.add_function(wrap_pyfunction!(subscriber_dispatcher_before_fork, m)?)?;
    m.add_function(wrap_pyfunction!(
        subscriber_dispatcher_after_fork_parent,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(subscriber_dispatcher_after_fork_child, m)?)?;

    // Scope-local tool guardrails
    m.add_function(wrap_pyfunction!(
        scope_register_tool_sanitize_request_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        scope_deregister_tool_sanitize_request_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        scope_register_tool_sanitize_response_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        scope_deregister_tool_sanitize_response_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        scope_register_tool_conditional_execution_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        scope_deregister_tool_conditional_execution_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(scope_register_event_metadata_injector, m)?)?;
    m.add_function(wrap_pyfunction!(
        scope_deregister_event_metadata_injector,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(scope_register_mark_sanitize_guardrail, m)?)?;
    m.add_function(wrap_pyfunction!(
        scope_deregister_mark_sanitize_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        scope_register_scope_sanitize_start_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        scope_deregister_scope_sanitize_start_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        scope_register_scope_sanitize_end_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        scope_deregister_scope_sanitize_end_guardrail,
        m
    )?)?;

    // Scope-local tool intercepts
    m.add_function(wrap_pyfunction!(scope_register_tool_request_intercept, m)?)?;
    m.add_function(wrap_pyfunction!(
        scope_deregister_tool_request_intercept,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        scope_register_tool_execution_intercept,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        scope_deregister_tool_execution_intercept,
        m
    )?)?;

    // Scope-local LLM guardrails
    m.add_function(wrap_pyfunction!(
        scope_register_llm_sanitize_request_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        scope_deregister_llm_sanitize_request_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        scope_register_llm_sanitize_response_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        scope_deregister_llm_sanitize_response_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        scope_register_llm_conditional_execution_guardrail,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        scope_deregister_llm_conditional_execution_guardrail,
        m
    )?)?;

    // Scope-local LLM intercepts
    m.add_function(wrap_pyfunction!(scope_register_llm_request_intercept, m)?)?;
    m.add_function(wrap_pyfunction!(scope_deregister_llm_request_intercept, m)?)?;
    m.add_function(wrap_pyfunction!(scope_register_llm_execution_intercept, m)?)?;
    m.add_function(wrap_pyfunction!(
        scope_deregister_llm_execution_intercept,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        scope_register_llm_stream_execution_intercept,
        m
    )?)?;
    m.add_function(wrap_pyfunction!(
        scope_deregister_llm_stream_execution_intercept,
        m
    )?)?;

    // Scope-local subscribers
    m.add_function(wrap_pyfunction!(scope_register_subscriber, m)?)?;
    m.add_function(wrap_pyfunction!(scope_deregister_subscriber, m)?)?;

    // Standalone middleware chains
    m.add_function(wrap_pyfunction!(tool_request_intercepts, m)?)?;
    m.add_function(wrap_pyfunction!(tool_conditional_execution, m)?)?;
    m.add_function(wrap_pyfunction!(llm_request_intercepts, m)?)?;
    m.add_function(wrap_pyfunction!(llm_conditional_execution, m)?)?;

    Ok(())
}

#[cfg(test)]
#[path = "../../tests/coverage/py_api_coverage_tests.rs"]
mod coverage_tests;
