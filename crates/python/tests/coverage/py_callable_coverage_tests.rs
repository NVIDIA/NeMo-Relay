// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Coverage tests for py callable coverage in the NeMo Relay Python crate.

use super::*;

use std::ffi::CString;
use std::sync::Arc;

use pyo3::types::{PyDict, PyList, PyModule};
use serde_json::json;

fn load_module<'py>(py: Python<'py>, code: &str) -> Bound<'py, PyModule> {
    let code = CString::new(code).unwrap();
    let file_name = CString::new("py_callable_coverage_tests.py").unwrap();
    let module_name = CString::new("py_callable_coverage_tests").unwrap();
    PyModule::from_code(py, &code, &file_name, &module_name).unwrap()
}

struct InstalledContextModule {
    previous_parent: Option<Py<PyAny>>,
    previous_context: Option<Py<PyAny>>,
}

impl Drop for InstalledContextModule {
    fn drop(&mut self) {
        Python::attach(|py| {
            let Ok(modules) = py.import("sys").and_then(|sys| sys.getattr("modules")) else {
                return;
            };
            let Ok(modules) = modules.cast_into::<PyDict>() else {
                return;
            };
            for (name, previous) in [
                ("nemo_relay", self.previous_parent.take()),
                (
                    "nemo_relay._event_sanitizer_context",
                    self.previous_context.take(),
                ),
            ] {
                match previous {
                    Some(module) => {
                        let _ = modules.set_item(name, module);
                    }
                    None => {
                        let _ = modules.del_item(name);
                    }
                }
            }
        });
    }
}

fn install_event_sanitizer_context_module(py: Python<'_>) -> InstalledContextModule {
    let code = CString::new(include_str!(
        "../../../../python/nemo_relay/_event_sanitizer_context.py"
    ))
    .unwrap();
    let file_name = CString::new("_event_sanitizer_context.py").unwrap();
    let module_name = CString::new("nemo_relay._event_sanitizer_context").unwrap();
    let context = PyModule::from_code(py, &code, &file_name, &module_name).unwrap();
    let parent = PyModule::new(py, "nemo_relay").unwrap();
    parent
        .setattr("__path__", PyList::empty(py))
        .expect("test package path should be writable");
    parent
        .setattr("_event_sanitizer_context", &context)
        .expect("test context module should be writable");
    let modules = py
        .import("sys")
        .unwrap()
        .getattr("modules")
        .unwrap()
        .cast_into::<PyDict>()
        .unwrap();
    let previous_parent = modules.get_item("nemo_relay").unwrap().map(Bound::unbind);
    let previous_context = modules
        .get_item("nemo_relay._event_sanitizer_context")
        .unwrap()
        .map(Bound::unbind);
    modules.set_item("nemo_relay", parent).unwrap();
    modules
        .set_item("nemo_relay._event_sanitizer_context", context)
        .unwrap();
    InstalledContextModule {
        previous_parent,
        previous_context,
    }
}

fn make_request() -> LlmRequest {
    LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({"model": "test-model", "messages": [{"role": "user", "content": "hi"}]}),
    }
}

fn with_event_loop<T>(py: Python<'_>, f: impl FnOnce(Bound<'_, PyAny>) -> T) -> T {
    let asyncio = py.import("asyncio").unwrap();
    let event_loop = asyncio.call_method0("new_event_loop").unwrap();
    asyncio
        .call_method1("set_event_loop", (&event_loop,))
        .unwrap();
    let result = f(event_loop.clone().into_any());
    asyncio
        .call_method1("set_event_loop", (py.None(),))
        .unwrap();
    event_loop.call_method0("close").unwrap();
    result
}

#[test]
fn sync_wrappers_and_codec_errors_cover_remaining_branches() {
    let _python = crate::test_support::init_python_test();
    Python::attach(|py| {
        let module = load_module(
            py,
            r#"
def sync_tool_exec(args):
    return ToolResult({"sync_tool": args["x"] + 1})

def sync_tool_intercept(context, next):
    return ToolOutcome({"name": context.tool_name, "value": context.args["x"] + 2})

def sync_llm_exec(request):
    return {"model": request.content["model"], "mode": "sync"}

def sync_llm_intercept(name, request, context, next):
    return {"name": name, "model": request.content["model"], "mode": "sync"}

def request_echo(name, request, annotated):
    return Outcome(request, annotated)

def request_bad_annotated(name, request, annotated):
    return (request, {"bad": True})

def request_short_tuple(name, request, annotated):
    return (request,)

def collector_ok(chunk):
    return None

def finalizer_bad_json():
    return object()

def llm_resp_bad_json(response, context):
    return object()

class BadCodec:
    def decode(self, request):
        return {"bad": True}

    def encode(self, annotated, original):
        return {"bad": True}

class BadResponseCodec:
    def decode_response(self, response):
        return {"bad": True}

class RaisingResponseCodec:
    def decode_response(self, response):
        raise RuntimeError("decode boom")
"#,
        );
        module
            .setattr(
                "Outcome",
                py.get_type::<crate::py_types::PyLLMRequestInterceptOutcome>(),
            )
            .unwrap();
        module
            .setattr(
                "ToolOutcome",
                py.get_type::<crate::py_types::PyToolExecutionInterceptOutcome>(),
            )
            .unwrap();
        module
            .setattr(
                "ToolResult",
                py.get_type::<crate::py_types::PyToolExecutionResult>(),
            )
            .unwrap();

        let tool_exec_py: Py<PyAny> = module.getattr("sync_tool_exec").unwrap().unbind();
        let tool_intercept_py: Py<PyAny> = module.getattr("sync_tool_intercept").unwrap().unbind();
        let llm_exec_py: Py<PyAny> = module.getattr("sync_llm_exec").unwrap().unbind();
        let llm_intercept_py: Py<PyAny> = module.getattr("sync_llm_intercept").unwrap().unbind();

        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async move {
            let tool_exec = wrap_py_tool_exec_fn(tool_exec_py);
            assert_eq!(
                tool_exec(json!({"x": 2})).await.unwrap(),
                nemo_relay_runtime::api::tool::ToolExecutionResult::new(json!({"sync_tool": 3}))
            );

            let tool_intercept = wrap_py_tool_exec_intercept_fn(tool_intercept_py);
            let tool_next: ToolExecutionNextFn =
                Arc::new(|args| Box::pin(async move { Ok(json!({"next": args["x"]}).into()) }));
            assert_eq!(
                tool_intercept(
                    nemo_relay_runtime::api::runtime::ToolExecutionContext::new(
                        "tool",
                        json!({"x": 3}),
                    ),
                    tool_next,
                )
                .await
                .unwrap(),
                json!({"name": "tool", "value": 5}).into()
            );

            let llm_exec = wrap_py_llm_exec_fn(llm_exec_py);
            assert_eq!(
                llm_exec(make_request()).await.unwrap(),
                json!({"model": "test-model", "mode": "sync"})
            );

            let llm_intercept = wrap_py_llm_exec_intercept_fn(llm_intercept_py);
            let llm_next: LlmExecutionNextFn = Arc::new(|request| {
                Box::pin(async move { Ok(json!({"model": request.content["model"]})) })
            });
            assert_eq!(
                llm_intercept(
                    "llm",
                    make_request(),
                    nemo_relay_runtime::api::runtime::LlmExecutionContext::new(
                        Default::default(),
                        Some(Default::default()),
                    ),
                    llm_next,
                )
                .await
                .unwrap(),
                json!({"name": "llm", "model": "test-model", "mode": "sync"})
            );
        });

        let request_intercept =
            wrap_py_llm_request_intercept_fn(module.getattr("request_echo").unwrap().unbind());
        let annotated: AnnotatedLLMRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "annotated"}],
            "model": "codec-model"
        }))
        .unwrap();
        let outcome = runtime
            .block_on(request_intercept(
                "llm".to_string(),
                make_request(),
                Some(annotated.clone()),
            ))
            .unwrap();
        assert_eq!(
            outcome.annotated_request.unwrap().last_user_message(),
            Some("annotated".into())
        );

        let bad_request_intercept = wrap_py_llm_request_intercept_fn(
            module.getattr("request_bad_annotated").unwrap().unbind(),
        );
        assert!(
            runtime
                .block_on(bad_request_intercept(
                    "llm".to_string(),
                    make_request(),
                    Some(annotated),
                ))
                .unwrap_err()
                .to_string()
                .contains("must return LLMRequestInterceptOutcome")
        );

        let short_request_intercept = wrap_py_llm_request_intercept_fn(
            module.getattr("request_short_tuple").unwrap().unbind(),
        );
        assert!(
            runtime
                .block_on(short_request_intercept(
                    "llm".to_string(),
                    make_request(),
                    None
                ))
                .unwrap_err()
                .to_string()
                .contains("must return LLMRequestInterceptOutcome")
        );

        let collector = wrap_py_collector_fn(module.getattr("collector_ok").unwrap().unbind());
        let nemo_relay_runtime::api::runtime::LlmCollector::Async(mut collector) = collector else {
            panic!("expected async collector")
        };
        runtime.block_on(collector(json!({"chunk": 1}))).unwrap();

        let finalizer =
            wrap_py_finalizer_fn(module.getattr("finalizer_bad_json").unwrap().unbind());
        let nemo_relay_runtime::api::runtime::LlmFinalizer::Async(finalizer) = finalizer else {
            panic!("expected a fallible Python finalizer");
        };
        let error = runtime.block_on(finalizer()).unwrap_err();
        assert!(error.to_string().contains("Failed to convert to JSON"));
        assert!(matches!(error, FlowError::CallbackException { .. }));

        let llm_response =
            wrap_py_llm_sanitize_response_fn(module.getattr("llm_resp_bad_json").unwrap().unbind())
                .unwrap();
        assert!(
            runtime
                .block_on(llm_response(
                    json!({"ok": true}),
                    nemo_relay_runtime::api::runtime::LlmSanitizeResponseContext::default()
                ))
                .is_err()
        );

        let bad_codec = PyLlmCodecWrapper {
            py_codec: module
                .getattr("BadCodec")
                .unwrap()
                .call0()
                .unwrap()
                .unbind(),
        };
        assert!(
            bad_codec
                .decode(&make_request())
                .unwrap_err()
                .to_string()
                .contains("expected AnnotatedLLMRequest")
        );

        let encode_request: AnnotatedLLMRequest = serde_json::from_value(json!({
            "messages": [{"role": "user", "content": "hello"}],
            "model": "codec-model"
        }))
        .unwrap();
        assert!(
            bad_codec
                .encode(&encode_request, &make_request())
                .unwrap_err()
                .to_string()
                .contains("expected LlmRequest")
        );

        let bad_response_codec = PyLlmResponseCodecWrapper {
            py_codec: module
                .getattr("BadResponseCodec")
                .unwrap()
                .call0()
                .unwrap()
                .unbind(),
        };
        assert!(
            bad_response_codec
                .decode_response(&json!({"id": "bad"}))
                .unwrap_err()
                .to_string()
                .contains("expected AnnotatedLLMResponse")
        );

        let raising_response_codec = PyLlmResponseCodecWrapper {
            py_codec: module
                .getattr("RaisingResponseCodec")
                .unwrap()
                .call0()
                .unwrap()
                .unbind(),
        };
        assert!(
            raising_response_codec
                .decode_response(&json!({"id": "bad"}))
                .unwrap_err()
                .to_string()
                .contains("decode_response() failed")
        );
    });
}

#[test]
fn async_iter_helpers_cover_stop_error_and_dropped_receiver_paths() {
    let _python = crate::test_support::init_python_test();
    Python::attach(|py| {
        let module = load_module(
            py,
            r#"
import asyncio

class StopIter:
    def __anext__(self):
        raise StopAsyncIteration

    def __aiter__(self):
        return self

class ErrorIter:
    def __anext__(self):
        raise RuntimeError("next boom")

    def __aiter__(self):
        return self

class ValueIter:
    def __init__(self, value):
        self.value = value
        self.done = False

    def __anext__(self):
        async def inner():
            if self.done:
                raise StopAsyncIteration
            self.done = True
            return self.value
        return inner()

    def __aiter__(self):
        return self

class DroppedReceiverIter:
    def __init__(self, value):
        self.value = value
        self.closed = False

    def __anext__(self):
        async def inner():
            return self.value
        return inner()

    def __aiter__(self):
        return self

    async def aclose(self):
        self.closed = True

async def coro_value():
    return {"value": 1}

async def coro_stop():
    raise StopAsyncIteration

async def coro_error():
    raise RuntimeError("await boom")

async def coro_cancel():
    raise asyncio.CancelledError("user cancellation")

async def coro_non_json():
    return object()
"#,
        );

        let stop_iter_cls: Py<PyAny> = module.getattr("StopIter").unwrap().unbind();
        let error_iter_cls: Py<PyAny> = module.getattr("ErrorIter").unwrap().unbind();
        let value_iter_cls: Py<PyAny> = module.getattr("ValueIter").unwrap().unbind();
        let dropped_receiver_iter_cls: Py<PyAny> =
            module.getattr("DroppedReceiverIter").unwrap().unbind();
        let coro_value_fn: Py<PyAny> = module.getattr("coro_value").unwrap().unbind();
        let coro_stop_fn: Py<PyAny> = module.getattr("coro_stop").unwrap().unbind();
        let coro_error_fn: Py<PyAny> = module.getattr("coro_error").unwrap().unbind();
        let coro_cancel_fn: Py<PyAny> = module.getattr("coro_cancel").unwrap().unbind();
        let coro_non_json_fn: Py<PyAny> = module.getattr("coro_non_json").unwrap().unbind();

        let value_payload = crate::convert::json_to_py(py, &json!({"x": 1})).unwrap();
        let dropped_payload = crate::convert::json_to_py(py, &json!({"x": 2})).unwrap();
        let no_loop_payload = crate::convert::json_to_py(py, &json!({"x": 3})).unwrap();
        let no_loop_iter = value_iter_cls.call1(py, (no_loop_payload,)).unwrap();

        with_event_loop(py, |event_loop| {
            let _runtime = tokio::runtime::Runtime::new().unwrap();
            pyo3_async_runtimes::tokio::run_until_complete(event_loop, async move {
                let stop = next_async_iter_coro(&Arc::new(Python::attach(|py| {
                    stop_iter_cls.call0(py).unwrap()
                })))
                .unwrap()
                .unwrap();
                assert!(await_async_iter_value(stop).await.unwrap().is_none());

                let error = next_async_iter_coro(&Arc::new(Python::attach(|py| {
                    error_iter_cls.call0(py).unwrap()
                })))
                .unwrap()
                .unwrap();
                assert!(
                    await_async_iter_value(error)
                        .await
                        .unwrap_err()
                        .to_string()
                        .contains("next boom")
                );

                let value =
                    await_async_iter_value(Python::attach(|py| coro_value_fn.call0(py).unwrap()))
                        .await
                        .unwrap();
                assert_eq!(value.unwrap(), json!({"value": 1}));

                assert!(
                    await_async_iter_value(Python::attach(|py| coro_stop_fn.call0(py).unwrap()))
                        .await
                        .unwrap()
                        .is_none()
                );

                assert!(
                    await_async_iter_value(Python::attach(|py| coro_error_fn.call0(py).unwrap()))
                        .await
                        .unwrap_err()
                        .to_string()
                        .contains("await boom")
                );
                assert!(matches!(
                    await_async_iter_value(Python::attach(|py| coro_cancel_fn.call0(py).unwrap()))
                        .await
                        .unwrap_err(),
                    FlowError::CallbackException { exception_type, .. }
                        if exception_type == "CancelledError"
                ));
                assert!(
                    await_async_iter_value(Python::attach(|py| coro_non_json_fn
                        .call0(py)
                        .unwrap()))
                    .await
                    .unwrap_err()
                    .to_string()
                    .contains("Failed to convert to JSON")
                );

                let (tx, mut rx) = tokio::sync::mpsc::channel(2);
                let (_cancel, cancel_rx) = tokio::sync::watch::channel(false);
                let (closed, _closed_rx) = tokio::sync::watch::channel(None);
                forward_async_iter(
                    Arc::new(Python::attach(|py| {
                        value_iter_cls.call1(py, (value_payload.bind(py),)).unwrap()
                    })),
                    tx,
                    cancel_rx,
                    closed,
                )
                .await;
                assert_eq!(rx.recv().await.unwrap().unwrap(), json!({"x": 1}));
                assert!(rx.recv().await.is_none());

                let (tx, mut rx) = tokio::sync::mpsc::channel(1);
                let (_cancel, cancel_rx) = tokio::sync::watch::channel(false);
                let (closed, _closed_rx) = tokio::sync::watch::channel(None);
                forward_async_iter(
                    Arc::new(Python::attach(|py| error_iter_cls.call0(py).unwrap())),
                    tx,
                    cancel_rx,
                    closed,
                )
                .await;
                assert!(
                    rx.recv()
                        .await
                        .unwrap()
                        .unwrap_err()
                        .to_string()
                        .contains("next boom")
                );

                let (tx, rx) = tokio::sync::mpsc::channel(1);
                drop(rx);
                let (_cancel, cancel_rx) = tokio::sync::watch::channel(false);
                let (closed, _closed_rx) = tokio::sync::watch::channel(None);
                let dropped_iter = Python::attach(|py| {
                    dropped_receiver_iter_cls
                        .call1(py, (dropped_payload.bind(py),))
                        .unwrap()
                });
                forward_async_iter(
                    Arc::new(Python::attach(|py| dropped_iter.clone_ref(py))),
                    tx,
                    cancel_rx,
                    closed,
                )
                .await;
                assert!(Python::attach(|py| {
                    dropped_iter
                        .bind(py)
                        .getattr("closed")
                        .unwrap()
                        .is_truthy()
                        .unwrap()
                }));
                Ok(())
            })
            .unwrap();
        });

        let no_loop_err = match stream_from_async_iter(no_loop_iter, None) {
            Ok(_) => panic!("expected missing event loop error"),
            Err(err) => err,
        };
        assert!(no_loop_err.to_string().contains("no running event loop"));
    });
}

#[test]
fn continuation_scope_lookup_supports_native_only_embeddings() {
    let _python = crate::test_support::init_python_test();
    Python::attach(|py| {
        let modules = py.import("sys").unwrap().getattr("modules").unwrap();
        let wrapper = modules.get_item("nemo_relay").unwrap();
        modules.set_item("nemo_relay", py.None()).unwrap();
        let scope_stack = python_invocation_scope_stack(py);
        modules.set_item("nemo_relay", wrapper).unwrap();
        assert!(scope_stack.unwrap().is_none());
    });
}

#[test]
fn next_wrappers_cover_success_and_error_paths() {
    let _python = crate::test_support::init_python_test();
    Python::attach(|py| {
        let tool_args = crate::convert::json_to_py(py, &json!({"x": 7})).unwrap();
        let helpers = load_module(
            py,
            r#"
async def await_value(awaitable):
    return await awaitable

async def collect_stream(awaitable):
    stream = await awaitable
    items = []
    async for chunk in stream:
        items.append(chunk)
    return items
"#,
        );
        let await_value_fn: Py<PyAny> = helpers.getattr("await_value").unwrap().unbind();
        let collect_stream_fn: Py<PyAny> = helpers.getattr("collect_stream").unwrap().unbind();

        with_event_loop(py, |event_loop| {
            pyo3_async_runtimes::tokio::run_until_complete(event_loop, async move {
                let continuation_context = MiddlewareContinuationContext::capture();
                let tool_next = PyToolNextFn {
                    inner: Arc::new(|args| {
                        Box::pin(async move {
                            Ok(
                                nemo_relay_runtime::api::tool::ToolExecutionResult::annotated(
                                    json!({"echo": args["x"]}),
                                    json!({"source": "next"}),
                                ),
                            )
                        })
                    }),
                    context: continuation_context.clone(),
                };
                let tool_awaitable = Python::attach(|py| {
                    tool_next.__call__(py, tool_args.bind(py)).unwrap().unbind()
                });
                let tool_future = Python::attach(|py| {
                    let helper_call = await_value_fn
                        .call1(py, (tool_awaitable.bind(py),))
                        .unwrap();
                    pyo3_async_runtimes::tokio::into_future(helper_call.into_bound(py)).unwrap()
                });
                let tool_result = tool_future.await.unwrap();
                Python::attach(|py| {
                    assert_eq!(
                        crate::convert::py_to_json(
                            &tool_result.bind(py).getattr("result").unwrap()
                        )
                        .unwrap(),
                        json!({"echo": 7})
                    );
                    assert_eq!(
                        crate::convert::py_to_json(
                            &tool_result.bind(py).getattr("annotation").unwrap()
                        )
                        .unwrap(),
                        json!({"source": "next"})
                    );
                });

                let tool_next_err = PyToolNextFn {
                    inner: Arc::new(|_| {
                        Box::pin(async { Err(FlowError::Internal("tool next boom".into())) })
                    }),
                    context: continuation_context.clone(),
                };
                let tool_err_awaitable = Python::attach(|py| {
                    tool_next_err
                        .__call__(py, tool_args.bind(py))
                        .unwrap()
                        .unbind()
                });
                let tool_err_future = Python::attach(|py| {
                    let helper_call = await_value_fn
                        .call1(py, (tool_err_awaitable.bind(py),))
                        .unwrap();
                    pyo3_async_runtimes::tokio::into_future(helper_call.into_bound(py)).unwrap()
                });
                assert!(
                    tool_err_future
                        .await
                        .unwrap_err()
                        .to_string()
                        .contains("tool next boom")
                );

                let llm_next = PyLlmNextFn {
                    inner: Arc::new(|request| {
                        Box::pin(async move { Ok(json!({"model": request.content["model"]})) })
                    }),
                    context: continuation_context.clone(),
                };
                let llm_awaitable = Python::attach(|py| {
                    llm_next
                        .__call__(
                            py,
                            PyLLMRequest {
                                inner: make_request(),
                            },
                        )
                        .unwrap()
                        .unbind()
                });
                let llm_future = Python::attach(|py| {
                    let helper_call = await_value_fn.call1(py, (llm_awaitable.bind(py),)).unwrap();
                    pyo3_async_runtimes::tokio::into_future(helper_call.into_bound(py)).unwrap()
                });
                let llm_result = llm_future.await.unwrap();
                assert_eq!(
                    Python::attach(|py| crate::convert::py_to_json(llm_result.bind(py)).unwrap()),
                    json!({"model": "test-model"})
                );

                let llm_next_err = PyLlmNextFn {
                    inner: Arc::new(|_| {
                        Box::pin(async { Err(FlowError::Internal("llm next boom".into())) })
                    }),
                    context: continuation_context.clone(),
                };
                let llm_err_awaitable = Python::attach(|py| {
                    llm_next_err
                        .__call__(
                            py,
                            PyLLMRequest {
                                inner: make_request(),
                            },
                        )
                        .unwrap()
                        .unbind()
                });
                let llm_err_future = Python::attach(|py| {
                    let helper_call = await_value_fn
                        .call1(py, (llm_err_awaitable.bind(py),))
                        .unwrap();
                    pyo3_async_runtimes::tokio::into_future(helper_call.into_bound(py)).unwrap()
                });
                assert!(
                    llm_err_future
                        .await
                        .unwrap_err()
                        .to_string()
                        .contains("llm next boom")
                );

                let stream_next = PyLlmStreamNextFn {
                    inner: Arc::new(|_| {
                        Box::pin(async move {
                            Ok(nemo_relay_runtime::api::runtime::LlmJsonStream::new(
                                tokio_stream::iter(vec![Ok(json!({"chunk": 1}))]),
                            ))
                        })
                    }),
                    context: continuation_context.clone(),
                };
                let stream_awaitable = Python::attach(|py| {
                    stream_next
                        .__call__(
                            py,
                            PyLLMRequest {
                                inner: make_request(),
                            },
                        )
                        .unwrap()
                        .unbind()
                });
                let stream_future = Python::attach(|py| {
                    let helper_call = collect_stream_fn
                        .call1(py, (stream_awaitable.bind(py),))
                        .unwrap();
                    pyo3_async_runtimes::tokio::into_future(helper_call.into_bound(py)).unwrap()
                });
                let stream_items = stream_future.await.unwrap();
                assert_eq!(
                    Python::attach(|py| crate::convert::py_to_json(stream_items.bind(py)).unwrap()),
                    json!([{"chunk": 1}])
                );

                let stream_next_err = PyLlmStreamNextFn {
                    inner: Arc::new(|_| {
                        Box::pin(async { Err(FlowError::Internal("stream next boom".into())) })
                    }),
                    context: continuation_context,
                };
                let stream_err_awaitable = Python::attach(|py| {
                    stream_next_err
                        .__call__(
                            py,
                            PyLLMRequest {
                                inner: make_request(),
                            },
                        )
                        .unwrap()
                        .unbind()
                });
                let stream_err_future = Python::attach(|py| {
                    let helper_call = collect_stream_fn
                        .call1(py, (stream_err_awaitable.bind(py),))
                        .unwrap();
                    pyo3_async_runtimes::tokio::into_future(helper_call.into_bound(py)).unwrap()
                });
                assert!(
                    stream_err_future
                        .await
                        .unwrap_err()
                        .to_string()
                        .contains("stream next boom")
                );
                Ok(())
            })
            .unwrap();
        });
    });
}

#[test]
fn event_sanitize_wrapper_covers_conversion_success_and_error_propagation() {
    use nemo_relay_runtime::api::event::{BaseEvent, MarkEvent};

    let _python = crate::test_support::init_python_test();
    let (_context_module, sanitized_fn, async_sanitizer, raises_fn, invalid_fn) =
        Python::attach(|py| {
            let context_module = install_event_sanitizer_context_module(py);
            let module = load_module(
                py,
                r#"
import asyncio

def sanitize(event, fields):
    assert event.kind == "mark"
    fields["data"] = {"safe": event.name}
    fields["metadata"] = None
    return fields

async def async_sanitize(event, fields):
    await asyncio.sleep(0)
    fields["data"] = {"async_safe": event.name}
    return fields

def raises(event, fields):
    raise RuntimeError("sanitize boom")

def invalid(event, fields):
    return "not fields"
"#,
            );
            (
                context_module,
                wrap_py_event_sanitize_fn(module.getattr("sanitize").unwrap().unbind()),
                wrap_py_event_sanitize_fn(module.getattr("async_sanitize").unwrap().unbind()),
                wrap_py_event_sanitize_fn(module.getattr("raises").unwrap().unbind()),
                wrap_py_event_sanitize_fn(module.getattr("invalid").unwrap().unbind()),
            )
        });
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder().name("checkpoint").build(),
        None,
        None,
    ));
    let fields = EventSanitizeFields {
        data: Some(json!({"secret": true})),
        category_profile: None,
        metadata: Some(json!({"secret": true})),
    };

    let runtime = tokio::runtime::Runtime::new().unwrap();
    let sanitized = runtime
        .block_on(sanitized_fn(Arc::new(event.clone()), fields.clone()))
        .unwrap();
    assert_eq!(sanitized.data, Some(json!({"safe": "checkpoint"})));
    assert_eq!(sanitized.metadata, None);

    let async_sanitized = runtime
        .block_on(async_sanitizer(Arc::new(event.clone()), fields.clone()))
        .unwrap();
    assert_eq!(
        async_sanitized.data,
        Some(json!({"async_safe": "checkpoint"}))
    );

    let raised = runtime
        .block_on(raises_fn(Arc::new(event.clone()), fields.clone()))
        .unwrap_err();
    assert!(raised.to_string().contains("sanitize boom"));

    let invalid = runtime
        .block_on(invalid_fn(Arc::new(event), fields))
        .unwrap_err();
    assert!(
        invalid
            .to_string()
            .contains("invalid event sanitizer result")
    );
}

#[test]
fn event_metadata_injector_wrapper_covers_sync_async_and_invalid_results() {
    use nemo_relay_runtime::api::event::{BaseEvent, MarkEvent};

    let _python = crate::test_support::init_python_test();
    let (_context_module, sync_injector, async_injector, invalid_injector) = Python::attach(|py| {
        let context_module = install_event_sanitizer_context_module(py);
        let module = load_module(
            py,
            r#"
import asyncio

def inject(event):
    return {"python.sync": event.name}

async def inject_async(event):
    await asyncio.sleep(0)
    return {"python.async": True}

def invalid(event):
    return [event.name]
"#,
        );
        (
            context_module,
            wrap_py_event_metadata_injector_fn(module.getattr("inject").unwrap().unbind()),
            wrap_py_event_metadata_injector_fn(module.getattr("inject_async").unwrap().unbind()),
            wrap_py_event_metadata_injector_fn(module.getattr("invalid").unwrap().unbind()),
        )
    });
    let event = Arc::new(Event::Mark(MarkEvent::new(
        BaseEvent::builder().name("checkpoint").build(),
        None,
        None,
    )));
    let runtime = tokio::runtime::Runtime::new().unwrap();

    let sync_values = runtime.block_on(sync_injector(event.clone())).unwrap();
    assert_eq!(sync_values.get("python.sync"), Some(&json!("checkpoint")));

    let async_values = runtime.block_on(async_injector(event.clone())).unwrap();
    assert_eq!(async_values.get("python.async"), Some(&json!(true)));

    let invalid = runtime.block_on(invalid_injector(event)).unwrap_err();
    assert!(
        invalid
            .to_string()
            .contains("invalid event metadata injector result")
    );
}

#[test]
fn awaitable_middleware_wrappers_cover_success_and_failure() {
    let _python = crate::test_support::init_python_test();
    Python::attach(|py| {
        let module = load_module(
            py,
            r#"
async def tool_ok(name, args):
    return {"name": name, "value": args["value"] + 1}

async def tool_fail(name, args):
    raise RuntimeError("async tool boom")

async def llm_ok(request):
    return None

async def llm_fail(request):
    raise RuntimeError("async llm boom")
"#,
        );
        let tool_ok = wrap_py_tool_fn(module.getattr("tool_ok").unwrap().unbind());
        let tool_fail = wrap_py_tool_fn(module.getattr("tool_fail").unwrap().unbind());
        let llm_ok = wrap_py_llm_conditional_fn(module.getattr("llm_ok").unwrap().unbind());
        let llm_fail = wrap_py_llm_conditional_fn(module.getattr("llm_fail").unwrap().unbind());

        with_event_loop(py, |event_loop| {
            pyo3_async_runtimes::tokio::run_until_complete(event_loop, async move {
                assert_eq!(
                    tool_ok("demo".into(), json!({"value": 1})).await.unwrap(),
                    json!({"name": "demo", "value": 2})
                );
                assert!(
                    tool_fail("demo".into(), json!({"value": 1}))
                        .await
                        .unwrap_err()
                        .to_string()
                        .contains("async tool boom")
                );
                assert_eq!(llm_ok(make_request()).await.unwrap(), None);
                assert!(
                    llm_fail(make_request())
                        .await
                        .unwrap_err()
                        .to_string()
                        .contains("async llm boom")
                );
                Ok(())
            })
            .unwrap();
        });
    });
}

#[test]
fn background_middleware_accepts_custom_awaitables() {
    let _python = crate::test_support::init_python_test();
    let (_context_module, llm_custom) = Python::attach(|py| {
        let context_module = install_event_sanitizer_context_module(py);
        let module = load_module(
            py,
            r#"
class CustomAwaitable:
    def __await__(self):
        async def resolve():
            return None
        return resolve().__await__()

def llm_custom_awaitable(request):
    return CustomAwaitable()
"#,
        );
        (
            context_module,
            wrap_py_llm_conditional_fn(module.getattr("llm_custom_awaitable").unwrap().unbind()),
        )
    });

    let runtime = tokio::runtime::Runtime::new().unwrap();
    assert_eq!(runtime.block_on(llm_custom(make_request())).unwrap(), None);
}

#[test]
fn detached_callback_context_routes_to_its_loop_only_while_in_flight() {
    let _python = crate::test_support::init_python_test();
    Python::attach(|py| {
        let _context_module = install_event_sanitizer_context_module(py);
        let module = load_module(
            py,
            r#"
import asyncio
import contextvars
import threading
from concurrent.futures import Future

from nemo_relay._event_sanitizer_context import DetachedLoop

detached_loop = DetachedLoop()


def start():
    entered = Future()

    async def callback():
        release = asyncio.Event()
        entered.set_result((asyncio.get_running_loop(), contextvars.copy_context(), release))
        await release.wait()

    finished = detached_loop.submit(callback(), None)
    return (*entered.result(timeout=5), finished)


def finish(loop, release, finished):
    loop.call_soon_threadsafe(release.set)
    finished.result(timeout=5)


def serve():
    loop = asyncio.new_event_loop()
    serving = Future()
    loop.call_soon(serving.set_result, None)
    thread = threading.Thread(target=loop.run_forever, daemon=True)
    thread.start()
    serving.result(timeout=5)
    return loop, thread


def stop(loop, thread):
    loop.call_soon_threadsafe(loop.stop)
    thread.join(timeout=5)
    loop.close()
"#,
        );
        let routes = |event_loop: &Bound<'_, PyAny>, context: &Bound<'_, PyAny>| {
            running_task_locals(
                py,
                TaskLocals::new(event_loop.clone()).with_context(context.clone()),
            )
            .unwrap()
            .is_some()
        };
        let (callback_loop, context, release, finished) = module
            .getattr("start")
            .unwrap()
            .call0()
            .unwrap()
            .extract::<(
                Bound<'_, PyAny>,
                Bound<'_, PyAny>,
                Bound<'_, PyAny>,
                Bound<'_, PyAny>,
            )>()
            .unwrap();
        let (other_loop, thread) = module
            .getattr("serve")
            .unwrap()
            .call0()
            .unwrap()
            .extract::<(Bound<'_, PyAny>, Bound<'_, PyAny>)>()
            .unwrap();
        let unowned = py
            .import("contextvars")
            .unwrap()
            .call_method0("Context")
            .unwrap();

        assert!(routes(&callback_loop, &context));

        module
            .getattr("finish")
            .unwrap()
            .call1((&callback_loop, release, finished))
            .unwrap();

        assert!(!routes(&callback_loop, &context));
        assert!(routes(&callback_loop, &unowned));
        assert!(routes(&other_loop, &context));

        module
            .getattr("stop")
            .unwrap()
            .call1((other_loop, thread))
            .unwrap();
    });
}

#[test]
fn execution_next_context_restores_scope() {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let scope_stack = nemo_relay_runtime::api::runtime::create_scope_stack();
        let context =
            nemo_relay_runtime::api::runtime::with_scope_stack(scope_stack.clone(), || {
                MiddlewareContinuationContext::capture()
            });

        let observed =
            tokio::spawn(async move { context.run(async move { current_scope_stack() }).await })
                .await
                .unwrap();

        assert!(Arc::ptr_eq(&observed, &scope_stack));
    });
}

#[test]
fn application_error_message_is_plain_and_str_failures_preserve_the_source() {
    let _python = crate::test_support::init_python_test();
    Python::attach(|py| {
        let module = load_module(
            py,
            r#"
class TicketError(TypeError):
    pass
class UnprintableError(Exception):
    def __str__(self):
        raise RuntimeError("cannot stringify")
"#,
        );
        for (class, expected) in [
            ("TicketError", "ticket lookup failed"),
            ("UnprintableError", "<exception message unavailable>"),
        ] {
            let original = module
                .getattr(class)
                .unwrap()
                .call1(("ticket lookup failed",))
                .unwrap();
            let error = python_callback_error(PyErr::from_value(original.clone()));
            assert_eq!(error.to_string(), expected);
            assert_eq!(error.otel_error_type(), "application_error");
            assert_eq!(error.exception_type(), Some(class));
            assert!(flow_error_to_py_err(error).value(py).is(&original));
        }
    });
}

const PENDING_EXCEPTION_HELPERS: &str = r#"
class Loop:
    def __init__(self):
        self.callbacks = []

    def is_closed(self):
        return False

    def call_soon_threadsafe(self, callback, *, context=None):
        self.callbacks.append(callback)

class Awaitable:
    closed = False

    def close(self):
        self.closed = True

class Task:
    _asyncio_future_blocking = False

    def add_done_callback(self, callback):
        self.done_callback = callback

    def cancel(self):
        return True

def throw(error):
    raise error

def drop_while_raising(owners, error):
    (owners.pop(), throw(error))

def caught_while_dropping(owners, error):
    try:
        drop_while_raising(owners, error)
    except BaseException as caught:
        return caught
"#;

#[pyclass]
struct HeldFuture {
    _future: Mutex<PyValueFuture>,
}

fn assert_unscheduled_awaitable_drop_keeps(py: Python<'_>, error: PyErr) {
    let module = load_module(py, PENDING_EXCEPTION_HELPERS);
    let event_loop = module.getattr("Loop").unwrap().call0().unwrap();
    let awaitable = module.getattr("Awaitable").unwrap().call0().unwrap();
    let locals = TaskLocals::new(event_loop.clone());
    let _scheduled = schedule_python_awaitable(py, awaitable.clone().unbind(), &locals).unwrap();

    let caught = module
        .getattr("caught_while_dropping")
        .unwrap()
        .call1((event_loop.getattr("callbacks").unwrap(), error.value(py)))
        .unwrap();

    assert!(awaitable.getattr("closed").unwrap().is_truthy().unwrap());
    assert!(caught.is(error.value(py)));
}

#[test]
fn unscheduled_awaitable_drop_keeps_pending_exception() {
    let _python = crate::test_support::init_python_test();
    Python::attach(|py| {
        assert_unscheduled_awaitable_drop_keeps(
            py,
            pyo3::exceptions::PyValueError::new_err("pending"),
        );
    });
}

#[test]
fn unscheduled_awaitable_drop_keeps_pending_panic_exception() {
    let _python = crate::test_support::init_python_test();
    Python::attach(|py| {
        assert_unscheduled_awaitable_drop_keeps(
            py,
            pyo3::panic::PanicException::new_err("pending"),
        );
    });
}

#[test]
fn scheduled_task_cancel_on_drop_keeps_pending_exception() {
    let _python = crate::test_support::init_python_test();
    Python::attach(|py| {
        let module = load_module(py, PENDING_EXCEPTION_HELPERS);
        let event_loop = module.getattr("Loop").unwrap().call0().unwrap();
        let callbacks = event_loop.getattr("callbacks").unwrap();
        let task = module.getattr("Task").unwrap().call0().unwrap();
        let locals = TaskLocals::new(event_loop.clone());
        let future = cancellable_future_with_locals(py, task.clone().unbind(), &locals).unwrap();
        callbacks.call_method0("pop").unwrap().call0().unwrap();
        let held = HeldFuture {
            _future: Mutex::new(future),
        };
        let owners = PyList::new(py, [Py::new(py, held).unwrap()]).unwrap();
        let error = pyo3::exceptions::PyValueError::new_err("pending");

        let caught = module
            .getattr("caught_while_dropping")
            .unwrap()
            .call1((owners, error.value(py)))
            .unwrap();

        let cancel = task.getattr("cancel").unwrap();
        assert!(callbacks.get_item(0).unwrap().eq(cancel).unwrap());
        assert!(caught.is(error.value(py)));
    });
}
