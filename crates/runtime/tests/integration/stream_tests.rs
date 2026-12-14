// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration tests for stream in the NeMo Relay runtime crate.

#![allow(clippy::await_holding_lock)]

use std::future::Future;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use nemo_relay_codecs::anthropic::{AnthropicMessagesCodec, AnthropicMessagesStreamingCodec};
use nemo_relay_codecs::gemini_generate_content::{
    GeminiGenerateContentCodec, GeminiGenerateContentStreamingCodec,
};
use nemo_relay_codecs::openai_chat::{OpenAIChatCodec, OpenAIChatStreamingCodec};
use nemo_relay_codecs::openai_responses::{OpenAIResponsesCodec, OpenAIResponsesStreamingCodec};
use nemo_relay_model_pricing::{
    PricingCatalog, PricingResolver, reset_active_pricing_resolver, set_active_pricing_resolver,
};
use nemo_relay_runtime::api::event::{Event, ScopeCategory};
use nemo_relay_runtime::api::llm::{LlmAttributes, LlmHandle, LlmRequest};
use nemo_relay_runtime::api::llm::{
    LlmCallParams, LlmStreamCallExecuteParams, llm_call, llm_stream_call_execute,
};
use nemo_relay_runtime::api::optimization::LlmOptimizationRecorder;
use nemo_relay_runtime::api::registry::{
    deregister_llm_sanitize_response_guardrail, deregister_llm_stream_execution_intercept,
    register_llm_sanitize_response_guardrail, register_llm_stream_execution_intercept,
};
use nemo_relay_runtime::api::runtime::global_context;
use nemo_relay_runtime::api::runtime::subscriber_dispatcher::flush_subscribers_with_started_signal;
use nemo_relay_runtime::api::runtime::{
    LlmBorrowedCollectorFn, LlmCollector, LlmFinalizer, LlmJsonStream, LlmStreamCloseOutcome,
    LlmStreamInner, NemoRelayContextState,
};
use nemo_relay_runtime::api::scope::{
    PopScopeParams, PushScopeParams, ScopeType, pop_scope, push_scope,
};
use nemo_relay_runtime::api::subscriber::{
    deregister_subscriber, flush_subscribers, register_subscriber,
};
use nemo_relay_runtime::json::Json;
use nemo_relay_runtime::stream::LlmStreamWrapper;
use nemo_relay_types::codec::optimization::LlmOptimizationContribution;
use nemo_relay_types::codec::streaming::StreamingCodec;
use nemo_relay_types::error::FlowError;
use nemo_relay_types::error::Result;
use serde_json::json;
use tokio_stream::{Stream, StreamExt};

// Serialize all tests since they share global state
static TEST_MUTEX: Mutex<()> = Mutex::new(());

struct ResetPricingResolverGuard;

impl Drop for ResetPricingResolverGuard {
    fn drop(&mut self) {
        let _ = reset_active_pricing_resolver();
    }
}

fn is_llm_end(event: &Event) -> bool {
    event.scope_type() == Some(nemo_relay_runtime::api::scope::ScopeType::Llm)
        && event.scope_category() == Some(ScopeCategory::End)
}

fn reset_global() {
    let ctx = global_context();
    let mut state = ctx.write().unwrap();
    *state = NemoRelayContextState::new();
}

fn make_llm_handle(name: &str) -> LlmHandle {
    LlmHandle::builder()
        .name(name.to_string())
        .attributes(LlmAttributes::STREAMING)
        .build()
}

fn make_optimized_llm_handle(name: &str, producer: &str) -> (LlmHandle, LlmOptimizationRecorder) {
    let handle = make_llm_handle(name);
    let recorder = handle.optimization_recorder.clone();
    assert!(recorder.record(LlmOptimizationContribution::new(producer, "stream_test")));
    (handle, recorder)
}

fn make_stream(items: Vec<Result<Json>>) -> LlmJsonStream {
    LlmJsonStream::new(tokio_stream::iter(items))
}

fn install_anthropic_fallback_pricing() {
    let catalog = PricingCatalog::from_json_str(
        &json!({
            "version": 1,
            "entries": [{
                "provider": "anthropic",
                "model_id": "claude-fallback",
                "pricing_as_of": "2026-09-25",
                "pricing_source": "test",
                "rates": {"input_per_million": 1.0, "output_per_million": 2.0},
                "prompt_cache": {"read_accounting": "included_in_prompt_tokens"}
            }]
        })
        .to_string(),
    )
    .unwrap();
    set_active_pricing_resolver(PricingResolver::from_catalogs(vec![catalog])).unwrap();
}

struct CloseTrackingStream {
    stream: Pin<Box<dyn Stream<Item = Result<Json>> + Send>>,
    close_calls: Arc<AtomicUsize>,
    close_error: Option<FlowError>,
    closed: bool,
}

impl Stream for CloseTrackingStream {
    type Item = Result<Json>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        if self.closed {
            Poll::Ready(None)
        } else {
            self.stream.as_mut().poll_next(cx)
        }
    }
}

impl LlmStreamInner for CloseTrackingStream {
    fn close(mut self: Pin<&mut Self>) -> Pin<Box<dyn Future<Output = Result<()>> + Send + '_>> {
        self.closed = true;
        self.close_calls.fetch_add(1, Ordering::SeqCst);
        let close_error = self.close_error.clone();
        Box::pin(async move { close_error.map_or(Ok(()), Err) })
    }
}

struct SplitCloseStream;

impl SplitCloseStream {
    fn outcome() -> LlmStreamCloseOutcome {
        LlmStreamCloseOutcome {
            cleanup: Err(FlowError::Internal("cleanup failed".into())),
            finalizer: Err(FlowError::Internal("finalizer failed".into())),
        }
    }
}

impl Stream for SplitCloseStream {
    type Item = Result<Json>;

    fn poll_next(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Poll::Ready(None)
    }
}

impl LlmStreamInner for SplitCloseStream {
    fn close(self: Pin<&mut Self>) -> Pin<Box<dyn Future<Output = Result<()>> + Send + '_>> {
        Box::pin(async { Self::outcome().into_result() })
    }

    fn close_outcome(
        self: Pin<&mut Self>,
    ) -> Pin<Box<dyn Future<Output = LlmStreamCloseOutcome> + Send + '_>> {
        Box::pin(async { Self::outcome() })
    }
}

struct FinalizerFailedStream;

impl FinalizerFailedStream {
    fn outcome() -> LlmStreamCloseOutcome {
        LlmStreamCloseOutcome {
            cleanup: Ok(()),
            finalizer: Err(FlowError::Internal("finalizer failed".into())),
        }
    }
}

impl Stream for FinalizerFailedStream {
    type Item = Result<Json>;

    fn poll_next(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Poll::Ready(None)
    }
}

impl LlmStreamInner for FinalizerFailedStream {
    fn close(self: Pin<&mut Self>) -> Pin<Box<dyn Future<Output = Result<()>> + Send + '_>> {
        Box::pin(async { Self::outcome().into_result() })
    }

    fn close_outcome(
        self: Pin<&mut Self>,
    ) -> Pin<Box<dyn Future<Output = LlmStreamCloseOutcome> + Send + '_>> {
        Box::pin(async { Self::outcome() })
    }
}

struct DropTrackingStream {
    drops: Arc<AtomicUsize>,
}

impl Stream for DropTrackingStream {
    type Item = Result<Json>;

    fn poll_next(self: Pin<&mut Self>, _: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        Poll::Pending
    }
}

impl Drop for DropTrackingStream {
    fn drop(&mut self) {
        self.drops.fetch_add(1, Ordering::SeqCst);
    }
}

fn captured_snapshot<T: Clone>(items: &Arc<Mutex<Vec<T>>>) -> Vec<T> {
    flush_subscribers().unwrap();
    items.lock().unwrap().clone()
}

#[tokio::test]
async fn response_completion_borrows_raw_aggregate_before_sanitization_and_publication() {
    let _lock = TEST_MUTEX.lock().unwrap();
    for (sanitize, asynchronous) in [(false, false), (true, false), (false, true), (true, true)] {
        reset_global();
        let response = json!({"text": "private final response"});
        let pointer = response["text"].as_str().unwrap().as_ptr() as usize;
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let observed = Arc::new(AtomicUsize::new(0));
        let published = Arc::new(AtomicUsize::new(0));
        let finalized = Arc::new(AtomicUsize::new(0));
        if sanitize {
            nemo_relay_runtime::api::registry::register_llm_sanitize_response_guardrail(
                "observer-order",
                1,
                Arc::new({
                    let observed = observed.clone();
                    move |mut response, _| {
                        assert_eq!(observed.load(Ordering::SeqCst), 1);
                        assert_eq!(
                            response["text"].as_str().unwrap().as_ptr() as usize,
                            pointer
                        );
                        Box::pin(async move {
                            response["text"] = json!("redacted");
                            Ok(Some(response))
                        })
                    }
                }),
            )
            .unwrap();
        }
        register_subscriber(
            "observer-publication",
            Arc::new({
                let observed = observed.clone();
                let published = published.clone();
                move |event| {
                    if is_llm_end(event) {
                        assert_eq!(observed.load(Ordering::SeqCst), 1);
                        let text = event.data().unwrap()["text"].as_str().unwrap();
                        if sanitize {
                            assert_eq!(text, "redacted");
                        } else {
                            assert_eq!(text.as_ptr() as usize, pointer);
                        }
                        published.fetch_add(1, Ordering::SeqCst);
                    }
                }
            }),
        )
        .unwrap();
        let observer: nemo_relay_runtime::api::llm::gateway::ResponseCompletionFn = Box::new({
            let started = started.clone();
            let release = release.clone();
            move |response| {
                Box::pin(async move {
                    assert_eq!(
                        response["text"].as_str().unwrap().as_ptr() as usize,
                        pointer
                    );
                    started.notify_one();
                    release.notified().await;
                    assert_eq!(response["text"], "private final response");
                    observed.fetch_add(1, Ordering::SeqCst);
                    Ok(())
                })
            }
        });
        let finalizer_calls = finalized.clone();
        let finalize = move || {
            finalizer_calls.fetch_add(1, Ordering::SeqCst);
            response
        };
        let finalizer = if asynchronous {
            LlmFinalizer::new_async(move || async move {
                tokio::task::yield_now().await;
                Ok(finalize())
            })
        } else {
            finalize.into()
        };
        let mut stream = nemo_relay_runtime::api::llm::gateway::execute(
            LlmStreamCallExecuteParams::builder()
                .name("observer-order")
                .request(LlmRequest {
                    headers: Default::default(),
                    content: json!({}),
                })
                .func(Arc::new(|_| Box::pin(async { Ok(make_stream(vec![])) })))
                .collector(Box::new(|_| Ok(())))
                .finalizer(finalizer)
                .build(),
            observer,
        )
        .await
        .unwrap();
        assert!(stream.next().await.is_none());
        assert_eq!(finalized.load(Ordering::SeqCst), 1);
        tokio::time::timeout(std::time::Duration::from_secs(5), started.notified())
            .await
            .unwrap();
        assert_eq!(published.load(Ordering::SeqCst), 0);
        release.notify_one();
        drop(stream);
        flush_subscribers().unwrap();
        assert_eq!(published.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test]
async fn targeted_turn_output_follows_stream_end_without_blocking_caller() {
    use nemo_relay_runtime::api::llm::gateway::execute_with_telemetry;
    use nemo_relay_runtime::api::registry::register_scope_sanitize_end_guardrail;
    use nemo_relay_runtime::api::scope::gateway::{
        pop_scope_with_response_delivery, response_telemetry_derived,
    };

    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let release = Arc::new(tokio::sync::Notify::new());
    let private_completions = Arc::new(AtomicUsize::new(0));
    let sanitizer_calls = Arc::new(AtomicUsize::new(0));
    let output = Arc::new(Mutex::new(Vec::new()));
    register_llm_sanitize_response_guardrail("turn-output-targeted", 1, {
        let release = release.clone();
        let sanitizer_calls = sanitizer_calls.clone();
        Arc::new(move |response, context| {
            let release = release.clone();
            sanitizer_calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move {
                context.annotation_refresh.require_for_telemetry_reuse();
                assert_eq!(response, json!({"text":"raw answer"}));
                tokio::time::timeout(Duration::from_secs(5), release.notified())
                    .await
                    .unwrap();
                Ok(Some(
                    json!({"text":"clean answer","event_only":"private details"}),
                ))
            })
        })
    })
    .unwrap();
    register_scope_sanitize_end_guardrail(
        "turn-output-policy",
        1,
        Arc::new(|event, mut fields| {
            Box::pin(async move {
                if event.name() == "targeted-llm" {
                    fields
                        .data
                        .as_mut()
                        .unwrap()
                        .as_object_mut()
                        .unwrap()
                        .remove("event_only");
                } else if event.name() == "targeted-turn" {
                    let data = fields.data.as_mut().unwrap();
                    assert_eq!(data, &json!({"text":"clean answer"}));
                    assert!(response_telemetry_derived(data));
                    data["turn_policy"] = json!("applied");
                    assert!(!response_telemetry_derived(data));
                }
                Ok(fields)
            })
        }),
    )
    .unwrap();
    register_subscriber("turn-output-capture", {
        let output = output.clone();
        Arc::new(move |event| {
            if event.scope_category() == Some(ScopeCategory::End) {
                output
                    .lock()
                    .unwrap()
                    .push((event.name().to_owned(), event.data().cloned()));
            }
        })
    })
    .unwrap();
    let turn = push_scope(
        PushScopeParams::builder()
            .name("targeted-turn")
            .scope_type(ScopeType::Custom)
            .build(),
    )
    .unwrap();
    let (sender, receiver) = tokio::sync::oneshot::channel();
    let mut stream = execute_with_telemetry(
        LlmStreamCallExecuteParams::builder()
            .name("targeted-llm")
            .request(LlmRequest {
                headers: Default::default(),
                content: json!({}),
            })
            .func(Arc::new(|_| {
                Box::pin(async { Ok(make_stream(vec![Ok(json!({"text":"raw answer"}))])) })
            }))
            .collector(Box::new(|_| Ok(())))
            .finalizer(Box::new(|| json!({"text":"raw answer"})))
            .build(),
        Box::new({
            let private_completions = private_completions.clone();
            move |response| {
                assert_eq!(response, &json!({"text":"raw answer"}));
                private_completions.fetch_add(1, Ordering::SeqCst);
                Box::pin(async { Ok(()) })
            }
        }),
        Some(sender),
    )
    .await
    .unwrap();
    assert_eq!(
        stream.next().await.unwrap().unwrap(),
        json!({"text":"raw answer"})
    );
    assert!(
        tokio::time::timeout(Duration::from_secs(1), stream.next())
            .await
            .unwrap()
            .is_none()
    );
    let delivered = pop_scope_with_response_delivery(
        PopScopeParams::builder()
            .handle_uuid(&turn.uuid)
            .output(json!({"status":"completed"}))
            .build(),
        json!({"text":"raw answer"}),
        receiver,
    )
    .unwrap();
    assert!(output.lock().unwrap().is_empty());
    release.notify_one();
    delivered.wait().await.unwrap();
    assert_eq!(private_completions.load(Ordering::SeqCst), 1);
    assert_eq!(sanitizer_calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        *output.lock().unwrap(),
        [
            ("targeted-llm".into(), Some(json!({"text":"clean answer"}))),
            (
                "targeted-turn".into(),
                Some(json!({"text":"clean answer","turn_policy":"applied"}))
            ),
        ]
    );
}

#[tokio::test]
async fn response_completion_termination_and_failures_preserve_single_end_publication() {
    let _lock = TEST_MUTEX.lock().unwrap();
    for termination in ["complete", "error", "close", "drop"] {
        for outcome in ["ok", "error", "creation-panic", "future-panic"] {
            reset_global();
            let observed = Arc::new(AtomicUsize::new(0));
            let finalized = Arc::new(AtomicUsize::new(0));
            let published = Arc::new(AtomicUsize::new(0));
            register_subscriber(
                "observer-failures",
                Arc::new({
                    let published = published.clone();
                    move |event| {
                        if is_llm_end(event) {
                            assert_eq!(event.data(), Some(&json!({"text": "final"})));
                            published.fetch_add(1, Ordering::SeqCst);
                        }
                    }
                }),
            )
            .unwrap();
            let observer_calls = observed.clone();
            let observer: nemo_relay_runtime::api::llm::gateway::ResponseCompletionFn =
                Box::new(move |_| {
                    observer_calls.fetch_add(1, Ordering::SeqCst);
                    assert_ne!(
                        outcome, "creation-panic",
                        "expected observer creation panic"
                    );
                    Box::pin(async move {
                        tokio::task::yield_now().await;
                        assert_ne!(outcome, "future-panic", "expected observer future panic");
                        if outcome == "error" {
                            Err(FlowError::Internal("expected observer error".into()))
                        } else {
                            Ok(())
                        }
                    })
                });
            let finalizer_calls = finalized.clone();
            let mut stream = nemo_relay_runtime::api::llm::gateway::execute(
                LlmStreamCallExecuteParams::builder()
                    .name("observer-failures")
                    .request(LlmRequest {
                        headers: Default::default(),
                        content: json!({}),
                    })
                    .func(Arc::new(move |_| {
                        Box::pin(async move {
                            Ok(match termination {
                                "complete" => make_stream(vec![]),
                                "error" => {
                                    make_stream(vec![Err(FlowError::Internal("upstream".into()))])
                                }
                                _ => LlmJsonStream::new(tokio_stream::pending()),
                            })
                        })
                    }))
                    .collector(Box::new(|_| Ok(())))
                    .finalizer(Box::new(move || {
                        finalizer_calls.fetch_add(1, Ordering::SeqCst);
                        json!({"text": "final"})
                    }))
                    .build(),
                observer,
            )
            .await
            .unwrap();
            match termination {
                "complete" => assert!(stream.next().await.is_none()),
                "error" => assert!(stream.next().await.unwrap().is_err()),
                "close" => {
                    stream.close().await.unwrap();
                    stream.close().await.unwrap();
                }
                _ => {}
            }
            drop(stream);
            flush_subscribers().unwrap();
            assert_eq!(finalized.load(Ordering::SeqCst), 1);
            assert_eq!(observed.load(Ordering::SeqCst), 1);
            assert_eq!(published.load(Ordering::SeqCst), 1);
        }
    }
}

#[tokio::test]
async fn borrowed_collection_preserves_chunk_identity_and_owned_collection_isolation() {
    let _lock = TEST_MUTEX.lock().unwrap();
    for borrowed in [false, true] {
        reset_global();
        let source = Arc::new(Mutex::new(Some(json!({"text": "original chunk"}))));
        let collected_pointer = Arc::new(AtomicUsize::new(0));
        let close_calls = Arc::new(AtomicUsize::new(0));
        let finalizer_calls = Arc::new(AtomicUsize::new(0));
        let owned_pointer = Arc::clone(&collected_pointer);
        let borrowed_pointer = Arc::clone(&collected_pointer);
        let source_close_calls = Arc::clone(&close_calls);
        let finalized = Arc::clone(&finalizer_calls);
        let collector: Option<LlmBorrowedCollectorFn> = borrowed.then(|| {
            Box::new(move |chunk: &Json| {
                borrowed_pointer.store(
                    chunk["text"].as_str().unwrap().as_ptr() as usize,
                    Ordering::SeqCst,
                );
                Ok(())
            }) as LlmBorrowedCollectorFn
        });
        let mut stream = llm_stream_call_execute(
            LlmStreamCallExecuteParams::builder()
                .name("collector-ownership")
                .request(LlmRequest {
                    headers: Default::default(),
                    content: json!({}),
                })
                .func(Arc::new(move |_| {
                    let chunk = source.lock().unwrap().take().unwrap();
                    let close_calls = Arc::clone(&source_close_calls);
                    Box::pin(async move {
                        Ok(LlmJsonStream::from_closeable(CloseTrackingStream {
                            stream: Box::pin(tokio_stream::iter(vec![Ok(chunk)])),
                            close_calls,
                            close_error: None,
                            closed: false,
                        }))
                    })
                }))
                .collector(Box::new(move |mut chunk: Json| {
                    assert!(!borrowed, "the owned fallback must not run when borrowing");
                    owned_pointer.store(
                        chunk["text"].as_str().unwrap().as_ptr() as usize,
                        Ordering::SeqCst,
                    );
                    chunk["text"] = json!("collector-only mutation");
                    Ok(())
                }))
                .borrowed_collector_opt(collector)
                .finalizer(Box::new(move || {
                    finalized.fetch_add(1, Ordering::SeqCst);
                    json!({"text": "final"})
                }))
                .build(),
        )
        .await
        .unwrap();
        let chunk = stream.next().await.unwrap().unwrap();
        assert_eq!(chunk["text"], "original chunk");
        let forwarded_pointer = chunk["text"].as_str().unwrap().as_ptr() as usize;
        assert_ne!(collected_pointer.load(Ordering::SeqCst), 0);
        assert_eq!(
            collected_pointer.load(Ordering::SeqCst) == forwarded_pointer,
            borrowed
        );
        stream.close().await.unwrap();
        stream.close().await.unwrap();
        assert!(stream.next().await.is_none());
        assert_eq!(close_calls.load(Ordering::SeqCst), 1);
        assert_eq!(finalizer_calls.load(Ordering::SeqCst), 1);
        flush_subscribers().unwrap();
    }
}

#[tokio::test]
async fn borrowed_collector_errors_finalize_and_close_once() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let close_calls = Arc::new(AtomicUsize::new(0));
    let source_close_calls = Arc::clone(&close_calls);
    let finalizer_calls = Arc::new(AtomicUsize::new(0));
    let finalized = Arc::clone(&finalizer_calls);
    let mut stream = llm_stream_call_execute(
        LlmStreamCallExecuteParams::builder()
            .name("borrowed-collector-error")
            .request(LlmRequest {
                headers: Default::default(),
                content: json!({}),
            })
            .func(Arc::new(move |_| {
                let close_calls = Arc::clone(&source_close_calls);
                Box::pin(async move {
                    Ok(LlmJsonStream::from_closeable(CloseTrackingStream {
                        stream: Box::pin(tokio_stream::iter(vec![Ok(json!({"text": "chunk"}))])),
                        close_calls,
                        close_error: None,
                        closed: false,
                    }))
                })
            }))
            .collector(Box::new(|_| panic!("owned fallback was invoked")))
            .borrowed_collector(Box::new(|_| {
                Err(FlowError::Internal("borrowed collector failed".into()))
            }))
            .finalizer(Box::new(move || {
                finalized.fetch_add(1, Ordering::SeqCst);
                json!({"partial": true})
            }))
            .build(),
    )
    .await
    .unwrap();
    assert!(
        matches!(stream.next().await, Some(Err(FlowError::Internal(error))) if error == "borrowed collector failed")
    );
    assert!(stream.next().await.is_none());
    stream.close().await.unwrap();
    stream.close().await.unwrap();
    assert_eq!(close_calls.load(Ordering::SeqCst), 1);
    assert_eq!(finalizer_calls.load(Ordering::SeqCst), 1);
    flush_subscribers().unwrap();
}

/// Helper that creates a collector/finalizer pair backed by a shared `Vec<Json>`.
///
/// Returns `(collector, finalizer, collected_chunks)` where `collected_chunks`
/// can be inspected after the stream is consumed.
#[allow(clippy::type_complexity)]
fn make_collector_finalizer() -> (
    Box<dyn FnMut(Json) -> Result<()> + Send>,
    Box<dyn FnOnce() -> Json + Send>,
    Arc<Mutex<Vec<Json>>>,
) {
    let collected = Arc::new(Mutex::new(Vec::<Json>::new()));
    let cc = collected.clone();
    let collector: Box<dyn FnMut(Json) -> Result<()> + Send> = Box::new(move |chunk| {
        cc.lock().unwrap().push(chunk);
        Ok(())
    });
    let fc = collected.clone();
    let finalizer: Box<dyn FnOnce() -> Json + Send> = Box::new(move || {
        let chunks = fc.lock().unwrap();
        Json::Array(chunks.clone())
    });
    (collector, finalizer, collected)
}

#[tokio::test]
async fn test_stream_wrapper_basic_chunks() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let items = vec![Ok(json!({"token": "hello"})), Ok(json!({"token": "world"}))];
    let inner = make_stream(items);
    let handle = make_llm_handle("test_llm");
    let (collector, finalizer, _collected) = make_collector_finalizer();
    let mut wrapper = LlmStreamWrapper::new(inner, handle, collector, finalizer, None, None, None);

    let mut chunks = Vec::new();
    while let Some(item) = wrapper.next().await {
        chunks.push(item.unwrap());
    }

    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0]["token"], "hello");
    assert_eq!(chunks[1]["token"], "world");
}

#[tokio::test]
async fn explicit_close_finalizes_once_and_exhausts_the_managed_stream() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = Arc::clone(&events);
    register_subscriber(
        "explicit_close_finalizes_once",
        Arc::new(move |event: &Event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();

    let close_calls = Arc::new(AtomicUsize::new(0));
    let finalizer_calls = Arc::new(AtomicUsize::new(0));
    let finalizer_count = Arc::clone(&finalizer_calls);
    let inner = LlmJsonStream::from_closeable(CloseTrackingStream {
        stream: Box::pin(tokio_stream::iter(vec![
            Ok(json!({"chunk": "first"})),
            Ok(json!({"chunk": "unread"})),
        ])),
        close_calls: Arc::clone(&close_calls),
        close_error: None,
        closed: false,
    });
    let wrapper = LlmStreamWrapper::new(
        inner,
        make_llm_handle("explicit-close"),
        Box::new(|_| Ok(())),
        Box::new(move || {
            finalizer_count.fetch_add(1, Ordering::SeqCst);
            json!({"partial": true})
        }),
        None,
        None,
        None,
    );
    let mut stream = LlmJsonStream::from_closeable(wrapper);

    assert_eq!(stream.next().await.unwrap().unwrap()["chunk"], "first");
    stream.close().await.unwrap();
    stream.close().await.unwrap();

    assert_eq!(close_calls.load(Ordering::SeqCst), 1);
    assert_eq!(finalizer_calls.load(Ordering::SeqCst), 1);
    assert!(stream.next().await.is_none());

    flush_subscribers().unwrap();
    let end_events = events.lock().unwrap();
    assert_eq!(
        end_events.iter().filter(|event| is_llm_end(event)).count(),
        1
    );
    assert!(deregister_subscriber("explicit_close_finalizes_once").unwrap());
}

#[tokio::test]
async fn explicit_close_caches_cleanup_errors() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let close_calls = Arc::new(AtomicUsize::new(0));
    let inner = LlmJsonStream::from_closeable(CloseTrackingStream {
        stream: Box::pin(tokio_stream::empty()),
        close_calls: Arc::clone(&close_calls),
        close_error: Some(FlowError::NotFound("producer cleanup failed".into())),
        closed: false,
    });
    let wrapper = LlmStreamWrapper::new(
        inner,
        make_llm_handle("explicit-close-error"),
        Box::new(|_| Ok(())),
        Box::new(|| Json::Null),
        None,
        None,
        None,
    );
    let mut stream = LlmJsonStream::from_closeable(wrapper);

    for _ in 0..2 {
        let error = stream.close().await.expect_err("close should fail");
        assert!(error.to_string().contains("producer cleanup failed"));
        assert!(matches!(error, FlowError::NotFound(_)));
    }
    assert_eq!(close_calls.load(Ordering::SeqCst), 1);
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn terminal_error_close_reaches_and_caches_real_producer_cleanup() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let close_calls = Arc::new(AtomicUsize::new(0));
    let inner = LlmJsonStream::from_closeable(CloseTrackingStream {
        stream: Box::pin(tokio_stream::iter(vec![Err(FlowError::Internal(
            "provider stream failed".into(),
        ))])),
        close_calls: Arc::clone(&close_calls),
        close_error: Some(FlowError::NotFound("producer cleanup failed".into())),
        closed: false,
    });
    let wrapper = LlmStreamWrapper::new(
        inner,
        make_llm_handle("terminal-error-close"),
        Box::new(|_| Ok(())),
        Box::new(|| Json::Null),
        None,
        None,
        None,
    );
    let mut stream = LlmJsonStream::from_closeable(wrapper);

    let terminal_error = stream.next().await.unwrap().unwrap_err();
    assert!(
        terminal_error
            .to_string()
            .contains("provider stream failed")
    );
    for _ in 0..2 {
        let close_error = stream
            .close()
            .await
            .expect_err("producer cleanup should fail");
        assert!(matches!(
            close_error,
            FlowError::NotFound(ref message) if message == "producer cleanup failed"
        ));
    }
    assert_eq!(close_calls.load(Ordering::SeqCst), 1);
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn default_stream_close_drops_the_wrapped_stream() {
    let drops = Arc::new(AtomicUsize::new(0));
    let mut stream = LlmJsonStream::new(DropTrackingStream {
        drops: Arc::clone(&drops),
    });

    stream.close().await.unwrap();

    assert_eq!(drops.load(Ordering::SeqCst), 1);
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn test_stream_wrapper_passthrough() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    // Any Json content should pass through unchanged
    let items = vec![Ok(json!("data: partial")), Ok(json!("more data"))];
    let inner = make_stream(items);
    let handle = make_llm_handle("test_llm");
    let (collector, finalizer, _collected) = make_collector_finalizer();
    let mut wrapper = LlmStreamWrapper::new(inner, handle, collector, finalizer, None, None, None);

    let mut chunks = Vec::new();
    while let Some(item) = wrapper.next().await {
        chunks.push(item.unwrap());
    }

    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0], json!("data: partial"));
    assert_eq!(chunks[1], json!("more data"));
}

#[tokio::test]
async fn test_stream_wrapper_empty_stream() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let inner = LlmJsonStream::new(tokio_stream::empty());
    let handle = make_llm_handle("test_llm");
    let (collector, finalizer, _collected) = make_collector_finalizer();
    let mut wrapper = LlmStreamWrapper::new(inner, handle, collector, finalizer, None, None, None);

    let mut count = 0;
    while let Some(_item) = wrapper.next().await {
        count += 1;
    }
    assert_eq!(count, 0);
}

#[tokio::test]
async fn test_stream_wrapper_single_chunk() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let items = vec![Ok(json!("only chunk"))];
    let inner = make_stream(items);
    let handle = make_llm_handle("test_llm");
    let (collector, finalizer, _collected) = make_collector_finalizer();
    let mut wrapper = LlmStreamWrapper::new(inner, handle, collector, finalizer, None, None, None);

    let mut chunks = Vec::new();
    while let Some(item) = wrapper.next().await {
        chunks.push(item.unwrap());
    }

    assert_eq!(chunks.len(), 1);
    assert_eq!(chunks[0], json!("only chunk"));
}

#[tokio::test]
async fn test_stream_wrapper_emits_end_event() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let events = Arc::new(Mutex::new(Vec::new()));
    let ec = events.clone();
    register_subscriber(
        "stream_end_test",
        Arc::new(move |e: &Event| {
            let phase = match e.scope_category() {
                Some(ScopeCategory::Start) => "start",
                Some(ScopeCategory::End) => "end",
                None => e.kind(),
            };
            ec.lock().unwrap().push((phase.to_string(), e.scope_type()));
        }),
    )
    .unwrap();

    let items = vec![Ok(json!({"token": "hi"}))];
    let inner = make_stream(items);

    // Use the real API to create the handle so events are properly tracked
    let request = LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({"messages": []}),
    };
    let handle = llm_call(
        LlmCallParams::builder()
            .name("test_llm")
            .request(&request)
            .attributes(LlmAttributes::STREAMING)
            .build(),
    )
    .unwrap();

    let (collector, finalizer, _collected) = make_collector_finalizer();
    let mut wrapper = LlmStreamWrapper::new(inner, handle, collector, finalizer, None, None, None);

    // Consume the stream
    while let Some(_item) = wrapper.next().await {}

    let captured = captured_snapshot(&events);
    // Should have: START (from llm_call) + END (from stream wrapper exhaustion)
    assert!(captured.len() >= 2);
    assert_eq!(captured[0].0, "start");
    // The last event should be END
    assert_eq!(captured.last().unwrap().0, "end");

    deregister_subscriber("stream_end_test").unwrap();
}

#[tokio::test]
async fn anthropic_stream_finalization_does_not_estimate_cross_model_iteration_cost() {
    let _lock = TEST_MUTEX.lock().unwrap();
    let _pricing_guard = ResetPricingResolverGuard;
    reset_global();
    install_anthropic_fallback_pricing();

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = Arc::clone(&events);
    register_subscriber(
        "anthropic_cross_model_stream_cost",
        Arc::new(move |event: &Event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();

    let response = json!({
        "id": "msg_fallback",
        "type": "message",
        "role": "assistant",
        "model": "claude-fallback",
        "content": [{"type": "text", "text": "Hi"}],
        "stop_reason": "end_turn",
        "usage": {
            "input_tokens": 412,
            "output_tokens": 264,
            "iterations": [
                {"type": "message", "model": "claude-primary", "input_tokens": 535, "output_tokens": 0},
                {"type": "fallback_message", "model": "claude-fallback", "input_tokens": 412, "output_tokens": 264}
            ]
        }
    });
    let request = LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({"messages": []}),
    };
    let handle = llm_call(
        LlmCallParams::builder()
            .name("anthropic")
            .request(&request)
            .attributes(LlmAttributes::STREAMING)
            .build(),
    )
    .unwrap();
    let mut wrapper = LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"type": "message_stop"}))]),
        handle,
        Box::new(|_| Ok(())),
        Box::new(move || response),
        None,
        None,
        Some(Arc::new(AnthropicMessagesCodec)),
    );

    while let Some(item) = wrapper.next().await {
        item.unwrap();
    }

    let events = captured_snapshot(&events);
    let end_event = events
        .iter()
        .find(|event| is_llm_end(event))
        .expect("stream should emit an LLM end event");
    let response = end_event
        .annotated_response()
        .expect("stream end event should contain an annotated response");
    let usage = response
        .usage
        .as_ref()
        .expect("stream annotated response should contain usage");
    assert_eq!(usage.cost.as_ref(), None);

    assert!(deregister_subscriber("anthropic_cross_model_stream_cost").unwrap());
}

#[tokio::test]
async fn test_stream_wrapper_drop_emits_end_event_for_partial_stream() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let events = Arc::new(Mutex::new(Vec::new()));
    let captured = events.clone();
    register_subscriber(
        "stream_drop_end_test",
        Arc::new(move |e: &Event| {
            captured.lock().unwrap().push(e.clone());
        }),
    )
    .unwrap();

    let inner = make_stream(vec![
        Ok(json!({"token": "partial"})),
        Ok(json!({"token": "unread"})),
    ]);
    let request = LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({"messages": []}),
    };
    let handle = llm_call(
        LlmCallParams::builder()
            .name("stream_drop_llm")
            .request(&request)
            .attributes(LlmAttributes::STREAMING)
            .build(),
    )
    .unwrap();

    let (collector, finalizer, _collected) = make_collector_finalizer();
    let mut wrapper = LlmStreamWrapper::new(inner, handle, collector, finalizer, None, None, None);

    assert_eq!(
        wrapper.next().await.unwrap().unwrap(),
        json!({"token": "partial"})
    );
    drop(wrapper);

    let events = captured_snapshot(&events);
    let end_event = events
        .iter()
        .find(|event| is_llm_end(event))
        .expect("expected END event when a partial stream is dropped");
    assert_eq!(end_event.output(), Some(&json!([{"token": "partial"}])));
    assert_eq!(
        end_event.metadata().unwrap()["otel.status_code"],
        json!("ERROR")
    );
    assert!(
        end_event.annotated_response().is_none(),
        "an interrupted stream without optimization evidence must not manufacture a summary"
    );

    deregister_subscriber("stream_drop_end_test").unwrap();
}

#[tokio::test]
async fn chat_stream_validation_reports_provider_errors_before_reading_the_source_again() {
    for (error, tail, description) in [
        (
            json!({"code": 502, "message": "Provider disconnected"}),
            make_stream(vec![]),
            "OpenAI Chat stream reported 502: Provider disconnected",
        ),
        (
            json!({"code": "server_error", "message": "Provider disconnected"}),
            LlmJsonStream::new(tokio_stream::pending()),
            "OpenAI Chat stream reported server_error: Provider disconnected",
        ),
        (
            json!({"type": "server_error", "code": null, "message": "Provider disconnected"}),
            make_stream(vec![Err(FlowError::Internal(
                "later transport error".into(),
            ))]),
            "OpenAI Chat stream reported server_error: Provider disconnected",
        ),
        (
            json!({}),
            LlmJsonStream::new(tokio_stream::pending()),
            "OpenAI Chat stream reported error: stream failed",
        ),
    ] {
        let event = json!({"error": error});
        let close_calls = Arc::new(AtomicUsize::new(0));
        let source = LlmJsonStream::from_closeable(CloseTrackingStream {
            stream: Box::pin(tokio_stream::iter(vec![Ok(event.clone())]).chain(tail)),
            close_calls: close_calls.clone(),
            close_error: None,
            closed: false,
        });
        let mut stream = OpenAIChatStreamingCodec::new().validate_stream(source);
        assert_eq!(stream.next().await.unwrap().unwrap(), event);
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        let Poll::Ready(Some(Err(FlowError::Internal(message)))) =
            Pin::new(&mut stream).poll_next(&mut cx)
        else {
            panic!("expected the provider error without waiting for the source");
        };
        assert_eq!(message, description);
        assert!(stream.next().await.is_none());
        stream.close().await.unwrap();
        assert_eq!(close_calls.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test]
async fn chat_stream_validation_requires_finished_choices_and_preserves_close() {
    let chunk = |index: u64, reason: Option<&str>| json!({"choices": [{"index": index, "delta": {}, "finish_reason": reason}]});
    let audio_start = json!({"choices": [{"index": 0, "delta": {"audio": {
        "id": "audio-test", "data": "AQI=", "transcript": "Hi"
    }}, "finish_reason": null}]});
    for (chunks, complete) in [
        (vec![], false),
        (vec![chunk(0, None)], false),
        (vec![chunk(0, Some(""))], false),
        (
            vec![
                chunk(0, Some("stop")),
                chunk(1, None),
                chunk(0, Some("stop")),
            ],
            false,
        ),
        (
            vec![
                chunk(9, None),
                chunk(0, Some("length")),
                chunk(9, Some("tool_calls")),
            ],
            true,
        ),
        (vec![audio_start.clone()], false),
        (
            vec![
                audio_start.clone(),
                json!({"choices": [{"index": 0, "delta": {
                    "audio": {"expires_at": 1, "id": null, "data": null, "transcript": null},
                    "content": null, "role": null
                }}]}),
            ],
            true,
        ),
        (
            vec![
                audio_start.clone(),
                json!({"choices": [{"index": 0, "delta": {
                    "audio": {"expires_at": 1, "data": "AQI="}
                }}]}),
            ],
            false,
        ),
        (
            vec![
                audio_start,
                json!({"choices": [{"index": 0, "delta": {
                    "audio": {"expires_at": 1}, "content": "still generating"
                }}]}),
            ],
            false,
        ),
        (
            vec![
                json!({"id": "", "choices": [], "prompt_annotations": []}),
                chunk(0, Some("content_filter")),
                json!({"choices": [], "usage": {"prompt_tokens": 10, "completion_tokens": 1}}),
                json!({"service_tier": "default"}),
                json!({"choices": [{"index": 0, "delta": {}, "finish_reason": null,
                    "content_filter_results": {}}]}),
            ],
            true,
        ),
        (
            vec![
                chunk(0, Some("stop")),
                json!({"choices": [{
                    "index": 0, "delta": {"audio": {"expires_at": 1}}
                }]}),
            ],
            true,
        ),
        (
            vec![json!({"choices": [], "usage": {"total_tokens": 11}})],
            false,
        ),
    ] {
        let close_calls = Arc::new(AtomicUsize::new(0));
        let source = LlmJsonStream::from_closeable(CloseTrackingStream {
            stream: Box::pin(tokio_stream::iter(chunks.clone().into_iter().map(Ok))),
            close_calls: Arc::clone(&close_calls),
            close_error: None,
            closed: false,
        });
        // Validate before collecting, as middleware may drain the source ahead of the collector.
        let mut stream = OpenAIChatStreamingCodec::new().validate_stream(source);
        for expected in &chunks {
            assert_eq!(&stream.next().await.unwrap().unwrap(), expected);
        }
        let terminal = stream.next().await;
        if complete {
            assert!(terminal.is_none(), "{chunks:?}: {terminal:?}");
        } else {
            assert!(
                matches!(terminal, Some(Err(FlowError::Internal(message)))
                if message == "OpenAI Chat stream ended before all choices finished"),
                "{chunks:?}"
            );
        }
        assert!(stream.next().await.is_none());
        stream.close().await.unwrap();
        assert_eq!(close_calls.load(Ordering::SeqCst), 1);
    }

    let mut stream = OpenAIChatStreamingCodec::new().validate_stream(make_stream(vec![Err(
        FlowError::Internal("transport failed".into()),
    )]));
    assert!(
        matches!(stream.next().await, Some(Err(FlowError::Internal(message)))
        if message == "transport failed")
    );
    assert!(stream.next().await.is_none());

    let mut stream = OpenAIChatStreamingCodec::new()
        .validate_stream(LlmJsonStream::new(tokio_stream::pending()));
    stream.close().await.unwrap();
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn chat_streams_record_failures_and_preserve_partial_output() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "chat_stream_errors",
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();

    let cases = [
        ("complete", None),
        (
            "provider_error",
            Some("OpenAI Chat stream reported 502: Provider disconnected"),
        ),
        (
            "early_eof",
            Some("OpenAI Chat stream ended before all choices finished"),
        ),
        ("complete", None),
    ];
    for (scenario, expected_error) in cases {
        let failed = scenario == "provider_error";
        let codec = OpenAIChatStreamingCodec::new();
        let chunks = vec![
            json!({"id": "chatcmpl-test", "object": "chat.completion.chunk", "model": "gpt-test",
                "choices": [{"index": 0, "delta": {"role": "assistant", "content": "Partial"}}]}),
            json!({"object": "chat.completion.chunk",
                "error": if failed { json!({"code": 502, "message": "Provider disconnected"}) } else { Json::Null },
                "choices": if scenario == "early_eof" { json!([]) } else {
                    json!([{"index": 0, "delta": {}, "finish_reason": if failed { "error" } else { "stop" }}])
                },
                "usage": {"prompt_tokens": 10, "completion_tokens": 1, "total_tokens": 11}}),
        ];
        let mut stream = LlmStreamWrapper::new(
            codec.validate_stream(make_stream(chunks.clone().into_iter().map(Ok).collect())),
            make_llm_handle("openai.chat"),
            codec.collector(),
            codec.finalizer(),
            None,
            None,
            Some(Arc::new(OpenAIChatCodec)),
        );
        for chunk in chunks {
            assert_eq!(stream.next().await.unwrap().unwrap(), chunk);
        }
        let terminal = stream.next().await;
        assert!(stream.next().await.is_none());
        let captured = captured_snapshot(&events);
        let end = captured.iter().rfind(|event| is_llm_end(event)).unwrap();
        let metadata = end.metadata().unwrap();
        assert_eq!(
            metadata["otel.status_code"],
            if expected_error.is_some() {
                "ERROR"
            } else {
                "OK"
            }
        );
        if let Some(description) = expected_error {
            assert_eq!(
                metadata["otel.status_description"],
                FlowError::Internal(description.into()).to_string()
            );
            assert_eq!(
                terminal.unwrap().unwrap_err().to_string(),
                FlowError::Internal(description.into()).to_string()
            );
        } else {
            assert!(terminal.is_none());
        }
        let response = end.annotated_response().unwrap();
        assert_eq!(response.response_text().as_deref(), Some("Partial"));
        let usage = response.usage.as_ref().unwrap();
        assert_eq!(usage.prompt_tokens, Some(10));
        assert_eq!(usage.completion_tokens, Some(1));
    }
    assert_eq!(
        captured_snapshot(&events)
            .iter()
            .filter(|event| is_llm_end(event))
            .count(),
        cases.len()
    );
    deregister_subscriber("chat_stream_errors").unwrap();
}

#[tokio::test]
async fn gemini_stream_validation_checks_completion_before_collection() {
    let partial =
        json!({"candidates": [{"index": 0, "content": {"parts": [{"text": "Partial"}]}}]});
    let finish = |reason: &str| json!({"candidates": [{"index": 0, "finishReason": reason}]});
    let blocked = json!({"promptFeedback": {"blockReason": "SAFETY"}});
    for (chunks, complete) in [
        (vec![], false),
        (vec![partial.clone()], false),
        (vec![finish("")], false),
        (vec![finish("FINISH_REASON_UNSPECIFIED")], false),
        (vec![partial.clone(), finish("STOP")], true),
        (vec![finish("MAX_TOKENS")], true),
        (vec![finish("SAFETY")], true),
        (vec![finish("future_reason")], true),
        (vec![blocked.clone()], true),
        (vec![blocked, partial], false),
        (
            vec![json!({"promptFeedback": {"blockReason": "BLOCK_REASON_UNSPECIFIED"}})],
            false,
        ),
        (
            vec![json!({"promptFeedback": {"safetyRatings": []}})],
            false,
        ),
        (
            vec![
                finish("STOP"),
                json!({"candidates": [{"index": 0, "safetyRatings": []}]}),
                json!({"usageMetadata": {"totalTokenCount": 11}}),
            ],
            true,
        ),
    ] {
        let close_calls = Arc::new(AtomicUsize::new(0));
        let source = LlmJsonStream::from_closeable(CloseTrackingStream {
            stream: Box::pin(tokio_stream::iter(chunks.clone().into_iter().map(Ok))),
            close_calls: Arc::clone(&close_calls),
            close_error: None,
            closed: false,
        });
        // Middleware can drain the validated source before the collector receives its events.
        let mut stream = GeminiGenerateContentStreamingCodec::new().validate_stream(source);
        for chunk in &chunks {
            assert_eq!(&stream.next().await.unwrap().unwrap(), chunk);
        }
        let terminal = stream.next().await;
        if complete {
            assert!(terminal.is_none(), "{chunks:?}: {terminal:?}");
        } else {
            assert!(
                matches!(terminal, Some(Err(FlowError::Internal(message)))
                if message == "Gemini stream ended before the response finished"),
                "{chunks:?}"
            );
        }
        assert!(stream.next().await.is_none());
        stream.close().await.unwrap();
        assert_eq!(close_calls.load(Ordering::SeqCst), 1);
    }

    for tail in [
        LlmJsonStream::new(tokio_stream::pending()),
        make_stream(vec![Err(FlowError::Internal(
            "later transport error".into(),
        ))]),
    ] {
        let event = json!({"error": {"status": "INTERNAL", "message": "Unavailable"}});
        let source = LlmJsonStream::new(tokio_stream::iter(vec![Ok(event.clone())]).chain(tail));
        let mut stream = GeminiGenerateContentStreamingCodec::new().validate_stream(source);
        assert_eq!(stream.next().await.unwrap().unwrap(), event);
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        assert!(matches!(Pin::new(&mut stream).poll_next(&mut cx),
            Poll::Ready(Some(Err(FlowError::Internal(message))))
            if message == "Gemini stream reported INTERNAL: Unavailable"));
        assert!(stream.next().await.is_none());
    }

    let mut stream =
        GeminiGenerateContentStreamingCodec::new().validate_stream(make_stream(vec![Err(
            FlowError::Internal("transport failed".into()),
        )]));
    assert!(
        matches!(stream.next().await, Some(Err(FlowError::Internal(message)))
        if message == "transport failed")
    );
    assert!(stream.next().await.is_none());

    let mut stream = GeminiGenerateContentStreamingCodec::new()
        .validate_stream(LlmJsonStream::new(tokio_stream::pending()));
    stream.close().await.unwrap();
    assert!(stream.next().await.is_none());

    let mut stream = GeminiGenerateContentStreamingCodec::new()
        .validate_stream(LlmJsonStream::new(tokio_stream::pending()));
    stream.terminalize();
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn gemini_stream_failures_preserve_partial_output_and_cleanup() {
    let _lock = TEST_MUTEX.lock().unwrap();
    for borrowed in [false, true] {
        for (partial, early_eof) in [(false, false), (true, false), (false, true), (true, true)] {
            reset_global();
            let events = Arc::new(Mutex::new(Vec::<Event>::new()));
            let captured = Arc::clone(&events);
            register_subscriber(
                "gemini_stream_errors",
                Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
            )
            .unwrap();

            let codec = Arc::new(GeminiGenerateContentStreamingCodec::new());
            let source_codec = Arc::clone(&codec);
            let partial_chunk = json!({
                "candidates": [{"index": 0, "content": {"parts": [{"text": "Partial"}]}}],
                "usageMetadata": {"promptTokenCount": 10, "candidatesTokenCount": 1}
            });
            let mut chunks = Vec::new();
            if partial {
                chunks.push(Ok(partial_chunk.clone()));
            }
            if !early_eof {
                chunks.push(Ok(json!({"error": {
                    "code": 500, "status": "INTERNAL", "message": "Internal error encountered."
                }})));
            }
            let close_calls = Arc::new(AtomicUsize::new(0));
            let source_close_calls = Arc::clone(&close_calls);
            let mut stream = llm_stream_call_execute(
                LlmStreamCallExecuteParams::builder()
                    .name("gemini.generate_content")
                    .request(LlmRequest {
                        headers: Default::default(),
                        content: json!({}),
                    })
                    .func(Arc::new(move |_| {
                        let chunks = chunks.clone();
                        let close_calls = Arc::clone(&source_close_calls);
                        let codec = Arc::clone(&source_codec);
                        Box::pin(async move {
                            let tail = if early_eof {
                                make_stream(vec![])
                            } else {
                                LlmJsonStream::new(tokio_stream::pending())
                            };
                            Ok(codec.validate_stream(LlmJsonStream::from_closeable(
                                CloseTrackingStream {
                                    // An explicit error must not wait for a stalled source to end.
                                    stream: Box::pin(tokio_stream::iter(chunks).chain(tail)),
                                    close_calls,
                                    close_error: None,
                                    closed: false,
                                },
                            )))
                        })
                    }))
                    .collector(codec.collector())
                    .borrowed_collector_opt(if borrowed {
                        codec.borrowed_collector()
                    } else {
                        None
                    })
                    .finalizer(codec.finalizer())
                    .response_codec(Arc::new(GeminiGenerateContentCodec))
                    .build(),
            )
            .await
            .unwrap();
            if partial {
                assert_eq!(stream.next().await.unwrap().unwrap(), partial_chunk);
            }
            let error = tokio::time::timeout(Duration::from_secs(1), stream.next())
                .await
                .expect("stream failure must not wait for more input")
                .unwrap()
                .expect_err("stream failure must fail the call");
            assert!(matches!(&error, FlowError::Internal(_)));
            assert_eq!(
                error.to_string(),
                FlowError::Internal(if early_eof {
                    "Gemini stream ended before the response finished".into()
                } else {
                    "Gemini stream reported INTERNAL (500): Internal error encountered.".into()
                })
                .to_string()
            );
            assert!(stream.next().await.is_none());
            stream.close().await.unwrap();
            stream.close().await.unwrap();
            assert_eq!(close_calls.load(Ordering::SeqCst), 1);

            let captured = captured_snapshot(&events);
            let ends: Vec<_> = captured.iter().filter(|event| is_llm_end(event)).collect();
            assert_eq!(ends.len(), 1);
            let end = ends[0];
            let metadata = end.metadata().unwrap();
            assert_eq!(metadata["otel.status_code"], "ERROR");
            assert_eq!(metadata["otel.status_description"], error.to_string());
            let response = end.annotated_response().unwrap();
            if partial {
                assert_eq!(response.response_text().as_deref(), Some("Partial"));
                let usage = response.usage.as_ref().unwrap();
                assert_eq!(usage.prompt_tokens, Some(10));
                assert_eq!(usage.completion_tokens, Some(1));
            } else {
                assert!(response.message.is_none());
                assert!(response.usage.is_none());
            }
            deregister_subscriber("gemini_stream_errors").unwrap();
        }
    }
}

/// The built-in collector rejects early EOF and forwards producer cleanup.
#[tokio::test]
async fn responses_stream_validation_checks_completion_and_preserves_close() {
    let completed = json!({"type": "response.completed", "response": {"status": "completed"}});
    let failed = json!({"type": "response.failed", "response": {"status": "failed"}});
    let incomplete = json!({"type": "response.incomplete", "response": {"status": "incomplete"}});
    let created = json!({"type": "response.created", "response": {"status": "in_progress"}});
    for (chunks, expected_error) in [
        (vec![], true),
        (vec![created], true),
        (
            vec![json!({"type": "response.completed", "response": null})],
            true,
        ),
        (vec![completed.clone()], false),
        (vec![incomplete.clone()], false),
        (vec![completed, failed.clone()], false),
        (vec![incomplete, failed], false),
        (
            vec![
                json!({"type": "response.completed", "response": {"status": "completed"}}),
                json!({"type": "error", "code": "server_error", "message": "late error"}),
            ],
            false,
        ),
        (
            vec![
                json!({"type": "future.event"}),
                json!({"type": "response.completed", "response": {"status": "completed"}}),
            ],
            false,
        ),
    ] {
        let codec = OpenAIResponsesStreamingCodec::new();
        let close_calls = Arc::new(AtomicUsize::new(0));
        let source = LlmJsonStream::from_closeable(CloseTrackingStream {
            stream: Box::pin(tokio_stream::iter(chunks.clone().into_iter().map(Ok))),
            close_calls: close_calls.clone(),
            close_error: None,
            closed: false,
        });
        let mut stream = codec.validate_stream(source);
        let mut collector = codec.collector();
        for expected in chunks {
            let chunk = stream.next().await.unwrap().unwrap();
            assert_eq!(chunk, expected);
            collector(chunk).unwrap();
        }
        if expected_error {
            let error = stream.next().await.unwrap().unwrap_err();
            assert_eq!(
                error.to_string(),
                FlowError::Internal("stream ended before its final response event".into())
                    .to_string()
            );
        }
        assert!(stream.next().await.is_none());
        // The finalizer resets state. Further polls must still stay at EOF.
        let _ = codec.finalizer()();
        assert!(stream.next().await.is_none());
        assert!(stream.next().await.is_none());
        stream.close().await.unwrap();
        assert_eq!(close_calls.load(Ordering::SeqCst), 1);
    }

    let codec = OpenAIResponsesStreamingCodec::new();
    let error = FlowError::Internal("upstream read failed".into());
    let close_calls = Arc::new(AtomicUsize::new(0));
    let source = LlmJsonStream::from_closeable(CloseTrackingStream {
        stream: Box::pin(tokio_stream::iter(vec![Err(error.clone())])),
        close_calls: close_calls.clone(),
        close_error: Some(error.clone()),
        closed: false,
    });
    let mut stream = codec.validate_stream(source);
    assert_eq!(
        stream.next().await.unwrap().unwrap_err().to_string(),
        error.to_string()
    );
    assert!(stream.next().await.is_none());
    assert_eq!(
        stream.close().await.unwrap_err().to_string(),
        error.to_string()
    );
    assert_eq!(close_calls.load(Ordering::SeqCst), 1);

    // Closing a pending stream must not wait for an event or report an early EOF.
    let close_calls = Arc::new(AtomicUsize::new(0));
    let source = LlmJsonStream::from_closeable(CloseTrackingStream {
        stream: Box::pin(tokio_stream::pending()),
        close_calls: close_calls.clone(),
        close_error: None,
        closed: false,
    });
    let mut stream = OpenAIResponsesStreamingCodec::new().validate_stream(source);
    stream.close().await.unwrap();
    assert!(stream.next().await.is_none());
    assert_eq!(close_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn responses_stream_validation_reports_failure_before_reading_the_source_again() {
    let failed = json!({"type": "response.failed", "response": {
        "status": "failed", "error": {"code": "server_error", "message": "Generation failed"}
    }});
    let description = "OpenAI Responses stream reported server_error: Generation failed";
    for (failed, tail, description) in [
        (failed.clone(), make_stream(vec![]), description),
        (
            failed.clone(),
            LlmJsonStream::new(tokio_stream::pending()),
            description,
        ),
        (
            failed,
            make_stream(vec![Err(FlowError::Internal(
                "later transport error".into(),
            ))]),
            description,
        ),
        (
            json!({"type": "response.failed", "response": {"status": "failed"}}),
            LlmJsonStream::new(tokio_stream::pending()),
            "OpenAI Responses stream reported error: response failed",
        ),
        (
            json!({"type": "error", "code": "server_error", "message": "Generation failed", "param": null, "sequence_number": 3}),
            make_stream(vec![]),
            description,
        ),
        (
            json!({"type": "error", "code": "server_error", "message": "Generation failed"}),
            LlmJsonStream::new(tokio_stream::pending()),
            description,
        ),
        (
            json!({"type": "error", "code": "server_error", "message": "Generation failed"}),
            make_stream(vec![Err(FlowError::Internal(
                "later transport error".into(),
            ))]),
            description,
        ),
        (
            json!({"type": "error", "code": null, "message": "Generation failed"}),
            LlmJsonStream::new(tokio_stream::pending()),
            "OpenAI Responses stream reported error: Generation failed",
        ),
    ] {
        let close_calls = Arc::new(AtomicUsize::new(0));
        let source = LlmJsonStream::from_closeable(CloseTrackingStream {
            stream: Box::pin(tokio_stream::iter(vec![Ok(failed.clone())]).chain(tail)),
            close_calls: close_calls.clone(),
            close_error: None,
            closed: false,
        });
        let mut stream = OpenAIResponsesStreamingCodec::new().validate_stream(source);
        // Failure detection must not depend on a collector having run.
        assert_eq!(stream.next().await.unwrap().unwrap(), failed);
        let mut cx = Context::from_waker(futures::task::noop_waker_ref());
        let Poll::Ready(Some(Err(FlowError::Internal(message)))) =
            Pin::new(&mut stream).poll_next(&mut cx)
        else {
            panic!("expected the provider failure without another source read");
        };
        assert_eq!(message, description);
        assert!(stream.next().await.is_none());
        stream.close().await.unwrap();
        assert_eq!(close_calls.load(Ordering::SeqCst), 1);
    }
}

/// Sessions keep final usage and distinguish provider failures from successful completion.
#[tokio::test]
async fn responses_sessions_keep_usage_and_flag_eof_without_terminal_events() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "responses_session_completion",
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();

    for scenario in [
        "missing_terminal",
        "late_snapshot",
        "terminal_without_usage",
        "provider_failure",
        "provider_error_event",
    ] {
        let session = push_scope(
            PushScopeParams::builder()
                .name(scenario)
                .scope_type(ScopeType::Agent)
                .build(),
        )
        .unwrap();
        for call in 0..3 {
            let affected = call == 1;
            let codec = OpenAIResponsesStreamingCodec::new();
            let mut chunks = vec![
                json!({
                    "type": "response.created",
                    "response": {"id": "resp_session", "model": "gpt-test", "status": "in_progress", "usage": null}
                }),
                json!({
                    "type": "response.output_item.done", "output_index": 0,
                    "item": {"type": "message", "content": [{"type": "output_text", "text": "retained output"}]}
                }),
            ];
            if affected && scenario == "provider_error_event" {
                chunks.push(json!({
                    "type": "response.in_progress",
                    "response": {"id": "resp_session", "model": "gpt-test", "status": "in_progress",
                        "usage": {"input_tokens": 25208, "output_tokens": 356}}
                }));
                chunks.push(json!({"type": "error", "code": "server_error", "message": "Generation failed"}));
            } else if !(affected && scenario == "missing_terminal") {
                let usage = if affected && scenario == "terminal_without_usage" {
                    Json::Null
                } else {
                    json!({"input_tokens": 25208, "output_tokens": 356})
                };
                let failed = affected && scenario == "provider_failure";
                chunks.push(json!({
                    "type": if failed { "response.failed" } else { "response.completed" },
                    "response": {
                        "id": "resp_session", "model": "gpt-test",
                        "status": if failed { "failed" } else { "completed" },
                        "error": if failed { json!({"code": "server_error", "message": "Generation failed"}) } else { Json::Null },
                        "usage": usage
                    }
                }));
            }
            if affected && scenario == "late_snapshot" {
                chunks.push(json!({
                    "type": "response.in_progress",
                    "response": {"id": "resp_session", "status": "in_progress", "usage": null}
                }));
            }
            let request = LlmRequest {
                headers: serde_json::Map::new(),
                content: json!({"input": "test"}),
            };
            let handle = llm_call(
                LlmCallParams::builder()
                    .name("openai.responses")
                    .parent(&session)
                    .request(&request)
                    .attributes(LlmAttributes::STREAMING)
                    .build(),
            )
            .unwrap();
            let expected_chunks = chunks.clone();
            let mut wrapper = LlmStreamWrapper::new(
                codec.validate_stream(make_stream(chunks.into_iter().map(Ok).collect())),
                handle,
                codec.collector(),
                codec.finalizer(),
                None,
                Some(json!({"call_index": call})),
                Some(Arc::new(OpenAIResponsesCodec)),
            );
            for expected in expected_chunks {
                assert_eq!(wrapper.next().await.unwrap().unwrap(), expected);
            }
            if affected
                && matches!(
                    scenario,
                    "missing_terminal" | "provider_failure" | "provider_error_event"
                )
            {
                assert!(wrapper.next().await.unwrap().is_err());
            }
            assert!(wrapper.next().await.is_none());
        }
        pop_scope(PopScopeParams::builder().handle_uuid(&session.uuid).build()).unwrap();

        let captured = captured_snapshot(&events);
        let mut ends: Vec<_> = captured
            .iter()
            .filter(|event| is_llm_end(event) && event.parent_uuid() == Some(session.uuid))
            .collect();
        assert_eq!(ends.len(), 3);
        ends.sort_by_key(|event| event.metadata().unwrap()["call_index"].as_u64().unwrap());
        for (call, end) in ends.iter().enumerate() {
            let missing_terminal = call == 1 && scenario == "missing_terminal";
            let provider_failure =
                call == 1 && matches!(scenario, "provider_failure" | "provider_error_event");
            let metadata = end.metadata().unwrap();
            assert_eq!(
                metadata["otel.status_code"],
                if missing_terminal || provider_failure {
                    "ERROR"
                } else {
                    "OK"
                }
            );
            if missing_terminal {
                assert_eq!(
                    metadata["otel.status_description"],
                    FlowError::Internal("stream ended before its final response event".into())
                        .to_string()
                );
            }
            if provider_failure {
                assert_eq!(
                    metadata["otel.status_description"],
                    FlowError::Internal(
                        "OpenAI Responses stream reported server_error: Generation failed".into()
                    )
                    .to_string()
                );
            }
            let response = end.annotated_response().unwrap();
            assert_eq!(response.response_text().as_deref(), Some("retained output"));
            if call == 1 && matches!(scenario, "missing_terminal" | "terminal_without_usage") {
                assert!(
                    response.usage.is_none(),
                    "missing usage must not become zero"
                );
            } else {
                let usage = response.usage.as_ref().unwrap();
                assert_eq!(usage.prompt_tokens, Some(25208));
                assert_eq!(usage.completion_tokens, Some(356));
            }
        }
    }
    deregister_subscriber("responses_session_completion").unwrap();
}

/// A stream execution intercept can drain the validated source to EOF before the collector sees
/// any event. A forwarded terminal event must still end the call as OK with its snapshot, and a
/// source without one must still end as ERROR.
#[tokio::test]
async fn responses_validation_survives_intercepts_that_drain_before_replaying() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "responses_draining_intercept",
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();
    register_llm_stream_execution_intercept(
        "drain-then-replay",
        1,
        Arc::new(|_name, request, _context, next| {
            Box::pin(async move {
                let mut source = next(request).await?;
                let mut drained = Vec::new();
                while let Some(item) = source.next().await {
                    drained.push(item);
                }
                Ok(LlmJsonStream::new(tokio_stream::iter(drained)))
            })
        }),
    )
    .unwrap();

    let created = json!({
        "type": "response.created",
        "response": {"id": "resp_drained", "model": "gpt-test", "status": "in_progress"}
    });
    let completed = json!({
        "type": "response.completed",
        "response": {
            "id": "resp_drained",
            "model": "gpt-test",
            "status": "completed",
            "output": [{"type": "message", "content": [{"type": "output_text", "text": "done"}]}],
            "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}
        }
    });
    for (chunks, complete) in [
        (vec![created.clone(), completed.clone()], true),
        (vec![created.clone()], false),
    ] {
        let codec = Arc::new(OpenAIResponsesStreamingCodec::new());
        let source = Arc::new(Mutex::new(Some(chunks.clone())));
        let validating_codec = Arc::clone(&codec);
        let mut stream =
            llm_stream_call_execute(
                LlmStreamCallExecuteParams::builder()
                    .name("openai.responses")
                    .request(LlmRequest {
                        headers: Default::default(),
                        content: json!({"input": "drain"}),
                    })
                    .func(Arc::new(move |_| {
                        let chunks = source.lock().unwrap().take().unwrap();
                        let codec = Arc::clone(&validating_codec);
                        Box::pin(async move {
                            Ok(codec
                                .validate_stream(make_stream(chunks.into_iter().map(Ok).collect())))
                        })
                    }))
                    .collector(codec.collector())
                    .borrowed_collector_opt(codec.borrowed_collector())
                    .finalizer(codec.finalizer())
                    .attributes(LlmAttributes::STREAMING)
                    .build(),
            )
            .await
            .unwrap();
        for expected in &chunks {
            assert_eq!(&stream.next().await.unwrap().unwrap(), expected);
        }
        if !complete {
            assert!(stream.next().await.unwrap().is_err());
        }
        assert!(stream.next().await.is_none());
        drop(stream);

        let captured = captured_snapshot(&events);
        let ends: Vec<_> = captured.iter().filter(|event| is_llm_end(event)).collect();
        assert_eq!(ends.len(), 1, "exactly one END event per call");
        let metadata = ends[0].metadata().unwrap();
        let output = ends[0].output().unwrap();
        if complete {
            assert_eq!(metadata["otel.status_code"], "OK");
            assert!(metadata.get("otel.status_description").is_none());
            assert_eq!(output, &completed["response"]);
        } else {
            assert_eq!(metadata["otel.status_code"], "ERROR");
            assert_eq!(
                metadata["otel.status_description"],
                FlowError::Internal("stream ended before its final response event".into())
                    .to_string()
            );
            assert_eq!(output["status"], "in_progress");
        }
        events.lock().unwrap().clear();
    }

    assert!(deregister_llm_stream_execution_intercept("drain-then-replay").unwrap());
    deregister_subscriber("responses_draining_intercept").unwrap();
}

/// A custom collector sets its own completion rules even for response-prefixed chunks.
#[tokio::test]
async fn responses_response_codec_does_not_require_sse_events_for_custom_collectors() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "responses_custom_collector",
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();

    // A response codec decodes the final response. It does not define the format of each chunk.
    for chunks in [
        vec![],
        vec![Ok(json!({"text": "custom chunk"}))],
        vec![Ok(
            json!({"type": "response.created", "response": {"status": "in_progress"}}),
        )],
    ] {
        let mut wrapper = LlmStreamWrapper::new(
            make_stream(chunks),
            make_llm_handle("custom-responses-stream"),
            Box::new(|_| Ok(())),
            Box::new(
                || json!({"status": "completed", "output": [], "usage": {"input_tokens": 10, "output_tokens": 2}}),
            ),
            None,
            None,
            Some(Arc::new(OpenAIResponsesCodec)),
        );
        while let Some(chunk) = wrapper.next().await {
            chunk.unwrap();
        }
    }
    let captured = captured_snapshot(&events);
    let ends: Vec<_> = captured.iter().filter(|event| is_llm_end(event)).collect();
    assert_eq!(ends.len(), 3);
    for end in ends {
        assert_eq!(end.metadata().unwrap()["otel.status_code"], "OK");
        assert_eq!(
            end.annotated_response()
                .unwrap()
                .usage
                .as_ref()
                .unwrap()
                .prompt_tokens,
            Some(10)
        );
    }
    deregister_subscriber("responses_custom_collector").unwrap();
}

#[tokio::test]
async fn dropped_stream_after_terminal_response_emits_success() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let events = Arc::new(Mutex::new(Vec::new()));
    let captured = events.clone();
    register_subscriber(
        "stream_terminal_drop_status_test",
        Arc::new(move |event: &Event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();

    let terminal_event = json!({
        "type": "response.completed",
        "response": {
            "id": "resp_complete",
            "model": "gpt-5",
            "status": "completed",
            "output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": "done"}]
            }],
            "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}
        }
    });
    let streaming_codec = OpenAIResponsesStreamingCodec::new();
    let collector = streaming_codec.collector();
    let finalizer = streaming_codec.finalizer();
    let request = LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({"input": "finish"}),
    };
    let handle = llm_call(
        LlmCallParams::builder()
            .name("openai.responses")
            .request(&request)
            .attributes(LlmAttributes::STREAMING)
            .build(),
    )
    .unwrap();
    let mut wrapper = LlmStreamWrapper::new(
        make_stream(vec![Ok(terminal_event.clone())]),
        handle,
        collector,
        finalizer,
        None,
        None,
        Some(Arc::new(OpenAIResponsesCodec)),
    );

    assert_eq!(wrapper.next().await.unwrap().unwrap(), terminal_event);
    drop(wrapper);

    let events = captured_snapshot(&events);
    let end_event = events
        .iter()
        .find(|event| is_llm_end(event))
        .expect("expected END event after the terminal response was dropped");
    let metadata = end_event.metadata().unwrap();
    assert_eq!(metadata["otel.status_code"], json!("OK"));
    assert!(metadata.get("otel.status_description").is_none());

    deregister_subscriber("stream_terminal_drop_status_test").unwrap();
}

#[tokio::test]
async fn cancelled_stream_emits_an_unset_end_event() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = capture_events("stream_cancel_status_test");

    let (collector, finalizer, _collected) = make_collector_finalizer();
    let mut wrapper = LlmStreamWrapper::new(
        make_stream(vec![
            Ok(json!({"token": "partial"})),
            Ok(json!({"token": "unread"})),
        ]),
        make_llm_handle("stream_cancel_llm"),
        collector,
        finalizer,
        None,
        None,
        None,
    );
    assert_eq!(
        wrapper.next().await.unwrap().unwrap(),
        json!({"token": "partial"})
    );
    let mut stream = LlmJsonStream::from_closeable(wrapper);
    stream.cancel();
    drop(stream);

    let events = captured_snapshot(&events);
    assert_eq!(events.iter().filter(|event| is_llm_end(event)).count(), 1);
    let metadata = end_event(&events).metadata().unwrap();
    assert_eq!(metadata["otel.status_code"], json!("UNSET"));
    assert_eq!(metadata["llm.stream.close_reason"], json!("cancelled"));
    assert!(metadata.get("otel.status_description").is_none());
    assert!(metadata.get("exception.type").is_none());
    assert!(deregister_subscriber("stream_cancel_status_test").unwrap());
}

#[tokio::test]
async fn cancelled_stream_after_terminal_response_emits_success() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = capture_events("stream_cancel_terminal_status_test");

    let terminal_event = json!({
        "type": "response.completed",
        "response": {
            "id": "resp_cancel_complete",
            "model": "gpt-5",
            "status": "completed",
            "output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": "done"}]
            }],
            "usage": {"input_tokens": 10, "output_tokens": 2, "total_tokens": 12}
        }
    });
    let streaming_codec = OpenAIResponsesStreamingCodec::new();
    let mut wrapper = LlmStreamWrapper::new(
        make_stream(vec![Ok(terminal_event.clone())]),
        make_llm_handle("openai.responses"),
        streaming_codec.collector(),
        streaming_codec.finalizer(),
        None,
        None,
        Some(Arc::new(OpenAIResponsesCodec)),
    );
    assert_eq!(wrapper.next().await.unwrap().unwrap(), terminal_event);
    let mut stream = LlmJsonStream::from_closeable(wrapper);
    stream.cancel();
    drop(stream);

    let events = captured_snapshot(&events);
    assert_eq!(events.iter().filter(|event| is_llm_end(event)).count(), 1);
    let metadata = end_event(&events).metadata().unwrap();
    assert_eq!(metadata["otel.status_code"], json!("OK"));
    assert!(metadata.get("llm.stream.close_reason").is_none());
    assert!(metadata.get("otel.status_description").is_none());
    assert!(deregister_subscriber("stream_cancel_terminal_status_test").unwrap());
}

#[tokio::test]
async fn stream_termination_modes_close_accounting_without_losing_evidence() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "stream_termination_accounting",
        Arc::new(move |event: &Event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();

    let (clean_handle, clean_recorder) = make_optimized_llm_handle("stream-clean", "test.clean");
    let (collector, finalizer, _) = make_collector_finalizer();
    let mut clean = LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"chunk": "clean"}))]),
        clean_handle,
        collector,
        finalizer,
        None,
        None,
        None,
    );
    while let Some(item) = clean.next().await {
        item.unwrap();
    }
    flush_subscribers().unwrap();
    assert!(!clean_recorder.record(LlmOptimizationContribution::new("late", "test")));

    let (before_error_handle, before_error_recorder) =
        make_optimized_llm_handle("stream-error-before", "test.error_before");
    let (collector, finalizer, _) = make_collector_finalizer();
    let mut error_before = LlmStreamWrapper::new(
        make_stream(vec![Err(FlowError::Internal("before first".into()))]),
        before_error_handle,
        collector,
        finalizer,
        None,
        None,
        None,
    );
    assert!(error_before.next().await.unwrap().is_err());
    flush_subscribers().unwrap();
    assert!(!before_error_recorder.record(LlmOptimizationContribution::new("late", "test")));

    let (after_error_handle, after_error_recorder) =
        make_optimized_llm_handle("stream-error-after", "test.error_after");
    let (collector, finalizer, _) = make_collector_finalizer();
    let mut error_after = LlmStreamWrapper::new(
        make_stream(vec![
            Ok(json!({"chunk": "committed"})),
            Err(FlowError::Internal("after first".into())),
        ]),
        after_error_handle,
        collector,
        finalizer,
        None,
        None,
        None,
    );
    assert!(error_after.next().await.unwrap().is_ok());
    assert!(error_after.next().await.unwrap().is_err());
    flush_subscribers().unwrap();
    assert!(!after_error_recorder.record(LlmOptimizationContribution::new("late", "test")));

    let (drop_before_handle, drop_before_recorder) =
        make_optimized_llm_handle("stream-drop-before", "test.drop_before");
    let (collector, finalizer, _) = make_collector_finalizer();
    let drop_before = LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"chunk": "unread"}))]),
        drop_before_handle,
        collector,
        finalizer,
        None,
        None,
        None,
    );
    drop(drop_before);
    flush_subscribers().unwrap();
    assert!(!drop_before_recorder.record(LlmOptimizationContribution::new("late", "test")));

    let (drop_after_handle, drop_after_recorder) =
        make_optimized_llm_handle("stream-drop-after", "test.route_commit");
    let drop_after_uuid = drop_after_handle.uuid;
    let (collector, finalizer, _) = make_collector_finalizer();
    let mut drop_after = LlmStreamWrapper::new(
        make_stream(vec![
            Ok(json!({"chunk": "route committed"})),
            Ok(json!({"chunk": "unread"})),
        ]),
        drop_after_handle,
        collector,
        finalizer,
        None,
        None,
        None,
    );
    assert!(drop_after.next().await.unwrap().is_ok());
    drop(drop_after);
    flush_subscribers().unwrap();
    assert!(!drop_after_recorder.record(LlmOptimizationContribution::new("late", "test")));

    flush_subscribers().unwrap();
    let events = captured_snapshot(&events);
    let summary_for = |name: &str| {
        events
            .iter()
            .find(|event| event.name() == name && is_llm_end(event))
            .and_then(Event::annotated_response)
            .and_then(|response| response.optimization_summary.as_ref())
            .unwrap_or_else(|| panic!("missing optimization summary for {name}"))
    };
    assert!(
        !summary_for("stream-clean")
            .limitations
            .iter()
            .any(|item| item == "stream_interrupted")
    );
    for name in [
        "stream-error-before",
        "stream-error-after",
        "stream-drop-before",
        "stream-drop-after",
    ] {
        assert!(
            summary_for(name)
                .limitations
                .iter()
                .any(|item| item == "stream_interrupted"),
            "{name} should be marked interrupted"
        );
    }
    assert_eq!(
        summary_for("stream-drop-after").contributions[0].producer,
        "test.route_commit"
    );
    let committed_mark = events
        .iter()
        .find(|event| {
            event.name() == "nemo_relay.llm.optimization"
                && event.parent_uuid() == Some(drop_after_uuid)
        })
        .expect("route-commit contribution mark should survive an interrupted stream");
    assert_eq!(
        committed_mark.data().unwrap()["producer"],
        "test.route_commit"
    );

    deregister_subscriber("stream_termination_accounting").unwrap();
}

#[tokio::test]
async fn test_stream_wrapper_error_propagation() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let items: Vec<Result<Json>> = vec![
        Ok(json!("good chunk")),
        Err(FlowError::Internal("stream error".into())),
    ];
    let inner = make_stream(items);
    let handle = make_llm_handle("test_llm");
    let (collector, finalizer, _collected) = make_collector_finalizer();
    let mut wrapper = LlmStreamWrapper::new(inner, handle, collector, finalizer, None, None, None);

    let first = wrapper.next().await.unwrap();
    assert!(first.is_ok());
    assert_eq!(first.unwrap(), json!("good chunk"));

    let second = wrapper.next().await.unwrap();
    assert!(second.is_err());
}

#[tokio::test]
async fn test_stream_wrapper_json_chunks() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let items = vec![Ok(json!({"token": "hello"})), Ok(json!({"token": "world"}))];
    let inner = make_stream(items);
    let handle = make_llm_handle("test_llm");
    let (collector, finalizer, _collected) = make_collector_finalizer();
    let mut wrapper = LlmStreamWrapper::new(inner, handle, collector, finalizer, None, None, None);

    let mut chunks = Vec::new();
    while let Some(item) = wrapper.next().await {
        chunks.push(item.unwrap());
    }

    assert_eq!(chunks.len(), 2);
    assert_eq!(chunks[0]["token"], "hello");
    assert_eq!(chunks[1]["token"], "world");
}

#[tokio::test]
async fn test_stream_wrapper_collector_receives_all_chunks() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let items = vec![
        Ok(json!("chunk1")),
        Ok(json!("chunk2")),
        Ok(json!("chunk3")),
    ];
    let inner = make_stream(items);
    let handle = make_llm_handle("test_llm");
    let (collector, finalizer, collected) = make_collector_finalizer();
    let mut wrapper = LlmStreamWrapper::new(inner, handle, collector, finalizer, None, None, None);

    // Consume the stream
    while let Some(_item) = wrapper.next().await {}

    let chunks = collected.lock().unwrap();
    assert_eq!(chunks.len(), 3);
    assert_eq!(chunks[0], json!("chunk1"));
    assert_eq!(chunks[1], json!("chunk2"));
    assert_eq!(chunks[2], json!("chunk3"));
}

#[tokio::test]
async fn test_stream_wrapper_finalizer_called_on_exhaustion() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let finalizer_called = Arc::new(Mutex::new(false));
    let fc = finalizer_called.clone();

    let items = vec![Ok(json!("chunk"))];
    let inner = make_stream(items);
    let handle = make_llm_handle("test_llm");
    let collector: Box<dyn FnMut(Json) -> Result<()> + Send> = Box::new(|_| Ok(()));
    let finalizer: Box<dyn FnOnce() -> Json + Send> = Box::new(move || {
        *fc.lock().unwrap() = true;
        json!({"finalized": true})
    });
    let mut wrapper = LlmStreamWrapper::new(inner, handle, collector, finalizer, None, None, None);

    // Finalizer should not be called yet
    assert!(!*finalizer_called.lock().unwrap());

    // Consume the stream
    while let Some(_item) = wrapper.next().await {}

    // Finalizer should have been called exactly once
    assert!(*finalizer_called.lock().unwrap());
}

#[tokio::test]
async fn test_stream_wrapper_error_skips_collector_and_finalizes_immediately() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let collector_calls = Arc::new(Mutex::new(0u32));
    let cc = collector_calls.clone();
    let finalizer_called = Arc::new(Mutex::new(false));
    let fc = finalizer_called.clone();

    let items: Vec<Result<Json>> = vec![Err(FlowError::Internal("error".into()))];
    let inner = make_stream(items);
    let handle = make_llm_handle("test_llm");
    let collector: Box<dyn FnMut(Json) -> Result<()> + Send> = Box::new(move |_| {
        *cc.lock().unwrap() += 1;
        Ok(())
    });
    let finalizer: Box<dyn FnOnce() -> Json + Send> = Box::new(move || {
        *fc.lock().unwrap() = true;
        Json::Null
    });
    let mut wrapper = LlmStreamWrapper::new(inner, handle, collector, finalizer, None, None, None);

    // Consume the error
    let result = wrapper.next().await.unwrap();
    assert!(result.is_err());

    // Collector should not have been called for the error
    assert_eq!(*collector_calls.lock().unwrap(), 0);

    // Finalizer is called on the first error poll; callers do not need to poll again.
    assert!(*finalizer_called.lock().unwrap());

    // Stream is terminated after the error.
    assert!(wrapper.next().await.is_none());
}

#[tokio::test]
async fn test_stream_wrapper_error_emits_end_event_on_first_error_poll() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let events = Arc::new(Mutex::new(Vec::new()));
    let captured = events.clone();
    register_subscriber(
        "stream_error_end_test",
        Arc::new(move |e: &Event| {
            captured.lock().unwrap().push(e.clone());
        }),
    )
    .unwrap();

    let items: Vec<Result<Json>> = vec![Err(FlowError::Internal("error".into()))];
    let inner = make_stream(items);
    let request = LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({"messages": []}),
    };
    let handle = llm_call(
        LlmCallParams::builder()
            .name("stream_error_llm")
            .request(&request)
            .attributes(LlmAttributes::STREAMING)
            .build(),
    )
    .unwrap();

    let collector: Box<dyn FnMut(Json) -> Result<()> + Send> = Box::new(|_| Ok(()));
    let finalizer: Box<dyn FnOnce() -> Json + Send> = Box::new(|| json!({"partial": true}));
    let mut wrapper = LlmStreamWrapper::new(inner, handle, collector, finalizer, None, None, None);

    let result = wrapper.next().await.unwrap();
    assert!(result.is_err());

    let events = captured_snapshot(&events);
    let end_event = events
        .iter()
        .find(|event| is_llm_end(event))
        .expect("expected END event on first error poll");
    assert_eq!(end_event.output(), Some(&json!({"partial": true})));

    deregister_subscriber("stream_error_end_test").unwrap();
}

#[tokio::test]
async fn test_stream_wrapper_end_event_contains_intercepted_response() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let events = Arc::new(Mutex::new(Vec::new()));
    let ec = events.clone();
    register_subscriber(
        "end_event_test",
        Arc::new(move |e: &Event| {
            ec.lock().unwrap().push(e.clone());
        }),
    )
    .unwrap();

    let items = vec![Ok(json!({"token": "a"})), Ok(json!({"token": "b"}))];
    let inner = make_stream(items);

    let request = LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({"messages": []}),
    };
    let handle = llm_call(
        LlmCallParams::builder()
            .name("test_llm")
            .request(&request)
            .attributes(LlmAttributes::STREAMING)
            .build(),
    )
    .unwrap();

    let (collector, finalizer, _collected) = make_collector_finalizer();
    let mut wrapper = LlmStreamWrapper::new(inner, handle, collector, finalizer, None, None, None);

    // Consume the stream
    while let Some(_item) = wrapper.next().await {}

    // The END event output should contain the finalizer's aggregated response
    let captured = captured_snapshot(&events);
    let end_event = captured.iter().find(|e| is_llm_end(e)).unwrap();
    let output = end_event.output().unwrap();
    // The default finalizer collects chunks into an array
    assert!(output.is_array());
    let arr = output.as_array().unwrap();
    assert_eq!(arr.len(), 2);
    assert_eq!(arr[0]["token"], "a");
    assert_eq!(arr[1]["token"], "b");

    deregister_subscriber("end_event_test").unwrap();
}

#[tokio::test]
async fn test_stream_wrapper_collector_error_terminates_stream() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let collector_calls = Arc::new(Mutex::new(0u32));
    let cc = collector_calls.clone();

    let items = vec![
        Ok(json!("chunk1")),
        Ok(json!("chunk2")),
        Ok(json!("chunk3")),
    ];
    let inner = make_stream(items);
    let handle = make_llm_handle("test_llm");

    // Collector that fails on the second chunk
    let collector: Box<dyn FnMut(Json) -> Result<()> + Send> = Box::new(move |_chunk| {
        let mut count = cc.lock().unwrap();
        *count += 1;
        if *count >= 2 {
            Err(FlowError::Internal("collector error".into()))
        } else {
            Ok(())
        }
    });
    let finalizer: Box<dyn FnOnce() -> Json + Send> = Box::new(|| Json::Null);
    let mut wrapper = LlmStreamWrapper::new(inner, handle, collector, finalizer, None, None, None);

    // First chunk should succeed
    let first = wrapper.next().await;
    assert!(first.is_some());
    assert!(first.unwrap().is_ok());

    // Second chunk: collector returns Err, stream should yield the error
    let second = wrapper.next().await;
    assert!(second.is_some());
    let second_result = second.unwrap();
    assert!(second_result.is_err());
    match second_result {
        Err(FlowError::Internal(msg)) => {
            assert_eq!(msg, "collector error");
        }
        other => panic!("expected Internal error, got {other:?}"),
    }

    // Stream should be terminated (ended = true), yielding None
    let third = wrapper.next().await;
    assert!(third.is_none());

    // Collector was called exactly twice (once for chunk1, once for chunk2)
    assert_eq!(*collector_calls.lock().unwrap(), 2);
}

#[tokio::test]
async fn failed_finalizer_skips_the_data_fallback() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = Arc::clone(&events);
    register_subscriber(
        "failed_finalizer_no_fallback",
        Arc::new(move |event: &Event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();
    let handle_with_data = |name: &str| {
        LlmHandle::builder()
            .name(name.to_string())
            .attributes(LlmAttributes::STREAMING)
            .data(json!({"fallback": "not a response"}))
            .build()
    };

    let mut failed = LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"token": "only"}))]),
        handle_with_data("finalizer-failed"),
        Box::new(|_| Ok(())),
        LlmFinalizer::Fallible(Box::new(|| {
            Err(FlowError::Internal("finalizer failed".into()))
        })),
        None,
        None,
        None,
    );
    while failed.next().await.is_some() {}

    let mut null_aggregate = LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"token": "only"}))]),
        handle_with_data("finalizer-null"),
        Box::new(|_| Ok(())),
        Box::new(|| Json::Null),
        None,
        None,
        None,
    );
    while null_aggregate.next().await.is_some() {}

    let events = captured_snapshot(&events);
    let end_data = |name: &str| {
        events
            .iter()
            .find(|event| event.name() == name && is_llm_end(event))
            .expect("END event")
            .data()
            .cloned()
    };
    assert!(end_data("finalizer-failed").is_none_or(|data| data.is_null()));
    assert_eq!(
        end_data("finalizer-null"),
        Some(json!({"fallback": "not a response"}))
    );
    assert!(deregister_subscriber("failed_finalizer_no_fallback").unwrap());
}

#[tokio::test]
async fn failed_finalizer_skips_response_sanitizers() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = Arc::clone(&events);
    register_subscriber(
        "failed_finalizer_no_sanitizers",
        Arc::new(move |event: &Event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();
    register_llm_sanitize_response_guardrail(
        "failed_finalizer_no_sanitizers",
        1,
        Arc::new(|_response, _context| Box::pin(async { Ok(Some(json!({"sanitized": true}))) })),
    )
    .unwrap();

    let mut wrapper = LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"token": "only"}))]),
        make_llm_handle("finalizer-failed-sanitized"),
        Box::new(|_| Ok(())),
        LlmFinalizer::Fallible(Box::new(|| {
            Err(FlowError::Internal("finalizer failed".into()))
        })),
        None,
        None,
        None,
    );
    while wrapper.next().await.is_some() {}

    let events = captured_snapshot(&events);
    let end = events
        .iter()
        .find(|event| event.name() == "finalizer-failed-sanitized" && is_llm_end(event))
        .expect("END event");
    assert!(end.data().is_none_or(Json::is_null));
    assert!(deregister_llm_sanitize_response_guardrail("failed_finalizer_no_sanitizers").unwrap());
    assert!(deregister_subscriber("failed_finalizer_no_sanitizers").unwrap());
}

fn capture_events(name: &'static str) -> Arc<Mutex<Vec<Event>>> {
    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = Arc::clone(&events);
    register_subscriber(
        name,
        Arc::new(move |event: &Event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();
    events
}

fn end_event(events: &[Event]) -> &Event {
    events
        .iter()
        .find(|event| is_llm_end(event))
        .expect("stream emitted an LLM END event")
}

#[tokio::test]
async fn async_collector_is_awaited_before_its_chunk_is_yielded() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let (release, gate) = tokio::sync::oneshot::channel::<()>();
    let gate = Arc::new(Mutex::new(Some(gate)));
    let collected = Arc::new(Mutex::new(Vec::<Json>::new()));
    let seen = Arc::clone(&collected);
    let collector = LlmCollector::new_async(move |chunk: Json| {
        let gate = gate.lock().unwrap().take();
        let seen = Arc::clone(&seen);
        async move {
            if let Some(gate) = gate {
                let _ = gate.await;
            }
            seen.lock().unwrap().push(chunk);
            Ok(())
        }
    });
    let mut wrapper = LlmStreamWrapper::new(
        make_stream(vec![
            Ok(json!({"token": "first"})),
            Ok(json!({"token": "second"})),
        ]),
        make_llm_handle("async-collector-order"),
        collector,
        Box::new(|| Json::Null),
        None,
        None,
        None,
    );

    let blocked = tokio::time::timeout(tokio::time::Duration::from_millis(100), wrapper.next());
    assert!(
        blocked.await.is_err(),
        "a chunk must wait for its collector"
    );
    assert!(collected.lock().unwrap().is_empty());

    release.send(()).unwrap();
    assert_eq!(wrapper.next().await.unwrap().unwrap()["token"], "first");
    assert_eq!(collected.lock().unwrap().len(), 1);
    assert_eq!(wrapper.next().await.unwrap().unwrap()["token"], "second");
    assert!(wrapper.next().await.is_none());
    assert_eq!(collected.lock().unwrap().len(), 2);
}

#[tokio::test]
async fn async_collector_error_ends_the_stream_with_that_error() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = capture_events("async_collector_error");

    let collector = LlmCollector::new_async(|_chunk: Json| async {
        Err(FlowError::Internal("async collector failed".into()))
    });
    let mut wrapper = LlmStreamWrapper::new(
        make_stream(vec![
            Ok(json!({"token": "first"})),
            Ok(json!({"token": "unread"})),
        ]),
        make_llm_handle("async-collector-error"),
        collector,
        Box::new(|| json!({"partial": true})),
        None,
        None,
        None,
    );

    let error = wrapper.next().await.unwrap().unwrap_err();
    assert!(error.to_string().contains("async collector failed"));
    assert!(wrapper.next().await.is_none());

    let events = captured_snapshot(&events);
    let end = end_event(&events);
    assert_eq!(end.metadata().unwrap()["otel.status_code"], json!("ERROR"));
    assert_eq!(end.data().unwrap()["partial"], json!(true));
    assert!(deregister_subscriber("async_collector_error").unwrap());
}

#[tokio::test]
async fn async_finalizer_settles_before_the_stream_ends() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = capture_events("async_finalizer_end");

    let finalized = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&finalized);
    let finalizer = LlmFinalizer::new_async(move || async move {
        tokio::task::yield_now().await;
        count.fetch_add(1, Ordering::SeqCst);
        Ok(json!({"aggregate": "done"}))
    });
    let mut wrapper = LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"token": "only"}))]),
        make_llm_handle("async-finalizer-end"),
        Box::new(|_| Ok(())),
        finalizer,
        None,
        None,
        None,
    );

    assert_eq!(wrapper.next().await.unwrap().unwrap()["token"], "only");
    assert!(wrapper.next().await.is_none());
    assert_eq!(finalized.load(Ordering::SeqCst), 1);

    let events = captured_snapshot(&events);
    let end = end_event(&events);
    assert_eq!(end.data().unwrap()["aggregate"], json!("done"));
    assert_eq!(end.metadata().unwrap()["otel.status_code"], json!("OK"));
    assert!(deregister_subscriber("async_finalizer_end").unwrap());
}

#[tokio::test]
async fn close_waits_for_an_async_finalizer() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let finalized = Arc::new(AtomicUsize::new(0));
    let count = Arc::clone(&finalized);
    let finalizer = LlmFinalizer::new_async(move || async move {
        tokio::task::yield_now().await;
        count.fetch_add(1, Ordering::SeqCst);
        Ok(json!({"partial": true}))
    });
    let wrapper = LlmStreamWrapper::new(
        make_stream(vec![
            Ok(json!({"token": "first"})),
            Ok(json!({"token": "unread"})),
        ]),
        make_llm_handle("async-finalizer-close"),
        Box::new(|_| Ok(())),
        finalizer,
        None,
        None,
        None,
    );
    let mut stream = LlmJsonStream::from_closeable(wrapper);

    assert_eq!(stream.next().await.unwrap().unwrap()["token"], "first");
    stream.close().await.unwrap();
    assert_eq!(finalized.load(Ordering::SeqCst), 1);
    stream.close().await.unwrap();
    assert_eq!(finalized.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn dropped_stream_with_an_async_finalizer_still_emits_end() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = capture_events("async_finalizer_drop");

    let finalizer = LlmFinalizer::new_async(|| async {
        tokio::task::yield_now().await;
        Ok(json!({"dropped": true}))
    });
    let wrapper = LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"token": "unread"}))]),
        make_llm_handle("async-finalizer-drop"),
        Box::new(|_| Ok(())),
        finalizer,
        None,
        None,
        None,
    );
    drop(wrapper);

    let events = captured_snapshot(&events);
    assert_eq!(end_event(&events).data().unwrap()["dropped"], json!(true));
    assert!(deregister_subscriber("async_finalizer_drop").unwrap());
}

#[test]
fn stream_end_completes_on_a_constrained_polling_stack() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = capture_events("constrained_stack_end");
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .thread_stack_size(256 * 1024)
        .build()
        .unwrap();

    let polling = runtime.spawn(async {
        let mut wrapper = LlmStreamWrapper::new(
            make_stream(vec![Ok(json!({"token": "only"}))]),
            make_llm_handle("constrained-stack-end"),
            Box::new(|_| Ok(())),
            Box::new(|| json!({"ended": true})),
            None,
            None,
            None,
        );
        while wrapper.next().await.is_some() {}
    });
    runtime.block_on(polling).unwrap();

    let events = captured_snapshot(&events);
    assert_eq!(end_event(&events).data().unwrap()["ended"], json!(true));
    assert!(deregister_subscriber("constrained_stack_end").unwrap());
}

#[tokio::test]
async fn finalizer_that_flushes_subscribers_completes() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = capture_events("finalizer_flush");

    let mut wrapper = LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"token": "only"}))]),
        make_llm_handle("finalizer-flush"),
        Box::new(|_| Ok(())),
        Box::new(|| {
            flush_subscribers().unwrap();
            json!({"flushed": true})
        }),
        None,
        None,
        None,
    );

    let drained = tokio::time::timeout(tokio::time::Duration::from_secs(5), async {
        while wrapper.next().await.is_some() {}
    });
    assert!(
        drained.await.is_ok(),
        "stream end hung on a flush inside the finalizer"
    );

    let events = captured_snapshot(&events);
    assert_eq!(end_event(&events).data().unwrap()["flushed"], json!(true));
    assert!(deregister_subscriber("finalizer_flush").unwrap());
}

#[tokio::test]
async fn async_finalizer_that_flushes_subscribers_completes() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = capture_events("async_finalizer_flush");

    let finalizer = LlmFinalizer::new_async(|| async {
        tokio::task::yield_now().await;
        flush_subscribers()?;
        Ok(json!({"flushed": true}))
    });
    let mut wrapper = LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"token": "only"}))]),
        make_llm_handle("async-finalizer-flush"),
        Box::new(|_| Ok(())),
        finalizer,
        None,
        None,
        None,
    );

    let drained = tokio::time::timeout(tokio::time::Duration::from_secs(5), async {
        while wrapper.next().await.is_some() {}
    });
    assert!(
        drained.await.is_ok(),
        "stream end hung on a flush inside the async finalizer"
    );

    let events = captured_snapshot(&events);
    assert_eq!(end_event(&events).data().unwrap()["flushed"], json!(true));
    assert!(deregister_subscriber("async_finalizer_flush").unwrap());
}

#[tokio::test]
async fn close_reports_an_undelivered_async_collector_error_once() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = capture_events("async_collector_close");

    let (release, gate) = tokio::sync::oneshot::channel::<()>();
    let gate = Arc::new(Mutex::new(Some(gate)));
    let collector = LlmCollector::new_async(move |_chunk: Json| {
        let gate = gate.lock().unwrap().take();
        async move {
            if let Some(gate) = gate {
                let _ = gate.await;
            }
            Err(FlowError::Internal("late collector failure".into()))
        }
    });
    let wrapper = LlmStreamWrapper::new(
        make_stream(vec![
            Ok(json!({"token": "first"})),
            Ok(json!({"token": "unread"})),
        ]),
        make_llm_handle("async-collector-close"),
        collector,
        Box::new(|| Json::Null),
        None,
        None,
        None,
    );
    let mut stream = LlmJsonStream::from_closeable(wrapper);

    let blocked = tokio::time::timeout(tokio::time::Duration::from_millis(50), stream.next());
    assert!(blocked.await.is_err(), "the chunk waits for its collector");
    release.send(()).unwrap();

    let error = stream.close().await.unwrap_err();
    assert!(error.to_string().contains("late collector failure"));
    let again = stream.close().await.unwrap_err();
    assert!(again.to_string().contains("late collector failure"));
    assert!(stream.next().await.is_none());

    let events = captured_snapshot(&events);
    assert_eq!(
        end_event(&events).metadata().unwrap()["otel.status_code"],
        json!("ERROR")
    );
    assert!(deregister_subscriber("async_collector_close").unwrap());
}

#[tokio::test]
async fn close_reports_a_stream_error_that_polling_has_not_delivered() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let finalizer = LlmFinalizer::new_async(|| async {
        tokio::time::sleep(tokio::time::Duration::from_millis(50)).await;
        Ok(Json::Null)
    });
    let wrapper = LlmStreamWrapper::new(
        make_stream(vec![
            Ok(json!({"token": "first"})),
            Err(FlowError::Internal("producer failed".into())),
        ]),
        make_llm_handle("parked-producer-error"),
        Box::new(|_| Ok(())),
        finalizer,
        None,
        None,
        None,
    );
    let mut stream = LlmJsonStream::from_closeable(wrapper);

    assert_eq!(stream.next().await.unwrap().unwrap()["token"], "first");
    // The error is observed here but held until the finalizer settles.
    let parked = tokio::time::timeout(tokio::time::Duration::from_millis(10), stream.next());
    assert!(parked.await.is_err());

    let error = stream.close().await.unwrap_err();
    assert!(error.to_string().contains("producer failed"));
    assert!(stream.close().await.is_err());
    assert!(stream.next().await.is_none());
}

#[tokio::test]
async fn failed_finalizer_marks_the_end_event_as_an_error() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = capture_events("failed_finalizer_status");

    let mut wrapper = LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"token": "only"}))]),
        make_llm_handle("finalizer-failed-status"),
        Box::new(|_| Ok(())),
        LlmFinalizer::Fallible(Box::new(|| {
            Err(FlowError::Internal("finalizer failed".into()))
        })),
        None,
        None,
        None,
    );
    while wrapper.next().await.is_some() {}

    let events = captured_snapshot(&events);
    let end = end_event(&events);
    let metadata = end.metadata().unwrap();
    assert_eq!(metadata["otel.status_code"], json!("ERROR"));
    assert_eq!(
        metadata["otel.status_description"],
        json!("internal error: finalizer failed")
    );
    assert_eq!(metadata["error.type"], json!("internal_error"));
    assert!(end.data().is_none_or(Json::is_null));
    assert!(deregister_subscriber("failed_finalizer_status").unwrap());
}

#[tokio::test]
async fn failed_finalizer_on_explicit_close_records_exception_metadata() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = capture_events("closed_finalizer_failure");

    let mut wrapper = LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"token": "first"}))]),
        make_llm_handle("closed-finalizer-failure"),
        Box::new(|_| Ok(())),
        LlmFinalizer::Fallible(Box::new(|| {
            Err(FlowError::CallbackException {
                message: "finalizer failed".into(),
                exception_type: "ValueError".into(),
                source: None,
            })
        })),
        None,
        None,
        None,
    );
    assert_eq!(
        wrapper.next().await.unwrap().unwrap(),
        json!({"token": "first"})
    );
    let error = Pin::new(&mut wrapper).close().await.unwrap_err();
    assert!(matches!(
        error,
        FlowError::CallbackException { ref exception_type, .. } if exception_type == "ValueError"
    ));

    let events = captured_snapshot(&events);
    assert_eq!(events.iter().filter(|event| is_llm_end(event)).count(), 1);
    let end = end_event(&events);
    let metadata = end.metadata().unwrap();
    assert_eq!(metadata["otel.status_code"], json!("ERROR"));
    assert_eq!(metadata["exception.type"], json!("ValueError"));
    assert_eq!(metadata["error.type"], json!("application_error"));
    assert_eq!(
        metadata["otel.status_description"],
        json!("finalizer failed")
    );

    assert!(end.data().is_none_or(Json::is_null));
    assert!(deregister_subscriber("closed_finalizer_failure").unwrap());
}

#[tokio::test]
async fn failed_finalizer_is_returned_by_close_after_the_stream_ends() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let mut stream = llm_stream_call_execute(
        LlmStreamCallExecuteParams::builder()
            .name("finalizer-failed-close")
            .request(LlmRequest {
                headers: Default::default(),
                content: json!({}),
            })
            .func(Arc::new(|_| {
                Box::pin(async {
                    Ok(make_stream(vec![
                        Ok(json!({"delta": "Ticket "})),
                        Ok(json!({"delta": "is open"})),
                    ]))
                })
            }))
            .collector(Box::new(|_| Ok(())))
            .finalizer(LlmFinalizer::Fallible(Box::new(|| {
                Err(FlowError::Internal("finalizer failed".into()))
            })))
            .attributes(LlmAttributes::STREAMING)
            .build(),
    )
    .await
    .unwrap();

    assert_eq!(stream.next().await.unwrap().unwrap()["delta"], "Ticket ");
    assert_eq!(stream.next().await.unwrap().unwrap()["delta"], "is open");
    assert!(stream.next().await.is_none());
    let error = stream.close().await.unwrap_err();
    assert_eq!(error.to_string(), "internal error: finalizer failed");
    let repeated = stream.close().await.unwrap_err();
    assert_eq!(repeated.to_string(), "internal error: finalizer failed");
}

#[tokio::test]
async fn failed_finalizer_is_returned_by_close_after_a_dropped_close() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let release = Arc::new(tokio::sync::Notify::new());
    let gate = Arc::clone(&release);
    let finalizer = LlmFinalizer::new_async(move || async move {
        gate.notified().await;
        Err(FlowError::Internal("async finalizer failed".into()))
    });
    let mut stream = LlmJsonStream::from_closeable(LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"token": "first"}))]),
        make_llm_handle("dropped-close-finalizer-failed"),
        Box::new(|_| Ok(())),
        finalizer,
        None,
        None,
        None,
    ));

    {
        let mut close = std::pin::pin!(stream.close());
        assert!(futures_util::poll!(close.as_mut()).is_pending());
    }
    release.notify_one();

    let error = stream.close().await.unwrap_err();
    assert_eq!(error.to_string(), "internal error: async finalizer failed");
}

#[tokio::test]
async fn intercepted_streams_keep_cleanup_and_finalizer_failures_apart() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let outcomes = Arc::new(Mutex::new(Vec::<LlmStreamCloseOutcome>::new()));
    for (name, priority) in [("split-close-outer", 1), ("split-close-inner", 2)] {
        let outcomes = Arc::clone(&outcomes);
        register_llm_stream_execution_intercept(
            name,
            priority,
            Arc::new(move |_name, request, _context, next| {
                let outcomes = Arc::clone(&outcomes);
                Box::pin(async move {
                    let mut source = next(request).await?;
                    let outcome = source.close_outcome().await;
                    outcomes.lock().unwrap().push(outcome);
                    Ok(LlmJsonStream::from_closeable(SplitCloseStream))
                })
            }),
        )
        .unwrap();
    }

    let mut stream = llm_stream_call_execute(
        LlmStreamCallExecuteParams::builder()
            .name("split-close")
            .request(LlmRequest {
                headers: Default::default(),
                content: json!({}),
            })
            .func(Arc::new(|_| {
                Box::pin(async { Ok(LlmJsonStream::from_closeable(SplitCloseStream)) })
            }))
            .collector(Box::new(|_| Ok(())))
            .finalizer(Box::new(|| Json::Null))
            .attributes(LlmAttributes::STREAMING)
            .build(),
    )
    .await
    .unwrap();
    let returned = stream.close_outcome().await;

    let mut outcomes = outcomes.lock().unwrap().clone();
    assert_eq!(outcomes.len(), 2);
    outcomes.push(returned);
    for outcome in outcomes {
        assert_eq!(
            outcome.cleanup.unwrap_err().to_string(),
            "internal error: cleanup failed"
        );
        assert_eq!(
            outcome.finalizer.unwrap_err().to_string(),
            "internal error: finalizer failed"
        );
    }
    assert!(deregister_llm_stream_execution_intercept("split-close-outer").unwrap());
    assert!(deregister_llm_stream_execution_intercept("split-close-inner").unwrap());
}

#[tokio::test]
async fn producer_close_failures_are_returned_when_the_finalizer_also_fails() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let mut wrapper = LlmStreamWrapper::new(
        LlmJsonStream::from_closeable(SplitCloseStream),
        make_llm_handle("producer-and-finalizer-failed"),
        Box::new(|_| Ok(())),
        LlmFinalizer::Fallible(Box::new(|| {
            Err(FlowError::Internal("outer finalizer failed".into()))
        })),
        None,
        None,
        None,
    );

    let outcome = Pin::new(&mut wrapper).close_outcome().await;
    assert_eq!(
        outcome.cleanup.unwrap_err().to_string(),
        "internal error: cleanup failed"
    );
    assert_eq!(
        outcome.finalizer.unwrap_err().to_string(),
        "internal error: finalizer failed"
    );
}

#[tokio::test]
async fn producer_finalizer_failure_is_not_returned_as_a_cleanup_failure() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let mut wrapper = LlmStreamWrapper::new(
        LlmJsonStream::from_closeable(FinalizerFailedStream),
        make_llm_handle("producer-finalizer-failed"),
        Box::new(|_| Ok(())),
        LlmFinalizer::Sync(Box::new(|| Json::Null)),
        None,
        None,
        None,
    );

    let outcome = Pin::new(&mut wrapper).close_outcome().await;
    assert!(outcome.cleanup.is_ok());
    assert_eq!(
        outcome.finalizer.unwrap_err().to_string(),
        "internal error: finalizer failed"
    );
}

#[tokio::test]
async fn cleanup_failure_is_returned_before_a_finalizer_failure() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let mut wrapper = LlmStreamWrapper::new(
        LlmJsonStream::from_closeable(CloseTrackingStream {
            stream: Box::pin(tokio_stream::iter(vec![Ok(json!({"token": "first"}))])),
            close_calls: Arc::new(AtomicUsize::new(0)),
            close_error: Some(FlowError::Internal("cleanup failed".into())),
            closed: false,
        }),
        make_llm_handle("cleanup-and-finalizer-failed"),
        Box::new(|_| Ok(())),
        LlmFinalizer::Fallible(Box::new(|| {
            Err(FlowError::Internal("finalizer failed".into()))
        })),
        None,
        None,
        None,
    );

    let outcome = Pin::new(&mut wrapper).close_outcome().await;
    assert_eq!(
        outcome.cleanup.as_ref().unwrap_err().to_string(),
        "internal error: cleanup failed"
    );
    assert_eq!(
        outcome.finalizer.as_ref().unwrap_err().to_string(),
        "internal error: finalizer failed"
    );
    assert_eq!(
        outcome.into_result().unwrap_err().to_string(),
        "internal error: cleanup failed"
    );
}

#[tokio::test]
async fn failed_finalizer_on_drop_preserves_the_dropped_stream_error() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = capture_events("dropped_finalizer_failure");

    let wrapper = LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"token": "first"}))]),
        make_llm_handle("dropped-finalizer-failure"),
        Box::new(|_| Ok(())),
        LlmFinalizer::Fallible(Box::new(|| {
            Err(FlowError::Internal(
                "stream released before the finalizer ran".into(),
            ))
        })),
        None,
        None,
        None,
    );
    drop(wrapper);

    let events = captured_snapshot(&events);
    assert_eq!(events.iter().filter(|event| is_llm_end(event)).count(), 1);
    let end = end_event(&events);
    let metadata = end.metadata().unwrap();
    assert_eq!(metadata["otel.status_code"], json!("ERROR"));
    assert_eq!(
        metadata["otel.status_description"],
        json!("stream dropped before clean completion")
    );
    assert!(metadata.get("exception.type").is_none());
    assert!(end.data().is_none_or(Json::is_null));
    assert!(deregister_subscriber("dropped_finalizer_failure").unwrap());
}

#[tokio::test]
async fn failed_async_finalizer_marks_the_end_event_as_an_error() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = capture_events("failed_async_finalizer_status");

    let finalizer = LlmFinalizer::new_async(|| async {
        tokio::task::yield_now().await;
        Err(FlowError::Internal("async finalizer failed".into()))
    });
    let mut wrapper = LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"token": "only"}))]),
        make_llm_handle("async-finalizer-failed-status"),
        Box::new(|_| Ok(())),
        finalizer,
        None,
        None,
        None,
    );
    assert_eq!(wrapper.next().await.unwrap().unwrap()["token"], "only");
    assert!(wrapper.next().await.is_none());
    let outcome = Pin::new(&mut wrapper).close_outcome().await;
    assert!(outcome.cleanup.is_ok());
    assert_eq!(
        outcome.finalizer.unwrap_err().to_string(),
        "internal error: async finalizer failed"
    );

    let events = captured_snapshot(&events);
    let end = end_event(&events);
    let metadata = end.metadata().unwrap();
    assert_eq!(metadata["otel.status_code"], json!("ERROR"));
    assert!(
        metadata["otel.status_description"]
            .as_str()
            .is_some_and(|description| description.contains("async finalizer failed"))
    );
    assert!(end.data().is_none_or(Json::is_null));
    assert!(deregister_subscriber("failed_async_finalizer_status").unwrap());
}

#[tokio::test]
async fn failed_finalizer_keeps_the_stream_error_on_a_failed_stream() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = capture_events("failed_finalizer_failed_stream");

    let mut wrapper = LlmStreamWrapper::new(
        make_stream(vec![
            Ok(json!({"token": "first"})),
            Err(FlowError::Internal("producer failed".into())),
        ]),
        make_llm_handle("finalizer-failed-after-stream-error"),
        Box::new(|_| Ok(())),
        LlmFinalizer::Fallible(Box::new(|| {
            Err(FlowError::Internal("finalizer failed".into()))
        })),
        None,
        None,
        None,
    );
    assert_eq!(wrapper.next().await.unwrap().unwrap()["token"], "first");
    assert!(wrapper.next().await.unwrap().is_err());
    assert!(wrapper.next().await.is_none());
    let error = Pin::new(&mut wrapper).close().await.unwrap_err();
    assert_eq!(error.to_string(), "internal error: finalizer failed");

    let events = captured_snapshot(&events);
    let metadata = end_event(&events).metadata().unwrap();
    assert_eq!(metadata["otel.status_code"], json!("ERROR"));
    let description = metadata["otel.status_description"].as_str().unwrap();
    assert!(description.contains("producer failed"));
    assert!(!description.contains("finalizer failed"));
    assert!(deregister_subscriber("failed_finalizer_failed_stream").unwrap());
}

#[tokio::test]
async fn async_finalizer_does_not_hold_unrelated_event_delivery() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let (fast_ended, fast_end_seen) = tokio::sync::oneshot::channel::<()>();
    let fast_ended = Mutex::new(Some(fast_ended));
    register_subscriber(
        "async_finalizer_unrelated_delivery",
        Arc::new(move |event: &Event| {
            if is_llm_end(event)
                && event.name() == "fast-stream"
                && let Some(fast_ended) = fast_ended.lock().unwrap().take()
            {
                let _ = fast_ended.send(());
            }
        }),
    )
    .unwrap();

    let (release, gate) = tokio::sync::oneshot::channel::<()>();
    let slow = LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"token": "slow"}))]),
        make_llm_handle("slow-stream"),
        Box::new(|_| Ok(())),
        LlmFinalizer::new_async(move || async move {
            let _ = gate.await;
            Ok(json!({"slow": true}))
        }),
        None,
        None,
        None,
    );
    drop(slow);
    let fast = LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"token": "fast"}))]),
        make_llm_handle("fast-stream"),
        Box::new(|_| Ok(())),
        Box::new(|| json!({"fast": true})),
        None,
        None,
        None,
    );
    drop(fast);

    let delivered = tokio::time::timeout(tokio::time::Duration::from_secs(5), fast_end_seen).await;
    assert!(
        delivered.is_ok(),
        "the fast stream's END waited on the slow stream's parked finalizer"
    );

    release.send(()).unwrap();
    flush_subscribers().unwrap();
    assert!(deregister_subscriber("async_finalizer_unrelated_delivery").unwrap());
}

#[tokio::test]
async fn flush_inside_async_finalizer_waits_for_earlier_publications_only() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = capture_events("async_finalizer_real_flush");

    let seen_by_finalizer = Arc::new(Mutex::new(Vec::<Event>::new()));
    let observed = Arc::clone(&events);
    let recorded = Arc::clone(&seen_by_finalizer);
    let finalizer = LlmFinalizer::new_async(move || async move {
        flush_subscribers()?;
        *recorded.lock().unwrap() = observed.lock().unwrap().clone();
        Ok(json!({"flushed": true}))
    });
    let mut wrapper = LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"token": "only"}))]),
        make_llm_handle("async-finalizer-real-flush"),
        Box::new(|_| Ok(())),
        finalizer,
        None,
        None,
        None,
    );
    while wrapper.next().await.is_some() {}

    let seen = seen_by_finalizer.lock().unwrap().clone();
    assert!(
        seen.iter().any(|event| event.name() == "llm.chunk"),
        "the flush returned before the chunk mark was delivered"
    );
    assert!(
        !seen.iter().any(is_llm_end),
        "the flush waited on this stream's own END event"
    );

    let events = captured_snapshot(&events);
    assert_eq!(end_event(&events).data().unwrap()["flushed"], json!(true));
    assert!(deregister_subscriber("async_finalizer_real_flush").unwrap());
}

#[tokio::test]
async fn flush_inside_an_async_finalizer_lets_a_queued_end_publication_finish() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = capture_events("async_finalizer_flush_executor");

    // This END publication parks in a response sanitizer while its barrier holds the dispatcher.
    let (release_sanitizer, sanitizer_gate) = tokio::sync::oneshot::channel::<()>();
    let sanitizer_gate = Arc::new(Mutex::new(Some(sanitizer_gate)));
    register_llm_sanitize_response_guardrail(
        "async_finalizer_flush_executor",
        1,
        Arc::new(move |response, _context| {
            let gate = sanitizer_gate.lock().unwrap().take();
            Box::pin(async move {
                if let Some(gate) = gate {
                    let _ = gate.await;
                }
                Ok(Some(response))
            })
        }),
    )
    .unwrap();
    drop(LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"token": "parked"}))]),
        make_llm_handle("parked-sanitizer-stream"),
        Box::new(|_| Ok(())),
        Box::new(|| json!({"parked": true})),
        None,
        None,
        None,
    ));

    // Release the sanitizer only once the flush behind that barrier is queued.
    let (flushed_tx, flushed_rx) = mpsc::channel::<()>();
    let finalizer = LlmFinalizer::new_async(move || async move {
        let (started_tx, started_rx) = mpsc::channel::<()>();
        std::thread::spawn(move || {
            let _ = started_rx.recv();
            let _ = release_sanitizer.send(());
        });
        flush_subscribers_with_started_signal(started_tx)?;
        let _ = flushed_tx.send(());
        Ok(json!({"flushed": true}))
    });
    drop(LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"token": "flushing"}))]),
        make_llm_handle("flushing-finalizer-stream"),
        Box::new(|_| Ok(())),
        finalizer,
        None,
        None,
        None,
    ));

    flushed_rx
        .recv_timeout(Duration::from_secs(5))
        .expect("the flush inside the async finalizer stalled the parked END publication");

    let events = captured_snapshot(&events);
    for name in ["parked-sanitizer-stream", "flushing-finalizer-stream"] {
        assert!(
            events
                .iter()
                .any(|event| is_llm_end(event) && event.name() == name),
            "{name} END event was not delivered"
        );
    }
    assert!(deregister_llm_sanitize_response_guardrail("async_finalizer_flush_executor").unwrap());
    assert!(deregister_subscriber("async_finalizer_flush_executor").unwrap());
}

#[tokio::test]
async fn concurrent_async_finalizers_that_flush_do_not_wait_on_each_other() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = capture_events("async_finalizers_mutual_flush");

    let rendezvous = Arc::new(tokio::sync::Barrier::new(2));
    let (flushed_tx, flushed_rx) = mpsc::channel::<&'static str>();
    for name in ["first-flushing-finalizer", "second-flushing-finalizer"] {
        let rendezvous = Arc::clone(&rendezvous);
        let flushed_tx = flushed_tx.clone();
        drop(LlmStreamWrapper::new(
            make_stream(vec![Ok(json!({"token": name}))]),
            make_llm_handle(name),
            Box::new(|_| Ok(())),
            LlmFinalizer::new_async(move || async move {
                // Both finalizers hold a pending END permit while they flush.
                rendezvous.wait().await;
                flush_subscribers()?;
                let _ = flushed_tx.send(name);
                Ok(json!({"flushed": name}))
            }),
            None,
            None,
            None,
        ));
    }

    for _ in 0..2 {
        flushed_rx
            .recv_timeout(Duration::from_secs(5))
            .expect("a flush inside one async finalizer waited on the other finalizer's END");
    }

    let events = captured_snapshot(&events);
    assert_eq!(events.iter().filter(|event| is_llm_end(event)).count(), 2);
    assert!(deregister_subscriber("async_finalizers_mutual_flush").unwrap());
}

#[tokio::test]
async fn events_emitted_after_an_async_stream_ends_follow_its_end_event() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = capture_events("async_finalizer_end_ordering");

    let finalizer = LlmFinalizer::new_async(|| async {
        tokio::task::yield_now().await;
        Ok(json!({"ordered": true}))
    });
    let mut wrapper = LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"token": "only"}))]),
        make_llm_handle("async-finalizer-ordering"),
        Box::new(|_| Ok(())),
        finalizer,
        None,
        None,
        None,
    );
    while wrapper.next().await.is_some() {}

    let scope = push_scope(
        PushScopeParams::builder()
            .name("after-stream")
            .scope_type(ScopeType::Agent)
            .build(),
    )
    .unwrap();
    pop_scope(PopScopeParams::builder().handle_uuid(&scope.uuid).build()).unwrap();

    let events = captured_snapshot(&events);
    let end_index = events.iter().position(is_llm_end).unwrap();
    let scope_index = events
        .iter()
        .position(|event| event.name() == "after-stream")
        .unwrap();
    assert!(
        end_index < scope_index,
        "scope events overtook the END event"
    );
    assert!(deregister_subscriber("async_finalizer_end_ordering").unwrap());
}

#[tokio::test]
async fn close_keeps_the_stream_error_variant_when_cleanup_also_fails() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();

    let (release, gate) = tokio::sync::oneshot::channel::<()>();
    let gate = Arc::new(Mutex::new(Some(gate)));
    let collector = LlmCollector::new_async(move |_chunk: Json| {
        let gate = gate.lock().unwrap().take();
        async move {
            if let Some(gate) = gate {
                let _ = gate.await;
            }
            Err(FlowError::GuardrailRejected(
                "collector rejected the chunk".into(),
            ))
        }
    });
    let close_calls = Arc::new(AtomicUsize::new(0));
    let inner = LlmJsonStream::from_closeable(CloseTrackingStream {
        stream: Box::pin(tokio_stream::iter(vec![Ok::<Json, FlowError>(
            json!({"token": "first"}),
        )])),
        close_calls: Arc::clone(&close_calls),
        close_error: Some(FlowError::NotFound("producer cleanup failed".into())),
        closed: false,
    });
    let wrapper = LlmStreamWrapper::new(
        inner,
        make_llm_handle("collector-then-cleanup-error"),
        collector,
        Box::new(|| Json::Null),
        None,
        None,
        None,
    );
    let mut stream = LlmJsonStream::from_closeable(wrapper);

    let blocked = tokio::time::timeout(tokio::time::Duration::from_millis(50), stream.next());
    assert!(blocked.await.is_err(), "the chunk waits for its collector");
    release.send(()).unwrap();

    for _ in 0..2 {
        let error = stream.close().await.unwrap_err();
        assert!(matches!(
            error,
            FlowError::GuardrailRejected(ref message) if message == "collector rejected the chunk"
        ));
    }
    assert_eq!(close_calls.load(Ordering::SeqCst), 1);
    assert!(stream.next().await.is_none());
}

/// Completion validation runs independently of collection and preserves producer cleanup.
#[tokio::test]
async fn anthropic_stream_validation_requires_message_stop_and_preserves_close() {
    let start = json!({"type": "message_start", "message": {
        "id": "msg_1", "type": "message", "role": "assistant", "content": [],
        "usage": {"input_tokens": 1, "output_tokens": 1}}});
    let delta = json!({"type": "content_block_delta", "index": 0,
        "delta": {"type": "text_delta", "text": "Partial"}});
    let stop = json!({"type": "message_stop"});
    let final_delta = json!({"type": "message_delta", "delta": {"stop_reason": "end_turn"}});
    let unknown = json!({"type": "future_event"});
    let error = json!({"type": "error",
        "error": {"type": "overloaded_error", "message": "Overloaded"}});
    for (chunks, expected_error) in [
        (
            vec![],
            Some("Anthropic stream ended before its message_stop event"),
        ),
        (
            vec![start.clone(), delta.clone()],
            Some("Anthropic stream ended before its message_stop event"),
        ),
        (
            vec![start.clone(), final_delta],
            Some("Anthropic stream ended before its message_stop event"),
        ),
        (vec![start.clone(), delta.clone(), stop.clone()], None),
        (vec![start.clone(), unknown.clone(), stop.clone()], None),
        (
            vec![start.clone(), delta.clone(), error.clone()],
            Some("Anthropic stream reported overloaded_error: Overloaded"),
        ),
    ] {
        let codec = AnthropicMessagesStreamingCodec::new();
        let close_calls = Arc::new(AtomicUsize::new(0));
        let source = LlmJsonStream::from_closeable(CloseTrackingStream {
            stream: Box::pin(tokio_stream::iter(chunks.clone().into_iter().map(Ok))),
            close_calls: close_calls.clone(),
            close_error: None,
            closed: false,
        });
        let mut stream = codec.validate_stream(source);
        for expected in chunks {
            assert_eq!(stream.next().await.unwrap().unwrap(), expected);
        }
        if let Some(description) = expected_error {
            assert_eq!(
                stream.next().await.unwrap().unwrap_err().to_string(),
                FlowError::Internal(description.into()).to_string()
            );
        }
        assert!(stream.next().await.is_none());
        assert!(stream.next().await.is_none());
        stream.close().await.unwrap();
        assert_eq!(close_calls.load(Ordering::SeqCst), 1);
    }

    let failure = FlowError::Internal("upstream read failed".into());
    let close_calls = Arc::new(AtomicUsize::new(0));
    let source = LlmJsonStream::from_closeable(CloseTrackingStream {
        stream: Box::pin(tokio_stream::iter(vec![Err(failure.clone())])),
        close_calls: close_calls.clone(),
        close_error: Some(failure.clone()),
        closed: false,
    });
    let mut stream = AnthropicMessagesStreamingCodec::new().validate_stream(source);
    assert_eq!(
        stream.next().await.unwrap().unwrap_err().to_string(),
        failure.to_string()
    );
    assert!(stream.next().await.is_none());
    assert_eq!(
        stream.close().await.unwrap_err().to_string(),
        failure.to_string()
    );
    assert_eq!(close_calls.load(Ordering::SeqCst), 1);

    let close_calls = Arc::new(AtomicUsize::new(0));
    let source = LlmJsonStream::from_closeable(CloseTrackingStream {
        stream: Box::pin(tokio_stream::pending()),
        close_calls: close_calls.clone(),
        close_error: None,
        closed: false,
    });
    let mut stream = AnthropicMessagesStreamingCodec::new().validate_stream(source);
    stream.close().await.unwrap();
    assert!(stream.next().await.is_none());
    assert_eq!(close_calls.load(Ordering::SeqCst), 1);
}

/// Provider errors and premature EOF fail the call while retaining collected output.
#[tokio::test]
async fn anthropic_sessions_record_stream_failures_and_preserve_partial_output() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "anthropic_stream_error_status",
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();
    let session = push_scope(
        PushScopeParams::builder()
            .name("anthropic_stream_error")
            .scope_type(ScopeType::Agent)
            .build(),
    )
    .unwrap();

    let cases = [
        ("complete", None),
        (
            "provider_error",
            Some("Anthropic stream reported overloaded_error: Overloaded"),
        ),
        (
            "early_eof",
            Some("Anthropic stream ended before its message_stop event"),
        ),
    ];
    for (call, (scenario, expected_error)) in cases.iter().copied().enumerate() {
        let codec = AnthropicMessagesStreamingCodec::new();
        let mut chunks = vec![
            json!({"type": "message_start", "message": {
                "id": "msg_1", "type": "message", "role": "assistant", "model": "claude-test",
                "content": [], "stop_reason": null, "stop_sequence": null,
                "usage": {"input_tokens": 10, "output_tokens": 1}}}),
            json!({"type": "content_block_start", "index": 0,
                "content_block": {"type": "text", "text": ""}}),
            json!({"type": "content_block_delta", "index": 0,
                "delta": {"type": "text_delta", "text": "Partial"}}),
        ];
        if scenario == "provider_error" {
            chunks.push(json!({"type": "error",
                "error": {"type": "overloaded_error", "message": "Overloaded"}}));
        } else if scenario == "complete" {
            chunks.push(json!({"type": "content_block_stop", "index": 0}));
            chunks.push(json!({"type": "message_delta",
                "delta": {"stop_reason": "end_turn", "stop_sequence": null},
                "usage": {"output_tokens": 5}}));
            chunks.push(json!({"type": "message_stop"}));
        }
        let request = LlmRequest {
            headers: serde_json::Map::new(),
            content: json!({"messages": []}),
        };
        let handle = llm_call(
            LlmCallParams::builder()
                .name("anthropic.messages")
                .parent(&session)
                .request(&request)
                .attributes(LlmAttributes::STREAMING)
                .build(),
        )
        .unwrap();
        let expected_chunks = chunks.clone();
        let mut wrapper = LlmStreamWrapper::new(
            codec.validate_stream(make_stream(chunks.into_iter().map(Ok).collect())),
            handle,
            codec.collector(),
            codec.finalizer(),
            None,
            Some(json!({"call_index": call})),
            Some(Arc::new(AnthropicMessagesCodec)),
        );
        for expected in expected_chunks {
            assert_eq!(wrapper.next().await.unwrap().unwrap(), expected);
        }
        if let Some(description) = expected_error {
            assert_eq!(
                wrapper.next().await.unwrap().unwrap_err().to_string(),
                FlowError::Internal(description.into()).to_string()
            );
        }
        assert!(wrapper.next().await.is_none());
    }
    pop_scope(PopScopeParams::builder().handle_uuid(&session.uuid).build()).unwrap();

    let captured = captured_snapshot(&events);
    let mut ends: Vec<_> = captured
        .iter()
        .filter(|event| is_llm_end(event) && event.parent_uuid() == Some(session.uuid))
        .collect();
    assert_eq!(ends.len(), cases.len());
    ends.sort_by_key(|event| event.metadata().unwrap()["call_index"].as_u64().unwrap());
    for (end, (_, expected_error)) in ends.iter().zip(cases) {
        let metadata = end.metadata().unwrap();
        assert_eq!(
            metadata["otel.status_code"],
            if expected_error.is_some() {
                "ERROR"
            } else {
                "OK"
            }
        );
        if let Some(description) = expected_error {
            assert_eq!(
                metadata["otel.status_description"],
                FlowError::Internal(description.into()).to_string()
            );
        }
        let response = end.annotated_response().unwrap();
        assert_eq!(response.response_text().as_deref(), Some("Partial"));
        let usage = response.usage.as_ref().unwrap();
        assert_eq!(usage.prompt_tokens, Some(10));
        assert_eq!(
            usage.completion_tokens,
            Some(if expected_error.is_some() { 1 } else { 5 })
        );
    }
    deregister_subscriber("anthropic_stream_error_status").unwrap();
}

/// An Anthropic `error` event is reported before polling the source again.
#[tokio::test]
async fn anthropic_stream_validation_reports_error_events_before_polling_the_source_again() {
    let delta = json!({"type": "content_block_delta", "index": 0,
        "delta": {"type": "text_delta", "text": "Partial"}});
    let error = json!({"type": "error",
        "error": {"type": "overloaded_error", "message": "Overloaded"}});
    let expected =
        FlowError::Internal("Anthropic stream reported overloaded_error: Overloaded".into())
            .to_string();

    // A source that stalls after the error event must not keep the call open.
    let close_calls = Arc::new(AtomicUsize::new(0));
    let stalled = tokio_stream::iter(vec![Ok(delta.clone()), Ok(error.clone())])
        .chain(tokio_stream::pending());
    let source = LlmJsonStream::from_closeable(CloseTrackingStream {
        stream: Box::pin(stalled),
        close_calls: close_calls.clone(),
        close_error: None,
        closed: false,
    });
    let mut stream = AnthropicMessagesStreamingCodec::new().validate_stream(source);
    assert_eq!(stream.next().await.unwrap().unwrap(), delta);
    assert_eq!(stream.next().await.unwrap().unwrap(), error);
    let reported = tokio::time::timeout(Duration::from_secs(1), stream.next())
        .await
        .expect("the error must be reported without waiting for the source")
        .unwrap()
        .unwrap_err();
    assert_eq!(reported.to_string(), expected);
    assert!(stream.next().await.is_none());
    stream.close().await.unwrap();
    assert_eq!(close_calls.load(Ordering::SeqCst), 1);

    // A transport error after the error event must not replace the provider's error.
    let close_calls = Arc::new(AtomicUsize::new(0));
    let source = LlmJsonStream::from_closeable(CloseTrackingStream {
        stream: Box::pin(tokio_stream::iter(vec![
            Ok(delta.clone()),
            Ok(error.clone()),
            Err(FlowError::Internal("connection reset".into())),
        ])),
        close_calls: close_calls.clone(),
        close_error: None,
        closed: false,
    });
    let mut stream = AnthropicMessagesStreamingCodec::new().validate_stream(source);
    assert_eq!(stream.next().await.unwrap().unwrap(), delta);
    assert_eq!(stream.next().await.unwrap().unwrap(), error);
    assert_eq!(
        stream.next().await.unwrap().unwrap_err().to_string(),
        expected
    );
    assert!(stream.next().await.is_none());
    stream.close().await.unwrap();
    assert_eq!(close_calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn stream_wrapper_rejects_json_past_the_nesting_limit() {
    let _lock = TEST_MUTEX.lock().unwrap();
    reset_global();
    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = Arc::clone(&events);
    register_subscriber(
        "nested_stream_events",
        Arc::new(move |event: &Event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();
    let past_limit =
        (0..nemo_relay_types::MAX_JSON_DEPTH).fold(json!([]), |value, _| json!([value]));

    let (collector, finalizer, _collected) = make_collector_finalizer();
    let mut rejected_metadata = LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"token": "unread"}))]),
        make_llm_handle("nested_metadata"),
        collector,
        finalizer,
        None,
        Some(past_limit.clone()),
        None,
    );
    assert!(matches!(
        rejected_metadata.next().await,
        Some(Err(FlowError::InvalidArgument(message))) if message == nemo_relay_types::JSON_DEPTH_EXCEEDED
    ));
    assert!(rejected_metadata.next().await.is_none());

    let (collector, _finalizer, _collected) = make_collector_finalizer();
    let finalizer: Box<dyn FnOnce() -> Json + Send> = Box::new(move || past_limit);
    let mut rejected_aggregate = LlmStreamWrapper::new(
        make_stream(vec![Ok(json!({"token": "hello"}))]),
        make_llm_handle("nested_aggregate"),
        collector,
        finalizer,
        None,
        None,
        None,
    );
    assert_eq!(
        rejected_aggregate.next().await.unwrap().unwrap(),
        json!({"token": "hello"})
    );
    assert!(rejected_aggregate.next().await.is_none());

    let events = captured_snapshot(&events);
    for name in ["nested_metadata", "nested_aggregate"] {
        let end = events
            .iter()
            .find(|event| is_llm_end(event) && event.name() == name)
            .unwrap_or_else(|| panic!("expected END event for {name}"));
        let metadata = end.metadata().unwrap();
        assert_eq!(metadata["otel.status_code"], json!("ERROR"), "{name}");
        assert!(
            metadata["otel.status_description"]
                .as_str()
                .unwrap()
                .contains(nemo_relay_types::JSON_DEPTH_EXCEEDED),
            "{name}"
        );
        assert_eq!(end.output().is_none(), name == "nested_aggregate", "{name}");
    }
    deregister_subscriber("nested_stream_events").unwrap();
}
