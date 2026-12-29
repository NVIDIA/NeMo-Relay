// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for LLM API lifecycle behavior.

#![allow(clippy::await_holding_lock)]

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Barrier, Mutex};

use serde_json::json;
use tokio_stream::StreamExt;

use super::{
    CreateLlmHandleParams, LlmCallEndParams, LlmCallExecuteParams, LlmCallParams, LlmHandle,
    LlmRequest, LlmStreamCallExecuteParams, create_llm_handle, emit_llm_start,
    emit_optimization_marks_with, enqueue_optimization_marks, llm_call, llm_call_end,
    llm_call_execute, llm_stream_call_execute, project_llm_request_to_current_user_turn,
    sanitize_context_for_request_codec, sanitize_context_for_response_codec,
};
use crate::api::event::{Event, ScopeCategory};
use crate::api::optimization::finalize_optimization_summary;
use crate::api::registry::{
    deregister_llm_execution_intercept, deregister_llm_stream_execution_intercept,
    register_llm_execution_intercept, register_llm_stream_execution_intercept,
};
use crate::api::registry::{
    deregister_llm_sanitize_request_guardrail, deregister_llm_sanitize_response_guardrail,
    register_llm_sanitize_request_guardrail, register_llm_sanitize_response_guardrail,
};
use crate::api::runtime::{
    BuiltinLlmCodec, LlmCodecIdentity, LlmExecutionContext, LlmExecutionNextFn, LlmJsonStream,
    LlmStreamExecutionNextFn,
};
use crate::api::runtime::{
    NemoRelayContextState, create_scope_stack, global_context, set_thread_scope_stack,
};
use crate::api::scope::{COMPACTION_EVENT_NAME, EmitMarkEventParams, event};
use crate::api::scope::{PopScopeParams, PushScopeParams, ScopeType, pop_scope, push_scope};
use crate::api::subscriber::{deregister_subscriber, flush_subscribers, register_subscriber};
use crate::error::FlowError;
use crate::json::Json;
use nemo_relay_codecs::anthropic::AnthropicMessagesCodec;
use nemo_relay_codecs::oci_genai::OCIGenAIChatCodec;
use nemo_relay_codecs::openai_chat::OpenAIChatCodec;
use nemo_relay_codecs::openai_responses::OpenAIResponsesCodec;
use nemo_relay_model_pricing::PricingResolver;
use nemo_relay_types::codec::request::{AnnotatedLlmRequest, Message, MessageContent};
use nemo_relay_types::codec::traits::{LlmCodec, LlmResponseCodec};
use nemo_relay_types::codec::{
    optimization::LlmOptimizationContribution, response::AnnotatedLlmResponse,
};

fn reset_global() {
    log::set_max_level(log::LevelFilter::Info);
    crate::shared_runtime::reset_runtime_owner_for_tests();
    let context = global_context();
    *context.write().unwrap() = NemoRelayContextState::new();
}

fn lock_global_runtime() -> std::sync::MutexGuard<'static, ()> {
    crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
}

fn request() -> LlmRequest {
    LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({"messages": [], "model": "demo"}),
    }
}

#[test]
fn request_event_input_preserves_schema_and_moves_payload_storage() {
    let request = LlmRequest {
        headers: serde_json::Map::from_iter([("x-request-id".into(), json!("request-123"))]),
        content: json!({"messages": [{"content": "large request body"}]}),
    };
    let expected = serde_json::to_value(&request).unwrap();
    let content_ptr = request.content["messages"][0]["content"]
        .as_str()
        .unwrap()
        .as_ptr();
    let header_ptr = request.headers["x-request-id"].as_str().unwrap().as_ptr();

    let input = super::llm_request_event_input(request);

    assert_eq!(input, expected);
    assert_eq!(
        input["content"]["messages"][0]["content"]
            .as_str()
            .unwrap()
            .as_ptr(),
        content_ptr
    );
    assert_eq!(
        input["headers"]["x-request-id"].as_str().unwrap().as_ptr(),
        header_ptr
    );
}

fn request_with_credential_headers() -> LlmRequest {
    let mut headers = serde_json::Map::new();
    for (name, value) in [
        ("Authorization", "Bearer authorization-secret"),
        ("PrOxY-AuThOrIzAtIoN", "Basic proxy-secret"),
        ("COOKIE", "session=cookie-secret"),
        ("X-Api-Key", "x-api-key-secret"),
        ("API-KEY", "api-key-secret"),
        ("Anthropic-Api-Key", "anthropic-api-key-secret"),
        ("X-GoOg-Api-Key", "x-goog-api-key-secret"),
        // Credential-like custom names, matched by segment.
        ("X-Custom-Auth", "custom-auth-secret"),
        ("X-Amz-Security-Token", "amz-session-token-secret"),
        ("x_internal_secret", "underscore-secret"),
        ("X-Service-ApiKey", "apikey-secret"),
        ("X-Vendor-Api-Key-Id", "vendor-api-key-secret"),
        ("Ocp-Apim-Subscription-Key", "subscription-secret"),
        ("x_KeY_id", "key-id-secret"),
        ("Key", "standalone-secret"),
        ("X-Request-Signature", "signature-secret"),
        ("TraceParent", "user-provided-traceparent"),
        // Look-alikes that are not credentials stay.
        ("X-Monkey", "safe-monkey"),
        ("X-Keyboard", "safe-keyboard"),
        ("X-Author", "safe-author"),
        ("X-Tokenizer", "safe-tokenizer"),
        ("Anthropic-Version", "2023-06-01"),
    ] {
        headers.insert(name.to_string(), json!(value));
    }
    headers.insert("x-request-id".to_string(), json!("safe-request-id"));
    LlmRequest {
        headers,
        content: json!({"messages": [], "model": "demo"}),
    }
}

fn assert_observable_credential_headers_are_removed(request: &LlmRequest) {
    for kept in [
        "X-Author",
        "X-Tokenizer",
        "X-Monkey",
        "X-Keyboard",
        "Anthropic-Version",
    ] {
        assert!(request.headers.contains_key(kept), "{kept} should be kept");
    }
    assert!(
        request
            .headers
            .values()
            .all(|value| !value.as_str().unwrap_or_default().contains("secret")),
        "a credential header was kept: {:?}",
        request.headers.keys().collect::<Vec<_>>()
    );
    assert_eq!(request.headers.len(), 7);
    assert_eq!(
        request.headers.get("x-request-id"),
        Some(&json!("safe-request-id"))
    );
    assert_eq!(
        request.headers.get("TraceParent"),
        Some(&json!("user-provided-traceparent"))
    );
}

fn multi_turn_request() -> LlmRequest {
    LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({
            "model": "demo",
            "messages": [
                {"role": "system", "content": "instructions"},
                {"role": "user", "content": "earlier question"},
                {"role": "assistant", "content": "earlier answer"},
                {"role": "user", "content": "latest question"}
            ]
        }),
    }
}

fn multi_turn_annotation() -> Arc<AnnotatedLlmRequest> {
    Arc::new(OpenAIChatCodec.decode(&multi_turn_request()).unwrap())
}

fn execution_response(content: &str) -> Json {
    json!({
        "id": "chatcmpl-execution-context",
        "object": "chat.completion",
        "model": "demo",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": content},
            "finish_reason": "stop"
        }]
    })
}

fn assert_openai_execution_context(context: &LlmExecutionContext) {
    assert_eq!(
        context.request_codec().codec(),
        &LlmCodecIdentity::BuiltIn(BuiltinLlmCodec::OpenAiChat)
    );
    assert!(context.request_codec().resolve_codec().is_some());
    let response = context
        .response_codec()
        .expect("unary execution must expose its response-codec direction");
    assert_eq!(
        response.codec(),
        &LlmCodecIdentity::BuiltIn(BuiltinLlmCodec::OpenAiChat)
    );
    assert!(response.resolve_codec().is_some());
}

async fn execute_openai_call(name: &str, func: LlmExecutionNextFn) -> crate::error::Result<Json> {
    llm_call_execute(
        LlmCallExecuteParams::builder()
            .name(name)
            .request(request())
            .func(func)
            .codec(Arc::new(OpenAIChatCodec))
            .response_codec(Arc::new(OpenAIChatCodec))
            .build(),
    )
    .await
}

async fn execute_openai_stream(
    name: &str,
    func: LlmStreamExecutionNextFn,
) -> crate::error::Result<LlmJsonStream> {
    llm_stream_call_execute(
        LlmStreamCallExecuteParams::builder()
            .name(name)
            .request(request())
            .func(func)
            .codec(Arc::new(OpenAIChatCodec))
            .response_codec(Arc::new(OpenAIChatCodec))
            .collector(Box::new(|_chunk| Ok(())))
            .finalizer(Box::new(|| json!({"ok": true})))
            .build(),
    )
    .await
}

fn assert_execution_codec_inactive(error: FlowError) {
    match error {
        FlowError::InvalidArgument(message) => assert_eq!(
            message,
            "LLM execution codec capability is no longer active"
        ),
        error => panic!("expected an inactive execution codec error, got {error}"),
    }
}

struct ProjectionFailingCodec {
    projection_attempts: Arc<AtomicUsize>,
}

struct RuntimeIdentityCodec;

impl LlmCodec for RuntimeIdentityCodec {
    fn codec_identity(&self) -> LlmCodecIdentity {
        LlmCodecIdentity::Runtime("com.example.chat.v1".into())
    }

    fn decode(&self, request: &LlmRequest) -> crate::error::Result<AnnotatedLlmRequest> {
        OpenAIChatCodec.decode(request)
    }

    fn encode(
        &self,
        annotated: &AnnotatedLlmRequest,
        original: &LlmRequest,
    ) -> crate::error::Result<LlmRequest> {
        OpenAIChatCodec.encode(annotated, original)
    }
}

impl LlmResponseCodec for RuntimeIdentityCodec {
    fn codec_identity(&self) -> LlmCodecIdentity {
        LlmCodecIdentity::Runtime("com.example.chat.v1".into())
    }

    fn decode_response(&self, response: &Json) -> crate::error::Result<AnnotatedLlmResponse> {
        OpenAIChatCodec.decode_response(response)
    }
}

#[test]
fn request_sanitizer_context_preserves_all_codec_identity_states() {
    let identity_only_request = crate::api::runtime::LlmSanitizeRequestContext::with_identity(
        LlmCodecIdentity::Runtime("identity-only.request.v1".into()),
    );
    assert_eq!(
        identity_only_request.codec(),
        &LlmCodecIdentity::Runtime("identity-only.request.v1".into())
    );
    assert!(identity_only_request.resolve_codec().is_none());
    assert!(format!("{identity_only_request:?}").contains("identity-only.request.v1"));

    assert_eq!(
        sanitize_context_for_request_codec(None).codec(),
        &LlmCodecIdentity::None
    );
    assert_eq!(
        sanitize_context_for_request_codec(Some(&OpenAIChatCodec)).codec(),
        &LlmCodecIdentity::BuiltIn(BuiltinLlmCodec::OpenAiChat)
    );
    assert_eq!(
        sanitize_context_for_request_codec(Some(&OpenAIResponsesCodec)).codec(),
        &LlmCodecIdentity::BuiltIn(BuiltinLlmCodec::OpenAiResponses)
    );
    assert_eq!(
        sanitize_context_for_request_codec(Some(&AnthropicMessagesCodec)).codec(),
        &LlmCodecIdentity::BuiltIn(BuiltinLlmCodec::AnthropicMessages)
    );
    assert_eq!(
        sanitize_context_for_request_codec(Some(&OCIGenAIChatCodec)).codec(),
        &LlmCodecIdentity::BuiltIn(BuiltinLlmCodec::OCIGenAI)
    );
    assert_eq!(
        sanitize_context_for_request_codec(Some(&RuntimeIdentityCodec)).codec(),
        &LlmCodecIdentity::Runtime("com.example.chat.v1".into())
    );
    assert_eq!(
        sanitize_context_for_request_codec(Some(&ProjectionFailingCodec {
            projection_attempts: Arc::new(AtomicUsize::new(0)),
        }))
        .codec(),
        &LlmCodecIdentity::Opaque
    );
}

#[test]
fn response_sanitizer_context_preserves_all_codec_identity_states() {
    let identity_only_response = crate::api::runtime::LlmSanitizeResponseContext::with_identity(
        LlmCodecIdentity::Runtime("identity-only.response.v1".into()),
    );
    assert_eq!(
        identity_only_response.codec(),
        &LlmCodecIdentity::Runtime("identity-only.response.v1".into())
    );
    assert!(identity_only_response.resolve_codec().is_none());
    assert!(format!("{identity_only_response:?}").contains("identity-only.response.v1"));

    assert_eq!(
        sanitize_context_for_response_codec(Some(&OpenAIChatCodec as &dyn LlmResponseCodec))
            .codec(),
        &LlmCodecIdentity::BuiltIn(BuiltinLlmCodec::OpenAiChat)
    );
    assert_eq!(
        sanitize_context_for_response_codec(Some(&OpenAIResponsesCodec as &dyn LlmResponseCodec))
            .codec(),
        &LlmCodecIdentity::BuiltIn(BuiltinLlmCodec::OpenAiResponses)
    );
    assert_eq!(
        sanitize_context_for_response_codec(Some(&AnthropicMessagesCodec as &dyn LlmResponseCodec))
            .codec(),
        &LlmCodecIdentity::BuiltIn(BuiltinLlmCodec::AnthropicMessages)
    );
    assert_eq!(
        sanitize_context_for_response_codec(Some(&OCIGenAIChatCodec as &dyn LlmResponseCodec))
            .codec(),
        &LlmCodecIdentity::BuiltIn(BuiltinLlmCodec::OCIGenAI)
    );
    assert_eq!(
        sanitize_context_for_response_codec(Some(&RuntimeIdentityCodec)).codec(),
        &LlmCodecIdentity::Runtime("com.example.chat.v1".into())
    );
    assert_eq!(
        sanitize_context_for_response_codec(None).codec(),
        &LlmCodecIdentity::None
    );
    assert_eq!(
        sanitize_context_for_response_codec(Some(&ProjectionFailingCodec {
            projection_attempts: Arc::new(AtomicUsize::new(0)),
        }))
        .codec(),
        &LlmCodecIdentity::Opaque
    );
}

#[test]
fn managed_execution_codec_context_decodes_encodes_and_decodes_response() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    register_llm_execution_intercept(
        "execution-codec-round-trip",
        1,
        Arc::new(move |_name, request, context, next| {
            Box::pin(async move {
                let request_codec = context
                    .request_codec()
                    .resolve_codec()
                    .expect("managed execution must expose the resolved request codec");
                let mut annotated = request_codec.decode(&request)?;
                let Some(Message::User { content, .. }) = annotated.messages.last_mut() else {
                    panic!("fixture request must end with a user message");
                };
                *content = MessageContent::Text("rewritten by interceptor".into());
                let request = request_codec.encode(&annotated, &request)?;

                let response = next(request).await?;
                let response_codec = context
                    .response_codec()
                    .expect("unary execution must expose the response direction")
                    .resolve_codec()
                    .expect("managed execution must expose the resolved response codec");
                let annotated_response = response_codec.decode_response(&response)?;
                assert_eq!(
                    annotated_response.message,
                    Some(MessageContent::Text("accepted".into()))
                );
                Ok(response)
            })
        }),
    )
    .unwrap();

    let original = LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({
            "model": "demo",
            "messages": [{"role": "user", "content": "original"}],
            "provider_only": {"preserved": true}
        }),
    };
    let response = tokio::runtime::Runtime::new().unwrap().block_on(async {
        llm_call_execute(
            LlmCallExecuteParams::builder()
                .name("execution-codec-round-trip")
                .request(original)
                .func(Arc::new(|request| {
                    Box::pin(async move {
                        assert_eq!(
                            request.content["messages"][0]["content"],
                            json!("rewritten by interceptor")
                        );
                        assert_eq!(request.content["provider_only"], json!({"preserved": true}));
                        Ok(execution_response("accepted"))
                    })
                }))
                .codec(Arc::new(OpenAIChatCodec))
                .response_codec(Arc::new(OpenAIChatCodec))
                .build(),
        )
        .await
        .unwrap()
    });

    assert_eq!(response["choices"][0]["message"]["content"], "accepted");
    assert!(deregister_llm_execution_intercept("execution-codec-round-trip").unwrap());
}

#[test]
fn unary_execution_codec_facades_expire_after_interceptor_settlement() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    let retained_request = Arc::new(Mutex::new(None::<Arc<dyn LlmCodec>>));
    let retained_response = Arc::new(Mutex::new(None::<Arc<dyn LlmResponseCodec>>));
    let request_capture = Arc::clone(&retained_request);
    let response_capture = Arc::clone(&retained_response);
    register_llm_execution_intercept(
        "execution-codec-expiry",
        1,
        Arc::new(move |_name, request, context, next| {
            let request_capture = Arc::clone(&request_capture);
            let response_capture = Arc::clone(&response_capture);
            Box::pin(async move {
                let request_codec = context
                    .request_codec()
                    .resolve_codec()
                    .expect("request codec must be available during execution");
                request_codec.decode(&request)?;
                *request_capture.lock().unwrap() = Some(request_codec);

                let response = next(request).await?;
                let response_codec = context
                    .response_codec()
                    .and_then(|context| context.resolve_codec())
                    .expect("response codec must be available during unary execution");
                response_codec.decode_response(&response)?;
                *response_capture.lock().unwrap() = Some(response_codec);
                Ok(response)
            })
        }),
    )
    .unwrap();

    let response = execution_response("accepted");
    let provider_response = response.clone();
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let actual = execute_openai_call(
            "execution-codec-expiry",
            Arc::new(move |_| {
                let response = provider_response.clone();
                Box::pin(async move { Ok(response) })
            }),
        )
        .await
        .unwrap();
        assert_eq!(actual, response);
    });

    let request_codec = retained_request.lock().unwrap().clone().unwrap();
    assert_execution_codec_inactive(request_codec.decode(&request()).unwrap_err());
    let annotated = OpenAIChatCodec.decode(&request()).unwrap();
    assert_execution_codec_inactive(request_codec.encode(&annotated, &request()).unwrap_err());
    let response_codec = retained_response.lock().unwrap().clone().unwrap();
    assert_execution_codec_inactive(response_codec.decode_response(&response).unwrap_err());

    assert!(deregister_llm_execution_intercept("execution-codec-expiry").unwrap());
}

#[test]
fn nested_execution_interceptors_have_independent_codec_leases() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    let retained_outer = Arc::new(Mutex::new(None::<Arc<dyn LlmCodec>>));
    let retained_inner = Arc::new(Mutex::new(None::<Arc<dyn LlmCodec>>));

    let outer_capture = Arc::clone(&retained_outer);
    let inner_observation = Arc::clone(&retained_inner);
    register_llm_execution_intercept(
        "execution-codec-independent-outer",
        1,
        Arc::new(move |_name, request, context, next| {
            let outer_capture = Arc::clone(&outer_capture);
            let inner_observation = Arc::clone(&inner_observation);
            Box::pin(async move {
                let outer_codec = context.request_codec().resolve_codec().unwrap();
                *outer_capture.lock().unwrap() = Some(Arc::clone(&outer_codec));
                let original = request.clone();
                let response = next(request).await?;

                let inner_codec = inner_observation.lock().unwrap().clone().unwrap();
                assert_execution_codec_inactive(inner_codec.decode(&original).unwrap_err());
                outer_codec.decode(&original)?;
                Ok(response)
            })
        }),
    )
    .unwrap();

    let inner_capture = Arc::clone(&retained_inner);
    register_llm_execution_intercept(
        "execution-codec-independent-inner",
        2,
        Arc::new(move |_name, request, context, next| {
            let inner_capture = Arc::clone(&inner_capture);
            Box::pin(async move {
                *inner_capture.lock().unwrap() = context.request_codec().resolve_codec();
                next(request).await
            })
        }),
    )
    .unwrap();

    tokio::runtime::Runtime::new().unwrap().block_on(async {
        execute_openai_call(
            "execution-codec-independent-leases",
            Arc::new(|_| Box::pin(async { Ok(json!({"ok": true})) })),
        )
        .await
        .unwrap();
    });

    let outer_codec = retained_outer.lock().unwrap().clone().unwrap();
    assert_execution_codec_inactive(outer_codec.decode(&request()).unwrap_err());
    assert!(deregister_llm_execution_intercept("execution-codec-independent-outer").unwrap());
    assert!(deregister_llm_execution_intercept("execution-codec-independent-inner").unwrap());
}

#[test]
fn streaming_execution_codec_facade_lives_with_returned_stream() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    let retained = Arc::new(Mutex::new(Vec::<Arc<dyn LlmCodec>>::new()));
    let captured = Arc::clone(&retained);
    register_llm_stream_execution_intercept(
        "execution-codec-stream-lifetime",
        1,
        Arc::new(move |_name, request, context, next| {
            let captured = Arc::clone(&captured);
            Box::pin(async move {
                let codec = context.request_codec().resolve_codec().unwrap();
                codec.decode(&request)?;
                captured.lock().unwrap().push(codec);
                next(request).await
            })
        }),
    )
    .unwrap();

    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let mut completed = execute_openai_stream(
            "execution-codec-stream-lifetime",
            Arc::new(|_| {
                Box::pin(async {
                    Ok(LlmJsonStream::new(tokio_stream::iter(vec![Ok(json!({
                        "chunk": true
                    }))])))
                })
            }),
        )
        .await
        .unwrap();
        let completed_codec = retained.lock().unwrap()[0].clone();
        completed_codec.decode(&request()).unwrap();
        assert!(completed.next().await.unwrap().is_ok());
        completed_codec.decode(&request()).unwrap();
        assert!(completed.next().await.is_none());
        assert_execution_codec_inactive(completed_codec.decode(&request()).unwrap_err());

        let mut closed = execute_openai_stream(
            "execution-codec-stream-lifetime",
            Arc::new(|_| {
                Box::pin(async {
                    Ok(LlmJsonStream::new(futures_util::stream::pending::<
                        crate::error::Result<Json>,
                    >()))
                })
            }),
        )
        .await
        .unwrap();
        let closed_codec = retained.lock().unwrap()[1].clone();
        closed_codec.decode(&request()).unwrap();
        closed.close().await.unwrap();
        assert_execution_codec_inactive(closed_codec.decode(&request()).unwrap_err());
    });

    assert!(deregister_llm_stream_execution_intercept("execution-codec-stream-lifetime").unwrap());
}

#[test]
fn dropping_unconsumed_stream_expires_execution_codec_facade() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    let retained = Arc::new(Mutex::new(None::<Arc<dyn LlmCodec>>));
    let captured = Arc::clone(&retained);
    register_llm_stream_execution_intercept(
        "execution-codec-stream-drop",
        1,
        Arc::new(move |_name, request, context, next| {
            let captured = Arc::clone(&captured);
            Box::pin(async move {
                *captured.lock().unwrap() = context.request_codec().resolve_codec();
                next(request).await
            })
        }),
    )
    .unwrap();

    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let stream = execute_openai_stream(
            "execution-codec-stream-drop",
            Arc::new(|_| {
                Box::pin(async {
                    Ok(LlmJsonStream::new(futures_util::stream::pending::<
                        crate::error::Result<Json>,
                    >()))
                })
            }),
        )
        .await
        .unwrap();
        let codec = retained.lock().unwrap().clone().unwrap();
        codec.decode(&request()).unwrap();

        drop(stream);

        assert_execution_codec_inactive(codec.decode(&request()).unwrap_err());
    });

    assert!(deregister_llm_stream_execution_intercept("execution-codec-stream-drop").unwrap());
}

#[test]
fn managed_execution_distinguishes_absent_codecs_from_streaming_response_unavailability() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    register_llm_execution_intercept(
        "execution-codec-absent",
        1,
        Arc::new(move |_name, request, context, next| {
            Box::pin(async move {
                assert_eq!(context.request_codec().codec(), &LlmCodecIdentity::None);
                assert!(context.request_codec().resolve_codec().is_none());
                let response = context
                    .response_codec()
                    .expect("unary execution exposes an absent response codec explicitly");
                assert_eq!(response.codec(), &LlmCodecIdentity::None);
                assert!(response.resolve_codec().is_none());
                next(request).await
            })
        }),
    )
    .unwrap();

    tokio::runtime::Runtime::new().unwrap().block_on(async {
        llm_call_execute(
            LlmCallExecuteParams::builder()
                .name("execution-codec-absent")
                .request(request())
                .func(Arc::new(|_| Box::pin(async { Ok(json!({"ok": true})) })))
                .build(),
        )
        .await
        .unwrap();
    });

    assert!(deregister_llm_execution_intercept("execution-codec-absent").unwrap());

    register_llm_stream_execution_intercept(
        "execution-codec-stream-request-only",
        1,
        Arc::new(move |_name, request, context, next| {
            Box::pin(async move {
                assert_eq!(
                    context.request_codec().codec(),
                    &LlmCodecIdentity::BuiltIn(BuiltinLlmCodec::OpenAiChat)
                );
                assert!(context.request_codec().resolve_codec().is_some());
                assert!(
                    context.response_codec().is_none(),
                    "streaming execution must not expose a completed-response codec"
                );
                next(request).await
            })
        }),
    )
    .unwrap();

    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let mut stream = llm_stream_call_execute(
            LlmStreamCallExecuteParams::builder()
                .name("execution-codec-stream-request-only")
                .request(request())
                .func(Arc::new(|_| {
                    Box::pin(async {
                        Ok(LlmJsonStream::new(tokio_stream::iter(vec![Ok(json!({
                            "chunk": true
                        }))])))
                    })
                }))
                .codec(Arc::new(OpenAIChatCodec))
                .response_codec(Arc::new(OpenAIChatCodec))
                .collector(Box::new(|_chunk| Ok(())))
                .finalizer(Box::new(|| json!({"ok": true})))
                .build(),
        )
        .await
        .unwrap();
        assert_eq!(
            stream.next().await.unwrap().unwrap(),
            json!({"chunk": true})
        );
        assert!(stream.next().await.is_none());
    });

    assert!(
        deregister_llm_stream_execution_intercept("execution-codec-stream-request-only").unwrap()
    );
}

#[test]
fn execution_codec_context_does_not_follow_wire_format_mutation() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    register_llm_execution_intercept(
        "execution-codec-change-wire-format",
        10,
        Arc::new(move |_name, mut request, _context, next| {
            Box::pin(async move {
                request.content = json!({
                    "contents": [{
                        "role": "user",
                        "parts": [{"text": "hello"}],
                    }],
                });
                next(request).await
            })
        }),
    )
    .unwrap();

    register_llm_execution_intercept(
        "execution-codec-reject-stale-payload",
        20,
        Arc::new(move |_name, request, context, _next| {
            Box::pin(async move {
                assert_openai_execution_context(&context);
                let codec = context
                    .request_codec()
                    .resolve_codec()
                    .expect("managed call must expose its selected request codec");
                codec.decode(&request).map(|_| json!({"unexpected": true}))
            })
        }),
    )
    .unwrap();

    let provider_calls = Arc::new(AtomicUsize::new(0));
    let captured = Arc::clone(&provider_calls);
    let error = tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(async {
            execute_openai_call(
                "execution-codec-wire-format-invariant",
                Arc::new(move |_| {
                    captured.fetch_add(1, Ordering::SeqCst);
                    Box::pin(async { Ok(json!({"unexpected": true})) })
                }),
            )
            .await
        })
        .expect_err("the selected OpenAI Chat codec must reject a Gemini wire payload");

    assert!(deregister_llm_execution_intercept("execution-codec-change-wire-format").unwrap());
    assert!(deregister_llm_execution_intercept("execution-codec-reject-stale-payload").unwrap());
    assert_eq!(provider_calls.load(Ordering::SeqCst), 0);
    assert!(matches!(error, FlowError::InvalidArgument(_)));
}

impl LlmCodec for ProjectionFailingCodec {
    fn decode(&self, request: &LlmRequest) -> crate::error::Result<AnnotatedLlmRequest> {
        OpenAIChatCodec.decode(request)
    }

    fn encode(
        &self,
        annotated: &AnnotatedLlmRequest,
        original: &LlmRequest,
    ) -> crate::error::Result<LlmRequest> {
        let original_messages = original.content["messages"].as_array().map_or(0, Vec::len);
        if annotated.messages.len() < original_messages {
            self.projection_attempts.fetch_add(1, Ordering::Relaxed);
            return Err(FlowError::Internal("projection encode failed".into()));
        }
        OpenAIChatCodec.encode(annotated, original)
    }
}

impl LlmResponseCodec for ProjectionFailingCodec {
    fn decode_response(
        &self,
        response: &Json,
    ) -> crate::error::Result<nemo_relay_types::codec::response::AnnotatedLlmResponse> {
        OpenAIChatCodec.decode_response(response)
    }
}

fn emit_compaction() {
    event(
        EmitMarkEventParams::builder()
            .name(COMPACTION_EVENT_NAME)
            .build(),
    )
    .unwrap();
}

fn secret_request() -> LlmRequest {
    LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "SECRET"}]
        }),
    }
}

fn redacted_request() -> LlmRequest {
    LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "[REDACTED]"}]
        }),
    }
}

#[test]
fn credential_headers_are_removed_before_request_sanitizers_and_event_emission() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    let request = request_with_credential_headers();
    let sanitizer_requests = Arc::new(Mutex::new(Vec::<LlmRequest>::new()));
    let sanitizer_capture = Arc::clone(&sanitizer_requests);
    register_llm_sanitize_request_guardrail(
        "credential-header-redaction",
        1,
        Arc::new(move |request, _context| {
            sanitizer_capture.lock().unwrap().push(request.clone());
            Box::pin(async move { Ok(Some(request)) })
        }),
    )
    .unwrap();

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let event_capture = Arc::clone(&events);
    register_subscriber(
        "credential-header-redaction",
        Arc::new(move |event| event_capture.lock().unwrap().push(event.clone())),
    )
    .unwrap();

    llm_call(
        LlmCallParams::builder()
            .name("credential-header-manual")
            .request(&request)
            .build(),
    )
    .unwrap();

    let provider_requests = Arc::new(Mutex::new(Vec::<(String, LlmRequest)>::new()));
    let buffered_provider_requests = Arc::clone(&provider_requests);
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        llm_call_execute(
            LlmCallExecuteParams::builder()
                .name("credential-header-buffered")
                .request(request.clone())
                .func(Arc::new(move |request| {
                    buffered_provider_requests
                        .lock()
                        .unwrap()
                        .push(("credential-header-buffered".into(), request));
                    Box::pin(async { Ok(json!({"ok": true})) })
                }))
                .build(),
        )
        .await
        .unwrap();

        let streaming_provider_requests = Arc::clone(&provider_requests);
        let mut stream = llm_stream_call_execute(
            LlmStreamCallExecuteParams::builder()
                .name("credential-header-streaming")
                .request(request.clone())
                .func(Arc::new(move |request| {
                    streaming_provider_requests
                        .lock()
                        .unwrap()
                        .push(("credential-header-streaming".into(), request));
                    Box::pin(async {
                        Ok(LlmJsonStream::new(tokio_stream::iter(vec![Ok(json!({
                            "chunk": true
                        }))])))
                    })
                }))
                .collector(Box::new(|_chunk| Ok(())))
                .finalizer(Box::new(|| json!({"ok": true})))
                .build(),
        )
        .await
        .unwrap();
        while let Some(chunk) = stream.next().await {
            chunk.unwrap();
        }
    });

    flush_subscribers().unwrap();
    for sanitized in sanitizer_requests.lock().unwrap().iter() {
        assert_observable_credential_headers_are_removed(sanitized);
    }
    assert_eq!(sanitizer_requests.lock().unwrap().len(), 3);

    let events = events.lock().unwrap();
    let start_events = [
        "credential-header-manual",
        "credential-header-buffered",
        "credential-header-streaming",
    ]
    .into_iter()
    .map(|name| {
        events
            .iter()
            .find(|event| {
                event.name() == name && event.scope_category() == Some(ScopeCategory::Start)
            })
            .cloned()
            .unwrap_or_else(|| panic!("missing LLM start event {name}"))
    })
    .collect::<Vec<_>>();
    drop(events);
    assert_eq!(start_events.len(), 3);
    for event in &start_events {
        let input: LlmRequest = serde_json::from_value(event.input().cloned().unwrap()).unwrap();
        assert_observable_credential_headers_are_removed(&input);
    }

    let provider_requests = provider_requests.lock().unwrap();
    assert_eq!(provider_requests.len(), 2);
    for (name, provider) in provider_requests.iter() {
        assert_eq!(provider.content, request.content);
        assert_eq!(
            provider.headers.get("Ocp-Apim-Subscription-Key"),
            request.headers.get("Ocp-Apim-Subscription-Key")
        );
        assert_eq!(
            provider.headers.get("x-request-id"),
            request.headers.get("x-request-id")
        );
        let traceparent_headers = provider
            .headers
            .iter()
            .filter(|(key, _)| key.eq_ignore_ascii_case("traceparent"))
            .collect::<Vec<_>>();
        assert_eq!(traceparent_headers.len(), 1);
        assert_eq!(traceparent_headers[0].0, "traceparent");
        let traceparent = traceparent_headers[0]
            .1
            .as_str()
            .expect("managed LLM traceparent must be a string");
        assert!(traceparent.starts_with("00-"));
        assert!(traceparent.ends_with("-01"));
        assert_eq!(traceparent.len(), 55);

        let start = start_events
            .iter()
            .find(|event| event.name() == name)
            .unwrap_or_else(|| panic!("missing LLM start event {name}"));
        let event_uuid = start.uuid().simple().to_string();
        assert_eq!(&traceparent[36..52], &event_uuid[16..]);
    }

    assert!(deregister_llm_sanitize_request_guardrail("credential-header-redaction").unwrap());
    assert!(deregister_subscriber("credential-header-redaction").unwrap());
}

fn secret_response() -> Json {
    json!({
        "id": "chatcmpl-test",
        "model": "gpt-4o-mini",
        "choices": [{"message": {"role": "assistant", "content": "SECRET"}}]
    })
}

fn redacted_response() -> Json {
    json!({
        "id": "chatcmpl-test",
        "model": "gpt-4o-mini",
        "choices": [{"message": {"role": "assistant", "content": "[REDACTED]"}}]
    })
}

#[test]
fn sanitization_invalidates_manual_annotations_without_a_codec() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "manual-annotation-invalidation",
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();
    register_llm_sanitize_request_guardrail(
        "manual-annotation-invalidation-request",
        1,
        Arc::new(|_request, _context| Box::pin(async { Ok(Some(redacted_request())) })),
    )
    .unwrap();
    register_llm_sanitize_response_guardrail(
        "manual-annotation-invalidation-response",
        1,
        Arc::new(|_response, _context| Box::pin(async { Ok(Some(redacted_response())) })),
    )
    .unwrap();

    let request = secret_request();
    let handle = llm_call(
        LlmCallParams::builder()
            .name("manual")
            .request(&request)
            .annotated_request(Arc::new(OpenAIChatCodec.decode(&request).unwrap()))
            .build(),
    )
    .unwrap();
    let response = secret_response();
    llm_call_end(
        LlmCallEndParams::builder()
            .handle(&handle)
            .response(response.clone())
            .annotated_response(Arc::new(
                OpenAIChatCodec.decode_response(&response).unwrap(),
            ))
            .build(),
    )
    .unwrap();

    flush_subscribers().unwrap();
    let captured = events.lock().unwrap();
    assert_eq!(captured.len(), 2);
    assert!(
        captured
            .iter()
            .all(|event| !serde_json::to_string(event).unwrap().contains("SECRET"))
    );
    assert!(captured[0].annotated_request().is_none());
    assert!(captured[1].annotated_response().is_none());

    assert!(
        deregister_llm_sanitize_request_guardrail("manual-annotation-invalidation-request")
            .unwrap()
    );
    assert!(
        deregister_llm_sanitize_response_guardrail("manual-annotation-invalidation-response")
            .unwrap()
    );
    assert!(deregister_subscriber("manual-annotation-invalidation").unwrap());
}

#[test]
fn no_op_sanitizers_keep_manual_annotations() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "manual-annotation-noop",
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();
    register_llm_sanitize_request_guardrail(
        "manual-annotation-noop-request",
        1,
        Arc::new(|request, _context| Box::pin(async move { Ok(Some(request)) })),
    )
    .unwrap();
    register_llm_sanitize_response_guardrail(
        "manual-annotation-noop-response",
        1,
        Arc::new(|response, _context| Box::pin(async move { Ok(Some(response)) })),
    )
    .unwrap();

    let request = secret_request();
    let handle = llm_call(
        LlmCallParams::builder()
            .name("manual")
            .request(&request)
            .annotated_request(Arc::new(OpenAIChatCodec.decode(&request).unwrap()))
            .build(),
    )
    .unwrap();
    let response = secret_response();
    llm_call_end(
        LlmCallEndParams::builder()
            .handle(&handle)
            .response(response.clone())
            .annotated_response(Arc::new(
                OpenAIChatCodec.decode_response(&response).unwrap(),
            ))
            .build(),
    )
    .unwrap();

    flush_subscribers().unwrap();
    let captured = events.lock().unwrap();
    assert_eq!(captured.len(), 2);
    assert!(captured[0].annotated_request().is_some());
    assert!(captured[1].annotated_response().is_some());

    assert!(deregister_llm_sanitize_request_guardrail("manual-annotation-noop-request").unwrap());
    assert!(deregister_llm_sanitize_response_guardrail("manual-annotation-noop-response").unwrap());
    assert!(deregister_subscriber("manual-annotation-noop").unwrap());
}

#[test]
fn sanitization_regenerates_annotations_with_active_codecs() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "active-codec-annotation-regeneration",
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();
    register_llm_sanitize_request_guardrail(
        "active-codec-annotation-regeneration-request",
        1,
        Arc::new(|_request, _context| Box::pin(async { Ok(Some(redacted_request())) })),
    )
    .unwrap();
    register_llm_sanitize_response_guardrail(
        "active-codec-annotation-regeneration-response",
        1,
        Arc::new(|_response, _context| Box::pin(async { Ok(Some(redacted_response())) })),
    )
    .unwrap();

    let request = secret_request();
    let handle = create_llm_handle(
        CreateLlmHandleParams::builder()
            .name("manual-with-codec")
            .build(),
    )
    .unwrap();
    emit_llm_start(
        &handle,
        &request,
        Some(Arc::new(OpenAIChatCodec.decode(&request).unwrap())),
        Some(Arc::new(OpenAIChatCodec)),
    )
    .unwrap();
    let response = secret_response();
    llm_call_end(
        LlmCallEndParams::builder()
            .handle(&handle)
            .response(response.clone())
            .annotated_response(Arc::new(
                OpenAIChatCodec.decode_response(&response).unwrap(),
            ))
            .response_codec(Arc::new(OpenAIChatCodec))
            .build(),
    )
    .unwrap();

    flush_subscribers().unwrap();
    let captured = events.lock().unwrap();
    assert_eq!(captured.len(), 2);
    assert!(
        captured
            .iter()
            .all(|event| !serde_json::to_string(event).unwrap().contains("SECRET"))
    );
    assert_eq!(
        captured[0].annotated_request().unwrap().messages,
        vec![Message::User {
            content: MessageContent::Text("[REDACTED]".to_string()),
            name: None,
        }]
    );
    assert_eq!(
        captured[1].annotated_response().unwrap().message,
        Some(MessageContent::Text("[REDACTED]".to_string()))
    );

    assert!(
        deregister_llm_sanitize_request_guardrail("active-codec-annotation-regeneration-request")
            .unwrap()
    );
    assert!(
        deregister_llm_sanitize_response_guardrail("active-codec-annotation-regeneration-response")
            .unwrap()
    );
    assert!(deregister_subscriber("active-codec-annotation-regeneration").unwrap());
}

#[test]
fn buffered_null_fallback_is_sanitized_before_emission() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = Arc::clone(&events);
    register_subscriber(
        "buffered-null-fallback",
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();

    let seen = Arc::new(Mutex::new(Vec::<Json>::new()));
    let sanitizer_inputs = Arc::clone(&seen);
    register_llm_sanitize_response_guardrail(
        "buffered-null-fallback-null",
        1,
        Arc::new(move |response, _context| {
            sanitizer_inputs.lock().unwrap().push(response);
            Box::pin(async { Ok(Some(Json::Null)) })
        }),
    )
    .unwrap();

    let handle = create_llm_handle(
        CreateLlmHandleParams::builder()
            .name("buffered-null-fallback-null")
            .build(),
    )
    .unwrap();
    let fallback = secret_response();
    llm_call_end(
        LlmCallEndParams::builder()
            .handle(&handle)
            .response(Json::Null)
            .data(fallback.clone())
            .annotated_response(Arc::new(
                OpenAIChatCodec.decode_response(&fallback).unwrap(),
            ))
            .response_codec(Arc::new(OpenAIChatCodec))
            .build(),
    )
    .unwrap();
    assert!(deregister_llm_sanitize_response_guardrail("buffered-null-fallback-null").unwrap());

    register_llm_sanitize_response_guardrail(
        "buffered-null-fallback-redacted",
        1,
        Arc::new(|_response, _context| Box::pin(async { Ok(Some(redacted_response())) })),
    )
    .unwrap();
    let handle = create_llm_handle(
        CreateLlmHandleParams::builder()
            .name("buffered-null-fallback-redacted")
            .build(),
    )
    .unwrap();
    llm_call_end(
        LlmCallEndParams::builder()
            .handle(&handle)
            .response(Json::Null)
            .data(fallback.clone())
            .annotated_response(Arc::new(
                OpenAIChatCodec.decode_response(&fallback).unwrap(),
            ))
            .response_codec(Arc::new(OpenAIChatCodec))
            .build(),
    )
    .unwrap();
    assert!(deregister_llm_sanitize_response_guardrail("buffered-null-fallback-redacted").unwrap());

    let handle = create_llm_handle(
        CreateLlmHandleParams::builder()
            .name("buffered-null-without-fallback")
            .build(),
    )
    .unwrap();
    llm_call_end(
        LlmCallEndParams::builder()
            .handle(&handle)
            .response(Json::Null)
            .build(),
    )
    .unwrap();

    let handle = create_llm_handle(
        CreateLlmHandleParams::builder()
            .name("buffered-explicit-null-fallback")
            .build(),
    )
    .unwrap();
    llm_call_end(
        LlmCallEndParams::builder()
            .handle(&handle)
            .response(Json::Null)
            .data(Json::Null)
            .build(),
    )
    .unwrap();

    flush_subscribers().unwrap();
    let captured = events.lock().unwrap();
    assert_eq!(*seen.lock().unwrap(), vec![fallback]);
    assert_eq!(captured.len(), 4);
    assert_eq!(captured[0].output(), Some(&Json::Null));
    assert!(captured[0].annotated_response().is_none());
    assert_eq!(captured[1].output(), Some(&redacted_response()));
    assert_eq!(
        captured[1].annotated_response().unwrap().message,
        Some(MessageContent::Text("[REDACTED]".to_string()))
    );
    assert!(captured[2].output().is_none());
    assert!(captured[2].annotated_response().is_none());
    assert_eq!(captured[3].output(), Some(&Json::Null));
    assert!(captured[3].annotated_response().is_none());
    assert!(
        captured
            .iter()
            .all(|event| !serde_json::to_string(event).unwrap().contains("SECRET"))
    );

    assert!(deregister_subscriber("buffered-null-fallback").unwrap());
}

#[test]
fn streaming_null_fallback_is_sanitized_before_emission() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = Arc::clone(&events);
    register_subscriber(
        "streaming-null-fallback",
        Arc::new(move |event| {
            if event.scope_category() == Some(ScopeCategory::End) {
                captured.lock().unwrap().push(event.clone());
            }
        }),
    )
    .unwrap();

    let seen = Arc::new(Mutex::new(Vec::<Json>::new()));
    let sanitizer_inputs = Arc::clone(&seen);
    register_llm_sanitize_response_guardrail(
        "streaming-null-fallback-null",
        1,
        Arc::new(move |response, _context| {
            sanitizer_inputs.lock().unwrap().push(response);
            Box::pin(async { Ok(Some(Json::Null)) })
        }),
    )
    .unwrap();

    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let mut stream = llm_stream_call_execute(
            LlmStreamCallExecuteParams::builder()
                .name("streaming-null-fallback-null")
                .request(request())
                .func(Arc::new(|_request| {
                    Box::pin(async { Ok(LlmJsonStream::new(tokio_stream::empty())) })
                }))
                .collector(Box::new(|_chunk| Ok(())))
                .finalizer(Box::new(|| Json::Null))
                .data(secret_response())
                .response_codec(Arc::new(OpenAIChatCodec))
                .build(),
        )
        .await
        .unwrap();
        while let Some(chunk) = stream.next().await {
            chunk.unwrap();
        }
    });
    assert!(deregister_llm_sanitize_response_guardrail("streaming-null-fallback-null").unwrap());

    register_llm_sanitize_response_guardrail(
        "streaming-null-fallback-redacted",
        1,
        Arc::new(|_response, _context| Box::pin(async { Ok(Some(redacted_response())) })),
    )
    .unwrap();
    runtime.block_on(async {
        let mut stream = llm_stream_call_execute(
            LlmStreamCallExecuteParams::builder()
                .name("streaming-null-fallback-redacted")
                .request(request())
                .func(Arc::new(|_request| {
                    Box::pin(async { Ok(LlmJsonStream::new(tokio_stream::empty())) })
                }))
                .collector(Box::new(|_chunk| Ok(())))
                .finalizer(Box::new(|| Json::Null))
                .data(secret_response())
                .response_codec(Arc::new(OpenAIChatCodec))
                .build(),
        )
        .await
        .unwrap();
        while let Some(chunk) = stream.next().await {
            chunk.unwrap();
        }
    });
    assert!(
        deregister_llm_sanitize_response_guardrail("streaming-null-fallback-redacted").unwrap()
    );

    runtime.block_on(async {
        let mut stream = llm_stream_call_execute(
            LlmStreamCallExecuteParams::builder()
                .name("streaming-null-without-fallback")
                .request(request())
                .func(Arc::new(|_request| {
                    Box::pin(async { Ok(LlmJsonStream::new(tokio_stream::empty())) })
                }))
                .collector(Box::new(|_chunk| Ok(())))
                .finalizer(Box::new(|| Json::Null))
                .build(),
        )
        .await
        .unwrap();
        while let Some(chunk) = stream.next().await {
            chunk.unwrap();
        }
    });

    flush_subscribers().unwrap();
    let captured = events.lock().unwrap();
    assert_eq!(*seen.lock().unwrap(), vec![secret_response()]);
    assert_eq!(captured.len(), 3);
    assert_eq!(captured[0].output(), Some(&Json::Null));
    assert!(captured[0].annotated_response().is_none());
    assert_eq!(captured[1].output(), Some(&redacted_response()));
    assert_eq!(
        captured[1].annotated_response().unwrap().message,
        Some(MessageContent::Text("[REDACTED]".to_string()))
    );
    assert!(captured[2].output().is_none());
    assert!(captured[2].annotated_response().is_none());
    assert!(
        captured
            .iter()
            .all(|event| !serde_json::to_string(event).unwrap().contains("SECRET"))
    );

    assert!(deregister_subscriber("streaming-null-fallback").unwrap());
}

#[test]
fn managed_stream_records_time_to_first_chunk_on_the_end_event() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = Arc::clone(&events);
    register_subscriber(
        "stream-time-to-first-chunk",
        Arc::new(move |event| {
            if event.scope_category() == Some(ScopeCategory::End) {
                captured.lock().unwrap().push(event.clone());
            }
        }),
    )
    .unwrap();

    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let mut stream = llm_stream_call_execute(
            LlmStreamCallExecuteParams::builder()
                .name("openai.chat.completions")
                .request(request())
                .func(Arc::new(|_request| {
                    Box::pin(async {
                        Ok(LlmJsonStream::new(tokio_stream::iter(vec![Ok::<
                            Json,
                            FlowError,
                        >(
                            json!({"choices": []}),
                        )])))
                    })
                }))
                .collector(Box::new(|_chunk| Ok(())))
                .finalizer(Box::new(|| Json::Null))
                .build(),
        )
        .await
        .unwrap();
        while let Some(chunk) = stream.next().await {
            chunk.unwrap();
        }
    });

    flush_subscribers().unwrap();
    let end_events = events.lock().unwrap();
    assert_eq!(end_events.len(), 1);
    let value = end_events[0]
        .time_to_first_chunk()
        .expect("the first received stream chunk should produce a measurement");
    assert!(value.is_finite() && value >= 0.0);

    assert!(deregister_subscriber("stream-time-to-first-chunk").unwrap());
}

#[test]
fn managed_stream_omits_time_to_first_chunk_without_a_successful_chunk() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = Arc::clone(&events);
    register_subscriber(
        "stream-without-first-chunk",
        Arc::new(move |event| {
            if event.scope_category() == Some(ScopeCategory::End) {
                captured.lock().unwrap().push(event.clone());
            }
        }),
    )
    .unwrap();

    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let mut empty_stream = llm_stream_call_execute(
            LlmStreamCallExecuteParams::builder()
                .name("empty-stream")
                .request(request())
                .func(Arc::new(|_request| {
                    Box::pin(async { Ok(LlmJsonStream::new(tokio_stream::empty())) })
                }))
                .collector(Box::new(|_chunk| Ok(())))
                .finalizer(Box::new(|| Json::Null))
                .build(),
        )
        .await
        .unwrap();
        assert!(empty_stream.next().await.is_none());

        let mut error_stream = llm_stream_call_execute(
            LlmStreamCallExecuteParams::builder()
                .name("error-stream")
                .request(request())
                .func(Arc::new(|_request| {
                    Box::pin(async {
                        Ok(LlmJsonStream::new(tokio_stream::iter(vec![Err::<
                            Json,
                            FlowError,
                        >(
                            FlowError::Internal("first poll failed".into()),
                        )])))
                    })
                }))
                .collector(Box::new(|_chunk| Ok(())))
                .finalizer(Box::new(|| Json::Null))
                .build(),
        )
        .await
        .unwrap();
        assert!(
            error_stream
                .next()
                .await
                .expect("terminal error item")
                .is_err()
        );
    });

    flush_subscribers().unwrap();
    let end_events = events.lock().unwrap();
    assert_eq!(end_events.len(), 2);
    assert!(
        end_events
            .iter()
            .all(|event| event.time_to_first_chunk().is_none())
    );

    assert!(deregister_subscriber("stream-without-first-chunk").unwrap());
}

#[test]
fn freshness_culls_annotations_and_repeated_compactions_are_idempotent() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    let raw_request = multi_turn_request();
    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "freshness-culling",
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();

    let emit = |name| {
        llm_call(
            LlmCallParams::builder()
                .name(name)
                .request(&raw_request)
                .annotated_request(multi_turn_annotation())
                .build(),
        )
        .unwrap();
    };
    emit("fresh-start");
    emit("stale-start");
    // PreCompact and PostCompact both normalize to this canonical mark.
    emit_compaction();
    emit_compaction();
    emit("post-compaction-start");
    emit("post-compaction-stale");

    flush_subscribers().unwrap();
    assert!(deregister_subscriber("freshness-culling").unwrap());
    let starts = events
        .lock()
        .unwrap()
        .iter()
        .filter(|event| event.scope_category() == Some(ScopeCategory::Start))
        .map(|event| {
            assert_eq!(event.input().unwrap()["content"], raw_request.content);
            (
                event.name().to_string(),
                event.annotated_request().unwrap().messages.clone(),
            )
        })
        .collect::<Vec<_>>();
    assert_eq!(starts[0].0, "fresh-start");
    assert_eq!(starts[0].1.len(), 4);
    assert_eq!(starts[1].0, "stale-start");
    assert_eq!(starts[1].1.len(), 2);
    assert!(matches!(starts[1].1[0], Message::System { .. }));
    assert!(matches!(starts[1].1[1], Message::User { .. }));
    assert_eq!(starts[2].0, "post-compaction-start");
    assert_eq!(starts[2].1.len(), 4);
    assert_eq!(starts[3].0, "post-compaction-stale");
    assert_eq!(starts[3].1.len(), 2);
}

#[test]
fn full_payload_policy_preserves_complete_repeated_request_history() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());
    global_context()
        .write()
        .unwrap()
        .observability_full_payloads_enabled = true;

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "full-payloads",
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();

    let request = multi_turn_request();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        for name in ["full-payload-first", "full-payload-repeated"] {
            llm_call_execute(
                LlmCallExecuteParams::builder()
                    .name(name)
                    .request(request.clone())
                    .func(Arc::new(|_| Box::pin(async { Ok(json!({"done": true})) })))
                    .codec(Arc::new(OpenAIChatCodec))
                    .build(),
            )
            .await
            .unwrap();
        }
    });
    llm_call(
        LlmCallParams::builder()
            .name("full-payload-manual")
            .request(&request)
            .annotated_request(multi_turn_annotation())
            .build(),
    )
    .unwrap();

    flush_subscribers().unwrap();
    assert!(deregister_subscriber("full-payloads").unwrap());
    global_context()
        .write()
        .unwrap()
        .observability_full_payloads_enabled = false;

    let events = events.lock().unwrap();
    for name in [
        "full-payload-first",
        "full-payload-repeated",
        "full-payload-manual",
    ] {
        let start = events
            .iter()
            .find(|event| {
                event.name() == name && event.scope_category() == Some(ScopeCategory::Start)
            })
            .unwrap_or_else(|| panic!("missing LLM start event {name}"));
        assert_eq!(
            start.input().unwrap()["content"]["messages"]
                .as_array()
                .unwrap()
                .len(),
            4
        );
        assert_eq!(start.annotated_request().unwrap().messages.len(), 4);
    }
}

#[test]
fn request_projection_handles_history_edge_cases() {
    let project = |messages: Json| {
        let annotated: AnnotatedLlmRequest =
            serde_json::from_value(json!({"messages": messages})).unwrap();
        let mut annotated = Some(Arc::new(annotated));
        let mut request = LlmRequest {
            headers: serde_json::Map::new(),
            content: Json::Null,
        };
        project_llm_request_to_current_user_turn(&mut request, &mut annotated, None);
        annotated.unwrap().messages.clone()
    };

    assert!(project(json!([])).is_empty());

    let no_user = project(json!([
        {"role": "assistant", "content": "tool request"},
        {"role": "tool", "tool_call_id": "call-1", "content": "tool result"}
    ]));
    assert_eq!(no_user.len(), 1);
    assert!(matches!(no_user[0], Message::Tool { .. }));

    let instructions_only = project(json!([
        {"role": "system", "content": "first instruction"},
        {"role": "system", "content": "second instruction"}
    ]));
    assert_eq!(instructions_only.len(), 2);
    assert!(
        instructions_only
            .iter()
            .all(|message| matches!(message, Message::System { .. }))
    );

    let current_turn = project(json!([
        {"role": "system", "content": "instructions"},
        {"role": "user", "content": "earlier question"},
        {"role": "assistant", "content": "earlier answer"},
        {"role": "user", "content": "latest question"},
        {"role": "assistant", "content": null, "tool_calls": [{
            "id": "call-1",
            "type": "function",
            "function": {"name": "search", "arguments": "{}"}
        }]},
        {"role": "tool", "tool_call_id": "call-1", "content": "latest result"}
    ]));
    assert_eq!(current_turn.len(), 4);
    assert!(matches!(current_turn[0], Message::System { .. }));
    assert!(matches!(current_turn[1], Message::User { .. }));
    assert!(matches!(current_turn[2], Message::Assistant { .. }));
    assert!(matches!(current_turn[3], Message::Tool { .. }));

    let original = Arc::new(
        serde_json::from_value::<AnnotatedLlmRequest>(json!({
            "messages": [{"role": "system", "content": "instructions"}]
        }))
        .unwrap(),
    );
    let mut annotated = Some(original.clone());
    let mut request = LlmRequest {
        headers: serde_json::Map::new(),
        content: Json::Null,
    };
    project_llm_request_to_current_user_turn(&mut request, &mut annotated, Some(&OpenAIChatCodec));
    assert!(Arc::ptr_eq(annotated.as_ref().unwrap(), &original));
}

#[test]
fn managed_and_streaming_calls_cull_event_inputs_and_annotations_with_real_codec() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "managed-streaming-freshness",
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();

    let request = multi_turn_request();
    let codec: Arc<dyn LlmCodec> = Arc::new(OpenAIChatCodec);
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        for name in ["managed-fresh", "managed-stale"] {
            let response = llm_call_execute(
                LlmCallExecuteParams::builder()
                    .name(name)
                    .request(request.clone())
                    .func(Arc::new(|request| {
                        Box::pin(async move {
                            Ok(json!({
                                "provider_message_count": request.content["messages"]
                                    .as_array()
                                    .unwrap()
                                    .len()
                            }))
                        })
                    }))
                    .codec(codec.clone())
                    .build(),
            )
            .await
            .unwrap();
            assert_eq!(response["provider_message_count"], 4);
        }

        emit_compaction();
        for name in ["stream-fresh", "stream-stale"] {
            let mut stream = llm_stream_call_execute(
                LlmStreamCallExecuteParams::builder()
                    .name(name)
                    .request(request.clone())
                    .func(Arc::new(|request| {
                        Box::pin(async move {
                            assert_eq!(request.content["messages"].as_array().unwrap().len(), 4);
                            Ok(LlmJsonStream::new(tokio_stream::iter(vec![Ok(json!({
                                "chunk": true
                            }))])))
                        })
                    }))
                    .collector(Box::new(|_| Ok(())))
                    .finalizer(Box::new(|| json!({"done": true})))
                    .codec(codec.clone())
                    .build(),
            )
            .await
            .unwrap();
            while let Some(chunk) = stream.next().await {
                chunk.unwrap();
            }
        }
    });

    flush_subscribers().unwrap();
    assert!(deregister_subscriber("managed-streaming-freshness").unwrap());
    let events = events.lock().unwrap();
    for (name, expected_messages) in [
        ("managed-fresh", 4),
        ("managed-stale", 2),
        ("stream-fresh", 4),
        ("stream-stale", 2),
    ] {
        let start = events
            .iter()
            .find(|event| {
                event.name() == name && event.scope_category() == Some(ScopeCategory::Start)
            })
            .unwrap_or_else(|| panic!("missing LLM start event {name}"));
        assert_eq!(
            start.input().unwrap()["content"]["messages"]
                .as_array()
                .unwrap()
                .len(),
            expected_messages,
            "unexpected raw event history for {name}"
        );
        assert_eq!(
            start.annotated_request().unwrap().messages.len(),
            expected_messages,
            "unexpected annotation history for {name}"
        );
    }
}

#[test]
fn projection_encode_failures_do_not_block_managed_or_streaming_calls() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "projection-encode-failure",
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();

    let projection_attempts = Arc::new(AtomicUsize::new(0));
    let codec: Arc<dyn LlmCodec> = Arc::new(ProjectionFailingCodec {
        projection_attempts: projection_attempts.clone(),
    });
    let request = multi_turn_request();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        for name in ["managed-encode-fresh", "managed-encode-stale"] {
            let response = llm_call_execute(
                LlmCallExecuteParams::builder()
                    .name(name)
                    .request(request.clone())
                    .func(Arc::new(|request| {
                        Box::pin(async move {
                            Ok(json!({
                                "provider_message_count": request.content["messages"]
                                    .as_array()
                                    .unwrap()
                                    .len()
                            }))
                        })
                    }))
                    .codec(codec.clone())
                    .build(),
            )
            .await
            .unwrap();
            assert_eq!(response["provider_message_count"], 4);
        }

        emit_compaction();
        for name in ["stream-encode-fresh", "stream-encode-stale"] {
            let mut stream = llm_stream_call_execute(
                LlmStreamCallExecuteParams::builder()
                    .name(name)
                    .request(request.clone())
                    .func(Arc::new(|request| {
                        Box::pin(async move {
                            assert_eq!(request.content["messages"].as_array().unwrap().len(), 4);
                            Ok(LlmJsonStream::new(tokio_stream::iter(vec![Ok(json!({
                                "chunk": true
                            }))])))
                        })
                    }))
                    .collector(Box::new(|_| Ok(())))
                    .finalizer(Box::new(|| json!({"done": true})))
                    .codec(codec.clone())
                    .build(),
            )
            .await
            .unwrap();
            while let Some(chunk) = stream.next().await {
                chunk.unwrap();
            }
        }
    });

    flush_subscribers().unwrap();
    assert_eq!(projection_attempts.load(Ordering::Relaxed), 2);
    assert!(deregister_subscriber("projection-encode-failure").unwrap());
    let events = events.lock().unwrap();
    for name in [
        "managed-encode-fresh",
        "managed-encode-stale",
        "stream-encode-fresh",
        "stream-encode-stale",
    ] {
        let start = events
            .iter()
            .find(|event| {
                event.name() == name && event.scope_category() == Some(ScopeCategory::Start)
            })
            .unwrap_or_else(|| panic!("missing LLM start event {name}"));
        assert_eq!(
            start.input().unwrap()["content"]["messages"]
                .as_array()
                .unwrap()
                .len(),
            4,
            "encode failure should preserve the full event input for {name}"
        );
        assert_eq!(
            start.annotated_request().unwrap().messages.len(),
            4,
            "encode failure should preserve the full annotation for {name}"
        );
    }
}

#[test]
fn nested_agents_track_freshness_independently_end_to_end() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "nested-agent-freshness",
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();

    let request = multi_turn_request();
    let emit = |name| {
        llm_call(
            LlmCallParams::builder()
                .name(name)
                .request(&request)
                .annotated_request(multi_turn_annotation())
                .build(),
        )
        .unwrap();
    };

    let parent = push_scope(
        PushScopeParams::builder()
            .name("parent-agent")
            .scope_type(ScopeType::Agent)
            .build(),
    )
    .unwrap();
    emit("parent-fresh");
    emit("parent-stale");

    let child = push_scope(
        PushScopeParams::builder()
            .name("child-agent")
            .scope_type(ScopeType::Agent)
            .build(),
    )
    .unwrap();
    emit("child-fresh");
    emit("child-stale");
    emit_compaction();
    emit_compaction();
    emit("child-after-compaction");
    emit("child-after-compaction-stale");
    pop_scope(PopScopeParams::builder().handle_uuid(&child.uuid).build()).unwrap();

    emit("parent-after-child-compaction");
    emit_compaction();
    emit("parent-after-compaction");
    pop_scope(PopScopeParams::builder().handle_uuid(&parent.uuid).build()).unwrap();

    flush_subscribers().unwrap();
    assert!(deregister_subscriber("nested-agent-freshness").unwrap());
    let events = events.lock().unwrap();
    for (name, expected_messages) in [
        ("parent-fresh", 4),
        ("parent-stale", 2),
        ("child-fresh", 4),
        ("child-stale", 2),
        ("child-after-compaction", 4),
        ("child-after-compaction-stale", 2),
        ("parent-after-child-compaction", 2),
        ("parent-after-compaction", 4),
    ] {
        let start = events
            .iter()
            .find(|event| {
                event.name() == name && event.scope_category() == Some(ScopeCategory::Start)
            })
            .unwrap_or_else(|| panic!("missing LLM start event {name}"));
        assert_eq!(
            start.annotated_request().unwrap().messages.len(),
            expected_messages,
            "unexpected annotation history for {name}"
        );
    }
}

#[test]
fn non_agent_scopes_share_the_implicit_root_freshness_budget() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "implicit-root-freshness",
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();

    let request = multi_turn_request();
    for (scope_name, scope_type, event_name) in [
        ("request-a", ScopeType::Custom, "root-fresh"),
        ("request-b", ScopeType::Function, "root-stale"),
    ] {
        let scope = push_scope(
            PushScopeParams::builder()
                .name(scope_name)
                .scope_type(scope_type)
                .build(),
        )
        .unwrap();
        llm_call(
            LlmCallParams::builder()
                .name(event_name)
                .request(&request)
                .annotated_request(multi_turn_annotation())
                .build(),
        )
        .unwrap();
        pop_scope(PopScopeParams::builder().handle_uuid(&scope.uuid).build()).unwrap();
    }

    flush_subscribers().unwrap();
    assert!(deregister_subscriber("implicit-root-freshness").unwrap());
    let events = events.lock().unwrap();
    for (name, expected_messages) in [("root-fresh", 4), ("root-stale", 2)] {
        let start = events
            .iter()
            .find(|event| {
                event.name() == name && event.scope_category() == Some(ScopeCategory::Start)
            })
            .unwrap_or_else(|| panic!("missing LLM start event {name}"));
        assert_eq!(
            start.annotated_request().unwrap().messages.len(),
            expected_messages,
            "non-agent scopes should inherit the implicit root freshness for {name}"
        );
    }
}

#[test]
fn concurrent_starts_consume_freshness_exactly_once_without_ordering() {
    let _guard = lock_global_runtime();
    reset_global();

    let shared_stack = create_scope_stack();
    set_thread_scope_stack(shared_stack.clone());
    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "concurrent-freshness",
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();

    let barrier = Arc::new(Barrier::new(3));
    let mut workers = Vec::new();
    for name in ["concurrent-a", "concurrent-b"] {
        let stack = shared_stack.clone();
        let barrier = barrier.clone();
        workers.push(std::thread::spawn(move || {
            set_thread_scope_stack(stack);
            barrier.wait();
            let request = multi_turn_request();
            llm_call(
                LlmCallParams::builder()
                    .name(name)
                    .request(&request)
                    .annotated_request(multi_turn_annotation())
                    .build(),
            )
            .unwrap();
        }));
    }
    barrier.wait();
    for worker in workers {
        worker.join().unwrap();
    }

    flush_subscribers().unwrap();
    assert!(deregister_subscriber("concurrent-freshness").unwrap());
    let events = events.lock().unwrap();
    let mut history_lengths = events
        .iter()
        .filter(|event| {
            event.name().starts_with("concurrent-")
                && event.scope_category() == Some(ScopeCategory::Start)
        })
        .map(|event| event.annotated_request().unwrap().messages.len())
        .collect::<Vec<_>>();
    history_lengths.sort_unstable();
    assert_eq!(history_lengths, vec![2, 4]);
}

#[test]
fn rejected_optimization_mark_queue_keeps_cursor_and_summary_evidence() {
    let _guard = lock_global_runtime();
    reset_global();

    let handle = LlmHandle::builder().name("queue-rejection-test").build();
    assert!(
        handle
            .optimization_recorder
            .record(LlmOptimizationContribution::new("test", "queue_rejection"))
    );
    emit_optimization_marks_with(&handle, &[], Some, |_event, _subscribers| false);
    assert_eq!(handle.optimization_recorder.unemitted().len(), 1);

    let summary = finalize_optimization_summary(
        &handle.optimization_recorder,
        None,
        None,
        &PricingResolver::default(),
    )
    .expect("queue rejection must not discard close-time evidence");
    assert_eq!(summary.contributions.len(), 1);
    assert_eq!(summary.contributions[0].producer, "test");
}

#[test]
fn unavailable_runtime_owner_skips_optimization_mark_delivery() {
    let _guard = lock_global_runtime();
    reset_global();
    crate::shared_runtime::initialize_shared_runtime_binding("python").unwrap();
    let owner = format!(
        "pid={};binding=rust;version={}",
        std::process::id(),
        env!("CARGO_PKG_VERSION").split('.').next().unwrap()
    );
    // SAFETY: The runtime-owner test mutex serializes this process-global test variable.
    unsafe { std::env::set_var("NEMO_RELAY_RUNTIME_OWNER", owner) };

    let handle = LlmHandle::builder().name("owner-unavailable").build();
    assert!(
        handle
            .optimization_recorder
            .record(LlmOptimizationContribution::new(
                "test",
                "owner_unavailable"
            ))
    );
    emit_optimization_marks_with(&handle, &[], Some, |_event, _subscribers| {
        panic!("an unavailable runtime owner must skip mark delivery")
    });
    assert_eq!(handle.optimization_recorder.unemitted().len(), 1);

    reset_global();
}

#[test]
fn unavailable_mark_sanitizer_does_not_acknowledge_the_delivery_cursor() {
    let _guard = lock_global_runtime();
    reset_global();

    let handle = LlmHandle::builder().name("sanitizer-unavailable").build();
    assert!(
        handle
            .optimization_recorder
            .record(LlmOptimizationContribution::new("test", "sanitize_retry"))
    );
    handle.optimization_recorder.close_for_finalization(None);
    emit_optimization_marks_with(
        &handle,
        &[],
        |_event| None,
        |_event, _subscribers| panic!("unavailable sanitization must not enqueue"),
    );
    assert_eq!(handle.optimization_recorder.unemitted().len(), 1);

    emit_optimization_marks_with(&handle, &[], Some, |_event, _subscribers| true);
    assert!(handle.optimization_recorder.unemitted().is_empty());
}

#[test]
fn manual_optimization_mark_snapshot_failure_publishes_fail_open() {
    let _guard = lock_global_runtime();
    reset_global();
    let scope_stack = create_scope_stack();
    set_thread_scope_stack(scope_stack.clone());
    let handle = LlmHandle::builder().name("poisoned-mark-snapshot").build();
    assert!(
        handle
            .optimization_recorder
            .record(LlmOptimizationContribution::new(
                "test",
                "snapshot_fail_open"
            ))
    );
    std::thread::spawn(move || {
        let _guard = scope_stack.write().unwrap();
        panic!("poison the captured scope stack");
    })
    .join()
    .unwrap_err();

    let events = Arc::new(Mutex::new(Vec::new()));
    let captured = events.clone();
    let subscribers = vec![Arc::new(move |event: &Event| {
        captured.lock().unwrap().push(event.clone());
    }) as crate::api::runtime::EventSubscriberFn];
    enqueue_optimization_marks(&handle, &subscribers);
    flush_subscribers().unwrap();

    assert_eq!(events.lock().unwrap().len(), 1);
    assert!(handle.optimization_recorder.unemitted().is_empty());
    set_thread_scope_stack(create_scope_stack());
}

#[test]
fn close_boundary_freezes_identical_mark_and_summary_contributions() {
    let _guard = lock_global_runtime();
    reset_global();

    let handle = LlmHandle::builder().name("close-boundary").build();
    assert!(
        handle
            .optimization_recorder
            .record(LlmOptimizationContribution::new(
                "accepted",
                "close_boundary"
            ))
    );
    assert!(handle.optimization_recorder.close_for_finalization(None));
    assert!(
        !handle
            .optimization_recorder
            .record(LlmOptimizationContribution::new("late", "close_boundary"))
    );

    let mut marks = Vec::new();
    emit_optimization_marks_with(&handle, &[], Some, |event, _subscribers| {
        marks.push(event.clone());
        true
    });
    let summary = finalize_optimization_summary(
        &handle.optimization_recorder,
        None,
        None,
        &PricingResolver::default(),
    )
    .unwrap();
    assert_eq!(marks.len(), 1);
    assert_eq!(summary.contributions.len(), 1);
    assert_eq!(marks[0].data().unwrap()["producer"], "accepted");
    assert_eq!(
        marks[0].data().unwrap()["id"],
        json!(summary.contributions[0].id.unwrap())
    );
}

#[test]
fn failed_managed_calls_sanitize_fallback_end_data() {
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = Arc::clone(&events);
    register_subscriber(
        "failed-managed-call-sanitization",
        Arc::new(move |event| {
            if event.scope_category() == Some(ScopeCategory::End) {
                captured.lock().unwrap().push(event.clone());
            }
        }),
    )
    .unwrap();

    let seen = Arc::new(Mutex::new(Vec::new()));
    let sanitizer_inputs = Arc::clone(&seen);
    register_llm_sanitize_response_guardrail(
        "failed-managed-call-sanitization",
        1,
        Arc::new(move |response, context| {
            let codec = context.codec().clone();
            let sanitizer_inputs = Arc::clone(&sanitizer_inputs);
            Box::pin(async move {
                sanitizer_inputs.lock().unwrap().push((response, codec));
                Ok(Some(redacted_response()))
            })
        }),
    )
    .unwrap();

    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let buffered_error = llm_call_execute(
            LlmCallExecuteParams::builder()
                .name("failed-buffered-call")
                .request(request())
                .func(Arc::new(|_request| {
                    Box::pin(async { Err(FlowError::Internal("buffered boom".to_string())) })
                }))
                .data(secret_response())
                .response_codec(Arc::new(OpenAIChatCodec))
                .build(),
        )
        .await
        .unwrap_err();
        assert!(buffered_error.to_string().contains("buffered boom"));

        let stream_error = match llm_stream_call_execute(
            LlmStreamCallExecuteParams::builder()
                .name("failed-stream-call")
                .request(request())
                .func(Arc::new(|_request| {
                    Box::pin(async { Err(FlowError::Internal("stream setup boom".to_string())) })
                }))
                .collector(Box::new(|_chunk| Ok(())))
                .finalizer(Box::new(|| Json::Null))
                .data(secret_response())
                .response_codec(Arc::new(OpenAIChatCodec))
                .build(),
        )
        .await
        {
            Ok(_) => panic!("stream setup should fail"),
            Err(error) => error,
        };
        assert!(stream_error.to_string().contains("stream setup boom"));
    });

    flush_subscribers().unwrap();
    assert!(
        deregister_llm_sanitize_response_guardrail("failed-managed-call-sanitization").unwrap()
    );
    assert!(deregister_subscriber("failed-managed-call-sanitization").unwrap());

    let seen = seen.lock().unwrap();
    assert_eq!(seen.len(), 2);
    assert!(seen.iter().all(|(response, codec)| {
        response == &secret_response()
            && codec == &LlmCodecIdentity::BuiltIn(BuiltinLlmCodec::OpenAiChat)
    }));

    let events = events.lock().unwrap();
    assert_eq!(events.len(), 2);
    assert!(events.iter().all(|event| {
        event.output() == Some(&redacted_response())
            && event.annotated_response().is_none()
            && !serde_json::to_string(event).unwrap().contains("SECRET")
    }));
}

#[test]
fn manual_llm_call_end_preserves_explicit_error_metadata() {
    let _guard = lock_global_runtime();
    reset_global();

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "manual-llm-error-status",
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();
    let handle = llm_call(
        LlmCallParams::builder()
            .name("manual-error")
            .request(&request())
            .metadata(json!({"otel.status_description": "stale at call start"}))
            .build(),
    )
    .unwrap();
    let metadata = json!({
        "otel.status_code": "ERROR",
        "otel.status_description": "provider timed out",
        "error.type": "TimeoutError",
        "request_id": "request-123"
    });
    llm_call_end(
        LlmCallEndParams::builder()
            .handle(&handle)
            .response(Json::Null)
            .metadata(metadata.clone())
            .build(),
    )
    .unwrap();
    flush_subscribers().unwrap();
    deregister_subscriber("manual-llm-error-status").unwrap();

    let events = events.lock().unwrap();
    assert_eq!(events.len(), 2);
    let end = &events[1];
    assert_eq!(end.scope_category(), Some(ScopeCategory::End));
    assert_eq!(end.metadata(), Some(&metadata));
}

#[test]
fn manual_llm_call_end_defaults_to_ok_without_an_error_status() {
    let _guard = lock_global_runtime();
    reset_global();

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "manual-llm-default-status",
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();
    let handle = llm_call(
        LlmCallParams::builder()
            .name("manual-ok")
            .request(&request())
            .metadata(json!({"otel.status_description": "stale at call start"}))
            .build(),
    )
    .unwrap();
    llm_call_end(
        LlmCallEndParams::builder()
            .handle(&handle)
            .response(json!({"text": "hello"}))
            .metadata(json!({"request_id": "request-123", "otel.status_description": "stale"}))
            .build(),
    )
    .unwrap();
    flush_subscribers().unwrap();
    deregister_subscriber("manual-llm-default-status").unwrap();

    let events = events.lock().unwrap();
    let end = events.last().unwrap();
    assert_eq!(
        end.metadata(),
        Some(&json!({"request_id": "request-123", "otel.status_code": "OK"}))
    );
    assert_eq!(end.output(), Some(&json!({"text": "hello"})));
}

#[test]
fn manual_llm_call_end_preserves_unset_for_cancelled_observations() {
    let _guard = lock_global_runtime();
    reset_global();

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "manual-llm-unset-status",
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .unwrap();
    let handle = llm_call(
        LlmCallParams::builder()
            .name("manual-cancelled")
            .request(&request())
            .metadata(json!({"otel.status_description": "stale at call start"}))
            .build(),
    )
    .unwrap();
    llm_call_end(
        LlmCallEndParams::builder()
            .handle(&handle)
            .response(json!({"text": "hello"}))
            .metadata(json!({"request_id": "request-123", "otel.status_code": "UNSET", "otel.status_description": "stale"}))
            .build(),
    )
    .unwrap();
    flush_subscribers().unwrap();
    deregister_subscriber("manual-llm-unset-status").unwrap();

    let events = events.lock().unwrap();
    let end = events.last().unwrap();
    assert_eq!(
        end.metadata(),
        Some(&json!({"request_id": "request-123", "otel.status_code": "UNSET"}))
    );
    assert_eq!(end.output(), Some(&json!({"text": "hello"})));
}

#[test]
fn llm_call_execute_adds_otel_status_metadata_to_end_events() {
    let _guard = lock_global_runtime();
    reset_global();

    let captured_events = Arc::new(Mutex::new(Vec::<(String, Option<Json>)>::new()));
    let subscriber_events = captured_events.clone();
    register_subscriber(
        "llm-status-metadata",
        Arc::new(move |event| {
            if event.scope_category() == Some(ScopeCategory::End) {
                subscriber_events
                    .lock()
                    .unwrap()
                    .push((event.name().to_string(), event.metadata().cloned()));
            }
        }),
    )
    .unwrap();

    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let response = llm_call_execute(
            LlmCallExecuteParams::builder()
                .name("llm-ok")
                .request(request())
                .func(Arc::new(|_request| {
                    Box::pin(async { Ok(json!({"ok": true})) })
                }))
                .metadata(json!({"caller": "llm-ok", "otel.status_code": "USER"}))
                .build(),
        )
        .await
        .unwrap();
        assert_eq!(response, json!({"ok": true}));

        let error = llm_call_execute(
            LlmCallExecuteParams::builder()
                .name("llm-error")
                .request(request())
                .func(Arc::new(|_request| {
                    Box::pin(async { Err(FlowError::application("llm boom", "TicketError")) })
                }))
                .metadata(json!({"caller": "llm-error"}))
                .build(),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("llm boom"));
    });

    flush_subscribers().unwrap();
    assert!(deregister_subscriber("llm-status-metadata").unwrap());

    let events = captured_events.lock().unwrap();
    let metadata_for = |name: &str| {
        events
            .iter()
            .find(|event| event.0 == name)
            .and_then(|event| event.1.as_ref())
            .unwrap_or_else(|| panic!("missing end event metadata for {name}"))
    };

    let success_metadata = metadata_for("llm-ok");
    assert_eq!(success_metadata["caller"], json!("llm-ok"));
    assert_eq!(success_metadata["otel.status_code"], json!("OK"));
    assert!(success_metadata.get("otel.status_description").is_none());

    let error_metadata = metadata_for("llm-error");
    assert_eq!(error_metadata["caller"], json!("llm-error"));
    assert_eq!(error_metadata["otel.status_code"], json!("ERROR"));
    assert_eq!(error_metadata["error.type"], json!("application_error"));
    assert_eq!(error_metadata["exception.type"], json!("TicketError"));
    assert_eq!(error_metadata["otel.status_description"], json!("llm boom"));
}

#[test]
fn llm_stream_call_execute_adds_otel_status_metadata_to_end_events() {
    let _guard = lock_global_runtime();
    reset_global();

    let captured_events = Arc::new(Mutex::new(Vec::<(String, Option<Json>)>::new()));
    let subscriber_events = captured_events.clone();
    register_subscriber(
        "llm-stream-status-metadata",
        Arc::new(move |event| {
            if event.scope_category() == Some(ScopeCategory::End) {
                subscriber_events
                    .lock()
                    .unwrap()
                    .push((event.name().to_string(), event.metadata().cloned()));
            }
        }),
    )
    .unwrap();

    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let mut stream = llm_stream_call_execute(
            LlmStreamCallExecuteParams::builder()
                .name("llm-stream-ok")
                .request(request())
                .func(Arc::new(|_request| {
                    Box::pin(async {
                        Ok(LlmJsonStream::new(tokio_stream::iter(vec![Ok(json!({
                            "chunk": true
                        }))])))
                    })
                }))
                .collector(Box::new(|_chunk| Ok(())))
                .finalizer(Box::new(|| json!({"ok": true})))
                .metadata(json!({"caller": "llm-stream-ok", "otel.status_code": "USER"}))
                .build(),
        )
        .await
        .unwrap();

        while let Some(chunk) = stream.next().await {
            chunk.unwrap();
        }
    });

    flush_subscribers().unwrap();
    assert!(deregister_subscriber("llm-stream-status-metadata").unwrap());

    let events = captured_events.lock().unwrap();
    let success_metadata = events
        .iter()
        .find(|event| event.0 == "llm-stream-ok")
        .and_then(|event| event.1.as_ref())
        .unwrap_or_else(|| panic!("missing stream end event metadata"));
    assert_eq!(success_metadata["caller"], json!("llm-stream-ok"));
    assert_eq!(success_metadata["otel.status_code"], json!("OK"));
    assert!(success_metadata.get("otel.status_description").is_none());
}

#[test]
fn llm_stream_call_execute_adds_otel_error_metadata_to_failed_end_events() {
    let _guard = lock_global_runtime();
    reset_global();

    let captured_events = Arc::new(Mutex::new(Vec::<(String, Option<Json>)>::new()));
    let subscriber_events = captured_events.clone();
    register_subscriber(
        "llm-stream-error-status-metadata",
        Arc::new(move |event| {
            if event.scope_category() == Some(ScopeCategory::End) {
                subscriber_events
                    .lock()
                    .unwrap()
                    .push((event.name().to_string(), event.metadata().cloned()));
            }
        }),
    )
    .unwrap();

    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let mut upstream_error_stream = llm_stream_call_execute(
            LlmStreamCallExecuteParams::builder()
                .name("llm-stream-upstream-error")
                .request(request())
                .func(Arc::new(|_request| {
                    Box::pin(async {
                        Ok(LlmJsonStream::new(tokio_stream::iter(vec![Err(
                            FlowError::Internal("stream boom".to_string()),
                        )])))
                    })
                }))
                .collector(Box::new(|_chunk| Ok(())))
                .finalizer(Box::new(|| json!({"partial": true})))
                .metadata(
                    json!({"caller": "llm-stream-upstream-error", "otel.status_code": "USER"}),
                )
                .build(),
        )
        .await
        .unwrap();
        let upstream_error = upstream_error_stream.next().await.unwrap().unwrap_err();
        assert!(upstream_error.to_string().contains("stream boom"));

        let mut collector_error_stream = llm_stream_call_execute(
            LlmStreamCallExecuteParams::builder()
                .name("llm-stream-collector-error")
                .request(request())
                .func(Arc::new(|_request| {
                    Box::pin(async {
                        Ok(LlmJsonStream::new(tokio_stream::iter(vec![Ok(json!({
                            "chunk": true
                        }))])))
                    })
                }))
                .collector(Box::new(|_chunk| {
                    Err(FlowError::Internal("collector boom".to_string()))
                }))
                .finalizer(Box::new(|| json!({"partial": true})))
                .metadata(
                    json!({"caller": "llm-stream-collector-error", "otel.status_code": "USER"}),
                )
                .build(),
        )
        .await
        .unwrap();
        let collector_error = collector_error_stream.next().await.unwrap().unwrap_err();
        assert!(collector_error.to_string().contains("collector boom"));
    });

    flush_subscribers().unwrap();
    assert!(deregister_subscriber("llm-stream-error-status-metadata").unwrap());

    let events = captured_events.lock().unwrap();
    let metadata_for = |name: &str| {
        events
            .iter()
            .find(|event| event.0 == name)
            .and_then(|event| event.1.as_ref())
            .unwrap_or_else(|| panic!("missing stream end event metadata for {name}"))
    };

    let upstream_error_metadata = metadata_for("llm-stream-upstream-error");
    assert_eq!(
        upstream_error_metadata["caller"],
        json!("llm-stream-upstream-error")
    );
    assert_eq!(upstream_error_metadata["otel.status_code"], json!("ERROR"));
    assert_eq!(
        upstream_error_metadata["error.type"],
        json!("internal_error")
    );
    assert!(
        upstream_error_metadata["otel.status_description"]
            .as_str()
            .unwrap()
            .contains("stream boom")
    );

    let collector_error_metadata = metadata_for("llm-stream-collector-error");
    assert_eq!(
        collector_error_metadata["caller"],
        json!("llm-stream-collector-error")
    );
    assert_eq!(collector_error_metadata["otel.status_code"], json!("ERROR"));
    assert_eq!(
        collector_error_metadata["error.type"],
        json!("internal_error")
    );
    assert!(
        collector_error_metadata["otel.status_description"]
            .as_str()
            .unwrap()
            .contains("collector boom")
    );
}

#[test]
fn responses_history_projection_recognizes_native_user_and_instruction_roles() {
    for with_item_ids in [false, true] {
        let mut system =
            json!({"type": "message", "role": "system", "content": "Keep instructions"});
        let mut developer = json!({"type": "message", "role": "developer", "content": "Keep developer instructions"});
        let mut user = json!({"type": "message", "role": "user", "content": "Current question"});
        if with_item_ids {
            system["id"] = json!("msg-system");
            developer["id"] = json!("msg-developer");
            user["id"] = json!("msg-user");
            user["future_field"] = json!({"preserve": true});
        }
        let call = json!({"type": "custom_tool_call", "id": "ctc-1", "call_id": "call-1", "name": "exec", "input": "text(42)"});
        let output =
            json!({"type": "custom_tool_call_output", "call_id": "call-1", "output": "42"});
        for prior_history in [false, true] {
            let mut input = vec![system.clone(), developer.clone()];
            if prior_history {
                input.extend([
                    json!({"role": "user", "content": "Previous question"}),
                    json!({"role": "assistant", "content": "Previous answer"}),
                ]);
            }
            input.extend([user.clone(), call.clone(), output.clone()]);
            let original = LlmRequest {
                headers: serde_json::Map::new(),
                content: json!({"model": "codex", "input": input}),
            };
            let codec = OpenAIResponsesCodec;
            let mut observable = original.clone();
            let mut annotation = Some(Arc::new(codec.decode(&original).unwrap()));
            project_llm_request_to_current_user_turn(
                &mut observable,
                &mut annotation,
                Some(&codec),
            );
            assert_eq!(annotation.unwrap().messages.len(), 5);
            assert_eq!(
                observable.content["input"],
                json!([system, developer, user, call, output])
            );
            assert_eq!(
                original.content["input"].as_array().unwrap().len(),
                if prior_history { 7 } else { 5 }
            );
        }
    }
}

fn expected_llm_option_stages(
    options: crate::api::execution::ExecutionOptions,
    streaming: bool,
) -> Vec<&'static str> {
    let mut expected_stages = vec![];
    if options.conditional_execution {
        expected_stages.push("conditional");
    }
    if options.request_intercepts {
        expected_stages.push("request");
    }
    if options.execution_intercepts {
        expected_stages.push(if streaming {
            "stream execution"
        } else {
            "unary execution"
        });
    }
    expected_stages.push("callback");
    if streaming {
        expected_stages.extend(["collector", "finalizer"]);
    }
    expected_stages
}

#[test]
fn scope_local_llm_guardrail_registration_metadata_is_added_to_guardrail_scopes() {
    use crate::api::registry::scope_register_llm_conditional_execution_guardrail_with_metadata;
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    let guardrail_metadata = Arc::new(Mutex::new(Vec::<Option<Json>>::new()));
    let captured = guardrail_metadata.clone();
    register_subscriber(
        "llm-guardrail-metadata",
        Arc::new(move |event| {
            if event.name() == "model-policy" {
                captured.lock().unwrap().push(event.metadata().cloned());
            }
        }),
    )
    .unwrap();
    let scope = push_scope(
        PushScopeParams::builder()
            .name("request")
            .scope_type(ScopeType::Agent)
            .build(),
    )
    .unwrap();
    scope_register_llm_conditional_execution_guardrail_with_metadata(
        &scope.uuid,
        "model-policy",
        0,
        Arc::new(|_| Box::pin(async { Ok(Some("model not allowed".to_string())) })),
        Some(json!({"policy.id": "model-policy", "policy.version": 3})),
    )
    .unwrap();

    let error = tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(llm_call_execute(
            LlmCallExecuteParams::builder()
                .name("blocked-llm")
                .request(request())
                .func(Arc::new(|_| panic!("rejected LLM call executed")))
                .build(),
        ))
        .unwrap_err();
    assert!(matches!(error, FlowError::GuardrailRejected(_)));
    pop_scope(PopScopeParams::builder().handle_uuid(&scope.uuid).build()).unwrap();
    flush_subscribers().unwrap();
    assert!(deregister_subscriber("llm-guardrail-metadata").unwrap());

    // The rejected end event keeps the labels next to the runtime's status keys.
    let labels = json!({"policy.id": "model-policy", "policy.version": 3});
    let rejected = json!({
        "policy.id": "model-policy",
        "policy.version": 3,
        "otel.status_code": "ERROR",
        "error.type": "guardrail_rejected",
        (crate::api::event::GUARDRAIL_OUTCOME_METADATA_KEY): crate::api::event::GUARDRAIL_OUTCOME_REJECTED,
    });
    assert_eq!(
        *guardrail_metadata.lock().unwrap(),
        vec![Some(labels), Some(rejected)]
    );
}

#[test]
fn llm_guardrail_registration_metadata_is_validated_on_global_and_scope_local_paths() {
    use crate::api::registry::{
        register_llm_conditional_execution_guardrail_with_metadata,
        scope_register_llm_conditional_execution_guardrail_with_metadata,
    };
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());
    let scope = push_scope(
        PushScopeParams::builder()
            .name("request")
            .scope_type(ScopeType::Agent)
            .build(),
    )
    .unwrap();

    // A non-object value and one key from each reserved group.
    for (metadata, expected) in [
        (json!("model-policy"), "JSON object"),
        (json!({"error.type": "policy"}), "'error.type'"),
        (json!({"agent_kind": "planner"}), "'agent_kind'"),
        (
            json!({"request": {"policy.id": "model-policy"}}),
            "'request'",
        ),
    ] {
        let global = register_llm_conditional_execution_guardrail_with_metadata(
            "model-policy",
            0,
            Arc::new(|_| Box::pin(async { Ok(None) })),
            Some(metadata.clone()),
        )
        .unwrap_err();
        let scope_local = scope_register_llm_conditional_execution_guardrail_with_metadata(
            &scope.uuid,
            "model-policy",
            0,
            Arc::new(|_| Box::pin(async { Ok(None) })),
            Some(metadata.clone()),
        )
        .unwrap_err();
        for error in [global, scope_local] {
            assert!(matches!(error, FlowError::InvalidArgument(_)), "{error}");
            assert!(error.to_string().contains(expected), "{metadata}: {error}");
        }
    }
    pop_scope(PopScopeParams::builder().handle_uuid(&scope.uuid).build()).unwrap();
}

#[test]
fn llm_guardrail_registration_metadata_never_replaces_call_metadata() {
    use crate::api::registry::register_llm_conditional_execution_guardrail_with_metadata;
    let _guard = lock_global_runtime();

    let labels = json!({"policy.id": "model-policy", "policy.version": 3});
    for (call_metadata, expected) in [
        // Call keys win; the labels only add keys the call did not set.
        (
            json!({"policy.id": "from-call", "caller": "support"}),
            json!({"policy.id": "from-call", "policy.version": 3, "caller": "support"}),
        ),
        // Null call metadata counts as absent, so the labels apply.
        (json!(null), labels.clone()),
        // Other non-object call metadata is the caller's payload.
        (json!(["caller-payload"]), json!(["caller-payload"])),
    ] {
        reset_global();
        set_thread_scope_stack(create_scope_stack());
        let guardrail_metadata = Arc::new(Mutex::new(Vec::<Option<Json>>::new()));
        let captured = guardrail_metadata.clone();
        register_subscriber(
            "llm-guardrail-call-payload",
            Arc::new(move |event| {
                if event.name() == "model-policy" {
                    captured.lock().unwrap().push(event.metadata().cloned());
                }
            }),
        )
        .unwrap();
        register_llm_conditional_execution_guardrail_with_metadata(
            "model-policy",
            0,
            Arc::new(|_| Box::pin(async { Ok(None) })),
            Some(labels.clone()),
        )
        .unwrap();

        tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(llm_call_execute(
                LlmCallExecuteParams::builder()
                    .name("allowed-llm")
                    .request(request())
                    .func(Arc::new(|_| Box::pin(async { Ok(json!({"ok": true})) })))
                    .metadata(call_metadata.clone())
                    .build(),
            ))
            .unwrap();
        flush_subscribers().unwrap();
        assert!(deregister_subscriber("llm-guardrail-call-payload").unwrap());

        // Start and end carry the same metadata.
        assert_eq!(
            *guardrail_metadata.lock().unwrap(),
            vec![Some(expected); 2],
            "call metadata {call_metadata}"
        );
    }
}

#[test]
fn llm_guardrail_rejection_and_failure_mark_guardrail_scope_end_as_error() {
    use crate::api::event::{
        GUARDRAIL_OUTCOME_FAILED, GUARDRAIL_OUTCOME_METADATA_KEY, GUARDRAIL_OUTCOME_REJECTED,
    };
    use crate::api::registry::register_llm_conditional_execution_guardrail;
    let _guard = lock_global_runtime();
    reset_global();

    let guardrail_ends = Arc::new(Mutex::new(Vec::<Option<Json>>::new()));
    let captured = guardrail_ends.clone();
    register_subscriber(
        "llm-guardrail-status",
        Arc::new(move |event| {
            if event.name() == "model-policy" && event.scope_category() == Some(ScopeCategory::End)
            {
                captured.lock().unwrap().push(event.metadata().cloned());
            }
        }),
    )
    .unwrap();
    // Reject the managed call, fail on the second call, and reject the stream.
    let calls = Arc::new(AtomicUsize::new(0));
    register_llm_conditional_execution_guardrail(
        "model-policy",
        0,
        Arc::new(move |_| {
            let call = calls.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move {
                match call {
                    1 => Err(FlowError::application(
                        "policy lookup failed",
                        "PolicyError",
                    )),
                    _ => Ok(Some("model not allowed".to_string())),
                }
            })
        }),
    )
    .unwrap();

    let runtime = tokio::runtime::Runtime::new().unwrap();
    for expected_rejection in [true, false] {
        let error = runtime
            .block_on(llm_call_execute(
                LlmCallExecuteParams::builder()
                    .name("blocked-llm")
                    .request(request())
                    .func(Arc::new(|_| panic!("blocked LLM call executed")))
                    .build(),
            ))
            .unwrap_err();
        assert_eq!(
            matches!(error, FlowError::GuardrailRejected(_)),
            expected_rejection
        );
    }
    let stream_error = runtime
        .block_on(execute_openai_stream(
            "blocked-llm-stream",
            Arc::new(|_| panic!("blocked LLM stream executed")),
        ))
        .err()
        .expect("stream rejection");
    assert!(matches!(stream_error, FlowError::GuardrailRejected(_)));
    flush_subscribers().unwrap();
    assert!(deregister_subscriber("llm-guardrail-status").unwrap());

    let rejected = Some(json!({
        "otel.status_code": "ERROR",
        "error.type": "guardrail_rejected",
        (GUARDRAIL_OUTCOME_METADATA_KEY): GUARDRAIL_OUTCOME_REJECTED,
    }));
    let failed = Some(json!({
        "otel.status_code": "ERROR",
        "error.type": "application_error",
        "exception.type": "PolicyError",
        (GUARDRAIL_OUTCOME_METADATA_KEY): GUARDRAIL_OUTCOME_FAILED,
    }));
    assert_eq!(
        *guardrail_ends.lock().unwrap(),
        vec![rejected.clone(), failed, rejected]
    );
}

/// Check stage order, returned values, and lifecycle events for every LLM option combination.
#[test]
fn execution_options_select_llm_stages_and_preserve_results_and_lifecycle() {
    use crate::api::execution::ExecutionOptions;
    use crate::api::llm::LlmRequestInterceptOutcome;
    use crate::api::registry::{
        register_llm_conditional_execution_guardrail, register_llm_request_intercept,
    };

    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());
    let stages = Arc::new(Mutex::new(Vec::new()));
    let seen = stages.clone();
    register_llm_conditional_execution_guardrail(
        "options-check",
        0,
        Arc::new(move |request| {
            let seen = seen.clone();
            Box::pin(async move {
                assert_eq!(request.content, json!({"original": true}));
                seen.lock().unwrap().push("conditional");
                Ok(None)
            })
        }),
    )
    .unwrap();
    let seen = stages.clone();
    register_llm_request_intercept(
        "options-request",
        0,
        false,
        Arc::new(move |_, mut request, annotated| {
            let seen = seen.clone();
            Box::pin(async move {
                seen.lock().unwrap().push("request");
                request.content = json!({"rewritten": true});
                Ok(LlmRequestInterceptOutcome::new(request, annotated))
            })
        }),
    )
    .unwrap();
    let seen = stages.clone();
    register_llm_execution_intercept(
        "options-unary",
        0,
        Arc::new(move |_, request, _, next| {
            let seen = seen.clone();
            Box::pin(async move {
                seen.lock().unwrap().push("unary execution");
                next(request).await
            })
        }),
    )
    .unwrap();
    let seen = stages.clone();
    register_llm_stream_execution_intercept(
        "options-stream",
        0,
        Arc::new(move |_, request, _, next| {
            let seen = seen.clone();
            Box::pin(async move {
                seen.lock().unwrap().push("stream execution");
                next(request).await
            })
        }),
    )
    .unwrap();
    let events = Arc::new(Mutex::new(Vec::new()));
    let captured = events.clone();
    register_subscriber(
        "options-events",
        Arc::new(move |event| {
            if event.name() == "options-llm" {
                captured.lock().unwrap().push(event.scope_category());
            }
        }),
    )
    .unwrap();

    tokio::runtime::Runtime::new().unwrap().block_on(async {
        for streaming in [false, true] {
            for mask in 0..8 {
                let options = ExecutionOptions {
                    conditional_execution: mask & 1 == 0,
                    request_intercepts: mask & 2 == 0,
                    execution_intercepts: mask & 4 == 0,
                };
                let expected_result = if options.request_intercepts {
                    json!({"rewritten": true})
                } else {
                    json!({"original": true})
                };
                stages.lock().unwrap().clear();
                events.lock().unwrap().clear();
                let request = LlmRequest {
                    headers: Default::default(),
                    content: json!({"original": true}),
                };
                let seen = stages.clone();
                if streaming {
                    let collector_stages = stages.clone();
                    let finalizer_stages = stages.clone();
                    let final_response = expected_result.clone();
                    let mut stream = llm_stream_call_execute(
                        LlmStreamCallExecuteParams::builder()
                            .name("options-llm")
                            .request(request)
                            .execution_options(options)
                            .func(Arc::new(move |request| {
                                let seen = seen.clone();
                                Box::pin(async move {
                                    tokio::task::yield_now().await;
                                    seen.lock().unwrap().push("callback");
                                    Ok(LlmJsonStream::new(tokio_stream::iter(vec![Ok(
                                        request.content
                                    )])))
                                })
                            }))
                            .collector(Box::new(move |_| {
                                collector_stages.lock().unwrap().push("collector");
                                Ok(())
                            }))
                            .finalizer(Box::new(move || {
                                finalizer_stages.lock().unwrap().push("finalizer");
                                final_response.clone()
                            }))
                            .build(),
                    )
                    .await
                    .unwrap();
                    assert_eq!(stream.next().await.unwrap().unwrap(), expected_result);
                    assert!(stream.next().await.is_none());
                } else {
                    let result = llm_call_execute(
                        LlmCallExecuteParams::builder()
                            .name("options-llm")
                            .request(request)
                            .execution_options(options)
                            .func(Arc::new(move |request| {
                                let seen = seen.clone();
                                Box::pin(async move {
                                    tokio::task::yield_now().await;
                                    seen.lock().unwrap().push("callback");
                                    Ok(request.content)
                                })
                            }))
                            .build(),
                    )
                    .await
                    .unwrap();
                    assert_eq!(result, expected_result);
                }
                let expected_stages = expected_llm_option_stages(options, streaming);
                assert_eq!(
                    *stages.lock().unwrap(),
                    expected_stages,
                    "streaming={streaming}, mask={mask}"
                );
                flush_subscribers().unwrap();
                assert_eq!(
                    *events.lock().unwrap(),
                    vec![Some(ScopeCategory::Start), Some(ScopeCategory::End)],
                    "streaming={streaming}, mask={mask}"
                );
            }
        }
    });
    reset_global();
}

fn nested(levels: usize) -> Json {
    (1..levels).fold(json!({"leaf": 1}), |value, _| json!({"n": value}))
}

fn assert_nesting_rejected<T: std::fmt::Debug>(result: crate::error::Result<T>) {
    match result {
        Err(FlowError::InvalidArgument(message)) => {
            assert_eq!(message, nemo_relay_types::JSON_DEPTH_EXCEEDED)
        }
        other => panic!("expected a nesting depth error, got {other:?}"),
    }
}

#[test]
fn managed_execution_rejects_json_past_the_nesting_limit() {
    use nemo_relay_types::MAX_JSON_DEPTH;
    let _guard = lock_global_runtime();
    reset_global();
    let execute = |content: Json, response: Json| {
        llm_call_execute(
            LlmCallExecuteParams::builder()
                .name("nested-llm")
                .request(LlmRequest {
                    headers: serde_json::Map::new(),
                    content,
                })
                .func(Arc::new(move |_| {
                    let response = response.clone();
                    Box::pin(async move { Ok(response) })
                }))
                .build(),
        )
    };
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let at_limit = nested(MAX_JSON_DEPTH);
        assert_eq!(
            execute(at_limit.clone(), at_limit.clone()).await.unwrap(),
            at_limit
        );
        let past_limit = nested(MAX_JSON_DEPTH + 1);
        assert_nesting_rejected(execute(past_limit.clone(), json!({})).await);
        assert_nesting_rejected(execute(json!({}), past_limit.clone()).await);

        let mut stream = llm_stream_call_execute(
            LlmStreamCallExecuteParams::builder()
                .name("nested-llm-stream")
                .request(request())
                .func(Arc::new(move |_| {
                    let chunks = vec![Ok(json!({"chunk": 1})), Ok(past_limit.clone())];
                    Box::pin(async move { Ok(LlmJsonStream::new(tokio_stream::iter(chunks))) })
                }))
                .collector(Box::new(|_chunk| Ok(())))
                .finalizer(Box::new(|| json!({"ok": true})))
                .build(),
        )
        .await
        .unwrap();
        assert_eq!(stream.next().await.unwrap().unwrap(), json!({"chunk": 1}));
        assert_nesting_rejected(stream.next().await.unwrap());
        assert!(stream.next().await.is_none());
    });
    flush_subscribers().unwrap();
    reset_global();
}

#[test]
fn manual_lifecycle_rejects_annotations_past_the_nesting_limit() {
    use nemo_relay_types::MAX_JSON_DEPTH;
    let _guard = lock_global_runtime();
    reset_global();
    let request = request();
    let annotated_request = |value: Json| {
        Arc::new(AnnotatedLlmRequest {
            extra: [("nested".to_owned(), value)].into_iter().collect(),
            ..AnnotatedLlmRequest::default()
        })
    };
    let annotated_response = |value: Json| {
        Arc::new(AnnotatedLlmResponse {
            extra: [("nested".to_owned(), value)].into_iter().collect(),
            ..AnnotatedLlmResponse::default()
        })
    };
    let start = |annotation| {
        llm_call(
            LlmCallParams::builder()
                .name("nested-annotation")
                .request(&request)
                .annotated_request(annotation)
                .build(),
        )
    };

    assert_nesting_rejected(start(annotated_request(nested(MAX_JSON_DEPTH + 1))));
    let handle = start(annotated_request(nested(MAX_JSON_DEPTH))).unwrap();
    let end = |annotation| {
        llm_call_end(
            LlmCallEndParams::builder()
                .handle(&handle)
                .response(json!({}))
                .annotated_response(annotation)
                .build(),
        )
    };
    assert_nesting_rejected(end(annotated_response(nested(MAX_JSON_DEPTH + 1))));
    end(annotated_response(nested(MAX_JSON_DEPTH))).unwrap();
    flush_subscribers().unwrap();
    reset_global();
}
