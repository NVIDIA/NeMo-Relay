// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use nemo_relay_codecs::anthropic::{AnthropicMessagesCodec, AnthropicMessagesStreamingCodec};
use nemo_relay_codecs::openai_chat::OpenAIChatStreamingCodec;
use nemo_relay_types::codec::streaming::StreamingCodec;

const REASON: &str = "think FAKE-SECRET-71";
const ANSWER: &str = "answer FAKE-SECRET-72";

fn profile(targets: Json) -> Json {
    json!({"mode":"targeted", "targets":targets,
        "builtin":{"action":"redact","pattern":"FAKE-SECRET-[0-9]+"}})
}

async fn buffered<C: LlmCodec + LlmResponseCodec + 'static>(codec: C, input: Json, response: Json) {
    let codec = Arc::new(codec);
    let returned = llm_call_execute(
        LlmCallExecuteParams::builder()
            .name("reasoning-fixture")
            .request(LlmRequest {
                headers: Default::default(),
                content: input,
            })
            .func(noop_openai_chat_exec_fn(response.clone()))
            .codec(codec.clone())
            .response_codec(codec)
            .build(),
    )
    .await
    .unwrap();
    assert_eq!(returned, response);
}

async fn streaming<C: LlmCodec + LlmResponseCodec + 'static>(
    codec: C,
    stream_codec: impl StreamingCodec,
    chunks: Vec<Json>,
) {
    let codec = Arc::new(codec);
    let source = chunks.clone();
    let mut stream = llm_stream_call_execute(
        LlmStreamCallExecuteParams::builder()
            .name("reasoning-fixture")
            .request(LlmRequest {
                headers: Default::default(),
                content: json!({"model":"test","messages":[]}),
            })
            .func(Arc::new(move |_| {
                let chunks = source.clone();
                Box::pin(async move {
                    Ok(LlmJsonStream::new(futures::stream::iter(
                        chunks.into_iter().map(Ok),
                    )))
                })
            }))
            .collector(stream_codec.collector())
            .finalizer(stream_codec.finalizer())
            .codec(codec.clone())
            .response_codec(codec)
            .build(),
    )
    .await
    .unwrap();
    for expected in chunks {
        assert_eq!(stream.next().await.unwrap().unwrap(), expected);
    }
    assert!(stream.next().await.is_none());
}

pub(super) async fn chat_stream() {
    let chunks = vec![
        json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"role":"assistant","reasoning_content":REASON}}]}),
        json!({"object":"chat.completion.chunk","choices":[{"index":0,"delta":{"content":ANSWER},"finish_reason":"stop"}]}),
    ];
    streaming(OpenAIChatCodec, OpenAIChatStreamingCodec::new(), chunks).await;
}

pub(super) async fn anthropic_stream() {
    let chunks = vec![
        json!({"type":"message_start","message":{"type":"message","role":"assistant","content":[]}}),
        json!({"type":"content_block_start","index":0,"content_block":{"type":"thinking","thinking":""}}),
        json!({"type":"content_block_delta","index":0,"delta":{"type":"thinking_delta","thinking":REASON}}),
        json!({"type":"content_block_stop","index":0}),
        json!({"type":"content_block_start","index":1,"content_block":{"type":"text","text":""}}),
        json!({"type":"content_block_delta","index":1,"delta":{"type":"text_delta","text":ANSWER}}),
        json!({"type":"content_block_stop","index":1}),
        json!({"type":"message_delta","delta":{"stop_reason":"end_turn"}}),
        json!({"type":"message_stop"}),
    ];
    streaming(
        AnthropicMessagesCodec,
        AnthropicMessagesStreamingCodec::new(),
        chunks,
    )
    .await;
}

#[tokio::test]
async fn reasoning_policy_reaches_atof_and_all_otlp_files() {
    let _guard = crate::test_mutex().lock().unwrap();
    let legacy = json!({"mode":"builtin","builtin":{"action":"redact",
        "pattern":"FAKE-SECRET-[0-9]+","target_path_globs":["/message/**"]}});
    let reasoning_only = profile(
        json!([{"document":"llm.response.normalized","globs":["/reasoning_parts/*/text"]}]),
    );
    let both = profile(
        json!([{"document":"llm.response.normalized","globs":["/message/**","/reasoning_parts/*/text"]}]),
    );
    let wire = profile(
        json!([{"document":"llm.response.provider","globs":["/**/reasoning_content","/**/thinking"]}]),
    );
    for (policy, expect_reason, expect_answer) in [
        (legacy, true, false),
        (
            json!({"mode":"builtin","builtin":{"action":"redact","pattern":"FAKE-SECRET-[0-9]+","target_path_globs":["/**"]}}),
            false,
            false,
        ),
        (
            json!({"mode":"builtin","builtin":{"action":"redact","pattern":"FAKE-SECRET-[0-9]+","target_path_globs":["/**/thinking","/**/reasoning_content"]}}),
            false,
            true,
        ),
        (reasoning_only, false, true),
        (both, false, false),
        (wire, false, true),
    ] {
        for fixture in ["chat", "anthropic", "chat_stream", "anthropic_stream"] {
            reset_runtime();
            setup_isolated_thread();
            let tmp = tempfile::tempdir().unwrap();
            let mut config = plugin_config(json!({"profiles":[policy]}));
            let sinks: Vec<_> = ["full","gen_ai","openinference"].iter().map(|name|
                json!({"type":name,"output_directory":tmp.path(),"filename":format!("{name}.jsonl")})
            ).collect();
            config.components.push(PluginComponentSpec { kind:"observability".into(), enabled:true,
                config:json!({"version":4,"enable_full_payloads":true,
                    "atof":{"enabled":true,"sinks":[{"type":"file","output_directory":tmp.path(),"filename":"atof.jsonl"}]},
                    "opentelemetry":{"enabled":true,"file_sinks":sinks}
                }).as_object().unwrap().clone() });
            test_initialize_plugin_host_exact(config).await.unwrap();
            match fixture {
                "chat" => buffered(OpenAIChatCodec, json!({"messages":[]}), json!({"choices":[{
                    "message":{"role":"assistant","content":ANSWER,"reasoning_content":REASON},"finish_reason":"stop"}]})).await,
                "anthropic" => buffered(AnthropicMessagesCodec, json!({"messages":[]}), json!({
                    "type":"message","role":"assistant","stop_reason":"end_turn","content":[
                    {"type":"thinking","thinking":REASON},{"type":"text","text":ANSWER}]})).await,
                "chat_stream" => chat_stream().await,
                _ => anthropic_stream().await,
            }
            crate::api::subscriber::flush_subscribers().unwrap();
            test_close_plugin_host().unwrap();
            for file in ["atof", "full", "gen_ai", "openinference"] {
                let contents =
                    std::fs::read_to_string(tmp.path().join(format!("{file}.jsonl"))).unwrap();
                let context = format!("{fixture}/{file} {policy}");
                assert!(
                    contents.contains("[REDACTED]"),
                    "{context}: no sanitized response"
                );
                assert_eq!(
                    contents.contains("FAKE-SECRET-71"),
                    expect_reason,
                    "{context}: reasoning"
                );
                assert_eq!(
                    contents.contains("FAKE-SECRET-72"),
                    expect_answer,
                    "{context}: answer"
                );
            }
        }
    }
}

fn rule(action: &str, globs: &[&str]) -> CompiledBuiltinBackend {
    CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: action.into(),
            target_path_globs: globs.iter().map(|s| s.to_string()).collect(),
            pattern: (action == "redact").then(|| "FAKE-SECRET-[0-9]+".into()),
            ..Default::default()
        },
        None,
    )
    .unwrap()
}

#[tokio::test]
async fn normalized_reasoning_edits_map_back_to_provider_sources() {
    use nemo_relay_codecs::resolve::ProviderSurface::*;
    use nemo_relay_runtime::codec::response_codec;
    for (surface, body) in [
        (
            OpenAIChat,
            json!({"reasoning":REASON,"choices":[{"message":{"content":ANSWER,"reasoning":REASON,"reasoning_content":REASON},
            "logprobs":{"tokens":[REASON]}}]}),
        ),
        (
            AnthropicMessages,
            json!({"type":"message","content":[{"type":"thinking","thinking":REASON},
            {"type":"text","text":ANSWER},{"type":"thinking","thinking":REASON}]}),
        ),
        (
            OpenAIResponses,
            json!({"reasoning":{"effort":"low"},"output":[{"type":"reasoning","text":REASON,"content":[{"type":"reasoning_text","text":REASON}],
            "summary":[{"type":"summary_text","text":REASON}]},{"type":"message","content":[{"type":"output_text","text":ANSWER}]}]}),
        ),
        (
            GeminiGenerateContent,
            json!({"candidates":[{"content":{"role":"model","parts":[{"thought":true,"text":REASON},{"text":ANSWER}]}}]}),
        ),
        (
            OCIGenAI,
            json!({"chatResponse":{"apiFormat":"COHEREV2","message":{"role":"ASSISTANT",
            "content":[{"type":"THINKING","thinking":REASON},{"type":"TEXT","text":ANSWER}]}}}),
        ),
        (
            OCIGenAI,
            json!({"chatResponse":{"apiFormat":"GENERIC","choices":[{"message":{"role":"ASSISTANT",
            "reasoningContent":REASON,"content":ANSWER},"logprobs":{"tokenLogprobs":[REASON]}}]}}),
        ),
    ] {
        let codec = response_codec(surface);
        let ctx = LlmSanitizeResponseContext::for_response_codec(Some(codec.clone()));
        assert!(
            !codec
                .decode_response(&body)
                .unwrap()
                .reasoning_parts
                .is_empty(),
            "{surface:?}"
        );
        for action in ["redact", "remove"] {
            let callback = crate::builtin::targeted_response(
                Some(rule(action, &["/reasoning_parts/*/text"])),
                None,
            )
            .unwrap();
            let edited = callback(body.clone(), ctx.clone())
                .await
                .unwrap()
                .expect("representable edit");
            assert!(
                !edited.to_string().contains(REASON),
                "{surface:?}: {edited}"
            );
            assert!(edited.to_string().contains(ANSWER));
            if surface == OpenAIResponses {
                assert_eq!(edited["reasoning"], body["reasoning"]);
            }
            let annotation = codec.decode_response(&edited).unwrap();
            assert!(!serde_json::to_string(&annotation).unwrap().contains(REASON));
        }
    }
}

#[tokio::test]
async fn document_overlap_hashes_once_and_unknown_coverage_is_omitted() {
    let ctx = LlmSanitizeResponseContext::for_response_codec(Some(Arc::new(OpenAIChatCodec)));
    let response = json!({"choices":[{"message":{"content":ANSWER,"reasoning_content":REASON}}]});
    let callback = crate::builtin::targeted_response(
        Some(rule("hash", &["/reasoning_parts/*/text"])),
        Some(rule("hash", &["/**/reasoning_content"])),
    )
    .unwrap();
    let edited = callback(response, ctx.clone()).await.unwrap().unwrap();
    assert_eq!(
        edited
            .pointer("/choices/0/message/reasoning_content")
            .unwrap(),
        &json!(crate::builtin::hex_sha256(REASON))
    );
    let multi =
        json!({"choices":[{"message":{"content":ANSWER}},{"message":{"reasoning":REASON}}]});
    assert!(callback(multi, ctx.clone()).await.unwrap().is_none());
    let ambiguous = json!({"choices":[], "output":[{"type":"reasoning","text":REASON}]});
    assert!(callback(ambiguous, ctx.clone()).await.unwrap().is_none());
    let collision = json!({"choices":[{"message":{"reasoning":REASON}}],"reasoning_parts":"provider extension"});
    let annotation = OpenAIChatCodec.decode_response(&collision).unwrap();
    assert_eq!(
        serde_json::to_value(annotation).unwrap()["reasoning_parts"][0]["text"],
        REASON
    );
    assert!(callback(collision, ctx).await.unwrap().is_none());
    let opaque = LlmSanitizeResponseContext::for_response_codec(Some(Arc::new(
        ProjectingWidgetCodec::Success,
    )));
    let custom = json!({"widget":"answer","private_notes":REASON});
    assert!(
        callback(custom.clone(), opaque.clone())
            .await
            .unwrap()
            .is_none()
    );
    let wire =
        crate::builtin::targeted_response(None, Some(rule("remove", &["/private_notes"]))).unwrap();
    assert_eq!(
        wire(custom, opaque).await.unwrap(),
        Some(json!({"widget":"answer"}))
    );
}

#[tokio::test]
async fn provider_request_targets_work_without_codec_and_combine_with_normalized_edits() {
    let wire =
        crate::builtin::targeted_request(None, Some(rule("remove", &["/extension"]))).unwrap();
    let request = LlmRequest {
        headers: Default::default(),
        content: json!({"extension":REASON,"messages":[{"role":"user","content":ANSWER}]}),
    };
    let edited = wire(request.clone(), Default::default())
        .await
        .unwrap()
        .unwrap();
    assert!(edited.content.get("extension").is_none());
    assert_eq!(edited.content["messages"], request.content["messages"]);
    let combined = crate::builtin::targeted_request(
        Some(rule("hash", &["/messages/*/content"])),
        Some(rule("hash", &["/messages/*/content", "/extension"])),
    )
    .unwrap();
    let edited = combined(
        request,
        LlmSanitizeRequestContext::for_request_codec(Some(Arc::new(OpenAIChatCodec))),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(
        edited.content["messages"][0]["content"],
        crate::builtin::hex_sha256(ANSWER)
    );
    assert_eq!(
        edited.content["extension"],
        crate::builtin::hex_sha256(REASON)
    );
}

#[tokio::test]
async fn provider_response_text_edit_invalidates_only_associated_top_level_tokens() {
    use nemo_relay_codecs::openai_responses::OpenAIResponsesCodec;

    let body = json!({
        "output_text": ANSWER,
        "output": [
            {"type": "output_text", "text": ANSWER, "logprobs": [{"token": ANSWER}]},
            {"type": "output_text", "text": "another item", "logprobs": [{"token": "another"}]}
        ]
    });
    assert!(
        OpenAIResponsesCodec
            .decode_response(&body)
            .unwrap()
            .message
            .is_some()
    );
    let ctx = LlmSanitizeResponseContext::for_response_codec(Some(Arc::new(OpenAIResponsesCodec)));
    for (globs, alias) in [
        (&["/output/0/text"][..], ANSWER),
        (&["/output/0/text", "/output_text"][..], "answer [REDACTED]"),
    ] {
        let callback =
            crate::builtin::targeted_response(None, Some(rule("redact", globs))).unwrap();
        let edited = callback(body.clone(), ctx.clone()).await.unwrap().unwrap();
        assert_eq!(edited["output"][0]["text"], "answer [REDACTED]");
        assert!(edited["output"][0].get("logprobs").is_none());
        assert_eq!(edited["output"][1], body["output"][1]);
        assert_eq!(edited["output_text"], alias);
    }
}

#[tokio::test]
async fn chat_response_extension_does_not_hide_root_token_evidence() {
    let body = json!({
        "choices": [
            {"message": {"content": ANSWER}, "logprobs": {"content": [{"token": ANSWER}]}},
            {"message": {"content": "safe"}, "logprobs": {"content": [{"token": "safe"}]}}
        ],
        "chatResponse": {
            "choices": [
                {"message": {"content": REASON}, "logprobs": {"content": [{"token": REASON}]}}
            ]
        }
    });
    let callback = crate::builtin::targeted_response(
        None,
        Some(rule(
            "redact",
            &[
                "/choices/0/message/content",
                "/chatResponse/choices/0/message/content",
            ],
        )),
    )
    .unwrap();
    let edited = callback(body.clone(), Default::default())
        .await
        .unwrap()
        .unwrap();

    assert_eq!(
        edited["choices"][0]["message"]["content"],
        "answer [REDACTED]"
    );
    assert!(edited["choices"][0].get("logprobs").is_none());
    assert_eq!(edited["choices"][1], body["choices"][1]);
    assert_ne!(
        edited["chatResponse"]["choices"][0]["message"]["content"],
        REASON
    );
    assert!(
        edited["chatResponse"]["choices"][0]
            .get("logprobs")
            .is_none()
    );
}

#[tokio::test]
async fn normalized_message_redacts_token_copies_and_rejects_shadowed_fields() {
    use nemo_relay_codecs::resolve::ProviderSurface::*;
    use nemo_relay_runtime::codec::response_codec;
    let callback =
        crate::builtin::targeted_response(Some(rule("redact", &["/message/**"])), None).unwrap();
    for (surface, body) in [
        (
            OpenAIResponses,
            json!({"output":[{"type":"message","role":"assistant",
            "content":[{"type":"output_text","text":ANSWER,"logprobs":[{"token":ANSWER}]}]}]}),
        ),
        (
            GeminiGenerateContent,
            json!({"candidates":[{"content":{"parts":[{"text":ANSWER}]},
            "logprobsResult":{"chosenCandidates":[{"token":ANSWER}]}}]}),
        ),
    ] {
        let ctx = LlmSanitizeResponseContext::for_response_codec(Some(response_codec(surface)));
        let edited = callback(body, ctx)
            .await
            .unwrap()
            .expect("representable text edit");
        assert!(
            !edited.to_string().contains(ANSWER),
            "{surface:?}: {edited}"
        );
        assert!(edited.to_string().contains("[REDACTED]"));
    }
    let ctx = LlmSanitizeResponseContext::for_response_codec(Some(response_codec(OCIGenAI)));
    let shadowed = json!({"apiFormat":"GENERIC","choices":[{"message":{
        "content":ANSWER,"reasoningContent":REASON}}]});
    assert!(callback(shadowed, ctx).await.unwrap().is_none());
}

#[tokio::test]
async fn subsequent_managed_call_receives_the_original_response() {
    let _guard = crate::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();
    let policy = profile(json!([
        {"document":"llm.response.normalized","globs":["/message/**","/reasoning_parts/*/text"]},
        {"document":"llm.request.provider","globs":["/previous/**"]}
    ]));
    test_initialize_plugin_host_exact(plugin_config(policy))
        .await
        .unwrap();
    let events = capture_events("downstream-recording");
    let body = json!({"choices":[{"message":{"role":"assistant","content":ANSWER,"reasoning_content":REASON}}]});
    let codec = Arc::new(OpenAIChatCodec);
    let call = |input, callback| {
        LlmCallExecuteParams::builder()
            .name("chain")
            .request(LlmRequest {
                headers: Default::default(),
                content: input,
            })
            .func(callback)
            .codec(codec.clone())
            .response_codec(codec.clone())
            .build()
    };
    let reply = llm_call_execute(call(
        json!({"messages":[]}),
        noop_openai_chat_exec_fn(body.clone()),
    ))
    .await
    .unwrap();
    let next = llm_call_execute(call(
        json!({"messages":[],"previous":reply}),
        Arc::new(move |request| {
            assert_eq!(request.content["previous"], body);
            Box::pin(async { Ok(json!({"choices":[{"message":{"content":"done"}}]})) })
        }),
    ))
    .await
    .unwrap();
    assert_eq!(next["choices"][0]["message"]["content"], "done");
    let recording = serde_json::to_string(&captured_events_snapshot(&events)).unwrap();
    assert!(recording.contains("[REDACTED]"));
    for secret in ["FAKE-SECRET-71", "FAKE-SECRET-72"] {
        assert!(!recording.contains(secret));
    }
    test_close_plugin_host().unwrap();
}

#[test]
fn document_targets_reject_ambiguous_settings_even_under_warn() {
    let _guard = crate::test_mutex().lock().unwrap();
    reset_runtime();
    let group = json!([{"document":"llm.response.provider","paths":["/private"]}]);
    for (mode, targets, builtin) in [
        ("targeted", json!([]), json!({"action":"remove"})),
        (
            "targeted",
            group.clone(),
            json!({"action":"remove","target_paths":["/private"]}),
        ),
        (
            "targeted",
            group.clone(),
            json!({"preset":"trajectory_context"}),
        ),
        (
            "builtin",
            group.clone(),
            json!({"action":"remove","target_paths":["/private"]}),
        ),
        (
            "targeted",
            json!([{"document":"llm.response.provider"}]),
            json!({"action":"remove"}),
        ),
    ] {
        let report = test_validate_static_plugin_config(&plugin_config(json!({
            "profiles":[{"mode":mode,"targets":targets,"builtin":builtin}],
            "policy":{"unknown_field":"warn","unsupported_value":"warn"}
        })));
        assert!(report.has_errors(), "{mode}: {report:?}");
    }
}

#[tokio::test]
async fn mixed_profile_targets_are_rejected_before_activation() {
    let _guard = crate::test_mutex().lock().unwrap();
    reset_runtime();
    for policy in ["warn", "ignore"] {
        let raw = json!({
            "mode":"targeted",
            "targets":[{"document":"llm.response.provider","paths":["/private"]}],
            "builtin":{"action":"remove"},
            "profiles":[profile(json!([{"document":"llm.request.provider","paths":["/prompt"]}]))],
            "policy":{"unsupported_value":policy}
        });
        let report = test_validate_static_plugin_config(&plugin_config(raw.clone()));
        assert!(
            report.diagnostics.iter().any(|diagnostic| {
                diagnostic.level == DiagnosticLevel::Error
                    && diagnostic.code == "pii_redaction.invalid_targets"
                    && diagnostic.field.as_deref() == Some("targets")
            }),
            "{policy}: {report:?}"
        );

        let mut ctx = HostPluginRegistrationContext::with_namespace("mixed-targets::");
        let error = PiiRedactionPlugin
            .register(raw.as_object().unwrap(), &mut ctx)
            .await
            .expect_err("registration must reject discarded targets");
        assert!(
            error
                .to_string()
                .contains("top-level targets cannot be combined with profiles")
        );
    }
}

#[tokio::test]
async fn targeted_telemetry_rebuilds_supplied_annotations_on_a_clean_body() {
    let _guard = crate::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();
    let policy = profile(json!([
        {"document":"llm.request.provider","paths":["/private_notes"]},
        {"document":"llm.response.normalized","globs":["/reasoning_parts/*/text"]}
    ]));
    test_initialize_plugin_host_exact(plugin_config(policy))
        .await
        .unwrap();
    let captured = capture_events("supplied-annotation");
    let codec = Arc::new(OpenAIChatCodec);
    let request = LlmRequest {
        headers: Default::default(),
        content: json!({"messages":[{"role":"user","content":"hello"}]}),
    };
    let mut supplied = codec.decode(&request).unwrap();
    supplied.extra.insert("private_notes".into(), json!(REASON));
    let handle = llm_call(
        LlmCallParams::builder()
            .name("chat")
            .request(&request)
            .annotated_request(Arc::new(supplied))
            .codec(codec.clone())
            .build(),
    )
    .unwrap();
    let body = json!({"choices":[{"message":{"content":"public"}}]});
    let stale = codec
        .decode_response(
            &json!({"choices":[{"message":{"content":"public","reasoning_content":REASON}}]}),
        )
        .unwrap();
    llm_call_end(
        LlmCallEndParams::builder()
            .handle(&handle)
            .response(body)
            .response_codec(codec)
            .annotated_response(Arc::new(stale))
            .build(),
    )
    .unwrap();
    let events = captured_events_snapshot(&captured);
    assert_eq!(events.len(), 2);
    assert!(events[0].annotated_request().is_some());
    assert_eq!(
        events[1]
            .annotated_response()
            .unwrap()
            .response_text()
            .as_deref(),
        Some("public")
    );
    assert!(!serde_json::to_string(&events).unwrap().contains(REASON));
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn clean_bodies_discard_caller_supplied_request_and_response_annotations() {
    let _guard = crate::test_mutex().lock().unwrap();
    let codec = Arc::new(OpenAIChatCodec);
    let request = LlmRequest {
        headers: Default::default(),
        content: json!({"messages":[{"role":"user","content":"hello"}]}),
    };
    let decoded = codec.decode(&request).unwrap();
    let mut supplied = decoded.clone();
    supplied.extra.insert("private_notes".into(), json!(REASON));
    let body = json!({"choices":[{"message":{"role":"assistant","content":"public"}}]});
    let stale = codec
        .decode_response(&json!({
            "choices":[{"message":{"role":"assistant","content":REASON}}]
        }))
        .unwrap();
    let builtin = |paths: Vec<&str>| {
        json!({"mode":"builtin", "codec":"openai_chat",
        "builtin":{"action":"redact","pattern":REASON,"target_paths":paths}})
    };
    let policies = [
        builtin(vec!["/private_notes", "/message"]),
        builtin(vec![]),
        profile(json!([
            {"document":"llm.request.provider","paths":["/private_notes"]},
            {"document":"llm.response.provider","paths":["/choices/0/message/content"]}
        ])),
    ];
    for policy in policies {
        for active_codec in [true, false] {
            reset_runtime();
            setup_isolated_thread();
            test_initialize_plugin_host_exact(plugin_config(policy.clone()))
                .await
                .unwrap();
            let captured = capture_events("clean-body-supplied");
            let handle = llm_call(
                LlmCallParams::builder()
                    .name("chat")
                    .request(&request)
                    .annotated_request(Arc::new(supplied.clone()))
                    .codec_opt(active_codec.then(|| codec.clone() as Arc<dyn LlmCodec>))
                    .build(),
            )
            .unwrap();
            llm_call_end(
                LlmCallEndParams::builder()
                    .handle(&handle)
                    .response(body.clone())
                    .response_codec_opt(
                        active_codec.then(|| codec.clone() as Arc<dyn LlmResponseCodec>),
                    )
                    .annotated_response(Arc::new(stale.clone()))
                    .build(),
            )
            .unwrap();
            let events = captured_events_snapshot(&captured);
            assert_eq!(events.len(), 2);
            let start = &events[0];
            assert_eq!(start.input().unwrap()["content"], request.content);
            assert!(
                !serde_json::to_string(&events).unwrap().contains(REASON),
                "policy={policy}, active_codec={active_codec}"
            );
            assert_eq!(
                start.annotated_request().map(Arc::as_ref),
                active_codec.then_some(&decoded)
            );
            let end = &events[1];
            assert_eq!(end.data(), Some(&body));
            assert_eq!(
                end.annotated_response()
                    .and_then(|a| a.response_text())
                    .as_deref(),
                active_codec.then_some("public")
            );
            test_close_plugin_host().unwrap();
        }
    }
}
