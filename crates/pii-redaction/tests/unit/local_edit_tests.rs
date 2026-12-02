// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use nemo_relay_runtime::api::{
    llm::gateway::execute_buffered_with_telemetry,
    scope::gateway::{pop_scope_with_response_delivery, push_scope_with_request_prompt},
};

#[test]
fn local_edit_registration_respects_direction_flags_and_priority() {
    use nemo_relay_runtime::registry::RegistryEntry;

    fn entries<'a, T: RegistryEntry + 'a>(
        records: impl Iterator<Item = &'a T>,
    ) -> Vec<(&'a str, i32)> {
        records
            .map(|entry| (entry.name(), entry.priority()))
            .collect()
    }

    let _guard = crate::test_mutex().lock().unwrap();
    for (input, output) in [(false, false), (true, false), (false, true), (true, true)] {
        reset_runtime();
        setup_isolated_thread();
        let config = PiiRedactionConfig {
            mode: "local_model".into(),
            input,
            output,
            priority: 37,
            ..Default::default()
        };
        let mut ctx = HostPluginRegistrationContext::with_namespace("local::");
        register_local_llm_edits(&config, &mut ctx, Arc::new(|_, _| unreachable!())).unwrap();

        let context = global_context();
        let state = context.read().unwrap();
        let requests = state.llm_sanitize_request_entries(&[]);
        let responses = state.llm_sanitize_response_entries(&[]);
        for (enabled, name, actual) in [
            (input, "local::input", entries(requests.iter())),
            (
                input,
                "local::gateway_request_prompt",
                entries(state.scope_sanitize_start_guardrails.values()),
            ),
            (output, "local::output", entries(responses.iter())),
        ] {
            let expected = enabled.then_some((name, config.priority));
            assert_eq!(
                actual,
                expected.as_slice(),
                "{name} with input={input}, output={output}"
            );
        }
        drop(state);
        let mut registrations = ctx.into_registrations();
        assert_eq!(
            registrations.len(),
            2 * usize::from(input) + usize::from(output)
        );
        rollback_registrations(&mut registrations);
    }
}

async fn install_detector(detector: LocalTextDetector) {
    reset_runtime();
    setup_isolated_thread();
    register_local_backend_provider(Arc::new(move |config, ctx| {
        register_local_llm_edits(&config, ctx, detector.clone())
    }))
    .unwrap();
    test_initialize_plugin_host_exact(plugin_config(json!({
        "profiles":[{"mode":"local_model","local":{"backend":"fixture"}}]
    })))
    .await
    .unwrap();
}

#[tokio::test]
async fn local_edits_apply_only_to_recorded_requests_responses_and_turns() {
    let _guard = crate::test_mutex().lock().unwrap();
    install_detector(Arc::new(|kind, document| {
        Box::pin(async move {
            let paths = match kind {
                LocalDocument::Request => vec!["/messages/0/content"],
                LocalDocument::Response => vec!["/message", "/reasoning_parts/0/text"],
            };
            let mut changes = BTreeMap::new();
            for path in paths {
                assert_eq!(
                    document.pointer(path).and_then(Json::as_str),
                    Some("secret")
                );
                changes.insert(path.to_owned(), "clean".to_owned());
            }
            Ok(changes)
        })
    }))
    .await;
    let captured = capture_events("local-gateway");
    let turn = push_scope_with_request_prompt(
        PushScopeParams::builder()
            .name("turn")
            .scope_type(ScopeType::Custom)
            .input(json!({"prompt":"secret"}))
            .metadata(json!({"source":"fixture"}))
            .build(),
    )
    .unwrap();
    let request = json!({"messages":[{"role":"user","content":"secret"}],"extension":"preserved"});
    let response = json!({"choices":[{"message":{"content":"secret","reasoning_content":"secret"},"logprobs":{"content":[{"token":"secret"}]}}]});
    let (sender, receiver) = tokio::sync::oneshot::channel();
    let reply = execute_buffered_with_telemetry(
        LlmCallExecuteParams::builder()
            .name("local-call")
            .request(LlmRequest {
                headers: Default::default(),
                content: request.clone(),
            })
            .func(Arc::new({
                let response = response.clone();
                move |actual| {
                    assert_eq!(actual.content, request);
                    let response = response.clone();
                    Box::pin(async { Ok(response) })
                }
            }))
            .codec(Arc::new(OpenAIChatCodec))
            .response_codec(Arc::new(OpenAIChatCodec))
            .build(),
        Arc::new(AtomicBool::new(false)),
        Some(sender),
    )
    .await
    .unwrap();
    assert_eq!(reply, response);
    pop_scope_with_response_delivery(
        PopScopeParams::builder().handle_uuid(&turn.uuid).build(),
        response,
        receiver,
    )
    .unwrap()
    .wait()
    .await
    .unwrap();
    let events = captured_events_snapshot(&captured);
    assert_eq!(events.len(), 4);
    assert!(events[0].data().is_none());
    assert_eq!(events[0].metadata().unwrap()["source"], "fixture");
    let input = &events[1].input().unwrap()["content"];
    assert_eq!(input["extension"], "preserved");
    assert_eq!(input["messages"][0]["content"], "clean");
    assert!(events[1].annotated_request().is_some());
    assert_eq!(
        events[2].data().unwrap()["choices"][0]["message"]["content"],
        "clean"
    );
    assert!(events[2].annotated_response().is_some());
    assert_eq!(events[2].data(), events[3].data());
    assert!(!serde_json::to_string(&events).unwrap().contains("secret"));
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn local_no_match_refreshes_stale_annotations_and_unsafe_edits_omit_payloads() {
    let _guard = crate::test_mutex().lock().unwrap();
    for case in [
        "clean",
        "error",
        "invalid pointer",
        "non-string",
        "unavailable",
    ] {
        install_detector(Arc::new(move |_, _| {
            Box::pin(async move {
                match case {
                    "clean" => Ok(BTreeMap::new()),
                    "error" => Err(PluginError::Internal("fixture".into())),
                    "unavailable" => panic!("detector must not run without codec coverage"),
                    path => Ok(BTreeMap::from([(
                        if path == "invalid pointer" { "/~2" } else { "" }.into(),
                        "clean".into(),
                    )])),
                }
            })
        }))
        .await;
        let captured = capture_events("local-supplied");
        let codec = Arc::new(OpenAIChatCodec);
        let request = LlmRequest {
            headers: Default::default(),
            content: json!({"messages":[{"role":"user","content":"public"}]}),
        };
        let body = json!({"choices":[{"message":{"content":"public"}}]});
        let mut supplied = codec.decode(&request).unwrap();
        supplied
            .extra
            .insert("private_notes".into(), json!("private canary"));
        let mut stale = codec.decode_response(&body).unwrap();
        stale
            .extra
            .insert("private_notes".into(), json!("private canary"));
        let active = case != "unavailable";
        let handle = llm_call(
            LlmCallParams::builder()
                .name("test")
                .request(&request)
                .annotated_request(Arc::new(supplied))
                .codec_opt(active.then(|| codec.clone() as Arc<dyn LlmCodec>))
                .build(),
        )
        .unwrap();
        llm_call_end(
            LlmCallEndParams::builder()
                .handle(&handle)
                .response(body)
                .annotated_response(Arc::new(stale))
                .response_codec_opt(active.then_some(codec as Arc<dyn LlmResponseCodec>))
                .build(),
        )
        .unwrap();
        let events = captured_events_snapshot(&captured);
        assert_eq!(events.len(), 2);
        assert_eq!(events[0].data().is_some(), case == "clean", "{case}");
        assert_eq!(events[1].data().is_some(), case == "clean", "{case}");
        assert_eq!(events[0].annotated_request().is_some(), case == "clean");
        assert_eq!(events[1].annotated_response().is_some(), case == "clean");
        assert!(
            !serde_json::to_string(&events)
                .unwrap()
                .contains("private canary")
        );
        test_close_plugin_host().unwrap();
    }
}

#[tokio::test]
async fn local_reasoning_edits_preserve_live_stream_chunks() {
    let _guard = crate::test_mutex().lock().unwrap();
    install_detector(Arc::new(|kind, _| {
        Box::pin(async move {
            tokio::task::yield_now().await;
            Ok(match kind {
                LocalDocument::Request => BTreeMap::new(),
                LocalDocument::Response => {
                    BTreeMap::from([("/reasoning_parts/0/text".into(), "clean reasoning".into())])
                }
            })
        })
    }))
    .await;
    let events = capture_events("local-stream");
    super::document_target_tests::chat_stream().await;
    super::document_target_tests::anthropic_stream().await;
    let events = captured_events_snapshot(&events);
    let ends: Vec<_> = events
        .iter()
        .filter(|e| e.scope_category() == Some(ScopeCategory::End))
        .collect();
    assert_eq!(ends.len(), 2);
    for event in ends {
        assert!(event.annotated_response().is_some());
        let recording = serde_json::to_string(event).unwrap();
        assert!(recording.contains("clean reasoning"));
        assert!(recording.contains("answer FAKE-SECRET-72"));
        assert!(!recording.contains("think FAKE-SECRET-71"));
    }
    test_close_plugin_host().unwrap();
}
