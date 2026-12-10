// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn diagnostics_enabled() -> Diagnostics {
    Diagnostics::from_settings(
        Diagnostics::default().source().clone(),
        DiagnosticsSettings {
            enabled: true,
            ..Default::default()
        },
    )
    .unwrap()
}

fn snapshot(diagnostics: &Diagnostics) -> nemo_relay_diagnostics::DiagnosticSnapshot {
    diagnostics
        .snapshot(&DiagnosticQuery::default())
        .unwrap()
        .to_snapshot()
        .unwrap()
}

#[tokio::test]
async fn publication_diagnostics_distinguish_required_codec_and_managed_trajectory_failures() {
    let _guard = crate::test_mutex().lock().unwrap();
    for (policy, codec, class, detail, trajectory, selectors) in [
        (
            json!({"mode":"builtin", "builtin":{"action":"remove","target_paths":["/messages/0","/message"]}}),
            false,
            "unsupported",
            "Required redaction codec is unavailable",
            false,
            true,
        ),
        (
            json!({"profiles":[{"mode":"targeted",
                "targets":[
                    {"document":"llm.request.normalized", "paths":["/messages/0"]},
                    {"document":"llm.request.provider", "paths":["/private"]},
                    {"document":"llm.response.normalized", "paths":["/message"]},
                    {"document":"llm.response.provider", "paths":["/private"]}
                ],
                "builtin":{"action":"remove"}}]}),
            true,
            "execution_failed",
            "Codec failed while applying redaction edits",
            false,
            true,
        ),
        (
            json!({"mode":"builtin","builtin":{"preset":"trajectory_context"}}),
            true,
            "execution_failed",
            "Codec failed while projecting the sanitized trajectory payload",
            true,
            false,
        ),
    ] {
        reset_runtime();
        setup_isolated_thread();
        let diagnostics = diagnostics_enabled();
        let unrelated_context = diagnostics_enabled();
        let mut ctx = HostPluginRegistrationContext::with_diagnostics(&diagnostics);
        PiiRedactionPlugin
            .register(policy.as_object().unwrap(), &mut ctx)
            .await
            .unwrap();
        assert!(
            snapshot(&diagnostics)
                .components
                .iter()
                .all(|row| row.identity.key != "pii_redaction.publication")
        );

        let events = capture_events("pii-publication-diagnostics");
        let request = LlmRequest {
            headers: serde_json::Map::from_iter([("X-Test".into(), json!("private-header"))]),
            content: json!({"widget":"private-request","private":"private-request-extra"}),
        };
        let response = json!({"widget":"private-response","private":"private-response-extra"});
        let expected_request = request.clone();
        let expected_response = response.clone();
        let next: LlmExecutionNextFn = Arc::new(move |seen| {
            assert_eq!(seen.content, expected_request.content);
            assert_eq!(
                seen.headers.get("X-Test"),
                expected_request.headers.get("X-Test")
            );
            let response = expected_response.clone();
            Box::pin(async move { Ok(response) })
        });

        let params = LlmCallExecuteParams::builder()
            .name("diagnostic-probe")
            .request(request)
            .func(next);
        let params = if codec {
            params
                .codec(Arc::new(ProjectingWidgetCodec::Fail))
                .response_codec(Arc::new(ProjectingWidgetCodec::Fail))
                .build()
        } else {
            params.build()
        };
        assert_eq!(llm_call_execute(params).await.unwrap(), response);

        let captured = captured_events_snapshot(&events);
        assert_eq!(captured.len(), 2);
        if trajectory {
            assert_eq!(captured[0].input(), Some(&json!({})));
            assert_eq!(captured[1].output(), Some(&json!({})));
        } else {
            assert!(captured[0].input().is_none());
            assert!(captured[1].output().is_none());
        }
        assert!(captured[0].annotated_request().is_none());
        assert!(captured[1].annotated_response().is_none());

        let observed = snapshot(&diagnostics);
        let failures: Vec<_> = observed
            .events
            .iter()
            .filter(|event| event.component.key == "pii_redaction.publication")
            .collect();
        assert_eq!(failures.len(), 2);
        assert!(
            failures
                .iter()
                .any(|event| event.code() == "pii_redaction.llm_request_omitted")
        );
        assert!(
            failures
                .iter()
                .any(|event| event.code() == "pii_redaction.llm_response_omitted")
        );
        for event in failures {
            assert_eq!(event.classification.failure_class(), Some(class));
            assert_eq!(event.detail.as_ref().unwrap().message, detail);
        }
        assert_eq!(
            observed
                .events
                .iter()
                .any(|event| event.code() == "pii_redaction.selector_evaluated"),
            selectors
        );
        assert!(
            !serde_json::to_string(&observed)
                .unwrap()
                .contains("private-")
        );
        assert!(snapshot(&unrelated_context).events.is_empty());

        deregister_subscriber("pii-publication-diagnostics").unwrap();
        rollback_registrations(&mut ctx.into_registrations());
        assert!(
            snapshot(&diagnostics)
                .components
                .iter()
                .find(|row| row.identity.key == "pii_redaction.publication")
                .unwrap()
                .closed_at
                .is_some()
        );
    }
}
