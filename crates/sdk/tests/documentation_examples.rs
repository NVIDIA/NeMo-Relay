// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Compile and exercise the exact Rust source displayed by the concept guides.

static DOCUMENTATION_REGISTRATION_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());

mod fork_task {
    include!("../../../docs/about-nemo-relay/concepts/_code/fork_task.rs");

    #[tokio::test]
    async fn spawned_worker_uses_a_forked_stack() {
        nemo_relay::context::with_task_scope_stack(
            nemo_relay::context::create_scope_stack(),
            async { spawn_worker().await.unwrap().await.unwrap() },
        )
        .await;
    }
}

mod run_agent {
    include!("../../../docs/about-nemo-relay/concepts/_code/run_agent.rs");

    #[tokio::test]
    async fn agent_closes_its_scope_after_success_and_provider_failure() {
        let _registration_guard = super::DOCUMENTATION_REGISTRATION_LOCK.lock().await;
        nemo_relay::context::with_task_scope_stack(
            nemo_relay::context::create_scope_stack(),
            async {
                let baseline = nemo_relay::context::current_scope_stack_snapshot()
                    .unwrap()
                    .unwrap();
                for fail in [false, true] {
                    let request = LlmRequest {
                        headers: Default::default(),
                        content: serde_json::json!({"model": "example-model"}),
                    };
                    let provider: LlmExecutionNextFn = std::sync::Arc::new(move |_| {
                        Box::pin(async move {
                            if fail {
                                Err(nemo_relay::FlowError::InvalidArgument(
                                    "provider failed".into(),
                                ))
                            } else {
                                Ok(serde_json::json!({"answer": "hello"}))
                            }
                        })
                    });
                    let outcome = run_agent(request, provider).await;
                    if fail {
                        assert!(outcome.is_err());
                    } else {
                        let (response, traceparent) = outcome.unwrap();
                        assert_eq!(response["answer"], "hello");
                        assert!(traceparent.starts_with("00-"));
                    }
                    let after = nemo_relay::context::current_scope_stack_snapshot()
                        .unwrap()
                        .unwrap();
                    assert_eq!(after.scopes.len(), baseline.scopes.len());
                    assert_eq!(after.scopes[0].scope_id, baseline.scopes[0].scope_id);
                }
            },
        )
        .await;
    }
}

mod correlate_agent {
    include!("../../../docs/about-nemo-relay/concepts/_code/correlate_agent.rs");

    #[tokio::test]
    async fn correlation_finds_the_active_agent() {
        use nemo_relay::scope::{self, PopScopeParams, PushScopeParams};
        nemo_relay::context::with_task_scope_stack(
            nemo_relay::context::create_scope_stack(),
            async {
                let baseline = agent_scope_uuid().unwrap();
                let agent = scope::push_scope(
                    PushScopeParams::builder()
                        .name("agent")
                        .scope_type(ScopeType::Agent)
                        .build(),
                )
                .unwrap();
                assert_eq!(agent_scope_uuid().unwrap(), Some(agent.uuid.to_string()));
                scope::pop_scope(PopScopeParams::builder().handle_uuid(&agent.uuid).build())
                    .unwrap();
                assert_eq!(agent_scope_uuid().unwrap(), baseline);
            },
        )
        .await;
    }
}

mod redact_openai {
    include!("../../../docs/about-nemo-relay/concepts/_code/redact_openai.rs");

    #[test]
    fn middleware_example_registers_through_the_sdk() {
        let _registration_guard = super::DOCUMENTATION_REGISTRATION_LOCK.blocking_lock();
        register_redaction().unwrap();
        nemo_relay::registry::deregister_llm_sanitize_request_guardrail("redact-openai-chat")
            .unwrap();
    }
}

mod instrument_applications {
    use nemo_relay::context::{
        create_scope_stack, current_scope_stack_snapshot, set_thread_scope_stack,
    };
    use nemo_relay::registry::{
        deregister_llm_conditional_execution_guardrail,
        deregister_tool_conditional_execution_guardrail, deregister_tool_execution_intercept,
        deregister_tool_sanitize_request_guardrail, list_runtime_registrations,
        register_llm_conditional_execution_guardrail,
        register_tool_conditional_execution_guardrail,
    };
    use nemo_relay::subscriber::{deregister_subscriber, flush_subscribers, register_subscriber};
    use nemo_relay::tool::{ToolCallExecuteParams, ToolExecutionResult, tool_call_execute};
    use serde_json::{Value, json};
    use std::sync::{
        Arc, Mutex,
        atomic::{AtomicUsize, Ordering},
    };

    mod tool_program {
        include!("../../../docs/instrument-applications/_code/rust/tool_call.rs");
        pub(super) fn run() -> Result<(), Box<dyn std::error::Error>> {
            main()
        }
    }
    mod model_program {
        include!("../../../docs/instrument-applications/_code/rust/llm_call.rs");
        pub(super) fn run() -> Result<(), Box<dyn std::error::Error>> {
            main()
        }
    }
    mod query_policy {
        include!("../../../docs/instrument-applications/_code/rust/query_policy.rs");
    }
    mod tool_policy {
        include!("../../../docs/instrument-applications/_code/rust/tool_policy.rs");
    }
    mod printer {
        include!("../../../docs/instrument-applications/_code/rust/print_event.rs");
    }
    mod managed_llm {
        include!("../../../docs/instrument-applications/_code/rust/managed_llm.rs");
    }
    mod streaming_llm {
        include!("../../../docs/instrument-applications/_code/rust/streaming_llm.rs");
    }
    mod manual_tool_lifecycle {
        include!("../../../docs/instrument-applications/_code/rust/manual_tool_lifecycle.rs");
    }
    mod partial_middleware {
        include!("../../../docs/instrument-applications/_code/rust/partial_middleware.rs");
    }
    mod scope_context {
        include!("../../../docs/instrument-applications/_code/rust/scope_context.rs");
    }
    mod global_registration_gate {
        include!("../../../docs/instrument-applications/_code/rust/global_registration_gate.rs");
    }
    mod scopes_and_marks {
        include!("../../../docs/instrument-applications/_code/rust/scopes_and_marks.rs");
        pub(super) fn run() -> Result<(), Box<dyn std::error::Error>> {
            main()
        }
    }

    fn paired_call(records: &[Value], category: &str, name: &str) -> Value {
        let starts: Vec<_> = records
            .iter()
            .filter(|event| {
                event["category"] == category
                    && event["name"] == name
                    && event["scope_category"] == "start"
            })
            .collect();
        assert_eq!(starts.len(), 1, "{category} {name}: {records:?}");
        let start = starts[0];
        let ends: Vec<_> = records
            .iter()
            .filter(|event| event["uuid"] == start["uuid"] && event["scope_category"] == "end")
            .collect();
        assert_eq!(ends.len(), 1);
        assert_eq!(start["parent_uuid"], ends[0]["parent_uuid"]);
        start.clone()
    }

    #[test]
    fn reference_examples_return_results_and_complete_lifecycles() {
        let _registration_guard = super::DOCUMENTATION_REGISTRATION_LOCK.blocking_lock();
        set_thread_scope_stack(create_scope_stack());
        let records = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&records);
        register_subscriber(
            "documentation-reference",
            Arc::new(move |event| {
                captured
                    .lock()
                    .unwrap()
                    .push(serde_json::to_value(event).unwrap());
            }),
        )
        .unwrap();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        runtime.block_on(async {
            assert_eq!(managed_llm::run_example().await.unwrap()["text"], "hi");
            flush_subscribers().unwrap();
            paired_call(&records.lock().unwrap(), "llm", "demo-provider");
            records.lock().unwrap().clear();
            assert_eq!(
                streaming_llm::run_example().await.unwrap(),
                Some(json!({"delta": "hi"}))
            );
            flush_subscribers().unwrap();
            paired_call(&records.lock().unwrap(), "llm", "demo-provider");
            records.lock().unwrap().clear();
            scope_context::run_example().await.unwrap();
            flush_subscribers().unwrap();
            assert!(
                records
                    .lock()
                    .unwrap()
                    .iter()
                    .any(|event| event["name"] == "started")
            );
            records.lock().unwrap().clear();
            let error = global_registration_gate::run_example(|| async { Ok(()) })
                .await
                .unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains("OpenTelemetry subscriber was not found")
            );
        });
        for query in ["weather", ""] {
            let result = manual_tool_lifecycle::run_example(query);
            if query.is_empty() {
                assert!(
                    result
                        .unwrap_err()
                        .to_string()
                        .contains("query is required")
                );
            } else {
                result.unwrap();
            }
            flush_subscribers().unwrap();
            paired_call(&records.lock().unwrap(), "tool", "search");
            records.lock().unwrap().clear();
        }
        let (arguments, request) = runtime.block_on(partial_middleware::run_example()).unwrap();
        assert_eq!(arguments, json!({"query": "weather"}));
        assert_eq!(
            request.content,
            json!({"messages": [{"role": "user", "content": "hello"}]})
        );
        flush_subscribers().unwrap();
        assert!(records.lock().unwrap().is_empty());
        scopes_and_marks::run().unwrap();
        flush_subscribers().unwrap();
        let events = records.lock().unwrap();
        let parent = paired_call(&events, "agent", "agent-run");
        let marks: Vec<_> = events
            .iter()
            .filter(|event| event["kind"] == "mark")
            .collect();
        assert_eq!(
            marks
                .iter()
                .map(|event| event["name"].as_str().unwrap())
                .collect::<Vec<_>>(),
            ["planning-started", "planning-finished"]
        );
        assert!(
            marks
                .iter()
                .all(|event| event["parent_uuid"] == parent["uuid"])
        );
        drop(events);
        deregister_subscriber("documentation-reference").unwrap();
    }

    // One test keeps the examples' process-wide registration names sequential.
    #[test]
    fn documented_programs_policies_and_cleanup() {
        let _registration_guard = super::DOCUMENTATION_REGISTRATION_LOCK.blocking_lock();
        set_thread_scope_stack(create_scope_stack());
        let records = Arc::new(Mutex::new(Vec::new()));
        let captured = Arc::clone(&records);
        register_subscriber(
            "documentation-capture",
            Arc::new(move |event| {
                captured.lock().unwrap().push(event.to_json_value());
            }),
        )
        .unwrap();

        for (program, category, name) in [
            (
                tool_program::run as fn() -> Result<(), Box<dyn std::error::Error>>,
                "tool",
                "search",
            ),
            (model_program::run, "llm", "demo-provider"),
        ] {
            records.lock().unwrap().clear();
            program().unwrap();
            flush_subscribers().unwrap();
            let events = records.lock().unwrap().clone();
            let call = paired_call(&events, category, name);
            let end = events
                .iter()
                .find(|event| event["uuid"] == call["uuid"] && event["scope_category"] == "end")
                .unwrap();
            let expected = if category == "tool" {
                json!({"query": "runtime instrumentation", "hits": [{"title": "NeMo Relay"}]})
            } else {
                json!({"text": "hello", "messages": [{"role": "user", "content": "hello"}]})
            };
            assert_eq!(end["data"], expected);
            let parent = events
                .iter()
                .find(|event| {
                    event["uuid"] == call["parent_uuid"] && event["scope_category"] == "start"
                })
                .unwrap();
            assert_eq!(parent["name"], "agent-run");
            assert!(
                events.iter().any(
                    |event| event["uuid"] == parent["uuid"] && event["scope_category"] == "end"
                )
            );
        }

        let baseline = current_scope_stack_snapshot()
            .unwrap()
            .unwrap()
            .scopes
            .len();
        register_tool_conditional_execution_guardrail(
            "documentation.reject",
            1,
            Arc::new(|_, _| Box::pin(async { Ok(Some("documentation rejection".into())) })),
        )
        .unwrap();
        assert!(
            tool_program::run()
                .unwrap_err()
                .to_string()
                .contains("documentation rejection")
        );
        deregister_tool_conditional_execution_guardrail("documentation.reject").unwrap();
        assert_eq!(
            current_scope_stack_snapshot()
                .unwrap()
                .unwrap()
                .scopes
                .len(),
            baseline
        );

        register_llm_conditional_execution_guardrail(
            "documentation.reject-model",
            1,
            Arc::new(|_request| Box::pin(async { Ok(Some("documentation rejection".into())) })),
        )
        .unwrap();
        assert!(
            model_program::run()
                .unwrap_err()
                .to_string()
                .contains("documentation rejection")
        );
        deregister_llm_conditional_execution_guardrail("documentation.reject-model").unwrap();
        assert_eq!(
            current_scope_stack_snapshot()
                .unwrap()
                .unwrap()
                .scopes
                .len(),
            baseline
        );
        let registrations = list_runtime_registrations(None).unwrap();
        assert!(!registrations.iter().any(|registration| matches!(
            registration.local_name.as_str(),
            "instrumentation-check" | "llm-check"
        )));

        tokio::runtime::Runtime::new().unwrap().block_on(async {
            for combined in [false, true] {
                if combined { tool_policy::register_tool_policy().unwrap(); }
                else { query_policy::register_query_policy().unwrap(); }
                for query in ["weather", ""] {
                    records.lock().unwrap().clear();
                    let calls = Arc::new(AtomicUsize::new(0));
                    let callback_calls = Arc::clone(&calls);
                    let result = tool_call_execute(ToolCallExecuteParams::builder()
                        .name("search")
                        .args(json!({"query": query, "api_key": "demo-value"}))
                        .func(Arc::new(move |arguments| {
                            let callback_calls = Arc::clone(&callback_calls);
                            Box::pin(async move {
                                callback_calls.fetch_add(1, Ordering::SeqCst);
                                assert_eq!(arguments["api_key"], "demo-value");
                                Ok(ToolExecutionResult::new(json!({"query": arguments["query"]})))
                            })
                        })).build()).await;
                    flush_subscribers().unwrap();
                    if query.is_empty() {
                        assert!(result.unwrap_err().to_string().contains("search.query is required"));
                        assert_eq!(calls.load(Ordering::SeqCst), 0);
                        let events = records.lock().unwrap();
                        assert!(events.iter().any(|event| {
                            event["kind"] == "mark"
                                && event["name"] == "search"
                                && event["data"]["rejected"] == true
                                && event["data"]["rejection_reason"] == "search.query is required"
                        }));
                        assert!(!events.iter().any(|event| {
                            event["category"] == "tool" && event["name"] == "search"
                        }));
                    } else {
                        assert_eq!(result.unwrap().result, json!({"query": query}));
                        assert_eq!(calls.load(Ordering::SeqCst), 1);
                        if combined { assert_eq!(paired_call(&records.lock().unwrap(), "tool", "search")["data"]["api_key"], "<redacted>"); }
                    }
                }
                records.lock().unwrap().clear();
                let unrelated_tool_calls = Arc::new(AtomicUsize::new(0));
                let unrelated_callback_calls = Arc::clone(&unrelated_tool_calls);
                let execution = tool_call_execute(ToolCallExecuteParams::builder()
                    .name("get_time")
                    .args(json!({"timezone": "UTC"}))
                    .func(Arc::new(move |arguments| {
                        let unrelated_callback_calls = Arc::clone(&unrelated_callback_calls);
                        Box::pin(async move {
                            unrelated_callback_calls.fetch_add(1, Ordering::SeqCst);
                            assert_eq!(arguments, json!({"timezone": "UTC"}));
                            Ok(ToolExecutionResult::new(json!({
                                "timezone": arguments["timezone"],
                                "time": "12:00:00",
                            })))
                        })
                    }))
                    .build()).await.unwrap();
                assert_eq!(unrelated_tool_calls.load(Ordering::SeqCst), 1);
                assert_eq!(execution.result, json!({"timezone": "UTC", "time": "12:00:00"}));
                flush_subscribers().unwrap();
                paired_call(&records.lock().unwrap(), "tool", "get_time");
                if combined {
                    for annotation in [None, Some(json!({"verification": "preserved"}))] {
                        let expected_annotation = annotation.clone();
                        let execution = tool_call_execute(ToolCallExecuteParams::builder()
                            .name("search")
                            .args(json!({"query": "weather"}))
                            .func(Arc::new(move |_arguments| {
                                let annotation = annotation.clone();
                                Box::pin(async move {
                                    Ok(ToolExecutionResult {
                                        result: json!({"ok": true}),
                                        annotation,
                                    })
                                })
                            }))
                            .build()).await.unwrap();
                        assert_eq!(execution.annotation, expected_annotation);
                    }
                }
                deregister_tool_conditional_execution_guardrail("search.require_query").unwrap();
                if combined {
                    deregister_tool_sanitize_request_guardrail("search.redact_api_key").unwrap();
                    deregister_tool_execution_intercept("search.measure").unwrap();
                }
            }
        });
        register_subscriber("documentation-json", Arc::new(printer::log_event)).unwrap();
        nemo_relay::scope::event(
            nemo_relay::scope::EmitMarkEventParams::builder()
                .name("documentation-check")
                .data(json!({"sample": "synthetic"}))
                .build(),
        )
        .unwrap();
        flush_subscribers().unwrap();
        deregister_subscriber("documentation-json").unwrap();
        deregister_subscriber("documentation-capture").unwrap();
    }
}

mod plugin_api_examples {
    fn run_with_header_environment(test_name: &str) -> bool {
        if std::env::var("NEMO_RELAY_DOCUMENTATION_EXAMPLE").as_deref() == Ok(test_name) {
            return false;
        }
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", test_name, "--nocapture"])
            .env("NEMO_RELAY_DOCUMENTATION_EXAMPLE", test_name)
            .env("OTEL_AUTHORIZATION", "Bearer documentation-test")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        true
    }
    mod atif_exporter {
        include!("../../../docs/reference/api/_code/rust/atif_exporter.rs");
        #[test]
        fn displayed_example_matches_its_outcome() {
            let _registration_guard = crate::DOCUMENTATION_REGISTRATION_LOCK.blocking_lock();
            nemo_relay::context::set_thread_scope_stack(nemo_relay::context::create_scope_stack());
            let before = nemo_relay::registry::list_runtime_registrations(None).unwrap();
            main().unwrap();
            let trajectory = run_example().unwrap();
            assert_eq!(trajectory.session_id, "session-1");
            assert_eq!(trajectory.agent.name, "agent");
            assert!(trajectory.steps.is_empty());
            assert_eq!(
                nemo_relay::registry::list_runtime_registrations(None).unwrap(),
                before
            );
        }
        #[test]
        fn export_failure_deregisters_the_example_subscriber() {
            let _registration_guard = crate::DOCUMENTATION_REGISTRATION_LOCK.blocking_lock();
            nemo_relay::context::set_thread_scope_stack(nemo_relay::context::create_scope_stack());
            let before = nemo_relay::registry::list_runtime_registrations(None).unwrap();
            let exporter = nemo_relay::exporter::atif(
                "failed-session".into(),
                AtifAgentInfo {
                    name: "agent".into(),
                    version: "1.0.0".into(),
                    model_name: None,
                    tool_definitions: None,
                    extra: None,
                },
            );
            register_subscriber("atif-exporter", exporter.subscriber()).unwrap();
            let result = complete_export(
                &exporter,
                Err(nemo_relay::FlowError::Internal("export failed".into())),
            );
            let after = nemo_relay::registry::list_runtime_registrations(None).unwrap();
            deregister_subscriber("atif-exporter").unwrap();
            assert_eq!(
                result.unwrap_err().to_string(),
                "internal error: export failed"
            );
            assert_eq!(after, before);
        }
    }
    mod atof_exporter {
        include!("../../../docs/reference/api/_code/rust/atof_exporter.rs");
        #[test]
        fn displayed_example_matches_its_outcome() {
            let _registration_guard = crate::DOCUMENTATION_REGISTRATION_LOCK.blocking_lock();
            nemo_relay::context::set_thread_scope_stack(nemo_relay::context::create_scope_stack());
            let before = nemo_relay::registry::list_runtime_registrations(None).unwrap();
            main().unwrap();
            assert_eq!(
                nemo_relay::registry::list_runtime_registrations(None).unwrap(),
                before
            );
        }
    }
    mod atof_diagnostics {
        include!("../../../docs/reference/api/_code/rust/atof_diagnostics.rs");
        #[test]
        fn displayed_example_matches_its_outcome() {
            let _registration_guard = crate::DOCUMENTATION_REGISTRATION_LOCK.blocking_lock();
            nemo_relay::context::set_thread_scope_stack(nemo_relay::context::create_scope_stack());
            let before = nemo_relay::registry::list_runtime_registrations(None).unwrap();
            let directory = tempfile::tempdir().unwrap();
            let exporter = nemo_relay::exporter::atof(
                nemo_relay::exporter::atof::AtofExporterConfig::new()
                    .with_output_directory(directory.path()),
            )
            .unwrap();
            print_diagnostics(&exporter).unwrap();
            assert!(exporter.runtime_diagnostics().entries().is_empty());
            exporter.shutdown().unwrap();
            assert_eq!(
                nemo_relay::registry::list_runtime_registrations(None).unwrap(),
                before
            );
        }
    }
    mod opentelemetry_subscriber {
        include!("../../../docs/reference/api/_code/rust/opentelemetry_subscriber.rs");
        #[test]
        fn displayed_example_matches_its_outcome() {
            if super::run_with_header_environment(
                "plugin_api_examples::opentelemetry_subscriber::displayed_example_matches_its_outcome",
            ) {
                return;
            }
            let _registration_guard = crate::DOCUMENTATION_REGISTRATION_LOCK.blocking_lock();
            nemo_relay::context::set_thread_scope_stack(nemo_relay::context::create_scope_stack());
            let before = nemo_relay::registry::list_runtime_registrations(None).unwrap();
            let subscriber = create_subscriber().unwrap();
            assert!(subscriber.runtime_diagnostics().entries().is_empty());
            subscriber.shutdown().unwrap();
            assert_eq!(
                nemo_relay::registry::list_runtime_registrations(None).unwrap(),
                before
            );
        }
    }
    mod opentelemetry_signals {
        include!("../../../docs/reference/api/_code/rust/opentelemetry_signals.rs");
        #[test]
        fn displayed_example_matches_its_outcome() {
            let _registration_guard = crate::DOCUMENTATION_REGISTRATION_LOCK.blocking_lock();
            nemo_relay::context::set_thread_scope_stack(nemo_relay::context::create_scope_stack());
            let before = nemo_relay::registry::list_runtime_registrations(None).unwrap();
            run_example().unwrap();
            assert_eq!(
                nemo_relay::registry::list_runtime_registrations(None).unwrap(),
                before
            );
        }
        #[test]
        fn flush_failure_still_deregisters_and_shuts_down_both_subscribers() {
            use nemo_relay::exporter::otel::OpenTelemetryError;

            let _registration_guard = crate::DOCUMENTATION_REGISTRATION_LOCK.blocking_lock();
            nemo_relay::context::set_thread_scope_stack(nemo_relay::context::create_scope_stack());
            let before = nemo_relay::registry::list_runtime_registrations(None).unwrap();
            for metrics_already_shutdown in [false, true] {
                let logs = nemo_relay::exporter::opentelemetry_logs(OpenTelemetryLogConfig::new(
                    "http://localhost:4318/v1/logs",
                ))
                .unwrap();
                let metrics = nemo_relay::exporter::opentelemetry_metrics(
                    OpenTelemetryMetricConfig::new("http://localhost:4318/v1/metrics"),
                )
                .unwrap();
                logs.shutdown().unwrap();
                if metrics_already_shutdown {
                    metrics.shutdown().unwrap();
                }
                logs.register("otlp-logs").unwrap();
                metrics.register("otlp-metrics").unwrap();
                let result = complete_subscribers(&logs, &metrics);
                let after = nemo_relay::registry::list_runtime_registrations(None).unwrap();
                logs.deregister("otlp-logs").unwrap();
                metrics.deregister("otlp-metrics").unwrap();
                let logs_closed = logs.force_flush().is_err();
                let metrics_closed = metrics.force_flush().is_err();
                let _cleanup_results = [logs.shutdown(), metrics.shutdown()];
                // A stopped processor can report different internal channel errors
                // across flushes. Assert that the first failing provider is returned.
                assert!(matches!(
                    result.unwrap_err().downcast_ref::<OpenTelemetryError>(),
                    Some(OpenTelemetryError::LogProvider(_))
                ));
                assert_eq!(after, before);
                assert!(logs_closed);
                assert!(metrics_closed);
            }
        }
    }
    mod openinference_subscriber {
        include!("../../../docs/reference/api/_code/rust/openinference_subscriber.rs");
        #[test]
        fn displayed_example_matches_its_outcome() {
            if super::run_with_header_environment(
                "plugin_api_examples::openinference_subscriber::displayed_example_matches_its_outcome",
            ) {
                return;
            }
            let _registration_guard = crate::DOCUMENTATION_REGISTRATION_LOCK.blocking_lock();
            nemo_relay::context::set_thread_scope_stack(nemo_relay::context::create_scope_stack());
            let before = nemo_relay::registry::list_runtime_registrations(None).unwrap();
            let subscriber = create_subscriber().unwrap();
            assert!(subscriber.runtime_diagnostics().entries().is_empty());
            subscriber.shutdown().unwrap();
            assert_eq!(
                nemo_relay::registry::list_runtime_registrations(None).unwrap(),
                before
            );
        }
    }
    mod resource_metrics {
        include!("../../../docs/configure-plugins/_code/rust/resource_metrics.rs");
        #[test]
        fn displayed_example_matches_its_outcome() {
            let _registration_guard = crate::DOCUMENTATION_REGISTRATION_LOCK.blocking_lock();
            nemo_relay::context::set_thread_scope_stack(nemo_relay::context::create_scope_stack());
            let before = nemo_relay::registry::list_runtime_registrations(None).unwrap();
            main().unwrap();
            let runtime = tokio::runtime::Runtime::new().unwrap();
            runtime.block_on(async {
                let snapshot = collect_snapshot().await.unwrap();
                assert_eq!(snapshot.measurement_scope.as_str(), "process_tree");
                assert!(snapshot.cpu.unwrap().consumption_rate.is_none());
                assert!(resource_metrics::collect().await.is_err());
            });
            assert_eq!(
                nemo_relay::registry::list_runtime_registrations(None).unwrap(),
                before
            );
        }
    }
}

mod framework_fallbacks {
    include!("../../../docs/integrate-into-frameworks/_code/rust/fallbacks.rs");

    #[tokio::test]
    async fn async_helpers_preserve_calls_without_middleware() {
        let _registration_guard = super::DOCUMENTATION_REGISTRATION_LOCK.lock().await;
        nemo_relay::context::with_task_scope_stack(
            nemo_relay::context::create_scope_stack(),
            async {
                check_calls().await.unwrap();
                let (arguments, request) = rewrite_calls().await.unwrap();
                assert_eq!(arguments, json!({"query": "weather"}));
                assert_eq!(request.content, json!({"messages": []}));
            },
        )
        .await;
    }
}
