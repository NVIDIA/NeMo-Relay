// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Worker plugin fixture for plugin host integration tests.

use std::collections::{BTreeMap, BTreeSet};

use nemo_relay_worker::openshell::{Hook, HookDecision, HookEvent, HookInput, HookOutcome};
use nemo_relay_worker::{
    ConfigDiagnostic, DiagnosticLevel, EmitMarkOptions, EventCategory, EventSanitizeFields, Json,
    LlmRequest, METRIC_DATA_SCHEMA_NAME, MetricKind, MetricMeasurement, MetricValueType,
    PendingMarkSpec,
};
use nemo_relay_worker::{
    JsonStream, LlmNext, LlmStreamNext, PluginContext, RuntimeRegistrationKind, ScopeType,
    ToolExecutionInterceptOutcome, ToolNext, WorkerPlugin, WorkerSdkError, serve_plugin,
};
use serde_json::json;

const PRODUCER: &str = "rust-worker-openshell-fixture";

struct FixtureWorkerPlugin;

struct StreamCleanup(String);

impl Drop for StreamCleanup {
    fn drop(&mut self) {
        std::thread::sleep(std::time::Duration::from_millis(50));
        std::fs::write(&self.0, "dropped").expect("write stream cleanup marker");
    }
}

struct CleanupStream {
    _cleanup: StreamCleanup,
    mode: String,
    first: bool,
}

impl tokio_stream::Stream for CleanupStream {
    type Item = nemo_relay_worker::Result<Json>;

    fn poll_next(
        mut self: std::pin::Pin<&mut Self>,
        _cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        if self.first {
            self.first = false;
            return std::task::Poll::Ready(Some(Ok(json!({"token": "first"}))));
        }
        match self.mode.as_str() {
            "end" => std::task::Poll::Ready(None),
            "error" => std::task::Poll::Ready(Some(Err(WorkerSdkError::Callback(
                "worker cleanup stream failed".into(),
            )))),
            _ => std::task::Poll::Pending,
        }
    }
}

impl WorkerPlugin for FixtureWorkerPlugin {
    fn plugin_kind(&self) -> &str {
        "fixture_worker"
    }

    fn validate(&self, config: &serde_json::Map<String, Json>) -> Vec<ConfigDiagnostic> {
        let config = &Json::Object(config.clone());
        if config
            .get("exit_in_validate")
            .and_then(Json::as_bool)
            .unwrap_or(false)
        {
            std::process::exit(42);
        }
        if config
            .get("reject")
            .and_then(Json::as_bool)
            .unwrap_or(false)
        {
            return vec![ConfigDiagnostic {
                level: DiagnosticLevel::Error,
                code: "fixture.rejected".into(),
                component: Some("fixture_worker".into()),
                field: Some("reject".into()),
                message: "fixture rejection requested".into(),
            }];
        }
        Vec::new()
    }

    fn allows_multiple_components(&self) -> bool {
        std::env::var_os("NEMO_RELAY_TEST_WORKER_MULTIPLE_COMPONENTS").is_some()
    }

    fn register<'a>(
        &'a self,
        config: &'a serde_json::Map<String, Json>,
        ctx: &'a mut PluginContext,
    ) -> nemo_relay_worker::PluginFuture<'a, ()> {
        Box::pin(async move {
            let config = &Json::Object(config.clone());
            let result: nemo_relay_worker::Result<()> = async move {
                if let Some(expected) = config.get("expected_worker_path").and_then(Json::as_str)
                    && std::env::var_os("PATH").as_deref() != Some(std::ffi::OsStr::new(expected))
                {
                    return Err(WorkerSdkError::Callback(
                        "worker PATH differs from the configured search path".into(),
                    ));
                }
                tokio::task::block_in_place(|| wait_for_registration_gate(config))
                    .map_err(WorkerSdkError::Callback)?;
                if fixture_flag(config, "emit_internal_diagnostics") {
                    let runtime = ctx.runtime().expect("host runtime");
                    tokio::task::block_in_place(|| {
                        tokio::runtime::Handle::current().block_on(async move {
                            use nemo_relay_worker::diagnostics::{
                                DiagnosticExtensionDefinition, DiagnosticObservation,
                                DiagnosticObservationOutcome, DiagnosticObservationSeverity,
                                extension_code,
                            };
                            let diagnostics = runtime.diagnostics().await;
                            let component = diagnostics
                                .component(
                                    "fixture.internal",
                                    vec![extension_code(DiagnosticExtensionDefinition {
                                        name: "internal_attempt_failed".into(),
                                        description: "Internal fixture operation".into(),
                                        outcome: DiagnosticObservationOutcome::Failure as i32,
                                        allowed_failure_classes: vec!["unknown".into()],
                                    })],
                                )
                                .await
                                .map_err(|error| WorkerSdkError::Callback(error.to_string()))?;
                            for count in [2, 3] {
                                component
                                    .try_record_lazy(|| DiagnosticObservation {
                                        code: 1,
                                        count,
                                        outcome: DiagnosticObservationOutcome::Failure as i32,
                                        severity: DiagnosticObservationSeverity::Error as i32,
                                        failure_class: Some("unknown".into()),
                                        detail: Some("restricted-worker-fixture-evidence".into()),
                                        ..Default::default()
                                    })
                                    .map_err(|error| WorkerSdkError::Callback(error.to_string()))?;
                            }
                            diagnostics
                                .flush(std::time::Duration::from_secs(2))
                                .await
                                .map_err(|error| WorkerSdkError::Callback(error.to_string()))
                        })
                    })?;
                }
                if fixture_flag(config, "discover_observability") {
                    let runtime = ctx.runtime().expect("host runtime should be available");
                    let registrations = tokio::task::block_in_place(|| {
                        tokio::runtime::Handle::current().block_on(async move {
                            runtime
                                .list_runtime_registrations(Some(BTreeSet::from([
                                    RuntimeRegistrationKind::Subscriber,
                                ])))
                                .await
                        })
                    })?;
                    let targets = registrations
                        .into_iter()
                        .filter(|registration| {
                            registration.local_name == "opentelemetry"
                                && registration.owner.plugin_kind.as_deref()
                                    == Some("observability")
                        })
                        .collect::<Vec<_>>();
                    if targets.len() != 1 {
                        return Err(WorkerSdkError::Callback(format!(
                            "expected one observability subscriber during registration; found {}",
                            targets.len()
                        )));
                    }
                    ctx.register_conditional_middleware_guardrail(
                        "discovered_observability_gate",
                        BTreeSet::from([RuntimeRegistrationKind::Subscriber]),
                        &targets[0].effective_name,
                        |_, _| async { Ok(Some("fixture export policy".into())) },
                    );
                }
                if fixture_flag(config, "exit_in_register") {
                    std::process::exit(43);
                }
                if fixture_flag(config, "register_error") {
                    return Err(WorkerSdkError::Callback(
                        "fixture registration error requested".into(),
                    ));
                }
                if fixture_flag(config, "empty_registration_name") {
                    ctx.register_subscriber("", |_| {});
                    return Ok(());
                }

                if fixture_flag(config, "openshell_only") {
                    ctx.openshell()
                        .register_check("smoke-policy", |input| async move {
                            fixture_openshell_check(input).map_err(WorkerSdkError::Callback)
                        });
                    return Ok(());
                }

                let event_metadata_injector_error =
                    fixture_flag(config, "event_metadata_injector_error");
                let exit_in_event_metadata_injector =
                    fixture_flag(config, "exit_in_event_metadata_injector");
                ctx.register_event_metadata_injector(
                    "fixture_event_metadata_injector",
                    0,
                    move |event| async move {
                        if exit_in_event_metadata_injector {
                            std::process::exit(44);
                        }
                        if event_metadata_injector_error {
                            return Err(WorkerSdkError::Callback(
                                "fixture Event metadata injector error requested".into(),
                            ));
                        }
                        let mut additions = BTreeMap::new();
                        if event
                            .name()
                            .starts_with("external-plugin-event-metadata-injection")
                        {
                            additions.insert(
                                "external.injector.transport".into(),
                                json!("rust_grpc_worker"),
                            );
                        }
                        Ok(additions)
                    },
                );
                if fixture_flag(config, "event_metadata_injector_only") {
                    return Ok(());
                }
                let runtime = ctx
                    .runtime()
                    .ok_or_else(|| WorkerSdkError::Callback("runtime handle missing".into()))?;
                if fixture_flag(config, "test_registration_discovery") {
                    let kinds = BTreeSet::from([RuntimeRegistrationKind::Subscriber]);
                    let registrations = runtime.list_runtime_registrations(Some(kinds)).await?;
                    if registrations
                        .iter()
                        .any(|entry| entry.local_name == "fixture_late_subscriber")
                    {
                        return Err(WorkerSdkError::Callback(
                            "Register unexpectedly discovered a later subscriber".into(),
                        ));
                    }
                }
                for gate in ctx.restored_middleware_gates() {
                    match gate.name.as_str() {
                        "fixture_runtime_gate" => {
                            let evaluation = config
                                .get("register_gate_directory")
                                .and_then(Json::as_str)
                                .map(|directory| {
                                    std::path::Path::new(directory).join("rebound-evaluated")
                                });
                            runtime
                                .register_conditional_middleware_guardrail(
                                    &gate.name,
                                    gate.kinds.clone(),
                                    &gate.registration_name,
                                    move |_, _| {
                                        let evaluation = evaluation.clone();
                                        async move {
                                            if let Some(path) = evaluation {
                                                std::fs::write(path, "").map_err(|error| {
                                                    WorkerSdkError::Callback(error.to_string())
                                                })?;
                                            }
                                            Ok(Some("replacement runtime gate".into()))
                                        }
                                    },
                                )
                                .await?;
                        }
                        "fixture_retire_gate" => {
                            let removed = runtime
                                .deregister_conditional_middleware_guardrail(&gate.handle)
                                .await?;
                            if !removed {
                                return Err(WorkerSdkError::Callback(
                                    "inherited gate was missing".into(),
                                ));
                            }
                        }
                        _ => {}
                    }
                }
                if fixture_flag(config, "emit_gated_mark_during_register") {
                    let evaluated = std::sync::Arc::new(tokio::sync::Notify::new());
                    let signal = evaluated.clone();
                    runtime
                        .register_conditional_middleware_guardrail(
                            "fixture_register_gate",
                            BTreeSet::from([RuntimeRegistrationKind::Subscriber]),
                            "fixture_register_gate_target",
                            move |_, _| {
                                signal.notify_one();
                                async { Ok(Some("fixture Register policy".into())) }
                            },
                        )
                        .await?;
                    runtime
                        .emit_mark("fixture-register-gated-mark", None, None)
                        .await?;
                    tokio::time::timeout(std::time::Duration::from_secs(5), evaluated.notified())
                        .await
                        .map_err(|_| {
                            WorkerSdkError::Callback("Register gate did not run".into())
                        })?;
                }
                ctx.register_mark_sanitize_guardrail(
                    "fixture_mark_sanitize",
                    0,
                    |_, fields| async move { Ok(mark_event_fields(fields, "worker_plugin_mark")) },
                );
                ctx.register_mark_sanitize_guardrail(
                    "fixture_mark_sanitize_data",
                    1,
                    |event, mut fields| {
                        let is_metric = event
                            .data_schema()
                            .is_some_and(|schema| schema.name == METRIC_DATA_SCHEMA_NAME);
                        async move {
                            if !is_metric {
                                fields.data = Some(json!({"worker_plugin_mark_data": true}));
                            }
                            Ok(fields)
                        }
                    },
                );
                let nested_publication_runtime = runtime.clone();
                ctx.register_mark_sanitize_guardrail(
                    "fixture_nested_publication_order",
                    2,
                    move |event, fields| {
                        let runtime = nested_publication_runtime.clone();
                        let emit_nested = event.name() == "worker-nested-order-outer";
                        async move {
                            if emit_nested {
                                tokio::time::sleep(std::time::Duration::from_millis(100)).await;
                                runtime
                                    .emit_mark("worker-nested-order-inner", None, None)
                                    .await?;
                            }
                            Ok(fields)
                        }
                    },
                );
                ctx.register_scope_sanitize_start_guardrail(
                    "fixture_scope_start_sanitize",
                    0,
                    |_, fields| async move {
                        Ok(mark_event_fields(fields, "worker_plugin_scope_start"))
                    },
                );
                ctx.register_scope_sanitize_end_guardrail(
            "fixture_scope_end_sanitize",
            0,
            |_, fields| async move { Ok(mark_event_fields(fields, "worker_plugin_scope_end")) },
        );
                register_fixture_subscriber(ctx, runtime.clone());
                ctx.register_conditional_middleware_guardrail(
                    "fixture_initial_gate",
                    BTreeSet::from([RuntimeRegistrationKind::Subscriber]),
                    "fixture_worker_gate_target",
                    |_, _| async { Ok(Some("fixture initial gate".into())) },
                );
                if fixture_flag(config, "inspect_execution_snapshots") {
                    register_snapshot_hooks(ctx, runtime.clone());
                }
                register_fixture_tool_hooks(
                    ctx,
                    runtime.clone(),
                    fixture_flag(config, "block_tool"),
                    fixture_flag(config, "tool_request_error"),
                    fixture_flag(config, "exit_in_tool_request"),
                    fixture_flag(config, "emit_tokenomics_metric"),
                );
                register_fixture_llm_hooks(
                    ctx,
                    runtime,
                    fixture_flag(config, "llm_request_error"),
                    fixture_flag(config, "llm_stream_open_error"),
                );
                Ok(())
            }
            .await;
            result.map_err(|error| {
                nemo_relay_worker::PluginError::RegistrationFailed(error.to_string())
            })
        })
    }
}

/// Hold registration until the process test releases its gate, or report a fixture error.
fn wait_for_registration_gate(config: &Json) -> Result<(), String> {
    let Some(directory) = config.get("register_gate_directory") else {
        return Ok(());
    };
    let directory = directory
        .as_str()
        .filter(|path| !path.is_empty())
        .ok_or("register_gate_directory must be a nonempty directory path")?;
    let directory = std::path::Path::new(directory);
    if !directory.is_dir() {
        return Err(format!(
            "registration gate directory does not exist: {}",
            directory.display()
        ));
    }
    let pending_marker = directory.join("entered.json.tmp");
    let entered_marker = directory.join("entered.json");
    let child = if fixture_flag(config, "spawn_child") {
        let executable = std::env::current_exe()
            .map_err(|error| format!("cannot locate the fixture executable: {error}"))?;
        let child = std::process::Command::new(executable)
            .env("NEMO_RELAY_TEST_FIXTURE_IDLE_CHILD", "1")
            .spawn()
            .map_err(|error| format!("cannot spawn the fixture child: {error}"))?;
        Some(child.id())
    } else {
        None
    };
    std::fs::write(
        &pending_marker,
        json!({"pid": std::process::id(), "child": child}).to_string(),
    )
    .and_then(|()| std::fs::rename(&pending_marker, &entered_marker))
    .map_err(|error| {
        format!(
            "cannot signal registration gate entry at {}: {error}",
            entered_marker.display()
        )
    })?;
    let release = directory.join("release");
    // Process-test exception: see WAIT in
    // crates/cli/tests/daemon_worker_idle_tests.rs. Test teardown releases this
    // gate before reaping processes, including when an assertion fails.
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(300);
    loop {
        match std::fs::metadata(&release) {
            Ok(metadata) if metadata.is_file() => return Ok(()),
            Ok(_) => {
                return Err(format!(
                    "registration gate release must be a file: {}",
                    release.display()
                ));
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                return Err(format!(
                    "cannot inspect registration gate release {}: {error}",
                    release.display()
                ));
            }
        }
        if std::time::Instant::now() >= deadline {
            return Err(format!(
                "registration gate timed out after 300 seconds: {}",
                directory.display()
            ));
        }
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

fn fixture_flag(config: &Json, key: &str) -> bool {
    config.get(key).and_then(Json::as_bool).unwrap_or(false)
}

fn mark_event_fields(mut fields: EventSanitizeFields, marker: &str) -> EventSanitizeFields {
    let mut metadata = fields.metadata.unwrap_or_else(|| json!({}));
    metadata[marker] = json!(true);
    fields.metadata = Some(metadata);
    fields
}

fn register_fixture_subscriber(ctx: &mut PluginContext, runtime: nemo_relay_worker::PluginRuntime) {
    ctx.register_subscriber("fixture_subscriber", move |event| {
        if event.name() == "worker-plugin-test-outer" {
            let runtime = runtime.clone();
            let _ = tokio::task::block_in_place(|| {
                tokio::runtime::Handle::current().block_on(async move {
                    runtime
                        .emit_mark(
                            "fixture.worker.subscriber.mark",
                            Some(json!("subscriber")),
                            None,
                        )
                        .await
                })
            });
        }
    });
}

fn register_fixture_tool_hooks(
    ctx: &mut PluginContext,
    runtime: nemo_relay_worker::PluginRuntime,
    block_tool: bool,
    tool_request_error: bool,
    exit_in_tool_request: bool,
    emit_tokenomics_metric: bool,
) {
    ctx.register_tool_sanitize_request_guardrail(
        "fixture_tool_sanitize_request",
        0,
        |_name, args| async move { Ok(mark_json(args, "worker_plugin_tool_sanitize_request")) },
    );
    ctx.register_tool_sanitize_response_guardrail(
        "fixture_tool_sanitize_response",
        0,
        |_name, result| async move {
            Ok(mark_json(result, "worker_plugin_tool_sanitize_response"))
        },
    );
    ctx.register_tool_conditional_execution_guardrail(
        "fixture_tool_conditional",
        0,
        move |_name, _args| async move {
            if block_tool {
                Ok(Some("fixture tool blocked".into()))
            } else {
                Ok(None)
            }
        },
    );
    ctx.register_tool_request_intercept("fixture_rewrite_args", 0, false, move |name, args| {
        let runtime = runtime.clone();
        async move {
            if exit_in_tool_request && name == "terminate-worker" {
                std::process::exit(44);
            }
            if name == "discover-later-subscriber" {
                let kinds = BTreeSet::from([RuntimeRegistrationKind::Subscriber]);
                let registrations = runtime.list_runtime_registrations(Some(kinds)).await?;
                return Ok(json!({
                    "found": registrations.iter().any(|entry| entry.local_name == "fixture_late_subscriber")
                }));
            }
            if name == "install-runtime-gate" {
                for (gate, target) in [
                    ("fixture_runtime_gate", "fixture_runtime_gate_target"),
                    ("fixture_retire_gate", "fixture_retire_gate_target"),
                ] {
                    runtime.register_conditional_middleware_guardrail(
                        gate,
                        BTreeSet::from([RuntimeRegistrationKind::Subscriber]),
                        target,
                        |_, _| async { Ok(Some("fixture runtime policy".into())) },
                    ).await?;
                }
                return Ok(args);
            }
            if tool_request_error {
                return Err(WorkerSdkError::Callback(
                    "fixture tool request error requested".into(),
                ));
            }
            let before = runtime.current_scope_stack_snapshot().await?;
            let temporary_scope = runtime
                .push_scope(
                    None,
                    "fixture.snapshot",
                    ScopeType::Function,
                    None,
                    None,
                    None,
                )
                .await?;
            let inside = runtime.current_scope_stack_snapshot().await?;
            runtime.pop_scope(&temporary_scope, None, None).await?;
            let after = runtime.current_scope_stack_snapshot().await?;
            if emit_tokenomics_metric {
                runtime
                    .emit_metric(
                        "tokenomics.measurements",
                        vec![MetricMeasurement {
                            name: "example.tokens.saved".into(),
                            kind: MetricKind::Counter,
                            value_type: MetricValueType::U64,
                            value: json!(42),
                            unit: Some("{token}".into()),
                            description: Some("Tokens avoided".into()),
                            attributes: Some(json!({"model": "example-model"})),
                            boundaries: None,
                        }],
                        None,
                    )
                    .await?;
            } else {
                emit_runtime_events(runtime).await?;
            }
            let mut result = mark_json(args, "worker_plugin");
            result["scope_stack_snapshot"] = serde_json::to_value(&before)?;
            result["scope_stack_snapshot_inside"] = serde_json::to_value(&inside)?;
            result["scope_stack_snapshot_after"] = serde_json::to_value(&after)?;
            Ok(result)
        }
    });
    ctx.register_tool_execution_intercept(
        "fixture_tool_execution",
        0,
        |context, next: ToolNext| async move {
            if context.tool_name() == "large-worker-response" {
                let mib = context.args()["response_mib"].as_u64().unwrap() as usize;
                return Ok(ToolExecutionInterceptOutcome::from(
                    nemo_relay_worker::ToolExecutionResult::new(json!({
                        "text": "x".repeat(mib * 1024 * 1024),
                        "worker_plugin_tool_execution": true,
                    })),
                ));
            }
            let generated_request = context.tool_name() == "large-continuation-request";
            let mut args = context.into_args();
            if generated_request {
                let mib = args["response_mib"].as_u64().unwrap() as usize;
                args["text"] = json!("x".repeat(mib * 1024 * 1024));
            }
            let result = next
                .call(mark_json(args, "worker_plugin_tool_execution_request"))
                .await?;
            let mut result = result;
            result.result = mark_json(result.result, "worker_plugin_tool_execution");
            Ok(
                ToolExecutionInterceptOutcome::from(result).with_pending_mark(
                    PendingMarkSpec::builder()
                        .name("fixture.worker.tool_execution.mark")
                        .build(),
                ),
            )
        },
    );
}

fn register_fixture_llm_hooks(
    ctx: &mut PluginContext,
    runtime: nemo_relay_worker::PluginRuntime,
    llm_request_error: bool,
    llm_stream_open_error: bool,
) {
    ctx.register_llm_sanitize_request_guardrail(
        "fixture_llm_sanitize_request",
        0,
        |request, _context| async move {
            Ok(Some(mark_llm_request(
                request,
                "worker_plugin_llm_sanitize_request",
            )))
        },
    );
    ctx.register_llm_sanitize_response_guardrail(
        "fixture_llm_sanitize_response",
        0,
        |response, _context| async move {
            Ok(Some(mark_json(
                response,
                "worker_plugin_llm_sanitize_response",
            )))
        },
    );
    ctx.register_llm_conditional_execution_guardrail(
        "fixture_llm_conditional",
        0,
        |_request| async { Ok(None) },
    );
    ctx.register_llm_request_intercept(
        "fixture_llm_request_intercept",
        0,
        false,
        move |name, request, annotated| async move {
            if llm_request_error {
                return Err(WorkerSdkError::Callback(
                    "fixture LLM request error requested".into(),
                ));
            }
            let (request, annotated) = match annotated {
                Some(mut annotated) => {
                    annotated
                        .extra
                        .insert("worker_plugin_annotated_request".into(), json!(true));
                    if name == "llm-request-message-size-large-outcome" {
                        annotated
                            .extra
                            .insert("large".into(), json!("x".repeat(5 * 1024 * 1024)));
                    }
                    (request, Some(annotated))
                }
                None => (
                    mark_llm_request(request, "worker_plugin_llm_request_intercept"),
                    None,
                ),
            };
            Ok(
                nemo_relay_worker::LlmRequestInterceptOutcome::new(request, annotated)
                    .with_pending_mark(
                        PendingMarkSpec::builder()
                            .name("fixture.worker.llm_request.mark")
                            .data(json!({ "source": "worker_request_intercept" }))
                            .metadata(json!({ "fixture": true }))
                            .build(),
                    ),
            )
        },
    );
    let unary_runtime = runtime.clone();
    ctx.register_llm_execution_intercept(
        "fixture_llm_execution",
        0,
        move |name, mut request, context, next: LlmNext| {
            let runtime = unary_runtime.clone();
            let name = name.to_owned();
            async move {
                if name == "llm-request-message-size" {
                    let codec = context.request_codec().resolve_codec().unwrap();
                    request = codec
                        .encode(&codec.decode(&request).await?, &request)
                        .await?;
                }
                runtime
                    .emit_mark(
                        "fixture.worker.llm_execution.runtime.mark",
                        None,
                        Some(json!({ "name": name })),
                    )
                    .await?;
                let response = next
                    .call(mark_llm_request(
                        request,
                        "worker_plugin_llm_execution_request",
                    ))
                    .await?;
                Ok(mark_json(response, "worker_plugin_llm_execution"))
            }
        },
    );
    let stream_runtime = runtime;
    ctx.register_llm_stream_execution_intercept(
        "fixture_llm_stream_execution",
        0,
        move |name, request, _context, next: LlmStreamNext| {
            let runtime = stream_runtime.clone();
            let name = name.to_owned();
            async move {
                if name == "worker-fixture-cleanup-stream" {
                    let cleanup = StreamCleanup(
                        request.content["marker_path"]
                            .as_str()
                            .ok_or_else(|| WorkerSdkError::Callback("missing marker path".into()))?
                            .to_owned(),
                    );
                    let mode = request.content["mode"]
                        .as_str()
                        .unwrap_or("pending")
                        .to_owned();
                    let stream: JsonStream = Box::pin(CleanupStream {
                        _cleanup: cleanup,
                        mode,
                        first: true,
                    });
                    return Ok(stream);
                }
                if llm_stream_open_error {
                    return Err(WorkerSdkError::Callback(
                        "fixture LLM stream open error requested".into(),
                    ));
                }
                runtime
                    .emit_mark(
                        "fixture.worker.llm_stream_execution.runtime.mark",
                        None,
                        Some(json!({ "name": name })),
                    )
                    .await?;
                let stream = next
                    .call(mark_llm_request(
                        request,
                        "worker_plugin_llm_stream_execution_request",
                    ))
                    .await?;
                let mapped: JsonStream = Box::pin(tokio_stream::StreamExt::map(stream, |chunk| {
                    chunk.map(|value| mark_json(value, "worker_plugin_llm_stream_execution"))
                }));
                Ok(mapped)
            }
        },
    );
}

async fn emit_runtime_events(
    runtime: nemo_relay_worker::PluginRuntime,
) -> nemo_relay_worker::Result<()> {
    runtime
        .emit_mark_with_options_and_category(
            "fixture.worker.mark",
            Some(json!("current")),
            None,
            EmitMarkOptions::default(),
            EventCategory::custom(),
        )
        .await?;
    let scope = runtime
        .push_scope(
            None,
            "fixture.worker.scope",
            ScopeType::Custom,
            None,
            None,
            Some(json!("current-scope-input")),
        )
        .await?;
    runtime
        .pop_scope(&scope, Some(json!("current-scope-output")), None)
        .await?;

    let isolated = runtime.create_scope_stack().await?;
    let isolated_scope = runtime
        .push_scope(
            Some(&isolated),
            "fixture.worker.isolated.scope",
            ScopeType::Custom,
            None,
            None,
            Some(json!("isolated-input")),
        )
        .await?;
    let isolated_runtime = runtime.clone();
    runtime
        .with_scope_stack(&isolated, || async move {
            isolated_runtime
                .emit_mark(
                    "fixture.worker.isolated.mark",
                    Some(json!("isolated")),
                    None,
                )
                .await
        })
        .await?;
    runtime
        .pop_scope(&isolated_scope, Some(json!("isolated-output")), None)
        .await?;
    runtime.drop_scope_stack(&isolated).await
}

fn mark_llm_request(mut request: LlmRequest, key: &str) -> LlmRequest {
    request.content = mark_json(request.content, key);
    request
}

fn mark_json(mut value: Json, key: &str) -> Json {
    if let Json::Object(object) = &mut value {
        object.insert(key.into(), json!(true));
    }
    value
}

#[tokio::main]
async fn main() {
    if std::env::var_os("NEMO_RELAY_TEST_FIXTURE_IDLE_CHILD").is_some() {
        std::thread::sleep(std::time::Duration::from_secs(600));
        return;
    }
    if let Err(error) = serve_plugin(FixtureWorkerPlugin).await {
        eprintln!("fixture worker failed: {error}");
        std::process::exit(1);
    }
}

fn register_snapshot_hooks(ctx: &mut PluginContext, runtime: nemo_relay_worker::PluginRuntime) {
    let tool_runtime = runtime.clone();
    ctx.register_tool_execution_intercept(
        "fixture_snapshot_tool_execution",
        -1,
        move |context, next: ToolNext| {
            let runtime = tool_runtime.clone();
            async move {
                let snapshot = runtime.current_scope_stack_snapshot().await?;
                let tool_call_id = context.tool_call_id().map(str::to_owned);
                let mut result = next.call(context.into_args()).await?;
                result.result["scope_stack_snapshot"] = serde_json::to_value(snapshot)?;
                result.result["snapshot_tool_call_id"] = serde_json::to_value(tool_call_id)?;
                Ok(ToolExecutionInterceptOutcome::from(result))
            }
        },
    );
    ctx.register_llm_execution_intercept(
        "fixture_snapshot_llm_execution",
        -1,
        move |_name, request, _context, next: LlmNext| {
            let runtime = runtime.clone();
            async move {
                let snapshot = runtime.current_scope_stack_snapshot().await?;
                let mut response = next.call(request).await?;
                response["scope_stack_snapshot"] = serde_json::to_value(snapshot)?;
                Ok(response)
            }
        },
    );
}

fn fixture_openshell_check(input: HookInput) -> Result<HookOutcome, String> {
    let mut state: serde_json::Value = if input.state.is_empty() {
        serde_json::json!({"counter": 0})
    } else {
        serde_json::from_slice(&input.state).map_err(|error| error.to_string())?
    };
    let event = serde_json::to_value(&input.event).map_err(|error| error.to_string())?;
    let phase = event["phase"].as_str().ok_or("missing hook phase")?;
    for (name, value) in input
        .context
        .headers
        .iter()
        .chain(&input.context.request_headers)
    {
        if name.eq_ignore_ascii_case("x-relay-smoke-case") {
            state["case"] = value.clone().into();
        }
        if name.eq_ignore_ascii_case("x-relay-smoke-run") {
            state["run_id"] = value.clone().into();
        }
    }
    if let HookEvent::WebSocketText { text, .. } = &input.event {
        let message: serde_json::Value =
            serde_json::from_str(text).map_err(|error| error.to_string())?;
        for (key, metadata_key) in [("case", "relay_smoke_case"), ("run_id", "relay_smoke_run")] {
            if let Some(value) = message["metadata"].get(metadata_key) {
                state[key] = value.clone();
            }
        }
    }
    let counter = state["counter"].as_u64().ok_or("invalid state counter")?;
    if matches!(input.context.hook, Hook::HttpRequest) {
        let expected_counter = match &input.event {
            HookEvent::HttpHead { .. } => {
                if !input.state.is_empty() {
                    return Err(
                        "HTTP request preflight received state from another exchange".into(),
                    );
                }
                state["request_id"] = input.context.request_id.clone().into();
                Some(0)
            }
            HookEvent::HttpBegin { .. } => Some(1),
            HookEvent::HttpBody { .. } => Some(2),
            _ => None,
        };
        if let Some(expected_counter) = expected_counter
            && (counter != expected_counter
                || state["request_id"].as_str() != Some(input.context.request_id.as_str()))
        {
            return Err(format!(
                "HTTP request phase {phase} lost or shared exchange state: expected counter {expected_counter}, got {counter}"
            ));
        }
    }
    let case_name = state["case"].as_str().unwrap_or("").to_owned();
    let evidence = serde_json::json!({
        "producer": PRODUCER, "case": case_name, "run_id": state["run_id"],
        "request_id": input.context.request_id, "session_id": input.context.session_id,
        "phase": phase, "counter_before": counter,
        "model_status": event.get("model").and_then(|model| model.get("status")),
        "state_in_bytes": input.state.len()
    });
    eprintln!(
        "HOOK_RECEIVED\n{}\n",
        serde_json::to_string_pretty(&evidence).map_err(|error| error.to_string())?
    );
    let decision = fixture_openshell_decision(&input, &case_name)?;
    state["counter"] = counter
        .checked_add(1)
        .ok_or("state counter overflow")?
        .into();
    let state = serde_json::to_vec(&state).map_err(|error| error.to_string())?;
    let outcome = HookOutcome { decision, state };
    let evidence = serde_json::json!({
        "producer": PRODUCER, "case": case_name, "run_id": evidence["run_id"],
        "request_id": input.context.request_id, "session_id": input.context.session_id,
        "phase": phase, "decision": outcome.decision, "counter_after": counter + 1
    });
    eprintln!(
        "DECISION_RETURNED\n{}\n",
        serde_json::to_string_pretty(&evidence).map_err(|error| error.to_string())?
    );
    Ok(outcome)
}

fn fixture_openshell_decision(input: &HookInput, case_name: &str) -> Result<HookDecision, String> {
    if input.context.path == "/relay-fixture/error" || case_name == "http_callback_error" {
        return Err("intentional OpenShell fixture callback error".into());
    }
    if input.context.path == "/relay-fixture/invalid" {
        return Ok(HookDecision::ReplaceText {
            text: "invalid at preflight".into(),
        });
    }
    match &input.event {
        HookEvent::HttpHead { .. } if case_name == "http_request_head_deny" => {
            Ok(HookDecision::Deny)
        }
        HookEvent::HttpHead { .. }
            if matches!(input.context.hook, Hook::HttpResponse)
                || case_name == "http_request_raw_rewrite" =>
        {
            Ok(HookDecision::InspectBody)
        }
        HookEvent::HttpHead { .. } => Ok(HookDecision::InspectModelRequest),
        HookEvent::WebSocketUpgrade { subprotocols, .. } => {
            if subprotocols
                .iter()
                .any(|value| value.starts_with("relay-smoke-deny-"))
            {
                return Ok(HookDecision::Deny);
            }
            Ok(HookDecision::InspectModelRequest)
        }
        HookEvent::HttpBody { .. } | HookEvent::WebSocketText { .. }
            if matches!(case_name, "http_request_deny" | "websocket_deny") =>
        {
            Ok(HookDecision::Deny)
        }
        HookEvent::HttpBody { data, .. } if case_name == "http_request_raw_rewrite" => {
            let replacement = fixture_rewrite(data)?;
            Ok(HookDecision::ReplaceBytes { data: replacement })
        }
        HookEvent::WebSocketText { text, .. } if case_name == "websocket_raw_rewrite" => {
            let replacement = fixture_rewrite(text.as_bytes())?;
            Ok(HookDecision::ReplaceText {
                text: String::from_utf8(replacement).map_err(|error| error.to_string())?,
            })
        }
        _ => Ok(HookDecision::Allow),
    }
}

fn fixture_rewrite(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut document: serde_json::Value =
        serde_json::from_slice(data).map_err(|error| error.to_string())?;
    let metadata = document["metadata"]
        .as_object_mut()
        .ok_or("missing synthetic smoke metadata")?;
    metadata.insert("relay_smoke_marker".into(), "raw-request-rewritten".into());
    serde_json::to_vec(&document).map_err(|error| error.to_string())
}
