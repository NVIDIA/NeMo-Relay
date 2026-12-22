// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Integration coverage for gRPC worker dynamic plugins.

use crate::test_support::plugin_host as plugin_host_test_support;

use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use futures::StreamExt;
use nemo_relay_codecs::openai_chat::OpenAIChatCodec;
use nemo_relay_observability::otel_logs::OpenTelemetryLogConfig;
use nemo_relay_observability::otel_metrics::OpenTelemetryMetricConfig;
use nemo_relay_plugin_host::dynamic::{
    DynamicPluginKind, VerifiedDynamicPluginSpec, WorkerPluginActivation, WorkerPluginLoadSpec,
    load_worker_plugins, load_worker_plugins_with_diagnostics,
};
use nemo_relay_plugin_host::{PluginComponentSpec, PluginConfig, list_plugin_kinds};
use nemo_relay_runtime::api::event::{Event, ScopeCategory};
use nemo_relay_runtime::api::llm::{
    LlmCallExecuteParams, LlmRequest, LlmStreamCallExecuteParams, llm_call_execute,
    llm_stream_call_execute,
};
use nemo_relay_runtime::api::runtime::LlmCodecIdentity;
use nemo_relay_runtime::api::runtime::{LlmJsonStream, TASK_SCOPE_STACK, create_scope_stack};
use nemo_relay_runtime::api::scope::{
    EmitMarkEventParams, PopScopeParams, PushScopeParams, ScopeType, event, pop_scope, push_scope,
};
use nemo_relay_runtime::api::subscriber::{
    deregister_subscriber, flush_subscribers, register_subscriber,
};
use nemo_relay_runtime::api::tool::{
    ToolCallExecuteParams, ToolExecutionResult, tool_call_execute, tool_request_intercepts,
};
use nemo_relay_types::codec::request::AnnotatedLlmRequest;
use nemo_relay_types::codec::response::AnnotatedLlmResponse;
use nemo_relay_types::codec::traits::{LlmCodec, LlmResponseCodec};
use nemo_relay_types::error::Result as FlowResult;
use opentelemetry_proto::tonic::collector::metrics::v1::ExportMetricsServiceRequest;
use plugin_host_test_support::{test_close_plugin_host, test_initialize_plugin_host_exact};
use prost::Message;
use serde_json::{Map, Value as Json, json};
use sha2::{Digest, Sha256};
use tempfile::TempDir;
use uuid::Uuid;

static WORKER_PLUGIN_TEST_LOCK: tokio::sync::Mutex<()> = tokio::sync::Mutex::const_new(());
const MESSAGE_LIMIT_CHILD_ENV: &str = "NEMO_RELAY_TEST_LARGE_MESSAGE_CHILD";
const MESSAGE_LIMIT_DEFAULT_ENV: &str = "NEMO_RELAY_TEST_PLUGIN_MESSAGE_BYTES";
const MESSAGE_LIMIT_NAMED_ENV: &str = "NEMO_RELAY_TEST_PLUGIN_NAMED_MESSAGE_BYTES";

fn enabled_worker_diagnostics() -> nemo_relay_diagnostics::Diagnostics {
    use nemo_relay_diagnostics::{Diagnostics, DiagnosticsSettings, SourceIdentity};
    Diagnostics::from_settings(
        SourceIdentity {
            instance_id: Uuid::now_v7(),
            process_id: None,
            process_role: "test".into(),
            relay_version: "test".into(),
        },
        DiagnosticsSettings {
            enabled: true,
            ..Default::default()
        },
    )
    .unwrap()
}

fn worker_diagnostic_snapshot(
    context: &nemo_relay_diagnostics::Diagnostics,
) -> nemo_relay_diagnostics::DiagnosticSnapshot {
    context
        .snapshot(&nemo_relay_diagnostics::DiagnosticQuery::default())
        .unwrap()
        .to_snapshot()
        .unwrap()
}

fn assert_worker_stage_failure(
    diagnostics: &nemo_relay_diagnostics::Diagnostics,
    plugin_id: &str,
    code: &str,
    class: &str,
    phase: &str,
    failed_stage_success: &str,
) {
    let snapshot = worker_diagnostic_snapshot(diagnostics);
    let failures = snapshot
        .events
        .iter()
        .filter(|event| event.code() == code)
        .collect::<Vec<_>>();
    assert_eq!(failures.len(), 1, "{code}");
    let event = failures[0];
    assert_eq!(event.count.get(), 1);
    assert_eq!(event.classification.failure_class(), Some(class));
    assert_eq!(event.context.phase.as_ref().unwrap().as_str(), phase);
    assert_eq!(
        event.context.execution.as_ref().unwrap().as_str(),
        "worker_protocol"
    );
    let component = snapshot
        .components
        .iter()
        .find(|component| component.identity.instance_id == event.component.instance_id)
        .unwrap();
    assert_eq!(
        component.identity.key,
        format!("plugin.worker_protocol.{plugin_id}")
    );
    let instance = event.origin.ownership.plugin_instance_id.unwrap();
    assert_eq!(
        component.since_refresh.ownership.plugin_instance_id,
        Some(instance)
    );
    assert!(snapshot.events.iter().all(|event| {
        event.origin.ownership.plugin_instance_id == Some(instance)
            && event.code() != failed_stage_success
    }));
    assert!(
        !std::env::temp_dir()
            .join(format!("nmrw-{}", instance.simple()))
            .exists(),
        "failed activation must release its endpoint directory"
    );
}

fn enable_operational_logs() {
    log::set_max_level(log::LevelFilter::Info);
}

struct CapturedOtlpRequest {
    path: String,
    body: Vec<u8>,
}

fn capture_one_otlp_request(
    listener: std::net::TcpListener,
) -> std::sync::mpsc::Receiver<CapturedOtlpRequest> {
    use std::io::{Read, Write};

    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("collector should accept request");
        let mut bytes = Vec::new();
        let mut buffer = [0_u8; 4_096];
        let (header_end, content_length) = loop {
            let count = stream.read(&mut buffer).expect("collector should read");
            assert!(count > 0, "collector closed before request headers");
            bytes.extend_from_slice(&buffer[..count]);
            if let Some(offset) = bytes.windows(4).position(|window| window == b"\r\n\r\n") {
                let header_end = offset + 4;
                let headers = String::from_utf8_lossy(&bytes[..header_end]);
                let content_length = headers
                    .lines()
                    .find_map(|line| {
                        let (name, value) = line.split_once(':')?;
                        name.eq_ignore_ascii_case("content-length")
                            .then(|| value.trim().parse::<usize>().ok())
                            .flatten()
                    })
                    .unwrap_or(0);
                break (header_end, content_length);
            }
        };
        while bytes.len() < header_end + content_length {
            let count = stream
                .read(&mut buffer)
                .expect("collector should read body");
            assert!(count > 0, "collector closed before request body");
            bytes.extend_from_slice(&buffer[..count]);
        }
        let headers = String::from_utf8_lossy(&bytes[..header_end]);
        let path = headers
            .lines()
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .expect("request path")
            .to_string();
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
            .expect("collector should respond");
        sender
            .send(CapturedOtlpRequest {
                path,
                body: bytes[header_end..header_end + content_length].to_vec(),
            })
            .expect("capture receiver should remain available");
    });
    receiver
}

#[test]
fn worker_activation_with_no_specs_is_empty() {
    let activation = load_worker_plugins(Vec::<WorkerPluginLoadSpec>::new())
        .expect("empty worker activation should succeed");
    assert!(activation.is_empty());
    activation.clear();
}

#[tokio::test]
async fn worker_sdk_records_into_selected_host_context_and_survives_plugin_cleanup() {
    use nemo_relay_diagnostics::*;
    use nemo_relay_plugin_host::dynamic::load_worker_plugins_with_diagnostics;
    use std::sync::atomic::{AtomicUsize, Ordering};
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let fixture = build_fixture_worker();
    let (_manifest_dir, manifest_ref) = write_manifest(fixture.binary_path());
    let diagnostics = Diagnostics::from_settings(
        SourceIdentity {
            instance_id: Uuid::now_v7(),
            process_id: None,
            process_role: "test".into(),
            relay_version: "test".into(),
        },
        DiagnosticsSettings {
            enabled: true,
            ..Default::default()
        },
    )
    .unwrap();
    let projected = Arc::new(AtomicUsize::new(0));
    let calls = projected.clone();
    let _projection = diagnostics
        .subscribe_projection(move |_| {
            calls.fetch_add(1, Ordering::Relaxed);
        })
        .unwrap();
    let activation = load_worker_plugins_with_diagnostics(
        [WorkerPluginLoadSpec {
            plugin_id: "fixture_worker".into(),
            manifest_ref: manifest_ref.to_string_lossy().into_owned(),
            environment_ref: None,
            config: Map::from_iter([("emit_internal_diagnostics".into(), json!(true))]),
        }],
        &diagnostics,
    )
    .unwrap();
    let snapshot = diagnostics
        .snapshot(&DiagnosticQuery::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    let remote = snapshot
        .components
        .iter()
        .find(|component| component.identity.key == "fixture.internal")
        .unwrap();
    assert_eq!(remote.lifetime.totals.occurrences_total.value.get(), 5);
    assert_eq!(remote.lifetime.totals.recorded_events_total.value.get(), 2);
    assert_eq!(
        snapshot
            .events
            .iter()
            .filter(|event| event.remote.is_some())
            .count(),
        2
    );
    activation.clear();
    assert_eq!(projected.load(Ordering::Relaxed), 0);
    let after = diagnostics
        .snapshot(&DiagnosticQuery::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    let remote = after
        .components
        .iter()
        .find(|component| component.identity.key == "fixture.internal")
        .unwrap();
    assert!(remote.closed_at.is_some());
    assert_eq!(remote.lifetime.totals.occurrences_total.value.get(), 5);
    assert!(
        diagnostics
            .register_component(ComponentRegistration::new("after_cleanup", &[]))
            .is_ok()
    );
}

#[tokio::test]
async fn worker_registration_discovers_static_observability() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let fixture = build_fixture_worker();
    let (_manifest_dir, manifest_ref) = write_manifest(fixture.binary_path());
    let collector = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    collector.set_nonblocking(true).unwrap();
    let endpoint = format!("http://{}/v1/traces", collector.local_addr().unwrap());
    let config: PluginConfig = serde_json::from_value(json!({
        "components": [{"kind": "observability", "enabled": true, "config": {
            "opentelemetry": {"enabled": true, "endpoints": [{
                "type": "gen_ai", "endpoint": endpoint
            }]}
        }}]
    }))
    .unwrap();
    let spec = VerifiedDynamicPluginSpec {
        plugin_id: "fixture_worker".into(),
        kind: DynamicPluginKind::Worker,
        manifest_ref: manifest_ref.to_string_lossy().into_owned(),
        environment_ref: None,
        config: Map::from_iter([("discover_observability".into(), json!(true))]),
    };
    let mut failing_spec = spec.clone();
    failing_spec
        .config
        .insert("register_error".into(), json!(true));
    let error =
        crate::PluginHostActivation::initialize_with_verified_specs(config.clone(), [failing_spec])
            .await
            .err()
            .expect("registration failure must abort activation");
    assert!(
        error
            .to_string()
            .contains("fixture registration error requested"),
        "{error}"
    );
    assert!(
        nemo_relay_runtime::api::registry::list_runtime_registrations(None)
            .unwrap()
            .is_empty()
    );
    assert!(
        !list_plugin_kinds()
            .iter()
            .any(|kind| kind == "fixture_worker")
    );

    let (mut activation, _) =
        crate::PluginHostActivation::initialize_with_verified_specs(config, [spec])
            .await
            .expect("worker must discover static subscribers during Register after rollback");
    TASK_SCOPE_STACK
        .scope(create_scope_stack(), async {
            let scope = push_scope(
                PushScopeParams::builder()
                    .scope_type(ScopeType::Agent)
                    .name("gated-worker-registration")
                    .build(),
            )
            .unwrap();
            pop_scope(PopScopeParams::builder().handle_uuid(&scope.uuid).build()).unwrap();
        })
        .await;
    flush_subscribers().expect("gated events should finish delivery");
    activation.close().expect("host should close cleanly");
    assert_eq!(
        collector.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock,
        "the discovered gate must prevent OTLP export"
    );
    assert!(
        nemo_relay_runtime::api::registry::list_runtime_registrations(None)
            .unwrap()
            .is_empty()
    );
}

#[tokio::test]
async fn plugin_host_activation_owns_worker_lifecycle() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let fixture = build_fixture_worker();
    let (_manifest_dir, manifest_ref) = write_manifest(fixture.binary_path());
    let (mut activation, report) = crate::PluginHostActivation::initialize_with_verified_specs(
        PluginConfig::default(),
        [VerifiedDynamicPluginSpec {
            plugin_id: "fixture_worker".into(),
            kind: DynamicPluginKind::Worker,
            manifest_ref: manifest_ref.to_string_lossy().into_owned(),
            environment_ref: None,
            config: Map::new(),
        }],
    )
    .await
    .expect("worker plugin host should activate");

    assert!(activation.is_active());
    assert!(!report.has_errors());
    assert!(
        list_plugin_kinds()
            .iter()
            .any(|kind| kind == "fixture_worker")
    );
    let rewritten = tool_request_intercepts("worker-host-tool", json!({ "input": true }))
        .await
        .expect("worker host intercept should run");
    assert_eq!(rewritten["worker_plugin"], true);

    activation.close().expect("worker plugin host should close");
    assert!(
        !list_plugin_kinds()
            .iter()
            .any(|kind| kind == "fixture_worker")
    );
    let unchanged = tool_request_intercepts("worker-host-tool", json!({ "input": true }))
        .await
        .expect("cleared worker intercept chain should be empty");
    assert_eq!(unchanged, json!({ "input": true }));
}

#[tokio::test]
async fn rust_worker_event_metadata_injector_enriches_events_and_is_removed_on_clear() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let fixture = build_fixture_worker();
    let (_manifest_dir, manifest_ref) = write_manifest(fixture.binary_path());
    let (mut activation, report) = crate::PluginHostActivation::initialize_with_verified_specs(
        PluginConfig::default(),
        [VerifiedDynamicPluginSpec {
            plugin_id: "fixture_worker".into(),
            kind: DynamicPluginKind::Worker,
            manifest_ref: manifest_ref.to_string_lossy().into_owned(),
            environment_ref: None,
            config: Map::from_iter([("event_metadata_injector_only".into(), json!(true))]),
        }],
    )
    .await
    .expect("worker plugin host should activate");
    assert!(!report.has_errors());

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    let subscriber_name = "rust_worker_event_metadata_injector_events";
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .expect("test subscriber should register");
    event(
        EmitMarkEventParams::builder()
            .name("external-plugin-event-metadata-injection-worker-before-clear")
            .metadata(json!({"existing": true}))
            .build(),
    )
    .expect("mark should emit");
    flush_subscribers().expect("injected mark should flush");
    let injected = find_event(
        &events.lock().unwrap(),
        "external-plugin-event-metadata-injection-worker-before-clear",
        None,
    )
    .clone();
    assert_eq!(injected.metadata().unwrap()["existing"], true);
    assert_eq!(
        injected.metadata().unwrap()["external.injector.transport"],
        "rust_grpc_worker"
    );

    activation.close().expect("worker plugin host should close");
    event(
        EmitMarkEventParams::builder()
            .name("external-plugin-event-metadata-injection-worker-after-clear")
            .metadata(json!({"existing": true}))
            .build(),
    )
    .expect("post-clear mark should emit");
    flush_subscribers().expect("post-clear mark should flush");
    let events = events.lock().unwrap();
    let after_clear = find_event(
        &events,
        "external-plugin-event-metadata-injection-worker-after-clear",
        None,
    );
    assert_eq!(after_clear.metadata().unwrap(), &json!({"existing": true}));
    drop(events);
    deregister_subscriber(subscriber_name).expect("test subscriber should deregister");
}

#[tokio::test]
async fn rust_worker_conditional_middleware_callback_controls_target_and_cleans_up() {
    // A synchronous scope lock deadlock cannot be cancelled by a Tokio timeout.
    // Bound the entire reproduction, including worker shutdown, in a child process.
    const CHILD_ENV: &str = "NEMO_RELAY_TEST_COMPACTION_GATE_CHILD";
    if std::env::var_os(CHILD_ENV).is_none() {
        let mut child = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "rust_worker_conditional_middleware_callback_controls_target_and_cleans_up",
                "--nocapture",
            ])
            .env(CHILD_ENV, "1")
            .spawn()
            .expect("compaction regression process should start");
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(20);
        loop {
            if let Some(status) = child.try_wait().expect("regression process should poll") {
                assert!(status.success(), "compaction regression failed: {status}");
                return;
            }
            if std::time::Instant::now() >= deadline {
                // The fixture worker is owned by the reproduction process. Kill it
                // before killing its deadlocked host, which cannot run Drop cleanup.
                let processes = sysinfo::System::new_all();
                let host_pid = sysinfo::Pid::from_u32(child.id());
                for process in processes.processes().values() {
                    if process.parent() == Some(host_pid) {
                        let _ = process.kill();
                    }
                }
                child
                    .kill()
                    .expect("deadlocked regression process should stop");
                child.wait().expect("regression process should be reaped");
                panic!("compaction or worker shutdown failed to complete within 20 seconds");
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    }
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let target_name = "fixture_worker_gate_target";
    let deliveries = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let captured = Arc::clone(&deliveries);
    register_subscriber(
        target_name,
        Arc::new(move |_| {
            captured.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        }),
    )
    .expect("gate target subscriber should register");
    let events = Arc::new(Mutex::new(Vec::<String>::new()));
    let captured = events.clone();
    let observer_name = "worker_compaction_gate_observer";
    register_subscriber(
        observer_name,
        Arc::new(move |event| {
            captured.lock().unwrap().push(event.name().to_owned());
        }),
    )
    .expect("compaction observer should register");

    let fixture = build_fixture_worker();
    let (_manifest_dir, manifest_ref) = write_manifest(fixture.binary_path());
    let (mut activation, report) = crate::PluginHostActivation::initialize_with_verified_specs(
        PluginConfig::default(),
        [VerifiedDynamicPluginSpec {
            plugin_id: "fixture_worker".into(),
            kind: DynamicPluginKind::Worker,
            manifest_ref: manifest_ref.to_string_lossy().into_owned(),
            environment_ref: None,
            config: Map::new(),
        }],
    )
    .await
    .expect("worker plugin host should activate");
    assert!(!report.has_errors());

    let names = [
        "worker-gate-active",
        "worker-before-compaction",
        "compaction",
        "compaction",
        "worker-after-compaction",
    ];
    for name in names {
        event(EmitMarkEventParams::builder().name(name).build())
            .expect("gated mark should emit without deadlocking");
    }
    flush_subscribers().expect("gated mark should flush");
    assert_eq!(deliveries.load(std::sync::atomic::Ordering::SeqCst), 0);
    assert_eq!(*events.lock().unwrap(), names);

    activation.close().expect("worker plugin host should close");
    event(
        EmitMarkEventParams::builder()
            .name("worker-gate-cleared")
            .build(),
    )
    .expect("post-clear mark should emit");
    flush_subscribers().expect("post-clear mark should flush");
    assert_eq!(deliveries.load(std::sync::atomic::Ordering::SeqCst), 1);
    deregister_subscriber(target_name).expect("gate target subscriber should deregister");
    deregister_subscriber(observer_name).expect("compaction observer should deregister");
}

#[tokio::test]
async fn eager_worker_gates_apply_before_component_registration() {
    use nemo_relay_runtime::api::registry::{
        RuntimeRegistrationKind, runtime_registration_is_enabled,
    };

    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let fixture = build_fixture_worker();
    let (_dir, manifest_ref) = write_manifest(fixture.binary_path());
    let target = || {
        runtime_registration_is_enabled(
            RuntimeRegistrationKind::Subscriber,
            "fixture_worker_gate_target",
        )
    };
    let activation = load_worker_plugins([WorkerPluginLoadSpec {
        plugin_id: "fixture_worker".into(),
        manifest_ref: manifest_ref.to_string_lossy().into_owned(),
        environment_ref: None,
        config: Map::new(),
    }])
    .unwrap();
    assert!(!target());
    activation.clear();
    assert!(target());
}

#[tokio::test]
async fn rust_worker_event_metadata_injector_error_preserves_event_delivery() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let fixture = build_fixture_worker();
    let (_manifest_dir, manifest_ref) = write_manifest(fixture.binary_path());
    let (mut activation, _) = crate::PluginHostActivation::initialize_with_verified_specs(
        PluginConfig::default(),
        [VerifiedDynamicPluginSpec {
            plugin_id: "fixture_worker".into(),
            kind: DynamicPluginKind::Worker,
            manifest_ref: manifest_ref.to_string_lossy().into_owned(),
            environment_ref: None,
            config: Map::from_iter([
                ("event_metadata_injector_only".into(), json!(true)),
                ("event_metadata_injector_error".into(), json!(true)),
            ]),
        }],
    )
    .await
    .expect("worker plugin host should activate");

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    let subscriber_name = "rust_worker_event_metadata_injector_error_events";
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .expect("test subscriber should register");
    event(
        EmitMarkEventParams::builder()
            .name("external-plugin-event-metadata-injection-worker-error")
            .metadata(json!({"existing": true}))
            .build(),
    )
    .expect("mark should emit");
    flush_subscribers().expect("failed injector must not block delivery");
    let events = events.lock().unwrap();
    let delivered = find_event(
        &events,
        "external-plugin-event-metadata-injection-worker-error",
        None,
    );
    assert_eq!(delivered.metadata().unwrap(), &json!({"existing": true}));
    drop(events);

    deregister_subscriber(subscriber_name).expect("test subscriber should deregister");
    activation.close().expect("worker plugin host should close");
}

#[tokio::test]
async fn rust_worker_event_metadata_injector_process_exit_preserves_event_delivery() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let fixture = build_fixture_worker();
    let (dir, manifest_ref) = write_manifest(fixture.binary_path());
    let entered = dir.path().join("entered.json");
    std::fs::write(dir.path().join("release"), "").unwrap();
    let (mut activation, _) = crate::PluginHostActivation::initialize_with_verified_specs(
        PluginConfig::default(),
        [VerifiedDynamicPluginSpec {
            plugin_id: "fixture_worker".into(),
            kind: DynamicPluginKind::Worker,
            manifest_ref: manifest_ref.to_string_lossy().into_owned(),
            environment_ref: None,
            config: Map::from_iter([
                ("event_metadata_injector_only".into(), json!(true)),
                ("exit_in_event_metadata_injector".into(), json!(true)),
                ("register_gate_directory".into(), json!(dir.path())),
            ]),
        }],
    )
    .await
    .expect("worker plugin host should activate");

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    let subscriber_name = "rust_worker_event_metadata_injector_process_exit_events";
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .expect("test subscriber should register");
    std::fs::remove_file(&entered).unwrap();
    event(
        EmitMarkEventParams::builder()
            .name("external-plugin-event-metadata-injection-worker-process-exit")
            .metadata(json!({"existing": true}))
            .build(),
    )
    .expect("mark should emit");
    flush_subscribers().expect("terminated worker must not block delivery");
    {
        let events = events.lock().unwrap();
        let delivered = find_event(
            &events,
            "external-plugin-event-metadata-injection-worker-process-exit",
            None,
        );
        assert_eq!(delivered.metadata().unwrap(), &json!({"existing": true}));
    }

    deregister_subscriber(subscriber_name).expect("test subscriber should deregister");
    let health = activation.required_worker_health(|_| true);
    // The failing RPC can return before the original worker's exit is visible.
    wait_for_worker_recovery(|| entered.is_file() && health.is_ready()).await;
    activation.close().expect("recovered host should close");
}

#[tokio::test]
async fn worker_gate_applies_to_marks_emitted_during_register() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    const MARK: &str = "fixture-register-gated-mark";
    const TARGET: &str = "fixture_register_gate_target";
    const OBSERVER: &str = "fixture_register_gate_observer";

    let target_deliveries = Arc::new(Mutex::new(Vec::new()));
    let observer_deliveries = Arc::new(Mutex::new(Vec::new()));
    for (name, deliveries) in [
        (TARGET, target_deliveries.clone()),
        (OBSERVER, observer_deliveries.clone()),
    ] {
        register_subscriber(
            name,
            Arc::new(move |event| {
                if event.name() == MARK {
                    deliveries.lock().unwrap().push(event.name().to_owned());
                }
            }),
        )
        .unwrap();
    }

    let fixture = build_fixture_worker();
    let (_dir, manifest_ref) = write_manifest(fixture.binary_path());
    let (mut activation, _) = crate::PluginHostActivation::initialize_with_verified_specs(
        PluginConfig::default(),
        [VerifiedDynamicPluginSpec {
            plugin_id: "fixture_worker".into(),
            kind: DynamicPluginKind::Worker,
            manifest_ref: manifest_ref.to_string_lossy().into_owned(),
            environment_ref: None,
            config: Map::from_iter([
                ("emit_gated_mark_during_register".into(), json!(true)),
                ("exit_in_tool_request".into(), json!(true)),
            ]),
        }],
    )
    .await
    .unwrap();
    flush_subscribers().unwrap();
    assert_eq!(*observer_deliveries.lock().unwrap(), [MARK]);
    assert!(target_deliveries.lock().unwrap().is_empty());

    let health = activation.required_worker_health(|_| true);
    tool_request_intercepts("terminate-worker", json!({}))
        .await
        .unwrap_err();
    // A callback can fail before the host observes the worker process exit.
    wait_for_worker_recovery(|| {
        observer_deliveries.lock().unwrap().len() >= 2 && health.is_ready()
    })
    .await;
    flush_subscribers().unwrap();
    assert_eq!(*observer_deliveries.lock().unwrap(), [MARK, MARK]);
    assert!(target_deliveries.lock().unwrap().is_empty());
    activation.close().unwrap();
    deregister_subscriber(TARGET).unwrap();
    deregister_subscriber(OBSERVER).unwrap();
}

#[tokio::test]
async fn worker_relaunch_rechecks_the_verified_snapshot_before_spawning() {
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

    const LATE_SUBSCRIBER: &str = "fixture_late_subscriber";

    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let fixture = build_fixture_worker();
    let (dir, manifest_ref) = write_manifest(fixture.binary_path());
    let entered = dir.path().join("entered.json");
    let worker_path =
        ["tools one", "tools two"].map(|name| dir.path().join(name).to_str().unwrap().to_owned());
    let expected_path = std::env::join_paths(&worker_path).unwrap();
    std::fs::write(dir.path().join("release"), "").unwrap();
    let verified = Arc::new(AtomicBool::new(true));
    let attempts = Arc::new(AtomicUsize::new(0));
    let verifier: crate::WorkerSnapshotVerifier = Arc::new({
        let verified = verified.clone();
        let attempts = attempts.clone();
        move || {
            let valid = verified.load(Ordering::Acquire);
            attempts.fetch_add(1, Ordering::Release);
            if valid {
                Ok(())
            } else {
                Err(crate::PluginError::InvalidConfig(
                    "test snapshot changed".into(),
                ))
            }
        }
    });
    let (mut activation, _) = crate::PluginHostActivation::initialize_with_worker_snapshots(
        PluginConfig::default(),
        [VerifiedDynamicPluginSpec {
            plugin_id: "fixture_worker".into(),
            kind: DynamicPluginKind::Worker,
            manifest_ref: manifest_ref.to_string_lossy().into_owned(),
            environment_ref: None,
            config: Map::from_iter([
                ("exit_in_tool_request".into(), json!(true)),
                (
                    "expected_worker_path".into(),
                    json!(expected_path.to_str().unwrap()),
                ),
                ("test_registration_discovery".into(), json!(true)),
                ("register_gate_directory".into(), json!(dir.path())),
            ]),
        }],
        std::collections::HashMap::from([(
            "fixture_worker".into(),
            crate::VerifiedWorkerSnapshot {
                verify: verifier,
                worker_path: Some(Vec::from(worker_path)),
            },
        )]),
    )
    .await
    .unwrap();
    let health = activation.required_worker_health(|_| true);
    let initial = attempts.load(Ordering::Acquire);
    register_subscriber(LATE_SUBSCRIBER, Arc::new(|_| {})).unwrap();
    std::fs::remove_file(&entered).unwrap();
    verified.store(false, Ordering::Release);
    tool_request_intercepts("terminate-worker", json!({}))
        .await
        .unwrap_err();

    wait_for_worker_recovery(|| attempts.load(Ordering::Acquire) > initial).await;
    assert!(!entered.exists());
    assert!(!health.is_ready());
    verified.store(true, Ordering::Release);
    wait_for_worker_recovery(|| health.is_ready()).await;
    assert!(entered.is_file());
    let discovery = tool_request_intercepts("discover-later-subscriber", json!({}))
        .await
        .unwrap();
    assert_eq!(discovery["found"], true);
    deregister_subscriber(LATE_SUBSCRIBER).unwrap();
    activation.close().unwrap();
}

#[tokio::test]
async fn python_worker_recovers_after_exit_and_keeps_policy() {
    let Some(environment_ref) = std::env::var_os("NEMO_RELAY_PYTHON_PLUGIN_TEST_ENVIRONMENT")
    else {
        eprintln!("skipping managed Python worker crash test; test environment is unset");
        return;
    };
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let (dir, manifest_ref) = write_worker_manifest(
        "examples.python_grpc_worker",
        &supported_relay_requirement(),
        "python",
        "recovery_worker:main",
    );
    std::fs::write(
        dir.path().join("recovery_policy.py"),
        "DENIAL = 'test policy denied the tool'\n",
    )
    .unwrap();
    std::fs::write(
        dir.path().join("recovery_worker.py"),
        r#"
import asyncio
import os
from pathlib import Path

from nemo_relay_plugin import WorkerPlugin, serve_plugin
from recovery_policy import DENIAL

root = Path(__file__).parent

class PolicyWorker(WorkerPlugin):
    plugin_id = "examples.python_grpc_worker"

    async def register(self, ctx, config):
        if (root / "crashed").exists():
            if not (root / "first_restart").exists():
                (root / "first_restart").touch()
                ctx.register_tool_conditional_execution_guardrail("wrong-policy", lambda name, args: None)
                return
            (root / "restarting").touch()
            while not (root / "release").exists():
                await asyncio.sleep(0.02)

            assert len(ctx.restored_middleware_gates) == 1
            gate = ctx.restored_middleware_gates[0]
            assert gate.name == "python-runtime-gate"
            assert await ctx.runtime.deregister_conditional_middleware_guardrail(gate.handle)

        async def check_tool(name, args):
            if name == "terminate-worker":
                from nemo_relay_plugin import RuntimeRegistrationKind
                await ctx.runtime.register_conditional_middleware_guardrail(
                    "python-runtime-gate", {RuntimeRegistrationKind.SUBSCRIBER},
                    "python-recovery-target", lambda kinds, target: DENIAL,
                )
                (root / "crashed").touch()
                os._exit(44)
            return DENIAL

        ctx.register_tool_conditional_execution_guardrail("tool-policy", check_tool)

async def main():
    await serve_plugin(PolicyWorker())
"#,
    )
    .unwrap();
    let (mut activation, _) = crate::PluginHostActivation::initialize_with_verified_specs(
        PluginConfig::default(),
        [VerifiedDynamicPluginSpec {
            plugin_id: "examples.python_grpc_worker".into(),
            kind: DynamicPluginKind::Worker,
            manifest_ref: manifest_ref.to_string_lossy().into_owned(),
            environment_ref: Some(
                PathBuf::from(environment_ref)
                    .to_string_lossy()
                    .into_owned(),
            ),
            config: Map::new(),
        }],
    )
    .await
    .expect("Python policy worker should activate");
    let health = activation.required_worker_health(|_| true);

    async fn call_tool(name: &str) -> FlowResult<ToolExecutionResult> {
        tool_call_execute(
            ToolCallExecuteParams::builder()
                .name(name.to_string())
                .args(json!({}))
                .func(Arc::new(|_| {
                    panic!("worker policy must prevent tool execution")
                }))
                .build(),
        )
        .await
    }

    assert!(health.is_ready());
    assert!(!dir.path().join("__pycache__").exists());
    assert!(call_tool("terminate-worker").await.is_err());
    wait_for_worker_recovery(|| dir.path().join("restarting").is_file()).await;
    assert!(!health.is_ready());
    assert!(call_tool("protected-tool").await.is_err());

    std::fs::write(dir.path().join("release"), "").unwrap();
    wait_for_worker_recovery(|| health.is_ready()).await;
    let error = call_tool("protected-tool").await.unwrap_err();
    assert!(
        error.to_string().contains("test policy denied the tool"),
        "{error}"
    );
    assert!(!dir.path().join("__pycache__").exists());
    activation
        .close()
        .expect("recovered Python worker should close");
}

async fn wait_for_worker_recovery(mut ready: impl FnMut() -> bool) {
    tokio::time::timeout(std::time::Duration::from_secs(5), async {
        while !ready() {
            tokio::time::sleep(std::time::Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("worker recovery step did not complete");
}

#[tokio::test]
async fn rust_worker_registers_and_invokes_all_current_surfaces() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let loaded = load_and_initialize_fixture(Map::new()).await;

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "worker_plugin_fixture_events",
        Arc::new(move |event| {
            captured.lock().unwrap().push(event.clone());
        }),
    )
    .expect("test subscriber should register");

    let stack = create_scope_stack();
    let (outer_uuid, rewritten, tool_result) = TASK_SCOPE_STACK
        .scope(stack, async {
            let outer = push_scope(
                PushScopeParams::builder()
                    .name("worker-plugin-test-outer")
                    .scope_type(ScopeType::Agent)
                    .build(),
            )
            .expect("outer scope should push");
            let outer_uuid = outer.uuid;
            let rewritten = tool_request_intercepts("demo_tool", json!({ "input": "value" }))
                .await
                .expect("worker request intercept should run");
            let expected = serde_json::to_value(
                nemo_relay_runtime::api::runtime::current_scope_stack_snapshot().unwrap(),
            )
            .unwrap();
            assert_eq!(rewritten["scope_stack_snapshot"], expected);
            assert_eq!(rewritten["scope_stack_snapshot_after"], expected);
            let retained = rewritten["scope_stack_snapshot"]["scopes"]
                .as_array()
                .unwrap();
            let inside = rewritten["scope_stack_snapshot_inside"]["scopes"]
                .as_array()
                .unwrap();
            assert_eq!(inside.len(), retained.len() + 1);
            assert_eq!(&inside[..retained.len()], retained.as_slice());
            assert_eq!(inside.last().unwrap()["scope_type"], "function");
            assert_eq!(retained.last().unwrap()["scope_id"], outer_uuid.to_string());
            let tool_result = tool_call_execute(
                ToolCallExecuteParams::builder()
                    .name("worker-fixture-tool")
                    .args(json!({ "input": "execute" }))
                    .func(Arc::new(|args| {
                        Box::pin(async move {
                            Ok(ToolExecutionResult::annotated(
                                json!({ "tool_callback": true, "args": args }),
                                json!({"source": "provider"}),
                            ))
                        })
                    }))
                    .build(),
            )
            .await
            .expect("worker tool middleware should run");
            pop_scope(PopScopeParams::builder().handle_uuid(&outer.uuid).build())
                .expect("outer scope should pop");
            (outer_uuid, rewritten, tool_result)
        })
        .await;

    assert_eq!(rewritten["worker_plugin"], true);
    assert_eq!(tool_result.result["tool_callback"], true);
    assert_eq!(tool_result.result["worker_plugin_tool_execution"], true);
    assert_eq!(tool_result.annotation, Some(json!({"source": "provider"})));
    assert_eq!(
        tool_result.result["args"]["worker_plugin_tool_execution_request"],
        true
    );

    flush_subscribers().expect("worker fixture events should flush");
    let captured_events = events.lock().unwrap().clone();
    assert_parent(
        &captured_events,
        "fixture.worker.mark",
        None,
        Some(outer_uuid),
    );
    assert_eq!(
        find_event(&captured_events, "fixture.worker.mark", None)
            .metadata()
            .unwrap()["worker_plugin_mark"],
        true
    );
    assert_eq!(
        find_event(&captured_events, "fixture.worker.mark", None)
            .category()
            .map(|category| category.as_str()),
        Some("custom")
    );
    assert_parent(
        &captured_events,
        "fixture.worker.scope",
        Some(ScopeCategory::Start),
        Some(outer_uuid),
    );
    assert_eq!(
        find_event(
            &captured_events,
            "fixture.worker.scope",
            Some(ScopeCategory::Start),
        )
        .metadata()
        .unwrap()["worker_plugin_scope_start"],
        true
    );
    assert_eq!(
        find_event(
            &captured_events,
            "fixture.worker.scope",
            Some(ScopeCategory::End),
        )
        .metadata()
        .unwrap()["worker_plugin_scope_end"],
        true
    );
    assert_not_parent(
        &captured_events,
        "fixture.worker.isolated.scope",
        Some(ScopeCategory::Start),
        outer_uuid,
    );
    let isolated_scope = find_event(
        &captured_events,
        "fixture.worker.isolated.scope",
        Some(ScopeCategory::Start),
    );
    let isolated_mark = find_event(&captured_events, "fixture.worker.isolated.mark", None);
    assert_eq!(isolated_mark.parent_uuid(), Some(isolated_scope.uuid()));
    assert_ne!(
        isolated_mark.parent_uuid(),
        Some(outer_uuid),
        "worker isolated mark should use the plugin-selected isolated stack"
    );
    let tool_start = find_event(
        &captured_events,
        "worker-fixture-tool",
        Some(ScopeCategory::Start),
    );
    assert_eq!(
        tool_start.input().unwrap()["worker_plugin_tool_sanitize_request"],
        true
    );
    assert_eq!(
        tool_start.metadata().unwrap()["worker_plugin_scope_start"],
        true
    );
    let tool_end = find_event(
        &captured_events,
        "worker-fixture-tool",
        Some(ScopeCategory::End),
    );
    assert_eq!(
        tool_end.output().unwrap()["worker_plugin_tool_sanitize_response"],
        true
    );
    assert_eq!(
        tool_end.metadata().unwrap()["worker_plugin_scope_end"],
        true
    );
    let tool_mark = find_event(&captured_events, "fixture.worker.tool_execution.mark", None);
    assert_eq!(tool_mark.parent_uuid(), Some(tool_start.uuid()));
    assert!(tool_mark.timestamp() > tool_end.timestamp());
    assert_eq!(tool_mark.metadata().unwrap()["worker_plugin_mark"], true);

    let llm_execute_response = llm_call_execute(
        LlmCallExecuteParams::builder()
            .name("worker-fixture-llm-execute")
            .request(LlmRequest {
                headers: Map::new(),
                content: json!({ "prompt": "managed" }),
            })
            .func(Arc::new(|request| {
                Box::pin(async move {
                    Ok(json!({
                        "id": "managed-response",
                        "request": request.content,
                        "llm_callback": true
                    }))
                })
            }))
            .build(),
    )
    .await
    .expect("worker LLM middleware should run");
    assert_eq!(llm_execute_response["llm_callback"], true);
    assert_eq!(llm_execute_response["worker_plugin_llm_execution"], true);
    assert_eq!(
        llm_execute_response["request"]["worker_plugin_llm_execution_request"],
        true
    );
    flush_subscribers().expect("worker fixture LLM events should flush");
    let captured_events = events.lock().unwrap().clone();
    find_event(&captured_events, "fixture.worker.subscriber.mark", None);
    let llm_start = find_event(
        &captured_events,
        "worker-fixture-llm-execute",
        Some(ScopeCategory::Start),
    );
    assert_eq!(
        llm_start.input().unwrap()["content"]["worker_plugin_llm_sanitize_request"],
        true
    );
    let pending_mark = find_event(&captured_events, "fixture.worker.llm_request.mark", None);
    assert_eq!(pending_mark.parent_uuid(), Some(llm_start.uuid()));
    assert_eq!(
        pending_mark.data().unwrap()["worker_plugin_mark_data"],
        true
    );
    assert_eq!(pending_mark.metadata().unwrap()["fixture"], true);
    assert_eq!(pending_mark.metadata().unwrap()["worker_plugin_mark"], true);
    let runtime_mark = find_event(
        &captured_events,
        "fixture.worker.llm_execution.runtime.mark",
        None,
    );
    assert_eq!(runtime_mark.parent_uuid(), Some(llm_start.uuid()));
    assert!(runtime_mark.propagation_traceparent().is_some());
    assert_eq!(
        runtime_mark.metadata().unwrap()["name"],
        "worker-fixture-llm-execute"
    );
    let llm_end = find_event(
        &captured_events,
        "worker-fixture-llm-execute",
        Some(ScopeCategory::End),
    );
    assert_eq!(
        llm_end.output().unwrap()["worker_plugin_llm_sanitize_response"],
        true
    );

    let stream_values = llm_stream_call_execute(
        LlmStreamCallExecuteParams::builder()
            .name("worker-fixture-llm-stream")
            .request(LlmRequest {
                headers: Map::new(),
                content: json!({ "prompt": "stream" }),
            })
            .func(Arc::new(|request| {
                Box::pin(async move {
                    let first = json!({
                        "chunk": 1,
                        "request": request.content,
                    });
                    Ok(LlmJsonStream::new(tokio_stream::iter(vec![Ok(first)])))
                })
            }))
            .collector(Box::new(|_chunk| Ok(())))
            .finalizer(Box::new(|| json!({ "done": true })))
            .build(),
    )
    .await
    .expect("worker stream middleware should start")
    .collect::<Vec<_>>()
    .await;
    let stream_value = stream_values
        .into_iter()
        .next()
        .expect("one stream chunk should be returned")
        .expect("stream chunk should succeed");
    assert_eq!(stream_value["worker_plugin_llm_stream_execution"], true);
    assert_eq!(
        stream_value["request"]["worker_plugin_llm_stream_execution_request"],
        true
    );
    flush_subscribers().expect("worker fixture streaming events should flush");
    let captured_events = events.lock().unwrap().clone();
    let stream_start = find_event(
        &captured_events,
        "worker-fixture-llm-stream",
        Some(ScopeCategory::Start),
    );
    let stream_runtime_mark = find_event(
        &captured_events,
        "fixture.worker.llm_stream_execution.runtime.mark",
        None,
    );
    assert_eq!(stream_runtime_mark.parent_uuid(), Some(stream_start.uuid()));
    assert!(stream_runtime_mark.propagation_traceparent().is_some());
    assert_eq!(
        stream_runtime_mark.metadata().unwrap()["name"],
        "worker-fixture-llm-stream"
    );

    for status in [403, 404, 429, 503] {
        let error = llm_call_execute(
            LlmCallExecuteParams::builder()
                .name("worker-fixture-http-error")
                .request(LlmRequest {
                    headers: Map::new(),
                    content: json!({"prompt": "fail"}),
                })
                .func(Arc::new(move |_| {
                    Box::pin(async move {
                        Err(nemo_relay_types::error::FlowError::Upstream(
                            nemo_relay_types::error::UpstreamFailure {
                                status: Some(status),
                                body: "provider failure".into(),
                                headers: Default::default(),
                                class: nemo_relay_types::error::UpstreamFailureClass::Other,
                            },
                        ))
                    })
                }))
                .build(),
        )
        .await
        .unwrap_err();
        assert!(
            matches!(error, nemo_relay_types::error::FlowError::Upstream(failure) if failure.status == Some(status) && failure.body == "Reported by plugin 'fixture_worker': provider failure" && !failure.is_retryable())
        );
    }
    flush_subscribers().expect("worker HTTP errors should flush");

    deregister_subscriber("worker_plugin_fixture_events")
        .expect("worker fixture subscriber should deregister");
    loaded.clear();
}

/// Proves default rejection, per-plugin defaults, and host overrides through real RPCs.
#[tokio::test]
async fn worker_large_messages_use_the_host_limit_in_both_directions() {
    exercise_worker_message_limits(
        "worker_large_messages_use_the_host_limit_in_both_directions",
        "rust",
    )
    .await;
}

/// Proves the same manifest/override contract reaches the maintained Python SDK.
#[tokio::test]
async fn python_worker_message_limits_follow_plugin_defaults() {
    if std::env::var_os("NEMO_RELAY_PYTHON_PLUGIN_TEST_ENVIRONMENT").is_none() {
        eprintln!(
            "skipping Python message limits; NEMO_RELAY_PYTHON_PLUGIN_TEST_ENVIRONMENT is unset"
        );
        return;
    }
    exercise_worker_message_limits(
        "python_worker_message_limits_follow_plugin_defaults",
        "python",
    )
    .await;
}

/// Isolates host environment settings from concurrently running worker tests.
async fn exercise_worker_message_limits(test_name: &str, runtime: &str) {
    if std::env::var_os(MESSAGE_LIMIT_CHILD_ENV).is_none() {
        run_message_limit_cases(test_name, runtime).await;
        return;
    }
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let scenario = std::env::var(MESSAGE_LIMIT_CHILD_ENV).unwrap();
    let default_bytes = std::env::var(MESSAGE_LIMIT_DEFAULT_ENV)
        .ok()
        .map(|value| value.parse::<u32>().unwrap());
    if matches!(scenario.as_str(), "invalid-env" | "invalid-named-env") {
        assert_invalid_host_message_limit_rejected();
        return;
    }
    let loaded = load_message_limit_worker(runtime, default_bytes).await;
    if scenario.starts_with("named-") {
        assert_named_message_boundaries(&scenario).await;
        loaded.clear();
        return;
    }
    tool_request_intercepts("small-before-large", json!({"text": "ok"}))
        .await
        .expect("small control works before the boundary");
    assert_large_message_boundary(!matches!(
        scenario.as_str(),
        "default" | "env4" | "override-low"
    ))
    .await;
    tool_request_intercepts("small-after-large", json!({"text": "ok"}))
        .await
        .expect("rejection must not poison subsequent small requests");
    if scenario == "default" {
        assert_llm_request_representation_limits().await;
    }
    loaded.clear();
    if scenario == "manifest16" {
        // No host override: a subsequent activation must not inherit the previous
        // plugin's larger default, in either the host or child SDK environment.
        let other = load_message_limit_worker(runtime, Some(4 * 1024 * 1024)).await;
        assert_large_message_boundary(false).await;
        tool_request_intercepts("small-other-worker", json!({"text": "ok"}))
            .await
            .expect("different worker remains healthy with its own smaller default");
        other.clear();
    }
}

/// Exercises a codec-backed request through the real host and both worker SDKs.
async fn assert_llm_request_representation_limits() {
    const MIB: usize = 1024 * 1024;
    for (name, bytes, accepted) in [
        ("llm-request-message-size", 2 * MIB, true),
        ("llm-request-message-size", 4 * MIB - 8192, true),
        ("llm-request-message-size", 5 * MIB, false),
        ("llm-request-message-size-large-outcome", 12, false),
        ("llm-request-message-size", 12, true),
    ] {
        let prompt = "x".repeat(bytes);
        let expected = prompt.clone();
        let result = llm_call_execute(
            LlmCallExecuteParams::builder()
                .name(name)
                .request(LlmRequest {
                    headers: Map::new(),
                    content: json!({
                        "model": "test-model",
                        "messages": [{"role": "user", "content": prompt}],
                    }),
                })
                .codec(Arc::new(OpenAIChatCodec))
                .response_codec(Arc::new(OpenAIChatCodec))
                .func(Arc::new(move |request| {
                    assert!(accepted, "oversized request reached the provider");
                    assert!(
                        request.content["messages"][0]["content"].as_str()
                            == Some(expected.as_str())
                    );
                    assert_eq!(request.content["worker_plugin_annotated_request"], true);
                    Box::pin(async { Ok(json!({"id": "test-response", "choices": []})) })
                }))
                .build(),
        )
        .await;
        if accepted {
            assert_eq!(result.unwrap()["id"], "test-response");
        } else {
            let message = result.unwrap_err().to_string();
            assert!(message.contains("4194304 bytes"), "{message}");
            assert!(
                message.contains("load.max_message_bytes.default_bytes"),
                "{message}"
            );
        }
    }
}

/// Rejects an invalid override before launching a worker, despite a valid plugin default.
fn assert_invalid_host_message_limit_rejected() {
    // Invalid host settings must fail before any process is started. Keep
    // this case independent of Rust fixtures in the Python-only E2E lane.
    let (_dir, manifest) = write_worker_manifest(
        "fixture_worker",
        &supported_relay_requirement(),
        "command",
        "must-not-launch",
    );
    let source = std::fs::read_to_string(&manifest).unwrap();
    std::fs::write(
        &manifest,
        format!("{source}\n[load.max_message_bytes]\ndefault_bytes = 16777216\n"),
    )
    .unwrap();
    let diagnostics = enabled_worker_diagnostics();
    let error = match load_worker_plugins_with_diagnostics(
        [WorkerPluginLoadSpec {
            plugin_id: "fixture_worker".into(),
            manifest_ref: manifest.to_string_lossy().into_owned(),
            environment_ref: None,
            config: Map::new(),
        }],
        &diagnostics,
    ) {
        Ok(activation) => {
            activation.clear();
            panic!("invalid override must fail activation");
        }
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("NEMO_RELAY_WORKER_MAX_MESSAGE_BYTES"),
        "{error}"
    );
    assert_worker_stage_failure(
        &diagnostics,
        "fixture_worker",
        "plugin.worker.validation_failed",
        "unknown",
        "validation",
        "plugin.worker.started",
    );
    assert_eq!(
        worker_diagnostic_snapshot(&diagnostics)
            .lifetime
            .totals
            .failures_total
            .value
            .get(),
        1
    );
}

/// Runs the same named test under each isolated host/default configuration.
async fn run_message_limit_cases(test_name: &str, runtime: &str) {
    // The libtest harness omits the crate name but includes the module path.
    let (_, module) = module_path!().split_once("::").unwrap();
    let test_name = format!("{module}::{test_name}");
    let (request_name, execution_name) = if runtime == "rust" {
        ("fixture_rewrite_args", "fixture_tool_execution")
    } else {
        ("echo-request", "echo-execution")
    };
    let invoke = json!({request_name: 16777216}).to_string();
    let pair = json!({request_name: 16777216, execution_name: 16777216}).to_string();
    let small_next = json!({execution_name: 4194304}).to_string();
    for (scenario, override_bytes, default_bytes, authored_names, host_names) in [
        ("default", None, None, None, None),
        ("env4", Some("4194304"), None, None, None),
        ("env16", Some("16777216"), None, None, None),
        ("manifest16", None, Some("16777216"), None, None),
        (
            "override-low",
            Some("4194304"),
            Some("16777216"),
            None,
            None,
        ),
        (
            "override-high",
            Some("16777216"),
            Some("4194304"),
            None,
            None,
        ),
        ("invalid-env", Some("0"), Some("16777216"), None, None),
        (
            "invalid-named-env",
            None,
            Some("16777216"),
            None,
            Some(r#"{"Invoke":0}"#),
        ),
        ("named-invoke", None, None, Some(invoke.as_str()), None),
        ("named-pair", None, None, Some(pair.as_str()), None),
        (
            "named-small-next",
            None,
            Some("16777216"),
            Some(small_next.as_str()),
            None,
        ),
        (
            "named-host-default",
            Some("4194304"),
            None,
            Some(pair.as_str()),
            None,
        ),
        ("named-host-map", None, None, None, Some(pair.as_str())),
        (
            "named-host-smaller",
            Some("16777216"),
            None,
            Some(pair.as_str()),
            Some(small_next.as_str()),
        ),
        (
            "named-method-is-not-callback",
            None,
            None,
            Some(r#"{"Invoke":16777216,"ToolNext":16777216}"#),
            None,
        ),
        (
            "named-case-sensitive",
            None,
            None,
            Some(r#"{"FIXTURE_REWRITE_ARGS":16777216,"ECHO-REQUEST":16777216}"#),
            None,
        ),
    ] {
        let mut command = tokio::process::Command::new(std::env::current_exe().unwrap());
        command
            .args(["--exact", &test_name, "--nocapture"])
            .env(MESSAGE_LIMIT_CHILD_ENV, scenario)
            .env_remove("NEMO_RELAY_WORKER_MAX_MESSAGE_BYTES")
            .env_remove("NEMO_RELAY_WORKER_MAX_MESSAGE_BYTES_BY_NAME")
            .env_remove(MESSAGE_LIMIT_NAMED_ENV)
            .env_remove(MESSAGE_LIMIT_DEFAULT_ENV);
        if let Some(value) = override_bytes {
            command.env("NEMO_RELAY_WORKER_MAX_MESSAGE_BYTES", value);
        }
        if let Some(value) = default_bytes {
            command.env(MESSAGE_LIMIT_DEFAULT_ENV, value);
        }
        if let Some(value) = authored_names {
            command.env(MESSAGE_LIMIT_NAMED_ENV, value);
        }
        if let Some(value) = host_names {
            command.env("NEMO_RELAY_WORKER_MAX_MESSAGE_BYTES_BY_NAME", value);
        }
        let status = command
            .kill_on_drop(true)
            .status()
            .await
            .expect("message limit subprocess runs");
        assert!(
            status.success(),
            "{runtime} message limit scenario {scenario}"
        );
    }
}

/// Proves that callbacks sharing Invoke retain independent limits, including next().
async fn assert_named_message_boundaries(scenario: &str) {
    let accepts_invoke = !matches!(
        scenario,
        "named-host-default" | "named-method-is-not-callback" | "named-case-sensitive"
    );
    let accepts_next = matches!(scenario, "named-pair" | "named-host-map");
    let request =
        tool_request_intercepts("named-invoke", json!({"text": "x".repeat(5 * 1024 * 1024)})).await;
    assert_eq!(request.is_ok(), accepts_invoke, "{scenario}: Invoke");
    assert_eq!(
        response_message_tool_call(5, "worker").await.is_ok(),
        accepts_next,
        "{scenario}: Invoke response"
    );
    assert_eq!(
        response_message_tool_call(5, "continuation-request")
            .await
            .is_ok(),
        accepts_next,
        "{scenario}: ToolNext request"
    );
    assert_eq!(
        response_message_tool_call(5, "continuation").await.is_ok(),
        accepts_next,
        "{scenario}: ToolNext response"
    );
    assert!(
        response_message_tool_call(17, "worker").await.is_err(),
        "named limits stay finite"
    );
    for direction in ["worker", "continuation"] {
        response_message_tool_call(0, direction)
            .await
            .expect("small response remains healthy");
    }
}

/// Checks full-value acceptance or rejection, and keeps raised limits finite.
async fn assert_large_message_boundary(accepts_large: bool) {
    let result = large_message_tool_call(5).await;
    if !accepts_large {
        let error = result.expect_err("4 MiB remains bounded").to_string();
        assert!(error.contains("worker invoke failed"), "{error}");
    } else {
        let result = result.expect("16 MiB accepts the complete 5 MiB value");
        assert_eq!(
            result.result["text"].as_str().unwrap().len(),
            5 * 1024 * 1024
        );
        assert_eq!(result.result["worker_plugin_tool_execution"], true);
        assert!(
            large_message_tool_call(17).await.is_err(),
            "opt-in cap remains finite"
        );
    }
    assert_response_message_boundaries(accepts_large).await;
}

/// Keeps requests small while exercising worker and continuation response limits.
async fn assert_response_message_boundaries(accepts_large: bool) {
    for direction in ["worker", "continuation"] {
        for mib in [5, 17] {
            let result = response_message_tool_call(mib, direction).await;
            if accepts_large && mib == 5 {
                let result = result.expect("16 MiB accepts a generated 5 MiB response");
                assert_eq!(
                    result.result["text"].as_str().unwrap().len(),
                    mib * 1024 * 1024
                );
                assert_eq!(result.result["worker_plugin_tool_execution"], true);
            } else {
                let error = result
                    .expect_err("oversized response must be rejected")
                    .to_string();
                assert!(
                    error.contains("message") && (error.contains("limit") || error.contains("max")),
                    "{direction} {mib} MiB response should fail its size limit: {error}"
                );
            }
            let control = response_message_tool_call(0, direction)
                .await
                .expect("small response must still work after the boundary call");
            assert_eq!(control.result["text"], "");
            assert_eq!(control.result["worker_plugin_tool_execution"], true);
        }
    }
}

/// Generates the large value only after a small Invoke/ToolNext request is received.
async fn response_message_tool_call(
    mib: usize,
    direction: &str,
) -> FlowResult<ToolExecutionResult> {
    use std::sync::atomic::{AtomicBool, Ordering};

    let args = json!({"response_mib": mib});
    assert!(serde_json::to_vec(&args).unwrap().len() < 128);
    let called = Arc::new(AtomicBool::new(false));
    let observed = called.clone();
    let result = tool_call_execute(
        ToolCallExecuteParams::builder()
            .name(if direction == "continuation-request" {
                "large-continuation-request".into()
            } else {
                format!("large-{direction}-response")
            })
            .args(args)
            .func(Arc::new(move |_| {
                observed.store(true, Ordering::SeqCst);
                Box::pin(async move {
                    Ok(ToolExecutionResult::new(json!({
                        "text": "x".repeat(mib * 1024 * 1024)
                    })))
                })
            }))
            .build(),
    )
    .await;
    if direction != "continuation-request" {
        assert_eq!(
            called.load(Ordering::SeqCst),
            direction == "continuation",
            "only continuation response cases must reach the host callback"
        );
    }
    result
}

/// Traverses Invoke, ToolNext, and the worker response with an unchanged synthetic value.
async fn large_message_tool_call(mib: usize) -> FlowResult<ToolExecutionResult> {
    tool_call_execute(
        ToolCallExecuteParams::builder()
            .name("large-message")
            .args(json!({"text": "x".repeat(mib * 1024 * 1024)}))
            .func(Arc::new(|args| {
                Box::pin(async move { Ok(ToolExecutionResult::new(args)) })
            }))
            .build(),
    )
    .await
}

/// Starts a real Rust/Python worker with an authored per-plugin transport default.
async fn load_message_limit_worker(runtime: &str, default_bytes: Option<u32>) -> LoadedWorker {
    let (manifest_dir, manifest_ref, plugin_id, environment_ref) = if runtime == "rust" {
        let fixture = build_fixture_worker();
        let (dir, manifest) = write_manifest(fixture.binary_path());
        (dir, manifest, "fixture_worker", None)
    } else {
        let (dir, manifest) = write_worker_manifest(
            "examples.python_grpc_worker",
            &supported_relay_requirement(),
            "python",
            "message_limit_worker:main",
        );
        std::fs::write(
            dir.path().join("message_limit_worker.py"),
            r#"
from nemo_relay_plugin import LlmRequestInterceptOutcome, WorkerPlugin, ToolExecutionInterceptOutcome, serve_plugin

class Echo(WorkerPlugin):
    plugin_id = "examples.python_grpc_worker"

    def register(self, ctx, config):
        ctx.register_tool_request_intercept("echo-request", lambda name, args: args)

        async def execute(context, next_call):
            if context.tool_name == "large-worker-response":
                return ToolExecutionInterceptOutcome(result={
                    "text": "x" * (context.args["response_mib"] * 1024 * 1024),
                    "worker_plugin_tool_execution": True,
                })
            args = dict(context.args)
            if context.tool_name == "large-continuation-request":
                args["text"] = "x" * (args["response_mib"] * 1024 * 1024)
            result = await next_call.call(args)
            value = dict(result.result)
            value["worker_plugin_tool_execution"] = True
            return ToolExecutionInterceptOutcome(result=value)

        ctx.register_tool_execution_intercept("echo-execution", execute)

        def llm_request(name, request, annotated):
            annotated["worker_plugin_annotated_request"] = True
            if name == "llm-request-message-size-large-outcome":
                annotated["large"] = "x" * (5 * 1024 * 1024)
            return LlmRequestInterceptOutcome(request=request, annotated_request=annotated)

        async def llm_execute(name, request, context, next_call):
            codec = context.request_codec.resolve_codec()
            return await next_call.call(await codec.encode(await codec.decode(request), request))

        ctx.register_llm_request_intercept("echo-llm-request", llm_request)
        ctx.register_llm_execution_intercept("echo-llm-execute", llm_execute)

async def main():
    await serve_plugin(Echo())
"#,
        )
        .unwrap();
        let environment = std::env::var("NEMO_RELAY_PYTHON_PLUGIN_TEST_ENVIRONMENT").unwrap();
        (
            dir,
            manifest,
            "examples.python_grpc_worker",
            Some(environment),
        )
    };
    if let Some(limit) = default_bytes {
        let source = std::fs::read_to_string(&manifest_ref).unwrap();
        std::fs::write(
            &manifest_ref,
            format!("{source}\n[load.max_message_bytes]\ndefault_bytes = {limit}\n"),
        )
        .unwrap();
    }
    if let Ok(value) = std::env::var(MESSAGE_LIMIT_NAMED_ENV) {
        let names: std::collections::BTreeMap<String, u32> = serde_json::from_str(&value).unwrap();
        let mut source = std::fs::read_to_string(&manifest_ref).unwrap();
        source.push_str("\n[load.max_message_bytes.by_name]\n");
        for (name, limit) in names {
            source.push_str(&format!("{name} = {limit}\n"));
        }
        std::fs::write(&manifest_ref, source).unwrap();
    }
    let activation = load_worker_plugins([WorkerPluginLoadSpec {
        plugin_id: plugin_id.into(),
        manifest_ref: manifest_ref.to_string_lossy().into_owned(),
        environment_ref,
        config: Map::new(),
    }])
    .expect("message-limit worker starts");
    let mut config = PluginConfig::default();
    config.components.push(PluginComponentSpec {
        kind: plugin_id.into(),
        enabled: true,
        config: Map::new(),
    });
    test_initialize_plugin_host_exact(config)
        .await
        .expect("message-limit worker initializes");
    LoadedWorker {
        activation: Some(activation),
        _manifest_dir: manifest_dir,
    }
}

#[tokio::test]
async fn rust_worker_tokenomics_metric_reaches_metrics_only() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let loaded = load_and_initialize_fixture(Map::from_iter([(
        "emit_tokenomics_metric".into(),
        json!(true),
    )]))
    .await;

    let listener =
        std::net::TcpListener::bind("127.0.0.1:0").expect("metric capture listener should bind");
    let metric_endpoint = format!("http://{}", listener.local_addr().unwrap());
    let metric_request = capture_one_otlp_request(listener);
    let metric_subscriber = crate::exporter::opentelemetry_metrics(
        OpenTelemetryMetricConfig::new(metric_endpoint)
            .with_instrumentation_scope("worker-tokenomics-metric-test"),
    )
    .expect("metric subscriber should build");
    let log_subscriber = crate::exporter::opentelemetry_logs(OpenTelemetryLogConfig::new(
        "http://127.0.0.1:9/v1/logs",
    ))
    .expect("log subscriber should build without connecting");
    let metric_name = "worker_tokenomics_metric_metrics";
    let log_name = "worker_tokenomics_metric_logs";
    metric_subscriber.register(metric_name).unwrap();
    log_subscriber.register(log_name).unwrap();

    let rewritten = tool_request_intercepts("tokenomics_meter", json!({"input": true}))
        .await
        .expect("worker metric callback should complete");
    assert_eq!(rewritten["worker_plugin"], true);

    metric_subscriber.deregister(metric_name).unwrap();
    log_subscriber.deregister(log_name).unwrap();
    log_subscriber
        .shutdown()
        .expect("metric mark must not be reinterpreted as an OTLP log");
    metric_subscriber
        .shutdown()
        .expect("metric provider should export its final collection");

    let request = metric_request
        .recv_timeout(std::time::Duration::from_secs(5))
        .expect("worker metric should reach the local OTLP collector");
    assert_eq!(request.path, "/v1/metrics");
    let metrics = ExportMetricsServiceRequest::decode(request.body.as_slice()).unwrap();
    let names = metrics
        .resource_metrics
        .iter()
        .flat_map(|resource| &resource.scope_metrics)
        .flat_map(|scope| &scope.metrics)
        .map(|metric| metric.name.as_str())
        .collect::<Vec<_>>();
    assert_eq!(names, vec!["example.tokens.saved"]);

    loaded.clear();
}

#[tokio::test]
async fn worker_event_sanitizers_preserve_prior_field_changes() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let loaded = load_and_initialize_fixture(Map::new()).await;
    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    register_subscriber(
        "worker_event_sanitizer_field_preservation",
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .expect("test subscriber should register");

    TASK_SCOPE_STACK
        .scope(create_scope_stack(), async {
            event(
                EmitMarkEventParams::builder()
                    .name("worker-event-sanitizer-field-preservation")
                    .data(json!({"original_data": true}))
                    .metadata(json!({"original_metadata": true}))
                    .build(),
            )
            .expect("mark event should emit");
        })
        .await;

    flush_subscribers().expect("worker fixture events should flush");
    let captured_events = events.lock().unwrap().clone();
    let mark = find_event(
        &captured_events,
        "worker-event-sanitizer-field-preservation",
        None,
    );
    assert_eq!(mark.data(), Some(&json!({"worker_plugin_mark_data": true})));
    assert_eq!(mark.metadata().unwrap()["worker_plugin_mark"], true);
    assert_eq!(mark.metadata().unwrap()["original_metadata"], true);

    deregister_subscriber("worker_event_sanitizer_field_preservation")
        .expect("test subscriber should deregister");
    loaded.clear();
}

#[tokio::test]
async fn worker_sanitizer_nested_publication_precedes_already_queued_event() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let loaded = load_and_initialize_fixture(Map::new()).await;
    let names = Arc::new(Mutex::new(Vec::<String>::new()));
    let captured = names.clone();
    register_subscriber(
        "worker_nested_publication_order",
        Arc::new(move |event| {
            if event.name().starts_with("worker-nested-order-") {
                captured.lock().unwrap().push(event.name().to_string());
            }
        }),
    )
    .expect("test subscriber should register");

    TASK_SCOPE_STACK
        .scope(create_scope_stack(), async {
            event(
                EmitMarkEventParams::builder()
                    .name("worker-nested-order-outer")
                    .build(),
            )
            .expect("outer mark should emit");
            event(
                EmitMarkEventParams::builder()
                    .name("worker-nested-order-later")
                    .build(),
            )
            .expect("later mark should emit");
        })
        .await;

    flush_subscribers().expect("worker nested events should flush");
    assert_eq!(
        names.lock().unwrap().as_slice(),
        [
            "worker-nested-order-outer",
            "worker-nested-order-inner",
            "worker-nested-order-later",
        ]
    );

    deregister_subscriber("worker_nested_publication_order")
        .expect("test subscriber should deregister");
    loaded.clear();
}

#[tokio::test]
async fn host_cancellation_reaches_rust_worker_invocation() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let loaded = load_and_initialize_fixture(Map::new()).await;
    let (started_tx, started_rx) = tokio::sync::oneshot::channel();
    let (dropped_tx, dropped_rx) = tokio::sync::oneshot::channel();
    let started_tx = Arc::new(Mutex::new(Some(started_tx)));
    let dropped_tx = Arc::new(Mutex::new(Some(dropped_tx)));

    let execution = tokio::spawn(tool_call_execute(
        ToolCallExecuteParams::builder()
            .name("worker-fixture-cancelled-tool")
            .args(json!({ "input": "cancel" }))
            .func(Arc::new(move |_| {
                let started = started_tx
                    .lock()
                    .expect("started lock")
                    .take()
                    .expect("callback should run once");
                let dropped = dropped_tx
                    .lock()
                    .expect("dropped lock")
                    .take()
                    .expect("callback should run once");
                Box::pin(async move {
                    struct DropSignal(Option<tokio::sync::oneshot::Sender<()>>);
                    impl Drop for DropSignal {
                        fn drop(&mut self) {
                            if let Some(sender) = self.0.take() {
                                let _ = sender.send(());
                            }
                        }
                    }

                    let _drop_signal = DropSignal(Some(dropped));
                    let _ = started.send(());
                    std::future::pending::<FlowResult<ToolExecutionResult>>().await
                })
            }))
            .build(),
    ));
    tokio::time::timeout(std::time::Duration::from_secs(2), started_rx)
        .await
        .expect("worker should call the host continuation before cancellation")
        .expect("worker should call the host continuation");

    execution.abort();
    let _ = execution.await;
    tokio::time::timeout(std::time::Duration::from_secs(2), dropped_rx)
        .await
        .expect("worker cancellation should drop the host continuation")
        .expect("host continuation drop signal should be delivered");

    loaded.clear();
}

#[tokio::test]
async fn worker_request_intercept_callback_error_surfaces_to_host() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let loaded =
        load_and_initialize_fixture(Map::from_iter([("tool_request_error".into(), json!(true))]))
            .await;

    let error = tool_request_intercepts("demo_tool", json!({ "input": "value" }))
        .await
        .expect_err("worker callback error should surface");
    assert!(
        error
            .to_string()
            .contains("fixture tool request error requested"),
        "{error}"
    );

    loaded.clear();
}

#[tokio::test]
async fn worker_conditional_guardrail_blocks_tool_execution() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let loaded =
        load_and_initialize_fixture(Map::from_iter([("block_tool".into(), json!(true))])).await;

    let error = tool_call_execute(
        ToolCallExecuteParams::builder()
            .name("worker-fixture-blocked-tool")
            .args(json!({ "input": "blocked" }))
            .func(Arc::new(|_| {
                Box::pin(
                    async move { Ok(ToolExecutionResult::new(json!({ "should_not_run": true }))) },
                )
            }))
            .build(),
    )
    .await
    .expect_err("worker guardrail should block tool execution");
    assert!(
        error.to_string().contains("fixture tool blocked"),
        "{error}"
    );

    loaded.clear();
}

#[tokio::test]
async fn worker_llm_request_intercept_round_trips_annotations() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let loaded = load_and_initialize_fixture(Map::new()).await;

    let response = llm_call_execute(
        LlmCallExecuteParams::builder()
            .name("worker-fixture-llm-annotated")
            .request(LlmRequest {
                headers: Map::new(),
                content: json!({ "prompt": "annotated" }),
            })
            .codec(Arc::new(FixtureCodec))
            .func(Arc::new(|request| {
                Box::pin(async move {
                    Ok(json!({
                        "request": request.content,
                        "llm_callback": true
                    }))
                })
            }))
            .build(),
    )
    .await
    .expect("worker LLM request intercept should preserve annotations");
    assert_eq!(response["llm_callback"], true);
    assert_eq!(response["request"]["worker_plugin_annotated_request"], true);

    loaded.clear();
}

#[tokio::test]
async fn worker_llm_request_intercept_callback_error_surfaces_to_host() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let loaded =
        load_and_initialize_fixture(Map::from_iter([("llm_request_error".into(), json!(true))]))
            .await;

    let error = llm_call_execute(
        LlmCallExecuteParams::builder()
            .name("worker-fixture-llm-error")
            .request(LlmRequest {
                headers: Map::new(),
                content: json!({ "prompt": "error" }),
            })
            .func(Arc::new(|request| {
                Box::pin(async move {
                    Ok(json!({
                        "request": request.content,
                        "should_not_complete": true
                    }))
                })
            }))
            .build(),
    )
    .await
    .expect_err("worker LLM request intercept error should surface");
    assert!(
        error
            .to_string()
            .contains("fixture LLM request error requested"),
        "{error}"
    );

    loaded.clear();
}

#[tokio::test]
async fn worker_llm_stream_open_error_surfaces_to_host() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let loaded = load_and_initialize_fixture(Map::from_iter([(
        "llm_stream_open_error".into(),
        json!(true),
    )]))
    .await;

    let mut stream = llm_stream_call_execute(
        LlmStreamCallExecuteParams::builder()
            .name("worker-fixture-llm-stream-error")
            .request(LlmRequest {
                headers: Map::new(),
                content: json!({ "prompt": "stream-error" }),
            })
            .func(Arc::new(|request| {
                Box::pin(async move {
                    let chunk = json!({ "request": request.content });
                    Ok(LlmJsonStream::new(tokio_stream::iter(vec![Ok(chunk)])))
                })
            }))
            .collector(Box::new(|_chunk| Ok(())))
            .finalizer(Box::new(|| json!({ "done": true })))
            .build(),
    )
    .await
    .expect("worker stream invoke should return a host stream");
    let error = stream
        .next()
        .await
        .expect("stream should yield the worker error")
        .expect_err("worker stream callback error should surface");
    assert!(
        error
            .to_string()
            .contains("fixture LLM stream open error requested"),
        "{error}"
    );

    loaded.clear();
}

#[tokio::test]
async fn worker_validation_diagnostics_prevent_initialization() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let fixture = build_fixture_worker();
    let (_manifest_dir, manifest_ref) = write_manifest(fixture.binary_path());
    let config = Map::from_iter([("reject".into(), json!(true))]);

    let diagnostics = enabled_worker_diagnostics();
    let activation = load_worker_plugins_with_diagnostics(
        [WorkerPluginLoadSpec {
            plugin_id: "fixture_worker".into(),
            manifest_ref: manifest_ref.to_string_lossy().into_owned(),
            environment_ref: None,
            config: config.clone(),
        }],
        &diagnostics,
    )
    .expect("worker plugin should load with validation diagnostics");

    let mut plugin_config = PluginConfig::default();
    plugin_config.components.push(PluginComponentSpec {
        kind: "fixture_worker".into(),
        enabled: true,
        config,
    });
    let error = test_initialize_plugin_host_exact(plugin_config)
        .await
        .expect_err("validation diagnostics should prevent initialization")
        .to_string();
    assert!(error.contains("fixture rejection requested"), "{error}");

    test_close_plugin_host().expect("worker plugin config should clear");
    activation.clear();
    let view = worker_diagnostic_snapshot(&diagnostics);
    assert_eq!(view.lifetime.totals.failures_total.value.get(), 1);
    let event = view
        .events
        .iter()
        .find(|event| event.code() == "plugin.worker.validation_failed")
        .unwrap();
    assert_eq!(event.classification.failure_class(), Some("unknown"));
    assert_eq!(event.context.phase.as_ref().unwrap().as_str(), "validation");
    assert!(
        view.events
            .iter()
            .any(|event| event.code() == "plugin.worker.process_cleaned")
    );
}

#[tokio::test]
async fn worker_duplicate_component_rejected_for_single_instance_plugin() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let fixture = build_fixture_worker();
    let (_manifest_dir, manifest_ref) = write_manifest(fixture.binary_path());

    let activation = load_worker_plugins([WorkerPluginLoadSpec {
        plugin_id: "fixture_worker".into(),
        manifest_ref: manifest_ref.to_string_lossy().into_owned(),
        environment_ref: None,
        config: Map::new(),
    }])
    .expect("worker plugin should load");

    let mut plugin_config = PluginConfig::default();
    plugin_config.components.push(PluginComponentSpec {
        kind: "fixture_worker".into(),
        enabled: true,
        config: Map::new(),
    });
    plugin_config.components.push(PluginComponentSpec {
        kind: "fixture_worker".into(),
        enabled: true,
        config: Map::new(),
    });
    let error = test_initialize_plugin_host_exact(plugin_config)
        .await
        .expect_err("single-instance worker plugin should reject duplicate components")
        .to_string();
    assert!(error.contains("may only appear once"), "{error}");

    test_close_plugin_host().expect("worker plugin config should clear");
    activation.clear();
}

#[tokio::test]
async fn worker_config_mismatch_prevents_initialization() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let fixture = build_fixture_worker();
    let (_manifest_dir, manifest_ref) = write_manifest(fixture.binary_path());

    let activation = load_worker_plugins([WorkerPluginLoadSpec {
        plugin_id: "fixture_worker".into(),
        manifest_ref: manifest_ref.to_string_lossy().into_owned(),
        environment_ref: None,
        config: Map::new(),
    }])
    .expect("worker plugin should load");

    let mut plugin_config = PluginConfig::default();
    plugin_config.components.push(PluginComponentSpec {
        kind: "fixture_worker".into(),
        enabled: true,
        config: Map::from_iter([("changed".into(), json!(true))]),
    });
    let error = test_initialize_plugin_host_exact(plugin_config)
        .await
        .expect_err("config drift should prevent initialization")
        .to_string();
    assert!(error.contains("config changed"), "{error}");

    test_close_plugin_host().expect("worker plugin config should clear");
    activation.clear();
}

#[tokio::test]
async fn worker_registration_error_fails_activation() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let fixture = build_fixture_worker();
    let (_manifest_dir, manifest_ref) = write_manifest(fixture.binary_path());

    let diagnostics = enabled_worker_diagnostics();
    let error = match load_worker_plugins_with_diagnostics(
        [WorkerPluginLoadSpec {
            plugin_id: "fixture_worker".into(),
            manifest_ref: manifest_ref.to_string_lossy().into_owned(),
            environment_ref: None,
            config: Map::from_iter([("register_error".into(), json!(true))]),
        }],
        &diagnostics,
    ) {
        Ok(activation) => {
            activation.clear();
            panic!("worker registration error should fail activation");
        }
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("fixture registration error requested"),
        "{error}"
    );
    assert_worker_stage_failure(
        &diagnostics,
        "fixture_worker",
        "plugin.worker.registration_failed",
        "unknown",
        "activation",
        "plugin.worker.registered",
    );
    let snapshot = worker_diagnostic_snapshot(&diagnostics);
    assert_eq!(snapshot.lifetime.totals.failures_total.value.get(), 1);
    assert!(
        snapshot
            .events
            .iter()
            .any(|event| event.code() == "plugin.worker.process_cleaned")
    );
}

#[tokio::test]
async fn worker_invalid_registration_plan_fails_activation() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let fixture = build_fixture_worker();
    let (_manifest_dir, manifest_ref) = write_manifest(fixture.binary_path());

    let error = match load_worker_plugins([WorkerPluginLoadSpec {
        plugin_id: "fixture_worker".into(),
        manifest_ref: manifest_ref.to_string_lossy().into_owned(),
        environment_ref: None,
        config: Map::from_iter([("empty_registration_name".into(), json!(true))]),
    }]) {
        Ok(activation) => {
            activation.clear();
            panic!("empty registration name should fail activation");
        }
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("local_name: value length must be at least 1 characters"),
        "{error}"
    );
}

#[tokio::test]
async fn worker_handshake_plugin_id_mismatch_reports_config_error() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let fixture = build_fixture_worker();
    let (_manifest_dir, manifest_ref) = write_manifest(fixture.binary_path());

    let error = match load_worker_plugins([WorkerPluginLoadSpec {
        plugin_id: "other_worker".into(),
        manifest_ref: manifest_ref.to_string_lossy().into_owned(),
        environment_ref: None,
        config: Map::new(),
    }]) {
        Ok(activation) => {
            activation.clear();
            panic!("worker handshake id mismatch should fail activation");
        }
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("manifest id 'fixture_worker' does not match expected id 'other_worker'"),
        "{error}"
    );
}

#[tokio::test]
async fn worker_handshake_request_identity_mismatch_is_attributed_and_cleaned() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let fixture = build_fixture_worker();
    let (_manifest_dir, manifest_ref) = write_worker_manifest(
        "other_worker",
        &supported_relay_requirement(),
        "rust",
        fixture.binary_path().to_string_lossy().as_ref(),
    );
    let diagnostics = enabled_worker_diagnostics();
    let error = match load_worker_plugins_with_diagnostics(
        [WorkerPluginLoadSpec {
            plugin_id: "other_worker".into(),
            manifest_ref: manifest_ref.to_string_lossy().into_owned(),
            environment_ref: None,
            config: Map::new(),
        }],
        &diagnostics,
    ) {
        Ok(activation) => {
            activation.clear();
            panic!("worker handshake response mismatch should fail activation");
        }
        Err(error) => error.to_string(),
    };
    // The worker SDK rejects the host's requested ID before returning a handshake
    // response, so these details originate in the SDK's gRPC status.
    assert!(error.contains("incompatible worker identity"), "{error}");
    assert!(
        error.contains("expected plugin_id 'fixture_worker'"),
        "{error}"
    );
    assert!(
        error.contains("received plugin_id 'other_worker'"),
        "{error}"
    );
    assert_worker_stage_failure(
        &diagnostics,
        "other_worker",
        "plugin.worker.handshake_failed",
        "incompatible",
        "activation",
        "plugin.worker.handshake_completed",
    );
    let snapshot = worker_diagnostic_snapshot(&diagnostics);
    assert_eq!(snapshot.lifetime.totals.failures_total.value.get(), 1);
    assert!(
        snapshot
            .events
            .iter()
            .any(|event| event.code() == "plugin.worker.started")
    );
    assert!(!snapshot.events.iter().any(|event| matches!(
        event.code(),
        "plugin.worker.validated" | "plugin.worker.registered"
    )));
}

#[tokio::test]
async fn worker_validation_rpc_failure_reports_activation_error() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let fixture = build_fixture_worker();
    let (_manifest_dir, manifest_ref) = write_manifest(fixture.binary_path());

    let diagnostics = enabled_worker_diagnostics();
    let error = match load_worker_plugins_with_diagnostics(
        [WorkerPluginLoadSpec {
            plugin_id: "fixture_worker".into(),
            manifest_ref: manifest_ref.to_string_lossy().into_owned(),
            environment_ref: None,
            config: Map::from_iter([("exit_in_validate".into(), json!(true))]),
        }],
        &diagnostics,
    ) {
        Ok(activation) => {
            activation.clear();
            panic!("worker validation process exit should fail activation");
        }
        Err(error) => error.to_string(),
    };
    assert!(error.contains("worker validation RPC failed"), "{error}");
    let view = worker_diagnostic_snapshot(&diagnostics);
    assert_eq!(view.lifetime.totals.failures_total.value.get(), 1);
    let event = view
        .events
        .iter()
        .find(|event| event.code() == "plugin.worker.validation_failed")
        .unwrap();
    assert_eq!(event.count.get(), 1);
    assert_eq!(
        event.context.execution.as_ref().unwrap().as_str(),
        "worker_protocol"
    );
}

#[tokio::test]
async fn worker_registration_rpc_failure_reports_activation_error() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let fixture = build_fixture_worker();
    let (_manifest_dir, manifest_ref) = write_manifest(fixture.binary_path());

    let diagnostics = enabled_worker_diagnostics();
    let error = match load_worker_plugins_with_diagnostics(
        [WorkerPluginLoadSpec {
            plugin_id: "fixture_worker".into(),
            manifest_ref: manifest_ref.to_string_lossy().into_owned(),
            environment_ref: None,
            config: Map::from_iter([("exit_in_register".into(), json!(true))]),
        }],
        &diagnostics,
    ) {
        Ok(activation) => {
            activation.clear();
            panic!("worker registration process exit should fail activation");
        }
        Err(error) => error.to_string(),
    };
    assert!(error.contains("worker registration RPC failed"), "{error}");
    assert_worker_stage_failure(
        &diagnostics,
        "fixture_worker",
        "plugin.worker.registration_failed",
        "unknown",
        "activation",
        "plugin.worker.registered",
    );
}

#[test]
fn missing_worker_executable_reports_startup_error() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.blocking_lock();
    let missing_binary = std::env::temp_dir().join(format!("missing-worker-{}", Uuid::now_v7()));
    let (_manifest_dir, manifest_ref) = write_manifest(&missing_binary);

    let diagnostics = enabled_worker_diagnostics();
    let error = match load_worker_plugins_with_diagnostics(
        [WorkerPluginLoadSpec {
            plugin_id: "fixture_worker".into(),
            manifest_ref: manifest_ref.to_string_lossy().into_owned(),
            environment_ref: None,
            config: Map::new(),
        }],
        &diagnostics,
    ) {
        Ok(activation) => {
            activation.clear();
            panic!("missing worker executable should fail activation");
        }
        Err(error) => error.to_string(),
    };
    assert!(error.contains("failed to spawn"), "{error}");
    let view = worker_diagnostic_snapshot(&diagnostics);
    assert_eq!(view.lifetime.totals.failures_total.value.get(), 1);
    let event = view
        .events
        .iter()
        .find(|event| event.code() == "plugin.worker.launch_failed")
        .unwrap();
    assert_eq!(event.count.get(), 1);
    assert_eq!(
        event.context.execution.as_ref().unwrap().as_str(),
        "worker_protocol"
    );
}

#[test]
fn worker_manifest_id_mismatch_reports_config_error() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.blocking_lock();
    let missing_binary = std::env::temp_dir().join(format!("unused-worker-{}", Uuid::now_v7()));
    let (_manifest_dir, manifest_ref) = write_manifest(&missing_binary);

    let error = match load_worker_plugins([WorkerPluginLoadSpec {
        plugin_id: "different_worker".into(),
        manifest_ref: manifest_ref.to_string_lossy().into_owned(),
        environment_ref: None,
        config: Map::new(),
    }]) {
        Ok(activation) => {
            activation.clear();
            panic!("manifest id mismatch should fail");
        }
        Err(error) => error.to_string(),
    };
    assert!(error.contains("does not match expected id"), "{error}");
}

#[test]
fn worker_manifest_kind_mismatch_reports_config_error() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.blocking_lock();
    let relay = supported_relay_requirement();
    let (_manifest_dir, manifest_ref) = write_manifest_text(&format!(
        r#"
manifest_version = 1

[plugin]
id = "fixture_worker"
kind = "rust_dynamic"

[compat]
relay = {relay}
native_api = "1"

[defaults]
enabled = false

[capabilities]
items = ["plugin_native"]

[load]
library = "missing"
symbol = "nemo_relay_plugin_entry"
"#,
        relay = toml_string(&relay)
    ));

    let error = match load_worker_plugins([WorkerPluginLoadSpec {
        plugin_id: "fixture_worker".into(),
        manifest_ref: manifest_ref.to_string_lossy().into_owned(),
        environment_ref: None,
        config: Map::new(),
    }]) {
        Ok(activation) => {
            activation.clear();
            panic!("manifest kind mismatch should fail");
        }
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("worker loader only supports worker"),
        "{error}"
    );
}

#[test]
fn unsupported_worker_relay_requirement_reports_compatibility_error() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.blocking_lock();
    let missing_binary = std::env::temp_dir().join(format!("unused-worker-{}", Uuid::now_v7()));
    let (_manifest_dir, manifest_ref) =
        write_manifest_with_relay(&missing_binary, ">=9999.0,<10000.0");

    let error = match load_worker_plugins([WorkerPluginLoadSpec {
        plugin_id: "fixture_worker".into(),
        manifest_ref: manifest_ref.to_string_lossy().into_owned(),
        environment_ref: None,
        config: Map::new(),
    }]) {
        Ok(activation) => {
            activation.clear();
            panic!("unsupported relay requirement should fail");
        }
        Err(error) => error.to_string(),
    };
    assert!(error.contains("requires relay"), "{error}");
    assert!(error.contains("fixture_worker"), "{error}");
    assert!(error.contains("install a plugin build"), "{error}");
}

#[test]
fn worker_loader_rejects_manifest_that_admits_pre_zero_eight_relay() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.blocking_lock();
    let fixture = build_fixture_worker();
    let (_manifest_dir, manifest_ref) =
        write_manifest_with_relay(fixture.binary_path(), ">=0.5,<1.0");

    let error = match load_worker_plugins([WorkerPluginLoadSpec {
        plugin_id: "fixture_worker".into(),
        manifest_ref: manifest_ref.to_string_lossy().into_owned(),
        environment_ref: None,
        config: Map::new(),
    }]) {
        Ok(activation) => {
            activation.clear();
            panic!("the worker loader should reject pre-0.8 Relay compatibility");
        }
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("excludes Relay versions before 0.8"),
        "{error}"
    );
}

#[test]
fn worker_llm_execution_context_requires_zero_ten_compatibility() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.blocking_lock();
    let fixture = build_fixture_worker();
    let (_manifest_dir, manifest_ref) =
        write_manifest_with_relay(fixture.binary_path(), ">=0.9,<2.0");

    let activation = load_worker_plugins([WorkerPluginLoadSpec {
        plugin_id: "fixture_worker".into(),
        manifest_ref: manifest_ref.to_string_lossy().into_owned(),
        environment_ref: None,
        config: Map::from_iter([("event_metadata_injector_only".into(), json!(true))]),
    }])
    .expect("the 0.10 floor applies only to workers that register LLM execution intercepts");
    activation.clear();

    let error = match load_worker_plugins([WorkerPluginLoadSpec {
        plugin_id: "fixture_worker".into(),
        manifest_ref: manifest_ref.to_string_lossy().into_owned(),
        environment_ref: None,
        config: Map::new(),
    }]) {
        Ok(activation) => {
            activation.clear();
            panic!("an execution-context worker must exclude Relay 0.9");
        }
        Err(error) => error.to_string(),
    };
    assert!(error.contains("excludes Relay 0.9"), "{error}");
}

#[test]
fn invalid_worker_relay_requirement_reports_parse_error() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.blocking_lock();
    let missing_binary = std::env::temp_dir().join(format!("unused-worker-{}", Uuid::now_v7()));
    let (_manifest_dir, manifest_ref) = write_manifest_with_relay(&missing_binary, "not semver");

    let error = match load_worker_plugins([WorkerPluginLoadSpec {
        plugin_id: "fixture_worker".into(),
        manifest_ref: manifest_ref.to_string_lossy().into_owned(),
        environment_ref: None,
        config: Map::new(),
    }]) {
        Ok(activation) => {
            activation.clear();
            panic!("invalid relay requirement should fail");
        }
        Err(error) => error.to_string(),
    };
    assert!(error.contains("invalid compat.relay"), "{error}");
}

#[test]
fn command_worker_entrypoint_is_resolved_relative_to_manifest() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.blocking_lock();
    let relay = supported_relay_requirement();
    let (manifest_dir, manifest_ref) =
        write_worker_manifest("fixture_worker", &relay, "command", "missing-worker");

    let error = match load_worker_plugins([WorkerPluginLoadSpec {
        plugin_id: "fixture_worker".into(),
        manifest_ref: manifest_ref.to_string_lossy().into_owned(),
        environment_ref: None,
        config: Map::new(),
    }]) {
        Ok(activation) => {
            activation.clear();
            panic!("missing relative command worker should fail");
        }
        Err(error) => error.to_string(),
    };
    assert!(error.contains("failed to spawn command worker"), "{error}");
    assert_error_mentions_manifest_relative_entrypoint(
        &error,
        manifest_dir.path(),
        "missing-worker",
    );
}

#[test]
fn python_worker_without_managed_environment_is_rejected() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.blocking_lock();
    let relay = supported_relay_requirement();
    let (_manifest_dir, manifest_ref) = write_worker_manifest(
        "fixture_worker",
        &relay,
        "python",
        "fixture_worker:create_plugin",
    );

    let error = match load_worker_plugins([WorkerPluginLoadSpec {
        plugin_id: "fixture_worker".into(),
        manifest_ref: manifest_ref.to_string_lossy().into_owned(),
        environment_ref: None,
        config: Map::new(),
    }]) {
        Ok(activation) => {
            activation.clear();
            panic!("direct Python worker loading should fail");
        }
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("requires a lifecycle-managed environment_ref")
            && error.contains("plugins add"),
        "{error}"
    );
}

#[test]
fn python_worker_uses_configured_environment() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.blocking_lock();
    let environment_name = Sha256::digest(b"fixture_worker")
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let missing_environment = std::env::temp_dir()
        .join(format!("missing-python-environment-{}", Uuid::now_v7()))
        .join(".dynamic-plugin-environments")
        .join(environment_name);
    let relay = supported_relay_requirement();
    let (_manifest_dir, manifest_ref) = write_worker_manifest(
        "fixture_worker",
        &relay,
        "python",
        "fixture_worker:create_plugin",
    );

    let error = match load_worker_plugins([WorkerPluginLoadSpec {
        plugin_id: "fixture_worker".into(),
        manifest_ref: manifest_ref.to_string_lossy().into_owned(),
        environment_ref: Some(missing_environment.to_string_lossy().into_owned()),
        config: Map::new(),
    }]) {
        Ok(activation) => {
            activation.clear();
            panic!("missing configured Python interpreter should fail");
        }
        Err(error) => error.to_string(),
    };
    assert!(
        error.contains("configured Python worker environment interpreter")
            && error.contains("does not exist"),
        "{error}"
    );
}

#[tokio::test]
async fn embedded_host_activates_cli_installed_python_worker() {
    let Some(registry) = std::env::var_os("NEMO_RELAY_TEST_PYTHON_REGISTRY") else {
        eprintln!("skipping CLI installation test outside test-python-plugin-e2e");
        return;
    };
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let registry = PathBuf::from(registry);
    let validate = || -> crate::DynamicPluginValidationReport {
        let report = crate::validate(PluginConfig::default(), Some(registry.join("plugins.toml")))
            .expect("read-only preflight");
        let [worker]: [_; 1] = report.dynamic_plugins.try_into().expect("one worker");
        worker
    };
    let preflight = validate();
    assert!(preflight.selected && preflight.failure.is_none());
    assert_eq!(
        preflight.status.environment,
        crate::DynamicPluginCheckState::Valid
    );
    let initialize =
        || crate::initialize(PluginConfig::default(), Some(registry.join("plugins.toml")));
    let mut activation = initialize()
        .await
        .expect("activate the CLI-approved installation");
    let report = activation.report();
    let [worker] = report.dynamic_plugins.as_slice() else {
        panic!("expected one example worker")
    };
    assert_eq!(worker.plugin_id, "examples.python_grpc_worker");
    assert!(worker.selected && worker.failure.is_none(), "{worker:?}");
    assert_eq!(
        worker.status.environment,
        crate::DynamicPluginCheckState::Valid
    );
    let rewritten = tool_request_intercepts("lookup", json!({ "query": "relay" }))
        .await
        .unwrap();
    assert_eq!(rewritten["_nemo_relay_plugin"]["tool"], "lookup");
    activation.close().unwrap();

    let state: Json =
        serde_json::from_slice(&std::fs::read(registry.join(".dynamic-plugins.json")).unwrap())
            .unwrap();
    let environment = Path::new(
        state["records"][0]["source"]["environment_ref"]
            .as_str()
            .unwrap(),
    );
    let changed = tempfile::NamedTempFile::new_in(environment).unwrap();
    let rejected = validate();
    assert!(!rejected.selected);
    assert_eq!(
        rejected.status.environment,
        crate::DynamicPluginCheckState::Invalid
    );
    let failure = rejected
        .failure
        .expect("preflight should report the changed environment");
    assert_eq!(failure.code, "environment_failed");
    assert_eq!(failure.phase, crate::DynamicPluginFailurePhase::Validation);
    let error = initialize()
        .await
        .err()
        .expect("reject a changed environment");
    assert!(
        error.to_string().contains("changed after provisioning"),
        "{error}"
    );
    drop(changed);
}

#[tokio::test]
async fn python_worker_host_runtime_mark_and_mutated_request_round_trip() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let Some(environment_ref) = std::env::var_os("NEMO_RELAY_PYTHON_PLUGIN_TEST_ENVIRONMENT")
    else {
        eprintln!(
            "skipping Python worker round-trip; NEMO_RELAY_PYTHON_PLUGIN_TEST_ENVIRONMENT is unset"
        );
        return;
    };
    let manifest_ref = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../examples/python-grpc-worker-plugin/relay-plugin.toml");
    let config = Map::from_iter([("tag".into(), json!("managed-environment"))]);
    let mut cleanup =
        load_and_initialize_python_worker(&manifest_ref, &PathBuf::from(environment_ref), config)
            .await;

    let events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured = events.clone();
    let subscriber_name = "python_worker_host_runtime_round_trip";
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| captured.lock().unwrap().push(event.clone())),
    )
    .expect("test subscriber should register");
    cleanup.subscriber_name = Some(subscriber_name);

    event(
        EmitMarkEventParams::builder()
            .name("external-plugin-event-metadata-injection-python-round-trip")
            .metadata(json!({"existing": true}))
            .build(),
    )
    .expect("Python injector mark should emit");
    flush_subscribers().expect("Python injector mark should flush");
    let injected = find_event(
        &events.lock().unwrap(),
        "external-plugin-event-metadata-injection-python-round-trip",
        None,
    )
    .clone();
    assert_eq!(injected.metadata().unwrap()["existing"], true);
    assert_eq!(
        injected.metadata().unwrap()["external.injector.transport"],
        "python_grpc_worker"
    );

    let rewritten = tool_request_intercepts("lookup", json!({ "query": "relay" }))
        .await
        .expect("Python callback should emit a mark and return its mutation");
    assert_eq!(
        rewritten["_nemo_relay_plugin"]["tag"],
        "managed-environment"
    );

    let tool_result = tool_call_execute(
        ToolCallExecuteParams::builder()
            .name("python-worker-tool")
            .args(json!({ "query": "relay" }))
            .func(Arc::new(|args| {
                Box::pin(async move {
                    Ok(ToolExecutionResult::annotated(
                        json!({ "provider_result": true, "args": args }),
                        json!({ "source": "provider" }),
                    ))
                })
            }))
            .build(),
    )
    .await
    .expect("Python tool execution intercept should call ToolNext and return its outcome");
    assert_eq!(tool_result.result["provider_result"], true);
    assert_eq!(
        tool_result.result["args"]["_nemo_relay_plugin"]["tag"],
        "managed-environment"
    );
    assert_eq!(
        tool_result.annotation,
        Some(json!({
            "upstream": { "source": "provider" },
            "worker": {
                "tool_name": "python-worker-tool",
                "tag": "managed-environment",
            },
        }))
    );

    flush_subscribers().expect("Python callback mark should flush");
    let captured_events = events.lock().unwrap();
    let tool_start = find_event(
        &captured_events,
        "python-worker-tool",
        Some(ScopeCategory::Start),
    );
    let runtime_scope = find_event(
        &captured_events,
        "example.python_worker.request",
        Some(ScopeCategory::Start),
    );
    assert_eq!(runtime_scope.parent_uuid(), Some(tool_start.uuid()));
    assert!(runtime_scope.propagation_traceparent().is_some());
    let runtime_mark = find_event(&captured_events, "example.python_worker.tool_request", None);
    assert_eq!(runtime_mark.parent_uuid(), Some(runtime_scope.uuid()));
    let tool_mark = find_event(
        &captured_events,
        "example.python_worker.tool_execution",
        None,
    );
    assert_eq!(
        tool_mark.data(),
        Some(&json!({
            "tool_name": "python-worker-tool",
            "tag": "managed-environment",
        }))
    );
    drop(captured_events);

    drop(cleanup);
}

#[tokio::test]
async fn python_worker_execution_codec_context_round_trips_host_codecs() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let Some(environment_ref) = std::env::var_os("NEMO_RELAY_PYTHON_PLUGIN_TEST_ENVIRONMENT")
    else {
        eprintln!(
            "skipping Python worker codec-context round-trip; \
             NEMO_RELAY_PYTHON_PLUGIN_TEST_ENVIRONMENT is unset"
        );
        return;
    };
    let (manifest_dir, manifest_ref) = write_python_codec_context_worker();
    let cleanup = load_and_initialize_python_worker(
        &manifest_ref,
        &PathBuf::from(environment_ref),
        Map::new(),
    )
    .await;

    struct Case {
        name: &'static str,
        identity_kind: &'static str,
        identity_id: &'static str,
        answer: &'static str,
        expected_usage: Json,
        request_codec: Arc<dyn LlmCodec>,
        response_codec: Arc<dyn LlmResponseCodec>,
    }

    for case in [
        Case {
            name: "builtin-openai-chat",
            identity_kind: "builtin",
            identity_id: "openai_chat",
            answer: "provider answer",
            expected_usage: Json::Null,
            request_codec: Arc::new(OpenAIChatCodec),
            response_codec: Arc::new(OpenAIChatCodec),
        },
        Case {
            name: "runtime-openai-chat",
            identity_kind: "runtime",
            identity_id: "tests.openai_chat.v1",
            answer: "runtime answer",
            expected_usage: serde_json::to_value(codec_context_cache_usage()).unwrap(),
            request_codec: Arc::new(RuntimeOpenAiChatCodec),
            response_codec: Arc::new(RuntimeOpenAiChatCodec),
        },
    ] {
        TASK_SCOPE_STACK
            .scope(create_scope_stack(), async {
                let agent = push_scope(
                    PushScopeParams::builder()
                        .name(&format!("python-worker-snapshot-agent-{}", case.name))
                        .scope_type(ScopeType::Agent)
                        .build(),
                )
                .unwrap();
                let expected_snapshot = serde_json::to_value(
                    nemo_relay_runtime::api::runtime::current_scope_stack_snapshot().unwrap(),
                )
                .unwrap();
                let provider_only = json!({"lane": case.name, "preserve": true});
                let expected_provider_only = provider_only.clone();
                let answer = case.answer;
                let response = llm_call_execute(
                    LlmCallExecuteParams::builder()
                        .name(format!("python-worker-codec-context-{}", case.name))
                        .request(LlmRequest {
                            headers: Map::new(),
                            content: json!({
                                "model": "caller-model",
                                "messages": [{"role": "user", "content": "hello"}],
                                "provider_only": provider_only,
                            }),
                        })
                        .codec(case.request_codec)
                        .response_codec(case.response_codec)
                        .func(Arc::new(move |request| {
                            let expected_provider_only = expected_provider_only.clone();
                            Box::pin(async move {
                                assert_eq!(request.content["model"], "worker-model");
                                assert_eq!(
                                    request.content["provider_only"],
                                    expected_provider_only
                                );
                                Ok(json!({
                                    "id": "chatcmpl-codec-context",
                                    "object": "chat.completion",
                                    "model": "provider-model",
                                    "choices": [{
                                        "index": 0,
                                        "message": {"role": "assistant", "content": answer},
                                        "finish_reason": "stop",
                                    }],
                                }))
                            })
                        }))
                        .build(),
                )
                .await
                .unwrap_or_else(|error| panic!("{} codec-context call failed: {error}", case.name));

                assert_eq!(
                    response["_codec_context_probe"],
                    json!({
                        "request_kind": case.identity_kind,
                        "request_id": case.identity_id,
                        "response_kind": case.identity_kind,
                        "response_id": case.identity_id,
                        "decoded_model": "provider-model",
                        "decoded_message": case.answer,
                        "decoded_usage": case.expected_usage,
                    })
                );
                assert_eq!(response["_content_projection_probe"], json!({
                    "request_text": "hello", "request_index": 0,
                    "response_text": answer, "typed_kinds": ["text", "refusal", "tool_call", "provider_native"],
                    "standalone_text": "first\n\nnative", "argument_kind": "json", "arguments": {"q":1},
                }));
                assert_eq!(response["_scope_stack_snapshot_probe"], expected_snapshot);
                assert_eq!(
                    response["_scope_stack_snapshot_probe"]["scopes"]
                        .as_array()
                        .unwrap()
                        .last()
                        .unwrap()["scope_id"],
                    agent.uuid.to_string()
                );
                pop_scope(PopScopeParams::builder().handle_uuid(&agent.uuid).build()).unwrap();
            })
            .await;
    }

    drop(cleanup);
    drop(manifest_dir);
}

struct RuntimeOpenAiChatCodec;

impl LlmCodec for RuntimeOpenAiChatCodec {
    fn codec_identity(&self) -> LlmCodecIdentity {
        LlmCodecIdentity::Runtime("tests.openai_chat.v1".into())
    }

    fn decode(&self, request: &LlmRequest) -> FlowResult<AnnotatedLlmRequest> {
        OpenAIChatCodec.decode(request)
    }

    fn encode(
        &self,
        annotated: &AnnotatedLlmRequest,
        original: &LlmRequest,
    ) -> FlowResult<LlmRequest> {
        OpenAIChatCodec.encode(annotated, original)
    }
}

impl LlmResponseCodec for RuntimeOpenAiChatCodec {
    fn codec_identity(&self) -> LlmCodecIdentity {
        LlmCodecIdentity::Runtime("tests.openai_chat.v1".into())
    }

    fn decode_response(&self, response: &Json) -> FlowResult<AnnotatedLlmResponse> {
        let mut annotated = OpenAIChatCodec.decode_response(response)?;
        annotated.usage = Some(codec_context_cache_usage());
        Ok(annotated)
    }
}

fn codec_context_cache_usage() -> nemo_relay_types::codec::response::Usage {
    use nemo_relay_types::codec::response::{CacheWriteTokenCounts, Usage};

    Usage {
        cache_write_tokens: Some(vec![
            CacheWriteTokenCounts {
                count: u64::MAX,
                duration: None,
            },
            CacheWriteTokenCounts {
                count: 0,
                duration: Some(0),
            },
            CacheWriteTokenCounts {
                count: 7,
                duration: Some(3600),
            },
            CacheWriteTokenCounts {
                count: 5,
                duration: Some(999),
            },
            CacheWriteTokenCounts {
                count: 1,
                duration: Some(999),
            },
        ]),
        ..Default::default()
    }
}

struct FixtureCodec;

impl LlmCodec for FixtureCodec {
    fn decode(&self, request: &LlmRequest) -> FlowResult<AnnotatedLlmRequest> {
        Ok(AnnotatedLlmRequest {
            instructions: None,
            api_specific: None,
            messages: Vec::new(),
            model: Some("fixture-model".into()),
            params: None,
            tools: None,
            tool_choice: None,
            store: None,
            previous_response_id: None,
            truncation: None,
            reasoning: None,
            include: None,
            user: None,
            metadata: None,
            service_tier: None,
            parallel_tool_calls: None,
            max_output_tokens: None,
            max_tool_calls: None,
            top_logprobs: None,
            stream: None,
            extra: request.content.as_object().cloned().unwrap_or_default(),
        })
    }

    fn encode(
        &self,
        annotated: &AnnotatedLlmRequest,
        original: &LlmRequest,
    ) -> FlowResult<LlmRequest> {
        Ok(LlmRequest {
            headers: original.headers.clone(),
            content: Json::Object(annotated.extra.clone()),
        })
    }
}

struct LoadedWorker {
    activation: Option<WorkerPluginActivation>,
    _manifest_dir: TempDir,
}

struct PythonWorkerCleanup {
    activation: Option<WorkerPluginActivation>,
    subscriber_name: Option<&'static str>,
}

impl PythonWorkerCleanup {
    fn new(activation: WorkerPluginActivation) -> Self {
        Self {
            activation: Some(activation),
            subscriber_name: None,
        }
    }
}

async fn load_and_initialize_python_worker(
    manifest_ref: &Path,
    environment_ref: &Path,
    config: Map<String, Json>,
) -> PythonWorkerCleanup {
    let activation = load_worker_plugins([WorkerPluginLoadSpec {
        plugin_id: "examples.python_grpc_worker".into(),
        manifest_ref: manifest_ref.to_string_lossy().into_owned(),
        environment_ref: Some(environment_ref.to_string_lossy().into_owned()),
        config: config.clone(),
    }])
    .expect("managed Python worker should load");
    let cleanup = PythonWorkerCleanup::new(activation);
    let mut plugin_config = PluginConfig::default();
    plugin_config.components.push(PluginComponentSpec {
        kind: "examples.python_grpc_worker".into(),
        enabled: true,
        config,
    });
    test_initialize_plugin_host_exact(plugin_config)
        .await
        .expect("managed Python worker should initialize");
    cleanup
}

impl Drop for PythonWorkerCleanup {
    fn drop(&mut self) {
        if let Some(subscriber_name) = self.subscriber_name.take() {
            let _ = deregister_subscriber(subscriber_name);
        }
        let _ = test_close_plugin_host();
        if let Some(activation) = self.activation.take() {
            activation.clear();
        }
    }
}

impl LoadedWorker {
    fn clear(mut self) {
        test_close_plugin_host().expect("worker plugin config should clear");
        if let Some(activation) = self.activation.take() {
            activation.clear();
        }
    }
}

impl Drop for LoadedWorker {
    fn drop(&mut self) {
        let _ = test_close_plugin_host();
        if let Some(activation) = self.activation.take() {
            activation.clear();
        }
    }
}

async fn load_and_initialize_fixture(config: Map<String, Json>) -> LoadedWorker {
    let fixture = build_fixture_worker();
    let (manifest_dir, manifest_ref) = write_manifest(fixture.binary_path());

    let activation = load_worker_plugins([WorkerPluginLoadSpec {
        plugin_id: "fixture_worker".into(),
        manifest_ref: manifest_ref.to_string_lossy().into_owned(),
        environment_ref: None,
        config: config.clone(),
    }])
    .expect("worker plugin should load");

    let mut plugin_config = PluginConfig::default();
    plugin_config.components.push(PluginComponentSpec {
        kind: "fixture_worker".into(),
        enabled: true,
        config,
    });
    test_initialize_plugin_host_exact(plugin_config)
        .await
        .expect("worker plugin should initialize");

    LoadedWorker {
        activation: Some(activation),
        _manifest_dir: manifest_dir,
    }
}

struct BuiltWorkerFixture {
    binary_path: PathBuf,
}

impl BuiltWorkerFixture {
    fn binary_path(&self) -> &Path {
        &self.binary_path
    }
}

fn build_fixture_worker() -> BuiltWorkerFixture {
    enable_operational_logs();
    let binary_path = std::env::var_os("NEMO_RELAY_TEST_WORKER_PLUGIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/test-plugin-fixtures/debug")
                .join(format!(
                    "nemo-relay-worker-plugin-fixture{}",
                    std::env::consts::EXE_SUFFIX
                ))
        });
    assert!(
        binary_path.exists(),
        "fixture worker binary is missing; run `just build-test-plugin-fixtures`: {}",
        binary_path.display()
    );
    BuiltWorkerFixture { binary_path }
}

fn write_manifest(binary: &Path) -> (TempDir, PathBuf) {
    let relay = supported_relay_requirement();
    write_manifest_with_relay(binary, &relay)
}

fn write_manifest_with_relay(binary: &Path, relay: &str) -> (TempDir, PathBuf) {
    write_worker_manifest(
        "fixture_worker",
        relay,
        "rust",
        binary.to_string_lossy().as_ref(),
    )
}

fn write_worker_manifest(
    plugin_id: &str,
    relay: &str,
    runtime: &str,
    entrypoint: &str,
) -> (TempDir, PathBuf) {
    write_manifest_text(&format!(
        r#"
manifest_version = 1

[plugin]
id = {plugin_id}
kind = "worker"

[compat]
relay = {relay}
worker_protocol = "nvidia.nemo.relay.worker.v1"

[defaults]
enabled = false

[capabilities]
items = ["plugin_worker"]

[load]
runtime = {runtime}
entrypoint = {entrypoint}
"#,
        plugin_id = toml_string(plugin_id),
        relay = toml_string(relay),
        runtime = toml_string(runtime),
        entrypoint = toml_string(entrypoint)
    ))
}

fn write_python_codec_context_worker() -> (TempDir, PathBuf) {
    const WORKER: &str = r#"
from nemo_relay_plugin import WorkerPlugin, codecs, serve_plugin


class CodecContextProbe(WorkerPlugin):
    plugin_id = "examples.python_grpc_worker"

    def register(self, ctx, config):
        del config

        async def execute(_name, request, context, next_call):
            if context.response_codec is None:
                raise RuntimeError("unary response codec context is unavailable")
            request_codec = context.request_codec.resolve_codec()
            response_codec = context.response_codec.resolve_codec()
            if request_codec is None or response_codec is None:
                raise RuntimeError("directional codec capability is unavailable")

            annotated = await request_codec.decode(request)
            annotated["model"] = "worker-model"
            encoded = await request_codec.encode(annotated, request)
            response = await next_call.call(encoded)
            decoded = await response_codec.decode(response)
            if ctx.runtime is None:
                raise RuntimeError("host runtime is unavailable")
            snapshot = await ctx.runtime.current_scope_stack_snapshot()
            if snapshot is None:
                raise RuntimeError("enclosing Agent snapshot is unavailable")

            result = dict(response)
            request_view = await codecs.last_message(ctx.runtime, annotated)
            response_view = await codecs.output(ctx.runtime, decoded)
            standalone = await codecs.MessageView.from_content(ctx.runtime, [
                {"type": "text", "text": "first"},
                {"type": "refusal", "refusal": ""},
                {"type": "tool_use", "id": "c", "name": "f", "input": {"q": 1}},
                {"type": "provider_native", "provider": "custom", "kind": "extension", "value": {"text": "native"}},
            ])
            entries = list(standalone.parts())
            result["_content_projection_probe"] = {
                "request_text": request_view.text(), "request_index": next(request_view.parts()).location.message_index,
                "response_text": response_view.text(), "typed_kinds": [entry.kind for entry in entries],
                "standalone_text": standalone.text(), "argument_kind": entries[2].tool_call.arguments.kind,
                "arguments": entries[2].tool_call.arguments.value,
            }
            result["_scope_stack_snapshot_probe"] = {
                "scopes": [
                    {"scope_id": entry.scope_id, "scope_type": entry.scope_type.value}
                    for entry in snapshot.scopes
                ]
            }
            result["_codec_context_probe"] = {
                "request_kind": context.request_codec.codec.kind,
                "request_id": context.request_codec.codec.id,
                "response_kind": context.response_codec.codec.kind,
                "response_id": context.response_codec.codec.id,
                "decoded_model": decoded.get("model"),
                "decoded_message": decoded.get("message"),
                "decoded_usage": decoded.get("usage"),
            }
            return result

        ctx.register_llm_execution_intercept("codec_context_probe", execute)


async def main():
    await serve_plugin(CodecContextProbe())
"#;

    let relay = supported_relay_requirement();
    let (temp, manifest) = write_worker_manifest(
        "examples.python_grpc_worker",
        &relay,
        "python",
        "codec_context_probe:main",
    );
    std::fs::write(temp.path().join("codec_context_probe.py"), WORKER)
        .expect("Python codec-context worker fixture should be written");
    (temp, manifest)
}

fn write_manifest_text(contents: &str) -> (TempDir, PathBuf) {
    let temp = TempDir::new().expect("manifest tempdir should be created");
    let manifest = temp.path().join("relay-plugin.toml");
    std::fs::write(&manifest, contents).expect("manifest should be written");
    (temp, manifest)
}

fn toml_string(value: &str) -> String {
    format!("{value:?}")
}

fn supported_relay_requirement() -> String {
    ">=1.1.0,<2.0".into()
}

fn assert_error_mentions_manifest_relative_entrypoint(
    error: &str,
    manifest_dir: &Path,
    entrypoint: &str,
) {
    let manifest_dir_name = manifest_dir
        .file_name()
        .expect("manifest dir should have a leaf name")
        .to_string_lossy();
    let manifest_dir_pos = error.find(manifest_dir_name.as_ref()).unwrap_or_else(|| {
        panic!("error did not mention manifest dir '{manifest_dir_name}': {error}")
    });
    assert!(
        error[manifest_dir_pos + manifest_dir_name.len()..].contains(entrypoint),
        "error did not mention entrypoint '{entrypoint}' after manifest dir '{manifest_dir_name}': {error}"
    );
}

fn find_event<'a>(
    events: &'a [Event],
    name: &str,
    scope_category: Option<ScopeCategory>,
) -> &'a Event {
    events
        .iter()
        .find(|event| event.name() == name && event.scope_category() == scope_category)
        .unwrap_or_else(|| panic!("event {name:?} with category {scope_category:?} not found"))
}

fn assert_parent(
    events: &[Event],
    name: &str,
    scope_category: Option<ScopeCategory>,
    expected_parent: Option<Uuid>,
) {
    let event = find_event(events, name, scope_category);
    assert_eq!(event.parent_uuid(), expected_parent);
}

fn assert_not_parent(
    events: &[Event],
    name: &str,
    scope_category: Option<ScopeCategory>,
    excluded_parent: Uuid,
) {
    let event = find_event(events, name, scope_category);
    assert_ne!(event.parent_uuid(), Some(excluded_parent));
}
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scope_stack_snapshot_worker_correlates_parallel_agent_llm_and_tool_callbacks() {
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let loaded = load_and_initialize_fixture(Map::from_iter([(
        "inspect_execution_snapshots".into(),
        json!(true),
    )]))
    .await;
    let barrier = Arc::new(tokio::sync::Barrier::new(2));
    let run_agent = |name: &'static str| {
        let barrier = barrier.clone();
        tokio::spawn(TASK_SCOPE_STACK.scope(create_scope_stack(), async move {
            let agent = push_scope(
                PushScopeParams::builder()
                    .name(name)
                    .scope_type(ScopeType::Agent)
                    .build(),
            )
            .unwrap();
            let expected = serde_json::to_value(
                nemo_relay_runtime::api::runtime::current_scope_stack_snapshot().unwrap(),
            )
            .unwrap();
            barrier.wait().await;
            let llm = llm_call_execute(
                LlmCallExecuteParams::builder()
                    .name(name)
                    .request(LlmRequest {
                        headers: Map::new(),
                        content: json!({"agent": name}),
                    })
                    .func(Arc::new(|_| {
                        Box::pin(async { Ok(json!({"tool_call_id": "call_1"})) })
                    }))
                    .build(),
            )
            .await
            .unwrap();
            let tool = tool_call_execute(
                ToolCallExecuteParams::builder()
                    .name("snapshot-tool")
                    .args(json!({"agent": name}))
                    .tool_call_id("call_1")
                    .func(Arc::new(|arguments| {
                        Box::pin(async move { Ok(ToolExecutionResult::new(arguments)) })
                    }))
                    .build(),
            )
            .await
            .unwrap();
            assert_eq!(llm["scope_stack_snapshot"], expected);
            assert_eq!(tool.result["scope_stack_snapshot"], expected);
            assert_eq!(tool.result["snapshot_tool_call_id"], "call_1");
            assert_eq!(llm["tool_call_id"], "call_1");
            let scopes = expected["scopes"].as_array().unwrap();
            assert_eq!(scopes.last().unwrap()["scope_id"], agent.uuid.to_string());
            assert_eq!(scopes.last().unwrap()["scope_type"], "agent");
            pop_scope(PopScopeParams::builder().handle_uuid(&agent.uuid).build()).unwrap();
            (
                agent.uuid,
                llm["scope_stack_snapshot"].clone(),
                tool.result["scope_stack_snapshot"].clone(),
            )
        }))
    };
    let (first, second) = tokio::join!(
        run_agent("snapshot-agent-first"),
        run_agent("snapshot-agent-second")
    );
    let (first_agent, first_llm, first_tool) = first.unwrap();
    let (second_agent, second_llm, second_tool) = second.unwrap();
    assert_ne!(first_agent, second_agent);
    assert_eq!(first_llm, first_tool);
    assert_eq!(second_llm, second_tool);
    assert_ne!(first_llm, second_llm);
    loaded.clear();
}

/// Validation workers close immediately; only enabled configurations retain active workers.
#[tokio::test]
async fn worker_multiple_component_configurations_are_isolated_and_cleaned_up() {
    const MODE: &str = "NEMO_RELAY_TEST_WORKER_MULTIPLE_COMPONENTS";
    if std::env::var_os(MODE).is_none() {
        // Isolate the forwarded fixture setting from other tests in this process.
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "worker_plugin_integration_tests::worker_multiple_component_configurations_are_isolated_and_cleaned_up", "--nocapture"])
            .env(MODE, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "component worker subprocess failed: {}\n{}\n{}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        assert!(
            String::from_utf8_lossy(&output.stdout)
                .contains("test result: ok. 1 passed; 0 failed;"),
            "component worker subprocess did not run exactly one test: {}",
            String::from_utf8_lossy(&output.stdout),
        );
        return;
    }
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let fixture = build_fixture_worker();
    let (_manifest_dir, manifest_ref) = write_manifest(fixture.binary_path());
    let manifest = std::fs::read_to_string(&manifest_ref).unwrap();
    std::fs::write(
        &manifest_ref,
        format!("{manifest}\nforward_env = [\"{MODE}\"]\n"),
    )
    .unwrap();
    for (flag, enabled) in [
        ("tool_request_error", true),
        ("reject", true),
        ("tool_request_error", false),
    ] {
        let diagnostics = enabled_worker_diagnostics();
        let activation = load_worker_plugins_with_diagnostics(
            [WorkerPluginLoadSpec {
                plugin_id: "fixture_worker".into(),
                manifest_ref: manifest_ref.display().to_string(),
                environment_ref: None,
                config: Map::new(),
            }],
            &diagnostics,
        )
        .unwrap();
        let mut config = PluginConfig::default();
        for (index, component_config) in [Map::new(), Map::from_iter([(flag.into(), json!(true))])]
            .into_iter()
            .enumerate()
        {
            config.components.push(PluginComponentSpec {
                kind: "fixture_worker".into(),
                enabled: index == 0 || enabled,
                config: component_config,
            });
        }
        let initialized = test_initialize_plugin_host_exact(config).await;
        if flag == "reject" {
            let error =
                initialized.expect_err("invalid additional configuration must fail activation");
            assert!(
                error.to_string().contains("fixture rejection requested"),
                "{error}"
            );
        } else {
            initialized.unwrap();
            let result = tool_request_intercepts("demo_tool", json!({"input": "value"})).await;
            if enabled {
                let error = result.expect_err("the second worker must apply its own configuration");
                assert!(
                    error
                        .to_string()
                        .contains("fixture tool request error requested"),
                    "{error}"
                );
            } else {
                result.expect("disabled configuration must not install its failing callback");
            }
        }
        let snapshot = worker_diagnostic_snapshot(&diagnostics);
        let started = snapshot
            .events
            .iter()
            .filter(|event| event.code() == "plugin.worker.started")
            .count();
        let cleaned = snapshot
            .events
            .iter()
            .filter(|event| event.code() == "plugin.worker.process_cleaned")
            .count();
        assert!(cleaned > 0, "validation must clean up its temporary worker");
        assert_eq!(
            started - cleaned,
            if enabled && flag != "reject" { 2 } else { 1 },
            "only enabled component workers may remain alive after validation"
        );
        test_close_plugin_host().unwrap();
        activation.clear();
        let snapshot = worker_diagnostic_snapshot(&diagnostics);
        assert_eq!(
            snapshot
                .events
                .iter()
                .filter(|event| event.code() == "plugin.worker.process_cleaned")
                .count(),
            started
        );
    }
}

#[tokio::test]
async fn python_worker_application_context_float_boundary_round_trips() {
    use nemo_relay_types::api::tool::ApplicationExecutionContext;
    let _guard = WORKER_PLUGIN_TEST_LOCK.lock().await;
    let Some(environment_ref) = std::env::var_os("NEMO_RELAY_PYTHON_PLUGIN_TEST_ENVIRONMENT")
    else {
        eprintln!("skipping Python context boundary RPC: managed environment is unset");
        return;
    };
    let (manifest_directory, manifest) = write_worker_manifest(
        "examples.python_grpc_worker",
        &supported_relay_requirement(),
        "python",
        "context_boundary:main",
    );
    std::fs::write(manifest_directory.path().join("context_boundary.py"), r#"
from nemo_relay_plugin import WorkerPlugin, ToolExecutionInterceptOutcome, serve_plugin

class ContextBoundary(WorkerPlugin):
    plugin_id = "examples.python_grpc_worker"

    def register(self, context, config):
        async def inspect(invocation, next_call):
            downstream = await next_call.call(invocation.args)
            return ToolExecutionInterceptOutcome(result=downstream.result, annotation={"received": invocation.execution_context})
        context.register_tool_execution_intercept("context-boundary", inspect)

async def main():
    await serve_plugin(ContextBoundary())
"#).unwrap();
    let cleanup =
        load_and_initialize_python_worker(&manifest, &PathBuf::from(environment_ref), Map::new())
            .await;
    for number in [1e-7, 1e-6, 1e-5, 1e16, -0.0, f64::from_bits(1), f64::MAX] {
        let mut source = json!({"data":{"number":number,"padding":""}});
        let overhead = serde_json::to_vec(&source).unwrap().len();
        source["data"]["padding"] = json!("x".repeat(16_384 - overhead));
        assert_eq!(serde_json::to_vec(&source).unwrap().len(), 16_384);
        let context = ApplicationExecutionContext::try_from(source.clone()).unwrap();
        let result = tool_call_execute(
            ToolCallExecuteParams::builder()
                .name("python-context-boundary")
                .args(json!({"tool_ran":true}))
                .execution_context(context)
                .func(Arc::new(|arguments| {
                    Box::pin(async move { Ok(ToolExecutionResult::new(arguments)) })
                }))
                .build(),
        )
        .await
        .expect("host-accepted boundary must reach the Python interceptor and tool");
        assert_eq!(result.result, json!({"tool_ran":true}));
        assert_eq!(result.annotation.unwrap()["received"], source);
    }
    drop(cleanup);
}
