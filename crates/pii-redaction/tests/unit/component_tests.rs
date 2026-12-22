// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for the PII redaction plugin component contract.
#![allow(clippy::await_holding_lock)]

use super::*;
use crate::api::event::{
    BaseEvent, CategoryProfile, DataSchema, Event, EventCategory, EventSanitizeFields,
    GUARDRAIL_OUTCOME_FAILED, GUARDRAIL_OUTCOME_METADATA_KEY, GUARDRAIL_OUTCOME_REJECTED,
    LOG_SEVERITY_METADATA_KEY, LogSeverity, METRIC_DATA_SCHEMA_NAME, METRIC_DATA_SCHEMA_VERSION,
    MarkEvent, MetricEnvelope, MetricKind, MetricMeasurement, MetricValueType, ScopeCategory,
    ScopeEvent,
};
use crate::api::llm::{
    LlmCallEndParams, LlmCallExecuteParams, LlmCallParams, LlmRequest, LlmStreamCallExecuteParams,
    llm_call, llm_call_end, llm_call_execute, llm_stream_call_execute,
};
use crate::api::runtime::{
    BuiltinLlmCodec, LlmCodecIdentity, LlmExecutionNextFn, LlmJsonStream,
    LlmSanitizeRequestContext, LlmSanitizeResponseContext, LlmStreamExecutionNextFn,
    NemoRelayContextState, create_scope_stack, global_context, set_thread_scope_stack,
};
use crate::api::scope::{
    EmitMarkEventParams, EmitMetricEventParams, PopScopeParams, PushScopeParams, ScopeType, event,
    metric, pop_scope, push_scope,
};
use crate::api::subscriber::{deregister_subscriber, register_subscriber};
use crate::api::tool::{
    ToolCallEndParams, ToolCallExecuteParams, ToolCallParams, ToolExecutionResult, tool_call,
    tool_call_end, tool_call_execute,
};
use crate::plugin::{
    ConfigPolicy, DiagnosticLevel, HostPluginRegistrationContext, PluginComponentSpec,
    PluginConfig, PluginError, UnsupportedBehavior, ensure_builtin_plugins_registered,
    list_plugin_kinds, rollback_registrations, test_close_plugin_host,
    test_initialize_plugin_host_exact, test_validate_static_plugin_config,
};
use futures::StreamExt;
use nemo_relay_codecs::openai_chat::OpenAIChatCodec;
use nemo_relay_codecs::openai_responses::OpenAIResponsesCodec;
use nemo_relay_diagnostics::{DiagnosticLimits, DiagnosticQuery, Diagnostics, DiagnosticsSettings};
use nemo_relay_observability::OpenTelemetryType;
use nemo_relay_observability::atif::AtifAgentInfo;
use nemo_relay_observability::atof::AtofExporterConfig;
use nemo_relay_observability::otel::OpenTelemetryConfig;
use nemo_relay_observability::otel_metrics::OpenTelemetryMetricConfig;
use nemo_relay_types::codec::request::AnnotatedLlmRequest;
use nemo_relay_types::codec::traits::{LlmCodec, LlmResponseCodec};
use opentelemetry_proto::tonic::collector::metrics::v1::ExportMetricsServiceRequest;
use opentelemetry_proto::tonic::collector::trace::v1::ExportTraceServiceRequest;
use opentelemetry_sdk::trace::{InMemorySpanExporterBuilder, SdkTracerProvider};
use prost::Message;
use serde_json::json;
use std::collections::BTreeMap;
use std::io::{Read, Write};
use std::sync::Arc;
use std::sync::Mutex;
use std::sync::Once;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Duration;

#[path = "local_edit_tests.rs"]
mod local_edit_tests;

#[path = "document_target_tests.rs"]
mod document_target_tests;

#[path = "publication_diagnostics_tests.rs"]
mod publication_diagnostics_tests;

#[path = "recursive_export_tests.rs"]
mod recursive_export_tests;

#[path = "recursive_glob_tests.rs"]
mod recursive_glob_tests;

static TEST_LOGGING: Once = Once::new();

#[path = "trajectory_status_tests.rs"]
mod trajectory_status_tests;

#[path = "trajectory_tool_correlation_tests.rs"]
mod trajectory_tool_correlation_tests;

fn enable_operational_logs() {
    TEST_LOGGING.call_once(|| {
        let runtime =
            nemo_relay_logging::init_logging(&nemo_relay_logging::LoggingConfig::default())
                .expect("test logging should initialize");
        Box::leak(Box::new(runtime));
    });
}

fn component(config: Json) -> PluginComponentSpec {
    let Json::Object(config) = config else {
        panic!("component config must be an object");
    };
    PluginComponentSpec {
        kind: PII_REDACTION_PLUGIN_KIND.to_string(),
        enabled: true,
        config,
    }
}

fn plugin_config(config: Json) -> PluginConfig {
    PluginConfig {
        version: 1,
        components: vec![component(config)],
        policy: Default::default(),
    }
}

#[tokio::test]
async fn selector_diagnostics_use_plugin_registration_context() {
    let diagnostics = Diagnostics::from_settings(
        Diagnostics::default().source().clone(),
        DiagnosticsSettings {
            enabled: true,
            ..Default::default()
        },
    )
    .unwrap();
    let ctx = HostPluginRegistrationContext::with_diagnostics(&diagnostics);
    let backend = with_selector_diagnostics(
        CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: "redact".into(),
                detector: Some("email".into()),
                target_paths: vec!["/text".into()],
                ..BuiltinBackendConfig::default()
            },
            None,
        )
        .unwrap(),
        &ctx,
        None,
    );
    let sanitized = tool_sanitize_callback(backend)(
        "example.tool".into(),
        json!({"text": "alice@example.com"}),
    )
    .await
    .unwrap();
    assert_eq!(sanitized["text"], "[REDACTED]");
    let snapshot = diagnostics
        .snapshot(&DiagnosticQuery::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    assert!(snapshot.events.iter().any(|event| {
        event.code() == "pii_redaction.selector_evaluated"
            && event.component.key == "pii_redaction.selector"
            && event.detail.as_ref().is_some_and(|detail| {
                detail.message == "matched_paths=1 eligible_string_leaves=1 affected_values=1"
            })
    }));

    let profile_backend = with_selector_diagnostics(
        CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: "redact".into(),
                detector: Some("email".into()),
                ..BuiltinBackendConfig::default()
            },
            None,
        )
        .unwrap(),
        &ctx,
        Some("profile_1"),
    );
    let sanitized = tool_sanitize_callback(profile_backend)(
        "example.tool".into(),
        json!({"text": "alice@example.com"}),
    )
    .await
    .unwrap();
    assert_eq!(sanitized["text"], "[REDACTED]");
    let snapshot = diagnostics
        .snapshot(&DiagnosticQuery::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    assert!(snapshot.events.iter().any(|event| {
        event.code() == "pii_redaction.selector_evaluated"
            && event.component.key == "pii_redaction.selector.profile_1"
    }));
}

#[tokio::test]
async fn selector_diagnostic_admission_failures_do_not_disable_redaction() {
    let source = Diagnostics::default().source().clone();
    for (case, enabled, limits) in [
        ("disabled", false, DiagnosticLimits::default()),
        (
            "component_rejected",
            true,
            DiagnosticLimits {
                max_components: 1,
                ..Default::default()
            },
        ),
        (
            "extension_rejected",
            true,
            DiagnosticLimits {
                max_extensions: 0,
                ..Default::default()
            },
        ),
    ] {
        let diagnostics =
            Diagnostics::from_settings(source.clone(), DiagnosticsSettings { enabled, limits })
                .unwrap();
        let ctx = HostPluginRegistrationContext::with_diagnostics(&diagnostics);
        let backend = with_selector_diagnostics(
            CompiledBuiltinBackend::new(
                BuiltinBackendConfig {
                    action: "redact".into(),
                    detector: Some("email".into()),
                    target_paths: vec!["/text".into()],
                    ..BuiltinBackendConfig::default()
                },
                None,
            )
            .unwrap(),
            &ctx,
            None,
        );
        let sanitized = tool_sanitize_callback(backend)(
            "example.tool".into(),
            json!({"text": "alice@example.com"}),
        )
        .await
        .unwrap();
        assert_eq!(sanitized["text"], "[REDACTED]", "{case}");

        if enabled {
            let snapshot = diagnostics
                .snapshot(&DiagnosticQuery::default())
                .unwrap()
                .to_snapshot()
                .unwrap();
            assert!(snapshot.events.is_empty(), "{case}");
            assert_eq!(
                snapshot
                    .components
                    .iter()
                    .any(|component| component.identity.key == "pii_redaction.selector"),
                case == "extension_rejected",
                "{case}"
            );
        } else {
            assert!(diagnostics.snapshot(&DiagnosticQuery::default()).is_err());
        }
    }
}

struct CapturedOtlpRequest {
    path: String,
    body: Vec<u8>,
}

fn capture_one_otlp_request(
    listener: std::net::TcpListener,
) -> std::sync::mpsc::Receiver<CapturedOtlpRequest> {
    capture_otlp_requests(listener, 1)
}

fn capture_otlp_requests(
    listener: std::net::TcpListener,
    request_count: usize,
) -> std::sync::mpsc::Receiver<CapturedOtlpRequest> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        for _ in 0..request_count {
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
            let path = String::from_utf8_lossy(&bytes[..header_end])
                .lines()
                .next()
                .and_then(|line| line.split_whitespace().nth(1))
                .expect("request path")
                .to_string();
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .expect("collector should respond");
            sender
                .send(CapturedOtlpRequest {
                    path,
                    body: bytes[header_end..header_end + content_length].to_vec(),
                })
                .expect("capture receiver should remain available");
        }
    });
    receiver
}

#[test]
fn top_level_policy_controls_component_diagnostics() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let component_config = json!({
        "mode": "builtin",
        "input": false,
        "output": false,
        "tool_output": true,
        "builtin": {
            "action": "INVALID_ACTION",
            "target_paths": ["/secret"]
        }
    });

    let mut warn_config = plugin_config(component_config.clone());
    warn_config.policy = ConfigPolicy {
        unsupported_value: UnsupportedBehavior::Warn,
        ..ConfigPolicy::default()
    };
    let warn_report = test_validate_static_plugin_config(&warn_config);
    assert!(warn_report.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "pii_redaction.unsupported_value"
            && diagnostic.field.as_deref() == Some("builtin.action")
            && diagnostic.level == DiagnosticLevel::Warning
    }));

    let mut ignored_config = plugin_config(component_config);
    ignored_config.policy = ConfigPolicy {
        unsupported_value: UnsupportedBehavior::Ignore,
        ..ConfigPolicy::default()
    };
    let ignored_report = test_validate_static_plugin_config(&ignored_config);
    assert!(
        !ignored_report
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "pii_redaction.unsupported_value")
    );

    let mut unknown_field_config = plugin_config(json!({
        "mode": "builtin",
        "input": false,
        "output": false,
        "tool_output": true,
        "builtin": {"action": "remove"},
        "unexpected": true
    }));
    unknown_field_config.policy = ConfigPolicy {
        unknown_field: UnsupportedBehavior::Error,
        ..ConfigPolicy::default()
    };
    let unknown_field_report = test_validate_static_plugin_config(&unknown_field_config);
    assert!(unknown_field_report.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "pii_redaction.unknown_field"
            && diagnostic.field.as_deref() == Some("unexpected")
            && diagnostic.level == DiagnosticLevel::Error
    }));
}

fn reset_runtime() {
    nemo_relay_plugin_host::initialize_runtime();
    enable_operational_logs();
    let _ = test_close_plugin_host();
    crate::plugins::pii_redaction::component::clear_local_backend_provider().unwrap();
    let context = global_context();
    *context.write().unwrap() = NemoRelayContextState::new();
    register_pii_redaction_component().unwrap();
}

fn setup_isolated_thread() {
    let stack = create_scope_stack();
    set_thread_scope_stack(stack);
}

fn capture_events(name: &str) -> Arc<Mutex<Vec<Event>>> {
    let events = Arc::new(Mutex::new(Vec::new()));
    let sink = Arc::clone(&events);
    register_subscriber(
        name,
        Arc::new(move |event| sink.lock().unwrap().push(event.clone())),
    )
    .unwrap();
    events
}

fn captured_events_snapshot(events: &Arc<Mutex<Vec<Event>>>) -> Vec<Event> {
    crate::api::subscriber::flush_subscribers().unwrap();
    events.lock().unwrap().clone()
}

fn noop_openai_chat_exec_fn(response: Json) -> LlmExecutionNextFn {
    Arc::new(move |_req| {
        let response = response.clone();
        Box::pin(async move { Ok(response) })
    })
}

#[test]
fn builtin_registry_includes_pii_redaction_component() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    ensure_builtin_plugins_registered().unwrap();

    let plugin_kinds = list_plugin_kinds();
    assert!(
        plugin_kinds
            .iter()
            .any(|kind| kind == PII_REDACTION_PLUGIN_KIND)
    );
}

#[test]
fn builtin_backend_config_default_matches_documented_action_default() {
    let config = BuiltinBackendConfig::default();

    assert!(config.preset.is_none());
    assert_eq!(config.action, "remove");
    assert_eq!(config.custom_mark_payload_policy, "redact_all_leaves");
    assert!(config.metric_string_attribute_allowlist.is_empty());
    assert!(config.target_paths.is_empty());
    assert!(config.target_path_globs.is_empty());
    assert!(config.pattern.is_none());
    assert!(config.detector.is_none());
}

#[test]
fn builtin_backend_schema_exposes_the_hardened_custom_mark_default() {
    let schema = pii_redaction_config_schema();

    assert_eq!(
        schema["definitions"]["BuiltinBackendConfig"]["properties"]["custom_mark_payload_policy"]["default"],
        "redact_all_leaves"
    );
}

#[test]
fn builtin_backend_editor_exposes_metric_string_allowlist_as_json() {
    let schema =
        <BuiltinBackendConfig as nemo_relay_runtime::config_editor::EditorConfig>::editor_schema();
    let field = schema
        .field("metric_string_attribute_allowlist")
        .expect("metric string allowlist should be editable");
    assert_eq!(
        field.kind,
        nemo_relay_runtime::config_editor::EditorFieldKind::Json
    );
}

#[test]
fn component_spec_and_plugin_contract_preserve_the_public_configuration_shape() {
    let config = PiiRedactionConfig::default();
    let component = ComponentSpec::new(config.clone());
    assert!(component.enabled);
    assert_eq!(component.config.mode, "builtin");

    let registered: PluginComponentSpec = component.into();
    assert_eq!(registered.kind, PII_REDACTION_PLUGIN_KIND);
    assert!(registered.enabled);
    assert!(registered.config.get("mode").is_none());

    let plugin = PiiRedactionPlugin;
    assert_eq!(plugin.plugin_kind(), PII_REDACTION_PLUGIN_KIND);
    assert!(!plugin.allows_multiple_components());
    assert_eq!(
        plugin.validate(&Map::from_iter([("input".into(), json!("invalid"))]))[0].code,
        "pii_redaction.invalid_plugin_config"
    );
}

#[test]
fn trajectory_preset_validates_without_an_action_and_rejects_matcher_fields() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    let valid = test_validate_static_plugin_config(&plugin_config(json!({
        "codec": "openai_chat",
        "profiles": [{
            "mode": "builtin",
            "builtin": {
                "preset": "trajectory_context",
                "custom_mark_payload_policy": "redact_all_leaves"
            }
        }]
    })));
    assert!(!valid.has_errors(), "{:#?}", valid.diagnostics);

    let invalid = test_validate_static_plugin_config(&plugin_config(json!({
        "codec": "openai_chat",
        "profiles": [{
            "mode": "builtin",
            "builtin": {
                "preset": "trajectory_context",
                "action": "redact",
                "detector": "email",
                "target_path_globs": ["/messages/*/content"]
            }
        }]
    })));
    assert!(invalid.has_errors());
    assert!(
        invalid.diagnostics.iter().any(|diagnostic| {
            diagnostic.field.as_deref() == Some("profiles[0].builtin.action")
        })
    );
    assert!(
        invalid.diagnostics.iter().any(|diagnostic| {
            diagnostic.field.as_deref() == Some("profiles[0].builtin.detector")
        })
    );
    assert!(invalid.diagnostics.iter().any(|diagnostic| {
        diagnostic.field.as_deref() == Some("profiles[0].builtin.target_path_globs")
    }));

    let policy_without_preset = test_validate_static_plugin_config(&plugin_config(json!({
        "codec": "openai_chat",
        "profiles": [{
            "mode": "builtin",
            "builtin": {"custom_mark_payload_policy": "preserve"}
        }]
    })));
    assert!(policy_without_preset.diagnostics.iter().any(|diagnostic| {
        diagnostic.field.as_deref() == Some("profiles[0].builtin.custom_mark_payload_policy")
    }));
}

#[test]
fn trajectory_metric_string_allowlist_validation_is_fail_closed() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    ensure_builtin_plugins_registered().unwrap();

    let valid = test_validate_static_plugin_config(&plugin_config(json!({
        "codec": "openai_chat",
        "profiles": [{
            "mode": "builtin",
            "builtin": {
                "preset": "trajectory_context",
                "metric_string_attribute_allowlist": {
                    "query.source": ["main", "subagent"]
                }
            }
        }]
    })));
    assert!(!valid.has_errors(), "{:#?}", valid.diagnostics);

    let valid_legacy = test_validate_static_plugin_config(&plugin_config(json!({
        "codec": "openai_chat",
        "mode": "builtin",
        "builtin": {
            "preset": "trajectory_context",
            "metric_string_attribute_allowlist": {"query.source": ["main"]}
        }
    })));
    assert!(
        !valid_legacy.has_errors(),
        "{:#?}",
        valid_legacy.diagnostics
    );

    let without_preset = test_validate_static_plugin_config(&plugin_config(json!({
        "codec": "openai_chat",
        "profiles": [{
            "mode": "builtin",
            "builtin": {
                "metric_string_attribute_allowlist": {"query.source": ["main"]}
            }
        }]
    })));
    assert!(
        without_preset.diagnostics.iter().any(|diagnostic| {
            diagnostic.field.as_deref()
                == Some("profiles[0].builtin.metric_string_attribute_allowlist")
                && diagnostic.message.contains("requires builtin.preset")
        }),
        "{:#?}",
        without_preset.diagnostics
    );

    for (allowlist, expected_message) in [
        (json!({" ": ["main"]}), "keys must not be blank"),
        (
            json!({"query.source": []}),
            "must contain at least one value",
        ),
        (json!({"query.source": [" "]}), "must not be blank"),
        (
            json!({"query.source": ["main", "main"]}),
            "contains duplicate value",
        ),
    ] {
        let report = test_validate_static_plugin_config(&plugin_config(json!({
            "codec": "openai_chat",
            "profiles": [{
                "mode": "builtin",
                "builtin": {
                    "preset": "trajectory_context",
                    "metric_string_attribute_allowlist": allowlist
                }
            }]
        })));
        assert!(report.diagnostics.iter().any(|diagnostic| {
            diagnostic.field.as_deref()
                == Some("profiles[0].builtin.metric_string_attribute_allowlist")
                && diagnostic.message.contains(expected_message)
        }));
    }

    let runtime_error = crate::builtin::CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            metric_string_attribute_allowlist: BTreeMap::from([(
                "query.source".into(),
                vec!["main".into()],
            )]),
            ..BuiltinBackendConfig::default()
        },
        None,
    )
    .err()
    .expect("runtime construction must reject an allowlist without the trajectory preset");
    assert!(
        runtime_error
            .to_string()
            .contains("requires builtin.preset")
    );

    let runtime_error = crate::builtin::CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            preset: Some("trajectory_context".into()),
            metric_string_attribute_allowlist: BTreeMap::from([(
                "query.source".into(),
                vec!["main".into(), "main".into()],
            )]),
            ..BuiltinBackendConfig::default()
        },
        None,
    )
    .err()
    .expect("runtime construction must reject invalid allowlist entries");
    assert!(runtime_error.to_string().contains("duplicate value"));
}

fn trajectory_backend(codec: Option<&str>, policy: &str) -> crate::builtin::CompiledBuiltinBackend {
    crate::builtin::CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            preset: Some("trajectory_context".into()),
            custom_mark_payload_policy: policy.into(),
            ..BuiltinBackendConfig::default()
        },
        codec.map(str::to_string),
    )
    .unwrap()
}

fn trajectory_backend_with_metric_allowlist(
    allowlist: BTreeMap<String, Vec<String>>,
) -> crate::builtin::CompiledBuiltinBackend {
    crate::builtin::CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            preset: Some("trajectory_context".into()),
            metric_string_attribute_allowlist: allowlist,
            ..BuiltinBackendConfig::default()
        },
        None,
    )
    .unwrap()
}

fn trajectory_sanitizer() -> crate::trajectory::TrajectorySanitizer {
    crate::trajectory::TrajectorySanitizer::new(
        "[REDACTED]".into(),
        crate::trajectory::CustomMarkPayloadPolicy::RedactAllLeaves,
        BTreeMap::new(),
    )
}

#[test]
#[allow(clippy::cognitive_complexity)] // One sentinel-rich matrix covers every typed request shape.
fn trajectory_typed_request_matrix_preserves_only_approved_structure() {
    let request: AnnotatedLlmRequest = serde_json::from_value(json!({
        "messages": [
            {"role": "system", "content": "SECRET", "name": "SECRET"},
            {"role": "user", "content": [
                {"type": "text", "text": "SECRET", "future": "SECRET"},
                {"type": "image_url", "image_url": {"url": "SECRET", "detail": "high"}},
                {"type": "image", "image": {"data": "SECRET"}},
                {"type": "audio", "audio": {"data": "SECRET"}},
                {"type": "file", "file": {"data": "SECRET"}},
                {"type": "refusal", "refusal": "SECRET"},
                {"type": "tool_use", "id": "call-parts", "name": "search", "input": {"q": "SECRET"}},
                {"type": "tool_result", "tool_use_id": "call-parts", "content": {"text": "SECRET"}, "is_error": true},
                {"type": "provider_native", "provider": "openai", "kind": "output_text", "value": {"text": "SECRET"}}
            ]},
            {"role": "developer", "content": "SECRET"},
            {"role": "assistant", "content": "SECRET", "tool_calls": [{
                "id": "call-chat", "type": "function",
                "function": {"name": "terminal", "arguments": "SECRET"}
            }]},
            {"role": "tool", "tool_call_id": "call-chat", "content": "SECRET"},
            {"role": "function", "name": "legacy_tool", "content": "SECRET"},
            {"role": "tool_call", "id": "SECRET", "call_id": "call-responses", "name": "browser", "arguments": {"q": "SECRET"}, "future": "SECRET"},
            {"role": "tool_result", "id": "SECRET", "call_id": "call-responses", "output": {"text": "SECRET"}, "future": "SECRET"},
            {"role": "provider_native", "provider": "anthropic", "kind": "tool_result", "value": {"text": "SECRET"}}
        ],
        "instructions": "SECRET",
        "model": "gpt-5.6-sol",
        "params": {"temperature": 0.2, "max_tokens": 512, "top_p": 0.9, "stop": ["SECRET"]},
        "tools": [
            {"type": "function", "function": {"name": "search", "description": "SECRET", "parameters": {"type": "object"}, "strict": true}, "future": "SECRET"},
            {"type": "provider_native", "provider": "anthropic", "kind": "tool_use", "value": {"description": "SECRET"}}
        ],
        "tool_choice": {"type": "function", "function": {"name": "search"}},
        "store": true,
        "previous_response_id": "SECRET",
        "truncation": {"type": "SECRET"},
        "reasoning": {"summary": "SECRET"},
        "include": ["SECRET"],
        "user": "SECRET",
        "metadata": {"owner": "SECRET"},
        "service_tier": "SECRET",
        "parallel_tool_calls": true,
        "max_output_tokens": 256,
        "max_tool_calls": 4,
        "top_logprobs": 3,
        "stream": true,
        "api_specific": {
            "api": "openai_chat",
            "audio": {"voice": "SECRET"},
            "frequency_penalty": 0.4,
            "logprobs": true,
            "modalities": ["text", "SECRET"],
            "n": 2,
            "presence_penalty": 0.5,
            "prompt_cache_key": "SECRET",
            "seed": 7
        },
        "future": {"secret": "SECRET"}
    }))
    .unwrap();

    let sanitized = trajectory_sanitizer()
        .sanitize_annotated_request(request)
        .unwrap();
    let value = serde_json::to_value(&sanitized).unwrap();
    let serialized = serde_json::to_string(&value).unwrap();

    assert!(!serialized.contains("SECRET"), "{serialized}");
    assert_eq!(value["model"], "gpt-5.6-sol");
    assert_eq!(value["params"]["temperature"], 0.2);
    assert_eq!(value["params"]["max_tokens"], 512);
    assert_eq!(value["params"]["top_p"], 0.9);
    assert_eq!(value["params"]["stop"], json!(["[REDACTED]"]));
    assert_eq!(value["messages"][0]["role"], "system");
    assert_eq!(value["messages"][0]["content"], "[REDACTED]");
    assert_eq!(value["messages"][1]["content"][1]["type"], "image_url");
    assert_eq!(
        value["messages"][1]["content"][1]["image_url"]["url"],
        "[REDACTED]"
    );
    assert_eq!(value["messages"][1]["content"][6]["name"], "search");
    assert_eq!(value["messages"][1]["content"][6]["input"], json!({}));
    assert_eq!(value["messages"][1]["content"][6]["id"], "call-parts");
    assert_eq!(
        value["messages"][1]["content"][7]["tool_use_id"],
        "call-parts"
    );
    assert_eq!(value["messages"][3]["tool_calls"][0]["id"], "call-chat");
    assert_eq!(value["messages"][4]["tool_call_id"], "call-chat");
    assert_eq!(value["messages"][6]["call_id"], "call-responses");
    assert_eq!(value["messages"][7]["call_id"], "call-responses");
    assert_eq!(value["messages"][6]["id"], "[REDACTED]");
    assert_eq!(value["messages"][7]["id"], "[REDACTED]");
    assert_eq!(
        trajectory_sanitizer()
            .sanitize_annotated_request(sanitized)
            .unwrap(),
        serde_json::from_value(value.clone()).unwrap()
    );
    assert_eq!(value["messages"][6]["name"], "browser");
    assert_eq!(value["messages"][6]["arguments"], json!({}));
    assert_eq!(value["messages"][8]["value"], json!({}));
    assert_eq!(value["tools"][0]["function"]["name"], "search");
    assert_eq!(value["tools"][0]["function"]["parameters"], json!({}));
    assert_eq!(value["previous_response_id"], "[REDACTED]");
    assert_eq!(value["truncation"], json!({}));
    assert_eq!(value["reasoning"], json!({}));
    assert_eq!(value["include"], json!({}));
    assert_eq!(value["metadata"], json!({}));
    assert!(value.get("service_tier").is_none());
    assert_eq!(value["parallel_tool_calls"], true);
    assert_eq!(value["max_output_tokens"], 256);
    assert_eq!(value["max_tool_calls"], 4);
    assert_eq!(value["top_logprobs"], 3);
    assert_eq!(value["stream"], true);
    assert_eq!(value["api_specific"]["frequency_penalty"], 0.4);
    assert_eq!(value["api_specific"]["n"], 2);
    assert_eq!(value["api_specific"]["seed"], 7);
    assert_eq!(value["api_specific"]["audio"], json!({}));
    assert!(value.get("future").is_none());
}

#[test]
fn trajectory_typed_api_specific_variants_fail_closed() {
    let request_cases = [
        json!({
            "api": "anthropic_messages", "cache_control": {"secret": "SECRET"},
            "container": "SECRET", "top_k": 17, "user_profile_id": "SECRET"
        }),
        json!({
            "api": "openai_responses", "background": true,
            "conversation": {"id": "SECRET"}, "prompt_cache_key": "SECRET", "text": {"secret": "SECRET"}
        }),
        json!({
            "api": "oci_genai", "compartment_id": "SECRET",
            "serving_mode": {"endpointId": "SECRET"}, "api_format": "GENERIC"
        }),
        json!({"api": "custom", "api_name": "SECRET", "data": {"secret": "SECRET"}}),
    ];
    for api_specific in request_cases {
        let request: AnnotatedLlmRequest = serde_json::from_value(json!({
            "api_specific": api_specific
        }))
        .unwrap();
        let sanitized = trajectory_sanitizer()
            .sanitize_annotated_request(request)
            .unwrap();
        let value = serde_json::to_value(&sanitized).unwrap();
        let serialized = serde_json::to_string(&sanitized).unwrap();
        assert!(!serialized.contains("SECRET"), "{serialized}");
        match value["api_specific"]["api"].as_str() {
            Some("anthropic_messages") => assert_eq!(value["api_specific"]["top_k"], 17),
            Some("openai_responses") => assert_eq!(value["api_specific"]["background"], true),
            Some("oci_genai") => assert_eq!(value["api_specific"]["api_format"], "GENERIC"),
            Some("custom") => {}
            other => panic!("unexpected API-specific request variant: {other:?}"),
        }
    }

    let response_cases = [
        json!({"api": "openai_chat", "logprobs": {"token": "SECRET"}, "system_fingerprint": "SECRET", "service_tier": "SECRET"}),
        json!({"api": "openai_responses", "output_items": [{"text": "SECRET"}], "status": "completed", "previous_response_id": "SECRET", "store": true}),
        json!({"api": "anthropic_messages", "object_type": "message", "role": "assistant", "stop_reason": "end_turn", "stop_sequence": "SECRET", "content_blocks": [{"text": "SECRET"}]}),
        json!({"api": "oci_genai", "api_format": "GENERIC", "model_version": "oci-model-v1"}),
        json!({"api": "gemini_generate_content", "thoughts_tokens": 9, "tool_use_prompt_tokens": 4, "safety_ratings": {"secret": "SECRET"}, "future": "SECRET"}),
        json!({"api": "custom", "api_name": "SECRET", "data": {"secret": "SECRET"}}),
    ];
    for api_specific in response_cases {
        let response: nemo_relay_types::codec::response::AnnotatedLlmResponse =
            serde_json::from_value(json!({
                "finish_reason": {"unknown": "SECRET"},
                "api_specific": api_specific
            }))
            .unwrap();
        let sanitized = trajectory_sanitizer()
            .sanitize_annotated_response(response)
            .unwrap();
        let serialized = serde_json::to_string(&sanitized).unwrap();
        assert!(!serialized.contains("SECRET"), "{serialized}");
        let value = serde_json::to_value(&sanitized).unwrap();
        assert!(value["finish_reason"].is_null());
        match value["api_specific"]["api"].as_str() {
            Some("openai_chat") => {
                assert_eq!(value["api_specific"]["system_fingerprint"], "[REDACTED]");
            }
            Some("openai_responses") => assert_eq!(value["api_specific"]["status"], "completed"),
            Some("anthropic_messages") => {
                assert_eq!(value["api_specific"]["stop_reason"], "end_turn");
            }
            Some("oci_genai") => assert_eq!(value["api_specific"]["model_version"], "oci-model-v1"),
            Some("gemini_generate_content") => {
                assert_eq!(value["api_specific"]["thoughts_tokens"], 9);
                assert_eq!(value["api_specific"]["tool_use_prompt_tokens"], 4);
            }
            Some("custom") => assert_eq!(value["api_specific"]["data"], json!({})),
            other => panic!("unexpected API-specific response variant: {other:?}"),
        }
    }
}

#[test]
fn trajectory_preserves_anthropic_context_window_stop_reason() {
    let response: nemo_relay_types::codec::response::AnnotatedLlmResponse =
        serde_json::from_value(json!({
            "finish_reason": "length",
            "api_specific": {
                "api": "anthropic_messages",
                "object_type": "message",
                "role": "assistant",
                "stop_reason": "model_context_window_exceeded",
                "content_blocks": []
            }
        }))
        .unwrap();
    let sanitized = trajectory_sanitizer()
        .sanitize_annotated_response(response)
        .unwrap();
    let value = serde_json::to_value(&sanitized).unwrap();
    assert_eq!(value["finish_reason"], "length");
    assert_eq!(
        value["api_specific"]["stop_reason"],
        "model_context_window_exceeded"
    );
}

#[tokio::test]
async fn trajectory_event_profile_preserves_provider_and_marks_identifiers() {
    let request: AnnotatedLlmRequest = serde_json::from_value(json!({
        "model": "gpt-5.6-sol",
        "messages": [{"role": "user", "content": "SECRET"}],
        "api_specific": {"api": "openai_responses", "conversation": {"id": "SECRET"}}
    }))
    .unwrap();
    let event = Event::Scope(ScopeEvent::new(
        BaseEvent::builder()
            .name("openai.responses")
            .metadata(json!({"provider": "metadata-provider", "secret": "SECRET"}))
            .build(),
        ScopeCategory::Start,
        Vec::new(),
        EventCategory::llm(),
        Some(
            CategoryProfile::builder()
                .model_name("gpt-5.6-sol")
                .tool_call_id("call-profile")
                .subtype("SECRET")
                .tool_result_annotation(json!({"secret": "SECRET"}))
                .extra(BTreeMap::from([
                    ("gen_ai.provider.name".into(), json!("free-form-provider")),
                    ("secret".into(), json!("SECRET")),
                ]))
                .annotated_request(Arc::new(request))
                .build(),
        ),
    ));
    let sanitized =
        crate::builtin::event_sanitize_callback(trajectory_backend(None, "redact_all_leaves"))(
            Arc::new(event.clone()),
            EventSanitizeFields {
                data: Some(json!({"secret": "SECRET"})),
                category_profile: event.category_profile().cloned(),
                metadata: event.metadata().cloned(),
            },
        )
        .await
        .unwrap();

    assert_eq!(sanitized.data, Some(json!({})));
    assert_eq!(sanitized.metadata, Some(json!({})));
    let profile = sanitized.category_profile.unwrap();
    assert_eq!(profile.model_name.as_deref(), Some("gpt-5.6-sol"));
    assert_eq!(profile.tool_call_id.as_deref(), Some("call-profile"));
    assert_eq!(profile.subtype.as_deref(), Some("[REDACTED]"));
    assert_eq!(profile.tool_result_annotation, Some(json!({})));
    assert_eq!(
        profile.extra,
        BTreeMap::from([("gen_ai.provider.name".into(), json!("free-form-provider"))])
    );
    assert_eq!(
        profile
            .annotated_request
            .as_deref()
            .unwrap()
            .last_user_message(),
        Some("[REDACTED]".into())
    );
}

#[tokio::test]
async fn trajectory_provider_does_not_promote_generic_metadata_or_data() {
    let request: AnnotatedLlmRequest = serde_json::from_value(json!({
        "model": "gpt-5.6-sol",
        "messages": [{"role": "user", "content": "SECRET request"}],
        "api_specific": {"api": "openai_responses"}
    }))
    .unwrap();
    let request_data = json!({
        "headers": {},
        "content": {
            "model": "gpt-5.6-sol",
            "input": "SECRET request"
        }
    });

    for (metadata, data) in [
        (
            json!({"provider": "SECRET metadata provider"}),
            request_data.clone(),
        ),
        (
            json!({}),
            json!({
                "headers": {},
                "content": {
                    "model": "gpt-5.6-sol",
                    "input": "SECRET request"
                },
                "provider": "SECRET data provider"
            }),
        ),
    ] {
        let event = Event::Scope(ScopeEvent::new(
            BaseEvent::builder()
                .name("llm")
                .data(data.clone())
                .metadata(metadata.clone())
                .build(),
            ScopeCategory::Start,
            Vec::new(),
            EventCategory::llm(),
            Some(
                CategoryProfile::builder()
                    .annotated_request(Arc::new(request.clone()))
                    .build(),
            ),
        ));
        let sanitized =
            crate::builtin::event_sanitize_callback(trajectory_backend(None, "redact_all_leaves"))(
                Arc::new(event.clone()),
                EventSanitizeFields {
                    data: Some(data),
                    category_profile: event.category_profile().cloned(),
                    metadata: Some(metadata),
                },
            )
            .await
            .unwrap();

        assert_eq!(sanitized.metadata, Some(json!({})));
        assert_eq!(
            sanitized.category_profile.unwrap().extra,
            BTreeMap::from([("gen_ai.provider.name".into(), json!("openai"))])
        );
        assert!(
            !serde_json::to_string(&sanitized.data)
                .unwrap()
                .contains("SECRET")
        );
    }
}

fn no_codec_context() -> LlmSanitizeResponseContext {
    LlmSanitizeResponseContext::default()
}

fn no_codec_request_context() -> LlmSanitizeRequestContext {
    LlmSanitizeRequestContext::default()
}

struct IdentifiedRequestCodec<C> {
    redaction_enabled: bool,
    identity: LlmCodecIdentity,
    inner: C,
}

impl<C: LlmCodec> LlmCodec for IdentifiedRequestCodec<C> {
    fn redaction(&self) -> Option<&dyn nemo_relay_types::codec::redaction::LlmRequestRedaction> {
        self.redaction_enabled
            .then(|| LlmCodec::redaction(&self.inner))
            .flatten()
    }

    fn codec_identity(&self) -> LlmCodecIdentity {
        self.identity.clone()
    }

    fn decode(&self, request: &LlmRequest) -> nemo_relay_types::error::Result<AnnotatedLlmRequest> {
        self.inner.decode(request)
    }

    fn encode(
        &self,
        annotated: &AnnotatedLlmRequest,
        original: &LlmRequest,
    ) -> nemo_relay_types::error::Result<LlmRequest> {
        self.inner.encode(annotated, original)
    }
}

impl<C: LlmResponseCodec> LlmResponseCodec for IdentifiedRequestCodec<C> {
    fn redaction(&self) -> Option<&dyn nemo_relay_types::codec::redaction::LlmResponseRedaction> {
        self.redaction_enabled
            .then(|| LlmResponseCodec::redaction(&self.inner))
            .flatten()
    }

    fn codec_identity(&self) -> LlmCodecIdentity {
        self.identity.clone()
    }

    fn decode_response(
        &self,
        response: &Json,
    ) -> nemo_relay_types::error::Result<nemo_relay_types::codec::response::AnnotatedLlmResponse>
    {
        self.inner.decode_response(response)
    }
}

struct WrappedResponsesCodec;

impl LlmCodec for WrappedResponsesCodec {
    fn redaction(&self) -> Option<&dyn nemo_relay_types::codec::redaction::LlmRequestRedaction> {
        LlmCodec::redaction(&OpenAIResponsesCodec)
    }

    fn codec_identity(&self) -> LlmCodecIdentity {
        LlmCodecIdentity::BuiltIn(BuiltinLlmCodec::OpenAiResponses)
    }

    fn decode(&self, request: &LlmRequest) -> nemo_relay_types::error::Result<AnnotatedLlmRequest> {
        let Some(payload) = request.content.get("payload") else {
            return OpenAIResponsesCodec.decode(request);
        };
        OpenAIResponsesCodec.decode(&LlmRequest {
            headers: request.headers.clone(),
            content: payload.clone(),
        })
    }

    fn encode(
        &self,
        annotated: &AnnotatedLlmRequest,
        original: &LlmRequest,
    ) -> nemo_relay_types::error::Result<LlmRequest> {
        let Some(payload) = original.content.get("payload") else {
            return OpenAIResponsesCodec.encode(annotated, original);
        };
        let encoded = OpenAIResponsesCodec.encode(
            annotated,
            &LlmRequest {
                headers: original.headers.clone(),
                content: payload.clone(),
            },
        )?;
        let mut wrapped = original.clone();
        wrapped.headers = encoded.headers;
        wrapped.content = json!({"payload": encoded.content});
        Ok(wrapped)
    }
}

impl LlmResponseCodec for WrappedResponsesCodec {
    fn redaction(&self) -> Option<&dyn nemo_relay_types::codec::redaction::LlmResponseRedaction> {
        LlmResponseCodec::redaction(&OpenAIResponsesCodec)
    }

    fn codec_identity(&self) -> LlmCodecIdentity {
        LlmCodecIdentity::BuiltIn(BuiltinLlmCodec::OpenAiResponses)
    }

    fn decode_response(
        &self,
        response: &Json,
    ) -> nemo_relay_types::error::Result<nemo_relay_types::codec::response::AnnotatedLlmResponse>
    {
        OpenAIResponsesCodec.decode_response(response.get("payload").unwrap_or(response))
    }
}

#[tokio::test]
async fn trajectory_managed_llm_events_fail_closed_for_runtime_and_opaque_codecs() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    for (case, identity) in [
        (
            "runtime",
            LlmCodecIdentity::Runtime("com.example.responses.v1".to_owned()),
        ),
        ("opaque", LlmCodecIdentity::Opaque),
    ] {
        test_initialize_plugin_host_exact(plugin_config(json!({
            "codec": "openai_responses",
            "mode": "builtin",
            "builtin": {"preset": "trajectory_context"}
        })))
        .await
        .unwrap();
        let subscriber_name = format!("pii-trajectory-{case}-codec");
        let events = capture_events(&subscriber_name);
        let request = LlmRequest {
            headers: serde_json::Map::new(),
            content: json!({
                "model": "gpt-4.1-mini",
                "input": [{
                    "role": "user",
                    "content": [{"type": "input_text", "text": "SECRET request"}]
                }]
            }),
        };
        let response = json!({
            "id": "SECRET-response-id",
            "model": "gpt-4.1-mini",
            "status": "completed",
            "output": [{
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "SECRET response"}]
            }]
        });

        let result = llm_call_execute(
            LlmCallExecuteParams::builder()
                .name("openai.responses")
                .request(request)
                .func(noop_openai_chat_exec_fn(response.clone()))
                .codec(Arc::new(IdentifiedRequestCodec {
                    redaction_enabled: false,
                    identity: identity.clone(),
                    inner: OpenAIResponsesCodec,
                }))
                .response_codec(Arc::new(IdentifiedRequestCodec {
                    redaction_enabled: false,
                    identity,
                    inner: OpenAIResponsesCodec,
                }))
                .build(),
        )
        .await
        .unwrap();

        assert_eq!(result, response);
        let captured = captured_events_snapshot(&events);
        assert_eq!(captured.len(), 2);
        assert_eq!(captured[0].input(), Some(&json!({})));
        assert_eq!(captured[1].output(), Some(&json!({})));
        assert!(captured[0].annotated_request().is_none());
        assert!(captured[1].annotated_response().is_none());
        assert!(!serde_json::to_string(&captured).unwrap().contains("SECRET"));

        deregister_subscriber(&subscriber_name).unwrap();
        test_close_plugin_host().unwrap();
    }
}

#[tokio::test]
async fn trajectory_managed_llm_events_trust_the_active_builtin_codec_over_raw_shape_detection() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "codec": "openai_responses",
        "mode": "builtin",
        "builtin": {"preset": "trajectory_context"}
    })))
    .await
    .unwrap();
    let events = capture_events("pii-trajectory-active-codec-surface");
    let request = LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({
            "payload": {
                "model": "gpt-4.1-mini",
                "input": "SECRET request"
            }
        }),
    };
    let response = json!({
        "payload": {
            "id": "SECRET-response-id",
            "model": "gpt-4.1-mini",
            "status": "completed",
            "output": [{
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "SECRET response"}]
            }]
        }
    });
    assert!(nemo_relay_codecs::resolve::detect_request_surface(&request.content).is_none());
    assert!(nemo_relay_codecs::resolve::detect_response_surface(&response).is_none());

    let result = llm_call_execute(
        LlmCallExecuteParams::builder()
            .name("openai.responses")
            .request(request)
            .func(noop_openai_chat_exec_fn(response.clone()))
            .codec(Arc::new(WrappedResponsesCodec))
            .response_codec(Arc::new(WrappedResponsesCodec))
            .build(),
    )
    .await
    .unwrap();

    assert_eq!(result, response);
    let captured = captured_events_snapshot(&events);
    assert_eq!(captured.len(), 2);
    assert_eq!(
        captured[0].input().unwrap()["content"]["input"][0]["content"],
        "[REDACTED]"
    );
    assert_eq!(
        captured[1].output().unwrap()["output"][0]["content"][0]["text"],
        "[REDACTED]"
    );
    assert!(captured[0].annotated_request().is_some());
    assert!(captured[1].annotated_response().is_some());
    assert!(!serde_json::to_string(&captured).unwrap().contains("SECRET"));

    deregister_subscriber("pii-trajectory-active-codec-surface").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn trajectory_llm_end_event_keeps_anthropic_context_window_stop_reason() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "codec": "anthropic_messages",
        "mode": "builtin",
        "builtin": {"preset": "trajectory_context"}
    })))
    .await
    .unwrap();
    let events = capture_events("pii-trajectory-anthropic-context-window");
    let response = json!({
        "id": "msg_context_window",
        "type": "message",
        "role": "assistant",
        "model": "claude-sonnet-4-5",
        "content": [{"type": "text", "text": "SECRET partial answer"}],
        "stop_reason": "model_context_window_exceeded",
        "stop_sequence": null,
        "usage": {"input_tokens": 12, "output_tokens": 4}
    });

    let result = llm_call_execute(
        LlmCallExecuteParams::builder()
            .name("anthropic")
            .request(LlmRequest {
                headers: serde_json::Map::new(),
                content: json!({
                    "model": "claude-sonnet-4-5",
                    "max_tokens": 64,
                    "messages": [{"role": "user", "content": "hello"}]
                }),
            })
            .func(noop_openai_chat_exec_fn(response.clone()))
            .codec(Arc::new(
                nemo_relay_codecs::anthropic::AnthropicMessagesCodec,
            ))
            .response_codec(Arc::new(
                nemo_relay_codecs::anthropic::AnthropicMessagesCodec,
            ))
            .build(),
    )
    .await
    .unwrap();

    assert_eq!(result, response);
    let captured = captured_events_snapshot(&events);
    assert_eq!(captured.len(), 2);
    assert_eq!(
        captured[1].output().unwrap()["stop_reason"],
        "model_context_window_exceeded"
    );
    let annotated =
        serde_json::to_value(captured[1].annotated_response().unwrap().as_ref()).unwrap();
    assert_eq!(annotated["finish_reason"], "length");
    assert_eq!(
        annotated["api_specific"]["stop_reason"],
        "model_context_window_exceeded"
    );
    assert!(!serde_json::to_string(&captured).unwrap().contains("SECRET"));

    deregister_subscriber("pii-trajectory-anthropic-context-window").unwrap();
    test_close_plugin_host().unwrap();
}

fn chat_tool_argument_request(arguments: &[&str]) -> LlmRequest {
    let calls: Vec<_> = arguments
        .iter()
        .enumerate()
        .map(|(index, arguments)| {
            json!({
                "id": format!("call_{index}"),
                "type": "function",
                "function": {"name": "lookup", "arguments": arguments}
            })
        })
        .collect();
    LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({
            "model": "test-model",
            "messages": [{
                "role": "assistant", "content": "SECRET prompt", "tool_calls": calls
            }]
        }),
    }
}

fn chat_tool_argument_sanitizer(globs: &[&str]) -> crate::api::runtime::LlmSanitizeRequestFn {
    let backend = crate::builtin::CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "redact".into(),
            pattern: Some("SECRET".into()),
            target_path_globs: globs.iter().map(|path| (*path).to_owned()).collect(),
            ..BuiltinBackendConfig::default()
        },
        None,
    )
    .unwrap();
    crate::builtin::llm_sanitize_request_callback(backend)
}

#[tokio::test]
async fn chat_tool_argument_redaction_masks_nested_fields_in_multiple_calls() {
    let first = json!({
        "customer": {"ids": {"ssn": "SECRET"}},
        "billing": [{"api_key": "SECRET"}, {"api_key": "PUBLIC"}],
        "keep": {"counter": 3}
    })
    .to_string();
    let second = json!({
        "customer": {"ids": {"ssn": "SECRET"}},
        "billing": [{"api_key": "SECRET"}, {"api_key": "PUBLIC"}],
        "keep": {"counter": 4}
    })
    .to_string();
    let request = chat_tool_argument_request(&[&first, &second]);
    let sanitize = chat_tool_argument_sanitizer(&[
        "/messages/*/tool_calls/*/function/arguments/customer/ids/ssn",
        "/messages/*/tool_calls/*/function/arguments/billing/*/api_key",
    ]);

    let sanitized = sanitize(
        request.clone(),
        LlmSanitizeRequestContext::for_request_codec(Some(Arc::new(OpenAIChatCodec))),
    )
    .await
    .unwrap()
    .expect("valid structured arguments must retain the request payload");

    let calls = sanitized.content["messages"][0]["tool_calls"]
        .as_array()
        .unwrap();
    assert_eq!(calls.len(), 2);
    for (index, call) in calls.iter().enumerate() {
        let arguments = call["function"]["arguments"].as_str().unwrap();
        assert_eq!(
            serde_json::from_str::<Json>(arguments).unwrap(),
            json!({
                "customer": {"ids": {"ssn": "[REDACTED]"}},
                "billing": [{"api_key": "[REDACTED]"}, {"api_key": "PUBLIC"}],
                "keep": {"counter": index + 3}
            })
        );
        assert_eq!(call["id"], format!("call_{index}"));
        assert_eq!(call["function"]["name"], "lookup");
    }
    assert_eq!(sanitized.content["messages"][0]["content"], "SECRET prompt");
    assert_eq!(
        request.content["messages"][0]["tool_calls"][0]["function"]["arguments"],
        first
    );
    assert_eq!(
        request.content["messages"][0]["tool_calls"][1]["function"]["arguments"],
        second
    );
}

#[tokio::test]
async fn chat_tool_argument_redaction_omits_duplicate_object_keys() {
    let sanitize = chat_tool_argument_sanitizer(&["/**/secret"]);
    for arguments in [
        r#"{"secret":"SECRET","secret":"PUBLIC"}"#,
        r#"{"secret":"PUBLIC","secret":"SECRET"}"#,
        r#"{"secret":"PUBLIC","secret":"PUBLIC"}"#,
        r#"{"secret":"SECRET","secr\u0065t":"PUBLIC"}"#,
        r#"{"nested":{"secret":"SECRET","secret":"PUBLIC"}}"#,
        r#"{"items":[{"secret":"SECRET","secret":"PUBLIC"}]}"#,
        r#"{"nested":{"secret":"SECRET"},"nested":{"secret":"PUBLIC"}}"#,
        r#"{"secret":"PUBLIC","other":{"value":1,"value":2}}"#,
    ] {
        let sanitized = sanitize(
            chat_tool_argument_request(&[arguments]),
            LlmSanitizeRequestContext::for_request_codec(Some(Arc::new(OpenAIChatCodec))),
        )
        .await
        .unwrap();
        assert!(
            sanitized.is_none(),
            "selected arguments with duplicate object keys must omit telemetry: {arguments}"
        );
    }
}

#[tokio::test]
async fn chat_tool_argument_redaction_omits_malformed_telemetry_but_runs_provider() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();
    test_initialize_plugin_host_exact(plugin_config(json!({
        "input": true, "output": false, "tool_input": false, "tool_output": false,
        "builtin": {
            "action": "redact", "pattern": "SECRET",
            "target_path_globs": ["/messages/*/tool_calls/*/function/arguments/secret"]
        }
    })))
    .await
    .unwrap();
    let subscriber = "chat-tool-argument-malformed";
    let events = capture_events(subscriber);
    let mut request = chat_tool_argument_request(&["{ malformed SECRET"]);
    request
        .headers
        .insert("x-redaction-test".into(), json!("preserved"));
    let received = Arc::new(Mutex::new(Vec::new()));
    let provider_received = Arc::clone(&received);
    let provider: LlmExecutionNextFn = Arc::new(move |request| {
        provider_received.lock().unwrap().push(request);
        Box::pin(async { Ok(json!("provider-ok")) })
    });

    let result = llm_call_execute(
        LlmCallExecuteParams::builder()
            .name("chat-tool-argument-malformed")
            .request(request.clone())
            .func(provider)
            .codec(Arc::new(OpenAIChatCodec))
            .build(),
    )
    .await;
    let captured = captured_events_snapshot(&events);
    // Restore process-wide registrations before assertions can panic.
    deregister_subscriber(subscriber).unwrap();
    test_close_plugin_host().unwrap();

    assert_eq!(result.unwrap(), json!("provider-ok"));
    let received = received.lock().unwrap();
    assert_eq!(
        received.len(),
        1,
        "sanitization must not skip or duplicate the provider"
    );
    assert_eq!(received[0].content, request.content);
    // Relay may add tracing headers; the application's own header must survive.
    assert_eq!(
        received[0].headers.get("x-redaction-test"),
        Some(&json!("preserved"))
    );
    assert_eq!(captured.len(), 2);
    let start = captured
        .iter()
        .find(|event| event.scope_category() == Some(ScopeCategory::Start))
        .unwrap();
    assert!(
        start.input().is_none(),
        "unsafe request payload must be omitted"
    );
    assert!(start.annotated_request().is_none());
    assert!(!serde_json::to_string(&captured).unwrap().contains("SECRET"));
}

#[tokio::test]
async fn chat_tool_argument_redaction_preserves_unaffected_and_string_level_values() {
    let prefix = "/messages/*/tool_calls/*/function/arguments";
    for (selector, arguments, expected_arguments, expected_content) in [
        (
            format!("{prefix}/secret"),
            r#" { "secret": "PUBLIC", "keep": "\u0041" } "#,
            r#" { "secret": "PUBLIC", "keep": "\u0041" } "#,
            "SECRET prompt",
        ),
        (
            format!("{prefix}/secret"),
            r#" { "secret": "PUBLIC", "values": [null, true, false, -2, 3, 1.5, "text", {}, []], "left": {"same": 1}, "right": {"same": 2} } "#,
            r#" { "secret": "PUBLIC", "values": [null, true, false, -2, 3, 1.5, "text", {}, []], "left": {"same": 1}, "right": {"same": 2} } "#,
            "SECRET prompt",
        ),
        (
            "/messages/*/content".to_owned(),
            r#"{"secret":"SECRET","secret":"PUBLIC"}"#,
            r#"{"secret":"SECRET","secret":"PUBLIC"}"#,
            "[REDACTED] prompt",
        ),
        (
            prefix.to_owned(),
            r#"{"secret":"SECRET","secret":"PUBLIC"}"#,
            r#"{"secret":"[REDACTED]","secret":"PUBLIC"}"#,
            "SECRET prompt",
        ),
        (
            "/messages/*/content".to_owned(),
            "{ malformed SECRET",
            "{ malformed SECRET",
            "[REDACTED] prompt",
        ),
        (
            prefix.to_owned(),
            "{ malformed SECRET",
            "{ malformed [REDACTED]",
            "SECRET prompt",
        ),
    ] {
        let sanitize = chat_tool_argument_sanitizer(&[&selector]);
        let sanitized = sanitize(
            chat_tool_argument_request(&[arguments]),
            LlmSanitizeRequestContext::for_request_codec(Some(Arc::new(OpenAIChatCodec))),
        )
        .await
        .unwrap()
        .expect("unaffected or directly selected argument strings must remain usable");
        assert_eq!(
            sanitized.content["messages"][0]["tool_calls"][0]["function"]["arguments"],
            expected_arguments
        );
        assert_eq!(
            sanitized.content["messages"][0]["content"],
            expected_content
        );
    }
}

#[tokio::test]
async fn chat_tool_argument_redaction_omits_payload_when_codec_editing_fails() {
    struct RejectingChatEdit {
        calls: Arc<std::sync::atomic::AtomicUsize>,
    }
    impl LlmCodec for RejectingChatEdit {
        fn redaction(
            &self,
        ) -> Option<&dyn nemo_relay_types::codec::redaction::LlmRequestRedaction> {
            Some(self)
        }
        fn codec_identity(&self) -> LlmCodecIdentity {
            LlmCodecIdentity::BuiltIn(BuiltinLlmCodec::OpenAiChat)
        }
        fn decode(
            &self,
            request: &LlmRequest,
        ) -> nemo_relay_types::error::Result<AnnotatedLlmRequest> {
            OpenAIChatCodec.decode(request)
        }
        fn encode(
            &self,
            annotated: &AnnotatedLlmRequest,
            original: &LlmRequest,
        ) -> nemo_relay_types::error::Result<LlmRequest> {
            OpenAIChatCodec.encode(annotated, original)
        }
    }
    impl nemo_relay_types::codec::redaction::LlmRequestRedaction for RejectingChatEdit {
        fn edit_request(
            &self,
            _: &LlmRequest,
            _: nemo_relay_types::codec::redaction::NormalizedEdits<'_>,
        ) -> nemo_relay_types::error::Result<Option<LlmRequest>> {
            self.calls.fetch_add(1, Ordering::SeqCst);
            Err(nemo_relay_types::error::FlowError::InvalidArgument(
                "injected codec editing failure".into(),
            ))
        }
    }
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let codec = Arc::new(RejectingChatEdit {
        calls: Arc::clone(&calls),
    });
    let sanitize =
        chat_tool_argument_sanitizer(&["/messages/*/tool_calls/*/function/arguments/secret"]);
    let sanitized = sanitize(
        chat_tool_argument_request(&[r#"{"secret":"SECRET"}"#]),
        LlmSanitizeRequestContext::for_request_codec(Some(codec)),
    )
    .await
    .unwrap();

    assert!(
        sanitized.is_none(),
        "failed codec editing must omit the payload rather than return the raw request"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[tokio::test]
async fn normalized_llm_paths_use_the_active_codec_and_fail_closed_for_unknown_codecs() {
    let backend = crate::builtin::CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "regex_replace".to_string(),
            pattern: Some("sk-[A-Za-z0-9_-]+".to_string()),
            replacement: Some("[REDACTED]".to_string()),
            target_paths: vec![
                "/messages/0/content/0/text".to_string(),
                "/message".to_string(),
            ],
            ..BuiltinBackendConfig::default()
        },
        Some("openai_chat".to_string()),
    )
    .unwrap();
    let sanitize_request = crate::builtin::llm_sanitize_request_callback(backend.clone());
    let sanitize_response = crate::builtin::llm_sanitize_response_callback(backend);
    let active_request = sanitize_request(
        LlmRequest {
            headers: serde_json::Map::new(),
            content: json!({
                "model": "gpt-4.1-mini",
                "input": [{"role": "user", "content": [{"type": "input_text", "text": "sk-request-secret"}]}]
            }),
        },
        LlmSanitizeRequestContext::for_request_codec(Some(Arc::new(OpenAIResponsesCodec))),
    )
    .await
    .expect("the active OpenAI Responses codec must override the legacy fallback")
    .expect("the active OpenAI Responses codec must retain the payload");
    assert_eq!(
        active_request.content["input"][0]["content"][0]["text"],
        json!("[REDACTED]")
    );

    for identity in [
        LlmCodecIdentity::Runtime("com.example.responses.v1".to_owned()),
        LlmCodecIdentity::Opaque,
    ] {
        let active_request = sanitize_request(
            LlmRequest {
                headers: serde_json::Map::new(),
                content: json!({
                    "model": "gpt-4.1-mini",
                    "input": [{
                        "role": "user",
                        "content": [{"type": "input_text", "text": "sk-request-secret"}]
                    }]
                }),
            },
            LlmSanitizeRequestContext::for_request_codec(Some(Arc::new(IdentifiedRequestCodec {
                redaction_enabled: true,
                identity,
                inner: OpenAIResponsesCodec,
            }))),
        )
        .await
        .expect("an active runtime or opaque request codec must remain usable")
        .expect("an active runtime or opaque request codec must retain the payload");
        assert_eq!(
            active_request.content["input"][0]["content"][0]["text"],
            json!("[REDACTED]")
        );
    }

    let responses_payload = json!({
        "id": "resp_123",
        "model": "gpt-4.1-mini",
        "status": "completed",
        "output": [{
            "type": "message",
            "content": [{"type": "output_text", "text": "sk-responses-secret"}]
        }]
    });

    let active_responses = sanitize_response(
        responses_payload.clone(),
        LlmSanitizeResponseContext::with_identity(LlmCodecIdentity::BuiltIn(
            BuiltinLlmCodec::OpenAiResponses,
        )),
    )
    .await
    .expect("the active OpenAI Responses codec must override the legacy fallback")
    .expect("the active OpenAI Responses codec must retain the payload");
    assert_eq!(
        active_responses["output"][0]["content"][0]["text"],
        json!("[REDACTED]")
    );

    assert!(
        sanitize_response(responses_payload.clone(), no_codec_context())
            .await
            .expect("sanitizer callback must succeed")
            .is_none(),
        "an incompatible configured fallback codec must omit a normalized payload"
    );

    assert!(
        sanitize_response(
            responses_payload,
            LlmSanitizeResponseContext::with_identity(LlmCodecIdentity::Opaque),
        )
        .await
        .expect("sanitizer callback must succeed")
        .is_none(),
        "a normalized-path policy must omit an unknown active provider payload"
    );

    assert!(
        sanitize_response(
            json!({
                "id": "resp_123",
                "output": [{"content": [{"type": "output_text", "text": "sk-runtime-secret"}]}]
            }),
            LlmSanitizeResponseContext::with_identity(LlmCodecIdentity::Runtime(
                "com.example.chat.v1".to_owned(),
            )),
        )
        .await
        .expect("sanitizer callback must succeed")
        .is_none(),
        "a normalized-path policy must omit a runtime codec until it has a compatible projection"
    );
}

#[tokio::test]
async fn openai_chat_request_content_glob_redacts_messages_with_extra_fields() {
    let backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "redact".to_owned(),
            detector: Some("email".to_owned()),
            target_path_globs: vec!["/messages/*/content".to_owned()],
            ..BuiltinBackendConfig::default()
        },
        None,
    )
    .unwrap();
    let sanitize_request = crate::builtin::llm_sanitize_request_callback(backend);
    let sanitized = sanitize_request(
        LlmRequest {
            headers: Default::default(),
            content: json!({
                "model": "gpt-4.1-mini",
                "messages": [
                    {"role": "user", "content": "Email plain@example.com"},
                    {"role": "user", "content": "Email extra@example.com", "meta": {"x": 1}}
                ]
            }),
        },
        LlmSanitizeRequestContext::for_request_codec(Some(Arc::new(OpenAIChatCodec))),
    )
    .await
    .unwrap()
    .expect("the sanitizer should retain both messages");

    assert_eq!(
        sanitized.content,
        json!({
            "model": "gpt-4.1-mini",
            "messages": [
                {"role": "user", "content": "Email [REDACTED]"},
                {"role": "user", "content": "Email [REDACTED]", "meta": {"x": 1}}
            ]
        })
    );
}

#[tokio::test]
async fn openai_chat_request_content_exact_path_only_edits_the_selected_message_once() {
    let request = LlmRequest {
        headers: Default::default(),
        content: json!({
            "messages": [
                {"role": "user", "content": "marker", "meta": {"x": 0}},
                {"role": "user", "content": "marker", "meta": {"x": 1}}
            ]
        }),
    };
    let expected = json!({
        "messages": [
            {"role": "user", "content": "marker", "meta": {"x": 0}},
            {"role": "user", "content": "marker-redacted", "meta": {"x": 1}}
        ]
    });
    for target_paths in [
        vec!["/messages/1/content".to_owned()],
        vec![
            "/messages/1/content".to_owned(),
            "/messages/1/value/content".to_owned(),
        ],
    ] {
        let backend = CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: "regex_replace".to_owned(),
                pattern: Some("marker".to_owned()),
                replacement: Some("marker-redacted".to_owned()),
                target_paths: target_paths.clone(),
                ..BuiltinBackendConfig::default()
            },
            None,
        )
        .unwrap();
        let sanitize_request = crate::builtin::llm_sanitize_request_callback(backend);
        let sanitized = sanitize_request(
            request.clone(),
            LlmSanitizeRequestContext::for_request_codec(Some(Arc::new(OpenAIChatCodec))),
        )
        .await
        .unwrap()
        .expect("the sanitizer should retain both messages");

        assert_eq!(sanitized.content, expected, "selectors: {target_paths:?}");
    }
}

#[tokio::test]
async fn normalized_llm_target_path_globs_sanitize_variable_message_and_response_paths() {
    let request_backend = crate::builtin::CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "regex_replace".to_string(),
            pattern: Some("sk-[A-Za-z0-9_-]+".to_string()),
            replacement: Some("[REDACTED]".to_string()),
            target_path_globs: vec!["/messages/*/content/*/text".to_string()],
            ..BuiltinBackendConfig::default()
        },
        Some("openai_responses".to_string()),
    )
    .unwrap();
    let sanitize_request = crate::builtin::llm_sanitize_request_callback(request_backend);
    let response_backend = crate::builtin::CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "regex_replace".to_string(),
            pattern: Some("sk-[A-Za-z0-9_-]+".to_string()),
            replacement: Some("[REDACTED]".to_string()),
            target_path_globs: vec!["/message".to_string()],
            ..BuiltinBackendConfig::default()
        },
        Some("openai_responses".to_string()),
    )
    .unwrap();
    let sanitize_response = crate::builtin::llm_sanitize_response_callback(response_backend);

    let request = sanitize_request(
        LlmRequest {
            headers: serde_json::Map::new(),
            content: json!({
                "model": "gpt-4.1-mini",
                "input": [
                    {"role": "user", "content": [{"type": "input_text", "text": "sk-first-secret"}]},
                    {"role": "user", "content": [{"type": "input_text", "text": "sk-second-secret"}]}
                ]
            }),
        },
        LlmSanitizeRequestContext::for_request_codec(Some(Arc::new(OpenAIResponsesCodec))),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(
        request.content["input"][0]["content"][0]["text"],
        json!("[REDACTED]")
    );
    assert_eq!(
        request.content["input"][1]["content"][0]["text"],
        json!("[REDACTED]")
    );

    let response = sanitize_response(
        json!({
            "id": "resp_123",
            "model": "gpt-4.1-mini",
            "status": "completed",
            "output": [{
                "type": "message",
                "content": [{"type": "output_text", "text": "sk-response-secret"}]
            }]
        }),
        LlmSanitizeResponseContext::with_identity(LlmCodecIdentity::BuiltIn(
            BuiltinLlmCodec::OpenAiResponses,
        )),
    )
    .await
    .unwrap()
    .unwrap();
    assert_eq!(
        response["output"][0]["content"][0]["text"],
        json!("[REDACTED]")
    );
}

#[tokio::test]
async fn normalized_llm_response_paths_use_the_active_oci_genai_codec_identity() {
    let backend = crate::builtin::CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "regex_replace".to_string(),
            pattern: Some("sk-[A-Za-z0-9_-]+".to_string()),
            replacement: Some("[REDACTED]".to_string()),
            target_paths: vec!["/message".to_string()],
            ..BuiltinBackendConfig::default()
        },
        None,
    )
    .unwrap();
    let sanitize_response = crate::builtin::llm_sanitize_response_callback(backend);

    let sanitized = sanitize_response(
        json!({
            "modelId": "meta.llama-3.3-70b-instruct",
            "chatResponse": {
                "apiFormat": "GENERIC",
                "choices": [{
                    "index": 0,
                    "message": {
                        "role": "ASSISTANT",
                        "content": [{"type": "TEXT", "text": "sk-oci-secret"}]
                    },
                    "finishReason": "stop"
                }]
            }
        }),
        LlmSanitizeResponseContext::with_identity(LlmCodecIdentity::BuiltIn(
            BuiltinLlmCodec::OCIGenAI,
        )),
    )
    .await
    .expect("sanitizer callback must succeed")
    .expect("the active OCI GenAI codec identity must retain the payload");
    assert_eq!(
        sanitized["chatResponse"]["choices"][0]["message"]["content"][0]["text"],
        json!("[REDACTED]")
    );
}

#[tokio::test]
async fn normalized_llm_paths_omit_payloads_when_legacy_codec_decode_fails() {
    let backend = crate::builtin::CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "regex_replace".to_string(),
            pattern: Some("sk-[A-Za-z0-9_-]+".to_string()),
            replacement: Some("[REDACTED]".to_string()),
            target_paths: vec!["/messages/0/content".to_string()],
            ..BuiltinBackendConfig::default()
        },
        Some("openai_chat".to_string()),
    )
    .unwrap();
    let sanitize_request = crate::builtin::llm_sanitize_request_callback(backend.clone());
    let sanitize_response = crate::builtin::llm_sanitize_response_callback(backend);

    assert!(
        sanitize_request(
            LlmRequest {
                headers: serde_json::Map::new(),
                content: json!({"messages": "sk-request-secret"}),
            },
            no_codec_request_context(),
        )
        .await
        .expect("sanitizer callback must succeed")
        .is_none(),
        "a shallow legacy surface match must not enable a raw-payload fallback"
    );
    assert!(
        sanitize_response(json!({"choices": "sk-response-secret"}), no_codec_context())
            .await
            .expect("sanitizer callback must succeed")
            .is_none(),
        "a legacy response codec failure must omit the payload instead of emitting raw content"
    );
}

#[tokio::test]
async fn normalized_openai_chat_api_specific_policy_omits_multiple_choices() {
    let backend = crate::builtin::CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "remove".to_string(),
            target_paths: vec!["/api_specific".to_string()],
            ..BuiltinBackendConfig::default()
        },
        None,
    )
    .unwrap();
    let sanitize_response = crate::builtin::llm_sanitize_response_callback(backend);

    assert!(
        sanitize_response(
            json!({
                "id": "chatcmpl-multi",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "first"},
                        "logprobs": {"content": [{"token": "SECRET-FIRST"}]}
                    },
                    {
                        "index": 1,
                        "message": {"role": "assistant", "content": "second"},
                        "logprobs": {"content": [{"token": "SECRET-SECOND"}]}
                    }
                ]
            }),
            LlmSanitizeResponseContext::with_identity(LlmCodecIdentity::BuiltIn(
                BuiltinLlmCodec::OpenAiChat,
            )),
        )
        .await
        .expect("sanitizer callback must succeed")
        .is_none()
    );
}

#[tokio::test]
async fn normalized_llm_paths_use_configured_anthropic_codec_without_a_system_message() {
    let backend = crate::builtin::CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "regex_replace".to_string(),
            pattern: Some("sk-[A-Za-z0-9_-]+".to_string()),
            replacement: Some("[REDACTED]".to_string()),
            target_paths: vec!["/messages/0/content".to_string()],
            ..BuiltinBackendConfig::default()
        },
        Some("anthropic_messages".to_string()),
    )
    .unwrap();
    let sanitize_request = crate::builtin::llm_sanitize_request_callback(backend);

    let sanitized = sanitize_request(
        LlmRequest {
            headers: serde_json::Map::new(),
            content: json!({
                "model": "claude-sonnet-4-6",
                "messages": [{"role": "user", "content": "sk-anthropic-secret"}],
            }),
        },
        no_codec_request_context(),
    )
    .await
    .expect("the configured Anthropic codec must sanitize a valid message-only request")
    .expect("the configured Anthropic codec must retain the payload");

    assert_eq!(
        sanitized.content["messages"][0]["content"],
        json!("[REDACTED]")
    );
}

#[tokio::test]
async fn normalized_anthropic_overlapping_paths_redact_multiple_text_blocks() {
    let backend = crate::builtin::CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "redact".to_string(),
            detector: Some("email".to_string()),
            target_path_globs: vec![
                "/messages/*/content".to_string(),
                "/messages/*/content/*/text".to_string(),
            ],
            ..BuiltinBackendConfig::default()
        },
        None,
    )
    .unwrap();
    let sanitize_request = crate::builtin::llm_sanitize_request_callback(backend);

    let sanitized = sanitize_request(
        LlmRequest {
            headers: serde_json::Map::new(),
            content: json!({
                "model": "claude-opus-5",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "text", "text": "first@example.com"},
                        {"type": "text", "text": "second@example.com"}
                    ]
                }],
                "stream": true
            }),
        },
        LlmSanitizeRequestContext::for_request_codec(Some(Arc::new(
            nemo_relay_codecs::anthropic::AnthropicMessagesCodec,
        ))),
    )
    .await
    .expect("the sanitizer callback must succeed")
    .expect("overlapping normalized paths must retain the request payload");

    assert_eq!(
        sanitized.content["messages"][0]["content"][0]["text"],
        json!("[REDACTED]")
    );
    assert_eq!(
        sanitized.content["messages"][0]["content"][1]["text"],
        json!("[REDACTED]")
    );
    assert_eq!(sanitized.content["stream"], json!(true));
}

#[tokio::test]
async fn trajectory_preset_redacts_known_marks_and_nested_scope_content() {
    let callback = crate::builtin::event_sanitize_callback(trajectory_backend(None, "preserve"));
    let chunk = Event::Mark(MarkEvent::new(
        BaseEvent::builder().name("llm.chunk").build(),
        Some(EventCategory::custom()),
        Some(CategoryProfile::builder().subtype("llm.chunk").build()),
    ));
    let sanitized = callback(
        Arc::new(chunk.clone()),
        EventSanitizeFields {
            data: Some(json!({
                "chunk_index": 2,
                "event_type": "content_block_delta",
                "delta": {"type": "text_delta", "text": "private delta"}
            })),
            category_profile: chunk.category_profile().cloned(),
            metadata: None,
        },
    )
    .await
    .unwrap();
    assert_eq!(sanitized.data, Some(json!({})));
    assert_eq!(
        sanitized.category_profile.unwrap().subtype.as_deref(),
        Some("llm.chunk")
    );

    let optimization = Event::Mark(MarkEvent::new(
        BaseEvent::builder()
            .name("nemo_relay.llm.optimization")
            .build(),
        Some(EventCategory::custom()),
        Some(
            CategoryProfile::builder()
                .subtype("nemo_relay.llm.optimization")
                .build(),
        ),
    ));
    let sanitized = callback(
        Arc::new(optimization.clone()),
        EventSanitizeFields {
            data: Some(json!({
                "producer": "neutral.router",
                "kind": "model_routing",
                "applied": true,
                "model_transition": {
                    "baseline": {"model": "claude-opus-4-6"},
                    "effective": {"model": "claude-sonnet-4-6"}
                },
                "token_impact": {"saved": {"prompt_tokens": 40, "total_tokens": 40}},
                "payload": {"private_excerpt": "private content"}
            })),
            category_profile: optimization.category_profile().cloned(),
            metadata: None,
        },
    )
    .await
    .unwrap();
    assert_eq!(sanitized.data, Some(json!({})));
    assert_eq!(
        sanitized.category_profile.unwrap().subtype.as_deref(),
        Some("nemo_relay.llm.optimization")
    );

    let nested_agent = Event::Scope(ScopeEvent::new(
        BaseEvent::builder().name("worker-agent").build(),
        ScopeCategory::Start,
        Vec::new(),
        EventCategory::agent(),
        None,
    ));
    let sanitized = callback(
        Arc::new(nested_agent),
        EventSanitizeFields {
            data: Some(json!({
                "request_id": "request-1",
                "instruction": "private delegated task",
                "history": [{"role": "user", "content": "private history"}]
            })),
            category_profile: None,
            metadata: Some(json!({"parent_scope_id": "scope-1", "note": "private note"})),
        },
    )
    .await
    .unwrap();
    assert_eq!(sanitized.data, Some(json!({})));
    assert_eq!(sanitized.metadata, Some(json!({})));
}

#[tokio::test]
async fn trajectory_preset_preserves_only_bounded_scope_status_metadata() {
    let callback = crate::builtin::event_sanitize_callback(trajectory_backend(None, "preserve"));
    let metadata = json!({
        "nemo_relay_scope_role": "turn",
        "agent_kind": "codex",
        "hook_event_name": "UserPromptSubmit",
        "gateway_config_profile": "development",
        "gateway_mode": "passthrough",
        "turn_source": "user_prompt",
        "harness": "codex",
        "source": "hook",
        "identity_quality": "native",
        "gateway_path": "responses",
        "llm_correlation_status": "matched",
        "llm_correlation_source": "provider",
        "tool_correlation_status": "matched",
        "tool_correlation_source": "provider",
        "otel.status_code": "OK",
        "fidelity_source": "provider",
        "provider_payload_exact": true,
        "private_note": "private context",
        "nested": {"harness": "private nested context"}
    });
    for (scope_category, category) in [
        (ScopeCategory::Start, EventCategory::agent()),
        (ScopeCategory::End, EventCategory::agent()),
        (ScopeCategory::Start, EventCategory::llm()),
        (ScopeCategory::End, EventCategory::llm()),
        (ScopeCategory::Start, EventCategory::tool()),
        (ScopeCategory::End, EventCategory::tool()),
    ] {
        let event = Event::Scope(ScopeEvent::new(
            BaseEvent::builder().name("trusted-scope").build(),
            scope_category,
            Vec::new(),
            category,
            None,
        ));
        let sanitized = callback(
            Arc::new(event),
            EventSanitizeFields {
                data: None,
                category_profile: None,
                metadata: Some(metadata.clone()),
            },
        )
        .await
        .unwrap();
        assert_eq!(sanitized.metadata, Some(json!({"otel.status_code": "OK"})));
    }

    let malformed = Event::Scope(ScopeEvent::new(
        BaseEvent::builder().name("malformed-trusted-scope").build(),
        ScopeCategory::Start,
        Vec::new(),
        EventCategory::agent(),
        None,
    ));
    let sanitized = callback(
        Arc::new(malformed),
        EventSanitizeFields {
            data: None,
            category_profile: None,
            metadata: Some(json!({
                "harness": {"private": "private context"},
                "source": 42,
                "identity_quality": ["private context"],
                "provider_payload_exact": "private context"
            })),
        },
    )
    .await
    .unwrap();
    assert_eq!(sanitized.metadata, Some(json!({})));

    let mark = Event::Mark(MarkEvent::new(
        BaseEvent::builder().name("llm.chunk").build(),
        Some(EventCategory::custom()),
        Some(CategoryProfile::builder().subtype("llm.chunk").build()),
    ));
    let sanitized = callback(
        Arc::new(mark.clone()),
        EventSanitizeFields {
            data: None,
            category_profile: mark.category_profile().cloned(),
            metadata: Some(json!({"harness": "codex", "source": "hook"})),
        },
    )
    .await
    .unwrap();
    assert_eq!(sanitized.metadata, Some(json!({})));
}

/// Tool completion fields survive sanitization only when their values are allowed.
#[tokio::test]
async fn trajectory_preset_preserves_bounded_tool_completion_semantics() {
    let callback = crate::builtin::event_sanitize_callback(trajectory_backend(None, "preserve"));
    for (category, expected) in [
        (
            EventCategory::tool(),
            json!({
                "tool_completion_source": "gateway_request", "tool_completion_outcome": "unknown",
                "tool_completion_timing": "upper_bound",
            }),
        ),
        (EventCategory::agent(), json!({})),
    ] {
        let event = Event::Scope(ScopeEvent::new(
            BaseEvent::builder().name("tool-completion").build(),
            ScopeCategory::End,
            Vec::new(),
            category,
            None,
        ));
        let fields = EventSanitizeFields {
            data: None,
            category_profile: None,
            metadata: Some(json!({
                "tool_completion_source": "gateway_request", "tool_completion_outcome": "unknown",
                "tool_completion_timing": "upper_bound", "private_note": "private context",
            })),
        };
        assert_eq!(
            callback(Arc::new(event.clone()), fields.clone())
                .await
                .unwrap()
                .metadata,
            Some(expected)
        );
        let mut invalid = fields;
        invalid.metadata = Some(json!({
            "tool_completion_source": "private source", "tool_completion_outcome": "private outcome",
            "tool_completion_timing": "private time", "otel.status_code": "ERROR",
            "error.type": "tool_execution_failed", "otel.status_description": "private failure",
        }));
        assert_eq!(
            callback(Arc::new(event), invalid).await.unwrap().metadata,
            Some(json!({
                "otel.status_code": "ERROR", "error.type": "tool_execution_failed",
            }))
        );
    }
}

/// The guardrail outcome marker survives only on guardrail scope ends with an allowed value.
#[tokio::test]
async fn trajectory_preset_preserves_bounded_guardrail_outcome() {
    let callback = crate::builtin::event_sanitize_callback(trajectory_backend(None, "preserve"));
    let guardrail_end = |category| {
        Event::Scope(ScopeEvent::new(
            BaseEvent::builder().name("refund-policy").build(),
            ScopeCategory::End,
            Vec::new(),
            category,
            None,
        ))
    };
    let fields = |outcome: &str| EventSanitizeFields {
        data: Some(json!({"rejected": true, "rejection_reason": "private reason"})),
        category_profile: None,
        metadata: Some(json!({
            (GUARDRAIL_OUTCOME_METADATA_KEY): outcome,
            "otel.status_code": "ERROR",
            "error.type": "guardrail_rejected",
            "otel.status_description": "private reason",
            "exception.type": "PrivateError",
        })),
    };
    for (category, outcome, expected) in [
        (
            EventCategory::guardrail(),
            GUARDRAIL_OUTCOME_REJECTED,
            json!({
                (GUARDRAIL_OUTCOME_METADATA_KEY): GUARDRAIL_OUTCOME_REJECTED,
                "otel.status_code": "ERROR",
                "error.type": "guardrail_rejected",
            }),
        ),
        (
            EventCategory::guardrail(),
            GUARDRAIL_OUTCOME_FAILED,
            json!({
                (GUARDRAIL_OUTCOME_METADATA_KEY): GUARDRAIL_OUTCOME_FAILED,
                "otel.status_code": "ERROR",
                "error.type": "guardrail_rejected",
            }),
        ),
        (
            EventCategory::guardrail(),
            "private outcome",
            json!({"otel.status_code": "ERROR", "error.type": "guardrail_rejected"}),
        ),
        (
            EventCategory::tool(),
            GUARDRAIL_OUTCOME_REJECTED,
            json!({"otel.status_code": "ERROR", "error.type": "guardrail_rejected"}),
        ),
    ] {
        let sanitized = callback(Arc::new(guardrail_end(category)), fields(outcome))
            .await
            .unwrap();
        assert_eq!(sanitized.metadata, Some(expected), "{outcome}");
    }
}

#[tokio::test]
async fn trajectory_custom_mark_policy_is_explicit_and_fail_closed() {
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder().name("neutral.plugin.evidence").build(),
        Some(EventCategory::custom()),
        Some(CategoryProfile {
            subtype: Some("neutral.plugin".into()),
            extra: BTreeMap::from([("opaque".into(), json!({"label": "private"}))]),
            ..CategoryProfile::default()
        }),
    ));
    let fields = EventSanitizeFields {
        data: Some(json!({"text": "private", "score": 0.75, "nested": [true, null]})),
        category_profile: event.category_profile().cloned(),
        metadata: Some(json!({"owner": "private owner"})),
    };

    let preserve = crate::builtin::event_sanitize_callback(trajectory_backend(None, "preserve"));
    assert_eq!(
        preserve(Arc::new(event.clone()), fields.clone())
            .await
            .unwrap(),
        fields
    );

    let redact =
        crate::builtin::event_sanitize_callback(trajectory_backend(None, "redact_all_leaves"));
    let sanitized = redact(Arc::new(event), fields).await.unwrap();
    assert_eq!(sanitized.data.unwrap(), json!({}));
    assert_eq!(sanitized.metadata.unwrap(), json!({}));
    let profile = sanitized.category_profile.unwrap();
    assert_eq!(profile.subtype.as_deref(), Some("[REDACTED]"));
    assert!(profile.extra.is_empty());
}

#[tokio::test]
async fn trajectory_custom_mark_preserves_only_valid_log_severity() {
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder().name("neutral.plugin.log").build(),
        Some(EventCategory::custom()),
        None,
    ));
    let callback =
        crate::builtin::event_sanitize_callback(trajectory_backend(None, "redact_all_leaves"));

    let sanitized = callback(
        Arc::new(event.clone()),
        EventSanitizeFields {
            data: Some(json!({"message": "private"})),
            category_profile: None,
            metadata: Some(json!({
                LOG_SEVERITY_METADATA_KEY: "warning",
                "owner": "private owner"
            })),
        },
    )
    .await
    .unwrap();
    assert_eq!(sanitized.data, Some(json!({})));
    assert_eq!(
        sanitized.metadata,
        Some(json!({LOG_SEVERITY_METADATA_KEY: "warn"}))
    );

    let sanitized = callback(
        Arc::new(event),
        EventSanitizeFields {
            data: None,
            category_profile: None,
            metadata: Some(json!({LOG_SEVERITY_METADATA_KEY: "private severity"})),
        },
    )
    .await
    .unwrap();
    assert_eq!(sanitized.metadata, Some(json!({})));
}

#[tokio::test]
async fn trajectory_metric_marks_preserve_typed_measurements_and_redact_text() {
    let data = json!({
        "measurements": [
            {
                "name": "example.request_count",
                "kind": "counter",
                "unit": "request",
                "value_type": "u64",
                "value": 1,
                "description": "private request count",
                "attributes": {
                    "owner": "person@example.com",
                    "regions": ["us-east", "us-west"],
                    "attempt": 2,
                    "sampled": true
                }
            },
            {
                "name": "example.queue_delta",
                "kind": "up_down_counter",
                "value_type": "i64",
                "value": -2
            },
            {
                "name": "example.latency",
                "kind": "histogram",
                "value_type": "f64",
                "value": 3.5,
                "boundaries": [1.0, 5.0]
            }
        ]
    });
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder()
            .name("example.metrics")
            .data(data.clone())
            .data_schema(
                DataSchema::builder()
                    .name(METRIC_DATA_SCHEMA_NAME)
                    .version(METRIC_DATA_SCHEMA_VERSION)
                    .build(),
            )
            .build(),
        None,
        None,
    ));
    let callback = crate::builtin::event_sanitize_callback(trajectory_backend(None, "preserve"));
    let sanitized = callback(
        Arc::new(event),
        EventSanitizeFields {
            data: Some(data),
            category_profile: Some(CategoryProfile {
                extra: BTreeMap::from([("owner".into(), json!("person@example.com"))]),
                ..CategoryProfile::default()
            }),
            metadata: Some(json!({"owner": "person@example.com"})),
        },
    )
    .await
    .unwrap();

    let data = sanitized.data.unwrap();
    let envelope = serde_json::from_value::<MetricEnvelope>(data.clone()).unwrap();
    envelope.validate().unwrap();
    assert_eq!(data["measurements"][0]["name"], "example.request_count");
    assert_eq!(data["measurements"][0]["kind"], "counter");
    assert_eq!(data["measurements"][0]["unit"], "request");
    assert_eq!(data["measurements"][0]["value_type"], "u64");
    assert_eq!(data["measurements"][0]["value"], 1);
    assert_eq!(data["measurements"][1]["value_type"], "i64");
    assert_eq!(data["measurements"][1]["value"], -2);
    assert_eq!(data["measurements"][2]["value_type"], "f64");
    assert_eq!(data["measurements"][2]["value"], 3.5);
    assert_eq!(data["measurements"][2]["boundaries"], json!([1.0, 5.0]));
    assert_eq!(data["measurements"][0]["description"], "[REDACTED]");
    assert_eq!(data["measurements"][0]["attributes"], json!({}));
    assert_eq!(sanitized.metadata, Some(json!({})));
    assert!(sanitized.category_profile.unwrap().extra.is_empty());
}

#[tokio::test]
async fn trajectory_metric_string_allowlist_requires_exact_key_and_value() {
    let data = json!({
        "measurements": [{
            "name": "example.request_count",
            "kind": "counter",
            "value_type": "u64",
            "value": 1,
            "description": "private request count",
            "attributes": {
                "query.source": "main",
                "allowed.modes": ["main", "subagent"],
                "operation": "private operation",
                "unapproved.key": "main",
                "execution.modes": ["main", "private mode"],
                "attempt": 2,
                "sampled": true
            }
        }]
    });
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder()
            .name("example.metrics")
            .data(data.clone())
            .data_schema(
                DataSchema::builder()
                    .name(METRIC_DATA_SCHEMA_NAME)
                    .version(METRIC_DATA_SCHEMA_VERSION)
                    .build(),
            )
            .build(),
        None,
        None,
    ));
    let callback = crate::builtin::event_sanitize_callback(
        trajectory_backend_with_metric_allowlist(BTreeMap::from([
            ("query.source".into(), vec!["main".into()]),
            (
                "allowed.modes".into(),
                vec!["main".into(), "subagent".into()],
            ),
            ("operation".into(), vec!["chat".into()]),
            ("execution.modes".into(), vec!["main".into()]),
        ])),
    );
    let sanitized = callback(
        Arc::new(event),
        EventSanitizeFields {
            data: Some(data),
            category_profile: Some(CategoryProfile {
                extra: BTreeMap::from([("query.source".into(), json!("main"))]),
                ..CategoryProfile::default()
            }),
            metadata: Some(json!({"query.source": "main"})),
        },
    )
    .await
    .unwrap();

    let data = sanitized.data.unwrap();
    let envelope = serde_json::from_value::<MetricEnvelope>(data.clone()).unwrap();
    envelope.validate().unwrap();
    let attributes = &data["measurements"][0]["attributes"];
    assert_eq!(attributes["query.source"], "main");
    assert_eq!(attributes["allowed.modes"], json!(["main", "subagent"]));
    assert!(attributes.get("operation").is_none());
    assert!(attributes.get("unapproved.key").is_none());
    assert!(attributes.get("execution.modes").is_none());
    assert!(attributes.get("attempt").is_none());
    assert!(attributes.get("sampled").is_none());
    assert_eq!(data["measurements"][0]["description"], "[REDACTED]");
    assert_eq!(sanitized.metadata, Some(json!({})));
    assert!(sanitized.category_profile.unwrap().extra.is_empty());
}

#[tokio::test]
async fn builtin_metric_marks_preserve_typed_measurements() {
    let data = json!({
        "measurements": [{
            "name": "example.request_count",
            "kind": "counter",
            "value_type": "u64",
            "value": 1,
            "description": "private request count",
            "attributes": {"owner": "person@example.com"}
        }]
    });
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder()
            .name("example.metrics")
            .data(data.clone())
            .data_schema(
                DataSchema::builder()
                    .name(METRIC_DATA_SCHEMA_NAME)
                    .version(METRIC_DATA_SCHEMA_VERSION)
                    .build(),
            )
            .build(),
        None,
        None,
    ));
    let callback = crate::builtin::event_sanitize_callback(
        crate::builtin::CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                target_paths: vec!["/owner".to_string()],
                target_path_globs: vec![
                    "/measurements/*/description".to_string(),
                    "/measurements/*/attributes/*".to_string(),
                ],
                ..BuiltinBackendConfig::default()
            },
            None,
        )
        .unwrap(),
    );
    let sanitized = callback(
        Arc::new(event),
        EventSanitizeFields {
            data: Some(data),
            category_profile: Some(CategoryProfile {
                extra: BTreeMap::from([("owner".into(), json!("person@example.com"))]),
                ..CategoryProfile::default()
            }),
            metadata: None,
        },
    )
    .await
    .unwrap();

    let data = sanitized.data.unwrap();
    serde_json::from_value::<MetricEnvelope>(data.clone())
        .unwrap()
        .validate()
        .unwrap();
    assert_eq!(data["measurements"][0]["value_type"], "u64");
    assert_eq!(data["measurements"][0]["value"], 1);
    assert!(data["measurements"][0]["description"].is_null());
    assert_eq!(data["measurements"][0]["attributes"], json!({}));
    assert!(
        !sanitized
            .category_profile
            .unwrap()
            .extra
            .contains_key("owner")
    );
}

#[tokio::test]
async fn builtin_metric_marks_remove_string_array_attributes_at_target_paths() {
    let data = json!({
        "measurements": [{
            "name": "example.request_count",
            "kind": "counter",
            "value_type": "u64",
            "value": 1,
            "attributes": {"regions": ["us-east", "us-west"]}
        }]
    });
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder()
            .name("example.metrics")
            .data(data.clone())
            .data_schema(
                DataSchema::builder()
                    .name(METRIC_DATA_SCHEMA_NAME)
                    .version(METRIC_DATA_SCHEMA_VERSION)
                    .build(),
            )
            .build(),
        None,
        None,
    ));
    let callback = crate::builtin::event_sanitize_callback(
        crate::builtin::CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                target_paths: vec!["/measurements/0/attributes/regions/0".to_string()],
                ..BuiltinBackendConfig::default()
            },
            None,
        )
        .unwrap(),
    );
    let sanitized = callback(
        Arc::new(event.clone()),
        EventSanitizeFields {
            data: Some(data),
            category_profile: None,
            metadata: None,
        },
    )
    .await
    .unwrap();

    let data = sanitized.data.unwrap();
    serde_json::from_value::<MetricEnvelope>(data.clone())
        .unwrap()
        .validate()
        .unwrap();
    assert_eq!(
        data["measurements"][0]["attributes"]["regions"],
        json!(["us-west"])
    );

    let callback = crate::builtin::event_sanitize_callback(
        crate::builtin::CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                target_paths: vec!["/measurements/0/attributes/regions".to_string()],
                ..BuiltinBackendConfig::default()
            },
            None,
        )
        .unwrap(),
    );
    let sanitized = callback(
        Arc::new(event),
        EventSanitizeFields {
            data: Some(json!({
                "measurements": [{
                    "name": "example.request_count",
                    "kind": "counter",
                    "value_type": "u64",
                    "value": 1,
                    "attributes": {"regions": ["us-east", "us-west"]}
                }]
            })),
            category_profile: None,
            metadata: None,
        },
    )
    .await
    .unwrap();

    let data = sanitized.data.unwrap();
    serde_json::from_value::<MetricEnvelope>(data.clone())
        .unwrap()
        .validate()
        .unwrap();
    assert_eq!(data["measurements"][0]["attributes"], json!({}));
}

#[tokio::test]
async fn builtin_target_path_globs_sanitize_nested_mark_payloads() {
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder().name("example.mark").build(),
        None,
        None,
    ));
    let callback = crate::builtin::event_sanitize_callback(
        crate::builtin::CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: "redact".to_string(),
                pattern: Some("secret".to_string()),
                replacement: Some("[REDACTED]".to_string()),
                target_paths: vec!["/prompt".to_string()],
                target_path_globs: vec![
                    "/messages/*/content/*/text".to_string(),
                    "/output/*/content/*/text".to_string(),
                ],
                ..BuiltinBackendConfig::default()
            },
            None,
        )
        .unwrap(),
    );
    let sanitized = callback(
        Arc::new(event),
        EventSanitizeFields {
            data: Some(json!({
                "prompt": "secret prompt",
                "messages": [{"content": [{"text": "secret message"}]}],
                "output": [{
                    "content": [{"text": "secret output"}],
                    "id": "secret identifier"
                }],
            })),
            category_profile: None,
            metadata: Some(json!({
                "messages": [{"content": [{"text": "secret metadata"}]}],
            })),
        },
    )
    .await
    .unwrap();

    let data = sanitized.data.unwrap();
    assert_eq!(data["prompt"], "[REDACTED] prompt");
    assert_eq!(
        data["messages"][0]["content"][0]["text"],
        "[REDACTED] message"
    );
    assert_eq!(data["output"][0]["content"][0]["text"], "[REDACTED] output");
    assert_eq!(data["output"][0]["id"], "secret identifier");
    assert_eq!(
        sanitized.metadata.unwrap()["messages"][0]["content"][0]["text"],
        "[REDACTED] metadata"
    );
}

#[tokio::test]
async fn builtin_target_path_globs_treat_partial_asterisks_as_literal_segments() {
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder().name("example.mark").build(),
        None,
        None,
    ));
    let callback = crate::builtin::event_sanitize_callback(
        crate::builtin::CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: "redact".to_string(),
                pattern: Some("sensitive".to_string()),
                replacement: Some("[REDACTED]".to_string()),
                target_path_globs: vec!["/content*".to_string()],
                ..BuiltinBackendConfig::default()
            },
            None,
        )
        .unwrap(),
    );
    let sanitized = callback(
        Arc::new(event),
        EventSanitizeFields {
            data: Some(json!({
                "content*": "sensitive literal key",
                "content": "sensitive nonmatching key",
            })),
            category_profile: None,
            metadata: None,
        },
    )
    .await
    .unwrap();

    let data = sanitized.data.unwrap();
    assert_eq!(data["content*"], "[REDACTED] literal key");
    assert_eq!(data["content"], "sensitive nonmatching key");
}

#[tokio::test]
async fn builtin_target_path_globs_sanitize_tool_payloads() {
    let callback = crate::builtin::tool_sanitize_callback(
        crate::builtin::CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: "redact".to_string(),
                pattern: Some("secret".to_string()),
                replacement: Some("[REDACTED]".to_string()),
                target_path_globs: vec!["/output/*/content/*/text".to_string()],
                ..BuiltinBackendConfig::default()
            },
            None,
        )
        .unwrap(),
    );

    let sanitized = callback(
        "example.tool".to_string(),
        json!({
            "output": [{
                "content": [{"text": "secret tool result"}],
                "id": "secret identifier"
            }]
        }),
    )
    .await
    .unwrap();

    assert_eq!(
        sanitized["output"][0]["content"][0]["text"],
        "[REDACTED] tool result"
    );
    assert_eq!(sanitized["output"][0]["id"], "secret identifier");
}

#[tokio::test]
async fn builtin_target_path_globs_sanitize_typed_metric_attributes() {
    let data = json!({
        "measurements": [{
            "name": "example.request_count",
            "kind": "counter",
            "value_type": "u64",
            "value": 1,
            "attributes": {"regions": ["us-east", "us-west"]}
        }]
    });
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder()
            .name("example.metrics")
            .data(data.clone())
            .data_schema(
                DataSchema::builder()
                    .name(METRIC_DATA_SCHEMA_NAME)
                    .version(METRIC_DATA_SCHEMA_VERSION)
                    .build(),
            )
            .build(),
        None,
        None,
    ));
    let callback = crate::builtin::event_sanitize_callback(
        crate::builtin::CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                target_path_globs: vec!["/measurements/*/attributes/regions".to_string()],
                ..BuiltinBackendConfig::default()
            },
            None,
        )
        .unwrap(),
    );
    let sanitized = callback(
        Arc::new(event),
        EventSanitizeFields {
            data: Some(data),
            category_profile: None,
            metadata: None,
        },
    )
    .await
    .unwrap();

    let data = sanitized.data.unwrap();
    serde_json::from_value::<MetricEnvelope>(data.clone())
        .unwrap()
        .validate()
        .unwrap();
    assert_eq!(data["measurements"][0]["attributes"], json!({}));
}

#[tokio::test]
async fn configured_target_path_globs_redact_otlp_content_and_preserve_typed_metrics() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "codec": "openai_chat",
        "profiles": [{
            "mode": "builtin",
            "priority": 90,
            "builtin": {
                "action": "redact",
                "pattern": "synthetic-glob-secret",
                "replacement": "[REDACTED]",
                "target_paths": [
                    "/prompt", "/response", "/message", "/content", "/input", "/output",
                    "/result", "/stdout", "/stderr", "/command", "/description", "/arguments"
                ],
                "target_path_globs": [
                    "/content/*/text",
                    "/output/*/text",
                    "/output/*/content/*/text",
                    "/output/*/input",
                    "/messages/*/content",
                    "/messages/*/content/*/text",
                    "/messages/*/content/*/text"
                ]
            }
        }]
    })))
    .await
    .unwrap();

    let trace_listener =
        std::net::TcpListener::bind("127.0.0.1:0").expect("trace capture listener should bind");
    let trace_endpoint = format!("http://{}", trace_listener.local_addr().unwrap());
    let trace_request = capture_one_otlp_request(trace_listener);
    let trace_subscriber = nemo_relay_plugin_host::exporter::opentelemetry(
        OpenTelemetryConfig::new(OpenTelemetryType::Full, trace_endpoint),
    )
    .unwrap();
    trace_subscriber
        .register("pii-target-glob-e2e-traces")
        .unwrap();

    let metric_listener =
        std::net::TcpListener::bind("127.0.0.1:0").expect("metric capture listener should bind");
    let metric_endpoint = format!("http://{}", metric_listener.local_addr().unwrap());
    let metric_request = capture_otlp_requests(metric_listener, 2);
    let metric_subscriber = nemo_relay_plugin_host::exporter::opentelemetry_metrics(
        OpenTelemetryMetricConfig::new(metric_endpoint),
    )
    .unwrap();
    metric_subscriber
        .register("pii-target-glob-e2e-metrics")
        .unwrap();

    let agent = push_scope(
        PushScopeParams::builder()
            .name("target-glob-agent")
            .scope_type(ScopeType::Agent)
            .input(json!({
                "prompt": "synthetic-glob-secret prompt",
                "messages": [
                    {"content": "synthetic-glob-secret message"},
                    {"content": [{"text": "synthetic-glob-secret nested message"}]}
                ]
            }))
            .metadata(json!({"nv.user.id": "opaque-user-id"}))
            .build(),
    )
    .unwrap();
    tool_call_execute(
        ToolCallExecuteParams::builder()
            .name("target-glob-tool")
            .args(json!({
                "arguments": "synthetic-glob-secret arguments",
                "messages": [{"content": [{"text": "synthetic-glob-secret tool input"}]}]
            }))
            .func(Arc::new(|_| {
                Box::pin(async move {
                    Ok(ToolExecutionResult::new(json!({
                        "output": [{
                            "content": [{"text": "synthetic-glob-secret tool output"}]
                        }]
                    })))
                })
            }))
            .build(),
    )
    .await
    .unwrap();
    event(
        EmitMarkEventParams::builder()
            .name("target-glob-mark")
            .data(json!({
                "output": [{"content": [{"text": "synthetic-glob-secret mark output"}]}]
            }))
            .build(),
    )
    .unwrap();
    pop_scope(
        PopScopeParams::builder()
            .handle_uuid(&agent.uuid)
            .output(json!({
                "response": "synthetic-glob-secret response",
                "content": [{"text": "synthetic-glob-secret final content"}]
            }))
            .build(),
    )
    .unwrap();
    metric(
        EmitMetricEventParams::builder()
            .name("target_glob_cache_efficiency")
            .measurements(vec![
                MetricMeasurement::builder()
                    .name("example.cache_efficiency")
                    .kind(MetricKind::Gauge)
                    .value_type(MetricValueType::U64)
                    .value(json!(42_u64))
                    .attributes(json!({"lane": "metrics"}))
                    .build(),
            ])
            .build(),
    )
    .unwrap();

    trace_subscriber.force_flush().unwrap();
    trace_subscriber
        .deregister("pii-target-glob-e2e-traces")
        .unwrap();
    metric_subscriber.force_flush().unwrap();
    metric_subscriber
        .deregister("pii-target-glob-e2e-metrics")
        .unwrap();
    trace_subscriber.shutdown().unwrap();
    metric_subscriber.shutdown().unwrap();
    test_close_plugin_host().unwrap();

    let trace_request = trace_request
        .recv_timeout(Duration::from_secs(5))
        .expect("sanitized trace should reach the local OTLP collector");
    assert_eq!(trace_request.path, "/v1/traces");
    let trace = ExportTraceServiceRequest::decode(trace_request.body.as_slice()).unwrap();
    let trace_debug = format!("{trace:#?}");
    assert!(
        !trace_debug.contains("synthetic-glob-secret"),
        "{trace_debug}"
    );
    assert!(trace_debug.contains("[REDACTED]"), "{trace_debug}");
    assert!(trace_debug.contains("opaque-user-id"), "{trace_debug}");

    let metric_request = metric_request
        .recv_timeout(Duration::from_secs(5))
        .expect("typed metric should reach the local OTLP collector");
    assert_eq!(metric_request.path, "/v1/metrics");
    let metrics = ExportMetricsServiceRequest::decode(metric_request.body.as_slice()).unwrap();
    let metric = metrics
        .resource_metrics
        .iter()
        .flat_map(|resource| &resource.scope_metrics)
        .flat_map(|scope| &scope.metrics)
        .find(|metric| metric.name == "example.cache_efficiency")
        .expect("typed metric should retain its name");
    let Some(opentelemetry_proto::tonic::metrics::v1::metric::Data::Gauge(gauge)) = &metric.data
    else {
        panic!("typed metric should remain a gauge: {metric:#?}");
    };
    let Some(opentelemetry_proto::tonic::metrics::v1::number_data_point::Value::AsInt(value)) =
        gauge
            .data_points
            .first()
            .and_then(|point| point.value.as_ref())
    else {
        panic!("typed metric should retain its integer value: {metric:#?}");
    };
    assert_eq!(*value, 42);
}

#[tokio::test]
async fn builtin_target_paths_keep_literal_asterisk_semantics() {
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder().name("example.mark").build(),
        None,
        None,
    ));
    let callback = crate::builtin::event_sanitize_callback(
        crate::builtin::CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: "redact".to_string(),
                pattern: Some("secret".to_string()),
                replacement: Some("[REDACTED]".to_string()),
                target_paths: vec!["/*".to_string(), "/a~1b".to_string()],
                ..BuiltinBackendConfig::default()
            },
            None,
        )
        .unwrap(),
    );
    let sanitized = callback(
        Arc::new(event),
        EventSanitizeFields {
            data: Some(json!({
                "*": "secret literal",
                "a/b": "secret escaped",
                "other": "secret other",
            })),
            category_profile: None,
            metadata: None,
        },
    )
    .await
    .unwrap();

    let data = sanitized.data.unwrap();
    assert_eq!(data["*"], "[REDACTED] literal");
    assert_eq!(data["a/b"], "[REDACTED] escaped");
    assert_eq!(data["other"], "secret other");
}

#[tokio::test]
async fn trajectory_metric_marks_drop_invalid_envelopes() {
    let data = json!({
        "measurements": [{
            "name": "example.invalid",
            "kind": "counter",
            "value_type": "invalid",
            "value": 1
        }]
    });
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder()
            .name("example.metrics")
            .data(data.clone())
            .data_schema(
                DataSchema::builder()
                    .name(METRIC_DATA_SCHEMA_NAME)
                    .version(METRIC_DATA_SCHEMA_VERSION)
                    .build(),
            )
            .build(),
        None,
        None,
    ));
    let callback = crate::builtin::event_sanitize_callback(trajectory_backend(None, "preserve"));
    let sanitized = callback(
        Arc::new(event),
        EventSanitizeFields {
            data: Some(data),
            category_profile: None,
            metadata: None,
        },
    )
    .await
    .unwrap();

    assert!(sanitized.data.is_none());
}

#[tokio::test]
async fn builtin_metric_marks_drop_invalid_envelopes() {
    let data = json!({
        "measurements": [{
            "name": "example.invalid",
            "kind": "counter",
            "value_type": "invalid",
            "value": 1
        }]
    });
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder()
            .name("example.metrics")
            .data(data.clone())
            .data_schema(
                DataSchema::builder()
                    .name(METRIC_DATA_SCHEMA_NAME)
                    .version(METRIC_DATA_SCHEMA_VERSION)
                    .build(),
            )
            .build(),
        None,
        None,
    ));
    let callback = crate::builtin::event_sanitize_callback(
        crate::builtin::CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                target_paths: vec!["/unused".to_string()],
                ..BuiltinBackendConfig::default()
            },
            None,
        )
        .unwrap(),
    );
    let sanitized = callback(
        Arc::new(event),
        EventSanitizeFields {
            data: Some(data),
            category_profile: None,
            metadata: None,
        },
    )
    .await
    .unwrap();

    assert!(sanitized.data.is_none());
}

#[tokio::test]
async fn trajectory_profile_preserves_typed_llm_accounting_while_redacting_annotations() {
    let callback = crate::builtin::event_sanitize_callback(trajectory_backend(None, "preserve"));
    let annotated_response: nemo_relay_types::codec::response::AnnotatedLlmResponse =
        serde_json::from_value(json!({
            "model": "claude-sonnet-4-6",
            "message": "private answer",
            "finish_reason": "complete",
            "usage": {
                "prompt_tokens": 100,
                "completion_tokens": 20,
                "total_tokens": 120,
                "cost": {
                    "total": 0.42,
                    "currency": "usd",
                    "input": 0.3,
                    "output": 0.12,
                    "source": "provider_reported",
                    "pricing_provider": "SECRET",
                    "pricing_model": "SECRET",
                    "pricing_as_of": "SECRET",
                    "pricing_source": "SECRET"
                }
            },
            "optimization_summary": {
                "schema_version": "1",
                "calculation_version": "1",
                "status": "complete",
                "baseline_model": {"model": "claude-opus-4-6"},
                "effective_model": {"model": "claude-sonnet-4-6"},
                "effective_usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
                "baseline_usage": {"prompt_tokens": 140, "completion_tokens": 20, "total_tokens": 160},
                "tokens_saved": {"prompt_tokens": 40, "total_tokens": 40},
                "actual_cost": {
                    "total": 0.42,
                    "currency": "USD",
                    "source": "provider_reported",
                    "pricing_source": "SECRET"
                },
                "estimated_cost_saved": 0.8,
                "currency": "USD",
                "contributions": [{
                    "producer": "neutral.optimizer",
                    "kind": "input_compression",
                    "applied": true,
                    "token_impact": {
                        "saved": {"prompt_tokens": 40, "total_tokens": 40},
                        "quality": "estimated",
                        "estimation_method": "neutral_counter"
                    },
                    "payload_schema": {"name": "neutral.evidence", "version": "1"},
                    "payload": {"private_excerpt": "private tool output", "strategy": "head_tail"}
                }]
            }
        }))
        .unwrap();
    let event = Event::Scope(ScopeEvent::new(
        BaseEvent::builder().name("llm").build(),
        ScopeCategory::End,
        Vec::new(),
        EventCategory::llm(),
        None,
    ));
    let sanitized = callback(
        Arc::new(event),
        EventSanitizeFields {
            data: Some(json!({"already": "sanitized by the response callback"})),
            category_profile: Some(
                CategoryProfile::builder()
                    .model_name("claude-sonnet-4-6")
                    .annotated_response(Arc::new(annotated_response))
                    .build(),
            ),
            metadata: None,
        },
    )
    .await
    .unwrap();

    let profile = sanitized.category_profile.unwrap();
    assert_eq!(profile.model_name.as_deref(), Some("claude-sonnet-4-6"));
    let response = profile.annotated_response.unwrap();
    assert_eq!(response.response_text(), Some("[REDACTED]".into()));
    assert!(matches!(
        response.finish_reason,
        Some(nemo_relay_types::codec::response::FinishReason::Complete)
    ));
    assert_eq!(response.usage.as_ref().unwrap().total_tokens, Some(120));
    assert_eq!(
        response
            .usage
            .as_ref()
            .unwrap()
            .cost
            .as_ref()
            .unwrap()
            .total,
        Some(0.42)
    );
    let cost = response.usage.as_ref().unwrap().cost.as_ref().unwrap();
    assert_eq!(cost.currency, "USD");
    assert_eq!(cost.input, Some(0.3));
    assert_eq!(cost.output, Some(0.12));
    assert_eq!(
        cost.source,
        nemo_relay_types::codec::response::CostSource::ProviderReported
    );
    assert!(cost.pricing_provider.is_none());
    assert!(cost.pricing_model.is_none());
    assert!(cost.pricing_as_of.is_none());
    assert!(cost.pricing_source.is_none());
    let summary = response.optimization_summary.as_ref().unwrap();
    assert_eq!(summary.tokens_saved.prompt_tokens, Some(40));
    assert_eq!(summary.estimated_cost_saved, Some(0.8));
    assert!(summary.contributions.is_empty());
    assert!(summary.baseline_model.is_none());
    assert!(summary.effective_model.is_none());
    assert!(
        summary
            .actual_cost
            .as_ref()
            .unwrap()
            .pricing_source
            .is_none()
    );
    assert_eq!(sanitized.data, Some(json!({})));
}

#[test]
fn trajectory_component_preserves_normalized_cost_source_and_optimization_summary() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "codec": "openai_chat",
        "mode": "builtin",
        "builtin": {"preset": "trajectory_context"}
    }))))
    .unwrap();

    let captured = capture_events("trajectory-normalized-accounting");
    let request = LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "SECRET request"}]
        }),
    };
    let response = json!({
        "id": "SECRET-id",
        "model": "gpt-4o-mini",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "SECRET response"},
            "finish_reason": "stop"
        }],
        "usage": {"prompt_tokens": 10, "completion_tokens": 4, "total_tokens": 14}
    });
    let mut annotated_response = OpenAIChatCodec.decode_response(&response).unwrap();
    annotated_response.usage.as_mut().unwrap().cost =
        Some(nemo_relay_types::codec::response::CostEstimate {
            total: Some(0.125),
            currency: "USD".into(),
            input: Some(0.1),
            output: Some(0.025),
            cache_read: None,
            cache_write: None,
            source: nemo_relay_types::codec::response::CostSource::ModelPricing,
            pricing_provider: Some("SECRET-provider".into()),
            pricing_model: Some("SECRET-model".into()),
            pricing_as_of: Some("SECRET-date".into()),
            pricing_source: Some("SECRET-source".into()),
        });
    annotated_response.optimization_summary = Some(
        serde_json::from_value(json!({
            "schema_version": "1",
            "calculation_version": "1",
            "status": "complete",
            "tokens_saved": {"prompt_tokens": 4, "total_tokens": 4},
            "estimated_cost_saved": 0.25,
            "currency": "USD",
            "contributions": []
        }))
        .unwrap(),
    );

    let handle = llm_call(
        LlmCallParams::builder()
            .name("openai")
            .request(&request)
            .annotated_request(Arc::new(OpenAIChatCodec.decode(&request).unwrap()))
            .build(),
    )
    .unwrap();
    llm_call_end(
        LlmCallEndParams::builder()
            .handle(&handle)
            .response(response.clone())
            .annotated_response(Arc::new(annotated_response))
            .build(),
    )
    .unwrap();

    let events = captured_events_snapshot(&captured);
    let end = events
        .iter()
        .find(|event| event.scope_category() == Some(ScopeCategory::End))
        .expect("LLM end event");
    let projected = end.data().unwrap();
    assert_eq!(projected["id"], "[REDACTED]");
    assert_eq!(projected["choices"][0]["message"]["content"], "[REDACTED]");
    assert_eq!(projected["usage"]["total_tokens"], 14);
    assert!(!serde_json::to_string(end).unwrap().contains("SECRET"));

    let annotated = end.annotated_response().unwrap();
    let cost = annotated.usage.as_ref().unwrap().cost.as_ref().unwrap();
    assert_eq!(
        cost.source,
        nemo_relay_types::codec::response::CostSource::ModelPricing
    );
    assert_eq!(cost.total, Some(0.125));
    assert!(cost.pricing_provider.is_none());
    assert!(cost.pricing_model.is_none());
    assert!(cost.pricing_as_of.is_none());
    assert!(cost.pricing_source.is_none());
    let summary = annotated.optimization_summary.as_ref().unwrap();
    assert_eq!(summary.tokens_saved.prompt_tokens, Some(4));
    assert_eq!(summary.estimated_cost_saved, Some(0.25));

    assert!(deregister_subscriber("trajectory-normalized-accounting").unwrap());
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn preserved_custom_marks_remain_eligible_for_a_later_email_profile() {
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder().name("neutral.plugin.evidence").build(),
        Some(EventCategory::custom()),
        Some(CategoryProfile::builder().subtype("neutral.plugin").build()),
    ));
    let fields = EventSanitizeFields {
        data: Some(json!({"owner": "alice@example.com", "score": 0.9})),
        category_profile: event.category_profile().cloned(),
        metadata: Some(json!({"contact": "bob@example.com"})),
    };
    let trajectory = crate::builtin::event_sanitize_callback(trajectory_backend(None, "preserve"));
    let email = crate::builtin::event_sanitize_callback(
        crate::builtin::CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: "redact".into(),
                detector: Some("email".into()),
                ..BuiltinBackendConfig::default()
            },
            None,
        )
        .unwrap(),
    );

    let fields = trajectory(Arc::new(event.clone()), fields).await.unwrap();
    let sanitized = email(Arc::new(event), fields).await.unwrap();
    assert_eq!(sanitized.data.as_ref().unwrap()["owner"], "[REDACTED]");
    assert_eq!(sanitized.data.as_ref().unwrap()["score"], 0.9);
    assert_eq!(
        sanitized.metadata.as_ref().unwrap()["contact"],
        "[REDACTED]"
    );
}

#[test]
fn pii_redaction_defaults_enable_mark_sanitization() {
    let config = PiiRedactionConfig::default();
    assert!(config.mark);
    assert!(config.profiles.is_empty());
}

#[test]
fn generated_registration_names_sort_in_profile_array_order() {
    assert_eq!(profile_registration_prefix("profile_0"), "profile_a_0");
    assert_eq!(profile_registration_prefix("profile_10"), "profile_b_10");
    for (earlier, later) in [(2, 3), (9, 10), (99, 100), (999, 1000)] {
        assert!(
            registration_name(Some(&format!("profile_{earlier}")), "mark")
                < registration_name(Some(&format!("profile_{later}")), "mark")
        );
    }
}

#[test]
fn typed_profile_config_serializes_without_conflicting_legacy_defaults() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    let config = PiiRedactionConfig {
        codec: Some("openai_chat".into()),
        profiles: vec![PiiRedactionProfile {
            builtin: Some(BuiltinBackendConfig {
                action: "redact".into(),
                detector: Some("email".into()),
                ..BuiltinBackendConfig::default()
            }),
            ..PiiRedactionProfile::default()
        }],
        ..PiiRedactionConfig::default()
    };
    let serialized = serde_json::to_value(&config).unwrap();
    let object = serialized.as_object().unwrap();
    for legacy_field in [
        "mode",
        "input",
        "output",
        "mark",
        "tool_input",
        "tool_output",
        "priority",
        "builtin",
        "local",
    ] {
        assert!(!object.contains_key(legacy_field), "{legacy_field}");
    }

    let report = test_validate_static_plugin_config(&plugin_config(serialized));
    assert!(!report.has_errors(), "{:?}", report.diagnostics);
}

#[test]
fn typed_trajectory_preset_omits_the_legacy_default_action() {
    let config = BuiltinBackendConfig {
        preset: Some("trajectory_context".into()),
        ..BuiltinBackendConfig::default()
    };
    let serialized = serde_json::to_value(config).unwrap();
    assert_eq!(serialized["preset"], "trajectory_context");
    assert!(serialized.get("action").is_none());
    assert!(serialized.get("custom_mark_payload_policy").is_none());
    assert!(
        serialized
            .get("metric_string_attribute_allowlist")
            .is_none()
    );
}

#[test]
fn profile_array_executes_every_profile_in_stable_array_order() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "codec": "openai_chat",
        "profiles": [
            {
                "mode": "builtin",
                "priority": 100,
                "builtin": {
                    "action": "regex_replace",
                    "pattern": "alpha",
                    "replacement": "beta"
                }
            },
            {
                "mode": "builtin",
                "priority": 100,
                "builtin": {
                    "action": "regex_replace",
                    "pattern": "beta",
                    "replacement": "gamma"
                }
            }
        ]
    }))))
    .unwrap();

    let events = capture_events("pii-profile-order");
    event(
        EmitMarkEventParams::builder()
            .name("ordered-profile-mark")
            .data(json!({"value": "alpha"}))
            .build(),
    )
    .unwrap();
    let captured = captured_events_snapshot(&events);
    assert_eq!(captured[0].data().unwrap()["value"], "gamma");

    deregister_subscriber("pii-profile-order").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn profile_array_rejects_legacy_fields_and_reports_profile_paths() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let report = test_validate_static_plugin_config(&plugin_config(json!({
        "codec": "openai_chat",
        "mark": true,
        "profiles": [{
            "mode": "builtin",
            "builtin": {
                "action": "regex_replace"
            },
            "unexpected": true
        }]
    })));

    assert!(report.diagnostics.iter().any(|diagnostic| {
        diagnostic.field.as_deref() == Some("mark")
            && diagnostic
                .message
                .contains("cannot be combined with profiles")
    }));
    assert!(
        report
            .diagnostics
            .iter()
            .any(|diagnostic| { diagnostic.field.as_deref() == Some("profiles[0].unexpected") })
    );
    assert!(
        report.diagnostics.iter().any(|diagnostic| {
            diagnostic.field.as_deref() == Some("profiles[0].builtin.pattern")
        })
    );
}

#[test]
fn profile_array_requires_at_least_one_profile_and_matching_local_settings() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let empty = test_validate_static_plugin_config(&plugin_config(json!({
        "codec": "openai_chat",
        "profiles": []
    })));
    assert!(empty.diagnostics.iter().any(|diagnostic| {
        diagnostic.field.as_deref() == Some("profiles")
            && diagnostic.message.contains("at least one")
    }));

    let all_disabled = test_validate_static_plugin_config(&plugin_config(json!({
        "codec": "openai_chat",
        "profiles": [{
            "enabled": false,
            "mode": "builtin",
            "builtin": {"action": "remove"}
        }]
    })));
    assert!(all_disabled.diagnostics.iter().any(|diagnostic| {
        diagnostic.code == "pii_redaction.unsupported_value"
            && diagnostic.field.as_deref() == Some("profiles")
            && diagnostic.message.contains("at least one enabled")
    }));

    let missing_local = test_validate_static_plugin_config(&plugin_config(json!({
        "codec": "openai_chat",
        "profiles": [{"mode": "local_model"}]
    })));
    assert!(missing_local.diagnostics.iter().any(|diagnostic| {
        diagnostic.field.as_deref() == Some("profiles[0].local")
            && diagnostic.message.contains("required")
    }));
}

#[test]
fn disabled_profiles_are_validated_when_an_enabled_profile_exists() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let report = test_validate_static_plugin_config(&plugin_config(json!({
        "codec": "openai_chat",
        "profiles": [
            {
                "enabled": false,
                "mode": "builtin",
                "builtin": {
                    "action": "not-an-action"
                }
            },
            {
                "mode": "builtin",
                "builtin": {"action": "remove"}
            }
        ]
    })));
    assert!(
        report.diagnostics.iter().any(|diagnostic| {
            diagnostic.field.as_deref() == Some("profiles[0].builtin.action")
        })
    );
}

#[test]
fn local_profile_registrations_receive_generated_namespaces() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    register_local_backend_provider(Arc::new(|_, ctx| {
        ctx.register_mark_sanitize_guardrail(
            "shared",
            100,
            Arc::new(|_, fields| Box::pin(async move { Ok(fields) })),
        )
    }))
    .unwrap();

    let plugin = PiiRedactionPlugin;
    let config = json!({
        "codec": "openai_chat",
        "profiles": [
            {"mode": "local_model", "local": {"backend": "one"}},
            {"mode": "local_model", "local": {"backend": "two"}}
        ]
    });
    let Json::Object(config) = config else {
        panic!("component config must be object");
    };
    let mut ctx = HostPluginRegistrationContext::with_namespace("profiles::");
    futures::executor::block_on(plugin.register(&config, &mut ctx)).unwrap();
    let mut registrations = ctx.into_registrations();
    let registrations_debug = format!("{registrations:?}");
    assert!(registrations_debug.contains("profiles::profile_a_0/shared"));
    assert!(registrations_debug.contains("profiles::profile_a_1/shared"));
    rollback_registrations(&mut registrations);
    assert!(registrations.is_empty());
}

#[test]
fn failed_later_profile_rolls_back_earlier_profile_registrations() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    register_local_backend_provider(Arc::new(|_, _| {
        Err(PluginError::RegistrationFailed(
            "intentional profile failure".into(),
        ))
    }))
    .unwrap();
    let activation =
        futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
            "codec": "openai_chat",
            "profiles": [
                {
                    "mode": "builtin",
                    "builtin": {"action": "redact", "detector": "email"}
                },
                {
                    "mode": "local_model",
                    "local": {"backend": "failing"}
                }
            ]
        }))));
    assert!(activation.is_err());

    let events = capture_events("pii-profile-rollback");
    event(
        EmitMarkEventParams::builder()
            .name("raw-after-rollback")
            .data(json!({"email": "person@example.com"}))
            .build(),
    )
    .unwrap();
    let captured = captured_events_snapshot(&events);
    assert_eq!(captured[0].data().unwrap()["email"], "person@example.com");
    deregister_subscriber("pii-profile-rollback").unwrap();
}

#[tokio::test]
async fn event_sanitizer_transforms_data_category_profile_and_metadata_independently() {
    let backend = crate::builtin::CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "regex_replace".into(),
            pattern: Some("person@example\\.com".into()),
            replacement: Some("[REDACTED]".into()),
            ..BuiltinBackendConfig::default()
        },
        None,
    )
    .unwrap();
    let callback = crate::builtin::event_sanitize_callback(backend);
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder().name("mark").build(),
        None,
        None,
    ));
    let sanitized = callback(
        Arc::new(event),
        EventSanitizeFields {
            data: Some(json!({"email": "person@example.com"})),
            category_profile: Some(
                CategoryProfile::builder()
                    .subtype("person@example.com")
                    .build(),
            ),
            metadata: Some(json!({"owner": "person@example.com"})),
        },
    )
    .await
    .unwrap();
    assert_eq!(sanitized.data.unwrap()["email"], "[REDACTED]");
    assert_eq!(
        sanitized.category_profile.unwrap().subtype.as_deref(),
        Some("[REDACTED]")
    );
    assert_eq!(sanitized.metadata.unwrap()["owner"], "[REDACTED]");
}

#[tokio::test]
async fn llm_and_tool_scope_metadata_is_sanitized_without_reprocessing_typed_fields() {
    let backend = crate::builtin::CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "redact".into(),
            detector: Some("email".into()),
            ..BuiltinBackendConfig::default()
        },
        None,
    )
    .unwrap();
    let callback = crate::builtin::event_sanitize_callback(backend);

    for category in [EventCategory::llm(), EventCategory::tool()] {
        let event = Event::Scope(ScopeEvent::new(
            BaseEvent::builder().name("typed-scope").build(),
            ScopeCategory::Start,
            Vec::new(),
            category,
            None,
        ));
        let original_profile = CategoryProfile::builder()
            .subtype("person@example.com")
            .build();
        let sanitized = callback(
            Arc::new(event),
            EventSanitizeFields {
                data: Some(json!({"content": "person@example.com"})),
                category_profile: Some(original_profile.clone()),
                metadata: Some(json!({"owner": "person@example.com"})),
            },
        )
        .await
        .unwrap();

        assert_eq!(
            sanitized.data.unwrap()["content"],
            "person@example.com",
            "specialized scope data must not be generically sanitized twice"
        );
        assert_eq!(sanitized.category_profile.unwrap(), original_profile);
        assert_eq!(sanitized.metadata.unwrap()["owner"], "[REDACTED]");
    }
}

#[tokio::test]
async fn scope_event_sanitizer_respects_enabled_llm_and_tool_surfaces() {
    let backend = crate::builtin::CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "redact".into(),
            detector: Some("email".into()),
            ..BuiltinBackendConfig::default()
        },
        None,
    )
    .unwrap();

    for (sanitize_llm, sanitize_tool, expected_llm, expected_tool) in [
        (true, false, "[REDACTED]", "person@example.com"),
        (false, true, "person@example.com", "[REDACTED]"),
    ] {
        let callback = crate::builtin::scope_event_sanitize_callback(
            backend.clone(),
            sanitize_llm,
            sanitize_tool,
        );
        for (category, expected_owner) in [
            (EventCategory::llm(), expected_llm),
            (EventCategory::tool(), expected_tool),
        ] {
            let event = Event::Scope(ScopeEvent::new(
                BaseEvent::builder().name("typed-scope").build(),
                ScopeCategory::Start,
                Vec::new(),
                category,
                None,
            ));
            let original_profile = CategoryProfile::builder()
                .subtype("person@example.com")
                .build();
            let sanitized = callback(
                Arc::new(event),
                EventSanitizeFields {
                    data: Some(json!({"content": "person@example.com"})),
                    category_profile: Some(original_profile.clone()),
                    metadata: Some(json!({"owner": "person@example.com"})),
                },
            )
            .await
            .unwrap();

            assert_eq!(sanitized.data.unwrap()["content"], "person@example.com");
            assert_eq!(sanitized.category_profile.unwrap(), original_profile);
            assert_eq!(sanitized.metadata.unwrap()["owner"], expected_owner);
        }
    }
}

#[tokio::test]
async fn event_sanitizer_discards_category_profile_when_sanitization_fails() {
    let backend = crate::builtin::CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "regex_replace".into(),
            pattern: Some("person@example\\.com".into()),
            replacement: Some("[REDACTED]".into()),
            ..BuiltinBackendConfig::default()
        },
        None,
    )
    .unwrap();
    let callback = crate::builtin::event_sanitize_callback(backend);
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder().name("mark").build(),
        None,
        None,
    ));
    let sanitized = callback(
        Arc::new(event),
        EventSanitizeFields {
            data: None,
            category_profile: Some(CategoryProfile {
                extra: BTreeMap::from([(
                    "annotated_request".to_string(),
                    json!("invalid annotation"),
                )]),
                ..CategoryProfile::default()
            }),
            metadata: None,
        },
    )
    .await
    .unwrap();

    assert!(sanitized.category_profile.is_none());
}

#[test]
fn validate_rejects_config_with_no_enabled_surfaces() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let report = test_validate_static_plugin_config(&plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "builtin": {
            "action": "remove"
        },
        "input": false,
        "output": false,
        "mark": false,
        "tool_input": false,
        "tool_output": false,
    })));

    assert!(report.diagnostics.iter().any(|diag| {
        diag.code == "pii_redaction.unsupported_value"
            && diag
                .message
                .contains("at least one redaction surface must be enabled")
    }));
}

#[test]
fn validate_allows_documented_policy_unknown_component_field() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let report = test_validate_static_plugin_config(&plugin_config(json!({
        "mode": "builtin",
        "tool_input": true,
        "tool_output": false,
        "input": false,
        "output": false,
        "builtin": {
            "action": "remove"
        },
        "policy": {
            "unknown_component": "warn",
            "unknown_field": "warn",
            "unsupported_value": "error"
        }
    })));

    assert!(!report.diagnostics.iter().any(|diag| {
        diag.field.as_deref() == Some("policy.unknown_component")
            && diag.code == "pii_redaction.unknown_field"
    }));
}

#[test]
fn validate_rejects_unsupported_config_version() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let report = test_validate_static_plugin_config(&plugin_config(json!({
        "version": 2,
        "mode": "builtin",
        "tool_input": true,
        "input": false,
        "output": false,
        "tool_output": false,
        "builtin": {
            "action": "remove"
        }
    })));

    assert!(report.diagnostics.iter().any(|diag| {
        diag.field.as_deref() == Some("version")
            && diag.code == "pii_redaction.unsupported_config_version"
            && diag.message.contains("version 2 is unsupported")
    }));
}

#[test]
fn validate_rejects_local_section_outside_local_mode() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let report = test_validate_static_plugin_config(&plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "builtin": {
            "action": "remove"
        },
        "local": {
            "backend": "future-local-model"
        }
    })));

    assert!(report.diagnostics.iter().any(|diag| {
        diag.field.as_deref() == Some("local") && diag.message.contains("mode = 'local_model'")
    }));
}

#[test]
fn validate_rejects_builtin_mode_without_builtin_section() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let report = test_validate_static_plugin_config(&plugin_config(json!({
        "mode": "builtin"
    })));

    assert!(report.diagnostics.iter().any(|diag| {
        diag.field.as_deref() == Some("builtin")
            && diag.message.contains("required when mode = 'builtin'")
    }));
}

#[test]
fn validate_allows_llm_surfaces_without_codec() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let report = test_validate_static_plugin_config(&plugin_config(json!({
        "mode": "builtin",
        "builtin": {
            "action": "remove",
            "target_paths": ["/message"]
        },
        "input": true,
        "output": false,
    })));

    assert!(report.diagnostics.is_empty(), "{report:?}");
}

#[test]
fn validate_rejects_ambiguous_gemini_codec_name() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let report = test_validate_static_plugin_config(&plugin_config(json!({
        "mode": "builtin",
        "codec": "gemini",
        "input": true,
        "output": true,
        "builtin": {
            "action": "regex_replace",
            "pattern": "sk-[A-Za-z0-9_-]+",
            "replacement": "[REDACTED]",
            "target_paths": ["/messages/0/content"]
        }
    })));

    assert!(report.diagnostics.iter().any(|diag| {
        diag.field.as_deref() == Some("codec")
            && diag.message.contains("gemini_generate_content")
            && !diag.message.contains("gemini,")
            && !diag.message.ends_with("gemini")
    }));
}

#[test]
fn validate_rejects_regex_replace_without_pattern() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let report = test_validate_static_plugin_config(&plugin_config(json!({
        "mode": "builtin",
        "builtin": {
            "action": "regex_replace"
        }
    })));

    assert!(report.diagnostics.iter().any(|diag| {
        diag.field.as_deref() == Some("builtin.pattern")
            && diag
                .message
                .contains("required when builtin.action = 'regex_replace'")
    }));
}

#[test]
fn validate_rejects_invalid_builtin_pattern_regex() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let report = test_validate_static_plugin_config(&plugin_config(json!({
        "mode": "builtin",
        "builtin": {
            "action": "regex_replace",
            "pattern": "[unterminated"
        }
    })));

    assert!(report.diagnostics.iter().any(|diag| {
        diag.field.as_deref() == Some("builtin.pattern")
            && diag.message.contains("invalid builtin matcher regex")
    }));
}

#[test]
fn validate_rejects_malformed_builtin_target_paths() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let report = test_validate_static_plugin_config(&plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "builtin": {
            "action": "remove",
            "target_paths": [
                "messages/0/content",
                "/messages/~2content",
                "/messages/trailing~"
            ]
        }
    })));

    for index in 0..3 {
        let expected_field = format!("builtin.target_paths[{index}]");
        assert!(report.diagnostics.iter().any(|diagnostic| {
            diagnostic.field.as_deref() == Some(expected_field.as_str())
                && diagnostic.message.contains("RFC 6901")
        }));
    }
}

#[test]
fn validate_accepts_valid_builtin_target_paths() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let report = test_validate_static_plugin_config(&plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "builtin": {
            "action": "remove",
            "target_paths": [
                "",
                "/",
                "//empty-segment",
                "/messages/0/content",
                "/metadata/~0owner",
                "/metadata/a~1b"
            ]
        }
    })));

    assert!(!report.has_errors(), "{:#?}", report.diagnostics);
}

#[test]
fn validate_builtin_target_path_globs_as_json_pointers() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let report = test_validate_static_plugin_config(&plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "builtin": {
            "action": "remove",
            "target_path_globs": [
                "/messages/*/content",
                "/output/*/content/*/text",
                "/metadata/a~1b",
                "/messages/**/text",
                "/**"
            ]
        }
    })));
    assert!(!report.has_errors(), "{:#?}", report.diagnostics);

    let report = test_validate_static_plugin_config(&plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "builtin": {
            "action": "remove",
            "target_path_globs": ["messages/*/content", "/messages/~2content"]
        }
    })));
    for index in 0..2 {
        let expected_field = format!("builtin.target_path_globs[{index}]");
        assert!(report.diagnostics.iter().any(|diagnostic| {
            diagnostic.field.as_deref() == Some(expected_field.as_str())
                && diagnostic.message.contains("RFC 6901")
        }));
    }
}

#[test]
fn profile_validation_reports_malformed_target_path_index() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let report = test_validate_static_plugin_config(&plugin_config(json!({
        "codec": "openai_chat",
        "profiles": [{
            "mode": "builtin",
            "builtin": {
                "action": "remove",
                "target_paths": ["/messages/0/content", "message"]
            }
        }]
    })));

    assert!(report.diagnostics.iter().any(|diagnostic| {
        diagnostic.field.as_deref() == Some("profiles[0].builtin.target_paths[1]")
            && diagnostic.message.contains("RFC 6901")
    }));
}

#[test]
fn activation_rejects_malformed_target_path_when_diagnostic_is_downgraded() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    let activation =
        futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
            "mode": "builtin",
            "codec": "openai_chat",
            "builtin": {
                "action": "remove",
                "target_paths": ["messages/0/content"]
            },
            "policy": {
                "unsupported_value": "warn"
            }
        }))));

    let error = activation.expect_err("malformed target path must fail plugin activation");
    assert!(error.to_string().contains("builtin.target_paths[0]"));
}

#[test]
fn preset_does_not_bypass_malformed_target_path_validation() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let config = json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "builtin": {
            "preset": "trajectory_context",
            "target_paths": ["messages/0/content"]
        },
        "policy": {
            "unsupported_value": "warn"
        }
    });
    let report = test_validate_static_plugin_config(&plugin_config(config.clone()));
    assert!(report.diagnostics.iter().any(|diagnostic| {
        diagnostic.field.as_deref() == Some("builtin.target_paths[0]")
            && diagnostic.message.contains("RFC 6901")
    }));

    setup_isolated_thread();
    let activation =
        futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(config)));
    let error = activation.expect_err("preset must not bypass malformed target path validation");
    assert!(error.to_string().contains("builtin.target_paths[0]"));
}

#[test]
fn validate_rejects_mask_with_empty_mask_char() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let report = test_validate_static_plugin_config(&plugin_config(json!({
        "mode": "builtin",
        "builtin": {
            "action": "mask",
            "mask_char": ""
        }
    })));

    assert!(report.diagnostics.iter().any(|diag| {
        diag.field.as_deref() == Some("builtin.mask_char")
            && diag.message.contains("must not be empty")
    }));
}

#[test]
fn validate_rejects_builtin_detector_and_pattern_together() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let report = test_validate_static_plugin_config(&plugin_config(json!({
        "mode": "builtin",
        "builtin": {
            "action": "mask",
            "pattern": "secret",
            "detector": "email"
        }
    })));

    assert!(report.diagnostics.iter().any(|diag| {
        diag.field.as_deref() == Some("builtin.detector")
            && diag.message.contains("cannot both be set")
    }));
}

#[test]
fn validate_rejects_unknown_builtin_detector() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let report = test_validate_static_plugin_config(&plugin_config(json!({
        "mode": "builtin",
        "builtin": {
            "action": "mask",
            "detector": "ssn-ish"
        }
    })));

    assert!(report.diagnostics.iter().any(|diag| {
        diag.field.as_deref() == Some("builtin.detector")
            && diag.message.contains("supported built-in detector presets")
    }));
}

#[test]
fn local_backend_provider_is_invoked_for_local_model_mode() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let called = Arc::new(AtomicBool::new(false));
    let called_inner = Arc::clone(&called);
    register_local_backend_provider(Arc::new(
        move |config, _ctx: &mut dyn nemo_relay_plugin_host::PluginRegistrationContext| {
            called_inner.store(true, Ordering::SeqCst);
            assert_eq!(config.mode, "local_model");
            Ok(())
        },
    ))
    .unwrap();

    let plugin = PiiRedactionPlugin;
    let mut ctx = HostPluginRegistrationContext::with_namespace("test::");
    let config = json!({
        "mode": "local_model",
        "tool_input": true,
    });
    let Json::Object(config) = config else {
        panic!("component config must be object");
    };

    futures::executor::block_on(plugin.register(&config, &mut ctx)).unwrap();

    assert!(called.load(Ordering::SeqCst));
}

#[test]
fn local_backend_reports_missing_and_failed_provider_initialization() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();

    let plugin = PiiRedactionPlugin;
    let config = json!({"mode": "local_model"});
    let Json::Object(config) = config else {
        panic!("component config must be object");
    };
    let mut ctx = HostPluginRegistrationContext::with_namespace("missing::");
    let missing = futures::executor::block_on(plugin.register(&config, &mut ctx))
        .expect_err("missing local provider should fail registration");
    assert!(missing.to_string().contains("unavailable"));

    register_local_backend_provider(Arc::new(|_, _| {
        Err(PluginError::RegistrationFailed(
            "provider initialization failed".into(),
        ))
    }))
    .unwrap();
    let mut ctx = HostPluginRegistrationContext::with_namespace("failed::");
    let failed = futures::executor::block_on(plugin.register(&config, &mut ctx))
        .expect_err("failed local provider should fail registration");
    assert!(
        failed
            .to_string()
            .contains("provider initialization failed")
    );
}

#[test]
fn targeted_request_prefers_active_codec_when_provider_fields_overlap() {
    let rule = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "redact".into(),
            pattern: Some("private-fixture-text".into()),
            target_paths: vec!["/messages/0/content".into()],
            ..Default::default()
        },
        Some("openai_chat".into()),
    )
    .unwrap();
    let sanitize = crate::builtin::targeted_request(Some(rule), None).unwrap();
    let request = LlmRequest {
        headers: Default::default(),
        content: json!({
            "model": "fixture",
            "messages": [{"role": "user", "content": "private-fixture-text"}],
            "system": "OpenAI-compatible provider extension",
        }),
    };
    let active = LlmSanitizeRequestContext::for_request_codec(Some(Arc::new(OpenAIChatCodec)));
    let edited = futures::executor::block_on(sanitize(request.clone(), active))
        .unwrap()
        .expect("the active OpenAI codec owns this shape");
    assert_eq!(edited.content["messages"][0]["content"], "[REDACTED]");
    assert_eq!(edited.content["system"], request.content["system"]);
    assert!(
        futures::executor::block_on(sanitize(request, LlmSanitizeRequestContext::default()))
            .unwrap()
            .is_none(),
        "an overlapping shape must not acquire coverage through the fallback"
    );
}

#[test]
fn request_redaction_omits_only_the_gateway_turn_prompt_projection() {
    use nemo_relay_runtime::api::scope::gateway::push_scope_with_request_prompt;

    let _guard = crate::test_mutex().lock().unwrap();
    let target = |document| {
        json!({"profiles": [{
            "mode": "targeted", "builtin": {"action": "redact", "pattern": "prompt"},
            "targets": [{"document": document, "globs": ["/**"]}]
        }]})
    };
    let builtin = |input| {
        json!({
            "mode": "builtin", "input": input,
            "builtin": {"pattern": "prompt", "target_path_globs": ["/messages/*/content"]}
        })
    };
    for (policy, expected_generated_prompt) in [
        (target("llm.request.normalized"), None),
        (target("llm.request.provider"), None),
        (target("llm.response.provider"), Some("generated prompt")),
        (builtin(true), None),
        (builtin(false), Some("generated prompt")),
    ] {
        reset_runtime();
        setup_isolated_thread();
        futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(
            policy.clone(),
        )))
        .unwrap();

        let subscriber = "targeted-gateway-prompt-projection";
        let events = capture_events(subscriber);
        let metadata = json!({
            "nemo_relay_scope_role": "turn",
            "turn_source": "gateway_request"
        });
        let implicit = push_scope_with_request_prompt(
            PushScopeParams::builder()
                .name("claude-code-turn")
                .scope_type(ScopeType::Custom)
                .input(json!({"prompt": "generated prompt"}))
                .metadata(metadata.clone())
                .build(),
        )
        .unwrap();
        pop_scope(
            PopScopeParams::builder()
                .handle_uuid(&implicit.uuid)
                .build(),
        )
        .unwrap();

        // Matching metadata alone cannot cause omission of independently sourced scope data.
        let explicit = push_scope(
            PushScopeParams::builder()
                .name("claude-code-turn")
                .scope_type(ScopeType::Custom)
                .input(json!({"prompt": "explicit prompt"}))
                .metadata(metadata.clone())
                .build(),
        )
        .unwrap();
        pop_scope(
            PopScopeParams::builder()
                .handle_uuid(&explicit.uuid)
                .build(),
        )
        .unwrap();

        let captured = captured_events_snapshot(&events);
        let starts: Vec<_> = captured
            .iter()
            .filter(|event| event.scope_category() == Some(ScopeCategory::Start))
            .collect();
        assert_eq!(starts.len(), 2);
        assert_eq!(
            starts[0].data().and_then(|data| data["prompt"].as_str()),
            expected_generated_prompt,
            "{policy}"
        );
        assert_eq!(
            starts[0].metadata().unwrap()["turn_source"],
            "gateway_request"
        );
        assert_eq!(starts[1].data().unwrap()["prompt"], "explicit prompt");
        assert_eq!(captured.len(), 4, "both scope pairs must stay observable");
        deregister_subscriber(subscriber).unwrap();
        test_close_plugin_host().unwrap();
    }
}

#[test]
fn prompt_profile_redacts_claude_hook_turn_start_before_subscriber_delivery() {
    let _guard = crate::test_mutex().lock().unwrap();
    for include_prompt_profile in [false, true] {
        reset_runtime();
        setup_isolated_thread();

        let mut profiles = vec![json!({
            "mode": "targeted",
            "builtin": {"action": "redact", "pattern": "FAKE-SECRET-[0-9]+"},
            "targets": [
                {
                    "document": "llm.response.normalized",
                    "globs": ["/message/**", "/reasoning_parts/*/text", "/tool_calls/**"]
                },
                {"document": "llm.request.normalized", "globs": ["/messages/**"]}
            ]
        })];
        if include_prompt_profile {
            profiles.push(json!({
                "mode": "builtin",
                "builtin": {
                    "action": "redact",
                    "pattern": "FAKE-SECRET-[0-9]+",
                    "target_paths": ["/prompt"]
                }
            }));
        }
        futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(
            json!({"profiles": profiles}),
        )))
        .unwrap();

        let subscriber = "claude-hook-prompt-redaction";
        let events = capture_events(subscriber);
        let hook_payload = json!({
            "hook_event_name": "UserPromptSubmit",
            "session_id": "session-1",
            "prompt": "my account is FAKE-SECRET-61"
        });
        let scope = push_scope(
            PushScopeParams::builder()
                .name("claude-code-turn")
                .scope_type(ScopeType::Custom)
                .input(hook_payload.clone())
                .metadata(json!({
                    "nemo_relay_scope_role": "turn",
                    "turn_source": "user_prompt"
                }))
                .build(),
        )
        .unwrap();
        pop_scope(PopScopeParams::builder().handle_uuid(&scope.uuid).build()).unwrap();

        let captured = captured_events_snapshot(&events);
        let start = captured
            .iter()
            .find(|event| event.scope_category() == Some(ScopeCategory::Start))
            .expect("the subscriber receives the turn-start event");
        let mut expected = hook_payload.clone();
        if include_prompt_profile {
            expected["prompt"] = json!("my account is [REDACTED]");
        }
        assert_eq!(start.data(), Some(&expected));

        deregister_subscriber(subscriber).unwrap();
        test_close_plugin_host().unwrap();
    }
}

#[test]
fn builtin_backend_sanitizes_mark_and_generic_scope_observability_fields() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": true,
        "output": true,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "regex_replace",
            "pattern": "person@example\\.com",
            "replacement": "[REDACTED]"
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-event-fields");
    event(
        EmitMarkEventParams::builder()
            .name("sensitive-mark")
            .data(json!({"email": "person@example.com"}))
            .metadata(json!({"owner": "person@example.com"}))
            .build(),
    )
    .unwrap();
    let scope = push_scope(
        PushScopeParams::builder()
            .name("sensitive-scope")
            .scope_type(ScopeType::Custom)
            .input(json!({"email": "person@example.com"}))
            .metadata(json!({"owner": "person@example.com"}))
            .build(),
    )
    .unwrap();
    pop_scope(
        PopScopeParams::builder()
            .handle_uuid(&scope.uuid)
            .output(json!({"email": "person@example.com"}))
            .metadata(json!({"reviewer": "person@example.com"}))
            .build(),
    )
    .unwrap();

    let captured = captured_events_snapshot(&events);
    let mark = captured
        .iter()
        .find(|event| event.name() == "sensitive-mark")
        .unwrap();
    assert_eq!(mark.data().unwrap()["email"], "[REDACTED]");
    assert_eq!(mark.metadata().unwrap()["owner"], "[REDACTED]");
    let start = captured
        .iter()
        .find(|event| {
            event.name() == "sensitive-scope"
                && event.scope_category() == Some(ScopeCategory::Start)
        })
        .unwrap();
    assert_eq!(start.data().unwrap()["email"], "[REDACTED]");
    assert_eq!(start.metadata().unwrap()["owner"], "[REDACTED]");
    let end = captured
        .iter()
        .find(|event| {
            event.name() == "sensitive-scope" && event.scope_category() == Some(ScopeCategory::End)
        })
        .unwrap();
    assert_eq!(end.data().unwrap()["email"], "[REDACTED]");
    assert_eq!(end.metadata().unwrap()["owner"], "[REDACTED]");
    assert_eq!(end.metadata().unwrap()["reviewer"], "[REDACTED]");

    deregister_subscriber("pii-redaction-event-fields").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn mark_false_preserves_mark_fields() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": true,
        "output": false,
        "mark": false,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "regex_replace",
            "pattern": "person@example\\.com",
            "replacement": "[REDACTED]"
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-mark-opt-out");
    event(
        EmitMarkEventParams::builder()
            .name("raw-mark")
            .data(json!({"email": "person@example.com"}))
            .build(),
    )
    .unwrap();
    let captured = captured_events_snapshot(&events);
    assert_eq!(captured[0].data().unwrap()["email"], "person@example.com");

    deregister_subscriber("pii-redaction-mark-opt-out").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn sanitized_trajectory_content_never_reaches_subscribers_or_exporters() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "codec": "openai_chat",
        "profiles": [
            {
                "mode": "builtin",
                "priority": 80,
                "builtin": {
                    "preset": "trajectory_context"
                }
            },
            {
                "mode": "builtin",
                "priority": 90,
                "builtin": {"action": "redact", "detector": "email"}
            }
        ]
    }))))
    .unwrap();

    let captured = capture_events("pii-regression-subscriber");
    let output = tempfile::tempdir().unwrap();
    let atof = nemo_relay_plugin_host::exporter::atof(
        AtofExporterConfig::new()
            .with_output_directory(output.path())
            .with_filename("events.jsonl"),
    )
    .unwrap();
    atof.register("pii-regression-atof").unwrap();
    let atif = nemo_relay_plugin_host::exporter::atif(
        "pii-regression".into(),
        AtifAgentInfo {
            name: "test-agent".into(),
            version: "1".into(),
            model_name: None,
            tool_definitions: None,
            extra: None,
        },
    );
    register_subscriber("pii-regression-atif", atif.subscriber()).unwrap();

    let otel_exporter = InMemorySpanExporterBuilder::new().build();
    let otel_provider = SdkTracerProvider::builder()
        .with_simple_exporter(otel_exporter.clone())
        .build();
    let otel = nemo_relay_plugin_host::exporter::opentelemetry_from_provider(
        otel_provider,
        "pii-regression",
    );
    otel.register("pii-regression-otel").unwrap();

    let genai_exporter = InMemorySpanExporterBuilder::new().build();
    let genai_provider = SdkTracerProvider::builder()
        .with_simple_exporter(genai_exporter.clone())
        .build();
    let genai = nemo_relay_plugin_host::exporter::opentelemetry_from_provider_with_type(
        genai_provider,
        "pii-regression",
        OpenTelemetryType::GenAi,
    );
    genai.register("pii-regression-genai").unwrap();

    let openinference_exporter = InMemorySpanExporterBuilder::new().build();
    let openinference_provider = SdkTracerProvider::builder()
        .with_simple_exporter(openinference_exporter.clone())
        .build();
    let openinference = nemo_relay_plugin_host::exporter::opentelemetry_from_provider_with_type(
        openinference_provider,
        "pii-regression",
        OpenTelemetryType::OpenInference,
    );
    openinference
        .register("pii-regression-openinference")
        .unwrap();

    let raw_pii = "person@example.com";
    let raw_context = "private trajectory context canary";
    let scope_metadata = json!({
        "nemo_relay_scope_role": "session",
        "agent_kind": "hermes",
        "hook_event_name": "SessionStart",
        "gateway_config_profile": "development",
        "gateway_mode": "passthrough",
        "turn_source": "user_prompt",
        "harness": "hermes",
        "source": "hook",
        "identity_quality": "native",
        "gateway_path": "responses",
        "llm_correlation_status": "matched",
        "llm_correlation_source": "provider",
        "tool_correlation_status": "matched",
        "tool_correlation_source": "provider",
        "otel.status_code": "OK",
        "fidelity_source": "provider",
        "provider_payload_exact": true,
        "session_owner": raw_pii
    });
    let agent = push_scope(
        PushScopeParams::builder()
            .name("hermes-agent")
            .scope_type(ScopeType::Agent)
            .input(json!({"prompt": raw_context, "request_id": "request-1"}))
            .metadata(scope_metadata.clone())
            .build(),
    )
    .unwrap();
    let raw_request = LlmRequest {
        headers: [("authorization".into(), json!(raw_pii))]
            .into_iter()
            .collect(),
        content: json!({
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": raw_context}],
            "temperature": 0.25
        }),
    };
    let raw_response = json!({
        "id": "chatcmpl-private",
        "model": "gpt-4o-mini",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": raw_context},
            "finish_reason": "stop"
        }],
        "usage": {
            "prompt_tokens": 7,
            "completion_tokens": 3,
            "total_tokens": 10,
            "cost": {
                "total": 0.01,
                "currency": "USD",
                "source": "provider_reported"
            }
        }
    });
    let provider_request = Arc::new(Mutex::new(None));
    let captured_provider_request = Arc::clone(&provider_request);
    let provider_response = raw_response.clone();
    let provider: LlmExecutionNextFn = Arc::new(move |request| {
        *captured_provider_request.lock().unwrap() = Some(request);
        let response = provider_response.clone();
        Box::pin(async move { Ok(response) })
    });
    let caller_response = futures::executor::block_on(async {
        let caller_response = llm_call_execute(
            LlmCallExecuteParams::builder()
                .name("openai")
                .request(raw_request.clone())
                .func(provider)
                .codec(Arc::new(OpenAIChatCodec))
                .response_codec(Arc::new(OpenAIChatCodec))
                .build(),
        )
        .await
        .unwrap();
        tool_call_execute(
            ToolCallExecuteParams::builder()
                .name("lookup")
                .args(json!({"query": raw_context, "owner": raw_pii}))
                .func(Arc::new(move |_args| {
                    Box::pin(async move {
                        Ok(ToolExecutionResult::new(json!({
                            "result": raw_context,
                            "owner": raw_pii
                        })))
                    })
                }))
                .build(),
        )
        .await
        .unwrap();
        caller_response
    });
    assert_eq!(caller_response, raw_response);
    let provider_request = provider_request.lock().unwrap();
    let provider_request = provider_request
        .as_ref()
        .expect("provider request captured");
    assert_eq!(provider_request.content, raw_request.content);
    for (key, value) in &raw_request.headers {
        assert_eq!(provider_request.headers.get(key), Some(value));
    }
    event(
        EmitMarkEventParams::builder()
            .name("hermes.checkpoint")
            .data(json!({"content": raw_context, "email": raw_pii, "score": 0.95}))
            .metadata(json!({"reviewer": raw_pii}))
            .severity(LogSeverity::Warn)
            .build(),
    )
    .unwrap();
    pop_scope(
        PopScopeParams::builder()
            .handle_uuid(&agent.uuid)
            .output(json!({"answer": raw_context}))
            .metadata(json!({"approver": raw_pii}))
            .build(),
    )
    .unwrap();

    crate::api::subscriber::flush_subscribers().unwrap();
    atof.force_flush().unwrap();
    let trajectory = atif.export().unwrap();
    otel.force_flush().unwrap();
    genai.force_flush().unwrap();
    openinference.force_flush().unwrap();

    let subscriber_json = serde_json::to_string(&captured_events_snapshot(&captured)).unwrap();
    let atof_json = std::fs::read_to_string(atof.path().expect("file sink path")).unwrap();
    let atif_json = serde_json::to_string(&trajectory).unwrap();
    let otel_debug = format!("{:?}", otel_exporter.get_finished_spans().unwrap());
    let genai_debug = format!("{:?}", genai_exporter.get_finished_spans().unwrap());
    assert_redacted_genai_tool_span(&genai_exporter.get_finished_spans().unwrap());
    let openinference_debug = format!("{:?}", openinference_exporter.get_finished_spans().unwrap());
    for (surface, output) in [
        ("subscriber", subscriber_json),
        ("ATOF", atof_json),
        ("ATIF", atif_json),
        ("OpenTelemetry", otel_debug),
        ("GenAI OpenTelemetry", genai_debug.clone()),
        ("OpenInference", openinference_debug),
    ] {
        assert!(
            !output.contains(raw_pii),
            "raw PII leaked through {surface}: {output}"
        );
        assert!(
            !output.contains(raw_context),
            "trajectory context leaked through {surface}: {output}"
        );
    }
    assert!(
        genai_debug.contains("gen_ai.operation.name"),
        "{genai_debug}"
    );
    assert!(genai_debug.contains("gpt-4o-mini"), "{genai_debug}");
    assert!(
        genai_debug.contains("gen_ai.usage.input_tokens"),
        "{genai_debug}"
    );

    let captured = captured_events_snapshot(&captured);
    let agent_start = captured
        .iter()
        .find(|event| {
            event.name() == "hermes-agent" && event.scope_category() == Some(ScopeCategory::Start)
        })
        .unwrap();
    let agent_end = captured
        .iter()
        .find(|event| {
            event.name() == "hermes-agent" && event.scope_category() == Some(ScopeCategory::End)
        })
        .unwrap();
    assert_eq!(agent_start.uuid(), agent_end.uuid());
    assert_eq!(agent_start.data(), Some(&json!({})));
    assert_eq!(
        agent_start.metadata(),
        Some(&json!({"otel.status_code": "OK"}))
    );
    let custom_mark = captured
        .iter()
        .find(|event| event.name() == "hermes.checkpoint")
        .unwrap();
    assert_eq!(custom_mark.parent_uuid(), Some(agent_start.uuid()));
    assert_eq!(custom_mark.data(), Some(&json!({})));
    assert_eq!(
        custom_mark.metadata().unwrap(),
        &json!({LOG_SEVERITY_METADATA_KEY: "warn"})
    );

    deregister_subscriber("pii-regression-subscriber").unwrap();
    atof.deregister("pii-regression-atof").unwrap();
    deregister_subscriber("pii-regression-atif").unwrap();
    otel.deregister("pii-regression-otel").unwrap();
    genai.deregister("pii-regression-genai").unwrap();
    openinference
        .deregister("pii-regression-openinference")
        .unwrap();
    test_close_plugin_host().unwrap();
}

fn assert_redacted_genai_tool_span(genai_spans: &[opentelemetry_sdk::trace::SpanData]) {
    let tool_span = genai_spans
        .iter()
        .find(|span| span.name == "execute_tool lookup")
        .expect("sanitized tool span retains its identity");
    for key in ["gen_ai.tool.call.arguments", "gen_ai.tool.call.result"] {
        let value = tool_span
            .attributes
            .iter()
            .find(|attribute| attribute.key.as_str() == key)
            .expect("tool content is projected by default after sanitization");
        assert_eq!(value.value.to_string(), "{}");
    }
    assert!(genai_spans.iter().any(|span| {
        span.name == "invoke_agent hermes-agent"
            && span.span_context.span_id() == tool_span.parent_span_id
    }));
}

#[tokio::test]
async fn trajectory_preset_sanitizes_stream_finalization_without_changing_client_chunks() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "codec": "openai_chat",
        "profiles": [{
            "mode": "builtin",
            "builtin": {"preset": "trajectory_context"}
        }]
    })))
    .await
    .unwrap();

    let events = capture_events("pii-trajectory-stream");
    let raw_delta = "private streaming delta";
    let provider: LlmStreamExecutionNextFn = Arc::new(move |_request| {
        Box::pin(async move {
            Ok(LlmJsonStream::new(futures::stream::iter(vec![Ok(json!({
                "id": "chatcmpl-stream",
                "object": "chat.completion.chunk",
                "model": "gpt-4o-mini",
                "choices": [{"index": 0, "delta": {"content": raw_delta}, "finish_reason": null}]
            }))])))
        })
    });
    let request_codec: Arc<dyn LlmCodec> = Arc::new(OpenAIChatCodec);
    let response_codec: Arc<dyn LlmResponseCodec> = Arc::new(OpenAIChatCodec);
    let mut stream = llm_stream_call_execute(
        LlmStreamCallExecuteParams::builder()
            .name("openai")
            .request(LlmRequest {
                headers: serde_json::Map::new(),
                content: json!({
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "private stream prompt"}]
                }),
            })
            .func(provider)
            .collector(Box::new(|_| Ok(())))
            .finalizer(Box::new(|| {
                json!({
                    "id": "chatcmpl-stream",
                    "model": "gpt-4o-mini",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "private final answer"},
                        "finish_reason": "stop"
                    }],
                    "usage": {"prompt_tokens": 8, "completion_tokens": 3, "total_tokens": 11}
                })
            }))
            .codec(request_codec)
            .response_codec(response_codec)
            .build(),
    )
    .await
    .unwrap();

    let chunk = stream.next().await.unwrap().unwrap();
    assert_eq!(chunk["choices"][0]["delta"]["content"], raw_delta);
    assert!(stream.next().await.is_none());

    let captured = captured_events_snapshot(&events);
    let start = captured
        .iter()
        .find(|event| event.scope_category() == Some(ScopeCategory::Start))
        .unwrap();
    let start_input = start.input().unwrap();
    assert_eq!(start_input["headers"], json!({}));
    assert_eq!(
        start_input["content"]["messages"][0]["content"],
        "[REDACTED]"
    );
    let annotated_request = start
        .category_profile()
        .and_then(|profile| profile.annotated_request.as_deref())
        .unwrap();
    assert_eq!(
        annotated_request.last_user_message(),
        Some("[REDACTED]".into())
    );
    let chunk_mark = captured
        .iter()
        .find(|event| event.name() == "llm.chunk")
        .unwrap();
    assert_eq!(chunk_mark.data(), Some(&json!({})));
    assert!(!chunk_mark.to_json_string().unwrap().contains(raw_delta));
    let end = captured
        .iter()
        .find(|event| event.scope_category() == Some(ScopeCategory::End))
        .unwrap();
    let end_output = end.output().unwrap();
    assert_eq!(end_output["choices"].as_array().map(Vec::len), Some(1));
    assert_eq!(end_output["choices"][0]["message"]["content"], "[REDACTED]");
    assert_eq!(end_output["choices"][0]["finish_reason"], "stop");
    assert_eq!(end_output["usage"]["total_tokens"], 11);
    let annotated_response = end
        .category_profile()
        .and_then(|profile| profile.annotated_response.as_deref())
        .unwrap();
    assert_eq!(
        annotated_response.response_text(),
        Some("[REDACTED]".into())
    );
    assert_eq!(
        annotated_response.usage.as_ref().unwrap().total_tokens,
        Some(11)
    );

    deregister_subscriber("pii-trajectory-stream").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn normalized_chat_stream_redaction_keeps_custom_and_function_arguments_in_their_slots() {
    use nemo_relay_codecs::openai_chat::OpenAIChatStreamingCodec;
    use nemo_relay_types::codec::streaming::StreamingCodec;

    let rule = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "regex_replace".into(),
            pattern: Some("SECRET".into()),
            replacement: Some("safe".into()),
            target_path_globs: vec!["/tool_calls/*/arguments/**".into()],
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let sanitize = crate::builtin::targeted_response(Some(rule), None).unwrap();
    for (input, query) in [("public", "SECRET"), ("SECRET", "public")] {
        let codec = OpenAIChatStreamingCodec::new();
        let mut collect = codec.collector();
        let finalize = codec.finalizer();
        collect(json!({"choices": [{"index": 0, "delta": {"tool_calls": [
            {"index": 0, "id": "a", "type": "custom", "custom": {"name": "exec", "input": input}},
            {"index": 1, "id": "b", "type": "function", "function": {
                "name": "lookup", "arguments": json!({"query": query}).to_string()
            }}
        ]}, "finish_reason": "tool_calls"}]}))
        .unwrap();
        let original = finalize();
        let context =
            LlmSanitizeResponseContext::for_response_codec(Some(Arc::new(OpenAIChatCodec)));
        let recorded = sanitize(original.clone(), context).await.unwrap();
        let mut expected = original;
        let calls = &mut expected["choices"][0]["message"]["tool_calls"];
        if input == "SECRET" {
            calls[0]["custom"]["input"] = json!("safe");
        } else {
            calls[1]["function"]["arguments"] = json!(r#"{"query":"safe"}"#);
        }
        assert_eq!(recorded, Some(expected));
    }
}

#[tokio::test]
async fn normalized_paths_use_the_active_codec_for_stream_finalization() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_responses",
        "input": false,
        "output": true,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "regex_replace",
            "pattern": "sk-[A-Za-z0-9_-]+",
            "replacement": "[REDACTED]",
            "target_paths": ["/message"]
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-active-codec-stream-finalization");
    let provider: LlmStreamExecutionNextFn = Arc::new(move |_request| {
        Box::pin(async move {
            Ok(LlmJsonStream::new(futures::stream::iter(vec![Ok(json!({
                "id": "chatcmpl-stream",
                "object": "chat.completion.chunk",
                "choices": [{"index": 0, "delta": {"content": "sk-client-visible"}}]
            }))])))
        })
    });
    let request_codec: Arc<dyn LlmCodec> = Arc::new(OpenAIChatCodec);
    let response_codec: Arc<dyn LlmResponseCodec> = Arc::new(OpenAIChatCodec);
    let mut stream = llm_stream_call_execute(
        LlmStreamCallExecuteParams::builder()
            .name("openai")
            .request(LlmRequest {
                headers: serde_json::Map::new(),
                content: json!({"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello"}]}),
            })
            .func(provider)
            .collector(Box::new(|_| Ok(())))
            .finalizer(Box::new(|| {
                json!({
                    "id": "chatcmpl-stream",
                    "model": "gpt-4o-mini",
                    "choices": [{
                        "index": 0,
                        "message": {"role": "assistant", "content": "sk-stream-secret"},
                        "finish_reason": "stop"
                    }]
                })
            }))
            .codec(request_codec)
            .response_codec(response_codec)
            .build(),
    )
    .await
    .unwrap();

    assert_eq!(
        stream.next().await.unwrap().unwrap()["choices"][0]["delta"]["content"],
        json!("sk-client-visible")
    );
    assert!(stream.next().await.is_none());

    let captured = captured_events_snapshot(&events);
    let end = captured
        .iter()
        .find(|event| event.scope_category() == Some(ScopeCategory::End))
        .unwrap();
    assert_eq!(
        end.output().unwrap()["choices"][0]["message"]["content"],
        json!("[REDACTED]")
    );
    assert_eq!(
        end.annotated_response()
            .and_then(|response| response.response_text()),
        Some("[REDACTED]".into())
    );

    deregister_subscriber("pii-active-codec-stream-finalization").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_phone_detector_redacts_overlapping_dates_in_tool_events() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": true,
        "builtin": {"action": "redact", "detector": "phone", "target_paths": ["/value", "/fraction"]}
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-phone-date-overlap");
    let handle = tool_call(
        ToolCallParams::builder()
            .name("synthetic-phone-lookup")
            .args(json!({
                "value": "+44 (2026-12-10) 12",
                "fraction": "2026-12-10T11:17:00.4155550134"
            }))
            .build(),
    )
    .unwrap();
    tool_call_end(
        ToolCallEndParams::builder()
            .handle(&handle)
            .execution_result(
                json!({
                    "value": "2026-12-10T11:17:00+1212 5550134",
                    "fraction": "2026-12-10T11:17:00,4155550134"
                })
                .into(),
            )
            .build(),
    )
    .unwrap();

    let events = captured_events_snapshot(&events);
    deregister_subscriber("pii-redaction-phone-date-overlap").unwrap();
    test_close_plugin_host().unwrap();
    assert_eq!(
        events[0].input(),
        Some(&json!({
            "value": "[REDACTED]",
            "fraction": "2026-12-10T11:17:00.[REDACTED]"
        })),
    );
    assert_eq!(
        events[1].output(),
        Some(&json!({
            "value": "2026-12-10T11:17:00[REDACTED]",
            "fraction": "2026-12-10T11:17:00,[REDACTED]"
        })),
    );
}

#[test]
fn builtin_backend_sanitizes_tool_start_and_end_payloads_with_preorder_targets() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": true,
        "builtin": {
            "action": "regex_replace",
            "pattern": "sk-[A-Za-z0-9_-]+",
            "replacement": "[REDACTED]",
            "target_paths": ["/api_key", "/nested/token", "/result/secret", "/owner", "/reviewer"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-tool-events");
    let handle = tool_call(
        ToolCallParams::builder()
            .name("search")
            .args(json!({
                "api_key": "sk-abc123",
                "nested": {
                    "token": "sk-secret",
                    "note": "leave me"
                }
            }))
            .metadata(json!({"owner": "sk-universal-metadata"}))
            .build(),
    )
    .unwrap();
    tool_call_end(
        ToolCallEndParams::builder()
            .handle(&handle)
            .execution_result(
                json!({
                    "result": {
                        "secret": "sk-final",
                        "public": "ok"
                    }
                })
                .into(),
            )
            .metadata(json!({"reviewer": "sk-universal-metadata"}))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 2);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "api_key": "[REDACTED]",
            "nested": {
                "token": "[REDACTED]",
                "note": "leave me"
            }
        }))
    );
    assert_eq!(
        captured_events[1].output(),
        Some(&json!({
            "result": {
                "secret": "[REDACTED]",
                "public": "ok"
            }
        }))
    );
    assert_eq!(
        captured_events[0].metadata().unwrap()["owner"],
        "[REDACTED]"
    );
    assert_eq!(
        captured_events[1].metadata().unwrap()["reviewer"],
        "[REDACTED]"
    );

    deregister_subscriber("pii-redaction-tool-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_remove_deletes_object_fields_and_nulls_array_or_root_targets() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": true,
        "builtin": {
            "action": "remove",
            "target_paths": ["/secret", "/nested/remove_me", "/items/1", "/result/token"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-remove-events");
    let handle = tool_call(
        ToolCallParams::builder()
            .name("search")
            .args(json!({
                "secret": "abc",
                "nested": {
                    "keep": "yes",
                    "remove_me": "gone"
                },
                "items": ["a", "b", "c"]
            }))
            .build(),
    )
    .unwrap();
    tool_call_end(
        ToolCallEndParams::builder()
            .handle(&handle)
            .execution_result(
                json!({
                    "result": {
                        "token": "drop-me",
                        "public": "ok"
                    }
                })
                .into(),
            )
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 2);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "nested": {
                "keep": "yes"
            },
            "items": ["a", null, "c"]
        }))
    );
    assert_eq!(
        captured_events[1].output(),
        Some(&json!({
            "result": {
                "public": "ok"
            }
        }))
    );

    deregister_subscriber("pii-redaction-remove-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_remove_without_target_paths_is_rejected() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    let config = plugin_config(json!({
        "mode": "builtin",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "remove"
        }
    }));
    let report = test_validate_static_plugin_config(&config);
    assert!(report.diagnostics.iter().any(|diagnostic| {
        diagnostic.field.as_deref() == Some("builtin.target_paths")
            && diagnostic.message.contains("requires at least one")
    }));

    let activation = futures::executor::block_on(test_initialize_plugin_host_exact(config));
    let error = activation.expect_err("unscoped remove must fail plugin activation");
    assert!(error.to_string().contains("requires at least one"));
}

#[test]
fn builtin_remove_deletes_targeted_object_and_array_container_fields() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "remove",
            "target_paths": ["/nested", "/items"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-remove-container-events");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("search")
            .args(json!({
                "nested": {
                    "keep": "yes",
                    "remove_me": "gone"
                },
                "items": ["a", "b", "c"],
                "public": "ok"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "public": "ok"
        }))
    );

    deregister_subscriber("pii-redaction-remove-container-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_redact_replaces_matching_tool_payload_substrings_with_default_token() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "tool_input": true,
        "tool_output": true,
        "input": false,
        "output": false,
        "builtin": {
            "action": "redact",
            "detector": "bearer_token",
            "target_paths": []
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-redact-tool-events");
    let secret = "Bearer sk-demo-secret-123456";
    let handle = tool_call(
        ToolCallParams::builder()
            .name("redact_tool")
            .args(json!({
                "auth": secret,
                "message": format!("primary auth={secret}")
            }))
            .build(),
    )
    .unwrap();
    tool_call_end(
        ToolCallEndParams::builder()
            .handle(&handle)
            .execution_result(
                json!({
                    "result": secret,
                    "nested": {"token": secret}
                })
                .into(),
            )
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(
        captured_events[0].input().unwrap()["auth"],
        json!("[REDACTED]")
    );
    assert_eq!(
        captured_events[0].input().unwrap()["message"],
        json!("primary auth=[REDACTED]")
    );
    assert_eq!(
        captured_events[1].output().unwrap()["result"],
        json!("[REDACTED]")
    );
    assert_eq!(
        captured_events[1].output().unwrap()["nested"]["token"],
        json!("[REDACTED]")
    );

    deregister_subscriber("pii-redaction-redact-tool-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_preserves_configured_prefix_and_suffix() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": true,
        "builtin": {
            "action": "mask",
            "mask_char": "*",
            "unmasked_prefix": 2,
            "unmasked_suffix": 2,
            "target_paths": ["/account", "/result/token"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-mask-events");
    let handle = tool_call(
        ToolCallParams::builder()
            .name("lookup")
            .args(json!({
                "account": "abcdef1234",
                "keep": "unchanged"
            }))
            .build(),
    )
    .unwrap();
    tool_call_end(
        ToolCallEndParams::builder()
            .handle(&handle)
            .execution_result(
                json!({
                    "result": {
                        "token": "9876543210",
                        "public": "ok"
                    }
                })
                .into(),
            )
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 2);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "account": "ab******34",
            "keep": "unchanged"
        }))
    );
    assert_eq!(
        captured_events[1].output(),
        Some(&json!({
            "result": {
                "token": "98******10",
                "public": "ok"
            }
        }))
    );

    deregister_subscriber("pii-redaction-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_with_detector_masks_only_matching_substrings() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "email",
            "mask_char": "*",
            "target_paths": ["/message"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-detector-mask-events");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "message": "Email alice@example.com or bob@example.com",
                "keep": "unchanged"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "message": "Email a****@example.com or b**@example.com",
            "keep": "unchanged"
        }))
    );

    deregister_subscriber("pii-redaction-detector-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_with_email_detector_preserves_domain_by_default() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "email",
            "target_paths": ["/contact"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-email-default-mask-events");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "contact": "alice@example.com",
                "keep": "unchanged"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "contact": "a****@example.com",
            "keep": "unchanged"
        }))
    );

    deregister_subscriber("pii-redaction-email-default-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_with_phone_detector_preserves_last_four_digits_by_default() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "phone",
            "target_paths": ["/phone"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-phone-default-mask-events");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "phone": "+1 (555) 123-4567",
                "keep": "unchanged"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "phone": "+* (***) ***-4567",
            "keep": "unchanged"
        }))
    );

    deregister_subscriber("pii-redaction-phone-default-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_with_api_key_detector_preserves_prefix_and_last_four_by_default() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "api_key",
            "target_paths": ["/api_key"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-api-key-default-mask-events");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "api_key": "sk-abcdef123456",
                "keep": "unchanged"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "api_key": "sk-********3456",
            "keep": "unchanged"
        }))
    );

    deregister_subscriber("pii-redaction-api-key-default-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_with_detector_uses_explicit_prefix_suffix_over_defaults() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "email",
            "unmasked_prefix": 2,
            "unmasked_suffix": 2,
            "target_paths": ["/contact"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-detector-explicit-mask-events");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "contact": "alice@example.com",
                "keep": "unchanged"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "contact": "al*************om",
            "keep": "unchanged"
        }))
    );

    deregister_subscriber("pii-redaction-detector-explicit-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_with_ip_address_detector_preserves_last_octet_by_default() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "ip_address",
            "target_paths": ["/ip"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-ip-default-mask-events");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "ip": "192.168.10.42",
                "keep": "unchanged"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "ip": "***.***.***.42",
            "keep": "unchanged"
        }))
    );

    deregister_subscriber("pii-redaction-ip-default-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_with_url_detector_preserves_only_host_and_port() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "url",
            "target_paths": ["/url"]
        }
    }))))
    .unwrap();

    let cases = [
        ("https://example.com/path?q=1", "https://example.com/*"),
        (
            "https://alice:s3cr3t@example.test/private",
            "https://example.test/*",
        ),
        ("https://alice:s3cr3t@example.test", "https://example.test"),
        (
            "https://example.test?token=secret/path",
            "https://example.test/*",
        ),
        (
            "https://example.test#access_token=secret/path",
            "https://example.test/*",
        ),
        (
            "https://example.test\\@alice:s3cr3t",
            "https://example.test/*",
        ),
        ("https://example.test", "https://example.test"),
        (
            "https://[2001:db8::1]:8443/private",
            "https://[2001:db8::1]:8443/*",
        ),
    ];

    let events = capture_events("pii-redaction-url-default-mask-events");
    let _handles = cases
        .iter()
        .map(|(input, _)| {
            tool_call(
                ToolCallParams::builder()
                    .name("fetch")
                    .args(json!({
                        "url": input,
                        "keep": "unchanged"
                    }))
                    .build(),
            )
            .unwrap()
        })
        .collect::<Vec<_>>();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), cases.len());
    for (event, (input, expected)) in captured_events.iter().zip(cases) {
        let expected_input = json!({
            "url": expected,
            "keep": "unchanged"
        });
        assert_eq!(event.input(), Some(&expected_input), "input: {input}");
    }

    deregister_subscriber("pii-redaction-url-default-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_with_ipv6_detector_preserves_last_segment_by_default() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "ipv6",
            "target_paths": ["/ip"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-ipv6-default-mask-events");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "ip": "2001:0db8:85a3:0000:0000:8a2e:0370:7334",
                "keep": "unchanged"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "ip": "****:****:****:****:****:****:****:7334",
            "keep": "unchanged"
        }))
    );

    deregister_subscriber("pii-redaction-ipv6-default-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_with_ipv6_detector_supports_compressed_addresses() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "ipv6",
            "target_paths": ["/ip"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-ipv6-compressed-mask-events");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "ip": "2001:db8::8a2e:370:7334 and fe80::1ff:fe23:4567:890a",
                "keep": "unchanged"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "ip": "****:****::****:****:7334 and ****::****:****:****:890a",
            "keep": "unchanged"
        }))
    );

    deregister_subscriber("pii-redaction-ipv6-compressed-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn mask_text_handles_extreme_unmasked_bounds_without_overflow() {
    let masked = mask_text("secret", "*", usize::MAX, 4);
    assert_eq!(masked, "secret");
}

#[test]
fn builtin_mask_with_bearer_token_detector_preserves_scheme_and_last_four() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "bearer_token",
            "target_paths": ["/auth"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-bearer-default-mask-events");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "auth": "Bearer token-value-1234",
                "keep": "unchanged"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "auth": "Bearer ************1234",
            "keep": "unchanged"
        }))
    );

    deregister_subscriber("pii-redaction-bearer-default-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_bearer_token_detector_ignores_short_benign_values() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "redact",
            "detector": "bearer_token",
            "target_paths": ["/auth"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-bearer-short-benign-events");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "auth": "Bearer token",
                "keep": "unchanged"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "auth": "Bearer token",
            "keep": "unchanged"
        }))
    );

    deregister_subscriber("pii-redaction-bearer-short-benign-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_with_credit_card_detector_preserves_last_four_digits() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "credit_card",
            "target_paths": ["/card"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-credit-card-default-mask-events");
    let credit_card = ["4111", "1111", "1111", "1111"].join(" ");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "card": credit_card,
                "keep": "unchanged"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "card": "**** **** **** 1111",
            "keep": "unchanged"
        }))
    );

    deregister_subscriber("pii-redaction-credit-card-default-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_redact_with_credit_card_detector_skips_numbers_that_fail_luhn() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "redact",
            "detector": "credit_card"
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-credit-card-luhn-events");
    let card = ["4111", "1111", "1111", "1111"].join(" ");
    let amex = ["3782", "822463", "10005"].join("-");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "note": format!("card {card} expires 12/28"),
                "amex": format!("amex {amex}, thanks"),
                "created_at_ms": "1765843200000",
                "time_unix_nano": "1765843200123456789",
                "message_id": "1450129387612340225",
                "order": "order 2026121700045812 has shipped"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "note": "card [REDACTED] expires 12/28",
            "amex": "amex [REDACTED], thanks",
            "created_at_ms": "1765843200000",
            "time_unix_nano": "1765843200123456789",
            "message_id": "1450129387612340225",
            "order": "order 2026121700045812 has shipped"
        }))
    );

    deregister_subscriber("pii-redaction-credit-card-luhn-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_with_ip_detector_honors_custom_mask_char() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "ip_address",
            "mask_char": "#",
            "target_paths": ["/ip"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-ip-custom-mask-events");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "ip": "10.20.30.40"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input().unwrap()["ip"],
        json!("###.###.###.40")
    );

    deregister_subscriber("pii-redaction-ip-custom-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_with_jwt_detector_preserves_header_and_signature_tail() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    let jwt = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.cGF5bG9hZA.signaturetail";
    let expected_jwt = {
        let parts = jwt.split('.').collect::<Vec<_>>();
        format!(
            "{}.{}.{}",
            parts[0],
            mask_text(parts[1], "*", 0, 0),
            mask_text(parts[2], "*", 0, 6)
        )
    };
    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "jwt",
            "target_paths": ["/token"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-jwt-default-mask-events");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "token": jwt,
                "keep": "unchanged"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "token": expected_jwt,
            "keep": "unchanged"
        }))
    );

    deregister_subscriber("pii-redaction-jwt-default-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_with_cloud_key_detectors_preserves_expected_segments() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "aws_access_key_id",
            "target_paths": ["/key"]
        }
    }))))
    .unwrap();
    let events = capture_events("pii-redaction-aws-access-key-mask-events");
    let aws_access_key = "AKIAIOSFODNN7EXAMPLE";
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({"key": aws_access_key}))
            .build(),
    )
    .unwrap();
    assert_eq!(
        captured_events_snapshot(&events)[0].input(),
        Some(&json!({"key": mask_text(aws_access_key, "*", 4, 4)}))
    );
    deregister_subscriber("pii-redaction-aws-access-key-mask-events").unwrap();
    test_close_plugin_host().unwrap();

    reset_runtime();
    setup_isolated_thread();
    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "gcp_api_key",
            "target_paths": ["/key"]
        }
    }))))
    .unwrap();
    let events = capture_events("pii-redaction-gcp-key-mask-events");
    let gcp_key = format!("AIza{}", "A".repeat(35));
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({"key": gcp_key}))
            .build(),
    )
    .unwrap();
    assert_eq!(
        captured_events_snapshot(&events)[0].input(),
        Some(&json!({"key": mask_text(&gcp_key, "*", 6, 4)}))
    );
    deregister_subscriber("pii-redaction-gcp-key-mask-events").unwrap();
    test_close_plugin_host().unwrap();

    reset_runtime();
    setup_isolated_thread();
    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "azure_storage_account_key",
            "target_paths": ["/key"]
        }
    }))))
    .unwrap();
    let events = capture_events("pii-redaction-azure-storage-key-mask-events");
    let azure_key = format!("{}==", "A".repeat(86));
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({"key": azure_key}))
            .build(),
    )
    .unwrap();
    assert_eq!(
        captured_events_snapshot(&events)[0].input(),
        Some(&json!({"key": mask_text(&azure_key, "*", 0, 4)}))
    );
    deregister_subscriber("pii-redaction-azure-storage-key-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_hash_with_detector_hashes_only_matching_substrings() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "hash",
            "detector": "email",
            "target_paths": ["/message"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-detector-hash-events");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "message": "Email alice@example.com please",
                "keep": "unchanged"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "message": format!(
                "Email {} please",
                hex_sha256("alice@example.com")
            ),
            "keep": "unchanged"
        }))
    );

    deregister_subscriber("pii-redaction-detector-hash-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_with_short_detector_match_leaves_value_unchanged() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "email",
            "target_paths": ["/contact"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-short-detector-mask-events");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "contact": "a@example.com",
                "keep": "unchanged"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "contact": "a@example.com",
            "keep": "unchanged"
        }))
    );

    deregister_subscriber("pii-redaction-short-detector-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_with_empty_target_paths_sanitizes_all_matching_string_leaves() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "email"
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-empty-target-mask-events");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "primary": "alice@example.com",
                "nested": {
                    "secondary": "bob@example.com",
                    "note": "no pii here"
                },
                "items": ["carol@example.com", "safe text"]
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "primary": "a****@example.com",
            "nested": {
                "secondary": "b**@example.com",
                "note": "no pii here"
            },
            "items": ["c****@example.com", "safe text"]
        }))
    );

    deregister_subscriber("pii-redaction-empty-target-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_with_malformed_ip_or_url_detector_input_leaves_value_unchanged() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "ip_address",
            "target_paths": ["/ip", "/url"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-malformed-detector-mask-events");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "ip": "not-an-ip",
                "url": "mailto:alice@example.com",
                "keep": "unchanged"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "ip": "not-an-ip",
            "url": "mailto:alice@example.com",
            "keep": "unchanged"
        }))
    );

    deregister_subscriber("pii-redaction-malformed-detector-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn builtin_mask_with_detector_sanitizes_llm_response_from_normalized_message_path() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": true,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "email",
            "target_paths": ["/message"]
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-redaction-detector-llm-response-events");
    let response_codec: Arc<dyn LlmResponseCodec> = Arc::new(OpenAIChatCodec);

    let _ = llm_call_execute(
        LlmCallExecuteParams::builder()
            .name("openai")
            .request(LlmRequest {
                headers: serde_json::Map::new(),
                content: json!({"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello"}]}),
            })
            .func(noop_openai_chat_exec_fn(json!({
                "id": "chatcmpl-123",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "Reach me at alice@example.com"},
                        "finish_reason": "stop"
                    }
                ]
            })))
            .response_codec(response_codec)
            .build(),
    )
    .await
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(
        captured_events[1].output().unwrap()["choices"][0]["message"]["content"],
        json!("Reach me at a****@example.com")
    );
    assert_eq!(
        captured_events[1]
            .annotated_response()
            .and_then(|response| response.response_text()),
        Some("Reach me at a****@example.com".into())
    );

    deregister_subscriber("pii-redaction-detector-llm-response-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_hash_with_detector_hashes_multiple_matches_in_one_string() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "hash",
            "detector": "email",
            "target_paths": ["/message"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-multi-detector-hash-events");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "message": "alice@example.com and bob@example.com",
                "keep": "unchanged"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "message": format!(
                "{} and {}",
                hex_sha256("alice@example.com"),
                hex_sha256("bob@example.com")
            ),
            "keep": "unchanged"
        }))
    );

    deregister_subscriber("pii-redaction-multi-detector-hash-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_with_empty_target_paths_handles_arrays_and_multiple_detector_types() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "url"
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-array-mask-events");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "items": [
                    "https://example.com/a",
                    "safe text",
                    {"nested": "http://nvidia.com/private/path"},
                    42
                ],
                "keep": "mailto:alice@example.com"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "items": [
                "https://example.com/*",
                "safe text",
                {"nested": "http://nvidia.com/*"},
                42
            ],
            "keep": "mailto:alice@example.com"
        }))
    );

    deregister_subscriber("pii-redaction-array-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_with_detector_sanitizes_tool_output_payloads() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": false,
        "tool_output": true,
        "builtin": {
            "action": "mask",
            "detector": "email",
            "target_paths": ["/result/contact"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-tool-output-mask-events");
    let handle = tool_call(
        ToolCallParams::builder()
            .name("lookup")
            .args(json!({"query": "alice"}))
            .build(),
    )
    .unwrap();
    tool_call_end(
        ToolCallEndParams::builder()
            .handle(&handle)
            .execution_result(
                json!({
                    "result": {
                        "contact": "alice@example.com",
                        "public": "ok"
                    }
                })
                .into(),
            )
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 2);
    assert_eq!(
        captured_events[1].output(),
        Some(&json!({
            "result": {
                "contact": "a****@example.com",
                "public": "ok"
            }
        }))
    );

    deregister_subscriber("pii-redaction-tool-output-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_tool_output_sanitizes_annotation_as_an_independent_json_boundary() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "input": false,
        "output": false,
        "tool_input": false,
        "tool_output": true,
        "builtin": {
            "action": "mask",
            "detector": "email",
            "target_paths": ["/contact"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-tool-annotation-mask-events");
    let execution_result = futures::executor::block_on(tool_call_execute(
        ToolCallExecuteParams::builder()
            .name("lookup")
            .args(json!({"query": "alice"}))
            .func(Arc::new(|_args| {
                Box::pin(async {
                    Ok(ToolExecutionResult::annotated(
                        json!({
                            "contact": "alice@example.com",
                            "outside": "alice@example.com"
                        }),
                        json!({
                            "contact": "alice@example.com",
                            "outside": "alice@example.com"
                        }),
                    ))
                })
            }))
            .build(),
    ))
    .unwrap();
    assert_eq!(
        execution_result,
        ToolExecutionResult::annotated(
            json!({
                "contact": "alice@example.com",
                "outside": "alice@example.com"
            }),
            json!({
                "contact": "alice@example.com",
                "outside": "alice@example.com"
            }),
        )
    );

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 2);
    assert_eq!(
        captured_events[1].output(),
        Some(&json!({
            "contact": "a****@example.com",
            "outside": "alice@example.com"
        }))
    );
    assert_eq!(
        captured_events[1].tool_result_annotation().unwrap(),
        json!({
            "contact": "a****@example.com",
            "outside": "alice@example.com"
        })
    );

    deregister_subscriber("pii-redaction-tool-annotation-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_disabled_tool_output_preserves_tool_result_annotation() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "input": false,
        "output": true,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "email",
            "target_paths": ["/contact"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-disabled-tool-annotation-events");
    let handle = tool_call(
        ToolCallParams::builder()
            .name("lookup")
            .args(json!({"query": "alice"}))
            .build(),
    )
    .unwrap();
    let annotation = json!({"contact": "alice@example.com"});
    tool_call_end(
        ToolCallEndParams::builder()
            .handle(&handle)
            .execution_result(ToolExecutionResult::annotated(
                json!({"contact": "alice@example.com"}),
                annotation.clone(),
            ))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 2);
    assert_eq!(
        captured_events[1].tool_result_annotation().unwrap(),
        annotation
    );

    deregister_subscriber("pii-redaction-disabled-tool-annotation-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_root_remove_drops_tool_result_annotation() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "input": false,
        "output": false,
        "tool_input": false,
        "tool_output": true,
        "builtin": {
            "action": "remove",
            "target_paths": [""]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-remove-tool-annotation-events");
    let handle = tool_call(
        ToolCallParams::builder()
            .name("lookup")
            .args(json!({"query": "alice"}))
            .tool_call_id("provider-call-123")
            .build(),
    )
    .unwrap();
    tool_call_end(
        ToolCallEndParams::builder()
            .handle(&handle)
            .execution_result(ToolExecutionResult::annotated(
                json!({"contact": "alice@example.com"}),
                json!({"contact": "alice@example.com"}),
            ))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 2);
    assert_eq!(captured_events[1].tool_call_id(), Some("provider-call-123"));
    assert!(captured_events[1].tool_result_annotation().is_none());

    deregister_subscriber("pii-redaction-remove-tool-annotation-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_with_phone_detector_ignores_non_matching_digit_shapes() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "phone",
            "target_paths": ["/value"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-phone-false-positive-events");
    let _handle = tool_call(
        ToolCallParams::builder()
            .name("notify")
            .args(json!({
                "value": "Order 12345 is ready",
                "keep": "unchanged"
            }))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "value": "Order 12345 is ready",
            "keep": "unchanged"
        }))
    );

    deregister_subscriber("pii-redaction-phone-false-positive-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_backend_sanitizes_llm_start_payload_via_codec_and_reencodes_provider_shape() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": true,
        "output": false,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "regex_replace",
            "pattern": "sk-[A-Za-z0-9_-]+",
            "replacement": "[REDACTED]",
            "target_paths": ["/messages/0/content", "/messages/1/content", "/audit_owner"]
        }
    }))))
    .unwrap();

    let events = capture_events("pii-redaction-llm-events");
    let request = LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": "sk-system-secret"},
                {"role": "user", "content": "sk-user-secret"}
            ],
            "temperature": 0.2
        }),
    };

    let _handle = llm_call(
        LlmCallParams::builder()
            .name("openai")
            .request(&request)
            .metadata(json!({"audit_owner": "sk-universal-metadata"}))
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "headers": {},
            "content": {
                "model": "gpt-4o-mini",
                "messages": [
                    {"role": "system", "content": "[REDACTED]"},
                    {"role": "user", "content": "[REDACTED]"}
                ],
                "temperature": 0.2
            }
        }))
    );
    assert_eq!(
        captured_events[0].metadata().unwrap()["audit_owner"],
        "[REDACTED]"
    );

    deregister_subscriber("pii-redaction-llm-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn builtin_backend_removes_targeted_message_names_and_ignores_missing_normalized_paths() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": true,
        "output": false,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "remove",
            "target_paths": [
                "/messages/0/missing",
                "/messages/0/name",
                "/messages/1/name"
            ]
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-redaction-remove-message-names");
    let request = LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "name": "SECRET-SYSTEM", "content": "instructions"},
                {"role": "user", "name": "SECRET-USER", "content": "hello"}
            ]
        }),
    };

    llm_call(
        LlmCallParams::builder()
            .name("openai")
            .request(&request)
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "headers": {},
            "content": {
                "model": "gpt-4o-mini",
                "messages": [
                    {"role": "system", "content": "instructions"},
                    {"role": "user", "content": "hello"}
                ]
            }
        }))
    );
    assert!(
        !serde_json::to_string(&captured_events[0])
            .unwrap()
            .contains("SECRET-")
    );

    deregister_subscriber("pii-redaction-remove-message-names").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn builtin_backend_sanitizes_gemini_generate_content_via_codec() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "gemini_generate_content",
        "input": true,
        "output": false,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "regex_replace",
            "pattern": "sk-[A-Za-z0-9_-]+",
            "replacement": "[REDACTED]",
            "target_paths": ["/messages/0/content"]
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-redaction-gemini-generate-content");
    let request = LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({
            "contents": [{"role": "user", "parts": [{"text": "sk-gemini-secret"}]}],
        }),
    };

    let _handle = llm_call(
        LlmCallParams::builder()
            .name("gemini-generate-content")
            .request(&request)
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "headers": {},
            "content": {
                "contents": [{"role": "user", "parts": [{"text": "[REDACTED]"}]}]
            }
        }))
    );

    deregister_subscriber("pii-redaction-gemini-generate-content").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn builtin_backend_sanitizes_gemini_provider_native_tools_via_codec() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "gemini_generate_content",
        "input": true,
        "output": false,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "regex_replace",
            "pattern": "sk-[A-Za-z0-9_-]+",
            "replacement": "[REDACTED]",
            "target_paths": ["/tools/1/value/googleSearch/apiKey"]
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-redaction-gemini-native-tools");
    let request = LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
            "tools": [{
                "functionDeclarations": [{"name": "lookup"}],
                "googleSearch": {"apiKey": "sk-tool-secret"}
            }]
        }),
    };

    let _handle = llm_call(
        LlmCallParams::builder()
            .name("gemini_generate_content")
            .request(&request)
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input(),
        Some(&json!({
            "headers": {},
            "content": {
                "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                "tools": [{
                    "functionDeclarations": [{"name": "lookup"}],
                    "googleSearch": {"apiKey": "[REDACTED]"}
                }]
            }
        }))
    );

    deregister_subscriber("pii-redaction-gemini-native-tools").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn builtin_backend_sanitizes_gemini_provider_native_request_content_via_codec() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "gemini_generate_content",
        "input": true,
        "output": false,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "regex_replace",
            "pattern": "sk-[A-Za-z0-9_-]+",
            "replacement": "[REDACTED]",
            "target_paths": ["/messages/0/content/1/value/fileData/fileUri"]
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-redaction-gemini-native-request-content");
    let request = LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({
            "contents": [{
                "role": "user",
                "parts": [
                    {"text": "summarize this file"},
                    {
                        "fileData": {
                            "mimeType": "text/plain",
                            "fileUri": "https://example.test/sk-file-secret"
                        }
                    }
                ]
            }]
        }),
    };

    let _handle = llm_call(
        LlmCallParams::builder()
            .name("gemini_generate_content")
            .request(&request)
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input().unwrap()["content"]["contents"][0]["parts"][1]["fileData"]["fileUri"],
        json!("https://example.test/[REDACTED]")
    );
    assert!(
        !serde_json::to_string(&captured_events[0])
            .unwrap()
            .contains("sk-file-secret")
    );

    deregister_subscriber("pii-redaction-gemini-native-request-content").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn builtin_backend_sanitizes_gemini_function_response_nested_parts_via_codec() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "gemini_generate_content",
        "input": true,
        "output": false,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "regex_replace",
            "pattern": "sk-[A-Za-z0-9_-]+",
            "replacement": "[REDACTED]",
            "target_paths": ["/messages/2/content/1/value/inlineData/data"]
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-redaction-gemini-function-response-parts");
    let request = LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({
            "contents": [
                {"role": "user", "parts": [{"text": "show my ordered instrument"}]},
                {"role": "model", "parts": [{
                    "functionCall": {"id": "call_img", "name": "get_image", "args": {}},
                    "thoughtSignature": "sig_CALL=="
                }]},
                {"role": "user", "parts": [{
                    "functionResponse": {
                        "id": "call_img",
                        "name": "get_image",
                        "response": {"image_ref": {"$ref": "instrument.jpg"}},
                        "parts": [{
                            "inlineData": {
                                "displayName": "instrument.jpg",
                                "mimeType": "image/jpeg",
                                "data": "sk-image-secret"
                            }
                        }]
                    }
                }]}
            ]
        }),
    };

    let _handle = llm_call(
        LlmCallParams::builder()
            .name("gemini_generate_content")
            .request(&request)
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input().unwrap()["content"]["contents"][2]["parts"][0]["functionResponse"]
            ["parts"][0]["inlineData"]["data"],
        json!("[REDACTED]")
    );
    assert!(
        !serde_json::to_string(&captured_events[0])
            .unwrap()
            .contains("sk-image-secret")
    );

    deregister_subscriber("pii-redaction-gemini-function-response-parts").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn builtin_backend_sanitizes_gemini_provider_native_response_content_via_codec() {
    use nemo_relay_codecs::gemini_generate_content::GeminiGenerateContentCodec;
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "gemini_generate_content",
        "input": false,
        "output": true,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "regex_replace",
            "pattern": "sk-[A-Za-z0-9_-]+",
            "replacement": "[REDACTED]",
            "target_paths": ["/message/1/value/codeExecutionResult/output"]
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-redaction-gemini-native-response-content");
    let response = json!({
        "candidates": [{
            "content": {
                "role": "model",
                "parts": [
                    {"text": "ran code"},
                    {"codeExecutionResult": {"outcome": "OUTCOME_OK", "output": "sk-code-secret"}}
                ]
            },
            "finishReason": "STOP",
            "index": 0
        }]
    });

    let _ = llm_call_execute(
        LlmCallExecuteParams::builder()
            .name("gemini_generate_content")
            .request(LlmRequest {
                headers: serde_json::Map::new(),
                content: json!({
                    "contents": [{"role": "user", "parts": [{"text": "run code"}]}]
                }),
            })
            .func(noop_openai_chat_exec_fn(response.clone()))
            .response_codec(Arc::new(GeminiGenerateContentCodec))
            .build(),
    )
    .await
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 2);
    assert_eq!(
        captured_events[1].output().unwrap()["candidates"][0]["content"]["parts"][1]["codeExecutionResult"]
            ["output"],
        json!("[REDACTED]")
    );
    assert!(
        !serde_json::to_string(&captured_events[1])
            .unwrap()
            .contains("sk-code-secret")
    );

    deregister_subscriber("pii-redaction-gemini-native-response-content").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn builtin_backend_omits_request_and_annotation_for_unsafe_normalized_array_removal() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_responses",
        "input": true,
        "output": false,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "remove",
            "target_paths": ["/messages/0/content/0"]
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-redaction-unsafe-normalized-array-removal");
    let request = LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({
            "model": "gpt-4.1-mini",
            "input": [{
                "role": "user",
                "content": [{"type": "input_text", "text": "SECRET-REQUEST"}]
            }]
        }),
    };
    let annotated_request = Arc::new(OpenAIResponsesCodec.decode(&request).unwrap());

    llm_call(
        LlmCallParams::builder()
            .name("openai")
            .request(&request)
            .annotated_request(annotated_request)
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert!(captured_events[0].input().is_none());
    assert!(captured_events[0].annotated_request().is_none());
    assert!(
        !serde_json::to_string(&captured_events[0])
            .unwrap()
            .contains("SECRET-REQUEST")
    );

    deregister_subscriber("pii-redaction-unsafe-normalized-array-removal").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn builtin_backend_sanitizes_observable_llm_request_headers() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "input": true,
        "output": false,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "redact",
            "detector": "email"
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-redaction-llm-request-headers");
    let request = LlmRequest {
        headers: [("x-user-email".to_string(), json!("alice@example.com"))]
            .into_iter()
            .collect(),
        content: json!({
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hello"}]
        }),
    };

    llm_call(
        LlmCallParams::builder()
            .name("openai")
            .request(&request)
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert_eq!(
        captured_events[0].input().unwrap()["headers"]["x-user-email"],
        json!("[REDACTED]")
    );
    assert!(
        !serde_json::to_string(&captured_events[0])
            .unwrap()
            .contains("alice@example.com")
    );

    deregister_subscriber("pii-redaction-llm-request-headers").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn trajectory_preset_redacts_opaque_llm_request_header_values() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "input": true,
        "output": false,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "preset": "trajectory_context"
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-trajectory-llm-request-headers");
    let request = LlmRequest {
        headers: [("model".to_string(), json!("SECRET-HEADER"))]
            .into_iter()
            .collect(),
        content: json!({
            "model": "gpt-4o-mini",
            "messages": [{"role": "user", "content": "hello"}]
        }),
    };

    llm_call(
        LlmCallParams::builder()
            .name("openai")
            .request(&request)
            .build(),
    )
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 1);
    assert!(captured_events[0].input().unwrap().get("headers").is_none());
    assert!(
        !serde_json::to_string(&captured_events[0])
            .unwrap()
            .contains("SECRET-HEADER")
    );

    deregister_subscriber("pii-trajectory-llm-request-headers").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn builtin_backend_sanitizes_llm_end_payload_and_response_codec_decodes_sanitized_output() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": true,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "regex_replace",
            "pattern": "sk-[A-Za-z0-9_-]+",
            "replacement": "[REDACTED]",
            "target_paths": ["/choices/0/message/content", "/audit_owner"]
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-redaction-llm-end-events");
    let request = LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "user", "content": "hello"}
            ]
        }),
    };
    let response = json!({
        "id": "chatcmpl-123",
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": "sk-response-secret"
                },
                "finish_reason": "stop"
            }
        ],
        "usage": {
            "prompt_tokens": 3,
            "completion_tokens": 2,
            "total_tokens": 5
        }
    });
    let response_codec: Arc<dyn LlmResponseCodec> = Arc::new(OpenAIChatCodec);

    let result = llm_call_execute(
        LlmCallExecuteParams::builder()
            .name("openai")
            .request(request)
            .func(noop_openai_chat_exec_fn(response.clone()))
            .response_codec(response_codec)
            .metadata(json!({"audit_owner": "sk-universal-metadata"}))
            .build(),
    )
    .await
    .unwrap();

    assert_eq!(result, response);

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 2);
    assert_eq!(
        captured_events[1].output(),
        Some(&json!({
            "id": "chatcmpl-123",
            "model": "gpt-4o-mini",
            "choices": [
                {
                    "index": 0,
                    "message": {
                        "role": "assistant",
                        "content": "[REDACTED]"
                    },
                    "finish_reason": "stop"
                }
            ],
            "usage": {
                "prompt_tokens": 3,
                "completion_tokens": 2,
                "total_tokens": 5
            }
        }))
    );

    let annotated = captured_events[1]
        .annotated_response()
        .expect("annotated_response should be present");
    assert_eq!(annotated.response_text(), Some("[REDACTED]".into()));
    assert_eq!(annotated.model.as_deref(), Some("gpt-4o-mini"));
    assert_eq!(
        captured_events[1].metadata().unwrap()["audit_owner"],
        "[REDACTED]"
    );

    deregister_subscriber("pii-redaction-llm-end-events").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn builtin_backend_sanitizes_openai_chat_response_from_normalized_message_path() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": true,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "regex_replace",
            "pattern": "sk-[A-Za-z0-9_-]+",
            "replacement": "[REDACTED]",
            "target_paths": ["/message"]
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-redaction-openai-chat-normalized-response");
    let response_codec: Arc<dyn LlmResponseCodec> = Arc::new(OpenAIChatCodec);

    let _ = llm_call_execute(
        LlmCallExecuteParams::builder()
            .name("openai")
            .request(LlmRequest {
                headers: serde_json::Map::new(),
                content: json!({"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello"}]}),
            })
            .func(noop_openai_chat_exec_fn(json!({
                "id": "chatcmpl-123",
                "model": "gpt-4o-mini",
                "choices": [
                    {
                        "index": 0,
                        "message": {"role": "assistant", "content": "sk-chat-secret"},
                        "finish_reason": "stop"
                    }
                ]
            })))
            .response_codec(response_codec)
            .build(),
    )
    .await
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(
        captured_events[1].output().unwrap()["choices"][0]["message"]["content"],
        json!("[REDACTED]")
    );
    assert_eq!(
        captured_events[1]
            .annotated_response()
            .and_then(|response| response.response_text()),
        Some("[REDACTED]".into())
    );

    deregister_subscriber("pii-redaction-openai-chat-normalized-response").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn builtin_backend_omits_unprojectable_openai_chat_api_specific_response() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": true,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "remove",
            "target_paths": ["/api_specific/system_fingerprint"]
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-redaction-openai-chat-api-specific-response");
    let response = json!({
        "id": "chatcmpl-api-specific",
        "model": "gpt-4o-mini",
        "system_fingerprint": "SECRET-FINGERPRINT",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "hello"},
            "finish_reason": "stop"
        }]
    });

    let result = llm_call_execute(
        LlmCallExecuteParams::builder()
            .name("openai")
            .request(LlmRequest {
                headers: serde_json::Map::new(),
                content: json!({
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hello"}]
                }),
            })
            .func(noop_openai_chat_exec_fn(response.clone()))
            .response_codec(Arc::new(OpenAIChatCodec))
            .build(),
    )
    .await
    .unwrap();

    assert_eq!(result, response);
    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 2);
    assert!(captured_events[1].output().is_none());
    assert!(captured_events[1].annotated_response().is_none());
    assert!(
        !serde_json::to_string(&captured_events[1])
            .unwrap()
            .contains("SECRET-FINGERPRINT")
    );

    deregister_subscriber("pii-redaction-openai-chat-api-specific-response").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn builtin_backend_omits_multi_choice_openai_chat_normalized_response() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": true,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "regex_replace",
            "pattern": "sk-[A-Za-z0-9_-]+",
            "replacement": "[REDACTED]",
            "target_paths": ["/message"]
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-redaction-openai-chat-multi-choice-response");
    let response = json!({
        "id": "chatcmpl-multi",
        "model": "gpt-4o-mini",
        "choices": [
            {
                "index": 0,
                "message": {"role": "assistant", "content": "sk-first-secret"},
                "finish_reason": "stop"
            },
            {
                "index": 1,
                "message": {"role": "assistant", "content": "sk-second-secret"},
                "finish_reason": "stop"
            }
        ]
    });

    let result = llm_call_execute(
        LlmCallExecuteParams::builder()
            .name("openai")
            .request(LlmRequest {
                headers: serde_json::Map::new(),
                content: json!({
                    "model": "gpt-4o-mini",
                    "messages": [{"role": "user", "content": "hello"}]
                }),
            })
            .func(noop_openai_chat_exec_fn(response.clone()))
            .response_codec(Arc::new(OpenAIChatCodec))
            .build(),
    )
    .await
    .unwrap();

    assert_eq!(result, response);
    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 2);
    assert!(captured_events[1].output().is_none());
    assert!(captured_events[1].annotated_response().is_none());
    let serialized_end = serde_json::to_string(&captured_events[1]).unwrap();
    assert!(!serialized_end.contains("sk-first-secret"));
    assert!(!serialized_end.contains("sk-second-secret"));

    deregister_subscriber("pii-redaction-openai-chat-multi-choice-response").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn builtin_redact_sanitizes_openai_chat_response_from_detector_path() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": true,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "redact",
            "detector": "email",
            "target_path_globs": ["/messages/*/content", "/message"]
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-redaction-openai-chat-redact-response");
    let response_codec: Arc<dyn LlmResponseCodec> = Arc::new(OpenAIChatCodec);

    for (refusal, expected_refusal) in [
        (Json::Null, None),
        (json!(""), Some("")),
        (json!("Contact bob@example.com"), Some("Contact [REDACTED]")),
    ] {
        llm_call_execute(
            LlmCallExecuteParams::builder()
                .name("openai")
                .request(LlmRequest {
                    headers: serde_json::Map::new(),
                    content: json!({"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hello"}]}),
                })
                .func(noop_openai_chat_exec_fn(json!({
                    "id": "chatcmpl-redact-123",
                    "model": "gpt-4o-mini",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "alice@example.com", "refusal": refusal},
                            "finish_reason": "stop"
                        }
                    ]
                })))
                .response_codec(response_codec.clone())
                .build(),
        )
        .await
        .unwrap();
        let captured_events = captured_events_snapshot(&events);
        let end = captured_events.last().unwrap();
        let message = &end.output().unwrap()["choices"][0]["message"];
        assert_eq!(message["content"], "[REDACTED]");
        assert_eq!(message["refusal"].as_str(), expected_refusal);
        let expected = expected_refusal
            .map_or_else(|| "[REDACTED]".to_owned(), |r| format!("[REDACTED]\n{r}"));
        assert_eq!(
            end.annotated_response().unwrap().response_text().as_deref(),
            Some(expected.as_str())
        );
    }

    deregister_subscriber("pii-redaction-openai-chat-redact-response").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn builtin_backend_sanitizes_anthropic_response_from_normalized_message_path() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "anthropic_messages",
        "input": false,
        "output": true,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "regex_replace",
            "pattern": "sk-[A-Za-z0-9_-]+",
            "replacement": "[REDACTED]",
            "target_paths": ["/message"]
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-redaction-anthropic-normalized-response");
    let response_codec: Arc<dyn LlmResponseCodec> =
        Arc::new(nemo_relay_codecs::anthropic::AnthropicMessagesCodec);

    let _ = llm_call_execute(
        LlmCallExecuteParams::builder()
            .name("anthropic")
            .request(LlmRequest {
                headers: serde_json::Map::new(),
                content: json!({"model": "claude-sonnet-4-20250514", "messages": [{"role": "user", "content": "hello"}]}),
            })
            .func(noop_openai_chat_exec_fn(json!({
                "id": "msg_123",
                "model": "claude-sonnet-4-20250514",
                "role": "assistant",
                "type": "message",
                "content": [{"type": "text", "text": "sk-anthropic-secret"}],
                "stop_reason": "end_turn"
            })))
            .response_codec(response_codec)
            .build(),
    )
    .await
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(
        captured_events[1].output().unwrap()["content"][0]["text"],
        json!("[REDACTED]")
    );
    assert_eq!(
        captured_events[1]
            .annotated_response()
            .and_then(|response| response.response_text()),
        Some("[REDACTED]".into())
    );

    deregister_subscriber("pii-redaction-anthropic-normalized-response").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn builtin_backend_omits_unprojectable_anthropic_normalized_usage_response() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "anthropic_messages",
        "input": false,
        "output": true,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "remove",
            "target_paths": ["/usage/prompt_tokens"]
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-redaction-anthropic-normalized-usage-response");
    let response = json!({
        "id": "msg_usage",
        "model": "claude-sonnet-4-20250514",
        "role": "assistant",
        "type": "message",
        "content": [{"type": "text", "text": "hello"}],
        "stop_reason": "end_turn",
        "usage": {"input_tokens": 123, "output_tokens": 4}
    });

    let result = llm_call_execute(
        LlmCallExecuteParams::builder()
            .name("anthropic")
            .request(LlmRequest {
                headers: serde_json::Map::new(),
                content: json!({
                    "model": "claude-sonnet-4-20250514",
                    "messages": [{"role": "user", "content": "hello"}]
                }),
            })
            .func(noop_openai_chat_exec_fn(response.clone()))
            .response_codec(Arc::new(
                nemo_relay_codecs::anthropic::AnthropicMessagesCodec,
            ))
            .build(),
    )
    .await
    .unwrap();

    assert_eq!(result, response);
    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 2);
    assert!(captured_events[1].output().is_none());
    assert!(captured_events[1].annotated_response().is_none());

    deregister_subscriber("pii-redaction-anthropic-normalized-usage-response").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn builtin_backend_sanitizes_openai_responses_response_from_normalized_message_path() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": true,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "regex_replace",
            "pattern": "sk-[A-Za-z0-9_-]+",
            "replacement": "[REDACTED]",
            "target_paths": ["/message"]
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-redaction-openai-responses-normalized-response");
    let response_codec: Arc<dyn LlmResponseCodec> = Arc::new(OpenAIResponsesCodec);

    let _ = llm_call_execute(
        LlmCallExecuteParams::builder()
            .name("openai")
            .request(LlmRequest {
                headers: serde_json::Map::new(),
                content: json!({"model": "gpt-4.1-mini", "input": "hello"}),
            })
            .func(noop_openai_chat_exec_fn(json!({
                "id": "resp_123",
                "model": "gpt-4.1-mini",
                "status": "completed",
                "output_text": "sk-responses-secret",
                "output": [
                    {
                        "type": "message",
                        "content": [
                            {"type": "output_text", "text": "sk-responses-secret"}
                        ]
                    }
                ]
            })))
            .response_codec(response_codec)
            .build(),
    )
    .await
    .unwrap();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(
        captured_events[1].output().unwrap()["output"][0]["content"][0]["text"],
        json!("[REDACTED]")
    );
    assert_eq!(
        captured_events[1].output().unwrap()["output_text"],
        json!("[REDACTED]")
    );
    assert_eq!(
        captured_events[1]
            .annotated_response()
            .and_then(|response| response.response_text()),
        Some("[REDACTED]".into())
    );
    assert!(
        !captured_events[1]
            .to_json_string()
            .unwrap()
            .contains("sk-responses-secret")
    );

    deregister_subscriber("pii-redaction-openai-responses-normalized-response").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn builtin_backend_sanitizes_openai_responses_output_text_alias_on_stream_finalization() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "input": false,
        "output": true,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "regex_replace",
            "pattern": "sk-[A-Za-z0-9_-]+",
            "replacement": "[REDACTED]",
            "target_paths": ["/message"]
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-redaction-openai-responses-output-text-stream");
    let provider: LlmStreamExecutionNextFn = Arc::new(move |_request| {
        Box::pin(async move {
            Ok(LlmJsonStream::new(futures::stream::iter(vec![Ok(json!({
                "type": "response.output_text.delta",
                "delta": "sk-client-visible"
            }))])))
        })
    });
    let request_codec: Arc<dyn LlmCodec> = Arc::new(OpenAIResponsesCodec);
    let response_codec: Arc<dyn LlmResponseCodec> = Arc::new(OpenAIResponsesCodec);
    let mut stream = llm_stream_call_execute(
        LlmStreamCallExecuteParams::builder()
            .name("openai")
            .request(LlmRequest {
                headers: serde_json::Map::new(),
                content: json!({
                    "model": "gpt-4.1-mini",
                    "input": "hello"
                }),
            })
            .func(provider)
            .collector(Box::new(|_| Ok(())))
            .finalizer(Box::new(|| {
                json!({
                    "id": "resp_stream",
                    "model": "gpt-4.1-mini",
                    "status": "completed",
                    "output_text": "sk-stream-secret",
                    "output": [{
                        "type": "message",
                        "content": [{
                            "type": "output_text",
                            "text": "sk-stream-secret"
                        }]
                    }]
                })
            }))
            .codec(request_codec)
            .response_codec(response_codec)
            .build(),
    )
    .await
    .unwrap();

    assert_eq!(
        stream.next().await.unwrap().unwrap()["delta"],
        json!("sk-client-visible")
    );
    assert!(stream.next().await.is_none());

    let captured_events = captured_events_snapshot(&events);
    let end = captured_events
        .iter()
        .find(|event| event.scope_category() == Some(ScopeCategory::End))
        .unwrap();
    assert_eq!(
        end.output().unwrap()["output"][0]["content"][0]["text"],
        json!("[REDACTED]")
    );
    assert_eq!(end.output().unwrap()["output_text"], json!("[REDACTED]"));
    assert_eq!(
        end.annotated_response()
            .and_then(|response| response.response_text()),
        Some("[REDACTED]".into())
    );
    assert!(!end.to_json_string().unwrap().contains("sk-stream-secret"));

    deregister_subscriber("pii-redaction-openai-responses-output-text-stream").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn builtin_backend_omits_multi_candidate_gemini_normalized_response() {
    use nemo_relay_codecs::gemini_generate_content::GeminiGenerateContentCodec;
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "gemini_generate_content",
        "input": false,
        "output": true,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "regex_replace",
            "pattern": "sk-[A-Za-z0-9_-]+",
            "replacement": "[REDACTED]",
            "target_paths": ["/message"]
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-redaction-gemini-multi-candidate-response");
    let response = json!({
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "sk-first-secret"}]},
                "finishReason": "STOP",
                "index": 0
            },
            {
                "content": {"role": "model", "parts": [{"text": "sk-second-secret"}]},
                "finishReason": "STOP",
                "index": 1
            }
        ],
        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 10}
    });

    let result = llm_call_execute(
        LlmCallExecuteParams::builder()
            .name("gemini-multi-candidate")
            .request(LlmRequest {
                headers: serde_json::Map::new(),
                content: json!({
                    "contents": [{"role": "user", "parts": [{"text": "hello"}]}]
                }),
            })
            // noop_openai_chat_exec_fn is codec-agnostic: it returns whatever JSON is passed.
            .func(noop_openai_chat_exec_fn(response.clone()))
            .response_codec(Arc::new(GeminiGenerateContentCodec))
            .build(),
    )
    .await
    .unwrap();

    // The raw response is returned unchanged (fail-closed: no partial redaction).
    assert_eq!(result, response);
    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 2);
    // The end event must carry no annotated output (omitted due to multi-candidate).
    assert!(captured_events[1].output().is_none());
    assert!(captured_events[1].annotated_response().is_none());
    // Neither secret must appear in the serialized event.
    let serialized_end = serde_json::to_string(&captured_events[1]).unwrap();
    assert!(!serialized_end.contains("sk-first-secret"));
    assert!(!serialized_end.contains("sk-second-secret"));

    deregister_subscriber("pii-redaction-gemini-multi-candidate-response").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn builtin_backend_sanitizes_raw_multi_candidate_gemini_response() {
    use nemo_relay_codecs::gemini_generate_content::GeminiGenerateContentCodec;
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "gemini_generate_content",
        "input": false,
        "output": true,
        "tool_input": false,
        "tool_output": false,
        "builtin": {
            "action": "regex_replace",
            "pattern": "sk-[A-Za-z0-9_-]+",
            "replacement": "[REDACTED]",
            "target_paths": ["/candidates/1/content/parts/0/text"]
        }
    })))
    .await
    .unwrap();

    let events = capture_events("pii-redaction-gemini-raw-multi-candidate-response");
    let response = json!({
        "candidates": [
            {
                "content": {"role": "model", "parts": [{"text": "sk-first-secret"}]},
                "finishReason": "STOP",
                "index": 0
            },
            {
                "content": {"role": "model", "parts": [{"text": "sk-second-secret"}]},
                "finishReason": "STOP",
                "index": 1
            }
        ],
        "usageMetadata": {"promptTokenCount": 5, "candidatesTokenCount": 10}
    });

    let result = llm_call_execute(
        LlmCallExecuteParams::builder()
            .name("gemini-raw-multi-candidate")
            .request(LlmRequest {
                headers: serde_json::Map::new(),
                content: json!({
                    "contents": [{"role": "user", "parts": [{"text": "hello"}]}]
                }),
            })
            .func(noop_openai_chat_exec_fn(response.clone()))
            .response_codec(Arc::new(GeminiGenerateContentCodec))
            .build(),
    )
    .await
    .unwrap();

    assert_eq!(
        result, response,
        "PII sanitization must not mutate the caller result"
    );
    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), 2);
    let output = captured_events[1].output().expect("sanitized output event");
    assert_eq!(
        output["candidates"][0]["content"]["parts"][0]["text"],
        json!("sk-first-secret"),
        "raw targeting must not trigger normalized multi-candidate omission"
    );
    assert_eq!(
        output["candidates"][1]["content"]["parts"][0]["text"],
        json!("[REDACTED]")
    );
    assert!(captured_events[1].annotated_response().is_some());

    deregister_subscriber("pii-redaction-gemini-raw-multi-candidate-response").unwrap();
    test_close_plugin_host().unwrap();
}

#[tokio::test]
async fn normalized_refusal_paths_redact_matching_openai_wire_fields() {
    for mixed in [false, true] {
        let refusal_part = usize::from(mixed);
        let cases: [(Arc<dyn LlmResponseCodec>, Json); 2] = [
            (
                Arc::new(OpenAIChatCodec),
                json!({"choices":[{"message":{
                "content":if mixed {json!("safe\ntext")} else {Json::Null}, "refusal":"sk-secret"
            },"finish_reason":"stop"}]}),
            ),
            (
                Arc::new(OpenAIResponsesCodec),
                json!({"status":"completed","output":[{
                    "type":"message","content":if mixed {json!([
                        {"type":"output_text","text":"safe\ntext"},
                        {"type":"refusal","refusal":"sk-secret"}
                    ])} else {json!([{"type":"refusal","refusal":"sk-secret"}])}
                }]}),
            ),
        ];
        for (codec, raw) in cases {
            let backend = crate::builtin::CompiledBuiltinBackend::new(
                BuiltinBackendConfig {
                    action: "regex_replace".into(),
                    pattern: Some("sk-secret".into()),
                    replacement: Some("[REDACTED]".into()),
                    target_paths: vec![format!("/message/{refusal_part}/refusal")],
                    ..Default::default()
                },
                None,
            )
            .unwrap();
            let sanitize = crate::builtin::llm_sanitize_response_callback(backend);
            let sanitized = sanitize(
                raw,
                LlmSanitizeResponseContext::for_response_codec(Some(codec.clone())),
            )
            .await
            .unwrap()
            .expect("normalized refusal must project back to the wire");
            assert!(!sanitized.to_string().contains("sk-secret"));
            let response = codec.decode_response(&sanitized).unwrap();
            let expected = if mixed {
                "safe\ntext\n[REDACTED]"
            } else {
                "[REDACTED]"
            };
            assert_eq!(response.response_text().as_deref(), Some(expected));
        }
    }
}

#[tokio::test]
async fn scalar_message_rule_keeps_cross_block_matches_with_a_refusal() {
    let backend = crate::builtin::CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "regex_replace".into(),
            pattern: Some(r"Account:\s+\d{6}$".into()),
            replacement: Some("[REDACTED]".into()),
            target_paths: vec!["/message".into()],
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let sanitize = crate::builtin::llm_sanitize_response_callback(backend);
    for with_refusal in [false, true] {
        let mut blocks = vec![
            json!({"type":"output_text","text":"Account:"}),
            json!({"type":"output_text","text":"123456"}),
        ];
        if with_refusal {
            blocks.push(json!({"type":"refusal","refusal":"no"}));
        }
        let raw = json!({"output":[{"type":"message","content":blocks}]});
        let codec: Arc<dyn LlmResponseCodec> = Arc::new(OpenAIResponsesCodec);
        let result = sanitize(
            raw,
            LlmSanitizeResponseContext::for_response_codec(Some(codec.clone())),
        )
        .await
        .unwrap();
        if with_refusal {
            assert!(
                result.is_none(),
                "a cross-block replacement cannot be attributed safely"
            );
        } else {
            let response = codec.decode_response(&result.unwrap()).unwrap();
            assert_eq!(response.response_text().as_deref(), Some("[REDACTED]"));
        }
    }
}

#[tokio::test]
async fn chat_redaction_drops_token_copies_only_when_choice_text_changes() {
    use nemo_relay_codecs::openai_chat::OpenAIChatStreamingCodec;
    use nemo_relay_types::codec::streaming::StreamingCodec;

    for field in ["content", "refusal"] {
        let chunk = json!({"choices":[{"index":0, "delta":{(field): "123456"},
            "logprobs":{(field):[{"token":"123456","bytes":[49,50,51,52,53,54],
                "top_logprobs":[{"token":"alternative","bytes":[97]}]}]}}]});
        let stream = OpenAIChatStreamingCodec::new();
        stream.borrowed_collector().unwrap()(&chunk).unwrap();
        let raw = stream.finalizer()();
        for (action, path, pattern, changed) in [
            ("remove", "/message".to_string(), None, true),
            (
                "regex_replace",
                "/message".to_string(),
                Some("123456"),
                true,
            ),
            (
                "regex_replace",
                format!("/choices/0/message/{field}"),
                Some("123456"),
                true,
            ),
            (
                "regex_replace",
                "/message".to_string(),
                Some("no match"),
                false,
            ),
        ] {
            let backend = CompiledBuiltinBackend::new(
                BuiltinBackendConfig {
                    action: action.into(),
                    pattern: pattern.map(str::to_owned),
                    replacement: pattern.map(|_| "[redacted]".into()),
                    target_paths: vec![path],
                    ..Default::default()
                },
                None,
            )
            .unwrap();
            let sanitize = crate::builtin::llm_sanitize_response_callback(backend);
            let result = sanitize(
                raw.clone(),
                LlmSanitizeResponseContext::for_response_codec(Some(Arc::new(OpenAIChatCodec))),
            )
            .await
            .unwrap()
            .unwrap();
            let choice = &result["choices"][0];
            if changed {
                assert!(choice.get("logprobs").is_none());
                assert!(!result.to_string().contains("123456"));
                assert!(!result.to_string().contains("[49,50,51,52,53,54]"));
            } else {
                assert_eq!(choice["logprobs"], chunk["choices"][0]["logprobs"]);
            }
        }
    }
}

#[tokio::test]
async fn custom_chat_codecs_drop_logprobs_when_message_is_removed() {
    let backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "remove".into(),
            target_paths: vec!["/message".into()],
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let sanitize = crate::builtin::llm_sanitize_response_callback(backend);
    let payload = json!({"choices":[{"message":{"role":"assistant","content":"123456"},
        "logprobs":{"content":[{"token":"123456","bytes":[49,50,51,52,53,54],
            "top_logprobs":[{"token":"alternative"}]}]}}]});
    for identity in [
        LlmCodecIdentity::Runtime("example.chat".into()),
        LlmCodecIdentity::Opaque,
    ] {
        let codec = IdentifiedRequestCodec {
            identity,
            inner: OpenAIChatCodec,
            redaction_enabled: true,
        };
        let context = LlmSanitizeResponseContext::for_response_codec(Some(Arc::new(codec)));
        let sanitized = sanitize(payload.clone(), context)
            .await
            .unwrap()
            .expect("edited response");
        let choice = sanitized["choices"][0].as_object().unwrap();
        assert!(choice["message"]["content"].is_null());
        assert!(!choice.contains_key("logprobs"));
    }
}

#[tokio::test]
async fn normalized_response_removal_preserves_survivor_positions_or_fails_closed() {
    let raw = json!({"status":"completed","output":[{
        "type":"message","content":[
            {"type":"output_text","text":"SECRET-first"},
            {"type":"refusal","refusal":"SECRET-refusal"},
            {"type":"output_text","text":"safe tail"}
        ]
    }]});
    let codec: Arc<dyn LlmResponseCodec> = Arc::new(OpenAIResponsesCodec);
    let parts = raw["output"][0]["content"].as_array().unwrap();
    for (target_paths, expected) in [
        (vec!["/message/0"], Some(&parts[1..])),
        (vec!["/message/0", "/message/1"], Some(&parts[2..])),
        (vec!["/message/0/text", "/message/1/refusal"], None),
    ] {
        let backend = crate::builtin::CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: "remove".into(),
                target_paths: target_paths
                    .iter()
                    .map(|path| String::from(*path))
                    .collect(),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let sanitize = crate::builtin::llm_sanitize_response_callback(backend);
        let sanitized = sanitize(
            raw.clone(),
            LlmSanitizeResponseContext::for_response_codec(Some(codec.clone())),
        )
        .await
        .unwrap();
        if let Some(expected) = expected {
            let sanitized = sanitized.expect("whole-part removal retains source positions");
            assert_eq!(
                sanitized["output"][0]["content"]
                    .as_array()
                    .unwrap()
                    .as_slice(),
                expected
            );
        } else {
            assert!(
                sanitized.is_none(),
                "removing a required field is unsupported"
            );
        }
    }
}

#[tokio::test]
async fn trajectory_refusal_projections_preserve_types_without_context_leaks() {
    let backend = trajectory_backend(None, "redact_all_leaves");
    let project_response =
        crate::builtin::trajectory_llm_response_projection_callback(backend.clone());
    let sanitize_event = crate::builtin::event_sanitize_callback(backend);
    for mixed in [false, true] {
        let cases: [(Arc<dyn LlmResponseCodec>, Json); 2] = [
            (
                Arc::new(OpenAIChatCodec),
                json!({
                    "id": "SECRET-id", "model": "trusted-model", "future": "SECRET-extension",
                    "choices": [{"message": {"role": "assistant",
                        "content": if mixed { json!("SECRET-text") } else { Json::Null },
                        "refusal": "SECRET-refusal", "future": "SECRET-message",
                        "tool_calls": [{"id": "call-1", "type": "function", "function": {"name": "lookup", "arguments": "{\"secret\":\"SECRET-arguments\"}"}}]
                    }, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5}
                }),
            ),
            (
                Arc::new(OpenAIResponsesCodec),
                json!({
                    "id": "SECRET-id", "model": "trusted-model", "status": "completed", "future": "SECRET-extension",
                    "output": [
                        {"type": "message", "content": if mixed {json!([
                            {"type": "output_text", "text": "SECRET-text", "future": "SECRET-part"},
                            {"type": "refusal", "refusal": "SECRET-refusal"}
                        ])} else {json!([{ "type": "refusal", "refusal": "SECRET-refusal" }])}},
                        {"type": "function_call", "call_id": "call-1", "name": "lookup", "arguments": "{\"secret\":\"SECRET-arguments\"}"},
                        {"type": "reasoning", "text": "SECRET-reasoning", "summary": []}
                    ],
                    "usage": {"input_tokens": 3, "output_tokens": 2, "total_tokens": 5}
                }),
            ),
        ];
        for (codec, raw) in cases {
            let projected_response = project_response(
                raw.clone(),
                LlmSanitizeResponseContext::for_response_codec(Some(codec.clone())),
            )
            .await
            .unwrap()
            .expect("trajectory response projection");
            let event = Event::Scope(ScopeEvent::new(
                BaseEvent::builder().name("trusted-provider").build(),
                ScopeCategory::End,
                Vec::new(),
                EventCategory::llm(),
                None,
            ));
            let fields = sanitize_event(
                Arc::new(event),
                EventSanitizeFields {
                    data: Some(raw.clone()),
                    category_profile: Some(
                        CategoryProfile::builder()
                            .annotated_response(Arc::new(codec.decode_response(&raw).unwrap()))
                            .build(),
                    ),
                    metadata: None,
                },
            )
            .await
            .unwrap();
            let profile = fields.category_profile.as_ref().unwrap();
            let annotated = profile.annotated_response.as_ref().unwrap();
            assert!(annotated.output().parts().any(|part| matches!(
                part.kind,
                nemo_relay_types::codec::content::ContentKind::Refusal("[REDACTED]")
            )));
            assert!(!serde_json::to_string(&fields).unwrap().contains("SECRET"));
            for projected in [projected_response, fields.data.unwrap()] {
                assert!(!projected.to_string().contains("SECRET"), "{projected}");
                let decoded = codec.decode_response(&projected).unwrap();
                let expected = if mixed {
                    "[REDACTED]\n[REDACTED]"
                } else {
                    "[REDACTED]"
                };
                assert_eq!(decoded.response_text().as_deref(), Some(expected));
                assert!(decoded.output().parts().any(|part| matches!(
                    part.kind,
                    nemo_relay_types::codec::content::ContentKind::Refusal("[REDACTED]")
                )));
                let call = &decoded.tool_calls.as_ref().unwrap()[0];
                assert_eq!(call.id, "call-1");
                assert_eq!(call.name, "lookup");
                assert_eq!(call.arguments, json!({}));
                assert_eq!(decoded.usage.unwrap().total_tokens, Some(5));
            }
        }
    }
}

#[tokio::test]
async fn runtime_and_opaque_codecs_opt_into_editing_and_clean_projection_independently_of_identity()
{
    for identity in [
        LlmCodecIdentity::Opaque,
        LlmCodecIdentity::Runtime("example.responses".into()),
    ] {
        for redaction_enabled in [false, true] {
            let codec = Arc::new(IdentifiedRequestCodec {
                identity: identity.clone(),
                inner: OpenAIResponsesCodec,
                redaction_enabled,
            });
            let request = LlmRequest {
                headers: serde_json::Map::new(),
                content: json!({"input":"SECRET request"}),
            };
            let response = json!({"output":[{"type":"message", "content":[{"type":"output_text", "text":"SECRET response"}]}]});
            let backend = crate::builtin::CompiledBuiltinBackend::new(
                BuiltinBackendConfig {
                    action: "regex_replace".into(),
                    pattern: Some("SECRET".into()),
                    replacement: Some("[REDACTED]".into()),
                    target_paths: vec!["/messages/0/content".into(), "/message".into()],
                    ..Default::default()
                },
                None,
            )
            .unwrap();
            let request_context = LlmSanitizeRequestContext::for_request_codec(Some(codec.clone()));
            let response_context = LlmSanitizeResponseContext::for_response_codec(Some(codec));
            let edited_request = crate::builtin::llm_sanitize_request_callback(backend.clone())(
                request.clone(),
                request_context.clone(),
            )
            .await
            .unwrap();
            let edited_response = crate::builtin::llm_sanitize_response_callback(backend)(
                response.clone(),
                response_context.clone(),
            )
            .await
            .unwrap();
            let trajectory = trajectory_backend(None, "redact_all_leaves");
            let projected_request = crate::builtin::trajectory_llm_request_projection_callback(
                trajectory.clone(),
            )(request, request_context)
            .await
            .unwrap();
            let projected_response = crate::builtin::trajectory_llm_response_projection_callback(
                trajectory,
            )(response, response_context)
            .await
            .unwrap();
            for value in [
                edited_request.map(|request| request.content),
                edited_response,
                projected_request.map(|request| request.content),
                projected_response,
            ] {
                assert_eq!(value.is_some(), redaction_enabled, "{identity:?}");
                if let Some(value) = value {
                    assert!(!value.to_string().contains("SECRET"), "{value}");
                }
            }
        }
    }
}

#[tokio::test]
async fn wire_removals_stay_attached_to_original_blocks_after_normalized_compaction() {
    let codec: Arc<dyn LlmResponseCodec> = Arc::new(OpenAIResponsesCodec);
    let ctx = LlmSanitizeResponseContext::for_response_codec(Some(codec));
    let backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "remove".into(),
            target_paths: vec![
                "/message/0".into(),
                "/output/0/content/1/annotations".into(),
            ],
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let payload = json!({"output":[{"type":"message","content":[
        {"type":"refusal","refusal":"remove me"},
        {"type":"output_text","text":"keep me","annotations":[{"secret":"private"}]},
        {"type":"output_text","text":"tail","annotations":[{"marker":"keep"}]}
    ]}]});
    let value = crate::builtin::llm_sanitize_response_callback(backend)(payload, ctx)
        .await
        .unwrap();
    let blocks = &value.unwrap()["output"][0]["content"];
    assert_eq!(blocks.as_array().unwrap().len(), 2);
    assert_eq!(blocks[0], json!({"type":"output_text","text":"keep me"}));
    assert_eq!(blocks[1]["annotations"], json!([{"marker":"keep"}]));
}

#[tokio::test]
async fn responses_refusal_edit_preserves_independently_hashed_output_text() {
    let codec: Arc<dyn LlmResponseCodec> = Arc::new(OpenAIResponsesCodec);
    let ctx = LlmSanitizeResponseContext::for_response_codec(Some(codec));
    let backend = CompiledBuiltinBackend::new(
        BuiltinBackendConfig {
            action: "hash".into(),
            target_paths: vec!["/output_text".into(), "/message/1/refusal".into()],
            ..Default::default()
        },
        None,
    )
    .unwrap();
    let payload = json!({"output_text":"probe","output":[{"type":"message","content":[
        {"type":"output_text","text":"probe"},
        {"type":"refusal","refusal":"different"}
    ]}]});
    let mut expected = payload.clone();
    expected["output_text"] = json!(crate::builtin::hex_sha256("probe"));
    expected["output"][0]["content"][1]["refusal"] = json!(crate::builtin::hex_sha256("different"));
    let result = crate::builtin::llm_sanitize_response_callback(backend)(payload, ctx)
        .await
        .unwrap();
    assert_eq!(result, Some(expected));
}

#[tokio::test]
async fn shared_response_fields_are_hashed_once_and_removed_extensions_preserve_the_response() {
    for (action, path) in [("hash", "/model"), ("remove", "/contact_email")] {
        let codec: Arc<dyn LlmResponseCodec> = Arc::new(OpenAIChatCodec);
        let ctx = LlmSanitizeResponseContext::for_response_codec(Some(codec));
        let backend = CompiledBuiltinBackend::new(
            BuiltinBackendConfig {
                action: action.into(),
                target_paths: vec![path.into()],
                ..Default::default()
            },
            None,
        )
        .unwrap();
        let payload = json!({"model":"probe","contact_email":"private","choices":[{"message":{"content":"keep"}}]});
        let mut expected = payload.clone();
        if action == "hash" {
            expected["model"] =
                json!("ba9c736f19e7f60b7f6764adb0b7908c0a2b394e09b6c09863528c7f2bc86095");
        } else {
            expected.as_object_mut().unwrap().remove("contact_email");
        }
        let result = crate::builtin::llm_sanitize_response_callback(backend)(payload, ctx)
            .await
            .unwrap();
        assert_eq!(result, Some(expected));
    }
}

#[derive(Clone, Copy)]
enum ProjectingWidgetCodec {
    Success,
    Fail,
}

impl LlmCodec for ProjectingWidgetCodec {
    fn decode(&self, request: &LlmRequest) -> nemo_relay_types::error::Result<AnnotatedLlmRequest> {
        OpenAIResponsesCodec.decode(&LlmRequest {
            headers: Default::default(),
            content: json!({"input":request.content["widget"]}),
        })
    }
    fn encode(
        &self,
        _: &AnnotatedLlmRequest,
        original: &LlmRequest,
    ) -> nemo_relay_types::error::Result<LlmRequest> {
        Ok(original.clone())
    }
    fn redaction(&self) -> Option<&dyn nemo_relay_types::codec::redaction::LlmRequestRedaction> {
        Some(self)
    }
}
impl nemo_relay_types::codec::redaction::LlmRequestRedaction for ProjectingWidgetCodec {
    fn covers_normalized_input(&self, _: &LlmRequest) -> bool {
        true
    }

    fn edit_request(
        &self,
        _: &LlmRequest,
        _: nemo_relay_types::codec::redaction::NormalizedEdits<'_>,
    ) -> nemo_relay_types::error::Result<Option<LlmRequest>> {
        Err(nemo_relay_types::error::FlowError::Internal(
            "private-codec-error".into(),
        ))
    }

    fn project_request(
        &self,
        _: &AnnotatedLlmRequest,
    ) -> nemo_relay_types::error::Result<Option<LlmRequest>> {
        if matches!(self, Self::Fail) {
            return Err(nemo_relay_types::error::FlowError::Internal(
                "private-codec-error".into(),
            ));
        }
        Ok(Some(LlmRequest {
            headers: Default::default(),
            content: json!({"widget":"approved request"}),
        }))
    }
}
impl LlmResponseCodec for ProjectingWidgetCodec {
    fn decode_response(
        &self,
        raw: &Json,
    ) -> nemo_relay_types::error::Result<nemo_relay_types::codec::response::AnnotatedLlmResponse>
    {
        OpenAIResponsesCodec
            .decode_response(&json!({"output_text":raw["widget"].as_str().unwrap_or("default")}))
    }
    fn redaction(&self) -> Option<&dyn nemo_relay_types::codec::redaction::LlmResponseRedaction> {
        Some(self)
    }
}
impl nemo_relay_types::codec::redaction::LlmResponseRedaction for ProjectingWidgetCodec {
    fn covers_normalized_output(&self, _: &Json) -> bool {
        true
    }

    fn edit_response(
        &self,
        _: &Json,
        _: nemo_relay_types::codec::redaction::NormalizedEdits<'_>,
    ) -> nemo_relay_types::error::Result<Option<Json>> {
        Err(nemo_relay_types::error::FlowError::Internal(
            "private-codec-error".into(),
        ))
    }

    fn project_response(
        &self,
        _: &nemo_relay_types::codec::response::AnnotatedLlmResponse,
    ) -> nemo_relay_types::error::Result<Option<Json>> {
        if matches!(self, Self::Fail) {
            return Err(nemo_relay_types::error::FlowError::Internal(
                "private-codec-error".into(),
            ));
        }
        Ok(Some(json!({"widget":"approved"})))
    }
}
#[tokio::test]
async fn managed_trajectory_publishes_the_opaque_codecs_clean_request_and_response() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();
    test_initialize_plugin_host_exact(plugin_config(
        json!({"mode":"builtin","builtin":{"preset":"trajectory_context"}}),
    ))
    .await
    .unwrap();
    let events = capture_events("widget-projection");
    for modified in [false, true] {
        let expected = if modified {
            crate::api::registry::register_llm_sanitize_response_guardrail(
                "change-projected-widget",
                200,
                Arc::new(|_, _| {
                    Box::pin(async { Ok(Some(json!({"widget":"SECRET introduced later"}))) })
                }),
            )
            .unwrap();
            json!({})
        } else {
            json!({"widget":"approved"})
        };
        let resp = json!({"widget":"SECRET"});
        let result = llm_call_execute(
            LlmCallExecuteParams::builder()
                .name("probe")
                .request(LlmRequest {
                    headers: Default::default(),
                    content: json!({"widget":"SECRET request"}),
                })
                .func(noop_openai_chat_exec_fn(resp))
                .codec(Arc::new(ProjectingWidgetCodec::Success))
                .response_codec(Arc::new(ProjectingWidgetCodec::Success))
                .build(),
        )
        .await
        .unwrap();
        let captured = captured_events_snapshot(&events);
        assert_eq!(result, json!({"widget":"SECRET"}));
        let captured = &captured[captured.len() - 2..];
        assert_eq!(
            captured[0].input().unwrap()["content"],
            json!({"widget":"approved request"})
        );
        assert_eq!(captured[1].output(), Some(&expected));
        assert!(!serde_json::to_string(&captured).unwrap().contains("SECRET"));
    }
    crate::api::registry::deregister_llm_sanitize_response_guardrail("change-projected-widget")
        .unwrap();
    deregister_subscriber("widget-projection").unwrap();
    test_close_plugin_host().unwrap();
}

#[test]
fn builtin_mask_with_url_detector_keeps_text_after_a_delimited_url() {
    let _guard = crate::plugins::pii_redaction::test_mutex().lock().unwrap();
    reset_runtime();
    setup_isolated_thread();

    futures::executor::block_on(test_initialize_plugin_host_exact(plugin_config(json!({
        "mode": "builtin",
        "codec": "openai_chat",
        "input": false,
        "output": false,
        "tool_input": true,
        "tool_output": false,
        "builtin": {
            "action": "mask",
            "detector": "url",
            "target_paths": ["/text"]
        }
    }))))
    .unwrap();

    let cases = [
        (
            r#"{"url":"https://example.com/a","status":"ok","count":3}"#,
            r#"{"url":"https://example.com/*","status":"ok","count":3}"#,
        ),
        (
            r#"<a href="https://example.com/a">docs</a><p>keep</p>"#,
            r#"<a href="https://example.com/*">docs</a><p>keep</p>"#,
        ),
        (
            "see <https://example.com/a>,<https://example.org/b>",
            "see <https://example.com/*>,<https://example.org/*>",
        ),
    ];

    let events = capture_events("pii-redaction-url-delimited-mask-events");
    let _handles = cases
        .iter()
        .map(|(input, _)| {
            tool_call(
                ToolCallParams::builder()
                    .name("fetch")
                    .args(json!({"text": input}))
                    .build(),
            )
            .unwrap()
        })
        .collect::<Vec<_>>();

    let captured_events = captured_events_snapshot(&events);
    assert_eq!(captured_events.len(), cases.len());
    for (event, (input, expected)) in captured_events.iter().zip(cases) {
        assert_eq!(
            event.input(),
            Some(&json!({"text": expected})),
            "input: {input}"
        );
    }

    deregister_subscriber("pii-redaction-url-delimited-mask-events").unwrap();
    test_close_plugin_host().unwrap();
}

async fn responses_echo_redaction(echoed: bool) -> Json {
    let mut assistant = json!({
        "type": "message",
        "role": "assistant",
        "content": [{"type": "output_text", "text": "SECRET reply", "annotations": []}]
    });
    if echoed {
        // OpenAI SDKs and the docs' manual-history pattern append
        // `response.output` items, which carry the item id and status.
        let item = assistant.as_object_mut().unwrap();
        item.insert("id".into(), json!("msg_123"));
        item.insert("status".into(), json!("completed"));
    }
    let request = LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({
            "model": "test-model",
            "input": [
                {"role": "user", "content": "SECRET question"},
                assistant,
                {"role": "user", "content": "next"}
            ]
        }),
    };
    let sanitize = chat_tool_argument_sanitizer(&["/messages/*/content/**"]);
    sanitize(
        request,
        LlmSanitizeRequestContext::for_request_codec(Some(Arc::new(OpenAIResponsesCodec))),
    )
    .await
    .unwrap()
    .expect("request payload must be retained")
    .content
}

#[tokio::test]
async fn responses_content_redaction_covers_echoed_output_messages() {
    for echoed in [false, true] {
        let content = responses_echo_redaction(echoed).await;
        let text = content.to_string();
        assert!(!text.contains("SECRET"), "echoed={echoed}: {text}");
    }
}

#[tokio::test]
async fn chat_tool_argument_redaction_covers_sdk_echoed_assistant_messages() {
    let arguments = json!({"customer": {"ids": {"ssn": "SECRET"}}}).to_string();
    let mut request = chat_tool_argument_request(&[&arguments]);
    // OpenAI SDKs echo the response message's empty fields when a client
    // appends `completion.choices[0].message` to the history.
    let message = request.content["messages"][0].as_object_mut().unwrap();
    message.insert("refusal".into(), Json::Null);
    message.insert("annotations".into(), json!([]));
    let sanitize = chat_tool_argument_sanitizer(&[
        "/messages/*/tool_calls/*/function/arguments/customer/ids/ssn",
    ]);

    let sanitized = sanitize(
        request,
        LlmSanitizeRequestContext::for_request_codec(Some(Arc::new(OpenAIChatCodec))),
    )
    .await
    .unwrap()
    .expect("valid structured arguments must retain the request payload");

    let arguments = sanitized.content["messages"][0]["tool_calls"][0]["function"]["arguments"]
        .as_str()
        .unwrap();
    assert_eq!(
        serde_json::from_str::<Json>(arguments).unwrap(),
        json!({"customer": {"ids": {"ssn": "[REDACTED]"}}})
    );
}
