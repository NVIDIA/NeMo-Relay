// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for runtime features in the NeMo Relay adaptive crate.

use super::*;

use std::sync::{Arc, Once};

use crate::acg::profile::{BlockStabilityScore, StabilityClass};
use crate::acg::prompt_ir::SpanId;
use crate::acg::stability::StabilityAnalysisResult;
use crate::config::{BackendSpec, StateConfig};
use crate::intercepts::AGENT_HINTS_HEADER_KEY;
use crate::trie::accumulator::AccumulatorState;
use crate::trie::serialization::TrieEnvelope;
use crate::types::metadata::{AgentHints, MetadataEnvelope, ParallelHint};
use crate::types::plan::{ExecutionPlan, ParallelGroup};
use crate::types::records::RunRecord;
use nemo_relay_runtime::api::event::{BaseEvent, EventCategory, ScopeCategory, ScopeEvent};
use nemo_relay_runtime::api::llm::{
    LlmCallExecuteParams, LlmRequest, LlmStreamCallExecuteParams, llm_call_execute,
    llm_request_intercepts, llm_stream_call_execute,
};
use nemo_relay_runtime::api::registry::{
    deregister_llm_execution_intercept, deregister_llm_request_intercept,
    deregister_llm_stream_execution_intercept, deregister_tool_execution_intercept,
    register_llm_execution_intercept, register_llm_request_intercept,
    register_llm_stream_execution_intercept, register_tool_execution_intercept,
    scope_deregister_llm_request_intercept, scope_register_llm_request_intercept,
};
use nemo_relay_runtime::api::runtime::ToolExecutionNextFn;
use nemo_relay_runtime::api::runtime::global_context;
use nemo_relay_runtime::api::runtime::{
    LlmExecutionNextFn, LlmStreamExecutionNextFn, NemoRelayContextState,
};
use nemo_relay_runtime::api::runtime::{LlmJsonStream, create_scope_stack, set_thread_scope_stack};
use nemo_relay_runtime::api::scope::{
    PopScopeParams, PushScopeParams, ScopeType, pop_scope, push_scope,
};
use nemo_relay_runtime::api::subscriber::{deregister_subscriber, register_subscriber};
use nemo_relay_runtime::api::tool::tool_call_execute;
use nemo_relay_types::error::FlowError;
use serde_json::json;
use tokio_stream::StreamExt;
use {
    crate::test_support::plugin_host::test_close_plugin_host,
    nemo_relay_plugin_host::rollback_registrations,
};
use {
    nemo_relay_plugin_host::ConfigPolicy, nemo_relay_plugin_host::DiagnosticLevel,
    nemo_relay_plugin_host::UnsupportedBehavior,
};

fn reset_global() {
    test_close_plugin_host().expect("test plugin host must close");
    let ctx = global_context();
    let mut state = ctx.write().unwrap();
    *state = NemoRelayContextState::new();
}

struct CoverageLogger;

impl log::Log for CoverageLogger {
    fn enabled(&self, metadata: &log::Metadata<'_>) -> bool {
        metadata.level() <= log::Level::Warn
    }

    fn log(&self, _record: &log::Record<'_>) {}

    fn flush(&self) {}
}

static COVERAGE_LOGGER: CoverageLogger = CoverageLogger;
static COVERAGE_LOGGER_INIT: Once = Once::new();

fn enable_warning_logs() {
    COVERAGE_LOGGER_INIT.call_once(|| {
        let _ = log::set_logger(&COVERAGE_LOGGER);
    });
    log::set_max_level(log::LevelFilter::Warn);
}

fn sample_plan(agent_id: &str) -> ExecutionPlan {
    ExecutionPlan {
        agent_id: agent_id.to_string(),
        parallel_groups: vec![ParallelGroup {
            group_id: "group-a".to_string(),
            tool_names: vec!["search".to_string()],
        }],
        metadata_template: MetadataEnvelope {
            run_id: Uuid::now_v7(),
            agent_id: agent_id.to_string(),
            parallel_hints: vec![ParallelHint {
                tool_name: "search".to_string(),
                group_id: "group-a".to_string(),
                explicit: true,
            }],
            extensions: json!({}),
        },
    }
}

fn long_text(token_count: usize) -> String {
    "x".repeat(token_count * 4)
}

fn layered_acg_request() -> LlmRequest {
    LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({
            "model": "claude-sonnet-4-20250514",
            "system": long_text(1400),
            "messages": [
                {"role": "user", "content": long_text(1500)},
                {"role": "user", "content": long_text(1600)}
            ]
        }),
    }
}

fn layered_acg_stability_result(observation_count: u32) -> StabilityAnalysisResult {
    let request = layered_acg_request();
    let annotated_request = nemo_relay_codecs::resolve::request_codec(
        nemo_relay_codecs::resolve::ProviderSurface::AnthropicMessages,
    )
    .decode(&request)
    .expect("fixture request should decode");
    let prompt_ir = crate::acg::ir_builder::build_prompt_ir(&annotated_request)
        .expect("fixture request should build prompt ir");
    StabilityAnalysisResult {
        scores: vec![
            BlockStabilityScore {
                span_id: SpanId("block-0".to_string()),
                classification: StabilityClass::Stable,
                score: 0.99,
                confidence: 0.95,
                observation_count,
            },
            BlockStabilityScore {
                span_id: SpanId("block-1".to_string()),
                classification: StabilityClass::Stable,
                score: 0.99,
                confidence: 0.9,
                observation_count,
            },
            BlockStabilityScore {
                span_id: SpanId("block-2".to_string()),
                classification: StabilityClass::Stable,
                score: 0.99,
                confidence: 0.85,
                observation_count,
            },
        ],
        stable_prefix_length: 3,
        stable_prefix_fingerprint: crate::acg::stability::profile_prefix_fingerprint(
            &prompt_ir,
            3,
            &crate::acg_profile::derive_acg_learning_key("agent-acg", &annotated_request),
        ),
        total_observations: observation_count,
    }
}

fn assert_already_registered(result: nemo_relay_types::error::Result<()>, name: &str) {
    match result {
        Err(FlowError::AlreadyExists(message)) => assert!(message.contains(name)),
        other => panic!("expected {name} to be registered, got {other:?}"),
    }
}

fn assert_subscriber_registered(name: &str) {
    assert_already_registered(register_subscriber(name, Arc::new(|_event| {})), name);
}

fn assert_subscriber_absent(name: &str) {
    register_subscriber(name, Arc::new(|_event| {})).unwrap();
    deregister_subscriber(name).unwrap();
}

fn assert_llm_request_intercept_registered(name: &str) {
    assert_already_registered(
        register_llm_request_intercept(
            name,
            i32::MAX,
            false,
            Arc::new(|_name, request, annotated| {
                Box::pin(async move {
                    Ok(
                        nemo_relay_runtime::api::llm::LlmRequestInterceptOutcome::new(
                            request, annotated,
                        ),
                    )
                })
            }),
        ),
        name,
    );
}

fn assert_llm_request_intercept_absent(name: &str) {
    register_llm_request_intercept(
        name,
        i32::MAX,
        false,
        Arc::new(|_name, request, annotated| {
            Box::pin(async move {
                Ok(
                    nemo_relay_runtime::api::llm::LlmRequestInterceptOutcome::new(
                        request, annotated,
                    ),
                )
            })
        }),
    )
    .unwrap();
    deregister_llm_request_intercept(name).unwrap();
}

fn assert_llm_execution_intercept_registered(name: &str) {
    assert_already_registered(
        register_llm_execution_intercept(
            name,
            i32::MAX,
            Arc::new(|_name, request, _context, next| next(request)),
        ),
        name,
    );
}

fn assert_llm_execution_intercept_absent(name: &str) {
    register_llm_execution_intercept(
        name,
        i32::MAX,
        Arc::new(|_name, request, _context, next| next(request)),
    )
    .unwrap();
    deregister_llm_execution_intercept(name).unwrap();
}

fn assert_llm_stream_execution_intercept_registered(name: &str) {
    assert_already_registered(
        register_llm_stream_execution_intercept(
            name,
            i32::MAX,
            Arc::new(|_name, request, _context, next| next(request)),
        ),
        name,
    );
}

fn assert_llm_stream_execution_intercept_absent(name: &str) {
    register_llm_stream_execution_intercept(
        name,
        i32::MAX,
        Arc::new(|_name, request, _context, next| next(request)),
    )
    .unwrap();
    deregister_llm_stream_execution_intercept(name).unwrap();
}

fn assert_tool_execution_intercept_registered(name: &str) {
    assert_already_registered(
        register_tool_execution_intercept(
            name,
            i32::MAX,
            Arc::new(|context, next| {
                Box::pin(async move { next(context.into_args()).await.map(Into::into) })
            }),
        ),
        name,
    );
}

fn assert_tool_execution_intercept_absent(name: &str) {
    register_tool_execution_intercept(
        name,
        i32::MAX,
        Arc::new(|context, next| {
            Box::pin(async move { next(context.into_args()).await.map(Into::into) })
        }),
    )
    .unwrap();
    deregister_tool_execution_intercept(name).unwrap();
}

struct SeedFailBackend;

impl StorageBackendDyn for SeedFailBackend {
    fn store_run_dyn<'a>(
        &'a self,
        _record: &'a RunRecord,
    ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async { Ok(()) })
    }

    fn load_plan_dyn<'a>(
        &'a self,
        _agent_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<ExecutionPlan>>> + Send + 'a>> {
        Box::pin(async {
            let malformed = serde_json::from_str::<ExecutionPlan>("null").unwrap_err();
            Err(AdaptiveError::Serialization(malformed))
        })
    }

    fn list_runs_dyn<'a>(
        &'a self,
        _agent_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Vec<RunRecord>>> + Send + 'a>> {
        Box::pin(async { Ok(vec![]) })
    }

    fn store_trie<'a>(
        &'a self,
        _agent_id: &'a str,
        _envelope: &'a TrieEnvelope,
    ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async { Ok(()) })
    }

    fn load_trie<'a>(
        &'a self,
        _agent_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<TrieEnvelope>>> + Send + 'a>> {
        Box::pin(async { Ok(None) })
    }

    fn store_accumulators<'a>(
        &'a self,
        _agent_id: &'a str,
        _state: &'a AccumulatorState,
    ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async { Ok(()) })
    }

    fn load_accumulators<'a>(
        &'a self,
        _agent_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<AccumulatorState>>> + Send + 'a>> {
        Box::pin(async { Ok(None) })
    }

    fn load_stability<'a>(
        &'a self,
        _agent_id: &'a str,
    ) -> Pin<Box<dyn Future<Output = Result<Option<StabilityAnalysisResult>>> + Send + 'a>> {
        Box::pin(async { Err(AdaptiveError::Storage("ACG seed failed".into())) })
    }
}

struct PartiallyFailingFeature;

impl AdaptiveFeature for PartiallyFailingFeature {
    fn register<'a>(
        &'a mut self,
        ctx: &'a mut RegistrationContext<'_>,
    ) -> Pin<Box<dyn Future<Output = Result<()>> + Send + 'a>> {
        Box::pin(async move {
            ctx.register_subscriber("partial_feature", Arc::new(|_event| {}))?;
            Err(AdaptiveError::Internal("feature boom".into()))
        })
    }
}

#[test]
fn build_learners_filters_unknown_entries() {
    let learners = build_learners(
        &AcgDiagnostics::default(),
        &RuntimeDiagnostics::default(),
        "agent-a",
        &["latency_sensitivity".to_string(), "unknown".to_string()],
        None,
    );
    assert_eq!(learners.len(), 1);
}

#[test]
fn adaptive_runtime_validate_config_covers_supported_warning_error_and_ignore_branches() {
    for (mode, provider) in [
        ("observe_only", "passthrough"),
        ("inject_hints", "anthropic"),
        ("schedule", "openai"),
    ] {
        let report = AdaptiveRuntime::validate_config(&AdaptiveConfig {
            state: Some(StateConfig {
                backend: BackendSpec::in_memory(),
            }),
            tool_parallelism: Some(ToolParallelismComponentConfig {
                mode: mode.to_string(),
                ..ToolParallelismComponentConfig::default()
            }),
            acg: Some(AcgComponentConfig {
                provider: provider.to_string(),
                ..AcgComponentConfig::default()
            }),
            ..AdaptiveConfig::default()
        });
        assert!(
            report.diagnostics.is_empty(),
            "{mode}/{provider} should not emit diagnostics: {:?}",
            report.diagnostics
        );
    }

    let missing_state = AdaptiveRuntime::validate_config(&AdaptiveConfig {
        telemetry: Some(TelemetryComponentConfig::default()),
        acg: Some(AcgComponentConfig::default()),
        ..AdaptiveConfig::default()
    });
    assert_eq!(
        missing_state
            .diagnostics
            .iter()
            .filter(
                |diag| diag.code == "adaptive.section_disabled_missing_state"
                    && diag.level == DiagnosticLevel::Warning
            )
            .count(),
        2
    );

    let errors = AdaptiveRuntime::validate_config(&AdaptiveConfig {
        version: 99,
        state: Some(StateConfig {
            backend: BackendSpec {
                kind: "unknown-backend".to_string(),
                config: serde_json::Map::new(),
            },
        }),
        tool_parallelism: Some(ToolParallelismComponentConfig {
            mode: "unsupported".to_string(),
            ..ToolParallelismComponentConfig::default()
        }),
        acg: Some(AcgComponentConfig {
            provider: "custom-provider".to_string(),
            ..AcgComponentConfig::default()
        }),
        policy: ConfigPolicy {
            unknown_component: UnsupportedBehavior::Error,
            unsupported_value: UnsupportedBehavior::Error,
            ..ConfigPolicy::default()
        },
        ..AdaptiveConfig::default()
    });
    assert!(errors.has_errors());
    assert!(errors.diagnostics.iter().any(
        |diag| diag.code == "adaptive.unknown_backend" && diag.level == DiagnosticLevel::Error
    ));
    assert!(
        errors
            .diagnostics
            .iter()
            .any(|diag| diag.field.as_deref() == Some("mode")
                && diag.level == DiagnosticLevel::Error)
    );
    assert!(
        errors
            .diagnostics
            .iter()
            .any(|diag| diag.field.as_deref() == Some("provider")
                && diag.level == DiagnosticLevel::Error)
    );

    let ignored = AdaptiveRuntime::validate_config(&AdaptiveConfig {
        version: 99,
        state: Some(StateConfig {
            backend: BackendSpec {
                kind: "unknown-backend".to_string(),
                config: serde_json::Map::new(),
            },
        }),
        tool_parallelism: Some(ToolParallelismComponentConfig {
            mode: "unsupported".to_string(),
            ..ToolParallelismComponentConfig::default()
        }),
        acg: Some(AcgComponentConfig {
            provider: "custom-provider".to_string(),
            ..AcgComponentConfig::default()
        }),
        policy: ConfigPolicy {
            unknown_component: UnsupportedBehavior::Ignore,
            unsupported_value: UnsupportedBehavior::Ignore,
            ..ConfigPolicy::default()
        },
        ..AdaptiveConfig::default()
    });
    assert!(ignored.diagnostics.is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn adaptive_runtime_new_rejects_invalid_configs_with_joined_errors() {
    let err = AdaptiveRuntime::new(AdaptiveConfig {
        version: 2,
        telemetry: Some(TelemetryComponentConfig::default()),
        policy: ConfigPolicy {
            unsupported_value: UnsupportedBehavior::Error,
            ..ConfigPolicy::default()
        },
        ..AdaptiveConfig::default()
    })
    .await
    .unwrap_err();

    match err {
        AdaptiveError::InvalidConfig(message) => assert!(!message.is_empty()),
        other => panic!("unexpected error: {other}"),
    }
}

#[tokio::test(flavor = "current_thread")]
async fn registration_context_take_event_receiver_only_allows_one_consumer() {
    let _lock = crate::TEST_GLOBAL_CONTEXT_MUTEX.lock().await;
    reset_global();

    let mut runtime = AdaptiveRuntime::new(AdaptiveConfig::default())
        .await
        .unwrap();
    let mut ctx = RegistrationContext::new(&mut runtime);

    assert!(ctx.take_event_receiver().is_ok());
    let err = ctx.take_event_receiver().unwrap_err();
    assert!(
        matches!(err, AdaptiveError::Internal(message) if message.contains("telemetry already registered"))
    );
}

#[tokio::test(flavor = "current_thread")]
async fn telemetry_feature_registers_subscriber_and_starts_drain_task() {
    let _lock = crate::TEST_GLOBAL_CONTEXT_MUTEX.lock().await;
    reset_global();

    let mut runtime = AdaptiveRuntime::new(AdaptiveConfig {
        state: Some(StateConfig {
            backend: BackendSpec::in_memory(),
        }),
        ..AdaptiveConfig::default()
    })
    .await
    .unwrap();
    let mut feature = TelemetryFeature::new(
        &AcgDiagnostics::default(),
        &RuntimeDiagnostics::default(),
        TelemetryComponentConfig {
            subscriber_name: Some("adaptive_feature_test_subscriber".into()),
            learners: vec!["latency_sensitivity".into()],
        },
        "agent-telemetry".into(),
        Uuid::now_v7(),
        None,
    );
    let name = feature.subscriber_name.clone();

    let mut registrations = {
        let mut ctx = RegistrationContext::new(&mut runtime);
        feature.register(&mut ctx).await.unwrap();
        ctx.finish()
    };
    assert!(runtime.drain_task.is_some());
    assert_subscriber_registered(&name);

    rollback_registrations(&mut registrations);
    assert_subscriber_absent(&name);
    let handle = runtime
        .drain_task
        .take()
        .expect("telemetry registration must start a drain task")
        .handle;
    drop(runtime);
    tokio::time::timeout(Duration::from_secs(1), handle)
        .await
        .expect("drain task must stop after its subscriber is deregistered")
        .expect("drain task must complete cleanly");
}

#[tokio::test(flavor = "current_thread")]
async fn telemetry_feature_requires_backend() {
    let _lock = crate::TEST_GLOBAL_CONTEXT_MUTEX.lock().await;
    reset_global();

    let mut runtime = AdaptiveRuntime::new(AdaptiveConfig::default())
        .await
        .unwrap();
    let mut feature = TelemetryFeature::new(
        &AcgDiagnostics::default(),
        &RuntimeDiagnostics::default(),
        TelemetryComponentConfig::default(),
        "agent-telemetry".into(),
        Uuid::now_v7(),
        None,
    );
    let mut ctx = RegistrationContext::new(&mut runtime);

    let err = feature.register(&mut ctx).await.unwrap_err();
    assert!(
        matches!(err, AdaptiveError::InvalidConfig(message) if message.contains("telemetry requires state backend"))
    );
}

#[tokio::test(flavor = "current_thread")]
async fn adaptive_hints_feature_registers_request_intercept() {
    let _lock = crate::TEST_GLOBAL_CONTEXT_MUTEX.lock().await;
    reset_global();

    let mut runtime = AdaptiveRuntime::new(AdaptiveConfig::default())
        .await
        .unwrap();
    runtime.hot_cache = Arc::new(RwLock::new(HotCache {
        plan: None,
        trie: None,
        agent_hints_default: Some(AgentHints {
            osl: 10,
            iat: 20,
            priority: 3,
            latency_sensitivity: 2.0,
            prefix_id: "agent-a-d0".to_string(),
            total_requests: 4,
        }),
        acg_profiles: std::collections::HashMap::new(),
        acg_profile_observation_counts: std::collections::HashMap::new(),
        acg_stability: None,
        acg_observation_count: 0,
    }));

    let mut feature = AdaptiveHintsFeature::new(
        AdaptiveHintsComponentConfig {
            priority: 7,
            break_chain: true,
            ..AdaptiveHintsComponentConfig::default()
        },
        runtime.hot_cache.clone(),
        "agent-a".into(),
        Uuid::now_v7(),
    );
    let name = feature.name.clone();

    let mut ctx = RegistrationContext::new(&mut runtime);
    feature.register(&mut ctx).await.unwrap();
    assert_llm_request_intercept_registered(&name);

    let request = llm_request_intercepts(
        "model",
        LlmRequest {
            headers: serde_json::Map::new(),
            content: json!({}),
        },
    )
    .await
    .unwrap();
    assert!(request.request.headers.contains_key(AGENT_HINTS_HEADER_KEY));

    let mut registrations = ctx.finish();
    rollback_registrations(&mut registrations);
    assert_llm_request_intercept_absent(&name);
}

#[tokio::test(flavor = "current_thread")]
async fn tool_parallelism_feature_registers_execution_intercept() {
    let _lock = crate::TEST_GLOBAL_CONTEXT_MUTEX.lock().await;
    reset_global();

    let mut runtime = AdaptiveRuntime::new(AdaptiveConfig::default())
        .await
        .unwrap();
    runtime.hot_cache = Arc::new(RwLock::new(HotCache {
        plan: Some(sample_plan("agent-tools")),
        trie: None,
        agent_hints_default: None,
        acg_profiles: std::collections::HashMap::new(),
        acg_profile_observation_counts: std::collections::HashMap::new(),
        acg_stability: None,
        acg_observation_count: 0,
    }));

    let mut feature = ToolParallelismFeature::new(
        ToolParallelismComponentConfig {
            priority: 11,
            ..ToolParallelismComponentConfig::default()
        },
        runtime.hot_cache.clone(),
        Uuid::now_v7(),
    );
    let name = feature.name.clone();

    let mut ctx = RegistrationContext::new(&mut runtime);
    feature.register(&mut ctx).await.unwrap();
    assert_tool_execution_intercept_registered(&name);

    let next: ToolExecutionNextFn = Arc::new(|args| Box::pin(async move { Ok(args.into()) }));
    let result = tool_call_execute(
        nemo_relay_runtime::api::tool::ToolCallExecuteParams::builder()
            .name("search")
            .args(json!({"query": "coverage"}))
            .func(next)
            .build(),
    )
    .await
    .unwrap();
    assert_eq!(result.result["query"], json!("coverage"));

    let mut registrations = ctx.finish();
    rollback_registrations(&mut registrations);
    assert_tool_execution_intercept_absent(&name);
}

#[tokio::test(flavor = "current_thread")]
async fn adaptive_runtime_register_survives_hot_cache_seed_failures() {
    let _lock = crate::TEST_GLOBAL_CONTEXT_MUTEX.lock().await;
    reset_global();
    enable_warning_logs();

    let config = AdaptiveConfig {
        adaptive_hints: Some(AdaptiveHintsComponentConfig::default()),
        acg: Some(AcgComponentConfig {
            provider: "passthrough".to_string(),
            ..AcgComponentConfig::default()
        }),
        ..AdaptiveConfig::default()
    };
    let context = acg_diagnostics_context(4, 8);
    let report = validate_config(&config);
    let (event_tx, event_rx) = tokio::sync::mpsc::unbounded_channel();
    let mut runtime = AdaptiveRuntime {
        diagnostic_context: context.clone(),
        diagnostics: AcgDiagnostics::default(),
        runtime_diagnostics: RuntimeDiagnostics::default(),
        config,
        report,
        registered_agent_id: None,
        backend: Some(Arc::new(SeedFailBackend)),
        hot_cache: Arc::new(RwLock::new(HotCache {
            plan: None,
            trie: None,
            agent_hints_default: None,
            acg_profiles: std::collections::HashMap::new(),
            acg_profile_observation_counts: std::collections::HashMap::new(),
            acg_stability: None,
            acg_observation_count: 0,
        })),
        cache_diagnostics_tracker: Arc::new(RwLock::new(CacheDiagnosticsTracker::default())),
        pending_events: Arc::new(AtomicUsize::new(0)),
        event_tx: Some(event_tx),
        event_rx: Some(event_rx),
        drain_task: None,
        drain_status: None,
        registered: false,
        runtime_id: Uuid::now_v7(),
        bound_scopes: Arc::new(RwLock::new(HashSet::new())),
        registrations: vec![],
    };

    runtime.register().await.unwrap();
    assert!(runtime.registered);
    assert!(!runtime.registrations.is_empty());
    let snapshot = acg_snapshot(&context);
    let [event] = &snapshot.events[..] else {
        panic!("expected one shared plan seed failure");
    };
    assert_eq!(event.code(), "adaptive.plan_seed_failed");
    assert_eq!(
        event.classification.failure_class(),
        Some("execution_failed")
    );
    assert_eq!(
        event.detail.as_ref().unwrap().message,
        "Could not decode the persisted execution plan during activation"
    );
    runtime.deregister().unwrap();
    assert!(
        acg_snapshot(&context)
            .components
            .iter()
            .find(|c| c.identity.key == "adaptive.runtime")
            .unwrap()
            .closed_at
            .is_some()
    );
}

#[tokio::test(flavor = "current_thread")]
async fn adaptive_runtime_register_is_idempotent_for_active_features() {
    let _lock = crate::TEST_GLOBAL_CONTEXT_MUTEX.lock().await;
    reset_global();

    let mut runtime = AdaptiveRuntime::new(AdaptiveConfig {
        adaptive_hints: Some(AdaptiveHintsComponentConfig::default()),
        tool_parallelism: Some(ToolParallelismComponentConfig::default()),
        ..AdaptiveConfig::default()
    })
    .await
    .unwrap();

    runtime.register().await.unwrap();
    let registrations_after_first = runtime.registrations.len();
    runtime.register().await.unwrap();

    assert_eq!(registrations_after_first, 2);
    assert_eq!(runtime.registrations.len(), registrations_after_first);

    runtime.deregister().unwrap();
    assert!(!runtime.registered);
    assert!(runtime.registrations.is_empty());
}

#[tokio::test(flavor = "current_thread")]
async fn adaptive_runtime_register_rolls_back_when_telemetry_receiver_is_missing() {
    let _lock = crate::TEST_GLOBAL_CONTEXT_MUTEX.lock().await;
    reset_global();

    let mut runtime = AdaptiveRuntime::new(AdaptiveConfig {
        state: Some(StateConfig {
            backend: BackendSpec::in_memory(),
        }),
        telemetry: Some(TelemetryComponentConfig::default()),
        ..AdaptiveConfig::default()
    })
    .await
    .unwrap();
    runtime.event_rx = None;

    let err = runtime.register().await.unwrap_err();
    assert!(
        matches!(err, AdaptiveError::Internal(message) if message.contains("telemetry already registered"))
    );
    assert!(!runtime.registered);
    assert!(runtime.drain_task.is_none());
}

#[tokio::test(flavor = "current_thread")]
async fn registration_context_registers_all_supported_callback_types() {
    let _lock = crate::TEST_GLOBAL_CONTEXT_MUTEX.lock().await;
    reset_global();

    let mut runtime = AdaptiveRuntime::new(AdaptiveConfig::default())
        .await
        .unwrap();
    let mut ctx = RegistrationContext::new(&mut runtime);

    ctx.register_subscriber("adaptive_test_subscriber", Arc::new(|_event| {}))
        .unwrap();
    ctx.register_llm_request_intercept(
        "adaptive_test_request",
        5,
        false,
        Arc::new(|_name, request, annotated| {
            Box::pin(async move {
                Ok(
                    nemo_relay_runtime::api::llm::LlmRequestInterceptOutcome::new(
                        request, annotated,
                    ),
                )
            })
        }),
    )
    .unwrap();
    ctx.register_llm_execution_intercept(
        "adaptive_test_execution",
        6,
        Arc::new(|_name, request, _context, _next| Box::pin(async move { Ok(request.content) })),
    )
    .unwrap();
    ctx.register_llm_stream_execution_intercept(
        "adaptive_test_stream",
        7,
        Arc::new(|_name, request, _context, _next| {
            Box::pin(async move {
                Ok(LlmJsonStream::new(tokio_stream::iter(vec![Ok(
                    request.content
                )])))
            })
        }),
    )
    .unwrap();
    ctx.register_tool_execution_intercept(
        "adaptive_test_tool",
        8,
        Arc::new(|context, _next| Box::pin(async move { Ok(context.into_args().into()) })),
    )
    .unwrap();

    let mut registrations = ctx.finish();
    assert_subscriber_registered("adaptive_test_subscriber");
    assert_llm_request_intercept_registered("adaptive_test_request");
    assert_llm_execution_intercept_registered("adaptive_test_execution");
    assert_llm_stream_execution_intercept_registered("adaptive_test_stream");
    assert_tool_execution_intercept_registered("adaptive_test_tool");

    rollback_registrations(&mut registrations);
}

#[tokio::test(flavor = "current_thread")]
async fn adaptive_runtime_helper_methods_cover_report_wait_for_idle_and_feature_filtering() {
    let config = AdaptiveConfig {
        agent_id: Some("explicit-agent".into()),
        telemetry: Some(TelemetryComponentConfig {
            learners: vec!["tool_parallelism".into(), "acg".into()],
            ..TelemetryComponentConfig::default()
        }),
        adaptive_hints: Some(AdaptiveHintsComponentConfig::default()),
        tool_parallelism: Some(ToolParallelismComponentConfig::default()),
        acg: Some(AcgComponentConfig::default()),
        ..AdaptiveConfig::default()
    };
    let runtime_without_backend = AdaptiveRuntime::new(config.clone()).await.unwrap();

    assert_eq!(runtime_without_backend.agent_id(), "explicit-agent");
    assert!(!runtime_without_backend.report().has_errors());
    assert_eq!(runtime_without_backend.pending_features("agent-a").len(), 2);
    assert_eq!(
        build_learners(
            &AcgDiagnostics::default(),
            &RuntimeDiagnostics::default(),
            "agent-a",
            &["tool_parallelism".to_string(), "acg".to_string()],
            config.acg.as_ref(),
        )
        .len(),
        2
    );

    runtime_without_backend
        .pending_events
        .store(1, Ordering::SeqCst);
    let pending = runtime_without_backend.pending_events.clone();
    let waiter = std::thread::spawn(move || {
        std::thread::sleep(Duration::from_millis(20));
        pending.store(0, Ordering::SeqCst);
    });
    runtime_without_backend.wait_for_idle();
    waiter.join().unwrap();

    let runtime_with_backend = AdaptiveRuntime::new(AdaptiveConfig {
        state: Some(StateConfig {
            backend: BackendSpec::in_memory(),
        }),
        ..config
    })
    .await
    .unwrap();
    assert_eq!(runtime_with_backend.pending_features("agent-a").len(), 4);
}

#[tokio::test(flavor = "current_thread")]
async fn acg_feature_registers_execution_and_stream_intercepts() {
    let _lock = crate::TEST_GLOBAL_CONTEXT_MUTEX.lock().await;
    reset_global();

    let mut runtime = AdaptiveRuntime::new(AdaptiveConfig::default())
        .await
        .unwrap();
    runtime.hot_cache = Arc::new(RwLock::new(HotCache {
        plan: None,
        trie: None,
        agent_hints_default: None,
        acg_profiles: std::collections::HashMap::new(),
        acg_profile_observation_counts: std::collections::HashMap::new(),
        acg_stability: Some(layered_acg_stability_result(6)),
        acg_observation_count: 6,
    }));
    let mut feature = AcgFeature::new(
        AcgComponentConfig {
            provider: "anthropic".into(),
            priority: 13,
            ..AcgComponentConfig::default()
        },
        runtime.hot_cache.clone(),
        runtime.bound_scopes.clone(),
        "agent-acg".into(),
        Uuid::now_v7(),
    );

    let execution_name = feature.execution_name.clone();
    let stream_name = feature.stream_name.clone();
    let bound_scopes = runtime.bound_scopes.clone();
    let mut ctx = RegistrationContext::new(&mut runtime);
    feature.register(&mut ctx).await.unwrap();

    assert_llm_execution_intercept_registered(&execution_name);
    assert_llm_stream_execution_intercept_registered(&stream_name);

    let next: LlmExecutionNextFn = Arc::new(|request| Box::pin(async move { Ok(request.content) }));
    let rewritten = llm_call_execute(
        LlmCallExecuteParams::builder()
            .name("anthropic")
            .request(layered_acg_request())
            .func(next.clone())
            .model_name("claude-sonnet-4-20250514")
            .build(),
    )
    .await
    .unwrap();
    assert!(rewritten["system"][0]["cache_control"].is_object());

    let stream_next: LlmStreamExecutionNextFn = Arc::new(|request| {
        Box::pin(async move {
            let stream = LlmJsonStream::new(tokio_stream::iter(vec![Ok(request.content)]));
            Ok(stream)
        })
    });
    let mut stream = llm_stream_call_execute(
        LlmStreamCallExecuteParams::builder()
            .name("anthropic")
            .request(layered_acg_request())
            .func(stream_next.clone())
            .collector(Box::new(|_chunk| Ok(())))
            .finalizer(Box::new(|| json!({"done": true})))
            .model_name("claude-sonnet-4-20250514")
            .build(),
    )
    .await
    .unwrap();
    let stream_rewritten = stream.next().await.unwrap().unwrap();
    assert!(stream_rewritten["system"][0]["cache_control"].is_object());

    bound_scopes.write().unwrap().insert(Uuid::now_v7());
    let passthrough = llm_call_execute(
        LlmCallExecuteParams::builder()
            .name("anthropic")
            .request(layered_acg_request())
            .func(next)
            .model_name("claude-sonnet-4-20250514")
            .build(),
    )
    .await
    .unwrap();
    assert!(passthrough["system"].is_string());

    let mut stream = llm_stream_call_execute(
        LlmStreamCallExecuteParams::builder()
            .name("anthropic")
            .request(layered_acg_request())
            .func(stream_next)
            .collector(Box::new(|_chunk| Ok(())))
            .finalizer(Box::new(|| json!({"done": true})))
            .model_name("claude-sonnet-4-20250514")
            .build(),
    )
    .await
    .unwrap();
    let stream_passthrough = stream.next().await.unwrap().unwrap();
    assert!(stream_passthrough["system"].is_string());

    let mut registrations = ctx.finish();
    rollback_registrations(&mut registrations);
    assert_llm_execution_intercept_absent(&execution_name);
    assert_llm_stream_execution_intercept_absent(&stream_name);
}

#[tokio::test(flavor = "current_thread")]
async fn acg_feature_reports_execution_registration_conflicts() {
    let _lock = crate::TEST_GLOBAL_CONTEXT_MUTEX.lock().await;
    reset_global();

    let mut runtime = AdaptiveRuntime::new(AdaptiveConfig::default())
        .await
        .unwrap();
    let mut feature = AcgFeature::new(
        AcgComponentConfig {
            provider: "passthrough".to_string(),
            ..AcgComponentConfig::default()
        },
        runtime.hot_cache.clone(),
        runtime.bound_scopes.clone(),
        "agent-acg-conflict".to_string(),
        Uuid::now_v7(),
    );
    let execution_name = feature.execution_name.clone();
    register_llm_execution_intercept(
        &execution_name,
        1,
        Arc::new(|_name, request, _context, next| next(request)),
    )
    .unwrap();

    let error = {
        let mut ctx = RegistrationContext::new(&mut runtime);
        let error = feature.register(&mut ctx).await.unwrap_err();
        let mut registrations = ctx.finish();
        rollback_registrations(&mut registrations);
        error
    };
    assert!(error.to_string().contains(&execution_name));
    deregister_llm_execution_intercept(&execution_name).unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn adaptive_runtime_register_feature_rolls_back_partial_registrations_and_abort_handle() {
    let _lock = crate::TEST_GLOBAL_CONTEXT_MUTEX.lock().await;
    reset_global();

    let mut runtime = AdaptiveRuntime::new(AdaptiveConfig::default())
        .await
        .unwrap();
    {
        let mut ctx = RegistrationContext::new(&mut runtime);
        ctx.register_subscriber("existing_feature", Arc::new(|_event| {}))
            .unwrap();
        runtime.registrations = ctx.finish();
    }
    runtime.drain_task = Some(TelemetryDrainTask {
        handle: tokio::spawn(async move {
            tokio::time::sleep(Duration::from_secs(60)).await;
        }),
        runtime: tokio::runtime::Handle::current(),
    });
    runtime.registered = true;

    let mut feature: Box<dyn AdaptiveFeature> = Box::new(PartiallyFailingFeature);
    let err = runtime.register_feature(&mut feature).await.unwrap_err();

    assert!(matches!(err, AdaptiveError::Internal(message) if message.contains("feature boom")));
    assert!(!runtime.registered);
    assert!(runtime.drain_task.is_none());
    assert!(runtime.registrations.is_empty());
    assert_subscriber_absent("existing_feature");
    assert_subscriber_absent("partial_feature");
}

#[tokio::test(flavor = "current_thread")]
async fn bind_scope_requires_an_agent_id_and_acg_configuration_after_registration() {
    let _lock = crate::TEST_GLOBAL_CONTEXT_MUTEX.lock().await;
    reset_global();

    let mut runtime = AdaptiveRuntime::new(AdaptiveConfig::default())
        .await
        .unwrap();
    runtime.registered = true;
    let scope_uuid = Uuid::now_v7();

    let error = runtime.bind_scope(scope_uuid).unwrap_err();
    assert!(matches!(
        error,
        AdaptiveError::Internal(message) if message.contains("missing registered agent id")
    ));

    runtime.registered_agent_id = Some("agent-without-acg".to_string());
    let error = runtime.bind_scope(scope_uuid).unwrap_err();
    assert!(matches!(
        error,
        AdaptiveError::InvalidConfig(message) if message.contains("does not enable scope-bound ACG")
    ));
}

#[tokio::test(flavor = "current_thread")]
async fn bind_scope_reports_duplicate_scope_intercept_registration() {
    let _lock = crate::TEST_GLOBAL_CONTEXT_MUTEX.lock().await;
    reset_global();
    set_thread_scope_stack(create_scope_stack());

    let mut runtime = AdaptiveRuntime::new(AdaptiveConfig {
        agent_id: Some("scope-conflict-agent".into()),
        state: Some(StateConfig {
            backend: BackendSpec::in_memory(),
        }),
        acg: Some(AcgComponentConfig::default()),
        ..AdaptiveConfig::default()
    })
    .await
    .unwrap();
    runtime.register().await.unwrap();
    let scope = push_scope(
        PushScopeParams::builder()
            .name("scope-conflict")
            .scope_type(ScopeType::Agent)
            .build(),
    )
    .unwrap();
    let name = runtime.acg_scope_registration_name(scope.uuid);
    scope_register_llm_request_intercept(
        &scope.uuid,
        &name,
        1,
        false,
        Arc::new(|_name, request, annotated| {
            Box::pin(async move {
                Ok(
                    nemo_relay_runtime::api::llm::LlmRequestInterceptOutcome::new(
                        request, annotated,
                    ),
                )
            })
        }),
    )
    .unwrap();

    let error = runtime.bind_scope(scope.uuid).unwrap_err();
    assert!(matches!(
        error,
        AdaptiveError::RegistrationFailed(message)
            if message.contains("scope-bound ACG llm request intercept")
    ));

    assert!(scope_deregister_llm_request_intercept(&scope.uuid, &name).unwrap());
    pop_scope(PopScopeParams::builder().handle_uuid(&scope.uuid).build()).unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn adaptive_runtime_shutdown_is_a_clean_noop_after_deregister() {
    let mut runtime = AdaptiveRuntime::new(AdaptiveConfig::default())
        .await
        .unwrap();
    runtime.deregister().unwrap();
    runtime.shutdown().await.unwrap();
}

#[tokio::test(flavor = "current_thread")]
async fn adaptive_runtime_shutdown_drains_queued_telemetry() {
    let _lock = crate::TEST_GLOBAL_CONTEXT_MUTEX.lock().await;
    reset_global();

    let agent_id = "shutdown-drain-agent";
    let mut runtime = AdaptiveRuntime::new(AdaptiveConfig {
        agent_id: Some(agent_id.into()),
        state: Some(StateConfig {
            backend: BackendSpec::in_memory(),
        }),
        telemetry: Some(TelemetryComponentConfig::default()),
        ..AdaptiveConfig::default()
    })
    .await
    .unwrap();
    runtime.register().await.unwrap();
    let backend = runtime.backend.as_ref().unwrap().clone();
    queue_completed_agent_run(&mut runtime);

    runtime.shutdown().await.unwrap();

    assert_eq!(backend.list_runs_dyn(agent_id).await.unwrap().len(), 1);
}

#[tokio::test(flavor = "current_thread", start_paused = true)]
async fn adaptive_runtime_shutdown_aborts_stalled_telemetry_after_timeout() {
    let mut runtime = AdaptiveRuntime::new(AdaptiveConfig::default())
        .await
        .unwrap();
    let context = acg_diagnostics_context(1, 8);
    runtime.config.telemetry = Some(Default::default());
    runtime.runtime_diagnostics = RuntimeDiagnostics::new(&context, &runtime.config, true);
    let handle = tokio::spawn(std::future::pending::<()>());
    let abort_handle = handle.abort_handle();
    runtime.drain_task = Some(TelemetryDrainTask {
        handle,
        runtime: tokio::runtime::Handle::current(),
    });
    let started = tokio::time::Instant::now();

    runtime.shutdown().await.unwrap();
    tokio::task::yield_now().await;

    assert!(started.elapsed() >= TELEMETRY_DRAIN_TIMEOUT);
    assert!(abort_handle.is_finished());
    assert_eq!(
        acg_snapshot(&context).events[0].code(),
        "adaptive.drain_timeout"
    );
}

#[tokio::test]
async fn deregister_reports_failed_drain_with_pending_work() {
    let context = acg_diagnostics_context(1, 8);
    let mut runtime = AdaptiveRuntime::new(AdaptiveConfig::default())
        .await
        .unwrap();
    runtime.config.telemetry = Some(Default::default());
    runtime.runtime_diagnostics = RuntimeDiagnostics::new(&context, &runtime.config, true);
    runtime.pending_events.store(1, Ordering::SeqCst);
    let task = tokio::spawn(async { panic!("private failure") });
    let status = task.abort_handle();
    RegistrationContext::new(&mut runtime).set_drain_task(task, tokio::runtime::Handle::current());
    runtime.deregister().unwrap();
    tokio::time::timeout(Duration::from_secs(1), async {
        while !status.is_finished() || acg_snapshot(&context).events.is_empty() {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
    runtime.wait_for_idle();
    let snapshot = acg_snapshot(&context);
    assert_eq!(snapshot.events.len(), 1);
    assert_eq!(snapshot.events[0].code(), "adaptive.drain_failed");
    assert!(
        !serde_json::to_string(&snapshot)
            .unwrap()
            .contains("private failure")
    );
}

#[tokio::test(flavor = "current_thread")]
async fn adaptive_runtime_deregister_drains_queued_telemetry() {
    let _lock = crate::TEST_GLOBAL_CONTEXT_MUTEX.lock().await;
    reset_global();

    let agent_id = "deregister-drain-agent";
    let mut runtime = AdaptiveRuntime::new(AdaptiveConfig {
        agent_id: Some(agent_id.into()),
        state: Some(StateConfig {
            backend: BackendSpec::in_memory(),
        }),
        telemetry: Some(TelemetryComponentConfig::default()),
        ..AdaptiveConfig::default()
    })
    .await
    .unwrap();
    runtime.register().await.unwrap();
    let backend = runtime.backend.as_ref().unwrap().clone();
    queue_completed_agent_run(&mut runtime);

    runtime.deregister().unwrap();

    tokio::time::timeout(Duration::from_secs(1), async {
        while backend.list_runs_dyn(agent_id).await.unwrap().is_empty() {
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
    })
    .await
    .expect("deregistered telemetry drain must finish queued runs");

    assert_eq!(backend.list_runs_dyn(agent_id).await.unwrap().len(), 1);
}

#[test]
fn adaptive_runtime_deregister_drains_telemetry_outside_block_on() {
    let _lock = crate::TEST_GLOBAL_CONTEXT_MUTEX.blocking_lock();
    reset_global();

    let agent_id = "deregister-outside-block-on-agent";
    let tokio_runtime = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .unwrap();
    let (mut runtime, backend) = tokio_runtime.block_on(async {
        let mut runtime = AdaptiveRuntime::new(AdaptiveConfig {
            agent_id: Some(agent_id.into()),
            state: Some(StateConfig {
                backend: BackendSpec::in_memory(),
            }),
            telemetry: Some(TelemetryComponentConfig::default()),
            ..AdaptiveConfig::default()
        })
        .await
        .unwrap();
        runtime.register().await.unwrap();
        let backend = runtime.backend.as_ref().unwrap().clone();
        (runtime, backend)
    });
    queue_completed_agent_run(&mut runtime);

    runtime.deregister().unwrap();

    tokio_runtime.block_on(async {
        tokio::time::timeout(Duration::from_secs(1), async {
            while backend.list_runs_dyn(agent_id).await.unwrap().is_empty() {
                tokio::time::sleep(Duration::from_millis(5)).await;
            }
        })
        .await
        .expect("deregistered telemetry drain must finish queued runs outside block_on");

        assert_eq!(backend.list_runs_dyn(agent_id).await.unwrap().len(), 1);
    });
}

fn queue_completed_agent_run(runtime: &mut AdaptiveRuntime) {
    let run_uuid = Uuid::now_v7();
    let events = [
        Event::Scope(ScopeEvent::new(
            BaseEvent::builder().uuid(run_uuid).name("agent").build(),
            ScopeCategory::Start,
            Vec::new(),
            EventCategory::agent(),
            None,
        )),
        Event::Scope(ScopeEvent::new(
            BaseEvent::builder().uuid(run_uuid).name("agent").build(),
            ScopeCategory::End,
            Vec::new(),
            EventCategory::agent(),
            None,
        )),
    ];
    let tx = runtime.event_tx.as_ref().unwrap().clone();
    for event in events {
        runtime.pending_events.fetch_add(1, Ordering::SeqCst);
        tx.send(event).unwrap();
    }
    drop(tx);
}

fn acg_diagnostics_context(max_components: usize, max_extensions: usize) -> Diagnostics {
    use nemo_relay_diagnostics::{DiagnosticLimits, DiagnosticsSettings};
    Diagnostics::from_settings(
        Diagnostics::default().source().clone(),
        DiagnosticsSettings {
            enabled: true,
            limits: DiagnosticLimits {
                max_components,
                max_extensions,
                ..Default::default()
            },
        },
    )
    .unwrap()
}

fn acg_snapshot(context: &Diagnostics) -> nemo_relay_diagnostics::DiagnosticSnapshot {
    context
        .snapshot(&Default::default())
        .unwrap()
        .to_snapshot()
        .unwrap()
}

#[tokio::test]
async fn acg_diagnostics_register_on_first_healthy_request_facts() {
    let context = acg_diagnostics_context(1, 4);
    let runtime = AdaptiveRuntime::new_with_diagnostics(AdaptiveConfig::default(), Some(&context))
        .await
        .unwrap();
    assert!(acg_snapshot(&context).components.is_empty());
    assert!(
        runtime
            .build_cache_request_facts("agent", "openai", &Default::default())
            .is_some()
    );
    let snapshot = acg_snapshot(&context);
    assert!(snapshot.events.is_empty());
    assert_eq!(snapshot.coverage.loss.components_rejected.value.get(), 0);
    assert_eq!(snapshot.components.len(), 1);
    let row = &snapshot.components[0];
    assert_eq!(row.identity.key, "adaptive.acg");
    assert!(row.closed_at.is_none());
    drop(runtime);
    assert!(acg_snapshot(&context).components[0].closed_at.is_some());
}

#[tokio::test(start_paused = true)]
async fn acg_diagnostics_request_facts_retry_after_component_capacity_recovers() {
    let context = acg_diagnostics_context(1, 4);
    let blocker = context
        .register_component(nemo_relay_diagnostics::ComponentRegistration::new(
            "busy",
            &[],
        ))
        .unwrap();
    let runtime = AdaptiveRuntime::new_with_diagnostics(AdaptiveConfig::default(), Some(&context))
        .await
        .unwrap();
    let facts = || runtime.build_cache_request_facts("agent", "openai", &Default::default());
    assert!(facts().is_some());
    assert!(
        std::panic::catch_unwind(|| {
            let _guard = runtime.hot_cache.write().unwrap();
            panic!("poison hot cache");
        })
        .is_err()
    );
    for _ in 0..8 {
        assert!(facts().is_none());
    }
    let snapshot = acg_snapshot(&context);
    assert_eq!(snapshot.coverage.loss.components_rejected.value.get(), 1);
    assert!(snapshot.events.is_empty());

    drop(blocker);
    tokio::time::advance(Duration::from_millis(999)).await;
    assert!(facts().is_none());
    assert!(acg_snapshot(&context).events.is_empty());
    tokio::time::advance(Duration::from_millis(1)).await;
    assert!(facts().is_none());
    let snapshot = acg_snapshot(&context);
    assert_eq!(snapshot.components.len(), 1);
    assert_eq!(snapshot.components[0].identity.key, "adaptive.acg");
    assert_eq!(snapshot.events.len(), 1);
    assert_eq!(snapshot.events[0].code(), "acg.request_facts_failed");
}

#[tokio::test(start_paused = true)]
async fn acg_diagnostics_retry_missing_codes_and_preserve_admitted_evidence() {
    use nemo_relay_diagnostics::{DiagnosticOutcome, ExtensionRegistration, FailureClass};
    let context = acg_diagnostics_context(2, 4);
    let blocker = context
        .register_component(nemo_relay_diagnostics::ComponentRegistration::new(
            "busy",
            &[],
        ))
        .unwrap();
    blocker
        .register_extension(ExtensionRegistration {
            namespace: "busy",
            name: "occupied",
            description: "Occupy one extension",
            allowed_classes: &[FailureClass::ExecutionFailed],
            outcome: DiagnosticOutcome::Failure,
        })
        .unwrap()
        .unwrap();
    let diagnostics = AcgDiagnostics::new(Some(&context), true);
    diagnostics.record(Operation::RequestFacts, Failure::BuildPromptIr);
    let initial = acg_snapshot(&context);
    assert_eq!(initial.events.len(), 1);
    assert_eq!(initial.coverage.loss.keys_rejected.value.get(), 1);
    drop(blocker);
    diagnostics.record(Operation::Learn, Failure::PersistLearningState);
    assert_eq!(acg_snapshot(&context).events.len(), 1);
    assert_eq!(
        acg_snapshot(&context)
            .coverage
            .loss
            .classifications_overflowed
            .value
            .get(),
        1
    );
    tokio::time::advance(Duration::from_secs(1)).await;
    diagnostics.record(Operation::Learn, Failure::PersistLearningState);
    let snapshot = acg_snapshot(&context);
    assert_eq!(snapshot.events.len(), 2);
    assert!(
        snapshot
            .events
            .iter()
            .any(|e| e.code() == "acg.learning_failed")
    );
    assert!(
        snapshot
            .events
            .iter()
            .all(|e| e.component == initial.events[0].component)
    );
    assert_eq!(snapshot.coverage.loss.keys_rejected.value.get(), 1);
}

#[test]
fn acg_diagnostics_concurrent_first_failures_share_one_recorder() {
    let context = acg_diagnostics_context(1, 4);
    let diagnostics = AcgDiagnostics::new(Some(&context), false);
    let start = std::sync::Barrier::new(8);
    std::thread::scope(|scope| {
        for _ in 0..8 {
            scope.spawn(|| {
                start.wait();
                diagnostics.record(Operation::RequestFacts, Failure::BuildPromptIr);
            });
        }
    });
    let snapshot = acg_snapshot(&context);
    assert_eq!(snapshot.events.len(), 8);
    assert_eq!(snapshot.components.len(), 1);
    assert_eq!(snapshot.coverage.loss.components_rejected.value.get(), 0);
}

#[tokio::test(start_paused = true)]
async fn adaptive_runtime_diagnostics_recover_only_on_a_later_failure() {
    let _lock = crate::TEST_GLOBAL_CONTEXT_MUTEX.lock().await;
    reset_global();
    let context = acg_diagnostics_context(1, 4);
    let unrelated_context = acg_diagnostics_context(1, 4);
    let blocker = context
        .register_component(nemo_relay_diagnostics::ComponentRegistration::new(
            "busy",
            &[],
        ))
        .unwrap();
    let config = AdaptiveConfig {
        adaptive_hints: Some(AdaptiveHintsComponentConfig::default()),
        ..AdaptiveConfig::default()
    };
    let mut runtime = AdaptiveRuntime::new_with_diagnostics(config, Some(&context))
        .await
        .unwrap();
    runtime.register().await.unwrap();
    let request = || LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({"messages": "request-secret"}),
    };
    assert!(acg_snapshot(&context).events.is_empty());
    assert!(
        acg_snapshot(&context)
            .components
            .iter()
            .all(|c| c.identity.key != "adaptive.runtime")
    );
    drop(blocker);
    tokio::time::advance(Duration::from_secs(1)).await;

    let healthy = llm_request_intercepts("model", request()).await.unwrap();
    assert_eq!(healthy.request, request());
    assert!(
        acg_snapshot(&context)
            .components
            .iter()
            .all(|c| c.identity.key != "adaptive.runtime")
    );

    assert!(
        std::panic::catch_unwind(|| {
            let _guard = runtime.hot_cache.write().unwrap();
            panic!("poison adaptive hints cache");
        })
        .is_err()
    );
    let poisoned = llm_request_intercepts("model", request()).await.unwrap();
    assert_eq!(poisoned.request, request());
    let snapshot = acg_snapshot(&context);
    let [event] = &snapshot.events[..] else {
        panic!("expected one hint lookup failure after recovery");
    };
    assert_eq!(event.code(), "adaptive.hints_lookup_failed");
    assert_eq!(event.classification.failure_class(), Some("invalid_state"));
    assert!(acg_snapshot(&unrelated_context).events.is_empty());
    assert!(
        !serde_json::to_string(&snapshot)
            .unwrap()
            .contains("request-secret")
    );
    runtime.deregister().unwrap();
    assert!(
        acg_snapshot(&context)
            .components
            .iter()
            .find(|c| c.identity.key == "adaptive.runtime")
            .unwrap()
            .closed_at
            .is_some()
    );
}

#[test]
fn runtime_counts_failures_when_only_some_codes_fit() {
    let context = acg_diagnostics_context(1, 1);
    let config = AdaptiveConfig {
        telemetry: Some(Default::default()),
        ..Default::default()
    };
    let diagnostics = RuntimeDiagnostics::new(&context, &config, true);
    for _ in 0..2 {
        diagnostics.failed(RuntimeOperation::TelemetryDelivery, "dropped event");
    }
    diagnostics.failed(RuntimeOperation::RunPersist, "failed write");
    let snapshot = acg_snapshot(&context);
    assert_eq!(snapshot.events.len(), 1);
    assert_eq!(snapshot.events[0].code(), "adaptive.run_persist_failed");
    assert_eq!(
        snapshot
            .coverage
            .loss
            .classifications_overflowed
            .value
            .get(),
        2
    );
}

#[tokio::test]
async fn hints_report_only_total_injection_failure() {
    let context = acg_diagnostics_context(1, 2);
    let config = AdaptiveConfig {
        adaptive_hints: Some(Default::default()),
        ..Default::default()
    };
    let diagnostics = RuntimeDiagnostics::new(&context, &config, false);
    let runtime = AdaptiveRuntime::new(config).await.unwrap();
    runtime.hot_cache.write().unwrap().agent_hints_default =
        Some(crate::types::metadata::AgentHints {
            osl: 0,
            iat: 0,
            priority: 1,
            latency_sensitivity: 1.0,
            prefix_id: "test".into(),
            total_requests: 1,
        });
    for header in [true, false] {
        let intercept = AdaptiveHintsIntercept::new(runtime.hot_cache.clone(), "agent".into())
            .with_injection(header, "nvext.agent_hints")
            .with_diagnostics(diagnostics.clone())
            .into_request_fn();
        let request = LlmRequest {
            headers: Default::default(),
            content: json!({"nvext":"preserve"}),
        };
        let result = intercept("model".into(), request.clone(), None)
            .await
            .unwrap();
        assert_eq!(result.request.content, request.content);
        assert_eq!(!result.request.headers.is_empty(), header);
        assert_eq!(acg_snapshot(&context).events.len(), usize::from(!header));
    }
    assert_eq!(
        acg_snapshot(&context).events[0].code(),
        "adaptive.hints_injection_failed"
    );
}
