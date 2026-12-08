// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

#[cfg(unix)]
use std::os::unix::fs::PermissionsExt;

use nemo_relay_codecs::openai_chat::OpenAIChatCodec;
use nemo_relay_runtime::api::event::{BaseEvent, Event, MarkEvent, ScopeCategory};
use nemo_relay_runtime::api::optimization::{
    LlmOptimizationRecorder, record_llm_optimization_contribution, scope_llm_optimization_recorder,
};
use nemo_relay_runtime::api::runtime::{
    BuiltinLlmCodec, LlmCodecIdentity, LlmExecutionContext, LlmExecutionNextFn,
    LlmSanitizeRequestContext, LlmSanitizeResponseContext, MiddlewareContinuationLease,
    NemoRelayContextState, create_scope_stack,
};
use nemo_relay_runtime::api::tool::ToolExecutionResult;
use nemo_relay_types::codec::optimization::LlmOptimizationContribution;
use nemo_relay_types::codec::traits::{LlmCodec, LlmResponseCodec};
use nemo_relay_worker_proto::nvidia_worker_v1::invoke_response::Result as InvokeResult;
use nemo_relay_worker_proto::nvidia_worker_v1::invoke_stream_response::Item as StreamItem;
use nemo_relay_worker_proto::nvidia_worker_v1::plugin_worker_service_server::{
    PluginWorkerService as PluginWorker, PluginWorkerServiceServer as PluginWorkerServer,
};
use pb::{
    CancelInvocationRequest, CreateScopeStackRequest, DropScopeStackRequest, EmitMarkRequest,
    GetRuntimeDiagnosticsRequest, HandshakeRequest, HandshakeResponse, HealthRequest,
    HealthResponse, InvokeResponse, JsonValue, LlmNextRequest, LlmStreamNextRequest,
    PopScopeRequest, PushScopeRequest, RegisterRequest, RegisterResponse, Registration,
    ScopeContext, ScopeType as ProtoScopeType, ShutdownRequest, ToolNextRequest, ValidateRequest,
    ValidateResponse,
};
type LlmCodecDecodeRequest = pb::DecodeLlmCodecRequestRequest;
type LlmCodecEncodeRequest = pb::EncodeLlmCodecRequestRequest;
type LlmCodecDecodeResponse = pb::DecodeLlmCodecResponseRequest;
use nemo_relay_worker_proto::nvidia_worker_v1 as pb;
use serde_json::json;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::Request;
use tonic::transport::Server;

use super::*;

#[test]
#[cfg(unix)]
fn launches_verified_worker_with_its_relative_companion_file() {
    let artifact = crate::dynamic::native_library::NativeLibraryArtifact::new(
        "bin/probe.sh".into(),
        [
            (
                "bin/probe.sh".into(),
                b"#!/bin/sh\nread -r value < \"${0%/*}/../lib/value\"\n[ \"$value\" = verified ]\n"
                    .to_vec(),
            ),
            ("lib/value".into(), b"verified\n".to_vec()),
        ],
    )
    .unwrap();
    let command = StagedWorkerCommand::stage(artifact).unwrap();
    let temp = tempfile::tempdir().unwrap();
    let mut child = spawn_worker_process(WorkerProcessLaunch {
        forward_env: &[],
        worker_path: None,
        runtime: WorkerRuntime::Command,
        manifest_path: &temp.path().join("relay-plugin.toml"),
        environment_ref: None,
        allow_verified_snapshots: false,
        isolate_python: false,
        plugin_id: "tests.verified_worker",
        entrypoint: "bin/probe.sh",
        verified_command: Some(&command.executable),
        activation_id: "activation",
        auth_token: "token",
        host_endpoint: "http://127.0.0.1:1",
        worker_endpoint: "http://127.0.0.1:2",
        worker_endpoint_file: None,
        max_message_bytes: &WorkerCallbackMessageLimits::default(),
        stop: None,
    })
    .unwrap();
    assert!(child.wait().unwrap().success());
}

const ACTIVATION_ID: &str = "activation-test";
const AUTH_TOKEN: &str = "auth-test";

/// Uses a worker-specific registry target so native gate tests can run concurrently.
#[tokio::test]
async fn worker_gate_control_enforces_activation_ownership_and_shutdown_cleanup() {
    let state = Arc::new(WorkerHostRuntimeState::new(
        ACTIVATION_ID.into(),
        AUTH_TOKEN.into(),
    ));
    struct GateCleanup(Arc<WorkerHostRuntimeState>);
    impl Drop for GateCleanup {
        /// Remove global gates even when a test assertion unwinds.
        fn drop(&mut self) {
            self.0.cleanup_conditional_middleware_guardrails();
        }
    }
    let _cleanup = GateCleanup(Arc::clone(&state));
    let service = WorkerHostRuntimeService {
        state: state.clone(),
    };
    let valid = RegisterConditionalMiddlewareGuardrailRequest {
        credentials: Some(pb::Credentials {
            activation_id: ACTIVATION_ID.into(),
            auth_token: AUTH_TOKEN.into(),
        }),
        registration: Some(pb::ConditionalMiddlewareGuardrailRegistration {
            name: "owned-gate".into(),
            kinds: vec![RegistrationSurface::Subscriber as i32],
            registration_name: "worker-fixture-subscriber".into(),
            reason: "disabled".into(),
            callback: false,
        }),
    };
    for (request, expected) in [
        (
            RegisterConditionalMiddlewareGuardrailRequest {
                credentials: Some(pb::Credentials {
                    activation_id: ACTIVATION_ID.into(),
                    auth_token: "wrong".into(),
                }),
                ..valid.clone()
            },
            tonic::Code::Unauthenticated,
        ),
        (
            RegisterConditionalMiddlewareGuardrailRequest {
                registration: Some(pb::ConditionalMiddlewareGuardrailRegistration {
                    kinds: vec![i32::MAX],
                    ..Default::default()
                }),
                ..valid.clone()
            },
            tonic::Code::InvalidArgument,
        ),
        (
            RegisterConditionalMiddlewareGuardrailRequest {
                registration: Some(pb::ConditionalMiddlewareGuardrailRegistration {
                    kinds: vec![],
                    ..Default::default()
                }),
                ..valid.clone()
            },
            tonic::Code::InvalidArgument,
        ),
    ] {
        assert_eq!(
            service
                .register_conditional_middleware_guardrail(Request::new(request))
                .await
                .unwrap_err()
                .code(),
            expected
        );
    }
    let handle = service
        .register_conditional_middleware_guardrail(Request::new(valid.clone()))
        .await
        .unwrap()
        .into_inner()
        .handle;
    assert!(
        !nemo_relay_runtime::api::registry::runtime_registration_is_enabled(
            RuntimeRegistrationKind::Subscriber,
            "worker-fixture-subscriber"
        )
    );
    assert_eq!(
        service
            .register_conditional_middleware_guardrail(Request::new(valid.clone()))
            .await
            .unwrap_err()
            .code(),
        tonic::Code::Internal
    );
    let foreign_service = WorkerHostRuntimeService {
        state: Arc::new(WorkerHostRuntimeState::new(
            "other-activation".into(),
            AUTH_TOKEN.into(),
        )),
    };
    let removal = DeregisterConditionalMiddlewareGuardrailRequest {
        handle: handle.clone(),
        credentials: Some(pb::Credentials {
            activation_id: ACTIVATION_ID.into(),
            auth_token: AUTH_TOKEN.into(),
        }),
    };
    let foreign = foreign_service
        .deregister_conditional_middleware_guardrail(Request::new(
            DeregisterConditionalMiddlewareGuardrailRequest {
                credentials: Some(pb::Credentials {
                    activation_id: "other-activation".into(),
                    auth_token: AUTH_TOKEN.into(),
                }),
                ..removal.clone()
            },
        ))
        .await
        .unwrap()
        .into_inner();
    assert!(!foreign.removed);
    assert_eq!(
        service
            .deregister_conditional_middleware_guardrail(Request::new(
                DeregisterConditionalMiddlewareGuardrailRequest {
                    credentials: Some(pb::Credentials {
                        activation_id: ACTIVATION_ID.into(),
                        auth_token: "wrong".into()
                    }),
                    ..removal.clone()
                }
            ))
            .await
            .unwrap_err()
            .code(),
        tonic::Code::Unauthenticated
    );
    assert!(
        service
            .deregister_conditional_middleware_guardrail(Request::new(removal.clone()))
            .await
            .unwrap()
            .into_inner()
            .removed
    );
    assert!(
        !service
            .deregister_conditional_middleware_guardrail(Request::new(removal))
            .await
            .unwrap()
            .into_inner()
            .removed
    );
    assert!(
        nemo_relay_runtime::api::registry::runtime_registration_is_enabled(
            RuntimeRegistrationKind::Subscriber,
            "worker-fixture-subscriber"
        )
    );
    service
        .register_conditional_middleware_guardrail(Request::new(valid.clone()))
        .await
        .unwrap();
    state.cleanup_conditional_middleware_guardrails();
    assert!(
        state
            .conditional_middleware_guardrails
            .lock()
            .unwrap()
            .is_empty()
    );
    assert!(
        nemo_relay_runtime::api::registry::runtime_registration_is_enabled(
            RuntimeRegistrationKind::Subscriber,
            "worker-fixture-subscriber"
        )
    );
    assert_eq!(
        service
            .register_conditional_middleware_guardrail(Request::new(valid))
            .await
            .unwrap_err()
            .code(),
        tonic::Code::Internal
    );
}

#[test]
fn worker_logging_authenticates_and_preserves_structured_records() {
    use nemo_relay_logging::{
        FileLogSinkConfig, LogFormat, LogLevel as RelayLogLevel, LogSinkConfig, LoggingConfig,
        init_logging,
    };

    let _logging = crate::test_support::lock_test_logging();
    let executor = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    executor.block_on(async {
        let directory = tempfile::tempdir().unwrap();
        let path = directory.path().join("worker.jsonl");
        let runtime = init_logging(&LoggingConfig {
            level: RelayLogLevel::Trace,
            stderr_enabled: false,
            sinks: vec![LogSinkConfig::File(FileLogSinkConfig {
                path: path.clone(),
                level: RelayLogLevel::Trace,
                format: LogFormat::Jsonl,
                ..FileLogSinkConfig::default()
            })],
            ..LoggingConfig::default()
        })
        .unwrap();
        let service = WorkerHostRuntimeService {
            state: Arc::new(WorkerHostRuntimeState::new(
                ACTIVATION_ID.into(),
                AUTH_TOKEN.into(),
            )),
        };
        let fields = json!({"nested": {"ok": true}, "ordinal": 9007199254740993_u64});
        for level in [
            LogLevel::Trace,
            LogLevel::Debug,
            LogLevel::Info,
            LogLevel::Warn,
            LogLevel::Error,
        ] {
            let _ack = service
                .log(Request::new(LogRequest {
                    level: level as i32,
                    target: "fixture.logging".into(),
                    message: "worker message".into(),
                    fields: Some(conversions::encode(fields.clone()).unwrap()),
                    credentials: Some(pb::Credentials {
                        activation_id: ACTIVATION_ID.into(),
                        auth_token: AUTH_TOKEN.into(),
                    }),
                }))
                .await
                .unwrap()
                .into_inner();
        }
        service
            .log(Request::new(LogRequest {
                level: LogLevel::Info as i32,
                message: "default target".into(),
                credentials: Some(pb::Credentials {
                    activation_id: ACTIVATION_ID.into(),
                    auth_token: AUTH_TOKEN.into(),
                }),
                ..LogRequest::default()
            }))
            .await
            .unwrap();
        runtime.shutdown();
        let records: Vec<Json> = std::fs::read_to_string(path)
            .unwrap()
            .lines()
            .map(|line| serde_json::from_str(line).unwrap())
            .filter(|record: &Json| {
                record["target"]
                    .as_str()
                    .is_some_and(|target| target.starts_with("nemo_relay.plugin.worker"))
            })
            .collect();
        assert_eq!(records.len(), 6);
        for (record, level) in records
            .iter()
            .zip(["trace", "debug", "info", "warn", "error"])
        {
            assert_eq!(record["level"], level);
            assert_eq!(record["target"], "nemo_relay.plugin.worker.fixture.logging");
            assert_eq!(record["message"], "worker message");
            assert_eq!(record["fields"], fields);
        }
        assert_eq!(records[5]["target"], "nemo_relay.plugin.worker");
    });
}

#[tokio::test]
async fn worker_logging_rejects_unauthorized_and_malformed_requests() {
    let service = WorkerHostRuntimeService {
        state: Arc::new(WorkerHostRuntimeState::new(
            ACTIVATION_ID.into(),
            AUTH_TOKEN.into(),
        )),
    };
    let valid = LogRequest {
        level: LogLevel::Info as i32,
        target: "fixture".into(),
        message: "message".into(),
        fields: None,
        credentials: Some(pb::Credentials {
            activation_id: ACTIVATION_ID.into(),
            auth_token: AUTH_TOKEN.into(),
        }),
    };
    for request in [
        LogRequest {
            credentials: Some(pb::Credentials {
                activation_id: "wrong".into(),
                auth_token: AUTH_TOKEN.into(),
            }),
            ..valid.clone()
        },
        LogRequest {
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: "wrong".into(),
            }),
            ..valid.clone()
        },
    ] {
        assert_eq!(
            service.log(Request::new(request)).await.unwrap_err().code(),
            tonic::Code::Unauthenticated
        );
    }
    let mut invalid = vec![
        LogRequest {
            level: 0,
            ..valid.clone()
        },
        LogRequest {
            level: i32::MAX,
            ..valid.clone()
        },
        LogRequest {
            fields: Some(pb::JsonObject {
                fields: std::collections::HashMap::from([(
                    "invalid".into(),
                    pb::JsonValue {
                        json: b"not-json".to_vec(),
                    },
                )]),
            }),
            ..valid.clone()
        },
    ];
    for target in ["x".repeat(257), "bad\ntarget".into(), "bad\0target".into()] {
        invalid.push(LogRequest {
            target,
            ..valid.clone()
        });
    }
    for _fields in [json!([]), json!(true), Json::Null] {
        invalid.push(LogRequest {
            fields: Some(pb::JsonObject {
                fields: std::collections::HashMap::from([(
                    "invalid".into(),
                    pb::JsonValue {
                        json: b"{".to_vec(),
                    },
                )]),
            }),
            ..valid.clone()
        });
    }
    for request in invalid {
        assert_eq!(
            service.log(Request::new(request)).await.unwrap_err().code(),
            tonic::Code::InvalidArgument
        );
    }
    let longest = "x".repeat(256);
    assert_eq!(
        worker_log_target(&longest).unwrap(),
        format!("nemo_relay.plugin.worker.{longest}")
    );
}

#[test]
fn worker_registration_kinds_round_trip_and_reject_non_registration_surfaces() {
    for (kind, surface) in [
        (
            RuntimeRegistrationKind::Subscriber,
            RegistrationSurface::Subscriber,
        ),
        (
            RuntimeRegistrationKind::EventMetadataInjector,
            RegistrationSurface::EventMetadataInjector,
        ),
        (
            RuntimeRegistrationKind::MarkSanitizeGuardrail,
            RegistrationSurface::MarkSanitizeGuardrail,
        ),
        (
            RuntimeRegistrationKind::ScopeSanitizeStartGuardrail,
            RegistrationSurface::ScopeSanitizeStartGuardrail,
        ),
        (
            RuntimeRegistrationKind::ScopeSanitizeEndGuardrail,
            RegistrationSurface::ScopeSanitizeEndGuardrail,
        ),
        (
            RuntimeRegistrationKind::ToolSanitizeRequestGuardrail,
            RegistrationSurface::ToolSanitizeRequestGuardrail,
        ),
        (
            RuntimeRegistrationKind::ToolSanitizeResponseGuardrail,
            RegistrationSurface::ToolSanitizeResponseGuardrail,
        ),
        (
            RuntimeRegistrationKind::ToolConditionalExecutionGuardrail,
            RegistrationSurface::ToolConditionalExecutionGuardrail,
        ),
        (
            RuntimeRegistrationKind::ToolRequestIntercept,
            RegistrationSurface::ToolRequestIntercept,
        ),
        (
            RuntimeRegistrationKind::ToolExecutionIntercept,
            RegistrationSurface::ToolExecutionIntercept,
        ),
        (
            RuntimeRegistrationKind::LlmSanitizeRequestGuardrail,
            RegistrationSurface::LlmSanitizeRequestGuardrail,
        ),
        (
            RuntimeRegistrationKind::LlmSanitizeResponseGuardrail,
            RegistrationSurface::LlmSanitizeResponseGuardrail,
        ),
        (
            RuntimeRegistrationKind::LlmConditionalExecutionGuardrail,
            RegistrationSurface::LlmConditionalExecutionGuardrail,
        ),
        (
            RuntimeRegistrationKind::LlmRequestIntercept,
            RegistrationSurface::LlmRequestIntercept,
        ),
        (
            RuntimeRegistrationKind::LlmExecutionIntercept,
            RegistrationSurface::LlmExecutionIntercept,
        ),
        (
            RuntimeRegistrationKind::LlmStreamExecutionIntercept,
            RegistrationSurface::LlmStreamExecutionIntercept,
        ),
    ] {
        assert_eq!(registration_surface_from_kind(kind), surface);
        assert_eq!(
            runtime_registration_kind_from_surface(surface).unwrap(),
            kind
        );
    }
    for surface in [
        RegistrationSurface::Unspecified,
        RegistrationSurface::ConditionalMiddlewareGuardrail,
    ] {
        assert_eq!(
            runtime_registration_kind_from_surface(surface)
                .unwrap_err()
                .code(),
            tonic::Code::InvalidArgument
        );
    }
}

#[test]
fn worker_runtime_rejects_gate_registration_after_cleanup() {
    let state = WorkerHostRuntimeState::new(ACTIVATION_ID.into(), AUTH_TOKEN.into());
    state.cleanup_conditional_middleware_guardrails();

    let error = state
        .register_owned_conditional_middleware_guardrail(
            "late-gate".into(),
            BTreeSet::from([RuntimeRegistrationKind::Subscriber]),
            "target-subscriber".into(),
            "disabled".into(),
            false,
        )
        .expect_err("gate registration after cleanup must fail");

    assert!(matches!(error, FlowError::NotFound(_)));
}

#[test]
fn worker_gate_cleanup_recovers_a_poisoned_ownership_lock() {
    let state = WorkerHostRuntimeState::new(ACTIVATION_ID.into(), AUTH_TOKEN.into());
    state
        .conditional_middleware_guardrails
        .lock()
        .expect("gate ownership lock")
        .insert(
            "gate-handle".into(),
            OwnedWorkerGate {
                restored: false,
                last_decision: Arc::default(),
                registration: Arc::new(WorkerGateRegistration {
                    spec: WorkerGateSpec {
                        name: "owned-gate".into(),
                        kinds: BTreeSet::new(),
                        registration_name: String::new(),
                        reason: String::new(),
                        callback: false,
                    },
                    qualified_name: "missing-global-gate".into(),
                }),
            },
        );
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let _guard = state
            .conditional_middleware_guardrails
            .lock()
            .expect("gate ownership lock");
        panic!("poison gate ownership lock");
    }));

    state.cleanup_conditional_middleware_guardrails();

    assert!(
        state
            .conditional_middleware_guardrails
            .lock()
            .unwrap_or_else(|error| error.into_inner())
            .is_empty()
    );
}

fn enable_operational_logs() {
    log::set_max_level(log::LevelFilter::Info);
}

#[tokio::test]
async fn continuation_context_preserves_optimization_recorder_across_tasks() {
    for producer in ["worker-unary-next", "worker-stream-next"] {
        let recorder = LlmOptimizationRecorder::default();
        let context = scope_llm_optimization_recorder(recorder.clone(), async {
            MiddlewareContinuationContext::capture()
        })
        .await;
        tokio::spawn(async move {
            context
                .run(async move {
                    tokio::task::yield_now().await;
                    assert!(record_llm_optimization_contribution(
                        LlmOptimizationContribution::new(producer, "worker_next")
                    ));
                })
                .await;
        })
        .await
        .unwrap();
        let contributions: Vec<_> = recorder
            .unemitted_with_timestamps()
            .into_iter()
            .map(|(value, _)| value)
            .collect();
        assert_eq!(contributions.len(), 1);
        assert_eq!(contributions[0].producer, producer);
    }
}

#[test]
/// Allows aliases at the managed environment path while rejecting arbitrary locations.
fn python_environment_resolution_requires_lifecycle_managed_path() {
    enable_operational_logs();
    let plugin_id = "acme.python";
    let digest = Sha256::digest(plugin_id.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let temp = tempfile::tempdir().unwrap();
    let managed = temp.path().join(MANAGED_ENVIRONMENTS_DIR).join(digest);
    let python = resolve_python_executable(plugin_id, managed.to_str(), None).unwrap();
    assert!(python.starts_with(&managed));

    let outside = std::env::temp_dir().join("unmanaged-python-environment");
    let error = resolve_python_executable(plugin_id, outside.to_str(), None)
        .expect_err("an arbitrary environment path should be rejected");
    assert!(
        error
            .to_string()
            .contains("is not the lifecycle-managed path")
    );

    #[cfg(unix)]
    {
        use std::os::unix::fs::symlink;

        let target = temp.path().join("symlink-target");
        std::fs::create_dir_all(&target).unwrap();
        std::fs::create_dir_all(managed.parent().unwrap()).unwrap();
        symlink(&target, &managed).unwrap();

        assert_eq!(
            resolve_python_executable(plugin_id, managed.to_str(), None).unwrap(),
            python
        );
    }
}

#[test]
fn python_worker_launch_requires_authorization_for_the_same_windows_snapshot() {
    use base64::Engine;

    let temp = tempfile::tempdir().unwrap();
    let snapshot = temp.path().join("snapshot");
    let manifest = snapshot.join("runtime").join("relay-plugin.toml");
    let environment = snapshot.join("e");
    let other_environment = temp.path().join("other-snapshot").join("e");
    std::fs::create_dir_all(&environment).unwrap();
    std::fs::create_dir_all(&other_environment).unwrap();
    let plugin_id = "acme.python";
    let encoding = base64::engine::general_purpose::URL_SAFE_NO_PAD;
    let legacy_name = encoding.encode(Sha256::digest(plugin_id.as_bytes()));
    let legacy_environment = environment.join(&legacy_name);
    let other_legacy_environment = other_environment.join(&legacy_name);
    let wrong_legacy_hash = environment.join(encoding.encode(Sha256::digest(b"another.plugin")));
    let limits = WorkerCallbackMessageLimits::default();

    for (environment, allow_verified_snapshots, expect_missing_interpreter) in [
        (&environment, true, cfg!(windows)),
        (&environment, false, false),
        (&other_environment, true, false),
        (&legacy_environment, true, cfg!(windows)),
        (&legacy_environment, false, false),
        (&other_legacy_environment, true, false),
        (&wrong_legacy_hash, true, false),
    ] {
        let error = spawn_worker_process(WorkerProcessLaunch {
            forward_env: &[],
            worker_path: None,
            runtime: WorkerRuntime::Python,
            manifest_path: &manifest,
            environment_ref: Some(environment.to_str().unwrap()),
            allow_verified_snapshots,
            isolate_python: false,
            plugin_id,
            entrypoint: "acme_worker:create_plugin",
            verified_command: None,
            activation_id: "activation",
            auth_token: "token",
            host_endpoint: "http://127.0.0.1:1",
            worker_endpoint: "http://127.0.0.1:2",
            worker_endpoint_file: None,
            max_message_bytes: &limits,
            stop: None,
        })
        .expect_err("the snapshot has no Python interpreter");

        if expect_missing_interpreter {
            let interpreter = environment.join("Scripts").join("python.exe");
            let expected = format!(
                "configured Python worker environment interpreter '{}' does not exist",
                interpreter.display()
            );
            assert!(
                matches!(&error, PluginError::RegistrationFailed(message) if message == &expected),
                "{error}"
            );
        } else {
            assert!(
                matches!(&error, PluginError::InvalidConfig(message)
                    if message.contains("is not the lifecycle-managed path")),
                "{error}"
            );
        }
    }
}

#[test]
fn python_worker_launch_clears_host_python_environment() {
    enable_operational_logs();
    let mut command = Command::new("python");
    clear_host_python_environment(&mut command);
    let removed = command
        .get_envs()
        .filter_map(|(key, value)| value.is_none().then_some(key))
        .collect::<Vec<_>>();
    for key in ["PYTHONHOME", "PYTHONPATH", "VIRTUAL_ENV"] {
        assert!(removed.contains(&std::ffi::OsStr::new(key)));
    }
}

/// Preserves interpreter selection and forwards endpoint and transport settings.
#[cfg(unix)]
#[test]
fn python_worker_process_launch_uses_the_managed_interpreter_and_endpoint_file() {
    const CHILD: &str = "RELAY_FORWARD_LAUNCH_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "plugin::dynamic::worker::tests::python_worker_process_launch_uses_the_managed_interpreter_and_endpoint_file", "--nocapture"])
            .env(CHILD, "1")
            .env("NEMO_RELAY_WORKER_TOKEN", "stale token")
            .env("NEMO_RELAY_WORKER_ENDPOINT_FILE", "stale path")
            .env("RELAY_FORWARD_LAUNCH", "forwarded value")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }

    let plugin_id = "acme.python.launch";
    let digest = Sha256::digest(plugin_id.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let temp = tempfile::tempdir().unwrap();
    let managed = temp.path().join(MANAGED_ENVIRONMENTS_DIR).join(digest);
    let interpreter = managed.join("bin/python");
    std::fs::create_dir_all(interpreter.parent().unwrap()).unwrap();
    let probe = temp.path().join("launch-probe");
    std::fs::write(
        &interpreter,
        format!(
            "#!/bin/sh\nprintf '%s\\n%s\\n%s\\n%s\\n%s\\n' \"$0\" \"$NEMO_RELAY_WORKER_ENDPOINT_FILE\" \"$NEMO_RELAY_WORKER_MAX_MESSAGE_BYTES\" \"$NEMO_RELAY_WORKER_TOKEN\" \"$RELAY_FORWARD_LAUNCH\" > '{}'\nexit 0\n",
            probe.display()
        ),
    )
    .unwrap();
    let mut permissions = std::fs::metadata(&interpreter).unwrap().permissions();
    permissions.set_mode(0o755);
    std::fs::set_permissions(&interpreter, permissions).unwrap();

    let endpoint_file = temp.path().join("worker-endpoint");
    for endpoint in [Some(endpoint_file.as_path()), None] {
        let mut child = spawn_worker_process(WorkerProcessLaunch {
            forward_env: &["NEMO_RELAY_*".into(), "RELAY_FORWARD_LAUNCH".into()],
            worker_path: None,
            runtime: WorkerRuntime::Python,
            manifest_path: &temp.path().join("plugin.toml"),
            environment_ref: managed.to_str(),
            allow_verified_snapshots: false,
            isolate_python: false,
            plugin_id,
            entrypoint: "acme_worker:create_plugin",
            verified_command: None,
            activation_id: "activation",
            auth_token: "token",
            host_endpoint: "http://127.0.0.1:1",
            worker_endpoint: "http://127.0.0.1:2",
            worker_endpoint_file: endpoint,
            max_message_bytes: &WorkerCallbackMessageLimits {
                default_bytes: 16 * 1024 * 1024,
                ..Default::default()
            },
            stop: None,
        })
        .unwrap();
        assert!(child.wait().unwrap().success());
        let recorded = std::fs::read_to_string(&probe).unwrap();
        let mut lines = recorded.lines();
        assert_eq!(lines.next(), interpreter.to_str());
        assert_eq!(
            lines.next(),
            Some(endpoint.and_then(Path::to_str).unwrap_or(""))
        );
        assert_eq!(lines.next(), Some("16777216"));
        assert_eq!(lines.next(), Some("token"));
        assert_eq!(lines.next(), Some("forwarded value"));
        assert_eq!(lines.next(), None);
    }
}

#[cfg(not(unix))]
#[test]
fn empty_worker_endpoint_announcement_is_retried() {
    let temp = tempfile::tempdir().unwrap();
    let announcement = temp.path().join("worker-endpoint");
    let missing = temp.path().join("missing-endpoint");
    let directory = temp.path().join("endpoint-directory");
    std::fs::create_dir(&directory).unwrap();

    assert_eq!(
        normalize_worker_tcp_endpoint(" tcp://127.0.0.1:50051 ").unwrap(),
        "http://127.0.0.1:50051"
    );
    assert_eq!(
        normalize_worker_tcp_endpoint("http://127.0.0.1:50051").unwrap(),
        "http://127.0.0.1:50051"
    );
    assert!(normalize_worker_tcp_endpoint("tcp://").is_err());
    assert!(normalize_worker_tcp_endpoint("https://127.0.0.1").is_err());
    assert!(
        resolve_worker_connect_endpoint(&WorkerConnectEndpoint::Announced(missing))
            .unwrap()
            .is_none()
    );
    assert!(resolve_worker_connect_endpoint(&WorkerConnectEndpoint::Announced(directory)).is_err());
    std::fs::write(&announcement, "").unwrap();

    let endpoint = WorkerConnectEndpoint::Announced(announcement);
    assert!(
        resolve_worker_connect_endpoint(&endpoint)
            .unwrap()
            .is_none(),
        "an empty announcement file is a transient publication state"
    );
}

fn test_worker_error() -> WorkerError {
    WorkerError {
        code: "worker.failed".into(),
        message: "boom".into(),
        retryable: false,
        downstream_continuation_id: None,
        http_status: None,
    }
}

#[test]
fn worker_protocol_error_and_json_helpers_preserve_failure_semantics() {
    let error = test_worker_error();
    assert!(matches!(
        worker_error_to_flow(error.clone()),
        FlowError::Internal(message) if message.contains("worker.failed")
    ));
    assert!(matches!(
        worker_error_to_plugin(error, "fallback"),
        PluginError::RegistrationFailed(message) if message.contains("worker.failed")
    ));
    assert_eq!(
        json_from_invoke_response(InvokeResponse {
            result: Some(InvokeResult::ToolValue(pb::JsonValue {
                json: b"{\"ok\":true}".to_vec()
            })),
        })
        .unwrap(),
        serde_json::json!({"ok": true})
    );
    assert!(
        json_from_invoke_response(InvokeResponse {
            result: Some(InvokeResult::Error(test_worker_error())),
        })
        .is_err()
    );
}

#[test]
fn response_helpers_cover_json_and_guardrail_error_shapes() {
    enable_operational_logs();
    let worker_error = test_worker_error();

    let error = json_from_invoke_response(InvokeResponse {
        result: Some(InvokeResult::Error(worker_error.clone())),
    })
    .expect_err("json result worker error should surface");
    assert!(error.to_string().contains("worker.failed: boom"));

    let error = json_from_invoke_response(InvokeResponse {
        result: Some(InvokeResult::Error(worker_error.clone())),
    })
    .expect_err("top-level worker error should surface");
    assert!(error.to_string().contains("worker.failed: boom"));

    let error = json_from_invoke_response(InvokeResponse {
        result: Some(InvokeResult::Completed(())),
    })
    .expect_err("unexpected JSON result shape should fail");
    assert!(error.to_string().contains("unexpected callback result"));

    let error = json_from_invoke_response(InvokeResponse {
        result: Some(InvokeResult::ToolValue(pb::JsonValue {
            json: b"{".to_vec(),
        })),
    })
    .expect_err("invalid JSON envelope should fail");
    assert!(error.to_string().contains("invalid JSON"));

    assert_eq!(
        guardrail_from_invoke_response(InvokeResponse {
            result: Some(InvokeResult::Guardrail(test_guardrail(String::new()))),
        })
        .expect("empty block reason is allowed"),
        None
    );
    assert_eq!(
        guardrail_from_invoke_response(InvokeResponse {
            result: Some(InvokeResult::Guardrail(test_guardrail("blocked".into()))),
        })
        .expect("block reason should parse"),
        Some("blocked".into())
    );
    assert!(
        guardrail_from_invoke_response(InvokeResponse {
            result: Some(InvokeResult::Error(worker_error.clone())),
        })
        .expect_err("guardrail worker error should surface")
        .to_string()
        .contains("worker.failed")
    );
    assert!(
        guardrail_from_invoke_response(InvokeResponse {
            result: Some(InvokeResult::Completed(())),
        })
        .expect_err("unexpected guardrail shape should fail")
        .to_string()
        .contains("unexpected guardrail result")
    );
}

#[test]
fn response_helpers_cover_stream_optional_and_cancellation_errors() {
    enable_operational_logs();
    let worker_error = test_worker_error();

    assert!(
        json_from_stream_chunk(StreamChunk {
            item: Some(StreamItem::Error(worker_error.clone())),
        })
        .expect_err("stream worker error should surface")
        .to_string()
        .contains("worker.failed")
    );
    assert!(
        json_from_stream_chunk(StreamChunk {
            item: Some(StreamItem::Value(pb::JsonValue {
                json: b"{".to_vec()
            })),
        })
        .expect_err("invalid stream JSON envelope should fail")
        .to_string()
        .contains("invalid JSON")
    );
    assert!(
        json_from_stream_chunk(StreamChunk { item: None })
            .expect_err("empty stream chunk should fail")
            .to_string()
            .contains("validation error")
    );

    assert!(
        optional_json_from_invoke_response(InvokeResponse {
            result: Some(InvokeResult::Error(worker_error.clone())),
        })
        .unwrap_err()
        .to_string()
        .contains("worker.failed")
    );
    assert!(
        optional_json_from_invoke_response(InvokeResponse {
            result: Some(InvokeResult::ToolValue(pb::JsonValue {
                json: b"{".to_vec()
            })),
        })
        .unwrap_err()
        .to_string()
        .contains("invalid JSON")
    );
    assert_eq!(
        optional_json_from_invoke_response(InvokeResponse {
            result: Some(InvokeResult::Unchanged(())),
        })
        .expect("empty result must map to no replacement JSON"),
        None
    );
    assert!(
        optional_json_from_invoke_response(InvokeResponse {
            result: Some(InvokeResult::Guardrail(test_guardrail(String::new()))),
        })
        .unwrap_err()
        .to_string()
        .contains("unexpected callback result")
    );

    let typed_error = typed_json_result::<Json, pb::LlmNextResponse>(
        JSON_SCHEMA,
        Err(FlowError::Internal("typed result failed".into())),
    );
    assert!(typed_error.value().is_none());
    assert!(
        typed_error
            .error()
            .is_some_and(|error| error.message.contains("typed result failed"))
    );
    assert!(
        worker_error_to_flow(WorkerError {
            code: "worker.cancelled".into(),
            message: "cancelled by caller".into(),
            retryable: false,
            downstream_continuation_id: None,
            http_status: None
        })
        .to_string()
        .contains("worker invocation cancelled")
    );
    assert!(
        worker_status_to_flow("unused", Status::cancelled("cancelled by transport"))
            .to_string()
            .contains("worker invocation cancelled")
    );
}

#[test]
fn envelope_and_error_helpers_cover_failure_paths() {
    enable_operational_logs();
    assert!(
        required_envelope::<pb::JsonValue>(None, "required test")
            .expect_err("missing envelope should fail")
            .to_string()
            .contains("missing required test")
    );
    assert!(
        optional_envelope_to_json(Some(pb::JsonValue {
            json: b"not-json".to_vec()
        }))
        .expect_err("invalid optional envelope should fail")
        .to_string()
        .contains("invalid JSON envelope")
    );

    let error =
        host_ack::<pb::LogResponse>(Err(FlowError::Internal("host failed".into()))).unwrap_err();
    assert_eq!(error.code(), tonic::Code::Internal);

    let result: pb::LlmNextResponse = json_result(Err(FlowError::Internal("json failed".into())));
    assert!(result.value().is_none());
    assert_eq!(
        result.error().expect("json error").code,
        "host.runtime_error"
    );

    let fallback = worker_error_to_plugin(
        WorkerError {
            code: "worker.empty".into(),
            message: String::new(),
            retryable: false,
            downstream_continuation_id: None,
            http_status: None,
        },
        "fallback message",
    );
    assert!(fallback.to_string().contains("fallback message"));

    let status = status_from_flow(FlowError::Internal("status failed".into()));
    assert_eq!(status.code(), tonic::Code::Internal);
    assert!(status.message().contains("status failed"));
}

#[test]
fn registration_plan_and_scope_type_helpers_validate_edges() {
    enable_operational_logs();
    let empty_name = validate_registration_plan(
        "fixture_worker",
        &pb::RegistrationPlan {
            registrations: vec![Registration {
                local_name: " ".into(),
                surface: RegistrationSurface::Subscriber as i32,
                priority: 0,
                break_chain: false,
            }],
            conditional_middleware_guardrails: Vec::new(),
        },
    )
    .expect_err("empty registration names should fail");
    assert!(empty_name.to_string().contains("empty local_name"));

    let unsupported = validate_registration_plan(
        "fixture_worker",
        &pb::RegistrationPlan {
            registrations: vec![Registration {
                local_name: "bad".into(),
                surface: 999,
                priority: 0,
                break_chain: false,
            }],
            conditional_middleware_guardrails: Vec::new(),
        },
    )
    .expect_err("unsupported registration surfaces should fail");
    assert!(
        unsupported
            .to_string()
            .contains("unsupported registration surface")
    );

    let unspecified = validate_registration_plan(
        "fixture_worker",
        &pb::RegistrationPlan {
            registrations: vec![Registration {
                local_name: "bad".into(),
                surface: RegistrationSurface::Unspecified as i32,
                priority: 0,
                break_chain: false,
            }],
            conditional_middleware_guardrails: Vec::new(),
        },
    )
    .expect_err("unspecified registration surfaces should fail");
    assert!(
        unspecified
            .to_string()
            .contains("unspecified registration surface")
    );

    let cases = [
        (
            ProtoScopeType::Agent,
            nemo_relay_runtime::api::scope::ScopeType::Agent,
        ),
        (
            ProtoScopeType::Function,
            nemo_relay_runtime::api::scope::ScopeType::Function,
        ),
        (
            ProtoScopeType::Tool,
            nemo_relay_runtime::api::scope::ScopeType::Tool,
        ),
        (
            ProtoScopeType::Llm,
            nemo_relay_runtime::api::scope::ScopeType::Llm,
        ),
        (
            ProtoScopeType::Retriever,
            nemo_relay_runtime::api::scope::ScopeType::Retriever,
        ),
        (
            ProtoScopeType::Embedder,
            nemo_relay_runtime::api::scope::ScopeType::Embedder,
        ),
        (
            ProtoScopeType::Reranker,
            nemo_relay_runtime::api::scope::ScopeType::Reranker,
        ),
        (
            ProtoScopeType::Guardrail,
            nemo_relay_runtime::api::scope::ScopeType::Guardrail,
        ),
        (
            ProtoScopeType::Evaluator,
            nemo_relay_runtime::api::scope::ScopeType::Evaluator,
        ),
        (
            ProtoScopeType::Custom,
            nemo_relay_runtime::api::scope::ScopeType::Custom,
        ),
        (
            ProtoScopeType::Unknown,
            nemo_relay_runtime::api::scope::ScopeType::Unknown,
        ),
    ];
    for (proto, expected) in cases {
        assert_eq!(proto_scope_type(proto as i32), expected);
    }
    assert_eq!(
        proto_scope_type(999),
        nemo_relay_runtime::api::scope::ScopeType::Custom
    );
}

#[test]
fn relay_compatibility_and_blocking_helpers_cover_local_edges() {
    enable_operational_logs();
    assert!(
        validate_relay_compatibility(None, "fixture_worker")
            .expect_err("missing relay compatibility should fail")
            .to_string()
            .contains("compat.relay is required")
    );
    assert!(
        validate_relay_compatibility(Some("not semver"), "fixture_worker")
            .expect_err("invalid relay compatibility should fail")
            .to_string()
            .contains("invalid compat.relay")
    );

    let runtime = RuntimeBuilder::new_current_thread()
        .enable_all()
        .build()
        .expect("runtime should build");
    assert_eq!(block_on_runtime(&runtime, async { 42 }), 42);
}

#[test]
fn worker_handshake_validation_accepts_v1_and_rejects_v2() {
    let mut handshake = HandshakeResponse {
        allows_multiple_components: false,
        supported_surfaces: Vec::new(),
        identity: Some(pb::WorkerIdentity {
            plugin_id: "fixture_worker".into(),
            plugin_kind: "fixture_worker".into(),
            sdk_name: "unit".into(),
            sdk_version: "0".into(),
            runtime_name: "unit".into(),
            runtime_version: "0".into(),
            protocol: Some(pb::ProtocolIdentity {
                name: "grpc-v2".into(),
                version: "1.0.0".into(),
            }),
        }),
    };

    let error = validate_worker_handshake("fixture_worker", &handshake)
        .expect_err("a grpc-v2 handshake response must be rejected");
    assert!(error.to_string().contains("incompatible worker identity"));

    handshake
        .identity
        .as_mut()
        .unwrap()
        .protocol
        .as_mut()
        .unwrap()
        .name = WORKER_PROTOCOL.into();
    validate_worker_handshake("fixture_worker", &handshake)
        .expect("the required 1.0 worker contract should be accepted");
    for version in ["0.11.1", "2.0.0"] {
        handshake
            .identity
            .as_mut()
            .unwrap()
            .protocol
            .as_mut()
            .unwrap()
            .version = version.into();
        let error = validate_worker_handshake("fixture_worker", &handshake)
            .expect_err("another contract version must fail before registration");
        assert!(error.to_string().contains("incompatible worker identity"));
    }
}

#[test]
#[cfg(unix)]
fn worker_endpoints_fail_when_host_socket_cannot_bind() {
    enable_operational_logs();
    let activation_dir = std::env::temp_dir().join(format!("nmrw-unit-{}", Uuid::now_v7()));
    let host_socket = activation_dir.join("host.sock");
    std::fs::create_dir_all(&host_socket).expect("host socket directory should be created");

    let error = match WorkerEndpoints::new(&activation_dir) {
        Ok(_) => panic!("endpoint creation should fail when host socket path is a directory"),
        Err(error) => error,
    };
    assert!(
        error
            .to_string()
            .contains("failed to bind worker host runtime socket")
    );

    let _ = std::fs::remove_dir_all(&activation_dir);
}

#[cfg(unix)]
#[tokio::test]
async fn worker_unix_connection_reports_a_missing_socket() {
    let missing = std::env::temp_dir().join(format!("nmrw-missing-{}", Uuid::now_v7()));
    let error = connect_worker(&WorkerConnectEndpoint::Unix(missing.clone()))
        .await
        .expect_err("a missing worker socket should fail to connect");
    assert!(error.to_string().contains(&missing.display().to_string()));
}

#[tokio::test(flavor = "multi_thread")]
async fn tool_execution_context_is_forwarded_as_part_of_the_required_worker_contract() {
    let received = Arc::new(Mutex::new(Vec::new()));
    let (callback, _shutdown) = fake_callback_service({
        let received = received.clone();
        move |request| {
            let Some(invoke_request_payload::Payload::Tool(tool)) = request.payload else {
                panic!("expected tool payload");
            };
            received.lock().unwrap().push(tool.execution_context);
            InvokeResponse {
                result: Some(InvokeResult::ToolExecutionOutcome(
                    ProtoToolExecutionInterceptOutcome {
                        value: Some(pb::ToolExecutionResult {
                            result: Some(encode_json(JSON_SCHEMA, &json!("done"))),
                            annotation: None,
                        }),
                        pending_marks: Vec::new(),
                    },
                )),
            }
        }
    })
    .await;
    let contexts = [
        None,
        Some(json!({})),
        Some(json!({"data": {"operation": {"attempt": 1}, "integer": u64::MAX}})),
    ];
    for context in &contexts {
        callback
            .invoke_tool_execution(
                "context",
                "lookup",
                json!({"query": "test"}),
                Some("call"),
                context.clone().map(|value| value.try_into().unwrap()),
                Arc::new(|_| panic!("worker completes without invoking continuation")),
            )
            .await
            .unwrap();
        assert!(callback.host_state.continuations.lock().unwrap().is_empty());
    }
    let values = received.lock().unwrap();
    assert_eq!(values.len(), contexts.len());
    for (encoded, expected) in values.iter().zip(contexts) {
        let decoded: Option<nemo_relay_types::api::tool::ApplicationExecutionContext> =
            encoded.as_ref().map(decode_wire).transpose().unwrap();
        let decoded = decoded.map(|value| value.to_json());
        assert_eq!(decoded, expected);
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn callback_helpers_cover_worker_response_edges() {
    enable_operational_logs();
    let worker_error = WorkerError {
        code: "worker.failed".into(),
        message: "boom".into(),
        retryable: false,
        downstream_continuation_id: None,
        http_status: None,
    };
    let (callback, _shutdown) = fake_callback_service({
        let worker_error = worker_error.clone();
        move |request| match request.registration_name.as_str() {
            "subscriber_error" => InvokeResponse {
                result: Some(InvokeResult::Error(worker_error.clone())),
            },
            "subscriber_unchanged" => InvokeResponse {
                result: Some(InvokeResult::Unchanged(())),
            },
            "subscriber_unexpected" | "llm_intercept_unexpected" => InvokeResponse {
                result: Some(InvokeResult::ToolValue(
                    json_envelope(JSON_SCHEMA, &json!({})).expect("json envelope"),
                )),
            },
            "llm_json_invalid" => InvokeResponse {
                result: Some(InvokeResult::LlmRequest(pb::LlmRequest::default())),
            },
            "event_fields_invalid" => InvokeResponse {
                result: Some(InvokeResult::EventSanitize(Box::new(
                    pb::EventSanitizeFields {
                        data: Some(pb::JsonValue {
                            json: b"{".to_vec(),
                        }),
                        ..Default::default()
                    },
                ))),
            },
            "llm_intercept_invalid_request" => InvokeResponse {
                result: Some(InvokeResult::LlmRequestOutcome(Box::default())),
            },
            "llm_intercept_missing_annotated" => InvokeResponse {
                result: Some(InvokeResult::LlmRequestOutcome(Box::default())),
            },
            "llm_intercept_invalid_annotated" => InvokeResponse {
                result: Some(InvokeResult::LlmRequestOutcome(Box::default())),
            },
            "llm_intercept_error" => InvokeResponse {
                result: Some(InvokeResult::Error(worker_error.clone())),
            },
            "tool_intercept_missing_result" => InvokeResponse {
                result: Some(InvokeResult::ToolExecutionOutcome(
                    ProtoToolExecutionInterceptOutcome {
                        value: Some(pb::ToolExecutionResult {
                            result: None,
                            annotation: None,
                        }),
                        pending_marks: Vec::new(),
                    },
                )),
            },
            "tool_intercept_invalid_result" => InvokeResponse {
                result: Some(InvokeResult::ToolExecutionOutcome(
                    ProtoToolExecutionInterceptOutcome {
                        value: Some(pb::ToolExecutionResult {
                            result: Some(JsonValue { json: Vec::new() }),
                            annotation: None,
                        }),
                        pending_marks: Vec::new(),
                    },
                )),
            },
            _ => InvokeResponse {
                result: Some(InvokeResult::Completed(())),
            },
        }
    })
    .await;
    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder().name("callback-edge").build(),
        None,
        None,
    ));

    callback
        .invoke_subscriber("subscriber_completed", &event)
        .expect("Completed is the subscriber success alternative");
    let error = callback
        .invoke_subscriber("subscriber_unchanged", &event)
        .expect_err("Unchanged is reserved for LLM sanitizers");
    assert!(error.to_string().contains("unexpected callback result"));

    let error = callback
        .invoke_subscriber("subscriber_error", &event)
        .expect_err("subscriber worker error should surface");
    assert!(
        error
            .to_string()
            .contains("worker.failed: Reported by plugin 'fixture_worker': boom")
    );

    let error = callback
        .invoke_subscriber("subscriber_unexpected", &event)
        .expect_err("unexpected subscriber result should fail");
    assert!(error.to_string().contains("unexpected callback result"));

    let error = callback
        .invoke_event_sanitize(
            "event_fields_invalid",
            RegistrationSurface::MarkSanitizeGuardrail,
            &event,
        )
        .await
        .expect_err("invalid event sanitizer fields should fail");
    assert!(error.to_string().contains("invalid JSON"));

    let error = callback
        .invoke_llm_sanitize_request(
            "llm_json_invalid",
            valid_llm_request(),
            LlmSanitizeRequestContext::default(),
        )
        .await
        .expect_err("invalid LLM JSON result should fail");
    assert!(error.to_string().contains("validation error"));

    let error = callback
        .invoke_llm_request_intercept(
            "llm_intercept_invalid_request",
            "model",
            valid_llm_request(),
            None,
        )
        .await
        .expect_err("invalid LLM intercept request should fail");
    assert!(error.to_string().contains("validation error"));

    let error = callback
        .invoke_llm_request_intercept(
            "llm_intercept_missing_annotated",
            "model",
            valid_llm_request(),
            None,
        )
        .await
        .expect_err("legacy outcome schema should fail");
    assert!(error.to_string().contains("validation error"));

    let error = callback
        .invoke_llm_request_intercept(
            "llm_intercept_invalid_annotated",
            "model",
            valid_llm_request(),
            None,
        )
        .await
        .expect_err("invalid annotated request should fail");
    assert!(error.to_string().contains("validation error"));

    let error = callback
        .invoke_llm_request_intercept("llm_intercept_error", "model", valid_llm_request(), None)
        .await
        .expect_err("LLM intercept worker error should surface");
    assert!(
        error
            .to_string()
            .contains("worker.failed: Reported by plugin 'fixture_worker': boom")
    );

    let error = callback
        .invoke_tool_execution(
            "tool_intercept_missing_result",
            "lookup",
            json!({}),
            None,
            None,
            Arc::new(|args| Box::pin(async move { Ok(ToolExecutionResult::new(args)) })),
        )
        .await
        .expect_err("tool outcome without its required result should fail");
    assert!(error.to_string().contains("validation error"));

    let error = callback
        .invoke_tool_execution(
            "tool_intercept_invalid_result",
            "lookup",
            json!({}),
            None,
            None,
            Arc::new(|args| Box::pin(async move { Ok(ToolExecutionResult::new(args)) })),
        )
        .await
        .expect_err("tool outcome with invalid result JSON should fail");
    assert!(error.to_string().contains("validation error"));

    let error = callback
        .invoke_llm_request_intercept(
            "llm_intercept_unexpected",
            "model",
            valid_llm_request(),
            None,
        )
        .await
        .expect_err("unexpected LLM intercept result should fail");
    assert!(error.to_string().contains("unexpected callback result"));
}

#[tokio::test(flavor = "multi_thread")]
async fn llm_worker_sanitizers_forward_codec_context_and_omission() {
    enable_operational_logs();
    let seen = Arc::new(Mutex::new(Vec::new()));
    let (callback, _shutdown) = fake_callback_service({
        let seen = seen.clone();
        move |request| {
            let Some(invoke_request_payload::Payload::Llm(invocation)) = request.payload else {
                panic!("LLM sanitizer must receive an LLM invocation");
            };
            assert!(
                invocation.execution_codec_context.is_none(),
                "sanitizers must not receive execution codec context"
            );
            let codec = match invocation.sanitize_context.as_ref() {
                Some(llm_invocation::SanitizeContext::RequestSanitizeContext(context)) => {
                    context.codec.as_ref()
                }
                Some(llm_invocation::SanitizeContext::ResponseSanitizeContext(context)) => {
                    context.codec.as_ref()
                }
                None => None,
            };
            seen.lock().unwrap().push((
                request.registration_name,
                codec.map(test_codec_kind).unwrap_or("unspecified"),
                codec.and_then(test_codec_id),
                invocation.request.is_some(),
                invocation.response.is_some(),
            ));
            InvokeResponse {
                result: Some(InvokeResult::Unchanged(())),
            }
        }
    })
    .await;

    let identities = [
        LlmCodecIdentity::None,
        LlmCodecIdentity::BuiltIn(BuiltinLlmCodec::OpenAiResponses),
        LlmCodecIdentity::Runtime("com.example.chat.v1".into()),
        LlmCodecIdentity::Opaque,
    ];
    for identity in identities {
        assert!(
            callback
                .invoke_llm_sanitize_request(
                    "request",
                    valid_llm_request(),
                    LlmSanitizeRequestContext::with_identity(identity.clone()),
                )
                .await
                .expect("empty worker result must represent request omission")
                .is_none()
        );
        assert!(
            callback
                .invoke_llm_sanitize_response(
                    "response",
                    json!({"secret": "value"}),
                    LlmSanitizeResponseContext::with_identity(identity),
                )
                .await
                .expect("empty worker result must represent response omission")
                .is_none()
        );
    }

    let seen = seen.lock().unwrap().clone();
    assert_eq!(
        seen,
        [
            ("request".into(), "unspecified", None, true, false,),
            ("response".into(), "unspecified", None, false, true,),
            (
                "request".into(),
                "builtin",
                Some("openai_responses".into()),
                true,
                false,
            ),
            (
                "response".into(),
                "builtin",
                Some("openai_responses".into()),
                false,
                true,
            ),
            (
                "request".into(),
                "runtime",
                Some("com.example.chat.v1".into()),
                true,
                false,
            ),
            (
                "response".into(),
                "runtime",
                Some("com.example.chat.v1".into()),
                false,
                true,
            ),
            ("request".into(), "opaque", None, true, false,),
            ("response".into(), "opaque", None, false, true,),
        ]
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn llm_worker_codec_capabilities_are_active_only_during_sanitizer_invocation() {
    enable_operational_logs();
    type SeenCapability = (String, String, String);

    let host_state = Arc::new(Mutex::new(None::<Arc<WorkerHostRuntimeState>>));
    let seen = Arc::new(Mutex::new(Vec::<SeenCapability>::new()));
    let (callback, _shutdown) = fake_callback_service({
        let host_state = host_state.clone();
        let seen = seen.clone();
        move |request| {
            let invocation_id = request.invocation_id.clone();
            let registration_name = request.registration_name.clone();
            let Some(invoke_request_payload::Payload::Llm(invocation)) = request.payload else {
                panic!("LLM sanitizer must receive an LLM invocation");
            };
            assert!(
                invocation.execution_codec_context.is_none(),
                "sanitizers must not receive execution codec context"
            );
            let state = host_state
                .lock()
                .unwrap()
                .clone()
                .expect("host state must be installed before invoking the worker");
            let capability_id = match invocation
                .sanitize_context
                .as_ref()
                .expect("codec context must be forwarded")
            {
                llm_invocation::SanitizeContext::RequestSanitizeContext(context) => {
                    let id = context
                        .capability_id
                        .as_deref()
                        .expect("active request codec must receive a capability");
                    let codec = state
                        .request_codec(id, &invocation_id)
                        .expect("request capability must resolve during invocation");
                    let request: LlmRequest =
                        decode_json_envelope(invocation.request.as_ref().expect("request payload"))
                            .expect("request payload must decode");
                    let annotated = codec
                        .decode(&request)
                        .expect("resolved request codec must be usable");
                    assert_eq!(annotated.model.as_deref(), Some("gpt-test"));
                    id.to_owned()
                }
                llm_invocation::SanitizeContext::ResponseSanitizeContext(context) => {
                    let id = context
                        .capability_id
                        .as_deref()
                        .expect("active response codec must receive a capability");
                    let codec = state
                        .response_codec(id, &invocation_id)
                        .expect("response capability must resolve during invocation");
                    let response: Json = decode_json_envelope(
                        invocation.response.as_ref().expect("response payload"),
                    )
                    .expect("response payload must decode");
                    let annotated = codec
                        .decode_response(&response)
                        .expect("resolved response codec must be usable");
                    assert_eq!(annotated.model.as_deref(), Some("gpt-test"));
                    id.to_owned()
                }
            };
            seen.lock()
                .unwrap()
                .push((registration_name.clone(), capability_id, invocation_id));
            if registration_name == "response-error" {
                InvokeResponse {
                    result: Some(InvokeResult::Error(
                        nemo_relay_worker_proto::nvidia_worker_v1::WorkerError {
                            code: "worker.failed".into(),
                            message: "boom".into(),
                            retryable: false,
                            downstream_continuation_id: None,
                            http_status: None,
                        },
                    )),
                }
            } else {
                InvokeResponse {
                    result: Some(InvokeResult::Unchanged(())),
                }
            }
        }
    })
    .await;
    *host_state.lock().unwrap() = Some(callback.host_state.clone());

    let codec = Arc::new(OpenAIChatCodec);
    let request = LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({
            "model": "gpt-test",
            "messages": [{"role": "user", "content": "secret"}]
        }),
    };
    assert!(
        callback
            .invoke_llm_sanitize_request(
                "request-success",
                request,
                LlmSanitizeRequestContext::for_request_codec(Some(codec.clone())),
            )
            .await
            .expect("request sanitizer must succeed")
            .is_none()
    );

    let response = json!({
        "id": "chatcmpl-test",
        "model": "gpt-test",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "secret"},
            "finish_reason": "stop"
        }]
    });
    let error = callback
        .invoke_llm_sanitize_response(
            "response-error",
            response,
            LlmSanitizeResponseContext::for_response_codec(Some(codec)),
        )
        .await
        .expect_err("worker sanitizer error must surface");
    assert!(
        error
            .to_string()
            .contains("worker.failed: Reported by plugin 'fixture_worker': boom")
    );

    let seen = seen.lock().unwrap().clone();
    assert_eq!(seen.len(), 2);
    let (_, request_capability, request_invocation) = &seen[0];
    assert_eq!(
        callback
            .host_state
            .request_codec(request_capability, request_invocation)
            .err()
            .expect("successful invocation must expire its request capability")
            .code(),
        tonic::Code::NotFound
    );
    let (_, response_capability, response_invocation) = &seen[1];
    assert_eq!(
        callback
            .host_state
            .response_codec(response_capability, response_invocation)
            .err()
            .expect("failed invocation must expire its response capability")
            .code(),
        tonic::Code::NotFound
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn llm_worker_execution_codec_context_is_required_and_ephemeral() {
    enable_operational_logs();
    let host_state = shared_worker_host_state();
    let seen = Arc::new(Mutex::new(None::<ExecutionCodecCapabilities>));
    let (callback, _shutdown) = fake_callback_service({
        let host_state = Arc::clone(&host_state);
        let seen = Arc::clone(&seen);
        move |request| {
            let (request_id, response_id, invocation_id) = execution_codec_capabilities(request);
            let response_id = response_id.expect("response capability must be present");
            let state = host_state.lock().unwrap().clone().unwrap();
            state
                .request_codec(&request_id, &invocation_id)
                .expect("request capability resolves during callback");
            state
                .response_codec(&response_id, &invocation_id)
                .expect("response capability resolves during callback");
            *seen.lock().unwrap() = Some((request_id, Some(response_id), invocation_id));
            InvokeResponse {
                result: Some(InvokeResult::LlmResponse(
                    json_envelope(JSON_SCHEMA, &json!({"ok": true})).unwrap(),
                )),
            }
        }
    })
    .await;
    *host_state.lock().unwrap() = Some(callback.host_state.clone());

    let next: LlmExecutionNextFn = Arc::new(|_| Box::pin(async { Ok(json!({"unused": true})) }));
    callback
        .invoke_llm_execution(
            "context",
            "model",
            valid_llm_request(),
            openai_execution_codec_context(),
            next,
        )
        .await
        .unwrap();

    let (request_id, response_id, invocation_id) = seen.lock().unwrap().take().unwrap();
    assert_request_codec_expired(&callback.host_state, &request_id, &invocation_id);
    assert_response_codec_expired(
        &callback.host_state,
        response_id.as_deref().unwrap(),
        &invocation_id,
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn worker_execution_rejects_mismatched_response_codec_context() {
    enable_operational_logs();
    let (callback, _shutdown) = fake_callback_service(|_| InvokeResponse {
        result: Some(InvokeResult::Completed(())),
    })
    .await;
    let result = callback
        .invoke_llm_stream_execution(
            "invalid-stream-context",
            "model",
            valid_llm_request(),
            openai_execution_codec_context(),
            Arc::new(|_| Box::pin(async { Ok(LlmJsonStream::new(tokio_stream::empty())) })),
        )
        .await;
    let Err(error) = result else {
        panic!("streaming response codec context must be rejected");
    };

    assert!(matches!(error, FlowError::InvalidArgument(_)));

    let error = callback
        .invoke_llm_execution(
            "invalid-complete-response-context",
            "model",
            valid_llm_request(),
            openai_stream_execution_codec_context(),
            Arc::new(|_| Box::pin(async { Ok(json!({})) })),
        )
        .await
        .expect_err("complete-response execution must require response codec context");
    assert!(matches!(error, FlowError::InvalidArgument(_)));
    assert!(callback.host_state.continuations.lock().unwrap().is_empty());
    assert!(callback.host_state.scope_stacks.lock().unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn cancelling_worker_execution_expires_context_and_continuation_state() {
    enable_operational_logs();
    let (started_tx, started_rx) = oneshot::channel();
    let started_tx = Arc::new(Mutex::new(Some(started_tx)));
    let (callback, _shutdown, mut cancel_rx) = fake_callback_service_with_handlers(
        {
            let started_tx = Arc::clone(&started_tx);
            move |request| {
                let started_tx = Arc::clone(&started_tx);
                Box::pin(async move {
                    let (request_id, response_id, invocation_id) =
                        execution_codec_capabilities(request);
                    if let Some(started) = started_tx.lock().unwrap().take() {
                        let _ = started.send((request_id, response_id, invocation_id));
                    }
                    std::future::pending::<InvokeResponse>().await
                })
            }
        },
        |_| Box::pin(tokio_stream::empty()),
    )
    .await;

    let callback_task = callback.clone();
    let task = tokio::spawn(async move {
        callback_task
            .invoke_llm_execution(
                "cancel-context-execution",
                "model",
                valid_llm_request(),
                openai_execution_codec_context(),
                Arc::new(|request| Box::pin(async move { Ok(request.content) })),
            )
            .await
    });
    let (request_id, response_id, invocation_id) = started_rx
        .await
        .expect("worker execution must publish its capabilities");
    let response_id = response_id.expect("response capability must be present");
    callback
        .host_state
        .request_codec(&request_id, &invocation_id)
        .expect("request capability must be active while the worker is pending");
    callback
        .host_state
        .response_codec(&response_id, &invocation_id)
        .expect("response capability must be active while the worker is pending");

    task.abort();
    let _ = task.await;

    let cancellation = cancel_rx
        .recv()
        .await
        .expect("cancellation channel remains open");
    assert_eq!(cancellation.invocation_id, invocation_id);
    assert!(cancellation.reason.contains("host caller cancelled"));
    assert_request_codec_expired(&callback.host_state, &request_id, &invocation_id);
    assert_response_codec_expired(&callback.host_state, &response_id, &invocation_id);
    assert!(callback.host_state.continuations.lock().unwrap().is_empty());
    assert!(callback.host_state.scope_stacks.lock().unwrap().is_empty());
}

#[tokio::test(flavor = "multi_thread")]
async fn llm_worker_stream_codec_context_is_request_only_and_expires_at_eof() {
    enable_operational_logs();
    let host_state = shared_worker_host_state();
    let seen = Arc::new(Mutex::new(None::<(String, String)>));
    let (chunk_tx, chunk_rx) = mpsc::channel(1);
    let chunk_rx = Arc::new(Mutex::new(Some(chunk_rx)));
    let (callback, _shutdown) = fake_callback_service_with_stream(
        |_| InvokeResponse {
            result: Some(InvokeResult::Completed(())),
        },
        {
            let host_state = Arc::clone(&host_state);
            let seen = Arc::clone(&seen);
            let chunk_rx = Arc::clone(&chunk_rx);
            move |request| {
                let (request_id, response_id, invocation_id) =
                    execution_codec_capabilities(request);
                assert!(
                    response_id.is_none(),
                    "stream must not expose a response decoder"
                );
                host_state
                    .lock()
                    .unwrap()
                    .clone()
                    .expect("host state")
                    .request_codec(&request_id, &invocation_id)
                    .expect("request capability resolves during stream invocation");
                *seen.lock().unwrap() = Some((request_id, invocation_id));
                let receiver = chunk_rx
                    .lock()
                    .unwrap()
                    .take()
                    .expect("test stream created once");
                Box::pin(tokio_stream::wrappers::ReceiverStream::new(receiver)) as FakeInvokeStream
            }
        },
    )
    .await;
    *host_state.lock().unwrap() = Some(callback.host_state.clone());

    let mut stream = callback
        .invoke_llm_stream_execution(
            "context-stream",
            "model",
            valid_llm_request(),
            openai_stream_execution_codec_context(),
            Arc::new(|_request| Box::pin(async { Ok(LlmJsonStream::new(tokio_stream::empty())) })),
        )
        .await
        .expect("host stream");
    let (request_id, invocation_id) = seen.lock().unwrap().clone().expect("stream context seen");
    callback
        .host_state
        .request_codec(&request_id, &invocation_id)
        .expect("request capability remains active while the stream is open");

    chunk_tx
        .send(Ok(StreamChunk {
            item: Some(StreamItem::Value(
                json_envelope(JSON_SCHEMA, &json!({"done": true})).unwrap(),
            )),
        }))
        .await
        .expect("stream chunk accepted");
    drop(chunk_tx);
    assert_eq!(stream.next().await.unwrap().unwrap(), json!({"done": true}));
    assert!(stream.next().await.is_none());
    assert_request_codec_expired(&callback.host_state, &request_id, &invocation_id);
}

#[tokio::test(flavor = "multi_thread")]
async fn cancelling_worker_sanitizer_expires_codec_capability() {
    enable_operational_logs();
    let (started_tx, started_rx) = oneshot::channel();
    let started_tx = Arc::new(Mutex::new(Some(started_tx)));
    let (callback, _shutdown, _cancel_rx) = fake_callback_service_with_handlers(
        {
            let started_tx = Arc::clone(&started_tx);
            move |request| {
                let started_tx = Arc::clone(&started_tx);
                Box::pin(async move {
                    let invocation_id = request.invocation_id;
                    let Some(invoke_request_payload::Payload::Llm(invocation)) = request.payload
                    else {
                        panic!("LLM sanitizer must receive an LLM invocation");
                    };
                    let Some(llm_invocation::SanitizeContext::RequestSanitizeContext(context)) =
                        invocation.sanitize_context
                    else {
                        panic!("request sanitizer context must be present");
                    };
                    let capability_id = context
                        .capability_id
                        .expect("request codec capability must be present");
                    if let Some(started) = started_tx.lock().expect("started lock").take() {
                        let _ = started.send((capability_id, invocation_id));
                    }
                    std::future::pending::<InvokeResponse>().await
                })
            }
        },
        |_| Box::pin(tokio_stream::empty()),
    )
    .await;
    let callback_task = callback.clone();
    let task = tokio::spawn(async move {
        callback_task
            .invoke_llm_sanitize_request(
                "cancel-codec",
                valid_llm_request(),
                LlmSanitizeRequestContext::for_request_codec(Some(Arc::new(OpenAIChatCodec))),
            )
            .await
    });
    let (capability_id, invocation_id) = started_rx
        .await
        .expect("worker sanitizer should publish its capability");
    callback
        .host_state
        .request_codec(&capability_id, &invocation_id)
        .expect("capability must be active while the sanitizer is pending");

    task.abort();
    let _ = task.await;
    let error = match callback
        .host_state
        .request_codec(&capability_id, &invocation_id)
    {
        Ok(_) => panic!("cancelled sanitizer must expire its codec capability"),
        Err(error) => error,
    };
    assert_eq!(error.code(), tonic::Code::NotFound);
}

#[tokio::test(flavor = "multi_thread")]
async fn callback_stream_transport_error_surfaces_to_host_stream() {
    enable_operational_logs();
    let (callback, _shutdown) = fake_callback_service(|_| InvokeResponse {
        result: Some(InvokeResult::Completed(())),
    })
    .await;

    let mut stream = callback
        .invoke_llm_stream_execution(
            "stream_transport_error",
            "model",
            valid_llm_request(),
            openai_stream_execution_codec_context(),
            Arc::new(|_request| Box::pin(async { Ok(LlmJsonStream::new(tokio_stream::empty())) })),
        )
        .await
        .expect("host stream should be returned");

    let error = stream
        .next()
        .await
        .expect("transport error should be yielded")
        .expect_err("stream transport error should surface");
    assert!(error.to_string().contains("worker stream transport failed"));
}

#[tokio::test(flavor = "multi_thread")]
async fn callback_stream_stops_when_host_receiver_is_dropped() {
    enable_operational_logs();
    let (yield_tx, yield_rx) = oneshot::channel();
    let (stream_dropped_tx, stream_dropped_rx) = oneshot::channel();
    let stream_dropped_tx = Arc::new(Mutex::new(Some(stream_dropped_tx)));
    let yield_rx = Arc::new(Mutex::new(Some(yield_rx)));
    let (callback, _shutdown) = fake_callback_service_with_stream(
        |_| InvokeResponse {
            result: Some(InvokeResult::Completed(())),
        },
        {
            let stream_dropped_tx = stream_dropped_tx.clone();
            let yield_rx = yield_rx.clone();
            move |_| {
                let dropped = stream_dropped_tx
                    .lock()
                    .expect("stream drop signal lock should not be poisoned")
                    .take()
                    .expect("test stream should be created once");
                let yield_rx = yield_rx
                    .lock()
                    .expect("stream yield signal lock should not be poisoned")
                    .take()
                    .expect("test stream should be created once");
                Box::pin(SignalChunkThenPendingStream {
                    yield_rx,
                    dropped: Some(dropped),
                    first_chunk: Some(Ok(StreamChunk {
                        item: Some(StreamItem::Value(
                            json_envelope(JSON_SCHEMA, &json!({ "after_receiver_drop": true }))
                                .expect("test stream chunk should encode"),
                        )),
                    })),
                }) as FakeInvokeStream
            }
        },
    )
    .await;

    let mut stream = callback
        .invoke_llm_stream_execution(
            "stream_receiver_drop",
            "model",
            valid_llm_request(),
            openai_stream_execution_codec_context(),
            Arc::new(|_request| Box::pin(async { Ok(LlmJsonStream::new(tokio_stream::empty())) })),
        )
        .await
        .expect("host stream should be returned");
    yield_tx
        .send(())
        .expect("worker stream yield signal should be delivered");
    tokio::time::timeout(std::time::Duration::from_secs(1), stream.next())
        .await
        .expect("worker stream should yield before timing out")
        .expect("worker stream ended before yielding a chunk")
        .expect("worker stream chunk should be valid");
    drop(stream);
    tokio::time::timeout(std::time::Duration::from_secs(1), stream_dropped_rx)
        .await
        .expect("worker stream should be dropped after host receiver is dropped")
        .expect("worker stream drop signal should be delivered");
}

/// Checks that a timeout reports the callback's identity and sends cancellation.
#[tokio::test(flavor = "multi_thread")]
async fn callback_timeout_sends_explicit_worker_cancellation() {
    enable_operational_logs();
    let (mut callback, _shutdown, mut cancel_rx) = fake_callback_service_with_handlers(
        |_| Box::pin(std::future::pending::<InvokeResponse>()),
        |_| Box::pin(tokio_stream::empty()),
    )
    .await;
    let diagnostics = enable_test_diagnostics(&mut callback.host_state);
    let request = callback
        .test_base_request(
            "timeout",
            RegistrationSurface::ToolRequestIntercept,
            None,
            Some(invoke_request_payload_tool("tool", json!({}), None)),
        )
        .expect("worker invocation request should build");
    let invocation_id = request.invocation_id.clone();

    let callback_task = callback.clone();
    let task = tokio::spawn(async move {
        callback_task
            .invoke_async_with_timeout(request, Some(std::time::Duration::from_millis(10)))
            .await
    });
    let result = tokio::time::timeout(std::time::Duration::from_secs(1), task)
        .await
        .expect("timed out invocation should complete")
        .expect("timed out invocation task should join");
    let cancellation = tokio::time::timeout(std::time::Duration::from_secs(1), cancel_rx.recv())
        .await
        .expect("host should send cancellation after timeout")
        .expect("cancellation channel should remain open");

    let error = result
        .expect_err("worker invocation should time out")
        .to_string();
    assert!(error.contains("worker invocation timed out"), "{error}");
    assert!(
        error.contains("surface=REGISTRATION_SURFACE_TOOL_REQUEST_INTERCEPT"),
        "{error}"
    );
    assert!(error.contains("callback=timeout"), "{error}");
    assert!(error.contains("worker RPC timed out after 10ms"), "{error}");
    assert_eq!(cancellation.invocation_id, invocation_id);
    assert!(cancellation.reason.contains("timed out"));
    assert!(callback.host_state.scope_stacks.lock().unwrap().is_empty());
    assert!(callback.host_state.continuations.lock().unwrap().is_empty());
    assert!(callback.host_state.codecs.lock().unwrap().is_empty());
    let snapshot = diagnostics
        .snapshot(&nemo_relay_diagnostics::DiagnosticQuery::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    assert_eq!(snapshot.lifetime.totals.failures_total.value.get(), 1);
    assert_eq!(snapshot.events.len(), 1);
    let event = &snapshot.events[0];
    assert_eq!(event.code(), "plugin.worker.transport_failed");
    assert_eq!(event.classification.failure_class(), Some("timeout"));
    assert_eq!(event.count.get(), 1);
    assert_eq!(event.context.phase.as_ref().unwrap().as_str(), "runtime");
    assert_eq!(
        event.context.execution.as_ref().unwrap().as_str(),
        "worker_protocol"
    );
}

/// Checks that execution callbacks ignore short deadlines and honor caller cancellation.
#[tokio::test]
async fn execution_callbacks_outlive_short_rpc_deadlines_and_remain_cancellable() {
    for surface in [
        RegistrationSurface::ToolExecutionIntercept,
        RegistrationSurface::LlmExecutionIntercept,
    ] {
        for cancel in [false, true] {
            let started = Arc::new(tokio::sync::Notify::new());
            let release = Arc::new(tokio::sync::Notify::new());
            let (mut callback, _shutdown, mut cancel_rx) = fake_callback_service_with_handlers(
                {
                    let started = Arc::clone(&started);
                    let release = Arc::clone(&release);
                    move |_| {
                        let started = Arc::clone(&started);
                        let release = Arc::clone(&release);
                        Box::pin(async move {
                            started.notify_one();
                            release.notified().await;
                            InvokeResponse {
                                result: Some(match surface {
                                    RegistrationSurface::ToolExecutionIntercept => {
                                        InvokeResult::ToolExecutionOutcome(
                                            pb::ToolExecutionInterceptOutcome {
                                                value: Some(pb::ToolExecutionResult {
                                                    result: Some(pb::JsonValue {
                                                        json: b"null".to_vec(),
                                                    }),
                                                    annotation: None,
                                                }),
                                                pending_marks: Vec::new(),
                                            },
                                        )
                                    }
                                    RegistrationSurface::LlmExecutionIntercept => {
                                        InvokeResult::LlmResponse(pb::JsonValue {
                                            json: b"null".to_vec(),
                                        })
                                    }
                                    _ => unreachable!(),
                                }),
                            }
                        })
                    }
                },
                |_| Box::pin(tokio_stream::empty()),
            )
            .await;
            callback.callback_timeouts = serde_json::from_value(serde_json::json!({
                "default_ms": 1,
                "by_name": {"long_execution": 1}
            }))
            .unwrap();
            let request = callback
                .test_base_request("long_execution", surface, None, None)
                .unwrap();
            let invocation_id = request.invocation_id.clone();
            let running_callback = callback.clone();
            let task = tokio::spawn(async move { running_callback.invoke_async(request).await });
            tokio::time::timeout(std::time::Duration::from_secs(5), started.notified())
                .await
                .unwrap();
            tokio::time::pause();
            tokio::time::advance(std::time::Duration::from_secs(3600)).await;
            tokio::task::yield_now().await;
            tokio::time::resume();
            assert!(
                !task.is_finished(),
                "execution must wait for completion or caller cancellation"
            );
            if cancel {
                task.abort();
                assert!(matches!(task.await, Err(error) if error.is_cancelled()));
                let cancellation =
                    tokio::time::timeout(std::time::Duration::from_secs(1), cancel_rx.recv())
                        .await
                        .unwrap()
                        .unwrap();
                assert_eq!(cancellation.invocation_id, invocation_id);
            } else {
                release.notify_one();
                task.await.unwrap().unwrap();
                assert!(
                    cancel_rx.try_recv().is_err(),
                    "successful completion must not cancel the worker"
                );
            }
            assert!(callback.host_state.scope_stacks.lock().unwrap().is_empty());
        }
    }
}

/// Checks deadline selection, worker cancellation, and host cleanup after a timeout.
#[tokio::test]
async fn short_callbacks_use_configured_deadlines_and_cancel_on_expiry() {
    for (settings, deadline_ms) in [
        (serde_json::json!({}), 30_000),
        (serde_json::json!({"default_ms": 60_000}), 60_000),
        (
            serde_json::json!({"default_ms": 60_000, "by_name": {"short_callback": 5_000}}),
            5_000,
        ),
        (
            serde_json::json!({"by_name": {"another_callback": 5_000}}),
            30_000,
        ),
    ] {
        let started = Arc::new(tokio::sync::Notify::new());
        let (mut callback, _shutdown, mut cancel_rx) = fake_callback_service_with_handlers(
            {
                let started = Arc::clone(&started);
                move |_| {
                    let started = Arc::clone(&started);
                    Box::pin(async move {
                        started.notify_one();
                        std::future::pending::<InvokeResponse>().await
                    })
                }
            },
            |_| Box::pin(tokio_stream::empty()),
        )
        .await;
        callback.callback_timeouts = serde_json::from_value(settings).unwrap();
        let host_state = callback.host_state.clone();
        let request = callback
            .test_base_request(
                "short_callback",
                RegistrationSurface::ToolRequestIntercept,
                None,
                None,
            )
            .unwrap();
        let invocation_id = request.invocation_id.clone();
        let task = tokio::spawn(async move { callback.invoke_async(request).await });
        tokio::time::timeout(std::time::Duration::from_secs(5), started.notified())
            .await
            .unwrap();
        tokio::time::pause();
        tokio::time::advance(std::time::Duration::from_millis(deadline_ms * 3 / 4)).await;
        tokio::task::yield_now().await;
        assert!(
            !task.is_finished(),
            "callback must survive until its configured deadline"
        );
        tokio::time::advance(std::time::Duration::from_millis(deadline_ms / 4 + 1000)).await;
        tokio::task::yield_now().await;
        tokio::time::resume();
        assert!(
            task.await
                .unwrap()
                .unwrap_err()
                .to_string()
                .contains("worker invocation timed out")
        );
        let cancellation =
            tokio::time::timeout(std::time::Duration::from_secs(1), cancel_rx.recv())
                .await
                .unwrap()
                .unwrap();
        assert_eq!(cancellation.invocation_id, invocation_id);
        assert!(host_state.scope_stacks.lock().unwrap().is_empty());
    }
}

#[tokio::test]
async fn streaming_execution_can_wait_for_slow_response_headers() {
    for cancel in [false, true] {
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let (client, shutdown, mut cancel_rx, _) = fake_worker_client_with_async_handlers(
            |_| {
                Box::pin(async {
                    InvokeResponse {
                        result: Some(InvokeResult::Completed(())),
                    }
                })
            },
            {
                let started = Arc::clone(&started);
                let release = Arc::clone(&release);
                move |_| {
                    let started = Arc::clone(&started);
                    let release = Arc::clone(&release);
                    Box::pin(async move {
                        started.notify_one();
                        release.notified().await;
                        Ok(Box::pin(tokio_stream::empty()) as FakeInvokeStream)
                    })
                }
            },
        )
        .await;
        let (callback, _shutdown) = callback_for_client(client, shutdown);
        let running_callback = callback.clone();
        let task = tokio::spawn(async move {
            running_callback
                .invoke_llm_stream_execution(
                    "slow_stream",
                    "model",
                    valid_llm_request(),
                    openai_stream_execution_codec_context(),
                    Arc::new(|_| Box::pin(async { Ok(LlmJsonStream::new(tokio_stream::empty())) })),
                )
                .await
        });
        tokio::time::timeout(std::time::Duration::from_secs(5), started.notified())
            .await
            .unwrap();
        tokio::time::pause();
        tokio::time::advance(std::time::Duration::from_secs(3600)).await;
        tokio::task::yield_now().await;
        tokio::time::resume();
        assert!(
            !task.is_finished(),
            "opening a stream must not have a fixed RPC deadline"
        );
        if cancel {
            task.abort();
            assert!(matches!(task.await, Err(error) if error.is_cancelled()));
            tokio::time::timeout(std::time::Duration::from_secs(1), cancel_rx.recv())
                .await
                .unwrap()
                .unwrap();
        } else {
            release.notify_one();
            let mut stream = task.await.unwrap().unwrap();
            assert!(stream.next().await.is_none());
            stream.close().await.unwrap();
            assert!(cancel_rx.try_recv().is_err());
        }
        // The cancellation RPC can arrive before the host forwarding task finishes cleanup.
        tokio::time::timeout(std::time::Duration::from_secs(1), async {
            while !callback.host_state.scope_stacks.lock().unwrap().is_empty() {
                tokio::task::yield_now().await;
            }
        })
        .await
        .expect("stream invocation must release its scope state");
        assert!(callback.host_state.scope_stacks.lock().unwrap().is_empty());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn worker_tool_lifecycle_subscriber_marks_keep_the_observed_tool_parent() {
    let host_state = Arc::new(Mutex::new(None::<Arc<WorkerHostRuntimeState>>));
    let handler_state = host_state.clone();
    let (callback, _shutdown, _cancel) = fake_callback_service_with_handlers(
        move |request| {
            let state = handler_state.lock().unwrap().as_ref().unwrap().clone();
            Box::pin(async move {
                let event = match request.payload.unwrap() {
                    invoke_request_payload::Payload::Event(event) => {
                        decode_wire::<Event>(event.as_ref()).unwrap()
                    }
                    _ => panic!("expected lifecycle event"),
                };
                let mark_name = match event.scope_category().unwrap() {
                    ScopeCategory::Start => "nv.agent.tool.start",
                    ScopeCategory::End => "nv.agent.tool.end",
                };
                let _ack = WorkerHostRuntimeService { state }
                    .emit_mark(Request::new(EmitMarkRequest {
                        scope: request.scope,
                        credentials: Some(pb::Credentials {
                            activation_id: ACTIVATION_ID.into(),
                            auth_token: AUTH_TOKEN.into(),
                        }),
                        mark: Some(pb::PendingMarkSpec {
                            name: mark_name.into(),
                            ..Default::default()
                        }),
                    }))
                    .await
                    .unwrap()
                    .into_inner();

                InvokeResponse {
                    result: Some(InvokeResult::Completed(())),
                }
            })
        },
        |_| Box::pin(tokio_stream::empty()),
    )
    .await;
    *host_state.lock().unwrap() = Some(callback.host_state.clone());
    let callback = Arc::new(callback);
    let marks = Arc::new(Mutex::new(Vec::new()));
    let recorded = marks.clone();
    let tool_uuid = tokio::task::spawn_blocking(move || {
        nemo_relay_runtime::api::runtime::with_scope_stack(
            nemo_relay_runtime::api::runtime::create_scope_stack(),
            || {
                let root = nemo_relay_runtime::api::runtime::task_scope_top().uuid;
                nemo_relay_runtime::api::subscriber::scope_register_subscriber(
                    &root,
                    "worker-tool-logs",
                    Arc::new(move |event| {
                        if event.scope_type() == Some(ScopeType::Tool) {
                            callback.invoke_subscriber("tool-logs", event).unwrap();
                        }
                    }),
                )
                .unwrap();
                nemo_relay_runtime::api::subscriber::scope_register_subscriber(
                    &root,
                    "worker-tool-log-capture",
                    Arc::new(move |event| {
                        if matches!(event.name(), "nv.agent.tool.start" | "nv.agent.tool.end") {
                            recorded.lock().unwrap().push(event.clone());
                        }
                    }),
                )
                .unwrap();
                let turn = push_scope(
                    PushScopeParams::builder()
                        .name("turn")
                        .scope_type(ScopeType::Agent)
                        .build(),
                )
                .unwrap();
                let tool = nemo_relay_runtime::api::tool::tool_call(
                    nemo_relay_runtime::api::tool::ToolCallParams::builder()
                        .name("Bash")
                        .args(json!({"command": "true"}))
                        .build(),
                )
                .unwrap();
                nemo_relay_runtime::api::tool::tool_call_end(
                    nemo_relay_runtime::api::tool::ToolCallEndParams::builder()
                        .handle(&tool)
                        .execution_result(json!({"exit_code": 0}).into())
                        .build(),
                )
                .unwrap();
                pop_scope(PopScopeParams::builder().handle_uuid(&turn.uuid).build()).unwrap();
                nemo_relay_runtime::api::subscriber::flush_subscribers().unwrap();
                tool.uuid
            },
        )
    })
    .await
    .unwrap();
    let marks = marks.lock().unwrap();
    assert_eq!(marks.len(), 2);
    for mark in marks.iter() {
        assert_eq!(mark.parent_uuid(), Some(tool_uuid));
    }
    assert!(
        host_state
            .lock()
            .unwrap()
            .as_ref()
            .unwrap()
            .scope_stacks
            .lock()
            .unwrap()
            .is_empty()
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn flush_waits_for_marks_emitted_by_a_worker_subscriber() {
    use nemo_relay_runtime::api::runtime::subscriber_dispatcher;

    let host_state = Arc::new(Mutex::new(None::<Arc<WorkerHostRuntimeState>>));
    let handler_state = host_state.clone();
    let flush_queued = Arc::new(tokio::sync::Notify::new());
    let handler_flush_queued = flush_queued.clone();
    let (callback, _shutdown, _cancel) = fake_callback_service_with_handlers(
        move |request| {
            let state = handler_state.lock().unwrap().as_ref().unwrap().clone();
            let flush_queued = handler_flush_queued.clone();
            Box::pin(async move {
                flush_queued.notified().await;
                let _ack = WorkerHostRuntimeService { state }
                    .emit_mark(Request::new(EmitMarkRequest {
                        scope: request.scope,
                        credentials: Some(pb::Credentials {
                            activation_id: ACTIVATION_ID.into(),
                            auth_token: AUTH_TOKEN.into(),
                        }),
                        mark: Some(pb::PendingMarkSpec {
                            name: "worker-mark".into(),
                            ..Default::default()
                        }),
                    }))
                    .await
                    .unwrap()
                    .into_inner();

                InvokeResponse {
                    result: Some(InvokeResult::Completed(())),
                }
            })
        },
        |_| Box::pin(tokio_stream::empty()),
    )
    .await;
    *host_state.lock().unwrap() = Some(callback.host_state.clone());
    let callback = Arc::new(callback);
    tokio::task::spawn_blocking(move || {
        nemo_relay_runtime::api::runtime::with_scope_stack(
            nemo_relay_runtime::api::runtime::create_scope_stack(),
            || {
                let root = nemo_relay_runtime::api::runtime::task_scope_top().uuid;
                let (delivered_tx, delivered_rx) = std::sync::mpsc::channel();
                let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
                let release_rx = Mutex::new(release_rx);
                nemo_relay_runtime::api::subscriber::scope_register_subscriber(
                    &root,
                    "worker-marks",
                    Arc::new(move |event| match event.name() {
                        "trigger" => callback.invoke_subscriber("marks", event).unwrap(),
                        "worker-mark" => {
                            delivered_tx.send(()).unwrap();
                            release_rx
                                .lock()
                                .unwrap()
                                .recv_timeout(std::time::Duration::from_secs(5))
                                .expect("worker mark subscriber was not released");
                        }
                        _ => {}
                    }),
                )
                .unwrap();
                emit_scope_mark(EmitMarkEventParams::builder().name("trigger").build()).unwrap();
                let (started_tx, started_rx) = std::sync::mpsc::channel();
                let (flushed_tx, flushed_rx) = std::sync::mpsc::channel();
                let flush = std::thread::spawn(move || {
                    subscriber_dispatcher::flush_subscribers_with_started_signal(started_tx)
                        .unwrap();
                    flushed_tx.send(()).unwrap();
                });
                started_rx
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .expect("flush was not queued");
                flush_queued.notify_one();
                delivered_rx
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .expect("worker mark was not delivered");
                assert!(
                    matches!(
                        flushed_rx.recv_timeout(std::time::Duration::from_millis(50)),
                        Err(std::sync::mpsc::RecvTimeoutError::Timeout)
                    ),
                    "flush must wait for a mark emitted by a worker subscriber"
                );
                release_tx.send(()).unwrap();
                flushed_rx
                    .recv_timeout(std::time::Duration::from_secs(5))
                    .expect("flush must complete after the worker mark is delivered");
                flush.join().unwrap();
            },
        )
    })
    .await
    .unwrap();
}

#[tokio::test(flavor = "multi_thread")]
async fn dropping_callback_future_cancels_worker_and_cleans_host_state() {
    enable_operational_logs();
    let (started_tx, started_rx) = oneshot::channel();
    let started_tx = Arc::new(Mutex::new(Some(started_tx)));
    let (callback, _shutdown, mut cancel_rx) = fake_callback_service_with_handlers(
        {
            let started_tx = started_tx.clone();
            move |_| {
                let started_tx = started_tx.clone();
                Box::pin(async move {
                    if let Some(started) = started_tx.lock().expect("started lock").take() {
                        let _ = started.send(());
                    }
                    std::future::pending::<InvokeResponse>().await
                })
            }
        },
        |_| Box::pin(tokio_stream::empty()),
    )
    .await;
    let continuation_id = callback
        .host_state
        .insert_continuation(Continuation::tool(Arc::new(|value| {
            Box::pin(async move { Ok(ToolExecutionResult::new(value)) })
        })))
        .expect("continuation should insert");
    let request = callback
        .test_base_request(
            "cancel",
            RegistrationSurface::ToolExecutionIntercept,
            Some(continuation_id),
            Some(invoke_request_payload_tool("tool", json!({}), None)),
        )
        .expect("worker invocation request should build");
    let scope_stack_id = request
        .scope
        .as_ref()
        .expect("worker invocation should have a scope stack")
        .scope_stack_id
        .clone();
    let invocation_stack = callback
        .host_state
        .stack(&scope_stack_id)
        .expect("invocation scope stack lookup should succeed")
        .expect("invocation scope stack should exist");
    let baseline_depth = invocation_stack
        .read()
        .expect("invocation scope stack lock")
        .scopes()
        .len();
    let host_runtime = WorkerHostRuntimeService {
        state: callback.host_state.clone(),
    };
    for name in ["cancelled-outer", "cancelled-inner"] {
        let _pushed = host_runtime
            .push_scope(Request::new(PushScopeRequest {
                scope: Some(ScopeContext {
                    scope_stack_id: scope_stack_id.clone(),
                    parent_scope_id: String::new(),
                }),
                name: name.into(),
                scope_type: ProtoScopeType::Custom as i32,
                data: None,
                metadata: None,
                input: None,
                credentials: Some(pb::Credentials {
                    activation_id: ACTIVATION_ID.into(),
                    auth_token: AUTH_TOKEN.into(),
                }),
                time: None.map(|micros: i64| prost_types::Timestamp {
                    seconds: micros.div_euclid(1_000_000),
                    nanos: (micros.rem_euclid(1_000_000) * 1000) as i32,
                }),
            }))
            .await
            .expect("worker scope should push")
            .into_inner();
    }
    assert_eq!(
        invocation_stack
            .read()
            .expect("invocation scope stack lock")
            .scopes()
            .len(),
        baseline_depth + 2
    );
    let overlapping_scope_stack_id = callback
        .host_state
        .insert_invocation_scope_stack(invocation_stack.clone(), None)
        .expect("overlapping invocation scope stack should insert");
    let overlapping_stack = callback
        .host_state
        .stack(&overlapping_scope_stack_id)
        .expect("overlapping scope stack lookup should succeed")
        .expect("overlapping scope stack should exist");
    assert!(!Arc::ptr_eq(&invocation_stack, &overlapping_stack));
    let invocation_id = request.invocation_id.clone();
    let scope_lifetime = callback
        .host_state
        .scope_stacks
        .lock()
        .expect("scope lock")
        .get(&scope_stack_id)
        .expect("invocation scope stack should be bound")
        .lifetime
        .clone();
    let callback_task = callback.clone();
    let task = tokio::spawn(async move { callback_task.invoke_async(request).await });
    started_rx.await.expect("worker invocation should start");

    task.abort();
    assert!(
        task.await
            .expect_err("aborted invocation task should be cancelled")
            .is_cancelled()
    );
    let cancellation = cancel_rx
        .recv()
        .await
        .expect("cancellation channel should remain open");
    wait_for_scope_cleanup(Some(scope_lifetime))
        .await
        .expect("host should finish scope cleanup when caller drops");

    assert_eq!(cancellation.invocation_id, invocation_id);
    assert!(cancellation.reason.contains("caller cancelled"));
    assert!(
        callback
            .host_state
            .continuations
            .lock()
            .expect("continuation lock")
            .is_empty()
    );
    assert!(
        callback
            .host_state
            .scope_handles
            .lock()
            .expect("scope handle lock")
            .is_empty()
    );
    assert_eq!(
        callback
            .host_state
            .scope_stacks
            .lock()
            .expect("scope lock")
            .len(),
        1
    );
    assert_eq!(
        invocation_stack
            .read()
            .expect("invocation scope stack lock")
            .scopes()
            .len(),
        baseline_depth
    );
    assert_eq!(
        overlapping_stack
            .read()
            .expect("overlapping scope stack lock")
            .scopes()
            .len(),
        baseline_depth + 2
    );
    callback
        .host_state
        .cleanup_invocation_scope_stack(&overlapping_scope_stack_id);
    assert!(
        callback
            .host_state
            .scope_stacks
            .lock()
            .expect("scope lock")
            .is_empty()
    );
    assert!(
        callback
            .host_state
            .pending_scope_cleanups
            .lock()
            .expect("pending cleanup lock")
            .is_empty()
    );
    assert_eq!(
        invocation_stack
            .read()
            .expect("invocation scope stack lock")
            .scopes()
            .len(),
        baseline_depth
    );
    assert_eq!(
        overlapping_stack
            .read()
            .expect("overlapping scope stack lock")
            .scopes()
            .len(),
        baseline_depth + 2
    );
    callback
        .host_state
        .cleanup_invocation_scope_stack(&scope_stack_id);
    callback
        .host_state
        .cleanup_invocation_scope_stack(&overlapping_scope_stack_id);
    assert_eq!(
        invocation_stack
            .read()
            .expect("invocation scope stack lock")
            .scopes()
            .len(),
        baseline_depth
    );
}

#[test]
fn invocation_cleanup_releases_host_state_locks_before_unwinding() {
    enable_operational_logs();
    let state = Arc::new(WorkerHostRuntimeState::new(
        ACTIVATION_ID.into(),
        AUTH_TOKEN.into(),
    ));
    let stack = nemo_relay_runtime::api::runtime::create_scope_stack();
    let scope_stack_id = state
        .insert_invocation_scope_stack(stack.clone(), None)
        .expect("invocation scope stack should insert");
    let invocation_stack = state
        .stack(&scope_stack_id)
        .expect("invocation scope stack lookup should succeed")
        .expect("invocation scope stack should exist");
    let baseline_depth = invocation_stack
        .read()
        .expect("scope stack lock")
        .scopes()
        .len();
    with_scope_stack(invocation_stack.clone(), || {
        push_scope(
            PushScopeParams::builder()
                .name("cleanup-lock-test")
                .scope_type(ScopeType::Custom)
                .build(),
        )
    })
    .expect("worker scope should push");

    let stack_guard = invocation_stack.write().expect("scope stack lock");
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    let cleanup_state = state.clone();
    let cleanup = std::thread::spawn(move || {
        cleanup_state.cleanup_invocation_scope_stack(&scope_stack_id);
        let _ = done_tx.send(());
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(1);
    loop {
        let cleanup_registered = state
            .scope_stack_cleanups
            .lock()
            .expect("scope cleanup lock")
            .iter()
            .any(|handle| Arc::ptr_eq(handle, &invocation_stack));
        if cleanup_registered
            && state.scope_stacks.try_lock().is_ok()
            && state.pending_scope_cleanups.try_lock().is_ok()
        {
            break;
        }
        assert!(
            std::time::Instant::now() < deadline,
            "scope cleanup should release host state locks before unwinding"
        );
        std::thread::yield_now();
    }

    drop(stack_guard);
    done_rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .expect("scope cleanup thread should finish before timing out");
    cleanup.join().expect("scope cleanup thread should finish");

    assert!(
        state
            .scope_stack_cleanups
            .lock()
            .expect("scope cleanup lock")
            .is_empty()
    );
    assert_eq!(
        invocation_stack
            .read()
            .expect("scope stack lock")
            .scopes()
            .len(),
        baseline_depth
    );
}

#[tokio::test(flavor = "multi_thread")]
async fn dropping_host_stream_sends_explicit_worker_cancellation() {
    enable_operational_logs();
    let mut fixture = pending_worker_stream_with_codec_context("cancel_stream").await;
    fixture
        .yield_tx
        .take()
        .expect("yield signal sent once")
        .send(())
        .expect("worker stream yield signal should be delivered");
    tokio::time::timeout(
        std::time::Duration::from_secs(1),
        fixture.stream.as_mut().unwrap().next(),
    )
    .await
    .expect("worker stream should yield before abandonment")
    .expect("worker stream should yield before abandonment")
    .expect("worker stream chunk should be valid");
    drop(fixture.stream.take());

    assert_worker_stream_cancelled_and_cleaned(&mut fixture).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn closing_worker_stream_waits_for_cancellation_and_codec_cleanup() {
    enable_operational_logs();
    let mut fixture = pending_worker_stream_with_codec_context("close_stream").await;

    fixture
        .stream
        .as_mut()
        .unwrap()
        .close()
        .await
        .expect("explicit close must wait for worker stream cleanup");

    let cancellation = fixture
        .cancel_rx
        .try_recv()
        .expect("close must wait for worker cancellation");
    assert_eq!(cancellation.invocation_id, fixture.invocation_id);
    assert!(cancellation.reason.contains("stopped consuming"));
    assert_request_codec_expired(
        &fixture.callback.host_state,
        &fixture.request_id,
        &fixture.invocation_id,
    );
    assert_worker_stream_dropped_and_cleaned(&mut fixture).await;
}

#[tokio::test(flavor = "multi_thread")]
async fn terminal_worker_stream_error_releases_resources_while_host_stream_is_retained() {
    enable_operational_logs();
    let mut fixture = pending_worker_stream_with_first_chunk(
        "terminal-stream-error",
        Ok(StreamChunk {
            item: Some(StreamItem::Error(test_worker_error())),
        }),
    )
    .await;
    fixture
        .yield_tx
        .take()
        .expect("yield signal sent once")
        .send(())
        .expect("worker stream yield signal should be delivered");
    let error = tokio::time::timeout(
        std::time::Duration::from_secs(1),
        fixture.stream.as_mut().expect("host stream").next(),
    )
    .await
    .expect("worker error should arrive promptly")
    .expect("worker stream should yield its terminal error")
    .expect_err("worker error should remain an error");
    assert!(
        error
            .to_string()
            .contains("worker.failed: Reported by plugin 'fixture_worker': boom")
    );
    fixture.stream.as_mut().unwrap().close().await.unwrap();
    let cancellation = fixture
        .cancel_rx
        .try_recv()
        .expect("terminal error close must wait for worker cleanup acknowledgment");
    assert_eq!(cancellation.invocation_id, fixture.invocation_id);

    assert_worker_stream_dropped_and_cleaned(&mut fixture).await;
    assert!(
        tokio::time::timeout(
            std::time::Duration::from_secs(1),
            fixture
                .stream
                .as_mut()
                .expect("retained host stream")
                .next(),
        )
        .await
        .expect("host stream should close after its terminal error")
        .is_none()
    );

    // Keep the consumer object alive through every cleanup assertion.
    drop(fixture.stream.take());
}

#[test]
fn terminalizing_forwarded_worker_stream_disconnects_its_producer() {
    let (tx, rx) = mpsc::channel(1);
    let (_completion_tx, completion_rx) = watch::channel(None);
    let mut stream = WorkerForwardedLlmStream {
        receiver: Some(tokio_stream::wrappers::ReceiverStream::new(rx)),
        completion: completion_rx,
        close_result: None,
    };

    Pin::new(&mut stream).terminalize();

    assert!(tx.is_closed());
}

#[tokio::test]
async fn retrying_worker_stream_close_still_waits_after_the_first_future_is_cancelled() {
    let (_stream_tx, stream_rx) = mpsc::channel(1);
    let (completion_tx, completion_rx) = watch::channel(None);
    let mut stream = WorkerForwardedLlmStream {
        receiver: Some(tokio_stream::wrappers::ReceiverStream::new(stream_rx)),
        completion: completion_rx,
        close_result: None,
    };

    // Creating close initiates shutdown by dropping the receiver. Cancelling
    // that future must not consume the only observer of producer cleanup.
    drop(Pin::new(&mut stream).close());

    let mut retry = Pin::new(&mut stream).close();
    tokio::select! {
        biased;
        result = retry.as_mut() => {
            panic!("retry completed before producer cleanup: {result:?}");
        }
        _ = tokio::task::yield_now() => {}
    }

    completion_tx.send_replace(Some(Ok(())));
    retry.await.expect("retry must observe producer cleanup");
    Pin::new(&mut stream)
        .close()
        .await
        .expect("completed close remains idempotent");
}

#[tokio::test(flavor = "multi_thread")]
#[allow(clippy::await_holding_lock)] // The process-wide test mutex serializes global registrations.
async fn install_registrations_covers_registry_error_edges() {
    let _runtime_guard = crate::test_support::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    enable_operational_logs();
    for surface in [
        RegistrationSurface::Subscriber,
        RegistrationSurface::ToolSanitizeRequestGuardrail,
        RegistrationSurface::ToolSanitizeResponseGuardrail,
        RegistrationSurface::ToolConditionalExecutionGuardrail,
        RegistrationSurface::ToolRequestIntercept,
        RegistrationSurface::ToolExecutionIntercept,
        RegistrationSurface::LlmSanitizeRequestGuardrail,
        RegistrationSurface::LlmSanitizeResponseGuardrail,
        RegistrationSurface::LlmConditionalExecutionGuardrail,
        RegistrationSurface::LlmRequestIntercept,
        RegistrationSurface::LlmExecutionIntercept,
        RegistrationSurface::LlmStreamExecutionIntercept,
    ] {
        let duplicate_name = format!("duplicate_worker_{surface:?}");
        let (instance, _shutdown) = fake_worker_instance(vec![
            registration(surface, &duplicate_name),
            registration(surface, &duplicate_name),
        ])
        .await;
        let mut ctx = HostPluginRegistrationContext::new();
        let error = match instance.install_registrations(&mut ctx) {
            Err(error) => error,
            Ok(()) => panic!("{surface:?}: duplicate worker registration should fail"),
        };
        assert!(
            error.to_string().contains("duplicate")
                || error.to_string().contains("already registered"),
            "{surface:?}: {error}"
        );
        let mut registrations = ctx.into_registrations();
        crate::rollback_registrations(&mut registrations);
    }

    let (instance, _shutdown) = fake_worker_instance(vec![Registration {
        surface: 999,
        ..registration(RegistrationSurface::Subscriber, "bad")
    }])
    .await;
    let mut ctx = HostPluginRegistrationContext::new();
    assert!(
        instance
            .install_registrations(&mut ctx)
            .expect_err("unsupported registration surface should fail")
            .to_string()
            .contains("unsupported registration surface")
    );

    let (instance, _shutdown) =
        fake_worker_instance(vec![registration(RegistrationSurface::Unspecified, "bad")]).await;
    let mut ctx = HostPluginRegistrationContext::new();
    assert!(
        instance
            .install_registrations(&mut ctx)
            .expect_err("unspecified registration surface should fail")
            .to_string()
            .contains("unspecified registration surface")
    );
}

#[tokio::test(flavor = "multi_thread")]
#[allow(clippy::await_holding_lock)] // The process-wide test mutex intentionally serializes runtime state.
async fn installed_callbacks_apply_surface_specific_fallbacks() {
    struct RuntimeCleanup {
        registrations: Option<HostPluginRegistrationContext>,
    }

    impl Drop for RuntimeCleanup {
        fn drop(&mut self) {
            if let Some(context) = self.registrations.take() {
                let mut registrations = context.into_registrations();
                crate::rollback_registrations(&mut registrations);
            }
            let context = nemo_relay_runtime::api::runtime::global_context();
            *context.write().unwrap_or_else(|error| error.into_inner()) =
                NemoRelayContextState::new();
        }
    }

    enable_operational_logs();
    let registrations = vec![
        registration(RegistrationSurface::Subscriber, "fallback_subscriber"),
        registration(RegistrationSurface::MarkSanitizeGuardrail, "fallback_mark"),
        registration(
            RegistrationSurface::ScopeSanitizeStartGuardrail,
            "fallback_scope_start",
        ),
        registration(
            RegistrationSurface::ScopeSanitizeEndGuardrail,
            "fallback_scope_end",
        ),
        registration(
            RegistrationSurface::ToolSanitizeRequestGuardrail,
            "fallback_tool_request",
        ),
        registration(
            RegistrationSurface::ToolSanitizeResponseGuardrail,
            "fallback_tool_response",
        ),
        registration(
            RegistrationSurface::LlmSanitizeRequestGuardrail,
            "fallback_llm_request",
        ),
        registration(
            RegistrationSurface::LlmSanitizeResponseGuardrail,
            "fallback_llm_response",
        ),
    ];
    let (mut instance, _instance_shutdown) = fake_worker_instance(registrations).await;
    let (error_client, _error_shutdown) = fake_worker_client(|_| InvokeResponse {
        result: Some(InvokeResult::Error(WorkerError {
            code: "worker.failed".into(),
            message: "callback unavailable".into(),
            retryable: false,
            downstream_continuation_id: None,
            http_status: None,
        })),
    })
    .await;
    instance.client = error_client;

    let _runtime_guard = crate::test_support::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let context = nemo_relay_runtime::api::runtime::global_context();
    *context.write().unwrap() = NemoRelayContextState::new();

    let mut registration_context = HostPluginRegistrationContext::new();
    instance
        .install_registrations(&mut registration_context)
        .expect("worker registrations should install");
    let _cleanup = RuntimeCleanup {
        registrations: Some(registration_context),
    };

    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder()
            .name("fallback-event")
            .data(json!({"preserved": true}))
            .metadata(json!({"preserved": true}))
            .build(),
        None,
        None,
    ));
    let tool_request = json!({"request": "preserved"});
    let tool_response = json!({"response": "preserved"});
    let llm_request = valid_llm_request();
    let llm_response = json!({"response": "preserved"});

    let (
        subscribers,
        mark_entries,
        scope_start_entries,
        scope_end_entries,
        tool_request_entries,
        tool_response_entries,
        llm_request_entries,
        llm_response_entries,
    ) = {
        let state = context.read().unwrap();
        (
            state.collect_event_subscribers(&[]),
            NemoRelayContextState::event_sanitize_entries(
                &state.mark_sanitize_guardrails,
                &[],
                nemo_relay_runtime::api::registry::RuntimeRegistrationKind::MarkSanitizeGuardrail,
            ),
            NemoRelayContextState::event_sanitize_entries(
                &state.scope_sanitize_start_guardrails,
                &[],
                nemo_relay_runtime::api::registry::RuntimeRegistrationKind::ScopeSanitizeStartGuardrail,
            ),
            NemoRelayContextState::event_sanitize_entries(
                &state.scope_sanitize_end_guardrails,
                &[],
                nemo_relay_runtime::api::registry::RuntimeRegistrationKind::ScopeSanitizeEndGuardrail,
            ),
            state.tool_sanitize_request_entries(&[]),
            state.tool_sanitize_response_entries(&[]),
            state.llm_sanitize_request_entries(&[]),
            state.llm_sanitize_response_entries(&[]),
        )
    };
    nemo_relay_runtime::api::runtime::subscriber_dispatcher::dispatch_sanitized_event(
        event.clone(),
        Vec::new(),
        &subscribers,
        nemo_relay_runtime::api::runtime::current_scope_stack(),
    );

    for entries in [mark_entries, scope_start_entries, scope_end_entries] {
        let sanitized =
            NemoRelayContextState::event_sanitize_snapshot_chain(event.clone(), &entries).await;
        assert_eq!(sanitized.data(), None);
        assert_eq!(sanitized.metadata(), None);
    }

    assert_eq!(
        NemoRelayContextState::tool_sanitize_request_snapshot_chain(
            "tool",
            tool_request.clone(),
            &tool_request_entries,
        )
        .await,
        None
    );
    assert_eq!(
        NemoRelayContextState::tool_sanitize_response_snapshot_chain(
            "tool",
            tool_response.clone(),
            &tool_response_entries,
        )
        .await,
        None
    );
    assert_eq!(
        NemoRelayContextState::llm_sanitize_request_snapshot_chain(
            llm_request.clone(),
            nemo_relay_runtime::api::runtime::LlmSanitizeRequestContext::default(),
            &llm_request_entries,
        )
        .await,
        None,
    );
    assert_eq!(
        NemoRelayContextState::llm_sanitize_response_snapshot_chain(
            llm_response.clone(),
            nemo_relay_runtime::api::runtime::LlmSanitizeResponseContext::default(),
            &llm_response_entries,
        )
        .await,
        None,
    );
    nemo_relay_runtime::api::subscriber::flush_subscribers()
        .expect("subscriber callback should flush");
}

#[tokio::test(flavor = "multi_thread")]
async fn adapter_register_rejects_config_drift_even_without_validation_call() {
    enable_operational_logs();
    let (instance, _shutdown) = fake_worker_instance(Vec::new()).await;
    let adapter = WorkerPluginAdapter {
        plugin_kind: "fixture_worker".into(),
        allows_multiple_components: false,
        instance: Arc::new(instance),
    };
    let mut ctx = HostPluginRegistrationContext::new();
    let changed = serde_json::Map::from_iter([("changed".into(), json!(true))]);

    let error = adapter
        .register(&changed, &mut ctx)
        .await
        .expect_err("config drift should fail registration");
    assert!(error.to_string().contains("config changed"), "{error}");
}

// The fake server must keep serving the shutdown RPC while the instance drops synchronously.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn install_registrations_requires_a_prepared_plan() {
    enable_operational_logs();
    let (mut instance, _shutdown) = fake_worker_instance(Vec::new()).await;
    instance.registrations = tokio::sync::OnceCell::new();
    let mut ctx = HostPluginRegistrationContext::new();

    let error = instance
        .install_registrations(&mut ctx)
        .expect_err("an unprepared worker registration plan must fail");

    assert!(
        error
            .to_string()
            .contains("worker registration plan is not prepared"),
        "{error}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn adapter_registration_requests_the_deferred_plan_once() {
    enable_operational_logs();
    let (client, _worker_shutdown, _cancel_rx, register_calls) = fake_worker_client_with_handlers(
        |_| {
            Box::pin(async {
                InvokeResponse {
                    result: Some(InvokeResult::Completed(())),
                }
            })
        },
        |_| Box::pin(tokio_stream::empty()) as FakeInvokeStream,
    )
    .await;
    let (mut instance, _instance_shutdown) = fake_worker_instance(Vec::new()).await;
    instance.client = client;
    instance.registrations = tokio::sync::OnceCell::new();
    let adapter = WorkerPluginAdapter {
        plugin_kind: "fixture_worker".into(),
        allows_multiple_components: true,
        instance: Arc::new(instance),
    };
    let config = serde_json::Map::new();

    assert_eq!(register_calls.load(Ordering::Relaxed), 0);
    adapter
        .register(&config, &mut HostPluginRegistrationContext::new())
        .await
        .expect("the first component registration should request the plan");
    adapter
        .register(&config, &mut HostPluginRegistrationContext::new())
        .await
        .expect("the second component registration should reuse the plan");
    assert_eq!(register_calls.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn host_runtime_service_covers_auth_scope_and_ack_errors() {
    enable_operational_logs();
    let state = Arc::new(WorkerHostRuntimeState::new(
        ACTIVATION_ID.into(),
        AUTH_TOKEN.into(),
    ));
    let service = WorkerHostRuntimeService {
        state: state.clone(),
    };

    let diagnostics_auth_error = service
        .get_runtime_diagnostics(Request::new(GetRuntimeDiagnosticsRequest {
            credentials: Some(pb::Credentials {
                activation_id: "wrong".into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect_err("bad activation id should fail diagnostics auth");
    assert_eq!(diagnostics_auth_error.code(), tonic::Code::Unauthenticated);
    let diagnostics = service
        .get_runtime_diagnostics(Request::new(GetRuntimeDiagnosticsRequest {
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect("diagnostics request should succeed")
        .into_inner();
    assert!(diagnostics.entries.len() <= 32);

    let auth_error = service
        .emit_mark(Request::new(EmitMarkRequest {
            scope: None,
            credentials: Some(pb::Credentials {
                activation_id: "wrong".into(),
                auth_token: AUTH_TOKEN.into(),
            }),
            mark: Some(pb::PendingMarkSpec {
                name: "auth-failure".into(),
                data: None,
                metadata: None,
                data_schema: None,
                severity: None,
                category: None,
                ..Default::default()
            }),
        }))
        .await
        .expect_err("bad activation id should fail auth");
    assert_eq!(auth_error.code(), tonic::Code::Unauthenticated);

    let ack = service
        .emit_mark(Request::new(EmitMarkRequest {
            scope: Some(ScopeContext {
                scope_stack_id: "missing-stack".into(),
                parent_scope_id: String::new(),
            }),
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
            mark: Some(pb::PendingMarkSpec {
                name: "missing-stack".into(),
                data: None,
                metadata: None,
                data_schema: None,
                severity: None,
                category: None,
                ..Default::default()
            }),
        }))
        .await
        .expect_err("missing stack should return host ack");
    assert_eq!(ack.code(), tonic::Code::NotFound);
    assert!(ack.message().contains("scope stack binding"));

    let _ack = service
        .emit_mark(Request::new(EmitMarkRequest {
            scope: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
            mark: Some(pb::PendingMarkSpec {
                name: "no-scope".into(),
                data: None,
                metadata: None,
                data_schema: None,
                severity: None,
                category: None,
                ..Default::default()
            }),
        }))
        .await
        .expect("no-scope mark should succeed")
        .into_inner();

    let _ack = service
        .emit_mark(Request::new(EmitMarkRequest {
            scope: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
            mark: Some(pb::PendingMarkSpec {
                name: "telemetry-options".into(),
                data: Some(
                    json_envelope("nemo.relay.Json@1", &json!({"measurements": []})).unwrap(),
                ),
                metadata: None,
                data_schema: Some(pb::DataSchema {
                    name: "nemo.relay.metric_measurements".into(),
                    version: "1".into(),
                }),
                severity: None,
                category: Some("custom".into()),
                ..Default::default()
            }),
        }))
        .await
        .expect("typed mark options should return host ack")
        .into_inner();

    for request in [
        EmitMarkRequest {
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
            mark: Some(pb::PendingMarkSpec {
                name: "bad-schema".into(),
                data_schema: Some(pb::DataSchema {
                    name: String::new(),
                    version: "1".into(),
                }),
                ..Default::default()
            }),
            ..EmitMarkRequest::default()
        },
        EmitMarkRequest {
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
            mark: Some(pb::PendingMarkSpec {
                name: "bad-severity".into(),
                severity: Some(999),
                ..Default::default()
            }),
            ..EmitMarkRequest::default()
        },
    ] {
        let ack = service
            .emit_mark(Request::new(request))
            .await
            .expect_err("invalid mark options should return host ack");
        assert_eq!(ack.code(), tonic::Code::InvalidArgument);
        assert!(ack.message().contains("validation error"));
    }

    let push = service
        .push_scope(Request::new(PushScopeRequest {
            scope: None,
            name: "invalid-json-scope".into(),
            scope_type: ProtoScopeType::Custom as i32,
            data: Some(pb::JsonValue {
                json: b"not-json".to_vec(),
            }),
            metadata: None,
            input: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
            time: None.map(|micros: i64| prost_types::Timestamp {
                seconds: micros.div_euclid(1_000_000),
                nanos: (micros.rem_euclid(1_000_000) * 1000) as i32,
            }),
        }))
        .await
        .expect_err("invalid JSON should be structured");
    assert!(push.message().contains("invalid JSON"));

    let historical_events = Arc::new(Mutex::new(Vec::<Event>::new()));
    let captured_historical_events = Arc::clone(&historical_events);
    nemo_relay_runtime::api::subscriber::register_subscriber(
        "worker-historical-scope-timestamps",
        Arc::new(move |event| {
            if event.name() == "historical-scope" {
                captured_historical_events
                    .lock()
                    .expect("historical events lock")
                    .push(event.clone());
            }
        }),
    )
    .expect("historical timestamp subscriber should register");

    let historical_push = service
        .push_scope(Request::new(PushScopeRequest {
            scope: None,
            name: "historical-scope".into(),
            scope_type: ProtoScopeType::Custom as i32,
            data: None,
            metadata: None,
            input: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
            time: Some(-2).map(|micros: i64| prost_types::Timestamp {
                seconds: micros.div_euclid(1_000_000),
                nanos: (micros.rem_euclid(1_000_000) * 1000) as i32,
            }),
        }))
        .await
        .expect("historical scope should push")
        .into_inner();

    let historical_handle_id = historical_push.scope_handle_id;
    assert_eq!(
        state
            .scope_handles
            .lock()
            .expect("scope handles lock")
            .get(&historical_handle_id)
            .expect("historical scope handle")
            .handle
            .started_at
            .timestamp_micros(),
        -2
    );

    let invalid_pop = service
        .pop_scope(Request::new(PopScopeRequest {
            scope_handle_id: historical_handle_id.clone(),
            output: None,
            metadata: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
            time: Some(i64::MAX).map(|micros: i64| prost_types::Timestamp {
                seconds: micros.div_euclid(1_000_000),
                nanos: (micros.rem_euclid(1_000_000) * 1000) as i32,
            }),
        }))
        .await
        .expect_err("invalid timestamp should return a host ack");
    assert_eq!(invalid_pop.code(), tonic::Code::InvalidArgument);
    assert!(
        invalid_pop
            .message()
            .contains("invalid google.protobuf.Timestamp")
    );
    assert!(
        state
            .scope_handles
            .lock()
            .expect("scope handles lock")
            .contains_key(&historical_handle_id),
        "an invalid timestamp must not consume the pop handle"
    );

    let _historical_pop = service
        .pop_scope(Request::new(PopScopeRequest {
            scope_handle_id: historical_handle_id.clone(),
            output: None,
            metadata: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
            time: Some(0).map(|micros: i64| prost_types::Timestamp {
                seconds: micros.div_euclid(1_000_000),
                nanos: (micros.rem_euclid(1_000_000) * 1000) as i32,
            }),
        }))
        .await
        .expect("epoch timestamp should pop")
        .into_inner();

    assert!(
        !state
            .scope_handles
            .lock()
            .expect("scope handles lock")
            .contains_key(&historical_handle_id)
    );
    nemo_relay_runtime::api::subscriber::flush_subscribers()
        .expect("historical timestamp events should flush");
    assert!(
        nemo_relay_runtime::api::subscriber::deregister_subscriber(
            "worker-historical-scope-timestamps"
        )
        .expect("historical timestamp subscriber should deregister")
    );
    {
        let historical_events = historical_events.lock().expect("historical events lock");
        let historical_start = historical_events
            .iter()
            .find(|event| event.scope_category() == Some(ScopeCategory::Start))
            .expect("historical start event");
        let historical_end = historical_events
            .iter()
            .find(|event| event.scope_category() == Some(ScopeCategory::End))
            .expect("historical end event");
        assert_eq!(historical_start.timestamp().timestamp_micros(), -2);
        assert_eq!(historical_end.timestamp().timestamp_micros(), 0);
    }

    let pop_error = service
        .pop_scope(Request::new(PopScopeRequest {
            scope_handle_id: "missing-scope".into(),
            output: None,
            metadata: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
            time: None.map(|micros: i64| prost_types::Timestamp {
                seconds: micros.div_euclid(1_000_000),
                nanos: (micros.rem_euclid(1_000_000) * 1000) as i32,
            }),
        }))
        .await
        .expect_err("missing scope handle should fail");
    assert_eq!(pop_error.code(), tonic::Code::NotFound);

    let created = service
        .create_scope_stack(Request::new(CreateScopeStackRequest {
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect("scope stack should be created")
        .into_inner();
    let scope_stack_id = created.scope_stack_id.clone();
    assert!(
        state
            .stack("")
            .expect("empty stack id should be valid")
            .is_none()
    );
    let _dropped = service
        .drop_scope_stack(Request::new(DropScopeStackRequest {
            scope_stack_id: scope_stack_id.clone(),
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect("scope stack should be dropped")
        .into_inner();

    assert_eq!(
        state
            .stack(&scope_stack_id)
            .expect_err("dropped stack should be removed")
            .code(),
        tonic::Code::NotFound
    );

    assert_eq!(service.with_stack(None, || Ok(7)).unwrap(), 7);
    let called = AtomicBool::new(false);
    let error = service
        .with_stack(
            Some(&ScopeContext {
                scope_stack_id: String::new(),
                parent_scope_id: String::new(),
            }),
            || {
                called.store(true, Ordering::SeqCst);
                Ok(7)
            },
        )
        .expect_err("an explicit empty binding must not select an ambient stack");
    assert_eq!(error.code(), tonic::Code::NotFound);
    assert!(!called.load(Ordering::SeqCst));
}

#[tokio::test]
async fn host_runtime_codec_capabilities_are_directional_authorized_and_ephemeral() {
    let state = Arc::new(WorkerHostRuntimeState::new(
        ACTIVATION_ID.into(),
        AUTH_TOKEN.into(),
    ));
    let service = WorkerHostRuntimeService {
        state: state.clone(),
    };
    let codec = Arc::new(OpenAIChatCodec);
    let request_codec: Arc<dyn LlmCodec> = codec.clone();
    let response_codec: Arc<dyn LlmResponseCodec> = codec.clone();
    let invocation_id = "sanitize-invocation";
    let request_capability_guard = state
        .issue_request_codec(invocation_id, request_codec)
        .unwrap();
    let response_capability_guard = state
        .issue_response_codec(invocation_id, response_codec)
        .unwrap();
    let request_capability = request_capability_guard.id().to_owned();
    let response_capability = response_capability_guard.id().to_owned();
    let request = LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({
            "model": "gpt-test",
            "messages": [{"role": "user", "content": "secret"}],
            "preserve": true
        }),
    };

    let unauthorized = service
        .decode_llm_codec_request(Request::new(LlmCodecDecodeRequest {
            codec_capability_id: request_capability.clone(),
            invocation_id: invocation_id.into(),
            request: Some(json_envelope("nemo.relay.LlmRequest@1", &request).unwrap()),
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: "wrong".into(),
            }),
        }))
        .await
        .expect_err("wrong activation credentials must be rejected");
    assert_eq!(unauthorized.code(), tonic::Code::Unauthenticated);

    let forged = service
        .decode_llm_codec_request(Request::new(LlmCodecDecodeRequest {
            codec_capability_id: "codec-forged".into(),
            invocation_id: invocation_id.into(),
            request: Some(json_envelope("nemo.relay.LlmRequest@1", &request).unwrap()),
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect_err("forged capability must be rejected");
    assert_eq!(forged.code(), tonic::Code::NotFound);

    let wrong_direction = service
        .decode_llm_codec_request(Request::new(LlmCodecDecodeRequest {
            codec_capability_id: response_capability.clone(),
            invocation_id: invocation_id.into(),
            request: Some(json_envelope("nemo.relay.LlmRequest@1", &request).unwrap()),
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect_err("response capability cannot decode requests");
    assert_eq!(wrong_direction.code(), tonic::Code::InvalidArgument);

    let wrong_invocation = service
        .decode_llm_codec_request(Request::new(LlmCodecDecodeRequest {
            codec_capability_id: request_capability.clone(),
            invocation_id: "another-invocation".into(),
            request: Some(json_envelope("nemo.relay.LlmRequest@1", &request).unwrap()),
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect_err("a capability cannot be reused by another invocation");
    assert_eq!(wrong_invocation.code(), tonic::Code::PermissionDenied);

    let wrong_invocation = state
        .response_codec(&response_capability, "another-invocation")
        .err()
        .expect("response capability must remain invocation-bound");
    assert_eq!(wrong_invocation.code(), tonic::Code::PermissionDenied);

    let wrong_direction = state
        .response_codec(&request_capability, invocation_id)
        .err()
        .expect("request capability cannot decode responses");
    assert_eq!(wrong_direction.code(), tonic::Code::InvalidArgument);

    let decoded = service
        .decode_llm_codec_request(Request::new(LlmCodecDecodeRequest {
            codec_capability_id: request_capability.clone(),
            invocation_id: invocation_id.into(),
            request: Some(json_envelope("nemo.relay.LlmRequest@1", &request).unwrap()),
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect("active request capability decodes")
        .into_inner();
    assert!(decoded.error().is_none());
    let decoded = decoded.value().expect("decoded request value");

    let annotated: AnnotatedLlmRequest = decode_json_envelope(&decoded).unwrap();
    assert_eq!(annotated.model.as_deref(), Some("gpt-test"));

    let encoded = service
        .encode_llm_codec_request(Request::new(LlmCodecEncodeRequest {
            codec_capability_id: request_capability.clone(),
            invocation_id: invocation_id.into(),
            annotated_request: Some(
                json_envelope("nemo.relay.AnnotatedLlmRequest@2", &annotated).unwrap(),
            ),
            original_request: Some(json_envelope("nemo.relay.LlmRequest@1", &request).unwrap()),
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect("active request capability encodes")
        .into_inner();
    assert!(encoded.error().is_none());
    let encoded = encoded.value().expect("encoded request value");

    let encoded: LlmRequest = decode_json_envelope(&encoded).unwrap();
    assert_eq!(encoded.content["preserve"], json!(true));

    let response = json!({
        "id": "chatcmpl-test",
        "model": "gpt-test",
        "choices": [{
            "index": 0,
            "message": {"role": "assistant", "content": "secret"},
            "finish_reason": "stop"
        }]
    });
    let decoded = service
        .decode_llm_codec_response(Request::new(LlmCodecDecodeResponse {
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
            codec_capability_id: response_capability.clone(),
            invocation_id: invocation_id.into(),
            response: Some(json_envelope(JSON_SCHEMA, &response).unwrap()),
        }))
        .await
        .expect("active response capability decodes")
        .into_inner();
    assert!(decoded.error().is_none());

    drop(request_capability_guard);
    drop(response_capability_guard);
    let expired = service
        .decode_llm_codec_request(Request::new(LlmCodecDecodeRequest {
            codec_capability_id: request_capability,
            invocation_id: invocation_id.into(),
            request: Some(json_envelope("nemo.relay.LlmRequest@1", &request).unwrap()),
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect_err("removed capability must expire");
    assert_eq!(expired.code(), tonic::Code::NotFound);
}

#[tokio::test]
async fn host_runtime_rejects_oversized_codec_encode_response() {
    const CALLBACK: &str = "rewrite-request";
    const LIMIT: usize = 2048;
    let mut state = WorkerHostRuntimeState::new(ACTIVATION_ID.into(), AUTH_TOKEN.into());
    state.message_limits.by_name.insert(CALLBACK.into(), LIMIT);
    let state = Arc::new(state);
    let invocation_id = "codec-invocation";
    let codec = Arc::new(OpenAIChatCodec);
    let capability = state
        .issue_request_codec(invocation_id, codec.clone())
        .unwrap();
    let service = WorkerHostRuntimeService { state };
    let original = LlmRequest {
        headers: Map::from_iter([("x-test".into(), json!("x".repeat(1200)))]),
        content: json!({"model": "gpt-test", "messages": [{"role": "user", "content": "small"}]}),
    };
    let mut annotated = codec.decode(&original).unwrap();
    annotated
        .extra
        .insert("added".into(), json!("y".repeat(1200)));
    let request = LlmCodecEncodeRequest {
        credentials: Some(pb::Credentials {
            activation_id: ACTIVATION_ID.into(),
            auth_token: AUTH_TOKEN.into(),
        }),
        codec_capability_id: capability.id().to_owned(),
        invocation_id: invocation_id.into(),
        annotated_request: Some(encode_wire(&annotated).unwrap()),
        original_request: Some(encode_wire(&original).unwrap()),
    };
    check_codec_encode_size(&request, LIMIT).expect("the paired input must fit");

    let error = service
        .encode_llm_codec_request(nemo_relay_worker_proto::callback_request(request, CALLBACK))
        .await
        .expect_err("the encoded reply combines the original headers and the added field");

    assert_eq!(error.code(), tonic::Code::ResourceExhausted);
    assert!(
        error
            .message()
            .starts_with(WORKER_MESSAGE_SIZE_ERROR_PREFIX)
    );
    assert!(error.message().contains("2048 bytes"));
    assert!(error.message().contains("load.max_message_bytes.by_name"));
    let callback_error = worker_error_to_flow(WorkerError {
        code: "worker.error".into(),
        message: format!("transport failed: {error}"),
        ..Default::default()
    });
    assert!(is_worker_message_size_error(&callback_error));
}

#[tokio::test]
async fn host_runtime_service_reports_poisoned_internal_locks() {
    enable_operational_logs();
    let state = Arc::new(WorkerHostRuntimeState::new(
        ACTIVATION_ID.into(),
        AUTH_TOKEN.into(),
    ));
    poison_mutex({
        let state = state.clone();
        move || {
            let _guard = state.scope_handles.lock().expect("scope handles lock");
            panic!("poison scope handles");
        }
    });
    let service = WorkerHostRuntimeService {
        state: state.clone(),
    };
    let push_error = service
        .push_scope(Request::new(PushScopeRequest {
            scope: None,
            name: "poisoned".into(),
            scope_type: ProtoScopeType::Custom as i32,
            data: None,
            metadata: None,
            input: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
            time: None.map(|micros: i64| prost_types::Timestamp {
                seconds: micros.div_euclid(1_000_000),
                nanos: (micros.rem_euclid(1_000_000) * 1000) as i32,
            }),
        }))
        .await
        .expect_err("poisoned scope handle lock should fail");
    assert_eq!(push_error.code(), tonic::Code::Internal);

    let pop_error = service
        .pop_scope(Request::new(PopScopeRequest {
            scope_handle_id: "missing".into(),
            output: None,
            metadata: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
            time: None.map(|micros: i64| prost_types::Timestamp {
                seconds: micros.div_euclid(1_000_000),
                nanos: (micros.rem_euclid(1_000_000) * 1000) as i32,
            }),
        }))
        .await
        .expect_err("poisoned scope handle lock should fail");
    assert_eq!(pop_error.code(), tonic::Code::Internal);

    let state = Arc::new(WorkerHostRuntimeState::new(
        ACTIVATION_ID.into(),
        AUTH_TOKEN.into(),
    ));
    poison_mutex({
        let state = state.clone();
        move || {
            let _guard = state.scope_stacks.lock().expect("scope stacks lock");
            panic!("poison scope stacks");
        }
    });
    let service = WorkerHostRuntimeService { state };
    let create_error = service
        .create_scope_stack(Request::new(CreateScopeStackRequest {
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect_err("poisoned scope stack lock should fail");
    assert_eq!(create_error.code(), tonic::Code::Internal);

    let drop_error = service
        .drop_scope_stack(Request::new(DropScopeStackRequest {
            scope_stack_id: "stack".into(),
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect_err("poisoned scope stack lock should fail");
    assert_eq!(drop_error.code(), tonic::Code::Internal);

    let state = Arc::new(WorkerHostRuntimeState::new(
        ACTIVATION_ID.into(),
        AUTH_TOKEN.into(),
    ));
    poison_mutex({
        let state = state.clone();
        move || {
            let _guard = state.codecs.lock().expect("codecs lock");
            panic!("poison codecs");
        }
    });
    let insert_error = match state.issue_request_codec("invocation", Arc::new(OpenAIChatCodec)) {
        Ok(_) => panic!("poisoned codec lock should reject capability insertion"),
        Err(error) => error,
    };
    assert!(matches!(
        insert_error,
        FlowError::Internal(message) if message.contains("codec lock poisoned")
    ));

    let (callback, _shutdown) = fake_callback_service(|_| InvokeResponse {
        result: Some(InvokeResult::Completed(())),
    })
    .await;
    poison_mutex({
        let state = callback.host_state.clone();
        move || {
            let _guard = state.codecs.lock().expect("codecs lock");
            panic!("poison callback codecs");
        }
    });
    let codec = Arc::new(OpenAIChatCodec);
    let context = LlmExecutionContext::new(
        LlmSanitizeRequestContext::for_request_codec(Some(codec.clone())),
        Some(LlmSanitizeResponseContext::for_response_codec(Some(codec))),
    );
    let error = callback
        .invoke_llm_execution(
            "poisoned-codec-context",
            "model",
            valid_llm_request(),
            context,
            Arc::new(|request| Box::pin(async move { Ok(request.content) })),
        )
        .await
        .expect_err("poisoned codec setup must fail before invoking the worker");
    assert!(matches!(
        error,
        FlowError::Internal(message) if message.contains("codec lock poisoned")
    ));
    assert!(
        callback
            .host_state
            .continuations
            .lock()
            .expect("continuation lock")
            .is_empty(),
        "failed codec setup must remove its continuation"
    );
    assert!(
        callback
            .host_state
            .scope_stacks
            .lock()
            .expect("scope stack lock")
            .is_empty(),
        "failed codec setup must remove its invocation scope stack"
    );
}

#[test]
fn owned_worker_runtime_drop_is_idempotent_when_runtime_already_taken() {
    enable_operational_logs();
    let runtime = OwnedWorkerRuntime::new(RuntimeBuilder::new_current_thread().build().unwrap());
    runtime.stop();
    drop(runtime);
}

#[tokio::test]
async fn host_runtime_service_covers_continuation_errors_and_stream_items() {
    enable_operational_logs();
    let state = Arc::new(WorkerHostRuntimeState::new(
        ACTIVATION_ID.into(),
        AUTH_TOKEN.into(),
    ));
    let service = WorkerHostRuntimeService {
        state: state.clone(),
    };

    let llm_continuation = state
        .insert_continuation(Continuation::llm(Arc::new(|request| {
            Box::pin(async move { Ok(request.content) })
        })))
        .expect("llm continuation should insert");
    let wrong_type = service
        .tool_next(Request::new(ToolNextRequest {
            continuation_id: llm_continuation,
            value: Some(json_envelope(JSON_SCHEMA, &json!({})).expect("json envelope")),
            scope: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect_err("wrong continuation type should fail");
    assert_eq!(wrong_type.code(), tonic::Code::InvalidArgument);

    let tool_continuation = state
        .insert_continuation(Continuation::tool(Arc::new(|value| {
            Box::pin(async move { Ok(ToolExecutionResult::new(value)) })
        })))
        .expect("tool continuation should insert");
    let invalid_tool_json = service
        .tool_next(Request::new(ToolNextRequest {
            continuation_id: tool_continuation,
            value: Some(pb::JsonValue {
                json: b"not-json".to_vec(),
            }),
            scope: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect_err("invalid tool next JSON should fail");
    assert_eq!(invalid_tool_json.code(), tonic::Code::InvalidArgument);

    let tool_continuation = state
        .insert_continuation(Continuation::tool(Arc::new(|_value| {
            Box::pin(async move {
                panic!("worker tool next panic");
            })
        })))
        .expect("panicking tool continuation should insert");
    let result = service
        .tool_next(Request::new(ToolNextRequest {
            continuation_id: tool_continuation,
            value: Some(json_envelope(JSON_SCHEMA, &json!({})).expect("json envelope")),
            scope: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect("tool panic should become a structured result")
        .into_inner();
    assert!(
        result
            .error()
            .is_some_and(|error| error.message.contains("worker tool next panic"))
    );

    let llm_continuation = state
        .insert_continuation(Continuation::llm(Arc::new(|request| {
            Box::pin(async move { Ok(request.content) })
        })))
        .expect("llm continuation should insert");
    let invalid_llm_json = service
        .llm_next(Request::new(LlmNextRequest {
            continuation_id: llm_continuation,
            request: Some(pb::LlmRequest {
                headers: Some(pb::JsonObject::default()),
                content: Some(pb::JsonValue {
                    json: b"not-json".to_vec(),
                }),
            }),
            scope: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect_err("invalid LLM next request should fail");
    assert_eq!(invalid_llm_json.code(), tonic::Code::InvalidArgument);

    let llm_continuation = state
        .insert_continuation(Continuation::llm(Arc::new(|_request| {
            Box::pin(async move {
                panic!("worker LLM next panic");
            })
        })))
        .expect("panicking LLM continuation should insert");
    let result = service
        .llm_next(Request::new(LlmNextRequest {
            continuation_id: llm_continuation,
            request: Some(
                json_envelope(LLM_REQUEST_SCHEMA, &valid_llm_request())
                    .expect("llm request envelope"),
            ),
            scope: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect("LLM panic should become a structured result")
        .into_inner();
    assert!(
        result
            .error()
            .is_some_and(|error| error.message.contains("worker LLM next panic"))
    );

    let stream_continuation = state
        .insert_continuation(Continuation::llm_stream(Arc::new(|_request| {
            Box::pin(async move {
                Ok(LlmJsonStream::new(tokio_stream::iter(vec![Err(
                    FlowError::Internal("stream item failed".into()),
                )])))
            })
        })))
        .expect("stream continuation should insert");
    let stream_response = service
        .llm_stream_next(Request::new(LlmStreamNextRequest {
            continuation_id: stream_continuation,
            request: Some(
                json_envelope(
                    LLM_REQUEST_SCHEMA,
                    &LlmRequest {
                        headers: serde_json::Map::new(),
                        content: json!({ "prompt": "stream" }),
                    },
                )
                .expect("llm request envelope"),
            ),
            scope: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect("stream next should return stream");
    let mut stream = stream_response.into_inner();
    let chunk = stream
        .next()
        .await
        .expect("stream should yield one item")
        .expect("transport should be ok");
    match chunk.item {
        Some(pb::llm_stream_next_response::Item::Error(error)) => {
            assert!(error.message.contains("stream item failed"));
        }
        other => panic!("expected worker stream error, got {other:?}"),
    }

    let stream_continuation = state
        .insert_continuation(Continuation::llm_stream(Arc::new(|_request| {
            Box::pin(async move {
                Ok(LlmJsonStream::new(futures_util::stream::once(async move {
                    panic!("worker stream next panic");
                    #[allow(unreachable_code)]
                    Ok(json!({}))
                })))
            })
        })))
        .expect("panicking stream continuation should insert");
    let stream_response = service
        .llm_stream_next(Request::new(LlmStreamNextRequest {
            continuation_id: stream_continuation,
            request: Some(
                json_envelope(LLM_REQUEST_SCHEMA, &valid_llm_request())
                    .expect("llm request envelope"),
            ),
            scope: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect("stream next should return a stream before polling");
    let mut stream = stream_response.into_inner();
    let chunk = stream
        .next()
        .await
        .expect("panicking stream should yield one error")
        .expect("panic should be translated into a stream item");
    match chunk.item {
        Some(pb::llm_stream_next_response::Item::Error(error)) => {
            assert!(error.message.contains("worker stream next panic"));
        }
        other => panic!("expected worker panic error, got {other:?}"),
    }

    let stream_continuation = state
        .insert_continuation(Continuation::llm_stream(Arc::new(|_request| {
            Box::pin(async move { Ok(LlmJsonStream::new(tokio_stream::empty())) })
        })))
        .expect("stream continuation should insert");
    let invalid_stream_request = match service
        .llm_stream_next(Request::new(LlmStreamNextRequest {
            continuation_id: stream_continuation,
            request: Some(pb::LlmRequest {
                headers: Some(pb::JsonObject::default()),
                content: Some(pb::JsonValue {
                    json: b"not-json".to_vec(),
                }),
            }),
            scope: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
    {
        Ok(_) => panic!("invalid LLM stream request should fail"),
        Err(error) => error,
    };
    assert_eq!(invalid_stream_request.code(), tonic::Code::InvalidArgument);
}

#[tokio::test]
async fn worker_continuations_reject_calls_after_the_interceptor_settles() {
    enable_operational_logs();
    let state = Arc::new(WorkerHostRuntimeState::new(
        ACTIVATION_ID.into(),
        AUTH_TOKEN.into(),
    ));
    let service = WorkerHostRuntimeService {
        state: state.clone(),
    };
    let provider_calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let (lease, guard) = MiddlewareContinuationLease::capture();
    let continuation_id = state
        .insert_continuation(Continuation::tool(Arc::new({
            let provider_calls = provider_calls.clone();
            move |value| {
                let provider_calls = provider_calls.clone();
                let invocation = lease.begin();
                Box::pin(async move {
                    invocation?
                        .invoke(|| async move {
                            provider_calls.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                            Ok(ToolExecutionResult::new(value))
                        })
                        .await
                })
            }
        })))
        .expect("tool continuation should insert");

    drop(guard);
    let result = service
        .tool_next(Request::new(ToolNextRequest {
            continuation_id: continuation_id.clone(),
            value: Some(json_envelope(JSON_SCHEMA, &json!({})).expect("json envelope")),
            scope: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect("late worker next should return a structured callback error")
        .into_inner();
    assert!(
        result.error().is_some_and(|error| {
            error
                .message
                .contains("execution continuation is no longer active")
        }),
        "late worker next should expose the shared continuation error"
    );
    assert_eq!(provider_calls.load(std::sync::atomic::Ordering::SeqCst), 0);

    state.remove_continuation(&continuation_id);
    let error = service
        .tool_next(Request::new(ToolNextRequest {
            continuation_id,
            value: Some(json_envelope(JSON_SCHEMA, &json!({})).expect("json envelope")),
            scope: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .expect_err("cleaned-up worker continuation should no longer be addressable");
    assert_eq!(error.code(), tonic::Code::NotFound);
    assert_eq!(provider_calls.load(std::sync::atomic::Ordering::SeqCst), 0);
}

#[tokio::test]
async fn worker_continuations_use_the_scope_stack_selected_for_each_call() {
    let state = Arc::new(WorkerHostRuntimeState::new(
        ACTIVATION_ID.into(),
        AUTH_TOKEN.into(),
    ));
    let service = WorkerHostRuntimeService {
        state: state.clone(),
    };
    let mut expected = Vec::new();
    for stack_id in ["worker-next-first", "worker-next-second"] {
        let stack = nemo_relay_runtime::api::runtime::create_scope_stack();
        let scope = nemo_relay_runtime::api::runtime::with_scope_stack(stack.clone(), || {
            nemo_relay_runtime::api::scope::push_scope(
                nemo_relay_runtime::api::scope::PushScopeParams::builder()
                    .name(stack_id)
                    .scope_type(nemo_relay_runtime::api::scope::ScopeType::Agent)
                    .build(),
            )
        })
        .unwrap();
        expected.push(scope.uuid.to_string());
        state.scope_stacks.lock().unwrap().insert(
            stack_id.into(),
            StoredScopeStack {
                lifetime: Arc::default(),
                handle: stack,
                publication_buffer: None,
                continuation_context: None,
                invocation_base_depth: None,
            },
        );
    }
    let continuation_id = state
        .insert_continuation(Continuation::tool(Arc::new(|_| {
            Box::pin(async {
                Ok(ToolExecutionResult::new(json!(
                    nemo_relay_runtime::api::runtime::task_scope_top()
                        .uuid
                        .to_string()
                )))
            })
        })))
        .expect("tool continuation should insert");
    let request = |stack_id: &str| {
        Request::new(ToolNextRequest {
            continuation_id: continuation_id.clone(),
            value: Some(json_envelope(JSON_SCHEMA, &json!({})).expect("json envelope")),
            scope: Some(ScopeContext {
                scope_stack_id: stack_id.into(),
                parent_scope_id: String::new(),
            }),
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        })
    };

    let (first, second) = tokio::join!(
        service.tool_next(request("worker-next-first")),
        service.tool_next(request("worker-next-second"))
    );
    let decode = |response: tonic::Response<pb::ToolNextResponse>| {
        let value = response
            .into_inner()
            .value()
            .expect("tool next should return a value");
        decode_json_value(value.result.as_ref().expect("tool next result")).unwrap()
    };

    assert_eq!(decode(first.unwrap()), json!(expected[0]));
    assert_eq!(decode(second.unwrap()), json!(expected[1]));
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn overlapping_worker_invocations_isolate_scope_stack_mutations() {
    let state = Arc::new(WorkerHostRuntimeState::new(
        ACTIVATION_ID.into(),
        AUTH_TOKEN.into(),
    ));
    let service = WorkerHostRuntimeService {
        state: state.clone(),
    };
    let source_stack = nemo_relay_runtime::api::runtime::create_scope_stack();
    let first_stack_id = state
        .insert_invocation_scope_stack(source_stack.clone(), None)
        .expect("first invocation scope stack should insert");
    let second_stack_id = state
        .insert_invocation_scope_stack(source_stack, None)
        .expect("second invocation scope stack should insert");
    let first_stack = state
        .stack(&first_stack_id)
        .expect("first invocation scope stack lookup should succeed")
        .expect("first invocation scope stack should exist");
    let second_stack = state
        .stack(&second_stack_id)
        .expect("second invocation scope stack lookup should succeed")
        .expect("second invocation scope stack should exist");
    assert!(!Arc::ptr_eq(&first_stack, &second_stack));

    let next_barrier = Arc::new(tokio::sync::Barrier::new(2));
    let continuation_id = state
        .insert_continuation(Continuation::tool(Arc::new(move |_| {
            let next_barrier = next_barrier.clone();
            Box::pin(async move {
                next_barrier.wait().await;
                tokio::task::yield_now().await;
                Ok(ToolExecutionResult::new(json!(
                    nemo_relay_runtime::api::runtime::task_scope_top()
                        .uuid
                        .to_string()
                )))
            })
        })))
        .expect("tool continuation should insert");
    let service = Arc::new(service);
    let invoke = |scope_stack_id: String, name: &'static str| {
        let service = service.clone();
        let continuation_id = continuation_id.clone();
        tokio::spawn(async move {
            let response = service
                .push_scope(Request::new(PushScopeRequest {
                    scope: Some(ScopeContext {
                        scope_stack_id: scope_stack_id.clone(),
                        parent_scope_id: String::new(),
                    }),
                    name: name.into(),
                    scope_type: ProtoScopeType::Custom as i32,
                    data: None,
                    metadata: None,
                    input: None,
                    credentials: Some(pb::Credentials {
                        activation_id: ACTIVATION_ID.into(),
                        auth_token: AUTH_TOKEN.into(),
                    }),
                    time: None.map(|micros: i64| prost_types::Timestamp {
                        seconds: micros.div_euclid(1_000_000),
                        nanos: (micros.rem_euclid(1_000_000) * 1000) as i32,
                    }),
                }))
                .await
                .expect("worker scope should push")
                .into_inner();

            let expected = response
                .scope_handle_id
                .strip_prefix("scope-")
                .expect("worker scope handle should use the documented prefix")
                .to_owned();
            let response = service
                .tool_next(Request::new(ToolNextRequest {
                    continuation_id,
                    value: Some(json_envelope(JSON_SCHEMA, &json!({})).expect("json envelope")),
                    scope: Some(ScopeContext {
                        scope_stack_id,
                        parent_scope_id: String::new(),
                    }),
                    credentials: Some(pb::Credentials {
                        activation_id: ACTIVATION_ID.into(),
                        auth_token: AUTH_TOKEN.into(),
                    }),
                }))
                .await
                .expect("worker continuation should run")
                .into_inner();
            let value = response.value().expect("tool next should return a value");
            let observed = decode_json_value(value.result.as_ref().expect("tool next result"))
                .expect("tool next result should decode");
            (expected, observed)
        })
    };

    let (first, second) = tokio::join!(
        invoke(first_stack_id.clone(), "worker-overlap-first"),
        invoke(second_stack_id.clone(), "worker-overlap-second"),
    );
    let (first_expected, first_observed) = first.expect("first invocation task should finish");
    let (second_expected, second_observed) = second.expect("second invocation task should finish");
    assert_ne!(first_expected, second_expected);
    assert_eq!(first_observed, json!(first_expected));
    assert_eq!(second_observed, json!(second_expected));

    state.remove_continuation(&continuation_id);
    state.cleanup_invocation_scope_stack(&first_stack_id);
    state.cleanup_invocation_scope_stack(&second_stack_id);
}

#[tokio::test]
async fn worker_runtime_scope_calls_restore_managed_parent_and_trace_context() {
    let state = Arc::new(WorkerHostRuntimeState::new(
        ACTIVATION_ID.into(),
        AUTH_TOKEN.into(),
    ));
    let service = WorkerHostRuntimeService {
        state: state.clone(),
    };
    let source_stack = nemo_relay_runtime::api::runtime::create_scope_stack();
    let managed_event_uuid = uuid::Uuid::now_v7();
    let traceparent = "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01";
    let trace_context = nemo_relay_runtime::api::runtime::scope_stack::W3cTraceContext::new(
        traceparent,
        Some("vendor=value".into()),
    )
    .expect("trace context should be valid");
    let scope_stack_id = nemo_relay_runtime::api::runtime::scope_stack::TASK_SCOPE_STACK
        .scope(
            source_stack.clone(),
            nemo_relay_runtime::api::runtime::scope_stack::with_active_event_trace_context(
                managed_event_uuid,
                Some(trace_context),
                async {
                    state
                        .insert_invocation_scope_stack(source_stack, None)
                        .expect("invocation scope stack should insert")
                },
            ),
        )
        .await;
    let context = state
        .invocation_context(&scope_stack_id)
        .expect("invocation context lookup should succeed")
        .expect("invocation context should exist");
    let observed_traceparent = context.run(|| {
        nemo_relay_runtime::api::runtime::scope_stack::active_event_trace_context()
            .map(|context| context.traceparent().to_owned())
    });
    assert_eq!(observed_traceparent.as_deref(), Some(traceparent));

    let parent_response = service
        .push_scope(Request::new(PushScopeRequest {
            scope: Some(ScopeContext {
                scope_stack_id: scope_stack_id.clone(),
                parent_scope_id: String::new(),
            }),
            name: "worker-managed-parent".into(),
            scope_type: ProtoScopeType::Custom as i32,
            data: None,
            metadata: None,
            input: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
            time: None.map(|micros: i64| prost_types::Timestamp {
                seconds: micros.div_euclid(1_000_000),
                nanos: (micros.rem_euclid(1_000_000) * 1000) as i32,
            }),
        }))
        .await
        .expect("managed-parent scope should push")
        .into_inner();
    assert!(!parent_response.scope_handle_id.is_empty());
    let parent_handle = state
        .scope_handles
        .lock()
        .expect("scope handle lock")
        .get(&parent_response.scope_handle_id)
        .expect("parent scope handle should be retained")
        .handle
        .clone();
    assert_eq!(parent_handle.parent_uuid, Some(managed_event_uuid));

    state.cleanup_invocation_scope_stack(&scope_stack_id);
}

fn valid_llm_request() -> LlmRequest {
    LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({ "prompt": "unit" }),
    }
}

type SharedWorkerHostState = Arc<Mutex<Option<Arc<WorkerHostRuntimeState>>>>;
type ExecutionCodecCapabilities = (String, Option<String>, String);

fn shared_worker_host_state() -> SharedWorkerHostState {
    Arc::new(Mutex::new(None))
}

fn openai_execution_codec_context() -> LlmExecutionContext {
    let codec = Arc::new(OpenAIChatCodec);
    LlmExecutionContext::new(
        LlmSanitizeRequestContext::for_request_codec(Some(codec.clone())),
        Some(LlmSanitizeResponseContext::for_response_codec(Some(codec))),
    )
}

fn openai_stream_execution_codec_context() -> LlmExecutionContext {
    LlmExecutionContext::new(
        LlmSanitizeRequestContext::for_request_codec(Some(Arc::new(OpenAIChatCodec))),
        None,
    )
}

fn execution_codec_capabilities(request: PreparedInvocation) -> ExecutionCodecCapabilities {
    let surface = RegistrationSurface::try_from(request.surface).expect("registration surface");
    let invocation_id = request.invocation_id;
    let Some(invoke_request_payload::Payload::Llm(invocation)) = request.payload else {
        panic!("LLM execution must receive an LLM invocation");
    };
    assert!(invocation.sanitize_context.is_none());
    let context = invocation
        .execution_codec_context
        .expect("execution must receive codec context");
    let request_context = context.request.expect("request codec context");
    let request_identity = request_context.codec.expect("request codec identity");
    assert_eq!(test_codec_kind(&request_identity), "builtin");
    assert_eq!(
        test_codec_id(&request_identity).as_deref(),
        Some("openai_chat")
    );
    let response_capability_id = match surface {
        RegistrationSurface::LlmExecutionIntercept => {
            let response_context = context.response.expect("unary response codec context");
            let response_identity = response_context.codec.expect("response codec identity");
            assert_eq!(test_codec_kind(&response_identity), "builtin");
            assert_eq!(
                test_codec_id(&response_identity).as_deref(),
                Some("openai_chat")
            );
            response_context.capability_id
        }
        RegistrationSurface::LlmStreamExecutionIntercept => {
            assert!(
                context.response.is_none(),
                "stream execution must not receive response codec context"
            );
            None
        }
        other => panic!("unexpected execution surface: {other:?}"),
    };
    (
        request_context
            .capability_id
            .expect("request capability must be present"),
        response_capability_id,
        invocation_id,
    )
}

fn assert_request_codec_expired(
    state: &WorkerHostRuntimeState,
    capability_id: &str,
    invocation_id: &str,
) {
    assert_eq!(
        state
            .request_codec(capability_id, invocation_id)
            .err()
            .expect("request codec capability must be expired")
            .code(),
        tonic::Code::NotFound
    );
}

fn assert_response_codec_expired(
    state: &WorkerHostRuntimeState,
    capability_id: &str,
    invocation_id: &str,
) {
    assert_eq!(
        state
            .response_codec(capability_id, invocation_id)
            .err()
            .expect("response codec capability must be expired")
            .code(),
        tonic::Code::NotFound
    );
}

async fn fake_callback_service(
    invoke: impl Fn(PreparedInvocation) -> InvokeResponse + Send + Sync + 'static,
) -> (WorkerPluginCallback, oneshot::Sender<()>) {
    let (client, shutdown_tx) = fake_worker_client(invoke).await;
    callback_for_client(client, shutdown_tx)
}

async fn fake_callback_service_with_stream(
    invoke: impl Fn(PreparedInvocation) -> InvokeResponse + Send + Sync + 'static,
    invoke_stream: impl Fn(PreparedInvocation) -> FakeInvokeStream + Send + Sync + 'static,
) -> (WorkerPluginCallback, oneshot::Sender<()>) {
    let (client, shutdown_tx) = fake_worker_client_with_stream(invoke, invoke_stream).await;
    callback_for_client(client, shutdown_tx)
}

async fn fake_callback_service_with_handlers(
    invoke: impl Fn(PreparedInvocation) -> FakeInvokeFuture + Send + Sync + 'static,
    invoke_stream: impl Fn(PreparedInvocation) -> FakeInvokeStream + Send + Sync + 'static,
) -> (
    WorkerPluginCallback,
    oneshot::Sender<()>,
    mpsc::UnboundedReceiver<CancelInvocationRequest>,
) {
    let (client, shutdown_tx, cancel_rx, _register_calls) =
        fake_worker_client_with_handlers(invoke, invoke_stream).await;
    let (callback, shutdown_tx) = callback_for_client(client, shutdown_tx);
    (callback, shutdown_tx, cancel_rx)
}

/// Builds a callback adapter with default deadlines for a test worker client.
fn callback_for_client(
    client: PluginWorkerClient<Channel>,
    shutdown_tx: oneshot::Sender<()>,
) -> (WorkerPluginCallback, oneshot::Sender<()>) {
    let state = Arc::new(WorkerHostRuntimeState::new(
        ACTIVATION_ID.into(),
        AUTH_TOKEN.into(),
    ));
    (
        WorkerPluginCallback {
            callback_timeouts: Default::default(),
            activation_id: ACTIVATION_ID.into(),
            plugin_kind: "fixture_worker".into(),
            runtime: tokio::runtime::Handle::current(),
            client,
            host_state: state,
        },
        shutdown_tx,
    )
}

#[test]
fn worker_recovery_retries_unsafe_cleanup_before_restarting() {
    let (_stop, stopped) = watch::channel(false);
    let (_wake, wakeup) = std::sync::mpsc::channel();
    let mut attempts = 0;
    assert!(supervision::retry_cleanup(
        "fixture_worker",
        &stopped,
        &wakeup,
        || {
            attempts += 1;
            let mut outcome = DynamicPluginTeardownOutcome::success();
            if attempts == 1 {
                outcome.record_error("scope cleanup timed out", false);
            }
            outcome
        }
    ));
    assert_eq!(attempts, 2);
}

#[test]
fn snapshot_verification_controls_whether_spawn_is_called() {
    let verifier: crate::WorkerSnapshotVerifier =
        Arc::new(|| Err(PluginError::InvalidConfig("changed snapshot".into())));
    let mut launches = 0;
    let mut spawn = || {
        launches += 1;
        Ok(())
    };
    let error = spawn_after_snapshot_verification(Some(&verifier), None, &mut spawn).unwrap_err();
    assert!(error.to_string().contains("changed snapshot"));
    let verifier: crate::WorkerSnapshotVerifier = Arc::new(|| Ok(()));
    spawn_after_snapshot_verification(Some(&verifier), None, &mut spawn).unwrap();
    let (close, stopped) = watch::channel(false);
    let verifier: crate::WorkerSnapshotVerifier = Arc::new(move || {
        close.send_replace(true);
        Ok(())
    });
    let error =
        spawn_after_snapshot_verification(Some(&verifier), Some(&stopped), spawn).unwrap_err();
    assert!(error.to_string().contains("activation is closing"));
    assert_eq!(launches, 1);
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn superseded_worker_cannot_overwrite_a_gate_decision() {
    let (previous, _previous_server) = fake_worker_instance(Vec::new()).await;
    let (replacement, _replacement_server) = fake_worker_instance(Vec::new()).await;
    let dispatch = &previous.dispatch;
    let spec = WorkerGateSpec {
        name: "recovery_cache_gate".into(),
        kinds: BTreeSet::from([RuntimeRegistrationKind::Subscriber]),
        registration_name: "recovery_cache_target".into(),
        reason: String::new(),
        callback: true,
    };
    previous
        .host_state
        .register_owned_gate(spec.clone())
        .unwrap();
    dispatch.publish(&previous.initial).unwrap();
    let (_, old_gate) = dispatch.selected_gate(&spec).unwrap();
    *old_gate.last_decision.lock().unwrap() = Some("previous".into());

    replacement
        .host_state
        .restore_gates_from(&previous.host_state)
        .unwrap();
    let declarative = WorkerGateSpec {
        name: "recovery_declarative_gate".into(),
        reason: "published declarative policy".into(),
        callback: false,
        ..spec.clone()
    };
    previous
        .host_state
        .register_owned_gate(declarative.clone())
        .unwrap();
    assert!(
        previous
            .host_state
            .startup_gates
            .set(HashSet::from([declarative.clone()]))
            .is_ok()
    );
    dispatch.prepare_replacement_gates(&replacement.initial);
    let discovery = RegistrationPhase::enter(&replacement.host_state.registration_in_progress);
    let (declarative_owner, _) = replacement.host_state.with_registration_origin(|| {
        dispatch
            .selected_gate(&declarative)
            .expect("published declarative gate applies during Register")
    });
    assert!(Arc::ptr_eq(&declarative_owner, &previous.initial));
    replacement
        .host_state
        .register_owned_gate(declarative.clone())
        .unwrap();
    let (declarative_owner, _) = replacement.host_state.with_registration_origin(|| {
        dispatch
            .selected_gate(&declarative)
            .expect("an unvalidated replacement must not shadow a declarative gate")
    });
    assert!(Arc::ptr_eq(&declarative_owner, &previous.initial));
    let (_, staged_gate) = replacement
        .host_state
        .with_registration_origin(|| dispatch.selected_gate(&spec).unwrap());
    assert_eq!(
        staged_gate.last_decision.lock().unwrap().as_deref(),
        Some("previous")
    );
    *staged_gate.last_decision.lock().unwrap() = Some("replacement".into());
    drop(discovery);
    let (published, gate) = dispatch.selected_gate(&spec).unwrap();
    assert!(Arc::ptr_eq(&published, &previous.initial));
    assert_eq!(
        gate.last_decision.lock().unwrap().as_deref(),
        Some("previous")
    );

    dispatch.publish(&replacement.initial).unwrap();
    *old_gate.last_decision.lock().unwrap() = None;
    let (_, gate) = dispatch.selected_gate(&spec).unwrap();
    assert_eq!(
        gate.last_decision.lock().unwrap().as_deref(),
        Some("replacement")
    );
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn published_worker_is_degraded_until_it_resolves_an_inherited_gate() {
    use std::os::unix::process::CommandExt;

    let (previous, _previous_server) = fake_worker_instance(Vec::new()).await;
    let (replacement, _replacement_server) = fake_worker_instance(Vec::new()).await;
    let child = Command::new("sh")
        .args(["-c", "read -r line"])
        .stdin(Stdio::piped())
        .process_group(0)
        .spawn()
        .unwrap();
    *replacement.process.lock().unwrap() = Some(child);
    let spec = WorkerGateSpec {
        name: "fixture_inherited_gate_readiness".into(),
        kinds: BTreeSet::from([RuntimeRegistrationKind::Subscriber]),
        registration_name: "fixture_inherited_gate_target".into(),
        reason: String::new(),
        callback: true,
    };
    previous
        .host_state
        .register_owned_gate(spec.clone())
        .unwrap();
    replacement
        .host_state
        .restore_gates_from(&previous.host_state)
        .unwrap();
    let dispatch = &previous.dispatch;
    dispatch.publish(&previous.initial).unwrap();
    dispatch
        .publish_replacement(&previous.initial, &replacement.initial)
        .unwrap();
    assert!(
        dispatch
            .current()
            .is_some_and(|worker| Arc::ptr_eq(&worker, &replacement.initial))
    );
    assert!(!dispatch.is_ready());
    assert!(dispatch.callback().is_err());
    replacement.host_state.register_owned_gate(spec).unwrap();
    assert!(dispatch.is_ready());
    assert!(dispatch.callback().is_ok());
}

#[tokio::test]
async fn owned_scope_cleanup_can_retry_after_a_blocking_scope_closes() {
    for bound in [false, true] {
        let state = Arc::new(WorkerHostRuntimeState::new(
            ACTIVATION_ID.into(),
            AUTH_TOKEN.into(),
        ));
        let scope_stack_id = if bound {
            state
                .insert_invocation_scope_stack(create_scope_stack(), None)
                .unwrap()
        } else {
            String::new()
        };
        let stack = create_scope_stack();
        let (owned, blocking) = with_scope_stack(stack.clone(), || {
            let push = |name| {
                push_scope(
                    PushScopeParams::builder()
                        .name(name)
                        .scope_type(ScopeType::Function)
                        .build(),
                )
                .unwrap()
            };
            (push("worker-owned"), push("blocking"))
        });
        state.scope_handles.lock().unwrap().insert(
            format!("scope-{}", owned.uuid),
            StoredScopeHandle {
                handle: owned.clone(),
                scope_stack_id,
                context: StoredInvocationContext {
                    scope_stack: stack.clone(),
                    publication_buffer: None,
                    continuation_context: None,
                },
                pop_active: Arc::new(AtomicBool::new(false)),
            },
        );
        state.close_scope_admission().unwrap();
        assert!(state.drain_owned_scopes().await.is_err());
        assert_eq!(state.scope_handles.lock().unwrap().len(), 1);
        with_scope_stack(stack.clone(), || {
            pop_scope(
                PopScopeParams::builder()
                    .handle_uuid(&blocking.uuid)
                    .build(),
            )
            .unwrap();
        });
        state.drain_owned_scopes().await.unwrap();
        assert!(state.scope_handles.lock().unwrap().is_empty());
        assert!(stack.read().unwrap().find(&owned.uuid).is_none());
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn mismatched_worker_plan_never_becomes_the_dispatch_target() {
    let (previous, _previous_server) = fake_worker_instance(vec![registration(
        RegistrationSurface::ToolConditionalExecutionGuardrail,
        "original-policy",
    )])
    .await;
    let (candidate, _candidate_server) = fake_worker_instance(vec![registration(
        RegistrationSurface::ToolConditionalExecutionGuardrail,
        "different-policy",
    )])
    .await;
    let dispatch = &previous.dispatch;
    dispatch.publish(&previous.initial).unwrap();

    let error = dispatch
        .publish_replacement(&previous.initial, &candidate.initial)
        .unwrap_err();
    assert!(
        error.to_string().contains("different registrations"),
        "{error}"
    );
    assert!(Arc::ptr_eq(&dispatch.current().unwrap(), &previous.initial));
}

/// Builds a worker instance with the registrations needed by a test.
async fn fake_worker_instance(
    registrations: Vec<Registration>,
) -> (WorkerPluginInstance, oneshot::Sender<()>) {
    enable_operational_logs();
    let (client, shutdown_tx) = fake_worker_client(|_| InvokeResponse {
        result: Some(InvokeResult::Completed(())),
    })
    .await;
    let activation_dir = std::env::temp_dir().join(format!("nmrw-unit-{}", Uuid::now_v7()));
    std::fs::create_dir_all(&activation_dir).expect("unit activation dir should be created");
    (
        WorkerPluginInstance {
            source: None,
            component_workers: Mutex::new(Vec::new()),
            dispatch: Arc::new(WorkerDispatch::default()),
            supervisor: Mutex::new(None),
            closing: AtomicBool::new(false),
            initial: Arc::new(WorkerProcess {
                callback_timeouts: Default::default(),
                plugin_kind: "fixture_worker".into(),
                allows_multiple_components: false,
                config: serde_json::Map::new(),
                validation_diagnostics: Vec::new(),
                relay_compat: ">=1.1.0,<2.0".into(),
                registrations: tokio::sync::OnceCell::new_with(Some(registrations)),
                runtime: OwnedWorkerRuntime::new(
                    RuntimeBuilder::new_multi_thread()
                        .enable_all()
                        .build()
                        .expect("worker runtime should build"),
                ),
                client,
                host_state: Arc::new(WorkerHostRuntimeState::new(
                    ACTIVATION_ID.into(),
                    AUTH_TOKEN.into(),
                )),
                shutdown: Mutex::new(None),
                process: Mutex::new(None),
                activation_dir,
                teardown_started: AtomicBool::new(false),
            }),
        },
        shutdown_tx,
    )
}

async fn fake_worker_client(
    invoke: impl Fn(PreparedInvocation) -> InvokeResponse + Send + Sync + 'static,
) -> (PluginWorkerClient<Channel>, oneshot::Sender<()>) {
    fake_worker_client_with_stream(invoke, |_| {
        Box::pin(tokio_stream::iter(vec![Err(Status::unavailable(
            "stream transport down",
        ))])) as FakeInvokeStream
    })
    .await
}

async fn fake_worker_client_with_stream(
    invoke: impl Fn(PreparedInvocation) -> InvokeResponse + Send + Sync + 'static,
    invoke_stream: impl Fn(PreparedInvocation) -> FakeInvokeStream + Send + Sync + 'static,
) -> (PluginWorkerClient<Channel>, oneshot::Sender<()>) {
    let invoke = Arc::new(invoke);
    let (client, shutdown_tx, _cancel_rx, _register_calls) = fake_worker_client_with_handlers(
        move |request| {
            let invoke = invoke.clone();
            Box::pin(async move { invoke(request) })
        },
        invoke_stream,
    )
    .await;
    (client, shutdown_tx)
}

async fn fake_worker_client_with_handlers(
    invoke: impl Fn(PreparedInvocation) -> FakeInvokeFuture + Send + Sync + 'static,
    invoke_stream: impl Fn(PreparedInvocation) -> FakeInvokeStream + Send + Sync + 'static,
) -> (
    PluginWorkerClient<Channel>,
    oneshot::Sender<()>,
    mpsc::UnboundedReceiver<CancelInvocationRequest>,
    Arc<AtomicUsize>,
) {
    let invoke_stream = Arc::new(invoke_stream);
    fake_worker_client_with_async_handlers(invoke, move |request| {
        let invoke_stream = Arc::clone(&invoke_stream);
        Box::pin(async move { Ok(invoke_stream(request)) })
    })
    .await
}

async fn fake_worker_client_with_async_handlers(
    invoke: impl Fn(PreparedInvocation) -> FakeInvokeFuture + Send + Sync + 'static,
    invoke_stream: impl Fn(PreparedInvocation) -> FakeInvokeStreamFuture + Send + Sync + 'static,
) -> (
    PluginWorkerClient<Channel>,
    oneshot::Sender<()>,
    mpsc::UnboundedReceiver<CancelInvocationRequest>,
    Arc<AtomicUsize>,
) {
    fake_worker_client_with_cancel_error(invoke, invoke_stream, None).await
}

async fn fake_worker_client_with_cancel_error(
    invoke: impl Fn(PreparedInvocation) -> FakeInvokeFuture + Send + Sync + 'static,
    invoke_stream: impl Fn(PreparedInvocation) -> FakeInvokeStreamFuture + Send + Sync + 'static,
    cancel_error: Option<Status>,
) -> (
    PluginWorkerClient<Channel>,
    oneshot::Sender<()>,
    mpsc::UnboundedReceiver<CancelInvocationRequest>,
    Arc<AtomicUsize>,
) {
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", 0))
        .await
        .expect("fake worker listener should bind");
    let addr = listener
        .local_addr()
        .expect("fake worker listener address should be available");
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let (cancel_tx, cancel_rx) = mpsc::unbounded_channel();
    let register_calls = Arc::new(AtomicUsize::new(0));
    tokio::spawn(
        Server::builder()
            .add_service(PluginWorkerServer::new(FakePluginWorker {
                invoke: Arc::new(invoke),
                invoke_stream: Arc::new(invoke_stream),
                cancel_tx,
                cancel_error,
                register_calls: register_calls.clone(),
            }))
            .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async {
                let _ = shutdown_rx.await;
            }),
    );
    let client = PluginWorkerClient::connect(format!("http://{addr}"))
        .await
        .expect("fake worker client should connect");
    (client, shutdown_tx, cancel_rx, register_calls)
}

fn registration(surface: RegistrationSurface, local_name: &str) -> Registration {
    Registration {
        local_name: local_name.into(),
        surface: surface as i32,
        priority: 0,
        break_chain: false,
    }
}

#[test]
fn worker_loader_empty_input_returns_an_empty_activation() {
    let activation = load_worker_plugins(Vec::<WorkerPluginLoadSpec>::new()).unwrap();
    assert!(activation.is_empty());
    activation.clear();
}

fn poison_mutex(f: impl FnOnce()) {
    let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
}

struct FakePluginWorker {
    invoke: Arc<dyn Fn(PreparedInvocation) -> FakeInvokeFuture + Send + Sync>,
    invoke_stream: Arc<dyn Fn(PreparedInvocation) -> FakeInvokeStreamFuture + Send + Sync>,
    cancel_tx: mpsc::UnboundedSender<CancelInvocationRequest>,
    cancel_error: Option<Status>,
    register_calls: Arc<AtomicUsize>,
}

type FakeInvokeFuture = Pin<Box<dyn Future<Output = InvokeResponse> + Send>>;
type FakeInvokeStream =
    Pin<Box<dyn tokio_stream::Stream<Item = std::result::Result<StreamChunk, Status>> + Send>>;
type FakeInvokeStreamFuture =
    Pin<Box<dyn Future<Output = std::result::Result<FakeInvokeStream, Status>> + Send>>;

struct WorkerStreamLifecycleFixture {
    callback: WorkerPluginCallback,
    stream: Option<LlmJsonStream>,
    yield_tx: Option<oneshot::Sender<()>>,
    cancel_rx: mpsc::UnboundedReceiver<CancelInvocationRequest>,
    worker_stream_dropped_rx: Option<oneshot::Receiver<()>>,
    request_id: String,
    invocation_id: String,
    _shutdown: oneshot::Sender<()>,
}

async fn pending_worker_stream_with_codec_context(name: &str) -> WorkerStreamLifecycleFixture {
    pending_worker_stream_with_first_chunk(
        name,
        Ok(StreamChunk {
            item: Some(StreamItem::Value(
                json_envelope(JSON_SCHEMA, &json!({ "after_receiver_drop": true }))
                    .expect("test stream chunk should encode"),
            )),
        }),
    )
    .await
}

async fn pending_worker_stream_with_first_chunk(
    name: &str,
    first_chunk: std::result::Result<StreamChunk, Status>,
) -> WorkerStreamLifecycleFixture {
    let (context_tx, context_rx) = oneshot::channel();
    let context_tx = Arc::new(Mutex::new(Some(context_tx)));
    let (yield_tx, yield_rx) = oneshot::channel();
    let yield_rx = Arc::new(Mutex::new(Some(yield_rx)));
    let (worker_stream_dropped_tx, worker_stream_dropped_rx) = oneshot::channel();
    let worker_stream_dropped_tx = Arc::new(Mutex::new(Some(worker_stream_dropped_tx)));
    let (callback, shutdown, cancel_rx) = fake_callback_service_with_handlers(
        |_| {
            Box::pin(async {
                InvokeResponse {
                    result: Some(InvokeResult::Completed(())),
                }
            })
        },
        {
            let context_tx = Arc::clone(&context_tx);
            let yield_rx = Arc::clone(&yield_rx);
            let worker_stream_dropped_tx = Arc::clone(&worker_stream_dropped_tx);
            move |request| {
                let (request_id, response_id, invocation_id) =
                    execution_codec_capabilities(request);
                assert!(
                    response_id.is_none(),
                    "stream must not expose a response decoder"
                );
                context_tx
                    .lock()
                    .unwrap()
                    .take()
                    .expect("stream context sent once")
                    .send((request_id, invocation_id))
                    .expect("stream context receiver remains open");
                Box::pin(SignalChunkThenPendingStream {
                    yield_rx: yield_rx
                        .lock()
                        .unwrap()
                        .take()
                        .expect("stream created once"),
                    dropped: worker_stream_dropped_tx.lock().unwrap().take(),
                    first_chunk: Some(first_chunk.clone()),
                }) as FakeInvokeStream
            }
        },
    )
    .await;
    let stream = callback
        .invoke_llm_stream_execution(
            name,
            "model",
            valid_llm_request(),
            openai_stream_execution_codec_context(),
            Arc::new(|_| Box::pin(async { Ok(LlmJsonStream::new(tokio_stream::empty())) })),
        )
        .await
        .expect("host stream should be returned");
    let (request_id, invocation_id) = context_rx.await.expect("worker must publish codec context");
    callback
        .host_state
        .request_codec(&request_id, &invocation_id)
        .expect("request capability remains active while the stream is open");
    WorkerStreamLifecycleFixture {
        callback,
        stream: Some(stream),
        yield_tx: Some(yield_tx),
        cancel_rx,
        worker_stream_dropped_rx: Some(worker_stream_dropped_rx),
        request_id,
        invocation_id,
        _shutdown: shutdown,
    }
}

async fn assert_worker_stream_cancelled_and_cleaned(fixture: &mut WorkerStreamLifecycleFixture) {
    let cancellation =
        tokio::time::timeout(std::time::Duration::from_secs(1), fixture.cancel_rx.recv())
            .await
            .expect("host must cancel the stopped worker stream")
            .expect("cancellation channel remains open");
    assert_eq!(cancellation.invocation_id, fixture.invocation_id);
    assert!(cancellation.reason.contains("stopped consuming"));
    assert_worker_stream_dropped_and_cleaned(fixture).await;
}

async fn assert_worker_stream_dropped_and_cleaned(fixture: &mut WorkerStreamLifecycleFixture) {
    tokio::time::timeout(
        std::time::Duration::from_secs(1),
        fixture
            .worker_stream_dropped_rx
            .take()
            .expect("worker stream drop observed once"),
    )
    .await
    .expect("worker stream must be dropped")
    .expect("worker stream drop signal must be delivered");
    // Remote stream teardown can finish before the host task drops its codec guard.
    // Wait for local cleanup before checking all released host resources.
    tokio::time::timeout(std::time::Duration::from_secs(1), async {
        while fixture
            .callback
            .host_state
            .request_codec(&fixture.request_id, &fixture.invocation_id)
            .is_ok()
        {
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("host stream must release its request codec");
    assert_request_codec_expired(
        &fixture.callback.host_state,
        &fixture.request_id,
        &fixture.invocation_id,
    );
    assert!(
        fixture
            .callback
            .host_state
            .continuations
            .lock()
            .unwrap()
            .is_empty()
    );
    assert!(
        fixture
            .callback
            .host_state
            .scope_stacks
            .lock()
            .unwrap()
            .is_empty()
    );
}

struct SignalChunkThenPendingStream {
    yield_rx: oneshot::Receiver<()>,
    dropped: Option<oneshot::Sender<()>>,
    first_chunk: Option<std::result::Result<StreamChunk, Status>>,
}

impl tokio_stream::Stream for SignalChunkThenPendingStream {
    type Item = std::result::Result<StreamChunk, Status>;

    fn poll_next(
        mut self: Pin<&mut Self>,
        cx: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        if self.first_chunk.is_none() {
            return std::task::Poll::Pending;
        }
        match Pin::new(&mut self.yield_rx).poll(cx) {
            std::task::Poll::Ready(_) => {
                std::task::Poll::Ready(Some(self.first_chunk.take().expect("first chunk")))
            }
            std::task::Poll::Pending => std::task::Poll::Pending,
        }
    }
}

impl Drop for SignalChunkThenPendingStream {
    fn drop(&mut self) {
        if let Some(dropped) = self.dropped.take() {
            let _ = dropped.send(());
        }
    }
}

#[tonic::async_trait]
impl PluginWorker for FakePluginWorker {
    async fn handshake(
        &self,
        _request: Request<HandshakeRequest>,
    ) -> std::result::Result<tonic::Response<HandshakeResponse>, tonic::Status> {
        Ok(tonic::Response::new(HandshakeResponse {
            allows_multiple_components: false,
            supported_surfaces: Vec::new(),
            identity: Some(pb::WorkerIdentity {
                plugin_id: "fixture_worker".into(),
                plugin_kind: "fixture_worker".into(),
                sdk_name: "unit".into(),
                sdk_version: "0".into(),
                runtime_name: "unit".into(),
                runtime_version: "0".into(),
                protocol: Some(pb::ProtocolIdentity {
                    name: WORKER_PROTOCOL.into(),
                    version: "1.0.0".into(),
                }),
            }),
        }))
    }

    async fn health(
        &self,
        _request: Request<HealthRequest>,
    ) -> std::result::Result<tonic::Response<HealthResponse>, tonic::Status> {
        Ok(tonic::Response::new(HealthResponse {
            message: String::new(),
            identity: Some(pb::WorkerIdentity {
                plugin_id: "fixture_worker".into(),
                sdk_name: "unit".into(),
                sdk_version: "0".into(),
                runtime_name: "unit".into(),
                runtime_version: "0".into(),
                protocol: Some(pb::ProtocolIdentity {
                    name: WORKER_PROTOCOL.into(),
                    version: "1.0.0".into(),
                }),
                plugin_kind: "test".into(),
            }),
            status: if true {
                pb::WorkerHealthStatus::Ready as i32
            } else {
                pb::WorkerHealthStatus::Unhealthy as i32
            },
        }))
    }

    async fn validate(
        &self,
        _request: Request<ValidateRequest>,
    ) -> std::result::Result<tonic::Response<ValidateResponse>, tonic::Status> {
        Ok(tonic::Response::new(ValidateResponse {
            result: Some(pb::validate_response::Result::Diagnostics(
                pb::ConfigDiagnostics { entries: vec![] },
            )),
        }))
    }

    async fn register(
        &self,
        _request: Request<RegisterRequest>,
    ) -> std::result::Result<tonic::Response<RegisterResponse>, tonic::Status> {
        self.register_calls.fetch_add(1, Ordering::Relaxed);
        Ok(tonic::Response::new(RegisterResponse {
            result: Some(pb::register_response::Result::Plan(pb::RegistrationPlan {
                registrations: Vec::new(),
                conditional_middleware_guardrails: Vec::new(),
            })),
        }))
    }

    async fn invoke(
        &self,
        request: Request<pb::InvokeRequest>,
    ) -> std::result::Result<tonic::Response<InvokeResponse>, tonic::Status> {
        Ok(tonic::Response::new(
            (self.invoke)(received_invocation(request.into_inner())).await,
        ))
    }

    type InvokeStreamStream =
        Pin<Box<dyn tokio_stream::Stream<Item = std::result::Result<StreamChunk, Status>> + Send>>;

    async fn invoke_stream(
        &self,
        request: Request<pb::InvokeStreamRequest>,
    ) -> std::result::Result<tonic::Response<Self::InvokeStreamStream>, tonic::Status> {
        (self.invoke_stream)(received_stream_invocation(request.into_inner()))
            .await
            .map(tonic::Response::new)
    }

    async fn cancel_invocation(
        &self,
        request: Request<CancelInvocationRequest>,
    ) -> std::result::Result<tonic::Response<pb::CancelInvocationResponse>, tonic::Status> {
        let _ = self.cancel_tx.send(request.into_inner());
        if let Some(error) = &self.cancel_error {
            return Err(error.clone());
        }
        Ok(tonic::Response::new(pb::CancelInvocationResponse {
            accepted: true,
            message: "cancelled".into(),
        }))
    }

    async fn shutdown(
        &self,
        _request: Request<ShutdownRequest>,
    ) -> std::result::Result<tonic::Response<pb::ShutdownResponse>, tonic::Status> {
        Ok(tonic::Response::new(pb::ShutdownResponse {}))
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn worker_shutdown_reports_closed_host_channel_and_failed_directory_cleanup_once() {
    let (instance, _worker_shutdown) = fake_worker_instance(Vec::new()).await;
    let (host_shutdown, receiver) = oneshot::channel();
    drop(receiver);
    *instance.shutdown.lock().unwrap() = Some(host_shutdown);
    std::fs::remove_dir_all(&instance.activation_dir).unwrap();
    std::fs::write(&instance.activation_dir, b"occupied").unwrap();

    let outcome = instance.shutdown_checked();
    assert!(outcome.safe_to_unload);
    assert_eq!(outcome.errors.len(), 2, "{:?}", outcome.errors);
    assert!(
        outcome
            .errors
            .iter()
            .any(|error| error.contains("shutdown channel was closed"))
    );
    assert!(
        outcome
            .errors
            .iter()
            .any(|error| error.contains("activation directory cleanup failed"))
    );
    assert!(
        instance.shutdown_checked().errors.is_empty(),
        "shutdown must remain idempotent after safe cleanup failures"
    );
    std::fs::remove_file(&instance.activation_dir).unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn worker_shutdown_reports_rpc_failure_and_reaps_an_exited_process() {
    let (mut instance, _worker_shutdown) = fake_worker_instance(Vec::new()).await;
    let diagnostics = enable_test_diagnostics(&mut instance.host_state);
    let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    drop(listener);
    instance.client = PluginWorkerClient::new(
        tonic::transport::Endpoint::from_shared(format!("http://{address}"))
            .unwrap()
            .connect_lazy(),
    );
    let mut child = std::process::Command::new(std::env::current_exe().unwrap())
        .arg("--help")
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .unwrap();
    child.wait().unwrap();
    *instance.process.lock().unwrap() = Some(child);
    let directory = instance.activation_dir.clone();

    let outcome = instance.shutdown_checked();
    assert!(outcome.safe_to_unload);
    assert_eq!(outcome.errors.len(), 1, "{:?}", outcome.errors);
    assert!(outcome.errors[0].contains("shutdown RPC failed"));
    assert!(instance.process.lock().unwrap().is_none());
    assert!(
        !directory.exists(),
        "a disconnected worker must still release its activation directory"
    );
    let view = diagnostics
        .snapshot(&nemo_relay_diagnostics::DiagnosticQuery::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    assert_eq!(view.lifetime.totals.failures_total.value.get(), 1);
    assert_eq!(
        view.events
            .iter()
            .filter(|event| event.code() == "plugin.worker.shutdown_failed")
            .count(),
        1
    );
    assert_eq!(
        view.events
            .iter()
            .filter(|event| event.code() == "plugin.worker.process_cleaned")
            .count(),
        1
    );
    let recorded = view.lifetime.totals.recorded_events_total.value.get();
    assert!(instance.shutdown_checked().errors.is_empty());
    assert_eq!(
        diagnostics
            .snapshot(&nemo_relay_diagnostics::DiagnosticQuery::default())
            .unwrap()
            .to_snapshot()
            .unwrap()
            .lifetime
            .totals
            .recorded_events_total
            .value
            .get(),
        recorded
    );
}

#[test]
fn worker_http_error_prefix_preserves_status_through_continuations() {
    for status in 400..=599 {
        let original = FlowError::Upstream(nemo_relay_types::error::UpstreamFailure {
            status: Some(status),
            body: "provider failure".into(),
            headers: Default::default(),
            class: nemo_relay_types::error::UpstreamFailureClass::RetryableStatus,
        });
        let wire_error = flow_error_to_worker(original);
        assert!(!wire_error.retryable);
        let FlowError::Upstream(failure) = worker_error_to_flow(wire_error) else {
            panic!("status was lost");
        };
        assert_eq!(failure.status, Some(status));
        assert_eq!(failure.body, "provider failure");
        assert!(!failure.is_retryable());
    }
    for message in ["plain failure", "HTTP 200: success", "http 403: denied"] {
        assert!(matches!(
            worker_error_to_flow(WorkerError {
                code: "worker.error".into(),
                message: message.into(),
                retryable: true,
                downstream_continuation_id: None,
                http_status: None
            }),
            FlowError::Internal(_)
        ));
    }
    assert!(matches!(
        worker_error_to_flow(WorkerError {
            code: "worker.cancelled".into(),
            message: "HTTP 403: denied".into(),
            retryable: false,
            downstream_continuation_id: None,
            http_status: None
        }),
        FlowError::Internal(_)
    ));
}

#[test]
fn worker_http_errors_include_the_verified_reporting_plugin() {
    for (message, http_status) in [("HTTP 403: denied", None), ("denied", Some(403))] {
        let mut error = WorkerError {
            code: "worker.error".into(),
            message: message.into(),
            retryable: false,
            downstream_continuation_id: None,
            http_status,
        };
        report_worker_error(&mut error, "verified.worker", true);
        let FlowError::Upstream(failure) = worker_error_to_flow(error) else {
            panic!("expected upstream failure");
        };
        assert_eq!(failure.status, Some(403));
        assert_eq!(failure.body, "Reported by plugin 'verified.worker': denied");
    }
    let mut cancelled = WorkerError {
        code: "worker.cancelled".into(),
        message: "HTTP 403: denied".into(),
        retryable: false,
        downstream_continuation_id: None,
        http_status: None,
    };
    report_worker_error(&mut cancelled, "verified.worker", false);
    assert!(matches!(
        worker_error_to_flow(cancelled),
        FlowError::Internal(message) if message == "worker invocation cancelled: HTTP 403: denied"
    ));
}

fn snapshot_request(
    scope: Option<ScopeContext>,
) -> Request<nemo_relay_worker_proto::nvidia_worker_v1::GetCurrentScopeStackSnapshotRequest> {
    Request::new(
        nemo_relay_worker_proto::nvidia_worker_v1::GetCurrentScopeStackSnapshotRequest {
            scope,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        },
    )
}

fn snapshot_context(scope_stack_id: &str) -> ScopeContext {
    ScopeContext {
        scope_stack_id: scope_stack_id.into(),
        parent_scope_id: String::new(),
    }
}

#[tokio::test]
async fn scope_stack_snapshot_requires_explicit_context_and_authenticated_ownership() {
    let service = WorkerHostRuntimeService {
        state: Arc::new(WorkerHostRuntimeState::new(
            ACTIVATION_ID.into(),
            AUTH_TOKEN.into(),
        )),
    };
    nemo_relay_runtime::api::runtime::TASK_SCOPE_STACK
        .scope(
            nemo_relay_runtime::api::runtime::create_scope_stack(),
            async {
                let response = service
                    .get_current_scope_stack_snapshot(snapshot_request(None))
                    .await
                    .unwrap()
                    .into_inner();
                assert!(response.snapshot().is_none());

                for identifier in ["", "   ", "expired-or-foreign"] {
                    let error = service
                        .get_current_scope_stack_snapshot(snapshot_request(Some(snapshot_context(
                            identifier,
                        ))))
                        .await
                        .unwrap_err();
                    assert_eq!(
                        error.code(),
                        if identifier.trim().is_empty() {
                            tonic::Code::InvalidArgument
                        } else {
                            tonic::Code::NotFound
                        }
                    );
                }
                for (activation_id, auth_token) in [
                    ("foreign-activation", AUTH_TOKEN),
                    (ACTIVATION_ID, "foreign-token"),
                ] {
                    let mut request = snapshot_request(None).into_inner();
                    request.credentials.as_mut().unwrap().activation_id = activation_id.into();
                    request.credentials.as_mut().unwrap().auth_token = auth_token.into();
                    assert_eq!(
                        service
                            .get_current_scope_stack_snapshot(Request::new(request))
                            .await
                            .unwrap_err()
                            .code(),
                        tonic::Code::Unauthenticated
                    );
                }
            },
        )
        .await;
    let foreign_state = WorkerHostRuntimeState::new("foreign-activation".into(), AUTH_TOKEN.into());
    let foreign_identifier = foreign_state
        .insert_invocation_scope_stack(nemo_relay_runtime::api::runtime::create_scope_stack(), None)
        .unwrap();
    assert_eq!(
        service
            .get_current_scope_stack_snapshot(snapshot_request(Some(snapshot_context(
                &foreign_identifier
            ))))
            .await
            .unwrap_err()
            .code(),
        tonic::Code::NotFound
    );
    foreign_state.cleanup_invocation_scope_stack(&foreign_identifier);
}

#[tokio::test]
async fn scope_stack_snapshot_preserves_real_ids_and_rejects_foreign_parent() {
    let state = Arc::new(WorkerHostRuntimeState::new(
        ACTIVATION_ID.into(),
        AUTH_TOKEN.into(),
    ));
    let service = WorkerHostRuntimeService {
        state: state.clone(),
    };
    let source_stack = nemo_relay_runtime::api::runtime::create_scope_stack();
    let agent = nemo_relay_runtime::api::runtime::with_scope_stack(source_stack.clone(), || {
        push_scope(
            PushScopeParams::builder()
                .name("snapshot-agent")
                .scope_type(ScopeType::Agent)
                .build(),
        )
    })
    .unwrap();
    let expected = nemo_relay_runtime::api::runtime::scope_stack_snapshot(&source_stack).unwrap();
    let scope_stack_id = state
        .insert_invocation_scope_stack(source_stack, None)
        .unwrap();
    let context = snapshot_context(&scope_stack_id);
    let first = service
        .get_current_scope_stack_snapshot(snapshot_request(Some(context.clone())))
        .await
        .unwrap()
        .into_inner()
        .snapshot()
        .unwrap();
    assert_eq!(first.scopes.len(), expected.scopes.len());
    for (actual, expected) in first.scopes.iter().zip(&expected.scopes) {
        assert_eq!(actual.scope_id, expected.scope_id.to_string());
        assert_eq!(
            actual.scope_type,
            snapshot_scope_type_to_proto(expected.scope_type)
        );
    }
    assert_eq!(
        first.scopes.last().unwrap().scope_id,
        agent.uuid.to_string()
    );
    let second_identifier = state
        .insert_invocation_scope_stack(nemo_relay_runtime::api::runtime::create_scope_stack(), None)
        .unwrap();
    let pushed = service
        .push_scope(Request::new(PushScopeRequest {
            scope: Some(snapshot_context(&second_identifier)),
            name: "foreign-parent".into(),
            scope_type: ProtoScopeType::Function as i32,
            data: None,
            metadata: None,
            input: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
            time: None.map(|micros: i64| prost_types::Timestamp {
                seconds: micros.div_euclid(1_000_000),
                nanos: (micros.rem_euclid(1_000_000) * 1000) as i32,
            }),
        }))
        .await
        .unwrap()
        .into_inner();

    let mut foreign_parent = context.clone();
    foreign_parent.parent_scope_id = pushed.scope_handle_id.clone();
    assert_eq!(
        service
            .get_current_scope_stack_snapshot(snapshot_request(Some(foreign_parent)))
            .await
            .unwrap_err()
            .code(),
        tonic::Code::PermissionDenied
    );
    let owned_parent = ScopeContext {
        scope_stack_id: second_identifier.clone(),
        parent_scope_id: pushed.scope_handle_id,
    };
    let owned = service
        .get_current_scope_stack_snapshot(snapshot_request(Some(owned_parent)))
        .await
        .unwrap()
        .into_inner()
        .snapshot()
        .unwrap();
    assert_eq!(
        owned.scopes.last().unwrap().scope_type,
        ProtoScopeType::Function as i32
    );
    let repeated = service
        .get_current_scope_stack_snapshot(snapshot_request(Some(context)))
        .await
        .unwrap()
        .into_inner()
        .snapshot()
        .unwrap();
    assert_eq!(repeated, first);
    state.cleanup_invocation_scope_stack(&scope_stack_id);
    state.cleanup_invocation_scope_stack(&second_identifier);
}

#[tokio::test]
async fn scope_stack_snapshot_revokes_before_cancellation_rpc_and_expires_after_cleanup() {
    // The mock worker isolates the real host invocation guard and inspection service.
    let (callback, _shutdown, _cancellations) = fake_callback_service_with_handlers(
        |_| Box::pin(std::future::pending()),
        |_| Box::pin(tokio_stream::empty()),
    )
    .await;
    let request = callback
        .test_base_request(
            "snapshot-cancel",
            RegistrationSurface::ToolRequestIntercept,
            None,
            Some(invoke_request_payload_tool("tool", json!({}), None)),
        )
        .unwrap();
    let context = request.scope.clone().unwrap();
    let service = WorkerHostRuntimeService {
        state: callback.host_state.clone(),
    };
    let mut guard = WorkerInvocationGuard::new(&callback, &request);
    assert!(
        service
            .get_current_scope_stack_snapshot(snapshot_request(Some(context.clone())))
            .await
            .unwrap()
            .into_inner()
            .snapshot()
            .is_some()
    );
    assert!(guard.cancellation("snapshot cancellation test").is_some());
    assert_eq!(
        service
            .get_current_scope_stack_snapshot(snapshot_request(Some(context.clone())))
            .await
            .unwrap_err()
            .code(),
        tonic::Code::Cancelled
    );
    let _dropped = service
        .drop_scope_stack(Request::new(DropScopeStackRequest {
            scope_stack_id: context.scope_stack_id.clone(),
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .unwrap()
        .into_inner();

    guard.cleanup();
    assert_eq!(
        service
            .get_current_scope_stack_snapshot(snapshot_request(Some(context)))
            .await
            .unwrap_err()
            .code(),
        tonic::Code::NotFound
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn scope_stack_snapshot_cleanup_races_return_complete_values_or_explicit_errors() {
    for _ in 0..32 {
        let state = Arc::new(WorkerHostRuntimeState::new(
            ACTIVATION_ID.into(),
            AUTH_TOKEN.into(),
        ));
        let source_stack = nemo_relay_runtime::api::runtime::create_scope_stack();
        let scope_stack_id = state
            .insert_invocation_scope_stack(source_stack, None)
            .unwrap();
        let stack = state.stack(&scope_stack_id).unwrap().unwrap();
        nemo_relay_runtime::api::runtime::with_scope_stack(stack.clone(), || {
            push_scope(
                PushScopeParams::builder()
                    .name("snapshot-before-cleanup")
                    .scope_type(ScopeType::Function)
                    .build(),
            )
        })
        .unwrap();
        let expected = nemo_relay_runtime::api::runtime::scope_stack_snapshot(&stack).unwrap();
        let barrier = Arc::new(tokio::sync::Barrier::new(2));
        let read_state = state.clone();
        let read_identifier = scope_stack_id.clone();
        let read_barrier = barrier.clone();
        let read = tokio::spawn(async move {
            read_barrier.wait().await;
            WorkerHostRuntimeService { state: read_state }
                .get_current_scope_stack_snapshot(snapshot_request(Some(snapshot_context(
                    &read_identifier,
                ))))
                .await
        });
        barrier.wait().await;
        state.cleanup_invocation_scope_stack(&scope_stack_id);
        match read.await.unwrap() {
            Ok(response) => {
                let snapshot = response.into_inner().snapshot().unwrap();
                assert_eq!(snapshot.scopes.len(), expected.scopes.len());
                for (actual, expected) in snapshot.scopes.iter().zip(&expected.scopes) {
                    assert_eq!(actual.scope_id, expected.scope_id.to_string());
                }
            }
            Err(error) => assert_eq!(error.code(), tonic::Code::NotFound),
        }
    }
}

/// The host stops provider work even if the worker keeps its request open.
#[tokio::test]
async fn worker_invocation_cancellation_drops_in_flight_provider_calls() {
    for timed_out in [false, true] {
        for surface in ["tool", "llm", "stream_open"] {
            let (callback, _shutdown, _cancel_rx) = fake_callback_service_with_handlers(
                |_| Box::pin(std::future::pending()),
                |_| Box::pin(tokio_stream::empty()),
            )
            .await;
            /// Wait for cancellation and report when the provider future is dropped.
            async fn pending_provider<T>(
                started: Arc<tokio::sync::Notify>,
                dropped: mpsc::UnboundedSender<()>,
            ) -> FlowResult<T> {
                /// Report that the provider released its resources.
                struct ProviderDrop(mpsc::UnboundedSender<()>);
                impl Drop for ProviderDrop {
                    /// Notify the test that provider work has stopped.
                    fn drop(&mut self) {
                        let _ = self.0.send(());
                    }
                }
                let _dropped = ProviderDrop(dropped);
                started.notify_one();
                std::future::pending().await
            }
            let provider_started = Arc::new(tokio::sync::Notify::new());
            let started = provider_started.clone();
            let (dropped_tx, mut dropped_rx) = mpsc::unbounded_channel();
            let continuation = match surface {
                "tool" => Continuation::tool(Arc::new(move |_| {
                    Box::pin(pending_provider(started.clone(), dropped_tx.clone()))
                })),
                "llm" => Continuation::llm(Arc::new(move |_| {
                    Box::pin(pending_provider(started.clone(), dropped_tx.clone()))
                })),
                _ => Continuation::llm_stream(Arc::new(move |_| {
                    Box::pin(pending_provider(started.clone(), dropped_tx.clone()))
                })),
            };
            let id = callback
                .host_state
                .insert_continuation(continuation)
                .unwrap();
            let request = callback
                .test_base_request(
                    "pending",
                    RegistrationSurface::LlmExecutionIntercept,
                    Some(id.clone()),
                    None,
                )
                .unwrap();
            let service = WorkerHostRuntimeService {
                state: callback.host_state.clone(),
            };
            let provider_task = tokio::spawn(async move {
                match surface {
                    "tool" => service
                        .tool_next(Request::new(ToolNextRequest {
                            continuation_id: id,
                            scope: None,
                            value: Some(json_envelope(JSON_SCHEMA, &json!({})).unwrap()),
                            credentials: Some(pb::Credentials {
                                activation_id: ACTIVATION_ID.into(),
                                auth_token: AUTH_TOKEN.into(),
                            }),
                        }))
                        .await
                        .map(|_| ()),
                    "llm" => service
                        .llm_next(Request::new(LlmNextRequest {
                            continuation_id: id,
                            scope: None,
                            request: Some(
                                json_envelope(LLM_REQUEST_SCHEMA, &valid_llm_request()).unwrap(),
                            ),
                            credentials: Some(pb::Credentials {
                                activation_id: ACTIVATION_ID.into(),
                                auth_token: AUTH_TOKEN.into(),
                            }),
                        }))
                        .await
                        .map(|_| ()),
                    _ => service
                        .llm_stream_next(Request::new(LlmStreamNextRequest {
                            continuation_id: id,
                            scope: None,
                            request: Some(
                                json_envelope(LLM_REQUEST_SCHEMA, &valid_llm_request()).unwrap(),
                            ),
                            credentials: Some(pb::Credentials {
                                activation_id: ACTIVATION_ID.into(),
                                auth_token: AUTH_TOKEN.into(),
                            }),
                        }))
                        .await
                        .map(|_| ()),
                }
            });
            tokio::time::timeout(Duration::from_secs(2), provider_started.notified())
                .await
                .unwrap();
            if timed_out {
                let error = callback
                    .invoke_async_with_timeout(request, Some(Duration::from_millis(10)))
                    .await
                    .unwrap_err();
                assert!(error.to_string().contains("timed out"));
            } else {
                let mut invocation = Box::pin(callback.invoke_async_with_timeout(request, None));
                assert!(futures_util::poll!(&mut invocation).is_pending());
                drop(invocation);
            }
            tokio::time::timeout(Duration::from_secs(2), dropped_rx.recv())
                .await
                .unwrap()
                .unwrap();
            let error = tokio::time::timeout(Duration::from_secs(2), provider_task)
                .await
                .unwrap()
                .unwrap()
                .unwrap_err();
            assert_eq!(error.code(), tonic::Code::Cancelled, "{surface}");
        }
    }
}

/// End provider streams even when their consumer remains open or stops reading.
#[tokio::test]
async fn worker_invocation_cleanup_drops_provider_stream_even_with_a_live_consumer() {
    for backpressure in [false, true] {
        let state = Arc::new(WorkerHostRuntimeState::new(
            ACTIVATION_ID.into(),
            AUTH_TOKEN.into(),
        ));
        let (dropped_tx, mut dropped_rx) = mpsc::unbounded_channel();
        let polled = Arc::new(tokio::sync::Notify::new());
        let signal = polled.clone();
        let id = state
            .insert_continuation(Continuation::llm_stream(Arc::new(move |_| {
                let dropped_tx = dropped_tx.clone();
                let signal = signal.clone();
                Box::pin(async move {
                    /// Report that the provider released its resources.
                    struct ProviderDrop(mpsc::UnboundedSender<()>);
                    impl Drop for ProviderDrop {
                        /// Notify the test that provider work has stopped.
                        fn drop(&mut self) {
                            let _ = self.0.send(());
                        }
                    }
                    let drop_signal = ProviderDrop(dropped_tx);
                    Ok(LlmJsonStream::new(futures_util::stream::poll_fn(
                        move |_| {
                            let _keep_alive = &drop_signal;
                            signal.notify_one();
                            if backpressure {
                                std::task::Poll::Ready(Some(Ok(json!("chunk"))))
                            } else {
                                std::task::Poll::Pending
                            }
                        },
                    )))
                })
            })))
            .unwrap();
        let service = WorkerHostRuntimeService {
            state: state.clone(),
        };
        let mut stream = service
            .llm_stream_next(Request::new(LlmStreamNextRequest {
                continuation_id: id.clone(),
                scope: None,
                request: Some(json_envelope(LLM_REQUEST_SCHEMA, &valid_llm_request()).unwrap()),
                credentials: Some(pb::Credentials {
                    activation_id: ACTIVATION_ID.into(),
                    auth_token: AUTH_TOKEN.into(),
                }),
            }))
            .await
            .unwrap()
            .into_inner();
        tokio::time::timeout(Duration::from_secs(2), polled.notified())
            .await
            .unwrap();
        // With a slow consumer, the forwarding task fills the queue before it yields.
        state.remove_continuation(&id);
        tokio::time::timeout(Duration::from_secs(2), dropped_rx.recv())
            .await
            .unwrap()
            .unwrap();
        while stream.next().await.is_some() {}
    }
}

/// Keep the default callback deadline and send cancellation when it expires.
#[tokio::test]
async fn short_callbacks_keep_their_rpc_deadline() {
    let started = Arc::new(tokio::sync::Notify::new());
    let (callback, _shutdown, mut cancel_rx) = fake_callback_service_with_handlers(
        {
            let started = Arc::clone(&started);
            move |_| {
                let started = Arc::clone(&started);
                Box::pin(async move {
                    started.notify_one();
                    std::future::pending::<InvokeResponse>().await
                })
            }
        },
        |_| Box::pin(tokio_stream::empty()),
    )
    .await;
    let request = callback
        .test_base_request(
            "short_callback",
            RegistrationSurface::ToolRequestIntercept,
            None,
            None,
        )
        .unwrap();
    let invocation_id = request.invocation_id.clone();
    let task = tokio::spawn(async move { callback.invoke_async(request).await });
    tokio::time::timeout(std::time::Duration::from_secs(5), started.notified())
        .await
        .unwrap();
    tokio::time::pause();
    tokio::time::advance(WORKER_RPC_TIMEOUT + std::time::Duration::from_secs(1)).await;
    tokio::task::yield_now().await;
    tokio::time::resume();
    assert!(
        task.await
            .unwrap()
            .unwrap_err()
            .to_string()
            .contains("worker invocation timed out")
    );
    let cancellation = tokio::time::timeout(std::time::Duration::from_secs(1), cancel_rx.recv())
        .await
        .unwrap()
        .unwrap();
    assert_eq!(cancellation.invocation_id, invocation_id);
}

fn enable_test_diagnostics(
    state: &mut Arc<WorkerHostRuntimeState>,
) -> nemo_relay_diagnostics::Diagnostics {
    use nemo_relay_diagnostics::{
        Diagnostics, DiagnosticsSettings, PluginExecution, SourceIdentity,
    };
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
    Arc::get_mut(state).unwrap().observer = super::super::diagnostics::PluginDiagnostics::new(
        &diagnostics,
        "fixture_worker",
        PluginExecution::WorkerProtocol,
        Uuid::now_v7(),
    );
    diagnostics
}

fn provenance_failure_total(diagnostics: &nemo_relay_diagnostics::Diagnostics) -> u64 {
    diagnostics
        .snapshot(&nemo_relay_diagnostics::DiagnosticQuery::default())
        .unwrap()
        .to_snapshot()
        .unwrap()
        .lifetime
        .totals
        .failures_total
        .value
        .get()
}

#[tokio::test]
async fn worker_callback_counts_follow_error_provenance() {
    let (mut callback, _shutdown) = fake_callback_service(|request| {
        let mut error = flow_error_to_worker(FlowError::Internal("provider failed".into()));
        match request.registration_name.as_str() {
            "forwarded" => error.downstream_continuation_id = Some(request.continuation_id),
            "foreign" => error.downstream_continuation_id = Some("next-other".into()),
            "cancelled" => error.code = "worker.cancelled".into(),
            _ => {}
        }
        let result = InvokeResult::Error(error);
        InvokeResponse {
            result: Some(result),
        }
    })
    .await;
    let diagnostics = enable_test_diagnostics(&mut callback.host_state);
    // Three forwarding boundaries add no plugin failure. A later, distinct local
    // error and foreign/absent invocation provenance remain countable.
    for (index, (name, continuation, expected)) in [
        ("forwarded", "next-1", 0),
        ("forwarded", "next-2", 0),
        ("forwarded", "next-3", 0),
        ("local", "next-4", 1),
        ("foreign", "next-5", 2),
        ("cancelled", "next-6", 2),
    ]
    .into_iter()
    .enumerate()
    {
        let mut request = callback
            .test_base_request(
                name,
                RegistrationSurface::LlmExecutionIntercept,
                Some(continuation.into()),
                None,
            )
            .unwrap();
        request.invocation_id = format!("invoke-{}", index % 2);
        let response = callback.invoke_async(request).await.unwrap();
        assert!(json_from_invoke_response(response).is_err());
        assert_eq!(provenance_failure_total(&diagnostics), expected, "{name}");
    }
}

#[tokio::test]
async fn worker_stream_counts_follow_error_provenance() {
    let (mut callback, _shutdown) = fake_callback_service_with_stream(
        |_| InvokeResponse::default(),
        |request| {
            let mut error =
                flow_error_to_worker(FlowError::Internal("provider stream failed".into()));
            if request.registration_name != "local" {
                error.downstream_continuation_id = Some(request.continuation_id.clone());
            }
            let item = if request.registration_name == "status" {
                Err(downstream_status(
                    Status::internal("provider stream failed"),
                    &request.continuation_id,
                ))
            } else {
                Ok(StreamChunk {
                    item: Some(StreamItem::Error(error)),
                })
            };
            Box::pin(tokio_stream::once(item))
        },
    )
    .await;
    let diagnostics = enable_test_diagnostics(&mut callback.host_state);
    for (name, expected) in [("forwarded", 0), ("status", 0), ("local", 1)] {
        let mut stream = callback
            .invoke_llm_stream_execution(
                name,
                "model",
                valid_llm_request(),
                LlmExecutionContext::default(),
                Arc::new(|_| Box::pin(async { Ok(LlmJsonStream::new(tokio_stream::empty())) })),
            )
            .await
            .unwrap();
        assert!(stream.next().await.unwrap().is_err());
        assert_eq!(provenance_failure_total(&diagnostics), expected, "{name}");
    }
}

#[tokio::test]
async fn worker_stream_opening_failures_preserve_provenance_and_release_invocation_state() {
    for origin in ["matching", "absent", "foreign"] {
        let (observed_tx, mut observed_rx) = mpsc::unbounded_channel();
        let (client, shutdown, mut cancel_rx, _) = fake_worker_client_with_async_handlers(
            |_| Box::pin(async { InvokeResponse::default() }),
            move |request| {
                let mut error = Status::unavailable("stream opening failed");
                match origin {
                    "matching" => error = downstream_status(error, &request.continuation_id),
                    "foreign" => error = downstream_status(error, "next-other"),
                    _ => {}
                }
                observed_tx.send(request).unwrap();
                Box::pin(async move { Err(error) })
            },
        )
        .await;
        let (mut callback, _shutdown) = callback_for_client(client, shutdown);
        let diagnostics = enable_test_diagnostics(&mut callback.host_state);
        let mut stream = callback
            .invoke_llm_stream_execution(
                "stream_open_failure",
                "model",
                valid_llm_request(),
                openai_stream_execution_codec_context(),
                Arc::new(|_| Box::pin(async { Ok(LlmJsonStream::new(tokio_stream::empty())) })),
            )
            .await
            .unwrap();
        let error = stream.next().await.unwrap().unwrap_err().to_string();
        assert!(error.contains("stream opening failed"), "{origin}: {error}");
        assert!(stream.next().await.is_none());
        stream.close().await.unwrap();
        let request = observed_rx.recv().await.unwrap();
        let cancellation = cancel_rx
            .try_recv()
            .expect("opening failure sends cancellation");
        assert_eq!(cancellation.invocation_id, request.invocation_id);
        assert!(
            cancel_rx.try_recv().is_err(),
            "cancellation must be sent once"
        );
        let (request_codec, _, invocation_id) = execution_codec_capabilities(request);
        assert_request_codec_expired(&callback.host_state, &request_codec, &invocation_id);
        assert!(callback.host_state.continuations.lock().unwrap().is_empty());
        assert!(callback.host_state.scope_stacks.lock().unwrap().is_empty());
        assert!(callback.host_state.codecs.lock().unwrap().is_empty());
        let snapshot = diagnostics
            .snapshot(&nemo_relay_diagnostics::DiagnosticQuery::default())
            .unwrap()
            .to_snapshot()
            .unwrap();
        let expected = u64::from(origin != "matching");
        assert_eq!(
            snapshot.lifetime.totals.failures_total.value.get(),
            expected,
            "{origin}"
        );
        assert_eq!(snapshot.events.len() as u64, expected, "{origin}");
        if let Some(event) = snapshot.events.first() {
            assert_eq!(event.code(), "plugin.worker.transport_failed");
            assert_eq!(event.classification.failure_class(), Some("unavailable"));
            assert_eq!(event.count.get(), 1);
            assert_eq!(event.context.phase.as_ref().unwrap().as_str(), "runtime");
            assert_eq!(
                event.context.execution.as_ref().unwrap().as_str(),
                "worker_protocol"
            );
        }
    }
}

#[tokio::test]
async fn host_continuation_errors_carry_provenance_only_after_downstream_execution() {
    let state = Arc::new(WorkerHostRuntimeState::new(
        ACTIVATION_ID.into(),
        AUTH_TOKEN.into(),
    ));
    let service = WorkerHostRuntimeService {
        state: state.clone(),
    };
    let llm_id = state
        .insert_continuation(Continuation::llm(Arc::new(|_| {
            Box::pin(async { Err(FlowError::Internal("provider failed".into())) })
        })))
        .unwrap();
    let request = LlmNextRequest {
        continuation_id: llm_id.clone(),
        request: Some(json_envelope(LLM_REQUEST_SCHEMA, &valid_llm_request()).unwrap()),
        scope: None,
        credentials: Some(pb::Credentials {
            activation_id: ACTIVATION_ID.into(),
            auth_token: AUTH_TOKEN.into(),
        }),
    };
    let (a, b) = tokio::join!(
        service.llm_next(Request::new(request.clone())),
        service.llm_next(Request::new(request.clone()))
    );
    for response in [a, b] {
        let error = response.unwrap().into_inner().error().unwrap();
        assert_eq!(
            error.downstream_continuation_id.as_deref(),
            Some(llm_id.as_str())
        );
        assert_eq!(error.code, "host.runtime_error");
        assert!(!is_worker_callback_failure(&error, &llm_id));
    }
    let invalid = service
        .llm_next(Request::new(LlmNextRequest {
            request: None,
            ..request
        }))
        .await
        .unwrap_err();
    assert!(!is_downstream_status(&invalid, &llm_id));
    let tool_id = state
        .insert_continuation(Continuation::tool(Arc::new(|_| {
            Box::pin(async { Err(FlowError::Internal("tool failed".into())) })
        })))
        .unwrap();
    let error = service
        .tool_next(Request::new(ToolNextRequest {
            continuation_id: tool_id.clone(),
            value: Some(json_envelope(JSON_SCHEMA, &json!({})).unwrap()),
            scope: None,
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
        }))
        .await
        .unwrap()
        .into_inner()
        .error()
        .unwrap();
    assert_eq!(
        error.downstream_continuation_id.as_deref(),
        Some(tool_id.as_str())
    );
    // Opening and polling a downstream stream preserve their existing wire/error shapes.
    for opening in [true, false] {
        let id = state
            .insert_continuation(Continuation::llm_stream(Arc::new(move |_| {
                Box::pin(async move {
                    if opening {
                        Err(FlowError::Internal("stream open failed".into()))
                    } else {
                        Ok(LlmJsonStream::new(tokio_stream::once(Err(
                            FlowError::Internal("stream item failed".into()),
                        ))))
                    }
                })
            })))
            .unwrap();
        let response = service
            .llm_stream_next(Request::new(LlmStreamNextRequest {
                continuation_id: id.clone(),
                request: Some(json_envelope(LLM_REQUEST_SCHEMA, &valid_llm_request()).unwrap()),
                scope: None,
                credentials: Some(pb::Credentials {
                    activation_id: ACTIVATION_ID.into(),
                    auth_token: AUTH_TOKEN.into(),
                }),
            }))
            .await;
        if opening {
            let error = response.err().unwrap();
            assert_eq!(error.code(), tonic::Code::Internal);
            assert!(is_downstream_status(&error, &id));
        } else {
            let chunk = response
                .unwrap()
                .into_inner()
                .next()
                .await
                .unwrap()
                .unwrap();
            let Some(pb::llm_stream_next_response::Item::Error(error)) = chunk.item else {
                panic!("expected stream error")
            };
            assert_eq!(
                error.downstream_continuation_id.as_deref(),
                Some(id.as_str())
            );
        }
    }
}

#[tokio::test]
async fn cancellation_rpc_failure_is_observed_without_preventing_cleanup() {
    for wait in [false, true] {
        // Return the failure from an established gRPC connection. Refusing a
        // connection to a closed port can take longer than this test on Windows.
        let (client, shutdown, mut cancel_rx, _) = fake_worker_client_with_cancel_error(
            |_| Box::pin(async { InvokeResponse::default() }),
            |_| Box::pin(async { Ok(Box::pin(tokio_stream::empty()) as FakeInvokeStream) }),
            Some(Status::unavailable("fixture cancellation failure")),
        )
        .await;
        let (mut callback, _shutdown) = callback_for_client(client, shutdown);
        let diagnostics = enable_test_diagnostics(&mut callback.host_state);
        let request = PreparedInvocation {
            activation_id: ACTIVATION_ID.into(),
            auth_token: AUTH_TOKEN.into(),
            invocation_id: Uuid::now_v7().to_string(),
            registration_name: "test".into(),
            surface: RegistrationSurface::LlmConditionalExecutionGuardrail as i32,
            continuation_id: String::new(),
            scope: None,
            payload: None,
        };
        let mut guard = WorkerInvocationGuard::new(&callback, &request);
        if wait {
            assert!(guard.cancel_and_wait("test cancellation").await.is_err());
        } else {
            guard.cancel("test cancellation");
        }
        guard.finish();
        assert!(guard.cleaned);
        tokio::time::timeout(std::time::Duration::from_secs(2), async {
            while provenance_failure_total(&diagnostics) == 0 {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        let view = diagnostics
            .snapshot(&nemo_relay_diagnostics::DiagnosticQuery::default())
            .unwrap()
            .to_snapshot()
            .unwrap();
        assert_eq!(view.events.len(), 1);
        assert_eq!(view.events[0].code(), "plugin.worker.cancellation_failed");
        assert_eq!(
            view.events[0].classification.failure_class(),
            Some("unavailable")
        );
        assert_eq!(
            view.events[0].context.phase.as_ref().unwrap().as_str(),
            "runtime"
        );
        assert_eq!(
            cancel_rx.try_recv().unwrap().invocation_id,
            request.invocation_id
        );
        assert!(cancel_rx.try_recv().is_err(), "cancellation is sent once");
        assert!(guard.cancellation("already finished").is_none());
    }
}

#[tokio::test]
async fn worker_stream_close_preserves_cleanup_failures_and_unread_stream_errors() {
    for unread_error in [false, true] {
        let (tx, rx) = mpsc::channel(16);
        let chunk_count = if unread_error { 15 } else { 16 };
        for index in 0..chunk_count {
            tx.try_send(Ok(json!({"chunk": index}))).unwrap();
        }
        if unread_error {
            tx.send(Err(FlowError::Internal("producer failed".into())))
                .await
                .unwrap();
        }
        let (completion_tx, completion_rx) = watch::channel(None);
        let mut stream = WorkerForwardedLlmStream {
            receiver: Some(tokio_stream::wrappers::ReceiverStream::new(rx)),
            completion: completion_rx,
            close_result: None,
        };
        completion_tx.send_replace(Some(Err("cleanup failed".into())));
        for _ in 0..2 {
            let close = Pin::new(&mut stream).close();
            assert!(
                tx.is_closed(),
                "close must stop new chunks before awaiting cleanup"
            );
            let error = close.await.unwrap_err();
            assert!(error.to_string().contains(if unread_error {
                "producer failed"
            } else {
                "cleanup failed"
            }));
        }
        assert!(tx.is_closed());
        assert!(stream.next().await.is_none());
    }
}

#[test]
fn worker_environment_forwarding_is_opt_in() {
    const CHILD: &str = "RELAY_FORWARD_ENV_TEST_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "plugin::dynamic::worker::tests::worker_environment_forwarding_is_opt_in",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .env("RELAY_FORWARD_EXACT", "exact value")
            .env("RELAY_FORWARD_PREFIX_ONE", "prefix value")
            .env("RELAY_FORWARD_PREFIX_", "")
            .env("PYTHONPATH", "/explicit/plugin/path")
            .env("RELAY_FORWARD_PREFIX", "not a prefix match")
            .env("RELAY_FORWARD_UNSELECTED", "not selected")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    let mut command = Command::new("unused");
    minimize_worker_environment(&mut command, &[]);
    assert!(
        !command
            .get_envs()
            .any(|(key, _)| key == "RELAY_FORWARD_EXACT")
    );
    for name in ["PATH", "TMPDIR", "TEMP", "SSL_CERT_FILE"] {
        if let Some(value) = std::env::var_os(name) {
            assert!(
                command
                    .get_envs()
                    .any(|(key, v)| key == name && v == Some(value.as_os_str()))
            );
        }
    }
    let patterns = [
        "RELAY_FORWARD_EXACT",
        "RELAY_FORWARD_PREFIX_*",
        "RELAY_FORWARD_MISSING",
        "PYTHONPATH",
    ]
    .map(String::from);
    minimize_worker_environment(&mut command, &patterns);
    let selected = command
        .get_envs()
        .filter_map(|(key, value)| value.map(|v| (key.to_owned(), v.to_owned())))
        .collect::<std::collections::BTreeMap<_, _>>();
    assert_eq!(
        selected
            .get(std::ffi::OsStr::new("RELAY_FORWARD_EXACT"))
            .unwrap(),
        "exact value"
    );
    assert_eq!(
        selected
            .get(std::ffi::OsStr::new("RELAY_FORWARD_PREFIX_ONE"))
            .unwrap(),
        "prefix value"
    );
    assert_eq!(
        selected
            .get(std::ffi::OsStr::new("RELAY_FORWARD_PREFIX_"))
            .unwrap(),
        ""
    );
    assert_eq!(
        selected.get(std::ffi::OsStr::new("PYTHONPATH")).unwrap(),
        "/explicit/plugin/path"
    );
    for name in [
        "RELAY_FORWARD_UNSELECTED",
        "RELAY_FORWARD_PREFIX",
        "RELAY_FORWARD_MISSING",
    ] {
        assert!(!selected.contains_key(std::ffi::OsStr::new(name)));
    }
    minimize_worker_environment(&mut command, &["relay_forward_exact".into()]);
    assert_eq!(
        command
            .get_envs()
            .any(|(key, value)| key == "RELAY_FORWARD_EXACT" && value.is_some()),
        cfg!(windows)
    );
}

fn test_guardrail(reason: String) -> pb::GuardrailDecision {
    pb::GuardrailDecision {
        decision: Some(match reason.is_empty() {
            true => pb::guardrail_decision::Decision::Allow(()),
            false => pb::guardrail_decision::Decision::BlockReason(reason),
        }),
    }
}
fn json_envelope<D: Clone + WireValue<W>, W>(
    _schema: &str,
    value: &D,
) -> std::result::Result<W, conversions::ConversionError> {
    conversions::encode(value.clone())
}
fn decode_json_envelope<D: WireValue<W>, W>(
    value: &W,
) -> std::result::Result<D, conversions::ConversionError>
where
    W: Clone,
{
    conversions::decode(value.clone())
}
fn decode_json_value(
    value: &pb::JsonValue,
) -> std::result::Result<Json, conversions::ConversionError> {
    conversions::decode(value.clone())
}

// Read the surface-specific request received by the synthetic peer as domain
// fixture data. No old service or old protobuf value participates in these RPCs.
fn received_invocation(v: pb::InvokeRequest) -> PreparedInvocation {
    use RegistrationSurface as S;
    use pb::invoke_request::Invocation as I;
    let mut continuation_id = String::new();
    let llm = |request, response, request_codec, response_codec, annotated_request, model_name| {
        transport::LlmInvocation {
            execution_context: None,
            model_name,
            request,
            response,
            annotated_request,
            sanitize_context: None,
            execution_codec_context: Some(Box::new(ProtoLlmExecutionCodecContext {
                request: request_codec,
                response: response_codec,
            })),
        }
    };
    let (surface, payload) = match v.invocation.unwrap() {
        I::TrafficCheck(value) => (
            S::TrafficCheck,
            invoke_request_payload::Payload::Traffic(value),
        ),
        I::Subscriber(v) => (
            S::Subscriber,
            invoke_request_payload::Payload::Event(Box::new(v)),
        ),
        I::EventMetadataInjector(v) => (
            S::EventMetadataInjector,
            invoke_request_payload::Payload::Event(Box::new(v)),
        ),
        I::MarkSanitizeGuardrail(v) => (
            S::MarkSanitizeGuardrail,
            invoke_request_payload::Payload::Event(Box::new(v)),
        ),
        I::ScopeSanitizeStartGuardrail(v) => (
            S::ScopeSanitizeStartGuardrail,
            invoke_request_payload::Payload::Event(Box::new(v)),
        ),
        I::ScopeSanitizeEndGuardrail(v) => (
            S::ScopeSanitizeEndGuardrail,
            invoke_request_payload::Payload::Event(Box::new(v)),
        ),
        I::ToolSanitizeRequestGuardrail(v) => (S::ToolSanitizeRequestGuardrail, received_tool(v)),
        I::ToolSanitizeResponseGuardrail(v) => (S::ToolSanitizeResponseGuardrail, received_tool(v)),
        I::ToolConditionalExecutionGuardrail(v) => {
            (S::ToolConditionalExecutionGuardrail, received_tool(v))
        }
        I::ToolRequestIntercept(v) => (S::ToolRequestIntercept, received_tool(v)),
        I::ToolExecutionIntercept(v) => {
            continuation_id = v.continuation_id;
            (
                S::ToolExecutionIntercept,
                invoke_request_payload::Payload::Tool(transport::ToolInvocation {
                    tool_name: v.tool_name,
                    value: v.args,
                    tool_call_id: v.tool_call_id,
                    execution_context: v.execution_context,
                }),
            )
        }
        I::LlmSanitizeRequestGuardrail(v) => (
            S::LlmSanitizeRequestGuardrail,
            invoke_request_payload::Payload::Llm(Box::new(transport::LlmInvocation {
                execution_context: None,
                model_name: String::new(),
                request: v.request,
                response: None,
                annotated_request: None,
                execution_codec_context: None,
                sanitize_context: v
                    .context
                    .map(llm_invocation::SanitizeContext::RequestSanitizeContext),
            })),
        ),
        I::LlmSanitizeResponseGuardrail(v) => (
            S::LlmSanitizeResponseGuardrail,
            invoke_request_payload::Payload::Llm(Box::new(transport::LlmInvocation {
                execution_context: None,
                model_name: String::new(),
                request: None,
                response: v.response,
                annotated_request: None,
                execution_codec_context: None,
                sanitize_context: v
                    .context
                    .map(llm_invocation::SanitizeContext::ResponseSanitizeContext),
            })),
        ),
        I::LlmConditionalExecutionGuardrail(v) => (
            S::LlmConditionalExecutionGuardrail,
            invoke_request_payload::Payload::Llm(Box::new(llm(
                v.request,
                None,
                None,
                None,
                None,
                String::new(),
            ))),
        ),
        I::LlmRequestIntercept(v) => (
            S::LlmRequestIntercept,
            invoke_request_payload::Payload::Llm(Box::new(llm(
                v.request,
                None,
                None,
                None,
                v.annotated_request.map(|v| *v),
                v.model_name,
            ))),
        ),
        I::LlmExecutionIntercept(v) => {
            continuation_id = v.continuation_id;
            (
                S::LlmExecutionIntercept,
                invoke_request_payload::Payload::Llm(Box::new({
                    let mut invocation = llm(
                        v.request,
                        None,
                        v.request_codec,
                        v.response_codec,
                        None,
                        v.model_name,
                    );
                    invocation.execution_context = v.execution_context;
                    invocation
                })),
            )
        }
        I::ConditionalMiddlewareGuardrail(v) => (
            S::ConditionalMiddlewareGuardrail,
            invoke_request_payload::Payload::ConditionalMiddleware(v),
        ),
    };
    let credentials = v.credentials.unwrap();
    PreparedInvocation {
        activation_id: credentials.activation_id,
        auth_token: credentials.auth_token,
        invocation_id: v.invocation_id,
        registration_name: v.registration_name,
        scope: v.scope,
        surface: surface as i32,
        continuation_id,
        payload: Some(payload),
    }
}
fn received_tool(v: pb::ToolValueInvocation) -> invoke_request_payload::Payload {
    invoke_request_payload::Payload::Tool(transport::ToolInvocation {
        tool_name: v.tool_name,
        value: v.value,
        tool_call_id: None,
        execution_context: None,
    })
}
fn received_stream_invocation(v: pb::InvokeStreamRequest) -> PreparedInvocation {
    let credentials = v.credentials.unwrap();
    PreparedInvocation {
        activation_id: credentials.activation_id,
        auth_token: credentials.auth_token,
        invocation_id: v.invocation_id,
        registration_name: v.registration_name,
        scope: v.scope,
        surface: RegistrationSurface::LlmStreamExecutionIntercept as i32,
        continuation_id: v.continuation_id,
        payload: Some(invoke_request_payload::Payload::Llm(Box::new(
            transport::LlmInvocation {
                execution_context: v.execution_context,
                model_name: v.model_name,
                request: v.request,
                response: None,
                annotated_request: None,
                sanitize_context: None,
                execution_codec_context: Some(Box::new(ProtoLlmExecutionCodecContext {
                    request: v.request_codec,
                    response: None,
                })),
            },
        ))),
    }
}

fn test_codec_kind(value: &pb::LlmCodecReference) -> &'static str {
    match value.kind.as_str() {
        "none" => "unspecified",
        "builtin" => "builtin",
        "runtime" => "runtime",
        "opaque" => "opaque",
        _ => "other",
    }
}
fn test_codec_id(value: &pb::LlmCodecReference) -> Option<String> {
    value.id.clone()
}
trait TestResult {
    type Value: Clone;
    fn value(&self) -> Option<Self::Value>;
    fn error(&self) -> Option<WorkerError>;
}
macro_rules! test_result {
    ($ty:ty,$module:ident,$value:ty) => {
        impl TestResult for $ty {
            type Value = $value;
            fn value(&self) -> Option<Self::Value> {
                match &self.result {
                    Some(pb::$module::Result::Value(v)) => Some(v.clone()),
                    _ => None,
                }
            }
            fn error(&self) -> Option<WorkerError> {
                match &self.result {
                    Some(pb::$module::Result::Error(v)) => Some(v.clone()),
                    _ => None,
                }
            }
        }
    };
}
test_result!(
    pb::ToolNextResponse,
    tool_next_response,
    pb::ToolExecutionResult
);
test_result!(pb::LlmNextResponse, llm_next_response, pb::JsonValue);
test_result!(
    pb::DecodeLlmCodecRequestResponse,
    decode_llm_codec_request_response,
    Box<pb::AnnotatedLlmRequest>
);
test_result!(
    pb::EncodeLlmCodecRequestResponse,
    encode_llm_codec_request_response,
    pb::LlmRequest
);
test_result!(
    pb::DecodeLlmCodecResponseResponse,
    decode_llm_codec_response_response,
    Box<pb::AnnotatedLlmResponse>
);
trait TestSnapshot {
    fn snapshot(&self) -> Option<pb::ScopeStackSnapshot>;
}
impl TestSnapshot for pb::GetCurrentScopeStackSnapshotResponse {
    fn snapshot(&self) -> Option<pb::ScopeStackSnapshot> {
        match &self.result {
            Some(pb::get_current_scope_stack_snapshot_response::Result::Snapshot(v)) => {
                Some(v.clone())
            }
            _ => None,
        }
    }
}

impl WorkerPluginCallback {
    // Supply fully typed input when a test exercises transport/lifetime rather
    // than callback arguments. Production callers provide their own payloads.
    fn test_base_request(
        &self,
        name: &str,
        surface: RegistrationSurface,
        continuation: Option<String>,
        payload: Option<invoke_request_payload::Payload>,
    ) -> FlowResult<PreparedInvocation> {
        let payload = payload.unwrap_or_else(|| match surface {
            RegistrationSurface::Subscriber | RegistrationSurface::EventMetadataInjector => {
                invoke_request_payload_event(&Event::Mark(MarkEvent::new(
                    BaseEvent::builder().name("test").build(),
                    None,
                    None,
                )))
                .expect("valid test event")
            }
            RegistrationSurface::LlmExecutionIntercept
            | RegistrationSurface::LlmStreamExecutionIntercept => {
                let codec = || pb::LlmCodecContext {
                    codec: Some(pb::LlmCodecReference {
                        kind: "none".into(),
                        id: None,
                    }),
                    capability_id: None,
                };
                invoke_request_payload::Payload::Llm(Box::new(transport::LlmInvocation {
                    execution_context: None,
                    model_name: "model".into(),
                    request: Some(encode_wire(&valid_llm_request()).expect("valid test request")),
                    response: None,
                    annotated_request: None,
                    sanitize_context: None,
                    execution_codec_context: Some(Box::new(ProtoLlmExecutionCodecContext {
                        request: Some(codec()),
                        response: (surface == RegistrationSurface::LlmExecutionIntercept)
                            .then(codec),
                    })),
                }))
            }
            _ => invoke_request_payload_tool("tool", json!({}), None),
        });
        self.base_request(
            name,
            surface,
            Some(
                continuation
                    .filter(|id| !id.is_empty())
                    .unwrap_or_else(|| "test-continuation".into()),
            ),
            Some(payload),
        )
    }
}

#[tokio::test(flavor = "multi_thread")]
async fn invalid_native_callback_payloads_return_errors_before_worker_dispatch() {
    let calls = Arc::new(AtomicUsize::new(0));
    let (callback, _shutdown) = fake_callback_service({
        let calls = calls.clone();
        move |_| {
            calls.fetch_add(1, Ordering::SeqCst);
            InvokeResponse {
                result: Some(InvokeResult::Completed(())),
            }
        }
    })
    .await;
    let annotated = AnnotatedLlmRequest {
        params: Some(nemo_relay_types::codec::request::GenerationParams {
            temperature: Some(f64::NAN),
            ..Default::default()
        }),
        ..Default::default()
    };
    let error = callback
        .invoke_llm_request_intercept("non-finite", "model", valid_llm_request(), Some(annotated))
        .await
        .expect_err("non-finite domain values must return an error rather than panic");
    assert!(error.to_string().contains("non-finite"), "{error}");

    let event = Event::Mark(MarkEvent::new(
        BaseEvent::builder()
            .name("out-of-range")
            .timestamp(DateTime::<Utc>::from_timestamp(253402300800, 0).unwrap())
            .build(),
        None,
        None,
    ));
    let error = callback
        .invoke_subscriber("out-of-range", &event)
        .expect_err("unsupported timestamps must return an error rather than panic");
    assert!(
        error
            .to_string()
            .contains("timestamp outside protobuf range"),
        "{error}"
    );
    assert_eq!(calls.load(Ordering::SeqCst), 0);
}

#[tokio::test(flavor = "multi_thread")]
async fn callback_transport_rejects_success_results_for_other_surfaces() {
    use RegistrationSurface as S;
    let (callback, _shutdown) = fake_callback_service(|request| {
        let result = match request.registration_name.as_str() {
            "metadata" => InvokeResult::MetadataAdditions(pb::JsonObject::default()),
            "tool" => InvokeResult::ToolValue(pb::JsonValue {
                json: b"{}".to_vec(),
            }),
            "request" => InvokeResult::LlmRequest(encode_wire(&valid_llm_request()).unwrap()),
            "response" => InvokeResult::LlmResponse(pb::JsonValue {
                json: b"{}".to_vec(),
            }),
            "unchanged" => InvokeResult::Unchanged(()),
            "error" => InvokeResult::Error(test_worker_error()),
            _ => unreachable!(),
        };
        InvokeResponse {
            result: Some(result),
        }
    })
    .await;
    for (surface, expected) in [
        (S::EventMetadataInjector, "metadata"),
        (S::ToolSanitizeRequestGuardrail, "tool"),
        (S::ToolSanitizeResponseGuardrail, "tool"),
        (S::ToolRequestIntercept, "tool"),
        (S::LlmSanitizeRequestGuardrail, "request"),
        (S::LlmSanitizeResponseGuardrail, "response"),
        (S::LlmExecutionIntercept, "response"),
    ] {
        for result in [
            "metadata",
            "tool",
            "request",
            "response",
            "unchanged",
            "error",
        ] {
            let payload = match surface {
                S::LlmSanitizeRequestGuardrail | S::LlmSanitizeResponseGuardrail => {
                    let context = pb::LlmCodecContext {
                        codec: Some(pb::LlmCodecReference {
                            kind: "none".into(),
                            id: None,
                        }),
                        capability_id: None,
                    };
                    Some(
                        invoke_request_payload_llm_context(
                            "model",
                            (surface == S::LlmSanitizeRequestGuardrail).then(valid_llm_request),
                            None,
                            (surface == S::LlmSanitizeResponseGuardrail).then(|| json!({})),
                            if surface == S::LlmSanitizeRequestGuardrail {
                                llm_invocation::SanitizeContext::RequestSanitizeContext(context)
                            } else {
                                llm_invocation::SanitizeContext::ResponseSanitizeContext(context)
                            },
                        )
                        .unwrap(),
                    )
                }
                _ => None,
            };
            let request = callback
                .test_base_request(result, surface, None, payload)
                .unwrap();
            let response = callback.invoke_async(request).await;
            let allowed = result == expected
                || result == "error"
                || (result == "unchanged"
                    && matches!(
                        surface,
                        S::LlmSanitizeRequestGuardrail | S::LlmSanitizeResponseGuardrail
                    ));
            if allowed {
                response.unwrap_or_else(|error| panic!("{surface:?}/{result}: {error}"));
            } else {
                assert!(
                    response
                        .unwrap_err()
                        .to_string()
                        .contains("unexpected callback result"),
                    "{surface:?}/{result}"
                );
            }
        }
    }
}

#[derive(Clone, Copy)]
enum HostContinuationStreamEnding {
    Eof,
    ErrorThenValue,
    Panic,
    Pending,
}

#[derive(Clone, Copy)]
enum HostContinuationStreamClose {
    Success,
    Error,
    Panic,
    Pending,
}

struct CloseableHostContinuationStream {
    ending: HostContinuationStreamEnding,
    cleanup: HostContinuationStreamClose,
    polls: Arc<AtomicUsize>,
    close_calls: Arc<AtomicUsize>,
    closed: Arc<tokio::sync::Notify>,
}

impl Stream for CloseableHostContinuationStream {
    type Item = FlowResult<Json>;

    fn poll_next(
        self: Pin<&mut Self>,
        _: &mut std::task::Context<'_>,
    ) -> std::task::Poll<Option<Self::Item>> {
        let this = self.get_mut();
        let prior_polls = this.polls.fetch_add(1, Ordering::SeqCst);
        match this.ending {
            HostContinuationStreamEnding::Eof => std::task::Poll::Ready(None),
            HostContinuationStreamEnding::ErrorThenValue => {
                std::task::Poll::Ready(Some(if prior_polls == 0 {
                    Err(FlowError::Internal("provider terminal error".into()))
                } else {
                    Ok(json!({"after_error": true}))
                }))
            }
            HostContinuationStreamEnding::Panic => panic!("provider poll panic"),
            HostContinuationStreamEnding::Pending => std::task::Poll::Pending,
        }
    }
}

impl LlmStreamInner for CloseableHostContinuationStream {
    fn close(self: Pin<&mut Self>) -> Pin<Box<dyn Future<Output = FlowResult<()>> + Send + '_>> {
        Box::pin(async move {
            let this = self.get_mut();
            this.close_calls.fetch_add(1, Ordering::SeqCst);
            tokio::task::yield_now().await;
            match this.cleanup {
                HostContinuationStreamClose::Success => {
                    this.closed.notify_one();
                    Ok(())
                }
                HostContinuationStreamClose::Error => {
                    Err(FlowError::Internal("provider close failed".into()))
                }
                HostContinuationStreamClose::Panic => panic!("provider close panic"),
                HostContinuationStreamClose::Pending => std::future::pending().await,
            }
        })
    }
}

async fn open_closeable_host_continuation_stream(
    stream: CloseableHostContinuationStream,
) -> (
    Arc<WorkerHostRuntimeState>,
    String,
    <WorkerHostRuntimeService as RelayHostRuntime>::LlmStreamNextStream,
) {
    let state = Arc::new(WorkerHostRuntimeState::new(
        ACTIVATION_ID.into(),
        AUTH_TOKEN.into(),
    ));
    let service = WorkerHostRuntimeService {
        state: state.clone(),
    };
    let native = Arc::new(Mutex::new(Some(LlmJsonStream::from_closeable(stream))));
    let id = state
        .insert_continuation(Continuation::llm_stream(Arc::new(move |_| {
            let stream = native.lock().unwrap().take().expect("single stream open");
            Box::pin(async move { Ok(stream) })
        })))
        .unwrap();
    let stream = service
        .llm_stream_next(Request::new(LlmStreamNextRequest {
            credentials: Some(pb::Credentials {
                activation_id: ACTIVATION_ID.into(),
                auth_token: AUTH_TOKEN.into(),
            }),
            continuation_id: id.clone(),
            request: Some(encode_wire(&valid_llm_request()).unwrap()),
            scope: None,
        }))
        .await
        .unwrap()
        .into_inner();
    (state, id, stream)
}

#[tokio::test]
async fn host_continuation_stream_closes_once_on_eof_drop_and_cancellation() {
    for ending in ["eof", "drop", "cancel"] {
        let close_calls = Arc::new(AtomicUsize::new(0));
        let closed = Arc::new(tokio::sync::Notify::new());
        let (state, id, mut stream) =
            open_closeable_host_continuation_stream(CloseableHostContinuationStream {
                ending: if ending == "eof" {
                    HostContinuationStreamEnding::Eof
                } else {
                    HostContinuationStreamEnding::Pending
                },
                cleanup: HostContinuationStreamClose::Success,
                polls: Arc::new(AtomicUsize::new(0)),
                close_calls: close_calls.clone(),
                closed: closed.clone(),
            })
            .await;
        match ending {
            "eof" => assert!(stream.next().await.is_none()),
            "drop" => drop(stream),
            "cancel" => {
                state.remove_continuation(&id);
                assert!(stream.next().await.is_none());
            }
            _ => unreachable!(),
        }
        tokio::time::timeout(Duration::from_secs(1), closed.notified())
            .await
            .unwrap();
        assert_eq!(close_calls.load(Ordering::SeqCst), 1, "{ending}");
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn crash_retirement_closes_active_and_revoked_provider_streams() {
    for revoke_first in [false, true] {
        let close_calls = Arc::new(AtomicUsize::new(0));
        let (mut worker, _server) = fake_worker_instance(Vec::new()).await;
        let (state, id, _stream) = block_on_handle(
            &worker.runtime.handle(),
            open_closeable_host_continuation_stream(CloseableHostContinuationStream {
                ending: HostContinuationStreamEnding::Pending,
                cleanup: HostContinuationStreamClose::Success,
                polls: Arc::new(AtomicUsize::new(0)),
                close_calls: close_calls.clone(),
                closed: Arc::new(tokio::sync::Notify::new()),
            }),
        );
        Arc::get_mut(&mut worker.initial).unwrap().host_state = state.clone();

        // Keep cleanup active across revocation, including when the callback
        // has already revoked the continuation before the host starts draining.
        let (_, _, work) = state.continuation(&id).unwrap();
        if revoke_first {
            state.remove_continuation(&id);
        }
        let close = tokio::task::spawn_blocking(move || {
            worker.initial.shutdown_checked(WorkerShutdown::Crashed)
        });
        tokio::time::timeout(Duration::from_secs(5), async {
            while state.scope_accepting.load(Ordering::Acquire) {
                tokio::task::yield_now().await;
            }
        })
        .await
        .unwrap();
        assert!(!close.is_finished());
        drop(work);
        let result = tokio::time::timeout(Duration::from_secs(5), close)
            .await
            .unwrap()
            .unwrap();
        assert!(result.safe_to_unload, "{:?}", result.errors);
        assert_eq!(close_calls.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test]
async fn host_continuation_stream_errors_are_terminal_and_wait_for_cleanup() {
    for ending in [
        HostContinuationStreamEnding::ErrorThenValue,
        HostContinuationStreamEnding::Panic,
    ] {
        let polls = Arc::new(AtomicUsize::new(0));
        let close_calls = Arc::new(AtomicUsize::new(0));
        let closed = Arc::new(tokio::sync::Notify::new());
        let (_state, id, mut stream) =
            open_closeable_host_continuation_stream(CloseableHostContinuationStream {
                ending,
                cleanup: HostContinuationStreamClose::Success,
                polls: polls.clone(),
                close_calls: close_calls.clone(),
                closed: closed.clone(),
            })
            .await;
        let Some(pb::llm_stream_next_response::Item::Error(error)) =
            stream.next().await.unwrap().unwrap().item
        else {
            panic!("expected terminal error");
        };
        assert_eq!(
            error.downstream_continuation_id.as_deref(),
            Some(id.as_str())
        );
        assert!(error.message.contains(match ending {
            HostContinuationStreamEnding::Panic => "provider poll panic",
            _ => "provider terminal error",
        }));
        assert!(
            closed.notified().now_or_never().is_some(),
            "error delivery must wait for asynchronous close"
        );
        assert!(stream.next().await.is_none());
        assert_eq!(polls.load(Ordering::SeqCst), 1);
        assert_eq!(close_calls.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test(start_paused = true)]
async fn host_continuation_stream_reports_close_errors_panics_and_timeouts() {
    for cleanup in [
        HostContinuationStreamClose::Error,
        HostContinuationStreamClose::Panic,
        HostContinuationStreamClose::Pending,
    ] {
        let close_calls = Arc::new(AtomicUsize::new(0));
        let (_state, id, mut stream) =
            open_closeable_host_continuation_stream(CloseableHostContinuationStream {
                ending: HostContinuationStreamEnding::Eof,
                cleanup,
                polls: Arc::new(AtomicUsize::new(0)),
                close_calls: close_calls.clone(),
                closed: Arc::new(tokio::sync::Notify::new()),
            })
            .await;
        let Some(pb::llm_stream_next_response::Item::Error(error)) =
            stream.next().await.unwrap().unwrap().item
        else {
            panic!("expected close error");
        };
        assert!(error.message.contains(match cleanup {
            HostContinuationStreamClose::Error => "provider close failed",
            HostContinuationStreamClose::Panic => "provider close panic",
            HostContinuationStreamClose::Pending => "cleanup timed out",
            _ => unreachable!(),
        }));
        assert_eq!(
            error.downstream_continuation_id.as_deref(),
            Some(id.as_str())
        );
        assert!(stream.next().await.is_none());
        assert_eq!(close_calls.load(Ordering::SeqCst), 1);
    }
}

#[tokio::test]
async fn host_continuation_stream_preserves_provider_error_when_close_fails() {
    let close_calls = Arc::new(AtomicUsize::new(0));
    let (_state, id, mut stream) =
        open_closeable_host_continuation_stream(CloseableHostContinuationStream {
            ending: HostContinuationStreamEnding::ErrorThenValue,
            cleanup: HostContinuationStreamClose::Error,
            polls: Arc::new(AtomicUsize::new(0)),
            close_calls: close_calls.clone(),
            closed: Arc::new(tokio::sync::Notify::new()),
        })
        .await;
    let Some(pb::llm_stream_next_response::Item::Error(error)) =
        stream.next().await.unwrap().unwrap().item
    else {
        panic!("expected provider error");
    };
    assert!(error.message.contains("provider terminal error"));
    assert_eq!(
        error.downstream_continuation_id.as_deref(),
        Some(id.as_str())
    );
    assert!(stream.next().await.is_none());
    assert_eq!(close_calls.load(Ordering::SeqCst), 1);
}

#[path = "worker_scope_parent_tests.rs"]
mod scope_parent_tests;

struct HeldHostContinuationCleanup {
    started: Arc<tokio::sync::Notify>,
    release: Arc<tokio::sync::Notify>,
    completed: Arc<AtomicBool>,
    fail: bool,
}

impl Stream for HeldHostContinuationCleanup {
    type Item = FlowResult<Json>;
    fn poll_next(self: Pin<&mut Self>, _: &mut std::task::Context<'_>) -> Poll<Option<Self::Item>> {
        Poll::Pending
    }
}

impl LlmStreamInner for HeldHostContinuationCleanup {
    fn close(self: Pin<&mut Self>) -> Pin<Box<dyn Future<Output = FlowResult<()>> + Send + '_>> {
        Box::pin(async move {
            self.started.notify_one();
            self.release.notified().await;
            self.completed.store(true, Ordering::SeqCst);
            if self.fail {
                Err(FlowError::Internal("held provider cleanup failed".into()))
            } else {
                Ok(())
            }
        })
    }
}

async fn worker_stream_with_held_host_cleanup(
    cleanup: HeldHostContinuationCleanup,
) -> (LlmJsonStream, oneshot::Sender<()>) {
    let shared = shared_worker_host_state();
    let opened = Arc::new(tokio::sync::Notify::new());
    let (callback, shutdown) = fake_callback_service_with_stream(
        |_| InvokeResponse {
            result: Some(InvokeResult::Completed(())),
        },
        {
            let shared = shared.clone();
            let opened = opened.clone();
            move |request| {
                let state = shared.lock().unwrap().clone().unwrap();
                let opened = opened.clone();
                Box::pin(futures_util::stream::once(async move {
                    let mut stream = WorkerHostRuntimeService { state }
                        .llm_stream_next(Request::new(LlmStreamNextRequest {
                            credentials: Some(pb::Credentials {
                                activation_id: ACTIVATION_ID.into(),
                                auth_token: AUTH_TOKEN.into(),
                            }),
                            continuation_id: request.continuation_id,
                            scope: request.scope,
                            request: Some(encode_wire(&valid_llm_request()).unwrap()),
                        }))
                        .await?
                        .into_inner();
                    opened.notify_one();
                    let _ = stream.next().await;
                    Ok(StreamChunk::default())
                }))
            }
        },
    )
    .await;
    *shared.lock().unwrap() = Some(callback.host_state.clone());
    let cleanup = Arc::new(Mutex::new(Some(cleanup)));
    let next: LlmStreamExecutionNextFn = Arc::new(move |_| {
        let stream = cleanup.lock().unwrap().take().unwrap();
        Box::pin(async move { Ok(LlmJsonStream::from_closeable(stream)) })
    });
    let stream = callback
        .invoke_llm_stream_execution(
            "held-host-cleanup",
            "model",
            valid_llm_request(),
            openai_stream_execution_codec_context(),
            next,
        )
        .await
        .unwrap();
    tokio::time::timeout(Duration::from_secs(2), opened.notified())
        .await
        .unwrap();
    (stream, shutdown)
}

#[tokio::test]
async fn public_worker_stream_close_waits_for_host_cleanup_and_survives_cancelled_waiter() {
    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let completed = Arc::new(AtomicBool::new(false));
    let (mut stream, _shutdown) =
        worker_stream_with_held_host_cleanup(HeldHostContinuationCleanup {
            started: started.clone(),
            release: release.clone(),
            completed: completed.clone(),
            fail: false,
        })
        .await;
    let mut close = Box::pin(stream.close());
    tokio::select! {
        biased;
        result = &mut close => panic!("close acknowledged before native cleanup: {result:?}"),
        _ = started.notified() => {}
    }
    assert!(futures_util::poll!(&mut close).is_pending());
    drop(close);
    let mut retry = Box::pin(stream.close());
    assert!(futures_util::poll!(&mut retry).is_pending());
    release.notify_one();
    retry.await.unwrap();
    assert!(completed.load(Ordering::SeqCst));
}

#[tokio::test]
async fn public_worker_stream_close_preserves_host_cleanup_failure() {
    let started = Arc::new(tokio::sync::Notify::new());
    let release = Arc::new(tokio::sync::Notify::new());
    let (mut stream, _shutdown) =
        worker_stream_with_held_host_cleanup(HeldHostContinuationCleanup {
            started: started.clone(),
            release: release.clone(),
            completed: Arc::new(AtomicBool::new(false)),
            fail: true,
        })
        .await;
    let mut close = Box::pin(stream.close());
    tokio::select! {
        biased;
        result = &mut close => panic!("close acknowledged before native cleanup: {result:?}"),
        _ = started.notified() => {}
    }
    release.notify_one();
    assert!(
        close
            .await
            .unwrap_err()
            .to_string()
            .contains("held provider cleanup failed")
    );
}

#[tokio::test]
async fn public_worker_stream_close_bounds_host_cleanup() {
    let started = Arc::new(tokio::sync::Notify::new());
    let (mut stream, _shutdown) =
        worker_stream_with_held_host_cleanup(HeldHostContinuationCleanup {
            started: started.clone(),
            release: Arc::new(tokio::sync::Notify::new()),
            completed: Arc::new(AtomicBool::new(false)),
            fail: false,
        })
        .await;
    let mut close = Box::pin(stream.close());
    tokio::select! {
        biased;
        result = &mut close => panic!("close acknowledged before native cleanup: {result:?}"),
        _ = started.notified() => {}
    }
    tokio::time::pause();
    tokio::time::advance(WORKER_RPC_TIMEOUT + Duration::from_millis(1)).await;
    let error = close.await.unwrap_err().to_string();
    tokio::time::resume();
    assert!(error.contains("cleanup timed out"), "{error}");
}

#[path = "worker_scope_lifetime_tests.rs"]
mod scope_lifetime_tests;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn component_workers_reuse_configurations_and_reject_registration_after_shutdown() {
    let (owner, _owner_shutdown) = fake_worker_instance(Vec::new()).await;
    let (mut child, _child_shutdown) = fake_worker_instance(Vec::new()).await;
    child.config.insert("component".into(), json!(2));
    let child = Arc::new(child);
    owner.component_workers.lock().unwrap().push(child.clone());
    let selected = owner.component_worker(child.config.clone()).unwrap();
    assert!(Arc::ptr_eq(&child, &selected));
    selected.prepare_registrations().await.unwrap();
    assert!(owner.shutdown_checked().errors.is_empty());
    assert!(
        selected
            .prepare_registrations()
            .await
            .unwrap_err()
            .to_string()
            .contains("closing")
    );
    assert!(
        owner
            .component_worker(child.config.clone())
            .err()
            .unwrap()
            .to_string()
            .contains("closing")
    );
}

/// Invalid worker result payloads must fail instead of being accepted as middleware outcomes.
#[test]
fn malformed_worker_callback_results_fail_closed() {
    use wire::invoke_response::Result as R;
    for result in [None, Some(R::Guardrail(Default::default()))] {
        assert!(
            json_from_invoke_response(InvokeResponse {
                result: result.clone()
            })
            .is_err()
        );
        assert!(guardrail_from_invoke_response(InvokeResponse { result }).is_err());
    }
    let blocked = InvokeResponse {
        result: Some(R::Guardrail(wire::GuardrailDecision {
            decision: Some(wire::guardrail_decision::Decision::BlockReason(
                String::new(),
            )),
        })),
    };
    assert!(guardrail_from_invoke_response(blocked).is_err());
    let failure = || WorkerError {
        code: "worker.failure".into(),
        message: "provider failed".into(),
        retryable: false,
        downstream_continuation_id: None,
        http_status: Some(503),
    };
    for result in [
        json_from_invoke_response(InvokeResponse {
            result: Some(R::Error(failure())),
        })
        .map(|_| ()),
        guardrail_from_invoke_response(InvokeResponse {
            result: Some(R::Error(failure())),
        })
        .map(|_| ()),
    ] {
        let FlowError::Upstream(error) = result.unwrap_err() else {
            panic!("HTTP status lost")
        };
        assert_eq!(error.status, Some(503));
        assert_eq!(error.body, "provider failed");
    }
    assert!(
        required_envelope::<JsonEnvelope>(None, "request")
            .unwrap_err()
            .to_string()
            .contains("missing request")
    );
    assert!(optional_envelope_to_json(Some(JsonEnvelope::default())).is_err());
    assert!(
        optional_worker_timestamp(Some(prost_types::Timestamp {
            seconds: 0,
            nanos: -1
        }))
        .is_err()
    );
    assert_eq!(
        worker_error_to_plugin(WorkerError::default(), "registration failed").to_string(),
        PluginError::RegistrationFailed("registration failed".into()).to_string()
    );
    assert_eq!(
        status_from_flow(FlowError::InvalidArgument("invalid payload".into())).code(),
        tonic::Code::InvalidArgument
    );
}

/// Snapshot transport must preserve every supported domain category.
#[test]
fn scope_snapshot_types_preserve_all_domain_categories() {
    for kind in [
        ScopeType::Agent,
        ScopeType::Function,
        ScopeType::Tool,
        ScopeType::Llm,
        ScopeType::Retriever,
        ScopeType::Embedder,
        ScopeType::Reranker,
        ScopeType::Guardrail,
        ScopeType::Evaluator,
        ScopeType::Custom,
        ScopeType::Unknown,
    ] {
        assert_eq!(proto_scope_type(snapshot_scope_type_to_proto(kind)), kind);
    }
    assert_eq!(proto_scope_type(i32::MAX), ScopeType::Custom);
}

/// Shutdown must finish while a component process is still starting, and revoke its late result.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn component_launch_does_not_block_shutdown_or_publish_after_revocation() {
    let (owner, _owner_server) = fake_worker_instance(Vec::new()).await;
    let owner = Arc::new(owner);
    let (child, _child_server) = fake_worker_instance(Vec::new()).await;
    let child = Arc::new(child);
    let directory = child.activation_dir.clone();
    let launched = child.clone();
    let (started, ready) = oneshot::channel();
    let (release, wait) = std::sync::mpsc::channel();
    let launch_owner = owner.clone();
    let launch = tokio::task::spawn_blocking(move || {
        launch_owner.component_worker_with(Map::new(), || {
            started.send(()).unwrap();
            wait.recv().unwrap();
            Ok(launched)
        })
    });
    ready.await.unwrap();
    let closing = owner.clone();
    let mut close = tokio::task::spawn_blocking(move || closing.shutdown_checked());
    let shutdown = tokio::time::timeout(Duration::from_secs(2), &mut close).await;
    release.send(()).unwrap();
    let result = launch.await.unwrap();
    let shutdown = match shutdown {
        Ok(result) => result.unwrap(),
        Err(error) => {
            close.await.unwrap();
            panic!("component startup blocked shutdown: {error}");
        }
    };
    assert!(shutdown.errors.is_empty(), "{:?}", shutdown.errors);
    assert!(result.err().unwrap().to_string().contains("closing"));
    assert!(owner.component_workers.lock().unwrap().is_empty());
    assert!(child.teardown_started.load(Ordering::Acquire));
    assert!(!directory.exists());
}

/// Concurrent launches for one configuration retain one worker and clean up the duplicate.
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn component_launch_reuses_concurrently_cached_worker_and_cleans_duplicate() {
    let (owner, _owner_server) = fake_worker_instance(Vec::new()).await;
    let owner = Arc::new(owner);
    let (duplicate, _duplicate_server) = fake_worker_instance(Vec::new()).await;
    let duplicate = Arc::new(duplicate);
    let directory = duplicate.activation_dir.clone();
    let (selected, _selected_server) = fake_worker_instance(Vec::new()).await;
    let selected = Arc::new(selected);
    let launched = duplicate.clone();
    let (started, ready) = oneshot::channel();
    let (release, wait) = std::sync::mpsc::channel();
    let launch_owner = owner.clone();
    let launch = tokio::task::spawn_blocking(move || {
        launch_owner.component_worker_with(Map::new(), || {
            started.send(()).unwrap();
            wait.recv().unwrap();
            Ok(launched)
        })
    });
    ready.await.unwrap();
    let other_owner = owner.clone();
    let expected = selected.clone();
    let mut other = tokio::task::spawn_blocking(move || {
        other_owner.component_worker_with(Map::new(), || Ok(expected))
    });
    let result = tokio::time::timeout(Duration::from_secs(2), &mut other).await;
    release.send(()).unwrap();
    let first = launch.await.unwrap().unwrap();
    let second = match result {
        Ok(result) => result.unwrap().unwrap(),
        Err(error) => {
            other.await.unwrap().unwrap();
            panic!("component startup held the cache lock: {error}");
        }
    };
    assert!(Arc::ptr_eq(&first, &selected));
    assert!(Arc::ptr_eq(&second, &selected));
    assert_eq!(owner.component_workers.lock().unwrap().len(), 1);
    assert!(duplicate.teardown_started.load(Ordering::Acquire));
    assert!(!directory.exists());
    assert!(!selected.teardown_started.load(Ordering::Acquire));
    assert!(owner.shutdown_checked().errors.is_empty());
    assert!(!selected.activation_dir.exists());
}

#[tokio::test]
async fn content_inspection_authenticates_projects_and_validates_selection() {
    use nemo_relay_types::codec::content::{ContentSelection, ContentSnapshot};
    use pb::inspect_llm_content_request::Source;
    use pb::inspect_llm_content_response::Result as Outcome;
    let state = Arc::new(WorkerHostRuntimeState::new(
        ACTIVATION_ID.into(),
        AUTH_TOKEN.into(),
    ));
    let service = WorkerHostRuntimeService {
        state: state.clone(),
    };
    let annotation: AnnotatedLlmRequest = serde_json::from_value(json!({"messages":[
        {"role":"user","content":"earlier"},
        {"role":"assistant","content":[{"type":"refusal","refusal":""}],"tool_calls":[
            {"id":"c","type":"function","function":{"name":"f","arguments":"{invalid}"}}
        ]}
    ]}))
    .unwrap();
    let request = pb::InspectLlmContentRequest {
        credentials: Some(pb::Credentials {
            activation_id: ACTIVATION_ID.into(),
            auth_token: AUTH_TOKEN.into(),
        }),
        source: Some(Source::Request(Box::new(encode_wire(&annotation).unwrap()))),
        selection: Some(
            nemo_relay_worker_proto::conversions::encode(ContentSelection::LastMessage).unwrap(),
        ),
    };
    let response = service
        .inspect_llm_content(Request::new(request.clone()))
        .await
        .unwrap()
        .into_inner();
    let Some(Outcome::Snapshot(snapshot)) = response.result else {
        panic!("snapshot required")
    };
    let snapshot: ContentSnapshot = nemo_relay_worker_proto::conversions::decode(snapshot).unwrap();
    assert_eq!(snapshot, annotation.last_message().unwrap().snapshot());
    assert_eq!(snapshot.text_parts, [""]);
    for credentials in [
        None,
        Some(pb::Credentials {
            activation_id: ACTIVATION_ID.into(),
            auth_token: "wrong".into(),
        }),
    ] {
        let invalid = pb::InspectLlmContentRequest {
            credentials,
            ..request.clone()
        };
        assert_eq!(
            service
                .inspect_llm_content(Request::new(invalid))
                .await
                .unwrap_err()
                .code(),
            tonic::Code::Unauthenticated
        );
    }
    let mut invalid = request.clone();
    invalid.selection = None;
    assert_eq!(
        service
            .inspect_llm_content(Request::new(invalid))
            .await
            .unwrap_err()
            .code(),
        tonic::Code::InvalidArgument
    );
    for (selection, expected) in [
        (ContentSelection::Output, tonic::Code::InvalidArgument),
        (ContentSelection::Message(i64::MIN), tonic::Code::OutOfRange),
        (ContentSelection::Message(2), tonic::Code::OutOfRange),
    ] {
        let mut invalid = request.clone();
        invalid.selection = Some(nemo_relay_worker_proto::conversions::encode(selection).unwrap());
        assert_eq!(
            service
                .inspect_llm_content(Request::new(invalid))
                .await
                .unwrap_err()
                .code(),
            expected
        );
    }
    let mut absent = request.clone();
    absent.source = Some(Source::Request(Box::new(
        encode_wire(&AnnotatedLlmRequest::default()).unwrap(),
    )));
    assert!(matches!(
        service
            .inspect_llm_content(Request::new(absent))
            .await
            .unwrap()
            .into_inner()
            .result,
        Some(Outcome::NoSelection(()))
    ));
    let output = pb::InspectLlmContentRequest {
        source: Some(Source::Response(Box::default())),
        selection: Some(
            nemo_relay_worker_proto::conversions::encode(ContentSelection::Output).unwrap(),
        ),
        ..request.clone()
    };
    assert!(
        matches!(service.inspect_llm_content(Request::new(output)).await.unwrap().into_inner().result, Some(Outcome::Snapshot(snapshot)) if snapshot.parts.is_empty() && snapshot.text_parts.is_empty())
    );
    let mut native = request.clone();
    native.source = Some(Source::Message(encode_wire(&serde_json::from_value::<nemo_relay_types::codec::request::Message>(json!({
        "role":"provider_native","provider":"openai_responses","kind":"message","value":{"role":"user","content":[
            {"type":"input_text","text":"known"},{"type":"reasoning","text":"hidden"}
        ]}
    })).unwrap()).unwrap()));
    native.selection =
        Some(nemo_relay_worker_proto::conversions::encode(ContentSelection::All).unwrap());
    assert!(
        matches!(service.inspect_llm_content(Request::new(native)).await.unwrap().into_inner().result, Some(Outcome::Snapshot(snapshot)) if snapshot.text_parts == ["known"])
    );
    state.scope_accepting.store(false, Ordering::Release);
    assert_eq!(
        service
            .inspect_llm_content(Request::new(request))
            .await
            .unwrap_err()
            .code(),
        tonic::Code::FailedPrecondition
    );
}

#[tokio::test]
async fn llm_application_context_reaches_unary_and_streaming_worker_wire() {
    let seen = Arc::new(Mutex::new(Vec::new()));
    let unary_seen = seen.clone();
    let stream_seen = seen.clone();
    let (callback, _shutdown) = fake_callback_service_with_stream(
        move |request| {
            let Some(invoke_request_payload::Payload::Llm(payload)) = request.payload else {
                panic!("LLM payload")
            };
            unary_seen.lock().unwrap().push(
                payload
                    .execution_context
                    .map(|value| conversions::decode::<Json, _>(value).unwrap()),
            );
            InvokeResponse {
                result: Some(InvokeResult::LlmResponse(
                    json_envelope(JSON_SCHEMA, &json!({"ok": true})).unwrap(),
                )),
            }
        },
        move |request| {
            let Some(invoke_request_payload::Payload::Llm(payload)) = request.payload else {
                panic!("LLM payload")
            };
            stream_seen.lock().unwrap().push(
                payload
                    .execution_context
                    .map(|value| conversions::decode::<Json, _>(value).unwrap()),
            );
            Box::pin(futures_util::stream::empty()) as FakeInvokeStream
        },
    )
    .await;
    for value in [
        None,
        Some(json!({})),
        Some(json!({"data": {}})),
        Some(json!({"data": {"private": "sentinel"}})),
    ] {
        let application = value.clone().map(|value| {
            nemo_relay_types::api::llm::ApplicationExecutionContext::try_from(value).unwrap()
        });
        callback
            .invoke_llm_execution(
                "application-context",
                "model",
                valid_llm_request(),
                LlmExecutionContext::for_non_streaming(None, None)
                    .with_execution_context(application.clone()),
                Arc::new(|_| Box::pin(async { Ok(json!(null)) })),
            )
            .await
            .unwrap();
        let mut stream = callback
            .invoke_llm_stream_execution(
                "application-context",
                "model",
                valid_llm_request(),
                LlmExecutionContext::for_streaming(None).with_execution_context(application),
                Arc::new(|_| {
                    Box::pin(async { Ok(LlmJsonStream::new(futures_util::stream::empty())) })
                }),
            )
            .await
            .unwrap();
        assert!(stream.next().await.is_none());
        let records = seen.lock().unwrap();
        assert_eq!(&records[records.len() - 2..], &[value.clone(), value]);
    }
}

#[cfg(unix)]
#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn worker_exit_probe_leaves_group_leader_waitable_until_cleanup() {
    use rustix::process::{Pid, Signal, WaitId, WaitIdOptions, kill_process, waitid};
    use std::{io::Write, os::unix::process::CommandExt};

    let (worker, _shutdown) = fake_worker_instance(Vec::new()).await;
    let mut child = std::process::Command::new("sh")
        .args(["-c", "read -r line; kill -STOP $$; exit 0"])
        .stdin(Stdio::piped())
        .process_group(0)
        .spawn()
        .unwrap();
    let pid = Pid::from_child(&child);
    let mut release = child.stdin.take().unwrap();
    *worker.process.lock().unwrap() = Some(child);

    let probe = worker.initial.clone();
    let mut live_probe = tokio::task::spawn_blocking(move || probe.is_running());
    let running = tokio::time::timeout(Duration::from_secs(2), &mut live_probe).await;
    writeln!(release, "stop").unwrap();
    let stopped = WaitIdOptions::STOPPED | WaitIdOptions::NOHANG | WaitIdOptions::NOWAIT;
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            let status = rustix::io::retry_on_intr(|| waitid(WaitId::Pid(pid), stopped)).unwrap();
            if status.is_some_and(|status| status.stopped()) {
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the worker should stop within five seconds");
    let probe = worker.initial.clone();
    let mut probe = tokio::task::spawn_blocking(move || probe.is_running());
    let running_while_stopped = tokio::time::timeout(Duration::from_secs(2), &mut probe).await;
    kill_process(pid, Signal::CONT).unwrap();
    if running.is_err() {
        let _ = live_probe.await;
    }
    if running_while_stopped.is_err() {
        let _ = probe.await;
    }
    assert!(
        running
            .expect("the probe must return while the worker waits for input")
            .unwrap()
            .unwrap()
    );
    assert!(
        running_while_stopped
            .expect("the exit probe must not wait for worker exit")
            .unwrap()
            .unwrap(),
        "a stopped worker has not exited"
    );

    tokio::time::timeout(Duration::from_secs(5), async {
        while worker.is_running().unwrap() {
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("the worker should exit within five seconds");

    let options = WaitIdOptions::EXITED | WaitIdOptions::NOHANG | WaitIdOptions::NOWAIT;
    let peek_exit = || rustix::io::retry_on_intr(|| waitid(WaitId::Pid(pid), options));
    let status = peek_exit();
    if status.is_err() {
        // A regression that already reaped the child leaves no group for the test to signal.
        worker.process.lock().unwrap().take();
    }
    assert!(
        status.unwrap().is_some(),
        "the exited leader must remain waitable"
    );

    let mut outcome = DynamicPluginTeardownOutcome::success();
    worker.stop_process_checked(&mut outcome);
    assert!(outcome.errors.is_empty(), "{:?}", outcome.errors);
    assert!(worker.process.lock().unwrap().is_none());
    assert!(matches!(peek_exit(), Err(rustix::io::Errno::CHILD)));
}

#[cfg(target_vendor = "apple")]
#[test]
fn group_liveness_reports_live_members_and_ignores_zombies() {
    use std::os::unix::process::CommandExt;
    use std::time::{Duration, Instant};

    let mut zombie_only = std::process::Command::new("true")
        .process_group(0)
        .spawn()
        .unwrap();
    let mut mixed = std::process::Command::new("sh")
        .args(["-c", "sleep 600 >/dev/null 2>&1 & exit 0"])
        .process_group(0)
        .spawn()
        .unwrap();
    let zombie_group = zombie_only.id() as libc::pid_t;
    let mixed_group = mixed.id() as libc::pid_t;
    let deadline = Instant::now() + Duration::from_secs(10);
    while super::group_has_live_members(zombie_group).unwrap() {
        assert!(Instant::now() < deadline, "the zombie-only leader exits");
        std::thread::sleep(Duration::from_millis(20));
    }
    assert!(super::group_has_live_members(mixed_group).unwrap());
    // SAFETY: A negative PID addresses the test-owned process group and dereferences no memory.
    assert_eq!(unsafe { libc::kill(-mixed_group, libc::SIGKILL) }, 0);
    while super::group_has_live_members(mixed_group).unwrap() {
        assert!(
            Instant::now() < deadline,
            "the killed member leaves the group"
        );
        std::thread::sleep(Duration::from_millis(20));
    }
    zombie_only.wait().unwrap();
    mixed.wait().unwrap();
}

#[test]
fn block_on_handle_on_a_runtime_worker_keeps_that_runtime_running() {
    // Gate callbacks block on the worker-host runtime from inside its own host RPC handlers.
    // The awaited call needs that runtime's scheduler and timer, so blocking its only worker
    // thread must not stall it.
    let runtime = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(1)
        .enable_all()
        .build()
        .unwrap();
    let handle = runtime.handle().clone();
    let (result_tx, result_rx) = std::sync::mpsc::channel();
    runtime.spawn(async move {
        let value = block_on_handle(&handle, async {
            tokio::spawn(async {
                tokio::time::sleep(std::time::Duration::from_millis(10)).await;
                7
            })
            .await
            .unwrap()
        });
        let _ = result_tx.send(value);
    });
    let result = result_rx.recv_timeout(std::time::Duration::from_secs(5));
    runtime.shutdown_background();
    assert_eq!(result, Ok(7));
}
