// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::{
    PLUGIN_HANDLERS, PLUGIN_MUTATION_OWNER, PluginHostValidationRequest,
    PluginHostValidationTarget, PluginMutationOwner,
};
use serde_json::{Map, Value as Json};

fn dispatch_context() -> Diagnostics {
    Diagnostics::from_settings(
        Diagnostics::default().source().clone(),
        nemo_relay_diagnostics::DiagnosticsSettings {
            enabled: true,
            ..Default::default()
        },
    )
    .unwrap()
}

struct PoisonedRegistryCleanup;

impl Drop for PoisonedRegistryCleanup {
    fn drop(&mut self) {
        PLUGIN_HANDLERS.clear_poison();
        if let Ok(mut owner) = PLUGIN_MUTATION_OWNER.lock() {
            *owner = PluginMutationOwner::Idle;
        }
    }
}

#[test]
fn subscriber_cannot_close_plugin_host() {
    use nemo_relay_runtime::api::scope::{EmitMarkEventParams, event};
    use nemo_relay_runtime::api::subscriber::{
        deregister_subscriber, flush_subscribers, register_subscriber,
    };
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::Duration;

    let _guard = crate::test_support::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let context = dispatch_context();
    let activation = Arc::new(Mutex::new(PluginHostActivation {
        active: true,
        report: PluginHostReport::default(),
        native: None,
        worker: None,
        dispatch_diagnostics: attach_dispatch_diagnostics(&context).unwrap(),
        claim: Some(acquire_plugin_host_lease().unwrap()),
    }));
    let callback_activation = Arc::clone(&activation);
    let (closed, result) = mpsc::channel();
    register_subscriber(
        "test-close-host",
        Arc::new(move |_| {
            let _ = closed.send(callback_activation.lock().unwrap().close());
        }),
    )
    .unwrap();
    event(EmitMarkEventParams::builder().name("close-host").build()).unwrap();
    let close_result = result.recv_timeout(Duration::from_secs(2)).unwrap();
    deregister_subscriber("test-close-host").unwrap();
    flush_subscribers().unwrap();

    let error = close_result.unwrap_err().to_string();
    assert!(
        error.contains("close the plugin host outside the subscriber callback"),
        "{error}"
    );
    let mut activation = activation.lock().unwrap();
    assert!(activation.is_active());
    assert!(matches!(
        attach_dispatch_diagnostics(&context),
        Err(nemo_relay_runtime::error::FlowError::AlreadyExists(_))
    ));
    activation.close().unwrap();
    assert!(attach_dispatch_diagnostics(&context).unwrap().is_some());
}

#[test]
fn unsafe_kind_deregistration_keeps_activation_retryable() {
    let _guard = crate::test_support::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let _cleanup = PoisonedRegistryCleanup;
    let claim = acquire_plugin_host_lease().expect("fixture host should acquire the owner");
    let owner_id = claim.owner_id();
    let context = dispatch_context();
    let mut activation = PluginHostActivation {
        active: true,
        report: PluginHostReport::default(),
        native: Some(NativePluginActivation::with_plugin_kind_for_test(
            "fixture.poisoned",
        )),
        worker: None,
        dispatch_diagnostics: attach_dispatch_diagnostics(&context).unwrap(),
        claim: Some(claim),
    };

    std::thread::spawn(|| {
        let _registry = PLUGIN_HANDLERS.write().unwrap();
        panic!("poison plugin registry for teardown test");
    })
    .join()
    .expect_err("fixture registry writer should panic");

    let error = activation
        .clear_inner()
        .expect_err("an uncertain kind deregistration must retain the activation")
        .to_string();
    assert!(error.contains("plugin registry lock poisoned"), "{error}");
    assert!(error.contains("activation owner were retained"), "{error}");
    assert!(activation.is_active());
    assert!(matches!(
        attach_dispatch_diagnostics(&context),
        Err(nemo_relay_runtime::error::FlowError::AlreadyExists(_))
    ));
    assert_eq!(
        *PLUGIN_MUTATION_OWNER.lock().unwrap(),
        PluginMutationOwner::Host(owner_id)
    );
    assert!(matches!(
        acquire_plugin_host_lease(),
        Err(crate::PluginError::Conflict(_))
    ));

    PLUGIN_HANDLERS.clear_poison();
    let retry_error = activation
        .clear_inner()
        .expect_err("the missing fixture registration should still be reported")
        .to_string();
    assert!(retry_error.contains("was not registered"), "{retry_error}");
    assert!(!activation.is_active());
    assert!(attach_dispatch_diagnostics(&context).unwrap().is_some());
    assert_eq!(
        *PLUGIN_MUTATION_OWNER.lock().unwrap(),
        PluginMutationOwner::Idle
    );
}

#[test]
fn dynamic_plugin_specs_require_unique_nonempty_input() {
    let empty = validate_dynamic_plugin_specs(&[]).unwrap_err().to_string();
    assert!(
        empty.contains("requires at least one dynamic plugin"),
        "{empty}"
    );

    let duplicate = VerifiedDynamicPluginSpec {
        plugin_id: "fixture.duplicate".into(),
        kind: DynamicPluginKind::RustDynamic,
        manifest_ref: "relay-plugin.toml".into(),
        environment_ref: None,
        config: Map::new(),
    };
    let error = validate_dynamic_plugin_specs(&[duplicate.clone(), duplicate])
        .unwrap_err()
        .to_string();
    assert!(error.contains("duplicate dynamic plugin id"), "{error}");
}

#[test]
fn plugin_error_context_preserves_each_error_class() {
    use crate::PluginError;

    let serialization = serde_json::from_str::<Json>("{").unwrap_err();
    let errors = [
        PluginError::InvalidConfig("invalid".into()),
        PluginError::Conflict("conflict".into()),
        PluginError::NotFound("missing".into()),
        PluginError::Serialization(serialization),
        PluginError::Internal("internal".into()),
        PluginError::RegistrationFailed("registration".into()),
    ];

    for error in errors {
        let message = plugin_error_context("dynamic load", error).to_string();
        assert!(message.contains("dynamic load"), "{message}");
    }
}

#[test]
fn retained_runtime_errors_include_cleanup_details_when_available() {
    let default_error = retained_runtime_error(Vec::new()).to_string();
    assert!(
        default_error.contains("teardown was incomplete"),
        "{default_error}"
    );

    let detailed_error =
        retained_runtime_error(vec!["registry remained active".into()]).to_string();
    assert!(
        detailed_error.contains("registry remained active"),
        "{detailed_error}"
    );
}

#[tokio::test]
#[allow(clippy::await_holding_lock)] // Serializes process-wide host ownership for this test.
async fn static_only_host_is_owned_conflict_checked_and_reinitializable() {
    let _guard = crate::test_support::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let _ = crate::test_close_plugin_host();

    let mut activation = PluginHostActivation::initialize_exact(crate::PluginConfig::default())
        .await
        .expect("static host should activate");
    assert!(activation.is_active());
    assert!(activation.report().dynamic_plugins.is_empty());
    crate::record_active_plugin_runtime_diagnostic(crate::RuntimeDiagnostic {
        code: "plugin.host.live_report".into(),
        component: "fixture".into(),
        field: None,
        message: "runtime diagnostic".into(),
        session_id: None,
        count: 1,
    });
    assert_eq!(
        activation.report().config.runtime_diagnostics[0].code,
        "plugin.host.live_report"
    );
    assert!(matches!(
        PluginHostActivation::initialize_exact(crate::PluginConfig::default()).await,
        Err(crate::PluginError::Conflict(_))
    ));

    activation.close().expect("static host should close");
    let mut activation = PluginHostActivation::initialize_exact(crate::PluginConfig::default())
        .await
        .expect("host lease should be reusable after close");
    activation.close().expect("reinitialized host should close");
}

#[test]
fn standalone_validation_targets_use_a_stable_tagged_wire_shape() {
    let request = PluginHostValidationRequest {
        config: crate::PluginConfig::default(),
        additional_plugins_toml: None,
        target: PluginHostValidationTarget::PluginId("fixture.plugin".into()),
    };
    let value = serde_json::to_value(request).expect("request should serialize");
    assert_eq!(value["target"], "plugin_id");
    assert_eq!(value["value"], "fixture.plugin");
}

#[test]
fn standalone_validation_defaults_an_omitted_target_to_all() {
    let request: PluginHostValidationRequest =
        serde_json::from_value(serde_json::json!({"config": {}}))
            .expect("omitted target should deserialize");
    assert_eq!(request.target, PluginHostValidationTarget::All);
}

// Exercise the same resolution/activation boundary as initialize(), but swap
// source files deterministically between those phases instead of racing threads.
#[test]
fn embedding_activation_loads_verified_bytes_after_source_replacement() {
    verified_native_activation_survives_source_swap(false);
}

#[cfg(unix)]
#[test]
fn embedding_activation_loads_verified_bytes_after_source_symlink_swap() {
    verified_native_activation_survives_source_swap(true);
}

/// Activation must use verified captured bytes even if the original library path changes.
fn verified_native_activation_survives_source_swap(symlink_swap: bool) {
    use base64::Engine;
    use ring::signature::{Ed25519KeyPair, KeyPair};
    use sha2::{Digest, Sha256};
    use std::fs;

    let _guard = crate::test_support::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let library_name = if cfg!(target_os = "windows") {
        "nemo_relay_plugin_fixture.dll"
    } else if cfg!(target_os = "macos") {
        "libnemo_relay_plugin_fixture.dylib"
    } else {
        "libnemo_relay_plugin_fixture.so"
    };
    let fixture = std::env::var_os("NEMO_RELAY_TEST_NATIVE_PLUGIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/test-plugin-fixtures/debug")
                .join(library_name)
        });
    let bytes = fs::read(&fixture).expect("run just build-test-plugin-fixtures first");
    let temp = tempfile::tempdir().unwrap();
    let library = temp.path().join(library_name);
    fs::write(&library, &bytes).unwrap();
    let key = Ed25519KeyPair::from_seed_unchecked(&[42; 32]).unwrap();
    let encode = |bytes: &[u8]| base64::engine::general_purpose::STANDARD.encode(bytes);
    fs::write(
        temp.path().join("artifact.sig"),
        encode(key.sign(&bytes).as_ref()),
    )
    .unwrap();
    let manifest_ref = temp.path().join("relay-plugin.toml");
    fs::write(
        &manifest_ref,
        format!(
            r#"
manifest_version = 1
[plugin]
id = "fixture_native"
kind = "rust_dynamic"
[compat]
relay = ">=1.1.0,<2.0"
native_api = "v1.0"
[defaults]
enabled = false
[capabilities]
items = ["plugin_native"]
[source]
artifact = {library_name:?}
[integrity]
sha256 = "sha256:{digest}"
signature = "artifact.sig"
[load]
library = {library_name:?}
"#,
            digest = Sha256::digest(&bytes)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>()
        ),
    )
    .unwrap();
    let config_path = temp.path().join("plugins.toml");
    fs::write(
        &config_path,
        format!(
            r#"
version = 1
[plugins.policy.defaults]
startup = "required"
attestation = "signature_required"
trusted_public_keys = ["ed25519:{public_key}"]
[[plugins.dynamic]]
manifest = {manifest_ref:?}
"#,
            public_key = encode(key.public_key().as_ref()),
            manifest_ref = manifest_ref.to_string_lossy()
        ),
    )
    .unwrap();
    let resolved =
        resolve_plugin_host_config(PluginConfig::default(), Some(&config_path), None).unwrap();
    let report = &resolved
        .dynamic_reports
        .iter()
        .find(|entry| entry.report.plugin_id == "fixture_native")
        .unwrap()
        .report;
    assert_eq!(
        report.status.authenticity,
        super::super::DynamicPluginCheckState::Valid,
        "{report:?}"
    );
    assert!(report.selected);

    // Supply a matching digest for the replacement, as in the reported attack.
    let replacement_bytes = b"unverified library bytes";
    let digest = |bytes: &[u8]| {
        Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    };
    let replacement_manifest = fs::read_to_string(&manifest_ref)
        .unwrap()
        .replace(&digest(&bytes), &digest(replacement_bytes));
    fs::remove_file(&manifest_ref).unwrap();
    fs::remove_file(&library).unwrap();
    if symlink_swap {
        #[cfg(unix)]
        {
            let replacement = temp.path().join("replacement-library");
            fs::write(&replacement, replacement_bytes).unwrap();
            std::os::unix::fs::symlink(replacement, &library).unwrap();
            let replacement = temp.path().join("replacement-manifest");
            fs::write(&replacement, &replacement_manifest).unwrap();
            std::os::unix::fs::symlink(replacement, &manifest_ref).unwrap();
        }
    } else {
        fs::write(&library, replacement_bytes).unwrap();
        fs::write(&manifest_ref, &replacement_manifest).unwrap();
    }
    fs::write(temp.path().join("artifact.sig"), "unverified signature").unwrap();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let (mut activation, _) = PluginHostActivation::activate_validated(
            resolved.config,
            resolved.dynamic_plugins,
            resolved.diagnostics,
            resolved.load_trust,
            resolved.native_artifacts,
            WorkerSnapshots::default(),
            nemo_relay_diagnostics::Diagnostics::process_default().clone(),
        )
        .await
        .expect("activation must load the verified fixture, without reopening source paths");
        assert!(crate::lookup_plugin("fixture_native").is_some());
        activation.close().unwrap();
        assert!(crate::lookup_plugin("fixture_native").is_none());
    });
}

#[tokio::test]
#[allow(clippy::await_holding_lock)] // Serializes process-wide host ownership for this test.
/// An optional component trust failure must leave the rest of the host usable.
async fn optional_load_time_trust_failure_skips_component_and_preserves_host() {
    use crate::dynamic::{
        DynamicPluginAttestationMode, DynamicPluginHostPolicy, DynamicPluginManifest,
        DynamicPluginStartupClass, evaluate_dynamic_plugin_host_policy,
    };
    let _guard = crate::test_support::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let _ = crate::test_close_plugin_host();
    let temp = tempfile::tempdir().unwrap();
    for kind in [DynamicPluginKind::RustDynamic, DynamicPluginKind::Worker] {
        let (compat, load) = if kind == DynamicPluginKind::RustDynamic {
            ("native_api = \"v1.0\"", "library = \"never-load.so\"")
        } else {
            (
                "worker_protocol = \"nvidia.nemo.relay.worker.v1\"",
                "runtime = \"command\"\nentrypoint = \"never-launch\"",
            )
        };
        let capability = if kind == DynamicPluginKind::RustDynamic {
            "plugin_native"
        } else {
            "plugin_worker"
        };
        let manifest = DynamicPluginManifest::parse_toml(&format!(
            r#"
manifest_version = 1
[plugin]
id = "fixture.skipped"
kind = "{kind}"
[compat]
relay = ">=1.1.0,<2.0"
{compat}
[defaults]
enabled = false
[capabilities]
items = ["{capability}"]
[source]
artifact = "missing-artifact"
[integrity]
sha256 = "sha256:0000000000000000000000000000000000000000000000000000000000000000"
[load]
{load}
"#
        ))
        .unwrap();
        let mut policy = DynamicPluginHostPolicy::default();
        policy.defaults.startup = Some(DynamicPluginStartupClass::Optional);
        policy.defaults.attestation = Some(DynamicPluginAttestationMode::IntegrityOnly);
        let context = DynamicPluginLoadTrust {
            worker_path: None,
            policy: evaluate_dynamic_plugin_host_policy(&policy, &manifest),
            manifest,
        };
        let manifest_ref = temp
            .path()
            .join("relay-plugin.toml")
            .to_string_lossy()
            .into_owned();
        let spec = VerifiedDynamicPluginSpec {
            plugin_id: "fixture.skipped".into(),
            kind,
            manifest_ref,
            environment_ref: None,
            config: Map::new(),
        };
        let (mut activation, _) = PluginHostActivation::activate_validated(
            PluginConfig::default(),
            vec![spec],
            Vec::new(),
            HashMap::from([("fixture.skipped".into(), context)]),
            Vec::new(),
            WorkerSnapshots::default(),
            nemo_relay_diagnostics::Diagnostics::process_default().clone(),
        )
        .await
        .unwrap();
        assert!(activation.is_active());
        let report = activation.report();
        assert_eq!(report.dynamic_plugins.len(), 1);
        assert!(!report.dynamic_plugins[0].selected);
        assert_eq!(
            report.dynamic_plugins[0].failure.as_ref().unwrap().code,
            "integrity_failed"
        );
        assert!(
            !report
                .config
                .diagnostics
                .iter()
                .any(|diagnostic| diagnostic.component.as_deref() == Some("fixture.skipped"))
        );
        activation.close().unwrap();
    }
}

#[cfg(feature = "__skip-implicit-config")]
#[test]
fn static_host_selects_and_closes_dispatch_diagnostics() {
    use nemo_relay_diagnostics::DiagnosticQuery;
    use nemo_relay_runtime::api::scope::{EmitMarkEventParams, event};
    use nemo_relay_runtime::api::subscriber::{
        deregister_subscriber, flush_subscribers, register_subscriber,
    };
    use std::sync::{Arc, Mutex, mpsc};
    use std::time::Duration;

    const TIMEOUT: Duration = Duration::from_secs(5);

    let _guard = crate::test_support::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let context = dispatch_context();
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let activate = |context: &Diagnostics| {
        runtime
            .block_on(initialize_with_diagnostics(
                PluginConfig::default(),
                None,
                context,
            ))
            .unwrap()
    };
    let incumbent = attach_dispatch_diagnostics(&Diagnostics::default())
        .unwrap()
        .expect("incumbent lease");
    assert!(matches!(
        runtime.block_on(initialize_with_diagnostics(
            PluginConfig::default(),
            None,
            &context
        )),
        Err(crate::PluginError::Conflict(_))
    ));
    drop(incumbent);
    let mut activation = activate(&context);
    let (started, callback_started) = mpsc::channel();
    let (release, callback_release) = mpsc::channel();
    let callback_release = Mutex::new(callback_release);
    register_subscriber(
        "dispatch-diagnostics-host-fixture",
        Arc::new(move |event| {
            if event.name() == "dispatch-during-close" {
                started.send(()).unwrap();
                callback_release
                    .lock()
                    .unwrap()
                    .recv_timeout(TIMEOUT)
                    .unwrap();
                panic!("subscriber panic during teardown");
            }
            if event.name() == "dispatch-host-diagnostic" {
                panic!("test panic in dispatch subscriber");
            }
        }),
    )
    .unwrap();
    let emit = || {
        event(
            EmitMarkEventParams::builder()
                .name("dispatch-host-diagnostic")
                .build(),
        )
        .unwrap();
        flush_subscribers().unwrap();
    };
    let snapshot = |context: &Diagnostics| {
        context
            .snapshot(&DiagnosticQuery {
                component_key: Some("runtime.event_dispatch".into()),
                ..Default::default()
            })
            .unwrap()
            .to_snapshot()
            .unwrap()
    };
    emit();
    assert_eq!(snapshot(&context).events.len(), 1);
    assert!(snapshot(&context).components[0].closed_at.is_none());

    event(
        EmitMarkEventParams::builder()
            .name("dispatch-during-close")
            .build(),
    )
    .unwrap();
    callback_started.recv_timeout(TIMEOUT).unwrap();
    let (closing, close_started) = mpsc::channel();
    let (closed, close_result) = mpsc::channel();
    let closer = std::thread::spawn(move || {
        crate::test_support::TEARDOWN_FLUSH_STARTED.set(Some(closing));
        closed.send(activation.close()).unwrap();
    });
    close_started.recv_timeout(TIMEOUT).unwrap();
    assert!(matches!(
        close_result.recv_timeout(Duration::from_millis(100)),
        Err(mpsc::RecvTimeoutError::Timeout)
    ));
    release.send(()).unwrap();
    close_result.recv_timeout(TIMEOUT).unwrap().unwrap();
    closer.join().unwrap();

    let closed = snapshot(&context);
    assert_eq!(closed.events.len(), 2);
    assert!(
        closed
            .events
            .iter()
            .all(|event| event.code() == "event_dispatch.subscriber_callback_failed")
    );
    assert!(closed.components[0].closed_at.is_some());

    let replacement = dispatch_context();
    let mut next_host = activate(&replacement);
    assert!(snapshot(&replacement).events.is_empty());
    emit();
    deregister_subscriber("dispatch-diagnostics-host-fixture").unwrap();
    assert_eq!(snapshot(&replacement).events.len(), 1);
    assert_eq!(snapshot(&context).events.len(), 2);
    next_host.close().unwrap();
}
