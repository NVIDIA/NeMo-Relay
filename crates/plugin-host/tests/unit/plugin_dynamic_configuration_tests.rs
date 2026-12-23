// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::{Map, json};

use super::*;
use crate::{
    DiagnosticLevel,
    dynamic::{DynamicPluginAttestationMode, DynamicPluginRecord, DynamicPluginStartupClass},
};

fn worker_manifest(plugin_id: &str, schema: Option<&str>) -> DynamicPluginManifest {
    let capabilities = if schema.is_some() {
        "[\"plugin_worker\", \"config_schema\"]"
    } else {
        "[\"plugin_worker\"]"
    };
    let schema = schema
        .map(|path| format!("[config_schema]\npath = {path:?}\n"))
        .unwrap_or_default();
    DynamicPluginManifest::parse_toml(&format!(
        r#"
manifest_version = 1

[plugin]
id = {plugin_id:?}
kind = "worker"

[compat]
relay = ">=1.1.0,<2.0"
worker_protocol = "nvidia.nemo.relay.worker.v1"

[defaults]
enabled = false

[capabilities]
items = {capabilities}

{schema}
[load]
runtime = "command"
entrypoint = "fixture-worker"
"#
    ))
    .unwrap()
}

fn lifecycle_record(plugin_id: &str, manifest_ref: &str) -> DynamicPluginRecord {
    let mut record = worker_manifest(plugin_id, None)
        .into_record(Some(manifest_ref.to_owned()))
        .unwrap();
    record.spec.present = true;
    record.spec.enabled = true;
    record.source.environment_ref = Some("fixture-environment".into());
    record
}

fn write_state(path: &Path, records: &[DynamicPluginRecord], schema_version: Option<u32>) {
    let mut value = json!({"records": records});
    if let Some(schema_version) = schema_version {
        value["schema_version"] = json!(schema_version);
    }
    fs::write(path, serde_json::to_vec(&value).unwrap()).unwrap();
}

#[test]
fn validation_request_deserializes_every_target_and_rejects_invalid_shapes() {
    let all: PluginHostValidationRequest = serde_json::from_value(json!({})).unwrap();
    assert_eq!(all.target, PluginHostValidationTarget::All);

    let plugin: PluginHostValidationRequest = serde_json::from_value(json!({
        "target": "plugin_id",
        "value": "fixture.plugin",
        "additional_plugins_toml": "plugins.toml"
    }))
    .unwrap();
    assert_eq!(
        plugin.target,
        PluginHostValidationTarget::PluginId("fixture.plugin".into())
    );
    assert_eq!(
        plugin.additional_plugins_toml,
        Some(PathBuf::from("plugins.toml"))
    );

    let manifest: PluginHostValidationRequest = serde_json::from_value(json!({
        "target": "manifest_path",
        "value": "relay-plugin.toml"
    }))
    .unwrap();
    assert_eq!(
        manifest.target,
        PluginHostValidationTarget::ManifestPath(PathBuf::from("relay-plugin.toml"))
    );

    for invalid in [
        json!({"target": "plugin_id"}),
        json!({"target": "manifest_path"}),
        json!({"target": "unsupported", "value": "fixture"}),
    ] {
        assert!(
            serde_json::from_value::<PluginHostValidationRequest>(invalid).is_err(),
            "invalid target must fail closed"
        );
    }
}

#[test]
fn validation_rejects_trust_failures_and_skips_optional_plugins() {
    let temp = tempfile::tempdir().unwrap();
    let artifact = temp.path().join("artifact.bin");
    fs::write(&artifact, b"dynamic plugin trust fixture").unwrap();
    let manifest = temp.path().join("relay-plugin.toml");
    fs::write(
        &manifest,
        r#"
manifest_version = 1

[plugin]
id = "fixture.trust"
kind = "worker"

[compat]
relay = ">=1.1.0,<2.0"
worker_protocol = "nvidia.nemo.relay.worker.v1"

[defaults]
enabled = false

[capabilities]
items = ["plugin_worker"]

[source]
artifact = "artifact.bin"

[integrity]
sha256 = "sha256:0000000000000000000000000000000000000000000000000000000000000000"

[load]
runtime = "command"
entrypoint = "fixture-worker"
"#,
    )
    .unwrap();
    let plugins_toml = temp.path().join("plugins.toml");
    fs::write(
        &plugins_toml,
        format!(
            r#"
version = 1

[plugins.policy.defaults]
startup = "required"
attestation = "integrity_only"

[[plugins.dynamic]]
manifest = {:?}
"#,
            manifest.display().to_string()
        ),
    )
    .unwrap();

    let report = validate(PluginConfig::default(), Some(plugins_toml.clone())).unwrap();
    assert_eq!(report.dynamic_plugins.len(), 1);
    let dynamic = &report.dynamic_plugins[0];
    assert_eq!(dynamic.plugin_id, "fixture.trust");
    assert!(!dynamic.selected);
    assert_eq!(dynamic.status.integrity, DynamicPluginCheckState::Invalid);
    assert_eq!(
        dynamic
            .failure
            .as_ref()
            .map(|failure| failure.code.as_str()),
        Some("integrity_failed")
    );

    let startup_error =
        match resolve_plugin_host_config(PluginConfig::default(), Some(&plugins_toml), None) {
            Err(error) => error.to_string(),
            Ok(_) => panic!("required trust failure must reject startup"),
        };
    assert!(startup_error.contains("failed integrity verification"));

    fs::write(
        &plugins_toml,
        format!(
            r#"
version = 1

[plugins.policy.defaults]
startup = "optional"
attestation = "integrity_only"

[[plugins.dynamic]]
manifest = {:?}
"#,
            manifest.display().to_string()
        ),
    )
    .unwrap();
    let optional_report = validate(PluginConfig::default(), Some(plugins_toml.clone())).unwrap();
    assert_eq!(optional_report.dynamic_plugins.len(), 1);
    assert!(!optional_report.dynamic_plugins[0].selected);
    assert_eq!(
        optional_report.dynamic_plugins[0]
            .failure
            .as_ref()
            .map(|failure| failure.code.as_str()),
        Some("integrity_failed")
    );
    let optional_resolved =
        resolve_plugin_host_config(PluginConfig::default(), Some(&plugins_toml), None).unwrap();
    assert!(optional_resolved.dynamic_plugins.is_empty());
    assert!(optional_resolved.load_trust.is_empty());

    let manifest_ref = fs::canonicalize(&manifest)
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let mut disabled = lifecycle_record("fixture.trust", &manifest_ref);
    disabled.spec.enabled = false;
    write_state(
        &temp.path().join(DYNAMIC_PLUGIN_STATE_FILENAME),
        &[disabled],
        Some(DYNAMIC_PLUGIN_STATE_SCHEMA_VERSION),
    );
    let disabled_report = validate(PluginConfig::default(), Some(plugins_toml)).unwrap();
    assert!(disabled_report.dynamic_plugins.is_empty());

    let targeted_report = validate_request(PluginHostValidationRequest {
        config: PluginConfig::default(),
        additional_plugins_toml: Some(temp.path().join("plugins.toml")),
        target: PluginHostValidationTarget::PluginId("fixture.trust".into()),
    })
    .unwrap();
    assert_eq!(targeted_report.dynamic_plugins.len(), 1);
    assert!(!targeted_report.dynamic_plugins[0].selected);
    assert_eq!(
        targeted_report.dynamic_plugins[0]
            .failure
            .as_ref()
            .map(|failure| failure.code.as_str()),
        Some("integrity_failed")
    );
}

#[test]
fn resolved_config_redacts_secrets_without_hiding_its_structure() {
    let sanitized = sanitize_resolved_config(json!({
        "components": [{
            "kind": "observability",
            "config": {
                "opentelemetry": {
                    "endpoints": [{
                        "endpoint": "https://user:secret@collector.example/v1/traces?token=secret#fragment",
                        "Collector_URL": "https://user:secret@collector.example/v1/logs?token=secret#fragment",
                        "headers": {"authorization": "Bearer secret"},
                        "header_env": {"x-api-key": "OTEL_API_KEY"},
                        "credentials": {
                            "username": "collector",
                            "password": "secret",
                            "scopes": ["traces", {"name": "logs"}]
                        }
                    }]
                },
                "nested": {"api_token": "secret"}
            }
        }]
    }));

    assert_eq!(
        sanitized,
        json!({
            "components": [{
                "kind": "observability",
                "config": {
                    "opentelemetry": {
                        "endpoints": [{
                            "endpoint": "https://collector.example/v1/traces",
                            "Collector_URL": "https://collector.example/v1/logs",
                            "headers": {"authorization": "[REDACTED]"},
                            "header_env": {"x-api-key": "OTEL_API_KEY"},
                            "credentials": {
                                "username": "[REDACTED]",
                                "password": "[REDACTED]",
                                "scopes": ["[REDACTED]", {"name": "[REDACTED]"}]
                            }
                        }]
                    },
                    "nested": {"api_token": "[REDACTED]"}
                }
            }]
        })
    );
}

#[test]
fn plugin_host_report_redacts_opaque_dynamic_plugin_config() {
    let temp = tempfile::tempdir().unwrap();
    let manifest_path = temp.path().join("relay-plugin.toml");
    fs::write(
        &manifest_path,
        r#"
manifest_version = 1

[plugin]
id = "fixture.opaque-config"
kind = "worker"

[compat]
relay = ">=1.1.0,<2.0"
worker_protocol = "nvidia.nemo.relay.worker.v1"

[defaults]
enabled = false

[capabilities]
items = ["plugin_worker"]

[load]
runtime = "command"
entrypoint = "fixture-worker"
"#,
    )
    .unwrap();
    let config_path = temp.path().join("plugins.toml");
    fs::write(
        &config_path,
        format!(
            r#"
version = 1

[[plugins.dynamic]]
manifest = {:?}

[plugins.dynamic.config]
access_key = "access-secret"
private_key = "private-secret"
auth = "auth-secret"
dsn = "https://user:password@collector.example?token=secret"

[plugins.dynamic.config.nested]
arbitrary_secret = "nested-secret"
"#,
            manifest_path.display().to_string()
        ),
    )
    .unwrap();

    let report = validate(PluginConfig::default(), Some(config_path)).unwrap();

    assert_eq!(
        report.resolved_config["plugins"]["dynamic"][0]["config"],
        json!({
            "access_key": "[REDACTED]",
            "private_key": "[REDACTED]",
            "auth": "[REDACTED]",
            "dsn": "[REDACTED]",
            "nested": {"arbitrary_secret": "[REDACTED]"}
        })
    );
}

#[test]
fn dynamic_plugin_declarations_layer_by_id_with_higher_source_replacing_config() {
    let temp = tempfile::tempdir().unwrap();
    let user_manifest = temp.path().join("user-relay-plugin.toml");
    let system_manifest = temp.path().join("system-relay-plugin.toml");
    fs::write(
        &user_manifest,
        r#"
manifest_version = 1

[plugin]
id = "fixture.layered"
kind = "worker"

[compat]
relay = ">=0.11.0,<1.0"
worker_protocol = "nvidia.nemo.relay.worker.v1"

[defaults]
enabled = false

[capabilities]
items = ["plugin_worker"]

[load]
runtime = "command"
entrypoint = "user-worker"
"#,
    )
    .unwrap();
    fs::write(
        &system_manifest,
        r#"
manifest_version = 1

[plugin]
id = "fixture.layered"
kind = "worker"

[compat]
relay = ">=1.1.0,<2.0"
worker_protocol = "nvidia.nemo.relay.worker.v1"

[defaults]
enabled = false

[capabilities]
items = ["plugin_worker"]

[load]
runtime = "command"
entrypoint = "system-worker"
"#,
    )
    .unwrap();
    let user_source = temp.path().join("user-plugins.toml");
    let system_source = temp.path().join("system-plugins.toml");
    let files = vec![
        PluginFileDocument {
            source: user_source,
            value: Json::Null,
            file: PluginFile {
                plugins: PluginFilePlugins {
                    dynamic: vec![FileDynamicPlugin {
                        managed: false,
                        manifest: user_manifest.display().to_string(),
                        config: json!({"source": "user", "timeout": 5})
                            .as_object()
                            .unwrap()
                            .clone(),
                    }],
                    policy: None,
                },
            },
        },
        PluginFileDocument {
            source: system_source.clone(),
            value: Json::Null,
            file: PluginFile {
                plugins: PluginFilePlugins {
                    dynamic: vec![FileDynamicPlugin {
                        managed: false,
                        manifest: system_manifest.display().to_string(),
                        config: json!({"source": "system", "items": ["system"]})
                            .as_object()
                            .unwrap()
                            .clone(),
                    }],
                    policy: None,
                },
            },
        },
    ];

    let (_, _, declarations) = resolve_dynamic_plugin_declarations(files).unwrap();

    assert_eq!(declarations.len(), 1);
    assert_eq!(declarations[0].source, system_source);
    assert_eq!(
        declarations[0].declared.manifest,
        system_manifest.display().to_string()
    );
    assert_eq!(
        declarations[0].declared.config,
        json!({"source": "system", "items": ["system"]})
            .as_object()
            .unwrap()
            .clone()
    );
}

#[test]
fn worker_path_overrides_merge_field_by_field_across_files() {
    let temp = tempfile::tempdir().unwrap();
    let lower = temp.path().join("lower.toml");
    let upper = temp.path().join("upper.toml");
    let last = temp.path().join("last.toml");
    let root = if cfg!(windows) { "C:/relay" } else { "/relay" };
    let first = format!("{root}/one");
    let second = format!("{root}/two");
    let replacement = format!("{root}/replacement");
    let manifest = worker_manifest("fixture.layered", None);
    fs::write(
        &lower,
        format!(
            "[plugins.policy.overrides.'fixture.layered']\nstartup = 'optional'\nworker_path = [{first:?}, {second:?}]"
        ),
    )
    .unwrap();
    fs::write(
        &upper,
        "[plugins.policy.overrides.'fixture.layered']\nstartup = 'required'",
    )
    .unwrap();
    fs::write(
        &last,
        format!("[plugins.policy.overrides.'fixture.layered']\nworker_path = [{replacement:?}]"),
    )
    .unwrap();

    let (files, _) = read_plugin_files(&[lower.clone(), upper.clone()], None).unwrap();
    let (trust, paths, _) = resolve_dynamic_plugin_declarations(files).unwrap();
    assert_eq!(
        paths.for_manifest(&manifest),
        Some([first, second].as_slice())
    );
    assert_eq!(
        evaluate_dynamic_plugin_host_policy(&trust, &manifest).startup_class,
        DynamicPluginStartupClass::Required
    );

    let (files, _) = read_plugin_files(&[lower, upper, last], None).unwrap();
    let (trust, paths, _) = resolve_dynamic_plugin_declarations(files).unwrap();
    assert_eq!(
        paths.for_manifest(&manifest),
        Some([replacement].as_slice())
    );
    assert_eq!(
        evaluate_dynamic_plugin_host_policy(&trust, &manifest).startup_class,
        DynamicPluginStartupClass::Required
    );
}

#[test]
fn relay_compatibility_respects_lifecycle_selection_and_startup_policy() {
    use sha2::{Digest, Sha256};

    let temp = tempfile::tempdir().unwrap();
    let bytes = b"release compatibility fixture";
    fs::write(temp.path().join("artifact.bin"), bytes).unwrap();
    let digest = format!(
        "sha256:{}",
        Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    );
    let manifest_path = temp.path().join("relay-plugin.toml");
    let plugins_toml = temp.path().join("plugins.toml");
    let state_path = temp.path().join(DYNAMIC_PLUGIN_STATE_FILENAME);

    for kind in ["rust_dynamic", "worker"] {
        write_trust_failure_manifest(&manifest_path, &digest, kind, "missing_signature");
        let (manifest, manifest_ref) =
            DynamicPluginManifest::load_from_path(&manifest_path).unwrap();
        let mut record = manifest.into_record(Some(manifest_ref)).unwrap();
        let source = fs::read_to_string(&manifest_path).unwrap();
        fs::write(
            &manifest_path,
            source.replace(">=1.1.0,<2.0", ">=0.11.0,<1.0"),
        )
        .unwrap();

        for startup in ["required", "optional"] {
            fs::write(&plugins_toml, format!(
                "[plugins.policy.defaults]\nstartup = {startup:?}\nattestation = \"integrity_only\"\n[[plugins.dynamic]]\nmanifest = \"relay-plugin.toml\"\n"
            )).unwrap();
            for enabled in [false, true] {
                record.spec.enabled = enabled;
                write_state(
                    &state_path,
                    &[record.clone()],
                    Some(DYNAMIC_PLUGIN_STATE_SCHEMA_VERSION),
                );
                let report = validate(PluginConfig::default(), Some(plugins_toml.clone())).unwrap();
                assert_eq!(report.dynamic_plugins.len(), usize::from(enabled));
                if enabled {
                    let plugin = &report.dynamic_plugins[0];
                    assert!(!plugin.selected);
                    assert_eq!(
                        plugin.status.compatibility,
                        DynamicPluginCheckState::Invalid
                    );
                    let failure = plugin.failure.as_ref().unwrap();
                    assert_eq!(failure.code, "compatibility_failed");
                    assert!(failure.message.contains("fixture.trust"));
                    assert!(failure.message.contains(">=0.11.0,<1.0"));
                }
                let resolved =
                    resolve_plugin_host_config(PluginConfig::default(), Some(&plugins_toml), None);
                if enabled && startup == "required" {
                    assert!(
                        resolved
                            .err()
                            .expect("required plugin must block startup")
                            .to_string()
                            .contains("requires relay")
                    );
                } else {
                    assert!(
                        resolved
                            .expect("disabled or optional plugin must not block startup")
                            .dynamic_plugins
                            .is_empty()
                    );
                }
            }
        }

        record.spec.enabled = false;
        write_state(
            &state_path,
            &[record],
            Some(DYNAMIC_PLUGIN_STATE_SCHEMA_VERSION),
        );
        for target in [
            PluginHostValidationTarget::PluginId("fixture.trust".into()),
            PluginHostValidationTarget::ManifestPath(manifest_path.clone()),
        ] {
            let report = validate_request(PluginHostValidationRequest {
                config: PluginConfig::default(),
                additional_plugins_toml: Some(plugins_toml.clone()),
                target,
            })
            .unwrap();
            assert_eq!(report.dynamic_plugins.len(), 1);
            assert_eq!(
                report.dynamic_plugins[0].status.compatibility,
                DynamicPluginCheckState::Invalid
            );
        }
    }
}

#[test]
fn lifecycle_state_selection_covers_absent_disabled_and_enabled_records() {
    let temp = tempfile::tempdir().unwrap();
    let plugins_toml = temp.path().join("plugins.toml");
    let state_path = temp.path().join(DYNAMIC_PLUGIN_STATE_FILENAME);
    let manifest_ref = temp.path().join("relay-plugin.toml");
    let manifest_ref = manifest_ref.to_string_lossy().into_owned();

    assert!(
        state_for_plugin(&plugins_toml, &manifest_ref, "fixture.plugin")
            .unwrap()
            .is_none()
    );

    write_state(&state_path, &[], None);
    let missing = state_for_plugin(&plugins_toml, &manifest_ref, "fixture.plugin")
        .unwrap()
        .unwrap();
    assert!(!missing.selected);
    assert!(missing.environment_ref.is_none());

    let mut record = lifecycle_record("fixture.plugin", &manifest_ref);
    write_state(&state_path, &[record.clone()], Some(1));
    let enabled = state_for_plugin(&plugins_toml, &manifest_ref, "fixture.plugin")
        .unwrap()
        .unwrap();
    assert!(enabled.selected);
    assert_eq!(
        enabled.environment_ref.as_deref(),
        Some("fixture-environment")
    );

    record.spec.enabled = false;
    write_state(&state_path, &[record.clone()], Some(1));
    assert!(
        !state_for_plugin(&plugins_toml, &manifest_ref, "fixture.plugin")
            .unwrap()
            .unwrap()
            .selected
    );

    record.spec.enabled = true;
    record.spec.present = false;
    write_state(&state_path, &[record], Some(1));
    assert!(
        !state_for_plugin(&plugins_toml, &manifest_ref, "fixture.plugin")
            .unwrap()
            .unwrap()
            .selected
    );
}

#[test]
fn lifecycle_state_selection_rejects_malformed_ambiguous_and_mismatched_state() {
    let temp = tempfile::tempdir().unwrap();
    let plugins_toml = temp.path().join("plugins.toml");
    let state_path = temp.path().join(DYNAMIC_PLUGIN_STATE_FILENAME);
    let manifest_ref = temp.path().join("relay-plugin.toml");
    let manifest_ref = manifest_ref.to_string_lossy().into_owned();

    fs::write(&state_path, "{").unwrap();
    let malformed = state_for_plugin(&plugins_toml, &manifest_ref, "fixture.plugin")
        .err()
        .expect("malformed state must fail")
        .to_string();
    assert!(malformed.contains("invalid dynamic plugin lifecycle state"));

    write_state(&state_path, &[], Some(2));
    let version = state_for_plugin(&plugins_toml, &manifest_ref, "fixture.plugin")
        .err()
        .expect("unsupported state version must fail")
        .to_string();
    assert!(version.contains("unsupported dynamic plugin lifecycle schema_version"));

    let record = lifecycle_record("fixture.plugin", &manifest_ref);
    write_state(&state_path, &[record.clone(), record], Some(1));
    let duplicate = state_for_plugin(&plugins_toml, &manifest_ref, "fixture.plugin")
        .err()
        .expect("duplicate state records must fail")
        .to_string();
    assert!(duplicate.contains("duplicate record"));

    let mismatch = lifecycle_record("fixture.plugin", "different-manifest.toml");
    write_state(&state_path, &[mismatch], Some(1));
    let error = state_for_plugin(&plugins_toml, &manifest_ref, "fixture.plugin")
        .err()
        .expect("manifest identity mismatch must fail")
        .to_string();
    assert!(error.contains("manifest identity mismatch"));
}

#[test]
fn policy_and_utf8_file_loading_fail_closed_with_secure_defaults() {
    let temp = tempfile::tempdir().unwrap();
    let missing = temp.path().join("missing.toml");
    let resolved =
        resolve_plugin_host_config_inner(PluginConfig::default(), Some(&missing), false, None)
            .unwrap();
    assert!(resolved.diagnostics.iter().any(|diagnostic| {
        diagnostic.level == DiagnosticLevel::Warning
            && diagnostic.code == "plugin.configuration_file_missing"
            && diagnostic.field.as_deref() == Some("additional_plugins_toml")
            && diagnostic.message.contains(&missing.display().to_string())
    }));
    let policy = resolved.policy;
    assert_eq!(
        policy.defaults.startup,
        Some(DynamicPluginStartupClass::Required)
    );
    assert_eq!(
        policy.defaults.attestation,
        Some(DynamicPluginAttestationMode::SignatureRequired)
    );

    let plugins_toml = temp.path().join("plugins.toml");
    fs::write(
        &plugins_toml,
        r#"
[plugins.policy.defaults]
allowed = true
startup = "optional"
attestation = "integrity_only"
"#,
    )
    .unwrap();
    let policy =
        resolve_plugin_host_config_inner(PluginConfig::default(), Some(&plugins_toml), false, None)
            .unwrap()
            .policy;
    assert_eq!(policy.defaults.allowed, Some(true));
    assert_eq!(
        policy.defaults.startup,
        Some(DynamicPluginStartupClass::Optional)
    );
    assert_eq!(
        policy.defaults.attestation,
        Some(DynamicPluginAttestationMode::IntegrityOnly)
    );

    fs::write(&plugins_toml, "{").unwrap();
    assert!(
        resolve_plugin_host_config_inner(PluginConfig::default(), Some(&plugins_toml), false, None)
            .is_err()
    );

    fs::write(&plugins_toml, [0xff, 0xfe]).unwrap();
    let utf8 = read_utf8_plugin_file(&plugins_toml)
        .unwrap_err()
        .to_string();
    assert!(utf8.contains("is not UTF-8"), "{utf8}");

    let directory = read_utf8_plugin_file(temp.path()).unwrap_err().to_string();
    assert!(directory.contains("failed to read"), "{directory}");
}

#[test]
fn plugin_file_loading_skips_only_missing_paths() {
    let temp = tempfile::tempdir().unwrap();
    let missing = temp.path().join("missing.toml");
    let (files, diagnostics) = read_plugin_files(std::slice::from_ref(&missing), None).unwrap();
    assert!(files.is_empty());
    assert!(diagnostics.is_empty());

    let (files, diagnostics) =
        read_plugin_files(std::slice::from_ref(&missing), Some(&missing)).unwrap();
    assert!(files.is_empty());
    assert_eq!(diagnostics.len(), 1);
    let diagnostic = &diagnostics[0];
    assert_eq!(diagnostic.level, DiagnosticLevel::Warning);
    assert_eq!(diagnostic.code, "plugin.configuration_file_missing");
    assert_eq!(diagnostic.component, None);
    assert_eq!(diagnostic.field.as_deref(), Some("additional_plugins_toml"));
    assert!(diagnostic.message.contains(&missing.display().to_string()));

    let error = plugin_file_is_present(
        &missing,
        Err(std::io::Error::new(
            std::io::ErrorKind::PermissionDenied,
            "access denied",
        )),
    )
    .expect_err("non-missing inspection errors must fail closed");
    assert!(
        matches!(error, PluginError::InvalidConfig(_)),
        "unexpected error: {error}"
    );
    assert!(
        error
            .to_string()
            .contains("failed to inspect plugin configuration"),
        "{error}"
    );
}

#[cfg(unix)]
#[test]
/// Follows configuration aliases without changing relative manifest resolution or diagnostics.
fn plugin_file_loading_follows_symlinks_and_preserves_source_paths() {
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().unwrap();
    let owned = temp.path().join("owned");
    let mounted = temp.path().join("mounted");
    fs::create_dir_all(&owned).unwrap();
    fs::create_dir_all(&mounted).unwrap();
    let target = owned.join("plugins.toml");
    fs::write(&target, "version = 1\n").unwrap();
    let link = mounted.join("plugins.toml");
    symlink("../owned/plugins.toml", &link).unwrap();

    let (files, diagnostics) = read_plugin_files(std::slice::from_ref(&link), Some(&link)).unwrap();
    assert!(diagnostics.is_empty());
    assert_eq!(files.len(), 1);
    assert_eq!(files[0].source, link);
    assert_eq!(files[0].value["version"], 1);
    assert_eq!(
        resolve_manifest_path(&files[0].source, "relay-plugin.toml"),
        mounted.join("relay-plugin.toml")
    );

    fs::write(&target, "[[invalid").unwrap();
    let error = read_plugin_files(std::slice::from_ref(&link), Some(&link))
        .err()
        .unwrap()
        .to_string();
    assert!(error.contains("invalid plugin TOML"), "{error}");
    assert!(error.contains(&link.display().to_string()), "{error}");
}

#[cfg(unix)]
#[test]
/// Rejects configuration aliases whose targets are missing or are not regular files.
fn plugin_file_loading_rejects_broken_and_nonregular_symlink_targets() {
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().unwrap();
    for target in [temp.path().join("missing.toml"), temp.path().to_path_buf()] {
        let link = temp.path().join("plugins.toml");
        symlink(target, &link).unwrap();
        let error = read_plugin_files(std::slice::from_ref(&link), Some(&link))
            .err()
            .unwrap()
            .to_string();
        assert!(error.contains("failed to read"), "{error}");
        assert!(error.contains(&link.display().to_string()), "{error}");
        fs::remove_file(link).unwrap();
    }
}

#[test]
fn static_plugin_policy_does_not_override_dynamic_attestation_policy() {
    let temp = tempfile::tempdir().unwrap();
    let plugins_toml = temp.path().join("plugins.toml");
    fs::write(
        &plugins_toml,
        r#"
[plugins.policy.defaults]
attestation = "integrity_only"
"#,
    )
    .unwrap();
    let programmatic = PluginConfig {
        policy: crate::ConfigPolicy {
            unsupported_value: crate::UnsupportedBehavior::Ignore,
            ..crate::ConfigPolicy::default()
        },
        ..PluginConfig::default()
    };

    let resolved = resolve_plugin_host_config_inner(programmatic, Some(&plugins_toml), false, None)
        .expect("static and dynamic policies should resolve independently");

    assert_eq!(
        resolved.config.policy.unsupported_value,
        crate::UnsupportedBehavior::Ignore
    );
    assert_eq!(
        resolved.policy.defaults.attestation,
        Some(DynamicPluginAttestationMode::IntegrityOnly)
    );
}

#[test]
fn manifest_paths_and_validation_reports_preserve_fail_closed_selection() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("config/plugins.toml");
    let relative = resolve_manifest_path(&source, "plugins/relay-plugin.toml");
    assert_eq!(
        relative,
        temp.path().join("config/plugins/relay-plugin.toml")
    );
    let absolute = temp.path().join("absolute/relay-plugin.toml");
    assert_eq!(
        resolve_manifest_path(&source, absolute.to_string_lossy().as_ref()),
        absolute
    );

    let manifest = worker_manifest("fixture.invalid", Some("missing.schema.json"));
    let mut policy = DynamicPluginHostPolicy::default();
    policy.apply_secure_defaults();
    let evaluated_policy = evaluate_dynamic_plugin_host_policy(&policy, &manifest);
    let report = validate_declaration(
        &manifest,
        temp.path()
            .join("relay-plugin.toml")
            .to_string_lossy()
            .into_owned(),
        true,
        &Map::new(),
        &evaluated_policy,
    );
    assert!(!report.selected);
    assert_eq!(report.status.manifest, DynamicPluginCheckState::Invalid);
    assert!(report.failure.is_some());
}

#[test]
fn root_schema_references_keep_valid_plugins_selected() {
    use crate::dynamic::{DynamicPluginManifestIntegrity, DynamicPluginManifestSource};
    use sha2::{Digest, Sha256};

    let temp = tempfile::tempdir().unwrap();
    let artifact = b"root schema reference fixture";
    let digest = Sha256::digest(artifact)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    fs::write(temp.path().join("artifact.bin"), artifact).unwrap();
    let schemas = [
        br##"{
            "$ref": "#/$defs/alias",
            "$defs": {
                "alias": {"$ref": "#settings"},
                "settings": {
                    "$anchor": "settings",
                    "type": "object",
                    "$ref": "#/$defs/port"
                },
                "port": {
                    "required": ["port"],
                    "properties": {"port": {"type": "integer"}}
                }
            }
        }"##
        .as_slice(),
        br##"{
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "$ref": "#/definitions/settings",
            "definitions": {
                "settings": {
                    "required": ["port"],
                    "properties": {"port": {"type": "integer"}}
                }
            }
        }"##,
    ];
    let mut manifest = worker_manifest("fixture.root-reference", Some("settings.schema.json"));
    manifest.source = Some(DynamicPluginManifestSource {
        artifact: Some("artifact.bin".into()),
        ..Default::default()
    });
    manifest.integrity = Some(DynamicPluginManifestIntegrity {
        sha256: Some(format!("sha256:{digest}")),
        ..Default::default()
    });
    let mut policy = DynamicPluginHostPolicy::default();
    policy.defaults.attestation = Some(DynamicPluginAttestationMode::IntegrityOnly);
    let policy = evaluate_dynamic_plugin_host_policy(&policy, &manifest);
    let manifest_ref = temp.path().join("relay-plugin.toml").display().to_string();
    for schema in schemas {
        fs::write(temp.path().join("settings.schema.json"), schema).unwrap();
        let report = validate_declaration(
            &manifest,
            manifest_ref.clone(),
            true,
            &Map::from_iter([("port".into(), json!(8080))]),
            &policy,
        );
        assert!(report.selected, "{:?}", report.failure);
        assert!(report.failure.is_none());
        let invalid =
            validate_declaration(&manifest, manifest_ref.clone(), true, &Map::new(), &policy);
        assert!(!invalid.selected);
        let failure = invalid.failure.unwrap();
        assert_eq!(failure.code, "config_schema_failed");
        assert!(failure.message.contains("required property"), "{failure:?}");
    }
}

#[test]
fn trust_failures_disqualify_both_runtime_kinds_under_each_startup_class() {
    use sha2::{Digest, Sha256};
    let temp = tempfile::tempdir().unwrap();
    let bytes = b"trust fixture that must never execute";
    fs::write(temp.path().join("artifact.bin"), bytes).unwrap();
    let digest = format!(
        "sha256:{}",
        Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    );
    fs::write(temp.path().join("artifact.sig"), "invalid-signature").unwrap();
    let manifest_path = temp.path().join("relay-plugin.toml");
    let plugins_toml = temp.path().join("plugins.toml");
    for kind in ["rust_dynamic", "worker"] {
        for startup in ["optional", "required"] {
            for failure in [
                "missing_digest",
                "digest_mismatch",
                "missing_signature",
                "invalid_signature",
            ] {
                write_trust_failure_manifest(&manifest_path, &digest, kind, failure);
                fs::write(
                    &plugins_toml,
                    format!(
                        r#"
[plugins.policy.defaults]
startup = {startup:?}
attestation = "signature_required"
trusted_public_keys = ["ed25519:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA="]
[[plugins.dynamic]]
manifest = "relay-plugin.toml"
"#
                    ),
                )
                .unwrap();
                let report = validate(PluginConfig::default(), Some(plugins_toml.clone())).unwrap();
                let dynamic = &report.dynamic_plugins[0];
                assert!(!dynamic.selected, "{kind}/{startup}/{failure}");
                let code = if failure.starts_with("missing_digest") || failure == "digest_mismatch"
                {
                    "integrity_failed"
                } else {
                    "attestation_failed"
                };
                assert_eq!(
                    dynamic.failure.as_ref().unwrap().code,
                    code,
                    "{kind}/{startup}/{failure}"
                );
                let baseline =
                    resolve_plugin_host_config(PluginConfig::default(), Some(&plugins_toml), None);
                let context = configuration_diagnostic_context();
                let observed = resolve_plugin_host_config(
                    PluginConfig::default(),
                    Some(&plugins_toml),
                    Some(&context),
                );
                match (baseline, observed) {
                    (Ok(baseline), Ok(observed)) => {
                        assert_eq!(startup, "optional");
                        assert!(baseline.dynamic_plugins.is_empty());
                        assert!(observed.dynamic_plugins.is_empty());
                        assert_eq!(observed.dynamic_reports.len(), 1);
                        assert_eq!(
                            serde_json::to_value(&observed.dynamic_reports[0].report).unwrap(),
                            serde_json::to_value(&baseline.dynamic_reports[0].report).unwrap(),
                        );
                        assert_eq!(
                            serde_json::to_value(&observed.dynamic_reports[0].report).unwrap(),
                            serde_json::to_value(dynamic).unwrap(),
                        );
                    }
                    (Err(baseline), Err(observed)) => {
                        assert_eq!(startup, "required");
                        assert_eq!(observed.to_string(), baseline.to_string());
                    }
                    _ => panic!("diagnostics changed resolution for {kind}/{startup}/{failure}"),
                }
                assert_trust_failure_evidence(&context, kind, startup, failure);
            }
        }
    }
}

fn artifact_digest(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    let hex: String = Sha256::digest(bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    format!("sha256:{hex}")
}

#[test]
#[cfg(unix)]
fn python_registry_rejects_disguised_directory_symlinks() {
    use crate::managed_environment::{
        MANAGED_ENVIRONMENTS_DIR, managed_environment_name, matches_registry,
    };
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let config = root.join("plugins.toml");
    let id = "fixture.python";
    let managed = root.join(MANAGED_ENVIRONMENTS_DIR);
    let environment = managed.join(managed_environment_name(id));
    fs::create_dir_all(&environment).unwrap();
    assert!(matches_registry(&config, id, &environment));
    let target = root.join("elsewhere");
    fs::rename(&environment, &target).unwrap();
    symlink(&target, &environment).unwrap();
    for suffix in ["", "/", "/."] {
        let path = PathBuf::from(format!("{}{suffix}", environment.display()));
        assert!(!matches_registry(&config, id, &path), "{}", path.display());
    }
    fs::remove_file(&environment).unwrap();
    fs::rename(&target, &environment).unwrap();
    fs::rename(&managed, &target).unwrap();
    symlink(&target, &managed).unwrap();
    assert!(!matches_registry(&config, id, &environment));
}

#[test]
fn approved_python_preflight_rejects_missing_attestation_without_provisioning() {
    use crate::managed_environment::{MANAGED_ENVIRONMENTS_DIR, managed_environment_name};

    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let id = "fixture.python";
    let source = b"def main(): pass";
    fs::write(root.join("worker.py"), source).unwrap();
    let digest = artifact_digest(source);
    let mut manifest = worker_manifest(id, None);
    let crate::DynamicPluginManifestLoad::Worker(load) = &mut manifest.load else {
        unreachable!()
    };
    load.runtime = Some(crate::WorkerRuntime::Python);
    load.entrypoint = Some("worker:main".into());
    manifest.source = Some(crate::DynamicPluginManifestSource {
        artifact: Some("worker.py".into()),
        manifest_root: Some(".".into()),
    });
    manifest.integrity = Some(crate::DynamicPluginManifestIntegrity {
        sha256: Some(digest.clone()),
        ..Default::default()
    });
    let path = root.join("relay-plugin.toml");
    fs::write(&path, toml::to_string(&manifest).unwrap()).unwrap();
    let config = root.join("plugins.toml");
    fs::write(&config, format!(
        "[[plugins.dynamic]]\nmanifest = \"relay-plugin.toml\"\nmanaged = true\n[plugins.policy.overrides.{id:?}]\nattestation = \"signature_if_present\"\nartifact_sha256 = {digest:?}\n"
    )).unwrap();
    let environment = root
        .join(MANAGED_ENVIRONMENTS_DIR)
        .join(managed_environment_name(id));
    fs::create_dir_all(&environment).unwrap();
    let mut record = manifest
        .into_record(Some(path.canonicalize().unwrap().display().to_string()))
        .unwrap();
    record.spec.present = true;
    record.spec.enabled = true;
    record.source.environment_ref = Some(environment.display().to_string());
    write_state(&root.join(DYNAMIC_PLUGIN_STATE_FILENAME), &[record], None);

    let report = validate(PluginConfig::default(), Some(config)).unwrap();
    let [worker] = report.dynamic_plugins.as_slice() else {
        panic!("expected one worker")
    };
    assert!(!worker.selected);
    assert_eq!(worker.status.integrity, DynamicPluginCheckState::Valid);
    assert_eq!(worker.status.environment, DynamicPluginCheckState::Invalid);
    assert_eq!(worker.failure.as_ref().unwrap().code, "environment_failed");
    assert_eq!(fs::read_dir(environment).unwrap().count(), 0);
}

#[test]
fn managed_declaration_requires_enabled_lifecycle_state() {
    let temp = tempfile::tempdir().unwrap();
    let artifact = b"fixture worker bytes";
    let digest = artifact_digest(artifact);
    fs::write(temp.path().join("artifact.bin"), artifact).unwrap();
    let manifest = temp.path().join("relay-plugin.toml");
    write_trust_failure_manifest(&manifest, &digest, "worker", "missing_signature");
    let manifest_ref = fs::canonicalize(&manifest)
        .unwrap()
        .to_string_lossy()
        .into_owned();
    let config = temp.path().join("plugins.toml");
    fs::write(
        &config,
        format!(
            "[[plugins.dynamic]]\nmanifest = \"relay-plugin.toml\"\nmanaged = true\n[plugins.policy.overrides.\"fixture.trust\"]\nattestation = \"signature_if_present\"\nartifact_sha256 = {digest:?}\n"
        ),
    )
    .unwrap();
    let resolve =
        || resolve_plugin_host_config(PluginConfig::default(), Some(&config), None).unwrap();
    assert!(resolve().dynamic_plugins.is_empty());

    let state_path = temp.path().join(DYNAMIC_PLUGIN_STATE_FILENAME);
    let mut disabled = lifecycle_record("fixture.trust", &manifest_ref);
    disabled.spec.enabled = false;
    write_state(&state_path, &[disabled.clone()], None);
    assert!(resolve().dynamic_plugins.is_empty());

    disabled.spec.enabled = true;
    write_state(&state_path, &[disabled], None);
    assert_eq!(resolve().dynamic_plugins.len(), 1);
}

#[test]
fn embedding_host_enforces_artifact_approval_for_overrides_and_id_rules() {
    use sha2::{Digest, Sha256};

    let temp = tempfile::tempdir().unwrap();
    let artifact = b"approved fixture that must never execute";
    let digest = format!(
        "sha256:{}",
        Sha256::digest(artifact)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    );
    fs::write(temp.path().join("artifact.bin"), artifact).unwrap();
    let manifest = temp.path().join("relay-plugin.toml");
    let config = temp.path().join("plugins.toml");
    for kind in ["rust_dynamic", "worker"] {
        write_trust_failure_manifest(&manifest, &digest, kind, "missing_signature");
        for (rule, attestation) in [
            (
                "[plugins.policy.overrides.\"fixture.trust\"]",
                "integrity_only",
            ),
            (
                "[[plugins.policy.rules]]\nmatch_plugin_id = \"fixture.trust\"",
                "signature_if_present",
            ),
        ] {
            let declaration = "[[plugins.dynamic]]\nmanifest = \"relay-plugin.toml\"\n";
            let policy = format!("{declaration}{rule}\nattestation = {attestation:?}\n");
            for (pin, failure) in [
                (
                    String::new(),
                    Some("requires a verified signature or an approved artifact_sha256"),
                ),
                (format!("artifact_sha256 = {digest:?}\n"), None),
                (
                    format!("artifact_sha256 = \"sha256:{}\"\n", "0".repeat(64)),
                    Some("does not match artifact_sha256"),
                ),
            ] {
                fs::write(&config, format!("{policy}{pin}")).unwrap();
                let report = validate(PluginConfig::default(), Some(config.clone())).unwrap();
                let plugin = &report.dynamic_plugins[0];
                assert_eq!(plugin.selected, failure.is_none());
                if let Some(message) = failure {
                    let fault = plugin.failure.as_ref().unwrap();
                    assert_eq!(fault.code, "attestation_failed");
                    assert!(fault.message.contains(message), "{}", fault.message);
                }
            }
        }
    }
}

fn write_trust_failure_manifest(manifest_path: &Path, digest: &str, kind: &str, failure: &str) {
    let compatibility = if kind == "rust_dynamic" {
        "native_api = \"v1.0\""
    } else {
        "worker_protocol = \"nvidia.nemo.relay.worker.v1\""
    };
    let load = if kind == "rust_dynamic" {
        "library = \"artifact.bin\""
    } else {
        "runtime = \"command\"\nentrypoint = \"artifact.bin\""
    };
    let capability = if kind == "rust_dynamic" {
        "plugin_native"
    } else {
        "plugin_worker"
    };
    let integrity = match failure {
        "missing_digest" => String::new(),
        "digest_mismatch" => format!(
            "[integrity]\nsha256 = {:?}\n",
            format!("sha256:{}", "0".repeat(64))
        ),
        "missing_signature" => format!("[integrity]\nsha256 = {digest:?}\n"),
        _ => {
            format!("[integrity]\nsha256 = {digest:?}\nsignature = \"artifact.sig\"\n")
        }
    };
    fs::write(
        manifest_path,
        format!(
            r#"
manifest_version = 1
[plugin]
id = "fixture.trust"
kind = {kind:?}
[compat]
relay = ">=1.1.0,<2.0"
{compatibility}
[defaults]
enabled = false
[capabilities]
items = ["{capability}"]
[source]
artifact = "artifact.bin"
[load]
{load}
{integrity}
"#
        ),
    )
    .unwrap();
}

fn assert_trust_failure_evidence(
    context: &nemo_relay_diagnostics::Diagnostics,
    kind: &str,
    startup: &str,
    failure: &str,
) {
    // Required failures return early, but their evidence must survive
    // in the process-owned context just as optional exclusions do.
    let snapshot = context
        .snapshot(&nemo_relay_diagnostics::DiagnosticQuery::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    assert_eq!(snapshot.events.len(), 1, "{kind}/{startup}/{failure}");
    assert_eq!(snapshot.components.len(), 1);
    assert_eq!(snapshot.lifetime.totals.failures_total.value.get(), 1);
    assert_eq!(snapshot.lifetime.totals.successes_total.value.get(), 0);
    let event = &snapshot.events[0];
    assert_eq!(event.code(), "plugin.artifact_verification_failed");
    assert_eq!(event.count.get(), 1);
    assert_eq!(
        event.classification.failure_class(),
        Some(match failure {
            "digest_mismatch" => "authentication",
            "invalid_signature" => "unknown",
            _ => "invalid_input",
        }),
    );
    assert_eq!(event.context.phase.as_ref().unwrap().as_str(), "validation");
    assert_eq!(
        event.context.execution.as_ref().unwrap().as_str(),
        if kind == "rust_dynamic" {
            "native_abi"
        } else {
            "worker_protocol"
        },
    );
    assert_eq!(event.component, snapshot.components[0].identity);
    let instance = event.origin.ownership.plugin_instance_id.unwrap();
    assert_eq!(
        snapshot.components[0]
            .since_refresh
            .ownership
            .plugin_instance_id,
        Some(instance),
    );
}

#[test]
fn configuration_observations_preserve_validation_reports_and_isolate_projections() {
    use crate::dynamic::{DynamicPluginManifestIntegrity, DynamicPluginManifestSource};
    use nemo_relay_diagnostics::{
        DiagnosticQuery, Diagnostics, DiagnosticsSettings, SourceIdentity,
    };
    use sha2::{Digest, Sha256};
    use std::sync::{
        Arc,
        atomic::{AtomicUsize, Ordering},
    };
    use uuid::Uuid;
    let temp = tempfile::tempdir().unwrap();
    fs::write(temp.path().join("artifact.bin"), b"fixture").unwrap();
    let digest = format!(
        "sha256:{}",
        Sha256::digest(b"fixture")
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    );
    let manifest_ref = temp
        .path()
        .join("relay-plugin.toml")
        .to_string_lossy()
        .into_owned();
    for scenario in ["valid", "policy", "trust", "schema"] {
        let context = Diagnostics::from_settings(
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
        let _projection = context
            .subscribe_projection(move |_| {
                calls.fetch_add(1, Ordering::Relaxed);
            })
            .unwrap();
        let mut manifest = worker_manifest(
            "fixture.validation",
            (scenario == "schema").then_some("missing.schema.json"),
        );
        manifest.source = Some(DynamicPluginManifestSource {
            artifact: Some("artifact.bin".into()),
            ..Default::default()
        });
        manifest.integrity = Some(DynamicPluginManifestIntegrity {
            sha256: Some(if scenario == "trust" {
                format!("sha256:{}", "00".repeat(32))
            } else {
                digest.clone()
            }),
            ..Default::default()
        });
        let mut policy = DynamicPluginHostPolicy::default();
        policy.defaults.allowed = Some(scenario != "policy");
        policy.defaults.attestation = Some(crate::DynamicPluginAttestationMode::SignatureIfPresent);
        let policy = evaluate_dynamic_plugin_host_policy(&policy, &manifest);
        let baseline =
            validate_declaration(&manifest, manifest_ref.clone(), true, &Map::new(), &policy);
        let (report, _) = validate_declaration_with_artifact(
            &manifest,
            manifest_ref.clone(),
            true,
            &Map::new(),
            &policy,
            Some(&context),
        );
        assert_eq!(
            serde_json::to_value(&report).unwrap(),
            serde_json::to_value(&baseline).unwrap()
        );
        assert_eq!(report.selected, scenario == "valid");
        let view = context
            .snapshot(&DiagnosticQuery::default())
            .unwrap()
            .to_snapshot()
            .unwrap();
        let expected = match scenario {
            "policy" => Some(("plugin.policy_failed", "policy_rejected", "policy")),
            "trust" => Some((
                "plugin.artifact_verification_failed",
                "authentication",
                "validation",
            )),
            "schema" => Some(("plugin.schema_validation_failed", "unknown", "validation")),
            _ => None,
        };
        if let Some((code, class, phase)) = expected {
            assert_eq!(view.events.len(), 1, "{scenario}");
            assert_eq!(view.lifetime.totals.failures_total.value.get(), 1);
            let event = &view.events[0];
            assert_eq!(event.code(), code);
            assert_eq!(event.classification.failure_class(), Some(class));
            assert_eq!(event.context.phase.as_ref().unwrap().as_str(), phase);
            assert_eq!(
                event.context.execution.as_ref().unwrap().as_str(),
                "worker_protocol"
            );
        } else {
            assert!(view.components.is_empty());
            assert!(view.events.is_empty());
        }
        assert_eq!(projected.load(Ordering::Relaxed), 0);
    }
}

fn configuration_diagnostic_context() -> nemo_relay_diagnostics::Diagnostics {
    use nemo_relay_diagnostics::{Diagnostics, DiagnosticsSettings, SourceIdentity};

    Diagnostics::from_settings(
        SourceIdentity {
            instance_id: uuid::Uuid::now_v7(),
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

#[test]
fn multiple_validation_failures_preserve_report_precedence_and_skipped_checks() {
    use crate::dynamic::{DynamicPluginManifestIntegrity, DynamicPluginManifestSource};
    use nemo_relay_diagnostics::DiagnosticQuery;

    let temp = tempfile::tempdir().unwrap();
    fs::write(temp.path().join("artifact.bin"), b"fixture").unwrap();
    let manifest_ref = temp
        .path()
        .join("relay-plugin.toml")
        .to_string_lossy()
        .into_owned();
    for policy_blocks in [true, false] {
        let context = configuration_diagnostic_context();
        let mut manifest = worker_manifest("fixture.multiple", Some("missing.schema.json"));
        manifest.source = Some(DynamicPluginManifestSource {
            artifact: Some("artifact.bin".into()),
            ..Default::default()
        });
        manifest.integrity = Some(DynamicPluginManifestIntegrity {
            sha256: Some(format!("sha256:{}", "00".repeat(32))),
            ..Default::default()
        });
        let mut policy = DynamicPluginHostPolicy::default();
        policy.defaults.allowed = Some(!policy_blocks);
        let policy = evaluate_dynamic_plugin_host_policy(&policy, &manifest);
        let baseline =
            validate_declaration(&manifest, manifest_ref.clone(), true, &Map::new(), &policy);
        let (report, artifact) = validate_declaration_with_artifact(
            &manifest,
            manifest_ref.clone(),
            true,
            &Map::new(),
            &policy,
            Some(&context),
        );
        assert_eq!(
            serde_json::to_value(&report).unwrap(),
            serde_json::to_value(&baseline).unwrap(),
        );
        assert!(!report.selected);
        assert!(artifact.is_none());
        assert_eq!(report.status.manifest, DynamicPluginCheckState::Invalid);
        assert_eq!(
            report.failure.as_ref().unwrap().code,
            if policy_blocks {
                "policy_blocked"
            } else {
                "integrity_failed"
            },
        );
        let snapshot = context
            .snapshot(&DiagnosticQuery::default())
            .unwrap()
            .to_snapshot()
            .unwrap();
        assert_eq!(snapshot.events.len(), 2);
        assert_eq!(snapshot.lifetime.totals.failures_total.value.get(), 2);
        assert_eq!(snapshot.lifetime.totals.successes_total.value.get(), 0);
        let expected = if policy_blocks {
            // Trust verification is skipped after policy refusal. Only the
            // independently executed schema check supplies another failure.
            assert_eq!(report.status.integrity, DynamicPluginCheckState::Unknown);
            assert!(
                !snapshot
                    .events
                    .iter()
                    .any(|event| { event.code() == "plugin.artifact_verification_failed" })
            );
            [
                ("plugin.policy_failed", "policy_rejected", "policy"),
                ("plugin.schema_validation_failed", "unknown", "validation"),
            ]
        } else {
            assert_eq!(report.status.integrity, DynamicPluginCheckState::Invalid);
            [
                (
                    "plugin.artifact_verification_failed",
                    "authentication",
                    "validation",
                ),
                ("plugin.schema_validation_failed", "unknown", "validation"),
            ]
        };
        assert_validation_failure_attribution(&snapshot, &expected);
    }
}

fn assert_validation_failure_attribution(
    snapshot: &nemo_relay_diagnostics::DiagnosticSnapshot,
    expected: &[(&str, &str, &str)],
) {
    let instance = snapshot.events[0]
        .origin
        .ownership
        .plugin_instance_id
        .unwrap();
    for &(code, class, phase) in expected {
        let event = snapshot
            .events
            .iter()
            .find(|event| event.code() == code)
            .unwrap();
        assert_eq!(event.classification.failure_class(), Some(class));
        assert_eq!(event.context.phase.as_ref().unwrap().as_str(), phase);
        assert_eq!(
            event.context.execution.as_ref().unwrap().as_str(),
            "worker_protocol"
        );
        assert_eq!(event.count.get(), 1);
        assert_eq!(event.origin.ownership.plugin_instance_id, Some(instance));
    }
}
