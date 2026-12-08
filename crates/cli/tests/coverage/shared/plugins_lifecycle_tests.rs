// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::{Path, PathBuf};
use std::{
    ffi::{OsStr, OsString},
    sync::{Mutex, MutexGuard},
};

use super::*;
use crate::error::PluginLifecycleFailureKind;
use crate::plugins::config_io::remove_dynamic_plugin_reference;
use crate::plugins::{
    ConfigurationScope, PluginsAddRequest, PluginsDisableRequest, PluginsEnableRequest,
    PluginsInspectRequest, PluginsListRequest, PluginsRemoveRequest, PluginsValidateRequest,
};
use crate::server::GatewayOverrides;
use base64::Engine;
use ring::rand::SystemRandom;
use ring::signature::{Ed25519KeyPair, KeyPair};
use sha2::{Digest, Sha256};
use {
    nemo_relay_plugin_host::dynamic::DynamicPluginFailurePhase,
    nemo_relay_plugin_host::dynamic::WorkerPluginLoadSpec,
    nemo_relay_plugin_host::dynamic::load_worker_plugins,
};

fn allow_unsigned_test_plugins(resolved: &mut ResolvedConfig) {
    resolved.dynamic_plugin_policy.defaults.startup =
        Some(nemo_relay_plugin_host::dynamic::DynamicPluginStartupClass::Optional);
    resolved.dynamic_plugin_policy.defaults.attestation =
        Some(nemo_relay_plugin_host::dynamic::DynamicPluginAttestationMode::IntegrityOnly);
}

fn snapshot_fixture_policy() -> crate::plugins::policy::DynamicPluginHostPolicy {
    let mut policy = crate::plugins::policy::DynamicPluginHostPolicy::default();
    policy
        .rules
        .push(crate::plugins::policy::DynamicPluginHostPolicyRule {
            match_kind: None,
            match_plugin_id: None,
            effect: crate::plugins::policy::DynamicPluginHostPolicyEffect {
                attestation: Some(DynamicPluginAttestationMode::IntegrityOnly),
                ..Default::default()
            },
        });
    policy
}

#[cfg(unix)]
#[test]
fn process_python_environment_runner_reports_launch_success_and_exit_failures() {
    let runner = ProcessPythonEnvironmentCommandRunner;
    assert!(runner.run(OsStr::new("true"), &[]).is_ok());
    let failure = runner.run(OsStr::new("false"), &[]).unwrap_err();
    assert!(failure.contains("exited with status"), "{failure}");
    let missing = runner
        .run(OsStr::new("/definitely/missing/nemo-relay-python"), &[])
        .unwrap_err();
    assert!(missing.contains("failed to start"), "{missing}");
}

#[test]
fn activation_snapshots_use_a_short_directory_prefix() {
    let _env = EnvScope::set(&[(ACTIVATION_SNAPSHOT_DIR_ENV, None)]);
    let snapshot_root = activation_snapshot_root().unwrap();
    let snapshot_name = snapshot_root.file_name().unwrap().to_string_lossy();

    assert!(snapshot_name.starts_with("nrs-"), "{snapshot_name}");
    let snapshot_id = &snapshot_name["nrs-".len()..];
    #[cfg(windows)]
    {
        assert_eq!(snapshot_id.len(), 22);
        let bytes = base64::engine::general_purpose::URL_SAFE_NO_PAD
            .decode(snapshot_id)
            .unwrap();
        assert_eq!(uuid::Uuid::from_slice(&bytes).unwrap().get_version_num(), 7);
        assert!(
            snapshot_id
                .bytes()
                .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        );
    }
    #[cfg(not(windows))]
    {
        assert_eq!(snapshot_id.len(), 32);
        assert!(snapshot_id.bytes().all(|byte| byte.is_ascii_hexdigit()));
    }
}

#[test]
fn activation_snapshots_use_the_configured_parent_directory() {
    let temp = tempfile::tempdir().unwrap();
    let snapshots = temp.path().join("snapshots");
    let _env = EnvScope::set(&[(ACTIVATION_SNAPSHOT_DIR_ENV, Some(snapshots.as_os_str()))]);

    assert_eq!(
        activation_snapshot_root().unwrap().parent(),
        Some(snapshots.as_path())
    );
    assert!(snapshots.is_dir());
}

#[cfg(windows)]
#[test]
fn snapshot_blocks_inherited_write_access_from_a_shared_windows_parent() {
    use crate::test_support::{set_windows_dacl, windows_sddl};
    let temp = tempfile::tempdir().unwrap();
    let parent = temp.path().join("shared");
    std::fs::create_dir(&parent).unwrap();
    set_windows_dacl(&parent, "D:P(A;OICI;FA;;;WD)");
    let _env = EnvScope::set(&[(ACTIVATION_SNAPSHOT_DIR_ENV, Some(parent.as_os_str()))]);
    let snapshot = create_snapshot_root().unwrap();
    let root = snapshot.path().to_owned();
    let runtime = root.join("runtime");
    std::fs::create_dir(&runtime).unwrap();
    let file = runtime.join("worker.py");
    std::fs::write(&file, "pass").unwrap();
    assert!(windows_sddl(&parent).contains(";;;WD)"));
    assert!(windows_sddl(&root).starts_with("D:P"));
    for path in [&root, &runtime, &file] {
        let acl = windows_sddl(path);
        assert_eq!(acl.matches("(A;").count(), 1, "{acl}");
        assert!(!acl.contains(";;;WD)"), "{acl}");
    }
    assert!(std::fs::rename(&root, parent.join("replacement")).is_err());
    drop(snapshot);
    assert!(!root.exists());
}

#[cfg(windows)]
#[test]
fn python_snapshot_paths_enforce_the_windows_utf16_limit_without_verbatim_prefixes() {
    for (prefix, ordinary_prefix_length) in [
        (r"C:\", 3),
        (r"\\?\C:\", 3),
        (r"\\server\share\", 15),
        (r"\\?\UNC\server\share\", 15),
    ] {
        let path = format!("{prefix}{}", "a".repeat(259 - ordinary_prefix_length));
        validate_windows_python_snapshot_path(Path::new(&path)).unwrap();
        let error = validate_windows_python_snapshot_path(Path::new(&(path + "a")))
            .unwrap_err()
            .to_string();
        assert!(error.contains("260 UTF-16 code units"), "{error}");
        assert!(error.contains(ACTIVATION_SNAPSHOT_DIR_ENV), "{error}");
        assert!(error.contains("LongPathsEnabled"), "{error}");
    }
    // Non-BMP characters occupy two UTF-16 code units each.
    let path = format!("C:\\{}", "\u{1f980}".repeat(128));
    validate_windows_python_snapshot_path(Path::new(&path)).unwrap();
    assert!(validate_windows_python_snapshot_path(Path::new(&(path + "a"))).is_err());
}

#[cfg(windows)]
#[test]
fn python_snapshot_layout_fits_a_long_windows_profile() {
    let _env = EnvScope::set(&[(ACTIVATION_SNAPSHOT_DIR_ENV, None)]);
    let parent = Path::new(r"C:\Users\local-rgangele\AppData\Local\Temp");
    let old_root = parent.join(format!("nrs-{}", "a".repeat(32)));
    let long_profile = Path::new(
        r"C:\Company\Workstation\Users\firstname.lastname-engineering-development-profile\AppData\Local\Temp",
    );
    let root = activation_snapshot_root().unwrap();
    let snapshot = long_profile
        .join(root.file_name().unwrap())
        .join(SNAPSHOT_ENVIRONMENTS_DIR);
    let environment_name = "b".repeat(64);
    let compact_name = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0xbb; 32]);
    for package_path in [
        "Lib/site-packages/grpc/_cython/_cygrpc/private_key_signing/private_key_signer_py_wrapper.cc",
        "Lib/site-packages/pkg_resources/tests/data/my-test-package_unpacked-egg/my_test_package-1.0-py3.7.egg/EGG-INFO/dependency_links.txt",
    ] {
        let old_path = old_root
            .join(MANAGED_ENVIRONMENTS_DIR)
            .join(&environment_name)
            .join(package_path);
        assert!(validate_windows_python_snapshot_path(&old_path).is_err());
        let prior_path = snapshot.join(&compact_name).join(package_path);
        assert!(validate_windows_python_snapshot_path(&prior_path).is_err());
        validate_windows_python_snapshot_path(&snapshot.join(package_path)).unwrap();
    }
}

#[cfg(windows)]
#[test]
fn python_snapshot_copy_reports_overlong_paths_and_accepts_a_shorter_parent() {
    if windows_long_paths_enabled() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("source");
    std::fs::create_dir(&source).unwrap();
    std::fs::write(source.join("diagnostics_pb2.py"), b"# fixture").unwrap();
    // Rust's verbatim paths can copy this tree even with LongPathsEnabled=0.
    let parent = temp.path().canonicalize().unwrap();
    let long_destination = parent.join("s".repeat(180)).join("t".repeat(80));
    let error = copy_snapshot_directory(
        &source,
        &long_destination,
        &mut HashMap::new(),
        &mut SnapshotBudget::default(),
        true,
        &mut Vec::new(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        error.contains("Python worker activation snapshot path too long"),
        "{error}"
    );
    assert!(error.contains("diagnostics_pb2.py"), "{error}");
    assert!(error.contains(ACTIVATION_SNAPSHOT_DIR_ENV), "{error}");

    let destination = parent.join("short");
    copy_snapshot_directory(
        &source,
        &destination,
        &mut HashMap::new(),
        &mut SnapshotBudget::default(),
        true,
        &mut Vec::new(),
    )
    .unwrap();
    assert_eq!(
        std::fs::read(destination.join("diagnostics_pb2.py")).unwrap(),
        b"# fixture"
    );
}

#[test]
fn hydration_adds_the_effective_plugin_to_its_own_lifecycle_scope() {
    let temp = tempfile::tempdir().unwrap();
    let user_plugins_toml = temp.path().join("user/plugins.toml");
    let system_plugins_toml = temp.path().join("system/plugins.toml");
    let user_plugin_dir = temp.path().join("user/plugin");
    let system_plugin_dir = temp.path().join("system/plugin");
    std::fs::create_dir_all(&user_plugin_dir).unwrap();
    std::fs::create_dir_all(&system_plugin_dir).unwrap();
    let plugin_id = "acme.layered";
    let user_manifest_path = write_dynamic_manifest(&user_plugin_dir, plugin_id);
    let system_manifest_path = write_dynamic_manifest(&system_plugin_dir, plugin_id);
    let (user_manifest, user_manifest_ref) =
        DynamicPluginManifest::load_from_path(&user_manifest_path).unwrap();

    let mut user_registry = nemo_relay_plugin_host::dynamic::DynamicPluginRegistry::new();
    user_registry
        .add(user_manifest.into_record(Some(user_manifest_ref)).unwrap())
        .unwrap();
    let mut scopes = vec![
        ScopedRegistry {
            scope: RegistryScope::User,
            plugins_toml_path: user_plugins_toml.clone(),
            state_path: temp.path().join("user/.dynamic-plugins.json"),
            registry: user_registry,
        },
        ScopedRegistry {
            scope: RegistryScope::Global,
            plugins_toml_path: system_plugins_toml.clone(),
            state_path: temp.path().join("system/.dynamic-plugins.json"),
            registry: nemo_relay_plugin_host::dynamic::DynamicPluginRegistry::new(),
        },
    ];
    let mut resolved = ResolvedConfig {
        dynamic_plugins: vec![ResolvedDynamicPluginConfig {
            plugin_id: plugin_id.into(),
            manifest_ref: system_manifest_path
                .canonicalize()
                .unwrap()
                .display()
                .to_string(),
            config: serde_json::Map::new(),
            has_explicit_config: false,
            source: system_plugins_toml,
        }],
        ..ResolvedConfig::default()
    };
    allow_unsigned_test_plugins(&mut resolved);

    hydrate_scoped_registries(&mut scopes, &resolved).unwrap();

    assert!(scopes[0].registry.get(plugin_id).is_some());
    let system_record = scopes[1].registry.get(plugin_id).unwrap();
    assert_eq!(
        system_record.source.manifest_ref.as_deref(),
        Some(resolved.dynamic_plugins[0].manifest_ref.as_str())
    );
    let effective = find_registered_entry(&scopes, Some(&resolved), "test", plugin_id).unwrap();
    assert_eq!(effective.scope, RegistryScope::Global);
    assert_eq!(effective.scope_index, 1);
}

#[test]
fn remove_and_reinstall_recover_a_persisted_legacy_worker() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let id = "acme.legacy-worker";
    let plugin_dir = temp.path().join("plugin");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest_path = write_dynamic_manifest(&plugin_dir, id);
    let server = GatewayOverrides::default();
    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir.clone(),
        },
        &server,
    )
    .unwrap();
    let scopes = load_scoped_registries(None).unwrap();
    let entry = find_record_by_id(&scopes, id).unwrap().unwrap();
    let mut state: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&entry.state_path).unwrap()).unwrap();
    state["records"][0]["compatibility"]["worker"]["worker_protocol"] =
        serde_json::json!("grpc-v1");
    std::fs::write(&entry.state_path, serde_json::to_vec(&state).unwrap()).unwrap();
    let manifest = std::fs::read_to_string(&manifest_path).unwrap();
    std::fs::write(
        &manifest_path,
        manifest.replace("nvidia.nemo.relay.worker.v1", "grpc-v1"),
    )
    .unwrap();

    let assert_inspectable = || {
        let resolved = resolve_plugins_config(None).unwrap();
        let scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
        let entry = find_record_by_id(&scopes, id).unwrap().unwrap();
        assert_eq!(
            entry.record.status.validation.compatibility,
            DynamicPluginCheckState::Invalid
        );
        assert!(
            entry
                .record
                .status
                .validation
                .message
                .as_ref()
                .unwrap()
                .contains("worker protocol")
        );
        assert!(!entry.record.spec.enabled);
        let (stale, stale_ref) = load_manifest_for_action("inspect", &manifest_path).unwrap();
        let policy = evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &stale);
        let trust = evaluate_dynamic_plugin_trust(&stale, &stale_ref, &policy);
        let response = serde_json::to_value(validate_success(ValidateResponseInput {
            command: "plugins validate",
            target: Some(id),
            target_kind: "plugin_id",
            resolved_plugin_id: Some(id),
            manifest: &stale,
            manifest_ref: &stale_ref,
            entry: Some(&entry),
            host_config: None,
            policy: &policy,
            trust: &trust,
        }))
        .unwrap();
        assert_eq!(response["data"]["valid"], false);
        assert!(
            response["data"]["errors"]
                .as_array()
                .unwrap()
                .iter()
                .any(|error| error.as_str().unwrap().contains("worker_protocol"))
        );
    };
    assert_inspectable();
    // A declaration in plugins.toml must also hydrate without a persisted record.
    let state_path = entry.state_path.clone();
    let saved = std::fs::read(&state_path).unwrap();
    std::fs::remove_file(&state_path).unwrap();
    assert_inspectable();
    std::fs::write(&state_path, saved).unwrap();
    inspect(
        PluginsInspectRequest {
            id: id.into(),
            json: true,
        },
        &server,
    )
    .unwrap();
    let _ = validate(
        PluginsValidateRequest {
            target: id.into(),
            json: true,
        },
        &server,
    )
    .unwrap();
    assert_inspectable();
    assert!(enable(PluginsEnableRequest { id: id.into() }, &server).is_err());
    let unrelated = temp.path().join("unrelated-plugin");
    std::fs::create_dir_all(&unrelated).unwrap();
    write_dynamic_manifest(&unrelated, "acme.unrelated-worker");
    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: unrelated,
        },
        &server,
    )
    .unwrap();

    remove(PluginsRemoveRequest { id: id.into() }, &server).unwrap();
    let scopes = load_scoped_registries(None).unwrap();
    assert!(
        find_record_by_id(&scopes, id)
            .unwrap()
            .unwrap()
            .record
            .is_tombstoned()
    );
    std::fs::write(&manifest_path, manifest).unwrap();
    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
    )
    .unwrap();
    let scopes = load_scoped_registries(None).unwrap();
    assert!(
        !find_record_by_id(&scopes, id)
            .unwrap()
            .unwrap()
            .record
            .is_tombstoned()
    );
}

#[test]
fn unscoped_remove_detects_a_manifest_without_saved_registry_state() {
    let temp = tempfile::tempdir().unwrap();
    let id = "acme.layered";
    let user_dir = temp.path().join("user/plugin");
    let system_dir = temp.path().join("system/plugin");
    std::fs::create_dir_all(&user_dir).unwrap();
    std::fs::create_dir_all(&system_dir).unwrap();
    let user_manifest = write_dynamic_manifest(&user_dir, id);
    let system_manifest = write_dynamic_manifest(&system_dir, id);
    let (manifest, manifest_ref) = DynamicPluginManifest::load_from_path(&user_manifest).unwrap();
    let mut user_registry = nemo_relay_plugin_host::dynamic::DynamicPluginRegistry::new();
    user_registry
        .add(manifest.into_record(Some(manifest_ref)).unwrap())
        .unwrap();
    let system_config = temp.path().join("system/plugins.toml");
    std::fs::write(
        &system_config,
        format!(
            "[[plugins.dynamic]]\nmanifest = {:?}\n",
            system_manifest.display().to_string()
        ),
    )
    .unwrap();
    let scopes = [
        ScopedRegistry {
            scope: RegistryScope::User,
            plugins_toml_path: temp.path().join("user/plugins.toml"),
            state_path: temp.path().join("user/.dynamic-plugins.json"),
            registry: user_registry,
        },
        ScopedRegistry {
            scope: RegistryScope::Global,
            plugins_toml_path: system_config.clone(),
            state_path: temp.path().join("system/.dynamic-plugins.json"),
            registry: nemo_relay_plugin_host::dynamic::DynamicPluginRegistry::new(),
        },
    ];
    let error = ensure_remove_scope_unambiguous(&scopes, id).unwrap_err();
    assert!(error.to_string().contains("use --user or --global"));
    std::fs::remove_file(&system_manifest).unwrap();
    ensure_remove_scope_unambiguous(&scopes, id).unwrap();
}

#[test]
fn scoped_list_applies_global_policy_without_loading_its_manifest() {
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("user/plugin");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest = write_dynamic_manifest(&plugin_dir, "acme.user-only");
    let user_config = temp.path().join("user/plugins.toml");
    let global_config = temp.path().join("global/plugins.toml");
    std::fs::create_dir_all(global_config.parent().unwrap()).unwrap();
    std::fs::write(
        &user_config,
        format!(
            "[[plugins.dynamic]]\nmanifest = {:?}\n",
            manifest.display().to_string()
        ),
    )
    .unwrap();
    std::fs::write(
        &global_config,
        "[[plugins.dynamic]]\nmanifest = \"missing.toml\"\n\n[plugins.policy.defaults]\nattestation = \"signature_required\"\n",
    )
    .unwrap();
    let policy_paths = vec![user_config.clone(), global_config.clone()];
    let scopes = [
        (RegistryScope::User, user_config),
        (RegistryScope::Global, global_config.clone()),
    ]
    .into_iter()
    .map(|(scope, plugins_toml_path)| ScopedRegistry {
        scope,
        state_path: plugins_toml_path
            .parent()
            .unwrap()
            .join(".dynamic-plugins.json"),
        plugins_toml_path,
        registry: nemo_relay_plugin_host::dynamic::DynamicPluginRegistry::new(),
    })
    .collect();
    let (scopes, _) =
        hydrate_selected_scopes(scopes, ConfigurationScope::User, policy_paths).unwrap();
    assert_eq!(scopes.len(), 1);
    assert!(!scopes[0].state_path.exists());
    assert_eq!(
        find_record_by_id(&scopes, "acme.user-only")
            .unwrap()
            .unwrap()
            .record
            .status
            .validation
            .authenticity,
        DynamicPluginCheckState::Invalid
    );
    assert!(
        !global_config
            .parent()
            .unwrap()
            .join(".dynamic-plugins.json")
            .exists()
    );
}

#[test]
fn scoped_global_list_reads_without_writing_global_state() {
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugin");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest = write_dynamic_manifest(&plugin_dir, "acme.global-read");
    let global_config = temp.path().join("system/plugins.toml");
    std::fs::create_dir_all(global_config.parent().unwrap()).unwrap();
    std::fs::write(
        &global_config,
        format!(
            "[[plugins.dynamic]]\nmanifest = {:?}\n",
            manifest.display().to_string()
        ),
    )
    .unwrap();
    let state_path = global_config
        .parent()
        .unwrap()
        .join(".dynamic-plugins.json");
    let scope = ScopedRegistry {
        scope: RegistryScope::Global,
        plugins_toml_path: global_config.clone(),
        state_path: state_path.clone(),
        registry: nemo_relay_plugin_host::dynamic::DynamicPluginRegistry::new(),
    };
    let (scopes, _) =
        hydrate_selected_scopes(vec![scope], ConfigurationScope::Global, vec![global_config])
            .unwrap();
    assert!(
        find_record_by_id(&scopes, "acme.global-read")
            .unwrap()
            .is_some()
    );
    assert!(!state_path.exists());
}

#[test]
fn hydration_replaces_declaration_fields_but_preserves_lifecycle_state() {
    let temp = tempfile::tempdir().unwrap();
    let plugins_toml = temp.path().join("system/plugins.toml");
    let old_plugin_dir = temp.path().join("old-plugin");
    let replacement_plugin_dir = temp.path().join("replacement-plugin");
    std::fs::create_dir_all(&old_plugin_dir).unwrap();
    std::fs::create_dir_all(&replacement_plugin_dir).unwrap();
    let plugin_id = "acme.replaced";
    let old_manifest_path = write_dynamic_manifest(&old_plugin_dir, plugin_id);
    let replacement_manifest_path = write_dynamic_manifest(&replacement_plugin_dir, plugin_id);
    let replacement_artifact = replacement_plugin_dir.join("replacement.py");
    std::fs::copy(
        replacement_plugin_dir.join("plugin.py"),
        &replacement_artifact,
    )
    .unwrap();
    let replacement_manifest = std::fs::read_to_string(&replacement_manifest_path)
        .unwrap()
        .replace("plugin.py", "replacement.py");
    std::fs::write(&replacement_manifest_path, replacement_manifest).unwrap();
    let (old_manifest, old_manifest_ref) =
        DynamicPluginManifest::load_from_path(&old_manifest_path).unwrap();
    let mut old_record = old_manifest.into_record(Some(old_manifest_ref)).unwrap();
    old_record.spec.enabled = true;
    old_record.spec.config_ref = Some("lifecycle-config".into());
    old_record.metadata.generation = 7;
    let mut registry = nemo_relay_plugin_host::dynamic::DynamicPluginRegistry::new();
    registry.add(old_record).unwrap();
    let mut scopes = vec![ScopedRegistry {
        scope: RegistryScope::Global,
        plugins_toml_path: plugins_toml.clone(),
        state_path: temp.path().join("system/.dynamic-plugins.json"),
        registry,
    }];
    let replacement_ref = replacement_manifest_path
        .canonicalize()
        .unwrap()
        .display()
        .to_string();
    let mut resolved = ResolvedConfig {
        dynamic_plugins: vec![ResolvedDynamicPluginConfig {
            plugin_id: plugin_id.into(),
            manifest_ref: replacement_ref.clone(),
            config: serde_json::Map::new(),
            has_explicit_config: false,
            source: plugins_toml,
        }],
        ..ResolvedConfig::default()
    };
    allow_unsigned_test_plugins(&mut resolved);
    let (replacement_manifest, _) =
        DynamicPluginManifest::load_from_path(&replacement_manifest_path).unwrap();
    let expected = replacement_manifest
        .into_record(Some(replacement_ref.clone()))
        .unwrap();

    hydrate_scoped_registries(&mut scopes, &resolved).unwrap();

    let record = scopes[0].registry.get(plugin_id).unwrap();
    assert_eq!(
        record.source.manifest_ref.as_deref(),
        Some(replacement_ref.as_str())
    );
    assert_eq!(record.source.artifact_ref, expected.source.artifact_ref);
    assert_eq!(record.metadata.kind, expected.metadata.kind);
    assert_eq!(record.compatibility, expected.compatibility);
    assert_eq!(record.load, expected.load);
    assert!(record.spec.enabled);
    assert_eq!(record.spec.config_ref.as_deref(), Some("lifecycle-config"));
    assert_eq!(record.metadata.generation, 7);
}

#[test]
fn activation_snapshots_reject_a_parent_inside_the_plugin_directory() {
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugin");
    std::fs::create_dir(&plugin_dir).unwrap();
    let manifest_path = write_native_dynamic_manifest(&plugin_dir, "acme.snapshot-parent");
    let snapshots = plugin_dir.join("snapshots");
    let _env = EnvScope::set(&[(ACTIVATION_SNAPSHOT_DIR_ENV, Some(snapshots.as_os_str()))]);

    let error = DynamicPluginActivationSnapshot::create(
        manifest_path.to_string_lossy().as_ref(),
        "acme.snapshot-parent",
        DynamicPluginKind::RustDynamic,
        None,
        &crate::plugins::policy::DynamicPluginHostPolicy::default(),
    )
    .unwrap_err()
    .to_string();

    assert!(
        error.contains("must not be inside an active plugin directory"),
        "{error}"
    );
}

#[test]
fn activation_snapshots_reject_a_parent_inside_another_active_plugin_directory() {
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugin");
    let other_plugin_dir = temp.path().join("other-plugin");
    std::fs::create_dir(&plugin_dir).unwrap();
    std::fs::create_dir(&other_plugin_dir).unwrap();
    let manifest_path = write_native_dynamic_manifest(&plugin_dir, "acme.snapshot-parent");
    let snapshots = other_plugin_dir.join("snapshots");
    let _env = EnvScope::set(&[(ACTIVATION_SNAPSHOT_DIR_ENV, Some(snapshots.as_os_str()))]);

    let error = DynamicPluginActivationSnapshot::create_with_snapshot_source_directories(
        manifest_path.to_string_lossy().as_ref(),
        "acme.snapshot-parent",
        DynamicPluginKind::RustDynamic,
        None,
        &crate::plugins::policy::DynamicPluginHostPolicy::default(),
        &crate::plugins::policy::WorkerPathPolicy::default(),
        &[other_plugin_dir.canonicalize().unwrap()],
    )
    .unwrap_err()
    .to_string();

    assert!(
        error.contains("must not be inside an active plugin directory"),
        "{error}"
    );
}

#[test]
fn activation_snapshots_reject_a_parent_inside_an_external_entrypoint_directory() {
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugin");
    let worker_dir = temp.path().join("worker-runtime");
    std::fs::create_dir(&plugin_dir).unwrap();
    std::fs::create_dir(&worker_dir).unwrap();
    let worker = worker_dir.join("worker.sh");
    std::fs::write(&worker, b"#!/bin/sh\nexit 0\n").unwrap();
    let digest = Sha256::digest(std::fs::read(&worker).unwrap())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let manifest_path = plugin_dir.join("relay-plugin.toml");
    std::fs::write(
        &manifest_path,
        format!(
            r#"manifest_version = 1

[plugin]
id = "acme.external-entrypoint"
kind = "worker"

[compat]
relay = ">=1.1.0,<2.0"
worker_protocol = "nvidia.nemo.relay.worker.v1"

[defaults]
enabled = false

[capabilities]
items = ["plugin_worker"]

[source]
artifact = "../worker-runtime/worker.sh"

[integrity]
sha256 = "sha256:{digest}"

[load]
runtime = "command"
entrypoint = "../worker-runtime/worker.sh"
"#
        ),
    )
    .unwrap();
    let snapshots = worker_dir.join("snapshots");
    let _env = EnvScope::set(&[(ACTIVATION_SNAPSHOT_DIR_ENV, Some(snapshots.as_os_str()))]);

    let error = DynamicPluginActivationSnapshot::create(
        manifest_path.to_string_lossy().as_ref(),
        "acme.external-entrypoint",
        DynamicPluginKind::Worker,
        None,
        &crate::plugins::policy::DynamicPluginHostPolicy::default(),
    )
    .unwrap_err()
    .to_string();

    assert!(
        error.contains("must not be inside a directory copied into the activation snapshot"),
        "{error}"
    );
}

#[test]
fn activation_snapshots_fall_back_to_the_system_temp_directory_for_an_empty_parent() {
    let _env = EnvScope::set(&[(ACTIVATION_SNAPSHOT_DIR_ENV, Some(OsStr::new("")))]);

    assert_eq!(
        activation_snapshot_root().unwrap().parent(),
        Some(std::env::temp_dir().as_path())
    );
}

#[test]
fn activation_snapshots_fall_back_to_the_system_temp_directory_when_unset() {
    let _env = EnvScope::set(&[(ACTIVATION_SNAPSHOT_DIR_ENV, None)]);

    assert_eq!(
        activation_snapshot_root().unwrap().parent(),
        Some(std::env::temp_dir().as_path())
    );
}

#[test]
fn activation_snapshots_reject_a_parent_that_is_not_a_directory() {
    let temp = tempfile::tempdir().unwrap();
    let parent = temp.path().join("parent-file");
    std::fs::write(&parent, b"file").unwrap();
    let _env = EnvScope::set(&[(ACTIVATION_SNAPSHOT_DIR_ENV, Some(parent.as_os_str()))]);

    assert!(activation_snapshot_root().is_err());
}

#[cfg(unix)]
#[test]
fn python_venv_launcher_detection_only_preserves_bin_python_links() {
    assert!(is_python_venv_launcher(Path::new("env/bin/python")));
    assert!(is_python_venv_launcher(Path::new("env/bin/python3.11")));
    assert!(!is_python_venv_launcher(Path::new("env/bin/pip")));
    assert!(!is_python_venv_launcher(Path::new("env/lib/python3.11")));
}

#[test]
fn lifecycle_snapshot_budgets_and_runtime_closure_sources_enforce_limits() {
    let path = Path::new("snapshot/file");
    let mut budget = SnapshotBudget::default();
    budget.record(path, 3).unwrap();
    budget.record_directory(Path::new("snapshot")).unwrap();
    budget.entries = MAX_SNAPSHOT_FILES;
    assert!(budget.record_entries(path, 1).is_err());

    let mut byte_budget = SnapshotBudget {
        bytes: MAX_BOOTSTRAP_IDENTITY_FILE_BYTES,
        ..SnapshotBudget::default()
    };
    assert!(byte_budget.record_bytes(path, 1).is_err());

    let mut sources = RuntimeClosureSources::default();
    sources
        .record_bytes(PathBuf::from("runtime/data.json"), b"payload".to_vec())
        .unwrap();
    sources
        .record_bytes(
            PathBuf::from("runtime/relay-plugin.toml"),
            b"ignored".to_vec(),
        )
        .unwrap();
    assert_eq!(sources.digest().unwrap().len(), 64);

    let mut limited = RuntimeClosureSources {
        entries: MAX_SNAPSHOT_FILES,
        ..RuntimeClosureSources::default()
    };
    assert!(limited.record_entry().is_err());
}

#[cfg(unix)]
#[test]
fn snapshot_protection_does_not_follow_python_launcher_symlink() {
    use std::os::unix::fs::{PermissionsExt, symlink};

    let temp = tempfile::tempdir().unwrap();
    let target = temp.path().join("external-python");
    std::fs::write(&target, b"python").unwrap();
    std::fs::set_permissions(&target, std::fs::Permissions::from_mode(0o755)).unwrap();
    let root = temp.path().join("snapshot");
    let bin = root.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    symlink(&target, bin.join("python")).unwrap();

    protect_snapshot_tree(&root).unwrap();

    assert!(
        std::fs::symlink_metadata(bin.join("python"))
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(
        std::fs::metadata(&target).unwrap().permissions().mode() & 0o777,
        0o755
    );
    make_snapshot_removable(&root);
}

#[cfg(unix)]
#[test]
fn snapshot_digest_hashes_python_launcher_symlink_without_following_it() {
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("snapshot");
    let bin = root
        .join(MANAGED_ENVIRONMENTS_DIR)
        .join("environment")
        .join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let launcher = bin.join("python");
    symlink("/missing/python-a", &launcher).unwrap();

    let first_verification = snapshot_tree_digest(&root, None).unwrap();
    let first_identity = snapshot_tree_digest(&root, Some("acme.python")).unwrap();

    std::fs::remove_file(&launcher).unwrap();
    std::fs::write(&launcher, b"/missing/python-a").unwrap();
    assert_ne!(
        first_verification,
        snapshot_tree_digest(&root, None).unwrap(),
        "a regular file must not collide with an equivalent symlink target"
    );

    std::fs::remove_file(&launcher).unwrap();
    symlink("/missing/python-b", &launcher).unwrap();

    assert_ne!(
        first_verification,
        snapshot_tree_digest(&root, None).unwrap(),
        "verification must include the exact launcher target"
    );
    assert_eq!(
        first_identity,
        snapshot_tree_digest(&root, Some("acme.python")).unwrap(),
        "managed environment contents are excluded from stable gateway identity"
    );
}

struct CurrentDirGuard {
    original: PathBuf,
}

#[test]
fn lifecycle_prefers_the_explicit_plugin_configuration_path() {
    let config = PathBuf::from("/managed/config.toml");
    let plugin_config = PathBuf::from("/managed/override-plugins.toml");
    let mut overrides = GatewayOverrides {
        config: Some(config.clone()),
        ..GatewayOverrides::default()
    };
    assert_eq!(
        lifecycle_plugin_config_path(&overrides),
        Some(config.parent().unwrap().join("plugins.toml"))
    );
    overrides.plugin_config_path = Some(plugin_config.clone());
    assert_eq!(
        lifecycle_plugin_config_path(&overrides),
        Some(plugin_config)
    );
}

impl CurrentDirGuard {
    fn enter(path: &Path) -> Self {
        let original = std::env::current_dir().unwrap();
        std::env::set_current_dir(path).unwrap();
        Self { original }
    }
}

impl Drop for CurrentDirGuard {
    fn drop(&mut self) {
        std::env::set_current_dir(&self.original).unwrap();
    }
}

struct EnvScope {
    _guard: MutexGuard<'static, ()>,
    _cwd_guard: crate::test_support::CwdTestScope,
    values: Vec<(&'static str, Option<OsString>)>,
}

impl EnvScope {
    fn hermetic(temp: &tempfile::TempDir) -> Self {
        Self::hermetic_with_policy(temp, Some(&temp.path().join("system")))
    }

    fn hermetic_unsigned(temp: &tempfile::TempDir) -> Self {
        let system = temp.path().join("system");
        std::fs::create_dir_all(&system).unwrap();
        std::fs::write(
            system.join("plugins.toml"),
            "[plugins.policy.defaults]\nattestation = \"signature_if_present\"\n",
        )
        .unwrap();
        Self::hermetic_with_policy(temp, Some(&system))
    }

    fn hermetic_with_policy(temp: &tempfile::TempDir, system: Option<&Path>) -> Self {
        let xdg = temp.path().join("xdg");
        std::fs::create_dir_all(&xdg).unwrap();
        let mut variables = vec![
            ("HOME", Some(temp.path().as_os_str())),
            ("XDG_CONFIG_HOME", Some(xdg.as_os_str())),
            ("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", None),
            ("NEMO_RELAY_PYTHON", None),
            (ACTIVATION_SNAPSHOT_DIR_ENV, None),
        ];
        if let Some(system) = system {
            variables.push((
                "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
                Some(system.as_os_str()),
            ));
        }
        Self::set(&variables)
    }

    fn set(values: &[(&'static str, Option<&std::ffi::OsStr>)]) -> Self {
        // Acquire process-global locks in the same CWD-then-environment order as
        // the rest of the CLI test suite. Lifecycle tests also change CWD while
        // this scope is alive.
        let cwd_guard = crate::test_support::CwdTestScope::locked();
        let guard = crate::test_support::ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let previous = values
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect::<Vec<_>>();
        for (key, value) in values {
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
        Self {
            _guard: guard,
            _cwd_guard: cwd_guard,
            values: previous,
        }
    }
}

impl Drop for EnvScope {
    fn drop(&mut self) {
        for (key, value) in self.values.drain(..) {
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

fn write_dynamic_manifest(dir: &Path, plugin_id: &str) -> PathBuf {
    write_dynamic_manifest_with_options(dir, plugin_id, &["plugin_worker"], None)
}

fn write_dynamic_manifest_with_options(
    dir: &Path,
    plugin_id: &str,
    capabilities: &[&str],
    signature_ref: Option<&str>,
) -> PathBuf {
    let artifact_body = format!("def register():\n    return {plugin_id:?}\n");
    std::fs::write(dir.join("plugin.py"), &artifact_body).unwrap();
    let digest = format!(
        "sha256:{}",
        Sha256::digest(artifact_body.as_bytes())
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    );
    let capabilities = capabilities
        .iter()
        .map(|capability| format!("\"{capability}\""))
        .collect::<Vec<_>>()
        .join(", ");
    let signature_line = signature_ref
        .map(|signature_ref| format!("signature = \"{signature_ref}\"\n"))
        .unwrap_or_default();
    let manifest_path = dir.join("relay-plugin.toml");
    std::fs::write(
        &manifest_path,
        format!(
            r#"
manifest_version = 1

[plugin]
id = "{plugin_id}"
kind = "worker"

[compat]
relay = ">=1.1.0,<2.0"
worker_protocol = "nvidia.nemo.relay.worker.v1"

[defaults]
enabled = false

[capabilities]
items = [{capabilities}]

[source]
artifact = "plugin.py"

[integrity]
sha256 = "{digest}"
{signature_line}

[load]
runtime = "command"
entrypoint = "plugin.py"
"#,
            capabilities = capabilities,
            signature_line = signature_line,
        ),
    )
    .unwrap();
    manifest_path
}

fn write_dynamic_manifest_with_config_schema(
    dir: &Path,
    plugin_id: &str,
    schema: &serde_json::Value,
) -> PathBuf {
    let manifest_path = write_dynamic_manifest_with_options(
        dir,
        plugin_id,
        &["plugin_worker", "config_schema"],
        None,
    );
    let mut manifest = std::fs::read_to_string(&manifest_path).unwrap();
    manifest.push_str(
        r#"

[config_schema]
path = "config.schema.json"
"#,
    );
    std::fs::write(&manifest_path, manifest).unwrap();
    std::fs::write(
        dir.join("config.schema.json"),
        serde_json::to_vec_pretty(schema).unwrap(),
    )
    .unwrap();
    manifest_path
}

fn write_python_dynamic_manifest(dir: &Path, plugin_id: &str) -> PathBuf {
    let artifact_body = "def main():\n    return None\n";
    std::fs::write(dir.join("plugin.py"), artifact_body).unwrap();
    std::fs::write(
        dir.join("pyproject.toml"),
        r#"[build-system]
requires = ["setuptools>=68"]
build-backend = "setuptools.build_meta"

[project]
name = "nemo-relay-lifecycle-test-plugin"
version = "0.1.0"

[tool.setuptools]
py-modules = ["plugin"]
"#,
    )
    .unwrap();
    let digest = format!(
        "sha256:{}",
        Sha256::digest(artifact_body.as_bytes())
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    );
    let manifest_path = dir.join("relay-plugin.toml");
    std::fs::write(
        &manifest_path,
        format!(
            r#"
manifest_version = 1

[plugin]
id = "{plugin_id}"
kind = "worker"

[compat]
relay = ">=1.1.0,<2.0"
worker_protocol = "nvidia.nemo.relay.worker.v1"

[defaults]
enabled = false

[capabilities]
items = ["plugin_worker"]

[source]
manifest_root = "."
artifact = "plugin.py"

[integrity]
sha256 = "{digest}"

[load]
runtime = "python"
entrypoint = "plugin:main"
"#,
        ),
    )
    .unwrap();
    manifest_path
}

#[derive(Default)]
struct FakePythonEnvironmentRunner {
    fail_install: bool,
    calls: Mutex<Vec<(OsString, Vec<OsString>)>>,
}

impl FakePythonEnvironmentRunner {
    fn failing_install() -> Self {
        Self {
            fail_install: true,
            ..Self::default()
        }
    }

    fn calls(&self) -> Vec<(OsString, Vec<OsString>)> {
        self.calls.lock().unwrap().clone()
    }
}

impl PythonEnvironmentCommandRunner for FakePythonEnvironmentRunner {
    #[cfg(windows)]
    fn windows_long_paths_enabled(&self) -> bool {
        false
    }

    fn run(&self, program: &OsStr, args: &[OsString]) -> Result<(), String> {
        self.calls
            .lock()
            .unwrap()
            .push((program.to_owned(), args.to_vec()));
        if args.get(1).is_some_and(|arg| arg == "venv") {
            let environment = PathBuf::from(args.last().expect("venv environment path"));
            let python = environment::environment_python_path(&environment);
            std::fs::create_dir_all(python.parent().unwrap()).unwrap();
            std::fs::write(python, b"fake python").unwrap();
            return Ok(());
        }
        if args.get(1).is_some_and(|arg| arg == "pip") {
            let source = Path::new(args.last().expect("pip source"));
            assert!(source.join("pyproject.toml").is_file());
            assert!(source.join("plugin.py").is_file());
            if self.fail_install {
                return Err("fixture pip failure".into());
            }
        }
        Ok(())
    }
}

fn write_detached_ed25519_signature(dir: &Path, signature_name: &str) -> String {
    std::fs::create_dir_all(dir).unwrap();
    let artifact = std::fs::read(dir.join("plugin.py")).unwrap();
    let pkcs8 =
        Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).expect("generate ed25519 keypair");
    let key_pair = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).expect("parse ed25519 keypair");
    let signature = key_pair.sign(&artifact);
    let signature_text = format!(
        "ed25519:{}\n",
        base64::engine::general_purpose::STANDARD.encode(signature.as_ref())
    );
    std::fs::write(dir.join(signature_name), signature_text).unwrap();
    format!(
        "ed25519:{}",
        base64::engine::general_purpose::STANDARD.encode(key_pair.public_key().as_ref())
    )
}

fn generate_ed25519_public_key() -> String {
    let pkcs8 =
        Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).expect("generate ed25519 keypair");
    let key_pair = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).expect("parse ed25519 keypair");
    format!(
        "ed25519:{}",
        base64::engine::general_purpose::STANDARD.encode(key_pair.public_key().as_ref())
    )
}

#[test]
fn trust_failure_messages_and_codes_cover_all_variants() {
    let path = PathBuf::from("/tmp/plugin.py");
    let signature_path = PathBuf::from("/tmp/plugin.py.sig");
    let cases = vec![
        (
            trust::DynamicPluginTrustFailure::MissingArtifact,
            "integrity_failed",
            "missing source.artifact",
        ),
        (
            trust::DynamicPluginTrustFailure::MissingIntegrityDigest,
            "integrity_failed",
            "missing integrity.sha256",
        ),
        (
            trust::DynamicPluginTrustFailure::ArtifactRead {
                path: path.clone(),
                error: "boom".into(),
            },
            "integrity_failed",
            "could not be read for trust verification",
        ),
        (
            trust::DynamicPluginTrustFailure::IntegrityMismatch {
                path: path.clone(),
                expected: "sha256:expected".into(),
                actual: "sha256:actual".into(),
            },
            "integrity_failed",
            "failed integrity verification",
        ),
        (
            trust::DynamicPluginTrustFailure::MissingSignature,
            "attestation_failed",
            "requires integrity.signature",
        ),
        (
            trust::DynamicPluginTrustFailure::MissingTrustedKeys,
            "attestation_failed",
            "no trusted_public_keys",
        ),
        (
            trust::DynamicPluginTrustFailure::SignatureRead {
                path: signature_path.clone(),
                error: "nope".into(),
            },
            "attestation_failed",
            "signature /tmp/plugin.py.sig could not be read",
        ),
        (
            trust::DynamicPluginTrustFailure::SignatureVerification {
                path: signature_path,
                parse_errors: vec!["bad key".into()],
            },
            "attestation_failed",
            "key parse errors: bad key",
        ),
    ];

    for (failure, code, snippet) in cases {
        assert_eq!(failure.refusal_code(), code);
        let rendered = failure.display("acme.coverage").to_string();
        assert!(rendered.contains("acme.coverage"), "{rendered}");
        assert!(rendered.contains(snippet), "{rendered}");
    }
}

#[test]
fn trust_last_error_preserves_integrity_code_under_signature_policy() {
    let trust = EvaluatedDynamicPluginTrust {
        integrity: DynamicPluginCheckState::Invalid,
        authenticity: DynamicPluginCheckState::Unknown,
        failure: Some(trust::DynamicPluginTrustFailure::IntegrityMismatch {
            path: PathBuf::from("/tmp/plugin.py"),
            expected: "sha256:expected".into(),
            actual: "sha256:actual".into(),
        }),
    };

    let error = trust
        .last_error("acme.coverage")
        .expect("integrity mismatch should persist an error");
    assert_eq!(error.phase, DynamicPluginFailurePhase::Validation);
    assert_eq!(error.code, "integrity_failed");
    assert!(error.message.contains("acme.coverage"));
    assert!(error.message.contains("failed integrity verification"));
}

#[test]
fn trust_evaluation_short_circuits_when_policy_is_blocked() {
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugins").join("acme");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest_path = write_dynamic_manifest(&plugin_dir, "acme.blocked-short-circuit");

    let (manifest, manifest_ref) = DynamicPluginManifest::load_from_path(&manifest_path)
        .map_err(|error| CliError::Config(error.to_string()))
        .unwrap();
    let blocked_policy = crate::plugins::policy::EvaluatedDynamicPluginHostPolicy {
        native_diagnostics_read_context: false,
        policy_satisfied: false,
        startup_class: nemo_relay_plugin_host::dynamic::DynamicPluginStartupClass::Required,
        attestation_mode:
            nemo_relay_plugin_host::dynamic::DynamicPluginAttestationMode::SignatureRequired,
        artifact_sha256: None,
        unpinned_id_exception: false,
        trusted_public_keys: Vec::new(),
        failure: Some(crate::plugins::policy::DynamicPluginHostPolicyFailure::Blocked),
    };

    let trust = evaluate_dynamic_plugin_trust(&manifest, &manifest_ref, &blocked_policy);

    assert_eq!(trust.integrity, DynamicPluginCheckState::Unknown);
    assert_eq!(trust.authenticity, DynamicPluginCheckState::Unknown);
    assert!(trust.failure().is_none());
}

fn write_native_dynamic_manifest(dir: &Path, plugin_id: &str) -> PathBuf {
    let artifact_body = b"native plugin fixture";
    std::fs::write(dir.join("libfixture_native.so"), artifact_body).unwrap();
    let digest = format!(
        "sha256:{}",
        Sha256::digest(artifact_body)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    );
    let manifest_path = dir.join("relay-plugin.toml");
    std::fs::write(
        &manifest_path,
        format!(
            r#"
manifest_version = 1

[plugin]
id = "{plugin_id}"
kind = "rust_dynamic"

[compat]
relay = ">=1.1.0,<2.0"
native_api = "v1.0"

[defaults]
enabled = false

[capabilities]
items = ["plugin_native"]

[source]
artifact = "libfixture_native.so"

[integrity]
sha256 = "{digest}"

[load]
library = "libfixture_native.so"
"#,
            digest = digest,
        ),
    )
    .unwrap();
    manifest_path
}

fn materialize_native_example_manifest(dir: &Path) -> (PathBuf, PathBuf) {
    let artifact_name = format!(
        "{}nemo_relay_rust_native_plugin_example{}",
        std::env::consts::DLL_PREFIX,
        std::env::consts::DLL_SUFFIX
    );
    let artifact_relative = Path::new("target").join("debug").join(&artifact_name);
    let artifact_path = dir.join(&artifact_relative);
    std::fs::create_dir_all(artifact_path.parent().unwrap()).unwrap();
    let artifact_body = b"native plugin example fixture";
    std::fs::write(&artifact_path, artifact_body).unwrap();
    let digest = Sha256::digest(artifact_body)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();

    let repository_root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let template = std::fs::read_to_string(
        repository_root.join("examples/rust-native-plugin/relay-plugin.toml"),
    )
    .unwrap();
    let config_schema =
        std::fs::read(repository_root.join("examples/rust-native-plugin/config.schema.json"))
            .unwrap();
    let manifest = template
        .replace("<platform-library-file>", &artifact_name)
        .replace("<artifact-sha256>", &digest);
    let manifest_path = dir.join("relay-plugin.toml");
    std::fs::write(&manifest_path, manifest).unwrap();
    std::fs::write(dir.join("config.schema.json"), config_schema).unwrap();
    (manifest_path, artifact_path)
}

#[test]
fn tracked_native_plugin_example_registers_under_explicit_unsigned_policy() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("native-example");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    materialize_native_example_manifest(&plugin_dir);

    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &GatewayOverrides::default(),
    )
    .unwrap();

    let resolved = resolve_plugins_config(None).unwrap();
    assert_eq!(resolved.dynamic_plugins.len(), 1);
    assert_eq!(
        resolved.dynamic_plugins[0].plugin_id,
        "examples.rust_native_policy"
    );
}

#[test]
fn tracked_native_plugin_example_rejects_tampered_artifact() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("native-example");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let (_, artifact_path) = materialize_native_example_manifest(&plugin_dir);
    std::fs::write(artifact_path, b"tampered native plugin example fixture").unwrap();

    let error = add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &GatewayOverrides::default(),
    )
    .unwrap_err();

    match error {
        CliError::PluginLifecycle {
            kind: PluginLifecycleFailureKind::Refused,
            code: Some("integrity_failed"),
            message,
            ..
        } => assert!(message.contains("failed integrity verification")),
        other => panic!("unexpected integrity add error: {other}"),
    }
    assert!(
        resolve_plugins_config(None)
            .unwrap()
            .dynamic_plugins
            .is_empty()
    );
}

#[cfg(unix)]
#[test]
fn activation_snapshot_never_rereads_replaced_or_oversized_worker_code() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugin");
    let worker_dir = temp.path().join("worker-runtime");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&worker_dir).unwrap();
    let artifact_path = worker_dir.join("worker.sh");
    let safe_worker = "#!/bin/sh\nexit 1\n".to_string();
    std::fs::write(&artifact_path, &safe_worker).unwrap();
    std::fs::write(worker_dir.join("resource.txt"), b"expected\n").unwrap();
    std::fs::set_permissions(&artifact_path, std::fs::Permissions::from_mode(0o755)).unwrap();
    let digest = Sha256::digest(safe_worker.as_bytes())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let manifest_path = plugin_dir.join("relay-plugin.toml");
    std::fs::write(
        &manifest_path,
        format!(
            r#"manifest_version = 1

[plugin]
id = "acme.snapshot-race"
kind = "worker"

[compat]
relay = ">=1.1.0,<2.0"
worker_protocol = "nvidia.nemo.relay.worker.v1"

[defaults]
enabled = false

[capabilities]
items = ["plugin_worker"]

[source]
artifact = "../worker-runtime/worker.sh"

[integrity]
sha256 = "sha256:{digest}"

[load]
runtime = "command"
entrypoint = "../worker-runtime/worker.sh"
"#
        ),
    )
    .unwrap();
    let snapshot = DynamicPluginActivationSnapshot::create(
        manifest_path.to_string_lossy().as_ref(),
        "acme.snapshot-race",
        DynamicPluginKind::Worker,
        None,
        &snapshot_fixture_policy(),
    )
    .unwrap();
    assert_eq!(
        std::fs::read(
            snapshot
                .root
                .path()
                .join("external-entrypoint/resource.txt")
        )
        .unwrap(),
        b"expected\n"
    );
    let (activation_manifest, _) =
        DynamicPluginManifest::load_from_path(PathBuf::from(snapshot.activation_manifest_ref()))
            .unwrap();
    let activation_artifact = activation_manifest
        .source
        .as_ref()
        .and_then(|source| source.artifact.as_deref())
        .unwrap();
    let DynamicPluginManifestLoad::Worker(activation_load) = &activation_manifest.load else {
        panic!("command activation must retain a worker load contract");
    };
    assert_eq!(
        Some(activation_artifact),
        activation_load.entrypoint.as_deref(),
        "the integrity-checked artifact and executed entrypoint must be one snapshot file"
    );
    let source_closure_digest =
        dynamic_plugin_runtime_closure_digest(manifest_path.to_string_lossy().as_ref(), None)
            .unwrap();
    assert_eq!(snapshot.closure_digest(), source_closure_digest);

    let marker = temp.path().join("replaced-worker-executed");
    std::fs::write(
        &artifact_path,
        format!("#!/bin/sh\ntouch {}\nexit 1\n", marker.display()),
    )
    .unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&artifact_path)
        .unwrap()
        .set_len(crate::filesystem::bounded::MAX_BOUNDED_FILE_BYTES + 1)
        .unwrap();
    std::fs::set_permissions(&artifact_path, std::fs::Permissions::from_mode(0o755)).unwrap();
    std::fs::write(&manifest_path, b"not valid TOML").unwrap();
    std::fs::OpenOptions::new()
        .write(true)
        .open(&manifest_path)
        .unwrap()
        .set_len(crate::filesystem::bounded::MAX_BOUNDED_FILE_BYTES + 1)
        .unwrap();

    let error = match load_worker_plugins(vec![WorkerPluginLoadSpec {
        plugin_id: "acme.snapshot-race".into(),
        manifest_ref: snapshot.activation_manifest_ref(),
        environment_ref: None,
        config: Map::new(),
    }]) {
        Ok(_) => panic!("safe snapshot worker unexpectedly activated"),
        Err(error) => error.to_string(),
    };

    assert!(
        !marker.exists(),
        "the replaced original worker was executed"
    );
    assert!(!error.contains("invalid relay-plugin.toml"), "{error}");
    assert!(!error.contains("exceeds the"), "{error}");
}

#[cfg(unix)]
#[test]
fn activation_snapshot_detects_mutation_of_the_runtime_copy() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().unwrap();
    let manifest_path = write_native_dynamic_manifest(temp.path(), "acme.snapshot-mutation");
    let snapshot = DynamicPluginActivationSnapshot::create(
        manifest_path.to_string_lossy().as_ref(),
        "acme.snapshot-mutation",
        DynamicPluginKind::RustDynamic,
        None,
        &snapshot_fixture_policy(),
    )
    .unwrap();
    std::fs::set_permissions(snapshot.root.path(), std::fs::Permissions::from_mode(0o700)).unwrap();
    std::fs::set_permissions(
        snapshot.activation_manifest.parent().unwrap(),
        std::fs::Permissions::from_mode(0o700),
    )
    .unwrap();
    std::fs::set_permissions(
        &snapshot.activation_manifest,
        std::fs::Permissions::from_mode(0o600),
    )
    .unwrap();
    std::fs::write(&snapshot.activation_manifest, b"replaced").unwrap();

    let error = snapshot.verify_current().unwrap_err().to_string();
    assert!(error.contains("changed before code load"), "{error}");
}

#[test]
fn activation_snapshot_keeps_adjacent_native_dependencies_for_external_load_target() {
    let temp = tempfile::tempdir().unwrap();
    let manifest_dir = temp.path().join("plugin");
    let native_dir = temp.path().join("native-runtime");
    std::fs::create_dir_all(&manifest_dir).unwrap();
    std::fs::create_dir_all(&native_dir).unwrap();
    let library = native_dir.join("libfixture_native.so");
    let library_bytes = b"native plugin fixture";
    std::fs::write(&library, library_bytes).unwrap();
    std::fs::write(
        native_dir.join("libadjacent_dependency.so"),
        b"adjacent dependency",
    )
    .unwrap();
    let digest = Sha256::digest(library_bytes)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let manifest_path = manifest_dir.join("relay-plugin.toml");
    std::fs::write(
        &manifest_path,
        format!(
            r#"manifest_version = 1

[plugin]
id = "acme.external-native-closure"
kind = "rust_dynamic"

[compat]
relay = ">=1.1.0,<2.0"
native_api = "v1.0"

[defaults]
enabled = false

[capabilities]
items = ["plugin_native"]

[source]
artifact = "../native-runtime/libfixture_native.so"

[integrity]
sha256 = "sha256:{digest}"

[load]
library = "../native-runtime/libfixture_native.so"
"#,
        ),
    )
    .unwrap();

    let snapshot = DynamicPluginActivationSnapshot::create(
        manifest_path.to_string_lossy().as_ref(),
        "acme.external-native-closure",
        DynamicPluginKind::RustDynamic,
        None,
        &snapshot_fixture_policy(),
    )
    .unwrap();

    assert!(
        snapshot
            .root
            .path()
            .join("external-library/libadjacent_dependency.so")
            .is_file()
    );
    assert_eq!(
        snapshot.closure_digest(),
        dynamic_plugin_runtime_closure_digest(manifest_path.to_string_lossy().as_ref(), None)
            .unwrap()
    );
}

#[test]
fn activation_snapshot_and_python_attestation_enforce_exact_directory_depth_boundary() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let plugin_dir = temp.path().join("deep-plugin");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest_path = write_native_dynamic_manifest(&plugin_dir, "acme.deep-closure");
    let mut deep_plugin_path = plugin_dir.clone();
    for _ in 1..MAX_SNAPSHOT_DEPTH {
        deep_plugin_path.push("d");
    }
    std::fs::create_dir_all(&deep_plugin_path).unwrap();

    dynamic_plugin_runtime_closure_digest(manifest_path.to_string_lossy().as_ref(), None).unwrap();
    DynamicPluginActivationSnapshot::create(
        manifest_path.to_string_lossy().as_ref(),
        "acme.deep-closure",
        DynamicPluginKind::RustDynamic,
        None,
        &snapshot_fixture_policy(),
    )
    .unwrap();

    deep_plugin_path.push("too-deep");
    std::fs::create_dir(&deep_plugin_path).unwrap();

    let error =
        dynamic_plugin_runtime_closure_digest(manifest_path.to_string_lossy().as_ref(), None)
            .unwrap_err()
            .to_string();
    assert!(error.contains("traversal depth"), "{error}");

    let error = DynamicPluginActivationSnapshot::create(
        manifest_path.to_string_lossy().as_ref(),
        "acme.deep-closure",
        DynamicPluginKind::RustDynamic,
        None,
        &snapshot_fixture_policy(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("traversal depth"), "{error}");

    let environment_path = temp.path().join("deep-environment");
    let mut deep_environment_path = environment_path.clone();
    for _ in 1..environment::MAX_ENVIRONMENT_DEPTH {
        deep_environment_path.push("d");
    }
    std::fs::create_dir_all(&deep_environment_path).unwrap();
    environment::write_environment_attestation(&environment_path, "sha256:fixture-source-artifact")
        .unwrap();

    deep_environment_path.push("too-deep");
    std::fs::create_dir(&deep_environment_path).unwrap();
    let error = environment::write_environment_attestation(
        &environment_path,
        "sha256:fixture-source-artifact",
    )
    .unwrap_err();
    assert!(error.contains("traversal depth"), "{error}");
}

#[test]
fn runtime_directory_collection_rejects_before_exceeding_bounded_sort_capacity() {
    let temp = tempfile::tempdir().unwrap();
    for name in ["one", "two", "three"] {
        std::fs::write(temp.path().join(name), name).unwrap();
    }

    let error = bounded_runtime_directory_entries(temp.path(), 2)
        .unwrap_err()
        .to_string();

    assert!(
        error.contains("entry activation snapshot budget"),
        "{error}"
    );
}

#[test]
fn activation_snapshot_budgets_reject_entry_and_byte_overflow() {
    let path = Path::new("fixture");
    let mut entry_budget = SnapshotBudget::default();
    let entry_error = entry_budget
        .record_entries(path, MAX_SNAPSHOT_FILES + 1)
        .unwrap_err()
        .to_string();
    assert!(
        entry_error.contains("entry activation snapshot budget"),
        "{entry_error}"
    );

    let mut byte_budget = SnapshotBudget::default();
    let byte_error = byte_budget
        .record_bytes(
            path,
            usize::try_from(crate::filesystem::bounded::MAX_BOUNDED_FILE_BYTES).unwrap() + 1,
        )
        .unwrap_err()
        .to_string();
    assert!(
        byte_error.contains("byte activation snapshot budget"),
        "{byte_error}"
    );

    let mut closure = RuntimeClosureSources {
        entries: MAX_SNAPSHOT_FILES,
        ..RuntimeClosureSources::default()
    };
    let closure_error = closure.record_entry().unwrap_err().to_string();
    assert!(
        closure_error.contains("entry activation snapshot budget"),
        "{closure_error}"
    );
}

#[test]
fn activation_snapshot_rejects_identity_mismatch_missing_files_and_policy_denial() {
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugin");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest = write_dynamic_manifest(&plugin_dir, "acme.snapshot-contracts");

    let identity_error = DynamicPluginActivationSnapshot::create(
        manifest.to_string_lossy().as_ref(),
        "acme.other-plugin",
        DynamicPluginKind::Worker,
        None,
        &crate::plugins::policy::DynamicPluginHostPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        identity_error.contains("identity changed"),
        "{identity_error}"
    );

    let contents = std::fs::read_to_string(&manifest).unwrap();
    std::fs::write(
        &manifest,
        contents.replace("entrypoint = \"plugin.py\"", "entrypoint = \"other.py\""),
    )
    .unwrap();
    std::fs::write(plugin_dir.join("other.py"), b"print('other')\n").unwrap();
    let entrypoint_error = DynamicPluginActivationSnapshot::create(
        manifest.to_string_lossy().as_ref(),
        "acme.snapshot-contracts",
        DynamicPluginKind::Worker,
        None,
        &crate::plugins::policy::DynamicPluginHostPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        entrypoint_error.contains("integrity-checked source.artifact"),
        "{entrypoint_error}"
    );
    let closure_error =
        dynamic_plugin_runtime_closure_digest(manifest.to_string_lossy().as_ref(), None)
            .unwrap_err()
            .to_string();
    assert!(
        closure_error.contains("integrity-checked source.artifact"),
        "{closure_error}"
    );

    std::fs::write(&manifest, contents).unwrap();
    let blocked = crate::plugins::policy::DynamicPluginHostPolicy {
        defaults: crate::plugins::policy::DynamicPluginHostPolicyEffect {
            allowed: Some(false),
            ..crate::plugins::policy::DynamicPluginHostPolicyEffect::default()
        },
        ..crate::plugins::policy::DynamicPluginHostPolicy::default()
    };
    let policy_error = DynamicPluginActivationSnapshot::create(
        manifest.to_string_lossy().as_ref(),
        "acme.snapshot-contracts",
        DynamicPluginKind::Worker,
        None,
        &blocked,
    )
    .unwrap_err()
    .to_string();
    assert!(
        policy_error.contains("violates host policy"),
        "{policy_error}"
    );

    std::fs::remove_file(plugin_dir.join("plugin.py")).unwrap();
    let missing_error = DynamicPluginActivationSnapshot::create(
        manifest.to_string_lossy().as_ref(),
        "acme.snapshot-contracts",
        DynamicPluginKind::Worker,
        None,
        &crate::plugins::policy::DynamicPluginHostPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        missing_error.contains("failed to normalize"),
        "{missing_error}"
    );
}

#[test]
fn activation_snapshot_copies_declared_signature_into_stable_identity() {
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugin");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest = write_dynamic_manifest_with_options(
        &plugin_dir,
        "acme.signed-snapshot",
        &["plugin_worker"],
        Some("plugin.py.sig"),
    );
    std::fs::write(plugin_dir.join("plugin.py.sig"), b"fixture signature\n").unwrap();

    let snapshot = DynamicPluginActivationSnapshot::create(
        manifest.to_string_lossy().as_ref(),
        "acme.signed-snapshot",
        DynamicPluginKind::Worker,
        None,
        &snapshot_fixture_policy(),
    )
    .unwrap();

    let signature_logical = snapshot
        .identity_files
        .keys()
        .find(|path| path.ends_with("plugin.py.sig"))
        .cloned()
        .expect("signature is part of the stable snapshot identity");
    assert!(snapshot.identity_file(&signature_logical).is_some());
    assert_eq!(
        snapshot.closure_digest(),
        dynamic_plugin_runtime_closure_digest(manifest.to_string_lossy().as_ref(), None).unwrap()
    );
}

#[test]
fn activation_snapshot_retains_native_dependency_signature_evidence() {
    let temp = tempfile::tempdir().unwrap();
    let directory = temp.path().join("plugin");
    std::fs::create_dir_all(&directory).unwrap();
    let manifest = write_native_dynamic_manifest(&directory, "acme.dependency-signature");
    std::fs::write(directory.join("helper.so"), b"dependency").unwrap();
    let signature = temp.path().join("helper.sig");
    std::fs::write(&signature, b"dependency signature").unwrap();
    let text = std::fs::read_to_string(&manifest).unwrap();
    let digest = Sha256::digest(b"dependency")
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    std::fs::write(&manifest, format!("{text}\n[integrity.dependencies.\"helper.so\"]\nsha256 = \"sha256:{digest}\"\nsignature = \"../helper.sig\"\n")).unwrap();
    let snapshot = DynamicPluginActivationSnapshot::create(
        manifest.to_str().unwrap(),
        "acme.dependency-signature",
        DynamicPluginKind::RustDynamic,
        None,
        &snapshot_fixture_policy(),
    )
    .unwrap();
    let (captured, _) =
        DynamicPluginManifest::load_from_path(&snapshot.activation_manifest).unwrap();
    let copied = captured.integrity.unwrap().dependencies["helper.so"]
        .signature
        .clone()
        .unwrap();
    std::fs::write(&signature, b"replacement").unwrap();
    assert_eq!(std::fs::read(copied).unwrap(), b"dependency signature");
    assert_ne!(
        snapshot.closure_digest(),
        dynamic_plugin_runtime_closure_digest(manifest.to_str().unwrap(), None).unwrap()
    );
}

/// External signatures with equal filenames keep separate captured bytes and closure identities.
#[test]
fn activation_snapshot_distinguishes_external_signature_sources_with_equal_names() {
    let temp = tempfile::tempdir().unwrap();
    let directory = temp.path().join("plugin");
    let signatures = temp.path().join("signatures");
    for path in [
        &directory,
        &signatures.join("main"),
        &signatures.join("dependency"),
    ] {
        std::fs::create_dir_all(path).unwrap();
    }
    let manifest = write_native_dynamic_manifest(&directory, "acme.distinct-signatures");
    let main_signature = signatures.join("main/plugin.sig");
    let dependency_signature = signatures.join("dependency/plugin.sig");
    std::fs::write(&main_signature, b"main signature").unwrap();
    std::fs::write(&dependency_signature, b"dependency signature").unwrap();
    std::fs::write(directory.join("helper.so"), b"dependency").unwrap();
    let text = std::fs::read_to_string(&manifest).unwrap().replace(
        "[integrity]",
        "[integrity]\nsignature = \"../signatures/main/plugin.sig\"",
    );
    let digest = Sha256::digest(b"dependency")
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    std::fs::write(&manifest, format!("{text}\n[integrity.dependencies.\"helper.so\"]\nsha256 = \"sha256:{digest}\"\nsignature = \"../signatures/dependency/plugin.sig\"\n")).unwrap();
    let snapshot = DynamicPluginActivationSnapshot::create(
        manifest.to_str().unwrap(),
        "acme.distinct-signatures",
        DynamicPluginKind::RustDynamic,
        None,
        &snapshot_fixture_policy(),
    )
    .unwrap();
    let (captured, _) =
        DynamicPluginManifest::load_from_path(&snapshot.activation_manifest).unwrap();
    let integrity = captured.integrity.unwrap();
    let main_copy = integrity.signature.unwrap();
    let dependency_copy = integrity.dependencies["helper.so"]
        .signature
        .as_ref()
        .unwrap();
    assert_ne!(&main_copy, dependency_copy);
    assert_eq!(std::fs::read(&main_copy).unwrap(), b"main signature");
    assert_eq!(
        std::fs::read(dependency_copy).unwrap(),
        b"dependency signature"
    );
    assert_eq!(
        snapshot.closure_digest(),
        dynamic_plugin_runtime_closure_digest(manifest.to_str().unwrap(), None).unwrap()
    );
    std::fs::write(&main_signature, b"changed main signature").unwrap();
    std::fs::write(&dependency_signature, b"changed dependency signature").unwrap();
    assert_eq!(std::fs::read(main_copy).unwrap(), b"main signature");
    assert_eq!(
        std::fs::read(dependency_copy).unwrap(),
        b"dependency signature"
    );
    assert_ne!(
        snapshot.closure_digest(),
        dynamic_plugin_runtime_closure_digest(manifest.to_str().unwrap(), None).unwrap()
    );
}

#[test]
fn python_snapshot_contract_requires_environment_and_trusted_source_digest() {
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugin");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest = write_python_dynamic_manifest(&plugin_dir, "acme.python-contract");

    let snapshot_error = DynamicPluginActivationSnapshot::create(
        manifest.to_string_lossy().as_ref(),
        "acme.python-contract",
        DynamicPluginKind::Worker,
        None,
        &crate::plugins::policy::DynamicPluginHostPolicy::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        snapshot_error.contains("no managed environment"),
        "{snapshot_error}"
    );
    let closure_error =
        dynamic_plugin_runtime_closure_digest(manifest.to_string_lossy().as_ref(), None)
            .unwrap_err()
            .to_string();
    assert!(
        closure_error.contains("no managed environment"),
        "{closure_error}"
    );

    let contents = std::fs::read_to_string(&manifest).unwrap();
    let integrity = contents
        .find("[integrity]")
        .expect("fixture has integrity section");
    let load = contents.find("[load]").expect("fixture has load section");
    std::fs::write(
        &manifest,
        format!("{}{}", &contents[..integrity], &contents[load..]),
    )
    .unwrap();
    let digest_error = dynamic_plugin_runtime_closure_digest(
        manifest.to_string_lossy().as_ref(),
        Some(temp.path().join("environment").to_string_lossy().as_ref()),
    )
    .unwrap_err()
    .to_string();
    assert!(
        digest_error.contains("requires integrity.sha256"),
        "{digest_error}"
    );
}

#[cfg(unix)]
#[test]
fn snapshot_directory_copy_preserves_python_launcher_and_rejects_special_entries() {
    use std::ffi::CString;
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("environment");
    let bin = source.join("bin");
    std::fs::create_dir_all(&bin).unwrap();
    let interpreter = temp.path().join("managed-python");
    std::fs::write(&interpreter, b"python").unwrap();
    symlink(&interpreter, bin.join("python3.11")).unwrap();
    let destination = temp.path().join("snapshot");
    let mut copied = HashMap::new();
    let mut budget = SnapshotBudget::default();

    copy_snapshot_directory(
        &source,
        &destination,
        &mut copied,
        &mut budget,
        false,
        &mut Vec::new(),
    )
    .unwrap();

    assert!(
        std::fs::symlink_metadata(destination.join("bin/python3.11"))
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert!(!is_python_venv_launcher(Path::new("/")));

    let fifo_source = temp.path().join("fifo-source");
    std::fs::create_dir(&fifo_source).unwrap();
    let fifo = fifo_source.join("worker.pipe");
    let fifo_c = CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
    // SAFETY: `fifo_c` is a valid NUL-terminated path and the mode contains only permission bits.
    assert_eq!(unsafe { libc::mkfifo(fifo_c.as_ptr(), 0o600) }, 0);
    let special_error = copy_snapshot_directory(
        &fifo_source,
        &temp.path().join("fifo-snapshot"),
        &mut HashMap::new(),
        &mut SnapshotBudget::default(),
        false,
        &mut Vec::new(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        special_error.contains("regular file or directory"),
        "{special_error}"
    );

    let regular = temp.path().join("regular");
    std::fs::write(&regular, b"regular").unwrap();
    let destination_directory = temp.path().join("destination-directory");
    std::fs::create_dir(&destination_directory).unwrap();
    let write_error = copy_snapshot_regular_file(
        &regular,
        &destination_directory,
        &mut HashMap::new(),
        &mut SnapshotBudget::default(),
        "fixture",
    )
    .unwrap_err()
    .to_string();
    assert!(write_error.contains("failed to write dynamic plugin snapshot file"));
}

#[cfg(unix)]
#[test]
fn snapshot_directory_walk_rejects_missing_cycles_dangling_links_and_depth() {
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().unwrap();
    let missing = temp.path().join("missing");
    let normalization_error = copy_snapshot_directory(
        &missing,
        &temp.path().join("destination"),
        &mut HashMap::new(),
        &mut SnapshotBudget::default(),
        false,
        &mut Vec::new(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        normalization_error.contains("failed to normalize"),
        "{normalization_error}"
    );

    let source = temp.path().join("source");
    std::fs::create_dir(&source).unwrap();
    let canonical = source.canonicalize().unwrap();
    let cycle_error = copy_snapshot_directory_contents(
        &source,
        &temp.path().join("cycle-destination"),
        &mut HashMap::new(),
        &mut SnapshotBudget::default(),
        false,
        &mut vec![canonical.clone()],
    )
    .unwrap_err()
    .to_string();
    assert!(cycle_error.contains("symlink cycle"), "{cycle_error}");

    let destination_file = temp.path().join("destination-file");
    std::fs::write(&destination_file, b"file").unwrap();
    let destination_error = copy_snapshot_directory_contents(
        &source,
        &destination_file,
        &mut HashMap::new(),
        &mut SnapshotBudget::default(),
        false,
        &mut Vec::new(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        destination_error.contains("failed to create"),
        "{destination_error}"
    );

    symlink(temp.path().join("absent-target"), source.join("dangling")).unwrap();
    let dangling_error = copy_snapshot_directory(
        &source,
        &temp.path().join("dangling-destination"),
        &mut HashMap::new(),
        &mut SnapshotBudget::default(),
        false,
        &mut Vec::new(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        dangling_error.contains("failed to resolve"),
        "{dangling_error}"
    );

    let closure_cycle = collect_runtime_closure_directory_contents(
        &source,
        Path::new("runtime"),
        false,
        &mut vec![canonical],
        &mut RuntimeClosureSources::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(closure_cycle.contains("symlink cycle"), "{closure_cycle}");

    let depth_error = collect_snapshot_files(
        &source,
        &source,
        &mut Vec::new(),
        Some(MAX_SNAPSHOT_DEPTH),
        &mut 0,
    )
    .unwrap_err()
    .to_string();
    assert!(depth_error.contains("traversal depth"), "{depth_error}");
}

#[cfg(unix)]
#[test]
fn snapshot_file_and_closure_helpers_cover_external_and_invalid_sources() {
    use std::ffi::CString;
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugin");
    std::fs::create_dir(&plugin_dir).unwrap();
    let manifest = plugin_dir.join("relay-plugin.toml");
    std::fs::write(&manifest, b"fixture").unwrap();
    let root = temp.path().join("snapshot");
    std::fs::create_dir(&root).unwrap();

    let missing_error = copy_snapshot_file(
        &root,
        &manifest,
        "missing.bin",
        "artifact",
        &mut HashMap::new(),
        &mut SnapshotBudget::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        missing_error.contains("failed to normalize"),
        "{missing_error}"
    );

    let root_error = copy_snapshot_file(
        &root,
        &manifest,
        "/",
        "library",
        &mut HashMap::new(),
        &mut SnapshotBudget::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        root_error.contains("has no parent directory"),
        "{root_error}"
    );

    let external = temp.path().join("external-artifact.bin");
    std::fs::write(&external, b"external artifact").unwrap();
    let (logical, canonical, copied) = copy_snapshot_file(
        &root,
        &manifest,
        external.to_string_lossy().as_ref(),
        "artifact",
        &mut HashMap::new(),
        &mut SnapshotBudget::default(),
    )
    .unwrap();
    assert_eq!(logical, external);
    assert_eq!(canonical, external.canonicalize().unwrap());
    assert_eq!(std::fs::read(copied).unwrap(), b"external artifact");

    let mut closure = RuntimeClosureSources::default();
    let closure_missing =
        collect_declared_runtime_closure_file(&manifest, "missing.bin", "artifact", &mut closure)
            .unwrap_err()
            .to_string();
    assert!(
        closure_missing.contains("failed to normalize"),
        "{closure_missing}"
    );
    let closure_root =
        collect_declared_runtime_closure_file(&manifest, "/", "library", &mut closure)
            .unwrap_err()
            .to_string();
    assert!(
        closure_root.contains("has no parent directory"),
        "{closure_root}"
    );
    collect_declared_runtime_closure_file(
        &manifest,
        external.to_string_lossy().as_ref(),
        "artifact",
        &mut closure,
    )
    .unwrap();
    assert!(
        closure
            .files
            .keys()
            .any(|path| path.ends_with("external-artifact.bin"))
    );

    let missing_directory_error = collect_runtime_closure_directory_contents(
        &temp.path().join("missing-directory"),
        Path::new("runtime"),
        false,
        &mut Vec::new(),
        &mut RuntimeClosureSources::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        missing_directory_error.contains("failed to normalize"),
        "{missing_directory_error}"
    );

    let walk = temp.path().join("walk");
    std::fs::create_dir(&walk).unwrap();
    std::fs::create_dir(walk.join("__pycache__")).unwrap();
    std::fs::write(walk.join("cached.pyc"), b"cache").unwrap();
    std::fs::write(walk.join("module.py"), b"module").unwrap();
    let mut skipped = RuntimeClosureSources::default();
    collect_runtime_closure_directory(
        &walk,
        Path::new("runtime"),
        true,
        &mut Vec::new(),
        &mut skipped,
    )
    .unwrap();
    assert_eq!(skipped.files.len(), 1);
    assert!(skipped.files.contains_key(Path::new("runtime/module.py")));

    symlink(temp.path().join("absent"), walk.join("dangling")).unwrap();
    let dangling_error = collect_runtime_closure_directory(
        &walk,
        Path::new("runtime"),
        false,
        &mut Vec::new(),
        &mut RuntimeClosureSources::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        dangling_error.contains("failed to resolve"),
        "{dangling_error}"
    );
    std::fs::remove_file(walk.join("dangling")).unwrap();

    let fifo = walk.join("worker.pipe");
    let fifo_c = CString::new(fifo.as_os_str().as_encoded_bytes()).unwrap();
    // SAFETY: `fifo_c` is a valid NUL-terminated path and the mode contains only permission bits.
    assert_eq!(unsafe { libc::mkfifo(fifo_c.as_ptr(), 0o600) }, 0);
    let fifo_error = collect_runtime_closure_directory(
        &walk,
        Path::new("runtime"),
        false,
        &mut Vec::new(),
        &mut RuntimeClosureSources::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        fifo_error.contains("regular file or directory"),
        "{fifo_error}"
    );

    let one_file = temp.path().join("one-file");
    std::fs::create_dir(&one_file).unwrap();
    std::fs::write(one_file.join("entry"), b"entry").unwrap();
    let mut entries = MAX_SNAPSHOT_FILES;
    let entry_error =
        collect_snapshot_files(&one_file, &one_file, &mut Vec::new(), None, &mut entries)
            .unwrap_err()
            .to_string();
    assert!(entry_error.contains("verification budget"), "{entry_error}");

    make_snapshot_removable(&temp.path().join("already-removed"));
}

#[test]
fn python_environment_entry_budget_counts_skipped_cache_entries() {
    let temp = tempfile::tempdir().unwrap();
    std::fs::write(temp.path().join("ignored.pyc"), b"cache").unwrap();
    std::fs::write(temp.path().join("module.py"), b"module").unwrap();
    std::fs::write(temp.path().join("metadata.txt"), b"metadata").unwrap();

    let error =
        environment::test_environment_tree_digest_with_entry_limit(temp.path(), 2).unwrap_err();

    assert!(error.contains("2-entry attestation budget"), "{error}");
}

#[cfg(unix)]
#[test]
fn python_environment_byte_budget_counts_internal_directory_alias_once() {
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().unwrap();
    let environment_path = temp.path().join("environment");
    let site_packages = environment_path.join("lib/python3.11/site-packages");
    std::fs::create_dir_all(&site_packages).unwrap();
    let payload = b"installed package";
    let installed = site_packages.join("package.bin");
    std::fs::write(&installed, payload).unwrap();
    symlink("lib", environment_path.join("lib64")).unwrap();

    let error = environment::test_environment_tree_digest_with_budget(
        &environment_path,
        16,
        payload.len() as u64,
    )
    .expect_err("a non-venv lib64 alias must remain inside the byte budget");
    assert!(error.contains("byte attestation budget"), "{error}");

    let pyvenv = b"home = /usr/bin\n";
    std::fs::write(environment_path.join("pyvenv.cfg"), pyvenv).unwrap();
    let byte_budget = (payload.len() + pyvenv.len()) as u64;

    let original =
        environment::test_environment_tree_digest_with_budget(&environment_path, 16, byte_budget)
            .expect("lib64 -> lib must not charge installed files twice");

    let physical_environment = temp.path().join("physical-environment");
    let physical_site_packages = physical_environment.join("lib/python3.11/site-packages");
    let physical_lib64_site_packages = physical_environment.join("lib64/python3.11/site-packages");
    std::fs::create_dir_all(&physical_site_packages).unwrap();
    std::fs::create_dir_all(&physical_lib64_site_packages).unwrap();
    std::fs::write(physical_environment.join("pyvenv.cfg"), pyvenv).unwrap();
    std::fs::write(physical_site_packages.join("package.bin"), payload).unwrap();
    std::fs::write(physical_lib64_site_packages.join("package.bin"), payload).unwrap();
    let physical_digest = environment::test_environment_tree_digest_with_budget(
        &physical_environment,
        16,
        byte_budget + payload.len() as u64,
    )
    .unwrap();
    assert_eq!(
        original, physical_digest,
        "the venv alias must retain its logical lib64 digest entries"
    );

    std::fs::write(&installed, b"changed package!").unwrap();
    let changed =
        environment::test_environment_tree_digest_with_budget(&environment_path, 16, byte_budget)
            .unwrap();
    assert_ne!(original, changed, "aliased content must remain attested");

    symlink("lib", environment_path.join("other-alias")).unwrap();
    let error =
        environment::test_environment_tree_digest_with_budget(&environment_path, 32, byte_budget)
            .expect_err("non-standard aliases must remain inside the byte budget");
    assert!(error.contains("byte attestation budget"), "{error}");
}

#[cfg(unix)]
#[test]
fn python_activation_snapshot_preserves_internal_directory_alias() {
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let environment_path = temp.path().join("environment");
    let site_packages = environment_path.join("lib/python3.11/site-packages");
    std::fs::create_dir_all(&site_packages).unwrap();
    std::fs::write(environment_path.join("pyvenv.cfg"), b"home = /usr/bin\n").unwrap();
    std::fs::write(site_packages.join("package.bin"), b"installed package").unwrap();
    symlink("lib", environment_path.join("lib64")).unwrap();
    let source_digest = "sha256:fixture-source-artifact";
    environment::write_environment_attestation(&environment_path, source_digest).unwrap();

    let snapshot_path = temp.path().join("snapshot");
    copy_snapshot_directory(
        &environment_path,
        &snapshot_path,
        &mut HashMap::new(),
        &mut SnapshotBudget::default(),
        true,
        &mut Vec::new(),
    )
    .unwrap();

    assert!(
        std::fs::symlink_metadata(snapshot_path.join("lib64"))
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(
        std::fs::read_link(snapshot_path.join("lib64")).unwrap(),
        Path::new("lib")
    );
    environment::verify_environment_attestation(&snapshot_path, source_digest).unwrap();

    std::fs::write(
        snapshot_path.join("lib/python3.11/site-packages/package.bin"),
        b"tampered package",
    )
    .unwrap();
    assert!(environment::verify_environment_attestation(&snapshot_path, source_digest).is_err());
}

#[test]
fn python_activation_snapshot_is_attested_copied_and_tamper_evident() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let plugin_dir = temp.path().join("python-plugin");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest_path = write_python_dynamic_manifest(&plugin_dir, "acme.python-snapshot");
    let environment_name = Sha256::digest(b"acme.python-snapshot")
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let environment_path = temp
        .path()
        .join(environment::MANAGED_ENVIRONMENTS_DIR)
        .join(environment_name);
    let interpreter = environment::environment_python_path(&environment_path);
    std::fs::create_dir_all(interpreter.parent().unwrap()).unwrap();
    std::fs::write(&interpreter, b"attested interpreter").unwrap();
    let installed_module = environment_path
        .join("site-packages")
        .join("plugin-data.txt");
    std::fs::create_dir_all(installed_module.parent().unwrap()).unwrap();
    std::fs::write(&installed_module, b"safe installed module").unwrap();
    // This ordinary grpc package path exceeded MAX_PATH in the old default snapshot layout.
    let grpc_relative = Path::new(
        "Lib/site-packages/grpc/_cython/_cygrpc/private_key_signing/private_key_signer_py_wrapper.cc",
    );
    let grpc_file = environment_path.join(grpc_relative);
    std::fs::create_dir_all(grpc_file.parent().unwrap()).unwrap();
    std::fs::write(&grpc_file, b"grpc package content").unwrap();
    let (manifest, _) = DynamicPluginManifest::load_from_path(&manifest_path).unwrap();
    let source_artifact_sha256 = manifest
        .integrity
        .as_ref()
        .and_then(|integrity| integrity.sha256.as_deref())
        .unwrap();
    environment::write_environment_attestation(&environment_path, source_artifact_sha256).unwrap();

    let snapshot = DynamicPluginActivationSnapshot::create(
        manifest_path.to_string_lossy().as_ref(),
        "acme.python-snapshot",
        DynamicPluginKind::Worker,
        Some(environment_path.to_string_lossy().as_ref()),
        &snapshot_fixture_policy(),
    )
    .unwrap();
    let source_closure_digest = dynamic_plugin_runtime_closure_digest(
        manifest_path.to_string_lossy().as_ref(),
        Some(environment_path.to_string_lossy().as_ref()),
    )
    .unwrap();
    assert_eq!(snapshot.closure_digest(), source_closure_digest);
    let copied_environment = PathBuf::from(snapshot.activation_environment_ref().unwrap());
    assert_ne!(copied_environment, environment_path);
    #[cfg(not(windows))]
    {
        assert_eq!(
            copied_environment.parent().unwrap().file_name(),
            Some(OsStr::new(SNAPSHOT_ENVIRONMENTS_DIR))
        );
        assert_eq!(copied_environment.file_name(), environment_path.file_name());
    }
    #[cfg(windows)]
    assert_eq!(
        copied_environment,
        snapshot.root.path().join(SNAPSHOT_ENVIRONMENTS_DIR)
    );
    assert_eq!(
        std::fs::read(copied_environment.join(grpc_relative)).unwrap(),
        b"grpc package content"
    );
    #[cfg(windows)]
    validate_windows_python_snapshot_path(&copied_environment.join(grpc_relative)).unwrap();
    assert_eq!(
        std::fs::read(copied_environment.join("site-packages/plugin-data.txt")).unwrap(),
        b"safe installed module"
    );
    let load_error = match load_worker_plugins(vec![WorkerPluginLoadSpec {
        plugin_id: "acme.python-snapshot".into(),
        manifest_ref: snapshot.activation_manifest_ref(),
        environment_ref: snapshot.activation_environment_ref().map(ToOwned::to_owned),
        config: Map::new(),
    }]) {
        Ok(_) => panic!("fixture Python worker unexpectedly activated"),
        Err(error) => error.to_string(),
    };
    assert!(
        load_error.contains("not the lifecycle-managed path") == cfg!(windows),
        "{load_error}"
    );

    std::fs::write(&installed_module, b"tampered installed module").unwrap();

    assert!(
        environment::verify_environment_attestation(&environment_path, source_artifact_sha256)
            .is_err()
    );
    assert_eq!(
        std::fs::read(copied_environment.join("site-packages/plugin-data.txt")).unwrap(),
        b"safe installed module"
    );
    snapshot.verify_current().unwrap();
    make_snapshot_removable(snapshot.root.path());
    std::fs::remove_file(copied_environment.join(grpc_relative)).unwrap();
    std::fs::write(copied_environment.join(grpc_relative), b"tampered snapshot").unwrap();
    assert!(snapshot.verify_current().is_err());
    std::fs::write(
        copied_environment.join(grpc_relative),
        b"grpc package content",
    )
    .unwrap();
    snapshot.verify_current().unwrap();
    protect_snapshot_tree(snapshot.root.path()).unwrap();
    dynamic_plugin_runtime_closure_digest(
        manifest_path.to_string_lossy().as_ref(),
        Some(environment_path.to_string_lossy().as_ref()),
    )
    .expect("hook preflight should authenticate the attestation without rehashing the environment");
    let changed_error = DynamicPluginActivationSnapshot::create(
        manifest_path.to_string_lossy().as_ref(),
        "acme.python-snapshot",
        DynamicPluginKind::Worker,
        Some(environment_path.to_string_lossy().as_ref()),
        &snapshot_fixture_policy(),
    )
    .unwrap_err()
    .to_string();
    assert!(
        changed_error.contains("changed after provisioning"),
        "{changed_error}"
    );
    let attestation_path = environment_path.join(environment::ENVIRONMENT_ATTESTATION_FILE);
    let mut forged: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&attestation_path).unwrap()).unwrap();
    forged["environment_sha256"] =
        serde_json::json!(environment::environment_tree_digest(&environment_path).unwrap());
    std::fs::write(
        &attestation_path,
        serde_json::to_vec_pretty(&forged).unwrap(),
    )
    .unwrap();
    let error = DynamicPluginActivationSnapshot::create(
        manifest_path.to_string_lossy().as_ref(),
        "acme.python-snapshot",
        DynamicPluginKind::Worker,
        Some(environment_path.to_string_lossy().as_ref()),
        &snapshot_fixture_policy(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("failed authentication"), "{error}");

    // Recomputing the digest and removing the environment key must not bypass authentication.
    std::fs::remove_file(environment_path.join(".nemo-relay-environment.key")).unwrap();
    forged["environment_sha256"] =
        serde_json::json!(environment::environment_tree_digest(&environment_path).unwrap());
    forged["authentication"] = serde_json::json!(format!("hmac-sha256:{}", "00".repeat(32)));
    std::fs::write(
        &attestation_path,
        serde_json::to_vec_pretty(&forged).unwrap(),
    )
    .unwrap();
    let error = DynamicPluginActivationSnapshot::create(
        manifest_path.to_string_lossy().as_ref(),
        "acme.python-snapshot",
        DynamicPluginKind::Worker,
        Some(environment_path.to_string_lossy().as_ref()),
        &snapshot_fixture_policy(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("failed authentication"), "{error}");
    let error = dynamic_plugin_runtime_closure_digest(
        manifest_path.to_string_lossy().as_ref(),
        Some(environment_path.to_string_lossy().as_ref()),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("failed authentication"), "{error}");
}

#[test]
fn python_entrypoint_validation_reports_each_authored_contract_error() {
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugin");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest_path = write_python_dynamic_manifest(&plugin_dir, "acme.python-validation");
    let (manifest, manifest_ref) = DynamicPluginManifest::load_from_path(&manifest_path).unwrap();

    let mut missing_source = manifest.clone();
    missing_source.source = None;
    let error = environment::validate_python_entrypoint_artifact(&missing_source, &manifest_ref)
        .unwrap_err();
    assert!(
        error.contains("must declare source.manifest_root"),
        "{error}"
    );

    let mut missing_separator = manifest.clone();
    let DynamicPluginManifestLoad::Worker(load) = &mut missing_separator.load else {
        panic!("fixture must be a worker plugin");
    };
    load.entrypoint = Some("plugin".into());
    let error = environment::validate_python_entrypoint_artifact(&missing_separator, &manifest_ref)
        .unwrap_err();
    assert!(error.contains("module:function form"), "{error}");

    let mut extra_separator = manifest.clone();
    let DynamicPluginManifestLoad::Worker(load) = &mut extra_separator.load else {
        panic!("fixture must be a worker plugin");
    };
    load.entrypoint = Some("plugin:main:extra".into());
    let error = environment::validate_python_entrypoint_artifact(&extra_separator, &manifest_ref)
        .unwrap_err();
    assert!(error.contains("module:function form"), "{error}");

    let mut empty_module = manifest.clone();
    let DynamicPluginManifestLoad::Worker(load) = &mut empty_module.load else {
        panic!("fixture must be a worker plugin");
    };
    load.entrypoint = Some(":main".into());
    let error =
        environment::validate_python_entrypoint_artifact(&empty_module, &manifest_ref).unwrap_err();
    assert!(error.contains("module:function form"), "{error}");

    let mut missing_root = manifest;
    missing_root
        .source
        .as_mut()
        .expect("fixture declares source")
        .manifest_root = Some("missing-root".into());
    let error =
        environment::validate_python_entrypoint_artifact(&missing_root, &manifest_ref).unwrap_err();
    assert!(
        error.contains("could not resolve Python plugin source.manifest_root"),
        "{error}"
    );
}

#[test]
fn python_environment_attestation_rejects_invalid_json_and_source_identity_drift() {
    let temp = tempfile::tempdir().unwrap();
    let environment_path = temp.path().join("environment");
    std::fs::create_dir_all(&environment_path).unwrap();
    let attestation_path = environment_path.join(environment::ENVIRONMENT_ATTESTATION_FILE);

    std::fs::write(&attestation_path, "{not-json").unwrap();
    let error =
        environment::read_environment_attestation(&environment_path, "expected").unwrap_err();
    assert!(error.contains("attestation"), "{error}");
    assert!(error.contains("is invalid"), "{error}");

    std::fs::write(
        &attestation_path,
        serde_json::to_vec(&serde_json::json!({
            "version": 1,
            "source_artifact_sha256": "different",
            "environment_sha256": "0".repeat(64),
            "authentication": "unused"
        }))
        .unwrap(),
    )
    .unwrap();
    let error =
        environment::read_environment_attestation(&environment_path, "expected").unwrap_err();
    assert!(
        error.contains("does not match the trusted source artifact"),
        "{error}"
    );
}

#[test]
fn add_rejects_removed_load_symbol_with_plugin_path_and_migration() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let path = temp.path().join("relay-plugin.toml");
    std::fs::write(
        &path,
        r#"
manifest_version = 1
[plugin]
id = "acme.legacy-native"
kind = "rust_dynamic"
[defaults]
enabled = false
[compat]
relay = ">=1.1.0,<2.0"
native_api = "v1.0"
[capabilities]
items = ["plugin_native"]
[load]
library = "missing-native-library"
symbol = "nemo_relay_plugin_entry"
"#,
    )
    .unwrap();
    let canonical = std::fs::canonicalize(&path).unwrap();
    for input in [&path, &temp.path().to_path_buf()] {
        let error = add(
            PluginsAddRequest {
                scope: ConfigurationScope::User,
                path: input.clone(),
            },
            &GatewayOverrides::default(),
        )
        .unwrap_err()
        .to_string();
        for expected in [
            "acme.legacy-native",
            canonical.to_str().unwrap(),
            "load.symbol was removed in NeMo Relay 1.0",
            "remove load.symbol",
            "rebuild the native plugin",
            "migration-guides#rebuild-native-plugins",
        ] {
            assert!(error.contains(expected), "{error}");
        }
    }
    // Inspection uses a separate parser and must preserve the same diagnostic context.
    let error = load_manifest_for_action("inspect", &path)
        .unwrap_err()
        .to_string();
    assert!(error.contains(canonical.to_str().unwrap()), "{error}");
    assert!(error.contains("acme.legacy-native"), "{error}");
    assert!(
        resolve_plugins_config(None)
            .unwrap()
            .dynamic_plugins
            .iter()
            .all(|plugin| plugin.plugin_id != "acme.legacy-native")
    );
}

#[test]
fn add_registers_dynamic_plugin_in_user_plugins_toml() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    write_dynamic_manifest(&plugin_dir, "acme.guardrail");

    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir.clone(),
        },
        &crate::server::GatewayOverrides::default(),
    )
    .unwrap();

    let plugins_toml = temp
        .path()
        .join("xdg")
        .join("nemo-relay")
        .join("plugins.toml");
    let rendered = std::fs::read_to_string(&plugins_toml).unwrap();
    assert!(rendered.contains("[[plugins.dynamic]]"));
    assert!(rendered.contains("relay-plugin.toml"));

    let resolved = resolve_plugins_config(None).unwrap();
    assert_eq!(resolved.dynamic_plugins.len(), 1);
    assert_eq!(resolved.dynamic_plugins[0].plugin_id, "acme.guardrail");
}

#[test]
fn add_rejects_unreadable_declared_config_schema() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("schema-missing");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    write_dynamic_manifest_with_config_schema(
        &plugin_dir,
        "acme.schema-missing",
        &serde_json::json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": "object"
        }),
    );
    std::fs::remove_file(plugin_dir.join("config.schema.json")).unwrap();

    let error = add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &GatewayOverrides::default(),
    )
    .unwrap_err()
    .to_string();

    assert!(error.contains("acme.schema-missing"), "{error}");
    assert!(error.contains("config.schema.json"), "{error}");
    assert!(error.contains("failed to read schema"), "{error}");
}

#[test]
fn validate_path_rejects_invalid_declared_config_schema() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("schema-invalid");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    write_dynamic_manifest_with_config_schema(
        &plugin_dir,
        "acme.schema-invalid",
        &serde_json::json!({
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "type": 42
        }),
    );

    let error = validate(
        PluginsValidateRequest {
            target: plugin_dir.to_string_lossy().into_owned(),
            json: false,
        },
        &GatewayOverrides::default(),
    )
    .unwrap_err()
    .to_string();

    assert!(error.contains("acme.schema-invalid"), "{error}");
    assert!(error.contains("must have object root type"), "{error}");
}

#[test]
fn add_accepts_schema_without_dialect_for_the_editor() {
    use crate::plugins::config_io::PluginConfigDocument;
    use crate::plugins::dynamic_editor::load_dynamic_plugin_states;

    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugin");
    std::fs::create_dir(&plugin_dir).unwrap();
    write_dynamic_manifest_with_config_schema(
        &plugin_dir,
        "acme.editor-default-dialect",
        &serde_json::json!({
            "type": "object",
            "properties": {"port": {"type": "integer"}},
            "unevaluatedProperties": false
        }),
    );
    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &GatewayOverrides::default(),
    )
    .unwrap();

    let plugins_toml = temp.path().join("xdg/nemo-relay/plugins.toml");
    let mut document = PluginConfigDocument::read(&plugins_toml).unwrap();
    let states = load_dynamic_plugin_states(&document).unwrap();
    assert_eq!(states.len(), 1);
    assert_eq!(states[0].editor_fields()[0].key, "port");
    states[0].validate().unwrap();

    let config = serde_json::Map::from_iter([("unknown".into(), serde_json::json!(true))]);
    document
        .patch_dynamic_config(0, None, Some(config))
        .unwrap();
    let states = load_dynamic_plugin_states(&document).unwrap();
    let error = states[0].validate().unwrap_err().to_string();
    assert!(error.contains("Unevaluated properties"), "{error}");
}

#[test]
fn validate_id_checks_resolved_host_config_against_declared_schema() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("schema-config");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    write_dynamic_manifest_with_config_schema(
        &plugin_dir,
        "acme.schema-config",
        &serde_json::json!({
            "$schema": "http://json-schema.org/draft-07/schema#",
            "type": "object",
            "properties": {"port": {"type": "integer"}}
        }),
    );
    let server = GatewayOverrides::default();
    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
    )
    .unwrap();

    let plugins_toml = temp
        .path()
        .join("xdg")
        .join("nemo-relay")
        .join("plugins.toml");
    let mut rendered = std::fs::read_to_string(&plugins_toml).unwrap();
    rendered.push_str(
        r#"
[plugins.dynamic.config]
port = "not-an-integer"
"#,
    );
    std::fs::write(&plugins_toml, rendered).unwrap();

    let error = validate(
        PluginsValidateRequest {
            target: "acme.schema-config".into(),
            json: false,
        },
        &server,
    )
    .unwrap_err()
    .to_string();

    assert!(error.contains("acme.schema-config"), "{error}");
    assert!(error.contains("JSON pointer '/port'"), "{error}");
}

#[test]
/// Exercises provisioning, linked-environment inspection and activation, removal, and re-addition.
fn add_provisions_persists_and_removes_managed_python_environment() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("python");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    write_python_dynamic_manifest(&plugin_dir, "  acme.python  ");
    let runner = FakePythonEnvironmentRunner::default();
    let server = GatewayOverrides::default();

    add_with_environment_runner(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir.clone(),
        },
        &server,
        &runner,
    )
    .unwrap();

    let scopes = load_scoped_registries(None).unwrap();
    let added = find_record_by_id(&scopes, "acme.python")
        .unwrap()
        .expect("Python record should exist");
    let environment_ref = added
        .record
        .source
        .environment_ref
        .as_deref()
        .expect("managed environment should be persisted");
    let environment_path = PathBuf::from(environment_ref);
    assert_managed_environment_path(&environment_path);
    assert_eq!(
        added.record.status.validation.environment,
        DynamicPluginCheckState::Valid
    );
    let (manifest, manifest_ref) =
        DynamicPluginManifest::load_from_path(plugin_dir.join("relay-plugin.toml")).unwrap();
    #[cfg(unix)]
    let environment_target = {
        let target = temp.path().join("python-environment-target");
        std::fs::rename(&environment_path, &target).unwrap();
        std::os::unix::fs::symlink(&target, &environment_path).unwrap();
        target
    };
    let inspect = serde_json::to_value(responses::inspect_success(
        "plugins inspect",
        "acme.python",
        &added,
        &manifest,
        &manifest_ref,
        None,
        &evaluate_dynamic_plugin_host_policy(&Default::default(), &manifest),
    ))
    .unwrap();
    assert_eq!(
        inspect["data"]["environment_state"],
        serde_json::json!("valid")
    );
    assert_eq!(
        inspect["data"]["source"]["environment_ref"],
        serde_json::json!(environment_ref)
    );
    assert_python_environment_runner_calls(&runner.calls(), &environment_path, &plugin_dir);

    enable(
        PluginsEnableRequest {
            id: "acme.python".into(),
        },
        &server,
    )
    .unwrap();
    let mut resolved = resolve_plugins_config(None).unwrap();
    allow_unsigned_test_plugins(&mut resolved);
    let active = active_dynamic_plugin_components(None, &resolved).unwrap();
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].environment_ref.as_deref(), Some(environment_ref));

    let stale_marker = environment_path.join("stale-marker");
    std::fs::write(&stale_marker, b"stale").unwrap();
    remove(
        PluginsRemoveRequest {
            id: "acme.python".into(),
        },
        &server,
    )
    .unwrap();
    assert!(!environment_path.exists());
    #[cfg(unix)]
    assert_eq!(
        std::fs::read(environment_target.join("stale-marker")).unwrap(),
        b"stale"
    );
    let scopes = load_scoped_registries(None).unwrap();
    let removed = find_record_by_id(&scopes, "acme.python")
        .unwrap()
        .expect("tombstone should remain");
    assert!(removed.record.is_tombstoned());
    assert_eq!(removed.record.source.environment_ref, None);

    add_with_environment_runner(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
        &runner,
    )
    .unwrap();
    assert!(environment::environment_python_path(&environment_path).is_file());
    assert!(!stale_marker.exists());
}

fn assert_managed_environment_path(environment_path: &Path) {
    assert!(environment_path.is_absolute());
    let expected_environment_name = Sha256::digest(b"acme.python")
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    assert_eq!(
        environment_path.file_name(),
        Some(OsStr::new(&expected_environment_name))
    );
    assert!(
        environment_path
            .parent()
            .is_some_and(|parent| parent.ends_with(".dynamic-plugin-environments"))
    );
    assert!(environment::environment_python_path(environment_path).is_file());
}

fn assert_python_environment_runner_calls(
    calls: &[(OsString, Vec<OsString>)],
    environment_path: &Path,
    plugin_dir: &Path,
) {
    assert_eq!(calls.len(), 2);
    assert_eq!(
        calls[0].0,
        OsString::from(if cfg!(windows) { "python" } else { "python3" })
    );
    assert_eq!(
        calls[0].1,
        vec![
            OsString::from("-m"),
            OsString::from("venv"),
            environment_path.as_os_str().to_owned(),
        ]
    );
    assert_eq!(
        PathBuf::from(&calls[1].0),
        environment::environment_python_path(environment_path)
    );
    assert_eq!(calls[1].1.len(), 4);
    let source = PathBuf::from(&calls[1].1[3]);
    assert_eq!(calls[1].1[..3], ["-m", "pip", "install"]);
    assert_eq!(source, plugin_dir.canonicalize().unwrap());
}

#[test]
fn local_add_keeps_python_package_outside_manifest_directory() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let package = temp.path().join("package");
    let manifests = temp.path().join("manifests");
    std::fs::create_dir(&package).unwrap();
    std::fs::create_dir(&manifests).unwrap();
    let manifest = write_python_dynamic_manifest(&package, "acme.external");
    let contents = std::fs::read_to_string(&manifest)
        .unwrap()
        .replace(r#"manifest_root = ".""#, r#"manifest_root = "../package""#)
        .replace(
            r#"artifact = "plugin.py""#,
            r#"artifact = "../package/plugin.py""#,
        );
    std::fs::write(manifests.join("relay-plugin.toml"), contents).unwrap();
    let runner = FakePythonEnvironmentRunner::default();
    add_with_environment_runner(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: manifests,
        },
        &GatewayOverrides::default(),
        &runner,
    )
    .unwrap();
    assert_eq!(
        Path::new(&runner.calls()[1].1[3]),
        package.canonicalize().unwrap()
    );
}

#[test]
fn approved_python_install_stages_pip_source_on_windows_and_rolls_back_on_failure() {
    for fail_install in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let _env = EnvScope::hermetic_unsigned(&temp);
        let _cwd = CurrentDirGuard::enter(temp.path());
        let bundle = temp.path().join("bundle");
        std::fs::create_dir(&bundle).unwrap();
        let path = write_python_dynamic_manifest(&bundle, "acme.approved");
        let (manifest, manifest_ref) = DynamicPluginManifest::load_from_path(path).unwrap();
        let digest = verify_dynamic_plugin_integrity(&manifest, &manifest_ref).unwrap();
        let runner = FakePythonEnvironmentRunner {
            fail_install,
            ..Default::default()
        };

        let result = add_with_environment_runner_mode(
            PluginsAddRequest {
                scope: ConfigurationScope::User,
                path: bundle.clone(),
            },
            &GatewayOverrides::default(),
            &runner,
            Some(InstallApproval::Manual(&digest)),
        );
        if fail_install {
            assert!(
                result
                    .unwrap_err()
                    .to_string()
                    .contains("fixture pip failure")
            );
        } else {
            result.unwrap();
        }

        let calls = runner.calls();
        assert_eq!(calls.len(), 2);
        let environment = Path::new(&calls[0].1[2]);
        assert_eq!(calls[1].1[..3], ["-m", "pip", "install"]);
        let source = Path::new(&calls[1].1[3]);
        let original = bundle.canonicalize().unwrap();
        if cfg!(windows) {
            assert_ne!(source, original);
            let staging = source.parent().unwrap();
            assert_eq!(staging.parent(), Some(std::env::temp_dir().as_path()));
            assert!(!staging.exists());
        } else {
            assert_eq!(source, original);
        }
        assert!(bundle.join("plugin.py").is_file());
        assert_eq!(environment.exists(), !fail_install);
    }
}

#[test]
fn verified_python_install_does_not_run_environment_setup_when_trust_blocks_it() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("python");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    write_python_dynamic_manifest(&plugin_dir, "acme.python-blocked");
    let runner = FakePythonEnvironmentRunner::default();

    let error = add_with_environment_runner_mode(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir.clone(),
        },
        &GatewayOverrides::default(),
        &runner,
        Some(InstallApproval::Signed(
            &verify_dynamic_plugin_integrity(
                &load_manifest_for_action("install", &plugin_dir).unwrap().0,
                &plugin_dir.join("relay-plugin.toml").to_string_lossy(),
            )
            .unwrap(),
        )),
    )
    .unwrap_err();

    assert!(error.to_string().contains("signature"));
    assert_eq!(
        error
            .as_plugin_lifecycle_error_context()
            .expect("plugin lifecycle error context")
            .3,
        Some("attestation_failed")
    );
    assert!(runner.calls().is_empty());
    assert!(
        find_record_by_id(
            &load_scoped_registries(None).unwrap(),
            "acme.python-blocked"
        )
        .unwrap()
        .is_none()
    );
}

#[test]
fn add_rolls_back_python_environment_when_installation_fails() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("python");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    write_python_dynamic_manifest(&plugin_dir, "acme.python-failure");
    let runner = FakePythonEnvironmentRunner::failing_install();

    let error = add_with_environment_runner(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &GatewayOverrides::default(),
        &runner,
    )
    .expect_err("pip failure should abort plugin registration");

    let (_, _, kind, code, message) = error
        .as_plugin_lifecycle_error_context()
        .expect("environment failure should be structured");
    assert_eq!(kind, PluginLifecycleFailureKind::Failed);
    assert_eq!(code, Some("environment_failed"));
    assert!(message.contains("fixture pip failure"));
    assert_eq!(runner.calls().len(), 2);
    let managed_root = temp
        .path()
        .join("xdg")
        .join("nemo-relay")
        .join(".dynamic-plugin-environments");
    assert!(!managed_root.exists() || std::fs::read_dir(managed_root).unwrap().next().is_none());
    assert!(
        resolve_plugins_config(None)
            .unwrap()
            .dynamic_plugins
            .is_empty()
    );
}

#[test]
fn enable_rejects_missing_managed_python_environment() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("python");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    write_python_dynamic_manifest(&plugin_dir, "acme.python-missing");
    let runner = FakePythonEnvironmentRunner::default();
    let server = GatewayOverrides::default();
    add_with_environment_runner(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
        &runner,
    )
    .unwrap();
    let scopes = load_scoped_registries(None).unwrap();
    let environment_ref = find_record_by_id(&scopes, "acme.python-missing")
        .unwrap()
        .unwrap()
        .record
        .source
        .environment_ref
        .clone()
        .unwrap();
    std::fs::remove_dir_all(&environment_ref).unwrap();

    let error = enable(
        PluginsEnableRequest {
            id: "acme.python-missing".into(),
        },
        &server,
    )
    .expect_err("missing managed environment should prevent activation");

    let (_, _, kind, code, message) = error
        .as_plugin_lifecycle_error_context()
        .expect("environment failure should be structured");
    assert_eq!(kind, PluginLifecycleFailureKind::Refused);
    assert_eq!(code, Some("environment_failed"));
    assert!(message.contains("is unavailable"));
    let scopes = load_scoped_registries(None).unwrap();
    let record = find_record_by_id(&scopes, "acme.python-missing")
        .unwrap()
        .unwrap()
        .record;
    assert!(!record.spec.enabled);
    assert_eq!(
        record.status.validation.environment,
        DynamicPluginCheckState::Invalid
    );
}

#[test]
fn enable_rejects_python_environment_outside_managed_location() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("python");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    write_python_dynamic_manifest(&plugin_dir, "acme.python-outside");
    let runner = FakePythonEnvironmentRunner::default();
    let server = GatewayOverrides::default();
    add_with_environment_runner(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
        &runner,
    )
    .unwrap();

    let outside = temp.path().join("outside");
    let outside_python = environment::environment_python_path(&outside);
    std::fs::create_dir_all(outside_python.parent().unwrap()).unwrap();
    std::fs::write(&outside_python, b"not managed by Relay").unwrap();
    let mut scopes = load_scoped_registries(None).unwrap();
    let scope = scopes
        .iter_mut()
        .find(|scope| scope.registry.get("acme.python-outside").is_some())
        .unwrap();
    scope
        .registry
        .update_environment(
            "acme.python-outside",
            Some(outside.display().to_string()),
            DynamicPluginCheckState::Valid,
        )
        .unwrap();
    scope.save().unwrap();

    let error = enable(
        PluginsEnableRequest {
            id: "acme.python-outside".into(),
        },
        &server,
    )
    .expect_err("an unmanaged Python environment should prevent activation");

    let (_, _, kind, code, message) = error
        .as_plugin_lifecycle_error_context()
        .expect("environment refusal should be structured");
    assert_eq!(kind, PluginLifecycleFailureKind::Refused);
    assert_eq!(code, Some("environment_failed"));
    assert!(message.contains("is unavailable"));
    assert!(outside.exists());
    let scopes = load_scoped_registries(None).unwrap();
    let record = find_record_by_id(&scopes, "acme.python-outside")
        .unwrap()
        .unwrap()
        .record;
    assert!(!record.spec.enabled);
    assert_eq!(
        record.status.validation.environment,
        DynamicPluginCheckState::Invalid
    );
}

#[test]
fn add_refuses_signed_python_module_before_package_setup_under_signature_if_present() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let dir = temp.path().join("python");
    std::fs::create_dir(&dir).unwrap();
    let manifest = write_python_dynamic_manifest(&dir, "acme.signed-python");
    let key = write_detached_ed25519_signature(&dir, "plugin.sig");
    let contents = std::fs::read_to_string(&manifest).unwrap();
    std::fs::write(
        &manifest,
        contents.replace("[integrity]", "[integrity]\nsignature = \"plugin.sig\""),
    )
    .unwrap();
    std::fs::write(
        temp.path().join("system/plugins.toml"),
        format!("[plugins.policy.defaults]\nattestation = \"signature_if_present\"\ntrusted_public_keys = [{key:?}]\n"),
    ).unwrap();
    let runner = FakePythonEnvironmentRunner::default();
    let error = add_with_environment_runner(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: dir,
        },
        &GatewayOverrides::default(),
        &runner,
    )
    .expect_err("a signed entry point cannot approve package setup");
    let (_, _, _, code, message) = error.as_plugin_lifecycle_error_context().unwrap();
    assert_eq!(code, Some("attestation_failed"));
    assert!(message.contains("approve a reviewed archive"), "{message}");
    assert!(runner.calls().is_empty());
}

#[test]
fn add_requires_manifest_root_for_python_workers() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("python");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest = write_python_dynamic_manifest(&plugin_dir, "acme.no-root");
    let contents = std::fs::read_to_string(&manifest)
        .unwrap()
        .replace("manifest_root = \".\"\n", "");
    std::fs::write(&manifest, contents).unwrap();
    let runner = FakePythonEnvironmentRunner::default();

    let error = add_with_environment_runner(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &GatewayOverrides::default(),
        &runner,
    )
    .expect_err("Python plugins without manifest_root should fail");

    let (_, _, kind, code, message) = error
        .as_plugin_lifecycle_error_context()
        .expect("environment failure should be structured");
    assert_eq!(kind, PluginLifecycleFailureKind::Failed);
    assert_eq!(code, Some("environment_failed"));
    assert!(message.contains("source.manifest_root"));
    assert!(runner.calls().is_empty());
}

#[test]
fn add_rejects_python_entrypoint_module_that_is_not_integrity_checked_artifact() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("python");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest = write_python_dynamic_manifest(&plugin_dir, "acme.unsigned-entrypoint");
    std::fs::write(
        plugin_dir.join("unsigned_sibling.py"),
        b"def main(): pass\n",
    )
    .unwrap();
    let contents = std::fs::read_to_string(&manifest).unwrap().replace(
        "entrypoint = \"plugin:main\"",
        "entrypoint = \"unsigned_sibling:main\"",
    );
    std::fs::write(&manifest, contents).unwrap();
    let runner = FakePythonEnvironmentRunner::default();

    let error = add_with_environment_runner(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &GatewayOverrides::default(),
        &runner,
    )
    .expect_err("an unsigned sibling module must not become the executed entrypoint");

    let (_, _, kind, code, message) = error
        .as_plugin_lifecycle_error_context()
        .expect("environment refusal should be structured");
    assert_eq!(kind, PluginLifecycleFailureKind::Failed);
    assert_eq!(code, Some("environment_failed"));
    assert!(message.contains("executed entrypoint module"), "{message}");
    assert!(message.contains("integrity-checked artifact"), "{message}");
    assert!(runner.calls().is_empty());
}

#[test]
fn activation_snapshot_rejects_ambiguous_python_entrypoint_module() {
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("python-plugin");
    std::fs::create_dir_all(plugin_dir.join("plugin")).unwrap();
    let manifest = write_python_dynamic_manifest(&plugin_dir, "acme.ambiguous-entrypoint");
    std::fs::write(plugin_dir.join("plugin/__init__.py"), b"def main(): pass\n").unwrap();

    let error = DynamicPluginActivationSnapshot::create(
        manifest.to_string_lossy().as_ref(),
        "acme.ambiguous-entrypoint",
        DynamicPluginKind::Worker,
        None,
        &crate::plugins::policy::DynamicPluginHostPolicy::default(),
    )
    .unwrap_err()
    .to_string();

    assert!(error.contains("exactly one source module"), "{error}");
    assert!(error.contains("plugin.py"), "{error}");
    assert!(error.contains("__init__.py"), "{error}");
}

#[test]
fn managed_environment_cleanup_refuses_paths_outside_lifecycle_directory() {
    let temp = tempfile::tempdir().unwrap();
    let state_path = temp.path().join(".dynamic-plugins.json");
    let outside = temp.path().join("outside");
    std::fs::create_dir_all(&outside).unwrap();

    let error = environment::remove_managed_environment(
        &state_path,
        "acme.python",
        outside.to_string_lossy().as_ref(),
    )
    .expect_err("unmanaged environment must not be removed");

    assert!(error.contains("refusing to delete Python environment"));
    assert!(outside.exists());
}

#[cfg(unix)]
#[test]
/// Removes live and dangling environment aliases while preserving target contents.
fn managed_environment_cleanup_unlinks_environment_without_removing_target() {
    use std::os::unix::fs::symlink;

    let temp = tempfile::tempdir().unwrap();
    let state_path = temp.path().join(".dynamic-plugins.json");
    let outside = temp.path().join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    std::fs::write(outside.join("keep"), b"keep").unwrap();
    let environment_name = Sha256::digest(b"acme.python")
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let environment = temp
        .path()
        .join(".dynamic-plugin-environments")
        .join(environment_name);
    std::fs::create_dir_all(environment.parent().unwrap()).unwrap();
    symlink(&outside, &environment).unwrap();

    environment::remove_managed_environment(
        &state_path,
        "acme.python",
        environment.to_string_lossy().as_ref(),
    )
    .unwrap();

    assert!(!environment.is_symlink());
    assert_eq!(std::fs::read(outside.join("keep")).unwrap(), b"keep");

    symlink(temp.path().join("missing"), &environment).unwrap();
    environment::remove_managed_environment_for_plugin(&state_path, "acme.python").unwrap();
    assert!(!environment.is_symlink());
}

#[cfg(unix)]
#[test]
/// Resets a managed alias to a fresh environment without changing its original target.
fn provisioning_resets_a_linked_managed_environment_without_removing_target() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let plugin_dir = temp.path().join("plugin");
    std::fs::create_dir(&plugin_dir).unwrap();
    let manifest_path = write_python_dynamic_manifest(&plugin_dir, "acme.python-reset");
    let (manifest, manifest_ref) = DynamicPluginManifest::load_from_path(manifest_path).unwrap();
    let state = temp.path().join(".dynamic-plugins.json");
    let runner = FakePythonEnvironmentRunner::default();
    let managed =
        environment::provision_python_environment(&manifest, &manifest_ref, &state, &runner)
            .unwrap()
            .unwrap();
    let target = temp.path().join("original-environment");
    std::fs::rename(&managed, &target).unwrap();
    std::fs::write(target.join("keep"), b"keep").unwrap();
    std::os::unix::fs::symlink(&target, &managed).unwrap();

    let reset =
        environment::provision_python_environment(&manifest, &manifest_ref, &state, &runner)
            .unwrap()
            .unwrap();
    assert_eq!(reset, managed);
    assert!(!managed.is_symlink());
    assert!(environment::environment_python_path(&managed).is_file());
    assert_eq!(std::fs::read(target.join("keep")).unwrap(), b"keep");
}

#[cfg(windows)]
#[test]
#[ignore = "requires Windows symlink privilege; just test-rust runs this automatically when available"]
/// Unlinks live file and directory aliases, and dangling directory aliases, without deleting targets.
fn windows_managed_environment_cleanup_unlinks_directory_and_file_symlinks() {
    use std::os::windows::fs::{symlink_dir, symlink_file};

    let temp = tempfile::tempdir().unwrap();
    let state_path = temp.path().join(".dynamic-plugins.json");
    let environment_name = Sha256::digest(b"acme.python")
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let managed = temp
        .path()
        .join(".dynamic-plugin-environments")
        .join(environment_name);
    std::fs::create_dir_all(managed.parent().unwrap()).unwrap();

    for is_directory in [true, false] {
        let target = temp
            .path()
            .join(if is_directory { "directory" } else { "file" });
        let contents = if is_directory {
            std::fs::create_dir(&target).unwrap();
            target.join("keep")
        } else {
            target.clone()
        };
        std::fs::write(&contents, b"keep").unwrap();
        if is_directory {
            symlink_dir(&target, &managed)
        } else {
            symlink_file(&target, &managed)
        }
        .unwrap();

        environment::remove_managed_environment(
            &state_path,
            "acme.python",
            managed.to_str().unwrap(),
        )
        .unwrap();
        assert_eq!(
            std::fs::symlink_metadata(&managed).unwrap_err().kind(),
            std::io::ErrorKind::NotFound
        );
        assert_eq!(std::fs::read(&contents).unwrap(), b"keep");
        if is_directory {
            symlink_dir(&target, &managed).unwrap();
            let relocated = temp.path().join("relocated-directory");
            std::fs::rename(&target, &relocated).unwrap();
            environment::remove_managed_environment(
                &state_path,
                "acme.python",
                managed.to_str().unwrap(),
            )
            .unwrap();
            assert_eq!(
                std::fs::symlink_metadata(&managed).unwrap_err().kind(),
                std::io::ErrorKind::NotFound
            );
            assert_eq!(std::fs::read(relocated.join("keep")).unwrap(), b"keep");
        }
    }
}

#[test]
fn remove_can_retry_after_guarded_environment_cleanup_failure() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("python");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    write_python_dynamic_manifest(&plugin_dir, "acme.python-retry");
    let runner = FakePythonEnvironmentRunner::default();
    let server = GatewayOverrides::default();
    add_with_environment_runner(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
        &runner,
    )
    .unwrap();

    let mut scopes = load_scoped_registries(None).unwrap();
    let scope = scopes
        .iter_mut()
        .find(|scope| scope.registry.get("acme.python-retry").is_some())
        .unwrap();
    let expected_environment = scope
        .registry
        .get("acme.python-retry")
        .unwrap()
        .source
        .environment_ref
        .clone()
        .unwrap();
    let outside = temp.path().join("outside");
    std::fs::create_dir_all(&outside).unwrap();
    scope
        .registry
        .update_environment(
            "acme.python-retry",
            Some(outside.display().to_string()),
            DynamicPluginCheckState::Valid,
        )
        .unwrap();
    scope.save().unwrap();

    let error = remove(
        PluginsRemoveRequest {
            id: "acme.python-retry".into(),
        },
        &server,
    )
    .expect_err("guarded cleanup should preserve unmanaged paths");
    assert!(error.to_string().contains("refusing to delete"));
    assert!(outside.exists());
    let mut scopes = load_scoped_registries(None).unwrap();
    let scope = scopes
        .iter_mut()
        .find(|scope| scope.registry.get("acme.python-retry").is_some())
        .unwrap();
    assert!(
        scope
            .registry
            .get("acme.python-retry")
            .unwrap()
            .is_tombstoned()
    );
    scope
        .registry
        .update_environment(
            "acme.python-retry",
            Some(expected_environment.clone()),
            DynamicPluginCheckState::Valid,
        )
        .unwrap();
    scope.save().unwrap();

    remove(
        PluginsRemoveRequest {
            id: "acme.python-retry".into(),
        },
        &server,
    )
    .unwrap();
    assert!(!Path::new(&expected_environment).exists());
    assert!(outside.exists());
    let scopes = load_scoped_registries(None).unwrap();
    let record = find_record_by_id(&scopes, "acme.python-retry")
        .unwrap()
        .unwrap()
        .record;
    assert!(record.is_tombstoned());
    assert_eq!(record.source.environment_ref, None);
}

#[test]
fn active_dynamic_plugin_components_user_enabled_native_records_only() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("native");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    write_native_dynamic_manifest(&plugin_dir, "acme.native");
    let server = crate::server::GatewayOverrides::default();

    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
    )
    .unwrap();

    let resolved = resolve_plugins_config(None).unwrap();
    let inactive = active_dynamic_plugin_components(None, &resolved).unwrap();
    assert!(inactive.is_empty());

    enable(
        PluginsEnableRequest {
            id: "acme.native".into(),
        },
        &server,
    )
    .unwrap();
    let mut resolved = resolve_plugins_config(None).unwrap();
    allow_unsigned_test_plugins(&mut resolved);
    let active = active_dynamic_plugin_components(None, &resolved).unwrap();
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].plugin_id, "acme.native");
    assert_eq!(active[0].kind, DynamicPluginKind::RustDynamic);
    assert!(
        active[0]
            .manifest_ref
            .as_deref()
            .is_some_and(|manifest_ref| manifest_ref.contains("relay-plugin.toml"))
    );
    assert!(active[0].config.is_empty());
}

#[test]
fn active_dynamic_plugin_components_accept_enabled_worker_records() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("worker");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    write_dynamic_manifest(&plugin_dir, "acme.worker");
    let server = crate::server::GatewayOverrides::default();

    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
    )
    .unwrap();
    enable(
        PluginsEnableRequest {
            id: "acme.worker".into(),
        },
        &server,
    )
    .unwrap();

    let mut resolved = resolve_plugins_config(None).unwrap();
    allow_unsigned_test_plugins(&mut resolved);
    let active = active_dynamic_plugin_components(None, &resolved).unwrap();
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].plugin_id, "acme.worker");
    assert_eq!(active[0].kind, DynamicPluginKind::Worker);
    assert!(
        active[0]
            .manifest_ref
            .as_deref()
            .is_some_and(|manifest_ref| manifest_ref.contains("relay-plugin.toml"))
    );
    assert!(active[0].config.is_empty());
}

#[test]
fn active_dynamic_plugin_components_accept_worker_records_without_manifest_ref() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("worker");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    write_dynamic_manifest(&plugin_dir, "acme.worker");
    let server = crate::server::GatewayOverrides::default();

    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
    )
    .unwrap();
    enable(
        PluginsEnableRequest {
            id: "acme.worker".into(),
        },
        &server,
    )
    .unwrap();

    let mut scopes = load_scoped_registries(server.config.as_ref()).unwrap();
    let scope = scopes
        .iter_mut()
        .find(|scope| scope.registry.get("acme.worker").is_some())
        .expect("worker record should exist");
    let mut records = scope.registry.cloned_records(true);
    records
        .iter_mut()
        .find(|record| record.metadata.id == "acme.worker")
        .expect("worker record should exist")
        .source
        .manifest_ref = None;
    scope.registry = nemo_relay_plugin_host::dynamic::DynamicPluginRegistry::from_records(records)
        .expect("registry should accept worker without manifest_ref");
    scope.save().unwrap();

    let resolved = resolve_plugins_config(None).unwrap();
    let active = active_dynamic_plugin_components(None, &resolved).unwrap();
    assert_eq!(active.len(), 1);
    assert_eq!(active[0].plugin_id, "acme.worker");
    assert_eq!(active[0].kind, DynamicPluginKind::Worker);
    assert_eq!(active[0].manifest_ref, None);
}

#[test]
fn add_rejects_duplicate_dynamic_plugin_ids() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    write_dynamic_manifest(&plugin_dir, "acme.guardrail");

    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir.clone(),
        },
        &crate::server::GatewayOverrides::default(),
    )
    .unwrap();

    let error = add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &crate::server::GatewayOverrides::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("already registered"));
}

#[test]
fn add_rejects_scope_flags_when_explicit_config_is_set() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let plugin_dir = temp.path().join("plugins").join("acme");
    let config_dir = temp.path().join("custom-config");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    write_dynamic_manifest(&plugin_dir, "acme.explicit-conflict");
    let config_path = config_dir.join("gateway.toml");
    std::fs::write(&config_path, "").unwrap();

    let server = GatewayOverrides {
        config: Some(config_path),
        ..GatewayOverrides::default()
    };

    let error = add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("--config cannot be combined"));
}

#[test]
fn add_refuses_dynamic_plugins_blocked_by_host_policy() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    let config_dir = temp.path().join("xdg").join("nemo-relay");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    write_dynamic_manifest(&plugin_dir, "acme.blocked");
    std::fs::write(
        config_dir.join("plugins.toml"),
        r#"
[plugins.policy.defaults]
allowed = false
"#,
    )
    .unwrap();

    let error = add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &crate::server::GatewayOverrides::default(),
    )
    .unwrap_err();

    match error {
        CliError::PluginLifecycle {
            kind: PluginLifecycleFailureKind::Refused,
            message,
            ..
        } => assert!(message.contains("blocked by host policy")),
        other => panic!("unexpected policy add error: {other}"),
    }

    let rendered = std::fs::read_to_string(config_dir.join("plugins.toml")).unwrap();
    assert!(!rendered.contains("[[plugins.dynamic]]"));
}

#[test]
fn validate_path_reports_integrity_mismatch() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest_path = write_dynamic_manifest(&plugin_dir, "acme.integrity");
    std::fs::write(
        plugin_dir.join("plugin.py"),
        "def register():\n    return 'tampered'\n",
    )
    .unwrap();
    let (manifest, manifest_ref) = DynamicPluginManifest::load_from_path(&manifest_path)
        .map_err(|error| CliError::Config(error.to_string()))
        .unwrap();
    let policy = evaluate_dynamic_plugin_host_policy(
        &ResolvedConfig::default().dynamic_plugin_policy,
        &manifest,
    );
    let trust = evaluate_dynamic_plugin_trust(&manifest, &manifest_ref, &policy);
    let summary = PluginValidationSummaryView {
        manifest: &manifest,
        manifest_ref: &manifest_ref,
        entry: None,
        host_config: None,
        policy: &policy,
        trust: &trust,
    }
    .to_string();

    assert_eq!(trust.integrity, DynamicPluginCheckState::Invalid);
    assert!(summary.contains("trust verification blocks it"));
    assert!(summary.contains("integrity_state: invalid"));
    assert!(
        summary
            .contains("trust_error: dynamic plugin 'acme.integrity' failed integrity verification")
    );
}

fn assert_stored_runtime_note(output: &str) {
    assert!(output.contains("not live gateway health"));
    assert!(output.contains("A running worker can appear stopped"));
    assert!(output.contains("do not query the gateway for readiness"));
}

#[test]
fn list_and_inspect_render_discovered_dynamic_plugins() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    write_dynamic_manifest(&plugin_dir, "acme.guardrail");

    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &crate::server::GatewayOverrides::default(),
    )
    .unwrap();

    let resolved = resolve_plugins_config(None).unwrap();
    let host_config_by_id = host_config_by_id(&resolved);
    let scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
    let records = collect_records(&scopes, false);
    let list = PluginListView {
        records: &records,
        host_config_by_id: &host_config_by_id,
    }
    .to_string();
    assert!(list.contains("POLICY"));
    assert!(list.contains("STORED STATE"));
    assert_stored_runtime_note(&list);
    assert!(list.contains("acme.guardrail"));
    assert!(list.contains("absent"));
    assert!(list.contains("false"));
    let mut lines = list.lines();
    let header = lines.next().unwrap();
    let row = lines.next().unwrap();
    assert_eq!(
        header.find("SOURCE"),
        row.rfind("  -").map(|index| index + 2)
    );
    assert!(
        list.lines()
            .any(|line| line.contains("acme.guardrail") && line.contains(" valid "))
    );

    let entry = find_record_by_id(&scopes, "acme.guardrail")
        .unwrap()
        .expect("plugin record");
    let (manifest, manifest_ref) =
        DynamicPluginManifest::load_from_path(entry.record.source.manifest_ref.clone().unwrap())
            .map_err(|error| CliError::Config(error.to_string()))
            .unwrap();
    let inspect = PluginInspectView {
        entry: &entry,
        manifest: &manifest,
        manifest_ref: &manifest_ref,
        host_config: host_config_by_id.get("acme.guardrail"),
        policy: &evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest),
    }
    .to_string();
    assert_stored_runtime_note(&inspect);
    let inspect_value: serde_json::Value = serde_saphyr::from_str(&inspect).unwrap();
    assert_eq!(inspect_value["status"]["runtime"]["state"], "stopped");
    let list_json = serde_json::to_value(responses::list_success(
        "plugins list",
        None,
        &records,
        &host_config_by_id,
    ))
    .unwrap();
    assert_eq!(list_json["data"][0]["runtime_state"], "stopped");
    let inspect_json = serde_json::to_value(responses::inspect_success(
        "plugins inspect",
        "acme.guardrail",
        &entry,
        &manifest,
        &manifest_ref,
        host_config_by_id.get("acme.guardrail"),
        &evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest),
    ))
    .unwrap();
    for response in [&list_json, &inspect_json] {
        assert_stored_runtime_note(response["warnings"][0].as_str().unwrap());
    }
    assert_eq!(
        inspect_value["metadata"]["id"].as_str(),
        Some("acme.guardrail")
    );
    assert_eq!(inspect_value["metadata"]["kind"].as_str(), Some("worker"));
    assert_eq!(inspect_value["host_config_status"].as_str(), Some("absent"));
    assert!(
        inspect_value["source"]["manifest_ref"]
            .as_str()
            .unwrap()
            .contains("relay-plugin.toml")
    );
    assert_eq!(
        inspect_value["load"]["entrypoint"].as_str(),
        Some("plugin.py")
    );
}

#[test]
fn scoped_list_and_remove_reject_conflicting_scope_flags() {
    let server = GatewayOverrides::default();
    let list_error = list_scoped(
        PluginsListRequest {
            all: false,
            json: false,
        },
        ConfigurationScope::Invalid,
        &server,
    )
    .unwrap_err();
    assert!(list_error.to_string().contains("choose only one"));
    let remove_error = remove_scoped(
        PluginsRemoveRequest { id: "test".into() },
        ConfigurationScope::Invalid,
        &server,
    )
    .unwrap_err();
    assert!(remove_error.to_string().contains("choose only one"));
}

#[test]
fn validate_path_reports_native_api_compatibility_in_text_and_json() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugin");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let id = "acme.native-validation";
    let manifest_path = write_native_dynamic_manifest(&plugin_dir, id);
    let original = std::fs::read_to_string(&manifest_path).unwrap();
    let mut resolved = ResolvedConfig::default();
    allow_unsigned_test_plugins(&mut resolved);

    for (api, supported) in [
        ("v1.0", true),
        ("1", false),
        ("v1.1", true),
        ("v1.2", false),
        ("v2.0", false),
    ] {
        std::fs::write(
            &manifest_path,
            original.replace("native_api = \"v1.0\"", &format!("native_api = {api:?}")),
        )
        .unwrap();
        let (manifest, manifest_ref) =
            load_manifest_for_action("validate", &manifest_path).unwrap();
        let policy =
            evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest);
        let trust = evaluate_dynamic_plugin_trust(&manifest, &manifest_ref, &policy);
        assert!(policy.policy_satisfied);
        assert!(trust.is_satisfied());
        let response = serde_json::to_value(validate_success(ValidateResponseInput {
            command: "plugins validate",
            target: Some(manifest_ref.as_str()),
            target_kind: "path",
            resolved_plugin_id: Some(id),
            manifest: &manifest,
            manifest_ref: &manifest_ref,
            entry: None,
            host_config: None,
            policy: &policy,
            trust: &trust,
        }))
        .unwrap();
        let text = PluginValidationSummaryView {
            manifest: &manifest,
            manifest_ref: &manifest_ref,
            entry: None,
            host_config: None,
            policy: &policy,
            trust: &trust,
        }
        .to_string();

        assert_eq!(response["ok"], true);
        assert_eq!(response["data"]["valid"], supported, "{api}: {response}");
        if supported {
            assert_eq!(response["data"]["errors"], serde_json::json!([]));
            assert!(text.contains(&format!("Dynamic plugin '{id}' is valid.")));
        } else {
            let errors = response["data"]["errors"].as_array().unwrap();
            assert_eq!(errors.len(), 1, "{response}");
            let error = errors[0].as_str().unwrap();
            assert!(error.contains("native API"), "{error}");
            assert!(error.contains(api), "{error}");
            assert!(text.contains("has incompatible settings"), "{text}");
            assert!(text.contains(error), "{text}");
        }
    }
}

#[test]
fn relay_release_mismatch_is_reported_by_validation_and_inspection() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let mut resolved = ResolvedConfig::default();
    allow_unsigned_test_plugins(&mut resolved);

    for native in [false, true] {
        let id = if native {
            "acme.native-range"
        } else {
            "acme.worker-range"
        };
        let plugin_dir = temp.path().join(id);
        std::fs::create_dir_all(&plugin_dir).unwrap();
        let manifest_path = if native {
            write_native_dynamic_manifest(&plugin_dir, id)
        } else {
            write_dynamic_manifest(&plugin_dir, id)
        };
        let original = std::fs::read_to_string(&manifest_path).unwrap();
        std::fs::write(
            &manifest_path,
            original.replace(">=1.1.0,<2.0", ">=0.11.0,<1.0"),
        )
        .unwrap();
        let (manifest, manifest_ref) =
            load_manifest_for_action("validate", &manifest_path).unwrap();
        let policy =
            evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest);
        let trust = evaluate_dynamic_plugin_trust(&manifest, &manifest_ref, &policy);
        let response = serde_json::to_value(validate_success(ValidateResponseInput {
            command: "plugins validate",
            target: Some(manifest_ref.as_str()),
            target_kind: "path",
            resolved_plugin_id: Some(id),
            manifest: &manifest,
            manifest_ref: &manifest_ref,
            entry: None,
            host_config: None,
            policy: &policy,
            trust: &trust,
        }))
        .unwrap();
        assert_eq!(response["data"]["valid"], false, "{response}");
        let error = response["data"]["errors"][0].as_str().unwrap();
        assert!(error.contains(id), "{error}");
        assert!(error.contains(">=0.11.0,<1.0"), "{error}");
        assert!(error.contains("install a plugin build"), "{error}");
        let record = validated_record_from_manifest(
            manifest,
            manifest_ref,
            None,
            &temp.path().join("state.json"),
            &policy,
            &trust,
        )
        .unwrap();
        assert_eq!(
            record.status.validation.compatibility,
            DynamicPluginCheckState::Invalid
        );
        assert_eq!(record.status.validation.message.as_deref(), Some(error));
    }
}

#[test]
fn validate_renders_summary_for_path_and_id_targets() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest_path = write_dynamic_manifest(&plugin_dir, "acme.guardrail");

    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &crate::server::GatewayOverrides::default(),
    )
    .unwrap();

    let (manifest, manifest_ref) = DynamicPluginManifest::load_from_path(&manifest_path)
        .map_err(|error| CliError::Config(error.to_string()))
        .unwrap();
    let resolved = resolve_plugins_config(None).unwrap();
    let default_policy =
        evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest);
    let default_trust = evaluate_dynamic_plugin_trust(&manifest, &manifest_ref, &default_policy);
    let path_summary = PluginValidationSummaryView {
        manifest: &manifest,
        manifest_ref: &manifest_ref,
        entry: None,
        host_config: None,
        policy: &default_policy,
        trust: &default_trust,
    }
    .to_string();
    assert!(path_summary.contains("Dynamic plugin 'acme.guardrail' is valid."));
    assert!(path_summary.contains("policy_state: valid"));

    let host_config_by_id = host_config_by_id(&resolved);
    let scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
    let entry = find_record_by_id(&scopes, "acme.guardrail")
        .unwrap()
        .expect("plugin record");
    let policy = evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest);
    let trust = evaluate_dynamic_plugin_trust(&manifest, &manifest_ref, &policy);
    let id_summary = PluginValidationSummaryView {
        manifest: &manifest,
        manifest_ref: &manifest_ref,
        entry: Some(&entry),
        host_config: host_config_by_id.get("acme.guardrail"),
        policy: &policy,
        trust: &trust,
    }
    .to_string();
    assert!(id_summary.contains("host_config: absent"));
    assert!(id_summary.contains("desired.enabled: false"));

    let missing_validate = validate(
        PluginsValidateRequest {
            target: "missing.plugin".into(),
            json: false,
        },
        &crate::server::GatewayOverrides::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(missing_validate.contains("not registered"));

    let missing_inspect = inspect(
        PluginsInspectRequest {
            id: "missing.plugin".into(),
            json: false,
        },
        &crate::server::GatewayOverrides::default(),
    )
    .unwrap_err()
    .to_string();
    assert!(missing_inspect.contains("not registered"));

    assert_eq!(
        list(
            PluginsListRequest::default(),
            &crate::server::GatewayOverrides::default()
        )
        .unwrap(),
        ()
    );
}

#[test]
fn enable_disable_and_remove_persist_lifecycle_state() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    write_dynamic_manifest(&plugin_dir, "acme.guardrail");
    let server = crate::server::GatewayOverrides::default();

    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
    )
    .unwrap();

    enable(
        PluginsEnableRequest {
            id: "acme.guardrail".into(),
        },
        &server,
    )
    .unwrap();

    let resolved = resolve_plugins_config(None).unwrap();
    let scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
    let enabled = find_record_by_id(&scopes, "acme.guardrail")
        .unwrap()
        .expect("enabled record");
    assert!(enabled.record.spec.enabled);

    disable(
        PluginsDisableRequest {
            id: "acme.guardrail".into(),
        },
        &server,
    )
    .unwrap();
    let resolved = resolve_plugins_config(None).unwrap();
    let scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
    let disabled = find_record_by_id(&scopes, "acme.guardrail")
        .unwrap()
        .expect("disabled record");
    assert!(!disabled.record.spec.enabled);

    remove(
        PluginsRemoveRequest {
            id: "acme.guardrail".into(),
        },
        &server,
    )
    .unwrap();
    let resolved = resolve_plugins_config(None).unwrap();
    assert!(resolved.dynamic_plugins.is_empty());
    let scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
    let removed = find_record_by_id(&scopes, "acme.guardrail")
        .unwrap()
        .expect("removed record");
    assert!(removed.record.is_tombstoned());

    let all_records = collect_records(&scopes, true);
    let host_config_by_id = host_config_by_id(&resolved);
    let all_list = PluginListView {
        records: &all_records,
        host_config_by_id: &host_config_by_id,
    }
    .to_string();
    assert!(all_list.contains("acme.guardrail"));
    assert!(all_list.contains("tombstoned"));

    let error = enable(
        PluginsEnableRequest {
            id: "acme.guardrail".into(),
        },
        &server,
    )
    .expect_err("tombstoned plugin should not enable");
    match error {
        CliError::PluginLifecycle {
            kind: PluginLifecycleFailureKind::Refused,
            message,
            ..
        } => assert!(message.contains("tombstoned")),
        other => panic!("unexpected tombstone enable error: {other}"),
    }
}

#[test]
fn add_with_explicit_config_uses_sibling_plugins_and_state_files() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let plugin_dir = temp.path().join("plugins").join("acme");
    let config_dir = temp.path().join("custom-config");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    write_dynamic_manifest(&plugin_dir, "acme.explicit");
    let config_path = config_dir.join("gateway.toml");
    std::fs::write(&config_path, "").unwrap();

    let server = GatewayOverrides {
        config: Some(config_path),
        ..GatewayOverrides::default()
    };

    add(
        PluginsAddRequest {
            scope: ConfigurationScope::default(),
            path: plugin_dir,
        },
        &server,
    )
    .unwrap();

    let plugins_toml = config_dir.join("plugins.toml");
    let state_path = config_dir.join(".dynamic-plugins.json");
    assert!(plugins_toml.exists());
    assert!(state_path.exists());

    let resolved = resolve_plugins_config(server.config.as_ref()).unwrap();
    assert_eq!(resolved.dynamic_plugins.len(), 1);
    assert_eq!(resolved.dynamic_plugins[0].plugin_id, "acme.explicit");

    let explicit_plugin_config =
        explicit_plugin_config_path(server.config.as_ref(), server.plugin_config_path.as_ref());
    let scopes = load_and_hydrate_scopes(explicit_plugin_config.as_ref(), &resolved).unwrap();
    let entry = find_record_by_id(&scopes, "acme.explicit")
        .unwrap()
        .expect("explicit-scope record");
    assert_eq!(entry.scope.to_string(), "explicit");
    assert_eq!(entry.plugins_toml_path, plugins_toml);
    assert_eq!(entry.state_path, state_path);
}

#[test]
fn explicit_config_ignores_project_dynamic_plugin_lifecycle_scope() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let project = temp.path().join("project");
    let nested = project.join("nested");
    let plugin_dir = temp.path().join("plugins").join("acme");
    let project_config_dir = project.join(".nemo-relay");
    let explicit_config_dir = temp.path().join("explicit");
    std::fs::create_dir_all(&nested).unwrap();
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&project_config_dir).unwrap();
    std::fs::create_dir_all(&explicit_config_dir).unwrap();
    let _cwd = CurrentDirGuard::enter(&nested);
    let manifest_path = write_dynamic_manifest(&plugin_dir, "acme.project-layer");
    std::fs::write(
        project_config_dir.join("plugins.toml"),
        format!(
            "[[plugins.dynamic]]\nmanifest = {:?}\n",
            manifest_path.to_string_lossy()
        ),
    )
    .unwrap();
    std::fs::write(project_config_dir.join(".dynamic-plugins.json"), "{").unwrap();
    let explicit_config = explicit_config_dir.join("config.toml");
    std::fs::write(&explicit_config, "").unwrap();

    let resolved = resolve_plugins_config(Some(&explicit_config)).unwrap();
    let explicit_plugin_config = explicit_plugin_config_path(Some(&explicit_config), None);
    let scopes = load_and_hydrate_scopes(explicit_plugin_config.as_ref(), &resolved).unwrap();
    assert!(resolved.dynamic_plugins.is_empty());
    assert!(
        find_record_by_id(&scopes, "acme.project-layer")
            .unwrap()
            .is_none()
    );
}

#[test]
fn explicit_plugin_path_drives_plugin_command_lifecycle_scope() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    let config_dir = temp.path().join("custom");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    let manifest_path = write_dynamic_manifest(&plugin_dir, "acme.explicit-plugin-path");
    let plugin_config_path = config_dir.join("custom-plugins.toml");
    std::fs::write(
        &plugin_config_path,
        format!(
            "[[plugins.dynamic]]\nmanifest = {:?}\n",
            manifest_path.to_string_lossy()
        ),
    )
    .unwrap();
    let server = GatewayOverrides {
        plugin_config_path: Some(plugin_config_path.clone()),
        ..GatewayOverrides::default()
    };

    list(PluginsListRequest::default(), &server).unwrap();
    inspect(
        PluginsInspectRequest {
            id: "acme.explicit-plugin-path".into(),
            json: true,
        },
        &server,
    )
    .unwrap();

    let state_path = config_dir.join(".dynamic-plugins.json");
    assert!(
        !state_path.exists(),
        "read-only commands must not create state"
    );
    let resolved = resolve_plugins_config_with_path(None, Some(&plugin_config_path)).unwrap();
    let scopes = load_and_hydrate_scopes(Some(&plugin_config_path), &resolved).unwrap();
    let entry = find_record_by_id(&scopes, "acme.explicit-plugin-path")
        .unwrap()
        .expect("explicit plugin-path record");
    assert_eq!(entry.scope, RegistryScope::Explicit);
    assert_eq!(entry.plugins_toml_path, plugin_config_path);
    assert_eq!(entry.state_path, state_path);
}

#[test]
fn hydrate_bootstraps_registry_records_from_existing_dynamic_plugin_refs() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    let config_dir = temp.path().join("xdg").join("nemo-relay");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    let manifest_path = write_dynamic_manifest(&plugin_dir, "acme.bootstrap");

    std::fs::write(
        config_dir.join("plugins.toml"),
        format!(
            "[[plugins.dynamic]]\nmanifest = {:?}\n",
            manifest_path.to_string_lossy()
        ),
    )
    .unwrap();

    let resolved = resolve_plugins_config(None).unwrap();
    assert_eq!(resolved.dynamic_plugins.len(), 1);

    let scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
    let entry = find_record_by_id(&scopes, "acme.bootstrap")
        .unwrap()
        .expect("hydrated record");
    assert_eq!(entry.scope.to_string(), "user");
    assert_eq!(entry.record.metadata.id, "acme.bootstrap");
    assert!(entry.record.spec.present);
    assert!(!entry.record.spec.enabled);
    assert!(
        !config_dir.join(".dynamic-plugins.json").exists(),
        "read-only hydration must not create shared lifecycle state"
    );
    let canonical_manifest_path = std::fs::canonicalize(&manifest_path).unwrap();
    assert_eq!(
        entry.record.source.manifest_ref.as_deref(),
        Some(canonical_manifest_path.to_string_lossy().as_ref())
    );
}

#[test]
fn manually_configured_python_worker_cannot_enable_without_lifecycle_add() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("python");
    let config_dir = temp.path().join("xdg").join("nemo-relay");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    let manifest_path = write_python_dynamic_manifest(&plugin_dir, "acme.python-direct");
    std::fs::write(
        config_dir.join("plugins.toml"),
        format!(
            "[[plugins.dynamic]]\nmanifest = {:?}\n",
            manifest_path.to_string_lossy()
        ),
    )
    .unwrap();

    let resolved = resolve_plugins_config(None).unwrap();
    let scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
    let entry = find_record_by_id(&scopes, "acme.python-direct")
        .unwrap()
        .unwrap();
    assert_eq!(entry.record.source.environment_ref, None);
    assert_eq!(
        entry.record.status.validation.environment,
        DynamicPluginCheckState::Invalid
    );
    let (manifest, manifest_ref) = DynamicPluginManifest::load_from_path(&manifest_path).unwrap();
    let policy = evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest);
    let trust = evaluate_dynamic_plugin_trust(&manifest, &manifest_ref, &policy);
    let summary = PluginValidationSummaryView {
        manifest: &manifest,
        manifest_ref: &manifest_ref,
        entry: Some(&entry),
        host_config: None,
        policy: &policy,
        trust: &trust,
    }
    .to_string();
    assert!(summary.contains("runtime environment is unavailable"));

    let error = enable(
        PluginsEnableRequest {
            id: "acme.python-direct".into(),
        },
        &GatewayOverrides::default(),
    )
    .expect_err("manually configured Python workers must not activate");
    let (_, _, kind, code, message) = error
        .as_plugin_lifecycle_error_context()
        .expect("direct Python activation error should be structured");
    assert_eq!(kind, PluginLifecycleFailureKind::Refused);
    assert_eq!(code, Some("environment_failed"));
    assert!(message.contains("plugins remove acme.python-direct"));
    assert!(message.contains("plugins add"));
}

#[test]
fn hydrate_applies_host_policy_status_to_discovered_dynamic_plugins() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    let config_dir = temp.path().join("xdg").join("nemo-relay");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    let manifest_path = write_dynamic_manifest(&plugin_dir, "acme.policy");

    std::fs::write(
        config_dir.join("plugins.toml"),
        format!(
            concat!(
                "[[plugins.dynamic]]\n",
                "manifest = {:?}\n\n",
                "[plugins.policy.defaults]\n",
                "startup = \"required\"\n",
                "attestation = \"signature_required\"\n"
            ),
            manifest_path.to_string_lossy()
        ),
    )
    .unwrap();

    let resolved = resolve_plugins_config(None).unwrap();
    let scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
    let entry = find_record_by_id(&scopes, "acme.policy")
        .unwrap()
        .expect("hydrated record");

    assert_eq!(
        entry.record.status.validation.policy_satisfied,
        DynamicPluginCheckState::Valid
    );
    assert_eq!(
        entry
            .record
            .status
            .startup_class
            .map(|value| value.to_string()),
        Some("required".into())
    );
    assert_eq!(
        entry
            .record
            .status
            .attestation_mode
            .map(|value| value.to_string()),
        Some("signature_required".into())
    );
    assert_eq!(
        entry.record.status.validation.authenticity,
        DynamicPluginCheckState::Invalid
    );
    assert!(
        entry
            .record
            .status
            .last_error
            .as_ref()
            .unwrap()
            .message
            .contains("signature verification")
            || entry
                .record
                .status
                .last_error
                .as_ref()
                .unwrap()
                .message
                .contains("integrity.signature")
    );
}

#[test]
fn missing_scoped_removal_does_not_persist_unrelated_policy_results() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugin");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    write_dynamic_manifest(&plugin_dir, "acme.keep");
    let server = GatewayOverrides::default();
    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
    )
    .unwrap();
    enable(
        PluginsEnableRequest {
            id: "acme.keep".into(),
        },
        &server,
    )
    .unwrap();
    let config_dir = temp.path().join("xdg/nemo-relay");
    let state_path = config_dir.join(".dynamic-plugins.json");
    let config_path = config_dir.join("plugins.toml");
    let state_before = std::fs::read(&state_path).unwrap();
    let config_before = std::fs::read(&config_path).unwrap();

    let error = remove_scoped(
        PluginsRemoveRequest {
            id: "acme.missing".into(),
        },
        ConfigurationScope::User,
        &server,
    )
    .unwrap_err();

    assert!(error.to_string().contains("acme.missing"), "{error}");
    assert_eq!(std::fs::read(&state_path).unwrap(), state_before);
    assert_eq!(std::fs::read(&config_path).unwrap(), config_before);
}

#[test]
fn hydrate_reports_updated_policy_without_persisting_lifecycle_state() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    let config_dir = temp.path().join("xdg").join("nemo-relay");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    write_dynamic_manifest(&plugin_dir, "acme.persist-blocked");

    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir.clone(),
        },
        &GatewayOverrides::default(),
    )
    .unwrap();
    let state_path = config_dir.join(".dynamic-plugins.json");
    let persisted_state = std::fs::read(&state_path).unwrap();

    std::fs::write(
        config_dir.join("plugins.toml"),
        format!(
            concat!(
                "[[plugins.dynamic]]\n",
                "manifest = {:?}\n\n",
                "[plugins.policy.defaults]\n",
                "allowed = false\n"
            ),
            plugin_dir.join("relay-plugin.toml").to_string_lossy()
        ),
    )
    .unwrap();

    let resolved = resolve_plugins_config(None).unwrap();
    let scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
    let entry = find_record_by_id(&scopes, "acme.persist-blocked")
        .unwrap()
        .expect("in-memory hydrated record");
    assert_eq!(
        entry.record.status.validation.policy_satisfied,
        DynamicPluginCheckState::Invalid
    );
    assert_eq!(
        serde_json::to_value(&entry.record.status).unwrap()["last_error"]["phase"],
        serde_json::json!("policy")
    );
    assert_eq!(std::fs::read(&state_path).unwrap(), persisted_state);
}

#[test]
fn hydrate_verifies_signatures_when_host_policy_provides_trusted_keys() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    let config_dir = temp.path().join("xdg").join("nemo-relay");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    let manifest_path = write_dynamic_manifest_with_options(
        &plugin_dir,
        "acme.signed",
        &["plugin_worker"],
        Some("plugin.py.sig"),
    );
    let trusted_public_key = write_detached_ed25519_signature(&plugin_dir, "plugin.py.sig");

    std::fs::write(
        config_dir.join("plugins.toml"),
        format!(
            concat!(
                "[[plugins.dynamic]]\n",
                "manifest = {:?}\n\n",
                "[plugins.policy.defaults]\n",
                "startup = \"required\"\n",
                "attestation = \"signature_required\"\n",
                "trusted_public_keys = [{:?}]\n"
            ),
            manifest_path.to_string_lossy(),
            trusted_public_key
        ),
    )
    .unwrap();

    let resolved = resolve_plugins_config(None).unwrap();
    let scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
    let entry = find_record_by_id(&scopes, "acme.signed")
        .unwrap()
        .expect("hydrated signed record");

    assert_eq!(
        entry.record.status.validation.integrity,
        DynamicPluginCheckState::Valid
    );
    assert_eq!(
        entry.record.status.validation.authenticity,
        DynamicPluginCheckState::Valid
    );
    assert!(entry.record.status.last_error.is_none());
}

#[test]
fn hydrate_marks_signature_required_plugins_invalid_without_trusted_keys() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    let config_dir = temp.path().join("xdg").join("nemo-relay");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    let manifest_path = write_dynamic_manifest_with_options(
        &plugin_dir,
        "acme.signed-without-trust",
        &["plugin_worker"],
        Some("plugin.py.sig"),
    );
    write_detached_ed25519_signature(&plugin_dir, "plugin.py.sig");

    std::fs::write(
        config_dir.join("plugins.toml"),
        format!(
            concat!(
                "[[plugins.dynamic]]\n",
                "manifest = {:?}\n\n",
                "[plugins.policy.defaults]\n",
                "attestation = \"signature_required\"\n"
            ),
            manifest_path.to_string_lossy()
        ),
    )
    .unwrap();

    let resolved = resolve_plugins_config(None).unwrap();
    let scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
    let entry = find_record_by_id(&scopes, "acme.signed-without-trust")
        .unwrap()
        .expect("hydrated signed record");

    assert_eq!(
        entry.record.status.validation.authenticity,
        DynamicPluginCheckState::Invalid
    );
    assert!(
        entry
            .record
            .status
            .last_error
            .as_ref()
            .unwrap()
            .message
            .contains("no trusted_public_keys")
    );
}

#[test]
fn hydrate_marks_signature_required_plugins_invalid_with_wrong_trusted_key() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    let config_dir = temp.path().join("xdg").join("nemo-relay");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    let manifest_path = write_dynamic_manifest_with_options(
        &plugin_dir,
        "acme.signed-wrong-key",
        &["plugin_worker"],
        Some("plugin.py.sig"),
    );
    write_detached_ed25519_signature(&plugin_dir, "plugin.py.sig");
    let wrong_public_key = generate_ed25519_public_key();

    std::fs::write(
        config_dir.join("plugins.toml"),
        format!(
            concat!(
                "[[plugins.dynamic]]\n",
                "manifest = {:?}\n\n",
                "[plugins.policy.defaults]\n",
                "attestation = \"signature_required\"\n",
                "trusted_public_keys = [{:?}]\n"
            ),
            manifest_path.to_string_lossy(),
            wrong_public_key
        ),
    )
    .unwrap();

    let resolved = resolve_plugins_config(None).unwrap();
    let scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
    let entry = find_record_by_id(&scopes, "acme.signed-wrong-key")
        .unwrap()
        .expect("hydrated signed record");

    assert_eq!(
        entry.record.status.validation.authenticity,
        DynamicPluginCheckState::Invalid
    );
    assert!(
        entry
            .record
            .status
            .last_error
            .as_ref()
            .unwrap()
            .message
            .contains("failed signature verification")
    );
}

#[test]
fn hydrate_marks_malformed_signature_files_invalid_when_signature_is_present() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    let config_dir = temp.path().join("xdg").join("nemo-relay");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    let manifest_path = write_dynamic_manifest_with_options(
        &plugin_dir,
        "acme.signed-malformed",
        &["plugin_worker"],
        Some("plugin.py.sig"),
    );
    std::fs::write(plugin_dir.join("plugin.py.sig"), "ed25519:not-base64\n").unwrap();
    let trusted_public_key = generate_ed25519_public_key();

    std::fs::write(
        config_dir.join("plugins.toml"),
        format!(
            concat!(
                "[[plugins.dynamic]]\n",
                "manifest = {:?}\n\n",
                "[plugins.policy.defaults]\n",
                "attestation = \"signature_if_present\"\n",
                "trusted_public_keys = [{:?}]\n"
            ),
            manifest_path.to_string_lossy(),
            trusted_public_key
        ),
    )
    .unwrap();

    let resolved = resolve_plugins_config(None).unwrap();
    let scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
    let entry = find_record_by_id(&scopes, "acme.signed-malformed")
        .unwrap()
        .expect("hydrated signed record");

    assert_eq!(
        entry.record.status.validation.authenticity,
        DynamicPluginCheckState::Invalid
    );
    assert!(
        entry
            .record
            .status
            .last_error
            .as_ref()
            .unwrap()
            .message
            .contains("invalid base64 signature")
    );
}

#[test]
fn enable_refuses_dynamic_plugins_blocked_by_host_policy_and_persists_status() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    let config_dir = temp.path().join("xdg").join("nemo-relay");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    let manifest_path = write_dynamic_manifest(&plugin_dir, "acme.enable-blocked");
    let server = crate::server::GatewayOverrides::default();

    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
    )
    .unwrap();

    std::fs::write(
        config_dir.join("plugins.toml"),
        format!(
            concat!(
                "[[plugins.dynamic]]\n",
                "manifest = {:?}\n\n",
                "[plugins.policy.defaults]\n",
                "allowed = false\n"
            ),
            manifest_path.to_string_lossy()
        ),
    )
    .unwrap();

    let error = enable(
        PluginsEnableRequest {
            id: "acme.enable-blocked".into(),
        },
        &server,
    )
    .unwrap_err();

    match error {
        CliError::PluginLifecycle {
            kind: PluginLifecycleFailureKind::Refused,
            ref message,
            ..
        } => assert!(message.contains("blocked by host policy")),
        other => panic!("unexpected enable policy error: {other}"),
    }
    let (command, target, kind, code, _) = error
        .as_plugin_lifecycle_error_context()
        .expect("plugin lifecycle error context");
    assert_eq!(command, "plugins enable");
    assert_eq!(target, Some("acme.enable-blocked"));
    assert_eq!(kind, PluginLifecycleFailureKind::Refused);
    assert_eq!(code, Some("policy_blocked"));

    let resolved = resolve_plugins_config(None).unwrap();
    let scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
    let entry = find_record_by_id(&scopes, "acme.enable-blocked")
        .unwrap()
        .expect("policy-updated record");
    assert!(!entry.record.spec.enabled);
    assert_eq!(
        entry.record.status.validation.policy_satisfied,
        DynamicPluginCheckState::Invalid
    );
    assert_eq!(
        entry
            .record
            .status
            .last_error
            .as_ref()
            .map(|error| error.phase.to_string()),
        Some("policy".into())
    );
}

#[test]
fn disable_succeeds_when_registered_plugin_manifest_is_unreadable() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    write_dynamic_manifest(&plugin_dir, "acme.guardrail");
    let server = crate::server::GatewayOverrides::default();

    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir.clone(),
        },
        &server,
    )
    .unwrap();

    enable(
        PluginsEnableRequest {
            id: "acme.guardrail".into(),
        },
        &server,
    )
    .unwrap();

    std::fs::remove_file(plugin_dir.join("relay-plugin.toml")).unwrap();

    disable(
        PluginsDisableRequest {
            id: "acme.guardrail".into(),
        },
        &server,
    )
    .unwrap();

    let scopes = load_scoped_registries(None).unwrap();
    let entry = find_record_by_id(&scopes, "acme.guardrail")
        .unwrap()
        .expect("disabled plugin record");
    assert!(!entry.record.spec.enabled);
}

#[test]
fn validate_marks_registered_plugins_invalid_when_host_policy_blocks_them() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    let config_dir = temp.path().join("xdg").join("nemo-relay");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    let manifest_path = write_dynamic_manifest(&plugin_dir, "acme.validate-blocked");
    let server = crate::server::GatewayOverrides::default();

    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
    )
    .unwrap();

    std::fs::write(
        config_dir.join("plugins.toml"),
        format!(
            concat!(
                "[[plugins.dynamic]]\n",
                "manifest = {:?}\n\n",
                "[plugins.policy.defaults]\n",
                "startup = \"required\"\n",
                "attestation = \"signature_required\"\n",
                "allowed = false\n"
            ),
            manifest_path.to_string_lossy()
        ),
    )
    .unwrap();

    std::fs::remove_file(temp.path().join("system/plugins.toml")).unwrap();

    let _ = validate(
        PluginsValidateRequest {
            target: "acme.validate-blocked".into(),
            json: false,
        },
        &server,
    )
    .unwrap();

    let persisted_state: serde_json::Value =
        serde_json::from_slice(&std::fs::read(config_dir.join(".dynamic-plugins.json")).unwrap())
            .unwrap();
    assert_eq!(
        persisted_state["records"][0]["status"]["validation"]["policy_satisfied"], "invalid",
        "explicit validate should persist its policy result"
    );

    let resolved = resolve_plugins_config(None).unwrap();
    let scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
    let entry = find_record_by_id(&scopes, "acme.validate-blocked")
        .unwrap()
        .expect("policy-updated record");

    assert_eq!(
        entry.record.status.validation.policy_satisfied,
        DynamicPluginCheckState::Invalid
    );
    assert_eq!(
        entry.record.status.validation.message.as_deref(),
        Some("validated by CLI")
    );
    let (blocked_manifest, blocked_manifest_ref) =
        DynamicPluginManifest::load_from_path(&manifest_path)
            .map_err(|error| CliError::Config(error.to_string()))
            .unwrap();
    let blocked_policy =
        evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &blocked_manifest);
    let blocked_trust =
        evaluate_dynamic_plugin_trust(&blocked_manifest, &blocked_manifest_ref, &blocked_policy);
    let blocked_summary = PluginValidationSummaryView {
        manifest: &blocked_manifest,
        manifest_ref: &blocked_manifest_ref,
        entry: Some(&entry),
        host_config: None,
        policy: &blocked_policy,
        trust: &blocked_trust,
    }
    .to_string();
    assert!(blocked_summary.contains("host policy blocks it"));
    assert!(blocked_summary.contains("policy_state: invalid"));
    let blocked_list = PluginListView {
        records: std::slice::from_ref(&entry),
        host_config_by_id: &std::collections::HashMap::new(),
    }
    .to_string();
    assert!(blocked_list.contains("POLICY"));
    assert!(blocked_list.contains("invalid"));
    let blocked_validate_value = serde_json::to_value(responses::validate_success(
        responses::ValidateResponseInput {
            command: "plugins validate",
            target: Some("acme.validate-blocked"),
            target_kind: "plugin_id",
            resolved_plugin_id: Some("acme.validate-blocked"),
            manifest: &blocked_manifest,
            manifest_ref: &blocked_manifest_ref,
            entry: Some(&entry),
            host_config: None,
            policy: &blocked_policy,
            trust: &blocked_trust,
        },
    ))
    .unwrap();
    assert_eq!(
        blocked_validate_value["data"]["valid"],
        serde_json::json!(false)
    );
    assert_eq!(
        blocked_validate_value["data"]["policy_state"],
        serde_json::json!("invalid")
    );
    assert!(
        blocked_validate_value["data"]["errors"][0]
            .as_str()
            .unwrap()
            .contains("blocked by host policy")
    );
    assert_eq!(
        entry
            .record
            .status
            .startup_class
            .map(|value| value.to_string()),
        Some("required".into())
    );
    assert_eq!(
        entry
            .record
            .status
            .attestation_mode
            .map(|value| value.to_string()),
        Some("signature_required".into())
    );
    assert_eq!(
        entry
            .record
            .status
            .last_error
            .as_ref()
            .map(|error| error.phase.to_string()),
        Some("policy".into())
    );
}

#[test]
fn add_can_revive_tombstoned_records() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    write_dynamic_manifest(&plugin_dir, "acme.revive");
    let server = crate::server::GatewayOverrides::default();

    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir.clone(),
        },
        &server,
    )
    .unwrap();

    remove(
        PluginsRemoveRequest {
            id: "acme.revive".into(),
        },
        &server,
    )
    .unwrap();

    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
    )
    .unwrap();

    let resolved = resolve_plugins_config(None).unwrap();
    let scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
    let revived = find_record_by_id(&scopes, "acme.revive")
        .unwrap()
        .expect("revived record");
    assert!(!revived.record.is_tombstoned());
    assert!(revived.record.spec.present);
}

#[test]
fn json_helpers_emit_stable_success_and_failure_shapes() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest_path = write_dynamic_manifest(&plugin_dir, "acme.json");
    let server = GatewayOverrides::default();

    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
    )
    .unwrap();

    let resolved = resolve_plugins_config(None).unwrap();
    let host_config_by_id = host_config_by_id(&resolved);
    let scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
    let records = collect_records(&scopes, false);
    let entry = find_record_by_id(&scopes, "acme.json")
        .unwrap()
        .expect("json record");
    let (manifest, manifest_ref) = DynamicPluginManifest::load_from_path(&manifest_path)
        .map_err(|error| CliError::Config(error.to_string()))
        .unwrap();

    let list_value = serde_json::to_value(responses::list_success(
        "plugins list",
        None,
        &records,
        &host_config_by_id,
    ))
    .unwrap();
    assert_eq!(list_value["schema_version"], serde_json::json!(1));
    assert_eq!(list_value["ok"], serde_json::json!(true));
    assert_eq!(list_value["data"][0]["id"], serde_json::json!("acme.json"));

    let inspect_value = serde_json::to_value(responses::inspect_success(
        "plugins inspect",
        "acme.json",
        &entry,
        &manifest,
        &manifest_ref,
        host_config_by_id.get("acme.json"),
        &evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest),
    ))
    .unwrap();
    assert_eq!(inspect_value["data"]["id"], serde_json::json!("acme.json"));
    assert_eq!(
        inspect_value["data"]["source"]["manifest_ref"],
        serde_json::json!(manifest_ref)
    );
    assert_eq!(
        inspect_value["data"]["environment_state"],
        serde_json::json!("unknown")
    );
    assert_eq!(
        inspect_value["data"]["host_config"],
        serde_json::Value::Null
    );

    let validate_policy =
        evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest);
    let validate_trust = evaluate_dynamic_plugin_trust(&manifest, &manifest_ref, &validate_policy);
    let validate_value = serde_json::to_value(responses::validate_success(
        responses::ValidateResponseInput {
            command: "plugins validate",
            target: Some("acme.json"),
            target_kind: "plugin_id",
            resolved_plugin_id: Some("acme.json"),
            manifest: &manifest,
            manifest_ref: &manifest_ref,
            entry: Some(&entry),
            host_config: host_config_by_id.get("acme.json"),
            policy: &validate_policy,
            trust: &validate_trust,
        },
    ))
    .unwrap();
    assert_eq!(
        validate_value["data"]["target_kind"],
        serde_json::json!("plugin_id")
    );
    assert_eq!(validate_value["data"]["valid"], serde_json::json!(true));
    assert_eq!(
        validate_value["data"]["environment_state"],
        serde_json::json!("unknown")
    );
    assert_eq!(
        validate_value["data"]["policy_state"],
        serde_json::json!("valid")
    );
    assert_eq!(
        validate_value["data"]["startup_class"],
        serde_json::json!("optional")
    );
    assert_eq!(
        validate_value["data"]["attestation_mode"],
        serde_json::json!("signature_if_present")
    );

    let failure = serde_json::to_value(responses::failure(
        "plugins inspect",
        Some("missing.plugin"),
        PluginLifecycleFailureKind::NotFound,
        None,
        "missing plugin",
    ))
    .unwrap();
    assert_eq!(failure["ok"], serde_json::json!(false));
    assert_eq!(failure["error"]["code"], serde_json::json!("not_found"));

    let refused = serde_json::to_value(responses::failure(
        "plugins add",
        Some("acme.blocked"),
        PluginLifecycleFailureKind::Refused,
        Some("policy_blocked"),
        "blocked by host policy",
    ))
    .unwrap();
    assert_eq!(
        refused["error"]["code"],
        serde_json::json!("policy_blocked")
    );
}

#[test]
fn plugin_removal_does_not_transfer_artifact_approval_to_a_replacement() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let id = "acme.pinned";
    let plugin_dir = temp.path().join("plugin");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest = write_dynamic_manifest(&plugin_dir, id);
    let (original, _) = DynamicPluginManifest::load_from_path(&manifest).unwrap();
    let digest = original.integrity.unwrap().sha256.unwrap();
    let config = crate::configuration::user_plugin_config_path().unwrap();
    std::fs::create_dir_all(config.parent().unwrap()).unwrap();
    let exception =
        format!("[plugins.policy.overrides.{id:?}]\nattestation = \"integrity_only\"\n");
    let request = || PluginsAddRequest {
        scope: ConfigurationScope::User,
        path: plugin_dir.clone(),
    };
    let server = GatewayOverrides::default();

    let error = add(request(), &server).unwrap_err().to_string();
    assert!(
        error.contains("requires integrity.signature under host policy"),
        "{error}"
    );
    std::fs::write(&config, &exception).unwrap();
    let error = add(request(), &server).unwrap_err().to_string();
    assert!(
        error.contains("requires a verified signature or an approved artifact_sha256"),
        "{error}"
    );

    std::fs::write(
        &config,
        format!("{exception}artifact_sha256 = {digest:?}\n"),
    )
    .unwrap();
    add(request(), &server).unwrap();
    remove(PluginsRemoveRequest { id: id.into() }, &server).unwrap();
    let policy = std::fs::read_to_string(&config).unwrap();
    assert!(policy.contains(&format!("artifact_sha256 = {digest:?}")));
    add(request(), &server).unwrap();
    remove(PluginsRemoveRequest { id: id.into() }, &server).unwrap();

    let replacement = b"different executable fixture";
    let replacement_digest = format!(
        "sha256:{}",
        Sha256::digest(replacement)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    );
    std::fs::write(plugin_dir.join("plugin.py"), replacement).unwrap();
    let updated_manifest = std::fs::read_to_string(&manifest)
        .unwrap()
        .replace(&digest, &replacement_digest);
    std::fs::write(&manifest, updated_manifest).unwrap();
    let error = add(request(), &server).unwrap_err().to_string();
    assert!(
        error.contains("does not match artifact_sha256 in host policy"),
        "{error}"
    );
    assert_eq!(std::fs::read_to_string(&config).unwrap(), policy);

    std::fs::write(
        &config,
        format!("{exception}artifact_sha256 = {replacement_digest:?}\n"),
    )
    .unwrap();
    add(request(), &server).unwrap();
}

#[test]
fn remove_tolerates_unreadable_non_target_manifest_entries() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    let broken_dir = temp.path().join("plugins").join("broken");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::create_dir_all(&broken_dir).unwrap();
    let manifest_path = write_dynamic_manifest(&plugin_dir, "acme.guardrail");
    let server = GatewayOverrides::default();

    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
    )
    .unwrap();

    let plugins_toml = temp
        .path()
        .join("xdg")
        .join("nemo-relay")
        .join("plugins.toml");
    std::fs::write(
        &plugins_toml,
        format!(
            "[[plugins.dynamic]]\nmanifest = {:?}\n\n[[plugins.dynamic]]\nmanifest = {:?}\n",
            manifest_path.to_string_lossy(),
            broken_dir.join("missing.toml").to_string_lossy()
        ),
    )
    .unwrap();

    remove(
        PluginsRemoveRequest {
            id: "acme.guardrail".into(),
        },
        &server,
    )
    .unwrap();

    let rendered = std::fs::read_to_string(&plugins_toml).unwrap();
    assert!(!rendered.contains("acme.guardrail"));
    assert!(rendered.contains("missing.toml"));
}

#[test]
fn remove_reports_malformed_dynamic_plugin_containers() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let plugins_toml = temp.path().join("plugins.toml");

    std::fs::write(&plugins_toml, "[plugins]\ndynamic = \"oops\"\n").unwrap();
    let error = remove_dynamic_plugin_reference(&plugins_toml, "acme.guardrail", None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("plugins.dynamic must be an array of tables"));

    std::fs::write(&plugins_toml, "plugins = \"oops\"\n").unwrap();
    let error = remove_dynamic_plugin_reference(&plugins_toml, "acme.guardrail", None)
        .unwrap_err()
        .to_string();
    assert!(error.contains("[plugins] must be a table"));
}

#[test]
fn plugin_config_writes_and_rollback_preserve_a_newer_policy() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("plugins.toml");
    let original = "[plugins.policy.defaults]\nattestation = \"signature_if_present\"\n";
    let newer = "[plugins.policy.defaults]\nattestation = \"signature_required\"\n";
    std::fs::write(&config, original).unwrap();
    let _lock = lock_plugin_toml(&config).unwrap();
    assert!(lock_plugin_toml(&config).is_err());

    std::fs::write(&config, newer).unwrap();
    assert!(
        append_dynamic_plugin_reference(&config, "relay-plugin.toml", None, Some(original))
            .is_err()
    );
    assert_eq!(std::fs::read_to_string(&config).unwrap(), newer);

    let published =
        append_dynamic_plugin_reference(&config, "relay-plugin.toml", None, Some(newer)).unwrap();
    std::fs::write(&config, original).unwrap();
    assert!(restore_plugin_toml_if_current(&config, Some(newer), &published).is_err());
    assert_eq!(std::fs::read_to_string(&config).unwrap(), original);
}

#[test]
fn append_reports_malformed_dynamic_plugin_containers() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let plugins_toml = temp.path().join("plugins.toml");

    std::fs::write(&plugins_toml, "plugins = \"oops\"\n").unwrap();
    let error = append_dynamic_plugin_reference(
        &plugins_toml,
        "/tmp/plugin/relay-plugin.toml",
        None,
        plugin_toml_contents(&plugins_toml).unwrap().as_deref(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("[plugins] must be a table"));

    std::fs::write(&plugins_toml, "[plugins]\ndynamic = \"oops\"\n").unwrap();
    let error = append_dynamic_plugin_reference(
        &plugins_toml,
        "/tmp/plugin/relay-plugin.toml",
        None,
        plugin_toml_contents(&plugins_toml).unwrap().as_deref(),
    )
    .unwrap_err()
    .to_string();
    assert!(error.contains("plugins.dynamic must be an array of tables"));
}

#[test]
fn remove_matches_relative_target_manifest_refs_without_loading_manifest() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let config_dir = temp.path().join("xdg").join("nemo-relay");
    let plugin_dir = temp.path().join("plugins").join("acme");
    std::fs::create_dir_all(&config_dir).unwrap();
    std::fs::create_dir_all(&plugin_dir).unwrap();

    let manifest_path = plugin_dir.join("relay-plugin.toml");
    std::fs::write(
        &manifest_path,
        r#"
manifest_version = 1

[plugin]
id = "acme.guardrail"
kind = "worker"
"#,
    )
    .unwrap();

    let plugins_toml = config_dir.join("plugins.toml");
    std::fs::write(
        &plugins_toml,
        "[[plugins.dynamic]]\nmanifest = \"../plugins/acme/relay-plugin.toml\"\n",
    )
    .unwrap();

    std::fs::remove_file(&manifest_path).unwrap();

    let removed = remove_dynamic_plugin_reference(
        &plugins_toml,
        "acme.guardrail",
        Some("../plugins/acme/relay-plugin.toml"),
    )
    .unwrap();
    assert!(removed);
    let rendered = std::fs::read_to_string(&plugins_toml).unwrap();
    assert!(!rendered.contains("relay-plugin.toml"));
}

#[test]
fn inspect_redacts_host_config_values() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest_path = write_dynamic_manifest(&plugin_dir, "acme.redacted");
    let server = GatewayOverrides::default();

    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
    )
    .unwrap();

    let plugins_toml = temp
        .path()
        .join("xdg")
        .join("nemo-relay")
        .join("plugins.toml");
    std::fs::write(
        &plugins_toml,
        format!(
            "[[plugins.dynamic]]\nmanifest = {:?}\nconfig = {{ api_key = \"secret-token\", region = \"us-west-2\" }}\n",
            manifest_path.to_string_lossy()
        ),
    )
    .unwrap();

    let resolved = resolve_plugins_config(None).unwrap();
    let host_config_by_id = host_config_by_id(&resolved);
    let scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
    let entry = find_record_by_id(&scopes, "acme.redacted")
        .unwrap()
        .expect("redacted record");
    let (manifest, manifest_ref) = DynamicPluginManifest::load_from_path(&manifest_path)
        .map_err(|error| CliError::Config(error.to_string()))
        .unwrap();

    let inspect_output = PluginInspectView {
        entry: &entry,
        manifest: &manifest,
        manifest_ref: &manifest_ref,
        host_config: host_config_by_id.get("acme.redacted"),
        policy: &evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest),
    }
    .to_string();
    assert!(!inspect_output.contains("secret-token"));
    let inspect_output: serde_json::Value = serde_saphyr::from_str(&inspect_output).unwrap();
    assert_eq!(
        inspect_output["host_config"]["api_key"].as_str(),
        Some("<redacted>")
    );
    assert_eq!(
        inspect_output["host_config"]["region"].as_str(),
        Some("<redacted>")
    );

    let inspect_value = serde_json::to_value(responses::inspect_success(
        "plugins inspect",
        "acme.redacted",
        &entry,
        &manifest,
        &manifest_ref,
        host_config_by_id.get("acme.redacted"),
        &evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest),
    ))
    .unwrap();
    assert_eq!(
        inspect_value["data"]["host_config"]["api_key"],
        serde_json::json!("<redacted>")
    );
    assert_eq!(
        inspect_value["data"]["host_config"]["region"],
        serde_json::json!("<redacted>")
    );
    assert_eq!(inspect_value["data"]["host_config_status"], "present");
}

#[test]
fn inspect_and_validate_report_current_native_read_grant_without_config_values() {
    for native in [true, false] {
        let temp = tempfile::tempdir().unwrap();
        let _env = EnvScope::hermetic_unsigned(&temp);
        let _cwd = CurrentDirGuard::enter(temp.path());
        let plugin_dir = temp.path().join("plugin");
        std::fs::create_dir_all(&plugin_dir).unwrap();
        let id = "acme.read-grant";
        let manifest_path = if native {
            write_native_dynamic_manifest(&plugin_dir, id)
        } else {
            write_dynamic_manifest(&plugin_dir, id)
        };
        let (manifest, manifest_ref) =
            DynamicPluginManifest::load_from_path(&manifest_path).unwrap();
        let config_path = temp.path().join("plugins.toml");
        let mut original_entry = None;
        for (policy_toml, granted) in [
            ("", false),
            (
                "[plugins.policy.defaults]\nnative_diagnostics_read_context = true",
                true,
            ),
            (
                concat!(
                    "[plugins.policy.defaults]\nnative_diagnostics_read_context = true\n",
                    "[plugins.policy.overrides.\"acme.read-grant\"]\nnative_diagnostics_read_context = false"
                ),
                false,
            ),
        ] {
            std::fs::write(
                &config_path,
                format!(
                    "[[plugins.dynamic]]\nmanifest = {:?}\nconfig = {{ api_key = \"secret-token\", native_diagnostics_read_context = true }}\n{policy_toml}\n",
                    manifest_path.to_string_lossy()
                ),
            )
            .unwrap();
            let resolved = resolve_plugins_config_with_path(None, Some(&config_path)).unwrap();
            // Keep the originally discovered record: permission must come from current policy.
            if original_entry.is_none() {
                let scopes = load_and_hydrate_scopes(Some(&config_path), &resolved).unwrap();
                original_entry = find_record_by_id(&scopes, id).unwrap();
            }
            let entry = original_entry.as_ref().expect("discovered plugin");
            let host_configs = host_config_by_id(&resolved);
            let host_config = host_configs.get(id);
            let policy =
                evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest);
            let trust = evaluate_dynamic_plugin_trust(&manifest, &manifest_ref, &policy);
            let expected = native && granted;
            let inspect_json = serde_json::to_value(responses::inspect_success(
                "plugins inspect",
                id,
                entry,
                &manifest,
                &manifest_ref,
                host_config,
                &policy,
            ))
            .unwrap();
            let inspect_text = PluginInspectView {
                entry,
                manifest: &manifest,
                manifest_ref: &manifest_ref,
                host_config,
                policy: &policy,
            }
            .to_string();
            let inspect_yaml: serde_json::Value = serde_saphyr::from_str(&inspect_text).unwrap();
            assert_eq!(inspect_json["data"], inspect_yaml);
            assert_eq!(inspect_yaml["native_diagnostics_read_context"], expected);
            assert_eq!(inspect_yaml["host_config"]["api_key"], "<redacted>");
            assert_eq!(
                inspect_yaml["host_config"]["native_diagnostics_read_context"],
                "<redacted>"
            );
            // Validation supports both an installed ID and a standalone manifest path.
            for registered_entry in [Some(entry), None] {
                let validate_json = serde_json::to_value(responses::validate_success(
                    responses::ValidateResponseInput {
                        command: "plugins validate",
                        target: Some(id),
                        target_kind: if registered_entry.is_some() {
                            "id"
                        } else {
                            "path"
                        },
                        resolved_plugin_id: Some(id),
                        manifest: &manifest,
                        manifest_ref: &manifest_ref,
                        entry: registered_entry,
                        host_config,
                        policy: &policy,
                        trust: &trust,
                    },
                ))
                .unwrap();
                let validate_text = PluginValidationSummaryView {
                    manifest: &manifest,
                    manifest_ref: &manifest_ref,
                    entry: registered_entry,
                    host_config,
                    policy: &policy,
                    trust: &trust,
                }
                .to_string();
                assert_eq!(
                    validate_json["data"]["native_diagnostics_read_context"],
                    expected
                );
                assert!(
                    validate_text.contains(&format!("native_diagnostics_read_context: {expected}"))
                );
                for output in [
                    &inspect_text,
                    &inspect_json.to_string(),
                    &validate_text,
                    &validate_json.to_string(),
                ] {
                    assert!(!output.contains("secret-token"));
                    assert!(!output.contains("trusted_public_keys"));
                }
            }
        }
    }
}

#[test]
fn inspect_distinguishes_empty_host_config_from_missing_host_config() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugins").join("acme");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest_path = write_dynamic_manifest(&plugin_dir, "acme.empty-config");
    let server = GatewayOverrides::default();

    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
    )
    .unwrap();

    let plugins_toml = temp
        .path()
        .join("xdg")
        .join("nemo-relay")
        .join("plugins.toml");
    std::fs::write(
        &plugins_toml,
        format!(
            "[[plugins.dynamic]]\nmanifest = {:?}\nconfig = {{}}\n",
            manifest_path.to_string_lossy()
        ),
    )
    .unwrap();

    let resolved = resolve_plugins_config(None).unwrap();
    let host_config_by_id = host_config_by_id(&resolved);
    let scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
    let entry = find_record_by_id(&scopes, "acme.empty-config")
        .unwrap()
        .expect("empty-config record");
    let (manifest, manifest_ref) = DynamicPluginManifest::load_from_path(&manifest_path)
        .map_err(|error| CliError::Config(error.to_string()))
        .unwrap();

    let inspect_output = PluginInspectView {
        entry: &entry,
        manifest: &manifest,
        manifest_ref: &manifest_ref,
        host_config: host_config_by_id.get("acme.empty-config"),
        policy: &evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest),
    }
    .to_string();
    let inspect_output: serde_json::Value = serde_saphyr::from_str(&inspect_output).unwrap();
    assert_eq!(
        inspect_output["host_config_status"].as_str(),
        Some("present")
    );
    assert_eq!(
        inspect_output["host_config"]
            .as_object()
            .expect("empty host config should render as an object")
            .len(),
        0
    );

    let inspect_value = serde_json::to_value(responses::inspect_success(
        "plugins inspect",
        "acme.empty-config",
        &entry,
        &manifest,
        &manifest_ref,
        host_config_by_id.get("acme.empty-config"),
        &evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest),
    ))
    .unwrap();
    assert_eq!(inspect_value["data"]["host_config_status"], "present");
    assert_eq!(
        inspect_value["data"]["host_config"]
            .as_object()
            .expect("empty host config should serialize as an object")
            .len(),
        0
    );
}

fn required_lifecycle_record(
    temp: &tempfile::TempDir,
    plugin_id: &str,
) -> ScopedDynamicPluginRecord {
    let plugin_dir = temp.path().join(plugin_id);
    std::fs::create_dir_all(&plugin_dir).unwrap();
    write_dynamic_manifest(&plugin_dir, plugin_id);
    let server = GatewayOverrides::default();
    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
    )
    .unwrap();
    let scopes = load_scoped_registries(None).unwrap();
    let mut entry = find_record_by_id(&scopes, plugin_id).unwrap().unwrap();
    entry.record.status.startup_class =
        Some(nemo_relay_plugin_host::dynamic::DynamicPluginStartupClass::Required);
    entry
}

#[test]
fn lifecycle_helpers_cover_environment_manifest_scope_and_restore_paths() {
    let temp = tempfile::tempdir().unwrap();
    let plugin_id = "acme.lifecycle-helpers";
    assert_eq!(
        environment_last_error(plugin_id, DynamicPluginCheckState::Valid, None),
        None
    );
    let missing = environment_last_error(plugin_id, DynamicPluginCheckState::Invalid, None)
        .expect("invalid environment should produce a diagnostic");
    assert_eq!(missing.code, "environment_failed");
    assert!(missing.message.contains("has no lifecycle-managed"));
    let unavailable = environment_last_error(
        plugin_id,
        DynamicPluginCheckState::Invalid,
        Some("managed/python"),
    )
    .expect("invalid referenced environment should produce a diagnostic");
    assert!(
        unavailable
            .message
            .contains("managed/python is unavailable")
    );

    let mut scopes = Vec::new();
    let plugins_path = temp.path().join("plugins.toml");
    let state_path = temp.path().join("state.json");
    let first = ensure_scope(
        &mut scopes,
        RegistryScope::User,
        plugins_path.clone(),
        state_path.clone(),
    );
    let existing = ensure_scope(
        &mut scopes,
        RegistryScope::User,
        plugins_path.clone(),
        state_path,
    );
    assert_eq!((first, existing, scopes.len()), (0, 0, 1));
    assert!(!scope_flags_selected(&ConfigurationScope::Default));
    assert!(scope_flags_selected(&ConfigurationScope::User));

    std::fs::write(&plugins_path, "[plugins]\n").unwrap();
    let _lock = lock_plugin_toml(&plugins_path).unwrap();
    restore_plugin_toml_if_current(&plugins_path, Some(""), "[plugins]\n").unwrap();
    assert_eq!(std::fs::read(&plugins_path).unwrap(), b"");
    restore_plugin_toml_if_current(&plugins_path, None, "").unwrap();
    assert!(!plugins_path.exists());
    assert!(restore_plugin_toml_if_current(&plugins_path, None, "").is_err());
}

#[test]
fn manifest_helpers_report_missing_and_invalid_sources() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let mut entry = required_lifecycle_record(&temp, "acme.manifest-helpers");
    entry.record.source.manifest_ref = None;
    let error = manifest_ref_from_record(&entry.record).unwrap_err();
    assert!(error.to_string().contains("has no manifest_ref"));

    let missing = temp.path().join("missing-manifest.toml");
    let error = load_manifest_for_action("inspect", &missing).unwrap_err();
    assert!(error.to_string().contains("dynamic plugin inspect failed"));
}

#[test]
fn required_startup_failure_reports_policy_trust_and_environment_failures() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let mut entry = required_lifecycle_record(&temp, "acme.required-checks");

    entry.record.status.validation.policy_satisfied = DynamicPluginCheckState::Invalid;
    let failure = required_startup_failure(&entry, &[]).unwrap();
    assert!(failure.contains("blocked by host policy"));

    entry.record.status.validation.policy_satisfied = DynamicPluginCheckState::Valid;
    entry.record.status.validation.integrity = DynamicPluginCheckState::Invalid;
    let failure = required_startup_failure(&entry, &[]).unwrap();
    assert!(failure.contains("trust verification failed"));

    entry.record.status.validation.integrity = DynamicPluginCheckState::Valid;
    entry.record.status.validation.environment = DynamicPluginCheckState::Invalid;
    let failure = required_startup_failure(&entry, &[]).unwrap();
    assert!(failure.contains("environment is unavailable"));
}

#[test]
fn required_startup_failure_reports_custom_and_manifest_diagnostics() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let mut entry = required_lifecycle_record(&temp, "acme.required-manifest");
    entry.record.status.validation.policy_satisfied = DynamicPluginCheckState::Invalid;
    entry.record.status.last_error = Some(DynamicPluginFailure {
        phase: DynamicPluginFailurePhase::Validation,
        code: "custom_failure".into(),
        message: "custom lifecycle diagnostic".into(),
    });
    let failure = required_startup_failure(&entry, &[]).unwrap();
    assert!(failure.contains("custom lifecycle diagnostic"));

    entry.record.status.last_error = None;
    entry.record.status.validation.policy_satisfied = DynamicPluginCheckState::Valid;
    entry.record.source.manifest_ref = None;
    let failure = required_startup_failure(&entry, &[]).unwrap();
    assert!(failure.contains("has no manifest_ref"));

    let missing = temp.path().join("removed-manifest.toml");
    entry.record.source.manifest_ref = Some(missing.display().to_string());
    let failure = required_startup_failure(&entry, &[]).unwrap();
    assert!(failure.contains("is no longer available"));

    let invalid = temp.path().join("invalid-manifest.toml");
    std::fs::write(&invalid, b"not valid TOML = [").unwrap();
    entry.record.source.manifest_ref = Some(invalid.display().to_string());
    let failure = required_startup_failure(&entry, &[]).unwrap();
    assert!(failure.contains("is unreadable"));
}

#[test]
fn required_startup_failure_accepts_optional_and_readable_plugins() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let mut entry = required_lifecycle_record(&temp, "acme.required-ready");
    assert_eq!(required_startup_failure(&entry, &[]), None);

    entry.record.status.startup_class =
        Some(nemo_relay_plugin_host::dynamic::DynamicPluginStartupClass::Optional);
    entry.record.status.validation.policy_satisfied = DynamicPluginCheckState::Invalid;
    assert_eq!(required_startup_failure(&entry, &[]), None);
}

#[test]
fn lifecycle_commands_cover_json_and_human_output_paths() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let server = GatewayOverrides::default();

    list(
        PluginsListRequest {
            all: false,
            json: false,
        },
        &server,
    )
    .unwrap();
    list(
        PluginsListRequest {
            all: false,
            json: true,
        },
        &server,
    )
    .unwrap();

    let plugin_dir = temp.path().join("output-plugin");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest_path = write_dynamic_manifest(&plugin_dir, "acme.output");
    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
    )
    .unwrap();

    let _ = validate(
        PluginsValidateRequest {
            target: manifest_path.display().to_string(),
            json: false,
        },
        &server,
    )
    .unwrap();
    let _ = validate(
        PluginsValidateRequest {
            target: manifest_path.display().to_string(),
            json: true,
        },
        &server,
    )
    .unwrap();
    let _ = validate(
        PluginsValidateRequest {
            target: "acme.output".into(),
            json: false,
        },
        &server,
    )
    .unwrap();
    let _ = validate(
        PluginsValidateRequest {
            target: "acme.output".into(),
            json: true,
        },
        &server,
    )
    .unwrap();
    list(
        PluginsListRequest {
            all: false,
            json: false,
        },
        &server,
    )
    .unwrap();
    list(
        PluginsListRequest {
            all: false,
            json: true,
        },
        &server,
    )
    .unwrap();
    inspect(
        PluginsInspectRequest {
            id: "acme.output".into(),
            json: false,
        },
        &server,
    )
    .unwrap();
    inspect(
        PluginsInspectRequest {
            id: "acme.output".into(),
            json: true,
        },
        &server,
    )
    .unwrap();
}

#[test]
fn validate_rejects_a_missing_path_target() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let missing = temp.path().join("missing").join("relay-plugin.toml");
    let error = validate(
        PluginsValidateRequest {
            target: missing.display().to_string(),
            json: false,
        },
        &GatewayOverrides::default(),
    )
    .unwrap_err();
    assert!(error.to_string().contains("does not exist"));
}

#[cfg(unix)]
#[test]
fn python_environment_snapshot_preserves_launchers_and_lib_alias_without_copying_caches() {
    use std::os::unix::fs::symlink;
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("venv");
    let destination = temp.path().join("snapshot");
    let external_python = temp.path().join("external-python");
    std::fs::write(&external_python, "external interpreter").unwrap();
    std::fs::create_dir_all(source.join("bin")).unwrap();
    std::fs::create_dir_all(source.join("lib/package/__pycache__")).unwrap();
    std::fs::write(source.join("pyvenv.cfg"), "home = external").unwrap();
    std::fs::write(source.join("lib/package/__init__.py"), "value = 1").unwrap();
    std::fs::write(source.join("lib/package/compiled.pyc"), "cache").unwrap();
    std::fs::write(source.join("lib/package/__pycache__/module.pyc"), "cache").unwrap();
    symlink(&external_python, source.join("bin/python")).unwrap();
    symlink("python", source.join("bin/python3")).unwrap();
    symlink("lib", source.join("lib64")).unwrap();
    copy_snapshot_directory(
        &source,
        &destination,
        &mut HashMap::new(),
        &mut SnapshotBudget::default(),
        true,
        &mut Vec::new(),
    )
    .unwrap();
    assert_eq!(
        std::fs::read_link(destination.join("lib64")).unwrap(),
        Path::new("lib")
    );
    assert_eq!(
        std::fs::read_link(destination.join("bin/python")).unwrap(),
        external_python
    );
    assert_eq!(
        std::fs::read_link(destination.join("bin/python3")).unwrap(),
        Path::new("python")
    );
    assert_eq!(
        std::fs::read_to_string(destination.join("lib/package/__init__.py")).unwrap(),
        "value = 1"
    );
    assert!(!destination.join("lib/package/compiled.pyc").exists());
    assert!(!destination.join("lib/package/__pycache__").exists());
    assert_eq!(
        std::fs::read_to_string(external_python).unwrap(),
        "external interpreter"
    );
}

#[test]
fn gateway_skips_optional_plugins_with_failed_integrity_or_attestation() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let server = GatewayOverrides::default();
    for (plugin_id, native) in [("acme.trust-native", true), ("acme.trust-worker", false)] {
        let plugin_dir = temp.path().join(plugin_id);
        std::fs::create_dir_all(&plugin_dir).unwrap();
        if native {
            write_native_dynamic_manifest(&plugin_dir, plugin_id);
        } else {
            write_dynamic_manifest(&plugin_dir, plugin_id);
        }
        add(
            PluginsAddRequest {
                scope: ConfigurationScope::User,
                path: plugin_dir.clone(),
            },
            &server,
        )
        .unwrap();
        enable(
            PluginsEnableRequest {
                id: plugin_id.into(),
            },
            &server,
        )
        .unwrap();
        let mut resolved = resolve_plugins_config(None).unwrap();
        allow_unsigned_test_plugins(&mut resolved);
        assert_eq!(
            active_dynamic_plugin_components(None, &resolved)
                .unwrap()
                .len(),
            1
        );

        resolved.dynamic_plugin_policy.defaults.attestation =
            Some(nemo_relay_plugin_host::dynamic::DynamicPluginAttestationMode::SignatureRequired);
        assert!(
            active_dynamic_plugin_components(None, &resolved)
                .unwrap()
                .is_empty()
        );
        assert!(enforce_required_dynamic_plugin_startup(None, &resolved).is_ok());

        allow_unsigned_test_plugins(&mut resolved);
        let artifact = if native {
            "libfixture_native.so"
        } else {
            "plugin.py"
        };
        std::fs::write(plugin_dir.join(artifact), b"modified artifact").unwrap();
        assert!(
            active_dynamic_plugin_components(None, &resolved)
                .unwrap()
                .is_empty()
        );
        assert!(enforce_required_dynamic_plugin_startup(None, &resolved).is_ok());

        resolved.dynamic_plugin_policy.defaults.startup =
            Some(nemo_relay_plugin_host::dynamic::DynamicPluginStartupClass::Required);
        assert!(enforce_required_dynamic_plugin_startup(None, &resolved).is_err());
    }
}

#[test]
fn streamed_integrity_hashes_preserve_existing_digest_formats_and_snapshot_bytes() {
    let temp = tempfile::tempdir().unwrap();
    let root = temp.path().join("source");
    std::fs::create_dir(&root).unwrap();
    std::fs::write(root.join("empty.bin"), []).unwrap();
    let payload = vec![b'Z'; 3 * 64 * 1024 + 17];
    let source = root.join("large.bin");
    std::fs::write(&source, &payload).unwrap();
    // These hashes use the old format. Empty files and files larger than one
    // chunk must keep the same hashes so existing attestations stay valid.
    let snapshot_digest = "1a09783296332b227ef7ed966085d214181f136f56bb59f8c937efa13c9ffd6b";
    assert_eq!(snapshot_tree_digest(&root, None).unwrap(), snapshot_digest);
    assert_eq!(
        environment::environment_tree_digest(&root).unwrap(),
        if cfg!(windows) {
            "f67f5b5c51f9750b11b746c8a72a1aacc9d6785b91bb7c52ebcce13d91caab01"
        } else {
            "2db2539838ba8aff0a6f03268048dd9a0051b1902dd368f57f447f2155f2d092"
        }
    );

    let mut closure = RuntimeClosureSources::default();
    for name in ["empty.bin", "large.bin"] {
        closure.files.insert(
            PathBuf::from(name),
            RuntimeClosureSource::File(root.join(name)),
        );
    }
    assert_eq!(closure.digest().unwrap(), snapshot_digest);

    let destination = temp.path().join("copied.bin");
    copy_snapshot_regular_file(
        &source,
        &destination,
        &mut HashMap::new(),
        &mut SnapshotBudget::default(),
        "test payload",
    )
    .unwrap();
    assert_eq!(std::fs::read(destination).unwrap(), payload);
}

#[test]
fn incompatible_workers_cannot_activate_after_validation_refresh() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let id = "acme.incompatible-worker";
    let plugin_dir = temp.path().join("plugin");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest_path = write_dynamic_manifest(&plugin_dir, id);
    let server = GatewayOverrides::default();
    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
    )
    .unwrap();
    enable(PluginsEnableRequest { id: id.into() }, &server).unwrap();
    let mut resolved = resolve_plugins_config(None).unwrap();
    allow_unsigned_test_plugins(&mut resolved);
    resolved.dynamic_plugin_policy.defaults.startup =
        Some(nemo_relay_plugin_host::dynamic::DynamicPluginStartupClass::Required);
    assert_eq!(
        active_dynamic_plugin_components(None, &resolved)
            .unwrap()
            .len(),
        1
    );
    for stale_manifest in [false, true] {
        let mut scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
        let entry = find_record_by_id(&scopes, id).unwrap().unwrap();
        let scope = &mut scopes[entry.scope_index];
        let mut records = scope.registry.cloned_records(true);
        let record = records
            .iter_mut()
            .find(|record| record.metadata.id == id)
            .unwrap();
        // Invalid workers must be excluded before even snapshotting the manifest directory.
        record.source.manifest_ref = Some(
            temp.path()
                .join("missing/relay-plugin.toml")
                .display()
                .to_string(),
        );
        if !stale_manifest {
            let nemo_relay_plugin_host::dynamic::DynamicPluginCompatibility::Worker(compatibility) =
                &mut record.compatibility
            else {
                unreachable!()
            };
            compatibility.worker_protocol = "grpc-v1".into();
        }
        scope.registry =
            nemo_relay_plugin_host::dynamic::DynamicPluginRegistry::from_records(records).unwrap();
        let (mut manifest, manifest_ref) =
            load_manifest_for_action("test", &manifest_path).unwrap();
        if stale_manifest {
            manifest.compat.worker_protocol = Some("grpc-v1".into());
        }
        let policy =
            evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest);
        let trust = evaluate_dynamic_plugin_trust(&manifest, &manifest_ref, &policy);
        update_registry_validation_status(scope, id, &manifest, &policy, &trust).unwrap();
        let record = scope.registry.get(id).unwrap();
        assert!(record.spec.enabled);
        assert_eq!(
            record.status.validation.compatibility,
            DynamicPluginCheckState::Invalid
        );
        for snapshots in [false, true] {
            assert!(
                active_dynamic_plugin_components_from_scopes(&scopes, &resolved, snapshots)
                    .unwrap()
                    .is_empty()
            );
        }
        let entry = find_record_by_id(&scopes, id).unwrap().unwrap();
        let failure = required_startup_failure(&entry, &resolved.dynamic_plugins).unwrap();
        assert!(failure.contains("rebuild and reinstall"), "{failure}");
    }
}

/// Refreshing registry validation must retain an unsupported native API failure.
#[test]
fn native_api_rejections_survive_registry_validation_refresh() {
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic_unsigned(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let id = "acme.unsupported-native";
    let plugin_dir = temp.path().join("plugin");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest_path = write_native_dynamic_manifest(&plugin_dir, id);
    let server = GatewayOverrides::default();
    add(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
    )
    .unwrap();
    let resolved = resolve_plugins_config(None).unwrap();
    let mut scopes = load_and_hydrate_scopes(None, &resolved).unwrap();
    let entry = find_record_by_id(&scopes, id).unwrap().unwrap();
    let scope = &mut scopes[entry.scope_index];
    for api in ["1", "v1.2", "v2.0"] {
        let (mut manifest, manifest_ref) =
            load_manifest_for_action("test", &manifest_path).unwrap();
        manifest.compat.native_api = Some(api.into());
        let policy =
            evaluate_dynamic_plugin_host_policy(&resolved.dynamic_plugin_policy, &manifest);
        let trust = evaluate_dynamic_plugin_trust(&manifest, &manifest_ref, &policy);
        update_registry_validation_status(scope, id, &manifest, &policy, &trust).unwrap();
        let record = scope.registry.get(id).unwrap();
        assert_eq!(
            record.status.validation.compatibility,
            DynamicPluginCheckState::Invalid
        );
        assert_eq!(
            record.status.last_error.as_ref().unwrap().code,
            "native_api_unsupported"
        );
    }
}

#[cfg(windows)]
#[tokio::test]
async fn python_snapshot_preflight_rejects_long_paths_without_creating_snapshots() {
    if windows_long_paths_enabled() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::hermetic(&temp);
    let _cwd = CurrentDirGuard::enter(temp.path());
    let plugin_dir = temp.path().join("plugin");
    std::fs::create_dir(&plugin_dir).unwrap();
    write_python_dynamic_manifest(&plugin_dir, "acme.python-preflight");
    let config_dir = temp.path().join("xdg/nemo-relay");
    std::fs::create_dir_all(&config_dir).unwrap();
    std::fs::write(
        config_dir.join("plugins.toml"),
        "[plugins.policy.defaults]\nstartup = \"optional\"\nattestation = \"integrity_only\"\n",
    )
    .unwrap();
    let server = GatewayOverrides::default();
    let runner = FakePythonEnvironmentRunner::default();
    add_with_environment_runner(
        PluginsAddRequest {
            scope: ConfigurationScope::User,
            path: plugin_dir,
        },
        &server,
        &runner,
    )
    .unwrap();
    let calls = runner.calls().len();
    let long_parent = temp.path().join("s".repeat(235));
    unsafe {
        std::env::set_var(ACTIVATION_SNAPSHOT_DIR_ENV, &long_parent);
    }
    let disabled = resolve_plugins_config(None).unwrap();
    assert!(
        preflight::activation_path_failures(None, &disabled)
            .unwrap()
            .is_empty()
    );
    enable(
        PluginsEnableRequest {
            id: "acme.python-preflight".into(),
        },
        &server,
    )
    .unwrap();
    let request = || PluginsValidateRequest {
        target: "acme.python-preflight".into(),
        json: false,
    };
    let error = validate(request(), &server).unwrap_err().to_string();
    assert!(
        error.contains("Python worker activation snapshot path too long"),
        "{error}"
    );
    assert!(error.contains(ACTIVATION_SNAPSHOT_DIR_ENV), "{error}");
    let report =
        crate::doctor::collect_report(None, crate::doctor::DoctorProbeMode::Offline, &server)
            .await
            .unwrap();
    let json = serde_json::to_value(&report).unwrap();
    assert!(
        json["configuration"]["plugin_activation_checks"][0]["details"]
            .as_str()
            .unwrap()
            .contains("snapshot path too long")
    );
    assert!(!long_parent.exists());

    let short_parent = temp.path().join("s");
    unsafe {
        std::env::set_var(ACTIVATION_SNAPSHOT_DIR_ENV, &short_parent);
    }
    let resolved = resolve_plugins_config(None).unwrap();
    assert!(
        preflight::activation_path_failures(None, &resolved)
            .unwrap()
            .is_empty()
    );
    assert_eq!(validate(request(), &server).unwrap(), ExitCode::SUCCESS);
    assert!(!short_parent.exists());
    assert_eq!(runner.calls().len(), calls);
}

#[cfg(windows)]
#[test]
fn python_snapshot_preflight_matches_activation_at_the_path_limit() {
    use std::os::windows::ffi::OsStrExt;

    if windows_long_paths_enabled() {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugin");
    std::fs::create_dir(&plugin_dir).unwrap();
    let plugin_id = "acme.python-preflight-layout";
    // Activation normalizes the manifest ID before selecting the managed environment.
    let manifest_path = write_python_dynamic_manifest(&plugin_dir, &format!(" {plugin_id} "));
    let (manifest, _) = DynamicPluginManifest::load_from_path(&manifest_path).unwrap();
    let managed = temp.path().join(MANAGED_ENVIRONMENTS_DIR);
    let source = managed.join(environment::managed_environment_name(plugin_id));
    std::fs::create_dir_all(&source).unwrap();
    let mismatched = managed.join(environment::managed_environment_name("other.plugin"));
    let error = preflight::validate_python_snapshot_paths(&manifest, mismatched.to_str())
        .unwrap_err()
        .to_string();
    assert!(error.contains("not the lifecycle-managed path"), "{error}");

    for limit in [259, 260] {
        // The configured parent does not exist. Preflight must normalize its
        // existing ancestor without creating the parent or a snapshot.
        let parent = temp.path().join(format!("snapshots-{limit}"));
        let _env = EnvScope::set(&[(ACTIVATION_SNAPSHOT_DIR_ENV, Some(parent.as_os_str()))]);
        let projected_root = preflight::projected_snapshot_root(&parent).unwrap();
        let projected =
            snapshot_python_environment_path(&projected_root, &source, plugin_id).unwrap();
        assert_eq!(projected_root.file_name().unwrap().len(), 26);
        assert_eq!(projected, projected_root.join("e"));
        let prefix_length = projected.join("x").as_os_str().encode_wide().count() - 4;
        let filename = "x".repeat(limit - prefix_length + 1);
        let source_file = source.join(&filename);
        std::fs::write(&source_file, b"fixture").unwrap();
        let preflight =
            preflight::validate_python_snapshot_paths(&manifest, Some(source.to_str().unwrap()));
        assert!(!parent.exists());

        let root = activation_snapshot_root().unwrap();
        let root = std::fs::canonicalize(root.parent().unwrap())
            .unwrap()
            .join(root.file_name().unwrap());
        let destination = snapshot_python_environment_path(&root, &source, plugin_id).unwrap();
        let activation = copy_snapshot_directory(
            &source,
            &destination,
            &mut HashMap::new(),
            &mut SnapshotBudget::default(),
            true,
            &mut Vec::new(),
        );
        if limit == 259 {
            preflight.unwrap();
            activation.unwrap();
            assert_eq!(
                std::fs::read(destination.join(&filename)).unwrap(),
                b"fixture"
            );
        } else {
            for error in [
                preflight.unwrap_err(),
                CliError::from(activation.unwrap_err()),
            ] {
                assert!(
                    error.to_string().contains("260 UTF-16 code units"),
                    "{error}"
                );
            }
        }
        std::fs::remove_file(source_file).unwrap();
        std::fs::remove_dir_all(parent).unwrap();
    }
}

#[cfg(windows)]
#[test]
fn python_snapshot_preflight_skips_cache_and_checks_empty_directories() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("source");
    std::fs::create_dir_all(source.join("__pycache__")).unwrap();
    std::fs::write(source.join("__pycache__").join("x".repeat(200)), b"cache").unwrap();
    std::fs::write(source.join(format!("{}.pyc", "x".repeat(200))), b"cache").unwrap();
    let destination = PathBuf::from(format!("C:\\{}", "s".repeat(240)));
    preflight::validate_python_environment_paths(
        &source,
        &destination,
        &mut SnapshotBudget::default(),
        &mut Vec::new(),
    )
    .unwrap();
    std::fs::create_dir(source.join("empty-directory-is-too-long")).unwrap();
    assert!(
        preflight::validate_python_environment_paths(
            &source,
            &destination,
            &mut SnapshotBudget::default(),
            &mut Vec::new()
        )
        .unwrap_err()
        .to_string()
        .contains("snapshot path too long")
    );
}
