// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

fn manifest() -> DynamicPluginManifest {
    DynamicPluginManifest::parse_toml(
        r#"
manifest_version = 1
[plugin]
id = "fixture.policy"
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
entrypoint = "fixture"
"#,
    )
    .unwrap()
}

#[test]
fn matching_rules_and_id_overrides_apply_in_order() {
    let mut policy = DynamicPluginHostPolicy::default();
    policy.rules.push(DynamicPluginHostPolicyRule {
        match_kind: Some(DynamicPluginKind::Worker),
        match_plugin_id: None,
        effect: DynamicPluginHostPolicyEffect {
            allowed: Some(false),
            ..Default::default()
        },
    });
    let denied = evaluate_dynamic_plugin_host_policy(&policy, &manifest());
    assert!(
        !denied.policy_satisfied,
        "kind rule must deny before override"
    );

    policy.overrides.insert(
        "fixture.policy".into(),
        DynamicPluginHostPolicyEffect {
            allowed: Some(true),
            startup: Some(DynamicPluginStartupClass::Required),
            ..Default::default()
        },
    );

    let evaluated = evaluate_dynamic_plugin_host_policy(&policy, &manifest());
    assert!(evaluated.policy_satisfied);
    assert_eq!(evaluated.startup_class, DynamicPluginStartupClass::Required);
}

#[test]
fn worker_path_follows_policy_precedence_and_does_not_apply_to_native_plugins() {
    let root = if cfg!(windows) { "C:/relay" } else { "/relay" };
    let fallback = format!("{root}/default");
    let extra = format!("{root}/extra");
    let worker = format!("{root}/worker with spaces");
    let overridden = format!("{root}/override");
    let lower: FileDynamicPluginHostPolicy = toml::from_str(&format!(
        "[defaults]\nworker_path = [{fallback:?}, {extra:?}]\n"
    ))
    .unwrap();
    let upper: FileDynamicPluginHostPolicy = toml::from_str(&format!(
        "[[rules]]\nmatch_plugin_id = 'fixture.policy'\nworker_path = [{worker:?}]\n\
         [overrides.'fixture.policy']\nworker_path = [{overridden:?}]\n"
    ))
    .unwrap();
    let (_, mut policy) = lower.into_policies();
    policy.merge_from(upper.into_policies().1);

    let mut plugin = manifest();
    assert_eq!(policy.for_manifest(&plugin), Some([overridden].as_slice()));
    policy.overrides.clear();
    assert_eq!(policy.for_manifest(&plugin), Some([worker].as_slice()));
    plugin.plugin.id = "fixture.sibling".into();
    assert_eq!(
        policy.for_manifest(&plugin),
        Some([fallback, extra].as_slice())
    );
    plugin.plugin.kind = DynamicPluginKind::RustDynamic;
    assert_eq!(policy.for_manifest(&plugin), None);
}

#[test]
fn worker_path_ignores_a_shadowed_override_in_the_same_file() {
    let root = if cfg!(windows) { "C:/relay" } else { "/relay" };
    let fallback = format!("{root}/default");
    let shadowed = format!("{root}/shadowed");
    let file: FileDynamicPluginHostPolicy = toml::from_str(&format!(
        r#"
[defaults]
allowed = false
worker_path = [{fallback:?}]
[overrides." fixture.policy"]
worker_path = [{shadowed:?}]
[overrides."fixture.policy"]
allowed = true
"#
    ))
    .unwrap();
    let (trust, worker_paths) = file.into_policies();
    let manifest = manifest();

    assert!(evaluate_dynamic_plugin_host_policy(&trust, &manifest).policy_satisfied);
    assert_eq!(
        worker_paths.for_manifest(&manifest),
        Some([fallback].as_slice())
    );
}

#[test]
fn worker_path_rejects_invalid_search_lists_during_config_parsing() {
    let invalid_entries: &[&str] = if cfg!(windows) {
        &[
            r#"["C:/one\"two"]"#,
            r#"["C:/one;two"]"#,
            r#"["C:/a\u0000b"]"#,
        ]
    } else {
        &[r#"["/one:/two"]"#, r#"["/a\u0000b"]"#]
    };
    for raw in ["[]", "['']", "['relative']"]
        .into_iter()
        .chain(invalid_entries.iter().copied())
    {
        let error = toml::from_str::<FileDynamicPluginHostPolicy>(&format!(
            "[defaults]\nworker_path = {raw}\n"
        ))
        .unwrap_err();
        assert!(error.message().contains("worker_path"), "{error}");
    }
}

#[test]
fn native_diagnostic_read_grant_uses_policy_layers_and_never_grants_worker_reads() {
    let lower: FileDynamicPluginHostPolicy = toml::from_str(
        r#"
[defaults]
native_diagnostics_read_context = true
"#,
    )
    .unwrap();
    let upper: FileDynamicPluginHostPolicy = toml::from_str(
        r#"
[[rules]]
match_kind = "rust_dynamic"
native_diagnostics_read_context = false
[overrides."fixture.policy"]
native_diagnostics_read_context = true
"#,
    )
    .unwrap();
    let mut policy: DynamicPluginHostPolicy = lower.into();
    policy.merge_from(upper.into());
    let mut native = manifest();
    native.plugin.kind = DynamicPluginKind::RustDynamic;
    assert!(evaluate_dynamic_plugin_host_policy(&policy, &native).native_diagnostics_read_context);
    assert!(
        !evaluate_dynamic_plugin_host_policy(&policy, &manifest()).native_diagnostics_read_context
    );
    policy.overrides.clear();
    assert!(!evaluate_dynamic_plugin_host_policy(&policy, &native).native_diagnostics_read_context);
    assert!(
        !evaluate_dynamic_plugin_host_policy(&DynamicPluginHostPolicy::default(), &native)
            .native_diagnostics_read_context
    );
}

#[test]
fn native_diagnostic_read_grant_preserves_explicit_denials_across_file_layers() {
    let mut native = manifest();
    native.plugin.kind = DynamicPluginKind::RustDynamic;
    for table in ["[defaults]", "[[rules]]", "[overrides.\"fixture.policy\"]"] {
        let lower: FileDynamicPluginHostPolicy = toml::from_str(&format!(
            "{table}\nnative_diagnostics_read_context = true\n"
        ))
        .unwrap();
        let upper: FileDynamicPluginHostPolicy = toml::from_str(&format!(
            "{table}\nnative_diagnostics_read_context = false\n"
        ))
        .unwrap();
        let mut policy: DynamicPluginHostPolicy = lower.into();
        assert!(
            evaluate_dynamic_plugin_host_policy(&policy, &native).native_diagnostics_read_context
        );
        policy.merge_from(upper.into());
        assert!(
            !evaluate_dynamic_plugin_host_policy(&policy, &native).native_diagnostics_read_context,
            "explicit denial must survive merging {table}"
        );
    }
}

#[test]
fn higher_attestation_policy_does_not_inherit_a_lower_artifact_pin() {
    let digest = format!("sha256:{}", "f".repeat(64));
    let lower: FileDynamicPluginHostPolicy = toml::from_str(&format!(
        "[overrides.\"fixture.policy\"]\nattestation = \"integrity_only\"\nartifact_sha256 = {digest:?}\n"
    ))
    .unwrap();
    let mut policy: DynamicPluginHostPolicy = lower.into();
    let evaluated = evaluate_dynamic_plugin_host_policy(&policy, &manifest());
    assert_eq!(evaluated.artifact_sha256.as_deref(), Some(digest.as_str()));
    assert_eq!(
        evaluated.attestation_mode,
        DynamicPluginAttestationMode::IntegrityOnly
    );

    let upper: FileDynamicPluginHostPolicy =
        toml::from_str("[overrides.\"fixture.policy\"]\nattestation = \"signature_if_present\"\n")
            .unwrap();
    policy.merge_from(upper.into());
    let evaluated = evaluate_dynamic_plugin_host_policy(&policy, &manifest());
    assert_eq!(evaluated.artifact_sha256, None);
    assert!(evaluated.unpinned_id_exception);
    assert_eq!(
        evaluated.attestation_mode,
        DynamicPluginAttestationMode::SignatureRequired
    );
}

#[test]
fn artifact_sha256_requires_a_sha256_digest_and_normalizes_hex() {
    let valid = "A5".repeat(32);
    for invalid in [
        valid.clone(),
        format!("sha256:{}", "a".repeat(63)),
        format!("sha256:{}", "g".repeat(64)),
    ] {
        let input = format!("[overrides.'fixture.policy']\nartifact_sha256 = {invalid:?}\n");
        assert!(toml::from_str::<FileDynamicPluginHostPolicy>(&input).is_err());
    }
    let input = format!("[overrides.'fixture.policy']\nartifact_sha256 = ' sha256:{valid} '\n");
    let policy: DynamicPluginHostPolicy = toml::from_str::<FileDynamicPluginHostPolicy>(&input)
        .unwrap()
        .into();
    assert_eq!(
        policy.overrides["fixture.policy"].artifact_sha256,
        Some(format!("sha256:{}", valid.to_lowercase()))
    );
}

#[test]
fn native_diagnostic_read_grant_requires_a_boolean_in_every_file_representation() {
    for table in ["[defaults]", "[[rules]]", "[overrides.\"fixture.policy\"]"] {
        for value in ["\"true\"", "1", "[]", "{}"] {
            let input = format!("{table}\nnative_diagnostics_read_context = {value}\n");
            assert!(toml::from_str::<FileDynamicPluginHostPolicy>(&input).is_err());
        }
        let misspelled = format!("{table}\nnative_diagnostic_read_context = true\n");
        assert!(toml::from_str::<FileDynamicPluginHostPolicy>(&misspelled).is_err());
    }
}

#[test]
fn nvidia_signing_key_is_a_default_for_official_native_plugins() {
    let mut policy = DynamicPluginHostPolicy::default();
    policy.apply_secure_defaults();
    let mut plugin = manifest();
    plugin.plugin.kind = DynamicPluginKind::RustDynamic;

    for id in [
        "nvidia.response_cache",
        "nvidia.switchyard",
        "nvidia.nemo_guardrails",
    ] {
        plugin.plugin.id = id.into();
        let evaluated = evaluate_dynamic_plugin_host_policy(&policy, &plugin);
        assert_eq!(
            evaluated.attestation_mode,
            DynamicPluginAttestationMode::SignatureRequired
        );
        assert_eq!(evaluated.trusted_public_keys, [NVIDIA_RELEASE_SIGNING_KEY]);
    }

    for id in ["fixture.policy", "nvidia.switchyard.other"] {
        plugin.plugin.id = id.into();
        assert!(
            evaluate_dynamic_plugin_host_policy(&policy, &plugin)
                .trusted_public_keys
                .is_empty()
        );
    }

    plugin.plugin.id = "nvidia.switchyard".into();
    plugin.plugin.kind = DynamicPluginKind::Worker;
    assert!(
        evaluate_dynamic_plugin_host_policy(&policy, &plugin)
            .trusted_public_keys
            .is_empty()
    );
}

#[test]
fn configured_key_lists_replace_the_nvidia_signing_key() {
    let mut plugin = manifest();
    plugin.plugin.kind = DynamicPluginKind::RustDynamic;
    plugin.plugin.id = "nvidia.response_cache".into();
    let operator_key = "ed25519:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA=";

    for table in [
        "[defaults]",
        "[[rules]]\nmatch_plugin_id = \"nvidia.response_cache\"",
        "[overrides.\"nvidia.response_cache\"]",
    ] {
        let configured: FileDynamicPluginHostPolicy = toml::from_str(&format!(
            "{table}\ntrusted_public_keys = [\"{operator_key}\"]\n"
        ))
        .unwrap();
        let mut policy: DynamicPluginHostPolicy = configured.into();
        policy.apply_secure_defaults();
        assert_eq!(
            evaluate_dynamic_plugin_host_policy(&policy, &plugin).trusted_public_keys,
            [operator_key],
        );

        let empty: FileDynamicPluginHostPolicy =
            toml::from_str(&format!("{table}\ntrusted_public_keys = []\n")).unwrap();
        policy.merge_from(empty.into());
        assert!(
            evaluate_dynamic_plugin_host_policy(&policy, &plugin)
                .trusted_public_keys
                .is_empty()
        );
    }
}
