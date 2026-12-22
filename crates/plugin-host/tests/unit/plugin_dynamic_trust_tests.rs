// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::{Path, PathBuf};

use base64::Engine;
use ring::rand::SystemRandom;
use ring::signature::{Ed25519KeyPair, KeyPair};
use sha2::{Digest, Sha256};

use super::*;

fn manifest(
    artifact: Option<&str>,
    digest: Option<&str>,
    signature: Option<&str>,
) -> DynamicPluginManifest {
    let source = artifact
        .map(|artifact| format!("[source]\nartifact = {artifact:?}\n"))
        .unwrap_or_default();
    let integrity = if digest.is_some() || signature.is_some() {
        format!(
            "[integrity]\n{}{}",
            digest
                .map(|digest| format!("sha256 = {digest:?}\n"))
                .unwrap_or_default(),
            signature
                .map(|signature| format!("signature = {signature:?}\n"))
                .unwrap_or_default(),
        )
    } else {
        String::new()
    };
    DynamicPluginManifest::parse_toml(&format!(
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

[load]
runtime = "command"
entrypoint = {entrypoint:?}

{source}
{integrity}
"#,
        entrypoint = artifact.unwrap_or("fixture-worker"),
    ))
    .unwrap()
}

fn policy(
    satisfied: bool,
    attestation_mode: DynamicPluginAttestationMode,
    trusted_public_keys: Vec<String>,
) -> EvaluatedDynamicPluginHostPolicy {
    EvaluatedDynamicPluginHostPolicy {
        native_diagnostics_read_context: false,
        policy_satisfied: satisfied,
        startup_class: super::super::DynamicPluginStartupClass::Required,
        attestation_mode,
        artifact_sha256: None,
        unpinned_id_exception: false,
        trusted_public_keys,
        failure: (!satisfied).then_some(super::super::DynamicPluginHostPolicyFailure::Blocked),
    }
}

fn digest(bytes: &[u8]) -> String {
    format!(
        "sha256:{}",
        Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    )
}

fn signing_key() -> Ed25519KeyPair {
    let pkcs8 = Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).unwrap();
    Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).unwrap()
}

#[test]
fn trust_failures_have_stable_codes_messages_and_structured_errors() {
    let artifact = PathBuf::from("artifact.bin");
    let signature = PathBuf::from("artifact.sig");
    let failures = vec![
        DynamicPluginTrustFailure::MissingArtifact,
        DynamicPluginTrustFailure::MissingIntegrityDigest,
        DynamicPluginTrustFailure::ArtifactRead {
            path: artifact.clone(),
            error: "unreadable".into(),
        },
        DynamicPluginTrustFailure::IntegrityMismatch {
            path: artifact,
            expected: "sha256:expected".into(),
            actual: "sha256:actual".into(),
        },
        DynamicPluginTrustFailure::MissingSignature,
        DynamicPluginTrustFailure::MissingTrustedKeys,
        DynamicPluginTrustFailure::SignatureRead {
            path: signature.clone(),
            error: "unreadable".into(),
        },
        DynamicPluginTrustFailure::SignatureVerification {
            path: signature,
            parse_errors: vec!["bad key".into()],
        },
    ];

    for failure in failures {
        let evaluated = EvaluatedDynamicPluginTrust {
            integrity: DynamicPluginCheckState::Invalid,
            authenticity: DynamicPluginCheckState::Invalid,
            failure: Some(failure),
        };
        assert!(!evaluated.is_satisfied());
        assert!(matches!(
            evaluated.refusal_code(),
            Some("integrity_failed" | "attestation_failed")
        ));
        assert!(evaluated.failure().is_some());
        let error = evaluated.last_error("fixture.trust").unwrap();
        assert_eq!(error.phase, DynamicPluginFailurePhase::Validation);
        assert!(error.message.contains("fixture.trust"));
    }

    let missing_signature = DynamicPluginTrustFailure::MissingSignature.display("fixture.trust");
    assert!(missing_signature.contains("configure trusted_public_keys"));
    assert!(missing_signature.contains("approve its digest for this plugin ID"));

    let without_parse_errors = DynamicPluginTrustFailure::SignatureVerification {
        path: PathBuf::from("artifact.sig"),
        parse_errors: Vec::new(),
    };
    assert!(
        !without_parse_errors
            .display("fixture.trust")
            .contains("key parse errors")
    );
}

#[test]
fn integrity_verification_fails_closed_and_accepts_a_matching_digest() {
    let temp = tempfile::tempdir().unwrap();
    let manifest_ref = temp.path().join("relay-plugin.toml");
    let manifest_ref = manifest_ref.to_str().unwrap();
    let integrity_only = policy(
        true,
        DynamicPluginAttestationMode::IntegrityOnly,
        Vec::new(),
    );

    for (manifest, expected) in [
        (
            manifest(None, None, None),
            DynamicPluginTrustFailure::MissingArtifact,
        ),
        (
            manifest(Some("artifact.bin"), None, None),
            DynamicPluginTrustFailure::MissingIntegrityDigest,
        ),
    ] {
        let evaluated = evaluate_dynamic_plugin_trust(&manifest, manifest_ref, &integrity_only);
        assert_eq!(evaluated.failure, Some(expected));
        assert_eq!(evaluated.integrity, DynamicPluginCheckState::Invalid);
        assert_eq!(evaluated.authenticity, DynamicPluginCheckState::Unknown);
    }

    let missing = manifest(Some("missing.bin"), Some("sha256:missing"), None);
    assert!(matches!(
        evaluate_dynamic_plugin_trust(&missing, manifest_ref, &integrity_only).failure,
        Some(DynamicPluginTrustFailure::ArtifactRead { .. })
    ));

    let bytes = b"trusted plugin artifact";
    std::fs::write(temp.path().join("artifact.bin"), bytes).unwrap();
    let mismatch = manifest(Some("artifact.bin"), Some("sha256:wrong"), None);
    assert!(matches!(
        evaluate_dynamic_plugin_trust(&mismatch, manifest_ref, &integrity_only).failure,
        Some(DynamicPluginTrustFailure::IntegrityMismatch { .. })
    ));

    let valid = manifest(Some("artifact.bin"), Some(&digest(bytes)), None);
    let evaluated = evaluate_dynamic_plugin_trust(&valid, manifest_ref, &integrity_only);
    assert!(evaluated.is_satisfied());
    assert_eq!(evaluated.integrity, DynamicPluginCheckState::Valid);
    assert_eq!(evaluated.authenticity, DynamicPluginCheckState::Unknown);
}

#[test]
fn pinned_python_worker_checks_the_source_module_named_by_its_entrypoint() {
    let temp = tempfile::tempdir().unwrap();
    let bytes = b"fixture module";
    std::fs::write(temp.path().join("approved.py"), bytes).unwrap();
    std::fs::write(temp.path().join("unrelated.py"), bytes).unwrap();
    let digest = digest(bytes);
    let mut manifest = manifest(Some("approved.py"), Some(&digest), None);
    manifest.source.as_mut().unwrap().manifest_root = Some(".".into());
    let set_entrypoint = |manifest: &mut DynamicPluginManifest, module: &str| {
        let DynamicPluginManifestLoad::Worker(load) = &mut manifest.load else {
            unreachable!()
        };
        load.runtime = Some(WorkerRuntime::Python);
        load.entrypoint = Some(format!("{module}:main"));
    };
    let policy = EvaluatedDynamicPluginHostPolicy {
        artifact_sha256: Some(digest),
        ..policy(
            true,
            DynamicPluginAttestationMode::SignatureIfPresent,
            Vec::new(),
        )
    };
    let manifest_ref = temp.path().join("relay-plugin.toml");
    set_entrypoint(&mut manifest, "unrelated");
    let rejected =
        evaluate_dynamic_plugin_trust(&manifest, manifest_ref.to_str().unwrap(), &policy);
    assert!(matches!(
        rejected.failure,
        Some(DynamicPluginTrustFailure::PythonEntrypointMismatch(_))
    ));
    set_entrypoint(&mut manifest, "approved");
    let accepted =
        evaluate_dynamic_plugin_trust(&manifest, manifest_ref.to_str().unwrap(), &policy);
    assert!(accepted.is_satisfied());

    let manifest_ref = manifest_ref.to_str().unwrap();
    let mut trust = DynamicPluginLoadTrust {
        manifest,
        policy,
        worker_path: None,
    };
    let mut skipped = Vec::new();
    let error = trust
        .artifact_for_load(manifest_ref, None, &mut skipped)
        .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("CLI-verified package environment")
    );
    assert!(skipped.is_empty());

    trust.policy.startup_class = super::super::DynamicPluginStartupClass::Optional;
    assert!(
        trust
            .artifact_for_load(manifest_ref, None, &mut skipped)
            .unwrap()
            .is_none()
    );
    let [report] = skipped.as_slice() else {
        panic!("an optional worker should report one refusal");
    };
    assert!(!report.selected);
    assert_eq!(report.status.environment, DynamicPluginCheckState::Invalid);
    assert_eq!(report.failure.as_ref().unwrap().code, "environment_failed");

    trust.policy.artifact_sha256 = None;
    assert!(matches!(
        trust
            .artifact_for_load(manifest_ref, None, &mut skipped)
            .unwrap(),
        Some((_, None))
    ));
}

#[test]
fn signed_python_worker_retains_and_rechecks_only_the_verified_copy() {
    use crate::managed_environment as managed;
    use ring::hmac;
    use std::fs;

    let temp = tempfile::tempdir().unwrap();
    let root = temp.path();
    let bytes = b"def main(): pass";
    let source = digest(bytes);
    let signer = signing_key();
    let base64 = base64::engine::general_purpose::STANDARD;
    fs::write(root.join("worker.py"), bytes).unwrap();
    fs::write(root.join("worker.sig"), base64.encode(signer.sign(bytes))).unwrap();
    let mut manifest = manifest(Some("worker.py"), Some(&source), Some("worker.sig"));
    manifest.source.as_mut().unwrap().manifest_root = Some(".".into());
    let DynamicPluginManifestLoad::Worker(load) = &mut manifest.load else {
        unreachable!()
    };
    load.runtime = Some(WorkerRuntime::Python);
    load.entrypoint = Some("worker:main".into());
    let environment = root
        .join(managed::MANAGED_ENVIRONMENTS_DIR)
        .join(managed::managed_environment_name(&manifest.plugin.id));
    let python = managed::environment_python_path(&environment);
    fs::create_dir_all(python.parent().unwrap()).unwrap();
    fs::write(python, b"interpreter").unwrap();
    fs::write(environment.join("worker.py"), bytes).unwrap();
    let key = [42; 32];
    fs::write(environment.join(".nemo-relay-environment.key"), key).unwrap();
    let installed = managed::digest(&environment).unwrap();
    let tag = hmac::sign(
        &hmac::Key::new(hmac::HMAC_SHA256, &key),
        &managed::python_environment_attestation_message(&source, &installed),
    );
    let tag: String = tag
        .as_ref()
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let marker = managed::EnvironmentAttestation {
        version: 1,
        source_artifact_sha256: source,
        environment_sha256: installed,
        authentication: format!("hmac-sha256:{tag}"),
    };
    fs::write(
        environment.join(managed::ENVIRONMENT_ATTESTATION_FILE),
        serde_json::to_vec(&marker).unwrap(),
    )
    .unwrap();
    let trust = DynamicPluginLoadTrust {
        worker_path: None,
        manifest,
        policy: policy(
            true,
            DynamicPluginAttestationMode::SignatureRequired,
            vec![format!("ed25519:{}", base64.encode(signer.public_key()))],
        ),
    };
    let manifest_ref = root.join("relay-plugin.toml");
    let Some((_, Some(ApprovedArtifact::Python(snapshot)))) = trust
        .artifact_for_load(
            manifest_ref.to_str().unwrap(),
            environment.to_str(),
            &mut Vec::new(),
        )
        .unwrap()
    else {
        panic!("expected a verified Python snapshot")
    };
    fs::remove_dir_all(&environment).unwrap();
    assert_eq!(
        fs::read(snapshot.environment.join("worker.py")).unwrap(),
        bytes
    );
    snapshot.verify_current().unwrap();
    let path = snapshot.manifest_path();
    managed::snapshot::make_snapshot_removable(&snapshot.environment);
    fs::remove_file(snapshot.environment.join("worker.py")).unwrap();
    assert!(snapshot.verify_current().is_err());
    drop(snapshot);
    assert!(!path.exists());
}

#[test]
fn authenticity_modes_cover_optional_required_and_malformed_evidence() {
    let temp = tempfile::tempdir().unwrap();
    let bytes = b"signed plugin artifact";
    std::fs::write(temp.path().join("artifact.bin"), bytes).unwrap();
    let manifest_ref = temp.path().join("relay-plugin.toml");
    let manifest_ref = manifest_ref.to_str().unwrap();
    let unsigned = manifest(Some("artifact.bin"), Some(&digest(bytes)), None);

    let optional = policy(
        true,
        DynamicPluginAttestationMode::SignatureIfPresent,
        Vec::new(),
    );
    assert!(evaluate_dynamic_plugin_trust(&unsigned, manifest_ref, &optional).is_satisfied());

    let required = policy(
        true,
        DynamicPluginAttestationMode::SignatureRequired,
        Vec::new(),
    );
    assert_eq!(
        evaluate_dynamic_plugin_trust(&unsigned, manifest_ref, &required).failure,
        Some(DynamicPluginTrustFailure::MissingSignature)
    );

    let signed = manifest(
        Some("artifact.bin"),
        Some(&digest(bytes)),
        Some("artifact.sig"),
    );
    assert_eq!(
        evaluate_dynamic_plugin_trust(&signed, manifest_ref, &required).failure,
        Some(DynamicPluginTrustFailure::MissingTrustedKeys)
    );

    let key = signing_key();
    let trusted_key = format!(
        "ed25519:{}",
        base64::engine::general_purpose::STANDARD.encode(key.public_key().as_ref())
    );
    let with_key = policy(
        true,
        DynamicPluginAttestationMode::SignatureRequired,
        vec![trusted_key],
    );
    assert!(matches!(
        evaluate_dynamic_plugin_trust(&signed, manifest_ref, &with_key).failure,
        Some(DynamicPluginTrustFailure::SignatureRead { .. })
    ));

    std::fs::write(temp.path().join("artifact.sig"), "not-base64!").unwrap();
    match evaluate_dynamic_plugin_trust(&signed, manifest_ref, &with_key).failure {
        Some(DynamicPluginTrustFailure::SignatureRead { error, .. }) => {
            assert!(error.contains("invalid base64 signature"), "{error}");
        }
        other => panic!("expected malformed base64 signature failure, got {other:?}"),
    }
}

#[test]
/// Verifies target bytes through linked artifacts and signatures and rejects invalid signing keys.
fn valid_signature_is_accepted_and_wrong_or_malformed_keys_are_rejected() {
    let temp = tempfile::tempdir().unwrap();
    let bytes = b"signed plugin artifact";
    std::fs::write(temp.path().join("artifact.bin"), bytes).unwrap();
    let key = signing_key();
    let signature = key.sign(bytes);
    std::fs::write(
        temp.path().join("artifact.sig"),
        format!(
            "ed25519:{}\n",
            base64::engine::general_purpose::STANDARD.encode(signature.as_ref())
        ),
    )
    .unwrap();
    #[cfg(unix)]
    for name in ["artifact.bin", "artifact.sig"] {
        let path = temp.path().join(name);
        let target = temp.path().join(format!("{name}.target"));
        std::fs::rename(&path, &target).unwrap();
        std::os::unix::fs::symlink(&target, &path).unwrap();
    }
    let manifest = manifest(
        Some("artifact.bin"),
        Some(&digest(bytes)),
        Some("artifact.sig"),
    );
    let manifest_ref = temp.path().join("relay-plugin.toml");
    let manifest_ref = manifest_ref.to_str().unwrap();
    let trusted_key = format!(
        "ed25519:{}",
        base64::engine::general_purpose::STANDARD.encode(key.public_key().as_ref())
    );
    let accepted = policy(
        true,
        DynamicPluginAttestationMode::SignatureRequired,
        vec!["unsupported:key".into(), trusted_key],
    );
    let evaluated = evaluate_dynamic_plugin_trust(&manifest, manifest_ref, &accepted);
    assert!(evaluated.is_satisfied());
    assert_eq!(evaluated.authenticity, DynamicPluginCheckState::Valid);

    let wrong_key = signing_key();
    let rejected = policy(
        true,
        DynamicPluginAttestationMode::SignatureRequired,
        vec![
            "missing-prefix".into(),
            "ed25519:not-base64".into(),
            format!(
                "ed25519:{}",
                base64::engine::general_purpose::STANDARD.encode(wrong_key.public_key().as_ref())
            ),
        ],
    );
    assert!(matches!(
        evaluate_dynamic_plugin_trust(&manifest, manifest_ref, &rejected).failure,
        Some(DynamicPluginTrustFailure::SignatureVerification { parse_errors, .. })
            if parse_errors.len() == 2
    ));
}

#[test]
fn blocked_policy_short_circuits_io_and_path_resolution_preserves_anchors() {
    let manifest = manifest(Some("missing.bin"), Some("sha256:missing"), None);
    let blocked = policy(
        false,
        DynamicPluginAttestationMode::SignatureRequired,
        Vec::new(),
    );
    let evaluated = evaluate_dynamic_plugin_trust(&manifest, "relay-plugin.toml", &blocked);
    assert!(evaluated.is_satisfied());
    assert_eq!(evaluated.integrity, DynamicPluginCheckState::Unknown);
    assert_eq!(evaluated.authenticity, DynamicPluginCheckState::Unknown);

    assert_eq!(
        resolve_dynamic_plugin_artifact_path("plugins/relay-plugin.toml", "artifact.bin"),
        Path::new("plugins").join("artifact.bin")
    );
    let absolute = std::env::temp_dir().join("absolute-artifact.bin");
    assert_eq!(
        resolve_dynamic_plugin_artifact_path(
            "plugins/relay-plugin.toml",
            absolute.to_str().unwrap()
        ),
        absolute
    );
}

#[test]
fn load_trust_retains_verified_metadata_and_rechecks_artifact_and_signature() {
    let temp = tempfile::tempdir().unwrap();
    let bytes = b"signed plugin artifact";
    let artifact = temp.path().join("artifact.bin");
    let signature = temp.path().join("artifact.sig");
    std::fs::write(&artifact, bytes).unwrap();
    let key = signing_key();
    std::fs::write(
        &signature,
        base64::engine::general_purpose::STANDARD.encode(key.sign(bytes).as_ref()),
    )
    .unwrap();
    let original = manifest(
        Some("artifact.bin"),
        Some(&digest(bytes)),
        Some("artifact.sig"),
    );
    let manifest_path = temp.path().join("relay-plugin.toml");
    let manifest_ref = manifest_path.to_str().unwrap();
    std::fs::write(&manifest_path, toml::to_string(&original).unwrap()).unwrap();
    let context = DynamicPluginLoadTrust {
        worker_path: None,
        manifest: original.clone(),
        policy: policy(
            true,
            DynamicPluginAttestationMode::SignatureRequired,
            vec![format!(
                "ed25519:{}",
                base64::engine::general_purpose::STANDARD.encode(key.public_key().as_ref())
            )],
        ),
    };
    assert_eq!(
        context
            .manifest_for_load(manifest_ref, &mut Vec::new())
            .unwrap(),
        Some(original.clone())
    );

    // Replacing the manifest cannot strip the original trust or load contract.
    let replacement = manifest(Some("artifact.bin"), None, None);
    std::fs::write(&manifest_path, toml::to_string(&replacement).unwrap()).unwrap();
    assert_eq!(
        context
            .manifest_for_load(manifest_ref, &mut Vec::new())
            .unwrap(),
        Some(original.clone())
    );

    std::fs::write(&artifact, b"replacement artifact").unwrap();
    let replacement = manifest(
        Some("artifact.bin"),
        Some(&digest(b"replacement artifact")),
        None,
    );
    std::fs::write(&manifest_path, toml::to_string(&replacement).unwrap()).unwrap();
    assert!(
        context
            .manifest_for_load(manifest_ref, &mut Vec::new())
            .unwrap_err()
            .to_string()
            .contains("failed integrity verification")
    );

    std::fs::write(&artifact, bytes).unwrap();
    std::fs::write(
        &signature,
        base64::engine::general_purpose::STANDARD.encode([0u8; 64]),
    )
    .unwrap();
    assert!(
        context
            .manifest_for_load(manifest_ref, &mut Vec::new())
            .unwrap_err()
            .to_string()
            .contains("failed signature verification")
    );
    std::fs::remove_file(&signature).unwrap();
    assert!(
        context
            .manifest_for_load(manifest_ref, &mut Vec::new())
            .is_err()
    );
}
