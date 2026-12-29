// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Artifact integrity and signature attestation for dynamic plugins.

use std::path::{Path, PathBuf};

use base64::Engine;
use ring::signature::{ED25519, UnparsedPublicKey};
use sha2::{Digest, Sha256};

use super::{
    DynamicPluginAttestationMode, DynamicPluginCheckState, DynamicPluginFailure,
    DynamicPluginFailurePhase, DynamicPluginManifest, DynamicPluginManifestLoad,
    EvaluatedDynamicPluginHostPolicy, WorkerRuntime, read_bounded_regular_file,
};

/// A failed artifact trust check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DynamicPluginTrustFailure {
    /// The manifest omitted `source.artifact`.
    MissingArtifact,
    /// The manifest omitted `integrity.sha256`.
    MissingIntegrityDigest,
    /// The artifact could not be safely read.
    ArtifactRead {
        /// Artifact path.
        path: PathBuf,
        /// Read failure detail.
        error: String,
    },
    /// The artifact digest differs from the manifest value.
    IntegrityMismatch {
        /// Artifact path.
        path: PathBuf,
        /// Manifest digest.
        expected: String,
        /// Observed digest.
        actual: String,
    },
    /// The artifact does not match the digest approved by the host.
    ArtifactApprovalMismatch {
        /// Host-approved digest.
        expected: String,
        /// Observed digest.
        actual: String,
    },
    /// The worker would launch a different file from the approved artifact.
    PinnedEntrypointMismatch,
    /// The Python entry point cannot be tied to the approved artifact.
    PythonEntrypointMismatch(String),
    /// An ID-specific exception has neither an artifact pin nor a signature.
    MissingArtifactApproval,
    /// The effective policy requires a signature but none was declared.
    MissingSignature,
    /// Signature verification was requested without trusted keys.
    MissingTrustedKeys,
    /// The signature cannot be safely read or decoded.
    SignatureRead {
        /// Signature path.
        path: PathBuf,
        /// Read or decode failure detail.
        error: String,
    },
    /// No trusted key verified the signature.
    SignatureVerification {
        /// Signature path.
        path: PathBuf,
        /// Malformed configured key diagnostics.
        parse_errors: Vec<String>,
    },
}

impl DynamicPluginTrustFailure {
    /// Stable refusal code used in structured reports.
    pub fn refusal_code(&self) -> &'static str {
        match self {
            Self::MissingArtifact
            | Self::MissingIntegrityDigest
            | Self::ArtifactRead { .. }
            | Self::IntegrityMismatch { .. } => "integrity_failed",
            Self::ArtifactApprovalMismatch { .. }
            | Self::PinnedEntrypointMismatch
            | Self::PythonEntrypointMismatch(_)
            | Self::MissingArtifactApproval
            | Self::MissingSignature
            | Self::MissingTrustedKeys
            | Self::SignatureRead { .. }
            | Self::SignatureVerification { .. } => "attestation_failed",
        }
    }

    /// Human-readable failure description.
    pub fn display(&self, plugin_id: &str) -> String {
        match self {
            Self::MissingArtifact => format!(
                "dynamic plugin '{plugin_id}' is missing source.artifact required for integrity verification"
            ),
            Self::MissingIntegrityDigest => format!(
                "dynamic plugin '{plugin_id}' is missing integrity.sha256 required for host trust verification"
            ),
            Self::ArtifactRead { path, error } => format!(
                "dynamic plugin '{plugin_id}' artifact {} could not be read for trust verification: {error}",
                path.display()
            ),
            Self::IntegrityMismatch {
                path,
                expected,
                actual,
            } => format!(
                "dynamic plugin '{plugin_id}' failed integrity verification for {}: expected {expected}, got {actual}",
                path.display()
            ),
            Self::ArtifactApprovalMismatch { expected, actual } => format!(
                "dynamic plugin '{plugin_id}' does not match artifact_sha256 in host policy: expected {expected}, got {actual}"
            ),
            Self::PinnedEntrypointMismatch => format!(
                "dynamic plugin '{plugin_id}' must use the approved source.artifact as load.entrypoint"
            ),
            Self::PythonEntrypointMismatch(reason) => {
                format!("dynamic plugin '{plugin_id}': {reason}")
            }
            Self::MissingArtifactApproval => format!(
                "dynamic plugin '{plugin_id}' requires a verified signature or an approved artifact_sha256 in its ID-specific host policy"
            ),
            Self::MissingSignature => format!(
                "dynamic plugin '{plugin_id}' requires integrity.signature under host policy; \
                 sign the artifact and configure trusted_public_keys, or approve its digest for this plugin ID"
            ),
            Self::MissingTrustedKeys => format!(
                "dynamic plugin '{plugin_id}' requires signature verification, but no trusted_public_keys are configured in host policy"
            ),
            Self::SignatureRead { path, error } => format!(
                "dynamic plugin '{plugin_id}' signature {} could not be read: {error}",
                path.display()
            ),
            Self::SignatureVerification { path, parse_errors } => {
                let suffix = if parse_errors.is_empty() {
                    String::new()
                } else {
                    format!("; key parse errors: {}", parse_errors.join("; "))
                };
                format!(
                    "dynamic plugin '{plugin_id}' failed signature verification for {} against configured host policy keys{suffix}",
                    path.display()
                )
            }
        }
    }
}

/// Result of integrity and authenticity verification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvaluatedDynamicPluginTrust {
    /// Digest verification state.
    pub integrity: DynamicPluginCheckState,
    /// Signature verification state.
    pub authenticity: DynamicPluginCheckState,
    /// Failure when required trust cannot be established.
    pub failure: Option<DynamicPluginTrustFailure>,
}

impl EvaluatedDynamicPluginTrust {
    /// Whether every required trust check succeeded.
    pub fn is_satisfied(&self) -> bool {
        self.failure.is_none()
    }

    /// Returns the trust failure, if required verification failed.
    pub fn failure(&self) -> Option<&DynamicPluginTrustFailure> {
        self.failure.as_ref()
    }

    /// Returns the stable refusal code, if any.
    pub fn refusal_code(&self) -> Option<&'static str> {
        self.failure
            .as_ref()
            .map(DynamicPluginTrustFailure::refusal_code)
    }

    /// Converts a failed trust check into the canonical failure form.
    pub fn last_error(&self, plugin_id: &str) -> Option<DynamicPluginFailure> {
        self.failure.as_ref().map(|failure| DynamicPluginFailure {
            phase: DynamicPluginFailurePhase::Validation,
            code: failure.refusal_code().into(),
            message: failure.display(plugin_id),
        })
    }
}

/// Trust context retained by the host from resolution through runtime loading.
#[derive(Debug, Clone)]
pub(super) struct DynamicPluginLoadTrust {
    pub(super) manifest: DynamicPluginManifest,
    pub(super) policy: EvaluatedDynamicPluginHostPolicy,
    pub(super) worker_path: Option<Vec<String>>,
}

#[derive(Debug)]
pub(super) enum ApprovedArtifact {
    Bytes(Vec<u8>),
    Python(crate::managed_environment::snapshot::PythonSnapshot),
}

impl DynamicPluginLoadTrust {
    fn validation_report(
        &self,
        manifest_ref: &str,
    ) -> (super::DynamicPluginValidationReport, Option<Vec<u8>>) {
        let plugin_id = self.manifest.plugin.id.trim();
        let (trust, artifact) =
            evaluate_dynamic_plugin_trust_with_artifact(&self.manifest, manifest_ref, &self.policy);
        let failure = self
            .policy
            .last_error(plugin_id)
            .or_else(|| trust.last_error(plugin_id));
        let approved = self.policy.artifact_sha256.is_some()
            || trust.authenticity == DynamicPluginCheckState::Valid;
        (
            super::DynamicPluginValidationReport {
                plugin_id: plugin_id.to_owned(),
                manifest_ref: manifest_ref.to_owned(),
                kind: self.manifest.plugin.kind,
                selected: failure.is_none(),
                status: super::DynamicPluginValidationStatus {
                    manifest: DynamicPluginCheckState::Valid,
                    compatibility: DynamicPluginCheckState::Valid,
                    integrity: trust.integrity,
                    authenticity: trust.authenticity,
                    policy_satisfied: self.policy.check_state(),
                    environment: DynamicPluginCheckState::Unknown,
                    checked_at: None,
                    message: Some("verified before runtime load".into()),
                },
                failure,
            },
            artifact.filter(|_| approved),
        )
    }

    pub(super) fn manifest_for_load(
        &self,
        manifest_ref: &str,
        load_reports: &mut Vec<super::DynamicPluginValidationReport>,
    ) -> crate::Result<Option<DynamicPluginManifest>> {
        Ok(self
            .artifact_for_load(manifest_ref, None, load_reports)?
            .map(|(manifest, _)| manifest))
    }

    pub(super) fn artifact_for_load(
        &self,
        manifest_ref: &str,
        environment_ref: Option<&str>,
        load_reports: &mut Vec<super::DynamicPluginValidationReport>,
    ) -> crate::Result<Option<(DynamicPluginManifest, Option<ApprovedArtifact>)>> {
        let (mut report, artifact) = self.validation_report(manifest_ref);
        let artifact = match artifact {
            Some(_)
                if report.failure.is_none()
                    && matches!(
                        &self.manifest.load,
                        DynamicPluginManifestLoad::Worker(load) if load.runtime == Some(WorkerRuntime::Python)
                    ) =>
            {
                match crate::managed_environment::snapshot::PythonSnapshot::capture(
                    &self.manifest,
                    environment_ref,
                ) {
                    Ok(snapshot) => Some(ApprovedArtifact::Python(snapshot)),
                    Err(error) => {
                        report.fail_environment(DynamicPluginFailurePhase::Activation, error.0);
                        None
                    }
                }
            }
            other => other.map(ApprovedArtifact::Bytes),
        };
        if let Some(failure) = &report.failure {
            if self.policy.startup_class == super::DynamicPluginStartupClass::Optional {
                load_reports.push(report);
                return Ok(None);
            }
            return Err(crate::PluginError::InvalidConfig(failure.message.clone()));
        }
        if matches!(artifact, Some(ApprovedArtifact::Python(_))) {
            report.status.environment = DynamicPluginCheckState::Valid;
            load_reports.push(report);
        }
        // Load the validated contract, never a replacement manifest whose digest,
        // signature, or entrypoint may have changed since configuration resolution.
        Ok(Some((self.manifest.clone(), artifact)))
    }
}

/// Validates the manifest artifact under the already-evaluated host policy.
pub fn evaluate_dynamic_plugin_trust(
    manifest: &DynamicPluginManifest,
    manifest_ref: &str,
    policy: &EvaluatedDynamicPluginHostPolicy,
) -> EvaluatedDynamicPluginTrust {
    evaluate_dynamic_plugin_trust_with_artifact(manifest, manifest_ref, policy).0
}

/// Check the manifest digest and return the digest of the bytes read from disk.
#[doc(hidden)]
pub fn verify_dynamic_plugin_integrity(
    manifest: &DynamicPluginManifest,
    manifest_ref: &str,
) -> Result<String, DynamicPluginTrustFailure> {
    verify_integrity(manifest, manifest_ref).map(|(_, digest)| digest)
}

// Keep the exact integrity-checked bytes for native activation without changing
// the public trust report or any public load-spec struct.
pub(super) fn evaluate_dynamic_plugin_trust_with_artifact(
    manifest: &DynamicPluginManifest,
    manifest_ref: &str,
    policy: &EvaluatedDynamicPluginHostPolicy,
) -> (EvaluatedDynamicPluginTrust, Option<Vec<u8>>) {
    if !policy.policy_satisfied {
        return (
            EvaluatedDynamicPluginTrust {
                integrity: DynamicPluginCheckState::Unknown,
                authenticity: DynamicPluginCheckState::Unknown,
                failure: None,
            },
            None,
        );
    }
    let (artifact_bytes, digest) = match verify_integrity(manifest, manifest_ref) {
        Ok(artifact) => artifact,
        Err(failure) => {
            return (
                EvaluatedDynamicPluginTrust {
                    integrity: DynamicPluginCheckState::Invalid,
                    authenticity: DynamicPluginCheckState::Unknown,
                    failure: Some(failure),
                },
                None,
            );
        }
    };
    let attestation = verify_artifact_approval(&digest, policy)
        .and_then(|()| verify_authenticity(manifest, manifest_ref, &artifact_bytes, policy))
        .and_then(|authenticity| {
            if policy.artifact_sha256.is_some() || authenticity == DynamicPluginCheckState::Valid {
                verify_worker_entrypoint(manifest, manifest_ref)?;
            }
            Ok(authenticity)
        });
    let trust = match attestation {
        Ok(authenticity) => EvaluatedDynamicPluginTrust {
            integrity: DynamicPluginCheckState::Valid,
            authenticity,
            failure: None,
        },
        Err(failure) => EvaluatedDynamicPluginTrust {
            integrity: DynamicPluginCheckState::Valid,
            authenticity: DynamicPluginCheckState::Invalid,
            failure: Some(failure),
        },
    };
    (trust, Some(artifact_bytes))
}

/// Resolves an artifact or signature reference relative to its manifest.
pub fn resolve_dynamic_plugin_artifact_path(manifest_ref: &str, reference: &str) -> PathBuf {
    let path = PathBuf::from(reference);
    if path.is_absolute() {
        path
    } else {
        Path::new(manifest_ref)
            .parent()
            .map(|parent| parent.join(&path))
            .unwrap_or(path)
    }
}

fn verify_integrity(
    manifest: &DynamicPluginManifest,
    manifest_ref: &str,
) -> Result<(Vec<u8>, String), DynamicPluginTrustFailure> {
    let artifact = manifest
        .source
        .as_ref()
        .and_then(|source| source.artifact.as_deref())
        .ok_or(DynamicPluginTrustFailure::MissingArtifact)?;
    let expected = manifest
        .integrity
        .as_ref()
        .and_then(|integrity| integrity.sha256.as_deref())
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .ok_or(DynamicPluginTrustFailure::MissingIntegrityDigest)?;
    let artifact = resolve_dynamic_plugin_artifact_path(manifest_ref, artifact);
    let bytes =
        read_bounded_regular_file(&artifact, "dynamic plugin artifact").map_err(|error| {
            DynamicPluginTrustFailure::ArtifactRead {
                path: artifact.clone(),
                error,
            }
        })?;
    let actual = sha256_bytes(&bytes);
    if actual != expected {
        return Err(DynamicPluginTrustFailure::IntegrityMismatch {
            path: artifact,
            expected: expected.into(),
            actual,
        });
    }
    Ok((bytes, actual))
}

fn verify_artifact_approval(
    digest: &str,
    policy: &EvaluatedDynamicPluginHostPolicy,
) -> Result<(), DynamicPluginTrustFailure> {
    if let Some(expected) = &policy.artifact_sha256
        && expected != digest
    {
        return Err(DynamicPluginTrustFailure::ArtifactApprovalMismatch {
            expected: expected.clone(),
            actual: digest.to_owned(),
        });
    }
    Ok(())
}

fn verify_worker_entrypoint(
    manifest: &DynamicPluginManifest,
    manifest_ref: &str,
) -> Result<(), DynamicPluginTrustFailure> {
    validate_python_entrypoint_artifact(manifest, manifest_ref)
        .map_err(DynamicPluginTrustFailure::PythonEntrypointMismatch)?;
    if let DynamicPluginManifestLoad::Worker(load) = &manifest.load
        && matches!(
            load.runtime,
            Some(WorkerRuntime::Rust | WorkerRuntime::Command)
        )
    {
        let canonical_path = |reference: &str| {
            resolve_dynamic_plugin_artifact_path(manifest_ref, reference).canonicalize()
        };
        let artifact = manifest
            .source
            .as_ref()
            .and_then(|source| source.artifact.as_deref());
        let approved = artifact.and_then(|reference| canonical_path(reference).ok());
        let entrypoint = load
            .entrypoint
            .as_deref()
            .and_then(|reference| canonical_path(reference).ok());
        if approved.is_none() || approved != entrypoint {
            return Err(DynamicPluginTrustFailure::PinnedEntrypointMismatch);
        }
    }
    Ok(())
}

/// Check that a Python worker declares the entry-point module as its artifact.
#[doc(hidden)]
pub fn validate_python_entrypoint_artifact(
    manifest: &DynamicPluginManifest,
    manifest_ref: &str,
) -> Result<(), String> {
    let DynamicPluginManifestLoad::Worker(load) = &manifest.load else {
        return Ok(());
    };
    if load.runtime != Some(WorkerRuntime::Python) {
        return Ok(());
    }

    let source = manifest.source.as_ref().ok_or_else(|| {
        "Python worker plugins must declare source.manifest_root and source.artifact".to_string()
    })?;
    let manifest_root = source
        .manifest_root
        .as_deref()
        .map(str::trim)
        .filter(|root| !root.is_empty())
        .ok_or_else(|| "Python worker plugins must declare source.manifest_root".to_string())?;
    let artifact = source
        .artifact
        .as_deref()
        .map(str::trim)
        .filter(|artifact| !artifact.is_empty())
        .ok_or_else(|| "Python worker plugins must declare source.artifact".to_string())?;
    let entrypoint = load
        .entrypoint
        .as_deref()
        .map(str::trim)
        .filter(|entrypoint| !entrypoint.is_empty())
        .ok_or_else(|| "Python worker plugins must declare load.entrypoint".to_string())?;
    let (module, callable) = entrypoint.split_once(':').ok_or_else(|| {
        format!(
            "Python worker load.entrypoint '{entrypoint}' must use the unambiguous module:function form"
        )
    })?;
    if callable.is_empty()
        || callable.contains(':')
        || module.is_empty()
        || module
            .split('.')
            .any(|segment| segment.is_empty() || segment.contains(['/', '\\', ':']))
    {
        return Err(format!(
            "Python worker load.entrypoint '{entrypoint}' must use the unambiguous module:function form"
        ));
    }

    let unresolved_manifest_root =
        resolve_dynamic_plugin_artifact_path(manifest_ref, manifest_root);
    let manifest_root = unresolved_manifest_root.canonicalize().map_err(|error| {
        format!(
            "could not resolve Python plugin source.manifest_root {}: {error}",
            unresolved_manifest_root.display()
        )
    })?;
    let artifact = resolve_dynamic_plugin_artifact_path(manifest_ref, artifact)
        .canonicalize()
        .map_err(|error| format!("could not resolve Python source.artifact: {error}"))?;
    let module_path = module
        .split('.')
        .fold(manifest_root.clone(), |path, segment| path.join(segment));
    let module_file = module_path.with_extension("py");
    let package_file = module_path.join("__init__.py");
    let mut candidates = [module_file, package_file]
        .into_iter()
        .filter(|path| path.is_file())
        .map(|path| {
            path.canonicalize().map_err(|error| {
                format!(
                    "could not resolve Python entrypoint module file {}: {error}",
                    path.display()
                )
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    candidates.sort();
    candidates.dedup();
    let [entrypoint_artifact] = candidates.as_slice() else {
        return Err(format!(
            "Python worker load.entrypoint '{entrypoint}' must resolve to exactly one source module under source.manifest_root; expected {} or {}",
            module_path.with_extension("py").display(),
            module_path.join("__init__.py").display()
        ));
    };
    if entrypoint_artifact != &artifact || !entrypoint_artifact.starts_with(&manifest_root) {
        return Err(format!(
            "Python worker load.entrypoint '{entrypoint}' resolves to {}, but integrity-checked source.artifact resolves to {}; the executed entrypoint module must be the integrity-checked artifact",
            entrypoint_artifact.display(),
            artifact.display()
        ));
    }
    Ok(())
}

fn verify_authenticity(
    manifest: &DynamicPluginManifest,
    manifest_ref: &str,
    artifact_bytes: &[u8],
    policy: &EvaluatedDynamicPluginHostPolicy,
) -> Result<DynamicPluginCheckState, DynamicPluginTrustFailure> {
    let signature = manifest
        .integrity
        .as_ref()
        .and_then(|integrity| integrity.signature.as_deref());
    match verify_artifact_signature(manifest_ref, artifact_bytes, signature, policy) {
        Err(DynamicPluginTrustFailure::MissingSignature) if policy.unpinned_id_exception => {
            Err(DynamicPluginTrustFailure::MissingArtifactApproval)
        }
        result => result,
    }
}

/// Apply host attestation policy to exact artifact bytes and detached signature evidence.
pub(super) fn verify_artifact_signature(
    manifest_ref: &str,
    artifact_bytes: &[u8],
    signature: Option<&str>,
    policy: &EvaluatedDynamicPluginHostPolicy,
) -> Result<DynamicPluginCheckState, DynamicPluginTrustFailure> {
    let signature = signature.map(str::trim).filter(|value| !value.is_empty());
    match (policy.attestation_mode, signature) {
        (DynamicPluginAttestationMode::IntegrityOnly, _) => Ok(DynamicPluginCheckState::Unknown),
        (DynamicPluginAttestationMode::SignatureIfPresent, None) => {
            Ok(DynamicPluginCheckState::Unknown)
        }
        (DynamicPluginAttestationMode::SignatureRequired, None) => {
            Err(DynamicPluginTrustFailure::MissingSignature)
        }
        (_, Some(signature)) => {
            let signature_path = resolve_dynamic_plugin_artifact_path(manifest_ref, signature);
            verify_dynamic_plugin_detached_signature(
                &signature_path,
                artifact_bytes,
                &policy.trusted_public_keys,
            )?;
            Ok(DynamicPluginCheckState::Valid)
        }
    }
}

/// Verifies a detached Ed25519 signature over the supplied message using host keys.
pub fn verify_dynamic_plugin_detached_signature(
    signature_path: &Path,
    message: &[u8],
    trusted_keys: &[String],
) -> Result<(), DynamicPluginTrustFailure> {
    if trusted_keys.is_empty() {
        return Err(DynamicPluginTrustFailure::MissingTrustedKeys);
    }
    let raw_signature = read_bounded_regular_file(signature_path, "dynamic plugin signature")
        .map_err(|error| DynamicPluginTrustFailure::SignatureRead {
            path: signature_path.to_path_buf(),
            error,
        })?;
    let signature = base64::engine::general_purpose::STANDARD
        .decode(
            String::from_utf8_lossy(&raw_signature)
                .trim()
                .strip_prefix("ed25519:")
                .unwrap_or(String::from_utf8_lossy(&raw_signature).trim())
                .trim(),
        )
        .map_err(|error| DynamicPluginTrustFailure::SignatureRead {
            path: signature_path.to_path_buf(),
            error: format!("invalid base64 signature: {error}"),
        })?;
    let mut parse_errors = Vec::new();
    for key in trusted_keys {
        match parse_ed25519_key(key) {
            Ok(key) => {
                if UnparsedPublicKey::new(&ED25519, key)
                    .verify(message, &signature)
                    .is_ok()
                {
                    return Ok(());
                }
            }
            Err(error) => parse_errors.push(error),
        }
    }
    Err(DynamicPluginTrustFailure::SignatureVerification {
        path: signature_path.to_path_buf(),
        parse_errors,
    })
}

fn parse_ed25519_key(value: &str) -> Result<Vec<u8>, String> {
    let encoded = value
        .trim()
        .strip_prefix("ed25519:")
        .ok_or_else(|| format!("unsupported trusted public key format '{value}'"))?;
    base64::engine::general_purpose::STANDARD
        .decode(encoded.trim())
        .map_err(|error| format!("invalid ed25519 trusted public key '{value}': {error}"))
}

fn sha256_bytes(bytes: &[u8]) -> String {
    let mut digest = Sha256::new();
    digest.update(bytes);
    format!(
        "sha256:{}",
        digest
            .finalize()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    )
}

#[cfg(test)]
#[path = "../../tests/unit/plugin_dynamic_trust_tests.rs"]
mod tests;
