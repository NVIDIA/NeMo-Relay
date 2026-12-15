// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Verify the installation record that the CLI writes for a Python worker.

use super::ENVIRONMENT_ATTESTATION_FILE;
use ring::hmac;
use serde::{Deserialize, Serialize};
use std::io::Read;
use std::path::Path;
use std::time::{Duration, Instant};

const PYTHON_ENVIRONMENT_ATTESTATION_DOMAIN: &[u8] =
    b"nemo-relay/python-environment-attestation/v1\0";

#[derive(Deserialize, Serialize)]
pub struct EnvironmentAttestation {
    pub version: u8,
    pub source_artifact_sha256: String,
    pub environment_sha256: String,
    pub authentication: String,
}

pub fn read_environment_attestation(
    environment: &Path,
    expected_source_artifact_sha256: &str,
) -> Result<String, String> {
    let attestation_path = environment.join(ENVIRONMENT_ATTESTATION_FILE);
    let raw = crate::dynamic::read_regular_file_with_limit(
        &attestation_path,
        "managed Python environment attestation",
        64 * 1024,
    )
    .map_err(|error| format!("failed to read {}: {error}", attestation_path.display()))?;
    let attestation = serde_json::from_slice::<EnvironmentAttestation>(&raw).map_err(|error| {
        format!(
            "managed Python environment attestation {} is invalid: {error}",
            attestation_path.display()
        )
    })?;
    if attestation.version != 1
        || attestation.source_artifact_sha256 != expected_source_artifact_sha256.trim()
        || attestation.environment_sha256.len() != 64
        || !attestation
            .environment_sha256
            .bytes()
            .all(|byte| byte.is_ascii_hexdigit())
    {
        return Err(format!(
            "managed Python environment attestation {} does not match the trusted source artifact",
            attestation_path.display()
        ));
    }
    if !verify_python_environment_attestation_for_environment(
        environment,
        &attestation.source_artifact_sha256,
        &attestation.environment_sha256,
        &attestation.authentication,
    )? {
        return Err(format!(
            "managed Python environment attestation {} failed authentication",
            attestation_path.display()
        ));
    }
    Ok(attestation.environment_sha256)
}

pub fn verify_python_environment_attestation_for_environment(
    environment: &Path,
    source_artifact_sha256: &str,
    environment_sha256: &str,
    authentication: &str,
) -> Result<bool, String> {
    let Some(encoded) = authentication.strip_prefix("hmac-sha256:") else {
        return Ok(false);
    };
    if encoded.len() != 64 || !encoded.bytes().all(|byte| byte.is_ascii_hexdigit()) {
        return Ok(false);
    }
    let mut tag = [0u8; 32];
    for (index, byte) in tag.iter_mut().enumerate() {
        let offset = index * 2;
        *byte = u8::from_str_radix(&encoded[offset..offset + 2], 16).expect("checked hex");
    }
    let path = environment.join(".nemo-relay-environment.key");
    let key = match load_python_environment_hmac_key(&path)? {
        Some(key) => key,
        None => {
            // Legacy attestations require the installing user's original bootstrap key.
            // Verification must not create a replacement key or trust an unsigned digest.
            let Some(config) = crate::user_config_dir() else {
                return Ok(false);
            };
            let Some(key) = read_key(&config.join("bootstrap/fingerprint-hmac.key"), true)? else {
                return Ok(false);
            };
            key
        }
    };
    let key = hmac::Key::new(hmac::HMAC_SHA256, &key);
    Ok(hmac::verify(
        &key,
        &python_environment_attestation_message(source_artifact_sha256, environment_sha256),
        &tag,
    )
    .is_ok())
}

/// Read the per-installation key without creating or repairing it.
pub fn load_python_environment_hmac_key(path: &Path) -> Result<Option<[u8; 32]>, String> {
    read_key(path, false)
}

fn read_key(path: &Path, legacy: bool) -> Result<Option<[u8; 32]>, String> {
    // Only a missing directory entry permits fallback to the legacy key.
    match std::fs::symlink_metadata(path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(format!("failed to inspect key {}: {error}", path.display())),
        Ok(metadata) if !metadata.is_file() => {
            return Err(format!(
                "Python environment attestation key {} must be a regular file",
                path.display()
            ));
        }
        Ok(_) => {}
    }
    let file =
        super::bounded::open_bounded_regular_file(path, "Python environment attestation key")?;
    if legacy {
        // The CLI may still be publishing the installing user's bootstrap key.
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            match file.file().try_lock_shared() {
                Ok(()) => break,
                Err(std::fs::TryLockError::WouldBlock) if Instant::now() < deadline => {
                    std::thread::sleep(Duration::from_millis(25));
                }
                Err(std::fs::TryLockError::WouldBlock) => {
                    return Err(format!(
                        "timed out waiting for bootstrap HMAC key lock {}",
                        path.display()
                    ));
                }
                Err(error) => return Err(format!("failed to lock bootstrap HMAC key: {error}")),
            }
        }
    }
    // Recheck after taking the lock, since the publisher may have just filled the file.
    if file
        .file()
        .metadata()
        .map_err(|error| error.to_string())?
        .len()
        != 32
    {
        return Err(format!(
            "Python environment attestation key {} has invalid length",
            path.display()
        ));
    }
    let mut key = [0; 32];
    let mut input = file.file();
    input.read_exact(&mut key).map_err(|e| {
        format!(
            "failed to read Python environment attestation key {}: {e}",
            path.display()
        )
    })?;
    Ok(Some(key))
}

pub fn python_environment_attestation_message(
    source_artifact_sha256: &str,
    environment_sha256: &str,
) -> Vec<u8> {
    let mut message = Vec::with_capacity(
        PYTHON_ENVIRONMENT_ATTESTATION_DOMAIN.len()
            + source_artifact_sha256.len()
            + environment_sha256.len()
            + 1,
    );
    message.extend_from_slice(PYTHON_ENVIRONMENT_ATTESTATION_DOMAIN);
    message.extend_from_slice(source_artifact_sha256.trim().as_bytes());
    message.push(0);
    message.extend_from_slice(environment_sha256.as_bytes());
    message
}
