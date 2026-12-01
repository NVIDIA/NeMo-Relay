// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! The stored sign-in: one owner-only file per issuer, client and scope, and the lock around it.

use std::path::{Path, PathBuf};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use super::{MAX_REFRESH_MARGIN_SECS, OidcSource, auth_error};
use crate::error::CliError;

const SESSIONS_DIR: &str = "oidc";
/// A refresh holds the lock for at most two issuer requests (discovery and token), so a waiter
/// gives up only after a concurrent refresh would have finished or failed.
const LOCK_WAIT: Duration = Duration::from_secs(35);

/// One stored sign-in. Do not add `Debug`: it holds tokens.
#[derive(Serialize, Deserialize)]
pub(crate) struct Session {
    pub(crate) issuer: String,
    pub(crate) client_id: String,
    pub(crate) access_token: String,
    pub(crate) refresh_token: Option<String>,
    /// Seconds since the Unix epoch.
    pub(crate) expires_at: u64,
    /// Issued lifetime in seconds; absent in sign-ins saved by older versions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) expires_in: Option<u64>,
}

impl Session {
    pub(super) fn is_fresh_at(&self, now: u64) -> bool {
        // A fresh token must have time to be reused before entering its refresh window.
        let margin = self.expires_in.map_or(MAX_REFRESH_MARGIN_SECS, |lifetime| {
            MAX_REFRESH_MARGIN_SECS.min(lifetime / 2)
        });
        self.expires_at > now.saturating_add(margin)
    }
}

/// Returns `None` when no sign-in is stored for this issuer and client.
pub(crate) fn read_session(path: &Path, source: &OidcSource) -> Result<Option<Session>, CliError> {
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => return Err(CliError::Io(error)),
    };
    let session: Session = serde_json::from_slice(&bytes).map_err(|_| {
        auth_error(format!(
            "the sign-in file {} is unreadable; run `nemo-relay auth logout` and sign in again",
            path.display()
        ))
    })?;
    let same_source = session.issuer == source.issuer() && session.client_id == source.client_id;
    Ok(same_source.then_some(session))
}

pub(crate) fn write_session(path: &Path, session: &Session) -> Result<(), CliError> {
    let bytes = serde_json::to_vec(session)
        .map_err(|error| auth_error(format!("failed to encode the sign-in: {error}")))?;
    crate::filesystem::atomic_write_private(path, &bytes)
        .map_err(|error| auth_error(format!("failed to save the sign-in: {error}")))
}

pub(crate) fn ensure_sessions_dir(dir: &Path) -> Result<(), CliError> {
    if let Some(parent) = dir.parent() {
        crate::filesystem::create_private_dir_all(parent)?;
    }
    match crate::filesystem::create_private_dir(dir) {
        Err(error) if error.kind() != std::io::ErrorKind::AlreadyExists => {
            return Err(CliError::Io(error));
        }
        _ => {}
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::OpenOptionsExt;

        // Check and protect the same directory even if its path is replaced.
        let directory = std::fs::OpenOptions::new()
            .read(true)
            .custom_flags(libc::O_DIRECTORY | libc::O_NOFOLLOW)
            .open(dir)?;
        // SAFETY: geteuid has no preconditions and cannot fail.
        protect_unix_sessions_dir(dir, &directory, unsafe { libc::geteuid() })?;
    }
    #[cfg(not(unix))]
    {
        let metadata = std::fs::symlink_metadata(dir)?;
        if !metadata.file_type().is_dir() {
            return Err(CliError::Config(format!(
                "OIDC sign-in directory {} must be a real directory",
                dir.display()
            )));
        }
        #[cfg(windows)]
        crate::filesystem::protect_private_windows_path(&std::fs::canonicalize(dir)?)?;
    }
    Ok(())
}

#[cfg(unix)]
pub(super) fn protect_unix_sessions_dir(
    dir: &Path,
    directory: &std::fs::File,
    current_uid: u32,
) -> Result<(), CliError> {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    let metadata = directory.metadata()?;
    if metadata.uid() != current_uid {
        return Err(CliError::Config(format!(
            "OIDC sign-in directory {} is not owned by the current user",
            dir.display()
        )));
    }
    directory.set_permissions(std::fs::Permissions::from_mode(0o700))?;
    Ok(())
}

/// One file per issuer, client and scope, so sign-ins to several providers, or with other
/// scopes, do not collide.
pub(crate) fn session_path(dir: &Path, source: &OidcSource) -> PathBuf {
    let digest = Sha256::digest(format!(
        "{}\n{}\n{}",
        source.issuer(),
        source.client_id,
        source.scope
    ));
    let name: String = digest[..16]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    dir.join(format!("{name}.json"))
}

pub(crate) fn sessions_dir() -> Result<PathBuf, CliError> {
    crate::configuration::user_config_dir()
        .map(|dir| dir.join(SESSIONS_DIR))
        .ok_or_else(|| {
            CliError::Config(
                "cannot determine the per-user NeMo Relay config directory; set HOME or XDG_CONFIG_HOME"
                    .into(),
            )
        })
}

/// Serializes every write of one sign-in across processes, so a rotated refresh token is never
/// used twice and a refresh cannot restore a sign-in that `logout` removed.
pub(super) struct SessionLock(std::fs::File);

impl SessionLock {
    pub(super) async fn acquire(session: &Path) -> Result<Self, CliError> {
        Self::try_acquire(session).await?.ok_or_else(lock_timeout)
    }

    /// Returns `None` when another update holds the lock for the whole wait.
    pub(super) async fn try_acquire(session: &Path) -> Result<Option<Self>, CliError> {
        let mut options = std::fs::OpenOptions::new();
        options.create(true).truncate(false).write(true);
        #[cfg(unix)]
        std::os::unix::fs::OpenOptionsExt::mode(&mut options, 0o600);
        let file = options.open(session.with_extension("lock"))?;
        let deadline = tokio::time::Instant::now() + LOCK_WAIT;
        while crate::filesystem::try_lock_exclusive(&file)?
            == crate::filesystem::LockAttempt::Contended
        {
            if tokio::time::Instant::now() >= deadline {
                return Ok(None);
            }
            tokio::time::sleep(Duration::from_millis(50)).await;
        }
        Ok(Some(Self(file)))
    }
}

pub(super) fn lock_timeout() -> CliError {
    super::SignInError::TemporarilyUnavailable(
        "another sign-in update did not finish in time".into(),
    )
    .into()
}

impl Drop for SessionLock {
    fn drop(&mut self) {
        let _ = crate::filesystem::unlock_file(&self.0);
    }
}
