// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::{Path, PathBuf};
use std::process::ExitCode;

use serde_json::{Value, json};
use uuid::Uuid;

use super::host::claude_settings_path;
use crate::agents::CodingAgent;
use crate::agents::shared::host::{json_bytes, read_json_object};
use crate::error::CliError;
use crate::filesystem::{
    atomic_write_if_unchanged, resolved_symlink_target_path, restore_interrupted_write,
};
use crate::installation::marketplace::{MARKETPLACE_NAME, PLUGIN_NAME, RegistrationCleanup};
use crate::installation::{InstallRequest, UninstallRequest};

pub(crate) fn install(command: InstallRequest) -> Result<ExitCode, CliError> {
    crate::installation::marketplace::install(CodingAgent::ClaudeCode, command)
}

pub(crate) fn uninstall(command: UninstallRequest) -> Result<ExitCode, CliError> {
    crate::installation::marketplace::uninstall(CodingAgent::ClaudeCode, command)
}

fn registration_entries() -> [(&'static str, String); 2] {
    [
        (
            "enabledPlugins",
            format!("{PLUGIN_NAME}@{MARKETPLACE_NAME}"),
        ),
        ("extraKnownMarketplaces", MARKETPLACE_NAME.to_owned()),
    ]
}

pub(crate) fn registration_settings_absent(gateway_url: &str) -> bool {
    claude_settings_path()
        .and_then(|path| read_json_object(&path))
        .is_ok_and(|settings| {
            registration_entries()
                .iter()
                .all(|(field, key)| settings[*field].get(key).is_none())
                && settings["env"]["ANTHROPIC_BASE_URL"].as_str() != Some(gateway_url)
        })
}

const MISMATCH: &str = "pending cleanup belongs to a different Claude Code profile";
const LEGACY: &str = "cannot verify legacy Claude Code cleanup. Check the original profile for Relay entries and remove the old cleanup record only after confirming removal";

fn cleanup_target(path: &Path, pending: Option<&Value>) -> Result<Option<PathBuf>, String> {
    let legacy = pending.is_some_and(|p| p.get("target").is_none());
    if pending.is_some_and(|p| p["profile"] != json!(path)) {
        return Err(if legacy { LEGACY } else { MISMATCH }.into());
    }
    if legacy && (path.is_symlink() || !path.is_file()) {
        return Err(LEGACY.into());
    }
    let target = match path.canonicalize() {
        Ok(target) => target,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            let Some(progress) = pending else {
                return Ok(None);
            };
            // Only the last component may be missing after a claim, even behind a symlink.
            let resolved = resolved_symlink_target_path(path)?;
            let parent = resolved
                .parent()
                .ok_or(MISMATCH)?
                .canonicalize()
                .map_err(|error| format!("failed to resolve {}: {error}", resolved.display()))?;
            let target = parent.join(resolved.file_name().ok_or(MISMATCH)?);
            if progress["target"] != json!(target) {
                return Err(MISMATCH.into());
            }
            let attempt = progress["attempt"]
                .as_str()
                .and_then(|id| Uuid::parse_str(id).ok())
                .ok_or("missing settings recovery identifier")?;
            restore_interrupted_write(&target, attempt)?;
            return Ok(Some(target));
        }
        Err(error) => return Err(format!("failed to resolve {}: {error}", path.display())),
    };
    if !legacy && pending.is_some_and(|p| p["target"] != json!(target)) {
        return Err(MISMATCH.into());
    }
    Ok(Some(target))
}

// Claude can remove the keys but leave their parent objects empty. Save only
// which objects held our keys, never the contents of the user's settings.
pub(crate) fn registration_cleanup(
    pending: Option<&Value>,
) -> Result<Option<RegistrationCleanup>, String> {
    let path = std::path::absolute(claude_settings_path()?)
        .map_err(|error| format!("failed to resolve Claude settings path: {error}"))?;
    let Some(target) = cleanup_target(&path, pending)? else {
        return Ok(None);
    };
    let prune_only = pending.is_some_and(|p| p.get("target").is_none() || p["pruneOnly"] == true);
    let mut entries = Vec::from(registration_entries());
    if pending.is_none() || prune_only {
        let settings = read_json_object(&target)?;
        let present = |(field, key): &(&str, String)| settings[*field].get(key).is_some();
        if prune_only {
            if entries.iter().any(present) {
                return Err(LEGACY.into());
            }
        } else {
            entries.retain(present);
        }
    }
    if let Some(progress) = pending {
        entries.retain(|(field, _)| progress[*field] == true);
    }
    if entries.is_empty() {
        return Ok(None);
    }
    let attempt = Uuid::now_v7();
    let mut progress = json!({"profile": path, "target": target, "attempt": attempt});
    if prune_only {
        progress["pruneOnly"] = Value::Bool(true);
    }
    for (field, _) in &entries {
        progress[*field] = Value::Bool(true);
    }
    Ok(Some(RegistrationCleanup {
        progress,
        finish: Box::new(move || match path.canonicalize() {
            Ok(current) if current == target => {
                clean_registration_settings(&target, entries, attempt, prune_only)
            }
            Err(error) if error.kind() == std::io::ErrorKind::NotFound && !path.is_symlink() => {
                Ok(())
            }
            _ => Err("Claude Code settings target changed during uninstall".into()),
        }),
    }))
}

fn clean_registration_settings(
    path: &Path,
    entries: Vec<(&str, String)>,
    attempt: Uuid,
    prune_only: bool,
) -> Result<(), String> {
    let original = std::fs::read(path)
        .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
    let mut settings: Value = serde_json::from_slice(&original)
        .map_err(|error| format!("invalid JSON in {}: {error}", path.display()))?;
    let root = settings
        .as_object_mut()
        .ok_or_else(|| format!("{} must contain a JSON object", path.display()))?;
    let mut changed = false;
    for (field, key) in entries {
        if let Some(map) = root.get_mut(field).and_then(Value::as_object_mut) {
            if prune_only && map.contains_key(&key) {
                return Err("Claude Code registration appeared during cleanup".into());
            }
            changed |= map.remove(&key).is_some();
            if map.is_empty() {
                root.remove(field);
                changed = true;
            }
        }
    }
    if changed {
        atomic_write_if_unchanged(path, &original, &json_bytes(&settings)?, attempt)?;
    }
    Ok(())
}
