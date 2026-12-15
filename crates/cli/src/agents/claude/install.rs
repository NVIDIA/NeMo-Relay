// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::Path;
use std::process::ExitCode;

use serde_json::{Value, json};

use super::host::claude_settings_path;
use crate::agents::CodingAgent;
use crate::agents::shared::host::{json_bytes, read_json_object};
use crate::error::CliError;
use crate::filesystem::atomic_write_if_unchanged;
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

// Claude can remove the keys but leave their parent objects empty. Save only
// which objects held our keys, never the contents of the user's settings.
pub(crate) fn registration_cleanup(
    pending: Option<&Value>,
) -> Result<Option<RegistrationCleanup>, String> {
    let path = claude_settings_path()?;
    let mut entries = registration_entries().to_vec();
    if let Some(progress) = pending {
        if progress["profile"] != json!(path) {
            return Err("pending cleanup belongs to a different Claude Code profile".into());
        }
        entries.retain(|(field, _)| progress[*field] == true);
    } else {
        let settings = read_json_object(&path)?;
        entries.retain(|(field, key)| settings[*field].get(key).is_some());
    }
    if entries.is_empty() {
        return Ok(None);
    }
    let mut progress = json!({"profile": path});
    for (field, _) in &entries {
        progress[*field] = Value::Bool(true);
    }
    Ok(Some(RegistrationCleanup {
        progress,
        finish: Box::new(move || clean_registration_settings(&path, entries)),
    }))
}

fn clean_registration_settings(path: &Path, entries: Vec<(&str, String)>) -> Result<(), String> {
    // Resolve once so a symlink stays in place and the comparison and write
    // use the same target.
    let target = match path.canonicalize() {
        Ok(target) => target,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(()),
        Err(error) => return Err(format!("failed to resolve {}: {error}", path.display())),
    };
    let original = std::fs::read(&target)
        .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
    let mut settings: Value = serde_json::from_slice(&original)
        .map_err(|error| format!("invalid JSON in {}: {error}", path.display()))?;
    let root = settings
        .as_object_mut()
        .ok_or_else(|| format!("{} must contain a JSON object", path.display()))?;
    let mut changed = false;
    for (field, key) in entries {
        if let Some(map) = root.get_mut(field).and_then(Value::as_object_mut) {
            changed |= map.remove(&key).is_some();
            if map.is_empty() {
                root.remove(field);
                changed = true;
            }
        }
    }
    if changed {
        atomic_write_if_unchanged(&target, &original, &json_bytes(&settings)?)?;
    }
    Ok(())
}
