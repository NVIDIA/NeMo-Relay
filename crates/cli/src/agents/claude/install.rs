// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::process::ExitCode;

use serde_json::Value;

use super::host::claude_settings_path;
use crate::agents::CodingAgent;
use crate::agents::shared::host::{read_json_object, write_json_preserving_symlink};
use crate::error::CliError;
use crate::installation::marketplace::{MARKETPLACE_NAME, PLUGIN_NAME};
use crate::installation::{InstallRequest, UninstallRequest};

pub(crate) fn install(command: InstallRequest) -> Result<ExitCode, CliError> {
    crate::installation::marketplace::install(CodingAgent::ClaudeCode, command)
}

pub(crate) fn uninstall(command: UninstallRequest) -> Result<ExitCode, CliError> {
    crate::installation::marketplace::uninstall(CodingAgent::ClaudeCode, command)
}

fn registration_entries(settings: &Value) -> impl Iterator<Item = (&'static str, String)> + '_ {
    [
        (
            "enabledPlugins",
            format!("{PLUGIN_NAME}@{MARKETPLACE_NAME}"),
        ),
        ("extraKnownMarketplaces", MARKETPLACE_NAME.to_owned()),
    ]
    .into_iter()
    .filter(|(field, key)| settings[*field].get(key).is_some())
}

pub(crate) fn registration_settings_absent(gateway_url: &str) -> bool {
    claude_settings_path()
        .and_then(|path| read_json_object(&path))
        .is_ok_and(|settings| {
            registration_entries(&settings).next().is_none()
                && settings["env"]["ANTHROPIC_BASE_URL"].as_str() != Some(gateway_url)
        })
}

// Claude can remove the keys but leave their parent objects empty. Remember which
// objects contained our keys so unrelated, already-empty objects survive.
pub(crate) fn registration_cleanup() -> impl FnOnce() -> Result<(), String> {
    let before = claude_settings_path().and_then(|path| {
        let settings = read_json_object(&path)?;
        let entries = registration_entries(&settings).collect::<Vec<_>>();
        Ok((path, entries))
    });
    move || {
        let (path, entries) = before?;
        if entries.is_empty() {
            return Ok(());
        }
        let mut settings = read_json_object(&path)?;
        let root = settings
            .as_object_mut()
            .expect("settings are a JSON object");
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
            write_json_preserving_symlink(&path, &settings)?;
        }
        Ok(())
    }
}
