// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::fmt;
use std::fs;
use std::io::ErrorKind;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::time::Instant;

use serde::{Deserialize, Deserializer, Serialize};

use super::state::{lock_name, state_dir, wait_for_active_startup};
use crate::error::CliError;
use crate::filesystem::atomic_write_private;
use crate::plugins::single_line_text;

const MAX_LINE_WIDTH: usize = 2048;

#[derive(Debug, PartialEq, Eq, Serialize)]
#[serde(transparent)]
pub(crate) struct SanitizedLine(String);

impl SanitizedLine {
    fn new(text: &str) -> Self {
        let line = single_line_text(text)
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        Self(console::truncate_str(&line, MAX_LINE_WIDTH, "…").into_owned())
    }
}

impl<'de> Deserialize<'de> for SanitizedLine {
    fn deserialize<D>(deserializer: D) -> Result<Self, D::Error>
    where
        D: Deserializer<'de>,
    {
        let text = String::deserialize(deserializer)?;
        Ok(Self::new(&text))
    }
}

impl fmt::Display for SanitizedLine {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str(&self.0)
    }
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
pub(crate) struct RequiredPluginFailure {
    id: SanitizedLine,
    message: SanitizedLine,
}

#[derive(Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub(crate) enum StartupFailure {
    RequiredPlugins { plugins: Vec<RequiredPluginFailure> },
    Gateway { message: SanitizedLine },
}

impl StartupFailure {
    pub(super) fn gateway(message: &str) -> Self {
        Self::Gateway {
            message: SanitizedLine::new(message),
        }
    }

    fn from_error(error: &CliError) -> Self {
        match error {
            CliError::RequiredPluginStartup(failures) => Self::RequiredPlugins {
                plugins: failures
                    .iter()
                    .map(|failure| RequiredPluginFailure {
                        id: SanitizedLine::new(&failure.plugin_id),
                        message: SanitizedLine::new(&failure.message),
                    })
                    .collect(),
            },
            error => Self::gateway(&error.to_string()),
        }
    }
}

impl fmt::Display for StartupFailure {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RequiredPlugins { plugins } => {
                formatter.write_str("required dynamic plugin startup preflight failed")?;
                for (index, plugin) in plugins.iter().enumerate() {
                    let separator = if index == 0 { ": " } else { "; " };
                    write!(formatter, "{separator}{}: {}", plugin.id, plugin.message)?;
                }
                Ok(())
            }
            Self::Gateway { message } => fmt::Display::fmt(message, formatter),
        }
    }
}

pub(super) fn report_path(ready_file: &Path) -> PathBuf {
    ready_file.with_added_extension("failure.json")
}

pub(crate) fn report(ready_file: &Path, error: &CliError) -> Result<(), String> {
    write(&report_path(ready_file), &StartupFailure::from_error(error))
}

pub(super) fn take_report(ready_file: &Path) -> Result<Option<StartupFailure>, String> {
    let path = report_path(ready_file);
    let failure = read(&path);
    let _ = fs::remove_file(&path);
    failure
}

fn record_path(state: &Path, bind: SocketAddr) -> PathBuf {
    state.join(format!(
        "gateway-{}.startup-failure.json",
        lock_name(&format!("http://{bind}"))
    ))
}

pub(super) fn record(
    state: &Path,
    bind: SocketAddr,
    failure: &StartupFailure,
) -> Result<(), String> {
    write(&record_path(state, bind), failure)
}

pub(super) fn clear(state: &Path, bind: SocketAddr) -> Result<(), String> {
    let path = record_path(state, bind);
    match fs::remove_file(&path) {
        Ok(()) => Ok(()),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(()),
        Err(error) => Err(format!(
            "failed to remove gateway startup failure {}: {error}",
            path.display()
        )),
    }
}

pub(crate) fn recorded(bind: SocketAddr) -> Result<Option<StartupFailure>, String> {
    read(&record_path(&state_dir()?, bind))
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum StartupState {
    Pending,
    Idle,
    Failed(StartupFailure),
    Unreadable(String),
}

pub(crate) fn wait_for_startup(
    bind: SocketAddr,
    deadline: Instant,
) -> Result<StartupState, String> {
    let state = state_dir()?;
    let path = record_path(&state, bind);
    let record = wait_for_active_startup(&state, bind, deadline, || read(&path))?;
    Ok(match record {
        None => StartupState::Pending,
        Some(Ok(None)) => StartupState::Idle,
        Some(Ok(Some(failure))) => StartupState::Failed(failure),
        Some(Err(error)) => StartupState::Unreadable(error),
    })
}

fn write(path: &Path, failure: &StartupFailure) -> Result<(), String> {
    let bytes = serde_json::to_vec(failure)
        .expect("gateway startup failure holds only strings, which serialize to JSON");
    atomic_write_private(path, &bytes)
}

fn read(path: &Path) -> Result<Option<StartupFailure>, String> {
    match fs::read(path) {
        Ok(bytes) => serde_json::from_slice(&bytes).map(Some).map_err(|error| {
            format!(
                "failed to parse gateway startup failure {}: {error}",
                path.display()
            )
        }),
        Err(error) if error.kind() == ErrorKind::NotFound => Ok(None),
        Err(error) => Err(format!(
            "failed to read gateway startup failure {}: {error}",
            path.display()
        )),
    }
}

#[cfg(test)]
#[path = "../../tests/coverage/shared/bootstrap_startup_failure_tests.rs"]
mod tests;
