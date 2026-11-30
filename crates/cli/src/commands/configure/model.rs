// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Testable setup configuration model and file helpers owned by the configure command.

use std::path::{Path, PathBuf};

use toml_edit::{DocumentMut, InlineTable, Item, Table, value};

use crate::agents::CodingAgent;
use crate::error::CliError;
use crate::plugins::{ConfigurationScope, PluginsEditRequest};

/// Maps setup to the plugin editor target for the guided continuation. An explicit plugin path
/// follows the runtime contract and wins over the user file.
pub(crate) fn plugins_edit_command(explicit_path: Option<PathBuf>) -> PluginsEditRequest {
    PluginsEditRequest {
        scope: ConfigurationScope::User,
        explicit_path,
    }
}

/// Returns the exact command a user runs to resume plugin setup after skipping the continuation.
pub(crate) fn plugins_resume_command(explicit_path: Option<&Path>) -> String {
    if let Some(path) = explicit_path {
        let path = crate::process::shell_quote_arg_for_platform(
            &path.display().to_string(),
            cfg!(windows),
        );
        return format!("nemo-relay --plugin-config-path {path} plugins edit");
    }
    "nemo-relay plugins edit".into()
}

/// Resolved answers from setup. Built either by `prompt_user` (interactive) or by tests.
#[derive(Debug, Clone)]
pub(crate) struct SetupAnswers {
    pub agents: Vec<CodingAgent>,
}

/// Scans `$PATH` for the supported coding-agent binaries and returns the ones present.
///
/// The lookup uses the same set of executable names that `CodingAgent::infer` already recognizes;
/// detection is pure and deterministic given a fixed PATH so it can be exercised in tests by
/// constructing a tempdir with stub binaries and pointing `$PATH` at it.
pub(crate) fn detect_installed_agents() -> Vec<CodingAgent> {
    detect_installed_agents_in(std::env::var_os("PATH").as_deref())
}

pub(crate) fn detect_installed_agents_in(path_var: Option<&std::ffi::OsStr>) -> Vec<CodingAgent> {
    let Some(path_var) = path_var else {
        return Vec::new();
    };
    // Keep only agents whose canonical executable resolves on PATH.
    CodingAgent::ALL
        .into_iter()
        .filter(|agent| {
            crate::process::resolve_executable_in_path(agent.executable(), Some(path_var)).is_some()
        })
        .collect()
}

/// Updates the agent selection without overriding commands or preset settings.
pub(crate) fn apply_answers(
    doc: &mut DocumentMut,
    answers: &SetupAnswers,
    agent_hint: Option<CodingAgent>,
) {
    // Plugin configuration moved to plugins.toml. Drop the obsolete block as on previous saves.
    doc.remove("plugins");

    if doc.get("agents").and_then(Item::as_table_like).is_none() {
        if answers.agents.is_empty() {
            doc.remove("agents");
            return;
        }
        let mut agents = Table::new();
        agents.set_implicit(true);
        doc["agents"] = Item::Table(agents);
    }

    let agents = doc["agents"]
        .as_table_like_mut()
        .expect("agents is initialized as a table");
    let mut removed = false;
    for agent in CodingAgent::ALL {
        if agent_hint.is_some_and(|hint| hint != agent) {
            continue;
        }
        let key = agent.as_arg();
        if answers.agents.contains(&agent) {
            if agents.get(key).and_then(Item::as_table_like).is_none() {
                // An empty block records the selection while letting the runtime resolve
                // the command from presets, other config layers, or its built-in default.
                let entry = if agents.is_dotted() {
                    value(InlineTable::new())
                } else {
                    Item::Table(Table::new())
                };
                agents.insert(key, entry);
            }
        } else if agent_hint.is_none() {
            removed |= agents.remove(key).is_some();
        }
    }
    if removed && agents.is_empty() {
        doc.remove("agents");
    }
}

pub(crate) fn read_config(path: &Path) -> Result<Option<String>, CliError> {
    match std::fs::read_to_string(path) {
        Ok(raw) => Ok(Some(raw)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

pub(crate) fn parse_config(raw: Option<&str>) -> Result<DocumentMut, CliError> {
    raw.unwrap_or_default()
        .parse()
        .map_err(|error| CliError::Config(format!("could not parse existing config: {error}")))
}

/// Saves the reviewed document if the config still matches what the wizard read.
pub(crate) fn save_config(
    path: &Path,
    original: Option<&str>,
    doc: &DocumentMut,
) -> Result<(), CliError> {
    if read_config(path)?.as_deref() != original {
        return Err(CliError::Config(format!(
            "{} changed during setup; run `nemo-relay config` again",
            path.display()
        )));
    }
    let contents = doc.to_string();
    if Some(contents.as_str()) != original {
        crate::filesystem::atomic_write_preserving_symlink(path, contents.as_bytes())
            .map_err(CliError::Config)?;
    }
    Ok(())
}

// Resolves the user nemo-relay config directory. Prefers `$XDG_CONFIG_HOME/nemo-relay` (matches
// `config::user_config_dir`), falling back to `<home>/.config/nemo-relay`. Tests that pass a
// tempdir for `home` get hermetic paths unless they set XDG_CONFIG_HOME explicitly.
pub(crate) fn user_config_dir(home: &Path) -> PathBuf {
    // Empty or relative XDG_CONFIG_HOME is ignored, as in `config::user_config_dir`.
    if let Some(base) =
        std::env::var_os("XDG_CONFIG_HOME").filter(|base| Path::new(base).is_absolute())
    {
        return PathBuf::from(base).join("nemo-relay");
    }
    home.join(".config").join("nemo-relay")
}

/// Removes the user `config.toml` (or just one agent's block within it).
///
/// `agent_hint = None` deletes the whole user config file. `agent_hint = Some(agent)` parses
/// the existing file and removes only `[agents.<agent>]`, leaving every other section intact.
/// System configuration is left to direct editing because it is not owned by the wizard.
pub(crate) fn reset(agent_hint: Option<CodingAgent>) -> Result<(), CliError> {
    let home = home_dir().ok_or_else(|| {
        CliError::Config("cannot resolve the home directory for user reset".into())
    })?;
    reset_config_path(&user_config_path(&home), "user", agent_hint)
}

fn reset_config_path(
    path: &Path,
    scope: &str,
    agent_hint: Option<CodingAgent>,
) -> Result<(), CliError> {
    if !path.exists() {
        println!("  No {scope} config to reset at {}", path.display());
        return Ok(());
    }
    match agent_hint {
        None => {
            std::fs::remove_file(path)?;
            println!("  ✓ Removed {}", path.display());
            println!("  Run `nemo-relay config` to set up again.");
        }
        Some(agent) => {
            let agent_key = agent.as_arg();
            let raw = std::fs::read_to_string(path)?;
            let mut doc: DocumentMut = raw.parse().map_err(|err| {
                CliError::Config(format!("could not parse existing config: {err}"))
            })?;
            // Three reasons we have nothing to remove: no `[agents]` table at all, the `agents`
            // key holds a non-table value, or the table is missing this specific agent's block.
            // In every case we must report "nothing to reset" and skip the write — silently
            // printing "✓ Removed" when nothing changed misleads the user about file state.
            let Some(agents) = doc.get_mut("agents").and_then(Item::as_table_mut) else {
                println!(
                    "  No `[agents.{agent_key}]` block to reset in {}",
                    path.display()
                );
                return Ok(());
            };
            if agents.remove(agent_key).is_none() {
                println!(
                    "  No `[agents.{agent_key}]` block to reset in {}",
                    path.display()
                );
                return Ok(());
            }
            // Remove the empty `[agents]` table itself so the file stays tidy when no agent
            // entries remain.
            if agents.is_empty() {
                doc.remove("agents");
            }
            std::fs::write(path, doc.to_string())?;
            println!("  ✓ Removed `[agents.{agent_key}]` from {}", path.display());
        }
    }
    Ok(())
}

pub(crate) fn read_agents_from_doc(doc: &DocumentMut) -> Vec<CodingAgent> {
    let Some(table) = doc.get("agents").and_then(Item::as_table_like) else {
        return Vec::new();
    };
    CodingAgent::ALL
        .into_iter()
        .filter(|agent| table.contains_key(agent.as_arg()))
        .collect()
}

pub(crate) fn user_config_path(home: &Path) -> PathBuf {
    user_config_dir(home).join("config.toml")
}

pub(crate) fn home_dir() -> Option<PathBuf> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
}
