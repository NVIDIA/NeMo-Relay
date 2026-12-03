// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use crate::agents::CodingAgent;
use crate::error::CliError;
use crate::hooks::{generated_policy_hooks, transparent_hook_forward_commands_with_config};
use crate::process::{PreparedAgentLaunch, insert_after_host};

pub(crate) fn prepare(
    launch: &mut PreparedAgentLaunch,
    gateway_url: &str,
    proxy_credential: &crate::provider_auth::TransparentProxyCredential,
    relay_supplies_credential: bool,
    dry_run: bool,
) -> Result<(), CliError> {
    // A process default lets Claude's settings.env retain precedence, including opt-outs.
    set_process_default(launch, "CLAUDE_CODE_GATEWAY_HINT_HEADERS", "1");
    // The /model menu then lists the models the gateway's /v1/models returns.
    if relay_supplies_credential {
        set_process_default(launch, "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY", "1");
    }
    // Claude Code needs a credential before it starts. Relay replaces this one upstream.
    if relay_supplies_credential && !inherits_anthropic_credential() {
        launch
            .env
            .push(("ANTHROPIC_API_KEY".into(), PLACEHOLDER_API_KEY.into()));
    }
    let proxy_header = format!(
        "{}: {}",
        crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_HEADER,
        proxy_credential.expose()
    );
    let custom_headers = std::env::var(CUSTOM_HEADERS)
        .ok()
        .filter(|value| !value.trim().is_empty())
        .map_or_else(
            || proxy_header.clone(),
            |value| replace_custom_header(&value, &proxy_header),
        );
    launch.set_secret_env(CUSTOM_HEADERS, custom_headers);
    let hook_integrity_risk = HookIntegrityRisk::detect(&launch.argv, launch.host_index);
    if dry_run {
        insert_after_host(
            &mut launch.argv,
            launch.host_index,
            [
                "--plugin-dir".into(),
                "<temporary-claude-plugin-dir>".into(),
            ],
        );
        insert_before_argument_boundary(
            &mut launch.argv,
            launch.host_index,
            ["--settings".into(), "<temporary-claude-settings>".into()],
        );
        launch
            .env
            .push(("ANTHROPIC_BASE_URL".into(), gateway_url.to_string()));
        launch
            .notes
            .push("would generate a temporary Claude Code plugin directory".into());
        record_hook_integrity_risk(launch, hook_integrity_risk);
        return Ok(());
    }

    let root = temp_dir("nemo-relay-claude-plugin")?;
    std::fs::create_dir_all(root.join(".claude-plugin"))?;
    std::fs::create_dir_all(root.join("hooks"))?;
    std::fs::write(
        root.join(".claude-plugin/plugin.json"),
        serde_json::to_vec_pretty(&json!({
            "name": "nemo-relay-cli",
            "version": env!("CARGO_PKG_VERSION"),
            "description": "Temporary NeMo Relay gateway hooks"
        }))
        .map_err(|error| CliError::Launch(error.to_string()))?,
    )?;
    let hook_config = root.join(".nemo-relay-hook-config.json");
    crate::hooks::HookCommandConfig::transparent(CodingAgent::ClaudeCode, gateway_url)
        .write(&hook_config)
        .map_err(CliError::Launch)?;
    let hook_commands = transparent_hook_forward_commands_with_config(
        &transparent_hook_executable(),
        CodingAgent::ClaudeCode,
        &hook_config,
    )
    .map_err(CliError::Launch)?;
    write_hooks(
        &root.join("hooks/hooks.json"),
        generated_policy_hooks(CodingAgent::ClaudeCode, &hook_commands),
    )?;
    let settings_path = root.join("settings.json");
    let mut settings = settings_overlay(&launch.argv, launch.host_index, gateway_url)?;
    add_proxy_header_to_settings(
        &mut settings,
        &proxy_header,
        claude_arguments(&launch.argv, launch.host_index),
    );
    let settings_bytes = serde_json::to_vec_pretty(&settings)
        .map_err(|error| CliError::Launch(error.to_string()))?;
    crate::filesystem::atomic_write_private(&settings_path, &settings_bytes)
        .map_err(CliError::Launch)?;
    insert_after_host(
        &mut launch.argv,
        launch.host_index,
        ["--plugin-dir".into(), root.display().to_string()],
    );
    insert_before_argument_boundary(
        &mut launch.argv,
        launch.host_index,
        ["--settings".into(), settings_path.display().to_string()],
    );
    launch
        .env
        .push(("ANTHROPIC_BASE_URL".into(), gateway_url.to_string()));
    launch.temp_dirs.push(root);
    record_hook_integrity_risk(launch, hook_integrity_risk);
    Ok(())
}

fn set_process_default(launch: &mut PreparedAgentLaunch, name: &str, value: &str) {
    if std::env::var_os(name).is_none() {
        launch.env.push((name.into(), value.into()));
    }
}
/// Not a credential: the gateway replaces it with the one Relay owns.
const CUSTOM_HEADERS: &str = "ANTHROPIC_CUSTOM_HEADERS";
const PLACEHOLDER_API_KEY: &str = "nemo-relay-supplies-this-credential";

/// An inherited value, an empty one included, stays the child's to keep.
fn inherits_anthropic_credential() -> bool {
    ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"]
        .into_iter()
        .any(|name| std::env::var_os(name).is_some())
}

#[derive(Default)]
struct HookIntegrityRisk {
    safe_mode: bool,
    bare_mode: bool,
}

impl HookIntegrityRisk {
    // Claude leaves ANTHROPIC_BASE_URL active in these modes while suppressing plugin hooks.
    // Match launcher-visible inputs only; user/managed settings and pre-host wrapper env are opaque.
    fn detect(argv: &[String], host_index: usize) -> Self {
        let arguments = claude_arguments(argv, host_index);
        // Claude itself scans raw argv for these modes, independent of option-value parsing.
        let informational_only = arguments.iter().any(|argument| {
            matches!(
                argument.as_str(),
                "-h" | "--help" | "-v" | "-V" | "--version"
            )
        }) && arguments.iter().all(|argument| {
            matches!(
                argument.as_str(),
                "--safe-mode" | "--bare" | "-h" | "--help" | "-v" | "-V" | "--version"
            )
        });
        if informational_only {
            return Self::default();
        }

        Self {
            safe_mode: arguments.iter().any(|argument| argument == "--safe-mode")
                || inherited_env_flag_enabled("CLAUDE_CODE_SAFE_MODE"),
            bare_mode: arguments.iter().any(|argument| argument == "--bare")
                || inherited_env_flag_enabled("CLAUDE_CODE_SIMPLE"),
        }
    }

    const fn detected(&self) -> bool {
        self.safe_mode || self.bare_mode
    }

    const fn sources(&self) -> &'static str {
        match (self.safe_mode, self.bare_mode) {
            (true, true) => "Claude safe and bare modes",
            (true, false) => "Claude safe mode",
            (false, true) => "Claude bare mode",
            (false, false) => "",
        }
    }
}

fn inherited_env_flag_enabled(name: &str) -> bool {
    std::env::var(name)
        .ok()
        .as_deref()
        .is_some_and(claude_env_flag_enabled)
}

fn claude_env_flag_enabled(value: &str) -> bool {
    let value = value.trim();
    value == "1"
        || value.eq_ignore_ascii_case("true")
        || value.eq_ignore_ascii_case("yes")
        || value.eq_ignore_ascii_case("on")
}

fn record_hook_integrity_risk(launch: &mut PreparedAgentLaunch, risk: HookIntegrityRisk) {
    if !risk.detected() {
        return;
    }
    let note = format!(
        "Claude hooks at risk ({}): Relay routing stays configured, but hook observability and enforcement are not guaranteed",
        risk.sources(),
    );
    log::warn!(
        target: "nemo_relay.cli",
        event = "agent_invocation_warning",
        diagnostic_code = "claude_relay_hook_integrity_at_risk",
        agent = "claude",
        safe_mode_signal = risk.safe_mode,
        bare_mode_signal = risk.bare_mode,
        model_routing = "configured",
        hook_integrity = "at_risk",
        action = "remove_hook_disabling_claude_mode_if_hook_integrity_is_required",
        command_modified = false,
        arguments_redacted = true;
        "{note}"
    );
    launch.non_tty_warnings.push(note);
}

fn claude_arguments(argv: &[String], host_index: usize) -> &[String] {
    let arguments = argv.get(host_index + 1..).unwrap_or_default();
    let boundary = arguments
        .iter()
        .position(|argument| argument == "--")
        .unwrap_or(arguments.len());
    &arguments[..boundary]
}

fn insert_before_argument_boundary(
    argv: &mut Vec<String>,
    host_index: usize,
    values: impl IntoIterator<Item = String>,
) {
    let boundary = argv
        .iter()
        .skip(host_index + 1)
        .position(|argument| argument == "--")
        .map_or(argv.len(), |offset| host_index + 1 + offset);
    argv.splice(boundary..boundary, values);
}

fn replace_custom_header(existing: &str, replacement: &str) -> String {
    let replacement_name = replacement
        .split_once(':')
        .map_or(replacement, |(name, _)| name)
        .trim();
    existing
        .lines()
        .filter(|line| {
            line.split_once(':')
                .is_none_or(|(name, _)| !name.trim().eq_ignore_ascii_case(replacement_name))
        })
        .chain(std::iter::once(replacement))
        .collect::<Vec<_>>()
        .join("\n")
}

pub(crate) fn add_proxy_header_to_settings(
    settings: &mut Value,
    proxy_header: &str,
    arguments: &[String],
) {
    let Some(environment) = settings.get_mut("env").and_then(Value::as_object_mut) else {
        return;
    };
    let configured = match environment.get(CUSTOM_HEADERS) {
        Some(Value::String(value)) => Some(value.clone()),
        Some(_) => return,
        None => claude_settings_custom_headers(arguments, std::env::current_dir().ok().as_deref()),
    };
    if let Some(configured) = configured {
        environment.insert(
            CUSTOM_HEADERS.into(),
            Value::String(replace_custom_header(&configured, proxy_header)),
        );
    }
}

fn setting_source_enabled(arguments: &[String], source: &str) -> bool {
    let selected = arguments.iter().enumerate().find_map(|(index, argument)| {
        if argument == "--setting-sources" {
            arguments.get(index + 1).map(String::as_str)
        } else {
            argument.strip_prefix("--setting-sources=")
        }
    });
    selected.is_none_or(|sources| sources.split(',').any(|name| name.trim() == source))
}

fn repository_roots(start: &Path) -> Vec<PathBuf> {
    let Some(checkout) = start
        .ancestors()
        .find(|directory| directory.join(".git").exists())
    else {
        return Vec::new();
    };
    let mut roots = vec![checkout.to_path_buf()];
    roots.extend(main_checkout_root(checkout));
    roots
}

fn main_checkout_root(worktree: &Path) -> Option<PathBuf> {
    let pointer = std::fs::read_to_string(worktree.join(".git")).ok()?;
    let git_directory = worktree.join(pointer.strip_prefix("gitdir:")?.trim());
    let common = std::fs::read_to_string(git_directory.join("commondir")).ok()?;
    let common_directory = git_directory.join(common.trim()).canonicalize().ok()?;
    if common_directory.file_name()? != ".git" {
        return None;
    }
    common_directory.parent().map(Path::to_path_buf)
}

fn user_settings_path() -> Option<PathBuf> {
    match std::env::var_os("CLAUDE_CONFIG_DIR").filter(|value| !value.is_empty()) {
        Some(directory) => Some(PathBuf::from(directory).join("settings.json")),
        None => super::host::claude_settings_path().ok(),
    }
}

pub(crate) fn claude_settings_custom_headers(
    arguments: &[String],
    launch_directory: Option<&Path>,
) -> Option<String> {
    let mut candidates = Vec::new();
    if let Some(directory) = launch_directory {
        if setting_source_enabled(arguments, "local") {
            candidates.push(directory.join(".claude/settings.local.json"));
            candidates.extend(
                repository_roots(directory)
                    .into_iter()
                    .filter(|root| root != directory)
                    .map(|root| root.join(".claude/settings.local.json")),
            );
        }
        if setting_source_enabled(arguments, "project") {
            candidates.push(directory.join(".claude/settings.json"));
        }
    }
    if setting_source_enabled(arguments, "user") {
        candidates.extend(user_settings_path());
    }
    candidates.into_iter().find_map(|path| {
        let settings: Value = serde_json::from_str(&std::fs::read_to_string(path).ok()?).ok()?;
        settings
            .get("env")?
            .get(CUSTOM_HEADERS)?
            .as_str()
            .map(ToOwned::to_owned)
    })
}

pub(crate) fn settings_overlay(
    argv: &[String],
    host_index: usize,
    gateway_url: &str,
) -> Result<Value, CliError> {
    let mut settings = match first_settings(argv, host_index)? {
        Some(source) => read_settings(source)?,
        None => json!({}),
    };
    let object = settings.as_object_mut().ok_or_else(|| {
        CliError::Launch("Claude Code --settings must contain a JSON object".into())
    })?;
    let environment = object.entry("env").or_insert_with(|| json!({}));
    let environment = environment.as_object_mut().ok_or_else(|| {
        CliError::Launch("Claude Code --settings field `env` must be a JSON object".into())
    })?;
    environment.insert(
        "ANTHROPIC_BASE_URL".into(),
        Value::String(gateway_url.into()),
    );
    Ok(settings)
}

fn first_settings(argv: &[String], host_index: usize) -> Result<Option<&str>, CliError> {
    let boundary = argv
        .iter()
        .skip(host_index + 1)
        .position(|argument| argument == "--")
        .map_or(argv.len(), |offset| host_index + 1 + offset);
    let mut index = host_index + 1;
    while index < boundary {
        if argv[index] == "--settings" {
            if index + 1 >= boundary || argv[index + 1].is_empty() {
                return Err(CliError::Launch(
                    "Claude Code --settings is missing its value".into(),
                ));
            }
            return Ok(Some(argv[index + 1].as_str()));
        }
        if let Some(value) = argv[index].strip_prefix("--settings=") {
            if value.is_empty() {
                return Err(CliError::Launch(
                    "Claude Code --settings is missing its value".into(),
                ));
            }
            return Ok(Some(value));
        }
        index += 1;
    }
    Ok(None)
}

fn read_settings(source: &str) -> Result<Value, CliError> {
    let raw = if source.trim_start().starts_with('{') {
        source.to_string()
    } else {
        std::fs::read_to_string(source).map_err(|error| {
            CliError::Launch(format!(
                "failed to read Claude Code settings {}: {error}",
                Path::new(source).display()
            ))
        })?
    };
    serde_json::from_str(&raw).map_err(|error| {
        CliError::Launch(format!(
            "failed to parse Claude Code --settings JSON: {error}"
        ))
    })
}

fn transparent_hook_executable() -> PathBuf {
    std::env::current_exe()
        .map(|path| path.canonicalize().unwrap_or(path))
        .map(crate::agents::portable_executable_path)
        .unwrap_or_else(|_| PathBuf::from("nemo-relay"))
}

pub(crate) fn write_hooks(path: &Path, hooks: Value) -> Result<(), CliError> {
    std::fs::write(
        path,
        serde_json::to_vec_pretty(&hooks).map_err(|error| CliError::Launch(error.to_string()))?,
    )?;
    Ok(())
}

fn temp_dir(prefix: &str) -> Result<PathBuf, CliError> {
    let path = std::env::temp_dir().join(format!("{prefix}-{}", uuid::Uuid::new_v4()));
    crate::filesystem::create_private_dir(&path)?;
    Ok(path)
}
