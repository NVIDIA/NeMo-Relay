// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Host CLI discovery and marketplace registration commands.

use std::env;
use std::path::{Path, PathBuf};

use serde_json::{Map, Value};

#[cfg(test)]
use serde_json::json;

use super::state::PluginInstallOptions;
use super::{MARKETPLACE_NAME, MarketplaceHost, PLUGIN_NAME, RELAY_COMMAND};

pub(super) fn run_host_marketplace_registration(
    host: impl MarketplaceHost,
    marketplace_root: &Path,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<(), String> {
    run_command(
        host.executable(),
        &[
            "plugin".into(),
            "marketplace".into(),
            "add".into(),
            marketplace_path_argument_for_platform(marketplace_root, cfg!(windows)),
        ],
        options,
        runner,
    )
}

pub(crate) fn marketplace_path_argument_for_platform(
    marketplace_root: &Path,
    windows: bool,
) -> String {
    let path = marketplace_root.display().to_string();
    if !windows {
        return path;
    }

    if let Some(unc) = path.strip_prefix(r"\\?\UNC\") {
        format!(r"\\{unc}")
    } else {
        path.strip_prefix(r"\\?\").unwrap_or(&path).to_owned()
    }
}

pub(super) fn run_host_plugin_registration(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<(), String> {
    run_command(
        host.executable(),
        &host.plugin_registration_args(&format!("{PLUGIN_NAME}@{MARKETPLACE_NAME}")),
        options,
        runner,
    )
}

pub(super) fn run_host_plugin_removal(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<(), String> {
    run_command(
        host.executable(),
        &host.plugin_removal_args(PLUGIN_NAME, &format!("{PLUGIN_NAME}@{MARKETPLACE_NAME}")),
        options,
        runner,
    )?;
    Ok(())
}

pub(super) fn run_host_marketplace_removal(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<(), String> {
    run_command(
        host.executable(),
        &[
            "plugin".into(),
            "marketplace".into(),
            "remove".into(),
            MARKETPLACE_NAME.into(),
        ],
        options,
        runner,
    )
}

#[derive(Debug, Clone)]
pub(crate) struct HostRegistrationReport {
    /// `None` means the host CLI could not determine whether the plugin is registered.
    pub(crate) host_plugin_registered: Option<bool>,
    pub(crate) host_marketplace_registered: bool,
    /// Source Codex reported for its Relay marketplace when the marketplace cannot be loaded.
    pub(crate) host_marketplace_source: Option<PathBuf>,
    /// The registered Relay marketplace was identified but its snapshot could not be loaded.
    pub(crate) host_marketplace_unloadable: bool,
}

impl HostRegistrationReport {
    pub(super) fn ok(&self) -> bool {
        self.host_plugin_registered == Some(true)
            && self.host_marketplace_registered
            && !self.host_marketplace_unloadable
    }

    pub(super) fn host_plugin_may_be_registered(&self) -> bool {
        self.host_plugin_registered != Some(false)
    }

    #[cfg(test)]
    pub(super) fn to_json(&self) -> Value {
        let mut report = json!({
            "ok": self.ok(),
            "host_plugin_registered": self.host_plugin_registered,
            "host_marketplace_registered": self.host_marketplace_registered
        });
        if self.host_marketplace_unloadable {
            report["host_marketplace_unloadable"] = Value::Bool(true);
        }
        report
    }
}

#[cfg(test)]
pub(super) fn validate_host_registration(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<HostRegistrationReport, String> {
    let report = host_registration_report(host, options, runner)?;
    if report.ok() {
        Ok(report)
    } else {
        let mut missing = Vec::new();
        match report.host_plugin_registered {
            Some(false) => missing.push(format!("{PLUGIN_NAME}@{MARKETPLACE_NAME} host plugin")),
            None => missing.push(format!(
                "{PLUGIN_NAME}@{MARKETPLACE_NAME} host plugin registration could not be determined"
            )),
            Some(true) => {}
        }
        if !report.host_marketplace_registered {
            missing.push(format!("{MARKETPLACE_NAME} host marketplace"));
        }
        Err(format!(
            "{} plugin host registration is incomplete: missing {}",
            host.executable(),
            missing.join(", ")
        ))
    }
}

pub(super) fn host_registration_report(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<HostRegistrationReport, String> {
    if options.dry_run {
        return Ok(HostRegistrationReport {
            host_plugin_registered: Some(true),
            host_marketplace_registered: true,
            host_marketplace_source: None,
            host_marketplace_unloadable: false,
        });
    }
    require_host_cli(host, options, runner)?;
    host.registration_report(options, runner)
}

pub(crate) fn claude_registration_report(
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<HostRegistrationReport, String> {
    Ok(HostRegistrationReport {
        host_plugin_registered: Some(claude_plugin_registered(options, runner)?),
        host_marketplace_registered: claude_marketplace_registered(options, runner)?,
        host_marketplace_source: None,
        host_marketplace_unloadable: false,
    })
}

pub(crate) fn codex_registration_report(
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<HostRegistrationReport, String> {
    let host_plugin_registered = match codex_plugin_registered(options, runner) {
        Ok(registered) => registered,
        Err(error) if let Some(source) = dangling_codex_marketplace_source(&error) => {
            return Ok(HostRegistrationReport {
                host_plugin_registered: None,
                host_marketplace_registered: true,
                host_marketplace_source: Some(source),
                host_marketplace_unloadable: true,
            });
        }
        Err(error) => return Err(error),
    };

    Ok(HostRegistrationReport {
        host_plugin_registered: Some(host_plugin_registered),
        host_marketplace_registered: codex_marketplace_registered(options, runner)?,
        host_marketplace_source: None,
        host_marketplace_unloadable: false,
    })
}

fn claude_plugin_registered(
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<bool, String> {
    let output = run_capture_command(
        "claude",
        &["plugin".into(), "list".into(), "--json".into()],
        options,
        runner,
    )?;
    let plugins = parse_json_command_output("claude plugin list --json", output)?;
    Ok(plugins.iter().any(plugin_entry_matches))
}

fn claude_marketplace_registered(
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<bool, String> {
    let output = run_capture_command(
        "claude",
        &[
            "plugin".into(),
            "marketplace".into(),
            "list".into(),
            "--json".into(),
        ],
        options,
        runner,
    )?;
    let marketplaces = parse_json_command_output("claude plugin marketplace list --json", output)?;
    Ok(marketplaces.iter().any(marketplace_entry_matches))
}

fn codex_plugin_registered(
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<bool, String> {
    // Codex `plugin list` has no `--json` flag (unlike Claude Code).
    let output = run_capture_command("codex", &["plugin".into(), "list".into()], options, runner)?;
    let plugin_id = format!("{PLUGIN_NAME}@{MARKETPLACE_NAME}");
    Ok(output
        .stdout
        .lines()
        .any(|line| codex_plugin_line_installed(line, &plugin_id)))
}

fn codex_plugin_line_installed(line: &str, plugin_id: &str) -> bool {
    let mut columns = line.split_whitespace();
    if columns.next() != Some(plugin_id) {
        return false;
    }
    columns
        .next()
        .is_some_and(|status| status.starts_with("installed"))
}

fn codex_marketplace_registered(
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<bool, String> {
    let output = run_capture_command(
        "codex",
        &["plugin".into(), "marketplace".into(), "list".into()],
        options,
        runner,
    )?;
    Ok(output
        .stdout
        .lines()
        .filter_map(|line| line.split_whitespace().next())
        .any(|name| name == MARKETPLACE_NAME))
}

fn dangling_codex_marketplace_source(error: &str) -> Option<PathBuf> {
    let plugin_list_snapshot_error = "failed to load configured marketplace snapshot(s):";
    if !error.contains(plugin_list_snapshot_error) {
        return None;
    }
    let prefix = format!("- `{MARKETPLACE_NAME}` at ");
    let suffix = ": marketplace root does not contain a supported manifest";
    error.lines().find_map(|line| {
        line.strip_prefix(&prefix)
            .and_then(|source| source.strip_suffix(suffix))
            .filter(|source| !source.is_empty())
            .map(PathBuf::from)
    })
}

fn plugin_entry_matches(entry: &Map<String, Value>) -> bool {
    let plugin_id = format!("{PLUGIN_NAME}@{MARKETPLACE_NAME}");
    string_field(entry, "id") == Some(plugin_id.as_str())
        || string_field(entry, "pluginId") == Some(plugin_id.as_str())
        || (string_field(entry, "name") == Some(PLUGIN_NAME)
            && string_field(entry, "marketplaceName") == Some(MARKETPLACE_NAME))
}

fn marketplace_entry_matches(entry: &Map<String, Value>) -> bool {
    string_field(entry, "name") == Some(MARKETPLACE_NAME)
        || string_field(entry, "id") == Some(MARKETPLACE_NAME)
}

fn string_field<'a>(entry: &'a Map<String, Value>, key: &str) -> Option<&'a str> {
    entry.get(key).and_then(Value::as_str)
}

fn parse_json_command_output(
    command: &str,
    output: CommandOutput,
) -> Result<Vec<Map<String, Value>>, String> {
    serde_json::from_str(&output.stdout).map_err(|error| {
        format!("failed to parse `{command}` output as a JSON array of objects: {error}")
    })
}

pub(crate) fn require_relay(
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<PathBuf, String> {
    if options.dry_run {
        return Ok(PathBuf::from(RELAY_COMMAND));
    }
    runner
        .resolve_executable(RELAY_COMMAND)?
        .map(Ok)
        .unwrap_or_else(|| runner.current_executable())
        .map(|path| path.canonicalize().unwrap_or(path))
        .map(crate::process::portable_executable_path)
}

pub(crate) fn validate_relay_hook_forward(
    relay: &Path,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<(), String> {
    if options.dry_run {
        return Ok(());
    }
    let args = ["hook-forward".into(), "--help".into()];
    let status = runner.run_quiet(relay, &args)?;
    if status == 0 {
        Ok(())
    } else {
        Err(format!(
            "{} failed with exit code {status}; installed hooks require `nemo-relay hook-forward` support",
            format_command(&relay.display().to_string(), &args)
        ))
    }
}

pub(crate) fn validate_relay_mcp(
    relay: &Path,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<(), String> {
    if options.dry_run {
        return Ok(());
    }
    let args = ["mcp".into(), "--help".into()];
    let status = runner.run_quiet(relay, &args)?;
    if status == 0 {
        Ok(())
    } else {
        Err(format!(
            "{} failed with exit code {status}; coding-agent plugins require native `nemo-relay mcp` support",
            format_command(&relay.display().to_string(), &args)
        ))
    }
}

pub(crate) fn require_host_cli(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<(), String> {
    if options.dry_run {
        return Ok(());
    }
    let cli = host.executable();
    runner
        .resolve_executable(cli)?
        .map(|_| ())
        .ok_or_else(|| format!("required `{cli}` CLI was not found on PATH"))
}

pub(crate) fn validate_host_version(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<(), String> {
    if options.dry_run {
        return Ok(());
    }
    let output = run_capture_command(host.executable(), &["--version".into()], options, runner)?;
    host.validate_version_output(&output.stdout)
}

pub(super) fn run_command(
    program: &str,
    args: &[String],
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<(), String> {
    if options.dry_run {
        println!("{}", format_command(program, args));
        return Ok(());
    }
    let resolved = runner
        .resolve_executable(program)?
        .ok_or_else(|| format!("required `{program}` executable was not found on PATH"))?;
    run_path_command(&resolved, args, options, runner)
}

pub(super) fn run_path_command(
    program: &Path,
    args: &[String],
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<(), String> {
    if options.dry_run {
        println!("{}", format_command(&program.display().to_string(), args));
        return Ok(());
    }
    let status = runner.run(program, args)?;
    if status == 0 {
        Ok(())
    } else {
        Err(format!(
            "{} failed with exit code {status}",
            format_command(&program.display().to_string(), args)
        ))
    }
}

pub(super) fn run_capture_command(
    program: &str,
    args: &[String],
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<CommandOutput, String> {
    if options.dry_run {
        println!("{}", format_command(program, args));
        // Keep dry-run capture output syntactically valid for future callers that parse stdout.
        return Ok(CommandOutput::success("null\n".into()));
    }
    let resolved = runner
        .resolve_executable(program)?
        .ok_or_else(|| format!("required `{program}` executable was not found on PATH"))?;
    let output = runner.run_capture(&resolved, args)?;
    if output.status == 0 {
        Ok(output)
    } else {
        let stderr = output.stderr.trim();
        let detail = if stderr.is_empty() {
            String::new()
        } else {
            format!(": {stderr}")
        };
        Err(format!(
            "{} failed with exit code {}{detail}",
            format_command(&resolved.display().to_string(), args),
            output.status
        ))
    }
}

pub(super) fn format_command(program: &str, args: &[String]) -> String {
    let mut parts = vec![program.to_string()];
    parts.extend(args.iter().cloned());
    format!(
        "$ {}",
        parts
            .iter()
            .map(|part| crate::process::shell_quote_arg_for_platform(part, cfg!(windows)))
            .collect::<Vec<_>>()
            .join(" ")
    )
}

#[derive(Debug, Clone)]
pub(crate) struct CommandOutput {
    pub(super) status: i32,
    pub(super) stdout: String,
    pub(super) stderr: String,
}

impl CommandOutput {
    pub(super) fn success(stdout: String) -> Self {
        Self {
            status: 0,
            stdout,
            stderr: String::new(),
        }
    }
}

pub(crate) trait CommandRunner {
    fn current_executable(&self) -> Result<PathBuf, String>;
    fn resolve_executable(&self, command: &str) -> Result<Option<PathBuf>, String>;
    fn run(&self, program: &Path, args: &[String]) -> Result<i32, String>;
    fn run_quiet(&self, program: &Path, args: &[String]) -> Result<i32, String>;
    fn run_capture(&self, program: &Path, args: &[String]) -> Result<CommandOutput, String>;
}

pub(crate) struct RealCommandRunner;

impl CommandRunner for RealCommandRunner {
    fn current_executable(&self) -> Result<PathBuf, String> {
        env::current_exe()
            .map_err(|error| format!("failed to resolve current nemo-relay executable: {error}"))
    }

    fn resolve_executable(&self, command: &str) -> Result<Option<PathBuf>, String> {
        Ok(crate::process::resolve_executable(command))
    }

    fn run(&self, program: &Path, args: &[String]) -> Result<i32, String> {
        let status = crate::process::std_command(&command_argv(program, args))
            .status()
            .map_err(|error| format!("failed to run {}: {error}", program.display()))?;
        Ok(status.code().unwrap_or(1))
    }

    fn run_quiet(&self, program: &Path, args: &[String]) -> Result<i32, String> {
        let status = crate::process::std_command(&command_argv(program, args))
            .stdin(std::process::Stdio::null())
            .stdout(std::process::Stdio::null())
            .stderr(std::process::Stdio::null())
            .status()
            .map_err(|error| format!("failed to run {}: {error}", program.display()))?;
        Ok(status.code().unwrap_or(1))
    }

    fn run_capture(&self, program: &Path, args: &[String]) -> Result<CommandOutput, String> {
        let output = crate::process::std_command(&command_argv(program, args))
            .output()
            .map_err(|error| format!("failed to run {}: {error}", program.display()))?;
        Ok(command_output(output))
    }
}

fn command_argv(program: &Path, args: &[String]) -> Vec<String> {
    std::iter::once(program.display().to_string())
        .chain(args.iter().cloned())
        .collect()
}

fn command_output(output: std::process::Output) -> CommandOutput {
    CommandOutput {
        status: output.status.code().unwrap_or(1),
        stdout: String::from_utf8_lossy(&output.stdout).into_owned(),
        stderr: String::from_utf8_lossy(&output.stderr).into_owned(),
    }
}
