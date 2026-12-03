// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::path::PathBuf;
use std::process::ExitCode;

use clap::Args;
use serde_json::{Value, json};

use super::install::InstallTarget;
use super::root::AgentArg;
use crate::doctor::DoctorProbeMode;
use crate::error::CliError;

#[derive(Debug, Clone, Args)]
pub(crate) struct DoctorCommand {
    #[arg(value_enum, conflicts_with = "plugin")]
    pub(crate) agent: Option<AgentArg>,
    #[arg(long, value_enum)]
    pub(crate) plugin: Option<InstallTarget>,
    #[arg(long, requires = "plugin")]
    pub(crate) install_dir: Option<PathBuf>,
    /// Validate only an administrator-managed daemon bundle and its managed environment.
    #[arg(
        long,
        requires = "managed_bundle_sha256",
        conflicts_with_all = ["agent", "plugin", "install_dir", "offline"]
    )]
    pub(crate) managed_bundle: Option<PathBuf>,
    /// Trusted canonical bundle SHA-256 emitted when the managed bundle was created.
    ///
    /// This value must be provisioned separately by an administrator. Digest values stored inside
    /// the bundle are never used as its trust root.
    #[arg(long, requires = "managed_bundle")]
    pub(crate) managed_bundle_sha256: Option<crate::daemon::managed::ManagedBundleDigest>,
    /// Daemon URL, including scheme, host, and port, for daemon and worker checks.
    #[arg(long, conflicts_with_all = ["plugin", "managed_bundle"], value_parser = parse_daemon_address)]
    pub(crate) daemon_address: Option<String>,
    #[arg(long)]
    pub(crate) json: bool,
    #[arg(
        long,
        help = "Validate configuration and endpoint syntax without running live network probes"
    )]
    pub(crate) offline: bool,
}

#[derive(Debug, Clone, Args)]
pub(crate) struct AgentsCommand {
    #[arg(long)]
    pub(crate) json: bool,
}

pub(super) async fn execute(
    command: DoctorCommand,
    server: &super::serve::ServerArgs,
    logging_fallback_error: Option<&CliError>,
) -> Result<ExitCode, CliError> {
    if let Some(bundle) = command.managed_bundle {
        let expected_sha256 = command
            .managed_bundle_sha256
            .expect("clap requires a managed bundle SHA-256");
        return crate::doctor::run_managed_bundle_doctor(&bundle, &expected_sha256, command.json);
    }
    let probe_mode = DoctorProbeMode::from_offline_flag(command.offline);
    if let Some(plugin) = command.plugin {
        return execute_plugin_doctor(plugin, command.install_dir, command.json, probe_mode);
    }
    let gateway_overrides = server.to_runtime();
    crate::doctor::run_doctor(
        command.agent.map(Into::into),
        command.json,
        probe_mode,
        &gateway_overrides,
        logging_fallback_error,
        command.daemon_address.as_deref(),
    )
    .await
}

fn execute_plugin_doctor(
    plugin: InstallTarget,
    install_dir: Option<PathBuf>,
    json: bool,
    probe_mode: DoctorProbeMode,
) -> Result<ExitCode, CliError> {
    let candidates = plugin.agents();
    let agents = if plugin.is_all() {
        crate::agents::installed_integrations(&candidates, install_dir.as_deref(), false)
    } else {
        candidates
    };
    // `--plugin` asks about marketplace plugin state, and pi has none -- the whole surface
    // below is `unreachable!()` for it. `--plugin all` cannot land here because
    // `installed_integrations` excludes pi; only an explicit `--plugin pi` can, and it did,
    // panicking whether or not anything was installed.
    if agents.contains(&crate::agents::CodingAgent::Pi) {
        return Err(CliError::Install(
            "pi has no marketplace plugin to diagnose: `nemo-relay install pi` writes an \
             extension into pi's own auto-discovery directory rather than a Relay-managed \
             plugin. Run `nemo-relay doctor pi` instead, which reports the extension's load \
             path, whether pi will trust it, and whether it is up to date"
                .into(),
        ));
    }
    if agents.is_empty() {
        return Err(CliError::Install(
            "no installed Claude Code or Codex integration state was found".into(),
        ));
    }
    let options = crate::installation::marketplace::plugin_doctor_options(install_dir);
    if !json {
        for agent in agents {
            crate::agents::doctor_integration(agent, &options, probe_mode)?;
        }
        return Ok(ExitCode::SUCCESS);
    }
    print_plugin_doctor_json(&agents, &options, probe_mode)
}

fn print_plugin_doctor_json(
    agents: &[crate::agents::CodingAgent],
    options: &crate::installation::marketplace::state::PluginInstallOptions,
    probe_mode: DoctorProbeMode,
) -> Result<ExitCode, CliError> {
    let reports = agents
        .iter()
        .copied()
        .map(|agent| crate::agents::doctor_integration_report(agent, options, probe_mode))
        .collect::<Vec<_>>();
    let ready = reports
        .iter()
        .all(|report| report.get("ok").and_then(Value::as_bool) == Some(true));
    let output = if reports.len() > 1 {
        json!({ "schema_version": 1, "plugins": reports })
    } else {
        with_schema(reports.into_iter().next().expect("reports is not empty"))
    };
    println!(
        "{}",
        serde_json::to_string_pretty(&output)
            .map_err(|error| CliError::Install(error.to_string()))?
    );
    Ok(if ready {
        ExitCode::SUCCESS
    } else {
        ExitCode::FAILURE
    })
}

fn with_schema(mut value: Value) -> Value {
    if let Some(object) = value.as_object_mut() {
        object.insert("schema_version".into(), json!(1));
    }
    value
}

fn parse_daemon_address(value: &str) -> Result<String, String> {
    crate::daemon::common::address::daemon_url(value)
        .map(|_| value.to_owned())
        .map_err(|error| error.to_string())
}
