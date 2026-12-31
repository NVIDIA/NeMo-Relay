// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Command parsing, dispatch, rendering, and exit-code ownership.

mod auth;
mod completions;
mod configure;
mod daemon;
mod doctor;
mod gateway;
mod hook_forward;
mod install;
mod integrations;
mod logging;
mod mcp;
mod model_pricing;
mod openshell_middleware;
mod plugins;
pub(crate) mod root;
mod run;
mod runtime_diagnostics;
mod serve;

use std::process::ExitCode;

#[cfg(test)]
use self::model_pricing::PricingCommand;
#[cfg(test)]
use self::plugins::PluginsCommand;
use self::root::{Cli, Command};
use self::serve::ServerArgs;
use crate::agents::CodingAgent;
use crate::{configuration as runtime_configuration, error, server};

// Runs the async CLI entrypoint and converts any surfaced gateway error into a non-zero process
// exit. Errors are printed once here so subcommands can return structured errors without also
// owning process-level reporting.
pub(crate) async fn run(cli: Cli, bootstrap_shutdown_token: Option<String>) -> ExitCode {
    let ready_file = match cli.command {
        None => cli.server.ready_file.clone(),
        Some(_) => None,
    };
    match dispatch(cli, bootstrap_shutdown_token).await {
        Ok(code) => code,
        Err(error) => {
            let exit_code = if matches!(error, error::CliError::HookDelivery { .. })
                || error.guardrail_rejection_reason().is_some()
            {
                ExitCode::from(2)
            } else {
                ExitCode::FAILURE
            };
            if let Some(ready_file) = ready_file
                && !server::ready_file_published()
                && let Err(report_error) =
                    crate::bootstrap::startup_failure::report(&ready_file, &error)
            {
                print_warning(&report_error);
            }
            eprintln!("{error}");
            exit_code
        }
    }
}

pub(crate) fn runtime_builder(cli: &Cli) -> tokio::runtime::Builder {
    // These clients only coordinate I/O. Blocking transports still use spawn_blocking, and
    // daemon MCP's protocol and control tasks run concurrently on the calling thread.
    match cli.command.as_ref() {
        Some(Command::HookForward(_)) => tokio::runtime::Builder::new_current_thread(),
        Some(Command::Daemon(command))
            if matches!(
                command.command.as_ref(),
                Some(daemon::DaemonSubcommand::Hook(_) | daemon::DaemonSubcommand::Mcp(_))
            ) =>
        {
            tokio::runtime::Builder::new_current_thread()
        }
        _ => tokio::runtime::Builder::new_multi_thread(),
    }
}

// Dispatches CLI subcommands while keeping the no-subcommand path as server mode. `run` inherits
// top-level server flags so transparent launch can share config parsing with daemon startup.
struct LoggingSetup {
    _runtime: Option<nemo_relay_logging::LoggingRuntime>,
    fallback_error: Option<error::CliError>,
}

fn configure_logging(cli: &Cli) -> Result<LoggingSetup, error::CliError> {
    let initialize = match cli.command.as_ref() {
        Some(Command::Gateway(command)) if !command.is_stop() => {
            cli.server.to_runtime().requested_daemon_mode()
                || runtime_configuration::any_config_file_exists()
                || cli.logging.has_explicit_configuration()?
        }
        Some(command) => !command.skips_logging(),
        None => {
            cli.server.to_runtime().requested_daemon_mode()
                || runtime_configuration::any_config_file_exists()
        }
    };
    if !initialize {
        return Ok(LoggingSetup {
            _runtime: None,
            fallback_error: None,
        });
    }

    let (config, fallback_error) = resolve_command_logging_config(cli)?;
    // A persistent Claude hook can owe the host a stdout decision before it drains stderr.
    let claude_hook = matches!(&cli.command, Some(Command::HookForward(hook))
        if hook.agent == root::AgentArg::Claude && !hook.transparent_run && hook.hook_config.is_none());
    let runtime = match crate::runtime_diagnostics::runtime() {
        Some(runtime) if claude_hook => {
            nemo_relay_logging::LoggingRuntime::configure_for_hook(config, &runtime.context)?
        }
        Some(runtime) => nemo_relay_logging::LoggingRuntime::configure_with_diagnostics(
            config,
            &runtime.context,
        )?,
        None => nemo_relay_logging::LoggingRuntime::configure(config)?,
    };
    if let Some(error) = fallback_error.as_ref() {
        log::warn!(
            target: "nemo_relay.cli",
            event = "doctor_logging_fallback",
            error_kind = error.log_kind();
            "Doctor fell back to default logging after resolution failure"
        );
    }
    Ok(LoggingSetup {
        _runtime: Some(runtime),
        fallback_error,
    })
}

/// Resolves command-specific logging before the process-wide logger is installed.
fn resolve_command_logging_config(
    cli: &Cli,
) -> Result<(nemo_relay_logging::LoggingConfig, Option<error::CliError>), error::CliError> {
    let mut fallback_error = None;
    let config = if let Some(prepared) = &cli.server.prepared {
        let (system, prefix) = prepared.system_logging_policy();
        cli.logging
            .resolve_with_system(|| prepared.logging(), &system, prefix)
    } else {
        match cli.command.as_ref() {
            // Persistent integration maintenance uses saved integration state, not Relay runtime
            // configuration. Preserve direct logging settings while avoiding ambient config discovery
            // that could block cleanup or an upgrade refresh.
            Some(Command::Uninstall(_) | Command::Integrations(_)) => {
                cli.logging.resolve_without_ambient_config()
            }
            Some(Command::Gateway(command)) if command.is_stop() => {
                cli.logging.resolve_without_ambient_config()
            }
            Some(Command::Mcp) => cli.logging.resolve(None),
            Some(Command::Daemon(command))
                if matches!(
                    command.command.as_ref(),
                    Some(daemon::DaemonSubcommand::Mcp(_) | daemon::DaemonSubcommand::Hook(_))
                ) =>
            {
                cli.logging.resolve_without_ambient_config()
            }
            Some(Command::Daemon(command)) if command.command.is_none() => {
                cli.logging.resolve_daemon(cli.server.config.as_deref())
            }
            Some(Command::Run(command)) => cli
                .logging
                .resolve(command.config.as_deref().or(cli.server.config.as_deref())),
            _ => cli.logging.resolve(cli.server.config.as_deref()),
        }
    };
    let config = match config {
        Ok(config) => config,
        Err(error) if matches!(cli.command.as_ref(), Some(Command::Doctor(_))) => {
            fallback_error = Some(error);
            nemo_relay_logging::LoggingConfig::default()
        }
        Err(error) => return Err(error),
    };
    Ok((config, fallback_error))
}

async fn dispatch(
    mut cli: Cli,
    bootstrap_shutdown_token: Option<String>,
) -> Result<ExitCode, error::CliError> {
    let command_name = cli
        .command
        .as_ref()
        .map(Command::log_name)
        .unwrap_or("default");

    let diagnostic_setup = match prepare_diagnostics(&mut cli) {
        Ok(installed) => installed,
        Err(error) => {
            capture_startup_configuration_failure(&cli, &error);
            render_final_diagnostics(cli.diagnostics_final);
            return Err(error);
        }
    };
    let logging = match configure_logging(&cli) {
        Ok(logging) => logging,
        Err(error) => {
            record_command_failure(&error);
            render_final_diagnostics(cli.diagnostics_final);
            return Err(error);
        }
    };

    log::info!(
        target: "nemo_relay.cli",
        event = "command_started",
        command = command_name;
        "CLI command started"
    );

    let command = cli.command.take();
    let result = match command {
        Some(command) => {
            run_command(
                command,
                &cli,
                logging.fallback_error.as_ref(),
                bootstrap_shutdown_token,
            )
            .await
        }
        None => run_default(&cli.server, bootstrap_shutdown_token).await,
    };
    match &result {
        Ok(code) if *code == ExitCode::SUCCESS => log::info!(
            target: "nemo_relay.cli",
            event = "command_completed",
            command = command_name,
            outcome = "success";
            "CLI command completed"
        ),
        Ok(_) => log::warn!(
            target: "nemo_relay.cli",
            event = "command_completed",
            command = command_name,
            outcome = "nonzero_exit";
            "CLI command completed with a non-zero exit status"
        ),
        Err(error) if error.guardrail_rejection_reason().is_some() => log::warn!(
            target: "nemo_relay.cli",
            event = "command_rejected",
            command = command_name,
            error_kind = error.log_kind();
            "CLI command was rejected by policy"
        ),
        Err(error) if command_name == "mcp" => log::error!(
            target: "nemo_relay.cli",
            event = "command_failed",
            command = command_name,
            error_kind = error.log_kind(),
            failure_reason = error
                .mcp_failure_reason()
                .unwrap_or(error::McpFailureReason::UnknownMcpFailure)
                .as_str();
            "CLI command failed"
        ),
        Err(error) => log::error!(
            target: "nemo_relay.cli",
            event = "command_failed",
            command = command_name,
            error_kind = error.log_kind();
            "CLI command failed"
        ),
    }
    if diagnostic_setup {
        use crate::runtime_diagnostics::{self as diag, CliErrorClassifier, Operation};
        use nemo_relay_diagnostics::*;
        let classification = match &result {
            Ok(code) if *code == ExitCode::SUCCESS => {
                Classification::success(SuccessCode::CliCommandCompleted)
            }
            Ok(_) => Classification::notice(NoticeCode::CliNonzeroExit),
            Err(error) if error.guardrail_rejection_reason().is_some() => {
                Classification::notice(NoticeCode::CliPolicyRejected)
            }
            Err(error) => CliErrorClassifier(CliFailureCode::Command).classify(error),
        };
        diag::record(Operation::Command, classification);
    }
    drop(logging); // Detach projections and drain sinks before an explicitly requested final read.
    render_final_diagnostics(cli.diagnostics_final);
    result
}

fn record_command_failure(error: &error::CliError) {
    use crate::runtime_diagnostics::{self as diag, CliErrorClassifier, Operation};
    use nemo_relay_diagnostics::{CliFailureCode, DiagnosticClassifier};
    diag::record(
        Operation::Command,
        CliErrorClassifier(CliFailureCode::Command).classify(error),
    );
}

// Recover only the explicitly selected collection policy after normal setup fails.
// No observations are recorded before readable system policy has been applied.
fn capture_startup_configuration_failure(cli: &Cli, error: &error::CliError) {
    if !cli.diagnostics_final {
        return;
    }
    let managed_worker = matches!(&cli.command, Some(Command::Daemon(command)) if matches!(command.command, Some(daemon::DaemonSubcommand::Worker(_))));
    let mut config = runtime_configuration::RuntimeDiagnosticsConfig {
        enabled: !managed_worker && cli.diagnostics == Some(true),
        ..Default::default()
    };
    let policy = runtime_configuration::direct_system_config().and_then(|system| {
        runtime_configuration::apply_system_diagnostics(&mut config, &system)?;
        config.validate()
    });
    if policy.is_err() || !config.enabled {
        return;
    }
    // This is a failed startup, so HTTP reads and daemon collection stay unavailable.
    config.http_read = false;
    if crate::runtime_diagnostics::install_role(config, diagnostic_role(cli), Default::default())
        .is_err()
    {
        return;
    }
    use crate::runtime_diagnostics::{self as diag, CliErrorClassifier, Operation};
    use nemo_relay_diagnostics::{CliFailureCode, DiagnosticClassifier};
    diag::record(
        Operation::Configuration,
        CliErrorClassifier(CliFailureCode::Configuration).classify(error),
    );
    record_command_failure(error);
}

fn diagnostic_role(cli: &Cli) -> &'static str {
    match cli.command.as_ref() {
        Some(Command::Daemon(command)) if command.command.is_none() => "daemon_broker",
        Some(Command::Daemon(command))
            if matches!(command.command, Some(daemon::DaemonSubcommand::Worker(_))) =>
        {
            "daemon_worker"
        }
        _ => "cli",
    }
}

fn render_final_diagnostics(requested: bool) {
    if !requested {
        return;
    }
    use std::io::Write;
    if let Some(runtime) = crate::runtime_diagnostics::runtime() {
        match runtime.context.snapshot(&Default::default()) {
            Ok(page) => {
                let mut stderr = std::io::stderr().lock();
                let _ = stderr.write_all(page.as_bytes());
                let _ = stderr.write_all(b"\n");
            }
            Err(error) => eprintln!("Diagnostic inspection unavailable: {error}"),
        }
    } else {
        eprintln!(
            "Diagnostic inspection unavailable: startup diagnostics is disabled or could not be configured"
        );
    }
}

fn prepare_diagnostics(cli: &mut Cli) -> Result<bool, error::CliError> {
    let Some(config) = prepare_diagnostic_configuration(cli)? else {
        return Ok(false);
    };
    let role = diagnostic_role(cli);
    let collector = cli
        .server
        .prepared
        .as_ref()
        .map(|p| p.collector.clone())
        .unwrap_or_default();
    crate::runtime_diagnostics::install_role(config, role, collector)?;
    Ok(true)
}

fn prepare_diagnostic_configuration(
    cli: &mut Cli,
) -> Result<Option<runtime_configuration::RuntimeDiagnosticsConfig>, error::CliError> {
    let daemon_helper = matches!(&cli.command, Some(Command::Daemon(command)) if matches!(command.command,
        Some(daemon::DaemonSubcommand::Mcp(_) | daemon::DaemonSubcommand::Hook(_) | daemon::DaemonSubcommand::ManagedBundle(_) | daemon::DaemonSubcommand::Token(_) | daemon::DaemonSubcommand::TlsCertificate)));
    let managed_worker = matches!(&cli.command, Some(Command::Daemon(command)) if matches!(command.command, Some(daemon::DaemonSubcommand::Worker(_))));
    let no_ambient = daemon_helper
        || cli.command.as_ref().is_some_and(|c| c.skips_logging())
        || matches!(
            cli.command,
            Some(Command::Uninstall(_) | Command::Integrations(_))
        );
    let mut selected = runtime_configuration::RuntimeDiagnosticsConfig::default();
    let setup_pending = matches!(&cli.command, Some(Command::Claude(command) | Command::Codex(command) | Command::Pi(command)) if !command.dry_run)
        && cli.server.config.is_none()
        && !runtime_configuration::any_config_file_exists();
    if !no_ambient && !setup_pending {
        let prepared = prepare_startup_inputs(cli, managed_worker);
        match prepared {
            Ok(prepared) => {
                selected = prepared.diagnostics.clone();
                cli.server.prepared = Some(std::sync::Arc::new(prepared));
            }
            // Preserve the doctor's existing error/fallback report path.
            Err(_) if matches!(cli.command, Some(Command::Doctor(_))) => return Ok(None),
            Err(error) => return Err(error),
        }
    }
    if !managed_worker && let Some(enabled) = cli.diagnostics {
        selected.enabled = enabled;
    }
    if !managed_worker && let Some(http_read) = cli.diagnostics_http {
        selected.http_read = http_read;
    }
    let policy = (|| {
        if let Some(prepared) = &cli.server.prepared {
            prepared.enforce_system_diagnostics(&mut selected)?;
        } else {
            runtime_configuration::apply_system_diagnostics(
                &mut selected,
                &runtime_configuration::direct_system_config()?,
            )?;
        }
        selected.validate()
    })();
    if let Err(error) = policy {
        if no_ambient {
            return Ok(Some(
                runtime_configuration::RuntimeDiagnosticsConfig::default(),
            ));
        }
        if matches!(cli.command, Some(Command::Doctor(_))) {
            cli.server.prepared = None;
            return Ok(None);
        }
        return Err(error);
    }
    Ok(Some(selected))
}

fn prepare_startup_inputs(
    cli: &Cli,
    managed_worker: bool,
) -> Result<runtime_configuration::PreparedConfig, error::CliError> {
    let explicit = match &cli.command {
        Some(Command::Run(command)) => command.config.as_deref().or(cli.server.config.as_deref()),
        Some(Command::Mcp) => None,
        _ => cli.server.config.as_deref(),
    };
    let mut prepared = if managed_worker {
        runtime_configuration::PreparedConfig::load_managed_worker()
    } else if matches!(&cli.command, Some(Command::Daemon(command)) if command.command.is_none()) {
        runtime_configuration::PreparedConfig::load_daemon(explicit)
    } else {
        runtime_configuration::PreparedConfig::load(explicit)
    }?;
    if cli.logging.has_file_selection() {
        prepared.use_separate_logging_file();
    }
    Ok(prepared)
}

fn print_warning(warning: &str) {
    eprintln!("Warning: {warning}");
}

async fn run_command(
    command: Command,
    cli: &Cli,
    logging_fallback_error: Option<&error::CliError>,
    bootstrap_shutdown_token: Option<String>,
) -> Result<ExitCode, error::CliError> {
    let server = &cli.server;
    match command {
        Command::Diagnostics(command) => runtime_diagnostics::inspect(command).await,
        Command::Auth(command) => auth::execute(command, server).await,
        Command::Daemon(command) => daemon::execute(command, server).await,
        Command::HookForward(command) => {
            hook_forward::execute(command).await?;
            Ok(ExitCode::SUCCESS)
        }
        Command::Install(command) => install::install(command),
        Command::Uninstall(command) => install::uninstall(command),
        Command::Integrations(command) => integrations::execute(command),
        Command::Run(command) => run::execute(command, server).await,
        Command::Claude(command) => run::easy_path(CodingAgent::ClaudeCode, command, server).await,
        Command::Codex(command) => run::easy_path(CodingAgent::Codex, command, server).await,
        Command::Pi(command) => run::easy_path(CodingAgent::Pi, command, server).await,
        Command::Mcp => mcp::execute(server).await,
        Command::Gateway(command) => {
            gateway::execute(command, server, bootstrap_shutdown_token).await
        }
        Command::Serve(command) => match command.service {
            serve::ServiceCommand::Openshell(command) => {
                openshell_middleware::execute(command, server).await
            }
        },
        Command::Config(command) => configure::execute(command, cli).await,
        Command::Plugins(command) => plugins::execute(command, server),
        Command::ModelPricing(command) => model_pricing::execute(command),
        Command::Doctor(command) => doctor::execute(command, server, logging_fallback_error).await,
        Command::Agents(command) => crate::doctor::run_agents(command.json).await,
        Command::Completions(command) => completions::execute(command),
    }
}

#[cfg(test)]
fn generate_completions_to(
    shell: Option<clap_complete::Shell>,
    writer: &mut dyn std::io::Write,
) -> Result<(), error::CliError> {
    completions::generate_to(shell, writer)
}

async fn run_default(
    server_args: &ServerArgs,
    bootstrap_shutdown_token: Option<String>,
) -> Result<ExitCode, error::CliError> {
    let runtime_args = server_args.to_runtime();
    // Bare `nemo-relay` with no subcommand:
    // - If the user passed any daemon-specific flag (`--bind`, upstream URLs, ATIF dir,
    //   OpenInference endpoint), they obviously want the long-running gateway daemon —
    //   keep that path so existing scripts that explicitly invoke daemon mode stay
    //   compatible.
    // - Otherwise — no flags, no subcommand — use the first-run path only when no config
    //   exists. Once configured, bare `nemo-relay` becomes a quick health check; explicit
    //   `nemo-relay config` remains the reconfiguration path.
    if runtime_args.requested_daemon_mode() {
        serve_gateway(server_args, bootstrap_shutdown_token).await
    } else if runtime_configuration::any_config_file_exists() {
        crate::doctor::run_doctor(
            None,
            false,
            crate::doctor::DoctorProbeMode::Live,
            &runtime_args,
            None,
            None,
        )
        .await
    } else {
        configure::run(None, None).await?;
        Ok(ExitCode::SUCCESS)
    }
}

/// Resolves and serves the configured gateway until it shuts down.
async fn serve_gateway(
    server_args: &ServerArgs,
    bootstrap_shutdown_token: Option<String>,
) -> Result<ExitCode, error::CliError> {
    let runtime_args = server_args.to_runtime();
    let resolved = runtime_configuration::resolve_server_config(&runtime_args)?;
    let explicit_plugin_config = crate::configuration::explicit_plugin_config_path(
        runtime_args.config.as_ref(),
        runtime_args.plugin_config_path.as_ref(),
    );
    let dynamic_plugins = crate::plugins::lifecycle::active_dynamic_plugin_components(
        explicit_plugin_config.as_ref(),
        &resolved,
    )?;
    let managed_bootstrap = runtime_configuration::managed_bootstrap_identity(
        &runtime_args,
        &resolved,
        &dynamic_plugins,
    )?;
    server::serve_with_dynamic(
        resolved.gateway,
        dynamic_plugins,
        managed_bootstrap,
        runtime_args.ready_file.as_deref(),
        bootstrap_shutdown_token,
    )
    .await?;
    Ok(ExitCode::SUCCESS)
}

#[cfg(test)]
fn run_plugins(command: PluginsCommand, server: &ServerArgs) -> Result<ExitCode, error::CliError> {
    plugins::execute(command, server)
}

#[cfg(test)]
fn run_pricing(command: PricingCommand) -> Result<ExitCode, error::CliError> {
    model_pricing::execute(command)
}

#[cfg(test)]
#[path = "../../tests/coverage/commands/main_tests.rs"]
mod tests;

#[cfg(test)]
#[path = "../../tests/coverage/commands/runtime_diagnostic_tests.rs"]
mod runtime_diagnostic_tests;
