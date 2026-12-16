// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use clap::{Parser, Subcommand, ValueEnum};

use super::auth::AuthCommand;
use super::completions::CompletionsCommand;
use super::configure::ConfigCommand;
use super::daemon::DaemonCommand;
use super::doctor::{AgentsCommand, DoctorCommand};
use super::gateway::GatewayCommand;
use super::hook_forward::HookForwardCommand;
use super::install::{InstallCommand, UninstallCommand};
use super::integrations::IntegrationsCommand;
use super::logging::LoggingArgs;
use super::model_pricing::PricingCommand;
use super::openshell_middleware::OpenShellMiddlewareCommand;
use super::plugins::PluginsCommand;
use super::run::{EasyPathCommand, RunCommand};
use super::serve::ServerArgs;
use crate::agents::CodingAgent;

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
#[value(rename_all = "kebab-case")]
pub(crate) enum AgentArg {
    #[value(name = "claude", alias = "claude-code")]
    Claude,
    Codex,
    Pi,
}

impl From<AgentArg> for CodingAgent {
    fn from(value: AgentArg) -> Self {
        match value {
            AgentArg::Claude => Self::ClaudeCode,
            AgentArg::Codex => Self::Codex,
            AgentArg::Pi => Self::Pi,
        }
    }
}

#[derive(Debug, Clone, Parser)]
#[command(name = "nemo-relay")]
#[command(about = "Coding-agent gateway for NeMo Relay observability")]
#[command(version)]
pub(crate) struct Cli {
    #[command(flatten)]
    pub(crate) server: ServerArgs,
    #[command(flatten)]
    pub(super) logging: LoggingArgs,
    /// Enable bounded diagnostic collection at startup (default: false).
    #[arg(long, global = true, env = "NEMO_RELAY_DIAGNOSTICS", num_args = 0..=1, require_equals = true, default_missing_value = "true", value_parser = clap::builder::BoolishValueParser::new())]
    pub(crate) diagnostics: Option<bool>,
    /// Permit authorized whole-context diagnostic reads on the existing listener.
    #[arg(long, global = true, env = "NEMO_RELAY_DIAGNOSTICS_HTTP", num_args = 0..=1, require_equals = true, default_missing_value = "true", value_parser = clap::builder::BoolishValueParser::new())]
    pub(crate) diagnostics_http: Option<bool>,
    /// Write one bounded local snapshot to stderr after command and logging teardown.
    #[arg(long, global = true)]
    pub(crate) diagnostics_final: bool,

    #[command(subcommand)]
    pub(crate) command: Option<Command>,
}

#[derive(Debug, Clone, Subcommand)]
pub(crate) enum Command {
    /// Sign in to the upstream OpenID Connect provider configured in `[upstream.*_oidc]`.
    #[command(
        long_about = "Sign in to the OpenID Connect provider named by `[upstream.openai_oidc]` or \
                      `[upstream.anthropic_oidc]` in a browser by default. Use \
                      `nemo-relay auth login --device` for the device authorization flow. The \
                      sign-in is kept in the per-user NeMo Relay config directory, and the \
                      gateway reads it for each upstream request, refreshing the access token \
                      near expiry.",
        after_help = "Examples:\n  \
                      nemo-relay auth login\n  \
                      nemo-relay --config team.toml auth login --provider anthropic\n  \
                      nemo-relay auth logout"
    )]
    Auth(AuthCommand),
    /// Inspect diagnostics on an existing local gateway; never launches or recovers it.
    Diagnostics(super::runtime_diagnostics::InspectCommand),
    /// Run or connect to the multi-user NeMo Relay daemon.
    Daemon(DaemonCommand),
    /// Run Claude Code with observability (setup on first use)
    #[command(
        long_about = "Run Anthropic's `claude` CLI under an ephemeral NeMo Relay gateway. \
                      Observability (ATIF + OpenInference) is wired in transparently via \
                      ANTHROPIC_BASE_URL. First-time use launches the setup wizard so the \
                      `[agents.claude]` block lands in the XDG user `config.toml` and observation \
                      starts on the next invocation without prompts.",
        after_help = "Examples:\n  \
                      nemo-relay claude\n  \
                      nemo-relay claude -- chat \"refactor the launcher\"\n  \
                      nemo-relay claude -- --resume <session-id>"
    )]
    Claude(EasyPathCommand),
    /// Run Codex with observability (setup on first use)
    #[command(
        long_about = "Run OpenAI's `codex` CLI under an ephemeral NeMo Relay gateway. NeMo Relay \
                      injects a `nemo-relay-openai` provider override so codex points at the \
                      gateway; the gateway then forwards to `--openai-base-url` (defaults to \
                      api.openai.com) with `OPENAI_API_KEY` injected on the codex route (see \
                      NMF-86 — codex's own auth.json JWT is stripped). The supported host version \
                      is validated before launch.",
        after_help = "Examples:\n  \
                      nemo-relay codex\n  \
                      nemo-relay codex -- exec \"fix the bug in foo.rs\"\n  \
                      nemo-relay --openai-base-url https://gateway.example.com/v1 codex"
    )]
    Codex(EasyPathCommand),
    /// Run pi with observability (setup on first use; the extension must already be installed)
    #[command(
        long_about = "Run the `pi` CLI under an ephemeral NeMo Relay gateway. pi has no native \
                      hook-configuration file and its external event stream is observation-only, \
                      so hook calls cannot be injected from outside the process -- they originate \
                      inside the NeMo Relay pi extension. This command loads that extension with \
                      `pi -e <path>` and passes the gateway URL to it through \
                      NEMO_RELAY_PI_GATEWAY_URL. Unlike the Claude Code and Codex shortcuts it is \
                      therefore not install-free: the extension has to be present already, and \
                      the launch error names the install routes when it is not. Run \
                      `nemo-relay doctor pi` to see which path it loads from. Model calls are \
                      routed through the gateway only when the selected model's provider already \
                      targets this gateway's upstream. Tool and turn activity reach Relay \
                      when the gateway is reachable and no other pi extension preempts the \
                      hook: the extension fails open by default, so an unavailable gateway \
                      lets pi carry on unrecorded. \
                      First-time use launches the setup wizard so the `[agents.pi]` block lands \
                      in the XDG user `config.toml`.",
        after_help = "Examples:\n  \
                      nemo-relay pi\n  \
                      nemo-relay pi -- -p \"summarize this repository\"\n  \
                      nemo-relay pi --dry-run"
    )]
    Pi(EasyPathCommand),
    /// Keep a shared Relay gateway ready for an MCP client.
    #[command(
        long_about = "Start or reuse a shared native NeMo Relay gateway for an MCP stdio \
                      connection. The command acquires the gateway immediately, before reading \
                      MCP protocol frames. The gateway binds 127.0.0.1:47632 by default and MCP \
                      initialization completes only after Relay identity and readiness are \
                      verified. Multiple MCP clients share the gateway; it remains available \
                      until its idle timeout after the final client closes. This command \
                      advertises no MCP tools.",
        after_help = "Examples:\n  \
                      nemo-relay mcp\n  \
                      nemo-relay --bind 127.0.0.1:4041 mcp  # explicit standalone/test bind"
    )]
    Mcp,
    /// Manage the persistent shared Relay gateway.
    Gateway(GatewayCommand),
    /// Run Relay checks for OpenShell supervisor HTTP and WebSocket traffic.
    OpenshellMiddleware(OpenShellMiddlewareCommand),
    /// Set up, edit, or inspect CLI configuration.
    Config(ConfigCommand),
    /// Create or edit plugin configuration (writes `plugins.toml`)
    Plugins(PluginsCommand),
    /// Install coding-agent plugins from the local nemo-relay CLI.
    Install(InstallCommand),
    /// Uninstall coding-agent plugins installed by `nemo-relay install`.
    Uninstall(UninstallCommand),
    /// Refresh Relay-managed coding-agent integrations after upgrading Relay.
    Integrations(IntegrationsCommand),
    /// Validate and configure model pricing catalogs.
    ModelPricing(PricingCommand),
    /// Diagnose env, agents, config, observability (use --offline to skip live network probes)
    Doctor(DoctorCommand),
    /// List supported and locally-detected agents (use `--json` for machine output)
    Agents(AgentsCommand),
    /// Print shell completion script (e.g. `nemo-relay completions zsh > ~/.zfunc/_nemo-relay`)
    Completions(CompletionsCommand),
    /// Run an agent deterministically (no wizard; errors if config is missing)
    Run(RunCommand),
    /// Internal: subprocess used by installed hooks to forward events. Not typed by humans.
    #[command(hide = true)]
    HookForward(HookForwardCommand),
}

impl Command {
    pub(crate) fn log_name(&self) -> &'static str {
        match self {
            Self::Auth(_) => "auth",
            Self::Diagnostics(_) => "diagnostics",
            Self::Daemon(_) => "daemon",
            Self::Claude(_) => "claude",
            Self::Codex(_) => "codex",
            Self::Pi(_) => "pi",
            Self::Mcp => "mcp",
            Self::Gateway(_) => "gateway",
            Self::OpenshellMiddleware(_) => "openshell_middleware",
            Self::Config(_) => "config",
            Self::Plugins(_) => "plugins",
            Self::Install(_) => "install",
            Self::Uninstall(_) => "uninstall",
            Self::Integrations(_) => "integrations",
            Self::ModelPricing(_) => "model_pricing",
            Self::Doctor(_) => "doctor",
            Self::Agents(_) => "agents",
            Self::Completions(_) => "completions",
            Self::Run(_) => "run",
            Self::HookForward(_) => "hook_forward",
        }
    }

    /// Administrative and configuration-editing commands must not depend on ambient personal
    /// logging state. This keeps repair and managed deployment workflows deterministic.
    pub(crate) fn skips_logging(&self) -> bool {
        matches!(self, Self::Auth(_) | Self::Config(_) | Self::Diagnostics(_))
            || matches!(self, Self::Gateway(command) if command.is_stop())
            || matches!(self, Self::Plugins(command) if command.is_edit())
            || matches!(self, Self::Doctor(command) if command.managed_bundle.is_some())
            || matches!(self, Self::Daemon(command) if matches!(
                command.command.as_ref(),
                Some(
                    super::daemon::DaemonSubcommand::ManagedBundle(_)
                        | super::daemon::DaemonSubcommand::Token(_)
                )
            ))
            || matches!(self, Self::HookForward(command) if transparent_hook_is_inert(command))
    }
}

fn transparent_hook_is_inert(command: &HookForwardCommand) -> bool {
    !command.transparent_run
        && std::env::var(crate::configuration::TRANSPARENT_RUN_ENV)
            .ok()
            .as_deref()
            == Some("1")
}

impl Cli {
    pub(crate) fn parse_with_sources() -> Self {
        use clap::{CommandFactory, FromArgMatches};
        let matches = Self::command().get_matches();
        let mut cli = Self::from_arg_matches(&matches).unwrap_or_else(|error| error.exit());
        cli.record_setting_sources(&matches);
        cli
    }

    pub(crate) fn record_setting_sources(&mut self, matches: &clap::ArgMatches) {
        use crate::configuration::inspection::{Origin, SERVER_SETTINGS};
        for (id, key, variable) in SERVER_SETTINGS.into_iter().chain([
            (
                "diagnostics",
                "diagnostics.enabled",
                "NEMO_RELAY_DIAGNOSTICS",
            ),
            (
                "diagnostics_http",
                "diagnostics.http_read",
                "NEMO_RELAY_DIAGNOSTICS_HTTP",
            ),
        ]) {
            let origin = match matches.value_source(id) {
                Some(clap::parser::ValueSource::CommandLine) => Origin::Flag {
                    name: format!("--{}", id.replace('_', "-")),
                },
                Some(clap::parser::ValueSource::EnvVariable) => Origin::Environment {
                    variable: variable.into(),
                },
                _ => continue,
            };
            self.server.setting_sources.insert(key.into(), origin);
        }
    }
}
