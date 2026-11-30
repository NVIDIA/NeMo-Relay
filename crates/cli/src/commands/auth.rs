// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! `nemo-relay auth`: sign in to the provider named by `[upstream.<provider>_oidc]`.

use std::path::Path;
use std::process::ExitCode;

use clap::{Args, Subcommand, ValueEnum};

use super::serve::ServerArgs;
use crate::configuration::GatewayConfig;
use crate::error::CliError;
use crate::oidc::{BrowserApproval, LoginMethod, OidcSource};

#[derive(Debug, Clone, Args)]
pub(crate) struct AuthCommand {
    #[command(subcommand)]
    pub(crate) command: AuthSubcommand,
}

#[derive(Debug, Clone, Subcommand)]
pub(crate) enum AuthSubcommand {
    /// Sign in to the configured OpenID Connect provider in a browser.
    Login(LoginArgs),
    /// Print a current access token, refreshing it near expiry. For scripts; the gateway reads
    /// the sign-in itself.
    Token(ProviderArgs),
    /// Remove the stored sign-in. The next upstream request no longer uses it.
    Logout(ProviderArgs),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, ValueEnum)]
pub(crate) enum ProviderArg {
    Openai,
    Anthropic,
}

#[derive(Debug, Clone, Default, Args)]
pub(crate) struct LoginArgs {
    #[command(flatten)]
    pub(crate) provider: ProviderArgs,
    /// Print the sign-in address instead of opening a browser.
    #[arg(long, conflicts_with = "device")]
    pub(crate) no_browser: bool,
    /// Loopback port for the browser redirect, for example one forwarded over SSH. A free port
    /// is picked by default.
    #[arg(long, default_value_t = 0, conflicts_with = "device")]
    pub(crate) callback_port: u16,
    /// Sign in with a code entered on the issuer's own page (OAuth device authorization) instead
    /// of the browser redirect.
    #[arg(long)]
    pub(crate) device: bool,
}

/// Without flags, the provider comes from `[upstream.openai_oidc]` or
/// `[upstream.anthropic_oidc]` in the effective configuration, including `--config`.
#[derive(Debug, Clone, Default, Args)]
pub(crate) struct ProviderArgs {
    /// Which configured provider to use when both have an `oidc` section.
    #[arg(long, value_enum)]
    pub(crate) provider: Option<ProviderArg>,
    /// OpenID Connect issuer URL, instead of the configured one.
    #[arg(long, requires = "client_id")]
    pub(crate) issuer: Option<String>,
    /// OAuth client identifier, instead of the configured one.
    #[arg(long, requires = "issuer")]
    pub(crate) client_id: Option<String>,
    /// Space-separated scopes for `login`, instead of the configured ones.
    #[arg(long)]
    pub(crate) scope: Option<String>,
}

pub(super) async fn execute(
    command: AuthCommand,
    server: &ServerArgs,
) -> Result<ExitCode, CliError> {
    let dir = crate::oidc::sessions_dir()?;
    let load = || configured(server);
    match command.command {
        AuthSubcommand::Login(args) => login(&dir, args, load).await?,
        AuthSubcommand::Token(args) => print_token(&dir, select_source(args, load)?).await?,
        AuthSubcommand::Logout(args) => logout(&dir, select_source(args, load)?).await?,
    }
    Ok(ExitCode::SUCCESS)
}

async fn login(
    dir: &Path,
    args: LoginArgs,
    load: impl FnOnce() -> Result<GatewayConfig, CliError>,
) -> Result<(), CliError> {
    let source = select_source(args.provider, load)?;
    let method = if args.device {
        LoginMethod::Device
    } else {
        LoginMethod::Browser(BrowserApproval::interactive(
            !args.no_browser,
            args.callback_port,
        ))
    };
    crate::oidc::login(dir, &source, method, |prompt| println!("{prompt}")).await?;
    println!("Signed in to {}.", source.issuer);
    Ok(())
}

async fn print_token(dir: &Path, source: OidcSource) -> Result<(), CliError> {
    let token = crate::oidc::current_token(dir, &source, &crate::oidc::now_secs).await?;
    println!("{token}");
    Ok(())
}

/// Removes the stored sign-in, revokes its tokens at the issuer and prints the result.
async fn logout(dir: &Path, source: OidcSource) -> Result<(), CliError> {
    let outcome = crate::oidc::logout(dir, &source).await?;
    println!("{}", logout_message(&source, &outcome));
    Ok(())
}

/// The line `auth logout` prints: what Relay removed, and which tokens stay valid at the issuer.
fn logout_message(source: &OidcSource, outcome: &crate::oidc::Logout) -> String {
    use crate::oidc::{Logout, Revocation};
    let issuer = &source.issuer;
    let selection = format!(
        "{issuer} with client {:?} and scope {:?}",
        source.client_id, source.scope
    );
    match outcome {
        Logout::NotSignedIn => format!(
            "No sign-in is stored for {selection}. Use the same --scope value used for login."
        ),
        Logout::Removed(Revocation::Revoked) => {
            format!("Removed the sign-in for {selection}. The issuer revoked its tokens.")
        }
        Logout::Removed(Revocation::RefreshTokenOnly(detail)) => format!(
            "Removed the sign-in for {selection}. {issuer} revoked the refresh token but not the access token ({detail}), so the access token stays valid until it expires."
        ),
        Logout::Removed(Revocation::AccessTokenOnly(detail)) => format!(
            "Removed the sign-in for {selection}. {issuer} revoked the access token but not the refresh token ({detail}), so the refresh token stays valid until it expires."
        ),
        Logout::Removed(Revocation::NotOffered) => format!(
            "Removed the sign-in for {selection}. {issuer} offers no token revocation, so its tokens stay valid until they expire."
        ),
        Logout::Removed(Revocation::Failed(detail)) => format!(
            "Removed the sign-in for {selection}. {issuer} did not revoke its tokens ({detail}), so they stay valid until they expire."
        ),
    }
}

/// The effective configuration, including the user layer that `--config` replaces.
fn configured(server: &ServerArgs) -> Result<GatewayConfig, CliError> {
    crate::configuration::resolve_daemon_config(&server.to_runtime()).map(|config| config.gateway)
}

/// Explicit `--issuer` and `--client-id` win; otherwise the configuration names the provider.
fn select_source(
    args: ProviderArgs,
    load: impl FnOnce() -> Result<GatewayConfig, CliError>,
) -> Result<OidcSource, CliError> {
    select_source_with_warning(args, load, |warning| eprintln!("Warning: {warning}"))
}

fn select_source_with_warning(
    args: ProviderArgs,
    load: impl FnOnce() -> Result<GatewayConfig, CliError>,
    mut report_warning: impl FnMut(&str),
) -> Result<OidcSource, CliError> {
    if let (Some(issuer), Some(client_id)) = (&args.issuer, &args.client_id) {
        return Ok(OidcSource::new(issuer, client_id, args.scope.as_deref()));
    }
    let config = load()?;
    let mut source = match (args.provider, &config.openai_oidc, &config.anthropic_oidc) {
        (Some(ProviderArg::Openai), Some(source), _)
        | (Some(ProviderArg::Anthropic), _, Some(source))
        | (None, Some(source), None)
        | (None, None, Some(source)) => source.clone(),
        (None, Some(openai), Some(anthropic)) if openai == anthropic => openai.clone(),
        (None, Some(_), Some(_)) => {
            return Err(CliError::Config(
                "both [upstream.openai_oidc] and [upstream.anthropic_oidc] are configured; pass --provider openai or --provider anthropic".into(),
            ));
        }
        (provider, _, _) => {
            let warnings: Vec<_> = [(ProviderArg::Openai, false), (ProviderArg::Anthropic, true)]
                .into_iter()
                .filter(|(candidate, _)| provider.is_none_or(|selected| selected == *candidate))
                .filter_map(|(_, anthropic)| {
                    crate::upstream_auth::ignored_oidc_warning(&config, anthropic)
                })
                .collect();
            if !warnings.is_empty() {
                return Err(CliError::Config(warnings.join(". ")));
            }
            let section = match provider {
                Some(ProviderArg::Anthropic) => "[upstream.anthropic_oidc]",
                Some(ProviderArg::Openai) => "[upstream.openai_oidc]",
                None => "[upstream.openai_oidc] or [upstream.anthropic_oidc]",
            };
            return Err(CliError::Config(format!(
                "no {section} is configured; add one, or pass --issuer and --client-id"
            )));
        }
    };
    if let Some(scope) = args.scope {
        if scope != source.scope {
            report_warning(&format!(
                "--scope {scope:?} differs from configured scope {:?}. The gateway, doctor, and auth commands without --scope use the configured scope. Use --scope {scope:?} with auth token and auth logout to select this sign-in.",
                source.scope
            ));
        }
        source.scope = scope;
    }
    Ok(source)
}

#[cfg(test)]
#[path = "../../tests/coverage/commands/auth_tests.rs"]
mod tests;
