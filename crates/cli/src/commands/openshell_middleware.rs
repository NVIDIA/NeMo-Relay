// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CLI configuration and lifecycle for the Relay OpenShell service.

use std::{net::SocketAddr, process::ExitCode};

use clap::Args;

use super::serve::ServerArgs;
use crate::{
    configuration::{
        self, OpenShellLegacyInput, OpenShellLegacyRequestCheck, OpenShellMiddlewareConfig,
        OpenShellRequestCheck,
    },
    error::CliError,
    plugins::lifecycle,
    server,
};

#[derive(Debug, Clone, Args)]
pub(crate) struct OpenShellMiddlewareCommand {
    /// Address for the local middleware listener.
    #[arg(long, default_value = "127.0.0.1:50051")]
    bind: SocketAddr,
    /// Name passed to register_llm_request_intercept by the enabled Relay plugin.
    #[arg(long, conflicts_with = "http_request_check")]
    check: Option<String>,
    /// Run the model request check on provider JSON instead of a decoded request.
    #[arg(long, requires = "check")]
    raw_json: bool,
    /// Name of a Relay check for eligible raw HTTP requests.
    #[arg(long)]
    http_request_check: Option<String>,
    /// Name of a Relay check for eligible HTTP responses.
    #[arg(long)]
    http_response_check: Option<String>,
    /// Name of a Relay check for WebSocket upgrades and outbound text.
    #[arg(long)]
    websocket_check: Option<String>,
}

pub(super) async fn execute(
    command: OpenShellMiddlewareCommand,
    server_args: &ServerArgs,
) -> Result<ExitCode, CliError> {
    if !command.bind.ip().is_loopback() {
        return Err(CliError::Config(
            "OpenShell middleware requires a loopback bind address".to_string(),
        ));
    }

    let runtime_args = server_args.to_runtime();
    let config = configuration::resolve_server_config(&runtime_args)?;
    let checks = command.checks(config.openshell_middleware.clone())?;
    let explicit_plugin_config = configuration::explicit_plugin_config_path(
        runtime_args.config.as_ref(),
        runtime_args.plugin_config_path.as_ref(),
    );
    let plugins =
        lifecycle::active_dynamic_plugin_components(explicit_plugin_config.as_ref(), &config)?;
    let activation = server::initialize_plugin_host(config.gateway.plugin_config, plugins)
        .await?
        .ok_or_else(|| CliError::Config("no Relay plugins are configured".into()))?;
    let mut service = match nemo_relay_openshell::start(command.bind, checks).await {
        Ok(service) => service,
        Err(error) => {
            if let Err(cleanup_error) = activation.clear() {
                return Err(CliError::Config(format!("{error}; {cleanup_error}")));
            }
            return Err(CliError::from(error));
        }
    };
    let result = tokio::select! {
        result = service.wait() => result,
        signal = tokio::signal::ctrl_c() => {
            if let Err(error) = signal {
                log::warn!(
                    target: "nemo_relay.cli",
                    event = "openshell_middleware_shutdown_handler_failed";
                    "could not install middleware shutdown handler: {error}"
                );
            }
            service.shutdown().await
        }
    };
    let cleanup = activation.clear();
    result.map_err(CliError::from)?;
    cleanup?;
    Ok(ExitCode::SUCCESS)
}

impl OpenShellMiddlewareCommand {
    fn checks(
        &self,
        mut config: OpenShellMiddlewareConfig,
    ) -> Result<OpenShellMiddlewareConfig, CliError> {
        let request = self
            .check
            .as_ref()
            .map(|name| {
                OpenShellRequestCheck::Legacy(OpenShellLegacyRequestCheck {
                    legacy_intercept: name.clone(),
                    input: if self.raw_json {
                        OpenShellLegacyInput::ProviderJson
                    } else {
                        OpenShellLegacyInput::Decoded
                    },
                })
            })
            .or_else(|| {
                self.http_request_check
                    .clone()
                    .map(OpenShellRequestCheck::Traffic)
            });
        set_legacy_flag("http_request", &mut config.http_request, request)?;
        set_legacy_flag(
            "http_response",
            &mut config.http_response,
            self.http_response_check.clone(),
        )?;
        set_legacy_flag(
            "websocket",
            &mut config.websocket,
            self.websocket_check.clone(),
        )?;
        if config.http_request.is_none()
            && config.http_response.is_none()
            && config.websocket.is_none()
        {
            return Err(CliError::Config(
                "configure at least one check in [openshell_middleware]".into(),
            ));
        }
        Ok(config)
    }
}

fn set_legacy_flag<T>(
    hook: &str,
    configured: &mut Option<T>,
    flag: Option<T>,
) -> Result<(), CliError> {
    if let Some(flag) = flag {
        if configured.is_some() {
            return Err(CliError::Config(format!(
                "select {hook} in [openshell_middleware] or by flag, not both"
            )));
        }
        *configured = Some(flag);
    }
    Ok(())
}

#[cfg(test)]
#[path = "../../tests/coverage/shared/openshell_middleware_tests.rs"]
mod tests;
