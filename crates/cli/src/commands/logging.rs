// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Process-wide operational logging arguments and source selection.

use std::path::{Path, PathBuf};

use clap::Args;
use nemo_relay_logging::{LogFormat, LogLevel, LoggingConfig};
use nemo_relay_types::error::FlowError;

use crate::configuration::inspection::{self, Origin};
use crate::error::CliError;

#[derive(Debug, Clone, Default, Args)]
pub(super) struct LoggingArgs {
    /// Minimum operational log level.
    #[arg(
        long = "log-level",
        value_parser = ["error", "warn", "info", "debug", "trace"],
        conflicts_with = "config_path"
    )]
    pub(super) level: Option<String>,
    /// Format for the mandatory stderr logging sink.
    #[arg(
        long = "log-stderr-format",
        value_parser = ["human", "jsonl"],
        conflicts_with = "config_path"
    )]
    pub(super) stderr_format: Option<String>,
    /// Absolute path to a TOML document containing a `[logging]` section.
    #[arg(
        long = "log-config-path",
        conflicts_with_all = ["level", "stderr_format"]
    )]
    pub(super) config_path: Option<PathBuf>,
}

impl LoggingArgs {
    pub(super) fn has_file_selection(&self) -> bool {
        self.config_path.is_some() || std::env::var_os("NEMO_RELAY_LOG_CONFIG_PATH").is_some()
    }

    /// Returns whether direct command-line, log-file, or environment settings are present.
    pub(super) fn has_explicit_configuration(&self) -> Result<bool, CliError> {
        if self.config_path.is_some() || self.level.is_some() || self.stderr_format.is_some() {
            return Ok(true);
        }
        Ok(LoggingConfig::from_environment()
            .map_err(logging_config_error)?
            .is_some())
    }

    /// Loads logging settings from files, then applies environment and CLI overrides.
    pub(super) fn resolve(
        &self,
        explicit_config: Option<&Path>,
    ) -> Result<LoggingConfig, CliError> {
        self.resolve_with_system(
            || crate::configuration::resolve_logging_config(explicit_config),
            &crate::configuration::direct_system_config()?,
            "logging",
        )
    }

    /// Loads `[daemon.logging]`, then applies environment and CLI overrides.
    pub(super) fn resolve_daemon(
        &self,
        explicit_config: Option<&Path>,
    ) -> Result<LoggingConfig, CliError> {
        self.resolve_with_system(
            || crate::configuration::resolve_daemon_logging_config(explicit_config),
            &crate::configuration::direct_system_config()?,
            "daemon.logging",
        )
    }

    pub(super) fn resolve_with_system(
        &self,
        load_base: impl FnOnce() -> Result<LoggingConfig, CliError>,
        system: &toml::Value,
        prefix: &str,
    ) -> Result<LoggingConfig, CliError> {
        if let Some(selected) = selected_logging_file(self)? {
            return selected.resolve(self, system, prefix);
        }
        let mut config = self.resolve_with_base(load_base)?;
        inspection::enforce_system_logging_document(&mut config, system, prefix)?;
        Ok(config)
    }

    /// Uses default logging settings plus explicit overrides. Skips config files found
    /// automatically so repair and removal commands still work if those files are invalid.
    pub(super) fn resolve_without_ambient_config(&self) -> Result<LoggingConfig, CliError> {
        self.resolve_with_base(|| Ok(LoggingConfig::default()))
    }

    pub(super) fn resolve_with_base(
        &self,
        load_base: impl FnOnce() -> Result<LoggingConfig, CliError>,
    ) -> Result<LoggingConfig, CliError> {
        if let Some(path) = &self.config_path {
            return LoggingConfig::from_file_path(path).map_err(logging_config_error);
        }

        let environment = LoggingConfig::from_environment().map_err(logging_config_error)?;
        let config = match environment {
            // The named logging file replaces the usual config search, including for the daemon.
            Some(environment) if std::env::var_os("NEMO_RELAY_LOG_CONFIG_PATH").is_some() => {
                environment
            }
            Some(environment) => {
                let mut config = load_base()?;
                if std::env::var_os("NEMO_RELAY_LOG").is_some() {
                    config.level = environment.level;
                }
                if std::env::var_os("NEMO_RELAY_LOG_STDERR").is_some() {
                    config.stderr_enabled = environment.stderr_enabled;
                }
                if std::env::var_os("NEMO_RELAY_LOG_STDERR_FORMAT").is_some() {
                    config.stderr_format = environment.stderr_format;
                }
                config
            }
            None => load_base()?,
        };
        self.apply_overrides(config)
    }

    pub(super) fn apply_overrides(
        &self,
        mut config: LoggingConfig,
    ) -> Result<LoggingConfig, CliError> {
        if let Some(level) = self.level.as_deref() {
            config.level = LogLevel::parse(level).map_err(logging_config_error)?;
        }
        if let Some(stderr_format) = self.stderr_format.as_deref() {
            config.stderr_format = LogFormat::parse(stderr_format).map_err(logging_config_error)?;
        }
        Ok(config)
    }
}

fn logging_config_error(error: FlowError) -> CliError {
    match error {
        FlowError::InvalidArgument(message) => CliError::Config(message),
        other => CliError::Flow(other),
    }
}

pub(in crate::commands) struct SelectedLoggingFile {
    pub(in crate::commands) path: std::path::PathBuf,
    pub(in crate::commands) selection: Origin,
    pub(in crate::commands) document: toml::Value,
}

pub(in crate::commands) fn selected_logging_file(
    args: &LoggingArgs,
) -> Result<Option<SelectedLoggingFile>, CliError> {
    let logging_file = args
        .config_path
        .clone()
        .map(|path| {
            (
                path,
                Origin::Flag {
                    name: "--log-config-path".into(),
                },
            )
        })
        .or_else(|| {
            std::env::var_os("NEMO_RELAY_LOG_CONFIG_PATH").map(|path| {
                (
                    std::path::PathBuf::from(path),
                    Origin::Environment {
                        variable: "NEMO_RELAY_LOG_CONFIG_PATH".into(),
                    },
                )
            })
        });
    let Some((path, selection)) = logging_file else {
        return Ok(None);
    };
    if args.config_path.is_none() && std::env::var("NEMO_RELAY_LOG_CONFIG_PATH").is_err() {
        return Err(CliError::Config(
            "logging configuration path must use valid Unicode".into(),
        ));
    }
    if !path.is_absolute() {
        return Err(CliError::Config(format!(
            "logging configuration path must be absolute: {}",
            path.display()
        )));
    }
    if path.extension().and_then(|value| value.to_str()) != Some("toml") {
        return Err(CliError::Config(format!(
            "logging configuration path must identify a .toml file: {}",
            path.display()
        )));
    }
    if args.config_path.is_none()
        && [
            "NEMO_RELAY_LOG",
            "NEMO_RELAY_LOG_STDERR",
            "NEMO_RELAY_LOG_STDERR_FORMAT",
        ]
        .iter()
        .any(|name| std::env::var_os(name).is_some())
    {
        return Err(CliError::Config("NEMO_RELAY_LOG_CONFIG_PATH cannot be combined with direct logging environment settings".into()));
    }
    let raw = std::fs::read_to_string(&path).map_err(|_| {
        CliError::Config(format!(
            "could not read logging configuration {}",
            path.display()
        ))
    })?;
    let document = crate::configuration::parse_shared_document(&raw, &path)?;
    Ok(Some(SelectedLoggingFile {
        path,
        selection,
        document,
    }))
}

impl SelectedLoggingFile {
    pub(in crate::commands) fn resolve(
        &self,
        args: &LoggingArgs,
        system: &toml::Value,
        prefix: &str,
    ) -> Result<LoggingConfig, CliError> {
        let mut document = self.document.clone();
        let logging = document
            .get_mut("logging")
            .and_then(toml::Value::as_table_mut)
            .ok_or_else(|| {
                CliError::Config("logging configuration requires a [logging] section".into())
            })?;
        if let Some(level) = &args.level {
            logging.insert("level".into(), level.clone().into());
        }
        if let Some(format) = &args.stderr_format {
            logging.insert("stderr_format".into(), format.clone().into());
        }
        inspection::merge_system_logging_document(&mut document, system, prefix);
        crate::configuration::resolve_logging_from_document(&document, &["logging"])
    }
}
