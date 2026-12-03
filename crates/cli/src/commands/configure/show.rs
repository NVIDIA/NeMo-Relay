// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::commands::root::Cli;
use crate::configuration::inspection::{self, Origin};
use crate::error::CliError;
use clap::Args;
use std::process::ExitCode;

#[derive(Debug, Clone, Args)]
pub(crate) struct ConfigShowCommand {
    /// Include the source of each effective setting.
    #[arg(long)]
    pub(crate) origin: bool,
    /// Print settings as JSON (origins are included with --origin).
    #[arg(long)]
    pub(crate) json: bool,
}

fn collect(cli: &Cli) -> Result<inspection::Inspection, CliError> {
    let mut report = inspection::inspect(
        &cli.server.to_runtime(),
        &cli.server.setting_sources,
        cli.logging.config_path.is_some()
            || std::env::var_os("NEMO_RELAY_LOG_CONFIG_PATH").is_some(),
    )?;
    let selected_logging = selected_logging_file(cli)?;
    collect_logging(cli, &mut report, false, selected_logging.as_ref())?;
    for (key, value) in [
        ("diagnostics.enabled", cli.diagnostics),
        ("diagnostics.http_read", cli.diagnostics_http),
    ] {
        if !report.origins.get(key).is_some_and(Origin::is_system)
            && let Some(value) = value
        {
            report.insert(key, serde_json::json!(value));
        }
    }
    collect_logging(cli, &mut report, true, selected_logging.as_ref())?;
    let collector: crate::daemon::diagnostics::CollectorConfig = report
        .document
        .get("daemon")
        .and_then(|value| value.get("diagnostics"))
        .cloned()
        .map(toml::Value::try_into)
        .transpose()
        .map_err(|_| CliError::Config("invalid daemon diagnostics configuration".into()))?
        .unwrap_or_default();
    collector.validate()?;
    report.insert(
        "daemon.diagnostics.collect_workers",
        serde_json::json!(collector.collect_workers),
    );
    report.insert(
        "daemon.diagnostics.max_owned_bytes",
        serde_json::json!(collector.max_owned_bytes),
    );
    Ok(report)
}

struct SelectedLoggingFile {
    path: std::path::PathBuf,
    selection: Origin,
    document: toml::Value,
    config: nemo_relay_logging::LoggingConfig,
}

fn selected_logging_file(cli: &Cli) -> Result<Option<SelectedLoggingFile>, CliError> {
    let logging_file = cli
        .logging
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
    if cli.logging.config_path.is_none() && std::env::var("NEMO_RELAY_LOG_CONFIG_PATH").is_err() {
        return Err(CliError::Config(
            "logging configuration path must use valid Unicode".into(),
        ));
    }
    if !path.is_absolute() || path.extension().and_then(|value| value.to_str()) != Some("toml") {
        return Err(CliError::Config(
            "logging configuration path must be an absolute .toml path".into(),
        ));
    }
    if cli.logging.config_path.is_none()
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
    let config = nemo_relay_logging::LoggingConfig::from_toml_document(&raw).map_err(|_| {
        CliError::Config("invalid logging configuration; check field names and types".into())
    })?;
    Ok(Some(SelectedLoggingFile {
        path,
        selection,
        document,
        config,
    }))
}

fn collect_logging(
    cli: &Cli,
    report: &mut inspection::Inspection,
    daemon: bool,
    selected_logging: Option<&SelectedLoggingFile>,
) -> Result<(), CliError> {
    let (prefix, section) = if daemon {
        ("daemon.logging", vec!["daemon", "logging"])
    } else {
        ("logging", vec!["logging"])
    };
    let system_logging = section
        .iter()
        .try_fold(&report.system_document, |value, key| value.get(*key));
    let logging = if let Some(selected) = selected_logging {
        cli.logging.apply_overrides(selected.config.clone())
    } else {
        cli.logging.resolve_with_base(|| {
            crate::configuration::resolve_logging_from_document(&report.document, &section)
        })
    };
    let mut logging = logging.map_err(|_| {
        CliError::Config("invalid logging configuration; check field names and types".into())
    })?;
    inspection::enforce_system_logging_document(&mut logging, &report.system_document, prefix)
        .map_err(|_| {
            CliError::Config(
                "invalid system logging configuration; check field names and types".into(),
            )
        })?;
    let logging_values = inspection::logging_values(&logging);
    if let Some(selected) = selected_logging {
        let SelectedLoggingFile {
            path,
            selection,
            document,
            ..
        } = selected;
        for key in logging_values.keys() {
            let field = key.strip_prefix("logging.").unwrap_or(key);
            let source = if document
                .get("logging")
                .and_then(|value| value.get(field))
                .is_some()
            {
                Origin::LoggingFile {
                    path: path.clone(),
                    selection: Box::new(selection.clone()),
                }
            } else {
                Origin::Default
            };
            let policy = system_logging.and_then(|value| value.get(field));
            let source = if let Some(policy) = policy {
                let system = Origin::SystemFile {
                    path: crate::configuration::system_config_dir().join("config.toml"),
                };
                if field == "sinks" && policy.as_array().is_some_and(Vec::is_empty) {
                    source
                } else if field == "sinks"
                    && document
                        .get("logging")
                        .and_then(|value| value.get("sinks"))
                        .and_then(toml::Value::as_array)
                        .is_some_and(|sinks| !sinks.is_empty())
                {
                    Origin::Merged {
                        sources: vec![source, system],
                    }
                } else {
                    system
                }
            } else {
                source
            };
            report.origins.insert(format!("{prefix}.{field}"), source);
        }
    }
    for (key, variable, flag) in [
        (
            "logging.level",
            "NEMO_RELAY_LOG",
            cli.logging.level.is_some().then_some("--log-level"),
        ),
        ("logging.stderr_enabled", "NEMO_RELAY_LOG_STDERR", None),
        (
            "logging.stderr_format",
            "NEMO_RELAY_LOG_STDERR_FORMAT",
            cli.logging
                .stderr_format
                .is_some()
                .then_some("--log-stderr-format"),
        ),
    ] {
        let key = format!("{prefix}.{}", key.strip_prefix("logging.").unwrap());
        if report.origins.get(&key).is_some_and(Origin::is_system) {
            continue;
        }
        if cli.logging.config_path.is_none() && std::env::var_os(variable).is_some() {
            report.origins.insert(
                key.clone(),
                Origin::Environment {
                    variable: variable.into(),
                },
            );
        }
        if let Some(name) = flag {
            report
                .origins
                .insert(key, Origin::Flag { name: name.into() });
        }
    }
    for (key, value) in logging_values {
        report.insert(
            &format!("{prefix}.{}", key.strip_prefix("logging.").unwrap()),
            value,
        );
    }
    Ok(())
}

pub(crate) fn execute(command: &ConfigShowCommand, cli: &Cli) -> Result<ExitCode, CliError> {
    let report = collect(cli)?;
    if !report.unknown_keys.is_empty() {
        crate::commands::print_warning(&format!(
            "Unknown configuration keys ignored: {}",
            report.unknown_keys.join(", ")
        ));
    }
    println!("{}", render(&report, command.origin, command.json)?);
    Ok(ExitCode::SUCCESS)
}

fn display_value(setting: &inspection::Setting) -> serde_json::Value {
    if matches!(
        setting.setting.as_str(),
        "upstream.openai_base_url"
            | "upstream.anthropic_base_url"
            | "upstream.chatgpt_codex_base_url"
    ) && let Some(value) = setting.value.as_str()
    {
        return match reqwest::Url::parse(value) {
            Ok(url) if url.path() == "/" => {
                serde_json::Value::String(format!("{}/", url.origin().ascii_serialization()))
            }
            Ok(url) => serde_json::Value::String(format!(
                "{}/<redacted>",
                url.origin().ascii_serialization()
            )),
            Err(_) => serde_json::Value::String("<redacted>".into()),
        };
    }
    setting.value.clone()
}

fn render(report: &inspection::Inspection, origin: bool, json: bool) -> Result<String, CliError> {
    if json {
        let values: Vec<_> = report
            .settings
            .values()
            .map(|setting| {
                if origin {
                    serde_json::json!({"setting": setting.setting, "value": display_value(setting), "origin": setting.origin})
                } else {
                    serde_json::json!({"setting": setting.setting, "value": display_value(setting)})
                }
            })
            .collect();
        return serde_json::to_string_pretty(&values)
            .map_err(|_| CliError::Config("could not serialize effective configuration".into()));
    }
    Ok(report
        .settings
        .values()
        .map(|setting| {
            if origin {
                format!(
                    "{} = {}  # {}",
                    setting.setting,
                    display_value(setting),
                    setting.origin
                )
            } else {
                format!("{} = {}", setting.setting, display_value(setting))
            }
        })
        .collect::<Vec<_>>()
        .join("\n"))
}

#[cfg(test)]
#[path = "../../../tests/coverage/commands/config_show_tests.rs"]
mod tests;
