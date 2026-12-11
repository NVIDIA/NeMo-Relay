// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::test_support::EnvScope;
use clap::{CommandFactory, FromArgMatches};

fn cli(args: &[&str]) -> Cli {
    let matches = Cli::command().try_get_matches_from(args).unwrap();
    let mut cli = Cli::from_arg_matches(&matches).unwrap();
    cli.record_setting_sources(&matches);
    cli
}

#[test]
fn config_show_distinguishes_equal_environment_and_flag_values_and_output_formats() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("config.toml");
    std::fs::write(&config, "[upstream]\nopenai_base_url = 'https://same.example/v1'\n[upstream.anthropic_api_key_helper]\ncommand = 'never-run-secret-command'\nargs = ['secret-argument']\n").unwrap();
    let _environment = EnvScope::set(&[
        (
            "NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG",
            Some(std::ffi::OsStr::new("1")),
        ),
        (
            "NEMO_RELAY_OPENAI_BASE_URL",
            Some(std::ffi::OsStr::new("https://same.example/v1")),
        ),
        ("NEMO_RELAY_LOG_CONFIG_PATH", None),
        ("NEMO_RELAY_LOG", None),
        ("NEMO_RELAY_LOG_STDERR", None),
        ("NEMO_RELAY_LOG_STDERR_FORMAT", None),
        ("NEMO_RELAY_ANTHROPIC_BASE_URL", None),
    ]);
    let path = config.to_str().unwrap();
    let environment = cli(&["nemo-relay", "--config", path, "config", "show", "--origin"]);
    let report = collect(&environment).unwrap();
    assert!(matches!(
        report.settings["upstream.openai_base_url"].origin,
        Origin::Environment { .. }
    ));
    let command_line = cli(&[
        "nemo-relay",
        "--config",
        path,
        "--openai-base-url",
        "https://same.example/v1",
        "config",
        "show",
        "--origin",
        "--json",
    ]);
    let report = collect(&command_line).unwrap();
    assert!(matches!(
        report.settings["upstream.openai_base_url"].origin,
        Origin::Flag { .. }
    ));
    for json in [false, true] {
        let output = render(&report, true, json).unwrap();
        assert!(!output.contains("never-run-secret-command"));
        assert!(!output.contains("secret-argument"));
        assert!(output.contains("<redacted>"));
        assert!(output.contains("--openai-base-url"));
    }
    let values: serde_json::Value =
        serde_json::from_str(&render(&report, false, true).unwrap()).unwrap();
    assert!(
        values
            .as_array()
            .unwrap()
            .iter()
            .all(|setting| setting.get("origin").is_none())
    );
}

#[test]
fn config_show_matches_system_logging_and_diagnostics_at_startup() {
    let directory = tempfile::tempdir().unwrap();
    let system = directory.path().join("system");
    std::fs::create_dir_all(&system).unwrap();
    std::fs::write(
        system.join("config.toml"),
        "[logging]\nlevel = 'warn'\n[diagnostics]\nenabled = false\nhttp_read = false\n",
    )
    .unwrap();
    let config = directory.path().join("user.toml");
    std::fs::write(
        &config,
        "[logging]\nlevel = 'info'\n[diagnostics]\nenabled = true\nhttp_read = true\n",
    )
    .unwrap();
    let _environment = EnvScope::set(&[
        ("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", None),
        (
            "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
            Some(system.as_os_str()),
        ),
        ("NEMO_RELAY_LOG", Some(std::ffi::OsStr::new("debug"))),
        ("NEMO_RELAY_LOG_CONFIG_PATH", None),
        ("NEMO_RELAY_DIAGNOSTICS", Some(std::ffi::OsStr::new("true"))),
        (
            "NEMO_RELAY_DIAGNOSTICS_HTTP",
            Some(std::ffi::OsStr::new("true")),
        ),
    ]);
    struct RestoreSystem(Option<std::path::PathBuf>);
    impl Drop for RestoreSystem {
        fn drop(&mut self) {
            crate::configuration::set_test_system_config_dir(self.0.take());
        }
    }
    let _restore = RestoreSystem(crate::configuration::set_test_system_config_dir(Some(
        system,
    )));
    let inspection_cli = cli(&[
        "nemo-relay",
        "--config",
        config.to_str().unwrap(),
        "--log-level",
        "trace",
        "--diagnostics",
        "--diagnostics-http",
        "config",
        "show",
        "--origin",
    ]);
    let mut repair = inspection_cli.clone();
    let diagnostic = crate::commands::prepare_diagnostic_configuration(&mut repair)
        .unwrap()
        .unwrap();
    assert!(!diagnostic.enabled);
    assert!(!diagnostic.http_read);
    assert!(repair.server.prepared.is_none());
    let mut startup = inspection_cli.clone();
    startup.command = cli(&["nemo-relay", "doctor", "--offline"]).command;
    let diagnostics = crate::commands::prepare_diagnostic_configuration(&mut startup)
        .unwrap()
        .unwrap();
    assert!(!diagnostics.enabled);
    assert!(!diagnostics.http_read);
    let (logging, _) = crate::commands::resolve_command_logging_config(&startup).unwrap();
    assert_eq!(logging.level, nemo_relay_logging::LogLevel::Warn);
    let report = collect(&inspection_cli).unwrap();
    assert_eq!(report.settings["logging.level"].value, "warn");
    assert_eq!(report.settings["diagnostics.enabled"].value, false);
    for key in [
        "logging.level",
        "diagnostics.enabled",
        "diagnostics.http_read",
    ] {
        assert!(report.settings[key].origin.is_system());
    }
}

#[test]
fn config_show_hides_credentials_in_malformed_toml_errors() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("bad.toml");
    std::fs::write(
        &path,
        "[upstream]\nopenai_api_key='redaction-canary' invalid\n",
    )
    .unwrap();
    let _env = EnvScope::set(&[(
        "NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG",
        Some(std::ffi::OsStr::new("1")),
    )]);
    let inspection_cli = cli(&[
        "nemo-relay",
        "--config",
        path.to_str().unwrap(),
        "config",
        "show",
        "--json",
    ]);
    let error = match collect(&inspection_cli) {
        Ok(_) => panic!("invalid TOML accepted"),
        Err(error) => error.to_string(),
    };
    assert!(!error.contains("redaction-canary"));
    assert!(error.contains(path.to_str().unwrap()));
    assert!(error.contains("line 2, column"));
    let valid = directory.path().join("valid.toml");
    std::fs::write(&valid, "").unwrap();
    let selected = cli(&[
        "nemo-relay",
        "--config",
        valid.to_str().unwrap(),
        "--log-config-path",
        path.to_str().unwrap(),
        "config",
        "show",
        "--json",
    ]);
    let error = match collect(&selected) {
        Ok(_) => panic!("invalid logging TOML accepted"),
        Err(error) => error.to_string(),
    };
    assert!(!error.contains("redaction-canary"));
    assert!(error.contains(path.to_str().unwrap()));
    assert!(error.contains("line 2, column"));
}

#[test]
fn config_show_separate_logging_replaces_personal_fields_but_keeps_system_sinks() {
    let directory = tempfile::tempdir().unwrap();
    let system = directory.path().join("system");
    std::fs::create_dir_all(&system).unwrap();
    let personal = directory.path().join("personal.toml");
    let selected = directory.path().join("selected.toml");
    let personal_sink = directory.path().join("personal.jsonl");
    let system_sink = directory.path().join("system.jsonl");
    let selected_sink = directory.path().join("selected.jsonl");
    std::fs::write(
        &personal,
        format!(
            "[logging]\nlevel='invalid-personal-level'\n[[logging.sinks]]\npath={:?}\n",
            personal_sink.to_str().unwrap()
        ),
    )
    .unwrap();
    std::fs::write(
        &selected,
        format!(
            "[logging]\nlevel='warn'\n[[logging.sinks]]\npath={:?}\nformat='human'\n",
            selected_sink.to_str().unwrap()
        ),
    )
    .unwrap();
    let _env = EnvScope::set(&[
        ("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", None),
        (
            "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
            Some(system.as_os_str()),
        ),
        ("NEMO_RELAY_LOG_CONFIG_PATH", None),
    ]);
    struct Restore(Option<std::path::PathBuf>);
    impl Drop for Restore {
        fn drop(&mut self) {
            crate::configuration::set_test_system_config_dir(self.0.take());
        }
    }
    let _restore = Restore(crate::configuration::set_test_system_config_dir(Some(
        system.clone(),
    )));
    for (has_system_sink, system_logging) in [
        (false, "".to_string()),
        (false, "[logging]\nstderr_enabled=false\n".to_string()),
        (
            true,
            format!(
                "[logging]\nstderr_enabled=false\n[[logging.sinks]]\npath={:?}\n",
                system_sink.to_str().unwrap()
            ),
        ),
    ] {
        std::fs::write(system.join("config.toml"), system_logging).unwrap();
        let inspect = cli(&[
            "nemo-relay",
            "--config",
            personal.to_str().unwrap(),
            "--log-config-path",
            selected.to_str().unwrap(),
            "config",
            "show",
            "--origin",
        ]);
        let report = collect(&inspect).unwrap();
        let sinks = report.settings["logging.sinks"].value.as_array().unwrap();
        assert!(
            sinks
                .iter()
                .any(|sink| sink["path"] == selected_sink.to_str().unwrap())
        );
        assert!(
            !sinks
                .iter()
                .any(|sink| sink["path"] == personal_sink.to_str().unwrap())
        );
        assert_eq!(report.settings["logging.level"].value, "warn");
        let mut startup = inspect.clone();
        startup.command = cli(&["nemo-relay", "agents", "--json"]).command;
        crate::commands::prepare_diagnostic_configuration(&mut startup).unwrap();
        let (logging, _) = crate::commands::resolve_command_logging_config(&startup).unwrap();
        assert_eq!(
            inspection::logging_values(&logging)["logging.sinks"],
            report.settings["logging.sinks"].value
        );
        assert_eq!(
            sinks
                .iter()
                .any(|sink| sink["path"] == system_sink.to_str().unwrap()),
            has_system_sink
        );
        if has_system_sink {
            assert_eq!(
                report.settings["logging.sinks"].origin,
                Origin::Merged {
                    sources: vec![
                        Origin::LoggingFile {
                            path: selected.clone(),
                            selection: Box::new(Origin::Flag {
                                name: "--log-config-path".into()
                            })
                        },
                        Origin::SystemFile {
                            path: system.join("config.toml")
                        },
                    ],
                }
            );
        }
    }
}

#[test]
fn config_show_reports_only_eligible_fallback_credentials() {
    let directory = tempfile::tempdir().unwrap();
    let system = directory.path().join("system");
    std::fs::create_dir_all(&system).unwrap();
    std::fs::write(system.join("config.toml"), "[upstream]\nopenai_base_url='https://system.example/v1'\nanthropic_base_url='https://system.example/v1'\n").unwrap();
    let personal = directory.path().join("personal.toml");
    struct Restore(Option<std::path::PathBuf>);
    impl Drop for Restore {
        fn drop(&mut self) {
            crate::configuration::set_test_system_config_dir(self.0.take());
        }
    }
    let _restore = Restore(crate::configuration::set_test_system_config_dir(Some(
        system.clone(),
    )));
    for destination in [
        None,
        Some("https://system.example/v1"),
        Some("https://other.example/v1"),
    ] {
        for token in [None, Some("  "), Some("dummy-fallback-canary")] {
            let _env = EnvScope::set(&[
                ("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", None),
                (
                    "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
                    Some(system.as_os_str()),
                ),
                (
                    "NEMO_RELAY_OPENAI_BASE_URL",
                    destination.map(std::ffi::OsStr::new),
                ),
                (
                    "NEMO_RELAY_ANTHROPIC_BASE_URL",
                    destination.map(std::ffi::OsStr::new),
                ),
                ("NEMO_RELAY_OPENAI_AUTH_HEADER", None),
                ("NEMO_RELAY_ANTHROPIC_AUTH_HEADER", None),
                ("OPENAI_API_KEY", token.map(std::ffi::OsStr::new)),
                ("ANTHROPIC_API_KEY", token.map(std::ffi::OsStr::new)),
            ]);
            for credential in [
                None,
                Some(("api_key", "'dummy-file-key'")),
                Some(("auth_header", "'Bearer dummy-file-header'")),
                Some(("api_key_helper", "{ command='never-run-this-helper' }")),
                Some((
                    "oidc",
                    "{ issuer='https://issuer.example', client_id='dummy-client' }",
                )),
            ] {
                let mut document = String::from(
                    "[upstream]\nopenai_base_url='https://system.example/v1'\nanthropic_base_url='https://system.example/v1'\n",
                );
                if let Some((field, value)) = credential {
                    for provider in ["openai", "anthropic"] {
                        document.push_str(&format!("{provider}_{field}={value}\n"));
                    }
                }
                std::fs::write(&personal, document).unwrap();
                let parsed = cli(&[
                    "nemo-relay",
                    "--config",
                    personal.to_str().unwrap(),
                    "config",
                    "show",
                    "--origin",
                    "--json",
                ]);
                let report = collect(&parsed).unwrap();
                let fallback = credential.is_none()
                    && token == Some("dummy-fallback-canary")
                    && destination != Some("https://other.example/v1");
                assert_fallback_report(
                    &report,
                    fallback,
                    matches!(credential, Some(("api_key", _))),
                );
            }
        }
    }
}

fn assert_fallback_report(report: &inspection::Inspection, fallback: bool, file_key: bool) {
    for provider in ["openai", "anthropic"] {
        let setting = &report.settings[&format!("upstream.{provider}_api_key")];
        assert_eq!(
            matches!(setting.origin, Origin::Environment { .. }),
            fallback
        );
        if fallback {
            assert_eq!(setting.value, "<redacted>");
            assert_eq!(
                setting.origin,
                Origin::Environment {
                    variable: format!("{}_API_KEY", provider.to_uppercase())
                }
            );
        } else if !file_key {
            assert!(setting.value.is_null());
        }
    }
    for json in [false, true] {
        let output = render(report, true, json).unwrap();
        assert!(!output.contains("dummy-fallback-canary"));
        assert!(!output.contains("dummy-file-key"));
        assert!(!output.contains("dummy-file-header"));
        assert!(!output.contains("never-run-this-helper"));
    }
}

#[test]
fn config_show_daemon_logging_matches_selected_logger_and_system_policy() {
    let directory = tempfile::tempdir().unwrap();
    let system = directory.path().join("system");
    std::fs::create_dir_all(&system).unwrap();
    let personal = directory.path().join("personal.toml");
    let selected = directory.path().join("selected.toml");
    let required_sink = directory.path().join("required.jsonl");
    let selected_sink = directory.path().join("selected.jsonl");
    std::fs::write(
        &personal,
        "[daemon.logging]\nlevel='invalid-replaced-level'\n",
    )
    .unwrap();
    std::fs::write(
        &selected,
        format!(
            "[logging]\nlevel='trace'\n[[logging.sinks]]\npath={:?}\n",
            selected_sink.to_str().unwrap()
        ),
    )
    .unwrap();
    std::fs::write(system.join("config.toml"), format!("[logging]\nlevel='warn'\n[daemon.logging]\nlevel='error'\n[[daemon.logging.sinks]]\npath={:?}\n", required_sink.to_str().unwrap())).unwrap();
    struct Restore(Option<std::path::PathBuf>);
    impl Drop for Restore {
        fn drop(&mut self) {
            crate::configuration::set_test_system_config_dir(self.0.take());
        }
    }
    let _restore = Restore(crate::configuration::set_test_system_config_dir(Some(
        system.clone(),
    )));
    for environment in [false, true] {
        let _env = EnvScope::set(&[
            ("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", None),
            (
                "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
                Some(system.as_os_str()),
            ),
            (
                "NEMO_RELAY_LOG_CONFIG_PATH",
                environment.then_some(selected.as_os_str()),
            ),
            ("NEMO_RELAY_LOG", None),
            ("NEMO_RELAY_LOG_STDERR", None),
            ("NEMO_RELAY_LOG_STDERR_FORMAT", None),
        ]);
        let mut args = vec!["nemo-relay", "--config", personal.to_str().unwrap()];
        if !environment {
            args.extend(["--log-config-path", selected.to_str().unwrap()]);
        }
        args.extend(["config", "show", "--origin"]);
        let inspection_cli = cli(&args);
        let report = collect(&inspection_cli).unwrap();
        assert_eq!(report.settings["daemon.logging.level"].value, "error");
        assert_eq!(report.settings["logging.level"].value, "warn");
        let sinks = report.settings["daemon.logging.sinks"]
            .value
            .as_array()
            .unwrap();
        for expected in [&required_sink, &selected_sink] {
            assert!(
                sinks
                    .iter()
                    .any(|sink| sink["path"] == expected.to_str().unwrap())
            );
        }
        let mut startup = inspection_cli;
        startup.command = cli(&["nemo-relay", "daemon"]).command;
        crate::commands::prepare_diagnostic_configuration(&mut startup).unwrap();
        let (logging, _) = crate::commands::resolve_command_logging_config(&startup).unwrap();
        for (key, value) in inspection::logging_values(&logging) {
            assert_eq!(report.settings[&format!("daemon.{key}")].value, value);
        }
        let selection = if environment {
            Origin::Environment {
                variable: "NEMO_RELAY_LOG_CONFIG_PATH".into(),
            }
        } else {
            Origin::Flag {
                name: "--log-config-path".into(),
            }
        };
        assert_eq!(
            report.settings["daemon.logging.sinks"].origin,
            Origin::Merged {
                sources: vec![
                    Origin::LoggingFile {
                        path: selected.clone(),
                        selection: Box::new(selection)
                    },
                    Origin::SystemFile {
                        path: system.join("config.toml")
                    },
                ],
            }
        );
    }
}

#[test]
fn config_show_selected_logging_uses_one_snapshot_for_both_views() {
    let directory = tempfile::tempdir().unwrap();
    let personal = directory.path().join("personal.toml");
    let selected = directory.path().join("selected.toml");
    std::fs::write(&personal, "").unwrap();
    for environment in [false, true] {
        std::fs::write(&selected, "[logging]\nlevel='warn'\nstderr_enabled=false\n").unwrap();
        let _env = EnvScope::set(&[
            (
                "NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG",
                Some(std::ffi::OsStr::new("1")),
            ),
            (
                "NEMO_RELAY_LOG_CONFIG_PATH",
                environment.then_some(selected.as_os_str()),
            ),
            ("NEMO_RELAY_OPENAI_BASE_URL", None),
            ("NEMO_RELAY_ANTHROPIC_BASE_URL", None),
            ("NEMO_RELAY_OPENAI_AUTH_HEADER", None),
            ("NEMO_RELAY_ANTHROPIC_AUTH_HEADER", None),
            ("OPENAI_API_KEY", None),
            ("ANTHROPIC_API_KEY", None),
            ("NEMO_RELAY_LOG", None),
            ("NEMO_RELAY_LOG_STDERR", None),
            ("NEMO_RELAY_LOG_STDERR_FORMAT", None),
        ]);
        let mut args = vec!["nemo-relay", "--config", personal.to_str().unwrap()];
        if !environment {
            args.extend(["--log-config-path", selected.to_str().unwrap()]);
        }
        args.extend(["config", "show", "--origin"]);
        let parsed = cli(&args);
        let snapshot = selected_logging_file(&parsed.logging).unwrap().unwrap();
        let mut report = inspection::inspect(
            &parsed.server.to_runtime(),
            &parsed.server.setting_sources,
            true,
        )
        .unwrap();
        for (daemon, prefix) in [(false, "logging"), (true, "daemon.logging")] {
            std::fs::write(
                &selected,
                "[logging]\nlevel='error'\nstderr_format='jsonl'\n",
            )
            .unwrap();
            collect_logging(&parsed, &mut report, daemon, Some(&snapshot)).unwrap();
            assert_eq!(report.settings[&format!("{prefix}.level")].value, "warn");
            assert_eq!(
                report.settings[&format!("{prefix}.stderr_enabled")].value,
                false
            );
            assert_eq!(
                report.settings[&format!("{prefix}.stderr_format")].value,
                "human"
            );
            assert_eq!(
                report.settings[&format!("{prefix}.stderr_format")].origin,
                Origin::Default
            );
            assert!(matches!(
                report.settings[&format!("{prefix}.level")].origin,
                Origin::LoggingFile { .. }
            ));
        }
    }
}

#[test]
fn config_show_hides_provider_url_paths_in_every_output_format() {
    let directory = tempfile::tempdir().unwrap();
    let file = directory.path().join("config.toml");
    let _env = EnvScope::set(&[
        (
            "NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG",
            Some(std::ffi::OsStr::new("1")),
        ),
        ("NEMO_RELAY_OPENAI_BASE_URL", None),
        ("NEMO_RELAY_ANTHROPIC_BASE_URL", None),
        ("NEMO_RELAY_GEMINI_BASE_URL", None),
        ("NEMO_RELAY_CHATGPT_CODEX_BASE_URL", None),
        ("NEMO_RELAY_OPENAI_AUTH_HEADER", None),
        ("NEMO_RELAY_ANTHROPIC_AUTH_HEADER", None),
        ("OPENAI_API_KEY", None),
        ("ANTHROPIC_API_KEY", None),
        ("NEMO_RELAY_LOG_CONFIG_PATH", None),
        ("NEMO_RELAY_LOG", None),
        ("NEMO_RELAY_LOG_STDERR", None),
        ("NEMO_RELAY_LOG_STDERR_FORMAT", None),
    ]);
    for url in [
        "https://gateway.example:8443/opaque-path-canary",
        "http://127.0.0.1:4040/v1/nemo-relay/hmac-sha256:capability-canary",
        "https://gateway.example/encoded%2Fpath-canary",
    ] {
        std::fs::write(&file, format!("[upstream]\nopenai_base_url={url:?}\nanthropic_base_url={url:?}\ngemini_base_url={url:?}\nchatgpt_codex_base_url={url:?}\n")).unwrap();
        let parsed = cli(&[
            "nemo-relay",
            "--config",
            file.to_str().unwrap(),
            "config",
            "show",
        ]);
        let report = collect(&parsed).unwrap();
        assert_eq!(report.settings["upstream.openai_base_url"].value, url);
        for origin in [false, true] {
            for json in [false, true] {
                let output = render(&report, origin, json).unwrap();
                assert!(!output.contains("canary"));
                assert!(output.contains("<redacted>"));
                assert!(
                    output.contains(
                        reqwest::Url::parse(url)
                            .unwrap()
                            .origin()
                            .ascii_serialization()
                            .as_str()
                    )
                );
                if json {
                    let rows: serde_json::Value = serde_json::from_str(&output).unwrap();
                    let urls: Vec<_> = rows
                        .as_array()
                        .unwrap()
                        .iter()
                        .filter(|row| row["setting"].as_str().unwrap().ends_with("_base_url"))
                        .collect();
                    assert_eq!(urls.len(), 4);
                    assert!(
                        urls.iter()
                            .all(|row| row["value"].as_str().unwrap().ends_with("/<redacted>"))
                    );
                }
            }
        }
    }
}

#[test]
fn config_show_normalized_root_urls_do_not_reveal_original_paths() {
    let directory = tempfile::tempdir().unwrap();
    let file = directory.path().join("config.toml");
    let _env = EnvScope::set(&[
        (
            "NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG",
            Some(std::ffi::OsStr::new("1")),
        ),
        ("NEMO_RELAY_OPENAI_BASE_URL", None),
        ("NEMO_RELAY_ANTHROPIC_BASE_URL", None),
        ("NEMO_RELAY_OPENAI_AUTH_HEADER", None),
        ("NEMO_RELAY_ANTHROPIC_AUTH_HEADER", None),
        ("OPENAI_API_KEY", None),
        ("ANTHROPIC_API_KEY", None),
        ("NEMO_RELAY_LOG_CONFIG_PATH", None),
        ("NEMO_RELAY_LOG", None),
    ]);
    for path in ["/path-canary/..", "/path-canary/%2e%2e"] {
        std::fs::write(&file, format!("[upstream]\nopenai_base_url='https://gateway.example:8443{path}'\nanthropic_base_url='https://gateway.example:8443{path}'\n")).unwrap();
        let report = collect(&cli(&[
            "nemo-relay",
            "--config",
            file.to_str().unwrap(),
            "config",
            "show",
        ]))
        .unwrap();
        for origin in [false, true] {
            for json in [false, true] {
                let output = render(&report, origin, json).unwrap();
                assert!(!output.contains("path-canary"));
                assert!(output.contains("https://gateway.example:8443/"));
            }
        }
    }
}

#[test]
fn config_show_environment_logging_file_flags_keep_correct_sources() {
    let directory = tempfile::tempdir().unwrap();
    let system = directory.path().join("system");
    std::fs::create_dir_all(&system).unwrap();
    let personal = directory.path().join("personal.toml");
    let selected = directory.path().join("selected.toml");
    std::fs::write(&personal, "").unwrap();
    std::fs::write(
        &selected,
        "[logging]\nlevel='trace'\nstderr_format='jsonl'\n",
    )
    .unwrap();
    struct Restore(Option<std::path::PathBuf>);
    impl Drop for Restore {
        fn drop(&mut self) {
            crate::configuration::set_test_system_config_dir(self.0.take());
        }
    }
    let _restore = Restore(crate::configuration::set_test_system_config_dir(Some(
        system.clone(),
    )));
    let _env = EnvScope::set(&[
        ("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", None),
        (
            "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
            Some(system.as_os_str()),
        ),
        ("NEMO_RELAY_LOG_CONFIG_PATH", Some(selected.as_os_str())),
        ("NEMO_RELAY_LOG", None),
        ("NEMO_RELAY_LOG_STDERR", None),
        ("NEMO_RELAY_LOG_STDERR_FORMAT", None),
        ("OPENAI_API_KEY", None),
        ("ANTHROPIC_API_KEY", None),
    ]);
    for (policy, system_level, system_format) in [
        ("", false, false),
        ("stderr_enabled=false\n", false, false),
        ("level='warn'\n", true, false),
        ("stderr_format='jsonl'\n", false, true),
    ] {
        std::fs::write(
            system.join("config.toml"),
            format!("[logging]\n{policy}[daemon.logging]\n{policy}"),
        )
        .unwrap();
        let report = collect(&cli(&[
            "nemo-relay",
            "--config",
            personal.to_str().unwrap(),
            "--log-level",
            "error",
            "--log-stderr-format",
            "human",
            "config",
            "show",
        ]))
        .unwrap();
        for prefix in ["logging", "daemon.logging"] {
            for (field, locked, expected, flag) in [
                (
                    "level",
                    system_level,
                    if system_level { "warn" } else { "error" },
                    "--log-level",
                ),
                (
                    "stderr_format",
                    system_format,
                    if system_format { "jsonl" } else { "human" },
                    "--log-stderr-format",
                ),
            ] {
                let setting = &report.settings[&format!("{prefix}.{field}")];
                assert_eq!(setting.value, expected);
                assert_eq!(
                    setting.origin,
                    if locked {
                        Origin::SystemFile {
                            path: system.join("config.toml"),
                        }
                    } else {
                        Origin::Flag { name: flag.into() }
                    }
                );
            }
        }
    }
}

#[test]
fn config_show_selected_sinks_resolve_after_policy_and_report_surviving_sources() {
    let directory = tempfile::tempdir().unwrap();
    let system = directory.path().join("system");
    std::fs::create_dir_all(&system).unwrap();
    let selected = directory.path().join("logging.toml");
    let personal = directory.path().join("personal.toml");
    let sink = directory.path().join("events.jsonl");
    let other = directory.path().join("other.jsonl");
    std::fs::write(&personal, "").unwrap();
    let _environment = EnvScope::set(&[
        ("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", None),
        (
            "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
            Some(system.as_os_str()),
        ),
        ("NEMO_RELAY_LOG_CONFIG_PATH", None),
        ("NEMO_RELAY_LOG", None),
        ("NEMO_RELAY_LOG_STDERR", None),
        ("NEMO_RELAY_LOG_STDERR_FORMAT", None),
        ("NEMO_RELAY_OPENAI_BASE_URL", None),
        ("NEMO_RELAY_ANTHROPIC_BASE_URL", None),
        ("NEMO_RELAY_OPENAI_AUTH_HEADER", None),
        ("NEMO_RELAY_ANTHROPIC_AUTH_HEADER", None),
        ("OPENAI_API_KEY", None),
        ("ANTHROPIC_API_KEY", None),
    ]);
    struct Restore(Option<std::path::PathBuf>);
    impl Drop for Restore {
        fn drop(&mut self) {
            crate::configuration::set_test_system_config_dir(self.0.take());
        }
    }
    let _restore = Restore(crate::configuration::set_test_system_config_dir(Some(
        system.clone(),
    )));
    // Inherited level, explicit level, full replacement, partial replacement, distinct sink.
    for (selected_fields, policy_fields, distinct, level, source_kind) in [
        ("format='human'", None, false, "info", "selected"),
        (
            "format='human'\nlevel='error'",
            None,
            false,
            "error",
            "selected",
        ),
        (
            "format='human'",
            Some("format='jsonl'"),
            false,
            "info",
            "system",
        ),
        (
            "format='human'\nlevel='error'",
            Some("format='jsonl'"),
            false,
            "error",
            "merged",
        ),
        (
            "format='human'\nlevel='error'",
            Some("level='warn'"),
            false,
            "warn",
            "merged",
        ),
        (
            "format='human'",
            Some("format='jsonl'"),
            true,
            "info",
            "merged",
        ),
    ] {
        std::fs::write(
            &selected,
            format!(
                "[logging]\n[[logging.sinks]]\npath={:?}\n{selected_fields}\n",
                sink.to_str().unwrap()
            ),
        )
        .unwrap();
        let mut policy = String::new();
        for prefix in ["logging", "daemon.logging"] {
            policy.push_str(&format!("[{prefix}]\nlevel='info'\n"));
            if let Some(fields) = policy_fields {
                let path = if distinct { &other } else { &sink };
                policy.push_str(&format!(
                    "[[{prefix}.sinks]]\npath={:?}\n{fields}\n",
                    path.to_str().unwrap()
                ));
            }
        }
        std::fs::write(system.join("config.toml"), policy).unwrap();
        let parsed = cli(&[
            "nemo-relay",
            "--config",
            personal.to_str().unwrap(),
            "--log-config-path",
            selected.to_str().unwrap(),
            "config",
            "show",
            "--origin",
        ]);
        let report = collect(&parsed).unwrap();
        for (daemon, prefix) in [(false, "logging"), (true, "daemon.logging")] {
            let setting = &report.settings[&format!("{prefix}.sinks")];
            let sinks = setting.value.as_array().unwrap();
            let effective = sinks
                .iter()
                .find(|value| value["path"] == sink.to_str().unwrap())
                .unwrap();
            assert_eq!(effective["level"], level);
            let selected_origin = Origin::LoggingFile {
                path: selected.clone(),
                selection: Box::new(Origin::Flag {
                    name: "--log-config-path".into(),
                }),
            };
            let system_origin = Origin::SystemFile {
                path: system.join("config.toml"),
            };
            let expected = match source_kind {
                "selected" => selected_origin,
                "system" => system_origin,
                _ => Origin::Merged {
                    sources: vec![selected_origin, system_origin],
                },
            };
            assert_eq!(setting.origin, expected);
            // Exercise prepared and direct startup resolution against the inspection view.
            let mut startup = parsed.clone();
            startup.command = if daemon {
                cli(&["nemo-relay", "daemon"]).command
            } else {
                cli(&["nemo-relay", "agents", "--json"]).command
            };
            crate::commands::prepare_diagnostic_configuration(&mut startup).unwrap();
            let (runtime, _) = crate::commands::resolve_command_logging_config(&startup).unwrap();
            assert_eq!(
                inspection::logging_values(&runtime)["logging.sinks"],
                setting.value
            );
            let direct = if daemon {
                parsed.logging.resolve_daemon(Some(&personal))
            } else {
                parsed.logging.resolve(Some(&personal))
            }
            .unwrap();
            assert_eq!(
                inspection::logging_values(&direct)["logging.sinks"],
                setting.value
            );
        }
    }
}
