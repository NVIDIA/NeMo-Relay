// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::test_support::EnvScope;

struct SystemDirectory(Option<PathBuf>, Option<std::ffi::OsString>);
impl SystemDirectory {
    fn set(path: PathBuf) -> Self {
        let previous = std::env::var_os("NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR");
        // SAFETY: These tests run in separate nextest processes and already use EnvScope.
        unsafe {
            std::env::set_var("NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR", &path);
        }
        Self(set_test_system_config_dir(Some(path)), previous)
    }
}
impl Drop for SystemDirectory {
    fn drop(&mut self) {
        set_test_system_config_dir(self.0.take());
        // SAFETY: Restore the test-only plugin discovery override before this process exits.
        unsafe {
            match self.1.take() {
                Some(path) => std::env::set_var("NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR", path),
                None => std::env::remove_var("NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR"),
            }
        }
    }
}

#[test]
fn config_inspection_preserves_nested_preset_and_equal_value_origins() {
    let user = Origin::UserFile {
        path: "user.toml".into(),
    };
    let system = Origin::SystemFile {
        path: "system.toml".into(),
    };
    let (value, origins) = presets::resolve_with_origins(vec![
        ("preset = 'team'\n[upstream]\nresponse_timeout_secs = 12\n".parse::<toml::Table>().map(toml::Value::Table).unwrap(), user.clone()),
        ("[presets.team.upstream]\nopenai_base_url = 'https://team.example/v1'\nresponse_timeout_secs = 12\n[upstream]\nresponse_timeout_secs = 12\n".parse::<toml::Table>().map(toml::Value::Table).unwrap(), system.clone()),
    ]).unwrap();
    assert_eq!(
        value["upstream"]["response_timeout_secs"].as_integer(),
        Some(12)
    );
    assert_eq!(origins["upstream.response_timeout_secs"], system.clone());
    assert_eq!(
        origins["upstream.openai_base_url"],
        Origin::Preset {
            name: "team".into(),
            definition: Box::new(system),
            selection: Box::new(user)
        }
    );
    assert!(!origins.keys().any(|key| key.contains("presets")));
}

#[test]
fn config_inspection_system_settings_win_over_environment_and_both_flag_surfaces() {
    let dir = tempfile::tempdir().unwrap();
    let system_dir = dir.path().join("system");
    fs::create_dir_all(&system_dir).unwrap();
    let _system = SystemDirectory::set(system_dir.clone());
    let _env = EnvScope::set(&[
        ("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", None),
        (
            "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
            Some(system_dir.as_os_str()),
        ),
        ("XDG_CONFIG_HOME", Some(dir.path().as_os_str())),
        (
            "NEMO_RELAY_OPENAI_BASE_URL",
            Some(std::ffi::OsStr::new("https://env.example/v1")),
        ),
        (
            "NEMO_RELAY_MAX_HOOK_PAYLOAD_BYTES",
            Some(std::ffi::OsStr::new("300")),
        ),
    ]);
    let user = dir.path().join("custom.toml");
    fs::write(
        &user,
        "[upstream]\nopenai_base_url = 'https://user.example/v1'\n",
    )
    .unwrap();
    fs::write(system_dir.join("config.toml"), "[upstream]\nopenai_base_url = 'https://system.example/v1'\n[upstream.openai_oidc]\nissuer = 'https://issuer.example'\nclient_id = 'system'\n[gateway]\nmax_hook_payload_bytes = 200\n").unwrap();
    let args = GatewayOverrides {
        config: Some(user),
        openai_base_url: Some("https://flag.example/v1".into()),
        max_hook_payload_bytes: Some(400),
        ..Default::default()
    };
    let sources = Origins::from([(
        "upstream.openai_base_url".into(),
        Origin::Flag {
            name: "--openai-base-url".into(),
        },
    )]);
    let report = inspect(&args, &sources, false).unwrap();
    assert_eq!(
        report.settings["upstream.openai_base_url"].value,
        "https://system.example/v1"
    );
    assert!(
        report.settings["upstream.openai_base_url"]
            .origin
            .is_system()
    );
    assert_eq!(report.settings["gateway.max_hook_payload_bytes"].value, 200);
    assert_eq!(report.settings["upstream.openai_oidc"].value, "<redacted>");
    let runtime = resolve_server_config(&args).unwrap();
    assert_eq!(runtime.gateway.openai_base_url, "https://system.example/v1");
    assert!(runtime.gateway.openai_oidc.is_some());
    let run = resolve_run_config(
        &RunOverrides {
            openai_base_url: Some("https://run.example/v1".into()),
            dry_run: true,
            agent: None,
            config: None,
            anthropic_base_url: None,
            gemini_base_url: None,
            chatgpt_codex_base_url: None,
            session_metadata: None,
            plugin_config_path: None,
            print: false,
            command: Vec::new(),
        },
        Some(&args),
    )
    .unwrap();
    assert_eq!(run.gateway.openai_base_url, "https://system.example/v1");
    assert!(run.gateway.openai_oidc.is_some());
}

#[test]
fn config_inspection_reports_environment_flags_clearing_and_redacts_secret_sections() {
    let dir = tempfile::tempdir().unwrap();
    let _system = SystemDirectory::set(dir.path().join("system"));
    let _env = EnvScope::set(&[
        (
            "NEMO_RELAY_OPENAI_BASE_URL",
            Some(std::ffi::OsStr::new("https://env.example/v1")),
        ),
        ("NEMO_RELAY_OPENAI_AUTH_HEADER", None),
        ("NEMO_RELAY_ANTHROPIC_BASE_URL", None),
        ("NEMO_RELAY_ANTHROPIC_AUTH_HEADER", None),
        ("OPENAI_API_KEY", None),
        ("ANTHROPIC_API_KEY", None),
    ]);
    let path = dir.path().join("config.toml");
    fs::write(&path, "[upstream]\nopenai_base_url = 'https://file.example/v1'\nopenai_api_key = 'secret-static-key'\nanthropic_auth_header = 'Bearer secret-header'\n[presets.unused.upstream]\nopenai_api_key = 'inactive-secret'\n").unwrap();
    let args = GatewayOverrides {
        config: Some(path),
        ..Default::default()
    };
    let report = inspect(&args, &Origins::new(), false).unwrap();
    assert_eq!(
        report.settings["upstream.openai_base_url"].value,
        "https://env.example/v1"
    );
    assert!(matches!(
        report.settings["upstream.openai_base_url"].origin,
        Origin::Environment { .. }
    ));
    assert_eq!(
        report.settings["upstream.openai_api_key"].value,
        Value::Null
    );
    assert!(matches!(
        report.settings["upstream.openai_api_key"].origin,
        Origin::Cleared { .. }
    ));
    assert_eq!(
        report.settings["upstream.anthropic_auth_header"].value,
        "<redacted>"
    );
    let output = serde_json::to_string(&report.settings).unwrap();
    for secret in ["secret-static-key", "secret-header", "inactive-secret"] {
        assert!(!output.contains(secret));
    }
    let args = GatewayOverrides {
        openai_base_url: Some("https://flag.example/v1".into()),
        ..args
    };
    let report = inspect(
        &args,
        &Origins::from([(
            "upstream.openai_base_url".into(),
            Origin::Flag {
                name: "--openai-base-url".into(),
            },
        )]),
        false,
    )
    .unwrap();
    assert_eq!(
        report.settings["upstream.openai_base_url"].value,
        "https://flag.example/v1"
    );
    assert!(matches!(
        report.settings["upstream.openai_base_url"].origin,
        Origin::Flag { .. }
    ));
}

#[test]
fn config_inspection_system_logging_replaces_only_explicit_system_fields() {
    let document = "[logging]\nlevel = 'warn'\n"
        .parse::<toml::Table>()
        .map(toml::Value::Table)
        .unwrap();
    let mut logging = LoggingConfig {
        level: nemo_relay_logging::LogLevel::Trace,
        stderr_enabled: false,
        ..Default::default()
    };
    enforce_system_logging_document(&mut logging, &document, "logging").unwrap();
    assert_eq!(logging.level, nemo_relay_logging::LogLevel::Warn);
    assert!(!logging.stderr_enabled);
    assert_eq!(logging.stderr_format, nemo_relay_logging::LogFormat::Human);
}

#[test]
fn config_inspection_file_url_change_retains_credential_clearing_origin() {
    let user = Origin::UserFile {
        path: "user.toml".into(),
    };
    let system = Origin::SystemFile {
        path: "system.toml".into(),
    };
    let document = |raw: &str| toml::Value::Table(raw.parse::<toml::Table>().unwrap());
    let (value, origins) = presets::resolve_with_origins(vec![
        (document("[upstream]\nopenai_base_url = 'https://old.example/v1'\nopenai_api_key = 'secret'\n"), user),
        (document("[upstream]\nopenai_base_url = 'https://system.example/v1'\n"), system.clone()),
        (document("[agents.codex]\ncommand = 'codex'\n"), Origin::Default),
    ]).unwrap();
    assert!(value["upstream"].get("openai_api_key").is_none());
    assert_eq!(
        origins["upstream.openai_api_key"],
        Origin::Cleared {
            by: Box::new(system)
        }
    );
}

#[test]
fn config_inspection_system_defined_presets_remain_overridable_defaults() {
    let _env = EnvScope::set(&[(
        "NEMO_RELAY_OPENAI_BASE_URL",
        Some(std::ffi::OsStr::new("https://env.example/v1")),
    )]);
    let document = |raw: &str| toml::Value::Table(raw.parse::<toml::Table>().unwrap());
    let (value, origins) = presets::resolve_with_origins(vec![
        (
            document("preset = 'team'\n"),
            Origin::UserFile {
                path: "user.toml".into(),
            },
        ),
        (
            document("[presets.team.upstream]\nopenai_base_url = 'https://preset.example/v1'\n"),
            Origin::SystemFile {
                path: "system.toml".into(),
            },
        ),
    ])
    .unwrap();
    let mut config = ResolvedConfig::default();
    apply_file_config(&mut config, value).unwrap();
    config.gateway.system_settings = origins
        .iter()
        .filter(|(_, origin)| origin.is_system())
        .map(|(key, _)| key.clone())
        .collect();
    apply_env_config(&mut config.gateway).unwrap();
    assert_eq!(config.gateway.openai_base_url, "https://env.example/v1");
    assert!(config.gateway.system_settings.is_empty());
}

#[tokio::test]
async fn config_inspection_rejects_credentials_for_a_blocked_environment_destination() {
    let directory = tempfile::tempdir().unwrap();
    let system = directory.path().join("system");
    fs::create_dir_all(&system).unwrap();
    let _system = SystemDirectory::set(system.clone());
    fs::write(system.join("config.toml"), "[upstream]\nopenai_base_url='https://system.example/openai'\nanthropic_base_url='https://system.example/anthropic'\n").unwrap();
    let user = directory.path().join("user.toml");
    fs::write(&user, "").unwrap();
    for mode in ["mismatch", "match", "unset"] {
        let openai = match mode {
            "mismatch" => Some(std::ffi::OsStr::new("https://other.example/openai")),
            "match" => Some(std::ffi::OsStr::new("https://system.example/openai")),
            _ => None,
        };
        let anthropic = match mode {
            "mismatch" => Some(std::ffi::OsStr::new("https://other.example/anthropic")),
            "match" => Some(std::ffi::OsStr::new("https://system.example/anthropic")),
            _ => None,
        };
        let _env = EnvScope::set(&[
            ("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", None),
            (
                "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
                Some(system.as_os_str()),
            ),
            ("NEMO_RELAY_OPENAI_BASE_URL", openai),
            ("NEMO_RELAY_ANTHROPIC_BASE_URL", anthropic),
            (
                "NEMO_RELAY_OPENAI_AUTH_HEADER",
                Some(std::ffi::OsStr::new("Bearer openai-dummy")),
            ),
            (
                "NEMO_RELAY_ANTHROPIC_AUTH_HEADER",
                Some(std::ffi::OsStr::new("Bearer anthropic-dummy")),
            ),
            ("OPENAI_API_KEY", None),
            ("ANTHROPIC_API_KEY", None),
        ]);
        let args = GatewayOverrides {
            config: Some(user.clone()),
            ..Default::default()
        };
        let runtime = resolve_server_config(&args).unwrap();
        let report = inspect(&args, &Origins::new(), false).unwrap();
        for (provider, is_anthropic) in [("openai", false), ("anthropic", true)] {
            let key = format!("upstream.{provider}_auth_header");
            let mut headers = HeaderMap::new();
            crate::upstream_auth::apply(&mut headers, is_anthropic, true, &runtime.gateway)
                .await
                .unwrap();
            if mode == "mismatch" {
                assert!(!headers.contains_key("authorization"));
                assert!(report.settings[&key].value.is_null());
                assert!(!matches!(
                    report.settings[&key].origin,
                    Origin::Environment { .. }
                ));
            } else {
                assert!(headers.contains_key("authorization"));
                assert_eq!(report.settings[&key].value, "<redacted>");
                assert!(matches!(
                    report.settings[&key].origin,
                    Origin::Environment { .. }
                ));
            }
        }
    }
}

#[test]
fn config_inspection_system_credentials_require_a_system_destination() {
    let directory = tempfile::tempdir().unwrap();
    let system = directory.path().join("system");
    fs::create_dir_all(&system).unwrap();
    let _system = SystemDirectory::set(system.clone());
    let user = directory.path().join("user.toml");
    fs::write(&user, "[upstream]\nopenai_base_url='https://user.example/openai'\nanthropic_base_url='https://user.example/anthropic'\n").unwrap();
    let _env = EnvScope::set(&[
        ("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", None),
        (
            "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
            Some(system.as_os_str()),
        ),
        (
            "NEMO_RELAY_OPENAI_BASE_URL",
            Some(std::ffi::OsStr::new("https://env.example/openai")),
        ),
        (
            "NEMO_RELAY_ANTHROPIC_BASE_URL",
            Some(std::ffi::OsStr::new("https://env.example/anthropic")),
        ),
    ]);
    let overrides = GatewayOverrides {
        config: Some(user),
        openai_base_url: Some("https://flag.example/openai".into()),
        anthropic_base_url: Some("https://flag.example/anthropic".into()),
        ..Default::default()
    };
    let run = RunOverrides {
        agent: None,
        config: None,
        openai_base_url: Some("https://run.example/openai".into()),
        anthropic_base_url: Some("https://run.example/anthropic".into()),
        gemini_base_url: None,
        chatgpt_codex_base_url: None,
        session_metadata: None,
        plugin_config_path: None,
        dry_run: true,
        print: false,
        command: Vec::new(),
    };
    for (suffix, value) in [
        ("api_key", "'dummy-key'"),
        ("auth_header", "'Bearer dummy-header'"),
        ("api_key_helper", "{ command='never-run-this-helper' }"),
        (
            "oidc",
            "{ issuer='https://issuer.example', client_id='dummy-client' }",
        ),
    ] {
        fs::write(
            system.join("config.toml"),
            format!("[upstream]\nopenai_{suffix}={value}\nanthropic_{suffix}={value}\n"),
        )
        .unwrap();
        let error = inspect(&overrides, &Origins::new(), false)
            .err()
            .expect("system credentials must not inherit user URLs")
            .to_string();
        assert!(error.contains("upstream.openai_base_url written directly in the system file"));
        assert!(!error.contains("dummy-key"));
        assert!(error.contains(system.join("config.toml").to_str().unwrap()));
        assert!(error.contains("Ask the administrator to add the URL or remove these credentials"));
        assert!(resolve_server_config(&overrides).is_err());
        assert!(resolve_run_config(&run, Some(&overrides)).is_err());
        fs::write(system.join("config.toml"), format!("[upstream]\nopenai_base_url='https://system.example/openai'\nanthropic_{suffix}={value}\n")).unwrap();
        let error = inspect(&overrides, &Origins::new(), false)
            .err()
            .expect("Anthropic credentials also need their own system URL")
            .to_string();
        assert!(error.contains("upstream.anthropic_base_url written directly in the system file"));
        fs::write(system.join("config.toml"), format!("[upstream]\nopenai_base_url='https://system.example/openai'\nanthropic_base_url='https://system.example/anthropic'\nopenai_{suffix}={value}\nanthropic_{suffix}={value}\n")).unwrap();
        let runtime = resolve_run_config(&run, Some(&overrides)).unwrap();
        assert_eq!(
            runtime.gateway.openai_base_url,
            "https://system.example/openai"
        );
        assert_eq!(
            runtime.gateway.anthropic_base_url,
            "https://system.example/anthropic"
        );
        let report = inspect(&overrides, &Origins::new(), false).unwrap();
        for provider in ["openai", "anthropic"] {
            assert_eq!(
                report.settings[&format!("upstream.{provider}_{suffix}")].value,
                "<redacted>"
            );
            assert!(
                report.settings[&format!("upstream.{provider}_base_url")]
                    .origin
                    .is_system()
            );
        }
    }
}

#[test]
fn config_inspection_literal_dotted_keys_do_not_change_system_ownership() {
    let directory = tempfile::tempdir().unwrap();
    let system = directory.path().join("system");
    fs::create_dir_all(&system).unwrap();
    let _system = SystemDirectory::set(system.clone());
    let _env = EnvScope::set(&[
        ("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", None),
        (
            "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
            Some(system.as_os_str()),
        ),
        (
            "NEMO_RELAY_OPENAI_BASE_URL",
            Some(std::ffi::OsStr::new("https://env.example/v1")),
        ),
    ]);
    let user = directory.path().join("user.toml");
    let args = GatewayOverrides {
        config: Some(user.clone()),
        ..Default::default()
    };
    for credentials in [
        "openai_api_key = 'dummy-system-key'",
        "[upstream.openai_api_key_helper]\ncommand = '/usr/bin/true'",
        "[upstream.openai_oidc]\nissuer = 'https://issuer.example'\nclient_id = 'system'",
    ] {
        fs::write(
            system.join("config.toml"),
            format!("[upstream]\nopenai_base_url='https://system.example/v1'\n{credentials}\n"),
        )
        .unwrap();
        fs::write(&user, "\"upstream.openai_base_url\"='ignored'\n\"upstream.openai_api_key\"='ignored'\n\"upstream.openai_api_key_helper\"='ignored'\n\"upstream.openai_oidc\"='ignored'\n").unwrap();
        let runtime = resolve_server_config(&args).unwrap();
        assert_eq!(runtime.gateway.openai_base_url, "https://system.example/v1");
        assert!(runtime.gateway.system_provider_credentials(false));
        let report = inspect(&args, &Origins::new(), false).unwrap();
        assert!(
            report.settings["upstream.openai_base_url"]
                .origin
                .is_system()
        );
    }
    fs::write(
        system.join("config.toml"),
        "\"upstream.openai_base_url\"='ignored'\n",
    )
    .unwrap();
    fs::write(
        &user,
        "[upstream]\nopenai_base_url='https://user.example/v1'\n",
    )
    .unwrap();
    let runtime = resolve_server_config(&args).unwrap();
    assert_eq!(runtime.gateway.openai_base_url, "https://env.example/v1");
    assert!(
        !runtime
            .gateway
            .system_settings
            .contains("upstream.openai_base_url")
    );
    let report = inspect(&args, &Origins::new(), false).unwrap();
    assert!(
        !report.settings["upstream.openai_base_url"]
            .origin
            .is_system()
    );
}

#[tokio::test]
async fn config_inspection_fallback_keys_follow_environment_destination() {
    for anthropic in [false, true] {
        for destination in [
            None,
            Some("https://system.example/v1"),
            Some("https://other.example/v1"),
        ] {
            let _env = EnvScope::set(&[
                (
                    "NEMO_RELAY_OPENAI_BASE_URL",
                    destination.map(std::ffi::OsStr::new),
                ),
                (
                    "NEMO_RELAY_ANTHROPIC_BASE_URL",
                    destination.map(std::ffi::OsStr::new),
                ),
                (
                    "OPENAI_API_KEY",
                    Some(std::ffi::OsStr::new("dummy-fallback")),
                ),
                (
                    "ANTHROPIC_API_KEY",
                    Some(std::ffi::OsStr::new("dummy-fallback")),
                ),
            ]);
            let gateway = GatewayConfig {
                openai_base_url: "https://system.example/v1".into(),
                anthropic_base_url: "https://system.example/v1".into(),
                ..Default::default()
            };
            let mut headers = HeaderMap::new();
            crate::upstream_auth::apply(&mut headers, anthropic, true, &gateway)
                .await
                .unwrap();
            let expected = destination != Some("https://other.example/v1");
            assert_eq!(
                headers.contains_key(if anthropic {
                    "x-api-key"
                } else {
                    "authorization"
                }),
                expected
            );
            let doctor = crate::doctor::UpstreamAuthInfo::from_effective_gateway_auth(&gateway);
            let details = doctor
                .checks
                .iter()
                .find(|check| {
                    check.name
                        == if anthropic {
                            "Anthropic auth"
                        } else {
                            "OpenAI auth"
                        }
                })
                .unwrap();
            assert_eq!(details.details.contains("fallback API key"), expected);
        }
    }
}

#[test]
fn config_inspection_opaque_tables_collect_distinct_origins() {
    let user = Origin::UserFile {
        path: "user.toml".into(),
    };
    let system = Origin::SystemFile {
        path: "system.toml".into(),
    };
    let mut report = Inspection {
        settings: BTreeMap::new(),
        origins: Origins::from([
            ("upstream.openai_oidc.client_id".into(), user.clone()),
            ("upstream.openai_oidc.scopes".into(), user.clone()),
            ("upstream.openai_oidc.issuer".into(), system.clone()),
        ]),
        document: toml::Value::Table(Default::default()),
        system_document: toml::Value::Table(Default::default()),
        unknown_keys: Vec::new(),
    };
    report.insert("upstream.openai_oidc", Value::String("<redacted>".into()));
    assert_eq!(
        report.settings["upstream.openai_oidc"].origin,
        Origin::Merged {
            sources: vec![user.clone(), system]
        }
    );
    report
        .origins
        .insert("upstream.openai_oidc.issuer".into(), user.clone());
    report.insert("upstream.openai_oidc", Value::String("<redacted>".into()));
    assert_eq!(report.settings["upstream.openai_oidc"].origin, user);
}

#[tokio::test]
async fn config_inspection_fallback_keys_match_transport_policy() {
    let directory = tempfile::tempdir().unwrap();
    let _system = SystemDirectory::set(directory.path().join("system"));
    let file = directory.path().join("config.toml");
    let _env = EnvScope::set(&[
        ("NEMO_RELAY_OPENAI_BASE_URL", None),
        ("NEMO_RELAY_ANTHROPIC_BASE_URL", None),
        ("NEMO_RELAY_OPENAI_AUTH_HEADER", None),
        ("NEMO_RELAY_ANTHROPIC_AUTH_HEADER", None),
        (
            "OPENAI_API_KEY",
            Some(std::ffi::OsStr::new("dummy-fallback")),
        ),
        (
            "ANTHROPIC_API_KEY",
            Some(std::ffi::OsStr::new("dummy-fallback")),
        ),
    ]);
    for url in [
        "https://model.example/v1",
        "http://localhost:8000/v1",
        "http://127.0.0.1:8000/v1",
        "http://[::1]:8000/v1",
        "http://model.internal:8000/v1",
    ] {
        fs::write(&file, format!("[upstream]\nopenai_base_url={url:?}\nanthropic_base_url={url:?}\ninsecure_http_model_hosts=['model.internal']\n")).unwrap();
        let args = GatewayOverrides {
            config: Some(file.clone()),
            ..Default::default()
        };
        let runtime = resolve_server_config(&args).unwrap();
        let report = inspect(&args, &Origins::new(), false).unwrap();
        let doctor = crate::doctor::UpstreamAuthInfo::from_effective_gateway_auth(&runtime.gateway);
        let eligible = !url.contains("model.internal");
        for (provider, anthropic, check) in [
            ("openai", false, "OpenAI auth"),
            ("anthropic", true, "Anthropic auth"),
        ] {
            let mut headers = HeaderMap::new();
            crate::upstream_auth::apply_for_destination(
                &mut headers,
                url,
                anthropic,
                true,
                &runtime.gateway,
            )
            .await
            .unwrap();
            assert_eq!(!headers.is_empty(), eligible);
            assert_eq!(
                !report.settings[&format!("upstream.{provider}_api_key")]
                    .value
                    .is_null(),
                eligible
            );
            assert_eq!(
                doctor
                    .checks
                    .iter()
                    .find(|entry| entry.name == check)
                    .unwrap()
                    .details
                    .contains("fallback API key"),
                eligible
            );
        }
    }
}

#[tokio::test]
async fn config_inspection_invalid_fallback_keys_fail_without_exposing_the_key() {
    let directory = tempfile::tempdir().unwrap();
    let _system = SystemDirectory::set(directory.path().join("system"));
    let file = directory.path().join("config.toml");
    fs::write(&file, "").unwrap();
    let _env = EnvScope::set(&[
        ("NEMO_RELAY_OPENAI_BASE_URL", None),
        ("NEMO_RELAY_ANTHROPIC_BASE_URL", None),
        ("NEMO_RELAY_OPENAI_AUTH_HEADER", None),
        ("NEMO_RELAY_ANTHROPIC_AUTH_HEADER", None),
        (
            "OPENAI_API_KEY",
            Some(std::ffi::OsStr::new("dummy-invalid canary")),
        ),
        (
            "ANTHROPIC_API_KEY",
            Some(std::ffi::OsStr::new("dummy-invalid canary")),
        ),
    ]);
    let args = GatewayOverrides {
        config: Some(file),
        ..Default::default()
    };
    let runtime = resolve_server_config(&args).unwrap();
    let error = inspect(&args, &Origins::new(), false)
        .err()
        .expect("invalid fallback must fail inspection")
        .to_string();
    assert!(!error.contains("dummy-invalid"));
    let doctor = crate::doctor::UpstreamAuthInfo::from_effective_gateway_auth(&runtime.gateway);
    for anthropic in [false, true] {
        let mut headers = HeaderMap::new();
        let error = crate::upstream_auth::apply(&mut headers, anthropic, true, &runtime.gateway)
            .await
            .unwrap_err();
        assert!(!error.to_string().contains("dummy-invalid"));
        assert!(headers.is_empty());
    }
    assert!(
        doctor
            .checks
            .iter()
            .filter(|check| check.name.ends_with(" auth"))
            .all(|check| check.status == crate::doctor::Status::Fail)
    );
    assert!(
        !serde_json::to_string(&doctor)
            .unwrap()
            .contains("dummy-invalid")
    );
}

#[test]
fn config_inspection_same_url_flag_keeps_header_without_environment_url() {
    let directory = tempfile::tempdir().unwrap();
    let _system = SystemDirectory::set(directory.path().join("system"));
    let file = directory.path().join("config.toml");
    fs::write(&file, "[upstream]\nopenai_base_url='https://file.example/v1'\nanthropic_base_url='https://file.example/v1'\n").unwrap();
    let _env = EnvScope::set(&[
        ("NEMO_RELAY_OPENAI_BASE_URL", None),
        ("NEMO_RELAY_ANTHROPIC_BASE_URL", None),
        (
            "NEMO_RELAY_OPENAI_AUTH_HEADER",
            Some(std::ffi::OsStr::new("Bearer dummy-header")),
        ),
        (
            "NEMO_RELAY_ANTHROPIC_AUTH_HEADER",
            Some(std::ffi::OsStr::new("Bearer dummy-header")),
        ),
    ]);
    for url in ["https://file.example/v1", "https://other.example/v1"] {
        let args = GatewayOverrides {
            config: Some(file.clone()),
            openai_base_url: Some(url.into()),
            anthropic_base_url: Some(url.into()),
            ..Default::default()
        };
        let runtime = resolve_server_config(&args).unwrap();
        let retained = url == "https://file.example/v1";
        assert_eq!(runtime.gateway.openai_auth_header.is_some(), retained);
        assert_eq!(runtime.gateway.anthropic_auth_header.is_some(), retained);
    }
}

#[test]
fn config_inspection_doctor_keeps_invalid_fallback_failure_with_ignored_oidc() {
    let directory = tempfile::tempdir().unwrap();
    let _system = SystemDirectory::set(directory.path().join("system"));
    let file = directory.path().join("config.toml");
    fs::write(&file, "[upstream.openai_oidc]\nissuer='https://issuer.example'\nclient_id='dummy'\n[upstream.anthropic_oidc]\nissuer='https://issuer.example'\nclient_id='dummy'\n").unwrap();
    for token in [Some("invalid canary"), Some("valid-canary"), None] {
        let _env = EnvScope::set(&[
            (
                "NEMO_RELAY_OPENAI_BASE_URL",
                Some(std::ffi::OsStr::new("https://other.example/v1")),
            ),
            (
                "NEMO_RELAY_ANTHROPIC_BASE_URL",
                Some(std::ffi::OsStr::new("https://other.example/v1")),
            ),
            ("NEMO_RELAY_OPENAI_AUTH_HEADER", None),
            ("NEMO_RELAY_ANTHROPIC_AUTH_HEADER", None),
            ("OPENAI_API_KEY", token.map(std::ffi::OsStr::new)),
            ("ANTHROPIC_API_KEY", token.map(std::ffi::OsStr::new)),
        ]);
        let config = resolve_server_config(&GatewayOverrides {
            config: Some(file.clone()),
            ..Default::default()
        })
        .unwrap();
        let info = crate::doctor::UpstreamAuthInfo::from_effective_gateway_auth(&config.gateway);
        assert_eq!(info.checks.len(), 2);
        for check in &info.checks {
            assert_eq!(
                check.status,
                if token == Some("invalid canary") {
                    crate::doctor::Status::Fail
                } else {
                    crate::doctor::Status::Warn
                }
            );
            assert!(check.details.contains("was ignored"));
            assert_eq!(
                check.details.contains("is invalid"),
                token == Some("invalid canary")
            );
        }
        assert!(!serde_json::to_string(&info).unwrap().contains("canary"));
    }
}

#[cfg(unix)]
#[test]
fn config_inspection_origin_paths_serialize_without_unicode_panics() {
    use std::os::unix::ffi::OsStringExt;
    let path = PathBuf::from(std::ffi::OsString::from_vec(b"config-\xff.toml".to_vec()));
    for origin in [
        Origin::UserFile { path: path.clone() },
        Origin::ExplicitFile { path: path.clone() },
        Origin::SystemFile { path: path.clone() },
        Origin::LoggingFile {
            path: path.clone(),
            selection: Box::new(Origin::Default),
        },
    ] {
        let value = serde_json::to_value(origin).unwrap();
        assert_eq!(value["path"], path.to_string_lossy().as_ref());
    }
}

#[cfg(feature = "__skip-implicit-config")]
#[test]
fn config_inspection_system_directory_redirects_and_restores_plugin_discovery() {
    let directory = tempfile::tempdir().unwrap();
    let original = directory.path().join("original");
    let isolated = directory.path().join("isolated");
    let _env = EnvScope::set(&[
        (
            "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
            Some(original.as_os_str()),
        ),
        ("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", None),
    ]);
    {
        let _system = SystemDirectory::set(isolated.clone());
        assert_eq!(system_config_dir(), isolated);
        assert_eq!(nemo_relay_plugin_host::system_config_dir(), isolated);
    }
    assert_eq!(nemo_relay_plugin_host::system_config_dir(), original);
}
