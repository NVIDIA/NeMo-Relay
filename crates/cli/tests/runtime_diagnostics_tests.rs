// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Public executable behavior: diagnostics must preserve ordinary command output and results.
use nemo_relay_diagnostics::DiagnosticSnapshot;
use std::process::Command;

fn command(directory: &std::path::Path) -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_nemo-relay"));
    command
        .current_dir(directory)
        .env("XDG_CONFIG_HOME", directory.join("xdg"));
    for name in [
        "NEMO_RELAY_DIAGNOSTICS",
        "NEMO_RELAY_DIAGNOSTICS_HTTP",
        "NEMO_RELAY_LOG_CONFIG_PATH",
        "NEMO_RELAY_LOG",
        "NEMO_RELAY_LOG_STDERR",
        "NEMO_RELAY_LOG_STDERR_FORMAT",
    ] {
        command.env_remove(name);
    }
    command
}
fn snapshot(stderr: &[u8]) -> DiagnosticSnapshot {
    String::from_utf8_lossy(stderr)
        .lines()
        .find_map(|line| serde_json::from_str(line).ok())
        .expect("explicit final diagnostic snapshot")
}

#[test]
fn final_inspection_preserves_successful_stdout_and_command_exit() {
    let directory = tempfile::tempdir().unwrap();
    let baseline = command(directory.path())
        .args(["completions", "bash"])
        .output()
        .unwrap();
    let inspected = command(directory.path())
        .args([
            "--diagnostics=true",
            "--diagnostics-final",
            "completions",
            "bash",
        ])
        .output()
        .unwrap();
    assert!(baseline.status.success());
    assert_eq!(baseline.status.code(), inspected.status.code());
    assert_eq!(baseline.stdout, inspected.stdout);
    assert!(baseline.stderr.is_empty());
    let page = snapshot(&inspected.stderr);
    assert!(
        page.events
            .iter()
            .any(|event| event.code() == "cli.command_completed")
    );
}

#[test]
fn final_inspection_retains_configuration_failure_and_logging_teardown() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("config.toml");
    std::fs::write(&config, "[upstream]\nresponse_timeout_secs = -1\n").unwrap();
    let run = |enabled: bool| {
        command(directory.path())
            .args([
                "--config",
                config.to_str().unwrap(),
                if enabled {
                    "--diagnostics=true"
                } else {
                    "--diagnostics=false"
                },
                "--diagnostics-final",
                "run",
                "--dry-run",
                "--",
                "example",
            ])
            .output()
            .unwrap()
    };
    let baseline = run(false);
    let inspected = run(true);
    assert!(!baseline.status.success());
    assert_eq!(baseline.status.code(), inspected.status.code());
    assert_eq!(baseline.stdout, inspected.stdout);
    let page = snapshot(&inspected.stderr);
    for code in [
        "cli.configuration_failed",
        "cli.command_failed",
        "logging.shutdown_completed",
    ] {
        assert!(
            page.events.iter().any(|event| event.code() == code),
            "missing {code}"
        );
    }
}

#[cfg(unix)]
#[tokio::test]
async fn daemon_optional_file_sink_preserves_health_and_reports_diagnostic_failure() {
    use std::process::Stdio;
    use std::time::{Duration, Instant};
    struct Child(std::process::Child);
    impl Drop for Child {
        fn drop(&mut self) {
            let _ = self.0.kill();
            let _ = self.0.wait();
        }
    }
    for rotation in ["", "max_file_size_bytes = 4096\nretained_files = 1"] {
        let directory = tempfile::tempdir().unwrap();
        let blocked = directory.path().join("private-path-sentinel");
        std::fs::write(&blocked, "file").unwrap();
        let healthy = directory.path().join("healthy.jsonl");
        let config = directory.path().join("config.toml");
        std::fs::write(&config, format!(
            "[diagnostics]\nenabled = true\n[daemon.logging]\nlevel = 'info'\nstderr_enabled = false\n[[daemon.logging.sinks]]\npath = {}\nfailure_policy = 'optional'\n{rotation}\n[[daemon.logging.sinks]]\npath = {}\n",
            serde_json::to_string(&blocked.join("relay.jsonl")).unwrap(),
            serde_json::to_string(&healthy).unwrap(),
        )).unwrap();
        let port = std::net::TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port();
        let stderr_path = directory.path().join("stderr");
        let mut child = Child(
            command(directory.path())
                .args([
                    "--config",
                    config.to_str().unwrap(),
                    "--diagnostics-final",
                    "daemon",
                    "--port",
                    &port.to_string(),
                ])
                .stdout(Stdio::null())
                .stderr(std::fs::File::create(&stderr_path).unwrap())
                .spawn()
                .unwrap(),
        );
        let client = reqwest::Client::builder()
            .no_proxy()
            .timeout(Duration::from_secs(1))
            .build()
            .unwrap();
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            if let Ok(response) = client
                .get(format!("http://127.0.0.1:{port}/healthz"))
                .send()
                .await
            {
                assert!(response.status().is_success());
                let health: serde_json::Value = response.json().await.unwrap();
                assert_eq!(health["status"], "ok");
                break;
            }
            assert!(
                child.0.try_wait().unwrap().is_none(),
                "{}",
                std::fs::read_to_string(&stderr_path).unwrap()
            );
            assert!(Instant::now() < deadline, "daemon did not become ready");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        // SAFETY: This is the live daemon child owned by this test. SIGINT exercises normal shutdown.
        assert_eq!(unsafe { libc::kill(child.0.id() as i32, libc::SIGINT) }, 0);
        let deadline = Instant::now() + Duration::from_secs(15);
        loop {
            if let Some(status) = child.0.try_wait().unwrap() {
                assert!(status.success());
                break;
            }
            assert!(Instant::now() < deadline, "daemon did not shut down");
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        let stderr = std::fs::read(&stderr_path).unwrap();
        let text = String::from_utf8_lossy(&stderr);
        assert_eq!(
            text.matches("optional logging sink logging.file.0 disabled")
                .count(),
            1
        );
        assert!(!text.contains("private-path-sentinel"));
        let page = snapshot(&stderr);
        assert!(
            page.events
                .iter()
                .any(|event| event.component.key == "logging.file.0"
                    && event.code() == "logging.sink.initialize_failed")
        );
        assert!(
            std::fs::read_to_string(healthy)
                .unwrap()
                .contains("logging_initialized")
        );
    }
}

#[cfg(feature = "__skip-implicit-config")]
#[test]
fn config_inspection_respects_system_diagnostic_policy_before_recording() {
    let directory = tempfile::tempdir().unwrap();
    let system = directory.path().join("system");
    std::fs::create_dir_all(&system).unwrap();
    std::fs::write(
        system.join("config.toml"),
        "[diagnostics]\nenabled=false\nhttp_read=false\n",
    )
    .unwrap();
    let output = command(directory.path())
        .env_remove("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG")
        .env("NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR", &system)
        .env("NEMO_RELAY_DIAGNOSTICS", "true")
        .env("NEMO_RELAY_DIAGNOSTICS_HTTP", "true")
        .args([
            "--diagnostics=true",
            "--diagnostics-http=true",
            "--diagnostics-final",
            "config",
            "show",
            "--origin",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let settings: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    for name in ["diagnostics.enabled", "diagnostics.http_read"] {
        let setting = settings
            .as_array()
            .unwrap()
            .iter()
            .find(|entry| entry["setting"] == name)
            .unwrap();
        assert_eq!(setting["value"], false);
    }
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("diagnostics is disabled"));
    assert!(
        !stderr
            .lines()
            .any(|line| serde_json::from_str::<DiagnosticSnapshot>(line).is_ok())
    );
}

#[cfg(feature = "__skip-implicit-config")]
#[test]
fn config_inspection_redacts_malformed_credentials_in_errors_and_diagnostics() {
    let directory = tempfile::tempdir().unwrap();
    let config = directory.path().join("malformed.toml");
    std::fs::write(
        &config,
        "[upstream]\nopenai_api_key='credential-canary' invalid\n",
    )
    .unwrap();
    let output = command(directory.path())
        .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
        .args([
            "--config",
            config.to_str().unwrap(),
            "--diagnostics=true",
            "--diagnostics-final",
            "config",
            "show",
            "--origin",
            "--json",
        ])
        .output()
        .unwrap();
    assert!(!output.status.success());
    for bytes in [&output.stdout, &output.stderr] {
        assert!(!String::from_utf8_lossy(bytes).contains("credential-canary"));
    }
    let error = String::from_utf8_lossy(&output.stderr);
    assert!(error.contains(config.to_str().unwrap()));
    assert!(error.contains("line 2, column"));
    assert!(
        snapshot(&output.stderr)
            .events
            .iter()
            .any(|event| event.code() == "cli.command_failed")
    );
}

#[cfg(feature = "__skip-implicit-config")]
#[test]
fn config_inspection_separate_logging_matches_runtime_dry_run() {
    let directory = tempfile::tempdir().unwrap();
    let system = directory.path().join("system");
    std::fs::create_dir_all(&system).unwrap();
    std::fs::write(
        system.join("config.toml"),
        format!(
            "[logging]\nstderr_enabled=false\n[[logging.sinks]]\npath={:?}\n",
            directory.path().join("required.jsonl").to_str().unwrap()
        ),
    )
    .unwrap();
    let personal = directory.path().join("personal.toml");
    let logger = directory.path().join("logger.toml");
    std::fs::write(&personal, "[logging]\nlevel='invalid-unused-level'\n").unwrap();
    std::fs::write(&logger, "[logging]\nlevel='warn'\n").unwrap();
    for environment in [false, true] {
        for preview in [false, true] {
            let sink = directory.path().join("required.jsonl");
            if sink.exists() {
                std::fs::remove_file(&sink).unwrap();
            }
            let mut cmd = command(directory.path());
            cmd.env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "0")
                .env("NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR", &system)
                .arg("--config")
                .arg(&personal);
            if environment {
                cmd.env("NEMO_RELAY_LOG_CONFIG_PATH", &logger);
            } else {
                cmd.arg("--log-config-path").arg(&logger);
            }
            if preview {
                cmd.args(["config", "show", "--json"]);
            } else {
                cmd.args([
                    "run",
                    "--dry-run",
                    "--agent",
                    "codex",
                    "--",
                    "/usr/bin/true",
                ]);
            }
            let output = cmd.output().unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            if preview {
                let rows: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
                let settings = rows.as_array().unwrap();
                assert_eq!(
                    settings
                        .iter()
                        .find(|entry| entry["setting"] == "logging.level")
                        .unwrap()["value"],
                    "warn"
                );
                assert!(
                    settings
                        .iter()
                        .find(|entry| entry["setting"] == "logging.sinks")
                        .unwrap()["value"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|entry| entry["path"] == sink.to_str().unwrap())
                );
            } else {
                assert!(sink.exists());
            }
        }
    }
}

#[cfg(feature = "__skip-implicit-config")]
#[test]
fn config_inspection_repair_survives_unreadable_system_diagnostics() {
    let directory = tempfile::tempdir().unwrap();
    let system = directory.path().join("system");
    std::fs::create_dir_all(&system).unwrap();
    let personal = directory.path().join("xdg/nemo-relay/config.toml");
    std::fs::create_dir_all(personal.parent().unwrap()).unwrap();
    for policy in [
        "malformed[",
        "[diagnostics]\nenabled='invalid'\n",
        "[diagnostics.limits]\ndetail_block_bytes=0\n",
    ] {
        std::fs::write(system.join("config.toml"), policy).unwrap();
        let startup = command(directory.path())
            .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "0")
            .env("NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR", &system)
            .args(["agents", "--json"])
            .output()
            .unwrap();
        assert!(!startup.status.success());
        for reset in [false, true] {
            std::fs::write(&personal, "[upstream]\n").unwrap();
            let mut cmd = command(directory.path());
            cmd.env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "0")
                .env("NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR", &system)
                .args([
                    "--diagnostics=true",
                    "--diagnostics-http=true",
                    "--diagnostics-final",
                ]);
            if reset {
                cmd.args(["config", "--reset"]);
            } else {
                cmd.args(["integrations", "refresh", "--dry-run", "--install-dir"])
                    .arg(directory.path().join("install"));
            }
            let output = cmd.output().unwrap();
            assert!(
                output.status.success(),
                "{}",
                String::from_utf8_lossy(&output.stderr)
            );
            assert!(String::from_utf8_lossy(&output.stderr).contains("diagnostics is disabled"));
            if reset {
                assert!(!personal.exists());
            }
        }
    }
}

#[cfg(feature = "__skip-implicit-config")]
#[test]
fn final_inspection_retains_early_configuration_and_logging_failures() {
    let directory = tempfile::tempdir().unwrap();
    let file = directory.path().join("config.toml");
    for (contents, codes) in [
        (
            "[upstream]\nopenai_api_key='parse-canary' invalid\n",
            vec!["cli.configuration_failed", "cli.command_failed"],
        ),
        (
            "[logging]\nlevel='invalid-log-level'\n",
            vec!["cli.command_failed"],
        ),
    ] {
        std::fs::write(&file, contents).unwrap();
        let output = command(directory.path())
            .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
            .args([
                "--config",
                file.to_str().unwrap(),
                "--diagnostics=true",
                "--diagnostics-final",
                "agents",
                "--json",
            ])
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(!String::from_utf8_lossy(&output.stderr).contains("parse-canary"));
        let page = snapshot(&output.stderr);
        for code in codes {
            assert!(
                page.events.iter().any(|event| event.code() == code),
                "missing {code}"
            );
        }
    }
}

#[cfg(feature = "__skip-implicit-config")]
#[test]
fn early_configuration_failure_respects_system_diagnostic_policy() {
    let directory = tempfile::tempdir().unwrap();
    let system = directory.path().join("system");
    std::fs::create_dir_all(&system).unwrap();
    let file = directory.path().join("config.toml");
    std::fs::write(&file, "malformed[").unwrap();
    for policy in ["[diagnostics]\nenabled=false\n", "malformed["] {
        std::fs::write(system.join("config.toml"), policy).unwrap();
        let output = command(directory.path())
            .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "0")
            .env("NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR", &system)
            .args([
                "--config",
                file.to_str().unwrap(),
                "--diagnostics=true",
                "--diagnostics-final",
                "agents",
                "--json",
            ])
            .output()
            .unwrap();
        assert!(!output.status.success());
        assert!(
            !String::from_utf8_lossy(&output.stderr)
                .lines()
                .any(|line| serde_json::from_str::<DiagnosticSnapshot>(line).is_ok())
        );
    }
}

// macOS filesystems reject these filenames before the CLI can inspect them.
#[cfg(all(target_os = "linux", feature = "__skip-implicit-config"))]
#[test]
fn config_inspection_json_handles_non_unicode_source_files() {
    use std::os::unix::ffi::OsStringExt;
    let directory = tempfile::tempdir().unwrap();
    let file = directory
        .path()
        .join(std::ffi::OsString::from_vec(b"config-\xff.toml".to_vec()));
    let logging = directory
        .path()
        .join(std::ffi::OsString::from_vec(b"logging-\xfe.toml".to_vec()));
    std::fs::write(&file, "preset='profile'\n[presets.profile.upstream]\nresponse_timeout_secs=17\n[agents.codex]\ncommand='codex'\n").unwrap();
    std::fs::write(&logging, "[logging]\nlevel='warn'\n").unwrap();
    let output = command(directory.path())
        .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
        .arg("--config")
        .arg(&file)
        .arg("--log-config-path")
        .arg(&logging)
        .args(["config", "show", "--origin", "--json"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let rows: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let rows = rows.as_array().unwrap();
    let setting = |name: &str| rows.iter().find(|row| row["setting"] == name).unwrap();
    assert_eq!(
        setting("agents.codex.command")["origin"]["path"],
        file.to_string_lossy().as_ref()
    );
    assert_eq!(
        setting("upstream.response_timeout_secs")["origin"]["definition"]["path"],
        file.to_string_lossy().as_ref()
    );
    assert_eq!(
        setting("logging.level")["origin"]["path"],
        logging.to_string_lossy().as_ref()
    );
}
