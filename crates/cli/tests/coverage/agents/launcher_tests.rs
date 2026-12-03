// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use crate::configuration::{AgentCommandConfig, GatewayConfig};
#[cfg(unix)]
use crate::events::AgentKind;
use crate::hooks::generated_hooks;
use std::ffi::OsString;
use std::sync::Mutex;

fn current_dir_lock() -> &'static Mutex<()> {
    &crate::test_support::CWD_TEST_LOCK
}

struct EnvScope {
    _guard: std::sync::MutexGuard<'static, ()>,
    values: Vec<(&'static str, Option<OsString>)>,
}

impl EnvScope {
    fn set(values: &[(&'static str, Option<&std::ffi::OsStr>)]) -> Self {
        crate::test_support::enable_operational_logs();
        let guard = crate::test_support::ENV_TEST_LOCK
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let previous = values
            .iter()
            .map(|(key, _)| (*key, std::env::var_os(key)))
            .collect::<Vec<_>>();
        for (key, value) in values {
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
        Self {
            _guard: guard,
            values: previous,
        }
    }

    fn without_managed_bootstrap() -> Self {
        Self::set(&[
            (crate::bootstrap::state::BOOTSTRAP_STATE_DIR_ENV, None),
            ("NEMO_RELAY_BOOTSTRAP_SHUTDOWN_TOKEN", None),
            (crate::configuration::BOOTSTRAP_FINGERPRINT_ENV, None),
        ])
    }
}

impl Drop for EnvScope {
    fn drop(&mut self) {
        for (key, value) in self.values.drain(..) {
            unsafe {
                match value {
                    Some(value) => std::env::set_var(key, value),
                    None => std::env::remove_var(key),
                }
            }
        }
    }
}

struct DropSignal(Option<oneshot::Sender<()>>);

impl Drop for DropSignal {
    fn drop(&mut self) {
        if let Some(sender) = self.0.take() {
            let _ = sender.send(());
        }
    }
}

#[test]
fn infers_agent_from_command_or_uses_override() {
    let command = RunOverrides {
        chatgpt_codex_base_url: None,
        agent: None,
        config: None,
        openai_base_url: None,
        anthropic_base_url: None,
        session_metadata: None,
        plugin_config_path: None,
        dry_run: false,
        print: false,
        command: vec!["/usr/bin/codex".into()],
    };
    let (agent, argv) = resolve_agent_and_argv(&command, &AgentConfigs::default()).unwrap();
    assert_eq!(agent, CodingAgent::Codex);
    assert_eq!(argv, vec!["/usr/bin/codex"]);

    let command = RunOverrides {
        chatgpt_codex_base_url: None,
        agent: Some(CodingAgent::ClaudeCode),
        command: vec!["wrapper".into()],
        ..command
    };
    let (agent, _) = resolve_agent_and_argv(&command, &AgentConfigs::default()).unwrap();
    assert_eq!(agent, CodingAgent::ClaudeCode);
}

// pi was added to `CodingAgent` without being added here, so `nemo-relay run -- pi`
// failed while the identical Claude and Codex forms worked -- and the error named
// only those two, so nothing pointed at the cause.
#[test]
fn infers_pi_from_a_bare_name_a_path_or_a_windows_suffix() {
    for command in [
        "pi",
        "/usr/local/bin/pi",
        "PI",
        "pi.exe",
        r"C:\tools\pi.cmd",
    ] {
        assert_eq!(
            CodingAgent::infer(command),
            Some(CodingAgent::Pi),
            "should infer pi from {command}"
        );
    }
    // Not a false positive magnet: only the exact basename counts.
    for command in ["pip", "pipx", "mypi", "pi-sbx"] {
        assert_eq!(CodingAgent::infer(command), None, "{command} is not pi");
    }
}

#[test]
fn uses_configured_command_when_no_argv_is_supplied() {
    let agents = AgentConfigs {
        codex: AgentCommandConfig {
            command: Some("codex --full-auto".into()),
        },
        ..AgentConfigs::default()
    };
    let command = RunOverrides {
        chatgpt_codex_base_url: None,
        agent: Some(CodingAgent::Codex),
        config: None,
        openai_base_url: None,
        anthropic_base_url: None,
        session_metadata: None,
        plugin_config_path: None,
        dry_run: false,
        print: false,
        command: vec![],
    };

    let (agent, argv) = resolve_agent_and_argv(&command, &agents).unwrap();

    assert_eq!(agent, CodingAgent::Codex);
    assert_eq!(argv, vec!["codex", "--full-auto"]);
}

#[test]
fn inference_failure_has_actionable_message() {
    let command = RunOverrides {
        chatgpt_codex_base_url: None,
        agent: None,
        config: None,
        openai_base_url: None,
        anthropic_base_url: None,
        session_metadata: None,
        plugin_config_path: None,
        dry_run: false,
        print: false,
        command: vec!["my-agent".into()],
    };

    let error = resolve_agent_and_argv(&command, &AgentConfigs::default())
        .unwrap_err()
        .to_string();

    assert!(error.contains("pass --agent claude"));
}

#[test]
fn missing_command_without_agent_errors() {
    // Bare `nemo-relay run` (no command, no --agent) errors — we have nothing to spawn and no
    // argv[0] to infer an agent from. With --agent set, we fall back to the agent's default
    // binary name (for example, `codex`), so that branch is exercised in the resolution test
    // below rather than here.
    let command = RunOverrides {
        chatgpt_codex_base_url: None,
        agent: None,
        config: None,
        openai_base_url: None,
        anthropic_base_url: None,
        session_metadata: None,
        plugin_config_path: None,
        dry_run: false,
        print: false,
        command: vec![],
    };

    let error = resolve_agent_and_argv(&command, &AgentConfigs::default())
        .unwrap_err()
        .to_string();

    assert!(error.contains("missing command"));
}

#[test]
fn agent_without_configured_command_falls_back_to_default_binary() {
    // `--agent codex` with no `[agents.codex] command = "..."` override resolves to the
    // default executable name on $PATH.
    let command = RunOverrides {
        chatgpt_codex_base_url: None,
        agent: Some(CodingAgent::Codex),
        config: None,
        openai_base_url: None,
        anthropic_base_url: None,
        session_metadata: None,
        plugin_config_path: None,
        dry_run: false,
        print: false,
        command: vec![],
    };

    let (agent, argv) = resolve_agent_and_argv(&command, &AgentConfigs::default()).unwrap();
    assert_eq!(agent, CodingAgent::Codex);
    assert_eq!(argv, vec!["codex"]);
}

#[test]
fn agent_with_passthrough_args_appends_to_configured_command() {
    // The easy-path uses this code path: `nemo-relay codex -- --model X` resolves to the
    // configured (or default) codex command with `--model X` appended.
    let command = RunOverrides {
        chatgpt_codex_base_url: None,
        agent: Some(CodingAgent::Codex),
        config: None,
        openai_base_url: None,
        anthropic_base_url: None,
        session_metadata: None,
        plugin_config_path: None,
        dry_run: false,
        print: false,
        command: vec!["--model".into(), "openai/openai/gpt-5.1-codex".into()],
    };

    let (_, argv) = resolve_agent_and_argv(&command, &AgentConfigs::default()).unwrap();
    assert_eq!(
        argv,
        vec!["codex", "--model", "openai/openai/gpt-5.1-codex"]
    );
}

#[test]
fn default_and_configured_command_helpers_cover_empty_and_all_agents() {
    assert_eq!(default_command_for(CodingAgent::ClaudeCode), "claude");
    assert_eq!(default_command_for(CodingAgent::Codex), "codex");

    let agents = AgentConfigs {
        codex: AgentCommandConfig {
            command: Some("   ".into()),
        },
        ..AgentConfigs::default()
    };
    assert!(configured_command(CodingAgent::Codex, &agents).is_none());
}

#[test]
fn prepares_codex_config_overrides() {
    let _guard = current_dir_lock().lock().unwrap();
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };
    let prepared = PreparedAgentLaunch::new(
        CodingAgent::Codex,
        vec!["codex".into()],
        "http://127.0.0.1:1234",
        &resolved,
        false,
    )
    .unwrap();

    assert!(!prepared.argv.iter().any(|arg| arg == "--profile"));
    assert!(prepared.argv.contains(&"features.hooks=true".into()));
    assert!(
        prepared
            .argv
            .contains(&"features.multi_agent_v2.enabled=false".into())
    );
    assert!(
        prepared
            .argv
            .iter()
            .any(|arg| arg == "model_provider=\"nemo-relay-openai\"")
    );
    assert!(
        prepared
            .argv
            .iter()
            .any(|arg| arg.contains("model_providers.nemo-relay-openai")
                && arg.contains("base_url=\"http://127.0.0.1:1234/v1\"")
                // Codex sends its own credentials (ChatGPT-Plus OAuth or OPENAI_API_KEY).
                // When OPENAI_API_KEY is in the environment the gateway substitutes it;
                // otherwise codex's own auth is forwarded as-is.
                && arg.contains("requires_openai_auth=true")
                && arg.contains("supports_websockets=false")
                && arg.contains("env_http_headers")
                && arg.contains(crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_HEADER)
                && arg.contains(crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_ENV))
    );
    assert!(
        !prepared
            .argv
            .iter()
            .any(|arg| arg.contains(prepared.proxy_credential.expose()))
    );
    assert!(prepared.env.contains(&(
        crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_ENV.into(),
        prepared.proxy_credential.expose().into()
    )));
    assert!(
        prepared
            .secret_env_names
            .contains(&crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_ENV.into())
    );
    assert!(
        !prepared
            .argv
            .iter()
            .any(|arg| arg.contains("model_providers.openai"))
    );
    assert!(
        prepared
            .argv
            .iter()
            .any(|arg| arg.contains("hooks.SessionStart"))
    );
    let trust = prepared
        .argv
        .iter()
        .find(|arg| arg.starts_with("hooks.state={"))
        .unwrap();
    let expected_hooks = generated_hooks(CodingAgent::Codex, "ignored")["hooks"]
        .as_object()
        .unwrap()
        .len();
    assert_eq!(
        trust.matches("trusted_hash=\"sha256:").count(),
        expected_hooks
    );
    assert_eq!(trust.matches("enabled=true").count(), expected_hooks);
    assert!(
        prepared
            .env
            .contains(&(crate::configuration::TRANSPARENT_RUN_ENV.into(), "1".into()))
    );
    let path = prepared
        .env
        .iter()
        .find_map(|(name, value)| (name == "PATH").then_some(value))
        .expect("transparent run should set PATH for hook subprocesses");
    let current_exe_dir = std::env::current_exe()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf();
    let entries = std::env::split_paths(path).collect::<Vec<_>>();
    assert!(entries.iter().any(|entry| entry == &current_exe_dir));
    if !std::env::var_os("PATH")
        .as_deref()
        .map(std::env::split_paths)
        .into_iter()
        .flatten()
        .any(|entry| entry == current_exe_dir)
    {
        assert_eq!(entries.last(), Some(&current_exe_dir));
    }
    prepared.restore().unwrap();
}

#[cfg(windows)]
#[test]
fn codex_hook_scripts_preserve_stdin_arguments_and_exit_status() {
    use std::io::Write;
    use std::process::Stdio;

    let temp = tempfile::tempdir().unwrap();
    let directory = temp.path().join("hook 'é’ directory");
    std::fs::create_dir(&directory).unwrap();
    let relay = directory.join("relay.cmd");
    std::fs::write(&relay, "@echo off\r\n@echo %*\r\n@more\r\n@exit /b 7\r\n").unwrap();
    let config = directory.join("config.json");
    let commands = crate::hooks::transparent_hook_forward_commands_with_config(
        &relay,
        CodingAgent::Codex,
        &config,
    )
    .unwrap();
    for (event, policy) in [("Stop", "--fail-open"), ("PreToolUse", "--fail-closed")] {
        let mut child = std::process::Command::new("powershell.exe")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                commands.for_event(event),
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        child
            .stdin
            .take()
            .unwrap()
            .write_all(b"{\"probe\":true}\n")
            .unwrap();
        let output = child.wait_with_output().unwrap();
        assert_eq!(output.status.code(), Some(7), "{output:?}");
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(stdout.contains(policy), "{stdout}");
        assert!(stdout.contains("--transparent-run"), "{stdout}");
        assert!(stdout.contains("config.json"), "{stdout}");
        assert!(stdout.contains("{\"probe\":true}"), "{stdout}");
    }
    std::fs::remove_file(&relay).unwrap();
    for (event, succeeds) in [("Stop", true), ("PreToolUse", false)] {
        let output = std::process::Command::new("powershell.exe")
            .args([
                "-NoProfile",
                "-NonInteractive",
                "-Command",
                commands.for_event(event),
            ])
            .output()
            .unwrap();
        assert_eq!(output.status.success(), succeeds, "{output:?}");
    }
}

#[cfg(windows)]
#[test]
fn codex_hook_scripts_reject_overlong_commands_before_writing() {
    let config = std::path::PathBuf::from("x".repeat(8_000)).join("config.json");
    let error = crate::hooks::transparent_hook_forward_commands_with_config(
        std::path::Path::new("relay.exe"),
        CodingAgent::Codex,
        &config,
    )
    .unwrap_err();
    assert!(error.contains("safety limit"), "{error}");
}

#[cfg(windows)]
#[tokio::test]
async fn codex_batch_launch_accepts_full_hook_configuration() {
    let temp = tempfile::tempdir().unwrap();
    let shim = temp.path().join("codex.cmd");
    std::fs::write(&shim, "@echo off\r\n@echo launched\r\n").unwrap();
    let prepared = PreparedAgentLaunch::new(
        CodingAgent::Codex,
        vec![
            shim.display().to_string().replace('\\', "/"),
            "exec".into(),
            "ping".into(),
        ],
        "http://127.0.0.1:1234",
        &ResolvedConfig::default(),
        false,
    )
    .unwrap();
    let output = crate::process::tokio_command(&prepared.argv)
        .output()
        .await
        .unwrap();
    assert!(output.status.success(), "batch launch failed: {output:?}");
    assert_eq!(String::from_utf8_lossy(&output.stdout).trim(), "launched");
    for policy in ["--fail-open", "--fail-closed"] {
        let script =
            std::fs::read_to_string(prepared.temp_dirs[0].join(format!("{policy}.ps1"))).unwrap();
        assert!(script.contains(policy));
        assert!(script.contains("--transparent-run"));
        assert!(script.contains("exit $LASTEXITCODE"));
    }
    let root = prepared.temp_dirs[0].clone();
    prepared.restore().unwrap();
    assert!(!root.exists());
}

#[cfg(unix)]
#[test]
fn transparent_hook_directories_load_under_permissive_umasks() {
    use std::os::unix::fs::PermissionsExt;

    struct UmaskGuard(libc::mode_t);
    impl Drop for UmaskGuard {
        fn drop(&mut self) {
            // SAFETY: Restore the process umask while the environment-test mutex is held.
            unsafe { libc::umask(self.0) };
        }
    }
    let _lock = crate::test_support::ENV_TEST_LOCK
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let _cwd = current_dir_lock().lock().unwrap();
    for mask in [0o002, 0o000] {
        // SAFETY: Serialize process-global umask changes with the environment-test mutex.
        let _mask = UmaskGuard(unsafe { libc::umask(mask) });
        for agent in [CodingAgent::Codex, CodingAgent::ClaudeCode] {
            let prepared = PreparedAgentLaunch::new(
                agent,
                vec![default_command_for(agent).into()],
                "http://127.0.0.1:1234",
                &ResolvedConfig::default(),
                false,
            )
            .unwrap();
            let root = &prepared.temp_dirs[0];
            assert_eq!(
                std::fs::metadata(root).unwrap().permissions().mode() & 0o777,
                0o700
            );
            crate::hooks::HookCommandConfig::load(&root.join(".nemo-relay-hook-config.json"))
                .expect("generated transparent hooks must be able to load their configuration");
            let root = root.clone();
            prepared.restore().unwrap();
            assert!(!root.exists());
        }
    }
}

#[test]
fn prepares_codex_config_overrides_in_exec_scope() {
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };
    let prepared = PreparedAgentLaunch::new(
        CodingAgent::Codex,
        vec![
            "codex".into(),
            "--profile".into(),
            "root".into(),
            "exec".into(),
            "--config".into(),
            "mcp_servers.example.url=\"http://127.0.0.1:9902\"".into(),
            "inspect the workspace".into(),
        ],
        "http://127.0.0.1:1234",
        &resolved,
        false,
    )
    .unwrap();

    let exec_index = prepared.argv.iter().position(|arg| arg == "exec").unwrap();
    let provider_index = prepared
        .argv
        .iter()
        .position(|arg| arg == "model_provider=\"nemo-relay-openai\"")
        .unwrap();
    assert!(provider_index > exec_index);
    assert!(
        provider_index
            < prepared
                .argv
                .iter()
                .position(|arg| arg.starts_with("mcp_servers.example.url="))
                .unwrap()
    );
}

#[test]
fn prepares_codex_config_overrides_after_full_auto_in_exec_scope() {
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };
    let prepared = PreparedAgentLaunch::new(
        CodingAgent::Codex,
        vec![
            "codex".into(),
            "--full-auto".into(),
            "exec".into(),
            "--config".into(),
            "mcp_servers.example.url=\"http://127.0.0.1:9902\"".into(),
            "inspect the workspace".into(),
        ],
        "http://127.0.0.1:1234",
        &resolved,
        false,
    )
    .unwrap();

    let exec_index = prepared.argv.iter().position(|arg| arg == "exec").unwrap();
    let provider_index = prepared
        .argv
        .iter()
        .position(|arg| arg == "model_provider=\"nemo-relay-openai\"")
        .unwrap();
    assert!(provider_index > exec_index);
    assert!(
        provider_index
            < prepared
                .argv
                .iter()
                .position(|arg| arg.starts_with("mcp_servers.example.url="))
                .unwrap()
    );
}

#[test]
fn prepares_codex_config_overrides_in_fork_scope() {
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };
    let prepared = PreparedAgentLaunch::new(
        CodingAgent::Codex,
        vec![
            "codex".into(),
            "exec".into(),
            "--model".into(),
            "gpt-5.4".into(),
            "fork".into(),
            "0198d672-f123-4567-89ab-cdef01234567".into(),
            "--config".into(),
            "mcp_servers.example.url=\"http://127.0.0.1:9902\"".into(),
            "continue".into(),
        ],
        "http://127.0.0.1:1234",
        &resolved,
        false,
    )
    .unwrap();

    let fork_index = prepared.argv.iter().position(|arg| arg == "fork").unwrap();
    let provider_index = prepared
        .argv
        .iter()
        .position(|arg| arg == "model_provider=\"nemo-relay-openai\"")
        .unwrap();
    assert!(provider_index > fork_index);
    assert!(
        provider_index
            < prepared
                .argv
                .iter()
                .position(|arg| arg == "0198d672-f123-4567-89ab-cdef01234567")
                .unwrap()
    );
}

#[test]
fn prepares_codex_config_overrides_in_resume_scope() {
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };
    let prepared = PreparedAgentLaunch::new(
        CodingAgent::Codex,
        vec![
            "codex".into(),
            "exec".into(),
            "resume".into(),
            "0198d672-f123-4567-89ab-cdef01234567".into(),
            "--config".into(),
            "mcp_servers.example.url=\"http://127.0.0.1:9902\"".into(),
            "continue".into(),
        ],
        "http://127.0.0.1:1234",
        &resolved,
        false,
    )
    .unwrap();

    let resume_index = prepared
        .argv
        .iter()
        .position(|arg| arg == "resume")
        .unwrap();
    let provider_index = prepared
        .argv
        .iter()
        .position(|arg| arg == "model_provider=\"nemo-relay-openai\"")
        .unwrap();
    assert!(provider_index > resume_index);
    assert!(
        provider_index
            < prepared
                .argv
                .iter()
                .position(|arg| arg == "0198d672-f123-4567-89ab-cdef01234567")
                .unwrap()
    );
}

#[test]
fn prepares_codex_config_overrides_in_review_scope() {
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };
    let prepared = PreparedAgentLaunch::new(
        CodingAgent::Codex,
        vec![
            "codex".into(),
            "exec".into(),
            "--model".into(),
            "gpt-5.4".into(),
            "review".into(),
            "--config".into(),
            "mcp_servers.example.url=\"http://127.0.0.1:9902\"".into(),
            "inspect the workspace".into(),
        ],
        "http://127.0.0.1:1234",
        &resolved,
        false,
    )
    .unwrap();

    let review_index = prepared
        .argv
        .iter()
        .position(|argument| argument == "review")
        .unwrap();
    let provider_index = prepared
        .argv
        .iter()
        .position(|argument| argument == "model_provider=\"nemo-relay-openai\"")
        .unwrap();
    assert!(provider_index > review_index);
    assert!(
        provider_index
            < prepared
                .argv
                .iter()
                .position(|argument| argument.starts_with("mcp_servers.example.url="))
                .unwrap()
    );
}

#[test]
fn prepares_codex_config_at_root_for_non_exec_command_with_exec_argument() {
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };
    let prepared = PreparedAgentLaunch::new(
        CodingAgent::Codex,
        vec!["codex".into(), "mcp".into(), "remove".into(), "exec".into()],
        "http://127.0.0.1:1234",
        &resolved,
        false,
    )
    .unwrap();

    assert_eq!(prepared.argv[0], "codex");
    assert_eq!(prepared.argv[1], "--config");
    let provider_index = prepared
        .argv
        .iter()
        .position(|argument| argument == "model_provider=\"nemo-relay-openai\"")
        .unwrap();
    let mcp_index = prepared
        .argv
        .iter()
        .position(|argument| argument == "mcp")
        .unwrap();
    assert!(provider_index < mcp_index);
    assert_eq!(&prepared.argv[mcp_index..], ["mcp", "remove", "exec"]);
}

#[test]
fn prepares_codex_config_overrides_with_versioned_trailing_slash_gateway_url() {
    let _guard = current_dir_lock().lock().unwrap();
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };
    let prepared = PreparedAgentLaunch::new(
        CodingAgent::Codex,
        vec!["codex".into()],
        "http://127.0.0.1:1234/",
        &resolved,
        false,
    )
    .unwrap();

    assert!(prepared.argv.iter().any(|arg| {
        arg.contains("model_providers.nemo-relay-openai")
            && arg.contains("base_url=\"http://127.0.0.1:1234/v1\"")
    }));
}

#[test]
fn prepares_codex_with_hooks_when_auth_missing() {
    let _guard = current_dir_lock().lock().unwrap();
    let temp = tempfile::tempdir().unwrap();
    let _env = EnvScope::set(&[
        ("OPENAI_API_KEY", None),
        ("HOME", Some(temp.path().as_os_str())),
        ("USERPROFILE", None),
    ]);
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };

    let prepared = PreparedAgentLaunch::new(
        CodingAgent::Codex,
        vec!["codex".into()],
        "http://127.0.0.1:1234",
        &resolved,
        false,
    )
    .unwrap();

    assert!(prepared.argv.iter().any(|arg| arg == "features.hooks=true"));
}

#[test]
fn codex_session_hook_trust_matches_codex_discovery_identity() {
    let generated = generated_hooks(CodingAgent::Codex, "echo relay-probe");
    let group = generated["hooks"]["UserPromptSubmit"][0]
        .as_object()
        .unwrap();
    let handler = &group["hooks"].as_array().unwrap()[0];
    assert_eq!(
        crate::agents::codex::launch::command_hook_hash("user_prompt_submit", group, handler)
            .unwrap(),
        "sha256:83a9834ee494ffbd4acc85377c579d2c954f9797a9b8832924a326a6a44b0660"
    );

    let state = crate::agents::codex::launch::session_hook_state_override(&generated).unwrap();
    assert_eq!(
        state.matches("trusted_hash=\"sha256:").count(),
        generated["hooks"].as_object().unwrap().len()
    );
    let source_path = if cfg!(windows) {
        r"C:\<session-flags>\config.toml"
    } else {
        "/<session-flags>/config.toml"
    };
    let parsed: toml::Value = toml::from_str(&state).unwrap();
    assert!(
        parsed["hooks"]["state"]
            .get(format!("{source_path}:user_prompt_submit:0:0"))
            .is_some()
    );
    assert!(
        state.contains("sha256:83a9834ee494ffbd4acc85377c579d2c954f9797a9b8832924a326a6a44b0660")
    );
    assert_eq!(
        state.matches("enabled=true").count(),
        generated["hooks"].as_object().unwrap().len()
    );
    assert_eq!(
        state.matches("enabled=false").count(),
        generated["hooks"].as_object().unwrap().len() * 2
    );
    assert!(
        state
            .contains("nemo-relay-plugin@nemo-relay-local:hooks/hooks.json:user_prompt_submit:0:0")
    );
    assert!(state.contains("nemo-relay-plugin@nemo-relay:hooks/hooks.json:user_prompt_submit:0:0"));
}

#[test]
fn codex_session_hook_trust_uses_platform_discovery_paths() {
    let generated = generated_hooks(CodingAgent::Codex, "echo relay-probe");
    for (windows, source_path) in [
        (false, "/<session-flags>/config.toml"),
        (true, r"C:\<session-flags>\config.toml"),
    ] {
        let state = crate::agents::codex::launch::session_hook_state_override_for_platform(
            &generated, windows,
        )
        .unwrap();
        let parsed: toml::Value = toml::from_str(&state).unwrap();
        let entries = parsed["hooks"]["state"].as_table().unwrap();
        for event in [
            "session_start",
            "pre_tool_use",
            "post_tool_use",
            "subagent_start",
            "subagent_stop",
        ] {
            let key = format!("{source_path}:{event}:0:0");
            let entry = entries
                .get(&key)
                .unwrap_or_else(|| panic!("missing trust for {key}"));
            assert_eq!(entry["enabled"].as_bool(), Some(true));
            assert!(
                entry["trusted_hash"]
                    .as_str()
                    .unwrap()
                    .starts_with("sha256:")
            );
        }
        if windows {
            assert!(!entries.contains_key("/<session-flags>/config.toml:session_start:0:0"));
        }
    }
}

#[test]
fn codex_preserves_profiles_and_prompt_arguments_without_temporary_config() {
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };
    let prepared = PreparedAgentLaunch::new(
        CodingAgent::Codex,
        vec![
            "codex".into(),
            "--profile".into(),
            "root".into(),
            "exec".into(),
            "--profile=work".into(),
            "ping".into(),
            "--".into(),
            "codex".into(),
        ],
        "http://127.0.0.1:1234",
        &resolved,
        false,
    )
    .unwrap();

    let separator = prepared.argv.iter().position(|arg| arg == "--").unwrap();
    assert_eq!(&prepared.argv[separator..], &["--", "codex"]);
    assert!(
        prepared.argv[..separator]
            .windows(2)
            .any(|pair| pair == ["--profile", "root"])
    );
    assert!(
        prepared.argv[..separator]
            .iter()
            .any(|arg| arg == "--profile=work")
    );
    assert_eq!(
        prepared
            .argv
            .iter()
            .filter(|arg| arg.as_str() == "codex")
            .count(),
        2
    );
    assert!(
        prepared.argv[1..separator]
            .iter()
            .any(|arg| arg == "features.hooks=true")
    );
}

#[test]
fn shutdown_trace_endpoint_origins_omit_secrets_and_disabled_components() {
    // These fake URL credentials exercise redaction; no connection is made.
    let mut gateway = GatewayConfig {
        plugin_config: Some(json!({
            "version": 1,
            "components": [{
                "kind": OBSERVABILITY_PLUGIN_KIND,
                "enabled": true,
                "config": {
                    "version": 4,
                    "opentelemetry": {
                        "enabled": true,
                        "endpoints": [{
                            "type": "openinference",
                            "endpoint": "https://user:password@[::1]:4318/private?token=secret#fragment"
                        }]
                    }
                }
            }]
        })),
        ..GatewayConfig::default()
    };
    assert_eq!(trace_endpoint_origins(&gateway), ["https://[::1]:4318"]);
    gateway.plugin_config.as_mut().unwrap()["components"][0]["config"]["opentelemetry"]["enabled"] =
        json!(false);
    assert!(trace_endpoint_origins(&gateway).is_empty());
    gateway.plugin_config.as_mut().unwrap()["components"][0]["config"]["opentelemetry"]["enabled"] =
        json!(true);
    gateway.plugin_config.as_mut().unwrap()["components"][0]["enabled"] = json!(false);
    assert!(trace_endpoint_origins(&gateway).is_empty());
    assert!(trace_endpoint_origins(&GatewayConfig::default()).is_empty());
}

#[test]
fn exporter_destinations_describe_observability_outputs() {
    let gateway = GatewayConfig {
        plugin_config: Some(json!({
            "version": 1,
            "components": [{
                "kind": OBSERVABILITY_PLUGIN_KIND,
                "enabled": true,
                "config": {
                    "version": 4,
                    "atof": {
                        "enabled": true,
                        "sinks": [
                            {
                                "type": "file",
                                "output_directory": "logs",
                                "filename": "events.jsonl"
                            },
                            {
                                "type": "stream",
                                "url": "https://user:secret@collector.example/atof?token=secret"
                            }
                        ]
                    },
                    "atif": {
                        "enabled": true,
                        "output_directory": "trajectories",
                        "filename_template": "agent-{session_id}.json"
                    },
                    "opentelemetry": {
                        "enabled": true,
                        "endpoints": [
                            {
                                "type": "full",
                                "endpoint": "http://127.0.0.1:4318/v1/traces"
                            },
                            {
                                "type": "openinference",
                                "endpoint": "http://127.0.0.1:4318/v1/traces"
                            }
                        ]
                    }
                }
            }]
        })),
        ..GatewayConfig::default()
    };

    let destinations = exporter_destinations(&gateway);

    assert!(destinations.iter().any(|line| line
        == &format!(
            "ATOF {}",
            PathBuf::from("logs").join("events.jsonl").display()
        )));
    assert!(
        destinations
            .iter()
            .any(|line| line == "ATOF https://collector.example/atof?token=%5BREDACTED%5D")
    );
    assert!(destinations.iter().any(|line| line
        == &format!(
            "ATIF {}",
            PathBuf::from("trajectories")
                .join("agent-{session_id}.json")
                .display()
        )));
    assert!(
        destinations
            .iter()
            .any(|line| line == "OpenTelemetry full http://127.0.0.1:4318/v1/traces")
    );
    assert!(
        destinations
            .iter()
            .any(|line| line == "OpenTelemetry openinference http://127.0.0.1:4318/v1/traces")
    );
}

#[test]
fn exporter_destinations_describe_atif_remote_storage_instead_of_local_path() {
    let gateway = GatewayConfig {
        plugin_config: Some(json!({
            "version": 1,
            "components": [{
                "kind": OBSERVABILITY_PLUGIN_KIND,
                "enabled": true,
                "config": {
                    "version": 1,
                    "atif": {
                        "enabled": true,
                        "output_directory": "trajectories",
                        "filename_template": "agent-{session_id}.json",
                        "storage": [
                            {"type": "s3", "bucket": "traj-bucket", "key_prefix": "runs/"},
                            {"type": "http", "endpoint": "https://collector.example/ingest"}
                        ]
                    }
                }
            }]
        })),
        ..GatewayConfig::default()
    };

    let destinations = exporter_destinations(&gateway);

    assert!(
        destinations
            .iter()
            .any(|line| line == "ATIF s3://traj-bucket/runs")
    );
    assert!(
        destinations
            .iter()
            .any(|line| line == "ATIF https://collector.example/ingest")
    );
    // The local path is skipped at runtime when storage is configured, so it must not be reported.
    assert!(
        !destinations
            .iter()
            .any(|line| line.contains("agent-{session_id}.json"))
    );
}

#[test]
fn exporter_destinations_redact_url_credentials_and_query_values() {
    assert_eq!(
        sanitized_url("https://user:secret@example.test/ingest?token=secret&tenant=acme"),
        "https://example.test/ingest?token=%5BREDACTED%5D&tenant=%5BREDACTED%5D"
    );
    assert_eq!(
        sanitized_url("not a url with secret"),
        "configured endpoint"
    );
}

#[test]
fn exporter_destinations_cover_invalid_disabled_and_missing_plugin_configs() {
    let invalid_plugin = GatewayConfig {
        plugin_config: Some(json!({"components": "not-a-list"})),
        ..GatewayConfig::default()
    };
    assert_eq!(
        exporter_destinations(&invalid_plugin),
        vec!["configured (invalid plugin config)".to_string()]
    );

    let disabled_observability = GatewayConfig {
        plugin_config: Some(json!({
            "version": 1,
            "components": [{
                "kind": OBSERVABILITY_PLUGIN_KIND,
                "enabled": false,
                "config": {"version": 1}
            }]
        })),
        ..GatewayConfig::default()
    };
    assert!(exporter_destinations(&disabled_observability).is_empty());

    let invalid_observability = GatewayConfig {
        plugin_config: Some(json!({
            "version": 1,
            "components": [{
                "kind": OBSERVABILITY_PLUGIN_KIND,
                "enabled": true,
                "config": {"version": "bad"}
            }]
        })),
        ..GatewayConfig::default()
    };
    assert_eq!(
        exporter_destinations(&invalid_observability),
        vec!["Observability configured (invalid config)".to_string()]
    );

    assert!(exporter_destinations(&GatewayConfig::default()).is_empty());
}

#[test]
fn insert_after_host_uses_the_authoritative_executable_index() {
    let mut argv = vec![
        "wrapper".to_string(),
        "codex".to_string(),
        "exec".to_string(),
        "--".to_string(),
        "codex".to_string(),
    ];
    crate::process::insert_after_host(&mut argv, 1, ["--config".to_string()]);
    assert_eq!(
        argv,
        vec!["wrapper", "codex", "--config", "exec", "--", "codex"]
    );
}

#[test]
fn invocation_resolves_wrapper_host_before_appending_pass_through_arguments() {
    let agents = AgentConfigs {
        codex: AgentCommandConfig {
            command: Some("wrapper -- codex".into()),
        },
        ..AgentConfigs::default()
    };
    let command = RunOverrides {
        chatgpt_codex_base_url: None,
        agent: Some(CodingAgent::Codex),
        config: None,
        openai_base_url: None,
        anthropic_base_url: None,
        session_metadata: None,
        plugin_config_path: None,
        dry_run: false,
        print: false,
        command: vec!["exec".into(), "--".into(), "codex".into()],
    };

    let invocation = resolve_agent_invocation(&command, &agents).unwrap();
    assert_eq!(invocation.host_index, 2);
    assert_eq!(
        invocation.argv,
        vec!["wrapper", "--", "codex", "exec", "--", "codex"]
    );
}

#[test]
fn version_probe_preserves_known_wrappers_and_validates_opaque_ones() {
    assert_eq!(
        crate::process::version_probe_argv(CodingAgent::Codex, &["codex".into(), "exec".into()]),
        vec!["codex", "--version"]
    );
    assert_eq!(
        crate::process::version_probe_argv(
            CodingAgent::Codex,
            &["npx".into(), "--yes".into(), "codex".into(), "exec".into(),],
        ),
        vec!["npx", "--yes", "codex", "--version"]
    );
    assert_eq!(
        crate::process::version_probe_argv(
            CodingAgent::Codex,
            &["company-agent-wrapper".into(), "chat".into()],
        ),
        vec!["company-agent-wrapper", "chat", "--version"]
    );
}

#[cfg(unix)]
#[tokio::test]
async fn wrapped_agent_version_probe_runs_through_the_wrapper() {
    let temp = tempfile::tempdir().unwrap();
    let wrapper = temp.path().join("npx");
    std::fs::write(
        &wrapper,
        "#!/bin/sh\n[ \"$1\" = codex ] && [ \"$2\" = --version ] || exit 9\necho 'codex-cli 0.150.0'\n",
    )
    .unwrap();
    make_executable(&wrapper);
    let probe = crate::process::version_probe_argv(
        CodingAgent::Codex,
        &[wrapper.display().to_string(), "codex".into(), "exec".into()],
    );

    assert_eq!(
        validate_agent_version(CodingAgent::Codex, &probe)
            .await
            .unwrap(),
        semver::Version::new(0, 150, 0)
    );
}

#[cfg(unix)]
#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn transparent_launch_retains_agent_version_for_claude_and_codex() {
    let _guard = crate::test_support::PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let _cwd = crate::test_support::CwdTestScope::locked();
    let _env = EnvScope::without_managed_bootstrap();
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("config.toml");
    std::fs::write(&config, "[upstream]\n").unwrap();
    for (name, output, kind, version) in [
        (
            "claude",
            "2.1.121 (Claude Code)",
            AgentKind::ClaudeCode,
            "2.1.121",
        ),
        ("codex", "codex-cli 0.150.0", AgentKind::Codex, "0.150.0"),
    ] {
        let executable = temp.path().join(name);
        std::fs::write(
            &executable,
            format!("#!/bin/sh\n[ \"$1\" = --version ] || exit 9\nprintf '%s\\n' '{output}'\n"),
        )
        .unwrap();
        make_executable(&executable);
        let command = RunOverrides {
            chatgpt_codex_base_url: None,
            agent: None,
            config: Some(config.clone()),
            openai_base_url: None,
            anthropic_base_url: None,
            session_metadata: Some(r#"{"team":"test","agent_version":"untrusted"}"#.into()),
            plugin_config_path: None,
            dry_run: false,
            print: false,
            command: vec![executable.display().to_string()],
        };
        let run = TransparentRun::new(command.clone(), None).await.unwrap();
        let detected = run.resolved.gateway.launched_agent.as_ref().unwrap();
        assert_eq!(detected.kind, kind);
        assert_eq!(detected.version, version);
        assert_eq!(
            run.resolved.gateway.metadata.as_ref().unwrap()["team"],
            "test"
        );
        run.prepared.restore().unwrap();

        let dry_run = TransparentRun::new(
            RunOverrides {
                chatgpt_codex_base_url: None,
                dry_run: true,
                ..command
            },
            None,
        )
        .await
        .unwrap();
        assert!(dry_run.resolved.gateway.launched_agent.is_none());
    }
}

#[test]
fn prepares_claude_dry_run_without_writing_plugin() {
    let _env = EnvScope::set(&[
        ("ANTHROPIC_CUSTOM_HEADERS", None),
        ("CLAUDE_CODE_GATEWAY_HINT_HEADERS", None),
    ]);
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };
    let prepared = PreparedAgentLaunch::new(
        CodingAgent::ClaudeCode,
        vec!["claude".into()],
        "http://127.0.0.1:1234",
        &resolved,
        true,
    )
    .unwrap();

    assert_eq!(prepared.argv[1], "--plugin-dir");
    assert_eq!(prepared.argv[2], "<temporary-claude-plugin-dir>");
    assert!(
        prepared
            .env
            .contains(&("ANTHROPIC_BASE_URL".into(), "http://127.0.0.1:1234".into()))
    );
    assert!(prepared.notes[0].contains("would generate"));
    assert!(
        prepared
            .env
            .contains(&("CLAUDE_CODE_GATEWAY_HINT_HEADERS".into(), "1".into()))
    );
    assert!(std::env::var_os("CLAUDE_CODE_GATEWAY_HINT_HEADERS").is_none());
    let custom_headers = prepared
        .env
        .iter()
        .find_map(|(name, value)| (name == "ANTHROPIC_CUSTOM_HEADERS").then_some(value))
        .unwrap();
    assert!(custom_headers.starts_with(&format!(
        "{}: ",
        crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_HEADER
    )));
    assert!(custom_headers.ends_with(prepared.proxy_credential.expose()));
    assert!(
        prepared
            .secret_env_names
            .contains(&"ANTHROPIC_CUSTOM_HEADERS".into())
    );
}

#[test]
fn test_claude_gateway_hint_headers_explicit_environment_is_not_overridden() {
    for value in ["0", "false", "", "1"] {
        let _env = EnvScope::set(&[(
            "CLAUDE_CODE_GATEWAY_HINT_HEADERS",
            Some(std::ffi::OsStr::new(value)),
        )]);
        let prepared = PreparedAgentLaunch::new(
            CodingAgent::ClaudeCode,
            vec!["claude".into()],
            "http://127.0.0.1:1234",
            &ResolvedConfig::default(),
            true,
        )
        .unwrap();
        assert!(
            !prepared
                .env
                .iter()
                .any(|(name, _)| name == "CLAUDE_CODE_GATEWAY_HINT_HEADERS"),
            "explicit value {value:?} must remain inherited"
        );
    }
}

fn claude_dry_run_with(gateway: GatewayConfig) -> PreparedAgentLaunch {
    let resolved = ResolvedConfig {
        gateway,
        ..ResolvedConfig::default()
    };
    PreparedAgentLaunch::new(
        CodingAgent::ClaudeCode,
        vec!["claude".into()],
        "http://127.0.0.1:1234",
        &resolved,
        true,
    )
    .unwrap()
}

fn launch_env<'a>(prepared: &'a PreparedAgentLaunch, name: &str) -> Option<&'a str> {
    prepared
        .env
        .iter()
        .find_map(|(key, value)| (key == name).then_some(value.as_str()))
}

fn proxy_env_launch(
    agent: CodingAgent,
    values: &[(&'static str, &'static str)],
) -> PreparedAgentLaunch {
    let _cwd = current_dir_lock()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let scope = [
        "HTTPS_PROXY",
        "https_proxy",
        "HTTP_PROXY",
        "http_proxy",
        "ALL_PROXY",
        "all_proxy",
        "NO_PROXY",
        "no_proxy",
    ]
    .map(|name| {
        let value = values
            .iter()
            .find_map(|(key, value)| (*key == name).then_some(std::ffi::OsStr::new(*value)));
        (name, value)
    });
    let _env = EnvScope::set(&scope);
    let host = match agent {
        CodingAgent::Codex => "codex",
        _ => "claude",
    };
    let prepared = PreparedAgentLaunch::new(
        agent,
        vec![host.into()],
        "http://127.0.0.1:1234",
        &ResolvedConfig::default(),
        agent == CodingAgent::ClaudeCode,
    )
    .unwrap();
    for directory in &prepared.temp_dirs {
        let _ = std::fs::remove_dir_all(directory);
    }
    prepared
}

#[cfg(unix)]
type ProxyCase = (
    &'static [(&'static str, &'static str)],
    &'static str,
    &'static str,
);

#[cfg(unix)]
#[test]
fn launch_adds_loopback_to_no_proxy_when_a_proxy_is_set() {
    const LOOPBACK: &str = "127.0.0.1,localhost,::1";
    let cases: [ProxyCase; 7] = [
        (
            &[("HTTPS_PROXY", "http://proxy.example:8080")],
            LOOPBACK,
            LOOPBACK,
        ),
        (
            &[
                ("HTTP_PROXY", "http://proxy.example:8080"),
                ("NO_PROXY", "localhost"),
            ],
            "localhost,127.0.0.1,::1",
            "localhost,127.0.0.1,::1",
        ),
        (
            &[
                ("http_proxy", "http://proxy.example:8080"),
                ("no_proxy", ".corp.example, LOCALHOST"),
            ],
            ".corp.example, LOCALHOST,127.0.0.1,::1",
            ".corp.example, LOCALHOST,127.0.0.1,::1",
        ),
        (
            &[
                ("all_proxy", "socks5://proxy.example:1080"),
                ("NO_PROXY", "a.example"),
                ("no_proxy", "b.example,127.0.0.1,localhost,[::1]"),
            ],
            "a.example,127.0.0.1,localhost,::1",
            "b.example,127.0.0.1,localhost,[::1]",
        ),
        (
            &[
                ("https_proxy", "http://proxy.example:8080"),
                ("NO_PROXY", "*"),
            ],
            "*",
            "*",
        ),
        (
            &[
                ("ALL_PROXY", "http://proxy.example:8080"),
                ("NO_PROXY", ""),
                ("no_proxy", "b.example"),
            ],
            LOOPBACK,
            "b.example,127.0.0.1,localhost,::1",
        ),
        (
            &[
                ("HTTPS_PROXY", "http://proxy.example:8080"),
                ("NO_PROXY", "a.example,"),
            ],
            "a.example,127.0.0.1,localhost,::1",
            "a.example,127.0.0.1,localhost,::1",
        ),
    ];
    for agent in [CodingAgent::ClaudeCode, CodingAgent::Codex] {
        for (values, upper, lower) in cases {
            let prepared = proxy_env_launch(agent, values);
            assert_eq!(
                launch_env(&prepared, "NO_PROXY"),
                Some(upper),
                "{agent:?} {values:?}"
            );
            assert_eq!(
                launch_env(&prepared, "no_proxy"),
                Some(lower),
                "{agent:?} {values:?}"
            );
        }
    }
}

#[test]
fn launch_leaves_no_proxy_alone_without_a_proxy() {
    for agent in [CodingAgent::ClaudeCode, CodingAgent::Codex] {
        for values in [
            &[][..],
            &[("NO_PROXY", "localhost")][..],
            &[("HTTPS_PROXY", ""), ("no_proxy", "localhost")][..],
        ] {
            let prepared = proxy_env_launch(agent, values);
            assert_eq!(
                launch_env(&prepared, "NO_PROXY"),
                None,
                "{agent:?} {values:?}"
            );
            assert_eq!(
                launch_env(&prepared, "no_proxy"),
                None,
                "{agent:?} {values:?}"
            );
        }
    }
}

fn relay_oidc_gateway() -> GatewayConfig {
    GatewayConfig {
        anthropic_oidc: Some(crate::oidc::OidcSource::new(
            "https://issuer.example",
            "relay-client",
            None,
        )),
        ..GatewayConfig::default()
    }
}

fn relay_helper_gateway() -> GatewayConfig {
    GatewayConfig {
        anthropic_api_key_helper: Some(crate::upstream_auth::ApiKeyHelper {
            command: "not-executed".into(),
            args: vec![],
            timeout_ms: 10_000,
            cache_ttl_ms: 0,
            cache: Default::default(),
            auth_scheme: None,
        }),
        ..GatewayConfig::default()
    }
}

#[test]
fn test_claude_placeholder_api_key_only_when_relay_owns_the_credential() {
    let _env = EnvScope::set(&[("ANTHROPIC_API_KEY", None), ("ANTHROPIC_AUTH_TOKEN", None)]);

    for gateway in [relay_oidc_gateway(), relay_helper_gateway()] {
        let prepared = claude_dry_run_with(gateway);
        let placeholder = launch_env(&prepared, "ANTHROPIC_API_KEY").unwrap();
        assert!(!placeholder.is_empty());
        assert!(
            !prepared
                .secret_env_names
                .contains(&"ANTHROPIC_API_KEY".into())
        );
    }
    let caller_credential = claude_dry_run_with(GatewayConfig::default());
    assert_eq!(launch_env(&caller_credential, "ANTHROPIC_API_KEY"), None);
}

#[test]
fn test_claude_placeholder_api_key_keeps_a_caller_credential() {
    for name in ["ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN"] {
        for value in ["caller-value", ""] {
            let _env = EnvScope::set(&[
                ("ANTHROPIC_API_KEY", None),
                ("ANTHROPIC_AUTH_TOKEN", None),
                (name, Some(std::ffi::OsStr::new(value))),
            ]);
            for gateway in [relay_oidc_gateway(), relay_helper_gateway()] {
                let prepared = claude_dry_run_with(gateway);
                assert_eq!(
                    launch_env(&prepared, "ANTHROPIC_API_KEY"),
                    None,
                    "an inherited {name}={value:?} must stay the child's credential"
                );
            }
        }
    }
}

const GATEWAY_MODEL_DISCOVERY: &str = "CLAUDE_CODE_ENABLE_GATEWAY_MODEL_DISCOVERY";
#[test]
fn test_claude_gateway_model_discovery_only_when_relay_owns_the_credential() {
    let _env = EnvScope::set(&[(GATEWAY_MODEL_DISCOVERY, None)]);
    for gateway in [relay_oidc_gateway(), relay_helper_gateway()] {
        let prepared = claude_dry_run_with(gateway);
        assert_eq!(launch_env(&prepared, GATEWAY_MODEL_DISCOVERY), Some("1"));
    }
    let caller_credential = claude_dry_run_with(GatewayConfig::default());
    assert_eq!(
        launch_env(&caller_credential, GATEWAY_MODEL_DISCOVERY),
        None
    );
}
#[test]
fn test_claude_gateway_model_discovery_keeps_a_caller_choice() {
    for value in ["0", "1", ""] {
        let _env = EnvScope::set(&[(GATEWAY_MODEL_DISCOVERY, Some(std::ffi::OsStr::new(value)))]);
        for gateway in [relay_oidc_gateway(), relay_helper_gateway()] {
            let prepared = claude_dry_run_with(gateway);
            assert_eq!(
                launch_env(&prepared, GATEWAY_MODEL_DISCOVERY),
                None,
                "an inherited {GATEWAY_MODEL_DISCOVERY}={value:?} must stay the child's value"
            );
        }
    }
}
#[test]
fn claude_transparent_proxy_header_preserves_existing_custom_headers() {
    let _env = EnvScope::set(&[(
        "ANTHROPIC_CUSTOM_HEADERS",
        Some(std::ffi::OsStr::new("x-existing: preserved")),
    )]);
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };

    let prepared = PreparedAgentLaunch::new(
        CodingAgent::ClaudeCode,
        vec!["claude".into()],
        "http://127.0.0.1:1234",
        &resolved,
        true,
    )
    .unwrap();
    let custom_headers = prepared
        .env
        .iter()
        .find_map(|(name, value)| (name == "ANTHROPIC_CUSTOM_HEADERS").then_some(value))
        .unwrap();

    assert_eq!(
        custom_headers,
        &format!(
            "x-existing: preserved\n{}: {}",
            crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_HEADER,
            prepared.proxy_credential.expose()
        )
    );
}

#[test]
fn claude_transparent_proxy_header_replaces_case_insensitive_existing_entries() {
    let _env = EnvScope::set(&[(
        "ANTHROPIC_CUSTOM_HEADERS",
        Some(std::ffi::OsStr::new(
            "X-NEMO-RELAY-PROXY-TOKEN: stale-first\nx-existing: preserved\nx-NeMo-ReLaY-PrOxY-ToKeN : stale-second",
        )),
    )]);
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };

    let prepared = PreparedAgentLaunch::new(
        CodingAgent::ClaudeCode,
        vec!["claude".into()],
        "http://127.0.0.1:1234",
        &resolved,
        true,
    )
    .unwrap();
    let custom_headers = prepared
        .env
        .iter()
        .find_map(|(name, value)| (name == "ANTHROPIC_CUSTOM_HEADERS").then_some(value))
        .unwrap();

    assert_eq!(
        custom_headers,
        &format!(
            "x-existing: preserved\n{}: {}",
            crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_HEADER,
            prepared.proxy_credential.expose()
        )
    );
    assert_eq!(
        custom_headers
            .lines()
            .filter(|line| line.split_once(':').is_some_and(|(name, _)| {
                name.trim()
                    .eq_ignore_ascii_case(crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_HEADER)
            }))
            .count(),
        1
    );
}

#[test]
fn prepares_claude_dry_inserts_plugin_dir_after_authoritative_agent_executable() {
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };
    let prepared = PreparedAgentLaunch::new(
        CodingAgent::ClaudeCode,
        vec![
            "wrapper".into(),
            "claude".into(),
            "subcommand".into(),
            "/opt/bin/claude".into(),
            "--resume".into(),
        ],
        "http://127.0.0.1:1234",
        &resolved,
        true,
    )
    .unwrap();

    let plugin_index = prepared
        .argv
        .iter()
        .position(|arg| arg == "--plugin-dir")
        .expect("plugin dir arg");
    assert_eq!(prepared.argv[plugin_index - 1], "/opt/bin/claude");
    assert_eq!(
        prepared.argv[plugin_index + 1],
        "<temporary-claude-plugin-dir>"
    );
    let resume_index = prepared
        .argv
        .iter()
        .position(|argument| argument == "--resume")
        .unwrap();
    let settings_index = prepared
        .argv
        .iter()
        .rposition(|argument| argument == "--settings")
        .unwrap();
    assert!(settings_index > resume_index);
    assert_eq!(
        prepared.argv[settings_index + 1],
        "<temporary-claude-settings>"
    );
    assert!(prepared.temp_dirs.is_empty());
}

#[test]
fn prepares_claude_temp_plugin() {
    let _env = EnvScope::set(&[("CLAUDE_CODE_GATEWAY_HINT_HEADERS", None)]);
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };
    let prepared = PreparedAgentLaunch::new(
        CodingAgent::ClaudeCode,
        vec!["claude".into()],
        "http://127.0.0.1:1234",
        &resolved,
        false,
    )
    .unwrap();

    let plugin_index = prepared
        .argv
        .iter()
        .position(|arg| arg == "--plugin-dir")
        .unwrap();
    let plugin_dir = PathBuf::from(&prepared.argv[plugin_index + 1]);
    assert!(plugin_dir.join("hooks/hooks.json").exists());
    assert_eq!(prepared.argv[plugin_index + 2], "--settings");
    let settings_path = PathBuf::from(&prepared.argv[plugin_index + 3]);
    let settings: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&settings_path).unwrap()).unwrap();
    assert_eq!(
        settings["env"]["ANTHROPIC_BASE_URL"],
        "http://127.0.0.1:1234"
    );
    assert!(
        settings["env"]
            .get("CLAUDE_CODE_GATEWAY_HINT_HEADERS")
            .is_none()
    );
    assert!(
        prepared
            .env
            .contains(&("CLAUDE_CODE_GATEWAY_HINT_HEADERS".into(), "1".into()))
    );
    let hooks: serde_json::Value =
        serde_json::from_slice(&std::fs::read(plugin_dir.join("hooks/hooks.json")).unwrap())
            .unwrap();
    let hook_config = plugin_dir
        .join(".nemo-relay-hook-config.json")
        .to_string_lossy()
        .replace('\\', "/");
    assert!(crate::hook_assertions::value_has_command_arguments(
        &hooks,
        &["hook-forward", "claude", "--hook-config", &hook_config],
    ));
    assert!(
        prepared
            .env
            .contains(&("ANTHROPIC_BASE_URL".into(), "http://127.0.0.1:1234".into()))
    );
    prepared.restore().unwrap();
    assert!(!plugin_dir.exists());
}

fn claude_overlay_custom_headers(prepared: &PreparedAgentLaunch) -> serde_json::Value {
    let settings_index = prepared
        .argv
        .iter()
        .rposition(|arg| arg == "--settings")
        .unwrap();
    let overlay: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&prepared.argv[settings_index + 1]).unwrap())
            .unwrap();
    overlay["env"]["ANTHROPIC_CUSTOM_HEADERS"].clone()
}

#[test]
fn claude_transparent_proxy_header_joins_custom_headers_from_cli_settings() {
    let home = tempfile::tempdir().unwrap();
    let _env = EnvScope::set(&[
        ("ANTHROPIC_CUSTOM_HEADERS", None),
        ("CLAUDE_CONFIG_DIR", None),
        ("HOME", Some(home.path().as_os_str())),
        ("USERPROFILE", Some(home.path().as_os_str())),
    ]);
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };

    let prepared = PreparedAgentLaunch::new(
        CodingAgent::ClaudeCode,
        vec![
            "claude".into(),
            "--setting-sources=user".into(),
            "--settings={\"env\":{\"ANTHROPIC_CUSTOM_HEADERS\":\"x-team: a\"}}".into(),
        ],
        "http://127.0.0.1:1234",
        &resolved,
        false,
    )
    .unwrap();

    assert_eq!(
        claude_overlay_custom_headers(&prepared),
        format!(
            "x-team: a\n{}: {}",
            crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_HEADER,
            prepared.proxy_credential.expose()
        )
    );
    prepared.restore().unwrap();
}

#[test]
fn claude_transparent_proxy_header_joins_custom_headers_from_user_settings() {
    let home = tempfile::tempdir().unwrap();
    std::fs::create_dir_all(home.path().join(".claude")).unwrap();
    std::fs::write(
        home.path().join(".claude/settings.json"),
        br#"{"env":{"ANTHROPIC_CUSTOM_HEADERS":"x-team: a"}}"#,
    )
    .unwrap();
    let _env = EnvScope::set(&[
        ("ANTHROPIC_CUSTOM_HEADERS", None),
        ("CLAUDE_CONFIG_DIR", None),
        ("HOME", Some(home.path().as_os_str())),
        ("USERPROFILE", Some(home.path().as_os_str())),
    ]);
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };

    let prepared = PreparedAgentLaunch::new(
        CodingAgent::ClaudeCode,
        vec!["claude".into(), "--setting-sources=user".into()],
        "http://127.0.0.1:1234",
        &resolved,
        false,
    )
    .unwrap();

    assert_eq!(
        claude_overlay_custom_headers(&prepared),
        format!(
            "x-team: a\n{}: {}",
            crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_HEADER,
            prepared.proxy_credential.expose()
        )
    );
    prepared.restore().unwrap();
}

#[test]
fn claude_transparent_proxy_header_honors_config_dir_and_setting_sources() {
    let home = tempfile::tempdir().unwrap();
    let config_dir = tempfile::tempdir().unwrap();
    std::fs::write(
        config_dir.path().join("settings.json"),
        br#"{"env":{"ANTHROPIC_CUSTOM_HEADERS":"x-team: a"}}"#,
    )
    .unwrap();
    let _env = EnvScope::set(&[
        ("ANTHROPIC_CUSTOM_HEADERS", None),
        ("HOME", Some(home.path().as_os_str())),
        ("USERPROFILE", Some(home.path().as_os_str())),
        ("CLAUDE_CONFIG_DIR", Some(config_dir.path().as_os_str())),
    ]);
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };
    let launch = |argv: Vec<String>| {
        PreparedAgentLaunch::new(
            CodingAgent::ClaudeCode,
            argv,
            "http://127.0.0.1:1234",
            &resolved,
            false,
        )
        .unwrap()
    };

    let with_user_source = launch(vec!["claude".into(), "--setting-sources=user".into()]);
    assert_eq!(
        claude_overlay_custom_headers(&with_user_source),
        format!(
            "x-team: a\n{}: {}",
            crate::provider_auth::TRANSPARENT_PROXY_CREDENTIAL_HEADER,
            with_user_source.proxy_credential.expose()
        )
    );
    with_user_source.restore().unwrap();

    let without_user_source = launch(vec![
        "claude".into(),
        "--setting-sources".into(),
        "project".into(),
    ]);
    assert!(claude_overlay_custom_headers(&without_user_source).is_null());
    without_user_source.restore().unwrap();
}

#[test]
fn claude_transparent_proxy_header_joins_custom_headers_from_main_checkout_of_worktree() {
    let home = tempfile::tempdir().unwrap();
    let checkouts = tempfile::tempdir().unwrap();
    let main = checkouts.path().join("main");
    let worktree = checkouts.path().join("worktree");
    let git_directory = main.join(".git/worktrees/worktree");
    std::fs::create_dir_all(&git_directory).unwrap();
    std::fs::write(git_directory.join("commondir"), "../..\n").unwrap();
    std::fs::create_dir_all(main.join(".claude")).unwrap();
    std::fs::write(
        main.join(".claude/settings.local.json"),
        br#"{"env":{"ANTHROPIC_CUSTOM_HEADERS":"x-team: a"}}"#,
    )
    .unwrap();
    std::fs::create_dir_all(worktree.join("nested")).unwrap();
    std::fs::write(
        worktree.join(".git"),
        format!("gitdir: {}\n", git_directory.display()),
    )
    .unwrap();
    let _env = EnvScope::set(&[
        ("CLAUDE_CONFIG_DIR", None),
        ("HOME", Some(home.path().as_os_str())),
        ("USERPROFILE", Some(home.path().as_os_str())),
    ]);

    let found = |arguments: &[String]| {
        crate::agents::claude::launch::claude_settings_custom_headers(
            arguments,
            Some(&worktree.join("nested")),
        )
    };
    assert_eq!(found(&[]).as_deref(), Some("x-team: a"));
    assert_eq!(found(&["--setting-sources=user,project".into()]), None);
}

#[test]
fn claude_transparent_proxy_header_ignores_parent_of_bare_repository() {
    let home = tempfile::tempdir().unwrap();
    let checkouts = tempfile::tempdir().unwrap();
    let bare = checkouts.path().join("repo.git");
    let worktree = checkouts.path().join("worktree");
    let git_directory = bare.join("worktrees/worktree");
    std::fs::create_dir_all(&git_directory).unwrap();
    std::fs::write(git_directory.join("commondir"), "../..\n").unwrap();
    std::fs::create_dir_all(checkouts.path().join(".claude")).unwrap();
    std::fs::write(
        checkouts.path().join(".claude/settings.local.json"),
        br#"{"env":{"ANTHROPIC_CUSTOM_HEADERS":"x-team: a"}}"#,
    )
    .unwrap();
    std::fs::create_dir_all(&worktree).unwrap();
    std::fs::write(
        worktree.join(".git"),
        format!("gitdir: {}\n", git_directory.display()),
    )
    .unwrap();
    let _env = EnvScope::set(&[
        ("CLAUDE_CONFIG_DIR", None),
        ("HOME", Some(home.path().as_os_str())),
        ("USERPROFILE", Some(home.path().as_os_str())),
    ]);

    assert_eq!(
        crate::agents::claude::launch::claude_settings_custom_headers(&[], Some(&worktree)),
        None
    );
}

#[test]
fn claude_transparent_overlay_leaves_custom_headers_unset_without_settings_value() {
    let home = tempfile::tempdir().unwrap();
    let _env = EnvScope::set(&[
        ("ANTHROPIC_CUSTOM_HEADERS", None),
        ("CLAUDE_CONFIG_DIR", None),
        ("HOME", Some(home.path().as_os_str())),
        ("USERPROFILE", Some(home.path().as_os_str())),
    ]);
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };

    let prepared = PreparedAgentLaunch::new(
        CodingAgent::ClaudeCode,
        vec!["claude".into(), "--setting-sources=user".into()],
        "http://127.0.0.1:1234",
        &resolved,
        false,
    )
    .unwrap();

    assert!(claude_overlay_custom_headers(&prepared).is_null());
    prepared.restore().unwrap();
}

#[test]
fn claude_transparent_run_preserves_user_settings_and_prompt_boundary() {
    let temp = tempfile::tempdir().unwrap();
    let source = temp.path().join("claude-settings.json");
    let original = br#"{"model":"claude-user-setting-sentinel","enabledPlugins":{"other@market":true,"nemo-relay-plugin@nemo-relay-local":true},"env":{"PRIVATE":"kept"}}"#;
    std::fs::write(&source, original).unwrap();
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };
    let prepared = PreparedAgentLaunch::new(
        CodingAgent::ClaudeCode,
        vec![
            "claude".into(),
            "--settings".into(),
            source.display().to_string(),
            "--settings={\"model\":\"ignored-second-source\"}".into(),
            "--print".into(),
            "ping".into(),
            "--".into(),
            "--settings".into(),
            "literal-prompt-value".into(),
        ],
        "http://127.0.0.1:1234",
        &resolved,
        false,
    )
    .unwrap();

    assert_eq!(prepared.argv[1], "--plugin-dir");
    let separator = prepared.argv.iter().position(|arg| arg == "--").unwrap();
    let settings_index = prepared.argv[..separator]
        .iter()
        .rposition(|arg| arg == "--settings")
        .unwrap();
    let overlay: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&prepared.argv[settings_index + 1]).unwrap())
            .unwrap();
    assert_eq!(overlay["model"], "claude-user-setting-sentinel");
    assert_eq!(overlay["enabledPlugins"]["other@market"], true);
    assert_eq!(
        overlay["enabledPlugins"]["nemo-relay-plugin@nemo-relay-local"],
        true
    );
    assert_eq!(overlay["env"]["PRIVATE"], "kept");
    assert_eq!(
        overlay["env"]["ANTHROPIC_BASE_URL"],
        "http://127.0.0.1:1234"
    );
    assert_ne!(overlay["model"], "ignored-second-source");
    assert!(
        prepared
            .argv
            .windows(2)
            .any(|pair| { pair == ["--settings", source.to_string_lossy().as_ref()] })
    );
    assert!(
        prepared
            .argv
            .iter()
            .any(|arg| arg.contains("ignored-second-source"))
    );
    assert_eq!(
        &prepared.argv[separator..],
        &["--", "--settings", "literal-prompt-value"]
    );
    assert_eq!(std::fs::read(&source).unwrap(), original);
    prepared.restore().unwrap();
}

#[test]
fn claude_settings_overlay_handles_inline_json_and_rejects_malformed_sources() {
    let inline = vec![
        "claude".into(),
        "--settings={\"model\":\"kept\",\"env\":{\"PRIVATE\":\"yes\",\"CLAUDE_CODE_GATEWAY_HINT_HEADERS\":\"0\"}}".into(),
    ];
    let overlay =
        crate::agents::claude::launch::settings_overlay(&inline, 0, "http://127.0.0.1:4321")
            .unwrap();
    assert_eq!(overlay["model"], "kept");
    assert_eq!(overlay["env"]["PRIVATE"], "yes");
    assert_eq!(overlay["env"]["CLAUDE_CODE_GATEWAY_HINT_HEADERS"], "0");
    assert_eq!(
        overlay["env"]["ANTHROPIC_BASE_URL"],
        "http://127.0.0.1:4321"
    );

    let after_separator = vec![
        "claude".into(),
        "--".into(),
        "--settings".into(),
        "prompt-value".into(),
    ];
    let overlay = crate::agents::claude::launch::settings_overlay(
        &after_separator,
        0,
        "http://127.0.0.1:4321",
    )
    .unwrap();
    assert_eq!(overlay.as_object().unwrap().len(), 1);

    let missing = vec!["claude".into(), "--settings".into(), "--".into()];
    assert!(
        crate::agents::claude::launch::settings_overlay(&missing, 0, "http://127.0.0.1:4321")
            .unwrap_err()
            .to_string()
            .contains("missing its value")
    );

    let malformed_env = vec!["claude".into(), "--settings={\"env\":true}".into()];
    assert!(
        crate::agents::claude::launch::settings_overlay(&malformed_env, 0, "http://127.0.0.1:4321")
            .unwrap_err()
            .to_string()
            .contains("field `env` must be a JSON object")
    );

    let temp = tempfile::tempdir().unwrap();
    let non_object_path = temp.path().join("array-settings.json");
    std::fs::write(&non_object_path, "[]").unwrap();
    let non_object = vec![
        "claude".into(),
        format!("--settings={}", non_object_path.display()),
    ];
    assert!(
        crate::agents::claude::launch::settings_overlay(&non_object, 0, "http://127.0.0.1:4321")
            .unwrap_err()
            .to_string()
            .contains("must contain a JSON object")
    );

    let empty_inline = vec!["claude".into(), "--settings=".into()];
    assert!(
        crate::agents::claude::launch::settings_overlay(&empty_inline, 0, "http://127.0.0.1:4321")
            .unwrap_err()
            .to_string()
            .contains("missing its value")
    );

    let missing_file = vec![
        "claude".into(),
        "--verbose".into(),
        "--settings".into(),
        temp.path()
            .join("missing-settings.json")
            .display()
            .to_string(),
    ];
    assert!(
        crate::agents::claude::launch::settings_overlay(&missing_file, 0, "http://127.0.0.1:4321")
            .unwrap_err()
            .to_string()
            .contains("failed to read Claude Code settings")
    );

    let malformed_json = vec!["claude".into(), "--settings={not-json".into()];
    assert!(
        crate::agents::claude::launch::settings_overlay(
            &malformed_json,
            0,
            "http://127.0.0.1:4321"
        )
        .unwrap_err()
        .to_string()
        .contains("failed to parse Claude Code --settings JSON")
    );
}

fn prepared_claude<I, S>(argv: I) -> PreparedAgentLaunch
where
    I: IntoIterator<Item = S>,
    S: Into<String>,
{
    PreparedAgentLaunch::new(
        CodingAgent::ClaudeCode,
        argv.into_iter().map(Into::into).collect(),
        "http://127.0.0.1:1234",
        &ResolvedConfig::default(),
        true,
    )
    .unwrap()
}

fn claude_hook_downgrade_note(prepared: &PreparedAgentLaunch) -> Option<&str> {
    prepared
        .non_tty_warnings
        .iter()
        .find(|note| note.contains("hooks at risk"))
        .map(String::as_str)
}

#[test]
fn non_tty_status_selects_only_the_sanitized_warning_channel() {
    let _env = EnvScope::set(&[
        ("CLAUDE_CODE_SAFE_MODE", None),
        ("CLAUDE_CODE_SIMPLE", None),
    ]);
    let mut prepared = prepared_claude(["claude", "--bare", "-p", "ping"]);
    prepared
        .notes
        .push("private path /tmp/relay-private and secret value".into());

    let warnings = prepared.non_tty_status_warnings();
    assert_eq!(warnings.len(), 1);
    assert!(warnings[0].contains("Claude bare mode"));
    assert!(!warnings.join("\n").contains("relay-private"));
}

#[test]
fn claude_hook_downgrade_detects_exact_arguments_before_the_prompt_boundary() {
    let _env = EnvScope::set(&[
        ("CLAUDE_CODE_SAFE_MODE", None),
        ("CLAUDE_CODE_SIMPLE", None),
    ]);
    for (argv, expected) in [
        (
            vec!["claude", "--safe-mode", "-p", "ping"],
            Some("Claude safe mode"),
        ),
        (
            vec!["claude", "-p", "ping", "--bare"],
            Some("Claude bare mode"),
        ),
        (vec!["claude", "--restricted"], None),
        (vec!["claude", "--safe-mode=true", "--barely"], None),
        (vec!["claude", "--", "--safe-mode", "--bare"], None),
    ] {
        let prepared = prepared_claude(argv);
        let note = claude_hook_downgrade_note(&prepared);
        match expected {
            Some(expected) => assert!(note.unwrap().contains(expected)),
            None => assert!(note.is_none(), "unexpected downgrade note: {note:?}"),
        }
    }
}

#[test]
fn claude_hook_downgrade_matches_claude_raw_token_semantics_and_suppresses_help() {
    let _env = EnvScope::set(&[
        ("CLAUDE_CODE_SAFE_MODE", None),
        ("CLAUDE_CODE_SIMPLE", None),
    ]);

    // Claude 2.1.267 enables bare mode from the raw token even when --model consumes it.
    let prepared = prepared_claude(["claude", "--model", "--bare", "--init-only"]);
    assert!(claude_hook_downgrade_note(&prepared).is_some());

    for argv in [
        vec!["claude", "--safe-mode", "--help"],
        vec!["claude", "--bare", "-v"],
    ] {
        let prepared = prepared_claude(argv);
        assert!(claude_hook_downgrade_note(&prepared).is_none());
    }

    let prepared = prepared_claude(["claude", "--model", "sonnet", "--bare", "-p", "ping"]);
    assert!(
        claude_hook_downgrade_note(&prepared)
            .unwrap()
            .contains("Claude bare mode")
    );
}

#[test]
fn claude_hook_downgrade_detects_inherited_environment_with_claude_truthiness() {
    {
        let _env = EnvScope::set(&[
            (
                "CLAUDE_CODE_SAFE_MODE",
                Some(std::ffi::OsStr::new(" TrUe ")),
            ),
            ("CLAUDE_CODE_SIMPLE", Some(std::ffi::OsStr::new("YES"))),
        ]);
        let prepared = prepared_claude(["claude"]);
        let note = claude_hook_downgrade_note(&prepared).unwrap();
        assert!(note.contains("Claude safe and bare modes"));
    }
    {
        let _env = EnvScope::set(&[
            ("CLAUDE_CODE_SAFE_MODE", Some(std::ffi::OsStr::new("0"))),
            ("CLAUDE_CODE_SIMPLE", Some(std::ffi::OsStr::new("false"))),
        ]);
        let prepared = prepared_claude(["claude", "--restricted"]);
        assert!(claude_hook_downgrade_note(&prepared).is_none());
    }
}

#[test]
fn codex_session_hook_state_rejects_every_malformed_generated_shape() {
    let malformed = [
        (
            json!({"hooks": {"SessionStart": {}}}),
            "hook groups were malformed",
        ),
        (
            json!({"hooks": {"SessionStart": [true]}}),
            "hook group was malformed",
        ),
        (
            json!({"hooks": {"SessionStart": [{}]}}),
            "hook handlers were malformed",
        ),
        (
            json!({"hooks": {"SessionStart": [{"hooks": [true]}]}}),
            "command hook was malformed",
        ),
        (
            json!({"hooks": {"SessionStart": [{"hooks": [{"type": "prompt", "command": "relay"}]}]}}),
            "hook was not a command",
        ),
        (
            json!({"hooks": {"SessionStart": [{"hooks": [{"type": "command"}]}]}}),
            "hook command was missing",
        ),
    ];
    for (generated, expected) in malformed {
        let error = crate::agents::codex::launch::session_hook_state_override(&generated)
            .unwrap_err()
            .to_string();
        assert!(error.contains(expected), "{error}");
    }

    let generated = json!({
        "hooks": {
            "PreToolUse": [{
                "matcher": "*",
                "hooks": [{
                    "type": "command",
                    "command": "/opt/nemo relay/bin/nemo-relay hook-forward codex",
                    "timeout": 0,
                    "statusMessage": "Forwarding to Relay"
                }]
            }]
        }
    });
    let group = generated["hooks"]["PreToolUse"][0].as_object().unwrap();
    let handler = &group["hooks"].as_array().unwrap()[0];
    let hash =
        crate::agents::codex::launch::command_hook_hash("pre_tool_use", group, handler).unwrap();

    let normalized_handler = json!({
        "type": "command",
        "command": "/opt/nemo relay/bin/nemo-relay hook-forward codex",
        "timeout": 1,
        "statusMessage": "Forwarding to Relay"
    });
    assert_eq!(
        hash,
        crate::agents::codex::launch::command_hook_hash("pre_tool_use", group, &normalized_handler)
            .unwrap()
    );

    let mut without_matcher = group.clone();
    without_matcher.remove("matcher");
    assert_ne!(
        hash,
        crate::agents::codex::launch::command_hook_hash("pre_tool_use", &without_matcher, handler)
            .unwrap()
    );

    let mut without_status = normalized_handler;
    without_status
        .as_object_mut()
        .unwrap()
        .remove("statusMessage");
    assert_ne!(
        hash,
        crate::agents::codex::launch::command_hook_hash("pre_tool_use", group, &without_status)
            .unwrap()
    );

    let state = crate::agents::codex::launch::session_hook_state_override(&generated).unwrap();
    assert!(state.contains("pre_tool_use"));
    assert!(state.contains("trusted_hash"));
    assert!(state.contains("enabled=false"));
}

#[test]
fn claude_prompt_named_like_the_host_does_not_capture_relay_flags() {
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };
    let prepared = PreparedAgentLaunch::new(
        CodingAgent::ClaudeCode,
        vec!["claude".into(), "--".into(), "claude".into()],
        "http://127.0.0.1:1234",
        &resolved,
        true,
    )
    .unwrap();
    let separator = prepared.argv.iter().position(|arg| arg == "--").unwrap();
    assert_eq!(&prepared.argv[separator..], &["--", "claude"]);
    assert_eq!(prepared.argv[1], "--plugin-dir");
}

#[test]
fn hook_write_helpers_cover_toml_escaping() {
    let temp = tempfile::tempdir().unwrap();
    let written_hooks = temp.path().join("written/hooks.json");
    std::fs::create_dir_all(written_hooks.parent().unwrap()).unwrap();
    crate::agents::claude::launch::write_hooks(&written_hooks, json!({"hooks": []})).unwrap();
    assert!(
        std::fs::read_to_string(&written_hooks)
            .unwrap()
            .contains("hooks")
    );

    let groups = crate::agents::codex::launch::hook_groups_toml(&json!([{
        "matcher": "Shell\"Run",
        "hooks": [{"command": "nemo-relay \"quoted\""}]
    }]));
    assert!(groups.contains("matcher=\"Shell\\\"Run\""));
    assert!(groups.contains("command=\"nemo-relay \\\"quoted\\\"\""));

    let escaped = crate::agents::codex::launch::toml_string(r#"C:\tmp\"quoted""#);
    assert!(escaped.starts_with('"'));
    assert!(escaped.ends_with('"'));
    assert!(escaped.contains(r#"C:\\tmp\\"#));
    assert!(escaped.contains(r#"\"quoted\""#));
}

#[cfg(unix)]
#[test]
fn exit_code_preserves_normal_and_shell_wrapped_codes() {
    let _cwd = crate::test_support::CwdTestScope::locked();
    let status = std::process::Command::new("/bin/sh")
        .args(["-c", "exit 7"])
        .status()
        .unwrap();
    assert_eq!(exit_code(status), ExitCode::from(7));

    let status = std::process::Command::new("/bin/sh")
        .args(["-c", "exit 300"])
        .status()
        .unwrap();
    assert_eq!(exit_code(status), ExitCode::from(44));
}

// This e2e test uses Unix process exit semantics and a shell script named after the inferred host.
// Windows `.cmd` argv delivery is covered independently by `agent_process_tests`.
#[cfg(unix)]
#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn run_starts_gateway_injects_env_and_returns_agent_exit_code() {
    let _guard = crate::test_support::PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let _cwd = crate::test_support::CwdTestScope::locked();
    let _env = EnvScope::without_managed_bootstrap();
    let config = temp.path().join("config.toml");
    std::fs::write(&config, "[upstream]\n").unwrap();
    let output = temp.path().join("env.txt");
    let command_argv = fake_agent_command(temp.path(), &output);
    let command = RunOverrides {
        chatgpt_codex_base_url: None,
        // Leave `agent: None` so the launcher infers from argv[0] and uses `command_argv`
        // (our fake-agent.sh) as the full argv. With --agent set, the resolver appends
        // command as pass-through after the configured/default binary — not what this test
        // wants, since it specifically asserts that argv[0] is the fake script.
        agent: None,
        config: Some(config),
        openai_base_url: None,
        anthropic_base_url: None,
        session_metadata: None,
        plugin_config_path: None,
        dry_run: false,
        print: false,
        command: command_argv,
    };

    let code = run(command, None).await.unwrap();

    assert_eq!(code, ExitCode::from(7));
    let url = std::fs::read_to_string(output).unwrap();
    assert!(url.starts_with("http://127.0.0.1:"));
    assert!(!url.ends_with(":0"));
}

#[cfg(unix)]
fn fake_agent_command(temp: &Path, output: &Path) -> Vec<String> {
    // Name the script `codex` (not `fake-agent.sh`) so `CodingAgent::infer` recognizes the
    // argv[0] basename without us needing to set `--agent` explicitly. With `--agent` set,
    // the resolver appends `command.command` as pass-through args after the configured/default
    // binary — wrong for this test, which wants the fake script itself to be argv[0].
    let script = temp.join("codex");
    std::fs::write(
        &script,
        format!(
            "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then\n  echo 'codex-cli 0.150.0'\n  exit 0\nfi\nprintf '%s' \"$NEMO_RELAY_GATEWAY_URL\" > \"{}\"\nexit 7\n",
            output.display()
        ),
    )
    .unwrap();
    make_executable(&script);
    vec![script.display().to_string()]
}

#[tokio::test]
async fn dry_run_does_not_spawn_agent() {
    let command = RunOverrides {
        chatgpt_codex_base_url: None,
        agent: None,
        config: None,
        openai_base_url: None,
        anthropic_base_url: None,
        session_metadata: None,
        plugin_config_path: None,
        dry_run: true,
        print: false,
        command: vec!["/path/that/does/not/exist/codex".into()],
    };

    let code = run(command, None).await.unwrap();

    assert_eq!(code, ExitCode::SUCCESS);
}

#[tokio::test]
async fn transparent_launcher_does_not_initialize_logging_sinks_directly() {
    let temp = tempfile::tempdir().unwrap();
    let log_path = temp.path().join("should-not-create.log.jsonl");
    let config_path = temp.path().join("config.toml");
    std::fs::write(
        &config_path,
        format!(
            "[[logging.sinks]]\npath = {}\n",
            crate::agents::codex::launch::toml_string(log_path.to_string_lossy().as_ref()),
        ),
    )
    .unwrap();

    let command = RunOverrides {
        chatgpt_codex_base_url: None,
        agent: Some(CodingAgent::Codex),
        config: Some(config_path),
        openai_base_url: None,
        anthropic_base_url: None,
        session_metadata: None,
        plugin_config_path: None,
        dry_run: true,
        print: false,
        command: vec!["codex".into()],
    };

    let code = run(command, None).await.unwrap();

    assert_eq!(code, ExitCode::SUCCESS);
    assert!(
        !log_path.exists(),
        "logging initialization belongs to command dispatch, not the transparent launcher"
    );
}

#[tokio::test]
async fn dry_run_does_not_hydrate_dynamic_plugin_lifecycle_state() {
    let _cwd = crate::test_support::CwdTestScope::locked();
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugins/acme");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    let manifest_path = plugin_dir.join("relay-plugin.toml");
    std::fs::write(
        &manifest_path,
        r#"
manifest_version = 1

[plugin]
id = "acme.worker"
kind = "worker"

[compat]
relay = ">=1.0.0,<2.0"
worker_protocol = "nvidia.nemo.relay.worker.v1"

[capabilities]
items = ["plugin_worker"]

[defaults]

[load]
runtime = "python"
entrypoint = "acme.worker:create_plugin"
"#,
    )
    .unwrap();
    let config_path = temp.path().join("config.toml");
    std::fs::write(&config_path, "").unwrap();
    std::fs::write(
        temp.path().join("plugins.toml"),
        format!(
            "[[plugins.dynamic]]\nmanifest = {:?}\n",
            manifest_path.to_string_lossy()
        ),
    )
    .unwrap();

    let command = RunOverrides {
        chatgpt_codex_base_url: None,
        agent: Some(CodingAgent::Codex),
        config: Some(config_path),
        openai_base_url: None,
        anthropic_base_url: None,
        session_metadata: None,
        plugin_config_path: None,
        dry_run: true,
        print: false,
        command: vec!["codex".into()],
    };

    let code = run(command, None).await.unwrap();

    assert_eq!(code, ExitCode::SUCCESS);
    assert!(!temp.path().join(".dynamic-plugins.json").exists());
}

#[tokio::test]
async fn wait_for_health_reports_unready_gateway() {
    let error = wait_for_health("http://127.0.0.1:1", "test-fingerprint")
        .await
        .unwrap_err()
        .to_string();

    assert!(error.contains("gateway did not become ready"), "{error}");
}

#[test]
fn only_explicit_cli_process_tree_metrics_need_an_owned_target() {
    let mut gateway = GatewayConfig {
        plugin_config: Some(json!({
            "version": 1,
            "components": [{
                "kind": "resource_metrics",
                "enabled": true,
                "config": {"measurement_scope": "process_tree"}
            }]
        })),
        ..GatewayConfig::default()
    };
    assert!(cli_process_tree_metrics_enabled(&gateway));

    gateway.plugin_config.as_mut().unwrap()["components"][0]["config"] = json!({});
    assert!(!cli_process_tree_metrics_enabled(&gateway));

    gateway.plugin_config.as_mut().unwrap()["components"][0]["config"] =
        json!({"measurement_scope": "process_tree"});
    gateway.plugin_config.as_mut().unwrap()["components"][0]["enabled"] = json!(false);
    assert!(!cli_process_tree_metrics_enabled(&gateway));
}

#[cfg(unix)]
#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn gateway_failure_terminates_the_agent_and_restores_private_state() {
    let temp = tempfile::tempdir().unwrap();
    let _cwd = crate::test_support::CwdTestScope::locked();
    let wrapper_pid_path = temp.path().join("wrapper.pid");
    let descendant_pid_path = temp.path().join("descendant.pid");
    let script = temp.path().join("test-agent");
    std::fs::write(
        &script,
        "#!/bin/sh\necho $$ > \"$1\"\nsh -c 'echo $$ > \"$1\"; while :; do :; done' descendant \"$2\" &\nwait \"$!\"\n",
    )
    .unwrap();
    make_executable(&script);
    let overlay = temp.path().join("private-overlay");
    std::fs::create_dir_all(&overlay).unwrap();
    let prepared = PreparedAgentLaunch {
        argv: vec![
            script.display().to_string(),
            wrapper_pid_path.display().to_string(),
            descendant_pid_path.display().to_string(),
        ],
        host_index: 0,
        env: Vec::new(),
        temp_dirs: vec![overlay.clone()],
        notes: Vec::new(),
        non_tty_warnings: Vec::new(),
        proxy_credential: crate::provider_auth::TransparentProxyCredential::from_static(
            "test-proxy-token",
        ),
        secret_env_names: Vec::new(),
    };
    let observed_wrapper_pid_path = wrapper_pid_path.clone();
    let observed_descendant_pid_path = descendant_pid_path.clone();
    let task = tokio::spawn(async move {
        for _ in 0..500 {
            if observed_wrapper_pid_path.exists() && observed_descendant_pid_path.exists() {
                return Err(CliError::Launch("injected gateway failure".into()));
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        Err(CliError::Launch(
            "test agent did not publish its process ID".into(),
        ))
    });
    let (shutdown_tx, _shutdown_rx) = oneshot::channel();
    let running_server = RunningGateway {
        shutdown_tx,
        task,
        trace_endpoints: Vec::new(),
    };

    let error = tokio::time::timeout(
        Duration::from_secs(10),
        supervise_prepared_run(&prepared, running_server, false),
    )
    .await
    .expect("agent supervision did not finish")
    .unwrap_err()
    .to_string();

    assert!(error.contains("injected gateway failure"), "{error}");
    assert!(!overlay.exists());
    for pid_path in [wrapper_pid_path, descendant_pid_path] {
        let pid = std::fs::read_to_string(pid_path).unwrap();
        let deadline = std::time::Instant::now() + Duration::from_secs(5);
        loop {
            // SAFETY: Signal 0 performs an existence check and does not alter the target process.
            let result = unsafe { libc::kill(pid.trim().parse().unwrap(), 0) };
            if result == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
                break;
            }
            assert!(
                std::time::Instant::now() < deadline,
                "agent process {pid} was not reaped"
            );
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    }
}

#[cfg(unix)]
#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn gateway_teardown_failure_keeps_agent_exit_code_and_restores_private_state() {
    let _cwd = crate::test_support::CwdTestScope::locked();
    for code in [0, 7] {
        let temp = tempfile::tempdir().unwrap();
        let overlay = temp.path().join("private-overlay");
        std::fs::create_dir_all(&overlay).unwrap();
        let prepared = PreparedAgentLaunch {
            argv: vec!["/bin/sh".into(), "-c".into(), format!("exit {code}")],
            host_index: 0,
            env: Vec::new(),
            temp_dirs: vec![overlay.clone()],
            notes: Vec::new(),
            non_tty_warnings: Vec::new(),
            proxy_credential: crate::provider_auth::TransparentProxyCredential::from_static(
                "test-proxy-token",
            ),
            secret_env_names: Vec::new(),
        };
        let (shutdown_tx, shutdown_rx) = oneshot::channel();
        let task = tokio::spawn(async move {
            shutdown_rx.await.unwrap();
            Err(CliError::Config(
                "injected exporter delivery failure".into(),
            ))
        });
        let result = tokio::time::timeout(
            Duration::from_secs(5),
            supervise_prepared_run(
                &prepared,
                RunningGateway {
                    shutdown_tx,
                    task,
                    trace_endpoints: Vec::new(),
                },
                false,
            ),
        )
        .await
        .expect("agent supervision did not finish")
        .unwrap();

        assert_eq!(result, ExitCode::from(code));
        assert!(!overlay.exists());
    }
}

#[tokio::test]
async fn gateway_stop_aborts_a_task_that_exceeds_the_grace_period() {
    let (shutdown_tx, _shutdown_rx) = oneshot::channel();
    let (started_tx, started_rx) = oneshot::channel();
    let (dropped_tx, dropped_rx) = oneshot::channel();
    let task = tokio::spawn(async move {
        let _drop_signal = DropSignal(Some(dropped_tx));
        let _ = started_tx.send(());
        std::future::pending::<Result<(), CliError>>().await
    });
    started_rx.await.unwrap();
    let gateway = RunningGateway {
        shutdown_tx,
        task,
        trace_endpoints: Vec::new(),
    };

    tokio::time::timeout(
        Duration::from_secs(1),
        gateway.stop_with_interrupt_and_timeout(std::future::pending(), Duration::from_millis(10)),
    )
    .await
    .expect("forced gateway shutdown did not finish")
    .unwrap();
    tokio::time::timeout(Duration::from_secs(1), dropped_rx)
        .await
        .expect("aborted gateway task was not dropped")
        .unwrap();
}

#[tokio::test]
async fn gateway_stop_interrupt_aborts_a_stuck_task() {
    let (shutdown_tx, _shutdown_rx) = oneshot::channel();
    let (started_tx, started_rx) = oneshot::channel();
    let (dropped_tx, dropped_rx) = oneshot::channel();
    let task = tokio::spawn(async move {
        let _drop_signal = DropSignal(Some(dropped_tx));
        let _ = started_tx.send(());
        std::future::pending::<Result<(), CliError>>().await
    });
    started_rx.await.unwrap();
    let gateway = RunningGateway {
        shutdown_tx,
        task,
        trace_endpoints: Vec::new(),
    };

    tokio::time::timeout(
        Duration::from_secs(1),
        gateway.stop_with_interrupt_and_timeout(
            async { Ok(()) },
            TRANSPARENT_GATEWAY_SHUTDOWN_TIMEOUT,
        ),
    )
    .await
    .expect("interrupt did not force gateway shutdown")
    .unwrap();
    tokio::time::timeout(Duration::from_secs(1), dropped_rx)
        .await
        .expect("interrupted gateway task was not dropped")
        .unwrap();
}

#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn execute_live_run_reports_gateway_startup_error_when_health_check_fails() {
    let _guard = crate::test_support::PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let _cwd = crate::test_support::CwdTestScope::locked();
    let _env = EnvScope::without_managed_bootstrap();
    crate::test_support::plugin_host::test_close_plugin_host().unwrap();
    let resolved = ResolvedConfig {
        gateway: GatewayConfig::default(),
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };
    let prepared = PreparedAgentLaunch::new(
        CodingAgent::ClaudeCode,
        vec!["claude".into()],
        "http://127.0.0.1:1234",
        &resolved,
        false,
    )
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let gateway_url = format!("http://{}", listener.local_addr().unwrap());
    let gateway_config = GatewayConfig {
        plugin_config: Some(json!({
            "version": 1,
            "components": [{
                "kind": OBSERVABILITY_PLUGIN_KIND,
                "enabled": true,
                "config": {
                    "version": 1,
                    "atof": {
                        "enabled": true,
                        "mode": "invalid"
                    }
                }
            }]
        })),
        ..GatewayConfig::default()
    };

    let error = TransparentRun {
        agent: CodingAgent::ClaudeCode,
        prepared,
        resolved: ResolvedConfig {
            gateway: gateway_config,
            ..resolved
        },
        dynamic_plugins: Vec::new(),
        listener,
        gateway_url,
        dry_run: false,
        print: false,
    }
    .execute()
    .await
    .unwrap_err()
    .to_string();

    assert!(error.contains("ATOF mode"));
    assert!(!error.contains("gateway did not become ready"));
}

#[cfg(unix)]
fn make_executable(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let mut permissions = std::fs::metadata(path).unwrap().permissions();
    permissions.set_mode(0o755);
    std::fs::set_permissions(path, permissions).unwrap();
}

// The extension redirects pi's model traffic only when the gateway forwards to the endpoint the
// selected model would otherwise call. It cannot discover that on its own -- the gateway resolves
// one upstream per API family from static configuration and strips client-supplied dispatch
// headers -- so the launcher has to tell it. Without these two variables the extension has no safe
// basis to redirect and deliberately stays put, which shows up as a session with no LLM spans.
#[test]
fn pi_launch_passes_the_gateway_upstreams_the_extension_redirects_against() {
    let _guard = current_dir_lock().lock().unwrap();
    let temp = tempfile::tempdir().unwrap();
    let extension = write_relay_pi_package(&temp.path().join("checkout"));
    // Pin pi's agent directory at an empty one: the launcher now falls back to a
    // user-scope install, so a developer's own would otherwise decide this result.
    let empty_agent_dir = temp.path().join("agent");
    std::fs::create_dir_all(&empty_agent_dir).unwrap();
    let _env = EnvScope::set(&[
        (
            crate::agents::pi::launch::PI_EXTENSION_PATH_ENV,
            Some(extension.as_os_str()),
        ),
        (
            crate::agents::pi::doctor::PI_AGENT_DIR_ENV,
            Some(empty_agent_dir.as_os_str()),
        ),
    ]);

    let resolved = ResolvedConfig {
        gateway: GatewayConfig {
            openai_base_url: "https://integrate.api.nvidia.com/v1".into(),
            anthropic_base_url: "https://anthropic.internal.example/".into(),
            ..GatewayConfig::default()
        },
        agents: AgentConfigs::default(),
        ..ResolvedConfig::default()
    };
    let prepared = PreparedAgentLaunch::new(
        CodingAgent::Pi,
        vec!["pi".into()],
        "http://127.0.0.1:4040",
        &resolved,
        false,
    )
    .unwrap();

    let env = |name: &str| {
        prepared
            .env
            .iter()
            .find(|(key, _)| key == name)
            .map(|(_, value)| value.as_str())
    };
    assert_eq!(
        env(crate::agents::pi::launch::PI_OPENAI_UPSTREAM_ENV),
        Some("https://integrate.api.nvidia.com/v1"),
    );
    assert_eq!(
        env(crate::agents::pi::launch::PI_ANTHROPIC_UPSTREAM_ENV),
        Some("https://anthropic.internal.example/"),
    );
    assert_eq!(
        env(crate::agents::pi::launch::PI_GATEWAY_URL_ENV),
        Some("http://127.0.0.1:4040"),
    );

    // The note has to state the condition, not promise LLM spans: a model on any other provider
    // keeps calling its own endpoint.
    let note = prepared.notes.join(" ");
    assert!(
        note.contains("https://integrate.api.nvidia.com/v1"),
        "the launch note should name the upstream redirection is judged against: {note}"
    );
}

/// A directory pi resolves as this extension: a manifest naming it, beside an
/// entry point. Returns the entry point, which is what `-e` is pointed at.
fn write_relay_pi_package(dir: &std::path::Path) -> std::path::PathBuf {
    std::fs::create_dir_all(dir).unwrap();
    std::fs::write(dir.join("package.json"), r#"{"name": "nemo-relay-pi"}"#).unwrap();
    let entry = dir.join("index.ts");
    std::fs::write(&entry, "export default () => {};").unwrap();
    entry
}

// The install routes the README documents -- `pi install <path>` and a file drop
// into `~/.pi/agent/extensions/` -- set no environment variable, and no document
// tells a user to set one. While launching read only that variable, `doctor`
// reported the extension as ready and the launcher refused to start.
#[test]
fn pi_launch_finds_a_user_scope_install_without_an_environment_variable() {
    let _guard = current_dir_lock().lock().unwrap();
    let temp = tempfile::tempdir().unwrap();
    let agent_dir = temp.path().join("agent");
    let installed = agent_dir.join("extensions").join("nemo-relay");
    write_relay_pi_package(&installed);
    let _env = EnvScope::set(&[
        (crate::agents::pi::launch::PI_EXTENSION_PATH_ENV, None),
        (
            crate::agents::pi::doctor::PI_AGENT_DIR_ENV,
            Some(agent_dir.as_os_str()),
        ),
    ]);

    let prepared = PreparedAgentLaunch::new(
        CodingAgent::Pi,
        vec!["pi".into()],
        "http://127.0.0.1:4040",
        &ResolvedConfig::default(),
        false,
    )
    .unwrap();

    // pi de-duplicates the merged command-line and discovered extension sets by
    // canonical path, so passing `-e` for something it would have found anyway
    // loads it once -- and keeps the load working under `--no-extensions`.
    let rendered = installed.display().to_string();
    assert!(
        prepared
            .argv
            .windows(2)
            .any(|pair| pair[0] == "-e" && pair[1] == rendered),
        "a user-scope install must be launchable: {:?}",
        prepared.argv
    );
}

// `-e` adds to pi's set rather than replacing it, and pi de-duplicates by path, not by package,
// so a second distinct copy loads beside the launched one and every hook is posted twice -- each
// turn closed as superseded by its own duplicate. Nothing suppresses discovery from here without
// also dropping the user's own extensions, so the launch is refused and both copies are named.
#[test]
fn pi_launch_refuses_when_two_copies_would_load() {
    let _guard = current_dir_lock().lock().unwrap();
    let temp = tempfile::tempdir().unwrap();
    let explicit = write_relay_pi_package(&temp.path().join("checkout"));
    let agent_dir = temp.path().join("agent");
    let installed = agent_dir.join("extensions").join("nemo-relay");
    write_relay_pi_package(&installed);
    let _env = EnvScope::set(&[
        (
            crate::agents::pi::launch::PI_EXTENSION_PATH_ENV,
            Some(explicit.as_os_str()),
        ),
        (
            crate::agents::pi::doctor::PI_AGENT_DIR_ENV,
            Some(agent_dir.as_os_str()),
        ),
    ]);

    let prepared = PreparedAgentLaunch::new(
        CodingAgent::Pi,
        vec!["pi".into()],
        "http://127.0.0.1:4040",
        &ResolvedConfig::default(),
        false,
    );

    let Err(error) = prepared else {
        panic!("a second distinct copy must refuse the launch");
    };
    let message = error.to_string();
    // Both paths, because the user has to pick one and cannot without knowing where they are.
    assert!(
        message.contains(&explicit.display().to_string())
            && message.contains(&installed.display().to_string()),
        "the launch error should name both copies: {message}"
    );
}

// The note describes a *second* copy, so it must not fire for a project entry pi's settings
// switch off (it never loads) nor for one that canonicalizes to the launched package (pi
// de-duplicates by path, so it loads once).
#[test]
fn a_project_copy_that_cannot_double_the_trace_is_not_noted() {
    let _guard = current_dir_lock().lock().unwrap();
    let temp = tempfile::tempdir().unwrap();
    let project = temp.path().join("project");
    let shared = project.join(".pi").join("extensions").join("nemo-relay");
    write_relay_pi_package(&shared);
    // A project settings entry pointing at a copy whose extensions are filtered off.
    std::fs::create_dir_all(project.join(".pi")).unwrap();
    write_relay_pi_package(&project.join("off"));
    std::fs::write(
        project.join(".pi").join("settings.json"),
        r#"{"packages": [{"source": "../off", "extensions": []}]}"#,
    )
    .unwrap();
    let empty_agent_dir = temp.path().join("agent");
    std::fs::create_dir_all(&empty_agent_dir).unwrap();
    // Launch the very copy the project holds, so the remaining project site is the same package.
    let _env = EnvScope::set(&[
        (
            crate::agents::pi::launch::PI_EXTENSION_PATH_ENV,
            Some(shared.as_os_str()),
        ),
        (
            crate::agents::pi::doctor::PI_AGENT_DIR_ENV,
            Some(empty_agent_dir.as_os_str()),
        ),
    ]);
    let previous = std::env::current_dir().unwrap();
    std::env::set_current_dir(&project).unwrap();

    let prepared = PreparedAgentLaunch::new(
        CodingAgent::Pi,
        vec!["pi".into()],
        "http://127.0.0.1:4040",
        &ResolvedConfig::default(),
        false,
    );

    std::env::set_current_dir(previous).unwrap();
    let prepared = prepared.expect("the same package reached twice is one copy");
    let notes = prepared.notes.join(" ");
    assert!(
        !notes.contains("second copy of this extension under the project"),
        "neither project site can double the trace: {notes}"
    );
}

// `-e` is never trust-gated. Promoting a project-scoped install to it would run
// repository code pi itself declined to trust, which is the failure the preflight
// exists to warn about rather than to work around.
#[test]
fn pi_launch_refuses_to_promote_a_project_scoped_install() {
    let _guard = current_dir_lock().lock().unwrap();
    let temp = tempfile::tempdir().unwrap();
    let project = temp.path().join("project");
    write_relay_pi_package(&project.join(".pi").join("extensions").join("nemo-relay"));
    let empty_agent_dir = temp.path().join("agent");
    std::fs::create_dir_all(&empty_agent_dir).unwrap();
    let _env = EnvScope::set(&[
        (crate::agents::pi::launch::PI_EXTENSION_PATH_ENV, None),
        (
            crate::agents::pi::doctor::PI_AGENT_DIR_ENV,
            Some(empty_agent_dir.as_os_str()),
        ),
    ]);
    let previous = std::env::current_dir().unwrap();
    std::env::set_current_dir(&project).unwrap();

    let prepared = PreparedAgentLaunch::new(
        CodingAgent::Pi,
        vec!["pi".into()],
        "http://127.0.0.1:4040",
        &ResolvedConfig::default(),
        false,
    );

    std::env::set_current_dir(previous).unwrap();
    let Err(error) = prepared else {
        panic!("a project-scoped install must not be promoted to `-e`");
    };
    assert!(
        error.to_string().contains("trust-gated"),
        "the launch error should say why the install it can see was not used: {error}"
    );
}

#[cfg(unix)]
#[tokio::test]
async fn resource_metrics_target_failure_terminates_child_and_stops_gateway() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};

    let temp = tempfile::tempdir().unwrap();
    let overlay = temp.path().join("private-overlay");
    std::fs::create_dir_all(&overlay).unwrap();
    let prepared = PreparedAgentLaunch {
        argv: vec!["/bin/sleep".into(), "60".into()],
        host_index: 0,
        env: Vec::new(),
        temp_dirs: vec![overlay.clone()],
        notes: Vec::new(),
        non_tty_warnings: Vec::new(),
        proxy_credential: crate::provider_auth::TransparentProxyCredential::from_static(
            "test-proxy-token",
        ),
        secret_env_names: Vec::new(),
    };
    let stopped = Arc::new(AtomicBool::new(false));
    let stopped_by_gateway = Arc::clone(&stopped);
    let (shutdown_tx, shutdown_rx) = oneshot::channel();
    let task = tokio::spawn(async move {
        shutdown_rx.await.unwrap();
        stopped_by_gateway.store(true, Ordering::SeqCst);
        Ok(())
    });
    let process_id = AtomicU32::new(0);
    let error = tokio::time::timeout(
        Duration::from_secs(10),
        supervise_prepared_run_with_target(
            &prepared,
            RunningGateway {
                shutdown_tx,
                task,
                trace_endpoints: Vec::new(),
            },
            true,
            |child| {
                process_id.store(child.process_id().unwrap(), Ordering::SeqCst);
                Err(CliError::Launch("injected metric target failure".into()))
            },
        ),
    )
    .await
    .expect("target failure cleanup did not finish")
    .unwrap_err();
    assert!(error.to_string().contains("injected metric target failure"));
    assert!(stopped.load(Ordering::SeqCst));
    assert!(!overlay.exists());
    // SAFETY: Signal 0 only checks whether the reaped child still exists.
    assert_eq!(
        unsafe { libc::kill(process_id.load(Ordering::SeqCst) as i32, 0) },
        -1
    );
    assert_eq!(
        std::io::Error::last_os_error().raw_os_error(),
        Some(libc::ESRCH)
    );
}

#[cfg(any(unix, windows))]
#[tokio::test]
async fn supervised_resource_metrics_selects_the_owned_child_and_restores_target() {
    use nemo_relay_plugin_host::resource_metrics;

    let _guard = crate::test_support::PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let launch = resource_metrics::prepare_cli_resource_metrics_process_tree().unwrap();
    let mut host = nemo_relay_plugin_host::initialize_exact(
        serde_json::from_value(json!({
            "components": [{"kind": "resource_metrics", "enabled": true, "config": {
                "measurement_scope": "process_tree",
                "cpu": {"enabled": false}, "memory": {"enabled": false},
                "disk": {"enabled": false}, "gpu": {"enabled": false},
                "network": {"enabled": false}
            }}]
        }))
        .unwrap(),
    )
    .await
    .unwrap();
    let temp = tempfile::tempdir().unwrap();
    let overlay = temp.path().join("private-overlay");
    std::fs::create_dir_all(&overlay).unwrap();
    #[cfg(unix)]
    let argv = vec!["/bin/sleep".into(), "60".into()];
    #[cfg(windows)]
    let argv = vec![
        "cmd.exe".into(),
        "/c".into(),
        "ping -n 60 127.0.0.1 >nul".into(),
    ];
    let prepared = PreparedAgentLaunch {
        argv,
        host_index: 0,
        env: Vec::new(),
        temp_dirs: vec![overlay.clone()],
        notes: Vec::new(),
        non_tty_warnings: Vec::new(),
        proxy_credential: crate::provider_auth::TransparentProxyCredential::from_static(
            "test-proxy-token",
        ),
        secret_env_names: Vec::new(),
    };
    let (snapshot_tx, snapshot_rx) = oneshot::channel();
    let task = tokio::spawn(async move {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
        loop {
            if let Ok(snapshot) = resource_metrics::collect().await {
                let count = &snapshot
                    .process
                    .as_ref()
                    .unwrap()
                    .active_count
                    .as_ref()
                    .unwrap()
                    .value;
                #[cfg(unix)]
                let ready = *count == 1_u64;
                #[cfg(windows)]
                let ready = *count == 2_u64;
                if ready {
                    snapshot_tx.send(snapshot).unwrap();
                    return Err(CliError::Launch("finished observing owned metrics".into()));
                }
            }
            assert!(
                tokio::time::Instant::now() < deadline,
                "owned target was not installed"
            );
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    });
    let (shutdown_tx, _shutdown_rx) = oneshot::channel();
    let error = tokio::time::timeout(
        Duration::from_secs(15),
        supervise_prepared_run(
            &prepared,
            RunningGateway {
                shutdown_tx,
                task,
                trace_endpoints: Vec::new(),
            },
            true,
        ),
    )
    .await
    .unwrap()
    .unwrap_err();
    assert!(
        error
            .to_string()
            .contains("finished observing owned metrics")
    );
    assert_eq!(
        snapshot_rx.await.unwrap().measurement_scope,
        resource_metrics::ResourceMeasurementScope::ProcessTree
    );
    assert!(!overlay.exists());
    // The target guard restores the pending launch state until shutdown.
    assert!(resource_metrics::collect().await.is_err());
    drop(launch);
    host.close().unwrap();
}

#[test]
fn transparent_codex_launch_injects_voice_url_without_overriding_cli_or_profiles() {
    let _guard = current_dir_lock().lock().unwrap();
    let dir = tempfile::tempdir().unwrap();
    let _env = EnvScope::set(&[("CODEX_HOME", Some(dir.path().as_os_str()))]);
    let path = dir.path().join("config.toml");
    std::fs::write(&path, "forced_login_method = \"chatgpt\"\n[profiles.custom]\nexperimental_realtime_webrtc_call_base_url = \"https://voice.example/custom\"\n").unwrap();
    let resolved = ResolvedConfig::default();
    let generated =
        "experimental_realtime_webrtc_call_base_url=\"http://127.0.0.1:47999/backend-api/codex\"";
    for (argv, inject) in [
        (vec!["codex", "exec", "prompt"], true),
        (vec!["codex", "--profile", "custom"], false),
        (vec!["codex", "--profile=custom"], false),
        (
            vec![
                "codex",
                "-c",
                "experimental_realtime_webrtc_call_base_url=\"https://voice.example/cli\"",
            ],
            false,
        ),
        (
            vec![
                "codex",
                "--config=experimental_realtime_webrtc_call_base_url=\"https://voice.example/cli\"",
            ],
            false,
        ),
        (vec!["codex", "-c", "forced_login_method=\"api\""], false),
        (
            vec![
                "codex",
                "exec",
                "--",
                "experimental_realtime_webrtc_call_base_url=prompt",
            ],
            true,
        ),
    ] {
        let prepared = PreparedAgentLaunch::new(
            CodingAgent::Codex,
            argv.into_iter().map(str::to_string).collect(),
            "http://127.0.0.1:47999",
            &resolved,
            false,
        )
        .unwrap();
        assert_eq!(
            prepared.argv.iter().any(|arg| arg == generated),
            inject,
            "{:?}",
            prepared.argv
        );
    }
}

/// Codex warns "clamping ... hook timeout to 3s" when a `SessionEnd` or `Interrupt` hook asks for
/// more than 3 seconds, so every Relay hook source writes 3 for those two and keeps 30 elsewhere.
/// Claude Code has no such cap, so its `SessionEnd` keeps 30.
#[test]
fn codex_teardown_hooks_are_generated_within_the_codex_timeout_cap() {
    let timeout =
        |hooks: &serde_json::Value, event: &str| hooks[event][0]["hooks"][0]["timeout"].as_u64();
    let codex = generated_hooks(CodingAgent::Codex, "relay hook-forward")["hooks"].clone();
    assert_eq!(timeout(&codex, "SessionEnd"), Some(3));
    assert_eq!(timeout(&codex, "Interrupt"), Some(3));
    assert_eq!(timeout(&codex, "Stop"), Some(30));
    let claude = generated_hooks(CodingAgent::ClaudeCode, "relay hook-forward")["hooks"].clone();
    assert_eq!(timeout(&claude, "SessionEnd"), Some(30));

    assert!(
        crate::agents::codex::launch::hook_groups_toml(&codex["Interrupt"]).contains("timeout=3}")
    );
    assert!(crate::agents::codex::launch::hook_groups_toml(&codex["Stop"]).contains("timeout=30}"));

    let checked_in: serde_json::Value = serde_json::from_str(include_str!(
        "../../../../../integrations/coding-agents/codex/hooks/hooks.json"
    ))
    .unwrap();
    for event in ["SessionEnd", "Interrupt"] {
        assert_eq!(timeout(&checked_in["hooks"], event), Some(3), "{event}");
    }
    assert_eq!(timeout(&checked_in["hooks"], "Stop"), Some(30));
}

/// Codex caps `SessionEnd` and `Interrupt` hook timeouts at 3 seconds before hashing, so a
/// hash built from the raw timeout leaves those hooks `modified` and they never run. The
/// expected values are the `currentHash` Codex 0.154 `hooks/list` reports for this exact hook.
#[test]
fn codex_end_hook_trust_hashes_match_codex_timeout_normalization() {
    let group = serde_json::Map::new();
    let handler = json!({
        "type": "command",
        "command": "nemo-relay hook-forward codex --gateway-url http://127.0.0.1:47632 --forward-only --fail-open",
        "timeout": 30
    });
    for (event_key, codex_hash) in [
        (
            "stop",
            "sha256:1cc37b844b4c345a3b142deaa941d14c61955bee131327d3dbb946cf855523e3",
        ),
        (
            "session_end",
            "sha256:efff3dc7eccd88a11b31e1b8d72e5c19d290a0efdb49bbd83529e7c2d2a2b65c",
        ),
        (
            "interrupt",
            "sha256:03fb0c4b3cb283dc21a0d6bcbd80918fae1b7a5dccb6a76fbfe787fc59ef5f0e",
        ),
    ] {
        assert_eq!(
            crate::agents::codex::launch::command_hook_hash(event_key, &group, &handler).unwrap(),
            codex_hash,
            "{event_key}"
        );
    }
    // A zero or missing timeout falls back to Codex's 1-second teardown default.
    let mut handler = handler;
    for timeout in [Some(0), None] {
        match timeout {
            Some(value) => handler["timeout"] = json!(value),
            None => {
                handler.as_object_mut().unwrap().remove("timeout");
            }
        }
        assert_eq!(
            crate::agents::codex::launch::command_hook_hash("session_end", &group, &handler)
                .unwrap(),
            "sha256:17dc6a8151fb58d3eaa8d9b2820f53ac5cba88029fe04b2c9db9ce25f7821ec7",
            "{timeout:?}"
        );
    }
}
