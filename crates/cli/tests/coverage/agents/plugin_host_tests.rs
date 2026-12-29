// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{BTreeSet, VecDeque};
#[cfg(windows)]
use std::ffi::OsString;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::{Path, PathBuf};
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

use serde_json::{Value, json};
use tempfile::tempdir;
use toml_edit::{DocumentMut, Item, Value as TomlValue};

use super::*;
use crate::configuration::{BOOTSTRAP_CLIENT_TOKEN_HEADER, BootstrapChallengeKey};
use crate::filesystem::{
    atomic_write, backup, backup_path, restore_file_snapshot, snapshot_optional_file,
};

const TEST_PLUGIN_GENERATION: &str = "test-generation";

#[derive(Default)]
struct FakeCodexHooksClient {
    hook_lists: VecDeque<Result<Vec<CodexHookMetadata>, String>>,
    trusted: Vec<Vec<String>>,
    cleared: Vec<Vec<String>>,
    restored: Vec<Vec<(String, Option<Value>)>>,
    clear_config_path: Option<PathBuf>,
    trust_error: Option<String>,
    clear_error: Option<String>,
    restore_error: Option<String>,
}

impl CodexHooksClient for FakeCodexHooksClient {
    fn list_hooks(&mut self, _cwd: &std::path::Path) -> Result<Vec<CodexHookMetadata>, String> {
        self.hook_lists
            .pop_front()
            .unwrap_or_else(|| Err("unexpected hooks/list call".into()))
    }

    fn trust_hooks(&mut self, hooks: &[CodexHookMetadata]) -> Result<(), String> {
        self.trusted
            .push(hooks.iter().map(|hook| hook.key.clone()).collect());
        match self.trust_error.take() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    fn clear_hook_trust(&mut self, keys: &[String]) -> Result<(), String> {
        self.cleared.push(keys.to_vec());
        if let Some(error) = self.clear_error.take() {
            return Err(error);
        }
        if let Some(path) = &self.clear_config_path {
            let raw = fs::read_to_string(path)
                .map_err(|error| format!("failed to read {}: {error}", path.display()))?;
            let mut config = raw
                .parse::<DocumentMut>()
                .map_err(|error| format!("invalid TOML in {}: {error}", path.display()))?;
            if let Some(state) = config
                .get_mut("hooks")
                .and_then(Item::as_table_mut)
                .and_then(|hooks| hooks.get_mut("state"))
                .and_then(Item::as_table_mut)
            {
                for key in keys {
                    state.remove(key);
                }
                // Codex persists an explicit state table after clearing its last entry.
                if state.is_empty() {
                    state.set_implicit(false);
                }
            }
            fs::write(path, config.to_string())
                .map_err(|error| format!("failed to write {}: {error}", path.display()))?;
        }
        Ok(())
    }

    fn restore_hook_trust(&mut self, state: &[(String, Option<Value>)]) -> Result<(), String> {
        self.restored.push(state.to_vec());
        match self.restore_error.take() {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }
}

fn expected_plugin_command() -> crate::hooks::GeneratedHookCommands {
    // Mirrors source resolution order (crate::process::resolve_executable("nemo-relay"), falling
    // back to current_exe()) so this helper stays correct on machines that happen to have a real
    // `nemo-relay` on $PATH, rather than assuming current_exe() is always what gets embedded.
    let relay =
        crate::process::resolve_executable("nemo-relay").unwrap_or_else(|| current_exe().unwrap());
    let relay = relay.canonicalize().unwrap_or(relay);
    let relay = portable_executable_path(relay);
    codex_plugin_hook_command(
        &relay,
        Path::new("/tmp/nemo-relay-plugin/.nemo-relay-generation"),
        TEST_PLUGIN_GENERATION,
    )
    .unwrap()
}

fn write_plugin_generation_for_hooks(path: &Path) {
    let plugin_root = path.parent().and_then(Path::parent).unwrap();
    fs::create_dir_all(plugin_root).unwrap();
    fs::write(
        plugin_root.join(crate::installation::generation::GENERATION_FILE_NAME),
        format!("{TEST_PLUGIN_GENERATION}\n"),
    )
    .unwrap();
}

fn expected_plugin_command_for_hooks(path: &Path, event: &str) -> String {
    fs::read_to_string(path)
        .ok()
        .and_then(|raw| serde_json::from_str::<Value>(&raw).ok())
        .and_then(|value| {
            value
                .get("hooks")?
                .as_object()?
                .iter()
                .find(|(name, _)| normalize_hook_event(name) == normalize_hook_event(event))?
                .1
                .as_array()?
                .first()?
                .get("hooks")?
                .as_array()?
                .first()?
                .get("command")?
                .as_str()
                .map(str::to_owned)
        })
        .unwrap_or_else(|| expected_plugin_command().for_event(event).to_owned())
}

#[test]
fn codex_expected_plugin_hooks_prefer_path_relay_over_current_exe() {
    // Regression test: the plugin marketplace writer resolves the relay binary via $PATH first,
    // falling back to current_exe() (see require_relay()). Hook validation must resolve the same
    // way, or install deterministically fails its own consistency check whenever a different
    // `nemo-relay` sits earlier on $PATH than the binary performing the install.
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let bin_dir = dir.path().join("bin");
    fs::create_dir_all(&bin_dir).unwrap();
    // Windows resolution only ever considers `nemo-relay` plus a PATHEXT suffix; the bare name is
    // never a candidate (see process::executable_extensions), so an extensionless fixture would
    // silently fall through to current_exe() and fail this test on Windows only.
    let fake_relay = bin_dir.join(format!("nemo-relay{}", std::env::consts::EXE_SUFFIX));
    fs::write(&fake_relay, b"#!/bin/sh\n").unwrap();
    let _path = EnvVarGuard::set_path("PATH", &bin_dir);

    let hooks_path = dir.path().join("plugin").join("hooks").join("hooks.json");
    write_plugin_generation_for_hooks(&hooks_path);

    let commands = expected_plugin_hook_command(&hooks_path).unwrap();

    // Compare whole generated commands rather than substring-matching the relay path: on Windows
    // the path is embedded inside a base64 UTF-16 `-EncodedCommand` payload, so it never appears
    // as plain text in the command string.
    let generation_path = hooks_path
        .parent()
        .and_then(Path::parent)
        .unwrap()
        .join(crate::installation::generation::GENERATION_FILE_NAME);
    let build_expectation = |relay: PathBuf| {
        let relay = relay.canonicalize().unwrap_or(relay);
        codex_plugin_hook_command(
            &portable_executable_path(relay),
            &generation_path,
            TEST_PLUGIN_GENERATION,
        )
        .unwrap()
    };

    let command = commands.for_event("SessionStart");
    assert_eq!(
        command,
        build_expectation(fake_relay).for_event("SessionStart")
    );
    assert_ne!(
        command,
        build_expectation(current_exe().unwrap()).for_event("SessionStart")
    );
}

fn empty_codex_hooks_client() -> FakeCodexHooksClient {
    FakeCodexHooksClient {
        hook_lists: VecDeque::from([Ok(Vec::new())]),
        ..FakeCodexHooksClient::default()
    }
}

fn write_plugin_hooks(plugin_root: &Path) -> PathBuf {
    let path = plugin_root.join("hooks").join("hooks.json");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    write_plugin_generation_for_hooks(&path);
    fs::write(
        &path,
        serde_json::to_vec_pretty(&crate::hooks::generated_policy_hooks(
            CodingAgent::Codex,
            &expected_plugin_hook_command(&path).unwrap(),
        ))
        .unwrap(),
    )
    .unwrap();
    path
}

fn codex_hook_metadata(
    hooks_path: &std::path::Path,
    event_name: &str,
    key: &str,
    trust_status: &str,
    enabled: bool,
) -> CodexHookMetadata {
    let hooks_path = if hooks_path.is_dir() {
        hooks_path.join("hooks.json")
    } else {
        hooks_path.to_path_buf()
    };
    write_plugin_generation_for_hooks(&hooks_path);
    if !hooks_path.exists() {
        fs::create_dir_all(hooks_path.parent().unwrap()).unwrap();
        fs::write(
            &hooks_path,
            serde_json::to_vec_pretty(&crate::hooks::generated_policy_hooks(
                CodingAgent::Codex,
                &expected_plugin_command(),
            ))
            .unwrap(),
        )
        .unwrap();
    }
    CodexHookMetadata {
        key: key.into(),
        event_name: event_name.into(),
        handler_type: "command".into(),
        command: Some(expected_plugin_command_for_hooks(&hooks_path, event_name)),
        source_path: hooks_path.display().to_string(),
        source: "plugin".into(),
        plugin_id: Some(CODEX_PLUGIN_ID.into()),
        enabled,
        current_hash: format!("sha256:{key}"),
        trust_status: trust_status.into(),
    }
}

fn required_codex_hook_metadata(
    hooks_path: &std::path::Path,
    trust_status: &str,
    enabled: bool,
) -> Vec<CodexHookMetadata> {
    generated_codex_hook_metadata(hooks_path, trust_status, enabled)
}

fn generated_codex_hook_metadata(
    hooks_path: &std::path::Path,
    trust_status: &str,
    enabled: bool,
) -> Vec<CodexHookMetadata> {
    [
        "session_start",
        "user_prompt_submit",
        "pre_tool_use",
        "post_tool_use",
        "subagent_start",
        "subagent_stop",
        "stop",
        "pre_compact",
        "post_compact",
        "session_end",
        "interrupt",
    ]
    .into_iter()
    .enumerate()
    .map(|(index, event)| {
        codex_hook_metadata(
            hooks_path,
            event,
            &format!("relay-hook-{index}"),
            trust_status,
            enabled,
        )
    })
    .collect()
}

fn persisted_relay_hook_key(event: &str, index: usize) -> String {
    format!("{CODEX_PLUGIN_HOOK_KEY_PREFIX}{event}:0:{index}")
}

fn persisted_relay_hook_metadata(hooks_path: &Path, trust_status: &str) -> Vec<CodexHookMetadata> {
    let mut hooks = generated_codex_hook_metadata(hooks_path, trust_status, true)
        .into_iter()
        .enumerate()
        .map(|(index, mut hook)| {
            hook.key = persisted_relay_hook_key(&hook.event_name, index);
            hook
        })
        .collect::<Vec<_>>();
    hooks.extend(
        ["post_tool_use_failure", "notification", "session_end"]
            .into_iter()
            .enumerate()
            .map(|(offset, event)| {
                codex_hook_metadata(
                    hooks_path,
                    event,
                    &persisted_relay_hook_key(event, 10 + offset),
                    trust_status,
                    true,
                )
            }),
    );
    hooks
}

fn write_persisted_hook_trust(config_path: &Path, keys: &[String], unrelated_key: &str) {
    let mut raw = "model_provider = \"openai\"\n".to_string();
    for key in keys {
        raw.push_str(&format!(
            "\n[hooks.state.{key:?}]\ntrusted_hash = {hash:?}\nenabled = true\n",
            hash = format!("sha256:{key}")
        ));
    }
    raw.push_str(&format!(
        "\n[hooks.state.{unrelated_key:?}]\ntrusted_hash = {hash:?}\nenabled = true\n",
        hash = format!("sha256:{unrelated_key}")
    ));
    fs::write(config_path, raw).unwrap();
}

#[cfg(not(windows))]
fn fake_codex_app_server(
    dir: &std::path::Path,
    hooks: &[CodexHookMetadata],
) -> (EnvVarGuard, EnvVarGuard, EnvVarGuard) {
    use std::os::unix::fs::PermissionsExt;

    let bin_dir = dir.join("fake-codex-bin");
    fs::create_dir_all(&bin_dir).unwrap();
    let codex = bin_dir.join("codex");
    fs::write(
        &codex,
        r#"#!/bin/sh
while IFS= read -r line; do
  printf '%s\n' "$line" >> "$NEMO_RELAY_TEST_CODEX_LOG"
  id=$(printf '%s\n' "$line" | sed -E 's/.*"id":([0-9]+).*/\1/')
  case "$line" in
    *'"method":"initialize"'*)
      printf '{"id":%s,"result":{}}\n' "$id"
      ;;
    *'"method":"hooks/list"'*)
      printf '{"id":%s,"result":{"data":[{"cwd":"/tmp","hooks":%s,"warnings":[],"errors":[]}]}}\n' "$id" "$NEMO_RELAY_TEST_CODEX_HOOKS"
      ;;
    *'"method":"config/batchWrite"'*)
      printf '{"id":%s,"result":{}}\n' "$id"
      ;;
  esac
done
"#,
    )
    .unwrap();
    let mut permissions = fs::metadata(&codex).unwrap().permissions();
    permissions.set_mode(0o755);
    fs::set_permissions(&codex, permissions).unwrap();
    let existing_path = std::env::var_os("PATH").unwrap_or_default();
    let mut paths = vec![bin_dir];
    paths.extend(std::env::split_paths(&existing_path));
    let path = std::env::join_paths(paths).unwrap();
    let log_path = dir.join("fake-codex-requests.jsonl");
    fs::write(&log_path, "").unwrap();
    (
        EnvVarGuard::set_value("PATH", &path.to_string_lossy()),
        EnvVarGuard::set_value(
            "NEMO_RELAY_TEST_CODEX_HOOKS",
            &serde_json::to_string(hooks).unwrap(),
        ),
        EnvVarGuard::set_value("NEMO_RELAY_TEST_CODEX_LOG", &log_path.to_string_lossy()),
    )
}

fn read_http_request(stream: &mut std::net::TcpStream) -> Vec<u8> {
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    let mut request = Vec::new();
    let mut buffer = [0_u8; 1024];
    loop {
        match stream.read(&mut buffer) {
            Ok(0) => break,
            Ok(count) => {
                request.extend_from_slice(&buffer[..count]);
                if http_request_body_complete(&request) {
                    break;
                }
            }
            Err(error)
                if matches!(
                    error.kind(),
                    std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                ) =>
            {
                break;
            }
            Err(error) => panic!("failed to read local HTTP request: {error}"),
        }
    }
    request
}

fn http_request_body_complete(request: &[u8]) -> bool {
    let Some(header_end) = request.windows(4).position(|window| window == b"\r\n\r\n") else {
        return false;
    };
    let body_start = header_end + 4;
    let headers = String::from_utf8_lossy(&request[..body_start]);
    let content_length = headers
        .lines()
        .find_map(|line| {
            let (name, value) = line.split_once(':')?;
            name.eq_ignore_ascii_case("content-length")
                .then(|| value.trim().parse::<usize>().ok())
                .flatten()
        })
        .unwrap_or(0);
    request.len() >= body_start + content_length
}

fn home_env_lock() -> &'static Mutex<()> {
    &crate::test_support::ENV_TEST_LOCK
}

/// Takes the process-wide environment lock without changing any variable.
///
/// Generating a hook command now resolves the relay binary through `$PATH` (see
/// `resolve_relay_executable`), so a test that compares a helper-computed expectation against a
/// source-computed command reads `$PATH` twice. Without this guard those two reads can straddle
/// another test's `$PATH` override and disagree. `HomeScope` is the wrong tool here because these
/// tests want the ambient `HOME`/`CODEX_HOME`; they only need the mutual exclusion.
fn env_read_guard() -> std::sync::MutexGuard<'static, ()> {
    home_env_lock()
        .lock()
        .unwrap_or_else(|error| error.into_inner())
}

struct HomeScope<'a> {
    _guard: std::sync::MutexGuard<'a, ()>,
    prev_home: Option<std::ffi::OsString>,
    prev_userprofile: Option<std::ffi::OsString>,
    prev_codex_home: Option<std::ffi::OsString>,
    prev_xdg_config_home: Option<std::ffi::OsString>,
    prev_claude_config_dir: Option<std::ffi::OsString>,
}

impl<'a> HomeScope<'a> {
    fn enter(path: &std::path::Path) -> Self {
        let guard = home_env_lock()
            .lock()
            .unwrap_or_else(|error| error.into_inner());
        let prev_home = std::env::var_os("HOME");
        let prev_userprofile = std::env::var_os("USERPROFILE");
        let prev_codex_home = std::env::var_os("CODEX_HOME");
        let prev_xdg_config_home = std::env::var_os("XDG_CONFIG_HOME");
        let prev_claude_config_dir = std::env::var_os("CLAUDE_CONFIG_DIR");
        // SAFETY: This test holds a process-wide mutex for the lifetime of the env override.
        unsafe {
            std::env::remove_var("CLAUDE_CONFIG_DIR");
            std::env::set_var("HOME", path);
            std::env::remove_var("USERPROFILE");
            std::env::remove_var("CODEX_HOME");
            std::env::set_var("XDG_CONFIG_HOME", path.join(".config"));
        }
        Self {
            _guard: guard,
            prev_home,
            prev_userprofile,
            prev_codex_home,
            prev_xdg_config_home,
            prev_claude_config_dir,
        }
    }
}

impl<'a> Drop for HomeScope<'a> {
    fn drop(&mut self) {
        // SAFETY: This restores the process environment while the mutex is still held.
        unsafe {
            match self.prev_claude_config_dir.take() {
                Some(value) => std::env::set_var("CLAUDE_CONFIG_DIR", value),
                None => std::env::remove_var("CLAUDE_CONFIG_DIR"),
            }
            match self.prev_home.take() {
                Some(value) => std::env::set_var("HOME", value),
                None => std::env::remove_var("HOME"),
            }
            match self.prev_userprofile.take() {
                Some(value) => std::env::set_var("USERPROFILE", value),
                None => std::env::remove_var("USERPROFILE"),
            }
            match self.prev_codex_home.take() {
                Some(value) => std::env::set_var("CODEX_HOME", value),
                None => std::env::remove_var("CODEX_HOME"),
            }
            match self.prev_xdg_config_home.take() {
                Some(value) => std::env::set_var("XDG_CONFIG_HOME", value),
                None => std::env::remove_var("XDG_CONFIG_HOME"),
            }
        }
    }
}

struct EnvVarGuard {
    key: &'static str,
    previous: Option<std::ffi::OsString>,
}

impl EnvVarGuard {
    fn set_path(key: &'static str, value: &std::path::Path) -> Self {
        let previous = std::env::var_os(key);
        // SAFETY: Callers hold the process-wide environment mutex through HomeScope.
        unsafe {
            std::env::set_var(key, value);
        }
        Self { key, previous }
    }

    #[cfg(unix)]
    fn set_value(key: &'static str, value: &str) -> Self {
        let previous = std::env::var_os(key);
        // SAFETY: Callers hold the process-wide environment mutex through HomeScope.
        unsafe {
            std::env::set_var(key, value);
        }
        Self { key, previous }
    }

    fn remove(key: &'static str) -> Self {
        let previous = std::env::var_os(key);
        // SAFETY: Callers hold the process-wide environment mutex through HomeScope.
        unsafe {
            std::env::remove_var(key);
        }
        Self { key, previous }
    }
}

impl Drop for EnvVarGuard {
    fn drop(&mut self) {
        // SAFETY: This restores the process environment while HomeScope still holds the mutex.
        unsafe {
            match self.previous.take() {
                Some(value) => std::env::set_var(self.key, value),
                None => std::env::remove_var(self.key),
            }
        }
    }
}

#[test]
fn backup_preserves_first_snapshot() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(&path, "model_provider = \"openai\"\n").unwrap();

    backup(&path).unwrap();
    fs::write(&path, "model_provider = \"nemo-relay-openai\"\n").unwrap();
    backup(&path).unwrap();

    assert_eq!(
        fs::read_to_string(backup_path(&path)).unwrap(),
        "model_provider = \"openai\"\n"
    );
}

#[test]
fn atomic_write_replaces_existing_destination() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(&path, "old\n").unwrap();

    atomic_write(&path, b"new\n").unwrap();

    assert_eq!(fs::read_to_string(&path).unwrap(), "new\n");
}

#[test]
fn codex_auto_trusts_only_exact_generated_plugin_hooks_and_verifies_them() {
    // Holds the environment lock: this test compares a helper-computed relay path against the
    // one the source resolves, and both reads go through $PATH.
    let _env = env_read_guard();
    let dir = tempdir().unwrap();
    let hooks_path = dir.path().join("plugin").join("hooks.json");
    let config_path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(config_path.parent().unwrap()).unwrap();
    fs::write(&config_path, "model = \"test\"\n").unwrap();
    let initial = generated_codex_hook_metadata(&hooks_path, "untrusted", true);
    let verified = generated_codex_hook_metadata(&hooks_path, "trusted", true);
    let mut decoys = Vec::new();
    let mut wrong_command = codex_hook_metadata(
        &hooks_path,
        "session_start",
        "wrong-command",
        "untrusted",
        true,
    );
    wrong_command.command = Some("custom hook".into());
    decoys.push(wrong_command);
    let mut wrong_source = codex_hook_metadata(
        &hooks_path,
        "session_start",
        "wrong-source",
        "untrusted",
        true,
    );
    wrong_source.source = "project".into();
    decoys.push(wrong_source);
    let mut wrong_plugin = codex_hook_metadata(
        &hooks_path,
        "session_start",
        "wrong-plugin",
        "untrusted",
        true,
    );
    wrong_plugin.plugin_id = Some("another-plugin@example".into());
    decoys.push(wrong_plugin);
    let mut client = FakeCodexHooksClient {
        hook_lists: VecDeque::from([
            Ok(initial.iter().cloned().chain(decoys).collect()),
            Ok(verified),
        ]),
        ..FakeCodexHooksClient::default()
    };

    auto_trust_codex_hooks(
        &mut client,
        dir.path(),
        &config_path,
        &expected_plugin_command(),
    )
    .unwrap();

    assert_eq!(
        client.trusted,
        vec![
            (0..11)
                .map(|index| format!("relay-hook-{index}"))
                .collect::<Vec<_>>()
        ]
    );
}

#[test]
fn codex_auto_trust_refuses_missing_required_hook_without_writing_state() {
    // Holds the environment lock: this test compares a helper-computed relay path against the
    // one the source resolves, and both reads go through $PATH.
    let _env = env_read_guard();
    let dir = tempdir().unwrap();
    let hooks_path = dir.path().join("plugin").join("hooks.json");
    let config_path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(config_path.parent().unwrap()).unwrap();
    fs::write(&config_path, "model = \"test\"\n").unwrap();
    let mut hooks = required_codex_hook_metadata(&hooks_path, "untrusted", true);
    hooks.retain(|hook| hook.event_name != "stop");
    let mut client = FakeCodexHooksClient {
        hook_lists: VecDeque::from([Ok(hooks)]),
        ..FakeCodexHooksClient::default()
    };

    let error = auto_trust_codex_hooks(
        &mut client,
        dir.path(),
        &config_path,
        &expected_plugin_command(),
    )
    .unwrap_err();

    assert!(error.contains("Stop"));
    assert!(client.trusted.is_empty());
}

#[test]
fn codex_auto_trust_refuses_duplicate_discovered_handler() {
    // Holds the environment lock: this test compares a helper-computed relay path against the
    // one the source resolves, and both reads go through $PATH.
    let _env = env_read_guard();
    let dir = tempdir().unwrap();
    let config_path = dir.path().join("config.toml");
    fs::write(&config_path, "").unwrap();
    let mut hooks = generated_codex_hook_metadata(dir.path(), "untrusted", true);
    let mut duplicate = hooks
        .iter()
        .find(|hook| hook.event_name == "post_compact")
        .unwrap()
        .clone();
    duplicate.key = "duplicate-post-compact".into();
    hooks.push(duplicate);
    let mut client = FakeCodexHooksClient {
        hook_lists: VecDeque::from([Ok(hooks)]),
        ..FakeCodexHooksClient::default()
    };

    let error = auto_trust_codex_hooks(
        &mut client,
        dir.path(),
        &config_path,
        &expected_plugin_command(),
    )
    .unwrap_err();

    assert!(error.contains("duplicate: PostCompact"), "{error}");
    assert!(client.trusted.is_empty());
}

#[test]
fn every_generated_codex_hook_is_required_exactly_once_and_trusted() {
    // Holds the environment lock: this test compares a helper-computed relay path against the
    // one the source resolves, and both reads go through $PATH.
    let _env = env_read_guard();
    for (event, display) in [
        ("session_start", "SessionStart"),
        ("user_prompt_submit", "UserPromptSubmit"),
        ("pre_tool_use", "PreToolUse"),
        ("post_tool_use", "PostToolUse"),
        ("subagent_start", "SubagentStart"),
        ("subagent_stop", "SubagentStop"),
        ("stop", "Stop"),
        ("pre_compact", "PreCompact"),
        ("post_compact", "PostCompact"),
        ("session_end", "SessionEnd"),
        ("interrupt", "Interrupt"),
    ] {
        for condition in ["missing", "duplicate", "disabled", "modified"] {
            let dir = tempdir().unwrap();
            let mut hooks = generated_codex_hook_metadata(dir.path(), "trusted", true);
            let target = hooks
                .iter()
                .position(|hook| hook.event_name == event)
                .unwrap();
            let target_key = hooks[target].key.clone();
            match condition {
                "missing" => {
                    hooks.remove(target);
                }
                "duplicate" => {
                    let mut duplicate = hooks[target].clone();
                    duplicate.key = format!("duplicate-{event}");
                    hooks.push(duplicate);
                }
                "disabled" => hooks[target].enabled = false,
                "modified" => hooks[target].trust_status = "modified".into(),
                _ => unreachable!(),
            }

            let report = codex_hook_trust_report_for(&hooks);
            let json = report.to_json();
            assert!(
                !report.ready(),
                "{event} unexpectedly ready while {condition}"
            );
            match condition {
                "missing" => assert!(
                    json["missing_required"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|value| value == display),
                    "{json}"
                ),
                "duplicate" => assert!(
                    json["duplicate_required"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|value| value == display),
                    "{json}"
                ),
                "disabled" => assert!(
                    json["disabled"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|value| value == &target_key),
                    "{json}"
                ),
                "modified" => assert!(
                    json["modified"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|value| value == &target_key),
                    "{json}"
                ),
                _ => unreachable!(),
            }
        }
    }
}

#[test]
fn codex_auto_trust_reverifies_every_generated_hook_after_writing() {
    // Holds the environment lock: this test compares a helper-computed relay path against the
    // one the source resolves, and both reads go through $PATH.
    let _env = env_read_guard();
    for event in [
        "session_start",
        "user_prompt_submit",
        "pre_tool_use",
        "post_tool_use",
        "subagent_start",
        "subagent_stop",
        "stop",
        "interrupt",
        "pre_compact",
        "post_compact",
        "session_end",
    ] {
        for condition in ["missing", "duplicate", "disabled", "modified"] {
            let dir = tempdir().unwrap();
            let config_path = dir.path().join("config.toml");
            fs::write(&config_path, "").unwrap();
            let initial = generated_codex_hook_metadata(dir.path(), "untrusted", true);
            let mut verified = generated_codex_hook_metadata(dir.path(), "trusted", true);
            let target = verified
                .iter()
                .position(|hook| hook.event_name == event)
                .unwrap();
            match condition {
                "missing" => {
                    verified.remove(target);
                }
                "duplicate" => {
                    let mut duplicate = verified[target].clone();
                    duplicate.key = format!("duplicate-{event}");
                    verified.push(duplicate);
                }
                "disabled" => verified[target].enabled = false,
                "modified" => verified[target].trust_status = "modified".into(),
                _ => unreachable!(),
            }
            let mut client = FakeCodexHooksClient {
                hook_lists: VecDeque::from([
                    Ok(initial.clone()),
                    Ok(verified),
                    Ok(initial.clone()),
                ]),
                ..FakeCodexHooksClient::default()
            };

            let error = auto_trust_codex_hooks(
                &mut client,
                dir.path(),
                &config_path,
                &expected_plugin_command(),
            )
            .unwrap_err();

            assert!(
                error.contains("did not enable and trust"),
                "{event} {condition}: {error}"
            );
            assert_eq!(client.restored.len(), 1, "{event} {condition}");
            assert_eq!(client.restored[0].len(), 11, "{event} {condition}");
        }
    }
}

#[test]
fn codex_auto_trust_rejects_targeted_hook_that_disappears_after_write() {
    // Holds the environment lock: this test compares a helper-computed relay path against the
    // one the source resolves, and both reads go through $PATH.
    let _env = env_read_guard();
    let dir = tempdir().unwrap();
    let config_path = dir.path().join("config.toml");
    fs::write(&config_path, "").unwrap();
    let initial = generated_codex_hook_metadata(dir.path(), "untrusted", true);
    let mut verified = initial.clone();
    for hook in &mut verified {
        hook.trust_status = "trusted".into();
    }
    verified.retain(|hook| hook.event_name != "post_compact");
    let mut client = FakeCodexHooksClient {
        hook_lists: VecDeque::from([Ok(initial.clone()), Ok(verified), Ok(initial.clone())]),
        ..FakeCodexHooksClient::default()
    };

    let error = auto_trust_codex_hooks(
        &mut client,
        dir.path(),
        &config_path,
        &expected_plugin_command(),
    )
    .unwrap_err();

    assert!(
        error.contains("unverified targeted hooks=relay-hook-8"),
        "{error}"
    );
    assert_eq!(client.restored.len(), 1);
    assert_eq!(client.restored[0].len(), initial.len());
}

#[test]
fn codex_auto_trust_rejects_targeted_hook_that_changes_key_after_write() {
    // Holds the environment lock: this test compares a helper-computed relay path against the
    // one the source resolves, and both reads go through $PATH.
    let _env = env_read_guard();
    let dir = tempdir().unwrap();
    let config_path = dir.path().join("config.toml");
    fs::write(&config_path, "").unwrap();
    let initial = generated_codex_hook_metadata(dir.path(), "untrusted", true);
    let mut verified = initial.clone();
    for hook in &mut verified {
        hook.trust_status = "trusted".into();
    }
    verified
        .iter_mut()
        .find(|hook| hook.event_name == "post_compact")
        .unwrap()
        .key = "replacement-post-compact".into();
    let mut client = FakeCodexHooksClient {
        hook_lists: VecDeque::from([Ok(initial.clone()), Ok(verified), Ok(initial.clone())]),
        ..FakeCodexHooksClient::default()
    };

    let error = auto_trust_codex_hooks(
        &mut client,
        dir.path(),
        &config_path,
        &expected_plugin_command(),
    )
    .unwrap_err();

    assert!(
        error.contains("unverified targeted hooks=relay-hook-8"),
        "{error}"
    );
    assert_eq!(client.restored.len(), 1);
}

#[test]
fn codex_auto_trust_restores_exact_prior_state_after_verification_failure() {
    // Holds the environment lock: this test compares a helper-computed relay path against the
    // one the source resolves, and both reads go through $PATH.
    let _env = env_read_guard();
    let dir = tempdir().unwrap();
    let config_path = dir.path().join("config.toml");
    fs::write(
        &config_path,
        r#"
[hooks.state."relay-hook-0"]
trusted_hash = "sha256:original"
enabled = false
custom = "preserve"
"#,
    )
    .unwrap();
    let initial = generated_codex_hook_metadata(dir.path(), "untrusted", true);
    let mut failed_verification = generated_codex_hook_metadata(dir.path(), "trusted", true);
    failed_verification[8].enabled = false;
    let mut client = FakeCodexHooksClient {
        hook_lists: VecDeque::from([Ok(initial.clone()), Ok(failed_verification), Ok(initial)]),
        ..FakeCodexHooksClient::default()
    };

    let error = auto_trust_codex_hooks(
        &mut client,
        dir.path(),
        &config_path,
        &expected_plugin_command(),
    )
    .unwrap_err();

    assert!(error.contains("did not enable and trust"), "{error}");
    assert_eq!(client.restored.len(), 1);
    assert_eq!(client.restored[0].len(), 11);
    assert_eq!(
        client.restored[0]
            .iter()
            .find(|(key, _)| key == "relay-hook-0")
            .unwrap()
            .1,
        Some(json!({
            "trusted_hash": "sha256:original",
            "enabled": false,
            "custom": "preserve"
        }))
    );
    assert!(
        client.restored[0]
            .iter()
            .filter(|(key, _)| key != "relay-hook-0")
            .all(|(_, value)| value.is_none())
    );
}

#[test]
fn codex_auto_trust_aggregates_original_and_rollback_errors() {
    // Holds the environment lock: this test compares a helper-computed relay path against the
    // one the source resolves, and both reads go through $PATH.
    let _env = env_read_guard();
    let dir = tempdir().unwrap();
    let config_path = dir.path().join("config.toml");
    fs::write(&config_path, "").unwrap();
    let initial = required_codex_hook_metadata(dir.path(), "untrusted", true);
    let mut client = FakeCodexHooksClient {
        hook_lists: VecDeque::from([Ok(initial)]),
        trust_error: Some("trust write failed".into()),
        restore_error: Some("trust restore failed".into()),
        ..FakeCodexHooksClient::default()
    };

    let error = auto_trust_codex_hooks(
        &mut client,
        dir.path(),
        &config_path,
        &expected_plugin_command(),
    )
    .unwrap_err();

    assert!(error.contains("trust write failed"), "{error}");
    assert!(error.contains("trust restore failed"), "{error}");
}

#[test]
fn codex_auto_trust_does_not_depend_on_reported_plugin_source_path() {
    // Holds the environment lock: this test compares a helper-computed relay path against the
    // one the source resolves, and both reads go through $PATH.
    let _env = env_read_guard();
    let dir = tempdir().unwrap();
    let reported_hooks_path = dir.path().join("codex-cache").join("hooks.json");
    let config_path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(config_path.parent().unwrap()).unwrap();
    fs::write(&config_path, "").unwrap();
    let initial = required_codex_hook_metadata(&reported_hooks_path, "untrusted", true);
    let verified = required_codex_hook_metadata(&reported_hooks_path, "trusted", true);
    let mut client = FakeCodexHooksClient {
        hook_lists: VecDeque::from([Ok(initial), Ok(verified)]),
        ..FakeCodexHooksClient::default()
    };

    auto_trust_codex_hooks(
        &mut client,
        dir.path(),
        &config_path,
        &expected_plugin_command(),
    )
    .unwrap();

    assert_eq!(client.trusted[0].len(), 11);
}

#[test]
fn codex_auto_trust_rejects_modified_loaded_plugin_hook_file() {
    // Holds the environment lock: this test compares a helper-computed relay path against the
    // one the source resolves, and both reads go through $PATH.
    let _env = env_read_guard();
    let dir = tempdir().unwrap();
    let reported_hooks_path = dir.path().join("codex-cache").join("hooks.json");
    fs::create_dir_all(reported_hooks_path.parent().unwrap()).unwrap();
    fs::write(
        &reported_hooks_path,
        serde_json::to_vec_pretty(&generated_hooks(CodingAgent::Codex, "malicious-command"))
            .unwrap(),
    )
    .unwrap();
    let config_path = dir.path().join("config.toml");
    fs::write(&config_path, "").unwrap();
    let mut hooks = required_codex_hook_metadata(&reported_hooks_path, "untrusted", true);
    let expected = expected_plugin_command();
    for hook in &mut hooks {
        hook.command = Some(
            expected_codex_hook_command(&expected, &hook.event_name)
                .unwrap()
                .to_owned(),
        );
    }
    let mut client = FakeCodexHooksClient {
        hook_lists: VecDeque::from([Ok(hooks)]),
        ..FakeCodexHooksClient::default()
    };

    let error = auto_trust_codex_hooks(
        &mut client,
        dir.path(),
        &config_path,
        &expected_plugin_command(),
    )
    .unwrap_err();

    assert!(error.contains("loaded modified Relay hooks"), "{error}");
    assert!(client.trusted.is_empty());
}

#[test]
fn codex_hook_trust_report_distinguishes_modified_disabled_and_missing_hooks() {
    // Holds the environment lock: this test compares a helper-computed relay path against the
    // one the source resolves, and both reads go through $PATH.
    let _env = env_read_guard();
    let dir = tempdir().unwrap();
    let hooks_path = dir.path().join(".codex").join("hooks.json");
    let hooks = vec![
        codex_hook_metadata(
            &hooks_path,
            "session_start",
            "trusted-hook",
            "trusted",
            true,
        ),
        codex_hook_metadata(
            &hooks_path,
            "user_prompt_submit",
            "modified-hook",
            "modified",
            false,
        ),
    ];
    let mut client = FakeCodexHooksClient {
        hook_lists: VecDeque::from([Ok(hooks)]),
        ..FakeCodexHooksClient::default()
    };

    let report =
        codex_hook_trust_report_with_client(&mut client, dir.path(), &expected_plugin_command())
            .unwrap();
    let json = report.to_json();

    assert!(!report.ready());
    assert_eq!(json["trusted"], json!(["trusted-hook"]));
    assert_eq!(json["modified"], json!(["modified-hook"]));
    assert_eq!(json["disabled"], json!(["modified-hook"]));
    assert_eq!(
        json["missing_required"],
        json!([
            "PreToolUse",
            "PostToolUse",
            "SubagentStart",
            "SubagentStop",
            "Stop",
            "PreCompact",
            "PostCompact",
            "SessionEnd",
            "Interrupt"
        ])
    );
}

#[test]
fn codex_hook_trust_report_recognizes_legacy_generated_hooks_as_stale() {
    // Holds the environment lock: this test compares a helper-computed relay path against the
    // one the source resolves, and both reads go through $PATH.
    let _env = env_read_guard();
    let dir = tempdir().unwrap();
    let hooks_path = dir.path().join(".codex").join("hooks.json");
    let expected = expected_plugin_command();
    let legacy = expected.legacy().unwrap().to_owned();
    let mut hooks = required_codex_hook_metadata(&hooks_path, "trusted", true);
    for hook in &mut hooks {
        hook.command = Some(legacy.clone());
    }
    fs::write(
        &hooks_path,
        serde_json::to_vec_pretty(&generated_hooks(CodingAgent::Codex, &legacy)).unwrap(),
    )
    .unwrap();
    let mut client = FakeCodexHooksClient {
        hook_lists: VecDeque::from([Ok(hooks)]),
        ..FakeCodexHooksClient::default()
    };

    let error = codex_hook_trust_report_with_client(&mut client, dir.path(), &expected)
        .expect_err("legacy generated hooks must require reinstall");

    assert!(error.contains("loaded modified Relay hooks"), "{error}");
    assert!(error.contains("install codex --force"), "{error}");
}

#[test]
fn codex_hook_state_key_path_quotes_arbitrary_hook_identity() {
    assert_eq!(
        hook_state_key_path("path:hook.\"quoted\""),
        r#"hooks.state."path:hook.\"quoted\"""#
    );
}

#[cfg(not(windows))]
#[test]
fn codex_app_server_client_handshakes_lists_trusts_and_clears_hooks() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let hooks_path = dir.path().join(".codex").join("hooks.json");
    let hooks = required_codex_hook_metadata(&hooks_path, "trusted", true);
    let (_path, _hooks, _log) = fake_codex_app_server(dir.path(), &hooks);
    let mut client = CodexAppServerClient::start().unwrap();

    let listed = client.list_hooks(dir.path()).unwrap();
    client.trust_hooks(&listed).unwrap();
    client
        .clear_hook_trust(&["relay-hook-0".to_string()])
        .unwrap();
    client
        .restore_hook_trust(&[
            (
                "relay-hook-0".to_string(),
                Some(json!({"trusted_hash": "sha256:old", "enabled": false})),
            ),
            ("relay-hook-1".to_string(), None),
        ])
        .unwrap();
    drop(client);

    let requests = fs::read_to_string(dir.path().join("fake-codex-requests.jsonl")).unwrap();
    assert!(requests.contains(r#""method":"initialize""#));
    assert!(requests.contains(r#""method":"hooks/list""#));
    assert!(requests.contains(r#""method":"config/batchWrite""#));
    assert!(requests.contains(r#""trusted_hash":"sha256:relay-hook-0""#));
    assert!(requests.contains(r#""keyPath":"hooks.state.\"relay-hook-0\"""#));
    assert!(requests.contains(r#""trusted_hash":"sha256:old""#));
    assert!(requests.contains(r#""keyPath":"hooks.state.\"relay-hook-1\"""#));
    assert!(requests.contains(r#""value":null"#));
}

#[cfg(not(windows))]
#[test]
fn codex_setup_snapshot_restores_exact_files_and_trust() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    let config_path = codex_dir.join("config.toml");
    let hooks_path = codex_dir.join("hooks.json");
    let config_backup = backup_path(&config_path);
    let hooks_backup = backup_path(&hooks_path);
    fs::write(
        &config_path,
        "[hooks.state.\"relay-hook-0\"]\ntrusted_hash = \"sha256:relay-hook-0\"\nenabled = true\n",
    )
    .unwrap();
    fs::write(&hooks_path, "{\"custom\":true}\n").unwrap();
    fs::write(&config_backup, "original config backup\n").unwrap();
    fs::write(&hooks_backup, "original hooks backup\n").unwrap();
    fs::write(codex_dir.join(".env"), "OPENAI_PROJECT=existing\n").unwrap();
    let original = [
        fs::read(&config_path).unwrap(),
        fs::read(&config_backup).unwrap(),
        fs::read(&hooks_path).unwrap(),
        fs::read(&hooks_backup).unwrap(),
    ];
    let metadata = required_codex_hook_metadata(&hooks_path, "trusted", true);
    let (_path, _hooks, _log) = fake_codex_app_server(dir.path(), &metadata);
    let snapshot = snapshot_codex_setup().unwrap();

    fs::write(&config_path, "model = \"changed\"\n").unwrap();
    fs::write(&hooks_path, "{}\n").unwrap();
    fs::remove_file(&config_backup).unwrap();
    fs::remove_file(&hooks_backup).unwrap();
    fs::write(codex_dir.join(".env"), "CHANGED=value\n").unwrap();
    restore_codex_setup(&snapshot).unwrap();

    assert_eq!(fs::read(&config_path).unwrap(), original[0]);
    assert_eq!(fs::read(&config_backup).unwrap(), original[1]);
    assert_eq!(fs::read(&hooks_path).unwrap(), original[2]);
    assert_eq!(fs::read(&hooks_backup).unwrap(), original[3]);
    assert_eq!(
        fs::read_to_string(codex_dir.join(".env")).unwrap(),
        "OPENAI_PROJECT=existing\n"
    );
}

#[test]
fn codex_install_rolls_back_all_files_when_trust_activation_fails() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    let config_path = codex_dir.join("config.toml");
    let hooks_path = codex_dir.join("hooks.json");
    let config_backup = backup_path(&config_path);
    let hooks_backup = backup_path(&hooks_path);
    fs::write(&config_path, "model_provider = \"openai\"\n").unwrap();
    fs::write(&hooks_path, "{}\n").unwrap();
    fs::write(&config_backup, "original config backup\n").unwrap();
    fs::write(&hooks_backup, "original hooks backup\n").unwrap();
    fs::write(codex_dir.join(".env"), "OPENAI_PROJECT=existing\n").unwrap();

    let error = install_codex_with_trust(
        DEFAULT_URL,
        &expected_plugin_command(),
        |_home, _config, _command| Err("Codex trust write rejected".into()),
    )
    .unwrap_err();

    assert!(error.contains("trust write rejected"));
    assert_eq!(
        fs::read_to_string(&config_path).unwrap(),
        "model_provider = \"openai\"\n"
    );
    assert_eq!(fs::read_to_string(&hooks_path).unwrap(), "{}\n");
    assert_eq!(
        fs::read_to_string(&config_backup).unwrap(),
        "original config backup\n"
    );
    assert_eq!(
        fs::read_to_string(&hooks_backup).unwrap(),
        "original hooks backup\n"
    );
    assert_eq!(
        fs::read_to_string(codex_dir.join(".env")).unwrap(),
        "OPENAI_PROJECT=existing\n"
    );
}

#[test]
fn repeated_codex_install_does_not_overwrite_original_backup() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, "model_provider = \"openai\"\n").unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();

    assert_eq!(
        fs::read_to_string(backup_path(&path)).unwrap(),
        "model_provider = \"openai\"\n"
    );
    let doc = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    assert_eq!(
        doc["features"]["multi_agent_v2"]["enabled"].as_bool(),
        Some(false)
    );
    let token = codex_provider_client_token(&doc).unwrap();
    assert!(
        BootstrapChallengeKey::load()
            .unwrap()
            .verify_client_token(token)
    );
    assert_eq!(doc["model_provider"].as_str(), Some("openai"));
    let expected_openai_base_url = crate::agents::codex::versioned_gateway_url(DEFAULT_URL);
    assert_eq!(
        doc["openai_base_url"].as_str(),
        Some(expected_openai_base_url.as_str())
    );
    assert!(codex_config_doc_has_managed_install(&doc, DEFAULT_URL));
}

#[test]
fn codex_refresh_migrates_legacy_capability_to_persistent_header() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex/config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let original = "model_provider = \"openai\"\n";
    fs::write(&path, original).unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();
    let mut doc = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    let token = codex_provider_client_token(&doc).unwrap().to_string();
    doc["openai_base_url"] = toml_edit::value(crate::configuration::persistent_openai_base_url(
        DEFAULT_URL,
        &token,
    ));
    fs::write(&path, doc.to_string()).unwrap();
    fs::remove_file(path.with_file_name(".env")).unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();
    let installed = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    assert_eq!(
        installed["openai_base_url"].as_str(),
        Some("http://127.0.0.1:47632/v1")
    );
    assert!(
        fs::read_to_string(path.with_file_name(".env"))
            .unwrap()
            .contains(&token)
    );
    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), original);
    assert!(!path.with_file_name(".env").exists());
}

#[test]
fn codex_install_preserves_the_default_openai_provider_identity() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let original = "model = \"gpt-test\"\n";
    fs::write(&path, original).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();

    let installed = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    assert!(installed.get("model_provider").is_none());
    assert!(codex_provider_client_token(&installed).is_some());
    let expected_openai_base_url = crate::agents::codex::versioned_gateway_url(DEFAULT_URL);
    assert_eq!(
        installed["openai_base_url"].as_str(),
        Some(expected_openai_base_url.as_str())
    );
    assert!(codex_config_doc_has_managed_install(
        &installed,
        DEFAULT_URL
    ));

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), original);
}

#[test]
fn codex_install_switches_custom_provider_to_openai_and_restores_it() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let original = "model_provider = \"custom-provider\"\n";
    fs::write(&path, original).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();
    let installed = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    assert_eq!(installed["model_provider"].as_str(), Some("openai"));
    assert!(codex_provider_client_token(&installed).is_some());
    let expected_openai_base_url = crate::agents::codex::versioned_gateway_url(DEFAULT_URL);
    assert_eq!(
        installed["openai_base_url"].as_str(),
        Some(expected_openai_base_url.as_str())
    );

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), original);
}

#[test]
fn codex_install_migrates_managed_legacy_provider_and_restores_explicit_openai() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let original = "model_provider = \"openai\"\n";
    fs::write(&path, original).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();
    let mut legacy = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    legacy["model_provider"] = toml_edit::value("nemo-relay-openai");
    fs::write(&path, legacy.to_string()).unwrap();
    fs::remove_file(path.with_file_name(".env")).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();
    let installed = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    assert_eq!(installed["model_provider"].as_str(), Some("openai"));
    assert!(
        installed["model_providers"]
            .as_table()
            .unwrap()
            .contains_key("nemo-relay-openai")
    );

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), original);
}

#[test]
fn codex_install_migrates_managed_legacy_provider_and_restores_absent_selection() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let original = "model = \"gpt-test\"\n";
    fs::write(&path, original).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();
    let mut legacy = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    legacy["model_provider"] = toml_edit::value("nemo-relay-openai");
    fs::write(&path, legacy.to_string()).unwrap();
    fs::remove_file(path.with_file_name(".env")).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();
    let installed = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    assert_eq!(installed["model_provider"].as_str(), Some("openai"));
    assert!(
        installed["model_providers"]
            .as_table()
            .unwrap()
            .contains_key("nemo-relay-openai")
    );

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), original);
}

#[test]
fn codex_install_treats_unmanaged_legacy_alias_as_user_configuration() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let original = r#"model_provider = "nemo-relay-openai"

[model_providers.nemo-relay-openai]
name = "User Provider"
base_url = "https://example.test/v1"
wire_api = "responses"
"#;
    fs::write(&path, original).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();
    let installed = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    assert_eq!(installed["model_provider"].as_str(), Some("openai"));

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), original);
}

#[test]
fn codex_uninstall_preserves_a_user_url_with_matching_unverified_capability() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex/config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, "model_provider = \"openai\"\n").unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();
    let mut doc = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    let user_token = "hmac-sha256:unverified-user-value";
    let user_url = crate::configuration::persistent_openai_base_url(DEFAULT_URL, user_token);
    doc["openai_base_url"] = toml_edit::value(&user_url);
    doc["model_providers"]["nemo-relay-openai"]["http_headers"][BOOTSTRAP_CLIENT_TOKEN_HEADER] =
        toml_edit::value(user_token);
    fs::write(&path, doc.to_string()).unwrap();
    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    let restored = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    assert_eq!(
        restored["openai_base_url"].as_str(),
        Some(user_url.as_str())
    );
}

#[test]
fn codex_uninstall_restores_a_user_openai_base_url() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let original = "model_provider = \"openai\"\nopenai_base_url = \"https://example.test/v1\"\n";
    fs::write(&path, original).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();
    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();

    assert_eq!(fs::read_to_string(&path).unwrap(), original);
}

#[test]
fn codex_install_excludes_project_proof_from_tools_and_restores_legacy_policy() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex/config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let original = r#"[shell_environment_policy]
inherit = "all"
exclude = ["USER_SECRET"]
"#;
    fs::write(&path, original).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();
    let installed = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    let excludes = installed["shell_environment_policy"]["exclude"]
        .as_array()
        .unwrap();
    assert!(
        excludes
            .iter()
            .any(|value| value.as_str() == Some("USER_SECRET"))
    );
    assert!(
        excludes
            .iter()
            .any(|value| value.as_str() == Some("OPENAI_PROJECT"))
    );

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), original);
}

#[test]
fn codex_install_preserves_modern_tool_environment_filters() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex/config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let original = r#"[shell_environment_policy.filters]
"AWS_*" = "exclude"
OPENAI_PROJECT = "include"
"#;
    fs::write(&path, original).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();
    let installed = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    assert_eq!(
        installed["shell_environment_policy"]["filters"]["OPENAI_PROJECT"].as_str(),
        Some("exclude")
    );
    assert_eq!(
        installed["shell_environment_policy"]["filters"]["AWS_*"].as_str(),
        Some("exclude")
    );

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), original);
}

#[test]
fn codex_install_preserves_inline_tool_environment_policy() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex/config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let original = r#"shell_environment_policy = { inherit = "all", exclude = ["AWS_*"] }
"#;
    fs::write(&path, original).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();
    let installed = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    let policy = installed["shell_environment_policy"]
        .as_inline_table()
        .unwrap();
    assert_eq!(policy["inherit"].as_str(), Some("all"));
    let excludes = policy["exclude"].as_array().unwrap();
    assert!(excludes.iter().any(|value| value.as_str() == Some("AWS_*")));
    assert!(
        excludes
            .iter()
            .any(|value| value.as_str() == Some("OPENAI_PROJECT"))
    );

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), original);
}

#[test]
fn codex_install_preserves_inline_tool_environment_filters() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex/config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let original = r#"shell_environment_policy = { inherit = "all", filters = { "AWS_*" = "exclude", OPENAI_PROJECT = "include" } }
"#;
    fs::write(&path, original).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();
    let installed = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    let policy = installed["shell_environment_policy"]
        .as_inline_table()
        .unwrap();
    assert_eq!(policy["inherit"].as_str(), Some("all"));
    let filters = policy["filters"].as_inline_table().unwrap();
    assert_eq!(filters["AWS_*"].as_str(), Some("exclude"));
    assert_eq!(filters["OPENAI_PROJECT"].as_str(), Some("exclude"));

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    assert_eq!(fs::read_to_string(&path).unwrap(), original);
}

#[test]
fn codex_uninstall_restores_multi_agent_v2_setting() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let original = r#"model_provider = "openai"

[features.multi_agent_v2]
enabled = true
tool_namespace = "agents"
"#;
    fs::write(&path, original).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();
    let installed = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    assert_eq!(
        installed["features"]["multi_agent_v2"]["enabled"].as_bool(),
        Some(false)
    );
    assert_eq!(
        installed["features"]["multi_agent_v2"]["tool_namespace"].as_str(),
        Some("agents")
    );
    assert_eq!(
        installed["model_providers"]["nemo-relay-openai"]["base_url"].as_str(),
        Some("http://127.0.0.1:47632/v1")
    );

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();

    let restored = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    assert_eq!(restored["model_provider"].as_str(), Some("openai"));
    assert_eq!(
        restored["features"]["multi_agent_v2"]["enabled"].as_bool(),
        Some(true)
    );
    assert_eq!(
        restored["features"]["multi_agent_v2"]["tool_namespace"].as_str(),
        Some("agents")
    );
    assert!(restored.get("model_providers").is_none());
    assert!(!backup_path(&path).exists());
}

#[test]
fn codex_uninstall_removes_multi_agent_v2_absent_from_backup() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, "model_provider = \"openai\"\n").unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();
    assert!(backup_path(&path).exists());

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();

    let restored = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    assert_eq!(restored["model_provider"].as_str(), Some("openai"));
    assert!(restored.get("features").is_none());
    assert!(!backup_path(&path).exists());
}

#[test]
fn codex_client_token_supports_regular_header_tables() {
    let document = r#"
[model_providers.nemo-relay-openai]
name = "NeMo Relay"

[model_providers.nemo-relay-openai.http_headers]
X-NeMo-Relay-Client-Token = "regular-table-token"
"#
    .parse::<DocumentMut>()
    .unwrap();

    assert_eq!(
        codex_provider_client_token(&document),
        Some("regular-table-token")
    );
}

#[cfg(unix)]
#[test]
fn codex_install_tightens_the_secret_bearing_config_to_owner_only() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, "model_provider = \"openai\"\n").unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o644)).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();

    assert_eq!(
        fs::metadata(path).unwrap().permissions().mode() & 0o777,
        0o600
    );
}

#[cfg(unix)]
#[test]
fn codex_install_and_uninstall_preserve_symlinked_config_path() {
    use std::os::unix::fs::symlink;

    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    let linked_dir = dir.path().join("linked");
    fs::create_dir_all(&codex_dir).unwrap();
    fs::create_dir_all(&linked_dir).unwrap();

    let target = linked_dir.join("config-target.toml");
    fs::write(
        &target,
        "model_provider = \"openai\"\ncustom = \"target-marker\"\n",
    )
    .unwrap();
    let path = codex_dir.join("config.toml");
    symlink(&target, &path).unwrap();
    assert!(
        fs::symlink_metadata(&path)
            .unwrap()
            .file_type()
            .is_symlink()
    );

    install_codex_config(&path, DEFAULT_URL).unwrap();
    assert!(
        !fs::symlink_metadata(&path)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    let installed = fs::read_to_string(&path).unwrap();
    assert!(installed.contains("model_provider = \"openai\""));
    assert!(installed.contains("openai_base_url = \"http://127.0.0.1:47632/v1\""));
    assert!(installed.contains("custom = \"target-marker\""));
    assert!(installed.contains(BOOTSTRAP_CLIENT_TOKEN_HEADER));
    let installed = fs::read_to_string(&target).unwrap();
    assert_eq!(
        installed,
        "model_provider = \"openai\"\ncustom = \"target-marker\"\n"
    );
    let backup = fs::read_to_string(backup_path(&path)).unwrap();
    assert!(backup.contains("__nemo_relay_original_config_symlink_target"));
    assert!(!backup.contains(BOOTSTRAP_CLIENT_TOKEN_HEADER));

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    assert!(
        fs::symlink_metadata(&path)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(
        fs::read_to_string(&target).unwrap(),
        "model_provider = \"openai\"\ncustom = \"target-marker\"\n"
    );
}

#[cfg(unix)]
#[test]
fn codex_install_allows_non_utf8_symlink_target_paths() {
    use std::ffi::OsString;
    use std::os::unix::ffi::OsStringExt;
    use std::os::unix::fs::symlink;

    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    let linked_dir = dir.path().join("linked");
    fs::create_dir_all(&codex_dir).unwrap();
    fs::create_dir_all(&linked_dir).unwrap();

    let target_name = OsString::from_vec(vec![
        b'c', b'o', b'n', b'f', b'i', b'g', 0xff, b'.', b't', b'o', b'm', b'l',
    ]);
    let target = linked_dir.join(PathBuf::from(target_name));

    let path = codex_dir.join("config.toml");
    symlink(&target, &path).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();

    let installed = fs::read_to_string(&path).unwrap();
    assert!(!installed.contains("model_provider ="));
    assert!(installed.contains("openai_base_url = \"http://127.0.0.1:47632/v1\""));
    assert!(installed.contains(BOOTSTRAP_CLIENT_TOKEN_HEADER));

    let backup = fs::read_to_string(backup_path(&path)).unwrap();
    assert!(backup.contains("__nemo_relay_original_config_absent = true"));
    assert!(!backup.contains("__nemo_relay_original_config_symlink_target"));
}

#[cfg(unix)]
#[test]
fn codex_install_and_uninstall_restore_dangling_symlinked_config_path() {
    use std::os::unix::fs::symlink;

    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    let linked_dir = dir.path().join("linked");
    fs::create_dir_all(&codex_dir).unwrap();
    fs::create_dir_all(&linked_dir).unwrap();

    let target = linked_dir.join("config-target.toml");
    let path = codex_dir.join("config.toml");
    symlink(&target, &path).unwrap();
    assert!(
        fs::symlink_metadata(&path)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert!(!target.exists());

    install_codex_config(&path, DEFAULT_URL).unwrap();
    assert!(
        !fs::symlink_metadata(&path)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert!(
        fs::read_to_string(&path)
            .unwrap()
            .contains(BOOTSTRAP_CLIENT_TOKEN_HEADER)
    );
    assert!(!target.exists());
    let backup = fs::read_to_string(backup_path(&path)).unwrap();
    assert!(backup.contains("__nemo_relay_original_config_absent = true"));
    assert!(backup.contains("__nemo_relay_original_config_symlink_target"));

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    assert!(
        fs::symlink_metadata(&path)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert!(!target.exists());
}

#[cfg(unix)]
#[test]
fn codex_reinstall_restores_original_symlink_after_user_edits_materialized_config() {
    use std::os::unix::fs::symlink;

    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    let linked_dir = dir.path().join("linked");
    fs::create_dir_all(&codex_dir).unwrap();
    fs::create_dir_all(&linked_dir).unwrap();

    let target = linked_dir.join("config-target.toml");
    fs::write(
        &target,
        "model_provider = \"openai\"\ncustom = \"target-marker\"\n",
    )
    .unwrap();
    let path = codex_dir.join("config.toml");
    symlink(&target, &path).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();

    let mut edited = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    edited["custom"] = Item::Value(TomlValue::from("edited-marker"));
    fs::write(&path, edited.to_string()).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();
    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();

    assert!(
        fs::symlink_metadata(&path)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(fs::read_link(&path).unwrap(), target);
    assert_eq!(
        fs::read_to_string(&target).unwrap(),
        "model_provider = \"openai\"\ncustom = \"edited-marker\"\n"
    );
}

#[test]
fn codex_reinstall_refreshes_a_stale_backup_before_overwriting_user_changes() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, "model_provider = \"openai\"\n").unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();

    let user_owned = "model_provider = \"local\"\ncustom = \"preserve-me\"\n";
    fs::write(&path, user_owned).unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();
    assert_eq!(fs::read_to_string(backup_path(&path)).unwrap(), user_owned);

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();

    assert_eq!(fs::read_to_string(&path).unwrap(), user_owned);
    assert!(!backup_path(&path).exists());
}

#[test]
fn codex_reinstall_sanitizes_managed_fields_from_a_partial_edit_backup() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, "model_provider = \"openai\"\n").unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();

    let installed = fs::read_to_string(&path).unwrap();
    let partially_edited = installed.replacen(
        "model_provider = \"openai\"",
        "model_provider = \"local\"",
        1,
    );
    assert_ne!(installed, partially_edited);
    fs::write(&path, partially_edited).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();
    let backup = fs::read_to_string(backup_path(&path)).unwrap();
    assert!(backup.contains("model_provider = \"local\""));
    assert!(!backup.contains("nemo-relay-openai"));
    assert!(!backup.contains(BOOTSTRAP_CLIENT_TOKEN_HEADER));

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    let uninstalled = fs::read_to_string(&path).unwrap();
    assert!(uninstalled.contains("model_provider = \"local\""));
    assert!(!uninstalled.contains("nemo-relay-openai"));
    assert!(!uninstalled.contains(BOOTSTRAP_CLIENT_TOKEN_HEADER));
    assert!(!backup_path(&path).exists());
}

#[test]
fn codex_uninstall_migrates_a_contaminated_legacy_backup() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(
        &path,
        "model_provider = \"openai\"\ncustom = \"preserve-me\"\n",
    )
    .unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();

    // Older partial-reinstall logic could replace the original backup with the complete
    // generated config. Uninstall must recognize its authenticated proof and not restore it.
    let contaminated = fs::read(&path).unwrap();
    fs::write(backup_path(&path), contaminated).unwrap();

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    let uninstalled = fs::read_to_string(&path).unwrap();
    assert!(uninstalled.contains("custom = \"preserve-me\""));
    assert!(!uninstalled.contains("nemo-relay-openai"));
    assert!(!uninstalled.contains(BOOTSTRAP_CLIENT_TOKEN_HEADER));
    assert!(!uninstalled.contains("hooks = true"));
    assert!(!backup_path(&path).exists());
}

#[test]
fn codex_backup_migration_preserves_user_provider_extensions() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, "model_provider = \"openai\"\n").unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();

    let extended = fs::read_to_string(&path).unwrap().replace(
        "name = \"NeMo Relay\"",
        "name = \"NeMo Relay\"\nuser_option = \"keep\"",
    );
    fs::write(&path, &extended).unwrap();
    fs::write(backup_path(&path), &extended).unwrap();

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    let uninstalled = fs::read_to_string(&path).unwrap();
    assert!(uninstalled.contains("user_option = \"keep\""));
    assert!(!uninstalled.contains("model_provider = \"nemo-relay-openai\""));
    assert!(uninstalled.contains(&format!("base_url = \"{DEFAULT_URL}/v1\"")));
    assert!(!uninstalled.contains(BOOTSTRAP_CLIENT_TOKEN_HEADER));
    assert!(!uninstalled.contains("hooks = true"));
    assert!(!backup_path(&path).exists());
}

#[test]
fn codex_reinstall_round_trips_user_provider_fields_and_headers() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, "model_provider = \"openai\"\n").unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();

    let mut extended = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    let provider = extended["model_providers"]["nemo-relay-openai"]
        .as_table_mut()
        .unwrap();
    provider["user_option"] = Item::Value(TomlValue::from("keep"));
    provider["http_headers"]
        .as_inline_table_mut()
        .unwrap()
        .insert("x-user-header", TomlValue::from("keep-header"));
    fs::write(&path, extended.to_string()).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();
    let reinstalled = fs::read_to_string(&path).unwrap();
    assert!(reinstalled.contains("user_option = \"keep\""));
    assert!(reinstalled.contains("x-user-header = \"keep-header\""));
    assert!(reinstalled.contains(BOOTSTRAP_CLIENT_TOKEN_HEADER));
    let backup = fs::read_to_string(backup_path(&path)).unwrap();
    assert!(backup.contains("model_provider = \"openai\""));
    assert!(backup.contains("user_option = \"keep\""));
    assert!(backup.contains("x-user-header = \"keep-header\""));
    assert!(!backup.contains(BOOTSTRAP_CLIENT_TOKEN_HEADER));
    assert!(backup.contains(&format!("base_url = \"{DEFAULT_URL}/v1\"")));

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    let uninstalled = fs::read_to_string(&path).unwrap();
    assert!(uninstalled.contains("model_provider = \"openai\""));
    assert!(uninstalled.contains("user_option = \"keep\""));
    assert!(uninstalled.contains("x-user-header = \"keep-header\""));
    assert!(!uninstalled.contains(BOOTSTRAP_CLIENT_TOKEN_HEADER));
    assert!(uninstalled.contains(&format!("base_url = \"{DEFAULT_URL}/v1\"")));
    assert!(!uninstalled.contains("hooks = true"));
}

#[test]
fn codex_direct_uninstall_preserves_a_complete_extended_provider_inactively() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, "model_provider = \"openai\"\n").unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();
    let mut extended = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    let provider = extended["model_providers"]["nemo-relay-openai"]
        .as_table_mut()
        .unwrap();
    provider["user_option"] = Item::Value(TomlValue::from("keep"));
    provider["http_headers"]
        .as_inline_table_mut()
        .unwrap()
        .insert("x-user-header", TomlValue::from("keep-header"));
    fs::write(&path, extended.to_string()).unwrap();

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    let uninstalled = fs::read_to_string(&path).unwrap();
    assert!(uninstalled.contains("model_provider = \"openai\""));
    assert!(uninstalled.contains(&format!("base_url = \"{DEFAULT_URL}/v1\"")));
    assert!(uninstalled.contains("name = \"NeMo Relay\""));
    assert!(uninstalled.contains("user_option = \"keep\""));
    assert!(uninstalled.contains("x-user-header = \"keep-header\""));
    assert!(!uninstalled.contains(BOOTSTRAP_CLIENT_TOKEN_HEADER));
    assert!(!uninstalled.contains("hooks = true"));
}

#[test]
fn codex_uninstall_sanitizes_an_extended_contaminated_backup_without_the_key() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, "model_provider = \"openai\"\ncustom = \"keep\"\n").unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();
    let mut installed = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    let provider = installed["model_providers"]["nemo-relay-openai"]
        .as_table_mut()
        .unwrap();
    provider["user_option"] = Item::Value(TomlValue::from("keep"));
    provider["http_headers"]
        .as_inline_table_mut()
        .unwrap()
        .insert("x-user-header", TomlValue::from("keep-header"));
    fs::write(&path, installed.to_string()).unwrap();
    fs::write(backup_path(&path), fs::read(&path).unwrap()).unwrap();
    let key_path = crate::configuration::user_config_dir()
        .unwrap()
        .join("bootstrap/fingerprint-hmac.key");
    fs::remove_file(key_path).unwrap();

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    let uninstalled = fs::read_to_string(&path).unwrap();
    assert!(uninstalled.contains("custom = \"keep\""));
    assert!(!uninstalled.contains("model_provider = \"nemo-relay-openai\""));
    assert!(uninstalled.contains(&format!("base_url = \"{DEFAULT_URL}/v1\"")));
    assert!(uninstalled.contains("user_option = \"keep\""));
    assert!(uninstalled.contains("x-user-header = \"keep-header\""));
    assert!(!uninstalled.contains(BOOTSTRAP_CLIENT_TOKEN_HEADER));
    assert!(!uninstalled.contains("hooks = true"));
}

#[test]
fn codex_uninstall_sanitizes_an_extended_contaminated_backup_after_key_rotation() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, "model_provider = \"openai\"\ncustom = \"keep\"\n").unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();
    let mut installed = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    let provider = installed["model_providers"]["nemo-relay-openai"]
        .as_table_mut()
        .unwrap();
    provider["user_option"] = Item::Value(TomlValue::from("keep"));
    provider["http_headers"]
        .as_inline_table_mut()
        .unwrap()
        .insert("x-user-header", TomlValue::from("keep-header"));
    fs::write(&path, installed.to_string()).unwrap();
    fs::write(backup_path(&path), fs::read(&path).unwrap()).unwrap();
    let key_path = crate::configuration::user_config_dir()
        .unwrap()
        .join("bootstrap/fingerprint-hmac.key");
    fs::write(key_path, [0x5a; 32]).unwrap();

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    let uninstalled = fs::read_to_string(&path).unwrap();
    assert!(uninstalled.contains("custom = \"keep\""));
    assert!(!uninstalled.contains("model_provider = \"nemo-relay-openai\""));
    assert!(uninstalled.contains(&format!("base_url = \"{DEFAULT_URL}/v1\"")));
    assert!(uninstalled.contains("user_option = \"keep\""));
    assert!(uninstalled.contains("x-user-header = \"keep-header\""));
    assert!(!uninstalled.contains(BOOTSTRAP_CLIENT_TOKEN_HEADER));
    assert!(!uninstalled.contains("hooks = true"));
}

#[test]
fn codex_reinstall_repairs_a_rotated_client_proof_and_keeps_custom_headers() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, "model_provider = \"openai\"\n").unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();
    let mut installed = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    installed["model_providers"]["nemo-relay-openai"]["http_headers"]
        .as_inline_table_mut()
        .unwrap()
        .insert("x-user-header", TomlValue::from("keep-header"));
    fs::write(&path, installed.to_string()).unwrap();
    let key_path = crate::configuration::user_config_dir()
        .unwrap()
        .join("bootstrap/fingerprint-hmac.key");
    fs::write(key_path, [0x3c; 32]).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();
    let reinstalled = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    let token = codex_provider_client_token(&reinstalled).unwrap();
    assert!(
        BootstrapChallengeKey::load_existing()
            .unwrap()
            .unwrap()
            .verify_client_token(token)
    );
    assert_eq!(
        codex_provider_header(&reinstalled, "x-user-header").and_then(TomlValue::as_str),
        Some("keep-header")
    );
    let backup = fs::read_to_string(backup_path(&path)).unwrap();
    assert!(!backup.contains(BOOTSTRAP_CLIENT_TOKEN_HEADER));
    assert!(backup.contains("x-user-header = \"keep-header\""));
}

#[cfg(unix)]
#[test]
fn codex_install_rollback_restores_original_private_permissions() {
    use std::os::unix::fs::PermissionsExt;

    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    let path = codex_dir.join("config.toml");
    fs::create_dir_all(&codex_dir).unwrap();
    fs::write(&path, "model_provider = \"openai\"\n").unwrap();
    fs::set_permissions(&path, fs::Permissions::from_mode(0o600)).unwrap();

    let error = install_codex_with_trust(
        DEFAULT_URL,
        &expected_plugin_command(),
        |_home, _config, _command| Err("injected trust failure".into()),
    )
    .unwrap_err();

    assert!(error.contains("injected trust failure"), "{error}");
    assert_eq!(
        fs::read_to_string(&path).unwrap(),
        "model_provider = \"openai\"\n"
    );
    assert_eq!(
        fs::metadata(path).unwrap().permissions().mode() & 0o777,
        0o600
    );
}

#[cfg(windows)]
#[test]
fn codex_install_rollback_restores_the_original_windows_dacl() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    let path = codex_dir.join("config.toml");
    fs::create_dir_all(&codex_dir).unwrap();
    fs::write(&path, "model_provider = \"openai\"\n").unwrap();
    set_windows_dacl(&path, "D:P(A;;FA;;;SY)(A;;GRGW;;;WD)");
    let original_dacl = crate::filesystem::read_windows_dacl(&path).unwrap();

    let error = install_codex_with_trust(
        DEFAULT_URL,
        &expected_plugin_command(),
        |_home, _config, _command| Err("injected trust failure".into()),
    )
    .unwrap_err();

    assert!(error.contains("injected trust failure"), "{error}");
    assert_eq!(
        fs::read_to_string(&path).unwrap(),
        "model_provider = \"openai\"\n"
    );
    assert_eq!(
        crate::filesystem::read_windows_dacl(&path).unwrap(),
        original_dacl
    );
}

#[cfg(windows)]
fn set_windows_dacl(path: &Path, sddl: &str) {
    use std::os::windows::ffi::OsStrExt;
    use windows_sys::Win32::Foundation::LocalFree;
    use windows_sys::Win32::Security::Authorization::{
        ConvertStringSecurityDescriptorToSecurityDescriptorW, SDDL_REVISION_1,
    };
    use windows_sys::Win32::Security::{
        DACL_SECURITY_INFORMATION, PROTECTED_DACL_SECURITY_INFORMATION, PSECURITY_DESCRIPTOR,
        SetFileSecurityW,
    };

    let sddl = std::ffi::OsStr::new(sddl)
        .encode_wide()
        .chain(Some(0))
        .collect::<Vec<_>>();
    let mut descriptor: PSECURITY_DESCRIPTOR = std::ptr::null_mut();
    // SAFETY: The SDDL is NUL-terminated and the output pointer is valid.
    assert_ne!(
        unsafe {
            ConvertStringSecurityDescriptorToSecurityDescriptorW(
                sddl.as_ptr(),
                SDDL_REVISION_1,
                &mut descriptor,
                std::ptr::null_mut(),
            )
        },
        0,
        "{}",
        std::io::Error::last_os_error()
    );
    let path = path
        .as_os_str()
        .encode_wide()
        .chain(Some(0))
        .collect::<Vec<_>>();
    // SAFETY: The path and descriptor are valid for the duration of the call.
    let result = unsafe {
        SetFileSecurityW(
            path.as_ptr(),
            DACL_SECURITY_INFORMATION | PROTECTED_DACL_SECURITY_INFORMATION,
            descriptor,
        )
    };
    // SAFETY: The descriptor was allocated by ConvertStringSecurityDescriptor... above.
    unsafe { LocalFree(descriptor.cast()) };
    assert_ne!(result, 0, "{}", std::io::Error::last_os_error());
}

#[test]
fn codex_upgrade_adds_client_proof_without_replacing_original_backup() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, "model_provider = \"openai\"\n").unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();
    let original_backup = fs::read(backup_path(&path)).unwrap();

    let mut legacy = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    legacy["model_providers"]["nemo-relay-openai"]
        .as_table_mut()
        .unwrap()
        .remove("http_headers");
    fs::write(&path, legacy.to_string()).unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();

    assert_eq!(fs::read(backup_path(&path)).unwrap(), original_backup);
    assert!(codex_provider_installed(DEFAULT_URL));
}

#[test]
fn codex_install_backs_up_when_relay_provider_table_is_not_active() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(
        &path,
        r#"
model_provider = "openai"

[model_providers.nemo-relay-openai]
name = "NeMo Relay"
base_url = "http://127.0.0.1:47632"
wire_api = "responses"
requires_openai_auth = true
supports_websockets = false
"#,
    )
    .unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();

    assert!(
        fs::read_to_string(backup_path(&path))
            .unwrap()
            .contains("model_provider = \"openai\"")
    );
}

#[test]
fn codex_install_backs_up_when_hooks_flag_changes_even_with_managed_provider() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(
        &path,
        r#"
model_provider = "nemo-relay-openai"

[features]
hooks = false

[model_providers.nemo-relay-openai]
name = "NeMo Relay"
base_url = "http://127.0.0.1:47632"
wire_api = "responses"
requires_openai_auth = true
supports_websockets = false
"#,
    )
    .unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();

    let backup = fs::read_to_string(backup_path(&path)).unwrap();
    assert!(backup.contains("hooks = false"));
    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    let updated = fs::read_to_string(&path).unwrap();
    assert!(updated.contains("hooks = false"));
}

#[test]
fn codex_provider_installed_requires_active_managed_provider() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let xdg = dir.path().join("xdg");
    let _xdg = EnvVarGuard::set_path("XDG_CONFIG_HOME", &xdg);
    let codex_dir = dir.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    let path = codex_dir.join("config.toml");
    fs::write(
        &path,
        r#"
model_provider = "openai"

[model_providers.nemo-relay-openai]
name = "NeMo Relay"
base_url = "http://127.0.0.1:47632"
wire_api = "responses"
requires_openai_auth = true
supports_websockets = false
"#,
    )
    .unwrap();

    assert!(!codex_provider_installed(DEFAULT_URL));
    assert!(
        !xdg.join("nemo-relay/bootstrap/fingerprint-hmac.key")
            .exists(),
        "read-only provider diagnosis must not create bootstrap state"
    );
    install_codex_config(&path, DEFAULT_URL).unwrap();
    assert!(codex_provider_installed(DEFAULT_URL));
    let mut tampered = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    tampered["model_providers"]["nemo-relay-openai"]["http_headers"]
        .as_inline_table_mut()
        .unwrap()
        .insert(
            BOOTSTRAP_CLIENT_TOKEN_HEADER,
            TomlValue::from("hmac-sha256:wrong"),
        );
    fs::write(&path, tampered.to_string()).unwrap();
    assert!(!codex_provider_installed(DEFAULT_URL));
    install_codex_config(&path, DEFAULT_URL).unwrap();
    assert!(codex_provider_installed(DEFAULT_URL));
    assert!(!codex_provider_installed("http://127.0.0.1:47633"));
    fs::write(
        &path,
        r#"
model_provider = "nemo-relay-openai"

[features]
hooks = false

[model_providers.nemo-relay-openai]
name = "NeMo Relay"
base_url = "http://127.0.0.1:47632"
wire_api = "responses"
requires_openai_auth = true
supports_websockets = false
"#,
    )
    .unwrap();
    assert!(!codex_provider_installed(DEFAULT_URL));
}

#[test]
fn codex_hooks_installed_requires_generated_plugin_local_groups() {
    let dir = tempdir().unwrap();
    let plugin_root = dir.path().join("plugin");
    let path = plugin_root.join("hooks").join("hooks.json");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    write_plugin_generation_for_hooks(&path);
    fs::write(
        &path,
        serde_json::to_vec_pretty(&json!({
            "hooks": {
                "SessionStart": [
                    {
                        "hooks": [
                            {
                                "type": "command",
                                "command": "nemo-relay plugin-shim hook codex --gateway-url http://127.0.0.1:47632",
                                "timeout": 30
                            }
                        ]
                    }
                ]
            }
        }))
        .unwrap(),
    )
    .unwrap();

    assert!(!codex_hooks_installed(&path).unwrap());
    write_plugin_hooks(&plugin_root);
    assert!(codex_hooks_installed(&path).unwrap());
}

#[test]
fn codex_setup_can_validate_hooks_while_installer_holds_the_generation_lock() {
    // Holds the environment lock: this test compares a helper-computed relay path against the
    // one the source resolves, and both reads go through $PATH.
    let _env = env_read_guard();
    let dir = tempdir().unwrap();
    let plugin_root = dir.path().join("plugin");
    let hooks_path = plugin_root.join("hooks").join("hooks.json");
    let generation_path = plugin_root.join(crate::installation::generation::GENERATION_FILE_NAME);
    let generation_lock = dir.path().join("generation-transaction.lock");
    let token = crate::installation::generation::write_new_generation_with_token_at(
        &generation_path,
        &generation_lock,
    )
    .unwrap();
    // Matches source resolution order (crate::process::resolve_executable("nemo-relay"), falling
    // back to current_exe()) so this test stays correct on machines that happen to have a real
    // `nemo-relay` on $PATH, rather than assuming current_exe() is always what gets embedded.
    let relay =
        crate::process::resolve_executable("nemo-relay").unwrap_or_else(|| current_exe().unwrap());
    let relay = portable_executable_path(relay.canonicalize().unwrap_or(relay));
    let command = codex_plugin_hook_command(&relay, &generation_path, &token).unwrap();
    fs::create_dir_all(hooks_path.parent().unwrap()).unwrap();
    fs::write(
        &hooks_path,
        serde_json::to_vec_pretty(&crate::hooks::generated_policy_hooks(
            CodingAgent::Codex,
            &command,
        ))
        .unwrap(),
    )
    .unwrap();
    let _transaction =
        crate::installation::generation::GenerationRetirement::acquire(&generation_path)
            .unwrap()
            .unwrap();

    assert!(
        codex_hooks_installed_with_generation(&hooks_path, Some(&token)).unwrap(),
        "installer-owned validation must use its verified token instead of reacquiring its lock"
    );
}

#[cfg(not(windows))]
#[test]
fn codex_doctor_requires_app_server_reported_trust_but_allows_stopped_sidecar() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    install_codex_config(&codex_dir.join("config.toml"), DEFAULT_URL).unwrap();
    let plugin_root = dir.path().join("plugin");
    let hooks_path = write_plugin_hooks(&plugin_root);
    let trusted = required_codex_hook_metadata(&hooks_path, "trusted", true);
    let (_path, _hooks, _log) = fake_codex_app_server(dir.path(), &trusted);
    let _plugin_root = EnvVarGuard::set_path("PLUGIN_ROOT", &plugin_root);

    doctor_plugin(CodingAgent::Codex, DEFAULT_URL, &plugin_root).unwrap();
    let report = doctor_plugin_json(CodingAgent::Codex, DEFAULT_URL, &plugin_root).unwrap();
    assert_eq!(report["checks"]["codex_hooks_trusted"], json!(true));
    assert_eq!(
        report["codex_hook_trust"]["trusted"],
        json!(
            (0..11)
                .map(|index| format!("relay-hook-{index}"))
                .collect::<Vec<_>>()
        )
    );
}

#[test]
fn codex_provider_install_check_requires_enabled_hooks_feature() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    fs::write(
        codex_dir.join("config.toml"),
        r#"
model_provider = "nemo-relay-openai"

[features]
hooks = false

[model_providers.nemo-relay-openai]
name = "NeMo Relay"
base_url = "http://127.0.0.1:47632"
wire_api = "responses"
requires_openai_auth = true
supports_websockets = false
"#,
    )
    .unwrap();
    let plugin_root = dir.path().join("plugin");
    let hooks_path = write_plugin_hooks(&plugin_root);

    assert!(!codex_provider_installed(DEFAULT_URL));
    assert!(codex_hooks_installed(&hooks_path).unwrap());
}

#[test]
fn plugin_host_doctor_reports_missing_claude_provider_routing() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());

    let report = doctor_plugin_json(CodingAgent::ClaudeCode, DEFAULT_URL, dir.path()).unwrap();
    assert_eq!(report["ok"], json!(false));
    assert_eq!(report["checks"]["claude_provider_routing"], json!(false));
}

#[test]
fn codex_setup_uses_plugin_hooks_without_writing_user_hooks() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();

    let _ = install_codex_with_trust(
        DEFAULT_URL,
        &expected_plugin_command(),
        |_home, _config, command| {
            assert_eq!(command, &expected_plugin_command());
            Ok(())
        },
    )
    .unwrap();

    let hooks_path = codex_dir.join("hooks.json");
    assert!(!hooks_path.exists());
    assert!(codex_provider_installed(DEFAULT_URL));

    let mut client = empty_codex_hooks_client();
    let _ = uninstall_codex_with_client(DEFAULT_URL, Some(&mut client)).unwrap();
    assert!(!hooks_path.exists());
}

#[test]
fn codex_setup_and_uninstall_honor_custom_codex_home() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(&dir.path().join("home"));
    let codex_home = dir.path().join("custom-codex-home");
    let _codex_home = EnvVarGuard::set_path("CODEX_HOME", &codex_home);

    let _ = install_codex_with_trust(
        DEFAULT_URL,
        &expected_plugin_command(),
        |_cwd, config_path, _command| {
            assert_eq!(config_path, codex_home.join("config.toml"));
            Ok(())
        },
    )
    .unwrap();

    assert!(codex_provider_installed(DEFAULT_URL));
    assert!(codex_home.join("config.toml").exists());
    assert!(!dir.path().join("home/.codex/config.toml").exists());

    let mut client = empty_codex_hooks_client();
    let _ = uninstall_codex_with_client(DEFAULT_URL, Some(&mut client)).unwrap();
    assert!(!codex_provider_installed(DEFAULT_URL));
}

#[test]
fn relay_binary_prefers_sidecar_binary_override() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let sidecar_override = dir.path().join("sidecar").join("nemo-relay");
    fs::create_dir_all(sidecar_override.parent().unwrap()).unwrap();
    fs::write(&sidecar_override, b"sidecar override").unwrap();
    let _binary_override = EnvVarGuard::set_path("NEMO_RELAY_PLUGIN_BINARY", &sidecar_override);

    assert_eq!(relay_binary().unwrap(), sidecar_override);
}

#[test]
fn codex_uninstall_without_backup_removes_managed_hooks_flag() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(
        &path,
        r#"
model_provider = "nemo-relay-openai"

[features]
hooks = true

[features.multi_agent_v2]
enabled = false

[model_providers.nemo-relay-openai]
name = "NeMo Relay"
base_url = "http://127.0.0.1:47632"
wire_api = "responses"
requires_openai_auth = true
supports_websockets = false
"#,
    )
    .unwrap();

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    let updated = fs::read_to_string(&path).unwrap();

    assert!(!updated.contains("model_provider"));
    assert!(!updated.contains("nemo-relay-openai"));
    assert!(!updated.contains("hooks = true"));
    assert!(!updated.contains("multi_agent_v2"));
}

#[test]
fn codex_uninstall_clears_all_trust_for_the_exact_relay_plugin() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    let config_path = codex_dir.join("config.toml");
    let hooks_path = codex_dir.join("hooks.json");
    fs::write(&config_path, "model_provider = \"openai\"\n").unwrap();
    fs::write(&hooks_path, "{}\n").unwrap();
    install_codex_hooks(&hooks_path, DEFAULT_URL).unwrap();
    install_codex_config(&config_path, DEFAULT_URL).unwrap();
    let mut hooks = generated_codex_hook_metadata(&hooks_path, "trusted", true);
    let mut unrelated = codex_hook_metadata(
        &hooks_path,
        "session_start",
        "unrelated-hook",
        "trusted",
        true,
    );
    unrelated.command = Some("custom hook".into());
    hooks.push(unrelated);
    let mut cleared = hooks.clone();
    for hook in &mut cleared {
        hook.trust_status = "untrusted".into();
    }
    let mut client = FakeCodexHooksClient {
        hook_lists: VecDeque::from([Ok(hooks), Ok(cleared)]),
        ..FakeCodexHooksClient::default()
    };

    let _ = uninstall_codex_with_client(DEFAULT_URL, Some(&mut client)).unwrap();

    assert_eq!(
        client.cleared,
        vec![
            (0..11)
                .map(|index| format!("relay-hook-{index}"))
                .chain(["unrelated-hook".into()])
                .collect::<Vec<_>>()
        ]
    );
    assert!(
        !serde_json::from_str::<Value>(&fs::read_to_string(&hooks_path).unwrap())
            .unwrap()
            .to_string()
            .contains("plugin-shim hook codex")
    );
}

#[test]
fn codex_uninstall_clears_persisted_optional_hooks_after_downgrade() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    let config_path = codex_dir.join("config.toml");
    let hooks_path = codex_dir.join("hooks.json");
    let all_hooks = persisted_relay_hook_metadata(&hooks_path, "trusted");
    let all_keys = all_hooks
        .iter()
        .map(|hook| hook.key.clone())
        .collect::<Vec<_>>();
    let unrelated_key = "other-plugin@example:hooks/hooks.json:session_start:0:0";
    write_persisted_hook_trust(&config_path, &all_keys, unrelated_key);
    let visible = all_hooks
        .into_iter()
        .filter(|hook| {
            !matches!(
                hook.event_name.as_str(),
                "post_tool_use_failure" | "notification" | "session_end"
            )
        })
        .collect::<Vec<_>>();
    let mut cleared = visible.clone();
    for hook in &mut cleared {
        hook.trust_status = "untrusted".into();
    }
    let mut client = FakeCodexHooksClient {
        hook_lists: VecDeque::from([Ok(visible), Ok(cleared)]),
        clear_config_path: Some(config_path.clone()),
        ..FakeCodexHooksClient::default()
    };

    let _ = uninstall_codex_with_client(DEFAULT_URL, Some(&mut client)).unwrap();

    assert_eq!(
        client.cleared[0].iter().cloned().collect::<BTreeSet<_>>(),
        all_keys.into_iter().collect::<BTreeSet<_>>()
    );
    assert_eq!(
        configured_hook_trust_keys(&config_path).unwrap(),
        BTreeSet::from([unrelated_key.to_string()])
    );
}

#[test]
fn codex_uninstall_clears_persisted_relay_trust_when_discovery_is_empty() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    let config_path = codex_dir.join("config.toml");
    let hooks_path = codex_dir.join("hooks.json");
    let relay_keys = persisted_relay_hook_metadata(&hooks_path, "trusted")
        .into_iter()
        .map(|hook| hook.key)
        .collect::<Vec<_>>();
    let unrelated_key = "other-plugin@example:hooks/hooks.json:session_start:0:0";
    write_persisted_hook_trust(&config_path, &relay_keys, unrelated_key);
    let mut client = FakeCodexHooksClient {
        hook_lists: VecDeque::from([Ok(Vec::new())]),
        clear_config_path: Some(config_path.clone()),
        ..FakeCodexHooksClient::default()
    };

    let _ = uninstall_codex_with_client(DEFAULT_URL, Some(&mut client)).unwrap();

    assert_eq!(client.cleared.len(), 1);
    assert_eq!(
        client.cleared[0].iter().cloned().collect::<BTreeSet<_>>(),
        relay_keys.into_iter().collect::<BTreeSet<_>>()
    );
    assert_eq!(
        configured_hook_trust_keys(&config_path).unwrap(),
        BTreeSet::from([unrelated_key.to_string()])
    );
}

#[test]
fn codex_uninstall_restores_hook_tables_after_clearing_last_trust_entry() {
    for original in [
        "model = \"gpt-test\"\ncheck_for_update_on_startup = false\n",
        "model = \"gpt-test\"\n\n[hooks]\n",
        "model = \"gpt-test\"\n\n[hooks.state]\n",
        "model = \"gpt-test\"\n\n[hooks]\ncustom_setting = true\n",
        "model = \"gpt-test\"\n\n[hooks.state.\"other-plugin\"]\nenabled = true\n",
    ] {
        let dir = tempdir().unwrap();
        let _home = HomeScope::enter(dir.path());
        let config_path = dir.path().join(".codex/config.toml");
        fs::create_dir_all(config_path.parent().unwrap()).unwrap();
        fs::write(&config_path, original).unwrap();
        install_codex_config(&config_path, DEFAULT_URL).unwrap();
        let key = persisted_relay_hook_key("session_start", 0);
        let installed = fs::read_to_string(&config_path).unwrap();
        fs::write(
            &config_path,
            format!("{installed}\n[hooks.state.{key:?}]\ntrusted_hash = \"sha256:test\"\nenabled = true\n"),
        )
        .unwrap();
        let mut client = FakeCodexHooksClient {
            hook_lists: VecDeque::from([Ok(Vec::new())]),
            clear_config_path: Some(config_path.clone()),
            ..FakeCodexHooksClient::default()
        };

        let _ = uninstall_codex_with_client(DEFAULT_URL, Some(&mut client)).unwrap();

        assert_eq!(client.cleared, vec![vec![key]]);
        assert_eq!(fs::read_to_string(&config_path).unwrap(), original);
    }
}

#[test]
fn codex_uninstall_removes_empty_hook_tables_without_backup() {
    for remaining_hooks in ["", "custom_setting = true\n"] {
        let dir = tempdir().unwrap();
        let _home = HomeScope::enter(dir.path());
        let config_path = dir.path().join(".codex/config.toml");
        fs::create_dir_all(config_path.parent().unwrap()).unwrap();
        let key = persisted_relay_hook_key("session_start", 0);
        fs::write(
            &config_path,
            format!(
                "model = \"gpt-test\"\n\n[hooks]\n{remaining_hooks}\n[hooks.state.{key:?}]\ntrusted_hash = \"sha256:test\"\nenabled = true\n"
            ),
        )
        .unwrap();
        let mut client = FakeCodexHooksClient {
            hook_lists: VecDeque::from([Ok(Vec::new())]),
            clear_config_path: Some(config_path.clone()),
            ..FakeCodexHooksClient::default()
        };

        let _ = uninstall_codex_with_client(DEFAULT_URL, Some(&mut client)).unwrap();

        let updated = fs::read_to_string(&config_path).unwrap();
        let updated = updated.parse::<DocumentMut>().unwrap();
        assert!(
            updated
                .get("hooks")
                .and_then(|hooks| hooks.get("state"))
                .is_none()
        );
        if remaining_hooks.is_empty() {
            assert!(updated.get("hooks").is_none());
        } else {
            assert_eq!(updated["hooks"]["custom_setting"].as_bool(), Some(true));
        }
    }
}

#[test]
fn codex_uninstall_rolls_back_persisted_relay_trust_when_clear_is_not_applied() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    let config_path = codex_dir.join("config.toml");
    let hooks_path = codex_dir.join("hooks.json");
    let relay_keys = persisted_relay_hook_metadata(&hooks_path, "trusted")
        .into_iter()
        .map(|hook| hook.key)
        .collect::<Vec<_>>();
    let unrelated_key = "other-plugin@example:hooks/hooks.json:session_start:0:0";
    write_persisted_hook_trust(&config_path, &relay_keys, unrelated_key);
    let original_config = fs::read(&config_path).unwrap();
    let mut client = FakeCodexHooksClient {
        hook_lists: VecDeque::from([Ok(Vec::new())]),
        ..FakeCodexHooksClient::default()
    };

    let error = uninstall_codex_with_client(DEFAULT_URL, Some(&mut client)).unwrap_err();

    assert!(error.contains("did not clear trust"), "{error}");
    assert_eq!(fs::read(&config_path).unwrap(), original_config);
    assert_eq!(client.restored.len(), 1);
    assert_eq!(
        client.restored[0]
            .iter()
            .map(|(key, _)| key.clone())
            .collect::<BTreeSet<_>>(),
        relay_keys.into_iter().collect::<BTreeSet<_>>()
    );
    assert!(client.restored[0].iter().all(|(_, value)| value.is_some()));
}

#[test]
fn codex_uninstall_restores_files_even_when_trust_cleanup_fails() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    let config_path = codex_dir.join("config.toml");
    let hooks_path = codex_dir.join("hooks.json");
    fs::write(&config_path, "model_provider = \"openai\"\n").unwrap();
    fs::write(&hooks_path, "{}\n").unwrap();
    install_codex_hooks(&hooks_path, DEFAULT_URL).unwrap();
    install_codex_config(&config_path, DEFAULT_URL).unwrap();
    let original_config = fs::read(&config_path).unwrap();
    let original_config_backup = fs::read(backup_path(&config_path)).unwrap();
    let original_hooks = fs::read(&hooks_path).unwrap();
    let original_hooks_backup = fs::read(backup_path(&hooks_path)).unwrap();
    let original_metadata = required_codex_hook_metadata(&hooks_path, "trusted", true);
    let mut client = FakeCodexHooksClient {
        hook_lists: VecDeque::from([Ok(original_metadata.clone()), Ok(original_metadata)]),
        clear_error: Some("config is locked".into()),
        ..FakeCodexHooksClient::default()
    };

    let error = uninstall_codex_with_client(DEFAULT_URL, Some(&mut client)).unwrap_err();

    assert!(error.contains("config is locked"), "{error}");
    assert_eq!(fs::read(&config_path).unwrap(), original_config);
    assert_eq!(
        fs::read(backup_path(&config_path)).unwrap(),
        original_config_backup
    );
    assert_eq!(fs::read(&hooks_path).unwrap(), original_hooks);
    assert_eq!(
        fs::read(backup_path(&hooks_path)).unwrap(),
        original_hooks_backup
    );
    assert_eq!(client.restored.len(), 1);
}

#[test]
fn codex_uninstall_requires_trust_client_before_mutating_files() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    let config_path = codex_dir.join("config.toml");
    let hooks_path = codex_dir.join("hooks.json");
    fs::write(&config_path, "model_provider = \"openai\"\n").unwrap();
    fs::write(&hooks_path, "{\"custom\":true}\n").unwrap();
    let original_config = fs::read(&config_path).unwrap();
    let original_hooks = fs::read(&hooks_path).unwrap();

    let error = uninstall_codex_with_client(DEFAULT_URL, None).unwrap_err();

    assert!(error.contains("app-server is required"), "{error}");
    assert_eq!(fs::read(&config_path).unwrap(), original_config);
    assert_eq!(fs::read(&hooks_path).unwrap(), original_hooks);
}

#[test]
fn codex_uninstall_rolls_back_when_trust_cleanup_cannot_be_verified() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    let config_path = codex_dir.join("config.toml");
    let hooks_path = codex_dir.join("hooks.json");
    fs::write(&config_path, "model_provider = \"openai\"\n").unwrap();
    fs::write(&hooks_path, "{}\n").unwrap();
    install_codex_hooks(&hooks_path, DEFAULT_URL).unwrap();
    install_codex_config(&config_path, DEFAULT_URL).unwrap();
    let original_config = fs::read(&config_path).unwrap();
    let original_hooks = fs::read(&hooks_path).unwrap();
    let trusted = required_codex_hook_metadata(&hooks_path, "trusted", true);
    let mut client = FakeCodexHooksClient {
        hook_lists: VecDeque::from([Ok(trusted.clone()), Ok(trusted.clone()), Ok(trusted)]),
        ..FakeCodexHooksClient::default()
    };

    let error = uninstall_codex_with_client(DEFAULT_URL, Some(&mut client)).unwrap_err();

    assert!(error.contains("did not clear trust"), "{error}");
    assert_eq!(fs::read(&config_path).unwrap(), original_config);
    assert_eq!(fs::read(&hooks_path).unwrap(), original_hooks);
    assert_eq!(client.restored.len(), 1);
}

#[test]
fn codex_uninstall_with_backup_preserves_user_changed_model_provider() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(&path, "model_provider = \"openai\"\n").unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();
    fs::write(
        &path,
        r#"
model_provider = "local"

[features]
hooks = true

[model_providers.nemo-relay-openai]
name = "NeMo Relay"
base_url = "http://127.0.0.1:47632"
wire_api = "responses"
requires_openai_auth = true
supports_websockets = false
"#,
    )
    .unwrap();

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    let updated = fs::read_to_string(&path).unwrap();

    assert!(updated.contains("model_provider = \"local\""));
    assert!(!updated.contains("nemo-relay-openai"));
    assert!(!backup_path(&path).exists());
}

#[test]
fn codex_uninstall_with_backup_preserves_user_changed_provider_table() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(&path, "model_provider = \"openai\"\n").unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();
    fs::write(
        &path,
        r#"
model_provider = "nemo-relay-openai"

[features]
hooks = true

[model_providers.nemo-relay-openai]
name = "Custom Relay"
base_url = "http://127.0.0.1:47632"
wire_api = "responses"
requires_openai_auth = true
supports_websockets = false
"#,
    )
    .unwrap();

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    let updated = fs::read_to_string(&path).unwrap();

    assert!(updated.contains("model_provider = \"nemo-relay-openai\""));
    assert!(updated.contains("name = \"Custom Relay\""));
    assert!(updated.contains("nemo-relay-openai"));
    assert!(!backup_path(&path).exists());
}

#[test]
fn codex_uninstall_preserves_user_changed_provider_url() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(&path, "model_provider = \"openai\"\n").unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();
    fs::write(
        &path,
        r#"
model_provider = "nemo-relay-openai"

[features]
hooks = true

[model_providers.nemo-relay-openai]
name = "NeMo Relay"
base_url = "http://127.0.0.1:49999"
wire_api = "responses"
requires_openai_auth = true
supports_websockets = false
"#,
    )
    .unwrap();

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    let updated = fs::read_to_string(&path).unwrap();

    assert!(updated.contains("model_provider = \"nemo-relay-openai\""));
    assert!(updated.contains("base_url = \"http://127.0.0.1:49999\""));
    assert!(!backup_path(&path).exists());
}

#[test]
fn codex_uninstall_removes_proof_from_a_user_modified_provider() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex/config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, "model_provider = \"openai\"\n").unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();
    let installed = fs::read_to_string(&path).unwrap();
    assert!(installed.contains(BOOTSTRAP_CLIENT_TOKEN_HEADER));
    let modified = installed.replacen(
        "base_url = \"http://127.0.0.1:47632/v1\"",
        "base_url = \"http://127.0.0.1:49999/v1\"",
        1,
    );
    assert_ne!(installed, modified);
    fs::write(&path, modified).unwrap();

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    let updated = fs::read_to_string(&path).unwrap();

    assert!(updated.contains("base_url = \"http://127.0.0.1:49999/v1\""));
    assert!(!updated.contains(BOOTSTRAP_CLIENT_TOKEN_HEADER));
    assert!(!backup_path(&path).exists());
}

#[test]
fn codex_uninstall_without_backup_preserves_user_changed_provider_url() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(
        &path,
        r#"
model_provider = "nemo-relay-openai"

[features]
hooks = true

[model_providers.nemo-relay-openai]
name = "NeMo Relay"
base_url = "http://127.0.0.1:49999"
wire_api = "responses"
requires_openai_auth = true
supports_websockets = false
"#,
    )
    .unwrap();

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    let updated = fs::read_to_string(&path).unwrap();

    assert!(updated.contains("model_provider = \"nemo-relay-openai\""));
    assert!(updated.contains("base_url = \"http://127.0.0.1:49999\""));
}

#[test]
fn codex_uninstall_without_backup_preserves_user_hooks_when_provider_is_not_managed() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(
        &path,
        r#"
model_provider = "openai"

[features]
hooks = true
"#,
    )
    .unwrap();

    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    let updated = fs::read_to_string(&path).unwrap();

    assert!(updated.contains("hooks = true"));
}

#[test]
fn codex_uninstall_preserves_hooks_feature_when_user_hooks_remain() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    fs::write(
        codex_dir.join("config.toml"),
        r#"
model_provider = "openai"

[features]
hooks = false
"#,
    )
    .unwrap();

    let hooks_path = codex_dir.join("hooks.json");
    fs::write(
        &hooks_path,
        serde_json::to_vec_pretty(&json!({
            "hooks": {"SessionStart": [{
            "hooks": [
                {
                    "type": "command",
                    "command": "custom-hook",
                    "timeout": 30
                }
            ]
        }]}}))
        .unwrap(),
    )
    .unwrap();
    let _ = install_codex_with_trust(
        DEFAULT_URL,
        &expected_plugin_command(),
        |_home, _config, _command| Ok(()),
    )
    .unwrap();

    let mut client = empty_codex_hooks_client();
    let _ = uninstall_codex_with_client(DEFAULT_URL, Some(&mut client)).unwrap();

    let updated_config = fs::read_to_string(codex_dir.join("config.toml")).unwrap();
    assert!(updated_config.contains("hooks = true"));
    let updated_hooks: Value =
        serde_json::from_str(&fs::read_to_string(&hooks_path).unwrap()).unwrap();
    assert!(event_contains_command(
        &updated_hooks,
        "SessionStart",
        "custom-hook"
    ));
    assert!(
        !serde_json::to_string(&updated_hooks)
            .unwrap()
            .contains("plugin-shim hook codex")
    );
}

#[test]
fn codex_reinstall_uses_fresh_backup_after_prior_uninstall() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(&path, "model_provider = \"openai\"\n").unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();
    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    assert!(!backup_path(&path).exists());

    fs::write(&path, "model_provider = \"local\"\n").unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();
    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();

    assert_eq!(
        fs::read_to_string(&path).unwrap(),
        "model_provider = \"local\"\n"
    );
    assert!(!backup_path(&path).exists());
}

#[test]
fn claude_restore_without_backup_preserves_matching_user_relay_url() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let settings = dir.path().join(".claude").join("settings.json");
    fs::create_dir_all(settings.parent().unwrap()).unwrap();
    fs::write(
        &settings,
        serde_json::to_vec_pretty(&json!({
            "enabledPlugins": {},
            "extraKnownMarketplaces": {"nemo-relay-local": {}},
            "env": {
                "ANTHROPIC_BASE_URL": DEFAULT_URL,
                "OTHER": "kept"
            }
        }))
        .unwrap(),
    )
    .unwrap();

    restore_claude_provider(DEFAULT_URL).unwrap();

    let updated: Value = serde_json::from_str(&fs::read_to_string(&settings).unwrap()).unwrap();
    assert_eq!(
        json_env_string(&updated, "ANTHROPIC_BASE_URL"),
        Some(DEFAULT_URL)
    );
    assert_eq!(json_env_string(&updated, "OTHER"), Some("kept"));
    assert_eq!(updated["enabledPlugins"], json!({}));
    assert!(updated.get("extraKnownMarketplaces").is_none());
    assert!(!backup_path(&settings).exists());
}

#[test]
fn claude_enable_rolls_back_backup_when_settings_write_fails() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let settings = dir.path().join(".claude").join("settings.json");
    fs::create_dir_all(settings.parent().unwrap()).unwrap();
    fs::write(
        &settings,
        serde_json::to_vec_pretty(&json!({
            "env": {
                "ANTHROPIC_BASE_URL": "https://api.anthropic.com"
            }
        }))
        .unwrap(),
    )
    .unwrap();
    crate::filesystem::fail_next_atomic_write(&settings);

    let error = enable_claude_provider(DEFAULT_URL).unwrap_err();

    assert!(error.contains("failed to write"));
    assert!(!backup_path(&settings).exists());
}

#[test]
fn claude_enable_does_not_back_up_when_env_shape_is_invalid() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let settings = dir.path().join(".claude").join("settings.json");
    fs::create_dir_all(settings.parent().unwrap()).unwrap();
    fs::write(
        &settings,
        serde_json::to_vec_pretty(&json!({
            "env": "invalid"
        }))
        .unwrap(),
    )
    .unwrap();

    let error = enable_claude_provider(DEFAULT_URL).unwrap_err();

    assert!(error.contains("non-object env field"));
    assert!(!backup_path(&settings).exists());
    let unchanged: Value = serde_json::from_str(&fs::read_to_string(&settings).unwrap()).unwrap();
    assert_eq!(unchanged["env"], json!("invalid"));
}

#[test]
fn claude_restore_with_backup_preserves_user_settings_added_after_install() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let settings = dir.path().join(".claude").join("settings.json");
    fs::create_dir_all(settings.parent().unwrap()).unwrap();
    fs::write(
        &settings,
        serde_json::to_vec_pretty(&json!({
            "env": {
                "ANTHROPIC_BASE_URL": "https://api.anthropic.com",
                "ORIGINAL": "kept"
            }
        }))
        .unwrap(),
    )
    .unwrap();
    enable_claude_provider(DEFAULT_URL).unwrap();
    fs::write(
        &settings,
        serde_json::to_vec_pretty(&json!({
            "env": {
                "ANTHROPIC_BASE_URL": DEFAULT_URL,
                "ORIGINAL": "updated",
                "ADDED": "kept"
            },
            "theme": "dark"
        }))
        .unwrap(),
    )
    .unwrap();

    restore_claude_provider(DEFAULT_URL).unwrap();

    let updated: Value = serde_json::from_str(&fs::read_to_string(&settings).unwrap()).unwrap();
    assert_eq!(
        json_env_string(&updated, "ANTHROPIC_BASE_URL"),
        Some("https://api.anthropic.com")
    );
    assert_eq!(json_env_string(&updated, "ORIGINAL"), Some("updated"));
    assert_eq!(json_env_string(&updated, "ADDED"), Some("kept"));
    assert_eq!(updated["theme"], json!("dark"));
    assert!(!backup_path(&settings).exists());
}

#[test]
fn claude_restore_with_backup_preserves_user_changed_provider_url() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let settings = dir.path().join(".claude").join("settings.json");
    fs::create_dir_all(settings.parent().unwrap()).unwrap();
    fs::write(
        &settings,
        serde_json::to_vec_pretty(&json!({
            "env": {
                "ANTHROPIC_BASE_URL": "https://api.anthropic.com"
            }
        }))
        .unwrap(),
    )
    .unwrap();
    enable_claude_provider(DEFAULT_URL).unwrap();
    fs::write(
        &settings,
        serde_json::to_vec_pretty(&json!({
            "env": {
                "ANTHROPIC_BASE_URL": "http://127.0.0.1:49999"
            }
        }))
        .unwrap(),
    )
    .unwrap();

    restore_claude_provider(DEFAULT_URL).unwrap();

    let updated: Value = serde_json::from_str(&fs::read_to_string(&settings).unwrap()).unwrap();
    assert_eq!(
        json_env_string(&updated, "ANTHROPIC_BASE_URL"),
        Some("http://127.0.0.1:49999")
    );
    assert!(backup_path(&settings).exists());
}

#[test]
fn claude_reinstall_refreshes_backup_after_user_owned_restore() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let settings = dir.path().join(".claude").join("settings.json");
    fs::create_dir_all(settings.parent().unwrap()).unwrap();
    fs::write(
        &settings,
        serde_json::to_vec_pretty(&json!({
            "env": {
                "ANTHROPIC_BASE_URL": "https://api.anthropic.com"
            }
        }))
        .unwrap(),
    )
    .unwrap();

    enable_claude_provider(DEFAULT_URL).unwrap();
    fs::write(
        &settings,
        serde_json::to_vec_pretty(&json!({
            "env": {
                "ANTHROPIC_BASE_URL": "https://custom.example"
            }
        }))
        .unwrap(),
    )
    .unwrap();
    restore_claude_provider(DEFAULT_URL).unwrap();
    assert!(backup_path(&settings).exists());

    enable_claude_provider(DEFAULT_URL).unwrap();
    let refreshed_backup: Value =
        serde_json::from_str(&fs::read_to_string(backup_path(&settings)).unwrap()).unwrap();
    assert_eq!(
        json_env_string(&refreshed_backup, "ANTHROPIC_BASE_URL"),
        Some("https://custom.example")
    );

    restore_claude_provider(DEFAULT_URL).unwrap();

    let updated: Value = serde_json::from_str(&fs::read_to_string(&settings).unwrap()).unwrap();
    assert_eq!(
        json_env_string(&updated, "ANTHROPIC_BASE_URL"),
        Some("https://custom.example")
    );
    assert!(!backup_path(&settings).exists());
}

#[test]
fn claude_reinstall_uses_fresh_backup_after_prior_restore() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let settings = dir.path().join(".claude").join("settings.json");
    fs::create_dir_all(settings.parent().unwrap()).unwrap();
    fs::write(
        &settings,
        serde_json::to_vec_pretty(&json!({
            "env": {
                "ANTHROPIC_BASE_URL": "https://api.anthropic.com"
            }
        }))
        .unwrap(),
    )
    .unwrap();

    enable_claude_provider(DEFAULT_URL).unwrap();
    restore_claude_provider(DEFAULT_URL).unwrap();
    assert!(!backup_path(&settings).exists());

    fs::write(
        &settings,
        serde_json::to_vec_pretty(&json!({
            "env": {
                "ANTHROPIC_BASE_URL": "https://custom.example"
            }
        }))
        .unwrap(),
    )
    .unwrap();

    enable_claude_provider(DEFAULT_URL).unwrap();
    restore_claude_provider(DEFAULT_URL).unwrap();

    let updated: Value = serde_json::from_str(&fs::read_to_string(&settings).unwrap()).unwrap();
    assert_eq!(
        json_env_string(&updated, "ANTHROPIC_BASE_URL"),
        Some("https://custom.example")
    );
    assert!(!backup_path(&settings).exists());
}

#[test]
fn claude_gateway_url_change_preserves_the_pre_relay_backup() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let settings = dir.path().join(".claude").join("settings.json");
    fs::create_dir_all(settings.parent().unwrap()).unwrap();
    fs::write(
        &settings,
        serde_json::to_vec_pretty(&json!({
            "env": { "ANTHROPIC_BASE_URL": "https://api.anthropic.com" }
        }))
        .unwrap(),
    )
    .unwrap();

    enable_claude_provider(DEFAULT_URL).unwrap();
    let replacement_gateway = "http://127.0.0.1:49999";
    enable_claude_provider(replacement_gateway).unwrap();
    restore_claude_provider(replacement_gateway).unwrap();

    let restored: Value = serde_json::from_slice(&fs::read(&settings).unwrap()).unwrap();
    assert_eq!(
        json_env_string(&restored, "ANTHROPIC_BASE_URL"),
        Some("https://api.anthropic.com")
    );
    assert!(!backup_path(&settings).exists());
}

#[test]
fn windows_shell_argument_quoting_and_hook_encoding_preserve_paths() {
    let relay = std::path::PathBuf::from(r"C:\Program Files\NeMo 100%\bin\nemo-relay.exe");
    let generation = std::path::PathBuf::from(
        r"C:\Program Files\NeMo 100%\plugin ' ‘smart’ ‚; exit 99; ‛\.nemo-relay-generation",
    );
    assert_eq!(
        shell_quote_arg_for_platform(relay.to_str().unwrap(), true),
        r#""C:\Program Files\NeMo 100^%\bin\nemo-relay.exe""#
    );
    assert_eq!(
        crate::hook_assertions::decode_windows_hook_command(
            codex_plugin_hook_command_for_platform(&relay, &generation, "test-generation", true,)
                .for_event("PreToolUse")
        )
        .unwrap(),
        vec![
            relay.display().to_string(),
            "hook-forward".into(),
            "codex".into(),
            "--hook-config".into(),
            generation
                .with_file_name(".nemo-relay-hook-config.json")
                .display()
                .to_string(),
            "--fail-closed".into(),
        ]
    );
    assert_eq!(
        shell_quote_arg_for_platform("foo&bar", true),
        r#""foo&bar""#
    );
    assert_eq!(
        shell_quote_arg_for_platform("foo^bar", true),
        r#""foo^^bar""#
    );
    assert_eq!(shell_quote_arg_for_platform("", true), r#""""#);
}

#[cfg(windows)]
#[test]
fn generated_windows_hook_command_executes_exact_arguments() {
    let temp = tempfile::tempdir().unwrap();
    let bin = temp.path().join("Relay & %USERPROFILE% !^ Tools");
    std::fs::create_dir(&bin).unwrap();
    let relay = bin.join("nemo-relay.exe");
    compile_windows_hook_test_relay(&relay);
    let marker = temp.path().join("hook-ran.txt");
    let input_marker = temp.path().join("hook-input.txt");
    let generation = temp
        .path()
        .join("Generation & %USERPROFILE% !^ ' ‘smart’ ‚; exit 99; ‛ 中文")
        .join(".nemo-relay-generation");
    let command = codex_plugin_hook_command(&relay, &generation, "test-generation")
        .unwrap()
        .for_event("PreToolUse")
        .to_owned();
    for shell in windows_codex_hook_shells() {
        let mut child = windows_codex_hook_runner(&command, shell)
            .stdin(std::process::Stdio::piped())
            .stdout(std::process::Stdio::piped())
            .stderr(std::process::Stdio::piped())
            .env("NEMO_RELAY_HOOK_MARKER", &marker)
            .env("NEMO_RELAY_HOOK_INPUT_MARKER", &input_marker)
            .env(
                "NEMO_RELAY_HOOK_CONFIG",
                generation.with_file_name(".nemo-relay-hook-config.json"),
            )
            .env("NEMO_RELAY_HOOK_EMIT_OUTPUT", "1")
            .spawn()
            .unwrap();
        use std::io::Write;
        child.stdin.take().unwrap().write_all(b"ping\n").unwrap();
        let output = child.wait_with_output().unwrap();

        assert!(
            output.status.success(),
            "command: {command}\nstatus: {:?}\nstdout: {}\nstderr: {}",
            output.status,
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr),
        );
        assert_eq!(std::fs::read_to_string(&marker).unwrap().trim(), "ok");
        assert_eq!(std::fs::read(&input_marker).unwrap(), b"ping\n");
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            "hook-stdout"
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stderr).trim(),
            "hook-stderr"
        );
    }
}

#[cfg(windows)]
#[test]
fn generated_windows_hook_command_propagates_the_relay_exit_code() {
    let temp = tempfile::tempdir().unwrap();
    let relay = temp.path().join("relay failure.exe");
    compile_windows_hook_test_relay(&relay);
    let generation = temp.path().join("generation");
    let command = codex_plugin_hook_command(&relay, &generation, "test-generation")
        .unwrap()
        .for_event("PreToolUse")
        .to_owned();

    for shell in windows_codex_hook_shells() {
        for code in [2, 23] {
            let status = windows_codex_hook_runner(&command, shell)
                .env(
                    "NEMO_RELAY_HOOK_CONFIG",
                    generation.with_file_name(".nemo-relay-hook-config.json"),
                )
                .env("NEMO_RELAY_HOOK_EXIT_CODE", code.to_string())
                .status()
                .unwrap();

            assert_eq!(status.code(), Some(code), "{shell}: {command}");
        }
    }
}

#[cfg(windows)]
#[test]
fn generated_windows_hook_command_fails_when_relay_is_missing() {
    let temp = tempfile::tempdir().unwrap();
    let relay = temp.path().join("missing relay.exe");
    let generation = temp.path().join("generation");
    let command = codex_plugin_hook_command(&relay, &generation, "test-generation")
        .unwrap()
        .for_event("PreToolUse")
        .to_owned();
    for shell in windows_codex_hook_shells() {
        let output = windows_codex_hook_runner(&command, shell).output().unwrap();
        assert_eq!(output.status.code(), Some(1), "{shell}: {command}");
        assert!(
            !output.stderr.is_empty(),
            "missing executable must report an error"
        );
    }
}

#[cfg(windows)]
/// Always exercise Windows PowerShell; include PowerShell 7 when installed.
fn windows_codex_hook_shells() -> Vec<&'static str> {
    let mut shells = vec!["powershell.exe"];
    match windows_codex_hook_runner("exit 0", "pwsh.exe").status() {
        Ok(status) => {
            assert!(status.success(), "PowerShell 7 failed to start: {status}");
            shells.push("pwsh.exe");
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => panic!("failed to probe PowerShell 7: {error}"),
    }
    shells
}

#[cfg(windows)]
fn windows_codex_hook_runner(command: &str, shell: &str) -> std::process::Command {
    let mut runner = std::process::Command::new(shell);
    runner
        .args(["-NoProfile", "-NonInteractive", "-Command"])
        .arg(command);
    runner
}

#[cfg(windows)]
fn compile_windows_hook_test_relay(output: &Path) {
    let source = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/windows_hook_relay.rs");
    let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| OsString::from("rustc"));
    let compiled = std::process::Command::new(rustc)
        .arg(source)
        .args(["--edition", "2024", "-o"])
        .arg(output)
        .output()
        .unwrap();
    assert!(
        compiled.status.success(),
        "failed to compile native hook fixture: {}",
        String::from_utf8_lossy(&compiled.stderr)
    );
}

#[test]
fn posix_shell_argument_quoting_and_hook_encoding_preserve_paths() {
    let relay = std::path::PathBuf::from("/tmp/NeMo $Relay`test'/bin/nemo-relay");
    let generation =
        std::path::PathBuf::from("/tmp/NeMo $Relay`test'/plugin/.nemo-relay-generation");
    assert_eq!(
        shell_quote_arg_for_platform(relay.to_str().unwrap(), false),
        "'/tmp/NeMo $Relay`test'\\''/bin/nemo-relay'"
    );
    let hook_config = generation.with_file_name(".nemo-relay-hook-config.json");
    let expected = format!(
        "{} hook-forward codex --hook-config {} --fail-open",
        shell_quote_arg_for_platform(relay.to_str().unwrap(), false),
        shell_quote_arg_for_platform(hook_config.to_str().unwrap(), false),
    );
    assert_eq!(
        codex_plugin_hook_command_for_platform(&relay, &generation, "test-generation", false)
            .for_event("SessionStart"),
        expected
    );
    assert_eq!(shell_quote_arg_for_platform("", false), "''");
    assert_eq!(
        shell_quote_arg_for_platform(r"/tmp/path\with-backslash", false),
        r#"'/tmp/path\with-backslash'"#
    );
}

#[test]
fn healthz_rejects_foreign_success_response() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let handle = thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = read_http_request(&mut stream);
            stream
                .write_all(
                    b"HTTP/1.1 200 OK\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}",
                )
                .unwrap();
        }
    });

    let error = GatewaySpec::new(address)
        .acquire()
        .expect_err("foreign listener unexpectedly acquired");
    assert!(
        error.contains("not a compatible NeMo Relay gateway"),
        "{error}"
    );
    handle.join().unwrap();
}

#[test]
fn codex_uninstall_removes_only_exact_generated_hook_groups() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("hooks.json");
    let command = codex_hook_command("http://127.0.0.1:47633");
    let generated = generated_hooks(CodingAgent::Codex, &command);
    let user_command = "custom-user-codex-hook";
    let config = json!({
        "hooks": {
            "SessionStart": [
                generated["hooks"]["SessionStart"][0].clone(),
                {
                    "hooks": [
                        {
                            "type": "command",
                            "command": user_command,
                            "timeout": 30
                        }
                    ]
                }
            ]
        }
    });
    fs::write(&path, serde_json::to_vec_pretty(&config).unwrap()).unwrap();

    uninstall_codex_hooks(&path, "http://127.0.0.1:47633").unwrap();
    let updated: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();

    assert!(event_contains_command(
        &updated,
        "SessionStart",
        user_command
    ));
    assert!(!generated_event_contains_group(
        &updated,
        "SessionStart",
        &generated["hooks"]["SessionStart"][0]
    ));
}

#[test]
fn codex_install_hooks_removes_prior_non_default_generated_url() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("hooks.json");
    let old_command = codex_hook_command("http://127.0.0.1:47633");
    let new_command = codex_hook_command("http://127.0.0.1:47634");

    install_codex_hooks(&path, "http://127.0.0.1:47633").unwrap();
    install_codex_hooks(&path, "http://127.0.0.1:47634").unwrap();
    let updated: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();

    assert!(!event_contains_command(
        &updated,
        "SessionStart",
        &old_command
    ));
    assert!(event_contains_command(
        &updated,
        "SessionStart",
        &new_command
    ));
}

#[test]
fn codex_uninstall_hooks_removes_all_generated_url_variants_for_launcher() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("hooks.json");
    let old_command = codex_hook_command("http://127.0.0.1:47633");
    let new_command = codex_hook_command("http://127.0.0.1:47634");
    let mut old_generated = generated_hooks(CodingAgent::Codex, &old_command);
    let new_generated = generated_hooks(CodingAgent::Codex, &new_command);
    old_generated["hooks"]["SessionStart"]
        .as_array_mut()
        .unwrap()
        .push(new_generated["hooks"]["SessionStart"][0].clone());
    fs::write(&path, serde_json::to_vec_pretty(&old_generated).unwrap()).unwrap();

    uninstall_codex_hooks(&path, "http://127.0.0.1:47634").unwrap();
    let updated: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();

    assert!(!event_contains_command(
        &updated,
        "SessionStart",
        &old_command
    ));
    assert!(!event_contains_command(
        &updated,
        "SessionStart",
        &new_command
    ));
}

#[test]
fn codex_install_hooks_persist_custom_gateway_url() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("hooks.json");

    install_codex_hooks(&path, "http://127.0.0.1:47633").unwrap();
    let updated: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();
    let command = updated["hooks"]["SessionStart"][0]["hooks"][0]["command"]
        .as_str()
        .unwrap();

    assert!(crate::hook_assertions::command_has_arguments(
        command,
        &[
            "hook-forward",
            "codex",
            "--gateway-url",
            "http://127.0.0.1:47633",
        ]
    ));
}

#[cfg(unix)]
#[test]
fn codex_install_and_uninstall_preserve_symlinked_hooks_path() {
    use std::os::unix::fs::symlink;

    let dir = tempdir().unwrap();
    let codex_dir = dir.path().join(".codex");
    let linked_dir = dir.path().join("linked");
    fs::create_dir_all(&codex_dir).unwrap();
    fs::create_dir_all(&linked_dir).unwrap();

    let target = linked_dir.join("hooks-target.json");
    fs::write(
        &target,
        "{\n  \"hooks\": {\n    \"SessionStart\": [\n      {\n        \"matcher\": \"user-hook\",\n        \"hooks\": [\n          {\n            \"type\": \"command\",\n            \"command\": \"user-hook-command\"\n          }\n        ]\n      }\n    ]\n  }\n}\n",
    )
    .unwrap();
    let path = codex_dir.join("hooks.json");
    symlink(&target, &path).unwrap();
    assert!(
        fs::symlink_metadata(&path)
            .unwrap()
            .file_type()
            .is_symlink()
    );

    install_codex_hooks(&path, DEFAULT_URL).unwrap();
    assert!(
        fs::symlink_metadata(&path)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    let installed = fs::read_to_string(&target).unwrap();
    assert!(installed.contains("user-hook-command"));
    assert!(installed.contains("hook-forward codex"));

    uninstall_codex_hooks(&path, DEFAULT_URL).unwrap();
    assert!(
        fs::symlink_metadata(&path)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    let restored = fs::read_to_string(&target).unwrap();
    assert!(restored.contains("user-hook-command"));
    assert!(!restored.contains("hook-forward codex"));
}

#[cfg(unix)]
#[test]
fn codex_install_migration_preserves_symlinked_legacy_hooks_path() {
    use std::os::unix::fs::symlink;

    let dir = tempdir().unwrap();
    let codex_dir = dir.path().join(".codex");
    let linked_dir = dir.path().join("linked");
    fs::create_dir_all(&codex_dir).unwrap();
    fs::create_dir_all(&linked_dir).unwrap();

    let path = codex_dir.join("hooks.json");
    let target = linked_dir.join("hooks-target.json");
    let relay = current_exe().unwrap();
    let legacy_command = legacy_codex_hook_command(&relay);
    fs::write(
        &target,
        serde_json::to_vec_pretty(&json!({
            "hooks": {
                "SessionStart": [{
                    "hooks": [
                        {"type": "command", "command": legacy_command, "timeout": 30},
                        {"type": "command", "command": "custom-user-hook", "timeout": 30}
                    ]
                }]
            }
        }))
        .unwrap(),
    )
    .unwrap();
    symlink(&target, &path).unwrap();

    remove_legacy_codex_hooks(&path).unwrap();

    assert!(
        fs::symlink_metadata(&path)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(fs::read_link(&path).unwrap(), target);
    let updated: Value = serde_json::from_str(&fs::read_to_string(&target).unwrap()).unwrap();
    assert!(!event_contains_command(
        &updated,
        "SessionStart",
        &legacy_command
    ));
    assert!(event_contains_command(
        &updated,
        "SessionStart",
        "custom-user-hook"
    ));
}

#[test]
fn codex_install_migration_removes_legacy_relay_groups_and_preserves_unrelated_hooks() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("hooks.json");
    let relay = current_exe().unwrap();
    let legacy_command = legacy_codex_hook_command(&relay);
    let mut legacy = generated_hooks(CodingAgent::Codex, &legacy_command);
    legacy["hooks"]["SessionStart"]
        .as_array_mut()
        .unwrap()
        .push(json!({
            "hooks": [{
                "type": "command",
                "command": "custom-user-hook",
                "timeout": 30
            }]
        }));
    let original = serde_json::to_vec_pretty(&legacy).unwrap();
    fs::write(&path, &original).unwrap();

    remove_legacy_codex_hooks(&path).unwrap();
    let updated: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();

    assert!(!event_contains_command(
        &updated,
        "SessionStart",
        &legacy_command
    ));
    assert!(event_contains_command(
        &updated,
        "SessionStart",
        "custom-user-hook"
    ));
    assert_eq!(fs::read(backup_path(&path)).unwrap(), original);
}

#[test]
fn codex_migration_removes_modified_relay_handler_from_mixed_user_group() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("hooks.json");
    let legacy_command =
        "'/old install/nemo-relay' plugin-shim hook codex --gateway-url http://127.0.0.1:47632";
    write_json(
        &path,
        &json!({
            "hooks": {
                "SessionStart": [{
                    "hooks": [
                        {"type": "command", "command": legacy_command, "timeout": 60},
                        {"type": "command", "command": "custom-user-hook", "timeout": 45}
                    ]
                }]
            }
        }),
    )
    .unwrap();

    remove_legacy_codex_hooks(&path).unwrap();
    let updated = read_json_object(&path).unwrap();

    assert!(!event_contains_command(
        &updated,
        "SessionStart",
        legacy_command
    ));
    assert!(event_contains_command(
        &updated,
        "SessionStart",
        "custom-user-hook"
    ));
}

#[test]
fn codex_install_does_not_write_provider_config_when_hooks_are_invalid() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    fs::write(
        codex_dir.join("config.toml"),
        "model_provider = \"openai\"\n",
    )
    .unwrap();
    let plugin_hooks = dir.path().join("plugin").join("hooks").join("hooks.json");
    fs::create_dir_all(plugin_hooks.parent().unwrap()).unwrap();
    write_plugin_generation_for_hooks(&plugin_hooks);
    fs::write(&plugin_hooks, "{ invalid json").unwrap();

    let error = install_codex(DEFAULT_URL, &plugin_hooks).unwrap_err();
    assert!(error.contains("invalid JSON"));

    assert_eq!(
        fs::read_to_string(codex_dir.join("config.toml")).unwrap(),
        "model_provider = \"openai\"\n"
    );
    assert!(!backup_path(&codex_dir.join("config.toml")).exists());
}

#[test]
fn codex_install_does_not_write_hooks_when_config_is_invalid() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    fs::write(codex_dir.join("config.toml"), "model_provider = [").unwrap();
    let hooks_path = codex_dir.join("hooks.json");
    let original_hooks = serde_json::to_vec_pretty(&json!({
        "hooks": {
            "SessionStart": [
                {
                    "hooks": [
                        {
                            "type": "command",
                            "command": "custom-hook",
                            "timeout": 30
                        }
                    ]
                }
            ]
        }
    }))
    .unwrap();
    fs::write(&hooks_path, &original_hooks).unwrap();

    let error = install_codex_with_trust(
        DEFAULT_URL,
        &expected_plugin_command(),
        |_home, _config, _command| Err("expected exactly one Relay handler".into()),
    )
    .unwrap_err();
    assert!(error.contains("invalid TOML"));

    assert_eq!(fs::read(&hooks_path).unwrap(), original_hooks);
    assert!(!backup_path(&hooks_path).exists());
}

#[test]
fn codex_install_does_not_write_hooks_when_config_is_not_readable() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    fs::create_dir(codex_dir.join("config.toml")).unwrap();
    let hooks_path = codex_dir.join("hooks.json");
    let original_hooks = serde_json::to_vec_pretty(&json!({
        "hooks": {
            "SessionStart": [
                {
                    "hooks": [
                        {
                            "type": "command",
                            "command": "custom-hook",
                            "timeout": 30
                        }
                    ]
                }
            ]
        }
    }))
    .unwrap();
    fs::write(&hooks_path, &original_hooks).unwrap();

    let error = install_codex_with_trust(
        DEFAULT_URL,
        &expected_plugin_command(),
        |_home, _config, _command| Err("expected exactly one Relay handler".into()),
    )
    .unwrap_err();
    assert!(error.contains("failed to read"));

    assert_eq!(fs::read(&hooks_path).unwrap(), original_hooks);
    assert!(!backup_path(&hooks_path).exists());
}

#[test]
fn codex_install_config_rolls_back_backup_when_write_fails() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(&path, "model_provider = \"openai\"\n").unwrap();
    crate::filesystem::fail_next_atomic_write(&path);

    let error = install_codex_config(&path, DEFAULT_URL).unwrap_err();

    assert!(error.contains("failed to write"));
    assert!(!backup_path(&path).exists());
}

#[test]
fn codex_install_preserves_invalid_user_hooks_when_trust_fails() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    fs::write(
        codex_dir.join("config.toml"),
        "model_provider = \"openai\"\n",
    )
    .unwrap();
    let hooks_path = codex_dir.join("hooks.json");
    let original_hooks = serde_json::to_vec_pretty(&json!({
        "hooks": {
            "SessionStart": "invalid"
        }
    }))
    .unwrap();
    fs::write(&hooks_path, &original_hooks).unwrap();

    let error = install_codex_with_trust(
        DEFAULT_URL,
        &expected_plugin_command(),
        |_home, _config, _command| Err("expected exactly one Relay handler".into()),
    )
    .unwrap_err();

    assert!(error.contains("exactly one Relay handler"), "{error}");
    assert_eq!(fs::read(&hooks_path).unwrap(), original_hooks);
    assert!(!backup_path(&hooks_path).exists());
    assert_eq!(
        fs::read_to_string(codex_dir.join("config.toml")).unwrap(),
        "model_provider = \"openai\"\n"
    );
}

#[test]
fn codex_uninstall_rolls_back_hooks_when_provider_config_is_invalid() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    fs::write(codex_dir.join("config.toml"), "model_provider = [").unwrap();
    let hooks_path = codex_dir.join("hooks.json");
    install_codex_hooks(&hooks_path, DEFAULT_URL).unwrap();
    let original_hooks = fs::read(&hooks_path).unwrap();

    let mut client = empty_codex_hooks_client();
    let error = uninstall_codex_with_client(DEFAULT_URL, Some(&mut client)).unwrap_err();

    assert!(error.contains("invalid TOML"));
    assert_eq!(fs::read(&hooks_path).unwrap(), original_hooks);
}

#[test]
fn codex_install_rolls_back_hooks_when_provider_config_write_fails() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let codex_dir = dir.path().join(".codex");
    fs::create_dir_all(&codex_dir).unwrap();
    fs::write(
        codex_dir.join("config.toml"),
        "model_provider = \"openai\"\n",
    )
    .unwrap();
    crate::filesystem::fail_next_atomic_write(&codex_dir.join("config.toml"));
    let hooks_path = codex_dir.join("hooks.json");
    let original_hooks = serde_json::to_vec_pretty(&json!({
        "hooks": {
            "SessionStart": [
                {
                    "hooks": [
                        {
                            "type": "command",
                            "command": "custom-hook",
                            "timeout": 30
                        }
                    ]
                }
            ]
        }
    }))
    .unwrap();
    fs::write(&hooks_path, &original_hooks).unwrap();

    let plugin_hooks = write_plugin_hooks(&dir.path().join("plugin"));
    let error = install_codex(DEFAULT_URL, &plugin_hooks).unwrap_err();

    assert!(error.contains("failed to write"));
    assert_eq!(fs::read(&hooks_path).unwrap(), original_hooks);
    assert!(!backup_path(&hooks_path).exists());
    assert_eq!(
        fs::read_to_string(codex_dir.join("config.toml")).unwrap(),
        "model_provider = \"openai\"\n"
    );
}

#[test]
fn codex_uninstall_hooks_removes_legacy_generated_command() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("hooks.json");
    let relay = current_exe().unwrap();
    let legacy_command = legacy_codex_hook_command(&relay);
    let legacy = generated_hooks(CodingAgent::Codex, &legacy_command);
    fs::write(&path, serde_json::to_vec_pretty(&legacy).unwrap()).unwrap();

    uninstall_codex_hooks(&path, DEFAULT_URL).unwrap();
    let updated: Value = serde_json::from_str(&fs::read_to_string(&path).unwrap()).unwrap();

    assert!(!event_contains_command(
        &updated,
        "SessionStart",
        &legacy_command
    ));
}

#[test]
fn codex_provider_gateway_url_reads_managed_provider_url() {
    let dir = tempdir().unwrap();
    let path = dir.path().join("config.toml");
    fs::write(
        &path,
        r#"
[model_providers.nemo-relay-openai]
base_url = "http://127.0.0.1:47633"
"#,
    )
    .unwrap();

    assert_eq!(
        codex_provider_gateway_url(&path).as_deref(),
        Some("http://127.0.0.1:47633")
    );
}

#[test]
fn healthz_times_out_for_bad_port_occupant() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let port = listener.local_addr().unwrap().port();
    let (accepted_sender, accepted_receiver) = std::sync::mpsc::channel();
    let (release_sender, release_receiver) = std::sync::mpsc::channel();
    let server = thread::spawn(move || {
        let Ok((mut stream, _)) = listener.accept() else {
            return;
        };
        accepted_sender.send(()).unwrap();
        release_receiver
            .recv_timeout(Duration::from_secs(5))
            .unwrap();
        let _ = stream.write_all(b"HTTP/1.1 200 OK\r\n\r\n");
    });
    let (result_sender, result_receiver) = std::sync::mpsc::channel();
    let health = thread::spawn(move || {
        let result = healthz(&format!("http://127.0.0.1:{port}"));
        result_sender.send(result).unwrap();
    });

    accepted_receiver
        .recv_timeout(Duration::from_secs(5))
        .unwrap();
    let result = result_receiver.recv_timeout(Duration::from_secs(5));
    release_sender.send(()).unwrap();
    server.join().unwrap();
    health.join().unwrap();
    assert!(!result.expect("health probe did not honor its read timeout"));
}

#[test]
fn shared_json_helpers_cover_missing_invalid_and_non_object_inputs() {
    let dir = tempdir().unwrap();
    let missing = dir.path().join("missing.json");
    assert_eq!(read_json_object(&missing).unwrap(), json!({}));

    let invalid = dir.path().join("invalid.json");
    fs::write(&invalid, "{not json").unwrap();
    assert!(
        read_json_object(&invalid)
            .unwrap_err()
            .contains("invalid JSON")
    );

    let array = dir.path().join("array.json");
    fs::write(&array, "[]").unwrap();
    assert!(
        read_json_object(&array)
            .unwrap_err()
            .contains("must contain a JSON object")
    );

    let nested = dir.path().join("nested").join("settings.json");
    write_json(&nested, &json!({"ok": true})).unwrap();
    assert_eq!(
        fs::read_to_string(&nested).unwrap(),
        "{\n  \"ok\": true\n}\n"
    );
}

#[test]
fn shared_filesystem_helpers_cover_tables_snapshots_and_lock_branches() {
    let dir = tempdir().unwrap();
    let mut doc = "agent = \"codex\"\n"
        .parse::<toml_edit::DocumentMut>()
        .unwrap();
    ensure_table(&mut doc, "agent").insert("enabled", toml_edit::value(true));
    assert!(doc["agent"].is_table());
    assert_eq!(doc["agent"]["enabled"].as_bool(), Some(true));

    let missing = dir.path().join("missing.txt");
    let snapshot = snapshot_optional_file(&missing).unwrap();
    fs::write(&missing, "created").unwrap();
    restore_file_snapshot(&snapshot).unwrap();
    assert!(!missing.exists());

    let existing = dir.path().join("existing.txt");
    fs::write(&existing, "before").unwrap();
    let snapshot = snapshot_optional_file(&existing).unwrap();
    fs::write(&existing, "after").unwrap();
    restore_file_snapshot(&snapshot).unwrap();
    assert_eq!(fs::read_to_string(&existing).unwrap(), "before");
}

#[test]
fn shared_defaults_cover_idle_lifecycle_and_lock_names() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let _plugin_url = EnvVarGuard::remove("NEMO_RELAY_PLUGIN_GATEWAY_URL");
    let _claude_url = EnvVarGuard::remove("NEMO_RELAY_GATEWAY_URL");
    let _timeout = EnvVarGuard::remove("NEMO_RELAY_PLUGIN_IDLE_TIMEOUT_SECS");
    let _heartbeat = EnvVarGuard::remove("NEMO_RELAY_PLUGIN_HEARTBEAT_INTERVAL_SECS");
    let _fail_closed = EnvVarGuard::remove("NEMO_RELAY_FAIL_CLOSED");

    assert_eq!(plugin_idle_timeout().unwrap(), Duration::from_secs(300));
    assert_eq!(plugin_heartbeat_interval().unwrap(), Duration::from_secs(3));
    assert_eq!(bootstrap_lock_name(""), "unknown");
}

#[test]
fn relay_binary_rejects_missing_override_and_uses_current_exe_fallback() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let missing = dir.path().join("missing-nemo-relay");
    let _binary_override = EnvVarGuard::set_path("NEMO_RELAY_PLUGIN_BINARY", &missing);
    assert!(
        relay_binary()
            .unwrap_err()
            .contains("NEMO_RELAY_PLUGIN_BINARY does not exist")
    );
    drop(_binary_override);
    let _binary_override = EnvVarGuard::remove("NEMO_RELAY_PLUGIN_BINARY");
    assert!(relay_binary().unwrap().exists());
}

#[test]
fn claude_provider_defaults_gateway_hints_and_restores_owned_values() {
    const HINT: &str = "CLAUDE_CODE_GATEWAY_HINT_HEADERS";
    for settings in [
        None,
        Some(json!({"env": {"ANTHROPIC_BASE_URL": "https://original", "OTHER": "kept"}})),
    ] {
        let dir = tempdir().unwrap();
        let _home = HomeScope::enter(dir.path());
        let _hints = EnvVarGuard::remove(HINT);
        let path = claude_settings_path().unwrap();
        if let Some(settings) = settings.as_ref() {
            write_json(&path, settings).unwrap();
        }
        enable_claude_provider(DEFAULT_URL).unwrap();
        assert_eq!(
            json_env_string(&read_json_object(&path).unwrap(), HINT),
            Some("1")
        );
        let backup = fs::read(backup_path(&path)).unwrap();
        enable_claude_provider(DEFAULT_URL).unwrap();
        assert_eq!(fs::read(backup_path(&path)).unwrap(), backup);
        restore_claude_provider(DEFAULT_URL).unwrap();

        if let Some(expected) = settings {
            assert_eq!(read_json_object(&path).unwrap(), expected);
        } else {
            assert!(!path.exists());
        }
        assert!(!backup_path(&path).exists());
    }
}

#[test]
fn claude_provider_preserves_saved_hints_but_does_not_depend_on_installer_environment() {
    const HINT: &str = "CLAUDE_CODE_GATEWAY_HINT_HEADERS";
    for value in [json!("0"), json!(false)] {
        let dir = tempdir().unwrap();
        let _home = HomeScope::enter(dir.path());
        let _hints = EnvVarGuard::remove(HINT);
        let path = claude_settings_path().unwrap();
        let original = json!({"env": {(HINT): value, "OTHER": "kept"}});
        write_json(&path, &original).unwrap();
        enable_claude_provider(DEFAULT_URL).unwrap();
        assert_eq!(
            read_json_object(&path).unwrap()["env"][HINT],
            original["env"][HINT]
        );
        restore_claude_provider(DEFAULT_URL).unwrap();
        assert_eq!(read_json_object(&path).unwrap(), original);
    }
    {
        let dir = tempdir().unwrap();
        let _home = HomeScope::enter(dir.path());
        let _hints = EnvVarGuard::set_path(HINT, Path::new("0"));
        let path = claude_settings_path().unwrap();
        enable_claude_provider(DEFAULT_URL).unwrap();
        assert_eq!(read_json_object(&path).unwrap()["env"][HINT], "1");
        restore_claude_provider(DEFAULT_URL).unwrap();
        assert!(!path.exists());
    }
}

#[test]
fn claude_provider_preserves_hint_ownership_across_routing_changes() {
    const HINT: &str = "CLAUDE_CODE_GATEWAY_HINT_HEADERS";
    for reinstall in [false, true] {
        let dir = tempdir().unwrap();
        let _home = HomeScope::enter(dir.path());
        let _hints = EnvVarGuard::remove(HINT);
        let path = claude_settings_path().unwrap();
        write_json(
            &path,
            &json!({"env": {"ANTHROPIC_BASE_URL": "https://original", "OTHER": "kept"}}),
        )
        .unwrap();
        enable_claude_provider(DEFAULT_URL).unwrap();
        let mut changed = read_json_object(&path).unwrap();
        assert_eq!(json_env_string(&changed, HINT), Some("1"));
        changed["env"]["ANTHROPIC_BASE_URL"] = json!("https://custom");
        write_json(&path, &changed).unwrap();
        if reinstall {
            enable_claude_provider(DEFAULT_URL).unwrap();
        }
        restore_claude_provider(DEFAULT_URL).unwrap();
        let restored = read_json_object(&path).unwrap();
        assert_eq!(
            json_env_string(&restored, "ANTHROPIC_BASE_URL"),
            Some("https://custom")
        );
        assert_eq!(json_env_string(&restored, "OTHER"), Some("kept"));
        assert!(restored["env"].get(HINT).is_none());

        let mut user_owned = restored;
        user_owned["env"][HINT] = json!("1");
        write_json(&path, &user_owned).unwrap();
        restore_claude_provider(DEFAULT_URL).unwrap();
        assert_eq!(
            json_env_string(&read_json_object(&path).unwrap(), HINT),
            Some("1")
        );
    }
}

#[test]
fn claude_provider_uninstall_preserves_user_gateway_hint_edits() {
    const HINT: &str = "CLAUDE_CODE_GATEWAY_HINT_HEADERS";
    for value in [Some("0"), None] {
        let dir = tempdir().unwrap();
        let _home = HomeScope::enter(dir.path());
        let _hints = EnvVarGuard::remove(HINT);
        let path = claude_settings_path().unwrap();
        enable_claude_provider(DEFAULT_URL).unwrap();
        let mut changed = read_json_object(&path).unwrap();
        assert_eq!(json_env_string(&changed, HINT), Some("1"));
        if let Some(value) = value {
            changed["env"][HINT] = json!(value);
        } else {
            changed["env"].as_object_mut().unwrap().remove(HINT);
        }
        write_json(&path, &changed).unwrap();
        restore_claude_provider(DEFAULT_URL).unwrap();
        if let Some(value) = value {
            assert_eq!(
                json_env_string(&read_json_object(&path).unwrap(), HINT),
                Some(value)
            );
        } else {
            assert!(!path.exists());
        }
    }
}

#[test]
fn claude_provider_removes_new_default_without_restoring_historical_hint() {
    const HINT: &str = "CLAUDE_CODE_GATEWAY_HINT_HEADERS";
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let _hints = EnvVarGuard::remove(HINT);
    let path = claude_settings_path().unwrap();
    write_json(&path, &json!({"env": {"ANTHROPIC_BASE_URL": DEFAULT_URL}})).unwrap();
    write_json(
        &backup_path(&path),
        &json!({"env": {"ANTHROPIC_BASE_URL": "https://original", (HINT): "0"}}),
    )
    .unwrap();

    enable_claude_provider(DEFAULT_URL).unwrap();
    assert_eq!(
        json_env_string(&read_json_object(&path).unwrap(), HINT),
        Some("1")
    );
    restore_claude_provider(DEFAULT_URL).unwrap();

    let restored = read_json_object(&path).unwrap();
    assert_eq!(
        json_env_string(&restored, "ANTHROPIC_BASE_URL"),
        Some("https://original")
    );
    assert!(restored["env"].get(HINT).is_none());
}

#[cfg(unix)]
#[test]
fn claude_provider_failed_settings_write_restores_hint_backup() {
    use std::os::unix::fs::symlink;

    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let _hints = EnvVarGuard::remove("CLAUDE_CODE_GATEWAY_HINT_HEADERS");
    let path = claude_settings_path().unwrap();
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let blocker = dir.path().join("not-a-directory");
    fs::write(&blocker, b"kept").unwrap();
    let target = blocker.join("settings.json");
    symlink(&target, &path).unwrap();

    assert!(enable_claude_provider(DEFAULT_URL).is_err());

    assert_eq!(fs::read_link(&path).unwrap(), target);
    assert_eq!(fs::read(&blocker).unwrap(), b"kept");
    assert!(!backup_path(&path).exists());
}

#[test]
fn claude_provider_enable_status_and_restore_cover_managed_backup_paths() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let settings_path = dir.path().join(".claude").join("settings.json");
    fs::create_dir_all(settings_path.parent().unwrap()).unwrap();
    fs::write(
        &settings_path,
        serde_json::to_vec_pretty(&json!({
            "env": {
                "ANTHROPIC_BASE_URL": "https://api.anthropic.com",
                "OTHER": "kept"
            }
        }))
        .unwrap(),
    )
    .unwrap();

    assert_eq!(claude_settings_path().unwrap(), settings_path);
    assert_eq!(
        claude_settings_base_url().as_deref(),
        Some("https://api.anthropic.com")
    );
    enable_claude_provider(DEFAULT_URL).unwrap();
    assert_eq!(claude_settings_base_url().as_deref(), Some(DEFAULT_URL));
    assert_eq!(
        json_env_string(&read_json_object(&settings_path).unwrap(), "OTHER"),
        Some("kept")
    );
    restore_claude_provider(DEFAULT_URL).unwrap();
    assert_eq!(
        claude_settings_base_url().as_deref(),
        Some("https://api.anthropic.com")
    );
    assert!(!backup_path(&settings_path).exists());
}

#[test]
fn claude_setup_snapshot_restores_settings_and_backup_exactly() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let settings = claude_settings_path().unwrap();
    let backup = backup_path(&settings);
    fs::create_dir_all(settings.parent().unwrap()).unwrap();
    let original_settings = br#"{"env":{"ANTHROPIC_BASE_URL":"https://original"}}"#;
    let original_backup = br#"{"env":{"ANTHROPIC_BASE_URL":"https://backup"}}"#;
    fs::write(&settings, original_settings).unwrap();
    fs::write(&backup, original_backup).unwrap();
    let snapshot = snapshot_claude_setup().unwrap();

    fs::write(&settings, b"replacement-settings").unwrap();
    fs::remove_file(&backup).unwrap();
    restore_claude_setup(&snapshot).unwrap();

    assert_eq!(fs::read(settings).unwrap(), original_settings);
    assert_eq!(fs::read(backup).unwrap(), original_backup);

    fs::remove_file(claude_settings_path().unwrap()).unwrap();
    fs::remove_file(backup_path(&claude_settings_path().unwrap())).unwrap();
    let absent = snapshot_claude_setup().unwrap();
    fs::write(claude_settings_path().unwrap(), b"created").unwrap();
    fs::write(backup_path(&claude_settings_path().unwrap()), b"created").unwrap();
    restore_claude_setup(&absent).unwrap();
    assert!(!claude_settings_path().unwrap().exists());
    assert!(!backup_path(&claude_settings_path().unwrap()).exists());
}

#[test]
fn claude_provider_restore_noops_without_matching_backup_or_managed_value() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let settings_path = dir.path().join(".claude").join("settings.json");
    fs::create_dir_all(settings_path.parent().unwrap()).unwrap();
    fs::write(
        &settings_path,
        serde_json::to_vec_pretty(&json!({
            "env": { "ANTHROPIC_BASE_URL": "https://custom.example" }
        }))
        .unwrap(),
    )
    .unwrap();

    restore_claude_provider(DEFAULT_URL).unwrap();
    assert_eq!(
        claude_settings_base_url().as_deref(),
        Some("https://custom.example")
    );

    backup_claude_settings(&settings_path, false).unwrap();
    restore_claude_provider(DEFAULT_URL).unwrap();
    assert_eq!(
        claude_settings_base_url().as_deref(),
        Some("https://custom.example")
    );
    assert!(backup_path(&settings_path).exists());

    let settings_bytes = fs::read(&settings_path).unwrap();
    for invalid_backup in [b"not JSON".as_slice(), b"[]".as_slice()] {
        fs::write(backup_path(&settings_path), invalid_backup).unwrap();
        restore_claude_provider(DEFAULT_URL).unwrap();
        assert_eq!(fs::read(&settings_path).unwrap(), settings_bytes);
        assert_eq!(
            fs::read(backup_path(&settings_path)).unwrap(),
            invalid_backup
        );
    }

    write_json(
        &settings_path,
        &json!({"env": {"ANTHROPIC_BASE_URL": DEFAULT_URL}}),
    )
    .unwrap();
    let managed_settings_bytes = fs::read(&settings_path).unwrap();
    for invalid_backup in [b"not JSON".as_slice(), b"[]".as_slice()] {
        fs::write(backup_path(&settings_path), invalid_backup).unwrap();
        assert!(restore_claude_provider(DEFAULT_URL).is_err());
        assert_eq!(fs::read(&settings_path).unwrap(), managed_settings_bytes);
        assert_eq!(
            fs::read(backup_path(&settings_path)).unwrap(),
            invalid_backup
        );
    }
}

#[test]
fn claude_provider_errors_for_non_object_env_and_restore_env_type_mismatch() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let settings_path = dir.path().join(".claude").join("settings.json");
    fs::create_dir_all(settings_path.parent().unwrap()).unwrap();
    fs::write(&settings_path, r#"{"env": "bad"}"#).unwrap();

    assert!(
        enable_claude_provider(DEFAULT_URL)
            .unwrap_err()
            .contains("non-object env field")
    );

    let mut value = json!("bad");
    assert!(
        remove_json_env_string(&mut value, "ANTHROPIC_BASE_URL")
            .unwrap_err()
            .contains("must be a JSON object")
    );
    let mut value = json!({"env": "bad"});
    assert!(
        remove_json_env_string(&mut value, "ANTHROPIC_BASE_URL")
            .unwrap_err()
            .contains("env field")
    );
    let mut value = json!({"env": "bad"});
    assert!(
        restore_json_env_value(
            &mut value,
            &json!({"env": {"ANTHROPIC_BASE_URL": DEFAULT_URL}}),
            "ANTHROPIC_BASE_URL",
        )
        .unwrap_err()
        .contains("env field")
    );
}

#[test]
fn claude_backup_bootstraps_missing_settings_and_replaces_stale_backup() {
    let dir = tempdir().unwrap();
    let settings_path = dir.path().join(".claude").join("settings.json");
    let backup = backup_path(&settings_path);
    backup_claude_settings(&settings_path, false).unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(&fs::read_to_string(&backup).unwrap()).unwrap(),
        json!({"__nemo_relay_original_settings_absent": true})
    );
    fs::write(&settings_path, r#"{"env":{"ANTHROPIC_BASE_URL":"new"}}"#).unwrap();
    backup_claude_settings(&settings_path, false).unwrap();
    assert_eq!(
        serde_json::from_str::<Value>(&fs::read_to_string(&backup).unwrap()).unwrap(),
        json!({"__nemo_relay_original_settings_absent": true})
    );
    backup_claude_settings(&settings_path, true).unwrap();
    assert!(
        fs::read_to_string(&backup)
            .unwrap()
            .contains("ANTHROPIC_BASE_URL")
    );
}

#[test]
fn claude_restore_removes_settings_created_from_an_absent_original() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let settings_path = dir.path().join(".claude/settings.json");

    enable_claude_provider(DEFAULT_URL).unwrap();
    assert!(settings_path.exists());
    restore_claude_provider(DEFAULT_URL).unwrap();

    assert!(!settings_path.exists());
}

#[test]
fn claude_restore_registration_write_failure_allows_native_removal() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = claude_settings_path().unwrap();
    let settings = json!({"enabledPlugins": {"nemo-relay-plugin@nemo-relay-local": true}});
    write_json(&path, &settings).unwrap();
    crate::filesystem::fail_next_atomic_write(&path.canonicalize().unwrap());
    clear_registration_settings().unwrap();
    assert_eq!(read_json_object(&path).unwrap(), settings);
}

#[cfg(unix)]
#[test]
fn claude_restore_rejects_a_switched_profile_before_writing() {
    use std::os::unix::fs::symlink;

    let dir = tempdir().unwrap();
    let path = dir.path().join("settings.json");
    let first = dir.path().join("first.json");
    let second = dir.path().join("second.json");
    fs::write(&first, r#"{"model":"first"}"#).unwrap();
    fs::write(&second, r#"{"model":"second"}"#).unwrap();
    symlink(&first, &path).unwrap();
    let target = path.canonicalize().unwrap();
    let settings = read_json_object(&target).unwrap();
    fs::remove_file(&path).unwrap();
    symlink(&second, &path).unwrap();

    let error =
        write_restored_claude_settings(&path, &target, &settings, &Value::Null).unwrap_err();
    assert!(error.contains("target changed"), "{error}");
    assert_eq!(fs::read_link(&path).unwrap(), second);
    assert_eq!(read_json_object(&path).unwrap(), json!({"model":"second"}));
    assert_eq!(read_json_object(&first).unwrap(), settings);
}

#[cfg(unix)]
#[test]
fn claude_provider_enable_and_restore_preserve_symlinked_settings_path() {
    use std::os::unix::fs::symlink;

    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let linked_dir = dir.path().join("linked");
    fs::create_dir_all(&linked_dir).unwrap();
    let target = linked_dir.join("settings-target.json");
    fs::write(
        &target,
        serde_json::to_vec_pretty(&json!({
            "env": {
                "ANTHROPIC_BASE_URL": "https://api.anthropic.com",
                "OTHER": "kept"
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let settings_path = claude_settings_path().unwrap();
    fs::create_dir_all(settings_path.parent().unwrap()).unwrap();
    symlink(&target, &settings_path).unwrap();
    assert!(
        fs::symlink_metadata(&settings_path)
            .unwrap()
            .file_type()
            .is_symlink()
    );

    enable_claude_provider(DEFAULT_URL).unwrap();
    assert!(
        fs::symlink_metadata(&settings_path)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    let installed: Value = serde_json::from_str(&fs::read_to_string(&target).unwrap()).unwrap();
    assert_eq!(
        json_env_string(&installed, "ANTHROPIC_BASE_URL"),
        Some(DEFAULT_URL)
    );
    assert_eq!(json_env_string(&installed, "OTHER"), Some("kept"));

    restore_claude_provider(DEFAULT_URL).unwrap();
    assert!(
        fs::symlink_metadata(&settings_path)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    let restored: Value = serde_json::from_str(&fs::read_to_string(&target).unwrap()).unwrap();
    assert_eq!(
        json_env_string(&restored, "ANTHROPIC_BASE_URL"),
        Some("https://api.anthropic.com")
    );
    assert_eq!(json_env_string(&restored, "OTHER"), Some("kept"));
}

#[cfg(unix)]
#[test]
fn claude_enable_does_not_follow_symlinked_backup_path() {
    use std::os::unix::fs::symlink;

    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let settings_path = claude_settings_path().unwrap();
    fs::create_dir_all(settings_path.parent().unwrap()).unwrap();
    fs::write(
        &settings_path,
        serde_json::to_vec_pretty(&json!({
            "env": {
                "ANTHROPIC_BASE_URL": DEFAULT_URL
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let unrelated_target = dir.path().join("unrelated-backup-target.json");
    fs::write(&unrelated_target, br#"{"sentinel":"keep"}"#).unwrap();
    let backup = backup_path(&settings_path);
    symlink(&unrelated_target, &backup).unwrap();

    enable_claude_provider(DEFAULT_URL).unwrap();

    let unrelated: Value =
        serde_json::from_str(&fs::read_to_string(&unrelated_target).unwrap()).unwrap();
    assert_eq!(unrelated, json!({"sentinel": "keep"}));
}

#[cfg(unix)]
#[test]
fn claude_restore_absent_original_does_not_delete_symlink_target() {
    use std::os::unix::fs::symlink;

    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let settings_path = claude_settings_path().unwrap();

    enable_claude_provider(DEFAULT_URL).unwrap();
    assert!(backup_path(&settings_path).exists());

    fs::remove_file(&settings_path).unwrap();
    let target = dir.path().join("user-owned-settings.json");
    fs::write(
        &target,
        serde_json::to_vec_pretty(&json!({
            "env": {
                "ANTHROPIC_BASE_URL": DEFAULT_URL
            }
        }))
        .unwrap(),
    )
    .unwrap();
    symlink(&target, &settings_path).unwrap();

    restore_claude_provider(DEFAULT_URL).unwrap();

    assert!(target.exists());
    assert!(fs::symlink_metadata(&settings_path).is_err());
}

#[cfg(unix)]
#[test]
fn claude_restore_absent_dangling_symlink_preserves_link_and_removes_created_target() {
    use std::os::unix::fs::symlink;

    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let settings_path = claude_settings_path().unwrap();
    fs::create_dir_all(settings_path.parent().unwrap()).unwrap();

    let target = dir.path().join("missing-target.json");
    symlink(&target, &settings_path).unwrap();
    assert!(
        fs::symlink_metadata(&settings_path)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(fs::read_link(&settings_path).unwrap(), target);
    assert!(!target.exists());

    enable_claude_provider(DEFAULT_URL).unwrap();
    assert!(target.exists());

    restore_claude_provider(DEFAULT_URL).unwrap();

    assert!(
        fs::symlink_metadata(&settings_path)
            .unwrap()
            .file_type()
            .is_symlink()
    );
    assert_eq!(fs::read_link(&settings_path).unwrap(), target);
    assert!(!target.exists());
}

#[test]
fn plugin_host_entrypoints_report_json() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let settings_path = dir.path().join(".claude").join("settings.json");
    fs::create_dir_all(settings_path.parent().unwrap()).unwrap();
    fs::write(
        &settings_path,
        serde_json::to_vec_pretty(&json!({
            "env": { "ANTHROPIC_BASE_URL": DEFAULT_URL }
        }))
        .unwrap(),
    )
    .unwrap();
    let plugin_root = dir.path().join("plugin");
    let plugin_hooks = plugin_root.join("hooks").join("hooks.json");
    fs::create_dir_all(plugin_hooks.parent().unwrap()).unwrap();
    write_plugin_generation_for_hooks(&plugin_hooks);
    fs::write(
        &plugin_hooks,
        serde_json::to_vec_pretty(&json!({
            "hooks": {
                "SessionStart": [{
                    "hooks": [{
                        "type": "command",
                        "command": expected_plugin_command().for_event("SessionStart"),
                        "timeout": 30
                    }]
                }]
            }
        }))
        .unwrap(),
    )
    .unwrap();

    let report = doctor_plugin_json(CodingAgent::ClaudeCode, DEFAULT_URL, &plugin_root).unwrap();
    assert_eq!(report["checks"]["claude_provider_routing"], json!(true));
    let codex_report = doctor_plugin_json(CodingAgent::Codex, DEFAULT_URL, &plugin_root).unwrap();
    assert_eq!(codex_report["checks"]["codex_provider_alias"], json!(false));
    assert_eq!(codex_report["checks"]["codex_hooks"], json!(false));
    assert!(
        doctor_plugin(CodingAgent::Codex, DEFAULT_URL, &plugin_root)
            .unwrap_err()
            .contains("codex plugin doctor checks failed")
    );
}

fn event_contains_command(config: &Value, event: &str, command: &str) -> bool {
    config
        .get("hooks")
        .and_then(Value::as_object)
        .and_then(|hooks| hooks.get(event))
        .and_then(Value::as_array)
        .is_some_and(|groups| {
            groups.iter().any(|group| {
                group
                    .get("hooks")
                    .and_then(Value::as_array)
                    .is_some_and(|hooks| {
                        hooks.iter().any(|hook| {
                            hook.get("command").and_then(Value::as_str) == Some(command)
                        })
                    })
            })
        })
}

#[test]
fn codex_host_helpers_honor_home_and_quote_gateway_commands() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    assert_eq!(codex_home_dir().unwrap(), dir.path().join(".codex"));
    let command = codex_hook_command("http://127.0.0.1:47632/path with space");
    assert!(command.contains("hook-forward codex --gateway-url"));
    let quoted_gateway_url = if cfg!(windows) {
        "\"http://127.0.0.1:47632/path with space\""
    } else {
        "'http://127.0.0.1:47632/path with space'"
    };
    assert!(command.contains(quoted_gateway_url));
    assert_eq!(
        legacy_named_codex_hook_command(),
        "nemo-relay plugin-shim hook codex"
    );
}

#[test]
fn codex_hook_and_provider_helpers_distinguish_empty_and_managed_configuration() {
    assert!(!hook_config_has_hook_groups(&json!({})));
    assert!(!hook_config_has_hook_groups(
        &json!({"hooks": {"SessionStart": []}})
    ));
    assert!(hook_config_has_hook_groups(
        &json!({"hooks": {"SessionStart": [{}]}})
    ));

    let managed = r#"
model_provider = "nemo-relay-openai"
[model_providers.nemo-relay-openai]
name = "NeMo Relay"
base_url = "http://127.0.0.1:47632/v1"
wire_api = "responses"
requires_openai_auth = true
supports_websockets = false
[features]
hooks = true
[features.multi_agent_v2]
enabled = false
"#
    .parse::<DocumentMut>()
    .unwrap();
    assert!(codex_config_doc_has_managed_install(
        &managed,
        "http://127.0.0.1:47632/v1"
    ));
    assert_eq!(feature_hooks_enabled(&managed), Some(true));
    assert!(!codex_config_doc_has_managed_install(
        &managed,
        "http://other"
    ));
}

#[test]
fn codex_provider_helpers_restore_managed_items() {
    let mut doc = r#"
model_provider = "nemo-relay-openai"
[model_providers.nemo-relay-openai]
name = "NeMo Relay"
base_url = "http://127.0.0.1:47632/v1"
wire_api = "responses"
requires_openai_auth = true
supports_websockets = false
http_headers = { Existing = "old", X_NEMO_RELAY_CLIENT_TOKEN = "token" }
[features]
hooks = true
[features.multi_agent_v2]
enabled = false
"#
    .parse::<DocumentMut>()
    .unwrap();
    assert_eq!(
        codex_provider_header(&doc, "existing").and_then(TomlValue::as_str),
        Some("old")
    );
    assert_eq!(
        codex_provider_header(&doc, "x_nemo_relay_client_token").and_then(TomlValue::as_str),
        Some("token")
    );

    let backup = "model_provider = \"original\"\n[features]\nhooks = false\n"
        .parse::<DocumentMut>()
        .unwrap();
    restore_top_level_item_if_str(&mut doc, &backup, "model_provider", "nemo-relay-openai");
    restore_table_item_if_bool(&mut doc, &backup, "features", "hooks", true);
    assert_eq!(doc["model_provider"].as_str(), Some("original"));
    assert_eq!(feature_hooks_enabled(&doc), Some(false));
}

#[test]
fn codex_install_preserves_user_provider_headers_when_rebuilding_configuration() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex").join("config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(
        &path,
        r#"
model_provider = "nemo-relay-openai"
[model_providers.nemo-relay-openai]
name = "NeMo Relay"
base_url = "http://127.0.0.1:47632"
wire_api = "responses"
requires_openai_auth = true
supports_websockets = false
http_headers = { User_Header = "preserve-me" }
[features]
hooks = true
[features.multi_agent_v2]
enabled = false
"#,
    )
    .unwrap();

    install_codex_config(&path, DEFAULT_URL).unwrap();
    let doc = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    assert_eq!(
        codex_provider_header(&doc, "user_header").and_then(TomlValue::as_str),
        Some("preserve-me")
    );
    assert!(codex_provider_header(&doc, BOOTSTRAP_CLIENT_TOKEN_HEADER).is_some());
}

#[test]
fn codex_chatgpt_voice_install_sets_backend_call_url_and_uninstall_restores_config() {
    for (auth, expected) in [
        (json!({"auth_mode":"chatgpt", "tokens":{}}), true),
        (json!({"tokens":{}, "OPENAI_API_KEY":null}), true),
        (
            json!({"auth_mode":"apikey", "OPENAI_API_KEY":"test-key"}),
            false,
        ),
        (json!({"auth_mode":"apikey", "tokens":{}}), false),
        (json!({}), false),
    ] {
        let dir = tempdir().unwrap();
        let _home = HomeScope::enter(dir.path());
        let path = dir.path().join(".codex/config.toml");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(
            path.parent().unwrap().join("auth.json"),
            serde_json::to_vec(&auth).unwrap(),
        )
        .unwrap();
        fs::write(&path, "model = \"test-model\"\n").unwrap();
        for _ in 0..2 {
            install_codex_config(&path, DEFAULT_URL).unwrap();
            let doc = fs::read_to_string(&path)
                .unwrap()
                .parse::<DocumentMut>()
                .unwrap();
            assert_eq!(
                doc.get("experimental_realtime_webrtc_call_base_url")
                    .and_then(Item::as_str),
                expected.then_some("http://127.0.0.1:47632/backend-api/codex"),
                "{auth:?}"
            );
            assert_eq!(
                doc["openai_base_url"].as_str(),
                Some("http://127.0.0.1:47632/v1")
            );
        }
        uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
        let doc = fs::read_to_string(&path)
            .unwrap()
            .parse::<DocumentMut>()
            .unwrap();
        assert!(!doc.contains_key("experimental_realtime_webrtc_call_base_url"));
        assert_eq!(doc["model"].as_str(), Some("test-model"));
    }
}

#[test]
fn codex_chatgpt_voice_install_preserves_explicit_and_edited_call_urls() {
    for explicit in [false, true] {
        let dir = tempdir().unwrap();
        let _home = HomeScope::enter(dir.path());
        let path = dir.path().join(".codex/config.toml");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        fs::write(
            path.parent().unwrap().join("auth.json"),
            r#"{"auth_mode":"chatgpt"}"#,
        )
        .unwrap();
        fs::write(&path, if explicit { "experimental_realtime_webrtc_call_base_url = \"https://voice.example/backend-api/codex\"\n" } else { "model = \"test-model\"\n" }).unwrap();
        install_codex_config(&path, DEFAULT_URL).unwrap();
        let mut doc = fs::read_to_string(&path)
            .unwrap()
            .parse::<DocumentMut>()
            .unwrap();
        if !explicit {
            doc["experimental_realtime_webrtc_call_base_url"] =
                toml_edit::value("https://voice.example/backend-api/codex");
            fs::write(&path, doc.to_string()).unwrap();
        }
        install_codex_config(&path, DEFAULT_URL).unwrap();
        uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
        let doc = fs::read_to_string(&path)
            .unwrap()
            .parse::<DocumentMut>()
            .unwrap();
        assert_eq!(
            doc["experimental_realtime_webrtc_call_base_url"].as_str(),
            Some("https://voice.example/backend-api/codex")
        );
    }
}

#[test]
fn codex_chatgpt_voice_reinstall_tracks_auth_changes_and_forced_login() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex/config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    fs::write(&path, "model = \"test-model\"\n").unwrap();
    let auth_path = path.parent().unwrap().join("auth.json");
    fs::write(&auth_path, r#"{"auth_mode":"chatgpt"}"#).unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();
    fs::write(
        &auth_path,
        r#"{"auth_mode":"apikey","OPENAI_API_KEY":"test-key"}"#,
    )
    .unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();
    let mut doc = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    assert!(!doc.contains_key("experimental_realtime_webrtc_call_base_url"));
    doc["forced_login_method"] = toml_edit::value("chatgpt");
    fs::write(&path, doc.to_string()).unwrap();
    fs::remove_file(auth_path).unwrap();
    install_codex_config(&path, DEFAULT_URL).unwrap();
    let doc = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    assert_eq!(
        doc["experimental_realtime_webrtc_call_base_url"].as_str(),
        Some("http://127.0.0.1:47632/backend-api/codex")
    );
    uninstall_codex_config(&path, DEFAULT_URL, false).unwrap();
    let doc = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    assert!(!doc.contains_key("experimental_realtime_webrtc_call_base_url"));
    assert_eq!(doc["forced_login_method"].as_str(), Some("chatgpt"));
}

#[test]
fn codex_chatgpt_voice_reinstall_moves_generated_url_without_changing_overrides() {
    for explicit in [false, true] {
        let dir = tempdir().unwrap();
        let _home = HomeScope::enter(dir.path());
        let path = dir.path().join(".codex/config.toml");
        fs::create_dir_all(path.parent().unwrap()).unwrap();
        let original = if explicit {
            "forced_login_method = \"chatgpt\"\nexperimental_realtime_webrtc_call_base_url = \"https://voice.example/backend-api/codex\"\n"
        } else {
            "forced_login_method = \"chatgpt\"\n"
        };
        fs::write(&path, original).unwrap();
        install_codex_config(&path, DEFAULT_URL).unwrap();
        let next_gateway = "http://127.0.0.1:47999";
        install_codex_config(&path, next_gateway).unwrap();
        let doc = fs::read_to_string(&path)
            .unwrap()
            .parse::<DocumentMut>()
            .unwrap();
        let expected = if explicit {
            "https://voice.example/backend-api/codex"
        } else {
            "http://127.0.0.1:47999/backend-api/codex"
        };
        assert_eq!(
            doc["experimental_realtime_webrtc_call_base_url"].as_str(),
            Some(expected)
        );
        let backup = fs::read_to_string(backup_path(&path))
            .unwrap()
            .parse::<DocumentMut>()
            .unwrap();
        assert_eq!(
            backup
                .get("experimental_realtime_webrtc_call_base_url")
                .and_then(Item::as_str),
            explicit.then_some(expected)
        );
        uninstall_codex_config(&path, next_gateway, false).unwrap();
        let restored = fs::read_to_string(&path)
            .unwrap()
            .parse::<DocumentMut>()
            .unwrap();
        assert_eq!(
            restored
                .get("experimental_realtime_webrtc_call_base_url")
                .and_then(Item::as_str),
            explicit.then_some(expected)
        );
    }
}

#[test]
fn transparent_codex_voice_tracks_gateway_and_preserves_explicit_urls() {
    use crate::agents::codex::host::transparent_realtime_call_url;
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let path = dir.path().join(".codex/config.toml");
    fs::create_dir_all(path.parent().unwrap()).unwrap();
    let temporary_gateway = "http://127.0.0.1:47999";
    let expected = Some("http://127.0.0.1:47999/backend-api/codex".to_string());
    fs::write(&path, "forced_login_method = \"chatgpt\"\n").unwrap();
    let empty = DocumentMut::new();
    assert_eq!(
        transparent_realtime_call_url(temporary_gateway, None, &empty).unwrap(),
        expected
    );
    install_codex_config(&path, DEFAULT_URL).unwrap();
    let saved = fs::read(&path).unwrap();
    assert_eq!(
        transparent_realtime_call_url(temporary_gateway, None, &empty).unwrap(),
        expected
    );
    assert_eq!(fs::read(&path).unwrap(), saved);
    let api = "forced_login_method = \"api\""
        .parse::<DocumentMut>()
        .unwrap();
    assert_eq!(
        transparent_realtime_call_url(temporary_gateway, None, &api).unwrap(),
        Some("http://127.0.0.1:47999/v1".to_string())
    );
    let cli = "experimental_realtime_webrtc_call_base_url = \"https://voice.example/custom\""
        .parse::<DocumentMut>()
        .unwrap();
    assert_eq!(
        transparent_realtime_call_url(temporary_gateway, None, &cli).unwrap(),
        None
    );
    let mut doc = fs::read_to_string(&path)
        .unwrap()
        .parse::<DocumentMut>()
        .unwrap();
    doc["experimental_realtime_webrtc_call_base_url"] =
        toml_edit::value("https://voice.example/custom");
    fs::write(&path, doc.to_string()).unwrap();
    assert_eq!(
        transparent_realtime_call_url(temporary_gateway, None, &empty).unwrap(),
        None
    );
    fs::write(
        &path,
        "forced_login_method = \"api\"\n[profiles.voice]\nforced_login_method = \"chatgpt\"\n",
    )
    .unwrap();
    assert_eq!(
        transparent_realtime_call_url(temporary_gateway, Some("voice"), &empty).unwrap(),
        expected
    );
    fs::write(&path, "forced_login_method = \"chatgpt\"\n[profiles.voice]\nexperimental_realtime_webrtc_call_base_url = \"https://voice.example/custom\"\n").unwrap();
    assert_eq!(
        transparent_realtime_call_url(temporary_gateway, Some("voice"), &empty).unwrap(),
        None
    );
    fs::write(&path, "forced_login_method = \"api\"\n").unwrap();
    assert_eq!(
        transparent_realtime_call_url(temporary_gateway, None, &empty).unwrap(),
        None
    );
}

#[test]
fn claude_provider_routing_follows_claude_config_dir() {
    let dir = tempdir().unwrap();
    let _home = HomeScope::enter(dir.path());
    let config_dir = dir.path().join("custom-claude");
    fs::create_dir_all(&config_dir).unwrap();
    let _config = EnvVarGuard::set_path("CLAUDE_CONFIG_DIR", &config_dir);

    enable_claude_provider(DEFAULT_URL).unwrap();

    let active = config_dir.join("settings.json");
    let ignored = dir.path().join(".claude").join("settings.json");
    assert!(
        active.exists(),
        "routing was written to {} instead of the settings file Claude Code reads at {}",
        ignored.display(),
        active.display()
    );
    let updated: Value = serde_json::from_str(&fs::read_to_string(&active).unwrap()).unwrap();
    assert_eq!(
        json_env_string(&updated, "ANTHROPIC_BASE_URL"),
        Some(DEFAULT_URL)
    );
    assert!(!ignored.exists());
    assert_eq!(claude_settings_base_url().as_deref(), Some(DEFAULT_URL));
}
