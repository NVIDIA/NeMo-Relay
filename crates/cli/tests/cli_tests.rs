// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! CLI-level gateway coverage tests.

use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, ExitStatus, Output, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use base64::Engine;
use ring::hmac;
use ring::rand::SystemRandom;
use ring::signature::{Ed25519KeyPair, KeyPair};
use sha2::{Digest, Sha256};

fn gateway_bin() -> &'static str {
    env!("CARGO_BIN_EXE_nemo-relay")
}

// Exclude first-load overhead of the newly linked test binary from hook timing assertions.
fn warm_gateway_binary() {
    let output = Command::new(gateway_bin())
        .arg("--version")
        .output()
        .unwrap();
    assert!(output.status.success());
}

const ACTIVE_GENERATION_TOKEN: &str = "active-generation";
const BOOTSTRAP_PROTOCOL_VERSION: u64 = 4;
const CHILD_PROCESS_TIMEOUT_SECONDS: u64 = 5;
const SIDECAR_PUBLICATION_TIMEOUT: Duration = Duration::from_secs(5);
const GATEWAY_READINESS_TIMEOUT: Duration = Duration::from_secs(15);

struct ImplicitConfigEnvScope(Option<std::ffi::OsString>);

impl ImplicitConfigEnvScope {
    fn without_test_hook() -> Self {
        let previous = std::env::var_os("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG");
        // SAFETY: Nextest runs this integration test in its own process, and Drop restores the
        // inherited value before the test exits.
        unsafe { std::env::remove_var("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG") };
        Self(previous)
    }
}

impl Drop for ImplicitConfigEnvScope {
    fn drop(&mut self) {
        // SAFETY: see ImplicitConfigEnvScope::without_test_hook.
        unsafe {
            match self.0.take() {
                Some(value) => std::env::set_var("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", value),
                None => std::env::remove_var("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG"),
            }
        }
    }
}

fn write_active_generation(temp: &std::path::Path) -> std::path::PathBuf {
    let generation = temp.join("plugin/.nemo-relay-generation");
    std::fs::create_dir_all(generation.parent().unwrap()).unwrap();
    std::fs::write(&generation, format!("{ACTIVE_GENERATION_TOKEN}\n")).unwrap();
    generation
}

fn toml_basic_string(value: &str) -> String {
    let escaped = value
        .chars()
        .map(|character| match character {
            '\\' => "\\\\".to_string(),
            '"' => "\\\"".to_string(),
            '\n' => "\\n".to_string(),
            '\t' => "\\t".to_string(),
            '\r' => "\\r".to_string(),
            '\u{08}' => "\\b".to_string(),
            '\u{0c}' => "\\f".to_string(),
            '\u{00}'..='\u{1f}' | '\u{7f}' => {
                format!("\\u{:04X}", character as u32)
            }
            character => character.to_string(),
        })
        .collect::<String>();
    format!("\"{escaped}\"")
}

fn write_jsonl_logging_config(temp: &Path) -> (std::path::PathBuf, std::path::PathBuf) {
    write_jsonl_logging_config_at_level(temp, "info")
}

fn write_debug_jsonl_logging_config(temp: &Path) -> (std::path::PathBuf, std::path::PathBuf) {
    write_jsonl_logging_config_at_level(temp, "debug")
}

fn write_jsonl_logging_config_at_level(
    temp: &Path,
    level: &str,
) -> (std::path::PathBuf, std::path::PathBuf) {
    let config_path = temp.join("logging.toml");
    let log_path = temp.join("operational.jsonl");
    std::fs::write(
        &config_path,
        format!(
            r#"[logging]
level = "{level}"
stderr_format = "jsonl"

[[logging.sinks]]
path = {}
level = "{level}"
format = "jsonl"
queue_capacity = 64
"#,
            toml_basic_string(log_path.to_string_lossy().as_ref())
        ),
    )
    .unwrap();
    (config_path, log_path)
}

fn read_jsonl_records(path: &Path) -> Vec<serde_json::Value> {
    std::fs::read_to_string(path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect()
}

fn read_jsonl_event(path: &Path, event: &str) -> serde_json::Value {
    read_jsonl_records(path)
        .into_iter()
        .find(|record| record["event"] == event)
        .unwrap_or_else(|| panic!("missing {event} record in {}", path.display()))
}

fn wait_for_jsonl_event(path: &Path, event: &str, timeout: Duration) -> serde_json::Value {
    let deadline = Instant::now() + timeout;
    loop {
        if let Ok(contents) = std::fs::read_to_string(path)
            && let Some(record) = contents
                .lines()
                .filter_map(|line| serde_json::from_str(line).ok())
                .find(|record: &serde_json::Value| record["event"] == event)
        {
            return record;
        }
        if Instant::now() >= deadline {
            panic!("timed out waiting for {event} record in {}", path.display());
        }
        thread::sleep(Duration::from_millis(10));
    }
}

fn write_dynamic_plugin_manifest(dir: &std::path::Path, plugin_id: &str) {
    write_dynamic_plugin_manifest_with_options(dir, plugin_id, &["plugin_worker"], None);
}

fn approve_plugin_fixture(root: &Path, dir: &Path, id: &str) {
    let manifest: toml::Table = std::fs::read_to_string(dir.join("relay-plugin.toml"))
        .unwrap()
        .parse()
        .unwrap();
    let digest = manifest["integrity"]["sha256"].as_str().unwrap();
    let config = root.join("xdg/nemo-relay");
    std::fs::create_dir_all(&config).unwrap();
    std::fs::write(
        config.join("plugins.toml"),
        format!("[plugins.policy.overrides.{id:?}]\nattestation = \"integrity_only\"\nartifact_sha256 = {digest:?}\n"),
    )
    .unwrap();
}

fn clear_fixture_plugin_approval(root: &Path) {
    let path = root.join("xdg/nemo-relay/plugins.toml");
    let mut config: toml::Table = std::fs::read_to_string(&path).unwrap().parse().unwrap();
    config
        .get_mut("plugins")
        .unwrap()
        .as_table_mut()
        .unwrap()
        .remove("policy");
    std::fs::write(path, toml::to_string(&config).unwrap()).unwrap();
}

fn write_dynamic_plugin_manifest_with_options(
    dir: &std::path::Path,
    plugin_id: &str,
    capabilities: &[&str],
    signature_ref: Option<&str>,
) {
    std::fs::create_dir_all(dir).unwrap();
    let artifact_body = format!("def register():\n    return {plugin_id:?}\n");
    std::fs::write(dir.join("plugin.py"), &artifact_body).unwrap();
    let digest = format!(
        "sha256:{}",
        Sha256::digest(artifact_body.as_bytes())
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    );
    let capabilities = capabilities
        .iter()
        .map(|capability| toml_basic_string(capability))
        .collect::<Vec<_>>()
        .join(", ");
    let signature_line = signature_ref
        .map(|signature_ref| format!("signature = {}\n", toml_basic_string(signature_ref)))
        .unwrap_or_default();
    std::fs::write(
        dir.join("relay-plugin.toml"),
        format!(
            r#"manifest_version = 1

[plugin]
id = {plugin_id}
kind = "worker"

[compat]
relay = ">=1.1.0,<2.0"
worker_protocol = "nvidia.nemo.relay.worker.v1"

[defaults]
enabled = false

[capabilities]
items = [{capabilities}]

[source]
artifact = "plugin.py"

[integrity]
sha256 = {digest}
{signature_line}

[load]
runtime = "command"
entrypoint = "plugin.py"
"#,
            capabilities = capabilities,
            signature_line = signature_line,
            digest = toml_basic_string(&digest),
            plugin_id = toml_basic_string(plugin_id),
        ),
    )
    .unwrap();
}

fn write_native_dynamic_plugin_manifest(dir: &Path, plugin_id: &str, api: &str) {
    std::fs::create_dir_all(dir).unwrap();
    let artifact = b"validation-only native plugin fixture";
    std::fs::write(dir.join("plugin.so"), artifact).unwrap();
    std::fs::write(
        dir.join("relay-plugin.toml"),
        format!(
            r#"manifest_version = 1
[plugin]
id = {plugin_id:?}
kind = "rust_dynamic"
[compat]
relay = ">=1.1.0,<2.0"
native_api = {api:?}
[defaults]
enabled = false
[capabilities]
items = ["plugin_native", "config_schema"]
[source]
artifact = "plugin.so"
[integrity]
sha256 = "sha256:{digest}"
[load]
library = "plugin.so"
[config_schema]
path = "config.schema.json"
"#,
            digest = Sha256::digest(artifact)
                .iter()
                .map(|byte| format!("{byte:02x}"))
                .collect::<String>(),
        ),
    )
    .unwrap();
    std::fs::write(
        dir.join("config.schema.json"),
        r#"{"$schema":"http://json-schema.org/draft-07/schema#","type":"object"}"#,
    )
    .unwrap();
}

fn write_python_dynamic_plugin_manifest(dir: &std::path::Path, plugin_id: &str) {
    std::fs::create_dir_all(dir).unwrap();
    let artifact_body = "def main():\n    return None\n";
    std::fs::write(dir.join("plugin.py"), artifact_body).unwrap();
    let digest = format!(
        "sha256:{}",
        Sha256::digest(artifact_body.as_bytes())
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    );
    std::fs::write(
        dir.join("relay-plugin.toml"),
        format!(
            r#"manifest_version = 1

[plugin]
id = {plugin_id}
kind = "worker"

[compat]
relay = ">=1.1.0,<2.0"
worker_protocol = "nvidia.nemo.relay.worker.v1"

[defaults]
enabled = false

[capabilities]
items = ["plugin_worker"]

[source]
manifest_root = "."
artifact = "plugin.py"

[integrity]
sha256 = {digest}

[load]
runtime = "python"
entrypoint = "plugin:main"
"#,
            plugin_id = toml_basic_string(plugin_id),
            digest = toml_basic_string(&digest),
        ),
    )
    .unwrap();
}

fn write_detached_ed25519_signature(dir: &std::path::Path, signature_name: &str) -> String {
    std::fs::create_dir_all(dir).unwrap();
    let artifact = std::fs::read(dir.join("plugin.py")).unwrap();
    let pkcs8 =
        Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).expect("generate ed25519 keypair");
    let key_pair = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).expect("parse ed25519 keypair");
    let signature = key_pair.sign(&artifact);
    let signature_text = format!(
        "ed25519:{}\n",
        base64::engine::general_purpose::STANDARD.encode(signature.as_ref())
    );
    std::fs::write(dir.join(signature_name), signature_text).unwrap();
    format!(
        "ed25519:{}",
        base64::engine::general_purpose::STANDARD.encode(key_pair.public_key().as_ref())
    )
}

fn generate_ed25519_public_key() -> String {
    let pkcs8 =
        Ed25519KeyPair::generate_pkcs8(&SystemRandom::new()).expect("generate ed25519 keypair");
    let key_pair = Ed25519KeyPair::from_pkcs8(pkcs8.as_ref()).expect("parse ed25519 keypair");
    format!(
        "ed25519:{}",
        base64::engine::general_purpose::STANDARD.encode(key_pair.public_key().as_ref())
    )
}

#[test]
fn toml_basic_string_escapes_toml_control_characters() {
    assert_eq!(
        toml_basic_string("a\\b\"c\nd\te\rf\u{08}g\u{0c}h\u{01}\u{7f}"),
        "\"a\\\\b\\\"c\\nd\\te\\rf\\bg\\fh\\u0001\\u007F\""
    );
}

#[test]
fn cli_help_exits_successfully() {
    let output = Command::new(gateway_bin()).arg("--help").output().unwrap();

    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("Coding-agent gateway"));
    assert!(!String::from_utf8_lossy(&output.stdout).contains("plugin-config"));
}

#[test]
fn cli_version_exits_successfully() {
    let output = Command::new(gateway_bin())
        .arg("--version")
        .output()
        .unwrap();

    assert!(output.status.success());
    assert!(String::from_utf8_lossy(&output.stdout).contains("nemo-relay "));
}

#[test]
fn cli_jsonl_logging_records_successful_command_lifecycle_without_leaking_secrets() {
    let temp = tempfile::tempdir().unwrap();
    let (config_path, log_path) = write_jsonl_logging_config(temp.path());
    let secret = "NEMO_RELAY_SECRET_SENTINEL_7a91";
    let output = Command::new(gateway_bin())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .env("NEMO_RELAY_TEST_SECRET", secret)
        .args(["--log-config-path"])
        .arg(&config_path)
        .args(["agents", "--json"])
        .output()
        .unwrap();

    assert!(output.status.success());
    serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap();
    let contents = std::fs::read_to_string(&log_path).unwrap();
    assert!(!contents.contains(secret));
    let records = read_jsonl_records(&log_path);
    for event in [
        "logging_initialized",
        "command_started",
        "diagnostics_completed",
        "command_completed",
        "logging_shutdown_started",
    ] {
        assert!(
            records.iter().any(|record| record["event"] == event),
            "missing {event}: {records:?}"
        );
    }
    let positions = [
        "logging_initialized",
        "command_started",
        "diagnostics_completed",
        "command_completed",
        "logging_shutdown_started",
    ]
    .map(|event| {
        records
            .iter()
            .position(|record| record["event"] == event)
            .expect("lifecycle event was asserted above")
    });
    assert!(
        positions.windows(2).all(|pair| pair[0] < pair[1]),
        "unexpected successful command lifecycle order: {records:?}"
    );
    assert!(
        records
            .iter()
            .all(|record| { record["level"] != "debug" && record["level"] != "trace" })
    );
}

#[test]
fn cli_logging_environment_overrides_keep_configured_file_output() {
    let temp = tempfile::tempdir().unwrap();
    let (config_path, log_path) = write_debug_jsonl_logging_config(temp.path());
    let output = Command::new(gateway_bin())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .env("NEMO_RELAY_LOG", "info")
        .env("NEMO_RELAY_LOG_STDERR_FORMAT", "jsonl")
        .env("NEMO_RELAY_LOG_STDERR", "false")
        .env_remove("NEMO_RELAY_LOG_CONFIG_PATH")
        .arg("--config")
        .arg(&config_path)
        .args(["agents", "--json"])
        .output()
        .unwrap();

    assert!(output.status.success(), "{:?}", output);
    assert!(output.stderr.is_empty());
    let records = read_jsonl_records(&log_path);
    assert!(
        records
            .iter()
            .any(|record| record["event"] == "command_started")
    );
    assert!(
        records
            .iter()
            .any(|record| record["event"] == "command_completed")
    );
    assert!(
        records
            .iter()
            .all(|record| record["level"] != "debug" && record["level"] != "trace")
    );
}

#[test]
fn cli_explicit_logging_ignores_project_path_alias() {
    let temp = tempfile::tempdir().unwrap();
    let cwd = temp.path().join("workspace");
    let project_config = cwd.join(".nemo-relay/config.toml");
    let explicit_config = temp.path().join("explicit/config.toml");
    std::fs::create_dir_all(project_config.parent().unwrap()).unwrap();
    std::fs::create_dir_all(explicit_config.parent().unwrap()).unwrap();
    std::fs::write(
        &explicit_config,
        r#"
[[logging.sinks]]
path = "relay.log"
level = "debug"
queue_capacity = 64
"#,
    )
    .unwrap();
    std::fs::write(
        &project_config,
        r#"
[[logging.sinks]]
path = "./relay.log"
level = "info"
format = "jsonl"
"#,
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args([
            "--config",
            explicit_config.to_str().unwrap(),
            "agents",
            "--json",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "layered aliases should initialize one logging sink: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap();
    assert!(!String::from_utf8_lossy(&output.stderr).contains("duplicate logging sink path"));
}

#[test]
fn cli_logs_final_failure_before_shutdown_and_preserves_user_error() {
    let temp = tempfile::tempdir().unwrap();
    let (config_path, log_path) = write_jsonl_logging_config(temp.path());
    let secret = "NEMO_RELAY_ARGV_SECRET_SENTINEL_2c48";
    let catalog = temp.path().join(format!("{secret}.json"));
    std::fs::write(&catalog, format!(r#"{{"secret":"{secret}"}}"#)).unwrap();
    let output = Command::new(gateway_bin())
        .args(["--log-config-path"])
        .arg(&config_path)
        .args(["model-pricing", "validate"])
        .arg(&catalog)
        .output()
        .unwrap();

    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("invalid model pricing catalog"));
    let contents = std::fs::read_to_string(&log_path).unwrap();
    assert!(!contents.contains(secret));
    let records = read_jsonl_records(&log_path);
    let failed = records
        .iter()
        .position(|record| record["event"] == "command_failed")
        .expect("command_failed record");
    let shutdown = records
        .iter()
        .position(|record| record["event"] == "logging_shutdown_started")
        .expect("logging_shutdown_started record");
    assert!(failed < shutdown);
    assert_eq!(records[failed]["target"], "nemo_relay.cli");
    assert_eq!(records[failed]["level"], "error");
    assert_eq!(records[failed]["fields"]["command"], "model_pricing");
}

#[test]
fn managed_mcp_launch_removes_unresolved_environment_placeholders_before_cli_parsing() {
    let output = Command::new(gateway_bin())
        .env("NEMO_RELAY_MCP_GENERATION_FILE", "/tmp/managed-generation")
        .env("NEMO_RELAY_MCP_GENERATION", "managed-token")
        .env(
            "NEMO_RELAY_MAX_HOOK_PAYLOAD_BYTES",
            "${NEMO_RELAY_MAX_HOOK_PAYLOAD_BYTES}",
        )
        .env(
            "NEMO_RELAY_MAX_PASSTHROUGH_BODY_BYTES",
            "${NEMO_RELAY_MAX_PASSTHROUGH_BODY_BYTES}",
        )
        .args(["agents", "--json"])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap();
}

#[test]
fn ordinary_cli_launch_does_not_hide_invalid_environment_values() {
    let output = Command::new(gateway_bin())
        .env_remove("NEMO_RELAY_MCP_GENERATION_FILE")
        .env_remove("NEMO_RELAY_MCP_GENERATION")
        .env(
            "NEMO_RELAY_MAX_HOOK_PAYLOAD_BYTES",
            "${NEMO_RELAY_MAX_HOOK_PAYLOAD_BYTES}",
        )
        .args(["agents", "--json"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("invalid digit found in string"));
}

#[test]
fn managed_mcp_launch_rejects_unresolved_generation_placeholders() {
    let output = Command::new(gateway_bin())
        .env(
            "NEMO_RELAY_MCP_GENERATION_FILE",
            "${NEMO_RELAY_MCP_GENERATION_FILE}",
        )
        .env("NEMO_RELAY_MCP_GENERATION", "${NEMO_RELAY_MCP_GENERATION}")
        .arg("mcp")
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("generation"), "{stderr}");
}

#[test]
fn cli_mcp_help_describes_lifecycle_bound_native_gateway() {
    let output = Command::new(gateway_bin())
        .args(["mcp", "--help"])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Multiple MCP clients share the gateway"));
    assert!(stdout.contains("127.0.0.1:47632"));
}

#[test]
fn cli_gateway_start_and_stop_control_the_same_process() {
    for force in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = probe.local_addr().unwrap();
        drop(probe);

        let mut gateway = ChildGuard::new(
            Command::new(gateway_bin())
                .args(["--bind", &address.to_string(), "gateway", "start"])
                .env("HOME", temp.path())
                .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
                .env("TMPDIR", temp.path())
                .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap(),
        );
        wait_for_port_open(address);

        let mut stop = Command::new(gateway_bin());
        stop.args(["--bind", &address.to_string(), "gateway", "stop"])
            .env("HOME", temp.path())
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .env("TMPDIR", temp.path())
            .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1");
        if force {
            stop.arg("--force");
        }
        let output = stop.output().unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim_end(),
            format!(
                "Gateway process {} stopped listening at {address}.",
                gateway.child_mut().id()
            ),
            "force={force}"
        );

        let _ = gateway.wait();
        assert!(TcpStream::connect(address).is_err());
    }
}

#[test]
fn cli_gateway_stop_succeeds_when_its_output_streams_are_closed() {
    for stderr_closed in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = probe.local_addr().unwrap();
        drop(probe);
        let relay = |subcommand: &str| {
            let mut command = Command::new(gateway_bin());
            command
                .args(["--bind", &address.to_string(), "gateway", subcommand])
                .env("HOME", temp.path())
                .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
                .env("TMPDIR", temp.path())
                .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1");
            command
        };

        let gateway = ChildGuard::new(
            relay("start")
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .spawn()
                .unwrap(),
        );
        wait_for_port_open(address);

        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);
        let mut stop = relay("stop");
        stop.stdout(writer.try_clone().unwrap());
        if stderr_closed {
            stop.stderr(writer);
        }
        let output = stop.output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            output.status.success(),
            "stderr_closed={stderr_closed}: {stderr}"
        );
        if !stderr_closed {
            assert!(
                stderr.contains("failed to write the gateway stop result to stdout"),
                "{stderr}"
            );
        }

        let _ = gateway.wait();
        assert!(TcpStream::connect(address).is_err());
    }
}

#[cfg(feature = "__test-cli-port-override")]
fn gateway_stop_commands(
    home: &Path,
) -> (SocketAddr, SocketAddr, impl Fn(&[&str]) -> Command + '_) {
    let default = TcpListener::bind("127.0.0.1:0").unwrap();
    let managed = TcpListener::bind("127.0.0.1:0").unwrap();
    let default = default.local_addr().unwrap();
    let managed = managed.local_addr().unwrap();
    let relay = move |arguments: &[&str]| {
        let mut command = Command::new(gateway_bin());
        command
            .args(arguments)
            .env_remove("NEMO_RELAY_GATEWAY_BIND")
            .env(
                "NEMO_RELAY_TEST_GATEWAY_STOP_DEFAULT_BIND",
                default.to_string(),
            )
            .env("NEMO_RELAY_TEST_GATEWAY_BIND", managed.to_string())
            .env("HOME", home)
            .env("USERPROFILE", home)
            .env("XDG_CONFIG_HOME", home.join("xdg"))
            .env("TMPDIR", home)
            .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1");
        command
    };
    (default, managed, relay)
}

#[cfg(feature = "__test-cli-port-override")]
fn start_listener(mut command: Command, bind: SocketAddr) -> ChildGuard {
    let child = ChildGuard::new(
        command
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    wait_for_port_open(bind);
    child
}

#[cfg(feature = "__test-cli-port-override")]
fn spawn_until_marker(command: &mut Command, marker: &Path) -> ChildGuard {
    let mut child = ChildGuard::new(
        command
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    let deadline = Instant::now() + Duration::from_secs(15);
    while !marker.exists() {
        assert!(
            child.child_mut().try_wait().unwrap().is_none(),
            "{command:?} exited early"
        );
        assert!(
            Instant::now() < deadline,
            "timed out waiting for {marker:?}"
        );
        thread::sleep(Duration::from_millis(10));
    }
    assert!(child.child_mut().try_wait().unwrap().is_none());
    child
}

#[cfg(feature = "__test-cli-port-override")]
#[test]
fn cli_gateway_stop_refuses_a_daemon_at_the_managed_address() {
    let temp = tempfile::tempdir().unwrap();
    let (default, managed, relay) = gateway_stop_commands(temp.path());
    let _daemon = start_listener(
        relay(&[
            "daemon",
            "--port",
            &managed.port().to_string(),
            "--pass-through",
        ]),
        managed,
    );
    assert_eq!(relay_health(managed)["service"], "nemo-relay-daemon");

    let output = relay(&["gateway", "stop", "--force"]).output().unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!output.status.success(), "{output:?}");
    assert!(stderr.contains(&managed.to_string()), "{stderr}");
    assert!(!stderr.contains("gateway stop"));
    assert_eq!(relay_health(managed)["service"], "nemo-relay-daemon");

    let gateway = start_listener(
        relay(&["--bind", &default.to_string(), "gateway", "start"]),
        default,
    );
    let output = relay(&["gateway", "stop"]).output().unwrap();
    assert!(output.status.success(), "{output:?}");
    assert!(String::from_utf8_lossy(&output.stdout).contains(&default.to_string()));
    assert!(!String::from_utf8_lossy(&output.stderr).contains("gateway stop"));
    let _ = gateway.wait();
    assert_eq!(relay_health(managed)["service"], "nemo-relay-daemon");
}

#[cfg(all(unix, feature = "__test-cli-port-override"))]
#[test]
fn cli_gateway_stop_reports_a_transparent_gateway_without_interrupting_the_agent() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().unwrap();
    let (_, _, relay) = gateway_stop_commands(temp.path());
    let agent = temp.path().join("claude");
    let address = temp.path().join("address");
    std::fs::write(
        &agent,
        r#"#!/bin/sh
if [ "$1" = "--version" ]; then echo '2.1.121 (Claude Code)'; exit 0; fi
echo "$ANTHROPIC_BASE_URL" > "$ADDRESS.tmp"
mv "$ADDRESS.tmp" "$ADDRESS"
read -r line
"#,
    )
    .unwrap();
    std::fs::set_permissions(&agent, std::fs::Permissions::from_mode(0o755)).unwrap();
    let mut wrapper = spawn_until_marker(
        relay(&["run", "--"])
            .arg(agent)
            .env("ADDRESS", &address)
            .stdin(Stdio::piped()),
        &address,
    );
    let url = std::fs::read_to_string(address).unwrap();
    let bind = url.trim().strip_prefix("http://").unwrap();
    // Simulate the OS assigning the managed port to the wrapper's ephemeral listener.
    let output = relay(&["gateway", "stop", "--force"])
        .env("NEMO_RELAY_TEST_GATEWAY_BIND", bind)
        .output()
        .unwrap();
    assert!(output.status.success(), "{output:?}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("transparent gateway") && stdout.contains(bind),
        "{stdout}"
    );
    assert!(!stdout.contains("gateway stop"));
    assert!(wrapper.child_mut().try_wait().unwrap().is_none());
    assert_eq!(relay_health(bind.parse().unwrap())["transparent"], true);
    writeln!(wrapper.child_mut().stdin.take().unwrap(), "finish").unwrap();
    assert!(wrapper.wait().success());
}

#[cfg(feature = "__test-cli-port-override")]
#[test]
fn cli_gateway_stop_and_start_wait_for_the_lifecycle_lock() {
    let temp = tempfile::tempdir().unwrap();
    let (default, _, relay) = gateway_stop_commands(temp.path());
    let locks = temp.path().join(".nemo-relay/locks");
    std::fs::create_dir_all(&locks).unwrap();
    let lock = std::fs::File::create(locks.join("gateway-lifecycle.lock")).unwrap();

    // Both commands must wait on the same lock even with different config roots.
    let wait_for_contention = |args: &[&str], root: &str| {
        fs2::FileExt::lock_exclusive(&lock).unwrap();
        let marker = temp.path().join(format!("{root}.waiting"));
        spawn_until_marker(
            relay(args)
                .env("XDG_CONFIG_HOME", temp.path().join(root))
                .env("NEMO_RELAY_TEST_GATEWAY_LOCK_WAITING", &marker),
            &marker,
        )
    };
    let mut gateway = wait_for_contention(
        &["--bind", &default.to_string(), "gateway", "start"],
        "start",
    );
    assert!(TcpStream::connect(default).is_err());
    fs2::FileExt::unlock(&lock).unwrap();
    wait_for_port_open(default);
    assert_eq!(relay_health(default)["service"], "nemo-relay");

    let stop = wait_for_contention(&["gateway", "stop"], "stop");
    assert!(gateway.child_mut().try_wait().unwrap().is_none());
    assert_eq!(relay_health(default)["service"], "nemo-relay");
    fs2::FileExt::unlock(&lock).unwrap();
    assert!(stop.wait().success());
    let _ = gateway.wait();
    assert!(TcpStream::connect(default).is_err());
}

#[cfg(feature = "__test-cli-port-override")]
#[test]
fn cli_gateway_stop_selects_only_a_unique_default_or_persistent_gateway() {
    let temp = tempfile::tempdir().unwrap();
    let (default_address, persistent_address, relay) = gateway_stop_commands(temp.path());
    let start = |address: SocketAddr| {
        start_listener(
            relay(&["--bind", &address.to_string(), "gateway", "start"]),
            address,
        )
    };
    let stop = |arguments: &[&str]| {
        let output = relay(arguments).output().unwrap();
        assert!(output.status.success(), "{output:?}");
        String::from_utf8(output.stdout)
            .unwrap()
            .trim_end()
            .to_owned()
    };
    let assert_stopped = |args: &[&str], mut gateway: ChildGuard, bind: SocketAddr| {
        let pid = gateway.child_mut().id();
        assert_eq!(
            stop(args),
            format!("Gateway process {pid} stopped listening at {bind}.")
        );
        let _ = gateway.wait();
        assert!(TcpStream::connect(bind).is_err());
    };

    assert_eq!(
        stop(&["gateway", "stop"]),
        format!(
            "No gateway is listening at {default_address} or {persistent_address}. No process was stopped."
        )
    );

    let persistent = start(persistent_address);

    // Neither a competing start nor an automatic stop can proceed without the same lock.
    let lock = temp.path().join(".nemo-relay/locks/gateway-lifecycle.lock");
    std::fs::remove_file(&lock).unwrap();
    std::fs::create_dir(&lock).unwrap();
    let default_bind = default_address.to_string();
    for args in [
        &["gateway", "stop"][..],
        &["--bind", &default_bind, "gateway", "start"],
    ] {
        let child = relay(args).stderr(Stdio::piped()).spawn().unwrap();
        let output = wait_child_with_output_timeout(child, Duration::from_secs(10));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !output.status.success() && stderr.contains("gateway-lifecycle.lock"),
            "{stderr}"
        );
    }
    assert_eq!(
        stop(&["--bind", &default_address.to_string(), "gateway", "stop"]),
        format!("No gateway is listening at {default_address}. No process was stopped.")
    );
    assert!(TcpStream::connect(persistent_address).is_ok());
    std::fs::remove_dir(&lock).unwrap();
    assert_stopped(&["gateway", "stop"], persistent, persistent_address);

    let default = start(default_address);
    let persistent = start(persistent_address);
    let ambiguous = relay(&["gateway", "stop", "--force"]).output().unwrap();
    assert!(!ambiguous.status.success());
    let stderr = String::from_utf8_lossy(&ambiguous.stderr);
    for address in [default_address, persistent_address] {
        assert!(
            stderr.contains(&format!("nemo-relay --bind {address} gateway stop")),
            "{stderr}"
        );
        assert!(TcpStream::connect(address).is_ok());
    }
    assert_stopped(
        &["--bind", &persistent_address.to_string(), "gateway", "stop"],
        persistent,
        persistent_address,
    );
    assert_stopped(&["gateway", "stop"], default, default_address);
}

#[cfg(feature = "__test-cli-port-override")]
#[test]
fn cli_gateway_stop_rejects_an_invalid_default_endpoint_only_without_an_explicit_bind() {
    let temp = tempfile::tempdir().unwrap();
    let foreign = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = foreign.local_addr().unwrap();

    let (_, _, relay) = gateway_stop_commands(temp.path());
    for value in ["invalid", "0.0.0.0:4040", "127.0.0.1:0"] {
        let stop = |arguments: &[&str]| {
            let output = relay(arguments)
                .env("NEMO_RELAY_TEST_GATEWAY_STOP_DEFAULT_BIND", value)
                .output()
                .unwrap();
            assert!(!output.status.success(), "override={value}");
            String::from_utf8_lossy(&output.stderr).into_owned()
        };

        let rejected = stop(&["gateway", "stop"]);
        assert!(
            rejected.contains("NEMO_RELAY_TEST_GATEWAY_STOP_DEFAULT_BIND"),
            "override={value}: {rejected}"
        );

        let explicit = stop(&["--bind", &address.to_string(), "gateway", "stop"]);
        assert!(
            explicit.contains("refusing to stop non-Relay process")
                && explicit.contains(&address.to_string()),
            "override={value}: {explicit}"
        );
    }

    assert_eq!(foreign.local_addr().unwrap(), address);
}

#[test]
fn cli_gateway_start_honors_explicit_logging_without_config() {
    let temp = tempfile::tempdir().unwrap();
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = probe.local_addr().unwrap();
    drop(probe);

    let gateway = Command::new(gateway_bin())
        .args([
            "--bind",
            &address.to_string(),
            "--log-level",
            "info",
            "--log-stderr-format",
            "jsonl",
            "gateway",
            "start",
        ])
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("TMPDIR", temp.path())
        .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    wait_for_port_open(address);

    let output = Command::new(gateway_bin())
        .args(["--bind", &address.to_string(), "gateway", "stop"])
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("TMPDIR", temp.path())
        .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let output = wait_child_with_output(gateway);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("\"event\":\"command_started\""), "{stderr}");
}

#[test]
fn cli_gateway_logs_unmatched_routes_at_debug_level() {
    let temp = tempfile::tempdir().unwrap();
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = probe.local_addr().unwrap();
    drop(probe);

    let mut gateway = Command::new(gateway_bin())
        .args([
            "--bind",
            &address.to_string(),
            "--log-level",
            "debug",
            "--log-stderr-format",
            "jsonl",
            "gateway",
            "start",
        ])
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("TMPDIR", temp.path())
        .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let deadline = Instant::now() + Duration::from_secs(15);
    while TcpStream::connect(address).is_err() {
        if gateway.try_wait().unwrap().is_some() || Instant::now() >= deadline {
            let _ = gateway.kill();
            let output = gateway.wait_with_output().unwrap();
            panic!(
                "gateway did not start: {}",
                String::from_utf8_lossy(&output.stderr)
            );
        }
        thread::sleep(Duration::from_millis(20));
    }

    for (method, path, status) in [
        ("HEAD", "/", "404"),
        ("GET", "/", "404"),
        ("HEAD", "/v1", "404"),
        ("GET", "/v1", "404"),
        ("GET", "/unknown?token=query-secret", "404"),
        ("POST", "/healthz", "405"),
        ("GET", "/reset/reset-token-secret", "404"),
        (
            "GET",
            "/v1/nemo-relay/capability-secret/unknown?key=query-secret",
            "405",
        ),
        (
            "GET",
            "/v1/nemo-relay/capability-secret?key=query-secret",
            "404",
        ),
        ("GET", "/v1/nemo-relay//capability-secret/unknown", "405"),
        ("GET", "/V1/nemo-relay/capability-secret/unknown", "404"),
        ("GET", "/v1/NEMO-RELAY/capability-secret/unknown", "404"),
        ("GET", "/v1//nemo-relay/capability-secret/unknown", "404"),
        ("GET", "/v1/nemo%2Drelay/capability-secret/unknown", "404"),
        (
            "GET",
            "/%76%31/%6Eemo-relay/capability-secret/unknown",
            "404",
        ),
        ("GET", "/v1%2Fnemo-relay/capability-secret/unknown", "404"),
    ] {
        let mut stream = TcpStream::connect(address).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        write!(stream, "{method} {path} HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\nContent-Length: 0\r\nAuthorization: Bearer header-secret\r\n\r\n").unwrap();
        let mut response = String::new();
        stream.read_to_string(&mut response).unwrap();
        assert!(
            response.starts_with(&format!("HTTP/1.1 {status}")),
            "{method} {path}: {response}"
        );
    }

    let output = Command::new(gateway_bin())
        .args(["--bind", &address.to_string(), "gateway", "stop"])
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("TMPDIR", temp.path())
        .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let output = wait_child_with_output(gateway);
    let stderr = String::from_utf8_lossy(&output.stderr);
    let records: Vec<serde_json::Value> = stderr
        .lines()
        .filter_map(|line| serde_json::from_str(line).ok())
        .filter(|record: &serde_json::Value| record["event"] == "route_unmatched")
        .collect();
    assert_eq!(records.len(), 16, "{stderr}");
    for record in &records {
        assert_eq!(
            record["level"].as_str().unwrap().to_ascii_lowercase(),
            "debug"
        );
        assert_eq!(record["fields"]["boundary"], "gateway");
    }
    for record in &records[..7] {
        assert_eq!(record["fields"]["path"], "/<redacted>");
    }
    assert_eq!(records[0]["fields"]["method"], "HEAD");
    assert_eq!(records[5]["fields"]["method"], "POST");
    for record in &records[7..] {
        assert_eq!(record["fields"]["path"], "/v1/nemo-relay/<redacted>");
    }
    for secret in [
        "query-secret",
        "capability-secret",
        "header-secret",
        "reset-token-secret",
    ] {
        assert!(!stderr.contains(secret), "{stderr}");
    }
}

#[test]
fn cli_diagnostics_distinguishes_a_missing_gateway_from_a_foreign_http_listener() {
    let temp = tempfile::tempdir().unwrap();
    let config_home = temp.path().join("xdg");
    let inspect = |url: &str| {
        let output = Command::new(gateway_bin())
            .args(["diagnostics", "--gateway-url", url])
            .env("HOME", temp.path())
            .env("XDG_CONFIG_HOME", &config_home)
            .env("APPDATA", &config_home)
            .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(1));
        assert!(output.stdout.is_empty());
        String::from_utf8(output.stderr).unwrap()
    };
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);
    assert_eq!(
        inspect(&url).trim(),
        format!("launcher error: No NeMo Relay gateway is running at {url}")
    );

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = thread::spawn(move || {
        for path in ["/bootstrap/tunnel", "/healthz"] {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(5)))
                .unwrap();
            let request = read_http_request(&mut stream);
            assert!(request.starts_with(&format!("GET {path} HTTP/1.1")));
            assert!(!request.to_ascii_lowercase().contains("diagnostics-read:"));
            stream
                .write_all(b"HTTP/1.0 404 File not found\r\nContent-Length: 9\r\n\r\nNot found")
                .unwrap();
        }
    });
    assert_eq!(
        inspect(&url).trim(),
        format!(
            "launcher error: The program listening at {url} did not respond as a NeMo Relay gateway (HTTP 404)"
        )
    );
    server.join().unwrap();
    assert!(!config_home.join("nemo-relay").join("bootstrap").exists());
}

#[test]
fn cli_gateway_stop_refuses_a_foreign_loopback_listener() {
    let foreign = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = foreign.local_addr().unwrap();

    let output = Command::new(gateway_bin())
        .args(["--bind", &address.to_string(), "gateway", "stop"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("refusing to stop non-Relay process"));
    assert_eq!(foreign.local_addr().unwrap(), address);
}

#[test]
fn cli_mcp_starts_gateway_before_initialize_and_exits_cleanly() {
    let temp = tempfile::tempdir().unwrap();
    let mut child = Command::new(gateway_bin())
        .args(["--bind", "127.0.0.1:0", "mcp"])
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("XDG_RUNTIME_DIR", temp.path().join("runtime"))
        .env("TMPDIR", temp.path())
        .env("NEMO_RELAY_PLUGIN_IDLE_TIMEOUT_SECS", "30")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let owner = wait_for_owned_sidecar(temp.path(), None);
    let address = sidecar_address(temp.path());
    let mut stdin = child.stdin.take().unwrap();
    stdin
        .write_all(
            b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-06-18\"}}\n",
        )
        .unwrap();
    drop(stdin);

    let output = wait_child_with_output(child);

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let response = serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap();
    assert_eq!(response["id"], serde_json::json!(1));
    assert_eq!(
        response["result"]["serverInfo"]["name"],
        serde_json::json!("nemo-relay")
    );
    assert!(find_runtime_file(temp.path(), "gateway-sidecar.log").is_none());
    stop_owned_sidecar(&owner);
    wait_for_port_closed(address);
}

#[test]
fn cli_mcp_starts_gateway_even_when_stdio_closes_before_request() {
    let temp = tempfile::tempdir().unwrap();
    let mut child = Command::new(gateway_bin())
        .args(["--bind", "127.0.0.1:0", "mcp"])
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("XDG_RUNTIME_DIR", temp.path().join("runtime"))
        .env("TMPDIR", temp.path())
        .env("NEMO_RELAY_PLUGIN_IDLE_TIMEOUT_SECS", "30")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    drop(child.stdin.take());

    let output = wait_child_with_output(child);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
    assert!(find_runtime_file(temp.path(), "gateway-sidecar.log").is_none());
    let owner = wait_for_owned_sidecar(temp.path(), None);
    let address = sidecar_address(temp.path());
    stop_owned_sidecar(&owner);
    wait_for_port_closed(address);
}

#[test]
fn cli_mcp_rejects_an_unauthenticated_transparent_gateway() {
    let temp = tempfile::tempdir().unwrap();
    let body = format!(
        r#"{{"status":"ok","service":"nemo-relay","version":"{}","bootstrap_protocol":{},"instance_id":"transparent"}}"#,
        env!("CARGO_PKG_VERSION"),
        BOOTSTRAP_PROTOCOL_VERSION,
    );
    let (gateway_url, received) = spawn_single_request_server(200, &body);
    let mut child = Command::new(gateway_bin())
        .args(["--bind", "127.0.0.1:1", "mcp"])
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("XDG_RUNTIME_DIR", temp.path().join("runtime"))
        .env("TMPDIR", temp.path())
        .env("NEMO_RELAY_TRANSPARENT_RUN", "1")
        .env("NEMO_RELAY_GATEWAY_URL", &gateway_url)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(
            b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-06-18\"}}\n",
        )
        .unwrap();

    let output = wait_child_with_output(child);
    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("authenticated NeMo Relay gateway"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
    assert!(
        received
            .recv_timeout(Duration::from_secs(2))
            .unwrap()
            .starts_with("GET /healthz ")
    );
    assert!(find_runtime_file(temp.path(), "gateway-sidecar.log").is_none());
    assert!(find_runtime_file(temp.path(), "codex.owner.json").is_none());
}

fn start_mcp_client(temp: &std::path::Path, bind: SocketAddr) -> (Child, ChildStdin) {
    start_mcp_client_with_idle_timeout(temp, bind, "1")
}

fn start_mcp_client_with_idle_timeout(
    temp: &std::path::Path,
    bind: SocketAddr,
    idle_timeout_secs: &str,
) -> (Child, ChildStdin) {
    start_mcp_client_with_generation(temp, bind, idle_timeout_secs, None)
}

fn start_mcp_client_with_generation(
    temp: &std::path::Path,
    bind: SocketAddr,
    idle_timeout_secs: &str,
    generation: Option<&std::path::Path>,
) -> (Child, ChildStdin) {
    start_mcp_client_with_generation_and_logging(temp, bind, idle_timeout_secs, generation, None)
}

fn start_mcp_client_with_generation_and_logging(
    temp: &std::path::Path,
    bind: SocketAddr,
    idle_timeout_secs: &str,
    generation: Option<&std::path::Path>,
    logging_config: Option<&std::path::Path>,
) -> (Child, ChildStdin) {
    let mut command = Command::new(gateway_bin());
    command.arg("--bind").arg(bind.to_string());
    if let Some(logging_config) = logging_config {
        command.arg("--log-config-path").arg(logging_config);
    }
    command
        .arg("mcp")
        .env("HOME", temp)
        .env("XDG_CONFIG_HOME", temp.join("xdg"))
        .env("XDG_RUNTIME_DIR", temp.join("runtime"))
        .env("TMPDIR", temp)
        .env("NEMO_RELAY_PLUGIN_IDLE_TIMEOUT_SECS", idle_timeout_secs);
    if let Some(generation) = generation {
        let token = std::fs::read_to_string(generation).unwrap();
        command
            .env("NEMO_RELAY_MCP_GENERATION_FILE", generation)
            .env("NEMO_RELAY_MCP_GENERATION", token.trim());
    }
    initialize_mcp_client(command)
}

fn initialize_mcp_client(mut command: Command) -> (Child, ChildStdin) {
    let mut child = command
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let stdout = child.stdout.take().unwrap();
    stdin
        .write_all(
            b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-06-18\"}}\n",
        )
        .unwrap();
    let (response_tx, response_rx) = mpsc::channel();
    thread::spawn(move || {
        let mut response = String::new();
        let result = BufReader::new(stdout)
            .read_line(&mut response)
            .map(|_| response);
        let _ = response_tx.send(result);
    });
    let response = match response_rx.recv_timeout(Duration::from_secs(5)) {
        Ok(response) => response.unwrap(),
        Err(error) => {
            let _ = child.kill();
            let _ = child.wait();
            panic!("MCP initialization response timed out: {error}");
        }
    };
    let response: serde_json::Value = serde_json::from_str(&response).unwrap();
    assert_eq!(response["result"]["serverInfo"]["name"], "nemo-relay");
    (child, stdin)
}

#[test]
fn cli_hooks_and_mcp_share_the_same_persistent_identity_for_each_host() {
    for agent in ["codex", "claude"] {
        let temp = tempfile::tempdir().unwrap();
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = probe.local_addr().unwrap();
        drop(probe);
        let gateway_url = format!("http://{address}");
        let generation = write_active_generation(temp.path());
        let (mut mcp, mcp_stdin) = start_mcp_client_with_idle_timeout(temp.path(), address, "10");
        let owner = wait_for_owned_sidecar(temp.path(), None);
        assert_eq!(owner["url"], gateway_url);

        let mut hook = Command::new(gateway_bin())
            .args(["hook-forward", agent, "--gateway-url", &gateway_url])
            .arg("--generation-file")
            .arg(&generation)
            .arg("--generation-token")
            .arg(ACTIVE_GENERATION_TOKEN)
            .env("HOME", temp.path())
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .env("XDG_RUNTIME_DIR", temp.path().join("runtime"))
            .env("TMPDIR", temp.path())
            .env("NEMO_RELAY_PLUGIN_IDLE_TIMEOUT_SECS", "10")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        hook.stdin
            .take()
            .unwrap()
            .write_all(b"{\"session_id\":\"cold-hook\",\"hook_event_name\":\"SessionStart\"}")
            .unwrap();
        let hook_output = wait_child_with_output(hook);
        assert!(
            hook_output.status.success(),
            "{agent} hook failed: {}",
            String::from_utf8_lossy(&hook_output.stderr)
        );
        drop(mcp_stdin);
        assert!(wait_child(&mut mcp).success());
        stop_owned_sidecar(&owner);
        wait_for_port_closed(address);
    }
}

#[derive(Clone, Copy)]
enum FakeBootstrapProof {
    Missing,
    Wrong,
    Valid,
    ValidWithWrongUpgrade,
}

fn bootstrap_request_header<'a>(request: &'a str, name: &str) -> Option<&'a str> {
    request.lines().find_map(|line| {
        let (candidate, value) = line.split_once(':')?;
        candidate.eq_ignore_ascii_case(name).then(|| value.trim())
    })
}

fn fake_bootstrap_proof(key: &[u8], fingerprint: &str, nonce: &str) -> String {
    let key = hmac::Key::new(hmac::HMAC_SHA256, key);
    let mut context = hmac::Context::with_key(&key);
    context.update(b"nemo-relay/bootstrap-health/v2\0");
    context.update(fingerprint.as_bytes());
    context.update(&[0]);
    context.update(nonce.as_bytes());
    format!(
        "hmac-sha256:{}",
        context
            .sign()
            .as_ref()
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>()
    )
}

fn write_test_tls_identity(bootstrap_dir: &Path) -> Arc<rustls::ServerConfig> {
    let _ = rustls::crypto::ring::default_provider().install_default();
    let certified = rcgen::generate_simple_self_signed(vec!["localhost".into()]).unwrap();
    std::fs::create_dir_all(bootstrap_dir).unwrap();
    std::fs::write(
        bootstrap_dir.join("hook-tls-identity.json"),
        serde_json::to_vec(&serde_json::json!({
            "certificate_der": certified.cert.der().to_vec(),
            "private_key_der": certified.key_pair.serialize_der(),
        }))
        .unwrap(),
    )
    .unwrap();
    Arc::new(
        rustls::ServerConfig::builder()
            .with_no_client_auth()
            .with_single_cert(
                vec![certified.cert.der().clone()],
                rustls::pki_types::PrivateKeyDer::Pkcs8(
                    rustls::pki_types::PrivatePkcs8KeyDer::from(certified.key_pair.serialize_der()),
                ),
            )
            .unwrap(),
    )
}

fn run_fake_bootstrap_listener(proof: FakeBootstrapProof) -> (Output, Vec<String>) {
    run_fake_bootstrap_listener_with_options(proof, None, false, None, "SessionStart")
}

fn run_fake_bootstrap_listener_with_hook_delay(
    proof: FakeBootstrapProof,
    hook_delay: Option<Duration>,
) -> (Output, Vec<String>) {
    run_fake_bootstrap_listener_with_options(proof, hook_delay, false, None, "SessionStart")
}

fn run_forward_only_fake_bootstrap_listener(proof: FakeBootstrapProof) -> (Output, Vec<String>) {
    run_fake_bootstrap_listener_with_options(proof, None, true, None, "SessionStart")
}

fn run_fake_bootstrap_listener_with_options(
    proof: FakeBootstrapProof,
    hook_delay: Option<Duration>,
    forward_only: bool,
    startup_delay: Option<Duration>,
    event: &str,
) -> (Output, Vec<String>) {
    let temp = tempfile::tempdir().unwrap();
    let generation = write_active_generation(temp.path());
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let address = listener.local_addr().unwrap();
    let stopped = Arc::new(AtomicBool::new(false));
    let requests = Arc::new(Mutex::new(Vec::new()));
    let server_stopped = stopped.clone();
    let server_requests = requests.clone();
    let key_path = temp
        .path()
        .join("xdg")
        .join("nemo-relay")
        .join("bootstrap")
        .join("fingerprint-hmac.key");
    let tls = write_test_tls_identity(key_path.parent().unwrap());
    let startup_lock = startup_delay.map(|_| {
        let path = key_path
            .parent()
            .unwrap()
            .join(format!("gateway-127.0.0.1-{}.starting", address.port()));
        let file = std::fs::File::create(path).unwrap();
        fs2::FileExt::lock_exclusive(&file).unwrap();
        file
    });
    let server = thread::spawn(move || {
        let mut startup_lock = startup_lock;
        while !server_stopped.load(Ordering::Relaxed) {
            let (mut stream, _) = match listener.accept() {
                Ok(connection) => connection,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                    thread::sleep(Duration::from_millis(5));
                    continue;
                }
                Err(error) => panic!("fake bootstrap listener failed: {error}"),
            };
            stream.set_nonblocking(false).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            let request = read_http_request(&mut stream);
            server_requests.lock().unwrap().push(request.clone());
            if request.starts_with("GET /bootstrap/tunnel ")
                && let Some(lock) = startup_lock.take()
            {
                // With zero delay, finish startup before the client receives the refusal.
                let delay = startup_delay.unwrap();
                let hold = (!delay.is_zero()).then_some(lock);
                stream.write_all(b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").unwrap();
                drop(stream);
                thread::sleep(delay);
                drop(hold);
                continue;
            }
            if request.starts_with("GET /healthz ") {
                write_fake_bootstrap_health(&mut stream, &request, proof, &key_path);
                continue;
            }
            if request.starts_with("GET /bootstrap/tunnel ") {
                handle_fake_bootstrap_tunnel(
                    stream,
                    &request,
                    proof,
                    &key_path,
                    &tls,
                    &server_requests,
                    hook_delay,
                );
            } else {
                write_fake_hook_response(&mut stream, hook_delay);
            }
        }
    });

    let mut command = Command::new(gateway_bin());
    command.args([
        "hook-forward",
        "codex",
        "--gateway-url",
        &format!("http://{address}"),
    ]);
    if forward_only {
        command.arg("--forward-only");
    } else {
        command
            .arg("--generation-file")
            .arg(&generation)
            .arg("--generation-token")
            .arg(ACTIVE_GENERATION_TOKEN);
    }
    let teardown = matches!(event, "SessionEnd" | "Interrupt");
    if teardown {
        warm_gateway_binary();
        command.arg("--fail-open");
    }
    let start = Instant::now();
    let mut child = command
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("XDG_RUNTIME_DIR", temp.path().join("runtime"))
        .env("TMPDIR", temp.path())
        .env("NEMO_RELAY_FAIL_CLOSED", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(
            serde_json::json!({"session_id":"challenge", "hook_event_name":event})
                .to_string()
                .as_bytes(),
        )
        .unwrap();
    let timeout =
        hook_delay.unwrap_or_default() + Duration::from_secs(CHILD_PROCESS_TIMEOUT_SECONDS);
    let output = wait_child_with_output_timeout(child, timeout);
    if teardown {
        assert!(
            start.elapsed() < Duration::from_secs(3),
            "hook exceeded Codex teardown timeout ({:?}): {}",
            start.elapsed(),
            String::from_utf8_lossy(&output.stderr)
        );
    }
    stopped.store(true, Ordering::Relaxed);
    server.join().unwrap();
    let requests = Arc::try_unwrap(requests).unwrap().into_inner().unwrap();
    (output, requests)
}

fn fake_bootstrap_proof_header(
    proof: FakeBootstrapProof,
    key_path: &Path,
    fingerprint: &str,
    nonce: &str,
    address: std::net::SocketAddr,
) -> String {
    match proof {
        FakeBootstrapProof::Missing => String::new(),
        FakeBootstrapProof::Wrong => {
            "X-NeMo-Relay-Bootstrap-Proof: hmac-sha256:0000000000000000000000000000000000000000000000000000000000000000\r\n".into()
        }
        FakeBootstrapProof::Valid | FakeBootstrapProof::ValidWithWrongUpgrade => format!(
            "X-NeMo-Relay-Bootstrap-Proof: {}\r\n",
            fake_bootstrap_proof(
                &std::fs::read(key_path).unwrap(),
                &format!("nemo-relay/listener/v2\0{fingerprint}\0{address}\0test-instance"),
                nonce
            )
        ),
    }
}

fn write_fake_bootstrap_health(
    stream: &mut std::net::TcpStream,
    request: &str,
    proof: FakeBootstrapProof,
    key_path: &Path,
) {
    let fingerprint =
        bootstrap_request_header(request, "x-nemo-relay-bootstrap-fingerprint").unwrap();
    let nonce = bootstrap_request_header(request, "x-nemo-relay-bootstrap-nonce").unwrap();
    let proof_header = fake_bootstrap_proof_header(
        proof,
        key_path,
        fingerprint,
        nonce,
        stream.local_addr().unwrap(),
    );
    let body = format!(
        r#"{{"status":"ok","service":"nemo-relay","version":"{}","bootstrap_protocol":{},"instance_id":"test-instance"}}"#,
        env!("CARGO_PKG_VERSION"),
        BOOTSTRAP_PROTOCOL_VERSION,
    );
    stream
        .write_all(
            format!(
                "HTTP/1.1 200 OK\r\n{proof_header}Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        )
        .unwrap();
}

#[allow(clippy::too_many_arguments)]
fn handle_fake_bootstrap_tunnel(
    mut stream: std::net::TcpStream,
    request: &str,
    proof: FakeBootstrapProof,
    key_path: &Path,
    tls: &Arc<rustls::ServerConfig>,
    requests: &Arc<Mutex<Vec<String>>>,
    hook_delay: Option<Duration>,
) {
    let fingerprint =
        bootstrap_request_header(request, "x-nemo-relay-bootstrap-fingerprint").unwrap();
    let nonce = bootstrap_request_header(request, "x-nemo-relay-bootstrap-nonce").unwrap();
    let proof_header = fake_bootstrap_proof_header(
        proof,
        key_path,
        fingerprint,
        nonce,
        stream.local_addr().unwrap(),
    );
    let upgrade = if matches!(proof, FakeBootstrapProof::ValidWithWrongUpgrade) {
        "unexpected-protocol"
    } else {
        "nemo-relay-tls"
    };
    stream
        .write_all(
            format!(
                "HTTP/1.1 101 Switching Protocols\r\n{proof_header}X-NeMo-Relay-Instance-Id: test-instance\r\nConnection: upgrade\r\nUpgrade: {upgrade}\r\nContent-Length: 0\r\n\r\n"
            )
            .as_bytes(),
        )
        .unwrap();
    if !matches!(proof, FakeBootstrapProof::Valid) {
        return;
    }
    let connection = rustls::ServerConnection::new(tls.clone()).unwrap();
    let mut stream = rustls::StreamOwned::new(connection, stream);
    let health = read_http_request(&mut stream);
    requests.lock().unwrap().push(health);
    let body = format!(
        r#"{{"status":"ok","service":"nemo-relay","version":"{}","bootstrap_protocol":{},"instance_id":"test-instance"}}"#,
        env!("CARGO_PKG_VERSION"),
        BOOTSTRAP_PROTOCOL_VERSION,
    );
    stream
        .write_all(
            format!(
                "HTTP/1.1 200 OK\r\nX-NeMo-Relay-Bootstrap-Proof: {}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{body}",
                fake_bootstrap_proof(
                    &std::fs::read(key_path).unwrap(),
                    &format!("nemo-relay/listener/v2\0{fingerprint}\0{}\0test-instance", stream.sock.local_addr().unwrap()),
                    nonce
                ),
                body.len()
            )
            .as_bytes(),
        )
        .unwrap();
    requests
        .lock()
        .unwrap()
        .push(read_http_request(&mut stream));
    write_fake_hook_response(&mut stream, hook_delay);
}

fn write_fake_hook_response(stream: &mut impl Write, hook_delay: Option<Duration>) {
    if let Some(delay) = hook_delay {
        thread::sleep(delay);
    }
    let body = r#"{"continue":true}"#;
    let _ = stream.write_all(
        format!(
            "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        )
        .as_bytes(),
    );
}

#[test]
fn cli_codex_hook_teardown_shares_deadline_with_startup_and_response() {
    let (output, requests) = run_fake_bootstrap_listener_with_options(
        FakeBootstrapProof::Valid,
        Some(Duration::from_secs(2)),
        false,
        Some(Duration::from_millis(1500)),
        "SessionEnd",
    );
    assert!(output.status.success());
    assert!(output.stdout.is_empty());
    assert!(String::from_utf8_lossy(&output.stderr).contains("failed"));
    assert_eq!(
        requests.iter().filter(|r| r.starts_with("POST ")).count(),
        1
    );
}

#[test]
fn cli_codex_teardown_bounds_bootstrap_credential_contention() {
    warm_gateway_binary();
    let temp = tempfile::tempdir().unwrap();
    let bootstrap = temp.path().join("xdg/nemo-relay/bootstrap");
    std::fs::create_dir_all(&bootstrap).unwrap();
    let key = bootstrap.join("fingerprint-hmac.key");
    std::fs::write(&key, [1u8; 32]).unwrap();
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        std::fs::set_permissions(&bootstrap, std::fs::Permissions::from_mode(0o700)).unwrap();
        std::fs::set_permissions(&key, std::fs::Permissions::from_mode(0o600)).unwrap();
    }
    let lock = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .open(key)
        .unwrap();
    fs2::FileExt::lock_exclusive(&lock).unwrap();
    // A populated key takes the shared read lock. An empty key requires exclusive initialization.
    for (event, policy, code, key_len) in [
        ("SessionEnd", "--fail-open", 0, 32),
        ("Interrupt", "--fail-closed", 2, 0),
    ] {
        lock.set_len(key_len).unwrap();
        let mut child = Command::new(gateway_bin())
            .args([
                "hook-forward",
                "codex",
                "--forward-only",
                "--gateway-url",
                "http://127.0.0.1:1",
                policy,
            ])
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        write!(
            child.stdin.take().unwrap(),
            "{{\"hook_event_name\":\"{event}\"}}"
        )
        .unwrap();
        let output = wait_child_with_output_timeout(child, Duration::from_secs(3));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(code), "{stderr}");
        assert!(
            stderr.contains("timed out waiting for bootstrap HMAC key lock"),
            "{stderr}"
        );
    }
}

#[test]
fn cli_codex_hook_returns_promptly_with_an_absent_or_stale_startup_lock() {
    warm_gateway_binary();
    let temp = tempfile::tempdir().unwrap();
    let port = TcpListener::bind("127.0.0.1:0")
        .unwrap()
        .local_addr()
        .unwrap()
        .port();
    let bootstrap = temp.path().join("xdg/nemo-relay/bootstrap");
    write_test_tls_identity(&bootstrap);
    for (event, policy, code) in [
        ("Interrupt", "--fail-open", 0),
        ("PreToolUse", "--fail-closed", 2),
    ] {
        let start = Instant::now();
        let mut child = Command::new(gateway_bin())
            .args([
                "hook-forward",
                "codex",
                "--forward-only",
                "--gateway-url",
                &format!("http://127.0.0.1:{port}"),
                policy,
            ])
            .env("HOME", temp.path())
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        write!(
            child.stdin.take().unwrap(),
            "{{\"hook_event_name\":\"{event}\"}}"
        )
        .unwrap();
        let output = wait_child_with_output_timeout(child, Duration::from_secs(3));
        assert_eq!(
            output.status.code(),
            Some(code),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(String::from_utf8_lossy(&output.stderr).contains("failed to connect"));
        assert!(start.elapsed() < Duration::from_secs(2));
        std::fs::File::create(bootstrap.join(format!("gateway-127.0.0.1-{port}.starting")))
            .unwrap();
    }
}

#[test]
fn cli_codex_hook_rejects_compatible_json_without_bootstrap_proof() {
    let (output, requests) = run_fake_bootstrap_listener(FakeBootstrapProof::Missing);
    assert_eq!(output.status.code(), Some(2));
    assert!(requests.iter().all(|request| !request.starts_with("POST ")));
}

#[test]
fn cli_codex_hook_rejects_an_invalid_bootstrap_proof() {
    let (output, requests) = run_fake_bootstrap_listener(FakeBootstrapProof::Wrong);
    assert_eq!(output.status.code(), Some(2));
    assert!(requests.iter().all(|request| !request.starts_with("POST ")));
}

#[test]
fn cli_codex_hook_reuses_a_listener_with_a_valid_bootstrap_proof() {
    let (output, requests) = run_fake_bootstrap_listener(FakeBootstrapProof::Valid);
    assert!(
        output.status.success(),
        "authenticated hook failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        requests
            .iter()
            .any(|request| request.starts_with("POST /hooks/codex "))
    );
}

#[test]
fn cli_codex_hook_waits_for_a_slow_guardrail_response() {
    let (output, requests) = run_fake_bootstrap_listener_with_hook_delay(
        FakeBootstrapProof::Valid,
        Some(Duration::from_millis(2_500)),
    );
    assert!(
        output.status.success(),
        "slow hook failed: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).trim_end(),
        r#"{"continue":true}"#
    );
    assert_eq!(
        requests
            .iter()
            .filter(|request| request.starts_with("POST /hooks/codex "))
            .count(),
        1
    );
}

#[test]
fn cli_codex_hook_does_not_retry_an_ambiguous_response_timeout() {
    let (output, requests) = run_fake_bootstrap_listener_with_hook_delay(
        FakeBootstrapProof::Valid,
        Some(Duration::from_secs(31)),
    );
    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("hook forward failed"), "{stderr}");
    assert!(!stderr.contains("sidecar recovery"), "{stderr}");
    assert_eq!(
        requests
            .iter()
            .filter(|request| request.starts_with("POST /hooks/codex "))
            .count(),
        1
    );
    assert!(
        requests
            .last()
            .is_some_and(|request| request.starts_with("POST "))
    );
}

fn run_codex_hook_with_launch_resolution_error(
    temp: &std::path::Path,
    fail_closed: bool,
    payload: &[u8],
    invalid_idle_timeout: bool,
) -> Output {
    let generation = write_active_generation(temp);
    let mut command = Command::new(gateway_bin());
    command
        .args([
            "hook-forward",
            "codex",
            "--gateway-url",
            "http://127.0.0.1:1",
        ])
        .arg("--generation-file")
        .arg(generation)
        .arg("--generation-token")
        .arg(ACTIVE_GENERATION_TOKEN)
        .env("HOME", temp)
        .env("XDG_CONFIG_HOME", temp.join("xdg"))
        .env("XDG_RUNTIME_DIR", temp.join("runtime"))
        .env("TMPDIR", temp)
        .env_remove("NEMO_RELAY_FAIL_CLOSED")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    if invalid_idle_timeout {
        command.env("NEMO_RELAY_PLUGIN_IDLE_TIMEOUT_SECS", "not-a-number");
    }
    if fail_closed {
        command.env("NEMO_RELAY_FAIL_CLOSED", "1");
    }
    let mut child = command.spawn().unwrap();
    child.stdin.take().unwrap().write_all(payload).unwrap();
    wait_child_with_output(child)
}

#[test]
fn cli_codex_hook_launch_resolution_error_respects_forwarding_policy() {
    let temp = tempfile::tempdir().unwrap();

    for fail_closed in [false, true] {
        let output =
            run_codex_hook_with_launch_resolution_error(temp.path(), fail_closed, b"{}", true);
        assert_eq!(output.status.code(), Some(2));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("NEMO_RELAY_PLUGIN_IDLE_TIMEOUT_SECS"));
        assert!(output.stdout.is_empty());
    }
}

#[test]
fn cli_hook_forward_explicit_policy_overrides_the_environment() {
    let temp = tempfile::tempdir().unwrap();
    let generation = write_active_generation(temp.path());
    for (policy, environment, succeeds) in [
        ("--fail-open", Some("1"), true),
        ("--fail-closed", None, false),
    ] {
        let mut command = Command::new(gateway_bin());
        command
            .args([
                "hook-forward",
                "codex",
                "--gateway-url",
                "http://127.0.0.1:1",
                "--generation-file",
            ])
            .arg(&generation)
            .arg("--generation-token")
            .arg(ACTIVE_GENERATION_TOKEN)
            .arg(policy)
            .env("HOME", temp.path())
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .env("XDG_RUNTIME_DIR", temp.path().join("runtime"))
            .env("TMPDIR", temp.path())
            .env("NEMO_RELAY_PLUGIN_IDLE_TIMEOUT_SECS", "not-a-number")
            .env_remove("NEMO_RELAY_FAIL_CLOSED")
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Some(value) = environment {
            command.env("NEMO_RELAY_FAIL_CLOSED", value);
        }
        let mut child = command.spawn().unwrap();
        child.stdin.take().unwrap().write_all(b"{}").unwrap();
        let output = wait_child_with_output(child);
        assert_eq!(output.status.success(), succeeds, "{policy}");
        assert!(
            String::from_utf8_lossy(&output.stderr).contains("NEMO_RELAY_PLUGIN_IDLE_TIMEOUT_SECS")
        );
    }
}

#[test]
fn cli_hook_forward_rejects_conflicting_failure_policies() {
    let output = Command::new(gateway_bin())
        .args(["hook-forward", "codex", "--fail-open", "--fail-closed"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    assert!(String::from_utf8_lossy(&output.stderr).contains("cannot be used with"));
}

#[test]
fn cli_codex_hook_launch_resolution_error_retains_default_payload_cap() {
    const DEFAULT_HOOK_PAYLOAD_BYTES: usize = 20 * 1024 * 1024;
    let temp = tempfile::tempdir().unwrap();
    let payload = vec![b'x'; DEFAULT_HOOK_PAYLOAD_BYTES + 1];

    for fail_closed in [false, true] {
        let output =
            run_codex_hook_with_launch_resolution_error(temp.path(), fail_closed, &payload, false);

        assert_eq!(output.status.code(), Some(2));
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(stderr.contains("hook payload exceeds the 20971520-byte limit"));
        assert!(!stderr.contains("sidecar recovery"));
        assert!(output.stdout.is_empty());
    }
}

fn sidecar_address(temp: &std::path::Path) -> SocketAddr {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        for path in find_runtime_files_matching(temp, "sidecar-", ".owner.json") {
            if let Ok(raw) = std::fs::read(path)
                && let Ok(owner) = serde_json::from_slice::<serde_json::Value>(&raw)
                && let Some(address) = owner["url"]
                    .as_str()
                    .and_then(|url| url.strip_prefix("http://"))
                    .and_then(|address| address.parse().ok())
            {
                return address;
            }
        }
        assert!(
            Instant::now() < deadline,
            "sidecar ownership was not published under {}",
            temp.display()
        );
        thread::sleep(Duration::from_millis(20));
    }
}

fn find_runtime_file(root: &std::path::Path, name: &str) -> Option<std::path::PathBuf> {
    let mut pending = vec![root.to_path_buf()];
    while let Some(directory) = pending.pop() {
        let entries = std::fs::read_dir(directory).ok()?;
        for entry in entries.flatten() {
            let path = entry.path();
            if path.file_name().and_then(|value| value.to_str()) == Some(name) {
                return Some(path);
            }
            if path.is_dir() {
                pending.push(path);
            }
        }
    }
    None
}

fn find_runtime_files_matching(
    root: &std::path::Path,
    prefix: &str,
    suffix: &str,
) -> Vec<std::path::PathBuf> {
    let mut matches = Vec::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(directory) = pending.pop() {
        let Ok(entries) = std::fs::read_dir(directory) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() {
                pending.push(path);
                continue;
            }
            if path
                .file_name()
                .and_then(|value| value.to_str())
                .is_some_and(|name| name.starts_with(prefix) && name.ends_with(suffix))
            {
                matches.push(path);
            }
        }
    }
    matches
}

fn wait_child(child: &mut Child) -> ExitStatus {
    let deadline = Instant::now() + Duration::from_secs(CHILD_PROCESS_TIMEOUT_SECONDS);
    loop {
        if let Some(status) = child.try_wait().unwrap() {
            return status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("child process did not exit within {CHILD_PROCESS_TIMEOUT_SECONDS} seconds");
        }
        thread::sleep(Duration::from_millis(20));
    }
}

struct ChildGuard(Option<Child>);

impl ChildGuard {
    fn new(child: Child) -> Self {
        Self(Some(child))
    }

    fn finish(mut self) -> Output {
        let mut child = self.0.take().unwrap();
        let _ = child.kill();
        wait_child_with_output(child)
    }

    fn wait(mut self) -> ExitStatus {
        let mut child = self.0.take().unwrap();
        wait_child(&mut child)
    }

    fn child_mut(&mut self) -> &mut Child {
        self.0.as_mut().unwrap()
    }

    fn release(mut self) -> Child {
        self.0.take().unwrap()
    }
}

impl Drop for ChildGuard {
    fn drop(&mut self) {
        if let Some(child) = self.0.as_mut() {
            let _ = child.kill();
            let _ = child.wait();
        }
    }
}

fn wait_child_with_output(child: Child) -> Output {
    wait_child_with_output_timeout(child, Duration::from_secs(CHILD_PROCESS_TIMEOUT_SECONDS))
}

fn wait_child_with_output_timeout(mut child: Child, timeout: Duration) -> Output {
    fn read_pipe(
        pipe: Option<impl Read + Send + 'static>,
    ) -> mpsc::Receiver<std::io::Result<Vec<u8>>> {
        let (sender, receiver) = mpsc::channel();
        thread::spawn(move || {
            let result = match pipe {
                Some(mut pipe) => {
                    let mut bytes = Vec::new();
                    pipe.read_to_end(&mut bytes).map(|_| bytes)
                }
                None => Ok(Vec::new()),
            };
            let _ = sender.send(result);
        });
        receiver
    }

    let stdout = read_pipe(child.stdout.take());
    let stderr = read_pipe(child.stderr.take());
    let deadline = Instant::now() + timeout;
    let status = loop {
        if let Some(status) = child.try_wait().unwrap() {
            break status;
        }
        if Instant::now() >= deadline {
            let _ = child.kill();
            let _ = child.wait();
            panic!("child process did not exit within {timeout:?}");
        }
        thread::sleep(Duration::from_millis(20));
    };
    let remaining = || deadline.saturating_duration_since(Instant::now());
    let stdout = stdout
        .recv_timeout(remaining())
        .expect("child stdout remained open after process exit")
        .unwrap();
    let stderr = stderr
        .recv_timeout(remaining())
        .expect("child stderr remained open after process exit")
        .unwrap();
    Output {
        status,
        stdout,
        stderr,
    }
}

fn run_persistent_hook(
    temp: &std::path::Path,
    address: SocketAddr,
    generation: &std::path::Path,
    fail_closed: bool,
) -> Output {
    run_persistent_hook_with_token(
        temp,
        address,
        generation,
        ACTIVE_GENERATION_TOKEN,
        fail_closed,
    )
}

fn run_persistent_hook_with_token(
    temp: &std::path::Path,
    address: SocketAddr,
    generation: &std::path::Path,
    generation_token: &str,
    fail_closed: bool,
) -> Output {
    run_persistent_hook_event(
        temp,
        address,
        generation,
        generation_token,
        "codex",
        "SessionStart",
        fail_closed.then_some("--fail-closed"),
    )
}

fn run_persistent_hook_event(
    temp: &std::path::Path,
    address: SocketAddr,
    generation: &std::path::Path,
    generation_token: &str,
    agent: &str,
    event: &str,
    policy: Option<&str>,
) -> Output {
    run_hook_event(
        &mut persistent_hook_command(temp, address, generation, generation_token, agent, policy),
        event,
    )
}

fn persistent_hook_command(
    temp: &std::path::Path,
    address: SocketAddr,
    generation: &std::path::Path,
    generation_token: &str,
    agent: &str,
    policy: Option<&str>,
) -> Command {
    let mut command = Command::new(gateway_bin());
    command
        .args([
            "hook-forward",
            agent,
            "--gateway-url",
            &format!("http://{address}"),
            "--generation-file",
        ])
        .arg(generation)
        .arg("--generation-token")
        .arg(generation_token)
        .args(policy)
        .env("HOME", temp)
        .env("XDG_CONFIG_HOME", temp.join("xdg"))
        .env("XDG_RUNTIME_DIR", temp.join("runtime"))
        .env("TMPDIR", temp)
        .env("NEMO_RELAY_PLUGIN_IDLE_TIMEOUT_SECS", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    command
}

fn run_hook_event(command: &mut Command, event: &str) -> Output {
    let mut child = command.spawn().unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(
            format!("{{\"session_id\":\"hook-session\",\"hook_event_name\":\"{event}\"}}")
                .as_bytes(),
        )
        .unwrap();
    wait_child_with_output(child)
}

fn wait_for_port_closed(address: SocketAddr) {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        if TcpStream::connect_timeout(&address, Duration::from_millis(100)).is_err() {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "shared gateway remained bound after the final MCP client and idle timeout"
        );
        thread::sleep(Duration::from_millis(20));
    }
}

fn wait_for_port_open(address: SocketAddr) {
    // Coverage-instrumented Windows and macOS binaries can spend several seconds flushing or
    // merging profiles while sibling process tests start. Keep the readiness bound deterministic
    // without treating that CI-only startup cost as a daemon failure.
    let deadline = Instant::now() + GATEWAY_READINESS_TIMEOUT;
    loop {
        if TcpStream::connect_timeout(&address, Duration::from_millis(100)).is_ok() {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "gateway did not start listening at {address}"
        );
        thread::sleep(Duration::from_millis(20));
    }
}

fn wait_for_owned_sidecar(temp: &std::path::Path, previous_pid: Option<u64>) -> serde_json::Value {
    let deadline = Instant::now() + SIDECAR_PUBLICATION_TIMEOUT;
    loop {
        for path in find_runtime_files_matching(temp, "sidecar-", ".owner.json") {
            if let Ok(raw) = std::fs::read(path)
                && let Ok(owner) = serde_json::from_slice::<serde_json::Value>(&raw)
                && owner["pid"]
                    .as_u64()
                    .is_some_and(|pid| Some(pid) != previous_pid)
            {
                return owner;
            }
        }
        assert!(
            Instant::now() < deadline,
            "owned gateway sidecar was not published under {}",
            temp.display()
        );
        thread::sleep(Duration::from_millis(20));
    }
}

fn stop_owned_sidecar(owner: &serde_json::Value) {
    let address = owner["url"]
        .as_str()
        .unwrap()
        .strip_prefix("http://")
        .unwrap()
        .parse::<SocketAddr>()
        .unwrap();
    let token = owner["shutdown_token"].as_str().unwrap();
    let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(2)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    stream
        .set_write_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    stream
        .write_all(
            format!(
                "POST /bootstrap/shutdown HTTP/1.1\r\nHost: {address}\r\nX-NeMo-Relay-Bootstrap-Token: {token}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
            )
            .as_bytes(),
        )
        .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.1 204"), "{response}");
}

fn relay_health(address: SocketAddr) -> serde_json::Value {
    let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(2)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .unwrap();
    stream
        .write_all(
            format!("GET /healthz HTTP/1.1\r\nHost: {address}\r\nConnection: close\r\n\r\n")
                .as_bytes(),
        )
        .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    serde_json::from_str(response.split("\r\n\r\n").nth(1).unwrap()).unwrap()
}

#[test]
fn cli_mcp_clients_share_gateway_until_final_idle_shutdown() {
    let temp = tempfile::tempdir().unwrap();
    let (mut first, first_stdin) = start_mcp_client(temp.path(), "127.0.0.1:0".parse().unwrap());
    let address = sidecar_address(temp.path());
    let (mut second, second_stdin) = start_mcp_client(temp.path(), address);

    drop(first_stdin);
    assert!(wait_child(&mut first).success());
    let health = relay_health(address);
    assert_eq!(health["service"], "nemo-relay");
    assert_eq!(health["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(health["bootstrap_protocol"], BOOTSTRAP_PROTOCOL_VERSION);
    assert!(
        health["instance_id"]
            .as_str()
            .is_some_and(|instance_id| !instance_id.is_empty()),
        "the shared gateway should publish its process identity"
    );

    drop(second_stdin);
    assert!(wait_child(&mut second).success());
    wait_for_port_closed(address);
}

#[test]
fn cli_mcp_restarts_one_stopped_gateway_then_fails_after_the_second_stop() {
    let temp = tempfile::tempdir().unwrap();
    let (logging_config, log_path) = write_jsonl_logging_config(temp.path());
    let (mut client, _stdin) = start_mcp_client_with_generation_and_logging(
        temp.path(),
        "127.0.0.1:0".parse().unwrap(),
        "1",
        None,
        Some(&logging_config),
    );
    let first = wait_for_owned_sidecar(temp.path(), None);
    let first_pid = first["pid"].as_u64().unwrap();

    stop_owned_sidecar(&first);
    let second = wait_for_owned_sidecar(temp.path(), Some(first_pid));
    assert_ne!(second["pid"], first["pid"]);
    wait_for_jsonl_event(&log_path, "gateway_recovered", SIDECAR_PUBLICATION_TIMEOUT);

    stop_owned_sidecar(&second);
    let status = wait_child(&mut client);
    assert!(
        !status.success(),
        "MCP client unexpectedly restarted the shared gateway twice"
    );
    let records = read_jsonl_records(&log_path);
    let session_failure = records
        .iter()
        .find(|record| record["event"] == "mcp_session_failed")
        .expect("mcp_session_failed record");
    let command_failure = records
        .iter()
        .find(|record| record["event"] == "command_failed" && record["fields"]["command"] == "mcp")
        .expect("MCP command_failed record");
    assert_eq!(
        session_failure["fields"]["failure_reason"],
        "gateway_recovered_then_unhealthy"
    );
    assert_eq!(
        command_failure["fields"]["failure_reason"],
        "gateway_recovered_then_unhealthy"
    );
}

#[test]
fn cli_mcp_logs_static_heartbeat_configuration_failure_reason() {
    let temp = tempfile::tempdir().unwrap();
    let (logging_config, log_path) = write_jsonl_logging_config(temp.path());
    let secret = "NEMO_RELAY_HEARTBEAT_SECRET_SENTINEL";
    let output = Command::new(gateway_bin())
        .args(["--log-config-path"])
        .arg(&logging_config)
        .args(["--bind", "127.0.0.1:0", "mcp"])
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("XDG_RUNTIME_DIR", temp.path().join("runtime"))
        .env("TMPDIR", temp.path())
        .env("NEMO_RELAY_PLUGIN_HEARTBEAT_INTERVAL_SECS", secret)
        .output()
        .unwrap();

    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("NEMO_RELAY_PLUGIN_HEARTBEAT_INTERVAL_SECS")
    );
    let contents = std::fs::read_to_string(&log_path).unwrap();
    assert!(!contents.contains(secret));
    let failure = read_jsonl_event(&log_path, "command_failed");
    assert_eq!(failure["fields"]["command"], "mcp");
    assert_eq!(
        failure["fields"]["failure_reason"],
        "heartbeat_configuration_failed"
    );
}

#[test]
fn cli_mcp_logs_gateway_acquisition_failure_reason() {
    let temp = tempfile::tempdir().unwrap();
    let (logging_config, log_path) = write_jsonl_logging_config(temp.path());
    let output = Command::new(gateway_bin())
        .args(["--log-config-path"])
        .arg(&logging_config)
        .args(["--bind", "0.0.0.0:0", "mcp"])
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("XDG_RUNTIME_DIR", temp.path().join("runtime"))
        .env("TMPDIR", temp.path())
        .output()
        .unwrap();

    assert!(!output.status.success());
    let gateway_failure = read_jsonl_event(&log_path, "gateway_acquisition_failed");
    assert_eq!(
        gateway_failure["fields"]["failure_reason"],
        "gateway_acquisition_failed"
    );
    let command_failure = read_jsonl_event(&log_path, "command_failed");
    assert_eq!(command_failure["fields"]["command"], "mcp");
    assert_eq!(
        command_failure["fields"]["failure_reason"],
        "gateway_acquisition_failed"
    );
}

#[test]
fn cli_mcp_staggered_clients_share_one_endpoint_restart_budget() {
    let temp = tempfile::tempdir().unwrap();
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = probe.local_addr().unwrap();
    drop(probe);
    let (mut fast_client, _fast_stdin) =
        start_mcp_client_with_idle_timeout(temp.path(), address, "1");
    let first = wait_for_owned_sidecar(temp.path(), None);
    let first_pid = first["pid"].as_u64().unwrap();
    // Offset the heartbeat phases while keeping the persistent fingerprint identical.
    thread::sleep(Duration::from_millis(150));
    let (mut slow_client, _slow_stdin) =
        start_mcp_client_with_idle_timeout(temp.path(), address, "1");

    stop_owned_sidecar(&first);
    let second = wait_for_owned_sidecar(temp.path(), Some(first_pid));
    let second_pid = second["pid"].as_u64().unwrap();
    stop_owned_sidecar(&second);

    assert!(!wait_child(&mut fast_client).success());
    assert!(!wait_child(&mut slow_client).success());
    let unexpected = find_runtime_files_matching(temp.path(), "sidecar-", ".owner.json")
        .into_iter()
        .filter_map(|path| std::fs::read(path).ok())
        .filter_map(|raw| serde_json::from_slice::<serde_json::Value>(&raw).ok())
        .any(|owner| {
            owner["pid"]
                .as_u64()
                .is_some_and(|pid| pid != first_pid && pid != second_pid)
        });
    assert!(
        !unexpected,
        "a staggered MCP client restarted the endpoint a second time"
    );
}

#[test]
fn cli_retired_persistent_hook_cannot_restart_the_gateway() {
    let temp = tempfile::tempdir().unwrap();
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = probe.local_addr().unwrap();
    drop(probe);
    let generation = temp.path().join("plugin/.nemo-relay-generation");
    std::fs::create_dir_all(generation.parent().unwrap()).unwrap();
    std::fs::write(&generation, "retired:old-generation\n").unwrap();

    let hook = run_persistent_hook(temp.path(), address, &generation, true);

    assert!(!hook.status.success());
    assert!(
        String::from_utf8_lossy(&hook.stderr).contains("has been retired"),
        "{}",
        String::from_utf8_lossy(&hook.stderr)
    );
    TcpListener::bind(address).expect("a retired hook unexpectedly bound the gateway endpoint");
}

#[test]
fn cli_cached_mcp_and_hook_cannot_adopt_a_replacement_at_the_same_generation_path() {
    let temp = tempfile::tempdir().unwrap();
    let generation = temp.path().join("plugin/.nemo-relay-generation");
    std::fs::create_dir_all(generation.parent().unwrap()).unwrap();
    let cached_token = "cached-generation";
    std::fs::write(&generation, "replacement-generation\n").unwrap();

    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = probe.local_addr().unwrap();
    drop(probe);
    let mcp = Command::new(gateway_bin())
        .args(["--bind", &address.to_string(), "mcp"])
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("XDG_RUNTIME_DIR", temp.path().join("runtime"))
        .env("TMPDIR", temp.path())
        .env("NEMO_RELAY_MCP_GENERATION_FILE", &generation)
        .env("NEMO_RELAY_MCP_GENERATION", cached_token)
        .output()
        .unwrap();
    assert!(!mcp.status.success());
    assert!(
        String::from_utf8_lossy(&mcp.stderr).contains("has been retired"),
        "{}",
        String::from_utf8_lossy(&mcp.stderr)
    );
    drop(TcpListener::bind(address).expect("a stale MCP unexpectedly started the gateway"));

    let hook =
        run_persistent_hook_with_token(temp.path(), address, &generation, cached_token, true);
    assert!(!hook.status.success());
    assert!(
        String::from_utf8_lossy(&hook.stderr).contains("has been retired"),
        "{}",
        String::from_utf8_lossy(&hook.stderr)
    );
    TcpListener::bind(address).expect("a stale hook unexpectedly started the gateway");
}

#[test]
fn cli_unfenced_persistent_hook_cannot_start_the_gateway() {
    let temp = tempfile::tempdir().unwrap();
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = probe.local_addr().unwrap();
    drop(probe);
    let gateway_url = format!("http://{address}");
    let mut hook = Command::new(gateway_bin())
        .args([
            "hook-forward",
            "codex",
            "--gateway-url",
            &gateway_url,
            "--fail-closed",
        ])
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("XDG_RUNTIME_DIR", temp.path().join("runtime"))
        .env("TMPDIR", temp.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    hook.stdin
        .take()
        .unwrap()
        .write_all(b"{\"session_id\":\"legacy-hook\",\"hook_event_name\":\"SessionStart\"}")
        .unwrap();

    let output = wait_child_with_output(hook);

    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("missing its install-generation fence"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    TcpListener::bind(address).expect("an unfenced hook unexpectedly started the gateway");
}

#[test]
fn cli_path_only_persistent_hook_requires_its_expected_generation_identity() {
    let temp = tempfile::tempdir().unwrap();
    let generation = write_active_generation(temp.path());
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = probe.local_addr().unwrap();
    drop(probe);
    let mut hook = Command::new(gateway_bin())
        .args([
            "hook-forward",
            "codex",
            "--gateway-url",
            &format!("http://{address}"),
            "--generation-file",
        ])
        .arg(&generation)
        .arg("--fail-closed")
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("XDG_RUNTIME_DIR", temp.path().join("runtime"))
        .env("TMPDIR", temp.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    hook.stdin
        .take()
        .unwrap()
        .write_all(b"{\"session_id\":\"legacy-hook\",\"hook_event_name\":\"SessionStart\"}")
        .unwrap();

    let output = wait_child_with_output(hook);

    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr)
            .contains("missing its expected install-generation identity"),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    TcpListener::bind(address).expect("a path-only hook unexpectedly started the gateway");
}

#[test]
fn cli_agents_json_emits_supported_agent_shapes() {
    let temp = tempfile::tempdir().unwrap();
    let output = Command::new(gateway_bin())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["agents", "--json"])
        .output()
        .unwrap();

    assert!(output.status.success());
    let parsed: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let agents = parsed.as_array().unwrap();
    let names = agents
        .iter()
        .map(|agent| agent["name"].as_str().unwrap())
        .collect::<std::collections::BTreeSet<_>>();
    assert_eq!(
        names,
        std::collections::BTreeSet::from(["claude", "codex", "pi"])
    );
    assert!(agents.iter().all(|agent| agent["status"].is_string()));
}

#[cfg(feature = "__skip-implicit-config")]
#[test]
fn cli_test_hook_ignores_ambient_user_configuration() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("xdg/nemo-relay/config.toml");
    std::fs::create_dir_all(config.parent().unwrap()).unwrap();
    std::fs::write(&config, "this is not valid TOML = [").unwrap();

    let output = Command::new(gateway_bin())
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
        .args(["agents", "--json"])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "test hook should bypass ambient configuration: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap();
}

#[test]
fn cli_doctor_json_emits_versioned_report() {
    let temp = tempfile::tempdir().unwrap();
    let cwd = temp.path().join("workdir");
    std::fs::create_dir_all(&cwd).unwrap();
    let output = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["doctor", "--json"])
        .output()
        .unwrap();

    assert!(output.status.success());
    let parsed: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(parsed["schema_version"], 2);
    assert!(parsed["environment"].is_object());
    assert!(parsed["configuration"].is_object());
    assert!(parsed["agents"].is_array());
}

#[test]
fn cli_doctor_accepts_discovered_stderr_logging_opt_out() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let xdg = temp.path().join("xdg");
    let cwd = temp.path().join("workdir");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(xdg.join("nemo-relay")).unwrap();
    std::fs::write(
        xdg.join("nemo-relay/config.toml"),
        "[logging]\nstderr_enabled = false\n",
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .args(["doctor", "--json"])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        output.stderr.is_empty(),
        "doctor emitted unexpected stderr:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["configuration"]["resolution"]["status"], "pass");
}

#[test]
fn cli_plugins_enable_checks_local_plugin_trust_and_resolved_config() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugin");
    let plugin_id = "acme.enable-preflight";
    write_native_dynamic_plugin_manifest(&plugin_dir, plugin_id, "v1.0");
    let schema_path = plugin_dir.join("config.schema.json");
    std::fs::write(
        &schema_path,
        r##"{
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$ref": "#/$defs/settings",
            "$defs": {
                "settings": {
                    "type": "object",
                    "required": ["port"],
                    "properties": {"port": {"type": "integer"}}
                }
            }
        }"##,
    )
    .unwrap();
    let runtime_config = temp.path().join("config.toml");
    std::fs::write(&runtime_config, "").unwrap();
    let plugin_config = temp.path().join("plugins.toml");
    let run = |args: &[&str]| {
        Command::new(gateway_bin())
            .current_dir(temp.path())
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .env("HOME", temp.path())
            .env(
                "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
                temp.path().join("system"),
            )
            .arg("--config")
            .arg(&runtime_config)
            .args(args)
            .output()
            .unwrap()
    };
    let policy = "[plugins.policy.defaults]\nattestation = 'integrity_only'\n";
    std::fs::write(&plugin_config, policy).unwrap();
    let add = run(&["plugins", "add", plugin_dir.to_str().unwrap()]);
    assert!(add.status.success(), "{add:?}");
    let declaration = format!(
        "[[plugins.dynamic]]\nmanifest = {}\n",
        toml_basic_string(plugin_dir.join("relay-plugin.toml").to_str().unwrap()),
    );
    let record = || {
        let state: serde_json::Value = serde_json::from_slice(
            &std::fs::read(temp.path().join(".dynamic-plugins.json")).unwrap(),
        )
        .unwrap();
        state["records"][0].clone()
    };
    let generation = record()["metadata"]["generation"].clone();
    std::fs::write(&plugin_config, policy).unwrap();
    let before = record();
    let output = run(&["plugins", "validate", plugin_id, "--json"]);
    assert_eq!(output.status.code(), Some(3), "{output:?}");
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["error"]["code"], "host_config_missing");
    assert_eq!(record(), before);

    for (config, expected) in [
        (declaration.clone(), "requires integrity.signature"),
        (policy.to_owned(), "Restore its `[[plugins.dynamic]]` entry"),
        (
            format!("{declaration}\n{policy}"),
            "\"port\" is a required property",
        ),
        (
            format!("{declaration}\n[plugins.dynamic.config]\nport = 'private-value'\n\n{policy}"),
            "integer",
        ),
    ] {
        std::fs::write(&plugin_config, config).unwrap();
        let output = run(&["plugins", "enable", plugin_id]);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(3), "{output:?}");
        assert!(
            stderr.contains(plugin_id) && stderr.contains(expected),
            "{stderr}"
        );
        assert!(!stderr.contains("private-value"), "{stderr}");
        let state = record();
        assert_eq!(state["spec"]["enabled"], false);
        assert_eq!(state["metadata"]["generation"], generation);
    }

    std::fs::write(
        &plugin_config,
        format!("{declaration}\n[plugins.dynamic.config]\nport = 8080\n\n{policy}"),
    )
    .unwrap();
    let output = run(&["plugins", "validate", plugin_id]);
    assert!(output.status.success(), "{output:?}");
    let output = run(&["plugins", "enable", plugin_id]);
    assert!(output.status.success(), "{output:?}");
    assert_eq!(record()["spec"]["enabled"], true);

    check_plugin_without_schema_dialect(run, &plugin_dir, plugin_id);
    assert_eq!(record()["spec"]["enabled"], true);
}

fn check_plugin_without_schema_dialect(
    run: impl Fn(&[&str]) -> std::process::Output,
    plugin_dir: &Path,
    plugin_id: &str,
) {
    let output = run(&["plugins", "disable", plugin_id]);
    assert!(output.status.success(), "{output:?}");
    std::fs::write(
        plugin_dir.join("config.schema.json"),
        r#"{
            "type": "object",
            "required": ["port"],
            "properties": {"port": {"type": "integer"}},
            "x-nemo-relay-order": 42
        }"#,
    )
    .unwrap();
    let output = run(&["plugins", "validate", plugin_dir.to_str().unwrap()]);
    assert!(output.status.success(), "{output:?}");
    let output = run(&["plugins", "validate", plugin_id]);
    assert!(output.status.success(), "{output:?}");
    let output = run(&["plugins", "enable", plugin_id]);
    assert!(output.status.success(), "{output:?}");
}

#[test]
fn cli_plugins_validate_id_explains_native_incompatibility_with_and_without_config_errors() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    for api in ["v1.0", "1", "v2.0"] {
        let temp = tempfile::tempdir().unwrap();
        let plugin_dir = temp.path().join("plugin");
        let plugin_id = "acme.native-validation";
        write_native_dynamic_plugin_manifest(&plugin_dir, plugin_id, api);
        std::fs::write(
            plugin_dir.join("config.schema.json"),
            r#"{
                "$schema": "http://json-schema.org/draft-07/schema#",
                "type": "object",
                "properties": {
                    "token": {"type": "string", "writeOnly": true},
                    "url": {"type": "string"}
                },
                "oneOf": [{"required": ["token"]}, {"required": ["url"]}]
            }"#,
        )
        .unwrap();
        let runtime_config = temp.path().join("config.toml");
        std::fs::write(&runtime_config, "").unwrap();
        let plugin_config = temp.path().join("plugins.toml");
        for invalid_config in [false, true] {
            let extra = if invalid_config {
                "url = 'private-url'\n"
            } else {
                ""
            };
            std::fs::write(
                &plugin_config,
                format!(
                    "[[plugins.dynamic]]\nmanifest = {}\n[plugins.dynamic.config]\ntoken = 'private-token'\n{extra}\n[plugins.policy.defaults]\nattestation = 'integrity_only'\n",
                    toml_basic_string(plugin_dir.join("relay-plugin.toml").to_str().unwrap()),
                ),
            )
            .unwrap();
            for json in [false, true] {
                let mut command = Command::new(gateway_bin());
                command
                    .current_dir(temp.path())
                    .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
                    .env("HOME", temp.path())
                    .args(["--log-level", "error"])
                    .arg("--config")
                    .arg(&runtime_config)
                    .arg("--plugin-config-path")
                    .arg(&plugin_config)
                    .args(["plugins", "validate", plugin_id]);
                if json {
                    command.arg("--json");
                }
                let output = command.output().unwrap();
                let text = format!(
                    "{}{}",
                    String::from_utf8_lossy(&output.stdout),
                    String::from_utf8_lossy(&output.stderr)
                );
                assert_eq!(
                    output.status.success(),
                    !invalid_config && api == "v1.0",
                    "{api}: {text}"
                );
                assert_eq!(text.contains("native API"), api != "v1.0", "{api}: {text}");
                assert_eq!(text.contains("oneOf"), invalid_config, "{api}: {text}");
                assert!(!text.contains("private-token"), "{text}");
                assert!(!text.contains("private-url"), "{text}");
                if json && !invalid_config {
                    let response: serde_json::Value =
                        serde_json::from_slice(&output.stdout).unwrap();
                    assert_eq!(response["data"]["valid"], api == "v1.0");
                    let errors = response["data"]["errors"].as_array().unwrap();
                    assert_eq!(errors.is_empty(), api == "v1.0", "{response}");
                }
            }
        }
    }
}

fn set_registered_legacy_plugin_compatibility(root: &Path, native_id: &str, worker_id: &str) {
    let state_path = root.join(".dynamic-plugins.json");
    let mut state: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&state_path).unwrap()).unwrap();
    let records = state["records"].as_array_mut().unwrap();
    for (id, kind, field, version) in [
        (native_id, "rust_dynamic", "native_api", "1"),
        (worker_id, "worker", "worker_protocol", "grpc-v1"),
    ] {
        let record = records
            .iter_mut()
            .find(|record| record["metadata"]["id"] == id)
            .unwrap();
        record["compatibility"][kind][field] = version.into();
    }
    std::fs::write(&state_path, serde_json::to_vec(&state).unwrap()).unwrap();
}

#[test]
fn cli_legacy_plugin_compatibility_is_visible_at_startup_and_fails_validation() {
    let temp = tempfile::tempdir().unwrap();
    let runtime_config = temp.path().join("config.toml");
    std::fs::write(&runtime_config, "").unwrap();
    let plugin_config = temp.path().join("plugins.toml");
    let policy =
        "[plugins.policy.defaults]\nstartup = 'optional'\nattestation = 'integrity_only'\n";
    std::fs::write(&plugin_config, policy).unwrap();
    let native = temp.path().join("native");
    let worker = temp.path().join("worker");
    let native_id = "acme.legacy-native";
    let worker_id = "acme.legacy-worker";
    write_native_dynamic_plugin_manifest(&native, native_id, "v1.0");
    write_dynamic_plugin_manifest(&worker, worker_id);

    let cli = || {
        let mut command = Command::new(gateway_bin());
        command
            .current_dir(temp.path())
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .env("HOME", temp.path())
            .env(
                "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
                temp.path().join("system"),
            )
            .arg("--config")
            .arg(&runtime_config)
            .arg("--plugin-config-path")
            .arg(&plugin_config);
        command
    };
    for (id, dir) in [(native_id, &native), (worker_id, &worker)] {
        let add = cli().args(["plugins", "add"]).arg(dir).output().unwrap();
        assert!(
            add.status.success(),
            "{}",
            String::from_utf8_lossy(&add.stderr)
        );
        let enable = cli().args(["plugins", "enable", id]).output().unwrap();
        assert!(
            enable.status.success(),
            "{}",
            String::from_utf8_lossy(&enable.stderr)
        );
    }

    write_native_dynamic_plugin_manifest(&native, native_id, "1");
    let worker_manifest = worker.join("relay-plugin.toml");
    let legacy_worker = std::fs::read_to_string(&worker_manifest)
        .unwrap()
        .replace("nvidia.nemo.relay.worker.v1", "grpc-v1");
    std::fs::write(&worker_manifest, legacy_worker).unwrap();
    set_registered_legacy_plugin_compatibility(temp.path(), native_id, worker_id);

    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = probe.local_addr().unwrap();
    drop(probe);
    let gateway = ChildGuard::new(
        cli()
            .args(["--bind", &address.to_string(), "gateway", "start"])
            .stdout(Stdio::null())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    wait_for_port_open(address);
    let output = gateway.finish();
    let stderr = String::from_utf8_lossy(&output.stderr);
    for (id, reason) in [
        (native_id, "native API 1 is obsolete"),
        (worker_id, "grpc-v1"),
    ] {
        assert_eq!(
            stderr
                .matches(&format!("Skipping enabled dynamic plugin '{id}'"))
                .count(),
            1,
            "{stderr}"
        );
        assert!(stderr.contains(reason), "{stderr}");
    }

    for (id, dir, reason) in [
        (native_id, &native, "native API 1 is obsolete"),
        (worker_id, &worker, "worker_protocol"),
    ] {
        let manifest = dir.join("relay-plugin.toml");
        for target in [id, manifest.to_str().unwrap()] {
            let args = ["plugins", "validate", target];
            let output = cli().args(args).output().unwrap();
            let stdout = String::from_utf8_lossy(&output.stdout);
            assert_eq!(output.status.code(), Some(1), "{output:?}");
            assert!(stdout.contains(reason), "{stdout}");

            let output = cli().args(args).arg("--json").output().unwrap();
            assert_eq!(output.status.code(), Some(1), "{output:?}");
            let response: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(response["data"]["valid"], false);
            assert!(
                response["data"]["errors"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|error| error.as_str().unwrap().contains(reason)),
                "{response}"
            );
        }
    }

    let mut config: toml::Value =
        toml::from_str(&std::fs::read_to_string(&plugin_config).unwrap()).unwrap();
    // Omitted startup policy must use the same required default as validation.
    config["plugins"]["policy"]["defaults"]
        .as_table_mut()
        .unwrap()
        .remove("startup");
    std::fs::write(&plugin_config, toml::to_string(&config).unwrap()).unwrap();
    let output = wait_child_with_output(
        cli()
            .args(["--bind", &address.to_string(), "gateway", "start"])
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
    );
    assert!(!output.status.success(), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("required dynamic plugin startup preflight failed"),
        "{stderr}"
    );
    assert!(
        stderr.contains(native_id) && stderr.contains(worker_id),
        "{stderr}"
    );
}

#[test]
fn cli_plugins_enable_warns_about_native_incompatibility_without_changing_enabled_state() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugin");
    let plugin_id = "acme.native-enable";
    let runtime_config = temp.path().join("config.toml");
    std::fs::write(&runtime_config, "").unwrap();
    let plugin_config = temp.path().join("plugins.toml");
    std::fs::write(
        &plugin_config,
        format!(
            "[[plugins.dynamic]]\nmanifest = {}\n[plugins.policy.defaults]\nattestation = 'integrity_only'\n",
            toml_basic_string(plugin_dir.join("relay-plugin.toml").to_str().unwrap()),
        ),
    )
    .unwrap();
    let run = |args: &[&str]| {
        Command::new(gateway_bin())
            .current_dir(temp.path())
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .env("HOME", temp.path())
            .args(["--log-level", "error"])
            .arg("--config")
            .arg(&runtime_config)
            .arg("--plugin-config-path")
            .arg(&plugin_config)
            .args(args)
            .output()
            .unwrap()
    };
    let mut generation = None;
    // A repeated enable and a repaired manifest must retain the same desired state.
    for api in ["1", "1", "v1.0"] {
        write_native_dynamic_plugin_manifest(&plugin_dir, plugin_id, api);
        let output = run(&["plugins", "enable", plugin_id]);
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(output.status.success(), "{stderr}");
        assert_eq!(
            String::from_utf8_lossy(&output.stdout).trim(),
            format!("Enabled dynamic plugin {plugin_id}")
        );
        assert_eq!(stderr.contains("warning:"), api != "v1.0", "{stderr}");
        if api != "v1.0" {
            assert!(stderr.contains("native API 1 is obsolete"), "{stderr}");
            assert!(stderr.contains("cannot load"), "{stderr}");
        }
        let state: serde_json::Value = serde_json::from_slice(
            &std::fs::read(temp.path().join(".dynamic-plugins.json")).unwrap(),
        )
        .unwrap();
        let data = &state["records"][0];
        assert_eq!(data["spec"]["enabled"], true);
        assert_eq!(
            data["status"]["validation"]["compatibility"],
            if api == "v1.0" { "valid" } else { "invalid" }
        );
        if api == "v1.0" {
            assert!(data["status"]["last_error"].is_null());
        } else {
            assert_eq!(
                data["status"]["last_error"]["code"],
                "native_api_unsupported"
            );
        }
        let current_generation = data["metadata"]["generation"].as_u64().unwrap();
        if let Some(previous) = generation {
            assert_eq!(current_generation, previous);
        }
        generation = Some(current_generation);
    }
}

#[test]
fn cli_plugins_validate_json_emits_versioned_success_output() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugins").join("acme");
    let user_config_dir = temp.path().join("xdg").join("nemo-relay");
    std::fs::create_dir_all(&user_config_dir).unwrap();
    write_dynamic_plugin_manifest_with_options(
        &plugin_dir,
        "acme.cli-json",
        &["plugin_worker"],
        Some("plugin.py.sig"),
    );
    let trusted_public_key = write_detached_ed25519_signature(&plugin_dir, "plugin.py.sig");
    std::fs::write(
        user_config_dir.join("plugins.toml"),
        format!(
            "[plugins.policy.defaults]\ntrusted_public_keys = [{}]\n",
            toml_basic_string(&trusted_public_key)
        ),
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "validate"])
        .arg(&plugin_dir)
        .arg("--json")
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(parsed["schema_version"], 1);
    assert_eq!(parsed["ok"], true);
    assert_eq!(parsed["command"], "plugins validate");
    assert_eq!(parsed["data"]["target_kind"], "path");
    assert_eq!(parsed["data"]["resolved_plugin_id"], "acme.cli-json");
    assert_eq!(parsed["data"]["valid"], true);
    assert_eq!(parsed["data"]["policy_state"], "valid");
    assert_eq!(parsed["data"]["startup_class"], "required");
    assert_eq!(parsed["data"]["attestation_mode"], "signature_required");
}

#[test]
fn cli_plugins_validate_rejects_malformed_python_entrypoints_by_path_and_id() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let cwd = temp.path().join("workdir");
    let plugin_dir = cwd.join("plugins").join("acme");
    let config_dir = temp.path().join("xdg/nemo-relay");
    let plugin_id = "acme.invalid-python-entrypoint";
    std::fs::create_dir_all(&config_dir).unwrap();
    write_python_dynamic_plugin_manifest(&plugin_dir, plugin_id);
    std::fs::write(
        config_dir.join("plugins.toml"),
        format!(
            "[[plugins.dynamic]]\nmanifest = {}\n",
            toml_basic_string(plugin_dir.to_string_lossy().as_ref())
        ),
    )
    .unwrap();

    let manifest_path = plugin_dir.join("relay-plugin.toml");
    let manifest = std::fs::read_to_string(&manifest_path).unwrap();
    std::fs::write(
        manifest_path,
        manifest.replace("entrypoint = \"plugin:main\"", "entrypoint = \"plugin\""),
    )
    .unwrap();

    for target in [
        plugin_dir.to_string_lossy().into_owned(),
        plugin_id.to_owned(),
    ] {
        let output = Command::new(gateway_bin())
            .current_dir(&cwd)
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .env("HOME", temp.path())
            .args(["plugins", "validate", &target, "--json"])
            .output()
            .unwrap();

        assert!(
            !output.status.success(),
            "malformed Python entrypoint unexpectedly validated for {target}"
        );
        let parsed: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        assert_eq!(parsed["command"], "plugins validate");
        assert!(
            parsed["error"]["message"]
                .as_str()
                .unwrap()
                .contains("module:function form"),
            "{}",
            String::from_utf8_lossy(&output.stdout)
        );
    }
}

#[test]
fn cli_plugins_list_json_emits_empty_versioned_success_output() {
    let temp = tempfile::tempdir().unwrap();
    let config_path = temp.path().join("config.toml");
    std::fs::write(&config_path, "").unwrap();
    let output = Command::new(gateway_bin())
        .current_dir(temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args([
            "--config",
            config_path.to_str().unwrap(),
            "plugins",
            "list",
            "--json",
        ])
        .output()
        .unwrap();

    assert!(output.status.success());
    let parsed: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(parsed["schema_version"], 1);
    assert_eq!(parsed["ok"], true);
    assert_eq!(parsed["command"], "plugins list");
    assert_eq!(parsed["data"], serde_json::json!([]));
}

#[test]
fn cli_plugins_inspect_json_missing_plugin_emits_not_found_error() {
    let temp = tempfile::tempdir().unwrap();
    let output = Command::new(gateway_bin())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "inspect", "missing.plugin", "--json"])
        .output()
        .unwrap();

    assert_eq!(output.status.code(), Some(2));
    let parsed: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(parsed["schema_version"], 1);
    assert_eq!(parsed["ok"], false);
    assert_eq!(parsed["command"], "plugins inspect");
    assert_eq!(parsed["error"]["code"], "not_found");
    assert_eq!(parsed["error"]["kind"], "not_found");
}

#[test]
fn cli_plugins_list_all_json_includes_tombstoned_records() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let cwd = temp.path().join("workdir");
    let plugin_dir = cwd.join("plugins").join("acme");
    std::fs::create_dir_all(&cwd).unwrap();
    write_dynamic_plugin_manifest(&plugin_dir, "acme.tombstoned");
    approve_plugin_fixture(temp.path(), &plugin_dir, "acme.tombstoned");

    let add = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "add", "--user"])
        .arg(&plugin_dir)
        .output()
        .unwrap();
    assert!(
        add.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&add.stderr)
    );

    let remove = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "remove", "acme.tombstoned"])
        .output()
        .unwrap();
    assert!(
        remove.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&remove.stderr)
    );

    let list = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "list", "--all", "--json"])
        .output()
        .unwrap();

    assert!(
        list.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&list.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&list.stdout).unwrap();
    assert_eq!(parsed["schema_version"], 1);
    assert_eq!(parsed["ok"], true);
    assert_eq!(parsed["command"], "plugins list");
    assert_eq!(parsed["data"][0]["id"], "acme.tombstoned");
    assert_eq!(parsed["data"][0]["tombstoned"], true);
    assert_eq!(parsed["data"][0]["runtime_state"], "tombstoned");
    assert_eq!(parsed["data"][0]["policy_state"], "valid");
    assert_eq!(parsed["data"][0]["startup_class"], "optional");
    assert_eq!(parsed["data"][0]["attestation_mode"], "integrity_only");
}

#[test]
fn cli_plugins_validate_json_reports_blocked_policy_for_path_target() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugins").join("acme");
    let xdg = temp.path().join("xdg");
    let user_config_dir = xdg.join("nemo-relay");
    std::fs::create_dir_all(&user_config_dir).unwrap();
    write_dynamic_plugin_manifest(&plugin_dir, "acme.cli-blocked-path");
    std::fs::write(
        user_config_dir.join("plugins.toml"),
        r#"
[plugins.policy.defaults]
allowed = false
"#,
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(temp.path())
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .args(["plugins", "validate"])
        .arg(&plugin_dir)
        .arg("--json")
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(parsed["ok"], true);
    assert_eq!(parsed["data"]["target_kind"], "path");
    assert_eq!(parsed["data"]["valid"], false);
    assert_eq!(parsed["data"]["policy_state"], "invalid");
    assert_eq!(parsed["data"]["startup_class"], "required");
    assert_eq!(parsed["data"]["attestation_mode"], "signature_required");
    assert!(
        parsed["data"]["errors"][0]
            .as_str()
            .unwrap()
            .contains("blocked by host policy")
    );
}

#[test]
fn cli_doctor_reports_dynamic_only_plugin_configuration_consistently() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("config.toml");
    std::fs::write(&config, "").unwrap();
    write_dynamic_plugin_manifest(&temp.path().join("plugin"), "acme.doctor-dynamic");
    std::fs::write(
        temp.path().join("plugins.toml"),
        r#"
[plugins.policy.defaults]
startup = "optional"
attestation = "integrity_only"

[[plugins.dynamic]]
manifest = "plugin/relay-plugin.toml"
"#,
    )
    .unwrap();

    for json in [false, true] {
        let mut command = Command::new(gateway_bin());
        command
            .current_dir(temp.path())
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .env("HOME", temp.path())
            .arg("--config")
            .arg(&config)
            .args(["doctor", "--offline"]);
        if json {
            command.arg("--json");
        }
        let output = command.output().unwrap();
        let stdout = String::from_utf8_lossy(&output.stdout);
        assert!(!stdout.contains("plugins.toml not configured"), "{stdout}");
        assert!(
            stdout.contains("no static plugin components configured"),
            "{stdout}"
        );
        assert!(
            stdout.contains("core plugin-host validation passed for 1 dynamic plugin(s)"),
            "{stdout}"
        );
        if json {
            let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(
                report["configuration"]["dynamic_plugins"]
                    .as_array()
                    .unwrap()
                    .len(),
                1
            );
        }
    }
}

#[test]
fn cli_plugins_validate_applies_secure_defaults_when_policy_omits_them() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugins").join("acme");
    write_dynamic_plugin_manifest(&plugin_dir, "acme.cli-unsigned-default");

    let output = Command::new(gateway_bin())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "validate"])
        .arg(&plugin_dir)
        .arg("--json")
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(parsed["data"]["valid"], false);
    assert_eq!(parsed["data"]["startup_class"], "required");
    assert_eq!(parsed["data"]["attestation_mode"], "signature_required");
    assert!(
        parsed["data"]["errors"][0]
            .as_str()
            .unwrap()
            .contains("requires integrity.signature")
    );
}

#[test]
fn cli_plugin_diagnostics_apply_secure_defaults_for_installed_id_target() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let cwd = temp.path().join("workdir");
    let plugin_dir = cwd.join("plugins").join("acme");
    std::fs::create_dir_all(&cwd).unwrap();
    write_dynamic_plugin_manifest(&plugin_dir, "acme.cli-unsigned-id");
    approve_plugin_fixture(temp.path(), &plugin_dir, "acme.cli-unsigned-id");

    let add = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "add", "--user"])
        .arg(&plugin_dir)
        .output()
        .unwrap();
    assert!(
        add.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&add.stderr)
    );

    clear_fixture_plugin_approval(temp.path());
    let validate = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "validate", "acme.cli-unsigned-id", "--json"])
        .output()
        .unwrap();

    assert!(
        validate.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&validate.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&validate.stdout).unwrap();
    assert_eq!(parsed["data"]["target_kind"], "plugin_id");
    assert_eq!(parsed["data"]["valid"], false);
    assert_eq!(parsed["data"]["startup_class"], "required");
    assert_eq!(parsed["data"]["attestation_mode"], "signature_required");
    assert!(
        parsed["data"]["errors"][0]
            .as_str()
            .unwrap()
            .contains("requires integrity.signature")
    );

    for args in [
        vec!["plugins", "list", "--json"],
        vec!["plugins", "list", "--user", "--json"],
        vec!["plugins", "inspect", "acme.cli-unsigned-id", "--json"],
    ] {
        let output = Command::new(gateway_bin())
            .current_dir(&cwd)
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .env("HOME", temp.path())
            .args(&args)
            .output()
            .unwrap();
        assert!(output.status.success(), "{args:?}: {output:?}");
        let response: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let data = if args[1] == "list" {
            &response["data"][0]
        } else {
            &response["data"]
        };
        assert_eq!(data["startup_class"], "required", "{response}");
        assert_eq!(data["attestation_mode"], "signature_required", "{response}");
        if args[1] == "list" {
            assert_eq!(data["validation_state"], "invalid", "{response}");
        } else {
            assert_eq!(
                data["status"]["validation"]["authenticity"], "invalid",
                "{response}"
            );
        }
    }
}

#[test]
fn cli_plugins_validate_json_reports_verified_signature_for_path_target() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugins").join("acme");
    let xdg = temp.path().join("xdg");
    let user_config_dir = xdg.join("nemo-relay");
    std::fs::create_dir_all(&user_config_dir).unwrap();
    write_dynamic_plugin_manifest_with_options(
        &plugin_dir,
        "acme.cli-signed-path",
        &["plugin_worker"],
        Some("plugin.py.sig"),
    );
    let trusted_public_key = write_detached_ed25519_signature(&plugin_dir, "plugin.py.sig");
    std::fs::write(
        user_config_dir.join("plugins.toml"),
        format!(
            concat!(
                "[plugins.policy.defaults]\n",
                "attestation = \"signature_required\"\n",
                "trusted_public_keys = [{}]\n"
            ),
            toml_basic_string(&trusted_public_key)
        ),
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .args(["plugins", "validate"])
        .arg(&plugin_dir)
        .arg("--json")
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(parsed["ok"], true);
    assert_eq!(parsed["data"]["valid"], true);
    assert_eq!(parsed["data"]["attestation_mode"], "signature_required");
    assert_eq!(parsed["data"]["authenticity_state"], "valid");
}

#[test]
fn cli_plugins_validate_json_reports_invalid_signature_for_wrong_trusted_key() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugins").join("acme");
    let xdg = temp.path().join("xdg");
    let user_config_dir = xdg.join("nemo-relay");
    std::fs::create_dir_all(&user_config_dir).unwrap();
    write_dynamic_plugin_manifest_with_options(
        &plugin_dir,
        "acme.cli-signed-wrong-key",
        &["plugin_worker"],
        Some("plugin.py.sig"),
    );
    write_detached_ed25519_signature(&plugin_dir, "plugin.py.sig");
    let wrong_public_key = generate_ed25519_public_key();
    std::fs::write(
        user_config_dir.join("plugins.toml"),
        format!(
            concat!(
                "[plugins.policy.defaults]\n",
                "attestation = \"signature_required\"\n",
                "trusted_public_keys = [{}]\n"
            ),
            toml_basic_string(&wrong_public_key)
        ),
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .args(["plugins", "validate"])
        .arg(&plugin_dir)
        .arg("--json")
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(parsed["ok"], true);
    assert_eq!(parsed["data"]["valid"], false);
    assert_eq!(parsed["data"]["attestation_mode"], "signature_required");
    assert_eq!(parsed["data"]["authenticity_state"], "invalid");
    assert!(
        parsed["data"]["errors"]
            .as_array()
            .unwrap()
            .iter()
            .any(|value| value
                .as_str()
                .unwrap()
                .contains("failed signature verification"))
    );
}

#[test]
fn cli_plugins_list_json_reports_blocked_policy_for_installed_plugin() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let cwd = temp.path().join("workdir");
    let plugin_dir = cwd.join("plugins").join("acme");
    let config_dir = temp.path().join("xdg/nemo-relay");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    write_dynamic_plugin_manifest(&plugin_dir, "acme.cli-blocked-list");
    approve_plugin_fixture(temp.path(), &plugin_dir, "acme.cli-blocked-list");

    let add = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "add", "--user"])
        .arg(&plugin_dir)
        .output()
        .unwrap();
    assert!(
        add.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&add.stderr)
    );
    let state_path = config_dir.join(".dynamic-plugins.json");
    let persisted_state_before_list = std::fs::read(&state_path).unwrap();

    std::fs::write(
        config_dir.join("plugins.toml"),
        format!(
            concat!(
                "[[plugins.dynamic]]\n",
                "manifest = {}\n\n",
                "[plugins.policy.defaults]\n",
                "startup = \"required\"\n",
                "attestation = \"signature_required\"\n",
                "allowed = false\n"
            ),
            toml_basic_string(plugin_dir.to_string_lossy().as_ref())
        ),
    )
    .unwrap();

    let list = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "list", "--json"])
        .output()
        .unwrap();

    assert!(
        list.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&list.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&list.stdout).unwrap();
    assert_eq!(parsed["ok"], true);
    assert_eq!(parsed["data"][0]["id"], "acme.cli-blocked-list");
    assert_eq!(parsed["data"][0]["validation_state"], "invalid");
    assert_eq!(parsed["data"][0]["policy_state"], "invalid");
    assert_eq!(parsed["data"][0]["startup_class"], "required");
    assert_eq!(parsed["data"][0]["attestation_mode"], "signature_required");
    assert_eq!(parsed["data"][0]["last_error"]["phase"], "policy");

    assert_eq!(
        std::fs::read(&state_path).unwrap(),
        persisted_state_before_list,
        "plugins list should report refreshed status without persisting it"
    );
}

#[test]
fn cli_plugins_list_json_reports_invalid_trust_in_validation_state() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let cwd = temp.path().join("workdir");
    let plugin_dir = cwd.join("plugins").join("acme");
    let config_dir = temp.path().join("xdg/nemo-relay");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    write_dynamic_plugin_manifest(&plugin_dir, "acme.cli-trust-list");
    approve_plugin_fixture(temp.path(), &plugin_dir, "acme.cli-trust-list");

    let add = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "add", "--user"])
        .arg(&plugin_dir)
        .output()
        .unwrap();
    assert!(
        add.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&add.stderr)
    );

    std::fs::write(
        config_dir.join("plugins.toml"),
        format!(
            concat!(
                "[[plugins.dynamic]]\n",
                "manifest = {}\n\n",
                "[plugins.policy.defaults]\n",
                "startup = \"required\"\n",
                "attestation = \"signature_required\"\n"
            ),
            toml_basic_string(plugin_dir.to_string_lossy().as_ref())
        ),
    )
    .unwrap();

    let list = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "list", "--json"])
        .output()
        .unwrap();

    assert!(
        list.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&list.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&list.stdout).unwrap();
    assert_eq!(parsed["ok"], true);
    assert_eq!(parsed["data"][0]["id"], "acme.cli-trust-list");
    assert_eq!(parsed["data"][0]["validation_state"], "invalid");
    assert_eq!(parsed["data"][0]["policy_state"], "valid");
    assert_eq!(parsed["data"][0]["attestation_mode"], "signature_required");
    assert_eq!(parsed["data"][0]["last_error"]["phase"], "validation");
}

#[test]
fn cli_plugins_validate_json_reports_blocked_policy_for_installed_id_target() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let cwd = temp.path().join("workdir");
    let plugin_dir = cwd.join("plugins").join("acme");
    let config_dir = temp.path().join("xdg/nemo-relay");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    write_dynamic_plugin_manifest(&plugin_dir, "acme.cli-blocked-id");
    approve_plugin_fixture(temp.path(), &plugin_dir, "acme.cli-blocked-id");

    let add = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "add", "--user"])
        .arg(&plugin_dir)
        .output()
        .unwrap();
    assert!(
        add.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&add.stderr)
    );

    std::fs::write(
        config_dir.join("plugins.toml"),
        format!(
            concat!(
                "[[plugins.dynamic]]\n",
                "manifest = {}\n\n",
                "[plugins.policy.defaults]\n",
                "startup = \"required\"\n",
                "attestation = \"signature_required\"\n",
                "allowed = false\n"
            ),
            toml_basic_string(plugin_dir.to_string_lossy().as_ref())
        ),
    )
    .unwrap();

    let validate = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "validate", "acme.cli-blocked-id", "--json"])
        .output()
        .unwrap();

    assert!(
        validate.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&validate.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&validate.stdout).unwrap();
    assert_eq!(parsed["ok"], true);
    assert_eq!(parsed["data"]["target_kind"], "plugin_id");
    assert_eq!(parsed["data"]["valid"], false);
    assert_eq!(parsed["data"]["policy_state"], "invalid");
    assert_eq!(parsed["data"]["startup_class"], "required");
    assert_eq!(parsed["data"]["attestation_mode"], "signature_required");
    assert_eq!(parsed["data"]["desired_enabled"], false);
    assert!(
        parsed["data"]["errors"][0]
            .as_str()
            .unwrap()
            .contains("blocked by host policy")
    );
}

#[test]
fn cli_plugins_inspect_json_emits_installed_plugin_details() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let cwd = temp.path().join("workdir");
    let plugin_dir = cwd.join("plugins").join("acme");
    std::fs::create_dir_all(&cwd).unwrap();
    write_dynamic_plugin_manifest(&plugin_dir, "acme.inspect-json");
    approve_plugin_fixture(temp.path(), &plugin_dir, "acme.inspect-json");

    let add = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "add", "--user"])
        .arg(&plugin_dir)
        .output()
        .unwrap();
    assert!(
        add.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&add.stderr)
    );

    clear_fixture_plugin_approval(temp.path());
    let inspect = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "inspect", "acme.inspect-json", "--json"])
        .output()
        .unwrap();

    assert!(
        inspect.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&inspect.stdout).unwrap();
    assert_eq!(parsed["schema_version"], 1);
    assert_eq!(parsed["ok"], true);
    assert_eq!(parsed["command"], "plugins inspect");
    assert_eq!(parsed["target"], "acme.inspect-json");
    assert_eq!(parsed["data"]["id"], "acme.inspect-json");
    assert_eq!(parsed["data"]["kind"], "worker");
    assert_eq!(parsed["data"]["scope"], "user");
    assert_eq!(parsed["data"]["policy_state"], "valid");
    assert_eq!(parsed["data"]["startup_class"], "required");
    assert_eq!(parsed["data"]["attestation_mode"], "signature_required");
    assert_eq!(parsed["data"]["host_config_status"], "absent");
    assert!(parsed["data"]["source"]["manifest_ref"].is_string());
}

#[test]
fn cli_plugins_inspect_json_reports_blocked_policy_for_installed_plugin() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let cwd = temp.path().join("workdir");
    let plugin_dir = cwd.join("plugins").join("acme");
    let config_dir = temp.path().join("xdg/nemo-relay");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    write_dynamic_plugin_manifest(&plugin_dir, "acme.inspect-blocked");
    approve_plugin_fixture(temp.path(), &plugin_dir, "acme.inspect-blocked");

    let add = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "add", "--user"])
        .arg(&plugin_dir)
        .output()
        .unwrap();
    assert!(
        add.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&add.stderr)
    );

    std::fs::write(
        config_dir.join("plugins.toml"),
        format!(
            concat!(
                "[[plugins.dynamic]]\n",
                "manifest = {}\n\n",
                "[plugins.policy.defaults]\n",
                "startup = \"required\"\n",
                "attestation = \"signature_required\"\n",
                "allowed = false\n"
            ),
            toml_basic_string(plugin_dir.to_string_lossy().as_ref())
        ),
    )
    .unwrap();

    let validate = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "validate", "acme.inspect-blocked"])
        .output()
        .unwrap();
    assert!(
        validate.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&validate.stderr)
    );

    let inspect = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "inspect", "acme.inspect-blocked", "--json"])
        .output()
        .unwrap();

    assert!(
        inspect.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&inspect.stderr)
    );
    let parsed: serde_json::Value = serde_json::from_slice(&inspect.stdout).unwrap();
    assert_eq!(parsed["data"]["id"], "acme.inspect-blocked");
    assert_eq!(parsed["data"]["policy_state"], "invalid");
    assert_eq!(parsed["data"]["startup_class"], "required");
    assert_eq!(parsed["data"]["attestation_mode"], "signature_required");
    assert_eq!(parsed["data"]["status"]["last_error"]["phase"], "policy");
}

#[test]
fn cli_plugins_mutation_commands_emit_terse_confirmation_output() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let cwd = temp.path().join("workdir");
    let plugin_dir = cwd.join("plugins").join("acme");
    std::fs::create_dir_all(&cwd).unwrap();
    write_dynamic_plugin_manifest(&plugin_dir, "acme.mutate-output");
    approve_plugin_fixture(temp.path(), &plugin_dir, "acme.mutate-output");

    let add = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "add", "--user"])
        .arg(&plugin_dir)
        .output()
        .unwrap();
    assert!(
        add.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&add.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&add.stdout).trim(),
        "Added dynamic plugin acme.mutate-output"
    );

    let config = temp.path().join("xdg/nemo-relay/plugins.toml");
    let declaration = std::fs::read_to_string(&config).unwrap();
    std::fs::write(
        &config,
        format!("{declaration}\n[plugins.policy.defaults]\nattestation = 'integrity_only'\n"),
    )
    .unwrap();
    let enable = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .env_remove("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG")
        .args(["plugins", "enable", "acme.mutate-output"])
        .output()
        .unwrap();
    assert!(
        enable.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&enable.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&enable.stdout).trim(),
        "Enabled dynamic plugin acme.mutate-output"
    );

    let disable = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "disable", "acme.mutate-output"])
        .output()
        .unwrap();
    assert!(
        disable.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&disable.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&disable.stdout).trim(),
        "Disabled dynamic plugin acme.mutate-output"
    );

    let remove = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "remove", "acme.mutate-output"])
        .output()
        .unwrap();
    assert!(
        remove.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&remove.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&remove.stdout).trim(),
        "Removed dynamic plugin acme.mutate-output"
    );

    let revive = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "add", "--user"])
        .arg(&plugin_dir)
        .output()
        .unwrap();
    assert!(
        revive.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&revive.stderr)
    );
    assert_eq!(
        String::from_utf8_lossy(&revive.stdout).trim(),
        "Revived dynamic plugin acme.mutate-output"
    );
}

#[test]
fn cli_plugins_validate_and_enable_refuse_tombstoned_plugins() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let cwd = temp.path().join("workdir");
    let plugin_dir = cwd.join("plugins").join("acme");
    std::fs::create_dir_all(&cwd).unwrap();
    write_dynamic_plugin_manifest(&plugin_dir, "acme.tombstone-enable");
    approve_plugin_fixture(temp.path(), &plugin_dir, "acme.tombstone-enable");

    let add = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "add", "--user"])
        .arg(&plugin_dir)
        .output()
        .unwrap();
    assert!(
        add.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&add.stderr)
    );

    let remove = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "remove", "acme.tombstone-enable"])
        .output()
        .unwrap();
    assert!(
        remove.status.success(),
        "stderr was:\n{}",
        String::from_utf8_lossy(&remove.stderr)
    );

    for command in ["validate", "enable"] {
        let output = Command::new(gateway_bin())
            .current_dir(&cwd)
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .env("HOME", temp.path())
            .args(["plugins", command, "acme.tombstone-enable"])
            .output()
            .unwrap();
        assert_eq!(output.status.code(), Some(3), "{command}: {output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("tombstoned") && stderr.contains("plugins add"),
            "{stderr}"
        );
    }
}

#[test]
fn cli_completions_prints_script_for_requested_shell() {
    let output = Command::new(gateway_bin())
        .args(["completions", "zsh"])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("#compdef nemo-relay") || stdout.contains("_nemo-relay"));
}

#[test]
fn cli_completions_exits_quietly_when_output_pipe_is_closed() {
    for shell in ["bash", "zsh", "fish"] {
        let (reader, writer) = std::io::pipe().unwrap();
        drop(reader);

        let output = Command::new(gateway_bin())
            .args(["--log-level", "error", "completions", shell])
            .stdout(writer)
            .output()
            .unwrap();

        assert!(
            output.status.success(),
            "{shell}: status {}; stderr: {}",
            output.status,
            String::from_utf8_lossy(&output.stderr)
        );
        assert!(output.stderr.is_empty(), "{shell}: {:?}", output.stderr);
    }
}

#[test]
fn cli_plugins_edit_requires_tty() {
    let temp = tempfile::tempdir().unwrap();
    let output = Command::new(gateway_bin())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["plugins", "edit", "--user"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    assert!(
        String::from_utf8_lossy(&output.stderr).contains("requires a TTY"),
        "stderr was:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
fn cli_model_pricing_validate_accepts_valid_catalog() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("pricing.json");
    std::fs::write(&catalog, pricing_catalog_json("test-model")).unwrap();

    let output = Command::new(gateway_bin())
        .args(["model-pricing", "validate"])
        .arg(&catalog)
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Valid model pricing catalog"));
    assert!(stdout.contains("1 entry"));
}

#[test]
fn cli_model_pricing_validate_rejects_invalid_catalog() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("pricing.json");
    std::fs::write(
        &catalog,
        r#"{
  "version": 1,
  "entries": [{
    "provider": "test",
    "model_id": "bad-model",
    "prompt_cache": { "read_accounting": "included_in_prompt_tokens" },
    "pricing_as_of": "2026-06-05",
    "pricing_source": "test"
  }]
}"#,
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .args(["model-pricing", "validate"])
        .arg(&catalog)
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("invalid model pricing catalog"));
    assert!(stderr.contains("rates or rate_schedule"));
}

#[test]
fn cli_model_pricing_validate_reports_repeated_cache_write_duration() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("pricing.json");
    for (duration, repeated_rate) in [
        (Some(300), "cache write duration 300"),
        (None, "the cache write rate without a duration"),
    ] {
        let mut document: serde_json::Value =
            serde_json::from_str(&pricing_catalog_json("test-model")).unwrap();
        document["entries"][0]["rates"]["cache_write_rates"] = serde_json::json!([
            {"duration": duration, "per_million": 3.75},
            {"duration": duration, "per_million": 4.0}
        ]);
        std::fs::write(&catalog, document.to_string()).unwrap();

        let output = Command::new(gateway_bin())
            .args(["model-pricing", "validate"])
            .arg(&catalog)
            .output()
            .unwrap();

        assert!(!output.status.success());
        let stderr = String::from_utf8_lossy(&output.stderr);
        let expected =
            format!("model pricing entry 0 repeats {repeated_rate} at rates.cache_write_rates[1]");
        assert!(stderr.contains(&expected), "stderr was:\n{stderr}");
    }
}

#[test]
fn cli_model_pricing_validate_rejects_unknown_nested_field() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("pricing.json");
    std::fs::write(
        &catalog,
        r#"{
  "version": 1,
  "entries": [{
    "provider": "test",
    "model_id": "bad-model",
    "rates": {
      "input_per_million": 1.0,
      "output_per_million": 2.0,
      "cache_writ_per_million": 0.1
    },
    "prompt_cache": { "read_accounting": "included_in_prompt_tokens" },
    "pricing_as_of": "2026-06-05",
    "pricing_source": "test"
  }]
}"#,
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .args(["model-pricing", "validate"])
        .arg(&catalog)
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("invalid model pricing catalog"));
    assert!(stderr.contains("unknown field `cache_writ_per_million`"));
}

#[test]
fn cli_model_pricing_init_creates_user_pricing_component() {
    let temp = tempfile::tempdir().unwrap();
    let xdg = temp.path().join("xdg");

    let output = Command::new(gateway_bin())
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .args(["model-pricing", "init", "--user"])
        .output()
        .unwrap();

    assert!(output.status.success());
    let path = xdg.join("nemo-relay/plugins.toml");
    let rendered = std::fs::read_to_string(path).unwrap();
    assert!(rendered.contains("kind = \"pricing\""));
    assert!(!rendered.contains("include_bundled"));
}

#[test]
fn cli_model_pricing_add_source_validates_and_updates_user_plugin_config() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("pricing.json");
    std::fs::write(&catalog, pricing_catalog_json("custom-model")).unwrap();
    let cwd = temp.path().join("workdir");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::copy(&catalog, cwd.join("pricing.json")).unwrap();
    let canonical = std::fs::canonicalize(cwd.join("pricing.json")).unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["model-pricing", "add-source"])
        .arg("pricing.json")
        .output()
        .unwrap();

    assert!(output.status.success());
    let rendered = std::fs::read_to_string(
        temp.path()
            .join("xdg")
            .join("nemo-relay")
            .join("plugins.toml"),
    )
    .unwrap();
    assert!(rendered.contains("kind = \"pricing\""));
    assert!(rendered.contains("type = \"file\""));
    assert!(rendered.contains(canonical.to_str().unwrap()));
}

#[test]
fn cli_model_pricing_resolve_reports_source_match_and_estimate() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("pricing.json");
    let xdg = temp.path().join("xdg/nemo-relay");
    let project = temp.path().join("project");
    std::fs::create_dir_all(&xdg).unwrap();
    std::fs::create_dir_all(&project).unwrap();
    std::fs::write(&catalog, pricing_catalog_json("custom-model")).unwrap();
    std::fs::write(
        xdg.join("plugins.toml"),
        format!(
            r#"
[[components]]
kind = "pricing"

[components.config]
[[components.config.sources]]
type = "file"
path = {}
"#,
            toml_basic_string(&catalog.display().to_string())
        ),
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(&project)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args([
            "model-pricing",
            "resolve",
            "custom-model",
            "--provider",
            "test",
            "--prompt-tokens",
            "1000",
            "--completion-tokens",
            "500",
        ])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "stderr was:\n{}\nstdout was:\n{}",
        String::from_utf8_lossy(&output.stderr),
        String::from_utf8_lossy(&output.stdout)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Resolved model pricing"));
    assert!(stdout.contains(&format!("source = file:{}", catalog.display())));
    assert!(stdout.contains("provider = test"));
    assert!(stdout.contains("model = custom-model"));
    assert!(stdout.contains("estimated_total"));
    assert!(stdout.contains("currency = USD"));
}

#[test]
fn cli_model_pricing_resolve_rejects_invalid_inline_catalog() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let cwd = temp.path().join("workdir");
    let xdg = temp.path().join("xdg");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(xdg.join("nemo-relay")).unwrap();
    std::fs::write(
        xdg.join("nemo-relay/plugins.toml"),
        r#"
version = 1

[[components]]
kind = "pricing"

[[components.config.sources]]
type = "inline"

[components.config.sources.catalog]
version = 1

[[components.config.sources.catalog.entries]]
provider = "test"
model_id = "custom-model"
pricing_as_of = "2026-06-05"
pricing_source = "test"
prompt_cache = { read_accounting = "separate" }

[components.config.sources.catalog.entries.rate_schedule]
type = "prompt_token_threshold"
tiers = [
  { max_prompt_tokens = 200, rates = { input_per_million = 1.0, output_per_million = 1.0 } },
  { min_prompt_tokens = 100, rates = { input_per_million = 2.0, output_per_million = 2.0 } },
]
"#,
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .env(
            "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
            temp.path().join("system"),
        )
        .args(["model-pricing", "resolve", "custom-model"])
        .args(["--prompt-tokens", "150"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("invalid model pricing catalog 'inline:0'")
            && stderr.contains(
                "rate_schedule.tiers[1].min_prompt_tokens (overlaps rate_schedule.tiers[0]"
            ),
        "stderr was:\n{stderr}"
    );
}

#[test]
fn cli_model_pricing_resolve_reports_missing_sources_distinctly() {
    let temp = tempfile::tempdir().unwrap();
    let cwd = temp.path().join("workdir");
    std::fs::create_dir_all(&cwd).unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["model-pricing", "resolve", "custom-model"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("no model pricing sources configured"),
        "expected missing model pricing source error, got:\n{stderr}"
    );
}

#[test]
fn cli_help_lists_easy_path_agent_shortcuts() {
    let output = Command::new(gateway_bin()).arg("--help").output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);

    for agent in ["claude", "codex", "pi"] {
        assert!(
            stdout.contains(&format!("  {agent}")),
            "expected `--help` to list `{agent}` subcommand, got:\n{stdout}"
        );
    }
    assert!(!stdout.contains("  hermes"));
    assert!(!stdout.contains("  cursor"));
}

/// The pi shortcut selects pi, and selects it the way `run --agent pi` does.
///
/// Worth asserting on the launch plan rather than on the parse: the dispatch arm is
/// one line and the failure it guards against is silent, because every shortcut takes
/// the same `EasyPathCommand` and a wrong `CodingAgent` still parses, still launches,
/// and only shows up as an agent that was never instrumented.
#[test]
fn cli_pi_shortcut_prepares_a_pi_launch_with_the_extension() {
    let temp = tempfile::tempdir().unwrap();
    let user_config = temp.path().join("xdg/nemo-relay/config.toml");
    std::fs::create_dir_all(user_config.parent().unwrap()).unwrap();
    std::fs::write(user_config, "[agents.pi]\ncommand = \"pi\"\n").unwrap();

    // The launcher resolves the extension through the same check `doctor pi` uses, and
    // that check reads the manifest name -- so a bare directory is not enough.
    let extension = temp.path().join("extension");
    std::fs::create_dir_all(&extension).unwrap();
    std::fs::write(
        extension.join("package.json"),
        r#"{"name": "nemo-relay-pi", "pi": {"extensions": ["./index.ts"]}}"#,
    )
    .unwrap();
    std::fs::write(extension.join("index.ts"), "export default 1").unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .env("NEMO_RELAY_PI_EXTENSION", &extension)
        .args(["pi", "--dry-run"])
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "pi shortcut dry run failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains(&format!("argv = pi -e {}", extension.display())),
        "expected the plan to load the extension with `-e`, got:\n{stdout}"
    );
}

#[cfg(unix)]
#[test]
fn cli_pi_launch_warns_for_unverified_versions() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().unwrap();
    let executable = temp.path().join("pi");
    let config = temp.path().join("config.toml");
    let plugins = temp.path().join("plugins.toml");
    let extension = Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/pi-extension");
    std::fs::write(
        &config,
        format!(
            "[agents.pi]\ncommand = {}\n",
            toml_basic_string(executable.to_str().unwrap())
        ),
    )
    .unwrap();
    std::fs::write(&plugins, "version = 1\ncomponents = []\n").unwrap();

    for (version, exit_code, unverified) in
        [("1.6.0", 0, false), ("1.6.1", 0, true), ("2.0.0", 7, true)]
    {
        std::fs::write(
            &executable,
            format!(
                "#!/bin/sh\nif [ \"$1\" = --version ]; then printf '%s\\n' '{version}'; exit 0; fi\nprintf 'pi child output\\n'\nexit {exit_code}\n"
            ),
        )
        .unwrap();
        std::fs::set_permissions(&executable, std::fs::Permissions::from_mode(0o700)).unwrap();

        let mut command = Command::new(gateway_bin());
        command
            .current_dir(temp.path())
            .env_clear()
            .env("PATH", std::env::var_os("PATH").unwrap_or_default())
            .env("HOME", temp.path())
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
            .env("NEMO_RELAY_PI_EXTENSION", &extension)
            .env("PI_CODING_AGENT_DIR", temp.path().join("pi-home"))
            .arg("--config")
            .arg(&config)
            .arg("--plugin-config-path")
            .arg(&plugins)
            .arg("pi");
        // Keep subprocess profiles in the coverage runner's output directory.
        if let Some(profile_file) = std::env::var_os("LLVM_PROFILE_FILE") {
            command.env("LLVM_PROFILE_FILE", profile_file);
        }
        let output = command.output().unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert_eq!(output.status.code(), Some(exit_code), "{version}: {stderr}");
        assert_eq!(output.stdout, b"pi child output\n", "{version}: {stderr}");
        if unverified {
            assert!(
                stderr.contains(&format!("warning: pi {version} is unverified.")),
                "{version}: {stderr}"
            );
            assert!(stderr.contains("verified pi 1.6.0"), "{stderr}");
        } else {
            assert!(!stderr.contains("unverified"), "{version}: {stderr}");
        }
    }
}

#[test]
fn cli_rejects_removed_cursor_entry_points() {
    let output = Command::new(gateway_bin()).arg("cursor").output().unwrap();

    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("unrecognized subcommand 'cursor'"));

    let output = Command::new(gateway_bin())
        .args(["hook-forward", "cursor"])
        .output()
        .unwrap();

    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("invalid value 'cursor'"));
}

#[test]
fn cli_rejects_removed_hermes_entry_points() {
    for arguments in [
        vec!["hermes"],
        vec!["run", "--agent", "hermes", "--dry-run"],
        vec!["install", "hermes", "--dry-run"],
        vec!["uninstall", "hermes", "--dry-run"],
        vec!["doctor", "--plugin", "hermes"],
        vec!["config", "hermes"],
        vec!["mcp", "--agent", "hermes"],
        vec!["hook-forward", "hermes"],
    ] {
        let output = Command::new(gateway_bin())
            .args(&arguments)
            .output()
            .unwrap();
        assert_eq!(
            output.status.code(),
            Some(2),
            "expected normal argument validation for {arguments:?}; stdout:\n{}\nstderr:\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

#[test]
fn cli_rejects_removed_plugin_shim_entry_point() {
    let output = Command::new(gateway_bin())
        .args(["plugin-shim", "--help"])
        .output()
        .unwrap();

    assert_eq!(output.status.code(), Some(2));
    assert!(String::from_utf8_lossy(&output.stderr).contains("unrecognized subcommand"));
}

#[test]
fn cli_help_lists_model_pricing_command_only() {
    let output = Command::new(gateway_bin()).arg("--help").output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);

    assert!(
        stdout.contains("  model-pricing"),
        "expected `--help` to list `model-pricing` subcommand, got:\n{stdout}"
    );
    assert!(
        !stdout.lines().any(|line| line.starts_with("  pricing")),
        "expected `--help` not to list the old `pricing` subcommand, got:\n{stdout}"
    );

    let old_command = Command::new(gateway_bin()).arg("pricing").output().unwrap();
    assert!(!old_command.status.success());
    assert!(String::from_utf8_lossy(&old_command.stderr).contains("unrecognized subcommand"));

    let model_pricing_help = Command::new(gateway_bin())
        .args(["model-pricing", "--help"])
        .output()
        .unwrap();
    let model_pricing_stdout = String::from_utf8_lossy(&model_pricing_help.stdout);
    for description in [
        "Validate a model pricing catalog JSON file",
        "Initialize model pricing in",
        "Add a model pricing catalog file source",
        "Resolve which model pricing entry matches a model",
    ] {
        assert!(
            model_pricing_stdout.contains(description),
            "expected `model-pricing --help` to include `{description}`, got:\n{model_pricing_stdout}"
        );
    }
}

#[test]
fn cli_help_lists_plugin_install_commands() {
    let output = Command::new(gateway_bin()).arg("--help").output().unwrap();
    let stdout = String::from_utf8_lossy(&output.stdout);

    for command in ["install", "uninstall"] {
        assert!(
            stdout.contains(&format!("  {command}")),
            "expected `--help` to list `{command}` subcommand, got:\n{stdout}"
        );
    }
}

#[test]
fn cli_install_dry_run_plans_local_codex_marketplace() {
    let temp = tempfile::tempdir().unwrap();
    let output = Command::new(gateway_bin())
        .args([
            "install",
            "codex",
            "--dry-run",
            "--skip-doctor",
            "--install-dir",
        ])
        .arg(temp.path())
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("codex-marketplace"),
        "stdout was:\n{stdout}"
    );
    assert!(
        stdout.contains("codex plugin marketplace add"),
        "stdout was:\n{stdout}"
    );
    assert!(
        stdout.contains("configure Codex provider and trust plugin-owned hooks"),
        "stdout was:\n{stdout}"
    );
}

#[cfg(feature = "__test-cli-port-override")]
struct ClaudePluginHost {
    home: tempfile::TempDir,
    gateway: SocketAddr,
}

#[cfg(feature = "__test-cli-port-override")]
impl ClaudePluginHost {
    fn new() -> Self {
        let home = tempfile::tempdir().unwrap();
        let host_bin = home.path().join("host-bin");
        std::fs::create_dir(&host_bin).unwrap();
        let source =
            Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/claude_plugin_host.rs");
        let rustc = std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into());
        let compiled = Command::new(rustc)
            .arg(source)
            .args(["--edition", "2024", "-o"])
            .arg(host_bin.join(format!("claude{}", std::env::consts::EXE_SUFFIX)))
            .output()
            .unwrap();
        assert!(
            compiled.status.success(),
            "{}",
            String::from_utf8_lossy(&compiled.stderr)
        );
        let probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let gateway = probe.local_addr().unwrap();
        drop(probe);
        Self { home, gateway }
    }

    fn install_dir(&self) -> PathBuf {
        self.home.path().join("install")
    }

    fn install(&self) {
        let installed = self.relay(&["install", "claude-code", "--skip-doctor"]);
        assert!(
            installed.status.success(),
            "{}",
            String::from_utf8_lossy(&installed.stderr)
        );
    }

    fn uninstall(&self) -> Output {
        self.relay(&["uninstall", "claude-code"])
    }

    fn registrations(&self) -> Vec<PathBuf> {
        find_runtime_files_matching(&self.home.path().join("host-bin"), "", ".registered")
    }

    fn isolate<'a>(&self, command: &'a mut Command) -> &'a mut Command {
        let home = self.home.path();
        let inherited = std::env::var_os("PATH").unwrap_or_default();
        let path = std::env::join_paths(
            [
                home.join("host-bin"),
                Path::new(gateway_bin()).parent().unwrap().to_path_buf(),
            ]
            .into_iter()
            .chain(std::env::split_paths(&inherited)),
        )
        .unwrap();
        command
            .env("HOME", home)
            .env("XDG_CONFIG_HOME", home.join("xdg"))
            .env("XDG_RUNTIME_DIR", home.join("runtime"))
            .env("TMPDIR", home)
            .env("PATH", path)
            .env("NEMO_RELAY_TEST_GATEWAY_BIND", self.gateway.to_string())
            .env_remove("CLAUDE_CONFIG_DIR")
    }

    fn relay(&self, args: &[&str]) -> Output {
        let mut command = Command::new(gateway_bin());
        command
            .args(args)
            .arg("--install-dir")
            .arg(self.install_dir());
        self.isolate(&mut command).output().unwrap()
    }

    fn start_session(&self) -> (Child, ChildStdin) {
        let manifest = std::fs::read(
            self.install_dir()
                .join("claude-code-marketplace/plugins/nemo-relay-plugin/.mcp.json"),
        )
        .unwrap();
        let manifest: serde_json::Value = serde_json::from_slice(&manifest).unwrap();
        let server = &manifest["mcpServers"]["nemo-relay"];
        let mut command = Command::new(server["command"].as_str().unwrap());
        for argument in server["args"].as_array().unwrap() {
            command.arg(argument.as_str().unwrap());
        }
        for (name, value) in server["env"].as_object().unwrap() {
            command.env(name, value.as_str().unwrap());
        }
        self.isolate(&mut command)
            .env("NEMO_RELAY_PLUGIN_IDLE_TIMEOUT_SECS", "30");
        initialize_mcp_client(command)
    }
}

#[cfg(feature = "__test-cli-port-override")]
#[test]
fn cli_uninstall_succeeds_while_a_recent_claude_session_gateway_is_running() {
    let host = ClaudePluginHost::new();

    for round in 1..=5 {
        host.install();
        let (session, session_stdin) = host.start_session();
        let session = ChildGuard::new(session);
        let owner = wait_for_owned_sidecar(host.home.path(), None);
        assert_eq!(owner["url"], format!("http://{}", host.gateway));
        drop(session_stdin);
        assert!(session.wait().success());

        let uninstalled = host.uninstall();

        assert!(
            uninstalled.status.success(),
            "round {round}: {}",
            String::from_utf8_lossy(&uninstalled.stderr)
        );
        assert!(
            TcpStream::connect_timeout(&host.gateway, Duration::from_millis(100)).is_err(),
            "round {round}: the gateway still accepts connections"
        );
        assert!(
            find_runtime_files_matching(host.home.path(), "sidecar-", ".owner.json").is_empty(),
            "round {round}: the gateway ownership record remains"
        );
        assert_eq!(host.registrations(), Vec::<PathBuf>::new());
        assert!(!host.install_dir().join("claude-code.json").exists());
        assert!(!host.install_dir().join("claude-code-marketplace").exists());
    }
}

#[cfg(feature = "__test-cli-port-override")]
#[test]
fn cli_uninstall_can_repeat_and_then_reinstall_the_claude_plugin() {
    let host = ClaudePluginHost::new();
    host.install();
    let uninstalled = host.uninstall();
    assert!(
        uninstalled.status.success(),
        "{}",
        String::from_utf8_lossy(&uninstalled.stderr)
    );

    let repeated = host.uninstall();

    assert!(
        repeated.status.success(),
        "{}",
        String::from_utf8_lossy(&repeated.stderr)
    );
    assert_eq!(host.registrations(), Vec::<PathBuf>::new());
    host.install();
    assert_eq!(host.registrations().len(), 2);
    assert!(host.install_dir().join("claude-code.json").exists());
}

#[cfg(feature = "__test-cli-port-override")]
#[test]
fn cli_claude_uninstall_cleans_settings_and_reports_absence() {
    let host = ClaudePluginHost::new();
    let path = host.home.path().join(".claude/settings.json");
    std::fs::create_dir_all(path.parent().unwrap()).unwrap();
    // A user can already route through the gateway without the plugin.
    let env = serde_json::json!({"ANTHROPIC_BASE_URL": "http://127.0.0.1:47632"});
    std::fs::write(&path, serde_json::json!({"env": env}).to_string()).unwrap();
    host.install();
    let read =
        || serde_json::from_slice::<serde_json::Value>(&std::fs::read(&path).unwrap()).unwrap();
    let mut settings = read();
    settings["enabledPlugins"] = serde_json::json!({"nemo-relay-plugin@nemo-relay-local": true});
    settings["extraKnownMarketplaces"] =
        serde_json::json!({"nemo-relay-local": {}, "other": {"source": "user"}});
    settings["model"] = "sonnet".into();
    std::fs::write(&path, settings.to_string()).unwrap();
    let output = host.uninstall();
    assert!(output.status.success(), "{output:?}");
    assert_eq!(
        read(),
        serde_json::json!({
            "env": env,
            "extraKnownMarketplaces": {"other": {"source": "user"}},
            "model": "sonnet"
        })
    );

    let doctor = host.relay(&["doctor", "--plugin", "claude-code"]);
    assert!(doctor.status.success(), "{doctor:?}");
    assert!(String::from_utf8_lossy(&doctor.stdout).contains("not installed"));
    let json = host.relay(&["doctor", "--plugin", "claude-code", "--json"]);
    assert!(json.status.success(), "{json:?}");
    let report: serde_json::Value = serde_json::from_slice(&json.stdout).unwrap();
    assert_eq!(report["ok"], true);
    assert_eq!(report["checks"]["installed"], false);
    assert_eq!(report["host_registration"]["ok"], false);
    assert_eq!(report["host_registration"]["host_plugin_registered"], false);
    assert_eq!(
        report["host_registration"]["host_marketplace_registered"],
        false
    );
    assert_eq!(report["remediation"], "");

    let registration = host.home.path().join("host-bin/plugin.registered");
    std::fs::write(&registration, "").unwrap();
    let partial = host.relay(&["doctor", "--plugin", "claude-code"]);
    assert!(!partial.status.success());
    std::fs::remove_file(registration).unwrap();

    std::fs::write(host.install_dir().join("claude-code.json"), "{").unwrap();
    let broken = host.relay(&["doctor", "--plugin", "claude-code"]);
    assert!(!broken.status.success());
    assert!(String::from_utf8_lossy(&broken.stderr).contains("install claude-code --force"));
}

#[cfg(feature = "__test-cli-port-override")]
fn interrupted_claude_install() -> ClaudePluginHost {
    let host = ClaudePluginHost::new();
    host.install();
    // Registration precedes provider setup. Simulate interruption between them.
    let state = host.install_dir().join("claude-code.json");
    let mut saved: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&state).unwrap()).unwrap();
    saved["pluginSetupInstalled"] = false.into();
    std::fs::write(state, saved.to_string()).unwrap();
    host
}

#[cfg(feature = "__test-cli-port-override")]
#[test]
fn cli_claude_uninstall_attempts_native_removal_without_a_provider_restore() {
    let no_backup = ClaudePluginHost::new();
    no_backup.install();
    std::fs::remove_file(
        no_backup
            .home
            .path()
            .join(".claude/settings.json.nemo-relay.bak"),
    )
    .unwrap();
    for host in [interrupted_claude_install(), no_backup] {
        let path = host.home.path().join(".claude/settings.json");
        std::fs::write(&path, "{invalid").unwrap();
        let result = host.uninstall();
        assert!(result.status.success(), "{result:?}");
        assert!(
            String::from_utf8_lossy(&result.stdout).contains("invalid JSON"),
            "{result:?}"
        );
        assert!(host.registrations().is_empty());
        assert!(!host.install_dir().join("claude-code-marketplace").exists());
        assert_eq!(std::fs::read_to_string(path).unwrap(), "{invalid");
    }
}

#[cfg(feature = "__test-cli-port-override")]
#[test]
fn cli_claude_uninstall_retries_failed_provider_restore_without_prior_state() {
    let host = ClaudePluginHost::new();
    host.install();
    let state = host.install_dir().join("claude-code.json");
    let path = host.home.path().join(".claude/settings.json");
    let backup = path.with_extension("json.nemo-relay.bak");
    let original = std::fs::read(&backup).unwrap();
    std::fs::remove_file(&state).unwrap();
    std::fs::write(&backup, "{invalid").unwrap();

    let failed = host.relay(&["uninstall", "claude-code", "--force"]);
    assert!(!failed.status.success(), "{failed:?}");
    assert!(host.registrations().is_empty());
    assert!(state.exists());
    std::fs::write(&backup, original).unwrap();
    let retry = host.uninstall();
    assert!(retry.status.success(), "{retry:?}");
    assert!(!path.exists());
    assert!(!backup.exists());
    assert!(!state.exists());
}

#[cfg(feature = "__test-cli-port-override")]
#[test]
fn cli_claude_uninstall_cleans_registrations_before_provider_setup() {
    let host = interrupted_claude_install();
    let path = host.home.path().join(".claude/settings.json");
    let env = serde_json::json!({"ANTHROPIC_BASE_URL": "http://127.0.0.1:47632"});
    let settings = serde_json::json!({
        "enabledPlugins": {"nemo-relay-plugin@nemo-relay-local": true},
        "extraKnownMarketplaces": {"nemo-relay-local": {}},
        "env": env
    });
    std::fs::write(&path, settings.to_string()).unwrap();

    let output = host.uninstall();
    assert!(output.status.success(), "{output:?}");
    assert!(host.registrations().is_empty());
    let remaining: serde_json::Value =
        serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    assert_eq!(remaining, serde_json::json!({"env": env}));
}

#[cfg(feature = "__test-cli-port-override")]
#[test]
fn cli_claude_uninstall_force_keeps_invalid_settings_and_removes_local_files() {
    let host = ClaudePluginHost::new();
    host.install();
    let path = host.home.path().join(".claude/settings.json");
    std::fs::write(&path, "{invalid").unwrap();
    let result = host.relay(&["uninstall", "claude-code", "--force"]);
    assert!(!result.status.success());
    assert!(
        String::from_utf8_lossy(&result.stderr).contains("invalid JSON"),
        "{result:?}"
    );
    assert_eq!(std::fs::read_to_string(path).unwrap(), "{invalid");
    assert!(!host.install_dir().join("claude-code-marketplace").exists());
    assert!(host.install_dir().join("claude-code.json").exists());
}

#[test]
fn cli_doctor_plugin_help_accepts_plugin_flag() {
    let output = Command::new(gateway_bin())
        .args(["doctor", "--help"])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("--plugin"), "stdout was:\n{stdout}");
}

#[test]
fn cli_doctor_plugin_accepts_json_flag() {
    let temp = tempfile::tempdir().unwrap();
    let output = Command::new(gateway_bin())
        .args(["doctor", "--plugin", "codex", "--json", "--install-dir"])
        .arg(temp.path())
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("cannot be used with"),
        "stderr was:\n{stderr}"
    );
}

fn sidecar_check(checks: &serde_json::Value) -> &serde_json::Value {
    checks
        .as_array()
        .unwrap()
        .iter()
        .find(|check| check["name"] == "Sidecar health")
        .expect("missing sidecar health check")
}

fn write_doctor_integration_fixtures(home: &Path, bind: SocketAddr) {
    use serde_json::json;

    let install_dir = if cfg!(target_os = "macos") {
        home.join("Library/Application Support/nemo-relay/plugins")
    } else {
        home.join("nemo-relay/plugins")
    };
    for host in ["codex", "claude-code"] {
        let marketplace = install_dir.join(format!("{host}-marketplace"));
        let plugin = marketplace.join("plugins/nemo-relay-plugin");
        std::fs::create_dir_all(&plugin).unwrap();
        std::fs::write(
            plugin.join(".nemo-relay-generation"),
            format!("{ACTIVE_GENERATION_TOKEN}\n"),
        )
        .unwrap();
        std::fs::write(
            install_dir.join(format!("{host}.json")),
            json!({ "marketplaceRoot": marketplace, "pluginRoot": plugin }).to_string(),
        )
        .unwrap();
        let server = json!({ "env": { "NEMO_RELAY_GATEWAY_BIND": bind.to_string() } });
        let manifest = if host == "codex" {
            json!({ "nemo-relay": server })
        } else {
            json!({ "mcpServers": { "nemo-relay": server } })
        };
        std::fs::write(plugin.join(".mcp.json"), manifest.to_string()).unwrap();
    }
}

fn run_integration_doctor(home: &Path, args: &[&str]) -> Output {
    Command::new(gateway_bin())
        .current_dir(home)
        .env("HOME", home)
        .env("LOCALAPPDATA", home)
        .env("XDG_DATA_HOME", home)
        .env_remove("CLAUDE_CONFIG_DIR")
        .env("XDG_CONFIG_HOME", home.join("xdg"))
        .env("XDG_RUNTIME_DIR", home.join("runtime"))
        .env("TMPDIR", home)
        .env("PATH", home)
        .arg("doctor")
        .args(args)
        .output()
        .unwrap()
}

fn integration_doctor_report(home: &Path, args: &[&str]) -> serde_json::Value {
    serde_json::from_slice(&run_integration_doctor(home, args).stdout).unwrap()
}

fn assert_doctor_skips_the_sidecar_probe(home: &Path, foreign: &TcpListener) {
    let output = integration_doctor_report(home, &["--offline", "--json"]);
    let plugins = output["host_plugins"].as_array().unwrap();
    assert_eq!(plugins.len(), 2);
    for plugin in plugins {
        let check = sidecar_check(&plugin["checks"]);
        assert_eq!(check["ok"], true);
        assert_eq!(check["details"], "skipped in offline mode");
    }

    let output = integration_doctor_report(home, &["--plugin", "codex", "--offline", "--json"]);
    assert_eq!(output["checks"]["sidecar_health"], "not_checked_offline");
    foreign.set_nonblocking(true).unwrap();
    assert_eq!(
        foreign.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
}

fn assert_doctor_reports_conflict_in_json(home: &Path, bind: SocketAddr, remediation: &str) {
    let output = integration_doctor_report(home, &["--json"]);
    let plugins = output["host_plugins"].as_array().unwrap();
    assert_eq!(plugins.len(), 2);
    for plugin in plugins {
        let check = sidecar_check(&plugin["checks"]);
        assert_eq!(check["ok"], false);
        let details = check["details"].as_str().unwrap();
        assert!(details.contains(&format!("http://{bind}")), "{details}");
        assert!(details.contains(remediation), "{details}");
        if listeners::IS_OS_SUPPORTED {
            let pid = std::process::id();
            assert!(details.contains(&format!("PID {pid}")), "{details}");
        }
    }

    let output = integration_doctor_report(home, &["--plugin", "codex", "--json"]);
    assert_eq!(output["ok"], false);
    assert_eq!(output["checks"]["sidecar_health"], "port_conflict");
}

#[test]
fn cli_doctor_reports_the_installed_integrations_gateway_port_conflict() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path();
    let foreign = TcpListener::bind("127.0.0.1:0").unwrap();
    let bind = foreign.local_addr().unwrap();
    write_doctor_integration_fixtures(home, bind);
    assert_doctor_skips_the_sidecar_probe(home, &foreign);

    let remediation = "stop that service or configure another port";
    let output = run_integration_doctor(home, &[]);
    assert_eq!(output.status.code(), Some(1));
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(text.contains(remediation), "{text}");
    assert!(!text.contains("All checks passed"), "{text}");

    let output = run_integration_doctor(home, &["--plugin", "codex"]);
    assert_eq!(output.status.code(), Some(1));
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(text.contains("Sidecar health: failed"), "{text}");
    assert!(text.contains(remediation), "{text}");

    assert_doctor_reports_conflict_in_json(home, bind, remediation);
    assert!(
        !home
            .join("xdg/nemo-relay/bootstrap/fingerprint-hmac.key")
            .exists()
    );

    drop(foreign);
    let codex_json = ["--plugin", "codex", "--json"];
    let output = integration_doctor_report(home, &codex_json);
    assert_eq!(output["checks"]["sidecar_health"], "not_running_mcp_start");
    assert_eq!(sidecar_check(&output["readiness_checks"])["ok"], true);

    let (mut mcp, stdin) = start_mcp_client_with_idle_timeout(home, bind, "30");
    let owner = wait_for_owned_sidecar(home, None);
    let healthy = integration_doctor_report(home, &codex_json);
    drop(stdin);
    let mcp_exit = wait_child(&mut mcp);
    stop_owned_sidecar(&owner);
    assert!(mcp_exit.success());
    assert_eq!(healthy["checks"]["sidecar_health"], "running");
    assert_eq!(sidecar_check(&healthy["readiness_checks"])["ok"], true);
}

fn run_user_plugins_command(home: &Path, args: &[&str]) {
    let output = Command::new(gateway_bin())
        .current_dir(home)
        .env("HOME", home)
        .env("XDG_CONFIG_HOME", home.join("xdg"))
        .arg("plugins")
        .args(args)
        .output()
        .unwrap();
    assert!(output.status.success(), "{args:?}: {output:?}");
}

fn enable_untrusted_user_plugin(home: &Path, plugin_id: &str) {
    let plugin_dir = home.join("plugins").join("acme");
    write_dynamic_plugin_manifest(&plugin_dir, plugin_id);
    approve_plugin_fixture(home, &plugin_dir, plugin_id);
    run_user_plugins_command(home, &["add", "--user", plugin_dir.to_str().unwrap()]);
    run_user_plugins_command(home, &["enable", plugin_id]);
    clear_fixture_plugin_approval(home);
}

#[cfg(all(unix, feature = "__test-cli-port-override"))]
#[test]
fn cli_gateway_uses_configured_path_for_verified_workers() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().unwrap();
    let plugin_dir = temp.path().join("plugin");
    let worker = plugin_dir.join("worker.sh");
    let inherited = temp.path().join("inherited");
    let configured = temp.path().join("configured tools");
    let reconfigured = temp.path().join("replacement tools");
    let marker = temp.path().join("helper-used");
    let (logging_config, log_path) = write_jsonl_logging_config(temp.path());
    let fixture = std::env::var_os("NEMO_RELAY_TEST_WORKER_PLUGIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/test-plugin-fixtures/debug/nemo-relay-worker-plugin-fixture")
        });
    assert!(
        fixture.is_file(),
        "worker fixture is missing; run `just build-test-plugin-fixtures`: {}",
        fixture.display()
    );
    let script = br#"#!/bin/sh
set -e
relay-worker-path-test-helper > "$RELAY_PATH_TEST_MARKER"
exec "$RELAY_PATH_TEST_WORKER"
"#;
    for directory in [&plugin_dir, &inherited, &configured, &reconfigured] {
        std::fs::create_dir(directory).unwrap();
    }
    std::fs::write(&worker, script).unwrap();
    std::fs::set_permissions(&worker, std::fs::Permissions::from_mode(0o700)).unwrap();
    for (directory, label) in [
        (&inherited, "inherited"),
        (&configured, "configured"),
        (&reconfigured, "reconfigured"),
    ] {
        let helper = directory.join("relay-worker-path-test-helper");
        std::fs::write(&helper, format!("#!/bin/sh\nprintf '%s' '{label}'\n")).unwrap();
        std::fs::set_permissions(helper, std::fs::Permissions::from_mode(0o700)).unwrap();
    }
    let digest = Sha256::digest(script)
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let digest = format!("sha256:{digest}");
    std::fs::write(
        plugin_dir.join("relay-plugin.toml"),
        format!(
            r#"manifest_version = 1
[plugin]
id = "fixture_worker"
kind = "worker"
[compat]
relay = ">=1.1.0,<2.0"
worker_protocol = "nvidia.nemo.relay.worker.v1"
[defaults]
enabled = false
[capabilities]
items = ["plugin_worker"]
[source]
artifact = "worker.sh"
[integrity]
sha256 = "{digest}"
[load]
runtime = "command"
entrypoint = "worker.sh"
forward_env = ["PATH", "RELAY_PATH_TEST_MARKER", "RELAY_PATH_TEST_WORKER"]
"#
        ),
    )
    .unwrap();
    let config = temp.path().join("config.toml");
    std::fs::write(&config, "").unwrap();
    let write_worker_path = |directory: &Path| {
        std::fs::write(
            temp.path().join("plugins.toml"),
            format!(
                r#"version = 1
[plugins.policy.overrides."fixture_worker"]
attestation = "integrity_only"
artifact_sha256 = "{digest}"
worker_path = [{}, {}]
[[plugins.dynamic]]
manifest = "plugin/relay-plugin.toml"
"#,
                toml_basic_string(temp.path().join("missing").to_str().unwrap()),
                toml_basic_string(directory.to_str().unwrap())
            ),
        )
        .unwrap();
    };
    write_worker_path(&configured);
    let command = || {
        let mut command = Command::new(gateway_bin());
        command
            .env_clear()
            .current_dir(temp.path())
            .arg("--config")
            .arg(&config)
            .env("HOME", temp.path())
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1");
        // Send profiles to the coverage runner without inheriting unrelated settings.
        if let Some(profile_file) = std::env::var_os("LLVM_PROFILE_FILE") {
            command.env("LLVM_PROFILE_FILE", profile_file);
        }
        command
    };
    let enable = command()
        .args(["plugins", "enable", "fixture_worker"])
        .output()
        .unwrap();
    assert!(enable.status.success(), "{enable:?}");

    let fixture = fixture.canonicalize().unwrap();
    let run_gateway = |expected: &str| {
        let gateway = ChildGuard::new(
            command()
                .args(["--bind", "127.0.0.1:0", "--log-config-path"])
                .arg(&logging_config)
                .args(["gateway", "start"])
                .env("PATH", &inherited)
                .env("RELAY_PATH_TEST_MARKER", &marker)
                .env("RELAY_PATH_TEST_WORKER", &fixture)
                .stdout(Stdio::null())
                .spawn()
                .unwrap(),
        );
        let ready = wait_for_jsonl_event(&log_path, "server_listening", GATEWAY_READINESS_TIMEOUT);
        assert_eq!(std::fs::read_to_string(&marker).unwrap(), expected);

        // Shut down normally so the gateway can flush its coverage profile.
        let address = ready["fields"]["address"].as_str().unwrap();
        let stop = command()
            .args(["--bind", address, "gateway", "stop"])
            .output()
            .unwrap();
        assert!(stop.status.success(), "{stop:?}");
        assert!(gateway.wait().success());
    };
    run_gateway("configured");

    std::fs::remove_file(&log_path).unwrap();
    write_worker_path(&reconfigured);
    run_gateway("reconfigured");
}

#[test]
fn cli_gateway_reports_a_required_plugin_startup_failure_beside_its_ready_file() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path();
    let plugin_id = "acme.untrusted";
    enable_untrusted_user_plugin(home, plugin_id);
    let start_gateway = |ready_file: &Path| {
        wait_child_with_output_timeout(
            Command::new(gateway_bin())
                .current_dir(home)
                .args(["--bind", "127.0.0.1:0", "--ready-file"])
                .arg(ready_file)
                .env("HOME", home)
                .env("XDG_CONFIG_HOME", home.join("xdg"))
                .stdin(Stdio::null())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap(),
            Duration::from_secs(30),
        )
    };

    let ready_file = home.join("gateway.ready.json");
    let output = start_gateway(&ready_file);

    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    let message = stderr
        .lines()
        .find_map(|line| line.strip_prefix(&format!("- {plugin_id}: ")))
        .unwrap_or_else(|| panic!("gateway named no failed plugin: {stderr}"));
    let report: serde_json::Value = serde_json::from_slice(
        &std::fs::read(home.join("gateway.ready.json.failure.json")).unwrap(),
    )
    .unwrap();
    assert_eq!(
        report,
        serde_json::json!({
            "kind": "required_plugins",
            "plugins": [{ "id": plugin_id, "message": message }],
        })
    );
    assert!(!ready_file.exists());

    let occupied = home.join("occupied");
    std::fs::write(&occupied, "").unwrap();
    let output = start_gateway(&occupied.join("gateway.ready.json"));

    assert_eq!(output.status.code(), Some(1), "{output:?}");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains(&format!("Warning: failed to create {}", occupied.display())),
        "{stderr}"
    );
    assert!(
        stderr.contains(&format!("- {plugin_id}: {message}")),
        "{stderr}"
    );
}

fn failed_mcp_launch_reason(home: &Path, bind: SocketAddr, plugin_id: &str) -> String {
    let launcher = wait_child_with_output_timeout(
        Command::new(gateway_bin())
            .current_dir(home)
            .args(["--bind", &bind.to_string(), "mcp"])
            .env("HOME", home)
            .env("XDG_CONFIG_HOME", home.join("xdg"))
            .env("XDG_RUNTIME_DIR", home.join("runtime"))
            .env("TMPDIR", home)
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap(),
        Duration::from_secs(30),
    );

    assert_eq!(launcher.status.code(), Some(1), "{launcher:?}");
    let stderr = String::from_utf8_lossy(&launcher.stderr);
    let (exit, reason) = stderr
        .lines()
        .last()
        .and_then(|error| error.split_once("; gateway error: "))
        .unwrap_or_else(|| panic!("launcher reported no gateway error: {stderr}"));
    assert!(
        exit.starts_with(&format!(
            "launcher error: nemo-relay gateway exited before becoming ready at http://{bind}: "
        )),
        "{stderr}"
    );
    assert!(
        reason.starts_with(&format!(
            "required dynamic plugin startup preflight failed: {plugin_id}: "
        )),
        "{stderr}"
    );
    assert!(reason.contains("requires integrity.signature"), "{stderr}");
    reason.to_owned()
}

fn startup_remediation(agent: &str) -> &'static str {
    match agent {
        "claude" => {
            "fix the reported cause, then reconnect the nemo-relay MCP server from /mcp in Claude Code"
        }
        _ => "fix the reported cause, then restart the coding agent",
    }
}

fn run_hook_with_model_route(
    home: &Path,
    bind: SocketAddr,
    generation: &Path,
    agent: &str,
    event: &str,
    policy: Option<&str>,
    routed: bool,
) -> Output {
    let mut command = persistent_hook_command(
        home,
        bind,
        generation,
        ACTIVE_GENERATION_TOKEN,
        agent,
        policy,
    );
    if routed {
        command.env("ANTHROPIC_BASE_URL", format!("http://{bind}"));
    } else {
        command.env_remove("ANTHROPIC_BASE_URL");
    }
    run_hook_event(&mut command, event)
}

fn assert_hooks_report_the_startup_failure(
    home: &Path,
    bind: SocketAddr,
    generation: &Path,
    reason: &str,
) {
    for (agent, event, policy, routed, exit_code) in [
        ("claude", "SessionStart", None, true, 0),
        ("claude", "PreToolUse", None, true, 2),
        ("claude", "PreToolUse", Some("--fail-open"), true, 0),
        ("claude", "UserPromptSubmit", None, false, 0),
        ("claude", "UserPromptSubmit", Some("--fail-closed"), true, 2),
        ("codex", "SessionStart", Some("--fail-closed"), true, 2),
        ("codex", "UserPromptSubmit", None, true, 0),
    ] {
        let hook = run_hook_with_model_route(home, bind, generation, agent, event, policy, routed);
        let case = format!("{agent} {event} {policy:?} routed={routed}");
        assert_eq!(hook.status.code(), Some(exit_code), "{case}: {hook:?}");
        assert!(hook.stdout.is_empty(), "{case}: {hook:?}");
        let stderr = String::from_utf8_lossy(&hook.stderr);
        assert!(
            stderr.contains(&format!(
                "nemo-relay hook forward failed: Relay gateway startup failed: {reason}; {}",
                startup_remediation(agent)
            )),
            "{case}: {stderr}"
        );
    }
}

fn assert_claude_blocks_prompts_routed_to_the_failed_gateway(
    home: &Path,
    bind: SocketAddr,
    generation: &Path,
    reason: &str,
) {
    for policy in [None, Some("--fail-open")] {
        let hook = run_hook_with_model_route(
            home,
            bind,
            generation,
            "claude",
            "UserPromptSubmit",
            policy,
            true,
        );
        assert_eq!(hook.status.code(), Some(0), "{policy:?}: {hook:?}");
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&hook.stdout).ok(),
            Some(serde_json::json!({
                "decision": "block",
                "reason": format!(
                    "Relay gateway startup failed: {reason}; {}",
                    startup_remediation("claude")
                ),
            })),
            "{policy:?}: {hook:?}"
        );
        let stderr = String::from_utf8_lossy(&hook.stderr);
        assert!(
            !stderr.contains("nemo-relay hook forward failed"),
            "{policy:?}: {stderr}"
        );
    }
}

fn assert_doctor_reports_the_startup_failure(home: &Path, plugin_id: &str, reason: &str) {
    let doctor_failure = format!("gateway startup failed: {reason}");
    let report = integration_doctor_report(home, &["--plugin", "claude-code", "--json"]);
    assert_eq!(report["checks"]["sidecar_health"], "startup_failed");
    let failure = &report["checks"]["sidecar_startup_failure"];
    assert_eq!(failure["kind"], "required_plugins");
    assert_eq!(failure["plugins"].as_array().unwrap().len(), 1);
    assert_eq!(failure["plugins"][0]["id"], plugin_id);
    let check = sidecar_check(&report["readiness_checks"]);
    assert_eq!(check["ok"], false);
    assert_eq!(check["details"], doctor_failure.as_str());

    let output = run_integration_doctor(home, &["--plugin", "claude-code"]);
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(
        text.contains(&format!("Sidecar health: failed ({doctor_failure})")),
        "{text}"
    );

    let report = integration_doctor_report(home, &["--json"]);
    let host_plugins = report["host_plugins"].as_array().unwrap();
    assert_eq!(host_plugins.len(), 2);
    for plugin in host_plugins {
        let check = sidecar_check(&plugin["checks"]);
        assert_eq!(check["ok"], false, "{plugin}");
        assert_eq!(check["details"], doctor_failure.as_str(), "{plugin}");
    }
    let output = run_integration_doctor(home, &[]);
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(text.contains(&doctor_failure), "{text}");
}

fn assert_hook_reports_an_unreadable_startup_failure(
    home: &Path,
    bind: SocketAddr,
    generation: &Path,
) {
    let records = find_runtime_files_matching(home, "gateway-", ".starting");
    assert_eq!(records.len(), 1, "{records:?}");
    std::fs::write(&records[0], "{").unwrap();
    let hook = run_persistent_hook_event(
        home,
        bind,
        generation,
        ACTIVE_GENERATION_TOKEN,
        "claude",
        "PreToolUse",
        None,
    );
    assert_eq!(hook.status.code(), Some(2), "{hook:?}");
    let stderr = String::from_utf8_lossy(&hook.stderr);
    assert!(
        stderr.contains(&format!(
            "failed to parse gateway startup failure {}",
            records[0].display()
        )),
        "{stderr}"
    );
}

#[test]
fn cli_required_plugin_startup_failure_reaches_the_launcher_hooks_and_doctor() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path();
    let plugin_id = "acme.untrusted";
    enable_untrusted_user_plugin(home, plugin_id);
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let bind = probe.local_addr().unwrap();
    drop(probe);
    write_doctor_integration_fixtures(home, bind);
    let generation = write_active_generation(home);

    let reason = failed_mcp_launch_reason(home, bind, plugin_id);
    assert_hooks_report_the_startup_failure(home, bind, &generation, &reason);
    assert_claude_blocks_prompts_routed_to_the_failed_gateway(home, bind, &generation, &reason);
    assert_doctor_reports_the_startup_failure(home, plugin_id, &reason);
    assert_hook_reports_an_unreadable_startup_failure(home, bind, &generation);

    run_user_plugins_command(home, &["disable", plugin_id]);
    let claude_json = ["--plugin", "claude-code", "--json"];
    let (mut mcp, stdin) = start_mcp_client_with_idle_timeout(home, bind, "30");
    let owner = wait_for_owned_sidecar(home, None);
    let healthy = integration_doctor_report(home, &claude_json);
    drop(stdin);
    let mcp_exit = wait_child(&mut mcp);
    stop_owned_sidecar(&owner);
    wait_for_port_closed(bind);
    let idle = integration_doctor_report(home, &claude_json);

    assert!(mcp_exit.success());
    assert_eq!(healthy["checks"]["sidecar_health"], "running");
    assert_eq!(idle["checks"]["sidecar_health"], "not_running_mcp_start");
    assert_eq!(sidecar_check(&idle["readiness_checks"])["ok"], true);
    assert!(idle["checks"].get("sidecar_startup_failure").is_none());
    let records = find_runtime_files_matching(home, "gateway-", ".starting");
    assert_eq!(records.len(), 1, "{records:?}");
    assert_eq!(std::fs::read_to_string(&records[0]).unwrap(), "");
}

fn bound_relay_command(home: &Path, bind: SocketAddr) -> Command {
    let mut relay = Command::new(gateway_bin());
    relay
        .current_dir(home)
        .args(["--bind", &bind.to_string()])
        .env("HOME", home)
        .env("XDG_CONFIG_HOME", home.join("xdg"))
        .env("XDG_RUNTIME_DIR", home.join("runtime"))
        .env("TMPDIR", home);
    relay
}

#[test]
fn cli_gateway_start_clears_the_startup_failure_of_a_failed_mcp_launch() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path();
    let plugin_id = "acme.untrusted";
    enable_untrusted_user_plugin(home, plugin_id);
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let bind = probe.local_addr().unwrap();
    drop(probe);
    write_doctor_integration_fixtures(home, bind);
    failed_mcp_launch_reason(home, bind, plugin_id);
    let records = find_runtime_files_matching(home, "gateway-", ".starting");
    assert_eq!(records.len(), 1, "{records:?}");
    assert_ne!(std::fs::read_to_string(&records[0]).unwrap(), "");
    run_user_plugins_command(home, &["disable", plugin_id]);

    let gateway = ChildGuard::new(
        bound_relay_command(home, bind)
            .args(["gateway", "start"])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    wait_for_port_open(bind);
    let health = relay_health(bind);
    let record = std::fs::read_to_string(&records[0]).unwrap();
    let stop = bound_relay_command(home, bind)
        .args(["gateway", "stop"])
        .output()
        .unwrap();
    gateway.wait();
    let stopped = integration_doctor_report(home, &["--plugin", "codex", "--json"]);

    assert_eq!(health["service"], "nemo-relay");
    assert_eq!(record, "");
    assert!(stop.status.success(), "{stop:?}");
    assert_eq!(stopped["checks"]["sidecar_health"], "not_running_mcp_start");
    assert!(stopped["checks"].get("sidecar_startup_failure").is_none());
}

#[test]
fn cli_gateway_start_serves_and_warns_when_its_startup_failure_record_cannot_be_cleared() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path();
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let bind = probe.local_addr().unwrap();
    drop(probe);
    let record = home
        .join("xdg/nemo-relay/bootstrap")
        .join(format!("gateway-127.0.0.1-{}.starting", bind.port()));
    std::fs::create_dir_all(&record).unwrap();
    let (config_path, log_path) = write_jsonl_logging_config(home);

    let gateway = ChildGuard::new(
        bound_relay_command(home, bind)
            .arg("--log-config-path")
            .arg(&config_path)
            .args(["gateway", "start"])
            .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    wait_for_port_open(bind);
    let health = relay_health(bind);
    // Forced shutdown (the Windows default) cannot flush buffered file logs.
    let warning = wait_for_jsonl_event(
        &log_path,
        "startup_failure_clear_failed",
        SIDECAR_PUBLICATION_TIMEOUT,
    );
    let stop = bound_relay_command(home, bind)
        .args(["gateway", "stop", "--force"])
        .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
        .output()
        .unwrap();
    gateway.wait();

    assert_eq!(health["service"], "nemo-relay");
    assert!(stop.status.success(), "{stop:?}");
    assert_eq!(warning["level"], "warn");
}

fn write_gateway_startup_failure(record: &Path, message: &str) -> std::io::Result<()> {
    std::fs::write(
        record,
        serde_json::json!({ "kind": "gateway", "message": message }).to_string(),
    )
}

#[test]
fn cli_hook_reports_the_startup_failure_recorded_during_its_retry() {
    warm_gateway_binary();
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path();
    let generation = write_active_generation(home);
    let bootstrap = home.join("xdg/nemo-relay/bootstrap");
    write_test_tls_identity(&bootstrap);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let bind = listener.local_addr().unwrap();
    let record = bootstrap.join(format!("gateway-127.0.0.1-{}.starting", bind.port()));
    write_gateway_startup_failure(&record, "first cause").unwrap();
    let stopped = Arc::new(AtomicBool::new(false));
    let server_stopped = stopped.clone();
    let server = thread::spawn(move || -> Result<Vec<String>, String> {
        let mut requests = Vec::new();
        loop {
            let mut stream = match accept_bootstrap_connection(&listener, &server_stopped) {
                Err(_) if server_stopped.load(Ordering::Relaxed) => return Ok(requests),
                accepted => accepted?,
            };
            let attempt = requests.len() + 1;
            stream
                .set_nonblocking(false)
                .and_then(|()| stream.set_read_timeout(Some(Duration::from_secs(2))))
                .map_err(|error| format!("attempt {attempt} setup failed: {error}"))?;
            requests.push(read_http_request(&mut stream));
            if attempt == 2 {
                write_gateway_startup_failure(&record, "second cause")
                    .map_err(|error| format!("attempt {attempt} record write failed: {error}"))?;
            }
            stream
                .write_all(
                    b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                )
                .map_err(|error| format!("attempt {attempt} response failed: {error}"))?;
        }
    });

    let hook = run_persistent_hook_event(
        home,
        bind,
        &generation,
        ACTIVE_GENERATION_TOKEN,
        "claude",
        "PreToolUse",
        None,
    );
    stopped.store(true, Ordering::Relaxed);
    let requests = server.join().unwrap();

    assert_eq!(hook.status.code(), Some(2), "{hook:?}");
    let stderr = String::from_utf8_lossy(&hook.stderr);
    assert!(
        stderr.contains(&format!(
            "Relay gateway startup failed: second cause; {}",
            startup_remediation("claude")
        )),
        "{stderr}"
    );
    assert_eq!(requests.as_ref().map(Vec::len), Ok(3), "{requests:#?}");
}

#[cfg(unix)]
#[test]
fn cli_claude_hook_prints_its_prompt_block_while_stderr_is_stalled() {
    use std::os::fd::OwnedFd;
    use std::os::unix::net::UnixStream;

    warm_gateway_binary();
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path();
    let generation = write_active_generation(home);
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let bind = probe.local_addr().unwrap();
    drop(probe);
    let bootstrap = home.join("xdg/nemo-relay/bootstrap");
    std::fs::create_dir_all(&bootstrap).unwrap();
    let record = bootstrap.join(format!("gateway-127.0.0.1-{}.starting", bind.port()));
    write_gateway_startup_failure(&record, "stalled cause").unwrap();
    let (mut stderr, mut stalled) = UnixStream::pair().unwrap();
    stalled.set_nonblocking(true).unwrap();
    let mut filled = 0;
    for chunk in [&[0_u8; 4096][..], &[0_u8; 1][..]] {
        loop {
            match stalled.write(chunk) {
                Ok(written) => filled += written,
                Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => break,
                Err(error) => panic!("hook stderr could not be filled: {error}"),
            }
        }
    }
    stalled.set_nonblocking(false).unwrap();
    stderr
        .set_read_timeout(Some(Duration::from_secs(CHILD_PROCESS_TIMEOUT_SECONDS)))
        .unwrap();
    let mut hook = ChildGuard::new(
        persistent_hook_command(
            home,
            bind,
            &generation,
            ACTIVE_GENERATION_TOKEN,
            "claude",
            None,
        )
        .env("ANTHROPIC_BASE_URL", format!("http://{bind}"))
        // Exercise startup logging before the hook reads stdin, independent of host policy.
        .env("NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR", home.join("system"))
        .env_remove("NEMO_RELAY_LOG_CONFIG_PATH")
        .env("NEMO_RELAY_LOG", "info")
        .env("NEMO_RELAY_LOG_STDERR", "true")
        .env("NEMO_RELAY_LOG_STDERR_FORMAT", "human")
        .stderr(Stdio::from(OwnedFd::from(stalled)))
        .spawn()
        .unwrap(),
    );
    hook.child_mut()
        .stdin
        .take()
        .unwrap()
        .write_all(br#"{"session_id":"hook-session","hook_event_name":"UserPromptSubmit"}"#)
        .unwrap();
    let mut stdout = BufReader::new(hook.child_mut().stdout.take().unwrap());
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let mut line = String::new();
        let _ = sender.send(stdout.read_line(&mut line).map(|_| line));
    });

    let decision = receiver.recv_timeout(Duration::from_secs(CHILD_PROCESS_TIMEOUT_SECONDS));
    let stalled_after_decision = hook.child_mut().try_wait().unwrap().is_none();
    let mut logged = Vec::with_capacity(filled);
    stderr.read_to_end(&mut logged).unwrap();
    let status = hook.wait();

    assert_eq!(
        decision
            .ok()
            .and_then(Result::ok)
            .and_then(|line| serde_json::from_str::<serde_json::Value>(&line).ok()),
        Some(serde_json::json!({
            "decision": "block",
            "reason": format!(
                "Relay gateway startup failed: stalled cause; {}",
                startup_remediation("claude")
            ),
        }))
    );
    assert!(stalled_after_decision);
    let logged = String::from_utf8_lossy(&logged[filled..]);
    assert!(logged.contains("logging_initialized"), "{logged}");
    assert!(logged.contains("mode=prompt_blocked"), "{logged}");
    assert_eq!(status.code(), Some(0));
}

#[test]
fn cli_easy_path_invokes_setup_when_no_config_found() {
    // When no config exists anywhere, the easy path fires setup. In a non-TTY test
    // context the setup errors with a clear "requires a TTY" message; that's the contract
    // we lock in here. The setup unit tests cover how selections are applied and saved.
    let temp = tempfile::tempdir().unwrap();
    let xdg = temp.path().join("xdg");
    std::fs::create_dir_all(&xdg).unwrap();
    let cwd = temp.path().join("workdir");
    std::fs::create_dir_all(&cwd).unwrap();

    for agent in ["claude", "codex", "pi"] {
        let output = Command::new(gateway_bin())
            .current_dir(&cwd)
            .env("XDG_CONFIG_HOME", &xdg)
            .env("HOME", temp.path())
            .arg(agent)
            .stdin(Stdio::null())
            .output()
            .unwrap();

        assert!(
            !output.status.success(),
            "{agent}: easy path should exit non-zero when no config + no TTY for setup"
        );
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            stderr.contains("setup requires a TTY"),
            "{agent}: expected non-TTY setup error in stderr, got:\n{stderr}"
        );
        let expected = xdg.join("nemo-relay").join("config.toml");
        assert!(
            stderr.contains(&expected.display().to_string()),
            "{agent}: {stderr}"
        );
        assert!(!stderr.contains("$XDG_CONFIG_HOME"), "{agent}: {stderr}");
    }
}

#[test]
fn cli_bare_invocation_invokes_setup_when_no_config_found() {
    let temp = tempfile::tempdir().unwrap();
    let xdg = temp.path().join("xdg");
    std::fs::create_dir_all(&xdg).unwrap();
    let cwd = temp.path().join("workdir");
    std::fs::create_dir_all(&cwd).unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .output()
        .unwrap();

    assert!(
        !output.status.success(),
        "bare invocation should enter non-TTY setup when no config exists"
    );
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("setup requires a TTY"),
        "expected non-TTY setup error in stderr, got:\n{stderr}"
    );
}

#[test]
fn cli_bare_invocation_runs_doctor_when_config_exists() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let xdg = temp.path().join("xdg");
    std::fs::create_dir_all(&xdg).unwrap();
    let cwd = temp.path().join("workdir");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(xdg.join("nemo-relay")).unwrap();
    std::fs::write(xdg.join("nemo-relay/config.toml"), "[upstream]\n").unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "bare invocation should run doctor when config exists: stderr={}",
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Environment"));
    assert!(stdout.contains("Configuration"));
    assert!(stdout.contains("Agents detected"));
}

#[test]
fn cli_bare_invocation_reports_invalid_config_resolution() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let xdg = temp.path().join("xdg");
    std::fs::create_dir_all(&xdg).unwrap();
    let cwd = temp.path().join("workdir");
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(xdg.join("nemo-relay")).unwrap();
    std::fs::write(xdg.join("nemo-relay/config.toml"), "[upstream]\n").unwrap();
    std::fs::write(xdg.join("nemo-relay/plugins.toml"), "components = [\n").unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .output()
        .unwrap();

    assert!(
        !output.status.success(),
        "bare invocation should fail doctor when config resolution fails"
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Configuration"));
    assert!(stdout.contains("Resolution"));
    assert!(stdout.contains("invalid plugin TOML"));
}

#[test]
fn cli_doctor_reports_a_missing_explicit_config() {
    let temp = tempfile::tempdir().unwrap();
    let xdg = temp.path().join("xdg");
    let cwd = temp.path().join("workdir");
    let config = temp.path().join("missing/config.toml");
    std::fs::create_dir_all(&xdg).unwrap();
    std::fs::create_dir_all(&cwd).unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .args(["--config", config.to_str().unwrap(), "doctor"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stdout.contains("Configuration"));
    assert!(stdout.contains("Resolution"));
    assert!(stdout.contains(config.to_str().unwrap()));
    assert!(stdout.contains("repair or recreate"));
    assert!(stdout.contains("Some checks FAILED"));
    assert!(!stderr.contains("explicit configuration file"));
}

#[test]
fn cli_doctor_json_reports_a_missing_explicit_config() {
    let temp = tempfile::tempdir().unwrap();
    let xdg = temp.path().join("xdg");
    let cwd = temp.path().join("workdir");
    let config = temp.path().join("missing/config.toml");
    std::fs::create_dir_all(&xdg).unwrap();
    std::fs::create_dir_all(&cwd).unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .args(["--config", config.to_str().unwrap(), "doctor", "--json"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let resolution = &report["configuration"]["resolution"];
    assert_eq!(resolution["status"], "fail");
    assert!(
        resolution["details"]
            .as_str()
            .unwrap()
            .contains(config.to_str().unwrap())
    );
}

#[test]
fn cli_doctor_reports_a_missing_explicit_logging_config() {
    let temp = tempfile::tempdir().unwrap();
    let xdg = temp.path().join("xdg");
    let cwd = temp.path().join("workdir");
    let config = temp.path().join("missing/logging.toml");
    std::fs::create_dir_all(&xdg).unwrap();
    std::fs::create_dir_all(&cwd).unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .args(["--log-config-path"])
        .arg(&config)
        .arg("doctor")
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Configuration"));
    assert!(stdout.contains("Resolution"));
    assert!(stdout.contains("could not resolve logging configuration"));
    assert!(stdout.contains(config.to_str().unwrap()));
    assert!(stdout.contains("Agents detected"));
    assert!(stdout.contains("Some checks FAILED"));
}

#[test]
fn cli_doctor_json_reports_a_missing_explicit_logging_config() {
    let temp = tempfile::tempdir().unwrap();
    let xdg = temp.path().join("xdg");
    let cwd = temp.path().join("workdir");
    let config = temp.path().join("missing/logging.toml");
    std::fs::create_dir_all(&xdg).unwrap();
    std::fs::create_dir_all(&cwd).unwrap();

    let runtime_config = temp.path().join("config.toml");
    for text in ["", "[upstream]\nmisspeled = 1\n"] {
        std::fs::write(&runtime_config, text).unwrap();
        let output = Command::new(gateway_bin())
            .current_dir(&cwd)
            .env("XDG_CONFIG_HOME", &xdg)
            .env("HOME", temp.path())
            .arg("--config")
            .arg(&runtime_config)
            .arg("--log-config-path")
            .arg(&config)
            .args(["doctor", "--json"])
            .output()
            .unwrap();

        assert!(!output.status.success());
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let resolution = &report["configuration"]["resolution"];
        assert_eq!(resolution["status"], "fail");
        let details = resolution["details"].as_str().unwrap();
        assert!(details.contains(config.to_str().unwrap()));
        if !text.is_empty() {
            assert!(details.contains("unknown keys ignored: upstream.misspeled"));
        }
    }
}

#[test]
fn cli_doctor_reports_invalid_explicit_logging_config_paths() {
    let temp = tempfile::tempdir().unwrap();
    let xdg = temp.path().join("xdg");
    let cwd = temp.path().join("workdir");
    std::fs::create_dir_all(&xdg).unwrap();
    std::fs::create_dir_all(&cwd).unwrap();

    for (path, expected) in [
        (PathBuf::from("logging.toml"), "must be absolute"),
        (
            temp.path().join("logging.json"),
            "must identify a .toml file",
        ),
    ] {
        let output = Command::new(gateway_bin())
            .current_dir(&cwd)
            .env("XDG_CONFIG_HOME", &xdg)
            .env("HOME", temp.path())
            .args(["--log-config-path"])
            .arg(&path)
            .args(["doctor", "--json"])
            .output()
            .unwrap();

        assert!(!output.status.success(), "path: {}", path.display());
        let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
        let resolution = &report["configuration"]["resolution"];
        assert_eq!(resolution["status"], "fail");
        assert!(
            resolution["details"].as_str().unwrap().contains(expected),
            "path: {}, details: {}",
            path.display(),
            resolution["details"]
        );
    }
}

#[test]
fn cli_doctor_accepts_a_valid_explicit_logging_config() {
    let temp = tempfile::tempdir().unwrap();
    let xdg = temp.path().join("xdg");
    let cwd = temp.path().join("workdir");
    std::fs::create_dir_all(&xdg).unwrap();
    std::fs::create_dir_all(&cwd).unwrap();
    let (config, _log_path) = write_jsonl_logging_config(temp.path());

    let output = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .args(["--log-config-path"])
        .arg(&config)
        .args(["doctor", "--json"])
        .output()
        .unwrap();

    assert!(output.status.success());
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["configuration"]["resolution"]["status"], "pass");
}

#[test]
fn cli_doctor_reports_unsupported_ancestor_project_config() {
    let temp = tempfile::tempdir().unwrap();
    let project = temp.path().join("workspace");
    let nested = project.join("services/relay");
    let project_config = project.join(".nemo-relay/config.toml");
    std::fs::create_dir_all(&nested).unwrap();
    std::fs::create_dir_all(project_config.parent().unwrap()).unwrap();
    std::fs::write(
        &project_config,
        "[gateway]\nmax_hook_payload_bytes = 1048576\n",
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(&nested)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["doctor", "--json"])
        .output()
        .unwrap();

    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert!(report["configuration"].get("workspace").is_none());
    let unsupported = report["configuration"]["unsupported_project_files"]
        .as_array()
        .unwrap();
    let warning = unsupported
        .iter()
        .find(|entry| {
            entry["path"]
                .as_str()
                .is_some_and(|path| path.ends_with("config.toml"))
        })
        .unwrap();
    let reported_path = PathBuf::from(warning["path"].as_str().unwrap());
    assert!(
        reported_path.exists(),
        "doctor reported undiscovered workspace path {}",
        reported_path.display()
    );
    assert_eq!(
        reported_path.canonicalize().unwrap(),
        project_config.canonicalize().unwrap()
    );
    assert_eq!(warning["status"], "warn");
    assert_eq!(warning["active"], false);
}

#[test]
fn cli_doctor_json_reports_effective_upstream_auth_presence() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let project = temp.path().join("workspace");
    let nested = project.join("nested");
    let user_config = temp.path().join("xdg/nemo-relay/config.toml");
    std::fs::create_dir_all(user_config.parent().unwrap()).unwrap();
    std::fs::create_dir_all(&nested).unwrap();
    std::fs::write(
        &user_config,
        r#"
[upstream]
openai_base_url = "https://project-openai"
openai_auth_header = "Bearer project-openai"
anthropic_base_url = "https://project-anthropic"
anthropic_auth_header = "Basic project-anthropic"
"#,
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(&nested)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .env("NEMO_RELAY_OPENAI_BASE_URL", "https://env-openai")
        .args(["doctor", "--json"])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(!stdout.contains("Bearer project-openai"));
    assert!(!stdout.contains("Basic project-anthropic"));
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["configuration"]["upstream_auth"]["openai"], "unset");
    assert_eq!(
        report["configuration"]["upstream_auth"]["anthropic"],
        "configured"
    );
}

#[test]
fn cli_doctor_json_reports_unknown_upstream_auth_when_resolution_fails() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("config.toml");
    std::fs::write(
        &config,
        "[upstream]\nopenai_auth_header = \"\"\"\\\nBearer private\nsecret\"\"\"\n",
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .env("OPENAI_API_KEY", "sk-runtime")
        .args(["--config", config.to_str().unwrap(), "doctor", "--json"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(!stdout.contains("Bearer private"));
    assert!(!stdout.contains("secret"));
    assert!(!stdout.contains("sk-runtime"));
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["configuration"]["resolution"]["status"], "fail");
    assert_eq!(
        report["configuration"]["upstream_auth"]["openai"],
        "unknown"
    );
    assert_eq!(
        report["configuration"]["upstream_auth"]["anthropic"],
        "unknown"
    );
}

#[test]
fn cli_doctor_explicit_config_warns_about_ignored_malformed_project_config() {
    let temp = tempfile::tempdir().unwrap();
    let xdg = temp.path().join("xdg");
    let cwd = temp.path().join("workdir");
    let config = temp.path().join("explicit").join("config.toml");
    let workspace_config = cwd.join(".nemo-relay").join("config.toml");
    std::fs::create_dir_all(&xdg).unwrap();
    std::fs::create_dir_all(cwd.join(".nemo-relay")).unwrap();
    std::fs::create_dir_all(config.parent().unwrap()).unwrap();
    std::fs::write(&workspace_config, "[upstream\n").unwrap();
    std::fs::write(&config, "[upstream]\n").unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .args(["--config", config.to_str().unwrap(), "doctor", "--json"])
        .output()
        .unwrap();

    assert!(output.status.success());
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(
        report["configuration"]["explicit"]["path"],
        config.display().to_string()
    );
    assert_eq!(report["configuration"]["explicit"]["status"], "pass");
    assert_eq!(report["configuration"]["explicit"]["active"], true);
    let warning = report["configuration"]["unsupported_project_files"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| {
            entry["path"]
                .as_str()
                .is_some_and(|path| path.ends_with("config.toml"))
        })
        .unwrap();
    assert_eq!(
        PathBuf::from(warning["path"].as_str().unwrap())
            .canonicalize()
            .unwrap(),
        workspace_config.canonicalize().unwrap()
    );
    assert_eq!(warning["status"], "warn");
    assert_eq!(warning["active"], false);
    assert_eq!(report["configuration"]["global"]["status"], "info");
    assert_eq!(report["configuration"]["global"]["active"], false);
    assert!(
        report["configuration"]["global"]["details"]
            .as_str()
            .unwrap()
            .contains("replaced by explicit --config")
    );

    let human_output = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .args(["--config", config.to_str().unwrap(), "doctor"])
        .output()
        .unwrap();
    assert!(human_output.status.success());
    let stdout = String::from_utf8_lossy(&human_output.stdout);
    assert!(stdout.contains("Explicit"));
    assert!(stdout.contains(config.to_str().unwrap()));
    assert!(stdout.contains("Unsupported"));
    assert!(stdout.contains("ignored"));
    assert!(stdout.contains("replaced by explicit --config"));
}

#[test]
fn cli_doctor_reports_invalid_explicit_config_and_layered_plugins() {
    let temp = tempfile::tempdir().unwrap();
    let xdg = temp.path().join("xdg");
    let cwd = temp.path().join("workdir");
    let config_dir = temp.path().join("explicit");
    let config = config_dir.join("config.toml");
    let project_plugins = cwd.join(".nemo-relay").join("plugins.toml");
    std::fs::create_dir_all(&xdg).unwrap();
    std::fs::create_dir_all(&cwd).unwrap();
    std::fs::create_dir_all(&config_dir).unwrap();
    std::fs::create_dir_all(cwd.join(".nemo-relay")).unwrap();
    std::fs::write(&project_plugins, "components = [\n").unwrap();

    std::fs::write(&config, "[upstream\n").unwrap();
    let invalid_config = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .args(["--config", config.to_str().unwrap(), "doctor"])
        .output()
        .unwrap();
    assert!(!invalid_config.status.success());
    assert!(String::from_utf8_lossy(&invalid_config.stdout).contains("invalid TOML"));

    std::fs::write(&config, "[upstream]\n").unwrap();
    std::fs::write(config_dir.join("plugins.toml"), "components = [\n").unwrap();
    let invalid_plugins = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .args(["--config", config.to_str().unwrap(), "doctor"])
        .output()
        .unwrap();
    assert!(!invalid_plugins.status.success());
    let stdout = String::from_utf8_lossy(&invalid_plugins.stdout);
    assert!(stdout.contains("invalid plugin TOML"));
    assert!(stdout.contains(&config_dir.join("plugins.toml").display().to_string()));

    std::fs::write(
        config_dir.join("plugins.toml"),
        "version = 1\ncomponents = []\n",
    )
    .unwrap();
    let ignored_project_plugins = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .args(["--config", config.to_str().unwrap(), "doctor"])
        .output()
        .unwrap();
    assert!(ignored_project_plugins.status.success());
    let stdout = String::from_utf8_lossy(&ignored_project_plugins.stdout);
    assert!(stdout.contains("Unsupported"));
    assert!(stdout.contains("ignored"));

    std::fs::write(&project_plugins, "version = 1\ncomponents = []\n").unwrap();
    let valid_config = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .args(["--config", config.to_str().unwrap(), "doctor", "--json"])
        .output()
        .unwrap();
    let report: serde_json::Value = serde_json::from_slice(&valid_config.stdout).unwrap();
    assert_eq!(report["configuration"]["resolution"]["status"], "pass");
    let plugin_configs = report["configuration"]["plugin_configs"]
        .as_array()
        .unwrap();
    let path = config_dir.join("plugins.toml");
    let expected = path.canonicalize().unwrap();
    let layer = plugin_configs
        .iter()
        .find(|config| {
            config["path"]
                .as_str()
                .map(PathBuf::from)
                .and_then(|reported| reported.canonicalize().ok())
                .is_some_and(|reported| reported == expected)
        })
        .unwrap_or_else(|| {
            panic!(
                "doctor should report layered plugin source {}",
                path.display()
            )
        });
    assert_ne!(
        layer["status"],
        "fail",
        "doctor should clear invalid diagnostics for {}",
        path.display()
    );
}

#[test]
fn cli_plugin_doctor_is_not_preempted_by_a_missing_runtime_config() {
    let temp = tempfile::tempdir().unwrap();
    let xdg = temp.path().join("xdg");
    let cwd = temp.path().join("workdir");
    let config = temp.path().join("missing/config.toml");
    std::fs::create_dir_all(&xdg).unwrap();
    std::fs::create_dir_all(&cwd).unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .args([
            "--config",
            config.to_str().unwrap(),
            "doctor",
            "--plugin",
            "all",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("no installed Claude Code or Codex integration state"));
    assert!(!stderr.contains("explicit configuration file"));
}

#[test]
fn cli_run_dry_run_resolves_config_and_command() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("config.toml");
    let xdg = temp.path().join("xdg");
    std::fs::create_dir_all(&xdg).unwrap();
    std::fs::write(
        &config,
        r#"
[upstream]
openai_base_url = "https://file-openai"
anthropic_base_url = "https://file-anthropic"

[agents.codex]
command = "codex exec"
"#,
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(temp.path())
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .args([
            "--config",
            config.to_str().unwrap(),
            "run",
            "--agent",
            "codex",
            "--dry-run",
        ])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("agent = codex"));
    assert!(stdout.contains("openai_base_url = https://file-openai"));
    let argv = stdout
        .lines()
        .find(|line| line.starts_with("argv = "))
        .expect("dry-run output should include argv");
    assert!(argv.starts_with("argv = codex exec --config "), "{stdout}");
}

#[test]
fn invocation_diagnostic_cli_warns_with_default_logging() {
    for command in [
        vec!["run", "--agent", "claude", "--dry-run"],
        vec!["claude", "--dry-run"],
        vec!["run", "--agent", "claude", "--dry-run", "--print"],
    ] {
        let temp = tempfile::tempdir().unwrap();
        let output = Command::new(gateway_bin())
            .current_dir(temp.path())
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .env("HOME", temp.path())
            .env(
                "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
                temp.path().join("system"),
            )
            .env_remove("NEMO_RELAY_LOG")
            .env_remove("NEMO_RELAY_LOG_CONFIG_PATH")
            .env_remove("NEMO_RELAY_LOG_STDERR")
            .env_remove("NEMO_RELAY_LOG_STDERR_FORMAT")
            .args(&command)
            .args(["--", "/opt/bin/claude-code.exe", "-p", "synthetic prompt"])
            .output()
            .unwrap();

        assert!(output.status.success(), "{command:?}: {output:?}");
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(!stderr.contains("/opt/bin/claude-code.exe"), "{stderr}");
        assert!(!stderr.contains("synthetic prompt"), "{stderr}");

        let stdout = String::from_utf8_lossy(&output.stdout);
        let warnings: Vec<_> = stdout
            .lines()
            .filter(|line| line.starts_with("warning = "))
            .collect();
        assert_eq!(
            warnings,
            [
                "warning = Possible duplicate agent executable after `--`; remove the repeated executable"
            ],
            "{command:?}: {stdout}"
        );
        let argv = stdout
            .lines()
            .find(|line| line.starts_with("argv = "))
            .expect("dry run should print the resolved argv");
        assert!(
            argv.contains("/opt/bin/claude-code.exe -p synthetic prompt"),
            "{argv}"
        );
        assert!(!temp.path().join("xdg/nemo-relay/config.toml").exists());
    }
}

#[test]
fn invocation_diagnostic_cli_keeps_stdout_empty_when_dry_run_cannot_build_plan() {
    let temp = tempfile::tempdir().unwrap();
    let output = Command::new(gateway_bin())
        .current_dir(temp.path())
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env(
            "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
            temp.path().join("system"),
        )
        .env("PI_CODING_AGENT_DIR", temp.path().join("pi"))
        .env_remove("NEMO_RELAY_PI_EXTENSION")
        .env_remove("NEMO_RELAY_LOG_CONFIG_PATH")
        .args(["--log-level", "warn", "pi", "--dry-run", "--", "pi"])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("could not locate the NeMo Relay pi extension"),
        "{stderr}"
    );
    assert!(
        stderr.contains("possible_duplicate_agent_executable"),
        "{stderr}"
    );
    assert!(
        output.stdout.is_empty(),
        "{:?}",
        String::from_utf8_lossy(&output.stdout)
    );
}

#[test]
fn invocation_diagnostic_cli_warns_during_dry_run_without_rewriting_the_plan() {
    let temp = tempfile::tempdir().unwrap();
    let (logging_config, log_path) = write_jsonl_logging_config(temp.path());
    let config = temp.path().join("config.toml");
    std::fs::write(
        &config,
        r#"
[upstream]
openai_base_url = "http://127.0.0.1:1"
anthropic_base_url = "http://127.0.0.1:1"
"#,
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["--log-config-path"])
        .arg(&logging_config)
        .args([
            "--config",
            config.to_str().unwrap(),
            "run",
            "--agent",
            "claude",
            "--dry-run",
            "--",
            "/opt/bin/claude-code.exe",
            "-p",
            "synthetic prompt",
        ])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("possible_duplicate_agent_executable"),
        "{stderr}"
    );
    assert!(!stderr.contains("/opt/bin/claude-code.exe"));
    assert!(!stderr.contains("synthetic prompt"));
    for line in stderr.lines() {
        serde_json::from_str::<serde_json::Value>(line)
            .expect("stderr logging should remain valid JSONL");
    }

    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        stdout.contains("/opt/bin/claude-code.exe -p synthetic prompt"),
        "{stdout}"
    );

    let diagnostic = read_jsonl_event(&log_path, "agent_invocation_warning");
    assert_eq!(diagnostic["fields"]["agent"], "claude");
    assert_eq!(diagnostic["fields"]["duplicate_executable"], "claude");
    let diagnostic = diagnostic.to_string();
    assert!(!diagnostic.contains("/opt/bin/claude-code.exe"));
    assert!(!diagnostic.contains("synthetic prompt"));
}

#[test]
fn claude_hook_downgrade_cli_is_visible_structured_and_redacted() {
    let temp = tempfile::tempdir().unwrap();
    let (logging_config, log_path) = write_jsonl_logging_config(temp.path());
    let config = temp.path().join("config.toml");
    std::fs::write(
        &config,
        r#"
[upstream]
openai_base_url = "http://127.0.0.1:1"
anthropic_base_url = "http://127.0.0.1:1"

[agents.claude]
command = "mise --bare exec -- claude"
"#,
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .env_remove("CLAUDE_CODE_SAFE_MODE")
        .env_remove("CLAUDE_CODE_SIMPLE")
        .args(["--log-config-path"])
        .arg(&logging_config)
        .args([
            "--config",
            config.to_str().unwrap(),
            "run",
            "--agent",
            "claude",
            "--dry-run",
            "--",
            "--safe-mode",
            "-p",
            "private prompt sentinel",
        ])
        .output()
        .unwrap();

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("Claude hooks at risk (Claude safe mode)"));
    assert!(
        stderr.contains("claude_relay_hook_integrity_at_risk"),
        "{stderr}"
    );
    assert!(!stderr.contains("private prompt sentinel"));

    let diagnostic = read_jsonl_event(&log_path, "agent_invocation_warning");
    assert_eq!(
        diagnostic["fields"]["diagnostic_code"],
        "claude_relay_hook_integrity_at_risk"
    );
    assert_eq!(diagnostic["fields"]["safe_mode_signal"], true);
    assert_eq!(diagnostic["fields"]["bare_mode_signal"], false);
    assert_eq!(diagnostic["fields"]["model_routing"], "configured");
    assert_eq!(diagnostic["fields"]["hook_integrity"], "at_risk");
    assert_eq!(diagnostic["fields"]["command_modified"], false);
    assert_eq!(
        diagnostic["fields"]["action"],
        "remove_hook_disabling_claude_mode_if_hook_integrity_is_required"
    );
    assert_eq!(diagnostic["fields"]["arguments_redacted"], true);
    assert!(!diagnostic.to_string().contains("private prompt sentinel"));
}

#[cfg(unix)]
#[test]
fn claude_bare_hook_warning_is_visible_in_a_default_non_tty_live_run() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    let xdg = temp.path().join("xdg");
    std::fs::create_dir_all(&home).unwrap();
    std::fs::create_dir_all(&xdg).unwrap();
    let agent = temp.path().join("fake-claude");
    std::fs::write(
        &agent,
        "#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then\n  echo '2.1.267 (Claude Code)'\nfi\nexit 0\n",
    )
    .unwrap();
    std::fs::set_permissions(&agent, std::fs::Permissions::from_mode(0o755)).unwrap();
    let config = temp.path().join("config.toml");
    std::fs::write(
        &config,
        format!(
            "[agents.claude]\ncommand = {}\n",
            toml_basic_string(agent.to_string_lossy().as_ref())
        ),
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(temp.path())
        .env("HOME", &home)
        .env("XDG_CONFIG_HOME", &xdg)
        .env_remove("CLAUDE_CODE_SAFE_MODE")
        .env_remove("CLAUDE_CODE_SIMPLE")
        .env_remove("NEMO_RELAY_LOG")
        .env_remove("NEMO_RELAY_LOG_STDERR")
        .env_remove("NEMO_RELAY_LOG_STDERR_FORMAT")
        .env_remove("NEMO_RELAY_LOG_CONFIG_PATH")
        .env("ANTHROPIC_API_KEY", "private-live-key-sentinel")
        .args(["--config"])
        .arg(&config)
        .args([
            "run",
            "--agent",
            "claude",
            "--",
            "--bare",
            "-p",
            "private-live-prompt-sentinel",
        ])
        .output()
        .unwrap();

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(output.stdout.is_empty());
    assert!(
        stderr.contains("Claude hooks at risk (Claude bare mode)"),
        "{stderr}"
    );
    assert!(!stderr.contains("private-live-prompt-sentinel"), "{stderr}");
    assert!(!stderr.contains("private-live-key-sentinel"), "{stderr}");
    assert!(
        !stderr.contains(temp.path().to_string_lossy().as_ref()),
        "{stderr}"
    );
}

#[test]
fn invocation_diagnostic_does_not_preflight_live_launches() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("config.toml");
    std::fs::write(
        &config,
        r#"
[agents.claude]
command = "nemo-relay-test-agent-that-does-not-exist"
"#,
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args(["--log-stderr-format", "human"])
        .args([
            "--config",
            config.to_str().unwrap(),
            "run",
            "--agent",
            "claude",
            "--",
            "claude",
            "private synthetic value",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("Possible duplicate agent executable"),
        "{stderr}"
    );
    assert!(stderr.contains("error_kind=io"), "{stderr}");
    assert!(!String::from_utf8_lossy(&output.stdout).contains("warning = "));
}

#[test]
fn invocation_diagnostic_cli_ignores_agent_names_after_a_different_first_token() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("config.toml");
    std::fs::write(
        &config,
        r#"
[upstream]
openai_base_url = "http://127.0.0.1:1"
anthropic_base_url = "http://127.0.0.1:1"
"#,
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .args([
            "--config",
            config.to_str().unwrap(),
            "run",
            "--agent",
            "claude",
            "--dry-run",
            "--",
            "-p",
            "compare claude with codex",
        ])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        !stderr.contains("Possible duplicate agent executable"),
        "{stderr}"
    );
    assert!(!String::from_utf8_lossy(&output.stdout).contains("warning = "));
}

#[test]
fn invocation_diagnostic_cli_warns_for_agent_shortcut() {
    let temp = tempfile::tempdir().unwrap();
    let (logging_config, log_path) = write_jsonl_logging_config(temp.path());
    let xdg = temp.path().join("xdg");
    std::fs::create_dir_all(&xdg).unwrap();
    let cwd = temp.path().join("workdir");
    std::fs::create_dir_all(&cwd).unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(&cwd)
        .env("XDG_CONFIG_HOME", &xdg)
        .env("HOME", temp.path())
        .args(["--log-config-path"])
        .arg(&logging_config)
        .args([
            "claude",
            "--dry-run",
            "--",
            "claude",
            "-p",
            "private synthetic value",
        ])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(
        stderr.contains("possible_duplicate_agent_executable"),
        "{stderr}"
    );
    assert!(!stderr.contains("private synthetic value"), "{stderr}");

    let stdout = String::from_utf8_lossy(&output.stdout);
    let argv = stdout
        .lines()
        .find(|line| line.starts_with("argv = "))
        .expect("dry run should print the resolved argv");
    assert!(
        argv.ends_with(" claude -p private synthetic value --settings <temporary-claude-settings>"),
        "{argv}"
    );

    let diagnostic = read_jsonl_event(&log_path, "agent_invocation_warning").to_string();
    assert!(!diagnostic.contains("private synthetic value"));
    assert!(
        !xdg.join("nemo-relay/config.toml").exists(),
        "shortcut dry run must not invoke first-use setup"
    );
}

#[test]
fn cli_run_dry_run_rejects_missing_explicit_config() {
    let temp = tempfile::tempdir().unwrap();
    let missing = temp.path().join("missing-config.toml");

    let output = Command::new(gateway_bin())
        .args([
            "run",
            "--config",
            missing.to_str().unwrap(),
            "--agent",
            "codex",
            "--dry-run",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("does not exist"), "{stderr}");
    assert!(
        stderr.contains(missing.to_string_lossy().as_ref()),
        "{stderr}"
    );
}

#[test]
fn cli_run_dry_run_ignores_project_and_uses_user_and_env_config() {
    let temp = tempfile::tempdir().unwrap();
    let project = temp.path().join("project");
    let nested = project.join("nested");
    let xdg = temp.path().join("xdg/nemo-relay");
    std::fs::create_dir_all(project.join(".nemo-relay")).unwrap();
    std::fs::create_dir_all(&nested).unwrap();
    std::fs::create_dir_all(&xdg).unwrap();
    std::fs::write(
        project.join(".nemo-relay/config.toml"),
        r#"
[upstream]
openai_base_url = "https://project-openai"
"#,
    )
    .unwrap();
    std::fs::write(
        xdg.join("config.toml"),
        r#"
[upstream]
anthropic_base_url = "https://user-anthropic"

[agents.codex]
command = "codex --full-auto"
"#,
    )
    .unwrap();
    let plugin_config = temp.path().join("override-plugins.toml");
    std::fs::write(
        &plugin_config,
        r#"
version = 1

[[components]]
kind = "observability"
enabled = true

[components.config]
version = 3

[components.config.atof]
enabled = true

[[components.config.atof.sinks]]
type = "file"
output_directory = "logs"
filename = "events.jsonl"
mode = "append"
"#,
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(&nested)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .env("NEMO_RELAY_GATEWAY_BIND", "127.0.0.1:0")
        .env("NEMO_RELAY_OPENAI_BASE_URL", "https://env-openai")
        .env("NEMO_RELAY_ANTHROPIC_BASE_URL", "https://env-anthropic")
        .env("NEMO_RELAY_GEMINI_BASE_URL", "https://env-gemini")
        .env("NEMO_RELAY_MAX_HOOK_PAYLOAD_BYTES", "444")
        .env("NEMO_RELAY_MAX_PASSTHROUGH_BODY_BYTES", "555")
        .env("NEMO_RELAY_PLUGIN_CONFIG_PATH", &plugin_config)
        .args(["run", "--agent", "codex", "--dry-run"])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(stdout.contains("openai_base_url = https://env-openai"));
    assert!(stdout.contains("anthropic_base_url = https://env-anthropic"));
    assert!(stdout.contains("gemini_base_url = https://env-gemini"));
    assert!(stdout.contains("max_hook_payload_bytes = 444"));
    assert!(stdout.contains("max_passthrough_body_bytes = 555"));
    assert!(!stdout.contains("atif_dir"));
    assert!(!stdout.contains("openinference_endpoint"));
    assert!(stdout.contains("argv = codex"));
    let expected_atof_path = std::path::Path::new("logs").join("events.jsonl");
    assert!(stdout.contains(&format!("ATOF {}", expected_atof_path.display())));
}

#[test]
fn cli_run_dry_run_reports_effective_upstream_auth_presence() {
    let _implicit_config = ImplicitConfigEnvScope::without_test_hook();
    let temp = tempfile::tempdir().unwrap();
    let project = temp.path().join("project");
    let nested = project.join("nested");
    let user_config = temp.path().join("xdg/nemo-relay/config.toml");
    std::fs::create_dir_all(user_config.parent().unwrap()).unwrap();
    std::fs::create_dir_all(&nested).unwrap();
    std::fs::write(
        user_config,
        r#"
[upstream]
openai_base_url = "https://project-openai"
openai_auth_header = "Bearer project-openai"
anthropic_base_url = "https://project-anthropic"
anthropic_auth_header = "Basic project-anthropic"
"#,
    )
    .unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(&nested)
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HOME", temp.path())
        .env("NEMO_RELAY_OPENAI_BASE_URL", "https://env-openai")
        .args(["run", "--agent", "codex", "--dry-run"])
        .output()
        .unwrap();

    assert!(output.status.success());
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(!stdout.contains("Bearer project-openai"));
    assert!(!stdout.contains("Basic project-anthropic"));
    assert!(stdout.contains("openai_base_url = https://env-openai"));
    assert!(stdout.contains("openai_auth = unset"));
    assert!(stdout.contains("anthropic_auth = configured"));
}

#[test]
fn cli_run_rejects_zero_body_limit_env() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("config.toml");
    std::fs::write(&config, "").unwrap();

    let output = Command::new(gateway_bin())
        .env("NEMO_RELAY_MAX_HOOK_PAYLOAD_BYTES", "0")
        .args([
            "--config",
            config.to_str().unwrap(),
            "run",
            "--agent",
            "codex",
            "--dry-run",
        ])
        .output()
        .unwrap();

    assert!(!output.status.success());
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("NEMO_RELAY_MAX_HOOK_PAYLOAD_BYTES"));
    assert!(stderr.contains("greater than 0"));
}

// Exercise both an immediate connection failure and an export that outlives
// the launcher deadline. Neither may silently discard a completed session.
#[cfg(unix)]
#[test]
fn cli_transparent_run_reports_undelivered_traces_and_preserves_agent_exit_code() {
    for stalled in [false, true] {
        for (level, code) in [(None, 0), (Some("warn"), 7), (Some("debug"), 0)] {
            let temp = tempfile::tempdir().unwrap();
            let collector = TcpListener::bind("127.0.0.1:0").unwrap();
            let origin = format!("http://{}", collector.local_addr().unwrap());
            let collector = stalled.then_some(collector);
            let program = base64::engine::general_purpose::STANDARD.encode(format!(
                r#"import json, os, sys, urllib.request
if sys.argv[-1] == "--version":
    print("2.1.121 (Claude Code)")
    sys.exit(0)
headers = dict(line.split(": ", 1) for line in os.environ["ANTHROPIC_CUSTOM_HEADERS"].splitlines())
headers["Content-Type"] = "application/json"
for event in ["SessionStart", "SessionEnd"]:
    payload = json.dumps(dict(session_id="otel-export-test", hook_event_name=event)).encode()
    request = urllib.request.Request(os.environ["ANTHROPIC_BASE_URL"] + "/hooks/claude-code", data=payload, headers=headers)
    urllib.request.urlopen(request, timeout=5).read()
sys.exit({code})
"#
            ));
            let config = temp.path().join("config.toml");
            std::fs::write(
                &config,
                format!(
                    "[agents.claude]\ncommand = {}\n",
                    toml_basic_string(&format!(
                        "python3 -c exec(__import__('base64').b64decode('{program}')) claude"
                    ))
                ),
            )
            .unwrap();
            let plugins = temp.path().join("plugins.toml");
            std::fs::write(
                &plugins,
                format!(
                    r#"version = 1
[[components]]
kind = "observability"
enabled = true
[components.config]
version = 4
[components.config.opentelemetry]
enabled = true
[[components.config.opentelemetry.endpoints]]
type = "openinference"
endpoint = "{origin}/private-path?token=query-secret#fragment-secret"
transport = "http_binary"
timeout_millis = 30000
"#
                ),
            )
            .unwrap();
            let mut command = Command::new(gateway_bin());
            command
                .current_dir(temp.path())
                .env_clear()
                .env("PATH", std::env::var_os("PATH").unwrap_or_default())
                .env("HOME", temp.path())
                .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
                .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
                .arg("--config")
                .arg(&config)
                .arg("--plugin-config-path")
                .arg(&plugins);
            if let Some(level) = level {
                command.args(["--log-level", level]);
            }
            let started = Instant::now();
            let output = wait_child_with_output_timeout(
                command
                    .arg("claude")
                    .stdin(Stdio::null())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .unwrap(),
                Duration::from_secs(15),
            );
            drop(collector);
            let stderr = String::from_utf8_lossy(&output.stderr);
            assert_eq!(output.status.code(), Some(code), "{stderr}");
            let event = if stalled {
                "transparent_gateway_shutdown_timed_out"
            } else {
                "otel_traces_export_failed"
            };
            assert_eq!(
                stderr.matches(event).count(),
                1,
                "stalled={stalled} level={level:?} elapsed={:?}: {stderr}",
                started.elapsed()
            );
            assert!(stderr.contains(&origin), "{stderr}");
            if stalled {
                assert!(
                    stderr.contains("Telemetry delivery is unconfirmed"),
                    "{stderr}"
                );
                for secret in ["private-path", "query-secret", "fragment-secret"] {
                    assert!(!stderr.contains(secret), "{stderr}");
                }
            }
        }
    }
}

#[cfg(unix)]
#[test]
fn cli_transparent_run_preserves_interactive_terminal_job_control() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    let xdg = temp.path().join("xdg");
    let runtime = temp.path().join("runtime");
    for directory in [&home, &xdg, &runtime] {
        std::fs::create_dir_all(directory).unwrap();
    }
    let agent = temp.path().join("interactive-codex");
    std::fs::write(
        &agent,
        r#"#!/usr/bin/env python3
import os
import signal
import sys
import time

delay_after_continue = False

def handle_continue(_signal, _frame):
    if delay_after_continue:
        with open(os.environ["NEMO_RELAY_TEST_DELAY_MARKER"], "w") as marker:
            marker.write("AGENT_BG_DELAY\n")
        time.sleep(1.5)

signal.signal(signal.SIGCONT, handle_continue)

if sys.argv[1:] == ["--version"]:
    print("codex-cli 0.150.0")
    raise SystemExit(0)

print(f"AGENT_READY:{os.getppid()}:{os.getpgrp()}", flush=True)
for line in sys.stdin:
    value = line.strip()
    if value == "delay-next-continue":
        delay_after_continue = True
        print("AGENT_DELAY_ARMED", flush=True)
    else:
        print(f"AGENT_READ:{value}", flush=True)
"#,
    )
    .unwrap();
    std::fs::set_permissions(&agent, std::fs::Permissions::from_mode(0o755)).unwrap();
    let config = temp.path().join("config.toml");
    std::fs::write(
        &config,
        format!(
            "[agents.codex]\ncommand = {}\n",
            toml_basic_string(agent.to_string_lossy().as_ref())
        ),
    )
    .unwrap();
    let driver = temp.path().join("pty-driver.py");
    std::fs::write(
        &driver,
        r#"import errno
import os
import pty
import re
import select
import signal
import shlex
import sys
import termios
import time

relay, config, home, xdg, runtime = sys.argv[1:]
delay_marker = os.path.join(runtime, "agent-bg-delay")
pid, master = pty.fork()
if pid == 0:
    env = os.environ.copy()
    env.update({
        "HOME": home,
        "XDG_CONFIG_HOME": xdg,
        "XDG_RUNTIME_DIR": runtime,
        "NEMO_RELAY_PLUGIN_IDLE_TIMEOUT_SECS": "1",
        "NEMO_RELAY_TEST_DELAY_MARKER": delay_marker,
        "PS1": "RELAY_SHELL> ",
        "ENV": "/dev/null",
        "BASH_ENV": "/dev/null",
    })
    os.execve("/bin/sh", ["sh", "-i"], env)

attributes = termios.tcgetattr(master)
attributes[3] &= ~(termios.ECHO | getattr(termios, "ECHONL", 0))
termios.tcsetattr(master, termios.TCSANOW, attributes)

buffer = bytearray()
cursor = 0
reaped = False
master_open = True
relay_pid = None
relay_group = None
agent_group = None

def read_until(token, timeout=10):
    global cursor
    deadline = time.monotonic() + timeout
    expected = token.encode()
    while time.monotonic() < deadline:
        index = buffer.find(expected, cursor)
        if index >= 0:
            observed = bytes(buffer[cursor:index + len(expected)])
            cursor = index + len(expected)
            return observed.decode(errors="replace")
        ready, _, _ = select.select([master], [], [], 0.1)
        if not ready:
            continue
        try:
            chunk = os.read(master, 4096)
        except OSError as error:
            if error.errno == errno.EIO:
                break
            raise
        if not chunk:
            break
        buffer.extend(chunk)
    raise AssertionError(f"did not observe {token!r}; output={buffer.decode(errors='replace')!r}")

def wait_until_path(path, timeout=10):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if os.path.exists(path):
            return
        time.sleep(0.1)
    raise AssertionError(f"did not observe marker {path!r}; output={buffer.decode(errors='replace')!r}")

def safe_kill_group(process_group):
    if process_group is None or process_group <= 0 or process_group == pid:
        return
    try:
        os.killpg(process_group, signal.SIGKILL)
    except ProcessLookupError:
        pass

try:
    read_until("RELAY_SHELL> ")
    relay_command = " ".join(shlex.quote(value) for value in [relay, "--config", config, "run", "--agent", "codex"])
    # Keep a non-exec wrapper in Relay's shell job so suspension must target the whole group.
    wrapped_command = f"{relay_command}; relay_status=$?; exit $relay_status"
    os.write(master, f"/bin/sh -c {shlex.quote(wrapped_command)}\n".encode())

    read_until("AGENT_READY:")
    read_until("\n")
    match = re.search(rb"AGENT_READY:(\d+):(\d+)", buffer)
    assert match is not None, buffer
    relay_pid = int(match.group(1))
    agent_group = int(match.group(2))
    relay_group = os.getpgid(relay_pid)
    assert relay_group != agent_group, (relay_group, agent_group, buffer)
    assert os.tcgetpgrp(master) == agent_group, (os.tcgetpgrp(master), agent_group, buffer)

    os.write(master, b"first-line\n")
    read_until("AGENT_READ:first-line")

    os.write(master, b"\x1a")
    read_until("RELAY_SHELL> ")
    assert os.tcgetpgrp(master) == pid, (os.tcgetpgrp(master), pid, buffer)

    # Continue Relay's stopped shell job directly. Shell `bg` bookkeeping varies across the
    # macOS runner shell, but Relay only observes the process-group SIGCONT.
    os.write(master, b"jobs\n")
    read_until("Stopped")
    read_until("RELAY_SHELL> ")
    os.killpg(relay_group, signal.SIGCONT)
    time.sleep(0.1)
    assert os.tcgetpgrp(master) == pid, (os.tcgetpgrp(master), pid, buffer)
    os.write(master, b"echo BG_SHELL_OK\n")
    read_until("BG_SHELL_OK")
    read_until("RELAY_SHELL> ")
    os.write(master, b"jobs\n")
    read_until("Stopped")
    read_until("RELAY_SHELL> ")

    os.write(master, b"fg\n")
    os.write(master, b"second-line\n")
    read_until("AGENT_READ:second-line")

    # Exercise `fg` while the background agent is still running instead of already stopped on a
    # terminal read. Relay must notice that its owner group became foreground and transfer the
    # terminal to the child without requiring a second `fg`.
    os.write(master, b"delay-next-continue\n")
    read_until("AGENT_DELAY_ARMED")
    read_until("\n")
    os.write(master, b"\x1a")
    read_until("RELAY_SHELL> ")
    os.write(master, b"jobs\n")
    read_until("Stopped")
    read_until("RELAY_SHELL> ")
    os.killpg(relay_group, signal.SIGCONT)
    wait_until_path(delay_marker)
    assert os.tcgetpgrp(master) == pid, (os.tcgetpgrp(master), pid, buffer)
    os.write(master, b"fg\n")
    os.write(master, b"third-line\n")
    read_until("AGENT_READ:third-line")

    os.write(master, b"\x03")
    read_until("RELAY_SHELL> ")
    os.write(master, b"exit\n")
    os.close(master)
    master_open = False
    observed, status = os.waitpid(pid, 0)
    reaped = True
    assert observed == pid and (os.WIFEXITED(status) or os.WIFSIGNALED(status)), status
finally:
    if not reaped:
        safe_kill_group(agent_group)
        safe_kill_group(relay_group)
        try:
            os.kill(pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        if master_open:
            os.close(master)
            master_open = False
        try:
            os.waitpid(pid, 0)
        except ChildProcessError:
            pass
    if master_open:
        os.close(master)
"#,
    )
    .unwrap();

    let output = Command::new("python3")
        .current_dir(temp.path())
        .arg(&driver)
        .arg(gateway_bin())
        .arg(&config)
        .arg(&home)
        .arg(&xdg)
        .arg(&runtime)
        .output()
        .unwrap();

    assert!(
        output.status.success(),
        "PTY driver failed:\nstdout={}\nstderr={}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
}

#[cfg(unix)]
#[test]
fn cli_transparent_run_forwards_non_tty_termination_to_the_agent_tree() {
    use std::os::unix::fs::PermissionsExt;

    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    let xdg = temp.path().join("xdg");
    let runtime = temp.path().join("runtime");
    for directory in [&home, &xdg, &runtime] {
        std::fs::create_dir_all(directory).unwrap();
    }
    let agent = temp.path().join("non-tty-codex");
    std::fs::write(
        &agent,
        r#"#!/usr/bin/env python3
import os
import subprocess
import sys
import time

if sys.argv[1:] == ["--version"]:
    print("codex-cli 0.150.0")
    raise SystemExit(0)

descendant = subprocess.Popen(["sleep", "30"])
pid_path = os.environ["NEMO_RELAY_TEST_AGENT_PIDS"]
temporary_pid_path = f"{pid_path}.tmp-{os.getpid()}"
with open(temporary_pid_path, "w") as output:
    output.write(f"{os.getpid()} {descendant.pid}")
os.replace(temporary_pid_path, pid_path)
while True:
    time.sleep(1)
"#,
    )
    .unwrap();
    std::fs::set_permissions(&agent, std::fs::Permissions::from_mode(0o755)).unwrap();
    let config = temp.path().join("config.toml");
    std::fs::write(
        &config,
        format!(
            "[agents.codex]\ncommand = {}\n",
            toml_basic_string(agent.to_string_lossy().as_ref())
        ),
    )
    .unwrap();

    for (signal, signal_name) in [
        (libc::SIGHUP, "SIGHUP"),
        (libc::SIGINT, "SIGINT"),
        (libc::SIGQUIT, "SIGQUIT"),
        (libc::SIGTERM, "SIGTERM"),
    ] {
        assert_non_tty_signal_forwarding(
            temp.path(),
            &config,
            &home,
            &xdg,
            &runtime,
            signal,
            signal_name,
        );
    }
}

#[cfg(unix)]
#[test]
fn cli_sigkill_cleans_agent_descendants_and_temporary_directories() {
    for (agent_name, version, temp_prefix) in [
        (
            "claude",
            "2.1.300 (Claude Code)",
            Some("nemo-relay-claude-plugin-"),
        ),
        (
            "codex",
            "codex-cli 0.150.0",
            Some("nemo-relay-codex-hooks-"),
        ),
        ("pi", "1.6.0", None),
    ] {
        // Spaces and shell metacharacters must remain literal cleanup arguments.
        let temp = tempfile::tempdir().unwrap();
        let root = temp.path();
        let tmp = root.join("tmp ' $ watchdog");
        std::fs::create_dir(&tmp).unwrap();
        let unrelated = tmp.join("unrelated-run");
        std::fs::create_dir(&unrelated).unwrap();
        std::fs::write(unrelated.join("keep"), "unrelated run").unwrap();
        let pids = root.join("agent-pids");
        // An inline Python wrapper avoids platform security checks on newly created executables.
        // The final host token also exercises the supported wrapper-command launch path.
        let program = base64::engine::general_purpose::STANDARD.encode(format!(
            r#"import os, subprocess, sys
if sys.argv[-1] == "--version":
    print("{version}")
    sys.exit(0)
descendant = subprocess.Popen(["/bin/sleep", "60"])
path = os.environ["NEMO_RELAY_TEST_AGENT_PIDS"]
with open(path + ".tmp", "w") as output:
    output.write(f"{{os.getpid()}} {{descendant.pid}}")
os.replace(path + ".tmp", path)
os.execl("/bin/sleep", "sleep", "60")
"#
        ));
        let config = root.join("config.toml");
        std::fs::write(
            &config,
            format!(
                "[agents.{agent_name}]\ncommand = {}\n",
                toml_basic_string(&format!(
                    "python3 -c exec(__import__('base64').b64decode('{program}')) {agent_name}"
                ))
            ),
        )
        .unwrap();
        let plugins = root.join("plugins.toml");
        std::fs::write(&plugins, "version = 1\ncomponents = []\n").unwrap();
        let mut relay = ChildGuard::new(
            Command::new(gateway_bin())
                .current_dir(root)
                .env_clear()
                .env("PATH", std::env::var_os("PATH").unwrap_or_default())
                .arg("--config")
                .arg(&config)
                .arg("--plugin-config-path")
                .arg(&plugins)
                .arg(agent_name)
                .env("HOME", root)
                .env("XDG_CONFIG_HOME", root.join("xdg"))
                .env("TMPDIR", &tmp)
                .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
                .env("NEMO_RELAY_TEST_AGENT_PIDS", &pids)
                .env(
                    "NEMO_RELAY_PI_EXTENSION",
                    Path::new(env!("CARGO_MANIFEST_DIR")).join("assets/pi-extension"),
                )
                .env("PI_CODING_AGENT_DIR", root.join("pi-home"))
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::piped())
                .spawn()
                .unwrap(),
        );
        wait_for_agent_pid_file(relay.child_mut(), &pids, agent_name);
        let supervised_pids: Vec<i32> = std::fs::read_to_string(&pids)
            .unwrap()
            .split_whitespace()
            .map(|pid| pid.parse().unwrap())
            .collect();
        assert_eq!(supervised_pids.len(), 2);
        let run_dirs: Vec<_> = std::fs::read_dir(&tmp)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| path != &unrelated)
            .collect();
        if let Some(prefix) = temp_prefix {
            assert!(
                run_dirs.iter().any(|path| path
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .starts_with(prefix)),
                "missing {agent_name} launch directory"
            );
        }
        // Killing only Relay must also stop a descendant holding inherited standard streams.
        relay.child_mut().kill().unwrap();
        assert!(!relay.wait().success());
        for pid in supervised_pids {
            assert_process_exits(pid, "SIGKILL");
        }
        let deadline = Instant::now() + Duration::from_secs(5);
        while run_dirs.iter().any(|path| path.exists()) {
            assert!(
                Instant::now() < deadline,
                "{agent_name} temporary launch directory survived SIGKILL"
            );
            thread::sleep(Duration::from_millis(20));
        }
        assert_eq!(
            std::fs::read_to_string(unrelated.join("keep")).unwrap(),
            "unrelated run"
        );
    }
}

#[cfg(unix)]
#[allow(clippy::too_many_arguments)]
fn assert_non_tty_signal_forwarding(
    root: &Path,
    config: &Path,
    home: &Path,
    xdg: &Path,
    runtime: &Path,
    signal: i32,
    signal_name: &str,
) {
    let pids = root.join(format!("agent-pids-{signal_name}"));
    let mut relay = Command::new(gateway_bin())
        .current_dir(root)
        .args([
            "--config",
            config.to_str().unwrap(),
            "run",
            "--agent",
            "codex",
        ])
        .env("HOME", home)
        .env("XDG_CONFIG_HOME", xdg)
        .env("XDG_RUNTIME_DIR", runtime)
        .env("NEMO_RELAY_TEST_AGENT_PIDS", &pids)
        .stdin(Stdio::null())
        .stdout(Stdio::null())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    wait_for_agent_pid_file(&mut relay, &pids, signal_name);
    let supervised_pids = std::fs::read_to_string(&pids)
        .unwrap()
        .split_whitespace()
        .map(|value| value.parse::<i32>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(supervised_pids.len(), 2);

    // SAFETY: Relay's PID is live and owned by this test; each signal is caught and forwarded.
    assert_eq!(unsafe { libc::kill(relay.id() as i32, signal) }, 0);
    assert!(!wait_child(&mut relay).success());
    for pid in supervised_pids {
        assert_process_exits(pid, signal_name);
    }
}

#[cfg(unix)]
fn wait_for_agent_pid_file(relay: &mut std::process::Child, pids: &Path, signal_name: &str) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !pids.is_file() {
        if Instant::now() >= deadline {
            // SAFETY: Relay's PID is live and owned by this test; SIGTERM exercises its registered
            // cleanup path so any partially started descendants are reaped.
            let _ = unsafe { libc::kill(relay.id() as i32, libc::SIGTERM) };
            let _ = relay.kill();
            let _ = relay.wait();
            panic!("agent PID file was not created for {signal_name}");
        }
        thread::sleep(Duration::from_millis(20));
    }
}

#[cfg(unix)]
fn assert_process_exits(pid: i32, signal_name: &str) {
    let deadline = Instant::now() + Duration::from_secs(5);
    loop {
        // SAFETY: Signal zero is a read-only existence check for the recorded child PID.
        let result = unsafe { libc::kill(pid, 0) };
        if result == -1 && std::io::Error::last_os_error().raw_os_error() == Some(libc::ESRCH) {
            return;
        }
        assert!(
            Instant::now() < deadline,
            "coding-agent process {pid} survived Relay {signal_name}"
        );
        thread::sleep(Duration::from_millis(20));
    }
}

#[test]
fn cli_hook_forward_posts_payload_headers_and_prints_response() {
    let temp = tempfile::tempdir().unwrap();
    let (server_url, received) =
        spawn_verified_hook_server(temp.path(), 200, r#"{"continue":true}"#);
    let mut child = Command::new(gateway_bin())
        .args([
            "hook-forward",
            "codex",
            "--profile",
            "coverage",
            "--session-metadata",
            r#"{"team":"cli"}"#,
            "--gateway-mode",
            "passthrough",
            "--fail-closed",
        ])
        .env("NEMO_RELAY_GATEWAY_URL", &server_url)
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(br#"{"hook_event_name":"sessionStart"}"#)
        .unwrap();
    let output = child.wait_with_output().unwrap();
    let request = received.recv_timeout(Duration::from_secs(2)).unwrap();

    assert!(output.status.success());
    assert_eq!(
        String::from_utf8_lossy(&output.stdout).trim(),
        r#"{"continue":true}"#
    );
    assert!(request.contains("POST /hooks/codex HTTP/1.1"));
    assert!(request.contains("x-nemo-relay-config-profile: coverage"));
    assert!(request.contains("x-nemo-relay-gateway-mode: passthrough"));
    assert!(request.contains(r#"{"hook_event_name":"sessionStart"}"#));
}

#[test]
fn cli_hook_forward_preserves_large_utf8_payload_through_verified_tls() {
    let temp = tempfile::tempdir().unwrap();
    let (server_url, received) =
        spawn_verified_hook_server(temp.path(), 200, r#"{"continue":true}"#);
    let payload = serde_json::json!({
        "hook_event_name": "sessionStart",
        "context": "\u{03c0}".repeat(32 * 1024),
    })
    .to_string();
    let mut child = Command::new(gateway_bin())
        .args(["hook-forward", "codex", "--fail-closed"])
        .env("NEMO_RELAY_GATEWAY_URL", &server_url)
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(payload.as_bytes())
        .unwrap();
    let output = wait_child_with_output(child);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let request = received.recv_timeout(Duration::from_secs(2)).unwrap();
    assert_eq!(request.split_once("\r\n\r\n").unwrap().1, payload);
    assert_eq!(output.stdout, b"{\"continue\":true}\n");
}

#[test]
fn cli_hook_forward_debug_records_are_safe_and_do_not_include_hook_details() {
    let temp = tempfile::tempdir().unwrap();
    let (config_path, log_path) = write_debug_jsonl_logging_config(temp.path());
    let (server_url, received) =
        spawn_verified_hook_server(temp.path(), 200, r#"{"continue":true}"#);
    let sentinels = [
        "NEMO_RELAY_TOOL_SENTINEL",
        "NEMO_RELAY_ARGUMENT_SENTINEL",
        "NEMO_RELAY_RESULT_SENTINEL",
        "NEMO_RELAY_PROMPT_SENTINEL",
        "NEMO_RELAY_PROVIDER_SENTINEL",
        "NEMO_RELAY_MODEL_SENTINEL",
        "NEMO_RELAY_HEADER_SENTINEL",
        "NEMO_RELAY_URL_SENTINEL",
        "NEMO_RELAY_CREDENTIAL_SENTINEL",
    ];
    let payload = r#"{
        "hook_event_name":"NEMO_RELAY_EVENT_SENTINEL",
        "tool_name":"NEMO_RELAY_TOOL_SENTINEL",
        "tool_input":{"argument":"NEMO_RELAY_ARGUMENT_SENTINEL"},
        "tool_result":"NEMO_RELAY_RESULT_SENTINEL",
        "prompt":"NEMO_RELAY_PROMPT_SENTINEL"
    }"#;
    let metadata = r#"{"provider":"NEMO_RELAY_PROVIDER_SENTINEL","model":"NEMO_RELAY_MODEL_SENTINEL","headers":"NEMO_RELAY_HEADER_SENTINEL","url":"NEMO_RELAY_URL_SENTINEL","credential":"NEMO_RELAY_CREDENTIAL_SENTINEL"}"#;
    let mut child = Command::new(gateway_bin())
        .args(["--log-config-path"])
        .arg(&config_path)
        .args([
            "hook-forward",
            "codex",
            "--profile",
            "coverage",
            "--session-metadata",
            metadata,
            "--gateway-mode",
            "passthrough",
            "--fail-closed",
        ])
        .env("NEMO_RELAY_GATEWAY_URL", &server_url)
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(payload.as_bytes())
        .unwrap();
    let output = child.wait_with_output().unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let request = received.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(request.contains("NEMO_RELAY_TOOL_SENTINEL"));
    let contents = std::fs::read_to_string(&log_path).unwrap();
    for sentinel in sentinels {
        assert!(
            !contents.contains(sentinel),
            "operational log exposed sensitive input: {sentinel}"
        );
    }
    assert!(!contents.contains("NEMO_RELAY_EVENT_SENTINEL"));
    let records = read_jsonl_records(&log_path);
    for event in ["hook_started", "hook_completed"] {
        assert!(
            records
                .iter()
                .any(|record| record["event"] == event && record["level"] == "debug"),
            "missing debug {event} record: {records:?}"
        );
    }
}

#[test]
fn cli_forward_only_unfenced_hook_posts_to_an_authenticated_gateway_without_recovery() {
    let (output, requests) = run_forward_only_fake_bootstrap_listener(FakeBootstrapProof::Valid);
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(
        requests
            .iter()
            .any(|request| request.starts_with("POST /hooks/codex "))
    );
    assert_eq!(requests.len(), 3, "healthy forwarding uses one connection");
    assert!(requests[0].starts_with("GET /bootstrap/tunnel "));
    assert!(requests[1].starts_with("GET /healthz "));
    assert!(requests[2].starts_with("POST /hooks/codex "));
}

#[test]
fn cli_forward_only_retries_once_during_startup_and_at_handoff() {
    for delay in [Duration::from_millis(300), Duration::ZERO] {
        let (output, requests) = run_fake_bootstrap_listener_with_options(
            FakeBootstrapProof::Valid,
            None,
            true,
            Some(delay),
            "SessionStart",
        );
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(requests.len(), 4);
        assert!(requests[0].starts_with("GET /bootstrap/tunnel "));
        assert!(requests[1].starts_with("GET /bootstrap/tunnel "));
        assert!(requests[2].starts_with("GET /healthz "));
        assert!(requests[3].starts_with("POST /hooks/codex "));
    }
}

#[test]
fn cli_forward_only_rejects_invalid_tunnel_responses_without_readiness_fallback() {
    for proof in [
        FakeBootstrapProof::Missing,
        FakeBootstrapProof::Wrong,
        FakeBootstrapProof::ValidWithWrongUpgrade,
    ] {
        let (output, requests) = run_forward_only_fake_bootstrap_listener(proof);

        assert!(!output.status.success());
        assert!(
            String::from_utf8_lossy(&output.stderr)
                .contains("gateway did not establish an authenticated Relay TLS tunnel")
        );
        assert_eq!(
            requests.len(),
            1,
            "invalid tunnel must not retry: {requests:#?}"
        );
        assert!(requests[0].starts_with("GET /bootstrap/tunnel "));
    }
}

#[test]
fn cli_forward_only_never_reconnects_payload_after_authenticated_connection_closes() {
    let temp = tempfile::tempdir().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let key_path = temp
        .path()
        .join("xdg")
        .join("nemo-relay")
        .join("bootstrap")
        .join("fingerprint-hmac.key");
    std::fs::create_dir_all(key_path.parent().unwrap()).unwrap();
    let key = [0x5a_u8; 32];
    std::fs::write(&key_path, key).unwrap();
    write_test_tls_identity(key_path.parent().unwrap());
    let stopped = Arc::new(AtomicBool::new(false));
    let requests = Arc::new(Mutex::new(Vec::new()));
    let server_stopped = stopped.clone();
    let server_requests = requests.clone();
    let server = thread::spawn(move || -> Result<usize, String> {
        listener.set_nonblocking(true).unwrap();
        let mut stream = accept_bootstrap_connection(&listener, &server_stopped)?;
        stream.set_nonblocking(false).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut request = read_http_request(&mut stream);
        server_requests.lock().unwrap().push(request.clone());
        if request.starts_with("GET /healthz ") {
            write_phase_health_response(&mut stream, &request, &key)?;
            drop(stream);
            stream = accept_bootstrap_connection(&listener, &server_stopped)?;
            stream.set_nonblocking(false).unwrap();
            stream
                .set_read_timeout(Some(Duration::from_secs(2)))
                .unwrap();
            request = read_http_request(&mut stream);
            server_requests.lock().unwrap().push(request.clone());
        }
        if !request.starts_with("GET /bootstrap/tunnel ") {
            return Err(format!("unexpected tunnel request: {request}"));
        }
        let fingerprint = bootstrap_request_header(&request, "x-nemo-relay-bootstrap-fingerprint")
            .ok_or_else(|| "tunnel omitted its fingerprint".to_string())?;
        let nonce = bootstrap_request_header(&request, "x-nemo-relay-bootstrap-nonce")
            .ok_or_else(|| "tunnel omitted its nonce".to_string())?;
        let proof = fake_bootstrap_proof(
            &key,
            &format!(
                "nemo-relay/listener/v2\0{fingerprint}\0{}\0test-instance",
                stream.local_addr().unwrap()
            ),
            nonce,
        );
        stream
            .write_all(
                format!(
                    "HTTP/1.1 101 Switching Protocols\r\nX-NeMo-Relay-Bootstrap-Proof: {proof}\r\nX-NeMo-Relay-Instance-Id: test-instance\r\nConnection: upgrade\r\nUpgrade: nemo-relay-tls\r\nContent-Length: 0\r\n\r\n"
                )
                .as_bytes(),
            )
            .map_err(|error| format!("tunnel response failed: {error}"))?;
        // Close after proving Relay identity but before completing TLS. A replacement listener on
        // the same port must never receive the lifecycle payload on a fresh connection.
        drop(stream);
        collect_replacement_requests(&listener, &server_stopped, &server_requests);
        Ok(2)
    });

    let mut child = Command::new(gateway_bin())
        .args([
            "hook-forward",
            "codex",
            "--gateway-url",
            &format!("http://{address}"),
            "--forward-only",
            "--fail-closed",
        ])
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("XDG_RUNTIME_DIR", temp.path().join("runtime"))
        .env("TMPDIR", temp.path())
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(b"{\"session_id\":\"replacement-race\"}")
        .unwrap();
    let output = wait_child_with_output(child);
    stopped.store(true, Ordering::Relaxed);
    let authenticated_phases = server.join().unwrap().unwrap();
    let requests = Arc::try_unwrap(requests).unwrap().into_inner().unwrap();

    assert_eq!(authenticated_phases, 2);
    assert!(!output.status.success());
    assert_eq!(
        requests.len(),
        1,
        "authenticated failure must not reconnect: {requests:#?}"
    );
    assert_eq!(
        requests
            .iter()
            .filter(|request| request.starts_with("POST "))
            .count(),
        0,
        "replacement listener received a lifecycle payload: {requests:#?}"
    );
}

fn accept_bootstrap_connection(
    listener: &TcpListener,
    stopped: &AtomicBool,
) -> Result<std::net::TcpStream, String> {
    let deadline = Instant::now() + Duration::from_secs(4);
    loop {
        if stopped.load(Ordering::Relaxed) {
            return Err("hook-forward exited before authenticated tunnel".into());
        }
        match listener.accept() {
            Ok((stream, _)) => return Ok(stream),
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                if Instant::now() >= deadline {
                    return Err("timed out waiting for authenticated tunnel".into());
                }
                thread::sleep(Duration::from_millis(5));
            }
            Err(error) => return Err(format!("bootstrap listener failed: {error}")),
        }
    }
}

fn write_phase_health_response(
    stream: &mut std::net::TcpStream,
    request: &str,
    key: &[u8],
) -> Result<(), String> {
    let fingerprint = bootstrap_request_header(request, "x-nemo-relay-bootstrap-fingerprint")
        .ok_or_else(|| "health probe omitted its fingerprint".to_string())?;
    let nonce = bootstrap_request_header(request, "x-nemo-relay-bootstrap-nonce")
        .ok_or_else(|| "health probe omitted its nonce".to_string())?;
    let proof = fake_bootstrap_proof(
        key,
        &format!(
            "nemo-relay/listener/v2\0{fingerprint}\0{}\0phase-health",
            stream.local_addr().unwrap()
        ),
        nonce,
    );
    let body = format!(
        r#"{{"status":"ok","service":"nemo-relay","version":"{}","bootstrap_protocol":{},"instance_id":"phase-health"}}"#,
        env!("CARGO_PKG_VERSION"),
        BOOTSTRAP_PROTOCOL_VERSION,
    );
    stream
        .write_all(
            format!(
                "HTTP/1.1 200 OK\r\nX-NeMo-Relay-Bootstrap-Proof: {proof}\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        )
        .map_err(|error| format!("health response failed: {error}"))
}

fn collect_replacement_requests(
    listener: &TcpListener,
    stopped: &AtomicBool,
    requests: &Mutex<Vec<String>>,
) {
    let deadline = Instant::now() + Duration::from_secs(5);
    while !stopped.load(Ordering::Relaxed) && Instant::now() < deadline {
        match listener.accept() {
            Ok((mut stream, _)) => {
                stream.set_nonblocking(false).unwrap();
                stream
                    .set_read_timeout(Some(Duration::from_secs(2)))
                    .unwrap();
                requests
                    .lock()
                    .unwrap()
                    .push(read_http_request(&mut stream));
            }
            Err(error) if error.kind() == std::io::ErrorKind::WouldBlock => {
                thread::sleep(Duration::from_millis(5));
            }
            Err(error) => panic!("replacement listener failed: {error}"),
        }
    }
}

#[test]
fn cli_transparent_run_suppresses_persistent_hooks_and_rejects_a_foreign_gateway() {
    let persistent = Command::new(gateway_bin())
        .args([
            "hook-forward",
            "codex",
            "--gateway-url",
            "http://127.0.0.1:1",
            "--forward-only",
            "--fail-closed",
        ])
        .env("NEMO_RELAY_TRANSPARENT_RUN", "1")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .and_then(|mut child| {
            child
                .stdin
                .take()
                .unwrap()
                .write_all(b"{\"secret\":\"must-not-leave-stdin\"}")?;
            child.wait_with_output()
        })
        .unwrap();
    assert!(persistent.status.success());
    assert!(persistent.stdout.is_empty());
    assert!(persistent.stderr.is_empty());

    let temp = tempfile::tempdir().unwrap();
    write_test_tls_identity(&temp.path().join("xdg/nemo-relay/bootstrap"));
    let (server_url, received) = spawn_single_request_server(200, r#"{"continue":true}"#);
    let owned = Command::new(gateway_bin())
        .args([
            "hook-forward",
            "codex",
            "--transparent-run",
            "--fail-closed",
        ])
        .env("NEMO_RELAY_TRANSPARENT_RUN", "1")
        .env("NEMO_RELAY_GATEWAY_URL", &server_url)
        .env("NEMO_RELAY_PROXY_CREDENTIAL", "nrp_foreign-test-credential")
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .and_then(|mut child| {
            child
                .stdin
                .take()
                .unwrap()
                .write_all(b"{\"session_id\":\"owned\"}")?;
            child.wait_with_output()
        })
        .unwrap();
    assert!(!owned.status.success());
    assert!(
        String::from_utf8_lossy(&owned.stderr).contains("verified hook forward failed"),
        "{}",
        String::from_utf8_lossy(&owned.stderr)
    );
    let request = received.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(request.starts_with("GET /bootstrap/tunnel "));
    assert!(!request.contains(r#"{"session_id":"owned"}"#));
    assert!(!request.to_lowercase().contains("x-nemo-relay-client-token"));
    assert!(!request.contains("nrp_foreign-test-credential"));
}

#[test]
fn cli_hook_forward_bypasses_ambient_proxies_for_loopback_delivery() {
    let temp = tempfile::tempdir().unwrap();
    let (server_url, received) =
        spawn_verified_hook_server(temp.path(), 200, r#"{"continue":true}"#);
    let mut child = Command::new(gateway_bin())
        .args(["hook-forward", "codex", "--fail-closed"])
        .env("NEMO_RELAY_GATEWAY_URL", &server_url)
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env("HTTP_PROXY", "http://127.0.0.1:1")
        .env("HTTPS_PROXY", "http://127.0.0.1:1")
        .env("ALL_PROXY", "http://127.0.0.1:1")
        .env_remove("NO_PROXY")
        .env_remove("no_proxy")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"{}").unwrap();
    let output = child.wait_with_output().unwrap();

    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(received.recv_timeout(Duration::from_secs(2)).is_ok());
}

#[test]
fn cli_hook_forward_reports_http_failure_when_fail_closed() {
    let temp = tempfile::tempdir().unwrap();
    let (server_url, received) = spawn_verified_hook_server(temp.path(), 503, "unavailable");
    let mut child = Command::new(gateway_bin())
        .args(["hook-forward", "codex", "--fail-closed"])
        .env("NEMO_RELAY_GATEWAY_URL", &server_url)
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"{}").unwrap();
    let output = child.wait_with_output().unwrap();
    let request = received.recv_timeout(Duration::from_secs(2)).unwrap();

    assert_eq!(output.status.code(), Some(2));
    assert!(request.contains("POST /hooks/codex HTTP/1.1"));
    assert!(String::from_utf8_lossy(&output.stderr).contains("HTTP 503"));
}

#[test]
fn cli_hook_forward_exits_two_for_guardrail_rejection() {
    let temp = tempfile::tempdir().unwrap();
    let (server_url, received) = spawn_verified_hook_server(
        temp.path(),
        403,
        r#"{"error":{"message":"guardrail rejected: blocked by policy","type":"nemo_relay_guardrail_rejected","reason":"blocked by policy"}}"#,
    );
    let mut child = Command::new(gateway_bin())
        .args(["hook-forward", "codex"])
        .env("NEMO_RELAY_GATEWAY_URL", &server_url)
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child.stdin.take().unwrap().write_all(b"{}").unwrap();
    let output = child.wait_with_output().unwrap();
    let request = received.recv_timeout(Duration::from_secs(2)).unwrap();

    assert_eq!(output.status.code(), Some(2));
    assert!(request.contains("POST /hooks/codex HTTP/1.1"));
    assert!(String::from_utf8_lossy(&output.stderr).contains("blocked by policy"));
}

#[test]
fn cli_hook_delivery_transport_failures_respect_policy_in_gateway_and_daemon_modes() {
    let temp = tempfile::tempdir().unwrap();
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x71_u8; 32]);
    for daemon in [false, true] {
        for agent in ["codex", "claude"] {
            for fail_closed in [false, true] {
                let mut command = Command::new(gateway_bin());
                if daemon {
                    command.args([
                        "daemon",
                        "hook",
                        agent,
                        "--daemon-address",
                        "http://127.0.0.1:1",
                    ]);
                } else {
                    command.args(["hook-forward", agent]);
                }
                let mut child = command
                    .arg(if fail_closed {
                        "--fail-closed"
                    } else {
                        "--fail-open"
                    })
                    .env("XDG_CONFIG_HOME", temp.path())
                    .env("NEMO_RELAY_CLIENT_TOKEN", &token)
                    .env("NEMO_RELAY_GATEWAY_URL", "http://127.0.0.1:1")
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped())
                    .spawn()
                    .unwrap();
                child.stdin.take().unwrap().write_all(b"{}").unwrap();
                let output = child.wait_with_output().unwrap();
                assert_eq!(
                    output.status.code(),
                    Some(if fail_closed { 2 } else { 0 }),
                    "daemon={daemon} agent={agent}: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                assert!(output.stdout.is_empty());
                assert!(String::from_utf8_lossy(&output.stderr).contains("hook"));
            }
        }
    }
}

#[test]
fn cli_hook_forward_bounds_responses_under_both_failure_policies() {
    let temp = tempfile::tempdir().unwrap();
    const MAX_HOOK_RESPONSE_BYTES: usize = 1024 * 1024;
    for fail_closed in [false, true] {
        let (server_url, received) =
            spawn_verified_hook_server(temp.path(), 200, "x".repeat(MAX_HOOK_RESPONSE_BYTES + 1));
        let mut command = Command::new(gateway_bin());
        command
            .args(["hook-forward", "codex"])
            .env("NEMO_RELAY_GATEWAY_URL", &server_url)
            .env("HOME", temp.path())
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if fail_closed {
            command.arg("--fail-closed");
        } else {
            command.arg("--fail-open");
        }
        let mut child = command.spawn().unwrap();
        child.stdin.take().unwrap().write_all(b"{}").unwrap();
        let output = child.wait_with_output().unwrap();

        assert_eq!(output.status.code(), Some(if fail_closed { 2 } else { 0 }));
        assert!(output.stdout.is_empty());
        assert!(
            String::from_utf8_lossy(&output.stderr)
                .contains("HTTP response exceeds the 1048576-byte Relay limit")
        );
        assert!(received.recv_timeout(Duration::from_secs(2)).is_ok());
    }
}

fn spawn_verified_hook_server(
    temp: &Path,
    status: u16,
    body: impl Into<String>,
) -> (String, mpsc::Receiver<String>) {
    let body = body.into();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let state = temp.join("xdg/nemo-relay/bootstrap");
    let tls = write_test_tls_identity(&state);
    let key = [0x5a_u8; 32];
    std::fs::write(state.join("fingerprint-hmac.key"), key).unwrap();
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let request = read_http_request(&mut socket);
        assert!(request.starts_with("GET /bootstrap/tunnel "));
        assert!(bootstrap_request_header(&request, "x-nemo-relay-client-token").is_none());
        let fingerprint =
            bootstrap_request_header(&request, "x-nemo-relay-bootstrap-fingerprint").unwrap();
        let nonce = bootstrap_request_header(&request, "x-nemo-relay-bootstrap-nonce").unwrap();
        let proof = fake_bootstrap_proof(
            &key,
            &format!("nemo-relay/listener/v2\0{fingerprint}\0{address}\0test-instance"),
            nonce,
        );
        write!(socket, "HTTP/1.1 101 Switching Protocols\r\nUpgrade: nemo-relay-tls\r\nX-NeMo-Relay-Instance-Id: test-instance\r\nX-NeMo-Relay-Bootstrap-Proof: {proof}\r\nContent-Length: 0\r\n\r\n").unwrap();
        let connection = rustls::ServerConnection::new(tls).unwrap();
        let mut stream = rustls::StreamOwned::new(connection, socket);
        let _health = read_http_request(&mut stream);
        let health_body = serde_json::json!({"status":"ok", "service":"nemo-relay", "bootstrap_protocol":BOOTSTRAP_PROTOCOL_VERSION, "instance_id":"test-instance"}).to_string();
        write!(stream, "HTTP/1.1 200 OK\r\nX-NeMo-Relay-Bootstrap-Proof: {proof}\r\nContent-Length: {}\r\n\r\n{health_body}", health_body.len()).unwrap();
        let request = read_http_request(&mut stream);
        sender.send(request).unwrap();
        let _ = write!(
            stream,
            "HTTP/1.1 {status} Response\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
            body.len()
        );
    });
    (format!("http://{address}"), receiver)
}

fn spawn_single_request_server(
    status: u16,
    body: impl Into<String>,
) -> (String, mpsc::Receiver<String>) {
    let body = body.into();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        let request = read_http_request(&mut stream);
        sender.send(request).unwrap();
        let response = format!(
            "HTTP/1.1 {status} OK\r\ncontent-type: application/json\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
            body.len()
        );
        stream.write_all(response.as_bytes()).unwrap();
    });
    (format!("http://{address}"), receiver)
}

fn read_http_request(stream: &mut impl Read) -> String {
    let mut buffer = Vec::new();
    let mut scratch = [0; 1024];
    loop {
        let read = stream.read(&mut scratch).unwrap();
        assert_ne!(read, 0);
        buffer.extend_from_slice(&scratch[..read]);
        if let Some(header_end) = find_header_end(&buffer) {
            let headers = String::from_utf8_lossy(&buffer[..header_end]);
            let content_length = headers
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            let expected = header_end + 4 + content_length;
            while buffer.len() < expected {
                let read = stream.read(&mut scratch).unwrap();
                assert_ne!(read, 0);
                buffer.extend_from_slice(&scratch[..read]);
            }
            return String::from_utf8(buffer).unwrap();
        }
    }
}

#[test]
fn read_http_request_consumes_title_case_content_length_body_after_headers() {
    struct ChunkedReader(std::collections::VecDeque<Vec<u8>>);

    impl Read for ChunkedReader {
        fn read(&mut self, buffer: &mut [u8]) -> std::io::Result<usize> {
            let Some(chunk) = self.0.pop_front() else {
                return Ok(0);
            };
            buffer[..chunk.len()].copy_from_slice(&chunk);
            Ok(chunk.len())
        }
    }

    let request = read_http_request(&mut ChunkedReader(
        [
            b"POST /hooks/codex HTTP/1.1\r\nContent-Length: 2\r\n\r\n".to_vec(),
            b"{}".to_vec(),
        ]
        .into(),
    ));

    assert!(request.ends_with("\r\n\r\n{}"));
}

fn find_header_end(buffer: &[u8]) -> Option<usize> {
    buffer.windows(4).position(|window| window == b"\r\n\r\n")
}

fn pricing_catalog_json(model_id: &str) -> String {
    format!(
        r#"{{
  "version": 1,
  "entries": [{{
    "provider": "test",
    "model_id": "{model_id}",
    "rates": {{
      "input_per_million": 1.0,
      "output_per_million": 2.0,
      "cache_read_per_million": 0.1
    }},
    "prompt_cache": {{ "read_accounting": "included_in_prompt_tokens" }},
    "pricing_as_of": "2026-06-05",
    "pricing_source": "test"
  }}]
}}"#
    )
}

/// Install the NeMo Relay pi extension into an isolated pi home, the way a user would.
fn install_pi_extension(temp: &std::path::Path) -> std::path::PathBuf {
    let pi_home = temp.join("pi-home");
    std::fs::create_dir_all(&pi_home).unwrap();
    let output = Command::new(gateway_bin())
        .current_dir(temp)
        .env("PI_CODING_AGENT_DIR", &pi_home)
        .env("HOME", temp)
        .env("XDG_CONFIG_HOME", temp.join("xdg"))
        .args(["install", "pi", "--skip-doctor"])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "install pi failed:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
    pi_home
}

/// A managed pi install must not take `doctor` down -- for pi or for anything else.
///
/// This is a regression test with a real bug behind it. Teaching `installed_integrations`
/// about pi so `uninstall all` could see a managed install also handed pi to the
/// marketplace readiness collector, whose `PluginLayout::new` is `unreachable!()` for pi.
/// One `nemo-relay install pi` then aborted `doctor` for *every* agent, and the installer's
/// own output tells the user to run it. 1365 unit tests passed with that live, because none
/// of them ran the binary with a managed install on disk.
#[test]
fn cli_doctor_survives_a_managed_pi_install() {
    let temp = tempfile::tempdir().unwrap();
    let pi_home = install_pi_extension(temp.path());

    for arguments in [
        vec!["doctor", "pi", "--offline"],
        vec!["doctor", "--offline"],
        vec!["doctor", "claude", "--json", "--offline"],
    ] {
        let output = Command::new(gateway_bin())
            .current_dir(temp.path())
            .env("PI_CODING_AGENT_DIR", &pi_home)
            .env("HOME", temp.path())
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .args(&arguments)
            .output()
            .unwrap();
        let stderr = String::from_utf8_lossy(&output.stderr);
        assert!(
            !stderr.contains("panicked"),
            "`{}` panicked with a managed pi install:\n{stderr}",
            arguments.join(" ")
        );
        assert_ne!(
            output.status.code(),
            Some(101),
            "`{}` aborted with a managed pi install",
            arguments.join(" ")
        );
    }
}

/// `--plugin pi` asks about marketplace state pi does not have, and used to abort over it.
///
/// Reachable with nothing installed at all: adding `pi` to the `<HOST>` value enum for
/// `install` also made it a valid `--plugin` argument, and every path behind that flag is
/// `unreachable!()` for pi. It has to refuse in words instead.
#[test]
fn cli_plugin_doctor_refuses_pi_instead_of_aborting() {
    let temp = tempfile::tempdir().unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(temp.path())
        .env("PI_CODING_AGENT_DIR", temp.path().join("pi-home"))
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .args(["doctor", "--plugin", "pi", "--offline"])
        .output()
        .unwrap();

    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(!stderr.contains("panicked"), "{stderr}");
    assert_ne!(output.status.code(), Some(101));
    assert!(
        stderr.contains("no marketplace plugin to diagnose"),
        "expected a refusal naming the right command, got:\n{stderr}"
    );
    assert!(stderr.contains("nemo-relay doctor pi"), "{stderr}");
}

/// Installing must not manufacture the duplicate the launcher refuses to start over.
///
/// A project-scoped copy is excluded from the launcher's duplicate check on purpose --
/// refusing there would block every launch in an untrusted project. Installing is the
/// opposite case: it is the act that creates the second copy, and a trusted project then
/// loads both, doubling every hook and every policy gate.
#[test]
fn cli_install_pi_refuses_to_add_a_copy_beside_a_project_scoped_one() {
    let temp = tempfile::tempdir().unwrap();
    let pi_home = temp.path().join("pi-home");
    let project = temp.path().join("project");
    let project_copy = project.join(".pi").join("extensions").join("relay");
    std::fs::create_dir_all(&project_copy).unwrap();
    std::fs::create_dir_all(&pi_home).unwrap();
    std::fs::write(
        project_copy.join("package.json"),
        r#"{"name": "nemo-relay-pi", "pi": {"extensions": ["./index.ts"]}}"#,
    )
    .unwrap();
    std::fs::write(project_copy.join("index.ts"), "export default 1").unwrap();

    let output = Command::new(gateway_bin())
        .current_dir(&project)
        .env("PI_CODING_AGENT_DIR", &pi_home)
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .args(["install", "pi", "--skip-doctor"])
        .output()
        .unwrap();

    assert!(!output.status.success(), "the install should have refused");
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(stderr.contains("project-scoped copy"), "{stderr}");
    assert!(
        !pi_home.join("extensions").join("nemo-relay").exists(),
        "nothing should have been written at user scope"
    );
}

/// Exercise MCP startup within the native Windows executable's 1 MiB stack budget.
fn daemon_mcp_test_command() -> Command {
    #[cfg(unix)]
    {
        let mut command = Command::new("/bin/sh");
        command.args([
            "-c",
            "ulimit -s 1024 || exit; exec \"$@\"",
            "relay-mcp-stack-test",
        ]);
        command.arg(gateway_bin());
        command
    }
    #[cfg(not(unix))]
    Command::new(gateway_bin())
}

/// Exercises the deployed daemon topology through the real CLI processes. The MCP must complete
/// authenticated registration and expose the no-tools protocol while its worker starts. Once
/// strict routing confirms worker publication, a Pi hook traverses the
/// daemon and worker using the same immutable managed command contract.
#[test]
fn cli_daemon_mcp_launches_worker_and_forwards_pi_hook() {
    let temp = tempfile::tempdir().unwrap();
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = probe.local_addr().unwrap();
    drop(probe);
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x6c_u8; 32]);
    let config_home = temp.path().join("xdg");

    let daemon = ChildGuard::new(
        Command::new(gateway_bin())
            .current_dir(temp.path())
            .env("HOME", temp.path())
            .env("XDG_CONFIG_HOME", &config_home)
            .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
            .env_remove("NEMO_RELAY_CLIENT_TOKEN")
            .args([
                "daemon",
                "--require-worker",
                "--port",
                &address.port().to_string(),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    wait_for_port_open(address);

    let daemon_origin = format!("http://{address}");
    let mcp_stderr_path = temp.path().join("daemon-mcp.stderr");
    let mut mcp = ChildGuard::new(
        daemon_mcp_test_command()
            .current_dir(temp.path())
            .env("HOME", temp.path())
            .env("XDG_CONFIG_HOME", &config_home)
            .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
            .env("NEMO_RELAY_CLIENT_TOKEN", &token)
            .args(["daemon", "mcp", "--daemon-address", &daemon_origin])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::from(
                std::fs::File::create(&mcp_stderr_path).unwrap(),
            ))
            .spawn()
            .unwrap(),
    );
    mcp.child_mut().stdin
        .as_mut()
        .unwrap()
        .write_all(
            b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-06-18\"}}\n",
        )
        .unwrap();
    let stdout = mcp.child_mut().stdout.take().unwrap();
    let (response_sender, response_receiver) = mpsc::channel();
    thread::spawn(move || {
        let mut response = String::new();
        let result = BufReader::new(stdout)
            .read_line(&mut response)
            .map(|_| response);
        let _ = response_sender.send(result);
    });
    let response = match response_receiver.recv_timeout(Duration::from_secs(20)) {
        Ok(Ok(response)) => response,
        Ok(Err(error)) => panic!("failed reading daemon MCP initialization response: {error}"),
        Err(_) => {
            let output = mcp.finish();
            panic!(
                "daemon MCP did not initialize after authenticated registration:\n{}",
                std::fs::read_to_string(&mcp_stderr_path)
                    .unwrap_or_else(|_| { String::from_utf8_lossy(&output.stderr).into_owned() })
            );
        }
    };
    let response: serde_json::Value = serde_json::from_str(&response).unwrap_or_else(|error| {
        panic!(
            "invalid daemon MCP initialization response {response:?}: {error}\n{}",
            std::fs::read_to_string(&mcp_stderr_path).unwrap_or_default()
        )
    });
    assert_eq!(response["result"]["serverInfo"]["name"], "nemo-relay");

    let startup_deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let mut probe = TcpStream::connect_timeout(&address, Duration::from_secs(1)).unwrap();
        probe
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        probe.write_all(format!(
            "POST /hooks/pi HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\nx-nemo-relay-client-token: {token}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
        ).as_bytes()).unwrap();
        let mut response = String::new();
        probe.read_to_string(&mut response).unwrap();
        if response.starts_with("HTTP/1.1 200") {
            break;
        }
        assert!(response.starts_with("HTTP/1.1 503"), "{response}");
        assert!(
            Instant::now() < startup_deadline,
            "worker was not published"
        );
        thread::sleep(Duration::from_millis(50));
    }

    let (provider_origin, provider_request) = spawn_single_request_server(
        200,
        r#"{"id":"pi-managed","choices":[{"message":{"role":"assistant","content":"ok"}}]}"#,
    );
    let llm_body = r#"{"model":"test-model","stream":true,"messages":[]}"#;
    let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(2)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream
        .write_all(
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\nAuthorization: Bearer provider-token\r\nx-nemo-relay-client-token: {token}\r\nx-nemo-relay-upstream-base-url: {provider_origin}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{llm_body}",
                llm_body.len()
            )
            .as_bytes(),
        )
        .unwrap();
    let mut llm_response = String::new();
    stream.read_to_string(&mut llm_response).unwrap();
    assert!(
        llm_response.starts_with("HTTP/1.1 200"),
        "Pi-selected LLM request did not traverse the daemon worker: {llm_response}"
    );
    let provider_request = provider_request
        .recv_timeout(Duration::from_secs(5))
        .expect("provider received Pi-selected request");
    assert!(provider_request.starts_with("POST /v1/chat/completions "));
    assert!(
        !provider_request
            .to_ascii_lowercase()
            .contains("x-nemo-relay-client-token")
    );
    assert!(
        !provider_request
            .to_ascii_lowercase()
            .contains("x-nemo-relay-upstream-base-url")
    );

    let body = "{}";
    for (agent, path) in [
        ("codex", "/hooks/codex"),
        ("claude", "/hooks/claude-code"),
        ("pi", "/hooks/pi"),
    ] {
        let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(2)).unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        stream
            .write_all(
                format!(
                    "POST {path} HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\nx-nemo-relay-client-token: {token}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                    body.len()
                )
                .as_bytes(),
            )
            .unwrap();
        let mut hook_response = String::new();
        stream.read_to_string(&mut hook_response).unwrap();
        assert!(
            hook_response.starts_with("HTTP/1.1 200"),
            "{agent} hook did not traverse the daemon worker: {hook_response}"
        );
    }

    drop(daemon);
    wait_for_port_closed(address);
    let daemon = ChildGuard::new(
        Command::new(gateway_bin())
            .current_dir(temp.path())
            .env("HOME", temp.path())
            .env("XDG_CONFIG_HOME", &config_home)
            .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
            .env_remove("NEMO_RELAY_CLIENT_TOKEN")
            .args([
                "daemon",
                "--require-worker",
                "--port",
                &address.port().to_string(),
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    wait_for_port_open(address);
    let recovery_deadline = Instant::now() + Duration::from_secs(20);
    loop {
        let recovered = TcpStream::connect_timeout(&address, Duration::from_secs(1))
            .and_then(|mut stream| {
                stream.set_read_timeout(Some(Duration::from_secs(2)))?;
                stream.write_all(
                    format!(
                        "POST /hooks/pi HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\nx-nemo-relay-client-token: {token}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}"
                    )
                    .as_bytes(),
                )?;
                let mut response = String::new();
                stream.read_to_string(&mut response)?;
                Ok(response.starts_with("HTTP/1.1 200"))
            })
            .unwrap_or(false);
        if recovered {
            break;
        }
        assert!(
            Instant::now() < recovery_deadline,
            "MCP and worker did not reattach after daemon restart"
        );
        thread::sleep(Duration::from_millis(100));
    }

    drop(mcp.child_mut().stdin.take());
    let output = wait_child_with_output_timeout(mcp.release(), Duration::from_secs(30));
    assert!(
        output.status.success(),
        "daemon MCP shutdown failed:\n{}",
        std::fs::read_to_string(&mcp_stderr_path)
            .unwrap_or_else(|_| { String::from_utf8_lossy(&output.stderr).into_owned() })
    );
    drop(daemon);
}

#[test]
fn cli_pass_through_daemon_serves_managed_hooks_and_pi_provider_routing() {
    let temp = tempfile::tempdir().unwrap();
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = probe.local_addr().unwrap();
    drop(probe);
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x3d_u8; 32]);
    let daemon_origin = format!("http://{address}");
    let daemon = ChildGuard::new(
        Command::new(gateway_bin())
            .current_dir(temp.path())
            .env("HOME", temp.path())
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
            .env_remove("NEMO_RELAY_CLIENT_TOKEN")
            .args([
                "daemon",
                "--port",
                &address.port().to_string(),
                "--pass-through",
            ])
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .unwrap(),
    );
    wait_for_port_open(address);

    let mcp_stderr_path = temp.path().join("daemon-mcp.stderr");
    let mut mcp = ChildGuard::new(
        daemon_mcp_test_command()
            .current_dir(temp.path())
            .env("HOME", temp.path())
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .env("NEMO_RELAY_CLIENT_TOKEN", &token)
            .args(["daemon", "mcp", "--daemon-address", &daemon_origin])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::from(
                std::fs::File::create(&mcp_stderr_path).unwrap(),
            ))
            .spawn()
            .unwrap(),
    );
    mcp.child_mut().stdin.as_mut().unwrap().write_all(
        b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-06-18\"}}\n",
    ).unwrap();
    let stdout = mcp.child_mut().stdout.take().unwrap();
    let (sender, receiver) = mpsc::channel();
    thread::spawn(move || {
        let mut response = String::new();
        let result = BufReader::new(stdout)
            .read_line(&mut response)
            .map(|_| response);
        let _ = sender.send(result);
    });
    let response = receiver
        .recv_timeout(Duration::from_secs(20))
        .unwrap()
        .unwrap();
    let response: serde_json::Value = serde_json::from_str(&response).unwrap_or_else(|error| {
        panic!(
            "invalid daemon MCP initialization response {response:?}: {error}\n{}",
            std::fs::read_to_string(&mcp_stderr_path).unwrap_or_default()
        )
    });
    assert_eq!(response["result"]["serverInfo"]["name"], "nemo-relay");

    for (agent, expected) in [
        ("codex", "{}"),
        ("claude", r#"{"continue":true}"#),
        ("pi", "{}"),
    ] {
        let mut hook = Command::new(gateway_bin())
            .current_dir(temp.path())
            .env("HOME", temp.path())
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .env("NEMO_RELAY_CLIENT_TOKEN", &token)
            .args([
                "daemon",
                "hook",
                agent,
                "--daemon-address",
                &daemon_origin,
                "--fail-closed",
            ])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();
        hook.stdin.as_mut().unwrap().write_all(b"{}").unwrap();
        drop(hook.stdin.take());
        let output = wait_child_with_output(hook);
        assert!(
            output.status.success(),
            "managed {agent} hook failed: {}",
            String::from_utf8_lossy(&output.stderr)
        );
        assert_eq!(String::from_utf8(output.stdout).unwrap().trim(), expected);
    }

    let unattached_worker = Command::new(gateway_bin())
        .current_dir(temp.path())
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .args(["daemon", "worker", "--daemon-address", &daemon_origin])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    let unattached_worker = wait_child_with_output(unattached_worker);
    assert!(!unattached_worker.status.success());
    assert!(
        String::from_utf8_lossy(&unattached_worker.stderr)
            .contains("requires a protected activation grant")
    );

    let (provider_origin, provider_request) =
        spawn_single_request_server(200, r#"{"id":"pass-through"}"#);
    let body = r#"{"model":"test-model","stream":true,"messages":[]}"#;
    let mut stream = TcpStream::connect_timeout(&address, Duration::from_secs(2)).unwrap();
    stream
        .set_read_timeout(Some(Duration::from_secs(5)))
        .unwrap();
    stream
        .write_all(
            format!(
                "POST /v1/chat/completions HTTP/1.1\r\nHost: {address}\r\nContent-Type: application/json\r\nAuthorization: Bearer provider-token\r\nx-nemo-relay-client-token: {token}\r\nx-nemo-relay-upstream-base-url: {provider_origin}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
                body.len()
            )
            .as_bytes(),
        )
        .unwrap();
    let mut response = String::new();
    stream.read_to_string(&mut response).unwrap();
    assert!(response.starts_with("HTTP/1.1 200"), "{response}");
    let provider_request = provider_request
        .recv_timeout(Duration::from_secs(5))
        .expect("pass-through provider request");
    assert!(provider_request.starts_with("POST /v1/chat/completions "));
    assert!(
        !provider_request
            .to_ascii_lowercase()
            .contains("x-nemo-relay-client-token")
    );
    drop(daemon);
}

#[test]
fn cli_daemon_mcp_initializes_while_activation_fails_and_honors_strict_routing() {
    for strict in [false, true] {
        let temp = tempfile::tempdir().unwrap();
        let port_probe = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = port_probe.local_addr().unwrap();
        drop(port_probe);
        // Occupying the worker's port prevents publication without blocking authenticated MCP.
        let occupied = TcpListener::bind("127.0.0.1:0").unwrap();
        let config_home = temp.path().join("xdg");
        let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x71_u8; 32]);
        let mut command = Command::new(gateway_bin());
        command
            .current_dir(temp.path())
            .env("XDG_CONFIG_HOME", &config_home)
            .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
            .args(["daemon", "--port", &address.port().to_string()])
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        if strict {
            command.arg("--require-worker");
        }
        let _daemon = ChildGuard::new(command.spawn().unwrap());
        wait_for_port_open(address);
        let mut mcp = ChildGuard::new(
            daemon_mcp_test_command()
                .current_dir(temp.path())
                .env("XDG_CONFIG_HOME", &config_home)
                .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
                .env("NEMO_RELAY_CLIENT_TOKEN", &token)
                .env(
                    "NEMO_RELAY_WORKER_PORT",
                    occupied.local_addr().unwrap().port().to_string(),
                )
                .args([
                    "daemon",
                    "mcp",
                    "--daemon-address",
                    &format!("http://{address}"),
                ])
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::null())
                .spawn()
                .unwrap(),
        );
        mcp.child_mut().stdin.as_mut().unwrap().write_all(
            b"{\"jsonrpc\":\"2.0\",\"id\":1,\"method\":\"initialize\",\"params\":{\"protocolVersion\":\"2025-06-18\"}}\n").unwrap();
        let stdout = mcp.child_mut().stdout.take().unwrap();
        let (sent, received) = mpsc::channel();
        thread::spawn(move || {
            let mut response = String::new();
            let result = BufReader::new(stdout)
                .read_line(&mut response)
                .map(|_| response);
            let _ = sent.send(result);
        });
        let response = received
            .recv_timeout(Duration::from_secs(5))
            .expect("MCP initialization waited for worker readiness")
            .unwrap();
        let response: serde_json::Value = serde_json::from_str(&response).unwrap();
        assert_eq!(response["result"]["serverInfo"]["name"], "nemo-relay");
        assert!(mcp.child_mut().try_wait().unwrap().is_none());
        let mut request = TcpStream::connect(address).unwrap();
        request
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        write!(request, "POST /hooks/pi HTTP/1.1\r\nHost: {address}\r\nx-nemo-relay-client-token: {token}\r\nContent-Length: 2\r\nConnection: close\r\n\r\n{{}}").unwrap();
        let mut response = String::new();
        request.read_to_string(&mut response).unwrap();
        assert!(
            response.starts_with(if strict {
                "HTTP/1.1 503"
            } else {
                "HTTP/1.1 200"
            }),
            "{response}"
        );
        for agent in ["codex", "claude", "pi"] {
            for policy in [None, Some("--fail-open"), Some("--fail-closed")] {
                let mut command = Command::new(gateway_bin());
                command
                    .env("XDG_CONFIG_HOME", &config_home)
                    .env("NEMO_RELAY_CLIENT_TOKEN", &token)
                    .env_remove("NEMO_RELAY_FAIL_CLOSED")
                    .args([
                        "daemon",
                        "hook",
                        agent,
                        "--daemon-address",
                        &format!("http://{address}"),
                    ])
                    .stdin(Stdio::piped())
                    .stdout(Stdio::piped())
                    .stderr(Stdio::piped());
                if let Some(policy) = policy {
                    command.arg(policy);
                }
                let mut hook = command.spawn().unwrap();
                hook.stdin
                    .take()
                    .unwrap()
                    .write_all(br#"{"hook_event_name":"PreToolUse"}"#)
                    .unwrap();
                let output = wait_child_with_output(hook);
                let blocks = strict && policy != Some("--fail-open");
                assert_eq!(
                    output.status.code(),
                    Some(if blocks { 2 } else { 0 }),
                    "strict={strict} agent={agent} policy={policy:?}: {}",
                    String::from_utf8_lossy(&output.stderr)
                );
                if strict {
                    assert!(output.stdout.is_empty());
                    assert!(String::from_utf8_lossy(&output.stderr).contains("HTTP 503"));
                }
            }
        }
        drop(mcp.child_mut().stdin.take());
        assert!(
            wait_child_with_output_timeout(mcp.release(), Duration::from_secs(10))
                .status
                .success()
        );
    }
}

#[cfg(unix)]
#[test]
fn daemon_token_ensure_creates_once_and_never_prints_the_token() {
    // SAFETY: geteuid has no preconditions. The command intentionally refuses root.
    if unsafe { libc::geteuid() } == 0 {
        return;
    }
    let temp = tempfile::tempdir().unwrap();
    let xdg = temp.path().join("xdg");
    let token_path = xdg.join("nemo-relay").join(".client-token");
    let ensure = |json: bool| {
        let mut command = Command::new(gateway_bin());
        command
            .env("XDG_CONFIG_HOME", &xdg)
            .env("HOME", temp.path())
            .env_remove("NEMO_RELAY_CLIENT_TOKEN")
            .args(["daemon", "token", "ensure"]);
        if json {
            command.arg("--json");
        }
        command.output().unwrap()
    };

    let created = ensure(true);
    assert!(
        created.status.success(),
        "{}",
        String::from_utf8_lossy(&created.stderr)
    );
    let token = std::fs::read_to_string(&token_path).unwrap();
    let token = token.trim_end();
    assert_eq!(token.len(), 43);
    let json: serde_json::Value = serde_json::from_slice(&created.stdout).unwrap();
    assert_eq!(json["status"], "created");
    assert_eq!(json["path"], token_path.display().to_string());

    let existing = ensure(false);
    assert!(existing.status.success());
    assert!(String::from_utf8_lossy(&existing.stdout).contains("already exists"));
    let again = ensure(true);
    let json: serde_json::Value = serde_json::from_slice(&again.stdout).unwrap();
    assert_eq!(json["status"], "existing");
    for output in [&created, &existing, &again] {
        assert!(!String::from_utf8_lossy(&output.stdout).contains(token));
        assert!(!String::from_utf8_lossy(&output.stderr).contains(token));
    }
    assert_eq!(
        std::fs::read_to_string(&token_path).unwrap().trim_end(),
        token
    );

    std::fs::write(&token_path, "corrupt").unwrap();
    let refused = ensure(true);
    assert!(!refused.status.success());
    let stderr = String::from_utf8_lossy(&refused.stderr);
    assert!(stderr.contains(".client-token"), "{stderr}");
    // Refused for its contents (the rewrite keeps owner-only permissions), not another reason.
    assert!(stderr.contains("does not contain"), "{stderr}");
    assert!(!stderr.contains("corrupt"), "{stderr}");
    assert_eq!(std::fs::read_to_string(&token_path).unwrap(), "corrupt");
}

/// Verifies standalone CLI delivery authenticates pi clients and preserves HTTP verdicts.
#[test]
fn cli_pi_extension_forwarding_authenticates_standalone_hooks_and_preserves_verdicts() {
    let temp = tempfile::tempdir().unwrap();
    let probe = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = probe.local_addr().unwrap();
    drop(probe);
    let mut server = Command::new(gateway_bin());
    server
        .args(["--bind", &address.to_string()])
        .current_dir(temp.path())
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .stdout(Stdio::null())
        .stderr(Stdio::piped());
    let _server = ChildGuard::new(server.spawn().unwrap());
    wait_for_port_open(address);
    assert_eq!(relay_health(address)["status"], "ok");
    let gateway_url = format!("http://{address}");
    let command = |client: &str, url: &str| {
        let mut command = Command::new(gateway_bin());
        command
            .args([
                "hook-forward",
                "pi",
                "--gateway-url",
                url,
                "--pi-extension-client",
                client,
                "--fail-closed",
            ])
            .current_dir(temp.path())
            .env("HOME", temp.path())
            .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        command
    };
    let forward = |client: &str, event: &str| {
        let mut child = command(client, &gateway_url).spawn().unwrap();
        let payload = serde_json::json!({"session_id": "pi-wire-victim", "hook_event_name": event});
        child
            .stdin
            .take()
            .unwrap()
            .write_all(payload.to_string().as_bytes())
            .unwrap();
        let output = wait_child_with_output(child);
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        serde_json::from_slice::<serde_json::Value>(&output.stdout).unwrap()
    };
    let started = forward("victim", "session_start");
    assert_eq!(started["status"], 200);
    assert_eq!(started["body"], "{}");
    assert_eq!(forward("attacker", "session_shutdown")["status"], 401);

    let stream = |client: &str, url: &str, frames: &[u8]| {
        let mut child = command(client, url)
            .arg("--pi-extension-stream")
            .spawn()
            .unwrap();
        child.stdin.take().unwrap().write_all(frames).unwrap();
        wait_child_with_output(child)
    };
    let verdicts = |output: Output| {
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        BufReader::new(output.stdout.as_slice())
            .lines()
            .map(|line| serde_json::from_str::<serde_json::Value>(&line.unwrap()).unwrap())
            .collect::<Vec<_>>()
    };
    let frame = |session, event| {
        format!(
            "{}\n",
            serde_json::json!({"session_id": session, "hook_event_name": event})
        )
    };
    let shutdown = frame("pi-wire-victim", "session_shutdown");
    let frames = format!("{shutdown}{shutdown}");
    let refused = verdicts(stream("attacker", &gateway_url, frames.as_bytes()));
    assert_eq!(refused.len(), 2);
    assert!(refused.iter().all(|reply| reply["status"] == 401));

    let start = frame("pi-wire-next", "session_start");
    let joined = verdicts(stream(
        "victim",
        &gateway_url,
        format!("{shutdown}{start}").as_bytes(),
    ));
    assert_eq!(joined, vec![started.clone(), started]);

    for (frame, diagnostic) in [
        (b"{}".as_slice(), "invalid or oversized Pi hook frame"),
        (b"\xff\n".as_slice(), "Pi hook frame is not UTF-8"),
    ] {
        let invalid = stream("victim", &gateway_url, frame);
        assert!(!invalid.status.success());
        assert!(
            String::from_utf8_lossy(&invalid.stderr).contains(diagnostic),
            "{}",
            String::from_utf8_lossy(&invalid.stderr)
        );
    }

    // A listener that closes the connection before the bootstrap reply produces a transport
    // fault for this frame, with the CLI still exiting cleanly on stdin EOF.
    let foreign = TcpListener::bind("127.0.0.1:0").unwrap();
    let foreign_url = format!("http://{}", foreign.local_addr().unwrap());
    let closer = thread::spawn(move || drop(foreign.accept().unwrap()));
    let faults = verdicts(stream("victim", &foreign_url, start.as_bytes()));
    closer.join().unwrap();
    assert_eq!(faults.len(), 1);
    assert!(faults[0]["transportError"].is_string());
}

#[cfg(feature = "__skip-implicit-config")]
#[test]
fn cli_authentication_logout_reports_scope_selection_and_override_warnings() {
    for (scope_override, expected_scope, warning_expected) in [
        (Some("openid"), "openid", true),
        (
            Some("openid offline_access"),
            "openid offline_access",
            false,
        ),
        (None, "openid offline_access", false),
    ] {
        let directory = tempfile::tempdir().unwrap();
        let configuration_path = directory.path().join("config.toml");
        std::fs::write(
            &configuration_path,
            "[upstream.openai_oidc]\nissuer = 'https://issuer.example'\nclient_id = 'scope-feedback-client'\nscope = 'openid offline_access'\n",
        )
        .unwrap();
        let mut command = Command::new(gateway_bin());
        command
            .current_dir(directory.path())
            .env("HOME", directory.path())
            .env("XDG_CONFIG_HOME", directory.path().join("xdg"))
            .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
            .env(
                "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
                directory.path().join("system"),
            )
            .env_remove("NEMO_RELAY_OPENAI_BASE_URL")
            .env_remove("NEMO_RELAY_ANTHROPIC_BASE_URL")
            .env_remove("NEMO_RELAY_OPENAI_AUTH_HEADER")
            .env_remove("NEMO_RELAY_ANTHROPIC_AUTH_HEADER")
            .env_remove("OPENAI_API_KEY")
            .env_remove("ANTHROPIC_API_KEY")
            .arg("--config")
            .arg(&configuration_path)
            .args(["auth", "logout"]);
        if let Some(scope) = scope_override {
            command.args(["--scope", scope]);
        }
        let output = command.output().unwrap();
        assert!(output.status.success(), "{scope_override:?}: {output:?}");
        let standard_output = String::from_utf8(output.stdout).unwrap();
        let standard_error = String::from_utf8(output.stderr).unwrap();
        assert_eq!(
            standard_output,
            format!(
                "No sign-in is stored for https://issuer.example with client \"scope-feedback-client\" and scope {expected_scope:?}. Use the same --scope value used for login.\n"
            ),
            "{scope_override:?}"
        );
        if warning_expected {
            assert_eq!(
                standard_error,
                concat!(
                    "Warning: --scope \"openid\" differs from configured scope \"openid offline_access\". ",
                    "The gateway, doctor, and auth commands without --scope use the configured scope. ",
                    "Use --scope \"openid\" with auth token and auth logout to select this sign-in.\n"
                )
            );
        } else {
            assert!(
                standard_error.is_empty(),
                "{scope_override:?}: {standard_error}"
            );
        }
    }
}

#[cfg(feature = "__skip-implicit-config")]
#[test]
fn cli_oidc_url_overrides_explain_ignored_sign_in() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("config.toml");
    for (provider, env_name, check_name) in [
        ("openai", "NEMO_RELAY_OPENAI_BASE_URL", "OpenAI auth"),
        (
            "anthropic",
            "NEMO_RELAY_ANTHROPIC_BASE_URL",
            "Anthropic auth",
        ),
    ] {
        for (configured, endpoint, ignored) in [
            (true, "https://configured.example", false),
            (true, "https://replacement.example", true),
            (false, "https://replacement.example", false),
        ] {
            let mut text =
                format!("[upstream]\n{provider}_base_url = 'https://configured.example'\n");
            if configured {
                text.push_str(&format!(
                    "[upstream.{provider}_oidc]\nissuer = 'https://issuer.example'\nclient_id = 'relay'\n"
                ));
            }
            std::fs::write(&config, text).unwrap();
            let command = || {
                let mut command = Command::new(gateway_bin());
                command
                    .current_dir(temp.path())
                    .env("HOME", temp.path())
                    .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
                    .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
                    .env(
                        "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
                        temp.path().join("system"),
                    )
                    .env_remove("NEMO_RELAY_OPENAI_BASE_URL")
                    .env_remove("NEMO_RELAY_ANTHROPIC_BASE_URL")
                    .env_remove("NEMO_RELAY_OPENAI_AUTH_HEADER")
                    .env_remove("NEMO_RELAY_ANTHROPIC_AUTH_HEADER")
                    .env_remove("OPENAI_API_KEY")
                    .env_remove("ANTHROPIC_API_KEY")
                    .env(env_name, endpoint)
                    .args(["--config", config.to_str().unwrap()]);
                command
            };
            for selection in [vec![], vec!["--provider", provider]] {
                let output = command()
                    .args(["auth", "token"])
                    .args(selection)
                    .output()
                    .unwrap();
                assert!(!output.status.success());
                let error = String::from_utf8_lossy(&output.stderr);
                assert_eq!(error.contains(env_name), ignored, "{error}");
                if ignored {
                    assert!(
                        error.contains(&format!("upstream.{provider}_oidc")),
                        "{error}"
                    );
                    assert!(error.contains("unset"), "{error}");
                    assert!(!error.contains("add one"), "{error}");
                }
            }
            let output = command()
                .args(["doctor", "--json", "--offline"])
                .output()
                .unwrap();
            let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
            assert_eq!(
                report["configuration"]["upstream_auth"][provider],
                if configured && !ignored {
                    "configured"
                } else {
                    "unset"
                }
            );
            let check = report["configuration"]["upstream_auth"]["checks"]
                .as_array()
                .unwrap()
                .iter()
                .find(|check| check["name"] == check_name)
                .unwrap();
            let details = check["details"].as_str().unwrap();
            assert_eq!(details.contains(env_name), ignored, "{check}");
            if ignored {
                assert_eq!(check["status"], "warn");
                assert!(details.contains("unset"), "{details}");
            }
        }
    }
}

#[cfg(feature = "__skip-implicit-config")]
#[test]
fn configured_api_key_helpers_warn_about_ignored_environment_without_executing() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("config.toml");
    std::fs::write(
        &config,
        "[upstream.openai_api_key_helper]\ncommand = 'helper-that-does-not-exist'\n\n[upstream.anthropic_api_key_helper]\ncommand = 'helper-that-does-not-exist'\n",
    ).unwrap();
    let output = Command::new(gateway_bin())
        .current_dir(temp.path())
        .env("HOME", temp.path())
        .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
        .env(
            "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
            temp.path().join("system"),
        )
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env_remove("NEMO_RELAY_LOG_CONFIG_PATH")
        .env("NEMO_RELAY_LOG", "warn")
        .env("NEMO_RELAY_LOG_STDERR", "true")
        .env("NEMO_RELAY_LOG_STDERR_FORMAT", "json")
        .env("OPENAI_API_KEY", "private-openai-env-sentinel")
        .env("ANTHROPIC_API_KEY", "private-anthropic-key-sentinel")
        .env("ANTHROPIC_AUTH_TOKEN", "private-anthropic-token-sentinel")
        .env(
            "NEMO_RELAY_OPENAI_AUTH_HEADER",
            "private-openai-header-sentinel\ninvalid",
        )
        .env(
            "NEMO_RELAY_ANTHROPIC_AUTH_HEADER",
            "private-anthropic-header-sentinel\ninvalid",
        )
        .args(["--config", config.to_str().unwrap(), "doctor", "--json"])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    for name in [
        "OPENAI_API_KEY",
        "ANTHROPIC_API_KEY",
        "ANTHROPIC_AUTH_TOKEN",
        "NEMO_RELAY_OPENAI_AUTH_HEADER",
        "NEMO_RELAY_ANTHROPIC_AUTH_HEADER",
    ] {
        assert!(stderr.contains(name), "{stderr}");
    }
    assert!(
        stderr.contains("provider_environment_auth_ignored"),
        "{stderr}"
    );
    assert!(!stderr.contains("private-"), "{stderr}");
    assert!(!String::from_utf8_lossy(&output.stdout).contains("private-"));
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    let checks = report["configuration"]["upstream_auth"]["checks"]
        .as_array()
        .unwrap();
    assert_eq!(checks.len(), 2);
    for check in checks {
        assert_eq!(check["status"], "warn");
        assert!(
            check["details"]
                .as_str()
                .unwrap()
                .contains("API key helper configured")
        );
        assert!(
            check["details"]
                .as_str()
                .unwrap()
                .contains("Doctor does not run the helper")
        );
    }
}
#[cfg(feature = "__skip-implicit-config")]
#[test]
fn overridden_api_key_helpers_do_not_warn_about_environment_authentication() {
    let temp = tempfile::tempdir().unwrap();
    let config = temp.path().join("config.toml");
    std::fs::write(
        &config,
        "[upstream.openai_api_key_helper]\ncommand = 'helper-that-does-not-exist'\n\n[upstream.anthropic_api_key_helper]\ncommand = 'helper-that-does-not-exist'\n",
    ).unwrap();
    let output = Command::new(gateway_bin())
        .current_dir(temp.path())
        .env("HOME", temp.path())
        .env("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", "1")
        .env(
            "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
            temp.path().join("system"),
        )
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env_remove("NEMO_RELAY_LOG_CONFIG_PATH")
        .env("NEMO_RELAY_LOG", "warn")
        .env("NEMO_RELAY_LOG_STDERR", "true")
        .env("NEMO_RELAY_LOG_STDERR_FORMAT", "json")
        .env("OPENAI_API_KEY", "private-openai-env-sentinel")
        .env("ANTHROPIC_API_KEY", "private-anthropic-key-sentinel")
        .env("ANTHROPIC_AUTH_TOKEN", "private-anthropic-token-sentinel")
        .args([
            "--config",
            config.to_str().unwrap(),
            "--openai-base-url",
            "https://replacement-openai.example/v1",
            "--anthropic-base-url",
            "https://replacement-anthropic.example",
            "doctor",
            "--json",
            "--offline",
        ])
        .output()
        .unwrap();
    let stderr = String::from_utf8_lossy(&output.stderr);
    assert!(output.status.success(), "{stderr}");
    assert!(
        !stderr.contains("provider_environment_auth_ignored"),
        "{stderr}"
    );
    let report: serde_json::Value = serde_json::from_slice(&output.stdout).unwrap();
    assert_eq!(report["configuration"]["resolution"]["status"], "pass");
    assert_eq!(
        report["configuration"]["upstream_auth"]["openai"],
        "configured"
    );
    assert_eq!(
        report["configuration"]["upstream_auth"]["anthropic"],
        "configured"
    );
    assert!(!stderr.contains("private-"), "{stderr}");
    assert!(!String::from_utf8_lossy(&output.stdout).contains("private-"));
}

#[test]
fn cli_legacy_hook_default_blocks_permission_delivery_failure() {
    let temp = tempfile::tempdir().unwrap();
    write_test_tls_identity(&temp.path().join("xdg/nemo-relay/bootstrap"));
    let (gateway, requests) = spawn_single_request_server(200, "{}");
    let mut child = Command::new(gateway_bin())
        .args([
            "hook-forward",
            "claude",
            "--forward-only",
            "--gateway-url",
            &gateway,
        ])
        .env("HOME", temp.path())
        .env("XDG_CONFIG_HOME", temp.path().join("xdg"))
        .env_remove("NEMO_RELAY_FAIL_CLOSED")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .unwrap();
    child
        .stdin
        .take()
        .unwrap()
        .write_all(br#"{"hook_event_name":"PreToolUse"}"#)
        .unwrap();
    let output = wait_child_with_output(child);
    assert_eq!(
        output.status.code(),
        Some(2),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    assert!(output.stdout.is_empty());
    let request = requests.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(request.starts_with("GET /bootstrap/tunnel "));
    assert!(!request.to_lowercase().contains("x-nemo-relay-client-token"));
}
