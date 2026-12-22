// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! File-backed worker launch and recovery through the public SDK.

mod support;

use nemo_relay::plugin::{self, PluginConfig};
use nemo_relay::tool::tool_request_intercepts;
use serde_json::json;
use sha2::{Digest, Sha256};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Duration;

#[tokio::test]
async fn sdk_worker_keeps_the_configured_search_path_after_restart() {
    support::require_isolated_plugin_config();
    let executable_name = format!(
        "nemo-relay-worker-plugin-fixture{}",
        std::env::consts::EXE_SUFFIX
    );
    let fixture = std::env::var_os("NEMO_RELAY_TEST_WORKER_PLUGIN")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR"))
                .join("../../target/test-plugin-fixtures/debug")
                .join(&executable_name)
        });
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path();
    let worker = root.join(&executable_name);
    fs::copy(&fixture, &worker).unwrap_or_else(|error| {
        panic!(
            "copy worker fixture {}: {error}. Run `just build-test-plugin-fixtures`.",
            fixture.display()
        )
    });
    let digest: String = Sha256::digest(fs::read(&worker).unwrap())
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    let digest = format!("sha256:{digest}");
    fs::write(
        root.join("relay-plugin.toml"),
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
artifact = {executable_name:?}
[integrity]
sha256 = {digest:?}
[load]
runtime = "rust"
entrypoint = {executable_name:?}
"#
        ),
    )
    .unwrap();

    let tools = root.join("operator tools");
    let fallback = root.join("fallback tools");
    let expected_path = std::env::join_paths([&tools, &fallback]).unwrap();
    let plugins_toml = root.join("plugins.toml");
    fs::write(
        &plugins_toml,
        format!(
            r#"version = 1
[plugins.policy.overrides.fixture_worker]
startup = "required"
attestation = "integrity_only"
artifact_sha256 = {digest:?}
worker_path = [{tools:?}, {fallback:?}]
[[plugins.dynamic]]
manifest = "relay-plugin.toml"
[plugins.dynamic.config]
expected_worker_path = {expected_path:?}
exit_in_tool_request = true
register_gate_directory = {directory:?}
"#,
            tools = tools.to_str().unwrap(),
            fallback = fallback.to_str().unwrap(),
            expected_path = expected_path.to_str().unwrap(),
            directory = root.to_str().unwrap(),
        ),
    )
    .unwrap();
    fs::write(root.join("release"), "").unwrap();

    let mut activation = plugin::initialize(PluginConfig::default(), Some(plugins_toml))
        .await
        .expect("start the worker with the path from plugins.toml");
    let health = activation.required_worker_health(|id| id == "fixture_worker");
    let entered = root.join("entered.json");
    assert!(health.is_ready());
    fs::remove_file(&entered).expect("the first worker registered");

    assert!(
        tool_request_intercepts("terminate-worker", json!({}))
            .await
            .is_err()
    );
    tokio::time::timeout(Duration::from_secs(15), async {
        while !entered.is_file() || !health.is_ready() {
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    })
    .await
    .expect("the replacement worker registered with the same configured PATH");
    activation.close().unwrap();
}
