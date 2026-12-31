// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Actual checked-library and worker-process callbacks behind an embedded listener.

use super::*;
use nemo_relay_plugin_host::PluginConfig;
use nemo_relay_plugin_host::dynamic::initialize;
use serde_json::{Map, Value as Json, json};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};
use tempfile::TempDir;

fn repository() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn fixture_path(variable: &str, relative: &str) -> PathBuf {
    std::env::var_os(variable)
        .map(PathBuf::from)
        .unwrap_or_else(|| repository().join(relative))
}

async fn exchange(service: &Service, scenario: &str) -> Json {
    let executable = fixture_path(
        "NEMO_RELAY_TEST_OPENSHELL_HOOK_CLIENT",
        &format!(
            "target/debug/nemo-relay-openshell-hook-client{}",
            std::env::consts::EXE_SUFFIX
        ),
    );
    assert!(
        executable.is_file(),
        "missing hook client {}; run just build-test-plugin-fixtures",
        executable.display()
    );
    let mut command = tokio::process::Command::new(executable);
    command.args([
        "--endpoint",
        &format!("http://{}", service.address()),
        "--scenario",
        scenario,
    ]);
    command.kill_on_drop(true);
    let output = tokio::time::timeout(Duration::from_secs(15), command.output())
        .await
        .expect("hook exchange timed out")
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

struct LoadedFixture {
    directory: TempDir,
    plugin_kind: &'static str,
}

impl LoadedFixture {
    fn new(
        plugin_kind: &'static str,
        artifact: &Path,
        native: bool,
        configuration: Map<String, Json>,
    ) -> Self {
        assert!(
            artifact.is_file(),
            "missing fixture {}; run just build-test-plugin-fixtures",
            artifact.display()
        );
        let directory = TempDir::new().unwrap();
        let artifact = artifact.canonicalize().unwrap();
        let digest = Sha256::digest(std::fs::read(&artifact).unwrap());
        let digest: String = digest.iter().map(|byte| format!("{byte:02x}")).collect();
        let digest = format!("sha256:{digest}");
        let artifact = serde_json::to_string(artifact.to_str().unwrap()).unwrap();
        let (kind, compatibility, capability, load) = if native {
            (
                "rust_dynamic",
                "native_api = \"v1.1\"",
                "plugin_native",
                format!("library = {artifact}"),
            )
        } else {
            (
                "worker",
                "worker_protocol = \"nvidia.nemo.relay.worker.v1\"",
                "plugin_worker",
                format!("runtime = \"command\"\nentrypoint = {artifact}"),
            )
        };
        std::fs::write(
            directory.path().join("relay-plugin.toml"),
            format!(
                r#"manifest_version = 1
[plugin]
id = "{plugin_kind}"
kind = "{kind}"
[compat]
relay = ">=1.1.0,<2.0"
{compatibility}
[defaults]
enabled = false
[capabilities]
items = ["{capability}"]
[source]
artifact = {artifact}
[integrity]
sha256 = "{digest}"
[load]
{load}
"#
            ),
        )
        .unwrap();
        let configuration = configuration
            .iter()
            .map(|(name, value)| format!("{name} = {value}"))
            .collect::<Vec<_>>()
            .join(", ");
        std::fs::write(
            directory.path().join("plugins.toml"),
            format!(
                r#"[[plugins.dynamic]]
manifest = "relay-plugin.toml"
config = {{ {configuration} }}
[plugins.policy.overrides."{plugin_kind}"]
allowed = true
startup = "required"
attestation = "signature_if_present"
artifact_sha256 = "{digest}"
"#
            ),
        )
        .unwrap();
        Self {
            directory,
            plugin_kind,
        }
    }

    async fn verify_scenarios(&self, service: &Service) {
        for (scenario, action) in [
            ("allow", "allow"),
            ("rewrite", "replace"),
            ("deny", "deny"),
            ("callback-error", "error"),
            ("invalid-decision", "error"),
            ("allow", "allow"),
        ] {
            let outcome = exchange(service, scenario).await;
            assert_eq!(outcome["action"], action, "{}/{scenario}", self.plugin_kind);
            if action == "error" {
                assert_eq!(outcome["grpc_code"], "FailedPrecondition");
            } else {
                assert!(outcome["grpc_code"].is_null());
            }
            if scenario == "rewrite" {
                let replacement: Json =
                    serde_json::from_str(outcome["replacement"].as_str().unwrap()).unwrap();
                assert_eq!(
                    replacement["metadata"]["relay_smoke_marker"],
                    "raw-request-rewritten"
                );
            }
        }
    }

    async fn verify(&self) {
        let selection = Config {
            http_request: Some(RequestCheck::Named("smoke-policy".into())),
            ..Default::default()
        };
        let mut address = "127.0.0.1:0".parse().unwrap();
        for _ in 0..2 {
            let mut activation = initialize(
                PluginConfig::default(),
                Some(self.directory.path().join("plugins.toml")),
            )
            .await
            .unwrap();
            assert!(!activation.report().config.has_errors());
            let service = start(address, selection.clone()).await.unwrap();
            address = service.address();
            self.verify_scenarios(&service).await;
            let (first, second) =
                tokio::join!(exchange(&service, "allow"), exchange(&service, "rewrite"));
            assert_eq!(first["action"], "allow");
            assert_eq!(second["action"], "replace");
            service.shutdown().await.unwrap();
            activation.close().unwrap();
            assert!(nemo_relay_plugin_host::lookup_plugin(self.plugin_kind).is_none());
            assert!(
                start(address, selection.clone()).await.is_err(),
                "closed component remained selectable"
            );
        }
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn loaded_openshell_components_exchange_and_release_callbacks() {
    assert_eq!(
        std::env::var("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG").as_deref(),
        Ok("1"),
        "run with NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG=1 to isolate plugin discovery"
    );
    let native = fixture_path(
        "NEMO_RELAY_TEST_OPENSHELL_NATIVE_PLUGIN",
        &format!(
            "target/debug/examples/{}openshell{}",
            std::env::consts::DLL_PREFIX,
            std::env::consts::DLL_SUFFIX
        ),
    );
    LoadedFixture::new("fixture_openshell", &native, true, Map::new())
        .verify()
        .await;
    let worker = fixture_path(
        "NEMO_RELAY_TEST_WORKER_PLUGIN",
        &format!(
            "target/debug/nemo-relay-worker-plugin-fixture{}",
            std::env::consts::EXE_SUFFIX
        ),
    );
    LoadedFixture::new(
        "fixture_worker",
        &worker,
        false,
        Map::from_iter([("openshell_only".into(), json!(true))]),
    )
    .verify()
    .await;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let python = fixture_path("NEMO_RELAY_TEST_OPENSHELL_PYTHON", ".venv/bin/python");
        assert!(
            python.is_file(),
            "Python worker requires the repository locked .venv or NEMO_RELAY_TEST_OPENSHELL_PYTHON"
        );
        let directory = TempDir::new().unwrap();
        let entrypoint = directory.path().join("worker.py");
        let source = std::fs::read_to_string(
            repository().join("crates/plugin-host/tests/fixtures/openshell_python_worker.py"),
        )
        .unwrap();
        std::fs::write(&entrypoint, format!("#!{}\n{source}", python.display())).unwrap();
        std::fs::set_permissions(&entrypoint, std::fs::Permissions::from_mode(0o700)).unwrap();
        LoadedFixture::new("fixture_openshell_python", &entrypoint, false, Map::new())
            .verify()
            .await;
    }
}
