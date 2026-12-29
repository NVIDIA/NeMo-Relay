// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[tokio::test]
async fn pi_managed_install_diagnostics_distinguish_current_and_stale_versions() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let agent_dir = tempfile::tempdir().unwrap();
    let _environment = crate::test_support::EnvScope::set(&[
        (
            crate::agents::pi::doctor::PI_AGENT_DIR_ENV,
            Some(agent_dir.path().as_os_str()),
        ),
        (crate::agents::pi::launch::PI_EXTENSION_PATH_ENV, None),
    ]);
    let _ = crate::agents::pi::install::install(crate::installation::InstallRequest {
        install_dir: None,
        force: false,
        dry_run: false,
        skip_doctor: true,
    })
    .unwrap();

    let current = pi_managed_install_check().unwrap();
    assert_eq!(current.status, Status::Pass);
    assert!(current.details.contains(env!("CARGO_PKG_VERSION")));
    let root = crate::agents::pi::install::install_root().unwrap();
    let state_path = root.join(".nemo-relay-install.json");
    let mut state: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&state_path).unwrap()).unwrap();
    state["relay_version"] = serde_json::json!("0.0.0-stale");
    std::fs::write(&state_path, serde_json::to_vec(&state).unwrap()).unwrap();

    let stale = pi_managed_install_check().unwrap();
    assert_eq!(stale.status, Status::Warn);
    assert!(stale.details.contains("0.0.0-stale"));
    assert!(stale.details.contains("nemo-relay install pi"));
}

#[tokio::test]
async fn pi_extension_diagnostics_warn_for_a_project_scoped_copy() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let agent_dir = tempfile::tempdir().unwrap();
    let project = tempfile::tempdir().unwrap();
    let _environment = crate::test_support::EnvScope::set(&[
        (
            crate::agents::pi::doctor::PI_AGENT_DIR_ENV,
            Some(agent_dir.path().as_os_str()),
        ),
        (crate::agents::pi::launch::PI_EXTENSION_PATH_ENV, None),
    ]);
    let extension = project.path().join(".pi/extensions/nemo-relay");
    std::fs::create_dir_all(&extension).unwrap();
    std::fs::write(
        extension.join("package.json"),
        r#"{"name":"nemo-relay-pi","pi":{"extensions":["./index.ts"]}}"#,
    )
    .unwrap();
    std::fs::write(extension.join("index.ts"), "export default 1").unwrap();

    let check = pi_extension_trust_check(project.path());
    assert_eq!(check.status, Status::Warn);
    assert!(
        check.details.contains("project-scoped"),
        "{}",
        check.details
    );
    assert!(
        check.details.contains("silently skipped"),
        "{}",
        check.details
    );
}

#[tokio::test]
async fn pi_extension_diagnostics_distinguish_disabled_and_undecidable_settings_filters() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let agent_dir = temp.path().join("agent");
    let checkout = temp.path().join("checkout");
    std::fs::create_dir_all(&agent_dir).unwrap();
    std::fs::create_dir_all(&checkout).unwrap();
    std::fs::write(
        checkout.join("package.json"),
        r#"{"name":"nemo-relay-pi","pi":{"extensions":["./index.ts"]}}"#,
    )
    .unwrap();
    std::fs::write(checkout.join("index.ts"), "export default 1").unwrap();
    let _environment = crate::test_support::EnvScope::set(&[
        (
            crate::agents::pi::doctor::PI_AGENT_DIR_ENV,
            Some(agent_dir.as_os_str()),
        ),
        (crate::agents::pi::launch::PI_EXTENSION_PATH_ENV, None),
    ]);

    std::fs::write(
        agent_dir.join("settings.json"),
        r#"{"packages":[{"source":"../checkout","autoload":false}]}"#,
    )
    .unwrap();
    let disabled = pi_extension_trust_check(temp.path());
    assert_eq!(disabled.status, Status::Warn);
    assert!(
        disabled.details.contains("filtered off"),
        "{}",
        disabled.details
    );

    std::fs::write(
        agent_dir.join("settings.json"),
        r#"{"packages":[{"source":"../checkout","extensions":["src/*.ts"]}]}"#,
    )
    .unwrap();
    let undecidable = pi_extension_trust_check(temp.path());
    assert_eq!(undecidable.status, Status::Warn);
    assert!(
        undecidable.details.contains("cannot be decided"),
        "{}",
        undecidable.details
    );
}

#[test]
fn loopback_detection_accepts_local_hosts_and_rejects_remote_or_invalid_urls() {
    for url in [
        "http://localhost:8080",
        "http://127.0.0.1:8080",
        "http://[::1]:8080",
    ] {
        assert!(is_loopback(url), "expected loopback: {url}");
    }
    for url in [
        "https://relay.example.com:443",
        "not-a-url",
        "http://192.0.2.1:80",
    ] {
        assert!(!is_loopback(url), "expected non-loopback: {url}");
    }
}

#[tokio::test]
async fn offline_pi_gateway_check_is_informational_without_network_io() {
    let check =
        pi_gateway_reachability_check(DoctorProbeMode::Offline, &ResolvedConfig::default()).await;
    assert_eq!(check.name, "pi gateway reachability");
    assert_eq!(check.status, Status::Info);
    assert!(check.details.contains("live reachability probe skipped"));
}

#[tokio::test]
async fn live_pi_gateway_check_distinguishes_foreign_and_unavailable_listeners() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let address = listener.local_addr().unwrap();
    let server = std::thread::spawn(move || {
        let mut stream = accept_bounded(&listener);
        let _ = read_headers(&mut stream);
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
            .unwrap();
    });
    let mut resolved = ResolvedConfig::default();
    resolved.gateway.bind = address;
    let foreign = pi_gateway_reachability_check(DoctorProbeMode::Live, &resolved).await;
    assert_eq!(foreign.status, Status::Warn);
    assert!(foreign.details.contains("not a NeMo Relay gateway"));
    server.join().unwrap();

    let unavailable = TcpListener::bind("127.0.0.1:0").unwrap();
    resolved.gateway.bind = unavailable.local_addr().unwrap();
    drop(unavailable);
    let unavailable = pi_gateway_reachability_check(DoctorProbeMode::Live, &resolved).await;
    assert_eq!(unavailable.status, Status::Warn);
    assert!(unavailable.details.contains("not answering"));
}

#[tokio::test]
async fn live_pi_gateway_check_distinguishes_compatible_and_incompatible_relay_versions() {
    for (status, body_status, expected) in [
        ("200 OK", "ok", Status::Pass),
        ("409 Conflict", "incompatible", Status::Warn),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let mut stream = accept_bounded(&listener);
            let _ = read_headers(&mut stream);
            let body = json!({
                "status": body_status,
                "service": "nemo-relay",
                "bootstrap_protocol": crate::bootstrap::BOOTSTRAP_PROTOCOL_VERSION,
                "instance_id": "doctor-fixture"
            })
            .to_string();
            stream
                .write_all(
                    format!(
                        "HTTP/1.1 {status}\r\nContent-Length: {}\r\n\r\n{body}",
                        body.len()
                    )
                    .as_bytes(),
                )
                .unwrap();
        });
        let mut resolved = ResolvedConfig::default();
        resolved.gateway.bind = address;
        let check = pi_gateway_reachability_check(DoctorProbeMode::Live, &resolved).await;
        assert_eq!(check.status, expected, "{}", check.details);
        server.join().unwrap();
    }
}

#[test]
fn agent_version_diagnostics_separate_unverified_optional_and_required_failures() {
    let mut status = Status::Pass;
    let mut details = Vec::new();
    apply_agent_version_status(
        CodingAgent::Pi,
        Some("1.6.1"),
        true,
        false,
        &mut status,
        &mut details,
    );
    assert_eq!(status, Status::Warn);
    assert!(details.iter().any(|detail| detail.contains("1.6.0")));

    let mut status = Status::Pass;
    let mut details = Vec::new();
    apply_agent_version_status(
        CodingAgent::Pi,
        Some("invalid"),
        true,
        true,
        &mut status,
        &mut details,
    );
    assert_eq!(status, Status::Fail);
    assert!(
        details
            .iter()
            .any(|detail| detail.contains("could not parse"))
    );
}

#[tokio::test]
async fn remote_pi_gateway_probe_reports_success_and_http_failure() {
    for (status_line, expected_status, expected_detail) in [
        ("200 OK", Status::Pass, "answered /healthz"),
        ("503 Service Unavailable", Status::Warn, "HTTP 503"),
    ] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let mut stream = accept_bounded(&listener);
            let _ = read_headers(&mut stream);
            stream
                .write_all(
                    format!("HTTP/1.1 {status_line}\r\nContent-Length: 0\r\n\r\n").as_bytes(),
                )
                .unwrap();
        });
        let gateway_url = format!("http://127.0.0.1:{port}");
        let check = remote_pi_gateway_reachability_check(&gateway_url).await;
        assert_eq!(check.status, expected_status, "{}", check.details);
        assert!(check.details.contains(expected_detail), "{}", check.details);
        server.join().unwrap();
    }
}

#[tokio::test]
async fn atof_header_validation_covers_all_authored_shape_errors() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let _environment = EnvScope::set(&[
        ("NEMO_RELAY_MISSING_ATOF_HEADER", None),
        (
            "NEMO_RELAY_BLANK_ATOF_HEADER",
            Some(std::ffi::OsStr::new("   ")),
        ),
        (
            "NEMO_RELAY_VALID_ATOF_HEADER",
            Some(std::ffi::OsStr::new("secret")),
        ),
    ]);
    for (endpoint, expected) in [
        (
            serde_json::json!({"headers": {"bad header": "value"}}),
            "invalid HTTP header name",
        ),
        (
            serde_json::json!({"headers": {"x-test": "bad\nvalue"}}),
            "headers.x-test invalid",
        ),
        (
            serde_json::json!({"header_env": []}),
            "header_env must be an object",
        ),
        (
            serde_json::json!({"header_env": {"x-test": 1}}),
            "must be a string",
        ),
        (
            serde_json::json!({"header_env": {"bad header": "PATH"}}),
            "invalid HTTP header name",
        ),
        (
            serde_json::json!({"header_env": {"x-test": "NEMO_RELAY_MISSING_ATOF_HEADER"}}),
            "is not set",
        ),
        (
            serde_json::json!({"header_env": {"x-test": "NEMO_RELAY_BLANK_ATOF_HEADER"}}),
            "is blank",
        ),
    ] {
        let error = endpoint_headers(&endpoint).expect_err("invalid endpoint headers");
        assert!(error.contains(expected), "{error}");
    }
    assert_eq!(
        endpoint_headers(&serde_json::json!({
            "headers": {"x-static": "literal"},
            "header_env": {"x-secret": "NEMO_RELAY_VALID_ATOF_HEADER"}
        }))
        .unwrap(),
        [
            ("x-static".into(), "literal".into()),
            ("x-secret".into(), "secret".into())
        ]
    );
    let duplicate = endpoint_headers(&serde_json::json!({
        "headers": {"x-secret": "literal"},
        "header_env": {"x-secret": "NEMO_RELAY_VALID_ATOF_HEADER"}
    }))
    .expect_err("duplicate static and environment headers must be rejected");
    assert_eq!(
        duplicate,
        "header \"x-secret\" cannot appear in both headers and header_env"
    );
}

#[test]
fn atof_probe_target_validation_rejects_malformed_hosts_schemes_and_transports() {
    assert!(validate_atof_stream_probe_target(1, "http_post", "not a URL").is_err());
    assert!(validate_atof_stream_probe_target(2, "http_post", "file:///tmp/events").is_err());
    assert!(validate_atof_stream_probe_target(3, "http_post", "ws://example.com/events").is_err());
    assert!(
        validate_atof_stream_probe_target(4, "websocket", "http://example.com/events").is_err()
    );
    assert!(validate_atof_stream_probe_target(5, "grpc", "https://example.com/events").is_err());
    assert!(validate_atof_stream_probe_target(6, "ndjson", "https://example.com/events").is_ok());
}

#[tokio::test]
async fn pi_extension_load_path_reports_missing_user_and_project_scopes() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let directory = tempfile::tempdir().unwrap();
    let agent_dir = directory.path().join("agent");
    std::fs::create_dir_all(&agent_dir).unwrap();
    let _environment = EnvScope::set(&[
        (crate::agents::pi::launch::PI_EXTENSION_PATH_ENV, None),
        (
            crate::agents::pi::doctor::PI_AGENT_DIR_ENV,
            Some(agent_dir.as_os_str()),
        ),
    ]);
    let missing = pi_extension_trust_check(directory.path());
    assert_eq!(missing.status, Status::Info);

    let user = agent_dir.join("extensions/nemo-relay");
    write_doctor_pi_package(&user);
    let installed = pi_extension_trust_check(directory.path());
    assert_eq!(installed.status, Status::Pass);
    assert!(installed.details.contains("user scope"));

    std::fs::remove_dir_all(&user).unwrap();
    let project = directory.path().join(".pi/extensions/nemo-relay");
    write_doctor_pi_package(&project);
    let project = pi_extension_trust_check(directory.path());
    assert_eq!(project.status, Status::Warn);
    assert!(project.details.contains("project-scoped"));
}

fn write_doctor_pi_package(path: &std::path::Path) {
    std::fs::create_dir_all(path).unwrap();
    std::fs::write(
        path.join("package.json"),
        r#"{"name":"nemo-relay-pi","pi":{"extensions":["./index.ts"]}}"#,
    )
    .unwrap();
    std::fs::write(path.join("index.ts"), "export default 1").unwrap();
}

#[tokio::test]
async fn atof_websocket_probe_sends_payload_and_reports_success() {
    use futures_util::StreamExt as _;

    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let url = format!("ws://{}/events", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.unwrap();
        let mut socket = tokio_tungstenite::accept_async(stream).await.unwrap();
        socket.next().await.unwrap().unwrap().into_text().unwrap()
    });
    let check = probe_atof_websocket(
        &url,
        vec![("x-observer".into(), "doctor".into())],
        "{\"probe\":true}".into(),
        std::time::Duration::from_secs(2),
        42,
    )
    .await;
    assert_eq!(check.status, Status::Pass);
    assert_eq!(server.await.unwrap(), "{\"probe\":true}");
}
use std::io::{Read, Write};
use std::net::TcpListener;
use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use crate::configuration::{GatewayConfig, ResolvedConfig, ResolvedDynamicPluginConfig};
use crate::server::GatewayOverrides;
use crate::test_support::{EnvScope, PLUGIN_CONFIG_TEST_LOCK, accept_bounded, read_headers};

fn start_doctor_http_capture_server() -> (String, Arc<Mutex<String>>, std::thread::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let body = Arc::new(Mutex::new(String::new()));
    let thread_body = Arc::clone(&body);
    let handle = std::thread::spawn(move || {
        let mut stream = accept_bounded(&listener);
        let mut data = Vec::new();
        let mut buf = [0_u8; 1];
        while !data.ends_with(b"\r\n\r\n") {
            stream.read_exact(&mut buf).unwrap();
            data.push(buf[0]);
        }
        let headers = String::from_utf8_lossy(&data).to_string();
        let length = headers
            .lines()
            .find_map(|line| {
                line.split_once(':').and_then(|(name, value)| {
                    name.eq_ignore_ascii_case("content-length")
                        .then_some(value.trim())
                })
            })
            .and_then(|value| value.trim().parse::<usize>().ok())
            .unwrap();
        let mut request_body = vec![0_u8; length];
        stream.read_exact(&mut request_body).unwrap();
        *thread_body.lock().unwrap() = String::from_utf8(request_body).unwrap();
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n")
            .unwrap();
    });
    (url, body, handle)
}

fn empty_report() -> DoctorReport {
    DoctorReport {
        schema_version: 2,
        binary_version: "0.0.0-test",
        daemon: Vec::new(),
        target_agent: None,
        environment: EnvironmentInfo {
            os: "macos 25.3.0".into(),
            arch: "aarch64",
            shell: Some("zsh".into()),
        },
        configuration: ConfigurationInfo {
            explicit: None,
            global: ConfigLayer {
                path: PathBuf::from("/x/.config/nemo-relay/config.toml"),
                status: Status::Info,
                active: false,
                details: "not present".into(),
            },
            unsupported_project_files: vec![],
            system: ConfigLayer {
                path: crate::configuration::system_config_dir().join("config.toml"),
                status: Status::Info,
                active: false,
                details: "not present".into(),
            },
            upstream_auth: UpstreamAuthInfo {
                openai: SecretPresence::Unset,
                anthropic: SecretPresence::Unset,
                checks: vec![],
            },
            plugin_configs: vec![],
            plugin_activation_checks: vec![],
            plugin_resolution: Check {
                name: "Plugin resolution",
                status: Status::Info,
                details: "plugins.toml not configured".into(),
            },
            plugin_host_validation: PluginHostValidation {
                status: Status::Info,
                details: "plugins.toml not configured".into(),
                report: None,
            },
            resolution: Check {
                name: "Resolution",
                status: Status::Pass,
                details: "valid".into(),
            },
            default_agent: None,
            configured_agents: vec![],
            dynamic_plugins: vec![],
        },
        agents: vec![],
        host_plugins: vec![],
        observability: vec![],
        completions: vec![],
    }
}

async fn collect_live_observability(gateway: &GatewayConfig) -> Vec<Check> {
    collect_observability(gateway, DoctorProbeMode::Live).await
}

async fn collect_offline_observability(gateway: &GatewayConfig) -> Vec<Check> {
    collect_observability(gateway, DoctorProbeMode::Offline).await
}

#[test]
fn doctor_probe_mode_maps_the_cli_offline_flag_without_network_ambiguity() {
    assert_eq!(
        DoctorProbeMode::from_offline_flag(false),
        DoctorProbeMode::Live
    );
    assert_eq!(
        DoctorProbeMode::from_offline_flag(true),
        DoctorProbeMode::Offline
    );
    assert!(!DoctorProbeMode::Live.is_offline());
    assert!(DoctorProbeMode::Offline.is_offline());
}

async fn live_observability_http_exporter_checks(config: &serde_json::Value) -> Vec<Check> {
    observability_http_exporter_checks(config, DoctorProbeMode::Live).await
}

async fn offline_observability_http_exporter_checks(config: &serde_json::Value) -> Vec<Check> {
    observability_http_exporter_checks(config, DoctorProbeMode::Offline).await
}

#[cfg(test)]
async fn offline_atof_endpoint(index: usize, endpoint: &serde_json::Value) -> Check {
    probe_atof_stream_sink(index, endpoint, DoctorProbeMode::Offline).await
}

#[test]
fn exit_code_passes_when_no_failures() {
    let report = empty_report();
    assert_eq!(exit_code(&report), 0);
}

#[test]
fn exit_code_fails_when_observability_check_fails() {
    let mut report = empty_report();
    report.observability.push(Check {
        name: "ATIF dir",
        status: Status::Fail,
        details: "not writable".into(),
    });
    assert_eq!(exit_code(&report), 1);
}

#[test]
fn exit_code_passes_with_warn_only() {
    let mut report = empty_report();
    report.observability.push(Check {
        name: "OpenInference endpoint",
        status: Status::Warn,
        details: "HTTP 500".into(),
    });
    assert_eq!(exit_code(&report), 0);
}

#[test]
fn unsupported_project_config_warns_without_failing() {
    let mut report = empty_report();
    report
        .configuration
        .unsupported_project_files
        .push(ConfigLayer {
            path: PathBuf::from("/x/.nemo-relay/config.toml"),
            status: Status::Warn,
            active: false,
            details: "unsupported project configuration; ignored by Relay".into(),
        });
    assert_eq!(exit_code(&report), 0);
    assert!(report_has_warn(&report));
}

#[test]
fn exit_code_fails_when_config_resolution_fails() {
    let mut report = empty_report();
    report.configuration.resolution.status = Status::Fail;
    report.configuration.resolution.details = "invalid gateway configuration shape".into();
    assert_eq!(exit_code(&report), 1);
}

#[test]
fn exit_code_fails_when_agent_readiness_fails() {
    let mut report = empty_report();
    report.agents.push(AgentInfo {
        name: "codex",
        status: Status::Fail,
        configured: true,
        command: "codex".into(),
        path: None,
        version: None,
        annotation: "configured command not found on PATH".into(),
        checks: Vec::new(),
    });
    assert_eq!(exit_code(&report), 1);
    let output = format_human(&report);
    let variable = if cfg!(windows) { "%PATH%" } else { "$PATH" };
    assert!(output.contains(&format!("not on {variable}")), "{output}");
}

#[tokio::test]
async fn managed_bundle_doctor_report_is_managed_only() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    use base64::Engine;
    use std::ffi::OsStr;

    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().join("bundle");
    let spec = crate::daemon::managed::ManagedBundleSpec::new(
        "https://relay.example.com:443",
        "/opt/nvidia/bin/nemo-relay-dispatch",
        crate::daemon::managed::ManagedPlatform::Linux,
        [crate::daemon::managed::ManagedAgent::Pi],
    )
    .unwrap();
    let digest = crate::daemon::managed::write_new_bundle(&root, &spec).unwrap();
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x42_u8; 32]);
    let _environment = EnvScope::set(&[(
        crate::daemon::common::state::ROUTE_TOKEN_ENV,
        Some(OsStr::new(&token)),
    )]);

    let report = collect_managed_bundle_report(&root, &digest);
    assert_eq!(report.managed_bundle.status, Status::Pass);
    let human = format_managed_bundle_human(&report);
    assert!(human.contains("Managed bundle validation passed"));
    let json: serde_json::Value =
        serde_json::from_str(&format_managed_bundle_json(&report).unwrap()).unwrap();
    assert_eq!(json["managed_bundle"]["status"], "pass");
    for personal_section in [
        "environment",
        "configuration",
        "agents",
        "host_plugins",
        "observability",
        "completions",
    ] {
        assert!(json.get(personal_section).is_none(), "{personal_section}");
    }
}

#[tokio::test]
async fn managed_bundle_doctor_reports_digest_failures_and_both_output_modes() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    use base64::Engine;
    use std::ffi::OsStr;

    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x43_u8; 32]);
    let _environment = EnvScope::set(&[(
        crate::daemon::common::state::ROUTE_TOKEN_ENV,
        Some(OsStr::new(&token)),
    )]);
    let directory = tempfile::tempdir().unwrap();
    let root = directory.path().join("bundle");
    let spec = crate::daemon::managed::ManagedBundleSpec::new(
        "https://relay.example.com:443",
        "/opt/nvidia/bin/nemo-relay-dispatch",
        crate::daemon::managed::ManagedPlatform::Linux,
        [crate::daemon::managed::ManagedAgent::Codex],
    )
    .unwrap();
    let digest = crate::daemon::managed::write_new_bundle(&root, &spec).unwrap();
    assert_eq!(
        run_managed_bundle_doctor(&root, &digest, true).unwrap(),
        std::process::ExitCode::SUCCESS
    );
    assert_eq!(
        run_managed_bundle_doctor(&root, &digest, false).unwrap(),
        std::process::ExitCode::SUCCESS
    );

    let wrong: crate::daemon::managed::ManagedBundleDigest =
        "0000000000000000000000000000000000000000000000000000000000000000"
            .parse()
            .unwrap();
    let report = collect_managed_bundle_report(&root, &wrong);
    assert_eq!(report.managed_bundle.status, Status::Fail);
    assert!(report.managed_bundle.artifact_count.is_none());
    assert_eq!(
        run_managed_bundle_doctor(&root, &wrong, true).unwrap(),
        std::process::ExitCode::FAILURE
    );
}

#[test]
fn exit_code_fails_when_an_installed_host_plugin_is_unready() {
    let mut report = empty_report();
    report
        .host_plugins
        .push(crate::installation::marketplace::HostPluginReadiness {
            host: "codex".into(),
            remediation: "nemo-relay install codex --force".into(),
            state_path: PathBuf::from("/tmp/codex.json"),
            marketplace: Some(PathBuf::from("/tmp/codex-marketplace")),
            plugin: Some(PathBuf::from(
                "/tmp/codex-marketplace/plugins/nemo-relay-plugin",
            )),
            checks: vec![crate::installation::marketplace::HostPluginReadinessCheck {
                name: "Host CLI".into(),
                ok: false,
                details: "required `codex` CLI was not found on PATH".into(),
            }],
            relay: None,
            host_plugin_registered: None,
            host_marketplace_registered: None,
            host_marketplace_unloadable: false,
            plugin_setup: None,
        });

    assert_eq!(exit_code(&report), 1);
    let rendered = format_human(&report);
    assert!(rendered.contains("Persistent integrations"));
    assert!(rendered.contains("repair: nemo-relay install codex --force"));
    let json: serde_json::Value = serde_json::from_str(&format_json(&report).unwrap()).unwrap();
    assert_eq!(json["schema_version"], 2);
    assert_eq!(json["host_plugins"][0]["checks"][0]["ok"], false);
    assert_eq!(
        json["host_plugins"][0]["remediation"],
        "nemo-relay install codex --force"
    );
}

#[test]
fn format_human_emits_fixed_section_order() {
    let report = empty_report();
    let rendered = format_human(&report);

    // Locking in the section order so users can diff `doctor` output across machines.
    let env_idx = rendered.find("Environment").expect("Environment header");
    let cfg_idx = rendered
        .find("Configuration")
        .expect("Configuration header");
    let plugins_idx = rendered
        .find("Plugin configuration")
        .expect("Plugin configuration header");
    let agents_idx = rendered.find("Agents detected").expect("Agents header");
    let obs_idx = rendered
        .find("Observability")
        .expect("Observability header");
    let comp_idx = rendered.find("Completions").expect("Completions header");

    assert!(env_idx < cfg_idx);
    assert!(cfg_idx < plugins_idx);
    assert!(plugins_idx < agents_idx);
    assert!(agents_idx < obs_idx);
    assert!(obs_idx < comp_idx);
}

#[test]
fn format_human_renders_completion_details_without_check_name() {
    let mut report = empty_report();
    report.completions.push(Check {
        name: "Completions",
        status: Status::Pass,
        details: "zsh: /tmp/_nemo-relay".into(),
    });

    let rendered = format_human(&report);

    assert!(rendered.contains("  Completions\n    zsh: /tmp/_nemo-relay\n"));
    assert!(!rendered.contains("    Completions"));
}

#[test]
fn format_human_distinguishes_plugin_files_from_plugin_resolution() {
    let mut report = empty_report();
    report.configuration.plugin_configs.push(ConfigLayer {
        path: PathBuf::from("/tmp/plugins.toml"),
        status: Status::Pass,
        active: true,
        details: "discovered and contributes to plugin resolution".into(),
    });

    let rendered = format_human(&report);

    assert!(rendered.contains("Plugin files /tmp/plugins.toml"));
    assert!(rendered.contains("Plugins    · plugins.toml not configured"));
}

#[test]
fn format_human_reports_effective_upstream_auth_presence() {
    let mut report = empty_report();
    report.configuration.upstream_auth = UpstreamAuthInfo {
        openai: SecretPresence::Configured,
        anthropic: SecretPresence::Unset,
        checks: vec![],
    };

    let rendered = format_human(&report);

    assert!(rendered.contains("Upstream credentials  openai=configured anthropic=unset"));
}

#[test]
fn format_human_reports_unknown_upstream_auth_presence() {
    let mut report = empty_report();
    report.configuration.upstream_auth = UpstreamAuthInfo::unknown();

    let rendered = format_human(&report);

    assert!(rendered.contains("Upstream credentials  openai=unknown anthropic=unknown"));
}

#[test]
fn format_human_reports_all_checks_passed_on_clean_report() {
    let report = empty_report();
    let rendered = format_human(&report);
    assert!(rendered.contains("All checks passed."));
    assert!(!rendered.contains("warnings"));
}

#[test]
fn format_human_uses_symbols_for_agent_statuses() {
    let mut report = empty_report();
    report.agents = vec![
        AgentInfo {
            name: "claude",
            status: Status::Pass,
            configured: true,
            command: "claude".into(),
            path: Some(PathBuf::from("/bin/claude")),
            version: Some("1.0.0".into()),
            annotation: "hooks: injected during run".into(),
            checks: Vec::new(),
        },
        AgentInfo {
            name: "codex",
            status: Status::Info,
            configured: false,
            command: "codex".into(),
            path: None,
            version: None,
            annotation: "not configured".into(),
            checks: Vec::new(),
        },
        AgentInfo {
            name: "pi",
            status: Status::Warn,
            configured: true,
            command: "pi".into(),
            path: Some(PathBuf::from("/bin/pi")),
            version: Some("1.6.0".into()),
            annotation: "hooks: emitted by the extension".into(),
            checks: vec![Check {
                name: "pi extension load path",
                status: Status::Warn,
                details: "project scope, which pi loads only for a trusted project".into(),
            }],
        },
    ];

    let rendered = format_human(&report);

    assert!(rendered.contains("    ✓  claude"));
    assert!(rendered.contains("    ·  codex"));
    assert!(!rendered.contains("    pass "));
    assert!(!rendered.contains("    info "));
    // pi's findings are the reason agents carry checks at all: where the extension sits decides
    // whether pi loads it, and a status symbol alone cannot say that.
    assert!(
        rendered.contains("pi extension load path: project scope"),
        "an agent check must reach the human report: {rendered}"
    );
}

#[test]
fn format_human_reports_failure_summary_when_anything_failed() {
    let mut report = empty_report();
    report.observability.push(Check {
        name: "ATIF dir",
        status: Status::Fail,
        details: "not writable".into(),
    });
    let rendered = format_human(&report);
    assert!(rendered.contains("Some checks FAILED"));
}

#[test]
fn format_human_reports_config_resolution_failure() {
    let mut report = empty_report();
    report.configuration.resolution.status = Status::Fail;
    report.configuration.resolution.details =
        "could not resolve merged config: invalid plugin TOML".into();

    let rendered = format_human(&report);

    assert!(rendered.contains("Resolution ✗ could not resolve merged config"));
    assert!(rendered.contains("Some checks FAILED"));
}

#[tokio::test]
async fn agents_report_surfaces_merged_config_resolution_errors() {
    let temp = tempfile::tempdir().unwrap();
    let config_home = temp.path().join("config");
    let config = config_home.join("nemo-relay").join("config.toml");
    std::fs::create_dir_all(config.parent().unwrap()).unwrap();
    std::fs::write(&config, "[upstream\n").unwrap();
    let _env = EnvScope::set(&[
        ("XDG_CONFIG_HOME", Some(config_home.as_os_str())),
        ("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", None),
    ]);

    let error = agents_report().await.unwrap_err().to_string();

    assert!(error.contains("config"), "{error}");
    assert!(error.contains("TOML"), "{error}");
}

#[test]
fn format_human_distinguishes_pass_with_warnings_from_clean_pass() {
    let mut report = empty_report();
    report.observability.push(Check {
        name: "ATIF dir",
        status: Status::Warn,
        details: "directory missing — will be created on first write".into(),
    });
    let rendered = format_human(&report);
    // Exit code stays 0 (warns don't fail), but the footer must call out that warnings exist
    // so users aren't lulled by an "All checks passed." string.
    assert!(rendered.contains("All checks passed"));
    assert!(
        rendered.contains("warnings"),
        "warn-only report should surface the word `warnings` in the footer, got:\n{rendered}"
    );
}

#[test]
fn format_json_is_stable_and_versioned() {
    let report = empty_report();
    let json = format_json(&report).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
    // schema_version pins the wire format. Bump only on breaking renames/removals.
    assert_eq!(parsed["schema_version"], 2);
    assert!(parsed["target_agent"].is_null());
    assert!(parsed["environment"]["os"].is_string());
    assert!(parsed["agents"].is_array());
    assert!(parsed["configuration"]["dynamic_plugins"].is_array());
}

#[test]
fn format_json_reports_discovered_dynamic_plugin_fields() {
    let mut report = empty_report();
    report.configuration.dynamic_plugins = vec![DynamicPluginReferenceInfo {
        plugin_id: "acme.worker".into(),
        manifest_ref: "/tmp/plugins/acme/relay-plugin.toml".into(),
        source: PathBuf::from("/tmp/plugins.toml"),
        host_config_status: DynamicPluginHostConfigStatus::Present,
    }];

    let json = format_json(&report).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
    let plugin = &parsed["configuration"]["dynamic_plugins"][0];

    assert_eq!(plugin["plugin_id"], "acme.worker");
    assert_eq!(
        plugin["manifest_ref"],
        "/tmp/plugins/acme/relay-plugin.toml"
    );
    assert_eq!(plugin["source"], "/tmp/plugins.toml");
    assert_eq!(plugin["host_config_status"], "present");
}

#[test]
fn dynamic_plugin_diagnostic_checks_distinguish_registry_and_host_config_sources() {
    let registry = DynamicPluginReferenceInfo {
        plugin_id: "acme.registry".into(),
        manifest_ref: "/opt/acme/relay-plugin.toml".into(),
        source: PathBuf::from("/opt/acme/plugins.toml"),
        host_config_status: DynamicPluginHostConfigStatus::Absent,
    };
    let check = dynamic_plugin_reference_check(&registry);
    assert_eq!(check.status, Status::Pass);
    assert!(check.details.contains("acme.registry"));
    assert!(
        dynamic_plugin_host_config_check(&registry)
            .details
            .contains("host config only")
    );

    let present = DynamicPluginReferenceInfo {
        host_config_status: DynamicPluginHostConfigStatus::Present,
        ..registry
    };
    let check = dynamic_plugin_host_config_check(&present);
    assert_eq!(check.status, Status::Info);
    assert!(check.details.contains("host-owned config present"));
}

#[tokio::test]
async fn collect_report_warns_about_unknown_keys_in_cross_file_presets() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let temp = tempfile::tempdir().unwrap();
    let xdg = temp.path().join("xdg");
    let user = xdg.join("nemo-relay");
    let system = temp.path().join("system");
    std::fs::create_dir_all(&user).unwrap();
    std::fs::create_dir_all(&system).unwrap();
    std::fs::write(
        system.join("config.toml"),
        "[presets.team.upstream]\nmisspeled = 1\n[presets.valid.upstream]\nresponse_timeout_secs = 25\n",
    )
    .unwrap();
    let _environment = EnvScope::set(&[
        ("XDG_CONFIG_HOME", Some(xdg.as_os_str())),
        (
            "NEMO_RELAY_TEST_SYSTEM_CONFIG_DIR",
            Some(system.as_os_str()),
        ),
        ("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", None),
    ]);
    let previous_system = crate::configuration::set_test_system_config_dir(Some(system));
    for prepared in [false, true] {
        for (selection, status, details) in [
            (
                "preset = 'team'\n",
                Status::Warn,
                "unknown keys ignored: upstream.misspeled",
            ),
            ("preset = 'valid'\n", Status::Pass, "valid"),
            ("", Status::Pass, "valid"),
        ] {
            std::fs::write(user.join("config.toml"), selection).unwrap();
            let report = collect_report(
                None,
                DoctorProbeMode::Offline,
                &GatewayOverrides {
                    prepared: prepared.then(|| {
                        Arc::new(crate::configuration::PreparedConfig::load(None).unwrap())
                    }),
                    ..GatewayOverrides::default()
                },
            )
            .await
            .unwrap();
            assert_eq!(
                report.configuration.resolution.status, status,
                "selection={selection:?}, prepared={prepared}"
            );
            assert_eq!(report.configuration.resolution.details, details);
        }
    }
    crate::configuration::set_test_system_config_dir(previous_system);
}

#[tokio::test]
async fn collect_report_preserves_configuration_and_plugin_resolution_failures() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let directory = tempfile::tempdir().unwrap();
    let missing_config = directory.path().join("missing-config.toml");
    let report = collect_report(
        Some(CodingAgent::Codex),
        DoctorProbeMode::Offline,
        &GatewayOverrides {
            config: Some(missing_config),
            ..GatewayOverrides::default()
        },
    )
    .await
    .expect("diagnostic report");
    assert_eq!(report.target_agent.as_deref(), Some("codex"));
    assert_eq!(report.configuration.resolution.status, Status::Fail);
    assert_eq!(
        report.configuration.upstream_auth.openai,
        SecretPresence::Unknown
    );

    let valid_config = directory.path().join("config.toml");
    std::fs::write(&valid_config, "[upstream]\n").unwrap();
    let invalid_plugins = directory.path().join("invalid-plugins.toml");
    std::fs::write(&invalid_plugins, "[[invalid").unwrap();
    let report = collect_report(
        None,
        DoctorProbeMode::Offline,
        &GatewayOverrides {
            config: Some(valid_config),
            plugin_config_path: Some(invalid_plugins),
            ..GatewayOverrides::default()
        },
    )
    .await
    .expect("plugin diagnostic report");
    assert_eq!(report.configuration.plugin_resolution.status, Status::Fail);
}

#[tokio::test]
async fn doctor_surfaces_core_dynamic_plugin_validation_failures() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let directory = tempfile::tempdir().unwrap();
    let artifact = directory.path().join("artifact.bin");
    std::fs::write(&artifact, b"doctor dynamic plugin fixture").unwrap();
    let manifest = directory.path().join("relay-plugin.toml");
    std::fs::write(
        &manifest,
        r#"
manifest_version = 1

[plugin]
id = "fixture.doctor-trust"
kind = "worker"

[compat]
relay = ">=1.1.0,<2.0"
worker_protocol = "nvidia.nemo.relay.worker.v1"

[defaults]
enabled = false

[capabilities]
items = ["plugin_worker"]

[source]
artifact = "artifact.bin"

[integrity]
sha256 = "sha256:0000000000000000000000000000000000000000000000000000000000000000"

[load]
runtime = "command"
entrypoint = "fixture-worker"
"#,
    )
    .unwrap();
    let plugins_toml = directory.path().join("plugins.toml");
    std::fs::write(
        &plugins_toml,
        r#"
version = 1
components = [{ kind = "doctor.invalid" }]

[policy]
unknown_component = "error"

[plugins.policy.defaults]
startup = "optional"
attestation = "integrity_only"

[[plugins.dynamic]]
manifest = "relay-plugin.toml"
"#,
    )
    .unwrap();

    let mut resolved = ResolvedConfig::default();
    resolved.gateway.plugin_config = Some(json!({"version": 1, "components": []}));
    let validation = collect_plugin_host_validation(
        &resolved,
        &GatewayOverrides {
            plugin_config_path: Some(plugins_toml),
            ..GatewayOverrides::default()
        },
    );

    assert_eq!(validation.status, Status::Fail);
    assert!(
        validation
            .details
            .contains("1 static configuration error(s) and 1 dynamic plugin failure(s)")
    );
    let host_report = validation.report.expect("core validation report");
    assert_eq!(host_report.dynamic_plugins.len(), 1);
    let dynamic = &host_report.dynamic_plugins[0];
    assert_eq!(dynamic.plugin_id, "fixture.doctor-trust");
    assert_eq!(
        dynamic
            .failure
            .as_ref()
            .map(|failure| failure.code.as_str()),
        Some("integrity_failed")
    );

    let mut doctor = empty_report();
    doctor.configuration.plugin_host_validation = PluginHostValidation {
        status: Status::Fail,
        details: validation.details,
        report: Some(host_report),
    };
    assert_eq!(exit_code(&doctor), 1);
    let rendered = format_human(&doctor);
    assert!(rendered.contains("plugin.unknown_component"), "{rendered}");
    assert!(rendered.contains("fixture.doctor-trust"), "{rendered}");
    assert!(rendered.contains("integrity_failed"), "{rendered}");
    let json = serde_json::from_str::<serde_json::Value>(&format_json(&doctor).unwrap()).unwrap();
    assert_eq!(
        json["configuration"]["plugin_host_validation"]["report"]["dynamic_plugins"][0]["failure"]
            ["code"],
        "integrity_failed"
    );
}

#[tokio::test]
async fn doctor_ignores_inherited_plugin_configuration_warning() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let directory = tempfile::tempdir().unwrap();
    let config_home = directory.path().join("config");
    let plugin_dir = config_home.join("nemo-relay");
    std::fs::create_dir_all(&plugin_dir).unwrap();
    std::fs::write(
        plugin_dir.join("plugins.toml"),
        "version = 1\ncomponents = []\n",
    )
    .unwrap();
    let _environment = EnvScope::set(&[
        ("XDG_CONFIG_HOME", Some(config_home.as_os_str())),
        ("HOME", None),
        ("USERPROFILE", None),
        ("NEMO_RELAY_TEST_SKIP_IMPLICIT_CONFIG", None),
    ]);

    let mut resolved = ResolvedConfig::default();
    resolved.gateway.plugin_config = Some(json!({"version": 1, "components": []}));
    let validation = collect_plugin_host_validation(&resolved, &GatewayOverrides::default());

    assert_eq!(validation.status, Status::Pass);
    assert!(
        validation
            .report
            .as_ref()
            .expect("core validation report")
            .config
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "plugin.configuration_inherited")
    );
}

#[tokio::test]
async fn doctor_warns_when_an_explicit_plugin_config_is_missing() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let directory = tempfile::tempdir().unwrap();
    let missing_plugin_config = directory.path().join("missing-plugins.toml");

    let validation = collect_plugin_host_validation(
        &ResolvedConfig::default(),
        &GatewayOverrides {
            plugin_config_path: Some(missing_plugin_config),
            ..GatewayOverrides::default()
        },
    );

    assert_eq!(validation.status, Status::Warn);
    assert!(
        validation
            .report
            .as_ref()
            .expect("core validation report")
            .config
            .diagnostics
            .iter()
            .any(|diagnostic| diagnostic.code == "plugin.configuration_file_missing")
    );
}

#[cfg(unix)]
#[tokio::test]
/// Validates plugin configuration reached through a file symlink.
async fn doctor_accepts_symlinked_plugin_configuration() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let directory = tempfile::tempdir().unwrap();
    let target = directory.path().join("owned-plugins.toml");
    let link = directory.path().join("plugins.toml");
    std::fs::write(&target, "version = 1\n").unwrap();
    std::os::unix::fs::symlink(&target, &link).unwrap();

    let validation = collect_plugin_host_validation(
        &ResolvedConfig::default(),
        &GatewayOverrides {
            plugin_config_path: Some(link.clone()),
            ..GatewayOverrides::default()
        },
    );

    assert_eq!(validation.status, Status::Pass, "{}", validation.details);
    let report = validation.report.expect("core validation report");
    assert!(report.config_paths.contains(&link.display().to_string()));
    assert_eq!(report.resolved_config["version"], 1);
}

#[cfg(unix)]
#[tokio::test]
/// Loads both TOML files through file and parent-directory aliases.
async fn doctor_accepts_symlinked_gateway_and_plugin_configuration_under_a_directory_alias() {
    use std::os::unix::fs::symlink;

    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let directory = tempfile::tempdir().unwrap();
    let mounted = directory.path().join("mounted");
    std::fs::create_dir(&mounted).unwrap();
    let config = directory.path().join("owned-config.toml");
    let plugins = directory.path().join("owned-plugins.toml");
    std::fs::write(&config, "[upstream]\n").unwrap();
    std::fs::write(&plugins, "version = 1\ncomponents = []\n").unwrap();
    symlink(&config, mounted.join("config.toml")).unwrap();
    symlink(&plugins, mounted.join("plugins.toml")).unwrap();
    let alias = directory.path().join("alias");
    symlink(&mounted, &alias).unwrap();

    let report = collect_report(
        None,
        DoctorProbeMode::Offline,
        &GatewayOverrides {
            config: Some(alias.join("config.toml")),
            ..GatewayOverrides::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(report.configuration.resolution.status, Status::Pass);
    assert_eq!(report.configuration.plugin_resolution.status, Status::Info);
    assert_eq!(
        report.configuration.plugin_host_validation.status,
        Status::Pass
    );
    let host_report = report.configuration.plugin_host_validation.report.unwrap();
    assert!(
        host_report
            .config_paths
            .contains(&alias.join("plugins.toml").display().to_string())
    );
    assert_eq!(host_report.resolved_config["version"], 1);
}

#[tokio::test]
async fn component_diagnostics_cover_disabled_malformed_and_explicit_sink_configuration() {
    let malformed_pricing: PluginConfig = serde_json::from_value(json!({
        "version": 1,
        "components": [{"kind": "pricing", "config": {"sources": "invalid"}}]
    }))
    .unwrap();
    let mut checks = Vec::new();
    collect_pricing_component_checks(&mut checks, &malformed_pricing);
    assert_eq!(checks[0].status, Status::Fail);
    assert!(checks[0].details.contains("invalid config"));

    let directory = tempfile::tempdir().unwrap();
    let file_checks = observability_atof_file_checks(&json!({
        "atof": {
            "enabled": true,
            "sinks": [{"type": "file", "output_directory": directory.path()}]
        }
    }));
    assert_eq!(file_checks[0].status, Status::Pass);
    assert!(file_checks[0].details.starts_with("sinks[0]"));

    let bad_scheme = probe_atof_websocket(
        "http://127.0.0.1/events",
        Vec::new(),
        "{}".into(),
        Duration::from_millis(10),
        11,
    )
    .await;
    assert_eq!(bad_scheme.status, Status::Fail);
    assert!(bad_scheme.details.contains("must be ws or wss"));
}

#[test]
fn diagnostic_layer_status_rejects_toml_syntax_before_shape_validation() {
    let directory = tempfile::tempdir().unwrap();
    let invalid = directory.path().join("invalid.toml");
    std::fs::write(&invalid, "[[broken").unwrap();
    let layer = layer_status(&invalid);
    assert_eq!(layer.status, Status::Fail);
    assert!(layer.details.contains("invalid TOML"));
}

#[test]
fn layer_status_warns_about_unknown_root_config_keys_without_disabling_the_layer() {
    let temp = tempfile::tempdir().unwrap();
    for (name, text, unknown_key) in [
        ("root-value", "misspeled = true\n", Some("misspeled")),
        (
            "root-table",
            "[upstreem]\nopenai_base_url = 'https://team.example/v1'\n",
            Some("upstreem"),
        ),
        (
            "selected-preset",
            "preset = 'team'\n[presets.team.upstreem]\nopenai_base_url = 'https://team.example/v1'\n",
            Some("upstreem"),
        ),
        (
            "valid-preset",
            "preset = 'team'\n[presets.team.upstream]\nopenai_base_url = 'https://team.example/v1'\n",
            None,
        ),
        (
            "inactive-preset",
            "[presets.unused.upstreem]\nopenai_base_url = 'https://team.example/v1'\n",
            None,
        ),
    ] {
        let path = temp.path().join(format!("{name}.toml"));
        std::fs::write(&path, text).unwrap();
        let layer = layer_status(&path);
        assert!(layer.active, "{name}");
        match unknown_key {
            Some(key) => {
                assert_eq!(layer.status, Status::Warn, "{name}");
                assert_eq!(
                    layer.details,
                    format!("unknown keys ignored: {key}"),
                    "{name}"
                );
            }
            None => assert_eq!(layer.status, Status::Pass, "{name}"),
        }
    }
}

#[test]
fn check_dir_writable_does_not_create_missing_dir() {
    let temp = tempfile::tempdir().unwrap();
    let missing = temp.path().join("missing-atif");

    assert!(check_dir_writable(&missing).is_err());
    assert!(
        !missing.exists(),
        "doctor should not create missing ATIF directories while probing"
    );
}

#[test]
fn layer_status_reports_missing_valid_invalid_and_non_directory_paths() {
    let temp = tempfile::tempdir().unwrap();
    let missing = temp.path().join("missing.toml");
    assert_eq!(layer_status(&missing).status, Status::Info);

    let valid = temp.path().join("config.toml");
    std::fs::write(&valid, "[upstream]\nopenai_base_url = \"http://local\"\n").unwrap();
    let valid_layer = layer_status(&valid);
    assert_eq!(valid_layer.status, Status::Pass);
    assert!(valid_layer.active);

    // Configuration is fail-open (#1510): unknown keys warn and the layer stays active.
    let unknown_keys = temp.path().join("unknown-keys.toml");
    std::fs::write(
        &unknown_keys,
        "[upstream.openai]\nbase_url = \"http://local\"\n",
    )
    .unwrap();
    let unknown_keys_layer = layer_status(&unknown_keys);
    assert_eq!(unknown_keys_layer.status, Status::Warn);
    assert!(unknown_keys_layer.active);
    assert_eq!(
        unknown_keys_layer.details,
        "unknown keys ignored: upstream.openai"
    );

    let invalid_shape = temp.path().join("invalid-shape.toml");
    std::fs::write(&invalid_shape, "upstream = \"not-a-table\"\n").unwrap();
    let invalid_shape_layer = layer_status(&invalid_shape);
    assert_eq!(invalid_shape_layer.status, Status::Fail);
    assert!(!invalid_shape_layer.active);
    assert!(
        invalid_shape_layer
            .details
            .contains("invalid gateway configuration shape")
    );

    let invalid = temp.path().join("invalid.toml");
    std::fs::write(&invalid, "[upstream\n").unwrap();
    let invalid_layer = layer_status(&invalid);
    assert_eq!(invalid_layer.status, Status::Fail);
    assert!(invalid_layer.details.contains("invalid TOML"));

    let dir = temp.path().join("config-dir");
    std::fs::create_dir(&dir).unwrap();
    let dir_layer = layer_status(&dir);
    assert_eq!(dir_layer.status, Status::Fail);
    assert!(
        dir_layer.details.contains("unreadable") || dir_layer.details.contains("Is a directory")
    );
}

#[test]
fn plugin_layer_status_marks_a_discovered_plugins_toml_as_contributing() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("plugins.toml");
    std::fs::write(&path, "version = 1\ncomponents = []\n").unwrap();

    let layer = plugin_layer_status(&path, std::slice::from_ref(&path), None);

    assert_eq!(layer.status, Status::Pass);
    assert!(layer.active);
    assert!(layer.details.contains("contributes to plugin resolution"));
}

#[test]
fn plugin_layer_status_marks_non_contributing_files_as_inactive() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("plugins.toml");
    std::fs::write(&path, "version = 1\ncomponents = []\n").unwrap();

    let layer = plugin_layer_status(&path, &[], None);

    assert_eq!(layer.status, Status::Pass);
    assert!(!layer.active);
    assert!(layer.details.contains("does not contribute"));
}

#[test]
fn plugin_layer_status_surfaces_source_specific_semantic_errors() {
    let temp = tempfile::tempdir().unwrap();
    let path = temp.path().join("plugins.toml");
    std::fs::write(&path, "[plugins]\ndynamic = 1\n").unwrap();
    let error = format!("invalid dynamic plugin config in {}", path.display());

    let layer = plugin_layer_status(&path, &[], Some(&error));

    assert_eq!(layer.status, Status::Fail);
    assert!(!layer.active);
    assert!(layer.details.contains("invalid plugin configuration"));
}

#[test]
fn plugin_resolution_check_covers_all_resolution_outcomes() {
    let valid = Check {
        name: "Resolution",
        status: Status::Pass,
        details: "valid".into(),
    };
    let failed = Check {
        name: "Resolution",
        status: Status::Fail,
        details: "merged configuration failed".into(),
    };
    let mut with_runtime_config = ResolvedConfig::default();
    with_runtime_config.gateway.plugin_config = Some(serde_json::json!({"version": 1}));
    let mut with_dynamic_plugin = ResolvedConfig::default();
    with_dynamic_plugin
        .dynamic_plugins
        .push(ResolvedDynamicPluginConfig {
            plugin_id: "acme.worker".into(),
            manifest_ref: "/tmp/relay-plugin.toml".into(),
            config: serde_json::Map::new(),
            has_explicit_config: false,
            source: PathBuf::from("/tmp/plugins.toml"),
        });

    let cases = [
        (
            ResolvedConfig::default(),
            &valid,
            Some("invalid plugin TOML"),
            Status::Fail,
            "could not resolve plugins.toml",
        ),
        (
            ResolvedConfig::default(),
            &failed,
            None,
            Status::Fail,
            "merged configuration failed",
        ),
        (
            with_runtime_config,
            &valid,
            None,
            Status::Info,
            "effective plugin configuration loaded",
        ),
        (
            with_dynamic_plugin,
            &valid,
            None,
            Status::Info,
            "dynamic plugin configuration loaded",
        ),
        (
            ResolvedConfig::default(),
            &valid,
            None,
            Status::Info,
            "plugins.toml not configured",
        ),
    ];

    for (resolved, resolution, plugin_error, status, detail) in cases {
        let check = plugin_resolution_check(&resolved, resolution, plugin_error);
        assert_eq!(check.name, "Plugin resolution");
        assert_eq!(check.status, status);
        assert!(check.details.contains(detail));
    }
}

#[test]
fn collect_configuration_uses_xdg_global_path_and_renders_resolution_branches() {
    let temp = tempfile::tempdir().unwrap();
    let workspace = temp.path().join("workspace");
    let workspace_config = workspace.join(".nemo-relay/config.toml");
    std::fs::create_dir_all(workspace_config.parent().unwrap()).unwrap();
    std::fs::write(
        &workspace_config,
        "[upstream]\nopenai_base_url = \"http://local\"\n",
    )
    .unwrap();

    let xdg = temp.path().join("xdg");
    let global_config = xdg.join("nemo-relay/config.toml");
    std::fs::create_dir_all(global_config.parent().unwrap()).unwrap();
    std::fs::write(&global_config, "[upstream\n").unwrap();
    let home = temp.path().join("home");
    std::fs::create_dir(&home).unwrap();
    let _env = EnvScope::set(&[
        ("XDG_CONFIG_HOME", Some(xdg.as_os_str())),
        ("HOME", Some(home.as_os_str())),
        ("USERPROFILE", None),
    ]);

    let configuration = collect_configuration(
        Some(&workspace),
        Some(&home),
        &ResolvedConfig::default(),
        &GatewayOverrides::default(),
        Check {
            name: "Resolution",
            status: Status::Warn,
            details: "using fallback layer".into(),
        },
        vec!["codex".into(), "claude".into()],
        &PluginConfigurationDiagnostics {
            sources: vec![],
            error: None,
            resolution: Check {
                name: "Plugin resolution",
                status: Status::Pass,
                details: "valid".into(),
            },
        },
    );

    assert_eq!(configuration.unsupported_project_files.len(), 1);
    assert_eq!(
        configuration.unsupported_project_files[0].path,
        workspace_config
    );
    assert_eq!(
        configuration.unsupported_project_files[0].status,
        Status::Warn
    );
    assert!(!configuration.unsupported_project_files[0].active);
    assert_eq!(configuration.global.path, global_config);
    assert_eq!(configuration.global.status, Status::Fail);
    assert_eq!(configuration.upstream_auth.openai, SecretPresence::Unset);
    assert_eq!(configuration.upstream_auth.anthropic, SecretPresence::Unset);
    assert!(configuration.global.details.contains("invalid TOML"));

    let mut report = empty_report();
    report.configuration = configuration;
    let rendered = format_human(&report);
    assert!(rendered.contains("Global"));
    assert!(rendered.contains("Resolution ! using fallback layer"));
    assert!(rendered.contains("Agents     codex, claude"));
}

#[test]
fn agent_helper_statuses_cover_configured_target_and_hook_paths() {
    assert_eq!(
        crate::process::command_argv("codex --full-auto"),
        ["codex", "--full-auto"]
    );
    assert_eq!(
        agent_command(CodingAgent::ClaudeCode, &AgentConfigs::default()),
        "claude"
    );
    assert_eq!(
        agent_command_status(Some(std::path::Path::new("/bin/codex")), false, true),
        Status::Warn
    );
    assert_eq!(agent_command_status(None, true, false), Status::Fail);
    assert_eq!(
        combine_status(Status::Pass, Status::Warn, true),
        Status::Warn
    );
    assert_eq!(
        combine_status(Status::Pass, Status::Warn, false),
        Status::Pass
    );

    let agents = AgentConfigs::default();
    assert_eq!(
        hook_status(CodingAgent::ClaudeCode, &agents),
        (Status::Pass, "hooks: injected during run".into())
    );
    assert_eq!(
        hook_status(CodingAgent::Codex, &agents),
        (Status::Pass, "hooks: injected during run".into())
    );
}

#[test]
fn collect_completions_reports_shell_specific_paths() {
    let temp = tempfile::tempdir().unwrap();
    let zsh_completion = temp.path().join(".zfunc/_nemo-relay");
    std::fs::create_dir_all(zsh_completion.parent().unwrap()).unwrap();
    std::fs::write(&zsh_completion, "#compdef nemo-relay\n").unwrap();

    let _env = EnvScope::set(&[("SHELL", Some(std::ffi::OsStr::new("/bin/zsh")))]);
    let checks = collect_completions(Some(temp.path()));
    assert_eq!(checks[0].status, Status::Pass);
    assert!(checks[0].details.contains("_nemo-relay"));

    drop(_env);
    let fish_completion = temp
        .path()
        .join(".config")
        .join("fish")
        .join("completions")
        .join("nemo-relay.fish");
    std::fs::create_dir_all(fish_completion.parent().unwrap()).unwrap();
    std::fs::write(&fish_completion, "complete -c nemo-relay\n").unwrap();
    for xdg_config_home in [None, Some(std::ffi::OsStr::new(""))] {
        let _env = EnvScope::set(&[
            ("SHELL", Some(std::ffi::OsStr::new("/bin/fish"))),
            ("XDG_CONFIG_HOME", xdg_config_home),
        ]);
        let checks = collect_completions(Some(temp.path()));
        assert_eq!(checks[0].status, Status::Pass);
        assert!(
            checks[0]
                .details
                .contains(fish_completion.to_str().unwrap())
        );
    }

    let config_dir = temp.path().join("config");
    let selected_completion = config_dir
        .join("fish")
        .join("completions")
        .join("nemo-relay.fish");
    let _env = EnvScope::set(&[
        ("SHELL", Some(std::ffi::OsStr::new("/bin/fish"))),
        ("XDG_CONFIG_HOME", Some(config_dir.as_os_str())),
    ]);
    let checks = collect_completions(Some(temp.path()));
    assert_eq!(checks[0].status, Status::Info);
    assert!(
        checks[0]
            .details
            .contains(selected_completion.to_str().unwrap())
    );

    std::fs::create_dir_all(selected_completion.parent().unwrap()).unwrap();
    std::fs::write(&selected_completion, "complete -c nemo-relay\n").unwrap();
    for home in [Some(temp.path()), None] {
        let checks = collect_completions(home);
        assert_eq!(checks[0].status, Status::Pass);
        assert!(
            checks[0]
                .details
                .contains(selected_completion.to_str().unwrap())
        );
    }

    drop(_env);
    let _env = EnvScope::set(&[("SHELL", None)]);
    let checks = collect_completions(Some(temp.path()));
    assert_eq!(checks[0].status, Status::Info);
    assert!(checks[0].details.contains("no $SHELL"));
}

#[test]
fn collect_environment_and_completions_cover_missing_home_and_unknown_shell() {
    let _env = EnvScope::set(&[
        ("SHELL", Some(std::ffi::OsStr::new("/opt/bin/elvish"))),
        ("COMSPEC", Some(std::ffi::OsStr::new("C:/opt/bin/elvish"))),
    ]);
    let environment = collect_environment();
    assert_eq!(environment.shell.as_deref(), Some("elvish"));

    let checks = collect_completions(None);
    assert_eq!(checks[0].status, Status::Info);
    assert!(checks[0].details.contains("could not resolve home dir"));

    drop(_env);
    let _env = EnvScope::set(&[("SHELL", Some(std::ffi::OsStr::new("/bin/nu")))]);
    let home = tempfile::tempdir().unwrap();
    let checks = collect_completions(Some(home.path()));
    assert_eq!(checks[0].status, Status::Info);
    assert!(checks[0].details.contains("no known completion path"));
}

#[cfg(unix)]
#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn collect_agents_filters_target_and_records_version() {
    let temp = tempfile::tempdir().unwrap();
    let _cwd = crate::test_support::CwdTestScope::locked();
    let codex = temp.path().join("codex");
    std::fs::write(&codex, "#!/bin/sh\nprintf 'codex-cli 0.150.0\\n'\n").unwrap();
    make_executable(&codex);

    let mut resolved = ResolvedConfig::default();
    resolved.agents.codex.command = Some(codex.to_string_lossy().into_owned());
    let agents = collect_agents(
        Some(CodingAgent::Codex),
        DoctorProbeMode::Offline,
        &resolved,
    )
    .await;

    assert_eq!(agents.len(), 1);
    assert_eq!(agents[0].name, "codex");
    assert_eq!(agents[0].status, Status::Pass);
    assert_eq!(agents[0].path.as_deref(), Some(codex.as_path()));
    assert_eq!(agents[0].version.as_deref(), Some("codex-cli 0.150.0"));
}

#[cfg(unix)]
#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn collect_agents_preserves_wrapper_argv_for_version_validation() {
    let temp = tempfile::tempdir().unwrap();
    let _cwd = crate::test_support::CwdTestScope::locked();
    let wrapper = temp.path().join("npx");
    std::fs::write(
        &wrapper,
        "#!/bin/sh\n[ \"$1\" = codex ] && [ \"$2\" = --version ] || exit 9\nprintf 'codex-cli 0.150.0\\n'\n",
    )
    .unwrap();
    make_executable(&wrapper);

    let mut resolved = ResolvedConfig::default();
    resolved.agents.codex.command = Some(format!("{} codex", wrapper.display()));
    let agents = collect_agents(
        Some(CodingAgent::Codex),
        DoctorProbeMode::Offline,
        &resolved,
    )
    .await;

    assert_eq!(agents[0].status, Status::Pass);
    assert_eq!(agents[0].path.as_deref(), Some(wrapper.as_path()));
    assert_eq!(agents[0].version.as_deref(), Some("codex-cli 0.150.0"));
}

#[cfg(unix)]
#[tokio::test]
#[allow(clippy::await_holding_lock)]
async fn collect_agents_distinguishes_required_and_optional_version_failures() {
    let temp = tempfile::tempdir().unwrap();
    let _cwd = crate::test_support::CwdTestScope::locked();
    let codex = temp.path().join("codex");
    std::fs::write(&codex, "#!/bin/sh\nprintf 'codex-cli 0.1.0\\n'\n").unwrap();
    make_executable(&codex);

    let mut configured = ResolvedConfig::default();
    configured.agents.codex.command = Some(codex.display().to_string());
    let required = collect_agents(
        Some(CodingAgent::Codex),
        DoctorProbeMode::Offline,
        &configured,
    )
    .await;
    assert_eq!(required[0].status, Status::Fail);
    assert!(required[0].annotation.contains("is unsupported"));

    let _environment = EnvScope::set(&[("PATH", Some(temp.path().as_os_str()))]);
    let discovered =
        collect_agents(None, DoctorProbeMode::Offline, &ResolvedConfig::default()).await;
    let optional = discovered
        .iter()
        .find(|agent| agent.name == "codex")
        .unwrap();
    assert_eq!(optional.status, Status::Warn);
    assert!(optional.annotation.contains("is unsupported"));

    std::fs::write(&codex, "#!/bin/sh\nexit 0\n").unwrap();
    make_executable(&codex);
    let required = collect_agents(
        Some(CodingAgent::Codex),
        DoctorProbeMode::Offline,
        &configured,
    )
    .await;
    assert_eq!(required[0].status, Status::Fail);
    assert!(
        required[0]
            .annotation
            .contains("could not determine version")
    );

    let discovered =
        collect_agents(None, DoctorProbeMode::Offline, &ResolvedConfig::default()).await;
    let optional = discovered
        .iter()
        .find(|agent| agent.name == "codex")
        .unwrap();
    assert_eq!(optional.status, Status::Warn);
    assert!(optional.annotation.contains("could not determine version"));
}
#[cfg(unix)]
#[tokio::test]
async fn probe_version_returns_none_for_empty_output_and_spawn_failures() {
    let temp = tempfile::tempdir().unwrap();
    let quiet = temp.path().join("quiet-agent");
    std::fs::write(&quiet, "#!/bin/sh\nexit 0\n").unwrap();
    make_executable(&quiet);
    let failed = temp.path().join("failed-agent");
    std::fs::write(&failed, "#!/bin/sh\nprintf 'codex-cli 99.0.0\\n'\nexit 7\n").unwrap();
    make_executable(&failed);

    assert_eq!(
        probe_version(&[quiet.display().to_string(), "--version".into()]).await,
        None
    );
    assert_eq!(
        probe_version(&[failed.display().to_string(), "--version".into()]).await,
        None
    );
    assert_eq!(
        probe_version(&[
            temp.path().join("missing-agent").display().to_string(),
            "--version".into(),
        ])
        .await,
        None
    );
}

#[test]
fn configuration_and_path_helpers_cover_direct_paths_and_fallbacks() {
    let temp = tempfile::tempdir().unwrap();
    let home = temp.path().join("home");
    std::fs::create_dir_all(&home).unwrap();
    let workspace = temp.path().join("workspace");
    std::fs::create_dir_all(workspace.join(".nemo-relay")).unwrap();
    std::fs::write(
        workspace.join(".nemo-relay").join("config.toml"),
        "[agents.codex]\ncommand = \"codex\"\n",
    )
    .unwrap();
    let _env = EnvScope::set(&[
        ("HOME", Some(home.as_os_str())),
        ("XDG_CONFIG_HOME", None),
        ("PATH", None),
    ]);

    let info = collect_configuration(
        Some(&workspace),
        Some(&home),
        &ResolvedConfig {
            gateway: GatewayConfig {
                openai_auth_header: Some("Bearer openai".into()),
                anthropic_auth_header: None,
                anthropic_api_key: None,
                anthropic_api_key_helper: None,
                ..GatewayConfig::default()
            },
            ..ResolvedConfig::default()
        },
        &GatewayOverrides::default(),
        Check {
            name: "Resolution",
            status: Status::Pass,
            details: "valid".into(),
        },
        vec!["codex".into()],
        &PluginConfigurationDiagnostics {
            sources: vec![],
            error: None,
            resolution: Check {
                name: "Plugin resolution",
                status: Status::Pass,
                details: "valid".into(),
            },
        },
    );
    assert_eq!(info.unsupported_project_files.len(), 1);
    assert!(info.global.path.starts_with(&home));
    assert_eq!(info.configured_agents, vec!["codex".to_string()]);
    assert_eq!(info.upstream_auth.openai, SecretPresence::Configured);
    assert_eq!(info.upstream_auth.anthropic, SecretPresence::Unset);

    assert_eq!(
        crate::process::resolve_executable("definitely-missing"),
        None
    );
    assert_eq!(
        crate::process::resolve_executable("/definitely/missing"),
        None
    );
    let binary = temp
        .path()
        .join(format!("agent-bin{}", std::env::consts::EXE_SUFFIX));
    std::fs::write(&binary, "").unwrap();
    assert_eq!(
        crate::process::resolve_executable(binary.to_str().unwrap()).as_deref(),
        Some(binary.as_path())
    );
}

#[test]
fn upstream_auth_info_reports_openai_env_fallback_as_configured() {
    let _env = EnvScope::set(&[
        ("OPENAI_API_KEY", Some(std::ffi::OsStr::new("sk-openai"))),
        ("ANTHROPIC_API_KEY", None),
    ]);

    let info = UpstreamAuthInfo::from_effective_gateway_auth(&GatewayConfig::default());

    assert_eq!(info.openai, SecretPresence::Configured);
    assert_eq!(info.anthropic, SecretPresence::Unset);
}

#[test]
fn upstream_auth_info_reports_anthropic_env_fallback_as_configured() {
    let _env = EnvScope::set(&[
        ("OPENAI_API_KEY", None),
        (
            "ANTHROPIC_API_KEY",
            Some(std::ffi::OsStr::new("sk-anthropic")),
        ),
    ]);

    let info = UpstreamAuthInfo::from_effective_gateway_auth(&GatewayConfig::default());

    assert_eq!(info.openai, SecretPresence::Unset);
    assert_eq!(info.anthropic, SecretPresence::Configured);
}

#[test]
fn upstream_auth_info_treats_whitespace_env_values_as_unset() {
    let _env = EnvScope::set(&[
        ("OPENAI_API_KEY", Some(std::ffi::OsStr::new("   "))),
        ("ANTHROPIC_API_KEY", Some(std::ffi::OsStr::new("\t  "))),
    ]);

    let info = UpstreamAuthInfo::from_effective_gateway_auth(&GatewayConfig::default());

    assert_eq!(info.openai, SecretPresence::Unset);
    assert_eq!(info.anthropic, SecretPresence::Unset);
}

#[test]
fn doctor_reports_helpers_and_ignored_environment_without_exposing_secrets() {
    let _environment = EnvScope::set(&[
        (
            "OPENAI_API_KEY",
            Some(std::ffi::OsStr::new("secret-openai-environment")),
        ),
        (
            "ANTHROPIC_API_KEY",
            Some(std::ffi::OsStr::new("secret-anthropic-environment")),
        ),
        (
            "ANTHROPIC_AUTH_TOKEN",
            Some(std::ffi::OsStr::new("secret-anthropic-token")),
        ),
        (
            "NEMO_RELAY_OPENAI_AUTH_HEADER",
            Some(std::ffi::OsStr::new("secret-openai-header")),
        ),
        (
            "NEMO_RELAY_ANTHROPIC_AUTH_HEADER",
            Some(std::ffi::OsStr::new("secret-anthropic-header")),
        ),
    ]);
    let helper = crate::upstream_auth::ApiKeyHelper {
        command: "secret-missing-helper-command".into(),
        args: vec!["secret-helper-argument".into()],
        timeout_ms: 2500,
        cache_ttl_ms: 0,
        cache: Default::default(),
        auth_scheme: None,
    };
    let mut report = empty_report();
    report.configuration.upstream_auth =
        UpstreamAuthInfo::from_effective_gateway_auth(&GatewayConfig {
            openai_api_key_helper: Some(helper.clone()),
            anthropic_api_key_helper: Some(helper),
            ..GatewayConfig::default()
        });
    let checks = &report.configuration.upstream_auth.checks;
    assert_eq!(checks.len(), 2);
    assert!(checks.iter().all(|check| check.status == Status::Warn));
    assert!(checks[0].details.contains("Authentication: bearer"));
    assert!(checks[1].details.contains("Authentication: x-api-key"));
    let human = format_human(&report);
    let json = format_json(&report).unwrap();
    for output in [&human, &json] {
        assert!(output.contains("API key helper configured"));
        assert!(output.contains("Doctor does not run the helper or check its token"));
        assert!(output.contains("2500 ms"));
        for name in [
            "OPENAI_API_KEY",
            "ANTHROPIC_API_KEY",
            "ANTHROPIC_AUTH_TOKEN",
            "NEMO_RELAY_OPENAI_AUTH_HEADER",
            "NEMO_RELAY_ANTHROPIC_AUTH_HEADER",
        ] {
            assert!(output.contains(name));
        }
        assert!(!output.contains("secret-"));
    }
    assert!(human.contains("warnings"));
    assert_eq!(exit_code(&report), 0);
    let json: Value = serde_json::from_str(&json).unwrap();
    assert_eq!(
        json["configuration"]["upstream_auth"]["openai"],
        "configured"
    );
    assert_eq!(
        json["configuration"]["upstream_auth"]["checks"][0]["status"],
        "warn"
    );
}

#[test]
fn doctor_reports_static_keys_custom_headers_and_helper_without_environment_warnings() {
    let _environment = EnvScope::set(&[
        ("OPENAI_API_KEY", None),
        ("ANTHROPIC_API_KEY", None),
        ("ANTHROPIC_AUTH_TOKEN", None),
    ]);
    let mut config = GatewayConfig {
        openai_api_key: Some("secret-static-key".into()),
        anthropic_auth_header: Some("Bearer secret-custom-header".into()),
        ..GatewayConfig::default()
    };
    let info = UpstreamAuthInfo::from_effective_gateway_auth(&config);
    assert!(info.checks[0].details.contains("Static API key configured"));
    assert!(
        info.checks[1]
            .details
            .contains("Custom authorization header configured")
    );
    assert!(!serde_json::to_string(&info).unwrap().contains("secret-"));
    config.anthropic_auth_header = None;
    config.anthropic_api_key_helper = Some(crate::upstream_auth::ApiKeyHelper {
        command: "helper-that-is-not-executed".into(),
        args: vec![],
        timeout_ms: 10000,
        cache_ttl_ms: 0,
        cache: Default::default(),
        auth_scheme: Some(crate::upstream_auth::AuthScheme::Bearer),
    });
    let info = UpstreamAuthInfo::from_effective_gateway_auth(&config);
    assert_eq!(info.checks[1].status, Status::Info);
    assert!(info.checks[1].details.contains("Authentication: bearer"));
    assert!(!info.checks[1].details.contains("Ignored environment"));
}

#[test]
fn format_human_reports_discovered_dynamic_plugins_in_configuration() {
    let mut report = empty_report();
    report.configuration.dynamic_plugins = vec![
        DynamicPluginReferenceInfo {
            plugin_id: "acme.worker".into(),
            manifest_ref: "/tmp/plugins/acme/relay-plugin.toml".into(),
            source: PathBuf::from("/tmp/plugins.toml"),
            host_config_status: DynamicPluginHostConfigStatus::Present,
        },
        DynamicPluginReferenceInfo {
            plugin_id: "acme.native".into(),
            manifest_ref: "/tmp/plugins/native/relay-plugin.toml".into(),
            source: PathBuf::from("/tmp/plugins.toml"),
            host_config_status: DynamicPluginHostConfigStatus::Absent,
        },
    ];

    let rendered = format_human(&report);

    assert!(rendered.contains("Dynamic"));
    assert!(rendered.contains("acme.worker (/tmp/plugins/acme/relay-plugin.toml); host config"));
    assert!(rendered.contains("acme.native (/tmp/plugins/native/relay-plugin.toml)"));
    assert!(rendered.contains("acme.worker resolved from /tmp/plugins/acme/relay-plugin.toml"));
    assert!(
        rendered
            .contains("acme.native discovered via host config only; not enabled by config alone")
    );
    assert!(rendered.contains("not enabled by config alone"));
}

#[test]
fn observability_component_helpers_cover_disabled_and_default_paths() {
    let plugin = serde_json::json!({
        "version": 1,
        "components": [{
            "kind": OBSERVABILITY_PLUGIN_KIND,
            "enabled": true,
            "config": {
                "version": 4,
                "atof": { "enabled": true },
                "opentelemetry": {
                    "enabled": true,
                    "endpoints": [{
                        "type": "openinference",
                        "endpoint": "http://127.0.0.1:1"
                    }]
                }
            }
        }]
    });
    let config = observability_component_config(&plugin).unwrap();
    assert!(section_enabled(config, "atof"));
    assert_eq!(section_output_directory(config, "atof"), None);
    assert_eq!(
        config["opentelemetry"]["endpoints"][0]["endpoint"],
        "http://127.0.0.1:1"
    );
    assert!(
        observability_component_config(&serde_json::json!({
            "components": [{ "kind": "other", "config": {} }]
        }))
        .is_none()
    );
    assert!(observability_file_exporter_check(config, "missing").is_none());
    let default_dir = observability_file_exporter_check(config, "atof").unwrap();
    assert_eq!(default_dir.status, Status::Info);
    assert!(default_dir.details.contains("runtime default"));
}

#[tokio::test]
async fn opentelemetry_doctor_uses_tcp_probe_for_grpc_endpoints() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let accept = std::thread::spawn(move || {
        let _ = accept_bounded(&listener);
    });
    let config = serde_json::json!({
        "opentelemetry": {
            "enabled": true,
            "endpoints": [{
                "type": "gen_ai",
                "transport": "grpc",
                "endpoint": endpoint
            }]
        }
    });

    let checks = live_observability_http_exporter_checks(&config).await;

    assert_eq!(checks.len(), 1);
    assert_eq!(checks[0].status, Status::Pass);
    assert!(
        checks[0]
            .details
            .contains("live gRPC reachability probe connected to the TCP port")
    );
    assert!(checks[0].details.contains("OTLP handshake not verified"));
    assert!(checks[0].details.contains("endpoints[0] (gen_ai)"));
    accept.join().unwrap();
}

#[tokio::test]
async fn opentelemetry_doctor_resolves_bare_http_endpoints_and_warns_on_missing_routes() {
    assert!(
        live_observability_http_exporter_checks(&serde_json::json!({
            "opentelemetry": {"enabled": true, "endpoints": "not-a-list"}
        }))
        .await
        .is_empty()
    );

    let missing = live_observability_http_exporter_checks(&serde_json::json!({
        "opentelemetry": {
            "enabled": true,
            "endpoints": [{"type": "openinference"}]
        }
    }))
    .await;
    assert_eq!(missing.len(), 1);
    assert_eq!(missing[0].status, Status::Fail);
    assert!(missing[0].details.contains("endpoint is required"));

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let accept = std::thread::spawn(move || {
        let mut stream = accept_bounded(&listener);
        let _ = read_headers(&mut stream);
        stream
            .write_all(b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\n\r\n")
            .unwrap();
    });
    let checks = live_observability_http_exporter_checks(&serde_json::json!({
        "opentelemetry": {
            "enabled": true,
            "endpoints": [{"type": "full", "endpoint": endpoint}]
        }
    }))
    .await;
    assert_eq!(checks[0].status, Status::Pass);
    assert!(checks[0].details.contains("endpoints[0] (full)"));
    assert!(
        checks[0]
            .details
            .contains("/v1/traces (live HTTP reachability probe returned HTTP 405)")
    );
    accept.join().unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}/", listener.local_addr().unwrap());
    let accept = std::thread::spawn(move || {
        let mut stream = accept_bounded(&listener);
        let request = read_headers(&mut stream);
        stream
            .write_all(b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\n\r\n")
            .unwrap();
        request
    });
    let checks = live_observability_http_exporter_checks(&serde_json::json!({
        "opentelemetry": {
            "enabled": true,
            "endpoints": [{"type": "full", "endpoint": endpoint}]
        }
    }))
    .await;
    assert_eq!(checks[0].status, Status::Pass);
    assert!(
        checks[0]
            .details
            .contains("/ (live HTTP reachability probe returned HTTP 405)")
    );
    let request = accept.join().unwrap();
    assert!(request.starts_with("GET / HTTP/1.1"));

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let endpoint = format!("http://{}/wrong", listener.local_addr().unwrap());
    let accept = std::thread::spawn(move || {
        let mut stream = accept_bounded(&listener);
        let _ = read_headers(&mut stream);
        stream
            .write_all(b"HTTP/1.1 404 Not Found\r\nContent-Length: 0\r\n\r\n")
            .unwrap();
    });
    let checks = live_observability_http_exporter_checks(&serde_json::json!({
        "opentelemetry": {
            "enabled": true,
            "endpoints": [{"type": "full", "endpoint": endpoint}]
        }
    }))
    .await;
    assert_eq!(checks[0].status, Status::Warn);
    assert!(
        checks[0]
            .details
            .contains("/wrong (live HTTP reachability probe returned HTTP 404)")
    );
    accept.join().unwrap();
}

#[tokio::test]
async fn opentelemetry_doctor_skips_live_network_probes_offline() {
    let checks = offline_observability_http_exporter_checks(&serde_json::json!({
        "opentelemetry": {
            "enabled": true,
            "endpoints": [
                {
                    "type": "gen_ai",
                    "transport": "grpc",
                    "endpoint": "http://127.0.0.1:4317"
                },
                {
                    "type": "openinference",
                    "endpoint": "http://127.0.0.1:4318"
                }
            ]
        }
    }))
    .await;

    assert_eq!(checks.len(), 2);
    assert!(checks.iter().all(|check| check.status == Status::Info));
    assert!(
        checks[0]
            .details
            .contains("endpoints[0] (gen_ai): live network probe skipped (--offline)")
    );
    assert!(
        checks[1]
            .details
            .contains("endpoints[1] (openinference): live network probe skipped (--offline)")
    );
}

#[tokio::test]
async fn opentelemetry_doctor_offline_still_rejects_malformed_endpoints() {
    let checks = offline_observability_http_exporter_checks(&serde_json::json!({
        "opentelemetry": {
            "enabled": true,
            "endpoints": [
                {
                    "type": "gen_ai",
                    "transport": "grpc",
                    "endpoint": "http://:4317"
                },
                {
                    "type": "full",
                    "endpoint": "http://:4318"
                }
            ]
        }
    }))
    .await;

    assert_eq!(checks.len(), 2);
    assert!(checks[0].details.starts_with("endpoints[0] (gen_ai): "));
    assert!(checks[0].details.contains("gRPC endpoint"));
    assert!(checks[1].details.starts_with("endpoints[1] (full): "));
    assert!(checks[1].details.contains("OTLP HTTP endpoint"));
    assert!(checks.iter().all(|check| check.status == Status::Fail));
}

#[tokio::test]
async fn opentelemetry_doctor_offline_rejects_unsupported_endpoint_schemes() {
    let checks = offline_observability_http_exporter_checks(&serde_json::json!({
        "opentelemetry": {
            "enabled": true,
            "endpoints": [
                {
                    "type": "gen_ai",
                    "transport": "grpc",
                    "endpoint": "ftp://collector.example:4317"
                },
                {
                    "type": "full",
                    "endpoint": "file:///tmp/collector"
                }
            ]
        }
    }))
    .await;

    assert_eq!(checks.len(), 2);
    assert_eq!(checks[0].status, Status::Fail);
    assert_eq!(checks[1].status, Status::Fail);
    assert!(
        checks[0]
            .details
            .contains("gRPC endpoint must use http:// or https://")
    );
    assert!(
        checks[1]
            .details
            .contains("OTLP HTTP endpoint must use http:// or https://")
    );
}

#[test]
fn atof_file_checks_preserve_configured_sink_indices() {
    let config = serde_json::json!({
        "atof": {
            "enabled": true,
            "sinks": [
                {"type": "stream", "url": "http://127.0.0.1/events"},
                {"type": "file"}
            ]
        }
    });

    let checks = observability_atof_file_checks(&config);
    assert_eq!(checks.len(), 1);
    assert!(checks[0].details.starts_with("sinks[1]"));
}

#[test]
fn check_directory_reports_pass_warn_and_fail() {
    let temp = tempfile::tempdir().unwrap();
    let pass = check_directory("ATOF dir", temp.path());
    assert_eq!(pass.status, Status::Pass);

    let missing = check_directory("ATOF dir", &temp.path().join("missing"));
    assert_eq!(missing.status, Status::Warn);

    let file = temp.path().join("file");
    std::fs::write(&file, "").unwrap();
    let fail = check_directory("ATOF dir", &file);
    assert_eq!(fail.status, Status::Fail);
}

#[tokio::test]
async fn collect_observability_warns_for_missing_atif_dir_without_creating_it() {
    let temp = tempfile::tempdir().unwrap();
    let missing = temp.path().join("missing-atif");
    let gateway = GatewayConfig {
        plugin_config: Some(serde_json::json!({
            "version": 1,
            "components": [{
                "kind": "observability",
                "enabled": true,
                "config": {
                    "version": 1,
                    "atif": {
                        "enabled": true,
                        "output_directory": missing
                    }
                }
            }]
        })),
        ..GatewayConfig::default()
    };

    let checks = collect_live_observability(&gateway).await;

    let atif_check = checks
        .iter()
        .find(|check| check.name == "ATIF dir")
        .expect("ATIF directory check");
    assert_eq!(atif_check.status, Status::Warn);
    assert!(!missing.exists());
}

#[tokio::test]
async fn collect_observability_registers_adaptive_before_validation() {
    let gateway = GatewayConfig {
        plugin_config: Some(serde_json::json!({
            "version": 1,
            "components": [
                {
                    "kind": "observability",
                    "enabled": true,
                    "config": { "version": 1 }
                },
                {
                    "kind": "adaptive",
                    "enabled": false,
                    "config": {
                        "policy": {
                            "unknown_component": "warn",
                            "unknown_field": "warn",
                            "unsupported_value": "error"
                        }
                    }
                }
            ]
        })),
        ..GatewayConfig::default()
    };

    let checks = collect_live_observability(&gateway).await;

    assert!(
        !checks.iter().any(|check| check
            .details
            .contains("plugin component kind 'adaptive' is unsupported")),
        "doctor should register adaptive before plugin validation: {checks:?}"
    );
}

#[tokio::test]
async fn collect_observability_registers_pii_redaction_before_validation() {
    let gateway = GatewayConfig {
        plugin_config: Some(serde_json::json!({
            "version": 1,
            "components": [
                {
                    "kind": "observability",
                    "enabled": true,
                    "config": { "version": 1 }
                },
                {
                    "kind": "pii_redaction",
                    "enabled": false,
                    "config": {
                        "version": 1,
                        "mode": "builtin",
                        "policy": {
                            "unknown_component": "warn",
                            "unknown_field": "warn",
                            "unsupported_value": "error"
                        },
                        "builtin": {
                            "action": "remove"
                        }
                    }
                }
            ]
        })),
        ..GatewayConfig::default()
    };

    let checks = collect_live_observability(&gateway).await;

    assert!(
        !checks.iter().any(|check| check
            .details
            .contains("plugin component kind 'pii_redaction' is unsupported")),
        "doctor should register pii_redaction before plugin validation: {checks:?}"
    );
}

/// Reject invalid PII settings without reporting an effective privacy policy.
#[tokio::test]
async fn collect_observability_reports_invalid_pii_redaction_config() {
    let gateway = GatewayConfig {
        plugin_config: Some(serde_json::json!({
            "version": 1,
            "components": [
                {
                    "kind": "pii_redaction",
                    "enabled": true,
                    "config": {
                        "version": 2,
                        "mode": "builtin",
                        "builtin": {
                            "action": "remove"
                        }
                    }
                }
            ]
        })),
        ..GatewayConfig::default()
    };

    let checks = collect_live_observability(&gateway).await;

    let diagnostic = checks
        .iter()
        .find(|check| check.name == "Plugin diagnostic")
        .expect("plugin diagnostic check");
    assert_eq!(diagnostic.status, Status::Fail);
    assert!(diagnostic.details.contains("unsupported_config_version"));
    let pii = checks
        .iter()
        .find(|check| check.name == "PII redaction")
        .unwrap();
    assert_eq!(pii.status, Status::Fail);
    assert!(pii.details.contains("effective policy unavailable"));
}

#[tokio::test]
async fn collect_observability_probes_atof_streaming_endpoint() {
    let (url, body, server_thread) = start_doctor_http_capture_server();
    let gateway = GatewayConfig {
        plugin_config: Some(serde_json::json!({
            "version": 1,
            "components": [{
                "kind": "observability",
                "enabled": true,
                "config": {
                    "version": 4,
                    "atof": {
                        "enabled": true,
                        "sinks": [{
                            "type": "stream",
                            "url": url,
                            "transport": "http_post",
                            "headers": {"X-Test": "doctor"}
                        }]
                    }
                }
            }]
        })),
        ..GatewayConfig::default()
    };

    let checks = collect_live_observability(&gateway).await;
    let body = tokio::time::timeout(std::time::Duration::from_secs(2), async {
        loop {
            let captured = body.lock().unwrap().clone();
            if captured.contains("\"kind\":\"mark\"")
                && captured.contains("\"name\":\"nemo_relay.doctor.atof_probe\"")
            {
                break captured;
            }
            tokio::time::sleep(std::time::Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("doctor probe body should be captured");

    let endpoint = checks
        .iter()
        .find(|check| check.name == "ATOF stream sink")
        .expect("ATOF stream sink check");
    assert_eq!(endpoint.status, Status::Pass);
    assert!(body.contains("\"kind\":\"mark\""));
    assert!(body.contains("\"name\":\"nemo_relay.doctor.atof_probe\""));
    server_thread.join().unwrap();
}

#[tokio::test]
async fn collect_observability_covers_absent_invalid_and_componentless_configs() {
    let absent = collect_live_observability(&GatewayConfig::default()).await;
    assert_eq!(absent[0].status, Status::Info);
    assert_eq!(absent[0].details, "no static plugin components configured");

    let invalid = collect_live_observability(&GatewayConfig {
        plugin_config: Some(serde_json::json!({"version": "bad"})),
        ..GatewayConfig::default()
    })
    .await;
    assert_eq!(invalid[0].status, Status::Fail);
    assert!(invalid[0].details.contains("invalid plugin config"));

    for config in [
        json!({"version": 1}),
        json!({"version": 1, "components": []}),
    ] {
        let no_observability = collect_live_observability(&GatewayConfig {
            plugin_config: Some(config),
            ..GatewayConfig::default()
        })
        .await;
        let validation = no_observability
            .iter()
            .filter(|check| check.name == "Plugin validation")
            .collect::<Vec<_>>();
        assert_eq!(validation.len(), 1);
        assert_eq!(validation[0].status, absent[0].status);
        assert_eq!(validation[0].details, absent[0].details);
        assert!(
            no_observability
                .iter()
                .any(|check| check.name == "Observability plugin"
                    && check.details.contains("component not configured"))
        );
        assert!(
            no_observability
                .iter()
                .any(|check| check.name == "Model pricing"
                    && check.details.contains("not configured"))
        );
        assert!(
            no_observability
                .iter()
                .any(|check| check.name == "PII redaction")
        );
    }
}

#[tokio::test]
async fn collect_observability_rejects_websocket_endpoint_http_scheme() {
    let gateway = GatewayConfig {
        plugin_config: Some(serde_json::json!({
            "version": 1,
            "components": [{
                "kind": "observability",
                "enabled": true,
                "config": {
                    "version": 4,
                    "atof": {
                        "enabled": true,
                        "sinks": [{
                            "type": "stream",
                            "url": "http://localhost:9/events",
                            "transport": "websocket"
                        }]
                    }
                }
            }]
        })),
        ..GatewayConfig::default()
    };

    let checks = collect_live_observability(&gateway).await;

    let endpoint = checks
        .iter()
        .find(|check| check.name == "ATOF stream sink")
        .expect("ATOF stream sink check");
    assert_eq!(endpoint.status, Status::Fail);
    assert!(endpoint.details.contains("invalid scheme"));
    assert!(endpoint.details.contains("must be ws or wss"));
}

#[tokio::test]
async fn atof_endpoint_validation_rejects_missing_url_headers_timeout_and_transport() {
    let missing_url = probe_atof_endpoint(0, &serde_json::json!({})).await;
    assert_eq!(missing_url.status, Status::Fail);
    assert!(missing_url.details.contains("missing url"));

    let timeout_zero = probe_atof_endpoint(
        1,
        &serde_json::json!({
            "url": "http://127.0.0.1:1/events",
            "timeout_millis": 0
        }),
    )
    .await;
    assert_eq!(timeout_zero.status, Status::Fail);
    assert!(timeout_zero.details.contains("timeout_millis"));

    let bad_headers = probe_atof_endpoint(
        2,
        &serde_json::json!({
            "url": "http://127.0.0.1:1/events",
            "headers": []
        }),
    )
    .await;
    assert_eq!(bad_headers.status, Status::Fail);
    assert!(bad_headers.details.contains("headers must be an object"));

    let non_string_header = probe_atof_endpoint(
        3,
        &serde_json::json!({
            "url": "http://127.0.0.1:1/events",
            "headers": {"x-test": 1}
        }),
    )
    .await;
    assert_eq!(non_string_header.status, Status::Fail);
    assert!(
        non_string_header
            .details
            .contains("headers.x-test must be a string")
    );

    let blank_static_header = probe_atof_endpoint(
        4,
        &serde_json::json!({
            "url": "http://127.0.0.1:1/events",
            "headers": {"x-test": "   "}
        }),
    )
    .await;
    assert_eq!(blank_static_header.status, Status::Fail);
    assert!(
        blank_static_header
            .details
            .contains("headers.x-test must not be blank")
    );

    let _env = EnvScope::set(&[(
        "NEMO_RELAY_INVALID_ATOF_HEADER",
        Some(std::ffi::OsStr::new("bad\nvalue")),
    )]);
    let invalid_header_env = probe_atof_endpoint(
        5,
        &serde_json::json!({
            "url": "http://127.0.0.1:1/events",
            "header_env": {"x-test": "NEMO_RELAY_INVALID_ATOF_HEADER"}
        }),
    )
    .await;
    assert_eq!(invalid_header_env.status, Status::Fail);
    assert!(
        invalid_header_env
            .details
            .contains("header_env.x-test invalid")
    );

    let mixed_case_duplicate = probe_atof_endpoint(
        6,
        &serde_json::json!({
            "url": "http://127.0.0.1:1/events",
            "headers": {"Authorization": "Bearer literal"},
            "header_env": {"authorization": "PATH"}
        }),
    )
    .await;
    assert_eq!(mixed_case_duplicate.status, Status::Fail);
    assert!(
        mixed_case_duplicate
            .details
            .contains("cannot appear in both headers and header_env")
    );

    let duplicate_static_header = probe_atof_endpoint(
        7,
        &serde_json::json!({
            "url": "http://127.0.0.1:1/events",
            "headers": {
                "Authorization": "Bearer a",
                "authorization": "Bearer b"
            }
        }),
    )
    .await;
    assert_eq!(duplicate_static_header.status, Status::Fail);
    assert!(
        duplicate_static_header
            .details
            .contains("appears more than once")
    );

    let unsupported = probe_atof_endpoint(
        8,
        &serde_json::json!({
            "url": "http://127.0.0.1:1/events",
            "transport": "grpc"
        }),
    )
    .await;
    assert_eq!(unsupported.status, Status::Fail);
    assert!(unsupported.details.contains("unsupported transport"));
}

#[tokio::test]
async fn atof_endpoint_offline_skips_live_network_probe_after_validation() {
    let skipped = offline_atof_endpoint(
        0,
        &serde_json::json!({
            "url": "http://127.0.0.1:1/events",
            "transport": "http_post"
        }),
    )
    .await;

    assert_eq!(skipped.status, Status::Info);
    assert_eq!(
        skipped.details,
        "sinks[0] http_post http://127.0.0.1:1/events: live network probe skipped (--offline)"
    );
}

#[tokio::test]
async fn atof_endpoint_offline_still_rejects_invalid_transport_and_scheme() {
    let invalid_websocket = offline_atof_endpoint(
        0,
        &serde_json::json!({
            "url": "http://127.0.0.1:1/events",
            "transport": "websocket"
        }),
    )
    .await;
    assert_eq!(invalid_websocket.status, Status::Fail);
    assert!(
        invalid_websocket
            .details
            .contains("invalid scheme (must be ws or wss)")
    );

    let unsupported_transport = offline_atof_endpoint(
        1,
        &serde_json::json!({
            "url": "http://127.0.0.1:1/events",
            "transport": "udp"
        }),
    )
    .await;
    assert_eq!(unsupported_transport.status, Status::Fail);
    assert!(
        unsupported_transport
            .details
            .contains("unsupported transport")
    );

    let blank_static_header = offline_atof_endpoint(
        2,
        &serde_json::json!({
            "url": "http://127.0.0.1:1/events",
            "headers": {"x-test": "   "}
        }),
    )
    .await;
    assert_eq!(blank_static_header.status, Status::Fail);
    assert!(
        blank_static_header
            .details
            .contains("headers.x-test must not be blank")
    );

    let duplicate_static_header = offline_atof_endpoint(
        3,
        &serde_json::json!({
            "url": "http://127.0.0.1:1/events",
            "headers": {
                "Authorization": "Bearer a",
                "authorization": "Bearer b"
            }
        }),
    )
    .await;
    assert_eq!(duplicate_static_header.status, Status::Fail);
    assert!(
        duplicate_static_header
            .details
            .contains("appears more than once")
    );
}

#[tokio::test]
async fn atof_http_and_websocket_probes_report_failure_branches() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let handle = std::thread::spawn(move || {
        let mut stream = accept_bounded(&listener);
        let mut buf = [0_u8; 1024];
        let _ = stream.read(&mut buf).unwrap();
        stream
            .write_all(b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n")
            .unwrap();
    });

    let failed_http = probe_atof_http_post(
        &url,
        Vec::new(),
        doctor_atof_probe_payload().unwrap(),
        std::time::Duration::from_secs(2),
        5,
    )
    .await;
    assert_eq!(failed_http.status, Status::Fail);
    assert!(failed_http.details.contains("HTTP 500"));
    handle.join().unwrap();

    let bad_header_name = probe_atof_websocket(
        "ws://127.0.0.1:1/events",
        vec![("bad header".to_string(), "value".to_string())],
        "{}".to_string(),
        std::time::Duration::from_millis(10),
        6,
    )
    .await;
    assert_eq!(bad_header_name.status, Status::Fail);

    let bad_header_value = probe_atof_websocket(
        "ws://127.0.0.1:1/events",
        vec![("x-test".to_string(), "bad\r\nvalue".to_string())],
        "{}".to_string(),
        std::time::Duration::from_millis(10),
        7,
    )
    .await;
    assert_eq!(bad_header_value.status, Status::Fail);

    let bad_websocket_url = probe_atof_websocket(
        "ws://[",
        Vec::new(),
        "{}".to_string(),
        std::time::Duration::from_millis(10),
        8,
    )
    .await;
    assert_eq!(bad_websocket_url.status, Status::Fail);
}

#[tokio::test]
async fn atof_http_and_websocket_timeout_errors_are_reported() {
    let http_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let http_url = format!("http://{}", http_listener.local_addr().unwrap());
    let http_handle = std::thread::spawn(move || {
        let _stream = accept_bounded(&http_listener);
        std::thread::sleep(std::time::Duration::from_millis(75));
    });

    let http_timeout = probe_atof_http_post(
        &http_url,
        Vec::new(),
        doctor_atof_probe_payload().unwrap(),
        std::time::Duration::from_millis(10),
        9,
    )
    .await;
    assert_eq!(http_timeout.status, Status::Fail);
    assert!(http_timeout.details.contains("http_post"));
    assert!(
        http_timeout
            .details
            .to_ascii_lowercase()
            .contains("timeout")
            || http_timeout
                .details
                .to_ascii_lowercase()
                .contains("timed out")
            || http_timeout.details.contains("error sending request"),
        "timeout detail was: {}",
        http_timeout.details
    );
    http_handle.join().unwrap();

    let ws_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let ws_url = format!("ws://{}", ws_listener.local_addr().unwrap());
    let ws_handle = std::thread::spawn(move || {
        let _stream = accept_bounded(&ws_listener);
        std::thread::sleep(std::time::Duration::from_millis(75));
    });
    let websocket_timeout = probe_atof_websocket(
        &ws_url,
        Vec::new(),
        "{}".to_string(),
        std::time::Duration::from_millis(10),
        10,
    )
    .await;
    assert_eq!(websocket_timeout.status, Status::Fail);
    assert!(websocket_timeout.details.contains("timed out"));
    ws_handle.join().unwrap();
}

#[tokio::test]
async fn otlp_http_probe_warns_on_http_errors() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let handle = std::thread::spawn(move || {
        let mut stream = accept_bounded(&listener);
        let mut buf = [0_u8; 1024];
        let _ = stream.read(&mut buf).unwrap();
        stream
            .write_all(b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\n\r\n")
            .unwrap();
    });

    let check = probe_otlp_http_named("OpenTelemetry endpoint", &url).await;
    assert_eq!(check.status, Status::Warn);
    assert!(check.details.contains("HTTP 500"));
    handle.join().unwrap();
}

#[tokio::test]
async fn otlp_http_probe_passes_success_method_not_allowed_and_ndjson_upload_success() {
    let success_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let success_url = format!("http://{}", success_listener.local_addr().unwrap());
    let success_handle = std::thread::spawn(move || {
        let mut stream = accept_bounded(&success_listener);
        let mut buf = [0_u8; 1024];
        let _ = stream.read(&mut buf).unwrap();
        stream
            .write_all(b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\n\r\n")
            .unwrap();
    });
    let check = probe_otlp_http_named("OpenTelemetry endpoint", &success_url).await;
    assert_eq!(check.status, Status::Pass);
    success_handle.join().unwrap();

    let method_listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let method_url = format!("http://{}", method_listener.local_addr().unwrap());
    let method_handle = std::thread::spawn(move || {
        let mut stream = accept_bounded(&method_listener);
        let mut buf = [0_u8; 1024];
        let _ = stream.read(&mut buf).unwrap();
        stream
            .write_all(b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\n\r\n")
            .unwrap();
    });
    let check = probe_otlp_http_named("OpenTelemetry endpoint", &method_url).await;
    assert_eq!(check.status, Status::Pass);
    assert!(check.details.contains("HTTP 405"));
    method_handle.join().unwrap();

    let (url, body, server_thread) = start_doctor_http_capture_server();
    let check = probe_atof_ndjson(
        &url,
        Vec::new(),
        doctor_atof_probe_payload().unwrap(),
        std::time::Duration::from_secs(2),
        11,
    )
    .await;
    assert_eq!(check.status, Status::Pass);
    assert!(
        body.lock()
            .unwrap()
            .contains("nemo_relay.doctor.atof_probe")
    );
    server_thread.join().unwrap();
}

#[tokio::test]
async fn collect_observability_validates_pricing_file_source() {
    let temp = tempfile::tempdir().unwrap();
    let catalog = temp.path().join("pricing.json");
    std::fs::write(
        &catalog,
        serde_json::json!({
            "version": 1,
            "entries": [{
                "provider": "openai",
                "model_id": "gpt-test",
                "currency": "USD",
                "unit": "per_token",
                "rates": {
                    "input_per_million": 1.0,
                    "output_per_million": 2.0
                },
                "prompt_cache": {
                    "read_accounting": "separate"
                },
                "pricing_as_of": "2026-06-06",
                "pricing_source": "test"
            }]
        })
        .to_string(),
    )
    .unwrap();
    let gateway = GatewayConfig {
        plugin_config: Some(serde_json::json!({
            "version": 1,
            "components": [{
                "kind": "pricing",
                "config": {
                    "sources": [{
                        "type": "file",
                        "path": catalog
                    }]
                }
            }]
        })),
        ..GatewayConfig::default()
    };

    let checks = collect_live_observability(&gateway).await;

    let pricing = checks
        .iter()
        .find(|check| check.name == "Model pricing source")
        .expect("model pricing source check");
    assert_eq!(pricing.status, Status::Pass);
    assert!(pricing.details.contains("valid (1 entries)"));
}

#[tokio::test]
async fn collect_observability_fails_for_missing_pricing_file_source() {
    let missing = tempfile::tempdir()
        .unwrap()
        .path()
        .join("missing-pricing.json");
    let gateway = GatewayConfig {
        plugin_config: Some(serde_json::json!({
            "version": 1,
            "components": [{
                "kind": "pricing",
                "config": {
                    "sources": [{
                        "type": "file",
                        "path": missing
                    }]
                }
            }]
        })),
        ..GatewayConfig::default()
    };

    let checks = collect_live_observability(&gateway).await;

    let pricing = checks
        .iter()
        .find(|check| check.name == "Model pricing source")
        .expect("model pricing source check");
    assert_eq!(pricing.status, Status::Fail);
    assert!(pricing.details.contains("unreadable"));
}

#[tokio::test]
async fn collect_observability_reports_pricing_disabled_empty_inline_and_invalid_catalogs() {
    let disabled_config: PluginConfig = serde_json::from_value(serde_json::json!({
        "version": 1,
        "components": [{
            "kind": "pricing",
            "enabled": false,
            "config": {}
        }]
    }))
    .unwrap();
    let mut checks = Vec::new();
    collect_pricing_component_checks(&mut checks, &disabled_config);
    assert_eq!(checks[0].status, Status::Info);
    assert!(checks[0].details.contains("disabled"));

    let empty_config: PluginConfig = serde_json::from_value(serde_json::json!({
        "version": 1,
        "components": [{
            "kind": "pricing",
            "config": {"sources": []}
        }]
    }))
    .unwrap();
    let mut checks = Vec::new();
    collect_pricing_component_checks(&mut checks, &empty_config);
    assert_eq!(checks[0].status, Status::Info);
    assert!(checks[0].details.contains("no sources"));

    let inline_config: PluginConfig = serde_json::from_value(serde_json::json!({
        "version": 1,
        "components": [{
            "kind": "pricing",
            "config": {
                "sources": [{
                    "type": "inline",
                    "catalog": {
                        "version": 1,
                        "entries": [{
                            "provider": "test",
                            "model_id": "model-a",
                            "rates": {"input_per_million": 1.0, "output_per_million": 2.0},
                            "prompt_cache": {"read_accounting": "separate"},
                            "pricing_as_of": "2026-06-06",
                            "pricing_source": "unit"
                        }]
                    }
                }]
            }
        }]
    }))
    .unwrap();
    let mut checks = Vec::new();
    collect_pricing_component_checks(&mut checks, &inline_config);
    assert_eq!(checks[0].status, Status::Pass);
    assert!(checks[0].details.contains("inline:0 valid (1 entries)"));

    let invalid_inline: PricingSourceConfig = serde_json::from_value(serde_json::json!({
        "type": "inline",
        "catalog": {"version": 2, "entries": []}
    }))
    .unwrap();
    let invalid_check = pricing_source_check(0, &invalid_inline);
    assert_eq!(invalid_check.status, Status::Fail);
    assert!(invalid_check.details.contains("inline:0 invalid catalog"));

    let temp = tempfile::tempdir().unwrap();
    let invalid = temp.path().join("pricing.json");
    std::fs::write(&invalid, r#"{"version":1,"entries":[{"bad":true}]}"#).unwrap();
    let invalid_check = pricing_source_check(9, &PricingSourceConfig::File { path: invalid });
    assert_eq!(invalid_check.status, Status::Fail);
    assert!(invalid_check.details.contains("invalid catalog"));
}

#[cfg(unix)]
fn make_executable(path: &std::path::Path) {
    use std::os::unix::fs::PermissionsExt;
    let mut permissions = std::fs::metadata(path).unwrap().permissions();
    permissions.set_mode(0o755);
    std::fs::set_permissions(path, permissions).unwrap();
}

#[test]
fn format_agents_human_lists_supported_and_separates_detected() {
    let agents = vec![
        AgentInfo {
            name: "claude",
            status: Status::Pass,
            configured: true,
            command: "claude".into(),
            path: Some(PathBuf::from("/opt/homebrew/bin/claude")),
            version: Some("2.1.4".into()),
            annotation: "hooks: injected during run".into(),
            checks: Vec::new(),
        },
        AgentInfo {
            name: "codex",
            status: Status::Info,
            configured: false,
            command: "codex".into(),
            path: None,
            version: None,
            annotation: "not configured".into(),
            checks: Vec::new(),
        },
    ];
    let rendered = format_agents_human(&agents);
    assert!(rendered.contains("Supported"));
    assert!(rendered.contains("Detected on this machine"));
    // Supported lists everything; detected only the one with a path.
    assert!(rendered.contains("claude\n"));
    assert!(rendered.contains("codex\n"));
    assert!(rendered.contains("/opt/homebrew/bin/claude"));
    // codex must NOT show up under the detected block because path is None.
    let detected_block = rendered.split("Detected on this machine").nth(1).unwrap();
    assert!(!detected_block.contains("codex"));
}

#[test]
fn format_agents_json_matches_doctor_agents_shape() {
    let agents = vec![
        AgentInfo {
            name: "claude",
            status: Status::Pass,
            configured: true,
            command: "claude".into(),
            path: Some(PathBuf::from("/opt/homebrew/bin/claude")),
            version: Some("2.1.4".into()),
            annotation: "hooks: injected during run".into(),
            checks: Vec::new(),
        },
        AgentInfo {
            name: "pi",
            status: Status::Warn,
            configured: true,
            command: "pi".into(),
            path: Some(PathBuf::from("/opt/homebrew/bin/pi")),
            version: Some("1.6.0".into()),
            annotation: "hooks: emitted by the extension".into(),
            checks: vec![Check {
                name: "pi extension load path",
                status: Status::Warn,
                details: "project scope, which pi loads only for a trusted project".into(),
            }],
        },
    ];
    let json = format_agents_json(&agents).unwrap();
    let parsed: serde_json::Value = serde_json::from_str(&json).unwrap();
    assert!(parsed.is_array());
    assert_eq!(parsed[0]["name"], "claude");
    assert_eq!(parsed[0]["status"], "pass");
    assert_eq!(parsed[0]["configured"], true);
    assert_eq!(parsed[0]["command"], "claude");
    assert_eq!(parsed[0]["version"], "2.1.4");
    assert_eq!(parsed[0]["path"], "/opt/homebrew/bin/claude");
    // An agent with no findings must not grow an empty array in the schema: the field is skipped,
    // so a consumer written against the pre-pi shape stays valid.
    assert!(parsed[0].get("checks").is_none());
    // pi is the one agent that reports findings of its own, so the nested shape is part of the
    // published schema rather than an implementation detail.
    assert_eq!(
        parsed[1]["checks"],
        serde_json::json!([{
            "name": "pi extension load path",
            "status": "warn",
            "details": "project scope, which pi loads only for a trusted project"
        }])
    );
}

// A preflight finding is evidence, not readiness. Gating the fold on `configured` made
// `agents --json` report `pass` for a pi whose only install is project-scoped -- the exact silent
// skip the check exists to catch -- while the nested check said `warn`. The `Info` half is what
// keeps a bare `doctor` quiet on a machine with no pi extension at all.
#[test]
fn preflight_findings_fold_into_the_agent_status_whether_or_not_it_is_configured() {
    let warn = [Check {
        name: "pi extension load path",
        status: Status::Warn,
        details: "project-scoped".into(),
    }];
    assert_eq!(fold_preflight_checks(Status::Pass, &warn), Status::Warn);

    let info = [Check {
        name: "pi extension load path",
        status: Status::Info,
        details: "not located".into(),
    }];
    assert_eq!(fold_preflight_checks(Status::Pass, &info), Status::Pass);

    let fail = [Check {
        name: "pi extension load path",
        status: Status::Fail,
        details: "unreadable".into(),
    }];
    assert_eq!(fold_preflight_checks(Status::Pass, &fail), Status::Fail);
    assert_eq!(fold_preflight_checks(Status::Pass, &[]), Status::Pass);
}

#[test]
fn doctor_agent_status_helpers_cover_readiness_and_version_outcomes() {
    assert_eq!(
        agent_command_status(Some(std::path::Path::new("/bin/codex")), false, true),
        Status::Warn
    );
    assert_eq!(
        agent_command_status(Some(std::path::Path::new("/bin/codex")), true, false),
        Status::Pass
    );
    assert_eq!(agent_command_status(None, true, false), Status::Fail);
    assert_eq!(agent_command_status(None, false, true), Status::Fail);
    assert_eq!(agent_command_status(None, false, false), Status::Info);
    assert_eq!(
        combine_status(Status::Pass, Status::Fail, false),
        Status::Fail
    );
    assert_eq!(
        combine_status(Status::Warn, Status::Pass, false),
        Status::Warn
    );
    assert_eq!(
        combine_status(Status::Pass, Status::Warn, true),
        Status::Warn
    );
    assert_eq!(
        combine_status(Status::Pass, Status::Warn, false),
        Status::Pass
    );

    let details = agent_details(false, true, None, "codex", "hooks unavailable".into());
    assert_eq!(details[0], "not configured; first run will launch setup");
    assert!(
        details
            .iter()
            .any(|detail| detail.contains("command `codex` not found"))
    );
    assert!(details.iter().any(|detail| detail == "hooks unavailable"));

    let mut status = Status::Pass;
    let mut details = Vec::new();
    apply_agent_version_status(
        CodingAgent::Codex,
        None,
        true,
        true,
        &mut status,
        &mut details,
    );
    assert_eq!(status, Status::Fail);
    assert!(details[0].contains("could not determine version"));
}

/// List every file sink while preserving telemetry and leaving missing folders absent.
#[tokio::test]
async fn doctor_inventories_otlp_files_without_modifying_telemetry() {
    let temp = tempfile::tempdir().unwrap();
    let existing = temp.path().join("spans.jsonl");
    std::fs::write(&existing, b"existing telemetry\n").unwrap();
    let missing = temp.path().join("nested/new");
    let gateway = GatewayConfig {
        plugin_config: Some(json!({
            "version": 1,
            "components": [{"kind": "observability", "config": {
                "version": 4,
                "opentelemetry": {"enabled": true, "file_sinks": [
                    {"type": "gen_ai", "output_directory": temp.path(), "filename": "spans.jsonl", "mode": "overwrite"},
                    {"type": "full", "output_directory": missing, "filename": "new.jsonl"},
                    {"type": "openinference", "output_directory": temp.path()}
                ]}
            }}]
        })),
        ..GatewayConfig::default()
    };
    let checks = collect_offline_observability(&gateway).await;
    let sinks: Vec<_> = checks
        .iter()
        .filter(|check| check.name == "OpenTelemetry file sink")
        .collect();
    assert_eq!(sinks.len(), 3, "{checks:?}");
    assert_eq!(sinks[0].status, Status::Pass);
    assert!(sinks[0].details.contains("file_sinks[0] (gen_ai); enabled"));
    assert!(sinks[0].details.contains(existing.to_str().unwrap()));
    assert_eq!(sinks[1].status, Status::Warn);
    assert!(sinks[1].details.contains("ancestor"));
    assert!(sinks[2].details.contains("runtime-generated filename"));
    assert_eq!(std::fs::read(existing).unwrap(), b"existing telemetry\n");
    assert!(!missing.exists());
    assert_eq!(std::fs::read_dir(temp.path()).unwrap().count(), 1);
}

/// Fail unusable destinations and skip filesystem checks for disabled sinks.
#[test]
fn doctor_otlp_files_report_unusable_paths_and_disabled_sinks() {
    let temp = tempfile::tempdir().unwrap();
    let file = temp.path().join("file");
    std::fs::write(&file, "untouched").unwrap();
    let config = json!({"opentelemetry": {"enabled": true, "file_sinks": [
        {"output_directory": file.join("child"), "filename": "spans.jsonl"},
        {"output_directory": temp.path(), "filename": "file"},
        {"output_directory": temp.path(), "filename": "directory"}
    ]}});
    std::fs::create_dir(temp.path().join("directory")).unwrap();
    let mut permissions = std::fs::metadata(&file).unwrap().permissions();
    permissions.set_readonly(true);
    std::fs::set_permissions(&file, permissions).unwrap();
    let checks = observability_otlp_file_checks(&config, true);
    for check in checks {
        assert_eq!(check.status, Status::Fail, "{check:?}");
    }
    for component_enabled in [true, false] {
        let mut disabled = config.clone();
        disabled["opentelemetry"]["enabled"] = json!(!component_enabled);
        let checks = observability_otlp_file_checks(&disabled, component_enabled);
        assert_eq!(checks.len(), 3);
        assert!(
            checks
                .iter()
                .all(|check| check.status == Status::Info && check.details.contains("disabled"))
        );
    }
    assert_eq!(std::fs::read(&file).unwrap(), b"untouched");
}

/// Detect blocked parent folders without creating the requested output path.
#[cfg(unix)]
#[test]
fn doctor_otlp_files_detect_unwritable_ancestors() {
    use std::os::unix::fs::PermissionsExt;
    let temp = tempfile::tempdir().unwrap();
    let locked = temp.path().join("locked");
    std::fs::create_dir(&locked).unwrap();
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o500)).unwrap();
    let config = json!({"opentelemetry": {"enabled": true, "file_sinks": [
        {"output_directory": locked.join("missing/nested"), "filename": "spans.jsonl"}
    ]}});
    // Root can write regardless of mode bits; exercise the failure as an unprivileged user.
    let root_can_write = check_dir_writable(&locked).is_ok();
    let checks = observability_otlp_file_checks(&config, true);
    std::fs::set_permissions(&locked, std::fs::Permissions::from_mode(0o700)).unwrap();
    if !root_can_write {
        assert_eq!(checks[0].status, Status::Fail);
        assert!(checks[0].details.contains("write permissions"));
    }
    assert!(!locked.join("missing").exists());
}

/// Report configured privacy coverage without revealing replacement values.
#[tokio::test]
async fn doctor_summarizes_effective_pii_surfaces_without_policy_secrets() {
    let secret = "sensitive-replacement-value";
    let mut gateway = GatewayConfig {
        plugin_config: Some(json!({"version": 1, "components": [{
            "kind": "pii_redaction", "config": {
                "input": false, "tool_output": false,
                "builtin": {"action": "redact", "detector": "email", "replacement": secret}
            }
        }]})),
        ..GatewayConfig::default()
    };
    let checks = collect_offline_observability(&gateway).await;
    let pii = checks
        .iter()
        .find(|check| check.name == "PII redaction")
        .unwrap();
    assert!(pii.details.contains("component enabled; single policy"));
    assert!(
        pii.details
            .contains("input=off, output=on, mark=on, tool_input=on, tool_output=off")
    );
    assert!(pii.details.contains("content sanitization unverified"));
    assert!(!pii.details.contains(secret));
    gateway.plugin_config.as_mut().unwrap()["components"][0]["enabled"] = json!(false);
    let checks = collect_offline_observability(&gateway).await;
    let pii = checks
        .iter()
        .find(|check| check.name == "PII redaction")
        .unwrap();
    assert!(pii.details.contains("component disabled"));
    assert!(!pii.details.contains("=on"));
    gateway.plugin_config = Some(json!({"version": 1, "components": []}));
    let checks = collect_offline_observability(&gateway).await;
    assert!(
        checks
            .iter()
            .any(|check| check.name == "PII redaction" && check.details.contains("not configured"))
    );
}

/// Distinguish active and disabled profiles and their effective data coverage.
#[tokio::test]
async fn doctor_summarizes_enabled_and_disabled_pii_profiles() {
    let gateway = GatewayConfig {
        plugin_config: Some(json!({"version": 1, "components": [{
            "kind": "pii_redaction", "config": {"profiles": [
                {"builtin": {"action": "redact", "detector": "email"}},
                {"enabled": false, "builtin": {"action": "redact", "detector": "api_key"}}
            ]}
        }]})),
        ..GatewayConfig::default()
    };
    let checks = collect_offline_observability(&gateway).await;
    let pii = checks
        .iter()
        .find(|check| check.name == "PII redaction")
        .unwrap();
    assert!(pii.details.contains(
        "profile_0=enabled; input=on, output=on, mark=on, tool_input=on, tool_output=on"
    ));
    assert!(pii.details.contains("profile_1=disabled; input=off"));
}

/// Keep disabled file sinks visible without probing their destinations.
#[tokio::test]
async fn doctor_summarizes_only_configured_target_documents() {
    let target = json!({
        "mode": "targeted",
        "targets": [{"document": "llm.response.provider", "paths": ["/private-fixture-key"]}],
        "builtin": {"action": "remove"}
    });
    for config in [target.clone(), json!({"profiles": [target]})] {
        let mut gateway = GatewayConfig {
            plugin_config: Some(json!({"version": 1, "components": [{
                "kind": "pii_redaction", "config": config
            }]})),
            ..GatewayConfig::default()
        };
        for enabled in [true, false] {
            gateway.plugin_config.as_mut().unwrap()["components"][0]["enabled"] = json!(enabled);
            let checks = collect_offline_observability(&gateway).await;
            let pii = checks
                .iter()
                .find(|check| check.name == "PII redaction")
                .unwrap();
            let output = if enabled { "on" } else { "off" };
            assert!(
                pii.details.contains(&format!(
                    "input=off, output={output}, mark=off, tool_input=off, tool_output=off"
                )),
                "{}",
                pii.details
            );
            assert!(
                pii.details
                    .contains("targeted documents: llm.response.provider")
            );
            assert!(!pii.details.contains("private-fixture-key"));
        }
    }
}

#[tokio::test]
async fn doctor_lists_otlp_sinks_when_observability_component_is_disabled() {
    let gateway = GatewayConfig {
        plugin_config: Some(json!({"version": 1, "components": [{
            "kind": "observability", "enabled": false, "config": {
                "version": 4, "opentelemetry": {"enabled": true, "file_sinks": [
                    {"output_directory": "/unavailable/doctor-test", "type": "gen_ai"}
                ]}
            }
        }]})),
        ..GatewayConfig::default()
    };
    let checks = collect_offline_observability(&gateway).await;
    let sink = checks
        .iter()
        .find(|check| check.name == "OpenTelemetry file sink")
        .unwrap();
    assert_eq!(sink.status, Status::Info);
    assert!(sink.details.contains("disabled; filesystem probe skipped"));
    assert!(
        checks
            .iter()
            .any(|check| check.name == "Observability plugin"
                && check.details == "component disabled")
    );
}

/// Warn for every disabled component without failing an otherwise valid report.
#[tokio::test]
async fn doctor_warns_for_each_disabled_plugin_component() {
    let gateway = GatewayConfig {
        plugin_config: Some(json!({"version": 1, "components": [
            {"kind": "observability", "enabled": false, "config": {"version": 4}},
            {"kind": "pricing", "enabled": false, "config": {"sources": []}},
            {"kind": "pii_redaction", "enabled": false, "config": {
                "builtin": {"action": "redact", "detector": "email"}
            }},
            {"kind": "adaptive", "enabled": true, "config": {"version": 1}}
        ]})),
        ..GatewayConfig::default()
    };
    let checks = collect_offline_observability(&gateway).await;
    let warnings: Vec<_> = checks
        .iter()
        .filter(|check| check.name == "Plugin component")
        .collect();
    assert_eq!(warnings.len(), 3, "{checks:?}");
    for (index, kind) in ["observability", "pricing", "pii_redaction"]
        .iter()
        .enumerate()
    {
        assert_eq!(warnings[index].status, Status::Warn);
        assert!(
            warnings[index]
                .details
                .contains(&format!("components[{index}] ({kind}): disabled"))
        );
    }
    let mut report = empty_report();
    report.observability = checks;
    assert_eq!(
        exit_code(&report),
        0,
        "disabled components warn without failing doctor"
    );
    assert!(format_human(&report).contains("disabled"));
}

/// Reject invalid credential references without connecting or exposing values.
#[tokio::test]
async fn doctor_otlp_credentials_fail_locally_in_offline_and_live_modes() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let endpoint_url = format!("http://{}", listener.local_addr().unwrap());
    for (value, expected) in [
        (None, "is not set"),
        (Some("   "), "is blank"),
        (
            Some("padded-synthetic-secret "),
            "without surrounding whitespace",
        ),
        (Some("invalid\nsynthetic-secret"), "invalid"),
    ] {
        let _environment = EnvScope::set(&[(
            "RELAY_DOCTOR_OTLP_TEST_KEY",
            value.map(std::ffi::OsStr::new),
        )]);
        for mode in [DoctorProbeMode::Offline, DoctorProbeMode::Live] {
            for transport in ["http_binary", "grpc"] {
                let check = observability_http_exporter_check(
                    0,
                    &json!({
                        "type": "gen_ai", "endpoint": endpoint_url, "transport": transport,
                        "header_env": {"wandb-api-key": "RELAY_DOCTOR_OTLP_TEST_KEY"}
                    }),
                    mode,
                )
                .await;
                assert_eq!(check.status, Status::Fail, "{check:?}");
                assert!(check.details.contains(expected), "{check:?}");
                assert!(check.details.contains("live probe skipped"));
                assert!(!check.details.contains("synthetic-secret"));
            }
        }
    }
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
}

/// Keep synthetic keys out of GET probes and leave authentication unverified.
#[tokio::test]
async fn doctor_otlp_get_never_claims_valid_or_invalid_keys_are_authenticated() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    for key in ["synthetic-valid-key", "synthetic-invalid-key"] {
        let _environment = EnvScope::set(&[(
            "RELAY_DOCTOR_OTLP_TEST_KEY",
            Some(std::ffi::OsStr::new(key)),
        )]);
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let endpoint_url = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let mut stream = accept_bounded(&listener);
            let request = read_headers(&mut stream);
            // A collector that rejects GET regardless of whether POST would accept the key.
            stream
                .write_all(b"HTTP/1.1 405 Method Not Allowed\r\nContent-Length: 0\r\n\r\n")
                .unwrap();
            request
        });
        let endpoint = json!({"endpoint": endpoint_url, "header_env": {"wandb-api-key": "RELAY_DOCTOR_OTLP_TEST_KEY"}});
        let offline =
            observability_http_exporter_check(0, &endpoint, DoctorProbeMode::Offline).await;
        assert_eq!(offline.status, Status::Info);
        assert!(
            offline
                .details
                .contains("credential validity and OTLP ingestion unverified")
        );
        let live = observability_http_exporter_check(0, &endpoint, DoctorProbeMode::Live).await;
        assert_eq!(live.status, Status::Pass);
        assert!(live.details.contains("HTTP 405"));
        assert!(live.details.contains("unauthenticated GET only"));
        assert!(
            live.details
                .contains("authentication and OTLP ingestion unverified")
        );
        let request = server.join().unwrap();
        assert!(request.starts_with("GET "));
        assert!(!request.contains(key));
        assert!(!request.contains("wandb-api-key"));
        assert!(!format!("{live:?} {offline:?}").contains(key));
    }
}

/// Reject malformed references, padded values, and duplicate header names.
#[test]
fn doctor_otlp_credential_validation_matches_activation_header_constraints() {
    for endpoint in [
        json!({"header_env": {"x-key": " KEY "}}),
        json!({"header_env": {"x-key": "BAD=KEY"}}),
        json!({"header_env": {"x-key": "BAD\u{0}KEY"}}),
        json!({"header_env": {"x-key": 1}}),
        json!({"headers": {"x-key": " padded-secret"}}),
        json!({"headers": {"x-key": "secret"}, "header_env": {"X-Key": "ANY_VARIABLE"}}),
        json!({"headers": {"X-Key": "one", "x-key": "two"}}),
    ] {
        assert!(validate_otlp_credential_references(&endpoint).is_err());
    }
}

/// Report inactive destinations consistently in human and JSON output without probes.
#[tokio::test]
async fn doctor_warns_for_disabled_otlp_destinations_without_probing() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let temp = tempfile::tempdir().unwrap();
    let missing = temp.path().join("otel");
    for enabled in [None, Some(false)] {
        for destinations in [
            json!({"endpoints": [{"type": "gen_ai", "endpoint": format!("http://{}", listener.local_addr().unwrap()), "header_env": {"x-key": "INTENTIONALLY_UNRESOLVED_DOCTOR_KEY"}}]}),
            json!({"traces": [{"type": "gen_ai", "endpoint": "http://127.0.0.1:1"}]}),
            json!({"file_sinks": [{"type": "gen_ai", "output_directory": missing}]}),
        ] {
            let mut section = destinations;
            if let Some(enabled) = enabled {
                section["enabled"] = json!(enabled);
            }
            let gateway = GatewayConfig {
                plugin_config: Some(
                    json!({"version": 1, "components": [{"kind": "observability", "config": {"version": 4, "opentelemetry": section}}]}),
                ),
                ..GatewayConfig::default()
            };
            for mode in [DoctorProbeMode::Offline, DoctorProbeMode::Live] {
                let checks = collect_observability(&gateway, mode).await;
                let warning = checks
                    .iter()
                    .find(|check| check.name == "OpenTelemetry enablement")
                    .expect("disabled section warning");
                assert_eq!(warning.status, Status::Warn);
                assert!(warning.details.contains(
                    "components[kind=observability].config.opentelemetry.enabled = true"
                ));
                assert!(
                    !checks.iter().any(|check| check.status == Status::Fail),
                    "{checks:?}"
                );
                let mut report = empty_report();
                report.observability = checks;
                assert!(format_human(&report).contains("configured but disabled"));
                assert!(
                    format_json(&report)
                        .unwrap()
                        .contains("configured but disabled")
                );
            }
        }
    }
    assert!(!missing.exists());
    assert_eq!(
        listener.accept().unwrap_err().kind(),
        std::io::ErrorKind::WouldBlock
    );
    for section in [
        json!({}),
        json!({"enabled": false}),
        json!({"endpoints": [], "file_sinks": []}),
    ] {
        assert!(
            observability_otlp_enablement_checks(&json!({"opentelemetry": section}), true)
                .is_empty()
        );
    }
    assert!(observability_otlp_enablement_checks(&json!({"opentelemetry": {"enabled": true, "endpoints": [{"endpoint": "http://127.0.0.1:1"}]}}), true).is_empty());
}

/// Keep doctor consistent with the exporter for live and dangling output-file symlinks.
#[cfg(unix)]
#[test]
fn doctor_otlp_file_symlinks_match_exporter_rejection_without_changing_targets() {
    use nemo_relay_observability::otel_file::{OtlpFileFormat, OtlpFileSpanExporter};

    let temp = tempfile::tempdir().unwrap();
    let target = temp.path().join("target.jsonl");
    std::fs::write(&target, b"existing telemetry\n").unwrap();
    for target_name in ["target.jsonl", "missing.jsonl"] {
        let filename = format!("link-{target_name}");
        let path = temp.path().join(&filename);
        std::os::unix::fs::symlink(temp.path().join(target_name), &path).unwrap();
        let checks = observability_otlp_file_checks(
            &json!({"opentelemetry": {
                "enabled": true, "file_sinks": [{"output_directory": temp.path(), "filename": filename}]
            }}),
            true,
        );
        assert_eq!(checks[0].status, Status::Fail);
        assert!(
            checks[0]
                .details
                .contains("exporter rejects output-file symlinks")
        );
        let error = OtlpFileSpanExporter::new(temp.path(), &path, OtlpFileFormat::JsonLines, false)
            .unwrap_err();
        assert!(error.to_string().contains("symlink"), "{error}");
        assert!(
            std::fs::symlink_metadata(path)
                .unwrap()
                .file_type()
                .is_symlink()
        );
    }
    assert_eq!(std::fs::read(target).unwrap(), b"existing telemetry\n");
    assert!(!temp.path().join("missing.jsonl").exists());
}

/// Report current-folder access, missing relative folders, and invalid blank paths.
#[test]
fn doctor_otlp_files_handle_relative_and_blank_directories() {
    let _cwd = crate::test_support::CwdTestScope::locked();
    let missing = format!(".doctor-missing-{}", uuid::Uuid::now_v7());
    let config = json!({"opentelemetry": {"enabled": true, "file_sinks": [
        {"output_directory": "."},
        {"output_directory": missing},
        {"output_directory": ""},
        {"output_directory": "   "}
    ]}});
    let checks = observability_otlp_file_checks(&config, true);
    assert_eq!(checks[0].status, Status::Pass);
    assert!(checks[0].details.contains("directory appears writable"));
    assert!(
        checks[0]
            .details
            .contains("temporary probe file created and removed")
    );
    assert_eq!(checks[1].status, Status::Warn);
    assert!(checks[1].details.contains("ancestor . appears writable"));
    assert!(
        checks[1]
            .details
            .contains("temporary probe file created and removed there")
    );
    assert!(!std::path::Path::new(&missing).exists());
    for check in &checks[2..] {
        assert_eq!(check.status, Status::Fail);
        assert!(
            check
                .details
                .contains("output_directory must be a nonblank path")
        );
    }
}

/// Limit activation guidance to the component or section flags that are off.
#[test]
fn doctor_otlp_enablement_guidance_names_only_disabled_settings() {
    let component_setting = "components[kind=observability].enabled = true";
    let section_setting = "components[kind=observability].config.opentelemetry.enabled = true";
    for (component_enabled, section_enabled) in [(true, false), (false, true), (false, false)] {
        let config = json!({"opentelemetry": {
            "enabled": section_enabled, "endpoints": [{"type": "gen_ai", "endpoint": "http://127.0.0.1:1"}]
        }});
        let checks = observability_otlp_enablement_checks(&config, component_enabled);
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, Status::Warn);
        assert_eq!(
            checks[0].details.contains(component_setting),
            !component_enabled
        );
        assert_eq!(
            checks[0].details.contains(section_setting),
            !section_enabled
        );
        assert!(
            !checks[0]
                .details
                .contains("components.config.opentelemetry.enabled")
        );
    }
}

/// Reject parent-folder traversal even when it reaches a writable output file.
#[test]
fn doctor_otlp_files_reject_parent_traversal_before_probing() {
    use nemo_relay_observability::otel_file::{OtlpFileFormat, OtlpFileSpanExporter};

    let _cwd = crate::test_support::CwdTestScope::locked();
    let temp = tempfile::tempdir_in(".").unwrap();
    let relative = std::path::Path::new(temp.path().file_name().unwrap());
    std::fs::create_dir(temp.path().join("existing")).unwrap();
    let telemetry = temp.path().join("spans.jsonl");
    std::fs::write(&telemetry, b"existing telemetry\n").unwrap();
    for directory in [
        relative.join("existing/.."),
        relative.join("missing/../unused"),
        std::env::current_dir()
            .unwrap()
            .join(relative)
            .join("existing/.."),
    ] {
        for filename in [Some("spans.jsonl"), None] {
            let checks = observability_otlp_file_checks(
                &json!({"opentelemetry": {
                    "enabled": true, "file_sinks": [{"output_directory": directory, "filename": filename}]
                }}),
                true,
            );
            assert_eq!(checks[0].status, Status::Fail, "{checks:?}");
            assert!(
                checks[0]
                    .details
                    .contains("output_directory must not contain '..' path components")
            );
        }
        let error = OtlpFileSpanExporter::new(
            &directory,
            &directory.join("spans.jsonl"),
            OtlpFileFormat::JsonLines,
            false,
        )
        .unwrap_err();
        assert!(error.to_string().contains("unsafe traversal"), "{error}");
    }
    assert_eq!(std::fs::read(telemetry).unwrap(), b"existing telemetry\n");
    assert!(!temp.path().join("missing").exists());
    assert!(!temp.path().join("unused").exists());
    assert_eq!(std::fs::read_dir(temp.path()).unwrap().count(), 2);
}

#[tokio::test]
async fn doctor_rejects_enabled_removed_guardrails_and_accepts_disabled_entries() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("plugins.toml");
    for mode in ["local", "remote"] {
        for enabled in [true, false] {
            std::fs::write(&path, format!(
                "[[components]]\nkind = \"nemo_guardrails\"\nenabled = {enabled}\n[components.config]\nmode = \"{mode}\"\n"
            )).unwrap();
            let validation = collect_plugin_host_validation(
                &ResolvedConfig::default(),
                &GatewayOverrides {
                    plugin_config_path: Some(path.clone()),
                    ..GatewayOverrides::default()
                },
            );
            let mut doctor = empty_report();
            doctor.configuration.plugin_host_validation = validation;
            assert_eq!(exit_code(&doctor), if enabled { 1 } else { 0 });
            if enabled {
                assert_eq!(
                    doctor.configuration.plugin_host_validation.status,
                    Status::Fail
                );
                let human = format_human(&doctor);
                assert!(human.contains("removed in 1.0"), "{human}");
                assert!(human.contains("migration-guides"), "{human}");
                let json: serde_json::Value =
                    serde_json::from_str(&format_json(&doctor).unwrap()).unwrap();
                let diagnostics = &json["configuration"]["plugin_host_validation"]["report"]["config"]
                    ["diagnostics"];
                assert!(
                    diagnostics
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|d| d["level"] == "error"
                            && d["message"].as_str().unwrap().contains("removed in 1.0"))
                );
            }
        }
    }
}

#[test]
fn doctor_activation_path_failures_affect_output_and_exit_status() {
    let mut report = empty_report();
    report.configuration.plugin_activation_checks.push(Check {
        name: "Plugin activation paths",
        status: Status::Fail,
        details: "acme.python: Python worker activation snapshot path too long".into(),
    });
    assert_eq!(exit_code(&report), 1);
    let human = format_human(&report);
    assert!(human.contains("snapshot path too long"));
    assert!(!human.contains("All checks passed."));
    let json = serde_json::to_value(&report).unwrap();
    assert_eq!(
        json["configuration"]["plugin_activation_checks"][0]["status"],
        "fail"
    );
}

#[test]
fn daemon_version_warning_is_rendered_without_failing_doctor() {
    let mut report = empty_report();
    report.daemon.push(Check {
        name: "Worker version",
        status: Status::Warn,
        details: "worker old: binary version 0.11.2 differs from daemon".into(),
    });
    assert_eq!(exit_code(&report), 0);
    let human = format_human(&report);
    assert!(human.contains("Daemon"));
    assert!(human.contains("0.11.2"));
    assert!(human.contains("some issued warnings"));
    assert_eq!(
        serde_json::from_str::<serde_json::Value>(&format_json(&report).unwrap()).unwrap()["daemon"]
            [0]["status"],
        "warn"
    );
}
