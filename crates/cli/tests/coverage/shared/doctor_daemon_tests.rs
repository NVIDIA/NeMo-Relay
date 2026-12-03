// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

async fn daemon_fixture(
    version: &str,
    worker_status: axum::http::StatusCode,
    workers: serde_json::Value,
) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let version = version.to_owned();
    let app = axum::Router::new()
        .route("/healthz", axum::routing::get(move || {
            let version = version.clone();
            async move {
                axum::Json(serde_json::json!({"service": "nemo-relay-daemon", "version": version, "instance_id": "daemon"}))
            }
        }))
        .route("/_nemo_relay/v1/workers/status", axum::routing::get(move || {
            let workers = workers.clone();
            async move { (worker_status, axum::Json(workers)) }
        }));
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (address, server)
}

#[tokio::test]
async fn reports_mixed_worker_versions_without_failing_doctor() {
    let (address, server) = daemon_fixture(
        env!("CARGO_PKG_VERSION"),
        axum::http::StatusCode::OK,
        serde_json::json!({"instance_id": "daemon", "workers": [
            {"worker_id": "old", "binary_version": "0.11.2"},
            {"worker_id": "current", "binary_version": env!("CARGO_PKG_VERSION")},
            {"worker_id": "unknown"}
        ]}),
    )
    .await;
    let checks = collect_checks(&address, DoctorProbeMode::Live).await;
    assert_eq!(
        checks.iter().map(|check| check.status).collect::<Vec<_>>(),
        vec![Status::Pass, Status::Warn, Status::Pass, Status::Warn]
    );
    assert!(checks[1].details.contains("old: binary version 0.11.2"));
    assert!(checks[1].details.contains(env!("CARGO_PKG_VERSION")));
    assert!(
        checks[1].details.contains(
            "close all affected harnesses and wait for their workers to exit. Then restart"
        )
    );
    server.abort();
}

#[tokio::test]
async fn worker_probe_failures_preserve_the_daemon_version_check() {
    for (status, body) in [
        (
            axum::http::StatusCode::SERVICE_UNAVAILABLE,
            serde_json::json!({}),
        ),
        (
            axum::http::StatusCode::OK,
            serde_json::json!({"instance_id": "daemon", "workers": "invalid"}),
        ),
    ] {
        let (address, server) = daemon_fixture("0.11.2", status, body).await;
        let checks = collect_checks(&address, DoctorProbeMode::Live).await;
        assert_eq!(checks.len(), 2);
        assert_eq!(checks[0].name, "Daemon version");
        assert_eq!(checks[0].status, Status::Warn);
        assert!(checks[0].details.contains("binary version 0.11.2"));
        assert!(checks[0].details.contains(env!("CARGO_PKG_VERSION")));
        assert_eq!(checks[1].name, "Worker versions");
        assert_eq!(checks[1].status, Status::Warn);
        assert!(
            checks[1]
                .details
                .contains("could not inspect worker versions")
        );
        server.abort();
    }
}

#[tokio::test]
async fn daemon_restart_prevents_comparing_workers_from_another_instance() {
    let (address, server) = daemon_fixture(
        env!("CARGO_PKG_VERSION"),
        axum::http::StatusCode::OK,
        serde_json::json!({"instance_id": "restarted", "workers": [
            {"worker_id": "old", "binary_version": "0.11.2"}
        ]}),
    )
    .await;
    let checks = collect_checks(&address, DoctorProbeMode::Live).await;
    assert_eq!(checks.len(), 1);
    assert_eq!(checks[0].status, Status::Warn);
    assert!(
        checks[0]
            .details
            .contains("daemon restarted during version checks")
    );
    assert!(!checks[0].details.contains("0.11.2"));
    server.abort();
}

#[tokio::test]
async fn endpoint_metadata_cannot_add_terminal_controls_or_report_lines() {
    let (address, server) = daemon_fixture(
        "\u{1b}[31mdaemon\nFORGED",
        axum::http::StatusCode::OK,
        serde_json::json!({"instance_id": "daemon", "workers": [
            {"worker_id": "id\n\u{1b}[2J", "binary_version": "worker\r\nPASS"},
            {"worker_id": "unknown\t\nFAKE"}
        ]}),
    )
    .await;
    let checks = collect_checks(&address, DoctorProbeMode::Live).await;
    assert_eq!(checks.len(), 3);
    for check in &checks {
        assert!(
            !check.details.chars().any(char::is_control),
            "{}",
            check.details
        );
    }
    assert!(checks[0].details.contains(r"\u{1b}[31mdaemon\nFORGED"));
    assert!(checks[1].details.contains(r"id\n\u{1b}[2J"));
    assert!(checks[1].details.contains(r"worker\r\nPASS"));
    assert!(checks[1].details.contains(r"\u{1b}[31mdaemon\nFORGED"));
    assert!(checks[2].details.contains(r"unknown\t\nFAKE"));
    server.abort();
}

#[tokio::test]
async fn offline_skips_daemon_network_probes() {
    let checks = collect_checks("http://127.0.0.1:1", DoctorProbeMode::Offline).await;
    assert_eq!(checks[0].status, Status::Info);
    assert!(checks[0].details.contains("skipped"));
}
