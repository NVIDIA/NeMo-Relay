// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

async fn daemon_fixture(
    version: &str,
    worker_status: axum::http::StatusCode,
    workers: serde_json::Value,
) -> (String, tokio::task::JoinHandle<()>) {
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
    serve_daemon_app(app).await
}

async fn serve_daemon_app(app: axum::Router) -> (String, tokio::task::JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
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

fn raw_status_body(body: Vec<u8>, chunked: bool) -> axum::body::Body {
    if chunked {
        let chunks = body
            .chunks(1024)
            .map(|chunk| Ok::<_, std::convert::Infallible>(bytes::Bytes::copy_from_slice(chunk)))
            .collect::<Vec<_>>();
        axum::body::Body::from_stream(futures_util::stream::iter(chunks))
    } else {
        axum::body::Body::from(body)
    }
}

async fn raw_daemon_fixture(
    health: Vec<u8>,
    workers: Vec<u8>,
    chunked: bool,
) -> (String, tokio::task::JoinHandle<()>) {
    let app = axum::Router::new()
        .route(
            "/healthz",
            axum::routing::get(move || {
                let body = raw_status_body(health.clone(), chunked);
                async move { body }
            }),
        )
        .route(
            "/_nemo_relay/v1/workers/status",
            axum::routing::get(move || {
                let body = raw_status_body(workers.clone(), chunked);
                async move { body }
            }),
        );
    serve_daemon_app(app).await
}

fn healthy_body() -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({
        "service": "nemo-relay-daemon", "version": env!("CARGO_PKG_VERSION"), "instance_id": "daemon"
    })).unwrap()
}

fn empty_workers_body() -> Vec<u8> {
    serde_json::to_vec(&serde_json::json!({"instance_id": "daemon", "workers": []})).unwrap()
}

#[tokio::test]
async fn health_response_limit_rejects_declared_and_chunked_oversized_bodies() {
    for chunked in [false, true] {
        let mut health = healthy_body();
        health.resize(MAX_HEALTH_RESPONSE_BYTES + 1, b' ');
        let (address, server) = raw_daemon_fixture(health, empty_workers_body(), chunked).await;
        let checks = collect_checks(&address, DoctorProbeMode::Live).await;
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, Status::Warn);
        assert!(
            checks[0]
                .details
                .contains(&format!("{MAX_HEALTH_RESPONSE_BYTES}-byte limit"))
        );
        server.abort();
    }
}

#[tokio::test]
async fn worker_response_limit_preserves_the_daemon_check() {
    for chunked in [false, true] {
        let mut workers = empty_workers_body();
        workers.resize(MAX_WORKER_RESPONSE_BYTES + 1, b' ');
        let (address, server) = raw_daemon_fixture(healthy_body(), workers, chunked).await;
        let checks = collect_checks(&address, DoctorProbeMode::Live).await;
        assert_eq!(checks.len(), 2);
        assert_eq!(checks[0].name, "Daemon version");
        assert_eq!(checks[0].status, Status::Pass);
        assert_eq!(checks[1].name, "Worker versions");
        assert_eq!(checks[1].status, Status::Warn);
        assert!(
            checks[1]
                .details
                .contains(&format!("{MAX_WORKER_RESPONSE_BYTES}-byte limit"))
        );
        server.abort();
    }
}

#[tokio::test]
async fn response_limits_accept_exactly_sized_json_bodies() {
    for chunked in [false, true] {
        let mut health = healthy_body();
        health.resize(MAX_HEALTH_RESPONSE_BYTES, b' ');
        let mut workers = empty_workers_body();
        workers.resize(MAX_WORKER_RESPONSE_BYTES, b' ');
        let (address, server) = raw_daemon_fixture(health, workers, chunked).await;
        let checks = collect_checks(&address, DoctorProbeMode::Live).await;
        assert_eq!(checks.len(), 1);
        assert_eq!(checks[0].status, Status::Pass);
        server.abort();
    }
}

#[tokio::test]
async fn chunked_response_over_limit_does_not_wait_for_the_response_to_end() {
    use futures_util::StreamExt;
    let app = axum::Router::new().route(
        "/healthz",
        axum::routing::get(|| async {
            let first = futures_util::stream::once(async {
                Ok::<_, std::convert::Infallible>(bytes::Bytes::from(vec![
                    b' ';
                    MAX_HEALTH_RESPONSE_BYTES
                        + 1
                ]))
            });
            axum::body::Body::from_stream(first.chain(futures_util::stream::pending()))
        }),
    );
    let (address, server) = serve_daemon_app(app).await;
    let checks = tokio::time::timeout(
        std::time::Duration::from_secs(5),
        collect_checks(&address, DoctorProbeMode::Live),
    )
    .await
    .expect("oversized response must be rejected without waiting for EOF");
    assert_eq!(checks[0].status, Status::Warn);
    assert!(
        checks[0]
            .details
            .contains(&format!("{MAX_HEALTH_RESPONSE_BYTES}-byte limit"))
    );
    server.abort();
}

#[tokio::test]
async fn worker_checks_are_capped_and_incomplete_results_warn() {
    for count in [MAX_WORKER_CHECKS, MAX_WORKER_CHECKS + 1] {
        let workers = (0..count).map(|index| serde_json::json!({
            "worker_id": format!("worker-{index}"), "binary_version": env!("CARGO_PKG_VERSION")
        })).collect::<Vec<_>>();
        let (address, server) = daemon_fixture(
            env!("CARGO_PKG_VERSION"),
            axum::http::StatusCode::OK,
            serde_json::json!({"instance_id": "daemon", "workers": workers}),
        )
        .await;
        let checks = collect_checks(&address, DoctorProbeMode::Live).await;
        assert_eq!(
            checks
                .iter()
                .filter(|check| check.name == "Worker version")
                .count(),
            MAX_WORKER_CHECKS
        );
        if count > MAX_WORKER_CHECKS {
            assert_eq!(checks.len(), MAX_WORKER_CHECKS + 2);
            let warning = checks.last().unwrap();
            assert_eq!(warning.status, Status::Warn);
            assert!(
                warning
                    .details
                    .contains(&format!("first {MAX_WORKER_CHECKS} of {count}"))
            );
            assert!(
                warning
                    .details
                    .contains("remaining workers were not checked")
            );
        } else {
            assert_eq!(checks.len(), MAX_WORKER_CHECKS + 1);
            assert!(checks.iter().all(|check| check.status == Status::Pass));
        }
        server.abort();
    }
}
