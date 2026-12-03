// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;

#[tokio::test]
async fn reports_mixed_worker_versions_without_failing_doctor() {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = format!("http://{}", listener.local_addr().unwrap());
    let app = axum::Router::new()
        .route("/healthz", axum::routing::get(|| async {
            axum::Json(serde_json::json!({"service": "nemo-relay-daemon", "version": env!("CARGO_PKG_VERSION"), "instance_id": "daemon"}))
        }))
        .route("/_nemo_relay/v1/workers/status", axum::routing::get(|| async {
            axum::Json(serde_json::json!({"instance_id": "daemon", "workers": [
                {"worker_id": "old", "binary_version": "0.11.2"},
                {"worker_id": "current", "binary_version": env!("CARGO_PKG_VERSION")},
                {"worker_id": "unknown"}
            ]}))
        }));
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let checks = collect_checks(&address, DoctorProbeMode::Live).await;
    assert_eq!(
        checks.iter().map(|check| check.status).collect::<Vec<_>>(),
        vec![Status::Pass, Status::Warn, Status::Pass, Status::Warn]
    );
    assert!(checks[1].details.contains("old: binary version 0.11.2"));
    assert!(checks[1].details.contains(env!("CARGO_PKG_VERSION")));
    server.abort();
}

#[tokio::test]
async fn offline_skips_daemon_network_probes() {
    let checks = collect_checks("http://127.0.0.1:1", DoctorProbeMode::Offline).await;
    assert_eq!(checks[0].status, Status::Info);
    assert!(checks[0].details.contains("skipped"));
}
