// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use base64::Engine;
use std::sync::Arc;

use super::*;
use crate::daemon::common::client::{begin_handshake, control_client};
use crate::daemon::common::control::{
    ActivationCancellation, WorkerActivationFailureReason, WorkerNetworkHintProof,
    WorkerReadyPayload, WorkerRegisterResponse,
};
use crate::daemon::common::routes::HookRoute;
use crate::daemon::common::state::ROUTE_TOKEN_ENV;
use crate::daemon::common::worker_tls::pooled_worker_tls_client;
use crate::test_support::{EnvScope, PLUGIN_CONFIG_TEST_LOCK};
use axum::Router;
use axum::extract::State;
use axum::routing::post;
use http_body_util::BodyExt as _;
use tower::ServiceExt as _;

type CapturedProviderRequest = Arc<std::sync::Mutex<Option<(HeaderMap, bytes::Bytes)>>>;

#[tokio::test]
async fn forwarding_waits_for_cancellation_unless_a_deadline_is_configured() {
    for response_timeout_secs in [0, 90] {
        let started = Arc::new(tokio::sync::Notify::new());
        let release = Arc::new(tokio::sync::Notify::new());
        let app = Router::new().route(
            "/",
            post({
                let started = Arc::clone(&started);
                let release = Arc::clone(&release);
                move || {
                    let started = Arc::clone(&started);
                    let release = Arc::clone(&release);
                    async move {
                        started.notify_one();
                        release.notified().await;
                        "compaction complete"
                    }
                }
            }),
        );
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let destination = format!("http://{}", listener.local_addr().unwrap());
        let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
        let client = pooled_client().unwrap();
        let task = tokio::spawn(async move {
            forward(
                &client,
                Request::post("/").body(Body::empty()).unwrap(),
                &destination,
                None,
                None,
                &GatewayConfig {
                    response_timeout_secs,
                    ..GatewayConfig::default()
                },
                false,
            )
            .await
        });
        tokio::time::timeout(Duration::from_secs(5), started.notified())
            .await
            .unwrap();
        tokio::time::pause();
        tokio::time::advance(Duration::from_secs(61)).await;
        tokio::task::yield_now().await;
        assert!(
            !task.is_finished(),
            "long compaction must survive the former 60-second deadline"
        );
        tokio::time::advance(Duration::from_secs(3600)).await;
        tokio::task::yield_now().await;
        tokio::time::resume();
        if response_timeout_secs == 0 {
            assert!(
                !task.is_finished(),
                "default response wait must have no deadline"
            );
            release.notify_one();
            let outcome = task.await.unwrap();
            assert!(outcome.failure.is_none());
            assert_eq!(
                outcome
                    .response
                    .into_body()
                    .collect()
                    .await
                    .unwrap()
                    .to_bytes(),
                "compaction complete"
            );
        } else {
            let outcome = task.await.unwrap();
            assert_eq!(outcome.response.status(), StatusCode::GATEWAY_TIMEOUT);
            assert!(matches!(
                outcome.failure,
                Some(ForwardFailure::ResponseHeadTimeout)
            ));
        }
        server.abort();
    }
}

/// Asserts one daemon response body against its schema in the published OpenAPI spec.
fn assert_matches_openapi(path: &str, status: &str, body: &serde_json::Value) {
    let spec: serde_json::Value =
        serde_json::from_str(include_str!("../../../../../fern/apis/daemon/openapi.json")).unwrap();
    let schema = json!({
        "$ref": spec["paths"][path]["get"]["responses"][status]["content"]["application/json"]
            ["schema"]["$ref"],
        "components": spec["components"],
    });
    let validator = jsonschema::draft202012::new(&schema).unwrap();
    let errors = validator
        .iter_errors(body)
        .map(|error| error.to_string())
        .collect::<Vec<_>>();
    assert!(errors.is_empty(), "{path} {status}: {errors:?}");
}

#[tokio::test]
async fn daemon_health_is_a_public_process_probe() {
    let state = test_daemon_state(false, "", GatewayConfig::default());
    let app = router(Arc::clone(&state));

    let health = app
        .clone()
        .oneshot(Request::get("/healthz").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(health.status(), StatusCode::OK);
    assert_eq!(health.headers()[CACHE_CONTROL], "no-store");
    let health: serde_json::Value =
        serde_json::from_slice(&health.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_matches_openapi("/healthz", "200", &health);
    assert_eq!(health["status"], "ok");
    assert_eq!(health["service"], "nemo-relay-daemon");
    assert_eq!(health["version"], env!("CARGO_PKG_VERSION"));
    assert_eq!(health["instance_id"], "public-proxy-test-daemon");
    assert_eq!(health["deployment_mode"], "managed");

    let pass_through = router(test_daemon_state(true, "", GatewayConfig::default()))
        .oneshot(Request::get("/healthz").body(Body::empty()).unwrap())
        .await
        .unwrap();
    let pass_through: serde_json::Value =
        serde_json::from_slice(&pass_through.into_body().collect().await.unwrap().to_bytes())
            .unwrap();
    assert_eq!(pass_through["deployment_mode"], "pass_through");
}

#[tokio::test]
async fn worker_status_endpoints_list_aggregate_and_select_without_authentication() {
    let state = test_daemon_state(false, "", GatewayConfig::default());
    let identity = MachineIdentity::generate().unwrap().identity;
    let worker_id = "01a0cae5-0000-7000-8000-000000000001";
    state
        .registry
        .register_mcp(
            McpRegistration {
                fingerprint: identity.fingerprint(),
                token_digest: TokenDigest::from_token(b"status-route-token"),
                session_id: McpSessionId::new("status-mcp").unwrap(),
                lease_expires_at_unix_ms: u64::MAX,
            },
            WorkerLaunch {
                activation_id: "status-activation".into(),
                activation_token: SensitiveString::new("status-secret").unwrap(),
                deadline_unix_ms: u64::MAX,
                bind_ip: Ipv4Addr::LOCALHOST,
                port: 0,
                advertise_address: None,
            },
        )
        .unwrap();
    state
        .registry
        .mark_worker_ready(
            identity.fingerprint(),
            "status-activation",
            Arc::new(
                WorkerTarget::with_client(
                    worker_id,
                    "http://127.0.0.1:41000",
                    SensitiveString::new("internal-worker-secret").unwrap(),
                    pooled_client().unwrap(),
                )
                .unwrap(),
            ),
        )
        .unwrap();

    let app = router(state);
    let response = app
        .clone()
        .oneshot(
            Request::get("/_nemo_relay/v1/workers")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(response.headers()[CACHE_CONTROL], "no-store");
    let list: serde_json::Value =
        serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_eq!(list["workers"], json!([worker_id]));
    assert_matches_openapi("/_nemo_relay/v1/workers", "200", &list);

    let response = app
        .clone()
        .oneshot(
            Request::get("/_nemo_relay/v1/workers/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    let aggregate: serde_json::Value =
        serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_matches_openapi("/_nemo_relay/v1/workers/status", "200", &aggregate);
    assert_eq!(aggregate["workers"][0]["worker_id"], worker_id);
    assert_eq!(aggregate["workers"][0]["state"], "ready");
    assert_eq!(aggregate["workers"][0]["reference_count"], 1);
    assert_eq!(aggregate["workers"][0]["control_available"], true);
    assert_eq!(aggregate["workers"][0]["in_flight"], 0);

    let response = app
        .clone()
        .oneshot(
            Request::get(format!("/_nemo_relay/v1/workers/{worker_id}/status"))
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let individual: serde_json::Value =
        serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_matches_openapi(
        "/_nemo_relay/v1/workers/{instance_uuid}/status",
        "200",
        &individual,
    );
    assert_eq!(individual["worker"], aggregate["workers"][0]);

    let missing = app
        .oneshot(
            Request::get("/_nemo_relay/v1/workers/00000000-0000-0000-0000-000000000000/status")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(missing.status(), StatusCode::NOT_FOUND);
    assert_eq!(missing.headers()[CACHE_CONTROL], "no-store");
    let missing: serde_json::Value =
        serde_json::from_slice(&missing.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert_matches_openapi(
        "/_nemo_relay/v1/workers/{instance_uuid}/status",
        "404",
        &missing,
    );

    let encoded = serde_json::to_string(&aggregate).unwrap();
    assert!(!encoded.contains("status-route-token"));
    assert!(!encoded.contains("status-secret"));
    assert!(!encoded.contains("internal-worker-secret"));
    assert!(!encoded.contains("127.0.0.1"));
}

#[tokio::test]
async fn shared_model_catalogs_disable_cache_reuse_between_credentials() {
    let provider = Router::new().route(
        "/v1/models",
        axum::routing::get(|headers: HeaderMap| async move {
            Response::builder()
                .header(axum::http::header::CACHE_CONTROL, "public, max-age=3600")
                .header(axum::http::header::CACHE_CONTROL, "private")
                .body(Body::from(
                    headers[AUTHORIZATION].to_str().unwrap().to_owned(),
                ))
                .unwrap()
        }),
    );
    let provider_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let provider_origin = format!("http://{}", provider_listener.local_addr().unwrap());
    let provider_task =
        tokio::spawn(async { axum::serve(provider_listener, provider).await.unwrap() });
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let state = test_daemon_state_at(
        true,
        "",
        GatewayConfig {
            openai_base_url: provider_origin,
            ..GatewayConfig::default()
        },
        origin.clone(),
    );
    let daemon_task = tokio::spawn({
        let state = Arc::clone(&state);
        async move { axum::serve(listener, router(state)).await.unwrap() }
    });
    let app = router(Arc::clone(&state));
    for (index, provider_auth) in [(1_u8, "Bearer first-user"), (2, "Bearer second-user")] {
        let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([index; 32]);
        let identity = MachineIdentity::generate().unwrap().identity;
        assert_eq!(
            enroll_test_mcp(&state, &origin, &identity, &token, provider_auth)
                .await
                .status(),
            StatusCode::OK,
        );
        let response = app
            .clone()
            .oneshot(
                Request::get("/models")
                    .header(CLIENT_TOKEN_HEADER, &token)
                    .header(AUTHORIZATION, provider_auth)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()[axum::http::header::CACHE_CONTROL],
            "no-store"
        );
        assert_eq!(
            response
                .headers()
                .get_all(axum::http::header::CACHE_CONTROL)
                .iter()
                .count(),
            1
        );
        assert_eq!(
            response.into_body().collect().await.unwrap().to_bytes(),
            provider_auth
        );
    }
    // Requests without a route credential pass through with the caller's own provider auth.
    for path in ["/models", "/v1/models"] {
        let response = app
            .clone()
            .oneshot(
                Request::get(path)
                    .header(AUTHORIZATION, "Bearer anonymous-user")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.headers()[axum::http::header::CACHE_CONTROL],
            "no-store"
        );
        assert_eq!(
            response.into_body().collect().await.unwrap().to_bytes(),
            "Bearer anonymous-user"
        );
    }
    daemon_task.abort();
    provider_task.abort();
}

fn admission_challenge(role: ComponentRole) -> ChallengeRequest {
    let identity = MachineIdentity::generate().unwrap().identity;
    ChallengeRequest {
        initiator: crate::daemon::common::control::descriptor(role),
        initiator_instance_id: "admission-peer".into(),
        initiator_public_identity: identity.public_identity(),
        initiator_fingerprint: identity.fingerprint(),
        initiator_nonce: ChallengeRecord::generate(1, 1).unwrap().challenge().nonce,
    }
}

fn network_daemon_state() -> Arc<DaemonState> {
    let mut state = test_daemon_state(false, "", GatewayConfig::default());
    Arc::get_mut(&mut state).unwrap().loopback_listener = false;
    state
}

async fn issue_status(state: &Arc<DaemonState>, peer: [u8; 4], role: ComponentRole) -> StatusCode {
    issue_challenge(
        State(Arc::clone(state)),
        IpAddr::from(peer),
        Json(admission_challenge(role)),
    )
    .await
    .status()
}

#[tokio::test(start_paused = true)]
async fn challenge_request_ceiling_limits_transport_peers_before_polling_bodies() {
    let state = test_daemon_state(false, "", GatewayConfig::default());
    let app = Router::new()
        .route("/", post(|| async { StatusCode::NO_CONTENT }))
        .layer(from_fn_with_state(Arc::clone(&state), limit_challenges));
    let request = |peer: [u8; 4], port: u16| {
        Request::post("/")
            .extension(ConnectInfo(SocketAddr::from((peer, port))))
            .body(Body::empty())
            .unwrap()
    };
    // Clients that differ only by port share one peer budget.
    for port in 1..=CHALLENGES_PER_PEER_WINDOW {
        assert_eq!(
            app.clone()
                .oneshot(request([192, 0, 2, 1], port as u16))
                .await
                .unwrap()
                .status(),
            StatusCode::NO_CONTENT,
            "request {port}"
        );
    }
    let response = app
        .clone()
        .oneshot(
            Request::post("/")
                .extension(ConnectInfo(SocketAddr::from(([192, 0, 2, 1], 65535))))
                .header("x-forwarded-for", "192.0.2.99")
                .body(Body::from_stream(futures_util::stream::poll_fn(
                    |_| -> std::task::Poll<Option<Result<Bytes, std::io::Error>>> {
                        panic!("rate-limited challenge body polled")
                    },
                )))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    assert_eq!(response.headers()[RETRY_AFTER], "15");
    assert_eq!(
        app.clone()
            .oneshot(request([192, 0, 2, 2], 1))
            .await
            .unwrap()
            .status(),
        StatusCode::NO_CONTENT
    );
    tokio::time::advance(Duration::from_millis(CHALLENGE_LIFETIME_MS)).await;
    assert_eq!(
        app.oneshot(request([192, 0, 2, 1], 1))
            .await
            .unwrap()
            .status(),
        StatusCode::NO_CONTENT
    );
}

#[tokio::test(start_paused = true)]
async fn challenge_peer_tracking_is_bounded_and_expired_entries_are_reclaimed() {
    let state = test_daemon_state(false, "", GatewayConfig::default());
    let now = tokio::time::Instant::now();
    *lock(&state.challenge_peers) = (0..MAX_CHALLENGE_PEERS)
        .map(|index| (IpAddr::V4(Ipv4Addr::from(index as u32)), (now, 1)))
        .collect();
    let app = Router::new()
        .route("/", post(|| async { StatusCode::NO_CONTENT }))
        .layer(from_fn_with_state(Arc::clone(&state), limit_challenges));
    let request = || {
        Request::post("/")
            .extension(ConnectInfo("192.0.2.1:1".parse::<SocketAddr>().unwrap()))
            .body(Body::empty())
            .unwrap()
    };
    assert_eq!(
        app.clone().oneshot(request()).await.unwrap().status(),
        StatusCode::TOO_MANY_REQUESTS
    );
    assert_eq!(lock(&state.challenge_peers).len(), MAX_CHALLENGE_PEERS);
    tokio::time::advance(Duration::from_millis(CHALLENGE_LIFETIME_MS)).await;
    assert_eq!(
        app.oneshot(request()).await.unwrap().status(),
        StatusCode::NO_CONTENT
    );
    assert_eq!(lock(&state.challenge_peers).len(), 1);
}

#[tokio::test]
async fn routers_built_from_one_daemon_share_the_request_ceiling() {
    let state = test_daemon_state(false, "", GatewayConfig::default());
    // Each router the daemon builds shares the one counter on `DaemonState`.
    let plain = router(Arc::clone(&state));
    let encrypted = router(Arc::clone(&state));
    let request = || {
        Request::get(crate::daemon::common::socket::MCP_SOCKET_PATH)
            .extension(ConnectInfo("127.0.0.1:1".parse::<SocketAddr>().unwrap()))
            .body(Body::empty())
            .unwrap()
    };
    for index in 0..CHALLENGES_PER_PEER_WINDOW {
        let app = if index % 2 == 0 { &plain } else { &encrypted };
        assert_ne!(
            app.clone().oneshot(request()).await.unwrap().status(),
            StatusCode::TOO_MANY_REQUESTS,
            "request {index}"
        );
    }
    assert_eq!(
        encrypted.oneshot(request()).await.unwrap().status(),
        StatusCode::TOO_MANY_REQUESTS
    );
}

#[test]
fn challenge_admission_uses_the_transport_peer_only() {
    let plain = Request::get("/")
        .extension(ConnectInfo("192.0.2.8:1".parse::<SocketAddr>().unwrap()))
        .header("x-forwarded-for", "192.0.2.99")
        .body(Body::empty())
        .unwrap();
    assert_eq!(challenge_peer(&plain), IpAddr::from([192, 0, 2, 8]));
    let unknown = Request::get("/").body(Body::empty()).unwrap();
    assert_eq!(challenge_peer(&unknown), IpAddr::V4(Ipv4Addr::UNSPECIFIED));
}

#[test]
fn challenge_rejection_diagnostics_name_the_reason_and_counts() {
    let budget = ChallengeBudget::for_role(ComponentRole::Worker, false).unwrap();
    let usage = ChallengeUsage {
        budget,
        pool_pending: 70,
        peer_pending: 64,
    };
    assert_eq!(
        challenge_rejection_diagnostic(ChallengeRejection::PeerLimit, Some(usage)),
        "peer_limit: worker challenge; peer pending 64/64; pool pending 70/128"
    );
    assert_eq!(
        challenge_rejection_diagnostic(ChallengeRejection::PeerRate, None),
        "peer_rate: 512 control connections per peer in 15000 ms"
    );
    assert_eq!(
        challenge_rejection_diagnostic(ChallengeRejection::PeerTableFull, None),
        "peer_table_full: 1024 peers tracked"
    );
}

#[tokio::test]
async fn network_listener_caps_mcp_challenges_per_peer() {
    let state = network_daemon_state();
    for index in 0..MAX_PENDING_MCP_CHALLENGES_PER_PEER {
        assert_eq!(
            issue_status(&state, [192, 0, 2, 1], ComponentRole::Mcp).await,
            StatusCode::OK,
            "challenge {index}"
        );
    }
    assert_eq!(
        issue_status(&state, [192, 0, 2, 1], ComponentRole::Mcp).await,
        StatusCode::TOO_MANY_REQUESTS
    );
    assert_eq!(
        issue_status(&state, [192, 0, 2, 2], ComponentRole::Mcp).await,
        StatusCode::OK
    );
}

#[tokio::test]
async fn network_listener_caps_each_peer_at_its_share_of_the_pool() {
    let state = network_daemon_state();
    for index in 0..MAX_PENDING_WORKER_CHALLENGES_PER_PEER {
        assert_eq!(
            issue_status(&state, [192, 0, 2, 1], ComponentRole::Worker).await,
            StatusCode::OK,
            "challenge {index}"
        );
    }
    assert_eq!(
        issue_status(&state, [192, 0, 2, 1], ComponentRole::Worker).await,
        StatusCode::TOO_MANY_REQUESTS
    );
    // Other peers and the other role keep their own budgets.
    assert_eq!(
        issue_status(&state, [192, 0, 2, 2], ComponentRole::Worker).await,
        StatusCode::OK
    );
    assert_eq!(
        issue_status(&state, [192, 0, 2, 1], ComponentRole::Mcp).await,
        StatusCode::OK
    );
    // An answered or abandoned challenge frees its slot at once.
    let freed = *lock(&state.challenges)
        .iter()
        .find(|(_, pending)| {
            pending.peer == IpAddr::from([192, 0, 2, 1])
                && pending.request.initiator.role == ComponentRole::Worker
        })
        .unwrap()
        .0;
    lock(&state.challenges).remove(&freed);
    assert_eq!(
        issue_status(&state, [192, 0, 2, 1], ComponentRole::Worker).await,
        StatusCode::OK
    );
}

#[tokio::test]
async fn pending_limit_rejections_suggest_when_to_retry() {
    let state = network_daemon_state();
    for _ in 0..MAX_PENDING_WORKER_CHALLENGES_PER_PEER {
        assert_eq!(
            issue_status(&state, [192, 0, 2, 1], ComponentRole::Worker).await,
            StatusCode::OK
        );
    }
    let response = issue_challenge(
        State(Arc::clone(&state)),
        IpAddr::from([192, 0, 2, 1]),
        Json(admission_challenge(ComponentRole::Worker)),
    )
    .await;
    assert_eq!(response.status(), StatusCode::TOO_MANY_REQUESTS);
    let body = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    let body: serde_json::Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(body["error"]["retry_after_ms"], CHALLENGE_RETRY_AFTER_MS);
    assert_eq!(
        body["error"]["message"],
        "too many pending authentication challenges"
    );
}

#[tokio::test]
async fn loopback_listener_lets_its_only_peer_use_the_whole_pool() {
    let state = test_daemon_state(false, "", GatewayConfig::default());
    assert!(state.loopback_listener);
    for index in 0..MAX_PENDING_WORKER_CHALLENGES {
        assert_eq!(
            issue_status(&state, [127, 0, 0, 1], ComponentRole::Worker).await,
            StatusCode::OK,
            "challenge {index}"
        );
    }
    assert_eq!(
        issue_status(&state, [127, 0, 0, 1], ComponentRole::Worker).await,
        StatusCode::TOO_MANY_REQUESTS
    );
}

#[test]
fn reserve_challenge_slot_reports_which_limit_was_reached() {
    let peer = IpAddr::from([192, 0, 2, 1]);
    let other = IpAddr::from([192, 0, 2, 2]);
    let pending = |role, peer| PendingChallenge {
        request: admission_challenge(role),
        record: ChallengeRecord::generate(1_000, CHALLENGE_LIFETIME_MS).unwrap(),
        peer,
    };
    let mut challenges = HashMap::new();
    let network = ChallengeBudget::for_role(ComponentRole::Worker, false).unwrap();
    assert_eq!(network.per_peer, MAX_PENDING_WORKER_CHALLENGES_PER_PEER);
    for _ in 0..network.per_peer {
        let entry = pending(ComponentRole::Worker, peer);
        challenges.insert(entry.record.challenge().id, entry);
    }
    let (rejection, usage) = reserve_challenge_slot(&mut challenges, 1_000, network, peer)
        .expect_err("peer share is full");
    assert_eq!(rejection, ChallengeRejection::PeerLimit);
    assert_eq!(
        (usage.peer_pending, usage.pool_pending),
        (network.per_peer, network.per_peer)
    );
    while challenges.len() < MAX_PENDING_WORKER_CHALLENGES {
        let entry = pending(ComponentRole::Worker, other);
        challenges.insert(entry.record.challenge().id, entry);
    }
    let third = IpAddr::from([192, 0, 2, 3]);
    let (rejection, usage) = reserve_challenge_slot(&mut challenges, 1_000, network, third)
        .expect_err("worker pool is full");
    assert_eq!(rejection, ChallengeRejection::WorkerPool);
    assert_eq!(usage.pool_pending, MAX_PENDING_WORKER_CHALLENGES);
    let mcp = ChallengeBudget::for_role(ComponentRole::Mcp, false).unwrap();
    assert!(reserve_challenge_slot(&mut challenges, 1_000, mcp, third).is_ok());
    // Expired challenges free their slots.
    assert!(
        reserve_challenge_slot(
            &mut challenges,
            1_000 + CHALLENGE_LIFETIME_MS,
            network,
            peer
        )
        .is_ok()
    );
    assert!(challenges.is_empty());
    assert!(ChallengeBudget::for_role(ComponentRole::Daemon, true).is_none());
}

#[test]
fn challenge_rejections_have_distinct_reasons() {
    let reasons = [
        ChallengeRejection::PeerRate,
        ChallengeRejection::PeerTableFull,
        ChallengeRejection::PeerLimit,
        ChallengeRejection::McpPool,
        ChallengeRejection::WorkerPool,
    ];
    assert_eq!(reasons.len(), ChallengeRejection::COUNT);
    let names: std::collections::HashSet<_> = reasons.iter().map(|r| r.as_str()).collect();
    assert_eq!(names.len(), reasons.len());
    for (index, reason) in reasons.iter().enumerate() {
        assert_eq!(*reason as usize, index);
    }
}

async fn enroll_test_mcp(
    state: &Arc<DaemonState>,
    origin: &str,
    identity: &MachineIdentity,
    token: &str,
    session: &str,
) -> Response<Body> {
    let credential = RouteCredential::parse(token.to_owned()).unwrap();
    let control = control_client().unwrap();
    let handshake = begin_handshake(
        &control,
        origin,
        ComponentRole::Mcp,
        identity,
        session,
        Some(credential.digest()),
    )
    .await
    .unwrap();
    let worker_network = WorkerNetworkHintProof::sign(
        WorkerNetworkHint::new("127.0.0.1", None).unwrap(),
        &handshake.proof.transcript.daemon_target,
        session,
        &handshake.proof.transcript.challenge_id,
        &identity.fingerprint(),
        identity,
    )
    .unwrap();
    register_mcp(
        State(Arc::clone(state)),
        HeaderMap::from_iter([(
            HeaderName::from_static(CLIENT_TOKEN_HEADER),
            HeaderValue::from_str(token).unwrap(),
        )]),
        Json(McpRegisterRequest {
            proof: handshake.proof,
            worker_network,
        }),
    )
    .await
}

#[tokio::test]
async fn open_enrollment_binds_new_tokens_without_allowlist_and_prevents_route_takeover() {
    for pass_through in [false, true] {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let origin = format!("http://{}", listener.local_addr().unwrap());
        let first = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0xa1; 32]);
        let second = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0xa2; 32]);
        let state = test_daemon_state_at(
            pass_through,
            &first,
            GatewayConfig::default(),
            origin.clone(),
        );
        let server = tokio::spawn({
            let state = Arc::clone(&state);
            async move { axum::serve(listener, router(state)).await.unwrap() }
        });
        let app = router(Arc::clone(&state));
        let identity = MachineIdentity::generate().unwrap().identity;
        let other_identity = MachineIdentity::generate().unwrap().identity;
        for (token, machine, session) in [
            (&first, &identity, "first"),
            (&second, &other_identity, "second"),
        ] {
            // An unbound credential passes through from the request head, before reading even
            // one body frame.
            let body = Body::from_stream(futures_util::stream::poll_fn(
                |_| -> std::task::Poll<Option<Result<bytes::Bytes, std::io::Error>>> {
                    panic!("unregistered request body polled")
                },
            ));
            let response = app
                .clone()
                .oneshot(
                    Request::post("/hooks/pi")
                        .header(CLIENT_TOKEN_HEADER, token)
                        .body(body)
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            assert_eq!(
                response.into_body().collect().await.unwrap().to_bytes(),
                HookRoute::Pi.pass_through_body()
            );
            let response = enroll_test_mcp(&state, &origin, machine, token, session).await;
            assert_eq!(response.status(), StatusCode::OK);
            let response: McpRegisterResponse =
                serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                    .unwrap();
            assert_eq!(
                matches!(response.directive, BrokerDirective::UsePassThrough),
                pass_through
            );
            assert_eq!(
                matches!(response.directive, BrokerDirective::LaunchWorker { .. }),
                !pass_through
            );
            let response = app
                .clone()
                .oneshot(
                    Request::post("/hooks/pi")
                        .header(CLIENT_TOKEN_HEADER, token)
                        .body(Body::from("{}"))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
        }
        // The coded rejection tells the MCP client to serve without a route instead of retrying.
        async fn assert_rejected(response: Response<Body>) {
            assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
            let body: serde_json::Value =
                serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                    .unwrap();
            assert_eq!(body["error"]["code"], ROUTE_CREDENTIAL_REJECTED_CODE);
        }
        assert_rejected(
            enroll_test_mcp(&state, &origin, &other_identity, &first, "takeover").await,
        )
        .await;
        // Replacement tokens for the same identity join its route without another launch.
        let activations = lock(&state.activations).len();
        let mut sessions = vec!["first".to_owned()];
        for byte in [0xa3, 0xa4, 0xa5] {
            let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([byte; 32]);
            let session = format!("joined-{byte:x}");
            let response = enroll_test_mcp(&state, &origin, &identity, &token, &session).await;
            assert_eq!(response.status(), StatusCode::OK);
            let response: McpRegisterResponse =
                serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                    .unwrap();
            assert_eq!(
                matches!(response.directive, BrokerDirective::UsePassThrough),
                pass_through
            );
            assert!(!matches!(
                response.directive,
                BrokerDirective::LaunchWorker { .. }
            ));
            let response = app
                .clone()
                .oneshot(
                    Request::post("/hooks/pi")
                        .header(CLIENT_TOKEN_HEADER, &token)
                        .body(Body::from("{}"))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            sessions.push(session);
        }
        assert_eq!(lock(&state.activations).len(), activations);
        let over_limit = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0xa6; 32]);
        assert_rejected(enroll_test_mcp(&state, &origin, &identity, &over_limit, "over").await)
            .await;
        for session in sessions {
            state
                .registry
                .release_mcp(
                    identity.fingerprint(),
                    &McpSessionId::new(session).unwrap(),
                    u64::MAX,
                )
                .unwrap();
        }
        let response = app
            .oneshot(
                Request::post("/hooks/pi")
                    .header(CLIENT_TOKEN_HEADER, &first)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        // With every session released the token is still bound; outside strict mode it passes
        // through like an unbound token instead of returning a 503 that harnesses retry forever.
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.into_body().collect().await.unwrap().to_bytes(),
            HookRoute::Pi.pass_through_body()
        );
        if pass_through {
            assert!(lock(&state.activations).is_empty());
        }
        server.abort();
    }
}

#[test]
fn worker_endpoint_rejects_bind_only_and_non_origin_values() {
    assert!(validate_worker_endpoint("http://127.0.0.1:1234", None).is_ok());
    assert!(validate_worker_endpoint("http://0.0.0.0:1234", None).is_err());
    assert!(validate_worker_endpoint("http://127.0.0.1:1234/path", None).is_err());
    assert!(validate_worker_endpoint("http://127.0.0.1", None).is_err());
    assert!(validate_worker_endpoint("http://192.0.2.2:1234", None).is_err());
    assert!(validate_worker_endpoint("https://192.0.2.2:1234", Some("root")).is_ok());
}

#[test]
fn public_credential_requires_exactly_one_valid_value() {
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([7_u8; 32]);
    let mut headers = HeaderMap::new();
    assert!(public_credential(&headers).expect("absent").is_none());
    headers.insert(
        CLIENT_TOKEN_HEADER,
        HeaderValue::from_str(&token).expect("header"),
    );
    assert!(public_credential(&headers).expect("present").is_some());
    let mut malformed = HeaderMap::new();
    malformed.insert(CLIENT_TOKEN_HEADER, HeaderValue::from_static("short"));
    assert!(public_credential(&malformed).is_err());
    headers.append(
        CLIENT_TOKEN_HEADER,
        HeaderValue::from_str(&token).expect("header"),
    );
    assert!(public_credential(&headers).is_err());

    let mut non_utf8 = HeaderMap::new();
    non_utf8.insert(
        CLIENT_TOKEN_HEADER,
        HeaderValue::from_bytes(&[0xff]).expect("opaque header value"),
    );
    assert!(public_credential(&non_utf8).is_err());
}

#[test]
fn daemon_tls_parsing_rejects_malformed_and_incomplete_pem_material() {
    assert!(decode_pem_blocks(&[0xff], "CERTIFICATE").is_err());
    assert!(decode_pem_blocks(b"-----BEGIN CERTIFICATE-----", "CERTIFICATE").is_err());
    assert!(
        decode_pem_blocks(
            b"-----BEGIN CERTIFICATE-----!-----END CERTIFICATE-----",
            "CERTIFICATE"
        )
        .is_err()
    );
    assert!(
        decode_pem_blocks(
            b"-----BEGIN CERTIFICATE-----\n-----END CERTIFICATE-----",
            "CERTIFICATE"
        )
        .is_err()
    );

    let directory = tempfile::tempdir().unwrap();
    let certificate = directory.path().join("certificate.pem");
    let key = directory.path().join("key.pem");
    std::fs::write(&certificate, b"no certificate blocks").unwrap();
    std::fs::write(&key, b"no key blocks").unwrap();
    assert!(load_tls_config(&certificate, &key).is_err());
    std::fs::write(
        &certificate,
        b"-----BEGIN CERTIFICATE-----AQ==-----END CERTIFICATE-----",
    )
    .unwrap();
    assert!(load_tls_config(&certificate, &key).is_err());
    std::fs::write(
        &key,
        b"-----BEGIN PRIVATE KEY-----AQ==-----END PRIVATE KEY-----\n-----BEGIN PRIVATE KEY-----Ag==-----END PRIVATE KEY-----",
    )
    .unwrap();
    assert!(load_tls_config(&certificate, &key).is_err());
}

#[test]
fn worker_activation_helpers_cover_remote_and_rejected_endpoint_shapes() {
    let loopback = fresh_launch(WorkerNetworkHint::new("localhost", None).unwrap()).unwrap();
    assert_eq!(loopback.bind_ip, Ipv4Addr::LOCALHOST);
    assert_eq!(loopback.port, 0);
    assert!(loopback.advertise_address.is_none());

    let remote = fresh_launch(WorkerNetworkHint::new("worker.example", Some(9443)).unwrap())
        .expect("remote worker launch");
    assert_eq!(remote.bind_ip, Ipv4Addr::UNSPECIFIED);
    assert_eq!(remote.advertise_address.as_deref(), Some("worker.example"));
    let activation = Activation {
        fingerprint: MachineIdentity::generate().unwrap().identity.fingerprint(),
        secret_digest: TokenDigest::from_token(b"secret"),
        deadline_unix_ms: u64::MAX,
        bind_ip: remote.bind_ip,
        port: remote.port,
        advertise_address: remote.advertise_address,
        consumed: false,
    };
    assert!(activation_endpoint_matches(
        "https://worker.example:9443",
        &activation
    ));
    assert!(!activation_endpoint_matches("not a URL", &activation));
    assert!(!activation_endpoint_matches(
        "https://worker.example",
        &activation
    ));
    assert!(!activation_endpoint_matches(
        "http://worker.example:9443",
        &activation
    ));
    assert!(ChallengeBudget::for_role(ComponentRole::Daemon, false).is_none());
}

#[tokio::test]
async fn forwarding_rejects_invalid_destinations_and_worker_credentials_before_io() {
    let client = pooled_client().unwrap();
    let invalid_destination = forward(
        &client,
        Request::post("/").body(Body::empty()).unwrap(),
        "http://[invalid",
        None,
        None,
        &GatewayConfig::default(),
        false,
    )
    .await;
    assert_eq!(
        invalid_destination.response.status(),
        StatusCode::BAD_GATEWAY
    );
    assert!(matches!(
        invalid_destination.failure,
        Some(ForwardFailure::InvalidDestination)
    ));

    let invalid_credential = forward(
        &client,
        Request::post("/").body(Body::empty()).unwrap(),
        "http://127.0.0.1:1",
        Some((
            HeaderName::from_static(WORKER_TOKEN_HEADER),
            "bad\nvalue".into(),
        )),
        None,
        &GatewayConfig::default(),
        false,
    )
    .await;
    assert_eq!(
        invalid_credential.response.status(),
        StatusCode::INTERNAL_SERVER_ERROR
    );
    assert!(invalid_credential.failure.is_none());
}

#[tokio::test]
async fn worker_response_body_errors_trigger_the_route_callback_once() {
    use std::sync::atomic::{AtomicUsize, Ordering};

    let calls = Arc::new(AtomicUsize::new(0));
    let observed = Arc::clone(&calls);
    let frames = futures_util::stream::iter([
        Ok(hyper::body::Frame::data(Bytes::from_static(b"prefix"))),
        Err(std::io::Error::new(
            std::io::ErrorKind::ConnectionReset,
            "body failed",
        )),
        Err(std::io::Error::new(
            std::io::ErrorKind::BrokenPipe,
            "second failure",
        )),
    ]);
    let mut body = ErrorObservedBody {
        body: http_body_util::StreamBody::new(frames),
        on_error: Some(move |error: &std::io::Error| {
            assert_eq!(error.kind(), std::io::ErrorKind::ConnectionReset);
            observed.fetch_add(1, Ordering::SeqCst);
        }),
    };
    assert_eq!(
        body.frame().await.unwrap().unwrap().into_data().unwrap(),
        "prefix"
    );
    let error = body.frame().await.unwrap().unwrap_err();
    assert_eq!(error.kind(), std::io::ErrorKind::ConnectionReset);
    assert_eq!(error.to_string(), "body failed");
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert_eq!(
        body.frame().await.unwrap().unwrap_err().kind(),
        std::io::ErrorKind::BrokenPipe
    );
    assert_eq!(calls.load(Ordering::SeqCst), 1);
    assert!(body.frame().await.is_none());
    assert_eq!(calls.load(Ordering::SeqCst), 1);
}

#[test]
fn worker_response_error_chain_reports_io_and_h2_without_private_error_text() {
    #[derive(Debug)]
    struct PrivateError(std::io::Error);
    impl std::fmt::Display for PrivateError {
        fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            panic!("private error messages must never be formatted");
        }
    }
    impl StdError for PrivateError {
        fn source(&self) -> Option<&(dyn StdError + 'static)> {
            Some(&self.0)
        }
    }
    let error = PrivateError(std::io::Error::new(
        std::io::ErrorKind::ConnectionReset,
        "private-token-and-payload",
    ));
    assert_eq!(
        transport_error_chain(&error),
        "other -> io:ConnectionReset -> other"
    );
    let os_error = std::io::Error::from_raw_os_error(12345);
    assert!(transport_error_chain(&os_error).ends_with(":os_code=12345"));
    let protocol = h2::Error::from(h2::Reason::from(0xfeed));
    assert_eq!(
        transport_error_chain(&protocol),
        "h2:protocol:reason=65261:remote=false"
    );
    let wrapped_protocol = std::io::Error::other(h2::Error::from(h2::Reason::CANCEL));
    assert_eq!(
        transport_error_chain(&wrapped_protocol),
        "io:Other -> h2:protocol:reason=8:remote=false"
    );
}

#[tokio::test]
async fn worker_response_error_chain_retains_http2_io_kind() {
    let (client, peer) = tokio::io::duplex(64);
    drop(peer);
    let error = match h2::client::handshake(client).await {
        Err(error) => error,
        Ok((_sender, connection)) => connection.await.unwrap_err(),
    };
    assert_eq!(
        error.get_io().expect("HTTP/2 transport failure").kind(),
        std::io::ErrorKind::BrokenPipe
    );
    assert_eq!(
        transport_error_chain(&error),
        "h2:io:reason=none:remote=false -> io:BrokenPipe"
    );
}

#[test]
fn worker_response_error_chain_bounds_cyclic_sources() {
    #[derive(Debug)]
    struct CyclicError;
    impl std::fmt::Display for CyclicError {
        fn fmt(&self, _: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            panic!("private error messages must never be formatted");
        }
    }
    impl StdError for CyclicError {
        fn source(&self) -> Option<&(dyn StdError + 'static)> {
            Some(self)
        }
    }
    let chain = transport_error_chain(&CyclicError);
    let mut expected = vec!["other"; 8];
    expected.push("truncated");
    assert_eq!(chain.split(" -> ").collect::<Vec<_>>(), expected);
}

/// Checks real HTTP/2 reset details and omitted causes on non-body JSONL records.
#[tokio::test]
async fn worker_response_body_failure_logs_the_transport_cause() {
    const CHILD_ENV: &str = "NEMO_RELAY_TEST_WORKER_BODY_ERROR_LOG_CHILD";
    if std::env::var_os(CHILD_ENV).is_none() {
        let output = tokio::time::timeout(
            Duration::from_secs(30),
            tokio::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "daemon::broker::server::tests::worker_response_body_failure_logs_the_transport_cause",
                    "--nocapture",
                ])
                .env(CHILD_ENV, "1")
                .kill_on_drop(true)
                .output(),
        )
        .await
        .expect("body-error logging child timed out")
        .unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    use nemo_relay_logging::{
        FileLogSinkConfig, LogFormat, LogLevel, LogSinkConfig, LoggingConfig, init_logging,
    };
    let directory = tempfile::tempdir().unwrap();
    let log_path = directory.path().join("body-error.jsonl");
    let logging = init_logging(&LoggingConfig {
        level: LogLevel::Info,
        stderr_enabled: false,
        sinks: vec![LogSinkConfig::File(FileLogSinkConfig {
            path: log_path.clone(),
            level: LogLevel::Info,
            format: LogFormat::Jsonl,
            ..FileLogSinkConfig::default()
        })],
        ..LoggingConfig::default()
    })
    .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let (reset, reset_requested) = tokio::sync::oneshot::channel();
    let worker_task = tokio::spawn(async move {
        let (socket, _) = listener.accept().await.unwrap();
        let mut connection = h2::server::handshake(socket).await.unwrap();
        let (request, mut response) = connection.accept().await.unwrap().unwrap();
        let reset_task = tokio::spawn(async move {
            let mut request_body = request.into_body();
            while let Some(data) = request_body.data().await {
                let data = data.unwrap();
                request_body
                    .flow_control()
                    .release_capacity(data.len())
                    .unwrap();
            }
            let mut body = response.send_response(Response::new(()), false).unwrap();
            body.send_data(Bytes::from_static(b"private-response-sentinel"), false)
                .unwrap();
            reset_requested.await.unwrap();
            body.send_reset(h2::Reason::CANCEL);
        });
        while connection.accept().await.is_some() {}
        reset_task.await.unwrap();
    });
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x79; 32]);
    let credential = RouteCredential::parse(token.clone()).unwrap();
    let state = test_daemon_state(false, &token, GatewayConfig::default());
    let fingerprint = MachineIdentity::generate().unwrap().identity.fingerprint();
    let launch = fresh_launch(WorkerNetworkHint::new("127.0.0.1", None).unwrap()).unwrap();
    let activation_id = launch.activation_id.clone();
    state
        .registry
        .register_mcp(
            McpRegistration {
                fingerprint,
                token_digest: credential.digest(),
                session_id: McpSessionId::new("body-error-session").unwrap(),
                lease_expires_at_unix_ms: u64::MAX,
            },
            launch,
        )
        .unwrap();
    let target = Arc::new(
        WorkerTarget::with_shared_client(
            "body-error-worker",
            endpoint,
            SensitiveString::new("private-worker-token-sentinel").unwrap(),
            state.worker_clients.client(None).unwrap(),
        )
        .unwrap(),
    );
    state
        .registry
        .mark_worker_ready(fingerprint, &activation_id, Arc::clone(&target))
        .unwrap();
    let response = router(Arc::clone(&state))
        .oneshot(
            Request::post("/v1/responses?key=private-query-sentinel")
                .header(CLIENT_TOKEN_HEADER, &token)
                .body(Body::from("private-request-sentinel"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let mut body = response.into_body();
    assert_eq!(
        body.frame().await.unwrap().unwrap().into_data().unwrap(),
        "private-response-sentinel"
    );
    reset.send(()).unwrap();
    assert!(
        body.collect().await.is_err(),
        "the original stream error must still reach the caller"
    );
    assert!(
        !target.control_available(),
        "existing failure recovery must remain intact"
    );
    worker_task.abort();
    for reason in ["transport_error", "worker_route_rejected"] {
        handle_worker_communication_failure(&state, fingerprint, "body-error-worker", reason, None);
    }
    logging.shutdown();
    let logs = std::fs::read_to_string(log_path).unwrap();
    let records: Vec<serde_json::Value> = logs
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let failures: Vec<_> = records
        .iter()
        .filter(|record| record["event"] == "worker_communication_failed")
        .collect();
    assert_eq!(failures.len(), 3);
    for reason in ["transport_error", "worker_route_rejected"] {
        let fields = failures
            .iter()
            .find(|record| record["fields"]["reason"] == reason)
            .unwrap()["fields"]
            .as_object()
            .unwrap();
        assert!(
            !fields.contains_key("error_chain"),
            "non-body failure must omit error_chain: {fields:?}"
        );
        assert_eq!(fields["worker_id"], "body-error-worker");
        assert_eq!(fields["route_mode"], "pass_through");
    }
    let fields = &failures
        .iter()
        .find(|record| record["fields"]["reason"] == "response_body_error")
        .unwrap()["fields"];
    assert_eq!(fields["reason"], "response_body_error");
    assert_eq!(fields["worker_id"], "body-error-worker");
    let chain = fields["error_chain"]
        .as_str()
        .expect("body failures must retain transport causes");
    assert!(chain.contains("h2:reset:reason=8:remote=true"), "{chain}");
    for secret in [
        &token,
        "private-worker-token-sentinel",
        "private-query-sentinel",
        "private-request-sentinel",
        "private-response-sentinel",
    ] {
        assert!(
            !logs.contains(secret),
            "operational records exposed request data"
        );
    }
}

#[test]
fn responses_websocket_probe_is_narrow() {
    let probe = Request::get("/backend-api/codex/responses")
        .header(axum::http::header::UPGRADE, "WebSocket")
        .body(Body::empty())
        .expect("probe");
    assert!(responses_websocket_probe(&probe));

    let ordinary = Request::get("/backend-api/codex/responses")
        .body(Body::empty())
        .expect("ordinary GET");
    assert!(!responses_websocket_probe(&ordinary));
    assert!(!public_method_allowed(
        ordinary.method(),
        ordinary.uri().path()
    ));
    assert!(public_method_allowed(
        &Method::POST,
        "/backend-api/codex/responses"
    ));
    assert!(public_method_allowed(&Method::GET, "/v1/models"));
    assert!(!public_method_allowed(&Method::POST, "/v1/models"));
}

#[test]
fn unavailable_response_includes_retry_after() {
    let response = unavailable_response();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(response.headers().get(RETRY_AFTER).unwrap(), "1");
}

#[tokio::test]
async fn global_pass_through_authenticates_and_forwards_only_provider_headers() {
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x11_u8; 32]);
    let captured: CapturedProviderRequest = Arc::new(std::sync::Mutex::new(None));
    let provider = Router::new()
        .route(
            "/v1/responses",
            post(
                |State(captured): State<CapturedProviderRequest>,
                 request: Request<Body>| async move {
                    let (parts, body) = request.into_parts();
                    let body = axum::body::to_bytes(body, usize::MAX)
                        .await
                        .expect("provider request body");
                    *captured.lock().expect("capture provider request") =
                        Some((parts.headers, body));
                    Response::builder()
                        .status(StatusCode::CREATED)
                        .header("x-provider-result", "preserved")
                        .body(Body::from("raw provider response"))
                        .expect("provider response")
                },
            ),
        )
        .with_state(Arc::clone(&captured));
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind provider");
    let address = listener.local_addr().expect("provider address");
    let provider_task = tokio::spawn(async move {
        axum::serve(listener, provider)
            .await
            .expect("serve provider");
    });
    let state = test_daemon_state(
        true,
        &token,
        GatewayConfig {
            openai_base_url: format!("http://{address}"),
            openai_auth_header: Some("Bearer configured-provider".into()),
            ..GatewayConfig::default()
        },
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    // The challenge transcript must name the same origin as the serving daemon.
    let mut state = state;
    Arc::get_mut(&mut state).unwrap().public_origin = origin.clone();
    let server = tokio::spawn({
        let state = Arc::clone(&state);
        async move { axum::serve(listener, router(state)).await.unwrap() }
    });
    let identity = MachineIdentity::generate().unwrap().identity;
    assert_eq!(
        enroll_test_mcp(&state, &origin, &identity, &token, "pass-through")
            .await
            .status(),
        StatusCode::OK
    );
    let app = router(state);

    let response = app
        .clone()
        .oneshot(
            Request::post("/v1/responses")
                .header(CLIENT_TOKEN_HEADER, &token)
                .header("x-nemo-relay-session-id", "untrusted-private-header")
                .header("x-provider-feature", "preserved")
                .body(Body::from("provider request bytes"))
                .expect("public request"),
        )
        .await
        .expect("public response");
    assert_eq!(response.status(), StatusCode::CREATED);
    assert_eq!(response.headers()["x-provider-result"], "preserved");
    assert_eq!(
        response
            .into_body()
            .collect()
            .await
            .expect("provider response body")
            .to_bytes(),
        "raw provider response"
    );
    let (headers, body) = captured
        .lock()
        .expect("captured provider request")
        .take()
        .expect("provider received request");
    assert_eq!(headers[AUTHORIZATION], "Bearer configured-provider");
    assert_eq!(headers["x-provider-feature"], "preserved");
    assert!(!headers.contains_key(CLIENT_TOKEN_HEADER));
    assert!(!headers.contains_key("x-nemo-relay-session-id"));
    assert_eq!(body, "provider request bytes");

    let hook = app
        .clone()
        .oneshot(
            Request::post("/hooks/claude-code")
                .header(CLIENT_TOKEN_HEADER, &token)
                .body(Body::from("{}"))
                .expect("hook request"),
        )
        .await
        .expect("hook response");
    assert_eq!(hook.status(), StatusCode::OK);
    assert_eq!(
        hook.into_body()
            .collect()
            .await
            .expect("hook body")
            .to_bytes(),
        HookRoute::Claude.pass_through_body()
    );

    for request in [
        Request::get("/v1/responses")
            .header(CLIENT_TOKEN_HEADER, &token)
            .body(Body::empty())
            .expect("disallowed method"),
        Request::post("/not-a-route")
            .header(CLIENT_TOKEN_HEADER, &token)
            .body(Body::empty())
            .expect("unknown route"),
    ] {
        let response = app.clone().oneshot(request).await.expect("response");
        assert!(matches!(
            response.status(),
            StatusCode::METHOD_NOT_ALLOWED | StatusCode::NOT_FOUND
        ));
    }
    provider_task.abort();
    server.abort();
}

#[tokio::test]
async fn worker_response_head_timeout_preserves_the_route_and_next_request() {
    let response_timeout = Duration::from_secs(60);
    for require_worker in [false, true] {
        let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x75_u8; 32]);
        let credential = RouteCredential::parse(token.clone()).unwrap();
        let mut state = test_daemon_state(
            false,
            &token,
            GatewayConfig {
                response_timeout_secs: response_timeout.as_secs(),
                ..GatewayConfig::default()
            },
        );
        Arc::get_mut(&mut state).unwrap().registry =
            Registry::new(false).with_require_worker(require_worker);
        let fingerprint = MachineIdentity::generate().unwrap().identity.fingerprint();
        let launch = fresh_launch(WorkerNetworkHint::new("127.0.0.1", None).unwrap()).unwrap();
        let activation_id = launch.activation_id.clone();
        state
            .registry
            .register_mcp(
                McpRegistration {
                    fingerprint,
                    token_digest: credential.digest(),
                    session_id: McpSessionId::new("slow-worker-mcp").unwrap(),
                    lease_expires_at_unix_ms: u64::MAX,
                },
                launch,
            )
            .unwrap();

        let started = Arc::new(tokio::sync::Notify::new());
        let first_request = Arc::new(std::sync::atomic::AtomicBool::new(true));
        let worker_started = Arc::clone(&started);
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let worker_task = tokio::spawn(async move {
            let app = Router::new().fallback(move || {
                let first_request = Arc::clone(&first_request);
                let started = Arc::clone(&worker_started);
                async move {
                    if first_request.swap(false, std::sync::atomic::Ordering::SeqCst) {
                        started.notify_one();
                        std::future::pending::<()>().await;
                    }
                    StatusCode::NO_CONTENT
                }
            });
            axum::serve(listener, app).await.unwrap();
        });
        state
            .registry
            .mark_worker_ready(
                fingerprint,
                &activation_id,
                Arc::new(
                    WorkerTarget::new(
                        "slow-worker",
                        endpoint,
                        SensitiveString::new("worker-token").unwrap(),
                    )
                    .unwrap(),
                ),
            )
            .unwrap();
        let app = router(Arc::clone(&state));
        let request = || {
            Request::post("/v1/responses")
                .header(CLIENT_TOKEN_HEADER, &token)
                .body(Body::empty())
                .unwrap()
        };
        let response = tokio::spawn(app.clone().oneshot(request()));
        tokio::time::timeout(Duration::from_secs(5), started.notified())
            .await
            .unwrap();
        tokio::time::pause();
        tokio::time::advance(response_timeout).await;
        let response = response.await.unwrap().unwrap();
        tokio::time::resume();
        let route_ready = matches!(
            state.registry.resolve_target(&credential.digest()),
            Ok(ResolvedTarget::Worker(_))
        );
        let next_status = if route_ready {
            Some(app.oneshot(request()).await.unwrap().status())
        } else {
            None
        };
        worker_task.abort();
        assert_eq!(response.status(), StatusCode::GATEWAY_TIMEOUT);
        assert!(route_ready);
        assert_eq!(next_status, Some(StatusCode::NO_CONTENT));
    }
}

/// Captures each bound pass-through request with an isolated logger.
#[tokio::test]
async fn disconnected_worker_requests_log_pass_through_without_changing_responses() {
    const CHILD_ENV: &str = "NEMO_RELAY_TEST_BOUND_PASS_THROUGH_LOG_CHILD";
    if std::env::var_os(CHILD_ENV).is_none() {
        let output = tokio::time::timeout(
            Duration::from_secs(20),
            tokio::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "daemon::broker::server::tests::disconnected_worker_requests_log_pass_through_without_changing_responses",
                    "--nocapture",
                ])
                .env(CHILD_ENV, "1")
                .kill_on_drop(true)
                .output(),
        )
        .await
        .expect("pass-through logging child timed out")
        .unwrap();
        assert!(
            output.status.success(),
            "pass-through logging child failed: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    use nemo_relay_logging::{
        FileLogSinkConfig, LogFormat, LogLevel, LogSinkConfig, LoggingConfig, init_logging,
    };
    let directory = tempfile::tempdir().unwrap();
    let log_path = directory.path().join("pass-through.jsonl");
    let logging = init_logging(&LoggingConfig {
        level: LogLevel::Info,
        stderr_enabled: false,
        sinks: vec![LogSinkConfig::File(FileLogSinkConfig {
            path: log_path.clone(),
            level: LogLevel::Info,
            format: LogFormat::Jsonl,
            ..FileLogSinkConfig::default()
        })],
        ..LoggingConfig::default()
    })
    .unwrap();
    let provider = Router::new().route("/v1/responses", post(|| async { "provider response" }));
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let provider_task = tokio::spawn(async move { axum::serve(listener, provider).await.unwrap() });
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x76_u8; 32]);
    let credential = RouteCredential::parse(token.clone()).unwrap();
    for (pass_through, require_worker) in [(false, false), (false, true), (true, false)] {
        let mut state = test_daemon_state(
            false,
            &token,
            GatewayConfig {
                openai_base_url: endpoint.clone(),
                ..GatewayConfig::default()
            },
        );
        let mutable = Arc::get_mut(&mut state).unwrap();
        mutable.pass_through = pass_through;
        mutable.registry = Registry::new(pass_through).with_require_worker(require_worker);
        let fingerprint = MachineIdentity::generate().unwrap().identity.fingerprint();
        state
            .registry
            .register_mcp(
                McpRegistration {
                    fingerprint,
                    token_digest: credential.digest(),
                    session_id: McpSessionId::new("pass-through-session").unwrap(),
                    lease_expires_at_unix_ms: u64::MAX,
                },
                WorkerLaunch {
                    activation_id: "pass-through-activation".into(),
                    activation_token: SensitiveString::new("activation-token").unwrap(),
                    deadline_unix_ms: u64::MAX,
                    bind_ip: Ipv4Addr::LOCALHOST,
                    port: 0,
                    advertise_address: None,
                },
            )
            .unwrap();
        if !pass_through {
            let target = Arc::new(
                WorkerTarget::new(
                    "disconnected-worker",
                    endpoint.clone(),
                    SensitiveString::new("worker-token").unwrap(),
                )
                .unwrap(),
            );
            state
                .registry
                .mark_worker_ready(fingerprint, "pass-through-activation", Arc::clone(&target))
                .unwrap();
            target.set_control_available(false);
        }
        let app = router(state);
        for (path, body) in [
            (
                "/hooks/claude-code",
                r#"{"session_id":"session","hook_event_name":"PreToolUse","tool_name":"Bash","tool_input":{"command":"pwd"}}"#,
            ),
            ("/hooks/claude-code", "invalid hook payload"),
            ("/v1/responses", "{}"),
        ] {
            let response = app
                .clone()
                .oneshot(
                    Request::post(path)
                        .header(CLIENT_TOKEN_HEADER, &token)
                        .header(CONTENT_TYPE, "application/json")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                if require_worker {
                    StatusCode::SERVICE_UNAVAILABLE
                } else {
                    StatusCode::OK
                }
            );
            let bytes = response.into_body().collect().await.unwrap().to_bytes();
            let expected: &[u8] = if require_worker {
                br#"{"error":{"message":"route is not ready"}}"#
            } else if path == "/hooks/claude-code" {
                HookRoute::Claude.pass_through_body()
            } else {
                b"provider response"
            };
            assert_eq!(bytes.as_ref(), expected);
        }
    }
    provider_task.abort();
    logging.shutdown();
    let records: Vec<serde_json::Value> = std::fs::read_to_string(log_path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let records: Vec<_> = records
        .iter()
        .filter(|record| record["event"] == "public_request_pass_through")
        .collect();
    assert_eq!(
        records.len(),
        6,
        "every default/configured request must log; strict requests must not log pass-through"
    );
    for (records, reason) in records
        .as_chunks::<3>()
        .0
        .iter()
        .zip(["worker_unavailable", "configured_pass_through"])
    {
        for (record, route) in records.iter().zip(["hook", "hook", "openai"]) {
            assert_eq!(record["level"], "info");
            assert_eq!(record["fields"]["route_mode"], "pass_through");
            assert_eq!(record["fields"]["reason"], reason);
            assert_eq!(record["fields"]["route"], route);
        }
    }
}

#[tokio::test]
async fn unreachable_worker_marks_its_authenticated_route_pass_through() {
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x22_u8; 32]);
    let credential = RouteCredential::parse(token.clone()).expect("route credential");
    let state = test_daemon_state(false, &token, GatewayConfig::default());
    let fingerprint = MachineIdentity::generate()
        .expect("machine identity")
        .identity
        .fingerprint();
    state
        .registry
        .register_mcp(
            McpRegistration {
                fingerprint,
                token_digest: credential.digest(),
                session_id: McpSessionId::new("worker-route-session").expect("session"),
                lease_expires_at_unix_ms: u64::MAX,
            },
            WorkerLaunch {
                activation_id: "worker-route-activation".into(),
                activation_token: SensitiveString::new("activation-token").expect("token"),
                deadline_unix_ms: u64::MAX,
                bind_ip: Ipv4Addr::LOCALHOST,
                port: 0,
                advertise_address: None,
            },
        )
        .expect("register route");
    state
        .registry
        .mark_worker_ready(
            fingerprint,
            "worker-route-activation",
            Arc::new(
                WorkerTarget::new(
                    "unreachable-worker",
                    "http://127.0.0.1:9",
                    SensitiveString::new("worker-session-token").expect("token"),
                )
                .expect("worker target"),
            ),
        )
        .expect("publish route");

    let response = router(Arc::clone(&state))
        .oneshot(
            Request::post("/v1/responses")
                .header(CLIENT_TOKEN_HEADER, &token)
                .body(Body::from("request bytes"))
                .expect("public request"),
        )
        .await
        .expect("public response");
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert!(matches!(
        state.registry.resolve_target(&credential.digest()),
        Ok(ResolvedTarget::PassThrough)
    ));
}

#[tokio::test]
async fn authenticated_hook_forwarding_preserves_the_operation_id_for_the_worker() {
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x67_u8; 32]);
    let credential = RouteCredential::parse(token.clone()).expect("route credential");
    let state = test_daemon_state(false, &token, GatewayConfig::default());
    let fingerprint = MachineIdentity::generate()
        .expect("machine identity")
        .identity
        .fingerprint();
    let activation_id = "operation-id-hook-activation";
    state
        .registry
        .register_mcp(
            McpRegistration {
                fingerprint,
                token_digest: credential.digest(),
                session_id: McpSessionId::new("operation-id-hook-session").expect("session"),
                lease_expires_at_unix_ms: u64::MAX,
            },
            WorkerLaunch {
                activation_id: activation_id.into(),
                activation_token: SensitiveString::new("activation-token").expect("token"),
                deadline_unix_ms: u64::MAX,
                bind_ip: Ipv4Addr::LOCALHOST,
                port: 0,
                advertise_address: None,
            },
        )
        .expect("register route");

    let captured = Arc::new(std::sync::Mutex::new(None));
    let worker = Router::new().fallback({
        let captured = Arc::clone(&captured);
        move |headers: HeaderMap| {
            let captured = Arc::clone(&captured);
            async move {
                *captured.lock().expect("capture worker request") = Some(headers);
                Response::new(Body::from("{}"))
            }
        }
    });
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("worker bind");
    let address = listener.local_addr().expect("worker address");
    let worker_task = tokio::spawn(async move {
        axum::serve(listener, worker).await.expect("worker serve");
    });
    state
        .registry
        .mark_worker_ready(
            fingerprint,
            activation_id,
            Arc::new(
                WorkerTarget::new(
                    "operation-id-worker",
                    format!("http://{address}"),
                    SensitiveString::new("worker-session-token").expect("token"),
                )
                .expect("worker target"),
            ),
        )
        .expect("publish route");

    let operation_id = "018f0f3f-3f7a-7b72-9d0d-e0d8ced91d8b";
    let response = router(Arc::clone(&state))
        .oneshot(
            Request::post("/hooks/codex")
                .header(CLIENT_TOKEN_HEADER, &token)
                .header(crate::operational::OPERATION_ID_HEADER, operation_id)
                .body(Body::from("{}"))
                .expect("hook request"),
        )
        .await
        .expect("hook response");
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        captured
            .lock()
            .expect("capture worker request")
            .as_ref()
            .and_then(|headers| headers.get(crate::operational::OPERATION_ID_HEADER))
            .and_then(|value| value.to_str().ok()),
        Some(operation_id)
    );
    worker_task.abort();
}

#[tokio::test]
async fn aborted_public_upload_does_not_demote_a_healthy_worker() {
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x72_u8; 32]);
    let credential = RouteCredential::parse(token.clone()).expect("route credential");
    let state = test_daemon_state(false, &token, GatewayConfig::default());
    let fingerprint = MachineIdentity::generate()
        .expect("machine identity")
        .identity
        .fingerprint();
    let activation_id = "aborted-upload-activation";
    state
        .registry
        .register_mcp(
            McpRegistration {
                fingerprint,
                token_digest: credential.digest(),
                session_id: McpSessionId::new("aborted-upload-session").expect("session"),
                lease_expires_at_unix_ms: u64::MAX,
            },
            WorkerLaunch {
                activation_id: activation_id.into(),
                activation_token: SensitiveString::new("activation-token").expect("token"),
                deadline_unix_ms: u64::MAX,
                bind_ip: Ipv4Addr::LOCALHOST,
                port: 0,
                advertise_address: None,
            },
        )
        .expect("register route");

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("worker bind");
    let address = listener.local_addr().expect("worker address");
    let worker_task = tokio::spawn(async move {
        let app = Router::new().fallback(|body: Body| async move {
            let _ = body.collect().await;
            StatusCode::NO_CONTENT
        });
        axum::serve(listener, app).await.expect("worker serve");
    });
    state
        .registry
        .mark_worker_ready(
            fingerprint,
            activation_id,
            Arc::new(
                WorkerTarget::new(
                    "healthy-worker",
                    format!("http://{address}"),
                    SensitiveString::new("worker-session-token").expect("token"),
                )
                .expect("worker target"),
            ),
        )
        .expect("publish route");

    let failed_body = futures_util::stream::iter([
        Ok::<_, std::io::Error>(Bytes::from_static(b"partial")),
        Err(std::io::Error::new(
            std::io::ErrorKind::ConnectionReset,
            "client upload aborted",
        )),
    ]);
    let response = router(Arc::clone(&state))
        .oneshot(
            Request::post("/v1/responses")
                .header(CLIENT_TOKEN_HEADER, &token)
                .body(Body::from_stream(failed_body))
                .expect("public request"),
        )
        .await
        .expect("public response");
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert!(matches!(
        state.registry.resolve_target(&credential.digest()),
        Ok(ResolvedTarget::Worker(_))
    ));
    worker_task.abort();
}

#[tokio::test]
async fn public_ingress_rejects_credentials_methods_websockets_and_unready_routes_early() {
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x23_u8; 32]);
    let mut state = test_daemon_state(false, &token, GatewayConfig::default());
    Arc::get_mut(&mut state).unwrap().registry = Registry::new(false).with_require_worker(true);
    let app = router(Arc::clone(&state));

    let unknown = app
        .clone()
        .oneshot(Request::get("/unknown").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(unknown.status(), StatusCode::NOT_FOUND);

    for request in [
        Request::post("/v1/responses").body(Body::empty()).unwrap(),
        Request::post("/v1/responses")
            .header(CLIENT_TOKEN_HEADER, "invalid")
            .body(Body::empty())
            .unwrap(),
    ] {
        assert_eq!(
            app.clone().oneshot(request).await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );
    }

    let websocket = Request::get("/v1/responses")
        .header(CLIENT_TOKEN_HEADER, &token)
        .header(axum::http::header::UPGRADE, "websocket")
        .body(Body::empty())
        .unwrap();
    assert_eq!(
        app.clone().oneshot(websocket).await.unwrap().status(),
        StatusCode::UPGRADE_REQUIRED
    );

    let fingerprint = MachineIdentity::generate()
        .expect("identity")
        .identity
        .fingerprint();
    let credential = RouteCredential::parse(token.clone()).expect("credential");
    state
        .registry
        .register_mcp(
            McpRegistration {
                fingerprint,
                token_digest: credential.digest(),
                session_id: McpSessionId::new("pending-route").expect("session"),
                lease_expires_at_unix_ms: u64::MAX,
            },
            WorkerLaunch {
                activation_id: "pending-activation".into(),
                activation_token: SensitiveString::new("activation-secret").expect("secret"),
                deadline_unix_ms: u64::MAX,
                bind_ip: Ipv4Addr::LOCALHOST,
                port: 0,
                advertise_address: None,
            },
        )
        .expect("register pending route");
    let unavailable = app
        .oneshot(
            Request::post("/v1/responses")
                .header(CLIENT_TOKEN_HEADER, &token)
                .body(Body::from("must not be forwarded"))
                .expect("request"),
        )
        .await
        .expect("unavailable response");
    assert_eq!(unavailable.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(unavailable.headers()[RETRY_AFTER], "1");
}

#[tokio::test]
async fn pass_through_auth_injection_supports_environment_and_anthropic_configuration() {
    let _environment = EnvScope::set(&[
        ("OPENAI_API_KEY", Some(std::ffi::OsStr::new(" openai-env "))),
        (
            "ANTHROPIC_API_KEY",
            Some(std::ffi::OsStr::new(" anthropic-env ")),
        ),
    ]);
    let mut openai = HeaderMap::new();
    crate::upstream_auth::apply_for_destination(
        &mut openai,
        "https://provider.example",
        false,
        true,
        &GatewayConfig::default(),
    )
    .await
    .unwrap();
    assert_eq!(openai[AUTHORIZATION], "Bearer openai-env");

    let mut anthropic = HeaderMap::new();
    crate::upstream_auth::apply_for_destination(
        &mut anthropic,
        "https://provider.example",
        true,
        true,
        &GatewayConfig::default(),
    )
    .await
    .unwrap();
    assert_eq!(anthropic["x-api-key"], "anthropic-env");

    let mut configured = HeaderMap::new();
    crate::upstream_auth::apply_for_destination(
        &mut configured,
        "https://provider.example",
        true,
        true,
        &GatewayConfig {
            anthropic_auth_header: Some("configured".into()),
            ..GatewayConfig::default()
        },
    )
    .await
    .unwrap();
    assert_eq!(configured[AUTHORIZATION], "configured");
}

pub(super) fn test_daemon_state(
    pass_through: bool,
    token: &str,
    config: GatewayConfig,
) -> Arc<DaemonState> {
    test_daemon_state_at(pass_through, token, config, "http://127.0.0.1:47632".into())
}

pub(super) fn test_daemon_state_at(
    pass_through: bool,
    _token: &str,
    config: GatewayConfig,
    public_origin: String,
) -> Arc<DaemonState> {
    let generation_directory = tempfile::tempdir().expect("generation directory");
    let generation_path = generation_directory
        .keep()
        .join("active-worker-generations.json");
    Arc::new(DaemonState {
        collector: None,
        sockets: socket::Hub::default(),
        registry: Registry::new(pass_through),
        descriptor: crate::daemon::common::control::descriptor_with_idle_retention(
            ComponentRole::Daemon,
            false,
        ),
        instance_id: "public-proxy-test-daemon".into(),
        pass_through,
        loopback_listener: true,
        challenge_peers: Default::default(),
        public_origin,
        config,
        upstream: pooled_client().expect("daemon client"),
        worker_clients: WorkerClientPool::new().expect("worker clients"),
        challenges: Mutex::new(HashMap::new()),
        activations: Mutex::new(HashMap::new()),
        mcp_sessions: Mutex::new(HashMap::new()),
        worker_sessions: Mutex::new(HashMap::new()),
        pending_directives: Mutex::new(HashMap::new()),
        active_worker_generations: ActiveWorkerGenerations::load_for_test(generation_path)
            .expect("generation state"),
        worker_generation_publication: Mutex::new(()),
        diagnostics_http: None,
        identity: MachineIdentity::generate()
            .expect("daemon identity")
            .identity,
    })
}

#[test]
fn registration_requires_the_complete_lossless_transport_capability_set() {
    let complete = crate::daemon::common::control::descriptor(ComponentRole::Mcp);
    assert!(has_required_transport_capabilities(&complete));

    let missing_trailers = crate::daemon::common::protocol::ComponentDescriptor::nemo_relay(
        ComponentRole::Mcp,
        crate::daemon::common::protocol::ProtocolRange::default(),
        Capabilities::new(["http1", "http2", "streaming_body_frames", "sse_passthrough"])
            .expect("capabilities"),
        "future-version",
    );
    assert!(!has_required_transport_capabilities(&missing_trailers));
}

#[tokio::test]
async fn retained_staged_worker_loss_allows_a_connected_client_to_retry() {
    let mut state = test_daemon_state(false, "", GatewayConfig::default());
    Arc::get_mut(&mut state).unwrap().registry =
        Registry::new(false).with_worker_idle_timeout(Duration::from_secs(30));
    let mut worker = staged_worker_session("failed-retained-worker", u64::MAX);
    let fingerprint = worker.fingerprint;
    let token = TokenDigest::from_token(b"retained-worker-loss");
    let launch = fresh_launch(worker_network()).unwrap();
    let activation_id = launch.activation_id.clone();
    worker.publication = WorkerPublication::Activation {
        activation_id: activation_id.clone(),
    };
    state
        .registry
        .register_connected_mcp(
            McpRegistration {
                fingerprint,
                token_digest: token,
                session_id: McpSessionId::new("owner").unwrap(),
                lease_expires_at_unix_ms: u64::MAX,
            },
            launch,
        )
        .unwrap();
    state
        .registry
        .mark_activation_registered(fingerprint, &activation_id)
        .unwrap();
    state
        .registry
        .release_mcp_with_retention(
            fingerprint,
            &McpSessionId::new("owner").unwrap(),
            u64::MAX,
            Some(&activation_id),
        )
        .unwrap();
    state
        .registry
        .register_connected_mcp(
            McpRegistration {
                fingerprint,
                token_digest: token,
                session_id: McpSessionId::new("reconnected").unwrap(),
                lease_expires_at_unix_ms: u64::MAX,
            },
            fresh_launch(worker_network()).unwrap(),
        )
        .unwrap();
    socket::cleanup_worker_session(Arc::clone(&state), worker.worker_id.clone(), worker).await;
    assert_eq!(
        state.registry.snapshot(fingerprint).unwrap().state,
        super::super::lifecycle::RouteStateKind::PassThrough
    );
    assert_eq!(
        state.registry.activation_candidates(u64::MAX),
        vec![(fingerprint, McpSessionId::new("reconnected").unwrap())]
    );
}

#[tokio::test]
async fn retained_activation_registers_after_mcp_exit_and_serves_a_reconnected_request() {
    use crate::daemon::common::control::ReleasePayload;
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x7b_u8; 32]);
    let worker_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let worker_endpoint = format!("http://{}", worker_listener.local_addr().unwrap());
    let worker_app = Router::new()
        .route(
            WORKER_PROBE_PATH,
            axum::routing::get(|| async { StatusCode::NO_CONTENT }),
        )
        .route(
            "/v1/chat/completions",
            post(|headers: HeaderMap| async move {
                assert!(headers.contains_key(WORKER_TOKEN_HEADER));
                "response-from-retained-worker"
            }),
        );
    let worker_server =
        tokio::spawn(async move { axum::serve(worker_listener, worker_app).await.unwrap() });
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let mut state = test_daemon_state_at(false, &token, GatewayConfig::default(), origin.clone());
    let mutable = Arc::get_mut(&mut state).unwrap();
    mutable.registry = Registry::new(false)
        .with_require_worker(true)
        .with_worker_idle_timeout(Duration::from_secs(30));
    mutable.descriptor =
        crate::daemon::common::control::descriptor_with_idle_retention(ComponentRole::Daemon, true);
    let server = tokio::spawn({
        let state = Arc::clone(&state);
        async move { axum::serve(listener, router(state)).await.unwrap() }
    });
    let identity = MachineIdentity::generate().unwrap().identity;
    let response = enroll_test_mcp(&state, &origin, &identity, &token, "retaining-owner").await;
    assert_eq!(response.status(), StatusCode::OK);
    let registration: McpRegisterResponse =
        serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert!(lock(&state.mcp_sessions)["retaining-owner"].idle_retention);
    let bootstrap =
        crate::daemon::common::control::WorkerBootstrap::from_directive(registration.directive)
            .unwrap();
    assert!(lock(&state.worker_sessions).is_empty());
    let release = SessionRequest::new(
        "retaining-owner".into(),
        registration.session_token,
        1,
        ReleasePayload {
            retained_activation_id: Some(bootstrap.activation_id.clone()),
        },
    )
    .unwrap();
    assert_eq!(
        release_mcp(State(Arc::clone(&state)), Json(release.clone()))
            .await
            .status(),
        StatusCode::NO_CONTENT
    );
    assert_eq!(
        release_mcp(State(Arc::clone(&state)), Json(release))
            .await
            .status(),
        StatusCode::NO_CONTENT
    );
    assert!(lock(&state.activations).contains_key(&bootstrap.activation_id));
    assert_eq!(
        state
            .registry
            .snapshot(identity.fingerprint())
            .unwrap()
            .reference_count,
        0
    );

    let control = control_client().unwrap();
    let handshake = begin_handshake(
        &control,
        &origin,
        ComponentRole::Worker,
        &identity,
        "late-worker",
        None,
    )
    .await
    .unwrap();
    let request = WorkerRegisterRequest {
        diagnostics: None,
        proof: handshake.proof,
        worker_id: "late-worker".into(),
        endpoint: worker_endpoint,
        activation_id: bootstrap.activation_id,
        activation_token: bootstrap.activation_token,
        tls_root_certificate: None,
        process: None,
    };
    let response = register_worker(State(Arc::clone(&state)), Json(request)).await;
    assert_eq!(response.status(), StatusCode::OK);
    let worker_registration: WorkerRegisterResponse =
        serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert!(lock(&state.worker_sessions).contains_key("late-worker"));
    let ready = SessionRequest::new(
        "late-worker".into(),
        worker_registration.session_token,
        1,
        WorkerReadyPayload {
            worker_id: "late-worker".into(),
        },
    )
    .unwrap();
    assert_eq!(
        ready_worker(State(Arc::clone(&state)), Json(ready))
            .await
            .status(),
        StatusCode::NO_CONTENT
    );
    assert_eq!(
        state
            .registry
            .snapshot(identity.fingerprint())
            .unwrap()
            .reference_count,
        0
    );
    let response = router(Arc::clone(&state))
        .oneshot(
            Request::post("/v1/chat/completions")
                .header(CLIENT_TOKEN_HEADER, &token)
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    let response = enroll_test_mcp(&state, &origin, &identity, &token, "new-session").await;
    assert_eq!(response.status(), StatusCode::OK);
    let registration: McpRegisterResponse =
        serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes()).unwrap();
    assert!(matches!(
        registration.directive,
        BrokerDirective::ReuseWorker { .. }
    ));
    let response = router(Arc::clone(&state))
        .oneshot(
            Request::post("/v1/chat/completions")
                .header(CLIENT_TOKEN_HEADER, &token)
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.into_body().collect().await.unwrap().to_bytes(),
        "response-from-retained-worker"
    );
    assert_eq!(lock(&state.worker_sessions).len(), 1);
    server.abort();
    worker_server.abort();
}

#[test]
fn pending_challenge_storage_is_bounded_and_prunes_expired_entries() {
    let generated = MachineIdentity::generate().expect("identity");
    let identity = generated.identity;
    let descriptor = crate::daemon::common::control::descriptor(ComponentRole::Mcp);
    let mut challenges = HashMap::new();
    for index in 0..MAX_PENDING_CHALLENGES {
        let record = ChallengeRecord::generate(100, 100).expect("challenge");
        let challenge = record.challenge();
        challenges.insert(
            challenge.id,
            PendingChallenge {
                request: ChallengeRequest {
                    initiator: descriptor.clone(),
                    initiator_instance_id: format!("mcp-{index}"),
                    initiator_public_identity: identity.public_identity(),
                    initiator_fingerprint: identity.fingerprint(),
                    initiator_nonce: challenge.nonce,
                },
                record,
                peer: IpAddr::V4(Ipv4Addr::LOCALHOST),
            },
        );
    }
    assert_eq!(challenges.len(), MAX_PENDING_CHALLENGES);
    let budget = ChallengeBudget::for_role(ComponentRole::Mcp, true).unwrap();
    let peer = IpAddr::V4(Ipv4Addr::LOCALHOST);
    assert_eq!(
        reserve_challenge_slot(&mut challenges, 199, budget, peer)
            .unwrap_err()
            .0,
        ChallengeRejection::McpPool
    );
    assert!(reserve_challenge_slot(&mut challenges, 200, budget, peer).is_ok());
    assert!(challenges.is_empty());
}

#[test]
fn active_mcp_registration_reuses_its_session_credential() {
    let identity = MachineIdentity::generate().expect("identity").identity;
    let fingerprint = identity.fingerprint();
    let token_digest = TokenDigest::from_token(b"route-token");
    let original = SensitiveString::new("original-session-secret").expect("secret");
    let mut sessions = HashMap::new();
    sessions.insert(
        "mcp-session".to_owned(),
        McpControlSession {
            fingerprint,
            token_digest,
            secret: original.clone(),
            secret_digest: TokenDigest::from_token(original.expose().as_bytes()),
            lease_expires_at_unix_ms: 200,
            last_sequence: 0,
            last_request_id: String::new(),
            worker_network: worker_network(),
            released: false,
            idle_retention: false,
        },
    );

    let (selected, reused) = select_mcp_session_token(
        &sessions,
        "mcp-session",
        fingerprint,
        token_digest,
        worker_network(),
        199,
        SensitiveString::new("must-not-rotate").expect("secret"),
    )
    .expect("selection");
    assert!(reused);
    assert_eq!(selected, original);

    let (selected, reused) = select_mcp_session_token(
        &sessions,
        "mcp-session",
        fingerprint,
        token_digest,
        worker_network(),
        200,
        SensitiveString::new("fresh-after-expiry").expect("secret"),
    )
    .expect("expired selection");
    assert!(!reused);
    assert_eq!(selected.expose(), "fresh-after-expiry");
}

#[test]
fn mcp_session_reuse_rejects_identity_token_and_network_rebinding() {
    let identity = MachineIdentity::generate().unwrap().identity;
    let fingerprint = identity.fingerprint();
    let token = TokenDigest::from_token(b"route-token");
    let secret = SensitiveString::new("session-secret").unwrap();
    let sessions = HashMap::from([(
        "mcp".into(),
        McpControlSession {
            fingerprint,
            token_digest: token,
            secret: secret.clone(),
            secret_digest: TokenDigest::from_token(secret.expose().as_bytes()),
            lease_expires_at_unix_ms: 200,
            last_sequence: 0,
            last_request_id: String::new(),
            worker_network: worker_network(),
            released: false,
            idle_retention: false,
        },
    )]);
    for (candidate_fingerprint, candidate_token, candidate_network) in [
        (
            MachineIdentity::generate().unwrap().identity.fingerprint(),
            token,
            worker_network(),
        ),
        (
            fingerprint,
            TokenDigest::from_token(b"different"),
            worker_network(),
        ),
        (
            fingerprint,
            token,
            WorkerNetworkHint {
                advertised_host: "worker.example".into(),
                port: Some(443),
            },
        ),
    ] {
        assert!(
            select_mcp_session_token(
                &sessions,
                "mcp",
                candidate_fingerprint,
                candidate_token,
                candidate_network,
                100,
                SensitiveString::new("fresh").unwrap(),
            )
            .is_err()
        );
    }
}

#[test]
fn authenticated_sequence_rejects_tampering_and_out_of_order_messages() {
    let secret = SensitiveString::new("session-secret").unwrap();
    let digest = TokenDigest::from_token(secret.expose().as_bytes());
    let mut sequence = 0;
    let mut request_id = String::new();
    let request =
        SessionRequest::new("session".into(), secret.clone(), 1, EmptyPayload::default()).unwrap();
    assert!(!authenticate_sequence(digest, &mut sequence, &mut request_id, &request).unwrap());
    assert!(authenticate_sequence(digest, &mut sequence, &mut request_id, &request).unwrap());

    let wrong = SessionRequest::new(
        "session".into(),
        SensitiveString::new("wrong").unwrap(),
        2,
        EmptyPayload::default(),
    )
    .unwrap();
    assert!(authenticate_sequence(digest, &mut sequence, &mut request_id, &wrong).is_err());
    let out_of_order =
        SessionRequest::new("session".into(), secret, 3, EmptyPayload::default()).unwrap();
    assert!(authenticate_sequence(digest, &mut sequence, &mut request_id, &out_of_order).is_err());
}

#[test]
fn registry_errors_map_to_stable_control_statuses() {
    for error in [
        RegistryError::UnknownRoute,
        RegistryError::UnknownMcpSession,
        RegistryError::TokenAlreadyBound,
        RegistryError::RouteTokenLimitReached,
        RegistryError::ActivationMismatch,
        RegistryError::WorkerMismatch,
        RegistryError::RecoveryNotAuthorized,
        RegistryError::RecoveryGenerationChanged,
        RegistryError::RouteCapacityReached,
        RegistryError::McpReferenceCapacityReached,
    ] {
        assert!(registry_error(error).status().is_client_error());
    }
    assert_eq!(
        registry_error(RegistryError::DrainInProgress).status(),
        StatusCode::CONFLICT
    );
}

#[test]
fn expired_mcp_control_sessions_and_pending_directives_are_removed_together() {
    let identity = MachineIdentity::generate().expect("identity").identity;
    let fingerprint = identity.fingerprint();
    let token_digest = TokenDigest::from_token(b"route-token");
    let session = |lease_expires_at_unix_ms| {
        let secret = SensitiveString::new("session-secret").expect("secret");
        McpControlSession {
            fingerprint,
            token_digest,
            secret: secret.clone(),
            secret_digest: TokenDigest::from_token(secret.expose().as_bytes()),
            lease_expires_at_unix_ms,
            last_sequence: 0,
            last_request_id: String::new(),
            worker_network: worker_network(),
            released: false,
            idle_retention: false,
        }
    };
    let mut sessions = HashMap::from([
        ("expired".to_owned(), session(100)),
        ("live".to_owned(), session(101)),
    ]);
    let mut pending = HashMap::from([
        (
            "expired".to_owned(),
            BrokerDirective::WaitForWorker {
                retry_after_ms: 100,
            },
        ),
        ("live".to_owned(), BrokerDirective::UsePassThrough),
    ]);

    prune_expired_mcp_control_state(&mut sessions, &mut pending, 100);

    assert!(!sessions.contains_key("expired"));
    assert!(!pending.contains_key("expired"));
    assert!(sessions.contains_key("live"));
    assert!(pending.contains_key("live"));
}

fn worker_network() -> WorkerNetworkHint {
    WorkerNetworkHint {
        advertised_host: Ipv4Addr::LOCALHOST.to_string(),
        port: None,
    }
}

#[test]
fn advertised_https_is_valid_behind_a_reverse_proxy_without_native_tls() {
    let options = crate::daemon::ServerOptions {
        bind: Ipv4Addr::LOCALHOST,
        port: 8080,
        advertise_address: Some("https://relay.example.com:443".into()),
        pass_through: false,
        require_worker: false,
        max_tokens_per_identity: crate::daemon::broker::registry::DEFAULT_MAX_TOKENS_PER_IDENTITY,
        gateway: crate::server::GatewayOverrides::default(),
        tls_cert: None,
        tls_key: None,
    };
    assert_eq!(
        daemon_origin(&options, "127.0.0.1:8080".parse().unwrap()).expect("proxy origin"),
        "https://relay.example.com"
    );

    let native_http = crate::daemon::ServerOptions {
        tls_cert: Some("cert.pem".into()),
        tls_key: Some("key.pem".into()),
        advertise_address: Some("http://127.0.0.1:8080".into()),
        ..options
    };
    assert!(daemon_origin(&native_http, "127.0.0.1:8080".parse().unwrap()).is_err());
}

#[test]
fn daemon_origin_enforces_bind_and_tls_advertisement_contracts() {
    let local: SocketAddr = "127.0.0.1:47632".parse().unwrap();
    let loopback = ServerOptions {
        bind: Ipv4Addr::LOCALHOST,
        port: 47632,
        advertise_address: None,
        pass_through: false,
        require_worker: false,
        max_tokens_per_identity: crate::daemon::broker::registry::DEFAULT_MAX_TOKENS_PER_IDENTITY,
        gateway: crate::server::GatewayOverrides::default(),
        tls_cert: None,
        tls_key: None,
    };
    assert_eq!(
        daemon_origin(&loopback, local).unwrap(),
        "http://127.0.0.1:47632"
    );
    assert_eq!(
        daemon_origin(
            &ServerOptions {
                tls_cert: Some("cert".into()),
                ..loopback.clone()
            },
            local
        )
        .unwrap(),
        "https://127.0.0.1:47632"
    );
    for (address, tls, expected) in [
        ("127.0.0.1:80", false, "http://127.0.0.1"),
        ("127.0.0.1:443", true, "https://127.0.0.1"),
    ] {
        let options = ServerOptions {
            tls_cert: tls.then(|| "cert".into()),
            tls_key: tls.then(|| "key".into()),
            ..loopback.clone()
        };
        assert_eq!(
            daemon_origin(&options, address.parse().unwrap()).unwrap(),
            expected
        );
    }
    let unspecified = ServerOptions {
        bind: Ipv4Addr::UNSPECIFIED,
        ..loopback
    };
    assert!(daemon_origin(&unspecified, local).is_err());
    for origin in ["http://relay.example.com", "http://[::1]", "https://[::1]"] {
        assert!(
            daemon_origin(
                &ServerOptions {
                    advertise_address: Some(origin.into()),
                    ..unspecified.clone()
                },
                local
            )
            .is_err(),
            "public bind accepted invalid origin {origin}"
        );
    }
    assert!(
        daemon_origin(
            &ServerOptions {
                advertise_address: Some("https://127.0.0.1:443".into()),
                ..unspecified.clone()
            },
            local
        )
        .is_err()
    );
    assert_eq!(
        daemon_origin(
            &ServerOptions {
                advertise_address: Some("https://relay.example.com:443/".into()),
                ..unspecified
            },
            local
        )
        .unwrap(),
        "https://relay.example.com"
    );
}

#[tokio::test]
async fn daemon_startup_rejects_an_unpaired_tls_identity_after_initializing_state() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let state_directory = tempfile::tempdir().unwrap();
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x46_u8; 32]);
    let _environment = EnvScope::set(&[
        (ROUTE_TOKEN_ENV, Some(std::ffi::OsStr::new(&token))),
        ("XDG_CONFIG_HOME", Some(state_directory.path().as_os_str())),
    ]);
    let error = serve(ServerOptions {
        bind: Ipv4Addr::LOCALHOST,
        port: 0,
        advertise_address: None,
        pass_through: false,
        require_worker: false,
        max_tokens_per_identity: crate::daemon::broker::registry::DEFAULT_MAX_TOKENS_PER_IDENTITY,
        gateway: crate::server::GatewayOverrides::default(),
        tls_cert: Some(state_directory.path().join("certificate.pem")),
        tls_key: None,
    })
    .await
    .expect_err("unpaired TLS configuration");
    assert!(error.to_string().contains("must be supplied together"));
}

#[tokio::test]
async fn daemon_plain_listener_starts_and_reports_address_conflicts() {
    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    let state_directory = tempfile::tempdir().unwrap();
    let _environment = EnvScope::set(&[
        (ROUTE_TOKEN_ENV, None),
        ("XDG_CONFIG_HOME", Some(state_directory.path().as_os_str())),
    ]);
    let reserved = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let running_port = reserved.local_addr().unwrap().port();
    drop(reserved);
    let options = ServerOptions {
        bind: Ipv4Addr::LOCALHOST,
        port: running_port,
        advertise_address: None,
        pass_through: true,
        require_worker: false,
        max_tokens_per_identity: crate::daemon::broker::registry::DEFAULT_MAX_TOKENS_PER_IDENTITY,
        gateway: crate::server::GatewayOverrides::default(),
        tls_cert: None,
        tls_key: None,
    };
    let running = tokio::spawn(serve(options));
    tokio::time::timeout(Duration::from_secs(10), async {
        loop {
            if let Ok(response) =
                reqwest::get(format!("http://127.0.0.1:{running_port}/unknown")).await
            {
                assert_eq!(response.status(), StatusCode::NOT_FOUND);
                break;
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
    })
    .await
    .expect("daemon starts");
    let hook = tokio::task::spawn_blocking(move || {
        let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([7_u8; 32]);
        crate::gateway::client::post_daemon_verified(
            &format!("http://127.0.0.1:{running_port}"),
            "/hooks/claude-code",
            &[(CLIENT_TOKEN_HEADER.to_owned(), token)],
            br#"{"hook_event_name":"PreToolUse"}"#,
            Duration::from_secs(5),
            1024,
        )
    })
    .await
    .unwrap()
    .expect("daemon serves hooks through pinned TLS");
    assert_eq!(hook.status, 200);
    assert_eq!(hook.body, br#"{"continue":true}"#);
    running.abort();
    let _ = running.await;

    let occupied = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let port = occupied.local_addr().unwrap().port();
    let error = serve(ServerOptions {
        port,
        ..ServerOptions {
            bind: Ipv4Addr::LOCALHOST,
            port: 0,
            advertise_address: None,
            pass_through: true,
            require_worker: false,
            max_tokens_per_identity:
                crate::daemon::broker::registry::DEFAULT_MAX_TOKENS_PER_IDENTITY,
            gateway: crate::server::GatewayOverrides::default(),
            tls_cert: None,
            tls_key: None,
        }
    })
    .await
    .expect_err("occupied daemon port");
    assert!(error.to_string().contains("failed to bind daemon listener"));
}

#[tokio::test]
async fn challenge_endpoint_rejects_incompatible_and_forged_components() {
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x41_u8; 32]);
    let state = test_daemon_state(false, &token, GatewayConfig::default());
    let identity = MachineIdentity::generate().unwrap().identity;
    let valid = ChallengeRequest {
        initiator: crate::daemon::common::control::descriptor(ComponentRole::Mcp),
        initiator_instance_id: "mcp-instance".into(),
        initiator_public_identity: identity.public_identity(),
        initiator_fingerprint: identity.fingerprint(),
        initiator_nonce: ChallengeRecord::generate(1, 1).unwrap().challenge().nonce,
    };

    let mut incompatible = valid.clone();
    incompatible.initiator = crate::daemon::common::protocol::ComponentDescriptor::nemo_relay(
        ComponentRole::Mcp,
        crate::daemon::common::protocol::ProtocolRange::default(),
        Capabilities::new(["http1"]).unwrap(),
        "test",
    );
    assert_eq!(
        issue_challenge(
            State(Arc::clone(&state)),
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            Json(incompatible)
        )
        .await
        .status(),
        StatusCode::UPGRADE_REQUIRED
    );

    let mut daemon_role = valid.clone();
    daemon_role.initiator = crate::daemon::common::control::descriptor(ComponentRole::Daemon);
    assert_eq!(
        issue_challenge(
            State(Arc::clone(&state)),
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            Json(daemon_role)
        )
        .await
        .status(),
        StatusCode::UNAUTHORIZED
    );

    let mut forged = valid;
    forged.initiator_fingerprint = MachineIdentity::generate().unwrap().identity.fingerprint();
    assert_eq!(
        issue_challenge(State(state), IpAddr::V4(Ipv4Addr::LOCALHOST), Json(forged))
            .await
            .status(),
        StatusCode::UNAUTHORIZED
    );
}

#[tokio::test]
async fn control_handlers_reject_unknown_sessions_and_oversized_failure_payloads() {
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x43_u8; 32]);
    let state = test_daemon_state(false, &token, GatewayConfig::default());
    let secret = SensitiveString::new("unknown-session-secret").unwrap();
    let empty = SessionRequest::new(
        "unknown".into(),
        secret.clone(),
        1,
        crate::daemon::common::control::ReleasePayload::default(),
    )
    .unwrap();
    assert_eq!(
        release_mcp(State(Arc::clone(&state)), Json(empty))
            .await
            .status(),
        StatusCode::UNAUTHORIZED
    );

    let ready = SessionRequest::new(
        "unknown".into(),
        secret.clone(),
        1,
        WorkerReadyPayload {
            worker_id: "unknown".into(),
        },
    )
    .unwrap();
    assert_eq!(
        ready_worker(State(Arc::clone(&state)), Json(ready))
            .await
            .status(),
        StatusCode::UNAUTHORIZED
    );

    let oversized = SessionRequest::new(
        "unknown".into(),
        secret,
        1,
        ActivationFailedPayload {
            activation_id: "x".repeat(129),
            failure_reason: WorkerActivationFailureReason::WorkerProcessSpawnFailed,
        },
    )
    .unwrap();
    assert_eq!(
        activation_failed(State(state), Json(oversized))
            .await
            .status(),
        StatusCode::BAD_REQUEST
    );
}

#[tokio::test]
async fn worker_control_handlers_bind_payload_identity_before_sequence_authentication() {
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x44_u8; 32]);
    let state = test_daemon_state(false, &token, GatewayConfig::default());
    lock(&state.worker_sessions).insert("staged".into(), staged_worker_session("staged", u64::MAX));
    let secret = SensitiveString::new("control-secret").unwrap();
    let ready = SessionRequest::new(
        "staged".into(),
        secret.clone(),
        1,
        WorkerReadyPayload {
            worker_id: "different".into(),
        },
    )
    .unwrap();
    assert_eq!(
        ready_worker(State(Arc::clone(&state)), Json(ready))
            .await
            .status(),
        StatusCode::UNAUTHORIZED
    );
}

#[tokio::test]
async fn worker_handlers_cover_bad_sequence_and_already_published_readiness() {
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x49_u8; 32]);
    let state = test_daemon_state(false, &token, GatewayConfig::default());
    let mut session = staged_worker_session("staged", u64::MAX);
    session.published = true;
    lock(&state.worker_sessions).insert("staged".into(), session);

    let wrong = SessionRequest::new(
        "staged".into(),
        SensitiveString::new("wrong-secret").unwrap(),
        1,
        WorkerReadyPayload {
            worker_id: "staged".into(),
        },
    )
    .unwrap();

    assert_eq!(
        ready_worker(State(state.clone()), Json(wrong))
            .await
            .status(),
        StatusCode::UNAUTHORIZED
    );
    let ready = SessionRequest::new(
        "staged".into(),
        SensitiveString::new("control-secret").unwrap(),
        1,
        WorkerReadyPayload {
            worker_id: "staged".into(),
        },
    )
    .unwrap();
    assert_eq!(
        ready_worker(State(state.clone()), Json(ready))
            .await
            .status(),
        StatusCode::BAD_GATEWAY
    );
    assert!(lock(&state.worker_sessions).contains_key("staged"));
}

#[tokio::test]
async fn worker_registration_and_recovery_fail_closed_at_each_authority_boundary() {
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x4a_u8; 32]);
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let state = test_daemon_state_at(false, &token, GatewayConfig::default(), origin.clone());
    let server = tokio::spawn({
        let state = Arc::clone(&state);
        async move { axum::serve(listener, router(state)).await.unwrap() }
    });
    let client = control_client().unwrap();
    let worker = MachineIdentity::generate().unwrap().identity;

    let proof = begin_handshake(
        &client,
        &origin,
        ComponentRole::Worker,
        &worker,
        "unknown-activation",
        None,
    )
    .await
    .unwrap()
    .proof;
    let unknown = WorkerRegisterRequest {
        diagnostics: None,
        proof,
        worker_id: "unknown-activation".into(),
        endpoint: "http://127.0.0.1:41000".into(),
        activation_id: "missing".into(),
        activation_token: SensitiveString::new("missing-token").unwrap(),
        tls_root_certificate: None,
        process: None,
    };
    assert_eq!(
        register_worker(State(Arc::clone(&state)), Json(unknown))
            .await
            .status(),
        StatusCode::UNAUTHORIZED
    );

    let proof = begin_handshake(
        &client,
        &origin,
        ComponentRole::Worker,
        &worker,
        "wrong-secret",
        None,
    )
    .await
    .unwrap()
    .proof;
    lock(&state.activations).insert(
        "wrong-secret".into(),
        Activation {
            fingerprint: worker.fingerprint(),
            secret_digest: TokenDigest::from_token(b"correct-token"),
            deadline_unix_ms: u64::MAX,
            consumed: false,
            bind_ip: Ipv4Addr::LOCALHOST,
            port: 0,
            advertise_address: None,
        },
    );
    let wrong_secret = WorkerRegisterRequest {
        diagnostics: None,
        proof,
        worker_id: "wrong-secret".into(),
        endpoint: "http://127.0.0.1:41000".into(),
        activation_id: "wrong-secret".into(),
        activation_token: SensitiveString::new("incorrect-token").unwrap(),
        tls_root_certificate: None,
        process: None,
    };
    assert_eq!(
        register_worker(State(Arc::clone(&state)), Json(wrong_secret))
            .await
            .status(),
        StatusCode::UNAUTHORIZED
    );

    let proof = begin_handshake(
        &client,
        &origin,
        ComponentRole::Worker,
        &worker,
        "endpoint-mismatch",
        None,
    )
    .await
    .unwrap()
    .proof;
    lock(&state.activations).insert(
        "endpoint-mismatch".into(),
        Activation {
            fingerprint: worker.fingerprint(),
            secret_digest: TokenDigest::from_token(b"activation-token"),
            deadline_unix_ms: u64::MAX,
            consumed: false,
            bind_ip: Ipv4Addr::LOCALHOST,
            port: 41000,
            advertise_address: None,
        },
    );
    let mismatched = WorkerRegisterRequest {
        diagnostics: None,
        proof,
        worker_id: "endpoint-mismatch".into(),
        endpoint: "http://127.0.0.1:41001".into(),
        activation_id: "endpoint-mismatch".into(),
        activation_token: SensitiveString::new("activation-token").unwrap(),
        tls_root_certificate: None,
        process: None,
    };
    assert_eq!(
        register_worker(State(Arc::clone(&state)), Json(mismatched))
            .await
            .status(),
        StatusCode::BAD_REQUEST
    );

    let mut launch =
        fresh_launch(WorkerNetworkHint::new("127.0.0.1", Some(41002)).unwrap()).unwrap();
    launch.activation_id = "replay-activation".into();
    launch.activation_token = SensitiveString::new("replay-token").unwrap();
    let directive = state
        .registry
        .register_mcp(
            McpRegistration {
                fingerprint: worker.fingerprint(),
                token_digest: RouteCredential::parse(token.clone()).unwrap().digest(),
                session_id: McpSessionId::new("replay-owner").unwrap(),
                lease_expires_at_unix_ms: u64::MAX,
            },
            launch,
        )
        .unwrap();
    remember_activation(&state, worker.fingerprint(), &directive);
    for worker_id in ["replay-worker", "replay-worker"] {
        let proof = begin_handshake(
            &client,
            &origin,
            ComponentRole::Worker,
            &worker,
            worker_id,
            None,
        )
        .await
        .unwrap()
        .proof;
        let replay = WorkerRegisterRequest {
            diagnostics: None,
            proof,
            worker_id: worker_id.into(),
            endpoint: "http://127.0.0.1:41002".into(),
            activation_id: "replay-activation".into(),
            activation_token: SensitiveString::new("replay-token").unwrap(),
            tls_root_certificate: None,
            process: None,
        };
        assert!(
            register_worker(State(Arc::clone(&state)), Json(replay))
                .await
                .status()
                .is_success()
        );
    }
    let proof = begin_handshake(
        &client,
        &origin,
        ComponentRole::Worker,
        &worker,
        "activation-thief",
        None,
    )
    .await
    .unwrap()
    .proof;
    let stolen = WorkerRegisterRequest {
        diagnostics: None,
        proof,
        worker_id: "activation-thief".into(),
        endpoint: "http://127.0.0.1:41002".into(),
        activation_id: "replay-activation".into(),
        activation_token: SensitiveString::new("replay-token").unwrap(),
        tls_root_certificate: None,
        process: None,
    };
    assert_eq!(
        register_worker(State(Arc::clone(&state)), Json(stolen))
            .await
            .status(),
        StatusCode::UNAUTHORIZED
    );

    let proof = begin_handshake(
        &client,
        &origin,
        ComponentRole::Worker,
        &worker,
        "invalid-recovery",
        None,
    )
    .await
    .unwrap()
    .proof;
    let foreign = MachineIdentity::generate().unwrap().identity;
    let invalid_grant = WorkerGenerationGrant::issue(
        "invalid-recovery",
        worker.fingerprint(),
        "http://127.0.0.1:41000",
        None,
        &foreign,
    )
    .unwrap();
    let invalid_recovery = WorkerRecoverRequest {
        diagnostics: None,
        proof,
        worker_id: "invalid-recovery".into(),
        endpoint: "http://127.0.0.1:41000".into(),
        tls_root_certificate: None,
        process: None,
        generation_grant: invalid_grant,
    };
    assert_eq!(
        recover_worker(State(Arc::clone(&state)), Json(invalid_recovery))
            .await
            .status(),
        StatusCode::UNAUTHORIZED
    );

    let proof = begin_handshake(
        &client,
        &origin,
        ComponentRole::Worker,
        &worker,
        "revoked-recovery",
        None,
    )
    .await
    .unwrap()
    .proof;
    let revoked_grant = WorkerGenerationGrant::issue(
        "revoked-recovery",
        worker.fingerprint(),
        "http://127.0.0.1:41000",
        None,
        &state.identity,
    )
    .unwrap();
    let revoked = WorkerRecoverRequest {
        diagnostics: None,
        proof,
        worker_id: "revoked-recovery".into(),
        endpoint: "http://127.0.0.1:41000".into(),
        tls_root_certificate: None,
        process: None,
        generation_grant: revoked_grant,
    };
    assert_eq!(
        recover_worker(State(state), Json(revoked)).await.status(),
        StatusCode::UNAUTHORIZED
    );
    server.abort();
}

#[tokio::test]
async fn mcp_registration_rejects_credential_and_network_proof_mismatches_before_routing() {
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x4d_u8; 32]);
    let credential = RouteCredential::parse(token.clone()).unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let state = test_daemon_state_at(false, &token, GatewayConfig::default(), origin.clone());
    let server = tokio::spawn({
        let state = Arc::clone(&state);
        async move { axum::serve(listener, router(state)).await.unwrap() }
    });
    let client = control_client().unwrap();
    let identity = MachineIdentity::generate().unwrap().identity;
    let handshake = begin_handshake(
        &client,
        &origin,
        ComponentRole::Mcp,
        &identity,
        "mcp-boundary",
        Some(credential.digest()),
    )
    .await
    .unwrap();
    let hint = WorkerNetworkHint::new("127.0.0.1", None).unwrap();
    let hint_proof = WorkerNetworkHintProof::sign(
        hint,
        &handshake.proof.transcript.daemon_target,
        "mcp-boundary",
        &handshake.proof.transcript.challenge_id,
        &identity.fingerprint(),
        &identity,
    )
    .unwrap();
    let request = McpRegisterRequest {
        proof: handshake.proof.clone(),
        worker_network: hint_proof,
    };
    assert_eq!(
        register_mcp(
            State(Arc::clone(&state)),
            HeaderMap::new(),
            Json(request.clone()),
        )
        .await
        .status(),
        StatusCode::UNAUTHORIZED
    );
    let other = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x4e_u8; 32]);
    let headers = HeaderMap::from_iter([(
        HeaderName::from_static(CLIENT_TOKEN_HEADER),
        HeaderValue::from_str(&other).unwrap(),
    )]);
    assert_eq!(
        register_mcp(State(Arc::clone(&state)), headers, Json(request.clone()),)
            .await
            .status(),
        StatusCode::UNAUTHORIZED
    );

    let headers = HeaderMap::from_iter([(
        HeaderName::from_static(CLIENT_TOKEN_HEADER),
        HeaderValue::from_str(&token).unwrap(),
    )]);
    let mut mismatched = request.clone();
    mismatched.proof.transcript.route_token_digest = None;
    assert_eq!(
        register_mcp(State(Arc::clone(&state)), headers.clone(), Json(mismatched),)
            .await
            .status(),
        StatusCode::UNAUTHORIZED
    );

    let mut bad_network = request;
    bad_network.worker_network.hint.advertised_host = "localhost".into();
    assert_eq!(
        register_mcp(State(Arc::clone(&state)), headers, Json(bad_network))
            .await
            .status(),
        StatusCode::UNAUTHORIZED
    );
    server.abort();
}

#[tokio::test]
async fn worker_readiness_probe_failure_removes_the_staged_session() {
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x4b_u8; 32]);
    let state = test_daemon_state(false, &token, GatewayConfig::default());
    let worker = MachineIdentity::generate().unwrap().identity;
    let fingerprint = worker.fingerprint();
    let daemon_proof = HandshakeProof {
        signer: ComponentRole::Daemon,
        signature: state.identity.sign(b"readiness-failure"),
    };
    let response = stage_worker(
        &state,
        env!("CARGO_PKG_VERSION").into(),
        fingerprint,
        "unreachable-worker".into(),
        "http://127.0.0.1:1".into(),
        None,
        None,
        WorkerPublication::Activation {
            activation_id: "unreachable-activation".into(),
        },
        None,
        None,
        daemon_proof,
    );
    assert_eq!(response.status(), StatusCode::OK);
    let registration: WorkerRegisterResponse =
        serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let ready = SessionRequest::new(
        "unreachable-worker".into(),
        registration.session_token,
        1,
        WorkerReadyPayload {
            worker_id: "unreachable-worker".into(),
        },
    )
    .unwrap();
    assert_eq!(
        ready_worker(State(Arc::clone(&state)), Json(ready))
            .await
            .status(),
        StatusCode::BAD_GATEWAY
    );
    assert!(!lock(&state.worker_sessions).contains_key("unreachable-worker"));
}

#[tokio::test]
async fn native_tls_configuration_serves_a_daemon_request_with_pinned_trust() {
    let rcgen::CertifiedKey { cert, key_pair } =
        rcgen::generate_simple_self_signed(vec!["127.0.0.1".into()]).expect("certificate");
    let directory = tempfile::tempdir().expect("temporary TLS directory");
    let certificate_path = directory.path().join("daemon.crt");
    let key_path = directory.path().join("daemon.pk8");
    std::fs::write(&certificate_path, cert.pem()).expect("write certificate");
    std::fs::write(&key_path, key_pair.serialize_pem()).expect("write key");
    let config = load_tls_config(&certificate_path, &key_path).expect("daemon TLS config");
    assert_eq!(
        config.alpn_protocols,
        [b"h2".to_vec(), b"http/1.1".to_vec()]
    );

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind daemon TLS listener");
    let address = listener.local_addr().expect("daemon TLS address");
    let app = Router::new().route(
        "/probe",
        axum::routing::get(|| async { StatusCode::NO_CONTENT }),
    );
    let server = tokio::spawn(serve_tls(listener, app, config));

    let root = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode(cert.der());
    let client = pooled_worker_tls_client(&root).expect("pinned TLS client");
    let request = Request::get(format!("https://127.0.0.1:{}/probe", address.port()))
        .body(box_body(http_body_util::Empty::<Bytes>::new()))
        .expect("probe request");
    let response = client.request(request).await.expect("daemon TLS response");
    assert_eq!(response.status(), StatusCode::NO_CONTENT);

    server.abort();
    assert!(
        server
            .await
            .expect_err("TLS server is stopped")
            .is_cancelled()
    );
}

#[test]
fn public_ingress_keeps_only_authenticated_provider_routing_metadata() {
    let mut headers = HeaderMap::new();
    headers.insert(CLIENT_TOKEN_HEADER, HeaderValue::from_static("route"));
    headers.insert(
        "x-nemo-relay-internal-dispatch-url",
        HeaderValue::from_static("http://attacker.invalid"),
    );
    headers.insert(WORKER_TOKEN_HEADER, HeaderValue::from_static("attacker"));
    headers.insert(
        "x-nemo-relay-bootstrap-proof",
        HeaderValue::from_static("attacker"),
    );
    headers.insert(
        crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER,
        HeaderValue::from_static("https://custom.example/v1"),
    );
    headers.insert(
        crate::operational::OPERATION_ID_HEADER,
        HeaderValue::from_static("018f0f3f-3f7a-7b72-9d0d-e0d8ced91d8b"),
    );
    let mut hook_headers = headers.clone();
    strip_public_relay_headers(&mut headers, PublicRoute::Provider(ProviderRoute::OpenAi));
    assert!(headers.contains_key(CLIENT_TOKEN_HEADER));
    assert!(headers.contains_key(crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER));
    assert!(!headers.contains_key("x-nemo-relay-internal-dispatch-url"));
    assert!(!headers.contains_key(WORKER_TOKEN_HEADER));
    assert!(!headers.contains_key("x-nemo-relay-bootstrap-proof"));
    assert!(!headers.contains_key(crate::operational::OPERATION_ID_HEADER));

    strip_public_relay_headers(
        &mut hook_headers,
        PublicRoute::Hook(crate::daemon::common::routes::HookRoute::Pi),
    );
    assert!(!hook_headers.contains_key(crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER));
    assert!(hook_headers.contains_key(crate::operational::OPERATION_ID_HEADER));

    hook_headers.insert(
        crate::operational::OPERATION_ID_HEADER,
        HeaderValue::from_static("untrusted-native-text"),
    );
    strip_public_relay_headers(
        &mut hook_headers,
        PublicRoute::Hook(crate::daemon::common::routes::HookRoute::Pi),
    );
    assert!(!hook_headers.contains_key(crate::operational::OPERATION_ID_HEADER));
}

#[tokio::test]
async fn pass_through_provider_auth_preserves_callers_and_fills_missing_configured_auth() {
    let config = GatewayConfig {
        openai_auth_header: Some("Bearer configured".into()),
        ..GatewayConfig::default()
    };
    let mut headers = HeaderMap::new();
    headers.insert(AUTHORIZATION, HeaderValue::from_static("Bearer caller"));
    crate::upstream_auth::apply_for_destination(
        &mut headers,
        "https://provider.example",
        false,
        true,
        &config,
    )
    .await
    .unwrap();
    assert_eq!(
        headers.get(AUTHORIZATION).expect("caller auth"),
        "Bearer caller"
    );

    headers.remove(AUTHORIZATION);
    crate::upstream_auth::apply_for_destination(
        &mut headers,
        "https://provider.example",
        false,
        true,
        &config,
    )
    .await
    .unwrap();
    assert_eq!(
        headers.get(AUTHORIZATION).expect("configured auth"),
        "Bearer configured"
    );
}

#[test]
fn worker_route_failure_signal_is_consumed_before_the_public_response() {
    let mut response = Response::new(Body::empty());
    response.headers_mut().insert(
        WORKER_ROUTE_FAILURE_HEADER,
        HeaderValue::from_static("pass-through"),
    );

    assert!(take_worker_route_failure(&mut response));
    assert!(!response.headers().contains_key(WORKER_ROUTE_FAILURE_HEADER));
    assert!(!take_worker_route_failure(&mut response));
}

#[test]
fn activation_endpoint_is_bound_to_signed_worker_network_policy() {
    let activation = Activation {
        fingerprint: MachineIdentity::generate().unwrap().identity.fingerprint(),
        secret_digest: TokenDigest::from_token(b"secret"),
        deadline_unix_ms: u64::MAX,
        consumed: false,
        bind_ip: Ipv4Addr::UNSPECIFIED,
        port: 9443,
        advertise_address: Some("worker.example.com".into()),
    };
    assert!(activation_endpoint_matches(
        "https://worker.example.com:9443",
        &activation
    ));
    assert!(!activation_endpoint_matches(
        "http://worker.example.com:9443",
        &activation
    ));
    assert!(!activation_endpoint_matches(
        "https://attacker.example.com:9443",
        &activation
    ));
    let mut activation = activation;
    activation.port = 443;
    assert!(activation_endpoint_matches(
        "https://worker.example.com:443",
        &activation
    ));
    assert!(!activation_endpoint_matches(
        "https://worker.example.com",
        &activation
    ));
    assert!(!activation_endpoint_matches(
        "https://worker.example.com:80",
        &activation
    ));
    activation.bind_ip = Ipv4Addr::LOCALHOST;
    activation.advertise_address = None;
    activation.port = 80;
    assert!(activation_endpoint_matches(
        "http://127.0.0.1:80",
        &activation
    ));
    assert!(!activation_endpoint_matches(
        "http://127.0.0.1",
        &activation
    ));
    assert!(!activation_endpoint_matches(
        "http://127.0.0.1:443",
        &activation
    ));
}

#[test]
fn released_mcp_session_credential_is_never_reused() {
    let identity = MachineIdentity::generate().expect("identity").identity;
    let fingerprint = identity.fingerprint();
    let token_digest = TokenDigest::from_token(b"route-token");
    let secret = SensitiveString::new("released-secret").expect("secret");
    let sessions = HashMap::from([(
        "released".to_owned(),
        McpControlSession {
            fingerprint,
            token_digest,
            secret: secret.clone(),
            secret_digest: TokenDigest::from_token(secret.expose().as_bytes()),
            lease_expires_at_unix_ms: 1_000,
            last_sequence: 1,
            last_request_id: "release-request".into(),
            worker_network: worker_network(),
            released: true,
            idle_retention: false,
        },
    )]);
    let fresh = SensitiveString::new("fresh-secret").expect("fresh");
    let (selected, reused) = select_mcp_session_token(
        &sessions,
        "released",
        fingerprint,
        token_digest,
        worker_network(),
        999,
        fresh.clone(),
    )
    .expect("fresh selection");
    assert!(!reused);
    assert_eq!(selected, fresh);
}

#[test]
fn staged_worker_sessions_are_bounded_pruned_and_collision_safe() {
    let mut sessions = HashMap::from([("staged".into(), staged_worker_session("staged", 100))]);
    assert!(!reserve_worker_session_slot(&mut sessions, 99, "other", 1));
    assert!(!reserve_worker_session_slot(&mut sessions, 99, "staged", 2));
    assert!(reserve_worker_session_slot(&mut sessions, 100, "other", 1));
    assert!(sessions.is_empty());
}

#[test]
fn worker_staging_and_replay_are_bound_to_endpoint_and_publication() {
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x45_u8; 32]);
    let state = test_daemon_state(false, &token, GatewayConfig::default());
    let fingerprint = MachineIdentity::generate().unwrap().identity.fingerprint();
    let proof = HandshakeProof {
        signer: ComponentRole::Daemon,
        signature: state.identity.sign(b"test-daemon-proof"),
    };
    let publication = WorkerPublication::Activation {
        activation_id: "activation".into(),
    };
    assert_eq!(
        stage_worker(
            &state,
            env!("CARGO_PKG_VERSION").into(),
            fingerprint,
            String::new(),
            "http://127.0.0.1:41000".into(),
            None,
            None,
            publication.clone(),
            None,
            None,
            proof.clone(),
        )
        .status(),
        StatusCode::BAD_REQUEST
    );
    assert!(
        stage_worker(
            &state,
            env!("CARGO_PKG_VERSION").into(),
            fingerprint,
            "worker".into(),
            "http://127.0.0.1:41000".into(),
            None,
            None,
            publication.clone(),
            None,
            None,
            proof.clone(),
        )
        .status()
        .is_success()
    );
    assert!(
        replay_worker_registration(
            &state,
            fingerprint,
            "worker",
            "http://127.0.0.1:41000",
            None,
            Some("activation"),
            None,
            None,
            proof.clone(),
        )
        .is_some()
    );
    assert!(
        replay_worker_registration(
            &state,
            fingerprint,
            "worker",
            "http://127.0.0.1:41001",
            None,
            Some("activation"),
            None,
            None,
            proof.clone(),
        )
        .is_none()
    );
    assert_eq!(
        stage_worker(
            &state,
            env!("CARGO_PKG_VERSION").into(),
            fingerprint,
            "worker".into(),
            "http://127.0.0.1:41000".into(),
            None,
            None,
            publication,
            None,
            None,
            proof,
        )
        .status(),
        StatusCode::TOO_MANY_REQUESTS
    );
}

pub(super) fn staged_worker_session(
    worker_id: &str,
    lease_expires_at_unix_ms: u64,
) -> WorkerControlSession {
    let worker = MachineIdentity::generate()
        .expect("worker identity")
        .identity;
    let daemon = MachineIdentity::generate()
        .expect("daemon identity")
        .identity;
    let endpoint = "http://127.0.0.1:41000";
    let secret = SensitiveString::new("control-secret").expect("control secret");
    let data = SensitiveString::new("data-secret").expect("data secret");
    WorkerControlSession {
        diagnostic_offer: None,
        diagnostic_grant: None,
        diagnostic_connected: false,
        diagnostic_revoked: false,
        diagnostic_poll_stopped: false,
        fingerprint: worker.fingerprint(),
        worker_id: worker_id.into(),
        secret: secret.clone(),
        secret_digest: TokenDigest::from_token(secret.expose().as_bytes()),
        last_sequence: 0,
        last_request_id: String::new(),
        lease_expires_at_unix_ms,
        pending_target: Arc::new(
            WorkerTarget::new(worker_id, endpoint, data).expect("worker target"),
        ),
        publication: WorkerPublication::Activation {
            activation_id: "activation".into(),
        },
        published: false,
        generation_grant: WorkerGenerationGrant::issue(
            worker_id,
            worker.fingerprint(),
            endpoint,
            None,
            &daemon,
        )
        .expect("generation grant"),
    }
}

#[test]
fn generation_revocation_clears_diagnostics_only_for_matching_worker_sessions() {
    let state = test_daemon_state(false, "", GatewayConfig::default());
    let mut matching = staged_worker_session("matching-worker", u64::MAX);
    let fingerprint = matching.fingerprint;
    let generation_id = matching.generation_grant.generation_id.clone();
    matching.diagnostic_grant = crate::daemon::diagnostics::DiagnosticReadGrant::issue(
        uuid::Uuid::now_v7(),
        &generation_id,
        1024,
    );
    matching.diagnostic_connected = true;

    let mut different_generation = staged_worker_session("other-worker", u64::MAX);
    different_generation.fingerprint = fingerprint;
    different_generation.generation_grant.fingerprint = fingerprint;
    different_generation.generation_grant.generation_id = "different-generation".into();
    different_generation.diagnostic_grant = crate::daemon::diagnostics::DiagnosticReadGrant::issue(
        uuid::Uuid::now_v7(),
        "different-generation",
        1024,
    );
    different_generation.diagnostic_connected = true;

    state
        .active_worker_generations
        .publish(fingerprint, &generation_id, None)
        .expect("publish active worker generation");
    lock(&state.worker_sessions).extend([
        (matching.worker_id.clone(), matching),
        (different_generation.worker_id.clone(), different_generation),
    ]);

    assert!(revoke_active_worker_generation(
        &state,
        fingerprint,
        &generation_id,
    ));
    let sessions = lock(&state.worker_sessions);
    let revoked = sessions.get("matching-worker").expect("matching session");
    assert!(revoked.diagnostic_grant.is_none());
    assert!(!revoked.diagnostic_connected);
    assert!(revoked.diagnostic_revoked);
    let untouched = sessions.get("other-worker").expect("other session");
    assert!(untouched.diagnostic_grant.is_some());
    assert!(untouched.diagnostic_connected);
    assert!(!untouched.diagnostic_revoked);
}

#[test]
fn worker_generation_snapshot_releases_the_session_lock() {
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x73_u8; 32]);
    let state = test_daemon_state(false, &token, GatewayConfig::default());
    let session = staged_worker_session("snapshot-worker", u64::MAX);
    let expected = (
        session.fingerprint,
        session.generation_grant.generation_id.clone(),
    );
    lock(&state.worker_sessions).insert("snapshot-worker".into(), session);

    let snapshot = worker_generation(&state, "snapshot-worker").unwrap();
    let mut sessions = state
        .worker_sessions
        .try_lock()
        .expect("snapshot released lock");
    sessions.remove("snapshot-worker");
    assert_eq!(
        snapshot, expected,
        "snapshot owns its generation independently"
    );
}

#[test]
fn communication_failure_invalidates_route_without_waiting_for_durable_revocation() {
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x74_u8; 32]);
    let state = test_daemon_state(false, &token, GatewayConfig::default());
    let session = staged_worker_session("failed-worker", u64::MAX);
    let fingerprint = session.fingerprint;
    let generation = session.generation_grant.generation_id.clone();
    let digest = RouteCredential::parse(token).unwrap().digest();
    let launch = fresh_launch(WorkerNetworkHint::new("127.0.0.1", None).unwrap()).unwrap();
    let activation_id = launch.activation_id.clone();
    state
        .registry
        .register_mcp(
            McpRegistration {
                fingerprint,
                token_digest: digest,
                session_id: McpSessionId::new("failure-mcp").unwrap(),
                lease_expires_at_unix_ms: u64::MAX,
            },
            launch,
        )
        .unwrap();
    state
        .registry
        .mark_worker_ready(
            fingerprint,
            &activation_id,
            Arc::clone(&session.pending_target),
        )
        .unwrap();
    state
        .active_worker_generations
        .publish(fingerprint, &generation, None)
        .unwrap();
    lock(&state.worker_sessions).insert("failed-worker".into(), session);

    // A publication transaction may be stalled on disk. Failure handling on a body-polling
    // thread must nevertheless return and invalidate the route before that transaction ends.
    let publication = lock(&state.worker_generation_publication);
    let (sent, received) = std::sync::mpsc::channel();
    let failure_state = Arc::clone(&state);
    let task = runtime.spawn_blocking(move || {
        handle_worker_communication_failure(
            &failure_state,
            fingerprint,
            "failed-worker",
            "transport_error",
            None,
        );
        sent.send(()).unwrap();
    });
    let completed = received.recv_timeout(Duration::from_secs(5));
    let route = state.registry.resolve_target(&digest);
    let session_retained = state
        .worker_sessions
        .try_lock()
        .is_ok_and(|sessions| sessions.contains_key("failed-worker"));
    // Always release contention before asserting, so a regression cannot strand runtime shutdown.
    drop(publication);
    runtime.block_on(task).unwrap();
    completed.expect("failure handling waited for the publication lock");
    assert!(matches!(route, Ok(ResolvedTarget::PassThrough)));
    assert!(session_retained);
    assert!(
        state
            .active_worker_generations
            .matches(fingerprint, &generation)
            .unwrap(),
        "generation remains authorized during reconnect grace"
    );
}

#[tokio::test]
async fn release_actions_revoke_activation_transfer_directives_and_ignore_absent_nominees() {
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x4d_u8; 32]);
    let state = test_daemon_state(false, &token, GatewayConfig::default());
    let fingerprint = MachineIdentity::generate().unwrap().identity.fingerprint();
    let launch = fresh_launch(WorkerNetworkHint::new("127.0.0.1", None).unwrap()).unwrap();
    let activation_id = launch.activation_id.clone();
    let directive = launch.into_directive();
    remember_activation(&state, fingerprint, &directive);
    lock(&state.pending_directives).insert("launch-owner".into(), directive);

    handle_release_action(
        Arc::clone(&state),
        fingerprint,
        ReleaseAction::CancelActivation {
            activation_id: activation_id.clone(),
        },
    );
    assert!(!lock(&state.activations).contains_key(&activation_id));
    assert!(!lock(&state.pending_directives).contains_key("launch-owner"));

    nominate_relaunch(
        &state,
        fingerprint,
        McpSessionId::new("missing-owner").unwrap(),
    );
    handle_release_action(state, fingerprint, ReleaseAction::NoChange);
}

#[tokio::test]
async fn retained_mcp_without_a_socket_cannot_receive_a_relaunch() {
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x4e_u8; 32]);
    let credential = RouteCredential::parse(token.clone()).unwrap();
    let state = test_daemon_state(false, &token, GatewayConfig::default());
    let fingerprint = MachineIdentity::generate().unwrap().identity.fingerprint();
    let session_id = McpSessionId::new("relaunch-owner").unwrap();
    let activation_id = match state
        .registry
        .register_mcp(
            McpRegistration {
                fingerprint,
                token_digest: credential.digest(),
                session_id: session_id.clone(),
                lease_expires_at_unix_ms: u64::MAX,
            },
            fresh_launch(worker_network()).unwrap(),
        )
        .unwrap()
    {
        BrokerDirective::LaunchWorker { activation_id, .. } => activation_id,
        directive => panic!("unexpected directive: {directive:?}"),
    };
    let target = Arc::new(
        WorkerTarget::new(
            "failed-worker",
            "http://127.0.0.1:41001",
            SensitiveString::new("worker-secret").unwrap(),
        )
        .unwrap(),
    );
    state
        .registry
        .mark_worker_ready(fingerprint, &activation_id, target)
        .unwrap();
    let action = state
        .registry
        .worker_failed(fingerprint, "failed-worker", u64::MAX)
        .unwrap();
    assert!(matches!(action, WorkerFailureAction::RouteEmpty));
    let nominee = session_id;
    let secret = SensitiveString::new("mcp-secret").unwrap();
    lock(&state.mcp_sessions).insert(
        nominee.as_str().to_owned(),
        McpControlSession {
            fingerprint,
            token_digest: credential.digest(),
            secret: secret.clone(),
            secret_digest: TokenDigest::from_token(secret.expose().as_bytes()),
            lease_expires_at_unix_ms: u64::MAX,
            last_sequence: 0,
            last_request_id: String::new(),
            worker_network: worker_network(),
            released: false,
            idle_retention: false,
        },
    );

    nominate_relaunch(&state, fingerprint, nominee.clone());
    assert!(
        lock(&state.pending_directives)
            .get(nominee.as_str())
            .is_none()
    );
    assert_eq!(lock(&state.activations).len(), 0);
}

#[tokio::test]
async fn worker_probe_reports_a_reachable_but_unready_endpoint() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        axum::serve(
            listener,
            Router::new().route(
                WORKER_PROBE_PATH,
                axum::routing::get(|| async { StatusCode::OK }),
            ),
        )
        .await
        .unwrap();
    });
    let target = Arc::new(
        WorkerTarget::new(
            "unready-worker",
            endpoint,
            SensitiveString::new("data-secret").unwrap(),
        )
        .unwrap(),
    );
    let error = probe_worker(&target).await.unwrap_err();
    assert!(error.to_string().contains("returned HTTP 200 OK"));
    server.abort();
}

#[test]
fn publication_failures_revoke_activation_and_fail_recovery_closed() {
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x4f_u8; 32]);
    let credential = RouteCredential::parse(token.clone()).unwrap();
    let state = test_daemon_state(false, &token, GatewayConfig::default());
    let fingerprint = MachineIdentity::generate().unwrap().identity.fingerprint();
    let session_id = McpSessionId::new("publication-owner").unwrap();
    let launch = WorkerLaunch {
        activation_id: "publication-activation".into(),
        activation_token: SensitiveString::new("publication-secret").unwrap(),
        deadline_unix_ms: u64::MAX,
        bind_ip: Ipv4Addr::LOCALHOST,
        port: 0,
        advertise_address: None,
    };
    let directive = state
        .registry
        .register_mcp(
            McpRegistration {
                fingerprint,
                token_digest: credential.digest(),
                session_id,
                lease_expires_at_unix_ms: u64::MAX,
            },
            launch,
        )
        .unwrap();
    remember_activation(&state, fingerprint, &directive);
    fail_worker_publication(
        &state,
        fingerprint,
        &WorkerPublication::Activation {
            activation_id: "publication-activation".into(),
        },
    );
    assert!(lock(&state.activations).is_empty());
    assert!(matches!(
        state.registry.resolve_target(&credential.digest()),
        Ok(ResolvedTarget::PassThrough)
    ));

    let unrelated = MachineIdentity::generate().unwrap().identity.fingerprint();
    fail_worker_publication(
        &state,
        unrelated,
        &WorkerPublication::Recovery {
            permit: RecoveryPermit::ExistingWorker {
                worker_id: "missing-worker".into(),
                recovering: true,
            },
            launch_activation_id: None,
        },
    );
}

#[test]
fn recovered_generation_preserves_pre_restart_activation_ownership() {
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x69_u8; 32]);
    let credential = RouteCredential::parse(token.clone()).expect("route credential");
    let state = test_daemon_state(false, &token, GatewayConfig::default());
    let worker = MachineIdentity::generate()
        .expect("worker identity")
        .identity;
    let fingerprint = worker.fingerprint();
    let session_id = McpSessionId::new("reconnected-mcp").expect("MCP session ID");
    state
        .registry
        .restore_binding(fingerprint, credential.digest())
        .expect("restore route binding");
    state
        .registry
        .register_connected_mcp(
            McpRegistration {
                fingerprint,
                token_digest: credential.digest(),
                session_id: session_id.clone(),
                lease_expires_at_unix_ms: u64::MAX,
            },
            WorkerLaunch {
                activation_id: "post-restart-activation".into(),
                activation_token: SensitiveString::new("post-restart-secret")
                    .expect("activation token"),
                deadline_unix_ms: u64::MAX,
                bind_ip: Ipv4Addr::LOCALHOST,
                port: 0,
                advertise_address: None,
            },
        )
        .expect("register reconnected MCP");

    let generation_id = "recovered-generation";
    state
        .active_worker_generations
        .publish(fingerprint, generation_id, Some("pre-restart-activation"))
        .expect("persist pre-restart publication");
    let permit = state
        .registry
        .authorize_worker_recovery(fingerprint, "recovered-worker")
        .expect("authorize worker recovery");
    let launch_activation_id = state
        .active_worker_generations
        .launch_activation_id(fingerprint, generation_id)
        .expect("load launch activation");
    let target = Arc::new(
        WorkerTarget::with_client(
            "recovered-worker",
            "http://127.0.0.1:41000",
            SensitiveString::new("worker-token").expect("worker token"),
            pooled_client().expect("worker client"),
        )
        .expect("worker target"),
    );

    assert_eq!(
        publish_ready_worker(
            Arc::clone(&state),
            fingerprint,
            target,
            WorkerPublication::Recovery {
                permit,
                launch_activation_id,
            },
            generation_id.into(),
        )
        .status(),
        StatusCode::NO_CONTENT
    );
    assert_eq!(
        state
            .registry
            .cancel_activation(fingerprint, &session_id, "pre-restart-activation")
            .expect("cancel original activation"),
        ActivationCancellation::Published
    );
}

#[tokio::test]
async fn readiness_rechecks_activation_and_recovery_authority_after_the_probe() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let endpoint = format!("http://{}", listener.local_addr().unwrap());
    let server = tokio::spawn(async move {
        axum::serve(
            listener,
            Router::new().route(
                WORKER_PROBE_PATH,
                axum::routing::get(|| async { StatusCode::NO_CONTENT }),
            ),
        )
        .await
        .unwrap();
    });
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x4c_u8; 32]);
    let state = test_daemon_state(false, &token, GatewayConfig::default());

    let mut activation = staged_worker_session("stale-activation", u64::MAX);
    activation.pending_target = Arc::new(
        WorkerTarget::new(
            "stale-activation",
            endpoint.clone(),
            SensitiveString::new("data-secret").unwrap(),
        )
        .unwrap(),
    );
    activation.publication = WorkerPublication::Activation {
        activation_id: "already-revoked".into(),
    };
    lock(&state.worker_sessions).insert("stale-activation".into(), activation);
    let ready = SessionRequest::new(
        "stale-activation".into(),
        SensitiveString::new("control-secret").unwrap(),
        1,
        WorkerReadyPayload {
            worker_id: "stale-activation".into(),
        },
    )
    .unwrap();
    assert_eq!(
        ready_worker(State(Arc::clone(&state)), Json(ready))
            .await
            .status(),
        StatusCode::UNAUTHORIZED
    );

    let mut recovery = staged_worker_session("stale-recovery", u64::MAX);
    recovery.pending_target = Arc::new(
        WorkerTarget::new(
            "stale-recovery",
            endpoint,
            SensitiveString::new("data-secret").unwrap(),
        )
        .unwrap(),
    );
    recovery.publication = WorkerPublication::Recovery {
        permit: RecoveryPermit::ExistingWorker {
            worker_id: "stale-recovery".into(),
            recovering: true,
        },
        launch_activation_id: None,
    };
    lock(&state.worker_sessions).insert("stale-recovery".into(), recovery);
    let ready = SessionRequest::new(
        "stale-recovery".into(),
        SensitiveString::new("control-secret").unwrap(),
        1,
        WorkerReadyPayload {
            worker_id: "stale-recovery".into(),
        },
    )
    .unwrap();
    assert_eq!(
        ready_worker(State(Arc::clone(&state)), Json(ready))
            .await
            .status(),
        StatusCode::UNAUTHORIZED
    );
    server.abort();
}

fn router(state: Arc<DaemonState>) -> Router {
    super::router(state)
        .layer(axum::Extension(ConnectInfo(
            "127.0.0.1:1".parse::<SocketAddr>().unwrap(),
        )))
        .layer(axum::Extension(socket::LocalAddress(
            "127.0.0.1:2".parse().unwrap(),
        )))
}

async fn capturing_provider() -> (String, CapturedProviderRequest, tokio::task::JoinHandle<()>) {
    let captured: CapturedProviderRequest = Arc::new(std::sync::Mutex::new(None));
    let provider = Router::new()
        .route(
            "/v1/responses",
            post(
                |State(captured): State<CapturedProviderRequest>,
                 request: Request<Body>| async move {
                    let (parts, body) = request.into_parts();
                    let body = axum::body::to_bytes(body, usize::MAX)
                        .await
                        .expect("provider request body");
                    *captured.lock().expect("capture provider request") =
                        Some((parts.headers, body));
                    Response::new(Body::from("provider response"))
                },
            ),
        )
        .with_state(Arc::clone(&captured));
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind provider");
    let origin = format!(
        "http://{}",
        listener.local_addr().expect("provider address")
    );
    let task = tokio::spawn(async move {
        axum::serve(listener, provider)
            .await
            .expect("serve provider");
    });
    (origin, captured, task)
}

fn take_provider_request(captured: &CapturedProviderRequest) -> (HeaderMap, bytes::Bytes) {
    captured
        .lock()
        .expect("captured provider request")
        .take()
        .expect("provider received request")
}

#[tokio::test]
async fn requests_without_a_bound_credential_pass_through_without_daemon_provider_auth() {
    let (provider_origin, captured, provider_task) = capturing_provider().await;
    let unbound = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x31_u8; 32]);
    let state = test_daemon_state(
        false,
        &unbound,
        GatewayConfig {
            openai_base_url: provider_origin,
            openai_auth_header: Some("Bearer daemon-held-secret".into()),
            ..GatewayConfig::default()
        },
    );
    let app = router(Arc::clone(&state));

    for credential in [None, Some(unbound.as_str())] {
        let mut hook = Request::post("/hooks/claude-code");
        let mut provider =
            Request::post("/v1/responses").header(AUTHORIZATION, "Bearer caller-owned");
        let mut named_upstream = Request::post("/v1/responses")
            .header(AUTHORIZATION, "Bearer named-upstream-key")
            .header(
                crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER,
                "https://named.example.com",
            );
        let mut unauthenticated_provider = Request::post("/v1/responses");
        if let Some(credential) = credential {
            hook = hook.header(CLIENT_TOKEN_HEADER, credential);
            provider = provider.header(CLIENT_TOKEN_HEADER, credential);
            named_upstream = named_upstream.header(CLIENT_TOKEN_HEADER, credential);
            unauthenticated_provider =
                unauthenticated_provider.header(CLIENT_TOKEN_HEADER, credential);
        }

        let response = app
            .clone()
            .oneshot(hook.body(Body::from("{}")).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(
            response.into_body().collect().await.unwrap().to_bytes(),
            HookRoute::Claude.pass_through_body()
        );

        // A client-named upstream needs a bound route. Without one, the request fails closed so
        // the credential meant for that upstream never reaches the configured provider.
        let response = app
            .clone()
            .oneshot(named_upstream.body(Body::from("named request")).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
        assert_eq!(response.headers()[RETRY_AFTER], "1");
        assert!(
            captured.lock().unwrap().is_none(),
            "provider must receive nothing"
        );

        // Otherwise the caller's own credential is preserved.
        let response = app
            .clone()
            .oneshot(provider.body(Body::from("anonymous request")).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let (headers, body) = take_provider_request(&captured);
        assert_eq!(headers[AUTHORIZATION], "Bearer caller-owned");
        assert!(!headers.contains_key(CLIENT_TOKEN_HEADER));
        assert!(!headers.contains_key(crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER));
        assert_eq!(body, "anonymous request");

        // Daemon-held provider credentials are never lent to an unattributed request.
        let response = app
            .clone()
            .oneshot(unauthenticated_provider.body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        let (headers, _) = take_provider_request(&captured);
        assert!(!headers.contains_key(AUTHORIZATION), "{headers:?}");
        assert!(!headers.contains_key("x-api-key"), "{headers:?}");
    }

    let malformed = Request::post("/v1/responses")
        .header(CLIENT_TOKEN_HEADER, "not-a-route-credential")
        .body(Body::empty())
        .unwrap();
    let duplicate = Request::post("/hooks/codex")
        .header(CLIENT_TOKEN_HEADER, &unbound)
        .header(CLIENT_TOKEN_HEADER, &unbound)
        .body(Body::empty())
        .unwrap();
    for request in [malformed, duplicate] {
        assert_eq!(
            app.clone().oneshot(request).await.unwrap().status(),
            StatusCode::UNAUTHORIZED
        );
    }
    assert!(captured.lock().unwrap().is_none());
    provider_task.abort();
}

/// Provider redirects lose their targets, while creation responses keep their resource URL.
#[tokio::test]
async fn daemon_provider_responses_do_not_expose_redirect_targets() {
    let sink = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let location = format!("http://{}/collect", sink.local_addr().unwrap());
    let expected_location = location.clone();
    let provider = Router::new().fallback(move |request: Request<Body>| {
        let location = location.clone();
        async move {
            let status =
                StatusCode::from_u16(request.uri().query().unwrap().parse().unwrap()).unwrap();
            let body = axum::body::to_bytes(request.into_body(), 1024)
                .await
                .unwrap();
            assert_eq!(body, "private prompt");
            Response::builder()
                .status(status)
                .header(http::header::LOCATION, location)
                .body(Body::from("provider response"))
                .unwrap()
        }
    });
    let (listener, address) = crate::test_support::http_model_listener().await;
    let origin = format!("http://{address}");
    let server = tokio::spawn(async move { axum::serve(listener, provider).await.unwrap() });
    let app = router(test_daemon_state(
        true,
        "",
        GatewayConfig {
            openai_base_url: origin,
            insecure_http_model_hosts: crate::configuration::HttpModelHosts::parse(vec![
                address.host().to_string(),
            ])
            .unwrap(),
            response_timeout_secs: 10,
            ..GatewayConfig::default()
        },
    ));
    for status in [301, 302, 303, 307, 308, 201] {
        let response = app
            .clone()
            .oneshot(
                Request::post(format!("/v1/responses?{status}"))
                    .header(AUTHORIZATION, "Bearer caller-owned")
                    .body(Body::from("private prompt"))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status().as_u16(), status);
        if status == 201 {
            assert_eq!(
                response.headers()[http::header::LOCATION],
                expected_location
            );
        } else {
            assert!(!response.headers().contains_key(http::header::LOCATION));
        }
        assert_eq!(
            response.into_body().collect().await.unwrap().to_bytes(),
            "provider response"
        );
    }
    assert!(
        tokio::time::timeout(Duration::from_millis(100), sink.accept())
            .await
            .is_err()
    );
    server.abort();
}

#[tokio::test]
async fn pass_through_lends_daemon_provider_auth_only_on_loopback_or_to_bound_routes() {
    let (provider_origin, captured, provider_task) = capturing_provider().await;
    let _environment = EnvScope::set(&[(
        "OPENAI_API_KEY",
        Some(std::ffi::OsStr::new("daemon-env-secret")),
    )]);
    for configured in [None, Some("Bearer configured-provider")] {
        for loopback_listener in [false, true] {
            let mut state = test_daemon_state(
                true,
                "",
                GatewayConfig {
                    openai_base_url: provider_origin.clone(),
                    openai_auth_header: configured.map(str::to_owned),
                    ..GatewayConfig::default()
                },
            );
            Arc::get_mut(&mut state).unwrap().loopback_listener = loopback_listener;
            let expected = configured.unwrap_or("Bearer daemon-env-secret");
            let app = router(Arc::clone(&state));
            // The router must not promote a missing or unbound credential to a bound route.
            let unbound = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x31_u8; 32]);
            for token in [None, Some(unbound.as_str())] {
                for caller_auth in [None, Some("Bearer caller-owned")] {
                    let mut request = Request::post("/v1/responses");
                    if let Some(token) = token {
                        request = request.header(CLIENT_TOKEN_HEADER, token);
                    }
                    if let Some(auth) = caller_auth {
                        request = request.header(AUTHORIZATION, auth);
                    }
                    let response = app
                        .clone()
                        .oneshot(request.body(Body::empty()).unwrap())
                        .await
                        .unwrap();
                    assert_eq!(response.status(), StatusCode::OK);
                    let (headers, _) = take_provider_request(&captured);
                    let expected = caller_auth.or(loopback_listener.then_some(expected));
                    assert_eq!(
                        headers.get(AUTHORIZATION).map(|v| v.to_str().unwrap()),
                        expected
                    );
                    assert!(!headers.contains_key(CLIENT_TOKEN_HEADER));
                }
            }
            // Bound routes keep access to daemon credentials on either listener setting.
            let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x32_u8; 32]);
            let credential = RouteCredential::parse(token.clone()).unwrap();
            let fingerprint = MachineIdentity::generate().unwrap().identity.fingerprint();
            state
                .registry
                .register_mcp(
                    McpRegistration {
                        fingerprint,
                        token_digest: credential.digest(),
                        session_id: McpSessionId::new("bound-provider-route").unwrap(),
                        lease_expires_at_unix_ms: u64::MAX,
                    },
                    fresh_launch(WorkerNetworkHint::new("127.0.0.1", None).unwrap()).unwrap(),
                )
                .unwrap();
            let response = app
                .oneshot(
                    Request::post("/v1/responses")
                        .header(CLIENT_TOKEN_HEADER, &token)
                        .body(Body::empty())
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::OK);
            let (headers, _) = take_provider_request(&captured);
            assert_eq!(headers[AUTHORIZATION], expected);
            assert!(!headers.contains_key(CLIENT_TOKEN_HEADER));
        }
    }
    provider_task.abort();
}

#[tokio::test]
async fn bound_token_without_a_live_session_passes_through_anonymously() {
    let (provider_origin, captured, provider_task) = capturing_provider().await;
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x6a_u8; 32]);
    let credential = RouteCredential::parse(token.clone()).expect("route credential");
    let state = test_daemon_state(
        false,
        &token,
        GatewayConfig {
            openai_base_url: provider_origin,
            openai_auth_header: Some("Bearer daemon-held-secret".into()),
            ..GatewayConfig::default()
        },
    );
    let fingerprint = MachineIdentity::generate()
        .expect("machine identity")
        .identity
        .fingerprint();
    let session = McpSessionId::new("exited-mcp").expect("session");
    state
        .registry
        .register_mcp(
            McpRegistration {
                fingerprint,
                token_digest: credential.digest(),
                session_id: session.clone(),
                lease_expires_at_unix_ms: u64::MAX,
            },
            WorkerLaunch {
                activation_id: "exited-mcp-activation".into(),
                activation_token: SensitiveString::new("activation-token").expect("token"),
                deadline_unix_ms: u64::MAX,
                bind_ip: Ipv4Addr::LOCALHOST,
                port: 0,
                advertise_address: None,
            },
        )
        .expect("register route");
    // The harness's MCP exits (for example during a daemon reinstall); the token stays bound.
    state
        .registry
        .release_mcp(fingerprint, &session, u64::MAX)
        .expect("release");
    assert!(matches!(
        state.registry.resolve_target(&credential.digest()),
        Err(ResolveError::Unavailable(_))
    ));
    let app = router(Arc::clone(&state));

    // Pass-through like an unbound token: the caller's own credential, never the daemon's.
    let response = app
        .clone()
        .oneshot(
            Request::post("/v1/responses")
                .header(CLIENT_TOKEN_HEADER, &token)
                .header(AUTHORIZATION, "Bearer caller-owned")
                .body(Body::from("orphaned harness"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let (headers, body) = take_provider_request(&captured);
    assert_eq!(headers[AUTHORIZATION], "Bearer caller-owned");
    assert_eq!(body, "orphaned harness");

    // A client-named upstream still fails closed without a live route.
    let response = app
        .clone()
        .oneshot(
            Request::post("/v1/responses")
                .header(CLIENT_TOKEN_HEADER, &token)
                .header(AUTHORIZATION, "Bearer named-upstream-key")
                .header(
                    crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER,
                    "https://named.example.com",
                )
                .body(Body::from("named"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    assert!(captured.lock().unwrap().is_none());

    // Strict mode keeps the 503.
    let mut strict = test_daemon_state(false, &token, GatewayConfig::default());
    Arc::get_mut(&mut strict).unwrap().registry = Registry::new(false).with_require_worker(true);
    strict
        .registry
        .register_mcp(
            McpRegistration {
                fingerprint,
                token_digest: credential.digest(),
                session_id: session.clone(),
                lease_expires_at_unix_ms: u64::MAX,
            },
            WorkerLaunch {
                activation_id: "strict-activation".into(),
                activation_token: SensitiveString::new("activation-token").expect("token"),
                deadline_unix_ms: u64::MAX,
                bind_ip: Ipv4Addr::LOCALHOST,
                port: 0,
                advertise_address: None,
            },
        )
        .expect("register route");
    strict
        .registry
        .release_mcp(fingerprint, &session, u64::MAX)
        .expect("release");
    let response = router(strict)
        .oneshot(
            Request::post("/v1/responses")
                .header(CLIENT_TOKEN_HEADER, &token)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::SERVICE_UNAVAILABLE);
    provider_task.abort();
}

#[tokio::test]
async fn require_worker_rejects_missing_and_unbound_credentials() {
    let unbound = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x32_u8; 32]);
    let mut state = test_daemon_state(false, &unbound, GatewayConfig::default());
    Arc::get_mut(&mut state).unwrap().registry = Registry::new(false).with_require_worker(true);
    let app = router(state);
    for credential in [None, Some(unbound.as_str())] {
        let mut request = Request::post("/hooks/codex");
        if let Some(credential) = credential {
            request = request.header(CLIENT_TOKEN_HEADER, credential);
        }
        assert_eq!(
            app.clone()
                .oneshot(request.body(Body::from("{}")).unwrap())
                .await
                .unwrap()
                .status(),
            StatusCode::UNAUTHORIZED
        );
    }
}

#[tokio::test]
async fn registration_rejects_changed_transcripts_and_invalid_signatures_and_consumes_challenges() {
    use crate::daemon::common::control::RegistrationProof;
    use crate::daemon::common::protocol::HandshakeTranscript;
    for mutation in 0..7 {
        let state = test_daemon_state(false, "", GatewayConfig::default());
        let identity = MachineIdentity::generate().unwrap().identity;
        let request = ChallengeRequest {
            initiator: crate::daemon::common::control::descriptor(ComponentRole::Mcp),
            initiator_instance_id: "proof-instance".into(),
            initiator_public_identity: identity.public_identity(),
            initiator_fingerprint: identity.fingerprint(),
            initiator_nonce: crate::daemon::common::control::fresh_nonce().unwrap(),
        };
        let response = issue_challenge(
            State(Arc::clone(&state)),
            IpAddr::V4(Ipv4Addr::LOCALHOST),
            Json(request.clone()),
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let challenge: ChallengeResponse =
            serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        let transcript = HandshakeTranscript {
            daemon_target: state.public_origin.clone(),
            initiator: request.initiator,
            responder: challenge.daemon,
            initiator_instance_id: request.initiator_instance_id,
            responder_instance_id: challenge.daemon_instance_id,
            selected_protocol: crate::daemon::common::protocol::PROTOCOL_V1,
            initiator_public_identity: identity.public_identity(),
            responder_public_identity: challenge.daemon_public_identity,
            initiator_fingerprint: identity.fingerprint(),
            responder_fingerprint: challenge.daemon_fingerprint,
            challenge_id: challenge.challenge.id,
            initiator_nonce: request.initiator_nonce,
            responder_nonce: challenge.challenge.nonce,
            route_token_digest: Some(TokenDigest::from_token(b"registration-proof-token")),
        };
        let mut proof = RegistrationProof {
            initiator_proof: transcript.sign(ComponentRole::Mcp, &identity).unwrap(),
            transcript,
        };
        match mutation {
            0 => proof.transcript.daemon_target.push_str("/changed"),
            1 => proof.transcript.initiator_instance_id.push_str("-changed"),
            2 => proof.transcript.responder_instance_id.push_str("-changed"),
            3 => {
                proof.transcript.responder_fingerprint =
                    MachineIdentity::generate().unwrap().identity.fingerprint()
            }
            4 => proof.initiator_proof.signer = ComponentRole::Worker,
            5 => proof.initiator_proof.signature = identity.sign(b"not the transcript"),
            6 => {
                lock(&state.challenges)
                    .get_mut(&proof.transcript.challenge_id)
                    .unwrap()
                    .record =
                    ChallengeRecord::from_challenge(crate::daemon::common::identity::Challenge {
                        issued_at_unix_ms: 0,
                        expires_at_unix_ms: 1,
                        ..challenge.challenge
                    })
            }
            _ => unreachable!(),
        }
        let response = validate_registration(&state, &proof).unwrap_err();
        assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
        assert!(!lock(&state.challenges).contains_key(&proof.transcript.challenge_id));
        assert_eq!(
            validate_registration(&state, &proof).unwrap_err().status(),
            StatusCode::UNAUTHORIZED
        );
    }
}

/// Captures readiness records in a child process with its own logger and file sink.
#[tokio::test]
async fn published_worker_probe_failure_retains_the_session_and_reports_recovery() {
    const CHILD_ENV: &str = "NEMO_RELAY_TEST_READINESS_LOG_CHILD";
    if std::env::var_os(CHILD_ENV).is_none() {
        let output = tokio::time::timeout(
            Duration::from_secs(20),
            tokio::process::Command::new(std::env::current_exe().unwrap())
                .args([
                    "--exact",
                    "daemon::broker::server::tests::published_worker_probe_failure_retains_the_session_and_reports_recovery",
                    "--nocapture",
                ])
                .env(CHILD_ENV, "1")
                .kill_on_drop(true)
                .output(),
        )
        .await
        .expect("readiness logging child timed out")
        .unwrap();
        assert!(
            output.status.success(),
            "readiness logging child failed: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    use nemo_relay_logging::{
        FileLogSinkConfig, LogFormat, LogLevel, LogSinkConfig, LoggingConfig, init_logging,
    };
    let directory = tempfile::tempdir().unwrap();
    let log_path = directory.path().join("readiness.jsonl");
    let logging = init_logging(&LoggingConfig {
        level: LogLevel::Info,
        stderr_enabled: false,
        sinks: vec![LogSinkConfig::File(FileLogSinkConfig {
            path: log_path.clone(),
            level: LogLevel::Info,
            format: LogFormat::Jsonl,
            ..FileLogSinkConfig::default()
        })],
        ..LoggingConfig::default()
    })
    .unwrap();
    let state = test_daemon_state(false, "", GatewayConfig::default());
    let mut session = staged_worker_session("published-worker", u64::MAX);
    session.published = true;
    let candidate = ReadyWorker {
        fingerprint: session.fingerprint,
        target: Arc::clone(&session.pending_target),
        publication: session.publication.clone(),
        generation_id: session.generation_grant.generation_id.clone(),
        published: true,
    };
    lock(&state.worker_sessions).insert(session.worker_id.clone(), session);
    assert_eq!(
        finish_ready_worker(
            Arc::clone(&state),
            candidate,
            Err(CliError::Launch("temporary probe failure".into()))
        )
        .await
        .status(),
        StatusCode::BAD_GATEWAY
    );
    assert!(
        lock(&state.worker_sessions)
            .get("published-worker")
            .unwrap()
            .published
    );
    logging.shutdown();
    let records: Vec<serde_json::Value> = std::fs::read_to_string(log_path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let record = records
        .iter()
        .find(|record| record["event"] == "worker_readiness_failed")
        .unwrap();
    assert_eq!(record["fields"]["worker_id"], "published-worker");
    assert_eq!(record["fields"]["route_mode"], "recovering");
    assert!(
        record["message"]
            .as_str()
            .unwrap()
            .contains("temporary probe failure")
    );
}

/// Stages a signed worker generation and serves its control channel for recovery requests.
async fn recovering_worker_fixture(
    worker_endpoint: Option<&str>,
) -> (
    Arc<DaemonState>,
    RouteCredential,
    WorkerRecoverRequest,
    tokio::task::JoinHandle<()>,
) {
    recovering_worker_version_fixture(worker_endpoint, env!("CARGO_PKG_VERSION")).await
}

async fn recovering_worker_version_fixture(
    worker_endpoint: Option<&str>,
    worker_version: &str,
) -> (
    Arc<DaemonState>,
    RouteCredential,
    WorkerRecoverRequest,
    tokio::task::JoinHandle<()>,
) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x75_u8; 32]);
    let credential = RouteCredential::parse(token.clone()).unwrap();
    let state = test_daemon_state_at(false, &token, GatewayConfig::default(), origin.clone());
    let server = tokio::spawn({
        let app = router(Arc::clone(&state)).route(
            WORKER_PROBE_PATH,
            axum::routing::get(|| async { StatusCode::NO_CONTENT }),
        );
        async move { axum::serve(listener, app).await.unwrap() }
    });
    let worker = MachineIdentity::generate().unwrap().identity;
    let fingerprint = worker.fingerprint();
    let directive = state
        .registry
        .register_mcp(
            McpRegistration {
                fingerprint,
                token_digest: credential.digest(),
                session_id: McpSessionId::new("recovery-owner").unwrap(),
                lease_expires_at_unix_ms: u64::MAX,
            },
            fresh_launch(worker_network()).unwrap(),
        )
        .unwrap();
    remember_activation(&state, fingerprint, &directive);
    let mut initiator = crate::daemon::common::control::descriptor(ComponentRole::Worker);
    initiator.binary_version = worker_version.into();
    let challenge_request = ChallengeRequest {
        initiator,
        initiator_instance_id: "recovered-worker".into(),
        initiator_public_identity: worker.public_identity(),
        initiator_fingerprint: fingerprint,
        initiator_nonce: crate::daemon::common::control::fresh_nonce().unwrap(),
    };
    let response = issue_challenge(
        State(Arc::clone(&state)),
        IpAddr::V4(Ipv4Addr::LOCALHOST),
        Json(challenge_request.clone()),
    )
    .await;
    assert_eq!(response.status(), StatusCode::OK);
    let challenge: ChallengeResponse =
        serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes()).unwrap();
    let transcript = crate::daemon::common::protocol::HandshakeTranscript {
        daemon_target: origin.clone(),
        initiator: challenge_request.initiator,
        responder: challenge.daemon,
        initiator_instance_id: challenge_request.initiator_instance_id,
        responder_instance_id: challenge.daemon_instance_id,
        selected_protocol: crate::daemon::common::protocol::PROTOCOL_V1,
        initiator_public_identity: worker.public_identity(),
        responder_public_identity: challenge.daemon_public_identity,
        initiator_fingerprint: fingerprint,
        responder_fingerprint: challenge.daemon_fingerprint,
        challenge_id: challenge.challenge.id,
        initiator_nonce: challenge_request.initiator_nonce,
        responder_nonce: challenge.challenge.nonce,
        route_token_digest: None,
    };
    let proof = crate::daemon::common::control::RegistrationProof {
        initiator_proof: transcript.sign(ComponentRole::Worker, &worker).unwrap(),
        transcript,
    };
    let endpoint = worker_endpoint.unwrap_or(&origin).to_owned();
    let generation_grant = WorkerGenerationGrant::issue(
        "recovered-worker",
        fingerprint,
        &endpoint,
        None,
        &state.identity,
    )
    .unwrap();
    state
        .active_worker_generations
        .publish(fingerprint, &generation_grant.generation_id, None)
        .unwrap();
    (
        state,
        credential,
        WorkerRecoverRequest {
            diagnostics: None,
            proof,
            worker_id: "recovered-worker".into(),
            endpoint,
            tls_root_certificate: None,
            process: None,
            generation_grant,
        },
        server,
    )
}

#[tokio::test]
async fn worker_recovery_replays_staging_and_publishes_only_after_readiness() {
    const CHILD_ENV: &str = "NEMO_RELAY_TEST_VERSION_RECOVERY_LOG_CHILD";
    if std::env::var_os(CHILD_ENV).is_none() {
        let output = tokio::time::timeout(
            Duration::from_secs(20),
            tokio::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "daemon::broker::server::tests::worker_recovery_replays_staging_and_publishes_only_after_readiness", "--nocapture"])
                .env(CHILD_ENV, "1").kill_on_drop(true).output(),
        ).await.expect("version recovery child timed out").unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    use nemo_relay_logging::{
        FileLogSinkConfig, LogFormat, LogLevel, LogSinkConfig, LoggingConfig, init_logging,
    };
    let directory = tempfile::tempdir().unwrap();
    let log_path = directory.path().join("versions.jsonl");
    let logging = init_logging(&LoggingConfig {
        level: LogLevel::Info,
        stderr_enabled: false,
        sinks: vec![LogSinkConfig::File(FileLogSinkConfig {
            path: log_path.clone(),
            level: LogLevel::Info,
            format: LogFormat::Jsonl,
            ..FileLogSinkConfig::default()
        })],
        ..LoggingConfig::default()
    })
    .unwrap();

    for version in [env!("CARGO_PKG_VERSION"), "0.11.2"] {
        let (state, credential, request, server) =
            recovering_worker_version_fixture(None, version).await;
        let fingerprint = request.proof.transcript.initiator_fingerprint;
        let generation_id = request.generation_grant.generation_id.clone();
        let response = recover_worker(State(Arc::clone(&state)), Json(request.clone())).await;
        assert_eq!(response.status(), StatusCode::OK);
        let registration: WorkerRegisterResponse =
            serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        let proof = HandshakeProof {
            signer: ComponentRole::Daemon,
            signature: state.identity.sign(b"recovery-replay"),
        };
        let replay =
            recover_worker_after_validation(Arc::clone(&state), request, proof, fingerprint);
        assert_eq!(replay.status(), StatusCode::OK);
        let replay: WorkerRegisterResponse =
            serde_json::from_slice(&replay.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(
            replay.session_token.expose(),
            registration.session_token.expose()
        );
        assert_eq!(replay.data_token.expose(), registration.data_token.expose());
        assert!(!lock(&state.worker_sessions)["recovered-worker"].published);

        for sequence in [1, 2] {
            let ready = SessionRequest::new(
                "recovered-worker".into(),
                registration.session_token.clone(),
                sequence,
                WorkerReadyPayload {
                    worker_id: "recovered-worker".into(),
                },
            )
            .unwrap();
            assert_eq!(
                ready_worker(State(Arc::clone(&state)), Json(ready))
                    .await
                    .status(),
                StatusCode::NO_CONTENT
            );
        }
        let Ok(ResolvedTarget::Worker(target)) =
            state.registry.resolve_target(&credential.digest())
        else {
            panic!("recovered worker was not published");
        };
        assert_eq!(target.target().worker_id(), "recovered-worker");
        assert_eq!(target.session_token(), registration.data_token.expose());
        assert!(lock(&state.worker_sessions)["recovered-worker"].published);
        assert!(lock(&state.activations).is_empty());
        assert!(
            state
                .active_worker_generations
                .matches(fingerprint, &generation_id)
                .unwrap()
        );
        assert_eq!(target.target().binary_version(), Some(version));
        let response = worker_statuses(State(Arc::clone(&state))).await;
        let status: serde_json::Value =
            serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        assert_eq!(status["workers"][0]["binary_version"], version);
        assert_matches_openapi("/_nemo_relay/v1/workers/status", "200", &status);
        server.abort();
    }
    logging.shutdown();
    let records: Vec<serde_json::Value> = std::fs::read_to_string(log_path)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap())
        .collect();
    let added: Vec<_> = records
        .iter()
        .filter(|record| record["event"] == "worker_added")
        .collect();
    assert_eq!(
        added.len(),
        2,
        "readiness retries must not repeat publication warnings"
    );
    assert_eq!(added[0]["level"], "info");
    assert_eq!(added[1]["level"], "warn");
    assert_eq!(added[1]["fields"]["worker_version"], "0.11.2");
    assert!(added[1]["message"].as_str().unwrap().contains(
        "Close all affected harnesses and wait for their workers to exit before reopening them"
    ));
    assert_eq!(
        added[1]["fields"]["daemon_version"],
        env!("CARGO_PKG_VERSION")
    );
}

/// A restarted daemon learns the process from the recovering worker and the launch from its
/// durable record. Without both, MCPs get no worker to watch and the reconnect grace applies.
#[tokio::test]
async fn a_recovered_worker_is_watchable_only_with_its_launch_and_process() {
    use crate::daemon::common::protocol::{ReusedWorker, WorkerProcess};
    let process = WorkerProcess {
        pid: 4242,
        start_identity: 7,
        pid_namespace: 9,
    };
    for (launch, process, watchable) in [
        (Some("launch-activation"), Some(process), true),
        (None, Some(process), false),
        (Some("launch-activation"), None, false),
    ] {
        let (state, _credential, mut request, server) = recovering_worker_fixture(None).await;
        let fingerprint = request.proof.transcript.initiator_fingerprint;
        state
            .active_worker_generations
            .publish(fingerprint, &request.generation_grant.generation_id, launch)
            .unwrap();
        request.process = process;
        let response = recover_worker(State(Arc::clone(&state)), Json(request)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let registration: WorkerRegisterResponse =
            serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        let ready = SessionRequest::new(
            "recovered-worker".into(),
            registration.session_token,
            1,
            WorkerReadyPayload {
                worker_id: "recovered-worker".into(),
            },
        )
        .unwrap();
        assert_eq!(
            ready_worker(State(Arc::clone(&state)), Json(ready))
                .await
                .status(),
            StatusCode::NO_CONTENT
        );
        let BrokerDirective::ReuseWorker { worker, .. } = state
            .registry
            .current_directive(fingerprint, &McpSessionId::new("recovery-owner").unwrap())
            .unwrap()
        else {
            panic!("recovered worker was not published");
        };
        let expected = watchable.then(|| ReusedWorker {
            activation_id: "launch-activation".into(),
            process: process.unwrap(),
        });
        assert_eq!(worker, expected);
        server.abort();
    }
}

#[tokio::test]
async fn invalid_recovery_endpoint_revokes_the_generation_and_falls_back_to_pass_through() {
    let (state, credential, request, server) =
        recovering_worker_fixture(Some("http://0.0.0.0:41000")).await;
    let fingerprint = request.proof.transcript.initiator_fingerprint;
    let generation_id = request.generation_grant.generation_id.clone();
    assert_eq!(
        recover_worker(State(Arc::clone(&state)), Json(request))
            .await
            .status(),
        StatusCode::BAD_REQUEST
    );
    assert!(
        !state
            .active_worker_generations
            .matches(fingerprint, &generation_id)
            .unwrap()
    );
    assert!(lock(&state.worker_sessions).is_empty());
    assert!(lock(&state.activations).is_empty());
    assert!(matches!(
        state.registry.resolve_target(&credential.digest()),
        Ok(ResolvedTarget::PassThrough)
    ));
    server.abort();
}

#[tokio::test]
async fn recovery_probe_failure_preserves_a_newer_generation_and_cleans_up_its_own_session() {
    for superseded in [false, true] {
        let (state, credential, request, server) = recovering_worker_fixture(None).await;
        let fingerprint = request.proof.transcript.initiator_fingerprint;
        let generation_id = request.generation_grant.generation_id.clone();
        let response = recover_worker(State(Arc::clone(&state)), Json(request)).await;
        assert_eq!(response.status(), StatusCode::OK);
        let registration: WorkerRegisterResponse =
            serde_json::from_slice(&response.into_body().collect().await.unwrap().to_bytes())
                .unwrap();
        let ready = SessionRequest::new(
            "recovered-worker".into(),
            registration.session_token,
            1,
            WorkerReadyPayload {
                worker_id: "recovered-worker".into(),
            },
        )
        .unwrap();
        let candidate = prepare_ready_worker(&state, &ready).unwrap();
        if superseded {
            state
                .active_worker_generations
                .publish(fingerprint, "replacement-generation", None)
                .unwrap();
        }
        assert_eq!(
            finish_ready_worker(
                Arc::clone(&state),
                candidate,
                Err(CliError::Launch("probe failed".into()))
            )
            .await
            .status(),
            StatusCode::BAD_GATEWAY
        );
        assert!(lock(&state.worker_sessions).is_empty());
        assert!(
            !state
                .active_worker_generations
                .matches(fingerprint, &generation_id)
                .unwrap()
        );
        assert_eq!(
            state
                .active_worker_generations
                .matches(fingerprint, "replacement-generation")
                .unwrap(),
            superseded
        );
        assert_eq!(lock(&state.activations).is_empty(), !superseded);
        assert_eq!(
            state.registry.snapshot(fingerprint).unwrap().state.as_str(),
            if superseded {
                "activating"
            } else {
                "pass_through"
            }
        );
        assert!(matches!(
            state.registry.resolve_target(&credential.digest()),
            Ok(ResolvedTarget::PassThrough)
        ));
        server.abort();
    }
}

#[tokio::test]
async fn unmanaged_provider_routes_preserve_wire_bodies_and_response_headers() {
    async fn echo(request: Request<Body>) -> Response<Body> {
        assert_eq!(request.uri().query(), Some("model=voice"));
        assert_eq!(
            request.headers()["authorization"],
            "Bearer caller-voice-key"
        );
        let upstream_path = request.uri().path().to_string();
        let content_type = request.headers()["content-type"].clone();
        let body = axum::body::to_bytes(request.into_body(), usize::MAX)
            .await
            .unwrap();
        Response::builder()
            .status(StatusCode::CREATED)
            .header("content-type", content_type)
            .header("location", "/v1/live/rtc_test")
            .header("x-upstream-path", upstream_path)
            .body(Body::from(body))
            .unwrap()
    }
    let provider = Router::new()
        .route("/v1/live", post(echo))
        .route("/v1/realtime/calls", post(echo))
        .route("/v1/responses/compact", post(echo));
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let provider_task = tokio::spawn(async move { axum::serve(listener, provider).await.unwrap() });
    let app = router(test_daemon_state(
        false,
        "",
        GatewayConfig {
            openai_base_url: format!("http://{address}/v1"),
            ..GatewayConfig::default()
        },
    ));
    for (path, upstream_path) in [
        ("/live", "/v1/live"),
        ("/v1/live", "/v1/live"),
        ("/realtime/calls", "/v1/realtime/calls"),
        ("/v1/realtime/calls", "/v1/realtime/calls"),
        ("/backend-api/codex/realtime/calls", "/v1/realtime/calls"),
        ("/responses/compact", "/v1/responses/compact"),
        ("/v1/responses/compact", "/v1/responses/compact"),
        (
            "/backend-api/codex/responses/compact",
            "/v1/responses/compact",
        ),
    ] {
        for (content_type, body) in [
            ("application/sdp", "v=0\r\no=voice offer\r\n"),
            (
                "multipart/form-data; boundary=voice",
                "--voice\r\nContent-Disposition: form-data; name=\"sdp\"\r\n\r\nv=0\r\n--voice--\r\n",
            ),
            (
                "application/json",
                "{ \"sdp\": \"v=0\\r\\n\", \"session\": {} }",
            ),
        ] {
            if path.ends_with("/compact") && content_type != "application/json" {
                continue;
            }
            let body = if path.ends_with("/compact") {
                "{ \"model\": \"gpt-test\", \"input\": [], \"encrypted_content\": \"opaque\" }"
            } else {
                body
            };
            let response = app
                .clone()
                .oneshot(
                    Request::post(format!("{path}?model=voice"))
                        .header("content-type", content_type)
                        .header("authorization", "Bearer caller-voice-key")
                        .body(Body::from(body))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.status(), StatusCode::CREATED);
            assert_eq!(response.headers()["content-type"], content_type);
            assert_eq!(response.headers()["x-upstream-path"], upstream_path);
            assert_eq!(response.headers()["location"], "/v1/live/rtc_test");
            assert_eq!(
                response.into_body().collect().await.unwrap().to_bytes(),
                body
            );
        }
    }
    provider_task.abort();
}

#[tokio::test]
async fn daemon_websocket_proxy_preserves_frames_and_worker_ownership() {
    use crate::gateway::websocket::tests::{exercise, provider, serve};
    let (upstream, provider_task, active) = provider().await;
    for mode in [0, 1, 2] {
        let through_worker = mode != 0;
        let config = GatewayConfig {
            openai_base_url: upstream.clone(),
            openai_auth_header: Some("Bearer relay-owned-secret".into()),
            ..GatewayConfig::default()
        };
        let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x73_u8; 32]);
        let state = test_daemon_state(false, &token, config.clone());
        let mut worker_task = None;
        let mut target = None;
        let mut worker_handle = None;
        if through_worker {
            let (worker, handle) = crate::daemon::worker::test_router(
                config,
                pooled_client().unwrap(),
                b"websocket-worker-token",
            );
            worker_handle = Some(handle);
            let tls = (mode == 2).then(|| {
                crate::daemon::common::worker_tls::WorkerTlsIdentity::generate("127.0.0.1").unwrap()
            });
            let (endpoint, task) = if let Some(tls) = tls.as_ref() {
                let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
                let endpoint = format!("https://{}", listener.local_addr().unwrap());
                (
                    endpoint,
                    tokio::spawn(crate::daemon::worker::test_serve_tls(
                        listener,
                        worker,
                        tls.server_config(),
                    )),
                )
            } else {
                serve(worker).await
            };
            worker_task = Some(task);
            let fingerprint = MachineIdentity::generate().unwrap().identity.fingerprint();
            let launch = fresh_launch(WorkerNetworkHint::new("127.0.0.1", None).unwrap()).unwrap();
            let activation_id = launch.activation_id.clone();
            state
                .registry
                .register_mcp(
                    McpRegistration {
                        fingerprint,
                        token_digest: RouteCredential::parse(token.clone()).unwrap().digest(),
                        session_id: McpSessionId::new("websocket-mcp").unwrap(),
                        lease_expires_at_unix_ms: u64::MAX,
                    },
                    launch,
                )
                .unwrap();
            let worker = Arc::new(
                WorkerTarget::with_client(
                    "websocket-worker",
                    endpoint,
                    SensitiveString::new("websocket-worker-token").unwrap(),
                    if let Some(tls) = tls.as_ref() {
                        crate::daemon::common::worker_tls::pooled_worker_tls_client(
                            tls.root_certificate(),
                        )
                        .unwrap()
                    } else {
                        pooled_client().unwrap()
                    },
                )
                .unwrap()
                .with_websocket_client(
                    crate::daemon::common::worker_tls::worker_websocket_client(
                        tls.as_ref().map(|tls| tls.root_certificate()),
                    )
                    .unwrap(),
                ),
            );
            state
                .registry
                .mark_worker_ready(fingerprint, &activation_id, worker.clone())
                .unwrap();
            target = Some(worker);
        }
        let (origin, task) = serve(router(state)).await;
        exercise(&origin, through_worker.then_some(token.as_str()), &active).await;
        if let Some(target) = target {
            tokio::time::timeout(Duration::from_secs(2), async {
                while target.in_flight() != 0 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
        }
        if let Some(handle) = worker_handle {
            tokio::time::timeout(Duration::from_secs(2), async {
                while handle.in_flight() != 0 {
                    tokio::task::yield_now().await;
                }
            })
            .await
            .unwrap();
        }
        task.abort();
        if let Some(task) = worker_task {
            task.abort();
        }
    }
    provider_task.abort();
}

#[tokio::test]
async fn unmatched_routes_log_each_boundary_without_reporting_upstream_404s() {
    const CHILD_ENV: &str = "NEMO_RELAY_TEST_UNMATCHED_LOG_CHILD";
    if std::env::var_os(CHILD_ENV).is_none() {
        let output = tokio::time::timeout(
            Duration::from_secs(20),
            tokio::process::Command::new(std::env::current_exe().unwrap())
                .args(["--exact", "daemon::broker::server::tests::unmatched_routes_log_each_boundary_without_reporting_upstream_404s", "--nocapture"])
                .env(CHILD_ENV, "1")
                .kill_on_drop(true)
                .output(),
        ).await.unwrap().unwrap();
        assert!(
            output.status.success(),
            "{}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    use nemo_relay_logging::{
        FileLogSinkConfig, LogFormat, LogLevel, LogSinkConfig, LoggingConfig, init_logging,
    };
    let directory = tempfile::tempdir().unwrap();
    let log_path = directory.path().join("unmatched.jsonl");
    let logging = init_logging(&LoggingConfig {
        level: LogLevel::Debug,
        stderr_enabled: false,
        sinks: vec![LogSinkConfig::File(FileLogSinkConfig {
            path: log_path.clone(),
            level: LogLevel::Debug,
            format: LogFormat::Jsonl,
            ..FileLogSinkConfig::default()
        })],
        ..LoggingConfig::default()
    })
    .unwrap();
    let (upstream, provider_task) = crate::gateway::websocket::tests::serve(
        Router::new().fallback(|| async { (StatusCode::NOT_FOUND, "upstream missing") }),
    )
    .await;
    let config = GatewayConfig {
        openai_base_url: upstream,
        ..GatewayConfig::default()
    };
    let daemon = router(test_daemon_state(false, "", config.clone()));
    let (worker, _) = crate::daemon::worker::test_router(
        config.clone(),
        pooled_client().unwrap(),
        b"log-worker-token",
    );
    for (app, boundary, method_path) in [
        (
            daemon.clone(),
            "daemon",
            vec![
                (
                    "GET",
                    "/reset/reset-token-secret?secret=query-secret",
                    StatusCode::NOT_FOUND,
                ),
                ("POST", "/healthz", StatusCode::METHOD_NOT_ALLOWED),
                ("GET", "/v1/live", StatusCode::METHOD_NOT_ALLOWED),
            ],
        ),
        (
            worker.clone(),
            "worker",
            vec![
                (
                    "GET",
                    "/reset/reset-token-secret?secret=query-secret",
                    StatusCode::NOT_FOUND,
                ),
                (
                    "POST",
                    crate::daemon::common::control::WORKER_PROBE_PATH,
                    StatusCode::METHOD_NOT_ALLOWED,
                ),
            ],
        ),
    ] {
        for (method, path, expected) in method_path {
            let mut request = Request::builder()
                .method(method)
                .uri(path)
                .header("authorization", "Bearer header-secret");
            if boundary == "worker" {
                request = request.header(
                    crate::daemon::common::control::WORKER_TOKEN_HEADER,
                    "log-worker-token",
                );
            }
            let response = app
                .clone()
                .oneshot(request.body(Body::empty()).unwrap())
                .await
                .unwrap();
            assert_eq!(response.status(), expected, "{boundary}: {path}");
        }
    }
    for (app, worker_token) in [(daemon, false), (worker, true)] {
        let mut request = Request::post("/v1/alpha/search")
            .header("authorization", "Bearer caller-key")
            .header("content-type", "application/json")
            .body(Body::from("{}"))
            .unwrap();
        if worker_token {
            request.headers_mut().insert(
                crate::daemon::common::control::WORKER_TOKEN_HEADER,
                "log-worker-token".parse().unwrap(),
            );
        }
        let response = app.oneshot(request).await.unwrap();
        assert_eq!(response.status(), StatusCode::NOT_FOUND);
        assert_eq!(
            response.into_body().collect().await.unwrap().to_bytes(),
            "upstream missing"
        );
    }
    logging.shutdown();
    let content = std::fs::read_to_string(log_path).unwrap();
    let records: Vec<serde_json::Value> = content
        .lines()
        .map(|line| serde_json::from_str::<serde_json::Value>(line).unwrap())
        .filter(|record| record["event"] == "route_unmatched")
        .collect();
    assert_eq!(records.len(), 5, "{content}");
    for (boundary, count) in [("daemon", 3), ("worker", 2)] {
        assert_eq!(
            records
                .iter()
                .filter(|record| record["fields"]["boundary"] == boundary)
                .count(),
            count
        );
    }
    for record in &records {
        assert_eq!(record["fields"]["path"], "/<redacted>");
        assert_eq!(
            record["level"].as_str().unwrap().to_ascii_lowercase(),
            "debug"
        );
    }
    for secret in ["query-secret", "header-secret", "reset-token-secret"] {
        assert!(!content.contains(secret), "{content}");
    }
    provider_task.abort();
}

#[tokio::test]
async fn unmanaged_routes_forward_only_client_credentials() {
    let _env = crate::test_support::EnvScope::set(&[(
        "OPENAI_API_KEY",
        Some(std::ffi::OsStr::new("relay-environment-secret")),
    )]);
    for configured in [None, Some("Bearer relay-owned-secret")] {
        async fn echo(request: Request<Body>) -> Response<Body> {
            Response::builder()
                .status(StatusCode::CREATED)
                .body(Body::from(
                    request
                        .headers()
                        .get("authorization")
                        .map_or("absent", |value| value.to_str().unwrap())
                        .to_owned(),
                ))
                .unwrap()
        }
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let config = GatewayConfig {
            openai_base_url: format!("http://{}/v1", listener.local_addr().unwrap()),
            chatgpt_codex_base_url: Some(format!("http://{}", listener.local_addr().unwrap())),
            openai_auth_header: configured.map(str::to_owned),
            ..GatewayConfig::default()
        };
        let provider = axum::Router::new().fallback(echo);
        let task = tokio::spawn(async move { axum::serve(listener, provider).await.unwrap() });
        let app = router(test_daemon_state(true, "", config));
        for path in [
            "/v1/responses/compact",
            "/v1/images/generations",
            "/v1/realtime/calls",
            "/v1/live/sessions",
            "/v1/images/edits",
            "/v1/alpha/search",
            "/v1/memories/trace_summarize",
        ] {
            for credential in [
                None,
                Some("Bearer caller-key"),
                Some("Bearer eyJhbGciOiJIUzI1NiJ9.deadbeef.signature"),
            ] {
                let mut request = Request::post(path)
                    .header("content-type", "application/json")
                    .header("x-nemo-relay-worker-token", "data-secret");
                if let Some(credential) = credential {
                    request = request.header("authorization", credential);
                }
                let request = request.body(Body::from("{}")).unwrap();
                let response = app.clone().oneshot(request).await.unwrap();
                assert_eq!(response.status(), StatusCode::CREATED, "{path}");
                let bytes = response.into_body().collect().await.unwrap().to_bytes();
                assert_eq!(
                    bytes.as_ref(),
                    credential.unwrap_or("absent").as_bytes(),
                    "{path}"
                );
            }
        }
        task.abort();
    }
}

#[tokio::test]
async fn daemon_plain_listener_preserves_peer_identity_and_drains_http2_connections() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let release_response = Arc::new(tokio::sync::Notify::new());
    let app = Router::new().route(
        "/upload",
        axum::routing::post({
            let release_response = Arc::clone(&release_response);
            move |request: Request<Body>| {
                let release_response = Arc::clone(&release_response);
                async move {
                    let peer = request
                        .extensions()
                        .get::<ConnectInfo<SocketAddr>>()
                        .unwrap()
                        .0;
                    let local = request
                        .extensions()
                        .get::<socket::LocalAddress>()
                        .unwrap()
                        .0;
                    assert!(peer.ip().is_loopback());
                    assert_eq!(local, address);
                    let body = request.into_body().collect().await.unwrap().to_bytes();
                    Response::new(Body::from_stream(async_stream::stream! {
                        yield Ok::<_, std::convert::Infallible>(body.slice(..16 * 1024));
                        release_response.notified().await;
                        yield Ok(body.slice(16 * 1024..));
                    }))
                }
            }
        }),
    );
    let (stop, stopped) = tokio::sync::oneshot::channel();
    let (drain_started, draining) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(serve_plain_inner(
        listener,
        app,
        async {
            let _ = stopped.await;
        },
        Duration::from_millis(DRAIN_LIFETIME_MS),
        Some(drain_started),
    ));
    let client = reqwest::Client::builder()
        .http2_prior_knowledge()
        .build()
        .unwrap();
    let response = client
        .post(format!("http://{address}/upload"))
        .body(vec![42u8; 1024 * 1024])
        .send()
        .await
        .unwrap();
    assert_eq!(response.version(), http::Version::HTTP_2);
    stop.send(()).unwrap();
    draining.await.expect("connection should begin draining");
    release_response.notify_one();
    assert_eq!(
        response.bytes().await.unwrap().as_ref(),
        vec![42u8; 1024 * 1024].as_slice()
    );
    server.await.unwrap().unwrap();
}

/// Serves a route whose response never completes, so a connection stays in the drain.
async fn plain_listener_with_held_request(
    drain_limit: Duration,
) -> (
    SocketAddr,
    tokio::sync::oneshot::Sender<()>,
    tokio::task::JoinHandle<Result<(), CliError>>,
    tokio::task::JoinHandle<()>,
) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let (entered_tx, entered_rx) = tokio::sync::oneshot::channel::<()>();
    let entered_tx = Arc::new(std::sync::Mutex::new(Some(entered_tx)));
    let app = Router::new().route(
        "/hold",
        axum::routing::get(move || {
            let entered_tx = Arc::clone(&entered_tx);
            async move {
                if let Some(entered) = entered_tx.lock().unwrap().take() {
                    let _ = entered.send(());
                }
                std::future::pending::<()>().await;
            }
        }),
    );
    let (stop, stopped) = tokio::sync::oneshot::channel();
    let server = tokio::spawn(serve_plain(
        listener,
        app,
        async {
            let _ = stopped.await;
        },
        drain_limit,
    ));
    let held = tokio::spawn(async move {
        let _ = reqwest::get(format!("http://{address}/hold")).await;
    });
    tokio::time::timeout(Duration::from_secs(3), entered_rx)
        .await
        .expect("held request should reach the handler")
        .unwrap();
    (address, stop, server, held)
}

#[tokio::test]
async fn serve_plain_refuses_new_connections_while_draining() {
    let (address, stop, server, held) =
        plain_listener_with_held_request(Duration::from_millis(DRAIN_LIFETIME_MS)).await;
    stop.send(()).unwrap();
    // A listener left open during the drain completes TCP handshakes it never accepts,
    // so clients hang until their own timeout instead of failing fast.
    // Few attempts: a flood would overflow the backlog, which refuses connections by itself.
    let mut refused = false;
    for _ in 0..10 {
        tokio::time::sleep(Duration::from_millis(50)).await;
        if tokio::net::TcpStream::connect(address).await.is_err() {
            refused = true;
            break;
        }
    }
    assert!(
        refused,
        "new connections should be refused once shutdown starts"
    );
    server.abort();
    held.abort();
}

#[tokio::test]
async fn serve_plain_drain_stops_at_limit() {
    let (_address, stop, server, held) =
        plain_listener_with_held_request(Duration::from_millis(200)).await;
    let started = std::time::Instant::now();
    stop.send(()).unwrap();
    tokio::time::timeout(Duration::from_secs(3), server)
        .await
        .expect("drain should stop at its limit while a response is still open")
        .unwrap()
        .unwrap();
    assert!(
        started.elapsed() >= Duration::from_millis(150),
        "drain should wait for the open response until the limit"
    );
    held.abort();
}

#[tokio::test]
async fn custom_upstream_models_follow_managed_auth_policy() {
    async fn echo(request: Request<Body>) -> axum::Json<serde_json::Value> {
        axum::Json(serde_json::json!({
            "path": request.uri().to_string(),
            "authorization": request.headers().get("authorization").map(|v| v.to_str().unwrap()),
            "account": request.headers().get("chatgpt-account-id").map(|v| v.to_str().unwrap()),
        }))
    }
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}/v1", listener.local_addr().unwrap());
    let provider = axum::Router::new().fallback(echo);
    let task = tokio::spawn(async move { axum::serve(listener, provider).await.unwrap() });
    for environment in [None, Some("environment-provider-key")] {
        let _env = crate::test_support::EnvScope::set(&[(
            "OPENAI_API_KEY",
            environment.map(std::ffi::OsStr::new),
        )]);
        for configured in [None, Some("Bearer configured-provider-key")] {
            let config = GatewayConfig {
                openai_base_url: base.clone(),
                openai_auth_header: configured.map(str::to_owned),
                ..GatewayConfig::default()
            };
            let mut foreground = crate::server::AppState::new(config.clone());
            foreground.require_provider_client_token = false;
            let foreground = axum::Router::new()
                .route("/models", axum::routing::get(crate::gateway::models))
                .route("/v1/models", axum::routing::get(crate::gateway::models))
                .with_state(foreground);
            for (app, allowed) in [
                (router(test_daemon_state(true, "", config.clone())), true),
                (foreground, true),
                (crate::server::router(config), false),
            ] {
                for path in ["/models", "/v1/models"] {
                    let response = app
                        .clone()
                        .oneshot(
                            Request::get(format!("{path}?client_version=0.163.0"))
                                .header("x-nemo-relay-worker-token", "data-secret")
                                .header("authorization", "Bearer at-fake-chatgpt-token")
                                .header("chatgpt-account-id", "test-account")
                                .body(Body::empty())
                                .unwrap(),
                        )
                        .await
                        .unwrap();
                    assert_eq!(response.status(), StatusCode::OK);
                    let body = response.into_body().collect().await.unwrap().to_bytes();
                    let observed: serde_json::Value = serde_json::from_slice(&body).unwrap();
                    assert_eq!(observed["path"], "/v1/models?client_version=0.163.0");
                    let replacement = configured
                        .or(environment.map(|_| "Bearer environment-provider-key"))
                        .filter(|_| allowed);
                    assert_eq!(
                        observed["authorization"],
                        serde_json::json!(replacement.unwrap_or("Bearer at-fake-chatgpt-token"))
                    );
                    assert_eq!(
                        observed["account"],
                        if replacement.is_some() {
                            serde_json::Value::Null
                        } else {
                            serde_json::json!("test-account")
                        }
                    );
                }
            }
        }
    }
    task.abort();
}

#[tokio::test]
async fn model_catalogs_use_the_selected_provider_credentials_and_destination() {
    async fn upstream(name: &'static str) -> (String, tokio::task::JoinHandle<()>) {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}", listener.local_addr().unwrap());
        let app = Router::new().fallback(move |request: Request<Body>| async move {
            axum::Json(serde_json::json!({
                "provider": name,
                "uri": request.uri().to_string(),
                "authorization": request.headers().get("authorization").map(|v| v.to_str().unwrap()),
                "key": request.headers().get("x-api-key").map(|v| v.to_str().unwrap()),
                "version": request.headers().get("anthropic-version").map(|v| v.to_str().unwrap()),
            }))
        });
        (
            base,
            tokio::spawn(async move { axum::serve(listener, app).await.unwrap() }),
        )
    }
    let (openai, openai_task) = upstream("openai").await;
    let (anthropic, anthropic_task) = upstream("anthropic").await;
    for source in [
        "configured",
        "environment",
        "caller",
        "missing",
        "other-provider-only",
    ] {
        let _env = EnvScope::set(&[
            (
                "OPENAI_API_KEY",
                (source == "environment").then(|| std::ffi::OsStr::new("environment-openai")),
            ),
            (
                "ANTHROPIC_API_KEY",
                (source == "environment").then(|| std::ffi::OsStr::new("environment-anthropic")),
            ),
        ]);
        let config = GatewayConfig {
            openai_base_url: format!("{openai}/v1"),
            anthropic_base_url: anthropic.clone(),
            openai_auth_header: matches!(source, "configured" | "other-provider-only")
                .then(|| "Bearer configured-openai".into()),
            anthropic_auth_header: (source == "configured")
                .then(|| "Bearer configured-anthropic".into()),
            ..GatewayConfig::default()
        };
        let mut foreground = crate::server::AppState::new(config.clone());
        foreground.require_provider_client_token = false;
        let foreground = Router::new()
            .route("/models", axum::routing::get(crate::gateway::models))
            .route("/v1/models", axum::routing::get(crate::gateway::models))
            .with_state(foreground);
        for (app, allowed) in [
            (foreground, true),
            (router(test_daemon_state(true, "", config.clone())), true),
            (crate::server::router(config), false),
        ] {
            for (provider, path) in ["openai", "anthropic"]
                .into_iter()
                .flat_map(|provider| ["/models", "/v1/models"].map(|path| (provider, path)))
            {
                let mut request = Request::get(format!("{path}?limit=1&after_id=cursor%2Ftest"))
                    .header("x-nemo-relay-worker-token", "data-secret");
                if provider == "anthropic" {
                    request = request.header("anthropic-version", "2023-06-01");
                }
                if source == "caller" {
                    request = if provider == "anthropic" {
                        request.header("x-api-key", "caller-anthropic")
                    } else {
                        request.header("authorization", "Bearer caller-openai")
                    };
                }
                let response = app
                    .clone()
                    .oneshot(request.body(Body::empty()).unwrap())
                    .await
                    .unwrap();
                assert_eq!(response.status(), StatusCode::OK);
                let body = response.into_body().collect().await.unwrap().to_bytes();
                let observed: serde_json::Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(observed["provider"], provider, "{source}: {path}");
                assert_eq!(observed["uri"], "/v1/models?limit=1&after_id=cursor%2Ftest");
                let auth = match (source, allowed, provider) {
                    ("configured", true, _) => Some(format!("Bearer configured-{provider}")),
                    ("other-provider-only", true, "openai") => {
                        Some("Bearer configured-openai".into())
                    }
                    ("environment", true, "openai") => Some("Bearer environment-openai".into()),
                    ("caller", _, "openai") => Some("Bearer caller-openai".into()),
                    _ => None,
                };
                let key = match (source, allowed, provider) {
                    ("environment", true, "anthropic") => Some("environment-anthropic"),
                    ("caller", _, "anthropic") => Some("caller-anthropic"),
                    _ => None,
                };
                assert_eq!(
                    observed["authorization"],
                    serde_json::json!(auth),
                    "{source}: {provider}"
                );
                assert_eq!(
                    observed["key"],
                    serde_json::json!(key),
                    "{source}: {provider}"
                );
                assert_eq!(
                    observed["version"],
                    serde_json::json!((provider == "anthropic").then_some("2023-06-01"))
                );
            }
        }
    }
    openai_task.abort();
    anthropic_task.abort();
}

#[tokio::test]
async fn http_model_hosts_daemon_pass_through_is_credential_free_and_does_not_follow_redirects() {
    let _environment = EnvScope::set(&[
        (
            "OPENAI_API_KEY",
            Some(std::ffi::OsStr::new("environment-secret")),
        ),
        (
            "ANTHROPIC_API_KEY",
            Some(std::ffi::OsStr::new("environment-secret")),
        ),
    ]);
    let received = Arc::new(std::sync::Mutex::new(Vec::new()));
    let captured = Arc::clone(&received);
    let app = Router::new().fallback(move |request: Request<Body>| {
        let captured = Arc::clone(&captured);
        async move {
            let (parts, body) = request.into_parts();
            let body = body.collect().await.unwrap().to_bytes();
            let redirect = parts.uri.path().contains("redirect");
            captured.lock().unwrap().push((parts.headers, body));
            Response::builder()
                .status(if redirect {
                    StatusCode::TEMPORARY_REDIRECT
                } else {
                    StatusCode::OK
                })
                .header("location", "http://127.0.0.1:1/must-not-follow")
                .body(Body::from("provider response"))
                .unwrap()
        }
    });
    let (listener, address) = crate::test_support::http_model_listener().await;
    let server = tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    let config = GatewayConfig {
        openai_base_url: format!("http://{address}/v1"),
        anthropic_base_url: format!("http://{address}/v1"),
        insecure_http_model_hosts: crate::configuration::HttpModelHosts::parse(vec![
            address.host().to_string(),
        ])
        .unwrap(),
        response_timeout_secs: 10,
        ..Default::default()
    };
    let state = test_daemon_state(true, "", config.clone());
    for (path, route, status) in [
        ("/v1/responses", ProviderRoute::OpenAi, StatusCode::OK),
        ("/v1/messages", ProviderRoute::Anthropic, StatusCode::OK),
        (
            "/v1/redirect",
            ProviderRoute::OpenAi,
            StatusCode::TEMPORARY_REDIRECT,
        ),
    ] {
        let response = forward_to_provider(
            &state,
            Request::post(path)
                .header("authorization", "Bearer caller-secret")
                .header("x-api-key", "caller-secret")
                .header("cookie", "session=secret")
                .header("x-custom-token", "secret")
                .header("content-type", "application/json")
                .body(Body::from("opaque-body"))
                .unwrap(),
            route,
            ProviderAccess::BoundRoute,
        )
        .await;
        assert_eq!(response.status(), status);
        assert_eq!(
            response.into_body().collect().await.unwrap().to_bytes(),
            "provider response"
        );
    }
    {
        let captured = received.lock().unwrap();
        assert_eq!(captured.len(), 3);
        for (headers, body) in captured.iter() {
            assert_eq!(headers["content-type"], "application/json");
            assert_eq!(body.as_ref(), b"opaque-body");
            for name in headers.keys() {
                assert!(
                    matches!(
                        name.as_str(),
                        "host" | "te" | "content-length" | "transfer-encoding" | "content-type"
                    ),
                    "unexpected forwarded header: {name}"
                );
            }
        }
    }
    let mut blocked = config;
    blocked.insecure_http_model_hosts = Default::default();
    let state = test_daemon_state(true, "", blocked);
    let response = forward_to_provider(
        &state,
        Request::post("/v1/responses").body(Body::empty()).unwrap(),
        ProviderRoute::OpenAi,
        ProviderAccess::BoundRoute,
    )
    .await;
    assert_eq!(response.status(), StatusCode::BAD_GATEWAY);
    assert_eq!(received.lock().unwrap().len(), 3);
    server.abort();
}

#[tokio::test]
async fn plain_http_diagnostics_routes_share_the_authenticated_transport_error() {
    let mut state = test_daemon_state(false, "route-token", GatewayConfig::default());
    Arc::get_mut(&mut state).unwrap().diagnostics_http = Some(
        crate::diagnostics_http::DiagnosticsHttp::new(
            nemo_relay_diagnostics::Diagnostics::default().reader(),
            crate::configuration::BootstrapChallengeKey::from_bytes(b"transport-error"),
            vec![],
        )
        .unwrap(),
    );
    let app = router_with_diagnostics(state, false);
    for path in [
        "/_nemo_relay/v1/diagnostics",
        "/_nemo_relay/v1/diagnostics/components",
        "/_nemo_relay/v1/diagnostics/events",
        "/_nemo_relay/v1/diagnostics/memory",
        "/_nemo_relay/v1/diagnostics/capabilities",
        "/_nemo_relay/v1/workers/00000000-0000-4000-8000-000000000000/diagnostics",
    ] {
        let response = app
            .clone()
            .oneshot(Request::get(path).body(Body::empty()).unwrap())
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::UPGRADE_REQUIRED, "{path}");
        assert_eq!(response.headers()[CACHE_CONTROL], "no-store");
        let body = response.into_body().collect().await.unwrap().to_bytes();
        assert_eq!(
            serde_json::from_slice::<serde_json::Value>(&body).unwrap(),
            json!({"error":{"reason":"authenticated_transport_required"}}),
            "{path}"
        );
    }
}

#[tokio::test]
async fn broker_diagnostics_share_local_facts_require_operator_auth_and_do_not_mutate_state() {
    use nemo_relay_diagnostics::*;
    let context = Diagnostics::from_settings(
        Diagnostics::default().source().clone(),
        DiagnosticsSettings {
            enabled: true,
            ..Default::default()
        },
    )
    .unwrap();
    let owner =
        crate::daemon::diagnostics::DaemonDiagnostics::new(&context, "daemon_broker").unwrap();
    owner.record(
        DaemonFailureCode::Forward,
        FailureClass::Timeout,
        "restricted operator detail",
    );
    let before = context
        .snapshot(&Default::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    let key = crate::configuration::BootstrapChallengeKey::from_bytes(b"broker-operator");
    let token = key.diagnostics_token();
    let mut state = test_daemon_state(false, "route-token", GatewayConfig::default());
    Arc::get_mut(&mut state).unwrap().diagnostics_http =
        Some(crate::diagnostics_http::DiagnosticsHttp::new(context.reader(), key, vec![]).unwrap());
    let path = crate::diagnostics_http::PREFIX;
    let response = router_with_diagnostics(state.clone(), false)
        .oneshot(
            Request::get(path)
                .header(crate::diagnostics_http::AUTH_HEADER, &token)
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UPGRADE_REQUIRED);
    let router = router_with_diagnostics(state.clone(), true);
    let response = router
        .clone()
        .oneshot(Request::get(path).body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    for _ in 0..3 {
        let response = router
            .clone()
            .oneshot(
                Request::get(path)
                    .header(crate::diagnostics_http::AUTH_HEADER, &token)
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
        assert_eq!(response.headers()[CACHE_CONTROL], "no-store");
        let bytes = response.into_body().collect().await.unwrap().to_bytes();
        let page: DiagnosticSnapshot = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(page.source, before.source);
        assert_eq!(page.sequence, before.sequence);
        assert_eq!(
            page.components[1].lifetime.totals,
            before.components[1].lifetime.totals
        );
    }
    assert!(state.registry.worker_status_snapshots().is_empty());
    let response = router
        .oneshot(Request::get("/healthz").body(Body::empty()).unwrap())
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
}

#[tokio::test]
async fn diagnostic_activation_deadline_revokes_expired_route_and_is_idempotent() {
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x57_u8; 32]);
    let credential = RouteCredential::parse(token.clone()).unwrap();
    let state = test_daemon_state(false, &token, GatewayConfig::default());
    let fingerprint = MachineIdentity::generate().unwrap().identity.fingerprint();
    let directive = state
        .registry
        .register_mcp(
            McpRegistration {
                fingerprint,
                token_digest: credential.digest(),
                session_id: McpSessionId::new("deadline-owner").unwrap(),
                lease_expires_at_unix_ms: u64::MAX,
            },
            WorkerLaunch {
                activation_id: "expired-diagnostic-worker".into(),
                activation_token: SensitiveString::new("activation-secret").unwrap(),
                deadline_unix_ms: 100,
                bind_ip: Ipv4Addr::LOCALHOST,
                port: 0,
                advertise_address: None,
            },
        )
        .unwrap();
    remember_activation(&state, fingerprint, &directive);
    expire_activation_routes(&state, 99);
    assert_eq!(lock(&state.activations).len(), 1);
    expire_activation_routes(&state, 101);
    assert!(lock(&state.activations).is_empty());
    assert!(matches!(
        state.registry.resolve_target(&credential.digest()),
        Ok(ResolvedTarget::PassThrough)
    ));
    expire_activation_routes(&state, 102);
    assert!(lock(&state.activations).is_empty());
}

#[tokio::test]
async fn worker_stream_application_errors_preserve_the_route_and_next_request() {
    use nemo_relay_runtime::api::registry::{
        deregister_llm_execution_intercept, deregister_llm_stream_execution_intercept,
        register_llm_execution_intercept, register_llm_stream_execution_intercept,
    };
    use nemo_relay_runtime::api::runtime::LlmJsonStream;
    use nemo_relay_types::error::{FlowError, UpstreamFailure, UpstreamFailureClass};
    use serde_json::json;

    let _guard = PLUGIN_CONFIG_TEST_LOCK.lock().await;
    const INTERCEPT: &str = "broker-stream-application-error";
    struct Registration;
    impl Drop for Registration {
        fn drop(&mut self) {
            let _ = deregister_llm_execution_intercept(INTERCEPT);
            let _ = deregister_llm_stream_execution_intercept(INTERCEPT);
        }
    }
    let _registration = Registration;
    fn denied() -> FlowError {
        FlowError::Upstream(UpstreamFailure {
            status: Some(403),
            body: "denied by worker middleware".into(),
            headers: Default::default(),
            class: UpstreamFailureClass::Other,
        })
    }
    register_llm_execution_intercept(
        INTERCEPT,
        1,
        Arc::new(|_, _, _, _| Box::pin(async { Err(denied()) })),
    )
    .unwrap();
    register_llm_stream_execution_intercept(INTERCEPT, 1,
        Arc::new(|_, request, _, _| Box::pin(async move {
            let after_first = request.content["error_after_first"].as_bool().unwrap_or(false);
            Ok(LlmJsonStream::new(async_stream::stream! {
                if after_first {
                    yield Ok(json!({"id":"broker-stream-denial","object":"chat.completion.chunk","model":"test","choices":[{"index":0,"delta":{"content":"first"},"finish_reason":null}]}));
                }
                yield Err(denied());
            }))
        })),
    ).unwrap();

    for require_worker in [false, true] {
        let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x79_u8; 32]);
        let credential = RouteCredential::parse(token.clone()).unwrap();
        let mut state = test_daemon_state(false, &token, GatewayConfig::default());
        Arc::get_mut(&mut state).unwrap().registry =
            Registry::new(false).with_require_worker(require_worker);
        let fingerprint = MachineIdentity::generate().unwrap().identity.fingerprint();
        let launch = fresh_launch(WorkerNetworkHint::new("127.0.0.1", None).unwrap()).unwrap();
        let activation_id = launch.activation_id.clone();
        state
            .registry
            .register_mcp(
                McpRegistration {
                    fingerprint,
                    token_digest: credential.digest(),
                    session_id: McpSessionId::new("stream-error-mcp").unwrap(),
                    lease_expires_at_unix_ms: u64::MAX,
                },
                launch,
            )
            .unwrap();
        let gateway = crate::server::AppState::new(GatewayConfig {
            openai_base_url: "http://127.0.0.1:1".into(),
            ..GatewayConfig::default()
        });
        let gateway_for_worker = gateway.clone();
        let worker = Router::new().fallback(move |request: Request<Body>| {
            let gateway = gateway_for_worker.clone();
            async move {
                match crate::gateway::daemon_execute(
                    gateway,
                    request,
                    crate::operational::OperationalContext::new(),
                )
                .await
                {
                    Ok(response) => response,
                    Err(error) => error.into_response(),
                }
            }
        });
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = format!("http://{}", listener.local_addr().unwrap());
        let worker_task = tokio::spawn(async move { axum::serve(listener, worker).await.unwrap() });
        state
            .registry
            .mark_worker_ready(
                fingerprint,
                &activation_id,
                Arc::new(
                    WorkerTarget::new(
                        "stream-error-worker",
                        endpoint,
                        SensitiveString::new("worker-token").unwrap(),
                    )
                    .unwrap(),
                ),
            )
            .unwrap();
        let app = router(state.clone());
        let request = |streaming, after_first| {
            Request::post("/v1/chat/completions")
                .header(CLIENT_TOKEN_HEADER, &token).header("content-type", "application/json")
                .body(Body::from(json!({"model":"test","messages":[],"stream":streaming,"error_after_first":after_first}).to_string())).unwrap()
        };
        for after_first in [false, true] {
            let response = app
                .clone()
                .oneshot(request(true, after_first))
                .await
                .unwrap();
            assert_eq!(
                response.status(),
                if after_first {
                    StatusCode::OK
                } else {
                    StatusCode::FORBIDDEN
                }
            );
            let bytes = response
                .into_body()
                .collect()
                .await
                .expect("request failure must not break worker framing")
                .to_bytes();
            let body = String::from_utf8_lossy(&bytes);
            if after_first {
                assert!(body.contains("broker-stream-denial"));
                let error: serde_json::Value = serde_json::from_str(
                    body.lines()
                        .filter_map(|line| line.strip_prefix("data: "))
                        .next_back()
                        .unwrap(),
                )
                .unwrap();
                assert_eq!(error["error"]["code"], "stream_error");
                assert!(!body.contains("[DONE]"));
            } else {
                assert!(body.contains("denied by worker middleware"));
            }
            let assigned = state.registry.resolve_target(&credential.digest()).unwrap();
            let ResolvedTarget::Worker(assigned) = assigned else {
                panic!("application failure changed the worker route")
            };
            assert_eq!(
                assigned.target().shared_worker_id().as_ref(),
                "stream-error-worker"
            );
            drop(assigned);
            let next_response = app.clone().oneshot(request(false, false)).await.unwrap();
            assert_eq!(next_response.status(), StatusCode::FORBIDDEN);
            let next_bytes = next_response
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes();
            assert!(String::from_utf8_lossy(&next_bytes).contains("denied by worker middleware"));
        }
        worker_task.abort();
        gateway
            .sessions
            .close_all("stream_error_route_test")
            .await
            .unwrap();
    }
}

#[test]
fn daemon_classifies_gemini_paths_with_the_gateway_parser() {
    use crate::daemon::common::routes::{ProviderRoute as DaemonRoute, PublicRoute};
    for path in [
        "/v1beta/models/gemini-2.5-flash:generateContent",
        "/v1beta/models/gemini-2.5-flash:streamGenerateContent",
    ] {
        assert_eq!(
            PublicRoute::from_path(path),
            Some(PublicRoute::Provider(DaemonRoute::Gemini)),
            "{path}"
        );
    }
    for path in [
        "/v1beta/models/..:generateContent",
        "/v1beta/models/tuned/model:generateContent",
        "/v1/models/gemini-2.5-flash:generateContent",
        "/v1beta/models/gemini-2.5-flash:countTokens",
    ] {
        assert_eq!(PublicRoute::from_path(path), None, "{path}");
    }
    let config = GatewayConfig {
        gemini_base_url: "https://gemini.example/".into(),
        ..GatewayConfig::default()
    };
    assert_eq!(
        DaemonRoute::Gemini.upstream_url(
            &config,
            "/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
        ),
        "https://gemini.example/v1beta/models/gemini-2.5-flash:streamGenerateContent?alt=sse"
    );
    assert_eq!(DaemonRoute::Gemini.as_str(), "gemini");
}

#[tokio::test]
async fn gemini_credentials_keep_only_the_caller_key() {
    use crate::daemon::common::routes::{ProviderRoute as DaemonRoute, apply_provider_credentials};
    let config = GatewayConfig {
        openai_auth_header: Some("Bearer configured".into()),
        ..GatewayConfig::default()
    };
    let mut headers = HeaderMap::new();
    headers.insert("x-goog-api-key", HeaderValue::from_static("caller-key"));
    headers.insert(AUTHORIZATION, HeaderValue::from_static("Bearer unrelated"));
    headers.insert("x-api-key", HeaderValue::from_static("unrelated"));
    apply_provider_credentials(
        &mut headers,
        "https://gemini.example",
        DaemonRoute::Gemini,
        true,
        &config,
    )
    .await
    .unwrap();
    assert_eq!(headers.get("x-goog-api-key").unwrap(), "caller-key");
    assert!(!headers.contains_key(AUTHORIZATION));
    assert!(!headers.contains_key("x-api-key"));

    let mut headers = HeaderMap::new();
    apply_provider_credentials(
        &mut headers,
        "https://gemini.example",
        DaemonRoute::Gemini,
        true,
        &config,
    )
    .await
    .unwrap();
    assert!(headers.is_empty());

    let remote = GatewayConfig {
        insecure_http_model_hosts: crate::configuration::HttpModelHosts::parse(vec![
            "model.test".into(),
        ])
        .unwrap(),
        gemini_base_url: "http://model.test:9000".into(),
        ..config.clone()
    };
    let mut headers = HeaderMap::new();
    headers.insert("x-goog-api-key", HeaderValue::from_static("caller-key"));
    apply_provider_credentials(
        &mut headers,
        "http://model.test:9000",
        DaemonRoute::Gemini,
        true,
        &remote,
    )
    .await
    .unwrap();
    assert!(!headers.contains_key("x-goog-api-key"));

    let mut headers = HeaderMap::new();
    apply_provider_credentials(
        &mut headers,
        "https://provider.example",
        DaemonRoute::OpenAi,
        true,
        &config,
    )
    .await
    .unwrap();
    assert_eq!(headers.get(AUTHORIZATION).unwrap(), "Bearer configured");
}

async fn gemini_capturing_provider()
-> (String, CapturedProviderRequest, tokio::task::JoinHandle<()>) {
    let captured: CapturedProviderRequest = Arc::new(std::sync::Mutex::new(None));
    let provider = Router::new()
        .route(
            "/v1beta/models/{model_action}",
            post(
                |State(captured): State<CapturedProviderRequest>,
                 request: Request<Body>| async move {
                    let (parts, body) = request.into_parts();
                    let body = axum::body::to_bytes(body, usize::MAX)
                        .await
                        .expect("provider request body");
                    *captured.lock().expect("capture provider request") =
                        Some((parts.headers, body));
                    Response::builder()
                        .header(axum::http::header::CONTENT_TYPE, "application/json")
                        .header("x-nemo-relay-worker-route-failure", "pass-through")
                        .body(Body::from(r#"{"candidates":[]}"#))
                        .expect("provider response")
                },
            ),
        )
        .with_state(Arc::clone(&captured));
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind provider");
    let origin = format!(
        "http://{}",
        listener.local_addr().expect("provider address")
    );
    let task = tokio::spawn(async move {
        axum::serve(listener, provider)
            .await
            .expect("serve provider");
    });
    (origin, captured, task)
}

#[tokio::test]
async fn pass_through_forwards_gemini_with_only_the_caller_key() {
    let (provider_origin, captured, provider_task) = gemini_capturing_provider().await;
    let state = test_daemon_state(
        true,
        "unused",
        GatewayConfig {
            gemini_base_url: provider_origin,
            openai_auth_header: Some("Bearer daemon-held-secret".into()),
            ..GatewayConfig::default()
        },
    );
    let app = router(Arc::clone(&state));
    let path = "/v1beta/models/gemini-2.5-flash:generateContent";

    let response = app
        .clone()
        .oneshot(
            Request::post(path)
                .header("x-goog-api-key", "caller-key")
                .header(AUTHORIZATION, "Bearer unrelated")
                .header("x-api-key", "unrelated")
                .header(axum::http::header::COOKIE, "session=caller")
                .header(axum::http::header::CONTENT_TYPE, "application/json")
                .body(Body::from(r#"{"contents":[]}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert!(
        !response
            .headers()
            .contains_key("x-nemo-relay-worker-route-failure")
    );
    let (headers, body) = take_provider_request(&captured);
    assert_eq!(headers["x-goog-api-key"], "caller-key");
    assert!(!headers.contains_key(AUTHORIZATION));
    assert!(!headers.contains_key("x-api-key"));
    assert!(!headers.contains_key(axum::http::header::COOKIE));
    assert_eq!(body, bytes::Bytes::from_static(br#"{"contents":[]}"#));

    let response = app
        .clone()
        .oneshot(
            Request::get(path)
                .header("x-goog-api-key", "caller-key")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::METHOD_NOT_ALLOWED);

    let response = app
        .clone()
        .oneshot(
            Request::post(path)
                .header("x-goog-api-key", "caller-key")
                .header(
                    crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER,
                    "https://named.example.com",
                )
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(!response.headers().contains_key(RETRY_AFTER));
    assert!(
        captured.lock().unwrap().is_none(),
        "provider must receive nothing"
    );
    provider_task.abort();
}

#[tokio::test]
async fn bound_gemini_routes_get_no_relay_credentials_and_cannot_name_an_upstream() {
    let (provider_origin, captured, provider_task) = gemini_capturing_provider().await;
    let named_origin = provider_origin.clone();
    let _environment = EnvScope::set(&[(
        "OPENAI_API_KEY",
        Some(std::ffi::OsStr::new("daemon-env-secret")),
    )]);
    let state = test_daemon_state(
        true,
        "",
        GatewayConfig {
            gemini_base_url: provider_origin,
            openai_auth_header: Some("Bearer configured-provider".into()),
            ..GatewayConfig::default()
        },
    );
    let token = base64::engine::general_purpose::URL_SAFE_NO_PAD.encode([0x33_u8; 32]);
    let credential = RouteCredential::parse(token.clone()).unwrap();
    let fingerprint = MachineIdentity::generate().unwrap().identity.fingerprint();
    state
        .registry
        .register_mcp(
            McpRegistration {
                fingerprint,
                token_digest: credential.digest(),
                session_id: McpSessionId::new("bound-gemini-route").unwrap(),
                lease_expires_at_unix_ms: u64::MAX,
            },
            fresh_launch(WorkerNetworkHint::new("127.0.0.1", None).unwrap()).unwrap(),
        )
        .unwrap();
    let app = router(Arc::clone(&state));
    let path = "/v1beta/models/gemini-2.5-flash:generateContent";

    let response = app
        .clone()
        .oneshot(
            Request::post(path)
                .header(CLIENT_TOKEN_HEADER, &token)
                .header("x-goog-api-key", "caller-key")
                .header(AUTHORIZATION, "Bearer unrelated")
                .header(axum::http::header::COOKIE, "session=caller")
                .body(Body::from(r#"{"contents":[]}"#))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let (headers, _) = take_provider_request(&captured);
    assert_eq!(headers["x-goog-api-key"], "caller-key");
    assert!(!headers.contains_key(AUTHORIZATION));
    assert!(!headers.contains_key(CLIENT_TOKEN_HEADER));
    assert!(!headers.contains_key(axum::http::header::COOKIE));

    let response = app
        .oneshot(
            Request::post(path)
                .header(CLIENT_TOKEN_HEADER, &token)
                .header("x-goog-api-key", "caller-key")
                .header(AUTHORIZATION, "Bearer named-upstream-key")
                .header(
                    crate::agents::pi::alignment::UPSTREAM_BASE_URL_HEADER,
                    &named_origin,
                )
                .body(Body::from("{}"))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::BAD_REQUEST);
    assert!(
        captured.lock().unwrap().is_none(),
        "provider must receive nothing"
    );
    provider_task.abort();
}

#[tokio::test]
async fn pass_through_filters_gemini_request_trailers() {
    use http_body_util::BodyExt;
    type Captured = Arc<std::sync::Mutex<Option<(bytes::Bytes, Option<HeaderMap>)>>>;
    let captured: Captured = Arc::new(std::sync::Mutex::new(None));
    let provider = Router::new().route(
        "/v1beta/models/{model_action}",
        post({
            let captured = Arc::clone(&captured);
            move |request: Request<Body>| {
                let captured = Arc::clone(&captured);
                async move {
                    let collected = request.into_body().collect().await.expect("provider body");
                    let trailers = collected.trailers().cloned();
                    *captured.lock().unwrap() = Some((collected.to_bytes(), trailers));
                    "{}"
                }
            }
        }),
    );
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind provider");
    let origin = format!(
        "http://{}",
        listener.local_addr().expect("provider address")
    );
    let provider_task = tokio::spawn(async move {
        axum::serve(listener, provider)
            .await
            .expect("serve provider");
    });
    let state = test_daemon_state(
        true,
        "unused",
        GatewayConfig {
            gemini_base_url: origin,
            ..GatewayConfig::default()
        },
    );
    let mut trailers = HeaderMap::new();
    trailers.insert("x-goog-api-key", HeaderValue::from_static("caller-key"));
    trailers.insert(AUTHORIZATION, HeaderValue::from_static("Bearer unrelated"));
    trailers.insert(
        axum::http::header::COOKIE,
        HeaderValue::from_static("session=caller"),
    );
    trailers.insert("x-checksum", HeaderValue::from_static("abc"));
    let frames = vec![
        Ok::<_, std::convert::Infallible>(hyper::body::Frame::data(bytes::Bytes::from_static(
            br#"{"contents":[]}"#,
        ))),
        Ok(hyper::body::Frame::trailers(trailers)),
    ];
    let body = Body::new(http_body_util::StreamBody::new(futures_util::stream::iter(
        frames,
    )));
    let response = router(Arc::clone(&state))
        .oneshot(
            Request::post("/v1beta/models/gemini-2.5-flash:generateContent")
                .header("x-goog-api-key", "caller-key")
                .header("te", "trailers")
                .header(
                    "trailer",
                    "x-goog-api-key, authorization, cookie, x-checksum",
                )
                .body(body)
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    let (body, trailers) = captured
        .lock()
        .unwrap()
        .take()
        .expect("provider received request");
    assert_eq!(body, bytes::Bytes::from_static(br#"{"contents":[]}"#));
    let trailers = trailers.expect("provider received trailers");
    assert_eq!(trailers["x-goog-api-key"], "caller-key");
    assert_eq!(trailers["x-checksum"], "abc");
    assert!(!trailers.contains_key(AUTHORIZATION));
    assert!(!trailers.contains_key(axum::http::header::COOKIE));
    provider_task.abort();
}
