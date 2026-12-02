// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Json, Response};
use axum::routing::{get, post};
use percent_encoding::percent_decode_str;
use serde_json::json;

use std::path::Path;
use std::time::Duration;

use super::client::{DEVICE_CODE_GRANT, DeviceStart, OidcClient, secure_origin};
use super::session::{Session, ensure_sessions_dir, read_session, session_path, write_session};
use super::*;

const CLIENT_ID: &str = "relay-test-client";

/// A scripted OpenID Connect issuer on loopback.
#[derive(Default)]
struct Issuer {
    base: String,
    advertised_issuer: Option<String>,
    token_endpoint: Option<String>,
    authorization_endpoint: Option<String>,
    omit_authorization_endpoint: bool,
    /// Replies to device-code polls, in order; the last one repeats.
    device_replies: VecDeque<&'static str>,
    refresh_status: Option<StatusCode>,
    refresh_error: Option<&'static str>,
    omit_expires_in: bool,
    expires_in: Option<u64>,
    /// A refresh moves this clock forward by the given seconds, like a slow issuer.
    refresh_takes: Option<(Arc<AtomicU64>, u64)>,
    grants: Vec<HashMap<String, String>>,
    /// The `code_challenge` of the last authorization address the browser opened.
    challenge: Option<String>,
    /// Publishes `revocation_endpoint` and answers it with this status.
    revocation_status: Option<StatusCode>,
    revocation_endpoint: Option<String>,
    /// Refuses to revoke access tokens with this error, like Clerk with its JWT access tokens.
    access_revocation_error: Option<&'static str>,
    /// Refuses to revoke refresh tokens with this error.
    refresh_revocation_error: Option<&'static str>,
    /// Never answers a revocation request, and pauses the clock when the first one arrives.
    revocation_hangs: bool,
    clock_paused: bool,
    revocations: Vec<HashMap<String, String>>,
}

type Shared = Arc<Mutex<Issuer>>;

fn parse_form(body: &str) -> HashMap<String, String> {
    body.split('&')
        .filter_map(|pair| pair.split_once('='))
        .map(|(key, value)| {
            let decode = |text: &str| {
                percent_decode_str(&text.replace('+', " "))
                    .decode_utf8_lossy()
                    .into_owned()
            };
            (decode(key), decode(value))
        })
        .collect()
}

async fn discovery(State(issuer): State<Shared>) -> Json<serde_json::Value> {
    let state = issuer.lock().unwrap();
    let base = state.base.clone();
    let mut document = json!({
        "issuer": state.advertised_issuer.clone().unwrap_or_else(|| base.clone()),
        "token_endpoint": state.token_endpoint.clone().unwrap_or_else(|| format!("{base}/token")),
        "authorization_endpoint": state.authorization_endpoint.clone().unwrap_or_else(|| format!("{base}/authorize")),
        "device_authorization_endpoint": format!("{base}/device"),
    });
    if state.revocation_status.is_some() {
        document["revocation_endpoint"] = json!(
            state
                .revocation_endpoint
                .clone()
                .unwrap_or_else(|| format!("{base}/revoke"))
        );
    }
    if state.omit_authorization_endpoint {
        document
            .as_object_mut()
            .unwrap()
            .remove("authorization_endpoint");
    }
    Json(document)
}

async fn device(body: String) -> Response {
    let form = parse_form(&body);
    if form["client_id"] == "temporarily-unavailable-device-grant" {
        return (StatusCode::SERVICE_UNAVAILABLE, "upstream down").into_response();
    }
    if form["client_id"] == "unreadable-device-response" {
        return (StatusCode::OK, "not a JSON device response").into_response();
    }
    if form["client_id"] == "no-device-grant" {
        return (
            StatusCode::BAD_REQUEST,
            Json(json!({
                "error": "unauthorized_client",
                "error_description": "The device grant is not enabled for this client",
            })),
        )
            .into_response();
    }
    Json(json!({
        "device_code": "device-1",
        "user_code": "WDJB-MJHT",
        "verification_uri": "https://issuer.example/device",
        "expires_in": 60,
        "interval": 1,
    }))
    .into_response()
}

fn issued(access: &str, refresh: &str, expires_in: u64) -> Response {
    Json(json!({
        "access_token": access,
        "refresh_token": refresh,
        "token_type": "Bearer",
        "expires_in": expires_in,
    }))
    .into_response()
}

fn refused(error: &str) -> Response {
    (StatusCode::BAD_REQUEST, Json(json!({ "error": error }))).into_response()
}

async fn token(State(issuer): State<Shared>, body: String) -> Response {
    let form = parse_form(&body);
    let mut state = issuer.lock().unwrap();
    state.grants.push(form.clone());
    match form["grant_type"].as_str() {
        DEVICE_CODE_GRANT => {
            let reply = if state.device_replies.len() > 1 {
                state.device_replies.pop_front()
            } else {
                state.device_replies.front().copied()
            };
            match reply.unwrap_or("issued") {
                "issued" => issued("access-1", "refresh-1", state.expires_in.unwrap_or(3600)),
                "unavailable" => {
                    (StatusCode::BAD_GATEWAY, "<html>bad gateway</html>").into_response()
                }
                error => refused(error),
            }
        }
        "authorization_code" => {
            let challenge = super::browser::code_challenge(&form["code_verifier"]);
            if form["code"] == "code-1" && state.challenge.as_deref() == Some(challenge.as_str()) {
                issued("access-1", "refresh-1", state.expires_in.unwrap_or(3600))
            } else {
                refused("invalid_grant")
            }
        }
        "refresh_token" => {
            if let Some((clock, seconds)) = &state.refresh_takes {
                clock.fetch_add(*seconds, Ordering::SeqCst);
            }
            refresh_reply(&state, &form)
        }
        _ => refused("unsupported_grant_type"),
    }
}

async fn revoke(State(issuer): State<Shared>, body: String) -> Response {
    let reply = {
        let mut state = issuer.lock().unwrap();
        let form = parse_form(&body);
        let refused = match form["token_type_hint"].as_str() {
            "access_token" => state.access_revocation_error,
            "refresh_token" => state.refresh_revocation_error,
            _ => None,
        };
        let token = form["token"].clone();
        state.revocations.push(form);
        match (state.revocation_hangs, refused) {
            (true, _) => {
                // Paused only now, so that discovery runs on the real clock and cannot time out.
                if !std::mem::replace(&mut state.clock_paused, true) {
                    tokio::time::pause();
                }
                None
            }
            (false, Some(error)) => {
                Some((StatusCode::BAD_REQUEST, Json(json!({ "error": error }))).into_response())
            }
            (false, None) => Some(
                match state.revocation_status.unwrap_or(StatusCode::NOT_FOUND) {
                    StatusCode::OK => StatusCode::OK.into_response(),
                    status => (
                        status,
                        Json(json!({
                            "error": "invalid_client",
                            "error_description": format!("cannot revoke {token}"),
                        })),
                    )
                        .into_response(),
                },
            ),
        }
    };
    match reply {
        Some(reply) => reply,
        None => std::future::pending().await,
    }
}

fn refresh_reply(state: &Issuer, form: &HashMap<String, String>) -> Response {
    match (state.refresh_status, state.refresh_error) {
        (Some(status), _) => (status, "upstream down").into_response(),
        (None, Some(error)) => refused(error),
        (None, None) if form["refresh_token"] == "refresh-1" && state.omit_expires_in => {
            Json(json!({ "access_token": "access-2", "token_type": "Bearer" })).into_response()
        }
        (None, None) if form["refresh_token"] == "refresh-1" => {
            issued("access-2", "refresh-2", state.expires_in.unwrap_or(3600))
        }
        (None, None) => refused("invalid_grant"),
    }
}

async fn start_issuer() -> (OidcSource, Shared) {
    let shared: Shared = Arc::default();
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let base = format!("http://{}", listener.local_addr().unwrap());
    shared.lock().unwrap().base = base.clone();
    let app = Router::new()
        .route("/.well-known/openid-configuration", get(discovery))
        .route("/device", post(device))
        .route("/token", post(token))
        .route("/revoke", post(revoke))
        .with_state(shared.clone());
    tokio::spawn(async move { axum::serve(listener, app).await.unwrap() });
    (OidcSource::new(&base, CLIENT_ID, None), shared)
}

#[cfg(unix)]
#[tokio::test]
async fn login_keeps_new_and_existing_sign_in_storage_private() {
    use std::os::unix::fs::PermissionsExt;
    let (source, _issuer) = start_issuer().await;
    for existing_mode in [None, Some(0o700), Some(0o755)] {
        let root = tempfile::tempdir().unwrap();
        let parent = root.path().join("config");
        std::fs::create_dir(&parent).unwrap();
        std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o755)).unwrap();
        let dir = parent.join("oidc");
        if let Some(mode) = existing_mode {
            std::fs::create_dir(&dir).unwrap();
            std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(mode)).unwrap();
        }

        login(&dir, &source, LoginMethod::Device, |_| {})
            .await
            .unwrap();

        for (path, expected) in [
            (parent, 0o755),
            (dir.clone(), 0o700),
            (session_path(&dir, &source), 0o600),
            (session_path(&dir, &source).with_extension("lock"), 0o600),
        ] {
            let mode = std::fs::metadata(&path).unwrap().permissions().mode();
            assert_eq!(mode & 0o777, expected, "{}", path.display());
        }
        assert_eq!(saved(&dir, &source).access_token, "access-1");
    }
}

#[cfg(windows)]
#[tokio::test]
async fn login_repairs_existing_windows_sign_in_directory_access() {
    use crate::filesystem::{create_private_dir, read_windows_dacl, windows_path_is_private};

    let (source, _issuer) = start_issuer().await;
    let root = tempfile::tempdir().unwrap();
    let parent = root.path().join("config");
    std::fs::create_dir(&parent).unwrap();
    crate::test_support::set_windows_dacl(&parent, "D:P(A;;FA;;;WD)");
    let dir = parent.join("oidc");
    create_private_dir(&dir).unwrap();
    crate::test_support::set_windows_dacl(&dir, "D:P(A;;FA;;;WD)");
    assert!(!windows_path_is_private(&dir).unwrap());
    let parent_dacl = read_windows_dacl(&parent).unwrap();

    login(&dir, &source, LoginMethod::Device, |_| {})
        .await
        .unwrap();

    assert!(windows_path_is_private(&dir).unwrap());
    assert!(windows_path_is_private(&session_path(&dir, &source)).unwrap());
    assert_eq!(saved(&dir, &source).access_token, "access-1");
    assert_eq!(read_windows_dacl(&parent).unwrap(), parent_dacl);
}

#[test]
fn sign_in_directory_rejects_files_and_blocked_parents() {
    let root = tempfile::tempdir().unwrap();
    let file = root.path().join("file");
    std::fs::write(&file, b"unchanged").unwrap();
    let permissions = std::fs::metadata(&file).unwrap().permissions();

    assert!(ensure_sessions_dir(&file).is_err());
    assert!(ensure_sessions_dir(&file.join("oidc")).is_err());
    assert_eq!(std::fs::read(&file).unwrap(), b"unchanged");
    assert_eq!(std::fs::metadata(&file).unwrap().permissions(), permissions);
}

#[cfg(unix)]
#[test]
fn sign_in_directory_protection_checks_ownership_before_changing_permissions() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt};

    use super::session::protect_unix_sessions_dir;

    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("oidc");
    std::fs::create_dir(&dir).unwrap();
    std::fs::set_permissions(&dir, std::fs::Permissions::from_mode(0o755)).unwrap();
    let directory = std::fs::File::open(&dir).unwrap();
    let owner_uid = directory.metadata().unwrap().uid();

    let result = protect_unix_sessions_dir(&dir, &directory, owner_uid.wrapping_add(1));

    assert!(
        matches!(result, Err(CliError::Config(ref message)) if message.contains("not owned by the current user")),
        "{result:?}"
    );
    assert_eq!(
        std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777,
        0o755
    );

    protect_unix_sessions_dir(&dir, &directory, owner_uid).unwrap();
    assert_eq!(
        std::fs::metadata(&dir).unwrap().permissions().mode() & 0o777,
        0o700
    );
}

#[cfg(unix)]
#[test]
fn sign_in_directory_protection_does_not_follow_a_replacement_symlink() {
    use std::os::unix::fs::{MetadataExt, PermissionsExt, symlink};

    use super::session::protect_unix_sessions_dir;

    let root = tempfile::tempdir().unwrap();
    let dir = root.path().join("oidc");
    let moved_dir = root.path().join("moved-oidc");
    let target = root.path().join("target");
    for path in [&dir, &target] {
        std::fs::create_dir(path).unwrap();
        std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o755)).unwrap();
    }
    let directory = std::fs::File::open(&dir).unwrap();
    let owner_uid = directory.metadata().unwrap().uid();

    std::fs::rename(&dir, &moved_dir).unwrap();
    symlink(&target, &dir).unwrap();
    protect_unix_sessions_dir(&dir, &directory, owner_uid).unwrap();

    assert_eq!(
        std::fs::metadata(&target).unwrap().permissions().mode() & 0o777,
        0o755
    );
    assert_eq!(
        std::fs::metadata(&moved_dir).unwrap().permissions().mode() & 0o777,
        0o700
    );
}

#[cfg(unix)]
#[test]
fn sign_in_directory_creation_preserves_permission_errors() {
    use std::os::unix::fs::PermissionsExt;

    // Root bypasses directory write restrictions.
    if unsafe { libc::geteuid() } == 0 {
        return;
    }

    let root = tempfile::tempdir().unwrap();
    let parent = root.path().join("config");
    std::fs::create_dir(&parent).unwrap();
    let original_permissions = std::fs::metadata(&parent).unwrap().permissions();
    std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o555)).unwrap();
    let dir = parent.join("oidc");

    let result = ensure_sessions_dir(&dir);
    let parent_mode =
        std::fs::metadata(&parent).map(|metadata| metadata.permissions().mode() & 0o777);
    std::fs::set_permissions(&parent, original_permissions).unwrap();

    assert!(
        matches!(result, Err(CliError::Io(ref error)) if error.kind() == std::io::ErrorKind::PermissionDenied),
        "{result:?}"
    );
    assert!(!dir.try_exists().unwrap());
    assert_eq!(parent_mode.unwrap(), 0o555);
}

#[cfg(unix)]
#[test]
fn sign_in_directory_rejects_symlinks_without_changing_the_target() {
    use std::os::unix::fs::{PermissionsExt, symlink};

    let root = tempfile::tempdir().unwrap();
    let parent = root.path().join("config");
    std::fs::create_dir(&parent).unwrap();
    std::fs::set_permissions(&parent, std::fs::Permissions::from_mode(0o755)).unwrap();
    let dir = parent.join("oidc");
    symlink(&parent, &dir).unwrap();

    assert!(ensure_sessions_dir(&dir).is_err());
    assert_eq!(
        std::fs::metadata(&parent).unwrap().permissions().mode() & 0o777,
        0o755
    );
}

#[test]
fn doctor_describes_the_time_left_on_an_access_token_in_words() {
    for (seconds, words) in [
        (0, "less than a minute"),
        (59, "less than a minute"),
        (60, "about 1 minute"),
        (54 * 60 + 30, "about 54 minutes"),
        (3_600, "about 1 hour"),
        (23 * 3_600 + 59 * 60, "about 23 hours"),
        (86_400, "about 1 day"),
        (7 * 86_400, "about 7 days"),
    ] {
        assert_eq!(describe_time_left(seconds), words, "{seconds} seconds");
    }
}

fn store(dir: &Path, source: &OidcSource, refresh: Option<&str>, expires_at: u64) {
    ensure_sessions_dir(dir).unwrap();
    write_session(
        &session_path(dir, source),
        &Session {
            issuer: source.issuer.clone(),
            client_id: source.client_id.clone(),
            access_token: "access-1".into(),
            refresh_token: refresh.map(str::to_owned),
            expires_at,
            expires_in: None,
        },
    )
    .unwrap();
}

fn saved(dir: &Path, source: &OidcSource) -> Session {
    read_session(&session_path(dir, source), source)
        .unwrap()
        .unwrap()
}

fn device_start(interval: u64, expires_in: u64) -> DeviceStart {
    DeviceStart {
        device_code: "device-1".into(),
        user_code: "WDJB-MJHT".into(),
        verification_uri: "https://issuer.example/device".into(),
        verification_uri_complete: None,
        expires_in,
        interval: Some(interval),
    }
}

/// Polls with one millisecond standing in for one second.
async fn poll(
    issuer: &Shared,
    source: &OidcSource,
    replies: &[&'static str],
    start: DeviceStart,
) -> Result<Session, CliError> {
    issuer.lock().unwrap().device_replies = replies.iter().copied().collect();
    let client = OidcClient::discover(source).await.unwrap();
    client.poll_device(&start, Duration::from_millis(1)).await
}

fn error_text<T>(result: Result<T, CliError>) -> String {
    match result {
        Ok(_) => panic!("expected an error"),
        Err(error) => error.to_string(),
    }
}

#[tokio::test]
async fn device_login_shows_the_code_and_returns_the_issued_tokens() {
    let (source, issuer) = start_issuer().await;
    issuer.lock().unwrap().device_replies = ["authorization_pending", "issued"].into();
    let mut prompts = Vec::new();

    let client = OidcClient::discover(&source).await.unwrap();
    let session = client
        .device_login("openid offline_access", |prompt| prompts.push(prompt))
        .await
        .unwrap();

    assert!(prompts.concat().contains("WDJB-MJHT"));
    assert_eq!(session.access_token, "access-1");
    assert_eq!(session.refresh_token.as_deref(), Some("refresh-1"));
    let grants = issuer.lock().unwrap().grants.clone();
    assert_eq!(grants.len(), 2);
    assert!(grants.iter().all(|grant| grant["client_id"] == CLIENT_ID));
}

#[tokio::test]
async fn device_polling_survives_slow_down_and_issuer_outages() {
    let (source, issuer) = start_issuer().await;

    let session = poll(
        &issuer,
        &source,
        &["slow_down", "unavailable", "issued"],
        device_start(1, 60),
    )
    .await
    .unwrap();

    assert_eq!(session.access_token, "access-1");
    assert_eq!(issuer.lock().unwrap().grants.len(), 3);
}

#[tokio::test]
async fn device_polling_reports_an_unresolved_issuer_outage() {
    let (source, issuer) = start_issuer().await;

    let error = error_text(poll(&issuer, &source, &["unavailable"], device_start(1, 60)).await);

    assert!(error.contains(&source.issuer), "{error}");
    assert!(error.contains("HTTP 502"), "{error}");
    assert!(error.contains("try again later"), "{error}");
    assert!(
        error.starts_with("sign-in temporarily unavailable: "),
        "{error}"
    );
    assert!(!error.contains("expired"), "{error}");
    assert!(!error.contains("<html>"), "{error}");
}

#[tokio::test]
async fn device_polling_reports_expiry_after_the_issuer_recovers() {
    let (source, issuer) = start_issuer().await;

    for reply in ["authorization_pending", "slow_down"] {
        let error = error_text(
            poll(
                &issuer,
                &source,
                &["unavailable", reply],
                device_start(1, 60),
            )
            .await,
        );

        assert_eq!(
            error, "the sign-in code expired; run the login again",
            "{reply}"
        );
    }
}

#[tokio::test]
async fn device_polling_reports_an_unreachable_issuer_when_polling_ends() {
    let (source, _issuer) = start_issuer().await;
    let mut client = OidcClient::discover(&source).await.unwrap();
    let closed = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    client.token_endpoint = format!("http://{}/token", closed.local_addr().unwrap());
    drop(closed);

    let error = error_text(
        client
            .poll_device(&device_start(1, 30), Duration::from_millis(1))
            .await,
    );

    assert!(error.contains(&source.issuer), "{error}");
    assert!(error.contains("could not be reached"), "{error}");
    assert!(error.contains("try again later"), "{error}");
}

#[tokio::test]
async fn device_polling_keeps_the_issuers_long_interval_and_stops_before_an_expired_poll() {
    let (source, issuer) = start_issuer().await;

    let error = error_text(poll(&issuer, &source, &["issued"], device_start(120, 100)).await);

    assert_eq!(error, "the sign-in code expired; run the login again");
    assert!(issuer.lock().unwrap().grants.is_empty());
}

#[tokio::test]
async fn device_polling_stops_when_the_user_declines() {
    let (source, issuer) = start_issuer().await;

    let error = error_text(poll(&issuer, &source, &["access_denied"], device_start(1, 60)).await);

    assert_eq!(error, "the sign-in was declined");
}

#[tokio::test]
async fn device_polling_reports_provider_expiry_as_a_sign_in_error() {
    let (source, issuer) = start_issuer().await;

    let error =
        error_text(poll(&issuer, &source, &["expired_token"], device_start(1, 3_600)).await);

    assert_eq!(error, "the sign-in code expired; run the login again");
    assert_eq!(issuer.lock().unwrap().grants.len(), 1);
}

#[tokio::test]
async fn gateway_token_reuses_a_fresh_access_token_without_calling_the_issuer() {
    let (source, issuer) = start_issuer().await;
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("refresh-1"), 10_000);

    let token = upstream_token_in(dir.path(), &source, &|| 1_000)
        .await
        .unwrap();

    assert_eq!(token, "access-1");
    assert!(issuer.lock().unwrap().grants.is_empty());
}

#[tokio::test]
async fn fresh_five_minute_tokens_are_reused_by_cli_and_gateway() {
    let (source, issuer) = start_issuer().await;
    issuer.lock().unwrap().expires_in = Some(300);
    let session = poll(&issuer, &source, &["issued"], device_start(1, 60))
        .await
        .unwrap();
    let now = session.expires_at - 300 + 1;
    let dir = tempfile::tempdir().unwrap();
    ensure_sessions_dir(dir.path()).unwrap();
    let path = session_path(dir.path(), &source);
    write_session(&path, &session).unwrap();

    assert_eq!(
        current_token(dir.path(), &source, &|| now).await.unwrap(),
        "access-1"
    );

    // A fresh gateway token must not wait for another process to release the lock.
    let _held = super::session::SessionLock::acquire(&path).await.unwrap();
    tokio::time::pause();
    let token = tokio::time::timeout(
        Duration::from_secs(1),
        upstream_token_in(dir.path(), &source, &|| now),
    )
    .await
    .expect("a fresh gateway token should bypass the refresh lock")
    .unwrap();
    assert_eq!(token, "access-1");
    assert_eq!(issuer.lock().unwrap().grants.len(), 1);
}

#[tokio::test]
async fn legacy_sign_ins_gain_lifetime_aware_refresh_on_renewal() {
    let (source, issuer) = start_issuer().await;
    issuer.lock().unwrap().expires_in = Some(300);
    let dir = tempfile::tempdir().unwrap();
    store(
        dir.path(),
        &source,
        Some("refresh-1"),
        1_000 + MAX_REFRESH_MARGIN_SECS - 1,
    );

    let token = upstream_token_in(dir.path(), &source, &|| 1_000)
        .await
        .unwrap();

    assert_eq!(token, "access-2");
    assert_eq!(issuer.lock().unwrap().grants.len(), 1);
    let session = saved(dir.path(), &source);
    assert_eq!(session.refresh_token.as_deref(), Some("refresh-2"));
    assert_eq!(session.expires_at, 1_000 + 300);
    assert_eq!(session.expires_in, Some(300));
    assert_eq!(
        current_token(dir.path(), &source, &|| 1_001).await.unwrap(),
        "access-2"
    );
    assert_eq!(issuer.lock().unwrap().grants.len(), 1);
}

#[test]
fn token_freshness_respects_lifetime_expiry_and_legacy_boundaries() {
    for (expires_in, expires_at, now, expected) in [
        (Some(300), 1_300, 1_149, true),
        (Some(300), 1_300, 1_150, false),
        (Some(300), 1_300, 1_300, false),
        (Some(299), 1_299, 1_149, true),
        (Some(299), 1_299, 1_150, false),
        (Some(3600), 4_600, 4_299, true),
        (Some(3600), 4_600, 4_300, false),
        (Some(1), 1_001, 1_000, true),
        (Some(1), 1_001, 1_001, false),
        (Some(0), 1_000, 1_000, false),
        (None, 1_300, 999, true),
        (None, 1_300, 1_000, false),
        (Some(u64::MAX), u64::MAX, u64::MAX - 301, true),
        (Some(u64::MAX), u64::MAX, u64::MAX - 300, false),
        (Some(u64::MAX), u64::MAX, u64::MAX, false),
    ] {
        let session = Session {
            issuer: "https://issuer.example".into(),
            client_id: CLIENT_ID.into(),
            access_token: "access-1".into(),
            refresh_token: Some("refresh-1".into()),
            expires_at,
            expires_in,
        };
        assert_eq!(
            session.is_fresh_at(now),
            expected,
            "lifetime={expires_in:?}, expiry={expires_at}, now={now}"
        );
    }
}

#[tokio::test]
async fn logout_applies_to_the_next_gateway_request() {
    let (source, _issuer) = start_issuer().await;
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("refresh-1"), 10_000);
    assert_eq!(
        upstream_token_in(dir.path(), &source, &|| 1_000)
            .await
            .unwrap(),
        "access-1"
    );
    assert!(matches!(
        logout(dir.path(), &source).await.unwrap(),
        Logout::Removed(_)
    ));
    let error = error_text(upstream_token_in(dir.path(), &source, &|| 1_000).await);

    assert!(error.contains("run `nemo-relay auth login`"), "{error}");
    assert!(matches!(
        logout(dir.path(), &source).await.unwrap(),
        Logout::NotSignedIn
    ));
}

fn revoked(issuer: &Shared) -> Vec<(String, String, String)> {
    issuer
        .lock()
        .unwrap()
        .revocations
        .iter()
        .map(|form| {
            (
                form["token"].clone(),
                form["token_type_hint"].clone(),
                form["client_id"].clone(),
            )
        })
        .collect()
}

#[tokio::test]
async fn logout_revokes_the_refresh_token_and_the_access_token_at_the_issuer() {
    let (source, issuer) = start_issuer().await;
    issuer.lock().unwrap().revocation_status = Some(StatusCode::OK);
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("refresh-1"), 10_000);
    assert!(matches!(
        logout(dir.path(), &source).await.unwrap(),
        Logout::Removed(Revocation::Revoked)
    ));
    assert_eq!(
        revoked(&issuer),
        [
            ("refresh-1".into(), "refresh_token".into(), CLIENT_ID.into()),
            ("access-1".into(), "access_token".into(), CLIENT_ID.into()),
        ]
    );
    assert!(sign_in_state(dir.path(), &source, 1_000).unwrap() == SignInState::NotSignedIn);
}

#[tokio::test]
async fn an_issuer_that_revokes_only_the_refresh_token_is_reported_as_such() {
    let (source, issuer) = start_issuer().await;
    {
        let mut state = issuer.lock().unwrap();
        state.revocation_status = Some(StatusCode::OK);
        state.access_revocation_error = Some("unsupported_token_type");
    }
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("refresh-1"), 10_000);
    let Logout::Removed(Revocation::RefreshTokenOnly(detail)) =
        logout(dir.path(), &source).await.unwrap()
    else {
        panic!("a revoked refresh token must be reported even when the access token is refused");
    };
    assert!(detail.contains("unsupported_token_type"), "{detail}");
    assert_eq!(revoked(&issuer).len(), 2);
}

#[tokio::test]
async fn a_refused_access_token_without_a_refresh_token_fails() {
    let (source, issuer) = start_issuer().await;
    {
        let mut state = issuer.lock().unwrap();
        state.revocation_status = Some(StatusCode::OK);
        state.access_revocation_error = Some("unsupported_token_type");
    }
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, None, 10_000);
    assert!(matches!(
        logout(dir.path(), &source).await.unwrap(),
        Logout::Removed(Revocation::Failed(_))
    ));
}

#[tokio::test]
async fn a_refused_refresh_token_with_a_revoked_access_token_is_reported_as_such() {
    let (source, issuer) = start_issuer().await;
    {
        let mut state = issuer.lock().unwrap();
        state.revocation_status = Some(StatusCode::OK);
        state.refresh_revocation_error = Some("invalid_request");
    }
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("refresh-1"), 10_000);
    let Logout::Removed(Revocation::AccessTokenOnly(detail)) =
        logout(dir.path(), &source).await.unwrap()
    else {
        panic!("a revoked access token must be reported even when the refresh token is refused");
    };
    assert_eq!(detail, "invalid_request");
    assert_eq!(revoked(&issuer).len(), 2);
}

#[tokio::test]
async fn logout_stops_waiting_for_the_issuer_after_the_revocation_deadline() {
    let (source, issuer) = start_issuer().await;
    {
        let mut state = issuer.lock().unwrap();
        state.revocation_status = Some(StatusCode::OK);
        state.revocation_hangs = true;
    }
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("refresh-1"), 10_000);
    let started = tokio::time::Instant::now();
    let Logout::Removed(Revocation::Failed(detail)) = logout(dir.path(), &source).await.unwrap()
    else {
        panic!("an issuer that never answers must be reported");
    };
    assert!(detail.contains("within 20 seconds"), "{detail}");
    assert_eq!(started.elapsed().as_secs(), 20);
    assert!(sign_in_state(dir.path(), &source, 1_000).unwrap() == SignInState::NotSignedIn);
}

#[tokio::test]
async fn logout_without_a_refresh_token_revokes_the_access_token() {
    let (source, issuer) = start_issuer().await;
    issuer.lock().unwrap().revocation_status = Some(StatusCode::OK);
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, None, 10_000);
    logout(dir.path(), &source).await.unwrap();
    assert_eq!(
        revoked(&issuer),
        [("access-1".into(), "access_token".into(), CLIENT_ID.into())]
    );
}

#[tokio::test]
async fn logout_from_an_issuer_without_revocation_removes_the_sign_in_and_says_so() {
    let (source, issuer) = start_issuer().await;
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("refresh-1"), 10_000);
    assert!(matches!(
        logout(dir.path(), &source).await.unwrap(),
        Logout::Removed(Revocation::NotOffered)
    ));
    assert!(revoked(&issuer).is_empty());
    assert!(sign_in_state(dir.path(), &source, 1_000).unwrap() == SignInState::NotSignedIn);
}

#[tokio::test]
async fn a_refused_revocation_still_removes_the_sign_in_and_reports_the_error() {
    let (source, issuer) = start_issuer().await;
    issuer.lock().unwrap().revocation_status = Some(StatusCode::UNAUTHORIZED);
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("refresh-1"), 10_000);
    let Logout::Removed(Revocation::Failed(detail)) = logout(dir.path(), &source).await.unwrap()
    else {
        panic!("a refused revocation must be reported");
    };
    assert!(detail.contains("invalid_client"), "{detail}");
    assert!(
        !detail.contains("refresh-1") && !detail.contains("access-1"),
        "{detail}"
    );
    assert!(sign_in_state(dir.path(), &source, 1_000).unwrap() == SignInState::NotSignedIn);
}

#[tokio::test]
async fn an_unknown_revocation_error_code_is_reported_as_the_http_status() {
    let (source, issuer) = start_issuer().await;
    {
        let mut state = issuer.lock().unwrap();
        state.revocation_status = Some(StatusCode::OK);
        state.refresh_revocation_error = Some("refresh-1 was rejected");
    }
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("refresh-1"), 10_000);
    let Logout::Removed(Revocation::AccessTokenOnly(detail)) =
        logout(dir.path(), &source).await.unwrap()
    else {
        panic!("a refused refresh token must be reported");
    };
    assert_eq!(detail, "HTTP 400 Bad Request");
}

#[tokio::test]
async fn an_unreachable_issuer_still_removes_the_sign_in() {
    let source = OidcSource::new("http://127.0.0.1:9", CLIENT_ID, None);
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("refresh-1"), 10_000);
    assert!(matches!(
        logout(dir.path(), &source).await.unwrap(),
        Logout::Removed(Revocation::Failed(_))
    ));
    assert!(sign_in_state(dir.path(), &source, 1_000).unwrap() == SignInState::NotSignedIn);
}

#[tokio::test]
async fn a_revocation_endpoint_on_another_origin_fails_only_logout() {
    let (source, issuer) = start_issuer().await;
    {
        let mut state = issuer.lock().unwrap();
        state.revocation_status = Some(StatusCode::OK);
        state.revocation_endpoint = Some("https://elsewhere.example/revoke".into());
    }
    assert!(OidcClient::discover(&source).await.is_ok());
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("refresh-1"), 10_000);
    let Logout::Removed(Revocation::Failed(detail)) = logout(dir.path(), &source).await.unwrap()
    else {
        panic!("a foreign revocation endpoint must be reported");
    };
    assert!(detail.contains("another origin"), "{detail}");
    assert!(sign_in_state(dir.path(), &source, 1_000).unwrap() == SignInState::NotSignedIn);
}

#[tokio::test]
async fn gateway_error_without_a_sign_in_names_the_login_command() {
    let dir = tempfile::tempdir().unwrap();
    let source = OidcSource::new("https://issuer.example", CLIENT_ID, None);

    let error = error_text(upstream_token_in(dir.path(), &source, &|| 1_000).await);

    assert!(error.contains("run `nemo-relay auth login`"), "{error}");
}

#[tokio::test]
async fn concurrent_token_calls_refresh_once() {
    for expires_in in [300, 3600] {
        let (source, issuer) = start_issuer().await;
        issuer.lock().unwrap().expires_in = Some(expires_in);
        let dir = tempfile::tempdir().unwrap();
        store(dir.path(), &source, Some("refresh-1"), 0);

        let (a, b) = tokio::join!(
            current_token(dir.path(), &source, &|| 1_000),
            current_token(dir.path(), &source, &|| 1_000),
        );

        assert_eq!(a.unwrap(), "access-2");
        assert_eq!(b.unwrap(), "access-2");
        assert_eq!(issuer.lock().unwrap().grants.len(), 1);
    }
}

#[tokio::test]
async fn token_asks_for_login_when_the_issuer_rejects_the_refresh_token() {
    let (source, _issuer) = start_issuer().await;
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("revoked"), 0);

    let error = error_text(current_token(dir.path(), &source, &|| 1_000).await);

    assert!(error.contains("nemo-relay auth login"), "{error}");
    assert!(!error.contains("revoked"), "{error}");
}

#[tokio::test]
async fn token_refresh_credential_rejections_remain_unauthorized() {
    for rejection in ["invalid_grant", "invalid_client"] {
        let (source, issuer) = start_issuer().await;
        issuer.lock().unwrap().refresh_error = Some(rejection);
        let directory = tempfile::tempdir().unwrap();
        store(directory.path(), &source, Some("refresh-1"), 0);

        let error = current_token(directory.path(), &source, &|| 1_000)
            .await
            .expect_err("rejected refresh credentials must require a new sign-in");

        assert!(matches!(&error, CliError::SignInRequired(_)), "{error}");
        assert!(
            error.to_string().contains("nemo-relay auth login"),
            "{error}"
        );
        assert!(!error.to_string().contains("refresh-1"), "{error}");
        assert_eq!(error.into_response().status(), StatusCode::UNAUTHORIZED);
    }
}

#[tokio::test]
async fn token_keeps_the_sign_in_when_the_issuer_is_unavailable() {
    for status in [
        StatusCode::BAD_GATEWAY,
        StatusCode::SERVICE_UNAVAILABLE,
        StatusCode::GATEWAY_TIMEOUT,
        StatusCode::TOO_MANY_REQUESTS,
    ] {
        let (source, issuer) = start_issuer().await;
        issuer.lock().unwrap().refresh_status = Some(status);
        let directory = tempfile::tempdir().unwrap();
        store(directory.path(), &source, Some("refresh-1"), 0);
        let path = session_path(directory.path(), &source);
        let original = std::fs::read(&path).unwrap();

        let error = current_token(directory.path(), &source, &|| 1_000)
            .await
            .expect_err("an expired sign-in must not succeed during an issuer outage");

        assert!(
            matches!(
                &error,
                CliError::SignIn(SignInError::TemporarilyUnavailable(_))
            ),
            "{error}"
        );
        let message = error.to_string();
        assert!(
            message.starts_with("sign-in temporarily unavailable: "),
            "{message}"
        );
        assert!(message.contains(&format!("HTTP {status}")), "{message}");
        assert!(message.contains("try again later"), "{message}");
        assert!(
            !message.contains("access-1") && !message.contains("refresh-1"),
            "{message}"
        );
        assert_eq!(
            error.into_response().status(),
            StatusCode::SERVICE_UNAVAILABLE
        );
        assert_eq!(std::fs::read(&path).unwrap(), original);
    }
}

#[tokio::test]
async fn token_keeps_the_sign_in_when_the_issuer_refuses_for_another_reason() {
    let (source, issuer) = start_issuer().await;
    issuer.lock().unwrap().refresh_error = Some("temporarily_unavailable");
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("refresh-1"), 0);

    let error = error_text(current_token(dir.path(), &source, &|| 1_000).await);

    assert_eq!(
        error,
        format!(
            "{} refused the sign-in refresh: temporarily_unavailable",
            source.issuer
        )
    );
    assert_eq!(
        saved(dir.path(), &source).refresh_token.as_deref(),
        Some("refresh-1")
    );
}

#[tokio::test]
async fn token_uses_an_unexpired_token_that_has_no_refresh_token() {
    let (source, issuer) = start_issuer().await;
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, None, 1_000 + 60);

    let token = current_token(dir.path(), &source, &|| 1_000).await.unwrap();

    assert_eq!(token, "access-1");
    assert!(issuer.lock().unwrap().grants.is_empty());
}

#[tokio::test]
async fn a_sign_in_for_one_client_is_never_used_for_another() {
    let (source, _issuer) = start_issuer().await;
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("refresh-1"), 10_000);
    let other = OidcSource::new(&source.issuer, "another-client", None);

    let error = error_text(current_token(dir.path(), &other, &|| 1_000).await);

    assert!(error.contains("nemo-relay auth login"), "{error}");
}

#[test]
fn sign_in_state_reports_what_doctor_shows() {
    let dir = tempfile::tempdir().unwrap();
    let source = OidcSource::new("https://issuer.example", CLIENT_ID, None);
    let state = |now| sign_in_state(dir.path(), &source, now).unwrap();
    assert_eq!(state(1_000), SignInState::NotSignedIn);

    store(dir.path(), &source, Some("refresh-1"), 2_000);
    assert_eq!(state(1_000), SignInState::Valid(2_000));
    assert_eq!(state(3_000), SignInState::ExpiredCanRefresh);

    store(dir.path(), &source, None, 2_000);
    assert_eq!(state(3_000), SignInState::ExpiredSignInAgain);
}

#[tokio::test]
async fn discovery_failures_report_sign_in_context_and_preserve_request_errors() {
    for (response_status, response_body) in [
        (StatusCode::SERVICE_UNAVAILABLE, "provider unavailable"),
        (StatusCode::OK, "not a JSON discovery document"),
    ] {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let issuer = format!("http://{}", listener.local_addr().unwrap());
        let source = OidcSource::new(&issuer, CLIENT_ID, None);
        let application = Router::new().route(
            "/.well-known/openid-configuration",
            get(move || async move { (response_status, response_body) }),
        );
        let server_task = tokio::spawn(async move {
            axum::serve(listener, application).await.unwrap();
        });

        let result = OidcClient::discover(&source).await;
        server_task.abort();
        if let Err(error) = server_task.await {
            assert!(error.is_cancelled(), "{error}");
        }
        let error = result.err().expect("discovery should fail");

        assert!(
            matches!(
                &error,
                CliError::SignIn(SignInError::DiscoveryFailed { .. })
            ),
            "{error}"
        );
        assert!(
            error
                .to_string()
                .starts_with(&format!("could not discover sign-in provider {issuer}: ")),
            "{error}"
        );
        assert!(
            std::error::Error::source(&error)
                .expect("the discovery error should retain its cause")
                .is::<reqwest::Error>()
        );
    }
}

#[tokio::test]
async fn discovery_rejects_an_issuer_that_names_another_issuer() {
    let (source, issuer) = start_issuer().await;
    issuer.lock().unwrap().advertised_issuer = Some("https://elsewhere.example".into());

    let error = error_text(OidcClient::discover(&source).await);

    assert!(error.contains("different issuer"), "{error}");
}

#[tokio::test]
async fn discovery_rejects_a_token_endpoint_on_another_origin() {
    let (source, issuer) = start_issuer().await;
    issuer.lock().unwrap().token_endpoint = Some("https://elsewhere.example/token".into());

    let error = error_text(OidcClient::discover(&source).await);

    assert!(error.contains("another origin"), "{error}");
}

#[tokio::test]
async fn discovery_rejects_an_authorization_endpoint_on_another_origin() {
    let (source, issuer) = start_issuer().await;
    issuer.lock().unwrap().authorization_endpoint =
        Some("https://login.elsewhere.example/authorize".into());
    let error = error_text(OidcClient::discover(&source).await);
    assert!(error.contains("another origin"), "{error}");
}

#[test]
fn issuer_urls_must_use_https_unless_they_are_loopback() {
    assert!(secure_origin("https://clerk.openrouter.ai").is_ok());
    assert!(secure_origin("http://127.0.0.1:8080").is_ok());
    assert!(secure_origin("http://localhost:8080").is_ok());
    assert!(secure_origin("http://[::1]:8080").is_ok());
    assert!(secure_origin("http://issuer.example").is_err());
}

#[test]
fn a_sign_in_replaces_every_other_credential_source_for_its_provider() {
    let mut config = crate::configuration::GatewayConfig {
        openai_oidc: Some(OidcSource::new("https://issuer.example", CLIENT_ID, None)),
        ..Default::default()
    };
    assert!(crate::upstream_auth::validate_config(&config).is_ok());
    assert!(crate::upstream_auth::mints_credential(&config, false));
    assert!(!crate::upstream_auth::mints_credential(&config, true));

    config.openai_api_key = Some("sk-static".into());
    let error = error_text(crate::upstream_auth::validate_config(&config));
    assert!(error.contains("mutually exclusive"), "{error}");

    config.openai_api_key = None;
    config.openai_oidc = Some(OidcSource::new("http://issuer.example", CLIENT_ID, None));
    let error = error_text(crate::upstream_auth::validate_config(&config));
    assert!(error.contains("upstream.openai_oidc.issuer"), "{error}");
}

#[tokio::test]
async fn a_refused_device_sign_in_shows_the_issuers_error() {
    let (source, _issuer) = start_issuer().await;
    let source = OidcSource::new(&source.issuer, "no-device-grant", None);
    let client = OidcClient::discover(&source).await.unwrap();

    let error = error_text(client.device_login("openid", |_| {}).await);

    assert!(error.contains("unauthorized_client"), "{error}");
    assert!(error.contains("device grant is not enabled"), "{error}");
}

#[tokio::test]
async fn device_request_failures_keep_sign_in_context_and_gateway_status() {
    for (client_identifier, expected_status, expected_prefix) in [
        (
            "temporarily-unavailable-device-grant",
            StatusCode::SERVICE_UNAVAILABLE,
            "sign-in temporarily unavailable: ",
        ),
        (
            "unreadable-device-response",
            StatusCode::BAD_GATEWAY,
            "could not start device sign-in with ",
        ),
    ] {
        let (source, _issuer) = start_issuer().await;
        let source = OidcSource::new(&source.issuer, client_identifier, None);
        let client = OidcClient::discover(&source).await.unwrap();

        let error = client
            .device_login("openid", |_| {})
            .await
            .err()
            .expect("device startup should fail");

        assert!(error.to_string().starts_with(expected_prefix), "{error}");
        assert!(error.to_string().contains(&source.issuer), "{error}");
        if expected_status == StatusCode::BAD_GATEWAY {
            assert!(
                std::error::Error::source(&error)
                    .expect("decode failure must retain its cause")
                    .is::<reqwest::Error>()
            );
        }
        assert_eq!(error.into_response().status(), expected_status);
    }
}

#[tokio::test]
async fn a_missing_sign_in_is_reported_as_sign_in_required() {
    let dir = tempfile::tempdir().unwrap();
    let source = OidcSource::new("https://issuer.example", CLIENT_ID, None);

    let error = upstream_token_in(dir.path(), &source, &|| 1_000)
        .await
        .err()
        .unwrap();

    assert!(matches!(error, CliError::SignInRequired(_)), "{error}");
}

#[tokio::test]
async fn a_token_reply_without_expires_in_is_refused_and_keeps_the_old_sign_in() {
    let (source, issuer) = start_issuer().await;
    issuer.lock().unwrap().omit_expires_in = true;
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("refresh-1"), 0);

    let error = error_text(current_token(dir.path(), &source, &|| 1_000).await);

    assert_eq!(
        error,
        "the sign-in was not completed: the issuer returned an access token without expires_in"
    );
    assert_eq!(saved(dir.path(), &source).access_token, "access-1");
}

#[tokio::test]
async fn a_temporary_refresh_failure_keeps_using_an_unexpired_token() {
    let (source, issuer) = start_issuer().await;
    issuer.lock().unwrap().refresh_status = Some(StatusCode::SERVICE_UNAVAILABLE);
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("refresh-1"), 1_000 + 60);

    let token = current_token(dir.path(), &source, &|| 1_000).await.unwrap();

    assert_eq!(token, "access-1");
    assert_eq!(issuer.lock().unwrap().grants.len(), 1);
}

fn slow_refresh(issuer: &Shared, seconds: u64) -> Arc<AtomicU64> {
    let clock = Arc::new(AtomicU64::new(1_000));
    issuer.lock().unwrap().refresh_takes = Some((clock.clone(), seconds));
    clock
}

#[tokio::test]
async fn a_token_that_expires_during_a_slow_failed_refresh_is_not_returned() {
    let (source, issuer) = start_issuer().await;
    issuer.lock().unwrap().refresh_status = Some(StatusCode::SERVICE_UNAVAILABLE);
    let clock = slow_refresh(&issuer, 2);
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("refresh-1"), 1_001);

    let result = current_token(dir.path(), &source, &|| clock.load(Ordering::SeqCst)).await;

    let error = error_text(result);
    assert!(error.contains("try again"), "{error}");
}

#[tokio::test]
async fn a_slow_refresh_reply_does_not_shorten_the_stored_lifetime() {
    let (source, issuer) = start_issuer().await;
    let clock = slow_refresh(&issuer, 2);
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("refresh-1"), 0);

    let token = current_token(dir.path(), &source, &|| clock.load(Ordering::SeqCst))
        .await
        .unwrap();

    assert_eq!(token, "access-2");
    assert_eq!(saved(dir.path(), &source).expires_at, 1_002 + 3600);
}

#[tokio::test(start_paused = true)]
async fn a_lock_wait_timeout_keeps_using_an_unexpired_token() {
    let (source, issuer) = start_issuer().await;
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("refresh-1"), 1_000 + 60);
    let _held = super::session::SessionLock::acquire(&session_path(dir.path(), &source))
        .await
        .unwrap();

    let token = current_token(dir.path(), &source, &|| 1_000).await.unwrap();

    assert_eq!(token, "access-1");
    assert!(issuer.lock().unwrap().grants.is_empty());
}

#[tokio::test(start_paused = true)]
async fn a_lock_wait_timeout_does_not_return_an_expired_token() {
    let (source, _issuer) = start_issuer().await;
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("refresh-1"), 1_000);
    let _held = super::session::SessionLock::acquire(&session_path(dir.path(), &source))
        .await
        .unwrap();

    let error = error_text(current_token(dir.path(), &source, &|| 1_000).await);

    assert_eq!(
        error,
        "sign-in temporarily unavailable: another sign-in update did not finish in time"
    );
}

#[tokio::test]
async fn a_sign_in_for_one_scope_is_never_used_for_another() {
    let (source, _issuer) = start_issuer().await;
    let dir = tempfile::tempdir().unwrap();
    store(dir.path(), &source, Some("refresh-1"), 10_000);
    let other = OidcSource::new(&source.issuer, CLIENT_ID, Some("openid other-scope"));

    let error = error_text(current_token(dir.path(), &other, &|| 1_000).await);

    assert!(error.contains("nemo-relay auth login"), "{error}");
    assert_eq!(saved(dir.path(), &source).access_token, "access-1");
}

/// The query of the authorization address, by name.
fn query(url: &str) -> HashMap<String, String> {
    reqwest::Url::parse(url)
        .unwrap()
        .query_pairs()
        .map(|(key, value)| (key.into_owned(), value.into_owned()))
        .collect()
}

/// A browser that approves: it records the challenge, then follows the redirect with `code`
/// and the given state (`None` keeps the attempt's own).
fn approving_browser(
    issuer: Shared,
    opened: Arc<Mutex<Vec<String>>>,
    states: Vec<Option<&'static str>>,
) -> impl Fn(&str) -> bool + Send + Sync {
    move |url: &str| {
        let params = query(url);
        issuer.lock().unwrap().challenge = Some(params["code_challenge"].clone());
        opened.lock().unwrap().push(url.to_owned());
        let states = states.clone();
        tokio::spawn(async move {
            for state in states {
                let state = state.map_or_else(|| params["state"].clone(), str::to_owned);
                let mut redirect = reqwest::Url::parse(&params["redirect_uri"]).unwrap();
                redirect
                    .query_pairs_mut()
                    .append_pair("code", "code-1")
                    .append_pair("state", &state);
                reqwest::get(redirect).await.unwrap();
            }
        });
        true
    }
}

fn approval<'a>(
    open: &'a super::browser::Opener,
    pasted: tokio::sync::mpsc::Receiver<String>,
) -> BrowserApproval<'a> {
    BrowserApproval {
        port: 0,
        open,
        pasted,
        timeout: Duration::from_secs(10),
    }
}

fn no_paste() -> tokio::sync::mpsc::Receiver<String> {
    tokio::sync::mpsc::channel(1).1
}

#[tokio::test]
async fn browser_login_exchanges_the_loopback_code_with_the_pkce_verifier() {
    let (source, issuer) = start_issuer().await;
    let dir = tempfile::tempdir().unwrap();
    let opened = Arc::default();
    let browser = approving_browser(issuer.clone(), Arc::clone(&opened), vec![None]);

    login(
        dir.path(),
        &source,
        LoginMethod::Browser(approval(&browser, no_paste())),
        |_| {},
    )
    .await
    .unwrap();

    assert_eq!(saved(dir.path(), &source).access_token, "access-1");
    let url = opened.lock().unwrap()[0].clone();
    let params = query(&url);
    assert!(
        url.starts_with(&format!("{}/authorize?", source.issuer)),
        "{url}"
    );
    assert_eq!(params["response_type"], "code");
    assert_eq!(params["client_id"], CLIENT_ID);
    assert_eq!(params["scope"], "openid offline_access");
    assert_eq!(params["code_challenge_method"], "S256");
    assert!(params["redirect_uri"].starts_with("http://127.0.0.1:"));
    assert!(params["redirect_uri"].ends_with("/callback"));
    assert_eq!(params["state"].len(), 43);
    let grant = issuer.lock().unwrap().grants[0].clone();
    assert_eq!(grant["grant_type"], "authorization_code");
    assert_eq!(grant["redirect_uri"], params["redirect_uri"]);
}

#[tokio::test]
async fn a_redirect_for_another_attempt_does_not_end_the_sign_in() {
    let (source, issuer) = start_issuer().await;
    let opened = Arc::default();
    let browser = approving_browser(issuer.clone(), opened, vec![Some("forged"), None]);
    let client = OidcClient::discover(&source).await.unwrap();

    let session = super::browser::sign_in(
        &client,
        "openid",
        "attempt-state",
        approval(&browser, no_paste()),
        |_| {},
    )
    .await
    .unwrap();

    assert_eq!(session.access_token, "access-1");
    assert_eq!(issuer.lock().unwrap().grants.len(), 1);
}

#[tokio::test]
async fn a_pasted_redirect_completes_a_sign_in_without_a_local_browser() {
    let (source, issuer) = start_issuer().await;
    let client = OidcClient::discover(&source).await.unwrap();
    let captured = issuer.clone();
    let printed = move |url: &str| {
        captured.lock().unwrap().challenge = Some(query(url)["code_challenge"].clone());
        false
    };
    let (paste, pasted) = tokio::sync::mpsc::channel(8);
    for line in [
        "not a url\n".to_owned(),
        "http://127.0.0.1:1/callback?code=code-1&state=other-attempt\n".to_owned(),
        "<http://127.0.0.1:1/callback?code=code-1&state=attempt-state>\n".to_owned(),
    ] {
        paste.send(line).await.unwrap();
    }
    let mut shown = Vec::new();

    let session = super::browser::sign_in(
        &client,
        "openid",
        "attempt-state",
        approval(&printed, pasted),
        |line| shown.push(line),
    )
    .await
    .unwrap();

    assert_eq!(session.refresh_token.as_deref(), Some("refresh-1"));
    let shown = shown.join("\n");
    assert!(shown.contains("open this address in a browser"), "{shown}");
    assert!(shown.contains("not a sign-in redirect"), "{shown}");
    assert!(shown.contains("another sign-in attempt"), "{shown}");
}

#[tokio::test]
async fn a_declined_browser_sign_in_reports_it() {
    let (source, _issuer) = start_issuer().await;
    let client = OidcClient::discover(&source).await.unwrap();
    let printed = |_: &str| false;
    let (paste, pasted) = tokio::sync::mpsc::channel(1);
    paste
        .send("http://127.0.0.1:1/callback?error=access_denied&state=attempt-state".into())
        .await
        .unwrap();

    let error = error_text(
        super::browser::sign_in(
            &client,
            "openid",
            "attempt-state",
            approval(&printed, pasted),
            |_| {},
        )
        .await,
    );

    assert!(error.contains("declined"), "{error}");
}

#[tokio::test]
async fn an_unanswered_browser_sign_in_times_out() {
    let (source, _issuer) = start_issuer().await;
    let client = OidcClient::discover(&source).await.unwrap();
    let redirect_uri = Arc::new(Mutex::new(String::new()));
    let captured = Arc::clone(&redirect_uri);
    let printed = move |url: &str| {
        *captured.lock().unwrap() = query(url)["redirect_uri"].clone();
        false
    };
    let mut waiting = approval(&printed, no_paste());
    waiting.timeout = Duration::from_millis(50);

    let error = error_text(super::browser::sign_in(&client, "openid", "s", waiting, |_| {}).await);

    assert!(error.contains("timed out"), "{error}");
    assert!(error.contains("provider can refuse"), "{error}");
    assert!(error.contains("Check the browser for an error"), "{error}");
    let redirect_uri = redirect_uri.lock().unwrap();
    assert!(redirect_uri.starts_with("http://127.0.0.1:"));
    assert!(redirect_uri.ends_with("/callback"));
    assert!(
        error.contains(&format!(
            "Make sure this client allows {redirect_uri} as a redirect URI"
        )),
        "{error}"
    );
    assert!(
        error.contains("run the login again with --callback-port set to the port in that URI"),
        "{error}"
    );
}
async fn pasted_sign_in_error(client: &OidcClient, redirect: &str) -> String {
    let printed = |_: &str| false;
    let (paste, pasted) = tokio::sync::mpsc::channel(1);
    paste.send(redirect.to_owned()).await.unwrap();
    error_text(
        super::browser::sign_in(
            client,
            "openid",
            "attempt-state",
            approval(&printed, pasted),
            |_| {},
        )
        .await,
    )
}
#[tokio::test]
async fn a_redirect_that_names_another_issuer_is_refused() {
    let (source, issuer) = start_issuer().await;
    let client = OidcClient::discover(&source).await.unwrap();
    let error = pasted_sign_in_error(
        &client,
        "http://127.0.0.1:1/callback?code=code-1&state=attempt-state&iss=https%3A%2F%2Fother.example",
    )
    .await;
    assert!(error.contains("names another issuer"), "{error}");
    assert!(issuer.lock().unwrap().grants.is_empty());
}
#[tokio::test]
async fn browser_sign_in_without_an_authorization_endpoint_points_to_device() {
    let (source, issuer) = start_issuer().await;
    issuer.lock().unwrap().omit_authorization_endpoint = true;
    let client = OidcClient::discover(&source).await.unwrap();
    let error = pasted_sign_in_error(
        &client,
        "http://127.0.0.1:1/callback?code=code-1&state=attempt-state",
    )
    .await;
    assert!(error.contains("does not offer browser sign-in"), "{error}");
    assert!(error.contains("--device"), "{error}");
    assert!(issuer.lock().unwrap().grants.is_empty());
}
#[tokio::test]
async fn a_refused_code_exchange_reports_that_no_token_was_issued() {
    let (source, issuer) = start_issuer().await;
    let client = OidcClient::discover(&source).await.unwrap();
    let error = pasted_sign_in_error(
        &client,
        "http://127.0.0.1:1/callback?code=unknown-code&state=attempt-state",
    )
    .await;
    assert!(error.contains("did not issue a token"), "{error}");
    assert!(error.contains("invalid_grant"), "{error}");
    assert_eq!(issuer.lock().unwrap().grants.len(), 1);
}
#[tokio::test]
async fn a_redirect_iss_must_match_the_metadata_issuer_exactly() {
    let (source, issuer) = start_issuer().await;
    let client = OidcClient::discover(&source).await.unwrap();
    let slashed = reqwest::Url::parse_with_params(
        "http://127.0.0.1:1/callback",
        &[
            ("code", "code-1"),
            ("state", "attempt-state"),
            ("iss", &format!("{}/", source.issuer)),
        ],
    )
    .unwrap();
    let error = pasted_sign_in_error(&client, slashed.as_str()).await;
    assert!(error.contains("names another issuer"), "{error}");
    assert!(issuer.lock().unwrap().grants.is_empty());
}
#[tokio::test]
async fn a_redirect_iss_is_compared_with_the_published_issuer() {
    let (source, issuer) = start_issuer().await;
    let published = format!("{}/", source.issuer);
    issuer.lock().unwrap().advertised_issuer = Some(published.clone());
    let client = OidcClient::discover(&source).await.unwrap();
    let redirect_naming = |iss: &str| {
        reqwest::Url::parse_with_params(
            "http://127.0.0.1:1/callback",
            &[
                ("code", "unknown-code"),
                ("state", "attempt-state"),
                ("iss", iss),
            ],
        )
        .unwrap()
    };
    let error = pasted_sign_in_error(&client, redirect_naming(&published).as_str()).await;
    assert!(error.contains("did not issue a token"), "{error}");
    assert_eq!(issuer.lock().unwrap().grants.len(), 1);
    let error = pasted_sign_in_error(&client, redirect_naming(&source.issuer).as_str()).await;
    assert!(error.contains("names another issuer"), "{error}");
    assert_eq!(issuer.lock().unwrap().grants.len(), 1);
}

#[test]
fn doctor_shows_the_exact_expiry_time_and_the_time_left() {
    let now = 1_794_330_000;
    assert_eq!(
        describe_expiry(now + 3 * 3_600 + 120, now),
        "2026-11-10 20:02:00 UTC (about 3 hours)"
    );
    assert_eq!(
        describe_expiry(u64::MAX, now),
        format!(
            "{} (Unix time, about {} days)",
            u64::MAX,
            (u64::MAX - now) / 86_400
        )
    );
}
