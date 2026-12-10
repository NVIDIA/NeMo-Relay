// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! S3 storage integration tests for the ATIF observability exporter.
//!
//! These tests require an S3-compatible object store reachable through the
//! standard AWS environment variables (`AWS_ACCESS_KEY_ID`,
//! `AWS_SECRET_ACCESS_KEY`, `AWS_REGION`, optionally `AWS_ENDPOINT_URL` and
//! `AWS_ALLOW_HTTP`). They only execute when `NEMO_RELAY_RUN_S3_TESTS=1` is
//! set. The destination bucket must be supplied via
//! `NEMO_RELAY_S3_TEST_BUCKET`. A test-scoped key prefix containing a UUID is
//! used so concurrent runs cannot collide; an override is available via
//! `NEMO_RELAY_S3_TEST_KEY_PREFIX` for environments that pin a prefix.

use crate::test_support::plugin_host as plugin_host_test_support;

use std::time::Duration;

use nemo_relay_observability::plugin::OBSERVABILITY_PLUGIN_KIND;
use nemo_relay_plugin_host::{PluginComponentSpec, PluginConfig};
use nemo_relay_runtime::api::runtime::subscriber_dispatcher::flush_subscribers_with_started_signal;
use nemo_relay_runtime::api::runtime::{
    NemoRelayContextState, create_scope_stack, global_context, set_thread_scope_stack,
};
use nemo_relay_runtime::api::scope::{
    PopScopeParams, PushScopeParams, ScopeType, pop_scope, pop_scope_with_subscriber_delivery,
    push_scope,
};
use nemo_relay_runtime::api::subscriber::flush_subscribers;
use object_store::{ObjectStore, ObjectStoreExt as _};
use plugin_host_test_support::{
    test_close_plugin_host, test_initialize_plugin_host_exact, test_plugin_host_report,
};
use serde_json::{Value as Json, json};
use uuid::Uuid;

#[derive(Debug)]
struct CapturedHttpRequest {
    method: String,
    path: String,
    headers: std::collections::HashMap<String, String>,
    body: Vec<u8>,
}

struct TestHttpServer {
    base_url: String,
    received: std::sync::Arc<std::sync::Mutex<Vec<CapturedHttpRequest>>>,
    stop_tx: Option<std::sync::mpsc::Sender<()>>,
    handle: Option<std::thread::JoinHandle<()>>,
}

const RUN_ENV: &str = "NEMO_RELAY_RUN_S3_TESTS";
const BUCKET_ENV: &str = "NEMO_RELAY_S3_TEST_BUCKET";
const KEY_PREFIX_ENV: &str = "NEMO_RELAY_S3_TEST_KEY_PREFIX";
const HTTP_SERVER_HARD_TIMEOUT: Duration = Duration::from_secs(10);
static PLUGIN_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

impl TestHttpServer {
    fn stop(&mut self) {
        if let Some(stop_tx) = self.stop_tx.take() {
            let _ = stop_tx.send(());
        }
        if let Some(handle) = self.handle.take() {
            handle.join().expect("HTTP server thread should finish");
        }
    }
}

fn env_value_is_truthy(value: Option<&str>) -> bool {
    matches!(
        value.map(str::trim),
        Some(value) if !value.is_empty() && value != "0" && !value.eq_ignore_ascii_case("false")
    )
}

fn run_tests_enabled() -> bool {
    let raw = std::env::var_os(RUN_ENV).map(|value| value.to_string_lossy().into_owned());
    env_value_is_truthy(raw.as_deref())
}

fn read_bucket() -> Option<String> {
    let value = std::env::var(BUCKET_ENV).ok()?;
    if value.trim().is_empty() {
        None
    } else {
        Some(value)
    }
}

fn build_test_key_prefix() -> String {
    let base = std::env::var(KEY_PREFIX_ENV)
        .unwrap_or_else(|_| "nemo-relay-atif-integration/".to_string());
    let trimmed = base.trim_end_matches('/');
    let run_id = Uuid::now_v7();
    if trimmed.is_empty() {
        format!("{run_id}/")
    } else {
        format!("{trimmed}/{run_id}/")
    }
}

fn reset_runtime() {
    let _ = test_close_plugin_host();
    let stack = create_scope_stack();
    set_thread_scope_stack(stack);
    let ctx = global_context();
    let mut state = ctx.write().unwrap();
    *state = NemoRelayContextState::new();
}

fn build_observability_config(bucket: &str, key_prefix: &str) -> PluginConfig {
    let Json::Object(component_config) = json!({
        "version": 4,
        "atif": {
            "enabled": true,
            "filename_template": "trajectory-{session_id}.json",
            "storage": [{
                "type": "s3",
                "bucket": bucket,
                "key_prefix": key_prefix,
            }]
        }
    }) else {
        unreachable!("config builder produced non-object root")
    };
    PluginConfig {
        version: 1,
        components: vec![PluginComponentSpec {
            kind: OBSERVABILITY_PLUGIN_KIND.to_string(),
            enabled: true,
            config: component_config,
        }],
        policy: Default::default(),
    }
}

fn build_http_observability_config(endpoints: &[String]) -> PluginConfig {
    let storage = endpoints
        .iter()
        .map(|endpoint| {
            json!({
                "type": "http",
                "endpoint": endpoint,
                "headers": {"x-static": "static-value"},
                "header_env": {"authorization": "NEMO_RELAY_ATIF_HTTP_TEST_TOKEN"},
                "timeout_millis": 3000
            })
        })
        .collect::<Vec<_>>();
    let Json::Object(component_config) = json!({
        "version": 4,
        "atif": {
            "enabled": true,
            "filename_template": "trajectory-{session_id}.json",
            "storage": storage
        }
    }) else {
        unreachable!("config builder produced non-object root")
    };
    PluginConfig {
        version: 1,
        components: vec![PluginComponentSpec {
            kind: OBSERVABILITY_PLUGIN_KIND.to_string(),
            enabled: true,
            config: component_config,
        }],
        policy: Default::default(),
    }
}

fn read_http_request(stream: &mut std::net::TcpStream) -> CapturedHttpRequest {
    use std::io::Read;

    stream
        .set_read_timeout(Some(Duration::from_secs(2)))
        .expect("set read timeout");
    let mut buffer = Vec::new();
    let mut chunk = [0_u8; 1024];
    let mut expected_len = None;
    loop {
        let read = stream.read(&mut chunk).expect("read HTTP request");
        if read == 0 {
            break;
        }
        buffer.extend_from_slice(&chunk[..read]);
        if expected_len.is_none()
            && let Some(header_end) = buffer.windows(4).position(|window| window == b"\r\n\r\n")
        {
            let header_text = String::from_utf8_lossy(&buffer[..header_end]);
            let content_length = header_text
                .lines()
                .find_map(|line| {
                    let (name, value) = line.split_once(':')?;
                    name.eq_ignore_ascii_case("content-length")
                        .then(|| value.trim().parse::<usize>().ok())
                        .flatten()
                })
                .unwrap_or(0);
            expected_len = Some(header_end + 4 + content_length);
        }
        if let Some(len) = expected_len
            && buffer.len() >= len
        {
            break;
        }
    }

    let header_end = buffer
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .expect("request should contain headers");
    let header_text = String::from_utf8_lossy(&buffer[..header_end]);
    let mut lines = header_text.lines();
    let request_line = lines.next().expect("request line");
    let method = request_line
        .split_whitespace()
        .next()
        .expect("request method")
        .to_string();
    let path = request_line
        .split_whitespace()
        .nth(1)
        .expect("request path")
        .to_string();
    let mut headers = std::collections::HashMap::new();
    for line in lines {
        if let Some((name, value)) = line.split_once(':') {
            headers.insert(name.to_ascii_lowercase(), value.trim().to_string());
        }
    }
    CapturedHttpRequest {
        method,
        path,
        headers,
        body: buffer[header_end + 4..].to_vec(),
    }
}

fn write_http_response(stream: &mut std::net::TcpStream, status: u16) {
    use std::io::Write;

    let reason = match status {
        200 => "OK",
        204 => "No Content",
        500 => "Internal Server Error",
        _ => "OK",
    };
    write!(
        stream,
        "HTTP/1.1 {status} {reason}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n"
    )
    .expect("write HTTP response");
}

fn start_http_server(
    expected_requests: usize,
    statuses: Vec<(&'static str, u16)>,
) -> TestHttpServer {
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind test HTTP server");
    listener.set_nonblocking(true).expect("set nonblocking");
    let base_url = format!("http://{}", listener.local_addr().expect("local addr"));
    let statuses = statuses
        .into_iter()
        .map(|(path, status)| (path.to_string(), status))
        .collect::<std::collections::HashMap<_, _>>();
    let (stop_tx, stop_rx) = std::sync::mpsc::channel::<()>();
    let received = std::sync::Arc::new(std::sync::Mutex::new(Vec::new()));
    let thread_received = std::sync::Arc::clone(&received);
    let handle = std::thread::spawn(move || {
        let deadline = std::time::Instant::now() + HTTP_SERVER_HARD_TIMEOUT;
        loop {
            if thread_received.lock().unwrap().len() >= expected_requests {
                break;
            }
            match stop_rx.try_recv() {
                Ok(()) | Err(std::sync::mpsc::TryRecvError::Disconnected) => break,
                Err(std::sync::mpsc::TryRecvError::Empty) => {}
            }
            if std::time::Instant::now() >= deadline {
                break;
            }
            match listener.accept() {
                Ok((mut stream, _)) => {
                    stream.set_nonblocking(false).expect("set stream blocking");
                    let request = read_http_request(&mut stream);
                    let status = statuses.get(&request.path).copied().unwrap_or(204);
                    write_http_response(&mut stream, status);
                    thread_received.lock().unwrap().push(request);
                }
                Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(10));
                }
                Err(err) => panic!("test HTTP server accept failed: {err}"),
            }
        }
    });

    TestHttpServer {
        base_url,
        received,
        stop_tx: Some(stop_tx),
        handle: Some(handle),
    }
}

fn read_object_with_retries(
    runtime: &tokio::runtime::Runtime,
    store: &dyn ObjectStore,
    key: &str,
) -> Vec<u8> {
    runtime.block_on(async {
        let path = object_store::path::Path::from(key);
        // The dispatcher uploads from a different runtime thread; allow a brief
        // grace window for S3-compatible backends with eventual consistency.
        let deadline = std::time::Instant::now() + Duration::from_secs(10);
        loop {
            match store.get(&path).await {
                Ok(result) => {
                    return result
                        .bytes()
                        .await
                        .expect("uploaded payload should be readable")
                        .to_vec();
                }
                Err(err) if std::time::Instant::now() < deadline => {
                    eprintln!("waiting for upload to settle: {err}");
                    tokio::time::sleep(Duration::from_millis(200)).await;
                }
                Err(err) => panic!("failed to read uploaded ATIF object '{key}': {err}"),
            }
        }
    })
}

fn build_verification_store(bucket: &str) -> (tokio::runtime::Runtime, Box<dyn ObjectStore>) {
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("verification runtime should build");
    let store = object_store::aws::AmazonS3Builder::from_env()
        .with_bucket_name(bucket)
        .build()
        .expect("verification S3 client should build");
    (runtime, Box::new(store))
}

fn cleanup_prefix(runtime: &tokio::runtime::Runtime, store: &dyn ObjectStore, key_prefix: &str) {
    use futures::stream::StreamExt;
    runtime.block_on(async {
        let prefix_path = object_store::path::Path::from(key_prefix.trim_end_matches('/'));
        let mut listing = store.list(Some(&prefix_path));
        while let Some(entry) = listing.next().await {
            match entry {
                Ok(meta) => {
                    if let Err(err) = store.delete(&meta.location).await {
                        eprintln!("cleanup: failed to delete {}: {err}", meta.location);
                    }
                }
                Err(err) => {
                    eprintln!("cleanup: list error: {err}");
                    break;
                }
            }
        }
    });
}

#[test]
fn atif_storage_uploads_trajectory_to_s3() {
    let _guard = PLUGIN_TEST_LOCK.lock().unwrap();
    if !run_tests_enabled() {
        eprintln!(
            "SKIP: set {RUN_ENV} to a truthy value (for example, {RUN_ENV}=1) to run ATIF S3 storage tests"
        );
        return;
    }
    let Some(bucket) = read_bucket() else {
        eprintln!("SKIP: set {BUCKET_ENV} to the destination bucket for ATIF S3 storage tests");
        return;
    };

    let key_prefix = build_test_key_prefix();
    reset_runtime();

    let config = build_observability_config(&bucket, &key_prefix);
    futures::executor::block_on(test_initialize_plugin_host_exact(config))
        .expect("observability plugin should initialize with S3 storage");

    let handle = push_scope(
        PushScopeParams::builder()
            .name("atif-storage-integration")
            .scope_type(ScopeType::Agent)
            .build(),
    )
    .expect("push agent scope");
    let session_id = handle.uuid;
    pop_scope(PopScopeParams::builder().handle_uuid(&handle.uuid).build())
        .expect("pop agent scope");

    test_close_plugin_host().expect("plugin teardown should flush the trajectory");

    let key = format!("{key_prefix}trajectory-{session_id}.json");
    let (runtime, store) = build_verification_store(&bucket);
    let body = read_object_with_retries(&runtime, store.as_ref(), &key);
    let value: Json = serde_json::from_slice(&body).expect("uploaded payload should be JSON");
    assert_eq!(
        value["schema_version"].as_str(),
        Some("ATIF-v1.7"),
        "uploaded artifact should be an ATIF trajectory"
    );
    let expected_session_id = session_id.to_string();
    assert_eq!(
        value["session_id"].as_str(),
        Some(expected_session_id.as_str())
    );

    cleanup_prefix(&runtime, store.as_ref(), &key_prefix);
}

#[test]
fn atif_storage_posts_trajectory_to_http_endpoints() {
    let _guard = PLUGIN_TEST_LOCK.lock().unwrap();
    for include_observed_events in [true, false] {
        assert_atif_http_upload(include_observed_events);
    }
}

fn assert_atif_http_upload(include_observed_events: bool) {
    reset_runtime();
    let mut server = start_http_server(2, vec![("/primary", 204), ("/secondary", 204)]);
    // SAFETY: this uniquely named env var is only touched by this test.
    unsafe {
        std::env::set_var("NEMO_RELAY_ATIF_HTTP_TEST_TOKEN", "Bearer test-token");
    }

    let mut config = build_http_observability_config(&[
        format!("{}/primary", server.base_url),
        format!("{}/secondary", server.base_url),
    ]);
    config.components[0].config.get_mut("atif").unwrap()["include_observed_events"] =
        json!(include_observed_events);
    futures::executor::block_on(test_initialize_plugin_host_exact(config))
        .expect("observability plugin should initialize with HTTP storage");

    let handle = push_scope(
        PushScopeParams::builder()
            .name("atif-http-storage-integration")
            .scope_type(ScopeType::Agent)
            .build(),
    )
    .expect("push agent scope");
    let session_id = handle.uuid;
    pop_scope(PopScopeParams::builder().handle_uuid(&handle.uuid).build())
        .expect("pop agent scope");
    flush_subscribers().expect("HTTP upload subscriber should flush");

    test_close_plugin_host().expect("plugin teardown should succeed after HTTP uploads");
    server.stop();
    // SAFETY: cleanup of test-only env var.
    unsafe {
        std::env::remove_var("NEMO_RELAY_ATIF_HTTP_TEST_TOKEN");
    }

    let requests = server.received.lock().unwrap();
    assert_eq!(requests.len(), 2);
    let mut paths = requests
        .iter()
        .map(|request| request.path.as_str())
        .collect::<Vec<_>>();
    paths.sort_unstable();
    assert_eq!(paths, vec!["/primary", "/secondary"]);
    for request in requests.iter() {
        assert_eq!(request.method, "POST");
        assert_eq!(
            request.headers.get("content-type").map(String::as_str),
            Some("application/json")
        );
        assert_eq!(
            request
                .headers
                .get("x-nemo-relay-atif-filename")
                .map(String::as_str),
            Some(format!("trajectory-{session_id}.json").as_str())
        );
        assert_eq!(
            request
                .headers
                .get("x-nemo-relay-atif-session-id")
                .map(String::as_str),
            Some(session_id.to_string().as_str())
        );
        assert_eq!(
            request.headers.get("authorization").map(String::as_str),
            Some("Bearer test-token")
        );
        assert_eq!(
            request.headers.get("x-static").map(String::as_str),
            Some("static-value")
        );
        let value: Json = serde_json::from_slice(&request.body).expect("HTTP body should be JSON");
        assert_eq!(request.body, serde_json::to_vec(&value).unwrap());
        assert_eq!(
            value["extra"].get("observed_events").is_some(),
            include_observed_events
        );
        assert_eq!(value["schema_version"].as_str(), Some("ATIF-v1.7"));
        assert_eq!(
            value["session_id"].as_str(),
            Some(session_id.to_string().as_str())
        );
    }
}

#[test]
fn atif_storage_http_non_2xx_retries_on_the_next_trajectory() {
    let _guard = PLUGIN_TEST_LOCK.lock().unwrap();
    reset_runtime();
    let recovery_directory = tempfile::tempdir().expect("create recovery directory");
    let mut server = start_http_server(2, vec![("/fail", 500)]);
    // SAFETY: this uniquely named env var is only touched by this test.
    unsafe {
        std::env::set_var("NEMO_RELAY_ATIF_HTTP_TEST_TOKEN", "Bearer test-token");
    }

    let mut config = build_http_observability_config(&[format!("{}/fail", server.base_url)]);
    config.components[0].config["atif"]
        .as_object_mut()
        .expect("ATIF config should be an object")
        .insert("output_directory".into(), json!(recovery_directory.path()));
    futures::executor::block_on(test_initialize_plugin_host_exact(config))
        .expect("observability plugin should initialize with HTTP storage");

    let handle = push_scope(
        PushScopeParams::builder()
            .name("atif-http-storage-failure")
            .scope_type(ScopeType::Agent)
            .build(),
    )
    .expect("push agent scope");
    pop_scope(PopScopeParams::builder().handle_uuid(&handle.uuid).build())
        .expect("pop agent scope");
    flush_subscribers().expect("HTTP upload subscriber should flush");

    let second = push_scope(
        PushScopeParams::builder()
            .name("atif-http-storage-after-failure")
            .scope_type(ScopeType::Agent)
            .build(),
    )
    .expect("push second agent scope");
    pop_scope(PopScopeParams::builder().handle_uuid(&second.uuid).build())
        .expect("pop second agent scope");
    flush_subscribers().expect("HTTP upload subscriber should flush after failure");

    let report = test_plugin_host_report().expect("active plugin report should remain readable");
    let diagnostic = report
        .runtime_diagnostics
        .iter()
        .find(|diagnostic| diagnostic.code == "atif.remote_delivery_failed")
        .expect("failed uploads should be visible before teardown");
    assert_eq!(diagnostic.field.as_deref(), Some("storage[0]"));
    assert_eq!(diagnostic.count, 2);

    server.stop();
    {
        let requests = server.received.lock().unwrap();
        assert_eq!(requests.len(), 2);
        assert!(
            requests
                .iter()
                .all(|request| request.method == "POST" && request.path == "/fail")
        );
        let request_session_ids = requests
            .iter()
            .map(|request| {
                request
                    .headers
                    .get("x-nemo-relay-atif-session-id")
                    .expect("ATIF HTTP requests should identify their trajectory")
                    .clone()
            })
            .collect::<Vec<_>>();
        assert!(request_session_ids.contains(&handle.uuid.to_string()));
        assert!(request_session_ids.contains(&second.uuid.to_string()));
    }
    let teardown =
        test_close_plugin_host().expect_err("plugin teardown should report failed uploads");
    assert!(
        teardown.to_string().contains("atif.remote_delivery_failed"),
        "teardown should identify the failed remote destination: {teardown}"
    );
    assert!(
        !teardown.to_string().contains("could not be removed"),
        "delivery failure should not imply a leaked registration: {teardown}"
    );
    assert!(
        test_plugin_host_report().is_some(),
        "failed cleanup should retain the test-host report for diagnosis"
    );
    test_close_plugin_host().expect("inactive test-host activation should clear on retry");
    assert!(test_plugin_host_report().is_none());
    // SAFETY: cleanup of test-only env var.
    unsafe {
        std::env::remove_var("NEMO_RELAY_ATIF_HTTP_TEST_TOKEN");
    }

    reset_runtime();
}

#[test]
fn slow_atif_http_upload_does_not_hold_the_dispatcher_but_flush_waits_for_it() {
    let _guard = PLUGIN_TEST_LOCK.lock().unwrap();
    reset_runtime();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind slow receiver");
    let endpoint = format!("http://{}/atif", listener.local_addr().unwrap());
    let received = std::sync::Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let server_received = std::sync::Arc::clone(&received);
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept upload");
        let _ = read_http_request(&mut stream);
        // The timeout lets a regression fail its assertions instead of hanging the test.
        let _ = release_rx.recv_timeout(Duration::from_secs(30));
        server_received.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        write_http_response(&mut stream, 200);
    });
    // SAFETY: this uniquely named env var is only touched by this module under the test lock.
    unsafe {
        std::env::set_var("NEMO_RELAY_ATIF_HTTP_TEST_TOKEN", "Bearer test-token");
    }
    let mut config = build_http_observability_config(&[endpoint]);
    // Outlast the receiver's held response so a slow runner can't time out the upload.
    config.components[0].config["atif"]["storage"][0]["timeout_millis"] = json!(60_000);
    futures::executor::block_on(test_initialize_plugin_host_exact(config))
        .expect("observability plugin should initialize with HTTP storage");

    let (seen_tx, seen_rx) = std::sync::mpsc::channel();
    let seen_tx = std::sync::Mutex::new(seen_tx);
    nemo_relay_runtime::api::subscriber::register_subscriber(
        "after-slow-upload",
        std::sync::Arc::new(move |event: &nemo_relay_types::api::event::Event| {
            if event.name() == "after-slow-upload" {
                let _ = seen_tx.lock().unwrap().send(());
            }
        }),
    )
    .expect("register probe subscriber");

    let trajectory = push_scope(
        PushScopeParams::builder()
            .name("slow-upload")
            .scope_type(ScopeType::Agent)
            .build(),
    )
    .expect("push agent scope");
    let delivery = pop_scope_with_subscriber_delivery(
        PopScopeParams::builder()
            .handle_uuid(&trajectory.uuid)
            .build(),
    )
    .expect("pop agent scope");
    futures::executor::block_on(delivery.wait()).expect("delivery receipt should complete");
    assert_eq!(
        received.load(std::sync::atomic::Ordering::SeqCst),
        0,
        "a hook's delivery receipt must not wait for the upload"
    );
    let later = push_scope(
        PushScopeParams::builder()
            .name("after-slow-upload")
            .scope_type(ScopeType::Custom)
            .build(),
    )
    .expect("push later scope");

    seen_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("a later event should not wait for the slow upload");
    assert_eq!(received.load(std::sync::atomic::Ordering::SeqCst), 0);

    let (started_tx, started_rx) = std::sync::mpsc::channel();
    let (flushed_tx, flushed_rx) = std::sync::mpsc::channel();
    let flush = std::thread::spawn(move || {
        flush_subscribers_with_started_signal(started_tx)
            .expect("flush should wait for the upload");
        let _ = flushed_tx.send(());
    });
    started_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("flush should be queued");
    assert!(
        flushed_rx.recv_timeout(Duration::from_millis(300)).is_err(),
        "flush_subscribers must not return before the upload finishes"
    );
    release_tx.send(()).expect("release the upload response");
    flushed_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("flush should finish once the upload does");
    flush.join().expect("flush thread should finish");
    assert_eq!(received.load(std::sync::atomic::Ordering::SeqCst), 1);

    pop_scope(PopScopeParams::builder().handle_uuid(&later.uuid).build()).expect("pop later scope");
    server.join().expect("slow receiver should finish");
    nemo_relay_runtime::api::subscriber::deregister_subscriber("after-slow-upload")
        .expect("deregister probe subscriber");
    test_close_plugin_host().expect("plugin teardown should succeed");
    // SAFETY: cleanup of test-only env var.
    unsafe {
        std::env::remove_var("NEMO_RELAY_ATIF_HTTP_TEST_TOKEN");
    }
    reset_runtime();
}

#[test]
fn plugin_teardown_waits_for_a_held_atif_http_upload() {
    let _guard = PLUGIN_TEST_LOCK.lock().unwrap();
    reset_runtime();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let (accepted_tx, accepted_rx) = std::sync::mpsc::channel::<()>();
    let listener = std::net::TcpListener::bind("127.0.0.1:0").expect("bind slow receiver");
    let endpoint = format!("http://{}/atif", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().expect("accept upload");
        let _ = read_http_request(&mut stream);
        let _ = accepted_tx.send(());
        let _ = release_rx.recv_timeout(Duration::from_secs(30));
        write_http_response(&mut stream, 200);
    });
    // SAFETY: this uniquely named env var is only touched by this module under the test lock.
    unsafe {
        std::env::set_var("NEMO_RELAY_ATIF_HTTP_TEST_TOKEN", "Bearer test-token");
    }
    let mut config = build_http_observability_config(&[endpoint]);
    config.components[0].config["atif"]["storage"][0]["timeout_millis"] = json!(60_000);
    futures::executor::block_on(test_initialize_plugin_host_exact(config))
        .expect("observability plugin should initialize with HTTP storage");

    let trajectory = push_scope(
        PushScopeParams::builder()
            .name("held-upload")
            .scope_type(ScopeType::Agent)
            .build(),
    )
    .expect("push agent scope");
    pop_scope(
        PopScopeParams::builder()
            .handle_uuid(&trajectory.uuid)
            .build(),
    )
    .expect("pop agent scope");
    accepted_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("the upload should start without a flush");

    let (closed_tx, closed_rx) = std::sync::mpsc::channel();
    let close = std::thread::spawn(move || {
        test_close_plugin_host().expect("plugin teardown should succeed");
        let _ = closed_tx.send(());
    });
    assert!(
        closed_rx.recv_timeout(Duration::from_millis(300)).is_err(),
        "plugin teardown must not finish before the upload does"
    );
    release_tx.send(()).expect("release the upload response");
    closed_rx
        .recv_timeout(Duration::from_secs(10))
        .expect("plugin teardown should finish once the upload does");
    close.join().expect("teardown thread should finish");
    server.join().expect("slow receiver should finish");
    // SAFETY: cleanup of test-only env var.
    unsafe {
        std::env::remove_var("NEMO_RELAY_ATIF_HTTP_TEST_TOKEN");
    }
    reset_runtime();
}

#[test]
fn failed_atif_http_upload_writes_its_recovery_copy_from_the_queue() {
    let _guard = PLUGIN_TEST_LOCK.lock().unwrap();
    reset_runtime();
    let recovery_directory = tempfile::tempdir().expect("create recovery directory");
    let mut server = start_http_server(2, vec![("/private-failure", 503)]);
    // SAFETY: this uniquely named env var is only touched by this module under the test lock.
    unsafe {
        std::env::set_var("NEMO_RELAY_ATIF_HTTP_TEST_TOKEN", "Bearer test-token");
    }
    let mut config =
        build_http_observability_config(&[format!("{}/private-failure", server.base_url)]);
    config.components[0].config["atif"]
        .as_object_mut()
        .expect("ATIF config should be an object")
        .insert("output_directory".into(), json!(recovery_directory.path()));
    use nemo_relay_diagnostics::{DiagnosticQuery, Diagnostics, DiagnosticsSettings};
    use nemo_relay_observability::{
        header_file::PlaintextPolicy, plugin::register_atif_dispatcher,
    };
    use nemo_relay_plugin_host::{HostPluginRegistrationContext, rollback_registrations};

    let diagnostics = Diagnostics::from_settings(
        Diagnostics::default().source().clone(),
        DiagnosticsSettings {
            enabled: true,
            ..Default::default()
        },
    )
    .unwrap();
    let mut context = HostPluginRegistrationContext::with_diagnostics(&diagnostics);
    register_atif_dispatcher(
        serde_json::from_value(config.components[0].config["atif"].clone()).unwrap(),
        &PlaintextPolicy::LoopbackOnly,
        &mut context,
        &crate::observability_runtime::runtime_host(),
    )
    .expect("observability plugin should initialize with HTTP storage");

    let trajectory = push_scope(
        PushScopeParams::builder()
            .name("failed-upload")
            .scope_type(ScopeType::Agent)
            .build(),
    )
    .expect("push agent scope");
    pop_scope(
        PopScopeParams::builder()
            .handle_uuid(&trajectory.uuid)
            .build(),
    )
    .expect("pop agent scope");
    flush_subscribers().expect("flush should wait for the failed upload");

    let files = std::fs::read_dir(recovery_directory.path())
        .expect("read recovery directory")
        .count();
    assert_eq!(files, 1, "a failed upload should leave one recovery copy");
    let query = DiagnosticQuery {
        component_key: Some("observability.atif.delivery".into()),
        ..Default::default()
    };
    let snapshot = || diagnostics.snapshot(&query).unwrap().to_snapshot().unwrap();
    let page = snapshot();
    assert_eq!(page.events.len(), 1);
    assert_eq!(page.events[0].code(), "exporter_delivery.upload_failed");
    assert_eq!(
        page.events[0].classification.failure_class(),
        Some("unavailable")
    );
    assert_eq!(page.events[0].count.get(), 1);
    let json = serde_json::to_string(&page).unwrap();
    for secret in [
        "private-failure",
        "Bearer test-token",
        "127.0.0.1",
        &trajectory.uuid.to_string(),
    ] {
        assert!(!json.contains(secret));
    }
    let blocked = push_scope(
        PushScopeParams::builder()
            .name("failed-recovery")
            .scope_type(ScopeType::Agent)
            .build(),
    )
    .unwrap();
    let fallback = recovery_directory
        .path()
        .join(format!("trajectory-{}.json", blocked.uuid));
    std::fs::create_dir(&fallback).unwrap();
    pop_scope(PopScopeParams::builder().handle_uuid(&blocked.uuid).build()).unwrap();
    flush_subscribers().unwrap();
    server.stop();

    let page = snapshot();
    assert_eq!(page.events.len(), 3);
    let upload_failures: Vec<_> = page
        .events
        .iter()
        .filter(|event| event.code() == "exporter_delivery.upload_failed")
        .collect();
    assert_eq!(upload_failures.len(), 2);
    assert!(upload_failures.iter().all(|event| event.count.get() == 1
        && event.classification.failure_class() == Some("unavailable")));
    let fallback_failure = page
        .events
        .iter()
        .find(|event| event.code() == "exporter_delivery.fallback_write_failed")
        .unwrap();
    assert_eq!(fallback_failure.count.get(), 1);
    assert!(
        fallback.is_dir(),
        "the conflicting directory must be preserved"
    );
    assert!(
        !serde_json::to_string(&page)
            .unwrap()
            .contains(&blocked.uuid.to_string())
    );

    let mut registrations = context.into_registrations();
    rollback_registrations(&mut registrations);
    let page = snapshot();
    assert_eq!(page.events.len(), 3);
    assert!(page.components[0].closed_at.is_some());
    // SAFETY: cleanup of test-only env var.
    unsafe {
        std::env::remove_var("NEMO_RELAY_ATIF_HTTP_TEST_TOKEN");
    }
    reset_runtime();
}

#[test]
fn idle_atif_delivery_worker_releases_the_closed_scope() {
    let _guard = PLUGIN_TEST_LOCK.lock().unwrap();
    reset_runtime();
    let mut server = start_http_server(1, vec![("/atif", 200)]);
    // SAFETY: this uniquely named env var is only touched by this module under the test lock.
    unsafe {
        std::env::set_var("NEMO_RELAY_ATIF_HTTP_TEST_TOKEN", "Bearer test-token");
    }
    let config = build_http_observability_config(&[format!("{}/atif", server.base_url)]);
    futures::executor::block_on(test_initialize_plugin_host_exact(config))
        .expect("observability plugin should initialize with HTTP storage");

    // Publications carry a snapshot of the scope stack, which clones scope-local
    // subscribers, so this marker lives for as long as anything holds that snapshot.
    let marker = std::sync::Arc::new(());
    let released = std::sync::Arc::downgrade(&marker);
    // The session thread owns the live stack and ends before the check.
    std::thread::spawn(move || {
        set_thread_scope_stack(create_scope_stack());
        let trajectory = push_scope(
            PushScopeParams::builder()
                .name("closed-session")
                .scope_type(ScopeType::Agent)
                .build(),
        )
        .expect("push agent scope");
        nemo_relay_runtime::api::subscriber::scope_register_subscriber(
            &trajectory.uuid,
            "retention-marker",
            std::sync::Arc::new(move |_event: &_| {
                let _ = &marker;
            }),
        )
        .expect("register scope subscriber");
        pop_scope(
            PopScopeParams::builder()
                .handle_uuid(&trajectory.uuid)
                .build(),
        )
        .expect("pop agent scope");
        flush_subscribers().expect("flush should wait for the upload");
    })
    .join()
    .expect("session thread should finish");

    let deadline = std::time::Instant::now() + Duration::from_secs(5);
    while released.strong_count() > 0 && std::time::Instant::now() < deadline {
        std::thread::sleep(Duration::from_millis(10));
    }
    let retained = released.strong_count();
    server.stop();
    let uploads = server.received.lock().unwrap().len();
    let _ = test_close_plugin_host();
    let _ = test_close_plugin_host();
    // SAFETY: cleanup of test-only env var.
    unsafe {
        std::env::remove_var("NEMO_RELAY_ATIF_HTTP_TEST_TOKEN");
    }
    reset_runtime();
    assert_eq!(
        uploads, 1,
        "the upload should have run on the delivery worker"
    );
    assert_eq!(
        retained, 0,
        "the idle delivery worker must not retain a closed session's scope"
    );
}

#[test]
fn s3_test_env_truthy_parsing() {
    assert!(!env_value_is_truthy(None));
    assert!(!env_value_is_truthy(Some("")));
    assert!(!env_value_is_truthy(Some("   ")));
    assert!(!env_value_is_truthy(Some("0")));
    assert!(!env_value_is_truthy(Some(" false ")));
    assert!(!env_value_is_truthy(Some("FALSE")));
    assert!(env_value_is_truthy(Some("1")));
    assert!(env_value_is_truthy(Some("true")));
    assert!(env_value_is_truthy(Some("yes")));
}

#[test]
fn atif_destination_render_and_local_write_failures_have_distinct_evidence() {
    use nemo_relay_diagnostics::{DiagnosticQuery, Diagnostics, DiagnosticsSettings};
    use nemo_relay_observability::{
        header_file::PlaintextPolicy,
        plugin::{AtifSectionConfig, register_atif_dispatcher},
    };
    use nemo_relay_plugin_host::{HostPluginRegistrationContext, rollback_registrations};

    let _guard = PLUGIN_TEST_LOCK.lock().unwrap();
    reset_runtime();
    let directory = tempfile::tempdir().unwrap();
    let diagnostics = Diagnostics::from_settings(
        Diagnostics::default().source().clone(),
        DiagnosticsSettings {
            enabled: true,
            ..Default::default()
        },
    )
    .unwrap();
    let mut context = HostPluginRegistrationContext::with_diagnostics(&diagnostics);
    register_atif_dispatcher(
        AtifSectionConfig {
            enabled: true,
            output_directory: Some(directory.path().to_path_buf()),
            filename_template: "{metadata.private_selector}-{session_id}.json".into(),
            ..Default::default()
        },
        &PlaintextPolicy::LoopbackOnly,
        &mut context,
        &crate::observability_runtime::runtime_host(),
    )
    .unwrap();

    let missing = push_scope(
        PushScopeParams::builder()
            .name("missing-destination")
            .scope_type(ScopeType::Agent)
            .build(),
    )
    .unwrap();
    pop_scope(PopScopeParams::builder().handle_uuid(&missing.uuid).build()).unwrap();
    let blocked = push_scope(
        PushScopeParams::builder()
            .name("blocked-destination")
            .scope_type(ScopeType::Agent)
            .metadata(json!({"private_selector": "private_prefix"}))
            .build(),
    )
    .unwrap();
    let blocked_path = directory
        .path()
        .join(format!("private_prefix-{}.json", blocked.uuid));
    std::fs::create_dir(&blocked_path).unwrap();
    pop_scope(PopScopeParams::builder().handle_uuid(&blocked.uuid).build()).unwrap();
    flush_subscribers().unwrap();
    rollback_registrations(&mut context.into_registrations());

    let query = DiagnosticQuery {
        component_key: Some("observability.atif.delivery".into()),
        ..Default::default()
    };
    let snapshot = diagnostics.snapshot(&query).unwrap().to_snapshot().unwrap();
    assert_eq!(snapshot.events.len(), 2);
    let render = snapshot
        .events
        .iter()
        .find(|event| event.code() == "exporter_delivery.destination_render_failed")
        .unwrap();
    let write = snapshot
        .events
        .iter()
        .find(|event| event.code() == "exporter_delivery.file_write_failed")
        .unwrap();
    assert_eq!(
        render.classification.failure_class(),
        Some("execution_failed")
    );
    assert_eq!(render.count.get(), 1);
    assert_eq!(write.count.get(), 1);
    assert!(blocked_path.is_dir());
    assert!(
        !serde_json::to_string(&snapshot)
            .unwrap()
            .contains("private_")
    );
    assert!(snapshot.components[0].closed_at.is_some());
    reset_runtime();
}
