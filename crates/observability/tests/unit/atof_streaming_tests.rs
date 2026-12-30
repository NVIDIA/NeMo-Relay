// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! ATOF transport and delivery tests.

use super::*;
use futures_util::StreamExt;
use nemo_relay_types::api::event::{BaseEvent, Event, MarkEvent};
use serde_json::json;
use std::fs;
use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::Arc;
use std::sync::Mutex;
use std::time::{SystemTime, UNIX_EPOCH};
use tokio_tungstenite::tungstenite::handshake::server::{
    Request as WebSocketRequest, Response as WebSocketResponse,
};
use uuid::Uuid;

fn enable_operational_logs() {
    log::set_max_level(log::LevelFilter::Info);
}

fn temp_dir(prefix: &str) -> PathBuf {
    let id = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let path = std::env::temp_dir().join(format!("nemo-relay-{prefix}-{id}"));
    fs::create_dir_all(&path).unwrap();
    path.canonicalize().unwrap()
}

fn make_mark_event(name: &str) -> Event {
    Event::Mark(MarkEvent::new(
        BaseEvent::builder()
            .uuid(Uuid::now_v7())
            .name(name)
            .data(json!({"step": 1}))
            .build(),
        None,
        None,
    ))
}

fn read_http_request(stream: &mut std::net::TcpStream) -> String {
    read_http_request_parts(stream).1
}

fn read_http_request_parts(stream: &mut std::net::TcpStream) -> (String, String) {
    let mut data = Vec::new();
    let mut buf = [0_u8; 1];
    while !data.ends_with(b"\r\n\r\n") {
        stream.read_exact(&mut buf).unwrap();
        data.push(buf[0]);
    }
    let headers = String::from_utf8_lossy(&data).to_string();
    if let Some(length) = headers
        .lines()
        .find_map(|line| {
            line.split_once(':').and_then(|(name, value)| {
                name.eq_ignore_ascii_case("content-length")
                    .then_some(value.trim())
            })
        })
        .and_then(|value| value.trim().parse::<usize>().ok())
    {
        let mut body = vec![0_u8; length];
        stream.read_exact(&mut body).unwrap();
        return (headers, String::from_utf8(body).unwrap());
    }
    if headers
        .lines()
        .any(|line| line.eq_ignore_ascii_case("Transfer-Encoding: chunked"))
    {
        let mut body = Vec::new();
        loop {
            let mut size_line = Vec::new();
            loop {
                stream.read_exact(&mut buf).unwrap();
                size_line.push(buf[0]);
                if size_line.ends_with(b"\r\n") {
                    break;
                }
            }
            let size_text = String::from_utf8_lossy(&size_line);
            let size = usize::from_str_radix(size_text.trim(), 16).unwrap();
            if size == 0 {
                let mut trailer = [0_u8; 2];
                stream.read_exact(&mut trailer).unwrap();
                break;
            }
            let mut chunk = vec![0_u8; size];
            stream.read_exact(&mut chunk).unwrap();
            body.extend(chunk);
            let mut crlf = [0_u8; 2];
            stream.read_exact(&mut crlf).unwrap();
        }
        return (headers, String::from_utf8(body).unwrap());
    }
    (headers, String::new())
}

fn start_http_capture_server(expected_requests: usize) -> (String, Arc<Mutex<Vec<String>>>) {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let captures = Arc::new(Mutex::new(Vec::new()));
    let thread_captures = Arc::clone(&captures);
    std::thread::spawn(move || {
        for _ in 0..expected_requests {
            let (mut stream, _) = listener.accept().unwrap();
            let request_captures = Arc::clone(&thread_captures);
            std::thread::spawn(move || {
                let body = read_http_request(&mut stream);
                request_captures.lock().unwrap().push(body);
                stream
                    .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                    .unwrap();
            });
        }
    });
    (url, captures)
}

fn wait_for_captures(captures: &Arc<Mutex<Vec<String>>>, expected: usize) -> Vec<String> {
    for _ in 0..100 {
        let snapshot = captures.lock().unwrap().clone();
        if snapshot.len() >= expected {
            return snapshot;
        }
        std::thread::sleep(std::time::Duration::from_millis(20));
    }
    captures.lock().unwrap().clone()
}

fn start_websocket_capture_server(
    listener: TcpListener,
    captures: Arc<Mutex<Vec<String>>>,
    expected_messages: usize,
) {
    std::thread::spawn(move || {
        let runtime = tokio::runtime::Runtime::new().unwrap();
        runtime.block_on(async move {
            let listener = tokio::net::TcpListener::from_std(listener).unwrap();
            loop {
                let (stream, _) = listener.accept().await.unwrap();
                let Ok(mut websocket) = tokio_tungstenite::accept_async(stream).await else {
                    continue;
                };
                while let Some(message) = websocket.next().await {
                    let Ok(message) = message else {
                        break;
                    };
                    if message.is_text() {
                        captures
                            .lock()
                            .unwrap()
                            .push(message.into_text().unwrap().to_string());
                        if captures.lock().unwrap().len() >= expected_messages {
                            return;
                        }
                    }
                }
            }
        });
    });
}

fn validate_endpoint_config(config: AtofEndpointConfig) -> Result<ActivatedAtofEndpoint> {
    super::validate_endpoint_config(config, &PlaintextPolicy::LoopbackOnly)
}

fn test_endpoint_diagnostics(
    transport: AtofEndpointTransport,
) -> (EndpointDiagnostics, ExporterRuntimeDiagnosticsRecorder) {
    let recorder = ExporterRuntimeDiagnosticsRecorder::new(None)
        .with_host(crate::test_support::detached_host());
    let diagnostics = EndpointDiagnostics {
        recorder: recorder.clone(),
        transport,
        origin: "http://127.0.0.1:0".to_string(),
    };
    (diagnostics, recorder)
}

fn diagnostic_count(recorder: &ExporterRuntimeDiagnosticsRecorder, code: &str) -> u64 {
    recorder
        .snapshot()
        .get(code)
        .map_or(0, |diagnostic| diagnostic.count)
}

fn diagnostic_message(recorder: &ExporterRuntimeDiagnosticsRecorder, code: &str) -> String {
    recorder
        .snapshot()
        .get(code)
        .unwrap_or_else(|| panic!("diagnostic {code} was not recorded"))
        .message
        .clone()
}

#[test]
fn endpoint_field_name_policy_replaces_dots_recursively() {
    let config =
        AtofEndpointConfig::new("http://127.0.0.1:9/events", AtofEndpointTransport::HttpPost)
            .with_field_name_policy(AtofEndpointFieldNamePolicy::ReplaceDots);
    let transformed = endpoint_event_json(
        &config,
        json!({
            "kind": "scope",
            "metadata": {
                "otel_status_code": "existing",
                "otel.status_code": "OK",
                "nested": [{"a.b": true}]
            }
        })
        .to_string(),
    );
    let value: Json = serde_json::from_str(&transformed).unwrap();
    assert_eq!(value["metadata"]["otel_status_code"], json!("OK"));
    assert_eq!(value["metadata"]["otel_status_code_2"], json!("existing"));
    assert_eq!(value["metadata"]["nested"][0]["a_b"], json!(true));
}

#[test]
fn endpoint_field_name_policy_preserves_raw_json_and_falls_back_for_invalid_json() {
    let preserve =
        AtofEndpointConfig::new("http://127.0.0.1:9/events", AtofEndpointTransport::HttpPost);
    let raw = "{\"metadata\":{\"otel.status_code\":\"OK\"}}";
    assert_eq!(endpoint_event_json(&preserve, raw.into()), raw);

    let replace =
        AtofEndpointConfig::new("http://127.0.0.1:9/events", AtofEndpointTransport::HttpPost)
            .with_field_name_policy(AtofEndpointFieldNamePolicy::ReplaceDots);
    assert_eq!(endpoint_event_json(&replace, "not-json".into()), "not-json");
}

#[test]
fn endpoint_http_helper_edges_are_safe() {
    assert_eq!(
        AtofEndpointFieldNamePolicy::parse("unknown"),
        None,
        "unknown field name policies should be rejected"
    );
}

#[test]
fn streaming_sink_receives_raw_atof_events() {
    enable_operational_logs();
    let dir = temp_dir("atof-streaming-http");
    let (url, captures) = start_http_capture_server(3);
    let exporter = AtofExporter::new(
        AtofExporterConfig::new()
            .with_output_directory(&dir)
            .with_filename("events.jsonl")
            .with_endpoint(AtofEndpointConfig::new(
                url.clone(),
                AtofEndpointTransport::HttpPost,
            )),
    )
    .map(|exporter| exporter.with_host(crate::test_support::detached_host()))
    .unwrap();
    let subscriber = exporter.subscriber();

    subscriber(&make_mark_event("first"));
    subscriber(&make_mark_event("second"));
    exporter.force_flush().unwrap();
    subscriber(&make_mark_event("after-flush"));
    exporter.shutdown().unwrap();

    assert_eq!(exporter.path(), None);
    let bodies = wait_for_captures(&captures, 3);
    assert_eq!(bodies.len(), 3, "captured bodies: {bodies:?}");
    let all_streamed = bodies.join("");
    assert!(all_streamed.contains("\"name\":\"first\""));
    assert!(all_streamed.contains("\"name\":\"second\""));
    assert!(all_streamed.contains("\"name\":\"after-flush\""));
    assert_eq!(
        all_streamed
            .lines()
            .filter(|line| line.contains("\"kind\":\"mark\""))
            .count(),
        3,
        "three HTTP POST records plus three NDJSON records: {bodies:?}"
    );
}

#[test]
fn websocket_endpoint_receives_fifo_json_text_events() {
    enable_operational_logs();
    let dir = temp_dir("atof-streaming-websocket");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let url = format!("ws://{}", listener.local_addr().unwrap());
    let captures = Arc::new(Mutex::new(Vec::new()));
    start_websocket_capture_server(listener, Arc::clone(&captures), 2);

    let exporter = AtofExporter::new(
        AtofExporterConfig::new()
            .with_output_directory(&dir)
            .with_filename("events.jsonl")
            .with_endpoint(AtofEndpointConfig::new(
                url,
                AtofEndpointTransport::Websocket,
            )),
    )
    .map(|exporter| exporter.with_host(crate::test_support::detached_host()))
    .unwrap();
    let subscriber = exporter.subscriber();

    subscriber(&make_mark_event("first"));
    subscriber(&make_mark_event("second"));
    exporter.force_flush().unwrap();

    let messages = wait_for_captures(&captures, 2);
    assert_eq!(messages.len(), 2);
    assert!(messages[0].contains("\"name\":\"first\""));
    assert!(messages[1].contains("\"name\":\"second\""));
}

#[test]
fn websocket_flush_drains_events_queued_before_reconnect() {
    enable_operational_logs();
    let dir = temp_dir("atof-streaming-websocket-reconnect");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let local_addr = listener.local_addr().unwrap();
    drop(listener);

    let exporter = AtofExporter::new(
        AtofExporterConfig::new()
            .with_output_directory(&dir)
            .with_filename("events.jsonl")
            .with_endpoint(
                AtofEndpointConfig::new(
                    format!("ws://{local_addr}"),
                    AtofEndpointTransport::Websocket,
                )
                .with_timeout_millis(1_000),
            ),
    )
    .map(|exporter| exporter.with_host(crate::test_support::detached_host()))
    .unwrap();
    let subscriber = exporter.subscriber();

    subscriber(&make_mark_event("first"));
    subscriber(&make_mark_event("second"));
    std::thread::sleep(std::time::Duration::from_millis(300));

    let listener = TcpListener::bind(local_addr).unwrap();
    listener.set_nonblocking(true).unwrap();
    let captures = Arc::new(Mutex::new(Vec::new()));
    start_websocket_capture_server(listener, Arc::clone(&captures), 2);

    exporter.force_flush().unwrap();

    let messages = wait_for_captures(&captures, 2);
    assert_eq!(messages.len(), 2);
    assert!(messages[0].contains("\"name\":\"first\""));
    assert!(messages[1].contains("\"name\":\"second\""));
    exporter.shutdown().unwrap();
}

#[test]
fn invalid_endpoint_config_errors_cleanly() {
    let dir = temp_dir("atof-invalid-endpoint");

    let error = match AtofExporter::new(
        AtofExporterConfig::new()
            .with_output_directory(&dir)
            .with_filename("events.jsonl")
            .with_endpoint(AtofEndpointConfig::new(
                "not a url",
                AtofEndpointTransport::HttpPost,
            )),
    )
    .map(|exporter| exporter.with_host(crate::test_support::detached_host()))
    {
        Ok(_) => panic!("expected invalid endpoint config error"),
        Err(error) => error,
    };

    match error {
        AtofExporterError::InvalidEndpoint(message) => {
            assert!(message.contains("endpoints[0]"));
        }
        other => panic!("unexpected error: {other}"),
    }
}

#[test]
fn invalid_endpoint_scheme_errors_cleanly() {
    let dir = temp_dir("atof-invalid-endpoint-scheme");

    let cases = [
        (
            AtofEndpointTransport::HttpPost,
            "ws://localhost:8080/events",
            "http_post",
            "ws",
        ),
        (
            AtofEndpointTransport::Ndjson,
            "ws://localhost:8080/events",
            "ndjson",
            "ws",
        ),
        (
            AtofEndpointTransport::Websocket,
            "http://localhost:8080/events",
            "websocket",
            "http",
        ),
    ];

    for (transport, url, transport_name, scheme) in cases {
        let error = match AtofExporter::new(
            AtofExporterConfig::new()
                .with_output_directory(&dir)
                .with_filename(format!("{transport_name}.jsonl"))
                .with_endpoint(AtofEndpointConfig::new(url, transport)),
        )
        .map(|exporter| exporter.with_host(crate::test_support::detached_host()))
        {
            Ok(_) => panic!("expected invalid endpoint scheme error"),
            Err(error) => error,
        };

        match error {
            AtofExporterError::InvalidEndpoint(message) => {
                assert!(message.contains("endpoints[0]"));
                assert!(message.contains(transport_name));
                assert!(message.contains(scheme));
            }
            other => panic!("unexpected error: {other}"),
        }
    }
}

#[test]
fn plaintext_stream_headers_require_a_listed_host_or_allow_insecure() {
    let listed = PlaintextPolicy::from_hosts(&["release-api".to_string()]).unwrap();
    for (url, transport) in [
        (
            "http://release-api:8080/events",
            AtofEndpointTransport::HttpPost,
        ),
        (
            "ws://release-api:8080/events",
            AtofEndpointTransport::Websocket,
        ),
    ] {
        let config =
            || AtofStreamSinkConfig::new(url, transport).with_header("authorization", "Bearer t");
        assert!(validate_endpoint_config(config()).is_err(), "{url}");
        assert!(
            super::validate_endpoint_config(config(), &listed).is_ok(),
            "{url}"
        );
        assert!(
            validate_endpoint_config(config().with_allow_insecure(true)).is_ok(),
            "{url}"
        );
    }
}

#[test]
fn endpoint_validation_rejects_empty_timeout_and_invalid_headers() {
    let mut headers = std::collections::HashMap::new();
    headers.insert("x-test".to_string(), "ok".to_string());
    validate_endpoint_config(AtofEndpointConfig {
        url: "http://127.0.0.1:9/events".into(),
        transport: AtofEndpointTransport::HttpPost,
        headers: headers.clone(),
        header_env: std::collections::HashMap::new(),
        header_file: std::collections::HashMap::new(),
        timeout_millis: 1,
        field_name_policy: AtofEndpointFieldNamePolicy::Preserve,
        allow_insecure: false,
    })
    .unwrap();
    assert_eq!(
        resolved_header_map(&headers, &Default::default())
            .unwrap()
            .len(),
        1
    );
    let env_headers = std::collections::HashMap::from([("x-path".into(), "PATH".into())]);
    assert_eq!(
        resolved_header_map(&Default::default(), &env_headers)
            .unwrap()
            .len(),
        1
    );
    let missing_env = std::collections::HashMap::from([(
        "authorization".into(),
        "NEMO_RELAY_TEST_MISSING_ATOF_SECRET".into(),
    )]);
    assert!(resolved_header_map(&Default::default(), &missing_env).is_err());
    let conflict = std::collections::HashMap::from([("x-test".into(), "PATH".into())]);
    assert!(resolved_header_map(&headers, &conflict).is_err());
    let mixed_case_headers =
        std::collections::HashMap::from([("Authorization".into(), "Bearer literal".into())]);
    let mixed_case_conflict =
        std::collections::HashMap::from([("authorization".into(), "PATH".into())]);
    assert!(resolved_header_map(&mixed_case_headers, &mixed_case_conflict).is_err());

    let empty_url = AtofEndpointConfig {
        url: "  ".into(),
        transport: AtofEndpointTransport::HttpPost,
        headers: std::collections::HashMap::new(),
        header_env: std::collections::HashMap::new(),
        header_file: std::collections::HashMap::new(),
        timeout_millis: 1,
        field_name_policy: AtofEndpointFieldNamePolicy::Preserve,
        allow_insecure: false,
    };
    assert!(
        validate_endpoint_config(empty_url)
            .unwrap_err()
            .to_string()
            .contains("endpoint url must be non-empty")
    );

    let zero_timeout = AtofEndpointConfig {
        url: "http://127.0.0.1:9/events".into(),
        transport: AtofEndpointTransport::HttpPost,
        headers: std::collections::HashMap::new(),
        header_env: std::collections::HashMap::new(),
        header_file: std::collections::HashMap::new(),
        timeout_millis: 0,
        field_name_policy: AtofEndpointFieldNamePolicy::Preserve,
        allow_insecure: false,
    };
    assert!(
        validate_endpoint_config(zero_timeout)
            .unwrap_err()
            .to_string()
            .contains("timeout_millis")
    );

    let mut bad_header_name = std::collections::HashMap::new();
    bad_header_name.insert("bad header".to_string(), "ok".to_string());
    assert!(resolved_header_map(&bad_header_name, &Default::default()).is_err());

    let mut bad_header_value = std::collections::HashMap::new();
    bad_header_value.insert("x-test".to_string(), "bad\nvalue".to_string());
    assert!(resolved_header_map(&bad_header_value, &Default::default()).is_err());
    assert!(
        validate_endpoint_config(AtofEndpointConfig {
            url: "http://127.0.0.1:9/events".into(),
            transport: AtofEndpointTransport::Ndjson,
            headers: bad_header_value,
            header_env: std::collections::HashMap::new(),
            header_file: std::collections::HashMap::new(),
            timeout_millis: 1,
            field_name_policy: AtofEndpointFieldNamePolicy::Preserve,
            allow_insecure: false,
        })
        .is_err()
    );
}

#[test]
fn configured_headers_require_protected_remote_atof_destinations() {
    let _guard = crate::test_support::test_mutex()
        .lock()
        .unwrap_or_else(|error| error.into_inner());
    let variable = "NEMO_RELAY_TEST_ATOF_TRANSPORT_TOKEN";
    // SAFETY: this uniquely named environment variable is serialized by the observability mutex.
    unsafe { std::env::set_var(variable, "Bearer environment") };
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("token");
    fs::write(&path, "Bearer token\n").unwrap();
    let header_file = std::collections::HashMap::from([(
        "authorization".to_string(),
        path.to_string_lossy().into_owned(),
    )]);
    let header_sources = [
        (
            std::collections::HashMap::from([(
                "authorization".to_string(),
                "Bearer static".to_string(),
            )]),
            Default::default(),
            Default::default(),
        ),
        (
            Default::default(),
            std::collections::HashMap::from([("authorization".to_string(), variable.to_string())]),
            Default::default(),
        ),
        (Default::default(), Default::default(), header_file),
    ];

    for (transport, remote, loopback) in [
        (
            AtofEndpointTransport::HttpPost,
            "http://collector.example/events",
            "http://127.0.0.1:4318/events",
        ),
        (
            AtofEndpointTransport::Ndjson,
            "http://collector.example/events",
            "http://127.0.0.1:4318/events",
        ),
        (
            AtofEndpointTransport::Websocket,
            "ws://collector.example/events",
            "ws://127.0.0.1:4318/events",
        ),
    ] {
        let expected = match transport {
            AtofEndpointTransport::HttpPost | AtofEndpointTransport::Ndjson => "require https",
            AtofEndpointTransport::Websocket => "require wss",
        };
        for (headers, header_env, header_file) in &header_sources {
            let remote = AtofEndpointConfig {
                url: remote.into(),
                transport,
                headers: headers.clone(),
                header_env: header_env.clone(),
                header_file: header_file.clone(),
                timeout_millis: 1,
                field_name_policy: AtofEndpointFieldNamePolicy::Preserve,
                allow_insecure: false,
            };
            let error = validate_endpoint_config(remote).unwrap_err();
            assert!(error.to_string().contains(expected), "{error}");

            let loopback = AtofEndpointConfig {
                url: loopback.into(),
                transport,
                headers: headers.clone(),
                header_env: header_env.clone(),
                header_file: header_file.clone(),
                timeout_millis: 1,
                field_name_policy: AtofEndpointFieldNamePolicy::Preserve,
                allow_insecure: false,
            };
            assert!(validate_endpoint_config(loopback).is_ok());
        }
    }
    assert!(
        validate_endpoint_config(AtofEndpointConfig::new(
            "http://collector.example/events",
            AtofEndpointTransport::HttpPost,
        ))
        .is_ok()
    );
    // SAFETY: cleanup of the test-only environment variable.
    unsafe { std::env::remove_var(variable) };
}

#[test]
fn file_backed_http_post_headers_reload_for_each_event() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("token");
    fs::write(&path, "Bearer first\n").unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/events", listener.local_addr().unwrap());
    let (headers_tx, headers_rx) = std::sync::mpsc::channel();
    let server = std::thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().unwrap();
            let (headers, _) = read_http_request_parts(&mut stream);
            let authorization = headers
                .lines()
                .find_map(|line| {
                    line.split_once(':').and_then(|(name, value)| {
                        name.eq_ignore_ascii_case("authorization")
                            .then_some(value.trim().to_string())
                    })
                })
                .unwrap();
            headers_tx.send(authorization).unwrap();
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .unwrap();
        }
    });
    let endpoint = validate_endpoint_config(AtofEndpointConfig {
        url,
        transport: AtofEndpointTransport::HttpPost,
        headers: Default::default(),
        header_env: Default::default(),
        header_file: std::collections::HashMap::from([(
            "authorization".into(),
            path.to_string_lossy().into_owned(),
        )]),
        timeout_millis: 5_000,
        field_name_policy: AtofEndpointFieldNamePolicy::Preserve,
        allow_insecure: false,
    })
    .unwrap();
    let (diagnostics, recorder) = test_endpoint_diagnostics(AtofEndpointTransport::HttpPost);
    let service = canonical_endpoint_diagnostics(&diagnostics);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let worker = std::thread::spawn(move || {
        tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(run_http_post_endpoint(0, endpoint, rx, &diagnostics));
    });

    tx.send(EndpointMessage::Event("{\"sequence\":1}".into()))
        .unwrap();
    assert_eq!(
        headers_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap(),
        "Bearer first"
    );
    fs::write(&path, "first line\nsecond line\n").unwrap();
    tx.send(EndpointMessage::Event("{\"sequence\":2}".into()))
        .unwrap();
    let (flush_tx, flush_rx) = std::sync::mpsc::channel();
    tx.send(EndpointMessage::Flush(flush_tx.into())).unwrap();
    flush_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    assert!(
        headers_rx.try_recv().is_err(),
        "invalid header must prevent the POST"
    );
    assert_endpoint_observations(
        &service,
        &[
            ("export_failed", "execution_failed"),
            ("events_dropped", "execution_failed"),
        ],
    );
    assert_eq!(
        diagnostic_count(&recorder, "atof.stream_delivery_failed"),
        1
    );
    fs::write(&path, "Bearer second\n").unwrap();
    tx.send(EndpointMessage::Event("{\"sequence\":2}".into()))
        .unwrap();
    assert_eq!(
        headers_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap(),
        "Bearer second"
    );
    let (close_tx, close_rx) = std::sync::mpsc::channel();
    tx.send(EndpointMessage::Close(close_tx.into())).unwrap();
    close_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    worker.join().unwrap();
    server.join().unwrap();
    assert_endpoint_observations(
        &service,
        &[
            ("export_failed", "execution_failed"),
            ("events_dropped", "execution_failed"),
        ],
    );
}

#[test]
fn file_backed_ndjson_headers_refresh_when_a_stream_starts() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("token");
    fs::write(&path, "Bearer first\n").unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}/events", listener.local_addr().unwrap());
    let (headers_tx, headers_rx) = std::sync::mpsc::channel();
    let server = std::thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().unwrap();
            let (headers, _) = read_http_request_parts(&mut stream);
            let authorization = headers
                .lines()
                .find_map(|line| {
                    line.split_once(':').and_then(|(name, value)| {
                        name.eq_ignore_ascii_case("authorization")
                            .then_some(value.trim().to_string())
                    })
                })
                .unwrap();
            headers_tx.send(authorization).unwrap();
            stream
                .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
                .unwrap();
        }
    });
    let endpoint = validate_endpoint_config(AtofEndpointConfig {
        url: url.clone(),
        transport: AtofEndpointTransport::Ndjson,
        headers: Default::default(),
        header_env: Default::default(),
        header_file: std::collections::HashMap::from([(
            "authorization".into(),
            path.to_string_lossy().into_owned(),
        )]),
        timeout_millis: 5_000,
        field_name_policy: AtofEndpointFieldNamePolicy::Preserve,
        allow_insecure: false,
    })
    .unwrap();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime
        .block_on(build_ndjson_client(&endpoint).unwrap().post(&url).send())
        .unwrap();
    assert_eq!(
        headers_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap(),
        "Bearer first"
    );
    fs::write(&path, "Bearer second\n").unwrap();
    runtime
        .block_on(build_ndjson_client(&endpoint).unwrap().post(&url).send())
        .unwrap();
    assert_eq!(
        headers_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap(),
        "Bearer second"
    );
    server.join().unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    fs::remove_file(&path).unwrap();
    assert!(build_ndjson_client(&endpoint).is_err());
    assert!(matches!(
        listener.accept(),
        Err(error) if error.kind() == std::io::ErrorKind::WouldBlock
    ));
}

#[test]
#[allow(clippy::result_large_err)]
fn file_backed_websocket_headers_refresh_on_reconnect() {
    let directory = tempfile::tempdir().unwrap();
    let path = directory.path().join("token");
    fs::write(&path, "Bearer first\n").unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let url = format!("ws://{}/events", listener.local_addr().unwrap());
    let (headers_tx, headers_rx) = std::sync::mpsc::channel();
    let server = std::thread::spawn(move || {
        tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(async move {
                let listener = tokio::net::TcpListener::from_std(listener).unwrap();
                for _ in 0..2 {
                    let (stream, _) = listener.accept().await.unwrap();
                    let headers_tx = headers_tx.clone();
                    let mut socket = tokio_tungstenite::accept_hdr_async(
                        stream,
                        move |request: &WebSocketRequest, response: WebSocketResponse| {
                            let authorization = request
                                .headers()
                                .get("authorization")
                                .unwrap()
                                .to_str()
                                .unwrap()
                                .to_string();
                            headers_tx.send(authorization).unwrap();
                            Ok(response)
                        },
                    )
                    .await
                    .unwrap();
                    socket.close(None).await.unwrap();
                }
            });
    });
    let endpoint = validate_endpoint_config(AtofEndpointConfig {
        url,
        transport: AtofEndpointTransport::Websocket,
        headers: Default::default(),
        header_env: Default::default(),
        header_file: std::collections::HashMap::from([(
            "authorization".into(),
            path.to_string_lossy().into_owned(),
        )]),
        timeout_millis: 5_000,
        field_name_policy: AtofEndpointFieldNamePolicy::Preserve,
        allow_insecure: false,
    })
    .unwrap();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let socket = runtime.block_on(connect_websocket(&endpoint)).unwrap();
    assert_eq!(
        headers_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap(),
        "Bearer first"
    );
    drop(socket);
    fs::write(&path, "Bearer second\n").unwrap();
    let socket = runtime.block_on(connect_websocket(&endpoint)).unwrap();
    assert_eq!(
        headers_rx
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap(),
        "Bearer second"
    );
    drop(socket);
    server.join().unwrap();
}

#[test]
fn endpoint_activation_snapshots_header_env() {
    let _guard = crate::test_support::test_mutex().lock().unwrap();
    let variable = format!("NEMO_RELAY_TEST_ATOF_HEADER_ENV_{}", std::process::id());
    // SAFETY: The test mutex serializes environment access for this process.
    unsafe { std::env::set_var(&variable, "Bearer relay-499") };

    let endpoint = validate_endpoint_config(AtofEndpointConfig {
        url: "http://127.0.0.1:9/events".into(),
        transport: AtofEndpointTransport::HttpPost,
        headers: std::collections::HashMap::new(),
        header_env: std::collections::HashMap::from([("authorization".into(), variable.clone())]),
        header_file: std::collections::HashMap::new(),
        timeout_millis: 1,
        field_name_policy: AtofEndpointFieldNamePolicy::Preserve,
        allow_insecure: false,
    })
    .unwrap();

    // SAFETY: The activated endpoint must not read this environment variable again.
    unsafe { std::env::remove_var(&variable) };
    assert_eq!(
        endpoint.headers.get("authorization").unwrap(),
        "Bearer relay-499"
    );
}

#[test]
fn endpoint_worker_helpers_acknowledge_flush_and_close_error_paths() {
    enable_operational_logs();
    let (diagnostics, recorder) = test_endpoint_diagnostics(AtofEndpointTransport::Ndjson);
    let (body_tx, body, _written) = ndjson_body_channel();
    drop(body);
    assert!(!send_ndjson_event(0, &body_tx, "{}".into(), &diagnostics));
    let (flush_tx, flush_rx) = std::sync::mpsc::channel();
    send_ndjson_flush(0, &body_tx, flush_tx.into(), &diagnostics);
    flush_rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .unwrap();
    assert_eq!(
        diagnostic_count(&recorder, "atof.stream_delivery_failed"),
        1
    );
    assert_eq!(diagnostic_count(&recorder, "atof.stream_flush_failed"), 1);
    assert_eq!(
        diagnostic_message(&recorder, "atof.stream_flush_failed"),
        "ATOF ndjson stream to http://127.0.0.1:0 ended its upload before a flush was acknowledged"
    );

    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    tx.send(EndpointMessage::Event("{}".into())).unwrap();
    let (flush_tx, flush_rx) = std::sync::mpsc::channel();
    tx.send(EndpointMessage::Flush(flush_tx.into())).unwrap();
    let (close_tx, close_rx) = std::sync::mpsc::channel();
    tx.send(EndpointMessage::Close(close_tx.into())).unwrap();
    drop(tx);

    tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(async { drain_closed(rx, &diagnostics).await });
    flush_rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .unwrap();
    close_rx
        .recv_timeout(std::time::Duration::from_secs(1))
        .unwrap();
}

#[test]
fn endpoint_worker_reports_flush_and_close_timeouts() {
    enable_operational_logs();
    let (diagnostics, recorder) = test_endpoint_diagnostics(AtofEndpointTransport::HttpPost);
    let service = canonical_endpoint_diagnostics(&diagnostics);
    let (sender, _receiver) = tokio::sync::mpsc::unbounded_channel();
    let worker = AtofEndpointWorker {
        sender,
        timeout: std::time::Duration::from_millis(1),
        index: 7,
        diagnostics,
    };

    worker.flush();
    worker.close();
    assert_eq!(
        diagnostic_message(&recorder, "atof.stream_flush_failed"),
        "ATOF http_post stream to http://127.0.0.1:0 did not acknowledge a flush within 1 ms"
    );
    assert_eq!(
        diagnostic_message(&recorder, "atof.stream_close_failed"),
        "ATOF http_post stream to http://127.0.0.1:0 did not acknowledge close within 1 ms"
    );
    assert_endpoint_observations(
        &service,
        &[("flush_failed", "timeout"), ("close_failed", "timeout")],
    );
}

#[test]
fn endpoint_worker_reports_drops_flush_and_close_after_its_worker_stopped() {
    enable_operational_logs();
    let (diagnostics, recorder) = test_endpoint_diagnostics(AtofEndpointTransport::HttpPost);
    let service = canonical_endpoint_diagnostics(&diagnostics);
    let (sender, receiver) = tokio::sync::mpsc::unbounded_channel();
    drop(receiver);
    let timeout = std::time::Duration::from_secs(5);
    let worker = AtofEndpointWorker {
        sender,
        timeout,
        index: 7,
        diagnostics,
    };

    let started = std::time::Instant::now();
    worker.enqueue("{}".into());
    worker.flush();
    worker.close();
    assert!(started.elapsed() < timeout);
    assert_eq!(
        diagnostic_message(&recorder, "atof.stream_events_dropped"),
        "ATOF http_post stream to http://127.0.0.1:0 dropped an event because its worker stopped"
    );
    assert_eq!(
        diagnostic_message(&recorder, "atof.stream_flush_failed"),
        "ATOF http_post stream to http://127.0.0.1:0 did not acknowledge a flush because its worker stopped"
    );
    assert_eq!(
        diagnostic_message(&recorder, "atof.stream_close_failed"),
        "ATOF http_post stream to http://127.0.0.1:0 did not acknowledge close because its worker stopped"
    );
    assert_endpoint_observations(
        &service,
        &[
            ("events_dropped", "unavailable"),
            ("flush_failed", "unavailable"),
            ("close_failed", "unavailable"),
        ],
    );
}

fn worker_that_drops_one_request(
    diagnostics: EndpointDiagnostics,
    timeout: std::time::Duration,
) -> (AtofEndpointWorker, std::thread::JoinHandle<()>) {
    let (sender, mut receiver) = tokio::sync::mpsc::unbounded_channel();
    let thread = std::thread::spawn(move || drop(receiver.blocking_recv()));
    let worker = AtofEndpointWorker {
        sender,
        timeout,
        index: 7,
        diagnostics,
    };
    (worker, thread)
}

#[test]
fn endpoint_worker_reports_flush_and_close_dropped_by_a_stopping_worker() {
    enable_operational_logs();
    let (diagnostics, recorder) = test_endpoint_diagnostics(AtofEndpointTransport::HttpPost);
    let timeout = std::time::Duration::from_secs(5);

    let started = std::time::Instant::now();
    let (worker, thread) = worker_that_drops_one_request(diagnostics.clone(), timeout);
    worker.flush();
    thread.join().unwrap();
    let (worker, thread) = worker_that_drops_one_request(diagnostics, timeout);
    worker.close();
    thread.join().unwrap();
    assert!(started.elapsed() < timeout);
    assert_eq!(
        diagnostic_message(&recorder, "atof.stream_flush_failed"),
        "ATOF http_post stream to http://127.0.0.1:0 did not acknowledge a flush because its worker stopped"
    );
    assert_eq!(
        diagnostic_message(&recorder, "atof.stream_close_failed"),
        "ATOF http_post stream to http://127.0.0.1:0 did not acknowledge close because its worker stopped"
    );
}

#[test]
fn http_endpoint_worker_acknowledges_flush_close_and_logs_http_errors() {
    enable_operational_logs();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let _ = read_http_request(&mut stream);
        stream
            .write_all(
                b"HTTP/1.1 500 Internal Server Error\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
    });

    let (diagnostics, recorder) = test_endpoint_diagnostics(AtofEndpointTransport::HttpPost);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let worker = std::thread::spawn(move || {
        tokio::runtime::Runtime::new().unwrap().block_on(async {
            run_http_post_endpoint(
                0,
                validate_endpoint_config(
                    AtofEndpointConfig::new(url, AtofEndpointTransport::HttpPost)
                        .with_timeout_millis(5_000),
                )
                .unwrap(),
                rx,
                &diagnostics,
            )
            .await;
        });
    });

    tx.send(EndpointMessage::Event("{\"kind\":\"mark\"}".into()))
        .unwrap();
    let (flush_tx, flush_rx) = std::sync::mpsc::channel();
    tx.send(EndpointMessage::Flush(flush_tx.into())).unwrap();
    flush_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    let (close_tx, close_rx) = std::sync::mpsc::channel();
    tx.send(EndpointMessage::Close(close_tx.into())).unwrap();
    close_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    worker.join().unwrap();
    server.join().unwrap();
    assert_eq!(
        diagnostic_count(&recorder, "atof.stream_delivery_failed"),
        1
    );
    assert_eq!(
        diagnostic_message(&recorder, "atof.stream_delivery_failed"),
        "ATOF http_post stream to http://127.0.0.1:0 returned status 500 Internal Server Error"
    );
}

#[test]
fn http_endpoint_worker_reports_request_transport_failure() {
    enable_operational_logs();
    let (diagnostics, recorder) = test_endpoint_diagnostics(AtofEndpointTransport::HttpPost);
    let service = canonical_endpoint_diagnostics(&diagnostics);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let worker = std::thread::spawn(move || {
        tokio::runtime::Runtime::new().unwrap().block_on(async {
            run_http_post_endpoint(
                0,
                validate_endpoint_config(
                    AtofEndpointConfig::new(
                        "http://127.0.0.1:0/events",
                        AtofEndpointTransport::HttpPost,
                    )
                    .with_timeout_millis(100),
                )
                .unwrap(),
                rx,
                &diagnostics,
            )
            .await;
        });
    });

    tx.send(EndpointMessage::Event("{\"kind\":\"mark\"}".into()))
        .unwrap();
    let (close_tx, close_rx) = std::sync::mpsc::channel();
    tx.send(EndpointMessage::Close(close_tx.into())).unwrap();
    close_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    worker.join().unwrap();
    assert_eq!(
        diagnostic_count(&recorder, "atof.stream_delivery_failed"),
        1
    );
    assert!(
        diagnostic_message(&recorder, "atof.stream_delivery_failed").starts_with(
            "ATOF http_post stream to http://127.0.0.1:0 could not complete a request: "
        )
    );
    assert_endpoint_observations(
        &service,
        &[
            ("export_failed", "unavailable"),
            ("events_dropped", "unavailable"),
        ],
    );
}

#[test]
fn ndjson_endpoint_worker_streams_events_flushes_and_closes() {
    enable_operational_logs();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let body = read_http_request(&mut stream);
        assert_eq!(body, "{\"kind\":\"mark\"}\n");
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .unwrap();
    });

    let endpoint = validate_endpoint_config(
        AtofEndpointConfig::new(url, AtofEndpointTransport::Ndjson).with_timeout_millis(5_000),
    )
    .unwrap();
    let (diagnostics, _recorder) = test_endpoint_diagnostics(AtofEndpointTransport::Ndjson);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let worker = std::thread::spawn(move || run_endpoint_worker(0, endpoint, rx, diagnostics));

    tx.send(EndpointMessage::Event("{\"kind\":\"mark\"}".into()))
        .unwrap();
    let (flush_tx, flush_rx) = std::sync::mpsc::channel();
    tx.send(EndpointMessage::Flush(flush_tx.into())).unwrap();
    flush_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    let (close_tx, close_rx) = std::sync::mpsc::channel();
    tx.send(EndpointMessage::Close(close_tx.into())).unwrap();
    close_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    worker.join().unwrap();
    server.join().unwrap();
}

/// A collector restart ends the upload. Events sent while the collector is away are lost and
/// counted, and the first event after it returns goes out on a new upload.
#[test]
fn ndjson_opens_a_new_upload_after_the_last_one_ended() {
    enable_operational_logs();
    let directory = tempfile::tempdir().unwrap();
    let token = directory.path().join("token");
    fs::write(&token, "Bearer initial").unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        for lost in ["first", "second"] {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(5)))
                .unwrap();
            read_until_contains(&mut stream, &format!("{{\"kind\":\"{lost}\"}}"));
        }
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        let request = read_http_request_parts(&mut stream);
        stream
            .write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n")
            .unwrap();
        request
    });

    let endpoint = validate_endpoint_config(AtofEndpointConfig {
        header_file: std::collections::HashMap::from([(
            "authorization".into(),
            token.to_string_lossy().into_owned(),
        )]),
        ..AtofEndpointConfig::new(url, AtofEndpointTransport::Ndjson).with_timeout_millis(5_000)
    })
    .unwrap();
    let (diagnostics, recorder) = test_endpoint_diagnostics(AtofEndpointTransport::Ndjson);
    let service = canonical_endpoint_diagnostics(&diagnostics);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let worker = std::thread::spawn(move || run_endpoint_worker(0, endpoint, rx, diagnostics));

    for (event, lost) in [("first", 1), ("second", 2)] {
        tx.send(EndpointMessage::Event(format!("{{\"kind\":\"{event}\"}}")))
            .unwrap();
        wait_for_diagnostic_count(&recorder, "atof.stream_delivery_failed", lost);
    }
    // A header file that cannot be read costs only the event that needed it.
    fs::remove_file(&token).unwrap();
    tx.send(EndpointMessage::Event("{\"kind\":\"unsent\"}".into()))
        .unwrap();
    wait_for_diagnostic_count(&recorder, "atof.stream_delivery_failed", 3);
    fs::write(&token, "Bearer rotated").unwrap();
    for event in ["third", "fourth"] {
        tx.send(EndpointMessage::Event(format!("{{\"kind\":\"{event}\"}}")))
            .unwrap();
    }
    let (close_tx, close_rx) = std::sync::mpsc::channel();
    tx.send(EndpointMessage::Close(close_tx.into())).unwrap();
    close_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    worker.join().unwrap();

    // Checked before joining the server, which waits forever for an upload that never comes.
    assert_eq!(
        diagnostic_count(&recorder, "atof.stream_delivery_failed"),
        3
    );
    let snapshot = service
        .snapshot(&Default::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    let dropped = snapshot
        .events
        .iter()
        .filter(|event| event.code() == "exporter_delivery.events_dropped")
        .map(|event| event.count.get())
        .sum::<u64>();
    assert_eq!(dropped, 3);
    let (headers, body) = server.join().unwrap();
    assert_eq!(body, "{\"kind\":\"third\"}\n{\"kind\":\"fourth\"}\n");
    assert!(
        headers
            .to_lowercase()
            .contains("authorization: bearer rotated")
    );
}

fn read_until_contains(stream: &mut std::net::TcpStream, needle: &str) -> String {
    let mut data = Vec::new();
    let mut buf = [0_u8; 1];
    while !String::from_utf8_lossy(&data).contains(needle) {
        stream.read_exact(&mut buf).unwrap();
        data.push(buf[0]);
    }
    String::from_utf8_lossy(&data).to_string()
}

fn wait_for_diagnostic_count(
    recorder: &ExporterRuntimeDiagnosticsRecorder,
    code: &str,
    count: u64,
) {
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
    while diagnostic_count(recorder, code) < count {
        assert!(
            std::time::Instant::now() < deadline,
            "{code} did not reach {count}"
        );
        std::thread::sleep(std::time::Duration::from_millis(10));
    }
}

#[test]
fn ndjson_rejection_while_open_records_queued_events_before_close() {
    enable_operational_logs();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (release_server, server_released) = std::sync::mpsc::channel::<()>();
    let server = std::thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(std::time::Duration::from_secs(5)))
            .unwrap();
        // Read through the chunk terminator so the close below sends FIN, not RST.
        read_until_contains(&mut stream, "{\"kind\":\"first\"}\n\r\n");
        stream
            .write_all(
                b"HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
        stream.flush().unwrap();
        stream.shutdown(std::net::Shutdown::Write).unwrap();
        server_released
            .recv_timeout(std::time::Duration::from_secs(5))
            .unwrap();
    });

    let endpoint = validate_endpoint_config(
        AtofEndpointConfig::new(url, AtofEndpointTransport::Ndjson).with_timeout_millis(5_000),
    )
    .unwrap();
    let (diagnostics, recorder) = test_endpoint_diagnostics(AtofEndpointTransport::Ndjson);
    let service = canonical_endpoint_diagnostics(&diagnostics);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let worker = std::thread::spawn(move || run_endpoint_worker(0, endpoint, rx, diagnostics));

    tx.send(EndpointMessage::Event("{\"kind\":\"first\"}".into()))
        .unwrap();
    wait_for_diagnostic_count(&recorder, "atof.stream_delivery_failed", 1);
    assert_eq!(
        diagnostic_message(&recorder, "atof.stream_delivery_failed"),
        "ATOF ndjson stream to http://127.0.0.1:0 returned status 503 Service Unavailable"
    );
    release_server.send(()).unwrap();
    server.join().unwrap();

    // The server is gone, so the upload this event opens fails too, with the flush behind it.
    tx.send(EndpointMessage::Event("{\"kind\":\"second\"}".into()))
        .unwrap();
    let (flush_tx, flush_rx) = std::sync::mpsc::channel();
    tx.send(EndpointMessage::Flush(ControlAck {
        sender: flush_tx,
        reported: Some(Arc::default()),
    }))
    .unwrap();
    flush_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    assert_eq!(
        diagnostic_message(&recorder, "atof.stream_flush_failed"),
        "ATOF ndjson stream to http://127.0.0.1:0 ended its upload before a flush was acknowledged"
    );
    assert_eq!(diagnostic_count(&recorder, "atof.stream_flush_failed"), 1);
    let (close_tx, close_rx) = std::sync::mpsc::channel();
    tx.send(EndpointMessage::Close(close_tx.into())).unwrap();
    close_rx
        .recv_timeout(std::time::Duration::from_secs(5))
        .unwrap();
    worker.join().unwrap();
    let snapshot = service
        .snapshot(&Default::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    assert_eq!(
        snapshot
            .events
            .iter()
            .filter(|event| event.code() == "exporter_delivery.flush_failed")
            .count(),
        1
    );
    assert_eq!(
        diagnostic_count(&recorder, "atof.stream_delivery_failed"),
        2
    );
    assert!(
        diagnostic_message(&recorder, "atof.stream_delivery_failed")
            .contains("could not complete its upload")
    );
    assert!(
        recorder
            .snapshot()
            .get("atof.stream_close_failed")
            .is_none()
    );
}

/// Accepts the next WebSocket connection of a test collector.
async fn accept_websocket(
    listener: &tokio::net::TcpListener,
) -> tokio_tungstenite::WebSocketStream<tokio::net::TcpStream> {
    let (stream, _) = listener.accept().await.unwrap();
    tokio_tungstenite::accept_async(stream).await.unwrap()
}

/// Collectors ping their clients and drop one that does not answer, so the sink has to answer
/// while it has no event to send.
#[test]
fn websocket_answers_a_ping_while_it_waits_for_events() {
    use tokio_tungstenite::tungstenite::Message;

    enable_operational_logs();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let url = format!("ws://{}", listener.local_addr().unwrap());
    let server = std::thread::spawn(move || {
        tokio::runtime::Runtime::new().unwrap().block_on(async {
            let listener = tokio::net::TcpListener::from_std(listener).unwrap();
            let mut socket = accept_websocket(&listener).await;
            socket.send(Message::Ping("ping".into())).await.unwrap();
            tokio::time::timeout(std::time::Duration::from_secs(5), socket.next()).await
        })
    });

    let endpoint = validate_endpoint_config(
        AtofEndpointConfig::new(url, AtofEndpointTransport::Websocket).with_timeout_millis(5_000),
    )
    .unwrap();
    let (diagnostics, _recorder) = test_endpoint_diagnostics(AtofEndpointTransport::Websocket);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let worker = std::thread::spawn(move || run_endpoint_worker(0, endpoint, rx, diagnostics));

    let answer = server.join().unwrap();
    assert!(
        matches!(&answer, Ok(Some(Ok(Message::Pong(payload)))) if payload.as_ref() == b"ping"),
        "{answer:?}"
    );
    drop(tx);
    worker.join().unwrap();
}

/// A send into a connection the collector has closed can still succeed locally, so the sink has to
/// notice the close first, even when the next event is already waiting.
#[test]
fn websocket_loses_no_event_when_the_collector_closes_after_each_one() {
    use tokio_tungstenite::tungstenite::Message;

    const EVENTS: u64 = 20;

    enable_operational_logs();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    listener.set_nonblocking(true).unwrap();
    let url = format!("ws://{}", listener.local_addr().unwrap());
    let (received_tx, received_rx) = std::sync::mpsc::channel();
    let (close_tx, close_rx) = std::sync::mpsc::channel();
    let (closed_tx, closed_rx) = std::sync::mpsc::channel();
    let server = std::thread::spawn(move || {
        tokio::runtime::Runtime::new().unwrap().block_on(async {
            let listener = tokio::net::TcpListener::from_std(listener).unwrap();
            for event in 0..EVENTS {
                let mut socket = accept_websocket(&listener).await;
                let received = socket.next().await.unwrap().unwrap();
                received_tx
                    .send(received.into_text().unwrap().to_string())
                    .unwrap();
                close_rx.recv().unwrap();
                // Every other time, the sink has messages to read before it gets to the close.
                for _ in 0..1_000 * (event % 2) {
                    socket.send(Message::Text("ok".into())).await.unwrap();
                }
                drop(socket);
                closed_tx.send(()).unwrap();
            }
        })
    });

    let endpoint = validate_endpoint_config(
        AtofEndpointConfig::new(url, AtofEndpointTransport::Websocket).with_timeout_millis(5_000),
    )
    .unwrap();
    let (diagnostics, recorder) = test_endpoint_diagnostics(AtofEndpointTransport::Websocket);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    // The sink shares this thread, so the loop below can hold it still.
    let runtime = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    runtime.block_on(async {
        let worker = tokio::spawn(async move {
            run_websocket_endpoint(0, endpoint, rx, &diagnostics).await;
        });
        for event in 0..EVENTS {
            tx.send(EndpointMessage::Event(event.to_string())).unwrap();
            let received = tokio::time::timeout(std::time::Duration::from_secs(5), async {
                loop {
                    if let Ok(received) = received_rx.try_recv() {
                        return received;
                    }
                    tokio::time::sleep(std::time::Duration::from_millis(1)).await;
                }
            })
            .await
            .unwrap_or_else(|_| panic!("event {event} was lost"));
            assert_eq!(received, event.to_string());
            // Hold the sink still while the collector closes. The timer is due by then, so the
            // runtime sees the close in the same step that lets this loop queue the next event.
            let due = tokio::time::sleep(std::time::Duration::from_millis(1));
            tokio::pin!(due);
            assert!(due.as_mut().now_or_never().is_none());
            close_tx.send(()).unwrap();
            closed_rx.recv().unwrap();
            std::thread::sleep(std::time::Duration::from_millis(50));
            due.await;
        }
        drop(tx);
        worker.await.unwrap();
    });
    server.join().unwrap();
    assert!(diagnostic_count(&recorder, "atof.stream_connection_failed") >= EVENTS - 1);
}

/// The sink reads what the collector sends, but a collector that never stops sending must not hold
/// up the sink's own events or its close.
#[test]
fn websocket_sends_events_while_the_collector_keeps_sending() {
    enable_operational_logs();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("ws://{}", listener.local_addr().unwrap());
    let (flooding_tx, flooding_rx) = std::sync::mpsc::channel();
    let (received_tx, received_rx) = std::sync::mpsc::channel();
    let server = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut flood = stream.try_clone().unwrap();
        let mut socket = tokio_tungstenite::tungstenite::accept(stream).unwrap();
        let sender = std::thread::spawn(move || {
            // One-byte text frames.
            let frames = [0x81, 1, b'x'].repeat(64 * 1024);
            while flood.write_all(&frames).is_ok() {
                let _ = flooding_tx.send(());
            }
        });
        let event = socket.read().unwrap();
        received_tx
            .send(event.into_text().unwrap().to_string())
            .unwrap();
        drop(socket);
        sender.join().unwrap();
    });

    let endpoint = validate_endpoint_config(
        AtofEndpointConfig::new(url, AtofEndpointTransport::Websocket).with_timeout_millis(5_000),
    )
    .unwrap();
    let (diagnostics, _recorder) = test_endpoint_diagnostics(AtofEndpointTransport::Websocket);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let worker = std::thread::spawn(move || run_endpoint_worker(0, endpoint, rx, diagnostics));

    let timeout = std::time::Duration::from_secs(5);
    for _ in 0..10 {
        // A debug build on a busy machine needs a while to read so many frames.
        flooding_rx.recv_timeout(timeout * 6).unwrap();
    }
    tx.send(EndpointMessage::Event("1".into())).unwrap();
    assert_eq!(received_rx.recv_timeout(timeout).unwrap(), "1");
    let (close_tx, close_rx) = std::sync::mpsc::channel();
    tx.send(EndpointMessage::Close(close_tx.into())).unwrap();
    close_rx.recv_timeout(timeout).unwrap();
    worker.join().unwrap();
    server.join().unwrap();
}

/// The sink ignores what a collector sends, so a collector must not be able to make it buffer a
/// large message. Relay hangs up instead, and the next event goes out on a new connection.
#[test]
fn websocket_hangs_up_on_an_oversized_message_and_sends_the_next_event() {
    const LIMIT: usize = 256 * 1024;

    enable_operational_logs();
    let frame = |first_byte: u8, length: usize| {
        let mut header = vec![first_byte, 127];
        header.extend((length as u64).to_be_bytes());
        header
    };
    // The header alone has to be enough: its payload never arrives.
    let oversized_frame = frame(0x81, LIMIT + 1);
    // Each fragment is within the limit, the message is not, and it never ends.
    let mut oversized_message = frame(0x01, LIMIT);
    oversized_message.resize(oversized_message.len() + LIMIT, b'x');
    oversized_message.extend([0x00, 1, b'x']);

    let timeout = std::time::Duration::from_secs(5);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("ws://{}", listener.local_addr().unwrap());
    let (received_tx, received_rx) = std::sync::mpsc::channel();
    let (hung_up_tx, hung_up_rx) = std::sync::mpsc::channel();
    let server = std::thread::spawn(move || {
        for reply in [oversized_frame, oversized_message, Vec::new()] {
            let (mut stream, _) = listener.accept().unwrap();
            let mut socket =
                tokio_tungstenite::tungstenite::accept(stream.try_clone().unwrap()).unwrap();
            let event = socket.read().unwrap();
            received_tx
                .send(event.into_text().unwrap().to_string())
                .unwrap();
            if !reply.is_empty() {
                stream.write_all(&reply).unwrap();
                stream.set_read_timeout(Some(timeout)).unwrap();
                let hung_up = match stream.read(&mut [0; 1]) {
                    Ok(read) => read == 0,
                    Err(error) => matches!(
                        error.kind(),
                        std::io::ErrorKind::ConnectionReset | std::io::ErrorKind::ConnectionAborted
                    ),
                };
                hung_up_tx.send(hung_up).unwrap();
            }
        }
    });

    let endpoint = validate_endpoint_config(
        AtofEndpointConfig::new(url, AtofEndpointTransport::Websocket).with_timeout_millis(5_000),
    )
    .unwrap();
    let (diagnostics, recorder) = test_endpoint_diagnostics(AtofEndpointTransport::Websocket);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let worker = std::thread::spawn(move || run_endpoint_worker(0, endpoint, rx, diagnostics));

    for event in 0..3 {
        tx.send(EndpointMessage::Event(event.to_string())).unwrap();
        assert_eq!(
            received_rx.recv_timeout(timeout).unwrap(),
            event.to_string()
        );
        if event < 2 {
            assert!(
                hung_up_rx.recv_timeout(timeout * 2).unwrap(),
                "the sink kept the connection after reply {event}"
            );
            assert_eq!(
                diagnostic_count(&recorder, "atof.stream_connection_failed"),
                event + 1
            );
        }
    }
    drop(tx);
    worker.join().unwrap();
    server.join().unwrap();
}

/// The sink answers every ping. When a collector does not read the pongs, they must not pile up in
/// memory. Relay hangs up instead, and the next event goes out on a new connection.
#[test]
fn websocket_hangs_up_on_a_collector_that_does_not_read_its_pongs() {
    enable_operational_logs();
    let timeout = std::time::Duration::from_secs(5);
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("ws://{}", listener.local_addr().unwrap());
    let (ended_tx, ended_rx) = std::sync::mpsc::channel();
    let (received_tx, received_rx) = std::sync::mpsc::channel();
    let server = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        let mut pings = stream.try_clone().unwrap();
        let socket = tokio_tungstenite::tungstenite::accept(stream).unwrap();
        pings.set_write_timeout(Some(timeout)).unwrap();
        // About 1 MiB of pings at a time, 64 MiB in all. Socket buffers hold far less than that.
        let mut ping = vec![0x89, 125];
        ping.resize(127, b'x');
        let chunk = ping.repeat(8 * 1024);
        let ended = (0..64).find_map(|_| pings.write_all(&chunk).err());
        ended_tx.send(ended.map(|error| error.kind())).unwrap();
        drop(socket);

        let (stream, _) = listener.accept().unwrap();
        let mut socket = tokio_tungstenite::tungstenite::accept(stream).unwrap();
        let event = socket.read().unwrap();
        received_tx
            .send(event.into_text().unwrap().to_string())
            .unwrap();
    });

    let endpoint = validate_endpoint_config(
        AtofEndpointConfig::new(url, AtofEndpointTransport::Websocket).with_timeout_millis(5_000),
    )
    .unwrap();
    let (diagnostics, recorder) = test_endpoint_diagnostics(AtofEndpointTransport::Websocket);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let worker = std::thread::spawn(move || run_endpoint_worker(0, endpoint, rx, diagnostics));

    // A timeout means the sink stopped reading but kept the connection, `None` that it read it all.
    let ended = ended_rx.recv_timeout(timeout * 6).unwrap();
    assert!(
        !matches!(
            ended,
            None | Some(std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut)
        ),
        "the sink kept the connection: {ended:?}"
    );
    assert_eq!(
        diagnostic_count(&recorder, "atof.stream_connection_failed"),
        1
    );
    tx.send(EndpointMessage::Event("1".into())).unwrap();
    assert_eq!(received_rx.recv_timeout(timeout).unwrap(), "1");
    drop(tx);
    worker.join().unwrap();
    server.join().unwrap();
}

/// The collector writes replies before it reads on, while an event is only half sent. The sink has
/// to keep reading, or each side waits for the other.
#[test]
fn websocket_keeps_reading_while_an_event_is_half_sent() {
    enable_operational_logs();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("ws://{}", listener.local_addr().unwrap());
    let (received_tx, received_rx) = std::sync::mpsc::channel();
    let server = std::thread::spawn(move || {
        let (mut replies, mut socket) = loop {
            let (stream, _) = listener.accept().unwrap();
            let replies = stream.try_clone().unwrap();
            // On a slow machine the sink can give up on a connection and open another one.
            let Ok(socket) = tokio_tungstenite::tungstenite::accept(stream) else {
                continue;
            };
            if matches!(replies.peek(&mut [0; 1]), Ok(1)) {
                break (replies, socket);
            }
        };
        // 32 MiB of replies and a 15 MiB event, more than the socket buffers hold.
        let mut reply = vec![0x81, 127];
        reply.extend((200 * 1024_u64).to_be_bytes());
        reply.resize(reply.len() + 200 * 1024, b'x');
        for _ in 0..160 {
            replies.write_all(&reply).unwrap();
        }
        received_tx.send(socket.read().unwrap().len()).unwrap();
        while socket.read().is_ok() {}
    });

    let endpoint = validate_endpoint_config(
        AtofEndpointConfig::new(url, AtofEndpointTransport::Websocket).with_timeout_millis(200),
    )
    .unwrap();
    let (diagnostics, _recorder) = test_endpoint_diagnostics(AtofEndpointTransport::Websocket);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let worker = std::thread::spawn(move || run_endpoint_worker(0, endpoint, rx, diagnostics));

    let event = format!("\"{}\"", "x".repeat(15 * 1024 * 1024));
    tx.send(EndpointMessage::Event(event.clone())).unwrap();
    let received = (0..300).find_map(|_| {
        // Each flush lets the sink send on.
        let (flush_tx, _flush_rx) = std::sync::mpsc::channel();
        tx.send(EndpointMessage::Flush(flush_tx.into())).unwrap();
        received_rx
            .recv_timeout(std::time::Duration::from_millis(200))
            .ok()
    });
    assert_eq!(received, Some(event.len()));
    drop(tx);
    worker.join().unwrap();
    server.join().unwrap();
}

/// Pongs stop counting when an event has gone out or the connection has ended. One more ping while
/// the next event is half sent is then no reason to hang up.
#[test]
fn websocket_keeps_a_collector_that_reads_its_pongs() {
    type Socket = tokio_tungstenite::tungstenite::WebSocket<std::net::TcpStream>;

    /// Sends pings and reads every pong.
    fn exchange_pings(socket: &mut Socket, count: usize) {
        socket
            .get_mut()
            .write_all(&[0x89, 0].repeat(count))
            .unwrap();
        let mut pongs = 0;
        while pongs < count {
            pongs += usize::from(socket.read().unwrap().is_pong());
        }
    }

    /// Reads up to an event of this size. An event that timed out can arrive twice.
    fn read_event(socket: &mut Socket, size: usize) -> usize {
        loop {
            let message = socket.read().unwrap();
            if message.is_text() && message.len() == size {
                return size;
            }
        }
    }

    /// Sends a ping while an event is half sent, and only then reads the event.
    fn ping_during_event(socket: &mut Socket, size: usize) -> usize {
        socket.get_mut().peek(&mut [0; 1]).unwrap();
        socket.get_mut().write_all(&[0x89, 0]).unwrap();
        std::thread::sleep(std::time::Duration::from_secs(2));
        read_event(socket, size)
    }

    const LARGE: usize = 15 * 1024 * 1024;

    enable_operational_logs();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("ws://{}", listener.local_addr().unwrap());
    let (ready_tx, ready_rx) = std::sync::mpsc::channel();
    let (received_tx, received_rx) = std::sync::mpsc::channel();
    let server = std::thread::spawn(move || {
        // On a slow machine the sink can give up on a connection and open another one.
        let accept = || loop {
            let (stream, _) = listener.accept().unwrap();
            if let Ok(socket) = tokio_tungstenite::tungstenite::accept(stream) {
                return socket;
            }
        };
        // One ping short of the limit, and then the connection ends.
        let mut socket = accept();
        exchange_pings(&mut socket, 4_095);
        drop(socket);
        let mut socket = accept();
        received_tx
            .send(ping_during_event(&mut socket, LARGE))
            .unwrap();
        // At most one ping short of the limit, and then an event goes out.
        exchange_pings(&mut socket, 4_094);
        ready_tx.send(()).unwrap();
        received_tx.send(read_event(&mut socket, 1)).unwrap();
        received_tx
            .send(ping_during_event(&mut socket, LARGE))
            .unwrap();
        while socket.read().is_ok() {}
    });

    let endpoint = validate_endpoint_config(
        AtofEndpointConfig::new(url, AtofEndpointTransport::Websocket).with_timeout_millis(1_000),
    )
    .unwrap();
    let (diagnostics, recorder) = test_endpoint_diagnostics(AtofEndpointTransport::Websocket);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let worker = std::thread::spawn(move || run_endpoint_worker(0, endpoint, rx, diagnostics));

    // The sink has to notice the end of the first connection before it gets an event.
    wait_for_diagnostic_count(&recorder, "atof.stream_connection_failed", 1);
    let large = format!("\"{}\"", "x".repeat(LARGE - 2));
    for event in [large.clone(), "1".to_string(), large] {
        if event == "1" {
            ready_rx
                .recv_timeout(std::time::Duration::from_secs(30))
                .unwrap();
        }
        tx.send(EndpointMessage::Event(event.clone())).unwrap();
        let received = (0..300).find_map(|_| {
            let (flush_tx, _flush_rx) = std::sync::mpsc::channel();
            tx.send(EndpointMessage::Flush(flush_tx.into())).unwrap();
            received_rx
                .recv_timeout(std::time::Duration::from_millis(200))
                .ok()
        });
        assert_eq!(received, Some(event.len()));
    }
    drop(tx);
    worker.join().unwrap();
    server.join().unwrap();
}

/// Pongs that cannot go out also hold back the close frame. The worker has to exit anyway, while the
/// collector keeps the connection open.
#[test]
fn websocket_worker_exits_when_the_collector_does_not_read_its_pongs() {
    enable_operational_logs();
    assert_worker_exits_while_the_collector_does_not_read(None);
}

/// Some systems have room for all pongs in the send buffer. No send buffer holds this event and the
/// close frame.
#[test]
fn websocket_worker_exits_when_the_collector_does_not_read_an_event() {
    enable_operational_logs();
    let event = format!("\"{}\"", "x".repeat(15 * 1024 * 1024));
    assert_worker_exits_while_the_collector_does_not_read(Some(event));
}

fn assert_worker_exits_while_the_collector_does_not_read(event: Option<String>) {
    // The sink's connection inherits the small receive buffer.
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let listener = runtime.block_on(async {
        let socket = tokio::net::TcpSocket::new_v4().unwrap();
        socket.set_recv_buffer_size(4 * 1024).unwrap();
        socket.bind("127.0.0.1:0".parse().unwrap()).unwrap();
        socket.listen(16).unwrap().into_std().unwrap()
    });
    listener.set_nonblocking(false).unwrap();
    let url = format!("ws://{}", listener.local_addr().unwrap());
    let (pinged_tx, pinged_rx) = std::sync::mpsc::channel();
    let (release_tx, release_rx) = std::sync::mpsc::channel::<()>();
    let server = std::thread::spawn(move || {
        let (stream, _) = listener.accept().unwrap();
        stream.set_nonblocking(false).unwrap();
        let mut socket = tokio_tungstenite::tungstenite::accept(stream).unwrap();
        // One ping short of the limit that makes the sink hang up.
        let mut ping = vec![0x89, 125];
        ping.resize(127, b'x');
        socket.get_mut().write_all(&ping.repeat(4_095)).unwrap();
        pinged_tx.send(()).unwrap();
        let _ = release_rx.recv();
    });

    let endpoint = validate_endpoint_config(
        AtofEndpointConfig::new(url, AtofEndpointTransport::Websocket).with_timeout_millis(3_000),
    )
    .unwrap();
    let (diagnostics, _recorder) = test_endpoint_diagnostics(AtofEndpointTransport::Websocket);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let (exited_tx, exited_rx) = std::sync::mpsc::channel();
    let worker = std::thread::spawn(move || {
        run_endpoint_worker(0, endpoint, rx, diagnostics);
        exited_tx.send(()).unwrap();
    });
    pinged_rx
        .recv_timeout(std::time::Duration::from_secs(30))
        .unwrap();
    // Let the sink read the last pings.
    std::thread::sleep(std::time::Duration::from_millis(500));

    if let Some(event) = event {
        tx.send(EndpointMessage::Event(event)).unwrap();
    }
    let (close_tx, _close_rx) = std::sync::mpsc::channel();
    tx.send(EndpointMessage::Close(close_tx.into())).unwrap();
    let exited = exited_rx.recv_timeout(std::time::Duration::from_secs(30));
    drop(release_tx);
    assert!(exited.is_ok(), "the worker waited for the collector");
    worker.join().unwrap();
    server.join().unwrap();
}

/// The count of queued pongs may only restart when they are known to have gone out. Starting it
/// again too early would let them pile up.
#[test]
fn websocket_pong_count_restarts_only_after_a_finished_send() {
    enable_operational_logs();
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let url = format!("ws://{}", listener.local_addr().unwrap());
        // Reads two events, and then keeps the connection open without reading.
        let server = tokio::spawn(async move {
            let mut socket = accept_websocket(&listener).await;
            for _ in 0..2 {
                socket.next().await.unwrap().unwrap();
            }
            std::future::pending::<()>().await;
        });
        let endpoint = validate_endpoint_config(
            AtofEndpointConfig::new(url, AtofEndpointTransport::Websocket)
                .with_timeout_millis(1_000),
        )
        .unwrap();
        let (diagnostics, _recorder) = test_endpoint_diagnostics(AtofEndpointTransport::Websocket);
        let mut socket = Some(connect_websocket(&endpoint).await.unwrap());
        // How much goes out before the unread events fill the connection depends on the system.
        let large = format!("\"{}\"", "x".repeat(1024 * 1024));
        let mut unfinished = false;
        for step in 0..130 {
            let events = match step {
                0 => vec![],
                1 => vec!["1".to_string(), "2".to_string()],
                _ => vec![large.clone()],
            };
            let mut retry = WebSocketRetryState {
                queued_pongs: 5,
                ..Default::default()
            };
            let mut pending = std::collections::VecDeque::from(events);
            let result = drain_websocket_pending(
                0,
                &endpoint,
                &mut socket,
                &mut pending,
                &mut retry,
                &diagnostics,
            )
            .await;
            assert!(socket.is_some(), "the connection ended");
            assert!(result || step > 1, "a small event did not go out");
            let finished_send = step > 0 && result;
            assert_eq!(retry.queued_pongs, if finished_send { 0 } else { 5 });
            unfinished = !result;
            if unfinished {
                break;
            }
        }
        assert!(unfinished, "every event went out");
        server.abort();
    });
}

#[test]
fn websocket_error_detail_omits_the_endpoint_url() {
    use tokio_tungstenite::tungstenite::Error;
    use tokio_tungstenite::tungstenite::error::UrlError;
    assert_eq!(
        websocket_error_detail(&Error::Url(UrlError::UnableToConnect(
            "ws://127.0.0.1:1/events?token=secret".into()
        ))),
        "unable to connect"
    );
    assert_eq!(
        websocket_error_detail(&Error::Url(UrlError::UnsupportedUrlScheme)),
        "URL error: URL scheme not supported"
    );
    assert_eq!(
        websocket_error_detail(&Error::Io(std::io::ErrorKind::ConnectionRefused.into())),
        "IO error: connection refused"
    );
}

#[test]
fn websocket_helpers_cover_invalid_headers_and_timeout_reconnect_path() {
    enable_operational_logs();
    let endpoint = validate_endpoint_config(AtofEndpointConfig {
        url: "ws://127.0.0.1:9/events".into(),
        transport: AtofEndpointTransport::Websocket,
        headers: std::collections::HashMap::new(),
        header_env: std::collections::HashMap::new(),
        header_file: std::collections::HashMap::new(),
        timeout_millis: 1,
        field_name_policy: AtofEndpointFieldNamePolicy::Preserve,
        allow_insecure: false,
    })
    .unwrap();
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        assert!(connect_websocket(&endpoint).await.is_err());

        let (diagnostics, recorder) = test_endpoint_diagnostics(AtofEndpointTransport::Websocket);
        let mut socket = None;
        let mut pending = std::collections::VecDeque::from(["{\"kind\":\"mark\"}".to_string()]);
        let mut retry = WebSocketRetryState::default();
        assert!(
            !drain_websocket_pending(
                0,
                &endpoint,
                &mut socket,
                &mut pending,
                &mut retry,
                &diagnostics
            )
            .await
        );
        assert_eq!(pending.len(), 1);
        assert_eq!(retry.attempts, 1);
        assert_eq!(
            diagnostic_count(&recorder, "atof.stream_connection_failed"),
            1
        );
        assert!(
            diagnostic_message(&recorder, "atof.stream_connection_failed")
                .starts_with("ATOF websocket stream to http://127.0.0.1:0 could not connect: ")
        );
    });
}

#[test]
fn endpoint_validation_helpers_cover_header_retry_and_collision_edges() {
    enable_operational_logs();

    let invalid_name = std::collections::HashMap::from([("bad header".into(), "value".into())]);
    assert!(resolved_header_map(&invalid_name, &std::collections::HashMap::new()).is_err());

    let invalid_value = std::collections::HashMap::from([("x-test".into(), "bad\nvalue".into())]);
    assert!(resolved_header_map(&invalid_value, &std::collections::HashMap::new()).is_err());

    let headers = std::collections::HashMap::from([("x-test".into(), "value".into())]);
    let header_env = std::collections::HashMap::from([("x-test".into(), "UNUSED_ENV".into())]);
    assert!(resolved_header_map(&headers, &header_env).is_err());

    let (diagnostics, recorder) = test_endpoint_diagnostics(AtofEndpointTransport::Websocket);
    let mut retry = WebSocketRetryState::default();
    retry.record_failure(
        7,
        &diagnostics,
        "could not connect: refused",
        Operation::Connect,
        FailureClass::Unavailable,
    );
    retry.record_failure(
        7,
        &diagnostics,
        "could not connect: refused",
        Operation::Connect,
        FailureClass::Unavailable,
    );
    assert_eq!(retry.attempts, 2);
    assert_eq!(
        diagnostic_count(&recorder, "atof.stream_connection_failed"),
        2
    );
    assert!(retry.warning_emitted);
    retry.record_recovered(7);
    assert_eq!(retry.attempts, 0);
    assert!(!retry.warning_emitted);
    assert!(retry.access_validated);
    retry.record_recovered(7);

    let object =
        serde_json::Map::from_iter([("key".into(), Json::Null), ("key_2".into(), Json::Null)]);
    assert_eq!(collision_free_key(&object, "new".into()), "new");
    assert_eq!(collision_free_key(&object, "key".into()), "key_3");

    for (transport, name) in [
        (AtofEndpointTransport::HttpPost, "http_post"),
        (AtofEndpointTransport::Websocket, "websocket"),
        (AtofEndpointTransport::Ndjson, "ndjson"),
    ] {
        assert_eq!(AtofEndpointTransport::parse(name), Some(transport));
        assert_eq!(transport.as_str(), name);
    }
    assert_eq!(AtofEndpointTransport::parse("invalid"), None);
}

#[test]
fn ndjson_upload_close_timeout_acknowledges_close() {
    enable_operational_logs();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    for (written, expected_drops) in [(0, 2), (1, 1), (2, 0)] {
        let (diagnostics, recorder) = test_endpoint_diagnostics(AtofEndpointTransport::Ndjson);
        let service = canonical_endpoint_diagnostics(&diagnostics);
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        let reported = Arc::new(std::sync::atomic::AtomicBool::new(false));
        runtime.block_on(async {
            let request = tokio::spawn(std::future::pending());
            let task = request.abort_handle();
            finish_ndjson_upload(
                0,
                request,
                Duration::from_millis(1),
                ControlAck {
                    sender: done_tx,
                    reported: Some(Arc::clone(&reported)),
                },
                &diagnostics,
                2,
                &AtomicU64::new(written),
            )
            .await;
            assert!(task.is_finished());
        });
        done_rx.recv_timeout(Duration::from_secs(1)).unwrap();
        // The caller can also time out waiting for the same close.
        record_control_failure(
            &diagnostics,
            Some(&reported),
            Operation::Close,
            Unacknowledged::Timeout,
        );
        let snapshot = service
            .snapshot(&Default::default())
            .unwrap()
            .to_snapshot()
            .unwrap();
        assert_eq!(snapshot.events.len(), 1 + usize::from(expected_drops > 0));
        let close = snapshot
            .events
            .iter()
            .find(|event| event.code() == "exporter_delivery.close_failed")
            .unwrap();
        assert_eq!(close.count.get(), 1);
        assert_eq!(close.classification.failure_class(), Some("timeout"));
        let dropped = snapshot
            .events
            .iter()
            .find(|event| event.code() == "exporter_delivery.events_dropped");
        assert_eq!(dropped.map_or(0, |event| event.count.get()), expected_drops);
        assert_eq!(
            diagnostic_count(&recorder, "atof.stream_delivery_failed"),
            0
        );
        assert_eq!(
            diagnostic_message(&recorder, "atof.stream_close_failed"),
            "ATOF ndjson stream to http://127.0.0.1:0 did not finish its upload within 1 ms"
        );
    }
}

#[test]
fn ndjson_upload_completion_reports_success_http_upload_and_task_failures() {
    enable_operational_logs();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    let (diagnostics, recorder) = test_endpoint_diagnostics(AtofEndpointTransport::Ndjson);

    let ok = "HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    let unavailable =
        "HTTP/1.1 503 Service Unavailable\r\nContent-Length: 0\r\nConnection: close\r\n\r\n";
    for (response, queued, written) in [(ok, 3, 1), (unavailable, 0, 0), (unavailable, 3, 3)] {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let url = format!("http://{}", listener.local_addr().unwrap());
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = read_http_request(&mut stream);
            stream.write_all(response.as_bytes()).unwrap();
        });
        runtime.block_on(async {
            let request = tokio::spawn(async move { reqwest::get(url).await });
            let (done_tx, done_rx) = std::sync::mpsc::channel();
            finish_ndjson_upload(
                2,
                request,
                std::time::Duration::from_secs(5),
                done_tx.into(),
                &diagnostics,
                queued,
                &std::sync::atomic::AtomicU64::new(written),
            )
            .await;
            done_rx
                .recv_timeout(std::time::Duration::from_secs(1))
                .unwrap();
        });
        server.join().unwrap();
    }
    assert_eq!(
        diagnostic_count(&recorder, "atof.stream_delivery_failed"),
        3
    );
    assert_eq!(
        diagnostic_message(&recorder, "atof.stream_delivery_failed"),
        "ATOF ndjson stream to http://127.0.0.1:0 returned status 503 Service Unavailable"
    );
    assert_eq!(diagnostic_count(&recorder, "atof.stream_events_dropped"), 2);
    assert_eq!(
        diagnostic_message(&recorder, "atof.stream_events_dropped"),
        "ATOF ndjson stream to http://127.0.0.1:0 ended upload with events queued"
    );

    runtime.block_on(async {
        let upload_error = tokio::spawn(async { reqwest::get("http://127.0.0.1:0").await });
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        finish_ndjson_upload(
            3,
            upload_error,
            std::time::Duration::from_secs(5),
            done_tx.into(),
            &diagnostics,
            2,
            &std::sync::atomic::AtomicU64::new(2),
        )
        .await;
        done_rx
            .recv_timeout(std::time::Duration::from_secs(1))
            .unwrap();
        assert_eq!(
            diagnostic_count(&recorder, "atof.stream_delivery_failed"),
            5
        );

        let task_error = tokio::spawn(async {
            std::future::pending::<reqwest::Result<reqwest::Response>>().await
        });
        task_error.abort();
        let (done_tx, done_rx) = std::sync::mpsc::channel();
        finish_ndjson_upload(
            4,
            task_error,
            std::time::Duration::from_secs(5),
            done_tx.into(),
            &diagnostics,
            1,
            &std::sync::atomic::AtomicU64::new(1),
        )
        .await;
        done_rx
            .recv_timeout(std::time::Duration::from_secs(1))
            .unwrap();
        assert_eq!(
            diagnostic_count(&recorder, "atof.stream_delivery_failed"),
            6
        );
        assert!(
            diagnostic_message(&recorder, "atof.stream_delivery_failed")
                .contains("lost its upload task: ")
        );
    });
}

struct UnresponsiveServer {
    address: std::net::SocketAddr,
    stop: std::sync::mpsc::Sender<()>,
    thread: std::thread::JoinHandle<()>,
}

impl UnresponsiveServer {
    fn start() -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let (stop, stop_rx) = std::sync::mpsc::channel::<()>();
        let thread = std::thread::spawn(move || {
            let mut held = Vec::new();
            while matches!(
                stop_rx.try_recv(),
                Err(std::sync::mpsc::TryRecvError::Empty)
            ) {
                let (stream, _) = listener.accept().unwrap();
                held.push(stream);
            }
        });
        Self {
            address,
            stop,
            thread,
        }
    }

    fn stop(self) {
        self.stop.send(()).unwrap();
        drop(std::net::TcpStream::connect(self.address).unwrap());
        self.thread.join().unwrap();
    }
}

#[test]
fn delivered_stream_events_record_no_runtime_diagnostics() {
    enable_operational_logs();
    let (url, captures) = start_http_capture_server(2);
    let exporter = AtofExporter::new(AtofExporterConfig::new().with_stream_sink(
        AtofStreamSinkConfig::new(url, AtofEndpointTransport::HttpPost),
    ))
    .map(|exporter| exporter.with_host(crate::test_support::detached_host()))
    .unwrap();
    assert!(exporter.runtime_diagnostics().entries().is_empty());
    let subscriber = exporter.subscriber();
    subscriber(&make_mark_event("first"));
    subscriber(&make_mark_event("second"));
    exporter.force_flush().unwrap();
    exporter.shutdown().unwrap();
    assert_eq!(wait_for_captures(&captures, 2).len(), 2);
    assert!(exporter.runtime_diagnostics().entries().is_empty());
}

#[test]
fn rejected_http_post_events_record_delivery_failures() {
    enable_operational_logs();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let origin = format!("http://{}", listener.local_addr().unwrap());
    let url = format!("{origin}/events");
    let failures = [
        ("401 Unauthorized", "authentication"),
        ("403 Forbidden", "permission_denied"),
        ("429 Too Many Requests", "resource_exhausted"),
        ("503 Service Unavailable", "unavailable"),
        ("504 Gateway Timeout", "timeout"),
        ("500 Internal Server Error", "execution_failed"),
    ];
    let server = std::thread::spawn(move || {
        for (status, _) in failures {
            let (mut stream, _) = listener.accept().unwrap();
            let _ = read_http_request(&mut stream);
            write!(
                stream,
                "HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
            )
            .unwrap();
        }
    });
    let service = crate::delivery_diagnostics::test_context();
    let delivery = DeliveryDiagnostics::with_context(
        Some(&service),
        "observability.atof.delivery",
        &[Operation::Export, Operation::DropEvents],
    );
    let exporter = AtofExporter::new_with_plaintext_policy(
        AtofExporterConfig::new().with_stream_sink(
            AtofStreamSinkConfig::new(url, AtofEndpointTransport::HttpPost)
                .with_timeout_millis(5_000),
        ),
        &PlaintextPolicy::LoopbackOnly,
        None,
        delivery,
    )
    .map(|exporter| exporter.with_host(crate::test_support::detached_host()))
    .unwrap();
    let subscriber = exporter.subscriber();
    for _ in failures {
        subscriber(&make_mark_event("event"));
    }
    exporter.force_flush().unwrap();

    let diagnostics = exporter.runtime_diagnostics();
    let failed = diagnostics.get("atof.stream_delivery_failed").unwrap();
    assert_eq!(failed.count, failures.len() as u64);
    for (status, _) in failures {
        assert!(failed.message.contains(&format!(
            "ATOF http_post stream to {origin} returned status {status}"
        )));
    }
    assert_eq!(diagnostics.entries().len(), 1);
    let snapshot = service
        .snapshot(&Default::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    assert_eq!(snapshot.events.len(), failures.len() * 2);
    for code in [
        "exporter_delivery.export_failed",
        "exporter_delivery.events_dropped",
    ] {
        for (_, class) in failures {
            assert_eq!(
                snapshot
                    .events
                    .iter()
                    .filter(|event| {
                        event.code() == code
                            && event.classification.failure_class() == Some(class)
                            && event.count.get() == 1
                    })
                    .count(),
                1,
            );
        }
    }
    assert!(!serde_json::to_string(&snapshot).unwrap().contains(&origin));
    exporter.shutdown().unwrap();
    server.join().unwrap();
}

#[test]
fn websocket_close_without_a_handshake_drops_pending_events() {
    enable_operational_logs();
    let server = UnresponsiveServer::start();
    let address = server.address;
    let endpoint = validate_endpoint_config(
        AtofEndpointConfig::new(format!("ws://{address}"), AtofEndpointTransport::Websocket)
            .with_timeout_millis(200),
    )
    .unwrap();
    let recorder = ExporterRuntimeDiagnosticsRecorder::new(None)
        .with_host(crate::test_support::detached_host());
    let diagnostics = EndpointDiagnostics {
        recorder: recorder.clone(),
        transport: AtofEndpointTransport::Websocket,
        origin: endpoint.origin.clone(),
    };
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let worker = std::thread::spawn(move || run_endpoint_worker(0, endpoint, rx, diagnostics));
    tx.send(EndpointMessage::Event("{\"kind\":\"first\"}".into()))
        .unwrap();
    tx.send(EndpointMessage::Event("{\"kind\":\"second\"}".into()))
        .unwrap();
    let (close_tx, _close_rx) = std::sync::mpsc::channel();
    tx.send(EndpointMessage::Close(close_tx.into())).unwrap();
    worker.join().unwrap();

    let snapshot = recorder.snapshot();
    let dropped = snapshot.get("atof.stream_events_dropped").unwrap();
    assert_eq!(dropped.count, 2);
    assert_eq!(
        dropped.message,
        format!("ATOF websocket stream to ws://{address} closed with undelivered events")
    );
    assert_eq!(
        snapshot.get("atof.stream_connection_failed").unwrap().count,
        4
    );
    server.stop();
}

fn canonical_endpoint_diagnostics(
    diagnostics: &EndpointDiagnostics,
) -> nemo_relay_diagnostics::Diagnostics {
    let service = crate::delivery_diagnostics::test_context();
    diagnostics
        .recorder
        .bind_delivery(DeliveryDiagnostics::with_context(
            Some(&service),
            "observability.atof.delivery",
            &[
                Operation::Export,
                Operation::DropEvents,
                Operation::Flush,
                Operation::Close,
            ],
        ));
    service
}

fn assert_endpoint_observations(
    service: &nemo_relay_diagnostics::Diagnostics,
    expected: &[(&str, &str)],
) {
    let snapshot = service
        .snapshot(&Default::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    assert_eq!(snapshot.events.len(), expected.len());
    for &(code, class) in expected {
        let code = format!("exporter_delivery.{code}");
        assert_eq!(
            snapshot
                .events
                .iter()
                .filter(|event| {
                    event.code() == code
                        && event.classification.failure_class() == Some(class)
                        && event.count.get() == 1
                })
                .count(),
            1,
            "{:?}",
            snapshot.events
        );
    }
}

#[test]
fn canonical_atof_control_failure_records_once_across_worker_and_caller() {
    let service = crate::delivery_diagnostics::test_context();
    let (diagnostics, _) = test_endpoint_diagnostics(AtofEndpointTransport::Ndjson);
    diagnostics
        .recorder
        .bind_delivery(DeliveryDiagnostics::with_context(
            Some(&service),
            "observability.atof.delivery",
            &[Operation::Close],
        ));
    let reported = std::sync::atomic::AtomicBool::new(false);
    std::thread::scope(|scope| {
        for failure in [Unacknowledged::Timeout, Unacknowledged::WorkerStopped] {
            let diagnostics = &diagnostics;
            let reported = &reported;
            scope.spawn(move || {
                record_control_failure(diagnostics, Some(reported), Operation::Close, failure);
            });
        }
    });
    let snapshot = service
        .snapshot(&Default::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    assert_eq!(snapshot.events.len(), 1);
    assert_eq!(snapshot.events[0].code(), "exporter_delivery.close_failed");
}

#[test]
fn canonical_atof_file_failure_is_counted_at_write_and_survives_teardown() {
    let directory = tempfile::tempdir().unwrap();
    let service = crate::delivery_diagnostics::test_context();
    let delivery = DeliveryDiagnostics::with_context(
        Some(&service),
        "observability.atof.delivery",
        &[Operation::Write, Operation::DropEvents],
    );
    let exporter = AtofExporter::new_with_plaintext_policy(
        AtofExporterConfig::new()
            .with_output_directory(directory.path())
            .with_filename("private-atof-output"),
        &PlaintextPolicy::LoopbackOnly,
        None,
        delivery,
    )
    .unwrap()
    .with_host(crate::test_support::detached_host());
    let mut read_only = File::open(exporter.path().unwrap()).unwrap();
    // A write on a read-only descriptor is PermissionDenied on Windows and
    // may be reported as a generic I/O error on Unix.
    let native_error = read_only.write_all(b"read-only").unwrap_err();
    let expected_class = match native_error.kind() {
        std::io::ErrorKind::PermissionDenied => "permission_denied",
        _ => "io",
    };
    exporter.state.lock().unwrap().writer = Some(read_only);
    let subscriber = exporter.subscriber();
    subscriber(&make_mark_event("private-event-payload"));
    subscriber(&make_mark_event("second event"));
    assert!(matches!(
        exporter.shutdown(),
        Err(AtofExporterError::StoredFailure { .. })
    ));
    subscriber(&make_mark_event("after shutdown"));
    drop(subscriber);
    drop(exporter);
    let snapshot = service
        .snapshot(&Default::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    assert_eq!(snapshot.events.len(), 3);
    for (event, class) in snapshot.events[1..]
        .iter()
        .zip([expected_class, "invalid_state"])
    {
        assert_eq!(event.code(), "exporter_delivery.events_dropped");
        assert_eq!(event.classification.failure_class(), Some(class));
        assert_eq!(event.count.get(), 1);
    }
    assert_eq!(
        snapshot.events[0].code(),
        "exporter_delivery.file_write_failed"
    );
    assert_eq!(
        snapshot.events[0].classification.failure_class(),
        Some(expected_class)
    );
    assert!(snapshot.components[0].closed_at.is_some());
    let json = serde_json::to_string(&snapshot).unwrap();
    assert!(!json.contains("private-atof-output"));
    assert!(!json.contains("private-event-payload"));
}

#[test]
fn http_post_timeout_records_an_attempt_and_one_discarded_event() {
    let server = UnresponsiveServer::start();
    let endpoint = validate_endpoint_config(
        AtofEndpointConfig::new(
            format!("http://{}/private-path", server.address),
            AtofEndpointTransport::HttpPost,
        )
        .with_timeout_millis(100),
    )
    .unwrap();
    let (diagnostics, _) = test_endpoint_diagnostics(AtofEndpointTransport::HttpPost);
    let service = canonical_endpoint_diagnostics(&diagnostics);
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    tx.send(EndpointMessage::Event("{}".into())).unwrap();
    let (close_tx, close_rx) = std::sync::mpsc::channel();
    tx.send(EndpointMessage::Close(close_tx.into())).unwrap();
    tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(run_http_post_endpoint(0, endpoint, rx, &diagnostics));
    close_rx.try_recv().unwrap();
    server.stop();
    assert_endpoint_observations(
        &service,
        &[("export_failed", "timeout"), ("events_dropped", "timeout")],
    );
}

#[test]
fn websocket_retry_evidence_distinguishes_connection_and_send_failures() {
    use tokio_tungstenite::tungstenite::{Error, Message, http::Response};

    let (diagnostics, recorder) = test_endpoint_diagnostics(AtofEndpointTransport::Websocket);
    let service = crate::delivery_diagnostics::test_context();
    diagnostics
        .recorder
        .bind_delivery(DeliveryDiagnostics::with_context(
            Some(&service),
            "observability.atof.delivery",
            &[Operation::Connect, Operation::Export],
        ));
    let mut retry = WebSocketRetryState::default();
    for (operation, error) in [
        (Operation::Connect, Error::AlreadyClosed),
        (
            Operation::Connect,
            Error::Io(std::io::ErrorKind::ConnectionRefused.into()),
        ),
        (
            Operation::Connect,
            Error::Http(Box::new(
                Response::builder().status(403).body(None).unwrap(),
            )),
        ),
        (
            Operation::Connect,
            Error::Utf8("private-socket-message".into()),
        ),
        (
            Operation::Export,
            Error::Io(std::io::ErrorKind::TimedOut.into()),
        ),
        (
            Operation::Export,
            Error::WriteBufferFull(Box::new(Message::Text("private-message-body".into()))),
        ),
    ] {
        retry.record_failure(
            0,
            &diagnostics,
            &websocket_error_detail(&error),
            operation,
            websocket_class(&error),
        );
    }
    let snapshot = service
        .snapshot(&Default::default())
        .unwrap()
        .to_snapshot()
        .unwrap();
    let observed = snapshot
        .events
        .iter()
        .map(|event| (event.code(), event.classification.failure_class().unwrap()))
        .collect::<Vec<_>>();
    assert_eq!(
        observed,
        [
            ("exporter_delivery.connect_failed", "unavailable"),
            ("exporter_delivery.connect_failed", "unavailable"),
            ("exporter_delivery.connect_failed", "permission_denied"),
            ("exporter_delivery.connect_failed", "execution_failed"),
            ("exporter_delivery.export_failed", "timeout"),
            ("exporter_delivery.export_failed", "resource_exhausted"),
        ]
    );
    assert!(snapshot.events.iter().all(|event| event.count.get() == 1));
    assert!(
        !serde_json::to_string(&snapshot)
            .unwrap()
            .contains("private-")
    );
    assert_eq!(
        diagnostic_count(&recorder, "atof.stream_connection_failed"),
        6
    );
    assert_eq!(diagnostic_count(&recorder, "atof.stream_events_dropped"), 0);
}
