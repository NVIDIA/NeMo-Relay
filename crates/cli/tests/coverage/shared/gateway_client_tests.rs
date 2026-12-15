// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::io::{Read, Write};
use std::net::TcpListener;
use std::sync::mpsc;
use std::thread;
use std::time::Duration;

use super::*;
use crate::test_support::{EnvScope, header, read_headers};

fn serve_once(response: &[u8]) -> (String, mpsc::Receiver<Vec<u8>>, thread::JoinHandle<()>) {
    let response = response.to_vec();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (sender, receiver) = mpsc::channel();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let mut request = Vec::new();
        let mut buffer = [0_u8; 1024];
        while !request.windows(4).any(|window| window == b"\r\n\r\n") {
            match stream.read(&mut buffer) {
                Ok(0) => break,
                Ok(read) => request.extend_from_slice(&buffer[..read]),
                Err(error)
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) =>
                {
                    break;
                }
                Err(error) => panic!("failed to read request: {error}"),
            }
        }
        let _ = sender.send(request);
        stream.write_all(&response).unwrap();
    });
    (url, receiver, server)
}

fn serve_verified_shutdown(
    key: crate::configuration::BootstrapChallengeKey,
    response: &[u8],
) -> (String, mpsc::Receiver<String>, thread::JoinHandle<()>) {
    let response = response.to_vec();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (sender, receiver) = mpsc::channel();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(2)))
            .unwrap();
        let challenge = read_headers(&mut stream);
        let nonce = header(&challenge, "x-nemo-relay-bootstrap-nonce");
        let proof = key.proof(
            &crate::gateway::client::listener_fingerprint(
                "fingerprint",
                listener.local_addr().unwrap(),
                "test-instance",
            ),
            &nonce,
        );
        let body = format!(
            "{{\"status\":\"ok\",\"service\":\"nemo-relay\",\"version\":\"{}\",\"bootstrap_protocol\":{},\"instance_id\":\"test-instance\"}}",
            env!("CARGO_PKG_VERSION"),
            BOOTSTRAP_PROTOCOL_VERSION
        );
        stream
            .write_all(
                format!(
                    "HTTP/1.1 200 OK\r\nX-NeMo-Relay-Bootstrap-Proof: {proof}\r\nContent-Length: {}\r\nConnection: keep-alive\r\n\r\n{body}",
                    body.len()
                )
                .as_bytes(),
            )
            .unwrap();
        let _ = sender.send(read_headers(&mut stream));
        stream.write_all(&response).unwrap();
    });
    (url, receiver, server)
}

#[test]
fn shutdown_request_sends_the_private_token_and_accepts_no_content() {
    let temp = tempfile::tempdir().unwrap();
    let _environment = EnvScope::set(&[
        ("XDG_CONFIG_HOME", Some(temp.path().as_os_str())),
        ("HOME", Some(temp.path().as_os_str())),
    ]);
    let key = crate::configuration::BootstrapChallengeKey::load().unwrap();
    let (url, request, server) = serve_verified_shutdown(
        key,
        b"HTTP/1.1 204 No Content\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
    );

    request_shutdown(&url, "fingerprint", "private-token").unwrap();

    let request = request.recv_timeout(Duration::from_secs(2)).unwrap();
    assert!(
        request.starts_with("POST /bootstrap/shutdown HTTP/1.1"),
        "{request}"
    );
    assert!(
        request.contains("X-NeMo-Relay-Bootstrap-Token: private-token"),
        "{request}"
    );
    server.join().unwrap();
}

#[test]
fn shutdown_request_reports_rejection_without_hiding_the_status() {
    let temp = tempfile::tempdir().unwrap();
    let _environment = EnvScope::set(&[
        ("XDG_CONFIG_HOME", Some(temp.path().as_os_str())),
        ("HOME", Some(temp.path().as_os_str())),
    ]);
    let key = crate::configuration::BootstrapChallengeKey::load().unwrap();
    let (url, _, server) = serve_verified_shutdown(
        key,
        b"HTTP/1.1 403 Forbidden\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
    );

    let error = request_shutdown(&url, "fingerprint", "wrong-token").unwrap_err();

    assert!(error.contains("rejected shutdown"), "{error}");
    assert!(error.contains("HTTP/1.1 403 Forbidden"), "{error}");
    server.join().unwrap();
}

#[test]
fn shutdown_request_rejects_a_malformed_http_response() {
    let temp = tempfile::tempdir().unwrap();
    let _environment = EnvScope::set(&[
        ("XDG_CONFIG_HOME", Some(temp.path().as_os_str())),
        ("HOME", Some(temp.path().as_os_str())),
    ]);
    let key = crate::configuration::BootstrapChallengeKey::load().unwrap();
    let (url, _, server) = serve_verified_shutdown(key, b"not-http");

    let error = request_shutdown(&url, "fingerprint", "private-token").unwrap_err();

    assert!(error.contains("malformed shutdown response"), "{error}");
    server.join().unwrap();
}

#[test]
fn shutdown_request_reports_connection_failure() {
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    drop(listener);

    let error = request_shutdown(&url, "fingerprint", "private-token").unwrap_err();

    assert!(error.contains("failed to connect"), "{error}");
}

#[test]
fn health_probe_classifies_invalid_and_malformed_endpoints_as_unavailable_or_foreign() {
    assert_eq!(probe("not a URL", None), RelayHealth::Unavailable);

    let (url, _, server) = serve_once(b"not-http");
    assert_eq!(probe(&url, None), RelayHealth::Foreign);
    server.join().unwrap();

    let body = format!(
        r#"{{"status":"starting","service":"nemo-relay","version":"{}","bootstrap_protocol":{}}}"#,
        env!("CARGO_PKG_VERSION"),
        BOOTSTRAP_PROTOCOL_VERSION
    );
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{body}",
        body.len()
    );
    let (url, _, server) = serve_once(response.as_bytes());
    assert_eq!(probe(&url, None), RelayHealth::Foreign);
    server.join().unwrap();
}

#[test]
fn gateway_stop_does_not_assume_an_older_gateway_is_standalone() {
    let body = serde_json::json!({
        "service": "nemo-relay",
        "status": "ok",
        "instance_id": "older-gateway",
        "bootstrap_protocol": BOOTSTRAP_PROTOCOL_VERSION,
    })
    .to_string();
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let (url, _, server) = serve_once(response.as_bytes());
    assert_eq!(listener_kind(loopback_bind(&url).unwrap()), None);
    server.join().unwrap();
}

#[test]
fn listener_inspection_requires_a_proof_even_for_a_relay_health_response() {
    let temp = tempfile::tempdir().unwrap();
    let _environment = EnvScope::set(&[
        ("XDG_CONFIG_HOME", Some(temp.path().as_os_str())),
        ("HOME", Some(temp.path().as_os_str())),
    ]);
    BootstrapChallengeKey::load().unwrap();
    let body = serde_json::json!({
        "status": "ok",
        "service": "nemo-relay",
        "bootstrap_protocol": BOOTSTRAP_PROTOCOL_VERSION,
        "instance_id": "unverified-listener"
    })
    .to_string();
    let response = format!(
        "HTTP/1.1 200 OK\r\nContent-Length: {}\r\n\r\n{body}",
        body.len()
    );
    let (url, _, server) = serve_once(response.as_bytes());
    assert_eq!(inspect_listener(&url), RelayHealth::Foreign);
    server.join().unwrap();
}

#[test]
fn loopback_helpers_normalize_localhost_and_ipv6_authorities() {
    assert_eq!(
        loopback_bind("http://localhost:47632").unwrap(),
        "127.0.0.1:47632".parse().unwrap()
    );
    assert_eq!(loopback_authority("::1", 47632), "[::1]:47632");
}

#[test]
fn gateway_client_rejects_non_loopback_urls_and_classifies_health_payloads() {
    for url in [
        "https://127.0.0.1:47632",
        "http://example.test:47632",
        "http://127.0.0.1",
    ] {
        assert!(parse_loopback_url(url).is_err(), "{url}");
    }
    assert_eq!(
        http_header(b"HTTP/1.1 200 OK\r\nX-Test: value\r\n", "x-test"),
        Some("value")
    );
    assert_eq!(http_status(b"HTTP/1.1 204 No Content"), Some(204));
    assert_eq!(http_status(b"HTTP/2 200"), None);

    let body = format!(
        r#"{{"status":"ok","service":"nemo-relay","bootstrap_protocol":{},"instance_id":"instance-1"}}"#,
        BOOTSTRAP_PROTOCOL_VERSION
    );
    assert_eq!(
        classify_health_response(b"HTTP/1.1 200 OK", body.as_bytes(), None),
        (RelayHealth::Compatible, Some("instance-1".into()))
    );
    assert_eq!(
        classify_health_response(b"HTTP/1.1 409 Conflict", body.as_bytes(), None),
        (RelayHealth::Incompatible, None)
    );
    assert_eq!(
        classify_health_response(
            b"HTTP/1.1 200 OK",
            br#"{"status":"ok","service":"other"}"#,
            None,
        ),
        (RelayHealth::Foreign, None)
    );
}

#[test]
fn http_message_reader_enforces_verified_transport_boundaries() {
    let mut response = std::io::Cursor::new(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok");
    assert_eq!(
        read_http_message(&mut response, 2).unwrap(),
        (
            b"HTTP/1.1 200 OK\r\nContent-Length: 2".to_vec(),
            b"ok".to_vec()
        )
    );
    for response in [
        b"HTTP/1.1 200 OK\r\nTransfer-Encoding: chunked\r\n\r\n".as_slice(),
        b"HTTP/1.1 200 OK\r\n\r\n".as_slice(),
        b"HTTP/1.1 200 OK\r\nContent-Length: invalid\r\n\r\n".as_slice(),
    ] {
        assert!(read_http_message(&mut std::io::Cursor::new(response), 2).is_err());
    }
    assert!(
        read_http_message(
            &mut std::io::Cursor::new(b"HTTP/1.1 200 OK\r\nContent-Length: 3\r\n\r\nok"),
            2,
        )
        .is_err()
    );
    assert!(connect_loopback(std::iter::empty(), Duration::from_millis(1), None).is_err());
}

#[test]
fn gateway_client_helpers_reject_invalid_protocol_details() {
    assert_eq!(
        VerifiedHttpError::before_payload("before").to_string(),
        "before"
    );
    assert_eq!(
        VerifiedHttpError::after_payload("after").to_string(),
        "after"
    );
    assert!(
        VerifiedHttpError::missing_fingerprint()
            .to_string()
            .contains("missing its bootstrap fingerprint")
    );
    assert_eq!(http_header(b"Header-without-value\r\n", "header"), None);
    assert_eq!(http_header(b"X-Test: \xff\r\n", "x-test"), None);
    for response in [
        b"".as_slice(),
        b"HTTP/2 200 OK".as_slice(),
        b"HTTP/1.1 not-a-status".as_slice(),
        b"NOT HTTP".as_slice(),
    ] {
        assert_eq!(http_status(response), None, "{response:?}");
    }

    assert_eq!(split_http_response(b"invalid"), None);
    assert_eq!(
        split_http_response(b"HTTP/1.1 200 OK\r\n\r\nbody"),
        Some((&b"HTTP/1.1 200 OK"[..], &b"body"[..]))
    );
    assert_eq!(
        parse_loopback_url("http://[::1]:47632").unwrap(),
        ("::1".to_string(), 47632)
    );
    assert!(loopback_bind("http://[::1]:47632").is_ok());
}

#[test]
fn health_response_validation_rejects_every_untrusted_shape() {
    let valid = format!(
        r#"{{"status":"ok","service":"nemo-relay","bootstrap_protocol":{},"instance_id":"instance-1"}}"#,
        BOOTSTRAP_PROTOCOL_VERSION
    );
    let headers = b"HTTP/1.1 200 OK";
    for body in [
        b"not-json".as_slice(),
        br#"{"status":"ok","service":"nemo-relay"}"#.as_slice(),
        br#"{"status":"starting","service":"nemo-relay","bootstrap_protocol":1}"#.as_slice(),
        br#"{"status":"ok","service":"nemo-relay","bootstrap_protocol":1,"instance_id":""}"#
            .as_slice(),
    ] {
        assert_eq!(
            classify_health_response(headers, body, None),
            (RelayHealth::Foreign, None),
            "{body:?}"
        );
    }
    let too_long = format!(
        r#"{{"status":"ok","service":"nemo-relay","bootstrap_protocol":{},"instance_id":"{}"}}"#,
        BOOTSTRAP_PROTOCOL_VERSION,
        "x".repeat(129)
    );
    assert_eq!(
        classify_health_response(headers, too_long.as_bytes(), None),
        (RelayHealth::Foreign, None)
    );

    let temp = tempfile::tempdir().unwrap();
    let _environment = EnvScope::set(&[
        ("XDG_CONFIG_HOME", Some(temp.path().as_os_str())),
        ("HOME", Some(temp.path().as_os_str())),
    ]);
    let key = crate::configuration::BootstrapChallengeKey::load().unwrap();
    assert_eq!(
        classify_health_response(
            headers,
            valid.as_bytes(),
            Some((
                "fingerprint",
                "nonce",
                &key,
                "127.0.0.1:1234".parse().unwrap()
            ))
        ),
        (RelayHealth::Foreign, None)
    );
    let invalid_proof = "HTTP/1.1 200 OK\r\nX-NeMo-Relay-Bootstrap-Proof: invalid\r\n".to_string();
    assert_eq!(
        classify_health_response(
            invalid_proof.as_bytes(),
            valid.as_bytes(),
            Some((
                "fingerprint",
                "nonce",
                &key,
                "127.0.0.1:1234".parse().unwrap()
            )),
        ),
        (RelayHealth::Foreign, None)
    );
    let proof = key.proof(
        &listener_fingerprint(
            "fingerprint",
            "127.0.0.1:1234".parse().unwrap(),
            "instance-1",
        ),
        "nonce",
    );
    let authenticated_headers =
        format!("HTTP/1.1 200 OK\r\nX-NeMo-Relay-Bootstrap-Proof: {proof}\r\n");
    assert_eq!(
        classify_health_response(
            authenticated_headers.as_bytes(),
            valid.as_bytes(),
            Some((
                "fingerprint",
                "nonce",
                &key,
                "127.0.0.1:1234".parse().unwrap()
            )),
        ),
        (RelayHealth::Compatible, Some("instance-1".into()))
    );
}

#[test]
fn http_message_reader_handles_upgrade_and_incomplete_messages() {
    let mut upgraded = std::io::Cursor::new(
        b"HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade\r\n\r\n".to_vec(),
    );
    assert_eq!(
        read_http_message(&mut upgraded, 0).unwrap(),
        (
            b"HTTP/1.1 101 Switching Protocols\r\nConnection: Upgrade".to_vec(),
            Vec::new()
        )
    );
    assert!(read_http_message(&mut std::io::Cursor::new(b""), 1).is_err());
    assert!(
        read_http_message(
            &mut std::io::Cursor::new(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\no"),
            2,
        )
        .is_err()
    );
    let oversized = vec![b'x'; 16 * 1024];
    assert!(read_http_message(&mut std::io::Cursor::new(oversized), 1).is_err());
}

#[test]
fn loopback_url_helpers_cover_address_and_port_rejections() {
    for url in ["http://example.test:80", "http://127.0.0.1", "http://[::1]"] {
        assert!(parse_loopback_url(url).is_err(), "{url}");
    }
    assert_eq!(loopback_authority("localhost", 80), "localhost:80");
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let closed = listener.local_addr().unwrap();
    drop(listener);
    assert!(connect_loopback([closed], Duration::from_millis(5), None).is_err());
}

#[test]
fn verified_hook_payload_is_not_sent_before_the_tls_tunnel_is_authenticated() {
    let temp = tempfile::tempdir().unwrap();
    let _environment = EnvScope::set(&[
        ("XDG_CONFIG_HOME", Some(temp.path().as_os_str())),
        ("HOME", Some(temp.path().as_os_str())),
    ]);
    let key = crate::configuration::BootstrapChallengeKey::load().unwrap();
    crate::gateway::tls::RelayTlsIdentity::load_or_create().unwrap();
    let (url, request, server) = serve_once(
        b"HTTP/1.1 101 Switching Protocols\r\nConnection: upgrade\r\nUpgrade: nemo-relay-tls\r\nContent-Length: 0\r\n\r\n",
    );

    let error = post_verified(
        &url,
        "fingerprint",
        "/hooks/codex",
        &[],
        b"secret-hook-payload",
        Duration::from_secs(2),
        1024,
    )
    .unwrap_err();

    let request = String::from_utf8(request.recv_timeout(Duration::from_secs(2)).unwrap()).unwrap();
    assert!(
        !request
            .to_lowercase()
            .contains(crate::configuration::BOOTSTRAP_CLIENT_TOKEN_HEADER)
    );
    assert!(!request.contains(&key.client_token()));
    assert!(
        !request
            .as_bytes()
            .windows(19)
            .any(|window| window == b"secret-hook-payload")
    );
    assert!(error.to_string().contains("authenticated Relay TLS tunnel"));
    server.join().unwrap();
}

fn assert_stalled_daemon_setup_is_bounded(upgrade: bool, tls_prefix: &'static [u8]) {
    let temp = tempfile::tempdir().unwrap();
    let _environment = EnvScope::set(&[
        ("XDG_CONFIG_HOME", Some(temp.path().as_os_str())),
        ("HOME", Some(temp.path().as_os_str())),
    ]);
    crate::gateway::tls::RelayTlsIdentity::load_or_create().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let (stop, stopped) = mpsc::channel();
    let server = thread::spawn(move || {
        let (mut stream, _) = listener.accept().unwrap();
        stream
            .set_read_timeout(Some(Duration::from_secs(4)))
            .unwrap();
        let request = read_headers(&mut stream);
        if upgrade {
            stream.write_all(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: nemo-relay-tls\r\nContent-Length: 0\r\n\r\n").unwrap();
        }
        // Keep TCP open but withhold either the upgrade or a complete TLS ServerHello.
        // Finish when the client times out and closes its socket.
        stream
            .set_read_timeout(Some(Duration::from_millis(50)))
            .unwrap();
        let mut received = Vec::new();
        let mut prefix_sent = tls_prefix.is_empty();
        while stopped.try_recv().is_err() {
            let mut buffer = [0; 1024];
            match stream.read(&mut buffer) {
                Ok(0) => break,
                Ok(read) => {
                    received.extend_from_slice(&buffer[..read]);
                    if !prefix_sent {
                        // Wait for ClientHello so the upgrade reader cannot consume these bytes.
                        stream.write_all(tls_prefix).unwrap();
                        prefix_sent = true;
                    }
                }
                Err(error)
                    if matches!(
                        error.kind(),
                        std::io::ErrorKind::WouldBlock | std::io::ErrorKind::TimedOut
                    ) => {}
                Err(error) => panic!("stalled server read failed: {error}"),
            }
        }
        (request, received)
    });
    let started = std::time::Instant::now();
    let error = post_daemon_verified(
        &url,
        "/hooks/codex",
        &[(
            BOOTSTRAP_CLIENT_TOKEN_HEADER.into(),
            "private-route-token".into(),
        )],
        b"private-hook-payload",
        Duration::from_secs(2),
        1024,
    )
    .unwrap_err();
    let elapsed = started.elapsed();
    let _ = stop.send(());
    let (request, received) = server.join().unwrap();
    eprintln!("stalled daemon setup upgrade={upgrade} elapsed={elapsed:?}: {error}");
    assert!(
        elapsed >= Duration::from_millis(1800),
        "configured timeout was shortened: {elapsed:?}"
    );
    assert!(
        elapsed < Duration::from_millis(3500),
        "daemon setup repeated the configured timeout: {elapsed:?}: {error}"
    );
    assert!(request.starts_with("GET /bootstrap/tunnel "), "{request}");
    for secret in ["private-route-token", "private-hook-payload"] {
        assert!(!request.contains(secret));
        assert!(
            !received
                .windows(secret.len())
                .any(|bytes| bytes == secret.as_bytes())
        );
    }
    if upgrade {
        assert!(
            !error.readiness_failed(),
            "TLS failure must not permit readiness fallback"
        );
        assert!(
            error.to_string().contains("TLS handshake failed"),
            "{error}"
        );
        assert!(!error.to_string().contains("indeterminate"), "{error}");
        assert!(
            !received.is_empty(),
            "the client must attempt TLS authentication"
        );
    } else {
        assert!(error.to_string().contains("TLS tunnel response"), "{error}");
        assert!(received.is_empty(), "no payload may precede the TLS tunnel");
    }
}

#[test]
fn daemon_hook_stalled_upgrade_uses_one_configured_timeout() {
    assert_stalled_daemon_setup_is_bounded(false, b"");
}

#[test]
fn daemon_hook_stalled_tls_uses_one_configured_timeout() {
    assert_stalled_daemon_setup_is_bounded(true, b"");
}

#[test]
fn daemon_hook_partial_tls_uses_one_configured_timeout() {
    // A handshake record declares four payload bytes, but only one is sent.
    assert_stalled_daemon_setup_is_bounded(true, b"\x16\x03\x03\x00\x04\x02");
}

#[test]
fn verified_transport_reuses_loaded_bootstrap_credentials() {
    let temp = tempfile::tempdir().unwrap();
    let _environment = EnvScope::set(&[
        ("XDG_CONFIG_HOME", Some(temp.path().as_os_str())),
        ("HOME", Some(temp.path().as_os_str())),
    ]);
    crate::configuration::BootstrapChallengeKey::load().unwrap();
    crate::gateway::tls::RelayTlsIdentity::load_or_create().unwrap();

    let first_key = cached_bootstrap_challenge_key(None).unwrap();
    let second_key = cached_bootstrap_challenge_key(None).unwrap();
    assert!(std::sync::Arc::ptr_eq(&first_key, &second_key));

    let first_identity = cached_tls_identity().unwrap();
    let second_identity = cached_tls_identity().unwrap();
    assert!(std::sync::Arc::ptr_eq(&first_identity, &second_identity));
}

#[test]
fn relayed_health_proofs_cannot_authenticate_another_listener_or_instance() {
    let key = BootstrapChallengeKey::from_bytes(b"oracle test key");
    let real = "127.0.0.1:4340".parse().unwrap();
    let squatters = ["127.0.0.1:47632", "127.0.0.2:4340"];
    let proof = key.proof(
        &listener_fingerprint("fingerprint", real, "real-instance"),
        "nonce",
    );
    let headers = format!("HTTP/1.1 200 OK\r\nX-NeMo-Relay-Bootstrap-Proof: {proof}\r\n");
    let body = serde_json::json!({
        "status": "ok", "service": "nemo-relay", "bootstrap_protocol": BOOTSTRAP_PROTOCOL_VERSION,
        "instance_id": "real-instance",
    })
    .to_string();
    assert_eq!(
        classify_health_response(
            headers.as_bytes(),
            body.as_bytes(),
            Some(("fingerprint", "nonce", &key, real))
        )
        .0,
        RelayHealth::Compatible
    );
    for address in squatters {
        assert_eq!(
            classify_health_response(
                headers.as_bytes(),
                body.as_bytes(),
                Some(("fingerprint", "nonce", &key, address.parse().unwrap()))
            )
            .0,
            RelayHealth::Foreign
        );
    }
    let tampered = body.replace("real-instance", "impostor-instance");
    assert_eq!(
        classify_health_response(
            headers.as_bytes(),
            tampered.as_bytes(),
            Some(("fingerprint", "nonce", &key, real))
        )
        .0,
        RelayHealth::Foreign
    );
}

#[test]
fn old_bootstrap_protocol_requests_a_restart_instead_of_gateway_reuse() {
    let body = br#"{"status":"ok","service":"nemo-relay","bootstrap_protocol":3,"instance_id":"old-instance"}"#;
    assert_eq!(
        classify_health_response(b"HTTP/1.1 200 OK", body, None).0,
        RelayHealth::Incompatible
    );
}

#[test]
fn verified_loopback_urls_preserve_an_explicit_default_http_port() {
    assert_eq!(
        parse_loopback_url("http://127.0.0.1:80").unwrap(),
        ("127.0.0.1".into(), 80)
    );
    assert!(parse_loopback_url("http://127.0.0.1").is_err());
}

#[test]
fn daemon_hook_preserves_slow_valid_tls_and_guardrail_budget() {
    let temp = tempfile::tempdir().unwrap();
    let _environment = EnvScope::set(&[
        ("XDG_CONFIG_HOME", Some(temp.path().as_os_str())),
        ("HOME", Some(temp.path().as_os_str())),
    ]);
    let identity = crate::gateway::tls::RelayTlsIdentity::load_or_create().unwrap();
    let config = identity.server_config().unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").unwrap();
    let url = format!("http://{}", listener.local_addr().unwrap());
    let server = thread::spawn(move || {
        let (mut socket, _) = listener.accept().unwrap();
        socket
            .set_read_timeout(Some(Duration::from_secs(5)))
            .unwrap();
        let _ = read_headers(&mut socket);
        socket.write_all(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: nemo-relay-tls\r\nContent-Length: 0\r\n\r\n").unwrap();
        // A short setup-only policy would reject this healthy but delayed handshake.
        thread::sleep(Duration::from_millis(750));
        let connection = rustls::ServerConnection::new(config).unwrap();
        let mut tls = rustls::StreamOwned::new(connection, socket);
        let (headers, body) = read_http_message(&mut tls, 1024).unwrap();
        assert_eq!(http_status(&headers), None);
        assert_eq!(body, b"private-hook-payload");
        thread::sleep(Duration::from_millis(2500));
        tls.write_all(
            b"HTTP/1.1 403 Forbidden\r\nContent-Length: 4\r\nConnection: close\r\n\r\ndeny",
        )
        .unwrap();
        tls.flush().unwrap();
    });
    let response = post_daemon_verified(
        &url,
        "/hooks/codex",
        &[],
        b"private-hook-payload",
        Duration::from_secs(5),
        1024,
    )
    .unwrap();
    assert_eq!(response.status, 403);
    assert_eq!(response.body, b"deny");
    server.join().unwrap();
}
