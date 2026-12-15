// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Authenticated health and shutdown transport for loopback sidecars.

use std::collections::HashMap;
use std::io::{BufWriter, Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream, ToSocketAddrs};
use std::path::PathBuf;
use std::sync::{Arc, Mutex, OnceLock};
use std::time::{Duration, Instant};

use reqwest::Url;
use ring::rand::{SecureRandom, SystemRandom};
use serde_json::Value;

use crate::configuration::BOOTSTRAP_CLIENT_TOKEN_HEADER;
use crate::configuration::BootstrapChallengeKey;

use crate::bootstrap::{BOOTSTRAP_PROTOCOL_VERSION, HEALTHZ_TIMEOUT};

static CHALLENGE_KEY_CACHE: OnceLock<Mutex<HashMap<PathBuf, Arc<BootstrapChallengeKey>>>> =
    OnceLock::new();
static TLS_IDENTITY_CACHE: OnceLock<
    Mutex<HashMap<PathBuf, Arc<crate::gateway::tls::RelayTlsIdentity>>>,
> = OnceLock::new();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RelayHealth {
    Compatible,
    Incompatible,
    Foreign,
    Unavailable,
}

#[derive(Debug)]
pub(crate) struct VerifiedHttpResponse {
    pub(crate) status: u16,
    pub(crate) body: Vec<u8>,
}

#[derive(Debug)]
pub(crate) struct VerifiedHttpError {
    message: String,
    readiness_failed: bool,
}

impl VerifiedHttpError {
    fn before_payload(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            readiness_failed: false,
        }
    }

    fn after_payload(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            readiness_failed: false,
        }
    }

    fn before_readiness(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
            readiness_failed: true,
        }
    }

    pub(crate) fn readiness_failed(&self) -> bool {
        self.readiness_failed
    }

    pub(crate) fn missing_fingerprint() -> Self {
        Self::after_payload("managed Relay gateway is missing its bootstrap fingerprint")
    }
}

impl std::fmt::Display for VerifiedHttpError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(&self.message)
    }
}

/// Authenticates a Relay gateway and sends one HTTP request on that same TCP connection.
///
/// Keeping the challenge and payload on one established connection closes the port-replacement
/// gap between an authenticated health probe and hook delivery. A foreign listener can receive
/// the challenge, but the payload is not written until Relay proves possession of the per-user
/// bootstrap key on the connection that will receive it.
pub(crate) fn post_verified(
    url: &str,
    bootstrap_fingerprint: &str,
    path: &str,
    headers: &[(String, String)],
    body: &[u8],
    timeout: Duration,
    max_response_bytes: usize,
) -> Result<VerifiedHttpResponse, VerifiedHttpError> {
    post_authenticated(
        url,
        bootstrap_fingerprint,
        path,
        headers,
        body,
        timeout,
        max_response_bytes,
        false,
        None,
        false,
    )
}

/// Caps tunnel setup at the health-probe timeout. The hook's absolute deadline covers
/// both setup and delivery, including a retry after an observed startup.
pub(crate) fn post_verified_preflight(
    url: &str,
    bootstrap_fingerprint: &str,
    path: &str,
    headers: &[(String, String)],
    body: &[u8],
    deadline: Instant,
    max_response_bytes: usize,
) -> Result<VerifiedHttpResponse, VerifiedHttpError> {
    // A gateway still starting may not have published its TLS pin yet. Let the
    // caller check for startup without opening an empty connection to that listener.
    cached_tls_identity().map_err(|error| {
        VerifiedHttpError::before_readiness(format!(
            "failed to load pinned Relay TLS identity: {error}"
        ))
    })?;
    post_authenticated(
        url,
        bootstrap_fingerprint,
        path,
        headers,
        body,
        HEALTHZ_TIMEOUT,
        max_response_bytes,
        false,
        Some(deadline),
        false,
    )
}

pub(crate) fn post_daemon_verified(
    url: &str,
    path: &str,
    headers: &[(String, String)],
    body: &[u8],
    timeout: Duration,
    max_response_bytes: usize,
) -> Result<VerifiedHttpResponse, VerifiedHttpError> {
    post_authenticated(
        url,
        "daemon",
        path,
        headers,
        body,
        timeout,
        max_response_bytes,
        true,
        None,
        false,
    )
}

/// Inspect an existing listener over pinned TLS without health polling, acquisition,
/// or bootstrap-state creation.
pub(crate) fn get_diagnostics(
    url: &str,
    path: &str,
    max_bytes: usize,
    daemon: bool,
) -> Result<VerifiedHttpResponse, VerifiedHttpError> {
    let worker_route = daemon
        && path
            .strip_prefix("/_nemo_relay/v1/workers/")
            .and_then(|s| s.strip_suffix("/diagnostics"))
            .is_some_and(|s| s.parse::<uuid::Uuid>().is_ok());
    if (!path.starts_with(crate::diagnostics_http::PREFIX) && !worker_route)
        || path.bytes().any(|b| b == b'\r' || b == b'\n')
    {
        return Err(VerifiedHttpError::before_payload(
            "invalid diagnostic route",
        ));
    }
    post_authenticated(
        url,
        "diagnostics-read/v1",
        path,
        &[],
        &[],
        Duration::from_secs(5),
        max_bytes,
        daemon,
        None,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn post_authenticated(
    url: &str,
    bootstrap_fingerprint: &str,
    path: &str,
    headers: &[(String, String)],
    body: &[u8],
    timeout: Duration,
    max_response_bytes: usize,
    daemon: bool,
    hook_deadline: Option<Instant>,
    inspection: bool,
) -> Result<VerifiedHttpResponse, VerifiedHttpError> {
    let (host, port) = parse_loopback_url(url).map_err(VerifiedHttpError::after_payload)?;
    let addresses = (host.as_str(), port).to_socket_addrs().map_err(|error| {
        VerifiedHttpError::before_readiness(format!(
            "failed to resolve verified gateway {url}: {error}"
        ))
    })?;
    let setup_deadline = hook_deadline.map(|end| end.min(Instant::now() + timeout));
    let service = if daemon { "daemon" } else { "gateway" };
    let stream = connect_loopback(addresses, timeout, setup_deadline).map_err(|error| {
        if inspection && error.kind() == std::io::ErrorKind::ConnectionRefused {
            return VerifiedHttpError::before_readiness(format!(
                "No NeMo Relay {service} is running at {url}"
            ));
        }
        VerifiedHttpError::before_readiness(format!(
            "failed to connect to verified gateway {url}: {error}"
        ))
    })?;
    stream.set_nodelay(true).map_err(|error| {
        VerifiedHttpError::before_payload(format!(
            "failed to configure verified gateway TCP_NODELAY: {error}"
        ))
    })?;
    let address = stream
        .peer_addr()
        .map_err(|error| VerifiedHttpError::before_payload(error.to_string()))?;
    stream.set_read_timeout(Some(timeout)).map_err(|error| {
        VerifiedHttpError::before_payload(format!(
            "failed to configure verified gateway read timeout: {error}"
        ))
    })?;
    stream.set_write_timeout(Some(timeout)).map_err(|error| {
        VerifiedHttpError::before_payload(format!(
            "failed to configure verified gateway write timeout: {error}"
        ))
    })?;

    let mut stream = DeadlineStream {
        socket: stream,
        deadline: setup_deadline,
    };

    // Delivery retains its credential checks before contacting the tunnel. Inspection
    // checks whether the listener speaks the protocol before loading local credentials.
    let key = if daemon || inspection {
        None
    } else {
        Some(cached_bootstrap_challenge_key(hook_deadline).map_err(|_| {
            VerifiedHttpError::before_payload("Relay bootstrap credentials unavailable")
        })?)
    };
    let client_config = if inspection {
        None
    } else {
        Some(verified_client_config(daemon)?)
    };
    let mut nonce = [0_u8; 32];
    SystemRandom::new().fill(&mut nonce).map_err(|_| {
        VerifiedHttpError::after_payload("failed to generate a Relay bootstrap challenge")
    })?;
    let nonce = nonce
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let authority = loopback_authority(&host, port);
    let tunnel = format!(
        "GET /bootstrap/tunnel HTTP/1.1\r\nHost: {authority}\r\nX-NeMo-Relay-Bootstrap-Fingerprint: {bootstrap_fingerprint}\r\nX-NeMo-Relay-Bootstrap-Nonce: {nonce}\r\nConnection: upgrade\r\nUpgrade: nemo-relay-tls\r\n\r\n"
    );
    stream.write_all(tunnel.as_bytes()).map_err(|error| {
        VerifiedHttpError::before_readiness(format!(
            "failed to request the Relay TLS tunnel: {error}"
        ))
    })?;
    let tunnel_headers = if inspection {
        read_inspection_tunnel_headers(&mut stream, url, address, daemon)?
    } else {
        read_http_message(&mut stream, 0)
            .map_err(|error| {
                VerifiedHttpError::before_readiness(format!(
                    "failed to read the Relay TLS tunnel response: {error}"
                ))
            })?
            .0
    };
    if http_status(&tunnel_headers) != Some(101) {
        return Err(VerifiedHttpError::before_readiness(
            "gateway did not establish an authenticated Relay TLS tunnel",
        ));
    }
    let key = if inspection {
        Some(Arc::new(
            BootstrapChallengeKey::load_existing()
                .map_err(|error| VerifiedHttpError::before_payload(format!(
                    "Could not read private Relay diagnostics credentials: {error}"
                )))?
                .ok_or_else(|| VerifiedHttpError::before_payload(
                    format!("Private Relay diagnostics credentials are unavailable. Run diagnostics with the {service} operator's credentials.")
                ))?,
        ))
    } else {
        key
    };
    let proof_valid = tunnel_proof_valid(
        key.as_deref(),
        &tunnel_headers,
        bootstrap_fingerprint,
        address,
        &nonce,
    );
    if (!daemon && !proof_valid)
        || http_header(&tunnel_headers, "upgrade") != Some("nemo-relay-tls")
    {
        return Err(VerifiedHttpError::before_payload(
            "gateway did not establish an authenticated Relay TLS tunnel",
        ));
    }
    // From here on, an error must never trigger a replay.
    stream.deadline = hook_deadline;
    let client_config = client_config.map_or_else(|| verified_client_config(daemon), Ok)?;
    let server_name = rustls::pki_types::ServerName::try_from("localhost").map_err(|error| {
        VerifiedHttpError::before_payload(format!("invalid Relay TLS server name: {error}"))
    })?;
    let connection =
        rustls::ClientConnection::new(client_config, server_name).map_err(|error| {
            VerifiedHttpError::before_payload(format!("failed to create Relay TLS client: {error}"))
        })?;
    let mut stream = rustls::StreamOwned::new(connection, stream);
    // Authenticate before buffering application bytes. Otherwise the first buffered flush
    // starts TLS lazily; a failed handshake is misreported as ambiguous payload delivery,
    // and BufWriter's drop retries that flush using another socket timeout.
    stream.conn.complete_io(&mut stream.sock).map_err(|error| {
        VerifiedHttpError::before_payload(format!("Relay TLS handshake failed: {error}"))
    })?;
    // WouldBlock after partial I/O can return Ok while the handshake is still incomplete.
    if stream.conn.is_handshaking() {
        return Err(VerifiedHttpError::before_payload(
            "Relay TLS handshake failed: incomplete handshake",
        ));
    }

    // Only gateway delivery loads the challenge key, so this block never runs for a daemon.
    if !inspection && let Some(key) = key.as_deref() {
        let challenge = format!(
            "GET /healthz HTTP/1.1\r\nHost: {authority}\r\nX-NeMo-Relay-Bootstrap-Fingerprint: {bootstrap_fingerprint}\r\nX-NeMo-Relay-Bootstrap-Nonce: {nonce}\r\nConnection: keep-alive\r\n\r\n"
        );
        stream.write_all(challenge.as_bytes()).map_err(|error| {
            VerifiedHttpError::before_payload(format!(
                "Relay TLS handshake or health request failed: {error}"
            ))
        })?;
        let (health_headers, health_body) =
            read_http_message(&mut stream, 16 * 1024).map_err(|error| {
                VerifiedHttpError::before_payload(format!(
                    "failed to read health response through Relay TLS: {error}"
                ))
            })?;
        let (health, _) = classify_health_response(
            &health_headers,
            &health_body,
            Some((bootstrap_fingerprint, nonce.as_str(), key, address)),
        );
        match health {
            RelayHealth::Compatible => {}
            RelayHealth::Incompatible => {
                return Err(VerifiedHttpError::after_payload(format!(
                    "an incompatible NeMo Relay gateway is listening at {url}"
                )));
            }
            RelayHealth::Foreign | RelayHealth::Unavailable => {
                return Err(VerifiedHttpError::after_payload(format!(
                    "a foreign process is listening at the shared Relay gateway URL {url}"
                )));
            }
        }
        if http_header(&health_headers, "connection")
            .is_some_and(|value| value.eq_ignore_ascii_case("close"))
        {
            return Err(VerifiedHttpError::before_payload(
                "verified Relay gateway closed the authenticated connection before request delivery",
            ));
        }
    }

    let method = if inspection { "GET" } else { "POST" };
    let mut request = format!("{method} {path} HTTP/1.1\r\nHost: {authority}\r\n");
    for (name, value) in headers {
        if !daemon && name.eq_ignore_ascii_case(BOOTSTRAP_CLIENT_TOKEN_HEADER) {
            continue;
        }
        request.push_str(name);
        request.push_str(": ");
        request.push_str(value);
        request.push_str("\r\n");
    }
    if let Some(key) = key.as_deref() {
        request.push_str(if inspection {
            crate::diagnostics_http::AUTH_HEADER
        } else {
            BOOTSTRAP_CLIENT_TOKEN_HEADER
        });
        request.push_str(": ");
        request.push_str(&if inspection {
            key.diagnostics_token()
        } else {
            key.client_token()
        });
        request.push_str("\r\n");
    }
    request.push_str(&format!(
        "Content-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
        body.len()
    ));
    {
        // Coalesce small hooks into one TLS write without copying large payloads into a
        // second, payload-sized allocation. Flush before waiting for the response.
        let mut writer = BufWriter::new(&mut stream);
        writer.write_all(request.as_bytes()).map_err(|error| {
            VerifiedHttpError::before_payload(format!(
                "failed to send verified gateway request headers: {error}"
            ))
        })?;
        writer
            .write_all(body)
            .and_then(|()| writer.flush())
            .map_err(|error| {
                VerifiedHttpError::after_payload(format!(
                    "verified gateway payload delivery became indeterminate: {error}"
                ))
            })?;
    }
    let (response_headers, response_body) = read_http_message(&mut stream, max_response_bytes)
        .map_err(|error| {
            VerifiedHttpError::after_payload(format!(
                "failed to read verified gateway response: {error}"
            ))
        })?;
    let status = http_status(&response_headers).ok_or_else(|| {
        VerifiedHttpError::after_payload("verified gateway response had an invalid HTTP status")
    })?;
    Ok(VerifiedHttpResponse {
        status,
        body: response_body,
    })
}

fn verified_client_config(daemon: bool) -> Result<Arc<rustls::ClientConfig>, VerifiedHttpError> {
    // A daemon can use a certificate published by its administrator. A gateway uses this
    // account's identity.
    if daemon {
        crate::gateway::tls::daemon_client_config()
    } else {
        cached_tls_identity().and_then(|identity| identity.client_config())
    }
    .map_err(|error| {
        VerifiedHttpError::before_payload(format!(
            "failed to load pinned Relay TLS identity: {error}"
        ))
    })
}

fn read_inspection_tunnel_headers(
    stream: &mut impl Read,
    url: &str,
    address: SocketAddr,
    daemon: bool,
) -> Result<Vec<u8>, VerifiedHttpError> {
    let service = if daemon { "daemon" } else { "gateway" };
    // The TLS upgrade has no body. A foreign HTTP server can send an ordinary error page,
    // whose body and Content-Length are irrelevant to the diagnostic response budget.
    let (mut headers, header_end) = read_http_head(stream).map_err(|error| {
        VerifiedHttpError::before_readiness(format!(
            "Could not read a NeMo Relay {service} response from {url}: {error}"
        ))
    })?;
    headers.truncate(header_end - 4);
    match http_status(&headers) {
        Some(101)
            if http_header(&headers, "upgrade") == Some("nemo-relay-tls")
                && http_header(&headers, "transfer-encoding").is_none() =>
        {
            Ok(headers)
        }
        Some(status) if status != 101 && !daemon => {
            // A gateway with HTTP diagnostics disabled also returns 404. Check public health
            // once at the same socket address to explain the rejection. This check grants no
            // access and sends no credentials.
            let message = match probe(&format!("http://{address}"), None) {
                RelayHealth::Compatible if status == 404 => format!(
                    "The NeMo Relay gateway at {url} does not expose HTTP diagnostics. Check whether HTTP reads are enabled."
                ),
                RelayHealth::Compatible => format!(
                    "The NeMo Relay gateway at {url} refused the diagnostics connection (HTTP {status})"
                ),
                RelayHealth::Incompatible => format!(
                    "The NeMo Relay gateway at {url} uses an incompatible bootstrap protocol"
                ),
                RelayHealth::Foreign | RelayHealth::Unavailable => format!(
                    "The program listening at {url} did not respond as a NeMo Relay gateway (HTTP {status})"
                ),
            };
            Err(VerifiedHttpError::before_readiness(message))
        }
        Some(status) if status != 101 => Err(VerifiedHttpError::before_readiness(format!(
            "The listener at {url} refused the NeMo Relay daemon diagnostics connection (HTTP {status})"
        ))),
        _ => Err(VerifiedHttpError::before_readiness(format!(
            "The listener at {url} did not return a valid NeMo Relay {service} TLS upgrade"
        ))),
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ListenerKind {
    Gateway,
    Transparent,
    Daemon,
}

/// Identify a stop candidate without loading credentials or starting a gateway.
pub(crate) fn listener_kind(bind: SocketAddr) -> Option<ListenerKind> {
    let deadline = Some(Instant::now() + HEALTHZ_TIMEOUT);
    let mut stream = DeadlineStream {
        socket: connect_loopback([bind], HEALTHZ_TIMEOUT, deadline).ok()?,
        deadline,
    };
    write!(
        stream,
        "GET /healthz HTTP/1.1\r\nHost: {bind}\r\nConnection: close\r\n\r\n"
    )
    .ok()?;
    let (headers, body) = read_http_message(&mut stream, 16 * 1024).ok()?;
    let body: Value = serde_json::from_slice(&body).ok()?;
    if http_status(&headers) == Some(200)
        && body["service"] == "nemo-relay-daemon"
        && body["status"] == "ok"
    {
        return Some(ListenerKind::Daemon);
    }
    if classify_health_body(&headers, &body, None).0 != RelayHealth::Compatible {
        return None;
    }
    // Older gateways do not distinguish an agent-owned listener from a standalone one.
    match body.get("transparent")?.as_bool()? {
        true => Some(ListenerKind::Transparent),
        false => Some(ListenerKind::Gateway),
    }
}

pub(crate) fn healthz(url: &str) -> bool {
    probe(url, None) == RelayHealth::Compatible
}

pub(crate) fn healthz_compatible(url: &str, bootstrap_fingerprint: &str) -> bool {
    probe(url, Some(bootstrap_fingerprint)) == RelayHealth::Compatible
}

pub(crate) fn authenticated_instance_id(url: &str, bootstrap_fingerprint: &str) -> Option<String> {
    compatible_instance_id(url, Some(bootstrap_fingerprint))
}

pub(crate) fn probe(url: &str, bootstrap_fingerprint: Option<&str>) -> RelayHealth {
    probe_with_instance(url, bootstrap_fingerprint).0
}

pub(crate) fn compatible_instance_id(
    url: &str,
    bootstrap_fingerprint: Option<&str>,
) -> Option<String> {
    let (health, instance_id) = probe_with_instance(url, bootstrap_fingerprint);
    (health == RelayHealth::Compatible)
        .then_some(instance_id)
        .flatten()
}

pub(crate) fn probe_with_instance(
    url: &str,
    bootstrap_fingerprint: Option<&str>,
) -> (RelayHealth, Option<String>) {
    probe_with_challenge(url, bootstrap_fingerprint, || {
        cached_bootstrap_challenge_key(None).ok()
    })
}

/// Checks listener identity with the existing per-user key and no startup configuration.
pub(crate) fn inspect_listener(url: &str) -> RelayHealth {
    // Use the endpoint-bound challenge context without resolving provider configuration.
    let fingerprint = crate::configuration::transparent_gateway_fingerprint(url);
    probe_with_challenge(url, Some(&fingerprint), || {
        BootstrapChallengeKey::load_existing()
            .ok()
            .flatten()
            .map(Arc::new)
    })
    .0
}

fn probe_with_challenge(
    url: &str,
    bootstrap_fingerprint: Option<&str>,
    load_key: impl FnOnce() -> Option<Arc<BootstrapChallengeKey>>,
) -> (RelayHealth, Option<String>) {
    let Ok((host, port)) = parse_loopback_url(url) else {
        return (RelayHealth::Unavailable, None);
    };
    let Ok(addrs) = (host.as_str(), port).to_socket_addrs() else {
        return (RelayHealth::Unavailable, None);
    };
    let mut stream = None;
    for addr in addrs.filter(|addr| addr.ip().is_loopback()) {
        match TcpStream::connect_timeout(&addr, HEALTHZ_TIMEOUT) {
            Ok(candidate) => {
                stream = Some(candidate);
                break;
            }
            Err(_) => continue,
        }
    }
    let Some(mut stream) = stream else {
        return (RelayHealth::Unavailable, None);
    };
    let Ok(address) = stream.peer_addr() else {
        return (RelayHealth::Foreign, None);
    };
    if stream.set_read_timeout(Some(HEALTHZ_TIMEOUT)).is_err()
        || stream.set_write_timeout(Some(HEALTHZ_TIMEOUT)).is_err()
    {
        return (RelayHealth::Foreign, None);
    }
    let challenge = bootstrap_fingerprint.map(|fingerprint| {
        let key = load_key().ok_or(())?;
        let mut nonce = [0_u8; 32];
        SystemRandom::new().fill(&mut nonce).map_err(|_| ())?;
        let nonce = nonce
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect::<String>();
        Ok::<_, ()>((fingerprint, nonce, key))
    });
    let challenge = match challenge.transpose() {
        Ok(challenge) => challenge,
        Err(()) => return (RelayHealth::Foreign, None),
    };
    let fingerprint_headers = challenge
        .as_ref()
        .map(|(fingerprint, nonce, _)| {
            format!(
                "X-NeMo-Relay-Bootstrap-Fingerprint: {fingerprint}\r\nX-NeMo-Relay-Bootstrap-Nonce: {nonce}\r\n"
            )
        })
        .unwrap_or_default();
    let request = format!(
        "GET /healthz HTTP/1.1\r\nHost: {}\r\n{fingerprint_headers}Connection: close\r\n\r\n",
        loopback_authority(&host, port)
    );
    if stream.write_all(request.as_bytes()).is_err() {
        return (RelayHealth::Foreign, None);
    }
    let Ok((headers, body)) = read_http_message(&mut stream, 16 * 1024) else {
        return (RelayHealth::Foreign, None);
    };
    classify_health_response(
        &headers,
        &body,
        challenge
            .as_ref()
            .map(|(fingerprint, nonce, key)| (*fingerprint, nonce.as_str(), key.as_ref(), address)),
    )
}

pub(crate) fn request_shutdown(
    url: &str,
    bootstrap_fingerprint: &str,
    token: &str,
) -> Result<(), String> {
    let (host, port) = parse_loopback_url(url)?;
    let addresses = (host.as_str(), port)
        .to_socket_addrs()
        .map_err(|error| format!("failed to resolve managed sidecar {url}: {error}"))?;
    let mut stream = connect_loopback(addresses, HEALTHZ_TIMEOUT, None)
        .map_err(|error| format!("failed to connect to managed sidecar {url}: {error}"))?;
    let address = stream.peer_addr().map_err(|error| error.to_string())?;
    stream
        .set_read_timeout(Some(HEALTHZ_TIMEOUT))
        .map_err(|error| format!("failed to configure sidecar shutdown read timeout: {error}"))?;
    stream
        .set_write_timeout(Some(HEALTHZ_TIMEOUT))
        .map_err(|error| format!("failed to configure sidecar shutdown write timeout: {error}"))?;
    let key = cached_bootstrap_challenge_key(None)
        .map_err(|error| format!("failed to load the Relay bootstrap challenge key: {error}"))?;
    let mut nonce = [0_u8; 32];
    SystemRandom::new()
        .fill(&mut nonce)
        .map_err(|_| "failed to generate a Relay bootstrap shutdown challenge".to_string())?;
    let nonce = nonce
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect::<String>();
    let authority = loopback_authority(&host, port);
    let challenge = format!(
        "GET /healthz HTTP/1.1\r\nHost: {authority}\r\nX-NeMo-Relay-Bootstrap-Fingerprint: {bootstrap_fingerprint}\r\nX-NeMo-Relay-Bootstrap-Nonce: {nonce}\r\nConnection: keep-alive\r\n\r\n"
    );
    stream
        .write_all(challenge.as_bytes())
        .map_err(|error| format!("failed to authenticate managed sidecar shutdown: {error}"))?;
    let (health_headers, health_body) = read_http_message(&mut stream, 16 * 1024)
        .map_err(|error| format!("failed to read managed sidecar shutdown proof: {error}"))?;
    if classify_health_response(
        &health_headers,
        &health_body,
        Some((bootstrap_fingerprint, nonce.as_str(), key.as_ref(), address)),
    )
    .0 != RelayHealth::Compatible
    {
        return Err("managed sidecar did not authenticate the shutdown connection".into());
    }
    if http_header(&health_headers, "connection")
        .is_some_and(|value| value.eq_ignore_ascii_case("close"))
    {
        return Err("managed sidecar closed the authenticated shutdown connection".into());
    }
    let request = format!(
        "POST /bootstrap/shutdown HTTP/1.1\r\nHost: {}\r\nX-NeMo-Relay-Bootstrap-Token: {token}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
        authority
    );
    stream
        .write_all(request.as_bytes())
        .map_err(|error| format!("failed to request managed sidecar shutdown: {error}"))?;
    let mut response = Vec::new();
    stream
        .take(16 * 1024)
        .read_to_end(&mut response)
        .map_err(|error| format!("failed to read managed sidecar shutdown response: {error}"))?;
    let Some((headers, _)) = split_http_response(&response) else {
        return Err("managed sidecar returned a malformed shutdown response".into());
    };
    if headers.starts_with(b"HTTP/1.1 204") || headers.starts_with(b"HTTP/1.0 204") {
        Ok(())
    } else {
        Err(format!(
            "managed sidecar rejected shutdown: {}",
            String::from_utf8_lossy(headers)
                .lines()
                .next()
                .unwrap_or("unknown response")
        ))
    }
}

fn cached_bootstrap_challenge_key(
    deadline: Option<Instant>,
) -> Result<Arc<BootstrapChallengeKey>, String> {
    let state = crate::bootstrap::state::state_dir()?;
    let cache = CHALLENGE_KEY_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut cache = cache
        .lock()
        .map_err(|_| "Relay bootstrap challenge key cache is poisoned".to_string())?;
    if let Some(key) = cache.get(&state) {
        return Ok(Arc::clone(key));
    }
    let key =
        Arc::new(BootstrapChallengeKey::load_until(deadline).map_err(|error| error.to_string())?);
    cache.insert(state, Arc::clone(&key));
    Ok(key)
}

fn cached_tls_identity() -> Result<Arc<crate::gateway::tls::RelayTlsIdentity>, String> {
    let state = crate::bootstrap::state::state_dir()?;
    let cache = TLS_IDENTITY_CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut cache = cache
        .lock()
        .map_err(|_| "Relay TLS identity cache is poisoned".to_string())?;
    if let Some(identity) = cache.get(&state) {
        return Ok(Arc::clone(identity));
    }
    let identity = Arc::new(crate::gateway::tls::RelayTlsIdentity::load()?);
    cache.insert(state, Arc::clone(&identity));
    Ok(identity)
}

fn http_header<'a>(headers: &'a [u8], name: &str) -> Option<&'a str> {
    headers.split(|byte| *byte == b'\n').find_map(|line| {
        let line = std::str::from_utf8(line).ok()?.trim_end_matches('\r');
        let (candidate, value) = line.split_once(':')?;
        candidate.eq_ignore_ascii_case(name).then(|| value.trim())
    })
}

fn http_status(headers: &[u8]) -> Option<u16> {
    let line = headers.split(|byte| *byte == b'\n').next()?;
    let line = std::str::from_utf8(line).ok()?.trim_end_matches('\r');
    let mut fields = line.split_ascii_whitespace();
    matches!(fields.next(), Some("HTTP/1.1" | "HTTP/1.0"))
        .then(|| fields.next()?.parse().ok())
        .flatten()
}

fn classify_health_response(
    headers: &[u8],
    body: &[u8],
    challenge: Option<(&str, &str, &BootstrapChallengeKey, SocketAddr)>,
) -> (RelayHealth, Option<String>) {
    let Ok(body) = serde_json::from_slice::<Value>(body) else {
        return (RelayHealth::Foreign, None);
    };
    classify_health_body(headers, &body, challenge)
}

fn classify_health_body(
    headers: &[u8],
    body: &Value,
    challenge: Option<(&str, &str, &BootstrapChallengeKey, SocketAddr)>,
) -> (RelayHealth, Option<String>) {
    // A complete health response from an older protocol needs an explicit restart.
    if body.get("service").and_then(Value::as_str) == Some("nemo-relay")
        && body.get("status").and_then(Value::as_str) == Some("ok")
        && body
            .get("instance_id")
            .and_then(Value::as_str)
            .is_some_and(|id| !id.is_empty())
        && body
            .get("bootstrap_protocol")
            .and_then(Value::as_u64)
            .is_some_and(|protocol| protocol != BOOTSTRAP_PROTOCOL_VERSION)
    {
        return (RelayHealth::Incompatible, None);
    }
    if body.get("service").and_then(Value::as_str) != Some("nemo-relay")
        || body.get("bootstrap_protocol").and_then(Value::as_u64)
            != Some(BOOTSTRAP_PROTOCOL_VERSION)
    {
        return (RelayHealth::Foreign, None);
    }
    if http_status(headers) == Some(409) {
        return (RelayHealth::Incompatible, None);
    }
    if http_status(headers) != Some(200) || body.get("status").and_then(Value::as_str) != Some("ok")
    {
        return (RelayHealth::Foreign, None);
    }
    if let Some((fingerprint, nonce, key, address)) = challenge {
        let Some(proof) = http_header(headers, "x-nemo-relay-bootstrap-proof") else {
            return (RelayHealth::Foreign, None);
        };
        let Some(instance) = body.get("instance_id").and_then(Value::as_str) else {
            return (RelayHealth::Foreign, None);
        };
        if !key.verify(
            &listener_fingerprint(fingerprint, address, instance),
            nonce,
            proof,
        ) {
            return (RelayHealth::Foreign, None);
        }
    }
    let Some(instance_id) = body
        .get("instance_id")
        .and_then(Value::as_str)
        .filter(|instance_id| !instance_id.is_empty() && instance_id.len() <= 128)
    else {
        return (RelayHealth::Foreign, None);
    };
    (RelayHealth::Compatible, Some(instance_id.to_owned()))
}

/// Enforce a wall-clock budget even when the peer keeps making partial progress.
struct DeadlineStream {
    socket: TcpStream,
    deadline: Option<Instant>,
}

fn remaining(deadline: Instant) -> std::io::Result<Duration> {
    deadline
        .checked_duration_since(Instant::now())
        .filter(|d| !d.is_zero())
        .ok_or_else(|| std::io::Error::new(std::io::ErrorKind::TimedOut, "hook deadline elapsed"))
}

impl Read for DeadlineStream {
    fn read(&mut self, buf: &mut [u8]) -> std::io::Result<usize> {
        if let Some(deadline) = self.deadline {
            self.socket.set_read_timeout(Some(remaining(deadline)?))?;
        }
        self.socket.read(buf)
    }
}

impl Write for DeadlineStream {
    fn write(&mut self, buf: &[u8]) -> std::io::Result<usize> {
        if let Some(deadline) = self.deadline {
            self.socket.set_write_timeout(Some(remaining(deadline)?))?;
        }
        self.socket.write(buf)
    }

    fn flush(&mut self) -> std::io::Result<()> {
        self.socket.flush()
    }
}

fn connect_loopback(
    addresses: impl IntoIterator<Item = SocketAddr>,
    timeout: Duration,
    deadline: Option<Instant>,
) -> std::io::Result<TcpStream> {
    let mut last_error = None;
    for address in addresses
        .into_iter()
        .filter(|address| address.ip().is_loopback())
    {
        let timeout = deadline.map(remaining).transpose()?.unwrap_or(timeout);
        match TcpStream::connect_timeout(&address, timeout) {
            Ok(stream) => return Ok(stream),
            Err(error) => last_error = Some(error),
        }
    }
    Err(last_error.unwrap_or_else(|| {
        std::io::Error::new(
            std::io::ErrorKind::AddrNotAvailable,
            "gateway URL resolved to no loopback socket addresses",
        )
    }))
}

fn read_http_message(
    stream: &mut impl Read,
    max_body_bytes: usize,
) -> std::io::Result<(Vec<u8>, Vec<u8>)> {
    let (response, header_end) = read_http_head(stream)?;
    let headers = response[..header_end - 4].to_vec();
    if http_header(&headers, "transfer-encoding").is_some() {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            "chunked HTTP responses are not supported by the verified Relay transport",
        ));
    }
    if http_status(&headers) == Some(101) {
        return Ok((headers, Vec::new()));
    }
    let content_length = http_header(&headers, "content-length")
        .ok_or_else(|| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "HTTP response omitted Content-Length",
            )
        })?
        .parse::<usize>()
        .map_err(|_| {
            std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "HTTP response had an invalid Content-Length",
            )
        })?;
    if content_length > max_body_bytes {
        return Err(std::io::Error::new(
            std::io::ErrorKind::InvalidData,
            format!("HTTP response exceeds the {max_body_bytes}-byte Relay limit"),
        ));
    }
    let mut body = response[header_end..].to_vec();
    if body.len() > content_length {
        body.truncate(content_length);
    }
    while body.len() < content_length {
        let mut chunk = [0_u8; 4096];
        let needed = (content_length - body.len()).min(chunk.len());
        let read = stream.read(&mut chunk[..needed])?;
        if read == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "HTTP response ended before its declared body",
            ));
        }
        body.extend_from_slice(&chunk[..read]);
    }
    Ok((headers, body))
}

// The buffer can also contain body bytes read alongside the end of the headers.
fn read_http_head(stream: &mut impl Read) -> std::io::Result<(Vec<u8>, usize)> {
    const MAX_HEADER_BYTES: usize = 16 * 1024;

    let mut response = Vec::new();
    loop {
        if let Some(index) = response.windows(4).position(|window| window == b"\r\n\r\n") {
            return Ok((response, index + 4));
        }
        let mut chunk = [0_u8; 1024];
        let remaining = (MAX_HEADER_BYTES - response.len()).min(chunk.len());
        if remaining == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::InvalidData,
                "HTTP response headers exceed the Relay limit",
            ));
        }
        let read = stream.read(&mut chunk[..remaining])?;
        if read == 0 {
            return Err(std::io::Error::new(
                std::io::ErrorKind::UnexpectedEof,
                "HTTP response ended before its headers",
            ));
        }
        response.extend_from_slice(&chunk[..read]);
    }
}

fn split_http_response(response: &[u8]) -> Option<(&[u8], &[u8])> {
    response
        .windows(4)
        .position(|window| window == b"\r\n\r\n")
        .map(|index| (&response[..index], &response[index + 4..]))
}

pub(crate) fn parse_loopback_url(url: &str) -> Result<(String, u16), String> {
    let parsed = Url::parse(url)
        .map_err(|error| format!("invalid shared gateway loopback URL {url}: {error}"))?;
    if parsed.scheme() != "http" {
        return Err(format!(
            "shared gateway recovery only supports http loopback URLs: {url}"
        ));
    }
    let host = parsed
        .host_str()
        .ok_or_else(|| format!("missing host in gateway URL: {url}"))?
        .trim_start_matches('[')
        .trim_end_matches(']');
    let loopback = host.eq_ignore_ascii_case("localhost")
        || host
            .parse::<std::net::IpAddr>()
            .is_ok_and(|address| address.is_loopback());
    if !loopback {
        return Err(format!(
            "shared gateway recovery only supports loopback gateway URLs: {url}"
        ));
    }
    // URL normalization drops an explicitly written default port, including daemon :80.
    let port = parsed
        .port()
        .or_else(|| url.parse::<http::Uri>().ok()?.authority()?.port_u16())
        .ok_or_else(|| format!("missing port in gateway URL: {url}"))?;
    Ok((host.to_string(), port))
}

pub(crate) fn loopback_bind(url: &str) -> Result<SocketAddr, String> {
    let (host, port) = parse_loopback_url(url)?;
    let address = if host.eq_ignore_ascii_case("localhost") {
        std::net::IpAddr::V4(Ipv4Addr::LOCALHOST)
    } else {
        host.parse::<std::net::IpAddr>()
            .map_err(|error| format!("invalid loopback address in gateway URL {url}: {error}"))?
    };
    Ok(SocketAddr::new(address, port))
}

pub(crate) fn loopback_authority(host: &str, port: u16) -> String {
    if host.contains(':') {
        format!("[{host}]:{port}")
    } else {
        format!("{host}:{port}")
    }
}

/// A proof from another listener or instance must never authenticate this connection.
pub(crate) fn listener_fingerprint(
    fingerprint: &str,
    address: SocketAddr,
    instance: &str,
) -> String {
    format!("nemo-relay/listener/v2\0{fingerprint}\0{address}\0{instance}")
}

fn tunnel_proof_valid(
    key: Option<&BootstrapChallengeKey>,
    tunnel_headers: &[u8],
    bootstrap_fingerprint: &str,
    address: SocketAddr,
    nonce: &str,
) -> bool {
    key.is_some_and(|key| {
        http_header(tunnel_headers, "x-nemo-relay-bootstrap-proof").is_some_and(|proof| {
            http_header(tunnel_headers, "x-nemo-relay-instance-id").is_some_and(|instance| {
                key.verify(
                    &listener_fingerprint(bootstrap_fingerprint, address, instance),
                    nonce,
                    proof,
                )
            })
        })
    })
}

#[cfg(test)]
#[path = "../../tests/coverage/shared/gateway_client_tests.rs"]
mod tests;
