// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Lossless, pull-driven HTTP transport used between daemon data-plane hops.
//!
//! The adapters in this module deliberately operate on [`Frame`] values rather than on decoded
//! payloads. Data and trailer frames therefore stay under Hyper's normal demand-driven
//! backpressure, and dropping the downstream body cancels the upstream body without a forwarding
//! task or intermediate queue.

use std::error::Error;
use std::pin::Pin;
use std::sync::{Mutex, OnceLock};
use std::task::{Context, Poll};
use std::time::Duration;

use bytes::Bytes;
use http::header::{CONNECTION, HOST, HeaderName, HeaderValue, TE, UPGRADE};
use http::{HeaderMap, Method, Request, Response, StatusCode, Uri, Version};
use http_body_util::BodyExt;
use http_body_util::combinators::UnsyncBoxBody;
use hyper::body::Body;
use hyper_rustls::{HttpsConnector, HttpsConnectorBuilder};
use hyper_util::client::legacy::Client;
use hyper_util::client::legacy::connect::Connect;
use hyper_util::client::legacy::connect::HttpConnector;
use hyper_util::rt::{TokioExecutor, TokioTimer};
use thiserror::Error;

/// Summarize transport causes without formatting arbitrary error text, URLs, or payloads.
/// Bound traversal so deep or cyclic source chains cannot grow the record indefinitely.
pub(crate) fn transport_error_chain(error: &(dyn Error + 'static)) -> String {
    const MAX_ERROR_CHAIN_DEPTH: usize = 8;
    let mut source = Some(error);
    let mut causes = Vec::new();
    for _ in 0..MAX_ERROR_CHAIN_DEPTH {
        let Some(error) = source else { break };
        let cause = if let Some(error) = error.downcast_ref::<std::io::Error>() {
            let mut cause = format!("io:{:?}", error.kind());
            if let Some(code) = error.raw_os_error() {
                cause.push_str(&format!(":os_code={code}"));
            }
            cause
        } else if let Some(error) = error.downcast_ref::<h2::Error>() {
            let kind = if error.is_reset() {
                "reset"
            } else if error.is_go_away() {
                "go_away"
            } else if error.is_io() {
                "io"
            } else {
                "protocol"
            };
            let reason = error
                .reason()
                .map_or_else(|| "none".to_owned(), |reason| u32::from(reason).to_string());
            format!("h2:{kind}:reason={reason}:remote={}", error.is_remote())
        } else if let Some(error) = error.downcast_ref::<hyper::Error>() {
            let kind = if error.is_timeout() {
                "timeout"
            } else if error.is_canceled() {
                "canceled"
            } else if error.is_closed() {
                "closed"
            } else if error.is_incomplete_message() {
                "incomplete_message"
            } else if error.is_body_write_aborted() {
                "body_write_aborted"
            } else if error.is_user() {
                "user"
            } else if error.is_parse() {
                "parse"
            } else {
                "other"
            };
            format!("hyper:{kind}")
        } else if error.is::<axum::Error>() {
            "body".to_owned()
        } else {
            "other".to_owned()
        };
        causes.push(cause);
        // io::Error::source delegates to the wrapped error's source, omitting that
        // wrapped error itself. Retain it so an embedded HTTP/2 reason is not lost.
        // h2::Error likewise exposes its I/O cause only through get_io(), not source().
        source = error
            .downcast_ref::<std::io::Error>()
            .and_then(std::io::Error::get_ref)
            .map(|inner| inner as &(dyn Error + 'static))
            .or_else(|| {
                error
                    .downcast_ref::<h2::Error>()
                    .and_then(h2::Error::get_io)
                    .map(|inner| inner as &(dyn Error + 'static))
            })
            .or_else(|| error.source());
    }
    if source.is_some() {
        causes.push("truncated".to_owned());
    }
    causes.join(" -> ")
}

/// Error type shared by transport bodies after their concrete body implementation is erased.
pub(crate) type BoxError = Box<dyn Error + Send + Sync>;

/// A pull-driven body that preserves both data and trailer frames.
pub(crate) type RelayBody = UnsyncBoxBody<Bytes, BoxError>;

/// A pooled client supporting cleartext HTTP and rustls-backed HTTPS with HTTP/1.1 and HTTP/2.
pub(crate) type PooledClient = Client<HttpsConnector<HttpConnector>, RelayBody>;

/// A [`PooledClient`] that connects only where a client-named upstream may go.
pub(crate) type NamedUpstreamClient = Client<
    HttpsConnector<HttpConnector<crate::agents::pi::alignment::NamedUpstreamResolver>>,
    RelayBody,
>;

/// A pooled cleartext client. The normal builder uses HTTP/1.1; the h2c builder uses HTTP/2 prior
/// knowledge.
#[cfg(test)]
pub(crate) type PooledHttpClient = Client<HttpConnector, RelayBody>;

pub(crate) const CONNECT_TIMEOUT: Duration = Duration::from_secs(10);
pub(crate) const MAX_IDLE_CONNECTIONS_PER_HOST: usize = 256;
// Larger DATA frames reduce framing and wakeup overhead for large provider bodies without
// changing the pull-driven body adapter or its backpressure.
pub(crate) const HTTP2_MAX_FRAME_BYTES: u32 = 64 * 1024;
pub(crate) const DATA_PLANE_HTTP2_CONNECTION_WINDOW_BYTES: u32 = 8 * 1024 * 1024;

#[derive(Debug, Error)]
pub(crate) enum TransportError {
    #[error("CONNECT and HTTP Upgrade are not supported by the daemon data plane")]
    UnsupportedTunnel,
    #[error("forward destination must contain an HTTP or HTTPS scheme and an authority")]
    InvalidDestination,
    #[error("plain HTTP upstreams are allowed only for loopback hosts; use https")]
    InsecureDestination,
    #[error("remote HTTP model forwarding requires an explicitly trusted configured upstream")]
    UntrustedHttpModelDestination,
    #[error("invalid Connection header value")]
    InvalidConnectionHeader,
    #[error("forward destination authority is not a valid Host header")]
    InvalidHost(#[source] http::header::InvalidHeaderValue),
    #[error("failed to load native TLS trust roots")]
    NativeRoots(#[source] std::io::Error),
}

/// Erases a body's implementation and error while retaining its pull-based [`Body::poll_frame`]
/// behavior. This function does not spawn a forwarding task, decode frames, or queue bytes.
pub(crate) fn box_body<B>(body: B) -> RelayBody
where
    B: Body<Data = Bytes> + Send + 'static,
    B::Error: Into<BoxError>,
{
    body.map_err(Into::into).boxed_unsync()
}

/// Keeps request accounting or another lifetime guard alive until a body completes or is dropped.
/// The body is still polled directly; no forwarding task or queue is introduced.
pub(crate) fn hold_body<B, H>(body: B, hold: H) -> RelayBody
where
    B: Body<Data = Bytes> + Send + Unpin + 'static,
    B::Error: Into<BoxError>,
    H: Send + Unpin + 'static,
{
    box_body(HeldBody {
        body,
        hold: Some(hold),
    })
}

struct HeldBody<B, H> {
    body: B,
    hold: Option<H>,
}

impl<B, H> Body for HeldBody<B, H>
where
    B: Body<Data = Bytes> + Unpin,
    B::Error: Into<BoxError>,
    H: Unpin,
{
    type Data = Bytes;
    type Error = BoxError;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        context: &mut Context<'_>,
    ) -> Poll<Option<Result<hyper::body::Frame<Self::Data>, Self::Error>>> {
        let frame = Pin::new(&mut self.body).poll_frame(context);
        if matches!(frame, Poll::Ready(None)) {
            self.hold.take();
        }
        frame.map(|frame| frame.map(|result| result.map_err(Into::into)))
    }

    fn is_end_stream(&self) -> bool {
        self.body.is_end_stream()
    }

    fn size_hint(&self) -> hyper::body::SizeHint {
        self.body.size_hint()
    }
}

/// Removes fields scoped to one HTTP connection.
///
/// `Trailer` is intentionally not in the fixed hop-by-hop list. It declares the fields carried by
/// a later trailer frame and remains valid across a framing-preserving intermediary. It is removed
/// only when an incoming `Connection` field explicitly nominates it.
pub(crate) fn strip_hop_by_hop_headers(headers: &mut HeaderMap) -> Result<(), TransportError> {
    let nominated = connection_nominated_headers(headers)?;

    for name in nominated {
        headers.remove(name);
    }
    for name in [
        "connection",
        "keep-alive",
        "proxy-authenticate",
        "proxy-authorization",
        "proxy-connection",
        "te",
        "transfer-encoding",
        "upgrade",
    ] {
        headers.remove(name);
    }

    Ok(())
}

/// Rewrites a request head for one proxy hop while transferring ownership of its body unchanged.
///
/// `destination` is the complete URI selected by the router, including its path and query. Names
/// in `additional_strip` are routing or authentication fields consumed by the current hop.
pub(crate) fn prepare_forward_request<B>(
    request: Request<B>,
    destination: Uri,
    additional_strip: &[HeaderName],
) -> Result<Request<B>, TransportError> {
    prepare_forward_request_inner(request, destination, additional_strip, false)
}

/// Apply configured model trust only on the provider hop, never on worker or caller-named hops.
/// The body remains pull-driven; credential fields in trailer frames are filtered as well.
pub(crate) fn prepare_provider_request<B>(
    mut request: Request<B>,
    destination: Uri,
    additional_strip: &[HeaderName],
    config: &crate::configuration::GatewayConfig,
    client_named: bool,
) -> Result<Request<RelayBody>, crate::error::CliError>
where
    B: Body<Data = Bytes> + Send + 'static,
    B::Error: Into<BoxError>,
{
    if request.method() == Method::CONNECT || request.headers().contains_key(UPGRADE) {
        return Err(crate::error::CliError::UpstreamTransport(
            TransportError::UnsupportedTunnel,
        ));
    }
    let url = reqwest::Url::parse(&destination.to_string()).map_err(|_| {
        crate::error::CliError::UpstreamTransport(TransportError::InvalidDestination)
    })?;
    let remote_http = crate::configuration::remote_http(&url);
    if remote_http && client_named {
        return Err(crate::error::CliError::UpstreamTransport(
            TransportError::InsecureDestination,
        ));
    }
    // Consume connection-scoped fields before retaining the model header allowlist.
    strip_hop_by_hop_headers(request.headers_mut())
        .map_err(crate::error::CliError::UpstreamTransport)?;
    crate::upstream_auth::prepare_http_model_request(request.headers_mut(), &url, config)?;
    // A remote HTTP model request carries no credentials, including Gemini's `key` query parameter,
    // which a middleware-selected destination could otherwise carry in its URI.
    let destination = if remote_http && crate::upstream_auth::has_query_credential(&url) {
        let mut credential_free = url.clone();
        crate::upstream_auth::remove_query_credentials(&mut credential_free);
        credential_free.as_str().parse::<Uri>().map_err(|_| {
            crate::error::CliError::UpstreamTransport(TransportError::InvalidDestination)
        })?
    } else {
        destination
    };
    let request =
        prepare_forward_request_inner(request, destination, additional_strip, remote_http)
            .map_err(crate::error::CliError::UpstreamTransport)?;
    Ok(request.map(|body| {
        let inner = box_body(body);
        if remote_http {
            box_body(HttpModelBody { inner })
        } else {
            inner
        }
    }))
}

/// Filter trailer fields without changing data frames, demand, or the body's size hint.
struct HttpModelBody {
    inner: RelayBody,
}

impl Body for HttpModelBody {
    type Data = Bytes;
    type Error = BoxError;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<hyper::body::Frame<Self::Data>, Self::Error>>> {
        Pin::new(&mut self.inner).poll_frame(cx).map(|frame| {
            frame.map(|result| {
                result.map(|mut frame| {
                    if let Some(trailers) = frame.trailers_mut() {
                        crate::upstream_auth::retain_http_model_forward_headers(trailers);
                    }
                    frame
                })
            })
        })
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> hyper::body::SizeHint {
        self.inner.size_hint()
    }
}

fn prepare_forward_request_inner<B>(
    mut request: Request<B>,
    destination: Uri,
    additional_strip: &[HeaderName],
    allow_remote_http: bool,
) -> Result<Request<B>, TransportError> {
    if request.method() == Method::CONNECT || request.headers().contains_key(UPGRADE) {
        return Err(TransportError::UnsupportedTunnel);
    }

    let scheme = destination
        .scheme_str()
        .filter(|scheme| matches!(*scheme, "http" | "https"));
    let authority = destination.authority().cloned();
    if scheme.is_none() || authority.is_none() {
        return Err(TransportError::InvalidDestination);
    }
    let authority = authority.expect("authority was checked above");
    if scheme == Some("http")
        && !allow_remote_http
        && !authority.host().eq_ignore_ascii_case("localhost")
        && !authority
            .host()
            .trim_matches(['[', ']'])
            .parse::<std::net::IpAddr>()
            .is_ok_and(|address| address.is_loopback())
    {
        return Err(TransportError::InsecureDestination);
    }
    let host = HeaderValue::from_str(authority.as_str()).map_err(TransportError::InvalidHost)?;

    strip_hop_by_hop_headers(request.headers_mut())?;
    for name in additional_strip {
        request.headers_mut().remove(name);
    }
    // `TE` is scoped to one connection, but Relay accepts and relays trailer frames. Advertise
    // that capability independently on every upstream hop after consuming the caller's value.
    request
        .headers_mut()
        .insert(TE, HeaderValue::from_static("trailers"));
    request.headers_mut().insert(HOST, host);
    *request.uri_mut() = destination;
    // The protocol version belongs to the connection on which this request arrived. It is not a
    // requirement for the next proxy hop: leaving HTTP/2 here makes Hyper reject an H2 ingress
    // request when the selected upstream only speaks HTTP/1.1. HTTP/1.1 is the neutral request
    // value; ALPN or an H2-only client still selects HTTP/2 independently.
    *request.version_mut() = Version::HTTP_11;

    Ok(request)
}

/// Filters a response head for one proxy hop while transferring ownership of its body unchanged.
pub(crate) fn prepare_forward_response<B>(
    mut response: Response<B>,
    additional_strip: &[HeaderName],
) -> Result<Response<B>, TransportError> {
    if response.status() == StatusCode::SWITCHING_PROTOCOLS
        || response.headers().contains_key(UPGRADE)
    {
        return Err(TransportError::UnsupportedTunnel);
    }

    strip_hop_by_hop_headers(response.headers_mut())?;
    for name in additional_strip {
        response.headers_mut().remove(name);
    }
    Ok(response)
}

/// Builds a pooled HTTP(S) client. Callers should construct this once per process and clone its
/// lightweight handle rather than building one per request.
pub(crate) fn pooled_client() -> Result<PooledClient, TransportError> {
    // The workspace enables more than one rustls backend through unrelated integrations. Select
    // Relay's direct `ring` dependency before rustls tries to infer a process-wide provider.
    let _ = rustls::crypto::ring::default_provider().install_default();
    let connector = pooled_connector(false)?;
    let builder = pooled_builder();
    Ok(builder.build(connector))
}

/// Use a separate pool only for requests whose helper credential was resolved at dispatch.
pub(crate) fn provider_client(
    upstream: &PooledClient,
    helper_auth: bool,
) -> Result<PooledClient, TransportError> {
    if !helper_auth {
        return Ok(upstream.clone());
    }
    helper_provider_client(false)
}

/// HTTP/1-only helper handshakes cannot retry with an already-resolved credential.
pub(crate) fn helper_websocket_client() -> Result<PooledClient, TransportError> {
    helper_provider_client(true)
}

fn helper_provider_client(http1_only: bool) -> Result<PooledClient, TransportError> {
    static HTTP: OnceLock<PooledClient> = OnceLock::new();
    static WEBSOCKET: OnceLock<PooledClient> = OnceLock::new();
    static INITIALIZE: Mutex<()> = Mutex::new(());
    let cell = if http1_only { &WEBSOCKET } else { &HTTP };
    if let Some(client) = cell.get() {
        return Ok(client.clone());
    }
    let _initializing = INITIALIZE.lock().unwrap_or_else(|error| error.into_inner());
    if let Some(client) = cell.get() {
        return Ok(client.clone());
    }
    let _ = rustls::crypto::ring::default_provider().install_default();
    let mut builder = pooled_builder();
    builder.retry_canceled_requests(false);
    let client = builder.build(pooled_connector(http1_only)?);
    let _ = cell.set(client.clone());
    Ok(client)
}

/// Plaintext providers need neither TLS roots nor automatic request replay.
fn plaintext_provider_client() -> Client<HttpConnector, RelayBody> {
    static CLIENT: OnceLock<Client<HttpConnector, RelayBody>> = OnceLock::new();
    CLIENT
        .get_or_init(|| {
            let mut connector = HttpConnector::new();
            connector.enforce_http(true);
            connector.set_nodelay(true);
            connector.set_connect_timeout(Some(CONNECT_TIMEOUT));
            let mut builder = pooled_builder();
            builder.retry_canceled_requests(false);
            builder.build(connector)
        })
        .clone()
}

/// Builds a pooled cleartext HTTP/1.1 client with persistent connections and `TCP_NODELAY`.
#[cfg(test)]
pub(crate) fn pooled_http_client() -> PooledHttpClient {
    let mut connector = HttpConnector::new();
    connector.enforce_http(true);
    connector.set_nodelay(true);
    connector.set_connect_timeout(Some(CONNECT_TIMEOUT));
    let builder = pooled_builder();
    builder.build(connector)
}

/// Builds a pooled cleartext HTTP/2 client using prior knowledge rather than an Upgrade exchange.
#[cfg(test)]
pub(crate) fn pooled_h2c_client() -> PooledHttpClient {
    let mut connector = HttpConnector::new();
    connector.enforce_http(true);
    connector.set_nodelay(true);
    connector.set_connect_timeout(Some(CONNECT_TIMEOUT));

    let mut builder = pooled_builder();
    builder.http2_only(true);
    builder.build(connector)
}

/// Builds the production cleartext worker pool using HTTP/2 prior knowledge.
///
/// Loopback workers selected by this client must support HTTP/2 without an Upgrade exchange.
pub(crate) fn pooled_worker_h2c_client() -> Result<PooledClient, TransportError> {
    let _ = rustls::crypto::ring::default_provider().install_default();
    let connector = pooled_connector(false)?;
    let mut builder = pooled_builder();
    builder.http2_only(true);
    Ok(builder.build(connector))
}

/// Shares one HTTP/1-only pool and TLS root snapshot for RFC 6455 handshakes.
pub(crate) fn pooled_websocket_client() -> Result<PooledClient, TransportError> {
    static CLIENT: OnceLock<PooledClient> = OnceLock::new();
    static INITIALIZE: Mutex<()> = Mutex::new(());
    if let Some(client) = CLIENT.get() {
        return Ok(client.clone());
    }
    // Serialize successful initialization without caching a transient root-loading failure.
    let _initializing = INITIALIZE.lock().unwrap_or_else(|error| error.into_inner());
    if let Some(client) = CLIENT.get() {
        return Ok(client.clone());
    }
    let _ = rustls::crypto::ring::default_provider().install_default();
    let client = pooled_builder().build(pooled_connector(true)?);
    Ok(CLIENT.get_or_init(|| client).clone())
}

/// The WebSocket pool for client-named upstreams; see [`named_upstream_pool`].
pub(crate) fn named_upstream_websocket_client() -> Result<NamedUpstreamClient, TransportError> {
    named_upstream_pool(true)
}

/// The HTTP pool for client-named upstreams; see [`named_upstream_pool`].
pub(crate) fn named_upstream_client() -> Result<NamedUpstreamClient, TransportError> {
    named_upstream_pool(false)
}

/// Sends a provider request through `configured`, or through the client-named upstream pool
/// when the caller chose the destination.
pub(crate) fn request_provider<C>(
    configured: &Client<C, RelayBody>,
    client_named: bool,
    request: Request<RelayBody>,
) -> Result<hyper_util::client::legacy::ResponseFuture, TransportError>
where
    C: Connect + Clone + Send + Sync + 'static,
{
    Ok(if client_named {
        named_upstream_client()?.request(request)
    } else if request.uri().scheme_str() == Some("http")
        && reqwest::Url::parse(&request.uri().to_string())
            .is_ok_and(|url| crate::configuration::remote_http(&url))
    {
        // Hyper neither follows redirects nor consults proxy environment variables. The dedicated
        // pool avoids TLS root loading and never automatically replays plaintext model content.
        plaintext_provider_client().request(request)
    } else {
        configured.request(request)
    })
}

/// Pools for client-named upstreams, which resolve through the named-upstream address policy.
///
/// Kept apart from the shared pools so a connection opened for a configured provider -- which
/// an operator may legitimately place on a private network -- is never reused for a
/// destination the caller chose.
fn named_upstream_pool(http1_only: bool) -> Result<NamedUpstreamClient, TransportError> {
    static HTTP: OnceLock<NamedUpstreamClient> = OnceLock::new();
    static WEBSOCKET: OnceLock<NamedUpstreamClient> = OnceLock::new();
    static INITIALIZE: Mutex<()> = Mutex::new(());
    let cell = if http1_only { &WEBSOCKET } else { &HTTP };
    if let Some(client) = cell.get() {
        return Ok(client.clone());
    }
    let _initializing = INITIALIZE.lock().unwrap_or_else(|error| error.into_inner());
    if let Some(client) = cell.get() {
        return Ok(client.clone());
    }
    let _ = rustls::crypto::ring::default_provider().install_default();
    let http = HttpConnector::new_with_resolver(
        crate::agents::pi::alignment::NamedUpstreamResolver::default(),
    );
    let client = pooled_builder().build(pooled_connector_with(http, http1_only)?);
    Ok(cell.get_or_init(|| client).clone())
}

fn pooled_connector(http1_only: bool) -> Result<HttpsConnector<HttpConnector>, TransportError> {
    pooled_connector_with(HttpConnector::new(), http1_only)
}

fn pooled_connector_with<R>(
    mut http: HttpConnector<R>,
    http1_only: bool,
) -> Result<HttpsConnector<HttpConnector<R>>, TransportError> {
    http.enforce_http(false);
    http.set_nodelay(true);
    http.set_connect_timeout(Some(CONNECT_TIMEOUT));

    let builder = HttpsConnectorBuilder::new()
        .with_native_roots()
        .map_err(TransportError::NativeRoots)?
        .https_or_http()
        .enable_http1();
    Ok(if http1_only {
        builder.wrap_connector(http)
    } else {
        builder.enable_http2().wrap_connector(http)
    })
}

/// Use the same bounded HTTP/2 receive settings on both daemon data-plane hops.
pub(crate) fn data_plane_connection_builder()
-> hyper_util::server::conn::auto::Builder<TokioExecutor> {
    let mut builder = hyper_util::server::conn::auto::Builder::new(TokioExecutor::new());
    builder
        .http2()
        .initial_connection_window_size(DATA_PLANE_HTTP2_CONNECTION_WINDOW_BYTES)
        .max_frame_size(HTTP2_MAX_FRAME_BYTES);
    builder
}

pub(crate) fn pooled_builder() -> hyper_util::client::legacy::Builder {
    let mut builder = Client::builder(TokioExecutor::new());
    builder.timer(TokioTimer::new());
    builder.pool_idle_timeout(Duration::from_secs(120));
    builder.pool_max_idle_per_host(MAX_IDLE_CONNECTIONS_PER_HOST);
    builder.http2_max_frame_size(HTTP2_MAX_FRAME_BYTES);
    builder.http2_keep_alive_interval(Duration::from_secs(15));
    builder.http2_keep_alive_timeout(Duration::from_secs(5));
    builder.http2_keep_alive_while_idle(true);
    builder
}

fn connection_nominated_headers(headers: &HeaderMap) -> Result<Vec<HeaderName>, TransportError> {
    let mut nominated = Vec::new();
    for value in headers.get_all(CONNECTION) {
        let value = value
            .to_str()
            .map_err(|_| TransportError::InvalidConnectionHeader)?;
        for token in value
            .split(',')
            .map(str::trim)
            .filter(|token| !token.is_empty())
        {
            let name = HeaderName::from_bytes(token.as_bytes())
                .map_err(|_| TransportError::InvalidConnectionHeader)?;
            nominated.push(name);
        }
    }
    Ok(nominated)
}

#[cfg(test)]
#[path = "../../../tests/coverage/daemon/transport_tests.rs"]
mod tests;

/// Applies a header filter to trailer frames without changing data frames, demand, or the body's
/// size hint.
pub(crate) struct TrailerFilter<B> {
    inner: B,
    filter: fn(&mut axum::http::HeaderMap),
}

impl<B> TrailerFilter<B> {
    pub(crate) fn new(inner: B, filter: fn(&mut axum::http::HeaderMap)) -> Self {
        Self { inner, filter }
    }
}

impl<B> Body for TrailerFilter<B>
where
    B: Body<Data = Bytes> + Unpin,
{
    type Data = Bytes;
    type Error = B::Error;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<hyper::body::Frame<Self::Data>, Self::Error>>> {
        let this = self.get_mut();
        let filter = this.filter;
        Pin::new(&mut this.inner).poll_frame(cx).map(|frame| {
            frame.map(|result| {
                result.map(|mut frame| {
                    if let Some(trailers) = frame.trailers_mut() {
                        filter(trailers);
                    }
                    frame
                })
            })
        })
    }

    fn is_end_stream(&self) -> bool {
        self.inner.is_end_stream()
    }

    fn size_hint(&self) -> hyper::body::SizeHint {
        self.inner.size_hint()
    }
}
