// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::VecDeque;
use std::convert::Infallible;
use std::pin::Pin;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::Duration;

use http::header::{HeaderValue, SET_COOKIE, TE, TRAILER};
use http_body_util::{BodyExt, Empty, Full};
use hyper::body::{Frame, Incoming, SizeHint};
use hyper::server::conn::{http1, http2};
use hyper::service::service_fn;
use hyper_util::rt::{TokioExecutor, TokioIo};
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use tokio::task::JoinHandle;

use super::*;

#[tokio::test]
async fn plaintext_provider_dispatch_does_not_initialize_tls() {
    const CHILD_ENV: &str = "NEMO_RELAY_TEST_PLAINTEXT_WITHOUT_TLS";
    if std::env::var_os(CHILD_ENV).is_none() {
        // Other tests can install the process-wide crypto provider, so use a fresh process.
        let output = tokio::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "daemon::common::transport::tests::plaintext_provider_dispatch_does_not_initialize_tls",
                "--nocapture",
            ])
            .env(CHILD_ENV, "1")
            .kill_on_drop(true)
            .output()
            .await
            .unwrap();
        assert!(
            output.status.success(),
            "plaintext dispatch failed: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }

    assert!(rustls::crypto::CryptoProvider::get_default().is_none());
    let (listener, address) = crate::test_support::http_model_listener().await;
    let destination = format!("http://{address}/");
    let server = tokio::spawn(async move {
        axum::serve(
            listener,
            axum::Router::new().route("/", axum::routing::get(|| async { "provider response" })),
        )
        .await
        .unwrap();
    });
    let configured = pooled_builder().build(tower::service_fn(|_: Uri| {
        std::future::ready(Err::<TokioIo<tokio::net::TcpStream>, _>(
            std::io::Error::other(
                "configured provider connector must not be used for plaintext dispatch",
            ),
        ))
    }));
    let response = request_provider(
        &configured,
        false,
        Request::get(destination)
            .body(box_body(Empty::<Bytes>::new()))
            .unwrap(),
    )
    .unwrap()
    .await
    .unwrap();
    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response.into_body().collect().await.unwrap().to_bytes(),
        "provider response"
    );
    assert!(rustls::crypto::CryptoProvider::get_default().is_none());
    server.abort();
}

#[test]
fn forwarding_distinguishes_insecure_and_malformed_destinations() {
    for destination in [
        "http://provider.example/v1/responses",
        "http://172.16.0.223:30919/v1/responses",
    ] {
        let error = prepare_forward_request(Request::new(()), destination.parse().unwrap(), &[])
            .unwrap_err();
        assert!(matches!(error, TransportError::InsecureDestination));
        assert_eq!(
            error.to_string(),
            "plain HTTP upstreams are allowed only for loopback hosts; use https"
        );
    }
    for destination in ["/v1/responses", "ftp://provider.example/v1/responses"] {
        assert!(matches!(
            prepare_forward_request(Request::new(()), destination.parse().unwrap(), &[]),
            Err(TransportError::InvalidDestination)
        ));
    }
    for destination in [
        "https://provider.example/v1/responses",
        "https://172.16.0.223:30443/v1/responses",
        "http://localhost:8080/v1/responses",
        "http://127.0.0.1:8080/v1/responses",
        "http://[::1]:8080/v1/responses",
    ] {
        assert!(
            prepare_forward_request(Request::new(()), destination.parse().unwrap(), &[]).is_ok()
        );
    }
}

struct CausalBody {
    phase: u8,
    release_second: oneshot::Receiver<()>,
    trailers: Option<HeaderMap>,
}

impl CausalBody {
    fn new(release_second: oneshot::Receiver<()>, trailers: HeaderMap) -> Self {
        Self {
            phase: 0,
            release_second,
            trailers: Some(trailers),
        }
    }
}

impl Body for CausalBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        self: Pin<&mut Self>,
        cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        let this = self.get_mut();
        match this.phase {
            0 => {
                this.phase = 1;
                Poll::Ready(Some(Ok(Frame::data(Bytes::from_static(b"event-a\n\n")))))
            }
            1 => match Pin::new(&mut this.release_second).poll(cx) {
                Poll::Pending => Poll::Pending,
                Poll::Ready(_) => {
                    this.phase = 2;
                    Poll::Ready(Some(Ok(Frame::data(Bytes::from_static(b"event-b\n\n")))))
                }
            },
            2 => {
                this.phase = 3;
                Poll::Ready(
                    this.trailers
                        .take()
                        .map(|trailers| Ok(Frame::trailers(trailers))),
                )
            }
            _ => Poll::Ready(None),
        }
    }

    fn is_end_stream(&self) -> bool {
        self.phase >= 3 && self.trailers.is_none()
    }

    fn size_hint(&self) -> SizeHint {
        SizeHint::default()
    }
}

#[derive(Clone, Copy)]
enum TestProtocol {
    Http1,
    Http2,
}

fn client_for(protocol: TestProtocol) -> PooledHttpClient {
    match protocol {
        TestProtocol::Http1 => pooled_http_client(),
        TestProtocol::Http2 => pooled_h2c_client(),
    }
}

fn request_with_empty_body(uri: String, protocol: TestProtocol) -> Request<RelayBody> {
    let mut request = Request::get(uri)
        .body(box_body(Empty::<Bytes>::new()))
        .expect("valid request");
    if matches!(protocol, TestProtocol::Http1) {
        request
            .headers_mut()
            .insert(TE, HeaderValue::from_static("trailers"));
    }
    request
}

async fn serve_one_connection<S>(listener: TcpListener, protocol: TestProtocol, service: S)
where
    S: hyper::service::Service<
            Request<Incoming>,
            Response = Response<RelayBody>,
            Error = Infallible,
        > + Send
        + 'static,
    S::Future: Send,
{
    let (stream, _) = listener.accept().await.expect("accept test client");
    match protocol {
        TestProtocol::Http1 => http1::Builder::new()
            .serve_connection(TokioIo::new(stream), service)
            .await
            .expect("serve HTTP/1.1 test connection"),
        TestProtocol::Http2 => {
            let mut builder = http2::Builder::new(TokioExecutor::new());
            builder.max_concurrent_streams(256);
            builder.max_pending_accept_reset_streams(256);
            builder
                .serve_connection(TokioIo::new(stream), service)
                .await
                .expect("serve HTTP/2 test connection")
        }
    }
}

async fn spawn_causal_provider(
    protocol: TestProtocol,
    release_second: oneshot::Receiver<()>,
) -> (std::net::SocketAddr, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind causal provider");
    let address = listener.local_addr().expect("bound provider address");
    let release_second = Arc::new(Mutex::new(Some(release_second)));
    let service = service_fn(move |_request: Request<Incoming>| {
        let release_second = release_second
            .lock()
            .expect("release gate lock")
            .take()
            .expect("causal provider receives exactly one request");
        async move {
            let mut trailers = HeaderMap::new();
            trailers.append("x-checksum", HeaderValue::from_static("one"));
            trailers.append("x-checksum", HeaderValue::from_static("two"));
            let response = Response::builder()
                .status(StatusCode::CREATED)
                .header(TRAILER, "x-checksum")
                .body(box_body(CausalBody::new(release_second, trailers)))
                .expect("valid causal response");
            Ok::<_, Infallible>(response)
        }
    });
    let task = tokio::spawn(serve_one_connection(listener, protocol, service));
    (address, task)
}

async fn spawn_relay(
    protocol: TestProtocol,
    provider: std::net::SocketAddr,
) -> (std::net::SocketAddr, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind relay");
    let address = listener.local_addr().expect("bound relay address");
    let upstream = client_for(protocol);
    let service = service_fn(move |request: Request<Incoming>| {
        let upstream = upstream.clone();
        async move {
            let path = request
                .uri()
                .path_and_query()
                .map(|value| value.as_str())
                .unwrap_or("/");
            let destination = format!("http://{provider}{path}")
                .parse()
                .expect("valid provider URI");
            let request = request.map(box_body);
            let request = prepare_forward_request(request, destination, &[])
                .expect("relay request head is valid");
            let response = upstream.request(request).await.expect("provider responds");
            let response = prepare_forward_response(response, &[])
                .expect("relay response head is valid")
                .map(box_body);
            Ok::<_, Infallible>(response)
        }
    });
    let task = tokio::spawn(serve_one_connection(listener, protocol, service));
    (address, task)
}

#[allow(clippy::cognitive_complexity)]
async fn assert_causal_relay(protocol: TestProtocol, path: &str) {
    let (release_second, wait_for_release) = oneshot::channel();
    let (provider, provider_task) = spawn_causal_provider(protocol, wait_for_release).await;
    let (relay, relay_task) = spawn_relay(protocol, provider).await;

    let client = client_for(protocol);
    let request = request_with_empty_body(format!("http://{relay}{path}"), protocol);
    let response = client.request(request).await.expect("relay responds");
    assert_eq!(response.status(), StatusCode::CREATED);
    assert_eq!(response.headers()[TRAILER], "x-checksum");

    let mut body = box_body(response.into_body());
    let first = body
        .frame()
        .await
        .expect("first frame exists")
        .expect("first frame succeeds")
        .into_data()
        .expect("first frame is data");
    assert_eq!(first, "event-a\n\n");

    let second = body.frame();
    tokio::pin!(second);
    assert!(
        futures_util::poll!(second.as_mut()).is_pending(),
        "relay must expose event A without waiting for event B"
    );
    release_second.send(()).expect("release provider event B");

    assert_eq!(
        second
            .await
            .expect("second frame exists")
            .expect("second frame succeeds")
            .into_data()
            .expect("second frame is data"),
        "event-b\n\n"
    );
    let trailers = body
        .frame()
        .await
        .expect("trailer frame exists")
        .expect("trailer frame succeeds")
        .into_trailers()
        .expect("last frame contains trailers");
    assert_eq!(
        trailers
            .get_all("x-checksum")
            .iter()
            .map(|value| value.to_str().expect("ASCII trailer"))
            .collect::<Vec<_>>(),
        ["one", "two"]
    );
    assert!(body.frame().await.is_none());

    drop(client);
    match protocol {
        TestProtocol::Http1 => {
            relay_task.await.expect("relay task succeeds");
            provider_task.await.expect("provider task succeeds");
        }
        TestProtocol::Http2 => {
            relay_task.abort();
            provider_task.abort();
        }
    }
}

struct FramesBody {
    frames: VecDeque<Frame<Bytes>>,
}

impl FramesBody {
    fn new(frames: impl IntoIterator<Item = Frame<Bytes>>) -> Self {
        Self {
            frames: frames.into_iter().collect(),
        }
    }
}

impl Body for FramesBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        Poll::Ready(self.frames.pop_front().map(Ok))
    }

    fn is_end_stream(&self) -> bool {
        self.frames.is_empty()
    }
}

struct CountedBody {
    remaining: usize,
    frame: Bytes,
    polls: Arc<AtomicUsize>,
}

impl Body for CountedBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        self.polls.fetch_add(1, Ordering::SeqCst);
        if self.remaining == 0 {
            return Poll::Ready(None);
        }
        self.remaining -= 1;
        Poll::Ready(Some(Ok(Frame::data(self.frame.clone()))))
    }
}

struct CancellationBody {
    first_sent: bool,
    dropped: Option<oneshot::Sender<()>>,
}

impl Body for CancellationBody {
    type Data = Bytes;
    type Error = Infallible;

    fn poll_frame(
        mut self: Pin<&mut Self>,
        _cx: &mut Context<'_>,
    ) -> Poll<Option<Result<Frame<Self::Data>, Self::Error>>> {
        if self.first_sent {
            Poll::Pending
        } else {
            self.first_sent = true;
            Poll::Ready(Some(Ok(Frame::data(Bytes::from_static(b"first\n\n")))))
        }
    }
}

impl Drop for CancellationBody {
    fn drop(&mut self) {
        if let Some(dropped) = self.dropped.take() {
            let _ = dropped.send(());
        }
    }
}

#[tokio::test]
async fn forwarded_response_body_is_pull_driven_and_drop_propagates() {
    assert_relay_body_is_pull_driven_and_drop_propagates(box_body).await;
}

#[tokio::test]
async fn held_response_body_is_pull_driven_and_drop_propagates() {
    assert_relay_body_is_pull_driven_and_drop_propagates(|body| hold_body(body, ())).await;
}

async fn assert_relay_body_is_pull_driven_and_drop_propagates(relay: fn(CountedBody) -> RelayBody) {
    let polls = Arc::new(AtomicUsize::new(0));
    let response = prepare_forward_response(
        Response::new(CountedBody {
            remaining: 2,
            frame: Bytes::from_static(b"frame"),
            polls: Arc::clone(&polls),
        }),
        &[],
    )
    .expect("response head is valid");
    let mut body = relay(response.into_body());

    assert_eq!(polls.load(Ordering::SeqCst), 0);
    for expected_polls in 1..=2 {
        let frame = body.frame();
        tokio::pin!(frame);
        let Poll::Ready(frame) = futures_util::poll!(frame.as_mut()) else {
            panic!("ready source body must produce a frame");
        };
        let frame = frame
            .expect("ready body must produce a frame")
            .expect("source frame succeeds");
        assert_eq!(frame.into_data().expect("source emits data"), "frame");
        assert_eq!(polls.load(Ordering::SeqCst), expected_polls);
    }

    drop(body);
    assert_eq!(
        Arc::strong_count(&polls),
        1,
        "dropping the relay body drops its source"
    );
}

#[test]
fn strips_connection_scoped_headers_and_preserves_trailer_declaration() {
    let mut headers = HeaderMap::new();
    headers.append(
        CONNECTION,
        HeaderValue::from_static("keep-alive, x-private"),
    );
    headers.append(CONNECTION, HeaderValue::from_static("proxy-connection"));
    headers.insert("keep-alive", HeaderValue::from_static("timeout=5"));
    headers.insert("proxy-connection", HeaderValue::from_static("keep-alive"));
    headers.insert("x-private", HeaderValue::from_static("secret"));
    headers.append(TRAILER, HeaderValue::from_static("x-checksum"));
    headers.append(TRAILER, HeaderValue::from_static("x-signature"));
    headers.append("x-end-to-end", HeaderValue::from_static("one"));
    headers.append("x-end-to-end", HeaderValue::from_static("two"));

    strip_hop_by_hop_headers(&mut headers).expect("valid headers");

    assert!(!headers.contains_key(CONNECTION));
    assert!(!headers.contains_key("keep-alive"));
    assert!(!headers.contains_key("proxy-connection"));
    assert!(!headers.contains_key("x-private"));
    assert_eq!(
        headers
            .get_all(TRAILER)
            .iter()
            .map(|value| value.to_str().expect("ASCII trailer declaration"))
            .collect::<Vec<_>>(),
        ["x-checksum", "x-signature"]
    );
    assert_eq!(
        headers
            .get_all("x-end-to-end")
            .iter()
            .map(|value| value.to_str().expect("ASCII test header"))
            .collect::<Vec<_>>(),
        ["one", "two"]
    );
}

#[test]
fn removes_trailer_declaration_when_connection_nominates_it() {
    let mut headers = HeaderMap::new();
    headers.insert(CONNECTION, HeaderValue::from_static("trailer"));
    headers.insert(TRAILER, HeaderValue::from_static("x-checksum"));

    strip_hop_by_hop_headers(&mut headers).expect("valid headers");

    assert!(!headers.contains_key(TRAILER));
}

#[test]
fn rewrites_only_the_request_head() {
    let (release, receiver) = oneshot::channel();
    let body = CausalBody::new(receiver, HeaderMap::new());
    let mut request = Request::post("http://old.example/v1/responses")
        .header(HOST, "old.example")
        .header("x-route-token", "private")
        .body(body)
        .expect("valid request");
    *request.version_mut() = http::Version::HTTP_2;
    request
        .headers_mut()
        .append("x-preserved", HeaderValue::from_static("first"));
    request
        .headers_mut()
        .append("x-preserved", HeaderValue::from_static("second"));

    let destination = "https://worker.example:8443/v1/responses?stream=true"
        .parse()
        .expect("valid destination");
    let request = prepare_forward_request(
        request,
        destination,
        &[HeaderName::from_static("x-route-token")],
    )
    .expect("request can be forwarded");

    assert_eq!(
        request.uri(),
        &"https://worker.example:8443/v1/responses?stream=true"
            .parse::<Uri>()
            .expect("valid expected URI")
    );
    assert_eq!(request.headers()[HOST], "worker.example:8443");
    assert_eq!(request.version(), http::Version::HTTP_11);
    assert!(!request.headers().contains_key("x-route-token"));
    assert_eq!(request.headers().get_all("x-preserved").iter().count(), 2);

    drop(request);
    assert!(
        release.send(()).is_err(),
        "the unchanged body owns the receiver"
    );
}

#[tokio::test]
async fn forwards_first_frame_before_source_releases_second_and_preserves_trailers() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind test server");
    let address = listener.local_addr().expect("bound address");
    let (release_second, wait_for_release) = oneshot::channel();

    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.expect("accept test client");
        let wait_for_release = Arc::new(Mutex::new(Some(wait_for_release)));
        let service = service_fn(move |_request: Request<Incoming>| {
            let wait_for_release = wait_for_release
                .lock()
                .expect("release gate lock")
                .take()
                .expect("test server receives exactly one request");
            async move {
                let mut trailers = HeaderMap::new();
                trailers.append("x-checksum", HeaderValue::from_static("one"));
                trailers.append("x-checksum", HeaderValue::from_static("two"));
                let body = box_body(CausalBody::new(wait_for_release, trailers));
                let response = Response::builder()
                    .header(TRAILER, "x-checksum")
                    .body(body)
                    .expect("valid response");
                Ok::<_, Infallible>(response)
            }
        });

        let mut connection = http1::Builder::new();
        connection.keep_alive(false);
        connection
            .serve_connection(TokioIo::new(stream), service)
            .await
            .expect("serve causal response");
    });

    let client = pooled_http_client();
    let request = Request::get(format!("http://{address}/v1/responses"))
        .header(TE, "trailers")
        .body(box_body(Empty::<Bytes>::new()))
        .expect("valid request");
    let response = client.request(request).await.expect("request succeeds");
    assert_eq!(response.headers()[TRAILER], "x-checksum");

    let mut body = box_body(response.into_body());
    let first = body
        .frame()
        .await
        .expect("first frame exists")
        .expect("first frame succeeds")
        .into_data()
        .expect("first frame is data");
    assert_eq!(first, "event-a\n\n");

    let second = body.frame();
    tokio::pin!(second);
    assert!(futures_util::poll!(second.as_mut()).is_pending());
    release_second.send(()).expect("release source");

    let second = second
        .await
        .expect("second frame exists")
        .expect("second frame succeeds")
        .into_data()
        .expect("second frame is data");
    assert_eq!(second, "event-b\n\n");

    let trailers = body
        .frame()
        .await
        .expect("trailer frame exists")
        .expect("trailer frame succeeds")
        .into_trailers()
        .expect("last frame contains trailers");
    let values = trailers
        .get_all("x-checksum")
        .iter()
        .map(|value| value.to_str().expect("ASCII trailer"))
        .collect::<Vec<_>>();
    assert_eq!(values, ["one", "two"]);
    assert!(body.frame().await.is_none());

    drop(client);
    server.await.expect("server task succeeds");
}

#[tokio::test]
async fn h2_preserves_duplicate_trailer_multimap_values() {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind test server");
    let address = listener.local_addr().expect("bound address");
    let (release_second, wait_for_release) = oneshot::channel();

    let server = tokio::spawn(async move {
        let (stream, _) = listener.accept().await.expect("accept test client");
        let release = Arc::new(Mutex::new(Some(wait_for_release)));
        let service = service_fn(move |_request: Request<Incoming>| {
            let wait_for_release = release
                .lock()
                .expect("release gate lock")
                .take()
                .expect("test server receives exactly one request");
            async move {
                let mut trailers = HeaderMap::new();
                trailers.append("x-checksum", HeaderValue::from_static("one"));
                trailers.append("x-checksum", HeaderValue::from_static("two"));
                Ok::<_, Infallible>(Response::new(box_body(CausalBody::new(
                    wait_for_release,
                    trailers,
                ))))
            }
        });

        http2::Builder::new(TokioExecutor::new())
            .serve_connection(TokioIo::new(stream), service)
            .await
            .expect("serve causal HTTP/2 response");
    });

    let client = pooled_h2c_client();
    let request = Request::get(format!("http://{address}/v1/messages"))
        .body(box_body(Empty::<Bytes>::new()))
        .expect("valid request");
    let response = client.request(request).await.expect("request succeeds");
    let mut body = box_body(response.into_body());
    assert_eq!(
        body.frame()
            .await
            .expect("first frame")
            .expect("first frame succeeds")
            .into_data()
            .expect("data frame"),
        "event-a\n\n"
    );
    release_second.send(()).expect("release source");
    assert_eq!(
        body.frame()
            .await
            .expect("second frame")
            .expect("second frame succeeds")
            .into_data()
            .expect("data frame"),
        "event-b\n\n"
    );
    let trailers = body
        .frame()
        .await
        .expect("trailer frame")
        .expect("trailer succeeds")
        .into_trailers()
        .expect("trailers");
    let values = trailers
        .get_all("x-checksum")
        .iter()
        .map(|value| value.to_str().expect("ASCII trailer"))
        .collect::<Vec<_>>();
    assert_eq!(values, ["one", "two"]);
    assert!(body.frame().await.is_none());

    drop(client);
    server.abort();
}

#[tokio::test]
async fn relay_is_causally_non_aggregating_for_openai_and_anthropic_over_http1() {
    assert_causal_relay(TestProtocol::Http1, "/v1/responses").await;
    assert_causal_relay(TestProtocol::Http1, "/v1/messages").await;
}

#[tokio::test]
async fn relay_is_causally_non_aggregating_for_openai_and_anthropic_over_http2() {
    assert_causal_relay(TestProtocol::Http2, "/v1/responses").await;
    assert_causal_relay(TestProtocol::Http2, "/v1/messages").await;
}

async fn assert_exact_relay_fidelity(protocol: TestProtocol) {
    let chunks = [
        Bytes::from_static(b": heartbeat\r\n\r\n"),
        Bytes::from_static(b"event: delta\r\nid: 17\r\nretry: 500\r\n"),
        Bytes::new(),
        Bytes::from_static(b"data: first\r\ndata: second\r\n\r\n"),
        Bytes::from_static(b"data: \xff\x00\xfe\r\n\r\n"),
        Bytes::from_static(b"data: [DONE]\r\n\r\n"),
    ];
    let expected = chunks
        .iter()
        .flat_map(|chunk| chunk.iter().copied())
        .collect::<Vec<_>>();

    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind fidelity provider");
    let provider = listener.local_addr().expect("bound provider address");
    let service = service_fn(move |_request: Request<Incoming>| {
        let chunks = chunks.clone();
        async move {
            let mut trailers = HeaderMap::new();
            trailers.append("x-checksum", HeaderValue::from_static("first"));
            trailers.append("x-checksum", HeaderValue::from_static("second"));
            trailers.append("x-binary-safe", HeaderValue::from_static("yes"));
            let frames = chunks
                .into_iter()
                .map(Frame::data)
                .chain(std::iter::once(Frame::trailers(trailers)));
            let mut response = Response::builder()
                .status(StatusCode::PARTIAL_CONTENT)
                .header(TRAILER, "x-checksum, x-binary-safe")
                .body(box_body(FramesBody::new(frames)))
                .expect("valid fidelity response");
            response
                .headers_mut()
                .append(SET_COOKIE, HeaderValue::from_static("a=1"));
            response
                .headers_mut()
                .append(SET_COOKIE, HeaderValue::from_static("b=2"));
            Ok::<_, Infallible>(response)
        }
    });
    let provider_task = tokio::spawn(serve_one_connection(listener, protocol, service));
    let (relay, relay_task) = spawn_relay(protocol, provider).await;

    let client = client_for(protocol);
    let response = client
        .request(request_with_empty_body(
            format!("http://{relay}/v1/responses"),
            protocol,
        ))
        .await
        .expect("relay responds");
    assert_eq!(response.status(), StatusCode::PARTIAL_CONTENT);
    assert_eq!(
        response
            .headers()
            .get_all(SET_COOKIE)
            .iter()
            .map(|value| value.to_str().expect("ASCII cookie"))
            .collect::<Vec<_>>(),
        ["a=1", "b=2"]
    );

    let mut actual = Vec::new();
    let mut actual_trailers = None;
    let mut body = box_body(response.into_body());
    while let Some(frame) = body.frame().await {
        let frame = frame.expect("fidelity frame succeeds");
        match frame.into_data() {
            Ok(data) => actual.extend_from_slice(&data),
            Err(frame) => {
                actual_trailers = Some(frame.into_trailers().expect("only data or trailers"));
            }
        }
    }
    assert_eq!(actual, expected);
    let trailers = actual_trailers.expect("trailers preserved");
    assert_eq!(
        trailers
            .get_all("x-checksum")
            .iter()
            .map(|value| value.to_str().expect("ASCII checksum"))
            .collect::<Vec<_>>(),
        ["first", "second"]
    );
    assert_eq!(trailers["x-binary-safe"], "yes");

    drop(client);
    match protocol {
        TestProtocol::Http1 => {
            relay_task.await.expect("relay task succeeds");
            provider_task.await.expect("provider task succeeds");
        }
        TestProtocol::Http2 => {
            relay_task.abort();
            provider_task.abort();
        }
    }
}

#[tokio::test]
async fn relay_preserves_exact_bytes_duplicate_headers_and_trailers_over_http1() {
    assert_exact_relay_fidelity(TestProtocol::Http1).await;
}

#[tokio::test]
async fn relay_preserves_exact_bytes_duplicate_headers_and_trailers_over_http2() {
    assert_exact_relay_fidelity(TestProtocol::Http2).await;
}

#[tokio::test]
async fn slow_http2_reader_applies_bounded_backpressure_and_then_resumes() {
    const FRAME_COUNT: usize = 128;
    const FRAME_SIZE: usize = 64 * 1024;

    let polls = Arc::new(AtomicUsize::new(0));
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind backpressure provider");
    let provider = listener.local_addr().expect("bound provider address");
    let provider_polls = polls.clone();
    let service = service_fn(move |_request: Request<Incoming>| {
        let polls = provider_polls.clone();
        async move {
            Ok::<_, Infallible>(Response::new(box_body(CountedBody {
                remaining: FRAME_COUNT,
                frame: Bytes::from(vec![0x5a; FRAME_SIZE]),
                polls,
            })))
        }
    });
    let provider_task = tokio::spawn(serve_one_connection(listener, TestProtocol::Http2, service));
    let (relay, relay_task) = spawn_relay(TestProtocol::Http2, provider).await;

    let client = pooled_h2c_client();
    let response = client
        .request(request_with_empty_body(
            format!("http://{relay}/v1/responses"),
            TestProtocol::Http2,
        ))
        .await
        .expect("relay returns response head");
    assert!(
        polls.load(Ordering::SeqCst) < FRAME_COUNT,
        "an unread downstream must stop the provider before the full 8 MiB body is polled"
    );

    let mut received = 0;
    let mut body = box_body(response.into_body());
    while let Some(frame) = body.frame().await {
        received += frame
            .expect("backpressure frame succeeds")
            .into_data()
            .expect("provider emits only data")
            .len();
    }
    assert_eq!(received, FRAME_COUNT * FRAME_SIZE);
    assert_eq!(polls.load(Ordering::SeqCst), FRAME_COUNT + 1);

    drop(client);
    relay_task.abort();
    provider_task.abort();
}

#[tokio::test]
async fn dropping_http2_client_body_promptly_cancels_provider_body() {
    let (dropped, wait_for_drop) = oneshot::channel();
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind cancellation provider");
    let provider = listener.local_addr().expect("bound provider address");
    let dropped = Arc::new(Mutex::new(Some(dropped)));
    let service = service_fn(move |_request: Request<Incoming>| {
        let dropped = dropped
            .lock()
            .expect("cancellation signal lock")
            .take()
            .expect("provider receives exactly one request");
        async move {
            Ok::<_, Infallible>(Response::new(box_body(CancellationBody {
                first_sent: false,
                dropped: Some(dropped),
            })))
        }
    });
    let provider_task = tokio::spawn(serve_one_connection(listener, TestProtocol::Http2, service));
    let (relay, relay_task) = spawn_relay(TestProtocol::Http2, provider).await;

    let client = pooled_h2c_client();
    let response = client
        .request(request_with_empty_body(
            format!("http://{relay}/v1/responses"),
            TestProtocol::Http2,
        ))
        .await
        .expect("relay returns response head");
    let mut body = box_body(response.into_body());
    assert_eq!(
        body.frame()
            .await
            .expect("first frame exists")
            .expect("first frame succeeds")
            .into_data()
            .expect("first frame is data"),
        "first\n\n"
    );
    drop(body);
    drop(client);

    tokio::time::timeout(Duration::from_secs(2), wait_for_drop)
        .await
        .expect("provider body cancellation must be prompt")
        .expect("provider drop signal sent");
    relay_task.abort();
    provider_task.abort();
}

async fn spawn_multiplexed_provider(
    connections: Arc<AtomicUsize>,
) -> (std::net::SocketAddr, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind multiplexed provider");
    let address = listener.local_addr().expect("bound provider address");
    let task = tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await.expect("accept provider client");
            connections.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                let service = service_fn(|request: Request<Incoming>| async move {
                    let sequence = request.uri().path().trim_start_matches('/').to_owned();
                    let frames = (0..4).map(|part| Frame::data(multiplexed_chunk(&sequence, part)));
                    Ok::<_, Infallible>(Response::new(box_body(FramesBody::new(frames))))
                });
                let mut builder = http2::Builder::new(TokioExecutor::new());
                builder.max_concurrent_streams(256);
                builder.max_pending_accept_reset_streams(256);
                let _ = builder
                    .serve_connection(TokioIo::new(stream), service)
                    .await;
            });
        }
    });
    (address, task)
}

fn multiplexed_chunk(sequence: &str, part: usize) -> Bytes {
    let prefix = format!("stream={sequence};part={part};");
    let mut chunk = vec![b'x'; 512];
    chunk[..prefix.len()].copy_from_slice(prefix.as_bytes());
    chunk[511] = b'\n';
    Bytes::from(chunk)
}

async fn spawn_multiplexed_relay(
    provider: std::net::SocketAddr,
    connections: Arc<AtomicUsize>,
) -> (std::net::SocketAddr, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind multiplexed relay");
    let address = listener.local_addr().expect("bound relay address");
    let upstream = pooled_h2c_client();
    let task = tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await.expect("accept relay client");
            connections.fetch_add(1, Ordering::SeqCst);
            let upstream = upstream.clone();
            tokio::spawn(async move {
                let service = service_fn(move |request: Request<Incoming>| {
                    let upstream = upstream.clone();
                    async move {
                        let path = request
                            .uri()
                            .path_and_query()
                            .map(|value| value.as_str())
                            .unwrap_or("/");
                        let destination = format!("http://{provider}{path}")
                            .parse()
                            .expect("valid provider URI");
                        let request =
                            prepare_forward_request(request.map(box_body), destination, &[])
                                .expect("valid multiplexed request head");
                        let response = upstream.request(request).await.expect("provider responds");
                        Ok::<_, Infallible>(
                            prepare_forward_response(response, &[])
                                .expect("valid multiplexed response head")
                                .map(box_body),
                        )
                    }
                });
                let mut builder = crate::daemon::worker::worker_connection_builder();
                builder.http2().max_concurrent_streams(256);
                builder.http2().max_pending_accept_reset_streams(256);
                let _ = builder
                    .serve_connection(TokioIo::new(stream), service)
                    .await;
            });
        }
    });
    (address, task)
}

#[tokio::test]
async fn multiplexed_http2_keeps_128_concurrent_streams_isolated() {
    const STREAMS: usize = 128;

    let provider_connections = Arc::new(AtomicUsize::new(0));
    let relay_connections = Arc::new(AtomicUsize::new(0));
    let (provider, provider_task) = spawn_multiplexed_provider(provider_connections.clone()).await;
    let (relay, relay_task) = spawn_multiplexed_relay(provider, relay_connections.clone()).await;
    let client = pooled_h2c_client();

    // Warm both pools before introducing concurrency so all work multiplexes over established
    // HTTP/2 connections rather than racing connection establishment.
    let warm = client
        .request(request_with_empty_body(
            format!("http://{relay}/warm"),
            TestProtocol::Http2,
        ))
        .await
        .expect("warm request succeeds");
    let mut warm_body = box_body(warm.into_body());
    while warm_body.frame().await.is_some() {}

    let mut tasks = Vec::with_capacity(STREAMS);
    for sequence in 0..STREAMS {
        let client = client.clone();
        tasks.push(tokio::spawn(async move {
            let response = client
                .request(request_with_empty_body(
                    format!("http://{relay}/{sequence}"),
                    TestProtocol::Http2,
                ))
                .await
                .expect("concurrent request succeeds");
            let mut body = box_body(response.into_body());
            let mut actual = Vec::new();
            while let Some(frame) = body.frame().await {
                actual.extend_from_slice(
                    &frame
                        .expect("concurrent frame succeeds")
                        .into_data()
                        .expect("concurrent provider emits data"),
                );
            }
            let expected = (0..4)
                .flat_map(|part| multiplexed_chunk(&sequence.to_string(), part))
                .collect::<Vec<_>>();
            assert_eq!(actual, expected);
        }));
    }
    for task in tasks {
        task.await.expect("stream verification task succeeds");
    }

    assert_eq!(relay_connections.load(Ordering::SeqCst), 1);
    assert_eq!(provider_connections.load(Ordering::SeqCst), 1);

    drop(client);
    relay_task.abort();
    provider_task.abort();
}

async fn spawn_pooled_http1_provider() -> (std::net::SocketAddr, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind pooled HTTP/1.1 provider");
    let address = listener.local_addr().expect("bound provider address");
    let task = tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await.expect("accept provider client");
            tokio::spawn(async move {
                let service = service_fn(|request: Request<Incoming>| async move {
                    let sequence = request.uri().path().trim_start_matches('/').to_owned();
                    let frames = (0..4).map(|part| Frame::data(multiplexed_chunk(&sequence, part)));
                    Ok::<_, Infallible>(Response::new(box_body(FramesBody::new(frames))))
                });
                let _ = http1::Builder::new()
                    .serve_connection(TokioIo::new(stream), service)
                    .await;
            });
        }
    });
    (address, task)
}

async fn spawn_pooled_http1_relay(
    provider: std::net::SocketAddr,
) -> (std::net::SocketAddr, JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind pooled HTTP/1.1 relay");
    let address = listener.local_addr().expect("bound relay address");
    let upstream = pooled_http_client();
    let task = tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await.expect("accept relay client");
            let upstream = upstream.clone();
            tokio::spawn(async move {
                let service = service_fn(move |request: Request<Incoming>| {
                    let upstream = upstream.clone();
                    async move {
                        let path = request
                            .uri()
                            .path_and_query()
                            .map(|value| value.as_str())
                            .unwrap_or("/");
                        let destination = format!("http://{provider}{path}")
                            .parse()
                            .expect("valid provider URI");
                        let request =
                            prepare_forward_request(request.map(box_body), destination, &[])
                                .expect("valid pooled request head");
                        let response = upstream.request(request).await.expect("provider responds");
                        Ok::<_, Infallible>(
                            prepare_forward_response(response, &[])
                                .expect("valid pooled response head")
                                .map(box_body),
                        )
                    }
                });
                let _ = http1::Builder::new()
                    .serve_connection(TokioIo::new(stream), service)
                    .await;
            });
        }
    });
    (address, task)
}

#[tokio::test]
async fn pooled_http1_keeps_128_concurrent_streams_isolated() {
    const STREAMS: usize = 128;
    // Client, relay, and provider share this process: about 4 sockets per HTTP/1.1 stream.
    crate::test_support::ensure_open_file_limit((STREAMS * 8) as u64);

    let (provider, provider_task) = spawn_pooled_http1_provider().await;
    let (relay, relay_task) = spawn_pooled_http1_relay(provider).await;
    let client = pooled_http_client();
    let mut tasks = Vec::with_capacity(STREAMS);
    for sequence in 0..STREAMS {
        let client = client.clone();
        tasks.push(tokio::spawn(async move {
            let response = client
                .request(request_with_empty_body(
                    format!("http://{relay}/{sequence}"),
                    TestProtocol::Http1,
                ))
                .await
                .expect("concurrent request succeeds");
            let mut body = box_body(response.into_body());
            let mut actual = Vec::new();
            while let Some(frame) = body.frame().await {
                actual.extend_from_slice(
                    &frame
                        .expect("concurrent frame succeeds")
                        .into_data()
                        .expect("concurrent provider emits data"),
                );
            }
            let sequence = sequence.to_string();
            let expected = (0..4)
                .flat_map(|part| multiplexed_chunk(&sequence, part))
                .collect::<Vec<_>>();
            assert_eq!(actual, expected);
        }));
    }
    for task in tasks {
        task.await.expect("stream verification task succeeds");
    }

    drop(client);
    relay_task.abort();
    provider_task.abort();
}

#[tokio::test]
async fn websocket_clients_share_the_connection_pool() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let destination = format!("http://{}/", listener.local_addr().unwrap());
    let connections = Arc::new(AtomicUsize::new(0));
    let accepted = Arc::clone(&connections);
    let server = tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await.unwrap();
            accepted.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                let service = service_fn(|_| async {
                    Ok::<_, Infallible>(Response::new(Empty::<Bytes>::new()))
                });
                let _ = http1::Builder::new()
                    .serve_connection(TokioIo::new(stream), service)
                    .await;
            });
        }
    });
    for _ in 0..2 {
        let client = pooled_websocket_client().unwrap();
        let request = Request::get(&destination)
            .body(box_body(Empty::<Bytes>::new()))
            .unwrap();
        client
            .request(request)
            .await
            .unwrap()
            .into_body()
            .collect()
            .await
            .unwrap();
    }
    assert_eq!(connections.load(Ordering::SeqCst), 1);
    server.abort();
}

#[tokio::test]
async fn worker_http2_flow_control_preserves_concurrent_large_uploads() {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let address = listener.local_addr().unwrap();
    let connections = Arc::new(AtomicUsize::new(0));
    let accepted = connections.clone();
    let server = tokio::spawn(async move {
        loop {
            let (stream, _) = listener.accept().await.unwrap();
            accepted.fetch_add(1, Ordering::SeqCst);
            tokio::spawn(async move {
                let service = service_fn(|request: Request<Incoming>| async move {
                    let bytes = request.into_body().collect().await.unwrap().to_bytes();
                    Ok::<_, Infallible>(Response::new(Full::new(bytes)))
                });
                let _ = crate::daemon::worker::worker_connection_builder()
                    .serve_connection(TokioIo::new(stream), service)
                    .await;
            });
        }
    });
    let client = pooled_h2c_client();
    let uri = format!("http://{address}/upload");
    let warm = client
        .request(
            Request::post(&uri)
                .body(box_body(Full::new(Bytes::from_static(b"warm"))))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(warm.into_body().collect().await.unwrap().to_bytes(), "warm");
    let mut uploads = tokio::task::JoinSet::new();
    for index in 0..16u8 {
        let client = client.clone();
        let uri = uri.clone();
        uploads.spawn(async move {
            let expected = Bytes::from(vec![index; 1024 * 1024]);
            let response = client
                .request(
                    Request::post(uri)
                        .body(box_body(Full::new(expected.clone())))
                        .unwrap(),
                )
                .await
                .unwrap();
            assert_eq!(response.version(), Version::HTTP_2);
            assert_eq!(
                response.into_body().collect().await.unwrap().to_bytes(),
                expected
            );
        });
    }
    tokio::time::timeout(Duration::from_secs(10), async {
        while let Some(result) = uploads.join_next().await {
            result.unwrap();
        }
    })
    .await
    .expect("concurrent uploads must make progress");
    assert_eq!(connections.load(Ordering::SeqCst), 1);
    server.abort();
}

#[tokio::test]
async fn http_model_hosts_provider_hop_filters_headers_and_trailers_without_decoding_data() {
    let config = crate::configuration::GatewayConfig {
        openai_base_url: "http://model.test:8000/custom/v1".into(),
        insecure_http_model_hosts: crate::configuration::HttpModelHosts::parse(vec![
            "model.test".into(),
            "other.test".into(),
        ])
        .unwrap(),
        ..Default::default()
    };
    for (url, client_named, allowed) in [
        ("http://model.test:8000/custom/v1/responses", false, true),
        ("http://model.test:8000/custom/v1/responses", true, false),
        ("http://model.test:9000/responses", false, false),
        ("http://other.test:8000/responses", false, false),
        ("http://unlisted.test:8000/responses", false, false),
    ] {
        let trailers = HeaderMap::from_iter([
            (
                HeaderName::from_static("authorization"),
                HeaderValue::from_static("Bearer trailer-secret"),
            ),
            (
                HeaderName::from_static("x-custom-token"),
                HeaderValue::from_static("trailer-secret"),
            ),
            (
                HeaderName::from_static("content-language"),
                HeaderValue::from_static("en"),
            ),
        ]);
        let frames = futures_util::stream::iter([
            Ok::<_, Infallible>(Frame::data(Bytes::from_static(b"opaque-compressed-body"))),
            Ok(Frame::trailers(trailers)),
        ]);
        let request = Request::post("/responses")
            .header("authorization", "Bearer header-secret")
            .header("cookie", "session=secret")
            .header("x-custom-token", "secret")
            .header("content-encoding", "gzip")
            .header("content-type", "application/json")
            .body(http_body_util::StreamBody::new(frames))
            .unwrap();
        let request =
            prepare_provider_request(request, url.parse().unwrap(), &[], &config, client_named);
        assert_eq!(
            request.is_ok(),
            allowed,
            "{url}, client_named={client_named}"
        );
        if let Ok(request) = request {
            assert_eq!(request.headers()["content-encoding"], "gzip");
            assert_eq!(request.headers().len(), 4); // content type/encoding and generated Host/TE
            let body = request.into_body().collect().await.unwrap();
            let trailers = body.trailers().unwrap();
            assert_eq!(trailers.len(), 1);
            assert_eq!(trailers["content-language"], "en");
            assert_eq!(body.to_bytes(), "opaque-compressed-body");
        }
    }
    for method in [Method::CONNECT, Method::GET] {
        let request = Request::builder()
            .method(method)
            .header(UPGRADE, "websocket")
            .body(Full::new(Bytes::new()))
            .unwrap();
        assert!(
            prepare_provider_request(
                request,
                "http://model.test:8000/".parse().unwrap(),
                &[],
                &config,
                false
            )
            .is_err()
        );
    }
}

#[test]
fn http_model_hosts_provider_hop_preserves_known_body_lengths_on_every_transport() {
    let config = crate::configuration::GatewayConfig {
        openai_base_url: "http://model.test:8000/v1".into(),
        insecure_http_model_hosts: crate::configuration::HttpModelHosts::parse(vec![
            "model.test".into(),
        ])
        .unwrap(),
        ..Default::default()
    };
    for url in [
        "http://model.test:8000/v1/responses",
        "https://model.test/v1/responses",
        "http://127.0.0.1:8000/v1/responses",
    ] {
        let request = Request::post("/responses")
            .body(Full::new(Bytes::from_static(b"opaque-body")))
            .unwrap();
        let request =
            prepare_provider_request(request, url.parse().unwrap(), &[], &config, false).unwrap();
        assert_eq!(request.body().size_hint().exact(), Some(11), "{url}");
    }
}

#[test]
fn http_model_hosts_provider_hop_removes_the_gemini_query_key() {
    let config = crate::configuration::GatewayConfig {
        gemini_base_url: "http://model.test:8000".into(),
        insecure_http_model_hosts: crate::configuration::HttpModelHosts::parse(vec![
            "model.test".into(),
        ])
        .unwrap(),
        ..Default::default()
    };
    let request = Request::post("/v1/responses")
        .body(Full::new(Bytes::from_static(b"{}")))
        .unwrap();
    let prepared = prepare_provider_request(
        request,
        "http://model.test:8000/v1/responses?key=query-secret&alt=json"
            .parse()
            .unwrap(),
        &[],
        &config,
        false,
    )
    .unwrap();
    assert_eq!(prepared.uri().query(), Some("alt=json"));

    let request = Request::post("/v1/responses")
        .body(Full::new(Bytes::from_static(b"{}")))
        .unwrap();
    let prepared = prepare_provider_request(
        request,
        "https://provider.example/v1/responses?key=query-secret"
            .parse()
            .unwrap(),
        &[],
        &config,
        false,
    )
    .unwrap();
    assert_eq!(prepared.uri().query(), Some("key=query-secret"));
}

#[test]
fn http_model_hosts_provider_hop_removes_the_gemini_dollar_key() {
    let config = crate::configuration::GatewayConfig {
        gemini_base_url: "http://model.test:8000".into(),
        insecure_http_model_hosts: crate::configuration::HttpModelHosts::parse(vec![
            "model.test".into(),
        ])
        .unwrap(),
        ..Default::default()
    };
    let request = Request::post("/v1/responses")
        .body(Full::new(Bytes::from_static(b"{}")))
        .unwrap();
    let prepared = prepare_provider_request(
        request,
        "http://model.test:8000/v1/responses?%24key=query-secret&alt=json"
            .parse()
            .unwrap(),
        &[],
        &config,
        false,
    )
    .unwrap();
    assert_eq!(prepared.uri().query(), Some("alt=json"));
}

#[test]
fn http_model_hosts_provider_hop_removes_gemini_oauth_tokens() {
    let config = crate::configuration::GatewayConfig {
        gemini_base_url: "http://model.test:8000".into(),
        insecure_http_model_hosts: crate::configuration::HttpModelHosts::parse(vec![
            "model.test".into(),
        ])
        .unwrap(),
        ..Default::default()
    };
    let request = Request::post("/v1/responses")
        .body(Full::new(Bytes::from_static(b"{}")))
        .unwrap();
    let prepared = prepare_provider_request(
        request,
        "http://model.test:8000/v1/responses?access_token=a&oauth_token=b&alt=json"
            .parse()
            .unwrap(),
        &[],
        &config,
        false,
    )
    .unwrap();
    assert_eq!(prepared.uri().query(), Some("alt=json"));
}

#[tokio::test]
async fn gemini_trailer_filter_keeps_data_and_allowed_trailers() {
    use http_body_util::BodyExt;
    let mut trailers = axum::http::HeaderMap::new();
    trailers.insert("x-goog-api-key", "caller-key".parse().unwrap());
    trailers.insert("authorization", "Bearer unrelated".parse().unwrap());
    trailers.insert("cookie", "session=caller".parse().unwrap());
    trailers.insert("x-nemo-relay-client-token", "proof".parse().unwrap());
    trailers.insert("x-checksum", "abc".parse().unwrap());
    let frames = vec![
        Ok::<_, std::convert::Infallible>(hyper::body::Frame::data(bytes::Bytes::from_static(
            b"payload",
        ))),
        Ok(hyper::body::Frame::trailers(trailers)),
    ];
    let body = super::TrailerFilter::new(
        http_body_util::StreamBody::new(futures_util::stream::iter(frames)),
        crate::daemon::common::routes::apply_gemini_header_policy,
    );
    let collected = body.collect().await.unwrap();
    let trailers = collected.trailers().cloned().expect("trailers");
    assert_eq!(collected.to_bytes(), bytes::Bytes::from_static(b"payload"));
    assert_eq!(trailers["x-goog-api-key"], "caller-key");
    assert_eq!(trailers["x-checksum"], "abc");
    for name in ["authorization", "cookie", "x-nemo-relay-client-token"] {
        assert!(!trailers.contains_key(name), "{name}");
    }
}
