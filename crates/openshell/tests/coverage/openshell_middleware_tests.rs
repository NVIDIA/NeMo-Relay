// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{sync::Arc, time::Duration};

use nemo_relay_runtime::api::registry::{
    deregister_llm_request_intercept, register_llm_request_intercept,
};
use nemo_relay_types::api::runtime::LlmRequestInterceptFn;
use nemo_relay_types::codec::request::{ContentPart, Message, MessageContent};
use nemo_relay_types::error::FlowError;
use serde_json::json;
use tokio::net::TcpListener;
use tokio::task::JoinHandle;
use tonic::client::Grpc;
use tonic::transport::{Channel, Endpoint};
use tonic::{Code, Streaming};

use super::wire::openshell::middleware::v1 as protocol;
use super::*;
use protocol::{
    Decision, HttpBegin, HttpBodyLimits, HttpBodyMode, HttpHeader, HttpInspect,
    HttpRequestHookPreflight, HttpRequestPreflightHead, HttpRequestTarget, HttpWholeBody,
    http_inspect, http_preflight_result, http_request_hook_event::Event,
    http_request_hook_result::Result as Reply, http_whole_body_result::Body,
};

struct RegisteredCheck(&'static str);

impl RegisteredCheck {
    fn new(name: &'static str, check: LlmRequestInterceptFn) -> Self {
        register_llm_request_intercept(name, 0, false, check).unwrap();
        Self(name)
    }
}

impl Drop for RegisteredCheck {
    fn drop(&mut self) {
        let _ = deregister_llm_request_intercept(self.0);
    }
}

struct RequestHook {
    client: Grpc<Channel>,
    server: JoinHandle<()>,
}

impl RequestHook {
    async fn start(check: &'static str, raw_json: bool) -> Self {
        Self::for_service(CodecService {
            request: Some(ServiceCheck::Legacy(model_request::LegacyCheck::new(
                check,
                if raw_json {
                    LegacyInput::ProviderJson
                } else {
                    LegacyInput::Decoded
                },
            ))),
            response: None,
            websocket: None,
        })
        .await
    }

    async fn for_service(service: CodecService) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = Endpoint::from_shared(format!("http://{}", listener.local_addr().unwrap()))
            .unwrap()
            .connect_timeout(Duration::from_secs(5));
        let incoming = async_stream::stream! {
            loop {
                yield listener.accept().await.map(|(stream, _)| stream);
            }
        };
        let server = tokio::spawn(async move {
            Server::builder()
                .add_service(HttpHooksServer::new(service.clone()))
                .add_service(SupervisorMiddlewareServer::new(service))
                .serve_with_incoming(incoming)
                .await
                .unwrap();
        });
        let client = Grpc::new(endpoint.connect().await.unwrap());
        Self { client, server }
    }

    async fn exchange(&mut self, events: Vec<Event>) -> Streaming<HttpRequestHookResult> {
        self.exchange_hook(
            "/openshell.middleware.v1.HttpHooks/EvaluateHttpRequestHook",
            events
                .into_iter()
                .map(|event| HttpRequestHookEvent { event: Some(event) }),
        )
        .await
    }

    async fn exchange_hook<I, O>(
        &mut self,
        route: &'static str,
        events: impl IntoIterator<Item = I>,
    ) -> Streaming<O>
    where
        I: prost::Message + 'static,
        O: prost::Message + Default + 'static,
    {
        let events: Vec<_> = events.into_iter().collect();
        self.exchange_stream(route, tokio_stream::iter(events))
            .await
    }

    async fn exchange_stream<I, O>(
        &mut self,
        route: &'static str,
        events: impl Stream<Item = I> + Send + 'static,
    ) -> Streaming<O>
    where
        I: prost::Message + 'static,
        O: prost::Message + Default + 'static,
    {
        self.client.ready().await.unwrap();
        self.client
            .streaming(
                Request::new(events),
                route.parse().unwrap(),
                tonic_prost::ProstCodec::<I, O>::default(),
            )
            .await
            .unwrap()
            .into_inner()
    }
}

fn traffic_service(
    raw_request: Option<HookCheck>,
    response: Option<HookCheck>,
    websocket: Option<HookCheck>,
) -> CodecService {
    CodecService {
        request: raw_request.map(ServiceCheck::from),
        response,
        websocket: websocket.map(ServiceCheck::from),
    }
}

async fn drain_hook<T>(mut stream: Streaming<T>) -> Vec<T> {
    tokio::time::timeout(Duration::from_secs(5), async move {
        let mut results = Vec::new();
        while let Some(event) = stream.message().await.unwrap() {
            results.push(event);
        }
        results
    })
    .await
    .expect("hook should complete")
}

impl Drop for RequestHook {
    fn drop(&mut self) {
        self.server.abort();
    }
}

fn preflight(path: &str, limit: u64) -> HttpRequestHookPreflight {
    HttpRequestHookPreflight {
        request: Some(HttpRequestPreflightHead {
            target: Some(HttpRequestTarget {
                method: "POST".into(),
                path: path.into(),
                ..Default::default()
            }),
            headers: vec![HttpHeader {
                name: "content-type".into(),
                value: "application/json".into(),
            }],
        }),
        phase: SupervisorMiddlewarePhase::PreCredentials as i32,
        context: Some(protocol::RequestContext::default()),
        permitted_body_modes: vec![HttpBodyMode::WholeBody as i32],
        limits: Some(HttpBodyLimits {
            max_whole_body_bytes: limit,
            ..Default::default()
        }),
        ..Default::default()
    }
}

async fn next(stream: &mut Streaming<HttpRequestHookResult>) -> Result<Option<Reply>, Status> {
    tokio::time::timeout(Duration::from_secs(5), stream.message())
        .await
        .expect("request hook should respond")
        .map(|item| item.map(|result| result.result.expect("result oneof should be set")))
}

async fn assert_inspect(stream: &mut Streaming<HttpRequestHookResult>, expected_limit: u64) {
    let Some(Reply::PreflightResult(result)) = next(stream).await.unwrap() else {
        panic!("expected preflight decision");
    };
    let Some(http_preflight_result::Decision::Inspect(inspect)) = result.decision else {
        panic!("expected inspect decision");
    };
    let Some(http_inspect::Mode::WholeBody(mode)) = inspect.mode else {
        panic!("expected whole body mode");
    };
    assert_eq!(mode.max_body_bytes, expected_limit);
}

async fn exchange_body(
    hook: &mut RequestHook,
    path: &str,
    limit: u64,
    body: Vec<u8>,
) -> Streaming<HttpRequestHookResult> {
    let head = preflight(path, limit);
    let headers = head.request.as_ref().unwrap().headers.clone();
    exchange_body_with_headers(hook, head, headers, body).await
}

async fn exchange_body_with_headers(
    hook: &mut RequestHook,
    head: HttpRequestHookPreflight,
    headers: Vec<HttpHeader>,
    body: Vec<u8>,
) -> Streaming<HttpRequestHookResult> {
    let limit = head.limits.as_ref().unwrap().max_whole_body_bytes;
    let (sender, events) = mpsc::channel(2);
    sender
        .send(HttpRequestHookEvent {
            event: Some(Event::Preflight(head)),
        })
        .await
        .unwrap();
    let mut result = hook
        .exchange_stream(
            "/openshell.middleware.v1.HttpHooks/EvaluateHttpRequestHook",
            ReceiverStream::new(events),
        )
        .await;
    // OpenShell waits for the inspection decision before sending Begin.
    assert_inspect(&mut result, limit.min(LIMIT)).await;
    for event in [
        Event::Begin(HttpBegin { headers }),
        Event::WholeBody(HttpWholeBody {
            data: body,
            trailers: vec![],
        }),
    ] {
        sender
            .send(HttpRequestHookEvent { event: Some(event) })
            .await
            .unwrap();
    }
    result
}

async fn exchange_websocket_messages(
    hook: &mut RequestHook,
    path: &str,
    messages: Vec<String>,
) -> (
    protocol::WebSocketPreflightDecision,
    Streaming<WebSocketSessionEventResult>,
) {
    use protocol::web_socket_session_event::Event as SessionEvent;
    use protocol::web_socket_session_event_result::Result as SessionReply;

    let (sender, events) = mpsc::channel(2);
    sender
        .send(WebSocketSessionEvent {
            event: Some(SessionEvent::Preflight(protocol::WebSocketPreflight {
                session_id: "model-session".into(),
                phase: SupervisorMiddlewarePhase::PreCredentials as i32,
                middleware_name: "relay-model-check".into(),
                context: Some(protocol::RequestContext {
                    request_id: "model-request".into(),
                    sandbox_id: "model-sandbox".into(),
                    ..Default::default()
                }),
                target: Some(HttpRequestTarget {
                    method: "GET".into(),
                    path: path.into(),
                    ..Default::default()
                }),
                ..Default::default()
            })),
        })
        .await
        .unwrap();
    let mut stream: Streaming<WebSocketSessionEventResult> = hook
        .exchange_stream(
            "/openshell.middleware.v1.SupervisorMiddleware/EvaluateWebSocketSession",
            ReceiverStream::new(events),
        )
        .await;
    let reply = tokio::time::timeout(Duration::from_secs(5), stream.message())
        .await
        .expect("WebSocket preflight should respond")
        .unwrap()
        .unwrap();
    let Some(SessionReply::PreflightDecision(decision)) = reply.result else {
        panic!("expected a WebSocket preflight decision");
    };
    if decision.action() == protocol::WebSocketPreflightAction::Inspect {
        sender
            .send(WebSocketSessionEvent {
                event: Some(SessionEvent::SessionStart(
                    protocol::WebSocketSessionStart::default(),
                )),
            })
            .await
            .unwrap();
        for (sequence, text) in (1_u64..).zip(messages) {
            sender
                .send(WebSocketSessionEvent {
                    event: Some(SessionEvent::Message(protocol::WebSocketMessage {
                        sequence,
                        payload: Some(protocol::web_socket_message::Payload::Text(text)),
                    })),
                })
                .await
                .unwrap();
        }
    }
    drop(sender);
    (decision, stream)
}

#[tokio::test]
async fn request_model_hook_accepts_identity_but_rejects_compression() {
    use nemo_relay_types::api::openshell::{ModelBody, ModelInspection, ModelInspectionFailure};

    let check: HookCheck = Arc::new(|input| {
        Box::pin(async move {
            let decision = match input.event {
                HookEvent::HttpHead {
                    model_inspection: Some(ModelInspection::Available { .. }),
                    ..
                } => HookDecision::InspectModelRequest,
                HookEvent::HttpHead {
                    model_inspection:
                        Some(ModelInspection::Unavailable {
                            reason: ModelInspectionFailure::UnsupportedRepresentation,
                        }),
                    ..
                }
                | HookEvent::HttpBody {
                    model:
                        Some(ModelBody::Unavailable {
                            reason: ModelInspectionFailure::UnsupportedRepresentation,
                        }),
                    ..
                } => HookDecision::Deny,
                HookEvent::HttpBegin { .. }
                | HookEvent::HttpBody {
                    model: Some(ModelBody::Decoded { .. }),
                    ..
                } => HookDecision::Allow,
                event => panic!("unexpected request hook event: {event:?}"),
            };
            Ok(HookOutcome {
                decision,
                state: input.state,
            })
        })
    });
    let mut hook = RequestHook::for_service(traffic_service(Some(check), None, None)).await;
    let make_head = |coding: &str| {
        let mut head = preflight("/v1/chat/completions", LIMIT);
        head.request.as_mut().unwrap().headers.push(HttpHeader {
            name: "Content-Encoding".into(),
            value: coding.into(),
        });
        head
    };
    let mut rejected = hook
        .exchange(vec![Event::Preflight(make_head("identity, gzip"))])
        .await;
    assert!(matches!(
        next(&mut rejected).await.unwrap(),
        Some(Reply::Deny(_))
    ));

    let body = br#"{"model":"test","messages":[{"role":"user","content":"hello"}]}"#;
    for coding in ["identity", "gzip"] {
        let head = make_head(" Identity ");
        let headers = make_head(coding).request.unwrap().headers;
        let mut result = exchange_body_with_headers(&mut hook, head, headers, body.to_vec()).await;
        let reply = next(&mut result).await.unwrap().unwrap();
        if coding == "gzip" {
            assert!(matches!(reply, Reply::Deny(_)));
        } else {
            assert!(matches!(
                reply,
                Reply::WholeBodyResult(protocol::HttpWholeBodyResult {
                    body: Some(Body::Unchanged(_)),
                    ..
                })
            ));
        }
    }
}

#[tokio::test]
async fn request_hook_round_trips_five_codecs_with_one_named_check() {
    const SELECTED: &str = "openshell-regression-decoded";
    let _unselected = RegisteredCheck::new(
        "openshell-regression-unselected",
        Arc::new(|_, _, _| {
            Box::pin(async { Err(FlowError::InvalidArgument("wrong check selected".into())) })
        }),
    );
    let _selected = RegisteredCheck::new(
        SELECTED,
        Arc::new(|_, request, annotated| {
            Box::pin(async move {
                let mut annotated = annotated.expect("decoded check receives the annotation");
                let Some(Message::User { content, .. }) = annotated.messages.last_mut() else {
                    panic!("fixture has a user message");
                };
                let text = match content {
                    MessageContent::Text(text) => text,
                    MessageContent::Parts(parts) => match parts.as_mut_slice() {
                        [ContentPart::Text { text, .. }] => text,
                        _ => panic!("fixture has one text part"),
                    },
                };
                if text == "reference" {
                    "masked".clone_into(text);
                }
                Ok((request, annotated).into())
            })
        }),
    );
    let mut hook = RequestHook::start(SELECTED, false).await;
    let fixtures = [
        (
            "/v1/chat/completions",
            "/messages/0/content",
            json!({"model":"fixture","messages":[{"role":"user","content":"reference"}],"temperature":0.2}),
        ),
        (
            "/v1/responses",
            "/input/0/content/0/text",
            json!({"model":"fixture","input":[{"role":"user","content":[{"type":"input_text","text":"reference"}]}],"max_output_tokens":50}),
        ),
        (
            "/v1/messages",
            "/messages/0/content/0/text",
            json!({"model":"fixture","messages":[{"role":"user","content":[{"type":"text","text":"reference"}]}],"max_tokens":50}),
        ),
        (
            "/v1beta/models/fixture:generateContent",
            "/contents/0/parts/0/text",
            json!({"contents":[{"role":"user","parts":[{"text":"reference"}]}],"generationConfig":{"maxOutputTokens":50}}),
        ),
        (
            "/v1/models/fixture:streamGenerateContent",
            "/contents/0/parts/0/text",
            json!({"contents":[{"role":"user","parts":[{"text":"reference"}]}],"generationConfig":{"maxOutputTokens":50}}),
        ),
        (
            "/20231130/actions/chat",
            "/chatRequest/messages/0/content/0/text",
            json!({"servingMode":{"servingType":"ON_DEMAND","modelId":"fixture"},"chatRequest":{"apiFormat":"GENERIC","messages":[{"role":"USER","content":[{"type":"TEXT","text":"reference"}]}],"maxTokens":50}}),
        ),
    ];

    for (path, field, original) in fixtures {
        let mut result = exchange_body(
            &mut hook,
            path,
            LIMIT + 1,
            serde_json::to_vec(&original).unwrap(),
        )
        .await;
        let Some(Reply::WholeBodyResult(replacement)) = next(&mut result).await.unwrap() else {
            panic!("{path}: expected terminal body result");
        };
        let Some(Body::Replacement(bytes)) = replacement.body else {
            panic!("{path}: expected an edit");
        };
        let mut expected = original;
        *expected.pointer_mut(field).unwrap() = json!("masked");
        assert_eq!(
            serde_json::from_slice::<Json>(&bytes).unwrap(),
            expected,
            "{path}"
        );
        assert!(next(&mut result).await.unwrap().is_none());

        let mut result = exchange_body(
            &mut hook,
            path,
            LIMIT,
            serde_json::to_vec_pretty(&expected).unwrap(),
        )
        .await;
        let Some(Reply::WholeBodyResult(unchanged)) = next(&mut result).await.unwrap() else {
            panic!("{path}: expected terminal body result");
        };
        assert!(matches!(unchanged.body, Some(Body::Unchanged(_))), "{path}");
    }
}

#[tokio::test]
async fn request_hook_rejects_unsupported_preflights_and_bounds_raw_edits() {
    const CHECK: &str = "openshell-regression-raw";
    let _check = RegisteredCheck::new(
        CHECK,
        Arc::new(|_, mut request, annotated| {
            Box::pin(async move {
                assert!(annotated.is_none(), "raw check receives no annotation");
                match request.content["action"].as_str() {
                    Some("reject") => return Err(FlowError::GuardrailRejected("fixture".into())),
                    Some("oversize") => request.content["text"] = json!("x".repeat(128)),
                    _ => request.content["text"] = json!("masked"),
                }
                Ok(request.into())
            })
        }),
    );
    let route = "/v1/chat/completions";
    let mut hook = RequestHook::start(CHECK, true).await;
    for path in [
        "/v1/unsupported",
        "/v1beta/models/:generateContent",
        "/v1beta/models/a/b:generateContent",
        "/v1beta/models/a:countTokens",
    ] {
        let mut result = hook
            .exchange(vec![Event::Preflight(preflight(path, LIMIT))])
            .await;
        assert_eq!(
            next(&mut result).await.unwrap_err().code(),
            Code::FailedPrecondition,
            "{path}"
        );
    }
    let mut without_body_mode = preflight(route, LIMIT);
    without_body_mode.permitted_body_modes.clear();
    let mut wrong_method = preflight(route, LIMIT);
    wrong_method
        .request
        .as_mut()
        .unwrap()
        .target
        .as_mut()
        .unwrap()
        .method = "GET".into();
    for rejected in [without_body_mode, wrong_method] {
        let mut result = hook.exchange(vec![Event::Preflight(rejected)]).await;
        assert_eq!(
            next(&mut result).await.unwrap_err().code(),
            Code::FailedPrecondition
        );
    }

    for (input, cap, status) in [
        (
            br#"{"action":"reject"}"#.as_slice(),
            LIMIT,
            Code::FailedPrecondition,
        ),
        (
            br#"{"action":"oversize"}"#.as_slice(),
            64,
            Code::FailedPrecondition,
        ),
        (
            br#"{"action":"edit"}"#.as_slice(),
            8,
            Code::FailedPrecondition,
        ),
        (b"[]".as_slice(), LIMIT, Code::InvalidArgument),
    ] {
        let mut result = exchange_body(&mut hook, route, cap, input.to_vec()).await;
        assert_eq!(next(&mut result).await.unwrap_err().code(), status);
    }

    let mut result = exchange_body(
        &mut hook,
        route,
        LIMIT,
        br#"{"text":"reference","keep":42}"#.to_vec(),
    )
    .await;
    let Some(Reply::WholeBodyResult(replacement)) = next(&mut result).await.unwrap() else {
        panic!("expected terminal body result");
    };
    let Some(Body::Replacement(bytes)) = replacement.body else {
        panic!("expected raw edit after previous rejected streams");
    };
    assert_eq!(
        serde_json::from_slice::<Json>(&bytes).unwrap(),
        json!({"text":"masked","keep":42})
    );
}

#[tokio::test]
async fn request_hook_advertises_only_precredential_requests_and_rejects_attachment_settings() {
    let service = CodecService {
        request: Some(ServiceCheck::Legacy(model_request::LegacyCheck::new(
            "openshell-regression-describe",
            LegacyInput::Decoded,
        ))),
        response: None,
        websocket: None,
    };
    let manifest = service
        .describe(Request::new(MiddlewareDescribeRequest {
            gateway: Some(middleware_metadata()),
        }))
        .await
        .unwrap()
        .into_inner();
    let [binding] = manifest.bindings.as_slice() else {
        panic!("expected one request binding");
    };
    assert_eq!(
        binding.operation,
        SupervisorMiddlewareOperation::HttpRequest as i32
    );
    assert_eq!(
        binding.phase,
        SupervisorMiddlewarePhase::PreCredentials as i32
    );
    assert_eq!(binding.max_payload_bytes, LIMIT);

    for protocol_version in [None, Some(ProtocolVersion { major: 2, minor: 0 })] {
        let peer = PeerMetadata {
            protocol_version,
            ..middleware_metadata()
        };
        let error = service
            .describe(Request::new(MiddlewareDescribeRequest {
                gateway: Some(peer),
            }))
            .await
            .unwrap_err();
        assert_eq!(error.code(), Code::FailedPrecondition);
    }

    let incompatible = PeerMetadata {
        supported_capabilities: vec![CONTRACT.into()],
        ..middleware_metadata()
    };
    let result = service
        .describe(Request::new(MiddlewareDescribeRequest {
            gateway: Some(incompatible),
        }))
        .await;
    assert_eq!(result.unwrap_err().code(), Code::FailedPrecondition);

    let attachment = Struct {
        fields: [("check".into(), prost_types::Value::default())].into(),
    };
    for (config, valid) in [(None, true), (Some(attachment), false)] {
        let result = service
            .validate_config(Request::new(ValidateConfigRequest {
                config,
                middleware_name: "relay-test".into(),
            }))
            .await
            .unwrap()
            .into_inner();
        assert_eq!(result.valid, valid);
    }
}

#[test]
fn websocket_end_preserves_unknown_open_shell_metadata() {
    use super::wire::openshell::middleware::v1::{
        MiddlewareSessionEnd, MiddlewareSessionProtocolError,
    };
    use nemo_relay_types::api::openshell::{HookEvent, WebSocketProtocolError};
    use prost::Message as _;

    const FUTURE_REASON: i32 = 42;
    // An empty length-delimited variant using the next unused oneof field number.
    let future_detail = MiddlewareSessionProtocolError::decode(&[0x1a, 0x00][..]).unwrap();
    for (detail, expected) in [
        (None, None),
        (Some(future_detail), Some(WebSocketProtocolError::Unknown)),
    ] {
        let (reason, protocol_error) = session_end_details(MiddlewareSessionEnd {
            reason: FUTURE_REASON,
            protocol_error: detail,
        });
        assert_eq!(reason.code, FUTURE_REASON);
        assert_eq!(reason.name, None);
        assert_eq!(protocol_error, expected);
        let event = HookEvent::WebSocketEnd {
            reason,
            protocol_error,
        };
        assert_eq!(
            serde_json::to_value(event).unwrap(),
            json!({
                "phase": "web_socket_end",
                "reason": {"code": FUTURE_REASON, "name": null},
                "protocol_error": expected.map(|_| "unknown"),
            })
        );
    }
}

#[tokio::test]
async fn traffic_hooks_advertise_only_the_configured_operations() {
    use protocol::{
        SupervisorMiddlewareOperation as Operation, SupervisorMiddlewarePhase as Phase,
    };

    let check: HookCheck =
        Arc::new(|_| Box::pin(async { panic!("Describe must not invoke a check") }));
    for (raw_request, response, websocket, expected) in [
        (
            Some(check.clone()),
            Some(check.clone()),
            Some(check.clone()),
            vec![
                (Operation::HttpRequest, Phase::PreCredentials),
                (Operation::HttpResponse, Phase::PreReturn),
                (Operation::WebsocketMessage, Phase::PreCredentials),
            ],
        ),
        (
            None,
            None,
            Some(check),
            vec![(Operation::WebsocketMessage, Phase::PreCredentials)],
        ),
    ] {
        let service = CodecService {
            request: raw_request.map(ServiceCheck::from),
            response,
            websocket: websocket.map(ServiceCheck::from),
        };
        let manifest = service
            .describe(Request::new(MiddlewareDescribeRequest {
                gateway: Some(middleware_metadata()),
            }))
            .await
            .unwrap()
            .into_inner();
        let actual: Vec<_> = manifest
            .bindings
            .iter()
            .map(|entry| (entry.operation(), entry.phase()))
            .collect();
        assert_eq!(actual, expected);
    }
}

#[tokio::test]
async fn generic_request_hook_preserves_raw_bytes_for_unmodeled_routes() {
    use protocol::RequestContext;

    let bytes = b"raw-\x00-\xff";
    let check: HookCheck = Arc::new(move |input| {
        Box::pin(async move {
            assert_eq!(input.context.request_id, "raw-id");
            assert_eq!(input.context.path, "/internal/ingest");
            let decision = match input.event {
                HookEvent::HttpHead {
                    whole_body_limit: Some(_),
                    ..
                } => HookDecision::InspectBody,
                HookEvent::HttpBody { data, .. } => {
                    assert_eq!(data, bytes);
                    HookDecision::Allow
                }
                HookEvent::HttpBegin { .. } => HookDecision::Allow,
                event => panic!("unexpected raw request event: {event:?}"),
            };
            Ok(HookOutcome {
                decision,
                state: Vec::new(),
            })
        })
    });
    let mut hook = RequestHook::for_service(traffic_service(Some(check), None, None)).await;
    let mut head = preflight("/internal/ingest", LIMIT);
    head.context = Some(RequestContext {
        request_id: "raw-id".into(),
        ..Default::default()
    });
    let mut stream = hook
        .exchange(vec![
            Event::Preflight(head),
            Event::Begin(HttpBegin::default()),
            Event::WholeBody(HttpWholeBody {
                data: bytes.to_vec(),
                trailers: vec![],
            }),
        ])
        .await;
    assert_inspect(&mut stream, LIMIT).await;
    let Some(Reply::WholeBodyResult(result)) = next(&mut stream).await.unwrap() else {
        panic!("expected a whole-body result");
    };
    assert!(matches!(result.body, Some(Body::Unchanged(_))));
    assert!(next(&mut stream).await.unwrap().is_none());
}

#[tokio::test]
async fn named_request_check_retains_context_and_bytes_when_decoding_only_one_sandbox() {
    use nemo_relay_types::api::openshell::{ModelBody, ModelInspection};
    use protocol::{MiddlewareSessionEnd, MiddlewareSessionEndReason, RequestContext};

    const ORIGINAL: &[u8] = br#"{ "model":"fixture", "messages":[{"role":"user","content":"ID-42"}], "provider_extra":true }"#;
    let begin_headers = [
        ("content-type".into(), "application/json".into()),
        ("x-policy".into(), "first".into()),
        ("x-policy".into(), "second".into()),
    ];
    let (terminal, mut ends) = mpsc::unbounded_channel();
    let expected_headers = begin_headers.clone();
    let check: HookCheck = Arc::new(move |input| {
        let terminal = terminal.clone();
        let expected_headers = expected_headers.clone();
        Box::pin(async move {
            let sandbox = input.context.sandbox_id;
            let mut state = input.state;
            assert_eq!(input.context.sandbox, "support");
            assert_eq!(input.context.workspace, "operations");
            assert_eq!(input.context.middleware_name, "relay-traffic");
            assert_eq!(
                input.context.binding_phase.code,
                SupervisorMiddlewarePhase::PreCredentials as i32
            );
            match sandbox.as_str() {
                "a" => assert_eq!(input.context.config, Some(json!({}))),
                "b" => assert_eq!(input.context.config, None),
                _ => panic!("unexpected sandbox"),
            }
            let decision = match input.event {
                HookEvent::HttpHead {
                    declared_body_bytes,
                    model_inspection: Some(ModelInspection::Available { .. }),
                    ..
                } => {
                    assert!(state.is_empty());
                    if sandbox == "a" {
                        assert_eq!(declared_body_bytes, Some(ORIGINAL.len() as u64));
                        state.push(7);
                        HookDecision::InspectModelRequest
                    } else {
                        assert_eq!(declared_body_bytes, None);
                        HookDecision::Allow
                    }
                }
                HookEvent::HttpBegin { headers } => {
                    assert_eq!(sandbox, "a");
                    assert_eq!(headers, expected_headers);
                    assert_eq!(input.context.headers, expected_headers);
                    assert_eq!(state, [7]);
                    state.push(8);
                    HookDecision::Allow
                }
                HookEvent::HttpBody {
                    data,
                    trailers,
                    model: Some(ModelBody::Decoded { mut request, .. }),
                } => {
                    assert_eq!(sandbox, "a");
                    assert_eq!(data, ORIGINAL);
                    assert_eq!(trailers, [("x-trailer".into(), "present".into())]);
                    assert_eq!(input.context.headers, expected_headers);
                    assert_eq!(state, [7, 8]);
                    let [
                        Message::User {
                            content: MessageContent::Text(text),
                            ..
                        },
                    ] = request.messages.as_mut_slice()
                    else {
                        panic!("expected decoded user text");
                    };
                    assert_eq!(text, "ID-42");
                    *text = "[REDACTED]".into();
                    HookDecision::ReplaceDecodedRequest { request }
                }
                HookEvent::SessionEnd {
                    reason,
                    protocol_error,
                } => {
                    assert!(protocol_error.is_none());
                    terminal
                        .send((sandbox, state.clone(), reason.code))
                        .unwrap();
                    HookDecision::Allow
                }
                event => panic!("unexpected callback event {event:?}"),
            };
            Ok(HookOutcome { decision, state })
        })
    });

    let mut hook = RequestHook::for_service(traffic_service(Some(check), None, None)).await;
    let head_for = |sandbox: &str| {
        let mut head = preflight("/v1/chat/completions", LIMIT);
        head.middleware_name = "relay-traffic".into();
        head.context = Some(RequestContext {
            request_id: format!("request-{sandbox}"),
            sandbox_id: sandbox.into(),
            sandbox: "support".into(),
            workspace: "operations".into(),
            ..Default::default()
        });
        head
    };
    let end = |reason: MiddlewareSessionEndReason| {
        Event::SessionEnd(MiddlewareSessionEnd {
            reason: reason as i32,
            protocol_error: None,
        })
    };
    let mut head = head_for("a");
    head.declared_body_bytes = Some(ORIGINAL.len() as u64);
    head.config = Some(Struct::default());
    let mut result = hook
        .exchange(vec![
            Event::Preflight(head),
            Event::Begin(HttpBegin {
                headers: begin_headers
                    .into_iter()
                    .map(|(name, value)| HttpHeader { name, value })
                    .collect(),
            }),
            Event::WholeBody(HttpWholeBody {
                data: ORIGINAL.to_vec(),
                trailers: vec![HttpHeader {
                    name: "x-trailer".into(),
                    value: "present".into(),
                }],
            }),
            end(MiddlewareSessionEndReason::Normal),
        ])
        .await;
    assert_inspect(&mut result, LIMIT).await;
    let Some(Reply::WholeBodyResult(result_body)) = next(&mut result).await.unwrap() else {
        panic!("expected a body result");
    };
    let Some(Body::Replacement(bytes)) = result_body.body else {
        panic!("expected a provider body replacement");
    };
    assert_eq!(
        serde_json::from_slice::<Json>(&bytes).unwrap(),
        json!({"model":"fixture","messages":[{"role":"user","content":"[REDACTED]"}],"provider_extra":true})
    );
    assert!(next(&mut result).await.unwrap().is_none());

    let mut result = hook
        .exchange(vec![
            Event::Preflight(head_for("b")),
            end(MiddlewareSessionEndReason::StageSkipped),
        ])
        .await;
    assert!(matches!(
        next(&mut result).await.unwrap(),
        Some(Reply::PreflightResult(result))
            if matches!(result.decision, Some(http_preflight_result::Decision::ContinueWithoutBody(_)))
    ));
    assert!(next(&mut result).await.unwrap().is_none());
    assert_eq!(
        ends.try_recv().unwrap(),
        (
            "a".into(),
            vec![7, 8],
            MiddlewareSessionEndReason::Normal as i32
        )
    );
    assert_eq!(
        ends.try_recv().unwrap(),
        (
            "b".into(),
            vec![],
            MiddlewareSessionEndReason::StageSkipped as i32
        )
    );
}

#[tokio::test]
async fn named_request_check_reports_unavailable_body_and_can_fall_back_after_decode_failure() {
    use nemo_relay_types::api::openshell::{ModelBody, ModelInspection, ModelInspectionFailure};
    use protocol::{HttpBodyModeUnavailable, HttpBodyUnavailableReason};

    let check: HookCheck = Arc::new(|input| {
        Box::pin(async move {
            let decision = match input.event {
                HookEvent::HttpHead {
                    whole_body_limit: None,
                    unavailable_body_mode_details,
                    model_inspection:
                        Some(ModelInspection::Unavailable {
                            reason: ModelInspectionFailure::BodyUnavailable,
                        }),
                    ..
                } => {
                    let [mode] = unavailable_body_mode_details.as_slice() else {
                        panic!("expected one unavailable body mode");
                    };
                    assert_eq!(mode.mode.code, HttpBodyMode::WholeBody as i32);
                    assert_eq!(mode.reason.code, 91);
                    assert_eq!(mode.reason.name, None);
                    HookDecision::Deny
                }
                HookEvent::HttpHead {
                    model_inspection: Some(ModelInspection::Available { .. }),
                    ..
                } => HookDecision::InspectModelRequest,
                HookEvent::HttpBegin { .. } => HookDecision::Allow,
                HookEvent::HttpBody {
                    data,
                    model:
                        Some(ModelBody::Unavailable {
                            reason: ModelInspectionFailure::InvalidJson,
                        }),
                    ..
                } => {
                    assert_eq!(data, b"invalid-\xff");
                    HookDecision::ReplaceBytes {
                        data: b"raw-fallback".to_vec(),
                    }
                }
                event => panic!("unexpected callback event {event:?}"),
            };
            Ok(HookOutcome {
                decision,
                state: input.state,
            })
        })
    });
    let mut hook = RequestHook::for_service(traffic_service(Some(check), None, None)).await;
    let mut no_body = preflight("/v1/chat/completions", LIMIT);
    no_body.permitted_body_modes.clear();
    no_body.unavailable_body_modes = vec![HttpBodyModeUnavailable {
        mode: HttpBodyMode::WholeBody as i32,
        reason: 91,
    }];
    assert!(HttpBodyUnavailableReason::try_from(91).is_err());
    let mut denied = hook.exchange(vec![Event::Preflight(no_body)]).await;
    assert!(matches!(
        next(&mut denied).await.unwrap(),
        Some(Reply::Deny(_))
    ));
    assert!(next(&mut denied).await.unwrap().is_none());

    let mut result = exchange_body(
        &mut hook,
        "/v1/chat/completions",
        LIMIT,
        b"invalid-\xff".to_vec(),
    )
    .await;
    let Some(Reply::WholeBodyResult(body)) = next(&mut result).await.unwrap() else {
        panic!("expected a fallback body result");
    };
    assert!(matches!(body.body, Some(Body::Replacement(bytes)) if bytes == b"raw-fallback"));
    assert!(next(&mut result).await.unwrap().is_none());
}

#[tokio::test]
async fn response_duplex_hook_orders_output_and_stops_on_late_block() {
    use protocol::{
        HttpInputChunk, HttpInputEnd, HttpResponseHookPreflight, HttpResponsePreflightHead,
        RequestContext, header_mutation, http_response_hook_event::Event as In,
        http_response_hook_result::Result as Out,
    };
    let check: HookCheck = Arc::new(|input| {
        Box::pin(async move {
            assert_eq!(input.context.status, Some(200));
            assert_eq!(input.context.request_id, "response-id");
            assert_eq!(
                input.context.request_headers,
                [("accept".into(), "text/event-stream".into())]
            );
            let decision = match input.event {
                HookEvent::HttpHead {
                    duplex_chunk_limit: Some(64),
                    ..
                } => HookDecision::InspectStream { mutable: true },
                HookEvent::HttpChunk { data } if data == b"prefix" => HookDecision::Allow,
                HookEvent::HttpChunk { data } if data == b"secret" => {
                    match input.context.path.as_str() {
                        "/block" => HookDecision::Deny,
                        "/rewrite" => HookDecision::ReplaceBytes {
                            data: b"public".to_vec(),
                        },
                        "/drop" => HookDecision::ReplaceBytes { data: Vec::new() },
                        "/identical" => HookDecision::ReplaceBytes { data },
                        _ => HookDecision::Allow,
                    }
                }
                HookEvent::HttpEnd { .. } if input.context.path == "/append" => {
                    HookDecision::ReplaceBytes {
                        data: b"suffix".to_vec(),
                    }
                }
                HookEvent::HttpBegin { .. } | HookEvent::HttpEnd { .. } => HookDecision::Allow,
                event => panic!("unexpected response hook event: {event:?}"),
            };
            Ok(HookOutcome {
                decision,
                state: Vec::new(),
            })
        })
    });
    let mut hook = RequestHook::for_service(traffic_service(None, Some(check), None)).await;
    for (path, expected, changed) in [
        ("/rewrite", b"public".as_slice(), true),
        ("/block", b"".as_slice(), false),
        ("/allow", b"secret".as_slice(), false),
        ("/identical", b"secret".as_slice(), false),
        ("/drop", b"".as_slice(), true),
        ("/append", b"secretsuffix".as_slice(), true),
    ] {
        let head = HttpResponseHookPreflight {
            phase: SupervisorMiddlewarePhase::PreReturn as i32,
            response: Some(HttpResponsePreflightHead {
                target: Some(HttpRequestTarget {
                    method: "GET".into(),
                    path: path.into(),
                    ..Default::default()
                }),
                status_code: 200,
                headers: vec![HttpHeader {
                    name: "etag".into(),
                    value: "old".into(),
                }],
                request_headers: vec![HttpHeader {
                    name: "accept".into(),
                    value: "text/event-stream".into(),
                }],
            }),
            context: Some(RequestContext {
                request_id: "response-id".into(),
                ..Default::default()
            }),
            limits: Some(HttpBodyLimits {
                max_chunk_bytes: 64,
                ..Default::default()
            }),
            permitted_body_modes: vec![HttpBodyMode::Duplex as i32],
            ..Default::default()
        };
        let begin = HttpBegin {
            headers: head.response.as_ref().unwrap().headers.clone(),
        };
        let stream: Streaming<HttpResponseHookResult> = hook
            .exchange_hook(
                "/openshell.middleware.v1.HttpHooks/EvaluateHttpResponseHook",
                [
                    In::Preflight(head),
                    In::Begin(begin),
                    In::InputChunk(HttpInputChunk {
                        data: b"prefix".to_vec(),
                    }),
                    In::InputChunk(HttpInputChunk {
                        data: b"secret".to_vec(),
                    }),
                    In::InputEnd(HttpInputEnd {
                        trailers: vec![
                            HttpHeader {
                                name: "content-digest".into(),
                                value: "sha-256=:Zml4dHVyZQ==:".into(),
                            },
                            HttpHeader {
                                name: "server-timing".into(),
                                value: "fixture;dur=1".into(),
                            },
                        ],
                    }),
                ]
                .map(|event| HttpResponseHookEvent { event: Some(event) }),
            )
            .await;
        let results: Vec<_> = drain_hook(stream)
            .await
            .into_iter()
            .map(|reply| reply.result.unwrap())
            .collect();
        let [
            Out::PreflightResult(selected),
            Out::OutputStart(start),
            Out::OutputChunk(prefix),
            tail @ ..,
        ] = results.as_slice()
        else {
            panic!("unexpected response order: {results:?}");
        };
        assert!(matches!(
            &selected.decision,
            Some(http_preflight_result::Decision::Inspect(HttpInspect {
                mode: Some(http_inspect::Mode::Duplex(_))
            }))
        ));
        let [mutation] = start.header_mutations.as_slice() else {
            panic!("expected stale ETag removal");
        };
        assert!(
            matches!(&mutation.operation, Some(header_mutation::Operation::Remove(remove)) if remove.name == "etag")
        );
        assert_eq!(prefix.data, b"prefix");
        if path == "/block" {
            assert!(matches!(tail, [Out::BlockDelivery(_)]));
            continue;
        }
        let [chunks @ .., Out::Finish(finish)] = tail else {
            panic!("expected response chunks and finish: {tail:?}");
        };
        let remaining: Vec<u8> = chunks
            .iter()
            .flat_map(|event| match event {
                Out::OutputChunk(chunk) => chunk.data.iter().copied(),
                _ => panic!("unexpected response event: {event:?}"),
            })
            .collect();
        assert_eq!(remaining, expected, "{path}");
        if changed {
            let [mutation] = finish.trailer_mutations.as_slice() else {
                panic!("expected stale digest removal for {path}");
            };
            assert!(
                matches!(&mutation.operation, Some(header_mutation::Operation::Remove(remove)) if remove.name == "content-digest")
            );
        } else {
            assert!(finish.trailer_mutations.is_empty(), "{path}");
        }
    }
}

#[tokio::test]
async fn websocket_hook_keeps_order_and_resets_state_for_each_inspected_session() {
    use protocol::{
        Decision, MiddlewareSessionEnd, MiddlewareSessionEndReason, RequestContext,
        WebSocketMessage, WebSocketPreflight, WebSocketPreflightAction, WebSocketSessionStart,
        web_socket_message, web_socket_message_result, web_socket_session_event::Event as In,
        web_socket_session_event_result::Result as Out,
    };
    let (observed_end, mut ends) = mpsc::unbounded_channel();
    let check: HookCheck = Arc::new(move |input| {
        let observed_end = observed_end.clone();
        Box::pin(async move {
            let mut state = input.state;
            let decision = match input.event {
                HookEvent::WebSocketUpgrade { .. } => {
                    assert!(state.is_empty());
                    if input.context.path == "/skip" {
                        HookDecision::Allow
                    } else {
                        HookDecision::InspectMessages
                    }
                }
                HookEvent::WebSocketStart { subprotocol } => {
                    assert_eq!(subprotocol.as_deref(), Some("fixture"));
                    state.push(1);
                    HookDecision::Allow
                }
                HookEvent::WebSocketText {
                    sequence: 1,
                    text,
                    model,
                } => {
                    assert_eq!(state, [1]);
                    assert_eq!(text, "replace");
                    assert!(model.is_none(), "raw inspection must not decode messages");
                    state.push(2);
                    HookDecision::ReplaceText {
                        text: String::new(),
                    }
                }
                HookEvent::WebSocketText { sequence: 3, .. } => {
                    assert_eq!(state, [1, 2]);
                    HookDecision::Deny
                }
                HookEvent::WebSocketEnd {
                    reason,
                    protocol_error,
                } => {
                    assert_eq!(
                        reason.code,
                        MiddlewareSessionEndReason::MiddlewareDenial as i32
                    );
                    assert!(protocol_error.is_none());
                    observed_end
                        .send(input.context.session_id.unwrap())
                        .unwrap();
                    HookDecision::Allow
                }
                event => panic!("unexpected WebSocket event: {event:?}"),
            };
            Ok(HookOutcome { decision, state })
        })
    });
    let mut hook = RequestHook::for_service(traffic_service(None, None, Some(check))).await;
    for (path, session_id) in [("/skip", "skip"), ("/watch", "first"), ("/watch", "second")] {
        let mut events = vec![In::Preflight(WebSocketPreflight {
            session_id: session_id.into(),
            context: Some(RequestContext::default()),
            target: Some(HttpRequestTarget {
                path: path.into(),
                ..Default::default()
            }),
            ..Default::default()
        })];
        if path != "/skip" {
            events.extend([
                In::SessionStart(WebSocketSessionStart {
                    selected_subprotocol: "fixture".into(),
                }),
                In::Message(WebSocketMessage {
                    sequence: 1,
                    payload: Some(web_socket_message::Payload::Text("replace".into())),
                }),
                In::Message(WebSocketMessage {
                    sequence: 3,
                    payload: Some(web_socket_message::Payload::Text("deny".into())),
                }),
                In::SessionEnd(MiddlewareSessionEnd {
                    reason: MiddlewareSessionEndReason::MiddlewareDenial as i32,
                    protocol_error: None,
                }),
            ]);
        }
        let stream: Streaming<WebSocketSessionEventResult> = hook
            .exchange_hook(
                "/openshell.middleware.v1.SupervisorMiddleware/EvaluateWebSocketSession",
                events
                    .into_iter()
                    .map(|event| WebSocketSessionEvent { event: Some(event) }),
            )
            .await;
        let results: Vec<_> = drain_hook(stream)
            .await
            .into_iter()
            .map(|reply| reply.result.unwrap())
            .collect();
        if path == "/skip" {
            assert!(
                matches!(results.as_slice(), [Out::PreflightDecision(decision)] if decision.action() == WebSocketPreflightAction::Skip)
            );
            assert!(ends.try_recv().is_err());
        } else {
            let [
                Out::PreflightDecision(preflight),
                Out::MessageResult(first),
                Out::MessageResult(last),
            ] = results.as_slice()
            else {
                panic!("unexpected WebSocket response order: {results:?}");
            };
            assert_eq!(preflight.action(), WebSocketPreflightAction::Inspect);
            assert_eq!((first.sequence, first.decision()), (1, Decision::Allow));
            assert_eq!(
                first.replacement,
                Some(web_socket_message_result::Replacement::Text(String::new()))
            );
            assert_eq!((last.sequence, last.decision()), (3, Decision::Deny));
            assert_eq!(ends.try_recv().unwrap(), session_id);
        }
    }
}

#[tokio::test]
async fn websocket_model_matches_http_decoding_and_preserves_the_event_envelope() {
    use nemo_relay_types::api::openshell::{ModelBody, ModelInspection};
    use protocol::web_socket_session_event_result::Result as SessionReply;

    let (observations, mut observed) = mpsc::unbounded_channel();
    let check: HookCheck = Arc::new(move |input| {
        let observations = observations.clone();
        Box::pin(async move {
            let decision = match input.event {
                HookEvent::HttpHead {
                    model_inspection: Some(ModelInspection::Available { .. }),
                    ..
                }
                | HookEvent::WebSocketUpgrade {
                    model_inspection: Some(ModelInspection::Available { .. }),
                    ..
                } => HookDecision::InspectModelRequest,
                HookEvent::HttpBegin { .. } | HookEvent::WebSocketStart { .. } => {
                    HookDecision::Allow
                }
                HookEvent::HttpBody {
                    model: Some(ModelBody::Decoded { mut request, .. }),
                    ..
                }
                | HookEvent::WebSocketText {
                    model: Some(ModelBody::Decoded { mut request, .. }),
                    ..
                } => {
                    assert_eq!(input.context.sandbox_id, "model-sandbox");
                    assert_eq!(input.context.request_id, "model-request");
                    observations.send((*request).clone()).unwrap();
                    request.model = Some("approved-model".into());
                    HookDecision::ReplaceDecodedRequest { request }
                }
                event => panic!("unexpected model event: {event:?}"),
            };
            Ok(HookOutcome {
                decision,
                state: input.state,
            })
        })
    });
    let mut hook =
        RequestHook::for_service(traffic_service(Some(check.clone()), None, Some(check))).await;
    let original = json!({
        "model": "original-model",
        "input": "customer-reference",
        "instructions": "Keep customer references private.",
        "max_output_tokens": 50,
        "provider_extension": {"keep": true}
    });
    let mut head = preflight("/v1/responses", LIMIT);
    head.context = Some(protocol::RequestContext {
        request_id: "model-request".into(),
        sandbox_id: "model-sandbox".into(),
        ..Default::default()
    });
    let headers = head.request.as_ref().unwrap().headers.clone();
    let mut stream = exchange_body_with_headers(
        &mut hook,
        head,
        headers,
        serde_json::to_vec(&original).unwrap(),
    )
    .await;
    let Some(Reply::WholeBodyResult(result)) = next(&mut stream).await.unwrap() else {
        panic!("expected the edited HTTP request");
    };
    let Some(Body::Replacement(replacement)) = result.body else {
        panic!("expected a provider request replacement");
    };
    let mut expected = original.clone();
    expected["model"] = json!("approved-model");
    assert_eq!(
        serde_json::from_slice::<Json>(&replacement).unwrap(),
        expected
    );
    assert!(next(&mut stream).await.unwrap().is_none());

    let mut message = original;
    message["type"] = json!("response.create");
    message["stream_id"] = json!("customer-lane");
    message["event_id"] = json!("customer-event");
    message["generate"] = json!(false);
    let (decision, stream) =
        exchange_websocket_messages(&mut hook, "/v1/responses", vec![message.to_string()]).await;
    assert_eq!(
        decision.action(),
        protocol::WebSocketPreflightAction::Inspect
    );
    let results = drain_hook(stream).await;
    let [
        WebSocketSessionEventResult {
            result: Some(SessionReply::MessageResult(result)),
        },
    ] = results.as_slice()
    else {
        panic!("expected one edited WebSocket message");
    };
    assert_eq!(result.sequence, 1);
    assert_eq!(result.decision(), Decision::Allow);
    let Some(protocol::web_socket_message_result::Replacement::Text(replacement)) =
        &result.replacement
    else {
        panic!("expected an edited WebSocket model message");
    };
    message["model"] = json!("approved-model");
    assert_eq!(serde_json::from_str::<Json>(replacement).unwrap(), message);
    let http_request = observed.try_recv().unwrap();
    let websocket_request = observed.try_recv().unwrap();
    assert_eq!(http_request, websocket_request);
    assert!(observed.try_recv().is_err());
}

#[tokio::test]
async fn websocket_model_preserves_original_text_when_allowed_or_unchanged() {
    use nemo_relay_types::api::openshell::ModelBody;
    use protocol::web_socket_session_event_result::Result as SessionReply;

    const ORIGINAL: &str = "{ \"type\":\"response.create\", \"model\":\"fixture\", \"input\":\"hello\", \"stream_id\":\"lane\" }\n";
    for return_unchanged_model in [false, true] {
        let check: HookCheck = Arc::new(move |input| {
            Box::pin(async move {
                let decision = match input.event {
                    HookEvent::WebSocketUpgrade { .. } => HookDecision::InspectModelRequest,
                    HookEvent::WebSocketStart { .. } => HookDecision::Allow,
                    HookEvent::WebSocketText {
                        text,
                        model: Some(ModelBody::Decoded { request, .. }),
                        ..
                    } => {
                        assert_eq!(text, ORIGINAL);
                        assert_eq!(request.model.as_deref(), Some("fixture"));
                        if return_unchanged_model {
                            HookDecision::ReplaceDecodedRequest { request }
                        } else {
                            HookDecision::Allow
                        }
                    }
                    event => panic!("unexpected model event: {event:?}"),
                };
                Ok(HookOutcome {
                    decision,
                    state: input.state,
                })
            })
        });
        let mut hook = RequestHook::for_service(traffic_service(None, None, Some(check))).await;
        let (_, stream) =
            exchange_websocket_messages(&mut hook, "/v1/responses", vec![ORIGINAL.into()]).await;
        let results = drain_hook(stream).await;
        let [
            WebSocketSessionEventResult {
                result: Some(SessionReply::MessageResult(result)),
            },
        ] = results.as_slice()
        else {
            panic!("expected an unchanged message result");
        };
        assert_eq!(result.decision(), Decision::Allow);
        assert!(result.replacement.is_none());
    }
}

#[tokio::test]
async fn websocket_model_rejects_edits_to_envelope_and_http_only_fields() {
    use nemo_relay_types::api::openshell::ModelBody;
    use nemo_relay_types::codec::request::ApiSpecificRequest;

    for protected_field in [
        "type",
        "stream_id",
        "event_id",
        "generate",
        "stream",
        "background",
    ] {
        let check: HookCheck = Arc::new(move |input| {
            Box::pin(async move {
                let decision = match input.event {
                    HookEvent::WebSocketUpgrade { .. } => HookDecision::InspectModelRequest,
                    HookEvent::WebSocketStart { .. } => HookDecision::Allow,
                    HookEvent::WebSocketText {
                        model: Some(ModelBody::Decoded { mut request, .. }),
                        ..
                    } => {
                        match protected_field {
                            "stream" => request.stream = Some(true),
                            "background" => {
                                let Some(ApiSpecificRequest::OpenAIResponses {
                                    background, ..
                                }) = request.api_specific.as_mut()
                                else {
                                    panic!("expected Responses settings");
                                };
                                *background = Some(true);
                            }
                            "generate" => {
                                request.extra.insert(protected_field.into(), json!(true));
                            }
                            _ => {
                                request
                                    .extra
                                    .insert(protected_field.into(), json!("changed"));
                            }
                        }
                        HookDecision::ReplaceDecodedRequest { request }
                    }
                    event => panic!("unexpected model event: {event:?}"),
                };
                Ok(HookOutcome {
                    decision,
                    state: input.state,
                })
            })
        });
        let mut hook = RequestHook::for_service(traffic_service(None, None, Some(check))).await;
        let original = json!({
            "type": "response.create", "model": "fixture", "input": "hello",
            "stream_id": "lane", "event_id": "event", "generate": false
        });
        let (_, mut stream) =
            exchange_websocket_messages(&mut hook, "/v1/responses", vec![original.to_string()])
                .await;
        let error = tokio::time::timeout(Duration::from_secs(5), stream.message())
            .await
            .expect("an invalid edit should finish")
            .expect_err("the protected field must not be rewritten");
        assert_eq!(error.code(), Code::FailedPrecondition, "{protected_field}");
        assert!(
            error
                .message()
                .contains("preserve WebSocket event identity")
        );
    }
}

#[tokio::test]
async fn websocket_model_reports_invalid_input_without_losing_original_text() {
    use nemo_relay_types::api::openshell::{ModelBody, ModelInspectionFailure};
    use protocol::web_socket_session_event_result::Result as SessionReply;

    for (original, expected_reason) in [
        ("{".to_owned(), ModelInspectionFailure::InvalidJson),
        ("[]".to_owned(), ModelInspectionFailure::InvalidJson),
        (
            json!({"type":"response.create","input":17}).to_string(),
            ModelInspectionFailure::DecodeFailed,
        ),
        (
            json!({"type":"response.create","input":"hello","stream":false}).to_string(),
            ModelInspectionFailure::UnsupportedRepresentation,
        ),
        (
            json!({"type":"response.create","input":"hello","background":false}).to_string(),
            ModelInspectionFailure::UnsupportedRepresentation,
        ),
    ] {
        let expected_text = original.clone();
        let check: HookCheck = Arc::new(move |input| {
            let expected_text = expected_text.clone();
            Box::pin(async move {
                let decision = match input.event {
                    HookEvent::WebSocketUpgrade { .. } => HookDecision::InspectModelRequest,
                    HookEvent::WebSocketStart { .. } => HookDecision::Allow,
                    HookEvent::WebSocketText {
                        text,
                        model: Some(ModelBody::Unavailable { reason }),
                        ..
                    } => {
                        assert_eq!(text, expected_text);
                        assert_eq!(
                            serde_json::to_value(reason).unwrap(),
                            serde_json::to_value(expected_reason).unwrap()
                        );
                        HookDecision::Deny
                    }
                    event => panic!("unexpected model event: {event:?}"),
                };
                Ok(HookOutcome {
                    decision,
                    state: input.state,
                })
            })
        });
        let mut hook = RequestHook::for_service(traffic_service(None, None, Some(check))).await;
        let (_, stream) =
            exchange_websocket_messages(&mut hook, "/v1/responses", vec![original]).await;
        let results = drain_hook(stream).await;
        let [
            WebSocketSessionEventResult {
                result: Some(SessionReply::MessageResult(result)),
            },
        ] = results.as_slice()
        else {
            panic!("expected a denied message result");
        };
        assert_eq!(result.decision(), Decision::Deny);
        assert!(result.replacement.is_none());
    }
}

#[tokio::test]
async fn websocket_model_leaves_non_model_events_available_as_raw_text() {
    const ORIGINAL: &str = r#"{"type":"response.cancel","stream_id":"lane"}"#;
    let check: HookCheck = Arc::new(|input| {
        Box::pin(async move {
            let decision = match input.event {
                HookEvent::WebSocketUpgrade { .. } => HookDecision::InspectModelRequest,
                HookEvent::WebSocketStart { .. } => HookDecision::Allow,
                HookEvent::WebSocketText { text, model, .. } => {
                    assert_eq!(text, ORIGINAL);
                    assert!(model.is_none());
                    HookDecision::Allow
                }
                event => panic!("unexpected model event: {event:?}"),
            };
            Ok(HookOutcome {
                decision,
                state: input.state,
            })
        })
    });
    let mut hook = RequestHook::for_service(traffic_service(None, None, Some(check))).await;
    let (_, stream) =
        exchange_websocket_messages(&mut hook, "/v1/responses", vec![ORIGINAL.into()]).await;
    let results = drain_hook(stream).await;
    assert!(matches!(
        results.as_slice(),
        [WebSocketSessionEventResult {
            result: Some(protocol::web_socket_session_event_result::Result::MessageResult(result))
        }] if result.decision() == Decision::Allow && result.replacement.is_none()
    ));
}

#[tokio::test]
async fn websocket_model_denies_an_unsupported_decoded_route_at_preflight() {
    use nemo_relay_types::api::openshell::{ModelInspection, ModelInspectionFailure};

    let check: HookCheck = Arc::new(|input| {
        Box::pin(async move {
            assert!(matches!(
                input.event,
                HookEvent::WebSocketUpgrade {
                    model_inspection: Some(ModelInspection::Unavailable {
                        reason: ModelInspectionFailure::UnsupportedRoute
                    }),
                    ..
                }
            ));
            Ok(HookOutcome {
                decision: HookDecision::InspectModelRequest,
                state: input.state,
            })
        })
    });
    let mut hook = RequestHook::for_service(traffic_service(None, None, Some(check))).await;
    let (decision, stream) =
        exchange_websocket_messages(&mut hook, "/unsupported-model-route", vec![]).await;
    assert_eq!(decision.action(), protocol::WebSocketPreflightAction::Deny);
    assert!(drain_hook(stream).await.is_empty());
}

#[tokio::test]
async fn websocket_model_reuses_named_interceptors_for_decoded_and_provider_json_input() {
    use protocol::web_socket_session_event_result::Result as SessionReply;

    for (name, input_mode, provider_json) in [
        ("websocket-model-decoded", "decoded", false),
        ("websocket-model-provider", "provider_json", true),
    ] {
        let (invocations, mut observed) = mpsc::unbounded_channel();
        let _check = RegisteredCheck::new(
            name,
            Arc::new(move |_, mut request, annotation| {
                let invocations = invocations.clone();
                Box::pin(async move {
                    invocations.send(request.content.clone()).unwrap();
                    for field in ["type", "stream_id", "event_id", "generate"] {
                        assert!(request.content.get(field).is_none());
                    }
                    if provider_json {
                        assert!(annotation.is_none());
                        request.content["model"] = json!("approved-model");
                        Ok(request.into())
                    } else {
                        let mut annotation = annotation.expect("expected decoded model input");
                        annotation.model = Some("approved-model".into());
                        Ok((request, annotation).into())
                    }
                })
            }),
        );
        let config: Config = serde_json::from_value(json!({
            "websocket": {"legacy_intercept": name, "input": input_mode}
        }))
        .unwrap();
        let Some(RequestCheck::Legacy(selection)) = config.websocket else {
            panic!("expected the existing named-interceptor selection format");
        };
        let mut hook = RequestHook::for_service(CodecService {
            request: None,
            response: None,
            websocket: Some(ServiceCheck::Legacy(model_request::LegacyCheck::new(
                &selection.legacy_intercept,
                selection.input,
            ))),
        })
        .await;
        let provider_request = json!({
            "model":"original-model", "input":"hello", "provider_extension":{"keep":true}
        });
        let mut model_message = provider_request.clone();
        model_message["type"] = json!("response.create");
        model_message["stream_id"] = json!("lane");
        model_message["event_id"] = json!("event");
        model_message["generate"] = json!(false);
        let (decision, stream) = exchange_websocket_messages(
            &mut hook,
            "/v1/responses",
            vec![
                json!({"type":"response.cancel"}).to_string(),
                model_message.to_string(),
            ],
        )
        .await;
        assert_eq!(
            decision.action(),
            protocol::WebSocketPreflightAction::Inspect
        );
        let results = drain_hook(stream).await;
        let [
            WebSocketSessionEventResult {
                result: Some(SessionReply::MessageResult(control)),
            },
            WebSocketSessionEventResult {
                result: Some(SessionReply::MessageResult(model)),
            },
        ] = results.as_slice()
        else {
            panic!("expected control and model message results");
        };
        assert_eq!(control.sequence, 1);
        assert_eq!(control.decision(), Decision::Allow);
        assert!(control.replacement.is_none());
        assert_eq!(model.sequence, 2);
        assert_eq!(model.decision(), Decision::Allow);
        let Some(protocol::web_socket_message_result::Replacement::Text(replacement)) =
            &model.replacement
        else {
            panic!("expected the model interceptor's edit");
        };
        model_message["model"] = json!("approved-model");
        assert_eq!(
            serde_json::from_str::<Json>(replacement).unwrap(),
            model_message
        );
        assert_eq!(observed.try_recv().unwrap(), provider_request);
        assert!(observed.try_recv().is_err());
    }
}

#[tokio::test]
async fn embedded_listener_restarts_with_the_registered_check() {
    use nemo_relay_runtime::api::openshell::{deregister_check, register_check};

    const NAME: &str = "openshell-embedded-listener-test";
    let config = Config {
        http_request: Some(RequestCheck::Named(NAME.into())),
        ..Default::default()
    };
    let bind = "127.0.0.1:0".parse().unwrap();
    assert!(matches!(
        start(bind, config.clone()).await,
        Err(FlowError::InvalidArgument(message)) if message.contains(NAME)
    ));
    let check: HookCheck = Arc::new(|input| {
        Box::pin(async move {
            assert_eq!(input.context.path, "/embedded-check");
            assert!(matches!(input.event, HookEvent::HttpHead { .. }));
            Ok(HookOutcome {
                decision: HookDecision::Deny,
                state: input.state,
            })
        })
    });
    register_check(NAME, check.clone()).unwrap();
    let _registration = ApplicationCheckRegistration(NAME);
    assert!(matches!(
        register_check(NAME, check),
        Err(FlowError::AlreadyExists(_))
    ));

    let first = start(bind, config.clone()).await.unwrap();
    let address = first.address();
    assert_ne!(address.port(), 0);
    assert!(start(address, config.clone()).await.is_err());
    assert_embedded_request_denied(address).await;
    first.shutdown().await.unwrap();
    for _ in 0..2 {
        let listener = start(address, config.clone()).await.unwrap();
        assert_embedded_request_denied(address).await;
        listener.shutdown().await.unwrap();
    }

    let restarted = start(address, config.clone()).await.unwrap();
    assert!(deregister_check(NAME).unwrap());
    assert_embedded_request_denied(restarted.address()).await;
    restarted.shutdown().await.unwrap();
    assert!(matches!(
        start(address, config).await,
        Err(FlowError::InvalidArgument(message)) if message.contains(NAME)
    ));
}

struct ApplicationCheckRegistration(&'static str);

impl Drop for ApplicationCheckRegistration {
    fn drop(&mut self) {
        let _ = nemo_relay_runtime::api::openshell::deregister_check(self.0);
    }
}

async fn open_embedded_request(address: SocketAddr) -> Streaming<HttpRequestHookResult> {
    let endpoint = Endpoint::from_shared(format!("http://{address}"))
        .unwrap()
        .connect_timeout(Duration::from_secs(5));
    let mut client = Grpc::new(endpoint.connect().await.unwrap());
    client.ready().await.unwrap();
    let event = HttpRequestHookEvent {
        event: Some(Event::Preflight(preflight("/embedded-check", LIMIT))),
    };
    client
        .streaming(
            Request::new(tokio_stream::iter([event])),
            "/openshell.middleware.v1.HttpHooks/EvaluateHttpRequestHook"
                .parse()
                .unwrap(),
            tonic_prost::ProstCodec::<HttpRequestHookEvent, HttpRequestHookResult>::default(),
        )
        .await
        .unwrap()
        .into_inner()
}

async fn assert_embedded_request_denied(address: SocketAddr) {
    let mut stream = open_embedded_request(address).await;
    assert!(matches!(
        next(&mut stream).await.unwrap(),
        Some(Reply::Deny(_))
    ));
}

#[tokio::test]
async fn shutdown_timeout_cancels_active_hook_and_releases_listener() {
    use nemo_relay_runtime::api::openshell::register_check;
    use tokio::sync::Notify;

    struct NotifyOnDrop(Arc<Notify>);

    impl Drop for NotifyOnDrop {
        fn drop(&mut self) {
            self.0.notify_one();
        }
    }

    const NAME: &str = "openshell-shutdown-timeout-test";
    let entered = Arc::new(Notify::new());
    let cancelled = Arc::new(Notify::new());
    let check: HookCheck = {
        let entered = Arc::clone(&entered);
        let cancelled = Arc::clone(&cancelled);
        Arc::new(move |_| {
            let entered = Arc::clone(&entered);
            let cancellation = NotifyOnDrop(Arc::clone(&cancelled));
            Box::pin(async move {
                let _cancellation = cancellation;
                entered.notify_one();
                std::future::pending().await
            })
        })
    };
    register_check(NAME, check).unwrap();
    let _registration = ApplicationCheckRegistration(NAME);
    let config = Config {
        http_request: Some(RequestCheck::Named(NAME.into())),
        ..Default::default()
    };
    let service = start("127.0.0.1:0".parse().unwrap(), config.clone())
        .await
        .unwrap();
    let address = service.address();
    let mut stream = open_embedded_request(address).await;
    timeout(Duration::from_secs(5), entered.notified())
        .await
        .expect("the callback should be running before shutdown");

    let error = timeout(Duration::from_secs(10), service.shutdown())
        .await
        .expect("shutdown should finish after the grace period")
        .expect_err("the active callback should reach the shutdown deadline");
    assert!(error.to_string().contains("middleware shutdown timed out"));
    assert!(
        timeout(Duration::from_secs(5), stream.message())
            .await
            .expect("forced shutdown should end the active gRPC stream")
            .is_err()
    );
    timeout(Duration::from_secs(5), cancelled.notified())
        .await
        .expect("the terminated stream should release the active callback");

    let restarted = start(address, config).await.unwrap();
    restarted.shutdown().await.unwrap();
}
