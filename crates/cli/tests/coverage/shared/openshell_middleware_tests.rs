// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::time::Duration;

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

use super::wire::openshell::middleware::v1::{
    HttpBegin, HttpBodyLimits, HttpHeader, HttpRequestHookPreflight, HttpRequestPreflightHead,
    HttpRequestTarget, HttpWholeBody,
};
use super::*;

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
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let endpoint = Endpoint::from_shared(format!("http://{}", listener.local_addr().unwrap()))
            .unwrap()
            .connect_timeout(Duration::from_secs(5));
        let service = HttpHooksServer::new(CodecService {
            check: Arc::from(check),
            raw_json,
        });
        let incoming = async_stream::stream! {
            loop {
                yield listener.accept().await.map(|(stream, _)| stream);
            }
        };
        let server = tokio::spawn(async move {
            Server::builder()
                .add_service(service)
                .serve_with_incoming(incoming)
                .await
                .unwrap();
        });
        let client = Grpc::new(endpoint.connect().await.unwrap());
        Self { client, server }
    }

    async fn exchange(&mut self, events: Vec<Event>) -> Streaming<HttpRequestHookResult> {
        self.client.ready().await.unwrap();
        let request = Request::new(tokio_stream::iter(
            events
                .into_iter()
                .map(|event| HttpRequestHookEvent { event: Some(event) }),
        ));
        self.client
            .streaming(
                request,
                "/openshell.middleware.v1.HttpHooks/EvaluateHttpRequestHook"
                    .parse()
                    .unwrap(),
                tonic_prost::ProstCodec::<HttpRequestHookEvent, HttpRequestHookResult>::default(),
            )
            .await
            .unwrap()
            .into_inner()
    }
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
    let mut result = hook
        .exchange(vec![
            Event::Preflight(preflight(path, limit)),
            Event::Begin(HttpBegin::default()),
            Event::WholeBody(HttpWholeBody {
                data: body,
                trailers: vec![],
            }),
        ])
        .await;
    assert_inspect(&mut result, limit.min(LIMIT)).await;
    result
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
        check: Arc::from("openshell-regression-describe"),
        raw_json: false,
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
