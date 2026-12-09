// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! External check evaluation for HTTP requests and responses.

use super::wire::openshell::middleware::v1::{
    HeaderMutation, HttpBegin, HttpBodyLimits, HttpBodyMode, HttpBodyModeUnavailable,
    HttpBodyUnavailableReason, HttpContinue, HttpDenial, HttpDuplexMode, HttpFinish, HttpHeader,
    HttpInspect, HttpOutputChunk, HttpOutputStart, HttpPreflightResult, HttpRequestHookEvent,
    HttpRequestHookResult, HttpResponseHookEvent, HttpResponseHookResult, HttpUnchanged,
    HttpWholeBody, HttpWholeBodyMode, HttpWholeBodyResult, MiddlewareDiagnostics,
    MiddlewareSessionEnd, RemoveHeader, header_mutation, http_inspect, http_preflight_result,
    http_request_hook_event, http_request_hook_result, http_response_hook_event,
    http_response_hook_result, http_whole_body_result,
};
use super::{
    BindingContext, Evaluation, HookSender, LIMIT, ServiceCheck, Status, Streaming, model_request,
    send_event, session_end_details, traffic_code,
};
use nemo_relay_types::api::traffic::{
    ModelBody, ModelInspection, TrafficBodyLimits, TrafficCheck, TrafficCode, TrafficDecision,
    TrafficDuration, TrafficEvent, TrafficHeaders, TrafficHook, TrafficUnavailableBodyMode,
};

const INTEGRITY_HEADERS: &[&str] = &[
    "etag",
    "content-md5",
    "digest",
    "content-digest",
    "repr-digest",
    "signature",
    "signature-input",
];

struct BodyModes {
    whole: Option<u64>,
    duplex: Option<u64>,
    declared: Option<u64>,
    permitted: Vec<TrafficCode>,
    unavailable: Vec<TrafficUnavailableBodyMode>,
    limits: Option<TrafficBodyLimits>,
}

impl BodyModes {
    fn new(
        offered: Vec<i32>,
        limits: Option<HttpBodyLimits>,
        unavailable: Vec<HttpBodyModeUnavailable>,
        declared: Option<u64>,
    ) -> Self {
        fn mode_code(code: i32) -> TrafficCode {
            traffic_code(
                code,
                HttpBodyMode::try_from(code)
                    .ok()
                    .map(|mode| mode.as_str_name()),
            )
        }
        let limit = |mode, bytes: u64| {
            (offered.contains(&(mode as i32)) && bytes != 0).then_some(bytes.min(LIMIT))
        };
        Self {
            whole: limit(
                HttpBodyMode::WholeBody,
                limits.as_ref().map_or(0, |l| l.max_whole_body_bytes),
            ),
            duplex: limit(
                HttpBodyMode::Duplex,
                limits.as_ref().map_or(0, |l| l.max_chunk_bytes),
            ),
            declared,
            permitted: offered.into_iter().map(mode_code).collect(),
            unavailable: unavailable
                .into_iter()
                .map(|entry| TrafficUnavailableBodyMode {
                    mode: mode_code(entry.mode),
                    reason: traffic_code(
                        entry.reason,
                        HttpBodyUnavailableReason::try_from(entry.reason)
                            .ok()
                            .map(|reason| reason.as_str_name()),
                    ),
                })
                .collect(),
            limits: limits.map(|limits| TrafficBodyLimits {
                max_chunk_bytes: limits.max_chunk_bytes,
                max_whole_body_bytes: limits.max_whole_body_bytes,
                idle_timeout: limits.idle_timeout.map(|value| TrafficDuration {
                    seconds: value.seconds,
                    nanos: value.nanos,
                }),
                max_output_body_bytes: limits.max_output_body_bytes,
            }),
        }
    }

    fn event(&self, offer_duplex: bool, model_inspection: Option<ModelInspection>) -> TrafficEvent {
        TrafficEvent::HttpHead {
            whole_body_limit: self.whole,
            duplex_chunk_limit: self.duplex.filter(|_| offer_duplex),
            declared_body_bytes: self.declared,
            unavailable_body_modes: self
                .unavailable
                .iter()
                .filter_map(|item| item.reason.name.clone())
                .collect(),
            permitted_body_modes: self.permitted.clone(),
            unavailable_body_mode_details: self.unavailable.clone(),
            limits: self.limits.clone(),
            model_inspection,
        }
    }
}

pub(super) async fn request(
    check: ServiceCheck,
    mut input: Streaming<HttpRequestHookEvent>,
    output: HookSender<HttpRequestHookResult>,
) -> Result<(), Status> {
    use http_request_hook_event::Event;
    use http_request_hook_result::Result as Reply;

    let Some(Event::Preflight(preflight)) =
        input.message().await?.and_then(|message| message.event)
    else {
        return Err(Status::invalid_argument("expected request preflight"));
    };
    let head = preflight
        .request
        .ok_or_else(|| Status::invalid_argument("missing request head"))?;
    let modes = BodyModes::new(
        preflight.permitted_body_modes,
        preflight.limits,
        preflight.unavailable_body_modes,
        preflight.declared_body_bytes,
    );
    let mut evaluation = Evaluation::new(
        TrafficHook::HttpRequest,
        check,
        head.target,
        preflight.context,
        BindingContext {
            phase: preflight.phase,
            middleware_name: preflight.middleware_name,
            config: preflight.config,
        },
    )?;
    evaluation.context.headers = headers(head.headers);
    let eligible = model_request::eligible(&evaluation.context, modes.whole);
    let decision = evaluation
        .decide(modes.event(false, Some(model_request::availability(eligible))))
        .await?;
    let selection = match (decision, eligible) {
        (TrafficDecision::Allow, _) => Err(Reply::PreflightResult(skip())),
        (TrafficDecision::Deny, _) | (TrafficDecision::InspectModelRequest, Err(_)) => {
            Err(Reply::Deny(denial()))
        }
        (TrafficDecision::InspectBody, _) if modes.whole.is_none() => Err(Reply::Deny(denial())),
        (TrafficDecision::InspectBody, _) => Ok(None),
        (TrafficDecision::InspectModelRequest, Ok(surface)) => Ok(Some(surface)),
        _ => return Err(invalid_decision()),
    };
    match selection {
        Err(terminal) => request_reply(&output, terminal).await?,
        Ok(surface) => {
            let limit = whole_mode(modes.whole)?;
            request_reply(
                &output,
                Reply::PreflightResult(inspect(HttpMode::Whole(limit))),
            )
            .await?;
            match input.message().await?.and_then(|message| message.event) {
                Some(Event::Begin(begin)) => evaluate_begin(&mut evaluation, begin).await?,
                Some(Event::SessionEnd(end)) => return notify_end(&mut evaluation, end).await,
                _ => return Err(Status::invalid_argument("expected request body begin")),
            }
            let body = match input.message().await?.and_then(|message| message.event) {
                Some(Event::WholeBody(body)) => body,
                Some(Event::SessionEnd(end)) => return notify_end(&mut evaluation, end).await,
                _ => return Err(Status::invalid_argument("expected complete request body")),
            };
            let result = evaluate_body(&mut evaluation, body, limit, surface).await?;
            request_reply(
                &output,
                result.map_or_else(|| Reply::Deny(denial()), Reply::WholeBodyResult),
            )
            .await?;
        }
    }
    wait_for_end(&mut input, &mut evaluation, |message| match message.event {
        Some(Event::SessionEnd(end)) => Some(end),
        _ => None,
    })
    .await
}

pub(super) async fn response(
    check: TrafficCheck,
    mut input: Streaming<HttpResponseHookEvent>,
    output: HookSender<HttpResponseHookResult>,
) -> Result<(), Status> {
    use http_response_hook_event::Event;
    use http_response_hook_result::Result as Reply;

    let Some(Event::Preflight(preflight)) =
        input.message().await?.and_then(|message| message.event)
    else {
        return Err(Status::invalid_argument("expected response preflight"));
    };
    let head = preflight
        .response
        .ok_or_else(|| Status::invalid_argument("missing response head"))?;
    let modes = BodyModes::new(
        preflight.permitted_body_modes,
        preflight.limits,
        preflight.unavailable_body_modes,
        preflight.declared_body_bytes,
    );
    let mut evaluation = Evaluation::new(
        TrafficHook::HttpResponse,
        check,
        head.target,
        preflight.context,
        BindingContext {
            phase: preflight.phase,
            middleware_name: preflight.middleware_name,
            config: preflight.config,
        },
    )?;
    evaluation.context.status = Some(head.status_code);
    evaluation.context.headers = headers(head.headers);
    evaluation.context.request_headers = headers(head.request_headers);
    let mode = match evaluation.decide(modes.event(true, None)).await? {
        TrafficDecision::Allow => Err(Reply::PreflightResult(skip())),
        TrafficDecision::Deny => Err(Reply::BlockDelivery(denial())),
        TrafficDecision::InspectBody => Ok(HttpMode::Whole(whole_mode(modes.whole)?)),
        TrafficDecision::InspectStream { mutable } => Ok(HttpMode::Duplex {
            chunk_limit: modes.duplex.ok_or_else(invalid_decision)?,
            mutable,
        }),
        _ => return Err(invalid_decision()),
    };
    match mode {
        Err(terminal) => response_reply(&output, terminal).await?,
        Ok(mode) => {
            response_reply(&output, Reply::PreflightResult(inspect(mode))).await?;
            match input.message().await?.and_then(|message| message.event) {
                Some(Event::Begin(begin)) => evaluate_begin(&mut evaluation, begin).await?,
                Some(Event::SessionEnd(end)) => return notify_end(&mut evaluation, end).await,
                _ => return Err(Status::invalid_argument("expected response body begin")),
            }
            match mode {
                HttpMode::Whole(limit) => {
                    let body = match input.message().await?.and_then(|message| message.event) {
                        Some(Event::WholeBody(body)) => body,
                        Some(Event::SessionEnd(end)) => {
                            return notify_end(&mut evaluation, end).await;
                        }
                        _ => {
                            return Err(Status::invalid_argument(
                                "expected complete response body",
                            ));
                        }
                    };
                    let result = evaluate_body(&mut evaluation, body, limit, None).await?;
                    response_reply(
                        &output,
                        result
                            .map_or_else(|| Reply::BlockDelivery(denial()), Reply::WholeBodyResult),
                    )
                    .await?;
                }
                HttpMode::Duplex {
                    chunk_limit,
                    mutable,
                } => {
                    if !duplex(
                        &mut evaluation,
                        &mut input,
                        &output,
                        chunk_limit,
                        mutable,
                        modes.declared,
                    )
                    .await?
                    {
                        return Ok(());
                    }
                }
            }
        }
    }
    wait_for_end(&mut input, &mut evaluation, |message| match message.event {
        Some(Event::SessionEnd(end)) => Some(end),
        _ => None,
    })
    .await
}

async fn evaluate_begin(evaluation: &mut Evaluation, begin: HttpBegin) -> Result<(), Status> {
    let headers = headers(begin.headers);
    evaluation.context.headers.clone_from(&headers);
    match evaluation
        .decide(TrafficEvent::HttpBegin { headers })
        .await?
    {
        TrafficDecision::Allow => Ok(()),
        _ => Err(invalid_decision()),
    }
}

async fn notify_end(evaluation: &mut Evaluation, end: MiddlewareSessionEnd) -> Result<(), Status> {
    let (reason, protocol_error) = session_end_details(end);
    let _ = evaluation
        .decide(TrafficEvent::SessionEnd {
            reason,
            protocol_error,
        })
        .await?;
    Ok(())
}

async fn wait_for_end<T>(
    input: &mut Streaming<T>,
    evaluation: &mut Evaluation,
    end_event: impl FnOnce(T) -> Option<MiddlewareSessionEnd>,
) -> Result<(), Status> {
    // The completed result has already been sent. A best-effort notification cannot change it.
    if let Ok(Some(message)) = input.message().await
        && let Some(end) = end_event(message)
        && let Err(error) = notify_end(evaluation, end).await
    {
        log::debug!(target: "nemo_relay.cli", event = "openshell_http_session_end_check_failed";
            "could not deliver OpenShell HTTP session end: {}", error.code());
    }
    Ok(())
}

async fn evaluate_body(
    evaluation: &mut Evaluation,
    body: HttpWholeBody,
    limit: u64,
    surface: Option<nemo_relay_codecs::resolve::ProviderSurface>,
) -> Result<Option<HttpWholeBodyResult>, Status> {
    enforce_limit(body.data.len(), limit).map_err(|error| body_limit_error(evaluation, error))?;
    let trailers = headers(body.trailers);
    let decoded = surface.map(|surface| {
        model_request::DecodedRequest::decode(surface, &evaluation.context.headers, &body.data)
    });
    let model = decoded.as_ref().map(|result| match result {
        Ok(model) => model.body(),
        Err(reason) => ModelBody::Unavailable { reason: *reason },
    });
    let decision = evaluation
        .decide(TrafficEvent::HttpBody {
            data: body.data.clone(),
            trailers: trailers.clone(),
            model,
        })
        .await?;
    use http_whole_body_result::Body;
    let data = match decision {
        TrafficDecision::Allow => None,
        TrafficDecision::ReplaceBytes { data } if data == body.data => None,
        TrafficDecision::ReplaceBytes { data } => Some(data),
        TrafficDecision::ReplaceDecodedRequest { request } => decoded
            .and_then(Result::ok)
            .ok_or_else(invalid_decision)?
            .replacement(&request)?,
        TrafficDecision::Deny => return Ok(None),
        _ => return Err(invalid_decision()),
    };
    let mut result = HttpWholeBodyResult::default();
    result.body = Some(if let Some(data) = data {
        enforce_limit(data.len(), limit).map_err(|error| body_limit_error(evaluation, error))?;
        result.header_mutations = integrity_removals(&evaluation.context.headers);
        result.trailer_mutations = integrity_removals(&trailers);
        Body::Replacement(data)
    } else {
        Body::Unchanged(HttpUnchanged {})
    });
    Ok(Some(result))
}

async fn duplex(
    evaluation: &mut Evaluation,
    input: &mut Streaming<HttpResponseHookEvent>,
    output: &HookSender<HttpResponseHookResult>,
    limit: u64,
    mutable: bool,
    declared: Option<u64>,
) -> Result<bool, Status> {
    use http_response_hook_event::Event;
    use http_response_hook_result::Result as Reply;

    let mut start = Some(HttpOutputStart {
        header_mutations: if mutable {
            integrity_removals(&evaluation.context.headers)
        } else {
            Vec::new()
        },
        output_body_bytes: declared.filter(|_| !mutable),
    });
    let mut body_changed = false;
    loop {
        match input.message().await?.and_then(|message| message.event) {
            Some(Event::InputChunk(chunk)) => {
                enforce_limit(chunk.data.len(), limit)?;
                let decision = evaluation
                    .decide(TrafficEvent::HttpChunk {
                        data: chunk.data.clone(),
                    })
                    .await?;
                let data = match decision {
                    TrafficDecision::Allow => chunk.data,
                    TrafficDecision::ReplaceBytes { data } if mutable => {
                        body_changed |= data != chunk.data;
                        data
                    }
                    TrafficDecision::Deny => {
                        response_reply(output, Reply::BlockDelivery(denial())).await?;
                        return Ok(true);
                    }
                    _ => return Err(invalid_decision()),
                };
                enforce_limit(data.len(), limit)?;
                if !data.is_empty() {
                    start_output(output, &mut start).await?;
                    response_reply(output, Reply::OutputChunk(HttpOutputChunk { data })).await?;
                }
            }
            Some(Event::InputEnd(end)) => {
                let trailers = headers(end.trailers);
                let decision = evaluation
                    .decide(TrafficEvent::HttpEnd {
                        trailers: trailers.clone(),
                    })
                    .await?;
                let data = match decision {
                    TrafficDecision::Allow => Vec::new(),
                    TrafficDecision::ReplaceBytes { data } if mutable => data,
                    TrafficDecision::Deny => {
                        response_reply(output, Reply::BlockDelivery(denial())).await?;
                        return Ok(true);
                    }
                    _ => return Err(invalid_decision()),
                };
                enforce_limit(data.len(), limit)?;
                start_output(output, &mut start).await?;
                if !data.is_empty() {
                    body_changed = true;
                    response_reply(output, Reply::OutputChunk(HttpOutputChunk { data })).await?;
                }
                response_reply(
                    output,
                    Reply::Finish(HttpFinish {
                        trailer_mutations: if body_changed {
                            integrity_removals(&trailers)
                        } else {
                            Vec::new()
                        },
                        ..Default::default()
                    }),
                )
                .await?;
                return Ok(true);
            }
            Some(Event::SessionEnd(end)) => {
                notify_end(evaluation, end).await?;
                return Ok(false);
            }
            _ => return Err(Status::invalid_argument("unexpected duplex response event")),
        }
    }
}

async fn start_output(
    output: &HookSender<HttpResponseHookResult>,
    start: &mut Option<HttpOutputStart>,
) -> Result<(), Status> {
    if let Some(start) = start.take() {
        response_reply(
            output,
            http_response_hook_result::Result::OutputStart(start),
        )
        .await?;
    }
    Ok(())
}

fn integrity_removals(headers: &TrafficHeaders) -> Vec<HeaderMutation> {
    INTEGRITY_HEADERS
        .iter()
        .filter(|name| {
            headers
                .iter()
                .any(|(key, _)| key.eq_ignore_ascii_case(name))
        })
        .map(|name| HeaderMutation {
            operation: Some(header_mutation::Operation::Remove(RemoveHeader {
                name: (*name).into(),
            })),
        })
        .collect()
}

fn headers(values: Vec<HttpHeader>) -> TrafficHeaders {
    values
        .into_iter()
        .map(|header| (header.name, header.value))
        .collect()
}

fn body_limit_error(evaluation: &Evaluation, error: Status) -> Status {
    if matches!(evaluation.check, ServiceCheck::Legacy(_)) {
        Status::failed_precondition(error.message())
    } else {
        error
    }
}

pub(super) fn enforce_limit(bytes: usize, limit: u64) -> Result<(), Status> {
    if bytes as u64 > limit {
        return Err(Status::resource_exhausted(
            "traffic payload exceeds inspection limit",
        ));
    }
    Ok(())
}

pub(super) fn invalid_decision() -> Status {
    Status::failed_precondition("traffic check result is invalid for this event")
}

fn whole_mode(limit: Option<u64>) -> Result<u64, Status> {
    limit.ok_or_else(invalid_decision)
}

#[derive(Clone, Copy)]
enum HttpMode {
    Whole(u64),
    Duplex { chunk_limit: u64, mutable: bool },
}

fn inspect(mode: HttpMode) -> HttpPreflightResult {
    let mode = match mode {
        HttpMode::Whole(max_body_bytes) => {
            http_inspect::Mode::WholeBody(HttpWholeBodyMode { max_body_bytes })
        }
        HttpMode::Duplex { .. } => http_inspect::Mode::Duplex(HttpDuplexMode {}),
    };
    HttpPreflightResult {
        decision: Some(http_preflight_result::Decision::Inspect(HttpInspect {
            mode: Some(mode),
        })),
        ..Default::default()
    }
}

fn skip() -> HttpPreflightResult {
    HttpPreflightResult {
        decision: Some(http_preflight_result::Decision::ContinueWithoutBody(
            HttpContinue {},
        )),
        ..Default::default()
    }
}

fn denial() -> HttpDenial {
    HttpDenial {
        diagnostics: Some(MiddlewareDiagnostics {
            reason_code: "relay_check_denied".into(),
            ..Default::default()
        }),
    }
}

async fn request_reply(
    output: &HookSender<HttpRequestHookResult>,
    result: http_request_hook_result::Result,
) -> Result<(), Status> {
    send_event(
        output,
        HttpRequestHookResult {
            result: Some(result),
        },
    )
    .await
}

async fn response_reply(
    output: &HookSender<HttpResponseHookResult>,
    result: http_response_hook_result::Result,
) -> Result<(), Status> {
    send_event(
        output,
        HttpResponseHookResult {
            result: Some(result),
        },
    )
    .await
}
