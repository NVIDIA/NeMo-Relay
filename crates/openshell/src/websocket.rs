// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! OpenShell owns the upgrade and frame transport. Each evaluation owns one session.

use super::wire::openshell::middleware::v1::{
    Decision, MiddlewareSessionEnd, WebSocketMessage, WebSocketMessageResult,
    WebSocketPreflightAction, WebSocketPreflightDecision, WebSocketSessionEvent,
    WebSocketSessionEventResult, web_socket_message, web_socket_message_result,
    web_socket_session_event::Event, web_socket_session_event_result::Result as Reply,
};
use super::{
    BindingContext, Evaluation, HookSender, LIMIT, ServiceCheck, Status, Streaming, http,
    model_request, send_event, session_end_details,
};
use nemo_relay_codecs::resolve::ProviderSurface;
use nemo_relay_types::api::openshell::{Hook, HookDecision, HookEvent, ModelBody};

pub(super) async fn evaluate(
    check: ServiceCheck,
    mut input: Streaming<WebSocketSessionEvent>,
    output: HookSender<WebSocketSessionEventResult>,
) -> Result<(), Status> {
    let Some(Event::Preflight(preflight)) =
        input.message().await?.and_then(|message| message.event)
    else {
        return Err(Status::invalid_argument("expected WebSocket preflight"));
    };
    if preflight.session_id.is_empty() {
        return Err(Status::invalid_argument("missing WebSocket session id"));
    }
    let mut evaluation = Evaluation::new(
        Hook::WebSocket,
        check,
        preflight.target,
        preflight.context,
        BindingContext {
            phase: preflight.phase,
            middleware_name: preflight.middleware_name,
            config: preflight.config,
        },
    )?;
    evaluation.context.session_id = Some(preflight.session_id);
    let eligible = model_request::websocket_eligible(&evaluation.context);
    let (action, model_surface) = match evaluation
        .decide(HookEvent::WebSocketUpgrade {
            subprotocols: preflight.requested_subprotocols,
            model_inspection: Some(model_request::availability(eligible)),
        })
        .await?
    {
        HookDecision::Allow => (WebSocketPreflightAction::Skip, None),
        HookDecision::InspectMessages => (WebSocketPreflightAction::Inspect, None),
        HookDecision::InspectModelRequest => match eligible {
            Ok(surface) => (WebSocketPreflightAction::Inspect, Some(surface)),
            Err(_) => (WebSocketPreflightAction::Deny, None),
        },
        HookDecision::Deny => (WebSocketPreflightAction::Deny, None),
        _ => return Err(http::invalid_decision()),
    };
    send_reply(
        &output,
        Reply::PreflightDecision(WebSocketPreflightDecision {
            action: action as i32,
            reason_code: denial_code(action == WebSocketPreflightAction::Deny),
            ..Default::default()
        }),
    )
    .await?;
    if action != WebSocketPreflightAction::Inspect {
        return wait_for_end(&mut input, &mut evaluation).await;
    }

    let mut started = false;
    let mut last_sequence = 0;
    while let Some(event) = input.message().await? {
        match event.event {
            Some(Event::SessionStart(start)) if !started => {
                let subprotocol =
                    (!start.selected_subprotocol.is_empty()).then_some(start.selected_subprotocol);
                notification(&mut evaluation, HookEvent::WebSocketStart { subprotocol }).await?;
                started = true;
            }
            Some(Event::Message(message)) if started && message.sequence > last_sequence => {
                last_sequence = message.sequence;
                let (decision, replacement) =
                    evaluate_message(&mut evaluation, message, model_surface).await?;
                send_reply(
                    &output,
                    Reply::MessageResult(WebSocketMessageResult {
                        sequence: last_sequence,
                        decision: decision as i32,
                        replacement,
                        reason_code: denial_code(decision == Decision::Deny),
                        ..Default::default()
                    }),
                )
                .await?;
                if decision == Decision::Deny {
                    // OpenShell owns closing the connection. Continue to accept its best-effort end event.
                    return wait_for_end(&mut input, &mut evaluation).await;
                }
            }
            Some(Event::SessionEnd(end)) => {
                end_session(&mut evaluation, end).await;
                return Ok(());
            }
            _ => {
                return Err(Status::invalid_argument(
                    "unexpected WebSocket event or message sequence",
                ));
            }
        }
    }
    Ok(())
}

async fn wait_for_end(
    input: &mut Streaming<WebSocketSessionEvent>,
    evaluation: &mut Evaluation,
) -> Result<(), Status> {
    match input.message().await?.and_then(|event| event.event) {
        Some(Event::SessionEnd(end)) => {
            end_session(evaluation, end).await;
            Ok(())
        }
        None => Ok(()),
        _ => Err(Status::invalid_argument(
            "expected end of denied WebSocket session",
        )),
    }
}

async fn end_session(evaluation: &mut Evaluation, end: MiddlewareSessionEnd) {
    let (reason, protocol_error) = session_end_details(end);
    if let Err(error) = notification(
        evaluation,
        HookEvent::WebSocketEnd {
            reason,
            protocol_error,
        },
    )
    .await
    {
        log::debug!(target: "nemo_relay.cli", event = "openshell_websocket_session_end_check_failed";
            "could not deliver OpenShell WebSocket session end: {}", error.code());
    }
}

async fn evaluate_message(
    evaluation: &mut Evaluation,
    message: WebSocketMessage,
    model_surface: Option<ProviderSurface>,
) -> Result<(Decision, Option<web_socket_message_result::Replacement>), Status> {
    use web_socket_message::Payload;
    use web_socket_message_result::Replacement;
    let (event, is_text, decoded) = match message.payload {
        Some(Payload::Text(text)) => {
            http::enforce_limit(text.len(), LIMIT)?;
            let decoded = model_surface.and_then(|surface| {
                model_request::DecodedRequest::decode_websocket(surface, &text)
            });
            let model = decoded.as_ref().map(|result| match result {
                Ok(request) => request.body(),
                Err(reason) => ModelBody::Unavailable { reason: *reason },
            });
            (
                HookEvent::WebSocketText {
                    sequence: message.sequence,
                    text,
                    model,
                },
                true,
                decoded,
            )
        }
        Some(Payload::Binary(data)) => {
            http::enforce_limit(data.len(), LIMIT)?;
            (
                HookEvent::WebSocketBinary {
                    sequence: message.sequence,
                    data,
                },
                false,
                None,
            )
        }
        None => {
            return Err(Status::invalid_argument(
                "missing WebSocket message payload",
            ));
        }
    };
    let replacement = match evaluation.decide(event).await? {
        HookDecision::Allow => None,
        HookDecision::Deny => return Ok((Decision::Deny, None)),
        HookDecision::ReplaceText { text } if is_text => {
            http::enforce_limit(text.len(), LIMIT)?;
            Some(Replacement::Text(text))
        }
        HookDecision::ReplaceBytes { data } if !is_text => {
            http::enforce_limit(data.len(), LIMIT)?;
            Some(Replacement::Binary(data))
        }
        HookDecision::ReplaceDecodedRequest { request } if is_text => {
            let decoded = decoded
                .and_then(Result::ok)
                .ok_or_else(http::invalid_decision)?;
            let text = decoded.websocket_replacement(&request)?;
            if let Some(text) = text.as_ref() {
                http::enforce_limit(text.len(), LIMIT)?;
            }
            text.map(Replacement::Text)
        }
        _ => return Err(http::invalid_decision()),
    };
    Ok((Decision::Allow, replacement))
}

async fn notification(evaluation: &mut Evaluation, event: HookEvent) -> Result<(), Status> {
    match evaluation.decide(event).await? {
        HookDecision::Allow => Ok(()),
        _ => Err(http::invalid_decision()),
    }
}

fn denial_code(denied: bool) -> String {
    if denied {
        "relay_check_denied".into()
    } else {
        String::new()
    }
}

async fn send_reply(
    output: &HookSender<WebSocketSessionEventResult>,
    result: Reply,
) -> Result<(), Status> {
    send_event(
        output,
        WebSocketSessionEventResult {
            result: Some(result),
        },
    )
    .await
}
