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
    BindingContext, Evaluation, HookSender, LIMIT, Status, Streaming, http, send_event,
    session_end_details,
};
use nemo_relay_types::api::traffic::{TrafficCheck, TrafficDecision, TrafficEvent, TrafficHook};

pub(super) async fn evaluate(
    check: TrafficCheck,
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
        TrafficHook::WebSocket,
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
    let action = match evaluation
        .decide(TrafficEvent::WebSocketUpgrade {
            subprotocols: preflight.requested_subprotocols,
        })
        .await?
    {
        TrafficDecision::Allow => WebSocketPreflightAction::Skip,
        TrafficDecision::InspectMessages => WebSocketPreflightAction::Inspect,
        TrafficDecision::Deny => WebSocketPreflightAction::Deny,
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
                notification(
                    &mut evaluation,
                    TrafficEvent::WebSocketStart { subprotocol },
                )
                .await?;
                started = true;
            }
            Some(Event::Message(message)) if started && message.sequence > last_sequence => {
                last_sequence = message.sequence;
                let (decision, replacement) = evaluate_message(&mut evaluation, message).await?;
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
        TrafficEvent::WebSocketEnd {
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
) -> Result<(Decision, Option<web_socket_message_result::Replacement>), Status> {
    use web_socket_message::Payload;
    use web_socket_message_result::Replacement;
    let (event, is_text) = match message.payload {
        Some(Payload::Text(text)) => {
            http::enforce_limit(text.len(), LIMIT)?;
            (
                TrafficEvent::WebSocketText {
                    sequence: message.sequence,
                    text,
                },
                true,
            )
        }
        Some(Payload::Binary(data)) => {
            http::enforce_limit(data.len(), LIMIT)?;
            (
                TrafficEvent::WebSocketBinary {
                    sequence: message.sequence,
                    data,
                },
                false,
            )
        }
        None => {
            return Err(Status::invalid_argument(
                "missing WebSocket message payload",
            ));
        }
    };
    let replacement = match evaluation.decide(event).await? {
        TrafficDecision::Allow => None,
        TrafficDecision::Deny => return Ok((Decision::Deny, None)),
        TrafficDecision::ReplaceText { text } if is_text => {
            http::enforce_limit(text.len(), LIMIT)?;
            Some(Replacement::Text(text))
        }
        TrafficDecision::ReplaceBytes { data } if !is_text => {
            http::enforce_limit(data.len(), LIMIT)?;
            Some(Replacement::Binary(data))
        }
        _ => return Err(http::invalid_decision()),
    };
    Ok((Decision::Allow, replacement))
}

async fn notification(evaluation: &mut Evaluation, event: TrafficEvent) -> Result<(), Status> {
    match evaluation.decide(event).await? {
        TrafficDecision::Allow => Ok(()),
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
