// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Exercise a real Relay listener and return a validated, machine-readable hook outcome.

use std::{
    io,
    time::{Duration, SystemTime, UNIX_EPOCH},
};

use serde_json::{Value, json};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Code, Status, transport::Endpoint};

#[allow(clippy::all, clippy::pedantic, clippy::nursery, dead_code)]
mod wire {
    include!(concat!(env!("OUT_DIR"), "/openshell.rs"));
}

use wire::openshell::middleware::v1::{
    HttpBegin, HttpBodyLimits, HttpBodyMode, HttpHeader, HttpRequestHookEvent,
    HttpRequestHookPreflight, HttpRequestPreflightHead, HttpRequestTarget, HttpWholeBody,
    RequestContext, SupervisorMiddlewarePhase, http_hooks_client::HttpHooksClient, http_inspect,
    http_preflight_result, http_request_hook_event::Event,
    http_request_hook_result::Result as HookResult, http_whole_body_result,
};

type FixtureResult<T> = Result<T, Box<dyn std::error::Error + Send + Sync>>;

struct Arguments {
    endpoint: String,
    scenario: String,
}

impl Arguments {
    fn parse() -> FixtureResult<Self> {
        let arguments: Vec<_> = std::env::args().skip(1).collect();
        let [endpoint_flag, endpoint, scenario_flag, scenario] = arguments.as_slice() else {
            return Err(io::Error::other("usage: nemo-relay-openshell-hook-client --endpoint http://ADDR --scenario allow|rewrite|deny|callback-error|invalid-decision").into());
        };
        if endpoint_flag != "--endpoint"
            || scenario_flag != "--scenario"
            || !matches!(
                scenario.as_str(),
                "allow" | "rewrite" | "deny" | "callback-error" | "invalid-decision"
            )
        {
            return Err(io::Error::other("invalid hook-client arguments").into());
        }
        Ok(Self {
            endpoint: endpoint.clone(),
            scenario: scenario.clone(),
        })
    }
}

#[tokio::main(flavor = "current_thread")]
async fn main() -> FixtureResult<()> {
    let arguments = Arguments::parse()?;
    let result = tokio::time::timeout(Duration::from_secs(12), exchange(arguments)).await??;
    println!("{}", serde_json::to_string(&result)?);
    Ok(())
}

fn request_body(marker: &str) -> Value {
    json!({
        "model": "fixture-model",
        "input": "fixture input",
        "metadata": { "relay_smoke_marker": marker },
    })
}

async fn exchange(arguments: Arguments) -> FixtureResult<Value> {
    let endpoint =
        Endpoint::from_shared(arguments.endpoint)?.connect_timeout(Duration::from_secs(5));
    let mut client = HttpHooksClient::new(endpoint.connect().await?);
    let body = serde_json::to_vec(&request_body("original"))?;
    let case_name = match arguments.scenario.as_str() {
        "rewrite" => "http_request_raw_rewrite",
        "deny" => "http_request_deny",
        _ => "http_allow",
    };
    let path = match arguments.scenario.as_str() {
        "callback-error" => "/relay-fixture/error",
        "invalid-decision" => "/relay-fixture/invalid",
        _ => "/v1/responses",
    };
    let request_id = format!(
        "hook-client-{}-{}",
        std::process::id(),
        SystemTime::now().duration_since(UNIX_EPOCH)?.as_nanos()
    );
    let headers = vec![
        HttpHeader {
            name: "content-type".into(),
            value: "application/json".into(),
        },
        HttpHeader {
            name: "x-relay-smoke-case".into(),
            value: case_name.into(),
        },
    ];
    let (sender, receiver) = mpsc::channel(2);
    sender
        .send(HttpRequestHookEvent {
            event: Some(Event::Preflight(HttpRequestHookPreflight {
                request: Some(HttpRequestPreflightHead {
                    target: Some(HttpRequestTarget {
                        scheme: "https".into(),
                        host: "api.openai.com".into(),
                        port: 443,
                        method: "POST".into(),
                        path: path.into(),
                        query: String::new(),
                    }),
                    headers: headers.clone(),
                }),
                phase: SupervisorMiddlewarePhase::PreCredentials as i32,
                context: Some(RequestContext {
                    request_id,
                    sandbox_id: "hook-client-sandbox".into(),
                    sandbox: "hook-client".into(),
                    workspace: "fixture".into(),
                    ..Default::default()
                }),
                middleware_name: "relay-traffic".into(),
                permitted_body_modes: vec![HttpBodyMode::WholeBody as i32],
                limits: Some(HttpBodyLimits {
                    max_chunk_bytes: 16 * 1024,
                    max_whole_body_bytes: 16 * 1024,
                    ..Default::default()
                }),
                declared_body_bytes: Some(body.len() as u64),
                ..Default::default()
            })),
        })
        .await?;

    let mut output = match client
        .evaluate_http_request_hook(ReceiverStream::new(receiver))
        .await
    {
        Ok(response) => response.into_inner(),
        Err(status) => return error_outcome(&arguments.scenario, status),
    };
    let first = match output.message().await {
        Ok(Some(message)) => message.result,
        Ok(None) => return Err(io::Error::other("hook ended before a preflight result").into()),
        Err(status) => return error_outcome(&arguments.scenario, status),
    };
    if matches!(
        arguments.scenario.as_str(),
        "callback-error" | "invalid-decision"
    ) {
        return Err(io::Error::other("expected a gRPC failure at preflight").into());
    }
    let terminal = match first {
        Some(HookResult::PreflightResult(preflight)) => {
            let Some(http_preflight_result::Decision::Inspect(inspection)) = preflight.decision
            else {
                return Err(io::Error::other("expected whole-body inspection at preflight").into());
            };
            let Some(http_inspect::Mode::WholeBody(mode)) = inspection.mode else {
                return Err(io::Error::other("listener selected an unexpected body mode").into());
            };
            if mode.max_body_bytes < body.len() as u64 || mode.max_body_bytes > 16 * 1024 {
                return Err(
                    io::Error::other("listener returned an invalid whole-body limit").into(),
                );
            }
            sender
                .send(HttpRequestHookEvent {
                    event: Some(Event::Begin(HttpBegin { headers })),
                })
                .await?;
            sender
                .send(HttpRequestHookEvent {
                    event: Some(Event::WholeBody(HttpWholeBody {
                        data: body,
                        trailers: Vec::new(),
                    })),
                })
                .await?;
            output
                .message()
                .await?
                .and_then(|message| message.result)
                .ok_or_else(|| io::Error::other("hook ended before its body result"))?
        }
        Some(result @ HookResult::Deny(_)) => result,
        _ => return Err(io::Error::other("unexpected preflight result").into()),
    };
    // EOF ends the best-effort notification phase after the terminal result.
    drop(sender);
    let result = terminal_outcome(&arguments.scenario, terminal)?;
    if output.message().await?.is_some() {
        return Err(io::Error::other("unexpected result after the terminal decision").into());
    }
    Ok(result)
}

fn terminal_outcome(scenario: &str, result: HookResult) -> FixtureResult<Value> {
    let (action, replacement) = match result {
        HookResult::Deny(_) if scenario == "deny" => ("deny", None),
        HookResult::WholeBodyResult(result) => match (scenario, result.body) {
            ("allow", Some(http_whole_body_result::Body::Unchanged(_))) => ("allow", None),
            ("rewrite", Some(http_whole_body_result::Body::Replacement(data))) => {
                let replacement = String::from_utf8(data)?;
                let document: Value = serde_json::from_str(&replacement)?;
                if document != request_body("raw-request-rewritten") {
                    return Err(io::Error::other("unexpected replacement JSON body").into());
                }
                ("replace", Some(replacement))
            }
            _ => {
                return Err(
                    io::Error::other("body result does not match the requested scenario").into(),
                );
            }
        },
        _ => {
            return Err(
                io::Error::other("terminal result does not match the requested scenario").into(),
            );
        }
    };
    Ok(
        json!({ "scenario": scenario, "action": action, "replacement": replacement, "grpc_code": null }),
    )
}

fn error_outcome(scenario: &str, status: Status) -> FixtureResult<Value> {
    if !matches!(scenario, "callback-error" | "invalid-decision")
        || status.code() != Code::FailedPrecondition
    {
        return Err(io::Error::other(format!("unexpected gRPC failure: {status}")).into());
    }
    Ok(
        json!({ "scenario": scenario, "action": "error", "replacement": null, "grpc_code": "FailedPrecondition" }),
    )
}
