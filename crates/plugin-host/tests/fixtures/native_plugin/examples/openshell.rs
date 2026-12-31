// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! A separate v1.1 native fixture, leaving the existing v1.0 library intact.

use nemo_relay_plugin::checked::{NativePlugin, PluginContext};
use nemo_relay_plugin::openshell::{Hook, HookDecision, HookEvent, HookInput, HookOutcome};

const PRODUCER: &str = "native-openshell-fixture";
struct OpenShellPlugin;

impl NativePlugin for OpenShellPlugin {
    fn plugin_kind(&self) -> &str {
        "fixture_openshell"
    }

    fn register<'registration>(
        &'registration self,
        _config: &'registration serde_json::Map<String, serde_json::Value>,
        context: &'registration mut PluginContext<'_>,
    ) -> nemo_relay_plugin::PluginFuture<'registration, ()> {
        Box::pin(async move {
            context
                .openshell()
                .register_check("smoke-policy", |input| async move {
                    fixture_openshell_check(input)
                })
                .map_err(nemo_relay_plugin::PluginError::RegistrationFailed)?;
            Ok(())
        })
    }
}

nemo_relay_plugin::nemo_relay_plugin!(kind = "fixture_openshell", openshell_hooks = true, || {
    OpenShellPlugin
});

fn fixture_openshell_check(input: HookInput) -> Result<HookOutcome, String> {
    let mut state: serde_json::Value = if input.state.is_empty() {
        serde_json::json!({"counter": 0})
    } else {
        serde_json::from_slice(&input.state).map_err(|error| error.to_string())?
    };
    let event = serde_json::to_value(&input.event).map_err(|error| error.to_string())?;
    let phase = event["phase"].as_str().ok_or("missing hook phase")?;
    for (name, value) in input
        .context
        .headers
        .iter()
        .chain(&input.context.request_headers)
    {
        if name.eq_ignore_ascii_case("x-relay-smoke-case") {
            state["case"] = value.clone().into();
        }
        if name.eq_ignore_ascii_case("x-relay-smoke-run") {
            state["run_id"] = value.clone().into();
        }
    }
    if let HookEvent::WebSocketText { text, .. } = &input.event {
        let message: serde_json::Value =
            serde_json::from_str(text).map_err(|error| error.to_string())?;
        for (key, metadata_key) in [("case", "relay_smoke_case"), ("run_id", "relay_smoke_run")] {
            if let Some(value) = message["metadata"].get(metadata_key) {
                state[key] = value.clone();
            }
        }
    }
    let counter = state["counter"].as_u64().ok_or("invalid state counter")?;
    if matches!(input.context.hook, Hook::HttpRequest) {
        let expected_counter = match &input.event {
            HookEvent::HttpHead { .. } => {
                if !input.state.is_empty() {
                    return Err(
                        "HTTP request preflight received state from another exchange".into(),
                    );
                }
                state["request_id"] = input.context.request_id.clone().into();
                Some(0)
            }
            HookEvent::HttpBegin { .. } => Some(1),
            HookEvent::HttpBody { .. } => Some(2),
            _ => None,
        };
        if let Some(expected_counter) = expected_counter
            && (counter != expected_counter
                || state["request_id"].as_str() != Some(input.context.request_id.as_str()))
        {
            return Err(format!(
                "HTTP request phase {phase} lost or shared exchange state: expected counter {expected_counter}, got {counter}"
            ));
        }
    }
    let case_name = state["case"].as_str().unwrap_or("").to_owned();
    let evidence = serde_json::json!({
        "producer": PRODUCER, "case": case_name, "run_id": state["run_id"],
        "request_id": input.context.request_id, "session_id": input.context.session_id,
        "phase": phase, "counter_before": counter,
        "model_status": event.get("model").and_then(|model| model.get("status")),
        "state_in_bytes": input.state.len()
    });
    eprintln!(
        "HOOK_RECEIVED\n{}\n",
        serde_json::to_string_pretty(&evidence).map_err(|error| error.to_string())?
    );
    let decision = fixture_openshell_decision(&input, &case_name)?;
    state["counter"] = counter
        .checked_add(1)
        .ok_or("state counter overflow")?
        .into();
    let state = serde_json::to_vec(&state).map_err(|error| error.to_string())?;
    let outcome = HookOutcome { decision, state };
    let evidence = serde_json::json!({
        "producer": PRODUCER, "case": case_name, "run_id": evidence["run_id"],
        "request_id": input.context.request_id, "session_id": input.context.session_id,
        "phase": phase, "decision": outcome.decision, "counter_after": counter + 1
    });
    eprintln!(
        "DECISION_RETURNED\n{}\n",
        serde_json::to_string_pretty(&evidence).map_err(|error| error.to_string())?
    );
    Ok(outcome)
}

fn fixture_openshell_decision(input: &HookInput, case_name: &str) -> Result<HookDecision, String> {
    if input.context.path == "/relay-fixture/error" || case_name == "http_callback_error" {
        return Err("intentional OpenShell fixture callback error".into());
    }
    if input.context.path == "/relay-fixture/invalid" {
        return Ok(HookDecision::ReplaceText {
            text: "invalid at preflight".into(),
        });
    }
    match &input.event {
        HookEvent::HttpHead { .. } if case_name == "http_request_head_deny" => {
            Ok(HookDecision::Deny)
        }
        HookEvent::HttpHead { .. }
            if matches!(input.context.hook, Hook::HttpResponse)
                || case_name == "http_request_raw_rewrite" =>
        {
            Ok(HookDecision::InspectBody)
        }
        HookEvent::HttpHead { .. } => Ok(HookDecision::InspectModelRequest),
        HookEvent::WebSocketUpgrade { subprotocols, .. } => {
            if subprotocols
                .iter()
                .any(|value| value.starts_with("relay-smoke-deny-"))
            {
                return Ok(HookDecision::Deny);
            }
            Ok(HookDecision::InspectModelRequest)
        }
        HookEvent::HttpBody { .. } | HookEvent::WebSocketText { .. }
            if matches!(case_name, "http_request_deny" | "websocket_deny") =>
        {
            Ok(HookDecision::Deny)
        }
        HookEvent::HttpBody { data, .. } if case_name == "http_request_raw_rewrite" => {
            let replacement = fixture_rewrite(data)?;
            Ok(HookDecision::ReplaceBytes { data: replacement })
        }
        HookEvent::WebSocketText { text, .. } if case_name == "websocket_raw_rewrite" => {
            let replacement = fixture_rewrite(text.as_bytes())?;
            Ok(HookDecision::ReplaceText {
                text: String::from_utf8(replacement).map_err(|error| error.to_string())?,
            })
        }
        _ => Ok(HookDecision::Allow),
    }
}

fn fixture_rewrite(data: &[u8]) -> Result<Vec<u8>, String> {
    let mut document: serde_json::Value =
        serde_json::from_slice(data).map_err(|error| error.to_string())?;
    let metadata = document["metadata"]
        .as_object_mut()
        .ok_or("missing synthetic smoke metadata")?;
    metadata.insert("relay_smoke_marker".into(), "raw-request-rewritten".into());
    serde_json::to_vec(&document).map_err(|error| error.to_string())
}
