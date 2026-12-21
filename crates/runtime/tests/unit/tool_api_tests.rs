// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Unit tests for tool API lifecycle behavior.

#![allow(clippy::await_holding_lock)]

use std::sync::{Arc, Mutex};

use serde_json::json;

use super::{ToolCallExecuteParams, tool_call_execute};
use crate::api::event::{
    GUARDRAIL_OUTCOME_FAILED, GUARDRAIL_OUTCOME_METADATA_KEY, GUARDRAIL_OUTCOME_REJECTED,
    ScopeCategory,
};
use crate::api::runtime::{NemoRelayContextState, global_context};
use crate::api::subscriber::{deregister_subscriber, flush_subscribers, register_subscriber};
use crate::error::FlowError;
use crate::json::Json;

fn reset_global() {
    crate::shared_runtime::reset_runtime_owner_for_tests();
    let context = global_context();
    *context.write().unwrap() = NemoRelayContextState::new();
}

fn lock_global_runtime() -> std::sync::MutexGuard<'static, ()> {
    crate::shared_runtime::runtime_owner_test_mutex()
        .lock()
        .unwrap_or_else(|err| err.into_inner())
}

#[test]
fn execution_context_is_preserved_across_intercepts_but_not_tool_arguments_or_events() {
    use crate::api::registry::{
        register_tool_execution_intercept, register_tool_request_intercept,
    };
    let _guard = lock_global_runtime();
    reset_global();
    let expected = json!({"data": {"example.approval": {"receipt": "private-receipt"}}});
    let seen = Arc::new(Mutex::new(Vec::new()));
    let events = Arc::new(Mutex::new(Vec::new()));
    let captured = events.clone();
    register_subscriber(
        "context-events",
        Arc::new(move |event| {
            captured
                .lock()
                .unwrap()
                .push(serde_json::to_string(event).unwrap());
        }),
    )
    .unwrap();
    register_tool_request_intercept(
        "context-request",
        0,
        false,
        Arc::new(|_, args| {
            Box::pin(async move {
                assert_eq!(args, json!({"value": 1}));
                Ok(json!({"value": 2}))
            })
        }),
    )
    .unwrap();
    for priority in [0, 1] {
        let seen = seen.clone();
        register_tool_execution_intercept(
            &format!("context-{priority}"),
            priority,
            Arc::new(move |context, next| {
                let seen = seen.clone();
                Box::pin(async move {
                    seen.lock()
                        .unwrap()
                        .push(context.execution_context().map(|value| value.to_json()));
                    let mut local_copy = context.execution_context().unwrap().to_json();
                    local_copy["data"]["example.approval"]["receipt"] = json!("changed-copy");
                    Ok(next(context.args().clone()).await?.into())
                })
            }),
        )
        .unwrap();
    }
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let result = tool_call_execute(
            ToolCallExecuteParams::builder()
                .name("context-tool")
                .args(json!({"value": 1}))
                .execution_context(expected.clone().try_into().unwrap())
                .func(Arc::new(|args| {
                    Box::pin(async move {
                        assert_eq!(args, json!({"value": 2}));
                        Ok(args.into())
                    })
                }))
                .build(),
        )
        .await
        .unwrap();
        assert_eq!(result.result, json!({"value": 2}));
    });
    flush_subscribers().unwrap();
    assert_eq!(
        *seen.lock().unwrap(),
        vec![Some(expected.clone()), Some(expected)]
    );
    assert!(!events.lock().unwrap().is_empty());
    assert!(
        events
            .lock()
            .unwrap()
            .iter()
            .all(|event| !event.contains("private-receipt"))
    );
}

#[test]
fn execution_context_is_invocation_local_and_nested_calls_do_not_inherit_it() {
    use crate::api::registry::register_tool_execution_intercept;
    let _guard = lock_global_runtime();
    reset_global();
    register_tool_execution_intercept(
        "context-isolation",
        0,
        Arc::new(|context, next| {
            Box::pin(async move {
                tokio::task::yield_now().await;
                match context.tool_name() {
                    "left" => {
                        assert_eq!(
                            context.execution_context().map(|value| value.to_json()),
                            Some(json!({"data": {"owner": "left"}}))
                        )
                    }
                    "right" => assert_eq!(
                        context.execution_context().map(|value| value.to_json()),
                        Some(json!({"data": {"owner": "right"}}))
                    ),
                    "nested" => assert!(context.execution_context().is_none()),
                    _ => panic!("unexpected tool"),
                }
                Ok(next(context.args().clone()).await?.into())
            })
        }),
    )
    .unwrap();
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let make_call = |name: &'static str| {
            tool_call_execute(
                ToolCallExecuteParams::builder()
                    .name(name)
                    .args(json!({}))
                    .execution_context(json!({"data": {"owner": name}}).try_into().unwrap())
                    .func(Arc::new(|_| {
                        Box::pin(async {
                            tool_call_execute(
                                ToolCallExecuteParams::builder()
                                    .name("nested")
                                    .args(json!({}))
                                    .func(Arc::new(|args| Box::pin(async move { Ok(args.into()) })))
                                    .build(),
                            )
                            .await
                        })
                    }))
                    .build(),
            )
        };
        let (left, right) = tokio::join!(make_call("left"), make_call("right"));
        left.unwrap();
        right.unwrap();
    });
}

#[test]
fn invalid_execution_context_is_rejected_before_any_middleware_or_tool() {
    use crate::api::registry::register_tool_conditional_execution_guardrail;
    let _guard = lock_global_runtime();
    reset_global();
    register_tool_conditional_execution_guardrail(
        "context-validation",
        0,
        Arc::new(|_, _| panic!("invalid context reached middleware")),
    )
    .unwrap();
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        for value in [
            Json::Null,
            json!([]),
            json!(true),
            json!({"data": {"extra": "x".repeat(16_384)}}),
        ] {
            let error = super::ApplicationExecutionContext::try_from(value).unwrap_err();
            assert!(!error.to_string().is_empty());
        }
        // Public Rust fields can be changed after checked construction. Admission
        // must still refuse them before any conditional or execution callback.
        let mut altered = super::ApplicationExecutionContext::default();
        altered.data = Some(std::collections::BTreeMap::from([(
            "extra".into(),
            json!("x".repeat(16_384)),
        )]));
        let error = tool_call_execute(
            ToolCallExecuteParams::builder()
                .name("altered-context")
                .args(json!({}))
                .execution_context(altered)
                .func(Arc::new(|_| panic!("invalid typed context reached tool")))
                .build(),
        )
        .await
        .unwrap_err();
        assert!(matches!(error, FlowError::InvalidArgument(_)));
    });
}

#[test]
fn execution_context_nesting_is_bounded_before_middleware_or_tool() {
    use crate::api::registry::register_tool_conditional_execution_guardrail;
    let _guard = lock_global_runtime();
    reset_global();
    let calls = Arc::new(std::sync::atomic::AtomicUsize::new(0));
    let observed = calls.clone();
    register_tool_conditional_execution_guardrail(
        "context-depth",
        0,
        Arc::new(move |_, _| {
            observed.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Box::pin(async { Ok(None) })
        }),
    )
    .unwrap();
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        for arrays in [false, true] {
            for levels in [64, 65, 161] {
                let mut value = Json::Null;
                for _ in 2..levels {
                    value = if arrays {
                        json!([value])
                    } else {
                        json!({"nested": value})
                    };
                }
                let value = json!({"data": {"nested": value}});
                assert!(serde_json::to_vec(&value).unwrap().len() < 16_384);
                let before = calls.load(std::sync::atomic::Ordering::SeqCst);
                let parsed = super::ApplicationExecutionContext::try_from(value);
                let result = if let Ok(value) = parsed {
                    tool_call_execute(
                        ToolCallExecuteParams::builder()
                            .name("context-depth")
                            .args(json!({}))
                            .execution_context(value)
                            .func(Arc::new(move |args| {
                                assert_eq!(levels, 64, "over-deep context reached tool");
                                Box::pin(async move { Ok(args.into()) })
                            }))
                            .build(),
                    )
                    .await
                } else {
                    Err(FlowError::InvalidArgument(parsed.unwrap_err().to_string()))
                };
                if levels == 64 {
                    result.unwrap();
                    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), before + 1);
                } else {
                    let error = result.unwrap_err();
                    assert!(matches!(error, FlowError::InvalidArgument(_)));
                    assert!(error.to_string().contains("64 container levels"));
                    assert_eq!(calls.load(std::sync::atomic::Ordering::SeqCst), before);
                }
            }
        }
    });
}

#[test]
fn application_review_claim_does_not_bypass_conditional_guardrails() {
    use crate::api::registry::register_tool_conditional_execution_guardrail;
    let _guard = lock_global_runtime();
    reset_global();
    register_tool_conditional_execution_guardrail(
        "context-is-not-authority",
        0,
        Arc::new(|_, _| Box::pin(async { Ok(Some("blocked by application policy".into())) })),
    )
    .unwrap();
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let error = tool_call_execute(
            ToolCallExecuteParams::builder()
                .name("reviewed-tool")
                .args(json!({}))
                .execution_context(
                    json!({"data": {"review": {"approved": true}}})
                        .try_into()
                        .unwrap(),
                )
                .func(Arc::new(|_| panic!("review claim bypassed a guardrail")))
                .build(),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("blocked by application policy"));
    });
}

#[test]
fn tool_call_execute_adds_otel_status_metadata_to_end_events() {
    let _guard = lock_global_runtime();
    reset_global();

    let captured_events = Arc::new(Mutex::new(Vec::<(String, Option<Json>)>::new()));
    let subscriber_events = captured_events.clone();
    register_subscriber(
        "tool-status-metadata",
        Arc::new(move |event| {
            if event.scope_category() == Some(ScopeCategory::End) {
                subscriber_events
                    .lock()
                    .unwrap()
                    .push((event.name().to_string(), event.metadata().cloned()));
            }
        }),
    )
    .unwrap();

    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        let result = tool_call_execute(
            ToolCallExecuteParams::builder()
                .name("tool-ok")
                .args(json!({"value": 1}))
                .func(Arc::new(|_args| {
                    Box::pin(async { Ok(json!({"ok": true}).into()) })
                }))
                .metadata(json!({"caller": "tool-ok", "otel.status_code": "USER"}))
                .build(),
        )
        .await
        .unwrap();
        assert_eq!(result.result, json!({"ok": true}));
        assert!(result.annotation.is_none());

        // A handled tool failure is returned normally, but its span is an error.
        let handled = tool_call_execute(
            ToolCallExecuteParams::builder()
                .name("tool-handled-error")
                .args(json!({}))
                .func(Arc::new(|_args| {
                    Box::pin(async {
                        Ok(json!({
                            "schema": "nemo.relay.tool_result@1",
                            "content": "handled failure",
                            "is_error": true,
                            "result": {"native": "preserved"}
                        })
                        .into())
                    })
                }))
                .build(),
        )
        .await
        .unwrap();
        assert_eq!(handled.result["result"]["native"], json!("preserved"));

        let error = tool_call_execute(
            ToolCallExecuteParams::builder()
                .name("tool-error")
                .args(json!({"value": 2}))
                .func(Arc::new(|_args| {
                    Box::pin(async { Err(FlowError::application("tool boom", "TicketError")) })
                }))
                .metadata(json!({"caller": "tool-error"}))
                .build(),
        )
        .await
        .unwrap_err();
        assert!(error.to_string().contains("tool boom"));
    });

    flush_subscribers().unwrap();
    assert!(deregister_subscriber("tool-status-metadata").unwrap());

    let events = captured_events.lock().unwrap();
    let metadata_for = |name: &str| {
        events
            .iter()
            .find(|event| event.0 == name)
            .and_then(|event| event.1.as_ref())
            .unwrap_or_else(|| panic!("missing end event metadata for {name}"))
    };

    let success_metadata = metadata_for("tool-ok");
    assert_eq!(success_metadata["caller"], json!("tool-ok"));
    assert_eq!(success_metadata["otel.status_code"], json!("OK"));
    assert!(success_metadata.get("otel.status_description").is_none());

    let handled_metadata = metadata_for("tool-handled-error");
    assert_eq!(handled_metadata["otel.status_code"], json!("ERROR"));
    assert!(handled_metadata.get("error.type").is_none());

    let error_metadata = metadata_for("tool-error");
    assert_eq!(error_metadata["caller"], json!("tool-error"));
    assert_eq!(error_metadata["otel.status_code"], json!("ERROR"));
    assert_eq!(error_metadata["error.type"], json!("application_error"));
    assert_eq!(error_metadata["exception.type"], json!("TicketError"));
    assert_eq!(
        error_metadata["otel.status_description"],
        json!("tool boom")
    );
}

#[test]
fn tool_guardrail_registration_metadata_is_added_to_guardrail_scopes() {
    use crate::api::registry::{
        register_tool_conditional_execution_guardrail,
        register_tool_conditional_execution_guardrail_with_metadata,
    };
    let _guard = lock_global_runtime();
    reset_global();

    let guardrail_events = Arc::new(Mutex::new(Vec::<(String, Option<Json>)>::new()));
    let captured = guardrail_events.clone();
    register_subscriber(
        "guardrail-metadata",
        Arc::new(move |event| {
            if event.name().starts_with("policy-") {
                captured
                    .lock()
                    .unwrap()
                    .push((event.name().to_string(), event.metadata().cloned()));
            }
        }),
    )
    .unwrap();
    register_tool_conditional_execution_guardrail_with_metadata(
        "policy-versioned",
        0,
        Arc::new(|_, _| Box::pin(async { Ok(None) })),
        Some(json!({"policy.id": "refund-policy", "policy.version": "2026-12-01"})),
    )
    .unwrap();
    register_tool_conditional_execution_guardrail(
        "policy-plain",
        1,
        Arc::new(|_, _| Box::pin(async { Ok(None) })),
    )
    .unwrap();

    tokio::runtime::Runtime::new().unwrap().block_on(async {
        tool_call_execute(
            ToolCallExecuteParams::builder()
                .name("issue_refund")
                .args(json!({}))
                .func(Arc::new(|args| Box::pin(async move { Ok(args.into()) })))
                .metadata(json!({"caller": "support", "policy.version": "from-call"}))
                .build(),
        )
        .await
        .unwrap();
    });
    flush_subscribers().unwrap();
    assert!(deregister_subscriber("guardrail-metadata").unwrap());

    // The call's `policy.version` wins over the registration's value.
    let versioned = Some(json!({
        "caller": "support",
        "policy.id": "refund-policy",
        "policy.version": "from-call",
    }));
    let plain = Some(json!({"caller": "support", "policy.version": "from-call"}));
    assert_eq!(
        *guardrail_events.lock().unwrap(),
        vec![
            ("policy-versioned".to_string(), versioned.clone()),
            ("policy-versioned".to_string(), versioned),
            ("policy-plain".to_string(), plain.clone()),
            ("policy-plain".to_string(), plain),
        ]
    );
}

#[test]
fn tool_guardrail_registration_metadata_must_be_an_object_without_reserved_keys() {
    use crate::api::registry::register_tool_conditional_execution_guardrail_with_metadata;
    let _guard = lock_global_runtime();
    reset_global();

    let mut invalid = vec![
        (json!("refund-policy"), "JSON object".to_string()),
        (json!(["refund-policy"]), "JSON object".to_string()),
    ];
    // Status, error, and outcome keys Relay owns.
    for key in [
        "otel.status_code",
        "otel.status_description",
        "error.type",
        "exception.type",
        crate::api::event::GUARDRAIL_OUTCOME_METADATA_KEY,
    ] {
        invalid.push((json!({ key: "policy" }), format!("'{key}'")));
    }
    // Session identity keys exporters use for attribution, and the containers
    // the GenAI exporter also searches for them.
    for key in [
        "session_id",
        "user_id",
        "agent_kind",
        "conversation_id",
        "thread_id",
        "gen_ai.conversation.id",
        "usage",
        "request",
        "response",
    ] {
        invalid.push((
            json!({ key: {"policy.id": "refund-policy"} }),
            format!("'{key}'"),
        ));
    }
    for (metadata, expected) in invalid {
        let error = register_tool_conditional_execution_guardrail_with_metadata(
            "policy-invalid",
            0,
            Arc::new(|_, _| Box::pin(async { Ok(None) })),
            Some(metadata.clone()),
        )
        .unwrap_err();
        assert!(matches!(error, FlowError::InvalidArgument(_)), "{error}");
        assert!(error.to_string().contains(&expected), "{metadata}: {error}");
    }
    // Empty metadata and reserved key names inside other objects are allowed.
    for (name, metadata) in [
        ("policy-empty", json!({})),
        (
            "policy-nested",
            json!({"policy": {"error.type": "policy", "session_id": "s-1"}}),
        ),
    ] {
        register_tool_conditional_execution_guardrail_with_metadata(
            name,
            0,
            Arc::new(|_, _| Box::pin(async { Ok(None) })),
            Some(metadata),
        )
        .unwrap();
    }
}

#[test]
fn scope_local_tool_guardrail_registration_metadata_is_validated() {
    use crate::api::registry::scope_register_tool_conditional_execution_guardrail_with_metadata;
    use crate::api::runtime::{create_scope_stack, set_thread_scope_stack};
    use crate::api::scope::{PopScopeParams, PushScopeParams, ScopeType, pop_scope, push_scope};
    let _guard = lock_global_runtime();
    reset_global();
    set_thread_scope_stack(create_scope_stack());
    let scope = push_scope(
        PushScopeParams::builder()
            .name("request")
            .scope_type(ScopeType::Agent)
            .build(),
    )
    .unwrap();

    // A non-object value and one key from each reserved group.
    for (metadata, expected) in [
        (json!(["refund-policy"]), "JSON object"),
        (json!({"otel.status_code": "ERROR"}), "'otel.status_code'"),
        (json!({"session_id": "s-1"}), "'session_id'"),
        (json!({"usage": {"policy.id": "refund-policy"}}), "'usage'"),
    ] {
        let error = scope_register_tool_conditional_execution_guardrail_with_metadata(
            &scope.uuid,
            "policy-invalid",
            0,
            Arc::new(|_, _| Box::pin(async { Ok(None) })),
            Some(metadata.clone()),
        )
        .unwrap_err();
        assert!(matches!(error, FlowError::InvalidArgument(_)), "{error}");
        assert!(error.to_string().contains(expected), "{metadata}: {error}");
    }
    pop_scope(PopScopeParams::builder().handle_uuid(&scope.uuid).build()).unwrap();
}

#[test]
fn tool_guardrail_registration_checks_metadata_depth_before_its_shape() {
    use crate::api::registry::register_tool_conditional_execution_guardrail_with_metadata;
    use nemo_relay_types::{JSON_DEPTH_EXCEEDED, MAX_JSON_DEPTH};
    let _guard = lock_global_runtime();
    reset_global();

    // Just past the limit, so a wrong check order fails the assertion instead
    // of overflowing the stack when the value is dropped.
    let too_deep = (0..=MAX_JSON_DEPTH).fold(Json::Null, |value, _| json!([value]));
    // Cover both early returns: a non-object value and a reserved key.
    for metadata in [too_deep.clone(), json!({"error.type": too_deep})] {
        let error = register_tool_conditional_execution_guardrail_with_metadata(
            "policy-too-deep",
            0,
            Arc::new(|_, _| Box::pin(async { Ok(None) })),
            Some(metadata),
        )
        .unwrap_err();
        assert!(error.to_string().contains(JSON_DEPTH_EXCEEDED), "{error}");
    }
}

#[test]
fn rejected_tool_guardrail_replaces_non_object_call_metadata_on_its_end_event() {
    use crate::api::event::{GUARDRAIL_OUTCOME_METADATA_KEY, GUARDRAIL_OUTCOME_REJECTED};
    use crate::api::registry::register_tool_conditional_execution_guardrail_with_metadata;
    let _guard = lock_global_runtime();
    reset_global();

    let guardrail_metadata = Arc::new(Mutex::new(Vec::<Option<Json>>::new()));
    let captured = guardrail_metadata.clone();
    register_subscriber(
        "rejected-guardrail-call-payload",
        Arc::new(move |event| {
            if event.name() == "policy-labeled" {
                captured.lock().unwrap().push(event.metadata().cloned());
            }
        }),
    )
    .unwrap();
    register_tool_conditional_execution_guardrail_with_metadata(
        "policy-labeled",
        0,
        Arc::new(|_, _| Box::pin(async { Ok(Some("refund not allowed".to_string())) })),
        Some(json!({"policy.id": "refund-policy"})),
    )
    .unwrap();

    let error = tokio::runtime::Runtime::new()
        .unwrap()
        .block_on(tool_call_execute(
            ToolCallExecuteParams::builder()
                .name("issue_refund")
                .args(json!({}))
                .func(Arc::new(|_| panic!("rejected tool call executed")))
                .metadata(json!(["caller-payload"]))
                .build(),
        ))
        .unwrap_err();
    assert!(matches!(error, FlowError::GuardrailRejected(_)));
    flush_subscribers().unwrap();
    assert!(deregister_subscriber("rejected-guardrail-call-payload").unwrap());

    // The start keeps the caller's payload. The end needs an object for the
    // error status, so it carries only the runtime's status keys.
    assert_eq!(
        *guardrail_metadata.lock().unwrap(),
        vec![
            Some(json!(["caller-payload"])),
            Some(json!({
                "otel.status_code": "ERROR",
                "error.type": "guardrail_rejected",
                (GUARDRAIL_OUTCOME_METADATA_KEY): GUARDRAIL_OUTCOME_REJECTED,
            })),
        ]
    );
}

#[test]
fn tool_guardrail_registration_metadata_keeps_non_object_call_metadata() {
    use crate::api::registry::register_tool_conditional_execution_guardrail_with_metadata;
    let _guard = lock_global_runtime();

    let labels = json!({"policy.id": "refund-policy"});
    // Null call metadata counts as absent, so the labels apply. Other
    // non-object call metadata is the caller's payload and is kept unchanged.
    for (call_metadata, expected) in [
        (json!(null), labels.clone()),
        (json!(["caller-payload"]), json!(["caller-payload"])),
    ] {
        reset_global();
        let guardrail_metadata = Arc::new(Mutex::new(Vec::<Option<Json>>::new()));
        let captured = guardrail_metadata.clone();
        register_subscriber(
            "guardrail-call-payload",
            Arc::new(move |event| {
                if event.name() == "policy-labeled" {
                    captured.lock().unwrap().push(event.metadata().cloned());
                }
            }),
        )
        .unwrap();
        register_tool_conditional_execution_guardrail_with_metadata(
            "policy-labeled",
            0,
            Arc::new(|_, _| Box::pin(async { Ok(None) })),
            Some(labels.clone()),
        )
        .unwrap();

        tokio::runtime::Runtime::new().unwrap().block_on(async {
            tool_call_execute(
                ToolCallExecuteParams::builder()
                    .name("issue_refund")
                    .args(json!({}))
                    .func(Arc::new(|args| Box::pin(async move { Ok(args.into()) })))
                    .metadata(call_metadata.clone())
                    .build(),
            )
            .await
            .unwrap();
        });
        flush_subscribers().unwrap();
        assert!(deregister_subscriber("guardrail-call-payload").unwrap());

        // Start and end carry the same metadata.
        assert_eq!(
            *guardrail_metadata.lock().unwrap(),
            vec![Some(expected); 2],
            "call metadata {call_metadata}"
        );
    }
}

#[test]
fn tool_guardrail_rejection_and_failure_mark_guardrail_scope_end_as_error() {
    use crate::api::registry::register_tool_conditional_execution_guardrail;
    let _guard = lock_global_runtime();
    reset_global();

    let guardrail_ends = Arc::new(Mutex::new(Vec::<Option<Json>>::new()));
    let captured = guardrail_ends.clone();
    register_subscriber(
        "tool-guardrail-status",
        Arc::new(move |event| {
            if event.name() == "refund-policy" && event.scope_category() == Some(ScopeCategory::End)
            {
                captured.lock().unwrap().push(event.metadata().cloned());
            }
        }),
    )
    .unwrap();
    register_tool_conditional_execution_guardrail(
        "refund-policy",
        0,
        Arc::new(|_, args| {
            Box::pin(async move {
                match args["amount"].as_i64() {
                    Some(amount) => {
                        Ok((amount > 500).then(|| "refund exceeds the limit".to_string()))
                    }
                    None => Err(FlowError::application("amount missing", "PolicyError")),
                }
            })
        }),
    )
    .unwrap();

    tokio::runtime::Runtime::new().unwrap().block_on(async {
        for amount in [json!(100), json!(600), json!(null)] {
            let _ = tool_call_execute(
                ToolCallExecuteParams::builder()
                    .name("issue_refund")
                    .args(json!({"amount": amount}))
                    .func(Arc::new(|args| Box::pin(async move { Ok(args.into()) })))
                    .metadata(json!({"caller": "support"}))
                    .build(),
            )
            .await;
        }
    });
    flush_subscribers().unwrap();
    assert!(deregister_subscriber("tool-guardrail-status").unwrap());

    let ends = guardrail_ends.lock().unwrap();
    assert_eq!(ends.len(), 3);
    assert_eq!(ends[0], Some(json!({"caller": "support"})));
    // The rejection reason and callback error stay in the event data, where
    // scope-end sanitizers can redact them; exporters derive the status text.
    assert_eq!(
        ends[1],
        Some(json!({
            "caller": "support",
            "otel.status_code": "ERROR",
            "error.type": "guardrail_rejected",
            (GUARDRAIL_OUTCOME_METADATA_KEY): GUARDRAIL_OUTCOME_REJECTED,
        }))
    );
    assert_eq!(
        ends[2],
        Some(json!({
            "caller": "support",
            "otel.status_code": "ERROR",
            "error.type": "application_error",
            "exception.type": "PolicyError",
            (GUARDRAIL_OUTCOME_METADATA_KEY): GUARDRAIL_OUTCOME_FAILED,
        }))
    );
}

/// Register a tool guardrail that rejects positive amounts and fails otherwise,
/// then run one rejected and one failing call with `metadata`.
fn run_rejected_and_failing_tool_guardrail(metadata: Json) {
    use crate::api::registry::register_tool_conditional_execution_guardrail;
    register_tool_conditional_execution_guardrail(
        "refund-policy",
        0,
        Arc::new(|_, args| {
            Box::pin(async move {
                match args["amount"].as_i64() {
                    Some(_) => Ok(Some(
                        "refund for account 4111 exceeds the limit".to_string(),
                    )),
                    None => Err(FlowError::application(
                        "lookup failed for account 4111",
                        "PolicyError",
                    )),
                }
            })
        }),
    )
    .unwrap();
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        for amount in [json!(600), json!(null)] {
            let _ = tool_call_execute(
                ToolCallExecuteParams::builder()
                    .name("issue_refund")
                    .args(json!({"amount": amount}))
                    .func(Arc::new(|args| Box::pin(async move { Ok(args.into()) })))
                    .metadata(metadata.clone())
                    .build(),
            )
            .await;
        }
    });
}

/// Captured `(data, metadata)` of guardrail end events.
type GuardrailEnds = Arc<Mutex<Vec<(Option<Json>, Option<Json>)>>>;

/// Register `subscriber_name` to capture the data and metadata of every
/// `refund-policy` guardrail end event.
fn capture_guardrail_ends(subscriber_name: &str) -> GuardrailEnds {
    let ends = Arc::new(Mutex::new(Vec::new()));
    let captured = ends.clone();
    register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            if event.name() == "refund-policy" && event.scope_category() == Some(ScopeCategory::End)
            {
                captured
                    .lock()
                    .unwrap()
                    .push((event.data().cloned(), event.metadata().cloned()));
            }
        }),
    )
    .unwrap();
    ends
}

#[test]
fn tool_guardrail_error_status_preserves_caller_supplied_metadata() {
    let _guard = lock_global_runtime();
    reset_global();
    let ends = capture_guardrail_ends("tool-guardrail-collision");

    let caller = json!({
        "error.type": "caller_policy",
        "exception.type": "CallerError",
        "otel.status_code": "UNSET",
        "otel.status_description": "caller description",
    });
    run_rejected_and_failing_tool_guardrail(caller);
    flush_subscribers().unwrap();
    assert!(deregister_subscriber("tool-guardrail-collision").unwrap());

    let ends = ends.lock().unwrap();
    let metadata = ends.iter().map(|(_, m)| m.clone()).collect::<Vec<_>>();
    let expected = |outcome: &str| {
        Some(json!({
            "error.type": "caller_policy",
            "exception.type": "CallerError",
            "otel.status_code": "UNSET",
            "otel.status_description": "caller description",
            (GUARDRAIL_OUTCOME_METADATA_KEY): outcome,
        }))
    };
    assert_eq!(
        metadata,
        vec![
            expected(GUARDRAIL_OUTCOME_REJECTED),
            expected(GUARDRAIL_OUTCOME_FAILED)
        ]
    );
}

#[test]
fn tool_guardrail_outcome_cannot_be_forged_through_caller_metadata() {
    use crate::api::registry::register_tool_conditional_execution_guardrail;
    let _guard = lock_global_runtime();
    reset_global();
    let ends = capture_guardrail_ends("tool-guardrail-forgery");
    let start_metadata = Arc::new(Mutex::new(Vec::new()));
    let captured_starts = start_metadata.clone();
    register_subscriber(
        "tool-guardrail-forgery-starts",
        Arc::new(move |event| {
            if event.name() == "refund-policy"
                && event.scope_category() == Some(ScopeCategory::Start)
            {
                captured_starts
                    .lock()
                    .unwrap()
                    .push(event.metadata().cloned());
            }
        }),
    )
    .unwrap();
    let forged = json!({
        "otel.status_code": "ERROR",
        (GUARDRAIL_OUTCOME_METADATA_KEY): GUARDRAIL_OUTCOME_REJECTED,
    });
    // Allow positive amounts, fail on missing amounts, and never finish for
    // negative amounts so the call is cancelled.
    register_tool_conditional_execution_guardrail(
        "refund-policy",
        0,
        Arc::new(|_, args| {
            Box::pin(async move {
                match args["amount"].as_i64() {
                    Some(amount) if amount < 0 => std::future::pending().await,
                    Some(_) => Ok(None),
                    None => Err(FlowError::Internal("lookup failed".into())),
                }
            })
        }),
    )
    .unwrap();
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        for amount in [json!(100), json!(null), json!(-1)] {
            let call = tool_call_execute(
                ToolCallExecuteParams::builder()
                    .name("issue_refund")
                    .args(json!({"amount": amount}))
                    .func(Arc::new(|args| Box::pin(async move { Ok(args.into()) })))
                    .metadata(forged.clone())
                    .build(),
            );
            // Dropping the timed-out call cancels the pending guardrail.
            let _ = tokio::time::timeout(std::time::Duration::from_millis(50), call).await;
        }
    });
    flush_subscribers().unwrap();
    assert!(deregister_subscriber("tool-guardrail-forgery").unwrap());
    assert!(deregister_subscriber("tool-guardrail-forgery-starts").unwrap());

    // Start events never carry the forged outcome.
    assert_eq!(
        *start_metadata.lock().unwrap(),
        vec![Some(json!({"otel.status_code": "ERROR"})); 3]
    );

    let ends = ends.lock().unwrap();
    let metadata = ends.iter().map(|(_, m)| m.clone()).collect::<Vec<_>>();
    assert_eq!(
        metadata,
        vec![
            // Allowed: the forged outcome is removed.
            Some(json!({"otel.status_code": "ERROR"})),
            // Failed: the runtime outcome replaces the forged one.
            Some(json!({
                "otel.status_code": "ERROR",
                "error.type": "internal_error",
                (GUARDRAIL_OUTCOME_METADATA_KEY): GUARDRAIL_OUTCOME_FAILED,
            })),
            // Cancelled: the forged outcome is removed.
            Some(json!({"otel.status_code": "ERROR"})),
        ]
    );
    assert_eq!(ends[2].0.as_ref().unwrap()["cancelled"], json!(true));
}

#[test]
fn tool_guardrail_reason_and_error_text_stay_redactable_by_scope_end_sanitizers() {
    use crate::api::registry::register_scope_sanitize_end_guardrail;
    let _guard = lock_global_runtime();
    reset_global();
    let ends = capture_guardrail_ends("tool-guardrail-redaction");
    register_scope_sanitize_end_guardrail(
        "redact-all-data",
        0,
        Arc::new(|_, mut fields| {
            fields.data = Some(json!({"redacted": true}));
            Box::pin(async move { Ok(fields) })
        }),
    )
    .unwrap();

    run_rejected_and_failing_tool_guardrail(json!({"caller": "support"}));
    flush_subscribers().unwrap();
    assert!(deregister_subscriber("tool-guardrail-redaction").unwrap());

    let ends = ends.lock().unwrap();
    assert_eq!(ends.len(), 2);
    for (data, metadata) in ends.iter() {
        assert_eq!(data, &Some(json!({"redacted": true})));
        let metadata = metadata.as_ref().expect("guardrail end metadata");
        assert_eq!(metadata["otel.status_code"], "ERROR");
        assert!(
            !metadata.to_string().contains("4111"),
            "sensitive guardrail text leaked into metadata: {metadata}"
        );
    }
}

/// Check stage order, result annotations, and lifecycle events for all tool option combinations.
#[test]
fn execution_options_select_stages_and_preserve_results_and_lifecycle() {
    use crate::api::execution::ExecutionOptions;
    use crate::api::registry::{
        register_tool_conditional_execution_guardrail, register_tool_execution_intercept,
        register_tool_request_intercept,
    };
    use crate::api::tool::ToolExecutionResult;

    let _guard = lock_global_runtime();
    reset_global();
    let stages = Arc::new(Mutex::new(Vec::new()));
    let seen = stages.clone();
    register_tool_conditional_execution_guardrail(
        "options-check",
        0,
        Arc::new(move |_, args| {
            let seen = seen.clone();
            Box::pin(async move {
                assert_eq!(args, json!({"original": true}));
                seen.lock().unwrap().push("conditional");
                Ok(None)
            })
        }),
    )
    .unwrap();
    let seen = stages.clone();
    register_tool_request_intercept(
        "options-request",
        0,
        false,
        Arc::new(move |_, _| {
            let seen = seen.clone();
            Box::pin(async move {
                seen.lock().unwrap().push("request");
                Ok(json!({"rewritten": true}))
            })
        }),
    )
    .unwrap();
    let seen = stages.clone();
    register_tool_execution_intercept(
        "options-execution",
        0,
        Arc::new(move |context, next| {
            let seen = seen.clone();
            Box::pin(async move {
                seen.lock().unwrap().push("execution");
                Ok(next(context.args().clone()).await?.into())
            })
        }),
    )
    .unwrap();
    let events = Arc::new(Mutex::new(Vec::new()));
    let captured = events.clone();
    register_subscriber(
        "options-events",
        Arc::new(move |event| {
            if event.name() == "options-tool" {
                captured.lock().unwrap().push(event.scope_category());
            }
        }),
    )
    .unwrap();
    let runtime = tokio::runtime::Runtime::new().unwrap();
    runtime.block_on(async {
        for mask in 0..8 {
            let options = ExecutionOptions {
                conditional_execution: mask & 1 == 0,
                request_intercepts: mask & 2 == 0,
                execution_intercepts: mask & 4 == 0,
            };
            stages.lock().unwrap().clear();
            events.lock().unwrap().clear();
            let seen = stages.clone();
            let result = tool_call_execute(
                ToolCallExecuteParams::builder()
                    .name("options-tool")
                    .args(json!({"original": true}))
                    .execution_options(options)
                    .func(Arc::new(move |args| {
                        let seen = seen.clone();
                        Box::pin(async move {
                            tokio::task::yield_now().await;
                            seen.lock().unwrap().push("callback");
                            Ok(ToolExecutionResult::new(args)
                                .with_annotation(json!({"opaque": true})))
                        })
                    }))
                    .build(),
            )
            .await
            .unwrap();
            assert_eq!(
                result.result,
                if options.request_intercepts {
                    json!({"rewritten": true})
                } else {
                    json!({"original": true})
                }
            );
            assert_eq!(result.annotation, Some(json!({"opaque": true})));
            let mut expected = vec![];
            if options.conditional_execution {
                expected.push("conditional");
            }
            if options.request_intercepts {
                expected.push("request");
            }
            if options.execution_intercepts {
                expected.push("execution");
            }
            expected.push("callback");
            assert_eq!(*stages.lock().unwrap(), expected);
            flush_subscribers().unwrap();
            assert_eq!(
                *events.lock().unwrap(),
                vec![Some(ScopeCategory::Start), Some(ScopeCategory::End)]
            );
        }
    });
    reset_global();
}

#[test]
fn execution_context_mutated_deep_rejection_survives_and_recovers() {
    use crate::api::registry::register_tool_execution_intercept;
    use nemo_relay_types::api::tool::ApplicationExecutionContext;
    use std::sync::atomic::{AtomicUsize, Ordering};
    const CHILD: &str = "NEMO_RELAY_MUTATED_CONTEXT_DROP_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let test_name = std::thread::current().name().unwrap().to_owned();
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", &test_name, "--nocapture"])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "child failed: {}\n{}",
            String::from_utf8_lossy(&output.stdout),
            String::from_utf8_lossy(&output.stderr)
        );
        return;
    }
    let _guard = lock_global_runtime();
    reset_global();
    let calls = Arc::new(AtomicUsize::new(0));
    let intercepted = calls.clone();
    register_tool_execution_intercept(
        "deep-context-refusal",
        0,
        Arc::new(move |context, next| {
            intercepted.fetch_add(1, Ordering::SeqCst);
            Box::pin(async move { Ok(next(context.args().clone()).await?.into()) })
        }),
    )
    .unwrap();
    let mut nested = Json::Null;
    for _ in 0..262_144 {
        nested = Json::Array(vec![nested]);
    }
    let mut context = ApplicationExecutionContext::default();
    context.data = Some([("value".into(), nested)].into());
    tokio::runtime::Builder::new_current_thread().enable_all().build().unwrap().block_on(async {
        let outcome = tool_call_execute(ToolCallExecuteParams::builder()
            .name("invalid-deep-context").args(Json::Null).execution_context(context)
            .func(Arc::new(|_| Box::pin(async { panic!("rejected context reached tool") })))
            .build()).await;
        assert!(matches!(outcome, Err(FlowError::InvalidArgument(ref message)) if message.contains("64 container levels")));
        assert_eq!(calls.load(Ordering::SeqCst), 0);
        let tool_calls = Arc::new(AtomicUsize::new(0));
        let executed = tool_calls.clone();
        let result = tool_call_execute(ToolCallExecuteParams::builder()
            .name("valid-after-refusal").args(json!({"recovered": true}))
            .execution_context(json!({"data": {}}).try_into().unwrap())
            .func(Arc::new(move |_| {
                    executed.fetch_add(1, Ordering::SeqCst);
                    Box::pin(async move { Ok(json!({"executed": true}).into()) })
                }))
            .build()).await.unwrap();
        assert_eq!(result.result, json!({"executed": true}));
        assert_eq!(tool_calls.load(Ordering::SeqCst), 1);
        assert_eq!(calls.load(Ordering::SeqCst), 1);
    });
}

fn nested(levels: usize) -> Json {
    (1..levels).fold(json!({"leaf": 1}), |value, _| json!({"n": value}))
}

async fn execute_nested(args: Json, result: Json) -> crate::error::Result<Json> {
    tool_call_execute(
        ToolCallExecuteParams::builder()
            .name("nested-tool")
            .args(args)
            .func(Arc::new(move |_| {
                let result = result.clone();
                Box::pin(async move { Ok(result.into()) })
            }))
            .build(),
    )
    .await
    .map(|execution| execution.result)
}

#[test]
fn managed_execution_rejects_json_past_the_nesting_limit() {
    use nemo_relay_types::{JSON_DEPTH_EXCEEDED, MAX_JSON_DEPTH};
    let _guard = lock_global_runtime();
    reset_global();
    let categories = Arc::new(Mutex::new(Vec::new()));
    let captured = categories.clone();
    register_subscriber(
        "nested-events",
        Arc::new(move |event| captured.lock().unwrap().push(event.scope_category())),
    )
    .unwrap();
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let at_limit = nested(MAX_JSON_DEPTH);
        assert_eq!(
            execute_nested(at_limit.clone(), at_limit.clone())
                .await
                .unwrap(),
            at_limit
        );
        flush_subscribers().unwrap();
        categories.lock().unwrap().clear();

        let past_limit = nested(MAX_JSON_DEPTH + 1);
        let rejected_args = execute_nested(past_limit.clone(), json!(null)).await;
        assert!(
            matches!(rejected_args, Err(FlowError::InvalidArgument(ref message)) if message == JSON_DEPTH_EXCEEDED)
        );
        flush_subscribers().unwrap();
        assert!(categories.lock().unwrap().is_empty());

        let rejected_result = execute_nested(json!({}), past_limit).await;
        assert!(
            matches!(rejected_result, Err(FlowError::InvalidArgument(ref message)) if message == JSON_DEPTH_EXCEEDED)
        );
        flush_subscribers().unwrap();
        assert_eq!(
            *categories.lock().unwrap(),
            vec![Some(ScopeCategory::Start), Some(ScopeCategory::End)]
        );
    });
    deregister_subscriber("nested-events").unwrap();
    reset_global();
}

#[test]
fn execution_intercept_cannot_forward_json_past_the_nesting_limit() {
    use crate::api::registry::register_tool_execution_intercept;
    use nemo_relay_types::{JSON_DEPTH_EXCEEDED, MAX_JSON_DEPTH};
    use std::sync::atomic::{AtomicUsize, Ordering};
    let _guard = lock_global_runtime();
    reset_global();
    register_tool_execution_intercept(
        "nested-forward",
        0,
        Arc::new(|_context, next| {
            Box::pin(async move { Ok(next(nested(MAX_JSON_DEPTH + 1)).await?.into()) })
        }),
    )
    .unwrap();
    let calls = Arc::new(AtomicUsize::new(0));
    let executed = calls.clone();
    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let outcome = tool_call_execute(
            ToolCallExecuteParams::builder()
                .name("nested-forward-tool")
                .args(json!({}))
                .func(Arc::new(move |args| {
                    executed.fetch_add(1, Ordering::SeqCst);
                    Box::pin(async move { Ok(args.into()) })
                }))
                .build(),
        )
        .await;
        assert!(
            matches!(outcome, Err(FlowError::InvalidArgument(ref message)) if message == JSON_DEPTH_EXCEEDED)
        );
    });
    assert_eq!(calls.load(Ordering::SeqCst), 0);
    reset_global();
}
