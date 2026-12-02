// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::json;

use super::*;
use crate::api::event::PendingMarkSpec;

fn nested(levels: usize) -> Json {
    (1..levels).fold(json!({"leaf": 1}), |value, level| {
        if level % 2 == 0 {
            json!({"n": value})
        } else {
            json!([0, value])
        }
    })
}

fn assert_rejected(result: Result<()>) {
    match result {
        Err(FlowError::InvalidArgument(message)) => assert_eq!(message, JSON_DEPTH_EXCEEDED),
        other => panic!("expected a nesting depth error, got {other:?}"),
    }
}

#[test]
fn accepts_values_at_the_nesting_limit() {
    validate_json_depth([&nested(MAX_JSON_DEPTH), &json!("scalar")]).unwrap();
}

#[test]
fn rejects_values_past_the_nesting_limit() {
    assert_rejected(validate_json_depth([
        &json!({"shallow": true}),
        &nested(MAX_JSON_DEPTH + 1),
    ]));
}

#[test]
fn llm_request_headers_count_as_one_level() {
    let request = |content, header| LlmRequest {
        headers: [("x-nested".to_owned(), header)].into_iter().collect(),
        content,
    };
    request(nested(MAX_JSON_DEPTH), nested(MAX_JSON_DEPTH - 1))
        .validate_json_depth()
        .unwrap();
    assert_rejected(request(json!({}), nested(MAX_JSON_DEPTH)).validate_json_depth());
    assert_rejected(request(nested(MAX_JSON_DEPTH + 1), json!("value")).validate_json_depth());
}

#[test]
fn tool_results_check_result_and_annotation() {
    ToolExecutionResult::annotated(nested(MAX_JSON_DEPTH), nested(MAX_JSON_DEPTH))
        .enforce_json_depth()
        .unwrap();
    assert_rejected(ToolExecutionResult::new(nested(MAX_JSON_DEPTH + 1)).enforce_json_depth());
    assert_rejected(
        ToolExecutionResult::annotated(json!(1), nested(MAX_JSON_DEPTH + 1)).enforce_json_depth(),
    );
}

#[test]
fn intercept_outcomes_check_pending_mark_values() {
    let mark = |data, metadata| {
        PendingMarkSpec::builder()
            .name("nested-mark")
            .data(data)
            .metadata(metadata)
            .build()
    };
    let mut tool = ToolExecutionInterceptOutcome::new(json!(1));
    tool.pending_marks = vec![mark(nested(MAX_JSON_DEPTH), nested(MAX_JSON_DEPTH))];
    tool.enforce_json_depth().unwrap();
    tool.pending_marks = vec![mark(nested(MAX_JSON_DEPTH + 1), json!({}))];
    assert_rejected(tool.enforce_json_depth());

    let mut llm = LlmRequestInterceptOutcome::new(
        LlmRequest {
            headers: serde_json::Map::new(),
            content: json!({}),
        },
        None,
    );
    llm.enforce_json_depth().unwrap();
    llm.pending_marks = vec![mark(json!({}), nested(MAX_JSON_DEPTH + 1))];
    assert_rejected(llm.enforce_json_depth());
}

#[test]
fn wide_values_count_levels_not_siblings() {
    let wide = Json::Array(vec![nested(MAX_JSON_DEPTH - 1); 64]);
    validate_json_depth([&wide]).unwrap();
    assert_rejected(validate_json_depth([&Json::Array(vec![
        json!(1),
        nested(MAX_JSON_DEPTH),
    ])]));
}

#[test]
fn enforcement_empties_rejected_values_without_recursion() {
    let very_deep = || (0..500_000).fold(json!(null), |value, _| Json::Array(vec![value]));
    let mut shallow = json!({"kept": true});
    let mut deep = very_deep();
    assert_rejected(enforce_json_depth([&mut shallow, &mut deep]));
    assert!(shallow.is_null() && deep.is_null());

    let mut request = LlmRequest {
        headers: [("x-nested".to_owned(), very_deep())].into_iter().collect(),
        content: very_deep(),
    };
    assert_rejected(request.enforce_json_depth());
    assert!(request.content.is_null() && request.headers.values().all(Json::is_null));

    let mut outcome = ToolExecutionInterceptOutcome::new(very_deep());
    outcome.pending_marks = vec![
        PendingMarkSpec::builder()
            .name("nested-mark")
            .data(very_deep())
            .build(),
    ];
    assert_rejected(outcome.enforce_json_depth());
    assert!(outcome.result.is_null() && outcome.pending_marks[0].data == Some(Json::Null));
}

#[test]
fn pending_mark_profiles_are_checked_and_emptied() {
    use crate::api::event::CategoryProfile;
    let profiled = |profile: CategoryProfile| {
        vec![
            PendingMarkSpec::builder()
                .name("profiled-mark")
                .category_profile(profile)
                .build(),
        ]
    };
    let annotated = |annotation: Json| CategoryProfile {
        tool_result_annotation: Some(annotation),
        ..CategoryProfile::default()
    };
    let extra = |value: Json| CategoryProfile {
        extra: [("nested".to_owned(), value)].into_iter().collect(),
        ..CategoryProfile::default()
    };
    let very_deep = || (0..500_000).fold(json!(null), |value, _| Json::Array(vec![value]));
    let request = || LlmRequest {
        headers: serde_json::Map::new(),
        content: json!({}),
    };

    for profile in [annotated, extra] {
        let mut tool = ToolExecutionInterceptOutcome::new(json!(1));
        tool.pending_marks = profiled(profile(nested(MAX_JSON_DEPTH)));
        tool.enforce_json_depth().unwrap();
        tool.pending_marks = profiled(profile(nested(MAX_JSON_DEPTH + 1)));
        assert_rejected(tool.enforce_json_depth());
        tool.pending_marks = profiled(profile(very_deep()));
        assert_rejected(tool.enforce_json_depth());

        let mut llm = LlmRequestInterceptOutcome::new(request(), None);
        llm.pending_marks = profiled(profile(nested(MAX_JSON_DEPTH)));
        llm.enforce_json_depth().unwrap();
        llm.pending_marks = profiled(profile(nested(MAX_JSON_DEPTH + 1)));
        assert_rejected(llm.enforce_json_depth());
        llm.pending_marks = profiled(profile(very_deep()));
        assert_rejected(llm.enforce_json_depth());
    }
}

#[test]
fn category_profiles_check_typed_annotations() {
    use crate::api::event::CategoryProfile;
    use crate::codec::request::{AnnotatedLlmRequest, ContentPart, Message, MessageContent};
    use crate::codec::response::{AnnotatedLlmResponse, ResponseToolCall};
    use std::sync::Arc;
    let request = |value: Json| CategoryProfile {
        annotated_request: Some(Arc::new(AnnotatedLlmRequest {
            messages: vec![Message::User {
                content: MessageContent::Parts(vec![ContentPart::ToolUse {
                    id: "call".into(),
                    name: "tool".into(),
                    input: value,
                    extra: serde_json::Map::new(),
                }]),
                name: None,
            }],
            ..AnnotatedLlmRequest::default()
        })),
        ..CategoryProfile::default()
    };
    let response = |arguments: Json, extra: Json| CategoryProfile {
        annotated_response: Some(Arc::new(AnnotatedLlmResponse {
            tool_calls: Some(vec![ResponseToolCall {
                id: "call".into(),
                name: "tool".into(),
                arguments,
            }]),
            extra: [("nested".to_owned(), extra)].into_iter().collect(),
            ..AnnotatedLlmResponse::default()
        })),
        ..CategoryProfile::default()
    };
    let very_deep = || (0..500_000).fold(json!(null), |value, _| Json::Array(vec![value]));

    request(nested(MAX_JSON_DEPTH))
        .enforce_json_depth(None)
        .unwrap();
    response(nested(MAX_JSON_DEPTH), nested(MAX_JSON_DEPTH))
        .enforce_json_depth(None)
        .unwrap();
    for mut profile in [
        request(nested(MAX_JSON_DEPTH + 1)),
        response(nested(MAX_JSON_DEPTH + 1), json!({})),
        response(json!({}), nested(MAX_JSON_DEPTH + 1)),
        request(very_deep()),
        response(very_deep(), very_deep()),
    ] {
        assert_rejected(profile.enforce_json_depth(None));
    }

    let mut unchanged = response(json!({}), nested(MAX_JSON_DEPTH + 1));
    let accepted = unchanged.clone();
    unchanged.enforce_json_depth(Some(&accepted)).unwrap();
    assert_eq!(unchanged, accepted);
}

#[test]
fn rejection_releases_annotations_shared_between_marks() {
    use crate::api::event::CategoryProfile;
    use crate::codec::response::AnnotatedLlmResponse;
    use std::sync::Arc;
    for levels in [MAX_JSON_DEPTH + 1, 500_000] {
        let deep = (0..levels).fold(json!(null), |value, _| Json::Array(vec![value]));
        let shared = Arc::new(AnnotatedLlmResponse {
            extra: [("nested".to_owned(), deep)].into_iter().collect(),
            ..AnnotatedLlmResponse::default()
        });
        let mark = || {
            PendingMarkSpec::builder()
                .name("shared-annotation")
                .category_profile(CategoryProfile {
                    annotated_response: Some(Arc::clone(&shared)),
                    ..CategoryProfile::default()
                })
                .build()
        };
        let mut outcome = ToolExecutionInterceptOutcome::new(json!(1));
        outcome.pending_marks = vec![mark(), mark()];
        drop(shared);

        assert_rejected(outcome.enforce_json_depth());

        for mark in &outcome.pending_marks {
            let profile = mark.category_profile.as_ref().unwrap();
            assert_eq!(
                profile.annotated_response.as_deref(),
                Some(&AnnotatedLlmResponse::default())
            );
        }
    }
}

#[test]
fn request_intercept_outcomes_check_annotated_requests() {
    use crate::codec::request::AnnotatedLlmRequest;
    let annotation = |value: Json| AnnotatedLlmRequest {
        extra: [("nested".to_owned(), value)].into_iter().collect(),
        ..AnnotatedLlmRequest::default()
    };
    let outcome = |content: Json, nested_extra: Json| {
        LlmRequestInterceptOutcome::new(
            LlmRequest {
                headers: serde_json::Map::new(),
                content,
            },
            Some(annotation(nested_extra)),
        )
    };
    let very_deep = || (0..500_000).fold(json!(null), |value, _| Json::Array(vec![value]));
    let drained = |outcome: &LlmRequestInterceptOutcome| {
        outcome.annotated_request.as_ref().unwrap().extra["nested"].is_null()
    };

    outcome(json!({}), nested(MAX_JSON_DEPTH))
        .enforce_json_depth()
        .unwrap();

    let mut annotation_only = outcome(json!({}), nested(MAX_JSON_DEPTH + 1));
    assert_rejected(annotation_only.enforce_json_depth());
    assert!(drained(&annotation_only));

    let mut request_rejected = outcome(nested(MAX_JSON_DEPTH + 1), very_deep());
    assert_rejected(request_rejected.enforce_json_depth());
    assert!(request_rejected.request.content.is_null() && drained(&request_rejected));
}
