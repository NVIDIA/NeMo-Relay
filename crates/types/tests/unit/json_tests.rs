// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use serde_json::json;

use super::*;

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
