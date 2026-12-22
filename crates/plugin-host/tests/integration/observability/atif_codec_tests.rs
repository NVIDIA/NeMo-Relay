// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Core provider-codec normalization through ATIF.

use super::*;
use crate::test_support::pricing_test_mutex;
use nemo_relay_codecs::openai_chat::OpenAIChatCodec;
use nemo_relay_codecs::openai_responses::OpenAIResponsesCodec;
use nemo_relay_model_pricing::{
    PricingCatalog, PricingResolver, reset_active_pricing_resolver, set_active_pricing_resolver,
};
use nemo_relay_runtime::api::event::{
    BaseEvent, CategoryProfile, Event, EventCategory, MarkEvent, ScopeCategory, ScopeEvent,
    llm_attributes_to_strings, scope_attributes_to_strings, tool_attributes_to_strings,
};
use nemo_relay_runtime::api::llm::{LlmAttributes, LlmRequest};
use nemo_relay_runtime::api::scope::{HandleAttributes, ScopeAttributes, ScopeType};
use nemo_relay_runtime::api::tool::ToolAttributes;
use nemo_relay_types::codec::request::{AnnotatedLlmRequest, ContentPart, Message, MessageContent};
use nemo_relay_types::codec::response::{AnnotatedLlmResponse, CostEstimate, CostSource, Usage};
use nemo_relay_types::codec::traits::{LlmCodec, LlmResponseCodec};
use serde_json::json;
use std::collections::HashSet;
use std::sync::Arc;

#[derive(Debug, Clone, Copy)]
enum EventType {
    Start,
    End,
}

struct TestEventBuilder {
    uuid: Uuid,
    event_type: EventType,
    parent_uuid: Option<Uuid>,
    name: String,
    data: Option<serde_json::Value>,
    metadata: Option<serde_json::Value>,
    attributes: Option<HandleAttributes>,
    scope_type: Option<ScopeType>,
    input: Option<serde_json::Value>,
    output: Option<serde_json::Value>,
    model_name: Option<String>,
    tool_call_id: Option<String>,
    annotated_request: Option<Arc<AnnotatedLlmRequest>>,
    annotated_response: Option<Arc<AnnotatedLlmResponse>>,
}

impl TestEventBuilder {
    fn name(mut self, name: impl Into<String>) -> Self {
        self.name = name.into();
        self
    }

    fn scope_type(mut self, scope_type: ScopeType) -> Self {
        self.scope_type = Some(scope_type);
        self
    }

    fn input(mut self, input: serde_json::Value) -> Self {
        self.input = Some(input);
        self
    }

    fn output(mut self, output: serde_json::Value) -> Self {
        self.output = Some(output);
        self
    }

    fn model_name(mut self, model_name: impl Into<String>) -> Self {
        self.model_name = Some(model_name.into());
        self
    }

    fn annotated_request(mut self, annotated: AnnotatedLlmRequest) -> Self {
        self.annotated_request = Some(Arc::new(annotated));
        self
    }

    fn build(self) -> Event {
        match (self.event_type, self.scope_type) {
            (EventType::Start, Some(ScopeType::Tool)) => Event::Scope(ScopeEvent::new(
                BaseEvent::builder()
                    .parent_uuid_opt(self.parent_uuid)
                    .uuid(self.uuid)
                    .name(&(self.name))
                    .data_opt(self.input.or(self.data))
                    .metadata_opt(self.metadata)
                    .build(),
                ScopeCategory::Start,
                tool_attributes_to_strings(match self.attributes {
                    Some(HandleAttributes::Tool(attributes)) => attributes,
                    _ => ToolAttributes::empty(),
                }),
                EventCategory::tool(),
                Some(
                    CategoryProfile::builder()
                        .tool_call_id_opt(self.tool_call_id)
                        .build(),
                ),
            )),
            (EventType::End, Some(ScopeType::Tool)) => Event::Scope(ScopeEvent::new(
                BaseEvent::builder()
                    .parent_uuid_opt(self.parent_uuid)
                    .uuid(self.uuid)
                    .name(&(self.name))
                    .data_opt(self.output.or(self.data))
                    .metadata_opt(self.metadata)
                    .build(),
                ScopeCategory::End,
                tool_attributes_to_strings(match self.attributes {
                    Some(HandleAttributes::Tool(attributes)) => attributes,
                    _ => ToolAttributes::empty(),
                }),
                EventCategory::tool(),
                Some(
                    CategoryProfile::builder()
                        .tool_call_id_opt(self.tool_call_id)
                        .build(),
                ),
            )),
            (EventType::Start, Some(ScopeType::Llm)) => Event::Scope(ScopeEvent::new(
                BaseEvent::builder()
                    .parent_uuid_opt(self.parent_uuid)
                    .uuid(self.uuid)
                    .name(&(self.name))
                    .data_opt(self.input.or(self.data))
                    .metadata_opt(self.metadata)
                    .build(),
                ScopeCategory::Start,
                llm_attributes_to_strings(match self.attributes {
                    Some(HandleAttributes::Llm(attributes)) => attributes,
                    _ => LlmAttributes::empty(),
                }),
                EventCategory::llm(),
                Some(
                    CategoryProfile::builder()
                        .model_name_opt(self.model_name)
                        .annotated_request_opt(self.annotated_request)
                        .build(),
                ),
            )),
            (EventType::End, Some(ScopeType::Llm)) => Event::Scope(ScopeEvent::new(
                BaseEvent::builder()
                    .parent_uuid_opt(self.parent_uuid)
                    .uuid(self.uuid)
                    .name(&(self.name))
                    .data_opt(self.output.or(self.data))
                    .metadata_opt(self.metadata)
                    .build(),
                ScopeCategory::End,
                llm_attributes_to_strings(match self.attributes {
                    Some(HandleAttributes::Llm(attributes)) => attributes,
                    _ => LlmAttributes::empty(),
                }),
                EventCategory::llm(),
                Some(
                    CategoryProfile::builder()
                        .model_name_opt(self.model_name)
                        .annotated_response_opt(self.annotated_response)
                        .build(),
                ),
            )),
            (EventType::Start, Some(scope_type)) => Event::Scope(ScopeEvent::new(
                BaseEvent::builder()
                    .parent_uuid_opt(self.parent_uuid)
                    .uuid(self.uuid)
                    .name(&(self.name))
                    .data_opt(self.input.or(self.data))
                    .metadata_opt(self.metadata)
                    .build(),
                ScopeCategory::Start,
                scope_attributes_to_strings(match self.attributes {
                    Some(HandleAttributes::Scope(attributes)) => attributes,
                    _ => ScopeAttributes::empty(),
                }),
                EventCategory::from(scope_type),
                None,
            )),
            (EventType::End, Some(scope_type)) => Event::Scope(ScopeEvent::new(
                BaseEvent::builder()
                    .parent_uuid_opt(self.parent_uuid)
                    .uuid(self.uuid)
                    .name(&(self.name))
                    .data_opt(self.output.or(self.data))
                    .metadata_opt(self.metadata)
                    .build(),
                ScopeCategory::End,
                scope_attributes_to_strings(match self.attributes {
                    Some(HandleAttributes::Scope(attributes)) => attributes,
                    _ => ScopeAttributes::empty(),
                }),
                EventCategory::from(scope_type),
                None,
            )),
            (event_type, None) => panic!("missing scope_type for {event_type:?} event"),
        }
    }
}

fn event_builder(uuid: Uuid, event_type: EventType) -> TestEventBuilder {
    TestEventBuilder {
        uuid,
        event_type,
        parent_uuid: None,
        name: String::new(),
        data: None,
        metadata: None,
        attributes: None,
        scope_type: None,
        input: None,
        output: None,
        model_name: None,
        tool_call_id: None,
        annotated_request: None,
        annotated_response: None,
    }
}

fn make_agent_info() -> AtifAgentInfo {
    AtifAgentInfo {
        name: "test-agent".to_string(),
        version: "1.0.0".to_string(),
        model_name: None,
        tool_definitions: None,
        extra: None,
    }
}

fn assert_atif_v17_shape(trajectory: &AtifTrajectory) {
    assert_eq!(trajectory.schema_version, ATIF_SCHEMA_VERSION);
    assert!(!trajectory.session_id.is_empty());
    let embedded_child_ids: HashSet<&str> = trajectory
        .subagent_trajectories
        .as_deref()
        .unwrap_or_default()
        .iter()
        .filter_map(|child| child.trajectory_id.as_deref())
        .collect();

    for (index, step) in trajectory.steps.iter().enumerate() {
        assert_atif_step_shape(step, index);
        let step_tool_call_ids = assert_atif_step_tool_calls(step);
        assert_atif_step_observation_refs(
            step,
            &step_tool_call_ids,
            &embedded_child_ids,
            trajectory.subagent_trajectories.is_some(),
        );
    }

    for child in trajectory
        .subagent_trajectories
        .as_deref()
        .unwrap_or_default()
    {
        assert_atif_v17_shape(child);
    }
}

fn assert_atif_step_shape(step: &AtifStep, index: usize) {
    assert_eq!(step.step_id, index + 1);
    assert!(
        matches!(step.source.as_str(), "system" | "user" | "agent"),
        "invalid source {}",
        step.source
    );
    assert_atif_message_value(&step.message);
    if let Some(llm_call_count) = step.llm_call_count {
        assert_eq!(step.source, "agent");
        if llm_call_count == 0 {
            assert!(step.metrics.is_none());
            assert!(step.reasoning_content.is_none());
        }
    }
}

fn assert_atif_step_tool_calls(step: &AtifStep) -> HashSet<&str> {
    step.tool_calls
        .as_deref()
        .unwrap_or_default()
        .iter()
        .map(|tool_call| {
            assert!(!tool_call.tool_call_id.is_empty());
            assert!(!tool_call.function_name.is_empty());
            assert!(tool_call.arguments.is_object());
            tool_call.tool_call_id.as_str()
        })
        .collect()
}

fn assert_atif_step_observation_refs(
    step: &AtifStep,
    step_tool_call_ids: &HashSet<&str>,
    embedded_child_ids: &HashSet<&str>,
    has_embedded_children: bool,
) {
    let Some(observation) = &step.observation else {
        return;
    };
    for result in &observation.results {
        assert_atif_observation_result_refs(
            result,
            step_tool_call_ids,
            embedded_child_ids,
            has_embedded_children,
        );
    }
}

fn assert_atif_observation_result_refs(
    result: &AtifObservationResult,
    step_tool_call_ids: &HashSet<&str>,
    embedded_child_ids: &HashSet<&str>,
    has_embedded_children: bool,
) {
    if let Some(content) = &result.content {
        assert_atif_observation_content_value(content);
    }
    if let Some(source_call_id) = result.source_call_id.as_deref() {
        assert!(
            step_tool_call_ids.contains(source_call_id),
            "unmatched source_call_id {source_call_id}"
        );
    }
    assert_atif_subagent_refs(result, embedded_child_ids, has_embedded_children);
}

fn assert_atif_subagent_refs(
    result: &AtifObservationResult,
    embedded_child_ids: &HashSet<&str>,
    has_embedded_children: bool,
) {
    for reference in result
        .subagent_trajectory_ref
        .as_deref()
        .unwrap_or_default()
    {
        if let Some(trajectory_id) = reference.trajectory_id.as_deref()
            && has_embedded_children
        {
            assert!(
                embedded_child_ids.contains(trajectory_id),
                "unresolved embedded subagent reference {trajectory_id}"
            );
        }
    }
}

fn assert_atif_message_value(value: &serde_json::Value) {
    if value.is_string() {
        return;
    }
    if let Some(parts) = value.as_array()
        && parts.iter().all(is_atif_content_part)
    {
        return;
    }
    panic!("ATIF message/content must be a string or content-part array: {value}");
}

fn assert_atif_observation_content_value(value: &serde_json::Value) {
    if value.is_string() {
        return;
    }
    if let Some(parts) = value.as_array()
        && parts.iter().all(is_atif_content_part)
    {
        return;
    }
    panic!("ATIF observation content must be a string or content-part array: {value}");
}

fn is_atif_content_part(part: &serde_json::Value) -> bool {
    let Some(object) = part.as_object() else {
        return false;
    };
    match object.get("type").and_then(serde_json::Value::as_str) {
        Some("text") => object.len() == 2 && object.get("text").is_some_and(Json::is_string),
        Some("image") => object.len() == 2 && is_atif_image_source(object.get("source")),
        _ => false,
    }
}

fn is_atif_image_source(value: Option<&serde_json::Value>) -> bool {
    let Some(source) = value.and_then(serde_json::Value::as_object) else {
        return false;
    };
    matches!(
        source.get("media_type").and_then(serde_json::Value::as_str),
        Some("image/jpeg" | "image/png" | "image/gif" | "image/webp")
    ) && source.len() == 2
        && source
            .get("path")
            .and_then(serde_json::Value::as_str)
            .is_some()
}

#[test]
fn test_exporter_responses_image_only_keeps_empty_display_and_raw_request() {
    for part in [
        json!({"type": "input_image", "image_url": "data:image/png;base64,YQ=="}),
        json!({"type": "input_image", "image_url": "https://example.com/image.png"}),
        json!({"type": "input_image", "file_id": "file-image"}),
        json!({"type": "input_file", "file_id": "file-document"}),
    ] {
        for use_annotation in [false, true] {
            let request = json!({"input": [
                {"role": "user", "content": "Earlier message"},
                {"role": "user", "content": [part]}
            ]});
            let exporter = crate::exporter::atif("session-1".to_string(), make_agent_info());
            let builder = event_builder(Uuid::now_v7(), EventType::Start)
                .scope_type(ScopeType::Llm)
                .input(request.clone());
            let start = if use_annotation {
                let annotation = OpenAIResponsesCodec
                    .decode(&LlmRequest {
                        headers: Default::default(),
                        content: request.clone(),
                    })
                    .unwrap();
                builder.annotated_request(annotation).build()
            } else {
                builder.build()
            };
            (exporter.subscriber())(&start);

            let trajectory = exporter.export().unwrap();
            assert_atif_v17_shape(&trajectory);
            let user = &trajectory.steps[0];
            assert_eq!(user.message, json!(""));
            assert_eq!(user.extra.as_ref().unwrap()["llm_request"], request);
        }
    }
}

// Asserts that overlapping LLM lifecycles retain their matching request metadata.

// Verifies request metadata when overlapping LLM calls finish in start order.

// Verifies request metadata when overlapping LLM calls finish in reverse order.

// Finds a response in the specified trajectory without searching child trajectories.

// Verifies that overlapping responses remain isolated to their owning subagent.

// Verifies that an empty LLM end does not detach a subsequent tool result.

#[test]
fn test_exporter_skips_duplicate_user_step_for_openai_responses_shell_call_continuation() {
    let exporter = crate::exporter::atif("session-1".to_string(), make_agent_info());
    let llm1_uuid = Uuid::now_v7();
    let llm2_uuid = Uuid::now_v7();
    let codec = OpenAIResponsesCodec;

    let llm1_start_input = json!({
        "model": "switchyard",
        "input": [{
            "type": "message",
            "role": "user",
            "content": [{"type": "input_text", "text": "Fix pip"}]
        }]
    });
    let llm1_start = event_builder(llm1_uuid, EventType::Start)
        .name("openai.responses")
        .scope_type(ScopeType::Llm)
        .input(llm1_start_input)
        .model_name("switchyard")
        .build();
    let llm1_end = event_builder(llm1_uuid, EventType::End)
        .name("openai.responses")
        .scope_type(ScopeType::Llm)
        .output(json!({
            "id": "resp_1",
            "model": "switchyard",
            "output": [{
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "I will inspect the environment."}]
            }]
        }))
        .model_name("switchyard")
        .build();

    let llm2_start_input = json!({
        "model": "switchyard",
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "Fix pip"}]
            },
            {
                "type": "shell_call",
                "id": "sh_1",
                "call_id": "sh_call",
                "action": {"commands": ["which pip"]}
            }
        ]
    });
    let llm2_start = event_builder(llm2_uuid, EventType::Start)
        .name("openai.responses")
        .scope_type(ScopeType::Llm)
        .input(llm2_start_input.clone())
        .annotated_request(
            codec
                .decode(&LlmRequest {
                    headers: serde_json::Map::new(),
                    content: llm2_start_input,
                })
                .unwrap(),
        )
        .model_name("switchyard")
        .build();
    let llm2_end = event_builder(llm2_uuid, EventType::End)
        .name("openai.responses")
        .scope_type(ScopeType::Llm)
        .output(json!({
            "id": "resp_2",
            "model": "switchyard",
            "output": [{
                "type": "message",
                "role": "assistant",
                "content": [{"type": "output_text", "text": "I found the missing pip binary."}]
            }]
        }))
        .model_name("switchyard")
        .build();

    for event in [llm1_start, llm1_end, llm2_start, llm2_end] {
        (exporter.subscriber())(&event);
    }

    let trajectory = exporter.export().unwrap();
    assert_atif_v17_shape(&trajectory);
    assert_eq!(trajectory.steps.len(), 3);
    let user_steps = trajectory
        .steps
        .iter()
        .filter(|step| step.source == "user")
        .collect::<Vec<_>>();
    assert_eq!(user_steps.len(), 1);
    assert_eq!(user_steps[0].message, json!("Fix pip"));

    let final_extra: AtifStepExtra =
        serde_json::from_value(trajectory.steps[2].extra.clone().unwrap()).unwrap();
    let llm_request = final_extra.llm_request.unwrap();
    assert_eq!(llm_request["input"][1]["type"], json!("shell_call"));
    assert_eq!(llm_request["input"][1]["call_id"], json!("sh_call"));
}

#[test]
fn atif_custom_calls_keep_invocation_ids_and_do_not_parse_free_form_input() {
    let _guard = crate::test_support::runtime_owner_test_mutex()
        .lock()
        .unwrap();
    let input = "{\"literal\":\"text\"}";
    let output = json!({"output": [
        {"type": "function_call", "id": "fc-item", "call_id": "call-function", "name": "lookup", "arguments": "{}"},
        {"type": "custom_tool_call", "id": "ctc-item", "call_id": "call-wrapper", "name": "exec", "input": input, "arguments": "unrelated", "function": {"name": "unrelated", "arguments": "unrelated"}},
        {"type": "custom_tool_call", "id": "not-a-call-id", "name": "exec", "input": "text(1)"}
    ]});
    let event = event_builder(Uuid::now_v7(), EventType::End)
        .name("openai.responses")
        .scope_type(ScopeType::Llm)
        .output(output)
        .build();
    let calls = crate::observability_runtime::event_view(&event)
        .telemetry_llm_tool_calls()
        .unwrap();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0].id, "call-function");
    assert_eq!(calls[0].arguments, json!({}));
    assert_eq!(calls[1].id, "call-wrapper");
    assert_eq!(calls[1].name, "exec");
    assert_eq!(calls[1].arguments, json!(input));
}

#[test]
fn atif_raw_chat_custom_call_requires_matching_input_without_a_call_id() {
    let _guard = crate::test_support::runtime_owner_test_mutex()
        .lock()
        .unwrap();
    for (input, explicit, linked) in [
        (json!("print(2)"), false, false),
        (json!("print(1)"), false, true),
        (json!({"input": "print(1)"}), false, true),
        (json!("print(2)"), true, true),
    ] {
        let exporter = crate::exporter::atif("session-1".into(), make_agent_info());
        let subscriber = exporter.subscriber();
        let llm = event_builder(Uuid::now_v7(), EventType::End)
            .scope_type(ScopeType::Llm)
            .output(json!({"choices": [{"message": {"role": "assistant", "tool_calls": [
                {"id": "call-1", "type": "custom", "custom": {"name": "exec", "input": "print(1)"}}
            ]}}]}))
            .build();
        let uuid = Uuid::now_v7();
        let mut start = event_builder(uuid, EventType::Start)
            .name("exec")
            .scope_type(ScopeType::Tool)
            .input(input);
        start.tool_call_id = explicit.then(|| "call-1".into());
        let start = start.build();
        let end = event_builder(uuid, EventType::End)
            .name("exec")
            .scope_type(ScopeType::Tool)
            .output(json!("done"))
            .build();
        subscriber(&llm);
        subscriber(&start);
        subscriber(&end);

        let trajectory = exporter.export().unwrap();
        let step = &trajectory.steps[0];
        let calls = step.tool_calls.as_ref().unwrap();
        assert_eq!(calls[0].tool_call_id, "call-1");
        assert_eq!(calls.len(), if linked { 1 } else { 2 });
        let expected = if linked {
            "call-1".into()
        } else {
            uuid.to_string()
        };
        assert_eq!(calls.last().unwrap().tool_call_id, expected);
        assert_eq!(
            step.observation.as_ref().unwrap().results[0]
                .source_call_id
                .as_ref(),
            Some(&expected)
        );
    }
}

#[test]
fn atif_runtime_view_preserves_custom_call_metadata_and_result_correlation() {
    let _guard = crate::test_support::runtime_owner_test_mutex()
        .lock()
        .unwrap();
    for annotated in [false, true] {
        let exporter = crate::exporter::atif("session-1".into(), make_agent_info());
        let llm_uuid = Uuid::now_v7();
        let input = r#"{"literal":"keep as text"}"#;
        let output = json!({"status": "completed", "output": [
            {"type": "custom_tool_call", "id": "item-1", "call_id": "call-1",
             "name": "exec", "input": input, "provider_data": {"status": "ok"}}
        ]});
        let mut end = event_builder(llm_uuid, EventType::End)
            .name("openai.responses")
            .scope_type(ScopeType::Llm)
            .output(output.clone());
        if annotated {
            end.annotated_response = Some(Arc::new(
                OpenAIResponsesCodec.decode_response(&output).unwrap(),
            ));
        }
        let mut tool_builder = event_builder(Uuid::now_v7(), EventType::End)
            .name("exec")
            .scope_type(ScopeType::Tool)
            .output(json!({"stdout": "done"}));
        tool_builder.parent_uuid = Some(llm_uuid);
        tool_builder.tool_call_id = Some("call-1".into());
        let tool_end = tool_builder.build();
        let subscriber = exporter.subscriber();
        subscriber(&end.build());
        subscriber(&tool_end);
        let trajectory = exporter.export().unwrap();
        let agent = trajectory
            .steps
            .iter()
            .find(|step| step.source == "agent")
            .unwrap();
        let calls = agent.tool_calls.as_ref().unwrap();
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].tool_call_id, "call-1");
        // ATIF requires object arguments; free-form input stays exact text under `input`.
        assert_eq!(calls[0].arguments, json!({ "input": input }));
        assert_eq!(
            calls[0].extra.as_ref().unwrap()["provider_data"]["status"],
            "ok"
        );
        assert_eq!(
            agent.observation.as_ref().unwrap().results[0]
                .source_call_id
                .as_deref(),
            Some("call-1")
        );
    }
}

#[test]
fn atif_codex_keeps_one_execution_for_a_single_shell_wrapper() {
    let _guard = crate::test_support::runtime_owner_test_mutex()
        .lock()
        .unwrap();
    let shell = "text(await tools.exec_command({cmd: 'pwd'}))";
    let quoted =
        r#"const r = await tools.exec_command({"cmd": "pwd", "workdir": "/tmp"}); text(r.output);"#;
    let literal = "await tools.exec_command({cmd:'cat tools.py'})";
    let multiple =
        "await tools.exec_command({cmd:'cat tools.py'}); await tools.exec_command({cmd:'ls'})";
    let apostrophe = r"await tools.exec_command({cmd:'echo \'tools.py\''})";
    let unicode = r#"await tools.exec_command({cmd:"echo \u0027tools.py\u0027"})"#;
    let escaped_multiple =
        r"await tools.exec_command({cmd:'echo \'tools.py\''}); await tools.other()";
    let bracket = "await tools.exec_command({cmd:'pwd'}); await tools['other']()";
    let spaced = "await tools .other(); await tools.exec_command({cmd:'pwd'})";
    let path = "await tools.exec_command({cmd:'pwd', workdir:'/tmp/tools.repo'})";
    let comments = "/* tools.other() */ await tools.exec_command({cmd:'pwd'}); // tools.other()";
    let after_comment = "await tools.exec_command({cmd:'pwd'}); // done\nawait tools.other()";
    let quoted_call = r#"text("tools.exec_command({cmd:'pwd'})")"#;
    enum WrapperEnd {
        Missing,
        NoResult,
        WithResult,
    }
    use WrapperEnd::*;
    for (input, agent, command, count, wrapper_end, expected) in [
        (shell, "codex", "pwd", 1, Missing, 1),
        (bracket, "codex", "pwd", 1, Missing, 2),
        (spaced, "codex", "pwd", 1, Missing, 2),
        (path, "codex", "pwd", 1, Missing, 1),
        (comments, "codex", "pwd", 1, Missing, 1),
        (after_comment, "codex", "pwd", 1, Missing, 2),
        (quoted_call, "codex", "pwd", 1, Missing, 2),
        (apostrophe, "codex", "echo 'tools.py'", 1, Missing, 1),
        (unicode, "codex", "echo 'tools.py'", 1, Missing, 1),
        (escaped_multiple, "codex", "echo 'tools.py'", 1, Missing, 2),
        (quoted, "codex", "pwd", 1, NoResult, 1),
        (literal, "codex", "cat tools.py", 1, Missing, 1),
        (multiple, "codex", "cat tools.py", 1, Missing, 2),
        (shell, "codex", "ls", 1, Missing, 2),
        (shell, "codex", "pwd", 2, Missing, 3),
        (shell, "other", "pwd", 1, Missing, 2),
        (shell, "codex", "pwd", 1, WithResult, 2),
        (shell, "codex", "pwd", 2, WithResult, 3),
    ] {
        let exporter = crate::exporter::atif("session-1".into(), make_agent_info());
        let subscriber = exporter.subscriber();
        subscriber(&event_builder(Uuid::now_v7(), EventType::End)
            .name("openai.responses")
            .scope_type(ScopeType::Llm)
            .output(json!({"status": "completed", "output": [
                {"type": "custom_tool_call", "call_id": "wrapper", "name": "exec", "input": input}
            ]}))
            .build());
        let mut ids = Vec::new();
        for i in 0..count {
            let uuid = Uuid::now_v7();
            let id = format!("exec-{uuid}");
            let mut start = event_builder(uuid, EventType::Start)
                .name("Bash")
                .scope_type(ScopeType::Tool)
                .input(json!({"command": command}));
            start.metadata = Some(json!({"agent_kind": agent}));
            start.tool_call_id = Some(id.clone());
            subscriber(&start.build());
            let mut end = event_builder(uuid, EventType::End)
                .name("Bash")
                .scope_type(ScopeType::Tool)
                .output(json!(format!("result-{i}")));
            end.tool_call_id = Some(id.clone());
            subscriber(&end.build());
            ids.push(id);
        }
        // An exec end event can contribute timing data even without a result.
        let wrapper_uuid = Uuid::now_v7();
        let wrapper_result = matches!(wrapper_end, WithResult);
        if !matches!(wrapper_end, Missing) {
            let mut end = event_builder(wrapper_uuid, EventType::End)
                .name("exec")
                .scope_type(ScopeType::Tool);
            end.tool_call_id = Some("wrapper".into());
            if wrapper_result {
                end = end.output(json!("wrapper result"));
            }
            subscriber(&end.build());
        }
        let trajectory = exporter.export().unwrap();
        let step = &trajectory.steps[0];
        let calls = step.tool_calls.as_ref().unwrap();
        assert_eq!(calls.len(), expected);
        assert_codex_results(step, &ids, command, wrapper_result);
        if expected == 1 {
            let lineage_id = matches!(wrapper_end, NoResult).then_some(wrapper_uuid);
            assert_folded_codex_call(step, &ids[0], input, lineage_id);
        }
    }
}

fn assert_folded_codex_call(step: &AtifStep, bash_id: &str, input: &str, lineage_id: Option<Uuid>) {
    let extra = step.extra.as_ref().unwrap();
    let ancestry = extra["tool_ancestry"].as_array().unwrap();
    let invocations = extra["tool_invocations"].as_array().unwrap();
    assert_eq!(ancestry.len(), 1);
    assert_eq!(invocations.len(), 1);
    assert_eq!(ancestry[0]["function_name"], "Bash");
    assert_eq!(invocations[0]["invocation_id"], bash_id);
    let wrapper = &step.tool_calls.as_ref().unwrap()[0].extra.as_ref().unwrap()["codex_exec"];
    assert_eq!(wrapper["tool_call_id"], "wrapper");
    assert_eq!(wrapper["arguments"]["input"], input);
    if let Some(uuid) = lineage_id {
        assert_eq!(wrapper["ancestry"]["function_id"], uuid.to_string());
        assert_eq!(wrapper["invocation"]["invocation_id"], "wrapper");
    } else {
        assert!(wrapper.get("ancestry").is_none());
        assert!(wrapper.get("invocation").is_none());
    }
}

fn assert_codex_results(step: &AtifStep, ids: &[String], command: &str, wrapper_result: bool) {
    let calls = step.tool_calls.as_ref().unwrap();
    let results = &step.observation.as_ref().unwrap().results;
    assert_eq!(results.len(), ids.len() + usize::from(wrapper_result));
    if wrapper_result {
        assert_eq!(calls[0].tool_call_id, "wrapper");
        assert!(results.iter().any(|result| {
            result.source_call_id.as_deref() == Some("wrapper")
                && result.content == Some(json!("wrapper result"))
        }));
    }
    for (i, id) in ids.iter().enumerate() {
        let call = calls.iter().find(|call| &call.tool_call_id == id).unwrap();
        assert_eq!(call.arguments["command"], command);
        let result = results
            .iter()
            .find(|result| result.source_call_id.as_ref() == Some(id))
            .unwrap();
        assert_eq!(result.content, Some(json!(format!("result-{i}"))));
    }
}

#[test]
fn atif_recovers_custom_call_output_from_responses_continuation() {
    let _guard = crate::test_support::runtime_owner_test_mutex()
        .lock()
        .unwrap();
    let request = LlmRequest {
        headers: Default::default(),
        content: json!({"input": [
            {"type": "custom_tool_call_output", "call_id": "old-call", "output": "replayed"},
            {"type": "custom_tool_call_output", "call_id": "direct-call", "output": "provider copy"},
            {"type": "custom_tool_call_output", "call_id": "wrapper-call", "output": "wrapper result"}
        ]}),
    };

    for annotated in [false, true] {
        let exporter = crate::exporter::atif("session-1".into(), make_agent_info());
        let subscriber = exporter.subscriber();
        subscriber(
            &event_builder(Uuid::now_v7(), EventType::End)
                .name("openai.responses")
                .scope_type(ScopeType::Llm)
                .output(json!({"status": "completed", "output": [
                    {"type": "custom_tool_call", "call_id": "old-call", "name": "exec", "input": "text(1)"}
                ]}))
                .build(),
        );
        subscriber(
            &event_builder(Uuid::now_v7(), EventType::End)
                .name("openai.responses")
                .scope_type(ScopeType::Llm)
                .output(json!({"status": "completed", "output": [
                    {"type": "custom_tool_call", "call_id": "wrapper-call", "name": "exec", "input": "text(await tools.exec_command({cmd: 'pwd'}))"},
                    {"type": "custom_tool_call", "call_id": "direct-call", "name": "exec", "input": "text(42)"}
                ]}))
                .build(),
        );

        let bash_uuid = Uuid::now_v7();
        let mut bash_start = event_builder(bash_uuid, EventType::Start)
            .name("Bash")
            .scope_type(ScopeType::Tool)
            .input(json!({"command": "pwd"}));
        bash_start.tool_call_id = Some("bash-call".into());
        subscriber(&bash_start.build());
        for (uuid, name, call_id, output) in [
            (bash_uuid, "Bash", "bash-call", "/workspace"),
            (Uuid::now_v7(), "exec", "direct-call", "hook result"),
        ] {
            let mut end = event_builder(uuid, EventType::End)
                .name(name)
                .scope_type(ScopeType::Tool)
                .output(json!(output));
            end.tool_call_id = Some(call_id.into());
            subscriber(&end.build());
        }

        let continuation_uuid = Uuid::now_v7();
        let mut start = event_builder(continuation_uuid, EventType::Start)
            .name("openai.responses")
            .scope_type(ScopeType::Llm)
            .input(serde_json::to_value(&request).unwrap());
        if annotated {
            start = start.annotated_request(OpenAIResponsesCodec.decode(&request).unwrap());
        }
        subscriber(&start.build());
        subscriber(
            &event_builder(continuation_uuid, EventType::End)
                .name("openai.responses")
                .scope_type(ScopeType::Llm)
                .output(json!({"status": "completed", "output_text": "Done"}))
                .build(),
        );

        let trajectory = exporter.export().unwrap();
        assert_eq!(trajectory.steps.len(), 3);
        let previous = &trajectory.steps[0];
        let previous_calls = previous.tool_calls.as_ref().unwrap();
        assert_eq!(previous_calls.len(), 1);
        assert_eq!(previous_calls[0].tool_call_id, "old-call");
        assert!(previous.observation.is_none());

        let execution = &trajectory.steps[1];
        let calls = execution.tool_calls.as_ref().unwrap();
        assert_eq!(
            calls
                .iter()
                .map(|call| call.tool_call_id.as_str())
                .collect::<Vec<_>>(),
            ["wrapper-call", "direct-call", "bash-call"]
        );
        let results = &execution.observation.as_ref().unwrap().results;
        assert_eq!(results.len(), 3);
        for (call_id, expected) in [
            ("wrapper-call", "wrapper result"),
            ("direct-call", "hook result"),
            ("bash-call", "/workspace"),
        ] {
            let result = results
                .iter()
                .find(|result| result.source_call_id.as_deref() == Some(call_id))
                .unwrap();
            assert_eq!(result.content, Some(json!(expected)));
        }
    }
}

/// A supplied empty invocation list overrides conflicting raw fallback evidence.
#[test]
fn atif_runtime_view_keeps_an_explicitly_empty_call_list_empty() {
    let _guard = crate::test_support::runtime_owner_test_mutex()
        .lock()
        .unwrap();
    let exporter = crate::exporter::atif("session-1".into(), make_agent_info());
    let mut end = event_builder(Uuid::now_v7(), EventType::End)
        .name("openai.responses")
        .scope_type(ScopeType::Llm)
        .output(json!({"tool_calls": [
            {"id": "raw-only", "name": "exec", "arguments": {}}
        ]}));
    end.annotated_response = Some(Arc::new(AnnotatedLlmResponse {
        tool_calls: Some(Vec::new()),
        ..Default::default()
    }));
    exporter.subscriber()(&end.build());
    let trajectory = exporter.export().unwrap();
    let agent = trajectory
        .steps
        .iter()
        .find(|step| step.source == "agent")
        .unwrap();
    assert!(agent.tool_calls.is_none());
}

#[test]
fn atif_runtime_view_projects_chat_reasoning_with_or_without_annotation() {
    let _guard = crate::test_support::runtime_owner_test_mutex()
        .lock()
        .unwrap();
    let output = json!({"choices": [{
        "message": {"role": "assistant", "content": "42", "reasoning_content": "Six times seven."},
        "finish_reason": "stop"
    }]});
    for annotated in [true, false] {
        let exporter = crate::exporter::atif("session-1".into(), make_agent_info());
        let mut end = event_builder(Uuid::now_v7(), EventType::End)
            .name("openai.chat")
            .scope_type(ScopeType::Llm)
            .output(output.clone());
        if annotated {
            end.annotated_response =
                Some(Arc::new(OpenAIChatCodec.decode_response(&output).unwrap()));
        }
        exporter.subscriber()(&end.build());
        let trajectory = exporter.export().unwrap();
        let step = &trajectory.steps[0];
        assert_eq!(step.message, json!("42"));
        assert_eq!(
            step.reasoning_content.as_deref(),
            Some("Six times seven."),
            "annotated={annotated}"
        );
    }
}
