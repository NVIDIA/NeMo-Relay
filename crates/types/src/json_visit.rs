// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::collections::BTreeMap;
use std::sync::Arc;

use crate::Json;
use crate::api::event::{CategoryProfile, PendingMarkSpec};
use crate::api::tool::{ToolExecutionInterceptOutcome, ToolExecutionResult};
use crate::codec::optimization::{LlmOptimizationContribution, LlmOptimizationSummary};
use crate::codec::request::{
    AnnotatedLlmRequest, ApiSpecificRequest, ContentPart, FunctionDefinition, Message,
    MessageContent, ProviderNativeComponent, ToolChoice, ToolDefinition,
};
use crate::codec::response::{AnnotatedLlmResponse, ApiSpecificResponse, ResponseToolCall};

pub(crate) trait VisitJson<Leaf> {
    fn visit_json(self, visit: &mut dyn FnMut(Leaf));
}

impl<'a> VisitJson<&'a Json> for &'a Json {
    fn visit_json(self, visit: &mut dyn FnMut(&'a Json)) {
        visit(self);
    }
}

impl<'a> VisitJson<&'a mut Json> for &'a mut Json {
    fn visit_json(self, visit: &mut dyn FnMut(&'a mut Json)) {
        visit(self);
    }
}

impl<'a, Leaf, T> VisitJson<Leaf> for &'a Option<T>
where
    &'a T: VisitJson<Leaf>,
{
    fn visit_json(self, visit: &mut dyn FnMut(Leaf)) {
        if let Some(value) = self {
            value.visit_json(visit);
        }
    }
}

impl<'a, Leaf, T> VisitJson<Leaf> for &'a mut Option<T>
where
    &'a mut T: VisitJson<Leaf>,
{
    fn visit_json(self, visit: &mut dyn FnMut(Leaf)) {
        if let Some(value) = self {
            value.visit_json(visit);
        }
    }
}

impl<'a, Leaf, T> VisitJson<Leaf> for &'a Vec<T>
where
    &'a T: VisitJson<Leaf>,
{
    fn visit_json(self, visit: &mut dyn FnMut(Leaf)) {
        for value in self {
            value.visit_json(visit);
        }
    }
}

impl<'a, Leaf, T> VisitJson<Leaf> for &'a mut Vec<T>
where
    &'a mut T: VisitJson<Leaf>,
{
    fn visit_json(self, visit: &mut dyn FnMut(Leaf)) {
        for value in self {
            value.visit_json(visit);
        }
    }
}

impl<'a> VisitJson<&'a Json> for &'a serde_json::Map<String, Json> {
    fn visit_json(self, visit: &mut dyn FnMut(&'a Json)) {
        self.values().for_each(visit);
    }
}

impl<'a> VisitJson<&'a mut Json> for &'a mut serde_json::Map<String, Json> {
    fn visit_json(self, visit: &mut dyn FnMut(&'a mut Json)) {
        self.values_mut().for_each(visit);
    }
}

impl<'a> VisitJson<&'a Json> for &'a BTreeMap<String, Json> {
    fn visit_json(self, visit: &mut dyn FnMut(&'a Json)) {
        self.values().for_each(visit);
    }
}

impl<'a> VisitJson<&'a mut Json> for &'a mut BTreeMap<String, Json> {
    fn visit_json(self, visit: &mut dyn FnMut(&'a mut Json)) {
        self.values_mut().for_each(visit);
    }
}

impl<'a, Leaf, T> VisitJson<Leaf> for &'a Arc<T>
where
    &'a T: VisitJson<Leaf>,
{
    fn visit_json(self, visit: &mut dyn FnMut(Leaf)) {
        (**self).visit_json(visit);
    }
}

impl<'a, Leaf, T> VisitJson<Leaf> for &'a mut Arc<T>
where
    &'a mut T: VisitJson<Leaf>,
{
    fn visit_json(self, visit: &mut dyn FnMut(Leaf)) {
        if let Some(owned) = Arc::get_mut(self) {
            owned.visit_json(visit);
        }
    }
}

macro_rules! visit_json {
    ($type:ty, |$this:ident, $visit:ident| $body:block) => {
        impl<'a> VisitJson<&'a Json> for &'a $type {
            fn visit_json(self, $visit: &mut dyn FnMut(&'a Json)) {
                let $this = self;
                $body
            }
        }

        impl<'a> VisitJson<&'a mut Json> for &'a mut $type {
            fn visit_json(self, $visit: &mut dyn FnMut(&'a mut Json)) {
                let $this = self;
                $body
            }
        }
    };
}

visit_json!(ToolExecutionResult, |this, visit| {
    let ToolExecutionResult { result, annotation } = this;
    result.visit_json(visit);
    annotation.visit_json(visit);
});

visit_json!(ToolExecutionInterceptOutcome, |this, visit| {
    let ToolExecutionInterceptOutcome {
        result,
        annotation,
        pending_marks,
    } = this;
    result.visit_json(visit);
    annotation.visit_json(visit);
    pending_marks.visit_json(visit);
});

visit_json!(PendingMarkSpec, |this, visit| {
    let PendingMarkSpec {
        name: _,
        category: _,
        category_profile,
        data,
        data_schema: _,
        metadata,
        severity: _,
    } = this;
    category_profile.visit_json(visit);
    data.visit_json(visit);
    metadata.visit_json(visit);
});

visit_json!(CategoryProfile, |this, visit| {
    let CategoryProfile {
        model_name: _,
        tool_call_id: _,
        subtype: _,
        tool_result_annotation,
        extra,
        annotated_request,
        annotated_response,
        time_to_first_chunk: _,
    } = this;
    tool_result_annotation.visit_json(visit);
    extra.visit_json(visit);
    annotated_request.visit_json(visit);
    annotated_response.visit_json(visit);
});

visit_json!(AnnotatedLlmRequest, |this, visit| {
    let AnnotatedLlmRequest {
        messages,
        instructions,
        model: _,
        params: _,
        tools,
        tool_choice,
        store: _,
        previous_response_id: _,
        truncation,
        reasoning,
        include,
        user: _,
        metadata,
        service_tier: _,
        parallel_tool_calls: _,
        max_output_tokens: _,
        max_tool_calls: _,
        top_logprobs: _,
        stream: _,
        api_specific,
        extra,
    } = this;
    messages.visit_json(visit);
    instructions.visit_json(visit);
    tools.visit_json(visit);
    tool_choice.visit_json(visit);
    truncation.visit_json(visit);
    reasoning.visit_json(visit);
    include.visit_json(visit);
    metadata.visit_json(visit);
    api_specific.visit_json(visit);
    extra.visit_json(visit);
});

visit_json!(Message, |this, visit| {
    match this {
        Message::System { content, name: _ }
        | Message::User { content, name: _ }
        | Message::Developer { content, name: _ }
        | Message::Tool {
            content,
            tool_call_id: _,
        } => content.visit_json(visit),
        Message::Assistant {
            content,
            tool_calls: _,
            name: _,
        } => content.visit_json(visit),
        Message::Function {
            content: _,
            name: _,
        } => {}
        Message::ToolCallItem {
            id: _,
            call_id: _,
            name: _,
            arguments,
            extra,
        } => {
            arguments.visit_json(visit);
            extra.visit_json(visit);
        }
        Message::ToolResultItem {
            id: _,
            call_id: _,
            output,
            extra,
        } => {
            output.visit_json(visit);
            extra.visit_json(visit);
        }
        Message::ProviderNative {
            provider: _,
            kind: _,
            value,
        } => value.visit_json(visit),
    }
});

visit_json!(MessageContent, |this, visit| {
    match this {
        MessageContent::Text(_) => {}
        MessageContent::Parts(parts) => parts.visit_json(visit),
    }
});

visit_json!(ContentPart, |this, visit| {
    match this {
        ContentPart::Text { text: _, extra }
        | ContentPart::ImageUrl {
            image_url: _,
            extra,
        }
        | ContentPart::Refusal { refusal: _, extra } => extra.visit_json(visit),
        ContentPart::Image {
            image: value,
            extra,
        }
        | ContentPart::Audio {
            audio: value,
            extra,
        }
        | ContentPart::File { file: value, extra }
        | ContentPart::ToolUse {
            id: _,
            name: _,
            input: value,
            extra,
        }
        | ContentPart::ToolResult {
            tool_use_id: _,
            content: value,
            is_error: _,
            extra,
        } => {
            value.visit_json(visit);
            extra.visit_json(visit);
        }
        ContentPart::ProviderNative {
            provider: _,
            kind: _,
            value,
        } => value.visit_json(visit),
    }
});

visit_json!(ToolDefinition, |this, visit| {
    match this {
        ToolDefinition::Function { function, extra } => {
            function.visit_json(visit);
            extra.visit_json(visit);
        }
        ToolDefinition::ProviderNative {
            provider: _,
            kind: _,
            value,
        } => value.visit_json(visit),
    }
});

visit_json!(FunctionDefinition, |this, visit| {
    let FunctionDefinition {
        name: _,
        description: _,
        parameters,
        strict: _,
        extra,
    } = this;
    parameters.visit_json(visit);
    extra.visit_json(visit);
});

visit_json!(ToolChoice, |this, visit| {
    match this {
        ToolChoice::Auto | ToolChoice::None | ToolChoice::Required | ToolChoice::Specific(_) => {}
        ToolChoice::ProviderNative(component) => component.visit_json(visit),
    }
});

visit_json!(ProviderNativeComponent, |this, visit| {
    let ProviderNativeComponent {
        provider: _,
        kind: _,
        value,
    } = this;
    value.visit_json(visit);
});

visit_json!(ApiSpecificRequest, |this, visit| {
    match this {
        ApiSpecificRequest::AnthropicMessages {
            cache_control,
            container: _,
            inference_geo: _,
            output_config,
            thinking,
            top_k: _,
            user_profile_id: _,
        } => {
            cache_control.visit_json(visit);
            output_config.visit_json(visit);
            thinking.visit_json(visit);
        }
        ApiSpecificRequest::OpenAIChat {
            audio,
            frequency_penalty: _,
            function_call,
            functions,
            logit_bias,
            logprobs: _,
            modalities: _,
            moderation,
            n: _,
            prediction,
            presence_penalty: _,
            prompt_cache_key: _,
            prompt_cache_options,
            prompt_cache_retention: _,
            reasoning_effort: _,
            response_format,
            safety_identifier: _,
            seed: _,
            stream_options,
            verbosity: _,
            web_search_options,
        } => {
            audio.visit_json(visit);
            function_call.visit_json(visit);
            functions.visit_json(visit);
            logit_bias.visit_json(visit);
            moderation.visit_json(visit);
            prediction.visit_json(visit);
            prompt_cache_options.visit_json(visit);
            response_format.visit_json(visit);
            stream_options.visit_json(visit);
            web_search_options.visit_json(visit);
        }
        ApiSpecificRequest::OpenAIResponses {
            background: _,
            context_management,
            conversation,
            moderation,
            prompt,
            prompt_cache_key: _,
            prompt_cache_options,
            prompt_cache_retention: _,
            safety_identifier: _,
            stream_options,
            text,
        } => {
            context_management.visit_json(visit);
            conversation.visit_json(visit);
            moderation.visit_json(visit);
            prompt.visit_json(visit);
            prompt_cache_options.visit_json(visit);
            stream_options.visit_json(visit);
            text.visit_json(visit);
        }
        ApiSpecificRequest::OCIGenAI {
            compartment_id: _,
            serving_mode,
            api_format: _,
        } => serving_mode.visit_json(visit),
        ApiSpecificRequest::Custom { api_name: _, data } => data.visit_json(visit),
    }
});

visit_json!(AnnotatedLlmResponse, |this, visit| {
    let AnnotatedLlmResponse {
        id: _,
        model: _,
        message,
        reasoning_parts: _,
        tool_calls,
        finish_reason: _,
        usage: _,
        optimization_summary,
        api_specific,
        extra,
    } = this;
    message.visit_json(visit);
    tool_calls.visit_json(visit);
    optimization_summary.visit_json(visit);
    api_specific.visit_json(visit);
    extra.visit_json(visit);
});

visit_json!(ResponseToolCall, |this, visit| {
    let ResponseToolCall {
        id: _,
        name: _,
        arguments,
    } = this;
    arguments.visit_json(visit);
});

visit_json!(ApiSpecificResponse, |this, visit| {
    match this {
        ApiSpecificResponse::OpenAIChat {
            logprobs,
            system_fingerprint: _,
            service_tier: _,
        } => logprobs.visit_json(visit),
        ApiSpecificResponse::OpenAIResponses {
            output_items,
            status: _,
            incomplete_details,
            previous_response_id: _,
            store: _,
            service_tier: _,
            truncation,
            reasoning,
            input_tokens_details,
            output_tokens_details,
        } => {
            output_items.visit_json(visit);
            incomplete_details.visit_json(visit);
            truncation.visit_json(visit);
            reasoning.visit_json(visit);
            input_tokens_details.visit_json(visit);
            output_tokens_details.visit_json(visit);
        }
        ApiSpecificResponse::AnthropicMessages {
            object_type: _,
            role: _,
            stop_reason: _,
            stop_sequence: _,
            service_tier: _,
            container,
            content_blocks,
        } => {
            container.visit_json(visit);
            content_blocks.visit_json(visit);
        }
        ApiSpecificResponse::OCIGenAI {
            api_format: _,
            model_version: _,
        } => {}
        ApiSpecificResponse::GeminiGenerateContent {
            thoughts_tokens: _,
            tool_use_prompt_tokens: _,
            safety_ratings,
            grounding_metadata,
            citation_metadata,
            extra,
        } => {
            safety_ratings.visit_json(visit);
            grounding_metadata.visit_json(visit);
            citation_metadata.visit_json(visit);
            extra.visit_json(visit);
        }
        ApiSpecificResponse::Custom { api_name: _, data } => data.visit_json(visit),
    }
});

visit_json!(LlmOptimizationSummary, |this, visit| {
    let LlmOptimizationSummary {
        schema_version: _,
        calculation_version: _,
        status: _,
        limitations: _,
        baseline_model: _,
        effective_model: _,
        effective_usage: _,
        baseline_usage: _,
        tokens_saved: _,
        baseline_cost: _,
        actual_cost: _,
        estimated_cost_saved: _,
        currency: _,
        contributions,
    } = this;
    contributions.visit_json(visit);
});

visit_json!(LlmOptimizationContribution, |this, visit| {
    let LlmOptimizationContribution {
        id: _,
        sequence: _,
        producer: _,
        kind: _,
        applied: _,
        model_transition: _,
        token_impact: _,
        payload_schema: _,
        payload,
        extra,
    } = this;
    payload.visit_json(visit);
    extra.visit_json(visit);
});
