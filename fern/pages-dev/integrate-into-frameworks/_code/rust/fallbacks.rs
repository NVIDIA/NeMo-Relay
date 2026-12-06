// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use nemo_relay::llm::{LlmRequest, llm_conditional_execution, llm_request_intercepts};
use nemo_relay::tool::{tool_conditional_execution, tool_request_intercepts};
use serde_json::json;

pub async fn check_calls() -> nemo_relay::Result<()> {
    tool_conditional_execution("search", &json!({"query": "weather"})).await?;
    let request = LlmRequest {
        headers: Default::default(),
        content: json!({"messages": []}),
    };
    llm_conditional_execution(&request).await?;
    Ok(())
}

pub async fn rewrite_calls() -> nemo_relay::Result<(serde_json::Value, LlmRequest)> {
    let rewritten_args = tool_request_intercepts("search", json!({"query": "weather"})).await?;
    let request = LlmRequest {
        headers: Default::default(),
        content: json!({"messages": []}),
    };
    let outcome = llm_request_intercepts("demo-provider", request).await?;
    Ok((rewritten_args, outcome.request))
}
