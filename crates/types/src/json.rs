// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use crate::Json;
use crate::api::llm::LlmRequest;
use crate::api::tool::{ToolExecutionInterceptOutcome, ToolExecutionResult};
use crate::error::{FlowError, Result};

#[doc(hidden)]
pub const MAX_JSON_DEPTH: usize = 128;

#[doc(hidden)]
pub const JSON_DEPTH_EXCEEDED: &str = "exceeded maximum JSON nesting depth";

#[doc(hidden)]
pub fn validate_json_depth<'a>(values: impl IntoIterator<Item = &'a Json>) -> Result<()> {
    validate_depth(values.into_iter().map(|value| (value, 1)).collect())
}

impl LlmRequest {
    #[doc(hidden)]
    pub fn validate_json_depth(&self) -> Result<()> {
        let mut pending = vec![(&self.content, 1)];
        pending.extend(self.headers.values().map(|value| (value, 2)));
        validate_depth(pending)
    }
}

impl ToolExecutionResult {
    #[doc(hidden)]
    pub fn validate_json_depth(&self) -> Result<()> {
        validate_json_depth([&self.result].into_iter().chain(&self.annotation))
    }
}

impl ToolExecutionInterceptOutcome {
    #[doc(hidden)]
    pub fn validate_json_depth(&self) -> Result<()> {
        validate_json_depth([&self.result].into_iter().chain(&self.annotation))
    }
}

fn validate_depth(mut pending: Vec<(&Json, usize)>) -> Result<()> {
    while let Some((value, depth)) = pending.pop() {
        let children: &mut dyn Iterator<Item = &Json> = match value {
            Json::Array(items) => &mut items.iter(),
            Json::Object(fields) => &mut fields.values(),
            _ => continue,
        };
        if depth > MAX_JSON_DEPTH {
            return Err(FlowError::InvalidArgument(JSON_DEPTH_EXCEEDED.into()));
        }
        pending.extend(
            children
                .filter(|child| child.is_array() || child.is_object())
                .map(|child| (child, depth + 1)),
        );
    }
    Ok(())
}

#[cfg(test)]
#[path = "../tests/unit/json_tests.rs"]
mod tests;
