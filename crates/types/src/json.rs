// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use std::{mem, slice};

use serde_json::map;

use crate::Json;
use crate::api::event::PendingMarkSpec;
use crate::api::llm::{LlmRequest, LlmRequestInterceptOutcome};
use crate::api::tool::{ToolExecutionInterceptOutcome, ToolExecutionResult};
use crate::error::{FlowError, Result};

#[doc(hidden)]
pub const MAX_JSON_DEPTH: usize = 128;

#[doc(hidden)]
pub const JSON_DEPTH_EXCEEDED: &str = "exceeded maximum JSON nesting depth";

#[doc(hidden)]
pub fn validate_json_depth<'a>(values: impl IntoIterator<Item = &'a Json>) -> Result<()> {
    validate_depth(values, 0)
}

#[doc(hidden)]
pub fn enforce_json_depth<'a>(values: impl IntoIterator<Item = &'a mut Json>) -> Result<()> {
    let mut roots = values.into_iter().collect::<Vec<_>>();
    validate_json_depth(roots.iter().map(|root| &**root))
        .inspect_err(|_| discard(roots.iter_mut().map(|root| &mut **root)))
}

impl LlmRequest {
    #[doc(hidden)]
    pub fn validate_json_depth(&self) -> Result<()> {
        validate_depth([&self.content], 0)?;
        validate_depth(self.headers.values(), 1)
    }

    #[doc(hidden)]
    pub fn enforce_json_depth(&mut self) -> Result<()> {
        self.validate_json_depth().inspect_err(|_| self.discard())
    }

    fn discard(&mut self) {
        discard(
            [&mut self.content]
                .into_iter()
                .chain(self.headers.values_mut()),
        );
    }
}

impl LlmRequestInterceptOutcome {
    #[doc(hidden)]
    pub fn enforce_json_depth(&mut self) -> Result<()> {
        self.request
            .validate_json_depth()
            .and_then(|()| validate_json_depth(pending_mark_values(&self.pending_marks)))
            .inspect_err(|_| {
                self.request.discard();
                discard(pending_mark_values_mut(&mut self.pending_marks));
            })
    }
}

impl ToolExecutionResult {
    #[doc(hidden)]
    pub fn enforce_json_depth(&mut self) -> Result<()> {
        enforce_json_depth([&mut self.result].into_iter().chain(&mut self.annotation))
    }
}

impl ToolExecutionInterceptOutcome {
    #[doc(hidden)]
    pub fn enforce_json_depth(&mut self) -> Result<()> {
        enforce_json_depth(
            [&mut self.result]
                .into_iter()
                .chain(&mut self.annotation)
                .chain(pending_mark_values_mut(&mut self.pending_marks)),
        )
    }
}

fn pending_mark_values(marks: &[PendingMarkSpec]) -> impl Iterator<Item = &Json> {
    marks
        .iter()
        .flat_map(|mark| mark.data.iter().chain(&mark.metadata))
}

fn pending_mark_values_mut(marks: &mut [PendingMarkSpec]) -> impl Iterator<Item = &mut Json> {
    marks
        .iter_mut()
        .flat_map(|mark| mark.data.iter_mut().chain(&mut mark.metadata))
}

fn discard<'a>(values: impl IntoIterator<Item = &'a mut Json>) {
    values
        .into_iter()
        .for_each(|value| drop_json_iteratively(mem::take(value)));
}

pub(crate) fn drop_json_iteratively(value: Json) {
    let mut pending = vec![value];
    while let Some(value) = pending.pop() {
        match value {
            Json::Array(items) => pending.extend(items),
            Json::Object(fields) => pending.extend(fields.into_values()),
            _ => {}
        }
    }
}

enum Children<'a> {
    Array(slice::Iter<'a, Json>),
    Object(map::Values<'a>),
}

impl<'a> Children<'a> {
    fn of(value: &'a Json) -> Option<Self> {
        match value {
            Json::Array(items) => Some(Self::Array(items.iter())),
            Json::Object(fields) => Some(Self::Object(fields.values())),
            _ => None,
        }
    }
}

impl<'a> Iterator for Children<'a> {
    type Item = &'a Json;

    fn next(&mut self) -> Option<Self::Item> {
        match self {
            Self::Array(items) => items.next(),
            Self::Object(fields) => fields.next(),
        }
    }
}

fn validate_depth<'a>(
    roots: impl IntoIterator<Item = &'a Json>,
    enclosing_levels: usize,
) -> Result<()> {
    let mut open = Vec::new();
    for root in roots {
        let mut entered = Some(root);
        loop {
            if let Some(children) = entered.take().and_then(Children::of) {
                if enclosing_levels + open.len() >= MAX_JSON_DEPTH {
                    return Err(FlowError::InvalidArgument(JSON_DEPTH_EXCEEDED.into()));
                }
                open.push(children);
            }
            let Some(innermost) = open.last_mut() else {
                break;
            };
            entered = innermost.next();
            if entered.is_none() {
                open.pop();
            }
        }
    }
    Ok(())
}

#[cfg(test)]
#[path = "../tests/unit/json_tests.rs"]
mod tests;
