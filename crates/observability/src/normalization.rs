// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Borrowed event projection with provider normalization supplied by the runtime.

use crate::host::ObservabilityHost;
use nemo_relay_types::api::event::Event;
use nemo_relay_types::api::llm::LlmRequest;
use nemo_relay_types::codec::normalization::TelemetryToolCall;
use nemo_relay_types::codec::request::AnnotatedLlmRequest;
use nemo_relay_types::codec::response::AnnotatedLlmResponse;
use std::borrow::Cow;

/// Borrowed event and runtime services used to normalize exporter payloads.
#[derive(Clone, Copy)]
pub struct EventView<'a> {
    /// Canonical event being projected.
    pub event: &'a Event,
    /// Host supplying normalization and telemetry policies.
    pub host: &'a dyn ObservabilityHost,
}
impl<'a> EventView<'a> {
    /// Borrow an event and its projection host.
    pub fn new(event: &'a Event, host: &'a dyn ObservabilityHost) -> Self {
        Self { event, host }
    }
    /// Return the underlying canonical event.
    pub fn as_event(&self) -> &'a Event {
        self.event
    }
    /// Borrow an existing request annotation or normalize the event input through the host.
    pub fn normalized_llm_request(&self) -> Option<Cow<'a, AnnotatedLlmRequest>> {
        if let Some(annotated) = self.event.annotated_request() {
            return Some(Cow::Borrowed(annotated.as_ref()));
        }
        let request: LlmRequest = serde_json::from_value(self.event.input()?.clone()).ok()?;
        self.host
            .normalize_request(&request, Some(self.event.name()))
            .map(Cow::Owned)
    }
    /// Borrow an existing response annotation or normalize the event output through the host.
    pub fn normalized_llm_response(&self) -> Option<Cow<'a, AnnotatedLlmResponse>> {
        if let Some(annotated) = self.event.annotated_response() {
            return Some(Cow::Borrowed(annotated.as_ref()));
        }
        self.host
            .normalize_response(self.event.output()?)
            .map(Cow::Owned)
    }
    /// Apply the host telemetry policy to the normalized request.
    pub fn telemetry_llm_request(&self) -> Option<Cow<'a, AnnotatedLlmRequest>> {
        Some(self.host.telemetry_request(self.normalized_llm_request()?))
    }
    /// Extract telemetry tool calls from the response annotation or raw event output.
    pub fn telemetry_llm_tool_calls(&self) -> Option<Vec<TelemetryToolCall>> {
        self.host.telemetry_tool_calls(
            self.event
                .annotated_response()
                .map(|response| response.as_ref()),
            self.event.output(),
        )
    }
}
impl std::ops::Deref for EventView<'_> {
    type Target = Event;
    fn deref(&self) -> &Event {
        self.event
    }
}
