// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Core runtime services supplied to observability exporters.

struct RuntimeObservabilityHost;
impl nemo_relay_types::codec::normalization::LlmNormalizer for RuntimeObservabilityHost {
    fn normalize_request(
        &self,
        request: &nemo_relay_runtime::api::llm::LlmRequest,
        provider_hint: Option<&str>,
    ) -> Option<nemo_relay_types::codec::request::AnnotatedLlmRequest> {
        nemo_relay_codecs::resolve::normalize_request_with_hint(request, provider_hint)
    }
    fn normalize_response(
        &self,
        response: &nemo_relay_types::Json,
    ) -> Option<nemo_relay_types::codec::response::AnnotatedLlmResponse> {
        nemo_relay_runtime::codec::RuntimeLlmNormalizer.normalize_response(response)
    }

    fn telemetry_request<'a>(
        &self,
        request: std::borrow::Cow<'a, nemo_relay_types::codec::request::AnnotatedLlmRequest>,
    ) -> std::borrow::Cow<'a, nemo_relay_types::codec::request::AnnotatedLlmRequest> {
        nemo_relay_runtime::codec::RuntimeLlmNormalizer.telemetry_request(request)
    }
    fn telemetry_tool_calls(
        &self,
        annotation: Option<&nemo_relay_types::codec::response::AnnotatedLlmResponse>,
        output: Option<&nemo_relay_types::Json>,
    ) -> Option<Vec<nemo_relay_types::codec::normalization::TelemetryToolCall>> {
        nemo_relay_runtime::codec::RuntimeLlmNormalizer.telemetry_tool_calls(annotation, output)
    }
}
impl nemo_relay_observability::host::ObservabilityHost for RuntimeObservabilityHost {
    fn pricing_snapshot(
        &self,
    ) -> std::sync::Arc<dyn nemo_relay_types::codec::pricing::CostEstimator> {
        nemo_relay_runtime::pricing::active_pricing_resolver()
    }

    fn register_subscriber(
        &self,
        name: &str,
        callback: nemo_relay_runtime::api::runtime::EventSubscriberFn,
    ) -> nemo_relay_types::error::Result<()> {
        nemo_relay_runtime::api::subscriber::register_subscriber(name, callback)
    }
    fn deregister_subscriber(&self, name: &str) -> nemo_relay_types::error::Result<bool> {
        nemo_relay_runtime::api::subscriber::deregister_subscriber(name)
    }
    fn flush_subscribers(&self) -> nemo_relay_types::error::Result<()> {
        nemo_relay_runtime::api::subscriber::flush_subscribers()
    }
    fn prepare_delivery(&self, work: Box<dyn FnOnce() + Send>) -> Box<dyn FnOnce() + Send> {
        nemo_relay_runtime::api::runtime::subscriber_dispatcher::prepare_subscriber_delivery(work)
    }
    fn w3c_span_context(
        &self,
        traceparent: Option<&str>,
        tracestate: Option<&str>,
    ) -> Option<opentelemetry::trace::SpanContext> {
        nemo_relay_runtime::api::runtime::scope_stack::w3c_span_context(traceparent, tracestate)
    }
    fn record_runtime_diagnostic(
        &self,
        code: &str,
        field: Option<String>,
        message: String,
        count: u64,
    ) {
        record_plugin_runtime_diagnostic(code, field, message, count);
    }
    fn set_full_payloads_enabled(&self, enabled: bool) -> nemo_relay_types::error::Result<()> {
        nemo_relay_runtime::api::runtime::global_context()
            .write()
            .map_err(|error| nemo_relay_types::error::FlowError::Internal(error.to_string()))?
            .set_observability_full_payloads_enabled(enabled);
        Ok(())
    }
    fn try_scope_register_subscriber(
        &self,
        scope: &uuid::Uuid,
        name: &str,
        callback: nemo_relay_runtime::api::runtime::EventSubscriberFn,
    ) -> nemo_relay_types::error::Result<()> {
        nemo_relay_runtime::api::subscriber::try_scope_register_subscriber(scope, name, callback)
    }
    fn try_scope_deregister_subscriber(
        &self,
        scope: &uuid::Uuid,
        name: &str,
    ) -> nemo_relay_types::error::Result<bool> {
        nemo_relay_runtime::api::subscriber::try_scope_deregister_subscriber(scope, name)
    }
    fn scope_deregister_subscriber(
        &self,
        scope: &uuid::Uuid,
        name: &str,
    ) -> nemo_relay_types::error::Result<bool> {
        nemo_relay_runtime::api::subscriber::scope_deregister_subscriber(scope, name)
    }
    fn nearest_active_scope(&self, matches: &dyn Fn(uuid::Uuid) -> bool) -> Option<uuid::Uuid> {
        let stack = nemo_relay_runtime::api::runtime::current_scope_stack();
        let stack = stack.read().ok()?;
        stack
            .scopes()
            .iter()
            // The first handle is the implicit root or an imported root.
            .skip(1)
            .rev()
            .map(|scope| scope.uuid)
            .find(|uuid| !stack.is_propagated_parent(*uuid) && matches(*uuid))
    }
    fn is_trajectory_parent(&self, parent: uuid::Uuid) -> bool {
        nemo_relay_runtime::api::runtime::current_scope_stack()
            .read()
            .map(|stack| stack.root_uuid() == parent || stack.is_propagated_parent(parent))
            .unwrap_or(false)
    }
    fn is_implicit_root(&self, root: uuid::Uuid) -> bool {
        nemo_relay_runtime::api::runtime::current_scope_stack()
            .read()
            .unwrap_or_else(|error| error.into_inner())
            .is_implicit_root(root)
    }
    fn record_plugin_diagnostic(
        &self,
        diagnostic: nemo_relay_plugin::component::RuntimeDiagnostic,
    ) {
        crate::record_active_plugin_runtime_diagnostic(diagnostic);
    }
}
pub(crate) fn runtime_host() -> std::sync::Arc<dyn nemo_relay_observability::host::ObservabilityHost>
{
    std::sync::Arc::new(RuntimeObservabilityHost)
}

pub(crate) fn record_plugin_runtime_diagnostic(
    code: &str,
    field: Option<String>,
    message: String,
    count: u64,
) {
    crate::record_active_plugin_runtime_diagnostic(crate::RuntimeDiagnostic {
        code: code.to_string(),
        component: "observability".to_string(),
        field,
        message,
        session_id: None,
        count,
    });
}

#[cfg(test)]
pub(crate) fn event_view(
    event: &nemo_relay_types::api::event::Event,
) -> nemo_relay_observability::normalization::EventView<'_> {
    crate::initialize_runtime();
    nemo_relay_observability::normalization::EventView::new(event, &RuntimeObservabilityHost)
}
