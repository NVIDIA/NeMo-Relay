// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(missing_docs)]

//! Shared infrastructure for independently owned OTLP signal providers.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::mpsc;
use std::sync::{Arc, OnceLock};
use std::thread;
use std::time::{Duration, Instant};

use chrono::{DateTime, Utc};
use opentelemetry::KeyValue;
use opentelemetry_sdk::{
    Resource,
    error::{OTelSdkError, OTelSdkResult},
};
use tonic::metadata::{MetadataKey, MetadataMap, MetadataValue};
use uuid::Uuid;

use super::otel::{
    ExporterInitializationError, ExporterInitializationResult, OpenTelemetryError, Result,
};
use super::runtime_diagnostics::{ExporterRuntimeDiagnostics, ExporterRuntimeDiagnosticsRecorder};
use super::{MetadataPromotionIssue, promote_event_metadata_attributes};
use nemo_relay_types::api::event::{
    Event, METRIC_DATA_SCHEMA_NAME, METRIC_DATA_SCHEMA_VERSION, MetricEnvelope, ScopeCategory,
    ValidatedMetricMeasurement,
};

// Each dynamic pipeline owns a runtime worker and a supervising thread. Keep the
// per-endpoint log/metric budget conservative; the base provider is not counted.
#[doc(hidden)]
pub const MAX_DYNAMIC_SIGNAL_PIPELINES: usize = 16;

// Bound active UUID retention without expiring legitimate long-running scopes.
#[doc(hidden)]
pub const MAX_ACTIVE_RESOURCE_SCOPES: usize = 4_096;

#[doc(hidden)]
pub const TELEMETRY_SDK_RESOURCE_ATTRIBUTE_KEYS: [&str; 3] = [
    "telemetry.sdk.name",
    "telemetry.sdk.language",
    "telemetry.sdk.version",
];

/// Reject resource attributes owned by the OpenTelemetry SDK detector.
#[doc(hidden)]
pub fn validate_telemetry_sdk_resource_attributes(
    resource_attributes: &HashMap<String, String>,
) -> Result<()> {
    for key in TELEMETRY_SDK_RESOURCE_ATTRIBUTE_KEYS {
        if resource_attributes.contains_key(key) {
            return Err(OpenTelemetryError::ExporterBuild(format!(
                "resource attribute {key:?} is set automatically by the OpenTelemetry SDK and must not be configured"
            )));
        }
    }
    Ok(())
}

/// Build Relay's OTLP resource, including the SDK's standard environment
/// detectors before applying Relay-owned attributes.
#[doc(hidden)]
pub fn telemetry_resource(attributes: impl IntoIterator<Item = KeyValue>) -> Resource {
    Resource::builder().with_attributes(attributes).build()
}

/// Shared runtime-diagnostic recorder for one independently owned OTLP subscriber.
#[derive(Debug, Clone)]
#[doc(hidden)]
pub struct SignalRuntimeDiagnostics {
    recorder: ExporterRuntimeDiagnosticsRecorder,
    // Shared by every resource pipeline for this trace endpoint. Once set,
    // recreating the subscriber is the only way to resume sending.
    terminal_trace_tls_failure: Arc<OnceLock<&'static str>>,
}

impl SignalRuntimeDiagnostics {
    #[doc(hidden)]
    pub fn new(plugin_field: Option<String>) -> Self {
        Self {
            recorder: ExporterRuntimeDiagnosticsRecorder::new(plugin_field),
            terminal_trace_tls_failure: Arc::new(OnceLock::new()),
        }
    }

    pub(crate) fn bind_delivery(&self, delivery: crate::delivery_diagnostics::DeliveryDiagnostics) {
        self.recorder.bind_delivery(delivery);
    }

    pub(crate) fn record_export_failure(&self, error: &OTelSdkError, detail: &'static str) {
        use nemo_relay_diagnostics::FailureClass;
        let class = match error {
            OTelSdkError::Timeout(_) => FailureClass::Timeout,
            OTelSdkError::AlreadyShutdown => FailureClass::InvalidState,
            OTelSdkError::InternalFailure(_) => FailureClass::ExecutionFailed,
        };
        self.recorder.record_delivery(
            crate::delivery_diagnostics::Operation::Export,
            class,
            detail,
            1,
        );
    }

    #[doc(hidden)]
    pub fn trace_tls_failure(&self) -> Option<&'static str> {
        self.terminal_trace_tls_failure.get().copied()
    }

    /// Latch the failure and return whether this caller must report it.
    #[doc(hidden)]
    pub fn stop_trace_exports_after_tls_failure(&self, reason: &'static str) -> bool {
        self.terminal_trace_tls_failure.set(reason).is_ok()
    }

    #[doc(hidden)]
    pub fn record(&self, code: impl Into<String>, message: String, count: u64) -> u64 {
        self.recorder.record(code, message, count)
    }

    #[doc(hidden)]
    pub fn snapshot(&self) -> ExporterRuntimeDiagnostics {
        self.recorder.snapshot()
    }

    #[doc(hidden)]
    pub fn has_plugin_mirror(&self) -> bool {
        self.recorder.has_plugin_mirror()
    }
}

#[doc(hidden)]
pub fn should_relog_runtime_diagnostic(count: u64) -> bool {
    count.is_power_of_two()
}

/// OTLP signal whose export response is being inspected.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[doc(hidden)]
pub enum OtlpSignal {
    Traces,
    Logs,
    Metrics,
}

tokio::task_local! {
    // The SDK awaits its HTTP client within the export future, including retries.
    // Keep the pre-encoding count local to that future so concurrent exports
    // cannot borrow each other's bounds, even when the payload is compressed.
    static OTLP_BATCH: (OtlpSignal, u64);
}

impl OtlpSignal {
    pub(crate) async fn with_batch_size<F: std::future::Future>(
        self,
        sent: u64,
        export: F,
    ) -> F::Output {
        OTLP_BATCH.scope((self, sent), export).await
    }

    fn rejected_items(self) -> &'static str {
        match self {
            Self::Traces => "spans",
            Self::Logs => "log records",
            Self::Metrics => "metric data points",
        }
    }

    fn rejected_field(self) -> &'static str {
        match self {
            Self::Traces => "rejectedSpans",
            Self::Logs => "rejectedLogRecords",
            Self::Metrics => "rejectedDataPoints",
        }
    }

    /// Rejected item count from an OTLP/HTTP export response body, or `None`
    /// when the body is empty, unreadable, or reports no rejected items.
    fn rejected_count(self, body: &[u8], json: bool) -> Option<u64> {
        if json {
            // OTLP/JSON encodes int64 as a number or a decimal string.
            let response: serde_json::Value = serde_json::from_slice(body).ok()?;
            let rejected = response.get("partialSuccess")?.get(self.rejected_field())?;
            return rejected
                .as_u64()
                .or_else(|| rejected.as_str()?.parse().ok())
                .filter(|count| *count > 0);
        }

        use opentelemetry_proto::tonic::collector::{logs, metrics, trace};
        use prost::Message;

        let rejected = match self {
            Self::Traces => {
                trace::v1::ExportTraceServiceResponse::decode(body)
                    .ok()?
                    .partial_success?
                    .rejected_spans
            }
            Self::Logs => {
                logs::v1::ExportLogsServiceResponse::decode(body)
                    .ok()?
                    .partial_success?
                    .rejected_log_records
            }
            Self::Metrics => {
                metrics::v1::ExportMetricsServiceResponse::decode(body)
                    .ok()?
                    .partial_success?
                    .rejected_data_points
            }
        };
        u64::try_from(rejected).ok().filter(|count| *count > 0)
    }
}

/// Whether the running rejected total crossed a power of two, so repeated
/// partial successes log on the first one and then at doubling totals.
#[doc(hidden)]
pub fn rejection_crosses_power_of_two(previous: u64, total: u64) -> bool {
    // A zero total means nothing was recorded (the diagnostics table is full).
    total != 0 && (previous == 0 || previous.ilog2() != total.ilog2())
}

/// Record an OTLP/HTTP partial success response as a runtime diagnostic.
///
/// The collector's `error_message` is left out: like TLS error strings, it can
/// carry collector or payload data.
#[doc(hidden)]
pub fn record_otlp_partial_success(
    signal: OtlpSignal,
    request_uri: &str,
    request_is_json: bool,
    response: &opentelemetry_http::Response<opentelemetry_http::Bytes>,
    diagnostics: &SignalRuntimeDiagnostics,
) {
    if !response.status().is_success() {
        return;
    }
    let Some(rejected) = signal.rejected_count(response.body(), request_is_json) else {
        return;
    };
    // Never add an unverifiable collector count to local or host-wide totals.
    let Ok((batch_signal, sent)) = OTLP_BATCH.try_with(|batch| *batch) else {
        return;
    };
    if signal != batch_signal || rejected > sent {
        return;
    }
    diagnostics.recorder.record_delivery(
        crate::delivery_diagnostics::Operation::RejectItems,
        nemo_relay_diagnostics::FailureClass::ExecutionFailed,
        match signal {
            OtlpSignal::Traces => "Collector rejected spans in an otherwise successful HTTP export",
            OtlpSignal::Logs => {
                "Collector rejected log records in an otherwise successful HTTP export"
            }
            OtlpSignal::Metrics => {
                "Collector rejected metric data points in an otherwise successful HTTP export"
            }
        },
        rejected,
    );
    let message = format!(
        "OpenTelemetry {} export to {} succeeded, but the collector rejected {rejected} {}",
        match signal {
            OtlpSignal::Traces => "trace",
            OtlpSignal::Logs => "log",
            OtlpSignal::Metrics => "metric",
        },
        super::otel::trace_endpoint_log_identity(request_uri),
        signal.rejected_items(),
    );
    // Each signal owns its recorder, so one code does not mix their counts.
    let total = diagnostics.record("otel.partial_success", message.clone(), rejected);
    if rejection_crosses_power_of_two(total.saturating_sub(rejected), total) {
        log::warn!(
            target: "nemo_relay.observability",
            event = "otel_partial_success";
            "{message}"
        );
    }
}

/// Whether an OTLP/HTTP request body is JSON rather than protobuf.
#[doc(hidden)]
pub fn otlp_request_is_json(
    request: &opentelemetry_http::Request<opentelemetry_http::Bytes>,
) -> bool {
    request
        .headers()
        .get(http::header::CONTENT_TYPE)
        .and_then(|value| value.to_str().ok())
        .is_some_and(|value| value.starts_with("application/json"))
}

/// HTTP client wrapper that reports OTLP partial success for log and metric
/// exports. Trace exports report it from their TLS-aware client.
#[derive(Debug)]
#[doc(hidden)]
pub struct PartialSuccessHttpClient<C> {
    pub inner: C,
    pub signal: OtlpSignal,
    pub diagnostics: SignalRuntimeDiagnostics,
}

#[async_trait::async_trait]
impl<C: opentelemetry_http::HttpClient> opentelemetry_http::HttpClient
    for PartialSuccessHttpClient<C>
{
    async fn send_bytes(
        &self,
        request: opentelemetry_http::Request<opentelemetry_http::Bytes>,
    ) -> std::result::Result<
        opentelemetry_http::Response<opentelemetry_http::Bytes>,
        opentelemetry_http::HttpError,
    > {
        let uri = request.uri().to_string();
        let json = otlp_request_is_json(&request);
        let result = self.inner.send_bytes(request).await;
        if let Ok(response) = &result {
            record_otlp_partial_success(self.signal, &uri, json, response, &self.diagnostics);
        }
        result
    }
}

/// Report capacity fallback without including high-cardinality resource keys.
#[doc(hidden)]
pub fn record_resource_pipeline_limit(diagnostics: &SignalRuntimeDiagnostics, signal: &str) {
    let message = format!(
        "OpenTelemetry {signal} resource pipeline limit of {MAX_DYNAMIC_SIGNAL_PIPELINES} reached; new resources use the configured base resource"
    );
    let count = diagnostics.record("otel.resource_metadata_pipeline_limit", message.clone(), 1);
    if should_relog_runtime_diagnostic(count) {
        log::warn!(
            target: "nemo_relay.observability",
            event = "otel_resource_metadata_pipeline_limit";
            "{message}"
        );
    }
}

/// Retry a batch-processor control message while the data queue is transiently full.
///
/// The SDK sends flush and shutdown control messages with `try_send`. A full data queue can
/// therefore reject the control message before it reaches the worker, even though the worker
/// will make room shortly. Retrying that specific condition preserves the flush/shutdown
/// barrier without masking exporter or shutdown failures.
#[doc(hidden)]
pub fn retry_batch_processor_channel_full(
    timeout: Duration,
    mut operation: impl FnMut() -> OTelSdkResult,
) -> OTelSdkResult {
    #[doc(hidden)]
    pub const RETRY_DELAY: Duration = Duration::from_millis(1);

    let started = Instant::now();
    loop {
        let result = operation();
        let is_channel_full = matches!(
            &result,
            Err(OTelSdkError::InternalFailure(message))
                if message.contains("ChannelFull")
                    || message.to_ascii_lowercase().contains("channel is full")
        );
        let elapsed = started.elapsed();
        if !is_channel_full || elapsed >= timeout {
            return result;
        }

        thread::sleep(RETRY_DELAY.min(timeout - elapsed));
    }
}

/// Clears SDK's startup resource message from a new provider's batch channel so first span or record is accepted.
#[doc(hidden)]
pub fn drain_startup_queue(force_flush: impl FnOnce() -> OTelSdkResult) -> Result<()> {
    force_flush().map_err(|error| {
        OpenTelemetryError::ExporterBuild(format!(
            "OpenTelemetry batch processor did not drain its startup message: {error}"
        ))
    })
}

#[doc(hidden)]
pub enum MetricMarkClassification {
    NotMetric,
    Valid(Vec<ValidatedMetricMeasurement>),
    Invalid(String),
}

#[doc(hidden)]
pub fn classify_metric_mark(event: &Event) -> MetricMarkClassification {
    if event.scope_category().is_some() {
        return MetricMarkClassification::NotMetric;
    }
    let Some(schema) = event.data_schema() else {
        return MetricMarkClassification::NotMetric;
    };
    if schema.name != METRIC_DATA_SCHEMA_NAME {
        return MetricMarkClassification::NotMetric;
    }
    if schema.version != METRIC_DATA_SCHEMA_VERSION {
        return MetricMarkClassification::Invalid(format!(
            "unsupported metric schema version {:?}",
            schema.version
        ));
    }
    let measurements = match event
        .data()
        .cloned()
        .ok_or_else(|| "metric mark data is missing".to_string())
        .and_then(|data| {
            serde_json::from_value::<MetricEnvelope>(data)
                .map_err(|error| format!("invalid metric envelope: {error}"))
        })
        .and_then(|envelope| {
            envelope
                .validated_measurements()
                .map_err(|error| error.to_string())
        }) {
        Ok(measurements) => measurements,
        Err(error) => return MetricMarkClassification::Invalid(error),
    };
    MetricMarkClassification::Valid(measurements)
}

/// Tokio runtime retained for the lifetime of an OTLP provider.
#[doc(hidden)]
pub struct SignalExporterRuntime {
    pub stop: Option<mpsc::Sender<()>>,
    pub thread: Option<thread::JoinHandle<()>>,
}

impl Drop for SignalExporterRuntime {
    fn drop(&mut self) {
        self.stop.take();
        if let Some(thread) = self.thread.take() {
            let _ = thread.join();
        }
    }
}

/// Construct a provider inside a dedicated Tokio runtime and retain that runtime.
#[doc(hidden)]
pub fn build_in_owned_runtime<T, F>(
    thread_name: &str,
    build: F,
) -> ExporterInitializationResult<(T, SignalExporterRuntime)>
where
    T: Send + 'static,
    F: FnOnce() -> ExporterInitializationResult<T> + Send + 'static,
{
    let (result_sender, result_receiver) = mpsc::sync_channel(1);
    let (stop_sender, stop_receiver) = mpsc::channel();
    let runtime_thread = thread::Builder::new()
        .name(thread_name.to_string())
        .spawn(move || {
            let runtime = match tokio::runtime::Builder::new_multi_thread()
                .worker_threads(1)
                .enable_all()
                .build()
            {
                Ok(runtime) => runtime,
                Err(error) => {
                    let _ = result_sender
                        .send(Err(
                            OpenTelemetryError::ExporterBuild(error.to_string()).into()
                        ));
                    return;
                }
            };
            let result = {
                let _guard = runtime.enter();
                build()
            };
            if result_sender.send(result).is_err() {
                return;
            }
            let _ = stop_receiver.recv();
        })
        .map_err(|error| OpenTelemetryError::ExporterBuild(error.to_string()))?;

    let value = result_receiver.recv().map_err(|error| {
        OpenTelemetryError::ExporterBuild(format!("exporter runtime stopped unexpectedly: {error}"))
    })??;
    Ok((
        value,
        SignalExporterRuntime {
            stop: Some(stop_sender),
            thread: Some(runtime_thread),
        },
    ))
}

#[doc(hidden)]
pub fn validate_signal_headers(headers: &HashMap<String, String>) -> Result<()> {
    let mut normalized = HashSet::new();
    for (key, value) in headers {
        if key.trim().is_empty() || key.trim() != key {
            return Err(OpenTelemetryError::InvalidHeader {
                key: key.clone(),
                message: "header name must be nonblank and have no surrounding whitespace"
                    .to_string(),
            });
        }
        if value.trim().is_empty() || value.trim() != value {
            return Err(OpenTelemetryError::InvalidHeader {
                key: key.clone(),
                message: "header value must be nonblank and have no surrounding whitespace"
                    .to_string(),
            });
        }
        if !normalized.insert(key.to_ascii_lowercase()) {
            return Err(OpenTelemetryError::InvalidHeader {
                key: key.clone(),
                message: "header names must be unique ignoring ASCII case".to_string(),
            });
        }
        reqwest::header::HeaderName::from_bytes(key.as_bytes()).map_err(|error| {
            OpenTelemetryError::InvalidHeader {
                key: key.clone(),
                message: error.to_string(),
            }
        })?;
        reqwest::header::HeaderValue::from_str(value).map_err(|error| {
            OpenTelemetryError::InvalidHeader {
                key: key.clone(),
                message: error.to_string(),
            }
        })?;
    }
    Ok(())
}

#[doc(hidden)]
pub fn resolve_header_env(
    headers: &HashMap<String, String>,
    header_env: &HashMap<String, String>,
) -> Result<HashMap<String, String>> {
    let mut normalized = HashSet::new();
    for key in headers.keys() {
        normalized.insert(key.to_ascii_lowercase());
    }

    for (key, variable) in header_env {
        if !normalized.insert(key.to_ascii_lowercase()) {
            return Err(OpenTelemetryError::InvalidHeader {
                key: key.clone(),
                message:
                    "header names must be unique across headers and header_env ignoring ASCII case"
                        .to_string(),
            });
        }
        reqwest::header::HeaderName::from_bytes(key.as_bytes()).map_err(|error| {
            OpenTelemetryError::InvalidHeader {
                key: key.clone(),
                message: error.to_string(),
            }
        })?;
        if variable.trim().is_empty()
            || variable.trim() != variable
            || variable.contains(['\0', '='])
        {
            return Err(OpenTelemetryError::InvalidHeader {
                key: key.clone(),
                message: "header_env must name a nonblank environment variable without surrounding whitespace, '=' or NUL"
                    .to_string(),
            });
        }
    }

    let mut resolved = headers.clone();
    for (key, variable) in header_env {
        let value = match std::env::var(variable) {
            Ok(value) => value,
            Err(std::env::VarError::NotPresent) => {
                return Err(OpenTelemetryError::InvalidHeader {
                    key: key.clone(),
                    message: format!("environment variable {variable:?} is not set"),
                });
            }
            Err(std::env::VarError::NotUnicode(_)) => {
                return Err(OpenTelemetryError::InvalidHeader {
                    key: key.clone(),
                    message: format!("environment variable {variable:?} is not valid Unicode"),
                });
            }
        };
        if value.trim().is_empty() || value.trim() != value {
            return Err(OpenTelemetryError::InvalidHeader {
                key: key.clone(),
                message: format!(
                    "environment variable {variable:?} must contain a nonblank value without surrounding whitespace"
                ),
            });
        }
        reqwest::header::HeaderValue::from_str(&value).map_err(|_| {
            OpenTelemetryError::InvalidHeader {
                key: key.clone(),
                message: format!(
                    "environment variable {variable:?} does not contain a valid header value"
                ),
            }
        })?;
        resolved.insert(key.clone(), value);
    }
    Ok(resolved)
}

#[doc(hidden)]
pub fn reject_signal_header_environment(signal_variable: &'static str) -> Result<()> {
    for variable in ["OTEL_EXPORTER_OTLP_HEADERS", signal_variable] {
        if std::env::var_os(variable).is_some_and(|value| !value.is_empty()) {
            return Err(OpenTelemetryError::GlobalHeaderEnvironmentUnsupported { variable });
        }
    }
    Ok(())
}

/// Return the nonblank endpoint that the OTLP builder selects for one signal.
///
/// Signal-specific settings take precedence over the generic endpoint, matching
/// the upstream OTLP exporter's environment resolution. Relay only uses this
/// value for transport safety checks; the builder still owns URL derivation.
/// A value the builder cannot parse is rejected rather than allowed to fall back
/// to the generic endpoint, which would bypass the check.
#[doc(hidden)]
pub fn automatic_signal_endpoint(
    signal_variable: &str,
) -> ExporterInitializationResult<Option<String>> {
    for variable in [signal_variable, "OTEL_EXPORTER_OTLP_ENDPOINT"] {
        let Some(value) = std::env::var(variable)
            .ok()
            .filter(|value| !value.trim().is_empty())
        else {
            continue;
        };
        if value.trim() != value || value.parse::<http::Uri>().is_err() {
            return Err(ExporterInitializationError::InvalidEndpoint(format!(
                "{variable} must be a valid URI without surrounding whitespace"
            )));
        }
        return Ok(Some(value));
    }
    Ok(None)
}

/// Reject malformed percent escapes before the SDK can attach any credentials.
/// Validate only the header list selected by the SDK's signal-first precedence.
pub(crate) fn validate_automatic_header_environment(signal_variable: &'static str) -> Result<()> {
    let (variable, value) = match std::env::var(signal_variable) {
        Ok(value) => (signal_variable, value),
        Err(_) => match std::env::var("OTEL_EXPORTER_OTLP_HEADERS") {
            Ok(value) => ("OTEL_EXPORTER_OTLP_HEADERS", value),
            Err(_) => return Ok(()),
        },
    };
    let bytes = value.as_bytes();
    for (index, byte) in bytes.iter().enumerate() {
        if *byte == b'%'
            && !bytes
                .get(index + 1..index + 3)
                .is_some_and(|escape| escape.iter().all(u8::is_ascii_hexdigit))
        {
            return Err(OpenTelemetryError::InvalidHeader {
                key: variable.to_string(),
                message: "contains a malformed percent escape".to_string(),
            });
        }
    }
    Ok(())
}

/// Whether an automatic exporter should preserve Relay's HTTP/protobuf default.
///
/// A nonblank protocol setting is left entirely to the OTLP builder, including
/// its signal-specific precedence and invalid-value handling.
#[doc(hidden)]
pub fn automatic_protocol_is_unset(signal_variable: &str) -> bool {
    [signal_variable, "OTEL_EXPORTER_OTLP_PROTOCOL"]
        .into_iter()
        .all(|variable| std::env::var(variable).map_or(true, |value| value.trim().is_empty()))
}

/// Return whether the upstream protocol resolution will select gRPC.
///
/// The OTLP builder does not expose its resolved transport. Relay needs this
/// narrow check solely to attach its no-redirect HTTP client when HTTP is
/// selected. Invalid values deliberately fall through so the builder keeps
/// its documented fallback behavior.
#[doc(hidden)]
pub fn automatic_protocol_is_grpc(signal_variable: &str) -> bool {
    [signal_variable, "OTEL_EXPORTER_OTLP_PROTOCOL"]
        .into_iter()
        .find_map(|variable| match std::env::var(variable).ok().as_deref() {
            Some("grpc") => Some(true),
            Some("http/protobuf" | "http/json") => Some(false),
            _ => None,
        })
        .unwrap_or(false)
}

/// Build an automatic HTTP client with TLS settings for one signal.
/// The client blocks redirects.
#[doc(hidden)]
pub fn automatic_otlp_http_client(signal: &str) -> ExporterInitializationResult<reqwest::Client> {
    let endpoint = automatic_signal_endpoint(&format!("OTEL_EXPORTER_OTLP_{signal}_ENDPOINT"))?
        .unwrap_or_else(|| "http://localhost:4318".into());
    super::OpenTelemetryTlsConfig::from_environment(signal)?.http_client(&endpoint, None)
}

pub(crate) fn automatic_otlp_grpc_tls(
    signal: &str,
) -> ExporterInitializationResult<Option<tonic::transport::ClientTlsConfig>> {
    let endpoint = automatic_signal_endpoint(&format!("OTEL_EXPORTER_OTLP_{signal}_ENDPOINT"))?
        .unwrap_or_else(|| "http://localhost:4317".into());
    let tls = super::OpenTelemetryTlsConfig::from_environment(signal)?;
    tls.validate(&endpoint)?;
    if endpoint
        .parse::<reqwest::Url>()
        .is_ok_and(|url| url.scheme() == "https")
    {
        tls.grpc_config(&endpoint).map(Some)
    } else {
        Ok(None)
    }
}

#[doc(hidden)]
pub fn resolve_http_signal_endpoint<'a>(endpoint: &'a str, signal: &str) -> Cow<'a, str> {
    let Ok(mut parsed) = reqwest::Url::parse(endpoint) else {
        return Cow::Borrowed(endpoint);
    };
    if !matches!(parsed.scheme(), "http" | "https") {
        return Cow::Borrowed(endpoint);
    }

    let path = parsed.path();
    if path == "/" {
        parsed.set_path(&format!("/v1/{signal}"));
        return Cow::Owned(parsed.into());
    }

    if path == "/v1/traces" || path.ends_with("/v1/traces") {
        let prefix = path.strip_suffix("/v1/traces").unwrap_or_default();
        parsed.set_path(&format!("{prefix}/v1/{signal}"));
        return Cow::Owned(parsed.into());
    }
    Cow::Borrowed(endpoint)
}

#[doc(hidden)]
pub fn build_grpc_metadata(headers: &HashMap<String, String>) -> Result<MetadataMap> {
    let mut metadata = MetadataMap::new();
    for (key, value) in headers {
        let key = MetadataKey::from_bytes(key.as_bytes()).map_err(|error| {
            OpenTelemetryError::InvalidGrpcHeader {
                key: key.clone(),
                message: error.to_string(),
            }
        })?;
        let value = MetadataValue::try_from(value.as_str()).map_err(|error| {
            OpenTelemetryError::InvalidGrpcHeader {
                key: key.to_string(),
                message: error.to_string(),
            }
        })?;
        metadata.insert(key, value);
    }
    Ok(metadata)
}

#[doc(hidden)]
pub fn signal_resource(
    service_name: Option<&str>,
    service_namespace: Option<&str>,
    service_version: Option<&str>,
    resource_attributes: &HashMap<String, String>,
) -> Resource {
    telemetry_resource(signal_resource_attributes(
        service_name,
        service_namespace,
        service_version,
        resource_attributes,
    ))
}

pub(crate) fn signal_resource_attributes(
    service_name: Option<&str>,
    service_namespace: Option<&str>,
    service_version: Option<&str>,
    resource_attributes: &HashMap<String, String>,
) -> Vec<KeyValue> {
    let mut attributes = Vec::new();
    if let Some(service_name) = service_name {
        attributes.push(KeyValue::new("service.name", service_name.to_string()));
    }
    if let Some(namespace) = service_namespace {
        attributes.push(KeyValue::new("service.namespace", namespace.to_string()));
    }
    if let Some(version) = service_version {
        attributes.push(KeyValue::new("service.version", version.to_string()));
    }
    attributes.extend(
        resource_attributes
            .iter()
            .map(|(key, value)| KeyValue::new(key.clone(), value.clone())),
    );
    attributes
}

pub(crate) fn canonical_resource_key(attributes: &[KeyValue]) -> String {
    let mut entries = attributes
        .iter()
        .map(|attribute| format!("{}={:?}", attribute.key.as_str(), attribute.value))
        .collect::<Vec<_>>();
    entries.sort();
    entries.join("\u{1f}")
}

#[doc(hidden)]
pub fn promoted_signal_resource_attributes(
    event: &Event,
    prefixes: &[String],
    service_name: Option<&str>,
    service_namespace: Option<&str>,
    service_version: Option<&str>,
    resource_attributes: &HashMap<String, String>,
    runtime_diagnostics: &SignalRuntimeDiagnostics,
) -> Option<(String, Vec<KeyValue>)> {
    if prefixes.is_empty()
        || event.scope_category() != Some(ScopeCategory::Start)
        || (event.parent_uuid().is_some() && event.propagation_parent_uuid() == event.parent_uuid())
    {
        return None;
    }
    let mut attributes = signal_resource_attributes(
        service_name,
        service_namespace,
        service_version,
        resource_attributes,
    );
    let mut protected_keys = attributes
        .iter()
        .map(|attribute| attribute.key.as_str().to_string())
        .collect::<HashSet<_>>();
    protected_keys.extend(
        TELEMETRY_SDK_RESOURCE_ATTRIBUTE_KEYS
            .iter()
            .map(|key| (*key).to_string()),
    );
    let promotion =
        promote_event_metadata_attributes(&mut attributes, event, prefixes, &protected_keys);
    record_metadata_promotion_issues(runtime_diagnostics, promotion.issues, "resource_metadata");
    let key = canonical_resource_key(&attributes);
    let base_key = canonical_resource_key(&signal_resource_attributes(
        service_name,
        service_namespace,
        service_version,
        resource_attributes,
    ));
    (key != base_key).then_some((key, attributes))
}

pub(crate) fn record_metadata_promotion_issues(
    runtime_diagnostics: &SignalRuntimeDiagnostics,
    mut issues: Vec<MetadataPromotionIssue>,
    kind: &str,
) {
    issues.sort_by(|left, right| left.key.cmp(&right.key));
    for issue in issues {
        let diagnostic_code = format!("otel.{kind}_promotion_value_unsupported.{}", issue.key);
        let diagnostic_count = runtime_diagnostics.record(
            diagnostic_code,
            format!(
                "OpenTelemetry {kind} attribute {:?} was not promoted: {}",
                issue.key, issue.reason
            ),
            1,
        );
        if should_relog_runtime_diagnostic(diagnostic_count) {
            log::warn!(
                target: "nemo_relay.observability",
                event = "otel_metadata_promotion_value_unsupported",
                metadata_key = issue.key.as_str();
                "OpenTelemetry {kind} attribute was not promoted: {}",
                issue.reason
            );
        }
    }
}

#[doc(hidden)]
pub struct CompletedResourceRoute<T> {
    pub closed_at: DateTime<Utc>,
    pub route: T,
}

/// Tracks the resource selected by a root scope so child scopes and late marks
/// use the same signal provider.
#[doc(hidden)]
pub struct SignalResourceLineage<T> {
    pub active: HashMap<Uuid, T>,
    pub completed: HashMap<Uuid, CompletedResourceRoute<T>>,
    pub completed_expiry_index: BTreeMap<DateTime<Utc>, HashSet<Uuid>>,
}

impl<T: Clone> SignalResourceLineage<T> {
    #[doc(hidden)]
    pub fn new() -> Self {
        Self {
            active: HashMap::new(),
            completed: HashMap::new(),
            completed_expiry_index: BTreeMap::new(),
        }
    }

    /// Expire completed routes before lookup and admit new active routes only
    /// within the budget. Root provider creation runs only for admitted starts
    /// that do not inherit a route; existing active scopes are never evicted.
    #[doc(hidden)]
    pub fn process(
        &mut self,
        event: &Event,
        completed_context_ttl: Duration,
        diagnostics: &SignalRuntimeDiagnostics,
        root_route: impl FnOnce() -> Option<T>,
    ) -> Option<T> {
        self.expire_completed(*event.timestamp(), completed_context_ttl);
        match event.scope_category() {
            Some(ScopeCategory::Start) => {
                if let Some(route) = self.active.get(&event.uuid()) {
                    return Some(route.clone());
                }
                self.remove_completed(event.uuid());
                if self.active.len() >= MAX_ACTIVE_RESOURCE_SCOPES {
                    let message = format!(
                        "OpenTelemetry active resource scope limit of {MAX_ACTIVE_RESOURCE_SCOPES} reached; new scopes use the configured base resource until capacity is available"
                    );
                    let count = diagnostics.record(
                        "otel.resource_metadata_active_scope_limit",
                        message.clone(),
                        1,
                    );
                    if should_relog_runtime_diagnostic(count) {
                        log::warn!(
                            target: "nemo_relay.observability",
                            event = "otel_resource_metadata_active_scope_limit";
                            "{message}"
                        );
                    }
                    return None;
                }
                let route = self.parent_route(event).or_else(root_route);
                if let Some(route) = route.clone() {
                    self.active.insert(event.uuid(), route);
                }
                route
            }
            Some(ScopeCategory::End) => {
                let route = self.active.remove(&event.uuid());
                if let Some(route) = route.clone() {
                    self.record_completed(event.uuid(), *event.timestamp(), route);
                }
                route
            }
            None => self.parent_route(event),
        }
    }

    #[doc(hidden)]
    pub fn parent_route(&self, event: &Event) -> Option<T> {
        let parent_uuid = event.parent_uuid()?;
        self.active.get(&parent_uuid).cloned().or_else(|| {
            self.completed
                .get(&parent_uuid)
                .map(|context| context.route.clone())
        })
    }

    #[doc(hidden)]
    pub fn remove_completed(&mut self, uuid: Uuid) {
        if let Some(context) = self.completed.remove(&uuid) {
            let remove_bucket = self
                .completed_expiry_index
                .get_mut(&context.closed_at)
                .is_some_and(|uuids| {
                    uuids.remove(&uuid);
                    uuids.is_empty()
                });
            if remove_bucket {
                self.completed_expiry_index.remove(&context.closed_at);
            }
        }
    }

    #[doc(hidden)]
    pub fn record_completed(&mut self, uuid: Uuid, closed_at: DateTime<Utc>, route: T) {
        self.remove_completed(uuid);
        self.completed
            .insert(uuid, CompletedResourceRoute { closed_at, route });
        self.completed_expiry_index
            .entry(closed_at)
            .or_default()
            .insert(uuid);
    }

    #[doc(hidden)]
    pub fn expire_completed(&mut self, timestamp: DateTime<Utc>, ttl: Duration) {
        while let Some((closed_at, _)) = self.completed_expiry_index.first_key_value() {
            let closed_at = *closed_at;
            if !timestamp
                .signed_duration_since(closed_at)
                .to_std()
                .is_ok_and(|age| age > ttl)
            {
                break;
            }
            let uuids = self
                .completed_expiry_index
                .remove(&closed_at)
                .expect("completed resource-route expiry bucket exists");
            for uuid in uuids {
                self.completed.remove(&uuid);
            }
        }
    }
}

impl SignalRuntimeDiagnostics {
    pub fn bind_host(&self, host: Arc<dyn crate::host::ObservabilityHost>) {
        self.recorder.bind_host(host);
    }
}

impl SignalRuntimeDiagnostics {
    pub fn with_host(self, host: Arc<dyn crate::host::ObservabilityHost>) -> Self {
        self.bind_host(host);
        self
    }
}

#[cfg(test)]
#[path = "../tests/unit/otel_signal_automatic_tests.rs"]
mod otel_signal_automatic_tests;

#[cfg(test)]
#[path = "../tests/unit/otel_signal_tests.rs"]
mod otel_signal_tests;

#[cfg(test)]
#[path = "../tests/unit/otel_partial_success_tests.rs"]
mod otel_partial_success_tests;
