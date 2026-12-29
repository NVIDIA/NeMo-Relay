// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(missing_docs)]

//! OpenTelemetry metric export for Relay metric marks.

use super::OpenTelemetryTlsConfig;

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::Duration;

use crate::host::EventSubscriberFn;
use crate::normalization::EventView;
use nemo_relay_types::api::event::{
    AttributeValue, MetricAttributes, MetricKind, MetricMeasurement, MetricValue, MetricValueType,
    ValidatedMetricMeasurement,
};
use nemo_relay_types::api::scope::ScopeType;

use opentelemetry::metrics::{Counter, Gauge, Histogram, Meter, MeterProvider as _, UpDownCounter};
use opentelemetry::{Array, InstrumentationScope, KeyValue, Value};
use opentelemetry_otlp::{
    MetricExporter as OtlpMetricExporter, Protocol, WithExportConfig, WithHttpConfig,
    WithTonicConfig,
};
use opentelemetry_sdk::error::OTelSdkResult;
use opentelemetry_sdk::metrics::data::ResourceMetrics;
use opentelemetry_sdk::metrics::exporter::PushMetricExporter;
use opentelemetry_sdk::metrics::periodic_reader_with_async_runtime::PeriodicReader;
use opentelemetry_sdk::metrics::{SdkMeterProvider, Stream, Temporality};
use opentelemetry_sdk::runtime;
use serde::{Deserialize, Serialize};
use serde_json::json;
use sha2::{Digest, Sha256};

use super::header_file::{
    HeaderFileHttpClient, HeaderFileInterceptor, HeaderFileResolver, HeaderFiles, PlaintextPolicy,
    has_configured_headers, validate_header_files, validate_header_http_endpoint_typed,
    validate_otlp_transport_typed,
};
use super::otel::{
    DEFAULT_COMPLETED_SPAN_CONTEXT_TTL, ExporterInitializationError, ExporterInitializationResult,
    OpenTelemetryError, OtlpTransport, Result, normalize_shutdown_result,
};
use super::otel_signal::{
    MAX_DYNAMIC_SIGNAL_PIPELINES, MetricMarkClassification, OtlpSignal, PartialSuccessHttpClient,
    SignalExporterRuntime, SignalResourceLineage, SignalRuntimeDiagnostics,
    automatic_otlp_http_client, automatic_protocol_is_grpc, automatic_protocol_is_unset,
    automatic_signal_endpoint, build_grpc_metadata, build_in_owned_runtime, classify_metric_mark,
    promoted_signal_resource_attributes, record_resource_pipeline_limit,
    reject_signal_header_environment, resolve_header_env, resolve_http_signal_endpoint,
    should_relog_runtime_diagnostic, signal_resource, telemetry_resource, validate_signal_headers,
    validate_telemetry_sdk_resource_attributes,
};
use super::{ExporterRuntimeDiagnostics, validate_metadata_promotion_prefixes};

#[doc(hidden)]
pub const DEFAULT_EXPORT_INTERVAL: Duration = Duration::from_secs(60);
#[doc(hidden)]
pub const DEFAULT_MAX_INSTRUMENTS: usize = 256;
#[doc(hidden)]
pub const DEFAULT_CARDINALITY_LIMIT: usize = 2_000;

/// Preferred aggregation temporality for OTLP metrics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MetricTemporality {
    /// Accumulate values from process start.
    #[default]
    Cumulative,
    /// Export values recorded since the previous collection when supported.
    Delta,
    /// Favor delta aggregation for counters and histograms to reduce memory.
    LowMemory,
}

impl MetricTemporality {
    /// Return the canonical config value.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Cumulative => "cumulative",
            Self::Delta => "delta",
            Self::LowMemory => "low_memory",
        }
    }

    #[doc(hidden)]
    pub fn sdk(self) -> Temporality {
        match self {
            Self::Cumulative => Temporality::Cumulative,
            Self::Delta => Temporality::Delta,
            Self::LowMemory => Temporality::LowMemory,
        }
    }
}

impl std::str::FromStr for MetricTemporality {
    type Err = String;

    fn from_str(value: &str) -> std::result::Result<Self, Self::Err> {
        match value.trim().to_ascii_lowercase().as_str() {
            "cumulative" => Ok(Self::Cumulative),
            "delta" => Ok(Self::Delta),
            "low_memory" | "lowmemory" => Ok(Self::LowMemory),
            other => Err(format!(
                "invalid metric temporality {other:?}; expected cumulative, delta, or low_memory"
            )),
        }
    }
}

/// Configuration for an OTLP metric subscriber.
#[derive(Debug, Clone)]
pub struct OpenTelemetryMetricConfig {
    pub endpoint: String,
    pub headers: HashMap<String, String>,
    pub header_env: HashMap<String, String>,
    pub header_file: HeaderFiles,
    pub tls: Option<OpenTelemetryTlsConfig>,
    pub plaintext: PlaintextPolicy,
    pub resource_attributes: HashMap<String, String>,
    pub service_name: Option<String>,
    pub promote_resource_metadata_prefixes: Vec<String>,
    pub service_namespace: Option<String>,
    pub service_version: Option<String>,
    pub instrumentation_scope: String,
    pub timeout: Duration,
    pub transport: OtlpTransport,
    pub export_interval: Duration,
    pub temporality: MetricTemporality,
    pub max_instruments: usize,
    pub cardinality_limit: usize,
    pub diagnostic_field: Option<String>,
    pub automatic: bool,
}

impl OpenTelemetryMetricConfig {
    /// Create a metric exporter for a required OTLP endpoint.
    #[doc(hidden)]
    pub fn new(endpoint: impl Into<String>) -> Self {
        Self {
            endpoint: endpoint.into(),
            headers: HashMap::new(),
            header_env: HashMap::new(),
            header_file: HashMap::new(),
            tls: None,
            plaintext: PlaintextPolicy::LoopbackOnly,
            resource_attributes: HashMap::new(),
            service_name: None,
            promote_resource_metadata_prefixes: Vec::new(),
            service_namespace: None,
            service_version: None,
            instrumentation_scope: "opentelemetry".to_string(),
            timeout: Duration::from_secs(3),
            transport: OtlpTransport::HttpBinary,
            export_interval: DEFAULT_EXPORT_INTERVAL,
            temporality: MetricTemporality::Cumulative,
            max_instruments: DEFAULT_MAX_INSTRUMENTS,
            cardinality_limit: DEFAULT_CARDINALITY_LIMIT,
            diagnostic_field: None,
            automatic: false,
        }
    }

    #[doc(hidden)]
    pub fn from_automatic_configuration() -> Self {
        Self {
            endpoint: "<environment>".to_string(),
            automatic: true,
            ..Self::new("")
        }
    }

    /// Select the OTLP transport.
    pub fn with_transport(mut self, transport: OtlpTransport) -> Self {
        self.transport = transport;
        self
    }

    /// Add an exporter header or gRPC metadata entry.
    pub fn with_header(mut self, key: impl Into<String>, value: impl Into<String>) -> Self {
        self.headers.insert(key.into(), value.into());
        self
    }

    /// Map an exporter header name to the environment variable supplying its value.
    pub fn with_header_env(mut self, key: impl Into<String>, variable: impl Into<String>) -> Self {
        self.header_env.insert(key.into(), variable.into());
        self
    }

    /// Allows plain HTTP to any host; data and configured headers travel unencrypted.
    pub fn with_allow_insecure(mut self, allow_insecure: bool) -> Self {
        self.plaintext = PlaintextPolicy::from_allow_insecure(allow_insecure);
        self
    }

    #[doc(hidden)]
    pub fn with_plaintext_policy(mut self, plaintext: PlaintextPolicy) -> Self {
        self.plaintext = plaintext;
        self
    }

    /// Sets the certificate and private key file paths for this endpoint.
    pub fn with_tls(mut self, tls: OpenTelemetryTlsConfig) -> Self {
        self.tls = Some(tls);
        self
    }

    #[doc(hidden)]
    pub fn with_header_file(mut self, key: impl Into<String>, path: impl Into<String>) -> Self {
        self.header_file.insert(key.into(), path.into());
        self
    }

    /// Add an OpenTelemetry resource attribute.
    pub fn with_resource_attribute(
        mut self,
        key: impl Into<String>,
        value: impl Into<String>,
    ) -> Self {
        self.resource_attributes.insert(key.into(), value.into());
        self
    }

    /// Promote matching root-scope Event metadata to OTLP resource attributes.
    pub fn with_promote_resource_metadata_prefixes<I, S>(mut self, prefixes: I) -> Self
    where
        I: IntoIterator<Item = S>,
        S: Into<String>,
    {
        self.promote_resource_metadata_prefixes = prefixes.into_iter().map(Into::into).collect();
        self
    }

    /// Set the `service.name` resource attribute.
    pub fn with_service_name(mut self, service_name: impl Into<String>) -> Self {
        self.service_name = Some(service_name.into());
        self
    }

    /// Set the optional `service.namespace` resource attribute.
    pub fn with_service_namespace(mut self, namespace: impl Into<String>) -> Self {
        self.service_namespace = Some(namespace.into());
        self
    }

    /// Set the optional `service.version` resource attribute.
    pub fn with_service_version(mut self, version: impl Into<String>) -> Self {
        self.service_version = Some(version.into());
        self
    }

    /// Set the instrumentation scope name.
    pub fn with_instrumentation_scope(mut self, scope: impl Into<String>) -> Self {
        self.instrumentation_scope = scope.into();
        self
    }

    /// Set the OTLP request timeout.
    pub fn with_timeout(mut self, timeout: Duration) -> Self {
        self.timeout = timeout;
        self
    }

    /// Set the interval between metric collections.
    pub fn with_export_interval(mut self, interval: Duration) -> Self {
        self.export_interval = interval;
        self
    }

    /// Set the preferred aggregation temporality.
    pub fn with_temporality(mut self, temporality: MetricTemporality) -> Self {
        self.temporality = temporality;
        self
    }

    /// Set the maximum number of distinct instrument names retained by this endpoint.
    pub fn with_max_instruments(mut self, max_instruments: usize) -> Self {
        self.max_instruments = max_instruments;
        self
    }

    /// Set the SDK series cardinality limit per instrument.
    pub fn with_cardinality_limit(mut self, cardinality_limit: usize) -> Self {
        self.cardinality_limit = cardinality_limit;
        self
    }

    #[doc(hidden)]
    pub fn validate(&self) -> ExporterInitializationResult<()> {
        if self.endpoint.trim().is_empty() {
            return Err(OpenTelemetryError::ExporterBuild(
                "endpoint must be a nonblank string".to_string(),
            )
            .into());
        }
        if self.timeout.is_zero() {
            return Err(OpenTelemetryError::ExporterBuild(
                "timeout must be greater than 0".to_string(),
            )
            .into());
        }
        if self.export_interval.is_zero() {
            return Err(OpenTelemetryError::ExporterBuild(
                "export_interval must be greater than 0".to_string(),
            )
            .into());
        }
        if self.max_instruments == 0 {
            return Err(OpenTelemetryError::ExporterBuild(
                "max_instruments must be greater than 0".to_string(),
            )
            .into());
        }
        if self.cardinality_limit == 0 {
            return Err(OpenTelemetryError::ExporterBuild(
                "cardinality_limit must be greater than 0".to_string(),
            )
            .into());
        }
        if self.cardinality_limit == usize::MAX {
            return Err(OpenTelemetryError::ExporterBuild(
                "cardinality_limit must be less than usize::MAX".to_string(),
            )
            .into());
        }
        if self.automatic {
            let endpoint = automatic_signal_endpoint("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT")?
                .ok_or_else(|| {
                    ExporterInitializationError::InvalidEndpoint(
                        "automatic metric exporter requires a nonblank OTLP endpoint".to_string(),
                    )
                })?;
            validate_otlp_transport_typed(&endpoint, &self.plaintext, "metric")
                .map_err(ExporterInitializationError::from)?;
        } else {
            validate_metadata_promotion_prefixes(&self.promote_resource_metadata_prefixes)
                .map_err(OpenTelemetryError::InvalidMetadataPromotionPrefixes)?;
            validate_telemetry_sdk_resource_attributes(&self.resource_attributes)?;
            reject_signal_header_environment("OTEL_EXPORTER_OTLP_METRICS_HEADERS")?;
            validate_signal_headers(&self.headers)?;
            if has_configured_headers(&self.headers, &self.header_env, &self.header_file) {
                validate_header_http_endpoint_typed(&self.endpoint, &self.plaintext)
                    .map_err(ExporterInitializationError::from)?;
            }
        }
        Ok(())
    }
}

/// Resolve an OTLP/HTTP endpoint for the metrics signal.
pub fn resolve_http_metric_endpoint(endpoint: &str) -> Cow<'_, str> {
    resolve_http_signal_endpoint(endpoint, "metrics")
}

/// OpenTelemetry metric-backed Relay event subscriber.
#[derive(Clone)]
pub struct OpenTelemetryMetricSubscriber {
    inner: Arc<MetricSubscriberInner>,
}

struct MetricSubscriberInner {
    host: crate::host::HostCell,
    // Drop instruments and meter before the provider, then stop its runtime.
    _processor: Arc<Mutex<MetricEventProcessor>>,
    router: Arc<MetricRouter>,
    provider: SdkMeterProvider,
    dynamic_pipelines: Arc<Mutex<HashMap<String, DynamicMetricPipeline>>>,
    delivery_diagnostics: Arc<MetricDeliveryDiagnostics>,
    runtime_diagnostics: SignalRuntimeDiagnostics,
    subscriber: EventSubscriberFn,
    _runtime: SignalExporterRuntime,
}

impl Drop for MetricSubscriberInner {
    fn drop(&mut self) {
        // Drain Relay delivery before the provider collects and exports final metric state.
        let _ = self.host_ref().flush_subscribers();
        let _ = shutdown_metric_providers(
            self.provider.clone(),
            dynamic_metric_providers(&self.dynamic_pipelines),
        );
    }
}

#[derive(Clone)]
struct MetricProcessorHandle {
    processor: Arc<Mutex<MetricEventProcessor>>,
    recovery_warned: Arc<AtomicBool>,
}

struct DynamicMetricPipeline {
    provider: SdkMeterProvider,
    handle: MetricProcessorHandle,
    _runtime: SignalExporterRuntime,
}

struct MetricRouter {
    base: MetricProcessorHandle,
    dynamic_pipelines: Arc<Mutex<HashMap<String, DynamicMetricPipeline>>>,
    lineage: Mutex<SignalResourceLineage<String>>,
    config: OpenTelemetryMetricConfig,
    instrumentation_scope: String,
    delivery_diagnostics: Arc<MetricDeliveryDiagnostics>,
    runtime_diagnostics: SignalRuntimeDiagnostics,
}

impl MetricRouter {
    fn route(&self, event: &EventView<'_>) -> MetricProcessorHandle {
        let root_route = || {
            promoted_signal_resource_attributes(
                event,
                &self.config.promote_resource_metadata_prefixes,
                self.config.service_name.as_deref(),
                self.config.service_namespace.as_deref(),
                self.config.service_version.as_deref(),
                &self.config.resource_attributes,
                &self.runtime_diagnostics,
            )
            .and_then(|(key, attributes)| {
                match ensure_dynamic_metric_pipeline(
                    &self.dynamic_pipelines,
                    &self.config,
                    &self.instrumentation_scope,
                    attributes,
                    Arc::clone(&self.delivery_diagnostics),
                    self.runtime_diagnostics.clone(),
                    &key,
                ) {
                    Ok(true) => Some(key),
                    Ok(false) => None,
                    Err(error) => {
                        let count = self.runtime_diagnostics.record(
                            "otel.resource_metadata_pipeline_build_failed",
                            format!(
                                "OpenTelemetry metric resource pipeline was not created: {error}"
                            ),
                            1,
                        );
                        if should_relog_runtime_diagnostic(count) {
                            log::warn!(
                                target: "nemo_relay.observability",
                                event = "otel_resource_metadata_pipeline_build_failed";
                                "OpenTelemetry metric resource metadata pipeline was not created: {error}"
                            );
                        }
                        None
                    }
                }
            })
        };
        let route = self
            .lineage
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
            .process(
                event,
                DEFAULT_COMPLETED_SPAN_CONTEXT_TTL,
                &self.runtime_diagnostics,
                root_route,
            );
        route
            .and_then(|key| {
                self.dynamic_pipelines
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .get(&key)
                    .map(|pipeline| pipeline.handle.clone())
            })
            .unwrap_or_else(|| self.base.clone())
    }

    fn process_validated(
        &self,
        event: &EventView<'_>,
        measurements: &[ValidatedMetricMeasurement],
    ) {
        let handle = self.route(event);
        let mut processor = lock_metric_processor(&handle.processor, &handle.recovery_warned);
        processor.process_validated(event, measurements);
    }

    fn process(&self, event: &EventView<'_>) {
        let handle = self.route(event);
        let mut processor = lock_metric_processor(&handle.processor, &handle.recovery_warned);
        processor.process(event);
    }
}

impl OpenTelemetryMetricSubscriber {
    /// Build an OTLP metric subscriber with an independently owned provider.
    #[doc(hidden)]
    pub fn new(config: OpenTelemetryMetricConfig) -> Result<Self> {
        Self::new_with_runtime_diagnostics(config).map_err(OpenTelemetryError::from)
    }

    #[doc(hidden)]
    pub fn new_for_plugin(
        mut config: OpenTelemetryMetricConfig,
        endpoint_index: usize,
    ) -> Result<Self> {
        config.diagnostic_field = Some(format!(
            "opentelemetry.metrics.endpoints[{endpoint_index}].endpoint"
        ));
        Self::new_with_runtime_diagnostics(config).map_err(OpenTelemetryError::from)
    }

    #[doc(hidden)]
    pub fn new_from_automatic_configuration_for_plugin(
        plaintext: PlaintextPolicy,
    ) -> ExporterInitializationResult<Self> {
        super::otel_signal::validate_automatic_header_environment(
            "OTEL_EXPORTER_OTLP_METRICS_HEADERS",
        )?;
        let mut config = OpenTelemetryMetricConfig::from_automatic_configuration()
            .with_plaintext_policy(plaintext);
        config.diagnostic_field = Some("opentelemetry.automatic.metrics".to_string());
        Self::new_with_runtime_diagnostics(config)
    }

    #[doc(hidden)]
    pub fn new_with_runtime_diagnostics(
        mut config: OpenTelemetryMetricConfig,
    ) -> ExporterInitializationResult<Self> {
        config.validate()?;
        if !config.automatic {
            validate_header_files(&config.headers, &config.header_env, &config.header_file)
                .map_err(OpenTelemetryError::ExporterBuild)?;
            config.headers = resolve_header_env(&config.headers, &config.header_env)?;
            validate_signal_headers(&config.headers)?;
        }
        let instrumentation_scope = config.instrumentation_scope.clone();
        let max_instruments = config.max_instruments;
        let cardinality_limit = config.cardinality_limit;
        let runtime_diagnostics = SignalRuntimeDiagnostics::new(config.diagnostic_field.clone());
        let delivery_diagnostics = Arc::new(MetricDeliveryDiagnostics::new(
            config.endpoint.clone(),
            runtime_diagnostics.clone(),
        ));
        let provider_diagnostics = Arc::clone(&delivery_diagnostics);
        let provider_config = config.clone();
        let (provider, runtime) = build_in_owned_runtime("nemo-relay-otlp-metrics", move || {
            build_metric_provider(&provider_config, provider_diagnostics, None)
        })?;
        let meter = provider
            .meter_with_scope(InstrumentationScope::builder(instrumentation_scope.clone()).build());
        let processor = Arc::new(Mutex::new(
            MetricEventProcessor::new_with_runtime_diagnostics(
                meter,
                max_instruments,
                cardinality_limit,
                runtime_diagnostics.clone(),
            ),
        ));
        let processor_lock_recovery_warned = Arc::new(AtomicBool::new(false));
        let dynamic_pipelines = Arc::new(Mutex::new(HashMap::new()));
        let router = Arc::new(MetricRouter {
            base: MetricProcessorHandle {
                processor: Arc::clone(&processor),
                recovery_warned: processor_lock_recovery_warned,
            },
            dynamic_pipelines: Arc::clone(&dynamic_pipelines),
            lineage: Mutex::new(SignalResourceLineage::new()),
            config,
            instrumentation_scope,
            delivery_diagnostics: Arc::clone(&delivery_diagnostics),
            runtime_diagnostics: runtime_diagnostics.clone(),
        });
        let callback_router = Arc::clone(&router);
        let host = crate::host::HostCell::default();
        let callback_host = host.clone();
        let subscriber: EventSubscriberFn = Arc::new(move |event| {
            let runtime_host = callback_host.get();
            let event = &EventView::new(event, runtime_host.as_ref());
            callback_router.process(event);
        });
        Ok(Self {
            inner: Arc::new(MetricSubscriberInner {
                host,
                _processor: processor,
                router,
                provider,
                dynamic_pipelines,
                delivery_diagnostics,
                runtime_diagnostics,
                subscriber,
                _runtime: runtime,
            }),
        })
    }

    /// Return the raw Relay subscriber callback.
    pub fn subscriber(&self) -> EventSubscriberFn {
        Arc::clone(&self.inner.subscriber)
    }

    /// Return a bounded snapshot of runtime diagnostics for this subscriber.
    pub fn runtime_diagnostics(&self) -> ExporterRuntimeDiagnostics {
        self.inner.runtime_diagnostics.snapshot()
    }

    #[doc(hidden)]
    pub fn process_validated(
        &self,
        event: &EventView<'_>,
        measurements: &[ValidatedMetricMeasurement],
    ) {
        self.inner.router.process_validated(event, measurements);
    }

    /// Register the subscriber globally.
    pub fn register(&self, name: &str) -> Result<()> {
        self.host_ref()
            .register_subscriber(name, self.subscriber())?;
        Ok(())
    }

    /// Deregister a previously registered subscriber.
    pub fn deregister(&self, name: &str) -> Result<bool> {
        Ok(self.host_ref().deregister_subscriber(name)?)
    }

    /// Collect and export current metric aggregates immediately.
    ///
    /// This is a synchronous completion barrier; call it from a blocking task in async code.
    #[doc(hidden)]
    pub fn force_flush(&self) -> Result<()> {
        self.host_ref().flush_subscribers()?;
        flush_metric_providers(
            self.inner.provider.clone(),
            dynamic_metric_providers(&self.inner.dynamic_pipelines),
        )
        .map_err(|error| OpenTelemetryError::MetricProvider(error.to_string()))
    }

    /// Shut down the meter provider, including its final collection.
    ///
    /// Deregister this subscriber before calling shutdown.
    /// This waits for the final collection and export and should run in a blocking task in async
    /// code.
    pub fn shutdown(&self) -> Result<()> {
        let barrier = self
            .host_ref()
            .flush_subscribers()
            .map_err(OpenTelemetryError::Core);
        let provider = self.shutdown_provider();
        barrier.and(provider)
    }

    #[doc(hidden)]
    pub fn shutdown_provider(&self) -> Result<()> {
        shutdown_metric_providers(
            self.inner.provider.clone(),
            dynamic_metric_providers(&self.inner.dynamic_pipelines),
        )
        .map_err(OpenTelemetryError::MetricProvider)
    }

    #[doc(hidden)]
    pub fn delivery_failure_summary(&self) -> Option<String> {
        self.inner.delivery_diagnostics.failure_summary()
    }
}

fn dynamic_metric_providers(
    pipelines: &Mutex<HashMap<String, DynamicMetricPipeline>>,
) -> Vec<SdkMeterProvider> {
    pipelines
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .values()
        .map(|pipeline| pipeline.provider.clone())
        .collect()
}

pub(crate) fn flush_metric_providers(
    provider: SdkMeterProvider,
    dynamic_providers: Vec<SdkMeterProvider>,
) -> std::result::Result<(), String> {
    let mut errors = Vec::new();
    if let Err(error) = provider.force_flush() {
        errors.push(error.to_string());
    }
    for provider in dynamic_providers {
        if let Err(error) = provider.force_flush() {
            errors.push(error.to_string());
        }
    }
    errors.into_iter().next().map_or(Ok(()), Err)
}

pub(crate) fn shutdown_metric_providers(
    provider: SdkMeterProvider,
    dynamic_providers: Vec<SdkMeterProvider>,
) -> std::result::Result<(), String> {
    let mut dynamic_errors = Vec::new();
    for provider in dynamic_providers {
        if let Err(error) = normalize_shutdown_result(provider.shutdown()) {
            dynamic_errors.push(error.to_string());
        }
    }
    normalize_shutdown_result(provider.shutdown()).map_err(|error| error.to_string())?;
    dynamic_errors.into_iter().next().map_or(Ok(()), Err)
}

pub(crate) fn build_automatic_metric_exporter(
    diagnostics: &SignalRuntimeDiagnostics,
) -> ExporterInitializationResult<OtlpMetricExporter> {
    let builder = OtlpMetricExporter::builder();
    Ok(
        if automatic_protocol_is_unset("OTEL_EXPORTER_OTLP_METRICS_PROTOCOL") {
            builder
                .with_http()
                .with_protocol(Protocol::HttpBinary)
                .with_http_client(PartialSuccessHttpClient {
                    inner: automatic_otlp_http_client("METRICS")?,
                    signal: OtlpSignal::Metrics,
                    diagnostics: diagnostics.clone(),
                })
                .build()
                .map_err(|error| OpenTelemetryError::ExporterBuild(error.to_string()))?
        } else if automatic_protocol_is_grpc("OTEL_EXPORTER_OTLP_METRICS_PROTOCOL") {
            let mut builder = builder.with_tonic();
            if let Some(tls) = super::otel_signal::automatic_otlp_grpc_tls("METRICS")? {
                builder = builder.with_tls_config(tls);
            }
            builder
                .build()
                .map_err(|error| OpenTelemetryError::ExporterBuild(error.to_string()))?
        } else {
            builder
                .with_http()
                .with_http_client(PartialSuccessHttpClient {
                    inner: automatic_otlp_http_client("METRICS")?,
                    signal: OtlpSignal::Metrics,
                    diagnostics: diagnostics.clone(),
                })
                .build()
                .map_err(|error| OpenTelemetryError::ExporterBuild(error.to_string()))?
        },
    )
}

pub(crate) fn build_metric_exporter(
    config: &OpenTelemetryMetricConfig,
    diagnostics: &SignalRuntimeDiagnostics,
) -> ExporterInitializationResult<OtlpMetricExporter> {
    let exporter = if config.automatic {
        build_automatic_metric_exporter(diagnostics)?
    } else {
        let temporality = config.temporality.sdk();
        match config.transport {
            OtlpTransport::HttpBinary => {
                let mut builder = OtlpMetricExporter::builder()
                    .with_http()
                    .with_protocol(Protocol::HttpBinary)
                    .with_temporality(temporality)
                    .with_timeout(config.timeout)
                    .with_endpoint(resolve_http_metric_endpoint(&config.endpoint).into_owned());
                let client = config
                    .tls
                    .clone()
                    .unwrap_or_default()
                    .http_client(&config.endpoint, Some(config.timeout))?;
                builder = if config.header_file.is_empty() {
                    builder.with_http_client(PartialSuccessHttpClient {
                        inner: client,
                        signal: OtlpSignal::Metrics,
                        diagnostics: diagnostics.clone(),
                    })
                } else {
                    builder.with_http_client(PartialSuccessHttpClient {
                        inner: HeaderFileHttpClient::new(
                            client,
                            HeaderFileResolver::new(config.header_file.clone()),
                            config.plaintext.clone(),
                        ),
                        signal: OtlpSignal::Metrics,
                        diagnostics: diagnostics.clone(),
                    })
                };
                if !config.headers.is_empty() {
                    builder = builder.with_headers(config.headers.clone());
                }
                builder
                    .build()
                    .map_err(|error| OpenTelemetryError::ExporterBuild(error.to_string()))?
            }
            OtlpTransport::Grpc => {
                let mut builder = OtlpMetricExporter::builder()
                    .with_tonic()
                    .with_protocol(Protocol::Grpc)
                    .with_temporality(temporality)
                    .with_timeout(config.timeout)
                    .with_endpoint(config.endpoint.clone());
                if config
                    .endpoint
                    .trim()
                    .parse::<reqwest::Url>()
                    .is_ok_and(|url| url.scheme() == "https")
                {
                    builder = builder.with_tls_config(
                        config
                            .tls
                            .clone()
                            .unwrap_or_default()
                            .grpc_config(&config.endpoint)?,
                    );
                } else if let Some(tls) = &config.tls {
                    tls.validate(&config.endpoint)?;
                }
                if !config.headers.is_empty() {
                    builder = builder.with_metadata(build_grpc_metadata(&config.headers)?);
                }
                if !config.header_file.is_empty() {
                    builder = builder.with_interceptor(HeaderFileInterceptor::new(
                        HeaderFileResolver::new(config.header_file.clone()),
                    ));
                }
                builder
                    .build()
                    .map_err(|error| OpenTelemetryError::ExporterBuild(error.to_string()))?
            }
        }
    };
    Ok(exporter)
}

pub(crate) fn build_metric_provider(
    config: &OpenTelemetryMetricConfig,
    diagnostics: Arc<MetricDeliveryDiagnostics>,
    resource_attributes: Option<Vec<KeyValue>>,
) -> ExporterInitializationResult<SdkMeterProvider> {
    let exporter = build_metric_exporter(config, &diagnostics.runtime_diagnostics)?;

    let exporter = DiagnosticMetricExporter {
        inner: exporter,
        diagnostics,
    };
    let mut reader = PeriodicReader::builder(exporter, runtime::Tokio);
    if !config.automatic {
        reader = reader.with_interval(config.export_interval);
    }
    let reader = reader.build();
    let cardinality_limit = config.cardinality_limit;
    Ok(SdkMeterProvider::builder()
        .with_resource(if config.automatic {
            opentelemetry_sdk::Resource::builder().build()
        } else if let Some(attributes) = resource_attributes {
            telemetry_resource(attributes)
        } else {
            signal_resource(
                config.service_name.as_deref(),
                config.service_namespace.as_deref(),
                config.service_version.as_deref(),
                &config.resource_attributes,
            )
        })
        .with_reader(reader)
        .with_view(move |instrument| {
            Stream::builder()
                .with_name(instrument.name().to_string())
                .with_cardinality_limit(cardinality_limit)
                .build()
                .ok()
        })
        .build())
}

/// Return false at capacity so callers route through the configured base provider.
fn ensure_dynamic_metric_pipeline(
    pipelines: &Mutex<HashMap<String, DynamicMetricPipeline>>,
    config: &OpenTelemetryMetricConfig,
    instrumentation_scope: &str,
    attributes: Vec<KeyValue>,
    diagnostics: Arc<MetricDeliveryDiagnostics>,
    runtime_diagnostics: SignalRuntimeDiagnostics,
    key: &str,
) -> Result<bool> {
    let mut pipelines = pipelines
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if pipelines.contains_key(key) {
        return Ok(true);
    }
    if pipelines.len() >= MAX_DYNAMIC_SIGNAL_PIPELINES {
        record_resource_pipeline_limit(&runtime_diagnostics, "metrics");
        return Ok(false);
    }
    let config = config.clone();
    let max_instruments = config.max_instruments;
    let cardinality_limit = config.cardinality_limit;
    let (provider, runtime) =
        build_in_owned_runtime("nemo-relay-otlp-metrics-resource", move || {
            build_metric_provider(&config, diagnostics, Some(attributes))
        })?;
    let meter = provider
        .meter_with_scope(InstrumentationScope::builder(instrumentation_scope.to_string()).build());
    let handle = MetricProcessorHandle {
        processor: Arc::new(Mutex::new(
            MetricEventProcessor::new_with_runtime_diagnostics(
                meter,
                max_instruments,
                cardinality_limit,
                runtime_diagnostics,
            ),
        )),
        recovery_warned: Arc::new(AtomicBool::new(false)),
    };
    pipelines.insert(
        key.to_string(),
        DynamicMetricPipeline {
            provider,
            handle,
            _runtime: runtime,
        },
    );
    Ok(true)
}

#[derive(Debug)]
#[doc(hidden)]
pub struct DiagnosticMetricExporter<E> {
    pub inner: E,
    pub diagnostics: Arc<MetricDeliveryDiagnostics>,
}

#[derive(Debug)]
#[doc(hidden)]
pub struct MetricDeliveryDiagnostics {
    pub endpoint: String,
    pub runtime_diagnostics: SignalRuntimeDiagnostics,
    pub export_failures: AtomicU64,
}

impl MetricDeliveryDiagnostics {
    #[doc(hidden)]
    pub fn new(endpoint: String, runtime_diagnostics: SignalRuntimeDiagnostics) -> Self {
        Self {
            endpoint,
            runtime_diagnostics,
            export_failures: AtomicU64::new(0),
        }
    }

    #[doc(hidden)]
    pub fn failure_summary(&self) -> Option<String> {
        let failures = self.export_failures.load(Ordering::Relaxed);
        (failures > 0).then(|| format!("otel.metrics_export_failed ({failures})"))
    }

    #[doc(hidden)]
    pub fn record_export_failure(&self, error: &impl std::fmt::Display) -> u64 {
        let failure_count = self.export_failures.fetch_add(1, Ordering::Relaxed) + 1;
        self.runtime_diagnostics.record(
            "otel.metrics_export_failed",
            format!(
                "OpenTelemetry metric export to endpoint {} failed: {error}",
                self.endpoint
            ),
            1,
        );
        failure_count
    }
}

fn exported_data_points(metrics: &ResourceMetrics) -> u64 {
    use opentelemetry_sdk::metrics::data::{AggregatedMetrics, MetricData};

    fn count<T>(data: &MetricData<T>) -> usize {
        match data {
            MetricData::Gauge(gauge) => gauge.data_points().count(),
            MetricData::Sum(sum) => sum.data_points().count(),
            MetricData::Histogram(histogram) => histogram.data_points().count(),
            MetricData::ExponentialHistogram(histogram) => histogram.data_points().count(),
        }
    }

    metrics
        .scope_metrics()
        .flat_map(|scope| scope.metrics())
        .map(|metric| match metric.data() {
            AggregatedMetrics::F64(data) => count(data) as u64,
            AggregatedMetrics::I64(data) => count(data) as u64,
            AggregatedMetrics::U64(data) => count(data) as u64,
        })
        .sum()
}

impl<E: PushMetricExporter> PushMetricExporter for DiagnosticMetricExporter<E> {
    async fn export(&self, metrics: &ResourceMetrics) -> OTelSdkResult {
        let result = OtlpSignal::Metrics
            .with_batch_size(exported_data_points(metrics), self.inner.export(metrics))
            .await;
        if let Err(error) = &result {
            self.diagnostics
                .runtime_diagnostics
                .record_export_failure(error, "OpenTelemetry metric batch export failed");
            let failure_count = self.diagnostics.record_export_failure(error);
            if should_relog_runtime_diagnostic(failure_count) {
                log::error!(
                    target: "nemo_relay.observability",
                    event = "otel_metrics_export_failed",
                    endpoint = self.diagnostics.endpoint.as_str();
                    "OpenTelemetry metric export failed: {error}"
                );
            }
        }
        result
    }

    fn force_flush(&self) -> OTelSdkResult {
        self.inner.force_flush()
    }

    fn shutdown_with_timeout(&self, timeout: Duration) -> OTelSdkResult {
        let result = self.inner.shutdown_with_timeout(timeout);
        if result.is_ok() && self.diagnostics.runtime_diagnostics.has_plugin_mirror() {
            let failures = self.diagnostics.export_failures.load(Ordering::Relaxed);
            if failures > 0 {
                return Err(opentelemetry_sdk::error::OTelSdkError::InternalFailure(
                    format!(
                        "{}: otel.metrics_export_failed ({failures})",
                        crate::host::OTEL_RUNTIME_DELIVERY_FAILURE_MARKER
                    ),
                ));
            }
        }
        result
    }

    fn temporality(&self) -> Temporality {
        self.inner.temporality()
    }
}

#[derive(Debug, Clone)]
#[doc(hidden)]
pub struct MetricDescriptor {
    pub kind: MetricKind,
    pub value_type: MetricValueType,
    pub unit: Option<String>,
    pub description: Option<String>,
    pub boundaries: Option<Vec<f64>>,
}

impl MetricDescriptor {
    #[doc(hidden)]
    pub fn from_measurement(measurement: &ValidatedMetricMeasurement) -> Self {
        Self {
            kind: measurement.descriptor.kind,
            value_type: measurement.value.value_type(),
            unit: measurement.descriptor.unit.clone(),
            description: measurement.descriptor.description.clone(),
            boundaries: measurement
                .descriptor
                .boundaries
                .as_ref()
                .map(|boundaries| boundaries.values()),
        }
    }

    #[doc(hidden)]
    pub fn has_same_identity(&self, other: &Self) -> bool {
        // Description and boundaries are advisory OpenTelemetry fields. The first
        // descriptor to create an instrument supplies them for that process.
        self.kind == other.kind && self.value_type == other.value_type && self.unit == other.unit
    }
}

#[doc(hidden)]
pub enum CachedInstrument {
    U64Counter(Counter<u64>),
    F64Counter(Counter<f64>),
    I64UpDownCounter(UpDownCounter<i64>),
    F64UpDownCounter(UpDownCounter<f64>),
    U64Gauge(Gauge<u64>),
    I64Gauge(Gauge<i64>),
    F64Gauge(Gauge<f64>),
    U64Histogram(Histogram<u64>),
    F64Histogram(Histogram<f64>),
}

#[doc(hidden)]
pub struct InstrumentEntry {
    pub descriptor: MetricDescriptor,
    pub instrument: CachedInstrument,
    pub attribute_sets: HashSet<[u8; 32]>,
}

#[doc(hidden)]
pub struct MetricEventProcessor {
    pub meter: Meter,
    pub instruments: HashMap<String, InstrumentEntry>,
    pub max_instruments: usize,
    pub rejected_marks: u64,
    pub runtime_diagnostics: SignalRuntimeDiagnostics,
    pub cardinality_limit: usize,
}

impl MetricEventProcessor {
    #[doc(hidden)]
    pub fn new(
        meter: Meter,
        max_instruments: usize,
        diagnostic_field: Option<String>,
        cardinality_limit: usize,
    ) -> Self {
        Self::new_with_runtime_diagnostics(
            meter,
            max_instruments,
            cardinality_limit,
            SignalRuntimeDiagnostics::new(diagnostic_field),
        )
    }

    #[doc(hidden)]
    pub fn new_with_runtime_diagnostics(
        meter: Meter,
        max_instruments: usize,
        cardinality_limit: usize,
        runtime_diagnostics: SignalRuntimeDiagnostics,
    ) -> Self {
        Self {
            meter,
            instruments: HashMap::new(),
            max_instruments,
            rejected_marks: 0,
            runtime_diagnostics,
            cardinality_limit,
        }
    }

    #[doc(hidden)]
    pub fn process(&mut self, event: &EventView<'_>) {
        if let Some(measurement) = gen_ai_stream_time_to_first_chunk_measurement(event) {
            self.process_validated(event, &[measurement]);
        }
        self.process_classification(event, classify_metric_mark(event));
    }

    #[doc(hidden)]
    pub fn process_classification(
        &mut self,
        event: &EventView<'_>,
        classification: MetricMarkClassification,
    ) {
        let measurements = match classification {
            MetricMarkClassification::NotMetric => return,
            MetricMarkClassification::Valid(measurements) => measurements,
            MetricMarkClassification::Invalid(error) => {
                self.reject(event, MetricRejection::InvalidEnvelope, error);
                return;
            }
        };
        self.process_validated(event, &measurements);
    }

    #[doc(hidden)]
    pub fn process_validated(
        &mut self,
        event: &EventView<'_>,
        measurements: &[ValidatedMetricMeasurement],
    ) {
        if let Err(error) = self.record_envelope(measurements) {
            self.reject(event, error.kind, error.message);
        }
    }

    #[doc(hidden)]
    pub fn record_envelope(
        &mut self,
        measurements: &[ValidatedMetricMeasurement],
    ) -> std::result::Result<(), MetricRecordError> {
        let mut proposed: HashMap<String, (&ValidatedMetricMeasurement, MetricDescriptor)> =
            HashMap::new();
        for measurement in measurements {
            let key = measurement.descriptor.descriptor_key();
            let descriptor = MetricDescriptor::from_measurement(measurement);
            if let Some(existing) = self.instruments.get(&key)
                && !existing.descriptor.has_same_identity(&descriptor)
            {
                return Err(MetricRecordError::new(
                    MetricRejection::DescriptorConflict,
                    format!(
                        "metric {:?} conflicts with its existing instrument descriptor",
                        measurement.descriptor.name.as_str()
                    ),
                ));
            }
            proposed.entry(key).or_insert((measurement, descriptor));
        }

        let new_count = proposed
            .keys()
            .filter(|key| !self.instruments.contains_key(*key))
            .count();
        if self.instruments.len().saturating_add(new_count) > self.max_instruments {
            return Err(MetricRecordError::new(
                MetricRejection::InstrumentLimit,
                format!(
                    "metric mark exceeds the endpoint limit of {} distinct instruments",
                    self.max_instruments
                ),
            ));
        }

        for (key, (_measurement, descriptor)) in proposed {
            if !self.instruments.contains_key(&key) {
                let instrument = build_instrument(&self.meter, &key, &descriptor);
                self.instruments.insert(
                    key,
                    InstrumentEntry {
                        descriptor,
                        instrument,
                        attribute_sets: HashSet::new(),
                    },
                );
            }
        }

        for measurement in measurements {
            let key = measurement.descriptor.descriptor_key();
            let entry = self
                .instruments
                .get_mut(&key)
                .expect("metric instrument was preflighted and constructed");
            if let Some(attribute_fingerprint) =
                metric_attribute_set_fingerprint(&measurement.attributes)
                && !entry.attribute_sets.contains(&attribute_fingerprint)
            {
                if entry.attribute_sets.len() >= self.cardinality_limit {
                    self.runtime_diagnostics.record(
                        "otel.metric_cardinality_limit",
                        format!(
                            "OpenTelemetry metric {:?} exceeded the endpoint cardinality limit of {}; additional attribute sets use the SDK overflow series",
                            measurement.descriptor.name.as_str(),
                            self.cardinality_limit
                        ),
                        1,
                    );
                } else {
                    entry.attribute_sets.insert(attribute_fingerprint);
                }
            }
            record_measurement(&entry.instrument, measurement);
        }
        Ok(())
    }

    #[doc(hidden)]
    pub fn reject(&mut self, event: &EventView<'_>, kind: MetricRejection, error: String) {
        self.rejected_marks = self.rejected_marks.saturating_add(1);
        let diagnostic_count = self.runtime_diagnostics.record(
            kind.code(),
            format!(
                "OpenTelemetry metric mark {:?} was dropped atomically: {error}",
                event.name()
            ),
            1,
        );
        if should_relog_runtime_diagnostic(diagnostic_count) {
            log::warn!(
                target: "nemo_relay.observability",
                event = "otel_metric_mark_rejected",
                mark_name = event.name();
                "OpenTelemetry metric mark was dropped atomically: {error}"
            );
        }
    }
}

pub(crate) fn gen_ai_stream_time_to_first_chunk_measurement(
    event: &EventView<'_>,
) -> Option<ValidatedMetricMeasurement> {
    if event.scope_category() != Some(nemo_relay_types::api::event::ScopeCategory::End)
        || event.scope_type() != Some(ScopeType::Llm)
    {
        return None;
    }
    let value = event
        .time_to_first_chunk()
        .filter(|value| value.is_finite())?;
    let attributes = super::otel_genai::client_metric_attributes(event)?;
    let measurement = MetricMeasurement {
        name: "gen_ai.client.operation.time_to_first_chunk".to_string(),
        kind: MetricKind::Histogram,
        value_type: MetricValueType::F64,
        value: json!(value),
        unit: Some("s".to_string()),
        description: None,
        attributes: Some(attributes),
        boundaries: None,
    };
    ValidatedMetricMeasurement::try_from(&measurement).ok()
}

pub(crate) fn lock_metric_processor<'a>(
    processor: &'a Mutex<MetricEventProcessor>,
    recovery_warned: &AtomicBool,
) -> MutexGuard<'a, MetricEventProcessor> {
    match processor.lock() {
        Ok(processor) => processor,
        Err(poisoned) => {
            if !recovery_warned.swap(true, Ordering::Relaxed) {
                log::warn!(
                    target: "nemo_relay.observability",
                    event = "otel_metric_processor_lock_recovered";
                    "OpenTelemetry metric subscriber recovered a poisoned processor lock"
                );
            }
            poisoned.into_inner()
        }
    }
}

pub(crate) fn metric_attribute_set_fingerprint(attributes: &MetricAttributes) -> Option<[u8; 32]> {
    if attributes.is_empty() {
        return None;
    }

    let mut hasher = Sha256::new();
    for (key, value) in attributes.iter() {
        hash_metric_attribute_bytes(&mut hasher, key.as_bytes());
        match value {
            AttributeValue::String(value) => {
                hasher.update(b"s");
                hash_metric_attribute_bytes(&mut hasher, value.as_bytes());
            }
            AttributeValue::Bool(value) => {
                hasher.update(b"b");
                hasher.update([u8::from(*value)]);
            }
            AttributeValue::I64(value) => {
                hasher.update(b"i");
                hasher.update(value.to_be_bytes());
            }
            AttributeValue::F64(value) => {
                hasher.update(b"f");
                hasher.update(value.get().to_bits().to_be_bytes());
            }
            AttributeValue::StringArray(values) => {
                hasher.update(b"S");
                hash_metric_attribute_count(&mut hasher, values.len());
                for value in values {
                    hash_metric_attribute_bytes(&mut hasher, value.as_bytes());
                }
            }
            AttributeValue::BoolArray(values) => {
                hasher.update(b"B");
                hash_metric_attribute_count(&mut hasher, values.len());
                for value in values {
                    hasher.update([u8::from(*value)]);
                }
            }
            AttributeValue::I64Array(values) => {
                hasher.update(b"I");
                hash_metric_attribute_count(&mut hasher, values.len());
                for value in values {
                    hasher.update(value.to_be_bytes());
                }
            }
            AttributeValue::F64Array(values) => {
                hasher.update(b"F");
                hash_metric_attribute_count(&mut hasher, values.len());
                for value in values {
                    hasher.update(value.get().to_bits().to_be_bytes());
                }
            }
        }
    }
    Some(hasher.finalize().into())
}

pub(crate) fn hash_metric_attribute_count(hasher: &mut Sha256, count: usize) {
    hasher.update((count as u64).to_be_bytes());
}

pub(crate) fn hash_metric_attribute_bytes(hasher: &mut Sha256, value: &[u8]) {
    hash_metric_attribute_count(hasher, value.len());
    hasher.update(value);
}

#[derive(Debug, Clone, Copy)]
#[doc(hidden)]
pub enum MetricRejection {
    InvalidEnvelope,
    DescriptorConflict,
    InstrumentLimit,
}

impl MetricRejection {
    #[doc(hidden)]
    pub const fn code(self) -> &'static str {
        match self {
            Self::InvalidEnvelope => "otel.metric_mark_invalid",
            Self::DescriptorConflict => "otel.metric_descriptor_conflict",
            Self::InstrumentLimit => "otel.metric_instrument_limit",
        }
    }
}

#[doc(hidden)]
pub struct MetricRecordError {
    pub kind: MetricRejection,
    pub message: String,
}

impl MetricRecordError {
    #[doc(hidden)]
    pub fn new(kind: MetricRejection, message: String) -> Self {
        Self { kind, message }
    }
}

pub(crate) fn build_instrument(
    meter: &Meter,
    name: &str,
    descriptor: &MetricDescriptor,
) -> CachedInstrument {
    match descriptor.kind {
        MetricKind::Counter => build_counter(meter, name, descriptor),
        MetricKind::UpDownCounter => build_up_down_counter(meter, name, descriptor),
        MetricKind::Gauge => build_gauge(meter, name, descriptor),
        MetricKind::Histogram => build_histogram(meter, name, descriptor),
    }
}

macro_rules! configured_instrument {
    ($builder:expr, $descriptor:expr) => {{
        let mut builder = $builder;
        if let Some(description) = $descriptor.description.clone() {
            builder = builder.with_description(description);
        }
        if let Some(unit) = $descriptor.unit.clone() {
            builder = builder.with_unit(unit);
        }
        builder
    }};
}

pub(crate) fn build_counter(
    meter: &Meter,
    name: &str,
    descriptor: &MetricDescriptor,
) -> CachedInstrument {
    match descriptor.value_type {
        MetricValueType::U64 => CachedInstrument::U64Counter(
            configured_instrument!(meter.u64_counter(name.to_string()), descriptor).build(),
        ),
        MetricValueType::F64 => CachedInstrument::F64Counter(
            configured_instrument!(meter.f64_counter(name.to_string()), descriptor).build(),
        ),
        MetricValueType::I64 => unreachable!("validated counter has a supported value type"),
    }
}

pub(crate) fn build_up_down_counter(
    meter: &Meter,
    name: &str,
    descriptor: &MetricDescriptor,
) -> CachedInstrument {
    match descriptor.value_type {
        MetricValueType::I64 => CachedInstrument::I64UpDownCounter(
            configured_instrument!(meter.i64_up_down_counter(name.to_string()), descriptor).build(),
        ),
        MetricValueType::F64 => CachedInstrument::F64UpDownCounter(
            configured_instrument!(meter.f64_up_down_counter(name.to_string()), descriptor).build(),
        ),
        MetricValueType::U64 => {
            unreachable!("validated up/down counter has a supported value type")
        }
    }
}

pub(crate) fn build_gauge(
    meter: &Meter,
    name: &str,
    descriptor: &MetricDescriptor,
) -> CachedInstrument {
    match descriptor.value_type {
        MetricValueType::U64 => CachedInstrument::U64Gauge(
            configured_instrument!(meter.u64_gauge(name.to_string()), descriptor).build(),
        ),
        MetricValueType::I64 => CachedInstrument::I64Gauge(
            configured_instrument!(meter.i64_gauge(name.to_string()), descriptor).build(),
        ),
        MetricValueType::F64 => CachedInstrument::F64Gauge(
            configured_instrument!(meter.f64_gauge(name.to_string()), descriptor).build(),
        ),
    }
}

pub(crate) fn build_histogram(
    meter: &Meter,
    name: &str,
    descriptor: &MetricDescriptor,
) -> CachedInstrument {
    match descriptor.value_type {
        MetricValueType::U64 => {
            let mut builder =
                configured_instrument!(meter.u64_histogram(name.to_string()), descriptor);
            if let Some(boundaries) = descriptor.boundaries.clone() {
                builder = builder.with_boundaries(boundaries);
            }
            CachedInstrument::U64Histogram(builder.build())
        }
        MetricValueType::F64 => {
            let mut builder =
                configured_instrument!(meter.f64_histogram(name.to_string()), descriptor);
            if let Some(boundaries) = descriptor.boundaries.clone() {
                builder = builder.with_boundaries(boundaries);
            }
            CachedInstrument::F64Histogram(builder.build())
        }
        MetricValueType::I64 => unreachable!("validated histogram has a supported value type"),
    }
}

pub(crate) fn record_measurement(
    instrument: &CachedInstrument,
    measurement: &ValidatedMetricMeasurement,
) {
    let attributes = metric_attributes(&measurement.attributes);
    match (instrument, measurement.value) {
        (CachedInstrument::U64Counter(instrument), MetricValue::U64(value)) => {
            instrument.add(value, &attributes);
        }
        (CachedInstrument::F64Counter(instrument), MetricValue::F64(value)) => {
            instrument.add(value.get(), &attributes);
        }
        (CachedInstrument::I64UpDownCounter(instrument), MetricValue::I64(value)) => {
            instrument.add(value, &attributes);
        }
        (CachedInstrument::F64UpDownCounter(instrument), MetricValue::F64(value)) => {
            instrument.add(value.get(), &attributes);
        }
        (CachedInstrument::U64Gauge(instrument), MetricValue::U64(value)) => {
            instrument.record(value, &attributes);
        }
        (CachedInstrument::I64Gauge(instrument), MetricValue::I64(value)) => {
            instrument.record(value, &attributes);
        }
        (CachedInstrument::F64Gauge(instrument), MetricValue::F64(value)) => {
            instrument.record(value.get(), &attributes);
        }
        (CachedInstrument::U64Histogram(instrument), MetricValue::U64(value)) => {
            instrument.record(value, &attributes);
        }
        (CachedInstrument::F64Histogram(instrument), MetricValue::F64(value)) => {
            instrument.record(value.get(), &attributes);
        }
        _ => unreachable!("cached instrument matches its validated metric value"),
    }
}

#[doc(hidden)]
pub fn metric_attributes(attributes: &MetricAttributes) -> Vec<KeyValue> {
    attributes
        .iter()
        .map(|(key, value)| KeyValue::new(key.clone(), metric_attribute_value(value)))
        .collect()
}

pub(crate) fn metric_attribute_value(value: &AttributeValue) -> Value {
    match value {
        AttributeValue::String(value) => Value::String(value.clone().into()),
        AttributeValue::Bool(value) => Value::Bool(*value),
        AttributeValue::I64(value) => Value::I64(*value),
        AttributeValue::F64(value) => Value::F64(value.get()),
        AttributeValue::StringArray(values) => Value::Array(Array::String(
            values.iter().cloned().map(Into::into).collect(),
        )),
        AttributeValue::BoolArray(values) => Value::Array(Array::Bool(values.clone())),
        AttributeValue::I64Array(values) => Value::Array(Array::I64(values.clone())),
        AttributeValue::F64Array(values) => {
            Value::Array(Array::F64(values.iter().map(|value| value.get()).collect()))
        }
    }
}

impl MetricSubscriberInner {
    pub fn host_ref(&self) -> Arc<dyn crate::host::ObservabilityHost> {
        self.host.get()
    }
}

impl OpenTelemetryMetricSubscriber {
    pub(crate) fn bind_delivery(&self, delivery: crate::delivery_diagnostics::DeliveryDiagnostics) {
        self.inner.runtime_diagnostics.bind_delivery(delivery);
    }

    pub fn with_host(self, host: Arc<dyn crate::host::ObservabilityHost>) -> Self {
        self.inner.runtime_diagnostics.bind_host(host.clone());
        self.inner.host.bind(host);
        self
    }
    pub fn host_ref(&self) -> Arc<dyn crate::host::ObservabilityHost> {
        self.inner.host.get()
    }
}

#[cfg(test)]
#[path = "../tests/unit/otel_metrics_detached_tests.rs"]
mod otel_metrics_detached_tests;

#[cfg(test)]
#[path = "../tests/unit/otel_metrics_logging_tests.rs"]
mod logging_tests;
