// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

#![allow(missing_docs)]

//! OpenTelemetry log export for sanitized Relay mark events.

use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime};

use chrono::{DateTime, Utc};
use opentelemetry::logs::{AnyValue, LogRecord as _, Logger as _, LoggerProvider as _, Severity};
use opentelemetry::trace::{SpanContext, TraceFlags, TraceState};
use opentelemetry::{InstrumentationScope, Key, KeyValue};
use opentelemetry_otlp::{
    LogExporter as OtlpLogExporter, Protocol, WithExportConfig, WithHttpConfig, WithTonicConfig,
};
use opentelemetry_sdk::logs::log_processor_with_async_runtime::BatchLogProcessor as AsyncBatchLogProcessor;
use opentelemetry_sdk::logs::{
    BatchConfigBuilder, LogBatch, LogExporter, LogProcessor, SdkLogRecord, SdkLogger,
    SdkLoggerProvider,
};
use opentelemetry_sdk::{Resource, error::OTelSdkResult, runtime};
use serde_json::{Map, Value as Json};
use uuid::Uuid;

use super::OpenTelemetryTlsConfig;

use crate::host::EventSubscriberFn;
use crate::normalization::EventView;
use nemo_relay_types::api::event::{ATOF_VERSION, LOG_SEVERITY_METADATA_KEY, LogSeverity};

use crate::host::OTEL_RUNTIME_DELIVERY_FAILURE_MARKER;
use crate::{relay_span_id, relay_trace_id};

use super::header_file::{
    HeaderFileHttpClient, HeaderFileInterceptor, HeaderFileResolver, HeaderFiles, PlaintextPolicy,
    has_configured_headers, validate_header_files, validate_header_http_endpoint_typed,
    validate_otlp_transport_typed,
};
use super::otel::{
    DEFAULT_COMPLETED_SPAN_CONTEXT_TTL, ExporterInitializationError, ExporterInitializationResult,
    OpenTelemetryError, OtlpTransport, Result, normalize_shutdown_result,
    trace_endpoint_log_identity,
};
use super::otel_signal::{
    MAX_DYNAMIC_SIGNAL_PIPELINES, MetricMarkClassification, OtlpSignal, PartialSuccessHttpClient,
    SignalExporterRuntime, SignalResourceLineage, SignalRuntimeDiagnostics,
    automatic_otlp_http_client, automatic_protocol_is_grpc, automatic_protocol_is_unset,
    automatic_signal_endpoint, build_grpc_metadata, build_in_owned_runtime, classify_metric_mark,
    drain_startup_queue, promoted_signal_resource_attributes, record_resource_pipeline_limit,
    reject_signal_header_environment, resolve_header_env, resolve_http_signal_endpoint,
    retry_batch_processor_channel_full, should_relog_runtime_diagnostic, signal_resource,
    telemetry_resource, validate_signal_headers, validate_telemetry_sdk_resource_attributes,
};
use super::{ExporterRuntimeDiagnostics, validate_metadata_promotion_prefixes};

#[doc(hidden)]
pub const DEFAULT_MAX_QUEUE_SIZE: usize = 2_048;
#[doc(hidden)]
pub const DEFAULT_MAX_EXPORT_BATCH_SIZE: usize = 512;
#[doc(hidden)]
pub const DEFAULT_SCHEDULED_DELAY: Duration = Duration::from_secs(1);

/// Configuration for an OTLP log subscriber.
#[derive(Debug, Clone)]
pub struct OpenTelemetryLogConfig {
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
    pub minimum_severity: LogSeverity,
    pub max_queue_size: usize,
    pub max_export_batch_size: usize,
    pub scheduled_delay: Duration,
    pub completed_span_context_ttl: Duration,
    pub diagnostic_field: Option<String>,
    pub automatic: bool,
}

impl OpenTelemetryLogConfig {
    /// Create a log exporter for a required OTLP endpoint.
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
            minimum_severity: LogSeverity::Info,
            max_queue_size: DEFAULT_MAX_QUEUE_SIZE,
            max_export_batch_size: DEFAULT_MAX_EXPORT_BATCH_SIZE,
            scheduled_delay: DEFAULT_SCHEDULED_DELAY,
            completed_span_context_ttl: DEFAULT_COMPLETED_SPAN_CONTEXT_TTL,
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

    /// Set the minimum mark severity exported as a log.
    pub fn with_minimum_severity(mut self, severity: LogSeverity) -> Self {
        self.minimum_severity = severity;
        self
    }

    /// Set the maximum queued log records.
    pub fn with_max_queue_size(mut self, max_queue_size: usize) -> Self {
        self.max_queue_size = max_queue_size;
        self
    }

    /// Set the maximum records in one export batch.
    pub fn with_max_export_batch_size(mut self, max_export_batch_size: usize) -> Self {
        self.max_export_batch_size = max_export_batch_size;
        self
    }

    /// Set the maximum delay before exporting a partial batch.
    pub fn with_scheduled_delay(mut self, delay: Duration) -> Self {
        self.scheduled_delay = delay;
        self
    }

    /// Sets how long completed scopes retain log parent context for late marks.
    ///
    /// The value must be greater than zero. Subscriber construction fails with
    /// [`OpenTelemetryError::ExporterBuild`] when the TTL is zero.
    pub fn with_completed_span_context_ttl(mut self, ttl: Duration) -> Self {
        self.completed_span_context_ttl = ttl;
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
        if self.max_queue_size == 0 {
            return Err(OpenTelemetryError::ExporterBuild(
                "max_queue_size must be greater than 0".to_string(),
            )
            .into());
        }
        if self.max_export_batch_size == 0 || self.max_export_batch_size > self.max_queue_size {
            return Err(OpenTelemetryError::ExporterBuild(
                "max_export_batch_size must be greater than 0 and no greater than max_queue_size"
                    .to_string(),
            )
            .into());
        }
        if self.scheduled_delay.is_zero() {
            return Err(OpenTelemetryError::ExporterBuild(
                "scheduled_delay must be greater than 0".to_string(),
            )
            .into());
        }
        if self.completed_span_context_ttl.is_zero() {
            return Err(OpenTelemetryError::ExporterBuild(
                "completed_span_context_ttl must be greater than 0".to_string(),
            )
            .into());
        }
        if self.automatic {
            let endpoint = automatic_signal_endpoint("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT")?
                .ok_or_else(|| {
                    ExporterInitializationError::InvalidEndpoint(
                        "automatic log exporter requires a nonblank OTLP endpoint".to_string(),
                    )
                })?;
            validate_otlp_transport_typed(&endpoint, &self.plaintext, "log")
                .map_err(ExporterInitializationError::from)?;
        } else {
            validate_metadata_promotion_prefixes(&self.promote_resource_metadata_prefixes)
                .map_err(OpenTelemetryError::InvalidMetadataPromotionPrefixes)?;
            validate_telemetry_sdk_resource_attributes(&self.resource_attributes)?;
            reject_signal_header_environment("OTEL_EXPORTER_OTLP_LOGS_HEADERS")?;
            validate_signal_headers(&self.headers)?;
            if has_configured_headers(&self.headers, &self.header_env, &self.header_file) {
                validate_header_http_endpoint_typed(&self.endpoint, &self.plaintext)
                    .map_err(ExporterInitializationError::from)?;
            }
        }
        Ok(())
    }
}

/// Resolve an OTLP/HTTP endpoint for the logs signal.
pub fn resolve_http_log_endpoint(endpoint: &str) -> Cow<'_, str> {
    resolve_http_signal_endpoint(endpoint, "logs")
}

/// OpenTelemetry log-backed Relay event subscriber.
#[derive(Clone)]
pub struct OpenTelemetryLogSubscriber {
    inner: Arc<LogSubscriberInner>,
}

struct LogSubscriberInner {
    host: crate::host::HostCell,
    // Drop the processor and logger before the provider, then stop its runtime.
    _processor: Arc<Mutex<LogEventProcessor>>,
    provider: SdkLoggerProvider,
    dynamic_pipelines: Arc<Mutex<HashMap<String, DynamicLogPipeline>>>,
    delivery_diagnostics: Arc<LogDeliveryDiagnostics>,
    runtime_diagnostics: SignalRuntimeDiagnostics,
    subscriber: EventSubscriberFn,
    _runtime: SignalExporterRuntime,
}

impl Drop for LogSubscriberInner {
    fn drop(&mut self) {
        // Drain Relay delivery before the provider drains accepted log records and its runtime drops.
        let _ = self.host_ref().flush_subscribers();
        let _ = shutdown_log_providers(
            self.provider.clone(),
            dynamic_log_providers(&self.dynamic_pipelines),
        );
    }
}

struct DynamicLogPipeline {
    provider: SdkLoggerProvider,
    logger: SdkLogger,
    _runtime: SignalExporterRuntime,
}

impl OpenTelemetryLogSubscriber {
    /// Build an OTLP log subscriber with an independently owned provider.
    #[doc(hidden)]
    pub fn new(config: OpenTelemetryLogConfig) -> Result<Self> {
        Self::new_with_runtime_diagnostics(config).map_err(OpenTelemetryError::from)
    }

    #[doc(hidden)]
    pub fn new_for_plugin(
        mut config: OpenTelemetryLogConfig,
        endpoint_index: usize,
    ) -> Result<Self> {
        config.diagnostic_field = Some(format!(
            "opentelemetry.logs.endpoints[{endpoint_index}].endpoint"
        ));
        Self::new_with_runtime_diagnostics(config).map_err(OpenTelemetryError::from)
    }

    #[doc(hidden)]
    pub fn new_from_automatic_configuration_for_plugin(
        plaintext: PlaintextPolicy,
    ) -> ExporterInitializationResult<Self> {
        super::otel_signal::validate_automatic_header_environment(
            "OTEL_EXPORTER_OTLP_LOGS_HEADERS",
        )?;
        let mut config =
            OpenTelemetryLogConfig::from_automatic_configuration().with_plaintext_policy(plaintext);
        config.diagnostic_field = Some("opentelemetry.automatic.logs".to_string());
        Self::new_with_runtime_diagnostics(config)
    }

    #[doc(hidden)]
    pub fn new_with_runtime_diagnostics(
        mut config: OpenTelemetryLogConfig,
    ) -> ExporterInitializationResult<Self> {
        config.validate()?;
        if !config.automatic {
            validate_header_files(&config.headers, &config.header_env, &config.header_file)
                .map_err(OpenTelemetryError::ExporterBuild)?;
            config.headers = resolve_header_env(&config.headers, &config.header_env)?;
            validate_signal_headers(&config.headers)?;
        }
        let minimum_severity = config.minimum_severity;
        let completed_span_context_ttl = config.completed_span_context_ttl;
        let instrumentation_scope = config.instrumentation_scope.clone();
        let runtime_diagnostics = SignalRuntimeDiagnostics::new(config.diagnostic_field.clone());
        let delivery_diagnostics = Arc::new(LogDeliveryDiagnostics::new(
            config.endpoint.clone(),
            runtime_diagnostics.clone(),
        ));
        let provider_diagnostics = Arc::clone(&delivery_diagnostics);
        let provider_config = config.clone();
        let (provider, runtime) = build_in_owned_runtime("nemo-relay-otlp-logs", move || {
            build_log_provider(&provider_config, provider_diagnostics, None)
        })?;
        let logger = provider.logger(instrumentation_scope.clone());
        let processor = Arc::new(Mutex::new(LogEventProcessor::new_with_runtime_diagnostics(
            logger,
            minimum_severity,
            completed_span_context_ttl,
            runtime_diagnostics.clone(),
        )));
        let callback_processor = Arc::clone(&processor);
        let callback_recovery_warned = Arc::new(AtomicBool::new(false));
        let callback_recovery_warned_for_callback = Arc::clone(&callback_recovery_warned);
        let dynamic_pipelines = Arc::new(Mutex::new(HashMap::new()));
        let callback_dynamic_pipelines = Arc::clone(&dynamic_pipelines);
        let resource_lineage = Arc::new(Mutex::new(SignalResourceLineage::new()));
        let callback_resource_lineage = Arc::clone(&resource_lineage);
        let callback_config = config.clone();
        let callback_delivery_diagnostics = Arc::clone(&delivery_diagnostics);
        let callback_runtime_diagnostics = runtime_diagnostics.clone();
        let host = crate::host::HostCell::default();
        let callback_host = host.clone();
        let subscriber: EventSubscriberFn = Arc::new(move |event| {
            let runtime_host = callback_host.get();
            let event = &EventView::new(event, runtime_host.as_ref());
            let root_route = || {
                promoted_signal_resource_attributes(
                    event,
                    &callback_config.promote_resource_metadata_prefixes,
                    callback_config.service_name.as_deref(),
                    callback_config.service_namespace.as_deref(),
                    callback_config.service_version.as_deref(),
                    &callback_config.resource_attributes,
                    &callback_runtime_diagnostics,
                )
                .and_then(|(key, attributes)| {
                    match ensure_dynamic_log_pipeline(
                        &callback_dynamic_pipelines,
                        &callback_config,
                        &instrumentation_scope,
                        attributes,
                        Arc::clone(&callback_delivery_diagnostics),
                        &key,
                    ) {
                        Ok(true) => Some(key),
                        Ok(false) => None,
                        Err(error) => {
                            let count = callback_runtime_diagnostics.record(
                                "otel.resource_metadata_pipeline_build_failed",
                                format!(
                                    "OpenTelemetry log resource pipeline was not created: {error}"
                                ),
                                1,
                            );
                            if should_relog_runtime_diagnostic(count) {
                                log::warn!(
                                    target: "nemo_relay.observability",
                                    event = "otel_resource_metadata_pipeline_build_failed";
                                    "OpenTelemetry log resource metadata pipeline was not created: {error}"
                                );
                            }
                            None
                        }
                    }
                })
            };
            let route = callback_resource_lineage
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner())
                .process(
                    event,
                    completed_span_context_ttl,
                    &callback_runtime_diagnostics,
                    root_route,
                );
            let routed_logger = route.and_then(|key| {
                callback_dynamic_pipelines
                    .lock()
                    .unwrap_or_else(|poisoned| poisoned.into_inner())
                    .get(&key)
                    .map(|pipeline| pipeline.logger.clone())
            });
            let mut processor = match callback_processor.lock() {
                Ok(processor) => processor,
                Err(poisoned) => {
                    if !callback_recovery_warned_for_callback.swap(true, Ordering::Relaxed) {
                        log::warn!(
                            target: "nemo_relay.observability",
                            event = "otel_log_processor_lock_recovered";
                            "OpenTelemetry log subscriber recovered a poisoned processor lock"
                        );
                    }
                    poisoned.into_inner()
                }
            };
            processor.process_with_logger(event, routed_logger.as_ref());
        });
        Ok(Self {
            inner: Arc::new(LogSubscriberInner {
                host,
                _processor: processor,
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

    /// Flush queued Relay events and the OTLP log processor.
    ///
    /// After a successful flush, runtime diagnostics include queue drops observed so far.
    /// This is a synchronous completion barrier; call it from a blocking task in async code.
    #[doc(hidden)]
    pub fn force_flush(&self) -> Result<()> {
        self.host_ref().flush_subscribers()?;
        flush_log_providers(
            self.inner.provider.clone(),
            dynamic_log_providers(&self.inner.dynamic_pipelines),
        )
        .map_err(|error| OpenTelemetryError::LogProvider(error.to_string()))
    }

    /// Shut down the OTLP logger provider.
    ///
    /// Deregister this subscriber before calling shutdown.
    /// This waits for the final export and should run in a blocking task in async code.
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
        shutdown_log_providers(
            self.inner.provider.clone(),
            dynamic_log_providers(&self.inner.dynamic_pipelines),
        )
        .map_err(OpenTelemetryError::LogProvider)
    }

    #[doc(hidden)]
    pub fn delivery_failure_summary(&self) -> Option<String> {
        self.inner.delivery_diagnostics.failure_summary()
    }
}

fn dynamic_log_providers(
    pipelines: &Mutex<HashMap<String, DynamicLogPipeline>>,
) -> Vec<SdkLoggerProvider> {
    pipelines
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
        .values()
        .map(|pipeline| pipeline.provider.clone())
        .collect()
}

pub(crate) fn flush_log_providers(
    provider: SdkLoggerProvider,
    dynamic_providers: Vec<SdkLoggerProvider>,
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

pub(crate) fn shutdown_log_providers(
    provider: SdkLoggerProvider,
    dynamic_providers: Vec<SdkLoggerProvider>,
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

pub(crate) fn build_automatic_log_exporter(
    diagnostics: &SignalRuntimeDiagnostics,
) -> ExporterInitializationResult<OtlpLogExporter> {
    let builder = OtlpLogExporter::builder();
    Ok(
        if automatic_protocol_is_unset("OTEL_EXPORTER_OTLP_LOGS_PROTOCOL") {
            builder
                .with_http()
                .with_protocol(Protocol::HttpBinary)
                .with_http_client(PartialSuccessHttpClient {
                    inner: automatic_otlp_http_client("LOGS")?,
                    signal: OtlpSignal::Logs,
                    diagnostics: diagnostics.clone(),
                })
                .build()
                .map_err(|error| OpenTelemetryError::ExporterBuild(error.to_string()))?
        } else if automatic_protocol_is_grpc("OTEL_EXPORTER_OTLP_LOGS_PROTOCOL") {
            let mut builder = builder.with_tonic();
            if let Some(tls) = super::otel_signal::automatic_otlp_grpc_tls("LOGS")? {
                builder = builder.with_tls_config(tls);
            }
            builder
                .build()
                .map_err(|error| OpenTelemetryError::ExporterBuild(error.to_string()))?
        } else {
            builder
                .with_http()
                .with_http_client(PartialSuccessHttpClient {
                    inner: automatic_otlp_http_client("LOGS")?,
                    signal: OtlpSignal::Logs,
                    diagnostics: diagnostics.clone(),
                })
                .build()
                .map_err(|error| OpenTelemetryError::ExporterBuild(error.to_string()))?
        },
    )
}

pub(crate) fn build_log_exporter(
    config: &OpenTelemetryLogConfig,
    diagnostics: &SignalRuntimeDiagnostics,
) -> ExporterInitializationResult<OtlpLogExporter> {
    let exporter = if config.automatic {
        build_automatic_log_exporter(diagnostics)?
    } else {
        match config.transport {
            OtlpTransport::HttpBinary => {
                let mut builder = OtlpLogExporter::builder()
                    .with_http()
                    .with_protocol(Protocol::HttpBinary)
                    .with_timeout(config.timeout)
                    .with_endpoint(resolve_http_log_endpoint(&config.endpoint).into_owned());
                let client = config
                    .tls
                    .clone()
                    .unwrap_or_default()
                    .http_client(&config.endpoint, Some(config.timeout))?;
                builder = if config.header_file.is_empty() {
                    builder.with_http_client(PartialSuccessHttpClient {
                        inner: client,
                        signal: OtlpSignal::Logs,
                        diagnostics: diagnostics.clone(),
                    })
                } else {
                    builder.with_http_client(PartialSuccessHttpClient {
                        inner: HeaderFileHttpClient::new(
                            client,
                            HeaderFileResolver::new(config.header_file.clone()),
                            config.plaintext.clone(),
                        ),
                        signal: OtlpSignal::Logs,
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
                let mut builder = OtlpLogExporter::builder()
                    .with_tonic()
                    .with_protocol(Protocol::Grpc)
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

pub(crate) fn build_log_provider(
    config: &OpenTelemetryLogConfig,
    diagnostics: Arc<LogDeliveryDiagnostics>,
    resource_attributes: Option<Vec<KeyValue>>,
) -> ExporterInitializationResult<SdkLoggerProvider> {
    let exporter = build_log_exporter(config, &diagnostics.runtime_diagnostics)?;

    let mut batch_config = BatchConfigBuilder::default();
    if !config.automatic {
        batch_config = batch_config
            .with_max_queue_size(config.max_queue_size)
            .with_max_export_batch_size(config.max_export_batch_size)
            .with_scheduled_delay(config.scheduled_delay);
    }
    let batch_config = batch_config.build();
    let exporter = DiagnosticLogExporter {
        inner: exporter,
        diagnostics: Arc::clone(&diagnostics),
    };
    let processor = AsyncBatchLogProcessor::builder(exporter, runtime::Tokio)
        .with_batch_config(batch_config)
        .build();
    let processor = DiagnosticBatchLogProcessor {
        inner: processor,
        diagnostics,
        retry_timeout: config.timeout,
    };
    let provider = SdkLoggerProvider::builder()
        .with_resource(if config.automatic {
            Resource::builder().build()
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
        .with_log_processor(processor)
        .build();
    drain_startup_queue(|| provider.force_flush())?;
    Ok(provider)
}

/// Return false at capacity so callers route through the configured base provider.
fn ensure_dynamic_log_pipeline(
    pipelines: &Mutex<HashMap<String, DynamicLogPipeline>>,
    config: &OpenTelemetryLogConfig,
    instrumentation_scope: &str,
    attributes: Vec<KeyValue>,
    diagnostics: Arc<LogDeliveryDiagnostics>,
    key: &str,
) -> Result<bool> {
    let mut pipelines = pipelines
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner());
    if pipelines.contains_key(key) {
        return Ok(true);
    }
    if pipelines.len() >= MAX_DYNAMIC_SIGNAL_PIPELINES {
        record_resource_pipeline_limit(&diagnostics.runtime_diagnostics, "logs");
        return Ok(false);
    }
    let config = config.clone();
    // Each batch processor drains independently, so its delivery counters must
    // not include records still queued in another resource's provider.
    let provider_diagnostics = Arc::new(LogDeliveryDiagnostics::new(
        diagnostics.endpoint.clone(),
        diagnostics.runtime_diagnostics.clone(),
    ));
    let child_diagnostics = Arc::clone(&provider_diagnostics);
    let (provider, runtime) = build_in_owned_runtime("nemo-relay-otlp-logs-resource", move || {
        build_log_provider(&config, provider_diagnostics, Some(attributes))
    })?;
    diagnostics
        .children
        .lock()
        .unwrap_or_else(|p| p.into_inner())
        .push(child_diagnostics);
    let logger = provider.logger(instrumentation_scope.to_string());
    pipelines.insert(
        key.to_string(),
        DynamicLogPipeline {
            provider,
            logger,
            _runtime: runtime,
        },
    );
    Ok(true)
}

#[derive(Debug)]
#[doc(hidden)]
pub struct LogDeliveryDiagnostics {
    pub emitted: AtomicU64,
    pub accepted: AtomicU64,
    pub export_failures: AtomicU64,
    pub reported_queue_drops: AtomicU64,
    pub children: Mutex<Vec<Arc<LogDeliveryDiagnostics>>>,
    pub endpoint: String,
    pub runtime_diagnostics: SignalRuntimeDiagnostics,
}

impl LogDeliveryDiagnostics {
    #[doc(hidden)]
    pub fn new(endpoint: String, runtime_diagnostics: SignalRuntimeDiagnostics) -> Self {
        Self {
            emitted: AtomicU64::new(0),
            accepted: AtomicU64::new(0),
            export_failures: AtomicU64::new(0),
            reported_queue_drops: AtomicU64::new(0),
            children: Mutex::new(Vec::new()),
            endpoint,
            runtime_diagnostics,
        }
    }

    #[doc(hidden)]
    pub fn record_export_failure(&self, error: &impl std::fmt::Display) {
        let failure_count = self.export_failures.fetch_add(1, Ordering::Relaxed) + 1;
        self.runtime_diagnostics.record(
            "otel.logs_export_failed",
            format!(
                "OpenTelemetry log export to endpoint {} failed: {error}",
                self.endpoint
            ),
            1,
        );
        if should_relog_runtime_diagnostic(failure_count) {
            let endpoint = trace_endpoint_log_identity(&self.endpoint);
            log::error!(
                target: "nemo_relay.observability",
                event = "otel_logs_export_failed",
                endpoint = endpoint.as_str();
                "OpenTelemetry log export failed"
            );
        }
    }

    #[doc(hidden)]
    pub fn record_queue_drops(&self) -> u64 {
        let dropped = self
            .emitted
            .load(Ordering::Relaxed)
            .saturating_sub(self.accepted.load(Ordering::Relaxed));
        let mut reported = self.reported_queue_drops.load(Ordering::Relaxed);
        while dropped > reported {
            match self.reported_queue_drops.compare_exchange_weak(
                reported,
                dropped,
                Ordering::Relaxed,
                Ordering::Relaxed,
            ) {
                Ok(_) => {
                    self.runtime_diagnostics.record(
                        "otel.logs_dropped",
                        format!(
                            "OpenTelemetry dropped logs before export to endpoint {} because the batch queue was full",
                            self.endpoint
                        ),
                        dropped - reported,
                    );
                    break;
                }
                Err(current) => reported = current,
            }
        }
        dropped
    }

    #[doc(hidden)]
    pub fn failure_counts(&self) -> (u64, u64) {
        let mut dropped = self.record_queue_drops();
        let mut failures = self.export_failures.load(Ordering::Relaxed);
        for child in self
            .children
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .iter()
        {
            let (child_dropped, child_failures) = child.failure_counts();
            dropped = dropped.saturating_add(child_dropped);
            failures = failures.saturating_add(child_failures);
        }
        (dropped, failures)
    }

    #[doc(hidden)]
    pub fn failure_summary(&self) -> Option<String> {
        let (dropped, export_failures) = self.failure_counts();
        (dropped > 0 || export_failures > 0).then(|| {
            format!("otel.logs_dropped ({dropped}), otel.logs_export_failed ({export_failures})")
        })
    }
}

#[derive(Debug)]
#[doc(hidden)]
pub struct DiagnosticLogExporter<E> {
    pub inner: E,
    pub diagnostics: Arc<LogDeliveryDiagnostics>,
}

impl<E: LogExporter> LogExporter for DiagnosticLogExporter<E> {
    async fn export(&self, batch: LogBatch<'_>) -> OTelSdkResult {
        let sent = batch.iter().count() as u64;
        self.diagnostics.accepted.fetch_add(sent, Ordering::Relaxed);
        let result = OtlpSignal::Logs
            .with_batch_size(sent, self.inner.export(batch))
            .await;
        if let Err(error) = &result {
            self.diagnostics
                .runtime_diagnostics
                .record_export_failure(error, "OpenTelemetry log batch export failed");
            self.diagnostics.record_export_failure(error);
        }
        result
    }

    fn shutdown_with_timeout(&self, timeout: Duration) -> OTelSdkResult {
        self.inner.shutdown_with_timeout(timeout)
    }

    fn event_enabled(&self, level: Severity, target: &str, name: Option<&str>) -> bool {
        self.inner.event_enabled(level, target, name)
    }

    fn set_resource(&mut self, resource: &Resource) {
        self.inner.set_resource(resource);
    }
}

#[derive(Debug)]
#[doc(hidden)]
pub struct DiagnosticBatchLogProcessor {
    pub inner: AsyncBatchLogProcessor<runtime::Tokio>,
    pub diagnostics: Arc<LogDeliveryDiagnostics>,
    pub retry_timeout: Duration,
}

impl LogProcessor for DiagnosticBatchLogProcessor {
    fn emit(&self, record: &mut SdkLogRecord, instrumentation: &InstrumentationScope) {
        self.diagnostics.emitted.fetch_add(1, Ordering::Relaxed);
        self.inner.emit(record, instrumentation);
    }

    fn force_flush(&self) -> OTelSdkResult {
        let result =
            retry_batch_processor_channel_full(self.retry_timeout, || self.inner.force_flush());
        if result.is_ok() {
            self.diagnostics.record_queue_drops();
        }
        result
    }

    fn shutdown_with_timeout(&self, timeout: Duration) -> OTelSdkResult {
        let result = retry_batch_processor_channel_full(self.retry_timeout.min(timeout), || {
            self.inner.shutdown_with_timeout(timeout)
        });
        if result.is_ok() {
            let dropped = self.diagnostics.record_queue_drops();
            let export_failures = self.diagnostics.export_failures.load(Ordering::Relaxed);
            if (dropped > 0 || export_failures > 0)
                && self.diagnostics.runtime_diagnostics.has_plugin_mirror()
            {
                return Err(opentelemetry_sdk::error::OTelSdkError::InternalFailure(
                    format!(
                        "{OTEL_RUNTIME_DELIVERY_FAILURE_MARKER}: otel.logs_dropped ({dropped}), otel.logs_export_failed ({export_failures})"
                    ),
                ));
            }
        }
        result
    }

    fn event_enabled(&self, level: Severity, target: &str, name: Option<&str>) -> bool {
        self.inner.event_enabled(level, target, name)
    }

    fn set_resource(&mut self, resource: &Resource) {
        self.inner.set_resource(resource);
    }
}

#[doc(hidden)]
pub struct CompletedLogContext {
    pub closed_at: DateTime<Utc>,
    pub span_context: SpanContext,
}

#[doc(hidden)]
pub struct ScopeLineage {
    pub active: HashMap<Uuid, SpanContext>,
    pub completed: HashMap<Uuid, CompletedLogContext>,
    pub completed_expiry_index: BTreeMap<DateTime<Utc>, HashSet<Uuid>>,
}

impl ScopeLineage {
    #[doc(hidden)]
    pub fn new() -> Self {
        Self {
            active: HashMap::new(),
            completed: HashMap::new(),
            completed_expiry_index: BTreeMap::new(),
        }
    }

    #[doc(hidden)]
    pub fn process_start(&mut self, event: &EventView<'_>) {
        self.remove_completed(event.uuid());
        let parent = self.parent_context(event);
        let trace_id = parent
            .as_ref()
            .map(SpanContext::trace_id)
            // Match trace export: an unobserved local parent starts a new trace here.
            // Imported propagation is already resolved by parent_context above.
            .unwrap_or_else(|| relay_trace_id(event.uuid()));
        let trace_flags = parent
            .as_ref()
            .map(SpanContext::trace_flags)
            .unwrap_or(TraceFlags::SAMPLED);
        let trace_state = parent
            .as_ref()
            .map(|context| context.trace_state().clone())
            .unwrap_or_default();
        self.active.insert(
            event.uuid(),
            SpanContext::new(
                trace_id,
                relay_span_id(event.uuid()),
                trace_flags,
                false,
                trace_state,
            ),
        );
    }

    #[doc(hidden)]
    pub fn process_end(&mut self, event: &EventView<'_>) {
        let Some(context) = self.active.remove(&event.uuid()) else {
            return;
        };
        self.record_completed(event.uuid(), *event.timestamp(), context);
    }

    #[doc(hidden)]
    pub fn parent_context(&self, event: &EventView<'_>) -> Option<SpanContext> {
        let parent_uuid = event.parent_uuid()?;
        if let Some(context) = self.active.get(&parent_uuid) {
            return Some(context.clone());
        }
        if let Some(context) = self.completed.get(&parent_uuid) {
            return Some(context.span_context.clone());
        }
        if let Some(context) = event.host.w3c_span_context(
            event.propagation_traceparent(),
            event.propagation_tracestate(),
        ) && (event.propagation_parent_uuid() == Some(parent_uuid)
            || context.span_id() == relay_span_id(parent_uuid))
        {
            return Some(context);
        }
        if event.propagation_parent_uuid() != Some(parent_uuid) {
            return None;
        }
        event.propagation_root_uuid().map(|root_uuid| {
            SpanContext::new(
                relay_trace_id(root_uuid),
                relay_span_id(parent_uuid),
                TraceFlags::SAMPLED,
                true,
                TraceState::default(),
            )
        })
    }

    #[doc(hidden)]
    pub fn remove_completed(&mut self, uuid: Uuid) {
        if let Some(context) = self.completed.remove(&uuid) {
            self.remove_expiry_index_entry(uuid, context.closed_at);
        }
    }

    #[doc(hidden)]
    pub fn remove_expiry_index_entry(&mut self, uuid: Uuid, closed_at: DateTime<Utc>) {
        let remove_bucket = self
            .completed_expiry_index
            .get_mut(&closed_at)
            .is_some_and(|uuids| {
                uuids.remove(&uuid);
                uuids.is_empty()
            });
        if remove_bucket {
            self.completed_expiry_index.remove(&closed_at);
        }
    }

    #[doc(hidden)]
    pub fn record_completed(
        &mut self,
        uuid: Uuid,
        closed_at: DateTime<Utc>,
        span_context: SpanContext,
    ) {
        self.remove_completed(uuid);
        self.completed.insert(
            uuid,
            CompletedLogContext {
                closed_at,
                span_context,
            },
        );
        self.completed_expiry_index
            .entry(closed_at)
            .or_default()
            .insert(uuid);
    }

    #[doc(hidden)]
    pub fn expire_completed(&mut self, timestamp: DateTime<Utc>, ttl: Duration) -> u64 {
        let mut expired_count = 0;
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
                .expect("completed log expiry bucket exists");
            for uuid in uuids {
                if self.completed.remove(&uuid).is_some() {
                    expired_count += 1;
                }
            }
        }
        expired_count
    }
}

#[doc(hidden)]
pub struct LogEventProcessor {
    pub logger: SdkLogger,
    pub minimum_severity: LogSeverity,
    pub lineage: ScopeLineage,
    pub invalid_severity_count: u64,
    pub invalid_metric_count: u64,
    pub runtime_diagnostics: SignalRuntimeDiagnostics,
    pub completed_span_context_ttl: Duration,
}

impl LogEventProcessor {
    #[doc(hidden)]
    pub fn new(
        logger: SdkLogger,
        minimum_severity: LogSeverity,
        diagnostic_field: Option<String>,
    ) -> Self {
        Self::new_with_runtime_diagnostics(
            logger,
            minimum_severity,
            DEFAULT_COMPLETED_SPAN_CONTEXT_TTL,
            SignalRuntimeDiagnostics::new(diagnostic_field),
        )
    }

    #[doc(hidden)]
    pub fn new_with_runtime_diagnostics(
        logger: SdkLogger,
        minimum_severity: LogSeverity,
        completed_span_context_ttl: Duration,
        runtime_diagnostics: SignalRuntimeDiagnostics,
    ) -> Self {
        Self {
            logger,
            minimum_severity,
            lineage: ScopeLineage::new(),
            invalid_severity_count: 0,
            invalid_metric_count: 0,
            runtime_diagnostics,
            completed_span_context_ttl,
        }
    }

    #[doc(hidden)]
    pub fn process(&mut self, event: &EventView<'_>) {
        self.process_with_logger(event, None);
    }

    #[doc(hidden)]
    pub fn process_with_logger(&mut self, event: &EventView<'_>, logger: Option<&SdkLogger>) {
        if !super::otel::accept_otlp_timestamp(event, &self.runtime_diagnostics) {
            return;
        }
        let expired_count = self
            .lineage
            .expire_completed(*event.timestamp(), self.completed_span_context_ttl);
        if expired_count > 0 {
            let count = self.runtime_diagnostics.record(
                "otel.completed_log_context_expired",
                format!("OpenTelemetry expired {expired_count} completed log contexts"),
                expired_count,
            );
            if should_relog_runtime_diagnostic(count) {
                log::warn!(
                    target: "nemo_relay.observability",
                    event = "otel_completed_log_context_expired",
                    expired_count;
                    "OpenTelemetry expired completed log contexts"
                );
            }
        }
        match event.scope_category() {
            Some(nemo_relay_types::api::event::ScopeCategory::Start) => {
                self.lineage.process_start(event);
            }
            Some(nemo_relay_types::api::event::ScopeCategory::End) => {
                self.lineage.process_end(event)
            }
            None => self.process_mark(event, logger),
        }
    }

    #[doc(hidden)]
    pub fn process_mark(&mut self, event: &EventView<'_>, logger: Option<&SdkLogger>) {
        match classify_metric_mark(event) {
            MetricMarkClassification::NotMetric => {}
            MetricMarkClassification::Valid(_) => return,
            MetricMarkClassification::Invalid(error) => {
                self.invalid_metric_count = self.invalid_metric_count.saturating_add(1);
                let diagnostic_count = self.runtime_diagnostics.record(
                    "otel.metric_mark_invalid",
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
                return;
            }
        }
        let severity = match mark_severity(event) {
            Ok(severity) => severity,
            Err(error) => {
                self.invalid_severity_count = self.invalid_severity_count.saturating_add(1);
                let diagnostic_count = self.runtime_diagnostics.record(
                    "otel.log_mark_invalid_severity",
                    format!(
                        "OpenTelemetry log mark {:?} was dropped: {error}",
                        event.name()
                    ),
                    1,
                );
                if should_relog_runtime_diagnostic(diagnostic_count) {
                    log::warn!(
                        target: "nemo_relay.observability",
                        event = "otel_log_invalid_severity",
                        mark_name = event.name();
                        "OpenTelemetry log mark was dropped: {error}"
                    );
                }
                return;
            }
        };
        if severity < self.minimum_severity {
            return;
        }

        let logger = logger.unwrap_or(&self.logger);
        let mut record = logger.create_log_record();
        record.set_timestamp(super::otel::to_system_time(*event.timestamp()));
        record.set_observed_timestamp(SystemTime::now());
        let (otel_severity, severity_text) = otel_severity(severity);
        record.set_severity_number(otel_severity);
        record.set_severity_text(severity_text);
        if let Some(body) = event.data().and_then(json_body) {
            record.set_body(body);
        }
        add_log_attributes(&mut record, event);
        if let Some(context) = self.lineage.parent_context(event) {
            record.set_trace_context(
                context.trace_id(),
                context.span_id(),
                Some(context.trace_flags()),
            );
        }
        logger.emit(record);
    }
}

pub(crate) fn mark_severity(event: &EventView<'_>) -> std::result::Result<LogSeverity, String> {
    let Some(value) = event
        .metadata()
        .and_then(Json::as_object)
        .and_then(|metadata| metadata.get(LOG_SEVERITY_METADATA_KEY))
    else {
        return Ok(LogSeverity::Info);
    };
    let value = value.as_str().ok_or_else(|| {
        format!("{LOG_SEVERITY_METADATA_KEY} must be a string after sanitization")
    })?;
    value
        .parse::<LogSeverity>()
        .map_err(|error| error.to_string())
}

pub(crate) fn otel_severity(severity: LogSeverity) -> (Severity, &'static str) {
    match severity {
        LogSeverity::Trace => (Severity::Trace, "TRACE"),
        LogSeverity::Debug => (Severity::Debug, "DEBUG"),
        LogSeverity::Info => (Severity::Info, "INFO"),
        LogSeverity::Warn => (Severity::Warn, "WARN"),
        LogSeverity::Error => (Severity::Error, "ERROR"),
    }
}

pub(crate) fn add_log_attributes(
    record: &mut opentelemetry_sdk::logs::SdkLogRecord,
    event: &EventView<'_>,
) {
    record.add_attribute("nemo_relay.atof.version", ATOF_VERSION);
    record.add_attribute("nemo_relay.mark.name", event.name().to_string());
    record.add_attribute("nemo_relay.mark.uuid", event.uuid().to_string());
    if let Some(root_uuid) = event.propagation_root_uuid() {
        record.add_attribute("nemo_relay.session.instance_id", root_uuid.to_string());
    }
    if let Some(parent_uuid) = event.parent_uuid() {
        record.add_attribute("nemo_relay.mark.parent_uuid", parent_uuid.to_string());
    }
    if let Some(category) = event.category() {
        record.add_attribute("nemo_relay.mark.category", category.as_str().to_string());
    }
    if let Some(profile) = event.category_profile()
        && let Ok(value) = serde_json::to_value(profile)
        && let Some(value) = json_any_value(&value, true)
    {
        record.add_attribute("nemo_relay.mark.category_profile", value);
    }
    if let Some(schema) = event.data_schema() {
        record.add_attribute("nemo_relay.mark.data_schema.name", schema.name.clone());
        record.add_attribute(
            "nemo_relay.mark.data_schema.version",
            schema.version.clone(),
        );
    }
    if let Some(metadata) = sanitized_metadata(event.metadata())
        && let Some(value) = json_any_value(&metadata, true)
    {
        record.add_attribute("nemo_relay.mark.metadata", value);
    }
}

pub(crate) fn sanitized_metadata(metadata: Option<&Json>) -> Option<Json> {
    let metadata = metadata?.clone();
    match metadata {
        Json::Object(mut object) => {
            object.remove(LOG_SEVERITY_METADATA_KEY);
            (!object.is_empty()).then_some(Json::Object(object))
        }
        other => Some(other),
    }
}

pub(crate) fn json_body(value: &Json) -> Option<AnyValue> {
    (!value.is_null())
        .then(|| json_any_value(value, true))
        .flatten()
}

pub(crate) fn json_any_value(value: &Json, nested: bool) -> Option<AnyValue> {
    match value {
        Json::Null => nested.then(|| AnyValue::from("null")),
        Json::Bool(value) => Some(AnyValue::Boolean(*value)),
        Json::String(value) => Some(AnyValue::from(value.clone())),
        Json::Number(value) => {
            if let Some(value) = value.as_i64() {
                Some(AnyValue::Int(value))
            } else if let Some(value) = value.as_u64() {
                i64::try_from(value)
                    .map(AnyValue::Int)
                    .ok()
                    .or_else(|| Some(AnyValue::from(value.to_string())))
            } else {
                value.as_f64().map(AnyValue::Double)
            }
        }
        Json::Array(values) => Some(AnyValue::ListAny(Box::new(
            values
                .iter()
                .filter_map(|value| json_any_value(value, true))
                .collect(),
        ))),
        Json::Object(values) => Some(AnyValue::Map(Box::new(json_map(values)))),
    }
}

pub(crate) fn json_map(values: &Map<String, Json>) -> HashMap<Key, AnyValue> {
    values
        .iter()
        .filter_map(|(key, value)| {
            json_any_value(value, true).map(|value| (Key::new(key.clone()), value))
        })
        .collect()
}

impl LogSubscriberInner {
    pub fn host_ref(&self) -> Arc<dyn crate::host::ObservabilityHost> {
        self.host.get()
    }
}

impl OpenTelemetryLogSubscriber {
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
#[path = "../tests/unit/otel_logs_detached_tests.rs"]
mod otel_logs_detached_tests;
