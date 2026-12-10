// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Built-in observability plugin component.
//!
//! This module packages NeMo Relay's first-party observability exporters behind
//! the shared plugin configuration system. Each exporter section is opt-in:
//! omitted sections and sections with `enabled = false` validate but do not
//! register subscribers or construct exporters.
//!
//! The plugin intentionally infers subscriber names from the component namespace
//! so configuration remains portable across bindings. Agent Trajectory
//! Observability Format (ATOF) registers one global subscriber when enabled.
//! Typed OpenTelemetry endpoints share one global fan-out subscriber. Agent
//! Trajectory Interchange Format (ATIF) uses a global dispatcher that detects
//! top-level agent or turn scopes and creates one scope-local exporter for each
//! trajectory run. Coding-agent turns that need bounded traces carry role
//! metadata; their declared scope type is preserved in the exported event
//! stream.
//!
//! Configuration types form the public reference. Registration, dispatch, and
//! upload helpers marked `doc(hidden)` retain public visibility for existing
//! cross-crate callers but are implementation details of the built-in plugin.

use crate::OpenTelemetryTlsConfig;
use crate::delivery_diagnostics::{
    DeliveryDiagnostics, Operation, http_class, io_class, request_class,
};
use nemo_relay_diagnostics::FailureClass;

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};
use std::future::Future;
use std::net::IpAddr;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::path::{Component, Path, PathBuf};
use std::pin::Pin;
use std::sync::atomic::AtomicU8;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as Json};
use uuid::Uuid;

use nemo_relay_types::api::event::{Event, LogSeverity, ScopeCategory, ValidatedMetricMeasurement};

use nemo_relay_types::api::scope::ScopeType;

use nemo_relay_types::config_editor::{
    EditorConfig, EditorFieldKind, EditorFieldSpec, EditorListItemSpec, EditorSchema,
    EditorTaggedUnionSpec, EditorVariantSpec,
};
use nemo_relay_types::error::FlowError;

use crate::atif::{AtifAgentInfo, AtifExporter};
use crate::atof::{
    AtofEndpointFieldNamePolicy, AtofEndpointTransport, AtofExporter,
    AtofExporterConfig as CoreAtofExporterConfig, AtofExporterMode, AtofFileSinkConfig,
    AtofSinkConfig as CoreAtofSinkConfig, AtofStreamSinkConfig,
};
use crate::header_file::{PlaintextPolicy, redacted_origin};
use crate::otel::{
    OpenTelemetryConfig as CoreOpenTelemetryConfig,
    OpenTelemetryFileSinkConfig as CoreOpenTelemetryFileSinkConfig, OpenTelemetrySubscriber,
    OtlpFileSinkMode, OtlpFileSinkSettings, OtlpTransport, absolute_otlp_file_sink_directory,
    default_otlp_file_sink_filename, otlp_file_sink_directory_is_blank,
    resolve_http_trace_endpoint, validate_otlp_file_sink_filename,
};
use crate::otel_file::OtlpFileFormat;
use crate::otel_logs::{
    OpenTelemetryLogConfig as CoreOpenTelemetryLogConfig, OpenTelemetryLogSubscriber,
    resolve_http_log_endpoint,
};
use crate::otel_metrics::{
    MetricTemporality, OpenTelemetryMetricConfig as CoreOpenTelemetryMetricConfig,
    OpenTelemetryMetricSubscriber, resolve_http_metric_endpoint,
};
use crate::otel_signal::{MetricMarkClassification, classify_metric_mark, validate_signal_headers};
use crate::private_file::atomic_private_write;
use crate::{
    MarkProjection, OpenTelemetryType, OtlpAttributeMapping, default_mark_exclude_names,
    validate_attribute_mappings, validate_metadata_promotion_prefixes,
};

use crate::host::{
    ATIF_RUNTIME_DELIVERY_FAILURE_MARKER, EventSubscriberFn, OTEL_RUNTIME_DELIVERY_FAILURE_MARKER,
};
use nemo_relay_plugin::component::{
    ConfigDiagnostic, ConfigPolicy, DiagnosticLevel, Plugin, PluginComponentSpec, PluginError,
    PluginRegistration, PluginRegistrationCleanupOutcome, PluginRegistrationContext,
    Result as PluginResult, RuntimeDiagnostic, UnsupportedBehavior, apply_global_config_policy,
};

/// The plugin kind registered by the core crate.
pub const OBSERVABILITY_PLUGIN_KIND: &str = "observability";
/// Environment variable listing hosts allowed to receive automatic OTLP exports over plaintext HTTP.
pub const AUTOMATIC_INSECURE_HTTP_HOSTS_VARIABLE: &str = "NEMO_RELAY_OTEL_INSECURE_HTTP_HOSTS";
/// Top-level observability component wrapper.
///
/// Use this wrapper when constructing a [`PluginComponentSpec`] from Rust
/// instead of hand-writing the generic plugin component shape. The component
/// kind is always [`OBSERVABILITY_PLUGIN_KIND`].
#[derive(Debug, Clone)]
pub struct ComponentSpec {
    /// Whether the observability component should be activated.
    pub enabled: bool,
    /// Observability config for this top-level component.
    pub config: ObservabilityConfig,
}

impl ComponentSpec {
    /// Creates an enabled observability component spec.
    ///
    /// The returned component can be converted into the generic plugin config
    /// entry with `PluginComponentSpec::from(...)`.
    pub fn new(config: ObservabilityConfig) -> Self {
        Self {
            enabled: true,
            config,
        }
    }
}

impl From<ComponentSpec> for PluginComponentSpec {
    fn from(value: ComponentSpec) -> Self {
        let Json::Object(config) = serde_json::to_value(value.config)
            .expect("observability config should serialize to object")
        else {
            unreachable!("observability config must serialize to object");
        };

        PluginComponentSpec {
            kind: OBSERVABILITY_PLUGIN_KIND.to_string(),
            enabled: value.enabled,
            config,
        }
    }
}

/// Canonical config document for the observability plugin component.
///
/// Every section is optional. A missing section has the same activation
/// behavior as a section with `enabled = false`: it contributes no runtime
/// subscribers and performs no export work.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct ObservabilityConfig {
    /// Observability config schema version.
    #[serde(default = "default_observability_config_version")]
    pub version: u32,
    /// Filesystem-backed raw ATOF JSONL export.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atof: Option<AtofSectionConfig>,
    /// Per-top-level-agent ATIF trajectory export.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub atif: Option<AtifSectionConfig>,
    /// OpenTelemetry trace export.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub opentelemetry: Option<OpenTelemetrySectionConfig>,
    /// Observability-local unsupported-config policy.
    #[serde(default)]
    pub policy: ConfigPolicy,
    /// Whether LLM start events retain complete sanitized request payloads.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub enable_full_payloads: bool,
    /// Non-loopback hosts trusted to receive plain HTTP or WebSocket exports and configured headers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub insecure_http_hosts: Option<Vec<String>>,
}

impl Default for ObservabilityConfig {
    fn default() -> Self {
        Self {
            version: default_observability_config_version(),
            atof: None,
            atif: None,
            opentelemetry: None,
            policy: ConfigPolicy::default(),
            enable_full_payloads: false,
            insecure_http_hosts: None,
        }
    }
}

/// Multi-endpoint OpenTelemetry export settings.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OpenTelemetrySectionConfig {
    /// Whether OpenTelemetry export is active.
    #[serde(default)]
    pub enabled: bool,
    /// Independently configured OTLP destinations.
    #[serde(
        default,
        rename = "traces",
        alias = "endpoints",
        skip_serializing_if = "Vec::is_empty"
    )]
    pub endpoints: Vec<OpenTelemetryEndpointConfig>,
    /// Local file destinations that receive the same projected spans.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub file_sinks: Vec<OpenTelemetryFileSinkConfig>,
    /// Optional OTLP log pipeline sourced from non-metric marks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub logs: Option<OpenTelemetryLogSectionConfig>,
    /// Optional OTLP metric pipeline sourced from Relay metric marks.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub metrics: Option<OpenTelemetryMetricSectionConfig>,
}

/// Signal-common OTLP destination fields used by logs and metrics.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OpenTelemetrySignalEndpointConfig {
    /// Required OTLP endpoint. Bare HTTP authorities gain the signal path.
    pub endpoint: String,
    /// Certificate and private key file paths for this endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tls: Option<OpenTelemetryTlsConfig>,
    /// OTLP transport: `http_binary` or `grpc`.
    #[serde(default = "default_otlp_transport")]
    #[schemars(schema_with = "otlp_transport_schema")]
    pub transport: String,
    /// Extra exporter headers or metadata.
    #[serde(default)]
    pub headers: HashMap<String, String>,
    /// Exporter headers mapped to environment variable names.
    #[serde(default)]
    pub header_env: HashMap<String, String>,
    /// Exporter headers mapped to files read immediately before each export.
    #[serde(default)]
    pub header_file: HashMap<String, String>,
    /// Extra resource attributes.
    #[serde(default)]
    pub resource_attributes: HashMap<String, String>,
    /// Literal root-scope Event metadata prefixes copied to OTLP resource attributes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub promote_resource_metadata_prefixes: Vec<String>,
    /// `service.name` resource attribute.
    #[serde(default = "default_otel_service_name")]
    pub service_name: String,
    /// Optional `service.namespace` resource attribute.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_namespace: Option<String>,
    /// Optional `service.version` resource attribute.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_version: Option<String>,
    /// Instrumentation scope name.
    #[serde(default = "default_otel_instrumentation_scope")]
    pub instrumentation_scope: String,
    /// OTLP request timeout in milliseconds.
    #[serde(default = "default_timeout_millis")]
    pub timeout_millis: u64,
}

/// OTLP log pipeline settings.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OpenTelemetryLogSectionConfig {
    /// Whether log export is active.
    #[serde(default)]
    pub enabled: bool,
    /// Explicit log destinations. When omitted, destinations derive from trace endpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoints: Option<Vec<OpenTelemetrySignalEndpointConfig>>,
    /// Minimum exported telemetry-log severity.
    #[serde(default = "default_otel_log_minimum_severity")]
    #[schemars(schema_with = "log_severity_schema")]
    pub minimum_severity: String,
    /// Maximum queued log records.
    #[serde(default = "default_otel_log_max_queue_size")]
    pub max_queue_size: usize,
    /// Maximum log records in one batch.
    #[serde(default = "default_otel_log_max_export_batch_size")]
    pub max_export_batch_size: usize,
    /// Maximum delay before exporting a non-full log batch.
    #[serde(default = "default_otel_log_scheduled_delay_millis")]
    pub scheduled_delay_millis: u64,
    /// Positive duration for retaining completed scope context for late logs.
    #[serde(default = "default_completed_span_context_ttl_millis")]
    pub completed_span_context_ttl_millis: u64,
}

/// Return the default completed-span context lifetime in milliseconds used by observability configuration.
pub fn default_completed_span_context_ttl_millis() -> u64 {
    60_000
}

impl Default for OpenTelemetryLogSectionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            endpoints: None,
            minimum_severity: default_otel_log_minimum_severity(),
            max_queue_size: default_otel_log_max_queue_size(),
            max_export_batch_size: default_otel_log_max_export_batch_size(),
            scheduled_delay_millis: default_otel_log_scheduled_delay_millis(),
            completed_span_context_ttl_millis: default_completed_span_context_ttl_millis(),
        }
    }
}

/// OTLP metric pipeline settings.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OpenTelemetryMetricSectionConfig {
    /// Whether metric export is active.
    #[serde(default)]
    pub enabled: bool,
    /// Explicit metric destinations. When omitted, destinations derive from trace endpoints.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoints: Option<Vec<OpenTelemetrySignalEndpointConfig>>,
    /// Collection and export interval in milliseconds.
    #[serde(default = "default_otel_metric_export_interval_millis")]
    pub export_interval_millis: u64,
    /// Preferred aggregation temporality.
    #[serde(default = "default_otel_metric_temporality")]
    #[schemars(schema_with = "metric_temporality_schema")]
    pub temporality: String,
    /// Maximum retained metric instruments per destination.
    #[serde(default = "default_otel_metric_max_instruments")]
    pub max_instruments: usize,
    /// Maximum series per instrument.
    #[serde(default = "default_otel_metric_cardinality_limit")]
    pub cardinality_limit: usize,
}

impl Default for OpenTelemetryMetricSectionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            endpoints: None,
            export_interval_millis: default_otel_metric_export_interval_millis(),
            temporality: default_otel_metric_temporality(),
            max_instruments: default_otel_metric_max_instruments(),
            cardinality_limit: default_otel_metric_cardinality_limit(),
        }
    }
}

/// One typed OTLP destination.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OpenTelemetryEndpointConfig {
    /// Semantic projection emitted by this endpoint.
    #[serde(rename = "type")]
    pub otel_type: OpenTelemetryType,
    /// Required OTLP endpoint.
    pub endpoint: String,
    /// Certificate and private key file paths for this endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tls: Option<OpenTelemetryTlsConfig>,
    /// Representation used for point-in-time marks.
    #[serde(default)]
    #[schemars(schema_with = "mark_projection_schema")]
    pub mark_projection: MarkProjection,
    /// Mark names excluded from tool projection.
    #[serde(default = "default_mark_exclude_names")]
    pub mark_exclude_names: Vec<String>,
    /// Projected attributes copied to aliases.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attribute_mappings: Vec<OtlpAttributeMapping>,
    /// Literal Event metadata prefixes copied to top-level OTLP attributes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub promote_metadata_prefixes: Vec<String>,
    /// Literal root-scope Event metadata prefixes copied to OTLP resource attributes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub promote_resource_metadata_prefixes: Vec<String>,
    /// OTLP transport: `http_binary` or `grpc`.
    #[serde(default = "default_otlp_transport")]
    #[schemars(schema_with = "otlp_transport_schema")]
    pub transport: String,
    /// Extra exporter headers or metadata.
    #[serde(default)]
    pub headers: HashMap<String, String>,
    /// Exporter headers mapped to environment variable names.
    #[serde(default)]
    pub header_env: HashMap<String, String>,
    /// Exporter headers mapped to files read immediately before each export.
    #[serde(default)]
    pub header_file: HashMap<String, String>,
    /// Extra resource attributes.
    #[serde(default)]
    pub resource_attributes: HashMap<String, String>,
    /// `service.name` resource attribute.
    #[serde(default = "default_otel_service_name")]
    pub service_name: String,
    /// Optional `service.namespace` resource attribute.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_namespace: Option<String>,
    /// Optional `service.version` resource attribute.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_version: Option<String>,
    /// Instrumentation scope name.
    #[serde(default = "default_otel_instrumentation_scope")]
    pub instrumentation_scope: String,
    /// OTLP request timeout in milliseconds.
    #[serde(default = "default_timeout_millis")]
    pub timeout_millis: u64,
    /// Maximum completed spans buffered before the endpoint drops new spans.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_queue_size: Option<usize>,
    /// Maximum spans exported in one batch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_export_batch_size: Option<usize>,
    /// Maximum delay before exporting a non-full batch, in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduled_delay_millis: Option<u64>,
    /// How long completed scopes retain trace context for late marks, in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed_span_context_ttl_millis: Option<u64>,
}

/// One local file destination for projected OTLP spans.
///
/// A file sink writes the same `ExportTraceServiceRequest` an OTLP endpoint
/// would receive, so a consumer that reads trajectories as artifacts needs no
/// collector. It shares the projection and batching settings with
/// [`OpenTelemetryEndpointConfig`] and drops the fields that only a network
/// destination has: endpoint, transport, headers, and timeout.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct OpenTelemetryFileSinkConfig {
    /// Semantic projection written to this file.
    #[serde(rename = "type", default)]
    pub otel_type: OpenTelemetryType,
    /// Directory containing the output file.
    pub output_directory: PathBuf,
    /// Output filename. Defaults to a timestamped name for the chosen format.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filename: Option<String>,
    /// On-disk encoding: `json_lines` or `proto`.
    #[serde(default)]
    #[schemars(schema_with = "otlp_file_format_schema")]
    pub format: OtlpFileFormat,
    /// File open mode: `append` or `overwrite`.
    #[serde(default = "default_otlp_file_sink_mode")]
    #[schemars(schema_with = "otlp_file_sink_mode_schema")]
    pub mode: String,
    /// Representation used for point-in-time marks.
    #[serde(default)]
    #[schemars(schema_with = "mark_projection_schema")]
    pub mark_projection: MarkProjection,
    /// Mark names excluded from tool projection.
    #[serde(default = "default_mark_exclude_names")]
    pub mark_exclude_names: Vec<String>,
    /// Projected attributes copied to aliases.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attribute_mappings: Vec<OtlpAttributeMapping>,
    /// Literal Event metadata prefixes copied to top-level OTLP attributes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub promote_metadata_prefixes: Vec<String>,
    /// Literal root-scope Event metadata prefixes copied to OTLP resource attributes.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub promote_resource_metadata_prefixes: Vec<String>,
    /// Extra resource attributes.
    #[serde(default)]
    pub resource_attributes: HashMap<String, String>,
    /// `service.name` resource attribute.
    #[serde(default = "default_otel_service_name")]
    pub service_name: String,
    /// Optional `service.namespace` resource attribute.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_namespace: Option<String>,
    /// Optional `service.version` resource attribute.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub service_version: Option<String>,
    /// Instrumentation scope name.
    #[serde(default = "default_otel_instrumentation_scope")]
    pub instrumentation_scope: String,
    /// Maximum completed spans buffered before the sink drops new spans.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_queue_size: Option<usize>,
    /// Maximum spans written in one batch.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_export_batch_size: Option<usize>,
    /// Maximum delay before writing a non-full batch, in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scheduled_delay_millis: Option<u64>,
    /// How long completed scopes retain trace context for late marks, in milliseconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completed_span_context_ttl_millis: Option<u64>,
}

/// Multi-sink ATOF JSONL exporter config.
///
/// When enabled, this section wraps
/// [`crate::atof::AtofExporter`] and writes the raw ATOF event
/// stream to one or more explicitly configured file or stream sinks.
#[derive(Debug, Clone, Default, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AtofSectionConfig {
    /// Whether ATOF JSONL export is active.
    #[serde(default)]
    pub enabled: bool,
    /// Destinations that each receive every raw ATOF event.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub sinks: Vec<AtofSinkSectionConfig>,
}

/// One plugin-managed destination for raw ATOF events.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AtofSinkSectionConfig {
    /// A local JSONL file.
    File(AtofFileSinkSectionConfig),
    /// A remote stream.
    Stream(AtofStreamSinkSectionConfig),
}

/// File sink settings for the ATOF plugin section.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AtofFileSinkSectionConfig {
    /// Directory containing the JSONL output file.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_directory: Option<PathBuf>,
    /// Output filename. Defaults to the native timestamped filename.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub filename: Option<String>,
    /// File open mode: `append` or `overwrite`.
    #[serde(default = "default_atof_mode")]
    #[schemars(schema_with = "atof_mode_schema")]
    pub mode: String,
}

/// Stream sink settings for the ATOF plugin section.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AtofStreamSinkSectionConfig {
    /// Endpoint URL.
    pub url: String,
    /// Transport: `http_post`, `websocket`, or `ndjson`.
    #[serde(default = "default_atof_endpoint_transport")]
    #[schemars(schema_with = "atof_endpoint_transport_schema")]
    pub transport: String,
    /// Headers applied to endpoint requests or handshakes.
    #[serde(default)]
    pub headers: HashMap<String, String>,
    /// Header names mapped to environment variables containing their values.
    #[serde(default)]
    pub header_env: HashMap<String, String>,
    /// Header names mapped to files read for each request or connection.
    #[serde(default)]
    pub header_file: HashMap<String, String>,
    /// Per-endpoint timeout in milliseconds.
    #[serde(default = "default_timeout_millis")]
    pub timeout_millis: u64,
    /// Field name policy applied before sending events: `preserve` or `replace_dots`.
    #[serde(default = "default_atof_endpoint_field_name_policy")]
    pub field_name_policy: String,
    /// Optional stable name used by other components to reference this endpoint.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
}

/// Per-trajectory ATIF exporter config.
///
/// When enabled, this section creates a dispatcher that opens a separate
/// [`crate::atif::AtifExporter`] for each top-level agent or turn scope. The
/// historical `{session_id}` placeholder in [`AtifSectionConfig::filename_template`] expands to
/// the trajectory scope UUID so concurrent sibling trajectories cannot overwrite each other's
/// files.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct AtifSectionConfig {
    /// Whether ATIF export is active.
    #[serde(default)]
    pub enabled: bool,
    /// Human-readable agent name.
    #[serde(default = "default_agent_name")]
    pub agent_name: String,
    /// Agent version string.
    #[serde(default = "default_agent_version")]
    pub agent_version: String,
    /// Default model name.
    #[serde(default = "default_model_name")]
    pub model_name: String,
    /// Tool definitions available to the agent.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_definitions: Option<Vec<Json>>,
    /// Extra ATIF agent metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub extra: Option<Json>,
    /// Directory containing trajectory JSON files. Ignored when [`storage`] is non-empty.
    ///
    /// [`storage`]: Self::storage
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub output_directory: Option<PathBuf>,
    /// Filename template. The historical `{session_id}` placeholder is always replaced with the
    /// top-level trajectory scope UUID. `{metadata.<path>:-fallback}` placeholders sanitize strings from the
    /// top-level scope metadata into path-safe filename fragments or use the optional literal
    /// fallback. When [`storage`] is non-empty, the rendered filename is appended to each
    /// backend's key prefix.
    ///
    /// [`storage`]: Self::storage
    #[serde(default = "default_atif_filename_template")]
    pub filename_template: String,
    /// Optional list of remote storage destinations. When non-empty, completed
    /// trajectories are uploaded to every configured backend instead of being
    /// written locally; the local file write at [`output_directory`] is
    /// skipped. Backends are independent: an upload failure on one destination
    /// is recorded against that destination and skipped on subsequent
    /// trajectories, while the other destinations continue to receive writes.
    ///
    /// [`output_directory`]: Self::output_directory
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub storage: Vec<AtifStorageConfig>,
    /// Keep raw events in `extra.observed_events`. Defaults to `true`.
    #[serde(default = "default_atif_include_payloads")]
    pub include_observed_events: bool,
    /// Keep full provider requests in step `extra.llm_request` fields. Defaults to `true`.
    #[serde(default = "default_atif_include_payloads")]
    pub include_llm_requests: bool,
}

/// Return the default inclusion flag for ATIF payloads used by observability configuration.
pub fn default_atif_include_payloads() -> bool {
    true
}

impl Default for AtifSectionConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            agent_name: default_agent_name(),
            agent_version: default_agent_version(),
            model_name: default_model_name(),
            tool_definitions: None,
            extra: None,
            output_directory: None,
            filename_template: default_atif_filename_template(),
            storage: Vec::new(),
            include_observed_events: true,
            include_llm_requests: true,
        }
    }
}

/// Remote storage destination for ATIF trajectory files.
///
/// When [`AtifSectionConfig::storage`] is non-empty, the ATIF dispatcher
/// uploads each completed trajectory to every configured backend instead of
/// writing it to the local filesystem. The shape is tagged with a `type`
/// discriminator so additional backends (for example, Azure Blob Storage) can
/// be added without breaking existing configs.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum AtifStorageConfig {
    /// HTTP endpoint storage.
    Http(HttpStorageConfig),
    /// S3-compatible object storage.
    ///
    /// Non-secret connection settings (`region`, `endpoint_url`, `allow_http`)
    /// and the static `access_key_id` may be set directly. The secret
    /// credential fields (`secret_access_key_var`, `session_token_var`) must
    /// reference the *name* of an environment variable that holds the secret,
    /// so multiple S3 destinations can coexist in one config without writing
    /// secrets into checked-in files. Any field left unset falls back to the
    /// matching `AWS_*` environment variable (`AWS_ACCESS_KEY_ID`,
    /// `AWS_SECRET_ACCESS_KEY`, `AWS_SESSION_TOKEN`, `AWS_REGION`,
    /// `AWS_ENDPOINT_URL`, `AWS_ALLOW_HTTP`).
    S3(S3StorageConfig),
}

/// S3-compatible storage settings for ATIF trajectory upload.
///
/// Every connection field is optional. Unset fields fall back to the matching
/// `AWS_*` environment variable, preserving the env-driven workflow while
/// letting one config file fully describe a destination when needed. Secret
/// credentials are referenced by env var *name* (the `_var` suffix), so
/// multiple destinations can each carry their own credentials without leaking
/// secret material into the config.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct S3StorageConfig {
    /// Destination bucket name. Must be non-empty.
    pub bucket: String,
    /// Optional key prefix applied to every uploaded object. A trailing `/` is
    /// inserted automatically when one is missing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub key_prefix: Option<String>,
    /// Static AWS access key ID. When unset, `AWS_ACCESS_KEY_ID` is used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub access_key_id: Option<String>,
    /// Name of the environment variable that holds the static secret access
    /// key. Validated to be non-empty and present at plugin initialization
    /// time. When unset, `AWS_SECRET_ACCESS_KEY` is used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub secret_access_key_var: Option<String>,
    /// Name of the environment variable that holds the optional STS session
    /// token. Validated to be non-empty and present at plugin initialization
    /// time. When unset, `AWS_SESSION_TOKEN` is used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_token_var: Option<String>,
    /// AWS region for the bucket. When unset, `AWS_REGION` is used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    /// Endpoint URL override for S3-compatible storage (for example, MinIO).
    /// When unset, `AWS_ENDPOINT_URL` is used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub endpoint_url: Option<String>,
    /// Allow plain HTTP endpoints. When unset, `AWS_ALLOW_HTTP` is used.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub allow_http: Option<bool>,
}

/// HTTP endpoint settings for ATIF trajectory upload.
///
/// Completed trajectories are uploaded with `POST` and an
/// `application/json` body. Inline `headers` are merged with values resolved
/// from `header_env`; `header_env` values are environment variable names, not
/// secret values.
#[derive(Debug, Clone, Serialize, Deserialize, schemars::JsonSchema)]
pub struct HttpStorageConfig {
    /// Destination endpoint URL. Must use `http://` or `https://`.
    pub endpoint: String,
    /// Static request headers.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub headers: HashMap<String, String>,
    /// Request headers whose values are read from environment variables.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub header_env: HashMap<String, String>,
    /// Request headers whose values are read from files at upload time.
    #[serde(default, skip_serializing_if = "HashMap::is_empty")]
    pub header_file: HashMap<String, String>,
    /// Request timeout in milliseconds.
    #[serde(default = "default_timeout_millis")]
    pub timeout_millis: u64,
}

nemo_relay_types::editor_config! {
    impl ObservabilityConfig {
        version => {
            label: "version",
            kind: IntegerEnum,
            values: ["3", "4"],
        },
        atof => {
            label: "ATOF",
            kind: Section,
            optional: true,
            nested: AtofSectionConfig,
            default: AtofSectionConfig,
        },
        atif => {
            label: "ATIF",
            kind: Section,
            optional: true,
            nested: AtifSectionConfig,
            default: AtifSectionConfig,
        },
        opentelemetry => {
            label: "OpenTelemetry",
            kind: Section,
            optional: true,
            nested: OpenTelemetrySectionConfig,
            default: OpenTelemetrySectionConfig,
        },
        policy => {
            label: "policy",
            kind: Section,
            nested: ConfigPolicy,
            default: ConfigPolicy,
        },
        enable_full_payloads => { label: "enable_full_payloads", kind: Boolean },
        insecure_http_hosts => {
            label: "insecure_http_hosts",
            kind: List,
            optional: true,
            list: &nemo_relay_types::config_editor::STRING_LIST_ITEM,
        },
    }
}

nemo_relay_types::editor_config! {
    impl OpenTelemetrySectionConfig {
        enabled => { label: "enabled", kind: Boolean },
        endpoints => { label: "traces", kind: List, name: "traces", list: &OPENTELEMETRY_ENDPOINT_LIST },
        file_sinks => { label: "file_sinks", kind: List, list: &OPENTELEMETRY_FILE_SINK_LIST },
        logs => {
            label: "logs",
            kind: Section,
            optional: true,
            nested: OpenTelemetryLogSectionConfig,
            default: OpenTelemetryLogSectionConfig,
        },
        metrics => {
            label: "metrics",
            kind: Section,
            optional: true,
            nested: OpenTelemetryMetricSectionConfig,
            default: OpenTelemetryMetricSectionConfig,
        },
    }
}

nemo_relay_types::editor_config! {
    impl OpenTelemetryLogSectionConfig {
        enabled => { label: "enabled", kind: Boolean },
        endpoints => {
            label: "endpoints",
            kind: List,
            optional: true,
            list: &OPENTELEMETRY_SIGNAL_ENDPOINT_LIST,
        },
        minimum_severity => {
            label: "minimum_severity",
            kind: Enum,
            values: ["trace", "debug", "info", "warn", "warning", "error"],
        },
        max_queue_size => { label: "max_queue_size", kind: Integer },
        max_export_batch_size => { label: "max_export_batch_size", kind: Integer },
        scheduled_delay_millis => { label: "scheduled_delay_millis", kind: Integer },
        completed_span_context_ttl_millis => { label: "completed_span_context_ttl_millis", kind: Integer },
    }
}

nemo_relay_types::editor_config! {
    impl OpenTelemetryMetricSectionConfig {
        enabled => { label: "enabled", kind: Boolean },
        endpoints => {
            label: "endpoints",
            kind: List,
            optional: true,
            list: &OPENTELEMETRY_SIGNAL_ENDPOINT_LIST,
        },
        export_interval_millis => { label: "export_interval_millis", kind: Integer },
        temporality => {
            label: "temporality",
            kind: Enum,
            values: ["cumulative", "delta", "low_memory"],
        },
        max_instruments => { label: "max_instruments", kind: Integer },
        cardinality_limit => { label: "cardinality_limit", kind: Integer },
    }
}

#[doc(hidden)]
pub const fn otel_editor_field(
    name: &'static str,
    kind: EditorFieldKind,
    enum_values: &'static [&'static str],
    optional: bool,
) -> EditorFieldSpec {
    EditorFieldSpec {
        name,
        label: name,
        kind,
        enum_values,
        optional,
        nested_schema: None,
        nested_default: None,
        list_item: None,
        tagged_union: None,
    }
}

#[doc(hidden)]
pub const fn otel_list_editor_field(
    name: &'static str,
    optional: bool,
    item: &'static EditorListItemSpec,
) -> EditorFieldSpec {
    EditorFieldSpec {
        name,
        label: name,
        kind: EditorFieldKind::List,
        enum_values: &[],
        optional,
        nested_schema: None,
        nested_default: None,
        list_item: Some(item),
        tagged_union: None,
    }
}

impl EditorConfig for OpenTelemetryTlsConfig {
    fn editor_schema() -> &'static EditorSchema {
        static SCHEMA: EditorSchema = EditorSchema {
            fields: &[
                otel_editor_field("certificate", EditorFieldKind::String, &[], true),
                otel_editor_field("client_certificate", EditorFieldKind::String, &[], true),
                otel_editor_field("private_key", EditorFieldKind::String, &[], true),
            ],
        };
        &SCHEMA
    }
}

#[doc(hidden)]
pub const fn otel_tls_editor_field() -> EditorFieldSpec {
    EditorFieldSpec {
        nested_schema: Some(<OpenTelemetryTlsConfig as EditorConfig>::editor_schema),
        ..otel_editor_field("tls", EditorFieldKind::Section, &[], true)
    }
}

impl EditorConfig for OpenTelemetryEndpointConfig {
    fn editor_schema() -> &'static EditorSchema {
        static SCHEMA: EditorSchema = EditorSchema {
            fields: &[
                otel_editor_field(
                    "type",
                    EditorFieldKind::Enum,
                    &["full", "gen_ai", "openinference"],
                    false,
                ),
                otel_tls_editor_field(),
                otel_editor_field("endpoint", EditorFieldKind::String, &[], false),
                otel_editor_field(
                    "mark_projection",
                    EditorFieldKind::Enum,
                    &["inherit", "event", "tool"],
                    false,
                ),
                otel_list_editor_field(
                    "mark_exclude_names",
                    false,
                    &nemo_relay_types::config_editor::STRING_LIST_ITEM,
                ),
                otel_editor_field("attribute_mappings", EditorFieldKind::List, &[], false),
                otel_editor_field(
                    "promote_metadata_prefixes",
                    EditorFieldKind::List,
                    &[],
                    true,
                ),
                otel_editor_field(
                    "promote_resource_metadata_prefixes",
                    EditorFieldKind::List,
                    &[],
                    true,
                ),
                otel_editor_field(
                    "transport",
                    EditorFieldKind::Enum,
                    &["http_binary", "grpc"],
                    false,
                ),
                otel_editor_field("service_name", EditorFieldKind::String, &[], false),
                otel_editor_field("service_namespace", EditorFieldKind::String, &[], true),
                otel_editor_field("service_version", EditorFieldKind::String, &[], true),
                otel_editor_field("instrumentation_scope", EditorFieldKind::String, &[], false),
                otel_editor_field("timeout_millis", EditorFieldKind::Integer, &[], false),
                otel_editor_field("max_queue_size", EditorFieldKind::Integer, &[], true),
                otel_editor_field("max_export_batch_size", EditorFieldKind::Integer, &[], true),
                otel_editor_field(
                    "scheduled_delay_millis",
                    EditorFieldKind::Integer,
                    &[],
                    true,
                ),
                otel_editor_field(
                    "completed_span_context_ttl_millis",
                    EditorFieldKind::Integer,
                    &[],
                    true,
                ),
                otel_editor_field("headers", EditorFieldKind::StringMap, &[], false),
                otel_editor_field("header_env", EditorFieldKind::StringMap, &[], false),
                otel_editor_field("header_file", EditorFieldKind::StringMap, &[], false),
                otel_editor_field(
                    "resource_attributes",
                    EditorFieldKind::StringMap,
                    &[],
                    false,
                ),
            ],
        };
        &SCHEMA
    }
}

impl EditorConfig for OpenTelemetryFileSinkConfig {
    fn editor_schema() -> &'static EditorSchema {
        static SCHEMA: EditorSchema = EditorSchema {
            fields: &[
                otel_editor_field(
                    "type",
                    EditorFieldKind::Enum,
                    &["full", "gen_ai", "openinference"],
                    false,
                ),
                otel_editor_field("output_directory", EditorFieldKind::String, &[], false),
                otel_editor_field("filename", EditorFieldKind::String, &[], true),
                otel_editor_field(
                    "format",
                    EditorFieldKind::Enum,
                    &["json_lines", "proto"],
                    false,
                ),
                otel_editor_field(
                    "mode",
                    EditorFieldKind::Enum,
                    &["append", "overwrite"],
                    false,
                ),
                otel_editor_field(
                    "mark_projection",
                    EditorFieldKind::Enum,
                    &["inherit", "event", "tool"],
                    false,
                ),
                otel_list_editor_field(
                    "mark_exclude_names",
                    false,
                    &nemo_relay_types::config_editor::STRING_LIST_ITEM,
                ),
                otel_editor_field("attribute_mappings", EditorFieldKind::List, &[], false),
                otel_editor_field(
                    "promote_metadata_prefixes",
                    EditorFieldKind::List,
                    &[],
                    true,
                ),
                otel_editor_field(
                    "promote_resource_metadata_prefixes",
                    EditorFieldKind::List,
                    &[],
                    true,
                ),
                otel_editor_field("service_name", EditorFieldKind::String, &[], false),
                otel_editor_field("service_namespace", EditorFieldKind::String, &[], true),
                otel_editor_field("service_version", EditorFieldKind::String, &[], true),
                otel_editor_field("instrumentation_scope", EditorFieldKind::String, &[], false),
                otel_editor_field("max_queue_size", EditorFieldKind::Integer, &[], true),
                otel_editor_field("max_export_batch_size", EditorFieldKind::Integer, &[], true),
                otel_editor_field(
                    "scheduled_delay_millis",
                    EditorFieldKind::Integer,
                    &[],
                    true,
                ),
                otel_editor_field(
                    "completed_span_context_ttl_millis",
                    EditorFieldKind::Integer,
                    &[],
                    true,
                ),
                otel_editor_field(
                    "resource_attributes",
                    EditorFieldKind::StringMap,
                    &[],
                    false,
                ),
            ],
        };
        &SCHEMA
    }
}

impl EditorConfig for OpenTelemetrySignalEndpointConfig {
    fn editor_schema() -> &'static EditorSchema {
        static SCHEMA: EditorSchema = EditorSchema {
            fields: &[
                otel_tls_editor_field(),
                otel_editor_field("endpoint", EditorFieldKind::String, &[], false),
                otel_editor_field(
                    "transport",
                    EditorFieldKind::Enum,
                    &["http_binary", "grpc"],
                    false,
                ),
                otel_editor_field("service_name", EditorFieldKind::String, &[], false),
                otel_editor_field("service_namespace", EditorFieldKind::String, &[], true),
                otel_editor_field("service_version", EditorFieldKind::String, &[], true),
                otel_editor_field("instrumentation_scope", EditorFieldKind::String, &[], false),
                otel_editor_field("timeout_millis", EditorFieldKind::Integer, &[], false),
                otel_editor_field("headers", EditorFieldKind::StringMap, &[], false),
                otel_editor_field("header_env", EditorFieldKind::StringMap, &[], false),
                otel_editor_field("header_file", EditorFieldKind::StringMap, &[], false),
                otel_editor_field(
                    "resource_attributes",
                    EditorFieldKind::StringMap,
                    &[],
                    false,
                ),
                otel_editor_field(
                    "promote_resource_metadata_prefixes",
                    EditorFieldKind::List,
                    &[],
                    true,
                ),
            ],
        };
        &SCHEMA
    }
}

/// Return the default OpenTelemetry endpoint editor value used by observability configuration.
pub fn default_opentelemetry_endpoint_editor_value() -> Json {
    serde_json::json!({
        "type": "full",
        "endpoint": "",
        "transport": "http_binary",
        "service_name": "unknown_service",
        "instrumentation_scope": "opentelemetry",
        "timeout_millis": 3000,
        "headers": {},
        "header_env": {},
        "header_file": {},
        "resource_attributes": {},
    })
}

static OPENTELEMETRY_ENDPOINT_LIST: EditorListItemSpec = EditorListItemSpec {
    kind: EditorFieldKind::Section,
    schema: Some(<OpenTelemetryEndpointConfig as EditorConfig>::editor_schema),
    default: Some(default_opentelemetry_endpoint_editor_value),
    tagged_union: None,
    list_item: None,
};

/// Return the default OpenTelemetry file sink editor value used by observability configuration.
pub fn default_opentelemetry_file_sink_editor_value() -> Json {
    serde_json::json!({
        "type": "full",
        "output_directory": "",
        "format": "json_lines",
        "mode": "overwrite",
        "service_name": "unknown_service",
        "instrumentation_scope": "opentelemetry",
        "resource_attributes": {},
    })
}

static OPENTELEMETRY_FILE_SINK_LIST: EditorListItemSpec = EditorListItemSpec {
    kind: EditorFieldKind::Section,
    schema: Some(<OpenTelemetryFileSinkConfig as EditorConfig>::editor_schema),
    default: Some(default_opentelemetry_file_sink_editor_value),
    tagged_union: None,
    list_item: None,
};

/// Return the default OpenTelemetry signal endpoint editor value used by observability configuration.
pub fn default_opentelemetry_signal_endpoint_editor_value() -> Json {
    serde_json::json!({
        "endpoint": "",
        "transport": "http_binary",
        "service_name": "unknown_service",
        "instrumentation_scope": "opentelemetry",
        "timeout_millis": 3000,
        "headers": {},
        "header_env": {},
        "header_file": {},
        "resource_attributes": {},
    })
}

static OPENTELEMETRY_SIGNAL_ENDPOINT_LIST: EditorListItemSpec = EditorListItemSpec {
    kind: EditorFieldKind::Section,
    schema: Some(<OpenTelemetrySignalEndpointConfig as EditorConfig>::editor_schema),
    default: Some(default_opentelemetry_signal_endpoint_editor_value),
    tagged_union: None,
    list_item: None,
};

nemo_relay_types::editor_config! {
    impl AtofSectionConfig {
        enabled => { label: "enabled", kind: Boolean },
        sinks => { label: "sinks", kind: List, list: &ATOF_SINK_LIST },
    }
}

nemo_relay_types::editor_config! {
    impl AtofFileSinkSectionConfig {
        output_directory => { label: "output_directory", kind: String, optional: true },
        filename => { label: "filename", kind: String, optional: true },
        mode => { label: "mode", kind: Enum, values: ["append", "overwrite"] },
    }
}

nemo_relay_types::editor_config! {
    impl AtofStreamSinkSectionConfig {
        url => { label: "url", kind: String },
        transport => { label: "transport", kind: Enum, values: ["http_post", "websocket", "ndjson"] },
        headers => { label: "headers", kind: StringMap },
        header_env => { label: "header_env", kind: StringMap },
        header_file => { label: "header_file", kind: StringMap },
        timeout_millis => { label: "timeout_millis", kind: Integer },
        field_name_policy => { label: "field_name_policy", kind: Enum, values: ["preserve", "replace_dots"] },
        name => { label: "name", kind: String, optional: true },
    }
}

nemo_relay_types::editor_config! {
    impl HttpStorageConfig {
        endpoint => { label: "endpoint", kind: String },
        headers => { label: "headers", kind: StringMap },
        header_env => { label: "header_env", kind: StringMap },
        header_file => { label: "header_file", kind: StringMap },
        timeout_millis => { label: "timeout_millis", kind: Integer },
    }
}

nemo_relay_types::editor_config! {
    impl S3StorageConfig {
        bucket => { label: "bucket", kind: String },
        key_prefix => { label: "key_prefix", kind: String, optional: true },
        access_key_id => { label: "access_key_id", kind: String, optional: true },
        secret_access_key_var => { label: "secret_access_key_var", kind: String, optional: true },
        session_token_var => { label: "session_token_var", kind: String, optional: true },
        region => { label: "region", kind: String, optional: true },
        endpoint_url => { label: "endpoint_url", kind: String, optional: true },
        allow_http => { label: "allow_http", kind: Boolean, optional: true },
    }
}

/// Return the default HTTP storage editor value used by observability configuration.
pub fn default_http_storage_editor_value() -> Json {
    serde_json::json!({"type": "http", "endpoint": "", "headers": {}, "header_env": {}, "header_file": {}, "timeout_millis": 3000})
}

/// Return the default S3 storage editor value used by observability configuration.
pub fn default_s3_storage_editor_value() -> Json {
    serde_json::json!({"type": "s3", "bucket": ""})
}

static ATIF_STORAGE_VARIANTS: [EditorVariantSpec; 2] = [
    EditorVariantSpec {
        label: "HTTP",
        tag: "http",
        schema: <HttpStorageConfig as EditorConfig>::editor_schema,
        default: default_http_storage_editor_value,
    },
    EditorVariantSpec {
        label: "S3",
        tag: "s3",
        schema: <S3StorageConfig as EditorConfig>::editor_schema,
        default: default_s3_storage_editor_value,
    },
];

static ATIF_STORAGE_TAGGED_UNION: EditorTaggedUnionSpec = EditorTaggedUnionSpec {
    discriminator: "type",
    variants: &ATIF_STORAGE_VARIANTS,
};

static ATIF_STORAGE_LIST: EditorListItemSpec = EditorListItemSpec {
    kind: EditorFieldKind::Section,
    schema: None,
    default: None,
    tagged_union: Some(&ATIF_STORAGE_TAGGED_UNION),
    list_item: None,
};

nemo_relay_types::editor_config! {
    impl AtifSectionConfig {
        enabled => { label: "enabled", kind: Boolean },
        agent_name => { label: "agent_name", kind: String },
        agent_version => { label: "agent_version", kind: String },
        model_name => { label: "model_name", kind: String },
        tool_definitions => { label: "tool_definitions", kind: List, optional: true, list: &nemo_relay_types::config_editor::JSON_LIST_ITEM },
        extra => { label: "extra", kind: Json, optional: true },
        output_directory => { label: "output_directory", kind: String, optional: true },
        filename_template => { label: "filename_template", kind: String },
        storage => { label: "storage", kind: List, optional: true, list: &ATIF_STORAGE_LIST },
        include_observed_events => { label: "include_observed_events", kind: Boolean },
        include_llm_requests => { label: "include_llm_requests", kind: Boolean },
    }
}

/// Return the default ATOF file sink editor value used by observability configuration.
pub fn default_atof_file_sink_editor_value() -> Json {
    serde_json::json!({"type": "file", "mode": "append"})
}

/// Return the default ATOF stream sink editor value used by observability configuration.
pub fn default_atof_stream_sink_editor_value() -> Json {
    serde_json::json!({
        "type": "stream",
        "url": "",
        "transport": "http_post",
        "headers": {},
        "header_env": {},
        "header_file": {},
        "timeout_millis": 3000,
        "field_name_policy": "preserve",
    })
}

static ATOF_SINK_VARIANTS: [EditorVariantSpec; 2] = [
    EditorVariantSpec {
        label: "File",
        tag: "file",
        schema: <AtofFileSinkSectionConfig as EditorConfig>::editor_schema,
        default: default_atof_file_sink_editor_value,
    },
    EditorVariantSpec {
        label: "Stream",
        tag: "stream",
        schema: <AtofStreamSinkSectionConfig as EditorConfig>::editor_schema,
        default: default_atof_stream_sink_editor_value,
    },
];

static ATOF_SINK_TAGGED_UNION: EditorTaggedUnionSpec = EditorTaggedUnionSpec {
    discriminator: "type",
    variants: &ATOF_SINK_VARIANTS,
};

static ATOF_SINK_LIST: EditorListItemSpec = EditorListItemSpec {
    kind: EditorFieldKind::Section,
    schema: None,
    default: None,
    tagged_union: Some(&ATOF_SINK_TAGGED_UNION),
    list_item: None,
};

/// Built-in observability component.
pub struct ObservabilityPlugin {
    host: Arc<dyn crate::host::ObservabilityHost>,
}

impl Plugin for ObservabilityPlugin {
    fn plugin_kind(&self) -> &str {
        ObservabilityPlugin::plugin_kind(self)
    }

    fn allows_multiple_components(&self) -> bool {
        ObservabilityPlugin::allows_multiple_components(self)
    }

    fn validate(&self, plugin_config: &Map<String, Json>) -> Vec<ConfigDiagnostic> {
        ObservabilityPlugin::validate(self, plugin_config)
    }

    fn validate_with_policy(
        &self,
        plugin_config: &Map<String, Json>,
        policy: &ConfigPolicy,
    ) -> Vec<ConfigDiagnostic> {
        ObservabilityPlugin::validate_with_policy(self, plugin_config, policy)
    }

    fn register<'a>(
        &'a self,
        plugin_config: &Map<String, Json>,
        ctx: &'a mut dyn PluginRegistrationContext,
    ) -> Pin<Box<dyn Future<Output = PluginResult<()>> + Send + 'a>> {
        let plugin_config = plugin_config.clone();
        Box::pin(async move {
            let config = parse_observability_config(&plugin_config)?;
            register_observability(config, ctx, &self.host)
        })
    }
}

/// Returns the JSON Schema for the observability component configuration.
pub fn observability_config_schema() -> serde_json::Value {
    serde_json::to_value(schemars::schema_for!(ObservabilityConfig))
        .expect("observability config schema should serialize")
}

#[doc(hidden)]
pub fn atof_mode_schema(
    generator: &mut schemars::r#gen::SchemaGenerator,
) -> schemars::schema::Schema {
    string_enum_schema(generator, &["append", "overwrite"], Some("append"))
}

/// A trace file sink defaults to `overwrite`, unlike the ATOF event sink: a run
/// that reuses a filename should not read as one trajectory appended to another.
pub fn otlp_file_sink_mode_schema(
    generator: &mut schemars::r#gen::SchemaGenerator,
) -> schemars::schema::Schema {
    string_enum_schema(generator, &["append", "overwrite"], Some("overwrite"))
}

#[doc(hidden)]
pub fn atof_endpoint_transport_schema(
    generator: &mut schemars::r#gen::SchemaGenerator,
) -> schemars::schema::Schema {
    string_enum_schema(
        generator,
        &["http_post", "websocket", "ndjson"],
        Some("http_post"),
    )
}

#[doc(hidden)]
pub fn otlp_transport_schema(
    generator: &mut schemars::r#gen::SchemaGenerator,
) -> schemars::schema::Schema {
    string_enum_schema(generator, &["http_binary", "grpc"], Some("http_binary"))
}

#[doc(hidden)]
pub fn otlp_file_format_schema(
    generator: &mut schemars::r#gen::SchemaGenerator,
) -> schemars::schema::Schema {
    string_enum_schema(generator, &["json_lines", "proto"], Some("json_lines"))
}

#[doc(hidden)]
pub fn mark_projection_schema(
    generator: &mut schemars::r#gen::SchemaGenerator,
) -> schemars::schema::Schema {
    string_enum_schema(generator, &["inherit", "event", "tool"], Some("inherit"))
}

#[doc(hidden)]
pub fn log_severity_schema(
    generator: &mut schemars::r#gen::SchemaGenerator,
) -> schemars::schema::Schema {
    string_enum_schema(
        generator,
        &["trace", "debug", "info", "warn", "warning", "error"],
        Some("info"),
    )
}

#[doc(hidden)]
pub fn metric_temporality_schema(
    generator: &mut schemars::r#gen::SchemaGenerator,
) -> schemars::schema::Schema {
    string_enum_schema(
        generator,
        &["cumulative", "delta", "low_memory"],
        Some("cumulative"),
    )
}

#[doc(hidden)]
pub fn string_enum_schema(
    generator: &mut schemars::r#gen::SchemaGenerator,
    values: &[&str],
    default: Option<&str>,
) -> schemars::schema::Schema {
    let mut schema: schemars::schema::SchemaObject =
        <String as schemars::JsonSchema>::json_schema(generator).into();
    schema.enum_values = Some(
        values
            .iter()
            .map(|value| Json::String((*value).into()))
            .collect(),
    );
    if let Some(default) = default {
        schema.metadata().default = Some(Json::String(default.into()));
    }
    schema.into()
}

#[doc(hidden)]
pub fn register_observability(
    config: ObservabilityConfig,
    ctx: &mut dyn PluginRegistrationContext,
    host: &Arc<dyn crate::host::ObservabilityHost>,
) -> PluginResult<()> {
    if config.version != 4 {
        return Err(PluginError::InvalidConfig(format!(
            "observability config version {} is unsupported; use version 4",
            config.version
        )));
    }
    let configured_hosts = config.insecure_http_hosts.as_deref().unwrap_or_default();
    let plaintext =
        PlaintextPolicy::from_hosts(configured_hosts).map_err(PluginError::InvalidConfig)?;
    register_full_payload_policy(config.enable_full_payloads, ctx, host)?;
    if let Some(atof) = config.atof.filter(|section| section.enabled) {
        register_atof_exporter(atof, &plaintext, ctx, host)?;
    }
    if let Some(atif) = config.atif.filter(|section| section.enabled) {
        register_atif_dispatcher(atif, &plaintext, ctx, host)?;
    }
    if otel_sdk_disabled() {
        return Ok(());
    }
    let automatic_signals = automatic_otlp_signals();
    let delivery = OtelDeliveryRecorders::default();
    match config.opentelemetry {
        Some(otel) if otel.enabled => {
            let automatic_active = match automatic_signals {
                Some(signals) => register_automatic_opentelemetry_with_delivery(
                    signals,
                    configured_hosts,
                    &plaintext,
                    ctx,
                    host,
                    &delivery,
                )?,
                None => false,
            };
            if !opentelemetry_section_is_empty(&otel) || automatic_signals.is_none() {
                register_opentelemetry_with_delivery(
                    otel,
                    &plaintext,
                    ctx,
                    automatic_active,
                    host,
                    &delivery,
                )?;
            }
        }
        Some(_) => {}
        None => {
            if let Some(signals) = automatic_signals {
                register_automatic_opentelemetry_with_delivery(
                    signals,
                    configured_hosts,
                    &plaintext,
                    ctx,
                    host,
                    &delivery,
                )?;
            }
        }
    }
    Ok(())
}

#[doc(hidden)]
pub fn opentelemetry_section_is_empty(section: &OpenTelemetrySectionConfig) -> bool {
    section.endpoints.is_empty()
        && section.file_sinks.is_empty()
        && !section.logs.as_ref().is_some_and(|logs| logs.enabled)
        && !section
            .metrics
            .as_ref()
            .is_some_and(|metrics| metrics.enabled)
}

#[doc(hidden)]
pub fn register_full_payload_policy(
    enabled: bool,
    ctx: &mut dyn PluginRegistrationContext,
    host: &Arc<dyn crate::host::ObservabilityHost>,
) -> PluginResult<()> {
    let host = Arc::clone(host);
    host.set_full_payloads_enabled(enabled)
        .map_err(observability_registration_error)?;
    ctx.add_registration(PluginRegistration::new(
        "observability",
        ctx.qualify_name("payload-policy"),
        Box::new(move || {
            host.set_full_payloads_enabled(false)
                .map_err(observability_registration_error)
        }),
    ));
    Ok(())
}

#[doc(hidden)]
pub fn register_atof_exporter(
    section: AtofSectionConfig,
    plaintext: &PlaintextPolicy,
    ctx: &mut dyn PluginRegistrationContext,
    host: &Arc<dyn crate::host::ObservabilityHost>,
) -> PluginResult<()> {
    let delivery = if section.sinks.is_empty() {
        DeliveryDiagnostics::default()
    } else {
        DeliveryDiagnostics::atof(ctx)
    };
    let exporters = section
        .sinks
        .into_iter()
        .enumerate()
        .map(|(index, sink)| {
            let config = CoreAtofExporterConfig {
                sink: build_atof_sink_config(index, sink)?,
            };
            let diagnostic_field = matches!(config.sink, CoreAtofSinkConfig::Stream(_))
                .then(|| format!("atof.sinks[{index}].url"));
            AtofExporter::new_with_plaintext_policy(
                config,
                plaintext,
                diagnostic_field,
                delivery.clone(),
            )
            .map(|exporter| exporter.with_host(Arc::clone(host)))
            .map(Arc::new)
            .map_err(|error| {
                PluginError::RegistrationFailed(format!("ATOF sinks[{index}]: {error}"))
            })
        })
        .collect::<PluginResult<Vec<_>>>()?;
    let subscribers = exporters
        .iter()
        .map(|exporter| exporter.subscriber())
        .collect::<Vec<_>>();
    let subscriber: EventSubscriberFn = Arc::new(move |event| {
        for subscriber in &subscribers {
            subscriber(event);
        }
    });

    ctx.register_subscriber("atof", subscriber)?;
    ctx.add_registration(PluginRegistration::new(
        "observability",
        ctx.qualify_name("atof.shutdown"),
        Box::new(move || {
            let mut first_error = None;
            for exporter in &exporters {
                if let Err(error) = exporter.shutdown() {
                    first_error.get_or_insert_with(|| observability_registration_error(error));
                }
            }
            first_error.map_or(Ok(()), Err)
        }),
    ));
    Ok(())
}

#[doc(hidden)]
pub fn build_atof_sink_config(
    index: usize,
    sink: AtofSinkSectionConfig,
) -> PluginResult<CoreAtofSinkConfig> {
    match sink {
        AtofSinkSectionConfig::File(file) => {
            let mode = AtofExporterMode::parse(&file.mode).ok_or_else(|| {
                PluginError::InvalidConfig(format!(
                    "ATOF sinks[{index}].mode must be 'append' or 'overwrite'"
                ))
            })?;
            let mut sink = AtofFileSinkConfig::new();
            sink.mode = mode;
            if let Some(output_directory) = file.output_directory {
                sink.output_directory = output_directory;
            }
            if let Some(filename) = file.filename {
                sink.filename = filename;
            }
            Ok(CoreAtofSinkConfig::File(sink))
        }
        AtofSinkSectionConfig::Stream(stream) => {
            let transport = AtofEndpointTransport::parse(&stream.transport).ok_or_else(|| {
                PluginError::InvalidConfig(format!(
                    "ATOF sinks[{index}].transport must be 'http_post', 'websocket', or 'ndjson'"
                ))
            })?;
            let field_name_policy = AtofEndpointFieldNamePolicy::parse(&stream.field_name_policy)
                .ok_or_else(|| {
                PluginError::InvalidConfig(format!(
                    "ATOF sinks[{index}].field_name_policy must be 'preserve' or 'replace_dots'"
                ))
            })?;
            let mut config = AtofStreamSinkConfig::new(stream.url, transport)
                .with_timeout_millis(stream.timeout_millis)
                .with_field_name_policy(field_name_policy);
            for (key, value) in stream.headers {
                config = config.with_header(key, value);
            }
            for (key, variable) in stream.header_env {
                config = config.with_header_env(key, variable);
            }
            for (key, path) in stream.header_file {
                config = config.with_header_file(key, path);
            }
            Ok(CoreAtofSinkConfig::Stream(config))
        }
    }
}

#[doc(hidden)]
pub type AtifStorageList = Arc<Vec<Arc<AtifRemoteStorage>>>;

#[doc(hidden)]
pub fn register_atif_dispatcher(
    section: AtifSectionConfig,
    plaintext: &PlaintextPolicy,
    ctx: &mut dyn PluginRegistrationContext,
    host: &Arc<dyn crate::host::ObservabilityHost>,
) -> PluginResult<()> {
    validate_atif_filename_template(&section.filename_template)
        .map_err(PluginError::InvalidConfig)?;

    let mut storage_vec = Vec::with_capacity(section.storage.len());
    for (index, entry) in section.storage.iter().enumerate() {
        storage_vec.push(build_atif_storage(index, entry, plaintext)?);
    }
    let storage: AtifStorageList = Arc::new(storage_vec);

    let mut manager = AtifDispatcher::new(section, Arc::clone(host));
    manager.delivery = DeliveryDiagnostics::atif(ctx);
    let manager = Arc::new(Mutex::new(manager));
    let dispatcher = atif_dispatcher_subscriber(
        Arc::clone(&manager),
        ctx.qualify_name("atif-"),
        Arc::clone(&storage),
        Arc::clone(host),
    );
    ctx.register_subscriber("atif", dispatcher)?;
    let shutdown_storage = Arc::clone(&storage);
    ctx.add_registration(PluginRegistration::new_with_outcome(
        "observability",
        ctx.qualify_name("atif.shutdown"),
        Box::new(move || {
            atif_shutdown_cleanup(Arc::clone(&manager), Arc::clone(&shutdown_storage))
        }),
    ));
    Ok(())
}

#[doc(hidden)]
pub fn atif_shutdown_cleanup(
    manager: Arc<Mutex<AtifDispatcher>>,
    shutdown_storage: AtifStorageList,
) -> PluginRegistrationCleanupOutcome {
    // This marks every known agent written, so none of them can queue an upload after the drain.
    let flushed = flush_atif_shutdown_work(&manager);
    if let Ok(queue) = manager
        .lock()
        .map(|guard| Arc::clone(&guard.delivery_queue))
    {
        queue.drain();
    }
    let (work, deregistration_error) = match flushed {
        Ok(work) => work,
        Err(error) => return PluginRegistrationCleanupOutcome::NotRemoved(error),
    };
    if let Err(error) = write_atif_shutdown_exports(&manager, &shutdown_storage, work.exports) {
        return PluginRegistrationCleanupOutcome::RemovedWithError(error);
    }
    if let Some(error) = deregistration_error {
        return PluginRegistrationCleanupOutcome::NotRemoved(error);
    }
    match manager.lock() {
        Ok(guard) => match guard.last_error_result() {
            Ok(()) => PluginRegistrationCleanupOutcome::Removed,
            Err(error) => PluginRegistrationCleanupOutcome::RemovedWithError(
                observability_registration_error(error),
            ),
        },
        Err(error) => PluginRegistrationCleanupOutcome::RemovedWithError(PluginError::Internal(
            format!("ATIF dispatcher lock poisoned: {error}"),
        )),
    }
}

#[doc(hidden)]
pub fn flush_atif_shutdown_work(
    manager: &Arc<Mutex<AtifDispatcher>>,
) -> PluginResult<(AtifFlushWork, Option<PluginError>)> {
    let work = {
        let mut guard = manager.lock().map_err(|err| {
            PluginError::Internal(format!("ATIF dispatcher lock poisoned: {err}"))
        })?;
        guard.flush_open_agents()
    };
    let host = manager
        .lock()
        .map_err(|error| PluginError::Internal(error.to_string()))?
        .host
        .clone();
    let mut deregistration_error = None;
    for (scope_uuid, name) in &work.scope_subscribers {
        if let Err(error) = deregister_atif_shutdown_subscriber(scope_uuid, name, host.as_ref())
            && deregistration_error.is_none()
        {
            deregistration_error = Some(error);
        }
    }
    Ok((work, deregistration_error))
}

#[doc(hidden)]
pub fn write_atif_shutdown_exports(
    manager: &Arc<Mutex<AtifDispatcher>>,
    shutdown_storage: &AtifStorageList,
    exports: Vec<PendingAtifExport>,
) -> PluginResult<()> {
    let mut first_error = None;
    for export in exports {
        if let Err(error) = write_atif_shutdown_export(manager, shutdown_storage, &export)
            && first_error.is_none()
        {
            first_error = Some(error);
        }
    }
    first_error.map_or(Ok(()), Err)
}

#[doc(hidden)]
pub fn write_atif_shutdown_export(
    manager: &Arc<Mutex<AtifDispatcher>>,
    shutdown_storage: &AtifStorageList,
    export: &PendingAtifExport,
) -> PluginResult<()> {
    let write = prepare_atif_shutdown_file(export, Arc::clone(manager))
        .inspect_err(|_| {
            if let Ok(guard) = manager.lock() {
                guard.record_preparation_failure();
            }
        })
        .map_err(observability_registration_error)?;
    let targets = manager
        .lock()
        .map_err(|err| PluginError::Internal(format!("ATIF dispatcher lock poisoned: {err}")))?
        .sink_targets();
    let results = write_atif(&write, shutdown_storage.as_slice(), &targets);
    let mut guard = manager
        .lock()
        .map_err(|err| PluginError::Internal(format!("ATIF dispatcher lock poisoned: {err}")))?;
    let _ = guard.complete_scope_write(write.agent_uuid, results);
    Ok(())
}

#[doc(hidden)]
pub fn deregister_atif_shutdown_subscriber(
    scope_uuid: &Uuid,
    name: &str,
    host: &dyn crate::host::ObservabilityHost,
) -> PluginResult<()> {
    match host.scope_deregister_subscriber(scope_uuid, name) {
        Ok(_) | Err(FlowError::NotFound(_)) => Ok(()),
        Err(error) => Err(observability_registration_error(error)),
    }
}

#[doc(hidden)]
pub fn build_atif_storage(
    index: usize,
    config: &AtifStorageConfig,
    plaintext: &PlaintextPolicy,
) -> PluginResult<Arc<AtifRemoteStorage>> {
    let storage = AtifRemoteStorage::from_config(index, config, plaintext)
        .map(Arc::new)
        .map_err(observability_registration_error)?;
    log::info!(
        target: "nemo_relay.plugin",
        event = "plugin_resource_access_pending",
        plugin_kind = OBSERVABILITY_PLUGIN_KIND,
        resource_kind = storage.resource_kind,
        resource_index = index,
        permission = "write";
        "Plugin resource access will be validated on first use"
    );
    Ok(storage)
}

#[doc(hidden)]
#[derive(Clone)]
pub enum OpenTelemetryResource<T> {
    Active(T),
    Skipped(SkippedResource),
}

#[doc(hidden)]
#[derive(Clone)]
pub struct SkippedResource {
    pub destination: String,
    pub reason: String,
}

impl SkippedResource {
    pub fn for_endpoint(endpoint: &str, error: impl std::fmt::Display) -> Self {
        Self::scrubbed(endpoint, &[endpoint, endpoint.trim()], error)
    }

    pub fn for_signal_endpoint(
        endpoint: &str,
        signal: &str,
        error: impl std::fmt::Display,
    ) -> Self {
        let derived = crate::otel_signal::resolve_http_signal_endpoint(endpoint.trim(), signal);
        Self::scrubbed(endpoint, &[endpoint, endpoint.trim(), &derived], error)
    }

    pub fn scrubbed(endpoint: &str, forms: &[&str], error: impl std::fmt::Display) -> Self {
        let destination = crate::otel::trace_endpoint_log_identity(endpoint);
        let mut forms = forms.to_vec();
        forms.sort_by_key(|form| std::cmp::Reverse(form.len()));
        let mut reason = error.to_string();
        for form in forms {
            if !form.is_empty() {
                reason = reason.replace(form, &destination);
            }
        }
        Self {
            destination,
            reason,
        }
    }
}

impl<T> OpenTelemetryResource<T> {
    pub fn as_active(&self) -> Option<&T> {
        match self {
            Self::Active(value) => Some(value),
            Self::Skipped(_) => None,
        }
    }
}

#[doc(hidden)]
#[derive(Clone)]
pub struct IndexedOpenTelemetryResource<T> {
    pub index: usize,
    pub value: OpenTelemetryResource<T>,
}

#[doc(hidden)]
pub struct ResolvedSignalEndpoints {
    pub endpoints: Vec<IndexedOpenTelemetryResource<OpenTelemetrySignalEndpointConfig>>,
}

#[doc(hidden)]
pub fn register_opentelemetry(
    section: OpenTelemetrySectionConfig,
    plaintext: &PlaintextPolicy,
    ctx: &mut dyn PluginRegistrationContext,
    automatic_active: bool,
    host: &Arc<dyn crate::host::ObservabilityHost>,
) -> PluginResult<()> {
    register_opentelemetry_with_delivery(
        section,
        plaintext,
        ctx,
        automatic_active,
        host,
        &OtelDeliveryRecorders::default(),
    )
}

fn register_opentelemetry_with_delivery(
    section: OpenTelemetrySectionConfig,
    plaintext: &PlaintextPolicy,
    ctx: &mut dyn PluginRegistrationContext,
    automatic_active: bool,
    host: &Arc<dyn crate::host::ObservabilityHost>,
    delivery: &OtelDeliveryRecorders,
) -> PluginResult<()> {
    let OpenTelemetrySectionConfig {
        endpoints,
        file_sinks,
        logs,
        metrics,
        ..
    } = section;
    let logs = logs.filter(|section| section.enabled);
    let metrics = metrics.filter(|section| section.enabled);
    if endpoints.is_empty() && file_sinks.is_empty() && logs.is_none() && metrics.is_none() {
        return Err(PluginError::InvalidConfig(
            "enabled OpenTelemetry section requires at least one endpoint, one file sink, or an enabled log/metric signal"
                .to_string(),
        ));
    }
    validate_distinct_opentelemetry_destinations(&endpoints)?;
    validate_distinct_opentelemetry_file_sinks(&file_sinks)?;
    let log_resolution = logs
        .as_ref()
        .map(|section| resolve_signal_endpoints("logs", section.endpoints.as_ref(), &endpoints))
        .transpose()?;
    let metric_resolution = metrics
        .as_ref()
        .map(|section| resolve_signal_endpoints("metrics", section.endpoints.as_ref(), &endpoints))
        .transpose()?;
    if let Some(resolution) = &log_resolution {
        warn_skipped_signal_endpoints("logs", &resolution.endpoints);
    }
    if let Some(resolution) = &metric_resolution {
        warn_skipped_signal_endpoints("metrics", &resolution.endpoints);
    }
    let mut trace_subscribers = build_opentelemetry_subscribers(endpoints, plaintext)?;
    // Signals are built before the file sinks: an overwrite-mode sink truncates
    // its file as it opens, and a signal that fails registration would leave
    // that file empty behind it.
    let signal_subscribers = build_opentelemetry_signal_subscribers(
        logs,
        log_resolution,
        metrics,
        metric_resolution,
        &trace_subscribers,
        plaintext,
    )?;
    let mut skipped_endpoints = skipped_opentelemetry_endpoints("traces", &trace_subscribers);
    skipped_endpoints.extend(skipped_opentelemetry_endpoints(
        "logs",
        &signal_subscribers.logs,
    ));
    skipped_endpoints.extend(skipped_opentelemetry_endpoints(
        "metrics",
        &signal_subscribers.metrics,
    ));
    // File sinks join the trace fan-out: they receive the same projected spans
    // an endpoint would, so logs and metrics derive from endpoints only.
    let file_sink_subscribers =
        build_opentelemetry_file_sink_subscribers(file_sinks, trace_subscribers.len(), ctx)?;
    trace_subscribers.extend(file_sink_subscribers);
    let trace_subscribers = trace_subscribers;
    let log_subscribers = signal_subscribers.logs;
    let metric_subscribers = signal_subscribers.metrics;
    if !automatic_active
        && !has_active_opentelemetry_resource(&trace_subscribers)
        && !has_active_opentelemetry_resource(&log_subscribers)
        && !has_active_opentelemetry_resource(&metric_subscribers)
    {
        return Err(no_active_opentelemetry_destination_error(
            ctx,
            skipped_endpoints,
        ));
    }
    register_opentelemetry_resources_with_delivery(
        "opentelemetry",
        trace_subscribers,
        log_subscribers,
        metric_subscribers,
        ctx,
        host,
        delivery,
    )
}

// Automatic and explicit destinations share these handles for one activation.
#[derive(Default)]
struct OtelDeliveryRecorders {
    traces: std::sync::OnceLock<DeliveryDiagnostics>,
    logs: std::sync::OnceLock<DeliveryDiagnostics>,
    metrics: std::sync::OnceLock<DeliveryDiagnostics>,
}

#[doc(hidden)]
pub fn register_opentelemetry_resources(
    subscriber_name: &'static str,
    trace_subscribers: Vec<IndexedOpenTelemetryResource<Arc<OpenTelemetrySubscriber>>>,
    log_subscribers: Vec<IndexedOpenTelemetryResource<Arc<OpenTelemetryLogSubscriber>>>,
    metric_subscribers: Vec<IndexedOpenTelemetryResource<Arc<OpenTelemetryMetricSubscriber>>>,
    ctx: &mut dyn PluginRegistrationContext,
    host: &Arc<dyn crate::host::ObservabilityHost>,
) -> PluginResult<()> {
    register_opentelemetry_resources_with_delivery(
        subscriber_name,
        trace_subscribers,
        log_subscribers,
        metric_subscribers,
        ctx,
        host,
        &OtelDeliveryRecorders::default(),
    )
}

fn register_opentelemetry_resources_with_delivery(
    subscriber_name: &'static str,
    trace_subscribers: Vec<IndexedOpenTelemetryResource<Arc<OpenTelemetrySubscriber>>>,
    log_subscribers: Vec<IndexedOpenTelemetryResource<Arc<OpenTelemetryLogSubscriber>>>,
    metric_subscribers: Vec<IndexedOpenTelemetryResource<Arc<OpenTelemetryMetricSubscriber>>>,
    ctx: &mut dyn PluginRegistrationContext,
    host: &Arc<dyn crate::host::ObservabilityHost>,
    delivery: &OtelDeliveryRecorders,
) -> PluginResult<()> {
    let host = Arc::clone(host);
    for subscriber in &trace_subscribers {
        if let Some(value) = subscriber.value.as_active() {
            value.bind_delivery(
                delivery
                    .traces
                    .get_or_init(|| {
                        DeliveryDiagnostics::otel(ctx, "observability.otel.traces.delivery")
                    })
                    .clone(),
            );
            value.as_ref().clone().with_host(Arc::clone(&host));
        }
    }
    for subscriber in &log_subscribers {
        if let Some(value) = subscriber.value.as_active() {
            value.bind_delivery(
                delivery
                    .logs
                    .get_or_init(|| {
                        DeliveryDiagnostics::otel(ctx, "observability.otel.logs.delivery")
                    })
                    .clone(),
            );
            value.as_ref().clone().with_host(Arc::clone(&host));
        }
    }
    for subscriber in &metric_subscribers {
        if let Some(value) = subscriber.value.as_active() {
            value.bind_delivery(
                delivery
                    .metrics
                    .get_or_init(|| {
                        DeliveryDiagnostics::otel(ctx, "observability.otel.metrics.delivery")
                    })
                    .clone(),
            );
            value.as_ref().clone().with_host(Arc::clone(&host));
        }
    }
    log_opentelemetry_resource_access("traces", &trace_subscribers);
    log_opentelemetry_resource_access("logs", &log_subscribers);
    log_opentelemetry_resource_access("metrics", &metric_subscribers);
    let trace_callbacks = trace_subscribers
        .iter()
        .map(|subscriber| IndexedOpenTelemetryResource {
            index: subscriber.index,
            value: match &subscriber.value {
                OpenTelemetryResource::Active(value) => {
                    OpenTelemetryResource::Active(value.subscriber())
                }
                OpenTelemetryResource::Skipped(skipped) => {
                    OpenTelemetryResource::Skipped(skipped.clone())
                }
            },
        })
        .collect::<Vec<_>>();
    let log_callbacks = log_subscribers
        .iter()
        .map(|subscriber| IndexedOpenTelemetryResource {
            index: subscriber.index,
            value: match &subscriber.value {
                OpenTelemetryResource::Active(value) => {
                    OpenTelemetryResource::Active(value.subscriber())
                }
                OpenTelemetryResource::Skipped(skipped) => {
                    OpenTelemetryResource::Skipped(skipped.clone())
                }
            },
        })
        .collect::<Vec<_>>();
    let metric_callbacks = metric_subscribers
        .iter()
        .map(|subscriber| IndexedOpenTelemetryResource {
            index: subscriber.index,
            value: match &subscriber.value {
                OpenTelemetryResource::Active(value) => {
                    let value = Arc::clone(value);
                    OpenTelemetryResource::Active(Arc::new(
                        move |event: &Event, measurements: &[ValidatedMetricMeasurement]| {
                            value.process_validated(
                                &crate::normalization::EventView::new(
                                    event,
                                    value.host_ref().as_ref(),
                                ),
                                measurements,
                            )
                        },
                    ) as MetricEventCallback)
                }
                OpenTelemetryResource::Skipped(skipped) => {
                    OpenTelemetryResource::Skipped(skipped.clone())
                }
            },
        })
        .collect::<Vec<_>>();
    let metric_observers = metric_subscribers
        .iter()
        .map(|subscriber| IndexedOpenTelemetryResource {
            index: subscriber.index,
            value: match &subscriber.value {
                OpenTelemetryResource::Active(value) => {
                    OpenTelemetryResource::Active(value.subscriber())
                }
                OpenTelemetryResource::Skipped(skipped) => {
                    OpenTelemetryResource::Skipped(skipped.clone())
                }
            },
        })
        .collect::<Vec<_>>();
    let metric_diagnostic_field = (!metric_callbacks.is_empty()).then_some("opentelemetry.metrics");
    // Retain the subscribers as long as the registered fan-out callback exists.
    // Their providers and exporter runtimes must outlive event delivery.
    let delivery_trace_subscribers = trace_subscribers.clone();
    let delivery_log_subscribers = log_subscribers.clone();
    let delivery_metric_subscribers = metric_subscribers.clone();
    let rejected_metric_marks = AtomicU64::new(0);
    let runtime_host = Arc::clone(&host);
    ctx.add_registration(PluginRegistration::new_with_outcome(
        "observability",
        ctx.qualify_name(&format!("{subscriber_name}.shutdown")),
        Box::new(move || {
            match shutdown_all_opentelemetry_subscribers(
                &trace_subscribers,
                &log_subscribers,
                &metric_subscribers,
                runtime_host.as_ref(),
            ) {
                None => PluginRegistrationCleanupOutcome::Removed,
                Some(OpenTelemetryShutdownFailure::Delivery(error)) => {
                    PluginRegistrationCleanupOutcome::RemovedWithError(error)
                }
                Some(OpenTelemetryShutdownFailure::Other(error)) => {
                    PluginRegistrationCleanupOutcome::NotRemoved(error)
                }
            }
        }),
    ));
    ctx.register_subscriber(
        subscriber_name,
        Arc::new(move |event| {
            let _keep_exporters_alive = (
                &delivery_trace_subscribers,
                &delivery_log_subscribers,
                &delivery_metric_subscribers,
            );
            deliver_opentelemetry_event(
                &trace_callbacks,
                &log_callbacks,
                &metric_observers,
                &metric_callbacks,
                &rejected_metric_marks,
                metric_diagnostic_field,
                event,
                host.as_ref(),
            );
        }),
    )?;
    Ok(())
}

#[doc(hidden)]
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutomaticOtlpSignals {
    pub traces: bool,
    pub logs: bool,
    pub metrics: bool,
}

#[doc(hidden)]
pub fn otel_sdk_disabled() -> bool {
    std::env::var("OTEL_SDK_DISABLED").is_ok_and(|value| value.eq_ignore_ascii_case("true"))
}

#[doc(hidden)]
pub fn environment_has_nonblank_value(variable: &str) -> bool {
    std::env::var(variable).is_ok_and(|value| !value.trim().is_empty())
}

#[doc(hidden)]
pub fn automatic_otlp_signals() -> Option<AutomaticOtlpSignals> {
    if otel_sdk_disabled() {
        return None;
    }
    let generic_endpoint = environment_has_nonblank_value("OTEL_EXPORTER_OTLP_ENDPOINT");
    let signals = AutomaticOtlpSignals {
        traces: generic_endpoint
            || environment_has_nonblank_value("OTEL_EXPORTER_OTLP_TRACES_ENDPOINT"),
        logs: generic_endpoint
            || environment_has_nonblank_value("OTEL_EXPORTER_OTLP_LOGS_ENDPOINT"),
        metrics: generic_endpoint
            || environment_has_nonblank_value("OTEL_EXPORTER_OTLP_METRICS_ENDPOINT"),
    };
    (signals.traces || signals.logs || signals.metrics).then_some(signals)
}

#[doc(hidden)]
pub fn environment_signal_enabled(variable: &'static str) -> bool {
    match std::env::var(variable) {
        Ok(value) if value.eq_ignore_ascii_case("none") => false,
        Ok(value) if value.eq_ignore_ascii_case("otlp") || value.trim().is_empty() => true,
        Ok(value) => {
            log::warn!(
                target: "nemo_relay.observability",
                event = "unsupported_otel_exporter";
                "OpenTelemetry environment variable {variable} requests unsupported exporter {value:?}; skipping that signal"
            );
            false
        }
        Err(_) => true,
    }
}

#[doc(hidden)]
pub fn register_automatic_opentelemetry(
    signals: AutomaticOtlpSignals,
    configured_hosts: &[String],
    configured_plaintext: &PlaintextPolicy,
    ctx: &mut dyn PluginRegistrationContext,
    host: &Arc<dyn crate::host::ObservabilityHost>,
) -> PluginResult<bool> {
    register_automatic_opentelemetry_with_delivery(
        signals,
        configured_hosts,
        configured_plaintext,
        ctx,
        host,
        &OtelDeliveryRecorders::default(),
    )
}

fn register_automatic_opentelemetry_with_delivery(
    signals: AutomaticOtlpSignals,
    configured_hosts: &[String],
    configured_plaintext: &PlaintextPolicy,
    ctx: &mut dyn PluginRegistrationContext,
    host: &Arc<dyn crate::host::ObservabilityHost>,
    delivery: &OtelDeliveryRecorders,
) -> PluginResult<bool> {
    let plaintext = automatic_plaintext_policy(configured_hosts, configured_plaintext, ctx);
    let trace_subscribers = automatic_subscriber(
        signals.traces && environment_signal_enabled("OTEL_TRACES_EXPORTER"),
        "traces",
        "OTEL_EXPORTER_OTLP_TRACES_ENDPOINT",
        ctx,
        || OpenTelemetrySubscriber::new_from_automatic_configuration_for_plugin(plaintext.clone()),
    );
    let log_subscribers = automatic_subscriber(
        signals.logs && environment_signal_enabled("OTEL_LOGS_EXPORTER"),
        "logs",
        "OTEL_EXPORTER_OTLP_LOGS_ENDPOINT",
        ctx,
        || {
            OpenTelemetryLogSubscriber::new_from_automatic_configuration_for_plugin(
                plaintext.clone(),
            )
        },
    );
    let metric_subscribers = automatic_subscriber(
        signals.metrics && environment_signal_enabled("OTEL_METRICS_EXPORTER"),
        "metrics",
        "OTEL_EXPORTER_OTLP_METRICS_ENDPOINT",
        ctx,
        || {
            OpenTelemetryMetricSubscriber::new_from_automatic_configuration_for_plugin(
                plaintext.clone(),
            )
        },
    );
    if trace_subscribers.is_empty() && log_subscribers.is_empty() && metric_subscribers.is_empty() {
        return Ok(false);
    }
    register_opentelemetry_resources_with_delivery(
        "opentelemetry.automatic",
        trace_subscribers,
        log_subscribers,
        metric_subscribers,
        ctx,
        host,
        delivery,
    )?;
    Ok(true)
}

#[doc(hidden)]
pub fn automatic_plaintext_policy(
    configured_hosts: &[String],
    configured_plaintext: &PlaintextPolicy,
    ctx: &mut dyn PluginRegistrationContext,
) -> PlaintextPolicy {
    let additional_hosts = match std::env::var(AUTOMATIC_INSECURE_HTTP_HOSTS_VARIABLE) {
        Ok(value) if !value.trim().is_empty() => value,
        Ok(_) | Err(std::env::VarError::NotPresent) => return configured_plaintext.clone(),
        Err(std::env::VarError::NotUnicode(_)) => {
            record_invalid_automatic_insecure_hosts(ctx);
            return configured_plaintext.clone();
        }
    };
    let mut hosts = configured_hosts.to_vec();
    hosts.extend(
        additional_hosts
            .split(',')
            .map(|host| host.trim().to_string()),
    );
    match PlaintextPolicy::from_hosts(&hosts) {
        Ok(policy) => policy,
        Err(_) => {
            record_invalid_automatic_insecure_hosts(ctx);
            configured_plaintext.clone()
        }
    }
}

#[doc(hidden)]
pub fn record_invalid_automatic_insecure_hosts(ctx: &mut dyn PluginRegistrationContext) {
    ctx.record_activation_diagnostic(ConfigDiagnostic {
        level: DiagnosticLevel::Warning,
        code: "observability.invalid_automatic_insecure_http_hosts".to_string(),
        component: Some(OBSERVABILITY_PLUGIN_KIND.to_string()),
        field: Some(AUTOMATIC_INSECURE_HTTP_HOSTS_VARIABLE.to_string()),
        message: format!(
            "{AUTOMATIC_INSECURE_HTTP_HOSTS_VARIABLE} must contain comma-separated bare hostnames or IP addresses; the override was ignored"
        ),
    });
}

/// Classify from typed evidence only; backend strings can contain credentials and
/// flatten several causes, so they must neither be parsed nor copied into reports.
pub fn automatic_exporter_failure(
    error: &crate::otel::ExporterInitializationError,
) -> (nemo_relay_types::diagnostics::Classification, &'static str) {
    use crate::otel::{ExporterInitializationError, OpenTelemetryError};
    use nemo_relay_types::diagnostics::{
        Classification, CommonPluginFailureCode, FailureClass, FailureCode, PluginFailureCode,
    };

    let (class, reason) = match error {
        ExporterInitializationError::Public(OpenTelemetryError::InvalidGrpcHeader { .. })
        | ExporterInitializationError::Public(OpenTelemetryError::InvalidHeader { .. }) => (
            FailureClass::InvalidInput,
            "invalid exporter headers; check the selected OTLP header settings",
        ),
        ExporterInitializationError::Public(
            OpenTelemetryError::GlobalHeaderEnvironmentUnsupported { .. },
        ) => (
            FailureClass::InvalidInput,
            "unsupported process-global header configuration",
        ),
        ExporterInitializationError::Public(OpenTelemetryError::InvalidAttributeMappings(_)) => (
            FailureClass::InvalidInput,
            "invalid attribute mapping configuration",
        ),
        ExporterInitializationError::Public(
            OpenTelemetryError::InvalidMetadataPromotionPrefixes(_),
        ) => (
            FailureClass::InvalidInput,
            "invalid metadata promotion prefix configuration",
        ),
        ExporterInitializationError::InvalidEndpoint(_) => (
            FailureClass::InvalidInput,
            "invalid OTLP endpoint; check the URI scheme, host, and surrounding whitespace",
        ),
        ExporterInitializationError::PlaintextRejected(_) => (
            FailureClass::PolicyRejected,
            "plaintext destination rejected by transport policy; use HTTPS or explicitly permit the intended host in insecure_http_hosts or NEMO_RELAY_OTEL_INSECURE_HTTP_HOSTS",
        ),
        ExporterInitializationError::InvalidTlsConfiguration(_) => (
            FailureClass::InvalidInput,
            "invalid TLS configuration or certificate/key material",
        ),
        ExporterInitializationError::TlsFileRead { .. } => (
            FailureClass::Io,
            "cannot read a configured TLS certificate or key file",
        ),
        ExporterInitializationError::Public(OpenTelemetryError::ExporterBuild(_))
        | ExporterInitializationError::Public(OpenTelemetryError::TraceProvider(_))
        | ExporterInitializationError::Public(OpenTelemetryError::LogProvider(_))
        | ExporterInitializationError::Public(OpenTelemetryError::MetricProvider(_))
        | ExporterInitializationError::Public(OpenTelemetryError::Core(_)) => (
            FailureClass::Unknown,
            "exporter initialization failed; the underlying cause is unavailable in structured form; check endpoint, TLS, and exporter settings",
        ),
    };
    (
        Classification::failure(
            FailureCode::Plugin(PluginFailureCode::Common(
                CommonPluginFailureCode::ExporterInitializationFailed,
            )),
            class,
        )
        .expect("exporter initialization failure supports the producer's cause class"),
        reason,
    )
}

/// Build one automatic subscriber without preventing healthy signals from activating.
pub fn automatic_subscriber<T>(
    enabled: bool,
    signal: &'static str,
    signal_endpoint_variable: &'static str,
    ctx: &mut dyn PluginRegistrationContext,
    build: impl FnOnce() -> crate::otel::ExporterInitializationResult<T>,
) -> Vec<IndexedOpenTelemetryResource<Arc<T>>> {
    if !enabled {
        return Vec::new();
    }
    match build() {
        Ok(subscriber) => vec![IndexedOpenTelemetryResource {
            index: 0,
            value: OpenTelemetryResource::Active(Arc::new(subscriber)),
        }],
        Err(error) => {
            log::warn!(
                target: "nemo_relay.plugin",
                event = "automatic_opentelemetry_signal_skipped",
                plugin_kind = OBSERVABILITY_PLUGIN_KIND,
                signal;
                "Automatic OpenTelemetry {signal} exporter was skipped during activation; delivery continues to valid signals: {error}"
            );
            let endpoint_source = if environment_has_nonblank_value(signal_endpoint_variable) {
                signal_endpoint_variable
            } else {
                "OTEL_EXPORTER_OTLP_ENDPOINT"
            };
            let redacted_destination = std::env::var(endpoint_source)
                .ok()
                .and_then(|endpoint| redacted_origin(&endpoint))
                .map(|origin| format!(" ({origin})"))
                .unwrap_or_default();
            let (classification, reason) = automatic_exporter_failure(&error);
            // Only the three signal constants supplied by this private dispatch
            // become component keys. Endpoint strings remain optional detail.
            let component_key = match signal {
                "traces" => "opentelemetry.automatic.traces",
                "logs" => "opentelemetry.automatic.logs",
                "metrics" => "opentelemetry.automatic.metrics",
                _ => unreachable!("automatic exporter dispatch uses a supported signal"),
            };
            ctx.record_nonfatal_activation_failure(component_key, classification, ConfigDiagnostic {
                level: DiagnosticLevel::Warning,
                code: "observability.automatic_otel_signal_skipped".to_string(),
                component: Some(OBSERVABILITY_PLUGIN_KIND.to_string()),
                field: Some(endpoint_source.to_string()),
                message: format!(
                    "Automatic OpenTelemetry {signal} exporter from {endpoint_source}{redacted_destination} was skipped: {reason}."
                ),
            });
            Vec::new()
        }
    }
}

#[doc(hidden)]
pub struct OpenTelemetrySignalSubscribers {
    pub logs: Vec<IndexedOpenTelemetryResource<Arc<OpenTelemetryLogSubscriber>>>,
    pub metrics: Vec<IndexedOpenTelemetryResource<Arc<OpenTelemetryMetricSubscriber>>>,
}

#[doc(hidden)]
pub fn build_opentelemetry_signal_subscribers(
    logs: Option<OpenTelemetryLogSectionConfig>,
    log_resolution: Option<ResolvedSignalEndpoints>,
    metrics: Option<OpenTelemetryMetricSectionConfig>,
    metric_resolution: Option<ResolvedSignalEndpoints>,
    trace_subscribers: &[IndexedOpenTelemetryResource<Arc<OpenTelemetrySubscriber>>],
    plaintext: &PlaintextPolicy,
) -> PluginResult<OpenTelemetrySignalSubscribers> {
    let logs = match (logs, log_resolution) {
        (Some(section), Some(resolution)) => {
            build_opentelemetry_log_subscribers(section, resolution.endpoints, plaintext)
                .inspect_err(|_| {
                    let _ = shutdown_indexed_opentelemetry_providers(trace_subscribers);
                })?
        }
        _ => Vec::new(),
    };
    let metrics = match (metrics, metric_resolution) {
        (Some(section), Some(resolution)) => {
            build_opentelemetry_metric_subscribers(section, resolution.endpoints, plaintext)
                .inspect_err(|_| {
                    let _ = shutdown_indexed_opentelemetry_providers(trace_subscribers);
                    for subscriber in &logs {
                        if let Some(value) = subscriber.value.as_active() {
                            let _ = value.shutdown_provider();
                        }
                    }
                })?
        }
        _ => Vec::new(),
    };
    Ok(OpenTelemetrySignalSubscribers { logs, metrics })
}

#[doc(hidden)]
pub fn has_active_opentelemetry_resource<T>(resources: &[IndexedOpenTelemetryResource<T>]) -> bool {
    resources
        .iter()
        .any(|resource| resource.value.as_active().is_some())
}

#[doc(hidden)]
pub fn log_opentelemetry_resource_access<T>(
    signal: &str,
    subscribers: &[IndexedOpenTelemetryResource<T>],
) {
    for subscriber in subscribers {
        if subscriber.value.as_active().is_none() {
            continue;
        }
        log::info!(
            target: "nemo_relay.plugin",
            event = "plugin_resource_access_pending",
            plugin_kind = OBSERVABILITY_PLUGIN_KIND,
            resource_kind = "otlp_endpoint",
            exporter = "opentelemetry",
            signal,
            resource_index = subscriber.index,
            permission = "write";
            "Plugin resource access will be validated during export"
        );
    }
}

#[doc(hidden)]
pub fn shutdown_all_opentelemetry_subscribers(
    traces: &[IndexedOpenTelemetryResource<Arc<OpenTelemetrySubscriber>>],
    logs: &[IndexedOpenTelemetryResource<Arc<OpenTelemetryLogSubscriber>>],
    metrics: &[IndexedOpenTelemetryResource<Arc<OpenTelemetryMetricSubscriber>>],
    host: &dyn crate::host::ObservabilityHost,
) -> Option<OpenTelemetryShutdownFailure> {
    let mut errors = Vec::new();
    if let Err(error) = host.flush_subscribers() {
        errors.push(OpenTelemetryShutdownIssue::other(
            crate::otel::OpenTelemetryError::Core(error),
        ));
    }
    errors.extend(shutdown_indexed_opentelemetry_providers(traces));
    for subscriber in logs {
        let Some(value) = subscriber.value.as_active() else {
            continue;
        };
        if let Some(issue) =
            signal_shutdown_issue(value.shutdown_provider(), value.delivery_failure_summary())
        {
            errors.push(issue);
        }
    }
    for subscriber in metrics {
        let Some(value) = subscriber.value.as_active() else {
            continue;
        };
        if let Some(issue) =
            signal_shutdown_issue(value.shutdown_provider(), value.delivery_failure_summary())
        {
            errors.push(issue);
        }
    }
    shutdown_failure_from_errors(errors)
}

// Keep the signal fan-out explicit while injecting diagnostic delivery.
#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn deliver_opentelemetry_event(
    trace_callbacks: &[IndexedOpenTelemetryResource<EventSubscriberFn>],
    log_callbacks: &[IndexedOpenTelemetryResource<EventSubscriberFn>],
    metric_observers: &[IndexedOpenTelemetryResource<EventSubscriberFn>],
    metric_callbacks: &[IndexedOpenTelemetryResource<MetricEventCallback>],
    rejected_metric_marks: &AtomicU64,
    metric_diagnostic_field: Option<&str>,
    event: &Event,
    host: &dyn crate::host::ObservabilityHost,
) {
    match classify_metric_mark(event) {
        MetricMarkClassification::NotMetric => {
            deliver_opentelemetry_callbacks(trace_callbacks, event);
            deliver_opentelemetry_callbacks(log_callbacks, event);
            deliver_opentelemetry_callbacks(metric_observers, event);
        }
        MetricMarkClassification::Valid(measurements) => {
            deliver_opentelemetry_metric_callbacks(metric_callbacks, event, &measurements);
        }
        MetricMarkClassification::Invalid(error) => {
            reject_opentelemetry_metric_mark(
                event,
                rejected_metric_marks,
                metric_diagnostic_field,
                &error,
                host,
            );
        }
    }
}

#[doc(hidden)]
pub type MetricEventCallback = Arc<
    dyn for<'event, 'measurements> Fn(&'event Event, &'measurements [ValidatedMetricMeasurement])
        + Send
        + Sync,
>;

#[doc(hidden)]
pub fn deliver_opentelemetry_callbacks(
    callbacks: &[IndexedOpenTelemetryResource<EventSubscriberFn>],
    event: &Event,
) {
    for callback in callbacks {
        let Some(value) = callback.value.as_active() else {
            continue;
        };
        if catch_unwind(AssertUnwindSafe(|| value(event))).is_err() {
            log::error!(
                target: "nemo_relay.plugin",
                event = "opentelemetry_endpoint_callback_panicked",
                plugin_kind = OBSERVABILITY_PLUGIN_KIND,
                resource_kind = "otlp_endpoint",
                resource_index = callback.index;
                "OpenTelemetry endpoint callback panicked; delivery continued to remaining endpoints"
            );
        }
    }
}

#[doc(hidden)]
pub fn deliver_opentelemetry_metric_callbacks(
    callbacks: &[IndexedOpenTelemetryResource<MetricEventCallback>],
    event: &Event,
    measurements: &[ValidatedMetricMeasurement],
) {
    for callback in callbacks {
        let Some(value) = callback.value.as_active() else {
            continue;
        };
        if catch_unwind(AssertUnwindSafe(|| value(event, measurements))).is_err() {
            log::error!(
                target: "nemo_relay.plugin",
                event = "opentelemetry_endpoint_callback_panicked",
                plugin_kind = OBSERVABILITY_PLUGIN_KIND,
                resource_kind = "otlp_endpoint",
                resource_index = callback.index;
                "OpenTelemetry endpoint callback panicked; delivery continued to remaining endpoints"
            );
        }
    }
}

#[doc(hidden)]
pub fn reject_opentelemetry_metric_mark(
    event: &Event,
    rejected_metric_marks: &AtomicU64,
    metric_diagnostic_field: Option<&str>,
    error: &str,
    host: &dyn crate::host::ObservabilityHost,
) {
    let rejection_count = rejected_metric_marks.fetch_add(1, Ordering::Relaxed) + 1;
    if rejection_count == 1 {
        log::warn!(
            target: "nemo_relay.observability",
            event = "otel_metric_mark_rejected",
            mark_name = event.name();
            "OpenTelemetry metric mark was dropped atomically: {error}"
        );
    }
    host.record_runtime_diagnostic(
        "otel.metric_mark_invalid",
        metric_diagnostic_field.map(str::to_owned),
        format!(
            "OpenTelemetry metric mark {:?} was dropped atomically: {error}",
            event.name()
        ),
        1,
    );
}

#[doc(hidden)]
pub fn build_opentelemetry_subscribers(
    endpoints: Vec<OpenTelemetryEndpointConfig>,
    plaintext: &PlaintextPolicy,
) -> PluginResult<Vec<IndexedOpenTelemetryResource<Arc<OpenTelemetrySubscriber>>>> {
    let mut subscribers = Vec::with_capacity(endpoints.len());
    for (index, endpoint) in endpoints.into_iter().enumerate() {
        let raw_endpoint = endpoint.endpoint.clone();
        let subscriber = build_otel_config(index, endpoint, plaintext).and_then(|config| {
            OpenTelemetrySubscriber::new_for_plugin(config, index)
                .map_err(observability_registration_error)
        });
        match subscriber {
            Ok(value) => subscribers.push(IndexedOpenTelemetryResource {
                index,
                value: OpenTelemetryResource::Active(Arc::new(value)),
            }),
            Err(error) => {
                let skipped = SkippedResource::for_endpoint(&raw_endpoint, error);
                log::warn!(
                    target: "nemo_relay.plugin",
                    event = "opentelemetry_endpoint_skipped",
                    plugin_kind = OBSERVABILITY_PLUGIN_KIND,
                    resource_kind = "otlp_endpoint",
                    resource_index = index;
                    "OpenTelemetry endpoint was skipped during activation; delivery continues to valid endpoints: {}",
                    skipped.reason
                );
                subscribers.push(IndexedOpenTelemetryResource {
                    index,
                    value: OpenTelemetryResource::Skipped(skipped),
                });
            }
        }
    }
    Ok(subscribers)
}

#[doc(hidden)]
pub fn build_opentelemetry_file_sink_subscribers(
    file_sinks: Vec<OpenTelemetryFileSinkConfig>,
    index_offset: usize,
    ctx: &mut dyn PluginRegistrationContext,
) -> PluginResult<Vec<IndexedOpenTelemetryResource<Arc<OpenTelemetrySubscriber>>>> {
    let mut subscribers = Vec::with_capacity(file_sinks.len());
    for (index, file_sink) in file_sinks.into_iter().enumerate() {
        let subscriber = build_otel_file_config(index, file_sink).and_then(|config| {
            OpenTelemetrySubscriber::new_for_plugin_file_sink(config, index)
                .map_err(observability_registration_error)
        });
        // Offset so a file sink and an endpoint never share a fan-out index.
        // The diagnostic keeps the unoffset index, which is the `file_sinks`
        // slot the user wrote.
        let fanout_index = index_offset + index;
        match subscriber {
            Ok(value) => subscribers.push(IndexedOpenTelemetryResource {
                index: fanout_index,
                value: OpenTelemetryResource::Active(Arc::new(value)),
            }),
            Err(error) => {
                log::warn!(
                    target: "nemo_relay.plugin",
                    event = "opentelemetry_file_sink_skipped",
                    plugin_kind = OBSERVABILITY_PLUGIN_KIND,
                    resource_kind = "otlp_file_sink",
                    resource_index = index;
                    "OpenTelemetry file sink was skipped during activation: {error}"
                );
                ctx.record_activation_diagnostic(ConfigDiagnostic {
                    level: DiagnosticLevel::Warning,
                    code: "observability.invalid_otel_file_sink".to_string(),
                    component: Some(OBSERVABILITY_PLUGIN_KIND.to_string()),
                    field: Some(format!("file_sinks[{index}]")),
                    message: error.to_string(),
                });
                subscribers.push(IndexedOpenTelemetryResource {
                    index: fanout_index,
                    value: OpenTelemetryResource::Skipped(SkippedResource {
                        destination: format!("file_sinks[{index}]"),
                        reason: error.to_string(),
                    }),
                });
            }
        }
    }
    Ok(subscribers)
}

#[doc(hidden)]
pub fn skipped_opentelemetry_endpoints<T>(
    signal: &str,
    resources: &[IndexedOpenTelemetryResource<T>],
) -> Vec<String> {
    resources
        .iter()
        .filter_map(|resource| {
            let OpenTelemetryResource::Skipped(skipped) = &resource.value else {
                return None;
            };
            Some(format!(
                "{signal}[{}] ({}): {}",
                resource.index, skipped.destination, skipped.reason
            ))
        })
        .collect()
}

#[doc(hidden)]
pub fn no_active_opentelemetry_destination_error(
    ctx: &dyn PluginRegistrationContext,
    skipped_endpoints: Vec<String>,
) -> PluginError {
    let file_sink_failures = ctx
        .activation_diagnostics()
        .iter()
        .filter(|diagnostic| diagnostic.code == "observability.invalid_otel_file_sink")
        .map(|diagnostic| {
            format!(
                "{}: {}",
                diagnostic.field.as_deref().unwrap_or("file sink"),
                diagnostic.message
            )
        })
        .collect::<Vec<_>>();
    let message = if file_sink_failures.is_empty() {
        "enabled OpenTelemetry section requires at least one valid trace, log, or metric endpoint"
    } else {
        "enabled OpenTelemetry section has no active destination"
    };
    let failures = skipped_endpoints
        .into_iter()
        .chain(file_sink_failures)
        .collect::<Vec<_>>();
    if failures.is_empty() {
        PluginError::InvalidConfig(message.to_string())
    } else {
        PluginError::InvalidConfig(format!("{message}: {}", failures.join("; ")))
    }
}

#[doc(hidden)]
pub fn resolve_signal_endpoints(
    signal: &'static str,
    explicit: Option<&Vec<OpenTelemetrySignalEndpointConfig>>,
    traces: &[OpenTelemetryEndpointConfig],
) -> PluginResult<ResolvedSignalEndpoints> {
    let endpoints = match explicit {
        Some(endpoints) if endpoints.is_empty() => {
            return Err(PluginError::InvalidConfig(format!(
                "enabled OpenTelemetry {signal} section requires at least one explicit endpoint"
            )));
        }
        Some(endpoints) => {
            for (index, endpoint) in endpoints.iter().enumerate() {
                validate_explicit_signal_endpoint(signal, index, endpoint)?;
            }
            endpoints
                .iter()
                .cloned()
                .enumerate()
                .map(|(index, value)| IndexedOpenTelemetryResource {
                    index,
                    value: OpenTelemetryResource::Active(value),
                })
                .collect()
        }
        None if traces.is_empty() => {
            return Err(PluginError::InvalidConfig(format!(
                "enabled OpenTelemetry {signal} section has no explicit or derivable trace endpoints"
            )));
        }
        None => {
            let mut endpoints = Vec::with_capacity(traces.len());
            for (index, trace) in traces.iter().enumerate() {
                let value = match derive_signal_endpoint(signal, index, trace) {
                    Ok(value) => OpenTelemetryResource::Active(value),
                    Err(error) => OpenTelemetryResource::Skipped(
                        SkippedResource::for_signal_endpoint(&trace.endpoint, signal, error),
                    ),
                };
                endpoints.push(IndexedOpenTelemetryResource { index, value });
            }
            endpoints
        }
    };
    validate_distinct_signal_destinations(signal, &endpoints)?;
    Ok(ResolvedSignalEndpoints { endpoints })
}

#[doc(hidden)]
pub fn warn_skipped_signal_endpoints(
    signal: &str,
    endpoints: &[IndexedOpenTelemetryResource<OpenTelemetrySignalEndpointConfig>],
) {
    for endpoint in endpoints {
        let OpenTelemetryResource::Skipped(skipped) = &endpoint.value else {
            continue;
        };
        log::warn!(
            target: "nemo_relay.plugin",
            event = "opentelemetry_endpoint_skipped",
            plugin_kind = OBSERVABILITY_PLUGIN_KIND,
            resource_kind = "otlp_endpoint",
            signal,
            resource_index = endpoint.index;
            "OpenTelemetry {signal} endpoint was skipped during activation; delivery continues to valid endpoints: {}",
            skipped.reason
        );
    }
}

#[doc(hidden)]
pub fn validate_explicit_signal_endpoint(
    signal: &str,
    index: usize,
    endpoint: &OpenTelemetrySignalEndpointConfig,
) -> PluginResult<()> {
    if endpoint.endpoint.trim().is_empty() {
        return Err(PluginError::InvalidConfig(format!(
            "OpenTelemetry {signal}.endpoints[{index}].endpoint must be nonblank"
        )));
    }
    if endpoint.transport == "http_binary" {
        let path = reqwest::Url::parse(endpoint.endpoint.trim())
            .ok()
            .map(|url| url.path().trim_end_matches('/').to_string());
        if let Some(path) = path {
            for other_signal in ["traces", "logs", "metrics"] {
                if other_signal != signal && path.ends_with(&format!("/v1/{other_signal}")) {
                    return Err(PluginError::InvalidConfig(format!(
                        "OpenTelemetry {signal}.endpoints[{index}] ends in /v1/{other_signal}; configure a {signal} endpoint or a bare authority"
                    )));
                }
            }
        }
    }
    parse_signal_transport(signal, index, &endpoint.transport)?;
    Ok(())
}

#[doc(hidden)]
pub fn derive_signal_endpoint(
    signal: &str,
    index: usize,
    trace: &OpenTelemetryEndpointConfig,
) -> PluginResult<OpenTelemetrySignalEndpointConfig> {
    let transport = parse_signal_transport("traces", index, &trace.transport)?;
    let endpoint = match transport {
        OtlpTransport::Grpc => trace.endpoint.clone(),
        OtlpTransport::HttpBinary => derive_http_signal_endpoint(signal, index, &trace.endpoint)?,
    };
    Ok(OpenTelemetrySignalEndpointConfig {
        endpoint,
        transport: trace.transport.clone(),
        headers: trace.headers.clone(),
        header_env: trace.header_env.clone(),
        header_file: trace.header_file.clone(),
        tls: trace.tls.clone(),
        resource_attributes: trace.resource_attributes.clone(),
        promote_resource_metadata_prefixes: trace.promote_resource_metadata_prefixes.clone(),
        service_name: trace.service_name.clone(),
        service_namespace: trace.service_namespace.clone(),
        service_version: trace.service_version.clone(),
        instrumentation_scope: trace.instrumentation_scope.clone(),
        timeout_millis: trace.timeout_millis,
    })
}

#[doc(hidden)]
pub fn derive_http_signal_endpoint(
    signal: &str,
    index: usize,
    endpoint: &str,
) -> PluginResult<String> {
    let trimmed = endpoint.trim();
    let parsed = reqwest::Url::parse(trimmed).map_err(|error| {
        PluginError::InvalidConfig(format!(
            "OpenTelemetry endpoints[{index}] cannot derive {signal} endpoint from an invalid OTLP endpoint: {error}"
        ))
    })?;
    if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
        return Err(PluginError::InvalidConfig(format!(
            "OpenTelemetry endpoints[{index}] cannot derive {signal} endpoint from a non-HTTP endpoint"
        )));
    }
    let path = parsed.path();
    let is_bare_authority = path == "/";
    if is_bare_authority || path.ends_with("/v1/traces") {
        let derived = match signal {
            "logs" => resolve_http_log_endpoint(trimmed),
            "metrics" => resolve_http_metric_endpoint(trimmed),
            _ => Cow::Borrowed(trimmed),
        };
        return Ok(derived.into_owned());
    }
    Err(PluginError::InvalidConfig(format!(
        "OpenTelemetry endpoints[{index}] path cannot derive /v1/{signal}; configure opentelemetry.{signal}.endpoints explicitly"
    )))
}

#[doc(hidden)]
pub fn parse_signal_transport(
    signal: &str,
    index: usize,
    transport: &str,
) -> PluginResult<OtlpTransport> {
    match transport {
        "http_binary" => Ok(OtlpTransport::HttpBinary),
        "grpc" => Ok(OtlpTransport::Grpc),
        other => Err(PluginError::InvalidConfig(format!(
            "OpenTelemetry {signal}.endpoints[{index}].transport must be 'http_binary' or 'grpc', got {other:?}"
        ))),
    }
}

#[doc(hidden)]
pub fn validate_distinct_signal_destinations(
    signal: &str,
    endpoints: &[IndexedOpenTelemetryResource<OpenTelemetrySignalEndpointConfig>],
) -> PluginResult<()> {
    for (position, endpoint) in endpoints.iter().enumerate() {
        let Some(value) = endpoint.value.as_active() else {
            continue;
        };
        let effective = signal_destination(signal, value);
        for other in &endpoints[..position] {
            let Some(other_value) = other.value.as_active() else {
                continue;
            };
            if value.transport == other_value.transport
                && effective.key == signal_destination(signal, other_value).key
            {
                return Err(PluginError::InvalidConfig(format!(
                    "OpenTelemetry {signal}.endpoints[{}] and {signal}.endpoints[{}] use the same {} destination {:?}",
                    other.index, endpoint.index, value.transport, effective.display
                )));
            }
        }
    }
    Ok(())
}

#[doc(hidden)]
pub fn signal_destination(
    signal: &str,
    endpoint: &OpenTelemetrySignalEndpointConfig,
) -> OpenTelemetryDestination {
    let configured = endpoint.endpoint.trim();
    let effective = if endpoint.transport == "http_binary" {
        match signal {
            "logs" => resolve_http_log_endpoint(configured),
            "metrics" => resolve_http_metric_endpoint(configured),
            _ => Cow::Borrowed(configured),
        }
    } else {
        Cow::Borrowed(configured)
    };
    canonicalize_opentelemetry_destination(&effective)
}

#[doc(hidden)]
pub fn build_opentelemetry_log_subscribers(
    section: OpenTelemetryLogSectionConfig,
    endpoints: Vec<IndexedOpenTelemetryResource<OpenTelemetrySignalEndpointConfig>>,
    plaintext: &PlaintextPolicy,
) -> PluginResult<Vec<IndexedOpenTelemetryResource<Arc<OpenTelemetryLogSubscriber>>>> {
    let minimum_severity = section
        .minimum_severity
        .parse::<LogSeverity>()
        .map_err(|error| {
            PluginError::InvalidConfig(format!("OpenTelemetry logs.minimum_severity {error}"))
        })?;
    if section.max_queue_size == 0
        || section.max_export_batch_size == 0
        || section.scheduled_delay_millis == 0
        || section.completed_span_context_ttl_millis == 0
        || section.max_export_batch_size > section.max_queue_size
    {
        return Err(PluginError::InvalidConfig(
            "OpenTelemetry logs batch settings and completed_span_context_ttl_millis must be positive and max_export_batch_size must not exceed max_queue_size".to_string(),
        ));
    }
    let mut subscribers = Vec::with_capacity(endpoints.len());
    for endpoint in endpoints {
        let index = endpoint.index;
        let value = match endpoint.value {
            OpenTelemetryResource::Skipped(skipped) => OpenTelemetryResource::Skipped(skipped),
            OpenTelemetryResource::Active(endpoint) => {
                let raw_endpoint = endpoint.endpoint.clone();
                let result =
                    build_log_config(index, endpoint, &section, minimum_severity, plaintext)
                        .and_then(|config| {
                            OpenTelemetryLogSubscriber::new_for_plugin(config, index)
                                .map_err(observability_registration_error)
                        });
                match result {
                    Ok(value) => OpenTelemetryResource::Active(Arc::new(value)),
                    Err(error) => {
                        let skipped =
                            SkippedResource::for_signal_endpoint(&raw_endpoint, "logs", error);
                        log::warn!(
                            target: "nemo_relay.plugin",
                            event = "opentelemetry_endpoint_skipped",
                            plugin_kind = OBSERVABILITY_PLUGIN_KIND,
                            resource_kind = "otlp_endpoint",
                            signal = "logs",
                            resource_index = index;
                            "OpenTelemetry log endpoint was skipped during activation; delivery continues to valid endpoints: {}",
                            skipped.reason
                        );
                        OpenTelemetryResource::Skipped(skipped)
                    }
                }
            }
        };
        subscribers.push(IndexedOpenTelemetryResource { index, value });
    }
    Ok(subscribers)
}

#[doc(hidden)]
pub fn build_opentelemetry_metric_subscribers(
    section: OpenTelemetryMetricSectionConfig,
    endpoints: Vec<IndexedOpenTelemetryResource<OpenTelemetrySignalEndpointConfig>>,
    plaintext: &PlaintextPolicy,
) -> PluginResult<Vec<IndexedOpenTelemetryResource<Arc<OpenTelemetryMetricSubscriber>>>> {
    let temporality = section
        .temporality
        .parse::<MetricTemporality>()
        .map_err(|error| {
            PluginError::InvalidConfig(format!("OpenTelemetry metrics.temporality {error}"))
        })?;
    if section.export_interval_millis == 0
        || section.max_instruments == 0
        || section.cardinality_limit == 0
        || section.cardinality_limit == usize::MAX
    {
        return Err(PluginError::InvalidConfig(
            "OpenTelemetry metrics export_interval_millis and max_instruments must be greater than 0, and cardinality_limit must be greater than 0 and less than usize::MAX".to_string(),
        ));
    }
    let mut subscribers = Vec::with_capacity(endpoints.len());
    for endpoint in endpoints {
        let index = endpoint.index;
        let value = match endpoint.value {
            OpenTelemetryResource::Skipped(skipped) => OpenTelemetryResource::Skipped(skipped),
            OpenTelemetryResource::Active(endpoint) => {
                let raw_endpoint = endpoint.endpoint.clone();
                let result = build_metric_config(index, endpoint, &section, temporality, plaintext)
                    .and_then(|config| {
                        OpenTelemetryMetricSubscriber::new_for_plugin(config, index)
                            .map_err(observability_registration_error)
                    });
                match result {
                    Ok(value) => OpenTelemetryResource::Active(Arc::new(value)),
                    Err(error) => {
                        let skipped =
                            SkippedResource::for_signal_endpoint(&raw_endpoint, "metrics", error);
                        log::warn!(
                            target: "nemo_relay.plugin",
                            event = "opentelemetry_endpoint_skipped",
                            plugin_kind = OBSERVABILITY_PLUGIN_KIND,
                            resource_kind = "otlp_endpoint",
                            signal = "metrics",
                            resource_index = index;
                            "OpenTelemetry metric endpoint was skipped during activation; delivery continues to valid endpoints: {}",
                            skipped.reason
                        );
                        OpenTelemetryResource::Skipped(skipped)
                    }
                }
            }
        };
        subscribers.push(IndexedOpenTelemetryResource { index, value });
    }
    Ok(subscribers)
}

#[doc(hidden)]
pub fn build_log_config(
    index: usize,
    endpoint: OpenTelemetrySignalEndpointConfig,
    section: &OpenTelemetryLogSectionConfig,
    minimum_severity: LogSeverity,
    plaintext: &PlaintextPolicy,
) -> PluginResult<CoreOpenTelemetryLogConfig> {
    let transport = parse_signal_transport("logs", index, &endpoint.transport)?;
    let (headers, header_file) = resolve_signal_headers("logs", index, &endpoint)?;
    let mut config = CoreOpenTelemetryLogConfig::new(endpoint.endpoint.clone())
        .with_transport(transport)
        .with_instrumentation_scope(endpoint.instrumentation_scope.clone())
        .with_timeout(Duration::from_millis(endpoint.timeout_millis))
        .with_minimum_severity(minimum_severity)
        .with_max_queue_size(section.max_queue_size)
        .with_max_export_batch_size(section.max_export_batch_size)
        .with_scheduled_delay(Duration::from_millis(section.scheduled_delay_millis))
        .with_completed_span_context_ttl(Duration::from_millis(
            section.completed_span_context_ttl_millis,
        ))
        .with_plaintext_policy(plaintext.clone())
        .with_promote_resource_metadata_prefixes(
            endpoint.promote_resource_metadata_prefixes.clone(),
        );
    if let Some(tls) = &endpoint.tls {
        tls.validate(&endpoint.endpoint).map_err(|error| {
            PluginError::InvalidConfig(format!("OpenTelemetry endpoints[{index}] {error}"))
        })?;
        config = config.with_tls(tls.clone());
    }
    if endpoint.service_name != default_otel_service_name() {
        config = config.with_service_name(endpoint.service_name.clone());
    }
    config = apply_signal_common(config, &endpoint, headers, header_file);
    Ok(config)
}

#[doc(hidden)]
pub fn build_metric_config(
    index: usize,
    endpoint: OpenTelemetrySignalEndpointConfig,
    section: &OpenTelemetryMetricSectionConfig,
    temporality: MetricTemporality,
    plaintext: &PlaintextPolicy,
) -> PluginResult<CoreOpenTelemetryMetricConfig> {
    let transport = parse_signal_transport("metrics", index, &endpoint.transport)?;
    let (headers, header_file) = resolve_signal_headers("metrics", index, &endpoint)?;
    if let Some(tls) = &endpoint.tls {
        tls.validate(&endpoint.endpoint).map_err(|error| {
            PluginError::InvalidConfig(format!("OpenTelemetry endpoints[{index}] {error}"))
        })?;
    }
    let mut config = CoreOpenTelemetryMetricConfig::new(endpoint.endpoint)
        .with_transport(transport)
        .with_instrumentation_scope(endpoint.instrumentation_scope)
        .with_timeout(Duration::from_millis(endpoint.timeout_millis))
        .with_export_interval(Duration::from_millis(section.export_interval_millis))
        .with_temporality(temporality)
        .with_max_instruments(section.max_instruments)
        .with_cardinality_limit(section.cardinality_limit)
        .with_plaintext_policy(plaintext.clone())
        .with_promote_resource_metadata_prefixes(
            endpoint.promote_resource_metadata_prefixes.clone(),
        );
    if let Some(tls) = endpoint.tls {
        config = config.with_tls(tls);
    }
    if endpoint.service_name != default_otel_service_name() {
        config = config.with_service_name(endpoint.service_name);
    }
    if let Some(namespace) = endpoint.service_namespace {
        config = config.with_service_namespace(namespace);
    }
    if let Some(version) = endpoint.service_version {
        config = config.with_service_version(version);
    }
    for (key, value) in headers {
        config = config.with_header(key, value);
    }
    for (key, path) in header_file {
        config = config.with_header_file(key, path);
    }
    for (key, value) in endpoint.resource_attributes {
        config = config.with_resource_attribute(key, value);
    }
    Ok(config)
}

#[doc(hidden)]
pub fn apply_signal_common(
    mut config: CoreOpenTelemetryLogConfig,
    endpoint: &OpenTelemetrySignalEndpointConfig,
    headers: HashMap<String, String>,
    header_file: HashMap<String, String>,
) -> CoreOpenTelemetryLogConfig {
    if let Some(namespace) = &endpoint.service_namespace {
        config = config.with_service_namespace(namespace.as_str());
    }
    if let Some(version) = &endpoint.service_version {
        config = config.with_service_version(version.as_str());
    }
    for (key, value) in headers {
        config = config.with_header(key, value);
    }
    for (key, path) in header_file {
        config = config.with_header_file(key, path);
    }
    for (key, value) in &endpoint.resource_attributes {
        config = config.with_resource_attribute(key.as_str(), value.as_str());
    }
    config
}

#[doc(hidden)]
pub fn resolve_signal_headers(
    signal: &str,
    index: usize,
    endpoint: &OpenTelemetrySignalEndpointConfig,
) -> PluginResult<(HashMap<String, String>, HashMap<String, String>)> {
    let mut headers = endpoint.headers.clone();
    for (key, variable) in &endpoint.header_env {
        if variable.trim().is_empty() || variable.trim() != variable {
            return Err(PluginError::InvalidConfig(format!(
                "OpenTelemetry {signal}.endpoints[{index}].header_env.{key} must name a nonblank environment variable without surrounding whitespace"
            )));
        }
        if headers
            .keys()
            .any(|configured| configured.eq_ignore_ascii_case(key))
        {
            return Err(PluginError::InvalidConfig(format!(
                "OpenTelemetry {signal}.endpoints[{index}] header {key:?} cannot appear in both headers and header_env"
            )));
        }
        let value = std::env::var(variable).map_err(|_| {
            PluginError::InvalidConfig(format!(
                "OpenTelemetry {signal}.endpoints[{index}].header_env.{key} could not read environment variable {variable:?}"
            ))
        })?;
        if value.trim().is_empty() || value.trim() != value {
            return Err(PluginError::InvalidConfig(format!(
                "OpenTelemetry {signal}.endpoints[{index}].header_env.{key} references a blank or padded environment variable {variable:?}"
            )));
        }
        headers.insert(key.clone(), value);
    }
    crate::header_file::validate_header_files(
        &endpoint.headers,
        &endpoint.header_env,
        &endpoint.header_file,
    )
    .map_err(|error| {
        PluginError::InvalidConfig(format!("OpenTelemetry {signal}.endpoints[{index}] {error}"))
    })?;
    validate_signal_headers(&headers).map_err(|error| {
        PluginError::InvalidConfig(format!(
            "OpenTelemetry {signal}.endpoints[{index}] has invalid headers: {error}"
        ))
    })?;
    Ok((headers, endpoint.header_file.clone()))
}

#[doc(hidden)]
pub enum OpenTelemetryShutdownFailure {
    Delivery(PluginError),
    Other(PluginError),
}

#[doc(hidden)]
pub struct OpenTelemetryShutdownIssue {
    pub message: String,
    pub delivery_failure: bool,
}

impl OpenTelemetryShutdownIssue {
    pub fn trace(error: crate::otel::OpenTelemetryError) -> Self {
        let message = error.to_string();
        let delivery_failure = message.contains(OTEL_RUNTIME_DELIVERY_FAILURE_MARKER);
        Self {
            message,
            delivery_failure,
        }
    }

    pub fn other(error: crate::otel::OpenTelemetryError) -> Self {
        Self {
            message: error.to_string(),
            delivery_failure: false,
        }
    }
}

#[doc(hidden)]
pub fn signal_shutdown_issue(
    result: crate::otel::Result<()>,
    delivery_summary: Option<String>,
) -> Option<OpenTelemetryShutdownIssue> {
    match (result.err(), delivery_summary) {
        (None, None) => None,
        (Some(error), None) => Some(OpenTelemetryShutdownIssue::other(error)),
        (error, Some(summary)) => {
            let message = error.map_or(summary.clone(), |error| format!("{summary}; {error}"));
            Some(OpenTelemetryShutdownIssue {
                message,
                delivery_failure: true,
            })
        }
    }
}

#[doc(hidden)]
pub fn shutdown_failure_from_errors(
    errors: Vec<OpenTelemetryShutdownIssue>,
) -> Option<OpenTelemetryShutdownFailure> {
    if errors.is_empty() {
        return None;
    }

    let all_delivery_failures = errors.iter().all(|error| error.delivery_failure);
    let summary = errors
        .into_iter()
        .map(|error| error.message)
        .collect::<Vec<_>>()
        .join("; ");
    let message = if all_delivery_failures {
        format!("{OTEL_RUNTIME_DELIVERY_FAILURE_MARKER}: {summary}")
    } else {
        format!("OpenTelemetry shutdown failures: {summary}")
    };
    let error = PluginError::RegistrationFailed(message);
    Some(if all_delivery_failures {
        OpenTelemetryShutdownFailure::Delivery(error)
    } else {
        OpenTelemetryShutdownFailure::Other(error)
    })
}

#[doc(hidden)]
pub fn shutdown_indexed_opentelemetry_providers(
    subscribers: &[IndexedOpenTelemetryResource<Arc<OpenTelemetrySubscriber>>],
) -> Vec<OpenTelemetryShutdownIssue> {
    let mut errors = Vec::new();
    for subscriber in subscribers {
        let Some(value) = subscriber.value.as_active() else {
            continue;
        };
        if let Err(error) = value.shutdown_provider() {
            errors.push(OpenTelemetryShutdownIssue::trace(error));
        }
    }
    errors
}

/// Runs remote ATIF uploads off the subscriber dispatcher thread, in submission order.
#[derive(Default)]
struct AtifDeliveryQueue {
    sender: Mutex<Option<std::sync::mpsc::Sender<AtifDeliveryJob>>>,
}

enum AtifDeliveryJob {
    Deliver(Box<dyn FnOnce() + Send>),
    Drain(std::sync::mpsc::Sender<()>),
}

impl AtifDeliveryQueue {
    fn send(&self, job: AtifDeliveryJob) -> Result<(), AtifDeliveryJob> {
        let Ok(mut guard) = self.sender.lock() else {
            return Err(job);
        };
        if guard.is_none() {
            let (sender, receiver) = std::sync::mpsc::channel::<AtifDeliveryJob>();
            let spawned = std::thread::Builder::new()
                .name("nemo-relay-atif-delivery".to_string())
                .spawn(move || {
                    for job in receiver {
                        match job {
                            AtifDeliveryJob::Deliver(work) => {
                                // One bad upload must not end delivery for the process.
                                if std::panic::catch_unwind(std::panic::AssertUnwindSafe(work))
                                    .is_err()
                                {
                                    log::error!(
                                        target: "nemo_relay.observability",
                                        event = "atif_delivery_job_panicked",
                                        plugin_kind = "observability",
                                        exporter = "atif";
                                        "ATIF delivery job panicked"
                                    );
                                }
                            }
                            AtifDeliveryJob::Drain(done) => {
                                let _ = done.send(());
                            }
                        }
                    }
                });
            if spawned.is_err() {
                return Err(job);
            }
            *guard = Some(sender);
        }
        match guard.as_ref() {
            Some(sender) => sender.send(job).map_err(|error| error.0),
            None => Err(job),
        }
    }

    fn submit(&self, work: Box<dyn FnOnce() + Send>) {
        // Delivering inline is slower but keeps the trajectory if the thread is gone.
        if let Err(AtifDeliveryJob::Deliver(work)) = self.send(AtifDeliveryJob::Deliver(work)) {
            work();
        }
    }

    /// Waits for every upload submitted before this call.
    fn drain(&self) {
        let started = self.sender.lock().is_ok_and(|sender| sender.is_some());
        if !started {
            return;
        }
        let (done, finished) = std::sync::mpsc::channel();
        if self.send(AtifDeliveryJob::Drain(done)).is_ok() {
            let _ = finished.recv();
        }
    }
}

#[doc(hidden)]
pub struct AtifDispatcher {
    delivery: DeliveryDiagnostics,
    pub host: Arc<dyn crate::host::ObservabilityHost>,
    pub config: AtifSectionConfig,
    pub agents: HashMap<Uuid, ManagedAtifExporter>,
    pub scope_owners: HashMap<Uuid, Uuid>,
    pub scope_subscribers: HashMap<Uuid, String>,
    /// Fatal dispatcher errors (subscriber registration, payload serialization)
    /// that cannot be isolated to a single sink. Once set, the dispatcher stops
    /// observing further events.
    pub fatal_error: Option<String>,
    pub runtime_failures: Vec<RuntimeDiagnostic>,
    pub validated_sinks: HashSet<SinkLabel>,
    delivery_queue: Arc<AtifDeliveryQueue>,
}

#[doc(hidden)]
#[derive(Clone, Copy)]
pub struct AtifOutputOptions {
    pub include_observed_events: bool,
    pub include_llm_requests: bool,
    pub compact: bool,
}

impl From<&AtifSectionConfig> for AtifOutputOptions {
    fn from(config: &AtifSectionConfig) -> Self {
        Self {
            include_observed_events: config.include_observed_events,
            include_llm_requests: config.include_llm_requests,
            compact: !config.storage.is_empty(),
        }
    }
}

#[doc(hidden)]
pub struct ManagedAtifExporter {
    pub exporter: AtifExporter,
    pub filename: String,
    pub local_root: Option<PathBuf>,
    pub local_path: Option<PathBuf>,
    pub correlation: AtifCorrelation,
    pub observed_events: Vec<Event>,
    pub observed_event_keys: HashSet<String>,
    pub written: bool,
    pub output_options: AtifOutputOptions,
}

#[doc(hidden)]
pub struct PendingAtifWrite {
    pub agent_uuid: Uuid,
    pub session_id: String,
    // Remote uploads use `filename`; local sinks use `local_path`.
    pub filename: String,
    pub local_root: Option<PathBuf>,
    pub local_path: Option<PathBuf>,
    pub payload: Vec<u8>,
}

#[doc(hidden)]
pub struct AtifFlushWork {
    pub exports: Vec<PendingAtifExport>,
    pub scope_subscribers: Vec<(Uuid, String)>,
}

#[doc(hidden)]
pub struct PendingAtifExport {
    pub agent_uuid: Uuid,
    pub exporter: AtifExporter,
    pub filename: String,
    pub local_root: Option<PathBuf>,
    pub local_path: Option<PathBuf>,
    pub correlation: AtifCorrelation,
    pub output_options: AtifOutputOptions,
}

#[doc(hidden)]
#[derive(Clone)]
pub struct AtifCorrelation {
    pub session_id: Option<String>,
    pub session_instance_id: Option<String>,
    pub user_id: Option<String>,
}

impl AtifCorrelation {
    pub fn from_event(event: &Event) -> Self {
        let metadata = event.metadata();
        Self {
            session_id: metadata
                .and_then(|value| value.get("session_id"))
                .and_then(Json::as_str)
                .map(ToString::to_string),
            session_instance_id: event.propagation_root_uuid().map(|uuid| uuid.to_string()),
            user_id: metadata
                .and_then(|value| value.get("user_id"))
                .and_then(Json::as_str)
                .map(ToString::to_string),
        }
    }

    pub fn to_json(&self) -> Json {
        let mut fields = Map::new();
        if let Some(session_id) = &self.session_id {
            fields.insert("session_id".to_string(), Json::String(session_id.clone()));
        }
        if let Some(session_instance_id) = &self.session_instance_id {
            fields.insert(
                "session_instance_id".to_string(),
                Json::String(session_instance_id.clone()),
            );
        }
        if let Some(user_id) = &self.user_id {
            fields.insert("user_id".to_string(), Json::String(user_id.clone()));
        }
        Json::Object(fields)
    }
}

/// Identifier for a single output sink. `Local` is used when `storage` is empty
/// (the legacy local-file path); `Remote(i)` indexes into the configured
/// storage backends.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
#[doc(hidden)]
pub enum SinkLabel {
    Local,
    Remote(usize),
}

impl AtifDispatcher {
    pub fn new(config: AtifSectionConfig, host: Arc<dyn crate::host::ObservabilityHost>) -> Self {
        Self {
            host,
            delivery: DeliveryDiagnostics::default(),
            config,
            agents: HashMap::new(),
            scope_owners: HashMap::new(),
            scope_subscribers: HashMap::new(),
            fatal_error: None,
            runtime_failures: Vec::new(),
            validated_sinks: HashSet::new(),
            delivery_queue: Arc::default(),
        }
    }

    pub fn observe_global(
        &mut self,
        event: &Event,
        subscriber_prefix: &str,
        state: Arc<Mutex<Self>>,
        storage: AtifStorageList,
    ) -> Option<(PendingAtifWrite, Vec<SinkLabel>)> {
        if self.fatal_error.is_some() {
            return None;
        }

        if !is_top_level_trajectory_start(event, self.host.as_ref()) {
            return self.observe_descendant_from_global(event);
        }

        if self.agents.contains_key(&event.uuid()) {
            return None;
        }

        // The top-level trajectory scope UUID remains the artifact identity. The global
        // dispatcher records the start event itself because the scope-local
        // subscriber is attached after that start event has already been
        // emitted.
        let trajectory_id = event.uuid().to_string();
        let session_id = event
            .propagation_root_uuid()
            .unwrap_or(event.uuid())
            .to_string();
        let (filename, local_root, local_path) =
            match self.prepare_destination(&trajectory_id, event.metadata()) {
                Ok(destination) => destination,
                Err(error) => {
                    self.delivery.record(
                        Operation::RenderDestination,
                        FailureClass::ExecutionFailed,
                        "Could not render the ATIF destination",
                        1,
                    );
                    self.record_runtime_failure(
                        "atif.destination_render_failed",
                        Some("filename_template".into()),
                        error.clone(),
                        Some(trajectory_id.clone()),
                    );
                    log::warn!(
                        target: "nemo_relay.observability",
                        event = "atif_destination_render_failed",
                        plugin_kind = OBSERVABILITY_PLUGIN_KIND,
                        exporter = "atif",
                        trajectory_id = trajectory_id.as_str();
                        "ATIF destination rendering failed: {error}"
                    );
                    return None;
                }
            };
        let exporter =
            AtifExporter::new_for_trajectory(session_id, trajectory_id, self.agent_info())
                .with_host(Arc::clone(&self.host));
        (exporter.subscriber())(event);
        let correlation = AtifCorrelation::from_event(event);
        self.scope_owners.insert(event.uuid(), event.uuid());
        self.agents.insert(
            event.uuid(),
            ManagedAtifExporter {
                exporter,
                filename,
                local_root,
                local_path,
                correlation,
                observed_events: if self.config.include_observed_events {
                    vec![event.clone()]
                } else {
                    Vec::new()
                },
                observed_event_keys: HashSet::from([event_observation_key(event)]),
                written: false,
                output_options: AtifOutputOptions::from(&self.config),
            },
        );

        let agent_uuid = event.uuid();
        let name = format!("{subscriber_prefix}{agent_uuid}");
        let callback = atif_scope_subscriber(state, agent_uuid, storage, Arc::clone(&self.host));
        // Attach the scoped subscriber to the trajectory root rather than the
        // global registry so sibling top-level trajectories never share events.
        // With async subscriber delivery, the root scope may already be closed
        // when the dispatcher observes this start event; global routing still
        // handles descendant events by parent UUID in that case.
        if self
            .host
            .try_scope_register_subscriber(&agent_uuid, &name, callback)
            .is_ok()
        {
            self.scope_subscribers.insert(agent_uuid, name);
        }
        None
    }

    pub fn observe_descendant_from_global(
        &mut self,
        event: &Event,
    ) -> Option<(PendingAtifWrite, Vec<SinkLabel>)> {
        let owner = self.scope_owners.get(&event.uuid()).copied().or_else(|| {
            event
                .parent_uuid()
                .and_then(|uuid| self.scope_owners.get(&uuid).copied())
        })?;

        if event.scope_category() == Some(ScopeCategory::Start) {
            self.scope_owners.insert(event.uuid(), owner);
        }

        let pending_write = self.observe_scope(event, owner);

        if event.scope_category() == Some(ScopeCategory::End) && event.uuid() != owner {
            self.scope_owners.remove(&event.uuid());
        }

        pending_write
    }

    pub fn observe_scope(
        &mut self,
        event: &Event,
        agent_uuid: Uuid,
    ) -> Option<(PendingAtifWrite, Vec<SinkLabel>)> {
        if self.fatal_error.is_some() {
            return None;
        }
        let should_finalize =
            event.uuid() == agent_uuid && event.scope_category() == Some(ScopeCategory::End);
        let agent = self.agents.get_mut(&agent_uuid)?;
        if !agent
            .observed_event_keys
            .insert(event_observation_key(event))
        {
            return None;
        }
        (agent.exporter.subscriber())(event);
        if agent.output_options.include_observed_events {
            agent.observed_events.push(event.clone());
        }
        if !should_finalize || agent.written {
            return None;
        }
        let write = match prepare_atif_file(agent_uuid, agent) {
            Ok(write) => write,
            Err(err) => {
                self.record_preparation_failure();
                self.fatal_error = Some(err.to_string());
                return None;
            }
        };
        let targets = self.sink_targets();
        Some((write, targets))
    }

    pub fn complete_scope_write(
        &mut self,
        agent_uuid: Uuid,
        results: Vec<(SinkLabel, std::io::Result<()>)>,
    ) -> Option<(Uuid, String)> {
        let is_remote_fallback = results
            .iter()
            .any(|(label, _)| matches!(label, SinkLabel::Remote(_)));
        for (label, result) in results {
            if result.is_ok()
                && label == SinkLabel::Local
                && self.validated_sinks.insert(label.clone())
            {
                log::info!(
                    target: "nemo_relay.observability",
                    event = "storage_access_validated",
                    plugin_kind = "observability",
                    exporter = "atif",
                    resource_kind = "local_file",
                    permission = "write";
                    "ATIF storage access validated"
                );
            } else if let Err(err) = result {
                let (operation, detail) = match &label {
                    SinkLabel::Local if is_remote_fallback => (
                        Operation::WriteFallback,
                        "Could not write the ATIF local recovery file",
                    ),
                    SinkLabel::Local => (Operation::Write, "Could not write the local ATIF file"),
                    SinkLabel::Remote(_) => {
                        (Operation::Upload, "Could not upload ATIF to remote storage")
                    }
                };
                let class = match label {
                    SinkLabel::Local => io_class(&err),
                    SinkLabel::Remote(_) => err
                        .get_ref()
                        .and_then(|source| source.downcast_ref::<AtifUploadError>())
                        .map_or(FailureClass::ExecutionFailed, |source| source.class),
                };
                self.delivery.record(operation, class, detail, 1);
                let (field, message) = match &label {
                    SinkLabel::Local => ("output_directory".to_string(), err.to_string()),
                    SinkLabel::Remote(index) => (format!("storage[{index}]"), err.to_string()),
                };
                match &label {
                    SinkLabel::Local => log::warn!(
                        target: "nemo_relay.observability",
                        event = "storage_access_failed",
                        plugin_kind = "observability",
                        exporter = "atif",
                        resource_kind = "local_file",
                        permission = "write",
                        reason = "write_failed";
                        "ATIF storage access failed"
                    ),
                    SinkLabel::Remote(index) => log::warn!(
                        target: "nemo_relay.observability",
                        event = "atif_remote_delivery_failed",
                        plugin_kind = OBSERVABILITY_PLUGIN_KIND,
                        exporter = "atif",
                        storage_index = *index,
                        trajectory_id = agent_uuid.to_string().as_str();
                        "ATIF remote storage upload failed"
                    ),
                }
                self.record_runtime_failure(
                    match &label {
                        SinkLabel::Local if is_remote_fallback => "atif.local_fallback_failed",
                        SinkLabel::Local => "atif.local_write_failed",
                        SinkLabel::Remote(_) => "atif.remote_delivery_failed",
                    },
                    Some(field),
                    message,
                    Some(agent_uuid.to_string()),
                );
            }
        }
        if let Some(agent) = self.agents.get_mut(&agent_uuid) {
            agent.observed_events.clear();
        }
        self.agents.remove(&agent_uuid);
        self.scope_owners.retain(|_, owner| *owner != agent_uuid);
        self.scope_subscribers
            .remove(&agent_uuid)
            .map(|name| (agent_uuid, name))
    }

    pub fn flush_open_agents(&mut self) -> AtifFlushWork {
        // Plugin teardown may run before an agent scope closes. Remove dynamic
        // scope-local subscribers first so the later scope end event cannot
        // trigger a second write after the dispatcher has flushed.
        let scope_subscribers = std::mem::take(&mut self.scope_subscribers)
            .into_iter()
            .collect();
        let agent_uuids = self
            .agents
            .iter()
            .filter_map(|(agent_uuid, agent)| (!agent.written).then_some(*agent_uuid))
            .collect::<Vec<_>>();
        let mut exports = Vec::with_capacity(agent_uuids.len());
        for agent_uuid in agent_uuids {
            if let Some(agent) = self.agents.get_mut(&agent_uuid) {
                agent.written = true;
                exports.push(PendingAtifExport {
                    agent_uuid,
                    exporter: agent.exporter.clone(),
                    filename: agent.filename.clone(),
                    local_root: agent.local_root.clone(),
                    local_path: agent.local_path.clone(),
                    correlation: agent.correlation.clone(),
                    output_options: agent.output_options,
                });
            }
        }
        AtifFlushWork {
            exports,
            scope_subscribers,
        }
    }

    pub fn observed_events(&self, agent_uuid: Uuid) -> Vec<Event> {
        self.agents
            .get(&agent_uuid)
            .map(|agent| agent.observed_events.clone())
            .unwrap_or_default()
    }

    pub fn last_error_result(&self) -> std::io::Result<()> {
        if let Some(message) = &self.fatal_error {
            return Err(std::io::Error::other(message.clone()));
        }
        if !self.runtime_failures.is_empty() {
            return Err(std::io::Error::other(format!(
                "{ATIF_RUNTIME_DELIVERY_FAILURE_MARKER}: {}",
                self.runtime_failures
                    .iter()
                    .map(|diagnostic| format!("{} ({})", diagnostic.code, diagnostic.count))
                    .collect::<Vec<_>>()
                    .join(", ")
            )));
        }
        Ok(())
    }

    pub fn agent_info(&self) -> AtifAgentInfo {
        AtifAgentInfo {
            name: self.config.agent_name.clone(),
            version: self.config.agent_version.clone(),
            model_name: Some(self.config.model_name.clone()),
            tool_definitions: self.config.tool_definitions.clone(),
            extra: self.config.extra.clone(),
        }
    }

    pub fn prepare_destination(
        &self,
        session_id: &str,
        metadata: Option<&Json>,
    ) -> Result<(String, Option<PathBuf>, Option<PathBuf>), String> {
        validate_atif_filename_template(&self.config.filename_template)?;
        if !is_safe_atif_session_id(session_id) {
            return Err("ATIF session_id must be a non-empty path-safe filename component".into());
        }
        let filename = render_atif_filename(&self.config.filename_template, session_id, metadata)?;
        let rendered_path = Path::new(&filename);
        if rendered_path.is_absolute()
            || rendered_path.components().any(|component| {
                matches!(
                    component,
                    Component::ParentDir
                        | Component::CurDir
                        | Component::RootDir
                        | Component::Prefix(_)
                )
            })
        {
            return Err("rendered ATIF filename must remain a path-safe relative path".into());
        }
        let directory = self
            .config
            .output_directory
            .clone()
            .unwrap_or_else(default_output_directory);
        let path = directory.join(&filename);
        Ok((filename, Some(directory), Some(path)))
    }

    pub fn sink_targets(&self) -> Vec<SinkLabel> {
        if self.config.storage.is_empty() {
            vec![SinkLabel::Local]
        } else {
            (0..self.config.storage.len())
                .map(SinkLabel::Remote)
                .collect()
        }
    }

    fn record_preparation_failure(&self) {
        self.delivery.record(
            Operation::Serialize,
            FailureClass::ExecutionFailed,
            "Could not prepare the ATIF trajectory for delivery",
            1,
        );
    }

    pub fn record_runtime_failure(
        &mut self,
        code: &str,
        field: Option<String>,
        message: String,
        session_id: Option<String>,
    ) {
        let diagnostic = RuntimeDiagnostic {
            code: code.to_string(),
            component: OBSERVABILITY_PLUGIN_KIND.to_string(),
            field,
            message,
            session_id,
            count: 1,
        };
        if let Some(existing) = self
            .runtime_failures
            .iter_mut()
            .find(|existing| existing.code == diagnostic.code && existing.field == diagnostic.field)
        {
            existing.message = diagnostic.message.clone();
            existing.session_id = diagnostic.session_id.clone();
            existing.count += 1;
        } else {
            self.runtime_failures.push(diagnostic.clone());
        }
        self.host.record_plugin_diagnostic(diagnostic);
    }
}

#[doc(hidden)]
pub fn is_safe_atif_session_id(value: &str) -> bool {
    !matches!(value, "" | "." | "..")
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~'))
}

#[doc(hidden)]
pub fn is_valid_atif_metadata_selector(selector: &str) -> bool {
    !selector.is_empty()
        && selector.split('.').all(|segment| {
            !segment.is_empty()
                && segment
                    .bytes()
                    .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
        })
}

#[doc(hidden)]
pub fn parse_atif_metadata_expression(expression: &str) -> Result<(&str, Option<&str>), String> {
    let (selector, fallback) = expression
        .split_once(":-")
        .map_or((expression, None), |(key, value)| (key, Some(value)));
    if !is_valid_atif_metadata_selector(selector) {
        return Err(format!(
            "ATIF filename_template metadata placeholder '{{metadata.{selector}}}' must contain a dot-separated path of ASCII letters, digits, '-' or '_'"
        ));
    }
    Ok((selector, fallback))
}

#[doc(hidden)]
pub fn validate_atif_filename_template(template: &str) -> Result<(), String> {
    pub const PREFIX: &str = "{metadata.";

    if !template.contains("{session_id}") {
        return Err("ATIF filename_template must contain '{session_id}'".to_string());
    }

    let literal_path = template
        .replace("{session_id}", "session")
        .replace("{metadata.", "metadata.");
    if Path::new(&literal_path).is_absolute()
        || Path::new(&literal_path).components().any(|component| {
            matches!(
                component,
                Component::ParentDir
                    | Component::CurDir
                    | Component::RootDir
                    | Component::Prefix(_)
            )
        })
    {
        return Err("ATIF filename_template must be a path-safe relative path".to_string());
    }

    let mut cursor = 0;
    while let Some(relative_start) = template[cursor..].find(PREFIX) {
        let selector_start = cursor + relative_start + PREFIX.len();
        let end = template[selector_start..]
            .find('}')
            .map(|relative_end| selector_start + relative_end)
            .ok_or_else(|| {
                "ATIF filename_template contains an unclosed metadata placeholder".to_string()
            })?;
        let (_, fallback) = parse_atif_metadata_expression(&template[selector_start..end])?;
        if let Some(fallback) = fallback
            && !is_safe_atif_metadata_path(fallback)
        {
            return Err(format!(
                "ATIF filename_template fallback '{fallback}' must be a path-safe relative fragment"
            ));
        }
        cursor = end + 1;
    }
    Ok(())
}

#[doc(hidden)]
pub fn render_atif_filename(
    template: &str,
    session_id: &str,
    metadata: Option<&Json>,
) -> Result<String, String> {
    pub const PREFIX: &str = "{metadata.";

    let mut rendered = template.replace("{session_id}", session_id);
    let mut cursor = 0;
    while let Some(relative_start) = rendered[cursor..].find(PREFIX) {
        let start = cursor + relative_start;
        let selector_start = start + PREFIX.len();
        let end = rendered[selector_start..]
            .find('}')
            .map(|relative_end| selector_start + relative_end)
            .ok_or_else(|| {
                "ATIF filename_template contains an unclosed metadata placeholder".to_string()
            })?;
        let expression = rendered[selector_start..end].to_string();
        let (selector, fallback) = parse_atif_metadata_expression(&expression)?;
        let mut resolved = metadata;
        for segment in selector.split('.') {
            resolved = match resolved {
                Some(Json::Object(object)) => object.get(segment),
                None | Some(Json::Null) => break,
                Some(_) => {
                    return Err(format!(
                        "filename_template placeholder '{{metadata.{selector}}}' traversed a non-object value"
                    ));
                }
            };
        }
        let value = match resolved {
            Some(Json::String(value)) => sanitize_atif_metadata_fragment(value),
            None | Some(Json::Null) => fallback.map(str::to_string).ok_or_else(|| {
                format!(
                    "filename_template placeholder '{{metadata.{selector}}}' must resolve to a string"
                )
            })?,
            Some(_) => {
                return Err(format!(
                    "filename_template placeholder '{{metadata.{selector}}}' resolved to a non-string value"
                ));
            }
        };
        if !is_safe_atif_metadata_path(&value) {
            return Err(format!(
                "metadata path '{selector}' must be a path-safe relative fragment"
            ));
        }
        rendered.replace_range(start..=end, &value);
        cursor = start + value.len();
    }
    Ok(rendered)
}

#[doc(hidden)]
pub fn sanitize_atif_metadata_fragment(value: &str) -> String {
    let mut characters = value.chars().peekable();
    let mut sanitized = String::with_capacity(value.len());
    let mut replacing = false;

    while let Some(character) = characters.next() {
        let safe = if character == '.' {
            let mut count = 1;
            while characters.next_if_eq(&'.').is_some() {
                count += 1;
            }
            count == 1 && !(sanitized.is_empty() && characters.peek().is_none())
        } else {
            character.is_ascii_alphanumeric() || matches!(character, '-' | '_' | '~')
        };

        if safe {
            sanitized.push(character);
            replacing = false;
        } else if !replacing {
            sanitized.push('-');
            replacing = true;
        }
    }

    sanitized
}

#[doc(hidden)]
pub fn is_safe_atif_metadata_path(value: &str) -> bool {
    !value.is_empty()
        && value.split('/').all(|segment| {
            !matches!(segment, "" | "." | "..")
                && segment.bytes().all(|byte| {
                    byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_' | b'.' | b'~')
                })
        })
}

#[doc(hidden)]
pub fn atif_dispatcher_subscriber(
    manager: Arc<Mutex<AtifDispatcher>>,
    subscriber_prefix: String,
    storage: AtifStorageList,
    host: Arc<dyn crate::host::ObservabilityHost>,
) -> EventSubscriberFn {
    Arc::new(move |event: &Event| {
        let pending = {
            let Ok(mut guard) = manager.lock() else {
                return;
            };
            guard.observe_global(
                event,
                &subscriber_prefix,
                Arc::clone(&manager),
                Arc::clone(&storage),
            )
        };
        let Some((write, targets)) = pending else {
            return;
        };
        finish_atif_write(&manager, &storage, write, targets, &host);
    })
}

#[doc(hidden)]
pub fn atif_scope_subscriber(
    manager: Arc<Mutex<AtifDispatcher>>,
    agent_uuid: Uuid,
    storage: AtifStorageList,
    host: Arc<dyn crate::host::ObservabilityHost>,
) -> EventSubscriberFn {
    Arc::new(move |event: &Event| {
        let pending = {
            let Ok(mut guard) = manager.lock() else {
                return;
            };
            guard.observe_scope(event, agent_uuid)
        };
        let Some((write, targets)) = pending else {
            return;
        };
        finish_atif_write(&manager, &storage, write, targets, &host);
    })
}

/// Writes local copies inline and hands remote uploads to the delivery queue.
///
/// Subscriber callbacks run on the process-wide dispatcher thread, so waiting on a
/// receiver here would stall every session behind it. The retained publication
/// keeps `flush_subscribers` waiting for the upload; a hook's delivery receipt
/// does not.
fn finish_atif_write(
    manager: &Arc<Mutex<AtifDispatcher>>,
    storage: &AtifStorageList,
    write: PendingAtifWrite,
    targets: Vec<SinkLabel>,
    host: &Arc<dyn crate::host::ObservabilityHost>,
) {
    // `sink_targets` returns one local target or only remote targets.
    if !targets
        .iter()
        .any(|label| matches!(label, SinkLabel::Remote(_)))
    {
        let results = write_atif(&write, storage.as_slice(), &targets);
        complete_atif_write(manager, write.agent_uuid, results, host);
        return;
    }
    let queue = {
        let Ok(guard) = manager.lock() else {
            return;
        };
        Arc::clone(&guard.delivery_queue)
    };
    let manager = Arc::clone(manager);
    let storage = Arc::clone(storage);
    let delivery_host = Arc::clone(host);
    queue.submit(host.prepare_delivery(Box::new(move || {
        let results = write_atif(&write, storage.as_slice(), &targets);
        complete_atif_write(&manager, write.agent_uuid, results, &delivery_host);
    })));
}

fn complete_atif_write(
    manager: &Arc<Mutex<AtifDispatcher>>,
    agent_uuid: Uuid,
    results: Vec<(SinkLabel, std::io::Result<()>)>,
    host: &Arc<dyn crate::host::ObservabilityHost>,
) {
    let scope_subscriber = {
        let Ok(mut guard) = manager.lock() else {
            return;
        };
        guard.complete_scope_write(agent_uuid, results)
    };
    if let Some((scope_uuid, name)) = scope_subscriber {
        let _ = host.try_scope_deregister_subscriber(&scope_uuid, &name);
    }
}

#[doc(hidden)]
pub fn prepare_atif_file(
    agent_uuid: Uuid,
    agent: &mut ManagedAtifExporter,
) -> std::io::Result<PendingAtifWrite> {
    let trajectory = agent
        .exporter
        .try_export()
        .map_err(|error| std::io::Error::other(error.to_string()))?;
    let observed_events = agent.observed_events.clone();
    agent.written = true;
    prepare_atif_payload(
        agent_uuid,
        agent.filename.clone(),
        agent.local_root.clone(),
        agent.local_path.clone(),
        trajectory,
        observed_events,
        agent.correlation.clone(),
        agent.output_options,
    )
}

#[doc(hidden)]
pub fn prepare_atif_shutdown_file(
    export: &PendingAtifExport,
    manager: Arc<Mutex<AtifDispatcher>>,
) -> std::io::Result<PendingAtifWrite> {
    let trajectory = export
        .exporter
        .try_export()
        .map_err(|error| std::io::Error::other(error.to_string()))?;
    let observed_events = {
        let guard = manager.lock().map_err(|err| {
            std::io::Error::other(format!("ATIF dispatcher lock poisoned: {err}"))
        })?;
        guard.observed_events(export.agent_uuid)
    };
    prepare_atif_payload(
        export.agent_uuid,
        export.filename.clone(),
        export.local_root.clone(),
        export.local_path.clone(),
        trajectory,
        observed_events,
        export.correlation.clone(),
        export.output_options,
    )
}

#[doc(hidden)]
#[allow(clippy::too_many_arguments)]
pub fn prepare_atif_payload(
    agent_uuid: Uuid,
    filename: String,
    local_root: Option<PathBuf>,
    local_path: Option<PathBuf>,
    mut trajectory: crate::atif::AtifTrajectory,
    observed_events: Vec<Event>,
    correlation: AtifCorrelation,
    output_options: AtifOutputOptions,
) -> std::io::Result<PendingAtifWrite> {
    if !output_options.include_llm_requests {
        omit_atif_llm_requests(&mut trajectory);
    }
    let session_id = trajectory.session_id.clone();
    let mut value = serde_json::to_value(trajectory)?;
    if let Some(object) = value.as_object_mut() {
        let existing_extra = object.remove("extra");
        let mut extra = match existing_extra {
            Some(Json::Object(fields)) => fields,
            Some(value) => Map::from_iter([("trajectory_extra".to_string(), value)]),
            None => Map::new(),
        };
        if output_options.include_observed_events {
            extra.insert(
                "observed_events".to_string(),
                serde_json::to_value(observed_events)?,
            );
        }
        let mut nemo_relay = match extra.remove("nemo_relay") {
            Some(Json::Object(fields)) => fields,
            Some(value) => Map::from_iter([("trajectory_extra".to_string(), value)]),
            None => Map::new(),
        };
        if let Json::Object(correlation_fields) = correlation.to_json() {
            nemo_relay.extend(correlation_fields);
        }
        extra.insert("nemo_relay".to_string(), Json::Object(nemo_relay));
        object.insert("extra".to_string(), Json::Object(extra));
    }
    let payload = if output_options.compact {
        serde_json::to_vec(&value)?
    } else {
        serde_json::to_vec_pretty(&value)?
    };
    Ok(PendingAtifWrite {
        agent_uuid,
        session_id,
        filename,
        local_root,
        local_path,
        payload,
    })
}

// Remove requests after building the trajectory. Matching and codecs still use full requests.
#[doc(hidden)]
pub fn omit_atif_llm_requests(trajectory: &mut crate::atif::AtifTrajectory) {
    for step in &mut trajectory.steps {
        if let Some(Json::Object(extra)) = &mut step.extra {
            extra.remove("llm_request");
        }
    }
    if let Some(children) = &mut trajectory.subagent_trajectories {
        for child in children {
            omit_atif_llm_requests(child);
        }
    }
}

#[doc(hidden)]
pub fn write_atif(
    write: &PendingAtifWrite,
    storage: &[Arc<AtifRemoteStorage>],
    targets: &[SinkLabel],
) -> Vec<(SinkLabel, std::io::Result<()>)> {
    let mut results = targets
        .iter()
        .map(|label| {
            let result = match label {
                SinkLabel::Local => match (&write.local_root, &write.local_path) {
                    (Some(root), Some(path)) => write_atif_local(root, path, &write.payload),
                    _ => Err(std::io::Error::other(
                        "ATIF local destination has no output path",
                    )),
                },
                SinkLabel::Remote(index) => write_atif_remote(storage, *index, write),
            };
            (label.clone(), result)
        })
        .collect::<Vec<_>>();
    if !targets.is_empty()
        && targets
            .iter()
            .all(|label| matches!(label, SinkLabel::Remote(_)))
        && results.iter().all(|(_, result)| result.is_err())
    {
        let fallback = match (&write.local_root, &write.local_path) {
            (Some(root), Some(path)) => write_atif_local(root, path, &write.payload),
            _ => Err(std::io::Error::other(
                "ATIF local fallback has no output path",
            )),
        };
        results.push((SinkLabel::Local, fallback));
    }
    results
}

#[doc(hidden)]
pub fn write_atif_local(root: &Path, path: &Path, payload: &[u8]) -> std::io::Result<()> {
    atomic_private_write(root, path, payload)
}

#[doc(hidden)]
pub fn write_atif_remote(
    storage: &[Arc<AtifRemoteStorage>],
    index: usize,
    write: &PendingAtifWrite,
) -> std::io::Result<()> {
    let sink = storage
        .get(index)
        .ok_or_else(|| std::io::Error::other(format!("ATIF storage[{index}] is not registered")))?;
    sink.put(&write.filename, &write.session_id, &write.payload)
}

#[doc(hidden)]
pub fn event_observation_key(event: &Event) -> String {
    format!(
        "{}:{}:{:?}",
        event.kind(),
        event.uuid(),
        event.scope_category()
    )
}

#[doc(hidden)]
pub fn is_top_level_trajectory_start(
    event: &Event,
    host: &dyn crate::host::ObservabilityHost,
) -> bool {
    if event.scope_category() != Some(ScopeCategory::Start) {
        return false;
    }
    let is_agent_scope = event.scope_type() == Some(ScopeType::Agent);
    let is_turn_scope = event.scope_type() == Some(ScopeType::Custom)
        && event
            .metadata()
            .and_then(|metadata| metadata.get("nemo_relay_scope_role"))
            .and_then(Json::as_str)
            == Some("turn");
    if !is_agent_scope && !is_turn_scope {
        return false;
    }
    let Some(parent_uuid) = event.parent_uuid() else {
        return false;
    };
    host.is_trajectory_parent(parent_uuid)
}

#[doc(hidden)]
pub fn build_otel_config(
    index: usize,
    section: OpenTelemetryEndpointConfig,
    plaintext: &PlaintextPolicy,
) -> PluginResult<CoreOpenTelemetryConfig> {
    if section.endpoint.trim().is_empty() {
        return Err(PluginError::InvalidConfig(
            "OpenTelemetry endpoint must be a nonblank string".to_string(),
        ));
    }
    crate::otel::validate_trace_endpoint(&section.endpoint, plaintext)
        .map_err(|error| PluginError::InvalidConfig(error.to_string()))?;
    let transport = match section.transport.as_str() {
        "http_binary" => OtlpTransport::HttpBinary,
        "grpc" => OtlpTransport::Grpc,
        other => {
            return Err(PluginError::InvalidConfig(format!(
                "OpenTelemetry transport must be 'http_binary' or 'grpc', got {other:?}"
            )));
        }
    };
    validate_otel_header_env(index, &section)?;
    crate::header_file::validate_header_files(
        &section.headers,
        &section.header_env,
        &section.header_file,
    )
    .map_err(|error| {
        PluginError::InvalidConfig(format!("OpenTelemetry endpoints[{index}] {error}"))
    })?;
    validate_otel_batch_config(index, &section)?;
    let mut config = CoreOpenTelemetryConfig::new(section.otel_type, section.endpoint)
        .with_transport(transport)
        .with_plaintext_policy(plaintext.clone())
        .with_timeout(Duration::from_millis(section.timeout_millis))
        .with_instrumentation_scope(section.instrumentation_scope)
        .with_mark_projection(section.mark_projection)
        .with_mark_exclude_names(section.mark_exclude_names)
        .with_attribute_mappings(section.attribute_mappings)
        .with_promote_metadata_prefixes(section.promote_metadata_prefixes)
        .with_promote_resource_metadata_prefixes(section.promote_resource_metadata_prefixes);
    if let Some(tls) = section.tls {
        config = config.with_tls(tls);
    }
    if section.service_name != default_otel_service_name() {
        config = config.with_service_name(section.service_name);
    }
    if let Some(max_queue_size) = section.max_queue_size {
        config = config.with_max_queue_size(max_queue_size);
    }
    if let Some(max_export_batch_size) = section.max_export_batch_size {
        config = config.with_max_export_batch_size(max_export_batch_size);
    }
    if let Some(scheduled_delay_millis) = section.scheduled_delay_millis {
        config = config.with_scheduled_delay(Duration::from_millis(scheduled_delay_millis));
    }
    if let Some(completed_span_context_ttl_millis) = section.completed_span_context_ttl_millis {
        config = config.with_completed_span_context_ttl(Duration::from_millis(
            completed_span_context_ttl_millis,
        ));
    }
    if let Some(namespace) = section.service_namespace {
        config = config.with_service_namespace(namespace);
    }
    if let Some(version) = section.service_version {
        config = config.with_service_version(version);
    }
    for (key, value) in section.headers {
        config = config.with_header(key, value);
    }
    config = apply_otel_environment_headers(config, index, section.header_env)?;
    for (key, path) in section.header_file {
        config = config.with_header_file(key, path);
    }
    for (key, value) in section.resource_attributes {
        config = config.with_resource_attribute(key, value);
    }
    Ok(config)
}

#[doc(hidden)]
pub fn build_otel_file_config(
    index: usize,
    section: OpenTelemetryFileSinkConfig,
) -> PluginResult<CoreOpenTelemetryFileSinkConfig> {
    if otlp_file_sink_directory_is_blank(&section.output_directory) {
        return Err(PluginError::InvalidConfig(format!(
            "OpenTelemetry file_sinks[{index}].output_directory must be a nonblank path"
        )));
    }
    let mode = OtlpFileSinkMode::parse(&section.mode).ok_or_else(|| {
        PluginError::InvalidConfig(format!(
            "OpenTelemetry file_sinks[{index}].mode must be 'append' or 'overwrite', got {:?}",
            section.mode
        ))
    })?;
    validate_otel_file_sink_batch_config(index, &section).map_err(|(_, error)| error)?;
    let filename = match section.filename {
        Some(filename) => {
            validate_otel_file_sink_filename(index, &filename)?;
            filename
        }
        None => default_otlp_file_sink_filename(section.format),
    };

    let settings = OtlpFileSinkSettings {
        output_directory: section.output_directory,
        filename,
        format: section.format,
        mode,
    };
    let mut config = CoreOpenTelemetryFileSinkConfig::new(section.otel_type, settings)
        .with_instrumentation_scope(section.instrumentation_scope)
        .with_mark_projection(section.mark_projection)
        .with_mark_exclude_names(section.mark_exclude_names)
        .with_attribute_mappings(section.attribute_mappings)
        .with_promote_metadata_prefixes(section.promote_metadata_prefixes)
        .with_promote_resource_metadata_prefixes(section.promote_resource_metadata_prefixes);
    if section.service_name != default_otel_service_name() {
        config = config.with_service_name(section.service_name);
    }
    if let Some(max_queue_size) = section.max_queue_size {
        config = config.with_max_queue_size(max_queue_size);
    }
    if let Some(max_export_batch_size) = section.max_export_batch_size {
        config = config.with_max_export_batch_size(max_export_batch_size);
    }
    if let Some(scheduled_delay_millis) = section.scheduled_delay_millis {
        config = config.with_scheduled_delay(Duration::from_millis(scheduled_delay_millis));
    }
    if let Some(completed_span_context_ttl_millis) = section.completed_span_context_ttl_millis {
        config = config.with_completed_span_context_ttl(Duration::from_millis(
            completed_span_context_ttl_millis,
        ));
    }
    if let Some(namespace) = section.service_namespace {
        config = config.with_service_namespace(namespace);
    }
    if let Some(version) = section.service_version {
        config = config.with_service_version(version);
    }
    for (key, value) in section.resource_attributes {
        config = config.with_resource_attribute(key, value);
    }
    Ok(config)
}

/// Rejects a filename that would escape `output_directory`.
///
/// The exporter confines its writes as well, but a path component here is a
/// configuration mistake worth naming rather than an I/O error at export time.
pub fn validate_otel_file_sink_filename(index: usize, filename: &str) -> PluginResult<()> {
    // One validator for every surface: a filename the bindings accept through
    // `OtlpFileSinkSettings::from_parts` must reach the same file here.
    validate_otlp_file_sink_filename(filename).map_err(|message| {
        PluginError::InvalidConfig(format!(
            "OpenTelemetry file_sinks[{index}].filename {message}"
        ))
    })
}

/// Returns the offending field alongside the error, so a static diagnostic can
/// name the setting that failed rather than always naming `max_queue_size`.
pub fn validate_otel_file_sink_batch_config(
    index: usize,
    section: &OpenTelemetryFileSinkConfig,
) -> std::result::Result<(), (&'static str, PluginError)> {
    for (field, value) in [
        (
            "max_queue_size",
            section.max_queue_size.map(|value| value as u64),
        ),
        (
            "max_export_batch_size",
            section.max_export_batch_size.map(|value| value as u64),
        ),
        ("scheduled_delay_millis", section.scheduled_delay_millis),
        (
            "completed_span_context_ttl_millis",
            section.completed_span_context_ttl_millis,
        ),
    ] {
        if value == Some(0) {
            return Err((
                field,
                PluginError::InvalidConfig(format!(
                    "OpenTelemetry file_sinks[{index}].{field} must be greater than 0"
                )),
            ));
        }
    }
    if matches!(
        (section.max_export_batch_size, section.max_queue_size),
        (Some(batch), Some(queue)) if batch > queue
    ) {
        return Err((
            "max_export_batch_size",
            PluginError::InvalidConfig(format!(
                "OpenTelemetry file_sinks[{index}].max_export_batch_size must be less than or equal to max_queue_size"
            )),
        ));
    }
    Ok(())
}

#[doc(hidden)]
pub fn validate_otel_batch_config(
    index: usize,
    section: &OpenTelemetryEndpointConfig,
) -> PluginResult<()> {
    for (field, value) in [
        ("max_queue_size", section.max_queue_size),
        ("max_export_batch_size", section.max_export_batch_size),
    ] {
        if value == Some(0) {
            return Err(PluginError::InvalidConfig(format!(
                "OpenTelemetry endpoints[{index}].{field} must be greater than 0"
            )));
        }
    }
    if section.scheduled_delay_millis == Some(0) {
        return Err(PluginError::InvalidConfig(format!(
            "OpenTelemetry endpoints[{index}].scheduled_delay_millis must be greater than 0"
        )));
    }
    if section.completed_span_context_ttl_millis == Some(0) {
        return Err(PluginError::InvalidConfig(format!(
            "OpenTelemetry endpoints[{index}].completed_span_context_ttl_millis must be greater than 0"
        )));
    }
    if matches!(
        (section.max_export_batch_size, section.max_queue_size),
        (Some(batch), Some(queue)) if batch > queue
    ) {
        return Err(PluginError::InvalidConfig(format!(
            "OpenTelemetry endpoints[{index}].max_export_batch_size must be less than or equal to max_queue_size"
        )));
    }
    Ok(())
}

#[doc(hidden)]
pub fn validate_otel_header_env(
    index: usize,
    section: &OpenTelemetryEndpointConfig,
) -> PluginResult<()> {
    for (header, variable) in &section.header_env {
        if variable.trim().is_empty() || variable.trim() != variable {
            return Err(PluginError::InvalidConfig(format!(
                "OpenTelemetry endpoints[{index}].header_env.{header} must name a nonblank environment variable without surrounding whitespace"
            )));
        }
        if section
            .headers
            .keys()
            .any(|configured| configured.eq_ignore_ascii_case(header))
        {
            return Err(PluginError::InvalidConfig(format!(
                "OpenTelemetry endpoints[{index}] header {header:?} cannot appear in both headers and header_env"
            )));
        }
    }
    Ok(())
}

#[doc(hidden)]
pub fn apply_otel_environment_headers(
    mut config: CoreOpenTelemetryConfig,
    index: usize,
    header_env: HashMap<String, String>,
) -> PluginResult<CoreOpenTelemetryConfig> {
    for (key, variable) in header_env {
        let value = std::env::var(&variable).map_err(|_| {
            PluginError::InvalidConfig(format!(
                "OpenTelemetry endpoints[{index}].header_env.{key} could not read environment variable {variable:?}"
            ))
        })?;
        if value.trim().is_empty() || value.trim() != value {
            return Err(PluginError::InvalidConfig(format!(
                "OpenTelemetry endpoints[{index}].header_env.{key} references a blank or padded environment variable {variable:?}"
            )));
        }
        config = config.with_header(key, value);
    }
    Ok(config)
}

#[doc(hidden)]
pub fn parse_observability_config(
    plugin_config: &Map<String, Json>,
) -> PluginResult<ObservabilityConfig> {
    serde_json::from_value(Json::Object(plugin_config.clone())).map_err(|err| {
        PluginError::InvalidConfig(format!("invalid observability plugin config: {err}"))
    })
}

#[doc(hidden)]
pub fn validate_observability_plaintext_destinations(
    plugin_configuration: &Map<String, Json>,
) -> Vec<ConfigDiagnostic> {
    // Structural validation already reports malformed configuration and host lists.
    let Ok(configuration) = parse_observability_config(plugin_configuration) else {
        return Vec::new();
    };
    let Ok(plaintext) = PlaintextPolicy::from_hosts(
        configuration
            .insecure_http_hosts
            .as_deref()
            .unwrap_or_default(),
    ) else {
        return Vec::new();
    };
    if configuration.version != 4 {
        return Vec::new();
    }
    let mut diagnostics = Vec::new();
    if let Some(section) = configuration
        .atof
        .as_ref()
        .filter(|section| section.enabled)
    {
        for (index, sink) in section.sinks.iter().enumerate() {
            let AtofSinkSectionConfig::Stream(endpoint) = sink else {
                continue;
            };
            if !crate::header_file::has_configured_headers(
                &endpoint.headers,
                &endpoint.header_env,
                &endpoint.header_file,
            ) {
                continue;
            }
            let validation = match AtofEndpointTransport::parse(&endpoint.transport) {
                Some(AtofEndpointTransport::Websocket) => {
                    crate::header_file::validate_header_websocket_endpoint(
                        &endpoint.url,
                        &plaintext,
                    )
                }
                Some(AtofEndpointTransport::HttpPost | AtofEndpointTransport::Ndjson) => {
                    crate::header_file::validate_header_http_endpoint(&endpoint.url, &plaintext)
                }
                None => continue,
            };
            push_plaintext_preflight_diagnostic(
                &mut diagnostics,
                "atof",
                format!("sinks[{index}].url"),
                validation,
            );
        }
    }
    if let Some(section) = configuration
        .atif
        .as_ref()
        .filter(|section| section.enabled)
    {
        for (index, storage) in section.storage.iter().enumerate() {
            let AtifStorageConfig::Http(endpoint) = storage else {
                continue;
            };
            if crate::header_file::has_configured_headers(
                &endpoint.headers,
                &endpoint.header_env,
                &endpoint.header_file,
            ) {
                push_plaintext_preflight_diagnostic(
                    &mut diagnostics,
                    "atif",
                    format!("storage[{index}].endpoint"),
                    crate::header_file::validate_header_http_endpoint(
                        &endpoint.endpoint,
                        &plaintext,
                    ),
                );
            }
        }
    }
    validate_opentelemetry_plaintext_destinations(&mut diagnostics, &configuration, &plaintext);
    diagnostics
}

#[doc(hidden)]
pub fn validate_opentelemetry_plaintext_destinations(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    configuration: &ObservabilityConfig,
    plaintext: &PlaintextPolicy,
) {
    if otel_sdk_disabled()
        || configuration
            .opentelemetry
            .as_ref()
            .is_some_and(|section| !section.enabled)
    {
        return;
    }
    if let Some(signals) = automatic_otlp_signals() {
        validate_automatic_plaintext_destinations(diagnostics, signals, plaintext);
    }
    let Some(section) = &configuration.opentelemetry else {
        return;
    };
    for (index, endpoint) in section.endpoints.iter().enumerate() {
        push_plaintext_preflight_diagnostic(
            diagnostics,
            "opentelemetry.traces",
            format!("endpoints[{index}].endpoint"),
            crate::header_file::validate_otlp_transport(&endpoint.endpoint, plaintext, "trace"),
        );
    }
    for (signal, enabled, explicit) in [
        (
            "logs",
            section.logs.as_ref().is_some_and(|section| section.enabled),
            section
                .logs
                .as_ref()
                .and_then(|section| section.endpoints.as_ref()),
        ),
        (
            "metrics",
            section
                .metrics
                .as_ref()
                .is_some_and(|section| section.enabled),
            section
                .metrics
                .as_ref()
                .and_then(|section| section.endpoints.as_ref()),
        ),
    ] {
        if !enabled {
            continue;
        }
        // Existing structural validation reports endpoint-resolution failures.
        let Ok(resolution) = resolve_signal_endpoints(signal, explicit, &section.endpoints) else {
            continue;
        };
        for endpoint in resolution.endpoints {
            let OpenTelemetryResource::Active(configuration) = endpoint.value else {
                continue;
            };
            if crate::header_file::has_configured_headers(
                &configuration.headers,
                &configuration.header_env,
                &configuration.header_file,
            ) {
                push_plaintext_preflight_diagnostic(
                    diagnostics,
                    &format!("opentelemetry.{signal}"),
                    format!("endpoints[{}].endpoint", endpoint.index),
                    crate::header_file::validate_header_http_endpoint(
                        &configuration.endpoint,
                        plaintext,
                    ),
                );
            }
        }
    }
}

#[doc(hidden)]
pub fn validate_automatic_plaintext_destinations(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    signals: AutomaticOtlpSignals,
    plaintext: &PlaintextPolicy,
) {
    for (signal, enabled, variable_prefix, exporter_variable) in [
        ("trace", signals.traces, "TRACES", "OTEL_TRACES_EXPORTER"),
        ("log", signals.logs, "LOGS", "OTEL_LOGS_EXPORTER"),
        (
            "metric",
            signals.metrics,
            "METRICS",
            "OTEL_METRICS_EXPORTER",
        ),
    ] {
        if !enabled || !environment_signal_enabled(exporter_variable) {
            continue;
        }
        let endpoint_variable = format!("OTEL_EXPORTER_OTLP_{variable_prefix}_ENDPOINT");
        let validation = crate::otel_signal::automatic_signal_endpoint(&endpoint_variable)
            .map_err(|error| error.to_string())
            .and_then(|endpoint| match endpoint {
                Some(endpoint) => {
                    crate::header_file::validate_otlp_transport(&endpoint, plaintext, signal)
                }
                None => Ok(()),
            });
        push_plaintext_preflight_diagnostic(
            diagnostics,
            &format!("opentelemetry.automatic.{signal}s"),
            "endpoints[0].endpoint".to_string(),
            validation,
        );
    }
}

#[doc(hidden)]
pub fn push_plaintext_preflight_diagnostic(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    component: &str,
    field: String,
    validation: std::result::Result<(), String>,
) {
    if let Err(message) = validation {
        diagnostics.push(ConfigDiagnostic {
            level: DiagnosticLevel::Error,
            code: "observability.unsafe_plaintext_destination".to_string(),
            component: Some(component.to_string()),
            message: format!("{component}.{field}: {message}"),
            field: Some(field),
        });
    }
}

#[doc(hidden)]
pub fn validate_observability_plugin_config(
    plugin_config: &Map<String, Json>,
) -> Vec<ConfigDiagnostic> {
    validate_observability_plugin_config_with_policy(plugin_config, None)
}

#[doc(hidden)]
pub fn validate_observability_plugin_config_with_policy(
    plugin_config: &Map<String, Json>,
    policy: Option<&ConfigPolicy>,
) -> Vec<ConfigDiagnostic> {
    let mut config = match parse_observability_config(plugin_config) {
        Ok(config) => config,
        Err(err) => {
            return vec![ConfigDiagnostic {
                level: DiagnosticLevel::Error,
                code: "observability.invalid_plugin_config".to_string(),
                component: Some(OBSERVABILITY_PLUGIN_KIND.to_string()),
                field: None,
                message: err.to_string(),
            }];
        }
    };
    if let Some(policy) = policy {
        config.policy = apply_global_config_policy(config.policy, policy);
    }

    let mut diagnostics = vec![];
    validate_top_level_observability_fields(&mut diagnostics, &config.policy, plugin_config);
    validate_version(&mut diagnostics, &config.policy, config.version);
    validate_policy_fields(&mut diagnostics, &config.policy, plugin_config);
    validate_observability_section_fields(&mut diagnostics, &config.policy, plugin_config);
    validate_observability_section_values(&mut diagnostics, &config);

    diagnostics
}

#[doc(hidden)]
pub fn validate_top_level_observability_fields(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    plugin_config: &Map<String, Json>,
) {
    validate_unknown_fields(
        diagnostics,
        policy,
        Some(OBSERVABILITY_PLUGIN_KIND.to_string()),
        plugin_config,
        &[
            "version",
            "atof",
            "atif",
            "opentelemetry",
            "openinference",
            "policy",
            "enable_full_payloads",
            "insecure_http_hosts",
        ],
    );
    if plugin_config.contains_key("openinference") {
        push_policy_diag(
            diagnostics,
            UnsupportedBehavior::Error,
            "observability.legacy_openinference_section",
            Some(OBSERVABILITY_PLUGIN_KIND.to_string()),
            Some("openinference".to_string()),
            "the standalone OpenInference section was removed in observability config version 3; configure an opentelemetry endpoint with type = \"openinference\"".to_string(),
        );
    }
}

#[doc(hidden)]
pub fn validate_observability_section_fields(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    plugin_config: &Map<String, Json>,
) {
    validate_section_fields(
        diagnostics,
        policy,
        plugin_config,
        "atof",
        &["enabled", "sinks"],
    );
    if let Some(atof) = plugin_config.get("atof").and_then(Json::as_object) {
        for legacy_field in ["output_directory", "filename", "mode", "endpoints"] {
            if atof.contains_key(legacy_field) {
                push_policy_diag(
                    diagnostics,
                    UnsupportedBehavior::Error,
                    "observability.legacy_atof_field",
                    Some("atof".to_string()),
                    Some(legacy_field.to_string()),
                    format!(
                        "ATOF {legacy_field} was removed in observability config version 2; configure typed ATOF sinks instead"
                    ),
                );
            }
        }
    }
    validate_section_fields(
        diagnostics,
        policy,
        plugin_config,
        "atif",
        &[
            "enabled",
            "agent_name",
            "agent_version",
            "model_name",
            "tool_definitions",
            "extra",
            "output_directory",
            "filename_template",
            "storage",
            "include_observed_events",
            "include_llm_requests",
        ],
    );
    validate_section_fields(
        diagnostics,
        policy,
        plugin_config,
        "opentelemetry",
        &[
            "enabled",
            "traces",
            "endpoints",
            "file_sinks",
            "logs",
            "metrics",
            "mark_projection",
            "mark_exclude_names",
            "attribute_mappings",
            "promote_metadata_prefixes",
            "promote_resource_metadata_prefixes",
            "transport",
            "endpoint",
            "headers",
            "header_file",
            "resource_attributes",
            "service_name",
            "service_namespace",
            "service_version",
            "instrumentation_scope",
            "timeout_millis",
        ],
    );
    if let Some(opentelemetry) = plugin_config.get("opentelemetry").and_then(Json::as_object) {
        validate_opentelemetry_endpoint_fields(diagnostics, policy, opentelemetry);
        validate_opentelemetry_file_sink_fields(diagnostics, policy, opentelemetry);
        validate_opentelemetry_signal_fields(diagnostics, policy, opentelemetry, "logs");
        validate_opentelemetry_signal_fields(diagnostics, policy, opentelemetry, "metrics");
        for legacy_field in [
            "mark_projection",
            "mark_exclude_names",
            "attribute_mappings",
            "promote_metadata_prefixes",
            "promote_resource_metadata_prefixes",
            "transport",
            "endpoint",
            "headers",
            "header_file",
            "resource_attributes",
            "service_name",
            "service_namespace",
            "service_version",
            "instrumentation_scope",
            "timeout_millis",
        ] {
            if opentelemetry.contains_key(legacy_field) {
                push_policy_diag(
                    diagnostics,
                    UnsupportedBehavior::Error,
                    "observability.legacy_opentelemetry_field",
                    Some("opentelemetry".to_string()),
                    Some(legacy_field.to_string()),
                    format!(
                        "OpenTelemetry {legacy_field} moved into each typed endpoint in observability config version 3"
                    ),
                );
            }
        }
    }
}

#[doc(hidden)]
pub fn validate_opentelemetry_signal_fields(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    opentelemetry: &Map<String, Json>,
    signal: &str,
) {
    pub const COMMON_ENDPOINT_FIELDS: &[&str] = &[
        "endpoint",
        "tls",
        "transport",
        "headers",
        "header_env",
        "header_file",
        "resource_attributes",
        "promote_resource_metadata_prefixes",
        "service_name",
        "service_namespace",
        "service_version",
        "instrumentation_scope",
        "timeout_millis",
    ];
    let section_fields = match signal {
        "logs" => &[
            "enabled",
            "endpoints",
            "minimum_severity",
            "max_queue_size",
            "max_export_batch_size",
            "scheduled_delay_millis",
            "completed_span_context_ttl_millis",
        ][..],
        "metrics" => &[
            "enabled",
            "endpoints",
            "export_interval_millis",
            "temporality",
            "max_instruments",
            "cardinality_limit",
        ][..],
        _ => return,
    };
    let Some(section) = opentelemetry.get(signal).and_then(Json::as_object) else {
        return;
    };
    validate_unknown_fields(
        diagnostics,
        policy,
        Some(format!("opentelemetry.{signal}")),
        section,
        section_fields,
    );
    let Some(endpoints) = section.get("endpoints").and_then(Json::as_array) else {
        return;
    };
    for (index, endpoint) in endpoints.iter().enumerate() {
        let Some(endpoint) = endpoint.as_object() else {
            continue;
        };
        validate_unknown_fields(
            diagnostics,
            policy,
            Some(format!("opentelemetry.{signal}")),
            endpoint,
            COMMON_ENDPOINT_FIELDS,
        );
        if endpoint.contains_key("type") {
            push_policy_diag(
                diagnostics,
                UnsupportedBehavior::Error,
                "observability.unsupported_value",
                Some(format!("opentelemetry.{signal}")),
                Some(format!("endpoints[{index}].type")),
                format!("OpenTelemetry {signal} endpoints do not use trace projection types"),
            );
        }
    }
}

#[doc(hidden)]
pub fn validate_opentelemetry_endpoint_fields(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    opentelemetry: &Map<String, Json>,
) {
    pub const ALLOWED: &[&str] = &[
        "type",
        "endpoint",
        "tls",
        "mark_projection",
        "mark_exclude_names",
        "attribute_mappings",
        "promote_metadata_prefixes",
        "promote_resource_metadata_prefixes",
        "transport",
        "headers",
        "header_env",
        "header_file",
        "resource_attributes",
        "service_name",
        "service_namespace",
        "service_version",
        "instrumentation_scope",
        "timeout_millis",
        "max_queue_size",
        "max_export_batch_size",
        "scheduled_delay_millis",
        "completed_span_context_ttl_millis",
    ];
    pub const REMOVED: &[&str] = &["semantic_selector", "capture_content"];
    let Some(endpoints) = opentelemetry
        .get("traces")
        .or_else(|| opentelemetry.get("endpoints"))
        .and_then(Json::as_array)
    else {
        return;
    };
    for (index, endpoint) in endpoints.iter().enumerate() {
        let Some(endpoint) = endpoint.as_object() else {
            continue;
        };
        for field in endpoint
            .keys()
            .filter(|field| !ALLOWED.contains(&field.as_str()))
        {
            let behavior = if REMOVED.contains(&field.as_str()) {
                UnsupportedBehavior::Error
            } else {
                policy.unknown_field
            };
            push_policy_diag(
                diagnostics,
                behavior,
                if REMOVED.contains(&field.as_str()) {
                    "observability.legacy_opentelemetry_field"
                } else {
                    "observability.unknown_field"
                },
                Some("opentelemetry".to_string()),
                Some(format!("endpoints[{index}].{field}")),
                format!("unknown OpenTelemetry endpoint field {field:?}"),
            );
        }
    }
}

/// Reports unknown keys inside each `file_sinks` entry.
///
/// A file sink drops the endpoint-only settings, so its own list is checked
/// rather than reusing the endpoint one: `endpoint` or `headers` on a file sink
/// is a mistake worth naming.
pub fn validate_opentelemetry_file_sink_fields(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    opentelemetry: &Map<String, Json>,
) {
    pub const ALLOWED: &[&str] = &[
        "type",
        "output_directory",
        "filename",
        "format",
        "mode",
        "mark_projection",
        "mark_exclude_names",
        "attribute_mappings",
        "promote_metadata_prefixes",
        "promote_resource_metadata_prefixes",
        "resource_attributes",
        "service_name",
        "service_namespace",
        "service_version",
        "instrumentation_scope",
        "max_queue_size",
        "max_export_batch_size",
        "scheduled_delay_millis",
        "completed_span_context_ttl_millis",
    ];
    let Some(file_sinks) = opentelemetry.get("file_sinks").and_then(Json::as_array) else {
        return;
    };
    for (index, file_sink) in file_sinks.iter().enumerate() {
        let Some(file_sink) = file_sink.as_object() else {
            continue;
        };
        for field in file_sink
            .keys()
            .filter(|field| !ALLOWED.contains(&field.as_str()))
        {
            push_policy_diag(
                diagnostics,
                policy.unknown_field,
                "observability.unknown_field",
                Some("opentelemetry".to_string()),
                Some(format!("file_sinks[{index}].{field}")),
                format!("unknown OpenTelemetry file sink field {field:?}"),
            );
        }
    }
}

#[doc(hidden)]
pub fn validate_observability_section_values(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    config: &ObservabilityConfig,
) {
    if let Err(message) = crate::header_file::validate_insecure_http_hosts(
        config.insecure_http_hosts.as_deref().unwrap_or_default(),
    ) {
        push_policy_diag(
            diagnostics,
            UnsupportedBehavior::Error,
            "observability.invalid_insecure_http_hosts",
            Some(OBSERVABILITY_PLUGIN_KIND.to_string()),
            Some("insecure_http_hosts".to_string()),
            message,
        );
    }
    if let Some(section) = &config.atof {
        validate_atof_section(diagnostics, &config.policy, section);
    }
    if let Some(section) = &config.atif {
        validate_atif_section(diagnostics, &config.policy, section);
    }
    if let Some(section) = &config.opentelemetry {
        validate_opentelemetry_section(diagnostics, &config.policy, section);
    }
}

#[doc(hidden)]
pub fn validate_atof_section(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    section: &AtofSectionConfig,
) {
    validate_atof_values(diagnostics, policy, section);
}

#[doc(hidden)]
pub fn validate_atif_section(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    section: &AtifSectionConfig,
) {
    validate_atif_values(diagnostics, policy, section);
    validate_atif_file_export_support(diagnostics, policy, section);
}

#[doc(hidden)]
pub fn validate_atif_file_export_support(
    _diagnostics: &mut Vec<ConfigDiagnostic>,
    _policy: &ConfigPolicy,
    _section: &AtifSectionConfig,
) {
}

/// Reports the file-sink settings that would otherwise fail only at activation.
pub fn validate_opentelemetry_file_sinks(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    section: &OpenTelemetrySectionConfig,
) {
    for (index, file_sink) in section.file_sinks.iter().enumerate() {
        if otlp_file_sink_directory_is_blank(&file_sink.output_directory) {
            push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "observability.unsupported_value",
                Some("opentelemetry".to_string()),
                Some(format!("file_sinks[{index}].output_directory")),
                "OpenTelemetry file sink output_directory must be a nonblank path".to_string(),
            );
        }
        if !matches!(file_sink.mode.as_str(), "append" | "overwrite") {
            push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "observability.unsupported_value",
                Some("opentelemetry".to_string()),
                Some(format!("file_sinks[{index}].mode")),
                format!(
                    "OpenTelemetry file sink mode must be 'append' or 'overwrite', got {:?}",
                    file_sink.mode
                ),
            );
        }
        // Reported here as well as at activation, so a malformed sink surfaces
        // as a configuration diagnostic rather than only as a skipped-sink
        // warning, matching how endpoints are validated.
        if let Some(Err(error)) = file_sink
            .filename
            .as_ref()
            .map(|filename| validate_otel_file_sink_filename(index, filename))
        {
            push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "observability.unsupported_value",
                Some("opentelemetry".to_string()),
                Some(format!("file_sinks[{index}].filename")),
                error.to_string(),
            );
        }
        if let Err((field, error)) = validate_otel_file_sink_batch_config(index, file_sink) {
            push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "observability.unsupported_value",
                Some("opentelemetry".to_string()),
                Some(format!("file_sinks[{index}].{field}")),
                error.to_string(),
            );
        }
        if let Err(error) = validate_attribute_mappings(&file_sink.attribute_mappings) {
            push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "observability.unsupported_value",
                Some("opentelemetry".to_string()),
                Some(format!("file_sinks[{index}].attribute_mappings")),
                error,
            );
        }
        for (field, prefixes) in [
            (
                "promote_metadata_prefixes",
                &file_sink.promote_metadata_prefixes,
            ),
            (
                "promote_resource_metadata_prefixes",
                &file_sink.promote_resource_metadata_prefixes,
            ),
        ] {
            if let Err(error) = validate_metadata_promotion_prefixes(prefixes) {
                push_policy_diag(
                    diagnostics,
                    policy.unsupported_value,
                    "observability.unsupported_value",
                    Some("opentelemetry".to_string()),
                    Some(format!("file_sinks[{index}].{field}")),
                    error,
                );
            }
        }
    }
    // Two sinks on one path fail the whole section at activation, so the same
    // collision is reported statically rather than only once the plugin starts.
    if let Err(error) = validate_distinct_opentelemetry_file_sinks(&section.file_sinks) {
        diagnostics.push(ConfigDiagnostic {
            level: DiagnosticLevel::Error,
            code: "observability.unsafe_otel_destination_collision".to_string(),
            component: Some("opentelemetry".to_string()),
            field: Some("file_sinks".to_string()),
            message: error.to_string(),
        });
    }
}

#[doc(hidden)]
pub fn validate_opentelemetry_section(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    section: &OpenTelemetrySectionConfig,
) {
    let has_enabled_signal = section.logs.as_ref().is_some_and(|signal| signal.enabled)
        || section
            .metrics
            .as_ref()
            .is_some_and(|signal| signal.enabled);
    if section.enabled
        && section.endpoints.is_empty()
        && section.file_sinks.is_empty()
        && !has_enabled_signal
        && automatic_otlp_signals().is_none()
    {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("opentelemetry".to_string()),
            Some("endpoints".to_string()),
            "enabled OpenTelemetry section requires at least one endpoint, one file sink, or an enabled log/metric signal"
                .to_string(),
        );
    }
    validate_opentelemetry_file_sinks(diagnostics, policy, section);
    for (index, endpoint) in section.endpoints.iter().enumerate() {
        if let Some(Err(error)) = endpoint
            .tls
            .as_ref()
            .map(|tls| tls.validate(&endpoint.endpoint))
        {
            push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "observability.unsupported_value",
                Some("opentelemetry".to_string()),
                Some(format!("endpoints[{index}].tls")),
                error.to_string(),
            );
        }
        if endpoint.endpoint.trim().is_empty() {
            push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "observability.unsupported_value",
                Some("opentelemetry".to_string()),
                Some(format!("endpoints[{index}].endpoint")),
                "OpenTelemetry endpoint must be a nonblank string".to_string(),
            );
        }
        if !matches!(endpoint.transport.as_str(), "http_binary" | "grpc") {
            push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "observability.unsupported_value",
                Some("opentelemetry".to_string()),
                Some(format!("endpoints[{index}].transport")),
                "OpenTelemetry endpoint transport must be 'http_binary' or 'grpc'".to_string(),
            );
        }
        if let Err(error) = validate_attribute_mappings(&endpoint.attribute_mappings) {
            push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "observability.unsupported_value",
                Some("opentelemetry".to_string()),
                Some(format!("endpoints[{index}].attribute_mappings")),
                error,
            );
        }
        if let Err(error) =
            validate_metadata_promotion_prefixes(&endpoint.promote_metadata_prefixes)
        {
            push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "observability.unsupported_value",
                Some("opentelemetry".to_string()),
                Some(format!("endpoints[{index}].promote_metadata_prefixes")),
                error,
            );
        }
        if let Err(error) =
            validate_metadata_promotion_prefixes(&endpoint.promote_resource_metadata_prefixes)
        {
            push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "observability.unsupported_value",
                Some("opentelemetry".to_string()),
                Some(format!(
                    "endpoints[{index}].promote_resource_metadata_prefixes"
                )),
                error,
            );
        }
        validate_opentelemetry_batch_config(diagnostics, policy, index, endpoint);
        validate_opentelemetry_headers(diagnostics, policy, index, endpoint);
    }
    for error in opentelemetry_destination_collision_errors(&section.endpoints) {
        diagnostics.push(ConfigDiagnostic {
            level: DiagnosticLevel::Error,
            code: "observability.unsafe_otel_destination_collision".to_string(),
            component: Some("opentelemetry".to_string()),
            field: Some(format!("endpoints[{}].endpoint", error.index)),
            message: error.message,
        });
    }
    if let Some(logs) = &section.logs {
        validate_opentelemetry_log_section(diagnostics, policy, logs, &section.endpoints);
    }
    if let Some(metrics) = &section.metrics {
        validate_opentelemetry_metric_section(diagnostics, policy, metrics, &section.endpoints);
    }
    validate_opentelemetry_feature_support(diagnostics, policy, section);
}

#[doc(hidden)]
pub fn validate_opentelemetry_log_section(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    section: &OpenTelemetryLogSectionConfig,
    traces: &[OpenTelemetryEndpointConfig],
) {
    if section.minimum_severity.parse::<LogSeverity>().is_err() {
        push_otel_signal_diagnostic(
            diagnostics,
            policy,
            "logs",
            "minimum_severity",
            "must be trace, debug, info, warn, warning, or error",
        );
    }
    for (field, is_invalid) in [
        ("max_queue_size", section.max_queue_size == 0),
        (
            "max_export_batch_size",
            section.max_export_batch_size == 0
                || section.max_export_batch_size > section.max_queue_size,
        ),
        (
            "scheduled_delay_millis",
            section.scheduled_delay_millis == 0,
        ),
    ] {
        if is_invalid {
            push_otel_signal_diagnostic(
                diagnostics,
                policy,
                "logs",
                field,
                "must be greater than 0, and the batch size must not exceed the queue size",
            );
        }
    }
    validate_opentelemetry_signal_endpoints(
        diagnostics,
        policy,
        "logs",
        section.enabled,
        section.endpoints.as_ref(),
        traces,
    );
}

#[doc(hidden)]
pub fn validate_opentelemetry_metric_section(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    section: &OpenTelemetryMetricSectionConfig,
    traces: &[OpenTelemetryEndpointConfig],
) {
    if section.temporality.parse::<MetricTemporality>().is_err() {
        push_otel_signal_diagnostic(
            diagnostics,
            policy,
            "metrics",
            "temporality",
            "must be cumulative, delta, or low_memory",
        );
    }
    for (field, is_invalid) in [
        (
            "export_interval_millis",
            section.export_interval_millis == 0,
        ),
        ("max_instruments", section.max_instruments == 0),
        (
            "cardinality_limit",
            section.cardinality_limit == 0 || section.cardinality_limit == usize::MAX,
        ),
    ] {
        if is_invalid {
            push_otel_signal_diagnostic(
                diagnostics,
                policy,
                "metrics",
                field,
                if field == "cardinality_limit" {
                    "must be greater than 0 and less than usize::MAX"
                } else {
                    "must be greater than 0"
                },
            );
        }
    }
    validate_opentelemetry_signal_endpoints(
        diagnostics,
        policy,
        "metrics",
        section.enabled,
        section.endpoints.as_ref(),
        traces,
    );
}

#[doc(hidden)]
pub fn validate_opentelemetry_signal_endpoints(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    signal: &'static str,
    enabled: bool,
    explicit: Option<&Vec<OpenTelemetrySignalEndpointConfig>>,
    traces: &[OpenTelemetryEndpointConfig],
) {
    if let Some(endpoints) = explicit {
        for (index, endpoint) in endpoints.iter().enumerate() {
            validate_opentelemetry_signal_endpoint_values(
                diagnostics,
                policy,
                signal,
                index,
                endpoint,
            );
        }
    }
    // Disabled sections do not require an endpoint, but any explicit nonempty
    // endpoint list must still satisfy the same path and collision contracts as
    // an active section.
    let validate_resolution = enabled || explicit.is_some_and(|endpoints| !endpoints.is_empty());
    if validate_resolution {
        match resolve_signal_endpoints(signal, explicit, traces) {
            Ok(resolution) => {
                for endpoint in resolution.endpoints {
                    let OpenTelemetryResource::Skipped(skipped) = endpoint.value else {
                        continue;
                    };
                    push_skipped_opentelemetry_endpoint_diagnostic(
                        diagnostics,
                        Some(format!("opentelemetry.{signal}")),
                        Some(format!("endpoints[{}]", endpoint.index)),
                        skipped.reason,
                    );
                }
            }
            Err(error) => {
                push_otel_signal_diagnostic(
                    diagnostics,
                    policy,
                    signal,
                    "endpoints",
                    &error.to_string(),
                );
            }
        }
    }
}

#[doc(hidden)]
pub fn validate_opentelemetry_signal_endpoint_values(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    signal: &str,
    index: usize,
    endpoint: &OpenTelemetrySignalEndpointConfig,
) {
    if let Some(Err(error)) = endpoint
        .tls
        .as_ref()
        .map(|tls| tls.validate(&endpoint.endpoint))
    {
        push_otel_signal_diagnostic(
            diagnostics,
            policy,
            signal,
            &format!("endpoints[{index}].tls"),
            &error.to_string(),
        );
    }
    if endpoint.endpoint.trim().is_empty() {
        push_otel_signal_diagnostic(
            diagnostics,
            policy,
            signal,
            &format!("endpoints[{index}].endpoint"),
            "must be a nonblank string",
        );
    }
    if !matches!(endpoint.transport.as_str(), "http_binary" | "grpc") {
        push_otel_signal_diagnostic(
            diagnostics,
            policy,
            signal,
            &format!("endpoints[{index}].transport"),
            "must be 'http_binary' or 'grpc'",
        );
    }
    if let Err(error) =
        validate_metadata_promotion_prefixes(&endpoint.promote_resource_metadata_prefixes)
    {
        push_otel_signal_diagnostic(
            diagnostics,
            policy,
            signal,
            &format!("endpoints[{index}].promote_resource_metadata_prefixes"),
            &error,
        );
    }
    validate_case_insensitive_signal_header_duplicates(
        diagnostics,
        policy,
        signal,
        index,
        "headers",
        endpoint.headers.keys(),
    );
    validate_case_insensitive_signal_header_duplicates(
        diagnostics,
        policy,
        signal,
        index,
        "header_env",
        endpoint.header_env.keys(),
    );
    for (header, value) in &endpoint.headers {
        let field = format!("endpoints[{index}].headers.{header}");
        validate_opentelemetry_header_name(diagnostics, policy, &field, header);
        validate_opentelemetry_header_value(diagnostics, policy, &field, header, value);
    }
    for (header, variable) in &endpoint.header_env {
        let field = format!("endpoints[{index}].header_env.{header}");
        validate_opentelemetry_header_name(diagnostics, policy, &field, header);
        if endpoint
            .headers
            .keys()
            .any(|configured| configured.eq_ignore_ascii_case(header))
        {
            push_otel_signal_diagnostic(
                diagnostics,
                policy,
                signal,
                &field,
                "cannot also appear in headers",
            );
        }
        validate_opentelemetry_header_env(diagnostics, policy, &field, variable);
    }
}

#[doc(hidden)]
pub fn validate_case_insensitive_signal_header_duplicates<'a>(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    signal: &str,
    index: usize,
    map_name: &str,
    headers: impl Iterator<Item = &'a String>,
) {
    let mut normalized = HashSet::new();
    for header in headers {
        if !normalized.insert(header.to_ascii_lowercase()) {
            push_otel_signal_diagnostic(
                diagnostics,
                policy,
                signal,
                &format!("endpoints[{index}].{map_name}.{header}"),
                "contains a duplicate header ignoring ASCII case",
            );
        }
    }
}

#[doc(hidden)]
pub fn push_otel_signal_diagnostic(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    signal: &str,
    field: &str,
    message: &str,
) {
    push_policy_diag(
        diagnostics,
        policy.unsupported_value,
        "observability.unsupported_value",
        Some(format!("opentelemetry.{signal}")),
        Some(field.to_string()),
        format!("OpenTelemetry {signal}.{field} {message}"),
    );
}

#[doc(hidden)]
pub fn validate_opentelemetry_batch_config(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    _policy: &ConfigPolicy,
    index: usize,
    endpoint: &OpenTelemetryEndpointConfig,
) {
    for (field, is_zero) in [
        ("max_queue_size", endpoint.max_queue_size == Some(0)),
        (
            "max_export_batch_size",
            endpoint.max_export_batch_size == Some(0),
        ),
        (
            "scheduled_delay_millis",
            endpoint.scheduled_delay_millis == Some(0),
        ),
        (
            "completed_span_context_ttl_millis",
            endpoint.completed_span_context_ttl_millis == Some(0),
        ),
    ] {
        if is_zero {
            push_skipped_opentelemetry_endpoint_diagnostic(
                diagnostics,
                Some("opentelemetry".to_string()),
                Some(format!("endpoints[{index}].{field}")),
                format!("OpenTelemetry endpoints[{index}].{field} must be greater than 0"),
            );
        }
    }
    if matches!(
        (endpoint.max_export_batch_size, endpoint.max_queue_size),
        (Some(batch), Some(queue)) if batch > queue
    ) {
        push_skipped_opentelemetry_endpoint_diagnostic(
            diagnostics,
            Some("opentelemetry".to_string()),
            Some(format!("endpoints[{index}].max_export_batch_size")),
            format!(
                "OpenTelemetry endpoints[{index}].max_export_batch_size must be less than or equal to max_queue_size"
            ),
        );
    }
}

#[doc(hidden)]
pub fn push_skipped_opentelemetry_endpoint_diagnostic(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    component: Option<String>,
    field: Option<String>,
    message: String,
) {
    diagnostics.push(ConfigDiagnostic {
        level: DiagnosticLevel::Warning,
        code: "observability.invalid_otel_endpoint".to_string(),
        component,
        field,
        message,
    });
}

#[doc(hidden)]
pub struct OpenTelemetryDestinationCollision {
    pub index: usize,
    pub message: String,
}

#[doc(hidden)]
#[derive(Debug, PartialEq, Eq)]
pub enum OpenTelemetryDestinationKey {
    Url {
        scheme: String,
        host: String,
        port: Option<u16>,
        path: String,
        query: Option<String>,
    },
    Raw(String),
}

#[doc(hidden)]
pub struct OpenTelemetryDestination {
    pub key: OpenTelemetryDestinationKey,
    pub display: String,
}

#[doc(hidden)]
pub fn validate_distinct_opentelemetry_destinations(
    endpoints: &[OpenTelemetryEndpointConfig],
) -> PluginResult<()> {
    if let Some(error) = opentelemetry_destination_collision_errors(endpoints)
        .into_iter()
        .next()
    {
        return Err(PluginError::InvalidConfig(error.message));
    }
    Ok(())
}

/// Rejects two file sinks writing the same path.
///
/// Two exporters appending to one file interleave their records; two
/// overwriting it race. Either way the trace that survives is not the one
/// either sink was configured to produce.
pub fn validate_distinct_opentelemetry_file_sinks(
    file_sinks: &[OpenTelemetryFileSinkConfig],
) -> PluginResult<()> {
    let mut seen: HashMap<PathBuf, usize> = HashMap::new();
    for (index, file_sink) in file_sinks.iter().enumerate() {
        // An omitted filename is compared as a marker rather than a generated
        // name: the default carries a timestamp, so generating one per sink
        // would let two defaulting sinks miss each other across a second
        // boundary and still collide at activation.
        let filename = file_sink
            .filename
            .clone()
            .unwrap_or_else(|| format!("<default>.{}", file_sink.format.extension()));
        let path = absolute_otlp_file_sink_directory(&file_sink.output_directory).join(filename);
        if let Some(other_index) = seen.insert(path.clone(), index) {
            return Err(PluginError::InvalidConfig(format!(
                "OpenTelemetry file_sinks[{other_index}] and file_sinks[{index}] write the same path {path:?}; each sink requires its own file"
            )));
        }
    }
    Ok(())
}

#[doc(hidden)]
pub fn opentelemetry_destination_collision_errors(
    endpoints: &[OpenTelemetryEndpointConfig],
) -> Vec<OpenTelemetryDestinationCollision> {
    let mut errors = Vec::new();
    for (index, endpoint) in endpoints.iter().enumerate() {
        for (other_index, other) in endpoints[..index].iter().enumerate() {
            let endpoint_destination = opentelemetry_destination(endpoint);
            let other_destination = opentelemetry_destination(other);
            if endpoint.transport == other.transport
                && endpoint_destination.key == other_destination.key
                && endpoint.otel_type != other.otel_type
            {
                errors.push(OpenTelemetryDestinationCollision {
                    index,
                    message: format!(
                        "OpenTelemetry endpoints[{other_index}] ({}) and endpoints[{index}] ({}) use the same {} destination {:?}; different projection types must use independent destinations",
                        opentelemetry_type_name(other.otel_type),
                        opentelemetry_type_name(endpoint.otel_type),
                        endpoint.transport,
                        endpoint_destination.display,
                    ),
                });
            }
        }
    }
    errors
}

#[doc(hidden)]
pub fn opentelemetry_destination(
    endpoint: &OpenTelemetryEndpointConfig,
) -> OpenTelemetryDestination {
    let configured_endpoint = endpoint.endpoint.trim();
    let effective_endpoint = if endpoint.transport == "http_binary" {
        resolve_http_trace_endpoint(configured_endpoint)
    } else {
        Cow::Borrowed(configured_endpoint)
    };
    canonicalize_opentelemetry_destination(&effective_endpoint)
}

#[doc(hidden)]
pub fn canonicalize_opentelemetry_destination(endpoint: &str) -> OpenTelemetryDestination {
    let Ok(url) = reqwest::Url::parse(endpoint) else {
        return raw_opentelemetry_destination(endpoint);
    };
    if !matches!(url.scheme(), "http" | "https") {
        return raw_opentelemetry_destination(endpoint);
    }
    let Some(url_host) = url.host_str() else {
        return raw_opentelemetry_destination(endpoint);
    };

    let scheme = url.scheme().to_string();
    let host = canonical_opentelemetry_host(url_host);
    let port = url.port_or_known_default();
    let path = normalize_opentelemetry_path(url.path());
    let query = url.query().map(str::to_string);
    let display = format!(
        "{scheme}://{host}{}{path}{}",
        port.map(|port| format!(":{port}")).unwrap_or_default(),
        query
            .as_deref()
            .map(|query| format!("?{query}"))
            .unwrap_or_default(),
    );
    OpenTelemetryDestination {
        key: OpenTelemetryDestinationKey::Url {
            scheme,
            host,
            port,
            path,
            query,
        },
        display,
    }
}

#[doc(hidden)]
pub fn raw_opentelemetry_destination(endpoint: &str) -> OpenTelemetryDestination {
    OpenTelemetryDestination {
        key: OpenTelemetryDestinationKey::Raw(endpoint.to_string()),
        display: endpoint.to_string(),
    }
}

#[doc(hidden)]
pub fn canonical_opentelemetry_host(host: &str) -> String {
    let domain = host.strip_suffix('.').unwrap_or(host);
    let unbracketed = host
        .strip_prefix('[')
        .and_then(|host| host.strip_suffix(']'))
        .unwrap_or(host);
    let is_loopback_domain = domain == "localhost" || domain.ends_with(".localhost");
    let is_loopback_address = unbracketed
        .parse::<IpAddr>()
        .is_ok_and(|address| address.is_loopback());
    if is_loopback_domain || is_loopback_address {
        "<loopback>".to_string()
    } else {
        host.to_string()
    }
}

#[doc(hidden)]
pub fn normalize_opentelemetry_path(path: &str) -> String {
    let mut normalized = String::with_capacity(path.len());
    let mut previous_was_slash = false;
    for character in path.chars() {
        if character == '/' {
            if !previous_was_slash {
                normalized.push(character);
            }
            previous_was_slash = true;
        } else {
            normalized.push(character);
            previous_was_slash = false;
        }
    }
    while normalized.len() > 1 && normalized.ends_with('/') {
        normalized.pop();
    }
    normalized
}

#[doc(hidden)]
pub const fn opentelemetry_type_name(otel_type: OpenTelemetryType) -> &'static str {
    match otel_type {
        OpenTelemetryType::Full => "full",
        OpenTelemetryType::GenAi => "gen_ai",
        OpenTelemetryType::OpenInference => "openinference",
    }
}

#[doc(hidden)]
pub fn validate_opentelemetry_headers(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    index: usize,
    endpoint: &OpenTelemetryEndpointConfig,
) {
    validate_case_insensitive_header_duplicates(
        diagnostics,
        policy,
        index,
        "headers",
        endpoint.headers.keys(),
    );
    validate_case_insensitive_header_duplicates(
        diagnostics,
        policy,
        index,
        "header_env",
        endpoint.header_env.keys(),
    );
    for (header, value) in &endpoint.headers {
        let field = format!("endpoints[{index}].headers.{header}");
        validate_opentelemetry_header_name(diagnostics, policy, &field, header);
        validate_opentelemetry_header_value(diagnostics, policy, &field, header, value);
    }
    for (header, variable) in &endpoint.header_env {
        let field = format!("endpoints[{index}].header_env.{header}");
        validate_opentelemetry_header_name(diagnostics, policy, &field, header);
        if endpoint
            .headers
            .keys()
            .any(|configured| configured.eq_ignore_ascii_case(header))
        {
            push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "observability.unsupported_value",
                Some("opentelemetry".to_string()),
                Some(field.clone()),
                format!(
                    "OpenTelemetry endpoints[{index}] header {header:?} cannot appear in both headers and header_env"
                ),
            );
        }
        validate_opentelemetry_header_env(diagnostics, policy, &field, variable);
    }
}

#[doc(hidden)]
pub fn validate_case_insensitive_header_duplicates<'a>(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    index: usize,
    map_name: &str,
    headers: impl Iterator<Item = &'a String>,
) {
    let mut normalized = HashSet::new();
    for header in headers {
        if !normalized.insert(header.to_ascii_lowercase()) {
            push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "observability.unsupported_value",
                Some("opentelemetry".to_string()),
                Some(format!("endpoints[{index}].{map_name}.{header}")),
                format!(
                    "OpenTelemetry endpoints[{index}].{map_name} contains duplicate header {header:?} ignoring ASCII case"
                ),
            );
        }
    }
}

#[doc(hidden)]
pub fn validate_opentelemetry_header_name(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    field: &str,
    header: &str,
) {
    if header.trim().is_empty()
        || header.trim() != header
        || reqwest::header::HeaderName::from_bytes(header.as_bytes()).is_err()
    {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("opentelemetry".to_string()),
            Some(field.to_string()),
            format!("OpenTelemetry {field} header name {header:?} is invalid"),
        );
    }
}

#[doc(hidden)]
pub fn validate_opentelemetry_header_value(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    field: &str,
    header: &str,
    value: &str,
) {
    if reqwest::header::HeaderValue::from_str(value).is_err() {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("opentelemetry".to_string()),
            Some(field.to_string()),
            format!("OpenTelemetry header {header:?} has an invalid value"),
        );
    }
}

#[doc(hidden)]
pub fn validate_opentelemetry_header_env(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    field: &str,
    variable: &str,
) {
    let trimmed = variable.trim();
    let error = if trimmed.is_empty() {
        Some("must name a non-empty environment variable".to_string())
    } else if trimmed != variable {
        Some(format!(
            "must not have surrounding whitespace; got {variable:?}"
        ))
    } else {
        None
    };
    if let Some(error) = error {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("opentelemetry".to_string()),
            Some(field.to_string()),
            format!("OpenTelemetry {field} {error}"),
        );
    }
}

#[doc(hidden)]
pub fn validate_opentelemetry_feature_support(
    _diagnostics: &mut Vec<ConfigDiagnostic>,
    _policy: &ConfigPolicy,
    _section: &OpenTelemetrySectionConfig,
) {
}

#[doc(hidden)]
pub fn validate_version(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    version: u32,
) {
    if version != 4 {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_config_version",
            Some(OBSERVABILITY_PLUGIN_KIND.to_string()),
            Some("version".to_string()),
            format!("observability config version {version} is unsupported; use version 4"),
        );
    }
}

#[doc(hidden)]
pub fn validate_policy_fields(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    plugin_config: &Map<String, Json>,
) {
    if let Some(policy_json) = plugin_config.get("policy").and_then(Json::as_object) {
        validate_unknown_fields(
            diagnostics,
            policy,
            Some("policy".to_string()),
            policy_json,
            &["unknown_component", "unknown_field", "unsupported_value"],
        );
    }
}

#[doc(hidden)]
pub fn validate_section_fields(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    plugin_config: &Map<String, Json>,
    section: &str,
    known_fields: &[&str],
) {
    if let Some(section_json) = plugin_config.get(section).and_then(Json::as_object) {
        validate_unknown_fields(
            diagnostics,
            policy,
            Some(section.to_string()),
            section_json,
            known_fields,
        );
    }
}

#[doc(hidden)]
pub fn validate_atof_values(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    section: &AtofSectionConfig,
) {
    if section.enabled && section.sinks.is_empty() {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("atof".to_string()),
            Some("sinks".to_string()),
            "ATOF requires at least one configured sink when enabled".to_string(),
        );
    }
    let mut stream_sink_names = HashSet::new();
    for (index, sink) in section.sinks.iter().enumerate() {
        validate_atof_sink(diagnostics, policy, index, sink, &mut stream_sink_names);
    }
}

#[doc(hidden)]
pub fn validate_atof_sink<'a>(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    index: usize,
    sink: &'a AtofSinkSectionConfig,
    stream_sink_names: &mut HashSet<&'a str>,
) {
    match sink {
        AtofSinkSectionConfig::File(file) => {
            if AtofExporterMode::parse(&file.mode).is_none() {
                push_policy_diag(
                    diagnostics,
                    policy.unsupported_value,
                    "observability.unsupported_value",
                    Some("atof".to_string()),
                    Some(format!("sinks[{index}].mode")),
                    format!("ATOF sinks[{index}].mode must be 'append' or 'overwrite'"),
                );
            }
        }
        AtofSinkSectionConfig::Stream(stream) => {
            validate_atof_stream_sink_name(diagnostics, policy, index, stream, stream_sink_names);
            validate_atof_stream_sink_values(diagnostics, policy, index, stream);
        }
    }
}

#[doc(hidden)]
pub fn validate_atof_stream_sink_name<'a>(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    index: usize,
    stream: &'a AtofStreamSinkSectionConfig,
    stream_sink_names: &mut HashSet<&'a str>,
) {
    let Some(name) = stream.name.as_deref() else {
        return;
    };
    let trimmed = name.trim();
    let message = if trimmed.is_empty() {
        Some(format!("ATOF sinks[{index}].name must be non-empty"))
    } else if name != trimmed {
        Some(format!(
            "ATOF sinks[{index}].name must not have leading or trailing whitespace"
        ))
    } else if !stream_sink_names.insert(name) {
        Some(format!("ATOF stream sink name {name:?} must be unique"))
    } else {
        None
    };
    if let Some(message) = message {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("atof".to_string()),
            Some(format!("sinks[{index}].name")),
            message,
        );
    }
}

#[doc(hidden)]
pub fn validate_atof_stream_sink_values(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    index: usize,
    endpoint: &AtofStreamSinkSectionConfig,
) {
    let transport = AtofEndpointTransport::parse(&endpoint.transport);
    if endpoint.url.trim().is_empty() {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("atof".to_string()),
            Some(format!("sinks[{index}].url")),
            format!("ATOF sinks[{index}].url must be non-empty"),
        );
    } else if transport.is_some_and(|transport| !is_valid_atof_stream_url(&endpoint.url, transport))
    {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("atof".to_string()),
            Some(format!("sinks[{index}].url")),
            format!(
                "ATOF sinks[{index}].url must be a valid URL for transport {:?}",
                endpoint.transport
            ),
        );
    }
    if transport.is_none() {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("atof".to_string()),
            Some(format!("sinks[{index}].transport")),
            format!("ATOF sinks[{index}].transport must be 'http_post', 'websocket', or 'ndjson'"),
        );
    }
    if endpoint.timeout_millis == 0 {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("atof".to_string()),
            Some(format!("sinks[{index}].timeout_millis")),
            format!("ATOF sinks[{index}].timeout_millis must be greater than 0"),
        );
    }
    if AtofEndpointFieldNamePolicy::parse(&endpoint.field_name_policy).is_none() {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("atof".to_string()),
            Some(format!("sinks[{index}].field_name_policy")),
            format!("ATOF sinks[{index}].field_name_policy must be 'preserve' or 'replace_dots'"),
        );
    }
    for (header, value) in &endpoint.headers {
        validate_atof_stream_header(
            diagnostics,
            policy,
            &format!("sinks[{index}].headers.{header}"),
            header,
            value,
        );
    }
    for (header, variable) in &endpoint.header_env {
        let field = format!("sinks[{index}].header_env.{header}");
        validate_atof_stream_header_name(diagnostics, policy, &field, header);
        if endpoint
            .headers
            .keys()
            .any(|configured| configured.eq_ignore_ascii_case(header))
        {
            push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "observability.unsupported_value",
                Some("atof".to_string()),
                Some(field.clone()),
                format!(
                    "ATOF sinks[{index}] header {header:?} cannot appear in both headers and header_env"
                ),
            );
        }
        validate_atof_stream_header_env(diagnostics, policy, &field, variable);
    }
}

#[doc(hidden)]
pub fn is_valid_atof_stream_url(url: &str, transport: AtofEndpointTransport) -> bool {
    let Ok(url) = reqwest::Url::parse(url) else {
        return false;
    };
    url.host_str().is_some()
        && match transport {
            AtofEndpointTransport::HttpPost | AtofEndpointTransport::Ndjson => {
                matches!(url.scheme(), "http" | "https")
            }
            AtofEndpointTransport::Websocket => matches!(url.scheme(), "ws" | "wss"),
        }
}

#[doc(hidden)]
pub fn validate_atof_stream_header(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    field: &str,
    header: &str,
    value: &str,
) {
    validate_atof_stream_header_name(diagnostics, policy, field, header);

    if let Err(error) = reqwest::header::HeaderValue::from_str(value) {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("atof".to_string()),
            Some(field.to_string()),
            format!("ATOF {field} value is invalid: {error}"),
        );
    }
}

#[doc(hidden)]
pub fn validate_atof_stream_header_name(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    field: &str,
    header: &str,
) {
    let is_valid = reqwest::header::HeaderName::from_bytes(header.as_bytes()).is_ok();

    if !is_valid {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("atof".to_string()),
            Some(field.to_string()),
            format!("ATOF {field} header name '{header}' is invalid"),
        );
    }
}

#[doc(hidden)]
pub fn validate_atof_stream_header_env(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    field: &str,
    variable: &str,
) {
    let trimmed = variable.trim();
    if trimmed.is_empty() {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("atof".to_string()),
            Some(field.to_string()),
            format!("ATOF {field} must name a non-empty environment variable"),
        );
    } else if trimmed != variable {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("atof".to_string()),
            Some(field.to_string()),
            format!("ATOF {field} must not have surrounding whitespace; got '{variable}'"),
        );
    } else {
        match std::env::var(variable) {
            Ok(value) if value.trim().is_empty() => push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "observability.unsupported_value",
                Some("atof".to_string()),
                Some(field.to_string()),
                format!("ATOF {field} references an environment variable that is blank"),
            ),
            Ok(_) => {}
            Err(error) => push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "observability.unsupported_value",
                Some("atof".to_string()),
                Some(field.to_string()),
                format!("ATOF {field} references an environment variable that is not set: {error}"),
            ),
        }
    }
}

#[doc(hidden)]
pub fn validate_atif_values(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    section: &AtifSectionConfig,
) {
    if let Err(message) = validate_atif_filename_template(&section.filename_template) {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("atif".to_string()),
            Some("filename_template".to_string()),
            message,
        );
    }
    for (index, storage) in section.storage.iter().enumerate() {
        validate_atif_storage_values(diagnostics, policy, index, storage);
    }
}

#[doc(hidden)]
pub fn validate_atif_storage_values(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    index: usize,
    storage: &AtifStorageConfig,
) {
    match storage {
        AtifStorageConfig::Http(http) => {
            validate_atif_http_endpoint(
                diagnostics,
                policy,
                &format!("storage[{index}].endpoint"),
                &http.endpoint,
            );
            if http.timeout_millis == 0 {
                push_policy_diag(
                    diagnostics,
                    policy.unsupported_value,
                    "observability.unsupported_value",
                    Some("atif".to_string()),
                    Some(format!("storage[{index}].timeout_millis")),
                    format!("ATIF storage[{index}].timeout_millis must be positive"),
                );
            }
            for (header, value) in &http.headers {
                validate_atif_http_header(
                    diagnostics,
                    policy,
                    &format!("storage[{index}].headers.{header}"),
                    header,
                    value,
                );
            }
            for (header, var_name) in &http.header_env {
                validate_atif_http_header_name(
                    diagnostics,
                    policy,
                    &format!("storage[{index}].header_env.{header}"),
                    header,
                );
                validate_atif_storage_env_var(
                    diagnostics,
                    policy,
                    &format!("storage[{index}].header_env.{header}"),
                    Some(var_name.as_str()),
                );
            }
        }
        AtifStorageConfig::S3(s3) => {
            if s3.bucket.trim().is_empty() {
                push_policy_diag(
                    diagnostics,
                    policy.unsupported_value,
                    "observability.unsupported_value",
                    Some("atif".to_string()),
                    Some(format!("storage[{index}].bucket")),
                    format!("ATIF storage[{index}].bucket must be non-empty"),
                );
            }
            validate_atif_storage_env_var(
                diagnostics,
                policy,
                &format!("storage[{index}].secret_access_key_var"),
                s3.secret_access_key_var.as_deref(),
            );
            validate_atif_storage_env_var(
                diagnostics,
                policy,
                &format!("storage[{index}].session_token_var"),
                s3.session_token_var.as_deref(),
            );
        }
    }
}

#[doc(hidden)]
pub fn validate_atif_http_header(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    field: &str,
    header: &str,
    _value: &str,
) {
    validate_atif_http_header_name(diagnostics, policy, field, header);
    if let Err(err) = reqwest::header::HeaderValue::from_str(_value) {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("atif".to_string()),
            Some(field.to_string()),
            format!("ATIF {field} value is invalid: {err}"),
        );
    }
}

#[doc(hidden)]
pub fn validate_atif_http_header_name(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    field: &str,
    header: &str,
) {
    let is_valid = reqwest::header::HeaderName::from_bytes(header.as_bytes()).is_ok();

    if !is_valid {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("atif".to_string()),
            Some(field.to_string()),
            format!("ATIF {field} header name '{header}' is invalid"),
        );
    }
}

#[doc(hidden)]
pub fn validate_atif_http_endpoint(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    field: &str,
    endpoint: &str,
) {
    let trimmed = endpoint.trim();
    let mut is_valid = !trimmed.is_empty() && trimmed == endpoint;
    {
        is_valid = is_valid
            && reqwest::Url::parse(endpoint)
                .map(|url| matches!(url.scheme(), "http" | "https") && url.host_str().is_some())
                .unwrap_or(false);
    }

    if !is_valid {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("atif".to_string()),
            Some(field.to_string()),
            format!("ATIF {field} must be a valid http:// or https:// URL"),
        );
    }
}

#[doc(hidden)]
pub fn validate_atif_storage_env_var(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    field: &str,
    var_name: Option<&str>,
) {
    let Some(var_name) = var_name else {
        return;
    };
    let trimmed = var_name.trim();
    if trimmed.is_empty() {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("atif".to_string()),
            Some(field.to_string()),
            format!("ATIF {field} must be the name of an environment variable, not empty"),
        );
        return;
    }
    if trimmed != var_name {
        push_policy_diag(
            diagnostics,
            policy.unsupported_value,
            "observability.unsupported_value",
            Some("atif".to_string()),
            Some(field.to_string()),
            format!("ATIF {field} must not have surrounding whitespace; got '{var_name}'"),
        );
        return;
    }
    match std::env::var(var_name) {
        Ok(value) if !value.is_empty() => {}
        Ok(_) => {
            push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "observability.unsupported_value",
                Some("atif".to_string()),
                Some(field.to_string()),
                format!(
                    "ATIF {field}='{var_name}' references an environment variable that is set but empty"
                ),
            );
        }
        Err(_) => {
            push_policy_diag(
                diagnostics,
                policy.unsupported_value,
                "observability.unsupported_value",
                Some("atif".to_string()),
                Some(field.to_string()),
                format!(
                    "ATIF {field}='{var_name}' references an environment variable that is not set"
                ),
            );
        }
    }
}

#[doc(hidden)]
pub fn validate_unknown_fields(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    policy: &ConfigPolicy,
    component: Option<String>,
    config: &Map<String, Json>,
    known_fields: &[&str],
) {
    for field in config.keys() {
        if !known_fields.contains(&field.as_str()) {
            push_policy_diag(
                diagnostics,
                policy.unknown_field,
                "observability.unknown_field",
                component.clone(),
                Some(field.clone()),
                format!(
                    "field '{}' is not recognized for '{}'",
                    field,
                    component.as_deref().unwrap_or("unknown")
                ),
            );
        }
    }
}

#[doc(hidden)]
pub fn push_policy_diag(
    diagnostics: &mut Vec<ConfigDiagnostic>,
    behavior: UnsupportedBehavior,
    code: &str,
    component: Option<String>,
    field: Option<String>,
    message: String,
) {
    let level = match behavior {
        UnsupportedBehavior::Ignore => return,
        UnsupportedBehavior::Warn => DiagnosticLevel::Warning,
        UnsupportedBehavior::Error => DiagnosticLevel::Error,
    };
    diagnostics.push(ConfigDiagnostic {
        level,
        code: code.to_string(),
        component,
        field,
        message,
    });
}

#[doc(hidden)]
pub fn observability_registration_error(error: impl std::fmt::Display) -> PluginError {
    PluginError::RegistrationFailed(error.to_string())
}

/// Return the default observability config version used by observability configuration.
pub fn default_observability_config_version() -> u32 {
    4
}

/// Return the default ATOF mode used by observability configuration.
pub fn default_atof_mode() -> String {
    "append".to_string()
}

/// Return the default ATOF endpoint transport used by observability configuration.
pub fn default_atof_endpoint_transport() -> String {
    AtofEndpointTransport::default().as_str().to_string()
}

/// Return the default ATOF endpoint field name policy used by observability configuration.
pub fn default_atof_endpoint_field_name_policy() -> String {
    AtofEndpointFieldNamePolicy::default().as_str().to_string()
}

/// Return the default agent name used by observability configuration.
pub fn default_agent_name() -> String {
    "NeMo Relay".to_string()
}

/// Return the default agent version used by observability configuration.
pub fn default_agent_version() -> String {
    env!("CARGO_PKG_VERSION").to_string()
}

/// Return the default model name used by observability configuration.
pub fn default_model_name() -> String {
    "unknown".to_string()
}

/// Return the default ATIF filename template used by observability configuration.
pub fn default_atif_filename_template() -> String {
    "nemo-relay-atif-{session_id}.json".to_string()
}

/// Return the default OTLP transport used by observability configuration.
pub fn default_otlp_transport() -> String {
    "http_binary".to_string()
}

/// Return the default OTLP file sink mode used by observability configuration.
pub fn default_otlp_file_sink_mode() -> String {
    "overwrite".to_string()
}

/// Return the default OpenTelemetry service name used by observability configuration.
pub fn default_otel_service_name() -> String {
    "unknown_service".to_string()
}

/// Return the default OpenTelemetry instrumentation scope used by observability configuration.
pub fn default_otel_instrumentation_scope() -> String {
    "opentelemetry".to_string()
}

/// Return the default timeout in milliseconds used by observability configuration.
pub fn default_timeout_millis() -> u64 {
    3_000
}

/// Return the default OpenTelemetry log minimum severity used by observability configuration.
pub fn default_otel_log_minimum_severity() -> String {
    "info".to_string()
}

/// Return the default OpenTelemetry log queue capacity used by observability configuration.
pub fn default_otel_log_max_queue_size() -> usize {
    2_048
}

/// Return the default OpenTelemetry log maximum export batch size used by observability configuration.
pub fn default_otel_log_max_export_batch_size() -> usize {
    512
}

/// Return the default OpenTelemetry log scheduled delay in milliseconds used by observability configuration.
pub fn default_otel_log_scheduled_delay_millis() -> u64 {
    1_000
}

/// Return the default OpenTelemetry metric export interval in milliseconds used by observability configuration.
pub fn default_otel_metric_export_interval_millis() -> u64 {
    60_000
}

/// Return the default OpenTelemetry metric temporality used by observability configuration.
pub fn default_otel_metric_temporality() -> String {
    "cumulative".to_string()
}

/// Return the default OpenTelemetry metric maximum instrument count used by observability configuration.
pub fn default_otel_metric_max_instruments() -> usize {
    256
}

/// Return the default OpenTelemetry metric cardinality limit used by observability configuration.
pub fn default_otel_metric_cardinality_limit() -> usize {
    2_000
}

/// Return the default output directory used by observability configuration.
pub fn default_output_directory() -> PathBuf {
    std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."))
}

#[derive(Debug, thiserror::Error)]
#[error("{message}")]
struct AtifUploadError {
    class: FailureClass,
    message: String,
}

fn atif_upload_error(class: FailureClass, message: impl Into<String>) -> std::io::Error {
    std::io::Error::other(AtifUploadError {
        class,
        message: message.into(),
    })
}

/// Remote storage handle for ATIF trajectory uploads.
///
/// The handle owns a dedicated OS thread that runs a single-threaded tokio
/// runtime. Subscriber callbacks (which run on the runtime that emitted the
/// event) submit uploads over a synchronous channel and block on the reply, so
/// the handle stays safe to drive from any thread regardless of whether the
/// caller is already inside another tokio runtime.
#[doc(hidden)]
pub struct AtifRemoteStorage {
    pub sender: std::sync::mpsc::Sender<AtifUploadRequest>,
    pub key_prefix: String,
    pub index: usize,
    pub resource_kind: &'static str,
    pub access_state: AtomicU8,
}

#[doc(hidden)]
pub struct AtifUploadRequest {
    pub key: String,
    pub filename: String,
    pub session_id: String,
    pub payload: Vec<u8>,
    pub reply: std::sync::mpsc::Sender<std::io::Result<()>>,
}

#[doc(hidden)]
#[derive(Clone)]
pub struct HttpUploadConfig {
    pub endpoint: String,
    pub headers: HashMap<String, String>,
    pub header_file: HashMap<String, String>,
    pub timeout: Duration,
}

#[doc(hidden)]
#[derive(Default)]
pub struct S3BuilderOverrides {
    pub access_key_id: Option<String>,
    pub secret_access_key: Option<String>,
    pub session_token: Option<String>,
    pub region: Option<String>,
    pub endpoint_url: Option<String>,
    pub allow_http: Option<bool>,
}

impl S3BuilderOverrides {
    pub fn resolve(index: usize, s3: &S3StorageConfig) -> std::io::Result<Self> {
        Ok(Self {
            access_key_id: s3.access_key_id.clone(),
            secret_access_key: resolve_env_var_field(
                &format!("storage[{index}].secret_access_key_var"),
                s3.secret_access_key_var.as_deref(),
            )?,
            session_token: resolve_env_var_field(
                &format!("storage[{index}].session_token_var"),
                s3.session_token_var.as_deref(),
            )?,
            region: s3.region.clone(),
            endpoint_url: s3.endpoint_url.clone(),
            allow_http: s3.allow_http,
        })
    }

    pub fn apply(
        self,
        mut builder: object_store::aws::AmazonS3Builder,
    ) -> object_store::aws::AmazonS3Builder {
        if let Some(value) = self.access_key_id {
            builder = builder.with_access_key_id(value);
        }
        if let Some(value) = self.secret_access_key {
            builder = builder.with_secret_access_key(value);
        }
        if let Some(value) = self.session_token {
            builder = builder.with_token(value);
        }
        if let Some(value) = self.region {
            builder = builder.with_region(value);
        }
        if let Some(value) = self.endpoint_url {
            builder = builder.with_endpoint(value);
        }
        if let Some(value) = self.allow_http {
            builder = builder.with_allow_http(value);
        }
        builder
    }
}

#[doc(hidden)]
pub fn resolve_env_var_field(
    field: &str,
    var_name: Option<&str>,
) -> std::io::Result<Option<String>> {
    let Some(var_name) = var_name else {
        return Ok(None);
    };
    if var_name.trim().is_empty() || var_name.trim() != var_name {
        return Err(std::io::Error::other(format!(
            "ATIF {field} must be the name of an environment variable, not '{var_name}'"
        )));
    }
    match std::env::var(var_name) {
        Ok(value) if !value.is_empty() => Ok(Some(value)),
        Ok(_) => Err(std::io::Error::other(format!(
            "ATIF {field}='{var_name}' references an environment variable that is set but empty"
        ))),
        Err(_) => Err(std::io::Error::other(format!(
            "ATIF {field}='{var_name}' references an environment variable that is not set"
        ))),
    }
}

impl AtifRemoteStorage {
    pub fn from_config(
        index: usize,
        config: &AtifStorageConfig,
        plaintext: &PlaintextPolicy,
    ) -> std::io::Result<Self> {
        match config {
            AtifStorageConfig::Http(http) => Self::build_http(index, http, plaintext),
            AtifStorageConfig::S3(s3) => Self::build_s3(index, s3),
        }
    }

    pub fn build_http(
        index: usize,
        http: &HttpStorageConfig,
        plaintext: &PlaintextPolicy,
    ) -> std::io::Result<Self> {
        let upload_config = HttpUploadConfig::resolve(index, http, plaintext)?;
        let (req_tx, req_rx) = std::sync::mpsc::channel::<AtifUploadRequest>();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<std::io::Result<()>>();

        std::thread::Builder::new()
            .name("nemo-relay-atif-storage".to_string())
            .spawn(move || {
                let runtime = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(err) => {
                        let _ = ready_tx.send(Err(std::io::Error::other(format!(
                            "failed to build ATIF storage runtime: {err}"
                        ))));
                        return;
                    }
                };
                let mut client_builder = reqwest::Client::builder().timeout(upload_config.timeout);
                if !upload_config.headers.is_empty() || !upload_config.header_file.is_empty() {
                    client_builder = client_builder.redirect(reqwest::redirect::Policy::none());
                }
                let client = match client_builder.build() {
                    Ok(client) => client,
                    Err(err) => {
                        let _ = ready_tx.send(Err(std::io::Error::other(format!(
                            "failed to build HTTP client for ATIF storage[{}]: {err}",
                            index
                        ))));
                        return;
                    }
                };
                if ready_tx.send(Ok(())).is_err() {
                    return;
                }
                drop(ready_tx);

                while let Ok(request) = req_rx.recv() {
                    let result = runtime.block_on(post_atif_http(
                        &client,
                        &upload_config,
                        request.filename,
                        request.session_id,
                        request.payload,
                    ));
                    let _ = request.reply.send(result);
                }
            })
            .map_err(|err| {
                std::io::Error::other(format!("failed to spawn ATIF storage thread: {err}"))
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                sender: req_tx,
                key_prefix: String::new(),
                index,
                resource_kind: "http_endpoint",
                access_state: AtomicU8::new(0),
            }),
            Ok(Err(err)) => Err(err),
            Err(_) => Err(std::io::Error::other(
                "ATIF storage thread exited before signalling readiness",
            )),
        }
    }

    pub fn build_s3(index: usize, s3: &S3StorageConfig) -> std::io::Result<Self> {
        let bucket = s3.bucket.clone();
        let key_prefix = normalize_storage_key_prefix(s3.key_prefix.as_deref());
        let overrides = S3BuilderOverrides::resolve(index, s3)?;

        let (req_tx, req_rx) = std::sync::mpsc::channel::<AtifUploadRequest>();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<std::io::Result<()>>();

        std::thread::Builder::new()
            .name("nemo-relay-atif-storage".to_string())
            .spawn(move || {
                let runtime = match tokio::runtime::Builder::new_current_thread()
                    .enable_all()
                    .build()
                {
                    Ok(rt) => rt,
                    Err(err) => {
                        let _ = ready_tx.send(Err(std::io::Error::other(format!(
                            "failed to build ATIF storage runtime: {err}"
                        ))));
                        return;
                    }
                };
                let store = match overrides
                    .apply(object_store::aws::AmazonS3Builder::from_env())
                    .with_bucket_name(&bucket)
                    .build()
                {
                    Ok(store) => Arc::new(store) as Arc<dyn object_store::ObjectStore>,
                    Err(err) => {
                        let _ = ready_tx.send(Err(std::io::Error::other(format!(
                            "failed to build S3 client for bucket '{bucket}': {err}"
                        ))));
                        return;
                    }
                };
                if ready_tx.send(Ok(())).is_err() {
                    return;
                }
                drop(ready_tx);

                while let Ok(request) = req_rx.recv() {
                    let result = runtime.block_on(async {
                        use object_store::ObjectStoreExt as _;
                        store
                            .put(
                                &object_store::path::Path::from(request.key.clone()),
                                object_store::PutPayload::from(request.payload),
                            )
                            .await
                            .map(|_| ())
                            .map_err(|err| {
                                let class = match &err {
                                    object_store::Error::PermissionDenied { .. } => {
                                        FailureClass::PermissionDenied
                                    }
                                    object_store::Error::Unauthenticated { .. } => {
                                        FailureClass::Authentication
                                    }
                                    _ => FailureClass::ExecutionFailed,
                                };
                                atif_upload_error(
                                    class,
                                    format!("S3 upload to '{}' failed: {err}", request.key),
                                )
                            })
                    });
                    let _ = request.reply.send(result);
                }
            })
            .map_err(|err| {
                std::io::Error::other(format!("failed to spawn ATIF storage thread: {err}"))
            })?;

        match ready_rx.recv() {
            Ok(Ok(())) => Ok(Self {
                sender: req_tx,
                key_prefix,
                index,
                resource_kind: "s3_bucket",
                access_state: AtomicU8::new(0),
            }),
            Ok(Err(err)) => Err(err),
            Err(_) => Err(std::io::Error::other(
                "ATIF storage thread exited before signalling readiness",
            )),
        }
    }

    pub fn put(&self, filename: &str, session_id: &str, payload: &[u8]) -> std::io::Result<()> {
        let key = format!("{}{}", self.key_prefix, filename);
        let (reply_tx, reply_rx) = std::sync::mpsc::channel();
        self.sender
            .send(AtifUploadRequest {
                key,
                filename: filename.to_string(),
                session_id: session_id.to_string(),
                payload: payload.to_vec(),
                reply: reply_tx,
            })
            .map_err(|_| {
                atif_upload_error(
                    FailureClass::Unavailable,
                    "ATIF storage thread is not running",
                )
            })?;
        let (result, failure_reason) = match reply_rx.recv() {
            Ok(result) => (result, "upload_failed"),
            Err(_) => (
                Err(atif_upload_error(
                    FailureClass::Unavailable,
                    "ATIF storage thread dropped the upload reply",
                )),
                "reply_channel_closed",
            ),
        };
        match &result {
            Ok(()) => {
                if self.access_state.swap(2, Ordering::AcqRel) != 2 {
                    log::info!(
                        target: "nemo_relay.observability",
                        event = "storage_access_validated",
                        plugin_kind = "observability",
                        exporter = "atif",
                        resource_index = self.index,
                        resource_kind = self.resource_kind,
                        permission = "write";
                        "ATIF storage access validated"
                    );
                }
            }
            Err(_) => {
                if self.access_state.swap(1, Ordering::AcqRel) != 1 {
                    log::warn!(
                        target: "nemo_relay.observability",
                        event = "storage_access_failed",
                        plugin_kind = "observability",
                        exporter = "atif",
                        resource_index = self.index,
                        resource_kind = self.resource_kind,
                        permission = "write",
                        reason = failure_reason;
                        "ATIF storage access failed"
                    );
                }
            }
        }
        result
    }
}

impl HttpUploadConfig {
    pub fn resolve(
        index: usize,
        http: &HttpStorageConfig,
        plaintext: &PlaintextPolicy,
    ) -> std::io::Result<Self> {
        let endpoint = http.endpoint.trim();
        if endpoint.is_empty() || endpoint != http.endpoint {
            return Err(std::io::Error::other(format!(
                "ATIF storage[{index}].endpoint must be non-empty and must not have surrounding whitespace"
            )));
        }
        let parsed = reqwest::Url::parse(endpoint).map_err(|err| {
            std::io::Error::other(format!(
                "ATIF storage[{index}].endpoint must be a valid URL: {err}"
            ))
        })?;
        if !matches!(parsed.scheme(), "http" | "https") || parsed.host_str().is_none() {
            return Err(std::io::Error::other(format!(
                "ATIF storage[{index}].endpoint must be a valid http:// or https:// URL"
            )));
        }
        if http.timeout_millis == 0 {
            return Err(std::io::Error::other(format!(
                "ATIF storage[{index}].timeout_millis must be positive"
            )));
        }

        crate::header_file::validate_header_files(
            &http.headers,
            &http.header_env,
            &http.header_file,
        )
        .map_err(std::io::Error::other)?;
        if crate::header_file::has_configured_headers(
            &http.headers,
            &http.header_env,
            &http.header_file,
        ) {
            crate::header_file::validate_header_http_endpoint(endpoint, plaintext)
                .map_err(|err| std::io::Error::other(format!("ATIF storage[{index}]: {err}")))?;
        }
        let mut headers = http.headers.clone();
        for (header, var_name) in &http.header_env {
            let value = resolve_env_var_field(
                &format!("storage[{index}].header_env.{header}"),
                Some(var_name.as_str()),
            )?
            .expect("resolve_env_var_field returns Some when var_name is Some");
            headers.insert(header.clone(), value);
        }
        validate_http_headers(index, &headers)?;

        Ok(Self {
            endpoint: parsed.to_string(),
            headers,
            header_file: http.header_file.clone(),
            timeout: Duration::from_millis(http.timeout_millis),
        })
    }
}

#[doc(hidden)]
pub fn validate_http_headers(
    index: usize,
    headers: &HashMap<String, String>,
) -> std::io::Result<()> {
    for (header, value) in headers {
        reqwest::header::HeaderName::from_bytes(header.as_bytes()).map_err(|err| {
            std::io::Error::other(format!(
                "ATIF storage[{index}] header name '{header}' is invalid: {err}"
            ))
        })?;
        reqwest::header::HeaderValue::from_str(value).map_err(|err| {
            std::io::Error::other(format!(
                "ATIF storage[{index}] value for header '{header}' is invalid: {err}"
            ))
        })?;
    }
    Ok(())
}

#[doc(hidden)]
pub async fn post_atif_http(
    client: &reqwest::Client,
    config: &HttpUploadConfig,
    filename: String,
    session_id: String,
    payload: Vec<u8>,
) -> std::io::Result<()> {
    let mut request = client.post(&config.endpoint);
    for (header, value) in &config.headers {
        request = request.header(header.as_str(), value.as_str());
    }
    for (header, value) in crate::header_file::resolve_header_files(&config.header_file)
        .map_err(std::io::Error::other)?
    {
        request = request.header(header, value);
    }
    let response = request
        .header(reqwest::header::CONTENT_TYPE, "application/json")
        .header("x-nemo-relay-atif-filename", filename.clone())
        .header("x-nemo-relay-atif-session-id", session_id)
        .body(payload)
        .send()
        .await
        .map_err(|err| {
            atif_upload_error(
                request_class(&err),
                format!("HTTP ATIF upload to '{}' failed: {err}", config.endpoint),
            )
        })?;
    if response.status().is_success() {
        Ok(())
    } else {
        Err(atif_upload_error(
            http_class(response.status()),
            format!(
                "HTTP ATIF upload to '{}' for '{}' failed with status {}",
                config.endpoint,
                filename,
                response.status()
            ),
        ))
    }
}

#[doc(hidden)]
pub fn normalize_storage_key_prefix(raw: Option<&str>) -> String {
    let trimmed = raw.unwrap_or("").trim();
    if trimmed.is_empty() {
        return String::new();
    }
    if trimmed.ends_with('/') {
        trimmed.to_string()
    } else {
        format!("{trimmed}/")
    }
}

impl ObservabilityPlugin {
    /// Create a component using the embedding runtime's scope and codec services.
    pub fn new(host: Arc<dyn crate::host::ObservabilityHost>) -> Self {
        Self { host }
    }

    /// Component behavior independent of its activation context.
    pub fn plugin_kind(&self) -> &str {
        OBSERVABILITY_PLUGIN_KIND
    }
    /// Component behavior independent of its activation context.
    pub fn allows_multiple_components(&self) -> bool {
        false
    }
    /// Component behavior independent of its activation context.
    pub fn validate(&self, plugin_config: &Map<String, Json>) -> Vec<ConfigDiagnostic> {
        validate_observability_plugin_config(plugin_config)
    }
    /// Component behavior independent of its activation context.
    pub fn validate_with_policy(
        &self,
        plugin_config: &Map<String, Json>,
        policy: &ConfigPolicy,
    ) -> Vec<ConfigDiagnostic> {
        validate_observability_plugin_config_with_policy(plugin_config, Some(policy))
    }
}

#[cfg(test)]
#[path = "../tests/unit/plugin_tests.rs"]
mod plugin_tests;

#[cfg(test)]
mod delivery_queue_tests {
    use super::AtifDeliveryQueue;

    #[test]
    fn atif_delivery_worker_survives_a_panicking_job() {
        let queue = AtifDeliveryQueue::default();
        queue.submit(Box::new(|| panic!("injected upload panic")));
        let (ran_on, received) = std::sync::mpsc::channel();
        queue.submit(Box::new(move || {
            let thread = std::thread::current().name().map(str::to_owned);
            let _ = ran_on.send(thread);
        }));
        queue.drain();
        // A dead worker would lose this job or run it inline on the test thread.
        assert_eq!(
            received.try_recv().ok().flatten().as_deref(),
            Some("nemo-relay-atif-delivery")
        );
    }
}
