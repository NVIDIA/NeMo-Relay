// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use nemo_relay_diagnostics::{DiagnosticLimits, DiagnosticSnapshot, DiagnosticsSettings};
use std::sync::atomic::{AtomicUsize, Ordering};

const KEY: &str = "observability.otel.traces.delivery";

fn service(limits: DiagnosticLimits) -> Diagnostics {
    Diagnostics::from_settings(
        Diagnostics::default().source().clone(),
        DiagnosticsSettings {
            enabled: true,
            limits,
        },
    )
    .unwrap()
}

fn snapshot(service: &Diagnostics) -> DiagnosticSnapshot {
    service
        .snapshot(&Default::default())
        .unwrap()
        .to_snapshot()
        .unwrap()
}

fn expire_cooldown(delivery: &DeliveryDiagnostics) {
    *delivery.0.as_ref().unwrap().retry_after.lock().unwrap() = Some(Instant::now());
}

fn export_failed(delivery: &DeliveryDiagnostics) {
    delivery.record(
        Operation::Export,
        FailureClass::Timeout,
        "Export timed out",
        1,
    );
}

#[test]
fn canonical_delivery_recovers_component_capacity_once_across_workers_without_projection() {
    let service = service(DiagnosticLimits {
        max_components: 1,
        ..Default::default()
    });
    let projected = Arc::new(AtomicUsize::new(0));
    let projection_count = Arc::clone(&projected);
    let _projection = service
        .subscribe_projection(move |_| {
            projection_count.fetch_add(1, Ordering::Relaxed);
        })
        .unwrap();
    let blocker = service
        .register_component(ComponentRegistration::new("occupied", &[]))
        .unwrap();
    let delivery = DeliveryDiagnostics::with_context(Some(&service), KEY, Operation::OTEL);
    drop(blocker);
    export_failed(&delivery);
    assert!(snapshot(&service).events.is_empty());
    expire_cooldown(&delivery);
    std::thread::scope(|scope| {
        for _ in 0..4 {
            scope.spawn(|| export_failed(&delivery));
        }
    });
    let page = snapshot(&service);
    assert_eq!(page.components.len(), 1);
    assert_eq!(page.components[0].identity.key, KEY);
    assert!(page.components[0].closed_at.is_none());
    assert_eq!(page.events.len(), 4);
    assert!(
        page.events
            .iter()
            .all(|event| event.classification.failure_class() == Some("timeout"))
    );
    drop(delivery);
    assert!(snapshot(&service).components[0].closed_at.is_some());
    assert_eq!(projected.load(Ordering::Relaxed), 0);
}

#[test]
fn canonical_delivery_keeps_admitted_codes_when_other_extensions_are_full() {
    let service = service(DiagnosticLimits {
        max_extensions: 2,
        ..Default::default()
    });
    let blocker = service
        .register_component(ComponentRegistration::new("occupied", &[]))
        .unwrap();
    blocker
        .register_extension(ExtensionRegistration {
            namespace: "test",
            name: "occupied",
            description: "Occupied",
            allowed_classes: &[FailureClass::ExecutionFailed],
            outcome: DiagnosticOutcome::Failure,
        })
        .unwrap()
        .unwrap();
    let delivery = DeliveryDiagnostics::with_context(Some(&service), KEY, Operation::OTEL);
    let rejected = || {
        delivery.record(
            Operation::RejectItems,
            FailureClass::ExecutionFailed,
            "Collector rejected items",
            3,
        )
    };
    export_failed(&delivery);
    rejected();
    export_failed(&delivery);
    assert_eq!(snapshot(&service).events.len(), 2);
    drop(blocker);
    expire_cooldown(&delivery);
    rejected();
    let page = snapshot(&service);
    assert_eq!(page.events.len(), 3);
    assert_eq!(
        page.events
            .iter()
            .find(|event| event.code() == "exporter_delivery.items_rejected")
            .unwrap()
            .count
            .get(),
        3
    );
    assert!(
        page.events
            .iter()
            .all(|event| event.component == page.events[0].component)
    );
}

#[test]
fn canonical_delivery_skips_disabled_diagnostics() {
    let service = Diagnostics::default();
    let delivery = DeliveryDiagnostics::with_context(Some(&service), KEY, Operation::OTEL);
    assert!(!delivery.is_enabled());
    export_failed(&delivery);
}

#[derive(Debug)]
struct RejectingOtelExporter;

use opentelemetry_sdk::error::{OTelSdkError, OTelSdkResult};
use opentelemetry_sdk::logs::{LogBatch, LogExporter};
use opentelemetry_sdk::metrics::{
    Temporality, data::ResourceMetrics, exporter::PushMetricExporter,
};
use opentelemetry_sdk::trace::{SpanData, SpanExporter};

impl SpanExporter for RejectingOtelExporter {
    async fn export(&self, _: Vec<SpanData>) -> OTelSdkResult {
        Err(OTelSdkError::Timeout(Duration::from_secs(1)))
    }
}

impl LogExporter for RejectingOtelExporter {
    async fn export(&self, _: LogBatch<'_>) -> OTelSdkResult {
        Err(OTelSdkError::AlreadyShutdown)
    }
}

impl PushMetricExporter for RejectingOtelExporter {
    async fn export(&self, _: &ResourceMetrics) -> OTelSdkResult {
        Err(OTelSdkError::InternalFailure(
            "private collector error".into(),
        ))
    }

    fn force_flush(&self) -> OTelSdkResult {
        Ok(())
    }

    fn shutdown_with_timeout(&self, _: Duration) -> OTelSdkResult {
        Ok(())
    }

    fn temporality(&self) -> Temporality {
        Temporality::Cumulative
    }
}

#[test]
fn canonical_otel_counts_one_failure_at_each_signal_export_boundary() {
    use crate::otel::{CountingSpanExporter, TraceDeliveryDiagnostics};
    use crate::otel_logs::{DiagnosticLogExporter, LogDeliveryDiagnostics};
    use crate::otel_metrics::{DiagnosticMetricExporter, MetricDeliveryDiagnostics};
    use crate::otel_signal::SignalRuntimeDiagnostics;

    let service = service(DiagnosticLimits::default());
    let configured_signal = |key| {
        let signal = SignalRuntimeDiagnostics::new(None);
        signal.bind_delivery(DeliveryDiagnostics::with_context(
            Some(&service),
            key,
            Operation::OTEL,
        ));
        signal
    };
    let trace = CountingSpanExporter {
        inner: RejectingOtelExporter,
        accepted_spans: Arc::default(),
        diagnostics: Arc::new(TraceDeliveryDiagnostics::with_identity(
            "private-file-path-or-url".into(),
            configured_signal(KEY),
        )),
    };
    let logs = DiagnosticLogExporter {
        inner: RejectingOtelExporter,
        diagnostics: Arc::new(LogDeliveryDiagnostics::new(
            "private-file-path-or-url".into(),
            configured_signal("observability.otel.logs.delivery"),
        )),
    };
    let metrics = DiagnosticMetricExporter {
        inner: RejectingOtelExporter,
        diagnostics: Arc::new(MetricDeliveryDiagnostics::new(
            "private-file-path-or-url".into(),
            configured_signal("observability.otel.metrics.delivery"),
        )),
    };
    futures::executor::block_on(async {
        assert!(trace.export(Vec::new()).await.is_err());
        assert!(logs.export(LogBatch::new(&[])).await.is_err());
        assert!(metrics.export(&ResourceMetrics::default()).await.is_err());
    });
    SpanExporter::shutdown(&trace).unwrap();
    LogExporter::shutdown(&logs).unwrap();
    metrics
        .shutdown_with_timeout(Duration::from_secs(1))
        .unwrap();

    let page = snapshot(&service);
    assert_eq!(page.events.len(), 3);
    for (key, expected_class) in [
        (KEY, "timeout"),
        ("observability.otel.logs.delivery", "invalid_state"),
        ("observability.otel.metrics.delivery", "execution_failed"),
    ] {
        let event = page
            .events
            .iter()
            .find(|event| event.component.key == key)
            .unwrap();
        assert_eq!(event.code(), "exporter_delivery.export_failed");
        assert_eq!(event.count.get(), 1);
        assert_eq!(event.classification.failure_class(), Some(expected_class));
    }
    let json = serde_json::to_string(&page).unwrap();
    assert!(!json.contains("private-file-path-or-url"));
    assert!(!json.contains("private collector error"));
}

#[test]
fn exporter_io_classes_preserve_actionable_native_error_kinds() {
    use std::io::{Error, ErrorKind};

    for (native, expected) in [
        (ErrorKind::PermissionDenied, FailureClass::PermissionDenied),
        (ErrorKind::TimedOut, FailureClass::Timeout),
        (ErrorKind::StorageFull, FailureClass::ResourceExhausted),
        (ErrorKind::BrokenPipe, FailureClass::Io),
    ] {
        assert_eq!(io_class(&Error::from(native)), expected);
    }
}
