// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

use super::*;
use nemo_relay_observability::{ExporterRuntimeDiagnostic, ExporterRuntimeDiagnostics};
use nemo_relay_plugin_host::RuntimeDiagnostic;

#[test]
fn exporter_and_plugin_report_counts_stay_within_the_javascript_safe_integer_range() {
    // Aggregated counts can exceed a single batch's size.
    const MAX: u64 = (1 << 53) - 1;
    for (count, expected) in [
        (MAX - 1, MAX - 1),
        (MAX, MAX),
        (MAX + 1, MAX),
        (u64::MAX, MAX),
    ] {
        let exporter = exporter_runtime_diagnostics_json(ExporterRuntimeDiagnostics {
            diagnostics: vec![ExporterRuntimeDiagnostic {
                code: "otel.partial_success".into(),
                message: "rejected spans".into(),
                count,
            }],
        });
        assert_eq!(exporter[0]["count"].as_u64(), Some(expected));

        let mut report = PluginHostReport::default();
        report.config.runtime_diagnostics.push(RuntimeDiagnostic {
            code: "otel.partial_success".into(),
            component: "observability".into(),
            field: None,
            message: "rejected spans".into(),
            session_id: None,
            count,
        });
        let activation = PluginHostActivation {
            close_state: Arc::new(DynamicPluginCloseState {
                status: StdMutex::new(DynamicPluginCloseStatus::Closed),
                report: StdMutex::new(report),
                completion: tokio::sync::watch::channel(None).0,
            }),
            teardown: std::sync::mpsc::channel().0,
        };
        let report = activation.report().unwrap().0;
        assert_eq!(
            report["config"]["runtime_diagnostics"][0]["count"].as_u64(),
            Some(expected)
        );
    }
}
