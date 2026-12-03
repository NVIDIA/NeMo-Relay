// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Read-only version checks against a requested daemon's status endpoints.

use serde::Deserialize;

use super::{Check, DoctorProbeMode, NETWORK_TIMEOUT, Status};

#[derive(Deserialize)]
struct Health {
    service: String,
    version: String,
    instance_id: String,
}

#[derive(Deserialize)]
struct Workers {
    instance_id: String,
    workers: Vec<Worker>,
}

#[derive(Deserialize)]
struct Worker {
    worker_id: String,
    binary_version: Option<String>,
}

pub(super) async fn collect_checks(address: &str, mode: DoctorProbeMode) -> Vec<Check> {
    let result = async {
        let origin = crate::daemon::common::address::daemon_url(address)?;
        if mode.is_offline() {
            return Ok(vec![Check {
                name: "Daemon versions",
                status: Status::Info,
                details: format!("{address}: live daemon and worker version checks skipped (--offline)"),
            }]);
        }
        let client = reqwest::Client::builder()
            .timeout(NETWORK_TIMEOUT)
            .redirect(reqwest::redirect::Policy::none())
            .build()?;
        let health: Health = client.get(origin.join("/healthz").expect("static path"))
            .send().await?.error_for_status()?.json().await?;
        if health.service != "nemo-relay-daemon" {
            return Err(crate::error::CliError::Config("endpoint is not a NeMo Relay daemon".into()));
        }
        let mut checks = vec![version_check("Daemon version", &health.version, env!("CARGO_PKG_VERSION"), "CLI")];
        let workers = async {
            client.get(origin.join("/_nemo_relay/v1/workers/status").expect("static path"))
                .send().await?.error_for_status()?.json::<Workers>().await
        }.await;
        let workers = match workers {
            Ok(workers) => workers,
            Err(error) => {
                checks.push(Check {
                    name: "Worker versions",
                    status: Status::Warn,
                    details: format!("could not inspect worker versions: {error}"),
                });
                return Ok(checks);
            }
        };
        if health.instance_id != workers.instance_id {
            return Err(crate::error::CliError::Config("daemon restarted during version checks; rerun doctor".into()));
        }
        checks.extend(workers.workers.into_iter().map(|worker| match worker.binary_version {
            Some(version) => {
                let mut check = version_check("Worker version", &version, &health.version, "daemon");
                check.details = format!("worker {}: {}", worker.worker_id.escape_debug(), check.details);
                check
            }
            None => Check {
                name: "Worker version",
                status: Status::Warn,
                details: format!("worker {}: binary version unavailable; upgrade the daemon to report worker versions", worker.worker_id.escape_debug()),
            },
        }));
        Ok::<_, crate::error::CliError>(checks)
    }.await;
    result.unwrap_or_else(|error| {
        vec![Check {
            name: "Daemon versions",
            status: Status::Warn,
            details: format!("{address}: could not inspect daemon and worker versions: {error}"),
        }]
    })
}

fn version_check(name: &'static str, actual: &str, expected: &str, component: &str) -> Check {
    let mismatch = actual != expected;
    let actual = actual.escape_debug();
    let expected = expected.escape_debug();
    Check {
        name,
        status: if mismatch { Status::Warn } else { Status::Pass },
        details: if mismatch {
            format!(
                "binary version {actual} differs from {component} version {expected}. Mixed versions are allowed. After upgrading, close all affected harnesses and wait for their workers to exit. Then restart the daemon and harnesses to use the new versions."
            )
        } else {
            format!("binary version {actual} matches {component}")
        },
    }
}

#[cfg(test)]
#[path = "../../tests/coverage/shared/doctor_daemon_tests.rs"]
mod tests;
