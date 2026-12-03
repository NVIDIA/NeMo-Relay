// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Read-only version checks against a requested daemon's status endpoints.

use futures_util::StreamExt;
use serde::{Deserialize, de::DeserializeOwned};

use crate::error::CliError;

use super::{Check, DoctorProbeMode, NETWORK_TIMEOUT, Status};

const MAX_HEALTH_RESPONSE_BYTES: usize = 4 * 1024;
const MAX_WORKER_RESPONSE_BYTES: usize = 1024 * 1024;
const MAX_WORKER_CHECKS: usize = 256;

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
        let health: Health = read_status_json(
            client.get(origin.join("/healthz").expect("static path")).send().await?,
            MAX_HEALTH_RESPONSE_BYTES,
        ).await?;
        if health.service != "nemo-relay-daemon" {
            return Err(CliError::Config("endpoint is not a NeMo Relay daemon".into()));
        }
        let mut checks = vec![version_check("Daemon version", &health.version, env!("CARGO_PKG_VERSION"), "CLI")];
        let workers = async {
            read_status_json::<Workers>(
                client.get(origin.join("/_nemo_relay/v1/workers/status").expect("static path")).send().await?,
                MAX_WORKER_RESPONSE_BYTES,
            ).await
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
            return Err(CliError::Config("daemon restarted during version checks; rerun doctor".into()));
        }
        let worker_count = workers.workers.len();
        checks.extend(workers.workers.into_iter().take(MAX_WORKER_CHECKS).map(|worker| match worker.binary_version {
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
        if worker_count > MAX_WORKER_CHECKS {
            checks.push(Check {
                name: "Worker versions",
                status: Status::Warn,
                details: format!("Only the first {MAX_WORKER_CHECKS} of {worker_count} workers were checked. The remaining workers were not checked."),
            });
        }
        Ok::<_, CliError>(checks)
    }.await;
    result.unwrap_or_else(|error| {
        vec![Check {
            name: "Daemon versions",
            status: Status::Warn,
            details: format!("{address}: could not inspect daemon and worker versions: {error}"),
        }]
    })
}

async fn read_status_json<T: DeserializeOwned>(
    response: reqwest::Response,
    max_bytes: usize,
) -> Result<T, CliError> {
    let response = response.error_for_status()?;
    let too_large = || {
        CliError::Config(format!(
            "daemon status response exceeds the {max_bytes}-byte limit"
        ))
    };
    if response
        .content_length()
        .is_some_and(|length| length > max_bytes as u64)
    {
        return Err(too_large());
    }
    let mut stream = response.bytes_stream();
    let mut body = Vec::new();
    while let Some(chunk) = stream.next().await {
        let chunk = chunk?;
        if body.len().saturating_add(chunk.len()) > max_bytes {
            return Err(too_large());
        }
        body.extend_from_slice(&chunk);
    }
    serde_json::from_slice(&body)
        .map_err(|error| CliError::Config(format!("invalid daemon status response: {error}")))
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
