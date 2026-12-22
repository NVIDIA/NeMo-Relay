// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Owned activation lifecycle for dynamically loaded plugin components.
//!
//! Activation transactions run on Relay's process-wide plugin lifecycle
//! executor. This keeps registration cancellation-resistant and gives native
//! and worker plugins a stable Tokio runtime independent of the embedding
//! caller. Plugin registration therefore must not depend on caller-thread
//! affinity; the lifecycle executor remains available for the process lifetime.

use std::collections::{HashMap, HashSet};

use std::path::PathBuf;
use std::sync::{Arc, Mutex};

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value as Json};

use crate::{
    ConfigReport, PluginComponentSpec, PluginConfig, PluginHostLease, Result,
    acquire_plugin_host_lease, clear_plugin_configuration_for_host,
    ensure_builtin_plugins_registered, initialize_plugins_exact_for_host,
    plugin_configuration_report_for_host, run_owned_plugin_mutation,
};
use nemo_relay_diagnostics::Diagnostics;
use nemo_relay_runtime::api::runtime::subscriber_dispatcher::{
    DispatchDiagnosticsLease, attach_dispatch_diagnostics,
};

use super::native::load_native_plugins_with_trust;
use super::trust::DynamicPluginLoadTrust;
use super::{
    DynamicPluginKind, DynamicPluginTeardownOutcome, NativePluginActivation, NativePluginLoadSpec,
    PluginHostReport, resolve_plugin_host_config,
};
use crate::{VerifiedWorkerSnapshot, WorkerSnapshotVerifier};

use super::worker::prepare_worker_plugins_with_trust;
use super::{RequiredWorkerHealth, WorkerPluginActivation, WorkerPluginLoadSpec};

/// Embedded startup configuration. Service settings are not plugin component
/// configuration and never enter plugin fingerprints or legacy reports.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PluginHostConfig {
    /// Existing plugin configuration overlay.
    #[serde(flatten)]
    pub plugins: PluginConfig,
    /// Highest-precedence complete service settings; omitted uses file layers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub diagnostics: Option<nemo_relay_diagnostics::DiagnosticsSettings>,
}
impl From<PluginConfig> for PluginHostConfig {
    fn from(plugins: PluginConfig) -> Self {
        Self {
            plugins,
            diagnostics: None,
        }
    }
}

/// Initializes the process-wide static and dynamic plugin host.
///
/// The returned handle must remain alive while any plugin-provided callback can
/// run. Closing or dropping it unregisters components before unloading dynamic
/// runtimes.
/// Workers are authenticated and validated before component initialization.
/// Their `Register` RPC runs when the worker component activates, after earlier
/// static components have installed their runtime registrations.
pub async fn initialize(
    config: impl Into<PluginHostConfig>,
    additional_plugins_toml: Option<PathBuf>,
) -> Result<PluginHostActivation> {
    let config = config.into();
    let prepared =
        super::configuration::PreparedPluginHostConfig::load(additional_plugins_toml.as_deref())?;
    let settings = prepared.diagnostic_settings(config.diagnostics)?;
    let context = nemo_relay_diagnostics::embedded::start(settings).map_err(|error| {
        crate::PluginError::InvalidConfig(format!("diagnostics: {}", error.reason()))
    })?;
    let resolved = prepared.resolve(
        config.plugins,
        additional_plugins_toml.as_deref(),
        true,
        Some(context),
    )?;
    activate_resolved(resolved, context).await
}

/// Initializes the plugin host using an explicitly selected diagnostic context.
///
/// Configuration inheritance and common component activation use this same
/// context. Discovery and validation APIs do not consume the process default.
/// Diagnostic admission is best-effort and never changes plugin execution or
/// legacy report results. Native and worker producers receive this context
/// through the owned activation lifecycle.
pub async fn initialize_with_diagnostics(
    config: PluginConfig,
    additional_plugins_toml: Option<PathBuf>,
    diagnostic_context: &Diagnostics,
) -> Result<PluginHostActivation> {
    let resolved = resolve_plugin_host_config(
        config,
        additional_plugins_toml.as_deref(),
        Some(diagnostic_context),
    )?;
    activate_resolved(resolved, diagnostic_context).await
}

async fn activate_resolved(
    resolved: super::configuration::ResolvedPluginHostConfig,
    diagnostic_context: &Diagnostics,
) -> Result<PluginHostActivation> {
    let mut dynamic_reports: Vec<_> = resolved
        .dynamic_reports
        .into_iter()
        .map(|entry| entry.report)
        .collect();
    let config_paths = resolved.config_paths;
    let resolved_config = resolved.resolved_config;
    let (mut activation, config_report) = PluginHostActivation::activate_validated(
        resolved.config,
        resolved.dynamic_plugins,
        resolved.diagnostics,
        resolved.load_trust,
        resolved.native_artifacts,
        WorkerSnapshots::default(),
        diagnostic_context.clone(),
    )
    .await?;
    for update in activation.report.dynamic_plugins.drain(..) {
        if let Some(report) = dynamic_reports
            .iter_mut()
            .find(|report| report.plugin_id == update.plugin_id)
        {
            *report = update;
        }
    }
    activation.report = PluginHostReport {
        config: config_report,
        dynamic_plugins: dynamic_reports,
        config_paths,
        resolved_config,
    };
    Ok(activation)
}

/// One dynamic plugin component to load and activate in an embedding host.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, schemars::JsonSchema)]
pub struct VerifiedDynamicPluginSpec {
    /// Expected plugin identifier from the authored manifest.
    pub plugin_id: String,
    /// Plugin execution lane.
    pub kind: DynamicPluginKind,
    /// Path or reference to the authored `relay-plugin.toml`.
    pub manifest_ref: String,
    /// Relay-managed runtime environment used by Python workers.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub environment_ref: Option<String>,
    /// Component-local configuration passed to the dynamically loaded plugin.
    #[serde(default)]
    pub config: Map<String, Json>,
}

#[derive(Default)]
struct WorkerSnapshots {
    by_plugin_id: HashMap<String, VerifiedWorkerSnapshot>,
    allow_verified: bool,
}

/// Owns one process-wide dynamic plugin configuration and its loaded runtimes.
///
/// The activation keeps native libraries and worker processes alive until after
/// all callbacks and subscribers registered from them have been removed. Only
/// one activation may exist in a process at a time.
#[must_use = "dropping the activation clears and unloads its dynamic plugins"]
pub struct PluginHostActivation {
    active: bool,
    report: PluginHostReport,
    native: Option<NativePluginActivation>,
    worker: Option<WorkerPluginActivation>,
    dispatch_diagnostics: Option<DispatchDiagnosticsLease>,
    claim: Option<PluginHostLease>,
}

impl PluginHostActivation {
    /// Activates an already-resolved static configuration under the same owned
    /// process-wide lease as dynamic hosts.
    ///
    /// This is for callers that deliberately resolved their own configuration
    /// layers before entering core. Normal embeddings should use
    /// [`initialize`] so core owns discovery and policy resolution.
    pub(crate) async fn initialize_exact(config: PluginConfig) -> Result<Self> {
        let resolved_config = super::sanitized_plugin_config(&config);
        let (mut activation, report) = Self::activate_validated(
            config,
            Vec::new(),
            Vec::new(),
            HashMap::new(),
            Vec::new(),
            WorkerSnapshots::default(),
            Diagnostics::process_default().clone(),
        )
        .await?;
        activation.report = PluginHostReport {
            config: report,
            dynamic_plugins: Vec::new(),
            config_paths: Vec::new(),
            resolved_config,
        };
        Ok(activation)
    }

    /// Activates CLI-verified runtime artifacts under the core-owned lease.
    ///
    /// This internal integration hook exists solely for the CLI's managed
    /// Python-environment attestation. Bindings and embedding applications use
    /// [`initialize`].
    pub(crate) async fn initialize_with_verified_specs<I>(
        config: PluginConfig,
        dynamic_plugins: I,
    ) -> Result<(Self, ConfigReport)>
    where
        I: IntoIterator<Item = VerifiedDynamicPluginSpec>,
    {
        Self::initialize_with_worker_snapshots(config, dynamic_plugins, HashMap::new()).await
    }

    pub(crate) async fn initialize_with_worker_snapshot_verifiers<I>(
        config: PluginConfig,
        dynamic_plugins: I,
        verifiers: HashMap<String, WorkerSnapshotVerifier>,
    ) -> Result<(Self, ConfigReport)>
    where
        I: IntoIterator<Item = VerifiedDynamicPluginSpec>,
    {
        let snapshots = verifiers
            .into_iter()
            .map(|(id, verify)| {
                (
                    id,
                    VerifiedWorkerSnapshot {
                        verify,
                        worker_path: None,
                    },
                )
            })
            .collect();
        Self::initialize_with_worker_snapshots(config, dynamic_plugins, snapshots).await
    }

    pub(crate) async fn initialize_with_worker_snapshots<I>(
        config: PluginConfig,
        dynamic_plugins: I,
        worker_snapshots: HashMap<String, VerifiedWorkerSnapshot>,
    ) -> Result<(Self, ConfigReport)>
    where
        I: IntoIterator<Item = VerifiedDynamicPluginSpec>,
    {
        let dynamic_plugins = dynamic_plugins.into_iter().collect::<Vec<_>>();
        validate_dynamic_plugin_specs(&dynamic_plugins)?;
        let resolved_config = super::sanitized_plugin_config(&config);
        let (mut activation, report) = Self::activate_validated(
            config,
            dynamic_plugins,
            Vec::new(),
            HashMap::new(),
            Vec::new(),
            WorkerSnapshots {
                by_plugin_id: worker_snapshots,
                allow_verified: true,
            },
            Diagnostics::process_default().clone(),
        )
        .await?;
        activation.report = PluginHostReport {
            config: report.clone(),
            dynamic_plugins: Vec::new(),
            config_paths: Vec::new(),
            resolved_config,
        };
        Ok((activation, report))
    }

    async fn activate_validated(
        config: PluginConfig,
        dynamic_plugins: Vec<VerifiedDynamicPluginSpec>,
        diagnostics: Vec<crate::ConfigDiagnostic>,
        load_trust: HashMap<String, DynamicPluginLoadTrust>,
        native_artifacts: Vec<super::native::PreparedNativePlugin>,
        worker_snapshots: WorkerSnapshots,
        diagnostic_context: Diagnostics,
    ) -> Result<(Self, ConfigReport)> {
        run_owned_plugin_mutation("dynamic plugin activation", move || async move {
            Self::activate_inner(
                config,
                dynamic_plugins,
                diagnostics,
                load_trust,
                native_artifacts,
                worker_snapshots,
                diagnostic_context,
            )
            .await
        })
        .await
    }

    async fn activate_inner(
        mut config: PluginConfig,
        dynamic_plugins: Vec<VerifiedDynamicPluginSpec>,
        diagnostics: Vec<crate::ConfigDiagnostic>,
        load_trust: HashMap<String, DynamicPluginLoadTrust>,
        native_artifacts: Vec<super::native::PreparedNativePlugin>,
        worker_snapshots: WorkerSnapshots,
        diagnostic_context: Diagnostics,
    ) -> Result<(Self, ConfigReport)> {
        let dynamic_plugin_count = dynamic_plugins.len();
        log::info!(
            target: "nemo_relay.plugin",
            event = "dynamic_plugin_activation_started",
            plugin_count = dynamic_plugin_count;
            "Dynamic plugin activation started"
        );
        let claim = acquire_plugin_host_lease()?;
        let dispatch_diagnostics = attach_dispatch_diagnostics(&diagnostic_context)
            .map_err(|error| crate::PluginError::Conflict(error.to_string()))?;

        // Builtin registration is cached process-wide. It must complete before
        // a dynamic plugin can claim a reserved builtin kind and permanently
        // cache a failed builtin registration attempt.
        ensure_builtin_plugins_registered()?;

        let mut load_reports = Vec::new();
        let native_specs = dynamic_plugins
            .iter()
            .filter(|plugin| plugin.kind == DynamicPluginKind::RustDynamic)
            .map(|plugin| NativePluginLoadSpec {
                plugin_id: plugin.plugin_id.clone(),
                manifest_ref: plugin.manifest_ref.clone(),
            })
            .collect::<Vec<_>>();
        let native = (!native_specs.is_empty())
            .then(|| {
                load_native_plugins_with_trust(
                    native_specs,
                    &load_trust,
                    &mut load_reports,
                    native_artifacts,
                    &diagnostic_context,
                )
                .map_err(|error| plugin_error_context("native plugin load failed", error))
            })
            .transpose()?;

        let worker = {
            // Register can discover and gate preceding static subscribers. Only
            // prepare workers here; their adapters register during initialization.
            let worker_specs = dynamic_plugins
                .iter()
                .filter(|plugin| plugin.kind == DynamicPluginKind::Worker)
                .map(|plugin| WorkerPluginLoadSpec {
                    plugin_id: plugin.plugin_id.clone(),
                    manifest_ref: plugin.manifest_ref.clone(),
                    environment_ref: plugin.environment_ref.clone(),
                    config: plugin.config.clone(),
                })
                .collect::<Vec<_>>();
            (!worker_specs.is_empty())
                .then(|| {
                    prepare_worker_plugins_with_trust(
                        worker_specs,
                        &load_trust,
                        &worker_snapshots.by_plugin_id,
                        &mut load_reports,
                        &diagnostic_context,
                        worker_snapshots.allow_verified,
                    )
                    .map_err(|error| plugin_error_context("worker plugin load failed", error))
                })
                .transpose()?
        };

        config.components.extend(
            dynamic_plugins
                .into_iter()
                .filter(|plugin| {
                    !load_reports
                        .iter()
                        .any(|report| !report.selected && report.plugin_id == plugin.plugin_id)
                })
                .map(|plugin| PluginComponentSpec {
                    kind: plugin.plugin_id,
                    enabled: true,
                    config: plugin.config,
                }),
        );
        let rollback_failures = Arc::new(Mutex::new(Vec::new()));
        let owner_id = claim.owner_id();
        let initialization = tokio::spawn(initialize_plugins_exact_for_host(
            config,
            owner_id,
            Arc::clone(&rollback_failures),
            diagnostics,
            diagnostic_context,
        ))
        .await
        .map_err(|error| {
            crate::PluginError::Internal(format!(
                "dynamic plugin initialization task failed: {error}"
            ))
        });
        let report = match initialization.and_then(|result| result) {
            Ok(report) => report,
            Err(error) => {
                let failures = rollback_failures
                    .lock()
                    .map(|failures| failures.clone())
                    .unwrap_or_else(|lock_error| {
                        vec![format!("rollback failure lock poisoned: {lock_error}")]
                    });
                if failures.is_empty() {
                    return Err(error);
                }
                log::error!(
                    target: "nemo_relay.plugin",
                    event = "plugin_rollback_failed",
                    plugin_count = dynamic_plugin_count,
                    failure_count = failures.len();
                    "Dynamic plugin activation rollback was incomplete"
                );
                if let Some(native) = native {
                    std::mem::forget(native);
                }
                if let Some(worker) = worker {
                    std::mem::forget(worker);
                }
                std::mem::forget(dispatch_diagnostics);
                std::mem::forget(claim);
                return Err(crate::PluginError::RegistrationFailed(format!(
                    concat!(
                        "{}; activation rollback was incomplete: {}; the loaded runtimes ",
                        "were retained because callbacks may remain registered"
                    ),
                    error,
                    failures.join("; ")
                )));
            }
        };

        let activated_plugin_count = dynamic_plugin_count
            - load_reports
                .iter()
                .filter(|report| !report.selected)
                .count();
        log::info!(
            target: "nemo_relay.plugin",
            event = "dynamic_plugin_activated",
            plugin_count = activated_plugin_count;
            "Dynamic plugins activated"
        );
        Ok((
            Self {
                active: true,
                report: PluginHostReport {
                    dynamic_plugins: load_reports,
                    ..PluginHostReport::default()
                },
                native,
                worker,
                dispatch_diagnostics,
                claim: Some(claim),
            },
            report,
        ))
    }

    /// Returns whether this activation handle has not begun teardown.
    ///
    /// Failed teardown leaves the handle active so [`Self::close`] can retry.
    pub fn is_active(&self) -> bool {
        self.active
    }

    /// Tracks the readiness of worker components selected by plugin ID.
    pub fn required_worker_health(
        &self,
        is_required: impl Fn(&str) -> bool,
    ) -> RequiredWorkerHealth {
        self.worker
            .as_ref()
            .map_or_else(RequiredWorkerHealth::default, |worker| {
                worker.required_worker_health(is_required)
            })
    }

    /// Returns the host report, including runtime and teardown diagnostics
    /// observed so far.
    pub fn report(&self) -> PluginHostReport {
        let mut report = self.report.clone();
        if self.active
            && let Some(claim) = &self.claim
            && let Ok(Some(config)) = plugin_configuration_report_for_host(claim.owner_id())
        {
            report.config = config;
        }
        report
    }

    /// Deterministically tears down static registrations and dynamic runtimes.
    pub fn close(&mut self) -> Result<()> {
        self.clear_inner()
    }

    fn clear_inner(&mut self) -> Result<()> {
        if !self.active {
            return Ok(());
        }
        let outcome = self
            .claim
            .as_ref()
            .map(|claim| clear_plugin_configuration_for_host(claim.owner_id()))
            .unwrap_or(crate::PluginHostClearOutcome {
                result: Ok(()),
                callbacks_cleared: true,
                report: None,
            });
        if let Some(report) = outcome.report {
            self.report.config = report;
        }
        let mut errors = outcome
            .result
            .err()
            .map(|error| vec![error.to_string()])
            .unwrap_or_default();
        if !outcome.callbacks_cleared {
            return Err(retained_runtime_error(errors));
        }

        let mut runtime_outcome = DynamicPluginTeardownOutcome::success();
        if let Some(native) = &mut self.native {
            runtime_outcome.merge(native.deregister_plugin_kinds_checked());
        }
        if let Some(worker) = &mut self.worker {
            runtime_outcome.merge(worker.deregister_plugin_kinds_checked());
        }

        // A worker cannot be stopped while its registry adapter might still be
        // callable. Only begin process shutdown once every kind is known to be
        // absent from the registry.
        if runtime_outcome.safe_to_unload
            && let Some(worker) = &self.worker
        {
            runtime_outcome.merge(worker.shutdown_plugins_checked());
        }
        errors.extend(runtime_outcome.errors);

        if !runtime_outcome.safe_to_unload {
            return Err(retained_runtime_error(errors));
        }

        // Callback removal and kind deregistration are now complete. Dropping
        // the activations unloads libraries and runtimes before releasing the
        // process-wide host claim.
        self.native.take();
        self.worker.take();
        self.dispatch_diagnostics.take();
        self.claim.take();
        self.active = false;

        if errors.is_empty() {
            log::info!(
                target: "nemo_relay.plugin",
                event = "dynamic_plugin_cleared";
                "Dynamic plugin activation cleared"
            );
            Ok(())
        } else {
            Err(crate::PluginError::RegistrationFailed(format!(
                "dynamic plugin teardown failed: {}",
                errors.join("; ")
            )))
        }
    }

    fn retain_loaded_runtimes(&mut self) {
        if let Some(native) = self.native.take() {
            std::mem::forget(native);
        }
        if let Some(worker) = self.worker.take() {
            std::mem::forget(worker);
        }
        if let Some(dispatch_diagnostics) = self.dispatch_diagnostics.take() {
            std::mem::forget(dispatch_diagnostics);
        }
        if let Some(claim) = self.claim.take() {
            std::mem::forget(claim);
        }
    }
}

fn validate_dynamic_plugin_specs(dynamic_plugins: &[VerifiedDynamicPluginSpec]) -> Result<()> {
    if dynamic_plugins.is_empty() {
        return Err(crate::PluginError::InvalidConfig(
            concat!(
                "dynamic plugin activation requires at least one dynamic plugin; ",
                "use plugin initialization for a static-only configuration"
            )
            .into(),
        ));
    }
    let mut plugin_ids = HashSet::with_capacity(dynamic_plugins.len());
    for plugin in dynamic_plugins {
        if !plugin_ids.insert(plugin.plugin_id.as_str()) {
            return Err(crate::PluginError::InvalidConfig(format!(
                "duplicate dynamic plugin id '{}'",
                plugin.plugin_id
            )));
        }
    }
    Ok(())
}

fn retained_runtime_error(errors: Vec<String>) -> crate::PluginError {
    crate::PluginError::RegistrationFailed(format!(
        concat!(
            "{}; the loaded runtimes and activation owner were retained because safe ",
            "unloading could not be proven"
        ),
        if errors.is_empty() {
            "dynamic plugin teardown was incomplete".into()
        } else {
            errors.join("; ")
        }
    ))
}

fn plugin_error_context(prefix: &str, error: crate::PluginError) -> crate::PluginError {
    use crate::PluginError;

    match error {
        PluginError::InvalidConfig(message) => {
            PluginError::InvalidConfig(format!("{prefix}: {message}"))
        }
        PluginError::Conflict(message) => PluginError::Conflict(format!("{prefix}: {message}")),
        PluginError::NotFound(message) => PluginError::NotFound(format!("{prefix}: {message}")),
        PluginError::Serialization(error) => {
            PluginError::Internal(format!("{prefix}: serialization error: {error}"))
        }
        PluginError::Internal(message) => PluginError::Internal(format!("{prefix}: {message}")),
        PluginError::RegistrationFailed(message) => {
            PluginError::RegistrationFailed(format!("{prefix}: {message}"))
        }
    }
}

impl Drop for PluginHostActivation {
    fn drop(&mut self) {
        if self.clear_inner().is_err() {
            // No owner remains to retry. Keep any code and process-wide claim
            // alive rather than unload a runtime with reachable callbacks.
            self.retain_loaded_runtimes();
            self.active = false;
            log::error!(
                target: "nemo_relay.plugin",
                event = "plugin_cleanup_failed",
                cleanup = "dynamic_activation_drop";
                "Dynamic plugin activation cleanup failed during drop"
            );
        }
    }
}

#[cfg(test)]
#[path = "../../tests/unit/plugin_dynamic_host_tests.rs"]
mod tests;
