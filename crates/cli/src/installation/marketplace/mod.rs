// SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

//! Local marketplace installer for Claude Code and Codex plugins.

mod assets;
pub(crate) mod host;
mod setup;
mod spec;
pub(crate) mod state;

pub(crate) use spec::{MarketplaceHost, PluginSetupSnapshot, RegistrationCleanup};

use std::collections::HashMap;
use std::fs;
use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::time::Duration;

use serde::Serialize;
use serde_json::{Value, json};

use crate::bootstrap::{
    FOREIGN_LISTENER_REMEDIATION, INCOMPATIBLE_GATEWAY_REMEDIATION, foreign_listener_message,
    incompatible_relay_message, startup_failure,
};
use crate::doctor::DoctorProbeMode;
use crate::error::CliError;
use crate::gateway::client::{RelayHealth, inspect_listener};
use crate::installation::generation::{
    GENERATION_FILE_NAME, GenerationRetirement, InstallGeneration,
};
use crate::installation::{InstallRequest, UninstallRequest};

use crate::installation::operation_lock::{DEFAULT_OPERATION_LOCK_TIMEOUT, PluginOperationLock};
use assets::{
    absolute_or_self, marketplace_manifest, plugin_hooks, plugin_manifest, plugin_mcp_config,
    write_plugin_marketplace, write_plugin_marketplace_for_generation,
};
use host::{
    CommandRunner, HostRegistrationReport, RealCommandRunner, host_registration_report,
    require_host_cli, require_relay, run_host_marketplace_registration,
    run_host_marketplace_removal, run_host_plugin_registration, run_host_plugin_removal,
    validate_relay_hook_forward, validate_relay_mcp,
};
use setup::{
    HostPluginSetupRunner, PluginSetupRunner, run_plugin_doctor_json,
    run_plugin_doctor_with_generation, run_plugin_setup_with_generation, run_plugin_uninstall,
};
#[cfg(test)]
use setup::{run_plugin_doctor, run_plugin_setup};
#[cfg(test)]
pub(crate) use state::register_managed_integration;
use state::{
    CanonicalizeOrSelf, HostRegistrationProgress, PluginInstallOptions, PluginLayout, PluginState,
    default_install_dir, mark_plugin_setup_installed, read_state, remove_path, state_path,
    write_state, write_state_for_host,
};

pub(super) use crate::bootstrap::DEFAULT_URL as DEFAULT_GATEWAY_URL;
pub(crate) const MARKETPLACE_NAME: &str = "nemo-relay-local";
pub(crate) const PLUGIN_NAME: &str = "nemo-relay-plugin";
pub(crate) const RELAY_COMMAND: &str = "nemo-relay";

fn default_operation_lock_dir() -> Result<PathBuf, String> {
    std::env::var_os("HOME")
        .or_else(|| std::env::var_os("USERPROFILE"))
        .map(PathBuf::from)
        .map(CanonicalizeOrSelf::canonicalize_or_self)
        .map(|home| home.join(".nemo-relay").join("plugin-operations"))
        .ok_or_else(|| {
            "cannot determine the per-user plugin operation lock directory; set HOME or USERPROFILE"
                .into()
        })
}

/// One non-mutating readiness check for an installed coding-agent plugin.
///
/// This is deliberately independent from the CLI doctor's status type so the installer can
/// expose its checks to both the focused and top-level doctor paths without coupling their
/// rendering concerns.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct HostPluginReadinessCheck {
    pub(crate) name: String,
    pub(crate) ok: bool,
    pub(crate) details: String,
}

/// Readiness state for one persistent coding-agent integration.
#[derive(Debug, Clone, Serialize)]
pub(crate) struct HostPluginReadiness {
    pub(crate) host: String,
    pub(crate) remediation: String,
    pub(crate) state_path: PathBuf,
    pub(crate) marketplace: Option<PathBuf>,
    pub(crate) plugin: Option<PathBuf>,
    pub(crate) checks: Vec<HostPluginReadinessCheck>,
    #[serde(skip_serializing)]
    pub(crate) relay: Option<PathBuf>,
    #[serde(skip_serializing)]
    pub(crate) host_plugin_registered: Option<bool>,
    #[serde(skip_serializing)]
    pub(crate) host_marketplace_registered: Option<bool>,
    #[serde(skip_serializing)]
    pub(crate) host_marketplace_unloadable: bool,
    #[serde(skip_serializing)]
    pub(crate) plugin_setup: Option<Value>,
}

impl HostPluginReadiness {
    pub(crate) fn ok(&self) -> bool {
        self.checks.iter().all(|check| check.ok)
    }

    pub(crate) fn push(&mut self, name: impl Into<String>, result: Result<String, String>) {
        match result {
            Ok(details) => self.checks.push(HostPluginReadinessCheck {
                name: name.into(),
                ok: true,
                details,
            }),
            Err(details) => self.checks.push(HostPluginReadinessCheck {
                name: name.into(),
                ok: false,
                details,
            }),
        }
    }
}

pub(crate) fn marketplace_state_path(host: impl MarketplaceHost, install_dir: &Path) -> PathBuf {
    state_path(host, install_dir)
}

pub(crate) fn marketplace_install_roots(
    host: impl MarketplaceHost,
    install_dir: &Path,
) -> (PathBuf, PathBuf) {
    let layout = PluginLayout::new(host, install_dir);
    (layout.marketplace_root, layout.plugin_root)
}

pub(crate) fn registered_install_dirs(host: impl MarketplaceHost) -> Result<Vec<PathBuf>, String> {
    state::registered_install_dirs(host)
}

/// Check prerequisites before retiring any MCP generation for a refresh.
pub(crate) fn prepare_integrations_for_refresh<H>(
    targets: &[(H, PathBuf)],
) -> Result<RefreshIntegrationsPreflight<H>, CliError>
where
    H: MarketplaceHost + Eq + std::hash::Hash + Copy,
{
    prepare_integrations_for_refresh_with_runner(targets, &RealCommandRunner)
}

fn prepare_integrations_for_refresh_with_runner<H>(
    targets: &[(H, PathBuf)],
    runner: &dyn CommandRunner,
) -> Result<RefreshIntegrationsPreflight<H>, CliError>
where
    H: MarketplaceHost + Eq + std::hash::Hash + Copy,
{
    validate_integrations_for_refresh_with_runner(targets, runner)?;
    retire_integrations_for_refresh(targets)
}

fn validate_integrations_for_refresh_with_runner<H>(
    targets: &[(H, PathBuf)],
    runner: &dyn CommandRunner,
) -> Result<(), CliError>
where
    H: MarketplaceHost + Copy,
{
    for (host, install_dir) in targets {
        let options = PluginInstallOptions {
            install_dir: install_dir.clone(),
            operation_lock_dir: PathBuf::new(),
            force: true,
            dry_run: false,
            skip_doctor: false,
        };
        let relay = require_relay(&options, runner).map_err(CliError::Install)?;
        validate_relay_hook_forward(&relay, &options, runner).map_err(CliError::Install)?;
        validate_relay_mcp(&relay, &options, runner).map_err(CliError::Install)?;
        require_host_cli(*host, &options, runner).map_err(CliError::Install)?;
        host::validate_host_version(*host, &options, runner).map_err(CliError::Install)?;
    }
    Ok(())
}

/// Retire every selected MCP generation before a refresh can stop the shared gateway.
///
/// Each retirement retains its original marker until the corresponding replacement succeeds.
/// A preflight or replacement failure restores every affected marker, while retired markers
/// prevent old MCP clients from recovering the gateway during the replacement window.
pub(crate) fn retire_integrations_for_refresh<H>(
    targets: &[(H, PathBuf)],
) -> Result<RefreshIntegrationsPreflight<H>, CliError>
where
    H: MarketplaceHost + Eq + std::hash::Hash + Copy,
{
    let operation_lock_dir = default_operation_lock_dir().map_err(CliError::Install)?;
    let mut host_locks = HashMap::new();
    let mut retirements = Vec::with_capacity(targets.len());
    for (host, install_dir) in targets {
        if !host_locks.contains_key(host) {
            let host_lock = PluginOperationLock::acquire(
                host.install_arg(),
                &operation_lock_dir,
                &operation_lock_dir,
                DEFAULT_OPERATION_LOCK_TIMEOUT,
            )
            .map_err(CliError::Install)?;
            host_locks.insert(*host, host_lock);
        }
        let _install_root_lock = PluginOperationLock::acquire_install_root(
            host.install_arg(),
            &operation_lock_dir,
            install_dir,
            DEFAULT_OPERATION_LOCK_TIMEOUT,
        )
        .map_err(CliError::Install)?;
        let layout = PluginLayout::new(*host, install_dir);
        let state = read_state(*host, install_dir).ok_or_else(|| {
            CliError::Install(format!(
                "missing persisted {} integration state at {}",
                host.label(),
                layout.state_path.display()
            ))
        })?;
        layout
            .validate_persisted_state(&state)
            .map_err(CliError::Install)?;
        // An orphaned state file names no live install, so there is no generation to retire and no
        // reason to fail the whole refresh. Leave the target to the forced install that follows,
        // which recovers it. A target with artifacts on disk still demands its fence below, so a
        // genuinely corrupt install keeps failing loudly.
        if !host.local_install_exists(
            &layout.marketplace_root,
            &layout.plugin_root,
            &layout.plugin_manifest,
            &layout.generation_fence,
        ) {
            continue;
        }
        let mut retirement = GenerationRetirement::acquire_for_plugin(
            &layout.generation_fence,
            &layout.generation_lock,
        )
        .map_err(|error| {
            CliError::Install(invalid_generation_fence_error(
                *host,
                &layout.generation_fence,
                &error,
            ))
        })?
        .ok_or_else(|| {
            CliError::Install(missing_generation_fence_error(
                *host,
                &layout.generation_fence,
            ))
        })?;
        retirement
            .invalidate_for_replacement()
            .map_err(CliError::Install)?;
        retirement
            .release_transaction_lock_for_refresh()
            .map_err(CliError::Install)?;
        retirements.push((*host, install_dir.clone(), retirement));
    }
    Ok(RefreshIntegrationsPreflight { retirements })
}

pub(crate) struct RefreshIntegrationsPreflight<H> {
    retirements: Vec<(H, PathBuf, GenerationRetirement)>,
}

impl<H> std::fmt::Debug for RefreshIntegrationsPreflight<H> {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter
            .debug_struct("RefreshIntegrationsPreflight")
            .field("retirement_count", &self.retirements.len())
            .finish()
    }
}

impl<H> RefreshIntegrationsPreflight<H>
where
    H: Eq,
{
    pub(crate) fn commit_target(&mut self, host: H, install_dir: &Path) {
        if let Some((_, _, retirement)) = self
            .retirements
            .iter_mut()
            .find(|(target_host, target_dir, _)| *target_host == host && target_dir == install_dir)
        {
            retirement.commit_replacement();
        }
    }

    pub(crate) fn restore_failed_target(
        &mut self,
        host: H,
        install_dir: &Path,
    ) -> Result<(), CliError> {
        let Some((_, _, retirement)) = self
            .retirements
            .iter_mut()
            .find(|(target_host, target_dir, _)| *target_host == host && target_dir == install_dir)
        else {
            return Ok(());
        };
        retirement
            .restore_after_rollback()
            .map_err(CliError::Install)
    }
}

pub(crate) fn collect_marketplace_readiness(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    probe_mode: DoctorProbeMode,
) -> HostPluginReadiness {
    let setup_runner = HostPluginSetupRunner::new(host);
    let mut readiness = collect_host_plugin_readiness(host, options, runner, &setup_runner);
    append_sidecar_health(
        &mut readiness,
        host.gateway_startup_remediation(),
        probe_mode,
    );
    readiness
}

pub(crate) fn install(
    host: impl MarketplaceHost,
    command: InstallRequest,
) -> Result<ExitCode, CliError> {
    let host_name = host.install_arg();
    log::info!(
        target: "nemo_relay.installation",
        event = "installation_started",
        host = host_name,
        dry_run = command.dry_run;
        "Plugin installation started"
    );
    let operation_lock_dir = if command.dry_run {
        PathBuf::new()
    } else {
        default_operation_lock_dir().map_err(CliError::Install)?
    };
    let options = PluginInstallOptions {
        install_dir: command
            .install_dir
            .unwrap_or_else(default_install_dir)
            .canonicalize_or_self(),
        operation_lock_dir,
        force: command.force,
        dry_run: command.dry_run,
        skip_doctor: command.skip_doctor,
    };
    let result = run_for_host(host, &options, install_host).inspect(|_| {
        if !command.dry_run
            && state::register_managed_integration(host, &options.install_dir).is_err()
        {
            log::warn!(
                target: "nemo_relay.installation",
                event = "managed_integration_registration_failed",
                host = host_name,
                error_kind = "registry";
                "Plugin installation completed but automatic refresh registration failed"
            );
        }
    });
    match &result {
        Ok(_) => log::info!(
            target: "nemo_relay.installation",
            event = "installation_completed",
            host = host_name;
            "Plugin installation completed"
        ),
        Err(error) => log::error!(
            target: "nemo_relay.installation",
            event = "installation_failed",
            host = host_name,
            error_kind = error.log_kind();
            "Plugin installation failed"
        ),
    }
    result
}

pub(crate) fn uninstall(
    host: impl MarketplaceHost,
    command: UninstallRequest,
) -> Result<ExitCode, CliError> {
    let host_name = host.install_arg();
    log::info!(
        target: "nemo_relay.installation",
        event = "uninstallation_started",
        host = host_name,
        dry_run = command.dry_run;
        "Plugin uninstallation started"
    );
    let operation_lock_dir = if command.dry_run {
        PathBuf::new()
    } else {
        default_operation_lock_dir().map_err(CliError::Install)?
    };
    let options = PluginInstallOptions {
        install_dir: command
            .install_dir
            .unwrap_or_else(default_install_dir)
            .canonicalize_or_self(),
        operation_lock_dir,
        force: command.force,
        dry_run: command.dry_run,
        skip_doctor: true,
    };
    let result = run_for_host(host, &options, uninstall_host);
    match &result {
        Ok(_) => log::info!(
            target: "nemo_relay.installation",
            event = "uninstallation_completed",
            host = host_name;
            "Plugin uninstallation completed"
        ),
        Err(error) => log::error!(
            target: "nemo_relay.installation",
            event = "uninstallation_failed",
            host = host_name,
            error_kind = error.log_kind();
            "Plugin uninstallation failed"
        ),
    }
    result
}

pub(crate) fn plugin_doctor_options(install_dir: Option<PathBuf>) -> PluginInstallOptions {
    PluginInstallOptions {
        install_dir: install_dir
            .unwrap_or_else(default_install_dir)
            .canonicalize_or_self(),
        operation_lock_dir: PathBuf::new(),
        force: false,
        dry_run: false,
        skip_doctor: true,
    }
}

pub(crate) fn doctor_marketplace_integration(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    probe_mode: DoctorProbeMode,
) -> Result<(), CliError> {
    let readiness = collect_marketplace_readiness(host, options, &RealCommandRunner, probe_mode);
    print_host_readiness(host, &readiness).map_err(CliError::Install)
}

fn run_for_host<H, F>(
    host: H,
    options: &PluginInstallOptions,
    mut action: F,
) -> Result<ExitCode, CliError>
where
    H: MarketplaceHost,
    F: FnMut(
        H,
        &PluginInstallOptions,
        &dyn CommandRunner,
        &dyn PluginSetupRunner,
    ) -> Result<(), String>,
{
    let runner = RealCommandRunner;
    let setup_runner = HostPluginSetupRunner::new(host);
    action(host, options, &runner, &setup_runner).map_err(CliError::Install)?;
    Ok(ExitCode::SUCCESS)
}

pub(crate) fn doctor_marketplace_report(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    probe_mode: DoctorProbeMode,
) -> Value {
    let readiness = collect_marketplace_readiness(host, options, &RealCommandRunner, probe_mode);
    host_readiness_json(&readiness)
}

pub(crate) fn default_marketplace_install_dir() -> PathBuf {
    default_install_dir().canonicalize_or_self()
}

/// Returns whether deterministic Relay artifacts for the host still exist locally.
pub(crate) fn local_install_exists(host: impl MarketplaceHost, install_dir: &Path) -> bool {
    let layout = PluginLayout::new(host, install_dir);
    layout.marketplace_root.exists() || layout.generation_lock.exists()
}

/// Returns whether force cleanup has a local artifact or live host registration to remove.
pub(crate) fn force_cleanup_target_exists(host: impl MarketplaceHost, install_dir: &Path) -> bool {
    force_cleanup_target_exists_with_runner(host, install_dir, &RealCommandRunner)
}

fn force_cleanup_target_exists_with_runner(
    host: impl MarketplaceHost,
    install_dir: &Path,
    runner: &dyn CommandRunner,
) -> bool {
    if local_install_exists(host, install_dir) {
        return true;
    }
    let options = PluginInstallOptions {
        install_dir: install_dir.to_path_buf(),
        operation_lock_dir: PathBuf::new(),
        force: true,
        dry_run: false,
        skip_doctor: true,
    };
    host_registration_report(host, &options, runner).is_ok_and(|registration| {
        registration.host_plugin_may_be_registered() || registration.host_marketplace_registered
    })
}

pub(crate) fn persisted_state_exists(host: impl MarketplaceHost, install_dir: &Path) -> bool {
    state_path(host, install_dir).exists()
}

fn install_host(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
) -> Result<(), String> {
    install_host_with_operation_timeout(
        host,
        options,
        runner,
        setup_runner,
        DEFAULT_OPERATION_LOCK_TIMEOUT,
    )
}

fn install_host_with_operation_timeout(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
    lock_timeout: Duration,
) -> Result<(), String> {
    let _operation_lock = (!options.dry_run)
        .then(|| {
            PluginOperationLock::acquire(
                host.install_arg(),
                &options.operation_lock_dir,
                &options.install_dir,
                lock_timeout,
            )
        })
        .transpose()?;
    install_host_locked(host, options, runner, setup_runner)
}

fn install_host_locked(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
) -> Result<(), String> {
    let relay = require_relay(options, runner)?;
    validate_relay_hook_forward(&relay, options, runner)?;
    validate_relay_mcp(&relay, options, runner)?;
    require_host_cli(host, options, runner)?;
    host::validate_host_version(host, options, runner)?;
    let layout = PluginLayout::new(host, &options.install_dir);
    let context = InstallPhaseContext {
        host,
        options,
        runner,
        setup_runner,
        layout: &layout,
    };
    let mut transaction = prepare_install_transaction(&context, &relay)?;
    install_marketplace_content(&context, &relay, &mut transaction)?;
    write_install_state(&context, &mut transaction)?;
    finish_install_registration(&context, &mut transaction)?;
    if let Some(snapshot) = transaction.force_snapshot {
        snapshot.commit(&layout.generation_lock);
    }
    println!(
        "installed {} plugin marketplace at {}",
        host.label(),
        layout.marketplace_root.display()
    );
    Ok(())
}

struct InstallPhaseContext<'a, H: MarketplaceHost> {
    host: H,
    layout: &'a PluginLayout,
    options: &'a PluginInstallOptions,
    runner: &'a dyn CommandRunner,
    setup_runner: &'a dyn PluginSetupRunner,
}

struct InstallTransactionState {
    staged: Option<StagedPluginMarketplace>,
    force_snapshot: Option<ForceInstallSnapshot>,
    replacement_generation_lock: Option<ReplacementGenerationLock>,
}

fn prepare_install_transaction<H: MarketplaceHost>(
    context: &InstallPhaseContext<'_, H>,
    relay: &Path,
) -> Result<InstallTransactionState, String> {
    let host = context.host;
    let layout = context.layout;
    let options = context.options;
    let runner = context.runner;
    let setup_runner = context.setup_runner;
    let plugin_preflight = if !options.dry_run {
        Some(prepare_plugin_install(host, layout, options, runner)?)
    } else {
        None
    };
    if !options.force
        && plugin_preflight.as_ref().is_some_and(|preflight| {
            preflight.previous_install_exists || preflight.previous_state_exists
        })
    {
        return Err(existing_plugin_install_requires_force_error(host));
    }
    if options.force && !options.dry_run {
        return prepare_forced_install_transaction(
            host,
            relay,
            layout,
            options,
            runner,
            setup_runner,
            plugin_preflight.expect("MCP plugin force install has preflight state"),
        );
    }
    Ok(InstallTransactionState {
        staged: None,
        force_snapshot: None,
        replacement_generation_lock: None,
    })
}

fn prepare_forced_install_transaction<H: MarketplaceHost>(
    host: H,
    relay: &Path,
    layout: &PluginLayout,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
    preflight: PluginInstallPreflight,
) -> Result<InstallTransactionState, String> {
    let initialize_generation_lock = preflight
        .generation_retirement
        .as_ref()
        .map(|retirement| retirement.uses_lock_path(&layout.generation_lock))
        .transpose()?
        .is_none_or(|uses_lock_path| !uses_lock_path);
    let staged =
        stage_plugin_marketplace(host, relay, layout, initialize_generation_lock, options)?;
    let replacement_generation_lock = initialize_generation_lock
        .then(|| {
            acquire_replacement_generation_lock(
                host,
                &staged.layout.generation_fence,
                &layout.generation_lock,
                staged.generation_lock_created,
            )
        })
        .transpose()
        .inspect_err(|_| {
            staged.cleanup();
            if staged.generation_lock_created {
                remove_generation_lock_best_effort(&layout.generation_lock);
            }
        })?;
    let mut force_snapshot =
        begin_force_replacement(host, layout, preflight, options, runner, setup_runner)
            .inspect_err(|_| staged.cleanup())?;
    if let Err(error) = setup_runner.refresh_gateway() {
        staged.cleanup();
        return restore_force_replacement_after_error(
            host,
            layout,
            &mut force_snapshot,
            options,
            runner,
            setup_runner,
            error,
        );
    }
    Ok(InstallTransactionState {
        staged: Some(staged),
        force_snapshot: Some(force_snapshot),
        replacement_generation_lock,
    })
}

fn install_marketplace_content<H: MarketplaceHost>(
    context: &InstallPhaseContext<'_, H>,
    relay: &Path,
    transaction: &mut InstallTransactionState,
) -> Result<(), String> {
    let host = context.host;
    let layout = context.layout;
    let options = context.options;
    let runner = context.runner;
    let setup_runner = context.setup_runner;
    match transaction.staged.take() {
        Some(staged) => promote_staged_marketplace(
            host,
            layout,
            options,
            runner,
            setup_runner,
            transaction,
            &staged,
        ),
        None => install_unstaged_marketplace(
            host,
            layout,
            relay,
            options,
            runner,
            setup_runner,
            transaction,
        ),
    }
}

fn promote_staged_marketplace<H: MarketplaceHost>(
    host: H,
    layout: &PluginLayout,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
    transaction: &mut InstallTransactionState,
    staged: &StagedPluginMarketplace,
) -> Result<(), String> {
    if let Err(error) = staged.promote(layout) {
        staged.cleanup();
        return restore_force_replacement_after_error(
            host,
            layout,
            transaction
                .force_snapshot
                .as_mut()
                .expect("force snapshot exists"),
            options,
            runner,
            setup_runner,
            error,
        );
    }
    transaction
        .force_snapshot
        .as_mut()
        .expect("force snapshot exists")
        .replacement_promoted = true;
    if let Some(lock) = transaction.replacement_generation_lock.as_mut()
        && let Err(error) = lock.retarget_promoted_marker(&layout.generation_fence)
    {
        staged.cleanup();
        return restore_force_replacement_after_error(
            host,
            layout,
            transaction
                .force_snapshot
                .as_mut()
                .expect("force snapshot exists"),
            options,
            runner,
            setup_runner,
            error,
        );
    }
    staged.cleanup();
    Ok(())
}

fn install_unstaged_marketplace<H: MarketplaceHost>(
    host: H,
    layout: &PluginLayout,
    relay: &Path,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
    transaction: &mut InstallTransactionState,
) -> Result<(), String> {
    if options.force {
        force_cleanup_existing_install(host, layout, options, runner, setup_runner)?;
    }
    let generation_lock_created =
        !options.dry_run && generation_lock_is_absent(&layout.generation_lock);
    write_plugin_marketplace(host, layout, relay, options).map_err(|error| {
        cleanup_incomplete_marketplace(layout, options, generation_lock_created, error)
    })?;
    transaction.replacement_generation_lock = (!options.dry_run)
        .then(|| {
            acquire_replacement_generation_lock(
                host,
                &layout.generation_fence,
                &layout.generation_lock,
                generation_lock_created,
            )
        })
        .transpose()
        .map_err(|error| {
            cleanup_incomplete_marketplace(layout, options, generation_lock_created, error)
        })?;
    Ok(())
}

fn cleanup_incomplete_marketplace(
    layout: &PluginLayout,
    options: &PluginInstallOptions,
    generation_lock_created: bool,
    error: String,
) -> String {
    let cleanup_error = (!options.dry_run)
        .then(|| remove_path(&layout.marketplace_root, options).err())
        .flatten();
    if generation_lock_created {
        remove_generation_lock_best_effort(&layout.generation_lock);
    }
    cleanup_error.map_or(error.clone(), |cleanup_error| {
        format!(
            "{error}; additionally failed to remove the incomplete marketplace: {cleanup_error}"
        )
    })
}

fn write_install_state<H: MarketplaceHost>(
    context: &InstallPhaseContext<'_, H>,
    transaction: &mut InstallTransactionState,
) -> Result<(), String> {
    let host = context.host;
    let layout = context.layout;
    let options = context.options;
    let runner = context.runner;
    let setup_runner = context.setup_runner;
    if let Err(error) = write_state(layout, options) {
        let cleanup_committed = transaction.force_snapshot.as_ref().is_some_and(|snapshot| {
            snapshot.recoverable_dangling_marketplace && snapshot.cleanup_committed
        });
        let _replacement_retirement = if transaction.force_snapshot.is_some() {
            let existing_retirement = transaction
                .replacement_generation_lock
                .as_mut()
                .map(ReplacementGenerationLock::retirement_mut)
                .or_else(|| {
                    transaction
                        .force_snapshot
                        .as_mut()
                        .and_then(|snapshot| snapshot.generation_retirement.as_mut())
                });
            match retire_replacement_before_rollback(
                host,
                layout,
                options,
                setup_runner,
                existing_retirement,
                cleanup_committed,
            ) {
                Ok(retirement) => retirement,
                Err(retirement_error) => {
                    if cleanup_committed {
                        let retry_state = PluginState {
                            marketplace_root: layout.marketplace_root.clone(),
                            plugin_root: layout.plugin_root.clone(),
                            host_plugin_removed: true,
                            host_marketplace_removed: true,
                            plugin_setup_installed: false,
                            marker_absent_recovery: false,
                        };
                        let retry_error =
                            write_state_for_host(host, &retry_state, &options.install_dir, options)
                                .err();
                        return Err(retry_error.map_or_else(
                            || {
                                format!(
                                    "{error}; replacement remains fenced after rollback refresh failed: {retirement_error}"
                                )
                            },
                            |retry_error| {
                                format!(
                                    "{error}; replacement remains fenced after rollback refresh failed: {retirement_error}; additionally failed to persist retry state: {retry_error}"
                                )
                            },
                        ));
                    }
                    return Err(format!(
                        "{error}; refusing destructive rollback because the replacement MCP generation could not be retired: {retirement_error}"
                    ));
                }
            }
        } else {
            None
        };
        let cleanup_error = (!cleanup_committed)
            .then(|| remove_path(&layout.marketplace_root, options).err())
            .flatten();
        let restore_error = transaction.force_snapshot.as_mut().and_then(|snapshot| {
            restore_force_replacement(host, layout, snapshot, options, runner, setup_runner).err()
        });
        let errors = [cleanup_error, restore_error]
            .into_iter()
            .flatten()
            .collect::<Vec<_>>();
        if !errors.is_empty() {
            return Err(format!("{error}; additionally {}", errors.join("; ")));
        }
        return Err(error);
    }
    Ok(())
}

fn finish_install_registration<H: MarketplaceHost>(
    context: &InstallPhaseContext<'_, H>,
    transaction: &mut InstallTransactionState,
) -> Result<(), String> {
    let host = context.host;
    let layout = context.layout;
    let options = context.options;
    let runner = context.runner;
    let setup_runner = context.setup_runner;
    let mut registration = HostRegistrationProgress::default();
    let mut registration_state_uncertain = false;
    let mut setup_installed = false;
    if let Err(error) = run_install_registration(
        host,
        layout,
        options,
        runner,
        setup_runner,
        transaction,
        &mut registration,
        &mut registration_state_uncertain,
        &mut setup_installed,
    ) {
        return recover_failed_install_registration(
            host,
            layout,
            options,
            runner,
            setup_runner,
            transaction,
            registration,
            registration_state_uncertain,
            setup_installed,
            error,
        );
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn run_install_registration<H: MarketplaceHost>(
    host: H,
    layout: &PluginLayout,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
    transaction: &mut InstallTransactionState,
    registration: &mut HostRegistrationProgress,
    registration_state_uncertain: &mut bool,
    setup_installed: &mut bool,
) -> Result<(), String> {
    let generation_token = transaction
        .replacement_generation_lock
        .as_ref()
        .map(ReplacementGenerationLock::retirement)
        .or_else(|| {
            transaction
                .force_snapshot
                .as_ref()
                .and_then(|snapshot| snapshot.generation_retirement.as_ref())
        })
        .map(GenerationRetirement::active_visible_token)
        .transpose()?;
    if let Some(snapshot) = transaction.force_snapshot.as_mut() {
        snapshot.replacement_registration.host_marketplace_added = true;
    }
    run_host_marketplace_registration(host, &layout.marketplace_root, options, runner)
        .inspect_err(|_| {
            *registration_state_uncertain = true;
        })?;
    registration.host_marketplace_added = true;
    if let Some(snapshot) = transaction.force_snapshot.as_mut() {
        snapshot.replacement_registration.host_plugin_added = true;
    }
    run_host_plugin_registration(host, options, runner).inspect_err(|_| {
        *registration_state_uncertain = true;
    })?;
    registration.host_plugin_added = true;
    *setup_installed = host.setup_may_mutate_before_success();
    if let Some(snapshot) = transaction.force_snapshot.as_mut() {
        snapshot.replacement_setup_installed = *setup_installed;
    }
    run_plugin_setup_with_generation(
        host,
        layout,
        options,
        setup_runner,
        generation_token.as_deref(),
    )?;
    *setup_installed = true;
    if let Some(snapshot) = transaction.force_snapshot.as_mut() {
        snapshot.replacement_setup_installed = true;
    }
    mark_plugin_setup_installed(host, layout, options)?;
    if !options.skip_doctor {
        run_plugin_doctor_with_generation(
            host,
            &layout.plugin_root,
            options,
            setup_runner,
            generation_token.as_deref(),
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn recover_failed_install_registration<H: MarketplaceHost>(
    host: H,
    layout: &PluginLayout,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
    transaction: &mut InstallTransactionState,
    mut registration: HostRegistrationProgress,
    registration_state_uncertain: bool,
    setup_installed: bool,
    error: String,
) -> Result<(), String> {
    let cleanup_committed = transaction.force_snapshot.as_ref().is_some_and(|snapshot| {
        snapshot.recoverable_dangling_marketplace && snapshot.cleanup_committed
    });
    let mut recovery_errors = Vec::new();
    if registration_state_uncertain {
        match host_registration_report(host, options, runner) {
            Ok(observed) => {
                if let Some(observed_plugin_registered) = observed.host_plugin_registered {
                    registration.host_plugin_added |= observed_plugin_registered;
                } else if cleanup_committed {
                    recovery_errors.push(
                        "host plugin registration remained unknown after the replacement registration failed; cleanup was attempted conservatively"
                            .into(),
                    );
                } else {
                    return Err(format!(
                        "{error}; refusing destructive rollback because the host plugin registration state could not be determined after a registration command failed"
                    ));
                }
                registration.host_marketplace_added |= observed.host_marketplace_registered;
            }
            Err(report_error) if cleanup_committed => recovery_errors.push(format!(
                "host registration state could not be verified after the replacement registration failed, so cleanup was attempted conservatively: {report_error}"
            )),
            Err(report_error) => {
                return Err(format!(
                    "{error}; refusing destructive rollback because the host registration state could not be verified after a registration command failed: {report_error}"
                ));
            }
        }
    }
    retire_live_replacement_before_rollback(host, layout, options, setup_runner, transaction, &registration)
        .map_err(|retirement_error| {
            format!(
                "{error}; refusing destructive rollback because the replacement MCP generation could not be retired: {retirement_error}"
            )
        })?;
    if cleanup_committed {
        if let Some(snapshot) = transaction.force_snapshot.as_mut()
            && let Err(cleanup_error) =
                restore_force_replacement(host, layout, snapshot, options, runner, setup_runner)
        {
            recovery_errors.push(format!(
                "failed to preserve a clean forced-recovery retry state: {cleanup_error}"
            ));
        }
        return if recovery_errors.is_empty() {
            Err(error)
        } else {
            Err(format!(
                "{error}; additionally {}",
                recovery_errors.join("; ")
            ))
        };
    }
    let rollback_error = rollback_install(
        host,
        layout,
        registration,
        setup_installed,
        options,
        runner,
        setup_runner,
    )
    .err();
    let restore_error = transaction.force_snapshot.as_mut().and_then(|snapshot| {
        restore_force_replacement(host, layout, snapshot, options, runner, setup_runner).err()
    });
    let rollback_errors = [
        rollback_error.map(|error| format!("failed to roll back install: {error}")),
        restore_error.map(|error| format!("failed to restore previous install: {error}")),
    ]
    .into_iter()
    .flatten()
    .collect::<Vec<_>>();
    if rollback_errors.is_empty() {
        Err(error)
    } else {
        Err(format!(
            "{error}; additionally {}",
            rollback_errors.join("; ")
        ))
    }
}

fn retire_live_replacement_before_rollback<H: MarketplaceHost>(
    host: H,
    layout: &PluginLayout,
    options: &PluginInstallOptions,
    setup_runner: &dyn PluginSetupRunner,
    transaction: &mut InstallTransactionState,
    registration: &HostRegistrationProgress,
) -> Result<Option<GenerationRetirement>, String> {
    if transaction.force_snapshot.is_none() && !registration.host_plugin_added {
        return Ok(None);
    }
    let cleanup_committed = transaction.force_snapshot.as_ref().is_some_and(|snapshot| {
        snapshot.recoverable_dangling_marketplace && snapshot.cleanup_committed
    });
    let existing_retirement = transaction
        .replacement_generation_lock
        .as_mut()
        .map(ReplacementGenerationLock::retirement_mut)
        .or_else(|| {
            transaction
                .force_snapshot
                .as_mut()
                .and_then(|snapshot| snapshot.generation_retirement.as_mut())
        });
    retire_replacement_before_rollback(
        host,
        layout,
        options,
        setup_runner,
        existing_retirement,
        cleanup_committed,
    )
}

fn uninstall_host(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
) -> Result<(), String> {
    uninstall_host_with_operation_timeout(
        host,
        options,
        runner,
        setup_runner,
        DEFAULT_OPERATION_LOCK_TIMEOUT,
    )
}

fn uninstall_host_with_operation_timeout(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
    lock_timeout: Duration,
) -> Result<(), String> {
    let _operation_lock = (!options.dry_run)
        .then(|| {
            PluginOperationLock::acquire(
                host.install_arg(),
                &options.operation_lock_dir,
                &options.install_dir,
                lock_timeout,
            )
        })
        .transpose()?;
    if options.dry_run {
        return uninstall_host_locked(host, options, runner, setup_runner, None);
    }
    let layout = PluginLayout::new(host, &options.install_dir);
    let saved = fs::read(&layout.state_path)
        .ok()
        .and_then(|bytes| serde_json::from_slice::<Value>(&bytes).ok())
        .filter(|state| state["host"] == host.install_arg());
    let pending = saved
        .as_ref()
        .and_then(|state| state.get("pendingRegistrationCleanup"));
    let cleanup = match setup_runner.registration_cleanup(pending) {
        Ok(cleanup) => cleanup,
        Err(error) if options.force && pending.is_none() => {
            // An unreadable profile must not block independent local removal.
            return force_uninstall_host_locked(host, options, runner, setup_runner, Err(error));
        }
        Err(error) => return Err(error),
    };
    let resume = pending.is_some()
        && saved.as_ref().is_some_and(|state| {
            state.get("marketplaceRoot").is_none()
                || (state["hostUnregistered"] == true && state["pluginSetupInstalled"] == false)
        });
    if pending.is_some() && cleanup.is_none() {
        return Err("invalid pending settings cleanup".into());
    }
    if resume && path_is_absent_no_follow(&layout.marketplace_root, "marketplace root")? {
        // A later installation can own the same host keys in a different directory.
        // Offline retries can only prune empty containers, never remove registrations.
        let registered = if runner.resolve_executable(host.executable())?.is_some() {
            let report = host_registration_report(host, options, runner)?;
            report.host_plugin_may_be_registered() || report.host_marketplace_registered
        } else {
            !host.registration_settings_absent(DEFAULT_GATEWAY_URL)
        };
        if registered {
            return Err("pending settings cleanup conflicts with a live host registration".into());
        }
        // Persist the next attempt's recovery identity before touching settings.
        if let (Some(mut saved), Some(cleanup)) = (saved, &cleanup) {
            saved["pendingRegistrationCleanup"] = cleanup.progress.clone();
            state::write_json(&layout.state_path, &saved)?;
        }
    } else if resume && read_state(host, &options.install_dir).is_none() {
        return Err("pending settings cleanup conflicts with the current installation".into());
    } else {
        uninstall_host_locked(
            host,
            options,
            runner,
            setup_runner,
            cleanup.as_ref().map(|c| &c.progress),
        )?;
    }
    if setup_runner
        .unregister_managed_integration(&options.install_dir)
        .is_err()
    {
        log::warn!(
            target: "nemo_relay.installation",
            event = "managed_integration_unregistration_failed",
            host = host.install_arg(),
            error_kind = "registry";
            "Plugin uninstallation completed but automatic refresh cleanup failed"
        );
    }
    if let Some(cleanup) = cleanup {
        (cleanup.finish)().map_err(|error| format!(
            "{error}. Rerun `nemo-relay uninstall {}` with the same install directory to finish settings cleanup", host.install_arg()
        ))?;
        remove_path(&layout.state_path, options)?;
    }
    Ok(())
}

fn uninstall_host_locked(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
    cleanup: Option<&Value>,
) -> Result<(), String> {
    if options.force {
        return force_uninstall_host_locked(host, options, runner, setup_runner, Ok(cleanup));
    }
    let state = read_state(host, &options.install_dir);
    let layout = PluginLayout::new(host, &options.install_dir);
    if let Some(state) = state.as_ref() {
        layout.validate_persisted_state(state)?;
        if host.install_arg() == "codex" && state.marker_absent_recovery {
            return Err(dangling_marketplace_requires_force_error(host, "uninstall"));
        }
    }
    let plugin_root = state
        .as_ref()
        .map(|state| state.plugin_root.as_path())
        .unwrap_or(&layout.plugin_root);
    // Same rule, and the same predicate, as the install path: neither a state file that merely
    // parses nor a leftover generation lock is an install to retire. `retire_installed_generation`
    // still re-checks host registration when the fence is missing, so an install that lost its
    // marketplace root but stayed registered with the host is unaffected.
    let local_install_exists = host.local_install_exists(
        &layout.marketplace_root,
        plugin_root,
        &plugin_manifest_path(host, plugin_root),
        &plugin_root.join(GENERATION_FILE_NAME),
    );
    let mut generation_retirement = retire_installed_generation(
        host,
        &layout,
        plugin_root,
        local_install_exists,
        options,
        runner,
    )?;
    if let Some(retirement) = generation_retirement.as_mut() {
        retirement.invalidate_for_replacement().map_err(|error| {
            format!(
                "failed to retire installed MCP generation before uninstalling {}: {error}",
                plugin_root.display()
            )
        })?;
    }
    if !options.dry_run
        && let Err(error) = setup_runner.refresh_gateway()
    {
        if let Some(retirement) = generation_retirement.as_mut()
            && let Err(restore_error) = retirement.restore_after_rollback()
        {
            return Err(format!(
                "{error}; additionally failed to restore the installed MCP generation: {restore_error}"
            ));
        }
        return Err(error);
    }
    let retired_lock = generation_retirement
        .as_ref()
        .map(|retirement| retirement.lock_path().to_owned());
    if let Some(retirement) = generation_retirement.as_mut() {
        retirement.release_legacy_lock_for_tree_mutation()?;
        retirement.commit_replacement();
    }
    let result =
        uninstall_host_with_setup_override(host, options, runner, setup_runner, false, cleanup);
    if result.is_ok() {
        drop(generation_retirement);
        if let Some(lock_path) = retired_lock {
            remove_generation_lock_best_effort(&lock_path);
        }
    }
    result
}

/// Attempts every deterministic Relay-owned cleanup step and reports all failures together.
fn force_uninstall_host_locked(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
    cleanup: Result<Option<&Value>, String>,
) -> Result<(), String> {
    let layout = PluginLayout::new(host, &options.install_dir);
    if !options.dry_run && host.install_arg() == "codex" {
        if let Some(state) = read_state(host, &options.install_dir)
            && state.marker_absent_recovery
        {
            layout.validate_persisted_state(&state)?;
            let registration = host_registration_report(host, options, runner)?;
            let classification = classify_dangling_marketplace(host, &layout, &registration)?;
            validate_marker_absent_retry(host, &layout, &state, &registration, classification)?;
            let retirement = acquire_dangling_generation_retirement(host, &layout)?;
            return force_uninstall_dangling_marketplace_locked(
                host,
                &layout,
                retirement,
                options,
                runner,
                setup_runner,
                Some(registration),
            );
        }
        if let Ok(registration) = host_registration_report(host, options, runner) {
            match classify_dangling_marketplace(host, &layout, &registration)? {
                DanglingMarketplaceClassification::Recoverable => {
                    let retirement = acquire_dangling_generation_retirement(host, &layout)?;
                    return force_uninstall_dangling_marketplace_locked(
                        host,
                        &layout,
                        retirement,
                        options,
                        runner,
                        setup_runner,
                        Some(registration),
                    );
                }
                DanglingMarketplaceClassification::Unsafe => {
                    return Err(unsafe_dangling_marketplace_error(host));
                }
                DanglingMarketplaceClassification::NotDangling => {}
            }
        }
    }
    let mut errors = Vec::new();

    if !options.dry_run
        && let Err(error) = setup_runner.refresh_gateway()
    {
        errors.push(format!("failed to stop the Relay-owned gateway: {error}"));
    }
    let remove_state = match cleanup {
        Err(error) => {
            errors.push(format!("failed to inspect host settings: {error}"));
            false
        }
        Ok(progress) => {
            let removed =
                match run_plugin_uninstall(host, &layout.plugin_root, options, setup_runner) {
                    Ok(()) => true,
                    Err(error) => {
                        errors.push(format!("failed to remove Relay host setup: {error}"));
                        false
                    }
                };
            let mut state = PluginState {
                marketplace_root: layout.marketplace_root.clone(),
                plugin_root: layout.plugin_root.clone(),
                host_plugin_removed: false,
                host_marketplace_removed: false,
                plugin_setup_installed: !removed,
                marker_absent_recovery: false,
            };

            let checkpoint = |state: &PluginState| {
                if progress.is_some() {
                    state::write_uninstall_state(host, state, options, progress)?;
                }
                Ok::<_, String>(())
            };
            // Never unregister without a durable ownership record. Local removal
            // can still proceed if either checkpoint fails.
            if let Err(error) = checkpoint(&state) {
                errors.push(error);
            } else {
                let plugin_removal_error = run_host_plugin_removal(host, options, runner).err();
                let marketplace_removal_error =
                    run_host_marketplace_removal(host, options, runner).err();
                (state.host_plugin_removed, state.host_marketplace_removed) =
                    record_unreconciled_host_removal_errors(
                        host,
                        options,
                        runner,
                        plugin_removal_error,
                        marketplace_removal_error,
                        &mut errors,
                    );
                if let Err(error) = checkpoint(&state) {
                    errors.push(error);
                }
            }
            removed && progress.is_none()
        }
    };
    if let Err(error) = remove_path(&layout.marketplace_root, options) {
        errors.push(error);
    }
    if remove_state && let Err(error) = remove_path(&layout.state_path, options) {
        errors.push(error);
    }
    if !remove_state
        && !layout.state_path.exists()
        && let Err(error) = write_state(&layout, options)
    {
        errors.push(format!(
            "failed to preserve Relay cleanup retry state: {error}"
        ));
    }
    if !options.dry_run {
        match fs::remove_file(&layout.generation_lock) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => errors.push(format!(
                "failed to remove MCP generation lock {}: {error}",
                layout.generation_lock.display()
            )),
        }
    }

    if errors.is_empty() {
        println!("force-uninstalled {} plugin", host.label());
        Ok(())
    } else {
        Err(format!(
            "forced {} cleanup completed with errors: {}",
            host.label(),
            errors.join("; ")
        ))
    }
}

#[allow(clippy::cognitive_complexity)]
fn force_uninstall_dangling_marketplace_locked(
    host: impl MarketplaceHost,
    layout: &PluginLayout,
    mut retirement: GenerationRetirement,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
    registration: Option<HostRegistrationReport>,
) -> Result<(), String> {
    let persisted = read_state(host, &options.install_dir);
    if let Some(state) = persisted.as_ref() {
        layout.validate_persisted_state(state)?;
    }
    revalidate_dangling_paths(host, layout, &retirement)?;
    let retry_progress = persisted
        .as_ref()
        .filter(|state| state.marker_absent_recovery);

    let mut errors = Vec::new();
    if let Err(error) = setup_runner.refresh_gateway() {
        errors.push(format!("failed to stop the Relay-owned gateway: {error}"));
    }
    let plugin_setup_installed =
        if retry_progress.is_some_and(|state| !state.plugin_setup_installed) {
            false
        } else {
            match run_plugin_uninstall(host, &layout.plugin_root, options, setup_runner) {
                Ok(()) => false,
                Err(error) => {
                    errors.push(format!("failed to remove Relay host setup: {error}"));
                    true
                }
            }
        };

    let plugin_removal_error = if retry_progress.is_some()
        && registration
            .as_ref()
            .is_some_and(|report| report.host_plugin_registered == Some(false))
    {
        None
    } else {
        run_host_plugin_removal(host, options, runner).err()
    };
    let marketplace_removal_error = if retry_progress.is_some()
        && registration
            .as_ref()
            .is_some_and(|report| !report.host_marketplace_registered)
    {
        None
    } else {
        run_host_marketplace_removal(host, options, runner).err()
    };
    let (host_plugin_removed, host_marketplace_removed) = record_unreconciled_host_removal_errors(
        host,
        options,
        runner,
        plugin_removal_error,
        marketplace_removal_error,
        &mut errors,
    );
    if let Err(error) = remove_path(&layout.marketplace_root, options) {
        errors.push(error);
    }

    if errors.is_empty()
        && let Err(error) = remove_path(&layout.state_path, options)
    {
        errors.push(error);
    }
    if !errors.is_empty() {
        let retry_state = PluginState {
            marketplace_root: layout.marketplace_root.clone(),
            plugin_root: layout.plugin_root.clone(),
            host_plugin_removed,
            host_marketplace_removed,
            plugin_setup_installed,
            marker_absent_recovery: true,
        };
        if let Err(error) = write_state_for_host(host, &retry_state, &options.install_dir, options)
        {
            errors.push(format!(
                "failed to preserve Relay cleanup retry state: {error}"
            ));
        }
    }

    if errors.is_empty() {
        let lock_path = retirement.lock_path().to_owned();
        retirement.commit_replacement();
        drop(retirement);
        match fs::remove_file(&lock_path) {
            Ok(()) => {}
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
            Err(error) => {
                errors.push(format!(
                    "failed to remove MCP generation lock {}: {error}",
                    lock_path.display()
                ));
                let retry_state = PluginState {
                    marketplace_root: layout.marketplace_root.clone(),
                    plugin_root: layout.plugin_root.clone(),
                    host_plugin_removed: true,
                    host_marketplace_removed: true,
                    plugin_setup_installed: false,
                    marker_absent_recovery: true,
                };
                if let Err(state_error) =
                    write_state_for_host(host, &retry_state, &options.install_dir, options)
                {
                    errors.push(format!(
                        "failed to preserve Relay cleanup retry state: {state_error}"
                    ));
                }
            }
        }
    }

    if errors.is_empty() {
        println!("force-uninstalled {} plugin", host.label());
        Ok(())
    } else {
        Err(format!(
            "forced {} dangling-marketplace cleanup completed with errors: {}",
            host.label(),
            errors.join("; ")
        ))
    }
}

fn record_unreconciled_host_removal_errors(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    plugin_removal_error: Option<String>,
    marketplace_removal_error: Option<String>,
    errors: &mut Vec<String>,
) -> (bool, bool) {
    let (host_plugin_removed, host_marketplace_removed, verification_error) =
        reconcile_host_removal_results(
            host,
            options,
            runner,
            plugin_removal_error.as_deref(),
            marketplace_removal_error.as_deref(),
        );
    if let Some(error) = verification_error {
        errors.push(format!(
            "could not verify host registration cleanup after removal failed: {error}"
        ));
    }
    if !host_plugin_removed && let Some(error) = plugin_removal_error {
        errors.push(format!("failed to unregister the host plugin: {error}"));
    }
    if !host_marketplace_removed && let Some(error) = marketplace_removal_error {
        errors.push(format!(
            "failed to unregister the host marketplace: {error}"
        ));
    }
    (host_plugin_removed, host_marketplace_removed)
}

fn reconcile_host_removal_results(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    plugin_removal_error: Option<&str>,
    marketplace_removal_error: Option<&str>,
) -> (bool, bool, Option<String>) {
    let mut host_plugin_removed = plugin_removal_error.is_none();
    let mut host_marketplace_removed = marketplace_removal_error.is_none();
    if plugin_removal_error.is_none() && marketplace_removal_error.is_none() {
        return (host_plugin_removed, host_marketplace_removed, None);
    }

    match host_registration_report(host, options, runner) {
        Ok(report) => {
            if plugin_removal_error.is_some() {
                host_plugin_removed = report.host_plugin_registered == Some(false);
            }
            if marketplace_removal_error.is_some() {
                host_marketplace_removed = !report.host_marketplace_registered;
            }
            (host_plugin_removed, host_marketplace_removed, None)
        }
        Err(error) => (host_plugin_removed, host_marketplace_removed, Some(error)),
    }
}

fn retire_installed_generation(
    host: impl MarketplaceHost,
    layout: &PluginLayout,
    plugin_root: &Path,
    local_install_exists: bool,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<Option<GenerationRetirement>, String> {
    if options.dry_run {
        return Ok(None);
    }
    let generation_fence = plugin_root.join(GENERATION_FILE_NAME);
    let mut existing_install = local_install_exists;
    if path_is_absent_no_follow(&generation_fence, "MCP generation marker")? {
        let registration = host_registration_report(host, options, runner)?;
        if matches!(
            classify_dangling_marketplace(host, layout, &registration)?,
            DanglingMarketplaceClassification::Recoverable
        ) {
            return Err(dangling_marketplace_requires_force_error(host, "uninstall"));
        }
        existing_install |= registration.host_plugin_may_be_registered()
            || registration.host_marketplace_registered;
        if existing_install && !legacy_plugin_without_mcp(host, plugin_root)? {
            return Err(missing_generation_fence_error(host, &generation_fence));
        }
    }
    let retirement =
        GenerationRetirement::acquire_for_plugin(&generation_fence, &layout.generation_lock)
            .map_err(|cause| invalid_generation_fence_error(host, &generation_fence, &cause))?;
    if retirement.is_none() && !existing_install {
        let registration = host_registration_report(host, options, runner)?;
        existing_install = registration.host_plugin_may_be_registered()
            || registration.host_marketplace_registered;
    }
    if retirement.is_none() && existing_install && !legacy_plugin_without_mcp(host, plugin_root)? {
        return Err(missing_generation_fence_error(host, &generation_fence));
    }
    Ok(retirement)
}

fn retire_replacement_before_rollback(
    host: impl MarketplaceHost,
    layout: &PluginLayout,
    options: &PluginInstallOptions,
    setup_runner: &dyn PluginSetupRunner,
    existing_retirement: Option<&mut GenerationRetirement>,
    keep_retired_on_refresh_failure: bool,
) -> Result<Option<GenerationRetirement>, String> {
    if options.dry_run {
        return Ok(None);
    }
    if let Some(retirement) = existing_retirement
        && retirement.uses_lock_path(&layout.generation_lock)?
    {
        let visible = retirement.retire_visible_replacement().map_err(|error| {
            format!(
                "failed to retire replacement MCP generation {} before rollback: {error}",
                layout.generation_fence.display()
            )
        })?;
        if let Err(error) = setup_runner.refresh_gateway() {
            if keep_retired_on_refresh_failure {
                retirement.commit_replacement();
                return Err(format!(
                    "{error}; the incomplete replacement MCP generation remains retired for a forced retry"
                ));
            }
            return match retirement.restore_visible_replacement(visible) {
                Ok(()) => Err(error),
                Err(restore_error) => Err(format!(
                    "{error}; additionally failed to restore the replacement MCP generation after rollback refresh failed: {restore_error}"
                )),
            };
        }
        return Ok(None);
    }
    let mut retirement =
        GenerationRetirement::acquire_for_plugin(&layout.generation_fence, &layout.generation_lock)
            .map_err(|cause| {
                invalid_generation_fence_error(host, &layout.generation_fence, &cause)
            })?
            .ok_or_else(|| missing_generation_fence_error(host, &layout.generation_fence))?;
    retirement.invalidate_for_replacement().map_err(|error| {
        format!(
            "failed to retire replacement MCP generation {} before rollback: {error}",
            layout.generation_fence.display()
        )
    })?;
    if let Err(error) = setup_runner.refresh_gateway() {
        if keep_retired_on_refresh_failure {
            retirement.commit_replacement();
            return Err(format!(
                "{error}; the incomplete replacement MCP generation remains retired for a forced retry"
            ));
        }
        return match retirement.restore_after_rollback() {
            Ok(()) => Err(error),
            Err(restore_error) => Err(format!(
                "{error}; additionally failed to restore the replacement MCP generation after rollback refresh failed: {restore_error}"
            )),
        };
    }
    retirement.commit_replacement();
    Ok(Some(retirement))
}

fn existing_plugin_install_requires_force_error(host: impl MarketplaceHost) -> String {
    format!(
        "an existing fenced {} plugin install was found; rerun `nemo-relay install {} --force` to replace it safely",
        host.label(),
        host.install_arg()
    )
}

#[derive(Clone, Copy)]
enum DanglingMarketplaceClassification {
    NotDangling,
    Recoverable,
    Unsafe,
}

fn classify_dangling_marketplace(
    host: impl MarketplaceHost,
    layout: &PluginLayout,
    registration: &HostRegistrationReport,
) -> Result<DanglingMarketplaceClassification, String> {
    if host.install_arg() != "codex"
        || registration.host_plugin_registered.is_some()
        || !registration.host_marketplace_registered
        || !registration.host_marketplace_unloadable
    {
        return Ok(DanglingMarketplaceClassification::NotDangling);
    }
    if !marketplace_source_matches_layout(
        registration.host_marketplace_source.as_deref(),
        &layout.marketplace_root,
    ) {
        return Err(unsafe_generation_fence_error(
            host,
            "is an unloadable Codex marketplace registration, but Codex reports a different marketplace source than the selected install directory",
        ));
    }
    if path_is_absent_no_follow(&layout.marketplace_root, "marketplace root")?
        && path_is_absent_no_follow(&layout.generation_fence, "MCP generation marker")?
    {
        Ok(DanglingMarketplaceClassification::Recoverable)
    } else {
        Ok(DanglingMarketplaceClassification::Unsafe)
    }
}

fn marketplace_source_matches_layout(source: Option<&Path>, selected: &Path) -> bool {
    let Some(source) = source else {
        return false;
    };
    source == selected
        || source.file_name() == selected.file_name()
            && source
                .parent()
                .and_then(|parent| parent.canonicalize().ok())
                .zip(
                    selected
                        .parent()
                        .and_then(|parent| parent.canonicalize().ok()),
                )
                .is_some_and(|(source, selected)| source == selected)
}

fn validate_marker_absent_retry(
    host: impl MarketplaceHost,
    layout: &PluginLayout,
    state: &PluginState,
    registration: &HostRegistrationReport,
    classification: DanglingMarketplaceClassification,
) -> Result<(), String> {
    if !path_is_absent_no_follow(&layout.marketplace_root, "marketplace root")?
        || !path_is_absent_no_follow(&layout.generation_fence, "MCP generation marker")?
    {
        return Err(unsafe_dangling_marketplace_error(host));
    }
    match classification {
        DanglingMarketplaceClassification::Unsafe => Err(unsafe_dangling_marketplace_error(host)),
        DanglingMarketplaceClassification::Recoverable if state.host_marketplace_removed => {
            Err(marker_absent_retry_conflict_error(host))
        }
        DanglingMarketplaceClassification::Recoverable => Ok(()),
        DanglingMarketplaceClassification::NotDangling
            if registration.host_plugin_registered == Some(false)
                && !registration.host_marketplace_registered =>
        {
            Ok(())
        }
        DanglingMarketplaceClassification::NotDangling
            if state.host_plugin_removed && registration.host_plugin_registered != Some(false) =>
        {
            Err(marker_absent_retry_conflict_error(host))
        }
        DanglingMarketplaceClassification::NotDangling
            if state.host_marketplace_removed && registration.host_marketplace_registered =>
        {
            Err(marker_absent_retry_conflict_error(host))
        }
        DanglingMarketplaceClassification::NotDangling
            if state.host_plugin_removed || state.host_marketplace_removed =>
        {
            Ok(())
        }
        DanglingMarketplaceClassification::NotDangling => {
            Err(marker_absent_retry_conflict_error(host))
        }
    }
}

fn marker_absent_retry_conflict_error(host: impl MarketplaceHost) -> String {
    unsafe_generation_fence_error(
        host,
        "has marker-absent recovery state that conflicts with the current Codex registration; do not remove that registration automatically",
    )
}

fn unsafe_dangling_marketplace_error(host: impl MarketplaceHost) -> String {
    unsafe_generation_fence_error(
        host,
        "is an unloadable Codex marketplace registration, but its marketplace root and generation marker are not both safely absent",
    )
}

fn path_is_absent_no_follow(path: &Path, description: &str) -> Result<bool, String> {
    match fs::symlink_metadata(path) {
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(true),
        Ok(_) => Ok(false),
        Err(error) => Err(format!(
            "failed to inspect {description} {} without following links: {error}",
            path.display()
        )),
    }
}

fn dangling_marketplace_requires_force_error(
    host: impl MarketplaceHost,
    operation: &str,
) -> String {
    format!(
        "the {} marketplace registration is dangling because its generated marketplace tree is missing; rerun `nemo-relay {operation} {} --force` to recover it safely",
        host.label(),
        host.install_arg()
    )
}

fn acquire_dangling_generation_retirement(
    host: impl MarketplaceHost,
    layout: &PluginLayout,
) -> Result<GenerationRetirement, String> {
    let retirement = GenerationRetirement::acquire_missing_for_plugin(
        &layout.generation_fence,
        &layout.generation_lock,
    )
    .map_err(|cause| {
        unsafe_generation_fence_error(
            host,
            &format!(
                "is intentionally absent at {}, but its surviving lock at {} is unsafe: {cause}",
                layout.generation_fence.display(),
                layout.generation_lock.display()
            ),
        )
    })?;
    revalidate_dangling_paths(host, layout, &retirement)?;
    Ok(retirement)
}

fn revalidate_dangling_paths(
    host: impl MarketplaceHost,
    layout: &PluginLayout,
    retirement: &GenerationRetirement,
) -> Result<(), String> {
    retirement.revalidate_missing_marker().map_err(|cause| {
        unsafe_generation_fence_error(
            host,
            &format!(
                "changed at {} during forced recovery: {cause}",
                layout.generation_fence.display()
            ),
        )
    })?;
    if !path_is_absent_no_follow(&layout.marketplace_root, "marketplace root")? {
        return Err(unsafe_generation_fence_error(
            host,
            &format!(
                "is absent, but marketplace root {} reappeared or became a symbolic link during forced recovery",
                layout.marketplace_root.display()
            ),
        ));
    }
    retirement.revalidate_missing_marker().map_err(|cause| {
        unsafe_generation_fence_error(
            host,
            &format!(
                "or its surviving lock changed while marketplace root {} was revalidated: {cause}",
                layout.marketplace_root.display()
            ),
        )
    })?;
    Ok(())
}

fn missing_generation_fence_error(host: impl MarketplaceHost, generation_fence: &Path) -> String {
    unsafe_generation_fence_error(
        host,
        &format!("is missing at {}", generation_fence.display()),
    )
}

fn invalid_generation_fence_error(
    host: impl MarketplaceHost,
    generation_fence: &Path,
    cause: &str,
) -> String {
    unsafe_generation_fence_error(
        host,
        &format!(
            "at {} is invalid or unreadable: {cause}",
            generation_fence.display()
        ),
    )
}

fn unsafe_generation_fence_error(host: impl MarketplaceHost, problem: &str) -> String {
    host.unsafe_generation_fence_error(problem)
}

fn legacy_plugin_without_mcp(
    host: impl MarketplaceHost,
    plugin_root: &Path,
) -> Result<bool, String> {
    if !host.accepts_legacy_hook_only_plugin() || plugin_root.join(".mcp.json").exists() {
        return Ok(false);
    }
    let manifest_path = plugin_manifest_path(host, plugin_root);
    let raw = match fs::read_to_string(&manifest_path) {
        Ok(raw) => raw,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(false),
        Err(error) => {
            return Err(format!(
                "failed to inspect legacy plugin manifest {}: {error}",
                manifest_path.display()
            ));
        }
    };
    let manifest = serde_json::from_str::<Value>(&raw).map_err(|error| {
        format!(
            "failed to inspect legacy plugin manifest {}: {error}",
            manifest_path.display()
        )
    })?;
    Ok(manifest.get("mcpServers").is_none())
}

fn uninstall_host_with_setup_override(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
    force_plugin_setup_uninstall: bool,
    cleanup: Option<&Value>,
) -> Result<(), String> {
    let layout = PluginLayout::new(host, &options.install_dir);
    let state = read_state(host, &options.install_dir).unwrap_or_else(|| PluginState {
        marketplace_root: layout.marketplace_root.clone(),
        plugin_root: layout.plugin_root.clone(),
        host_plugin_removed: false,
        host_marketplace_removed: false,
        plugin_setup_installed: true,
        marker_absent_recovery: false,
    });
    layout.validate_persisted_state(&state)?;
    if let Err(_error) = require_relay(options, runner)
        .and_then(|relay| validate_relay_hook_forward(&relay, options, runner))
    {
        log::warn!(
            target: "nemo_relay.installation",
            event = "installation_validation_skipped",
            operation = "uninstall",
            error_kind = "validation";
            "Relay validation was skipped during uninstall"
        );
    }
    let mut state = state;
    if force_plugin_setup_uninstall && !state.plugin_setup_installed {
        state.plugin_setup_installed = true;
        state::write_uninstall_state(host, &state, options, cleanup)?;
    }
    if force_plugin_setup_uninstall || state.plugin_setup_installed {
        run_plugin_uninstall(host, &state.plugin_root, options, setup_runner)?;
        state.plugin_setup_installed = false;
        state::write_uninstall_state(host, &state, options, cleanup)?;
    } else if cleanup.is_some() {
        // Capture ownership before the host can remove either key.
        state::write_uninstall_state(host, &state, options, cleanup)?;
    }
    run_host_unregistration(host, &mut state, options, runner, cleanup)?;
    remove_path(&state.marketplace_root, options)?;
    if cleanup.is_none() {
        remove_path(&state_path(host, &options.install_dir), options)?;
    }
    println!("uninstalled {} plugin", host.label());
    Ok(())
}

fn print_host_readiness(
    host: impl MarketplaceHost,
    readiness: &HostPluginReadiness,
) -> Result<(), String> {
    println!("host: {}", readiness.host);
    println!("state: {}", readiness.state_path.display());
    if let Some(path) = &readiness.marketplace {
        println!("marketplace: {}", path.display());
    }
    if let Some(path) = &readiness.plugin {
        println!("plugin: {}", path.display());
    }
    for check in &readiness.checks {
        let marker = if check.ok { "ok" } else { "failed" };
        println!("{}: {marker} ({})", check.name, check.details);
    }
    readiness.ok().then_some(()).ok_or_else(|| {
        format!(
            "{} plugin doctor checks failed; remediation: {}",
            host.label(),
            readiness.remediation
        )
    })
}

fn host_readiness_json(readiness: &HostPluginReadiness) -> Value {
    let clean_absence = readiness.ok()
        && readiness.host_plugin_registered == Some(false)
        && readiness.host_marketplace_registered == Some(false);
    let host_registration_ok = clean_absence
        || (readiness.host_plugin_registered == Some(true)
            && readiness.host_marketplace_registered == Some(true)
            && !readiness.host_marketplace_unloadable);
    let mut host_registration = json!({
        "ok": host_registration_ok,
        "host_plugin_registered": readiness.host_plugin_registered,
        "host_marketplace_registered": readiness.host_marketplace_registered
    });
    if readiness.host_marketplace_unloadable {
        host_registration["host_marketplace_unloadable"] = json!(true);
    }
    json!({
        "ok": readiness.ok(),
        "host": readiness.host,
        "remediation": readiness.remediation,
        "nemo_relay": readiness.relay,
        "marketplace": readiness.marketplace,
        "plugin": readiness.plugin,
        "host_registration": host_registration,
        "checks": readiness.plugin_setup,
        "state_path": readiness.state_path,
        "readiness_checks": readiness.checks
    })
}

fn collect_host_plugin_readiness(
    host: impl MarketplaceHost,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
) -> HostPluginReadiness {
    let state_path = state_path(host, &options.install_dir);
    let state = read_state(host, &options.install_dir);
    let layout = PluginLayout::new(host, &options.install_dir);
    let setup_plugin_root = state
        .as_ref()
        .map(|state| state.plugin_root.clone())
        .unwrap_or_else(|| layout.plugin_root.clone());
    let marketplace = state
        .as_ref()
        .map(|state| state.marketplace_root.clone())
        .or_else(|| state_path.exists().then(|| layout.marketplace_root.clone()));
    let plugin = state
        .as_ref()
        .map(|state| state.plugin_root.clone())
        .or_else(|| state_path.exists().then(|| layout.plugin_root.clone()));
    let mut readiness = HostPluginReadiness {
        host: host.install_arg().to_string(),
        remediation: format!("nemo-relay install {} --force", host.install_arg()),
        state_path: state_path.clone(),
        marketplace,
        plugin,
        checks: Vec::new(),
        relay: None,
        host_plugin_registered: None,
        host_marketplace_registered: None,
        host_marketplace_unloadable: false,
        plugin_setup: None,
    };

    // A missing state file alone can also mean a damaged install. Confirm absence
    // with the host before skipping checks that require an installed plugin.
    let registration = (matches!(
        path_is_absent_no_follow(&state_path, "install state"),
        Ok(true)
    ) && matches!(
        path_is_absent_no_follow(&layout.marketplace_root, "marketplace root"),
        Ok(true)
    ) && host.registration_settings_absent(DEFAULT_GATEWAY_URL))
    .then(|| host_registration_report(host, options, runner));
    if let Some(Ok(report)) = &registration
        && report.host_plugin_registered == Some(false)
        && !report.host_marketplace_registered
    {
        readiness.host_plugin_registered = Some(false);
        readiness.host_marketplace_registered = Some(false);
        readiness.remediation.clear();
        readiness.plugin_setup = Some(json!({"ok": true, "installed": false, "checks": {}}));
        readiness.push("Install state", Ok("not installed".into()));
        return readiness;
    }

    readiness.push(
        "Install state",
        state
            .as_ref()
            .map(|_| format!("valid state at {}", state_path.display()))
            .ok_or_else(|| format!("missing or invalid state at {}", state_path.display())),
    );
    if let Some(marketplace) = readiness.marketplace.as_ref() {
        let manifest = marketplace_manifest_path(host, marketplace);
        readiness.push(
            "Generated marketplace",
            generated_manifest_check(&manifest, &marketplace_manifest(host), "marketplace"),
        );
    }
    if let Some(plugin) = readiness.plugin.as_ref() {
        let manifest = plugin_manifest_path(host, plugin);
        readiness.push(
            "Generated plugin",
            generated_manifest_check(&manifest, &plugin_manifest(host), "plugin"),
        );
    }

    let relay = require_relay(options, runner);
    readiness.push(
        "Relay binary",
        relay
            .as_ref()
            .map(|path| format!("found at {}", path.display()))
            .map_err(Clone::clone),
    );
    if let Ok(relay) = relay {
        readiness.relay = Some(relay.clone());
        readiness.push(
            "Relay hook support",
            validate_relay_hook_forward(&relay, options, runner)
                .map(|_| "hook-forward is supported".into()),
        );
        if let Some(plugin) = readiness.plugin.as_ref() {
            let generation_fence =
                plugin.join(crate::installation::generation::GENERATION_FILE_NAME);
            readiness.push(
                "Generated hooks",
                absolute_or_self(&generation_fence).and_then(|generation_fence| {
                    let hook_config = crate::hooks::persistent_hook_config_path(&generation_fence);
                    InstallGeneration::capture(generation_fence.clone()).and_then(|generation| {
                        crate::hooks::HookCommandConfig::load(&hook_config)?;
                        let expected =
                            plugin_hooks(host, &relay, &generation_fence, generation.token())?;
                        generated_manifest_check(
                            &plugin.join("hooks").join("hooks.json"),
                            &expected,
                            "hooks",
                        )
                    })
                }),
            );
        }
        readiness.push(
            "Relay MCP support",
            validate_relay_mcp(&relay, options, runner)
                .map(|_| "native mcp subcommand is supported".into()),
        );
        if let Some(plugin) = readiness.plugin.as_ref() {
            let generation_fence =
                plugin.join(crate::installation::generation::GENERATION_FILE_NAME);
            let mcp_config = plugin_mcp_config_path(plugin);
            readiness.push(
                "MCP generation fence",
                InstallGeneration::capture(generation_fence.clone())
                    .map(|_| format!("valid generation at {}", generation_fence.display())),
            );
            let check =
                InstallGeneration::capture(generation_fence.clone()).and_then(|generation| {
                    plugin_mcp_config(host, &relay, &generation_fence, generation.token()).and_then(
                        |expected| generated_mcp_config_check(host, &mcp_config, &expected),
                    )
                });
            readiness.push("Generated MCP server", check);
        }
    }

    let host_cli_check = require_host_cli(host, options, runner);
    readiness.push(
        "Host CLI",
        host_cli_check
            .as_ref()
            .map(|_| format!("{} is available", host.executable()))
            .map_err(Clone::clone),
    );
    if host_cli_check.is_ok() {
        let agent = host;
        let version = host::validate_host_version(host, options, runner);
        if version.is_err() {
            readiness.remediation = format!(
                "upgrade to {}, then run `nemo-relay install {} --force`",
                agent.version_requirement(),
                host.install_arg()
            );
        }
        readiness.push(
            format!("{} version", agent.label()),
            version.map(|_| format!("{} is installed", agent.version_requirement())),
        );
        match registration.unwrap_or_else(|| host_registration_report(host, options, runner)) {
            Ok(report) => {
                readiness.host_plugin_registered = report.host_plugin_registered;
                readiness.host_marketplace_registered = Some(report.host_marketplace_registered);
                readiness.host_marketplace_unloadable = report.host_marketplace_unloadable;
                readiness.push(
                    "Host registration",
                    report
                        .ok()
                        .then_some("plugin and marketplace registered".into())
                        .ok_or_else(|| "plugin or marketplace registration is incomplete".into()),
                );
                readiness.push(
                    "Host plugin registration",
                    match report.host_plugin_registered {
                        Some(true) => Ok("registered".into()),
                        Some(false) => Err("nemo-relay host plugin is not registered".into()),
                        None => Err(
                            "nemo-relay host plugin registration could not be determined".into(),
                        ),
                    },
                );
                readiness.push(
                    "Host marketplace registration",
                    report
                        .host_marketplace_registered
                        .then_some("registered".into())
                        .ok_or_else(|| "nemo-relay marketplace is not registered".into()),
                );
            }
            Err(error) => readiness.push("Host registration", Err(error)),
        }
    }

    match run_plugin_doctor_json(host, &setup_plugin_root, setup_runner) {
        Ok(plugin_report) => {
            append_plugin_setup_checks(&mut readiness, &plugin_report);
            readiness.plugin_setup = Some(plugin_report);
        }
        Err(error) => readiness.push("Host setup", Err(error)),
    }
    readiness
}

fn append_plugin_setup_checks(readiness: &mut HostPluginReadiness, report: &Value) {
    if let Some(checks) = report.get("checks").and_then(Value::as_object) {
        for (name, value) in checks {
            let details = name.replace('_', " ");
            readiness.push(
                details,
                value
                    .as_bool()
                    .filter(|ok| *ok)
                    .map(|_| "configured".into())
                    .ok_or_else(|| "not configured".into()),
            );
        }
    }
}

fn append_sidecar_health(
    readiness: &mut HostPluginReadiness,
    startup_remediation: &'static str,
    probe_mode: DoctorProbeMode,
) {
    let Some(bind) = readiness.plugin.as_deref().and_then(installed_mcp_bind) else {
        return; // The generated MCP manifest has its own readiness check.
    };
    let url = format!("http://{bind}");
    let mut recorded_failure = None;
    let (status, result) = if probe_mode.is_offline() {
        ("not_checked_offline", Ok("skipped in offline mode".into()))
    } else {
        match inspect_listener(&url) {
            RelayHealth::Compatible => ("running", Ok("running".into())),
            RelayHealth::Unavailable => match startup_failure::recorded(bind) {
                Ok(None) => ("not_running_mcp_start", Ok("not_running_mcp_start".into())),
                Ok(Some(failure)) => {
                    let details = format!("gateway startup failed: {failure}");
                    recorded_failure = Some(failure);
                    ("startup_failed", Err((details, startup_remediation)))
                }
                Err(error) => (
                    "startup_failure_unreadable",
                    Err((error, startup_remediation)),
                ),
            },
            RelayHealth::Foreign => (
                "port_conflict",
                Err((
                    foreign_listener_message(&url, listener_pid(bind)),
                    FOREIGN_LISTENER_REMEDIATION,
                )),
            ),
            RelayHealth::Incompatible => (
                "incompatible_gateway",
                Err((
                    incompatible_relay_message(&url),
                    INCOMPATIBLE_GATEWAY_REMEDIATION,
                )),
            ),
        }
    };
    if let Some(setup) = &mut readiness.plugin_setup {
        setup["sidecar_health"] = json!(status);
        setup["checks"]["sidecar_running"] = json!(status == "running");
        if let Some(failure) = recorded_failure {
            setup["sidecar_startup_failure"] = json!(failure);
        }
        if result.is_err() {
            setup["ok"] = json!(false);
        }
    }
    let result = result.map_err(|(details, remediation)| {
        if readiness.ok() {
            readiness.remediation = remediation.into();
        }
        details
    });
    readiness.push("Sidecar health", result);
}

fn installed_mcp_bind(plugin_root: &Path) -> Option<SocketAddr> {
    let raw = fs::read(plugin_mcp_config_path(plugin_root)).ok()?;
    let manifest: Value = serde_json::from_slice(&raw).ok()?;
    let server = manifest
        .get("mcpServers")
        .unwrap_or(&manifest)
        .get(crate::mcp::SERVER_NAME)?;
    let bind: SocketAddr = server["env"]
        .get("NEMO_RELAY_GATEWAY_BIND")
        .map_or(Some(crate::bootstrap::DEFAULT_BIND), Value::as_str)?
        .parse()
        .ok()?;
    (bind.ip().is_loopback() && bind.port() != 0).then_some(bind)
}

fn listener_pid(bind: SocketAddr) -> Option<u32> {
    let listeners = listeners::get_all().ok()?;
    let bind_ip = bind.ip().to_canonical();
    let mut pids = listeners.iter().filter_map(|listener| {
        let ip = listener.socket.ip().to_canonical();
        (listener.protocol == listeners::Protocol::TCP
            && listener.socket.port() == bind.port()
            && (ip == bind_ip || (ip.is_unspecified() && ip.is_ipv4() == bind_ip.is_ipv4()))
            && listener.process.pid != 0)
            .then_some(listener.process.pid)
    });
    let pid = pids.next()?;
    pids.all(|other| other == pid).then_some(pid)
}

fn without_version(mut value: Value) -> Value {
    if let Some(object) = value.as_object_mut() {
        object.remove("version");
    }
    value
}

fn generated_manifest_check(path: &Path, expected: &Value, label: &str) -> Result<String, String> {
    let raw = std::fs::read_to_string(path).map_err(|error| {
        format!(
            "missing or unreadable {label} manifest {}: {error}",
            path.display()
        )
    })?;
    let actual = serde_json::from_str::<Value>(&raw)
        .map_err(|error| format!("invalid {label} manifest {}: {error}", path.display()))?;
    if without_version(actual) == without_version(expected.clone()) {
        Ok(format!("valid at {}", path.display()))
    } else {
        Err(format!(
            "unexpected {label} manifest contents at {}",
            path.display()
        ))
    }
}

fn generated_mcp_config_check(
    host: impl MarketplaceHost,
    path: &Path,
    expected: &Value,
) -> Result<String, String> {
    generated_mcp_config_check_for_platform(host, path, expected, cfg!(windows))
}

fn generated_mcp_config_check_for_platform(
    host: impl MarketplaceHost,
    path: &Path,
    expected: &Value,
    windows: bool,
) -> Result<String, String> {
    let raw = std::fs::read_to_string(path).map_err(|error| {
        format!(
            "missing or unreadable MCP server manifest {}: {error}",
            path.display()
        )
    })?;
    let actual = serde_json::from_str::<Value>(&raw)
        .map_err(|error| format!("invalid MCP server manifest {}: {error}", path.display()))?;
    if actual == *expected {
        return Ok(format!("valid at {}", path.display()));
    }
    if !host.accepts_mcp_environment_superset() {
        return Err(format!(
            "unexpected MCP server manifest contents at {}; run `nemo-relay install {} --force`",
            path.display(),
            host.install_arg()
        ));
    }
    let expected_server = &expected["nemo-relay"];
    let actual_server = &actual["nemo-relay"];
    let Some(expected_vars) = mcp_env_var_names(expected_server) else {
        return Err(format!(
            "unexpected MCP server manifest contents at {}; run `nemo-relay install {} --force`",
            path.display(),
            host.install_arg()
        ));
    };
    let Some(actual_vars) = mcp_env_var_names(actual_server) else {
        return Err(format!(
            "unexpected MCP server manifest contents at {}; run `nemo-relay install {} --force`",
            path.display(),
            host.install_arg()
        ));
    };
    let duplicate = actual_vars.iter().enumerate().any(|(index, name)| {
        actual_vars[..index].iter().any(|other| {
            crate::mcp_environment::forwarded_names_match_for_platform(name, other, windows)
        })
    });
    if duplicate
        || actual_vars.iter().any(|name| {
            !expected_vars.iter().any(|expected| {
                crate::mcp_environment::forwarded_names_match_for_platform(name, expected, windows)
            }) && !crate::mcp_environment::previously_forwardable_name_for_platform(name, windows)
        })
    {
        return Err(format!(
            "unexpected MCP server manifest contents at {}; run `nemo-relay install {} --force`",
            path.display(),
            host.install_arg()
        ));
    }
    let missing = expected_vars
        .iter()
        .filter(|expected| {
            !actual_vars.iter().any(|actual| {
                crate::mcp_environment::forwarded_names_match_for_platform(
                    expected, actual, windows,
                )
            })
        })
        .map(String::as_str)
        .collect::<Vec<_>>();
    if !missing.is_empty() {
        return Err(format!(
            "MCP server at {} is missing forwarded environment variables: {}; run `nemo-relay install {} --force`",
            path.display(),
            missing.join(", "),
            host.install_arg()
        ));
    }
    let mut expected_without_vars = expected.clone();
    let mut actual_without_vars = actual.clone();
    let expected_server = expected_without_vars
        .get_mut("nemo-relay")
        .and_then(Value::as_object_mut);
    let actual_server = actual_without_vars
        .get_mut("nemo-relay")
        .and_then(Value::as_object_mut);
    if let (Some(expected_server), Some(actual_server)) = (expected_server, actual_server) {
        expected_server.remove("env_vars");
        actual_server.remove("env_vars");
        if actual_without_vars == expected_without_vars {
            return Ok(format!("valid at {}", path.display()));
        }
    }
    Err(format!(
        "unexpected MCP server manifest contents at {}; run `nemo-relay install {} --force`",
        path.display(),
        host.install_arg()
    ))
}

fn mcp_env_var_names(server: &Value) -> Option<Vec<String>> {
    server
        .get("env_vars")?
        .as_array()?
        .iter()
        .map(|value| value.as_str().map(str::to_owned))
        .collect()
}

fn marketplace_manifest_path(host: impl MarketplaceHost, root: &Path) -> PathBuf {
    host.marketplace_manifest_relative()
        .iter()
        .fold(root.to_path_buf(), |path, component| path.join(component))
}

fn plugin_manifest_path(host: impl MarketplaceHost, root: &Path) -> PathBuf {
    host.plugin_manifest_relative()
        .iter()
        .fold(root.to_path_buf(), |path, component| path.join(component))
}

fn plugin_mcp_config_path(root: &Path) -> PathBuf {
    root.join(".mcp.json")
}

struct StagedPluginMarketplace {
    layout: PluginLayout,
    parent: PathBuf,
    generation_lock_created: bool,
}

struct ReplacementGenerationLock {
    retirement: Option<GenerationRetirement>,
    lock_path: PathBuf,
    remove_lock_if_unreferenced: bool,
}

fn acquire_replacement_generation_lock(
    host: impl MarketplaceHost,
    marker_path: &Path,
    expected_generation_lock: &Path,
    remove_lock_if_unreferenced: bool,
) -> Result<ReplacementGenerationLock, String> {
    match GenerationRetirement::acquire_for_plugin(marker_path, expected_generation_lock) {
        Ok(Some(retirement)) => Ok(ReplacementGenerationLock::new(
            retirement,
            remove_lock_if_unreferenced,
        )),
        Ok(None) => Err(missing_generation_fence_error(host, marker_path)),
        Err(cause) => Err(invalid_generation_fence_error(host, marker_path, &cause)),
    }
}

impl ReplacementGenerationLock {
    fn new(retirement: GenerationRetirement, remove_lock_if_unreferenced: bool) -> Self {
        Self {
            lock_path: retirement.lock_path().to_owned(),
            retirement: Some(retirement),
            remove_lock_if_unreferenced,
        }
    }

    fn retirement_mut(&mut self) -> &mut GenerationRetirement {
        self.retirement
            .as_mut()
            .expect("replacement generation transaction remains present")
    }

    fn retirement(&self) -> &GenerationRetirement {
        self.retirement
            .as_ref()
            .expect("replacement generation transaction remains present")
    }

    fn retarget_promoted_marker(&mut self, marker_path: &Path) -> Result<(), String> {
        self.retirement_mut().retarget_promoted_marker(marker_path)
    }
}

impl Drop for ReplacementGenerationLock {
    fn drop(&mut self) {
        let remove_owned_lock = self.remove_lock_if_unreferenced
            && self.retirement.as_ref().is_some_and(|retirement| {
                match fs::metadata(retirement.marker_path()) {
                    Err(error) if error.kind() == std::io::ErrorKind::NotFound => true,
                    Err(error) => {
                        let lock_path = self.lock_path.display().to_string();
                        let marker_path = retirement.marker_path().display().to_string();
                        let error_kind = error.kind().to_string();
                        log::warn!(
                            target: "nemo_relay.installation",
                            event = "installation_cleanup_deferred",
                            component = "mcp_generation_lock",
                            path = lock_path.as_str(),
                            marker_path = marker_path.as_str(),
                            error_kind = error_kind.as_str();
                            "An MCP generation lock was retained because its marker could not be inspected"
                        );
                        false
                    }
                    Ok(_) => match retirement.visible_marker_uses_transaction_lock() {
                        Ok(referenced) => !referenced,
                        Err(_error) => {
                            let lock_path = self.lock_path.display().to_string();
                            log::warn!(
                                target: "nemo_relay.installation",
                                event = "installation_cleanup_deferred",
                                component = "mcp_generation_lock",
                                path = lock_path.as_str(),
                                error_kind = "marker_reference";
                                "An MCP generation lock was retained because its marker reference could not be verified"
                            );
                            false
                        }
                    },
                }
            });
        drop(self.retirement.take());
        if remove_owned_lock {
            remove_generation_lock_best_effort(&self.lock_path);
        }
    }
}

impl StagedPluginMarketplace {
    fn promote(&self, target: &PluginLayout) -> Result<(), String> {
        fs::rename(&self.layout.marketplace_root, &target.marketplace_root).map_err(|error| {
            format!(
                "failed to promote staged marketplace {} to {}: {error}",
                self.layout.marketplace_root.display(),
                target.marketplace_root.display()
            )
        })
    }

    fn cleanup(&self) {
        let _ = fs::remove_dir_all(&self.parent);
    }
}

struct PluginInstallPreflight {
    persisted: Option<PluginState>,
    state_bytes: Option<Vec<u8>>,
    previous_marketplace_root: PathBuf,
    previous_plugin_root: PathBuf,
    previous_generation_fence: PathBuf,
    plugin_registered: Option<bool>,
    marketplace_registered: bool,
    previous_setup_installed: bool,
    previous_install_exists: bool,
    // Tracked separately from `previous_install_exists`: an orphaned state file is not an install
    // to retire, but it is still state a non-forced install must refuse to overwrite. Notably
    // `force_uninstall_host_locked` writes one back as the cleanup-retry marker that
    // `installed_integrations` relies on to keep offering cleanup.
    previous_state_exists: bool,
    recoverable_dangling_marketplace: bool,
    generation_retirement: Option<GenerationRetirement>,
}

fn prepare_plugin_install(
    host: impl MarketplaceHost,
    layout: &PluginLayout,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
) -> Result<PluginInstallPreflight, String> {
    let persisted = read_state(host, &options.install_dir);
    if let Some(state) = persisted.as_ref() {
        layout.validate_persisted_state(state)?;
    }
    let registration = host_registration_report(host, options, runner)?;
    let plugin_registration = registration.host_plugin_registered;
    let plugin_may_be_registered = registration.host_plugin_may_be_registered();
    let marketplace_registered = registration.host_marketplace_registered;
    let state_bytes = match fs::read(&layout.state_path) {
        Ok(bytes) => Some(bytes),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => None,
        Err(error) => {
            return Err(format!(
                "failed to snapshot {}: {error}",
                layout.state_path.display()
            ));
        }
    };
    let persisted_setup_installed = persisted
        .as_ref()
        .is_some_and(|state| state.plugin_setup_installed);
    let previous_marketplace_root = persisted
        .as_ref()
        .map(|state| state.marketplace_root.clone())
        .unwrap_or_else(|| layout.marketplace_root.clone());
    let previous_plugin_root = persisted
        .as_ref()
        .map(|state| state.plugin_root.clone())
        .unwrap_or_else(|| layout.plugin_root.clone());
    let previous_generation_fence = previous_plugin_root.join(GENERATION_FILE_NAME);
    let previous_plugin_manifest = plugin_manifest_path(host, &previous_plugin_root);
    let local_install_exists = host.local_install_exists(
        &layout.marketplace_root,
        &previous_plugin_root,
        &previous_plugin_manifest,
        &previous_generation_fence,
    );
    // A persisted state file that merely parses is not proof of an install to protect: if it was
    // orphaned by a manual cleanup or an interrupted uninstall, the install it describes is gone
    // while the file remains. Decide what to retire from what is actually on disk and registered
    // with the host, so a stale state file alone can't manufacture a "missing generation marker"
    // failure. `validate_persisted_state` above already guarantees the state names this layout's
    // roots, so `local_install_exists` covers everything the state file could point at.
    let previous_install_exists =
        local_install_exists || plugin_may_be_registered || marketplace_registered;
    let dangling_classification = classify_dangling_marketplace(host, layout, &registration)?;
    if matches!(
        dangling_classification,
        DanglingMarketplaceClassification::Unsafe
    ) {
        return Err(unsafe_dangling_marketplace_error(host));
    }
    let exact_dangling_marketplace = matches!(
        dangling_classification,
        DanglingMarketplaceClassification::Recoverable
    );
    let marker_absent_retry_state = persisted
        .as_ref()
        .filter(|state| host.install_arg() == "codex" && state.marker_absent_recovery);
    if let Some(state) = marker_absent_retry_state {
        validate_marker_absent_retry(host, layout, state, &registration, dangling_classification)?;
    }
    let marker_absent_retry = marker_absent_retry_state.is_some();
    let recoverable_dangling_marketplace = exact_dangling_marketplace || marker_absent_retry;
    let generation_fence_absent =
        path_is_absent_no_follow(&previous_generation_fence, "MCP generation marker")?;
    if (exact_dangling_marketplace || marker_absent_retry) && !options.force {
        return Err(dangling_marketplace_requires_force_error(host, "install"));
    }
    if previous_install_exists
        && generation_fence_absent
        && !recoverable_dangling_marketplace
        && !legacy_plugin_without_mcp(host, &previous_plugin_root)?
    {
        return Err(missing_generation_fence_error(
            host,
            &previous_generation_fence,
        ));
    }
    if plugin_registration.is_none() && !recoverable_dangling_marketplace {
        return Err(format!(
            "refusing to modify the {} plugin because its host plugin registration state could not be determined",
            host.label()
        ));
    }
    let previous_setup_installed = persisted_setup_installed
        || plugin_registration == Some(true)
        || (exact_dangling_marketplace && !marker_absent_retry);
    let generation_retirement = if recoverable_dangling_marketplace && options.force {
        Some(acquire_dangling_generation_retirement(host, layout)?)
    } else if previous_install_exists && !generation_fence_absent {
        Some(
            GenerationRetirement::acquire_for_plugin(
                &previous_generation_fence,
                &layout.generation_lock,
            )
            .map_err(|cause| {
                invalid_generation_fence_error(host, &previous_generation_fence, &cause)
            })?
            .ok_or_else(|| missing_generation_fence_error(host, &previous_generation_fence))?,
        )
    } else {
        None
    };
    let state_bytes_present = state_bytes.is_some();
    Ok(PluginInstallPreflight {
        persisted,
        state_bytes,
        previous_marketplace_root,
        previous_plugin_root,
        previous_generation_fence,
        plugin_registered: plugin_registration,
        marketplace_registered,
        previous_setup_installed,
        previous_install_exists,
        previous_state_exists: state_bytes_present,
        recoverable_dangling_marketplace,
        generation_retirement,
    })
}

struct ForceInstallSnapshot {
    state_bytes: Option<Vec<u8>>,
    setup_snapshot: Option<PluginSetupSnapshot>,
    original_marketplace_root: PathBuf,
    original_plugin_root: PathBuf,
    original_generation_fence: PathBuf,
    plugin_registered: Option<bool>,
    marketplace_registered: bool,
    backup_marketplace_root: PathBuf,
    backup_plugin_root: Option<PathBuf>,
    marketplace_moved: bool,
    plugin_moved: bool,
    replacement_promoted: bool,
    recoverable_dangling_marketplace: bool,
    cleanup_committed: bool,
    original_marketplace_removed: bool,
    replacement_registration: HostRegistrationProgress,
    replacement_setup_installed: bool,
    generation_retirement: Option<GenerationRetirement>,
}

impl ForceInstallSnapshot {
    fn plugin_moves_with_marketplace(&self) -> bool {
        self.original_plugin_root
            .starts_with(&self.original_marketplace_root)
    }

    fn commit(mut self, replacement_lock: &Path) {
        let obsolete_lock = self.generation_retirement.as_ref().and_then(|retirement| {
            retirement
                .uses_lock_path(replacement_lock)
                .ok()
                .filter(|same| !same)
                .map(|_| retirement.lock_path().to_owned())
        });
        if let Some(retirement) = self.generation_retirement.as_mut() {
            retirement.commit_replacement();
        }
        if self.marketplace_moved {
            match fs::remove_dir_all(&self.backup_marketplace_root) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => log_cleanup_failure(
                    "marketplace_backup",
                    &self.backup_marketplace_root,
                    error.kind(),
                ),
            }
        }
        if self.plugin_moved
            && let Some(backup_plugin_root) = self.backup_plugin_root.as_ref()
        {
            match fs::remove_dir_all(backup_plugin_root) {
                Ok(()) => {}
                Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
                Err(error) => {
                    log_cleanup_failure("plugin_backup", backup_plugin_root, error.kind())
                }
            }
        }
        drop(self.generation_retirement.take());
        if let Some(lock_path) = obsolete_lock {
            remove_generation_lock_best_effort(&lock_path);
        }
    }
}

fn remove_generation_lock_best_effort(path: &Path) {
    match fs::remove_file(path) {
        Ok(()) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => log_cleanup_failure("mcp_generation_lock", path, error.kind()),
    }
}

fn log_cleanup_failure(component: &'static str, path: &Path, error_kind: std::io::ErrorKind) {
    let path = path.display().to_string();
    let error_kind = error_kind.to_string();
    log::warn!(
        target: "nemo_relay.installation",
        event = "installation_cleanup_failed",
        component = component,
        path = path.as_str(),
        error_kind = error_kind.as_str();
        "Installation cleanup failed"
    );
}

fn generation_lock_is_absent(path: &Path) -> bool {
    matches!(
        fs::symlink_metadata(path),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound
    )
}

fn stage_plugin_marketplace(
    host: impl MarketplaceHost,
    relay: &Path,
    target: &PluginLayout,
    initialize_generation_lock: bool,
    options: &PluginInstallOptions,
) -> Result<StagedPluginMarketplace, String> {
    let parent = options.install_dir.join(format!(
        ".{}-install-stage-{}",
        host.install_arg(),
        uuid::Uuid::now_v7()
    ));
    stage_plugin_marketplace_at(
        host,
        relay,
        target,
        initialize_generation_lock,
        options,
        parent,
    )
}

fn stage_plugin_marketplace_at(
    host: impl MarketplaceHost,
    relay: &Path,
    target: &PluginLayout,
    initialize_generation_lock: bool,
    options: &PluginInstallOptions,
    parent: PathBuf,
) -> Result<StagedPluginMarketplace, String> {
    let layout = PluginLayout::new(host, &parent);
    let generation_lock_created =
        initialize_generation_lock && generation_lock_is_absent(&target.generation_lock);
    if let Err(error) = write_plugin_marketplace_for_generation(
        host,
        &layout,
        relay,
        &target.generation_fence,
        &target.generation_lock,
        initialize_generation_lock,
        options,
    ) {
        let _ = fs::remove_dir_all(&parent);
        if generation_lock_created {
            remove_generation_lock_best_effort(&target.generation_lock);
        }
        return Err(error);
    }
    Ok(StagedPluginMarketplace {
        layout,
        parent,
        generation_lock_created,
    })
}

fn cleanup_previous_install_for_replacement(
    host: impl MarketplaceHost,
    state: &mut PluginState,
    snapshot: &mut ForceInstallSnapshot,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
) -> Result<(), String> {
    if state.plugin_setup_installed {
        run_plugin_uninstall(host, &state.plugin_root, options, setup_runner)?;
        state.plugin_setup_installed = false;
        write_state_for_host(host, state, &options.install_dir, options)?;
    }
    let mut unknown_plugin_removal_error = None;
    if !state.host_plugin_removed {
        require_host_cli(host, options, runner)?;
        // A dangling Codex marketplace makes plugin registration unknowable. Removal remains the
        // conservative operation: it is safe whether the plugin was registered or not, while a
        // rollback must never invent a registration that was only suspected.
        match run_host_plugin_removal(host, options, runner) {
            Ok(()) => {
                state.host_plugin_removed = true;
                write_state_for_host(host, state, &options.install_dir, options)?;
            }
            Err(error)
                if snapshot.recoverable_dangling_marketplace
                    && snapshot.plugin_registered.is_none() =>
            {
                // Codex may report "not installed" as a failed removal. The dangling marketplace
                // must be removed before plugin-list can tell those two cases apart, so defer the
                // decision until after that known registration is gone.
                unknown_plugin_removal_error = Some(error);
            }
            Err(error) => return Err(error),
        }
    }
    if !state.host_marketplace_removed {
        require_host_cli(host, options, runner)?;
        if let Err(marketplace_error) = run_host_marketplace_removal(host, options, runner) {
            return Err(match unknown_plugin_removal_error {
                Some(plugin_error) => format!(
                    "{plugin_error}; additionally failed to remove the dangling marketplace registration: {marketplace_error}"
                ),
                None => marketplace_error,
            });
        }
        state.host_marketplace_removed = true;
        snapshot.original_marketplace_removed = true;
        write_state_for_host(host, state, &options.install_dir, options)?;
        if let Some(plugin_error) = unknown_plugin_removal_error.take() {
            match host_registration_report(host, options, runner) {
                Ok(report) if report.host_plugin_registered == Some(false) => {
                    state.host_plugin_removed = true;
                }
                Ok(_) => return Err(plugin_error),
                Err(report_error) => {
                    return Err(format!(
                        "{plugin_error}; additionally could not verify whether the unknown plugin registration was absent after marketplace cleanup: {report_error}"
                    ));
                }
            }
        }
        if snapshot.recoverable_dangling_marketplace {
            // All old Relay-owned setup and registrations are now gone. From this point onward,
            // rollback must converge to a clean retry state instead of recreating the dangling
            // marketplace registration.
            snapshot.cleanup_committed = true;
        }
        write_state_for_host(host, state, &options.install_dir, options)?;
    }
    if let Some(plugin_error) = unknown_plugin_removal_error {
        return Err(plugin_error);
    }
    if snapshot.recoverable_dangling_marketplace {
        snapshot.cleanup_committed = true;
    }
    Ok(())
}

fn begin_force_replacement(
    host: impl MarketplaceHost,
    layout: &PluginLayout,
    preflight: PluginInstallPreflight,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
) -> Result<ForceInstallSnapshot, String> {
    let PluginInstallPreflight {
        persisted,
        state_bytes,
        previous_marketplace_root,
        previous_plugin_root,
        previous_generation_fence,
        plugin_registered,
        marketplace_registered,
        previous_setup_installed,
        previous_install_exists: _,
        previous_state_exists: _,
        recoverable_dangling_marketplace,
        generation_retirement,
    } = preflight;
    let setup_snapshot = setup_runner.snapshot(host.install_arg())?;
    let backup_parent = previous_marketplace_root
        .parent()
        .unwrap_or(&options.install_dir);
    let backup_marketplace_root = backup_parent.join(format!(
        ".{}-marketplace-backup-{}",
        host.install_arg(),
        uuid::Uuid::now_v7()
    ));
    let backup_plugin_root =
        (!previous_plugin_root.starts_with(&previous_marketplace_root)).then(|| {
            previous_plugin_root
                .parent()
                .unwrap_or(&options.install_dir)
                .join(format!(
                    ".{}-plugin-backup-{}",
                    host.install_arg(),
                    uuid::Uuid::now_v7()
                ))
        });
    let mut snapshot = ForceInstallSnapshot {
        state_bytes,
        setup_snapshot,
        original_marketplace_root: previous_marketplace_root,
        original_plugin_root: previous_plugin_root,
        original_generation_fence: previous_generation_fence,
        plugin_registered,
        marketplace_registered,
        backup_marketplace_root,
        backup_plugin_root,
        marketplace_moved: false,
        plugin_moved: false,
        replacement_promoted: false,
        recoverable_dangling_marketplace,
        cleanup_committed: false,
        original_marketplace_removed: false,
        replacement_registration: HostRegistrationProgress::default(),
        replacement_setup_installed: false,
        generation_retirement,
    };
    let mut cleanup_state = persisted.unwrap_or_else(|| PluginState {
        marketplace_root: layout.marketplace_root.clone(),
        plugin_root: layout.plugin_root.clone(),
        host_plugin_removed: plugin_registered == Some(false),
        host_marketplace_removed: !marketplace_registered,
        plugin_setup_installed: previous_setup_installed,
        marker_absent_recovery: false,
    });
    let cleanup_result = if recoverable_dangling_marketplace {
        let persisted_recovery_progress = cleanup_state.marker_absent_recovery;
        if !persisted_recovery_progress {
            cleanup_state.host_plugin_removed = plugin_registered == Some(false);
            cleanup_state.host_marketplace_removed = !marketplace_registered;
            cleanup_state.plugin_setup_installed = previous_setup_installed;
        } else {
            cleanup_state.host_plugin_removed |= plugin_registered == Some(false);
            cleanup_state.host_marketplace_removed |= !marketplace_registered;
        }
        cleanup_state.marker_absent_recovery = true;
        revalidate_dangling_paths(
            host,
            layout,
            snapshot
                .generation_retirement
                .as_ref()
                .expect("dangling recovery holds the surviving generation lock"),
        )?;
        cleanup_previous_install_for_replacement(
            host,
            &mut cleanup_state,
            &mut snapshot,
            options,
            runner,
            setup_runner,
        )
    } else {
        cleanup_state.host_plugin_removed = plugin_registered == Some(false);
        cleanup_state.host_marketplace_removed = !marketplace_registered;
        cleanup_state.plugin_setup_installed = previous_setup_installed;
        cleanup_state.marker_absent_recovery = false;
        (|| {
            if cleanup_state.plugin_setup_installed {
                run_plugin_uninstall(host, &cleanup_state.plugin_root, options, setup_runner)?;
                cleanup_state.plugin_setup_installed = false;
            }
            run_host_unregistration(host, &mut cleanup_state, options, runner, None)
        })()
    };
    let result = cleanup_result.and_then(|()| {
        if let Some(retirement) = snapshot.generation_retirement.as_mut() {
            retirement.invalidate_for_replacement().map_err(|error| {
                format!(
                    "failed to retire previous MCP generation {} before replacement: {error}",
                    snapshot.original_generation_fence.display()
                )
            })?;
            retirement
                .release_legacy_lock_for_tree_mutation()
                .map_err(|error| {
                    format!(
                        "failed to release previous MCP generation {} before moving its plugin tree: {error}",
                        snapshot.original_generation_fence.display()
                    )
                })?;
        }
        if snapshot.original_marketplace_root.exists() {
            fs::rename(
                &snapshot.original_marketplace_root,
                &snapshot.backup_marketplace_root,
            )
            .map_err(|error| {
                format!(
                    "failed to preserve existing marketplace {}: {error}",
                    snapshot.original_marketplace_root.display()
                )
            })?;
            snapshot.marketplace_moved = true;
        }
        if !snapshot.plugin_moves_with_marketplace() && snapshot.original_plugin_root.exists() {
            let backup_plugin_root = snapshot
                .backup_plugin_root
                .as_ref()
                .expect("separate original plugin root has a backup path");
            fs::rename(&snapshot.original_plugin_root, backup_plugin_root).map_err(|error| {
                format!(
                    "failed to preserve existing plugin root {} containing generation marker {}: {error}",
                    snapshot.original_plugin_root.display(),
                    snapshot.original_generation_fence.display()
                )
            })?;
            snapshot.plugin_moved = true;
        }
        Ok(())
    });
    if let Err(error) = result {
        return restore_force_replacement_after_error(
            host,
            layout,
            &mut snapshot,
            options,
            runner,
            setup_runner,
            error,
        );
    }
    Ok(snapshot)
}

fn restore_force_replacement_after_error<T>(
    host: impl MarketplaceHost,
    layout: &PluginLayout,
    snapshot: &mut ForceInstallSnapshot,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
    original_error: String,
) -> Result<T, String> {
    let cleanup_committed = snapshot.recoverable_dangling_marketplace && snapshot.cleanup_committed;
    match restore_force_replacement(host, layout, snapshot, options, runner, setup_runner) {
        Ok(()) => Err(original_error),
        Err(rollback_error) if cleanup_committed => Err(format!(
            "{original_error}; additionally failed to preserve a clean forced-recovery retry state: {rollback_error}"
        )),
        Err(rollback_error) => Err(format!(
            "{original_error}; additionally failed to restore previous install: {rollback_error}"
        )),
    }
}

fn restore_force_replacement(
    host: impl MarketplaceHost,
    layout: &PluginLayout,
    snapshot: &mut ForceInstallSnapshot,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
) -> Result<(), String> {
    let mut errors = Vec::new();
    if snapshot.recoverable_dangling_marketplace && snapshot.cleanup_committed {
        converge_committed_dangling_recovery(
            host,
            layout,
            snapshot,
            options,
            runner,
            setup_runner,
            &mut errors,
        );
        return if errors.is_empty() {
            Ok(())
        } else {
            Err(errors.join("; "))
        };
    }
    if snapshot.recoverable_dangling_marketplace && snapshot.original_marketplace_removed {
        preserve_partial_dangling_recovery(host, layout, options, &mut errors);
        return if errors.is_empty() {
            Ok(())
        } else {
            Err(errors.join("; "))
        };
    }
    remove_promoted_replacement(host, layout, snapshot, options, runner, &mut errors);
    restore_replaced_paths(snapshot, &mut errors);
    if let Some(retirement) = snapshot.generation_retirement.as_mut()
        && let Err(error) = retirement.restore_after_rollback()
    {
        errors.push(error);
    }
    reconcile_restored_registration(host, snapshot, options, runner, &mut errors);
    restore_setup_snapshot(snapshot, setup_runner, &mut errors);
    restore_install_state(layout, snapshot.state_bytes.as_deref(), &mut errors);
    if errors.is_empty() {
        Ok(())
    } else {
        Err(errors.join("; "))
    }
}

fn preserve_partial_dangling_recovery(
    host: impl MarketplaceHost,
    layout: &PluginLayout,
    options: &PluginInstallOptions,
    errors: &mut Vec<String>,
) {
    let retry_state = PluginState {
        marketplace_root: layout.marketplace_root.clone(),
        plugin_root: layout.plugin_root.clone(),
        host_plugin_removed: false,
        host_marketplace_removed: true,
        plugin_setup_installed: false,
        marker_absent_recovery: true,
    };
    if let Err(error) = write_state_for_host(host, &retry_state, &options.install_dir, options) {
        errors.push(format!(
            "failed to preserve Relay cleanup retry state: {error}"
        ));
    }
}

#[allow(clippy::too_many_arguments)]
fn converge_committed_dangling_recovery(
    host: impl MarketplaceHost,
    layout: &PluginLayout,
    snapshot: &mut ForceInstallSnapshot,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
    errors: &mut Vec<String>,
) {
    let plugin_setup_installed = if snapshot.replacement_setup_installed {
        match run_plugin_uninstall(host, &layout.plugin_root, options, setup_runner) {
            Ok(()) => false,
            Err(error) => {
                errors.push(format!(
                    "failed to remove incomplete replacement host setup: {error}"
                ));
                true
            }
        }
    } else {
        false
    };
    // Once cleanup commits, all registrations belong to the incomplete replacement. Remove them
    // conservatively even when Codex still cannot report plugin state.
    let plugin_removal_error = snapshot
        .replacement_registration
        .host_plugin_added
        .then(|| run_host_plugin_removal(host, options, runner).err())
        .flatten();
    let marketplace_removal_error = snapshot
        .replacement_registration
        .host_marketplace_added
        .then(|| run_host_marketplace_removal(host, options, runner).err())
        .flatten();
    let (host_plugin_removed, host_marketplace_removed, verification_error) =
        reconcile_host_removal_results(
            host,
            options,
            runner,
            plugin_removal_error.as_deref(),
            marketplace_removal_error.as_deref(),
        );
    if let Some(error) = verification_error {
        errors.push(format!(
            "failed to verify incomplete replacement registration cleanup: {error}"
        ));
    }
    if !host_plugin_removed && let Some(error) = plugin_removal_error {
        errors.push(format!(
            "failed to remove incomplete replacement plugin registration: {error}"
        ));
    }
    if !host_marketplace_removed && let Some(error) = marketplace_removal_error {
        errors.push(format!(
            "failed to remove incomplete replacement marketplace registration: {error}"
        ));
    }
    let marketplace_root_removed =
        if host_plugin_removed && host_marketplace_removed && !plugin_setup_installed {
            match remove_path(&layout.marketplace_root, options) {
                Ok(()) => {
                    snapshot.replacement_promoted = false;
                    true
                }
                Err(error) => {
                    errors.push(error);
                    false
                }
            }
        } else {
            false
        };

    let clean_state = PluginState {
        marketplace_root: layout.marketplace_root.clone(),
        plugin_root: layout.plugin_root.clone(),
        host_plugin_removed,
        host_marketplace_removed,
        plugin_setup_installed,
        // Keep a possibly registered replacement tree fenced by its retired marker. Removing the
        // tree before marketplace removal is proven would recreate the dangling registration.
        marker_absent_recovery: marketplace_root_removed,
    };
    if let Err(error) = write_state_for_host(host, &clean_state, &options.install_dir, options) {
        errors.push(format!(
            "failed to preserve clean Relay recovery state: {error}"
        ));
    }
}

fn remove_promoted_replacement(
    host: impl MarketplaceHost,
    layout: &PluginLayout,
    snapshot: &mut ForceInstallSnapshot,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    errors: &mut Vec<String>,
) {
    if !snapshot.replacement_promoted {
        return;
    }
    match host_registration_report(host, options, runner) {
        Ok(report) => {
            if report.host_plugin_may_be_registered()
                && let Err(error) = run_host_plugin_removal(host, options, runner)
            {
                errors.push(error);
            }
            if report.host_marketplace_registered
                && let Err(error) = run_host_marketplace_removal(host, options, runner)
            {
                errors.push(error);
            }
        }
        Err(error) => errors.push(error),
    }
    if let Err(error) = remove_path(&layout.marketplace_root, options) {
        errors.push(error);
    }
    snapshot.replacement_promoted = false;
}

fn restore_replaced_paths(snapshot: &mut ForceInstallSnapshot, errors: &mut Vec<String>) {
    if snapshot.marketplace_moved {
        match fs::rename(
            &snapshot.backup_marketplace_root,
            &snapshot.original_marketplace_root,
        ) {
            Ok(()) => snapshot.marketplace_moved = false,
            Err(error) => errors.push(format!(
                "failed to restore marketplace {}: {error}",
                snapshot.original_marketplace_root.display()
            )),
        }
    }
    if snapshot.plugin_moved
        && let Some(backup_plugin_root) = snapshot.backup_plugin_root.as_ref()
    {
        match fs::rename(backup_plugin_root, &snapshot.original_plugin_root) {
            Ok(()) => snapshot.plugin_moved = false,
            Err(error) => errors.push(format!(
                "failed to restore plugin root {} containing generation marker {}: {error}",
                snapshot.original_plugin_root.display(),
                snapshot.original_generation_fence.display()
            )),
        }
    }
}

fn reconcile_restored_registration(
    host: impl MarketplaceHost,
    snapshot: &ForceInstallSnapshot,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    errors: &mut Vec<String>,
) {
    let report = match host_registration_report(host, options, runner) {
        Ok(report) => report,
        Err(error) => {
            errors.push(error);
            return;
        }
    };
    let Some(host_plugin_registered) = report.host_plugin_registered else {
        if snapshot.marketplace_registered
            && !report.host_marketplace_registered
            && let Err(error) = run_host_marketplace_registration(
                host,
                &snapshot.original_marketplace_root,
                options,
                runner,
            )
        {
            errors.push(error);
        }
        if snapshot.plugin_registered == Some(true)
            && let Err(error) = run_host_plugin_registration(host, options, runner)
        {
            errors.push(error);
        }
        errors.push(
            "host plugin registration state could not be determined while restoring the previous install"
                .into(),
        );
        return;
    };
    if host_plugin_registered
        && snapshot.plugin_registered == Some(false)
        && let Err(error) = run_host_plugin_removal(host, options, runner)
    {
        errors.push(error);
    }
    if report.host_marketplace_registered
        && !snapshot.marketplace_registered
        && let Err(error) = run_host_marketplace_removal(host, options, runner)
    {
        errors.push(error);
    }
    if snapshot.marketplace_registered
        && !report.host_marketplace_registered
        && let Err(error) = run_host_marketplace_registration(
            host,
            &snapshot.original_marketplace_root,
            options,
            runner,
        )
    {
        errors.push(error);
    }
    if snapshot.plugin_registered == Some(true)
        && !host_plugin_registered
        && let Err(error) = run_host_plugin_registration(host, options, runner)
    {
        errors.push(error);
    }
}

fn restore_setup_snapshot(
    snapshot: &ForceInstallSnapshot,
    setup_runner: &dyn PluginSetupRunner,
    errors: &mut Vec<String>,
) {
    if let Some(setup_snapshot) = snapshot.setup_snapshot.as_ref()
        && let Err(error) = setup_runner.restore_snapshot(setup_snapshot)
    {
        errors.push(error);
    }
}

fn restore_install_state(layout: &PluginLayout, bytes: Option<&[u8]>, errors: &mut Vec<String>) {
    if let Some(bytes) = bytes {
        if let Some(parent) = layout.state_path.parent()
            && let Err(error) = fs::create_dir_all(parent)
        {
            errors.push(format!("failed to create {}: {error}", parent.display()));
        }
        if let Err(error) = fs::write(&layout.state_path, bytes) {
            errors.push(format!(
                "failed to restore {}: {error}",
                layout.state_path.display()
            ));
        }
    } else if let Err(error) = fs::remove_file(&layout.state_path)
        && error.kind() != std::io::ErrorKind::NotFound
    {
        errors.push(format!(
            "failed to remove {}: {error}",
            layout.state_path.display()
        ));
    }
}

fn force_cleanup_existing_install(
    host: impl MarketplaceHost,
    layout: &PluginLayout,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
) -> Result<(), String> {
    if layout.state_path.exists() {
        uninstall_host_locked(host, options, runner, setup_runner, None)?;
    } else {
        let mut state = PluginState {
            marketplace_root: layout.marketplace_root.clone(),
            plugin_root: layout.plugin_root.clone(),
            host_plugin_removed: false,
            host_marketplace_removed: false,
            plugin_setup_installed: false,
            marker_absent_recovery: false,
        };
        run_host_unregistration(host, &mut state, options, runner, None)?;
        remove_path(&layout.marketplace_root, options)?;
        remove_path(&layout.state_path, options)?;
    }
    Ok(())
}

fn rollback_install(
    host: impl MarketplaceHost,
    layout: &PluginLayout,
    registration: HostRegistrationProgress,
    setup_installed: bool,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    setup_runner: &dyn PluginSetupRunner,
) -> Result<(), String> {
    if setup_installed {
        return uninstall_host_with_setup_override(host, options, runner, setup_runner, true, None);
    }
    let mut state = read_state(host, &options.install_dir).unwrap_or_else(|| PluginState {
        marketplace_root: layout.marketplace_root.clone(),
        plugin_root: layout.plugin_root.clone(),
        host_plugin_removed: false,
        host_marketplace_removed: false,
        plugin_setup_installed: false,
        marker_absent_recovery: false,
    });
    if registration.any_added() {
        state.host_plugin_removed |= !registration.host_plugin_added;
        state.host_marketplace_removed |= !registration.host_marketplace_added;
        write_state_for_host(host, &state, &options.install_dir, options)?;
        run_host_unregistration(host, &mut state, options, runner, None)?;
    }
    remove_path(&layout.marketplace_root, options)?;
    remove_path(&layout.state_path, options)
}

fn run_host_unregistration(
    host: impl MarketplaceHost,
    state: &mut PluginState,
    options: &PluginInstallOptions,
    runner: &dyn CommandRunner,
    cleanup: Option<&Value>,
) -> Result<(), String> {
    if !state.host_plugin_removed {
        require_host_cli(host, options, runner)?;
        if let Err(error) = run_host_plugin_removal(host, options, runner) {
            let (host_plugin_removed, _, verification_error) =
                reconcile_host_removal_results(host, options, runner, Some(&error), None);
            if !host_plugin_removed {
                return Err(unreconciled_host_removal_error(error, verification_error));
            }
        }
        state.host_plugin_removed = true;
        state::write_uninstall_state(host, state, options, cleanup)?;
    }
    if !state.host_marketplace_removed {
        require_host_cli(host, options, runner)?;
        if let Err(error) = run_host_marketplace_removal(host, options, runner) {
            let (_, host_marketplace_removed, verification_error) =
                reconcile_host_removal_results(host, options, runner, None, Some(&error));
            if !host_marketplace_removed {
                return Err(unreconciled_host_removal_error(error, verification_error));
            }
        }
        state.host_marketplace_removed = true;
        state::write_uninstall_state(host, state, options, cleanup)?;
    }
    Ok(())
}

fn unreconciled_host_removal_error(
    removal_error: String,
    verification_error: Option<String>,
) -> String {
    match verification_error {
        Some(verification_error) => format!(
            "{removal_error}; additionally could not verify host registration cleanup after removal failed: {verification_error}"
        ),
        None => removal_error,
    }
}

#[cfg(test)]
use state::*;

#[cfg(test)]
#[path = "../../../tests/coverage/agents/plugin_install_tests.rs"]
mod tests;
